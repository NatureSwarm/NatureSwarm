#!/usr/bin/env python3
"""Runner for the behaviour router (registrations/router_protocol.md; natureenv/router.py, rescueenv/router.py).

Episodes are written in the format of natureenv.run / rescueenv.run: <out>/<model>/<mission>/<org>/s<seed>.json and a
decision log next to it; an existing episode file is never rerun (resume). Comparator cells that are missing are run
with the standard runners (scripts/nc_design_run.py).

  python3 scripts/nc_router_run.py run --orgs router-v1 --missions dev --seeds 0 --models gemini-2.5-flash-lite \
      --out experiments/nc/router_dev                                    # pilot
  python3 scripts/nc_router_run.py run --env rescue --orgs router-v1 --missions dev --out experiments/nc/router_dev/rescue
  python3 scripts/nc_router_run.py signals --out <scratch json>         # cache-only replay of the coordinator's
                                                                          # development episodes, logging the signals
  python3 scripts/nc_router_run.py evolve --out experiments/nc/router_evo  # the evolutionary search (development cells)

Mission keywords: NatureEnv 'std' (24 standard missions), 'dev' (std + nest-k7-liars + trail-block-early), 'fragile',
'scale' (the scaling missions, with --n-agents); RescueEnv 'dev' (rescue-clustered, -misinfo, -basefail, -blackout).
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import dataclasses
import hashlib
import json
import random
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from natureswarm.natureenv import router as NR  # noqa: E402
from natureswarm.natureenv.common import DecisionEngine  # noqa: E402
from natureswarm.natureenv.missions import MISSIONS, TARGETED, spec as mission_spec  # noqa: E402
from natureswarm.natureenv.run import default_thinking  # noqa: E402

NATURE_STD = list(MISSIONS)
NATURE_FRAGILE = ["nest-k7-liars", "trail-block-early"]
SCALE_MISSIONS = ["nest-k7-static", "migrate-f10-hawks", "forage-dense"]
RESCUE_DEV = ["rescue-clustered", "rescue-misinfo", "rescue-basefail", "rescue-blackout"]
DEV_MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]

# every router a run can name: frozen versions, plus evolved genomes registered by the search (name -> spec)
NATURE_SPECS: dict = dict(NR.VERSIONS)
RESCUE_SPECS: dict = {}


def rescue_versions() -> dict:
    from natureswarm.rescueenv import router as RT
    return RT.VERSIONS


def mission_list(env: str, s: str) -> list:
    if env == "nature":
        return {"std": NATURE_STD, "dev": NATURE_STD + NATURE_FRAGILE, "fragile": NATURE_FRAGILE,
                "scale": SCALE_MISSIONS}.get(s) or s.split(",")
    return {"dev": RESCUE_DEV, "confirm": RESCUE_DEV}.get(s) or s.split(",")


def seeds_arg(s: str) -> list:
    if "-" in s and "," not in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


# ----------------------------------------------------------------------------- cache-only client
class CacheMiss(RuntimeError):
    pass


def cache_only_client():
    """An LLMClient that serves only cached calls and raises CacheMiss instead of calling a model (zero cost)."""
    from natureswarm.llm import LLMClient

    class CacheOnly(LLMClient):
        def _request(self, model, body, key):
            raise CacheMiss(model)

        def _session(self):
            raise CacheMiss("openai-compatible call")

    return CacheOnly(max_concurrency=64, timeout_s=10, max_retries=0)


# ----------------------------------------------------------------------------- NatureEnv episodes
def nature_path(out, model, mission, org, seed, n=0) -> Path:
    return Path(out) / model.replace("/", "_") / mission / (org + (f"-n{n}" if n else "")) / f"s{seed}.json"


def nature_spec(org: str):
    return NATURE_SPECS[org]


def nature_episode(mission, org, model, seed, out, client, n=0, write=True, spec=None):
    """One router episode (spec given, or the registered spec of the name org)."""
    path = nature_path(out, model, mission, org, seed, n) if out else None
    if write and path is not None and path.exists():
        return json.loads(path.read_text())
    th = default_thinking(model)
    eng = DecisionEngine(client, model, temperature=0.7, base_seed=seed, thinking=th, max_output_tokens=350,
                         workers=64 if n else 16)
    fam = mission_spec(mission)[0] if (mission in MISSIONS or mission in TARGETED) else None
    opp = None
    if fam == "compete":
        opp = DecisionEngine(client, model, temperature=0.7, base_seed=seed + 7919, thinking=th, max_output_tokens=350)
    t0 = time.time()
    m = NR.make(mission, spec or nature_spec(org), eng, seed, opp_engine=opp, n_agents=n)
    res = m.run()
    st = eng.stats()
    if opp is not None:
        st["rival"] = opp.stats()
    rec = {"mission": mission, "family": fam or m.family, "org": org, "model": model, "seed": seed,
           "n_agents": n or None, "result": res, "llm": st, "wall_s": round(time.time() - t0, 1)}
    if write and path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        with open(path.with_suffix(".logs.jsonl"), "w") as fh:
            for row in eng.log:
                fh.write(json.dumps(row) + "\n")
        tmp.rename(path)
    return rec


# ----------------------------------------------------------------------------- RescueEnv episodes
def register_rescue():
    """Let the standard rescue runner build router versions and registered genomes (once per process)."""
    from natureswarm.rescueenv import router as RT
    from natureswarm.rescueenv import run as rrun
    from natureswarm.rescueenv.orgs import RescueOrg
    if not getattr(rrun, "_router_registered", False):
        base_make = rrun.make

        def make(mission, org, engine, seed, n_drones=0):
            if org.kind == "router":
                spec = {**RT.VERSIONS, **RESCUE_SPECS}[org.name]
                return RT.make(mission, spec, engine, seed, n_drones=n_drones)
            return base_make(mission, org, engine, seed, n_drones=n_drones)
        rrun.make = make
        rrun._router_registered = True
    for name in list(RT.VERSIONS) + list(RESCUE_SPECS):
        if name not in rrun.ORGS:
            rrun.ORGS = {**rrun.ORGS, name: RescueOrg(name, "router")}


def rescue_episode(mission, org, model, seed, out, client):
    from natureswarm.rescueenv import run as rrun
    register_rescue()
    return rrun.episode(mission, org, model, seed, out, client)


# ----------------------------------------------------------------------------- grid
def run_grid(env, orgs, models, seeds, missions, out, parallel, client, n=0, skip_in=()):
    jobs = [(m, o, md, s) for md in models for m in missions for o in orgs for s in seeds]
    if env == "nature":
        left = [j for j in jobs if not nature_path(out, j[2], j[0], j[1], j[3], n).exists()]
    else:
        from natureswarm.rescueenv.run import episode_path
        left = [j for j in jobs if not episode_path(out, j[2], j[0], j[1], j[3]).exists()]
    print(f"{len(jobs)} episodes planned, {len(jobs) - len(left)} done, {len(left)} to run", flush=True)
    if env == "rescue":
        register_rescue()
    random.Random(0).shuffle(left)
    t0, ok, failed = time.time(), 0, 0
    recs = []
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        if env == "nature":
            futs = {ex.submit(nature_episode, m, o, md, s, out, client, n): (m, o, md, s) for m, o, md, s in left}
        else:
            futs = {ex.submit(rescue_episode, m, o, md, s, out, client): (m, o, md, s) for m, o, md, s in left}
        for f in as_completed(futs):
            try:
                r = f.result()
                ok += 1
                recs.append(r)
                tot = client.stats.snapshot()["total"]
                sw = r["result"].get("router", {}).get("switches")
                print(f"[{ok}/{len(left)}] {time.time() - t0:.0f}s {r['mission']}/{r['org']}/{r['model']}/s{r['seed']} "
                      f"score={r['result'].get('score')} calls={r['llm']['calls']} switches={sw} "
                      f"spend so far ${tot.get('api_cost_usd', 0):.3f}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAILED", futs[f], type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
    print(f"done {ok}, failed {failed}, {time.time() - t0:.0f}s; llm {json.dumps(client.stats.snapshot()['total'])}",
          flush=True)
    return recs


# ----------------------------------------------------------------------------- signal calibration (zero cost)
def signals_cmd(a):
    """Replay the coordinator's development episodes from the call cache through a router that never switches
    (its calls are the coordinator's), and log the signals at every epoch, the support of every central commitment
    and the switch each rule would make. Development cells only."""
    from natureswarm.rescueenv import router as RT
    client = cache_only_client()
    rows = []
    jobs = [("nature", m, md, s) for md in DEV_MODELS for m in NATURE_STD + NATURE_FRAGILE for s in (0, 1, 2)]
    jobs += [("rescue", m, md, s) for md in DEV_MODELS for m in RESCUE_DEV for s in (0, 1, 2)]

    def one(job):
        env, m, md, s = job
        try:
            if env == "nature":
                rec = nature_episode(m, "probe", md, s, None, client, write=False, spec=NR.NO_SWITCH)
            else:
                from natureswarm.rescueenv.run import thinking_for, MAX_OUTPUT
                eng = DecisionEngine(client, md, temperature=0.7, base_seed=s, thinking=thinking_for(md),
                                     max_output_tokens=MAX_OUTPUT)
                mm = RT.make(m, RT.NO_SWITCH, eng, s)
                rec = {"mission": m, "model": md, "seed": s, "result": mm.run(), "llm": eng.stats()}
            r = rec["result"]
            return {"env": env, "mission": m, "model": md, "seed": s, "score": r["score"], "log": r["router"]["log"],
                    "commits": r["router"].get("commits", []), "best": r.get("best"), "chosen": r.get("chosen"),
                    "target": r.get("liar_target"),
                    "decision": r.get("decision_round"), "how": r.get("how")}
        except CacheMiss as e:
            return {"env": env, "mission": m, "model": md, "seed": s, "miss": str(e)}
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        for r in ex.map(one, jobs):
            rows.append(r)
            print(r["env"], r["mission"], r["model"], r["seed"], "MISS" if "miss" in r else f"score={r['score']:.3f}",
                  flush=True)
    Path(a.out).write_text(json.dumps(rows))
    print("wrote", a.out, "calls", json.dumps(client.stats.snapshot()["total"]))



# ----------------------------------------------------------------------------- evolutionary search
EVO_MISSIONS = ["nest-k7-liars", "nest-k4-static", "nest-k4-late", "nest-k7-loss", "trail-block-early", "trail-block",
                "forage-renew", "compete-growth-vs-solitary", "migrate-f0-hawks"]
EVO_RESCUE = ["rescue-clustered", "rescue-misinfo", "rescue-basefail", "rescue-blackout"]
EVO_BUDGET = 8.0
# allowed values of every gene (NatureEnv RouterSpec fields, and r_* RescueRouterSpec fields)
GENES = {
    "verify": [0, 2, 3, 4],
    "contested": [NR.OFF, 1],
    "slow": [1.5, 2.0, NR.OFF],
    "on_change": ["roost", "fade"],
    "fail_share": [0.25, 0.5, 0.75, NR.OFF],
    "contra": [NR.OFF, 1, 2],
    "gap": [6.0, 8.0],
    "uninformed": [-1.0, 0.05],
    "quorum": ["always", "signal"],
    "cohesion": ["always", "signal"],
    "hold": [0.0, 0.25],
    "r_base_down": [True, False],
    "r_disconnected": [0.4, 0.6, 0.8, NR.OFF],
    "r_contra": [1, 2, NR.OFF],
    "r_fail_share": [0.5, NR.OFF],
    "r_hold": [0.0, 0.25],
}


def genome_of(nspec, rspec) -> dict:
    g = {}
    for k in GENES:
        g[k] = getattr(rspec, k[2:]) if k.startswith("r_") else getattr(nspec, k)
    return g


def specs_of(g: dict, nbase, rbase) -> tuple:
    n = dataclasses.replace(nbase, **{k: v for k, v in g.items() if not k.startswith("r_")})
    r = dataclasses.replace(rbase, **{k[2:]: v for k, v in g.items() if k.startswith("r_")})
    return n, r


def genome_name(g: dict) -> str:
    return "evo-" + hashlib.sha256(json.dumps(g, sort_keys=True).encode()).hexdigest()[:10]


def mutate(g: dict, rng: random.Random) -> dict:
    out = dict(g)
    for k in rng.sample(sorted(GENES), rng.choice([1, 2])):
        out[k] = rng.choice([v for v in GENES[k] if v != g[k]])
    return out


def ref_scale() -> dict:
    """(mission, seed) -> the largest food of the reference designs on the development cells (foraging)."""
    import nc_design_confirm as DC
    df = DC.load_nature(DEV_MODELS, [0, 1, 2], ["solitary", "bee", "hierarchy", "board"], EVO_MISSIONS)
    f = df[df.family == "forage"]
    return f.groupby(["mission", "seed"]).food.max().to_dict()


def norm_score(rec: dict, scale: dict) -> float:
    r, fam = rec["result"], rec.get("family")
    if rec["mission"].startswith("rescue") or fam in ("nest", "migrate"):
        return r["score"]
    if fam == "compete":
        return r["share"]
    return r["food"] / scale[(rec["mission"], rec["seed"])]


def evolve(a):
    """Colony-level selection over router genomes (registrations/router_protocol.md section 6)."""
    from natureswarm.llm import LLMClient
    from natureswarm.rescueenv import router as RT
    base_n = NR.VERSIONS[a.orgs.split(",")[0]]
    base_r = RT.VERSIONS[a.orgs.split(",")[0]]
    out = Path(a.out or "experiments/nc/router_evo")
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "evolution.json"
    client = LLMClient(max_concurrency=a.concurrency, timeout_s=120, max_retries=a.retries)
    scale = ref_scale()
    rng = random.Random(0)
    fitness, cells = {}, {}
    hist = json.loads(state_path.read_text()) if state_path.exists() else None

    def evaluate(gs: list):
        todo = []
        for g in gs:
            nm = genome_name(g)
            if nm in fitness:
                continue
            ns, rs = specs_of(g, base_n, base_r)
            NATURE_SPECS[nm], RESCUE_SPECS[nm] = ns, rs
            for md in DEV_MODELS:
                for s in (0, 1, 2):
                    todo += [("nature", m, nm, md, s) for m in EVO_MISSIONS]
                    todo += [("rescue", m, nm, md, s) for m in EVO_RESCUE]
        register_rescue()
        recs = {}

        def one(j):
            env, m, nm, md, s = j
            if env == "nature":
                return j, nature_episode(m, nm, md, s, str(out), client)
            return j, rescue_episode(m, nm, md, s, str(out / "rescue"), client)
        with ThreadPoolExecutor(max_workers=a.parallel) as ex:
            for j, rec in ex.map(one, todo):
                recs.setdefault(j[2], {}).setdefault(j[1], []).append(norm_score(rec, scale))
        for nm, per in recs.items():
            cells[nm] = {m: sum(v) / len(v) for m, v in per.items()}
            fitness[nm] = sum(cells[nm].values()) / len(cells[nm])
        return client.stats.snapshot()["total"].get("api_cost_usd", 0.0)

    g0 = genome_of(base_n, base_r)
    pop = [g0]
    seen = {genome_name(g0)}
    while len(pop) < a.pop:
        m = mutate(g0, rng)
        if genome_name(m) not in seen:
            seen.add(genome_name(m))
            pop.append(m)
    traj, genomes = [], {}
    spend = 0.0
    for gen in range(a.generations):
        spend = evaluate(pop)
        for g in pop:
            genomes[genome_name(g)] = g
        fits = [fitness[genome_name(g)] for g in pop]
        order = sorted(range(len(pop)), key=lambda i: (-fits[i], list(genomes).index(genome_name(pop[i]))))
        traj.append({"generation": gen, "best": max(fits), "mean": sum(fits) / len(fits),
                     "population": [[genome_name(pop[i]), fits[i]] for i in order], "spend": spend})
        print(f"generation {gen}: best {max(fits):.4f} mean {sum(fits) / len(fits):.4f} spend ${spend:.3f}", flush=True)
        state = {"base": a.orgs.split(",")[0], "missions": EVO_MISSIONS + EVO_RESCUE, "models": DEV_MODELS, "seeds": [0, 1, 2],
                 "genes": {k: [str(x) if x == NR.OFF else x for x in v] for k, v in GENES.items()},
                 "trajectory": traj, "genomes": genomes, "fitness": fitness, "cells": cells}
        state_path.write_text(json.dumps(state, indent=1, default=str))
        if gen == a.generations - 1 or spend >= EVO_BUDGET:
            break
        elite = [pop[i] for i in order[:a.pop // 2]]
        nxt = list(elite)
        for e in elite:
            while True:
                m = mutate(e, rng)
                if genome_name(m) not in seen:
                    seen.add(genome_name(m))
                    nxt.append(m)
                    break
        pop = nxt
    best = traj[-1]["population"][0][0]
    print("evolved genome", best, json.dumps(genomes[best], default=str), "fitness", fitness[best], flush=True)
    return best


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "signals", "evolve"])
    ap.add_argument("--env", default="nature", choices=["nature", "rescue"])
    ap.add_argument("--orgs", default="router-v1")
    ap.add_argument("--models", default="gemini-2.5-flash-lite,gemini-3.1-flash-lite")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--missions", default="dev")
    ap.add_argument("--n-agents", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--parallel", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--retries", type=int, default=30, help="retries per call (HTTP 429 back-off)")
    ap.add_argument("--generations", type=int, default=5)
    ap.add_argument("--pop", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "signals":
        return signals_cmd(a)
    if a.cmd == "evolve":
        return evolve(a)
    missions = mission_list(a.env, a.missions)
    from natureswarm.llm import LLMClient
    client = LLMClient(max_concurrency=a.concurrency, timeout_s=120, max_retries=a.retries)
    if a.cmd == "plan":
        jobs = [(m, o, md, s) for md in a.models.split(",") for m in missions for o in a.orgs.split(",")
                for s in seeds_arg(a.seeds)]
        print(len(jobs), "episodes planned")
        return
    run_grid(a.env, a.orgs.split(","), a.models.split(","), seeds_arg(a.seeds), missions, a.out, a.parallel, client,
             a.n_agents)


if __name__ == "__main__":
    main()
