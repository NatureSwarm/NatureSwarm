#!/usr/bin/env python3
"""Fixed nature-inspired designs: runner, development tables and the pre-registered confirmation.

Audit: registrations/design_audit.md. Protocol and pre-registration: registrations/prereg_design_fixes.md.
Designs: natureenv/fixes.py (bee2, ant2, flock2) and rescueenv/fixes.py (ant2, slime2, threshold2).

  python3 scripts/nc_design_fixes.py run --env nature --orgs bee2-v1 --models gemini-2.5-flash-lite --seeds 0 \
      --missions nest-k4-static --out experiments/nc/design_fixes/dev               # pilot
  python3 scripts/nc_design_fixes.py run --env rescue --orgs ant2-v1 --seeds 0,1,2 --out experiments/nc/design_fixes/dev_rescue
  python3 scripts/nc_design_fixes.py dev                         # development objectives of every logged version
  python3 scripts/nc_design_fixes.py fingerprint                 # code hashes and behaviour fingerprint
  python3 scripts/nc_design_fixes.py confirm [--boot 10000]      # confirmation, RESULTS_NC.md section, figure

Episodes are written in the format of natureenv.run / rescueenv.run (<out>/<model>/<mission>/<org>/s<seed>.json and a
decision log next to it); an existing episode file is never rerun.
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import hashlib
import json
import os
import random
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from glob import glob
from pathlib import Path

ROOT = paper_root()
os.chdir(ROOT)
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from natureswarm.natureenv import fixes as nfix  # noqa: E402
from natureswarm.natureenv.common import DecisionEngine  # noqa: E402
from natureswarm.natureenv.missions import MISSIONS, spec  # noqa: E402
from natureswarm.natureenv.run import default_thinking  # noqa: E402

OUT = Path("experiments/nc/design_fixes")
DEV_N, DEV_R = OUT / "dev", OUT / "dev_rescue"
CONF_N, CONF_R = OUT / "confirm", OUT / "confirm_rescue"
NATURE_STD = list(MISSIONS)
RESCUE_STD = ["rescue-clustered", "rescue-scattered", "rescue-trapped", "rescue-calm", "rescue-wildfire",
              "rescue-lowbattery", "rescue-shortcomms", "rescue-late"]
DEV_MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
OR_MODELS = ["or/openai/gpt-oss-20b", "or/google/gemma-3-12b-it"]
NE_BLOCKS = [(DEV_MODELS, [3, 4, 5]), (OR_MODELS, [0, 1, 2])]
NE_ROOTS = ["experiments/nc/main", str(DEV_N), str(CONF_N), "experiments/nc/design_confirm"]
RE_ROOTS = ["experiments/nc/rescue_main", str(DEV_R), str(CONF_R), "experiments/nc/design_confirm/rescue",
            "experiments/nc/rescue_robust"]
NE_REF = ["solitary", "bee", "ant", "flock", "hierarchy"]
FAMILIES = ["nest", "forage", "compete", "migrate"]
MODEL_LABEL = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
               "or/openai/gpt-oss-20b": "gpt-oss 20B", "or/google/gemma-3-12b-it": "Gemma 3 12B"}
NE_DESIGNS = ["bee2", "ant2", "flock2"]
RE_DESIGNS = ["ant2", "slime2", "threshold2"]
MD_HEAD = "## Design audit and fixed nature-inspired designs"


def seeds_arg(s: str) -> list:
    if "-" in s and "," not in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


# ----------------------------------------------------------------------------- NatureEnv episodes
def nature_path(out, model, mission, org, seed) -> Path:
    return Path(out) / model.replace("/", "_") / mission / org / f"s{seed}.json"


def nature_episode(mission, org, model, seed, out, client):
    path = nature_path(out, model, mission, org, seed)
    if path.exists():
        return json.loads(path.read_text())
    if org not in nfix.VERSIONS:
        from natureswarm.natureenv.run import episode
        return episode(mission, org, model, seed, out, client)
    th = default_thinking(model)
    eng = DecisionEngine(client, model, temperature=0.7, base_seed=seed, thinking=th, max_output_tokens=350)
    fam = spec(mission)[0]
    opp = None
    if fam == "compete":
        opp = DecisionEngine(client, model, temperature=0.7, base_seed=seed + 7919, thinking=th, max_output_tokens=350)
    t0 = time.time()
    m = nfix.make(mission, org, eng, seed, opp_engine=opp)
    res = m.run()
    st = eng.stats()
    if opp is not None:
        st["rival"] = opp.stats()
    rec = {"mission": mission, "family": fam, "org": org, "model": model, "seed": seed, "n_agents": None,
           "result": res, "llm": st, "wall_s": round(time.time() - t0, 1)}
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
    """Let the standard rescue runner build the fixed designs (set once per process, before any thread starts)."""
    from natureswarm.rescueenv import fixes as rfix
    from natureswarm.rescueenv import run as rrun
    if getattr(rrun, "_fixes_registered", False):
        return
    base_make = rrun.make

    def make(mission, org, engine, seed, n_drones=0):
        if org.name in rfix.VERSIONS:
            return rfix.make(mission, org, engine, seed, n_drones=n_drones)
        return base_make(mission, org, engine, seed, n_drones=n_drones)
    rrun.ORGS = {**rrun.ORGS, **rfix.ORGS}
    rrun.make = make
    rrun._fixes_registered = True


def rescue_episode(mission, org, model, seed, out, client):
    from natureswarm.rescueenv import run as rrun
    register_rescue()
    return rrun.episode(mission, org, model, seed, out, client)


def cmd_run(a):
    if a.env == "nature":
        missions = NATURE_STD if a.missions == "std" else a.missions.split(",")
    else:
        missions = RESCUE_STD if a.missions == "std" else a.missions.split(",")
    jobs = [(m, o, md, s) for md in a.models.split(",") for m in missions for o in a.orgs.split(",")
            for s in seeds_arg(a.seeds)]
    roots = [a.out] + [r for r in a.skip_in.split(",") if r]
    if a.env == "nature":
        left = [j for j in jobs if not any(nature_path(r, j[2], j[0], j[1], j[3]).exists() for r in roots)]
    else:
        from natureswarm.rescueenv.run import episode_path
        left = [j for j in jobs if not any(episode_path(r, j[2], j[0], j[1], j[3]).exists() for r in roots)]
    print(f"{len(jobs)} episodes planned, {len(jobs) - len(left)} done, {len(left)} to run", flush=True)
    if a.cmd == "plan" or not left:
        return
    if a.env == "rescue":
        register_rescue()
    from natureswarm.llm import LLMClient
    client = LLMClient(max_concurrency=a.concurrency, timeout_s=120, max_retries=a.retries)
    random.Random(0).shuffle(left)
    t0, ok, failed = time.time(), 0, 0
    fn = nature_episode if a.env == "nature" else rescue_episode
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(fn, m, o, md, s, a.out, client): (m, o, md, s) for m, o, md, s in left}
        for f in as_completed(futs):
            try:
                r = f.result()
                ok += 1
                tot = client.stats.snapshot()["total"]
                print(f"[{ok}/{len(left)}] {time.time() - t0:.0f}s {r['mission']}/{r['org']}/{r['model']}/s{r['seed']} "
                      f"score={r['result'].get('score')} calls={r['llm']['calls']} pf={r['llm']['parse_failures']} "
                      f"spend so far ${tot.get('api_cost_usd', tot.get('cost_usd', 0)):.3f}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAILED", futs[f], type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
    print(f"done {ok}, failed {failed}, {time.time() - t0:.0f}s; llm {json.dumps(client.stats.snapshot()['total'])}",
          flush=True)


# ----------------------------------------------------------------------------- data
def _ne_row(f: str) -> dict:
    d = json.loads(Path(f).read_text())
    r, st = d["result"], d["llm"]
    return {"model": d["model"], "mission": d["mission"], "family": d["family"], "org": d["org"], "seed": d["seed"],
            "score": r.get("score"), "share": r.get("share"), "food": r.get("food"), "calls": st["calls"],
            "parse_failures": st["parse_failures"], "in_tok": st["prompt_tokens"], "out_tok": st["output_tokens"],
            "cost": st["cost_usd"], "how": r.get("how"), "decision_round": r.get("decision_round"),
            "best_chosen": r.get("best_chosen"), "lost": r.get("lost"), "cohesion": r.get("cohesion"),
            "empty_trips": None, "file": f}


def load_nature(models: list, seeds: list, orgs: list, missions: list = None) -> pd.DataFrame:
    """Episodes of these cells from every NatureEnv root; the first root that has a cell wins (the same cell in two
    roots is the same request served from the call cache)."""
    seen, rows = set(), []
    for root in NE_ROOTS:
        for md in models:
            for org in orgs:
                for f in sorted(glob(f"{root}/{md.replace('/', '_')}/*/{org}/s*.json")):
                    p = Path(f)
                    seed, mission = int(p.stem[1:]), p.parts[-3]
                    if seed not in seeds or (missions is not None and mission not in missions):
                        continue
                    key = (md, mission, org, seed)
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append(_ne_row(f))
    return pd.DataFrame(rows)


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Normalized score; the foraging scale is the largest food of a reference design in the same mission and seed over
    the models in df (call once per block)."""
    df = df.copy()
    base = df[df.family.eq("forage") & df.org.isin(NE_REF)]
    mx = base.groupby(["mission", "seed"]).food.max().to_dict()

    def norm(r):
        if r.family in ("nest", "migrate"):
            return r.score
        if r.family == "compete":
            return r.share
        m = mx.get((r.mission, r.seed))
        return r.food / m if m else np.nan
    df["norm"] = df.apply(norm, axis=1)
    return df


def load_rescue(models: list, seeds: list, orgs: list, missions: list) -> pd.DataFrame:
    seen, rows = set(), []
    for root in RE_ROOTS:
        for md in models:
            for org in orgs:
                for mission in missions:
                    for f in sorted(glob(f"{root}/{md.replace('/', '_')}/{mission}/{org}/s*.json")):
                        seed = int(Path(f).stem[1:])
                        if seed not in seeds or (md, mission, org, seed) in seen:
                            continue
                        seen.add((md, mission, org, seed))
                        d = json.loads(Path(f).read_text())
                        r, st = d["result"], d["llm"]
                        c = r["counts"]
                        rows.append({"model": md, "mission": mission, "org": org, "seed": seed, "score": r["score"],
                                     "auc": r["auc"], "lost": r["lost"], "calls": st["calls"],
                                     "parse_failures": st["parse_failures"], "in_tok": st["prompt_tokens"],
                                     "out_tok": st["output_tokens"], "cost": st["cost_usd"],
                                     "violations": r["audit"]["violations"], "first": r["first_rescue"],
                                     "trails": c.get("trails", 0), "choices": r.get("choices", []), "file": f})
    return pd.DataFrame(rows)


def paired(df: pd.DataFrame, a: str, b: str, value: str = "norm") -> pd.DataFrame:
    piv = df.pivot_table(index=["model", "mission", "seed"], columns="org", values=value)
    if a not in piv or b not in piv:
        return pd.DataFrame(columns=["model", "mission", "seed", "diff"])
    return (piv[a] - piv[b]).dropna().rename("diff").reset_index()


def boot_ci(x, B=4000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = rng.choice(x, size=(B, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def versions_of(design: str, env: str) -> list:
    reg = nfix.VERSIONS if env == "nature" else __import__("natureswarm.rescueenv.fixes", fromlist=["VERSIONS"]).VERSIONS
    return [v for v in reg if v.split("-v")[0] == design]


# ----------------------------------------------------------------------------- development
def dev_frames():
    from natureswarm.rescueenv import fixes as rfix
    nv = list(nfix.VERSIONS)
    rv = list(rfix.VERSIONS)
    ne = normalize(load_nature(DEV_MODELS, [0, 1, 2], NE_REF + ["broadcast"] + nv, NATURE_STD))
    re_ = load_rescue(DEV_MODELS, [0, 1, 2], ["solitary", "hierarchy", "ant", "slime", "threshold"] + rv, RESCUE_STD)
    return ne, re_


def dev_rows(ne: pd.DataFrame, re_: pd.DataFrame) -> list:
    from natureswarm.rescueenv import fixes as rfix
    rows = []
    for env, reg, df, val, orig_of in (("NatureEnv", nfix.VERSIONS, ne, "norm", nfix.ORIGINAL),
                                       ("RescueEnv", rfix.VERSIONS, re_, "score", rfix.ORIGINAL)):
        for v in reg:
            o = orig_of[v]
            sub = df[df.org.isin([v, o, "solitary", "hierarchy"])]
            d = paired(sub, v, o, val)
            row = {"env": env, "version": v, "original": o, "cells": len(d),
                   "objective": d.groupby("mission")["diff"].mean().mean() if len(d) else np.nan,
                   "mean": sub[sub.org == v][val].mean(), "orig_mean": sub[sub.org == o][val].mean(),
                   "minus_solitary": paired(sub, v, "solitary", val)["diff"].mean(),
                   "minus_hierarchy": paired(sub, v, "hierarchy", val)["diff"].mean(),
                   "cost": sub[sub.org == v].cost.mean(), "orig_cost": sub[sub.org == o].cost.mean(),
                   "parse_failures": (sub[sub.org == v].parse_failures.sum() / max(1, sub[sub.org == v].calls.sum()))}
            if env == "NatureEnv":
                for fam in FAMILIES:
                    dd = paired(sub[sub.family == fam], v, o, val)
                    row[f"d_{fam}"] = dd.groupby("mission")["diff"].mean().mean() if len(dd) else np.nan
            rows.append(row)
    return rows


def cmd_dev(a):
    ne, re_ = dev_frames()
    rows = dev_rows(ne, re_)
    print("| world | version | original | cells | objective (version - original) | version mean | original mean | "
          "minus solitary | minus coordinator | nest | forage | compete | migrate | $/episode (original) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        fam = " | ".join(f"{r.get('d_' + f, np.nan):+.3f}" if np.isfinite(r.get('d_' + f, np.nan)) else "-"
                         for f in FAMILIES)
        print(f"| {r['env']} | {r['version']} | {r['original']} | {r['cells']} | {r['objective']:+.3f} | {r['mean']:.3f} | "
              f"{r['orig_mean']:.3f} | {r['minus_solitary']:+.3f} | {r['minus_hierarchy']:+.3f} | {fam} | "
              f"{r['cost']:.4f} ({r['orig_cost']:.4f}) |")
    if a.missions:
        for env, df, val, reg in (("NatureEnv", ne, "norm", nfix.ORIGINAL),):
            for v, o in reg.items():
                d = paired(df, v, o, val)
                if len(d):
                    print(f"\n{v} - {o} by mission:")
                    print(d.groupby("mission")["diff"].mean().round(3).to_string())
        from natureswarm.rescueenv import fixes as rfix
        for v, o in rfix.ORIGINAL.items():
            d = paired(re_, v, o, "score")
            if len(d):
                print(f"\n{v} - {o} by mission (RescueEnv):")
                print(d.groupby("mission")["diff"].mean().round(3).to_string())
    (OUT / "dev_scores.json").write_text(json.dumps(rows, indent=1, default=float))
    from natureswarm.rescueenv import fixes as rfix
    for k in sorted({v.split("-v")[1] for v in list(nfix.VERSIONS) + list(rfix.VERSIONS)}):
        fz = {"nature": {d: f"{d}-v{k}" for d in NE_DESIGNS if f"{d}-v{k}" in nfix.VERSIONS},
              "rescue": {d: f"{d}-v{k}" for d in RE_DESIGNS if f"{d}-v{k}" in rfix.VERSIONS}}
        print(f"\nMechanism diagnostics on the development cells, versions v{k}:")
        print("\n".join(mechanism_rows(ne, re_, fz)))


# ----------------------------------------------------------------------------- audit (replays from the call cache)
class _CacheMiss(RuntimeError):
    pass


def _cache_client():
    from natureswarm.llm import LLMClient

    class CacheOnly(LLMClient):
        def __init__(self):
            super().__init__(api_key="cache-only", max_concurrency=8)

        def _read_cache(self, key):
            r = super()._read_cache(key)
            if r is None:
                raise _CacheMiss(key[:12])
            return r

        def _request(self, *a, **k):
            raise _CacheMiss("blocked")
    return CacheOnly()


class _Recorder(DecisionEngine):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.decisions = []

    def run(self, decisions):
        out = super().run(decisions)
        for d in out:
            self.decisions.append({"agent": d.agent, "tick": d.tick, "prompt": d.prompt, "reply": d.raw,
                                   "out": dict(d.out), "fields": list(d.fields)})
        return out


def _same(a, b) -> bool:
    def sub(a, b):
        if isinstance(b, dict):
            return isinstance(a, dict) and all(k in a and sub(a[k], v) for k, v in b.items())
        return a == b
    return sub(json.loads(json.dumps(a)), b)


def replay_nature(model, mission, org, seed, hook=None):
    from natureswarm.natureenv.common import ORGS
    from natureswarm.natureenv.missions import make
    rec = json.loads(Path(f"experiments/nc/main/{model.replace('/', '_')}/{mission}/{org}/s{seed}.json").read_text())
    eng = _Recorder(_cache_client(), model, temperature=0.7, base_seed=seed, thinking=default_thinking(model))
    opp = DecisionEngine(_cache_client(), model, temperature=0.7, base_seed=seed + 7919, thinking=default_thinking(model))
    m = make(mission, ORGS[org], eng, seed, opp_engine=opp)
    log = hook(m) if hook else None
    res = m.run()
    if not _same(res, rec["result"]) or eng.calls != rec["llm"]["calls"]:
        raise RuntimeError(f"replay of {model}/{mission}/{org}/s{seed} differs from the stored episode")
    return m, res, eng, log


def replay_rescue(model, mission, org, seed):
    from natureswarm.rescueenv.missions import make
    from natureswarm.rescueenv.orgs import ORGS
    from natureswarm.rescueenv.run import MAX_OUTPUT, thinking_for
    rec = json.loads(Path(f"experiments/nc/rescue_main/{model.replace('/', '_')}/{mission}/{org}/s{seed}.json").read_text())
    eng = _Recorder(_cache_client(), model, temperature=0.7, base_seed=seed, thinking=thinking_for(model),
                    max_output_tokens=MAX_OUTPUT)
    m = make(mission, ORGS[org], eng, seed)
    res = m.run()
    if not _same(res, rec["result"]) or eng.calls != rec["llm"]["calls"]:
        raise RuntimeError(f"replay of {model}/{mission}/{org}/s{seed} differs from the stored episode")
    return m, res, eng


def _opts(prompt: str) -> dict:
    import re
    o = {}
    for line in prompt.split("\n"):
        mm = re.match(r"(\d+)\. (.*)", line)
        if mm:
            o[int(mm.group(1))] = mm.group(2)
    return o


def audit_nest_bee(models) -> dict:
    """Bee nest-site selection: rating noise, the crowd count, signal against rating, and every quorum event."""
    from scipy.stats import spearmanr

    def hook(m):
        log = []
        ov = m.visit_decisions

        def visit_decisions(rnd, moves):
            decs, counts = ov(rnd, moves)
            log.append((rnd, [(s.aid, s.location, bool(s.recruited_by), d.out.get("rating"), d.out.get("signal"))
                              for s, d in decs], dict(counts)))
            return decs, counts
        m.visit_decisions = visit_decisions
        return log
    out = {}
    for model in models:
        V, Q, F = [], [], {}
        for mission in [x for x in NATURE_STD if x.startswith("nest")]:
            for seed in (0, 1, 2):
                m, res, eng, log = replay_nature(model, mission, "bee", seed, hook)
                qs = {s.sid: s.q for s in m.sites}
                rank = {sid: r for r, (sid, _) in enumerate(sorted(qs.items(), key=lambda kv: -kv[1]))}
                for rnd, rows, counts in log:
                    for aid, loc, follow, rating, signal in rows:
                        if m.sites[loc].available and rating is not None:
                            V.append((rating, signal, qs[loc], counts.get(loc, 1) - 1))
                for d in eng.decisions:                     # nest decisions: follow an advertisement or not
                    pr = d["prompt"]
                    if "You are at the nest" not in pr or "Advertisements you watched" not in pr:
                        continue
                    import re
                    own = [float(x) for x in re.findall(r"Your current preference: [^(]*\((\d+)/10\)", pr)]
                    ads = [float(x) for x in re.findall(r"strength (\d+) of 10", pr.split("Options:")[0])]
                    if not ads:
                        continue
                    best_ad, mine = max(ads), (own[0] if own else 0.0)
                    band = "ad above own + 2" if best_ad > mine + 2 else "ad below own - 2" if best_ad < mine - 2 else "similar"
                    chosen = _opts(pr).get(d["out"]["decision"], "")
                    F.setdefault(band, [0, 0])
                    F[band][0] += int(chosen.startswith("Follow an advertisement"))
                    F[band][1] += 1
                if res["how"] == "quorum":
                    rnd = res["decision_round"] - 1
                    here = [r for rr, rows, _ in log if rr == rnd for aid, loc, f, r, sg in rows if loc == res["chosen"]]
                    here = [r or 0 for r in here]
                    Q.append({"mission": mission, "seed": seed, "round": rnd + 1, "rank": rank[res["chosen"]],
                              "n_sites": len(qs), "score": res["score"], "present": len(here),
                              "below7": sum(1 for r in here if r < 7), "supporters": sum(1 for r in here if r >= 7),
                              "ratings": here})
        r, sg, q, n = (np.array([v[i] if v[i] is not None else np.nan for v in V], float) for i in range(4))
        X = np.column_stack([np.ones(len(r)), q, n])
        b = np.linalg.lstsq(X, r, rcond=None)[0]
        ok = ~np.isnan(sg)
        out[model] = {"inspections": len(V), "spearman_rating_quality": float(spearmanr(r, q)[0]),
                      "rating_per_other_scout": float(b[2]), "share_signal_above_rating": float((sg[ok] > r[ok]).mean()),
                      "quorums": len(Q), "quorum_by_round2": sum(1 for x in Q if x["round"] <= 2),
                      "quorum_not_best": sum(1 for x in Q if x["rank"] > 0),
                      "quorum_with_dissent": sum(1 for x in Q if x["below7"] > 0),
                      "quorum_failing_supporter_rule": sum(1 for x in Q if x["supporters"] < 5),
                      "mean_score_quorum_by_round2": float(np.mean([x["score"] for x in Q if x["round"] <= 2] or [np.nan])),
                      "mean_score_quorum_later": float(np.mean([x["score"] for x in Q if x["round"] > 2] or [np.nan])),
                      "follow_rate_by_band": F, "events": Q}
    return out


def audit_forage(models) -> dict:
    """Foraging (bee and ant): signal against load; empty trips and the marks laid after them; trails: marks against
    the agent's own shortest known path; and one quote of an ant marking an exhausted patch."""
    import re
    from scipy.stats import spearmanr
    out = {}
    for org in ("bee", "ant"):
        for model in models:
            sig, load, n_ret, n_empty, marked_empty, conflict, followed, own = [], [], 0, 0, 0, 0, 0, 0
            quote = None
            for mission in [x for x in NATURE_STD if x.startswith(("forage", "trail"))]:
                for seed in (0, 1, 2):
                    m, res, eng, _ = replay_nature(model, mission, org, seed)
                    for d in eng.decisions:
                        p = d["prompt"]
                        mm = re.search(r"You brought back ([\d.]+) units; ([^\n]*)", p)
                        s = d["out"].get("signal")
                        if mm and not mission.startswith("trail"):
                            n_ret += 1
                            if s is not None:
                                sig.append(s)
                                load.append(float(mm.group(1)))
                            if float(mm.group(1)) == 0 and "exhausted" in mm.group(2):
                                n_empty += 1
                                marked_empty += int((s or 0) >= 1)
                                if org == "ant" and (s or 0) >= 5 and quote is None:
                                    quote = {"mission": mission, "seed": seed, "agent": d["agent"], "tick": d["tick"],
                                             "last": mm.group(0), "reply": d["reply"][-400:]}
                        if mission.startswith("trail") and org == "ant":
                            known = {nm.strip(): int(t) for nm, t in
                                     re.findall(r"Take the (path [^(]*?) \(your last trip there took (\d+) ticks\)", p)}
                            marks = {nm.strip(): float(v) for nm, v in
                                     re.findall(r"- marks toward the (path [^:]*): mark strength ([\d.]+)", p)}
                            ch = re.match(r"Take the (path [^(]*?)( \(|$)", _opts(p).get(d["out"]["decision"], ""))
                            if ch and len(known) >= 2 and marks:
                                short, strong = min(known, key=known.get), max(marks, key=marks.get)
                                if strong != short:
                                    conflict += 1
                                    followed += int(ch.group(1).strip() == strong)
                                    own += int(ch.group(1).strip() == short)
            row = {"returns": n_ret, "empty_returns": n_empty, "marked_after_empty": marked_empty,
                   "spearman_signal_load": float(spearmanr(sig, load)[0]) if sig else None}
            if org == "ant":
                row.update({"trail_conflicts": conflict, "followed_marks": followed, "own_shortest": own, "quote": quote})
            out[f"{org}/{model}"] = row
    return out


def audit_migrate(models) -> dict:
    """Flock and bee migration: what a bird does with the social headings it is shown, by its own certainty."""
    import math
    import re
    from natureswarm.natureenv.common import COMPASS16
    deg = {c: i * 22.5 for i, c in enumerate(COMPASS16)}

    def ad(a, b):
        x = abs(a - b) % 360
        return min(x, 360 - x)

    def cm(hs):
        x = sum(math.sin(math.radians(h)) for h in hs)
        y = sum(math.cos(math.radians(h)) for h in hs)
        return (math.degrees(math.atan2(x, y)) + 360) % 360
    out = {}
    for org in ("bee", "ant"):
        for model in models:
            sig = {}
            for mission in [x for x in NATURE_STD if x.startswith("migrate")]:
                for seed in (0, 1, 2):
                    m, res, eng, _ = replay_nature(model, mission, org, seed)
                    for d in eng.decisions:
                        mc = re.search(r"you are (fairly sure|unsure) of it", d["prompt"])
                        key = "sees the goal" if "You can now see the wintering grounds" in d["prompt"] else (
                            mc.group(1) if mc else "other")
                        if d["out"].get("signal") is not None and d["out"]["decision"] != 17:
                            sig.setdefault(key, []).append(d["out"]["signal"])
            out[f"signal by certainty/{org}/{model}"] = {k: [len(v), float(np.mean(v))] for k, v in sig.items()}
    for org in ("flock", "bee"):
        for model in models:
            cnt = {}
            quote = None
            for mission in [x for x in NATURE_STD if x.startswith("migrate")]:
                for seed in (0, 1, 2):
                    m, res, eng, _ = replay_nature(model, mission, org, seed)
                    for d in eng.decisions:
                        p, k = d["prompt"], d["out"]["decision"]
                        mc = re.search(r"lie toward the ([a-z-]+); you are (fairly sure|unsure)", p)
                        if k == 17 or not mc:
                            continue
                        own, sure, ch = deg[mc.group(1)], mc.group(2), (k - 1) * 22.5
                        rx = r"flying ([a-z-]+)" if org == "flock" else r"urges flying ([a-z-]+)"
                        nb = [deg[h] for h in re.findall(rx, p)]
                        if not nb:
                            continue
                        mean = cm(nb)
                        far = ad(own, mean) >= 45
                        key = ("own cue" if ad(ch, own) < 1 else
                               "near the social mean" if ad(ch, mean) <= 11.25 else
                               "copies one heading" if any(ad(ch, h) < 1 for h in nb) else "other")
                        c = cnt.setdefault(f"{sure}/{'far' if far else 'near'}", {})
                        c[key] = c.get(key, 0) + 1
                        if (org == "flock" and sure == "unsure" and key == "copies one heading" and far and quote is None
                                and len(nb) >= 2):
                            quote = {"mission": mission, "seed": seed, "agent": d["agent"], "tick": d["tick"],
                                     "shown": p.split("Choose your heading")[0][-450:], "reply": d["reply"][-350:]}
            out[f"{org}/{model}"] = {"by_stratum": cnt, "quote": quote}
    return out


def audit_rescue(models) -> dict:
    """RescueEnv: what follows a drone's choice of a site it learned of through its design (stored episodes of the four
    main-grid models), the threshold drones' decisions right after finding victims (replayed), and wolf flanks."""
    import re
    from collections import Counter, defaultdict
    nxt = defaultdict(Counter)
    for f in glob("experiments/nc/rescue_main/*/*/*/s*.json"):
        if "mimo" in f:
            continue
        org = Path(f).parts[-2]
        ch = json.loads(Path(f).read_text())["result"]["choices"]
        by = defaultdict(list)
        for c in ch:
            by[c[1]].append(c)
        for cs in by.values():
            for a, b in zip(cs, cs[1:]):
                nxt[(org, a[3] + ("/" + a[4] if a[4] else ""))][b[2]] += 1
    social = {}
    for (org, kind), c in nxt.items():
        if kind in ("follow",) or (kind.startswith("site/") and kind != "site/self"):
            tot = sum(c.values())
            social[f"{org} {kind}"] = {"n": tot, "empty": c["empty"], "end_of_marks": c["marks"],
                                       "found": c["found"]}
    first = {}
    for org in ("solitary", "threshold", "ant", "slime"):
        fr = [json.loads(Path(f).read_text())["result"]["first_rescue"] or 60
              for f in glob(f"experiments/nc/rescue_main/*/*/{org}/s*.json") if "mimo" not in f]
        first[org] = float(np.mean(fr))
    found = {}
    for org in ("threshold", "solitary"):
        for model in models:
            c = Counter()
            quote = None
            for mission in RESCUE_STD:
                for seed in (0, 1, 2):
                    m, res, eng = replay_rescue(model, mission, org, seed)
                    for d in eng.decisions:
                        p = d["prompt"]
                        if "Since your last decision: " not in p:
                            continue
                        why = p.split("Since your last decision: ")[1].split("\n")[0]
                        if "You found the site" not in why:
                            continue
                        own = re.findall(r"You found the site ([^:]*):", why)
                        chosen = _opts(p).get(d["out"]["decision"], "")
                        kind = ("rescue" if any(chosen.startswith(f"Go to the site {x} and rescue") for x in own) else
                                "search" if chosen.startswith("Search") else "other")
                        c[kind] += 1
                        if org == "threshold" and kind == "search" and quote is None and "threshold" in d["reply"]:
                            quote = {"mission": mission, "seed": seed, "agent": d["agent"], "tick": d["tick"],
                                     "why": why, "stimuli": [x for x in p.split("\n") if "stimul" in x or "thresholds" in x],
                                     "reply": d["reply"][-350:]}
            found[f"{org}/{model}"] = {**dict(c), "quote": quote}
            if org == "threshold":                # search decisions that went to the one area the base names
                posted = Counter()
                for mission in RESCUE_STD:
                    for seed in (0, 1, 2):
                        m, res, eng = replay_rescue(model, mission, org, seed)
                        for d in eng.decisions:
                            p = d["prompt"]
                            mm = re.search(r"The least searched area known to the base: the ([a-z -]+) area", p)
                            chosen = _opts(p).get(d["out"]["decision"], "")
                            if not chosen.startswith("Search the"):
                                continue
                            area = re.match(r"Search the ([a-z -]+) area", chosen).group(1)
                            key = "posted area" if mm and area == mm.group(1) else "other area"
                            posted[key] += 1
                            if d["tick"] == 0:
                                posted["tick 0, " + key] += 1
                found[f"threshold search/{model}"] = dict(posted)
    wolf = {}
    for model in models:
        c = Counter()
        for mission in RESCUE_STD:
            for seed in (0, 1, 2):
                m, res, eng = replay_rescue(model, mission, "wolf", seed)
                for d in eng.decisions:
                    o = _opts(d["prompt"])
                    if any("your pack-mate is searching it" in v for v in o.values()):
                        role = "lead" if d["agent"] % 2 == 0 else "flank"
                        c[f"{role} {'same area' if 'your pack-mate is searching it' in o.get(d['out']['decision'], '') else 'other'}"] += 1
        wolf[model] = dict(c)
    return {"social_choice_outcomes": social, "first_rescue_tick": first, "after_finding_victims": found, "wolf": wolf}


def cmd_devcheck(a):
    """Replays of development episodes of the fixed designs from the call cache, for the checks in dev_log.md: the share
    of threshold2 search decisions that went to the one area the base names as least searched."""
    import re
    from collections import Counter
    from natureswarm.rescueenv import fixes as rfix
    from natureswarm.rescueenv.run import MAX_OUTPUT, thinking_for
    out = {}
    for ver in [v for v in rfix.VERSIONS if v.startswith("threshold2")]:
        for model in DEV_MODELS:
            c = Counter()
            for mission in RESCUE_STD:
                for seed in (0, 1, 2):
                    path = DEV_R / model.replace("/", "_") / mission / ver / f"s{seed}.json"
                    if not path.exists():
                        continue
                    rec = json.loads(path.read_text())
                    eng = _Recorder(_cache_client(), model, temperature=0.7, base_seed=seed, thinking=thinking_for(model),
                                    max_output_tokens=MAX_OUTPUT)
                    m = rfix.make(mission, ver, eng, seed)
                    res = m.run()
                    if not _same(res, rec["result"]):
                        raise RuntimeError(f"replay of {path} differs from the stored episode")
                    for d in eng.decisions:
                        pr = d["prompt"]
                        mm = re.search(r"The least searched area known to the base: the ([a-z -]+) area", pr)
                        chosen = _opts(pr).get(d["out"]["decision"], "")
                        if not chosen.startswith("Search the"):
                            continue
                        area = re.match(r"Search the ([a-z -]+) area", chosen).group(1)
                        key = "posted area" if mm and area == mm.group(1) else "other area"
                        c[key] += 1
                        if d["tick"] == 0:
                            c["tick 0, " + key] += 1
            out[f"{ver}/{model}"] = dict(c)
    (OUT / "dev_checks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def cmd_audit(a):
    stats = {"nest_bee": audit_nest_bee(DEV_MODELS), "forage": audit_forage(DEV_MODELS),
             "migrate": audit_migrate(DEV_MODELS), "rescue": audit_rescue(DEV_MODELS)}
    (OUT / "audit_stats.json").write_text(json.dumps(stats, indent=1, default=float))
    print(json.dumps({k: (v if k != "nest_bee" else {m: {x: y for x, y in r.items() if x != "events"}
                                                      for m, r in v.items()}) for k, v in stats.items()},
                     indent=1, default=float)[:20000])


# ----------------------------------------------------------------------------- freeze
def fingerprint() -> dict:
    """SHA-256 of the files that define the fixed designs, and of their outcomes under the uniformly random policy on
    every confirmation mission (seed 3 and seed 0); it changes if any shared mission code they run on changes."""
    from natureswarm.natureenv.run import random_policy
    from natureswarm.rescueenv import fixes as rfix
    from natureswarm.rescueenv.run import random_policy as rrandom
    out = {"files": {f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
                     for f in ("natureenv/fixes.py", "rescueenv/fixes.py")}}
    h = hashlib.sha256()
    for v in sorted(nfix.VERSIONS):
        for mission in NATURE_STD:
            for seed in (3, 0):
                m = nfix.make(mission, v, DecisionEngine(None, "fake", policy=random_policy, base_seed=seed), seed,
                              opp_engine=DecisionEngine(None, "fake", policy=random_policy, base_seed=seed + 7919))
                r = m.run()
                h.update(json.dumps([v, mission, seed, r.get("score"), r.get("food"), r.get("share")],
                                    default=str).encode())
    for v in sorted(rfix.VERSIONS):
        for mission in RESCUE_STD:
            for seed in (3, 0):
                m = rfix.make(mission, v, DecisionEngine(None, "fake", policy=rrandom, base_seed=seed), seed)
                r = m.run()
                h.update(json.dumps([v, mission, seed, r["score"], r["rescued"], r["counts"]], default=str).encode())
    out["behaviour"] = h.hexdigest()
    return out


def cmd_fingerprint(a):
    print(json.dumps(fingerprint(), indent=1))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "dev", "audit", "devcheck", "fingerprint", "confirm", "figure"])
    ap.add_argument("--env", default="nature", choices=["nature", "rescue"])
    ap.add_argument("--orgs", default="")
    ap.add_argument("--models", default="gemini-2.5-flash-lite,gemini-3.1-flash-lite")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--missions", default="std")
    ap.add_argument("--out", default=str(DEV_N))
    ap.add_argument("--parallel", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--retries", type=int, default=30, help="retries per call (HTTP 429 back-off)")
    ap.add_argument("--skip-in", default="", help="comma-separated roots whose existing episodes are reused")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    if a.cmd in ("plan", "run"):
        return cmd_run(a)
    if a.cmd == "dev":
        a.missions = a.missions != "std"
        return cmd_dev(a)
    if a.cmd == "fingerprint":
        return cmd_fingerprint(a)
    if a.cmd == "audit":
        return cmd_audit(a)
    if a.cmd == "devcheck":
        return cmd_devcheck(a)
    if a.cmd == "confirm":
        return cmd_confirm(a)
    if a.cmd == "figure":
        return cmd_confirm(a, figure_only=True)


# ----------------------------------------------------------------------------- confirmation
FROZEN_FILE = OUT / "frozen.json"          # {"nature": {"bee2": "bee2-vK", ...}, "rescue": {...}} written at the freeze
PAL = {"solitary": "#8a8a8a", "bee": "#e0a100", "ant": "#b5452f", "flock": "#2a78d6", "hierarchy": "#6b4fb5",
       "slime": "#1c5cab", "threshold": "#c2185b"}
LABEL = {"bee": "Bee", "ant": "Ant", "flock": "Flock", "slime": "Slime", "threshold": "Threshold",
         "solitary": "Solitary", "hierarchy": "Coordinator"}


def frozen() -> dict:
    return json.loads(FROZEN_FILE.read_text())


def nature_confirm(names: list) -> pd.DataFrame:
    parts = []
    for models, seeds in NE_BLOCKS:
        df = load_nature(models, seeds, NE_REF + names, NATURE_STD)
        if not df.empty:
            parts.append(normalize(df))            # the scale of each block comes from its own reference designs
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def rescue_confirm(names: list) -> pd.DataFrame:
    orgs = ["solitary", "hierarchy", "ant", "slime", "threshold"] + names
    return pd.concat([load_rescue(DEV_MODELS, [3, 4, 5], orgs, RESCUE_STD),
                      load_rescue(OR_MODELS, [0, 1, 2], orgs, RESCUE_STD)], ignore_index=True)


def _stats():
    import nc_design_confirm as dc            # the cluster bootstrap and mixed model of the roost confirmation
    return dc


def run_tests(ne: pd.DataFrame, re_: pd.DataFrame, fz: dict, B: int) -> tuple:
    dc = _stats()
    from natureswarm.rescueenv import fixes as rfix
    prim, sec = [], []
    for env, df, val, names, orig in (("NatureEnv", ne, "norm", fz["nature"], nfix.ORIGINAL),
                                      ("RescueEnv", re_, "score", fz["rescue"], rfix.ORIGINAL)):
        for design, ver in names.items():
            o = orig[ver]
            d = paired(df, ver, o, val)
            r = dc.one_test(d, 0.0, B) if len(d) else {}
            prim.append({"env": env, "design": design, "version": ver, "vs": o, **r})
            for ref in ("solitary", "hierarchy"):
                d2 = paired(df, ver, ref, val)
                r2 = dc.two_sided(d2, B) if len(d2) else {}
                sec.append({"env": env, "design": design, "version": ver, "vs": ref, **r2})
    for fam in (prim, sec):
        for key in ("p_boot", "p_t"):
            adj = dc.holm([x.get(key, np.nan) for x in fam])
            for x, q in zip(fam, adj):
                x[key + "_holm"] = q
    for x in prim:
        b, t = x.get("p_boot_holm", 1) < 0.05, x.get("p_t_holm", 1) < 0.05
        x["holds"] = bool(b and t)
        x["verdict"] = ("held" if b and t else "held under the bootstrap only" if b else
                        "held under the mixed model only" if t else "not held")
    return prim, sec


def _ci(x):
    lo, hi = boot_ci(x)
    return f"{np.mean(x):+.3f} [{lo:+.3f}, {hi:+.3f}]"


def mechanism_rows(ne: pd.DataFrame, re_: pd.DataFrame, fz: dict) -> list:
    """Diagnostics of what each fix changes, per design on the confirmation cells (descriptive)."""
    out = []
    nest = ne[ne.family == "nest"]
    for o in ["bee", fz["nature"].get("bee2")]:
        sub = nest[nest.org == o]
        if len(sub):
            out.append(f"- Nest-site selection, {o}: quorum decisions {sub.how.eq('quorum').mean():.2f} of episodes, "
                       f"decision round {sub.decision_round.mean():.2f}, best cavity chosen {sub.best_chosen.mean():.2f}, "
                       f"score {sub.score.mean():.3f}, calls per episode {sub.calls.mean():.1f}.")
    mig = ne[ne.family == "migrate"]
    for o in ["flock", fz["nature"].get("flock2"), "bee", fz["nature"].get("bee2"), "ant", fz["nature"].get("ant2"),
              "solitary", "hierarchy"]:
        sub = mig[mig.org == o]
        if len(sub):
            out.append(f"- Migration, {o}: fraction arrived {sub.score.mean():.3f}, birds lost to hawks "
                       f"{sub.lost.mean():.2f}, mean nearest-neighbour distance {sub.cohesion.mean():.2f}.")
    for o in ["ant", fz["rescue"].get("ant2"), "slime", fz["rescue"].get("slime2"), "threshold",
              fz["rescue"].get("threshold2"), "solitary"]:
        sub = re_[re_.org == o]
        if not len(sub):
            continue
        social = empty = marks = follow = 0
        for ch in sub.choices:
            from collections import defaultdict
            by = defaultdict(list)
            for c in ch:
                by[c[1]].append(c)
            for cs in by.values():
                for a_, b_ in zip(cs, cs[1:]):
                    if a_[3] == "site" and a_[4] not in ("self", ""):
                        social += 1
                        empty += int(b_[2] == "empty")
                    if a_[3] == "follow":
                        follow += 1
                        marks += int(b_[2] == "marks")
        extra = (f"; choices of a site learned from the design {social}, of which {empty / max(1, social):.2f} found it "
                 f"empty" if social else "")
        extra += (f"; mark-following choices {follow}, of which {marks / max(1, follow):.2f} ended at the end of the marks"
                  f" with nothing found" if follow else "")
        out.append(f"- RescueEnv, {o}: rescued {sub.score.mean():.3f}, first rescue at tick {sub['first'].fillna(60).mean():.1f}"
                   f", trails laid {sub.trails.mean():.1f} per episode{extra}.")
    return out


def render(ne, re_, fz, prim, sec, dev, B) -> str:
    from natureswarm.rescueenv import fixes as rfix
    L = [MD_HEAD, ""]
    L.append("Written by scripts/nc_design_fixes.py. Audit: paper_nc/notes/design_audit.md. Protocol and "
             "pre-registration: paper_nc/notes/prereg_design_fixes.md. Designs: natureenv/fixes.py (bee2, ant2, flock2) "
             "and rescueenv/fixes.py (ant2, slime2, threshold2); each keeps its original's channel and changes only what "
             "the audit names. Development: Gemini 2.5 and 3.1 Flash-Lite, seeds 0-2, the 24 NatureEnv and 8 RescueEnv "
             "missions. Confirmation: Gemini 2.5 and 3.1 Flash-Lite on held-out seeds 3-5 and gpt-oss 20B and Gemma 3 12B "
             "(models not used in development) on seeds 0-2. NatureEnv score: the normalized score (foraging food "
             "divided by the largest food of a reference design, solitary, bee, ant, flock or hierarchy, in the same "
             "mission and seed over the models of the block); RescueEnv: the fraction of victims rescued.")
    L.append("")
    L.append("### Summary")
    L.append("")
    held = [x for x in prim if x.get("holds")]
    parts = []
    for x in prim:
        if "cells" in x:
            parts.append(f"{x['env']} {x['design']} minus {x['vs']} {x['mean']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}] "
                         f"({x['cells']} cells)")
    boot = [x for x in prim if x.get("verdict") == "held under the bootstrap only"]
    L.append(f"Pre-registered primary predictions that held (both Holm-adjusted p values below 0.05): {len(held)} of "
             f"{len(prim)}" + (" (" + ", ".join(f"{x['env']} {x['design']}" for x in held) + ")" if held else "") + "; "
             f"held under the cluster bootstrap only: {len(boot)}"
             + (" (" + ", ".join(f"{x['env']} {x['design']}" for x in boot) + ")" if boot else "") + ". "
             "Mean paired differences on the confirmation cells with 95% cluster-bootstrap intervals: "
             + "; ".join(parts) + ".")
    L.append("")
    L.append("### Development history (development cells only)")
    L.append("")
    L.append("| world | version | original | cells | objective: version - original | version mean | original mean | "
             "minus solitary | minus coordinator | nest | forage | compete | migrate | parse failures | $/episode |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in dev:
        fam = " | ".join(f"{r['d_' + f]:+.3f}" if np.isfinite(r.get('d_' + f, np.nan)) else "-" for f in FAMILIES)
        L.append(f"| {r['env']} | {r['version']} | {r['original']} | {r['cells']} | {r['objective']:+.3f} | {r['mean']:.3f} | "
                 f"{r['orig_mean']:.3f} | {r['minus_solitary']:+.3f} | {r['minus_hierarchy']:+.3f} | {fam} | "
                 f"{r['parse_failures']:.3f} | {r['cost']:.4f} |")
    L.append("")
    L.append("Frozen versions: " + ", ".join(f"{k} = {v}" for k, v in {**{f'NatureEnv {k}': v for k, v in fz['nature'].items()},
                                                                       **{f'RescueEnv {k}': v for k, v in fz['rescue'].items()}}.items())
             + ". Code hashes and the behaviour fingerprint are in paper_nc/notes/prereg_design_fixes.md.")
    L.append("")
    L.append(f"### Pre-registered primary outcomes (fixed minus original; one-sided, margin 0; Holm over six; {B} resamples)")
    L.append("")
    L.append("| world | design | cells | mean [95% bootstrap CI] | p bootstrap (Holm) | mixed model estimate (SE) | "
             "p mixed model (Holm) | sign test wins/losses, p | verdict |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    dc = _stats()
    for x in prim:
        if "cells" not in x:
            L.append(f"| {x['env']} | {x['design']} - {x['vs']} | 0 | - | - | - | - | - | - |")
            continue
        L.append(f"| {x['env']} | {x['design']} - {x['vs']} | {x['cells']} | {x['mean']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}] | "
                 f"{dc.fp(x['p_boot'])} ({dc.fp(x['p_boot_holm'])}) | {x['lmm_est']:+.3f} ({x['lmm_se']:.3f}) | "
                 f"{dc.fp(x['p_t'])} ({dc.fp(x['p_t_holm'])}) | {x['wins']}/{x['losses']}, {dc.fp(x['p_sign'])} | "
                 f"{x['verdict']} |")
    L.append("")
    L.append("### Pre-registered secondary outcomes (two-sided; Holm over twelve)")
    L.append("")
    L.append("| world | comparison | cells | mean [95% bootstrap CI] | p bootstrap (Holm) | mixed model estimate (SE) | "
             "p mixed model (Holm) | wins/losses |")
    L.append("|---|---|---|---|---|---|---|---|")
    for x in sec:
        if "cells" not in x:
            continue
        L.append(f"| {x['env']} | {x['design']} - {LABEL.get(x['vs'], x['vs']).lower()} | {x['cells']} | {x['mean']:+.3f} "
                 f"[{x['lo']:+.3f}, {x['hi']:+.3f}] | {dc.fp(x['p_boot'])} ({dc.fp(x['p_boot_holm'])}) | "
                 f"{x['lmm_est']:+.3f} ({x['lmm_se']:.3f}) | {dc.fp(x['p_t'])} ({dc.fp(x['p_t_holm'])}) | "
                 f"{x['wins']}/{x['losses']} |")
    L.append("")
    # scores by family / mission and model
    L.append("### Confirmation scores (NatureEnv, normalized score; mean over cells)")
    L.append("")
    cols = ["solitary", "hierarchy"] + [c for d in NE_DESIGNS for c in (nfix.ORIGINAL[fz["nature"][d]], fz["nature"][d])]
    L.append("| family | " + " | ".join(cols) + " |")
    L.append("|---" * (len(cols) + 1) + "|")
    for fam in ["all"] + FAMILIES:
        sub = ne if fam == "all" else ne[ne.family == fam]
        L.append(f"| {fam} | " + " | ".join(f"{sub[sub.org == c].norm.mean():.3f}" for c in cols) + " |")
    L.append("")
    L.append("Paired difference fixed minus original by family (NatureEnv, mean [95% CI over cells]):")
    L.append("")
    L.append("| design | " + " | ".join(FAMILIES) + " |")
    L.append("|---" * 5 + "|")
    for d in NE_DESIGNS:
        v = fz["nature"][d]
        row = []
        for fam in FAMILIES:
            dd = paired(ne[ne.family == fam], v, nfix.ORIGINAL[v])
            row.append(_ci(dd["diff"]) if len(dd) else "-")
        L.append(f"| {d} | " + " | ".join(row) + " |")
    L.append("")
    L.append("By model (NatureEnv, fixed minus original, mean over missions and seeds):")
    L.append("")
    models = DEV_MODELS + OR_MODELS
    L.append("| design | " + " | ".join(MODEL_LABEL[m] for m in models) + " |")
    L.append("|---" * (len(models) + 1) + "|")
    for d in NE_DESIGNS:
        v = fz["nature"][d]
        dd = paired(ne, v, nfix.ORIGINAL[v])
        L.append(f"| {d} | " + " | ".join(f"{dd[dd.model == m]['diff'].mean():+.3f}" for m in models) + " |")
    L.append("")
    L.append("By mission (NatureEnv, fixed minus original, mean over the 12 cells):")
    L.append("")
    L.append("| mission | " + " | ".join(NE_DESIGNS) + " |")
    L.append("|---" * (len(NE_DESIGNS) + 1) + "|")
    for mission in NATURE_STD:
        row = []
        for d in NE_DESIGNS:
            v = fz["nature"][d]
            dd = paired(ne[ne.mission == mission], v, nfix.ORIGINAL[v])
            row.append(f"{dd['diff'].mean():+.3f}" if len(dd) else "-")
        L.append(f"| {mission} | " + " | ".join(row) + " |")
    L.append("")
    L.append("### Confirmation scores (RescueEnv, rescued fraction; mean over cells)")
    L.append("")
    rcols = ["solitary", "hierarchy"] + [c for d in RE_DESIGNS for c in (rfix.ORIGINAL[fz["rescue"][d]], fz["rescue"][d])]
    L.append("| mission | " + " | ".join(rcols) + " |")
    L.append("|---" * (len(rcols) + 1) + "|")
    for mission in ["all"] + RESCUE_STD:
        sub = re_ if mission == "all" else re_[re_.mission == mission]
        L.append(f"| {mission} | " + " | ".join(f"{sub[sub.org == c].score.mean():.3f}" for c in rcols) + " |")
    L.append("")
    L.append("By model (RescueEnv, fixed minus original):")
    L.append("")
    L.append("| design | " + " | ".join(MODEL_LABEL[m] for m in models) + " |")
    L.append("|---" * (len(models) + 1) + "|")
    for d in RE_DESIGNS:
        v = fz["rescue"][d]
        dd = paired(re_, v, rfix.ORIGINAL[v], "score")
        L.append(f"| {d} | " + " | ".join(f"{dd[dd.model == m]['diff'].mean():+.3f}" for m in models) + " |")
    L.append("")
    L.append("### Mechanism diagnostics (confirmation cells, descriptive)")
    L.append("")
    L += mechanism_rows(ne, re_, fz)
    L.append("")
    L.append("### Calls, tokens, parse failures and cost (confirmation cells)")
    L.append("")
    L.append("| world | design | episodes | calls/episode | input tokens | output tokens | parse failures (share of calls) | $/episode |")
    L.append("|---|---|---|---|---|---|---|---|")
    for env, df, names in (("NatureEnv", ne, cols), ("RescueEnv", re_, rcols)):
        for c in names:
            sub = df[df.org == c]
            if len(sub):
                L.append(f"| {env} | {c} | {len(sub)} | {sub.calls.mean():.1f} | {sub.in_tok.mean():.0f} | {sub.out_tok.mean():.0f} | "
                         f"{sub.parse_failures.sum() / max(1, sub.calls.sum()):.3f} | {sub.cost.mean():.4f} |")
    L.append("")
    spend = api_spend()
    L.append(f"Live API spend of this study (runner logs in experiments/nc/design_fixes, calls not served from the cache): "
             f"${spend['total']:.2f} (development ${spend['dev']:.2f}, confirmation ${spend['confirm']:.2f}, pilots "
             f"${spend['pilot']:.2f}; the pilot probes of the prompt wording are in experiments/nc/design_fixes/pilot_probes.md).")
    L.append("")
    L.append("Figure: paper_nc/figures/fig_fixes.pdf/png.")
    return "\n".join(L) + "\n"


def api_spend() -> dict:
    out = {"dev": 0.0, "confirm": 0.0, "pilot": 0.0}
    for f in glob(str(OUT / "*.log")) + glob(str(OUT / "_pilot*/*.log")):
        name = Path(f).name
        key = "pilot" if "pilot" in f else "confirm" if name.startswith("confirm") else "dev" if name.startswith("dev") else None
        if key is None:
            continue
        for line in Path(f).read_text().splitlines():
            if line.startswith("done ") and "llm {" in line:
                out[key] += json.loads(line.split("llm ", 1)[1]).get("api_cost_usd", 0.0)
    out["total"] = sum(out.values())
    return out


def write_md(text: str):
    md = Path("experiments/RESULTS_NC.md")
    body = md.read_text()
    if MD_HEAD in body:
        head, rest = body.split(MD_HEAD, 1)
        nxt = rest.find("\n## ")
        body = head + text + (rest[nxt + 1:] if nxt >= 0 else "")
    else:
        body = body.rstrip("\n") + "\n\n" + text
    md.write_text(body)


def figure(ne, re_, fz, prim, out: str = str(fig_out() / "fig_fixes")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from natureswarm.rescueenv import fixes as rfix
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "legend.fontsize": 6, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": 0.6})
    fig = plt.figure(figsize=(180 / 25.4, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.0, 1.15], wspace=0.75)

    def panel(ax, letter, title):
        ax.set_title(title, loc="left", fontsize=7)
        ax.text(-0.22, 1.06, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")

    # a, b: mean score of solitary, coordinator, each original and its fixed version (confirmation cells)
    for k, (env, df, val, names, orig, designs) in enumerate(
            (("NatureEnv", ne, "norm", fz["nature"], nfix.ORIGINAL, NE_DESIGNS),
             ("RescueEnv", re_, "score", fz["rescue"], rfix.ORIGINAL, RE_DESIGNS))):
        ax = fig.add_subplot(gs[0, k])
        panel(ax, "ab"[k], f"{env}: score on held-out cells")
        rows = [("solitary", "Solitary", PAL["solitary"], "o", True), ("hierarchy", "Coordinator", PAL["hierarchy"], "o", True)]
        for d in designs:
            v = names[d]
            o = orig[v]
            rows += [(o, LABEL[o], PAL[o], "o", False), (v, LABEL[o] + " fixed", PAL[o], "o", True)]
        for i, (org, lab, col, mk, filled) in enumerate(rows):
            x = df[df.org == org][val].dropna()
            if not len(x):
                continue
            lo, hi = boot_ci(x)
            y = len(rows) - 1 - i
            ax.plot([lo, hi], [y, y], color=col, lw=1.0)
            ax.plot([x.mean()], [y], marker=mk, ms=4, mec=col, mfc=col if filled else "white", mew=0.9)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[1] for r in rows][::-1])
        ax.set_xlabel("normalized score" if env == "NatureEnv" else "fraction rescued")
        lo_, hi_ = ax.get_xlim()
        ax.set_xlim(lo_, hi_ + 0.08 * (hi_ - lo_))
        ax.grid(axis="x", lw=0.3, color="#dddddd")
    # c: paired difference fixed - original with 95% bootstrap CI, overall and by NatureEnv family
    ax = fig.add_subplot(gs[0, 2])
    panel(ax, "c", "Fixed minus original (paired)")
    rows = []                                  # top to bottom: each design overall, then its NatureEnv families
    for x in prim:
        if "cells" not in x:
            continue
        rows.append((f"{x['design']} ({x['env'][:-3]})", x["mean"], x["lo"], x["hi"], PAL[x["vs"]], True))
        if x["env"] == "NatureEnv":
            for fam in FAMILIES:
                dd = paired(ne[ne.family == fam], x["version"], x["vs"])
                if len(dd):
                    lo, hi = boot_ci(dd["diff"])
                    rows.append((f"{fam}", dd["diff"].mean(), lo, hi, PAL[x["vs"]], False))
    labels = []
    for i, (lab, m, lo, hi, col, main) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([lo, hi], [y, y], color=col, lw=1.2 if main else 0.7, alpha=1.0 if main else 0.6)
        ax.plot([m], [y], "o", ms=4 if main else 2.5, mfc=col if main else "white", mec=col, mew=0.7)
        labels.append(lab)
    labels = labels[::-1]
    ax.axvline(0, color="#444444", lw=0.6)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("paired difference")
    ax.grid(axis="x", lw=0.3, color="#dddddd")
    fig.subplots_adjust(left=0.1, right=0.99, top=0.9, bottom=0.15)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=300)
    plt.close(fig)


def cmd_confirm(a, figure_only=False):
    fz = frozen()
    ne = nature_confirm(list(fz["nature"].values()))
    re_ = rescue_confirm(list(fz["rescue"].values()))
    prim, sec = run_tests(ne, re_, fz, a.boot)
    devne, devre = dev_frames()
    dev = dev_rows(devne, devre)
    figure(ne, re_, fz, prim)
    if figure_only:
        return
    text = render(ne, re_, fz, prim, sec, dev, a.boot)
    write_md(text)
    (OUT / "confirm_tests.json").write_text(json.dumps({"primary": prim, "secondary": sec}, indent=1, default=float))
    print(text)


if __name__ == "__main__":
    main()
