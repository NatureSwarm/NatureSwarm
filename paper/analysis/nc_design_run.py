#!/usr/bin/env python3
"""Runner for the developed nature-inspired designs (registrations/design_dev_protocol.md and
registrations/prereg_confirm_nature.md): roost versions in NatureEnv (natureenv/roost.py) and RescueEnv
(rescueenv/roost.py), and any missing comparator cells (standard designs, through the standard runners).

Episodes are written in the format of natureenv.run / rescueenv.run: <out>/<model>/<mission>/<org>/s<seed>.json and a
decision log next to it; an existing episode file is never rerun (resume).

  python3 scripts/nc_design_run.py run --env nature --orgs roost-v1 --models gemini-2.5-flash-lite --seeds 0 \
      --missions dev --out experiments/nc/design_dev            # pilot
  python3 scripts/nc_design_run.py run --env rescue --orgs roost-v1 --missions dev --seeds 0,1,2 \
      --out experiments/nc/design_dev/rescue
Mission keywords: NatureEnv 'std' (the 24 standard missions), 'dev' (std + nest-k7-liars + trail-block-early),
'fragile' (nest-k7-liars, trail-block-early); scaling missions (nest-k7-static, migrate-f10-hawks, forage-dense of
natureenv/scaling.py) run with --n-agents and the scaling label 'scale'. RescueEnv 'dev' (rescue-clustered, misinfo,
basefail) and 'confirm' (dev + rescue-blackout).
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import random
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))

from natureswarm.natureenv import roost as nroost  # noqa: E402
from natureswarm.natureenv.common import DecisionEngine  # noqa: E402
from natureswarm.natureenv.missions import MISSIONS, TARGETED, spec  # noqa: E402
from natureswarm.natureenv.run import default_thinking  # noqa: E402

NATURE_STD = list(MISSIONS)
NATURE_FRAGILE = ["nest-k7-liars", "trail-block-early"]
SCALE_MISSIONS = ["nest-k7-static", "migrate-f10-hawks", "forage-dense"]
RESCUE_DEV = ["rescue-clustered", "rescue-misinfo", "rescue-basefail"]
RESCUE_CONFIRM = RESCUE_DEV + ["rescue-blackout"]


def mission_list(env: str, s: str) -> list:
    if env == "nature":
        return {"std": NATURE_STD, "dev": NATURE_STD + NATURE_FRAGILE, "fragile": NATURE_FRAGILE,
                "scale": SCALE_MISSIONS}.get(s) or s.split(",")
    return {"dev": RESCUE_DEV, "confirm": RESCUE_CONFIRM}.get(s) or s.split(",")


def seeds_arg(s: str) -> list:
    if "-" in s and "," not in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


# ----------------------------------------------------------------------------- NatureEnv
def nature_path(out, model, mission, org, seed, n=0) -> Path:
    return Path(out) / model.replace("/", "_") / mission / (org + (f"-n{n}" if n else "")) / f"s{seed}.json"


def nature_episode(mission, org, model, seed, out, client, n=0):
    path = nature_path(out, model, mission, org, seed, n)
    if path.exists():
        return json.loads(path.read_text())
    if org not in nroost.VERSIONS:
        if mission in SCALE_MISSIONS and n:
            raise ValueError("comparators of the scaling missions come from experiments/nc/scaling")
        from natureswarm.natureenv.run import episode
        return episode(mission, org, model, seed, out, client, n_agents=n)
    th = default_thinking(model)
    eng = DecisionEngine(client, model, temperature=0.7, base_seed=seed, thinking=th, max_output_tokens=350,
                         workers=64 if n else 16)
    fam = spec(mission)[0] if (mission in MISSIONS or mission in TARGETED) else None
    opp = None
    if fam == "compete":
        opp = DecisionEngine(client, model, temperature=0.7, base_seed=seed + 7919, thinking=th, max_output_tokens=350)
    t0 = time.time()
    m = nroost.make(mission, org, eng, seed, opp_engine=opp, n_agents=n)
    res = m.run()
    st = eng.stats()
    if opp is not None:
        st["rival"] = opp.stats()
    rec = {"mission": mission, "family": fam or m.family, "org": org, "model": model, "seed": seed,
           "n_agents": n or None, "result": res, "llm": st, "wall_s": round(time.time() - t0, 1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    with open(path.with_suffix(".logs.jsonl"), "w") as fh:
        for row in eng.log:
            fh.write(json.dumps(row) + "\n")
    tmp.rename(path)
    return rec


# ----------------------------------------------------------------------------- RescueEnv
def register_rescue():
    """Let the standard rescue runner build roost versions (set once per process, before any thread starts)."""
    from natureswarm.rescueenv import roost as rroost
    from natureswarm.rescueenv import run as rrun
    if getattr(rrun, "_roost_registered", False):
        return
    base_make = rrun.make

    def make(mission, org, engine, seed, n_drones=0):
        if org.name in rroost.VERSIONS:
            return rroost.make(mission, org, engine, seed, n_drones=n_drones)
        return base_make(mission, org, engine, seed, n_drones=n_drones)
    rrun.ORGS = {**rrun.ORGS, **rroost.ORGS}
    rrun.make = make
    rrun._roost_registered = True


def rescue_episode(mission, org, model, seed, out, client):
    """The standard rescue runner (same settings and record format) for roost versions and comparators."""
    from natureswarm.rescueenv import run as rrun
    register_rescue()
    return rrun.episode(mission, org, model, seed, out, client)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run"])
    ap.add_argument("--env", default="nature", choices=["nature", "rescue"])
    ap.add_argument("--orgs", required=True)
    ap.add_argument("--models", default="gemini-2.5-flash-lite,gemini-3.1-flash-lite")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--missions", default="dev")
    ap.add_argument("--n-agents", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--retries", type=int, default=30, help="retries per call (HTTP 429 back-off)")
    ap.add_argument("--skip-in", default="", help="comma-separated roots whose existing episodes are reused (not rerun)")
    a = ap.parse_args()
    if a.env == "rescue" and a.models == "gemini-2.5-flash-lite,gemini-3.1-flash-lite":
        a.models = "gemini-2.5-flash-lite"
    missions = mission_list(a.env, a.missions)
    jobs = [(m, o, md, s) for md in a.models.split(",") for m in missions for o in a.orgs.split(",")
            for s in seeds_arg(a.seeds)]
    if a.env == "nature":
        left = [j for j in jobs if not nature_path(a.out, j[2], j[0], j[1], j[3], a.n_agents).exists()]
    else:
        from natureswarm.rescueenv.run import episode_path
        left = [j for j in jobs if not episode_path(a.out, j[2], j[0], j[1], j[3]).exists()]
    for root in [r for r in a.skip_in.split(",") if r]:
        if a.env == "nature":
            left = [j for j in left if not nature_path(root, j[2], j[0], j[1], j[3], a.n_agents).exists()]
        else:
            left = [j for j in left if not episode_path(root, j[2], j[0], j[1], j[3]).exists()]
    print(f"{len(jobs)} episodes planned, {len(jobs) - len(left)} done, {len(left)} to run", flush=True)
    if a.cmd == "plan":
        return
    if a.env == "rescue":
        register_rescue()
    from natureswarm.llm import LLMClient
    client = LLMClient(max_concurrency=a.concurrency, timeout_s=120, max_retries=a.retries)
    random.Random(0).shuffle(left)
    t0, ok, failed = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        if a.env == "nature":
            futs = {ex.submit(nature_episode, m, o, md, s, a.out, client, a.n_agents): (m, o, md, s) for m, o, md, s in left}
        else:
            futs = {ex.submit(rescue_episode, m, o, md, s, a.out, client): (m, o, md, s) for m, o, md, s in left}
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


if __name__ == "__main__":
    main()
