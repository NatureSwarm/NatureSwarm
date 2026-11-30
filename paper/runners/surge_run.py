#!/usr/bin/env python3
"""SurgeEnv runs: real hospital networks through real COVID-19 surges (surgeenv/).

  python3 scripts/surge_run.py worlds                       # the world instances and their real loads
  python3 scripts/surge_run.py check --world az-winter --n 64   # simulator check against the reported census + rules
  python3 scripts/surge_run.py run --stage pilot [--workers 4] [--max-spend 10]

Episodes: experiments/surge/<stage>/<model or rule>/<world>-<n>/<design>/s<seed>.json (an existing file is never rerun).
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))

from natureswarm.surgeenv import data as D  # noqa: E402
from natureswarm.surgeenv import designs as G  # noqa: E402
from natureswarm.surgeenv.sim import Sim  # noqa: E402

OUT = ROOT / "experiments/surge"
# world: states the hospitals are drawn from (() = any state), the state of the centre hospital, surge start, days,
# baseline weeks [from, to) for capacity
WORLDS = {
    "az-winter": (("AZ",), "AZ", "2020-12-01", 56, "2020-10-04", "2020-11-01"),
    "ca-winter": (("CA",), "CA", "2020-12-01", 56, "2020-10-04", "2020-11-01"),
    # stage span (prereg_surge_span.md): the N hospitals nearest to the centre, across state lines
    "az-wide": ((), "AZ", "2020-12-01", 56, "2020-10-04", "2020-11-01"),
    "ca-wide": ((), "CA", "2020-12-01", 56, "2020-10-04", "2020-11-01"),
    "tx-wide": ((), "TX", "2020-12-01", 56, "2020-10-04", "2020-11-01"),
}
RULES = ["none", "nearest", "oracle"]
LLM_DESIGNS = ["coordinator", "board", "swarm"]
STAGES = {
    "pilot": {"worlds": ["az-winter", "ca-winter"], "sizes": [8, 16, 32, 64],
              "models": ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"], "seeds": [0],
              "designs": LLM_DESIGNS},
    "span": {"worlds": ["az-wide", "ca-wide", "tx-wide"], "sizes": [16, 64, 256, 1024],
             "models": ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"], "seeds": [0],
             "designs": LLM_DESIGNS,
             "skip": {("gemini-3.1-flash-lite", "board")},
             "argon": {"worlds": ["az-wide", "ca-wide"], "sizes": [256, 1024], "designs": ["coordinator"]},
             "rule_seeds": [0, 1, 2]},
}


def centre(world: str) -> str:
    """the hospital with the most adult beds in the baseline weeks in the centre state (the main referral centre)"""
    states, cstate, start, days, b0, b1 = WORLDS[world]
    from datetime import date
    hs = {k: h for k, h in D.load(tuple(sorted(states))).items() if h.state == cstate}
    d0, d1 = date.fromisoformat(b0), date.fromisoformat(b1)
    best = max(hs.values(), key=lambda h: (np.median([v["beds"] for wk, v in h.weeks.items()
                                                      if d0 <= wk < d1 and v.get("beds")] or [0]), h.pk))
    return best.pk


_WORLDS: dict = {}


def world(name: str, n: int) -> D.World:
    if (name, n) not in _WORLDS:
        states, cstate, start, days, b0, b1 = WORLDS[name]
        _WORLDS[(name, n)] = D.make_world(f"{name}-{n}", states, centre(name), start, days, n, b0, b1)
    return _WORLDS[(name, n)]


def path(stage, model, w, n, d, s) -> Path:
    return OUT / stage / (model.replace("/", "_")) / f"{w}-{n}" / d / f"s{s}.json"


def episode(stage, model, w, n, d, s, client=None) -> dict:
    p = path(stage, model, w, n, d, s)
    if p.exists():
        return json.loads(p.read_text())
    wd = world(w, n)
    sim = Sim(wd, s)
    calls = None
    if d in RULES:
        des = G.make(d)
    else:
        calls = G.Calls(client, model, s)
        des = G.make(d, calls)
    t0 = time.time()
    res = sim.run(des)
    rec = {"study": "surge", "stage": stage, "world": w, "n": n, "design": d, "model": model, "seed": s,
           "result": res, "los": wd.los, "wall_s": round(time.time() - t0, 1)}
    if calls is not None:
        rec["llm"] = calls.stats()
        rec["calls"] = calls.rows
        rec["samples"] = calls.samples
    if hasattr(des, "coverage"):
        rec["coverage"] = des.coverage
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(p)
    return rec


def cmd_worlds(a):
    for w in (a.worlds or WORLDS):
        wd = world(w, a.n)
        load = (wd.other + wd.census).sum(1) / wd.capacity.sum()
        print(f"{w}: centre {centre(w)}, {len(wd.ids)} hospitals, beds {wd.capacity.sum():.0f}, mean stay "
              f"{wd.los:.1f} days, rural {wd.rural.sum()}, max distance {wd.dist.max():.0f} km; reported occupancy "
              f"/ baseline beds: start {load[0]:.2f}, peak {load.max():.2f} (day {load.argmax() + 1})")


def cmd_check(a):
    wd = world(a.world, a.n)
    for s in [0, 1]:
        sim = Sim(wd, s)
        sim.run(G.make("none"))
        simc = np.array(sim.covid_hist)
        tot_sim, tot_rep = simc.sum(1), wd.census.sum(1)
        err = np.abs(tot_sim - tot_rep) / tot_rep
        per_h = [np.corrcoef(simc[:, h], wd.census[:, h])[0, 1] for h in range(wd.census.shape[1])
                 if wd.census[:, h].std() > 0]
        print(f"seed {s}: network COVID census, simulated vs reported: mean abs error {100 * err.mean():.1f}%, "
              f"max {100 * err.max():.1f}%; per-hospital correlation median {np.nanmedian(per_h):.2f}")
    for d in RULES:
        r = episode("check", "rule", a.world, a.n, d, 0)["result"]
        print(f"{d:8s} overflow {r['overflow_patient_days']:9.0f} patient-days ({r['overflow_per_100_beds_day']:.2f} "
              f"per 100 beds per day), moved {r['patients_moved']}, rejected {r['patients_rejected']}, "
              f"mean {r['mean_km']:.0f} km")


def cmd_run(a):
    from natureswarm.llm import LLMClient
    st = STAGES[a.stage]
    worlds = a.worlds or st["worlds"]
    sizes = a.sizes or st["sizes"]
    seeds = a.seeds or st["seeds"]
    # rule designs first (no model calls)
    for w in worlds:
        for n in sizes:
            for s in st.get("rule_seeds", seeds):
                for d in RULES:
                    episode(a.stage, "rule", w, n, d, s)
    client = LLMClient(max_concurrency=a.concurrency)
    skip = st.get("skip", set())
    jobs = [(m, w, n, d, s) for m in (a.models or st["models"]) for w in worlds for n in sorted(sizes, reverse=True)
            for d in (a.designs or st["designs"]) for s in seeds
            if (m, d) not in skip and not path(a.stage, m, w, n, d, s).exists()]
    if "argon" in st and not a.models:
        g = st["argon"]
        jobs += [("gemini-4-argon", w, n, d, s) for w in g["worlds"] for n in sorted(g["sizes"], reverse=True)
                 for d in g["designs"] for s in seeds if not path(a.stage, "gemini-4-argon", w, n, d, s).exists()]
    print(f"{len(jobs)} model episodes to run", flush=True)
    spent = [0.0]

    def one(j):
        m, w, n, d, s = j
        if spent[0] >= a.max_spend:
            return
        try:
            rec = episode(a.stage, m, w, n, d, s, client)
        except Exception as e:                                    # noqa: BLE001
            print(f"FAILED {j}: {e!r}", flush=True)
            return
        spent[0] += rec["llm"]["api_cost_usd"]
        r = rec["result"]
        print(f"{m} {w}-{n} {d} s{s}: overflow {r['overflow_patient_days']:.0f}, moved {r['patients_moved']}, "
              f"calls {rec['llm']['calls']}, US${rec['llm']['api_cost_usd']:.3f} (total US${spent[0]:.2f}), "
              f"{rec['wall_s']} s", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    wp = sub.add_parser("worlds")
    wp.add_argument("--worlds", nargs="*")
    wp.add_argument("--n", type=int, default=64)
    c = sub.add_parser("check")
    c.add_argument("--world", default="az-winter")
    c.add_argument("--n", type=int, default=64)
    r = sub.add_parser("run")
    r.add_argument("--stage", default="pilot")
    r.add_argument("--worlds", nargs="*")
    r.add_argument("--sizes", nargs="*", type=int)
    r.add_argument("--models", nargs="*")
    r.add_argument("--designs", nargs="*")
    r.add_argument("--seeds", nargs="*", type=int)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--concurrency", type=int, default=32)
    r.add_argument("--max-spend", type=float, default=10.0)
    a = ap.parse_args()
    {"worlds": cmd_worlds, "check": cmd_check, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    os.environ.setdefault("GEMINI_API_KEY", "placeholder")
    main()
