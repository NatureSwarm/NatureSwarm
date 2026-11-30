#!/usr/bin/env python3
"""Development of round-14 experiment X-3 (before the registration registrations/prereg_r14_x3.md): the fixed designs
and every variant of adapt-v3 (rescueenv/adapt_v3.py) on development seeds only (DEV_SEEDS; the registered seeds of
scripts/r14_x3_run.py are never touched here). Every variant that was run is a row of VARIANTS and is listed in the
registration with its development score. Episodes: experiments/r14/x3/dev/...; spend: the experiment's ledger, stage
"dev" (development cap US$40 of the experiment's US$200).

  python3 scripts/r14_x3_dev.py run --models gemini-2.5-flash-lite --conds none-8,none-32 --arms coordinator,swarm,v3a
                                    [--worlds simple,complex] [--seeds 143900,143901] [--parallel 10]
  python3 scripts/r14_x3_dev.py sum [--models ...] [--conds ...]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import r14_x3_run as R  # noqa: E402

DEV_SEEDS = list(range(143900, 143906))
DEV_CAP = 40.0
OLD = {"window": 0, "m": 16, "pool": False, "count_nowork": True, "veto": False}       # the first variant's settings
WIN = {"window": 3, "m": 16, "pool": True, "veto": False}
VARIANTS = {
    # name: (design, overrides of the design's spec (every varied parameter spelled out), note)
    "coordinator": ("hierarchy", None, "always the coordinator"),
    "swarm": ("con-f10", None, "always NatureSwarm, default setting"),
    "oneway": ("mosaic-adapt-v1", None, "the paper's one-way switch"),
    "leases": ("adapt-v2", R.LEASES_E3, "district leases, E3 settings (capacity in districts), C_STAR 9"),
    "leases-idle": ("adapt-v2", dict(R.LEASES_E3, cap_unit="idle"), "the same with the capacity counted in idle drones per call "
                                                                    "(run first, by mistake for the E3 setting; cost check only)"),
    # adapt-v3 variants, in the order they were run (theta_out 0.75, theta_in 0.9, min_orders 8, patience 1 in all)
    "v3a": ("adapt-v3", dict(OLD), "each district's record is its last 16 orders; out-of-district, surplus and no-work "
                                   "(relay, return) orders count as unusable; unusable orders are still carried out"),
    "v3d": ("adapt-v3", dict(OLD, scope="team"), "as v3a with one record (the team's last 16 orders) and one mode for the team"),
    "v3j": ("adapt-v3", dict(WIN, count_nowork=True), "records are the orders of the last 3 rounds; a district leaves on its own "
                                                      "record or on the whole team's, and returns only while the team's is good"),
    "v3m": ("adapt-v3", dict(WIN, count_nowork=True, shadow=False), "as v3j without scored orders for districts that left: a "
                                                                    "district that left on its orders stays away"),
    "v3n": ("adapt-v3", dict(WIN, count_nowork=False), "as v3j, but relay and return orders count as usable"),
    "v3p": ("adapt-v3", dict(WIN, count_nowork=False, veto=True), "as v3n, and an order scored unusable is not carried out: the "
                                                                  "drone decides for itself that time (the frozen design)"),
}


def jobs(a) -> list:
    models = a.models.split(",") if a.models else R.MODELS
    worlds = a.worlds.split(",") if a.worlds else R.WORLDS
    conds = a.conds.split(",")
    arms = a.arms.split(",")
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else DEV_SEEDS[:3]
    assert all(s in DEV_SEEDS for s in seeds), "development seeds only"
    return [(m, w, c, arm, s) for m in models for w in worlds for c in conds for arm in arms for s in seeds]


def cmd_run(a):
    R.run_jobs(jobs(a), "dev", a.parallel, a.concurrency, R.Budget(stage="dev", stage_cap=DEV_CAP), arms=VARIANTS)


def load() -> dict:
    out = {}
    for p in (R.OUT / "dev").glob("*/*/*/*/s*.json"):
        r = json.loads(p.read_text())
        out[(r["model"], r["world"], r["condition"], r["arm"], r["seed"])] = r
    return out


def cmd_sum(a):
    eps = load()
    models = a.models.split(",") if a.models else sorted({k[0] for k in eps})
    conds = a.conds.split(",") if a.conds else sorted({k[2] for k in eps}, key=lambda c: (int(c.split("-")[-1]), c))
    for m in models:
        arms = [v for v in VARIANTS if any(k[0] == m and k[3] == v for k in eps)]
        print(f"\n== {m}: mean fraction rescued (episodes); worlds pooled, then simple / complex")
        print("condition".ljust(18) + "".join(x.rjust(22) for x in arms))
        for c in conds:
            row = c.ljust(18)
            for arm in arms:
                v = {w: [r["score"] for k, r in eps.items() if k[0] == m and k[1] == w and k[2] == c and k[3] == arm] for w in R.WORLDS}
                allv = v["simple"] + v["complex"]
                if not allv:
                    row += "-".rjust(22)
                    continue
                row += (f"{np.mean(allv):.3f} ({len(allv)}) " + "/".join(f"{np.mean(v[w]):.2f}" if v[w] else "-" for w in R.WORLDS)).rjust(22)
            print(row)
        v3 = [arm for arm in arms if VARIANTS[arm][0] == "adapt-v3"]
        if v3 and a.logs:
            print("\n   adapt-v3 logs: share of drone-steps following | districts that left / returned per episode | "
                  "usable share of scored orders")
            for c in conds:
                for arm in v3:
                    rs = [r for k, r in eps.items() if k[0] == m and k[2] == c and k[3] == arm]
                    if not rs:
                        continue
                    f = np.mean([r["adapt_v3"]["follow_share"] for r in rs])
                    lf = np.mean([r["adapt_v3"]["left"] for r in rs])
                    rt = np.mean([r["adapt_v3"]["returned"] for r in rs])
                    o = defaultdict(int)
                    for r in rs:
                        for kk, vv in r["adapt_v3"]["orders"].items():
                            o[kk] += vv
                    tot = sum(o[w] for w in ("ok", "district", "surplus", "nowork", "unreadable", "late"))
                    print(f"   {c.ljust(16)} {arm.ljust(5)} follow {f:.2f} | left {lf:.1f} returned {rt:.1f} | usable "
                          f"{o['ok'] / max(1, tot):.2f} (district {o['district'] / max(1, tot):.2f}, surplus "
                          f"{o['surplus'] / max(1, tot):.2f}, no work {o['nowork'] / max(1, tot):.2f}, late "
                          f"{o['late'] / max(1, tot):.2f}, unreadable {o['unreadable'] / max(1, tot):.2f}); n={len(rs)}")
        # paired differences v3 minus each fixed arm (same world and seed)
        if v3 and a.paired:
            print("\n   paired differences (points), variant minus comparator, pooled over the listed conditions' cells")
            for arm in v3:
                for comp in ("coordinator", "swarm", "oneway", "leases"):
                    d = [100 * (eps[k]["score"] - eps[(k[0], k[1], k[2], comp, k[4])]["score"]) for k in eps
                         if k[0] == m and k[3] == arm and k[2] in conds and (k[0], k[1], k[2], comp, k[4]) in eps]
                    if d:
                        print(f"   {arm} - {comp.ljust(12)} {np.mean(d):+6.1f}  (n={len(d)}, sd {np.std(d, ddof=1) if len(d) > 1 else 0:.1f})")
    print(f"\nledger: dev US${R.spent('dev'):.2f} of US${DEV_CAP:.0f}; experiment US${R.spent():.2f} of US${R.CAP:.0f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--models", default="")
    r.add_argument("--worlds", default="")
    r.add_argument("--conds", required=True)
    r.add_argument("--arms", required=True)
    r.add_argument("--seeds", default="")
    r.add_argument("--parallel", type=int, default=10)
    r.add_argument("--concurrency", type=int, default=128)
    s = sub.add_parser("sum")
    s.add_argument("--models", default="")
    s.add_argument("--conds", default="")
    s.add_argument("--logs", action="store_true")
    s.add_argument("--paired", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "sum": cmd_sum}[a.cmd](a)


if __name__ == "__main__":
    main()
