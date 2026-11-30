#!/usr/bin/env python3
"""Round 34, part B of registrations/plan_r34_rescue_and_seeds.md: the consensus-based auction (rescueenv/auction.py,
no language model) in the worlds and on the seeds of earlier studies.

  B1  std  the four 8-drone missions of X-2, seeds 142110-142121
  B2  x2   the district worlds of X-2, 8, 32 and 128 drones, seeds 142010-142019
  B3  x1   the 64-drone worlds of X-1 (shared, coupled; simple, complex; reliable, silent, radio), seeds 140100-140107,
           configured and wrapped exactly as scripts/r14_x1_run.py build() does for its designs
  B4  span the scale study's district worlds, 8 to 128 drones, seeds 0-2

One process per episode (the shared area sets a module-level drones-per-district number in rescueenv/span.py). Compact
records (no trace and no list of choices) in experiments/nc/r34_auction/<part>/<cell>/s<seed>.json.

  python3 scripts/r34_auction_run.py [--parts std,x2,x1,span] [--procs 6]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

OUT = ROOT / "experiments/nc/r34_auction"
MISSIONS = ["rescue-clustered", "rescue-basefail", "rescue-blackout", "rescue-misinfo"]
STD_SEEDS = list(range(142110, 142122))
X2_SEEDS = list(range(142010, 142020))
X1_SEEDS = list(range(140100, 140108))


def jobs(parts):
    out = []
    if "std" in parts:
        out += [("std", m, s) for m in MISSIONS for s in STD_SEEDS]
    if "x2" in parts:
        out += [("x2", f"{w}-{n}", s) for w in ("simple", "complex") for n in (8, 32, 128) for s in X2_SEEDS]
    if "x1" in parts:
        out += [("x1", f"{f}-{k}-64/{c}", s) for f in ("shared", "coupled") for k in ("simple", "complex")
                for c in ("reliable", "silent", "radio") for s in X1_SEEDS]
    if "span" in parts:
        out += [("span", f"{w}-{n}", s) for w in ("simple", "complex") for n in (8, 16, 32, 64, 128) for s in (0, 1, 2)]
    return out


def path(j):
    part, cell, s = j
    return OUT / part / cell / f"s{s}.json"


def build(j, engine):
    from natureswarm.rescueenv import auction as A
    part, cell, s = j
    if part == "std":
        from natureswarm.rescueenv.missions import ALL_MISSIONS
        return A.make_cfg(ALL_MISSIONS[cell], engine, s)
    if part in ("x2", "span"):
        from natureswarm.rescueenv import span as RS
        w, n = cell.split("-")
        return A.make_cfg(RS.span_config(w, int(n)), engine, s)
    import r14_x1_run as X1                                     # the configuration and wrappers of X-1's build()
    from natureswarm.rescueenv import coupled as CW
    from natureswarm.rescueenv import events as EV
    fam_kind, cond = cell.split("/")
    family, kind, _ = fam_kind.split("-")
    cfg = X1.config(family, kind, cond, "auction")
    cls = A.span_class(cfg.districts)
    if family == "coupled":
        cls = CW.coupled_class(cls)
    args = (cfg, A.ORG, engine, s)
    if cond == "silent":
        return EV.with_events(cls)(*args, event=X1.silent_event())
    return cls(*args)


def no_call(d, rng):
    raise AssertionError("the auction makes no model call")


def episode(j):
    p = path(j)
    if p.exists():
        return json.loads(p.read_text())
    from natureswarm.natureenv.common import DecisionEngine
    t0 = time.time()
    res = build(j, DecisionEngine(None, "none", policy=no_call)).run()
    rec = {"part": j[0], "cell": j[1], "seed": j[2], "design": "auction",
           "result": {k: v for k, v in res.items() if k not in ("trace", "choices")}, "wall_s": round(time.time() - t0, 1)}
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(p)
    print(j, f"{res['rescued']}/{res['victims']}", f"{rec['wall_s']:.0f}s", flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="std,x2,x1,span")
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    js = [j for j in jobs(a.parts.split(",")) if not path(j).exists()]
    print(len(js), "episodes", flush=True)
    with ProcessPoolExecutor(a.procs, max_tasks_per_child=1) as ex:
        list(ex.map(episode, js))


if __name__ == "__main__":
    main()
