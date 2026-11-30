#!/usr/bin/env python3
"""Round 34: the evolution study with every central design in the genome (registrations/plan_r34_evo_genome.md). The
registered runner (scripts/nc_evo_regimes_run.py) with rescueenv/evo_regimes2.py as its genome module, its own line
histories and ledger, and the registered study's episode store (identical designs on the same seeds reuse an episode).

  python3 scripts/r34_evo2_run.py evolve [--regimes R0,R1,R2] [--max-spend 30]
  python3 scripts/r34_evo2_run.py heldout [--max-spend 30]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import nc_evo_regimes_run as RR  # noqa: E402
from natureswarm.rescueenv import evo_regimes2 as E2  # noqa: E402

OUT2 = ROOT / "experiments/nc/evo_regimes2"
RR.E = E2
RR.LEDGER = OUT2 / "spend.jsonl"
RR.history_path = lambda model, regime, line, out=None: OUT2 / "evolve" / model.replace("/", "_") / regime / f"line{line}.json"
NEW = {"district": dict(control="central", levels=3), "planner": dict(control="central", levels=4),
       "switch": dict(control="switch")}


def heldout_jobs():
    import random
    ds = {}
    for r in E2.REGIME_ORDER:
        for ln in E2.LINES:
            hp = RR.history_path(RR.MODEL, r, ln)
            if hp.exists():
                h = json.loads(hp.read_text())
                if len(h) == E2.GENERATIONS:
                    g = h[-1]["population"][0]["genome"]
                    ds.setdefault((r, E2.key(g)), g)
        base = E2.random_genome(random.Random(0))
        for k, g in NEW.items():
            ds.setdefault((r, k), dict(base, **g))
    return [(r, g, s) for (r, _), g in ds.items() for s in E2.HELDOUT_SEEDS[r]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["evolve", "heldout"])
    ap.add_argument("--regimes", default="R0,R1,R2")
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--max-spend", type=float, default=30.0)
    a = ap.parse_args()
    OUT2.mkdir(parents=True, exist_ok=True)
    client = RR.make_client()
    run = RR.Runner(RR.MODEL, client, a.max_spend, a.parallel, f"r34-{a.cmd}")
    try:
        if a.cmd == "evolve":
            jobs = [(r, ln) for r in a.regimes.split(",") for ln in E2.LINES]
            with ThreadPoolExecutor(len(jobs)) as ex:
                for f in [ex.submit(RR.evolve_line, run, r, ln) for r, ln in jobs]:
                    f.result()
        else:
            futs = [run.submit(r, g, s, "heldout") for r, g, s in heldout_jobs() if r in a.regimes.split(",")]
            for f in futs:
                f.result()
    finally:
        run.close()


if __name__ == "__main__":
    main()
