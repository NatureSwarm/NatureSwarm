#!/usr/bin/env python3
"""PandemicEnv P6 (registrations/prereg_pandemic_P6.md, registered): NatureSwarm with general alerts by case load
(`swarm4`, pandemicenv/designs_v4.py) on the test region with new seeds, against the second version and the state
coordinator, each run by two smaller models, and the programs without a model.

  python3 scripts/pandemic_p6_run.py rules
  python3 scripts/pandemic_p6_run.py run [--workers 8] [--cap 180]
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
import pandemic_run as R  # noqa: E402
from natureswarm.pandemicenv import designs as G  # noqa: E402
from natureswarm.pandemicenv import designs_v4 as G4  # noqa: E402

G.LLM["swarm4"] = G4.Swarm4
SIZES = [16, 32, 64, 256, 1024]
SEEDS = [400, 401, 402]
MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
DESIGNS = ["swarm4", "swarm2", "coordinator"]
R.STAGES["p6"] = dict(R.STAGES["p5"], seeds=SEEDS, rule_seeds=SEEDS, designs=DESIGNS,
                      alias={"swarm2": ("swarm2", dict(recruit=2, auto=True, hop=True)),
                             "swarm4": ("swarm4", dict(load=True, reserve=0.5))})


def rules():
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(n, d, s) for n in SIZES for d in R.STAGES["p6"]["rules"] for s in SEEDS]
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(_rule, jobs))


def _rule(j):
    n, d, s = j
    r = R.episode("p6", "rule", "dallas", n, d, s)["result"]
    print("p6", n, d, s, f"variant {r['variant_infections']:,.0f} all {r['all_infections']:,.0f}", flush=True)


def run(workers, cap):
    from natureswarm.llm import LLMClient
    client = LLMClient(max_concurrency=96, max_retries=20)
    # small sizes first, so that the cap (if reached) drops the largest episodes; swarm2 with 1,024 counties last
    jobs = [(m, "dallas", n, d, s) for n in SIZES for d in DESIGNS for m in MODELS for s in SEEDS
            if not R.path("p6", m, "dallas", n, d, s).exists()]
    jobs.sort(key=lambda j: (j[2], j[3] == "swarm2" and j[2] == 1024))
    print(len(jobs), "model episodes", flush=True)
    spent = [sum((json.loads(p.read_text()).get("llm") or {}).get("api_cost_usd", 0.0)
                 for p in (R.OUT / "p6").glob("gemini*/*/*/*.json"))]
    print(f"spent so far US${spent[0]:.2f}", flush=True)

    def one(j):
        if spent[0] >= cap:
            print("cap reached, skipped", j, flush=True)
            return
        try:
            rec = R.episode("p6", *j, client=client)
        except Exception as e:  # noqa: BLE001
            print("FAILED", j, repr(e)[:300], flush=True)
            return
        spent[0] += rec["llm"]["api_cost_usd"]
        r = rec["result"]
        print(j, f"variant {r['variant_infections']:,.0f} all {r['all_infections']:,.0f} "
                 f"US${rec['llm']['api_cost_usd']:.3f} (total {spent[0]:.2f})", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rules", "run"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cap", type=float, default=180.0)
    a = ap.parse_args()
    rules() if a.cmd == "rules" else run(a.workers, a.cap)
