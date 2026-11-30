#!/usr/bin/env python3
"""Development round for NatureSwarm's third version in PandemicEnv (Houston region, development seeds; not a registered
test; written before the run, 24 November 2026; round 29). Every variant tried is listed in VARIANTS and reported.

Question (the author, round 26, P-0): can the county's model judge when to spend spare alert-days on general alerts,
where a fixed threshold either fires on noise or, with 64 counties, takes the budget the variant needs? Designs
(pandemicenv/designs_v3.py): swarm3 (the model judges each candidate) and swarm3-rules (every candidate raises), at
two settings each; the second version (swarm2-auto-hop) and the state coordinator as references; rules none, detect
and oracle. Model Gemini 3.1 Flash-Lite. Outcomes: variant and all infections averted against no action, budget used,
the share of candidates the model raised.

  python3 scripts/pandemic_dev12_run.py run [--workers 6]
  python3 scripts/pandemic_dev12_run.py summary > experiments/pandemic/dev12_summary.md
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import pandemic_run as R  # noqa: E402
from natureswarm.pandemicenv import designs as G  # noqa: E402
from natureswarm.pandemicenv import designs_v3 as G3  # noqa: E402

G.LLM["swarm3"] = G3.Swarm3
VARIANTS = {"swarm3-l25-r075": ("swarm3", dict(level=25.0, reserve=0.75)),
            "swarm3rules-l25-r075": ("swarm3", dict(level=25.0, reserve=0.75, judge=False)),
            "swarm3-l35-r1": ("swarm3", dict(level=35.0, reserve=1.0)),
            "swarm3rules-l35-r1": ("swarm3", dict(level=35.0, reserve=1.0, judge=False)),
            "swarm2-auto-hop": ("swarm2", dict(recruit=2, auto=True, hop=True))}
MODEL = "gemini-3.1-flash-lite"
R.STAGES["dev12"] = dict(R.STAGES["dev6"], sizes=[64, 256], models=[MODEL], seeds=[100, 101, 102],
                         rule_seeds=[100, 101, 102], rules=["none", "detect", "oracle"],
                         designs=list(VARIANTS) + ["coordinator"], alias=VARIANTS)


def jobs():
    st = R.STAGES["dev12"]
    return [(MODEL, "houston", n, d, s) for n in st["sizes"] for d in st["designs"] for s in st["seeds"]]


def run(workers):
    from natureswarm.llm import LLMClient
    st = R.STAGES["dev12"]
    for n in st["sizes"]:
        for d in st["rules"]:
            for s in st["rule_seeds"]:
                R.episode("dev12", "rule", "houston", n, d, s)
    client = LLMClient(max_concurrency=96, max_retries=20)
    left = [j for j in jobs() if not R.path("dev12", *j).exists()]
    print(len(left), "model episodes", flush=True)

    def one(j):
        try:
            rec = R.episode("dev12", *j, client=client)
            r = rec["result"]
            print(j, f"variant {r['variant_infections']:,.0f} all {r['all_infections']:,.0f} "
                     f"US${rec['llm']['api_cost_usd']:.3f}", flush=True)
        except Exception as e:  # noqa: BLE001
            print("FAILED", j, repr(e)[:300], flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, left))


def summary():
    st = R.STAGES["dev12"]
    print("# PandemicEnv development round 12 (Houston, seeds 100 to 102; Gemini 3.1 Flash-Lite)\n")
    print("Reduction against no action on the same seed (%), mean over seeds; budget used; API spend.\n")
    print("| counties | design | variant | all infections | budget used | US$ |")
    print("|---|---|---|---|---|---|")
    total = 0.0
    for n in st["sizes"]:
        base = {s: json.loads(R.path("dev12", "rule", "houston", n, "none", s).read_text())["result"] for s in st["seeds"]}
        for d, model in [(x, "rule") for x in ("detect", "oracle")] + [(x, MODEL) for x in st["designs"]]:
            rv, ra, used, usd = [], [], [], 0.0
            for s in st["seeds"]:
                p = R.path("dev12", model, "houston", n, d, s)
                if not p.exists():
                    continue
                rec = json.loads(p.read_text())
                r = rec["result"]
                rv.append(100 * (1 - r["variant_infections"] / base[s]["variant_infections"]))
                ra.append(100 * (1 - r["all_infections"] / base[s]["all_infections"]))
                used.append(r["alert_days_used"] / r["alert_budget"])
                usd += (rec.get("llm") or {}).get("api_cost_usd", 0.0)
            total += usd
            if rv:
                print(f"| {n} | {d} | {np.mean(rv):+.1f} | {np.mean(ra):+.1f} | {100 * np.mean(used):.0f}% | {usd:.2f} |")
    print(f"\nAPI spend US${total:.2f}.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    run(a.workers) if a.cmd == "run" else summary()
