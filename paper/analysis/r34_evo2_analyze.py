#!/usr/bin/env python3
"""Analysis of the evolution with every central design in the genome (registrations/plan_r34_evo_genome.md).

  python3 scripts/r34_evo2_analyze.py > experiments/nc/evo_regimes2/summary.md      (also writes summary.json)
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import sys
from glob import glob
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
from natureswarm.rescueenv import evo_regimes2 as E2  # noqa: E402

OUT2 = ROOT / "experiments/nc/evo_regimes2"
EPS = ROOT / "experiments/nc/evo_regimes/episodes/gemini-2.5-flash-lite"
MODEL = "gemini-2.5-flash-lite"


def history(r, ln):
    p = OUT2 / "evolve" / MODEL / r / f"line{ln}.json"
    return json.loads(p.read_text()) if p.exists() else None


def heldout(r, key):
    v = {}
    for p in glob(str(EPS / r / key / "s*.json")):
        s = int(Path(p).stem[1:])
        if s in E2.HELDOUT_SEEDS[r]:
            v[s] = 100 * json.loads(Path(p).read_text())["result"]["score"]
    return v


def boot(v):
    v = np.asarray(v, float)
    b = np.random.default_rng(0).choice(v, size=(10000, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    out = {"lines": {}, "heldout": {}}
    print("# Evolution with every central design in the genome (round 34; descriptive)\n")
    print("Plan: paper_nc/notes/plan_r34_evo_genome.md. Gemini 2.5 Flash-Lite. Share of each generation's ten genomes "
          "that use a coordinator (four central designs and the switch) / that are central (the four central designs).\n")
    print("| regime | line | winner (family) | generations: share using a coordinator | share central |\n|---|---|---|---|---|")
    for r in E2.REGIME_ORDER:
        for ln in E2.LINES:
            h = history(r, ln)
            if not h:
                print(f"| {r} | {ln} | (not run) | | |")
                continue
            w = h[-1]["population"][0]
            uc = [sum(E2.uses_coordinator(p["genome"]) for p in g["population"]) / len(g["population"]) for g in h]
            ce = [sum(E2.is_central(p["genome"]) for p in g["population"]) / len(g["population"]) for g in h]
            fams = [[E2.family(p["genome"]) for p in g["population"]] for g in h]
            out["lines"][f"{r}/{ln}"] = dict(winner=w["key"], family=E2.family(w["genome"]), fitness=w["fitness"],
                                            generations=len(h), coordinator_share=uc, central_share=ce, families=fams)
            print(f"| {r} | {ln} | {w['key']} ({E2.family(w['genome'])}; {100 * w['fitness']:.1f}%, {len(h)} gens) | "
                  + ", ".join(f"{x:.1f}" for x in uc) + " | " + ", ".join(f"{x:.1f}" for x in ce) + " |")
    print("\n## Held-out seeds (victims rescued, %; mean [bootstrap 95% interval] over seeds)\n")
    keys = ["coordinator", "two-level", "district", "planner", "switch", "mosaic-11101-con-f10", "threshold-l1a1d1"]
    for r in E2.REGIME_ORDER:
        ks = list(keys) + [v["winner"] for k, v in out["lines"].items() if k.startswith(r) and v["winner"] not in keys]
        print(f"**{r}** ({E2.REGIMES[r].label}): " + "; ".join(
            f"{k} {m:.1f} [{lo:.1f}, {hi:.1f}] (n={len(v)})" for k in ks for v in [heldout(r, k)] if v
            for m, lo, hi in [boot(list(v.values()))]))
        out["heldout"][r] = {k: dict(zip(("mean", "lo", "hi"), boot(list(v.values()))), n=len(v))
                             for k in ks for v in [heldout(r, k)] if v}
        print()
    spent = 0.0
    p = OUT2 / "spend.jsonl"
    if p.exists():
        spent = sum(float(json.loads(x).get("api_usd", 0)) for x in p.read_text().splitlines()
                    if x.strip() and json.loads(x).get("row") == "episode")
    out["spent_usd"] = spent
    print(f"API spend of this study (ledger): US${spent:.2f}")
    (OUT2 / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
