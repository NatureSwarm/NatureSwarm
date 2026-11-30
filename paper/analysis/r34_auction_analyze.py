#!/usr/bin/env python3
"""Round 34, part B of registrations/plan_r34_rescue_and_seeds.md: the consensus-based auction (no language model)
against the designs of earlier studies on the same worlds and seeds. Descriptive: per condition, means and the paired
difference auction minus design, with bootstrap intervals over seeds (10,000 resamples; for the language-model designs
a seed's value is the mean of its two models, Gemini 2.5 Flash-Lite and Gemini 3.1 Flash-Lite).

  python3 scripts/r34_auction_analyze.py > experiments/nc/r34_auction_summary.md
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
from glob import glob
from pathlib import Path

import numpy as np

ROOT = paper_root()
A = ROOT / "experiments/nc/r34_auction"
X1 = ROOT / "experiments/r14/x1/episodes"
X2 = ROOT / "experiments/r14/x2/episodes"
SPAN = ROOT / "experiments/nc/span/rescue"
MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]


def frac(r):
    return r["rescued"] / r["victims"]


def auction(part, cell):
    return {int(Path(p).stem[1:]): 100 * frac(json.loads(Path(p).read_text())["result"])
            for p in glob(str(A / part / cell / "s*.json"))}


def seedwise(paths_by_model):
    """{seed: mean over models of % rescued}, only seeds present for every model"""
    per = []
    for paths in paths_by_model:
        d = {}
        for p in paths:
            E = json.loads(Path(p).read_text())
            r = E.get("result") if isinstance(E.get("result"), dict) and "rescued" in E["result"] else E
            d[int(Path(p).stem[1:])] = 100 * frac(r)
        per.append(d)
    seeds = set.intersection(*[set(d) for d in per]) if per else set()
    return {s: float(np.mean([d[s] for d in per])) for s in seeds}


SUMMARY = {}


def boot_vals(v):
    v = np.asarray(v, float)
    b = np.random.default_rng(0).choice(v, size=(10000, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def boot(v):
    m, lo, hi = boot_vals(v)
    return f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def compare(title, au, refs):
    """au: {seed: %}; refs: [(label, {seed: %})]"""
    row = SUMMARY.setdefault(title, {"auction": float(np.mean(list(au.values()))), "n": len(au)})
    for lab, r in refs:
        k = [s for s in au if s in r]
        if k:
            row[lab] = dict(mean=float(np.mean([r[s] for s in k])), diff=boot_vals([au[s] - r[s] for s in k]))
    print(f"| {title} | auction {np.mean(list(au.values())):.1f} (n={len(au)}) | " + " | ".join(
        (f"{lab} {np.mean([r[s] for s in au if s in r]):.1f}; auction minus it {boot([au[s] - r[s] for s in au if s in r])}"
         if any(s in r for s in au) else f"{lab} -") for lab, r in refs) + " |")


def pooled(cells_au, cells_ref):
    """seed-wise means over several cells (e.g. both worlds) of the auction and of a design"""
    au = {}
    for c in cells_au:
        for s, v in c.items():
            au.setdefault(s, []).append(v)
    ref = {}
    for c in cells_ref:
        for s, v in c.items():
            ref.setdefault(s, []).append(v)
    k = [s for s in au if s in ref and len(au[s]) == len(ref[s]) == len(cells_au)]
    return {s: float(np.mean(au[s])) for s in k}, {s: float(np.mean(ref[s])) for s in k}


def main():
    print("# Round 34: a consensus-based auction (no language model) in RescueEnv (descriptive)\n")
    print("Plan: paper_nc/notes/plan_r34_rescue_and_seeds.md, part B. Victims rescued (%); differences in points with "
          "bootstrap intervals over seeds. Language-model designs: mean of Gemini 2.5 Flash-Lite and Gemini 3.1 "
          "Flash-Lite per seed.\n")
    print("## B1: the four 8-drone missions of X-2 (seeds 142110 to 142121)\n")
    print("| mission | auction | coordinator | NatureSwarm (default) | NatureSwarm with a coordinator |\n|---|---|---|---|---|")
    for m in ("rescue-clustered", "rescue-basefail", "rescue-blackout", "rescue-misinfo"):
        au = auction("std", m)
        refs = [(lab, seedwise([glob(str(X2 / "std" / md / m / arm / "s*.json")) for md in MODELS]))
                for lab, arm in (("coordinator", "hierarchy"), ("NatureSwarm", "frozen"),
                                 ("with a coordinator", "frozen-coord"))]
        compare(m, au, refs)
    print("\n## B2: the district worlds of X-2 (seeds 142010 to 142019; both worlds pooled per seed)\n")
    print("| drones | auction | coordinator | response-threshold drones | NatureSwarm (default) |\n|---|---|---|---|---|")
    for n in (8, 32, 128):
        cells = [auction("x2", f"{w}-{n}") for w in ("simple", "complex")]
        refs = []
        for lab, arm in (("coordinator", "hierarchy"), ("response-threshold", "threshold2-v2"), ("NatureSwarm", "frozen")):
            rc = [seedwise([glob(str(X2 / "span" / md / f"{w}-{n}" / arm / "s*.json")) for md in MODELS])
                  for w in ("simple", "complex")]
            au, r = pooled(cells, rc)
            refs.append((lab, r))
        compare(f"x2-{n}", au, refs)
    print("\n## B3: the 64-drone worlds of X-1 (seeds 140100 to 140107)\n")
    print("| world, condition | auction | NatureSwarm (default) | planner-assisted coordinator | two-level coordinator | "
          "own-district coordinator | coordinator | greedy planner |\n|---|---|---|---|---|---|---|---|")
    for f in ("shared", "coupled"):
        for k in ("simple", "complex"):
            for c in ("reliable", "silent", "radio"):
                cell = f"{f}-{k}-64/{c}"
                au = auction("x1", cell)
                refs = []
                for lab, d in (("NatureSwarm", "mosaic-11101-con-f10"), ("planner-assisted", "centre-tool"),
                               ("two-level", "hierarchy2"), ("own-district", "centre-local1"), ("coordinator", "hierarchy")):
                    refs.append((lab, seedwise([glob(str(X1 / md / f"{f}-{k}-64" / c / d / "s*.json")) for md in MODELS])))
                refs.append(("greedy planner", seedwise([glob(str(X1 / "planner" / f"{f}-{k}-64" / c / "centre-greedy" / "s*.json"))])))
                compare(cell, au, refs)
    print("\n## B4: the scale study's district worlds (seeds 0 to 2; both worlds pooled per seed)\n")
    print("| drones | auction | coordinator (mean of three smaller models) | response-threshold drones |\n|---|---|---|---|")
    for n in (8, 16, 32, 64, 128):
        cells = [auction("span", f"{w}-{n}") for w in ("simple", "complex")]
        refs = []
        for lab, arm in (("coordinator", "hierarchy"), ("response-threshold", "threshold2-v2")):
            rc = [seedwise([glob(str(SPAN / md / f"{w}-{n}" / arm / "s*.json"))
                            for md in MODELS + ["or_openai_gpt-oss-20b"]]) for w in ("simple", "complex")]
            au, r = pooled(cells, rc)
            refs.append((lab, r))
        compare(f"span-{n}", au, refs)
    (ROOT / "experiments/nc/r34_auction_summary.json").write_text(json.dumps(SUMMARY, indent=1))


if __name__ == "__main__":
    main()
