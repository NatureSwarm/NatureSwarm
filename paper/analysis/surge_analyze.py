#!/usr/bin/env python3
"""Analysis of the SurgeEnv studies.

  python3 scripts/surge_analyze.py --stage pilot   # registrations/prereg_surge_pilot.md
  python3 scripts/surge_analyze.py --stage span    # registrations/prereg_surge_span.md

Outcome: overflow per 100 beds per day. Slope of (coordinator - other design) on log2(N / smallest N), pooled over
world x model units, with a bootstrap over the units (pilot: 95% interval; span: also the one-sided p for H1).
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = paper_root()
OUT = ROOT / "experiments/surge"
SMALL = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]


def load(stage: str) -> dict:
    res = {}
    for p in (OUT / stage).glob("*/*/*/s*.json"):
        r = json.loads(p.read_text())
        res[(r["model"], r["world"], r["n"], r["design"], r["seed"])] = r
    return res


def slope(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    return float(np.polyfit(xs, ys, 1)[0]) if len(set(xs)) > 1 else float("nan")


def pooled(R, units, sizes, other, v):
    per = {}
    n0 = min(sizes)
    for m, w in units:
        xs, ys = [], []
        for n in sizes:
            a1, b1 = v((m, w, n, "coordinator", 0)), v((m, w, n, other, 0))
            if np.isfinite(a1) and np.isfinite(b1):
                xs.append(np.log2(n / n0))
                ys.append(a1 - b1)
        if len(xs) >= 2:
            per[(m, w)] = (xs, ys)
    if not per:
        return None
    est = slope(sum((x for x, _ in per.values()), []), sum((y for _, y in per.values()), []))
    rng = np.random.default_rng(0)
    keys = list(per)
    boots = []
    for _ in range(10000):
        pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
        boots.append(slope(sum((per[k][0] for k in pick), []), sum((per[k][1] for k in pick), [])))
    boots = np.array(boots)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    p_one = float(np.mean(boots <= 0))
    return est, lo, hi, p_one, {k: slope(*per[k]) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="pilot")
    a = ap.parse_args()
    R = load(a.stage)
    models = [m for m in SMALL if any(k[0] == m for k in R)]
    worlds = sorted({k[1] for k in R})
    sizes = sorted({k[2] for k in R})
    designs = ["coordinator", "board", "swarm"]
    rules = ["none", "nearest", "oracle"]

    def v(k):
        return R[k]["result"]["overflow_per_100_beds_day"] if k in R else float("nan")

    def rule_mean(w, n, d):
        xs = [v(("rule", w, n, d, s)) for s in range(3) if ("rule", w, n, d, s) in R]
        return float(np.mean(xs)) if xs else float("nan")

    print(f"overflow per 100 beds per day ({a.stage}; rules: mean over their seeds)")
    for w in worlds:
        print(f"\n{w}")
        print(f"{'':30s}" + "".join(f"{n:>9d}" for n in sizes))
        for d in rules:
            print(f"{'rule ' + d:30s}" + "".join(f"{rule_mean(w, n, d):9.2f}" for n in sizes))
        for m in models + (["gemini-4-argon"] if any(k[0] == "gemini-4-argon" for k in R) else []):
            for d in designs:
                if not any((m, w, n, d, 0) in R for n in sizes):
                    continue
                print(f"{m[:20] + ' ' + d:30s}" + "".join(f"{v((m, w, n, d, 0)):9.2f}" for n in sizes))

    units = [(m, w) for m in models for w in worlds]
    for q, other, us in [("H1" if a.stage != "pilot" else "Q1", "swarm", units),
                         ("H2" if a.stage != "pilot" else "Q2", "board", units)]:
        res = pooled(R, us, sizes, other, v)
        if res is None:
            continue
        est, lo, hi, p, per = res
        print(f"\n{q}: coordinator minus {other}, slope per doubling {est:+.3f} [{lo:+.3f}, {hi:+.3f}], one-sided p "
              f"{p:.3f}, over {len(per)} world x model units; per unit: "
              + ", ".join(f"{m[:16]} {w} {s:+.3f}" for (m, w), s in per.items()))

    if any(k[0] == "gemini-4-argon" for k in R):
        print("\nH3: Argon's coordinator against each smaller model's swarm")
        for w in worlds:
            for n in sizes:
                k = ("gemini-4-argon", w, n, "coordinator", 0)
                if k not in R:
                    continue
                parts = [f"{m[:16]} swarm {v((m, w, n, 'swarm', 0)):.2f}" for m in models]
                print(f"  {w} {n}: Argon coordinator {v(k):.2f}; " + "; ".join(parts))

    print("\ncoordinator diagnostics (share of asking hospitals given an order; replies cut; prompt tokens per call)")
    for (m, w, n, d, s), r in sorted(R.items()):
        if d != "coordinator" or "coverage" not in r:
            continue
        cov = r["coverage"]
        ask = sum(c[0] for c in cov)
        got = sum(c[1] for c in cov)
        calls = r.get("calls", [])
        cut = sum(1 for c in calls if c[4] not in ("STOP", "stop"))
        pt = np.mean([c[2] for c in calls]) if calls else float("nan")
        print(f"  {m[:20]:20s} {w:9s} {n:5d}: {100 * got / max(ask, 1):5.1f}% of {ask} requests, {cut} cut, "
              f"{pt:,.0f} prompt tokens")

    spend = sum(r.get("llm", {}).get("api_cost_usd", 0) for r in R.values())
    calls = sum(r.get("llm", {}).get("calls", 0) for r in R.values())
    print(f"\n{sum(1 for k in R if k[0] != 'rule')} model episodes, {calls} calls, API spend US${spend:.2f}")


if __name__ == "__main__":
    main()
