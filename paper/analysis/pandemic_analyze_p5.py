#!/usr/bin/env python3
"""Analysis of PandemicEnv P5 (registrations/prereg_pandemic_P5.md), written before the episodes (20 November 2026).

Units: model x seed (6). A unit's value: the mean over the five sizes of the paired difference in the reduction of
variant infections against no action (same seed and size). C1: second version minus detection program > 0; C2: second
version minus the state coordinator of the same model > 0. Each: bootstrap over units (10,000 resamples, seed 0) and
a one-sided t test on the unit values; supported if both p < 0.05. C3 and the rest are descriptive.

  python3 scripts/pandemic_analyze_p5.py [--all]      # --all: all infections (secondary outcome)
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = paper_root()
OUT = ROOT / "experiments/pandemic"
SIZES, SEEDS = [16, 32, 64, 256, 1024], [300, 301, 302]
MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
METRIC = "all_infections" if "--all" in sys.argv else "variant_infections"


def load(model, n, design, seed):
    p = OUT / "p5" / model / f"dallas-{n}" / design / f"s{seed}.json"
    return json.loads(p.read_text())["result"] if p.exists() else None


def red(model, n, design, seed):
    r, b = load(model, n, design, seed), load("rule", n, "none", seed)
    return None if r is None or b is None else 100 * (1 - r[METRIC] / b[METRIC])


def test(vals):
    v = np.array(vals, float)
    rng = np.random.default_rng(0)
    boot = rng.choice(v, size=(10000, len(v)), replace=True).mean(axis=1)
    t = stats.ttest_1samp(v, 0.0, alternative="greater")
    return dict(mean=float(v.mean()), lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)),
                p_boot=float((boot <= 0).mean()), p_t=float(t.pvalue), n=len(v),
                supported=bool((boot <= 0).mean() < 0.05 and t.pvalue < 0.05))


def main():
    rows, miss = {}, []
    for label, model, design in [("detection program", "rule", "detect"), ("oracle", "rule", "oracle"),
                                 ("Eva-style allocator", "rule", "eva")] + \
            [(f"{d} ({m})", m, d) for m in MODELS for d in ("swarm2", "coordinator")]:
        rows[label] = {}
        for n in SIZES:
            v = [red(model, n, design, s) for s in SEEDS]
            if any(x is None for x in v):
                miss.append((label, n))
            rows[label][n] = [x for x in v if x is not None]
    print(f"## PandemicEnv P5 ({METRIC}): reduction against no action on the same seed (%, mean over seeds 300 to 302)\n")
    print("| design | " + " | ".join(str(n) for n in SIZES) + " |\n|---|" + "---|" * len(SIZES))
    for label, r in rows.items():
        print(f"| {label} | " + " | ".join(f"{np.mean(r[n]):+.0f}" if r[n] else "-" for n in SIZES) + " |")
    if miss:
        print("\nincomplete cells:", miss)
        return
    out = {}
    for name, other in (("C1", lambda m: ("rule", "detect")), ("C2", lambda m: (m, "coordinator"))):
        # 20 November 2026, after the data: the call for C2 passed (model, design, size, seed) to red(), which takes
        # (model, size, design, seed), and stopped with a TypeError before any C2 value existed. The comparison is the
        # registered one: the second version minus the other design on the same size and seed, averaged over sizes.
        units = [float(np.mean([red(m, n, "swarm2", s) - red(other(m)[0], n, other(m)[1], s) for n in SIZES]))
                 for m in MODELS for s in SEEDS]
        out[name] = dict(test(units), units=units)
        r = out[name]
        print(f"\n{name}: {r['mean']:+.1f} points [{r['lo']:+.1f}, {r['hi']:+.1f}] ({r['n']} model x seed units), "
              f"bootstrap p {r['p_boot']:.4f}, t p {r['p_t']:.4f}: {'supported' if r['supported'] else 'not supported'}.")
    d = {n: float(np.mean([red(m, n, "swarm2", s) - red("rule", n, "detect", s) for m in MODELS for s in SEEDS])) for n in SIZES}
    slope = float(np.polyfit(np.log2(SIZES), [d[n] for n in SIZES], 1)[0])
    print("\nC3 (descriptive): second version minus detection program by size: "
          + ", ".join(f"{n}: {d[n]:+.1f}" for n in SIZES) + f"; slope {slope:+.1f} points per doubling.")
    tag = "all" if METRIC == "all_infections" else "variant"
    (OUT / f"p5_summary_{tag}.json").write_text(json.dumps(dict(rows={k: {str(n): v for n, v in r.items()} for k, r in rows.items()},
                                                           tests=out, by_size=d, slope=slope), indent=1))


if __name__ == "__main__":
    main()
