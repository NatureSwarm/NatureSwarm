#!/usr/bin/env python3
"""Analysis of PandemicEnv P6 (registrations/prereg_pandemic_P6.md), written before the episodes (24 November 2026).

Units: model x seed (6). A unit's value: the mean over the five sizes of the paired difference in the reduction against
no action (same seed and size). D1: swarm4 minus the state coordinator of the same model, all infections; D2: the same,
variant infections; D3: swarm4 minus the detection program, variant infections. Each: bootstrap over units (10,000
resamples, seed 0; Holm correction over D1 to D3) and a one-sided t test; supported if both p < 0.05. The rest is
descriptive.

  python3 scripts/pandemic_analyze_p6.py > experiments/pandemic/p6_summary.md
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = paper_root()
OUT = ROOT / "experiments/pandemic"
SIZES, SEEDS = [16, 32, 64, 256, 1024], [400, 401, 402]
MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
SHORT = {"gemini-2.5-flash-lite": "2.5 FL", "gemini-3.1-flash-lite": "3.1 FL"}


def rec(model, n, design, seed):
    p = OUT / "p6" / model / f"dallas-{n}" / design / f"s{seed}.json"
    return json.loads(p.read_text()) if p.exists() else None


def red(metric, model, n, design, seed):
    r, b = rec(model, n, design, seed), rec("rule", n, "none", seed)
    if r is None or b is None:
        return None
    return 100 * (1 - r["result"][metric] / b["result"][metric])


def coverage(model, n, design, seed):
    E = rec(model, n, design, seed)
    if E is None:
        return None
    pop = len(E["pop"])
    cov = tot = 0.0
    for fr in E["frames"]:
        a = np.zeros(pop, bool)
        a[list(fr["alerts"])] = True
        ai = np.asarray(fr["all_inf"], float)
        cov += ai[a].sum()
        tot += ai.sum()
    return 100 * cov / max(tot, 1.0)


def test(vals):
    v = np.array(vals, float)
    rng = np.random.default_rng(0)
    boot = rng.choice(v, size=(10000, len(v)), replace=True).mean(axis=1)
    t = stats.ttest_1samp(v, 0.0, alternative="greater")
    return dict(mean=float(v.mean()), lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)),
                p_boot=float((boot <= 0).mean()), p_t=float(t.pvalue), n=len(v))


def holm(ps):
    order = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def main():
    designs = [("no-model detection program", "rule", "detect"), ("oracle", "rule", "oracle"),
               ("Eva-style allocator", "rule", "eva")] + \
        [(f"{d} ({SHORT[m]})", m, d) for m in MODELS for d in ("swarm4", "swarm2", "coordinator")]
    print("# PandemicEnv P6: general alerts by case load (registered; Dallas, seeds 400 to 402)\n")
    miss = []
    for metric, title in (("variant_infections", "variant infections"), ("all_infections", "all infections")):
        print(f"## Reduction in {title} against no action on the same seed (%, mean over seeds)\n")
        print("| design | " + " | ".join(str(n) for n in SIZES) + " |\n|---|" + "---|" * len(SIZES))
        for label, m, d in designs:
            cells = []
            for n in SIZES:
                v = [red(metric, m, n, d, s) for s in SEEDS]
                if any(x is None for x in v):
                    miss.append((label, n))
                v = [x for x in v if x is not None]
                cells.append(f"{np.mean(v):+.1f}" if v else "-")
            print(f"| {label} | " + " | ".join(cells) + " |")
        print()
    if miss:
        print("incomplete cells:", sorted(set(miss)))
        return
    tests = {}
    spec = {"D1": ("all_infections", lambda m: (m, "coordinator")),
            "D2": ("variant_infections", lambda m: (m, "coordinator")),
            "D3": ("variant_infections", lambda m: ("rule", "detect"))}
    for name, (metric, other) in spec.items():
        units = [float(np.mean([red(metric, m, n, "swarm4", s) - red(metric, other(m)[0], n, other(m)[1], s)
                                for n in SIZES])) for m in MODELS for s in SEEDS]
        tests[name] = dict(test(units), units=units, metric=metric)
    adj = holm([tests[k]["p_boot"] for k in ("D1", "D2", "D3")])
    labels = {"D1": "swarm4 minus the state coordinator, all infections",
              "D2": "swarm4 minus the state coordinator, variant infections",
              "D3": "swarm4 minus the detection program, variant infections"}
    print("## Registered tests (6 model x seed units; bootstrap p Holm-corrected over D1 to D3)\n")
    for k, a in zip(("D1", "D2", "D3"), adj):
        r = tests[k]
        r["p_holm"] = a
        r["supported"] = bool(a < 0.05 and r["p_t"] < 0.05)
        print(f"- {k} ({labels[k]}): {r['mean']:+.1f} points [{r['lo']:+.1f}, {r['hi']:+.1f}], bootstrap p "
              f"{r['p_boot']:.4f} (Holm {a:.4f}), t p {r['p_t']:.4f}: {'supported' if r['supported'] else 'not supported'}.")
    print("\n## Secondary (descriptive)\n")
    for metric in ("variant_infections", "all_infections"):
        d = [float(np.mean([red(metric, m, n, "swarm4", s) - red(metric, m, n, "swarm2", s) for n in SIZES]))
             for m in MODELS for s in SEEDS]
        print(f"- swarm4 minus swarm2, {metric.replace('_', ' ')}: {np.mean(d):+.1f} points (units "
              + ", ".join(f"{x:+.1f}" for x in d) + ").")
    print("\n| design | budget used (%) | coverage of all infections (%) | US$ per episode |\n|---|---|---|---|")
    for label, m, d in designs:
        used, cov, usd = [], [], []
        for n in SIZES:
            for s in SEEDS:
                E = rec(m, n, d, s)
                used.append(100 * E["result"]["alert_days_used"] / E["result"]["alert_budget"])
                cov.append(coverage(m, n, d, s))
                usd.append((E.get("llm") or {}).get("api_cost_usd", 0.0))
        print(f"| {label} | {np.mean(used):.0f} | {np.mean(cov):.0f} | {np.mean(usd):.2f} |")
    (OUT / "p6_summary.json").write_text(json.dumps(tests, indent=1))


if __name__ == "__main__":
    main()
