#!/usr/bin/env python3
"""Analysis of PandemicEnv P3 as registered (registrations/prereg_pandemic_P3.md; exploratory).

  P3-H1: at 64 counties, the gated coordinator's reduction in variant infections exceeds the P1 coordinator's
         (unit: model x seed, 6 paired differences; one-sided bootstrap over units, 10,000 resamples, and one-sided
         t test, both at 0.05).
  P3-H2 (descriptive): NatureSwarm (P1) minus the gated coordinator at each size, and the slope of this difference on
         log2(N) for each model x seed series, with a bootstrap interval and no decision rule.
Secondary (descriptive): the same comparisons on all infections (amendment M4), alert precision and the share of the
budget spent by day 30 (scripts/pandemic_secondary.py).
Check: the P3 no-action episodes must equal P1's on the same seed (same world, settings and coupled sampler).

  python3 scripts/pandemic_analyze_p3.py      # experiments/pandemic/p3_summary.{json,md}
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import sys
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from pandemic_analyze_main import boot_one_sided, ttest  # noqa: E402
from pandemic_secondary import episode_stats  # noqa: E402

OUT = ROOT / "experiments/pandemic"
FL = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
SHORT = {"gemini-2.5-flash-lite": "2.5 FL", "gemini-3.1-flash-lite": "3.1 FL"}


def load(stage):
    eps = {}
    for p in (OUT / stage).glob("*/*/*/s*.json"):
        r = json.loads(p.read_text())
        eps[(r["model"], r["n"], r["design"], r["seed"])] = r
    return eps


def red(eps, base, m, n, d, s, metric):
    b, e = base.get(("rule", n, "none", s)), eps.get((m, n, d, s))
    if not b or not e or b["result"].get(metric) is None or e["result"].get(metric) is None:
        return None
    v0 = b["result"][metric]
    return 100.0 * (v0 - e["result"][metric]) / max(v0, 1.0)


def main():
    p1, p3 = load("p1"), load("p3")
    seeds = [200, 201, 202]
    sizes = sorted({k[1] for k in p3 if k[2] == "coordinator_gate"})
    res = {"sizes": sizes, "check_none": {}}
    for (m, n, d, s), r in p3.items():
        if d == "none":
            q = p1.get(("rule", n, "none", s))
            res["check_none"][f"{n}|{s}"] = (q is not None and abs(q["result"]["variant_infections"]
                                                                     - r["result"]["variant_infections"]) < 1e-9)
    L = ["## PandemicEnv P3: NatureSwarm's evidence rule given to the state coordinator (exploratory)",
         "", "Registration: paper_nc/notes/prereg_pandemic_P3.md. No-action episodes identical to P1's on the same seed: "
         + ("yes" if res["check_none"] and all(res["check_none"].values()) else "NO")
         + f" ({sum(res['check_none'].values())} of {len(res['check_none'])}).", ""]
    for metric, head in (("variant_infections", "Variant infections by day 90 (the P1 outcome)"),
                         ("all_infections", "All infections, both strains (amendment M4)")):
        tab = {}
        for m in FL:
            for n in sizes:
                for d, eps in (("coordinator", p1), ("coordinator_gate", p3), ("swarm", p1)):
                    base = p1 if eps is p1 else p3
                    v = [red(eps, base, m, n, d, s, metric) for s in seeds]
                    v = [x for x in v if x is not None]
                    if v:
                        tab[f"{m}|{n}|{d}"] = v
        res[metric] = {"reductions": tab}
        L += [f"### {head}: reduction against no action (%, mean over seeds)", "",
              "| design | " + " | ".join(str(n) for n in sizes) + " |", "|---|" + "---|" * len(sizes)]
        for m in FL:
            for d, lab in (("coordinator", "State coordinator (P1)"), ("coordinator_gate", "Gated coordinator (P3)"),
                           ("swarm", "NatureSwarm (P1)")):
                cells = [tab.get(f"{m}|{n}|{d}") for n in sizes]
                L.append(f"| {lab}, {SHORT[m]} | " + " | ".join(f"{np.mean(c):+.0f}" if c else "-" for c in cells)
                         + " |")
        L.append("")
        # P3-H1 at 64 counties (registered on the variant outcome; the all-infections version is descriptive)
        diffs = []
        for m in FL:
            for s in seeds:
                a = red(p3, p3, m, 64, "coordinator_gate", s, metric)
                b = red(p1, p1, m, 64, "coordinator", s, metric)
                if a is not None and b is not None:
                    diffs.append(a - b)
        if len(diffs) >= 2:
            h = boot_one_sided(diffs, 0.0, greater=True)
            h["p_t"] = ttest(diffs, 0.0, greater=True)
            h["supported"] = bool(h["mean"] > 0 and h["p_boot"] < 0.05 and h["p_t"] < 0.05)
            h["diffs"] = diffs
            res[metric]["H1"] = h
            tag = "P3-H1" if metric == "variant_infections" else "P3-H1 on all infections (descriptive)"
            L.append(f"{tag}: gated minus P1 coordinator at 64 counties {h['mean']:+.1f} points [{h['lo']:+.1f}, "
                     f"{h['hi']:+.1f}] ({len(diffs)} model x seed units), bootstrap p {h['p_boot']:.4f}, t p "
                     f"{h['p_t']:.4f}" + (f": {'supported' if h['supported'] else 'not supported'}."
                                          if metric == "variant_infections" else "."))
        # P3-H2 (descriptive)
        gaps = {n: [] for n in sizes}
        slopes = []
        for m in FL:
            for s in seeds:
                xs, ys = [], []
                for n in sizes:
                    a = red(p1, p1, m, n, "swarm", s, metric)
                    b = red(p3, p3, m, n, "coordinator_gate", s, metric)
                    if a is not None and b is not None:
                        gaps[n].append(a - b)
                        xs.append(np.log2(n))
                        ys.append(a - b)
                if len(xs) >= 3:
                    slopes.append(float(np.polyfit(xs, ys, 1)[0]))
        res[metric]["H2_gaps"] = {n: v for n, v in gaps.items() if v}
        if slopes:
            b = boot_one_sided(slopes, 0.0, greater=False)
            res[metric]["H2_slope"] = {**b, "slopes": slopes}
            L.append("P3-H2 (descriptive): NatureSwarm minus gated coordinator, " + ", ".join(
                f"{n}: {np.mean(v):+.1f}" for n, v in gaps.items() if v) + f"; slope on log2 N {b['mean']:+.1f} points "
                f"per doubling [{b['lo']:+.1f}, {b['hi']:+.1f}] ({len(slopes)} series).")
        L.append("")
    # pacing and precision
    L += ["### Alert precision and pacing (descriptive)", "",
          "| design | " + " | ".join(f"{n} precision | {n} budget by d30" for n in sizes) + " |",
          "|---|" + "---|---|" * len(sizes)]
    for m in FL:
        for d, eps, lab in (("coordinator", p1, "State coordinator (P1)"), ("coordinator_gate", p3,
                                                                           "Gated coordinator (P3)"),
                            ("swarm", p1, "NatureSwarm (P1)")):
            cells = []
            for n in sizes:
                st = [episode_stats(eps[(m, n, d, s)]) for s in seeds if (m, n, d, s) in eps]
                if not st:
                    cells += ["-", "-"]
                    continue
                cells += [f"{100 * np.nanmean([x['alert_precision'] for x in st]):.0f}%",
                          f"{100 * np.mean([x['budget_d30'] for x in st]):.0f}%"]
            L.append(f"| {lab}, {SHORT[m]} | " + " | ".join(cells) + " |")
    spend = sum((e.get("llm") or {}).get("api_cost_usd", 0.0) for e in p3.values())
    res["spend_usd"] = spend
    L += ["", f"Spend (P3): US${spend:.2f}.", ""]
    (OUT / "p3_summary.json").write_text(json.dumps(res, indent=1, default=str))
    (OUT / "p3_summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
