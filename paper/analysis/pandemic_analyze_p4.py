#!/usr/bin/env python3
"""Analysis of PandemicEnv P4 as registered (registrations/prereg_pandemic_P4.md; descriptive, no decision rule).

The Eva-style allocator (a central allocator after Bastani et al. 2021, without a language model) beside the P1 designs:
  - reduction in variant infections by day 90 against no action on the same seed (P1's no-action episodes), and the
    reduction in all infections (amendment M4), at each size; first detection, alert precision and the share of the
    budget spent by day 30;
  - paired differences on seeds 200 to 202 for each Flash-Lite model and size: NatureSwarm minus the Eva-style
    allocator, and the state coordinator minus the Eva-style allocator (bootstrap intervals over model x seed units).

  python3 scripts/pandemic_analyze_p4.py      # experiments/pandemic/p4_summary.{json,md}
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import sys
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from pandemic_analyze_main import boot_one_sided  # noqa: E402
from pandemic_secondary import episode_stats  # noqa: E402

OUT = ROOT / "experiments/pandemic"
FL = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
SHORT = {"gemini-2.5-flash-lite": "2.5 FL", "gemini-3.1-flash-lite": "3.1 FL", "rule": ""}
ROWS = [("p4", "rule", "eva", "Eva-style allocator (P4)"), ("p1", "rule", "detect", "Detection program"),
        ("p1", "rule", "oracle", "Oracle"), ("p1", FL[0], "coordinator", "State coordinator, 2.5 FL"),
        ("p1", FL[0], "swarm", "NatureSwarm, 2.5 FL"), ("p1", FL[1], "coordinator", "State coordinator, 3.1 FL"),
        ("p1", FL[1], "swarm", "NatureSwarm, 3.1 FL")]


def load(stage):
    eps = {}
    for p in (OUT / stage).glob("*/*/*/s*.json"):
        r = json.loads(p.read_text())
        eps[(r["model"], r["n"], r["design"], r["seed"])] = r
    return eps


def main():
    E = {"p1": load("p1"), "p4": load("p4")}
    base = E["p1"]
    sizes = sorted({k[1] for k in E["p4"]})
    rule_seeds, seeds = [200, 201, 202, 203, 204, 205], [200, 201, 202]

    def red(stage, m, n, d, s, metric):
        b, e = base.get(("rule", n, "none", s)), E[stage].get((m, n, d, s))
        if not b or not e or b["result"].get(metric) is None or e["result"].get(metric) is None:
            return None
        return 100.0 * (b["result"][metric] - e["result"][metric]) / max(b["result"][metric], 1.0)

    res = {"sizes": sizes}
    L = ["## PandemicEnv P4: an Eva-style allocator as a published reference design (descriptive)", "",
         "Registration: paper_nc/notes/prereg_pandemic_P4.md. Rules: seeds 200 to 205; models: seeds 200 to 202.", ""]
    for metric, head in (("variant_infections", "Variant infections by day 90"),
                         ("all_infections", "All infections, both strains (amendment M4)")):
        tab = {}
        L += [f"### {head}: reduction against no action (%, mean over seeds)", "",
              "| design | " + " | ".join(f"{n:,}" for n in sizes) + " |", "|---|" + "---|" * len(sizes)]
        for stage, m, d, lab in ROWS:
            cells = []
            for n in sizes:
                v = [red(stage, m, n, d, s, metric) for s in (rule_seeds if m == "rule" else seeds)]
                v = [x for x in v if x is not None]
                tab[f"{lab}|{n}"] = v
                cells.append(f"{np.mean(v):+.0f}" if v else "-")
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
        L.append("")
        diffs = {}
        for d, lab in (("swarm", "NatureSwarm"), ("coordinator", "State coordinator"), ("detect", "Detection program")):
            parts = []
            for n in sizes:
                v = []
                for m in (FL if d != "detect" else ["rule"]):
                    for s in (seeds if d != "detect" else rule_seeds):
                        a, b = red("p1", m, n, d, s, metric), red("p4", "rule", n, "eva", s, metric)
                        if a is not None and b is not None:
                            v.append(a - b)
                if len(v) >= 2:
                    bt = boot_one_sided(v, 0.0, greater=True)
                    diffs[f"{d}|{n}"] = {**bt, "diffs": v}
                    parts.append(f"{n:,}: {bt['mean']:+.1f} [{bt['lo']:+.1f}, {bt['hi']:+.1f}] (n={len(v)})")
            L.append(f"{lab} minus the Eva-style allocator (points; 95% bootstrap interval over "
                     f"{'model x seed units' if d != 'detect' else 'seeds'}): " + "; ".join(parts) + ".")
        res[metric] = {"reductions": tab, "differences": diffs}
        L.append("")
    L += ["### First detection, alert precision and pacing (means over seeds)", "",
          "| design | " + " | ".join(f"{n:,} first det. | {n:,} precision | {n:,} budget by d30" for n in sizes) + " |",
          "|---|" + "---|---|---|" * len(sizes)]
    for stage, m, d, lab in ROWS:
        cells = []
        for n in sizes:
            st = [episode_stats(E[stage][(m, n, d, s)]) for s in (rule_seeds if m == "rule" else seeds)
                  if (m, n, d, s) in E[stage]]
            if not st:
                cells += ["-", "-", "-"]
                continue
            pr = np.nanmean([x["alert_precision"] for x in st])
            cells += [f"{np.mean([x['first_detection'] for x in st]):.0f}", "-" if np.isnan(pr) else f"{100 * pr:.0f}%",
                      f"{100 * np.mean([x['budget_d30'] for x in st]):.0f}%"]
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L.append("")
    (OUT / "p4_summary.json").write_text(json.dumps(res, indent=1, default=str))
    (OUT / "p4_summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
