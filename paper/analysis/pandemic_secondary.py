#!/usr/bin/env python3
"""Registered secondary outcomes of the PandemicEnv main study (prereg_pandemic_main.md, "Outcome").

From the stored daily frames of each episode (scripts/pandemic_run.py, `_frame`):
  first detection   day of the first variant detection (team test or sequencing), from the episode result;
                    episodes that never detect the variant count as day 90 and are counted separately
  alert precision   share of alert county-days spent in counties where the variant was present that day
                    (at least one resident infectious with the variant)
  team placement    share of team-days spent in counties where the variant was present that day
Means over seeds for each design, model and size; P1 (scale) and the three P2 disruptions.

Exploratory measures (not registered; added after the primary results were seen, to explain them):
  budget pacing     share of the alert budget (0.1 x N x 90 county-days) spent by days 30 and 45
  teams in transit  share of team-days spent moving between counties (a moving team does not test that day)

  python3 scripts/pandemic_secondary.py      # experiments/pandemic/main_secondary.{json,md}
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = paper_root()
OUT = ROOT / "experiments/pandemic"
STAGES = ["p1", "p2-backlog", "p2-silent", "p2-weekly"]
NAMES = {"coordinator": "State coordinator", "swarm": "NatureSwarm", "board": "Shared board", "none": "No action",
         "thresholds": "CDC thresholds", "ears": "EARS alarms", "detect": "Detection program", "oracle": "Oracle"}
MODELS = {"rule": "", "gemini-2.5-flash-lite": " (2.5 FL)", "gemini-3.1-flash-lite": " (3.1 FL)",
          "gemini-4-argon": " (Argon)"}
ORDER = ["thresholds", "ears", "detect", "oracle", "coordinator", "board", "swarm"]


def episode_stats(r: dict) -> dict:
    fr = r["frames"]
    days = len(fr)
    a_tot = a_hit = t_tot = t_hit = 0
    for f in fr:
        v = np.asarray(f["var_inf"])
        present = v >= 1
        al = f["alerts"]
        a_tot += len(al)
        a_hit += int(present[al].sum()) if al else 0
        tm = [c for c in f["teams"] if c >= 0]
        t_tot += len(tm)
        t_hit += int(present[tm].sum()) if tm else 0
    fd = r["result"].get("first_detection_day")
    budget = 0.1 * r["n"] * days
    cum = np.cumsum([len(f["alerts"]) for f in fr])
    transit = float(np.mean([np.mean([x >= 0 for x in f["transit"]]) if f["transit"] else 0.0 for f in fr]))
    return {"first_detection": fd if fd is not None else days, "detected": fd is not None,
            "alert_days": a_tot, "alert_precision": a_hit / a_tot if a_tot else np.nan,
            "team_on_variant": t_hit / t_tot if t_tot else np.nan,
            "budget_d30": cum[min(29, days - 1)] / budget, "budget_d45": cum[min(44, days - 1)] / budget,
            "transit": transit}


def main():
    res = {}
    lines = ["## PandemicEnv main study: registered secondary outcomes", "",
             "Means over seeds. First detection: day of the first variant detection (never detected = day 90; the "
             "number of seeds that never detected it in brackets). Alert precision: share of alert county-days in "
             "counties where the variant was present that day. Teams on the variant: share of team-days in such "
             "counties.", ""]
    for stage in STAGES:
        rows = defaultdict(list)
        for p in sorted((OUT / stage).glob("*/*/*/s*.json")):
            r = json.loads(p.read_text())
            if r["design"] == "none" or "frames" not in r:
                continue
            rows[(r["n"], r["design"], r["model"])].append(episode_stats(r))
        if not rows:
            continue
        sizes = sorted({k[0] for k in rows})
        res[stage] = {f"{n}|{d}|{m}": {k: float(np.nanmean([s[k] for s in v])) for k in
                                         ("first_detection", "alert_precision", "team_on_variant", "alert_days",
                                          "budget_d30", "budget_d45", "transit")}
                      | {"never_detected": int(sum(not s["detected"] for s in v)), "seeds": len(v)}
                      for (n, d, m), v in rows.items()}
        lines += [f"### {stage}", "", "| design | " + " | ".join(
            f"{n} first det. | {n} alert prec. | {n} teams on var." for n in sizes) + " |",
                  "|---|" + "---|---|---|" * len(sizes)]
        keys = sorted({(d, m) for _, d, m in rows},
                      key=lambda dm: (ORDER.index(dm[0]) if dm[0] in ORDER else 99, list(MODELS).index(dm[1])))
        for d, m in keys:
            cells = []
            for n in sizes:
                s = res[stage].get(f"{n}|{d}|{m}")
                if s is None:
                    cells += ["-", "-", "-"]
                    continue
                nd = f" [{s['never_detected']}]" if s["never_detected"] else ""
                ap = "-" if np.isnan(s["alert_precision"]) else f"{100 * s['alert_precision']:.0f}%"
                tv = "-" if np.isnan(s["team_on_variant"]) else f"{100 * s['team_on_variant']:.0f}%"
                cells += [f"{s['first_detection']:.0f}{nd}", ap, tv]
            lines.append(f"| {NAMES.get(d, d)}{MODELS.get(m, ' ' + m)} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["### Exploratory (not registered): alert-budget pacing and team movement", "",
              "Share of the alert budget spent by day 30 and day 45, and share of team-days spent moving.", ""]
    for stage, tab in res.items():
        sizes = sorted({int(k.split("|")[0]) for k in tab})
        lines += [f"{stage}:", "", "| design | " + " | ".join(f"{n} by d30 | {n} by d45 | {n} moving" for n in sizes)
                  + " |", "|---|" + "---|---|---|" * len(sizes)]
        keys = sorted({tuple(k.split("|")[1:]) for k in tab},
                      key=lambda dm: (ORDER.index(dm[0]) if dm[0] in ORDER else 99, list(MODELS).index(dm[1])))
        for d, m in keys:
            cells = []
            for n in sizes:
                v = tab.get(f"{n}|{d}|{m}")
                cells += ["-"] * 3 if v is None else [f"{100 * v['budget_d30']:.0f}%", f"{100 * v['budget_d45']:.0f}%",
                                                       f"{100 * v['transit']:.0f}%"]
            lines.append(f"| {NAMES.get(d, d)}{MODELS.get(m, ' ' + m)} | " + " | ".join(cells) + " |")
        lines.append("")
    (OUT / "main_secondary.json").write_text(json.dumps(res, indent=1))
    (OUT / "main_secondary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
