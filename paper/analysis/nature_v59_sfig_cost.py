#!/usr/bin/env python3
"""v59 Supplementary Figure: victims rescued against prompt tokens per episode with 128 drones (stored episodes only).

No model call and no new experiment. Every plotted value is a mean over stored episodes:
  a. Growing-team study, 128 drones, three smaller models, both worlds, seeds 0 to 2. Rows of
     experiments/nc/v40/resources.csv (scripts/nc_v40_resources.py; Supplementary Table 13b), and the greedy planner
     (no model) from the stored centre-design study (scripts/nc_centre.py loaders). Rescued: mean of the two worlds'
     means, the convention of Supplementary Table 13b.
  b. Budget-matched study, 128 drones, same models and worlds, seeds 4500 to 4503 (scripts/nc_v45_budget_matched.py
     loader): response-threshold drones, the coordinator, the token-matched coordinator (one call per batch of eight
     idle drones), the call-matched coordinator (one call per idle drone) and neighbour-only NatureSwarm. Rescued:
     mean over the 24 episodes of each arm, as in the study's table.

Writes paper_nature/figures/nat_v59_sfig_cost.{pdf,png}, experiments/nc/v59/cost_performance.csv and (replacing an
earlier copy of the same section only) a section of experiments/RESULTS_NC.md.

  PYTHONPATH=scripts python3 scripts/nature_v59_sfig_cost.py [--no-write]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

import nsw_display  # noqa: F401,E402  (figure text shows NatureSwarm)
import nature_style as ns  # noqa: E402
import nc_centre as NCA  # noqa: E402
import nc_planner_tool as P  # noqa: E402
import nc_v30_p_cadence_run as R  # noqa: E402
import nc_v40_resources as V40  # noqa: E402
import nc_v45_budget_matched as BM  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

HEAD = "## v59: victims rescued against prompt tokens per episode with 128 drones (stored data)"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
OUT = ROOT / "experiments/nc/v59"
VIOLET, TEAL, DARK, MAG = ns.COL["coordinator"], ns.COL["threshold"], ns.COL["Mosaic, neighbour-only"], ns.COL["Mosaic"]
INK, INK2, INK3 = ns.INK, ns.INK2, ns.INK3

# label in resources.csv -> (figure label, colour, marker, filled)
A_STYLE = {
    "coordinator": ("Coordinator", VIOLET, "o", True),
    "matched control (district options, one-tick cadence)": ("Matched control", VIOLET, "o", False),
    "coordinator with a planner tool": ("Coordinator with\nplanner tool", VIOLET, "P", True),
    "state-table coordinator": ("State-table\ncoordinator", VIOLET, "s", False),
    "per-district coordinators": ("Per-district\ncoordinators", VIOLET, "v", False),
    "two-level coordinator": ("Two-level\ncoordinator", VIOLET, "d", False),
    "response-threshold drones": ("Response-threshold\ndrones", TEAL, "^", True),
    "neighbour-only Mosaic": ("Neighbour-only\nMosaic", DARK, "D", True),
    "whole-network Mosaic": ("Hand-made\nMosaic", MAG, "D", False),
}
B_STYLE = {
    BM.T: ("Response-threshold\ndrones", TEAL, "^", True),
    BM.H: ("Coordinator", VIOLET, "o", True),
    BM.CB8: ("Token-matched\ncoordinator", VIOLET, "s", True),
    BM.CB1: ("Call-matched\ncoordinator", VIOLET, "X", True),
    BM.MN: ("Neighbour-only\nMosaic", DARK, "D", True),
}


def panel_a() -> pd.DataFrame:
    rows = [r for r in V40.span_rows() if r["size"] == 128 and r["design"] in A_STYLE]
    al, _ = NCA.load(P.SOURCES + (("cadence", R.SPAN_OUT),))
    g = al[(al.design == NCA.GRD) & (al.n == 128) & al.seed.isin([0, 1, 2])]
    rows.append({"study": "growing teams", "design": "greedy planner (no model)", "size": 128, "episodes": int(len(g)),
                 "calls": 0.0, "prompt_tokens": 0.0, "output_tokens": 0.0,
                 "rescued": float(g.groupby("world").score.mean().mean() * 100), "units": "2 worlds x 3 seeds"})
    return pd.DataFrame(rows)


def panel_b() -> pd.DataFrame:
    A = BM.load()
    rows = []
    for a in BM.ARMS:
        x = A[A.arm == a]
        rows.append({"study": "budget-matched", "design": BM.ALAB[a], "arm": a, "size": 128, "episodes": int(len(x)),
                     "calls": float(x.calls.mean()), "prompt_tokens": float(x.in_tok.mean()),
                     "output_tokens": float(x.out_tok.mean()), "rescued": float(x.score.mean() * 100),
                     "units": "3 models x 2 worlds x 4 seeds"})
    return pd.DataFrame(rows)


def draw(TA: pd.DataFrame, TB: pd.DataFrame):
    ns.apply()
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(183 * ns.MM, 78 * ns.MM), gridspec_kw={"wspace": 0.30})
    X0 = 4.2e4                                             # position of the design that calls no model
    for ax in (axa, axb):
        ax.set_xscale("log")
        ax.set_ylim(28, 95)
        ax.set_ylabel("Victims rescued (%)")
        ax.set_xlabel("Prompt tokens per episode (log scale)")
        ns.ygrid(ax)
    # ---- a
    offs = {"coordinator": (0, -7, "center", "top"), "matched control (district options, one-tick cadence)": (4, 7, "center", "bottom"),
            "coordinator with a planner tool": (0, -7, "center", "top"), "state-table coordinator": (0, -7, "center", "top"),
            "per-district coordinators": (-7, 3, "right", "center"), "two-level coordinator": (0, -7, "center", "top"),
            "response-threshold drones": (-6, 9, "center", "bottom"), "neighbour-only Mosaic": (8, 6, "left", "center"),
            "whole-network Mosaic": (0, -7, "center", "top")}
    for _, r in TA.iterrows():
        if r.design.startswith("greedy"):
            axa.plot([X0], [r.rescued], marker="X", ms=5.2, color=ns.COL["greedy planner"], mec="white", mew=0.4, lw=0, zorder=5,
                     clip_on=False)
            axa.annotate("Greedy planner\n(no model call)", (X0, r.rescued), xytext=(-4, 6), textcoords="offset points",
                         fontsize=6, color=INK, ha="left", va="bottom", linespacing=1.05)
            continue
        lab, col, mk, filled = A_STYLE[r.design]
        axa.plot([r.prompt_tokens], [r.rescued], marker=mk, ms=5.0, color=col, mfc=col if filled else "white", mec=col,
                 mew=0.9, lw=0, zorder=5)
        dx, dy, ha, va = offs[r.design]
        axa.annotate(lab, (r.prompt_tokens, r.rescued), xytext=(dx, dy), textcoords="offset points", fontsize=6,
                     color=col, ha=ha, va=va, linespacing=1.05)
    axa.set_xlim(3.0e4, 9e6)
    axa.set_xticks([X0, 1e5, 1e6])
    axa.set_xticklabels(["0", "100,000", "1 million"])
    axa.minorticks_off()
    axa.axvline(6.5e4, color=ns.RULE, lw=0.5, ls=(0, (2, 2)), zorder=0)
    axa.set_title("Stored span-study designs, seeds 0 to 2", fontsize=7)
    ns.letter(axa, "a")
    # ---- b
    offb = {BM.T: (-7, 6, "right", "center"), BM.H: (0, -7, "center", "top"), BM.CB8: (0, -7, "center", "top"),
            BM.CB1: (0, 8, "center", "bottom"), BM.MN: (8, 4, "left", "center")}
    for _, r in TB.iterrows():
        lab, col, mk, filled = B_STYLE[r.arm]
        axb.plot([r.prompt_tokens], [r.rescued], marker=mk, ms=5.0, color=col, mfc=col if filled else "white", mec=col,
                 mew=0.9, lw=0, zorder=5)
        dx, dy, ha, va = offb[r.arm]
        axb.annotate(f"{lab}\n{r.calls:,.0f} calls", (r.prompt_tokens, r.rescued), xytext=(dx, dy),
                     textcoords="offset points", fontsize=6, color=col, ha=ha, va=va, linespacing=1.05)
    axb.set_xlim(2.0e5, 4e7)
    axb.set_xticks([1e6, 1e7])
    axb.set_xticklabels(["1 million", "10 million"])
    axb.minorticks_off()
    axb.set_title("Coordinators given the drones' budget, new seeds", fontsize=7)
    ns.letter(axb, "b")
    ns.lint(fig)
    ns.save(fig, "nat_v59_sfig_cost", outdir=ROOT / "paper_nature/figures", tight=True)


def section(TA, TB) -> list:
    L = [HEAD, "",
         "Stored episodes only (no model call, no API cost). Code: scripts/nature_v59_sfig_cost.py; table in "
         "experiments/nc/v59/cost_performance.csv; figure paper_nature/figures/nat_v59_sfig_cost.pdf. Descriptive. "
         "Panel a: 128 drones, the three smaller models, both span worlds, seeds 0-2 (rows of the v40 resources table; "
         "victims rescued = mean of the two worlds' means); the greedy planner calls no model (2 worlds x 3 seeds). "
         "Panel b: the v45 budget-matched study, 128 drones, seeds 4500-4503 (mean over the 24 episodes of each arm).", "",
         "| panel | design | episodes | calls per episode | prompt tokens per episode | victims rescued (%) |", "|---|---|---|---|---|---|"]
    for p, T in (("a", TA), ("b", TB)):
        for _, r in T.iterrows():
            L.append(f"| {p} | {r.design} | {r.episodes} | {r.calls:,.1f} | {r.prompt_tokens:,.0f} | {r.rescued:.1f} |")
    return L + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    TA, TB = panel_a(), panel_b()
    L = section(TA, TB)
    print("\n".join(L))
    draw(TA, TB)
    if a.no_write:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat([TA.assign(panel="a"), TB.assign(panel="b")]).to_csv(OUT / "cost_performance.csv", index=False)
    t = RESULTS.read_text()
    if HEAD in t:
        i = t.index(HEAD)
        j = t.find("\n## ", i + 10)
        t = t[:i] + "\n".join(L) + (t[j:] if j > 0 else "\n")
    else:
        t = t.rstrip("\n") + "\n\n" + "\n".join(L) + "\n"
    RESULTS.write_text(t)


if __name__ == "__main__":
    main()
