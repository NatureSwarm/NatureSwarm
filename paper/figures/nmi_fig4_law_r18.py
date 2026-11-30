#!/usr/bin/env python3
"""The law row of the NMI Fig. 4 from v59 (round 18, author's decisions L-1 to L-3 of 21 November 2026).

  e  the coordinator's own rescues against team size for the seven models of the law, with the law fitted on 8 to 32
     drones (solid) and its predictions (dashed); rings, runs after the law was written; grey band, the score of the
     three smaller models' response-threshold drones (each run by the same model as its coordinator), which the
     coordinators cross at their spans of control
  f  predicted against observed rescues for the 17 larger teams (form A: loss per doubling fitted on 8 to 32 drones)
  g  each model's loss per doubling against the rise per doubling in its share of orders that send a drone into another
     district, with the line of one cost per misplaced order (kappa)

Every value is read from experiments/law_r18/b1_results.json (scripts: experiments/law_r18/b1_law_reanalysis.py).
Called by scripts/nature_v49_fig4.py build() in the NMI variant.
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import math
from pathlib import Path

import numpy as np

import nature_style as ns
import nature_fig8_laws as LW

ROOT = paper_root()
B1 = json.loads((ROOT / "experiments/law_r18/b1_results.json").read_text())
BODY = 5.8
INK, INK2, INK3 = ns.INK, ns.INK2, ns.INK3
ARGON = "Gemini 4 Argon"
ORDER = ["Gemini 4 Argon", "Gemini 3.6 Flash", "Gemini 2.5 Flash", "Llama 4 Maverick", "Gemini 3.1 Flash-Lite",
         "Gemini 2.5 Flash-Lite", "gpt-oss 20B"]
SMALL = ["Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B"]
P = 100.0


def late(m, n):
    return n > 32 and (m in LW.LATE_MODELS or (m == ARGON and n > 128))


def S(m):
    return {int(n): v * P for n, v in B1["models"][m]["S_c"].items()}


def own_law(ax):
    """e"""
    lv = [B1["models"][m]["own_threshold"]["level"] * P for m in SMALL]
    ax.axhspan(min(lv), max(lv), color=ns.tint(ns.COL["threshold"], 0.16), lw=0, zorder=0)
    ax.plot([5.0, 5.0], [8, 97], color=ns.NEUTRAL2, lw=0.5, zorder=0)
    ends = {}
    for m in ORDER:
        col, mk = LW.MSTY[m]
        r = B1["models"][m]
        s8, b = r["S8_fit"] * P, r["beta"] * P
        last = math.log2(max(S(m)))
        x0, x1 = np.linspace(3, 5, 20), np.linspace(5, last, 30)
        ax.plot(x0, s8 - b * (x0 - 3), color=col, lw=0.9, zorder=3, solid_capstyle="round")
        ax.plot(x1, s8 - b * (x1 - 3), color=col, lw=0.7, ls=(0, (3.2, 1.8)), zorder=3)
        ms = 6.0 if mk == "*" else 3.9
        for n, v in sorted(S(m).items()):
            x = math.log2(n)
            ax.plot([x], [v], marker=mk, ms=ms, color=col, mec="white", mew=0.35, lw=0, zorder=7 if m == ARGON else 5)
            if late(m, n):
                ax.plot([x], [v], marker="o", ms=ms + 2.0, mfc="none", mec=col, mew=0.4, lw=0, zorder=4)
        n_last = max(S(m))
        ends[m] = (math.log2(n_last), S(m)[n_last])
    five = ORDER[2:]                     # Argon and Gemini 3.6 Flash are named above the points of Argon's large teams
    ys = ns.spread([ends[m][1] for m in five], 4.6, lo=12, hi=76)
    for m, yl in zip(five, ys):
        x, y = ends[m]
        col, mk = LW.MSTY[m]
        ax.plot([x + 0.37], [yl], marker=mk, ms=2.9, color=col, mec="white", mew=0.3, lw=0, zorder=6)
        t = ax.text(x + 0.52, yl, m, fontsize=BODY, va="center", ha="left", color=INK, zorder=6)
        ax.annotate(f"{y:.0f}%", xy=(1, 0.5), xycoords=t, xytext=(3.0, 0), textcoords="offset points", fontsize=BODY,
                    va="center", ha="left", color=INK2, zorder=6)
        if abs(yl - y) > 1.5:
            ax.plot([x + 0.12, x + 0.28], [y, yl], color=INK3, lw=0.35, zorder=2)
    for k, m in enumerate((ARGON, "Gemini 3.6 Flash")):
        x, y = ends[m]
        col, mk = LW.MSTY[m]
        yy = 96.0 - 4.6 * k
        ax.plot([6.0], [yy], marker=mk, ms=4.4 if mk == "*" else 2.9, color=col, mec="white", mew=0.3, lw=0, zorder=6)
        t = ax.text(6.15, yy, m, fontsize=BODY, va="center", ha="left", color=INK, zorder=6)
        ax.annotate(f"{y:.0f}% at {2 ** x:,.0f}", xy=(1, 0.5), xycoords=t, xytext=(3.0, 0), textcoords="offset points",
                    fontsize=BODY, va="center", ha="left", color=INK2, zorder=6)
    ax.set_xlim(2.7, 10.35)
    ax.set_ylim(8, 98)
    ax.set_xticks(range(3, 11))
    ax.set_xticklabels(["8", "16", "32", "64", "128", "256", "512", "1,024"])
    ax.set_yticks([20, 40, 60, 80])
    ax.set_xlabel("Team size (drones)")
    ax.set_ylabel("Victims rescued by the coordinator (%)")
    ax.spines["bottom"].set_bounds(3, 10)
    ax.spines["left"].set_bounds(20, 90)
    ax.plot([3.0], [16.0], marker="o", ms=5.0, mfc="none", mec=INK2, mew=0.4, lw=0)
    ax.text(3.17, 16.0, "run after the law", fontsize=BODY, va="center", ha="left", color=INK)
    ax.text(4.92, 9.0, "fitted on 8 to 32", fontsize=BODY, va="bottom", ha="right", color=INK2)
    ax.text(5.10, 9.0, "predicted", fontsize=BODY, va="bottom", ha="left", color=INK2)


L7DIR = ROOT / "experiments/law_r18/l7"


def l7_points():
    """(predicted, observed) in percent for the registered test L-7 (form beta = kappa g), or [] before it ends"""
    f = L7DIR / "evaluation_L7.json"
    if not f.exists():
        return []
    ev = json.loads(f.read_text())
    pred = json.loads((L7DIR / "predictions_L7.json").read_text())
    return [(pred["models"][m]["pred"][n]["B"] * P, r["S"][n] * P) for m, r in ev["models"].items() for n in ("64", "128")]


def l7_mae():
    pts = l7_points()
    return float(np.mean([abs(o - p) for p, o in pts])) if pts else None


def parity(ax):
    """f; returns the mean absolute error over the 17 larger teams and over the six models at 64 and 128 drones"""
    lo, hi = 0.0, 100.0
    ax.plot([lo, hi], [lo, hi], color=INK3, lw=0.5, ls=(0, (2.5, 1.5)), zorder=1)
    errs, six = [], []
    for m in ORDER:
        col, mk = LW.MSTY[m]
        r = B1["models"][m]
        for n, p in r["pred"].items():
            n = int(n)
            o = S(m)[n]
            p *= P
            errs.append(abs(o - p))
            if m != "gpt-oss 20B" and n <= 128:
                six.append(abs(o - p))
            ms = 5.0 if mk == "*" else 3.2
            ax.plot([p], [o], marker=mk, ms=ms, color=col, mec="white", mew=0.35, lw=0, zorder=7 if m == ARGON else 5)
            if late(m, n):
                ax.plot([p], [o], marker="o", ms=ms + 1.8, mfc="none", mec=col, mew=0.4, lw=0, zorder=4)
    for p, o in l7_points():                     # the registered test on four new models (L-7), predicted in advance
        ax.plot([p], [o], marker="D", ms=2.9, mfc="white", mec=INK, mew=0.6, lw=0, zorder=8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 50, 100])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Predicted (%)", labelpad=1.5)
    ax.set_ylabel("Observed (%)", labelpad=1.5)
    ax.text(3, 97, "dashed:\npredicted = observed", fontsize=BODY, va="top", ha="left", color=INK2, linespacing=1.0)
    go = B1["models"]["gpt-oss 20B"]
    p, o = go["pred"]["128"] * P, S("gpt-oss 20B")[128]
    ax.annotate("gpt-oss 20B", xy=(p, o), xytext=(p + 8, o - 6), fontsize=BODY, color=INK2, va="center",
                arrowprops=dict(arrowstyle="-", lw=0.35, color=INK3))
    return float(np.mean(errs)), float(np.mean(six))


def mechanism(ax):
    """g"""
    k = -B1["within_model"]["kappa_far"]
    xx = np.linspace(0, 23, 10)
    ax.plot(xx, k * xx, color=ns.COL["coordinator"], lw=0.7, ls=(0, (3, 2)), zorder=1)
    for r in B1["across_models"]:
        m = r["model"]
        g, b = r["far_growth_all"] * P, r["beta_all"] * P
        if m in LW.MSTY:
            col, mk = LW.MSTY[m]
            ax.plot([g], [b], marker=mk, ms=6.0 if mk == "*" else 3.9, color=col, mec="white", mew=0.35, lw=0, zorder=5)
        else:                                       # ran with 8 to 32 drones only
            ax.plot([g], [b], marker="o", ms=3.4, mfc="white", mec=INK3, mew=0.7, lw=0, zorder=5)
    ax.text(0.8, 16.0, f"dashed: {k:.2f} points\nof rescues per point\nof such orders", fontsize=BODY, ha="left",
            va="top", color=INK2, linespacing=1.0)
    ax.text(22.8, 1.2, "open: 8 to 32\ndrones only", fontsize=BODY, ha="right", va="bottom", color=INK2,
            linespacing=1.0)
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 17)
    ax.set_xticks([0, 10, 20])
    ax.set_yticks([0, 5, 10, 15])
    ax.set_xlabel("Rise in orders into another\ndistrict per doubling (points)", labelpad=1.5)
    ax.set_ylabel("Loss per doubling (points)", labelpad=1.5)
    return B1["corr"]["seven_all_sizes"]
