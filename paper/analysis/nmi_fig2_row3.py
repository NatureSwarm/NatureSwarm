#!/usr/bin/env python3
"""The third row of the NMI Fig. 2 (v58, author's request of 21 November 2026: every test bed should show its core
evaluation in the main figures; PandemicEnv had none).

  g  One day of a recorded episode of the registered confirmation study (Dallas, 256 counties, NatureSwarm run by
     Gemini 3.1 Flash-Lite, seed 300, day 40): counties sized by population and shaded by the variant's infections,
     the strongest commuting link of each county, testing teams and local alerts (as Supplementary Fig. 29a, smaller).
  h  Variant infections averted against no action, by number of counties, for the state coordinator and NatureSwarm
     run by the same two smaller models and for the detection program without a model; the registered confirmation
     study (P5), means over seeds 300 to 302, read from experiments/pandemic/p5_summary_variant.json (the same values as
     Supplementary Fig. 29c).

Called by scripts/nature_v44_fig_natureswarm.py.
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import re
from pathlib import Path

import numpy as np

import nature_style as ns
import nature_picto as P
import nature_v49_fig2 as F2

ROOT = paper_root()
BODY, NOTE = F2.BODY, 5.2
SIZES = [16, 32, 64, 256, 1024]
GREEN = "#2A9D5C"
EP_P6 = ROOT / "experiments/pandemic/p6/gemini-3.1-flash-lite/dallas-256/swarm4/s400.json"   # round 30


def pandemic(fig, L, x, y, w, h):
    """g: lines end in labels at the right; returns the end values for the console"""
    J = json.loads((ROOT / "experiments/pandemic/p5_summary_variant.json").read_text())
    R = J["rows"]
    ax = L.ax(x, y, w, h)
    X = np.arange(len(SIZES))
    rows = [("swarm2 (gemini-3.1-flash-lite)", P.MOSAIC, "-", "D", "NatureSwarm"),
            ("swarm2 (gemini-2.5-flash-lite)", P.MOSAIC, (0, (3.5, 1.8)), "D", None),
            ("detection program", GREEN, "-", "s", "Detection program"),
            ("coordinator (gemini-2.5-flash-lite)", P.COORD, (0, (3.5, 1.8)), "o", None),
            ("coordinator (gemini-3.1-flash-lite)", P.COORD, "-", "o", "State coordinator")]
    ends = {}
    for label, col, ls, mk, lab in rows:
        v = [float(np.mean(R[label][str(n)])) for n in SIZES]
        ax.plot(X, v, color=col, lw=1.0, ls=ls, marker=mk, ms=2.6, mfc=col, mec="white", mew=0.35, zorder=4)
        ends[label] = v
    ax.set_xticks(X)
    ax.set_xticklabels(["16", "32", "64", "256", "1,024"])
    ax.set_xlim(-0.25, len(SIZES) - 0.75)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Counties", labelpad=1.0)
    ax.set_ylabel("Variant infections\naverted (%)", labelpad=1.0, linespacing=1.0)
    # labels at the right end, each in the colour of its design
    lab = dict(fontsize=BODY, va="center", ha="left", transform=ax.transData, clip_on=False)
    ns_hi = max(ends["swarm2 (gemini-3.1-flash-lite)"][-1], ends["swarm2 (gemini-2.5-flash-lite)"][-1])
    ax.text(X[-1] + 0.25, ns_hi + 8.0, "NatureSwarm", color=P.MOSAIC_TXT, **lab)
    ax.text(X[-1] + 0.25, ends["detection program"][-1] - 6.5, "detection program,\nno model", color=GREEN,
            linespacing=1.0, **lab)
    ax.text(X[-1] + 0.25, 33.0, "state\ncoordinator", color=P.COORD, linespacing=1.0, **lab)
    # the two models: solid and dashed lines
    kx = dict(transform=ax.transAxes, fontsize=NOTE, va="center", ha="left", color=P.MUTED, clip_on=False)
    for i, (ls, name) in enumerate(((("-"), "Gemini 3.1 Flash-Lite"), ((0, (3.5, 1.8)), "Gemini 2.5 Flash-Lite"))):
        yy = 0.30 - 0.16 * i
        ax.plot([1.30, 1.40], [yy, yy], transform=ax.transAxes, color=P.MUTED, lw=0.8, ls=ls, clip_on=False)
        ax.text(1.43, yy, name, **kx)
    return {k: round(v[-1], 1) for k, v in ends.items()}


def county_map(cv, x0, y0, w, h):
    """g: the map of Supplementary Fig. 29a drawn at this size (radii scaled with the map)"""
    import nature_v50_sfig_pandemic as SF
    r = json.loads(EP_P6.read_text())          # round 30: the registered confirmation P6
    xy, pop = np.array(r["xy_km"], float), np.array(r["pop"], float)
    f = r["frames"][SF.DAY]
    var = np.array(f["var_inf"], float)
    s = min((w - 2) / np.ptp(xy[:, 0]), (h - 2) / np.ptp(xy[:, 1]))
    px = x0 + w / 2 + (xy[:, 0] - (xy[:, 0].max() + xy[:, 0].min()) / 2) * s
    py = y0 + h / 2 - (xy[:, 1] - (xy[:, 1].max() + xy[:, 1].min()) / 2) * s
    k = w / 64.0
    rad = k * (0.55 + 2.6 * np.sqrt(pop / pop.max()))
    for c, ps in enumerate(r["partners"]):
        if ps:
            q = int(ps[0])
            P.line(cv, [(px[c], py[c]), (px[q], py[q])], "#C9CED6", 0.25, 1.5)
    lv = np.log1p(var) / np.log1p(max(var.max(), 1.0))
    for c in np.argsort(-rad):
        P.circle(cv, px[c], py[c], rad[c], fill=SF.RED(lv[c]), edge="#8E8E88", lw=0.2, z=2 + lv[c])
    for c in f["alerts"]:
        P.circle(cv, px[c], py[c], rad[c] + 0.45, fill="none", edge=SF.ALERT, lw=0.7, z=6)
    for c in set(f["teams"]):
        P.rect(cv, px[c] - 0.4, py[c] - 0.4, 0.8, 0.8, fill=SF.TEAMC, edge="white", lw=0.2, z=7)
    return dict(counties=len(pop), alerts=len(f["alerts"]), teams=len(f["teams"]))


def map_key(cv, x, y):
    import nature_v50_sfig_pandemic as SF
    P.circle(cv, x + 1.2, y, 1.1, fill=SF.RED(0.8), edge="#8E8E88", lw=0.2)
    P.text(cv, x + 3.2, y, "county; darker:\nmore variant infections", size=NOTE, color=P.MUTED)
    P.circle(cv, x + 1.2, y + 6.0, 1.3, fill="none", edge=SF.ALERT, lw=0.8)
    P.text(cv, x + 3.2, y + 6.0, "local alert", size=NOTE, color=P.MUTED)
    P.rect(cv, x + 0.7, y + 10.3, 1.0, 1.0, fill=SF.TEAMC)
    P.text(cv, x + 3.2, y + 10.8, "testing team", size=NOTE, color=P.MUTED)
    P.line(cv, [(x, y + 15.2), (x + 2.4, y + 15.2)], "#C9CED6", 0.5, 2)
    P.text(cv, x + 3.2, y + 15.2, "strongest\ncommuting link", size=NOTE, color=P.MUTED)


BOARD = "#5E7088"      # round 39: the message board (Fig. 1b's slate)


def _board_rec(m, n, s):
    import json
    p = ROOT / "experiments/pandemic/r39" / m / f"dallas-{n}" / "board-all" / f"s{s}.json"
    return json.loads(p.read_text()) if p.exists() else None


def pandemic_both(fig, L, x, y, w, h):
    """h, round 30: two charts side by side, infections with the variant (left, the task's score) and all infections
    (right), averted against no action, from the registered confirmation P6 (Dallas, seeds 400 to 402; read through
    scripts/pandemic_analyze_p6.py, the values of Supplementary Note 32): NatureSwarm with general alerts, the state
    coordinator run by the same two models and the detection program without a model."""
    import pandemic_analyze_p6 as A6
    rows = [("swarm4 (gemini-3.1-flash-lite)", P.MOSAIC, "-", "D"),
            ("swarm4 (gemini-2.5-flash-lite)", P.MOSAIC, (0, (3.5, 1.8)), "D"),
            ("detection program", GREEN, "-", "s"),
            ("coordinator (gemini-2.5-flash-lite)", P.COORD, (0, (3.5, 1.8)), "o"),
            ("coordinator (gemini-3.1-flash-lite)", P.COORD, "-", "o")]

    board = [("board-all (gemini-3.1-flash-lite)", BOARD, "-", "s"), ("board-all (gemini-2.5-flash-lite)", BOARD, (0, (3.5, 1.8)), "s")]
    # round 39: the message board, once its episodes have run (Gemini 3.1 Flash-Lite to 256 counties, Gemini 2.5
    # Flash-Lite to 1,024; amendment A2 of registrations/plan_r39_message_board.md)
    need = [(m, n, s) for m in ("gemini-2.5-flash-lite", "gemini-3.1-flash-lite") for n in SIZES for s in A6.SEEDS
            if not (m == "gemini-3.1-flash-lite" and n == 1024)]
    if all(_board_rec(*j) is not None for j in need):
        rows = rows[:2] + board + rows[2:]

    def p6(metric, label):
        if label == "detection program":
            m, d = "rule", "detect"
        else:
            d, m = label.split(" (")[0], label.split(" (")[1].rstrip(")")
        if d == "board-all":
            return {str(n): ([100 * (1 - _board_rec(m, n, s)["result"][metric] / A6.rec("rule", n, "none", s)["result"][metric])
                              for s in A6.SEEDS] if _board_rec(m, n, A6.SEEDS[0]) is not None else [float("nan")])
                    for n in SIZES}
        return {str(n): [A6.red(metric, m, n, d, s) for s in A6.SEEDS] for n in SIZES}
    gap, cw = 9.0, (w - 9.0) / 2
    X = np.arange(len(SIZES))
    ends = {}
    for k, (metric, top, name) in enumerate((("variant_infections", 100, "Variant"),
                                             ("all_infections", 60, "All infections"))):
        R = {label: p6(metric, label) for label, _, _, _ in rows}
        ax = L.ax(x + k * (cw + gap), y, cw, h)
        for label, col, ls, mk in rows:
            v = [float(np.mean(R[label][str(n)])) for n in SIZES]
            ax.plot(X, v, color=col, lw=1.0, ls=ls, marker=mk, ms=2.4, mfc=col, mec="white", mew=0.35, zorder=4)
            ends[(name, label)] = v
        ax.set_xticks(X)
        ax.set_xticklabels(["16", "32", "64", "256", "1,024"], fontsize=BODY - 0.4)
        ax.set_xlim(-0.3, len(SIZES) - 0.7)
        ax.set_ylim(0, top)
        ax.set_yticks([0, top // 2, top])
        ax.set_xlabel("Counties", labelpad=1.0)
        if k == 0:
            ax.set_ylabel("Infections\naverted (%)", labelpad=1.0, linespacing=1.0)
        ax.text(0.03, 1.02, name, transform=ax.transAxes, fontsize=BODY, ha="left", va="bottom", color=P.INK
                if hasattr(P, "INK") else "#222222")
    # labels at the right of the second chart, each in the colour of its design
    lab = dict(fontsize=BODY, va="center", ha="left", transform=ax.transData, clip_on=False)
    e = {lb: ends[("All infections", lb)][-1] for lb, _, _, _ in rows}
    ns_y = max(e["swarm4 (gemini-3.1-flash-lite)"], e["swarm4 (gemini-2.5-flash-lite)"])
    co_y = (e["coordinator (gemini-2.5-flash-lite)"] + e["coordinator (gemini-3.1-flash-lite)"]) / 2
    de_y = min(e["detection program"], co_y - 13.0)
    ax.text(X[-1] + 0.35, ns_y, "NatureSwarm", color=P.MOSAIC_TXT, **lab)
    board = any(r[0].startswith("board-all") for r in rows)
    # round 39: the board ends next to the state coordinators, so its label sits above theirs and theirs a little lower
    ax.text(X[-1] + 0.35, co_y + (-1.0 if board else 2.0), "state\ncoordinator", color=P.COORD, linespacing=1.0, **lab)
    ax.text(X[-1] + 0.35, de_y - 3.0, "detection program,\nno model", color=GREEN, linespacing=1.0, **lab)
    if board:
        bo_y = max(e["board-all (gemini-2.5-flash-lite)"], co_y) + 9.0
        ax.text(X[-1] + 0.35, bo_y, "message board", color=BOARD, **lab)
    kx = dict(transform=ax.transAxes, fontsize=NOTE, va="center", ha="left", color=P.MUTED, clip_on=False)
    for i, (ls, nm) in enumerate((("-", "Gemini 3.1 Flash-Lite"), ((0, (3.5, 1.8)), "Gemini 2.5 Flash-Lite"))):
        yy = -0.30 - 0.14 * i
        ax.plot([1.08, 1.22], [yy, yy], transform=ax.transAxes, color=P.MUTED, lw=0.8, ls=ls, clip_on=False)
        ax.text(1.26, yy, nm, **kx)
    return {f"{a}|{b}": round(v[-1], 1) for (a, b), v in ends.items()}
