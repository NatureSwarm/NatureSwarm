#!/usr/bin/env python3
"""Supplementary figure on PandemicEnv (v50): a, one day of a recorded episode of the registered confirmation P5 (Dallas,
256 counties, NatureSwarm's second version run by Gemini 3.1 Flash-Lite, seed 300, day 40): counties sized by
population and shaded by the variant's infections, the strongest commuting link of each county, testing teams and
local alerts. b, who decides, as a drawing. c, the confirmation: reduction in variant infections against no action by
number of counties, means over seeds 300 to 302 (experiments/pandemic/p5_summary_variant.json; every value is read
from that file).

  python3 scripts/nature_v50_sfig_pandemic.py [OUTDIR]     # nat_v50_sfig_pandemic.pdf and .png (default paper_nmi/figures)
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = paper_root()
os.environ.setdefault("NATURE_FIG_STYLE", "nmi")
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import nature_style as ns  # noqa: E402
import nature_picto as P  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

W, H = 180.0, 92.0
BODY, NOTE, TITLE = 5.8, 5.2, 6.5
EP = ROOT / "experiments/pandemic/p5/gemini-3.1-flash-lite/dallas-256/swarm2/s300.json"
DAY = 40
SIZES = [16, 32, 64, 256, 1024]
ALERT, TEAMC, GREEN = "#3B2A6B", "#1F1F1F", "#2A9D5C"
RED = LinearSegmentedColormap.from_list("v", ["#FFFFFF", "#F6C9C0", "#E0705C", "#B3261E"])


def map_panel(cv, x0, y0, w, h):
    r = json.loads(EP.read_text())
    xy, pop = np.array(r["xy_km"], float), np.array(r["pop"], float)
    f = r["frames"][DAY]
    var = np.array(f["var_inf"], float)
    sx = (w - 4) / (xy[:, 0].max() - xy[:, 0].min())
    sy = (h - 4) / (xy[:, 1].max() - xy[:, 1].min())
    s = min(sx, sy)
    px = x0 + w / 2 + (xy[:, 0] - (xy[:, 0].max() + xy[:, 0].min()) / 2) * s
    py = y0 + h / 2 - (xy[:, 1] - (xy[:, 1].max() + xy[:, 1].min()) / 2) * s
    rad = 0.55 + 2.6 * np.sqrt(pop / pop.max())
    for c, ps in enumerate(r["partners"]):                       # the strongest commuting link of each county
        if ps:
            q = int(ps[0])
            P.line(cv, [(px[c], py[c]), (px[q], py[q])], "#C9CED6", 0.3, 1.5)
    lv = np.log1p(var) / np.log1p(max(var.max(), 1.0))
    for c in np.argsort(-rad):
        P.circle(cv, px[c], py[c], rad[c], fill=RED(lv[c]), edge="#8E8E88", lw=0.25, z=2 + lv[c])
    for c in f["alerts"]:
        P.circle(cv, px[c], py[c], rad[c] + 0.55, fill="none", edge=ALERT, lw=0.9, z=6)
    for c in set(f["teams"]):
        P.rect(cv, px[c] - 0.55, py[c] - 0.55, 1.1, 1.1, fill=TEAMC, edge="white", lw=0.25, z=7)
    return dict(counties=len(pop), alerts=len(f["alerts"]), teams=len(f["teams"]), variant=int(var.sum()))


def who_panel(cv, x0, y0, w):
    # the state coordinator: every county reports to it and gets its orders from it
    cx, cy = x0 + w / 2, y0 + 5.0
    pts = [(x0 + 5 + k * (w - 10) / 4, y0 + 19.0) for k in range(5)]
    for px, py in pts:
        P.line(cv, [(cx, cy + 2.2), (px, py - 1.6)], P.tint(P.COORD, 0.35), 0.4, 2)
        P.circle(cv, px, py, 1.6, fill="white", edge=P.DRONE, lw=0.5)
    P.agent(cv, cx, cy, 4.0, edge=P.COORD, accent=P.COORD, z=6)
    P.text(cv, x0 + w / 2, y0 + 24.0, "State coordinator: one model reads every\ncounty's reports and gives every order", size=NOTE,
           color=P.COORD, ha="center", ls=1.15)
    # NatureSwarm: counties pass records to commuting partners; the evidence itself commits the alert
    yb = y0 + 40.0
    pts = [(x0 + 5 + k * (w - 10) / 4, yb + (2.4 if k % 2 else -2.0)) for k in range(5)]
    for a, b in zip(pts[:-1], pts[1:]):
        P.arrow(cv, [a, b], color=P.MOSAIC, lw=0.6, head=2.2, both=True, z=2)
    for k, (px, py) in enumerate(pts):
        P.circle(cv, px, py, 1.6, fill=P.tint(P.MOSAIC, 0.8) if k == 2 else "white", edge=P.MOSAIC, lw=0.6, z=3)
    P.circle(cv, pts[2][0], pts[2][1], 2.5, fill="none", edge=ALERT, lw=0.9, z=4)
    P.text(cv, x0 + w / 2, yb + 10.6, "NatureSwarm: a county with a finding calls its\ncommuting partners; the pooled evidence raises\nthe alert, and each county's model places its teams",
           size=NOTE, color=P.MOSAIC_TXT, ha="center", ls=1.15)
    P.text(cv, x0 + w / 2, yb + 22.5, "Score: the variant's infections averted\nat a fixed budget of alert-days", size=NOTE,
           color=P.MUTED, ha="center", ls=1.15)


def results(fig, L, x, y, w, h):
    """the registered confirmation (P5: Dallas, seeds 300 to 302), means over seeds, read from its summary file"""
    J = json.loads((ROOT / "experiments/pandemic/p5_summary_variant.json").read_text())
    R = J["rows"]

    def series(label):
        return [float(np.mean(R[label][str(n)])) for n in SIZES]
    ax = L.ax(x, y, w, h)
    X = np.arange(len(SIZES))
    rows = [("oracle", "#9A9A9A", (0, (3, 2)), "o", "sees true infections"),
            ("swarm2 (gemini-3.1-flash-lite)", P.MOSAIC, "-", "D", "NatureSwarm, Gemini 3.1 FL"),
            ("detection program", GREEN, "-", "s", "detection program, no model"),
            ("swarm2 (gemini-2.5-flash-lite)", P.MOSAIC, (0, (4, 2)), "D", "NatureSwarm, Gemini 2.5 FL"),
            ("Eva-style allocator", "#8A6D3B", (0, (1, 1.5)), "v", "published allocator, no model"),
            ("coordinator (gemini-2.5-flash-lite)", P.COORD, (0, (4, 2)), "o", "coordinator, Gemini 2.5 FL"),
            ("coordinator (gemini-3.1-flash-lite)", P.COORD, "-", "o", "coordinator, Gemini 3.1 FL")]
    ends = []
    for label, col, ls, mk, lab in rows:
        v = series(label)
        ax.plot(X, v, color=col, lw=1.1, ls=ls, marker=mk, ms=2.8, mfc=col, mec="white", mew=0.4, zorder=4)
        ends.append((v[-1], lab, col))
    ax.axhline(0, color=ns.AXIS, lw=0.5, zorder=1)
    ax.set_xticks(X)
    ax.set_xticklabels(["16", "32", "64", "256", "1,024"])
    ax.set_xlim(-0.25, len(SIZES) - 0.75)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Counties", fontsize=BODY, labelpad=1.5)
    ax.set_ylabel("Variant infections averted (%)", fontsize=BODY, labelpad=1.5)
    ends.sort(key=lambda e: -e[0])
    ys = [e[0] for e in ends]
    for k in range(1, len(ys)):
        ys[k] = min(ys[k], ys[k - 1] - 9.5)
    for (v, lab, col), yy in zip(ends, ys):
        ax.annotate(f"{lab}  {v:.0f}%", xy=(X[-1], v), xytext=(X[-1] + 0.55, yy), fontsize=NOTE, color=col, va="center",
                    ha="left", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.35, shrinkA=0, shrinkB=1.5))
    return {lab: round(v, 1) for v, lab, _ in ends}, J["tests"]


def main():
    ns.apply()
    plt.rcParams.update({"xtick.labelsize": BODY, "ytick.labelsize": BODY})
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))
    L = P.Layout(fig, W, H)
    fig.canvas.draw()
    cv = L.canvas(0.0, 0.0, W, H)
    P.text(cv, 1.0, 2.6, "a", size=8, bold=True)
    P.text(cv, 5.0, 2.6, "One day in PandemicEnv: 256 counties around Dallas", size=TITLE)
    P.box(cv, 1.0, 6.0, 66.0, 76.0, fill="#F7F8FA", r=1.4)
    info = map_panel(cv, 2.0, 7.0, 64.0, 74.0)
    P.circle(cv, 4.0, 86.0, 1.3, fill=RED(0.8), edge="#8E8E88", lw=0.25)
    P.text(cv, 6.2, 86.0, "county; darker: more infections with the variant", size=NOTE, color=P.MUTED)
    P.circle(cv, 4.0, 89.6, 1.5, fill="none", edge=ALERT, lw=0.9)
    P.text(cv, 6.2, 89.6, "local alert", size=NOTE, color=P.MUTED)
    P.rect(cv, 20.2, 89.05, 1.1, 1.1, fill=TEAMC)
    P.text(cv, 22.4, 89.6, "testing team", size=NOTE, color=P.MUTED)
    P.line(cv, [(38.0, 89.6), (42.0, 89.6)], "#C9CED6", 0.5, 2)
    P.text(cv, 43.2, 89.6, "strongest commuting link", size=NOTE, color=P.MUTED)
    P.text(cv, 70.0, 2.6, "b", size=8, bold=True)
    P.text(cv, 74.0, 2.6, "Who decides", size=TITLE)
    who_panel(cv, 70.0, 8.0, 40.0)
    P.text(cv, 114.0, 2.6, "c", size=8, bold=True)
    P.text(cv, 118.0, 2.6, "NatureSwarm led its coordinators at every size", size=TITLE)
    ends, tests = results(fig, L, 124.0, 9.0, 22.0, 68.0)
    ns.polish(fig)
    outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else fig_out()
    out = outdir / "nat_v50_sfig_pandemic.png"
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    print("wrote", out, info, ends, {k: round(v["mean"], 1) for k, v in tests.items()})


if __name__ == "__main__":
    main()
