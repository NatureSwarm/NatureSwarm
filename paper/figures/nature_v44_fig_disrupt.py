"""v44 disruption figure (round 8, unit F-2, accepted by the author on 20 November 2026): the v49 Fig. 3 with a storyboard.

Panel a is now a row of five cards, one per disruption: a small drawing of what goes wrong, its name, a line that says
it in words, the gain of NatureSwarm (whole-network relay) over the coordinator, and the 12 model-by-seed values with
the 95% interval on a shared scale. The values are those of the former bar panel (tables, hub_cells of
scripts/nature_v49_fig3.py). The other panels are drawn by that script's functions at their former sizes, so no plotted
value changes; they are re-lettered in reading order:

  a  storyboard of the five disruptions            (was a, bars)
  b  score change under each disruption            (was c)
  c  waiting cost the coordinators                 (was d)
  d  real time                                     (was e)
  e  a silent base stalled the coordinator         (was b)
  the former panel f (the switch when contact was lost) is panel e of scripts/nature_v44_fig_natureswarm.py

  NATURE_FIG_STYLE=nmi python3 scripts/nature_v44_fig_disrupt.py [--outdir dir]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("NATURE_FIG_STYLE", "nmi")
import nature_style as ns  # noqa: E402
import nature_picto as P  # noqa: E402
import nature_v49_fig3 as F3  # noqa: E402
F3.KEY_IN_LEGEND = True      # v81 (round 37): the table's key is in the legend
ROOT_DIR = paper_root()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

W, H = 180.0, 189.0
BODY, TITLE, NOTE, LAB = F3.BODY, F3.TITLE, 5.2, 5.0
# v58 (author, 21 November 2026): the greedy planner is a control without a language model and stays in the text only as
# such (Fig. 4c); its row leaves the table of b
F3.ROWS = [r for r in F3.ROWS if r[0] != "Greedy planner (no model)"]
# round 35 (v79 mock review: the table still showed response-threshold drones as first built): the row shows the corrected
# design (threshold2-v2, Methods M2) in the three RescueEnv disruptions, run by Gemini 2.5 Flash-Lite on seeds 600 to 605,
# read from the table of Supplementary Note 30 (paper_nmi/notes/round28/note30.py); the coordinator's rank row is unchanged
CORR_LABEL = "Response-threshold (corrected)"
F3.ROWS = [((CORR_LABEL,) + r[1:]) if r[0] == "Response-threshold (original)" else r for r in F3.ROWS]
F3.NOT_APPLICABLE = {((CORR_LABEL if a == "Response-threshold (original)" else a), b) for a, b in F3.NOT_APPLICABLE}


def corrected_threshold():
    line = next(ln for ln in (ROOT_DIR / "paper_nmi/sections/supp_note30_review_r28.tex").read_text().splitlines()
                if ln.startswith("Gemini 2.5 Flash-Lite & Response-threshold drones (corrected)"))
    cells = [c.strip().rstrip("\\").strip() for c in line.split("&")[2:5]]
    vals = [float(c.replace("$-$", "-")) for c in cells]
    return dict(zip(("rescue-basefail", "rescue-blackout", "rescue-misinfo"), vals))


_FM = F3.fragility_matrix


def _fragility_matrix(S, B):
    M, decoy = _FM(S, B)
    i = [r[0] for r in F3.ROWS].index(CORR_LABEL)
    cols = [c for c, _ in F3.COLS]
    M[i, :] = np.nan
    for col, v in corrected_threshold().items():
        M[i, cols.index(col)] = v
    return M, decoy


F3.fragility_matrix = _fragility_matrix
CARDS = [("H7", "Radio loss", "radios reach a quarter\nof their usual range", "rescue"),
         ("H3", "Lying scouts", "two scouts praise the\npoorest cavity every round", "bees"),
         ("H4", "Trail blocked early", "the shortest trail closes\nsoon after the start", "ants"),
         ("H5", "Base silent", "the base stops answering\nin mid-mission", "rescue"),
         ("H6", "False reports", "faulty drones report victims\nthat do not exist", "rescue")]
GOLD, ANT = "#C98A00", "#8C3B2A"


def bee(cv, x, y, s=1.6, ang=0.0, z=6):
    for dx, col in ((-0.35, P.INK), (0.0, P.BEE), (0.35, P.INK)):
        cv.add_patch(Ellipse((x + dx * s * np.cos(ang), y + dx * s * np.sin(ang)), 0.5 * s, 0.62 * s, angle=np.degrees(ang),
                             fc=col, ec="none", zorder=z))
    for side in (-1, 1):
        cv.add_patch(Ellipse((x - 0.1 * s, y + side * 0.42 * s), 0.7 * s, 0.34 * s, angle=side * 25, fc="white",
                             ec=P.MUTED, lw=0.3, alpha=0.9, zorder=z - 0.1))


def ant(cv, x, y, s=1.0, z=6):
    for dx, r in ((-0.55, 0.3), (0.0, 0.24), (0.5, 0.34)):
        P.circle(cv, x + dx * s, y, r * s, fill=ANT, z=z)


def draw_radio_loss(cv, x, y, w, h):
    P.base_station(cv, x + 0.2 * w, y + 0.82 * h, 0.5 * h, arcs=1)
    for dx, dy in ((0.42, 0.55), (0.58, 0.3), (0.82, 0.6), (0.7, 0.85)):
        cx, cy = x + dx * w, y + dy * h
        P.circle(cv, cx, cy, 0.16 * h, fill="none", edge=P.RADIO, lw=0.5, ls=(0, (1.5, 1.5)))
        P.circle(cv, cx, cy, 0.5 * h, fill="none", edge=P.tint(P.RADIO, 0.7), lw=0.35, ls=(0, (1, 2)), z=1)
        P.drone(cv, cx, cy, 0.2 * h)
    P.text(cv, x + 0.06 * w, y + 0.1 * h, "old range", size=LAB, color=P.tint(P.RADIO, 0.25), ha="left")


def draw_lying(cv, x, y, w, h):
    for fx, fy, r, col in ((0.2, 0.3, 0.2, "#7FB58A"), (0.5, 0.2, 0.26, "#3C8D5A"), (0.83, 0.34, 0.12, "#C9C9C4")):
        P.hexagon(cv, x + fx * w, y + fy * h, r * h, fill=P.tint(col, 0.35), edge=col, lw=0.6)
    P.text(cv, x + 0.5 * w, y + 0.2 * h, "best", size=LAB, color="#2E6E46", ha="center")
    P.text(cv, x + 0.83 * w, y + 0.06 * h, "poorest", size=LAB, color=P.MUTED, ha="center")
    for k, (fx, fy) in enumerate(((0.6, 0.9), (0.9, 0.86))):
        bx, by = x + fx * w, y + fy * h
        bee(cv, bx, by, 0.17 * h)
        P.arrow(cv, [(bx, by - 0.14 * h), (x + 0.83 * w + (-0.03 if k == 0 else 0.03) * w, y + 0.5 * h)], color=P.VICTIM,
                lw=0.6, head=2.4)
    P.speech(cv, x + 0.44 * w, y + 0.5 * h, 0.27 * w, 0.24 * h, edge=P.VICTIM, lines=0, tail="br")
    P.text(cv, x + 0.575 * w, y + 0.62 * h, "best!", size=LAB, color=P.VICTIM, ha="center", bold=True, z=9)
    bee(cv, x + 0.14 * w, y + 0.84 * h, 0.17 * h)
    bee(cv, x + 0.32 * w, y + 0.9 * h, 0.17 * h)


def draw_trail(cv, x, y, w, h):
    nx, ny, fx, fy = x + 0.12 * w, y + 0.62 * h, x + 0.88 * w, y + 0.62 * h
    P.circle(cv, nx, ny, 0.13 * h, fill=P.tint(ANT, 0.7), edge=ANT, lw=0.5)
    P.text(cv, nx, ny + 0.3 * h, "nest", size=LAB, color=P.MUTED, ha="center")
    P.circle(cv, fx, fy, 0.13 * h, fill=P.tint(GOLD, 0.6), edge=GOLD, lw=0.5)
    P.text(cv, fx, fy + 0.3 * h, "food", size=LAB, color=P.MUTED, ha="center")
    P.line(cv, [(nx + 0.1 * h, ny), (fx - 0.1 * h, fy)], P.FAINT, 0.9, 2, ls=(0, (2, 1.5)))
    cx, cy = (nx + fx) / 2, ny
    P.cross(cv, cx, cy, r=0.11 * h, color=P.VICTIM, lw=1.1)
    P.text(cv, cx, cy + 0.3 * h, "blocked", size=LAB, color=P.VICTIM, ha="center")
    arc = P.bezier((nx, ny - 0.1 * h), (cx, y - 0.3 * h), (fx, fy - 0.1 * h), n=40)
    P.line(cv, arc, P.tint(ANT, 0.3), 0.9, 2)
    for k in (6, 13, 20, 27, 34):
        ant(cv, arc[k][0], arc[k][1], 0.085 * h)


def draw_silent(cv, x, y, w, h):
    bx, by = x + 0.5 * w, y + 0.9 * h
    P.base_station(cv, bx, by, 0.62 * h, arcs=2)
    P.cross(cv, bx, by - 0.62 * h, r=0.16 * h, color=P.VICTIM, lw=1.2)
    for dx, dy in ((0.14, 0.3), (0.86, 0.34), (0.2, 0.8), (0.82, 0.82)):
        cx, cy = x + dx * w, y + dy * h
        P.drone(cv, cx, cy, 0.2 * h)
        P.text(cv, cx + 0.075 * w, cy - 0.17 * h, "?", size=5.6, color=P.MUTED, bold=True, ha="center")


def draw_false(cv, x, y, w, h):
    P.drone(cv, x + 0.2 * w, y + 0.66 * h, 0.22 * h, color=P.VICTIM)
    P.speech(cv, x + 0.26 * w, y + 0.12 * h, 0.3 * w, 0.36 * h, edge=P.VICTIM, lines=0, tail="bl")
    P.person(cv, x + 0.41 * w, y + 0.32 * h, 0.2 * h, z=9)
    sx, sy = x + 0.8 * w, y + 0.5 * h
    P.circle(cv, sx, sy, 0.17 * h, fill="none", edge=P.VICTIM, lw=0.6, ls=(0, (1.5, 1.2)))
    P.text(cv, sx, sy + 0.34 * h, "no one there", size=LAB, color=P.MUTED, ha="center")
    P.drone(cv, x + 0.5 * w, y + 0.86 * h, 0.2 * h)
    P.arrow(cv, [(x + 0.55 * w, y + 0.8 * h), (sx - 0.14 * h, sy + 0.1 * h)], color=P.MUTED, lw=0.5, head=2.2,
            ls=(0, (2, 1.4)))


def keep_key_side(ax, side, split=120.0):
    """the key row of scripts/nature_v49_fig3.py holds two keys; keep the one left or right of x = split (mm)"""
    for art in list(ax.texts) + list(ax.patches) + list(ax.lines):
        if hasattr(art, "get_position"):
            x = art.get_position()[0]
        elif hasattr(art, "get_xdata"):
            x = float(np.min(art.get_xdata()))
        else:
            x = art.get_x()
        if (x >= split) == (side == "left"):
            art.remove()


def retext(fig, pairs):
    """panel references inside reused panels follow the new figure and panel numbers"""
    import matplotlib.text as mtext
    done = set()
    for t in fig.findobj(mtext.Text):
        for old, new in pairs:
            if old in t.get_text():
                t.set_text(t.get_text().replace(old, new))
                done.add(old)
    assert done == {o for o, _ in pairs}, (done, pairs)


DRAW = {"H7": draw_radio_loss, "H3": draw_lying, "H4": draw_trail, "H5": draw_silent, "H6": draw_false}


def storyboard(L, Hh, cells, y0, h):
    """panel a: five cards on a canvas 180 mm wide, top at y0 mm"""
    cv = L.canvas(0.0, y0, W, h)
    gap, x0 = 2.0, 1.5
    cw = (W - 2 * x0 - 4 * gap) / 5
    # round 12: one scale and the same labelled ticks on the five strips; the limits hold every circle of every card
    # (the values run from -36.5 to +70.3), so that none is drawn outside its card
    lo_ax, hi_ax = -40.0, 76.0
    ticks = (-20, 0, 20, 40, 60)
    rng = np.random.default_rng(7)
    out = {}
    for i, (k, name, desc, bed) in enumerate(CARDS):
        x = x0 + i * (cw + gap)
        P.box(cv, x, 0.0, cw, h, fill=P.BG_C if bed == "rescue" else P.BG_B, r=1.4)
        P.text(cv, x + cw - 1.4, 2.2, "RescueEnv" if bed == "rescue" else "NatureEnv", size=LAB, color=P.MUTED, ha="right")
        DRAW[k](cv, x + 2.4, 4.0, cw - 4.8, 13.0)
        P.text(cv, x + 2.0, 21.0, name, size=TITLE, bold=True)
        P.text(cv, x + 2.0, 25.6, desc, size=NOTE, color=P.MUTED, ls=1.15)
        m, lo, hi = Hh[k]["y"]
        v = np.array([c[2] for c in cells[k]])
        assert len(v) == 12 and abs(v.mean() - m) < 0.06, (k, v.mean(), m)
        t = P.text(cv, x + 2.0, 31.6, F3.sgn(m), size=7.0, bold=True, color=P.MOSAIC_TXT)
        bb = t.get_window_extent(cv.figure.canvas.get_renderer()).transformed(cv.transData.inverted())
        P.text(cv, bb.x1 + 1.0, 31.8, "points", size=NOTE, color=P.MOSAIC_TXT)
        ax0, ax1, yy = x + 2.0, x + cw - 2.0, 35.8
        sx = lambda val: ax0 + (ax1 - ax0) * (val - lo_ax) / (hi_ax - lo_ax)  # noqa: E731
        assert ax0 + 0.42 < sx(v.min()) and sx(v.max()) < ax1 - 0.42, (k, v.min(), v.max())
        P.line(cv, [(ax0, yy), (ax1, yy)], P.RULE, 0.5, 2)
        P.line(cv, [(sx(0), yy - 1.5), (sx(0), yy + 1.5)], P.MUTED, 0.5, 2)
        for val in v:
            P.circle(cv, sx(val), yy + rng.uniform(-0.85, 0.85), 0.42, fill="white", edge=P.MUTED, lw=0.35, z=4)
        P.line(cv, [(sx(lo), yy), (sx(hi), yy)], P.MOSAIC, 1.2, 5, cap="butt")
        P.circle(cv, sx(m), yy, 0.72, fill=P.MOSAIC, edge="white", lw=0.4, z=6)
        for tv in ticks:
            if tv:
                P.line(cv, [(sx(tv), yy + 0.95), (sx(tv), yy + 1.5)], P.MUTED, 0.4, 2, cap="butt")
            P.text(cv, sx(tv), yy + 2.9, F3.sgn(tv, 0) if tv else "0", size=LAB, color=P.MUTED, ha="center")
        out[k] = [round(float(z), 1) for z in (m, lo, hi)]
        if k in DEFAULT:                 # round 34: NatureSwarm's default setting on new seeds (registered E1, Part A)
            dm, dl, dh = DEFAULT[k]
            yd = yy - 2.3
            P.line(cv, [(sx(dl), yd), (sx(dh), yd)], P.MOSAIC, 0.6, 5, cap="butt")
            cv.plot([sx(dm)], [yd], marker="D", ms=3.0, mfc="white", mec=P.MOSAIC, mew=0.8, lw=0, zorder=7)
            out[k + "_default"] = [dm, dl, dh]
    return out


def default_cells():
    """round 34: the default setting of NatureSwarm (neighbour sharing, reports fade after 10 time steps) minus the
    coordinator in the three RescueEnv disruptions, Gemini 2.5 Flash-Lite and Gemini 3.1 Flash-Lite on eight new seeds
    (registered E1, Part A; experiments/nc/e1_onehop/summary.json)"""
    import json
    s = json.loads((ns.ROOT / "experiments/nc/e1_onehop/summary.json").read_text())["secondary"]
    return {k: tuple(round(100 * s[f"A|{m}|con-f10"][q], 1) for q in ("mean", "lo", "hi"))
            for k, m in (("H7", "rescue-blackout"), ("H5", "rescue-basefail"), ("H6", "rescue-misinfo"))}


DEFAULT = {}


def waiting_labels(ax, local, cent, hi2):
    """round 12: the labels of panel c. The seven decentralized designs lie within about one per cent of time steps and
    a few points of zero, where seven leaders could not be told apart: one bracket and one label for the group, and a
    label for NatureSwarm's diamond. The coordinators' labels are those of F3.waiting_v14."""
    INK, INK2, INK3, BODY = F3.INK, F3.INK2, F3.INK3, F3.BODY
    assert len(local) == 7, len(local)
    ws, ms = [r[0] for r in local], [r[1] for r in local]
    assert 0.9 < min(ws) and max(ws) < 2.1, (min(ws), max(ws))          # "1 to 2%" below
    xb = max(ws) * 1.42
    ax.plot([xb / 1.07, xb, xb, xb / 1.07], [min(ms) - 0.6, min(ms) - 0.6, max(ms) + 0.6, max(ms) + 0.6], color=INK3,
            lw=0.45, zorder=2, solid_capstyle="butt")
    ax.text(xb * 1.12, (min(ms) + max(ms)) / 2, "Decentralized designs (7):\n1 to 2% of time steps waiting,\n"
            + F3.sgn(min(ms), 0) + " to " + F3.sgn(max(ms), 0) + " points", fontsize=BODY, color=INK, ha="left",
            va="center", linespacing=1.05)
    (wn, mn), = [(r[0], r[1]) for r in local if r[3] == "roost"]
    ax.annotate("NatureSwarm,\nwhole-network relay", (wn * 1.25, mn - 10.6), fontsize=BODY, ha="left", va="center",
                color=INK, linespacing=1.05, annotation_clip=False)
    ax.plot([wn * 1.02, wn * 1.2], [mn - 0.9, mn - 8.4], color=INK3, lw=0.35, zorder=2)
    xr = 29.0
    cent.sort(key=lambda r: -r[1])
    for (w_, m_, lab), yl in zip(cent, (-9.5, None, -24.0, -31.0)):
        if yl is None:      # the open circle: its label above, so that no leader crosses another interval
            ax.annotate(lab, (100, 3.6), fontsize=BODY, ha="right", va="center", color=INK, linespacing=1.05)
            ax.plot([w_ * 1.02, 60.0], [hi2 + 0.8, 1.0], color=INK3, lw=0.35, zorder=1)
            continue
        ax.annotate(lab, (xr, yl), fontsize=BODY, ha="right", va="center", color=INK, linespacing=1.05)
        ax.plot([xr * 1.04, xr * 1.14, w_ / 1.07], [yl, yl, m_], color=INK3, lw=0.35, zorder=1)


def capped_pairs(ax):
    """round 34: Argon's NatureSwarm and Argon's coordinator with at most four model calls in flight per team (registered
    v45 S1, experiments/nc/v45/concurrency-argon-mosaic/results.json: 32 and 64 drones, rt-clustered and rt-wildfire,
    seeds 4500 to 4503), drawn just left of each size as open markers with their 95% intervals"""
    import json
    r = json.loads((ns.ROOT / "experiments/nc/v45/concurrency-argon-mosaic/results.json").read_text())
    sc = {row["label"]: row["by"] for row in r["score"]}
    out = {}
    for lab, mk, ms in (("AM_q4", "D", 3.2), ("A_q4", "*", 4.4)):
        for n in (32, 64):
            v = sc[lab][str(n)]
            xo = n * 2 ** -0.17
            ax.plot([xo, xo], [100 * v["lo"], 100 * v["hi"]], color=F3.ARGON, lw=0.5, zorder=6)
            ax.plot([xo], [100 * v["mean"]], marker=mk, ms=ms, mfc="white", mec=F3.ARGON, mew=0.8, lw=0, zorder=7)
            out[(lab, n)] = round(100 * v["mean"], 1)
    # round 36: what the open markers are is said in the legend (no note in the panel)
    return out


def build(outdir=None):
    ns.apply()
    plt.rcParams.update({"xtick.labelsize": BODY, "ytick.labelsize": BODY, "legend.fontsize": BODY,
                         "axes.labelsize": BODY})
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))
    L = P.Layout(fig, W, H)
    fig.canvas.draw()
    S, E, B, Hh, Cc = F3.tables()
    cells = F3.hub_cells()
    C = F3.basefail_curves()

    # ---- row 1: a, the storyboard
    F3.letter(L, 1, 1, "a")
    F3.title(L, 5, 1.2, "Under each disruption, Mosaic led")
    L.text(72.0, 0.2, "NatureSwarm (whole-network relay) minus the coordinator; circles: 12 model-by-seed values, line: 95% interval",
           size=NOTE, color=F3.INK2)
    L.text(72.0, 2.9, "Open diamonds: the default setting (neighbour sharing, fading), two Gemini models on new seeds",
           size=NOTE, color=F3.INK2)
    DEFAULT.update(default_cells())
    vals = storyboard(L, Hh, cells, 5.6, 40.6)

    # ---- row 2: b score change under each disruption, c waiting (the former c and d, at their former sizes)
    Y2 = 49.5
    F3.letter(L, 1, Y2, "b")
    F3.title(L, 5, Y2 + 0.2, "Score change under each disruption")
    tot, bot = F3.fragility(fig, L, S, B, 1.0, Y2 + 5.0)
    X2 = 118.0
    F3.letter(L, X2 - 6, Y2, "c")
    F3.title(L, X2 - 2, Y2 + 0.2, "Waiting cost the coordinators")
    axc = L.ax(X2 + 6.0, Y2 + 9.0, 54.0, 57.0)
    waiting_labels(axc, *F3.waiting_v14(axc, S, E, labels=False), S["E"]["E3"]["cheap"][2])

    # ---- row 3: d real time, e a silent base (the former e and b)
    Y3 = Y2 + 5.0 + bot + 1.5
    F3.letter(L, 1, Y3, "d")
    F3.title(L, 5, Y3 + 0.2, "Real time: Argon's coordinator trailed decentralized designs")
    ey = Y3 + 9.0
    # round 12: Argon's NatureSwarm in Argon's dark blue (it was the dark red of the smaller model's NatureSwarm, and
    # both lie at the top of the axis), in the panels and in the key; the y axis runs to 105 so that they clear it
    axd = [L.ax(x0, ey + 1.0, 36.0, 27.0) for x0 in (15.0, 70.5)]
    F3.realtime_v14(axd, Cc, argon_ns=F3.ARGON, ymax=105.0)
    capped = capped_pairs(axd[0])
    F3.key_row_v14(L, ey + 1.0 + 27.0 + 9.8)
    recol = [ln for ln in fig.axes[-1].lines if ln.get_marker() == "D" and abs(ln.get_markersize() - 3.7) < 0.01]
    assert len(recol) == 1, len(recol)
    recol[0].set_markerfacecolor(F3.ARGON)
    keep_key_side(fig.axes[-1], "left")             # the right-hand key belonged to the former panel f
    # v66 (author, 22 November 2026: "this purple line is not explained"): the Argon designs under test and the law's
    # prediction get their own entries on the "Argon's:" row of the key
    kx = fig.axes[-1]
    r2 = 4.6
    # v82 (round 39, a colleague: the key under d and e belongs to d alone): its entries stay under d, in three rows
    r3 = 7.8
    for x0, yy, mk, ms, lab, ls in ((84.0, r2, "*", 4.2, "coordinator (left)", "-"),
                                    (39.0, r3, "s", 2.8, "two-level coordinator (right)", "-"),
                                    (77.0, r3, None, 0, "the law's prediction", (0, (1.2, 1.3)))):
        kx.plot([x0, x0 + 5.0], [yy, yy], color=F3.ARGON, lw=1.0 if ls == "-" else 0.8, ls=ls)
        if mk:
            kx.plot([x0 + 2.5], [yy], marker=mk, ms=ms, color=F3.ARGON, mec="white", mew=0.35, lw=0)
        kx.text(x0 + 6.2, yy, lab, fontsize=F3.BODY, ha="left", va="center", color=F3.INK)
    pos = kx.get_position()
    kx.set_position([pos.x0, pos.y0 - pos.height * 0.5, pos.width, pos.height * 1.5])
    kx.set_ylim(9.6, 0)
    F3.letter(L, 112, Y3, "e")
    F3.title(L, 116, Y3 + 0.2, "A silent base stalled the coordinator")
    d = F3.basefail(L.ax(124.0, Y3 + 8.0, 30.5, 29.0), C, v51=True)
    retext(fig, [("Change under the disruption (points)", "Change from the same design without the disruption (points)")])
    ns.polish(fig)
    probs = ns.lint(fig, max_h=190 * ns.MM, max_w=180.5 * ns.MM)
    assert not probs or os.environ.get("FIG_DRAFT"), probs
    ns.save(fig, "nat_v44_fig_disrupt", outdir=outdir, tight=False)
    print("a:", vals, "e: signed number", d, "d, capped:", capped)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    build(a.outdir)
