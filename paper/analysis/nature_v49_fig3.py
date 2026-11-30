"""v49 Fig. 3 of the Nature draft: Mosaic kept working where a hub failed or calls took time.

Six panels, 180 x 190 mm (plan: paper_nature/notes/figure_plan_v49.md, FINAL PANEL SET, Fig. 3). Every plotted value is
a stored value; no value of an existing panel changed.

  a  hand-made Mosaic minus the coordinator in five missions where a hub can fail: bars and intervals are the v38
     values (RESULTS_NC.md "Pre-registered primary outcomes", H3-H7, scripts/nature_fig_fragile.parse_H); NEW dots: the
     12 model-by-seed cells behind each bar, paired differences recomputed with scripts/nc_design_confirm.py (paired()
     on nature_confirm() and load_rescue()); the script stops if a cell mean differs from the printed bar by more
     than 0.06 points.  Cells cached in experiments/nc/design_confirm/v49_fig3_hub_cells.json.
  b  NEW (promoted from Supplementary Fig. 5, supp_vis_basefail): fraction of victims rescued over time steps when the
     base station is silent (time steps 15-44) for the coordinator, hand-made Mosaic, response-threshold and bee drones;
     held-out episodes of the evolution study (experiments/nc/evo_regimes/episodes, Gemini 2.5 Flash-Lite and Gemini 3.1
     Flash-Lite, seeds 200-209 each, 20 episodes per design), R2 against R0 (the same worlds without the failure).
  c  fragility table-plot (v38 Fig. 3b data: RESULTS_NC.md through scripts/nature_figs_centre_mosaic.summaries(),
     nature_fig_fragile.parse_E / parse_more); the decoy-choice share is now a separate bar strip.
  d  waiting against the share of time steps spent waiting (v38 Fig. 3c data, same tables), with a zoom on the
     decentralized cluster (same points).
  e  victims rescued in simulated real time (v38 Fig. 3d data: scripts/nature_fig8_laws.parse, the law's
     registered predictions, the four-call reruns); the reference designs get their own strip.
  f  NEW: adaptive Mosaic (Gemini 2.5 Flash-Lite, new seeds 600-605; experiments/nc/v41/adaptive_mosaic/episodes through
     scripts/nc_v41_adaptive.py load(); RESULTS_NC.md "## P-adaptive-mosaic"): share of drones that switched to Mosaic
     and the first time step of a switch in the four 8-drone drone-rescue missions, and the ten world-by-size tiles
     (adaptive minus the better of the coordinator and neighbour-only Mosaic, mean of 6 episodes per tile).

  python3 scripts/nature_v49_fig3.py [--outdir dir]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import os
import json
import sys
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
sys.path.insert(0, str(package_root()))
import nature_style as ns  # noqa: E402
from nsw_display import disp  # noqa: E402
import nature_picto as P  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

W, H = 180.0, (183.5 if ns.NMI else 190.0)
BODY, TITLE = 5.8, 6.5
EMPH = "normal" if ns.NMI else "bold"      # in-panel emphasis: none in the Nature Machine Intelligence variant
RES = ROOT / "experiments/RESULTS_NC.md"
CACHE = ROOT / "experiments/nc/design_confirm/v49_fig3_hub_cells.json"
VIOLET, TEAL, MAG, DARK, GOLD = (ns.COL["coordinator"], ns.COL["threshold"], ns.COL["Mosaic"],
                                 ns.COL["Mosaic, neighbour-only"], ns.COL["bee"])
LIGHTV = ns.COL["two-level coordinator"]
ARGON = ns.MODEL_RAMP["Gemini 4 Argon"]
INK, INK2, INK3 = ns.INK, ns.INK2, ns.INK3
GREY = "#8f8f8f"
MINUS = "−"
V14 = ns.NMI      # second design round of the Nature Machine Intelligence variant (paper_nmi/notes/figure_design_v14.md)
GAIN2_COL = None  # v52: scripts/nature_v44_fig_natureswarm.py sets the colour of the second model's mean in its panel e


ONEWAY = os.environ.get("NSW_SWITCH", "oneway") == "oneway"   # v40 (round 7, option A, accepted): the switch study in f


KEY_IN_LEGEND = False      # v81 (round 37): set by nature_v44_fig_disrupt.py for the NMI Fig. 6

def sgn(v, d=1):
    return f"{v:+.{d}f}".replace("-", MINUS)


def title(L, x, y, s):
    L.text(x, y, s, size=TITLE, fontweight=ns.TITLE_WEIGHT)


def letter(L, x, y, s):
    L.fig.text(x / L.W, 1 - y / L.H, s, fontsize=8, fontweight="bold", va="top", ha="left", color=INK)


# ============================================================================= stored data
def hub_cells():
    """{H3..H7: [[model, seed, difference in points], ...]}: Mosaic minus coordinator in each cell"""
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    import nc_design_confirm as DC
    from nc_design_run import NATURE_FRAGILE, NATURE_STD, RESCUE_CONFIRM   # noqa: F401
    D, R = DC.FROZEN["nature"], DC.FROZEN["rescue"]
    ne = DC.nature_confirm(D)
    re_ = DC.load_rescue(DC.RE_MODELS, DC.RE_SEEDS, DC.RE_REF + [R], RESCUE_CONFIRM)
    sel = [("H3", DC.paired(ne[ne.mission == "nest-k7-liars"], D, "hierarchy")),
           ("H4", DC.paired(ne[ne.mission == "trail-block-early"], D, "hierarchy")),
           ("H5", DC.paired(re_[re_.mission == "rescue-basefail"], R, "hierarchy", "score")),
           ("H6", DC.paired(re_[re_.mission == "rescue-misinfo"], R, "hierarchy", "score")),
           ("H7", DC.paired(re_[re_.mission == "rescue-blackout"], R, "hierarchy", "score"))]
    out = {k: [[str(r.model), int(r.seed), round(100 * float(r["diff"]), 3)] for _, r in d.iterrows()] for k, d in sel}
    CACHE.write_text(json.dumps(out, indent=0))
    return out


def basefail_curves():
    """{(design, R): array (episodes, 60)} fraction of victims rescued by each time step, both Flash-Lite models"""
    from natureswarm.rescueenv import evo_regimes as E
    evo = ROOT / "experiments/nc/evo_regimes"
    out = {}
    models = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
    seeds = E.HELDOUT_SEEDS["R2"]
    assert seeds == E.HELDOUT_SEEDS["R0"]
    for des in ("coordinator", "mosaic", "threshold2", "bee"):
        for R in ("R0", "R2"):
            cur = []
            for m in models:
                for s in seeds:
                    p = evo / "episodes" / m / R / E.NAMED_KEY[des] / f"s{s}.json"
                    cur.append(json.loads(p.read_text())["result"]["curve"])
            out[(des, R)] = 100 * np.array(cur, float)
    return out


def boot_band(X, B=1500, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, X.shape[0], (B, X.shape[0]))
    m = X[idx].mean(axis=1)
    return np.percentile(m, 2.5, axis=0), np.percentile(m, 97.5, axis=0)


def tables():
    import nature_figs_centre_mosaic as M
    import nature_fig_fragile as FR
    import nature_fig8_laws as LW
    S = M.summaries()
    E = FR.parse_E()
    S["E"]["E1"]["argon_decoy"] = E["argon decoy"]
    E3, B = FR.parse_more()
    Hh = FR.parse_H()
    DL = LW.parse(RES.read_text())
    Cc = DL["c"]
    assert Cc["outside"] == [("flat", 256)], Cc["outside"]
    import re
    sec = RES.read_text().split("## v45 S1:", 1)[1].split("\n## ", 1)[0]
    row_ = re.search(r"\| Argon Mosaic, K = 4 \| ([\d.]+) \[([\d.]+), ([\d.]+)\] \(n=8\) \| ([\d.]+) \[([\d.]+), "
                     r"([\d.]+)\]", sec)
    v = [float(x) for x in row_.groups()]
    Cc["argon_k4"] = {32: tuple(v[:3]), 64: tuple(v[3:])}
    assert Cc["argon_k4"] == {32: (0.979, 0.958, 1.0), 64: (0.931, 0.889, 0.972)}, Cc["argon_k4"]
    return S, E, B, Hh, Cc


def adaptive_data():
    import nc_v41_adaptive as A
    df = A.load()
    # tiles: span worlds, Gemini 2.5 Flash-Lite
    D = df[(df.kind == "span") & (df.model == A.G25)]
    m = 100 * D.groupby(["world", "n", "design"]).score.mean().unstack()
    tiles = {}
    for (w, n), r in m.iterrows():
        best = max(r["hierarchy"], r["con-f10"])
        tiles[(w, n)] = dict(gap=r["adaptive"] - best, ran=("coordinator" if r["adaptive"] == r["hierarchy"] and n == 8
                                                           else "mosaic"))
    # switching in the four 8-drone drone-rescue missions
    s = df[(df.kind == "std") & (df.design == "adaptive")]
    sw = {}
    for w, g in s.groupby("world"):
        n = g.n.iloc[0]
        fs = g.first_switch.dropna()
        sw[w] = dict(share=100 * (g.switched / g.n).mean(), first=float(fs.mean()) if len(fs) else None,
                     episodes=len(g), switched_eps=int((g.switched > 0).sum()), n=int(n))
    h4 = A.cells(df, "adaptive", "hierarchy", "std")
    h4 = h4[h4.world.isin(["rescue-basefail", "rescue-blackout"])]
    gain = 100 * h4.value.mean()
    assert round(gain, 1) == 19.0 and len(h4) == 12, (gain, len(h4))
    c4 = A.cells(df, "adaptive", "hierarchy", "std")
    for w, g in c4.groupby("world"):
        sw[w]["gains"] = sorted(100 * g.value)
        sw[w]["gain"] = float(100 * g.value.mean())
    m2 = ROOT / "experiments/nc/adaptive_m2/summary.json"      # replication with Gemini 3.1 Flash-Lite (pre-registered)
    if m2.exists():
        import json
        S2 = json.loads(m2.read_text())
        for w, r in S2["missions"].items():
            sw[w]["gain2"] = 100 * r["gain"]
        sw["_r1"] = 100 * S2["tests"]["R1"]["est"]
        assert round(sw["_r1"], 1) == 11.6, sw["_r1"]
    return tiles, sw, gain


# ============================================================================= panel a
def hub_bars(ax, Hh, cells):
    rows = [("H7", "Radio loss"), ("H3", "Lying scouts"), ("H4", "Trail blocked early"), ("H5", "Base silent"),
            ("H6", "False reports")]
    rng = np.random.default_rng(7)
    for i, (k, lab) in enumerate(rows):
        y = len(rows) - 1 - i
        m, lo, hi = Hh[k]["y"]
        v = np.array([c[2] for c in cells[k]])
        assert len(v) == 12 and abs(v.mean() - m) < 0.06, (k, v.mean(), m)
        if V14:      # a tinted bar with an edge in the design's hue, small seed circles, a thin interval
            ax.barh(y, m, height=0.54, color=ns.tint(MAG, 0.24), edgecolor=MAG, lw=0.6, zorder=2)
            ax.plot(v, y + rng.uniform(-0.19, 0.19, len(v)), ls="none", marker="o", ms=1.7, mfc="white", mec=INK2,
                    mew=0.35, zorder=4)
            ax.plot([lo, hi], [y, y], color=INK, lw=0.7, zorder=3, solid_capstyle="butt")
        else:
            ax.barh(y, m, height=0.62, color=MAG, edgecolor="none", zorder=2, alpha=0.9)
            ax.plot(v, y + rng.uniform(-0.27, 0.27, len(v)), ls="none", marker="o", ms=1.9, mfc="white", mec=INK,
                    mew=0.35, zorder=4)
            ax.plot([lo, hi], [y, y], color=INK, lw=0.9, zorder=3, solid_capstyle="butt")
        ax.text(1.03, y, sgn(m), transform=ax.get_yaxis_transform(), fontsize=BODY if ns.NMI else 7.0,
                fontweight=EMPH, color=INK if ns.NMI else MAG, va="center", ha="left")
    ax.axvline(0, color=ns.AXIS if V14 else INK2, lw=0.5, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for _, lab in rows][::-1])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-20, 62)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Hand-made Mosaic minus coordinator (points)")
    ax.text(1.03, 1.0, "mean", transform=ax.transAxes, fontsize=BODY, color=INK2, va="bottom", ha="left")


# ============================================================================= panel b
def basefail(ax, C, v51=False):
    """v51 (round 12; only scripts/nature_v44_fig_disrupt.py sets it): the x axis ends on a tick at 60, the end labels
    carry the designs' full names, and the note beside the arrow says which sample its number comes from. The curves,
    the bands and the number are the same; v51=False draws the panel as before."""
    T = np.arange(60)
    ax.axvspan(14.5, 44.5, color=ns.NEUTRAL if V14 else "#ece9e2", lw=0, zorder=0)
    ax.text(29.5, 99.0, "base silent", fontsize=BODY, ha="center", va="top", color=INK2)
    series = [("coordinator", "Coordinator", VIOLET, "-", 1.5), ("mosaic", "Hand-made Mosaic", MAG, (0, (3, 1.6)), 1.5),
              ("threshold2", "Response-threshold", TEAL, "-", 1.1), ("bee", "Bee", GOLD, "-", 1.1)]
    ends = []
    for key, lab, col, ls, lw in series:
        X = C[(key, "R2")]
        lo, hi = boot_band(X)
        ax.fill_between(T, lo, hi, color=col, alpha=0.10, lw=0, zorder=1)
        ax.plot(T, X.mean(axis=0), color=col, lw=0.74 * lw if ns.NMI else lw, ls=ls,
                zorder=4 if key in ("coordinator", "mosaic") else 3)
        ends.append((X.mean(axis=0)[-1], lab, col))
    # the coordinator without the failure: thin dotted reference
    X0 = C[("coordinator", "R0")]
    ax.plot(T, X0.mean(axis=0), color=VIOLET, lw=0.8, ls=(0, (1.0, 1.4)), zorder=3)
    ax.set_xlim(0, 60 if v51 else 59)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 15, 30, 45, 60 if v51 else 59])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Time steps")
    ax.set_ylabel("Victims rescued (%)")
    ys = ns.spread([e[0] for e in ends], 9.0, lo=8, hi=95)
    if V14 and v51:      # full names, in the order of the curves' final values (end_labels keeps that order)
        full = {"Hand-made Mosaic": "Hand-made Mosaic\n(whole-network relay)",
                "Response-threshold": "Response-threshold\ndrones"}
        ns.end_labels(ax, 59.4, [(y, full.get(lab, lab)) for y, lab, _ in ends], 66.5, 7.7, lo=8, hi=95.5, size=BODY)
    elif V14:
        ns.end_labels(ax, 59.4, [(y, lab.replace("Hand-made ", "Hand-made\n")) for y, lab, _ in ends], 63.5, 8.6,
                      lo=8, hi=93, size=BODY)
    for (y, lab, col), yl in (() if V14 else zip(ends, ys)):
        ax.annotate(lab, (59.5, yl), fontsize=BODY, ha="left", va="center", color=INK, annotation_clip=False,
                    fontweight="bold" if lab in ("Coordinator", "Hand-made Mosaic") and not ns.NMI else "normal")
        ax.plot([59, 62.5], [y, yl], color=INK3, lw=0.4, clip_on=False, zorder=2)
    # signed number: rescues in the silent window, coordinator with the failure minus without
    X2 = C[("coordinator", "R2")]
    gap = (X2[:, 44] - X2[:, 14]) - (X0[:, 44] - X0[:, 14])
    d = gap.mean()
    xm = 44
    y0, y2 = X0.mean(axis=0)[xm], X2.mean(axis=0)[xm]
    ax.annotate("", (xm + 0.2, y2 + 1.2), (xm + 0.2, y0 - 1.2), arrowprops=dict(arrowstyle="-|>", color=VIOLET, lw=0.8,
                                                                                mutation_scale=5, shrinkA=0, shrinkB=0),
                zorder=6)
    if ns.NMI and v51:      # the number is the coordinator's loss in the silent steps in this panel's own sample
        assert X2.shape[0] == X0.shape[0] == 20, X2.shape      # two models by ten seeds (basefail_curves)
        ax.text(18.0, 39.5, "dotted: coordinator,\nworking base", fontsize=BODY, color=INK2, ha="left", va="center",
                linespacing=1.05, zorder=7)
        ax.text(18.0, 15.5, "during the silence:\n" + sgn(d) + " points (two\nmodels, 20 episodes)", fontsize=BODY,
                color=INK2, ha="left", va="center", linespacing=1.05, zorder=7)
        return d
    if ns.NMI:      # two short labels; the legend says what the number is
        ax.text(19.0, 39.0, "dotted: coordinator,\nworking base", fontsize=BODY, color=INK2, ha="left", va="center",
                linespacing=1.05, zorder=7)
        ax.text(19.0, 24.0 if not V14 else 26.5, sgn(d) + (" points (arrow)" if V14 else " points while the\nbase was silent (arrow)"),
                fontsize=BODY, color=INK2, ha="left", va="center", linespacing=1.05)
        return d
    ax.text(19.0, 25.0, sgn(d), fontsize=7.0, fontweight="bold", color=VIOLET, ha="left", va="center")
    ax.text(19.0, 12.0, "points: rescued in steps 15\nto 44, against a working\nbase (arrow)", fontsize=BODY, color=INK2, ha="left",
            va="center", linespacing=1.05)
    ax.text(19.0, 38.0, "dotted: coordinator,\nworking base", fontsize=BODY, color=VIOLET, ha="left", va="center",
            linespacing=1.05, zorder=7)
    return d


# ============================================================================= panel c
ROWS = [  # (label, nest key, rescue key, realistic key, family marker key, colour, group)
    ("Coordinator", "hierarchy", "hierarchy", "coordinator", "coordinator", VIOLET, 0),
    ("Argon's coordinator", "argon", "argon", "argon", "star", ARGON, 0),
    ("Greedy planner (no model)", "planner", "planner", "planner", "greedy planner", "#222222", 0),
    ("Two-level coordinator", None, None, "two-level coordinator", "two-level coordinator", LIGHTV, 0),
    ("Hand-made Mosaic", None, "mosaicB", "roost", "Mosaic", MAG, 1),
    ("Board", None, None, "board", "board", GREY, 2),
    ("Broadcast", "broadcast", "broadcast", "broadcast", "broadcast", GREY, 2),
    ("Bee", "bee", "bee", "bee", "bee", GOLD, 2),
    ("Bee, no own inspection", "bee-noassess", None, None, "bee", GOLD, 2),
    ("Ant", "ant", "ant", "ant", "ant", GREY, 2),
    ("Flock", "flock", "flock", "flock", "flock", GREY, 2),
    ("Solitary", "solitary", "solitary", "solitary", "solitary", GREY, 2),
    ("Response-threshold (original)", None, "threshold", None, "threshold", TEAL, 2),
    ("Wolf pack", None, "wolf", None, "solitary", GREY, 2),
    ("Fish school", None, "school", None, "solitary", GREY, 2),
    ("Slime mould", None, "slime", None, "solitary", GREY, 2),
    ("Fireflies", None, "firefly", None, "solitary", GREY, 2),
]
GROUPS = ["Central designs", "Mosaic", "Decentralized designs and references" if ns.NMI else "Local rules and references"]
COLS = [("nest", "Lying\nscouts"), ("rescue-basefail", "Base\nsilent"), ("rescue-blackout", "Radio\nloss"),
        ("rescue-misinfo", "False\nreports"), ("real", "Slow,\nlossy links")]
CHKB = {"rescue-basefail": "base silent (ticks 15-44)", "rescue-blackout": "radios reach 3 cells",
        "rescue-misinfo": "false reports"}


def fragility_matrix(S, B):
    import nature_fig_fragile as FR
    assert all(FR.CHKB[k] == v for k, v in CHKB.items()), FR.CHKB
    M = np.full((len(ROWS), len(COLS)), np.nan)
    decoy = [None] * len(ROWS)
    for i, (lab, kn, kr, kl, *_r) in enumerate(ROWS):
        for j, (col, _) in enumerate(COLS):
            if kr in ("planner", "mosaicB") and col in CHKB and B:
                if kr == "mosaicB" and col == "real":
                    v = S["real"][kl]["change"][0]
                else:
                    v = -B[CHKB[col]]["planner" if kr == "planner" else "mosaic"][0]
            elif kn == "planner":
                continue
            elif kn == "argon":
                key = {"nest": "E1", "rescue-basefail": "E2", "real": "E3"}.get(col)
                if not key:
                    continue
                v = S["E"][key]["argon"][0]
                if col == "nest":
                    decoy[i] = S["E"]["E1"]["argon_decoy"]
            elif col == "nest" and kn:
                v = S["nest"][kn][0]
                decoy[i] = S["promoted"][kn]
            elif col.startswith("rescue") and kr:
                v = S["rescue"][col][kr][0]
            elif col == "real" and kl:
                v = S["real"][kl]["change"][0]
            else:
                continue
            M[i, j] = v
    return M, decoy


FILL = ROOT / "experiments/nc/fig3c_fill/cells.json"      # written by scripts/nc_fig3c_fill.py
# Cells in which the design does not exist in that test bed (registrations/prereg_fig3c_fill.md, section 1)
NOT_APPLICABLE = ({(r, "nest") for r in ("Greedy planner (no model)", "Two-level coordinator",
                                         "Response-threshold (original)", "Wolf pack", "Fish school", "Slime mould",
                                         "Fireflies")}
                  | {("Bee, no own inspection", c) for c in ("rescue-basefail", "rescue-blackout", "rescue-misinfo", "real")}
                  | {("Two-level coordinator", c) for c in ("rescue-basefail", "rescue-blackout", "rescue-misinfo")})


def completed(M, decoy):
    """NMI variant: add the cells of the completion run and of stored results not drawn before; returns the marks
    (dagger: held-out grid of Fig. 2b; double dagger: four drone worlds) by (row, column)."""
    import json
    marks = {}
    if not (ns.NMI and FILL.exists()):
        return marks
    cols = [c for c, _ in COLS]
    for key, v in json.loads(FILL.read_text()).items():
        lab, col = key.split("|")
        if lab not in [r[0] for r in ROWS]:      # v58: a row left out of the table (the greedy planner)
            continue
        i, j = [r[0] for r in ROWS].index(lab), cols.index(col)
        if "change" in v:
            assert not np.isfinite(M[i, j]), key
            M[i, j] = v["change"]
        if "decoy" in v:
            decoy[i] = v["decoy"]
        if v.get("mark"):
            marks[(i, j)] = v["mark"]
    # round 39 (the message-board comparison, Supplementary Note 34): the board in the three drone missions, run by
    # Gemini 2.5 and 3.1 Flash-Lite on the eight seeds of the default setting in a, paired by model and seed (mark §)
    r39 = ROOT / "experiments/nc/r39_board/summary.json"
    if r39.exists():
        D = json.loads(r39.read_text())["disrupt"]
        i = [r[0] for r in ROWS].index("Board")
        for col in ("rescue-basefail", "rescue-blackout", "rescue-misinfo"):
            per = []
            for m in ("gemini-2.5-flash-lite", "gemini-3.1-flash-lite"):
                seeds = sorted(k.split("|")[3] for k in D if k.startswith(f"{m}|{col}|board|"))
                assert len(seeds) == 8, (m, col, seeds)
                per.append(np.mean([D[f"{m}|{col}|board|{s}"] - D[f"{m}|rescue-clustered|board|{s}"] for s in seeds]))
            j = cols.index(col)
            assert not np.isfinite(M[i, j]), col
            M[i, j] = float(np.mean(per))
            marks[(i, j)] = "\u00a7"
    for i, r in enumerate(ROWS):
        for j, c in enumerate(cols):
            assert not ((r[0], c) in NOT_APPLICABLE and np.isfinite(M[i, j])), (r[0], c)
    return marks


def glyph(ax, x, y, key, col):
    if key == "star":
        ax.plot([x], [y], marker="*", ms=4.6, color=col, mec="white", mew=0.2, lw=0, clip_on=False)
    elif key == "Mosaic":
        ax.plot([x], [y], marker="D", ms=3.2, mfc="white", mec=col, mew=0.9, lw=0, clip_on=False)
    else:
        ax.plot([x], [y], marker=ns.MARK.get(key, "o"), ms=3.0, color=col, mec="white", mew=0.2, lw=0, clip_on=False)


def fragility(fig, L, S, B, x, y, wmm=108.0):
    """table-plot drawn in millimetres: row labels, five change columns, a decoy-share strip"""
    M, decoy = fragility_matrix(S, B)
    marks = completed(M, decoy)
    cmap = (ns.div_cmap(-40, 10) if V14 else
            LinearSegmentedColormap.from_list("bg", ["#a6611a", "#dfc27d", "#f5f5f5", "#80cdc1", "#018571"]))
    norm = TwoSlopeNorm(vmin=-40, vcenter=0, vmax=10)
    rh, gh, hh = 2.85, (3.5 if V14 else 2.7), 6.6
    lab_w, cw, gap, strip_w = 40.0, 9.4, 2.4, 17.0
    strip_x = lab_w + cw + 1.2

    def colx(j):
        return lab_w + j * cw + (strip_w + 1.2 if j >= 1 else 0.0)
    top = hh
    # y positions
    ypos, gpos = {}, {}
    cur = top
    last = None
    for i, r in enumerate(ROWS):
        if r[6] != last:
            gpos[r[6]] = cur
            cur += gh
            last = r[6]
        ypos[i] = cur
        cur += rh
    rank_y = cur + 0.6
    total = rank_y + 3.4
    ax = L.ax(x, y, wmm, total)
    ax.set_xlim(0, wmm)
    ax.set_ylim(total, 0)
    ax.axis("off")
    plt.rcParams["hatch.linewidth"] = 0.35
    # header
    for j, (_, head) in enumerate(COLS):
        ax.text(colx(j) + cw / 2, hh - 0.8, head, ha="center", va="bottom", fontsize=BODY, linespacing=1.0,
                color=INK)
    ax.text(strip_x + 0.2, hh - 0.8, "Chose the liars'\ncavity (%)" if ns.NMI else "Chose the\ndecoy (%)", ha="left", va="bottom", fontsize=BODY, linespacing=1.0,
            color=INK)
    # group bands
    for g, gy in gpos.items():
        if not ns.NMI:   # the NMI variant drops the pastel bands behind the group names
            ax.add_patch(Rectangle((0, gy), wmm, gh - 0.3, fc=["#efeaf8", "#fbeaf1", "#f1f1f1"][g], ec="none", zorder=0))
        ax.text(1.0, gy + (gh - 0.3) / 2 + (0.35 if V14 else 0.0), GROUPS[g], fontsize=BODY, fontweight=EMPH,
                va="center", ha="left", color=INK2 if ns.NMI else [VIOLET, MAG, INK2][g])
        if V14 and g:      # a hairline above each later group
            ax.plot([1.0, wmm - 1.0], [gy + 0.15, gy + 0.15], color=ns.NEUTRAL2, lw=0.4, zorder=0)
    for i, (lab, kn, kr, kl, gk, col, g) in enumerate(ROWS):
        yy = ypos[i]
        yc = yy + rh / 2
        if not V14:      # v16: the row glyphs are gone (five rows shared one grey dot, two one square; panel d labels
            glyph(ax, 3.0, yc, gk, col)      # its points by name, so the glyphs linked nothing)
        bold = lab in ("Coordinator", "Hand-made Mosaic")
        ax.text(3.2 if V14 else 6.0, yc, lab, fontsize=BODY, va="center", ha="left",
                fontweight="bold" if bold and not ns.NMI else "normal",
                color=INK if ns.NMI else VIOLET if lab == "Coordinator" else (MAG if lab == "Hand-made Mosaic" else INK))
        for j in range(5):
            x0 = colx(j)
            v = M[i, j]
            if not np.isfinite(v):
                if ns.NMI and (lab, COLS[j][0]) in NOT_APPLICABLE:      # the design does not exist there: no cell
                    continue
                ax.add_patch(Rectangle((x0, yy), cw, rh, fc=ns.NEUTRAL if ns.NMI else "#fbfbfb", ec="#c4c4c4",
                                       hatch=None if ns.NMI else "////", lw=0, zorder=1))
                ax.add_patch(Rectangle((x0, yy), cw, rh, fc="none", ec="white", lw=0.8, zorder=2))
                continue
            c = cmap(norm(v))
            ax.add_patch(Rectangle((x0, yy), cw, rh, fc=c, ec="white", lw=0.8, zorder=1))
            t = (sgn(v, 0) if round(v) != 0 else "0") + marks.get((i, j), "")
            ax.text(x0 + cw / 2, yc, t, ha="center", va="center", fontsize=BODY,
                    color="white" if ns.text_on_dark(c) else INK, zorder=3)
        # decoy strip
        if decoy[i] is not None:
            d = decoy[i]
            bw = 0.105 * d
            if bw > 0.05:
                ax.add_patch(Rectangle((strip_x + 0.5, yy + 0.55), bw, rh - 1.1,
                                       fc=VIOLET if lab == "Coordinator" else (ns.COOLGREY if V14 else "#b9b9b9"),
                                       ec="none", zorder=2))
            ax.text(strip_x + 0.5 + bw + 0.8, yc, f"{d:.0f}", fontsize=BODY, va="center", ha="left", color=INK)
    ax.plot([strip_x + 0.5, strip_x + 0.5], [top + 0.4, rank_y - 0.8], color=INK3, lw=0.4, zorder=3)
    ax.text(strip_x + 0.2, hh - 0.8, "", fontsize=BODY)
    # rank row
    ax.text(lab_w - 1.0, rank_y, "Coordinator's rank of 15 (1, best)", ha="right", va="top", fontsize=BODY, color=INK)
    rk = S["rank"]
    for j, (col, _) in enumerate(COLS):
        if col in rk:
            ax.text(colx(j) + cw / 2, rank_y, f"{rk[col]}", ha="center", va="top", fontsize=BODY, color=INK,
                    fontweight="normal")
    # colour bar
    cy = y + total + 2.0
    cax = fig.add_axes(L.rect(x + lab_w, cy, 5 * cw, 1.3 if V14 else 1.7))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                      ticks=[-40, -30, -20, -10, 0, 10], extend="min")
    cb.outline.set_linewidth(0.0 if V14 else 0.4)
    cax.tick_params(labelsize=BODY, width=0.4, length=1.6, pad=1.2)
    cb.ax.set_xticklabels([MINUS + "40", MINUS + "30", MINUS + "20", MINUS + "10", "0", "+10"])
    cax.set_xlabel("Change under the disruption (points)", fontsize=BODY, labelpad=1.5)
    if KEY_IN_LEGEND:      # v81 (round 37): grey, blank, dagger and double dagger are explained in the legend
        return total, total + 2.0 + 1.7 + 6.5
    ax.add_patch(Rectangle((6.0, total + 2.6), 3.4, 2.2, fc=ns.NEUTRAL if ns.NMI else "#fbfbfb", ec="#cccccc",
                           hatch=None if ns.NMI else "////", lw=0,
                           clip_on=False))
    ax.text(10.6, total + 3.7, "not run; blank, not applicable" if marks else "not run in this grid", fontsize=BODY,
            va="center", ha="left", color=INK, clip_on=False)
    if marks:
        ax.text(6.0, total + 6.5, "\u2020 held-out grid of Fig. 2b", fontsize=BODY, va="center", ha="left", color=INK,
                clip_on=False)
        ax.text(6.0, total + 9.1, "\u2021 four drone worlds, as in d", fontsize=BODY, va="center", ha="left", color=INK,
                clip_on=False)
    return total, total + 2.0 + 1.7 + 6.5


# ============================================================================= panel d
DNAMES = {"coordinator": "Coordinator", "two-level coordinator": "Two-level coordinator", "roost": "Mosaic",
          "board": "Board", "broadcast": "Broadcast", "bee": "Bee", "ant": "Ant", "flock": "Flock",
          "solitary": "Solitary"}


def waiting(ax, S, E, L, ax_pos):
    zero_col = ns.RULE
    ax.axhline(0, color=zero_col, lw=0.6, zorder=0)
    local = {}
    for k in DNAMES:
        m, lo, hi = S["real"][k]["change"]
        w = S["wait"][k][1]
        if k in ("coordinator", "two-level coordinator"):
            c = VIOLET if k == "coordinator" else LIGHTV
            ax.plot([w, w], [lo, hi], color=c, lw=0.8, zorder=2, solid_capstyle="butt")
            ax.plot([w], [m], marker="o", ms=3.8, color=c, mec="white", mew=0.3, zorder=3, lw=0)
        else:
            local[k] = (w, m, lo, hi)
    # Argon and the smaller models' coordinator in the same four worlds
    m, lo, hi = E["E3b"][0]
    w = S["E"]["E3"]["wait_argon"][1]
    ax.plot([w, w], [lo, hi], color=ARGON, lw=0.8, zorder=2)
    ax.plot([w], [m], marker="*", ms=6.2, color=ARGON, mec="white", mew=0.3, zorder=4, lw=0)
    m2, lo2, hi2 = S["E"]["E3"]["cheap"]
    w2 = S["E"]["E3"]["wait_cheap"][1]
    ax.plot([w2, w2], [lo2, hi2], color=VIOLET, lw=0.8, zorder=2)
    ax.plot([w2], [m2], marker="o", ms=3.8, mfc="white", mec=VIOLET, mew=0.9, zorder=4, lw=0)
    # direct labels
    cm, cwait = S["real"]["coordinator"]["change"][0], S["wait"]["coordinator"][1]
    tl, twait = S["real"]["two-level coordinator"]["change"][0], S["wait"]["two-level coordinator"][1]
    ns.label(ax, (cwait, cm), "Coordinator", xytext=(cwait - 2.5, cm), size=BODY, ha="right", keyline=False)
    ns.label(ax, (twait, tl), "Two-level\ncoordinator", xytext=(twait - 2.5, tl), size=BODY, ha="right",
             keyline=False)
    ns.label(ax, (w2, m2), "Smaller models'\ncoordinators,\nsame four worlds", xytext=(w2 + 5.5, m2 + 11.0), size=BODY,
             ha="left", keyline=True)
    ns.label(ax, (w, m), "Argon's\ncoordinator,\nfour drone\nworlds", xytext=(w + 3.0, m), size=BODY, ha="left",
             keyline=False)
    for k, (w_, m_, lo_, hi_) in local.items():
        if k == "roost":
            ax.plot([w_], [m_], marker="D", ms=3.4, mfc="white", mec=MAG, mew=0.9, zorder=6, lw=0)
        elif k == "bee":
            ax.plot([w_], [m_], marker="s", ms=2.8, color=GOLD, zorder=5, lw=0)
        else:
            ax.plot([w_], [m_], marker=ns.MARK.get(k, "o"), ms=2.8, color=GREY, zorder=4, lw=0, mec="white", mew=0.15)
    # cluster box
    lw_ = [v[0] for v in local.values()]
    xs0, xs1 = min(lw_) - 1.2, max(lw_) + 1.2
    ax.add_patch(Rectangle((xs0, -9.5), xs1 - xs0, 15, fc="none", ec=INK3 if V14 else INK2, lw=0.4 if V14 else 0.5,
                           ls=(0, (2, 1.5)), zorder=5))
    ax.set_xlim(-3, 92)
    ax.set_ylim(-62, 12)
    ax.set_yticks([-40, -30, -20, -10, 0, 10])
    ax.set_yticklabels([MINUS + "40", MINUS + "30", MINUS + "20", MINUS + "10", "0", "+10"])
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Time steps spent waiting for orders (%)")
    ax.set_ylabel("Slow minus ideal links (points)")
    ax.text(0.5, 0.045, "", transform=ax.transAxes)
    # zoom inset on the cluster
    ia = L.ax(*ax_pos)
    ia.set_facecolor("white")
    ia.axhline(0, color=zero_col, lw=0.6, zorder=0)
    marks = {"Mosaic": ("D", MAG, "white"), "bee": ("s", GOLD, GOLD)}
    lab_pos = []
    for k, (w_, m_, lo_, hi_) in local.items():
        if k == "roost":
            ia.plot([w_], [m_], marker="D", ms=4.2, mfc="white", mec=MAG, mew=1.0, zorder=6, lw=0)
            lab_pos.append((m_, "Hand-made Mosaic", MAG, True, w_))
        elif k == "bee":
            ia.plot([w_], [m_], marker="s", ms=3.3, color=GOLD, zorder=5, lw=0)
            lab_pos.append((m_, "Bee", INK, False, w_))
        else:
            ia.plot([w_], [m_], marker=ns.MARK.get(k, "o"), ms=3.2, color=GREY, zorder=4, lw=0, mec="white", mew=0.2)
            lab_pos.append((m_, DNAMES[k], INK, False, w_))
    ia.set_xlim(0, 6.2)
    ia.set_ylim(-9.5, 5.5)
    ys = ns.spread([p[0] for p in lab_pos], 1.85, lo=-8.8, hi=4.6)
    for (m_, lab, col, bold, w_), yl in zip(lab_pos, ys):
        ia.annotate(lab, (2.7, yl), fontsize=BODY, ha="left", va="center", color=INK,
                    fontweight="bold" if bold and not ns.NMI else "normal", annotation_clip=False)
        ia.plot([w_ + 0.15, 2.55], [m_, yl], color=INK3, lw=0.35, zorder=2, clip_on=False)
    ia.set_xticks([0, 1, 2])
    ia.set_xticklabels(["0", "1", "2"])
    ia.set_yticks([-8, -4, 0, 4])
    ia.set_yticklabels([MINUS + "8", MINUS + "4", "0", "+4"])
    ia.tick_params(labelsize=BODY - 0.3, length=1.5, pad=1)
    ia.text(0.02, 1.04, "Zoom on the dotted box", transform=ia.transAxes, fontsize=BODY, color=INK2 if ns.NMI else INK,
            va="bottom", ha="left", fontweight=EMPH)
    for sp in ia.spines.values():
        sp.set_linewidth(0.4 if V14 else 0.5)
        sp.set_color("#c3c9d1" if V14 else INK2)
    if V14:
        ia.set_facecolor("#fbfcfd")
        ia.tick_params(color="#c3c9d1")
    for sp in ("top", "right"):
        ia.spines[sp].set_visible(True)
    from matplotlib.patches import ConnectionPatch
    for xb, xi in ((xs0, 0.0), (xs1, 0.10)):
        ax.add_artist(ConnectionPatch((xb, -9.5), (xi, 1.0), "data", "axes fraction", axesA=ax, axesB=ia, color=INK3,
                                      lw=0.4, zorder=1))
    return ia, (xs0, xs1)


def waiting_v14(ax, S, E, labels=True):
    """Second NMI round: the share of time spent waiting on a log axis. The decentralized designs (1 to 2% of time
    steps) and the coordinators (37 to 69%) are then legible in one plot on one vertical scale, and the zoom inset
    with its connecting lines is not needed. Same values as before.
    labels=False (round 12, scripts/nature_v44_fig_disrupt.py): draw the marks and the axes only and return the
    plotted points, [(waiting %, change, name, key)] of the decentralized designs and [(waiting %, change, name)] of
    the coordinators, so that the caller writes its own labels."""
    ax.axhline(0, color=ns.NEUTRAL2, lw=0.5, zorder=0)
    ax.set_xscale("log")
    local, cent = [], []
    for k in DNAMES:
        m, lo, hi = S["real"][k]["change"]
        w = S["wait"][k][1]
        if k in ("coordinator", "two-level coordinator"):
            c = VIOLET if k == "coordinator" else LIGHTV
            ax.plot([w, w], [lo, hi], color=c, lw=0.7, zorder=2, solid_capstyle="butt")
            ax.plot([w], [m], marker="o", ms=3.4, color=c, mec="white", mew=0.3, zorder=3, lw=0)
            cent.append((w, m, "Coordinator" if k == "coordinator" else "Two-level coordinator"))
        else:
            local.append((w, m, "Hand-made Mosaic" if k == "roost" else DNAMES[k], k))
    m, lo, hi = E["E3b"][0]
    w = S["E"]["E3"]["wait_argon"][1]
    ax.plot([w, w], [lo, hi], color=ARGON, lw=0.7, zorder=2)
    ax.plot([w], [m], marker="*", ms=5.6, color=ARGON, mec="white", mew=0.3, zorder=4, lw=0)
    cent.append((w, m, "Argon's coordinator,\nfour drone worlds"))
    m2, lo2, hi2 = S["E"]["E3"]["cheap"]
    w2 = S["E"]["E3"]["wait_cheap"][1]
    ax.plot([w2, w2], [lo2, hi2], color=VIOLET, lw=0.7, zorder=2)
    ax.plot([w2], [m2], marker="o", ms=3.4, mfc="white", mec=VIOLET, mew=0.8, zorder=4, lw=0)
    cent.append((w2, m2, "Smaller models' coordinators,\nsame four worlds"))
    for w_, m_, lab, k in local:
        if k == "roost":
            ax.plot([w_], [m_], marker="D", ms=3.2, mfc="white", mec=MAG, mew=0.8, zorder=6, lw=0)
        elif k == "bee":
            ax.plot([w_], [m_], marker="s", ms=2.7, color=GOLD, zorder=5, lw=0, mec="white", mew=0.2)
        else:
            ax.plot([w_], [m_], marker=ns.MARK.get(k, "o"), ms=2.7, color=GREY, zorder=4, lw=0, mec="white", mew=0.2)
    ax.set_xlim(0.72, 105)
    ax.set_ylim(-37, 9)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_yticks([-30, -20, -10, 0])
    ax.set_yticklabels([MINUS + "30", MINUS + "20", MINUS + "10", "0"])
    ax.set_xlabel("Time steps spent waiting for orders (%, log scale)")
    ax.set_ylabel("Slow minus ideal links (points)")
    if not labels:
        return local, cent
    # labels in the empty middle: the decentralized designs in a column at the left, the coordinators at the right
    xt = 3.3
    ys = ns.spread([m_ for _, m_, _, _ in local], 2.15, lo=-9.6, hi=6.6)
    for (w_, m_, lab, k), yl in zip(local, ys):
        ax.annotate(lab, (xt, yl), fontsize=BODY, ha="left", va="center", color=INK, annotation_clip=False)
        ax.plot([w_ * 1.13, xt / 1.22, xt / 1.05], [m_, yl, yl], color=INK3, lw=0.35, zorder=2)
    ax.text(xt, 8.0, "Decentralized designs", fontsize=BODY, color=INK2, ha="left", va="bottom")
    xr = 29.0
    cent.sort(key=lambda r: -r[1])
    for (w_, m_, lab), yl in zip(cent, (-9.5, None, -24.0, -31.0)):
        if yl is None:      # the open circle: its label above, so that no leader crosses another interval
            ax.annotate(lab, (100, 3.6), fontsize=BODY, ha="right", va="center", color=INK, linespacing=1.05)
            ax.plot([w_ * 1.02, 60.0], [hi2 + 0.8, 1.0], color=INK3, lw=0.35, zorder=1)
            continue
        ax.annotate(lab, (xr, yl), fontsize=BODY, ha="right", va="center", color=INK, linespacing=1.05)
        ax.plot([xr * 1.04, xr * 1.14, w_ / 1.07], [yl, yl, m_], color=INK3, lw=0.35, zorder=1)


# ============================================================================= panel e
def realtime(axs_top, axs_bot, Cc):
    reg, obs = Cc["reg"], Cc["obs"]
    F = 100.0
    am, k4 = Cc["argon_mosaic"], Cc["k4"]
    xs = np.array([16, 32, 64, 128, 256], float)
    RTN = [16, 32, 64, 128, 256]
    for ti, bi, key, mk, name in ((axs_top[0], axs_bot[0], "flat", "*", "Argon's coordinator"),
                                  (axs_top[1], axs_bot[1], "hier", "s", "Argon's two-level coordinator")):
        for ax in (ti, bi):
            ns.log2_axis(ax, RTN, lim=(11.5, 315.0))
        # ---- reference strip: the local designs
        for dk, col, dm in (("mosaic", DARK, "D"), ("thr", TEAL, "^")):
            off = 2 ** (-0.05 if dk == "mosaic" else 0.05)
            ti.plot(xs * off, [F * obs[dk][n][0] for n in RTN], color=col, lw=0.9, marker=dm, ms=3.0, mec="white",
                    mew=0.3, zorder=3)
            off4 = 2 ** (-0.17 if dk == "mosaic" else 0.17)
            ti.plot([n * off4 for n in RTN], [F * k4[dk][n][0] for n in RTN], lw=0, marker="x", ms=2.6, mew=0.7,
                    color=col, zorder=6)
        for n, (m_, l_, h_) in am.items():
            xo = n * 2 ** 0.13
            ti.plot([xo, xo], [F * l_, F * h_], color=DARK, lw=0.7, zorder=4)
            ti.plot([xo], [F * m_], marker="D", ms=3.2, mfc=DARK, mec="white", mew=0.3, zorder=6, lw=0)
        for n, (m_, l_, h_) in Cc["argon_k4"].items():
            xo = n * 2 ** 0.30
            ti.plot([xo, xo], [F * l_, F * h_], color=DARK, lw=0.7, zorder=4)
            ti.plot([xo], [F * m_], marker="o", ms=3.0, mfc="white", mec=DARK, mew=0.8, zorder=6, lw=0)
        ti.set_ylim(86, 102)
        ti.set_yticks([90, 100])
        ti.spines["bottom"].set_visible(False)
        ti.set_facecolor("#f5f5f5")
        ti.tick_params(axis="x", length=0, labelbottom=False)
        # ---- Argon's design: observed with intervals, the law's prediction band
        bi.fill_between(xs, [F * reg[n][key][1] for n in RTN], [F * reg[n][key][2] for n in RTN], color="#e4def3",
                        lw=0, zorder=1)
        bi.plot(xs, [F * reg[n][key][0] for n in RTN], color=ARGON, lw=0.9, ls=(0, (1.2, 1.3)), zorder=2)
        for n in RTN:
            m, l, h = obs[key][n]
            bi.plot([n, n], [F * l, F * h], color=ARGON, lw=0.8, solid_capstyle="butt", zorder=4)
        bi.plot(xs, [F * obs[key][n][0] for n in RTN], color=ARGON, lw=1.2, marker=mk, ms=5.2 if mk == "*" else 3.4,
                mec="white", mew=0.35, zorder=5)
        for n in RTN:
            if (key, n) in Cc["outside"]:
                bi.plot([n], [F * obs[key][n][0]], marker="o", ms=7.5, mfc="none", mec=INK, mew=0.6, zorder=6)
        bi.set_ylim(15, 100)
        bi.set_yticks([20, 40, 60, 80])
        bi.spines["bottom"].set_bounds(16, 256)
        bi.set_xlabel("Team size (drones)", labelpad=1.5)
        ti.text(0.5, 1.12, name, transform=ti.transAxes, ha="center", va="bottom", fontsize=BODY, fontweight=EMPH)
    axs_bot[0].set_ylabel("Victims rescued\nin real time (%)", labelpad=2, linespacing=1.1)
    axs_bot[1].set_yticklabels([])
    axs_top[1].set_yticklabels([])
    a0 = axs_bot[0]
    m, l, h = obs["flat"][256]
    p = reg[256]["flat"]
    assert not p[1] <= m <= p[2]
    a0.plot([256], [F * p[0]], marker="_", ms=6.0, mew=1.1, color=ARGON, zorder=6)
    for v, word in ((p[0], "predicted"), (m, "observed")):
        a0.text(256 * 1.3, F * v, f"{F * v:.1f}% {word}", fontsize=BODY, ha="left", va="center", color=INK)
    if ns.NMI:
        realtime_key(axs_top[1])
    else:
        axs_top[1].text(1.04, 0.5, "same reference\ndesigns in both,\non a zoomed\naxis (86 to 102%)",
                        transform=axs_top[1].transAxes, fontsize=BODY, ha="left", va="center", color=INK2,
                        linespacing=1.0)
    axs_bot[1].text(0.04, 0.04, "shaded: the prediction's\n95% interval", transform=axs_bot[1].transAxes,
                    fontsize=BODY, ha="left", va="bottom", color=INK2, linespacing=1.05)


def realtime_v14(axs, Cc, argon_ns=None, ymax=104.0):
    """Second NMI round: one continuous axis per coordinator. The decentralized designs are drawn in the same axes
    (they were in a zoomed strip above, repeated in both halves, which needed a note to explain it).
    argon_ns, ymax (round 12, scripts/nature_v44_fig_disrupt.py): the colour of Argon's NatureSwarm diamonds (default:
    the dark red of the smaller model's NatureSwarm) and the top of the y axis; the defaults draw the panel as before."""
    reg, obs = Cc["reg"], Cc["obs"]
    F = 100.0
    am, k4 = Cc["argon_mosaic"], Cc["k4"]
    xs = np.array([16, 32, 64, 128, 256], float)
    RTN = [16, 32, 64, 128, 256]
    for ax, key, mk, name in ((axs[0], "flat", "*", "Argon's coordinator"),
                              (axs[1], "hier", "s", "Argon's two-level coordinator")):
        ns.log2_axis(ax, RTN, lim=(12.0, 330.0))
        ax.fill_between(xs, [F * reg[n][key][1] for n in RTN], [F * reg[n][key][2] for n in RTN],
                        color=ns.tint(ARGON, 0.13), lw=0, zorder=1)
        ax.plot(xs, [F * reg[n][key][0] for n in RTN], color=ARGON, lw=0.8, ls=(0, (1.2, 1.3)), zorder=2)
        for dk, col, dm in (("mosaic", DARK, "D"), ("thr", TEAL, "^")):
            off = 2 ** (-0.05 if dk == "mosaic" else 0.05)
            ax.plot(xs * off, [F * obs[dk][n][0] for n in RTN], color=col, lw=0.8, marker=dm, ms=2.2, mec="white",
                    mew=0.3, zorder=3)
        # v16 (author, 14 November 2026): the runs capped at four concurrent calls are no longer drawn here. The crosses
        # (the smaller model's designs) stood for a result the main text does not report, the open circles (Argon's
        # NatureSwarm) came from new worlds whose coordinator is not in this panel, and one key entry covered both.
        # The text gives the capped comparison with a pointer to Supplementary Note 11.
        assert k4 and Cc["argon_k4"]
        for n, (m_, l_, h_) in am.items():
            xo = n * 2 ** 0.13
            ax.plot([xo, xo], [F * l_, F * h_], color=argon_ns or DARK, lw=0.6, zorder=4)
            ax.plot([xo], [F * m_], marker="D", ms=3.7, mfc=argon_ns or DARK, mec="white", mew=0.4, zorder=6, lw=0)
        for n in RTN:
            m, l, h = obs[key][n]
            ax.plot([n, n], [F * l, F * h], color=ARGON, lw=0.7, solid_capstyle="butt", zorder=4)
        ax.plot(xs, [F * obs[key][n][0] for n in RTN], color=ARGON, lw=1.1, marker=mk, ms=4.6 if mk == "*" else 3.0,
                mec="white", mew=0.35, zorder=5)
        for n in RTN:
            if (key, n) in Cc["outside"]:
                ax.plot([n], [F * obs[key][n][0]], marker="o", ms=7.0, mfc="none", mec=INK, mew=0.5, zorder=6)
        ax.set_ylim(15, ymax)
        ax.set_yticks([20, 40, 60, 80, 100])
        ax.spines["bottom"].set_bounds(16, 256)
        ax.spines["left"].set_bounds(20, 100)
        ax.set_xlabel("Team size (drones)", labelpad=1.5)
        ax.text(0.0, 1.03, name, transform=ax.transAxes, ha="left", va="bottom", fontsize=BODY, color=INK)
    axs[0].set_ylabel("Victims rescued\nin real time (%)", labelpad=2, linespacing=1.1)
    axs[1].set_yticklabels([])
    a0 = axs[0]
    m, l, h = obs["flat"][256]
    p = reg[256]["flat"]
    assert not p[1] <= m <= p[2]
    a0.plot([256], [F * p[0]], marker="_", ms=5.0, mew=0.9, color=ARGON, zorder=6)
    for v, word in ((p[0], "predicted"), (m, "observed")):
        a0.text(256 * 1.28, F * v, f"{F * v:.1f}% {word}", fontsize=BODY, ha="left", va="center", color=INK)
    axs[1].text(0.05, 0.05, "band: the prediction's\n95% interval", transform=axs[1].transAxes, fontsize=BODY,
                ha="left", va="bottom", color=INK2, linespacing=1.05)


def key_row_v14(L, y):
    """keys of e and f on two shared baselines under the bottom row"""
    ax = L.ax(0, y, W, 6.4)
    ax.set_xlim(0, W)
    ax.set_ylim(6.4, 0)
    ax.axis("off")
    r1, r2 = 1.4, 4.6
    # v16: every symbol has its own entry, and the entries say which model ran the design
    ax.text(15.0, r1, "Gemini 2.5 Flash-Lite's:", fontsize=BODY, ha="left", va="center", color=INK2)
    ax.text(15.0, r2, "Argon's:", fontsize=BODY, ha="left", va="center", color=INK2)
    def line(x, yy, col, mk, lab):
        ax.plot([x, x + 5.0], [yy, yy], color=col, lw=0.8)
        ax.plot([x + 2.5], [yy], marker=mk, ms=2.6, color=col, mec="white", mew=0.3, lw=0)
        ax.text(x + 6.2, yy, lab, fontsize=BODY, ha="left", va="center", color=INK)
    line(39.0, r1, DARK, "D", "neighbour-only NatureSwarm")
    line(77.0, r1, TEAL, "^", "response-threshold drones")
    ax.plot([41.5], [r2], marker="D", ms=3.7, mfc=DARK, mec="white", mew=0.4, lw=0)      # filled: neighbour-only
    ax.text(45.2, r2, "neighbour-only NatureSwarm (32 and 64 drones)", fontsize=BODY, ha="left", va="center", color=INK)
    # f
    x = 124.0
    if (ROOT / "experiments/nc/e3/summary.json").exists() and not ONEWAY:          # v38: the E3 panel's key
        ax.text(x, r1, "Argon at the base:", fontsize=BODY, va="center", ha="left", color=INK2)
        ax.add_patch(Rectangle((x + 19.0, r1 - 0.9), 3.4, 1.8, fc=ns.tint(MAG, 0.24), ec=MAG, lw=0.6))
        ax.plot([x + 18.4, x + 23.0], [r1, r1], color=INK, lw=0.6)
        ax.text(x + 24.0, r1, "leases, mean and 95% CI", fontsize=BODY, va="center", ha="left", color=INK)
        ax.plot([x + 20.7], [r2], "D", ms=2.6, mfc=DARK, mec="white", mew=0.4)
        ax.text(x + 24.0, r2, "NatureSwarm, no coordinator", fontsize=BODY, va="center", ha="left", color=INK)
        return
    ax.text(x, r1, "Gemini 2.5 Flash-Lite:", fontsize=BODY, va="center", ha="left", color=INK2)
    ax.add_patch(Rectangle((x + 23.0, r1 - 0.9), 3.4, 1.8, fc=ns.tint(MAG, 0.24), ec=MAG, lw=0.6))
    ax.text(x + 27.4, r1, "mean", fontsize=BODY, va="center", ha="left", color=INK)
    ax.plot([x + 36.0], [r1], "o", ms=2.2, mfc="white", mec=INK2, mew=0.4)
    ax.text(x + 37.6, r1, "one seed", fontsize=BODY, va="center", ha="left", color=INK)
    ax.text(x, r2, "Gemini 3.1 Flash-Lite:", fontsize=BODY, va="center", ha="left", color=INK2)
    ax.plot([x + 23.0, x + 26.4], [r2, r2], color=DARK, lw=1.3, solid_capstyle="butt")      # v25: the tick lies level
    ax.text(x + 27.4, r2, "mean", fontsize=BODY, va="center", ha="left", color=INK)


def realtime_key(ti):
    """NMI variant: the key of panel e's upper strips, beside them (it replaces the key strip under the figure)"""
    tr = ti.transAxes
    kw = dict(transform=tr, clip_on=False)
    x0, xt = 1.05, 1.17
    ti.text(x0, 1.02, "Upper strips, 86 to 102%,\nthe same in both:", fontsize=BODY, ha="left", va="top", color=INK2,
            linespacing=1.05, transform=tr)
    rows = [("line", DARK, "D", "Neighbour-only\nNatureSwarm"), ("line", TEAL, "^", "Response-threshold\ndrones"),
            ("pt", DARK, "D", "Argon's own\nNatureSwarm"), ("four", DARK, "o", "at most four\nconcurrent calls")]
    y = 0.30
    for kind, col, mk, lab in rows:
        if kind == "line":
            ti.plot([x0, x0 + 0.09], [y, y], color=col, lw=0.8, **kw)
            ti.plot([x0 + 0.045], [y], marker=mk, ms=2.8, color=col, mec="white", mew=0.3, lw=0, **kw)
        elif kind == "pt":
            ti.plot([x0 + 0.045], [y], marker=mk, ms=3.0, mfc=col, mec="white", mew=0.3, lw=0, **kw)
        else:           # crosses on the two lines, an open circle for Argon's own
            ti.plot([x0 + 0.012], [y], marker="x", ms=2.6, mew=0.7, color=INK2, lw=0, **kw)
            ti.plot([x0 + 0.078], [y], marker=mk, ms=2.9, mfc="white", mec=col, mew=0.8, lw=0, **kw)
        ti.text(xt, y + 0.12, lab, fontsize=BODY, ha="left", va="top", color=INK, linespacing=1.02, transform=tr)
        y -= 0.62


# ============================================================================= panel f
def lease_panel_e3(fig, L, x, y, w):
    """v38 (author, round 6): panel f shows the registered E3 test of NatureSwarm's coordinator leases (Gemini 4 Argon at
    the base, Gemini 2.5 Flash-Lite drones, 32 drones, new seeds): each event pooled over its two windows, design minus
    Argon's coordinator; bars and lines, leases with the 95% interval over world instances; diamonds, NatureSwarm
    without a coordinator. Read from the stored episodes through scripts/nc_e3.py."""
    import nc_e3 as E3
    eps = E3.load()
    order = [("none", "No event"), ("base-outage", "Base outage"), ("radio-cut", "Radio cut"), ("slow-orders", "Slow orders"),
             ("patchy-outage", "Outage, half"), ("patchy-slow", "Slow, half")]
    ax = L.ax(x + 18.0, y + 7.5, 24.0, 23.0)
    rows = []
    for i, (k, lab) in enumerate(order):
        conds = ["none"] if k == "none" else [f"{k}@early", f"{k}@late"]
        seeds = E3.R.NONE_SEEDS if k == "none" else E3.R.EVENT_SEEDS
        v = E3.test(E3.inst_diffs(eps, "v2", "coordinator", conds, seeds))
        sw = E3.test(E3.inst_diffs(eps, "swarm", "coordinator", conds, seeds))
        rows.append((lab, v, sw))
    for i, (lab, v, sw) in enumerate(rows):
        yy = len(rows) - 1 - i
        ax.barh(yy, 100 * v["mean"], height=0.56, color=ns.tint(MAG, 0.24), edgecolor=MAG, lw=0.6, zorder=2)
        ax.plot([100 * v["lo"], 100 * v["hi"]], [yy, yy], color=INK, lw=0.6, zorder=3)
        ax.plot([100 * sw["mean"]], [yy], "D", ms=2.6, mfc=DARK, mec="white", mew=0.4, zorder=4, clip_on=False)
        ax.text(1.32, yy, sgn(100 * v["mean"]), transform=ax.get_yaxis_transform(), fontsize=BODY, va="center",
                ha="right", color=INK)
    ax.text(1.32, 1.04, "Leases\n(points)", transform=ax.transAxes, fontsize=BODY, va="bottom", ha="right", color=INK2,
            linespacing=1.0)
    ax.axvline(0, color=ns.AXIS, lw=0.5, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-12, 12)
    ax.set_xticks([-10, 0, 10])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Minus Argon's coordinator (points)", labelpad=1.5)
    return ax


def adaptive_panel_nmi(fig, L, sw, gain, x, y, w):
    """Four 8-drone missions: adaptive stage minus the coordinator (mean bar, seed circles), with the mean gain and
    the share of drones that switched. A result panel has to carry a claim (author, 13 November 2026): the tiles of
    'adaptive minus the better fixed design' were almost all zero and repeated Fig. 2e, and the time step of the
    first switch supported no statement of the text."""
    from collections import Counter
    ax = L.ax(x + 18.0, y + 7.5, 22.0, 23.0)
    order = [("rescue-clustered", "No failure"), ("rescue-misinfo", "False reports"), ("rescue-basefail", "Base silent"),
             ("rescue-blackout", "Radio loss")]
    cols = (1.40, 1.95)
    for i, (k, lab) in enumerate(order):
        yy = len(order) - 1 - i
        d = sw[k]
        ax.barh(yy, d["gain"], height=0.56, color=ns.tint(MAG, 0.24), edgecolor=MAG, lw=0.6, zorder=2)
        cnt, seen = Counter(round(v, 1) for v in d["gains"]), Counter()
        for v in d["gains"]:                       # seeds with the same gain sit side by side, centred on the row
            r = round(v, 1)
            off = 0.16 * (seen[r] - (cnt[r] - 1) / 2)
            seen[r] += 1
            ax.plot([v], [yy + off], "o", ms=2.2, mfc="white", mec=INK2, mew=0.4, zorder=3, clip_on=False)
        if "gain2" in d:                           # the second model's mean gain
            if V14:      # v16: a tick, because a diamond is the NatureSwarm marker of panel e beside this one
                ax.plot([d["gain2"], d["gain2"]], [yy - 0.30, yy + 0.30], color=DARK, lw=1.3, solid_capstyle="butt",
                        zorder=5, clip_on=False)
            else:
                ax.plot([d["gain2"]], [yy - 0.36], "D", ms=3.0, mfc=DARK, mec="white", mew=0.4, zorder=5, clip_on=False)
        ax.text(cols[0], yy, sgn(d["gain"]), transform=ax.get_yaxis_transform(), fontsize=BODY, va="center",
                ha="right", color=INK)
        ax.text(cols[1], yy, f"{d['share']:.0f}%", transform=ax.get_yaxis_transform(), fontsize=BODY, va="center",
                ha="right", color=INK)
    for cx, lab in zip(cols, ("Mean gain\n(points)", "Drones\nswitched")):
        ax.text(cx, 1.04, lab, transform=ax.transAxes, fontsize=BODY, va="bottom", ha="right", color=INK2,
                linespacing=1.0)
    ax.axvline(0, color=ns.AXIS, lw=0.5, zorder=1)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([l for _, l in order][::-1])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-15, 55)
    ax.set_xticks([0, 25, 50])
    ax.set_ylim(-0.6, 3.6)
    ax.set_xlabel("Adaptive NatureSwarm minus\nthe coordinator (points)", labelpad=1.5, linespacing=1.0)
    if "_r1" in sw:
        note = (f"Bars and circles, Gemini 2.5 Flash-Lite (six seeds): {sgn(gain)}\npoints when the base or radios failed. "
                f"Diamonds,\nGemini 3.1 Flash-Lite: {sgn(sw['_r1'])} points. 8 drones")
    else:
        note = (f"{sgn(gain)} points when the base or radios failed (mean of both);\n"
                "circles, six seeds; Gemini 2.5 Flash-Lite, 8 drones")
    if "_r1" in sw and V14:
        pass                # the key is in the shared key row under e and f (the legend and the text carry the gains)
    elif "_r1" in sw:
        tr = ax.transAxes
        y0 = -0.50
        ax.add_patch(Rectangle((-0.72, y0 - 0.035), 0.10, 0.07, transform=tr, fc=ns.tint(MAG, 0.24), ec=VIOLET, lw=0.7,
                               clip_on=False))
        ax.plot([-0.56], [y0], "o", ms=2.2, mfc="white", mec=INK2, mew=0.4, transform=tr, clip_on=False)
        ax.text(-0.50, y0, "Gemini 2.5 Flash-Lite: mean and six seeds", transform=tr, fontsize=BODY, va="center",
                ha="left", color=INK)
        ax.plot([-0.67], [y0 - 0.115], "D", ms=3.0, mfc=DARK, mec="white", mew=0.4, transform=tr, clip_on=False)
        ax.text(-0.50, y0 - 0.115, "Gemini 3.1 Flash-Lite: mean", transform=tr, fontsize=BODY, va="center", ha="left",
                color=INK)
    else:
        ax.text(-0.72, -0.44, note, transform=ax.transAxes, fontsize=BODY, va="top", ha="left", color=INK2,
                linespacing=1.05)
    return ax


def adaptive_panel_v25(fig, L, sw, gain, x, y, w, heights=None):
    """v25 (author, 17 November 2026): the four 8-drone missions stand on the x axis. Top: adaptive NatureSwarm minus
    the coordinator (mean bar, seed circles, the second model's mean as a tick, the mean above). Bottom: the share of
    drones that switched. The two rows share the missions, so the gain is seen to appear where the drones switched;
    the share was a column of numbers before.

    Round 41 (second pass, Fig. 2e of the NMI manuscript): heights=(upper, gap, lower) in mm sets the two plots (upper
    plot from y + 1.0 as before), so that the panel can share the top and the x-axis baseline of its neighbours. The
    default is the layout before: 17.5 mm, 3.5 mm, 7.5 mm."""
    from collections import Counter
    order = [("rescue-clustered", "No\nfailure"), ("rescue-misinfo", "False\nreports"), ("rescue-basefail", "Base\nsilent"),
             ("rescue-blackout", "Radio\nloss")]
    if heights is None:
        axg = L.ax(x + 14.0, y + 1.0, 42.0, 17.5)
        axs = L.ax(x + 14.0, y + 22.0, 42.0, 7.5)
    else:                                          # round 41 (second pass)
        hg, gp, hs = heights
        axg = L.ax(x + 14.0, y + 1.0, 42.0, hg)
        axs = L.ax(x + 14.0, y + 1.0 + hg + gp, 42.0, hs)
    for i, (k, lab) in enumerate(order):
        d = sw[k]
        axg.bar([i], [d["gain"]], width=0.56, color=ns.tint(MAG, 0.24), edgecolor=MAG, linewidth=0.6, zorder=2)
        cnt, seen = Counter(round(v, 1) for v in d["gains"]), Counter()
        for v in d["gains"]:                       # seeds with the same gain sit side by side, centred on the bar
            r = round(v, 1)
            off = 0.13 * (seen[r] - (cnt[r] - 1) / 2)
            seen[r] += 1
            axg.plot([i + off], [v], "o", ms=2.2, mfc="white", mec=INK2, mew=0.4, zorder=3, clip_on=False)
        if "gain2" in d:                           # the second model's mean gain
            axg.plot([i - 0.36, i + 0.36], [d["gain2"], d["gain2"]], color=GAIN2_COL or DARK, lw=1.3, solid_capstyle="butt", zorder=5)
        axg.text(i, 63.5, sgn(d["gain"]), fontsize=BODY, ha="center", va="top", color=INK)
        axs.bar([i], [d["share"]], width=0.56, color=ns.tint(INK2, 0.45), edgecolor=INK2, linewidth=0.5, zorder=2)
        axs.text(i, d["share"] + 6, f"{d['share']:.0f}%", fontsize=BODY, ha="center", va="bottom", color=INK, clip_on=False)
    axg.axhline(0, color=ns.AXIS, lw=0.5, zorder=1)
    axg.set_xlim(-0.6, 3.6)
    axg.set_ylim(-16, 64)
    axg.set_yticks([0, 25, 50])
    axg.set_xticks([])
    axg.spines["bottom"].set_visible(False)
    axg.set_ylabel("Gain over the\ncoordinator (points)" if ONEWAY else "Adaptive minus the\ncoordinator (points)", linespacing=1.0)
    axs.set_xlim(-0.6, 3.6)
    axs.set_ylim(0, 100)
    axs.set_yticks([0, 100])
    axs.set_xticks(range(len(order)))
    axs.set_xticklabels([l for _, l in order], linespacing=1.0)
    axs.tick_params(axis="x", length=0, pad=2.0)
    axs.set_ylabel("Drones\nswitched (%)", linespacing=1.0)
    fig.align_ylabels([axg, axs])
    return axg


def adaptive_panel(fig, L, sw, tiles, gain, x, y, w):
    """bars: share of the 8 drones that switched and when; tiles: adaptive minus the better fixed design"""
    bw = 26.0
    ax = L.ax(x + 22.0, y, bw, 12.5)
    order = [("rescue-clustered", "No failure"), ("rescue-misinfo", "False reports"), ("rescue-basefail", "Base silent"),
             ("rescue-blackout", "Radio loss")]
    for i, (k, lab) in enumerate(order):
        yy = len(order) - 1 - i
        v = sw[k]["share"]
        ax.barh(yy, v, height=0.64, color=MAG, edgecolor=VIOLET, lw=0.8, zorder=2)
        f = sw[k]["first"]
        ax.text(1.2, yy, "" if f is None else f"{f:.0f}", transform=ax.get_yaxis_transform(), fontsize=BODY,
                va="center", ha="right", color=INK)
    ax.text(1.2, 1.07, "First switch\n(time step)", transform=ax.transAxes, fontsize=BODY, va="bottom", ha="right",
            color=INK2, linespacing=1.0)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([l for _, l in order][::-1])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_ylim(-0.6, 3.6)
    ax.set_xlabel("Drones switched to Mosaic (%)", labelpad=1.5)
    h2 = 25.0 if ns.NMI else 22.0
    ax2 = L.ax(x, y + 21.8, w, h2)
    ax2.axis("off")
    ax2.set_xlim(0, w)
    ax2.set_ylim(h2, 0)
    ax2.text(0.0, 0.5, "Adaptive Mosaic minus the better fixed design (points)", fontsize=BODY, va="top", ha="left",
             color=INK, fontweight=EMPH)
    cw, ch, gp = 7.3, 4.2, 0.5
    x0 = 20.0
    ty = 4.6
    for r, wld in enumerate(("simple", "complex")):
        yy = ty + (ch + gp) * r
        ax2.text(x0 - 1.0, yy + ch / 2, wld.capitalize() + " world", fontsize=BODY, va="center", ha="right", color=INK)
        for j, n in enumerate([8, 16, 32, 64, 128]):
            t = tiles[(wld, n)]
            xx = x0 + j * (cw + gp)
            col = VIOLET if t["ran"] == "coordinator" else DARK
            if t["gap"] < -0.05:
                ax2.add_patch(Rectangle((xx, yy), cw, ch, fc="white", ec=col, lw=1.0))
                ax2.text(xx + cw / 2, yy + ch / 2, sgn(t["gap"]), fontsize=BODY, va="center", ha="center", color=col,
                         fontweight=EMPH)
            else:
                ax2.add_patch(Rectangle((xx, yy), cw, ch, fc=col, ec="none"))
                ax2.text(xx + cw / 2, yy + ch / 2, "0", fontsize=BODY, va="center", ha="center", color="white")
            if r == 1:
                ax2.text(xx + cw / 2, yy + ch + 0.5, str(n), fontsize=BODY, va="top", ha="center", color=INK)
    ax2.text(x0 - 1.0, ty + 2 * (ch + gp) + 0.5, "Team size (drones)", fontsize=BODY, va="top", ha="right", color=INK)
    cy = ty + 2 * (ch + gp) + 4.2
    if ns.NMI:      # the tile key: which design the adaptive stage ran, and the open tile
        ax2.text(0.0, cy + 1.1, "ran:", fontsize=BODY, va="center", ha="left", color=INK)
        xk = 5.0
        for fc, ec, lab in ((VIOLET, "none", "coordinator"), (DARK, "none", "neighbour-only NatureSwarm")):
            ax2.add_patch(Rectangle((xk, cy), 3.0, 2.2, fc=fc, ec=ec))
            ax2.text(xk + 4.0, cy + 1.1, lab, fontsize=BODY, va="center", ha="left", color=INK)
            xk += 4.0 + 1.0 * len(lab) + 3.5
        ax2.add_patch(Rectangle((0.0, cy + 3.3), 3.0, 2.2, fc="white", ec=VIOLET, lw=0.9))
        ax2.text(4.0, cy + 4.4, "open tile: fell short of the better fixed design", fontsize=BODY, va="center",
                 ha="left", color=INK)
        return ax
    ax2.add_patch(Rectangle((0.0, cy), 3.0, 2.2, fc="white", ec=VIOLET, lw=0.9))
    ax2.text(4.0, cy + 1.1, "open tile: adaptive fell short of the better design", fontsize=BODY, va="center",
             ha="left", color=INK)
    return ax


# ============================================================================= key strip
def key_strip(fig, L, y):
    ax = L.ax(0, y, W, 12.0)
    ax.set_xlim(0, W)
    ax.set_ylim(12.0, 0)
    ax.axis("off")

    def item(x, yy, lab, line=None, mk=None, **mkw):
        if line:
            ax.plot([x, x + 6.0], [yy, yy], **line, clip_on=False)
        if mk:
            ax.plot([x + 3.0], [yy], marker=mk, lw=0, clip_on=False, **mkw)
        ax.text(x + 7.4, yy, lab, fontsize=BODY, va="center", ha="left", color=INK)
        return x + 7.4 + 1.02 * len(disp(lab)) + 4.0

    r1, r2, r3 = 1.8, 5.7, 9.6
    x = 1.5
    x = item(x, r1, "Coordinator", dict(color=VIOLET, lw=1.3), "o", ms=3.0, color=VIOLET, mec="white", mew=0.3)
    x = item(x, r1, "Two-level coordinator", dict(color=LIGHTV, lw=1.3), "o", ms=3.0, color=LIGHTV, mec="white", mew=0.3)
    x = item(x, r1, "Argon's coordinator", dict(color=ARGON, lw=1.0), "*", ms=5.0, color=ARGON, mec="white", mew=0.2)
    x = item(x, r1, "Argon's two-level coordinator", dict(color=ARGON, lw=1.0), "s", ms=3.0, color=ARGON, mec="white",
             mew=0.2)
    x = 1.5
    x = item(x, r2, "Hand-made Mosaic", dict(color=MAG, lw=1.2, ls=(0, (3, 1.6))), "D", ms=3.2, mfc="white", mec=MAG,
             mew=0.9)
    x = item(x, r2, "Neighbour-only Mosaic", dict(color=DARK, lw=1.4), "D", ms=3.2, color=DARK, mec="white", mew=0.3)
    ax.add_patch(Rectangle((x + 1.0, r2 - 1.2), 4.0, 2.4, fc=MAG, ec=VIOLET, lw=0.9, clip_on=False))
    ax.text(x + 7.4, r2, "Adaptive Mosaic", fontsize=BODY, va="center", ha="left", color=INK)
    x = x + 7.4 + 1.02 * len(disp("Adaptive Mosaic")) + 4.0
    x = item(x, r2, "Argon's own neighbour-only Mosaic (open circle: at most 4 calls)", None, "D", ms=3.2,
             mfc=DARK, mec="white", mew=0.3)
    x = 1.5
    x = item(x, r3, "Response-threshold drones", dict(color=TEAL, lw=1.1), "^", ms=3.2, color=TEAL, mec="white", mew=0.3)
    x = item(x, r3, "Bee", dict(color=GOLD, lw=1.1), "s", ms=3.0, color=GOLD, mec="white", mew=0.3)
    x = item(x, r3, "Other local rules", dict(color=GREY, lw=1.0), "o", ms=3.0, color=GREY, mec="white", mew=0.3)
    ax.plot([x + 3.0], [r3], marker="x", ms=2.8, mew=0.8, color=INK2, lw=0)
    x = x + 7.4
    ax.text(x - 4.4 + 4.4, r3, "at most four concurrent calls (design colour)", fontsize=BODY, va="center",
            ha="left", color=INK)


# ============================================================================= build
def build(outdir=None):
    ns.apply()
    plt.rcParams.update({"xtick.labelsize": BODY, "ytick.labelsize": BODY, "legend.fontsize": BODY,
                         "axes.labelsize": BODY})
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))
    L = P.Layout(fig, W, H)
    S, E, B, Hh, Cc = tables()
    cells = hub_cells()
    C = basefail_curves()
    tiles, sw, gain = adaptive_data()

    # ---- row 1
    letter(L, 1, 1, "a")
    title(L, 5, 1.2, "Under each disruption, Mosaic led" if ns.NMI else "Where a hub failed, Mosaic led")
    hub_bars(L.ax(34.0, 7.0, 52.0 if V14 else 38.0, 29.0), Hh, cells)
    XB = 112 if V14 else 90           # second round: b starts the right column, above d and f
    letter(L, XB, 1, "b")
    title(L, XB + 4, 1.2, "A silent base stalled the coordinator")
    d = basefail(L.ax(124.0, 7.0, 30.5, 29.0) if V14 else L.ax(106.0, 7.0, 43.0, 29.0), C)

    # ---- row 2
    Y2 = 44.0
    letter(L, 1, Y2, "c")
    title(L, 5, Y2 + 0.2, "Score change under each disruption" if ns.NMI else "Fragility: change under each disruption")
    tot, bot = fragility(fig, L, S, B, 1.0, Y2 + 5.0)
    X2 = 118.0
    letter(L, X2 - 6, Y2, "d")
    title(L, X2 - 2, Y2 + 0.2, "Waiting cost the coordinators")
    ay = Y2 + 7.0
    aw, ah = 55.0, 60.0
    if V14:
        waiting_v14(L.ax(X2 + 6.0, ay + 2.0, 54.0, 57.0), S, E)
    else:
        axd = L.ax(X2 + 4.0, ay, aw, ah)
        waiting(axd, S, E, L, (X2 + 4.0 + 6.0, ay + ah - 21.6, 46.0, 17.8) if ns.NMI else
                (X2 + 4.0 + 6.0, ay + ah - 23.0, 46.0, 20.0))

    # ---- row 3
    Y3 = Y2 + 5.0 + bot + 1.5
    letter(L, 1, Y3, "e")
    title(L, 5, Y3 + 0.2, "Real time: Argon's coordinator trailed decentralized designs" if ns.NMI else
          "Real time: Argon's coordinator trailed local rules")
    ey = Y3 + 9.0
    tops, bots = [], []
    ew = 32.0 if ns.NMI else 33.0
    if V14:
        realtime_v14([L.ax(x0, ey + 1.0, 36.0, 27.0) for x0 in (15.0, 70.5)], Cc)
        key_row_v14(L, ey + 1.0 + 27.0 + 9.8)
    for k, x0 in (() if V14 else enumerate((15.0, 63.5 if ns.NMI else 66.0))):
        tops.append(L.ax(x0, ey, ew, 8.5))
        bots.append(L.ax(x0, ey + 10.4, ew, 20.0))
    if not V14:
        realtime(tops, bots, Cc)
    letter(L, 112, Y3, "f")
    # round 7 option A (pending the author): NSW_SWITCH=oneway draws the registered study of the switch (Supplementary
    # Note 8) in panel f; E3 then lives in Supplementary Note 19 only
    if ns.NMI and (ROOT / "experiments/nc/e3/summary.json").exists() and not ONEWAY:     # v38: the registered test of the leases
        title(L, 116, Y3 + 0.2, "Leases on missions that change (32 drones)")
        lease_panel_e3(fig, L, 118.0, Y3 + 8.0, 62.0)
    elif ns.NMI:
        title(L, 116, Y3 + 0.2, "Mosaic left the coordinator when contact was lost" if ONEWAY else
              "Adaptive Mosaic switched when contact was lost")
        adaptive_panel_v25(fig, L, sw, gain, 118.0, Y3 + 8.0, 62.0)
    else:
        title(L, 116, Y3 + 0.2, "Adaptive Mosaic: when it switched")
        adaptive_panel(fig, L, sw, tiles, gain, 118.0, Y3 + 8.0, 62.0)
    if not ns.NMI:              # the NMI variant keys panels e and f inside them
        key_strip(fig, L, ey + 10.4 + 20.0 + 10.2)
    if V14:
        ns.polish(fig)
    probs = ns.lint(fig, max_h=190 * ns.MM, max_w=180.5 * ns.MM)
    print("height used (mm):", ey + 10.4 + 20.0 + 10.2 + 12.0)
    import os
    assert not probs or os.environ.get("FIG3_DRAFT"), probs
    ns.save(fig, "nat_v49_fig3_hub_time", outdir=outdir, tight=False)
    print("b: signed number", d, "gain", gain)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    build(a.outdir)
