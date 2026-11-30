"""v49 Fig. 2 of the Nature draft: when nature-inspired rules help and where the coordinator falls behind.

Six panels, 180 mm wide (plan: paper_nature/notes/figure_plan_v49.md, FINAL PANEL SET, Fig. 2). Every plotted value is
a stored value; the first four panels are drawn by the drawing functions of the v38 figure, so no existing value changed.

  a  NatureEnv score of the six original designs, by mission family       experiments/RESULTS_NC.md "## Main grid"
     (v38 Fig. 2a data, scripts/nature_fig_natureenv.py load/panel_a)
  b  the same table-plot for held-out tests with Mosaic (v38 Fig. 2b)      "### Confirmation scores"; shares a's colour scale
  c  rule knockouts (Supplementary Fig. 15a before, nat_v38_sfig_a_small_teams panel a)   "## Mechanism knockouts"
  d  span of control, one facet per model (v38 Fig. 2c, scripts/nature_fig2_span.py gap_panel; Mosaic drawn 4% to the
     right of each size so that it no longer hides the response-threshold line; signed 128-drone gap per facet)
  e  NEW PANEL, stored data: hand-made, neighbour-only and adaptive Mosaic, the coordinator and response-threshold drones
     against team size, Gemini 2.5 Flash-Lite, both span worlds, new seeds 600-602 (6 episodes per point)
     experiments/nc/v41/adaptive_mosaic/episodes through scripts/nc_v41_adaptive.py load();
     the same means are tabulated in RESULTS_NC.md "## P-adaptive-mosaic ... Fraction rescued by condition"
  f  NEW PANEL, stored data: prompt tokens per call against team size (mean of the three smaller models, span study),
     RESULTS_NC.md "Information load" tables read by SP.parse (D["tokens"]), the numbers of the former Fig. 2d text
     (Supplementary Fig. 35a draws the same series for more designs)

  python3 scripts/nature_v49_fig2.py [--outdir dir]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nature_style as ns  # noqa: E402
import nature_picto as P  # noqa: E402
import nature_fig_natureenv as NE  # noqa: E402
import nature_fig2_span as SP  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

V14 = ns.NMI      # second design round of the Nature Machine Intelligence variant (paper_nmi/notes/figure_design_v14.md)
W, H = 180.0, (180.5 if V14 else 190.0)
BODY, TITLE = 5.8, 6.5
RES = ns.ROOT / "experiments/RESULTS_NC.md"
VIOLET = ns.COL["coordinator"]
TEAL = ns.COL["threshold"]
MAG = ns.COL["Mosaic"]
DARK = ns.COL["Mosaic, neighbour-only"]
INK, INK2, INK3 = ns.INK, ns.INK2, ns.INK3
MINUS = "−"
EMPH = "normal" if ns.NMI else "bold"      # in-panel emphasis: none in the Nature Machine Intelligence variant


def sgn(v, d=1):
    return f"{v:+.{d}f}".replace("-", MINUS)


def title(L, x, y, s):
    L.text(x, y, s, size=TITLE, fontweight=ns.TITLE_WEIGHT)


def letter(L, x, y, s):
    L.fig.text(x / L.W, 1 - y / L.H, s, fontsize=8, fontweight="bold", va="top", ha="left", color=INK)


# ----------------------------------------------------------------------------- stored data for e
def adaptive_series():
    """{design: [mean over the 6 episodes at 8, 16, 32, 64, 128 drones]} in percent, Gemini 2.5 Flash-Lite, span worlds"""
    import nc_v41_adaptive as A
    df = A.load()
    d = df[(df.model == A.G25) & df.cond.str.startswith("span")]
    out = {}
    for des, g in d.groupby("design"):
        s = g.groupby("n").score.agg(["mean", "count"])
        assert list(s.index) == SP.SIZES and (s["count"] == 6).all(), (des, s)
        out[des] = [100 * v for v in s["mean"]]
    return out


# ----------------------------------------------------------------------------- panels
def tables(fig, L, org, fam, conf, top=15.0):
    """a and b: table-plots of one colour scale; a is padded with two blank rows so that the rows align with b;
    top (mm) is where the cells start, below the slanted column labels"""
    designs = [("hierarchy", "Coordinator", ns.COL["coordinator"]), ("bee", "Bee", ns.COL["bee"]),
               ("ant", "Ant", None), ("broadcast", "Broadcast", None), ("solitary", "Solitary", None),
               ("flock", "Flock", None)]
    designs = designs[:1] + sorted(designs[1:], key=lambda r: -org[r[0]][0])
    M = [[100 * fam[k][d] for d, _, _ in designs] for k, _ in NE.FAM]
    M.append([100 * org[d][0] for d, _, _ in designs])
    M = np.array(M)
    rows = [n for _, n in NE.FAM] + ["All 24 missions"]
    cw, rh = 7.1, 5.2
    xa = 24.0
    axa = L.ax(xa, top, 6 * cw, 7 * rh)
    Mpad = np.vstack([M, np.full((2, 6), np.nan)])
    NE.heat(axa, Mpad, rows + ["", ""], [n for _, n, _ in designs], [None] * 6, best=False, sep=4)
    for i in range(5):
        j = int(np.nanargmax(M[i]))
        _box(axa, i, j, M[i, j])
    # b: held-out
    cd = [("solitary", "Solitary", None), ("bee", "Bee", ns.COL["bee"]),
          ("board", "Shared board" if ns.NMI else "Board", None),        # v81 (round 37): say what the design is
          ("hierarchy", "Coordinator", ns.COL["coordinator"]), ("roost-v3", "Hand-made\nMosaic", ns.COL["Mosaic"])]
    cd = [r for r in cd if r[0] == "hierarchy"] + sorted([r for r in cd if r[0] != "hierarchy"],
                                                         key=lambda r: -conf["24 standard missions"][r[0]])
    keys = list(NE.FAM) + [("24 standard missions", "All 24 missions"), ("nest-k7-liars", "Lying scouts"),
                           ("trail-block-early", "Trail blocked early")]
    Mb = np.array([[100 * conf[k][d] for d, _, _ in cd] for k, _ in keys])
    xb = xa + 6 * cw + 3.5
    axb = L.ax(xb, top, 5 * cw, 7 * rh)
    NE.heat(axb, Mb, [""] * 7, [n for _, n, _ in cd], [None] * 5, best=False, sep=4)
    for i, nm in ((5, "Lying scouts"), (6, "Trail blocked early")):
        axb.text(-0.62, i, nm, ha="right", va="center", fontsize=BODY, color=INK)
    for i in range(7):
        j = int(np.nanargmax(Mb[i]))
        _box(axb, i, j, Mb[i, j])
    axb.tick_params(axis="y", length=0, labelleft=False)
    for ax in (axa, axb):
        ax.axhline(4.5, color="white", lw=3.0, zorder=4)
        ax.tick_params(axis="x", pad=3.0)
        for t in ax.get_xticklabels():
            t.set_rotation(45 if ax is axb else 35)
            t.set_ha("left")
            t.set_rotation_mode("anchor")
            t.set_linespacing(0.95)
            t.set_va("bottom")
    # one shared colour bar under both blocks
    if V14:      # a short bar in the two empty rows under a, so that a with its scale is as tall as b
        cb = ns.colorbar(fig, axa.images[0], L.rect(xa - 20.0, top + 5 * rh + 2.6, 34.0, 1.4),
                         label="Shared scale for a and b,\nscore (25 to 100)", ticks=[25, 50, 75, 100], size=BODY,
                         orientation="horizontal")
        cb.outline.set_linewidth(0)
        cb.ax.xaxis.label.set_linespacing(1.0)
    else:
        ns.colorbar(fig, axa.images[0], L.rect(xa, top + 7 * rh + 4.0, 6 * cw + 3.5 + 5 * cw, 1.8),
                    label="Shared scale for a and b, score (25 to 100)", ticks=[25, 50, 75, 100], size=BODY,
                    orientation="horizontal")
    for ax, t in ((axa, "Original conditions"), (axb, "New seeds and models")):
        pass
    return xa, xb, 6 * cw, 5 * cw, top


def _box(ax, i, j, v):
    """row-maximum box: dark outer line, white inner line, the same on every cell colour"""
    for ec, lw in (((INK, 0.6),) if V14 else ((INK, 1.2), ("white", 0.5)) if ns.NMI else ((INK, 1.5), ("white", 0.6))):
        ax.add_patch(Rectangle((j - 0.36, i - 0.31), 0.72, 0.62, fill=False, ec=ec, lw=lw, zorder=5))
    for t in ax.texts:
        x_, y_ = t.get_position()
        if abs(x_ - j) < 1e-6 and abs(y_ - i) < 1e-6:
            t.set_fontweight("bold" if V14 else EMPH)


NAT_MODEL = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
             "or/google/gemma-3-12b-it": "Gemma 3 12B", "or/openai/gpt-oss-20b": "gpt-oss 20B",
             "vllm/llama3.1-8b": "Llama 3.1 8B", "vllm/mistral-7b": "Mistral 7B", "vllm/olmo2-7b": "OLMo 2 7B",
             "vllm/qwen3-8b": "Qwen3 8B"}


def by_model(fig, L, x, top, w, h):
    """NMI panel c: NatureEnv score over all 24 missions with each of the eight models, the coordinator against the
    five other designs of panel a (RESULTS_NC.md, "## Main grid", table by model). It carries the statement of the
    text that the coordinator scored highest with each model; the knockouts it replaces were cited nowhere in the
    text and stay in the Supplementary Information."""
    sec = RES.read_text().split("## Main grid (experiments/nc/main)", 1)[1].split("\n## ", 1)[0]
    rows = sec.split("| model | episodes | solitary | bee | ant | flock | hierarchy | broadcast |", 1)[1].split("\n\n", 1)[0]
    T = {}
    for line in rows.strip().split("\n")[1:]:
        c = [s.strip() for s in line.strip("|").split("|")]
        T[NAT_MODEL[c[0]]] = dict(zip(("solitary", "bee", "ant", "flock", "hierarchy", "broadcast"),
                                      (100 * float(v) for v in c[2:])))
    assert len(T) == 8 and all(max(r, key=r.get) == "hierarchy" for r in T.values()), T
    order = sorted(T, key=lambda m: T[m]["hierarchy"])
    ax = L.ax(x, top - 7.0, w, h + 2.0) if V14 else L.ax(x, top, w, h)
    for y, m in enumerate(order):
        r = T[m]
        others = sorted(v for k, v in r.items() if k != "hierarchy")
        if V14:
            ax.plot([44, others[0]], [y, y], color=ns.NEUTRAL2, lw=0.4, zorder=0)
        ax.plot([others[-1], r["hierarchy"]], [y, y], color=VIOLET, lw=0.8, alpha=0.55, zorder=1,
                solid_capstyle="butt")
        ax.plot(others, [y] * 5, ls="none", marker="o", ms=2.8, mfc="white", mec=INK2, mew=0.6, zorder=2)
        ax.plot([r["hierarchy"]], [y], ls="none", marker="o", ms=4.2, color=VIOLET, mec="white", mew=0.4, zorder=3)
    ax.set_yticks(range(8))
    ax.set_yticklabels(order)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.7, 7.7)
    ax.set_xlim(44, 88)
    ax.set_xticks([50, 60, 70, 80])
    ax.set_xlabel("Score, all 24 missions")
    ky = top + h + (4.6 if V14 else 9.5)
    kx = 122.0 if V14 else 118.0
    for i, (lab, kw) in enumerate((("Coordinator", dict(marker="o", ms=4.2, color=VIOLET, mec="white", mew=0.4)),
                                   ("Other five designs", dict(marker="o", ms=2.8, mfc="white", mec=INK2, mew=0.6)))):
        kax = L.ax(kx + 27.0 * i, ky - 1.0, 3.0, 2.0)
        kax.axis("off")
        kax.plot([0.5], [0.5], ls="none", **kw)
        kax.set_xlim(0, 1)
        kax.set_ylim(0, 1)
        L.text(kx + 27.0 * i + 4.0, ky, lab, size=BODY, color=INK, va="center")
    return ax


def knockouts(fig, L, ko, x, top, w, h):
    ax = L.ax(x, top, w, h)
    style = NE.panel_b(ax, ko)
    if ns.NMI:      # one neutral colour: the row labels name the design, so no colour needs a key
        for ln in ax.lines:
            if ln.get_color() in (ns.COL["bee"], ns.COL["ant"], "#8a8a8a"):
                open_ = ln.get_markerfacecolor() == "white"
                ln.set_color(INK2)
                ln.set_markeredgecolor(INK2)
                ln.set_markerfacecolor("white" if open_ else INK2)
    labs = ["Bee: no own inspection", "Bee: ungraded dances", "Bee: no quorum", "Ant: no evaporation",
            "Ant: ungraded marks", "Flock: sees whole colony", "Flock: no own judgement"]
    ax.set_yticklabels(labs)
    for yline in (2.5, 4.5):
        ax.axhline(yline, color=ns.RULE, lw=0.4, zorder=0)
    ax.set_xlabel("Knockout minus intact (points)")
    ax.text(-16.5, -0.95, "worse than intact", fontsize=BODY, color=INK2, ha="left", va="bottom")
    ax.text(24.5, -0.95, "better", fontsize=BODY, color=INK2, ha="right", va="bottom")
    ax.set_xlim(-17, 25)
    # one key under the panel: mission sets (marker); colour = design in the row label
    ky = top + h + 9.5
    xs = 117.0
    for f, txt, dx in (("all", "All 24 missions", 0), ("migrate", "Migration", 22), ("nest", "Nest site", 38)):
        mk, filled, _ = style[f]
        kx = L.ax(xs + dx, ky, 2.6, 2.6)
        kx.axis("off")
        kx.plot([0.5], [0.5], marker=mk, ms=3.0, color=INK2, mfc=INK2 if filled else "white", mec=INK2, lw=0)
        kx.set_xlim(0, 1)
        kx.set_ylim(0, 1)
        L.text(xs + dx + 3.4, ky + 0.2, txt, size=BODY)
    return ax


def span_facets(fig, L, D, x0, top, w, gap, h):
    axes = []
    for k, mo in enumerate(ns.MODEL_ORDER):
        ax = L.ax(x0 + k * (w + gap), top, w, h)
        d128 = SP.gap_panel(ax, D, mo, k == 0)
        axes.append(ax)
        # title: model in bold, the crossover line (kept wording) in grey
        t = ax.get_title(loc="left")
        l1, l2 = t.split("\n")
        if ns.NMI:      # v58: the crossover line ran into the next facet's title; two lines in every facet
            l2 = l2.replace("crossover with response-threshold drones: ", "crossover with response-\nthreshold drones: ")
            l2 = l2 if "\n" in l2 else l2 + "\n "
        ax.set_title(l1, fontsize=6.3, fontweight=EMPH, loc="left", pad=16.0 if ns.NMI else 10.5, color=INK)
        ax.text(0.0, 1.03, l2, transform=ax.transAxes, fontsize=BODY, color=INK2, va="bottom", ha="left", linespacing=1.05)
        for tx in list(ax.texts):
            if tx.get_text().startswith("coordinator minus"):
                tx.remove()
        v = d128[0]
        col = VIOLET if v > 0 else TEAL
        if ns.NMI:      # one plain line per facet; the first says what the number is
            for c_ in list(ax.collections):          # no shading between the curves
                c_.remove()
            ax.text(0.04, 0.03, ("coordinator minus\nresponse-threshold drones:\n" if k == 0 else "") + sgn(v) + " points at 128 drones",
                    transform=ax.transAxes, fontsize=BODY, color=INK2, va="bottom", ha="left", zorder=9,
                    linespacing=1.1)
        else:
            ax.text(0.04, 0.17, sgn(v), transform=ax.transAxes, fontsize=7.0, fontweight="bold", color=col, va="bottom",
                    ha="left", zorder=9, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
            ax.text(0.04, 0.03, "percentage points, coordinator\nminus drones at 128 drones" if k == 0 else "\nat 128 drones", transform=ax.transAxes, fontsize=BODY, color=INK2,
                    va="bottom", ha="left", zorder=9, linespacing=1.1)
        # Mosaic drawn a little to the right of each size so that it does not hide the response-threshold line
        for ln in ax.lines:
            if ln.get_color() == DARK:
                ln.set_xdata(np.asarray(ln.get_xdata(), float) * 1.045)
        for ln in ax.lines:                      # one round marker for every model's coordinator and matched control
            if ln.get_marker() in ("v", "s", "*"):
                ln.set_marker("o")
                ln.set_markersize(3.4)
        for ln in ax.lines:                      # episodes: small solid semi-transparent dots (print legibility)
            if ln.get_marker() == "o" and ln.get_markersize() < 2:
                ln.set_markerfacecolor(ln.get_markeredgecolor())
                ln.set_markersize(1.5 if ns.NMI else 1.9)
                ln.set_alpha(0.5 if V14 else 0.38 if ns.NMI else 0.55)
                ln.set_gid("episode")
        if ns.NMI:                               # thinner lines and smaller markers, so that close curves separate
            for ln in ax.lines:
                if ln.get_gid() == "episode":
                    continue
                if ln.get_linewidth() > 0:
                    ln.set_linewidth(0.8 * ln.get_linewidth())
                if ln.get_marker() not in (None, "None", "", " "):
                    ln.set_markersize(0.82 * ln.get_markersize())
        if mo == SP.ARGON:
            ax.text(16, 28, "no run at 16", fontsize=BODY, color=INK2, ha="center", va="bottom")
            ax.annotate("dotted: decentralized teams\nof the three smaller models" if ns.NMI else "dotted: drones of the\nthree smaller models", xy=(40, 79.5), xytext=(0.05, 0.58),
                        textcoords="axes fraction", fontsize=BODY, color=INK2 if ns.NMI else TEAL, ha="left", va="top",
                        linespacing=1.1, arrowprops=dict(arrowstyle="-", color=INK3 if ns.NMI else TEAL, lw=0.5,
                                                         shrinkA=1, shrinkB=1))
        if k == 0:
            ax.set_ylabel("Victims rescued (%)")
        ax.set_xlabel("")
    L.text(x0 + 2 * w + 1.5 * gap, top + h + 6.0, "Team size (drones)", size=TITLE, ha="center")
    return axes


NSW_V52 = False      # set by scripts/nature_v44_fig_natureswarm.py (round 12, F-2): see stages and to_1024


def stages(ax, S):
    xs = SP.SIZES
    ax.set_xscale("log", base=2)
    # coordinator and response-threshold drones as thin references
    q = 0.8 if ns.NMI else 1.0      # the NMI variant draws thinner lines and smaller markers
    ax.plot(xs, S["hierarchy"], color=VIOLET, lw=1.1 * q, marker="o", ms=3.0 * q, mec="white", mew=0.4, zorder=3)
    ax.plot(xs, S["threshold2-v2"], color=TEAL, lw=1.1 * q, marker="^", ms=3.2 * q, mec="white", mew=0.4, zorder=3)
    ax.plot(xs, S["roost-v1"], color=MAG, lw=1.0 * q, ls=(0, (3, 1.6)), marker="D", ms=3.4 * q, mfc="white", mec=MAG,
            mew=0.8, zorder=4)
    # adaptive: magenta diamond with a violet outline, drawn larger and below neighbour-only Mosaic, so both show
    if NSW_V52:      # the panel's subject as a wide pale band under the other lines (its outlined diamonds lay under
        ax.plot(xs, S["adaptive"], color=MAG, lw=5.2, alpha=0.26, solid_capstyle="round", solid_joinstyle="round",
                zorder=2)                                    # the markers of the design it ran as, and could not be seen)
    else:
        ax.plot(xs, S["adaptive"], color=MAG, lw=1.0 * q, zorder=4.5)
        ax.plot(xs, S["adaptive"], lw=0, marker="D", ms=4.4 if ns.NMI else 5.0, mfc=MAG, mec=VIOLET,
                mew=0.8 if ns.NMI else 1.1, zorder=5)
    ax.plot(xs, S["con-f10"], color=DARK, lw=1.1 if ns.NMI else 1.5, marker="D", ms=2.4 if ns.NMI else 3.3, mec=DARK,
            mew=0.6, zorder=6)
    ns.log2_axis(ax, xs, lim=(6.6, 150))
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.text(7.2, 8.0, "Gemini 2.5 Flash-Lite, new seeds", fontsize=BODY, color=INK2, va="top", ha="left")
    ax.set_xlabel("Team size (drones)")
    ax.set_ylabel("Victims rescued (%)")
    # signed number: adaptive minus coordinator at 128 drones
    a, c = S["adaptive"][-1], S["hierarchy"][-1]
    XARR = 113 if V14 else 123      # second round: clear of the markers at 128 drones
    ax.annotate("", (XARR, a - 1.8), (XARR, c + 1.8), arrowprops=dict(arrowstyle="-|>", color=INK2 if ns.NMI else MAG,
                                                                    lw=0.6 if ns.NMI else 0.9, mutation_scale=6,
                                                                    shrinkA=0, shrinkB=0), zorder=7)
    if ns.NMI:
        ax.text(109 if V14 else 117, 24.0, sgn(a - c) + (" points over the\ncoordinator at 128 drones" if ns.NMI else " points, adaptive minus\ncoordinator at 128 drones"), fontsize=BODY, ha="right",
                va="center", color=INK2, linespacing=1.1)
    else:
        ax.text(117, 31.0, sgn(a - c), fontsize=7.0, ha="right", va="center", color=MAG, fontweight="bold")
        ax.text(117, 20.0, "percentage points, adaptive\nminus coordinator at 128 drones", fontsize=BODY, ha="right", va="center", color=INK2,
                linespacing=1.1)
    # direct labels at the right
    # v16: the label says which marker is the adaptive design (its outlined diamonds sit under the other designs' markers)
    ends = [(S["adaptive"][-1], ("Adaptive Mosaic (outlined)\n(wide band)" if NSW_V52 else "Adaptive Mosaic (outlined)") if V14 else "Adaptive Mosaic", MAG, True),
            (S["con-f10"][-1], "Neighbour-only Mosaic", DARK, False),
            (S["threshold2-v2"][-1], "Response-threshold drones", TEAL, False),
            (S["roost-v1"][-1], "Hand-made Mosaic", MAG, False), (S["hierarchy"][-1], "Coordinator", VIOLET, False)]
    ys = ns.spread([e[0] for e in ends], 8.5, lo=40, hi=97)
    if V14 and NSW_V52:      # more room between the labels, and the band's label first
        ns.end_labels(ax, 131, [(e[0] + (0.6 if k == 0 else 0.0), e[1]) for k, e in enumerate(ends)], 143, 8.3, lo=38,
                      hi=99, size=BODY)
    elif V14:
        ns.end_labels(ax, 131, [(e[0], e[1]) for e in ends], 143, 7.6, lo=38, hi=97, size=BODY)
    for (y, lab, col, bold), yl in (() if V14 else zip(ends, ys)):
        l1, _, l2 = lab.partition("\n")
        ax.annotate(l1, (140, yl + (1.6 if l2 else 0)), fontsize=BODY, ha="left", va="center", color=INK,
                    fontweight="bold" if bold and not ns.NMI else "normal", annotation_clip=False)
        if l2:
            ax.annotate(l2, (140, yl - 2.4), fontsize=BODY, ha="left", va="center", color=INK2, annotation_clip=False)
        ax.plot([130, 138], [y, yl], color=INK3, lw=0.4, clip_on=False, zorder=2)


def tokens(ax, D):
    xs = SP.SIZES
    ms = "mean of the three cheap models"
    series = [("Coordinator", "raw-report coordinator", VIOLET, "o", "-", True, 1.3),
              ("Response-threshold drones", "threshold drones", TEAL, "^", "-", True, 1.1),
              ("Hand-made Mosaic", "Mosaic, whole-network relay", MAG, "D", (0, (3, 1.6)), False, 1.0),
              ("Neighbour-only Mosaic", "Mosaic, neighbour-only relay", DARK, "D", "-", True, 1.5)]
    ends = []
    for lab, key, col, mk, ls, filled, lw in series:
        v = D["tokens"][(key, ms)]
        ax.plot(xs, v, color=col, lw=0.8 * lw if ns.NMI else lw, ls=ls, marker=mk, ms=2.8 if ns.NMI else 3.3,
                mfc=col if filled else "white", mec=col if not filled else "white",
                mew=0.8 if not filled else 0.4, zorder=4)
        ends.append((v[-1], lab, col, v[-1]))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ns.log2_axis(ax, xs, lim=(6.6, 150))
    ax.set_ylim(800, 18000)
    ax.set_yticks([1000, 3000, 10000])
    ax.set_yticklabels(["1k", "3k", "10k"])
    ax.minorticks_off()
    ax.set_xlabel("Team size (drones)")
    ax.set_ylabel("Prompt tokens per call")
    if not ns.NMI:      # the NMI variant writes this note under the panel title (build), where it does not meet the labels
        ax.text(7.2, 16500, "mean of three smaller\nmodels; log scale", fontsize=BODY, color=INK2, va="top", ha="left", linespacing=1.1)
    ax.set_yticks([2000, 5000, 15000], minor=True)
    ax.tick_params(axis="y", which="minor", length=1.4)
    ys = np.exp(ns.spread([np.log(e[0]) for e in ends], 0.52, lo=np.log(850), hi=np.log(16000)))
    if V14:
        ns.end_labels(ax, 131, [(e[0], f"{e[1]}\n{e[3]:,.0f}") for e in ends], 143, 0.118, lo=950, hi=15000,
                      size=BODY, log=True, linespacing=1.02)
    for (y, lab, col, v), yl in (() if V14 else zip(ends, ys)):
        ax.annotate(f"{lab}\n{v:,.0f}", (140, yl), fontsize=BODY, ha="left", va="center", color=INK, linespacing=1.05,
                    annotation_clip=False)
        ax.plot([130, 138], [y, yl], color=INK3, lw=0.4, clip_on=False, zorder=2)


def frontier_span_rates():
    """Fraction rescued with 128 to 1,024 drones in the frontier-span study (RESULTS_NC.md, "## Where a frontier
    centre's span ends", "### Fraction rescued by team size"): {design: {world: [128, 256, 512, 1,024]}} in percent."""
    import re
    sec = RES.read_text().split("## Where a frontier centre's span ends (pre-registered)", 1)[1]
    sec = sec.split("### Fraction rescued by team size", 1)[1].split("\n### ", 1)[0]
    rows = {"coordinator": "Argon coordinator (this study, Gemini API)", "threshold": "threshold2, Gemini 2.5 Flash-Lite",
            "mosaic": "Mosaic (contact, fade 10), Gemini 2.5 Flash-Lite"}
    out = {k: {} for k in rows}
    for world in ("Simple world", "Complex world"):
        block = sec.split(f"**{world}**", 1)[1].split("**Complex world**", 1)[0]
        for k, name in rows.items():
            line = next(x for x in block.splitlines() if x.startswith(f"| {name} |"))
            cells = [c.strip() for c in line.strip("|").split("|")][1:]
            vals = [float(re.match(r"([\d.]+)", c).group(1)) for c in cells[3:7]]         # 128, 256, 512, 1,024
            out[k][world.split()[0].lower()] = [100 * v for v in vals]
    return out


def frontier_span_prices():
    """List price of an episode (US$) with 128 to 1,024 drones in the frontier-span study (RESULTS_NC.md, "### Tokens,
    cost and spend (secondary S5)", main stage; US$2 / US$10 per million tokens for Gemini 4 Argon, US$0.10 / US$0.40
    for Gemini 2.5 Flash-Lite): {design: {world: {N: price}}}."""
    sec = RES.read_text().split("## Where a frontier centre's span ends (pre-registered)", 1)[1]
    sec = sec.split("### Tokens, cost and spend (secondary S5)", 1)[1].split("Engineering calls", 1)[0]
    arm = {"A": "coordinator", "Mc": "mosaic", "T": "threshold"}
    out = {k: {"simple": {}, "complex": {}} for k in arm.values()}
    for line in sec.splitlines():
        c = [x.strip() for x in line.strip("|").split("|")]
        if len(c) > 8 and c[0] == "main" and c[1] in arm and c[3].isdigit() and int(c[3]) >= 128:
            out[arm[c[1]]][c[2]][int(c[3])] = float(c[8])
    return out


BOARD_COL = "#5E7088"      # round 39: the message board (the slate of its Fig. 1b tile)


def board_1024():
    """Round 39: Gemini 2.5 Flash-Lite's message board with 128 to 1,024 drones (experiments/nc/r39_board/summary.json,
    scripts/r39_board_analyze.py): {"rate": {world: {N: %}}, "price": {world: {N: US$}}}, or None before the runs."""
    import json
    p = ns.ROOT / "experiments/nc/r39_board/summary.json"
    if not p.exists():
        return None
    S = json.loads(p.read_text())["rescue"]
    out = {"rate": {"simple": {}, "complex": {}}, "price": {"simple": {}, "complex": {}}}
    for n in (128, 256, 512, 1024):
        cell = S["scale"].get(f"gemini-2.5-flash-lite|{n}|board") if n == 128 else S["large"].get(f"gemini-2.5-flash-lite|{n}|board")
        for w in ("simple", "complex"):
            v = [e for k, e in (cell or {}).items() if k.startswith(w)]
            if v:
                out["rate"][w][n] = float(np.mean([e["score"] for e in v]))
                out["price"][w][n] = float(np.mean([e["usd"] for e in v]))
    if any(len(out["rate"][w]) < 4 for w in out["rate"]):
        return None
    return out


def to_1024(fig, L, x, y, w, h, key=None, top_share=0.48, gap=None, key_pitch=2.6):
    """NMI variant, panel g: the frontier model's coordinator and the smaller model's local designs from 128 to 1,024
    drones (mean of the simple and the complex world; stored values, no new run). Top: victims rescued; bottom: list
    price of an episode.

    Round 41 (a co-author: the two plots of Fig. 2f were too small to read): with key=(kx, ky, kw) in mm the
    key is drawn in four rows from (kx, ky), the heading of the smaller model's designs on its own row and its first and
    third designs side by side, and the two plots share the whole of y to y + h (top_share of it for the upper plot).
    Round 41 (second pass): the rows of the key key_pitch mm apart (2.0 before, where they nearly touched); the caller
    aligns the y labels of the two plots after nature_style.polish (fig.align_ylabels does nothing for axes placed by
    position). Without key, the layout is the one before round 41."""
    R = frontier_span_rates()
    C = frontier_span_prices()
    assert [round(v, 1) for v in R["coordinator"]["complex"]] == [76.4, 75.8, 73.3, 73.3], R
    assert round(R["mosaic"]["complex"][-1], 1) == 69.7, R
    assert C["coordinator"]["complex"][1024] == 7.277 and C["mosaic"]["complex"][1024] == 1.718, C
    xs = [128, 256, 512, 1024]
    spec = [("coordinator", ns.MODEL_RAMP[SP.ARGON], "*", 4.6, "Argon's coordinator"),
            ("mosaic", DARK, "D", 2.6, "neighbour-only NatureSwarm"),
            ("threshold", TEAL, "^", 2.8, "response-threshold drones")]
    B = board_1024()
    if key is None:
        h_top, gap = (12.0 if V14 else 12.5), 2.6
        k0 = 9.4 if V14 else 8.0           # second round: the key clears the upper axis and its label
        if B is not None:
            k0 += 2.0                      # round 39: one more key row, the message board
        h_bot = h - k0 - h_top - gap
    else:                                  # round 41: the key stands above the plots, outside h
        k0 = 0.0
        gap = 3.0 if gap is None else gap
        h_top = round((h - gap) * top_share, 2)
        h_bot = h - h_top - gap
    ax = L.ax(x, y + k0, w, h_top)
    bx = L.ax(x, y + k0 + h_top + gap, w, h_bot)
    for k, col, mk, ms, _ in spec:
        v = [(a + b) / 2 for a, b in zip(R[k]["simple"], R[k]["complex"])]
        ax.plot(xs, v, color=col, lw=0.9, marker=mk, ms=ms, mec="white", mew=0.3, zorder=4 if k == "coordinator" else 3)
        nn = [n for n in xs if n in C[k]["simple"] and n in C[k]["complex"]]
        pr = [(C[k]["simple"][n] + C[k]["complex"][n]) / 2 for n in nn]
        bx.plot(nn, pr, color=col, lw=0.9, marker=mk, ms=ms, mec="white", mew=0.3, zorder=4 if k == "coordinator" else 3)
    if B is not None:        # round 39: the message board, rescues and price of an episode
        v = [(B["rate"]["simple"][n] + B["rate"]["complex"][n]) / 2 for n in xs]
        ax.plot(xs, v, color=BOARD_COL, lw=0.9, marker="s", ms=2.4, mec="white", mew=0.3, zorder=3)
        pr = [(B["price"]["simple"][n] + B["price"]["complex"][n]) / 2 for n in xs]
        bx.plot(xs, pr, color=BOARD_COL, lw=0.9, marker="s", ms=2.4, mec="white", mew=0.3, zorder=3)
    for a in (ax, bx):
        ns.log2_axis(a, xs, labels=["128", "256", "512", "1,024"], lim=(105, 1250))
    ax.set_xticklabels([])
    ax.set_ylim(60, 96)
    ax.set_yticks([60, 75, 90])
    ax.set_ylabel("Rescued (%)", labelpad=1.5)
    bx.set_yscale("log")
    bx.set_ylim(0.15, 12 if B is None else 80)
    bx.set_yticks([0.3, 1, 3, 10] + ([] if B is None else [30]))
    bx.set_yticklabels(["0.3", "1", "3", "10"] + ([] if B is None else ["30"]))
    bx.minorticks_off()
    bx.set_ylabel("US$ per episode\n(log scale)" if NSW_V52 else "US$ per\nepisode", labelpad=1.5, linespacing=1.0)
    if NSW_V52:      # the two prices the text compares, at the ends of their lines
        ends_ = [("coordinator", None), ("mosaic", None)] + ([("board", None)] if B is not None else [])
        for k, dy in ends_:
            pv = ((B["price"]["simple"][1024] + B["price"]["complex"][1024]) / 2 if k == "board"
                  else (C[k]["simple"][1024] + C[k]["complex"][1024]) / 2)
            bx.annotate(f"{pv:.2f}", (1024, pv), xytext=(3.4, 0.8), textcoords="offset points", fontsize=BODY,
                        ha="left", va="center", color=INK, annotation_clip=False)      # beside the axes (the caller
            # leaves 4.5 mm at the right: inside the axes a number lay on the lines)
    bx.set_xlabel("Team size (drones)")
    if key is not None:                    # round 41: the key in four rows (the caller aligns the two y labels)
        _key_r41(L, key, spec, B, pitch=key_pitch)
        return ax
    # key above the axes: the frontier coordinator, then the smaller model's two local designs
    kx = L.ax(x - 12.5, y - 0.6, w + 12.5, 8.0 if B is None else 10.0)
    kx.set_xlim(0, w + 12.5)
    kx.set_ylim(8.0, 0)
    kx.axis("off")
    rows = ([(spec[0], 0.6), (None, 2.8), (spec[1], 4.8), (spec[2], 6.8)] if V14 else
            [(spec[0], 1.0), (None, 3.2), (spec[1], 5.2), (spec[2], 7.2)])
    if B is not None:        # round 39
        rows.append((("board", BOARD_COL, "s", 2.4, "message board"), rows[-1][1] + 2.0))
        kx.set_ylim(10.0, 0)
    for item, yy in rows:
        if item is None:
            kx.text(0.0, yy, "Gemini 2.5 Flash-Lite's:", fontsize=BODY, va="center", ha="left", color=INK2)
            continue
        _, col, mk, ms, lab = item
        kx.plot([0.2, 3.4], [yy, yy], color=col, lw=0.9, clip_on=False)
        kx.plot([1.8], [yy], marker=mk, ms=ms, color=col, mec="white", mew=0.3, lw=0, clip_on=False)
        kx.text(4.4, yy, lab, fontsize=BODY, va="center", ha="left", color=INK)
    return ax


def _key_r41(L, key, spec, B, pitch=2.6):
    """round 41: the key of to_1024 in four rows: Argon's coordinator; the heading of the smaller model's designs;
    NatureSwarm and the message board side by side; response-threshold drones. Same marks and words as before. Round 41
    (second pass): the rows stand pitch mm apart (2.0 before) and the first row's centre is half a pitch below ky."""
    kx0, ky0, kw = key
    kh = 4 * pitch
    kx = L.ax(kx0, ky0, kw, kh)
    kx.set_xlim(0, kw)
    kx.set_ylim(kh, 0)
    kx.axis("off")
    c2 = 21.0                              # second column: clears "NatureSwarm" and its line
    items = [(spec[0], 0.0, 1), (None, 0.0, 2), (spec[1], 0.0, 3), (spec[2], 0.0, 4)]
    if B is not None:
        items.append((("board", BOARD_COL, "s", 2.4, "message board"), c2, 3))
    for item, xx, row in items:
        yy = pitch * (row - 0.5)
        if item is None:
            kx.text(xx, yy, "Gemini 2.5 Flash-Lite's:", fontsize=BODY, va="center", ha="left", color=INK2)
            continue
        _, col, mk, ms, lab = item
        kx.plot([xx + 0.2, xx + 3.4], [yy, yy], color=col, lw=0.9, clip_on=False)
        kx.plot([xx + 1.8], [yy], marker=mk, ms=ms, color=col, mec="white", mew=0.3, lw=0, clip_on=False)
        kx.text(xx + 4.4, yy, lab, fontsize=BODY, va="center", ha="left", color=INK)
    return kx


def key_strip(fig, L, y):
    """one key for d, e and f: eight symbol classes in two rows"""
    ax = L.ax(0, y, W, 9.0)
    ax.set_xlim(0, W)
    ax.set_ylim(9.0, 0)
    ax.axis("off")
    items = [
        ("Coordinator (shade: model)", dict(color=VIOLET, marker="o", ms=3.0, lw=1.2), 1.5, 2.2),
        ("Matched control", dict(color=VIOLET, marker="o", ms=3.0, mfc="white", mew=0.8, lw=1.0, ls=(0, (2.5, 1.3))), 44, 2.2),
        ("Response-threshold drones", dict(color=TEAL, marker="^", ms=3.2, lw=1.1), 76, 2.2),
        ("Neighbour-only Mosaic", dict(color=DARK, marker="D", ms=3.2, lw=1.5), 1.5, 6.4),
    ]
    if V14:      # one row, thinner samples
        items = [("Coordinator (shade: model)", dict(color=VIOLET, marker="o", ms=2.6, lw=1.0), 16.0, 2.2),
                 ("Coordinator episodes", None, 54.0, 2.2),
                 ("Matched control", dict(color=VIOLET, marker="o", ms=2.6, mfc="white", mew=0.7, lw=0.8,
                                          ls=(0, (2.5, 1.3))), 82.0, 2.2),
                 ("Response-threshold drones", dict(color=TEAL, marker="^", ms=2.7, lw=0.9), 108.0, 2.2),
                 ("Neighbour-only Mosaic", dict(color=DARK, marker="D", ms=2.7, lw=1.1), 143.5, 2.2)]
        for lab, sty, x, yy in items:
            if sty is None:
                ax.plot([x + 2.6], [yy], marker="o", ms=1.5, color=VIOLET, alpha=0.5, lw=0)
            else:
                ax.plot([x, x + 5.2], [yy, yy], **{k: v for k, v in sty.items() if k[0] != "m"}, clip_on=False)
                ax.plot([x + 2.6], [yy], lw=0, **{k: v for k, v in sty.items() if k[0] == "m" or k == "color"},
                        clip_on=False)
            ax.text(x + 6.4, yy, lab, fontsize=BODY, va="center", ha="left", color=INK)
        return
    for lab, sty, x, yy in items:
        ax.plot([x, x + 6.5], [yy, yy], **{k: v for k, v in sty.items() if k[0] != "m"}, clip_on=False)
        ax.plot([x + 3.25], [yy], lw=0, **{k: v for k, v in sty.items() if k[0] == "m" or k == "color"}, clip_on=False)
        ax.text(x + 8.2, yy, lab, fontsize=BODY, va="center", ha="left", color=INK)
    ax.plot([44 + 3.25], [6.4], marker="o", ms=1.9, color=VIOLET, alpha=0.55, lw=0)
    ax.text(44 + 8.2, 6.4, "Coordinator episodes", fontsize=BODY, va="center", ha="left", color=INK)
    # shading: the two tints of d
    for x, tint, lab in (() if ns.NMI else
                         ((76, ns.TINT["centre"], "Coordinator ahead"), (110, ns.TINT["local"], "Drones ahead"))):
        ax.add_patch(Rectangle((x, 5.0), 6.0, 2.8, fc=tint, ec=ns.RULE, lw=0.4))
        ax.text(x + 8.2, 6.4, lab, fontsize=BODY, va="center", ha="left", color=INK)


def build(outdir=None):
    ns.apply()
    plt.rcParams.update({"xtick.labelsize": BODY, "ytick.labelsize": BODY, "legend.fontsize": BODY,
                         "axes.labelsize": TITLE})
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))
    L = P.Layout(fig, W, H)
    org, fam, ko, conf = NE.load()
    if V14:
        NE.CMAP = ns.seq_cmap()       # a light ramp: every numeral is dark, the tables stop dominating the page
    D = SP.parse(RES.read_text())
    NE.SORT_COLUMNS = True
    SP.ARGON_MOSAIC_LS = "-"
    SP.MATCHED = True
    SP.COMP_THRESHOLD = True
    SP.GAP_TEXT = "coordinator minus drones,\n128 drones: {:+.1f}"
    SP.MOSAIC_ALL = True
    SP.ARGON_COMP_LS = (0, (1.2, 1.2))
    assert all(D["led_by_model"].values()) and "of the three cheap models" in D["argon_comp"]

    # ---- row 1: a, b tables; c knockouts
    letter(L, 1, 1, "a")
    title(L, 5, 1.2, "Small teams: coordinator led")
    xa, xb, wa, wb, top = tables(fig, L, org, fam, conf)
    letter(L, xb - 3.5, 1, "b")
    title(L, xb, 1.2, "Held-out: Mosaic closed the gap")
    cx = 143.0
    letter(L, 116, 1, "c")
    if ns.NMI:      # a panel has to carry a statement of the text (author, 13 November 2026)
        title(L, 120, 1.2, "The coordinator led with every model")
        by_model(fig, L, cx + 3.0, top, 180 - cx - 4.0, 7 * 5.2)
    else:
        title(L, 120, 1.2, "Each rule mattered somewhere")
        knockouts(fig, L, ko, cx + 3.0, top, 180 - cx - 4.0, 7 * 5.2)

    # ---- row 2: d hero
    Y = 58.5 if V14 else 65.0
    letter(L, 1, Y, "d")
    title(L, 5, Y + 0.2, "Smaller models' coordinators fell behind as teams grew" if ns.NMI else
          "Coordinators fell behind as teams grew")
    span_facets(fig, L, D, 16.0, Y + 11.5, 37.5, 4.6, 42.0)
    Y2 = Y + 11.5 + 42.0 + 9.5
    key_strip(fig, L, Y2)

    # ---- row 3: e, f
    Y3 = Y2 + (8.0 if V14 else 11.0)
    S = adaptive_series()
    letter(L, 1, Y3, "e")
    title(L, 5, Y3 + 0.2, "Adaptive Mosaic tracked the better design")
    if ns.NMI:      # three panels in the row: e and f narrower, g shows the teams of 128 to 1,024 drones
        stages(L.ax(16.0, Y3 + 9.0, 33.0 if V14 else 36.0, 33.0), S)
        XF = 79 if V14 else 81
        letter(L, XF, Y3, "f")
        title(L, XF + 4, Y3 + 0.2, "Coordinator prompts grew")
        L.text(XF + 4.0, Y3 + 3.5, "mean of three smaller models; log scale", size=BODY, color=INK2)
        tokens(L.ax(93.0, Y3 + 9.0, 20.0, 33.0) if V14 else L.ax(96.0, Y3 + 9.0, 22.0, 33.0), D)
        XG = 143 if V14 else 147
        letter(L, XG, Y3, "g")
        title(L, XG + 4, Y3 + 0.2, "Up to 1,024 drones")
        if V14:
            to_1024(fig, L, 156.0, Y3 + 4.6, 23.0, 37.4)
        else:
            to_1024(fig, L, 160.0, Y3 + 4.6, 19.0, 37.4)
    else:
        stages(L.ax(16.0, Y3 + 9.0, 64.0, 33.0), S)
        letter(L, 104, Y3, "f")
        title(L, 108, Y3 + 0.2, "Coordinator calls grew with team size")
        tokens(L.ax(119.0, Y3 + 9.0, 30.0, 33.0), D)
    if V14:
        ns.polish(fig)
    probs = ns.lint(fig, max_h=190 * ns.MM, max_w=180.5 * ns.MM)
    import os
    assert not probs or os.environ.get("FIG_DRAFT"), probs
    ns.save(fig, "nat_v49_fig2_teams", outdir=outdir, tight=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    build(a.outdir)
