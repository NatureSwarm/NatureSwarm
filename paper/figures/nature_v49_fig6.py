"""v49 Fig. 6 of the Nature draft: selection on whole teams abandoned smaller models' coordinators.

Six panels, 180 x 190 mm (plan: paper_nature/notes/figure_plan_v49.md, FINAL PANEL SET and Section 7, Fig. 6). Every
plotted value is a stored value read from experiments/RESULTS_NC.md by the parsers of the v38 figure; no value of an
existing panel changed.

  a  the search loop (v38 Fig. 6a / Supplementary Fig. 27a, nature_fig6_team_selection.population): the 64-drone line 0
     at generation 0 and 1
  b  genomes by generation in seven lines (v38 Fig. 6a, nature_fig6_team_selection.parse); the black coordinator-share
     line is replaced by the start and final coordinator share written above each chart
  c  frontier model with 16 drones (v38 Fig. 6a right, nature_fig6_team_selection.parse_frontier), now in percent, the
     unit of b
  d  line winners minus the coordinator (v38 Fig. 6b, same data) as dots and intervals with the values in a right-hand
     column; the five new lines of truncation evolution and of random search (search-power study) under each row
  e  relay ladder with 64 drones (v38 Fig. 6c): rescue with 95% interval, tokens per call as a dot column
  f  NEW view of stored data: final gene frequency under four levels of selection in four worlds (v38 Fig. 6d data,
     nature_fig7_levels.gene_studies; Supplementary Fig. 28a life cycles as pictograms), dots, runs and bootstrap
     intervals of the mean (10,000 resamples, fixed seed, as v38)

  python3 scripts/nature_v49_fig6.py [--outdir dir]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
sys.path.insert(0, str(package_root()))
import nature_style as ns  # noqa: E402
import nature_picto as P  # noqa: E402
import nature_fig6_team_selection as TS  # noqa: E402
import nature_fig7_levels as LV  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

W, H = 180.0, (172.0 if ns.NMI else 190.0)
EMPH = "normal" if ns.NMI else "bold"      # in-panel emphasis: none in the Nature Machine Intelligence variant
BODY, TITLE = 5.8, 6.5
V14 = ns.NMI      # second design round of the Nature Machine Intelligence variant
BANDC = "#f5f6f8" if V14 else "#f6f6f6"      # row bands: the cool neutral of the main figures
INK, INK2, INK3 = ns.INK, ns.INK2, ns.INK3
VIOLET = ns.COL["coordinator"]
MOS = ns.COL["Mosaic"]
NB = ns.COL["Mosaic, neighbour-only"]
EVO = ns.COL["evolved"]
OTHER = "#CFCFCF"
ARGON = ns.MODEL_RAMP[TS.ARGON]
MINUS = "−"
BAND = ns.TINT["neutral"]


def sgn(v, d=1):
    return f"{v:+.{d}f}".replace("-", MINUS)


def letter(L, x, y, s):
    L.fig.text(x / L.W, 1 - y / L.H, s, fontsize=8, fontweight="bold", va="top", ha="left", color=INK)


def title(L, x, y, s):
    L.text(x, y, s, size=TITLE, fontweight=ns.TITLE_WEIGHT)


def band(L, y, h, s):
    ax = L.ax(0, y, W, h)
    ax.set_xlim(0, W)
    ax.set_ylim(h, 0)
    ax.axis("off")
    ax.plot([0, W], [h - 0.4, h - 0.4], color=ns.RULE, lw=0.5, clip_on=False)
    ax.text(0.2, h - 1.3, s.upper(), fontsize=5.5, fontweight="bold", va="bottom", ha="left", color=INK2)


def diamond(ax, x, y, c, hatch=False, s=30, z=5, open_=False):
    """stage markers of Mosaic: hand-made open, neighbour-only filled, evolved winner hatched (same hue)"""
    if open_:
        ax.scatter([x], [y], marker="D", s=s, facecolor="white", edgecolor=c, linewidth=0.9, zorder=z)
    elif hatch:
        ax.scatter([x], [y], marker="D", s=s, facecolor=c, edgecolor="white", linewidth=0.0, hatch="xxxxxx", zorder=z)
        ax.scatter([x], [y], marker="D", s=s, facecolor="none", edgecolor=c, linewidth=0.9, zorder=z + 0.1)
    else:
        ax.scatter([x], [y], marker="D", s=s, facecolor=c, edgecolor=c, linewidth=0.9, zorder=z)


def chip3(cv, x, y, s, fam):
    """a genome as a chip: coordinator violet (two-level, light), Mosaic magenta, every other local design grey (b)"""
    c = {"coordinator": VIOLET, "two-level coordinator": ns.COL["two-level coordinator"], "Mosaic": MOS}.get(fam, OTHER)
    P.rrect(cv, x, y, s, s, s * 0.22, fill=c, z=4)
    cx, cy = x + s / 2, y + s / 2
    if fam in TS.CENTRAL:
        for a_ in np.linspace(0, 2 * np.pi, 7)[:-1]:
            P.line(cv, [(cx, cy), (cx + 0.32 * s * np.cos(a_), cy + 0.32 * s * np.sin(a_))], "white", 0.45, z=5)
        P.circle(cv, cx, cy, 0.09 * s, fill="white", z=6)
    else:
        for dx, dy in ((0.3, 0.68), (0.7, 0.68), (0.5, 0.3)):
            P.circle(cv, x + dx * s, y + dy * s, 0.08 * s, fill="white" if fam == "Mosaic" or c != OTHER else "#8a8a8a", z=5)


# ============================================================================= a: the search loop
def loop(L, x, y, w, h, D):
    cv = L.canvas(x, y, w, h)
    N, G = D["N"], D["G"]
    s, gap = 3.45, 0.55
    rw = N * (s + gap) - gap
    g0, g1 = TS.population(D, 0, 0), TS.population(D, 0, 1)
    x0 = 1.5

    def chips(y0, fams):
        for k, f in enumerate(fams):
            chip3(cv, x0 + 1.5 + k * (s + gap), y0, s, f)
        nc = sum(f in TS.CENTRAL for f in fams)
        for a_, b_, lab in ((0, nc, "coordinator"), (nc, len(fams), "drones decide")):
            if b_ <= a_:
                continue
            xa, xb = x0 + 1.5 + a_ * (s + gap), x0 + 1.5 + b_ * (s + gap) - gap
            P.line(cv, [(xa, y0 + s + 0.4), (xa, y0 + s + 0.9), (xb, y0 + s + 0.9), (xb, y0 + s + 0.4)], P.FAINT, 0.4)
            if (b_ - a_) > 1:
                P.text(cv, (xa + xb) / 2, y0 + s + 1.4, lab, BODY, P.MUTED, ha="center", va="top")

    bw = rw + 3.0
    # 1: ten genomes
    P.box(cv, x0, 0.8, bw, 14.4, fill="white", edge=P.RULE, r=1.0, z=0.5)
    P.text(cv, x0 + 1.4, 3.0, "Ten genomes = ten team designs", BODY, bold=True, va="center")
    chips(5.6, g0)
    # 2: the mission
    yb = 19.0
    P.box(cv, x0, yb, bw, 15.6, fill="white", edge=P.RULE, r=1.0, z=0.5)
    P.text(cv, x0 + 1.4, yb + 2.2, "Each design runs the mission", BODY, bold=True, va="center")
    P.hub(cv, x0 + 6.0, yb + 7.2, P.COORD, dx=2.6, dy=2.1, s=1.7)
    P.mosaic_tile(cv, x0 + 17.5, yb + 7.2, P.MOSAIC, dx=3.3, dy=2.3, s=1.7)
    P.text(cv, x0 + 6.0, yb + 13.4, "coordinator", 5.5, P.MUTED, ha="center", va="center")
    P.text(cv, x0 + 17.5, yb + 13.4, "decentralized" if ns.NMI else "local rules", 5.5, P.MUTED, ha="center", va="center")
    P.text(cv, x0 + 26.0, yb + 7.2, "fitness:", BODY, P.MUTED, va="center")
    P.text(cv, x0 + 26.0, yb + 10.0, "victims", BODY, P.MUTED, va="center")
    P.text(cv, x0 + 26.0, yb + 12.8, "rescued", BODY, P.MUTED, va="center")
    # 3: next generation
    y3 = 38.0
    P.box(cv, x0, y3, bw, 15.4, fill="white", edge=P.RULE, r=1.0, z=0.5)
    P.text(cv, x0 + 1.4, y3 + 2.2, "Best half kept, mutants fill up", BODY, bold=True, va="center")
    chips(y3 + 5.6, g1)
    P.arrow(cv, [(x0 + bw / 2, 15.4), (x0 + bw / 2, yb - 0.4)], P.INK, 0.6, head=2.6)
    P.arrow(cv, [(x0 + bw / 2, yb + 15.6), (x0 + bw / 2, y3 - 0.4)], P.INK, 0.6, head=2.6)
    xr = x0 + bw + 2.3
    P.line(cv, [(x0 + bw, y3 + 7.7), (xr, y3 + 7.7), (xr, 8.0)], P.INK, 0.6)
    P.arrow(cv, [(xr, 8.0), (x0 + bw + 0.4, 8.0)], P.INK, 0.6, head=2.6)
    P.text(cv, xr + 1.2, 25.5, "gen.", BODY, P.MUTED, va="center", ls=1.0)
    P.text(cv, xr + 1.2, 28.3, "0 to 4", BODY, P.MUTED, va="center", ls=1.0)


# ============================================================================= b: genomes by generation
def genomes(L, x, y, w, h, D, net_col=None, nb_word="neighbour-only relay", pop_labels=False, winners=None):
    """v51 options, all off by default (Supplementary Fig. 25b is drawn as before): net_col, a lighter colour for the
    NatureSwarm genomes with whole-network relay; nb_word, the key's name of the other relay; pop_labels, a line over
    each chart that numbers the independent populations of a condition; winners, {(regime, model, line): kind} with
    kind 'cen', 'oth', 'net' or 'nb', drawn as a triangle over the last generation in the colour of that kind."""
    N, G = D["N"], D["G"]
    MOSC = net_col or MOS
    top = 2.2 if (pop_labels or winners) else 0.0      # room over the bars for the triangle and the population line
    groups = [("R0", f"{D['n_drones']['R0']} drones", "2.5 Flash-Lite"),
              ("R1", f"{D['n_drones']['R1']} drones", "2.5 Flash-Lite"),
              ("R1b", f"{D['n_drones']['R1']} drones", "3.1 Flash-Lite"),
              ("R2", f"{D['n_drones']['R2']} drones, base fails", "2.5 Flash-Lite")]
    sel = {"R0": [Ln for Ln in D["lines"] if Ln["regime"] == "R0"],
           "R1": [Ln for Ln in D["lines"] if Ln["regime"] == "R1" and Ln["model"] == TS.FLASH],
           "R1b": [Ln for Ln in D["lines"] if Ln["model"] == TS.FLASH31],
           "R2": [Ln for Ln in D["lines"] if Ln["regime"] == "R2"]}
    n = sum(len(v) for v in sel.values())
    gapg, gapl = 3.2, 1.0
    lab_w = 7.0
    cw = (w - lab_w - gapg * 3 - gapl * (n - 4)) / n
    xx = x + lab_w
    # colour key inside the panel (v62: it used to sit only in the strip at the bottom of the figure)
    kax = L.ax(x + lab_w, y - 1.3, w - lab_w, 6.2)
    kax.set_xlim(0, w - lab_w)
    kax.set_ylim(6.2, 0)
    kax.axis("off")

    def key(kx, ky, col, lab):
        kax.add_patch(Rectangle((kx, ky - 1.0), 2.4, 2.0, fc=col, ec="none", clip_on=False))
        kax.text(kx + 3.3, ky, lab, fontsize=BODY, va="center", color=INK)
        import nsw_display     # round 26: space each key by the label as drawn (the display layer renames it)
        return kx + 3.3 + 1.07 * len(nsw_display.disp(lab)) + 3.2

    # round 39 (a colleague): the design is named the central coordinator; the key is spaced by that longer name
    kx = key(0.0, 1.3, VIOLET, "Central coordinator" if ns.NMI else "Coordinator")
    kx = key(kx, 1.3, OTHER, "Other decentralized designs" if ns.NMI else "Other local designs")
    if winners:
        kax.plot([kx + 1.2], [1.3], marker="v", ms=3.6, mfc="white", mec=INK, mew=0.5, lw=0, clip_on=False)
        kax.text(kx + 3.3, 1.3, "Winner of each population (same colours)", fontsize=BODY, va="center", color=INK)
    kax.text(0.0, 4.5, "Mosaic with", fontsize=BODY, va="center", color=INK)
    kx = key(1.07 * len("NatureSwarm with") + 1.6, 4.5, MOSC, "team-wide relay" if ns.NMI else "whole-network relay")
    kx = key(kx, 4.5, NB, nb_word)
    first = True
    for gk, lab, mod in groups:
        Ls = sel[gk]
        x0 = xx
        for k, Ln in enumerate(Ls):
            ax = L.ax(xx, y + 14.6 + top, cw, h - 25.6 - top)
            for g, c in enumerate(Ln["counts"]):
                if Ln["model"] == TS.FLASH:
                    comp = dict(D["comp"][(Ln["regime"], int(Ln["line"]), g)])
                    assert comp.get("Mosaic", 0) == c[1] and sum(comp.get(f, 0) for f in TS.CENTRAL) == c[0], (Ln, g)
                cen, mos, nb = c[:3]
                oth = N - cen - mos
                assert oth >= 0 and nb <= mos
                bottom = 0.0
                for v, col in ((cen, VIOLET), (oth, OTHER), (mos - nb, MOSC), (nb, NB)):
                    ax.bar(g, v / N, bottom=bottom, width=0.82, color=col, lw=0.25, edgecolor="white", zorder=2)
                    bottom += v / N
            if winners:      # the population's winner (best genome of the last generation), in the colour of its kind
                kind = winners[(Ln["regime"], Ln["model"], Ln["line"])]
                cen, mos, nb = Ln["counts"][-1][:3]
                assert {"cen": cen, "oth": N - cen - mos, "net": mos - nb, "nb": nb}[kind] > 0, (Ln, kind)
                ax.plot([G - 1], [1.0 + 1.35 / (h - 25.6 - top)], marker="v", ms=3.6, lw=0, clip_on=False, zorder=6,
                        mfc={"cen": VIOLET, "oth": OTHER, "net": MOSC, "nb": NB}[kind], mec=INK, mew=0.4)
            if pop_labels:
                L.text(xx + cw / 2, y + 12.2, f"population {k + 1}" if len(Ls) > 1 else "one population", size=5.5,
                       ha="center", color=INK2)
            ax.set_xlim(-0.55, G - 0.45)
            ax.set_ylim(0, 1)
            ax.set_xticks(range(G))
            ax.set_xticklabels([str(g) for g in range(G)], fontsize=BODY)
            ax.tick_params(axis="x", length=0, pad=1.2)
            ax.set_yticks([0, 0.5, 1])
            if first:
                ax.set_yticklabels(["0", "50", "100"], fontsize=BODY)
                ax.set_ylabel("Genomes (%)", labelpad=1.0)
                first = False
            else:
                ax.set_yticklabels([])
                ax.tick_params(axis="y", length=0)
                ax.spines["left"].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_linewidth(0.4)
            s0, s1 = 100 * Ln["counts"][0][0] / N, 100 * Ln["counts"][-1][0] / N
            L.text(xx + cw / 2, y + h - 8.2 + (0.6 if top else 0.0), f"{s0:.0f}{chr(8594)}{s1:.0f}%", size=BODY, ha="center", color=VIOLET,
                   fontweight=EMPH)
            xx += cw + gapl
        xx += gapg - gapl
        xe = xx - gapg
        L.text((x0 + xe) / 2, y + 6.6, lab, size=BODY, ha="center", fontweight=EMPH)
        L.text((x0 + xe) / 2, y + 9.5, mod, size=5.5, ha="center", color=INK2)
        # rule under the header
    xc = x + lab_w + (xx - gapg - x - lab_w) / 2
    L.text(xc - 21.0, y + h - 3.6, "Generation", size=6.0, ha="center")
    L.text(xc + 14.0, y + h - 3.6, "Violet numbers: coordinator genomes, first to last generation", size=BODY, ha="center",
           color=INK2 if ns.NMI else VIOLET)
    L.text(x + lab_w, y + 14.3 - 4.2, "", size=BODY)


# ============================================================================= c: frontier model
def frontier(ax, D):
    F = D["frontier"]["data"]
    G = D["G"]
    ax.axhline(50, color=INK3, lw=0.5, ls=(0, (1.2, 1.4)), zorder=1)
    spec = [(TS.FLASH, VIOLET, "o"), (TS.ARGON, ARGON, "*")]
    ends = []
    for mod, c, mk in spec:
        for k, (ln, ys) in enumerate(sorted(F[mod].items())):
            v = [100 * q for q in ys]
            ax.plot(range(len(ys)), v, color=c, lw=0.8, zorder=3)
            if k == 1:
                ax.plot(range(len(ys)), v, lw=0, marker=mk, ms=5.6 if mk == "o" else 7.4, mfc="white", mec=c, mew=0.8, zorder=3.5)
            else:
                ax.plot(range(len(ys)), v, lw=0, marker=mk, ms=3.0 if mk == "o" else 4.6, mfc=c, mec=c, mew=0.3, zorder=4)
        last = np.mean([100 * ys[-1] for ys in F[mod].values()])
        ends.append((last, "Gemini 4 Argon" if mod == TS.ARGON else "Gemini 2.5\nFlash-Lite", c))
    ax.set_xlim(-0.3, G - 1 + 0.3)
    ax.set_ylim(-4, 104)
    ax.set_xticks(range(G))
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Generation", labelpad=1.0)
    ax.set_ylabel("Coordinator genomes (%)", labelpad=1.0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for yv, lab, c in ends:
        ax.text(0.5, 1.0, "", transform=ax.transAxes)
    ax.text(G - 1 + 0.25, 52.5, "start", fontsize=BODY, color=INK2, ha="right", va="bottom")
    ax.text(G - 1 + 0.25, 70, "Gemini 4 Argon\n(2 populations)" if ns.NMI else "Gemini 4 Argon\n(2 lines)", fontsize=BODY, linespacing=1.1, color=ARGON, fontweight=EMPH, ha="right", va="center")
    ax.text(G - 1 + 0.25, 36, "Gemini 2.5\nFlash-Lite\n(2 populations)" if ns.NMI else "Gemini 2.5\nFlash-Lite\n(2 lines)", fontsize=BODY, color=VIOLET, fontweight=EMPH, ha="right",
            va="center", linespacing=1.1)


# ============================================================================= d: winners minus the coordinator
def winners(L, x, y, w, h, D):
    n = D["n_drones"]
    rows = [(f"{n['R0']} drones\n2.5 Flash-Lite", D["S1"], "R0"), (f"{n['R1']} drones\n2.5 Flash-Lite", D["P4-R1"], "R1"),
            (f"{n['R1']} drones\n3.1 Flash-Lite", D["B3"], None),
            (f"{n['R2']} drones, base fails\n2.5 Flash-Lite", D["P4-R2"], "R2")]
    ax = L.ax(x + 30.0, y, w - 30.0 - 13.0, h)
    SP = D["sp"]
    ax.axvline(0, color=INK3, lw=0.5, zorder=1)
    nr = len(rows)
    ymax = 0
    for i, (lab, (m, lo, hi), rg) in enumerate(rows):
        yy = nr - 1 - i
        m, lo, hi = 100 * m, 100 * lo, 100 * hi
        ax.add_patch(Rectangle((-5.0, yy - 0.5), 35.5 + 5.0, 1.0, fc=BANDC if i % 2 == 0 else "white", ec="none", zorder=0))
        yb = yy + (0.12 if rg else 0.0)
        ax.plot([lo, hi], [yb, yb], color=EVO, lw=1.0, solid_capstyle="butt", zorder=3)
        diamond(ax, m, yb, EVO, hatch=True, s=28)
        ax.text(-0.02, yy, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=BODY, linespacing=1.1)
        ax.text(1.03, yb, sgn(m), transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=BODY if ns.NMI else 6.2, fontweight=EMPH, color=INK if ns.NMI else EVO)
        if rg is None:
            ax.text(hi + 1.0, yb, "none run here" if ns.NMI else "no new lines run", fontsize=5.5, color=INK2, ha="left", va="center")
        if rg:
            for k, (meth, filled) in enumerate((("A", True), ("B", False))):
                v, l_, h_ = (100 * q for q in SP[rg][meth])
                yq = yy - 0.17 - 0.17 * k
                ax.plot([l_, h_], [yq, yq], color=INK2, lw=0.6, solid_capstyle="butt", zorder=3)
                ax.plot([v], [yq], marker="o", ms=2.8, mfc=EVO if filled else "white", mec=EVO, mew=0.7, lw=0, zorder=4)
    ax.set_ylim(-0.6, nr - 0.35)
    ax.set_xlim(-5.0, 30.5)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(0, 30)
    ax.set_xlabel("Victims rescued: winners minus the coordinator (percentage points)", labelpad=1.0)
    ax.text(1.03, 1.02, "Winners, points" if ns.NMI else "Line winners, points", transform=ax.transAxes, fontsize=BODY, color=INK2, ha="left", va="bottom")
    ax.text(-0.02, 1.02, "", transform=ax.transAxes)
    if ns.NMI:      # the three marker classes of this panel, under its axis (they were in the key strip)
        kx = L.ax(x, y + h + 7.0, w, 3.0)
        kx.set_xlim(0, w)
        kx.set_ylim(3.0, 0)
        kx.axis("off")
        xx = 6.0
        kx.scatter([xx], [1.5], marker="D", s=24, facecolor=EVO, edgecolor="white", hatch="xxxxxx", clip_on=False)
        kx.scatter([xx], [1.5], marker="D", s=20, facecolor="none", edgecolor=EVO, linewidth=0.9, clip_on=False)
        kx.text(xx + 2.6, 1.5, "Evolved winners", fontsize=BODY, va="center")
        xx += 2.6 + 21.0 + 3.5
        kx.plot([xx], [1.5], "o", ms=2.8, color=EVO, clip_on=False)
        kx.text(xx + 2.2, 1.5, "New populations, evolution", fontsize=BODY, va="center")
        xx += 2.2 + 30.5 + 3.5
        kx.plot([xx], [1.5], "o", ms=2.8, mfc="white", mec=EVO, mew=0.7, clip_on=False)
        kx.text(xx + 2.2, 1.5, "random search", fontsize=BODY, va="center")
    return ax


# ============================================================================= e: the relay ladder
def ladder(L, x, y, w, h, D):
    R = TS.ladder_rows(D)
    rows = [r for r in R if r]
    names = ["Hand-made Mosaic\n(whole-network relay)", "Neighbour-only Mosaic", "Evolved winner\n(also fades reports)",
             "Evolved winner with\nteam-wide relay" if ns.NMI else "Evolved winner with\nwhole-network relay"]
    kinds = ["hand", "nb", "evo", "evo_net"]
    lab_w, gl_w, tok_w = 27.0, 9.5, 17.0
    ax = L.ax(x + lab_w + gl_w, y + 4.5, w - lab_w - gl_w - tok_w - 6.0, h - 4.5 - 9.0)
    tx = L.ax(x + w - tok_w + 1.0, y + 4.5, tok_w - 5.0, h - 4.5 - 9.0)
    gx = L.ax(x + lab_w, y + 4.5, gl_w, h - 4.5 - 9.0)
    nr = 5
    ys = [0, 1, 2, 3.45]
    for a in (ax, tx, gx):
        a.set_ylim(3.45 + 0.6, -0.6)
    ax.set_xlim(60, 100)
    gx.set_xlim(0, gl_w)
    gx.axis("off")
    coord = 100 * D["coord_R1"]
    for i, yy in enumerate(ys):
        c = BANDC if i % 2 == 0 else "white"
        for a, (x0, x1) in ((ax, (60, 100)), (tx, (0, 1))):
            a.add_patch(Rectangle((x0, yy - 0.5), x1 - x0, 1.0, fc=c, ec="none", zorder=0))
    ax.axvline(coord, color=INK3, lw=0.7, ls=(0, (2.5, 1.5)), zorder=1)
    ax.text(coord, -0.62, f"Coordinator {coord:.1f}%", ha="center", va="bottom", fontsize=BODY, color=VIOLET,
            fontweight=EMPH)
    tx.set_xlim(0, 4800)
    for (lab, r, c, filled, expl, relay), yy, nm, kd in zip(rows, ys, names, kinds):
        m, lo, hi = (100 * v for v in r["y"])
        col = {"hand": MOS, "nb": NB, "evo": EVO, "evo_net": MOS}[kd]
        ax.plot([lo, hi], [yy, yy], color=col, lw=1.0, solid_capstyle="butt", zorder=3)
        if kd == "hand":
            diamond(ax, m, yy, MOS, open_=True, s=26)
        elif kd == "nb":
            diamond(ax, m, yy, NB, s=26)
        elif kd == "evo":
            diamond(ax, m, yy, col, hatch=True, s=26)
        else:
            diamond(ax, m, yy, MOS, hatch=True, s=26)
        ax.text(min(hi, 99.5) + 0.0, yy - 0.42, f"{m:.1f}%", fontsize=BODY, ha="center" if False else "right",
                va="center", color=col, fontweight="bold") if False else None
        ax.text(hi + 1.0, yy, f"{m:.1f}%", fontsize=BODY, va="center", ha="left", color=INK if ns.NMI else col,
                fontweight=EMPH)
        gx.text(-0.8, yy, nm, ha="right", va="center", fontsize=BODY, linespacing=1.08)
        TS.relay_glyph(gx, 0.8, yy - 0.2, relay, w=gl_w - 1.6, h=0.4) if False else None
        # glyph: five drones and either a base station fan or a neighbour chain, in axes mm
        px = np.linspace(1.0, gl_w - 1.0, 5)
        gy = yy - 0.12
        if relay == "net":
            # v56 fact check: records merge among drones over multi-hop radio (drones relay for each other, the base is
            # one more relay and stores nothing): a connected mesh, not spokes from the base
            gx.plot(px, [gy] * 5, color=INK3, lw=0.6, zorder=2)
            for i0 in range(3):
                xs_ = np.linspace(px[i0], px[i0 + 2], 14)
                gx.plot(xs_, gy - 0.30 * np.sin(np.linspace(0, np.pi, 14)), color=INK3, lw=0.4, zorder=2)
            gx.plot([px[2]], [yy + 0.3], marker="^", ms=2.8, color=INK, zorder=4, mew=0)
            gx.plot([px[1], px[2], px[3]], [gy, yy + 0.3, gy], color=INK3, lw=0.4, zorder=2)
        else:
            gx.plot(px, [gy] * 5, color=INK3, lw=0.6, zorder=2)
        gx.plot(px, [gy] * 5, "o", ms=1.8, color=INK, zorder=3, mew=0, lw=0)
        tx.plot([r["tok"]], [yy], "o", ms=3.2, color=INK2, mew=0, zorder=4)
        tx.text(r["tok"] + 420, yy, f"{r['tok']:,.0f}", fontsize=BODY, va="center", ha="left")
    ax.set_yticks([])
    ax.set_xticks([60, 70, 80, 90, 100])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(60, 100)
    ax.set_xlabel("Victims rescued (%)", labelpad=1.0)
    ax.text(59.0, 4.05, "//", fontsize=6, ha="center", va="center", color=INK2, clip_on=False, transform=ax.transData)
    tx.set_yticks([])
    tx.set_xticks([0, 3000])
    tx.set_xticklabels(["0", "3k"])
    tx.spines["bottom"].set_bounds(0, 3000)
    for sp in ("left", "top", "right"):
        tx.spines[sp].set_visible(False)
    gx.text(gl_w / 2 + 1.8, 0.34, "base", ha="left", va="center", fontsize=5.5, color=INK2)
    gx.text(gl_w - 1.0, -0.55, "drones", ha="right", va="center", fontsize=5.5, color=INK2)
    L.text(x + w - tok_w + 1.0, y + 3.9, "Tokens per", size=BODY, color=INK2, va="bottom", ha="left")
    L.text(x + w - tok_w + 1.0, y + 6.4, "drone call", size=BODY, color=INK2, va="bottom", ha="left")
    L.text(x + w - tok_w + 2.0, y + 6.8 - 0.4, "drone call", size=BODY, color=INK2, va="bottom", ha="left") if False else None
    # arrows of the two steps that mattered (relay rule, then fading)
    nbm = 100 * rows[1][1]["y"][0]
    hm = 100 * rows[0][1]["y"][0]
    gain = nbm - hm
    return gain


# ============================================================================= f: levels of selection
RC = {"I": "#a6761d", "G": "#4d4d4d", "K": "#1b9e77", "R": "#b3b3b3"}


def levels(L, x, y, w, h, D10):
    S = LV.gene_studies(D10)
    names = ["Costless: share", "Costless: help", "Costly: share", "Costly: help"]
    left = 50.0
    hdr = 6.0
    ax_h = h - hdr - 7.5
    colw = (w - left) / 4
    labs = {"I": ("Individual", "copied by own rescues"), "G": ("Group", "mixed teams, by team score"),
            "K": ("Kin", "clonal teams, by team score"), "R": ("Random", "copied at random")}
    # life cycle pictograms and labels, left strip
    cv = L.canvas(x, y + hdr, left, ax_h)
    rh = ax_h / 4
    up = [[1, 1, 0, 1], [0, 1, 0, 0], [1, 0, 1, 1]]
    clon = [[1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1]]
    how = {"I": dict(drones={0: [2], 1: [1], 2: [3]}), "G": dict(win=0, lose=1), "K": dict(win=0, lose=1),
           "R": dict(drones={0: [2], 1: [0], 2: [1]})}
    for i, rg in enumerate(LV.REG):
        cy = rh * (i + 0.5)
        col = RC[rg]
        P.circle(cv, 1.8, cy - 1.8, 0.9, fill=col, z=3)
        P.text(cv, 3.6, cy - 1.7, labs[rg][0], BODY, bold=not ns.NMI, va="center")
        P.text(cv, 3.6, cy + 1.7, labs[rg][1], 5.5, P.MUTED, va="center", ls=1.05)
        if ns.NMI:      # the line under each name says how selection acts; no pictograms, so no key for them
            continue
        gen = clon if rg == "K" else up
        r = 1.85
        for k, gg in enumerate(gen):
            LV.team_c(cv, 32.6 + k * (2 * r + 1.4) + r, cy, r, gg, ring=how[rg].get("win") == k, cross=how[rg].get("lose") == k,
                      col=col, drones=how[rg].get("drones", {}).get(k))
    rng = np.random.default_rng(0)
    for j, (st, nm) in enumerate(zip(S, names)):
        ax = L.ax(x + left + j * colw + 2.0, y + hdr + 0.8, colw - 10.0, ax_h)
        ax.set_ylim(3.5, -0.5)
        ax.set_xlim(-0.07, 1.07)
        ax.axvline(0.5, color=INK3, lw=0.5, ls=(0, (1.2, 1.4)), zorder=1)
        for i, rg in enumerate(LV.REG):
            col = RC[rg]
            if i % 2 == 0:
                ax.add_patch(Rectangle((-0.07, i - 0.5), 1.14, 1.0, fc=BANDC, ec="none", zorder=0))
            v = np.asarray(st["final"][rg], float)
            order = np.argsort(v)
            off = np.zeros(len(v))
            lv = [-0.22, 0.22, -0.11, 0.11, 0.0]
            k_ = 0
            for q, idx in enumerate(order):
                if q > 0 and abs(v[idx] - v[order[q - 1]]) < 0.05:
                    k_ += 1
                else:
                    k_ = 0
                off[idx] = lv[k_ % 5]
            ax.plot(v, i + off, "o", ms=2.0, mfc="white", mec=col, mew=0.55, zorder=3)
            r_ = np.random.default_rng(0)
            bs = v[r_.integers(0, len(v), (10000, len(v)))].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            ax.plot([lo, hi], [i, i], color=INK, lw=0.9, solid_capstyle="butt", zorder=4)
            ax.plot([v.mean()], [i], "o", ms=4.6, color=col, mec="white", mew=0.5, zorder=5)
            ax.text(1.08, i, f"{v.mean():.2f}", fontsize=BODY, va="center", ha="left", color=INK,
                    clip_on=False)
        ax.set_yticks([])
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.spines["left"].set_visible(False)
        L.text(x + left + j * colw + 2.0 + (colw - 10.0) / 2, y + 1.6, nm, size=BODY, fontweight=EMPH, ha="center")
        L.text(x + left + j * colw + 2.0 + (colw - 10.0) / 2, y + 4.6, f"{len(st['final']['I'])} runs", size=5.5,
               ha="center", color=INK2)
        L.text(x + left + j * colw + 2.0 + colw - 9.2, y + 4.6, "mean", size=5.5, ha="left", color=INK2)
    L.text(x + left + (w - left) / 2, y + h - 1.0, "Final frequency of the cooperative gene (dotted line, start)", size=BODY,
           ha="center", color=INK, va="bottom")
    if ns.NMI:
        L.text(x + 3.6, y + h - 1.0, "filled dot, mean; circles, runs;\nline, 95% interval", size=5.5, ha="left",
               color=INK2, va="bottom")


# ============================================================================= key strip
def key_strip(L, y):
    ax = L.ax(0, y, W, 13.0)
    ax.set_xlim(0, W)
    ax.set_ylim(13.0, 0)
    ax.axis("off")
    r1, r2, r3 = 2.0, 3.6, 8.0   # v62: the key of panel b moved into the panel; rows for d, e and f

    def sq(x, yy, c, lab):
        ax.add_patch(Rectangle((x, yy - 1.1), 2.6, 2.2, fc=c, ec="none", clip_on=False))
        ax.text(x + 3.6, yy, lab, fontsize=BODY, va="center", color=INK)
        return x + 3.6 + 1.07 * len(lab.replace('Mosaic', 'NatureSwarm')) + 3.0

    x = 1.5
    ax.text(x, r2, "d, e", fontsize=BODY, fontweight="bold", va="center")
    x += 6.5
    ax.scatter([x + 2], [r2], marker="D", s=26, facecolor=EVO, edgecolor="white", hatch="xxxxxx", clip_on=False)
    ax.scatter([x + 2], [r2], marker="D", s=22, facecolor="none", edgecolor=EVO, linewidth=0.9, clip_on=False)
    ax.text(x + 5.0, r2, "Evolved line winner", fontsize=BODY, va="center")
    x += 32
    ax.scatter([x + 2], [r2], marker="D", s=22, facecolor="white", edgecolor=MOS, linewidth=0.9, clip_on=False)
    ax.text(x + 5.0, r2, "Hand-made Mosaic", fontsize=BODY, va="center")
    x += 31
    ax.scatter([x + 2], [r2], marker="D", s=22, facecolor=NB, edgecolor=NB, linewidth=0.9, clip_on=False)
    ax.text(x + 5.0, r2, "Neighbour-only Mosaic", fontsize=BODY, va="center")
    x += 36
    ax.plot([x + 2], [r2], "o", ms=3.0, color=EVO, clip_on=False)
    ax.text(x + 5.0, r2, "New lines, truncation evolution", fontsize=BODY, va="center")
    x += 40
    ax.plot([x + 2], [r2], "o", ms=3.0, mfc="white", mec=EVO, mew=0.7, clip_on=False)
    ax.text(x + 5.0, r2, "New lines, random search", fontsize=BODY, va="center")
    x += 0

    x = 1.5
    ax.text(x, r3, "f", fontsize=BODY, fontweight="bold", va="center")
    x += 4.0
    ax.plot([x + 1.5], [r3], "o", ms=3.4, color="#E0A100", clip_on=False)
    ax.text(x + 4.0, r3, "Cooperative gene", fontsize=BODY, va="center")
    x += 30
    ax.plot([x + 1.5], [r3], "o", ms=3.4, color="#B9B9B9", clip_on=False)
    ax.text(x + 4.0, r3, "Selfish gene", fontsize=BODY, va="center")
    x += 25
    ax.plot([x + 1.5], [r3], "o", ms=5.6, mfc="none", mec=INK, mew=0.8, clip_on=False)
    ax.text(x + 4.5, r3, "Team or drone copied", fontsize=BODY, va="center")
    x += 36
    ax.plot([x + 1.5], [r3], "o", ms=5.6, mfc="none", mec=INK3, mew=0.5, clip_on=False)
    ax.plot([x + 0.5, x + 2.5], [r3 - 1.0, r3 + 1.0], color=INK, lw=0.6, clip_on=False)
    ax.plot([x + 0.5, x + 2.5], [r3 + 1.0, r3 - 1.0], color=INK, lw=0.6, clip_on=False)
    ax.text(x + 4.5, r3, "Team removed", fontsize=BODY, va="center")
    x += 28
    ax.plot([x + 1.5], [r3], "o", ms=3.8, color=INK2, clip_on=False)
    ax.plot([x + 6.5], [r3], "o", ms=2.4, mfc="white", mec=INK2, mew=0.6, clip_on=False)
    ax.text(x + 9.0, r3, "Mean, runs; line, 95% interval", fontsize=BODY, va="center")


# ============================================================================= build
def build(outdir=None):
    ns.apply()
    plt.rcParams.update({"xtick.labelsize": BODY, "ytick.labelsize": BODY, "legend.fontsize": BODY,
                         "axes.labelsize": BODY, "hatch.linewidth": 0.6})
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))
    L = P.Layout(fig, W, H)
    txt = (ROOT / "experiments/RESULTS_NC.md").read_text()
    D = TS.parse(txt)
    D10 = LV.parse(txt)

    # ---- row 1: what selection kept
    Y = 0.8
    letter(L, 1, Y, "a")
    title(L, 5, Y + 0.2, "The search loop")
    loop(L, 0.0, Y + 5.0, 52.0, 54.0, D)
    letter(L, 55, Y, "b")
    title(L, 59, Y + 0.2, "Genomes by generation")
    genomes(L, 55.0, Y + 5.0, 88.0, 54.0, D)
    letter(L, 146, Y, "c")
    title(L, 150, Y + 0.2, "Frontier model, 16 drones")
    frontier(L.ax(156.0, Y + 11.0, 22.0, 38.0), D)

    # ---- row 2: what it was worth
    Y2 = 64.5
    letter(L, 1, Y2, "d")
    title(L, 5, Y2 + 0.2, "Winners minus the coordinator")
    winners(L, 0.0, Y2 + 7.5, 88.0, 35.5 if ns.NMI else 38.0, D)
    letter(L, 92, Y2, "e")
    title(L, 96, Y2 + 0.2, "Neighbour-only relay did most (64 drones)" if ns.NMI else "Neighbour-only relay did most")
    ladder(L, 92.0, Y2 + 2.5, 88.0, 48.0, D)

    # ---- row 3: whom selection acts on
    Y3 = 118.5
    letter(L, 1, Y3, "f")
    title(L, 5, Y3 + 0.2, "Selection on drones, teams and kin")
    levels(L, 0.0, Y3 + 4.0, W, 47.0, D10)
    if not ns.NMI:              # the NMI variant keys panels d and f inside them
        key_strip(L, Y3 + 53.0)
    if V14:
        ns.polish(fig)
    probs = ns.lint(fig, max_h=190.5 * ns.MM, max_w=180.5 * ns.MM)
    print(probs)
    ns.save(fig, "nat_v49_fig6_evolution", outdir=outdir, tight=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    build(a.outdir)
