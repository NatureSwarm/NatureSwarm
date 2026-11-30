"""NatureEnv figure of the Nature draft (v23): what the shared text environment showed across designs, models, rules
and search methods.

Every plotted value is parsed from experiments/RESULTS_NC.md or read from the stored round-4 summary
(paper_nc/figures/fig_supp_round4.json, written by scripts/nature_fig_supp_round4.py from experiments/nc/evo_methods4);
no number is typed by hand.

  a  main grid: normalized score of the six original designs by mission family and over all 24 missions, eight
     models x seeds 0-2 pooled                          "## Main grid": family table and the organization table
  b  rule knockouts (Gemini 2.5 Flash-Lite and Qwen3 8B): knockout minus intact design, all missions and the
     migration family                                   "## Mechanism knockouts"
  c  Mosaic confirmation on held-out cells (four models): score by family, over the 24 standard missions and in the
     two targeted missions                              "### Confirmation scores (normalized score; NatureEnv)"
  d  search methods, round 4 (colony economy): each method minus the language-model designer by world condition
                                                        fig_supp_round4.json "minus_D" (also written to RESULTS_NC.md
                                                        by --write-results)
Style: scripts/nature_style.py.

v30 (co-author feedback): the colour bar beside c is labelled as the shared scale of a and c; one text size for ticks
and labels.

  python3 scripts/nature_fig_natureenv.py [--write-results] [--outdir dir]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nature_style as ns  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = ns.ROOT
RES = ROOT / "experiments/RESULTS_NC.md"
R4 = ROOT / "paper_nc/figures/fig_supp_round4.json"
NAME = "nat_fig_natureenv"
SMALL = 5.8                # v30: one size for ticks, cell numbers and in-plot labels (titles 6.5, letters 8)
R4_HEAD = "### Round 4: each method minus the designer in every condition (figure data)"


# ----------------------------------------------------------------------------- parsing
def section(text, head, stop=("\n## ", "\n### ")):
    i = text.index(head)
    j = len(text)
    for s in stop:
        k = text.find(s, i + len(head))
        if k != -1:
            j = min(j, k)
    return text[i:j]


def tables(block):
    """every markdown table in a block as a list of rows (header first)"""
    out, cur = [], []
    for ln in block.splitlines():
        if ln.startswith("|"):
            if set(ln.replace("|", "").strip()) <= set("-: "):
                continue
            cur.append([c.strip() for c in ln.strip().strip("|").split("|")])
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def ci(s):
    m = re.match(r"([-+]?\d*\.\d+) \[([-+]?\d*\.\d+), ([-+]?\d*\.\d+)\]", s)
    return tuple(float(x) for x in m.groups())


def load():
    text = RES.read_text()
    main = section(text, "## Main grid (experiments/nc/main)", stop=("\n## ",))
    T = tables(main)
    org = {r[0]: ci(r[1]) for r in T[0][1:]}
    fam = {r[0]: dict(zip(T[1][0][1:], map(float, r[1:]))) for r in T[1][1:]}
    ko = {}
    for r in tables(section(text, "## Mechanism knockouts", stop=("\n## ",)))[0][1:]:
        ko[(r[0], r[1])] = ci(r[3])
    conf = {}
    T = tables(section(text, "### Confirmation scores (normalized score; NatureEnv)"))[0]
    for r in T[1:]:
        if r[0].startswith(("nest", "forage", "compete", "migrate", "24 standard", "trail-block-early")) and ":" not in r[0]:
            conf[r[0]] = dict(zip(T[0][1:6], map(float, r[1:6])))
    return org, fam, ko, conf


# ----------------------------------------------------------------------------- figure
CMAP = LinearSegmentedColormap.from_list("ink", ["#eef1f6", "#b4c0d4", "#6c7f9f", "#33466b", "#1b2a47"])
FAM = [("nest", "Nest site"), ("forage", "Foraging"), ("compete", "Competition"), ("migrate", "Migration")]


def col_keys(ax, cols, colors):
    """a short coloured keyline above each column header (the design's hue)"""
    for j, c in enumerate(colors):
        if c is None:              # greys stay unmarked: only the designs with a hue get a keyline
            continue
        ax.plot([j - 0.32, j + 0.32], [-0.62, -0.62], color=c, lw=2.0, solid_capstyle="butt", clip_on=False)


def heat(ax, M, rows, cols, colors, best=True, sep=None):
    norm = Normalize(25, 100)
    ns.heatmap(ax, M, CMAP, norm, row_labels=rows, col_labels=cols, annotate=True, fmt="{:.1f}", size=SMALL,
               light_text=0.48)          # check round 1: dark numerals up to mid-tone cells (was 0.42)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", pad=4.5)
    col_keys(ax, cols, colors)
    if best:
        for i in range(M.shape[0]):
            j = int(np.nanargmax(M[i]))
            # check round 2: one outline instead of a white and an ink line (read as a fussy double box): white on
            # dark cells, ink on the light cells that carry dark numerals; the winning number is bold
            dark = ns.text_on_dark(CMAP(norm(M[i, j])))      # v42: as the numerals (contrast with the cell)
            ax.add_patch(Rectangle((j - 0.36, i - 0.31), 0.72, 0.62, fill=False, ec="white" if dark else ns.INK,
                                   lw=0.75, zorder=5))   # inset, so that a strip of the cell's colour separates it
            # from the white gaps between cells (a box at the cell's edge merged with them)
            for t in ax.texts:
                x_, y_ = t.get_position()
                if abs(x_ - j) < 1e-6 and abs(y_ - i) < 1e-6:
                    t.set_fontweight("bold")
    if sep is not None:
        ax.axhline(sep - 0.5, color="white", lw=3.0, zorder=4)
    return norm


def panel_a(ax, org, fam):
    designs = [("hierarchy", "Coordinator", ns.COL["coordinator"]), ("bee", "Bee", ns.COL["bee"]),
               ("ant", "Ant", None), ("broadcast", "Broadcast", None),
               ("solitary", "Solitary", None), ("flock", "Flock", None)]
    if SORT_COLUMNS:                 # v45 (nc2026 lesson F1): coordinator first, then by the all-missions score
        designs = designs[:1] + sorted(designs[1:], key=lambda r: -org[r[0]][0])
    M = [[100 * fam[k][d] for d, _, _ in designs] for k, _ in FAM]
    M.append([100 * org[d][0] for d, _, _ in designs])
    norm = heat(ax, np.array(M), [n for _, n in FAM] + ["All 24 missions"], [n for _, n, _ in designs],
                [c for _, _, c in designs], sep=4)
    return norm


SORT_COLUMNS = False             # v45: set by nature_v38_figs.fig2
LABEL_X = (101 - 133) / 45        # row labels of b and d start under the panel titles (axes at x = 133 mm, 45 wide)


def panel_b(ax, ko):
    rows = [  # (label, knockout, hue, families shown)
        ("Bee: no own inspection", "bee-noassess", ns.COL["bee"], ["nest"]),
        ("Bee: ungraded dances", "bee-flat", ns.COL["bee"], ["all", "migrate"]),
        ("Bee: no quorum", "bee-noquorum", ns.COL["bee"], ["nest"]),
        ("Ant: no evaporation", "ant-noevap", ns.COL["ant"], ["all", "migrate"]),
        ("Ant: ungraded marks", "ant-flat", ns.COL["ant"], ["all", "migrate"]),
        ("Flock: sees whole colony", "flock-global", "#8a8a8a", ["all", "migrate"]),
        ("Flock: no own-judgement rule", "flock-nosep", "#8a8a8a", ["all", "migrate"]),
    ]
    style = {"all": ("o", True, 0.0), "nest": ("s", True, 0.0), "migrate": ("D", False, 0.26)}
    ns.zero(ax, axis="x", color=ns.INK3, lw=0.5)
    for i, (lab, k, col, fams) in enumerate(rows):
        for f in fams:
            m, lo, hi = (100 * v for v in ko[(k, f)])
            mk, filled, dy = style[f]
            ns.dot_ci(ax, i + dy, m, lo, hi, col, marker=mk, size=3.8 if mk == "D" else 3.3, filled=filled)  # r2
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])      # right-aligned next to the rows, for tracing each row
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(-17, 25)
    # check round 1: labelled ticks every 10 points, short unlabelled ticks between (the labels were uneven)
    ax.set_xticks([-10, 0, 10, 20])
    ax.set_xticklabels(["−10", "0", "+10", "+20"])
    ax.set_xticks([-15, -5, 5, 15, 25], minor=True)
    ax.tick_params(axis="x", which="minor", length=1.6, width=0.5)
    ax.set_xlabel("Knockout minus intact design (points)")
    # v36: the marker key moved to key_b (two rows above the axes, with the interval lines)
    return style


def key_b(kx, style):
    """v36: one key for b, outside the rows: the three mission sets (marker) and what the horizontal lines are"""
    kx.set_xlim(0, 77)
    kx.set_ylim(6, 0)
    kx.axis("off")
    x = 0.6
    for f, txt in [("all", "All 24 missions"), ("migrate", "Migration missions"), ("nest", "Nest-site missions")]:
        mk, filled, _ = style[f]
        kx.plot([x], [1.4], marker=mk, ms=3.1, color=ns.INK2, mfc=ns.INK2 if filled else "white", mec=ns.INK2, lw=0)
        kx.text(x + 1.4, 1.4, txt, fontsize=SMALL, va="center", ha="left", color=ns.INK)
        x += {"all": 19.0, "migrate": 22.5, "nest": 0}[f]
    kx.plot([0.0, 3.4], [4.4, 4.4], color=ns.INK2, lw=0.9)
    kx.text(4.6, 4.4, "lines, 95% confidence intervals; colour, the design in the row label", fontsize=SMALL,
            va="center", ha="left", color=ns.INK)


def panel_c(ax, conf):
    designs = [("solitary", "Solitary", None), ("bee", "Bee", ns.COL["bee"]),
               ("board", "Board", None), ("hierarchy", "Coordinator", ns.COL["coordinator"]),
               ("roost-v3", "Mosaic", ns.COL["Mosaic"])]
    if SORT_COLUMNS:                 # v45: the same rule as panel a, on b's own all-missions row
        designs = ([r for r in designs if r[0] == "hierarchy"] +
                   sorted([r for r in designs if r[0] != "hierarchy"], key=lambda r: -conf["24 standard missions"][r[0]]))
    keys = [(k, n) for k, n in FAM] + [("24 standard missions", "All 24 missions"),
                                        ("nest-k7-liars", "Lying scouts"), ("trail-block-early", "Trail blocked early")]
    M = np.array([[100 * conf[k][d] for d, _, _ in designs] for k, _ in keys])
    heat(ax, M, [n for _, n in keys], [n for _, n, _ in designs], [c for _, _, c in designs], sep=4)
    ax.axhline(4.5, color="white", lw=3.0, zorder=4)


def panel_d(ax, r4):
    conds = [("informed", "Gene meanings shown"), ("blind2", "Genes anonymized"), ("deceptive", "Misleading dynamics")]
    meths = [("A", "Classical evolution, no LLM", ns.INK, "o", True),
             ("DBIO", "Designer + biological operators", ns.INK3, "s", False),
             ("GATED-v2", "Designer + gated operators", ns.INK3, "^", False)]
    ns.zero(ax, axis="x", color=ns.INK3, lw=0.5)
    y, ticks, labs, heads = 0, [], [], []
    for c, cn in conds:
        heads.append((y, cn))
        y += 1.05                 # check round 1: a little more air under each group heading (0.9 to 1.05)
        for m, mn, col, mk, filled in meths:
            d = r4["minus_D"][f"{m}|{c}"]
            # v35: no shading for test status (legends and figures do not mark it; Methods and Supplementary Data 1 do)
            ns.dot_ci(ax, y, 100 * d["mean"], 100 * d["lo"], 100 * d["hi"], col, marker=mk, size=3.3,
                      filled=filled)
            ticks.append(y)
            labs.append((mn, col, mk, filled))
            y += 1
        y += 0.6                  # check round 2: more air between the three groups (0.35 to 0.6)
    for yy, cn in heads:
        ax.text(LABEL_X, yy + 0.15, cn, fontsize=SMALL, ha="left", va="center", color=ns.INK2, fontweight="bold",
                transform=ax.get_yaxis_transform())
    # check round 1: method labels left-aligned under their group headings, as one list
    ax.set_yticks(ticks)
    ax.set_yticklabels([])
    for yy, (lab, col, mk, filled) in zip(ticks, labs):
        # v36 model check: each method label starts with its marker, so the shapes are keyed where they are read
        ax.plot([LABEL_X + 0.016], [yy], marker=mk, ms=3.0, mfc=col if filled else "white", mec=col, mew=0.7, lw=0,
                transform=ax.get_yaxis_transform(), clip_on=False)
        ax.text(LABEL_X + 0.05, yy, lab, fontsize=SMALL, ha="left", va="center", color=ns.INK,
                transform=ax.get_yaxis_transform())
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y - 0.2, -0.6)
    ax.set_xlim(-3.05, 3.2)
    ax.set_xticks([-2, -1, 0, 1, 2, 3])
    ax.set_xticklabels(["−2", "−1", "0", "+1", "+2", "+3"])
    ax.set_xlabel("Minus the LLM designer (fitness points)")
    d = r4["minus_D"]["A|deceptive"]
    ax.annotate(f"+{100 * d['mean']:.1f}", (100 * d["hi"], ticks[6]), xytext=(3.5, 0), textcoords="offset points",
                fontsize=SMALL, va="center", color=ns.INK)


def key_d(kx):
    """v36: what the marks of d are, in one strip above the rows"""
    kx.set_xlim(0, 77)
    kx.set_ylim(3, 0)
    kx.axis("off")
    kx.plot([0.0, 3.4], [1.5, 1.5], color=ns.INK2, lw=0.9)
    kx.text(4.6, 1.5, "lines, 95% confidence intervals; 0, the LLM designer's best design", fontsize=SMALL,
            va="center", ha="left", color=ns.INK)


def figure(org, fam, ko, conf, r4):
    ns.apply()
    plt.rcParams.update({"xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "legend.fontsize": SMALL})
    HH = 120.0                     # v36: 116.5 to 120 mm, room for the keys of b and d and the note under c
    W, H = ns.DOUBLE, HH * ns.MM
    fig = plt.figure(figsize=(W, H))

    def rect(x, y, w, h):          # millimetres from the top left
        return [x / 183, 1 - (y + h) / HH, w / 183, h / HH]

    def head(x, y, letter, text):
        fig.text(x / 183, 1 - y / HH, letter, fontsize=8, fontweight="bold", va="baseline", ha="left")
        ns.lead(fig, (x + 4) / 183, 1 - y / HH, text, va="baseline")    # v35b: bold two- or three-word label

    ax = fig.add_axes(rect(25, 14, 64, 38))
    panel_a(ax, org, fam)
    head(1, 4, "a", "**Small teams.** The coordinator scored highest in three of four families")   # check round 2: model count in the legend
    fig.text(89 / 183, 1 - 54.5 / HH, "boxed, highest score in each row", fontsize=SMALL,
             ha="right", va="baseline", color=ns.INK2)          # v28: the box key stated on the panel
    # v36: the coloured bars over the column names are explained where they are drawn
    fig.text(89 / 183, 1 - 57.2 / HH, "bar under a name, that design's colour in all figures", fontsize=SMALL,
             ha="right", va="baseline", color=ns.INK2)

    ax = fig.add_axes(rect(133, 15, 45, 37))     # check round 2: b and d end 2 mm further from the edge (+1.6 sat
    style = panel_b(ax, ko)                      # 3 mm from it); v36: 3 mm lower for the key strip
    key_b(fig.add_axes(rect(101, 7.0, 77, 6)), style)
    head(97, 4, "b", "**Rule knockouts.** Removing one rule changed migration most")

    DY = 3.0                       # v36: c and d 1.5 mm further down, under the two-line note of a
    ax = fig.add_axes(rect(25, 71 + DY, 52, 40))
    panel_c(ax, conf)
    fig.text(77 / 183, 1 - (71 + DY + 43.0) / HH, "boxed and bars under names, as in a", fontsize=SMALL, ha="right",
             va="baseline", color=ns.INK2)      # v36
    head(1, 61 + DY, "c", "**Held-out tests.** Mosaic scored highest over the 24 standard missions")   # v35b: finding; seeds and models in the legend
    ns.colorbar(fig, ax.images[0], rect(80, 71 + DY, 1.6, 40), label="Score (0 to 100)", ticks=[40, 60, 80, 100],
                size=SMALL)
    # v30: the one colour scale serves both heatmaps; said where the bar is
    # check round 1: centred over the bar and its tick labels, and 1.5 mm higher (it sat on the bar's top end)
    # check round 2: the panel letters in bold, as in the legends (mathtext set to the figure's sans face)
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                         "mathtext.bf": "Liberation Sans:bold"})
    fig.text(83.0 / 183, 1 - (67.5 + DY) / HH, "Shared scale\nfor $\\mathbf{a}$ and $\\mathbf{c}$", fontsize=SMALL,
             ha="center", va="baseline", color=ns.INK, linespacing=1.1)

    key_d(fig.add_axes(rect(101, 65.6 + DY, 77, 3)))
    ax = fig.add_axes(rect(133, 69.5 + DY, 45, 35.5))
    panel_d(ax, r4)
    head(97, 61 + DY, "d", "**Search methods.** Classical evolution beat the designer in a misleading world")
    return fig


def results_block(r4):
    lab = {"A": "classical evolution (A)", "DBIO": "designer with biological operators (DBIO)",
           "GATED-v2": "designer with gated operators (GATED-v2)"}
    out = [R4_HEAD, "",
           "Mean over the 14 units (world pair x line) of each method's line winner minus the designer D's on the "
           "same held-out worlds, with the 95% bootstrap interval over units (10,000 resamples); computed by "
           "scripts/nature_fig_supp_round4.py from experiments/nc/evo_methods4 and plotted in the NatureEnv figure "
           "of the main text. A runs once in each pair's plain world, which serves INFORMED and BLIND.", "",
           "| method | INFORMED | BLIND | DECEPTIVE |", "|---|---|---|---|"]
    for m in ("A", "DBIO", "GATED-v2"):
        cells = []
        for c in ("informed", "blind2", "deceptive"):
            d = r4["minus_D"][f"{m}|{c}"]
            cells.append(f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")
        out.append(f"| {lab[m]} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-results", action="store_true")
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    r4 = json.loads(R4.read_text())
    if a.write_results:
        text = RES.read_text()
        block = results_block(r4)
        if R4_HEAD in text:
            i = text.index(R4_HEAD)
            ends = [k for k in (text.find("\n### ", i + 1), text.find("\n## ", i + 1)) if k != -1]
            j = min(ends) if ends else len(text)
            text = text[:i] + block + "\n" + text[j + 1:]
        else:
            k = text.index("### The operator (Gemini 4 Argon) by condition")
            text = text[:k] + block + "\n" + text[k:]
        RES.write_text(text)
        print("wrote", R4_HEAD)
    org, fam, ko, conf = load()
    fig = figure(org, fam, ko, conf, r4)
    ns.lint(fig)
    ns.save(fig, NAME, outdir=a.outdir or None, tight=False)


if __name__ == "__main__":
    main()
