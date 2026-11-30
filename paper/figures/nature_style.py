"""Shared figure style for the Nature draft (paper_nature): one look for every main and Extended Data figure.

Follows Nature's artwork guide (research-figure-guide.nature.com; checked 2026-11-04): sans-serif type of 5 to 7 pt
(panel letters 8 pt bold, upright, lower case), figures 89 mm or 183 mm wide and at most 170 mm tall, lines of 0.25 to
1 pt, axis lines with tick marks and units in parentheses, no background gridlines, no patterns or drop shadows, editable
text (pdf.fonttype 42), and black text with keylines or coloured marks rather than coloured text. Colour follows the
design in every figure (validated for colour-vision deficiency with the dataviz validator: the four design hues, worst
all-pairs dE 11.7 deutan, 17.4 normal vision; with the tool-using coordinator's vermillion added, worst 11.7 deutan and
15.9 normal), greys for designs that are not the subject of a panel, direct labels, and no dual axes.

    import nature_style as ns
    ns.apply()
    fig = plt.figure(figsize=(ns.DOUBLE, 120 * ns.MM))
    ...
    ns.letter(ax, "a"); ns.headline(ax, "The centre falls behind as the team grows")
    ns.label(ax, (x, y), "Gemini 2.5 Flash-Lite", (x2, y2))      # black text, thin keyline to the mark
    ns.callout(ax, (x, y), (x2, y2), "+33.6 points with the tool", ns.COL["tool-using coordinator"])
    ns.lint(fig); ns.save(fig, "nat_fig3_centre")

Everything that existed before (COL, MODEL_RAMP, MARK, INK, INK2, INK3, RULE, apply, letter, title, zero, ygrid, dot_ci,
end_label, save) keeps its name and call signature, so older figure scripts still run.
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
from pathlib import Path

import nsw_display  # noqa: F401  (figure text shows NatureSwarm)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = paper_root()
FIGDIR = fig_out()
# NATURE_FIG_STYLE=nmi draws the Nature Machine Intelligence variant of a figure: the same panels and values in a more
# restrained look (panel headlines in regular weight, no hatching or decorative bars), saved as <name>_nmi so that the
# Nature Communications figures stay as released. See paper_nmi/notes/figure_design_v5.md.
import os  # noqa: E402
NMI = os.environ.get("NATURE_FIG_STYLE", "") == "nmi"
TITLE_WEIGHT = "normal" if NMI else "bold"
MM = 1 / 25.4
SINGLE, ONEHALF, DOUBLE = 89 * MM, 120 * MM, 183 * MM
MAXH = 170 * MM                                       # tallest main figure that leaves room for the legend

# Colour follows the design in every figure. The four designs that carry the story have hues; the rest are greys
# that always come with a direct label or a marker shape.
COL = {
    "coordinator": "#6b4fb5",
    "Mosaic": "#c2185b",
    "threshold": "#1f8fbf",          # the fixed threshold drones
    "bee": "#e0a100",
    "two-level coordinator": "#b3a3dc",
    "board": "#7d7d7d",
    "broadcast": "#5c5c5c",
    "solitary": "#9a9a9a",
    "ant": "#6e6e6e",
    "flock": "#b4b4b4",
    "router": "#e07b39",
    "evolved": "#8e1240",            # evolved Mosaic winners (a darker step of the Mosaic hue)
    # centres with better bookkeeping (competent-centre and planner-tool studies)
    "state-table coordinator": "#7d7d7d",
    "sharded coordinator": "#7d7d7d",
    "tool-using coordinator": "#d55e00",      # vermillion (Wong 2011); passes the validator with the four design hues
    "greedy planner": "#222222",
    "best decentralized design": "#1f8fbf",   # the threshold hue: at 16 drones and more the best cell is mostly theirs
    "Mosaic, neighbour-only": "#8e1240",
}
# Coordinator run by models of increasing strength: one hue, light to dark. Re-stepped on 2026-11-04 so that the light
# end clears the white surface (validator, ordinal: light-end contrast 2.46:1, monotone lightness, adjacent dL >= 0.06;
# the previous light end #cdc3ea failed at 1.67:1). Gemini 2.5 Flash-Lite keeps the coordinator hue itself.
MODEL_RAMP = {"gpt-oss 20B": "#ad9be0", "Gemini 3.1 Flash-Lite": "#8a70cc", "Gemini 2.5 Flash-Lite": "#6b4fb5",
              "Gemini 4 Argon": "#33236f"}
MODEL_MARK = {"gpt-oss 20B": "v", "Gemini 3.1 Flash-Lite": "s", "Gemini 2.5 Flash-Lite": "o", "Gemini 4 Argon": "*"}
MODEL_ORDER = ["gpt-oss 20B", "Gemini 3.1 Flash-Lite", "Gemini 2.5 Flash-Lite", "Gemini 4 Argon"]   # weak to strong
MARK = {"coordinator": "o", "Mosaic": "D", "threshold": "^", "bee": "s", "solitary": "o", "broadcast": "v",
        "board": "P", "ant": "<", "flock": ">", "two-level coordinator": "o", "router": "h", "evolved": "D",
        "state-table coordinator": "o", "sharded coordinator": "s", "tool-using coordinator": "P",
        "greedy planner": "X", "best decentralized design": "^", "Mosaic, neighbour-only": "D"}
INK, INK2, INK3 = "#222222", "#555555", "#8a8a8a"     # text, secondary text, muted
RULE = "#cfcfcf"                                     # hairline reference lines
# Regime tints (backgrounds only; text on them stays black): centre ahead, local rules ahead, neutral
TINT = {"centre": "#efeaf8", "local": "#e6f2f8", "neutral": "#f4f4f4", "tool": "#fbece2"}

# ---- Nature Machine Intelligence variant, second design round (release v14; paper_nmi/notes/figure_design_v14.md).
# The hue of every design stays as in Fig. 1 and the Supplementary Information. What changes is everything around it:
# large fills are tints, shaded windows and "not run" cells share one cool neutral, score tables use a light ramp on
# which every numeral is dark, and change tables run from terracotta through white to teal.
NEUTRAL = "#f1f3f6"          # shaded windows, cells that were not run, zoom frames
NEUTRAL2 = "#e3e7ec"         # hairlines on NEUTRAL, quiet reference rules
COOLGREY = "#aab2bd"         # quiet bars and marks that carry no design
SEQ_STOPS = ["#f4f6fa", "#dde5ef", "#bdccde", "#96aecb", "#6e8db2"]                       # scores, low to high
DIV_STOPS = ["#b4472f", "#dd8667", "#f4cdbd", "#f8f8f8", "#bfe3dc", "#4fb3a4", "#12907d"]   # change: loss, none, gain
AXIS = "#3d434b"             # axis lines and tick marks: a dark grey that sits behind the data


def tint(col, t):
    """the colour mixed with white: t = 1 is the colour itself, t = 0 is white"""
    r, g, b = matplotlib.colors.to_rgb(col)
    return matplotlib.colors.to_hex((1 - t + t * r, 1 - t + t * g, 1 - t + t * b))


def seq_cmap():
    return matplotlib.colors.LinearSegmentedColormap.from_list("nmi_seq", SEQ_STOPS)


def div_cmap(vmin, vmax):
    """diverging map whose white sits at zero when used with TwoSlopeNorm(vmin, 0, vmax): the loss side takes the
    first four stops, the gain side the last four"""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("nmi_div", list(zip([0, 1 / 6, 1 / 3, 0.5, 2 / 3, 5 / 6, 1.0], DIV_STOPS)))


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.5, "axes.labelsize": 6.5, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 5,
        "axes.labelpad": 2.5, "axes.linewidth": 0.5, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "xtick.minor.size": 1.2, "ytick.minor.size": 1.2, "xtick.major.pad": 1.6, "ytick.major.pad": 1.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "lines.linewidth": 1.0, "lines.markersize": 3.2, "lines.markeredgewidth": 0.6, "errorbar.capsize": 0,
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2,
        "legend.labelspacing": 0.3, "legend.columnspacing": 1.0, "hatch.linewidth": 0.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300, "figure.dpi": 150,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def letter(ax, s, x=-0.16, y=1.02):
    """bold lower-case panel letter at the top left of an axes (in axes coordinates)"""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left", color=INK)


def title(ax, s):
    """short panel title in regular weight, left-aligned (the figure legend carries the detail)"""
    ax.set_title(s, fontsize=6.5, fontweight="normal", color=INK2, loc="left", pad=4)


def headline(ax, s, pad=4, size=6.5, x=None):
    """a panel title that states the panel's conclusion: black, regular weight, left-aligned. With x (axes
    coordinates) the title starts there instead of at the left spine, so that it can line up with the panel letter."""
    if x is None:
        ax.set_title(s, fontsize=size, fontweight="normal", color=INK, loc="left", pad=pad)
    else:
        ax.text(x, 1.0, s, transform=ax.transAxes, fontsize=size, color=INK, ha="left", va="bottom")


def zero(ax, axis="y", value=0.0, color=None, lw=0.6, ls="-", z=0):
    """hairline reference line"""
    (ax.axhline if axis == "y" else ax.axvline)(value, color=color or RULE, lw=lw, ls=ls, zorder=z)


def ygrid(ax):
    """kept for older scripts; Nature's guide asks for no background gridlines, so new figures do not use it"""
    ax.yaxis.grid(True, color="#ececec", lw=0.4)
    ax.set_axisbelow(True)


def dot_ci(ax, y, m, lo, hi, color, marker="o", size=3.4, lw=0.9, filled=True, z=3):
    """horizontal point estimate with a thin interval line"""
    ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=z)
    ax.plot([m], [y], marker=marker, ms=size, color=color, mfc=color if filled else "white", mec=color, mew=0.8,
            zorder=z + 1, lw=0)


def end_label(ax, x, y, text, color, dx=4, dy=0, ha="left", size=6):
    """direct label at the end of a line (offset in points); older scripts pass the series colour"""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", color=color, fontsize=size,
                va="center", ha=ha)


def lead(fig, x, y, text, size=6.5, va="top", linespacing=1.18, color=INK, **kw):
    """Two-tier panel title in figure fractions: a bold label of two or three words, then the finding in regular
    weight on the same line (Biomni's benchmark-card idea, v35). The label is marked in the text as "**Label.** rest";
    text without the marker is drawn as one regular title. A finding that runs over several lines continues at x."""
    base = dict(fontsize=size, va=va, ha="left", color=color, linespacing=linespacing, **kw)
    if not text.startswith("**") or "**" not in text[2:]:
        return fig.text(x, y, text, **base)
    j = text.index("**", 2)
    lab, rest = text[2:j], text[j + 2:].lstrip(" ")
    t0 = fig.text(x, y, lab, fontweight="bold", **base)
    if not rest:
        return t0
    R = fig.canvas.get_renderer()
    bb = t0.get_window_extent(R)
    x1 = (bb.x1 + 0.32 * size / 72 * fig.dpi) / fig.bbox.width
    if va != "baseline":           # put label and finding on one baseline (top alignment differs with the glyphs)
        fp = t0.get_fontproperties()
        desc = max(R.get_text_width_height_descent(s_, fp, ismath=False)[2] for s_ in (lab, "lp"))
        yb = (bb.y0 + desc) / fig.bbox.height
        t0.set_y(yb)
        t0.set_va("baseline")
        base["va"] = "baseline"
        y = yb
    first, _, more = rest.partition("\n")
    t1 = fig.text(x1, y, first, **base)
    if more:
        dy = size * linespacing / 72 / fig.get_size_inches()[1]
        fig.text(x, y - dy, more, **base)
    return t1


def polish(fig, outward=2.0, skip=()):
    """Second NMI round: every plot with a left and a bottom axis gets the same quiet frame (dark-grey axis lines and
    ticks of 0.5 pt, moved 2 pt outward so that marks at the edge of the range do not sit on the frame)."""
    for ax in fig.axes:
        if ax in skip or not ax.axison or ax.images or ax.spines["top"].get_visible():
            continue          # frames (maps, matrices, insets) keep their own look
        for side, sp in ax.spines.items():
            if not sp.get_visible():
                continue
            sp.set_color(AXIS)
            sp.set_linewidth(0.5)
            if side in ("left", "bottom") and outward and ax.spines["left"].get_visible() \
                    and ax.spines["bottom"].get_visible():
                sp.set_position(("outward", outward))
        ax.tick_params(which="both", color=AXIS, width=0.5)


def end_labels(ax, x_end, items, x_text, gap, lo=None, hi=None, size=5.8, log=False, stub=None, color=None,
               linespacing=1.05):
    """Direct labels at the right of a set of curves, in one column and one style: black text at x_text (data
    coordinates, drawn outside the axes), kept at least gap apart, each joined to its curve end by a hairline that
    runs level into the label (an elbow), so that no two leaders cross at odd angles. items: [(y, text), ...];
    with log the spacing is in log10 of y. Returns the label positions."""
    ys = [np.log10(y) if log else y for y, _ in items]
    lo_, hi_ = (np.log10(lo) if log and lo else lo), (np.log10(hi) if log and hi else hi)
    # a label of two lines needs more room: positions in units of one line pitch, then back
    nl = [t.count("\n") + 1 for _, t in items]
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [0.0] * len(ys)
    prev = None
    for i in order:                                  # upward pass
        p = ys[i]
        if prev is not None:
            p = max(p, pos[prev] + gap * (nl[i] + nl[prev]) / 2)
        pos[i] = p
        prev = i
    if hi_ is not None and pos[order[-1]] > hi_:     # push back down from the top
        pos[order[-1]] = hi_
        for a_, b_ in zip(order[-2::-1], order[:0:-1]):
            pos[a_] = min(pos[a_], pos[b_] - gap * (nl[a_] + nl[b_]) / 2)
    if lo_ is not None and pos[order[0]] < lo_:
        pos[order[0]] = lo_
        for a_, b_ in zip(order[1:], order[:-1]):
            pos[a_] = max(pos[a_], pos[b_] + gap * (nl[a_] + nl[b_]) / 2)
    out = []
    stub = stub if stub is not None else x_end + 0.55 * (x_text - x_end)
    for (y, text), p in zip(items, pos):
        yl = 10 ** p if log else p
        ax.annotate(text, (x_text, yl), fontsize=size, ha="left", va="center", color=color or INK,
                    annotation_clip=False, linespacing=linespacing)
        ax.plot([x_end, stub, x_text - 0.12 * (x_text - x_end)], [y, yl, yl], color=INK3, lw=0.35, clip_on=False,
                zorder=2, solid_joinstyle="round")
        out.append(yl)
    return out


# ----------------------------------------------------------------------------- labels and callouts (black text)
def label(ax, xy, text, xytext=None, offset=None, size=5.8, ha="left", va="center", keyline=True, color=INK,
          coords="data", z=6, weight="normal", line_color=None):
    """Black text label for a mark. xytext: label position in data coordinates; offset: (dx, dy) in points from xy.
    keyline: a thin line from the label to the mark (Nature: 'keylines pointing to black text labels')."""
    kw = dict(fontsize=size, ha=ha, va=va, color=color, zorder=z, annotation_clip=False, fontweight=weight)
    if offset is not None:
        kw.update(xytext=offset, textcoords="offset points")
    elif xytext is not None:
        kw.update(xytext=xytext, textcoords=coords)
    else:
        kw.update(xytext=(0, 0), textcoords="offset points")
    if keyline and (offset is not None or xytext is not None):
        kw["arrowprops"] = dict(arrowstyle="-", color=line_color or INK3, lw=0.4, shrinkA=1.0, shrinkB=2.0)
    return ax.annotate(text, xy, **kw)


def callout(ax, xy, xytext, text, color=INK2, size=5.8, ha="left", va="center", arrow=True, coords="data",
            box=True, z=7, rad=0.0, lw=0.5):
    """A boxed statement of a conclusion with an arrow to the evidence: black text, a thin border in the colour of
    the subject, white fill (so it stays readable on a regime tint)."""
    kw = dict(xytext=xytext, textcoords=coords, fontsize=size, ha=ha, va=va, color=INK, zorder=z,
              annotation_clip=False, linespacing=1.15)
    if box:
        kw["bbox"] = dict(boxstyle="round,pad=0.28,rounding_size=0.18", fc="white", ec=color, lw=lw)
    if arrow:
        kw["arrowprops"] = dict(arrowstyle="-|>", color=color, lw=0.6, mutation_scale=5, shrinkA=0, shrinkB=2.5,
                                connectionstyle=f"arc3,rad={rad}")
    return ax.annotate(text, xy, **kw)


def regime(ax, x0, x1, y0, y1, color, name=None, where="tl", size=6.2, pad=(0.012, 0.025), z=0, weight="bold",
           name_color=INK):
    """Shade a regime (data coordinates; x0..x1 by y0..y1) and write its name in one corner of the shaded area.
    where: two letters, t/b for top or bottom and l/r for left or right."""
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=color, ec="none", zorder=z))
    if name:
        tr = ax.transData
        inv = ax.transAxes.inverted()
        (ax0, ay0), (ax1, ay1) = inv.transform(tr.transform((x0, y0))), inv.transform(tr.transform((x1, y1)))
        tx = (ax0 + pad[0]) if where[1] == "l" else (ax1 - pad[0])
        ty = (ay1 - pad[1]) if where[0] == "t" else (ay0 + pad[1])
        ax.text(tx, ty, name, transform=ax.transAxes, ha="left" if where[1] == "l" else "right",
                va="top" if where[0] == "t" else "bottom", fontsize=size, fontweight=weight, color=name_color,
                zorder=z + 5, linespacing=1.1)


def spread(ys, gap, lo=None, hi=None):
    """Positions for end labels: keep their order, push them at least gap apart, and keep them inside [lo, hi]."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [float(ys[i]) for i in order]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + gap)
    if hi is not None and pos and pos[-1] > hi:
        pos[-1] = hi
        for k in range(len(pos) - 2, -1, -1):
            pos[k] = min(pos[k], pos[k + 1] - gap)
    if lo is not None and pos and pos[0] < lo:
        pos[0] = lo
        for k in range(1, len(pos)):
            pos[k] = max(pos[k], pos[k - 1] + gap)
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def log2_axis(ax, ticks, labels=None, axis="x", lim=None):
    """log2 axis with the given ticks and plain labels, minor ticks off"""
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log", base=2)
    (ax.set_xticks if axis == "x" else ax.set_yticks)(ticks)
    (ax.set_xticklabels if axis == "x" else ax.set_yticklabels)(labels or [str(t) for t in ticks])
    ax.minorticks_off()
    if lim:
        (ax.set_xlim if axis == "x" else ax.set_ylim)(*lim)


def kfmt(v):
    """1,000 -> '1k', 12,540 -> '12.5k'"""
    return f"{v / 1000:.0f}k" if v >= 1000 and abs(v / 1000 - round(v / 1000)) < 1e-9 else (
        f"{v / 1000:.1f}k" if v >= 1000 else f"{v:.0f}")


# ----------------------------------------------------------------------------- heatmaps
def heatmap(ax, M, cmap, norm, row_labels=None, col_labels=None, annotate=None, fmt="{:.0f}", size=5.4,
            light_text=0.55, grid_color="white", grid_lw=0.6):
    """Matrix as cells with optional annotations (annotate: matrix of numbers or strings, or True to use M). Text
    turns white on dark cells (normalized value above light_text)."""
    M = np.asarray(M, float)
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    r, c = M.shape
    ax.set_xticks(range(c))
    ax.set_yticks(range(r))
    ax.set_xticklabels(col_labels if col_labels is not None else [""] * c)
    ax.set_yticklabels(row_labels if row_labels is not None else [""] * r)
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, c, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, r, 1), minor=True)
    ax.grid(which="minor", color=grid_color, lw=grid_lw)
    ax.tick_params(which="minor", length=0)
    if annotate is not None:
        A = M if annotate is True else annotate
        for i in range(r):
            for j in range(c):
                v = A[i][j]
                if v is None or (isinstance(v, float) and not np.isfinite(v)):
                    continue
                s = v if isinstance(v, str) else fmt.format(v)
                x = M[i, j]
                # v42 (art review): white or ink by the contrast against the cell's own colour (WCAG relative
                # luminance), not by the normalized value, so that no number is dark on dark or white on light
                dark = np.isfinite(x) and text_on_dark(im.cmap(im.norm(x)))
                ax.text(j, i, s, ha="center", va="center", fontsize=size, color="white" if dark else INK)
    return im


def _lum(rgb):
    def ch(c):
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (ch(float(c)) for c in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def text_on_dark(rgba):
    """True if white text contrasts more than ink (#222222) with a fill of this colour"""
    L = _lum(rgba)
    ink = _lum(matplotlib.colors.to_rgb(INK))
    return (1.05 / (L + 0.05)) > ((L + 0.05) / (ink + 0.05))


def colorbar(fig, im, rect, label=None, ticks=None, ticklabels=None, orientation="vertical", size=5.6):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cax, orientation=orientation, ticks=ticks)
    cb.outline.set_linewidth(0.4)
    cax.tick_params(labelsize=size, width=0.4, length=1.6, pad=1.2)
    if ticklabels is not None:
        (cb.ax.set_yticklabels if orientation == "vertical" else cb.ax.set_xticklabels)(ticklabels)
    if label:
        cb.set_label(label, fontsize=size, labelpad=2)
    return cb


# ----------------------------------------------------------------------------- checks and saving
def lint(fig, min_pt=5.0, max_pt=7.0, letter_pt=8.0, max_w=DOUBLE, max_h=MAXH, quiet=False):
    """Check a figure against Nature's artwork rules before saving: text between 5 and 7 pt (panel letters 8 pt),
    canvas at most 183 mm wide and 170 mm tall, and no text outside the canvas. Returns the list of problems."""
    probs = []
    w, h = fig.get_size_inches()
    if w > max_w + 1e-6:
        probs.append(f"width {w / MM:.0f} mm > {max_w / MM:.0f} mm")
    if h > max_h + 1e-6:
        probs.append(f"height {h / MM:.0f} mm > {max_h / MM:.0f} mm")
    fig.canvas.draw()
    R = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    skip = set()                                   # tick labels of ticks outside the view limits are never drawn
    for ax in fig.axes:
        for axis, (v0, v1) in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(v0, v1), max(v0, v1)
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - 1e-9 <= tk.get_loc() <= hi + 1e-9:
                    skip.update({id(tk.label1), id(tk.label2)})
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip() or id(t) in skip:
            continue
        s = t.get_fontsize()
        if abs(s - letter_pt) < 1e-6 and t.get_fontweight() in ("bold", 700):
            continue
        if s < min_pt - 1e-6 or s > max_pt + 1e-6:
            probs.append(f"text {t.get_text()[:30]!r} at {s:.1f} pt")
        bb = t.get_window_extent(R)
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1:
            probs.append(f"text {t.get_text()[:30]!r} outside the canvas")
    if not quiet:
        for p in probs:
            print("lint:", p)
    return probs


# round 26 (author, 23 November 2026): the NatureSwarm settings are named network-wide sharing and neighbour sharing
# (were whole-network relay and neighbour relay); "relay" stays only for radios that pass messages through other drones
RELABEL = [("Whole-network relay", "Network-wide sharing"), ("whole-network relay", "network-wide sharing"),
           ("Neighbour-only relay", "Neighbour sharing"), ("neighbour-only relay", "neighbour sharing"),
           ("Neighbour relay", "Neighbour sharing"), ("neighbour relay", "neighbour sharing"),
           ("team-wide relay", "network-wide sharing"), ("Team-wide relay", "Network-wide sharing"),
           ("whole network", "network-wide")]


def relabel(fig):
    """apply RELABEL to every text of a figure before it is saved (NMI figures)"""
    import matplotlib.text as mtext
    import matplotlib.ticker as mticker

    def sub(s):
        for a, b in RELABEL:
            s = s.replace(a, b)
        return s
    for ax in fig.axes:              # tick labels set with set_*ticklabels are redrawn from a FixedFormatter
        for axis in (ax.xaxis, ax.yaxis):
            f = axis.get_major_formatter()
            if isinstance(f, mticker.FixedFormatter):
                f.seq = [sub(str(s)) for s in f.seq]
    for obj in fig.findobj(mtext.Text):
        s = obj.get_text()
        if s and ("relay" in s or "whole network" in s):
            for a, b in RELABEL:
                s = s.replace(a, b)
            obj.set_text(s)


def save(fig, name, outdir=None, tight=True):
    """PDF (vector, editable text) and PNG (300 dpi). tight=False keeps the exact canvas size (for figures laid out in
    figure fractions to the final 183 mm width)."""
    out = fig_out(outdir) if outdir else FIGDIR
    if NMI:
        import nmi_declutter          # round 36: in-panel notes moved to the legends
        nmi_declutter.apply(fig, name)
        name += "_nmi"
        relabel(fig)
    with plt.rc_context({"savefig.bbox": "tight" if tight else "standard"}):
        fig.savefig(out / f"{name}.pdf")
        fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", out / name)
