"""Pictograms for the result figures (Figs 2 to 8), drawn with matplotlib in the visual language of Fig. 1.

Fig. 1 (scripts/nature_fig1_overview.py) is drawn shape by shape with python-pptx (scripts/make_fig_pptx.py). The
result figures are matplotlib figures, so the same icons are re-drawn here with the same geometry and the same hex
colours: the language-model agent as a chip with pins, the quadcopter drone, the base station, victims, Mosaic's
shared record, the greedy planner's gear and state table, case documents, pastel boxes and the column tints. A
setup panel is a small canvas in millimetres (y pointing down, as in the pptx source), so shapes keep Fig. 1's
proportions at any panel size.

    import nature_picto as P
    cv = P.canvas(fig, [x, y, w, h], 60, 40)       # an axes whose data units are millimetres, y down
    P.box(cv, 1, 1, 58, 38, fill=P.BG_A)
    P.agent(cv, 10, 10, 3.0); P.drone(cv, 20, 10, 3.3); P.base_station(cv, 30, 14, 6)
    P.trace(cv, 2, 2, 56, header, lines)            # a real text excerpt with key words coloured

No number is drawn here: every value a figure prints comes from its own script's parser.
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import math

import matplotlib.patches as mpatches
import numpy as np
from matplotlib.path import Path as MPath

# ----------------------------------------------------------------------------- Fig. 1 palette (make_fig_pptx.py)
INK, MUTED, FAINT, RULE = "#1F1F1F", "#6B6B6B", "#A8A8A8", "#D6D6D6"
TILE = "#F5F5F2"
DRONE = "#34495E"
RADIO = "#1F8FA6"
VICTIM = "#C0392B"
FIRE, FIRE_LIGHT = "#E8743B", "#FCE3CC"
GOOD = "#3C8D5A"
RUBBLE, RUBBLE_EDGE = "#C9C9C4", "#8E8E88"
BEE = "#E0A100"
COORD = "#6B4FB5"          # PAL["hierarchy"]
MOSAIC = "#C2185B"         # PAL["roost"], the house Mosaic colour
MOSAIC_TXT = "#A0134B"
MOSAIC_NB = "#8E1240"      # neighbour-only Mosaic (a darker step of the Mosaic hue, as ns.COL)
THRESH = "#1F8FBF"         # threshold drones in the result figures (ns.COL["threshold"])
TOOL, TOOL_TXT = "#D55E00", "#A84300"
BADGE = "#E16955"
# column backgrounds and header tints of Fig. 1 (COL_BG, COL_HEAD)
BG_A, BG_B, BG_C = "#F3F6F8", "#F2F7F5", "#FBF4F2"
HEAD_A, HEAD_B, HEAD_C = "#D7E1E9", "#CCE6DC", "#F7D4CE"
# highlight band behind Mosaic in data panels (Mosaic hue at 92% white)
MOSAIC_BAND = "#FBEAF1"
MM_PT = 72 / 25.4          # points per millimetre


def tint(hexcol, f):
    """blend a colour with white (f = 0 keeps it, f = 1 gives white)"""
    h = hexcol.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02X%02X%02X" % tuple(round(c + (255 - c) * f) for c in (r, g, b))


# ----------------------------------------------------------------------------- canvas
def canvas(fig, rect, w_mm, h_mm):
    """An axes on rect (figure fractions) whose data units are millimetres of a w_mm x h_mm drawing, y pointing down.
    The drawing is scaled to fit and centred; returns the axes (attribute mm2pt gives points per drawing mm)."""
    ax = fig.add_axes(rect)
    ax.set_xlim(0, w_mm)
    ax.set_ylim(h_mm, 0)
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.axis("off")
    fw, fh = fig.get_size_inches()
    sx = rect[2] * fw * 25.4 / w_mm
    sy = rect[3] * fh * 25.4 / h_mm
    ax.mm2pt = min(sx, sy) * MM_PT          # points per drawing millimetre
    return ax


def _lw(ax, lw):
    """line widths are given in points at scale 1 (one drawing mm = one printed mm)"""
    return lw * (ax.mm2pt / MM_PT)


def box(ax, x, y, w, h, fill=TILE, edge=None, lw=0.4, r=1.2, z=0, ls="-", alpha=1.0):
    p = mpatches.FancyBboxPatch((x + r, y + r), max(w - 2 * r, 0.01), max(h - 2 * r, 0.01),
                                boxstyle=f"round,pad={r}", fc=fill, ec=edge or "none", lw=lw if edge else 0,
                                zorder=z, ls=ls, alpha=alpha)
    ax.add_patch(p)
    return p


def rect(ax, x, y, w, h, fill="white", edge=None, lw=0.4, z=1, rot=0.0, alpha=1.0):
    if rot:
        cx, cy = x + w / 2, y + h / 2
        pts = _rot([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], cx, cy, rot)
        return poly(ax, pts, fill=fill, edge=edge, lw=lw, z=z, alpha=alpha)
    p = mpatches.Rectangle((x, y), w, h, fc=fill, ec=edge or "none", lw=lw if edge else 0, zorder=z, alpha=alpha)
    ax.add_patch(p)
    return p


def rrect(ax, x, y, w, h, r, fill="white", edge=None, lw=0.4, z=1):
    r = min(r, w / 2, h / 2)
    p = mpatches.FancyBboxPatch((x + r, y + r), max(w - 2 * r, 1e-3), max(h - 2 * r, 1e-3),
                                boxstyle=f"round,pad={r}", fc=fill, ec=edge or "none", lw=lw if edge else 0,
                                zorder=z)
    ax.add_patch(p)
    return p


def circle(ax, cx, cy, r, fill="white", edge=None, lw=0.4, z=2, ls="-", alpha=1.0):
    p = mpatches.Circle((cx, cy), r, fc=fill if fill else "none", ec=edge or "none", lw=lw if edge else 0, zorder=z,
                        ls=ls, alpha=alpha)
    ax.add_patch(p)
    return p


def poly(ax, pts, fill="white", edge=None, lw=0.4, z=2, closed=True, alpha=1.0):
    p = mpatches.Polygon(pts, closed=closed, fc=fill if fill else "none", ec=edge or "none", lw=lw if edge else 0,
                         zorder=z, alpha=alpha, joinstyle="round")
    ax.add_patch(p)
    return p


def line(ax, pts, color=INK, lw=0.5, z=2, ls="-", cap="round", alpha=1.0):
    xs, ys = zip(*pts)
    return ax.plot(xs, ys, color=color, lw=lw, zorder=z, ls=ls, solid_capstyle=cap, dash_capstyle="butt",
                   alpha=alpha)[0]


def arrow(ax, pts, color=INK, lw=0.6, z=3, head=3.0, ls="-", both=False, rad=0.0):
    """an arrow along a polyline (two points: straight or arced with rad)"""
    style = "<|-|>" if both else "-|>"
    if len(pts) == 2:
        a = mpatches.FancyArrowPatch(pts[0], pts[1], arrowstyle=style, mutation_scale=head, color=color, lw=lw,
                                     zorder=z, shrinkA=0, shrinkB=0, ls=ls, connectionstyle=f"arc3,rad={rad}",
                                     joinstyle="miter", capstyle="butt")
        ax.add_patch(a)
        return a
    line(ax, pts[:-1], color, lw, z, ls)
    return arrow(ax, pts[-2:], color, lw, z, head, ls)


def text(ax, x, y, s, size=5.6, color=INK, ha="left", va="center", bold=False, z=8, ls=1.15, italic=False,
         family=None, rot=0):
    kw = dict(fontsize=size, color=color, ha=ha, va=va, zorder=z, linespacing=ls,
              fontweight="bold" if bold else "normal", fontstyle="italic" if italic else "normal", rotation=rot)
    if family:
        kw["family"] = family
    return ax.text(x, y, s, **kw)


def _rot(pts, cx, cy, deg):
    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    return [(cx + (x - cx) * ca - (y - cy) * sa, cy + (x - cx) * sa + (y - cy) * ca) for x, y in pts]


def hexagon(ax, cx, cy, r, fill="white", edge=None, lw=0.4, z=3):
    pts = [(cx + r * math.cos(math.radians(30 + 60 * k)), cy + r * math.sin(math.radians(30 + 60 * k)))
           for k in range(6)]
    return poly(ax, pts, fill=fill, edge=edge, lw=lw, z=z)


def bezier(p0, p1, p2, n=30):
    t = np.linspace(0, 1, n)
    x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t ** 2 * p2[0]
    y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1]
    return list(zip(x, y))


# ----------------------------------------------------------------------------- Fig. 1 icons
def agent(ax, cx, cy, s=3.0, edge=DRONE, fill="white", accent=None, z=5, lw=0.45):
    """language-model agent drawn as a chip: rounded square with pins and two lines of 'text' (make_fig_pptx.agent)"""
    pin_l, pin_w = 0.17 * s, 0.075 * s
    for k in (-0.25, 0.0, 0.25):
        for (px, py, w, h) in ((cx + k * s - pin_w / 2, cy - s / 2 - pin_l, pin_w, pin_l),
                               (cx + k * s - pin_w / 2, cy + s / 2, pin_w, pin_l),
                               (cx - s / 2 - pin_l, cy + k * s - pin_w / 2, pin_l, pin_w),
                               (cx + s / 2, cy + k * s - pin_w / 2, pin_l, pin_w)):
            rect(ax, px, py, w, h, fill=edge, z=z)
    rrect(ax, cx - s / 2, cy - s / 2, s, s, 0.18 * s, fill=fill, edge=edge, lw=lw, z=z + 0.1)
    col = accent or edge
    line(ax, [(cx - 0.24 * s, cy - 0.1 * s), (cx + 0.24 * s, cy - 0.1 * s)], col, lw, z + 0.2, cap="butt")
    line(ax, [(cx - 0.24 * s, cy + 0.12 * s), (cx + 0.1 * s, cy + 0.12 * s)], col, lw, z + 0.2, cap="butt")


def drone(ax, cx, cy, s=3.0, color=DRONE, rotor="white", z=5):
    """quadcopter seen from above: crossed arms, four rotors and a central body (make_fig_pptx.drone)"""
    for ang in (45, -45):
        rect(ax, cx - 0.42 * s, cy - 0.045 * s, 0.84 * s, 0.09 * s, fill=color, z=z, rot=ang)
    for dx in (-1, 1):
        for dy in (-1, 1):
            circle(ax, cx + dx * 0.3 * s, cy + dy * 0.3 * s, 0.17 * s, fill=rotor, edge=color, lw=0.35, z=z + 0.1)
    rrect(ax, cx - 0.14 * s, cy - 0.14 * s, 0.28 * s, 0.28 * s, 0.06 * s, fill=color, z=z + 0.2)


def base_station(ax, cx, cy, s=6.0, color=DRONE, arcs=2, z=4):
    """radio mast on a small hut, with radio arcs; (cx, cy) is the foot of the mast, s its height"""
    top = (cx, cy - s)
    rect(ax, cx - 0.55 * s, cy - 0.28 * s, 0.42 * s, 0.28 * s, fill=tint(color, 0.75), edge=color, lw=0.4, z=z)
    line(ax, [(cx - 0.18 * s, cy), top, (cx + 0.18 * s, cy)], color, 0.6, z)
    for f in (0.3, 0.55, 0.78):
        hw = 0.18 * s * (1 - f)
        line(ax, [(cx - hw, cy - f * s), (cx + hw, cy - f * s)], color, 0.35, z)
    circle(ax, top[0], top[1], 0.07 * s, fill=color, z=z + 0.1)
    for k in range(arcs):
        r = 0.2 * s + k * 0.17 * s
        for a0 in (-40, 140):
            t = np.radians(np.linspace(a0, a0 + 80, 12))
            line(ax, list(zip(top[0] + r * np.cos(t), top[1] + r * np.sin(t))), RADIO, 0.45, z)


def person(ax, cx, cy, h=2.4, color=VICTIM, z=5):
    """person glyph (a victim)"""
    circle(ax, cx, cy - 0.3 * h, 0.17 * h, fill=color, z=z)
    rrect(ax, cx - 0.24 * h, cy - 0.1 * h, 0.48 * h, 0.6 * h, 0.2 * h, fill=color, z=z)


def record_card(ax, cx, cy, w, h, col=MOSAIC, rows=3, z=5):
    """Mosaic's shared record: a card with a coloured header and one row per report, fading with age"""
    x0, y0 = cx - w / 2, cy - h / 2
    rrect(ax, x0, y0, w, h, min(w, h) * 0.13, fill="white", edge=col, lw=0.45, z=z)
    hh = max(min(w, h) * 0.13, h * 0.17)
    rrect(ax, x0 + 0.15, y0 + 0.15, w - 0.3, hh, min(w, h) * 0.1, fill=col, z=z + 0.1)
    step = (h - hh) / (rows + 0.4)
    for i in range(rows):
        tc = tint(col, (0.0, 0.45, 0.72, 0.85)[i])
        ry = y0 + hh + step * (i + 0.7)
        circle(ax, x0 + 0.17 * w, ry, 0.06 * w, fill=tc, z=z + 0.2)
        line(ax, [(x0 + 0.3 * w, ry), (x0 + (0.62 - 0.1 * (i % 2)) * w, ry)], tc, 0.5, z + 0.2)
        es = min(0.13 * w, step * 0.7)
        ex = x0 + w - 0.2 * w
        rect(ax, ex - es / 2, ry - es / 2, es, es, fill="white", edge=tc, lw=0.3, z=z + 0.2)
        line(ax, [(ex - 0.3 * es, ry), (ex - 0.05 * es, ry + 0.25 * es), (ex + 0.3 * es, ry - 0.25 * es)], tc, 0.35,
             z + 0.3)


def gear(ax, cx, cy, r, color=INK, teeth=8, z=5):
    """a gear: the greedy planner (an algorithm, no language model)"""
    st = 2 * math.pi / teeth
    pts = []
    for k in range(teeth):
        a = k * st
        for da, rr in ((-0.27, r), (-0.15, r * 1.3), (0.15, r * 1.3), (0.27, r)):
            pts.append((cx + rr * math.cos(a + da * st), cy + rr * math.sin(a + da * st)))
    poly(ax, pts, fill=color, z=z)
    circle(ax, cx, cy, r * 0.42, fill="white", z=z + 0.1)


def state_table(ax, cx, cy, w, h, col=MUTED, z=5):
    """a compact table: header strip and three rows in two columns"""
    x0, y0 = cx - w / 2, cy - h / 2
    rrect(ax, x0, y0, w, h, 0.4, fill="white", edge=col, lw=0.45, z=z)
    hh = h * 0.24
    rect(ax, x0 + 0.2, y0 + 0.2, w - 0.4, hh - 0.2, fill=tint(col, 0.55), z=z + 0.1)
    for k in (1, 2):
        yk = y0 + hh + (h - hh) * k / 3
        line(ax, [(x0 + 0.4, yk), (x0 + w - 0.4, yk)], tint(col, 0.35), 0.35, z + 0.2)
    line(ax, [(x0 + w * 0.42, y0 + hh), (x0 + w * 0.42, y0 + h - 0.3)], tint(col, 0.35), 0.35, z + 0.2)


def document(ax, cx, cy, w=2.2, h=2.8, col=INK, fill="white", z=5, lines=3, lw=0.4):
    """a page with a folded corner and text lines (a case document)"""
    x0, y0 = cx - w / 2, cy - h / 2
    f = 0.32 * w
    poly(ax, [(x0, y0), (x0 + w - f, y0), (x0 + w, y0 + f), (x0 + w, y0 + h), (x0, y0 + h)], fill=fill, edge=col,
         lw=lw, z=z)
    poly(ax, [(x0 + w - f, y0), (x0 + w - f, y0 + f), (x0 + w, y0 + f)], fill=tint(col, 0.6), edge=col, lw=lw * 0.8,
         z=z + 0.1)
    for k in range(lines):
        yy = y0 + f + (h - f) * (k + 0.7) / (lines + 0.4)
        line(ax, [(x0 + 0.18 * w, yy), (x0 + (0.82 if k < lines - 1 else 0.55) * w, yy)], tint(col, 0.35), 0.35,
             z + 0.2, cap="butt")


def speech(ax, x, y, w, h, fill="white", edge=MUTED, lines=2, line_col=FAINT, z=5, tail="bl", lw=0.4):
    """speech bubble with its top-left corner at (x, y) and short grey lines for text"""
    tx = x + w * (0.25 if "l" in tail else 0.75)
    ty = y + h if "b" in tail else y
    d = 1 if "b" in tail else -1
    poly(ax, [(tx - 0.5, ty - d * 0.05), (tx + 0.1, ty + d * 0.9), (tx + 0.6, ty - d * 0.05)], fill=fill, edge=edge,
         lw=lw, z=z)
    rrect(ax, x, y, w, h, min(w, h) * 0.3, fill=fill, edge=edge, lw=lw, z=z + 0.05)
    rect(ax, tx - 0.42, ty - d * 0.3 - 0.15, 0.95, 0.35, fill=fill, z=z + 0.1)
    for k in range(lines):
        ly = y + h * (k + 1) / (lines + 1)
        line(ax, [(x + 0.18 * w, ly), (x + (0.82 if k < lines - 1 else 0.6) * w, ly)], line_col, 0.45, z + 0.2)


def cross(ax, cx, cy, r=0.8, color=VICTIM, lw=0.7, z=7):
    line(ax, [(cx - r, cy - r), (cx + r, cy + r)], color, lw, z)
    line(ax, [(cx - r, cy + r), (cx + r, cy - r)], color, lw, z)


def tick(ax, cx, cy, r=0.8, color=GOOD, lw=0.8, z=7):
    line(ax, [(cx - r, cy), (cx - 0.3 * r, cy + 0.7 * r), (cx + r, cy - 0.8 * r)], color, lw, z)


def hub(ax, cx, cy, col=COORD, dx=3.6, dy=3.4, s=2.0, n=4, z=5):
    """small coordinator (the Coordinator tile of Fig. 1b): a hub agent linked to n agents"""
    angs = [math.radians(45 + 90 * k) for k in range(4)] if n == 4 else \
        [math.radians(-90 + 360 * k / n) for k in range(n)]
    ring = [(cx + dx * math.cos(a) * 1.414 if n == 4 else cx + dx * math.cos(a),
             cy + dy * math.sin(a) * 1.414 if n == 4 else cy + dy * math.sin(a)) for a in angs]
    for p in ring:
        d = math.hypot(p[0] - cx, p[1] - cy)
        ux, uy = (p[0] - cx) / d, (p[1] - cy) / d
        arrow(ax, [(cx + ux * s * 0.85, cy + uy * s * 0.85), (p[0] - ux * s * 0.75, p[1] - uy * s * 0.75)], col, 0.4,
              z, head=2.2, both=True)
    for p in ring:
        agent(ax, *p, s, z=z + 1)
    agent(ax, cx, cy, s * 1.12, fill=tint(col, 0.75), z=z + 1)
    return ring


def mosaic_tile(ax, cx, cy, col=MOSAIC, dx=3.8, dy=3.0, s=2.0, z=5):
    """small Mosaic: four agents reading and writing a shared record in the middle"""
    rw, rh = 3.8, 3.3
    ring = [(cx + sx * dx, cy + sy * dy) for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1))]
    for p in ring:
        q = (cx + math.copysign(rw / 2, p[0] - cx), p[1])
        arrow(ax, [(q[0], p[1]), (p[0] - math.copysign(s * 0.75, p[0] - cx), p[1])], col, 0.4, z, head=2.2,
              both=True)
    record_card(ax, cx, cy, rw, rh, col, rows=2, z=z + 1)
    for p in ring:
        agent(ax, *p, s, z=z + 1)


def battery(ax, x, y, w=2.6, level=0.7, z=6):
    h = w * 0.42
    col = "#4E9A5B" if level > 0.35 else VICTIM
    rect(ax, x, y, w, h, fill="white", edge=INK, lw=0.3, z=z)
    rect(ax, x + w, y + h * 0.3, w * 0.08, h * 0.4, fill=INK, z=z)
    rect(ax, x + w * 0.08, y + h * 0.18, (w * 0.84) * level, h * 0.64, fill=col, z=z + 0.1)


def flames(ax, x0, y0, y1, amp=0.8, n=7, z=3):
    """a fire front (vertical, burning area to the right of x0)"""
    ys = np.linspace(y0, y1, 60)
    xs = x0 + amp * np.sin((ys - y0) / (y1 - y0) * 6.0 + 0.6)
    return list(zip(xs, ys))


# ----------------------------------------------------------------------------- composite pictograms
def district_world(ax, x, y, size, n_side=4, drones_per=2, highlight=None, fill="#F7F7F5", grid=RULE, base=True,
                   z=2, base_s=None, drone_s=None, show_drones=True):
    """A square world of n_side x n_side districts, a base station in the middle of each and a few drones; highlight:
    {(i, j): colour} tints districts. Returns the centre of each district."""
    d = size / n_side
    rect(ax, x, y, size, size, fill=fill, edge=FAINT, lw=0.4, z=z)
    cents = {}
    for i in range(n_side):
        for j in range(n_side):
            if highlight and (i, j) in highlight:
                rect(ax, x + i * d, y + j * d, d, d, fill=highlight[(i, j)], z=z + 0.1)
            cents[(i, j)] = (x + (i + 0.5) * d, y + (j + 0.5) * d)
    for k in range(1, n_side):
        line(ax, [(x + k * d, y), (x + k * d, y + size)], grid, 0.4, z + 0.2)
        line(ax, [(x, y + k * d), (x + size, y + k * d)], grid, 0.4, z + 0.2)
    spots = [(-0.27, -0.24), (0.27, -0.2), (0.3, 0.27), (-0.3, 0.25)]
    for (i, j), (cx, cy) in cents.items():
        if base:
            base_station(ax, cx + 0.1 * base_s if base_s else cx, cy + 0.2 * d, base_s or 0.36 * d, arcs=1, z=z + 1)
        if show_drones:
            for k in range(drones_per):
                fx, fy = spots[(k + i + 2 * j) % len(spots)] if drones_per < 4 else spots[k]
                drone(ax, cx + fx * d, cy + fy * d, drone_s or 0.2 * d, z=z + 2)
    return cents, d


def ring_of_agents(ax, cx, cy, R, n=8, s=1.6, hi=None, hi_col=COORD, z=4):
    """agents on a ring (the text task); hi: index of a highlighted agent"""
    circle(ax, cx, cy, R, fill=None, edge=FAINT, lw=0.45, z=z)
    pos = []
    for k in range(n):
        a = -math.pi / 2 + 2 * math.pi * k / n
        p = (cx + R * math.cos(a), cy + R * math.sin(a))
        pos.append(p)
        agent(ax, *p, s, fill=tint(hi_col, 0.7) if k == hi else "white", edge=hi_col if k == hi else DRONE, z=z + 1)
    return pos


# ----------------------------------------------------------------------------- trace excerpts
MONO = "Liberation Mono"
CHAR_W = 0.6                     # Liberation Mono advance width, in em


def trace(ax, x, y, w, header, lines, size=5.2, head_size=5.6, pad=1.2, lsp=1.32, edge="#C9CED6",
          head_fill="#EEF1F5", fill="white", z=10, head_color=INK, max_chars=None, foot=None, foot_size=5.0):
    """A real text excerpt in a card. header: str (bold, sans); lines: list of lines, each a str or a list of runs
    (text, colour or None, bold); runs are set in a monospace face so that they can be placed side by side. foot: an
    optional note under the excerpt (sans, muted). Returns the card's height (drawing mm)."""
    em = size / ax.mm2pt                  # one em in drawing mm
    lh = em * lsp
    hh = head_size / ax.mm2pt * 1.25 * (header.count("\n") + 1) + pad
    fh = (foot_size / ax.mm2pt * 1.25 * (foot.count("\n") + 1) + pad * 0.6) if foot else 0
    h = hh + pad + lh * len(lines) + pad * 0.6 + fh
    rrect(ax, x, y, w, h, 1.0, fill=fill, edge=edge, lw=0.5, z=z)
    rrect(ax, x + 0.25, y + 0.25, w - 0.5, hh - 0.25, 0.8, fill=head_fill, z=z + 0.1)
    text(ax, x + pad, y + hh / 2 + 0.1, header, head_size, head_color, va="center", bold=True, z=z + 0.2, ls=1.1)
    cw = em * CHAR_W
    for k, ln in enumerate(lines):
        ly = y + hh + pad + lh * (k + 0.5)
        if isinstance(ln, dict):          # a section label in the card (sans, muted, bold)
            text(ax, x + pad, ly + lh * 0.08, ln["label"], ln.get("size", max(size - 0.1, 5.0)), ln.get("color", MUTED),
                 va="center", bold=True, z=z + 0.3)
            continue
        runs = [(ln, None, False)] if isinstance(ln, str) else ln
        cx = x + pad
        for run in runs:
            s, col, b = (run + (None, False))[:3] if isinstance(run, tuple) else (run, None, False)
            if col and col.startswith("bg:"):
                bg = col[3:]
                rect(ax, cx - 0.1, ly - lh * 0.46, cw * len(s) + 0.2, lh * 0.92, fill=bg, z=z + 0.15)
                col = None
            ax.text(cx, ly, s, fontsize=size, family=MONO, color=col or INK, va="center", ha="left", zorder=z + 0.3,
                    fontweight="bold" if b else "normal")
            cx += cw * len(s)
        if max_chars:
            assert sum(len(r[0] if isinstance(r, tuple) else r) for r in runs) <= max_chars, ln
    ax.trace_geom = dict(y0=y + hh + pad, lh=lh, cw=cw, x0=x + pad)
    if foot:
        text(ax, x + pad, y + h - fh / 2 - pad * 0.15, foot, foot_size, MUTED, va="center", z=z + 0.2, ls=1.15)
    return h


def chars_per_line(ax, w, size=5.2, pad=1.2):
    """how many monospace characters fit in a trace card of width w (drawing mm)"""
    return int((w - 2 * pad) / (size / ax.mm2pt * CHAR_W))


# ----------------------------------------------------------------------------- data-panel helpers
def bar_points(ax, x, vals, color, width=0.62, mean=None, lo=None, hi=None, fill=None, edge=None, z=3, jitter=0.16,
               ms=2.2, alpha_pts=0.9, seed=0, marker="o", horizontal=False, pt_color=None, bar=True, bar_lw=0.6,
               ci_lw=0.9, mean_ms=0):
    """A bar (the mean) with individual points and a 95% interval: the Nature 'bars with points' grammar.
    vals: individual values (may be empty); mean defaults to their mean. horizontal: bars along x."""
    vals = list(vals)
    m = mean if mean is not None else (float(np.mean(vals)) if vals else None)
    fill = fill or tint(color, 0.55)
    edge = edge or color
    if bar and m is not None:
        if horizontal:
            ax.barh(x, m, height=width, color=fill, edgecolor=edge, lw=bar_lw, zorder=z)
        else:
            ax.bar(x, m, width=width, color=fill, edgecolor=edge, lw=bar_lw, zorder=z)
    if vals:
        rng = np.random.RandomState(seed)
        off = (rng.rand(len(vals)) - 0.5) * 2 * jitter * width
        pc = pt_color or color
        if horizontal:
            ax.plot(vals, x + off, lw=0, marker=marker, ms=ms, mfc="white", mec=pc, mew=0.55, zorder=z + 2,
                    alpha=alpha_pts)
        else:
            ax.plot(x + off, vals, lw=0, marker=marker, ms=ms, mfc="white", mec=pc, mew=0.55, zorder=z + 2,
                    alpha=alpha_pts)
    if lo is not None and hi is not None:
        if horizontal:
            ax.plot([lo, hi], [x, x], color=INK, lw=ci_lw, zorder=z + 3, solid_capstyle="butt")
        else:
            ax.plot([x, x], [lo, hi], color=INK, lw=ci_lw, zorder=z + 3, solid_capstyle="butt")
    if mean_ms and m is not None:
        if horizontal:
            ax.plot([m], [x], marker="o", ms=mean_ms, color=edge, zorder=z + 4, lw=0)
        else:
            ax.plot([x], [m], marker="o", ms=mean_ms, color=edge, zorder=z + 4, lw=0)
    return m


def band(ax, y0, y1, color=MOSAIC_BAND, horizontal=True, z=0, x0=None, x1=None):
    """a highlight band behind a row (horizontal) or a column of a data panel, in axes or data coordinates"""
    if horizontal:
        if x0 is None:
            ax.axhspan(y0, y1, color=color, lw=0, zorder=z)
        else:
            ax.add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fc=color, ec="none", zorder=z,
                                            clip_on=False))
    else:
        ax.axvspan(y0, y1, color=color, lw=0, zorder=z)


def pill(ax, x, y, s, color=MOSAIC, size=5.2, txt="white", transform=None, ha="left", va="center", z=9, pad=0.22,
         bold=True):
    """a small filled tag (used to flag Mosaic)"""
    kw = dict(fontsize=size, color=txt, ha=ha, va=va, zorder=z, fontweight="bold" if bold else "normal",
              bbox=dict(boxstyle=f"round,pad={pad},rounding_size=0.45", fc=color, ec="none"))
    if transform is not None:
        kw["transform"] = transform
    return ax.text(x, y, s, **kw)


def panel_box(fig, x0, y0, x1, y1, fill=BG_A, edge=None, r=0.006, z=-10):
    """a pastel rounded background behind a group of axes, in figure fractions"""
    fw, fh = fig.get_size_inches()
    rr = r
    p = mpatches.FancyBboxPatch((x0 + rr, y0 + rr * fw / fh), x1 - x0 - 2 * rr, y1 - y0 - 2 * rr * fw / fh,
                                boxstyle=f"round,pad={rr}", transform=fig.transFigure, fc=fill, ec=edge or "none",
                                lw=0.4 if edge else 0, zorder=z, mutation_aspect=fw / fh)
    fig.patches.append(p)
    return p


# ----------------------------------------------------------------------------- layout in millimetres
class Layout:
    """Place axes and panel heads in millimetres from the top-left corner of a figure W x H mm."""

    def __init__(self, fig, W, H):
        self.fig, self.W, self.H = fig, W, H

    def rect(self, x, y, w, h):
        return [x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H]

    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes(self.rect(x, y, w, h), **kw)

    def canvas(self, x, y, w, h, w_mm=None, h_mm=None):
        return canvas(self.fig, self.rect(x, y, w, h), w_mm or w, h_mm or h)

    def head(self, x, y, letter, title, size=6.5, dx=3.6):
        """bold lower-case panel letter and a plain finding-title beside it (top at y mm)"""
        self.fig.text(x / self.W, 1 - y / self.H, letter, fontsize=8, fontweight="bold", va="top", ha="left",
                      color=INK)
        if title:
            import nature_style as _ns                 # v35: "**Label.** finding" draws a bold two-tier title
            _ns.lead(self.fig, (x + dx) / self.W, 1 - (y + 0.35) / self.H, title, size=size, color=INK)

    def text(self, x, y, s, size=5.6, **kw):
        kw.setdefault("va", "top")
        kw.setdefault("color", INK)
        return self.fig.text(x / self.W, 1 - y / self.H, s, fontsize=size, **kw)

    def bg(self, x, y, w, h, fill=BG_A, edge=None, r=1.6, z=-10):
        """a pastel rounded background (Fig. 1's column boxes) behind a group of axes"""
        cv = self.fig.add_axes(self.rect(x, y, w, h), zorder=z)
        cv.set_xlim(0, w)
        cv.set_ylim(h, 0)
        cv.axis("off")
        cv.mm2pt = MM_PT
        box(cv, 0, 0, w, h, fill=fill, edge=edge, r=r)
        return cv
