#!/usr/bin/env python3
"""Vector illustrations for the Nature Communications manuscript, drawn shape by shape with python-pptx.

Every element (animals, drones, agents, maps, arrows, text) is a PowerPoint autoshape, freeform polygon or text box,
so the figures contain no raster images and no AI-generated pixels. AI concept drafts in
paper_nc/figure_sources/concept_ai/ served only as references for composition and colour.

Outputs
    paper_nc/figure_sources/fig1_designs.pptx, fig2_sar_scene.pptx  (editable sources, one slide each)
    paper_nc/figures/fig1_designs.pdf/.png, fig2_sar_scene.pdf/.png  (PDF via LibreOffice, PNG at 300 dpi)

Usage
    python3 scripts/make_fig_pptx.py            # both figures
    python3 scripts/make_fig_pptx.py --fig 1    # one figure
    python3 scripts/make_fig_pptx.py --icons    # icon test sheet (scratch only)

Editing: each animal, device and design is drawn by one function. The design tiles of Fig. 1b are listed in
DESIGNS_MAIN and DESIGNS_FURTHER, the animal insets of Fig. 1a in A_INSETS and the tiles of Fig. 1c in C_COLUMN
(C_SETTINGS for the alternative stacked layout). Add, remove or reorder entries there; the layout adapts to the
number of entries.
"""
from __future__ import annotations
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import os

import sys as _sys; _sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from nsw_display import disp  # noqa: E402
import argparse
import contextlib
import math
import pathlib
import random
import shutil
import subprocess
import tempfile

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

ROOT = paper_root()
SRC_DIR = fig_out()
FIG_DIR = fig_out()

MM = 36000  # EMU per millimetre
PT_MM = 0.3528  # millimetres per point
FONT = "Arial"  # LibreOffice renders it with the metric-compatible Liberation Sans

# ----------------------------------------------------------------------------------------------- palette
INK, MUTED, FAINT, RULE = "1F1F1F", "6B6B6B", "A8A8A8", "D6D6D6"
TILE = "F5F5F2"  # light tile background
PAL = {  # organisation colours shared with the result figures (scripts/nc_fig1.py)
    "solitary": "8A8A8A", "bee": "E0A100", "ant": "B5452F", "flock": "2A78D6",
    "hierarchy": "6B4FB5", "broadcast": "1BAF7A",
    # further designs
    "threshold": "D2691E", "wolf": "56646F", "fish": "1F8FA6", "slime": "8C9A1B", "firefly": "C2477A",
    # designs built from the principles (same colours as the router figure, scripts/nc_router.py)
    "roost": "C2185B",
}
TXT = {  # darker variants of the colours for text
    "solitary": "5E5E5E", "bee": "9A6F00", "ant": "9E3B27", "flock": "1F5FAD", "hierarchy": "56409A",
    "broadcast": "128460", "threshold": "A8521A", "wolf": "434E57", "fish": "176F81", "slime": "687316",
    "firefly": "A33463", "roost": "A0134B",
}
BEE_BODY, BEE_DARK, WING, WING_EDGE = "F0B429", "3B2F1E", "E9EEF3", "8796A5"
ANT_BODY = "5A2E20"
BIRD = "4A5D70"
FISH = "4F9DB0"
WOLF = "6F7B85"
SLIME, OAT = "E2B713", "E9DCC0"
FIRE, FIRE_LIGHT, FIRE_OLD = "E8743B", "FCE3CC", "F3B58A"
VICTIM = "C0392B"
DRONE = "34495E"
RADIO = "1F8FA6"
RUBBLE, RUBBLE_EDGE = "C9C9C4", "8E8E88"
GOOD = "3C8D5A"  # green for high-quality sites and food


def tint(hexcol: str, f: float) -> str:
    """Blend a colour with white (f = 0 keeps it, f = 1 gives white)."""
    r, g, b = (int(hexcol[i:i + 2], 16) for i in (0, 2, 4))
    return "%02X%02X%02X" % tuple(round(c + (255 - c) * f) for c in (r, g, b))


# ----------------------------------------------------------------------------------------------- geometry
def E(mm: float) -> int:
    return int(round(mm * MM))


def rot_pts(pts, cx=0.0, cy=0.0, s=1.0, deg=0.0):
    """Scale local points by s, rotate by deg (clockwise on the page, y points down) and move to (cx, cy)."""
    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    return [(cx + s * (x * ca - y * sa), cy + s * (x * sa + y * ca)) for x, y in pts]


def ellipse_pts(cx, cy, rx, ry, deg=0.0, n=48, a0=0.0, a1=360.0):
    pts = []
    for i in range(n + 1 if (a1 - a0) < 360 else n):
        t = math.radians(a0 + (a1 - a0) * i / (n if (a1 - a0) < 360 else n))
        pts.append((rx * math.cos(t), ry * math.sin(t)))
    return rot_pts(pts, cx, cy, 1.0, deg)


def bezier(p0, p1, p2, p3=None, n=32):
    """Quadratic (p3 None) or cubic Bezier as a list of points."""
    out = []
    for i in range(n + 1):
        t = i / n
        if p3 is None:
            x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0]
            y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]
        else:
            x = (1 - t) ** 3 * p0[0] + 3 * (1 - t) ** 2 * t * p1[0] + 3 * (1 - t) * t * t * p2[0] + t ** 3 * p3[0]
            y = (1 - t) ** 3 * p0[1] + 3 * (1 - t) ** 2 * t * p1[1] + 3 * (1 - t) * t * t * p2[1] + t ** 3 * p3[1]
        out.append((x, y))
    return out


def arc_pts(cx, cy, r, a0, a1, n=24):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def path_len(pts):
    return sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def trim_path(pts, d0=0.0, d1=0.0):
    """Shorten a polyline by d0 mm at the start and d1 mm at the end."""
    def cut_start(p, d):
        p = list(p)
        while len(p) > 1 and d > 0:
            seg = math.dist(p[0], p[1])
            if seg > d:
                f = d / seg
                p[0] = (p[0][0] + (p[1][0] - p[0][0]) * f, p[0][1] + (p[1][1] - p[0][1]) * f)
                return p
            d -= seg
            p.pop(0)
        return p
    pts = cut_start(pts, d0)
    pts = cut_start(pts[::-1], d1)[::-1]
    return pts


def point_at(pts, frac):
    """Point and heading (degrees) at a fraction of the length of a polyline."""
    total = path_len(pts)
    target = total * frac
    for i in range(len(pts) - 1):
        seg = math.dist(pts[i], pts[i + 1])
        if seg >= target or i == len(pts) - 2:
            f = min(1.0, target / seg) if seg else 0
            x = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f
            y = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f
            return (x, y), math.degrees(math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0]))
        target -= seg
    return pts[-1], 0.0


def _liang_barsky(p, q, x0, y0, x1, y1):
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if pp == 0:
            if qq < 0:
                return None
            continue
        t = qq / pp
        if pp < 0:
            if t > t1:
                return None
            t0 = max(t0, t)
        else:
            if t < t0:
                return None
            t1 = min(t1, t)
    return (p[0] + t0 * dx, p[1] + t0 * dy), (p[0] + t1 * dx, p[1] + t1 * dy)


def clip_polyline(pts, x0, y0, x1, y1):
    """Clip an open polyline to a rectangle; returns the list of runs that lie inside."""
    runs, cur = [], []
    for p, q in zip(pts[:-1], pts[1:]):
        seg = _liang_barsky(p, q, x0, y0, x1, y1)
        if seg is None:
            if len(cur) > 1:
                runs.append(cur)
            cur = []
            continue
        a, b = seg
        if cur and math.dist(cur[-1], a) < 1e-9:
            cur.append(b)
        else:
            if len(cur) > 1:
                runs.append(cur)
            cur = [a, b]
    if len(cur) > 1:
        runs.append(cur)
    return runs


def clip_polygon(pts, x0, y0, x1, y1):
    """Sutherland-Hodgman clipping of a closed polygon to a rectangle (PowerPoint shapes cannot be clipped)."""
    def clip(poly, inside, cut):
        out = []
        for i, cur in enumerate(poly):
            prev = poly[i - 1]
            if inside(cur):
                if not inside(prev):
                    out.append(cut(prev, cur))
                out.append(cur)
            elif inside(prev):
                out.append(cut(prev, cur))
        return out

    def xcut(xv):
        return lambda p, q: (xv, p[1] + (q[1] - p[1]) * (xv - p[0]) / (q[0] - p[0]))

    def ycut(yv):
        return lambda p, q: (p[0] + (q[0] - p[0]) * (yv - p[1]) / (q[1] - p[1]), yv)

    for inside, cut in ((lambda p: p[0] >= x0, xcut(x0)), (lambda p: p[0] <= x1, xcut(x1)),
                        (lambda p: p[1] >= y0, ycut(y0)), (lambda p: p[1] <= y1, ycut(y1))):
        if not pts:
            break
        pts = clip(pts, inside, cut)
    return pts


def clipped_circle(c, cx, cy, r, box, fill=None, line=None, lw=0.4, dash=None, name=None, alpha=None):
    """Circle clipped to box = (x0, y0, x1, y1): filled part and outline drawn separately."""
    pts = ellipse_pts(cx, cy, r, r, n=120)
    if fill:
        poly = clip_polygon(pts, *box)
        if len(poly) > 2:
            c.poly(poly, fill=fill, line=None, name=name, alpha=alpha)
    if line:
        for run in clip_polyline(pts + [pts[0]], *box):
            c.line(run, line, lw, dash=dash, name=(name + " edge") if name else None)


# ----------------------------------------------------------------------------------------------- canvas
class Canvas:
    """One slide of a given size in mm, with drawing helpers that take millimetres and hex colours."""

    def __init__(self, w_mm: float, h_mm: float):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Emu(E(w_mm)), Emu(E(h_mm))
        self.slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.w, self.h = w_mm, h_mm
        self._stack = [self.slide.shapes]

    @property
    def sh(self):
        return self._stack[-1]

    @contextlib.contextmanager
    def group(self, name: str):
        grp = self.sh.add_group_shape()
        grp.name = name
        self._stack.append(grp.shapes)
        try:
            yield grp
        finally:
            self._stack.pop()
            if len(grp.shapes):
                grp.shapes._recalculate_extents()
            else:
                grp._element.getparent().remove(grp._element)

    # -- styling
    @staticmethod
    def _clean(shape):
        st = shape._element.find(qn("p:style"))
        if st is not None:
            shape._element.remove(st)

    @staticmethod
    def _fill(shape, fill):
        if fill is None:
            shape.fill.background()
        else:
            shape.fill.solid()
            shape.fill.fore_color.rgb = RGBColor.from_string(fill)

    @staticmethod
    def _line(shape, color, lw=0.5, dash=None, cap="rnd"):
        spPr = shape._element.spPr
        old = spPr.find(qn("a:ln"))
        if old is not None:
            spPr.remove(old)
        ln = etree.SubElement(spPr, qn("a:ln"))
        if color is None:
            etree.SubElement(ln, qn("a:noFill"))
            return
        ln.set("w", str(int(lw * 12700)))
        ln.set("cap", cap)
        sf = etree.SubElement(ln, qn("a:solidFill"))
        etree.SubElement(sf, qn("a:srgbClr")).set("val", color)
        if dash:
            etree.SubElement(ln, qn("a:prstDash")).set("val", dash)  # dash, sysDash, sysDot, lgDash
        etree.SubElement(ln, qn("a:round"))

    def _style(self, shape, fill, line, lw, dash, name=None, cap="rnd"):
        self._clean(shape)
        self._fill(shape, fill)
        self._line(shape, line, lw, dash, cap)
        if name:
            shape.name = name
        return shape

    # -- primitives
    def poly(self, pts, fill=None, line=None, lw=0.5, closed=True, dash=None, name=None, cap="rnd", alpha=None):
        """Freeform polygon (or open polyline); alpha (0-1) makes the fill partly transparent."""
        pts = [(E(x), E(y)) for x, y in pts]
        b = self.sh.build_freeform(pts[0][0], pts[0][1], scale=1.0)
        b.add_line_segments(pts[1:], close=closed)
        shp = b.convert_to_shape()
        self._style(shp, fill if closed else None, line, lw, dash, name, cap)
        if alpha is not None and fill and closed:
            clr = shp._element.spPr.find(qn("a:solidFill")).find(qn("a:srgbClr"))
            etree.SubElement(clr, qn("a:alpha")).set("val", str(int(alpha * 100000)))
        return shp

    def line(self, pts, color=INK, lw=0.5, dash=None, name=None, cap="rnd"):
        """Open polyline; cap is "rnd" (round) or "flat"."""
        return self.poly(pts, None, color, lw, closed=False, dash=dash, name=name, cap=cap)

    def shape(self, kind, x, y, w, h, fill=None, line=None, lw=0.5, rot=0.0, dash=None, adj=None, name=None):
        shp = self.sh.add_shape(kind, Emu(E(x)), Emu(E(y)), Emu(E(w)), Emu(E(h)))
        if rot:
            shp.rotation = rot
        if adj is not None:
            for i, v in enumerate(adj if isinstance(adj, (list, tuple)) else [adj]):
                shp.adjustments[i] = v
        return self._style(shp, fill, line, lw, dash, name)

    def ellipse(self, cx, cy, rx, ry=None, fill=None, line=None, lw=0.5, rot=0.0, dash=None, name=None):
        ry = rx if ry is None else ry
        return self.shape(MSO_SHAPE.OVAL, cx - rx, cy - ry, 2 * rx, 2 * ry, fill, line, lw, rot, dash, name=name)

    def circle(self, cx, cy, r, **kw):
        return self.ellipse(cx, cy, r, r, **kw)

    def rect(self, x, y, w, h, fill=None, line=None, lw=0.5, rot=0.0, dash=None, r=None, name=None):
        if r:
            return self.shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill, line, lw, rot, dash,
                              adj=min(0.5, r / min(w, h)), name=name)
        return self.shape(MSO_SHAPE.RECTANGLE, x, y, w, h, fill, line, lw, rot, dash, name=name)

    def hexagon(self, cx, cy, r, fill=INK, line=None, lw=0.5, flat=True, name=None):
        a0 = 0 if flat else 30
        pts = [(cx + r * math.cos(math.radians(a0 + 60 * i)), cy + r * math.sin(math.radians(a0 + 60 * i)))
               for i in range(6)]
        return self.poly(pts, fill, line, lw, name=name)

    def arrow(self, pts, color=INK, lw=0.6, head=None, both=False, dash=None, name=None):
        """Polyline with a filled triangular head (drawn as its own shape, so it renders identically anywhere)."""
        head = head or max(0.9, 0.55 + lw * 0.55)
        hw = head * 0.42
        heads = [pts[::-1]] if not both else [pts[::-1], pts]
        body = trim_path(pts, head * 0.8 if both else 0.0, head * 0.8)
        self.line(body, color, lw, dash=dash, name=name)
        for p in heads:
            tip, prev = p[0], p[0]
            for q in p[1:]:
                if math.dist(q, tip) >= head * 0.9:
                    prev = q
                    break
            ang = math.atan2(tip[1] - prev[1], tip[0] - prev[0])
            bx, by = tip[0] - head * math.cos(ang), tip[1] - head * math.sin(ang)
            nx, ny = -math.sin(ang) * hw, math.cos(ang) * hw
            self.poly([tip, (bx + nx, by + ny), (bx - nx, by - ny)], fill=color, line=None)

    def text(self, x, y, s, size=6.0, color=INK, bold=False, italic=False, ha="l", va="t", w=None, lsp=1.0,
             rot=0.0, runs=None, name=None):
        """Text box anchored at (x, y): ha in l/c/r, va in t/m/b. `runs` = list of lines, each a list of
        (text, dict(bold=, italic=, color=, size=)) runs, overrides s."""
        lines = runs if runs is not None else [[(ln, {})] for ln in s.split("\n")]
        lines = [[(disp(t), f) for t, f in ln] for ln in lines]       # display name NatureSwarm
        nchar = max(sum(len(t) for t, _ in ln) for ln in lines)
        if w is None:
            w = nchar * size * PT_MM * 0.62 + 2.0
        h = len(lines) * size * PT_MM * 1.18 * lsp + 0.4
        left = x if ha == "l" else (x - w / 2 if ha == "c" else x - w)
        top = y if va == "t" else (y - h / 2 if va == "m" else y - h)
        tb = self.sh.add_textbox(Emu(E(left)), Emu(E(top)), Emu(E(w)), Emu(E(h)))
        if name:
            tb.name = name
        if rot:
            tb.rotation = rot
        tf = tb.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.word_wrap = False
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[va]
        for i, ln in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[ha]
            p.line_spacing = lsp
            for t, fmt in ln:
                r = p.add_run()
                r.text = t
                f = r.font
                f.size = Pt(fmt.get("size", size))
                f.name = FONT
                f.bold = fmt.get("bold", bold)
                f.italic = fmt.get("italic", italic)
                f.color.rgb = RGBColor.from_string(fmt.get("color", color))
        return tb

    def save(self, path):
        self.prs.save(str(path))


# ----------------------------------------------------------------------------------------------- icons
# Every icon takes its centre (mm), a size (mm) and a heading in degrees (0 = right, 90 = down).

def _clip_band(rx, ry, x0, x1, n=10):
    """Polygon of the part of an ellipse (centred at 0) between x0 and x1 (a stripe across the body)."""
    x0, x1 = max(x0, -rx * 0.999), min(x1, rx * 0.999)
    xs = [x0 + (x1 - x0) * i / n for i in range(n + 1)]
    top = [(x, -ry * math.sqrt(max(0.0, 1 - (x / rx) ** 2))) for x in xs]
    bot = [(x, ry * math.sqrt(max(0.0, 1 - (x / rx) ** 2))) for x in xs[::-1]]
    return top + bot


def bee(c, cx, cy, L=3.0, deg=0.0, body=BEE_BODY, wings=True):
    """Honeybee seen from above: striped abdomen, dark thorax and head, two pale wings."""
    with c.group("bee"):
        if wings:
            for sgn in (-1, 1):
                w = ellipse_pts(0.0, sgn * 0.2, 0.2, 0.1, deg=sgn * -35, n=28)
                w = [(x - 0.02, y) for x, y in w]
                c.poly(rot_pts(w, cx, cy, L, deg), fill=WING, line=WING_EDGE, lw=0.25)
        ab_c, rx, ry = -0.2, 0.29, 0.18
        c.poly(rot_pts([(x + ab_c, y) for x, y in ellipse_pts(0, 0, rx, ry, n=36)], cx, cy, L, deg),
               fill=body, line=BEE_DARK, lw=0.3)
        for x0, x1 in ((0.02, 0.09), (-0.1, -0.03), (-0.22, -0.15)):  # stripes, relative to the abdomen centre
            band = _clip_band(rx, ry, x0, x1)
            c.poly(rot_pts([(x + ab_c, y) for x, y in band], cx, cy, L, deg), fill=BEE_DARK, line=None)
        c.poly(rot_pts(ellipse_pts(0.16, 0, 0.11, 0.1, n=24), cx, cy, L, deg), fill="7A5C34", line=BEE_DARK, lw=0.25)
        c.poly(rot_pts(ellipse_pts(0.32, 0, 0.075, 0.08, n=20), cx, cy, L, deg), fill=BEE_DARK, line=None)


def ant(c, cx, cy, L=3.0, deg=0.0, color=ANT_BODY, lw=0.3):
    """Ant seen from above: gaster, petiole, thorax, head, six legs and two antennae."""
    with c.group("ant"):
        legs = [((0.02, 0), (-0.06, 0.16), (-0.2, 0.28)), ((0.07, 0), (0.07, 0.18), (0.02, 0.32)),
                ((0.12, 0), (0.2, 0.16), (0.28, 0.28))]
        for sgn in (-1, 1):
            for leg in legs:
                c.line(rot_pts([(x, sgn * y) for x, y in leg], cx, cy, L, deg), color, lw)
            c.line(rot_pts([(0.36, sgn * 0.03), (0.44, sgn * 0.1), (0.53, sgn * 0.13)], cx, cy, L, deg), color, lw * 0.9)
        c.poly(rot_pts(ellipse_pts(-0.27, 0, 0.19, 0.13, n=28), cx, cy, L, deg), fill=color, line=None)
        c.poly(rot_pts(ellipse_pts(-0.05, 0, 0.045, 0.04, n=14), cx, cy, L, deg), fill=color, line=None)
        c.poly(rot_pts(ellipse_pts(0.08, 0, 0.11, 0.065, n=20), cx, cy, L, deg), fill=color, line=None)
        c.poly(rot_pts(ellipse_pts(0.28, 0, 0.085, 0.08, n=18), cx, cy, L, deg), fill=color, line=None)


def _bird_shape():
    """Swift-like bird seen from above: round head, crescent wings swept back, short forked tail (+x = forward)."""
    half = [(0.62, 0.0), (0.56, -0.07), (0.44, -0.1), (0.28, -0.1)]
    half += bezier((0.28, -0.1), (0.2, -0.62), (-0.42, -1.0), n=14)[1:]  # leading edge to the wing tip
    half += bezier((-0.42, -1.0), (-0.12, -0.5), (-0.1, -0.12), n=12)[1:]  # trailing edge back to the body
    half += [(-0.42, -0.08), (-0.74, -0.24), (-0.62, 0.0)]  # tail fork
    return half + [(x, -y) for x, y in half[-2:0:-1]]


BIRD_SHAPE = _bird_shape()


def bird(c, cx, cy, L=4.0, deg=0.0, color=BIRD, line=None):
    """Bird seen from above as a swept-wing silhouette; L is the wingspan."""
    return c.poly(rot_pts(BIRD_SHAPE, cx, cy, L / 2.0, deg), fill=color, line=line, lw=0.3, name="bird")


FISH_SHAPE = [(0.5, 0.0), (0.45, -0.075), (0.34, -0.125), (0.18, -0.15), (0.0, -0.14), (-0.18, -0.095),
              (-0.31, -0.04), (-0.47, -0.17), (-0.42, 0.0)]
FISH_SHAPE = FISH_SHAPE + [(x, -y) for x, y in FISH_SHAPE[-2:0:-1]]


def fish(c, cx, cy, L=4.0, deg=0.0, color=FISH):
    """Fish seen from the side; L is the body length."""
    with c.group("fish"):
        c.poly(rot_pts(FISH_SHAPE, cx, cy, L, deg), fill=color, line=None)
        ex, ey = rot_pts([(0.33, -0.035)], cx, cy, L, deg)[0]
        c.circle(ex, ey, 0.028 * L, fill="FFFFFF")


# Wolf in side view, facing right, on a 10 x 6 grid with y up.
WOLF_SHAPE = [(10.0, 4.3), (9.55, 4.72), (9.0, 5.0), (8.92, 5.95), (8.42, 5.28), (8.1, 5.22), (7.3, 4.78),
              (6.0, 4.48), (3.5, 4.36), (1.9, 4.25), (1.3, 3.95), (0.5, 3.15), (0.05, 2.2), (0.25, 1.7), (0.8, 2.0),
              (1.55, 2.95), (1.6, 2.4), (1.7, 1.35), (1.45, 0.0), (2.0, 0.0), (2.15, 1.3), (2.45, 2.15),
              (2.7, 1.25), (2.62, 0.0), (3.12, 0.0), (3.15, 1.45), (3.35, 2.35), (4.6, 2.5), (5.85, 2.55),
              (6.05, 1.55), (5.95, 0.0), (6.45, 0.0), (6.55, 1.75), (6.78, 2.25), (6.95, 1.5), (6.98, 0.0),
              (7.48, 0.0), (7.5, 1.75), (7.72, 2.72), (8.2, 3.42), (8.9, 3.72), (9.6, 3.92), (9.98, 4.1)]


def wolf(c, cx, cy, L=8.0, facing=1, color=WOLF):
    """Wolf silhouette in side view; L is the body length, facing = 1 (right) or -1 (left)."""
    s = L / 10.0
    pts = [(cx + facing * (x - 5.0) * s, cy - (y - 3.0) * s) for x, y in WOLF_SHAPE]
    return c.poly(pts, fill=color, line=None, name="wolf")


def firefly(c, cx, cy, L=3.0, deg=-90.0, glow="D8E35A"):
    """Firefly seen from above with a glowing abdomen tip and a soft halo."""
    with c.group("firefly"):
        hx, hy = rot_pts([(-0.42, 0)], cx, cy, L, deg)[0]
        c.circle(hx, hy, 0.42 * L, fill="F6F8D8")
        c.circle(hx, hy, 0.27 * L, fill="EEF2B0")
        for sgn in (-1, 1):
            c.poly(rot_pts(ellipse_pts(-0.02, sgn * 0.075, 0.27, 0.08, deg=sgn * 2, n=24), cx, cy, L, deg),
                   fill="4A4038", line=None)
        c.poly(rot_pts(ellipse_pts(-0.33, 0, 0.13, 0.11, n=20), cx, cy, L, deg), fill=glow, line="A7B23A", lw=0.25)
        c.poly(rot_pts(ellipse_pts(0.27, 0, 0.08, 0.1, n=16), cx, cy, L, deg), fill="C46A4A", line=None)
        for sgn in (-1, 1):
            c.line(rot_pts([(0.33, sgn * 0.05), (0.45, sgn * 0.14)], cx, cy, L, deg), "4A4038", 0.3)


def slime_network(c, cx, cy, R=6.0, seed=3, color=SLIME, nodes=None):
    """Physarum-like network: oat flakes linked by tubes whose width reflects flow, with fine fans at the rim."""
    rng = random.Random(seed)
    nodes = nodes or [(-0.62, -0.25), (0.05, -0.68), (0.66, -0.2), (0.45, 0.58), (-0.4, 0.55), (0.02, 0.0)]
    P = [(cx + R * x, cy + R * y) for x, y in nodes]
    edges = [(0, 5, 1.6), (1, 5, 1.1), (2, 5, 1.4), (3, 5, 0.7), (4, 5, 1.2), (0, 1, 0.5), (2, 3, 0.9), (3, 4, 0.4),
             (0, 4, 0.6), (1, 2, 0.35)]
    with c.group("slime mould"):
        for i, j, wpt in edges:
            a, b = P[i], P[j]
            mx, my = (a[0] + b[0]) / 2 + rng.uniform(-0.12, 0.12) * R, (a[1] + b[1]) / 2 + rng.uniform(-0.12, 0.12) * R
            c.line(bezier(a, (mx, my), b, n=16), color, wpt * R / 6.0)
        for k in range(14):  # fine exploratory fans at the rim
            ang = rng.uniform(0, 360)
            r0 = R * rng.uniform(0.55, 0.75)
            x0, y0 = cx + r0 * math.cos(math.radians(ang)), cy + r0 * math.sin(math.radians(ang))
            x1, y1 = cx + R * 0.95 * math.cos(math.radians(ang + 8)), cy + R * 0.95 * math.sin(math.radians(ang + 8))
            c.line([(x0, y0), (x1, y1)], tint(color, 0.35), 0.3)
        for k, (x, y) in enumerate(P):
            if k == 5:
                c.circle(x, y, 0.09 * R, fill=color)
                continue
            c.ellipse(x, y, 0.13 * R, 0.09 * R, fill=OAT, line="B8A780", lw=0.3, rot=rng.uniform(0, 180))


def drone(c, cx, cy, s=3.0, color=DRONE, rotor_fill="FFFFFF"):
    """Quadcopter seen from above: crossed arms, four rotors and a central body; s is the span."""
    with c.group("drone"):
        for ang in (45, -45):
            c.rect(cx - 0.42 * s, cy - 0.045 * s, 0.84 * s, 0.09 * s, fill=color, rot=ang)
        for dx in (-1, 1):
            for dy in (-1, 1):
                c.circle(cx + dx * 0.3 * s, cy + dy * 0.3 * s, 0.17 * s, fill=rotor_fill, line=color, lw=0.35)
        c.rect(cx - 0.14 * s, cy - 0.14 * s, 0.28 * s, 0.28 * s, fill=color, r=0.06 * s)


def battery(c, x, y, w=2.6, level=0.7, color=None):
    """Small horizontal battery gauge with its top-left corner at (x, y)."""
    h = w * 0.42
    color = color or ("4E9A5B" if level > 0.35 else VICTIM)
    with c.group("battery"):
        c.rect(x, y, w, h, fill="FFFFFF", line=INK, lw=0.3)
        c.rect(x + w, y + h * 0.3, w * 0.08, h * 0.4, fill=INK)
        c.rect(x + w * 0.08, y + h * 0.18, (w * 0.84) * level, h * 0.64, fill=color)


def base_station(c, cx, cy, s=6.0, color=DRONE, arcs=2):
    """Radio mast on a small hut, with radio arcs; (cx, cy) is the foot of the mast, s its height."""
    with c.group("base station"):
        top = (cx, cy - s)
        c.rect(cx - 0.55 * s, cy - 0.28 * s, 0.42 * s, 0.28 * s, fill=tint(color, 0.75), line=color, lw=0.4)
        c.line([(cx - 0.18 * s, cy), top, (cx + 0.18 * s, cy)], color, 0.6)
        for f in (0.3, 0.55, 0.78):
            hw = 0.18 * s * (1 - f)
            c.line([(cx - hw, cy - f * s), (cx + hw, cy - f * s)], color, 0.35)
        c.line([(cx - 0.135 * s, cy - 0.25 * s), (cx + 0.08 * s, cy - 0.55 * s)], color, 0.3)
        c.circle(top[0], top[1], 0.07 * s, fill=color)
        for k in range(arcs):
            r = 0.2 * s + k * 0.17 * s
            for a0 in (-40, 140):  # right and left of the mast top
                c.line(arc_pts(top[0], top[1], r, a0, a0 + 80, n=12), RADIO, 0.45)


def agent(c, cx, cy, s=3.2, edge=DRONE, fill="FFFFFF", accent=None, name="LLM agent"):
    """Language-model agent drawn as a chip: rounded square with pins and two lines of 'text' inside."""
    with c.group(name):
        pin_l, pin_w = 0.17 * s, 0.075 * s
        for k in (-0.25, 0.0, 0.25):
            for (px, py, w, h) in ((cx + k * s - pin_w / 2, cy - s / 2 - pin_l, pin_w, pin_l),
                                   (cx + k * s - pin_w / 2, cy + s / 2, pin_w, pin_l),
                                   (cx - s / 2 - pin_l, cy + k * s - pin_w / 2, pin_l, pin_w),
                                   (cx + s / 2, cy + k * s - pin_w / 2, pin_l, pin_w)):
                c.rect(px, py, w, h, fill=edge)
        c.rect(cx - s / 2, cy - s / 2, s, s, fill=fill, line=edge, lw=0.45, r=0.18 * s)
        col = accent or edge
        c.line([(cx - 0.24 * s, cy - 0.1 * s), (cx + 0.24 * s, cy - 0.1 * s)], col, 0.45)
        c.line([(cx - 0.24 * s, cy + 0.12 * s), (cx + 0.1 * s, cy + 0.12 * s)], col, 0.45)


def person(c, cx, cy, h=2.4, color=VICTIM):
    """Person glyph (victim); (cx, cy) is the centre, h the height."""
    with c.group("victim"):
        c.circle(cx, cy - 0.3 * h, 0.17 * h, fill=color)
        c.rect(cx - 0.24 * h, cy - 0.1 * h, 0.48 * h, 0.6 * h, fill=color, r=0.2 * h)


def speech(c, x, y, w, h, fill="FFFFFF", edge=MUTED, tail="bl", lines=2, line_col=FAINT):
    """Speech bubble with its top-left corner at (x, y) and short grey lines for text."""
    with c.group("message"):
        tx = x + w * 0.25 if "l" in tail else x + w * 0.75
        ty = y + h if "b" in tail else y
        d = 1 if "b" in tail else -1
        c.poly([(tx - 0.5, ty - d * 0.05), (tx + 0.45 * (1 if "l" in tail else -1) - 0.0, ty + d * 0.9),
                (tx + 0.6, ty - d * 0.05)], fill=fill, line=edge, lw=0.35)
        c.rect(x, y, w, h, fill=fill, line=edge, lw=0.35, r=min(w, h) * 0.3)
        c.rect(tx - 0.45, ty - d * 0.25 - 0.2, 1.0, 0.4, fill=fill)  # hide the joint
        for k in range(lines):
            ly = y + h * (k + 1) / (lines + 1)
            c.line([(x + 0.18 * w, ly), (x + (0.82 if k < lines - 1 else 0.6) * w, ly)], line_col, 0.45)


def vector_strip(c, x, y, n=5, cell=0.9, seed=1, cmap=("2A78D6", "6B4FB5", "1BAF7A", "E0A100", "8A8A8A")):
    """A latent vector: a row of small squares with different shades, top-left corner at (x, y)."""
    rng = random.Random(seed)
    with c.group("latent vector"):
        for k in range(n):
            col = tint(cmap[rng.randrange(len(cmap))], rng.choice([0.0, 0.3, 0.55]))
            c.rect(x + k * cell, y, cell, cell, fill=col, line="FFFFFF", lw=0.25)


def waggle(c, cx, cy, w=6.0, h=3.6, deg=0.0, color=PAL["bee"], lw=0.8, runs=4):
    """Waggle dance: a straight waggle run (zig-zag) with a return loop on each side (figure of eight)."""
    with c.group("waggle dance"):
        half = w / 2
        zig = [(-half * 0.55 + i * (w * 0.55) / (runs * 2), (0.28 if i % 2 else -0.28) * h * 0.5)
               for i in range(runs * 2 + 1)]
        c.line(rot_pts(zig, cx, cy, 1.0, deg), color, lw)
        for sgn in (-1, 1):
            loop = bezier((half * 0.55, 0), (half * 1.25, sgn * h * 1.05), (-half * 1.25, sgn * h * 1.05),
                          (-half * 0.55, 0), n=30)
            pts = rot_pts(loop, cx, cy, 1.0, deg)
            c.arrow(pts[:-2], color, lw * 0.75, head=0.5 + lw * 0.6)


def flower_patch(c, cx, cy, r=2.0, seed=0, n=5, cols=("E7A1B0", "F2D16B", "B7D7A8")):
    rng = random.Random(seed)
    with c.group("flower patch"):
        c.circle(cx, cy, r, fill="EAF3E2")
        for k in range(n):
            a, d = rng.uniform(0, 360), rng.uniform(0, 0.65) * r
            x, y = cx + d * math.cos(math.radians(a)), cy + d * math.sin(math.radians(a))
            col = cols[k % len(cols)]
            for p in range(5):
                c.circle(x + 0.22 * r * math.cos(math.radians(72 * p)), y + 0.22 * r * math.sin(math.radians(72 * p)),
                         0.13 * r, fill=col)
            c.circle(x, y, 0.09 * r, fill="C08A2B")


def tree_trunk(c, x, y, w, h, color="CDB89A", edge="8B7355"):
    with c.group("tree"):
        pts = [(x + 0.1 * w, y), (x + 0.9 * w, y), (x + w, y + h * 0.97), (x + w * 1.25, y + h),
               (x - w * 0.25, y + h), (x, y + h * 0.97)]
        c.poly(pts, fill=color, line=edge, lw=0.4)
        for k in range(4):
            yy = y + h * (0.12 + 0.22 * k)
            c.line(bezier((x + w * 0.25, yy), (x + w * 0.45, yy + 1.0), (x + w * 0.35, yy + 2.6), n=8), edge, 0.3)


def cross(c, cx, cy, r=0.8, color=VICTIM, lw=0.7):
    c.line([(cx - r, cy - r), (cx + r, cy + r)], color, lw)
    c.line([(cx - r, cy + r), (cx + r, cy - r)], color, lw)


def panel_letter(c, x, y, letter, title=None):
    c.text(x, y, letter, size=8, bold=True, va="t", name=f"panel {letter}")
    if title:
        c.text(x + 3.6, y + 0.35, title, size=7, bold=True, color=INK, va="t", name=f"panel {letter} title")


# ----------------------------------------------------------------------------------------------- export
def export(c: Canvas, stem: str, out_png: bool = True):
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pptx_path = SRC_DIR / f"{stem}.pptx"
    c.save(pptx_path)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["soffice", "--headless", f"-env:UserInstallation=file://{tmp}/lo", "--convert-to", "pdf",
                        "--outdir", tmp, str(pptx_path)], check=True, capture_output=True)
        pdf_tmp = pathlib.Path(tmp) / f"{stem}.pdf"
        crop_pdf(pdf_tmp, FIG_DIR / f"{stem}.pdf", c.w, c.h)
    if out_png:
        subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(FIG_DIR / f"{stem}.pdf"),
                        str(FIG_DIR / stem)], check=True)
    print("wrote", pptx_path, FIG_DIR / f"{stem}.pdf")


def crop_pdf(src, dst, w_mm, h_mm):
    """Keep only the first page and set its boxes to the slide size (LibreOffice already uses the slide size)."""
    from pypdf import PdfReader, PdfWriter
    r = PdfReader(str(src))
    page = r.pages[0]
    w_pt, h_pt = w_mm / PT_MM, h_mm / PT_MM
    x0, y0 = float(page.mediabox.left), float(page.mediabox.top) - h_pt
    for box in (page.mediabox, page.cropbox, page.trimbox):
        box.lower_left = (x0, y0)
        box.upper_right = (x0 + w_pt, y0 + h_pt)
    wtr = PdfWriter()
    wtr.add_page(page)
    wtr.add_metadata({"/Title": pathlib.Path(dst).stem, "/Creator": "scripts/make_fig_pptx.py (python-pptx, LibreOffice)"})
    with open(dst, "wb") as f:
        wtr.write(f)


# =============================================================================================== Figure 1
FIG1_W = 180.0


# ---- panel a: animal collectives ---------------------------------------------------------------------
def vignette_bee(c, x, y, w, h):
    """Honeybee swarm: graded waggle dances, own inspection of a cavity, quorum at the chosen cavity.
    Designed for a 49 x 38 mm box; positions scale with the box."""
    X, Y = _frame(x, y, w, h, 49.0, 38.0)
    with c.group("a honeybee swarm"):
        c.text(x + 1, y, "Honeybee swarm", 7, bold=True, color=TXT["bee"])
        rng = random.Random(11)
        c.line([(X(1.0), Y(7.0)), (X(8), Y(6.6)), (X(15.0), Y(6.8))], "8B6B4A", 1.6)  # branch
        c.ellipse(X(13.6), Y(5.7), 1.3, 0.6, fill="9DBB7E", rot=-25)
        cx, cy, rx, ry = X(8.6), Y(16.6), 5.0, (Y(25.4) - Y(7.6)) / 2
        outline = []
        for t in range(0, 360, 8):  # teardrop: narrow where it hangs from the branch
            a = math.radians(t)
            outline.append((cx + rx * math.sin(a) * (0.45 + 0.55 * (1 - math.cos(a)) / 2), cy - ry * math.cos(a)))
        c.poly(outline, fill="F7DE96", line=None, name="swarm cluster")
        for k in range(22):
            t = rng.uniform(0, 2 * math.pi)
            d = math.sqrt(rng.uniform(0.02, 1.0))
            bx = cx + d * rx * 0.85 * math.sin(t) * (0.45 + 0.55 * (1 - math.cos(t)) / 2)
            by = cy - d * ry * 0.82 * math.cos(t)
            bee(c, bx, by, 2.4, rng.uniform(0, 360))
        sx, sy = X(20.6), Y(13.0)  # strong dance
        waggle(c, sx, sy, 6.6, 3.1, deg=-8, lw=1.0)
        bee(c, sx, sy - 0.2, 2.4, -8)
        wx, wy = X(20.6), Y(24.4)  # weak dance
        waggle(c, wx, wy, 3.8, 1.8, deg=8, lw=0.5)
        bee(c, wx, wy, 2.0, 8)
        c.text(sx, sy - 5.6, "strong", 6, color=MUTED, ha="c")
        c.text(wx, wy + 2.4, "weak", 6, color=MUTED, ha="c")
        c.text(X(14.0), Y(31.0), "graded waggle dances", 6, color=INK, ha="c")
        tx, tw = X(29.6), 6.2  # tree with a good (upper) and a poor (lower) cavity
        tree_trunk(c, tx, Y(3.4), tw, Y(38.0) - Y(3.4) - 0.6)
        hx, hy1, hy2 = tx + tw / 2, sy, Y(27.0)
        c.ellipse(hx, hy1, 1.7, 2.3, fill="4A3B2A")
        c.ellipse(hx, hy2, 1.0, 1.35, fill="4A3B2A")
        c.arrow(bezier((sx + 4.1, sy - 0.6), ((sx + hx) / 2, sy - 1.6), (hx - 2.3, hy1 - 0.2), n=12), PAL["bee"], 1.2)
        c.arrow(bezier((wx + 2.5, wy + 0.3), ((wx + hx) / 2 + 1, wy + 1.0), (hx - 1.4, hy2 - 0.6), n=12),
                PAL["bee"], 0.45)
        for k in range(7):  # quorum of scouts at the good cavity
            a = math.radians(-60 + k * 52)
            bee(c, hx + 2.7 * math.cos(a), hy1 + 3.0 * math.sin(a), 2.1, math.degrees(a) + 180)
        c.circle(hx, hy1, 4.6, line=PAL["bee"], lw=0.55, dash="sysDash")
        c.text(hx + 5.0, hy1, "quorum", 6, va="m")
        bee(c, hx + 2.1, hy2 + 2.1, 2.1, -140)  # a recruit inspecting the poor cavity itself
        c.text(hx + 4.0, hy2 + 1.6, "every recruit\ninspects", 6, va="m")


def vignette_ant(c, x, y, w, h):
    """Ant colony: trail marks reinforced by use and fading by evaporation. Designed for 49 x 31 mm."""
    X, Y = _frame(x, y, w, h, 49.0, 31.0)
    with c.group("a ant colony"):
        c.text(x + 1, y, "Ant colony", 7, bold=True, color=TXT["ant"])
        nx, ny = X(7.5), y + h
        c.poly(ellipse_pts(nx, ny, 6.6, 4.4, n=40, a0=180, a1=360), fill="DCC39E", line="A88B62", lw=0.4,
               name="nest mound")
        c.ellipse(nx, ny - 0.9, 1.3, 0.75, fill="4A3B2A")
        fx, fy = X(43.0), Y(10.5)
        rng = random.Random(4)
        for k in range(7):
            c.ellipse(fx + rng.uniform(-2.2, 2.2), fy + rng.uniform(-1.3, 1.3), 0.75, 0.5, fill="E6CB86",
                      line="B39A55", lw=0.3, rot=rng.uniform(0, 180))
        c.text(fx, fy - 2.0, "food", 6, color=MUTED, ha="c", va="b")
        short = bezier((nx + 1.5, ny - 4.3), (X(14), Y(15.5)), (X(30), Y(18.5)), (fx - 2.4, fy + 1.0), n=40)
        long_ = bezier((nx - 3.0, ny - 3.9), (X(-1.5), Y(5.5)), (X(24), Y(1.0)), (fx - 1.8, fy - 1.6), n=50)
        c.line(long_, tint(PAL["ant"], 0.93), 3.2)
        c.line(short, tint(PAL["ant"], 0.8), 3.4)
        for k in range(22):  # faded marks on the long trail
            (px, py), _ = point_at(long_, 0.04 + 0.92 * k / 21)
            c.circle(px, py, 0.3, fill=tint(PAL["ant"], 0.55 + 0.3 * abs(math.sin(k * 1.7))))
        for k in range(17):  # strong marks on the short trail
            (px, py), _ = point_at(short, 0.05 + 0.9 * k / 16)
            c.circle(px, py, 0.38, fill=PAL["ant"])
        for k, f in enumerate((0.16, 0.38, 0.6, 0.82)):
            (px, py), ang = point_at(short, f)
            ant(c, px, py, 2.6, ang if k % 2 == 0 else ang + 180)
        (px, py), ang = point_at(long_, 0.5)
        ant(c, px, py, 2.4, ang)
        c.text(X(8.6), Y(9.6), "marks\nevaporate", 6, va="t")
        c.text(X(27.5), Y(19.8), "trail marks,\nreinforced by use", 6, va="t")


def vignette_flock(c, x, y, w, h):
    """Bird flock: each bird aligns with a few nearest neighbours, so noisy headings average out.
    Designed for 49 x 31 mm."""
    X, Y = _frame(x, y, w, h, 49.0, 31.0)
    with c.group("a bird flock"):
        c.text(x + 1, y, "Bird flock", 7, bold=True, color=TXT["flock"])
        rng = random.Random(7)
        pts = []
        for i in range(6):
            for j in range(3):
                pts.append((X(4.0 + i * 7.6 + j * 1.6) + rng.uniform(-1.4, 1.4),
                            Y(8.6 + j * 6.2 - i * 0.4) + rng.uniform(-1.2, 1.2)))
        focal = min(range(len(pts)), key=lambda i: math.dist(pts[i], (X(24.0), Y(14.8))))
        fpos = pts[focal]
        nn = sorted((i for i in range(len(pts)) if i != focal), key=lambda i: math.dist(pts[i], fpos))[:3]
        rad = math.dist(pts[nn[-1]], fpos) + 2.2
        c.circle(fpos[0], fpos[1], rad, fill=tint(PAL["flock"], 0.9), line=PAL["flock"], lw=0.45, dash="sysDash")
        for i in nn:
            c.line(trim_path([fpos, pts[i]], 1.2, 1.4), PAL["flock"], 0.6)
        for i, (px, py) in enumerate(pts):
            heading = -32 + rng.gauss(0, 13)
            if i == focal:
                bird(c, px, py, 4.8, -32, color=PAL["flock"])
            else:
                bird(c, px, py, 4.2, heading, color=tint(BIRD, 0.1 if i in nn else 0.35))
        c.text(x + w / 2, Y(26.0), "aligns with a few neighbours" if os.environ.get("NATURE_FIG_STYLE", "") == "nmi"
               else "aligns with a few neighbours;\nnoisy headings average out", 6, ha="c")    # v77: shorter in the NMI figure


def inset_wolf(c, cx, cy, r):
    k = r / 6.4
    wolf(c, cx - 1.6 * k, cy - 2.2 * k, 5.6 * k, color=tint(WOLF, 0.15))
    wolf(c, cx + 1.8 * k, cy + 0.6 * k, 6.4 * k, color=WOLF)
    wolf(c, cx - 2.6 * k, cy + 3.1 * k, 5.2 * k, color=tint(WOLF, 0.3))
    return "Wolf pack", "hunt in\ngroups"


def inset_fish(c, cx, cy, r):
    k = r / 6.4
    rng = random.Random(5)
    for i in range(3):
        for j in range(3):
            fish(c, cx + k * (-3.6 + i * 3.4 + rng.uniform(-0.6, 0.6) - j * 0.6),
                 cy + k * (-3.4 + j * 3.2 + rng.uniform(-0.4, 0.4)), 2.8 * k, -8 + rng.gauss(0, 5))
    return "Fish school", "quorum\nresponse"


def inset_slime(c, cx, cy, r):
    slime_network(c, cx, cy, r * 0.82)
    return "Slime mould", "tubes grow\nwith flow"


def inset_firefly(c, cx, cy, r):
    k = r / 6.4
    firefly(c, cx - 2.6 * k, cy - 2.2 * k, 3.8 * k, deg=-60)
    firefly(c, cx + 2.9 * k, cy - 1.0 * k, 3.8 * k, deg=-120)
    firefly(c, cx - 0.4 * k, cy + 3.0 * k, 3.8 * k, deg=-80)
    return "Fireflies", "flashes\nsynchronize"


def inset_threshold(c, cx, cy, r):
    k = r / 6.4
    level = cy - 1.0 * k
    for dx, thr in ((-3.6, 0.25), (0.0, 0.8), (3.6, 0.45)):
        gx, gy0, gh = cx + dx * k, cy - 4.4 * k, 4.4 * k
        tick = gy0 + gh * (1 - thr)
        active = tick > level
        c.rect(gx - 0.5, gy0, 1.0, gh, fill="FFFFFF", line=MUTED, lw=0.3)
        c.rect(gx - 0.5, tick, 1.0, gy0 + gh - tick, fill=PAL["threshold"] if active else FAINT)
        bee(c, gx, cy + 2.6 * k, 2.4 * k, -90, body=BEE_BODY if active else "D9D2C0")
    c.line([(cx - 5.2 * k, level), (cx + 5.2 * k, level)], INK, 0.45, dash="sysDash")
    return "Division of labour", "shared need,\nown thresholds"


A_INSETS = [inset_wolf, inset_fish, inset_slime, inset_firefly, inset_threshold]


def evolution_box(c, x, y, w, h, fill=TILE, wide=None):
    """Selection on individuals (a copy of one agent replaces another agent) or on groups (a copy of one colony
    replaces another colony). Amber agents share what they find, grey agents do not. Lays the two diagrams out
    side by side in a wide box and one above the other in a tall box."""
    share, keep = PAL["bee"], tint(PAL["solitary"], 0.25)
    wide = (w > h) if wide is None else wide
    with c.group("a evolution"):
        c.rect(x, y, w, h, fill=fill, r=1.5)
        c.text(x + 1.5, y + 1.0, "Evolution", 7, bold=True)
        if wide:
            ix, iy, gx, gy = x + w * 0.26, y + 5.0, x + w * 0.74, y + 5.0
            c.line([(x + w / 2, y + 5.5), (x + w / 2, y + h - 6.5)], RULE, 0.4)
        else:
            ix, iy, gx, gy = x + w / 2, y + 5.6, x + w / 2, y + 37.0
            c.line([(x + 2, gy - 1.6), (x + w - 2, gy - 1.6)], RULE, 0.4)
        # selection on individuals
        c.text(ix, iy, "on individuals", 6, bold=True, ha="c")
        cr = min(8.0, (h - 22.0) / 2) if wide else 8.2
        ccx, ccy = ix, iy + 3.2 + cr
        c.circle(ccx, ccy, cr, fill="FFFFFF", line=FAINT, lw=0.4)
        f = cr / 8.2
        dots = [(-4.6, -1.0, share), (-1.8, -4.6, keep), (2.0, -4.4, share), (4.8, -0.6, keep),
                (-2.4, 2.2, keep), (1.4, 1.4, share), (-0.6, 5.4, share), (3.4, 4.4, keep)]
        for dx, dy, col in dots:
            c.circle(ccx + dx * f, ccy + dy * f, 1.0, fill=col)
        src, dst = dots[0], dots[3]
        c.circle(ccx + src[0] * f, ccy + src[1] * f, 1.6, line=INK, lw=0.5)
        cross(c, ccx + dst[0] * f, ccy + dst[1] * f, 1.2, INK, 0.55)
        c.arrow(bezier((ccx + src[0] * f + 1.0, ccy + src[1] * f - 1.6), (ccx, ccy - 2.6 * f),
                       (ccx + dst[0] * f - 1.6, ccy + dst[1] * f - 1.2), n=20), INK, 0.5)
        c.text(ix, ccy + cr + 0.8, "a copy of one agent\nreplaces another", 6, color=MUTED, ha="c")
        # selection on groups
        c.text(gx, gy, "on groups", 6, bold=True, ha="c")
        cr2 = 3.2 if wide else 4.1
        sp = 7.2 if wide else (w / 2 - 6.6)
        cy2 = ccy - 1.8 if wide else gy + 13.8
        cols = [(gx - sp, 3), (gx, 2), (gx + sp, 0)]
        lay = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
        for px, ns in cols:
            c.circle(px, cy2, cr2, fill="FFFFFF", line=FAINT, lw=0.4)
            for kk, (dx, dy) in enumerate(lay):
                c.circle(px + dx * cr2 * 0.37, cy2 + dy * cr2 * 0.37, cr2 * 0.24, fill=share if kk < ns else keep)
        c.circle(cols[0][0], cy2, cr2 + 0.7, line=INK, lw=0.5)
        cross(c, cols[2][0], cy2, cr2 * 0.78, INK, 0.6)
        if wide:  # arc below the colonies
            arc = bezier((cols[0][0] + 1.0, cy2 + cr2 + 1.0), (gx, cy2 + cr2 + 8.5), (cols[2][0] - 1.0, cy2 + cr2 + 1.0),
                         n=24)
            cap_y = cy2 + cr2 + 5.6
        else:
            arc = bezier((cols[0][0] + 1.4, cy2 - cr2 - 1.0), (gx, cy2 - 15.0), (cols[2][0] - 1.4, cy2 - cr2 - 1.0), n=24)
            cap_y = cy2 + cr2 + 1.4
        c.arrow(arc, INK, 0.5)
        c.text(gx, cap_y, "a copy of one colony\nreplaces another", 6, color=MUTED, ha="c")
        ly = y + h - 2.8
        c.circle(x + 3.0, ly, 0.95, fill=share)
        c.text(x + 4.6, ly, "shares finds", 6, va="m")
        c.circle(x + w / 2 + 2.6, ly, 0.95, fill=keep)
        c.text(x + w / 2 + 4.2, ly, "does not", 6, va="m")


def panel_a(c, y0):
    panel_letter(c, 2, y0, "a", "Natural collectives and the mechanism each contributes")
    vy, vh = y0 + 5.5, 46.0
    vignette_bee(c, 2.0, vy, 46.0, vh)
    vignette_ant(c, 49.5, vy, 44.0, vh - 6.0)
    vignette_flock(c, 95.0, vy, 44.0, vh - 2.0)
    iy, ih = vy + vh + 1.0, 21.5
    n = len(A_INSETS)
    iw = (139.0 - 2.0) / n
    for k, fn in enumerate(A_INSETS):
        cx, cy, r = 2.0 + iw * (k + 0.5), iy + 6.4, 6.2
        with c.group(f"a inset {fn.__name__[6:]}"):
            c.circle(cx, cy, r, fill=TILE)
            title, sub = fn(c, cx, cy, r)
            c.text(cx, cy + r + 0.6, title, 6, bold=True, ha="c")
            c.text(cx, cy + r + 2.9, sub, 6, color=MUTED, ha="c", lsp=0.95)
    evolution_box(c, 141.0, vy, 37.0, iy + ih - vy)
    return iy + ih


# ---- panel b: information-flow designs -------------------------------------------------------------------
AG = 3.0  # agent size in panel b


def _pos(gx, gy, gw, gh, f):
    return [(gx + a * gw, gy + b * gh) for a, b in f]


def _link(c, p, q, col, lw, both=False, gap=AG * 0.72, dash=None, arrow=True):
    d = math.dist(p, q)
    if d <= 2 * gap:
        return
    a = (p[0] + (q[0] - p[0]) * gap / d, p[1] + (q[1] - p[1]) * gap / d)
    b = (q[0] - (q[0] - p[0]) * gap / d, q[1] - (q[1] - p[1]) * gap / d)
    if arrow:
        c.arrow([a, b], col, lw, both=both, dash=dash)
    else:
        c.line([a, b], col, lw, dash=dash)


def design_solitary(c, gx, gy, gw, gh, col):
    for p in _pos(gx, gy, gw, gh, [(0.1, 0.15), (0.5, 0.1), (0.9, 0.2), (0.18, 0.85), (0.56, 0.78), (0.9, 0.86)]):
        c.circle(p[0], p[1], 2.6, line=FAINT, lw=0.4, dash="sysDot")
        agent(c, *p, AG)


def design_bee(c, gx, gy, gw, gh, col):
    scout, *rec = _pos(gx, gy, gw, gh, [(0.08, 0.5), (0.5, 0.1), (0.5, 0.5), (0.5, 0.9)])
    site = (gx + 0.9 * gw, gy + 0.42 * gh)
    for q, lw in zip(rec, (1.4, 0.8, 0.4)):
        _link(c, scout, q, col, lw)
    for q in rec:
        _link(c, q, site, tint(col, 0.35), 0.4, gap=2.2, dash="sysDot")
    c.circle(site[0], site[1], 3.0, line=col, lw=0.5, dash="sysDash")
    c.hexagon(site[0], site[1], 1.25, fill=tint(col, 0.2))
    c.text(site[0], site[1] + 3.3, "quorum", 6, ha="c", color=TXT["bee"])
    for p in [scout] + rec:
        agent(c, *p, AG)


def design_ant(c, gx, gy, gw, gh, col):
    trail = bezier((gx - 0.3, gy + 0.55 * gh), (gx + 0.35 * gw, gy + 0.2 * gh), (gx + 0.6 * gw, gy + 0.85 * gh),
                   (gx + gw + 0.3, gy + 0.45 * gh), n=40)
    for k in range(20):
        (px, py), _ = point_at(trail, k / 19)
        c.circle(px, py, 0.42, fill=tint(col, min(0.85, k / 19 * 0.9)))
    ags = _pos(gx, gy, gw, gh, [(0.12, 0.1), (0.42, 0.9), (0.7, 0.12), (0.93, 0.92)])
    for k, p in enumerate(ags):
        (tx, ty), _ = point_at(trail, [0.12, 0.42, 0.7, 0.93][k])
        if k % 2 == 0:  # agent leaves a mark
            c.arrow([(p[0], p[1] + AG * 0.75), (tx, ty - 0.8)], col, 0.5)
        else:  # agent reads the marks
            c.arrow([(tx, ty + 0.8), (p[0], p[1] - AG * 0.75)], col, 0.5)
        agent(c, *p, AG)


def design_flock(c, gx, gy, gw, gh, col):
    pts = _pos(gx, gy, gw, gh, [(0.08, 0.2), (0.36, 0.08), (0.66, 0.22), (0.94, 0.12), (0.2, 0.86),
                                (0.48, 0.62), (0.8, 0.8)])
    edges = set()
    for i, p in enumerate(pts):
        for j in sorted((j for j in range(len(pts)) if j != i), key=lambda j: math.dist(pts[j], p))[:3]:
            edges.add(tuple(sorted((i, j))))
    focal = 5
    # v56 fact check: thick = the highlighted agent's own three nearest neighbours (its links to the agents that
    # picked it as one of their three are drawn thin, like every other link)
    own = {tuple(sorted((focal, j))) for j in sorted((j for j in range(len(pts)) if j != focal),
                                                     key=lambda j: math.dist(pts[j], pts[focal]))[:3]}
    for i, j in edges | own:
        if (i, j) not in own:
            _link(c, pts[i], pts[j], tint(col, 0.45), 0.4, arrow=False)
    for i, j in own:
        _link(c, pts[i], pts[j], col, 0.9, arrow=False)
    for k, p in enumerate(pts):
        agent(c, *p, AG, fill=tint(col, 0.75) if k == focal else "FFFFFF")


def design_coordinator(c, gx, gy, gw, gh, col):
    hub = (gx + 0.5 * gw, gy + 0.5 * gh)
    ring = _pos(gx, gy, gw, gh, [(0.1, 0.12), (0.5, 0.0), (0.9, 0.12), (0.9, 0.88), (0.5, 1.0), (0.1, 0.88)])
    for p in ring:
        _link(c, hub, p, col, 0.5, both=True)
    for p in ring:
        agent(c, *p, AG)
    agent(c, *hub, AG * 1.12, fill=tint(col, 0.75), name="coordinator agent")


def design_broadcast(c, gx, gy, gw, gh, col):
    ring = _pos(gx, gy, gw, gh, [(0.1, 0.15), (0.5, 0.0), (0.9, 0.15), (0.9, 0.85), (0.5, 1.0), (0.1, 0.85)])
    for i in range(len(ring)):
        for j in range(i + 1, len(ring)):
            _link(c, ring[i], ring[j], col, 0.4, arrow=False)
    for p in ring:
        agent(c, *p, AG)


def design_threshold(c, gx, gy, gw, gh, col):
    gtop, gbot = gy - 0.4, gy + 0.56 * gh
    level = gtop + 0.42 * (gbot - gtop)
    bx = gx + gw - 1.3
    c.rect(bx - 1.2, gtop, 2.4, gbot - gtop, fill="FFFFFF", line=col, lw=0.45)
    c.rect(bx - 1.2, level, 2.4, gbot - level, fill=tint(col, 0.35))
    c.text(bx, gbot + 0.5, "need", 6, ha="c", va="t", color=TXT["threshold"])
    c.line([(gx - 0.8, level), (bx - 1.4, level)], INK, 0.45, dash="sysDash")
    for k, thr in enumerate((0.75, 0.3, 0.5)):
        ax = gx + (0.06 + 0.27 * k) * gw
        tick = gbot - (gbot - gtop) * thr
        active = tick > level
        c.rect(ax + 1.9, gtop, 1.0, gbot - gtop, fill="FFFFFF", line=MUTED, lw=0.3)
        c.rect(ax + 1.9, tick, 1.0, gbot - tick, fill=col if active else FAINT)
        agent(c, ax, gy + 0.86 * gh, AG, fill=tint(col, 0.7) if active else "FFFFFF")


def design_wolf(c, gx, gy, gw, gh, col):
    """Hunting pairs: the lead chooses where the pair goes, the flank searches beside it and joins it at a find;
    pair-mates share position and finds (thick link)."""
    for k, lx in enumerate((0.06, 0.58)):
        lead, flank = (gx + lx * gw, gy + 0.1 * gh), (gx + lx * gw, gy + 0.9 * gh)
        goal = (gx + (lx + 0.3) * gw, gy + 0.5 * gh)
        c.line(trim_path([lead, flank], 2.2, 2.2), col, 1.1)
        _link(c, lead, goal, col, 0.6, gap=2.3)
        _link(c, flank, goal, tint(col, 0.3), 0.5, gap=2.3, dash="sysDash")
        for r, f in ((1.6, "FFFFFF"), (1.0, tint(col, 0.6)), (0.4, col)):
            c.circle(goal[0], goal[1], r, fill=f, line=col, lw=0.35)
        agent(c, *lead, AG, fill=tint(col, 0.65))
        agent(c, *flank, AG)
        if k == 1:
            # v36 model check: the ringed target is named
            c.text(goal[0], goal[1] + 2.0, "prey", 6, ha="c", va="t", color=TXT["wolf"])
            c.text(lead[0] + 2.4, lead[1], "lead", 6, va="m", color=TXT["wolf"])
            c.text(flank[0] + 2.4, flank[1], "flank", 6, va="m", color=TXT["wolf"])


def design_fish(c, gx, gy, gw, gh, col):
    optA, optB = (gx + 0.94 * gw, gy + 0.06 * gh), (gx + 0.94 * gw, gy + 0.94 * gh)
    c.circle(optB[0], optB[1], 3.0, line=FIRE, lw=0.6, dash="sysDash")      # v56: B lies near the fire (danger zone)
    for o, lab, fc, tc in ((optA, "A", "FFFFFF", TXT["fish"]), (optB, "B", col, "FFFFFF")):
        c.hexagon(o[0], o[1], 1.7, fill=fc, line=col, lw=0.45)
        c.text(o[0], o[1], lab, 6, ha="c", va="m", bold=True, color=tc, w=3.0)
    nbrs = _pos(gx, gy, gw, gh, [(0.06, 0.5), (0.3, 0.92), (0.5, 0.66)])
    other = (gx + 0.3 * gw, gy + 0.08 * gh)
    focal = (gx + 0.64 * gw, gy + 0.3 * gh)
    for p in nbrs:
        _link(c, p, optB, col, 0.45, gap=2.1)
    _link(c, other, optA, FAINT, 0.45, gap=2.1)
    c.circle(focal[0], focal[1], 2.6, line=col, lw=0.45, dash="sysDash")
    _link(c, focal, optB, col, 0.7, gap=2.4, dash="sysDash")
    for p in nbrs + [other, focal]:
        agent(c, *p, AG)


def design_slime(c, gx, gy, gw, gh, col):
    """v56 fact check: the code's network (rescueenv/mission.py channels()) links the base to each reported victim
    site; a link thickens with the victims waiting at its site and falls with distance from the base, and withers
    when nobody waits there. Drawn: the base at the left, five sites (hexagons), people for the waiting victims."""
    src = (gx + 0.0 * gw, gy + 0.5 * gh)
    sites = _pos(gx, gy, gw, gh, [(0.62, 0.05), (0.8, 0.28), (0.7, 0.52), (0.88, 0.76), (0.58, 0.95)])
    waiting = (3, 1, 2, 0, 1)
    lws = (2.2, 0.7, 1.4, 0.3, 0.7)
    for p, lw, n in zip(sites, lws, waiting):
        c.line([src, p], col if lw > 1 else tint(col, 0.35), lw)
    base_station(c, src[0] + 1.6, src[1] + 1.2, s=3.4, arcs=0)
    for p, n in zip(sites, waiting):
        c.hexagon(p[0], p[1], 1.3, fill="FFFFFF", line=col, lw=0.45)
        for k in range(n):
            person(c, p[0] + 2.4 + 1.1 * k, p[1], 1.9)
    c.text(src[0] + 1.2, src[1] + 2.0, "base", 6, ha="c", va="t", color=TXT["slime"])
    ag = (src[0] + 1.6, gy + 0.07 * gh)                       # v56: a drone reads the links the base keeps
    c.arrow(trim_path([(src[0] + 1.6, src[1] - 3.6), ag], 0.0, 2.0), col, 0.45)
    agent(c, *ag, AG)


def design_firefly(c, gx, gy, gw, gh, col):
    # check round 2 of the v30 feedback: the ring 8% flatter, so that the lowest agent's rays clear the card's edge
    ring = _pos(gx, gy, gw, gh, [(0.1, 0.13), (0.5, 0.0), (0.9, 0.13), (0.9, 0.79), (0.5, 0.92), (0.1, 0.79)])
    for p in ring:
        for k in range(8):
            a = math.radians(22.5 + 45 * k)
            c.line([(p[0] + 2.05 * math.cos(a), p[1] + 2.05 * math.sin(a)),
                    (p[0] + 2.75 * math.cos(a), p[1] + 2.75 * math.sin(a))], col, 0.45)
        agent(c, *p, AG)
    mx, my, pw, ph = gx + 0.5 * gw, gy + 0.46 * gh, 2.0, 2.4
    x0 = mx - 3.5 * pw
    pts = [(x0, my + ph / 2)]
    for k in range(3):
        xs = x0 + pw * (0.5 + 2 * k)
        pts += [(xs, my + ph / 2), (xs, my - ph / 2), (xs + pw, my - ph / 2), (xs + pw, my + ph / 2)]
    pts.append((x0 + 7 * pw, my + ph / 2))
    c.line(pts, col, 0.6)


# Labels that scripts/nature_fig1_overview.py overrides (the v20 factual fixes of the Nature Fig. 1); the defaults
# keep the other overview figures drawn by this module unchanged.
KEY_AGENT = "LLM agent: same\nmodel and prompt\nrules in all designs"
RECORD_LABEL = "shared record with evidence"
RECORD_LABEL_GAP = 4.45          # mm above the record card's centre to the bottom of a two-line label
# v41: Mosaic's subtitle and an optional muted footer (lines of text) under its drawing; scripts/nature_fig1_overview.py
# sets them for Fig. 1 of the Nature draft, so that the older overview keeps its look.
MOSAIC_SUB = "  no hub, no commander"
MOSAIC_FOOTER = ()
MOSAIC_FOOTER_LINE = 2.55        # mm per footer line
# v41 audit: copies of the record drawn behind Mosaic's card (each agent holds its own copy), and the card's height
RECORD_STACK = 0
RECORD_H = 8.4


def design_legend(c, x, y, w, h):
    """Key to the symbols used in the design tiles."""
    with c.group("b key"):
        c.rect(x, y, w, h, fill="FFFFFF", line=RULE, lw=0.4, r=1.2, dash="sysDash")
        c.text(x + 1.3, y + 0.9, "Key", 7, bold=True)
        ix = x + 3.0
        agent(c, ix, y + 7.4, 2.8)
        c.text(ix + 2.8, y + 7.4, KEY_AGENT, 6, va="m", lsp=0.95)
        rows = [("arrow", "message or signal"), ("mark", "shared mark"), ("site", "site, option or task"),
                ("focal", "highlighted agent")]
        yy = y + 13.6
        for kind, lab in rows:
            if kind == "arrow":
                c.arrow([(ix - 1.8, yy), (ix + 1.8, yy)], INK, 0.6)
            elif kind == "mark":
                for k in range(4):
                    c.circle(ix - 1.5 + k, yy, 0.38, fill=tint(INK, k * 0.22))
            elif kind == "site":
                c.hexagon(ix, yy, 1.2, fill=FAINT)
            else:
                agent(c, ix, yy, 2.2, fill=tint(PAL["solitary"], 0.6))
            c.text(ix + 2.8, yy, lab, 6, va="m")
            yy += 3.5


# (name, subtitle, palette key, drawing function, animal icon)
DESIGNS_MAIN = [
    ("Solitary", "own observations only", "solitary", design_solitary, None),
    ("Bee", "graded dances, own\ninspection, quorum", "bee", design_bee, "bee"),
    ("Ant", "anonymous marks\nthat evaporate", "ant", design_ant, "ant"),
    ("Flock", "follow the three\nnearest neighbours", "flock", design_flock, "bird"),
    ("Coordinator", "one agent reads all\nreports, assigns all", "hierarchy", design_coordinator, None),
    ("Broadcast", "every message reaches\nall agents in radio contact", "broadcast", design_broadcast, None),
]
DESIGNS_FURTHER = [
    ("Response threshold", "shared need (dashed), own\nthreshold per drone (bar)", "threshold", design_threshold, "bee"),
    ("Wolf pack", "fixed pairs share finds;\nprompt: one leads, one flanks", "wolf", design_wolf, "wolf"),
    ("Fish school", "see neighbours' moves; go to a\nsite near fire only together", "fish", design_fish, "fish"),
    ("Slime mould", "links to sites with waiting\nvictims thicken, others wither", "slime", design_slime, "slime"),
    ("Fireflies", "few messages, sent at\nsynchronized flashes", "firefly", design_firefly, "firefly"),
]
ROW_LABELS = ("Designs from natural collectives and from LLM multi-agent systems",
              "Further designs from nature")


def tile_icon(c, kind, cx, cy):
    if kind == "bee":
        bee(c, cx, cy, 3.6, -30)
    elif kind == "ant":
        ant(c, cx, cy, 3.6, -30)
    elif kind == "bird":
        bird(c, cx, cy, 4.2, -35)
    elif kind == "wolf":
        wolf(c, cx, cy + 0.2, 5.0)
    elif kind == "fish":
        fish(c, cx, cy, 4.2, 0)
    elif kind == "slime":
        slime_network(c, cx, cy, 2.2)
    elif kind == "firefly":
        firefly(c, cx, cy, 3.2, -60)


def design_tile(c, x, y, w, h, spec, fill=TILE):
    name, sub, key, fn, icon = spec
    col = PAL[key]
    with c.group(f"b design {name}"):
        c.rect(x, y, w, h, fill=fill, line=None if fill == TILE else "DCE3E2", lw=0.35, r=1.2)
        c.text(x + 1.3, y + 0.9, name, 7, bold=True, color=TXT[key])
        c.text(x + 1.3, y + 3.9, sub, 6, color=MUTED, lsp=0.95)
        if icon:
            tile_icon(c, icon, x + w - 3.3, y + 3.0)
        fn(c, x + 2.6, y + 11.0, w - 5.2, h - 13.6, col)


def panel_b(c, y0):
    panel_letter(c, 2, y0, "b", "Information-flow designs between otherwise identical LLM agents")
    th, gap = 28.0, 1.6
    y = y0 + 5.2
    rows = [(ROW_LABELS[0], DESIGNS_MAIN, False), (ROW_LABELS[1], DESIGNS_FURTHER, True)]
    ncol = max(len(DESIGNS_MAIN), len(DESIGNS_FURTHER) + 1)
    tw = (FIG1_W - 4.0 - gap * (ncol - 1)) / ncol
    for label, specs, with_key in rows:
        c.text(2.0, y, label, 6, italic=True, color=MUTED)
        y += 2.9
        for k, spec in enumerate(specs):
            design_tile(c, 2.0 + k * (tw + gap), y, tw, th, spec)
        if with_key:
            design_legend(c, 2.0 + len(specs) * (tw + gap), y, tw, th)
        y += th + 1.4
    return y


# ---- panel c: test settings ----------------------------------------------------------------------------------
def mini_nest(c, x, y, w, h):
    nest = (x + 0.3 * w, y + 0.58 * h)
    sites = [((0.04, 0.2), 0.3), ((0.6, 0.28), 0.85), ((0.94, 0.62), 0.55), ((0.58, 1.0), 0.4), ((0.04, 1.0), 0.65)]
    for (fx, fy), q in sites:
        c.line([nest, (x + fx * w, y + fy * h)], RULE, 0.4, dash="sysDot")
    c.hexagon(*nest, 1.5, fill=INK)
    c.text(nest[0], nest[1] + 1.9, "nest", 6, ha="c", va="t", color=MUTED)   # v36 model check: the hexagon named
    for k, ((fx, fy), q) in enumerate(sites):
        p = (x + fx * w, y + fy * h)
        c.circle(p[0], p[1], 1.25, fill=tint(GOOD, 1 - q), line=GOOD, lw=0.35)
        if k == 1:  # quorum of scouts at the best cavity
            for j in range(3):
                a = math.radians(150 + 60 * j)
                bee(c, p[0] + 2.1 * math.cos(a + math.pi / 2), p[1] + 2.1 * math.sin(a + math.pi / 2), 1.6, 60 * j)
        if k == 2:
            c.circle(p[0], p[1], 2.1, line=VICTIM, lw=0.45, dash="sysDash")
            c.text(p[0], p[1] + 2.3, "decoy", 6, ha="c", color=VICTIM)


def mini_forage(c, x, y, w, h):
    nest, food = (x + 0.1 * w, y + 0.6 * h), (x + 0.88 * w, y + 0.6 * h)
    c.line(bezier(nest, (x + 0.5 * w, y - 0.25 * h), food, n=30), FAINT, 0.9)
    lower = bezier(nest, (x + 0.5 * w, y + 0.1 * h), food, n=30)
    c.line(lower, FAINT, 0.9)
    c.line([nest, food], VICTIM, 0.8, dash="sysDash")
    c.text(x + 0.5 * w, y + 0.6 * h + 0.5, "opens later", 6, ha="c", color=VICTIM)
    c.hexagon(*nest, 1.5, fill=INK)
    flower_patch(c, food[0], food[1], 1.9, seed=1)
    (px, py), ang = point_at(lower, 0.45)
    ant(c, px, py, 2.1, ang)


def mini_compete(c, x, y, w, h):
    own, rival = (x + 0.12 * w, y + 0.78 * h), (x + 0.88 * w, y + 0.35 * h)
    patches = [(x + 0.42 * w, y + 0.25 * h), (x + 0.6 * w, y + 0.85 * h)]
    for k, p in enumerate(patches):
        flower_patch(c, p[0], p[1], 1.8, seed=4 + k)
    for p in patches:
        for src, col in ((own, ANT_BODY), (rival, "8F8F8F")):
            (ax, ay), ang = point_at([src, p], 0.5)
            ant(c, ax, ay, 2.2, ang, color=col)
    c.hexagon(*own, 1.5, fill=INK)
    c.hexagon(*rival, 1.5, fill="9A9A9A")
    c.text(rival[0], rival[1] - 1.9, "rival", 6, ha="c", va="b", color=MUTED)


def mini_migrate(c, x, y, w, h):
    start, goal = (x + 0.1 * w, y + 0.85 * h), (x + 0.86 * w, y + 0.28 * h)
    hawk = (x + 0.52 * w, y + 0.36 * h)
    c.circle(goal[0], goal[1], 2.4, fill=tint(GOOD, 0.6), line=GOOD, lw=0.35)
    c.circle(hawk[0], hawk[1], 3.4, fill=tint(VICTIM, 0.86))
    bird(c, hawk[0], hawk[1], 4.2, -100, color=VICTIM)
    route = bezier(start, (x + 0.45 * w, y + 0.95 * h), (x + 0.6 * w, y + 0.5 * h), goal, n=40)
    c.line(route, FAINT, 0.6, dash="sysDash")
    for f in (0.22, 0.42, 0.62, 0.8):
        (px, py), ang = point_at(route, f)
        bird(c, px, py, 2.4, ang, color=BIRD)
    cross(c, hawk[0] - 2.4, hawk[1] + 1.8, 0.6, VICTIM, 0.6)
    c.text(hawk[0] - 3.3, hawk[1] + 1.8, "taken", 6, ha="r", va="m", color=VICTIM)   # v36 model check
    c.circle(*start, 0.5, fill=INK)


def setting_natureenv(c, x, y, w, h):
    with c.group("c NatureEnv"):
        c.text(x + 0.5, y, "NatureEnv ecological missions", 7, bold=True)
        mw, mh = (w - 1.6) / 2, (h - 5.6) / 2
        minis = [("nest-site choice", mini_nest), ("foraging and trails", mini_forage), ("competition", mini_compete),
                 ("migration, some hawks", mini_migrate)]
        for k, (lab, fn) in enumerate(minis):
            mx, my = x + (k % 2) * (mw + 1.6), y + 4.0 + (k // 2) * (mh + 1.6)
            c.rect(mx, my, mw, mh, fill="F2F5EC", r=1.0)
            c.text(mx + 1.0, my + 0.8, lab, 6, color=INK)
            fn(c, mx + 2.2, my + 4.6, mw - 4.4, mh - 6.6)


def rubble_block(c, cx, cy, size, rng, n=4, box=None):
    for k in range(n):
        px, py = cx + rng.uniform(-0.6, 0.6) * size, cy + rng.uniform(-0.45, 0.45) * size
        r = size * rng.uniform(0.18, 0.32)
        m = rng.choice((4, 5, 5, 6))
        a0 = rng.uniform(0, 90)
        pts = [(px + r * rng.uniform(0.6, 1.1) * math.cos(math.radians(a0 + 360 * i / m)),
                py + r * rng.uniform(0.6, 1.1) * math.sin(math.radians(a0 + 360 * i / m))) for i in range(m)]
        if box:
            pts = clip_polygon(pts, *box)
            if len(pts) < 3:
                continue
        c.poly(pts, fill=RUBBLE, line=RUBBLE_EDGE, lw=0.3)


SENSE_R = 4.6          # sensing circle radius in icon units; Fig. 1 sets 3.0 (radio 12 cells : sensing 2 cells = 6 : 1)


def sar_map(c, x, y, w, h, detail=True, road=True):
    """Drone search and rescue in a disaster area. Positions are fractions of the map, so the scene scales.
    Ranges are clipped to the map because PowerPoint shapes cannot be clipped."""
    u = min(w, h) / 44.0  # icon scale
    P = lambda fx, fy: (x + fx * w, y + fy * h)  # noqa: E731
    box = (x, y, x + w, y + h)
    rng = random.Random(21)
    c.rect(x, y, w, h, fill="F7F7F5", name="map background")
    # searched cells and grid
    g = h / 10.0 if detail else h / 7.0
    nx, ny = int(math.ceil(w / g)), int(math.ceil(h / g))
    for i in range(nx):
        for j in range(ny):
            cx_, cy_ = (i + 0.5) * g / w, (j + 0.5) * g / h
            if cx_ < 0.64 and cy_ > 0.28 and rng.random() < 0.72:
                c.rect(x + i * g, y + j * g, min(g, w - i * g), min(g, h - j * g), fill="E3EDF6", name="searched cell")
    for i in range(1, nx):
        c.line([(x + i * g, y), (x + i * g, y + h)], "E2E2DE", 0.25)
    for j in range(1, ny):
        c.line([(x, y + j * g), (x + w, y + j * g)], "E2E2DE", 0.25)
    # road
    road_on = road
    road = bezier(P(0.0, 0.64), P(0.3, 0.64), P(0.5, 0.36), P(0.5, 0.0), n=30)  # leaves the map at right angles
    if road_on:
        c.line(road, "D8D8D3", 4.4 * u, cap="flat")
        c.line(road, "FFFFFF", 2.8 * u, cap="flat")
    # fire: burnt area, earlier front, current front with flames and spread arrows

    def front(fx0, amp, ph):
        return [P(fx0 + amp * math.sin(t * 6.0 + ph) + 0.025 * math.sin(t * 13 + ph), t) for t in
                [k / 48 for k in range(49)]]
    now = front(0.81, 0.032, 0.6)
    before = front(0.91, 0.028, 1.4)
    c.poly(now + [P(1.0, 1.0), P(1.0, 0.0)], fill=FIRE_LIGHT, name="burning area")
    c.poly(before + [P(1.0, 1.0), P(1.0, 0.0)], fill="F8CDAA", name="burnt area")
    if detail:
        c.line(before, FIRE_OLD, 0.6, dash="sysDash", name="earlier front")
    c.line(now, FIRE, 1.0, name="fire front")
    with c.group("flames"):
        for k in range(2, 48, 4):
            (px, py), _ = point_at(now, k / 48)
            s = 0.95 * u
            c.poly([(px + 0.1, py - 0.6 * s), (px - 1.5 * s, py), (px + 0.1, py + 0.6 * s)], fill=FIRE)
    # rubble of collapsed buildings
    sites = ((0.2, 0.17, 7), (0.43, 0.75, 6), (0.63, 0.42, 7), (0.1, 0.48, 5), (0.7, 0.88, 5), (0.33, 0.33, 4.5)) \
        if detail else ((0.2, 0.17, 7), (0.45, 0.78, 6), (0.62, 0.4, 7))
    for fx, fy, sz in sites:
        rubble_block(c, *P(fx, fy), sz * u, rng, n=5 if detail else 4, box=box)
    for fy in ((0.12, 0.35, 0.7) if detail else (0.3, 0.75)):  # direction in which the fire spreads
        (px, py), _ = point_at(now, fy)
        c.arrow([(px - 1.2 * u, py), (px - 5.4 * u, py)], FIRE, 0.75)
    # drones: (fx, fy, battery, role)
    drones = [(0.24, 0.72, 0.8, "relay"), (0.41, 0.45, 0.7, "relay"), (0.6, 0.22, 0.55, "search"),
              (0.58, 0.68, 0.9, "search"), (0.37, 0.12, 0.65, "search"), (0.12, 0.3, 0.12, "return"),
              (0.73, 0.52, 0.45, "search")]
    if not detail:
        drones = [d for k, d in enumerate(drones) if k in (0, 1, 2, 3, 5)]
    base = P(0.07, 0.95)
    mast_top = (base[0], base[1] - 7.5 * u)
    relay = [mast_top] + [P(fx, fy) for fx, fy, b, role in drones if role == "relay"] + [P(drones[2][0], drones[2][1])]
    rr = 0.4 * h
    with c.group("radio ranges"):
        for p in relay[:-1]:
            clipped_circle(c, p[0], p[1], rr, box, fill="8CC7D2", alpha=0.15, name="radio range")
        for p in relay[:-1]:
            clipped_circle(c, p[0], p[1], rr, box, line=tint(RADIO, 0.4), lw=0.35, name="radio range")
    # victims (ring: found by a drone)
    clusters = [((0.3, 0.55), 4, True), ((0.5, 0.6), 3, True), ((0.69, 0.14), 3, False), ((0.16, 0.08), 2, False)]
    if not detail:
        clusters = [((0.27, 0.6), 3, True), ((0.69, 0.13), 3, False)]
    for (fx, fy), n, found in clusters:
        cx, cy = P(fx, fy)
        for k in range(n):
            person(c, cx + (k - (n - 1) / 2) * 1.55 * u, cy + (0.5 if k % 2 else -0.3) * u, 2.2 * u)
        if found and detail:
            c.ellipse(cx, cy, (n * 0.85 + 1.0) * u, 2.3 * u, line="2E7D4F", lw=0.6)
    # relay chain
    for p, q in zip(relay[:-1], relay[1:]):
        c.line(trim_path([p, q], 1.8 * u, 2.0 * u), RADIO, 0.9, dash="sysDot", name="relay link")
    base_station(c, base[0], base[1], 7.5 * u)
    for k, (fx, fy, bat, role) in enumerate(drones):
        p = P(fx, fy)
        clipped_circle(c, p[0], p[1], SENSE_R * u, box, line=DRONE, lw=0.4, dash="sysDash", name="sensing range")
        if role == "return":
            c.arrow(bezier((p[0] - 0.4 * u, p[1] + 2.6 * u), (p[0] - 1.0 * u, p[1] + 14 * u),
                           (base[0] + 0.8 * u, base[1] - 9.6 * u), n=16), DRONE, 0.5, dash="sysDash")
        drone(c, p[0], p[1], 3.3 * u)
        if detail or role == "return":
            battery(c, p[0] + 1.7 * u, p[1] - 3.2 * u, 2.4 * u, bat)
    c.rect(x, y, w, h, fill=None, line=FAINT, lw=0.4, name="map border")
    return dict(P=P, u=u, base=base, drones=drones, relay=relay, now=now,
                victims=[P(fx, fy) for (fx, fy), n, found in clusters])


def text_width(s, size):
    """rough rendered width (mm) of one line of Arial/Liberation Sans at size pt"""
    em = sum(0.28 if ch in "ilrtfj .,:;'" else 0.78 if ch in "mwMW" else 0.56 for ch in s)
    return em * size * PT_MM


def halo(c, x, y, s, size=6.0, ha="l", va="t", pad=0.45, alpha=0.72):
    """a soft white backing (no outline) under a label drawn with c.text(x, y, s, size, ha=ha, va=va), so that a
    label over map lines stays legible; drawn before the label, as a rounded rectangle of partial opacity"""
    tw, th = text_width(s, size), size * PT_MM * 1.18
    hb = th + 0.4                                  # c.text's box height for one line
    cx = x + tw / 2 if ha == "l" else (x if ha == "c" else x - tw / 2)
    cy = y + hb / 2 if va == "t" else (y if va == "m" else y - hb / 2)
    x0, x1, y0, y1 = cx - tw / 2 - pad, cx + tw / 2 + pad, cy - th / 2 - pad * 0.5, cy + th / 2 + pad * 0.5
    r = min(0.8, (y1 - y0) / 2)
    pts = []
    for (ox, oy, a0) in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        pts += [(ox + r * math.cos(math.radians(a0 + 15 * k)), oy + r * math.sin(math.radians(a0 + 15 * k)))
                for k in range(7)]
    c.poly(pts, fill="FFFFFF", line=None, alpha=alpha, name="label halo")


ROAD = True


def setting_sar(c, x, y, w, h, halos=False):
    """halos: soft white backings under the labels that sit on the map's range circles (Fig. 1 of the Nature draft,
    check round 2 of the v30 feedback)"""
    with c.group("c drone search and rescue"):
        c.text(x + 0.5, y, "Drone search and rescue", 7, bold=True)
        my = y + 4.0
        info = sar_map(c, x, my, w, h - 4.0, detail=False, road=ROAD)
        P, u = info["P"], info["u"]
        fx, fy = P(0.86, 0.03)
        c.text(fx + 0.6, fy, "fire\nfront", 6, ha="l", va="t", color="A8521A")
        bx, by = info["base"]
        d = info["drones"][-1]
        dx, dy = P(d[0], d[1])
        vx, vy = info["victims"][0]
        r1 = info["relay"][2]
        labels = [((bx + 3.0, by - 0.6), "base station", dict(va="b")),
                  ((dx + 4.6 * u + 0.6, dy - 0.6), "low battery", dict(va="m")),
                  ((vx + 3.2 * u, vy), "victims", dict(va="m", color=VICTIM)),
                  ((r1[0] + (5.4 if halos else 4.0) * u, r1[1] + 1.0), "relay", dict(va="t", color=RADIO))]
        if halos:                    # v36 (Nature Fig. 1): the map's other marks named where they are drawn
            labels += [(P(0.69, 0.41), "rubble", dict(va="m", color=MUTED)),
                       (P(0.485, 0.84), "sensing range", dict(va="t")),
                       (P(0.30, 0.04), "radio range", dict(va="t", color=RADIO))]
        for (lx, ly), s_, kw in labels:
            if halos:
                halo(c, lx, ly, s_, 6, va=kw["va"])
            c.text(lx, ly, s_, 6, **kw)


LATENT_PANEL = False   # True once the latent-space experiment has results in RESULTS_NC.md


def setting_reasoning(c, x, y, w, h):
    """Agents answer a task and either interact (text messages, or latent vectors when LATENT_PANEL) or vote
    independently with a similar number of calls; the collective gives one answer."""
    with c.group("c collective reasoning"):
        c.text(x + 0.5, y, "Collective reasoning", 7, bold=True)
        tx, ty = x + w / 2, y + 7.0
        c.rect(tx - 6.5, ty - 2.6, 13.0, 5.2, fill="FFFFFF", line=INK, lw=0.5, r=0.8)
        c.text(tx, ty - 0.8, "task", 6, ha="c", va="m", bold=True)
        c.line([(tx - 4.0, ty + 1.3), (tx + 4.0, ty + 1.3)], FAINT, 0.45)
        bw, by0 = (w - 1.6) / 2, y + 12.4
        bh = h - 12.4 - 7.4
        k = min(1.0, bw / 27.0)
        groups = [(x + bw / 2, "text messages"),
                  (x + w - bw / 2, "latent vectors" if LATENT_PANEL else "independent vote")]
        for g, (gxm, lab) in enumerate(groups):
            c.arrow([(tx + (g * 2 - 1) * 3.5, ty + 2.7), (gxm + (1 - g * 2) * 1.5, by0 - 0.3)], MUTED, 0.5)
            c.rect(gxm - bw / 2, by0, bw, bh, fill="FFFFFF", line=RULE, lw=0.4, r=1.0)
            c.text(gxm, by0 + 0.7, lab, 6, ha="c", va="t", color=INK)
            top = (gxm, by0 + 0.38 * bh + 1.0)
            pts = [(gxm - 7.6 * k, by0 + bh - 3.4), (gxm + 7.6 * k, by0 + bh - 3.4), top]
            for i in range(3):
                for j in range(i + 1, 3):
                    if g == 0 or LATENT_PANEL:
                        c.line(trim_path([pts[i], pts[j]], 2.3, 2.3), FAINT, 0.45)
            for p in pts:
                agent(c, p[0], p[1], 3.0)
            if g == 0:
                bwid, bht = 5.0 * k, 2.6
                speech(c, top[0] + 2.3, top[1] - 4.0, bwid, bht, tail="bl")
                speech(c, pts[0][0] - 1.2, pts[0][1] - 6.0, bwid, bht, tail="bl")
                speech(c, pts[1][0] + 1.2 - bwid, pts[1][1] - 6.0, bwid, bht, tail="br")
            elif not LATENT_PANEL:
                c.text(gxm, (top[1] + pts[0][1]) / 2, "similar calls", 5.5, ha="c", va="m", color=MUTED)
            else:
                cell = 0.85 * k
                vector_strip(c, top[0] + 2.4, top[1] - 2.6, 5, cell, seed=2)
                vector_strip(c, pts[0][0] + 2.0, pts[0][1] - 4.6, 5, cell, seed=3)
                vector_strip(c, (pts[0][0] + pts[1][0]) / 2 - 2.5 * cell, pts[0][1] - 0.5 * cell + 0.0, 5, cell,
                             seed=4)
        ay = y + h - 2.6
        c.rect(tx - 6.0, ay - 2.4, 12.0, 4.8, fill=INK, r=0.8)
        c.text(tx, ay, "answer", 6, ha="c", va="m", bold=True, color="FFFFFF")
        for g, (gxm, _) in enumerate(groups):
            c.arrow(bezier((gxm, by0 + bh + 0.3), (gxm, ay), (tx + (6.4 if g else -6.4), ay), n=16), MUTED, 0.5)


C_SETTINGS = [setting_natureenv, setting_sar, setting_reasoning]   # stacked layout (figure1_rows)


def record_card(c, cx, cy, w, h, col, rows=3, evidence=True, name="shared record"):
    """The roost's shared record: a card with a coloured header strip and one row per report, newest at the top and
    fading with age. With evidence, each row names an option (hexagon) and carries its evidence (ticked square)."""
    x0, y0 = cx - w / 2, cy - h / 2
    r = min(w, h) * 0.13
    hh = max(r, h * 0.16)
    with c.group(name):
        c.rect(x0, y0, w, h, fill="FFFFFF", line=col, lw=0.45, r=r)
        c.poly([(x0, y0 + hh)] + arc_pts(x0 + r, y0 + r, r, 180, 270, 8) + arc_pts(x0 + w - r, y0 + r, r, 270, 360, 8)
               + [(x0 + w, y0 + hh)], fill=col, name="header")
        step = (h - hh) / (rows + 0.4)
        for i in range(rows):
            f = (0.0, 0.45, 0.72, 0.85)[i]
            tc = tint(col, f)
            ry = y0 + hh + step * (i + 0.7)
            if evidence:
                c.hexagon(x0 + 1.35, ry, 0.6, fill=tc)
                c.line([(x0 + 2.5, ry), (x0 + w - (3.0 + 0.9 * (i % 2)), ry)], tc, 0.5)
                ex, es = x0 + w - 1.95, 1.15
                c.rect(ex - es / 2, ry - es / 2, es, es, fill="FFFFFF", line=tc, lw=0.3)
                c.line([(ex - 0.32, ry + 0.02), (ex - 0.08, ry + 0.26), (ex + 0.33, ry - 0.26)], tc, 0.35)
            else:
                c.line([(x0 + 0.22 * w, ry), (x0 + (0.78 - 0.18 * (i % 2)) * w, ry)], tc, 0.45)


def mini_star(c, cx, cy, col, dx=3.8, dy=3.9, s=2.0):
    """Small coordinator (as in the Coordinator tile of Fig. 1b): a hub agent linked to four agents."""
    with c.group("coordinator"):
        ring = [(cx + sx * dx, cy + sy * dy) for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1))]
        for p in ring:
            c.arrow(trim_path([(cx, cy), p], 1.75, 1.45), col, 0.4, head=0.62, both=True)
        for p in ring:
            agent(c, *p, s)
        agent(c, cx, cy, s * 1.12, fill=tint(col, 0.75), name="coordinator agent")


def mini_roost(c, cx, cy, col, dx=3.8, dy=3.9, s=2.0):
    """Small roost: four agents linked to a shared record in the middle."""
    with c.group("roost"):
        rw, rh = 3.8, 3.3
        ring = [(cx + sx * dx, cy + sy * dy) for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1))]
        for p in ring:
            q = (cx + math.copysign(rw / 2, p[0] - cx) * 0.75, cy + math.copysign(rh / 2, p[1] - cy) * 0.75)
            c.arrow(trim_path([q, p], 0.35, 1.45), col, 0.4, head=0.62, both=True)
        record_card(c, cx, cy, rw, rh, col, rows=2, evidence=False)
        for p in ring:
            agent(c, *p, s)


def setting_designs(c, x, y, w, h, second=None, title="Designs built from these principles", split=0.555):
    """The two designs built from the animal principles. Roost: an information centre without a commander (after
    colonial-bird roosts); agents read and write a shared record whose reports carry their evidence, decide for
    themselves, recheck an option that newer reports rate lower, and commit at a quorum; the newest report of a site
    or scout replaces older ones (no expiry; reports fade only in evolved genomes).
    Router: runs the coordinator by default and switches to the roost when central pooling falters.
    second(c, x, y, w, h) draws the lower box instead of the router (scripts/nature_fig1_overview.py: the coordinator
    with a planner tool, under the title 'Designs we built', since that coordinator is not built from the animal
    principles). split: the upper (roost) box's share of the height below the title."""
    rc = PAL["roost"]
    with c.group("c designs built from these principles"):
        c.text(x + 0.5, y, title, 7, bold=True)
        top, gap = y + 4.0, 1.4
        rh = (h - 4.0 - gap) * split
        uh = h - 4.0 - gap - rh
        fh = MOSAIC_FOOTER_LINE * len(MOSAIC_FOOTER) + (0.9 if MOSAIC_FOOTER else 0.0)
        sx, sy = _frame(x, top, w, rh - fh, 48.0, 23.0)  # roost drawn for a 48 x 23 mm box

        with c.group("roost"):
            c.rect(x, top, w, rh, fill="FFFFFF", line=RULE, lw=0.4, r=1.0)
            c.text(x + 1.3, top + 0.9, "", 6, runs=[[("Mosaic", dict(bold=True, size=7, color=TXT["roost"])),
                                                    (MOSAIC_SUB, dict(color=MUTED))]])
            for k, ln in enumerate(MOSAIC_FOOTER):   # v41: the evolved modules and how modules are chosen
                c.text(x + 1.3, top + rh - fh + 0.2 + k * MOSAIC_FOOTER_LINE, ln, 6, color=MUTED)
            rec = (sx(16.5), sy(14.0))
            if "\n" in RECORD_LABEL:   # two lines, bottom-aligned just above the record card
                c.text(rec[0], rec[1] - RECORD_LABEL_GAP, RECORD_LABEL, 6, ha="c", va="b", lsp=0.95, color=TXT["roost"])
            else:
                c.text(rec[0], sy(4.9), RECORD_LABEL, 6, ha="c", color=TXT["roost"])
            ags = [(sx(4.4), sy(11.1)), (sx(4.4), sy(16.9)), (sx(28.6), sy(11.1)), (sx(28.6), sy(16.9))]
            rw = sx(11.6) - sx(0)
            for p in ags:  # every agent reads and writes the record
                ex = rec[0] + math.copysign(rw / 2, p[0] - rec[0])
                if p[0] > rec[0]:   # v41 audit: start right of the copies drawn behind the card
                    ex += 0.55 * RECORD_STACK
                c.arrow(trim_path([(ex, p[1]), p], 0.25, AG * 0.72), rc, 0.5, both=True)
            for k in range(RECORD_STACK, 0, -1):   # v41 audit: the other agents' copies, offset up and right
                d = 0.55 * k
                c.rect(rec[0] - rw / 2 + d, rec[1] - RECORD_H / 2 - d, rw, RECORD_H, fill="FFFFFF",
                       line=tint(rc, 0.35 + 0.2 * k), lw=0.4, r=min(rw, RECORD_H) * 0.13)
            record_card(c, rec[0], rec[1], rw, RECORD_H, rc)
            c.text(rec[0], rec[1] + 4.6, "newest report counts", 6, ha="c", color=TXT["roost"])
            site = (sx(42.0), sy(14.0))  # agents decide for themselves; a quorum commits the group
            for p in ags[2:]:
                c.arrow(trim_path([p, site], AG * 0.72, 3.3), rc, 0.6)
            c.circle(site[0], site[1], 3.0, line=rc, lw=0.5, dash="sysDash")
            c.hexagon(site[0], site[1], 1.25, fill=tint(rc, 0.2))
            c.text(site[0], site[1] + 3.3, "quorum", 6, ha="c", color=TXT["roost"])
            opt = (sx(36.2), sy(6.3))  # recheck an option that newer reports rate lower
            c.arrow(trim_path([ags[2], opt], AG * 0.72, 1.3), rc, 0.45, both=True, dash="sysDash")
            c.hexagon(opt[0], opt[1], 0.95, fill="FFFFFF", line=rc, lw=0.45)
            c.text(opt[0] + 1.6, opt[1], "recheck", 6, va="m", color=TXT["roost"])
            for p in ags:
                agent(c, *p, AG)

        uy = top + rh + gap
        (second or router_box)(c, x, uy, w, uh)


def router_box(c, x, uy, w, uh):
    """The router (lower box of setting_designs): the coordinator by default, Mosaic when central pooling falters."""
    rc, hc = PAL["roost"], PAL["hierarchy"]
    ux, uy_ = _frame(x, uy, w, uh, 48.0, 18.6)  # router drawn for a 48 x 18.6 mm box
    with c.group("router"):
        c.rect(x, uy, w, uh, fill="FFFFFF", line=RULE, lw=0.4, r=1.0)
        c.text(x + 1.3, uy + 0.9, "", 6, runs=[[("Router", dict(bold=True, size=7)),
                                               ("  switch when central pooling falters", dict(color=MUTED))]])
        cy = uy_(11.7)
        star, roost = (ux(7.4), cy), (ux(40.6), cy)
        mini_star(c, *star, hc)
        mini_roost(c, *roost, rc)
        c.arrow([(ux(13.6), cy), (ux(34.4), cy)], INK, 0.6)
        mx = (ux(13.6) + ux(34.4)) / 2
        for lab, dv in (("centre fails or cut off", -5.85), ("reports contradict it", -3.4),
                        ("route slows", 0.45), ("too many agents", 2.9)):
            c.text(mx, cy + dv, lab, 6, ha="c")


C_COLUMN = [setting_natureenv, setting_sar, setting_designs]   # Fig. 1c in the three-column layout


def panel_c(c, y0, h=56.0):
    panel_letter(c, 2, y0, "c", "Three test settings")
    n = len(C_SETTINGS)
    gap = 2.4
    sw = (FIG1_W - 4.0 - gap * (n - 1)) / n
    for k, fn in enumerate(C_SETTINGS):
        fn(c, 2.0 + k * (sw + gap), y0 + 5.0, sw, h)
    return y0 + 5.0 + h


def figure1():
    """Fig. 1 in three columns: animal collectives -> designs for LLM agents -> test settings."""
    H = 206.0
    c = Canvas(FIG1_W, H)
    xa, wa = 1.0, 49.0
    xb, wb = 54.5, 70.0
    xc, wc = 129.0, 50.0
    column_a(c, xa, 1.0, wa, H - 2.0)
    column_b(c, xb, 1.0, wb, H - 2.0)
    column_c(c, xc, 1.0, wc, H - 2.0)
    for x0, col, txt, lab in ((xa + wa, "6F90AB", "56738C", "inspire"), (xb + wb, BADGE, "B8503F", "tested in")):
        c.shape(MSO_SHAPE.RIGHT_ARROW, x0 + 0.4, H / 2 - 4.0, 3.9, 8.0, fill=col, adj=[0.5, 0.6])
        c.text(x0 + 2.35, H / 2 - 11.5, lab, 6, ha="c", va="m", rot=270, bold=True, color=txt, w=12.0)
    export(c, "fig1_designs")


# =============================================================================================== Figure 2
def sar_legend(c, x, y, w):
    with c.group("legend"):
        rows = [("victim", "victim (ring: found)"), ("drone", "drone, sensing range\nand battery"),
                ("radio", "radio range"), ("relay", "relay link to base"), ("return", "return to recharge"),
                ("fire", "fire front, spreading"), ("before", "earlier fire front"), ("searched", "searched cell"),
                ("rubble", "collapsed building"), ("base", "base station")]
        yy = y
        for kind, lab in rows:
            ix = x + 3.0
            step = 6.0
            if kind == "victim":
                person(c, ix - 1.0, yy, 2.4)
                person(c, ix + 0.8, yy, 2.4)
                c.ellipse(ix, yy, 2.6, 2.0, line="2E7D4F", lw=0.6)
            elif kind == "drone":
                c.circle(ix, yy + 0.8, 4.0, line=DRONE, lw=0.4, dash="sysDash")
                drone(c, ix, yy + 0.8, 3.3)
                battery(c, ix + 1.6, yy - 2.3, 2.4, 0.7)
                step = 9.0
            elif kind == "radio":
                c.poly(ellipse_pts(ix, yy, 2.4, 2.4, n=60), fill="8CC7D2", alpha=0.15, line=tint(RADIO, 0.4), lw=0.35)
            elif kind == "relay":
                c.line([(ix - 2.6, yy), (ix + 2.6, yy)], RADIO, 0.9, dash="sysDot")
            elif kind == "return":
                c.arrow([(ix - 2.6, yy), (ix + 2.6, yy)], DRONE, 0.5, dash="sysDash")
            elif kind == "fire":
                c.rect(ix - 0.2, yy - 1.6, 2.8, 3.2, fill=FIRE_LIGHT)
                c.line([(ix - 0.2, yy - 1.6), (ix - 0.2, yy + 1.6)], FIRE, 1.0)
                c.arrow([(ix - 0.8, yy), (ix - 3.2, yy)], FIRE, 0.7)
            elif kind == "before":
                c.line([(ix, yy - 1.6), (ix, yy + 1.6)], FIRE_OLD, 0.6, dash="sysDash")
            elif kind == "searched":
                c.rect(ix - 1.6, yy - 1.6, 3.2, 3.2, fill="E5EEF6", line="E4E4E0", lw=0.25)
            elif kind == "rubble":
                rubble_block(c, ix, yy, 4.0, random.Random(2), n=3)
            elif kind == "base":
                base_station(c, ix, yy + 2.2, 5.0)
                step = 7.0
            c.text(x + 7.5, yy + (0.8 if kind == "drone" else 0), lab, 6, va="m")
            yy += step


def figure2():
    W, H = 180.0, 82.0
    c = Canvas(W, H)
    c.text(2.0, 1.5, "a", 8, bold=True)
    with c.group("a drone search and rescue map"):
        sar_map(c, 6.0, 4.0, 128.0, 76.0, detail=True)
    sar_legend(c, 138.0, 9.0, 40.0)
    export(c, "fig2_sar_scene")


# =============================================================================================== main
def _frame(x, y, w, h, w0, h0):
    """Map design coordinates (drawn for a w0 x h0 mm box) to the actual box; icon sizes stay in mm."""
    return (lambda u: x + u * w / w0), (lambda v: y + v * h / h0)


C_MEASURES = [
    "score against solitary agents\nin the same habitat",
    "calls to language models and cost",
    "speed and accuracy of\ncollective choices",
    "switching after the habitat changes",
    "use of social against own information",
    "fate of sharing under selection on\nindividuals or on groups",
    "designs found by evolutionary search",
    "cost and score of a router that\nswitches designs",
]


BADGE = "E16955"


def measures_box(c, x, y, w, h):
    with c.group("c measures"):
        c.rect(x, y, w, h, fill="FFFFFF", line=tint(BADGE, 0.6), lw=0.4, r=1.2)
        c.text(x + 1.5, y + 1.0, "What we measure", 7, bold=True)
        yy = y + 5.4
        lines = sum(item.count("\n") + 1 for item in C_MEASURES)
        # gap between items: 1.3 mm, less if the items would otherwise run past the bottom of the box (1.8 mm margin)
        gap = min(1.3, (h - 5.4 - 1.8 - lines * 2.4) / max(1, len(C_MEASURES) - 1))
        for k, item in enumerate(C_MEASURES):
            nl = item.count("\n") + 1
            c.circle(x + 3.0, yy + 1.15, 1.45, fill=BADGE)
            c.text(x + 3.0, yy + 1.15, str(k + 1), 6, bold=True, color="FFFFFF", ha="c", va="m", w=3.0)
            c.text(x + 5.4, yy, item, 6, lsp=0.95)
            yy += nl * 2.4 + gap


COL_HEAD = {"a": tint("6F90AB", 0.72), "b": tint("4FA58A", 0.72), "c": tint(BADGE, 0.72)}


COL_BG = {"a": "F3F6F8", "b": "F2F7F5", "c": "FBF4F2"}


def column_header(c, x, y, w, letter, title):
    c.rect(x, y, w, 5.6, fill=COL_HEAD[letter], r=1.0)
    c.text(x + 1.5, y + 2.8, letter, 8, bold=True, va="m", name=f"panel {letter}")
    c.text(x + 5.0, y + 2.9, title, 7, bold=True, va="m", name=f"panel {letter} title")


def column_a(c, x, y, w, h):
    with c.group("a column"):
        c.rect(x, y, w, h, fill=COL_BG["a"], r=1.5)
        column_header(c, x, y, w, "a", "Natural collectives")
        yy = y + 7.0
        vignette_bee(c, x + 0.8, yy, w - 1.6, 42.0)
        yy += 44.5
        vignette_ant(c, x + 0.8, yy, w - 1.6, 34.5)
        yy += 37.5
        vignette_flock(c, x + 0.8, yy, w - 1.6, 34.0)
        yy += 35.5
        n = len(A_INSETS)
        per_row = 3
        cw = (w - 1.0) / per_row
        r = 5.0
        for k, fn in enumerate(A_INSETS):
            row, col = divmod(k, per_row)
            in_row = min(per_row, n - row * per_row)
            cx = x + 0.5 + cw * (col + 0.5) + (per_row - in_row) * cw / 2
            cy = yy + row * 19.0 + r
            with c.group(f"a inset {fn.__name__[6:]}"):
                c.circle(cx, cy, r, fill="FFFFFF")
                title, sub = fn(c, cx, cy, r)
                c.text(cx, cy + r + 0.6, title, 6, bold=True, ha="c")
                c.text(cx, cy + r + 2.9, sub, 6, color=MUTED, ha="c", lsp=0.95)
        yy += math.ceil(n / per_row) * 19.0 + 0.5
        evolution_box(c, x + 0.8, yy, w - 1.6, y + h - 0.8 - yy, fill="FFFFFF", wide=True)


def column_b(c, x, y, w, h):
    with c.group("b column"):
        c.rect(x, y, w, h, fill=COL_BG["b"], r=1.5)
        column_header(c, x, y, w, "b", "Designs for collectives of LLM agents")
        c.text(x + 1.5, y + 6.6, "Same agents; designs set what each agent sees and who decides", 6, italic=True,
               color=MUTED)
        ncol, gap = 2, 1.5
        tw = (w - 2.0 - gap * (ncol - 1)) / ncol
        rows_main = math.ceil(len(DESIGNS_MAIN) / ncol)
        rows_more = math.ceil((len(DESIGNS_FURTHER) + 1) / ncol)
        top = y + 10.0
        avail = y + h - 1.2 - top - 2 * 3.4
        th = (avail - gap * (rows_main + rows_more - 2)) / (rows_main + rows_more)
        yy = top
        for label, specs, with_key in ((ROW_LABELS[0], DESIGNS_MAIN, False), (ROW_LABELS[1], DESIGNS_FURTHER, True)):
            c.text(x + 1.5, yy, label, 6, bold=True, color=INK)
            yy += 3.4
            items = list(specs) + (["key"] if with_key else [])
            for k, spec in enumerate(items):
                r_, c_ = divmod(k, ncol)
                tx, ty = x + 1.0 + c_ * (tw + gap), yy + r_ * (th + gap)
                if spec == "key":
                    design_legend(c, tx, ty, tw, th)
                else:
                    design_tile(c, tx, ty, tw, th, spec, fill="FFFFFF")
            yy += math.ceil(len(items) / ncol) * (th + gap)


def column_c(c, x, y, w, h):
    with c.group("c column"):
        c.rect(x, y, w, h, fill=COL_BG["c"], r=1.5)
        column_header(c, x, y, w, "c", "Test settings")
        yy = y + 7.0
        heights = {setting_natureenv: 50.0, setting_sar: 49.0, setting_designs: 47.0}
        for fn in C_COLUMN:
            hh = heights.get(fn, 42.0)
            fn(c, x + 1.0, yy, w - 2.0, hh)
            yy += hh + 2.2
        measures_box(c, x + 1.0, yy, w - 2.0, y + h - 1.0 - yy)


def block_arrow(c, x, y, w, h, color, label):
    """Block arrow pointing right with a short label written upwards beside it."""
    c.shape(MSO_SHAPE.RIGHT_ARROW, x, y, w, h, fill=color, adj=[0.5, 0.6])
    c.text(x + w / 2, y - 1.0, label, 6, ha="c", va="b", color=color, bold=True)


def figure1_rows():
    """Alternative Fig. 1 with panels stacked top to bottom (a animals, b designs, c settings)."""
    c = Canvas(FIG1_W, 220.0)
    y = panel_a(c, 1.5)
    y = panel_b(c, y + 1.5)
    y = panel_c(c, y + 0.5)
    H = math.ceil(y + 2.0)
    c.prs.slide_height = Emu(E(H))
    c.h = H
    export(c, "fig1_designs_rows")


def icon_sheet():
    c = Canvas(180, 60)
    x = 8
    for L in (2.5, 4, 8):
        bee(c, x, 10, L, deg=-30); x += L + 4
    for L in (2.5, 4, 8):
        ant(c, x, 10, L, deg=20); x += L + 4
    for L in (3, 5, 9):
        bird(c, x, 10, L, deg=-40); x += L + 3
    for L in (3, 5, 9):
        fish(c, x, 10, L, deg=0); x += L + 3
    wolf(c, 120, 12, 8); wolf(c, 135, 12, 14, facing=-1)
    firefly(c, 150, 10, 4); firefly(c, 160, 10, 8, deg=-60)
    slime_network(c, 15, 35, 9)
    drone(c, 35, 32, 3); drone(c, 45, 32, 6)
    base_station(c, 60, 40, 8)
    agent(c, 75, 32, 3); agent(c, 85, 32, 5)
    person(c, 95, 32, 2.4); person(c, 100, 32, 4)
    speech(c, 105, 28, 8, 4); vector_strip(c, 116, 30, 5, 1.0)
    waggle(c, 135, 35, 7, 4); waggle(c, 150, 35, 4, 2.4, lw=0.5)
    flower_patch(c, 165, 35, 3)
    tree_trunk(c, 10, 46, 6, 12); battery(c, 25, 50, 3, 0.8); battery(c, 30, 50, 3, 0.2)
    c.arrow([(40, 50), (55, 55)], INK, 0.6); c.arrow(bezier((60, 55), (70, 45), (80, 55)), PAL["ant"], 1.2)
    c.text(90, 48, "Text 6 pt Arial / Liberation Sans", 6); c.text(90, 52, "Bold 7 pt", 7, bold=True)
    c.text(140, 52, "centre", 6, ha="c", va="m"); c.hexagon(160, 52, 2.5)
    export(c, "icon_sheet")


def main():
    global SRC_DIR, FIG_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", default="all", choices=["1", "1rows", "2", "all"],
                    help="1: Fig. 1 in columns; 1rows: the alternative stacked layout; all: 1, 1rows and 2")
    ap.add_argument("--icons", action="store_true", help="render an icon test sheet to a temporary folder")
    a = ap.parse_args()
    if a.icons:
        SRC_DIR = FIG_DIR = pathlib.Path(tempfile.gettempdir()) / "make_fig_pptx_icons"
        icon_sheet()
        return
    if a.fig in ("1", "all"):
        figure1()
    if a.fig in ("1rows", "all"):
        figure1_rows()
    if a.fig in ("2", "all"):
        figure2()


if __name__ == "__main__":
    main()
