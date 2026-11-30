"""Fig. 1 of the Nature draft: the illustrated overview (natural collectives, designs for LLM agents, test settings),
laid out for a full-width Nature figure of 183 x 170 mm.

The drawing is the overview of scripts/make_fig_pptx.py (every animal, agent, design tile and setting is drawn there
shape by shape with python-pptx; no raster images), re-laid out in three wider and shorter columns so that the figure
keeps Nature's maximum height of 170 mm at full width. Four boxes are new:
  - 'Selection on groups and individuals' (column a): three tiny schematics, whole teams copied by team score (the
    design genome), mixed teams copied by team score (group selection) and drones copied by their own rescues
    (individual selection), with the note that clonal teams copied by team score are kin selection;
  - 'Text task' (column c, after drone search and rescue): agents on a ring answer cases (the text task of Fig. 4);
    v42 K: one highlighted agent with its case (folder) and the case's documents (pages) in pairs with it and its two
    ring neighbours, and a three-line description that fits inside the box;
  - 'Mosaic' (column c, after the text task; v42, in place of the overview's Mosaic drawing and of the coordinator
    with a planner tool, which Fig. 4 keeps): Mosaic as a modular design, six modules each drawn as a small icon with
    the collective it comes from; v44 (author item 7): Mosaic is an adaptive compositional design, so the box no
    longer says that evolution picks modules. Below the modules, 'Adapts: switches on what the team observes' and the
    adaptive Mosaic (rescueenv/mosaic_adapt.py) as coordinator -> Mosaic, with the three signals drawn over the arrow
    (drones waiting for orders, an order that cannot be read, a silent base) and named under it;
  - 'Conditions we vary' (column c): the conditions of the studies, the last one the level of selection.
No result is plotted, so nothing is parsed from experiments/RESULTS_NC.md.

The slide is drawn at 208 x 193.2 mm and placed at scale 0.88, so the 6-pt text of the drawing prints at 5.3 pt, the
7-pt titles at 6.2 pt and the panel letters (drawn at 9.1 pt) at 8 pt; one typeface (Arial in the source, rendered by
LibreOffice with the metric-compatible Liberation Sans).

  python3 scripts/nature_fig1_overview.py      # paper_nc/figures/nat_fig1_overview_main.pdf/.png (300 dpi) and the
                                               # editable source paper_nc/figure_sources/fig1_overview_main.pptx
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import math
import os
import pathlib
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_fig_pptx as M  # noqa: E402
from make_fig_pptx import INK, MUTED, FAINT, RULE, PAL, TXT, tint, bezier, cross  # noqa: E402

ROOT = paper_root()
NMI = os.environ.get("NATURE_FIG_STYLE", "") == "nmi"     # the Nature Machine Intelligence variant
ONEWAY = os.environ.get("NSW_SWITCH", "oneway") == "oneway"   # v40 (round 7, option A, accepted): no readmission arrow

OUT = "nat_fig1_overview_main" + ("_nmi" if NMI else "")
SCALE = 0.88
W_OUT, H_OUT = 183.0, 170.0                       # mm, the printed figure
W, H = W_OUT / SCALE, H_OUT / SCALE               # mm, the slide (208.0 x 193.2)
if NMI:        # v51 (round 12): the NMI figures print 180 mm wide; the same slide at scale 180/208 (180.0 x 167.2 mm),
    SCALE = 180.0 / W                             # so body text prints at 5.6 pt and titles at 6.5 pt
    W_OUT, H_OUT = W * SCALE, H * SCALE
LETTER_PT, HEAD_PT = 8.0 / SCALE, 7.5             # panel letters print at 8 pt, column titles at 6.6 pt
# columns: x, width
XA, WA = 1.0, 60.0
XB, WB = XA + WA + 5.5, 77.0
XC, WC = XB + WB + 5.5, W - 1.0 - (XB + WB + 5.5)
TOP, BOT = 1.0, H - 1.0

ROTATED = {"inspire", "tested", "in", "combined"}
# v20 factual fixes, drawn with the v16 layout (paper_nature/notes/figure_review_v20/restore.md): the key no longer says
# that every design uses the same prompt rules (the menus differ by role; Methods), and Mosaic's record is each agent's
# own copy, passed on by radio (no central store; Table 1), not one shared record.
M.KEY_AGENT = "LLM agent: one model\nwithin each episode"
# v56 fact check: the drone map keeps the code's ratio of radio range (12 cells) to sensing range (2 cells), 6 : 1, and
# no longer draws a road (the simulator has none)
M.SENSE_R, M.ROAD = 3.0, False   # v30: two lines, clear of the larger key title
# v28: response-threshold drones take the threshold hue of the result figures (scripts/nature_style.py, #1F8FBF)
# instead of the overview's orange; the fish school moves to a darker teal so that the two tiles stay distinct.
# v42 (author clarification): the figures keep Mosaic's magenta (the overview's roost hue, as ns.COL["Mosaic"]); only
# the name Mosaic in the running text is set in blue. The blue Mosaic, teal-green threshold, brown flock and orange
# fish school of commit 73cacd437 are undone here, and the v28 colours restored.
PAL["threshold"], TXT["threshold"] = "1F8FBF", "176F96"
PAL["fish"], TXT["fish"] = "16808A", "0F5F66"
# v30 (co-author item 1): larger type. Body text is drawn at 6.5 pt instead of 6 and titles at 7.5 pt instead of 7, so
# that in print (scale 0.88) the figure uses three sizes: panel letters 8 pt, titles 6.6 pt and body text 5.7 pt.
SIZE_UP = {6.0: 6.5, 7.0: 7.5}
_canvas_text = M.Canvas.text


_BLANK_SAR_TITLE = [False]


def _text_up(self, x, y, s, size=6.0, *args, runs=None, **kw):
    if NMI and s == "Drone search and rescue":      # v51 (round 12): the test bed's name in the text (M.setting_sar)
        s = "" if _BLANK_SAR_TITLE[0] else "RescueEnv: drone search and rescue"
    if runs is not None:
        runs = [[(t, {**f, "size": SIZE_UP.get(float(f["size"]), f["size"])} if "size" in f else f) for t, f in ln]
                for ln in runs]
    return _canvas_text(self, x, y, s, SIZE_UP.get(float(size), size), *args, runs=runs, **kw)


M.Canvas.text = _text_up


def design_tile(c, x, y, w, h, spec, fill=M.TILE):
    """the overview's design tile (make_fig_pptx.design_tile) with room for the larger subtitles: the drawing starts
    0.6 mm lower (the fireflies' flashes 1.6 mm lower) and the threshold drawing is 1.4 mm narrower, so that its
    'demand' label stays inside the tile"""
    name, sub, key, fn, icon = spec
    with c.group(f"b design {name}"):
        c.rect(x, y, w, h, fill=fill, line=None if fill == M.TILE else "DCE3E2", lw=0.35, r=1.2)
        c.text(x + 1.3, y + 0.8, name, 7, bold=True, color=TXT[key])
        c.text(x + 1.3, y + 3.95, sub, 6, color=MUTED, lsp=0.93)
        if icon:
            M.tile_icon(c, icon, x + w - 3.3, y + 3.0)
        elif NMI and name in NOT_NATURE and not NOT_NATURE_TINT:   # v36: designs not taken from nature, grey tag
            c.rect(x + w - 17.0, y + 0.8, 16.0, 3.0, fill="ECEEF2", r=0.9)
            c.text(x + w - 9.0, y + 2.3, "not from nature", 6, color=MUTED, ha="c", va="m", w=16.0)
        top = 12.6 if fn is M.design_firefly else 11.6
        fn(c, x + 2.6, y + top, w - (6.6 if fn is M.design_threshold else 5.2), h - top - 2.6, PAL[key])


M.design_tile = design_tile
# v36 (author, 19 November 2026): broadcast, solitary agents and the coordinator come from LLM multi-agent systems, not
# from natural collectives; in the NMI variant each carries a grey tag and the row label says what the tag means
NOT_NATURE = ("Solitary", "Coordinator", "Broadcast")
NOT_NATURE_TINT = False
if NMI:
    M.ROW_LABELS = ("Designs from nature and from LLM multi-agent systems",
                    M.ROW_LABELS[1])
CONDITIONS = ["small teams, reliable links (reference)", "team size, from 8 to 1,024 drones",
              "false reports from scouts or drones", "a silent base or radio loss",
              "message delays, bandwidth and loss",
              "the level of selection: whole teams,\nmixed teams, individual agents"]
if NMI:
    # v51 (round 12): the NMI main text has no mixed teams or individual agents, so its last condition is selection on
    # rescues (organizations evolve), and the condition behind its strongest result, model calls that take time, is
    # listed after the message delays. The Flock tile says that three neighbours is a setting of the design (the
    # mechanism figure cites starlings that track six or seven).
    CONDITIONS = CONDITIONS[:5] + ["model calls that take time while\nthe world keeps moving",
                                   "selection on rescues: organizations evolve"]
    # v81 (round 37): the tiles say what each agent does in plain words; how many neighbours a flock agent follows is a
    # setting the Methods give, the leader and flanker roles come from the prompt (Methods), and the response-threshold
    # tile states the rule its icon draws instead of naming the icon's marks
    PLAIN = {"Flock": "follow the three nearest\nneighbours",
             "Wolf pack": "fixed pairs share finds;\none leads, one flanks",
             "Response threshold": "act once the shared need\npasses your own threshold"}
    M.DESIGNS_MAIN = [(n, PLAIN.get(n, s), k, f, i) for n, s, k, f, i in M.DESIGNS_MAIN]
    M.DESIGNS_FURTHER = [(n, PLAIN.get(n, s), k, f, i) for n, s, k, f, i in M.DESIGNS_FURTHER]


def header(c, x, y, w, letter, title):
    c.rect(x, y, w, 5.8, fill=M.COL_HEAD[letter], r=1.0)
    c.text(x + 1.4, y + 2.9, letter, LETTER_PT, bold=True, va="m", name=f"panel {letter}")
    c.text(x + 5.4, y + 3.0, title, HEAD_PT, bold=True, va="m", name=f"panel {letter} title")


# ----------------------------------------------------------------------------- selection on groups and individuals
SHARE, KEEP = PAL["bee"], tint(PAL["solitary"], 0.25)      # as the overview's evolution box: shares finds, does not


def team(c, cx, cy, r, cols, ring=None):
    """a team of four drones (dots) in a circle; ring: 'win' (circled) or 'lose' (crossed)"""
    c.circle(cx, cy, r, fill="FFFFFF", line=FAINT, lw=0.4)
    for (dx, dy), col in zip(((-1, -1), (1, -1), (-1, 1), (1, 1)), cols):
        c.circle(cx + dx * r * 0.4, cy + dy * r * 0.4, r * 0.25, fill=col)
    if ring == "win":
        c.circle(cx, cy, r + 0.6, line=INK, lw=0.5)
    elif ring == "lose":
        cross(c, cx, cy, r * 0.8, INK, 0.6)


def teams_copied(c, cx, cy, teams):
    """three teams; the best one (left) is copied over the worst one (right), arc below"""
    sp, r = 5.5, 2.3
    xs = [cx - sp, cx, cx + sp]
    for k, (x, cols) in enumerate(zip(xs, teams)):
        team(c, x, cy, r, cols, "win" if k == 0 else ("lose" if k == 2 else None))
    arc = bezier((xs[0] + 0.8, cy + r + 1.0), (cx, cy + r + 6.2), (xs[2] - 0.8, cy + r + 1.0), n=24)
    c.arrow(arc, INK, 0.45)


def drones_copied(c, cx, cy):
    """one team; a copy of one drone replaces another (as the overview's 'on individuals')"""
    r = 6.2
    c.circle(cx, cy, r, fill="FFFFFF", line=FAINT, lw=0.4)
    dots = [(-3.6, -0.6, SHARE), (-1.3, -3.6, KEEP), (1.7, -3.4, SHARE), (3.8, -0.3, KEEP),
            (-1.9, 2.0, KEEP), (1.2, 1.2, SHARE), (-0.4, 4.2, SHARE), (2.7, 3.5, KEEP)]
    for dx, dy, col in dots:
        c.circle(cx + dx, cy + dy, 0.8, fill=col)
    s, d = dots[0], dots[3]
    c.circle(cx + s[0], cy + s[1], 1.35, line=INK, lw=0.5)
    cross(c, cx + d[0], cy + d[1], 1.0, INK, 0.55)
    c.arrow(bezier((cx + s[0] + 0.9, cy + s[1] - 1.3), (cx, cy - 2.2), (cx + d[0] - 1.3, cy + d[1] - 1.0), n=20),
            INK, 0.45)


def selection_box(c, x, y, w, h):
    with c.group("a selection on groups and individuals"):
        c.rect(x, y, w, h, fill="FFFFFF", r=1.5)
        c.text(x + 1.5, y + 1.0, "Selection on groups and individuals", 7, bold=True)
        sw = (w - 2.0) / 3
        cxs = [x + 1.0 + sw * (k + 0.5) for k in range(3)]
        heads = ["Whole\nteams", "Group\nselection", "Individual\nselection"]
        caps = ["teams (colour,\ndesign) copied\nby team score", "mixed teams\ncopied by\nteam score",
                "drones copied\nby their own\nrescues"]
        hy = y + 5.6
        for k in range(1, 3):
            xd = x + 1.0 + sw * k
            c.line([(xd, hy), (xd, y + h - 8.4)], RULE, 0.4)
        for cx, hd, cp in zip(cxs, heads, caps):
            c.text(cx, hy, hd, 6, bold=True, ha="c", lsp=0.95)
        dy = hy + 10.6
        design = [[tint(PAL["hierarchy"], 0.1)] * 4, [PAL["roost"]] * 4, [PAL["threshold"]] * 4]
        teams_copied(c, cxs[0], dy, design)
        mixed = [[SHARE, SHARE, SHARE, KEEP], [SHARE, KEEP, SHARE, KEEP], [KEEP, KEEP, SHARE, KEEP]]
        teams_copied(c, cxs[1], dy, mixed)
        drones_copied(c, cxs[2], dy + 0.6)
        cy = dy + 8.2
        for cx, cp in zip(cxs, caps):
            c.text(cx, cy, cp, 6, color=MUTED, ha="c", lsp=0.95)
        ly = y + h - 6.0
        c.text(x + 1.5, ly, "Clonal teams copied by team score: kin selection", 6, va="m")
        ly2 = y + h - 2.6
        # v36: one key row for every mark of the box (dot colours, the ring and the cross)
        c.circle(x + 2.6, ly2, 0.85, fill=SHARE)
        c.text(x + 4.0, ly2, "shares its finds", 6, va="m")
        c.circle(x + 22.0, ly2, 0.85, fill=KEEP)
        c.text(x + 23.4, ly2, "does not", 6, va="m")
        c.circle(x + 35.6, ly2, 1.1, line=INK, lw=0.5)       # v42 (art review): more room after 'does not'
        c.text(x + 37.6, ly2, "copied", 6, va="m")
        cross(c, x + 46.8, ly2, 0.9, INK, 0.55)
        c.text(x + 48.4, ly2, "removed", 6, va="m")


SPAN_BG, SPAN_HEAD = "F4F4F2", "E1E1DE"      # neutral greys of the coordinator box (no hue of column a, b or c)


def span_box(c, x, y, w, h):
    """v34 (co-author CM02, author review of 18 November 2026): in the NMI figure the lower part of column a shows why a
    coordinator meets a limit, in place of the round insets (the same collectives head the further-design tiles of b)
    and of the selection box (that result is in the Supplementary Information). Top, a coordinator with 8 and with 128
    drones; middle, its three limits against the three advantages of local mechanisms; bottom, the span-of-control law
    as a schematic (no data)."""
    VI, MG = PAL["hierarchy"], MC
    with c.group("a why a coordinator meets a limit"):
        # v51 (round 12): the box is about coordinators, not animals, so it stands on its own under the tinted column
        # (column_a ends the tint above it): a neutral grey ground as wide as the column and its own title strip
        c.rect(x - 0.8, y, w + 1.6, h, fill=SPAN_BG, r=1.5)
        c.rect(x - 0.8, y, w + 1.6, 4.8, fill=SPAN_HEAD, r=1.0)
        c.text(x + 1.5, y + 2.5, "Why a central coordinator meets a limit" if NMI else "Why a coordinator meets a limit",
               7, bold=True, va="m")      # v82 (round 39, a colleague): the design is the central coordinator
        # --- two teams
        ty = y + 14.6
        for k, (cx, n, cap) in enumerate(((x + w * 0.27, 8, "8 drones: 8 reports in,\n8 orders out"),
                                          (x + w * 0.73, 40, "128 drones: one reply must\norder every idle drone"))):
            with c.group(f"a team {n}"):
                for j in range(n):
                    a = 2 * math.pi * (j + 0.5) / n
                    rr = 7.2 if n == 8 else 5.6 + 2.2 * (j % 3)
                    px, py = cx + rr * math.cos(a), ty + 0.82 * rr * math.sin(a)
                    c.line([(cx, ty), (px, py)], tint(VI, 0.55), 0.3 if n == 8 else 0.22)
                    if n == 8:
                        M.drone(c, px, py, 2.4, color=M.DRONE)
                    else:
                        c.circle(px, py, 0.42, fill=M.DRONE)
                M.agent(c, cx, ty, 3.4, edge=VI, fill="FFFFFF")
                c.text(cx, ty + 8.8, cap, 6, color=MUTED, ha="c", lsp=0.95)
        # --- three limits, three advantages
        ry = y + 29.6
        PW = 25.5                                  # width of a limit's pill
        c.text(x + 1.5, ry, "Coordinator's limit", 6, bold=True, color=VI)
        c.text(x + 1.3 + PW + 4.6, ry, "Local mechanisms", 6, bold=True, color=MG)
        rows = [("load", "it decides for all", "each reads only nearby"),
                ("delay", "all wait for its reply", "no one waits for orders"),
                ("failure", "if it stops, all stop", "no single point to fail")]
        for i, (k, a, b) in enumerate(rows):
            yy = ry + 3.4 + i * 6.8
            c.rect(x + 1.3, yy, PW, 6.1, fill=tint(VI, 0.88), r=0.9)
            c.text(x + 2.2, yy + 0.35, k, 6, bold=True, color=VI)
            c.text(x + 2.2, yy + 2.95, a, 6, color=INK)
            c.arrow([(x + 1.3 + PW + 0.6, yy + 3.05), (x + 1.3 + PW + 3.6, yy + 3.05)], MUTED, 0.45, head=1.2)
            c.rect(x + 1.3 + PW + 4.2, yy, w - (2.6 + PW + 4.2), 6.1, fill=tint(MG, 0.9), r=0.9)
            c.text(x + 1.3 + PW + 5.0, yy + 3.05, b, 6, color=INK, va="m")
        # --- the law, schematic
        gx0, gx1 = x + 3.8, x + w - 3.0
        gy0, gy1 = y + 60.5, y + h - 11.0          # plotting area
        zy = gy0 + 0.42 * (gy1 - gy0)
        c.text(x + 1.5, y + 54.0, "Span-of-control law (schematic)", 6, bold=True)
        # v51 (round 12): the y axis is named (above its top, as the plot is only 8 mm tall) and its zero is marked
        c.text(x + 1.5, y + 56.9, "coordinator's advantage", 6, color=MUTED)
        c.text(gx0 - 0.6, zy, "0", 6, color=MUTED, ha="r", va="m", w=2.0)
        c.line([(gx0, gy0), (gx0, gy1), (gx1, gy1)], MUTED, 0.4)
        c.line([(gx0, zy), (gx1, zy)], RULE, 0.4, dash="dash")
        xs = lambda f: gx0 + f * (gx1 - gx0)       # noqa: E731
        y_at = lambda f: (gy0 + 0.8) + f * ((gy1 - 0.8) - (gy0 + 0.8))   # noqa: E731
        c.line([(xs(0.03), y_at(0.0)), (xs(0.97), y_at(1.0))], VI, 0.9)
        fz = (zy - (gy0 + 0.8)) / ((gy1 - 0.8) - (gy0 + 0.8))
        nx = xs(0.03) + fz * (xs(0.97) - xs(0.03))
        c.circle(nx, zy, 0.9, fill=VI)
        c.text(nx + 1.2, zy - 0.5, "N*", 6, bold=True, color=VI, va="b")
        c.text(xs(0.99), gy0 + 0.1, "coordinator ahead", 6, color=MUTED, ha="r")
        c.text(gx0 + 1.2, gy1 - 0.3, "decentralized ahead", 6, color=MUTED, va="b")
        # v51 (round 12): a log2 axis, one equal step per doubling from 8 (2^3, at 0.03) to 1,024 (2^10, at 0.97), so
        # that the straight line is the law's fixed loss per doubling; short unlabelled ticks mark the other doublings.
        # N* stays where the line meets zero, between the ticks of 32 and 128.
        for n, lab in ((8, "8"), (16, ""), (32, "32"), (64, ""), (128, "128"), (256, ""), (512, ""), (1024, "1,024")):
            f = 0.03 + 0.94 * (math.log2(n) - 3.0) / 7.0
            c.line([(xs(f), gy1), (xs(f), gy1 + (0.8 if lab else 0.45))], MUTED, 0.4 if lab else 0.3)
            if lab:
                c.text(xs(f), gy1 + 1.0, lab, 6, color=MUTED, ha="c")
        c.text(x + 1.5, gy1 + 4.0, ("team size (drones); N*, the span of control" if NMI else
                                    "team size (drones); line, the coordinator's advantage,\na fixed loss per doubling; N*, the span of control"),
               6, color=MUTED, lsp=0.95)      # v77 (round 32): the NMI figure keeps only what the schematic needs


# ----------------------------------------------------------------------------- column c: new boxes
# v42 (author request): the coordinator with a planner tool leaves Fig. 1 (it stays in Fig. 4), and the freed space
# goes to Mosaic, now drawn as a framework: six modules, each a small icon with the collective it comes from, and the
# two ways modules were chosen (evolution per setting; the adaptive Mosaic, rescueenv/mosaic_adapt.py, on signals the
# team observes). Mosaic's hues: the overview's roost magenta (PAL and TXT['roost']).
MC, MT = PAL["roost"], TXT["roost"]
MOSAIC_MODULES = [   # (column, row): drawing, module, natural source
    ((0, 0), "record", "relayed record", "bird roosts"),
    ((0, 1), "graded", "report evidence", "bee dances"),
    ((0, 2), "pairs", "hunting pairs", "wolf packs"),
    ((1, 0), "recheck", "recheck, then quorum", "honeybee swarms"),
    ((1, 1), "fade", "fading reports", "ant trails"),
    ((1, 2), "neighbour", "neighbour-only relay", "bird flocks"),
]
# v42 K: the switching signals (a drone hears nothing from the base for 6 ticks; 9 or more idle drones await
# orders; half the orders are unreadable) moved from the box into the Fig. 1 legend.


def mini_card(c, cx, cy, w, h, col, rows=2):
    """a small report card: coloured header strip and short lines"""
    c.rect(cx - w / 2, cy - h / 2, w, h, fill="FFFFFF", line=col, lw=0.4, r=0.3)
    c.rect(cx - w / 2 + 0.15, cy - h / 2 + 0.15, w - 0.3, h * 0.2, fill=col, r=0.15)
    for k in range(rows):
        yk = cy - h / 2 + h * (0.45 + 0.3 * k)
        c.line([(cx - w / 2 + 0.45, yk), (cx + w / 2 - 0.45 - 0.35 * k, yk)], col, 0.4)


def radio_waves(c, cx, cy, col, side, n=2, r0=0.55, dr=0.45):
    """arcs on one side (+1 right, -1 left) of (cx, cy): a radio signal"""
    a = 0.0 if side > 0 else 180.0
    for k in range(n):
        c.line(M.arc_pts(cx, cy, r0 + k * dr, a - 42, a + 42, 10), col, 0.4)


def module_icon(c, kind, cx, cy):
    """one Mosaic module, drawn in about 6.4 x 5 mm around (cx, cy)"""
    with c.group(f"c module {kind}"):
        if kind == "record":            # each agent's own copy of the record, passed on by radio
            for sx in (-1, 1):
                M.agent(c, cx + sx * 2.1, cy + 1.45, 1.35)
                mini_card(c, cx + sx * 2.1, cy - 1.0, 2.0, 2.3, MC)
            c.circle(cx, cy - 0.9, 0.26, fill=MC)
            radio_waves(c, cx, cy - 0.9, MC, -1, r0=0.5, dr=0.0, n=1)
            radio_waves(c, cx, cy - 0.9, MC, 1, r0=0.5, dr=0.0, n=1)
        elif kind == "graded":          # reports name a site and carry their evidence; better sites, stronger
            for i, (ln, f) in enumerate(((3.0, 0.0), (2.1, 0.4), (1.2, 0.68))):
                yy = cy - 1.55 + 1.55 * i
                tc = tint(MC, f)
                c.hexagon(cx - 2.6, yy, 0.5, fill=tc)
                c.line([(cx - 1.75, yy), (cx - 1.75 + ln, yy)], tc, 0.85, cap="flat")
                ex = cx + 2.45
                c.rect(ex - 0.5, yy - 0.5, 1.0, 1.0, fill="FFFFFF", line=tc, lw=0.3)
                c.line([(ex - 0.28, yy + 0.02), (ex - 0.07, yy + 0.24), (ex + 0.29, yy - 0.24)], tc, 0.35)
        elif kind == "recheck":         # inspect a site again, then commit once a quorum is there
            hx = cx - 2.0
            c.hexagon(hx, cy, 0.75, fill="FFFFFF", line=MC, lw=0.45)
            c.arrow(M.arc_pts(hx, cy, 1.45, 150, 400, 20), MC, 0.4, head=0.6)
            qx = cx + 2.1
            c.arrow([(hx + 1.7, cy), (qx - 1.95, cy)], MC, 0.45, head=0.6)
            c.circle(qx, cy, 1.6, line=MC, lw=0.45, dash="sysDash")
            c.hexagon(qx, cy, 0.68, fill=tint(MC, 0.2))
            for a in (-90, 30, 150):
                c.circle(qx + 1.6 * math.cos(math.radians(a)), cy + 1.6 * math.sin(math.radians(a)), 0.33,
                         fill=M.INK)
        elif kind == "fade":            # others' reports fade with age
            for k, f in enumerate((0.0, 0.45, 0.78)):
                mini_card(c, cx - 2.1 + 2.1 * k, cy, 1.75, 2.6, tint(MC, f))
        elif kind == "neighbour":       # records go only to drones within radio range
            fx = cx - 0.7
            c.circle(fx, cy, 2.25, line=MC, lw=0.4, dash="sysDash")
            for nx, ny in ((fx - 1.35, cy + 0.95), (fx + 1.3, cy - 1.0)):
                c.arrow(M.trim_path([(fx, cy), (nx, ny)], 0.55, 0.45), MC, 0.4, head=0.55)
                c.circle(nx, ny, 0.4, fill=M.INK)
            c.circle(fx, cy, 0.48, fill=MC)
            c.circle(cx + 2.65, cy + 0.6, 0.4, fill=FAINT)
        elif kind == "pairs":           # a drone waiting at a trapped victim calls a second drone (v56 fact check)
            vx = cx + 2.3        # the victim as drawn on the rescue map
            M.person(c, vx, cy, 2.4)
            ax_, ay_ = vx - 2.0, cy + 0.1                    # the drone already there
            c.circle(ax_, ay_, 0.42, fill=M.INK)
            bx_, by_ = cx - 2.9, cy - 0.3                    # the second drone, called, on its way
            c.circle(bx_, by_, 0.42, fill=M.INK)
            radio_waves(c, ax_ - 0.5, ay_, MC, -1, n=2, r0=0.5, dr=0.5)          # the call
            c.arrow(M.trim_path([(bx_, by_ + 0.4), (vx - 0.6, cy + 1.3)], 0.5, 0.6), MC, 0.4, head=0.55, dash="sysDash")


def mini_mesh(c, cx, cy, col, dx=2.4, dy=2.0, s=1.4):
    """Mosaic in the flow: four agents, each passing its record to its neighbours (no hub)"""
    with c.group("mosaic mesh"):
        ring = [(cx - dx, cy - dy), (cx + dx, cy - dy), (cx + dx, cy + dy), (cx - dx, cy + dy)]
        for k in range(4):
            p, q = ring[k], ring[(k + 1) % 4]
            c.arrow(M.trim_path([p, q], 1.1, 1.1), col, 0.4, head=0.55, both=True)
        for p in ring:
            M.agent(c, *p, s)


NEIGH_COL = TXT["roost"]          # the neighbour-only stage, as in the Fig. 2 to 6 markers
ADAPT_EDGE = PAL["hierarchy"]     # violet outline of the adaptive stage


def stage_diamond(c, cx, cy, r, kind):
    pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
    if kind == "hand":
        c.poly(pts, fill="FFFFFF", line=MC, lw=0.6, dash="sysDash")
    elif kind == "neigh":
        c.poly(pts, fill=NEIGH_COL, line=NEIGH_COL, lw=0.5)
    else:
        c.poly(pts, fill=MC, line=ADAPT_EDGE, lw=1.5)


def mosaic_box(c, x, y, w, h):
    """NatureSwarm (internal name Mosaic) as a modular design: the six modules with their natural sources, the adaptive
    switch (coordinator -> NatureSwarm on any one of three observed signals) and the three stages used in Figs 2 to 6.
    v55: the earlier three-column Fig. 1 restored with the v49-v54 content (signals with their thresholds, the stages)."""
    hc = PAL["hierarchy"]
    if NMI:
        return mosaic_box_one(c, x, y, w, h)
    with c.group("c mosaic"):
        c.rect(x, y, w, h, fill="FFFFFF", line=RULE, lw=0.4, r=1.0)
        c.text(x + 1.3, y + 0.9, "Mosaic", 7, bold=True, color=MT)
        gx0, gy0, rowh = x + 1.0, y + 4.8, 5.95
        colx = (gx0, gx0 + 24.0)
        for (col, row), kind, name, src in MOSAIC_MODULES:
            ix = colx[col] + 3.2
            iy = gy0 + row * rowh + 2.6
            module_icon(c, kind, ix, iy)
            tx = ix + 4.5
            c.text(tx, iy - 0.15, name, 6, va="b")
            c.text(tx, iy + 0.05, src, 6, va="t", color=MUTED)
        sy = gy0 + 3 * rowh + 0.2
        c.line([(x + 1.3, sy), (x + w - 1.3, sy)], RULE, 0.4)
        ty = sy + 0.7
        c.text(x + 1.3, ty, "", 6, runs=[[("Adaptive:", dict(bold=True)),
                                          (" from coordinator, on any of", {})]])
        # the three observed signals, in a pale band
        by = ty + 3.6
        bh = 13.0
        c.rect(x + 1.3, by, w - 2.6, bh, fill=tint(MC, 0.9), line=tint(MC, 0.5), lw=0.35, r=0.8)
        sigs = (("queue", "9 or more\nidle drones\nawait orders"), ("garbled", "half of the\norders are\nunreadable"),
                ("silent", "no word from\nbase for 6\ntime steps"))
        sw = (w - 2.6) / 3
        for k, (kind, lab) in enumerate(sigs):
            ix = x + 1.3 + sw * (k + 0.5)
            signal_icon(c, kind, ix, by + 2.9)
            c.text(ix, by + 5.0, lab, 6, ha="c", color=MUTED, lsp=0.93)
            if k:
                c.line([(x + 1.3 + sw * k, by + 1.0), (x + 1.3 + sw * k, by + bh - 1.0)], tint(MC, 0.5), 0.3)
        # the flow row: coordinator -> NatureSwarm
        fy = by + bh + 4.1
        stx, rox = x + 6.6, x + w - 8.0
        M.mini_star(c, stx, fy - 0.8, hc, dx=2.2, dy=2.0, s=1.4)
        mini_mesh(c, rox, fy - 0.8, MC, dx=2.4, dy=2.0, s=1.4)
        c.text(stx, fy + 2.7, "coordinator", 6, ha="c", color=M.TXT["hierarchy"])
        c.text(rox, fy + 2.7, "Mosaic", 6, ha="c", color=MT)
        ax0, ax1 = stx + 4.2, rox - 4.6
        c.arrow([(ax0, fy - 0.8), (ax1, fy - 0.8)], INK, 0.5, head=0.9)
        c.arrow([((ax0 + ax1) / 2, by + bh), ((ax0 + ax1) / 2, fy - 1.0)], MC, 0.5, head=0.7)
        # the three stages
        gy = fy + 6.4
        c.line([(x + 1.3, gy - 1.0), (x + w - 1.3, gy - 1.0)], RULE, 0.4)
        stages = ((("hand", "team-wide"), ("neigh", "neighbour-only"), ("adapt", "adaptive")) if NMI else
                  (("hand", "hand-made"), ("neigh", "neighbour-only"), ("adapt", "adaptive")))
        c.text(x + 1.3, gy - 0.4, "Relay of the record, and the adaptive version" if NMI else "Three stages", 6, bold=True)
        for (kind, nm), xx in zip(stages, (x + 3.2, x + 21.5, x + 44.5)):
            stage_diamond(c, xx, gy + 3.9, 1.3, kind)
            c.text(xx + 1.9, gy + 3.9, nm, 6, va="m", color=MT if kind != "hand" else MC)


# v38 (author, round 6): one NatureSwarm. The box names the mechanisms (what each agent knows, with their natural
# sources; the three that carried the gains on the left) and draws the coordinator lease of one district as a small
# state diagram (who decides). No version markers.
NSW_MECH = [   # drawing, mechanism and what it carries, natural source
    ("record", "stigmergy: a shared map of searched areas", "ants, termites"),
    ("neighbour", "local transfer: records pass to neighbours", "bird flocks"),
    ("graded", "first-hand reports: who saw what, and when", "honeybee scouts"),
]


def mosaic_box_one(c, x, y, w, h):
    hc = PAL["hierarchy"]
    with c.group("c naturesw"):
        # v51 (round 12): a title strip and an outline in NatureSwarm's hue, so that the box reads as the design we
        # built, set beside the settings it is tested in, and not as a fourth test setting
        c.rect(x, y, w, h, fill="FFFFFF", r=1.0)
        c.rect(x, y, w, 4.8, fill=tint(MC, 0.86), r=1.0)
        c.rect(x, y, w, h, line=tint(MC, 0.55), lw=0.4, r=1.0)
        c.text(x + 1.3, y + 2.5, "Mosaic", 7, bold=True, color=MT, va="m")
        c.text(x + w - 1.3, y + 2.6, "the design we built", 6, color=MT, ha="r", va="m")
        c.text(x + 1.3, y + 5.6, "What each agent knows", 6, bold=True)
        gx0, gy0, rowh = x + 1.0, y + 8.5, 5.6
        for row, (kind, name, src) in enumerate(NSW_MECH):
            ix = gx0 + 3.2
            iy = gy0 + row * rowh + 2.4
            module_icon(c, kind, ix, iy)
            c.text(ix + 4.5, iy - 0.15, name, 6, va="b")
            c.text(ix + 4.5, iy + 0.05, src, 6, va="t", color=MUTED)
        c.text(x + 1.3, gy0 + 3 * rowh + 0.3, "Also: fading (ants), pairs (wolves), quorum (bees)", 6,
               color=MUTED)
        sy = gy0 + 3 * rowh + 3.9
        c.line([(x + 1.3, sy), (x + w - 1.3, sy)], RULE, 0.4)
        if ONEWAY:
            c.text(x + 1.3, sy + 0.7, "", 6, runs=[[("Who decides: ", dict(bold=True)),
                                                    ("each agent's model; agents follow", {})]])
            c.text(x + 1.3, sy + 3.3, "a coordinator only while it serves them promptly", 6)
            c.text(x + 1.3, sy + 5.9, "(the cue of bees that wait to unload)", 6)
        else:
            c.text(x + 1.3, sy + 0.7, "", 6, runs=[[("Who decides: ", dict(bold=True)),
                                                    ("each agent's model; a district of", {})]])
            c.text(x + 1.3, sy + 3.3, "eight follows a coordinator only while it is served", 6)
            c.text(x + 1.3, sy + 5.9, "promptly (the cue of bees that wait to unload)", 6)
        # one district's lease: follow the coordinator <-> decide locally
        fy = sy + (14.2 if ONEWAY else 17.0)       # v51: the one-way labels are one line each, so the row sits higher
        stx, rox = x + 7.0, x + w - 7.6
        M.mini_star(c, stx, fy, hc, dx=2.2, dy=2.0, s=1.4)
        mini_mesh(c, rox, fy, MC, dx=2.4, dy=2.0, s=1.4)
        c.text(stx, fy + 3.4, "follow the\ncoordinator", 6, ha="c", color=M.TXT["hierarchy"], lsp=0.93)
        c.text(rox, fy + 3.4, "decide\nlocally", 6, ha="c", color=MT, lsp=0.93)
        ax0, ax1 = stx + 4.4, rox - 4.8
        c.arrow([(ax0, fy - 1.4), (ax1, fy - 1.4)], INK, 0.5, head=0.9)
        if ONEWAY:
            c.text((ax0 + ax1) / 2, fy - 4.7, "wait for usable orders grows", 6, ha="c")
            c.text((ax0 + ax1) / 2, fy - 0.4, "or the base falls silent", 6, ha="c", color=MUTED)
        else:
            c.arrow([(ax1, fy + 1.0), (ax0, fy + 1.0)], MUTED, 0.5, head=0.9)
            c.text((ax0 + ax1) / 2, fy - 6.8, "wait for usable\norders grows", 6, ha="c", lsp=0.93)
            c.text((ax0 + ax1) / 2, fy + 1.9, "service recovers,\none district at a time", 6, ha="c", color=MUTED,
                   lsp=0.93)


# v77 (round 32, author, 26 November 2026): NatureSwarm drawn as an adaptive organization, not as one fixed design: the
# mechanisms it adopts, each with its natural source, the test beds that use each (chosen on development worlds, then
# fixed), and how it adapts while it runs. The "Conditions we vary" box is dropped (the text and legends name them).
NSW_ADOPT = [   # mechanism, natural source, used in (NatureEnv, RescueEnv, PandemicEnv); Methods M2
    ("map of finished work", "ants, termites", (0, 1, 1)),
    ("a shared roost", "ravens", (1, 0, 0)),
    ("news via neighbours", "bird flocks", (0, 1, 1)),
    ("old reports fade", "ant trails", (1, 1, 1)),
    ("first-hand reports", "honeybee scouts", (1, 1, 1)),
    ("calls to partners", "wolves, honeybees", (0, 1, 1)),
    ("response thresholds", "social insects", (0, 0, 1)),
    ("drop a slow coordinator", "honeybee foragers", (0, 1, 0)),
]


NSW_BOX = []


def nsw_adaptive_box(c, x, y, w, h):
    hc = PAL["hierarchy"]
    with c.group("c naturesw adaptive"):
        NSW_BOX[:] = [x, y, w, h]
        c.rect(x, y, w, h, fill="FFFFFF", r=1.0)
        # v82 (round 39, a colleague: highlight NatureSwarm more): a solid header in NatureSwarm's colour, a heavier frame
        c.rect(x, y, w, 4.8, fill=MC, r=1.0)
        c.rect(x, y + 3.6, w, 1.2, fill=MC)
        c.rect(x, y, w, h, line=MC, lw=0.9, r=1.0)
        c.text(x + 1.3, y + 2.5, "Mosaic", 7, bold=True, color="FFFFFF", va="m")
        c.text(x + w - 1.3, y + 2.6, "our adaptive organization", 6, color="FFFFFF", ha="r", va="m")
        # the mechanisms it adopts and where
        c.text(x + 1.3, y + 5.7, "Mechanisms it adopts", 6, bold=True)
        colw = 9.4
        cols = [x + w - 1.2 - colw * (2.5 - k) for k in range(3)]
        for cx_, lab in zip(cols, ("Nature", "Rescue", "Pandemic")):
            c.text(cx_, y + 5.7, lab, 6, ha="c", color=MUTED, w=colw + 1.0)
        ry, rowh = y + 9.4, 4.95
        for k in range(0, len(NSW_ADOPT), 2):      # the row bands first, so that no band covers the text above it
            c.rect(x + 0.8, ry + k * rowh - 0.3, w - 1.6, rowh, fill=tint(MC, 0.95), r=0.4)
        for k, (name, src, use) in enumerate(NSW_ADOPT):
            yy = ry + k * rowh
            c.text(x + 1.3, yy, name, 6, va="t")
            c.text(x + 1.3, yy + 2.25, src, 6, va="t", color=MUTED)
            for cx_, u in zip(cols, use):
                if u:
                    c.circle(cx_, yy + 2.1, 0.95, fill=MC)
                else:
                    c.circle(cx_, yy + 2.1, 0.45, fill=FAINT)
        # v81 (round 37): the note on the dots sits under them (it ended the box, below the adaptations)
        ny = ry + len(NSW_ADOPT) * rowh + 0.1
        c.text(x + 1.3, ny, "Dots: chosen for each task on development worlds", 6, color=MUTED)
        # v81 (round 37, author): adaptation shown as what it is, each agent deciding again and again from what it knows
        # now (a sense, decide, act loop), with a few of the built-in feedbacks as examples, not as the whole of it
        sy = ny + 3.0
        c.line([(x + 1.3, sy), (x + w - 1.3, sy)], RULE, 0.4)
        c.text(x + 1.3, sy + 0.6, "Adapts as conditions change", 6, bold=True)
        lcx, lcy, lr = x + 9.0, sy + 12.2, 4.1                 # the loop of every agent
        M.agent(c, lcx, lcy, s=3.0, edge=MC, accent=MC)
        nodes = [(-90, "sense"), (30, "decide"), (150, "act")]
        for k, (a0, lab) in enumerate(nodes):
            a1 = nodes[(k + 1) % 3][0] + (360 if k == 2 else 0)
            pts = [(lcx + lr * math.cos(math.radians(a)), lcy + lr * math.sin(math.radians(a)))
                   for a in [a0 + 20 + (a1 - a0 - 40) * s / 12 for s in range(13)]]
            c.arrow(pts, MC, 0.5, head=0.85)
            nx_, ny_ = lcx + lr * math.cos(math.radians(a0)), lcy + lr * math.sin(math.radians(a0))
            c.circle(nx_, ny_, 0.55, fill=MC)
            if lab == "sense":
                c.text(nx_, ny_ - 0.9, lab, 6, ha="c", va="b")
            elif lab == "decide":
                c.text(nx_ + 0.9, ny_ + 0.5, lab, 6, ha="l", va="t")
            else:
                c.text(nx_ - 0.9, ny_ + 0.5, lab, 6, ha="r", va="t")
        tx = x + 21.5
        c.text(tx, sy + 3.9, "For example", 6, color=MUTED)
        for k, (trig, then) in enumerate((("Coordinator slow: ", "decide alone"), ("Help needed: ", "call partners"),
                                          ("Budget unused: ", "act sooner"), ("Old reports: ", "let them fade"))):
            c.text(tx, sy + 7.4 + 3.2 * k, "", 6, runs=[[(trig, dict(bold=True)), (then, {})]])


def signal_icon(c, kind, cx, cy):
    """one signal the adaptive Mosaic watches, drawn in about 6 x 3.6 mm around (cx, cy)"""
    with c.group(f"c signal {kind}"):
        if kind == "queue":             # drones in a line, waiting for orders
            for k in range(4):
                c.circle(cx - 2.4 + 1.25 * k, cy + 0.5, 0.42, fill=M.INK)
            for k in range(3):          # the dots of waiting
                c.circle(cx - 0.9 + 0.9 * k, cy - 1.0, 0.16, fill=MUTED)
        elif kind == "garbled":         # an order card whose lines are scrambled
            w_, h_ = 2.6, 3.0
            c.rect(cx - w_ / 2, cy - h_ / 2, w_, h_, fill="FFFFFF", line=M.INK, lw=0.4, r=0.3)
            for k in range(2):
                yk = cy - 0.55 + 1.0 * k
                pts = [(cx - 0.85 + 0.34 * j, yk + (0.28 if j % 2 else -0.28)) for j in range(6)]
                c.line(pts, M.INK, 0.35)
            c.text(cx + 1.75, cy - 1.3, "?", 6, bold=True, color=M.VICTIM, ha="c", va="m", w=1.6)
        elif kind == "silent":          # the base station with no radio arcs, crossed out
            M.base_station(c, cx - 0.2, cy + 1.6, s=3.4, arcs=0)
            cross(c, cx + 1.4, cy - 1.0, 0.55, M.VICTIM, 0.5)


def page(c, cx, cy, w=1.45, h=1.85, col=None):
    """a small document: a page with a folded corner and two text lines"""
    col = col or M.INK
    f = 0.42
    x0, y0 = cx - w / 2, cy - h / 2
    c.poly([(x0, y0), (x0 + w - f, y0), (x0 + w, y0 + f), (x0 + w, y0 + h), (x0, y0 + h)], fill="FFFFFF", line=col,
           lw=0.35)
    for k in (0.45, 0.68):
        c.line([(x0 + 0.25, y0 + h * k), (x0 + w - 0.25, y0 + h * k)], col, 0.3)


def case_folder(c, cx, cy, w=2.6, h=1.9, col=None):
    """a case file: a folder with a tab"""
    col = col or M.INK
    x0, y0 = cx - w / 2, cy - h / 2
    c.rect(x0, y0 - 0.4, w * 0.42, 0.7, fill=col, r=0.15)
    c.rect(x0, y0, w, h, fill=col, r=0.2)
    c.text(cx, cy + 0.1, "?", 6, bold=True, color="FFFFFF", ha="c", va="m", w=w)


def setting_text(c, x, y, w, h):
    """The text task (Fig. 4d-f). v42 K: redrawn so that it explains itself: eight agents on a ring, one highlighted
    with its case (the folder above it), and the case's documents (pages) in pairs with that agent and its two ring
    neighbours. The title and three short lines sit to the right, inside the box."""
    with c.group("c text task"):
        c.rect(x, y, w, h, fill="FFFFFF", line=RULE, lw=0.4, r=1.0)
        rx, ry, Rx, Ry, s = x + 10.5, y + 9.7, 6.0, 4.0, 1.6
        c.ellipse(rx, ry, Rx, Ry, line=FAINT, lw=0.4)
        for k in range(8):
            a = -math.pi / 2 + 2 * math.pi * k / 8
            ax_, ay_ = rx + Rx * math.cos(a), ry + Ry * math.sin(a)
            focal = k == 0
            M.agent(c, ax_, ay_, s, fill=tint(PAL["solitary"], 0.6 if focal else 0.3) if k in (0, 1, 7) else "FFFFFF")
            if k in (7, 1):                          # a pair of the case's documents with each ring neighbour
                sx = 1 if k == 1 else -1
                for dx in (2.45, 4.1):
                    page(c, ax_ + sx * dx, ay_)
        fx, fy = rx, ry - Ry
        case_folder(c, fx - 1.75, fy - 3.0, w=2.7, h=2.0)       # the focal agent's case
        for dx in (1.05, 2.75):                                 # and its own pair of documents
            page(c, fx + dx, fy - 3.0)
        tx = x + 22.0
        c.text(tx, y + 1.4, "Text task", 7, bold=True)
        c.text(tx, y + 5.0, "agents on a ring answer\ncases; documents mostly sit\nwith it and its neighbours", 6, lsp=0.95)


# ----------------------------------------------------------------------------- columns
def column_a(c, x, y, w, h):
    with c.group("a column"):
        # v51 (round 12, NMI variant): the tinted column ends 1 mm above the coordinator box, which is not a natural
        # collective and stands on its own (span_box); the three vignettes sit 1.2 and 1.0 mm closer to pay for the gap
        steps = (39.8, 31.6, 32.7) if NMI else (41.0, 32.6, 31.5)
        c.rect(x, y, w, 7.4 + sum(steps) - 1.0 if NMI else h, fill=M.COL_BG["a"], r=1.5)
        header(c, x, y, w, "a", "Natural collectives")
        yy = y + 7.4
        if NMI:          # round 25 (co-author, accepted by the author): smallest to largest collective, as in the text
            for fn, hh, st in ((M.vignette_flock, 30.5, 31.3), (M.vignette_bee, 39.0, 39.8), (M.vignette_ant, 30.0, 33.0)):
                fn(c, x + 0.8, yy, w - 1.6, hh)
                yy += st
            assert abs(31.3 + 39.8 + 33.0 - sum(steps)) < 1e-9
        else:
            M.vignette_bee(c, x + 0.8, yy, w - 1.6, 39.0)
            yy += steps[0]
            M.vignette_ant(c, x + 0.8, yy, w - 1.6, 30.0)
            yy += steps[1]
            M.vignette_flock(c, x + 0.8, yy, w - 1.6, 30.5)
            yy += steps[2]
        if NMI:          # v34: the span-of-control block in place of the insets and the selection box
            span_box(c, x + 0.8, yy, w - 1.6, y + h - yy)
            return
        n, per_row, r = len(M.A_INSETS), 3, 4.8
        cw = (w - 1.0) / per_row
        for k, fn in enumerate(M.A_INSETS):
            row, col = divmod(k, per_row)
            in_row = min(per_row, n - row * per_row)
            cx = x + 0.5 + cw * (col + 0.5) + (per_row - in_row) * cw / 2
            cy = yy + row * 18.2 + r
            with c.group(f"a inset {fn.__name__[6:]}"):
                c.circle(cx, cy, r, fill="FFFFFF")
                title, sub = fn(c, cx, cy, r)
                c.text(cx, cy + r + 0.5, title, 6, bold=True, ha="c")
                c.text(cx, cy + r + 2.8, sub, 6, color=MUTED, ha="c", lsp=0.95)
        yy += math.ceil(n / per_row) * 18.2 + 0.2
        selection_box(c, x + 0.8, yy, w - 1.6, y + h - 0.8 - yy)


# v82 (round 39, author, 29 November 2026): panel b lists the designs not from nature first (grey tags), then the designs
# from nature, the ones the paper uses most first, in one grid with no second group ("Further designs from nature" made
# readers ask how it differed from the first). A reviewer's message board (every agent posts to and reads one board, no
# organizer) joins the designs not from nature. The key moves to a strip under the grid.
PAL["board"], TXT["board"] = "5E7088", "44546A"
NOT_NATURE = NOT_NATURE + ("Message board",)
NOT_NATURE_TINT = NMI       # v82: the four designs not from nature sit first on grey tiles (the key names the grey)
GREY_TILE = "ECEFF3"


def design_board(c, gx, gy, gw, gh, col):
    """six agents around one board; each posts to it and reads all of it (two-headed links); no agent in the middle"""
    cx, cy = gx + 0.5 * gw, gy + 0.47 * gh
    bw, bh = 0.30 * gw, 0.46 * gh
    c.rect(cx - bw / 2, cy - bh / 2, bw, bh, fill="FFFFFF", line=col, lw=0.6, r=0.4)
    for k in range(4):
        yy = cy - bh / 2 + bh * (0.22 + 0.19 * k)
        c.line([(cx - bw / 2 + 0.8, yy), (cx + bw / 2 - (0.8 if k % 2 == 0 else 2.2), yy)], tint(col, 0.35), 0.45)
    ring = M._pos(gx, gy, gw, gh, [(0.06, 0.12), (0.5, -0.04), (0.94, 0.12), (0.94, 0.86), (0.5, 1.0), (0.06, 0.86)])
    for p in ring:
        dx, dy = cx - p[0], cy - p[1]
        d = math.hypot(dx, dy)
        s = min((bw / 2 + 0.25) / abs(dx) if dx else 1e9, (bh / 2 + 0.25) / abs(dy) if dy else 1e9)
        edge = (cx - dx * s, cy - dy * s)
        start = (p[0] + dx / d * M.AG * 0.75, p[1] + dy / d * M.AG * 0.75)
        c.arrow([start, edge], col, 0.4, head=0.75, both=True)
        M.agent(c, *p, M.AG)


def key_strip(c, x, y, w):
    """the key of the tiles in three short lines (it was a tile of its own)"""
    with c.group("b key"):
        ix = x + 2.4
        c.text(x + 0.3, y, "Key", 6, bold=True, va="m")
        M.agent(c, ix + 4.6, y, 2.4)
        c.text(ix + 6.6, y, "LLM agent: same model and prompt rules in all designs", 6, va="m")
        half = (w - 2.4) / 2
        rows = [[("arrow", "message or signal"), ("mark", "shared mark")],
                [("site", "site, option or task"), ("focal", "highlighted agent")],
                [("grey", "design not from nature"), None]]
        for r_, row in enumerate(rows):
            yy = y + 3.2 * (r_ + 1)
            for k, item in enumerate(row):
                if item is None:
                    continue
                kind, lab = item
                jx = ix + 4.6 + k * half
                if kind == "arrow":
                    c.arrow([(jx - 1.6, yy), (jx + 1.6, yy)], INK, 0.6)
                elif kind == "mark":
                    for q in range(4):
                        c.circle(jx - 1.5 + q, yy, 0.38, fill=tint(INK, q * 0.22))
                elif kind == "site":
                    c.hexagon(jx, yy, 1.1, fill=FAINT)
                elif kind == "grey":
                    c.rect(jx - 1.8, yy - 1.1, 3.6, 2.2, fill=GREY_TILE, line="DCE3E2", lw=0.35, r=0.4)
                else:
                    M.agent(c, jx, yy, 2.2, fill=tint(PAL["solitary"], 0.6))
                c.text(jx + 2.4, yy, lab, 6, va="m")


ORDER_B = ["Coordinator", "Message board", "Broadcast", "Solitary",                   # not from nature
           "Response threshold", "Bee", "Ant", "Flock", "Wolf pack", "Fish school", "Slime mould", "Fireflies"]
BOARD_SPEC = ("Message board", "every agent posts to one board\nand reads all of it; no organizer", "board",
              design_board, None)


def column_b(c, x, y, w, h):
    M.column_header = header        # the overview's column header, with the panel letter at 8 pt in print
    if not NMI:
        return M.column_b(c, x, y, w, h)
    specs = {s[0]: s for s in list(M.DESIGNS_MAIN) + list(M.DESIGNS_FURTHER) + [BOARD_SPEC]}
    with c.group("b column"):
        c.rect(x, y, w, h, fill=M.COL_BG["b"], r=1.5)
        header(c, x, y, w, "b", "Designs for collectives of LLM agents")
        c.text(x + 1.5, y + 6.6, "Same agents; designs set what each agent sees and who decides", 6, italic=True,
               color=MUTED)
        ncol, gap, keyh = 2, 1.5, 13.8
        tw = (w - 2.0 - gap * (ncol - 1)) / ncol
        rows = math.ceil(len(ORDER_B) / ncol)
        top = y + 10.0
        th = (y + h - 1.2 - top - keyh - gap * (rows - 1)) / rows
        for k, name in enumerate(ORDER_B):
            r_, c_ = divmod(k, ncol)
            spec = specs[name]
            if name == "Coordinator":                    # v82 (round 39, a colleague): named the central coordinator
                spec = ("Central coordinator",) + tuple(spec[1:])
            design_tile(c, x + 1.0 + c_ * (tw + gap), top + r_ * (th + gap), tw, th, spec,
                        fill=GREY_TILE if name in NOT_NATURE else "FFFFFF")
        key_strip(c, x + 1.0, top + rows * (th + gap) + 1.6, w - 2.0)


def conditions_box(c, x, y, w, h):
    badge = M.BADGE
    with c.group("c conditions"):
        c.rect(x, y, w, h, fill="FFFFFF", line=tint(badge, 0.6), lw=0.4, r=1.2)
        c.text(x + 1.5, y + 1.0, "Conditions we vary", 7, bold=True)
        lines = sum(t.count("\n") + 1 for t in CONDITIONS)
        gap = min(3.0, (h - 5.6 - 1.4 - lines * 2.45) / (len(CONDITIONS) - 1))
        yy = y + 5.6
        for k, item in enumerate(CONDITIONS):
            c.circle(x + 3.0, yy + 1.2, 1.2 if NMI else 1.45, fill=badge)     # v51: eight lines, so smaller badges
            c.text(x + 3.0, yy + 1.2, str(k), 6, bold=True, color="FFFFFF", ha="c", va="m", w=3.0)
            c.text(x + 5.4, yy, item, 6, lsp=0.95)
            yy += (item.count("\n") + 1) * 2.45 + gap


# v42 (author, 19 November 2026): a small cell for the third test bed, PandemicEnv (design only; Methods M1): US
# counties linked by commuting, a new variant entering at one county, testing teams lent along a commuting link,
# wastewater monitoring, a hospital, and the state health department as the coordinator.
COMMUTE = "7D8FA3"


def setting_pandemic(c, x, y, w, h):
    import random
    rng = random.Random(7)
    with c.group("c PandemicEnv"):
        c.text(x + 0.5, y, "PandemicEnv: pandemic response", 7, bold=True)
        if NMI:                                                 # v81: the goal line
            goal_line(c, x, y + 3.5, "PandemicEnv")
            y, h = y + GOAL_H, h - GOAL_H
        mx, my, mw, mh = x + 0.6, y + 4.1, 0.39 * w, h - 4.6
        c.rect(mx, my, mw, mh, fill="F7F4EE", r=1.0)
        nx, ny = 5, 3
        cw, ch = (mw - 1.6) / nx, (mh - 1.6) / ny
        jit = [[(rng.uniform(-0.18, 0.18) * cw, rng.uniform(-0.18, 0.18) * ch) for _ in range(nx + 1)] for _ in range(ny + 1)]
        P = lambda i, j: (mx + 0.8 + i * cw + (jit[j][i][0] if 0 < i < nx else 0),        # noqa: E731
                          my + 0.8 + j * ch + (jit[j][i][1] if 0 < j < ny else 0))
        heat = {(3, 0): 0.55, (4, 0): 0.35, (3, 1): 0.75, (4, 1): 0.45, (2, 1): 0.25, (3, 2): 0.3}
        cent = {}
        for j in range(ny):
            for i in range(nx):
                pts = [P(i, j), P(i + 1, j), P(i + 1, j + 1), P(i, j + 1)]
                f = tint(M.VICTIM, 0.12 + 0.6 * heat[(i, j)]) if (i, j) in heat else "FFFFFF"
                c.poly(pts, fill=f, line="C9C2B5", lw=0.35)
                cent[(i, j)] = (sum(p[0] for p in pts) / 4, sum(p[1] for p in pts) / 4)
        for a_, b_ in [((0, 0), (1, 1)), ((1, 1), (2, 1)), ((2, 1), (3, 1)), ((1, 1), (1, 2)), ((2, 1), (2, 0)),
                       ((3, 1), (4, 2)), ((0, 2), (1, 2)), ((2, 2), (3, 1))]:
            (x0, y0), (x1, y1) = cent[a_], cent[b_]
            c.line([(x0, y0), (x1, y1)], COMMUTE, 0.45)
        vx, vy = cent[(3, 1)]                                   # the variant's first county (an airport)
        c.circle(vx, vy, 0.9, fill=M.VICTIM, line="FFFFFF", lw=0.3)
        hx, hy = cent[(1, 2)]                                   # a hospital
        c.rect(hx - 0.95, hy - 0.95, 1.9, 1.9, fill="FFFFFF", line=INK, lw=0.35, r=0.2)
        c.rect(hx - 0.22, hy - 0.7, 0.44, 1.4, fill=M.VICTIM)
        c.rect(hx - 0.7, hy - 0.22, 1.4, 0.44, fill=M.VICTIM)
        wx, wy = cent[(0, 1)]                                   # a wastewater monitoring site
        c.ellipse(wx, wy + 0.25, 0.6, 0.62, fill=M.RADIO)
        c.poly([(wx - 0.52, wy), (wx + 0.52, wy), (wx, wy - 1.1)], fill=M.RADIO)
        (tx0, ty0), (tx1, ty1) = cent[(1, 1)], cent[(2, 1)]     # a testing team lent along a commuting link
        c.arrow([(tx0 + 1.0, ty0 - 0.9), (tx1 - 1.0, ty1 - 0.9)], INK, 0.45, head=0.8)
        c.rect(tx0 - 0.38, ty0 - 1.05, 0.76, 1.9, fill="FFFFFF", line=INK, lw=0.35, r=0.3)    # a test tube
        c.rect(tx0 - 0.26, ty0 + 0.05, 0.52, 0.68, fill=tint(M.VICTIM, 0.55), r=0.2)
        lx, ly, lh = mx + mw + 2.0, y + 4.3, 2.45
        rows = [[("Counties: ", dict(bold=True)), ("send testing teams,", {})], [("raise local alerts", {})],
                [("Hospitals: ", dict(bold=True)), ("transfer patients", {})],
                [("Central coordinator: " if NMI else "Coordinator: ", dict(bold=True, color=M.TXT["hierarchy"])),
                 ("the state", dict(color=M.TXT["hierarchy"]))],
                [("health department", dict(color=M.TXT["hierarchy"]))]]
        for k, r_ in enumerate(rows):
            c.text(lx, ly + k * lh, "", 6, runs=[r_])


DISTRICT_ROW = 2.8                # mm under the drone map for the bracket that names one district
EXTRA_DRONES = ((0.46, 0.215), (0.72, 0.56), (0.06, 0.1))     # three more search drones: the map shows eight


# v81 (round 37, author, 29 November 2026: the settings showed the world but not what the agents must do or how they
# are scored): one line under each test bed's name, the goal and the score of the Results' first paragraph
GOAL_H = 3.1
GOALS = {"NatureEnv": ("best site, most food, safe flight", "0 to 100"),
         "RescueEnv": ("save victims from the fire", "% rescued"),
         "PandemicEnv": ("slow a new variant", "its infections averted")}


def goal_line(c, x, y, bed):
    g, s = GOALS[bed]
    c.text(x + 0.5, y, "", 6, runs=[[("Goal: ", dict(bold=True)), (g, {}), ("  Score: ", dict(bold=True)), (s, {})]])


def setting_natureenv_nmi(c, x, y, w, h):
    """M.setting_natureenv with the goal line under its name (NMI variant)"""
    with c.group("c NatureEnv"):
        c.text(x + 0.5, y, "NatureEnv ecological missions", 7, bold=True)
        goal_line(c, x, y + 3.5, "NatureEnv")
        y2 = y + GOAL_H
        mw, mh = (w - 1.6) / 2, (h - GOAL_H - 5.6) / 2
        minis = [("nest-site choice", M.mini_nest), ("foraging and trails", M.mini_forage),
                 ("competition", M.mini_compete), ("migration, some hawks", M.mini_migrate)]
        for k, (lab, fn) in enumerate(minis):
            mx, my = x + (k % 2) * (mw + 1.6), y2 + 4.0 + (k // 2) * (mh + 1.6)
            c.rect(mx, my, mw, mh, fill="F2F5EC", r=1.0)
            c.text(mx + 1.0, my + 0.8, lab, 6, color=INK)
            fn(c, mx + 2.2, my + 4.6, mw - 4.4, mh - 6.6)


def setting_rescue(c, x, y, w, h):
    """v51 (round 12, NMI variant): the overview's drone map (M.setting_sar with halos, whose title Canvas.text renames)
    under the name the text uses, RescueEnv. The text grows teams by districts of eight drones, so the map shows one
    district: three search drones are added to the overview's five (same icon and sensing range, in free places), and
    a bracket under the map says 'one district of eight drones'. The map is otherwise the overview's."""
    goal = NMI                                                  # v81: the name and the goal line drawn here
    if goal:
        c.text(x + 0.5, y, "RescueEnv: drone search and rescue", 7, bold=True)
        goal_line(c, x, y + 3.5, "RescueEnv")
        y, h = y + GOAL_H, h - GOAL_H
        _BLANK_SAR_TITLE[0] = True
    mh = h - 4.0 - DISTRICT_ROW
    M.setting_sar(c, x, y, w, 4.0 + mh, halos=True)
    _BLANK_SAR_TITLE[0] = False
    with c.group("c RescueEnv district"):
        my, u = y + 4.0, min(w, mh) / 44.0                     # as M.sar_map
        for fx, fy in EXTRA_DRONES:
            px, py = x + fx * w, my + fy * mh
            M.clipped_circle(c, px, py, M.SENSE_R * u, (x, my, x + w, my + mh), line=M.DRONE, lw=0.4, dash="sysDash",
                             name="sensing range")
            M.drone(c, px, py, 3.3 * u)
        by = my + mh + 1.6
        c.line([(x, by - 1.0), (x, by), (x + w, by), (x + w, by - 1.0)], MUTED, 0.4)
        c.rect(x + w / 2 - 14.6, by - 1.2, 29.2, 2.4, fill=M.COL_BG["c"])        # the label (26.9 mm) breaks the line
        c.text(x + w / 2, by, "one district of eight drones", 6, ha="c", va="m")


def column_c(c, x, y, w, h):
    with c.group("c column"):
        c.rect(x, y, w, h, fill=M.COL_BG["c"], r=1.5)
        header(c, x, y, w, "c", "Test settings")
        yy = y + 7.4
        sar = lambda c_, x_, y_, w_, h_: M.setting_sar(c_, x_, y_, w_, h_, halos=True)  # noqa: E731
        # v29 (author, 18 November 2026): the NMI version has no text task (Supplementary Note 6 keeps it); its height
        # goes to the two remaining test beds
        # v42: PandemicEnv takes height from the two cells above it (the heights the Nature Communications version
        # used beside its text task) and from the NatureSwarm box
        # v51 (round 12): RescueEnv gains the row that names one district, the NatureSwarm box a title strip and the
        # conditions a line; NatureEnv (1 mm), the drone map (0.7 mm), the NatureSwarm diagram and the gaps pay for them
        parts = (((setting_natureenv_nmi, 37.5 + GOAL_H - 1.6, 2.0), (setting_rescue, 39.6 + GOAL_H - 1.6, 1.8),
                  (setting_pandemic, 17.6 + GOAL_H, 2.2),
                  (mosaic_box, 53.0 if ONEWAY else 55.8, 2.0)) if NMI else
                 ((M.setting_natureenv, 39.0, 2.2), (sar, 38.0, 2.2), (setting_text, 14.5, 2.2), (mosaic_box, 56.9, 2.2)))
        if NMI:      # v77 (round 32): no conditions box; the adaptive NatureSwarm box fills the rest of the column
            parts = parts[:3]
        for fn, hh, gap in parts:
            fn(c, x + 1.0, yy, w - 2.0, hh)
            yy += hh + gap
        if NMI:
            nsw_adaptive_box(c, x + 1.0, yy, w - 2.0, y + h - 1.0 - yy)
        else:
            conditions_box(c, x + 1.0, yy, w - 2.0, y + h - 1.0 - yy)


# v30 (co-author item 1): the two cross-column links are thin-line arrows that span the whole gap between the columns,
# drawn at the weight of the figure's other connector lines, instead of short, thick block arrows.
LINK_LW, LINK_HEAD = 0.7, 1.7


def column_link(c, x0, x1, y, col, txt, lab):
    """a thin arrow from column edge x0 to column edge x1 at height y, its label set upwards above it"""
    c.arrow([(x0 - 1.0, y), (x1, y)], col, LINK_LW, head=LINK_HEAD, name=f"link {lab}")
    # check round 1: 0.8 mm left, so the rotated word sits centred over the shaft (it rendered right of centre)
    c.text((x0 + x1) / 2 - 0.8, y - 2.2 - 6.0, lab, 6, ha="c", va="m", rot=270, bold=True, color=txt, w=12.0)


def draw():
    c = M.Canvas(W, H)
    column_a(c, XA, TOP, WA, BOT - TOP)
    column_b(c, XB, TOP, WB, BOT - TOP)
    column_c(c, XC, TOP, WC, BOT - TOP)
    for x0, x1, col, txt, lab in ((XA + WA, XB, "6F90AB", "56738C", "inspire"),
                                  (XB + WB, XC, M.BADGE, "B8503F", "tested in")):
        column_link(c, x0, x1, H / 2, col, txt, lab)
    if NMI and NSW_BOX:          # v82: the designs from nature are combined in NatureSwarm
        column_link(c, XB + WB, XC, NSW_BOX[1] + 24.0, MC, MT, "combined in")
    return c


def main():
    src = fig_out(os.environ.get("FIG_OUTDIR"))
    fig = fig_out(os.environ.get("FIG_OUTDIR"))   # round 7: previews elsewhere
    c = draw()
    pptx = src / ("fig1_overview_main_nmi.pptx" if NMI else "fig1_overview_main.pptx")
    c.save(pptx)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["soffice", "--headless", f"-env:UserInstallation=file://{tmp}/lo", "--convert-to", "pdf",
                        "--outdir", tmp, str(pptx)], check=True, capture_output=True)
        full = pathlib.Path(tmp) / "full.pdf"
        M.crop_pdf(pathlib.Path(tmp) / (pptx.stem + ".pdf"), full, W, H)
        from pypdf import PdfReader, PdfWriter
        page = PdfReader(str(full)).pages[0]
        page.scale_by(SCALE)
        wtr = PdfWriter()
        wtr.add_page(page)
        wtr.add_metadata({"/Title": OUT, "/Creator": "scripts/nature_fig1_overview.py (python-pptx, LibreOffice)"})
        with open(fig / f"{OUT}.pdf", "wb") as f:
            wtr.write(f)
    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(fig / f"{OUT}.pdf"), str(fig / OUT)],
                   check=True)
    lint(fig / f"{OUT}.pdf")
    print("wrote", fig / OUT, f"({W_OUT:.0f} x {H_OUT:.0f} mm, vector)")


def lint(pdf):
    """page size and text sizes (from the word boxes of pdftotext; rotated words skipped)"""
    import re
    from pypdf import PdfReader
    b = PdfReader(str(pdf)).pages[0].mediabox
    w, h = float(b.width) * 25.4 / 72, float(b.height) * 25.4 / 72
    probs = []
    if w > 183.5 or h > 170.5:
        probs.append(f"page {w:.1f} x {h:.1f} mm")
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "bbox.html"
        subprocess.run(["pdftotext", "-bbox", str(pdf), str(out)], check=True)
        words = re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)</word>',
                           out.read_text())
    for x0, y0, x1, y1, s in words:
        hh = float(y1) - float(y0)
        if s in ROTATED:                                  # the arrow labels, set upwards
            continue
        pt = hh / 1.115                                   # Liberation Sans: word box = 1.115 em
        if pt < 4.95 or (pt > 7.05 and not (abs(pt - 8.0) < 0.15 and s in "abc")):
            probs.append(f"text {s!r} at {pt:.2f} pt")
    for p in probs:
        print("lint:", p)
    return probs


if __name__ == "__main__":
    main()
