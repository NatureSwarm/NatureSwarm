"""v44 figure on how NatureSwarm works (round 8, units F-0 and F-5, accepted by the author on 20 November 2026).

a to c, the design, as one drone's record opened at one moment: a district (a drawn scene, not a recorded episode), the
record the drone carries with each part beside the natural mechanism it comes from, and who decides the drone's next
task. Every value in a to c is a setting of the design as Methods M2 states it (16 areas in a district, reports no
longer offered after 10 time steps, nine idle drones, half of the orders, six time steps of silence); the prompt card is
a schematic (a recorded call is in the replay figure). d to f, three results on NatureSwarm drawn by the functions of
the v49 figures at their former sizes, so no plotted value changes:

  d  NatureSwarm with a coordinator against team size      (was Fig. 2e, scripts/nature_v49_fig2.py stages)
  e  the switch when contact was lost                      (was Fig. 3f, scripts/nature_v49_fig3.py adaptive_panel_v25)
  f  teams of up to 1,024 drones                           (was Fig. 2g, scripts/nature_v49_fig2.py to_1024)

Round 41 (paper_nmi/notes/round41/fig2/README.md): f's plots made larger (a co-author), then the row aligned (the
author): one top for d and e, one x-axis baseline for d, e and f, even gaps between them; positions in R41 below.

  NATURE_FIG_STYLE=nmi python3 scripts/nature_v44_fig_natureswarm.py [--outdir dir]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = paper_root()
os.environ.setdefault("NATURE_FIG_STYLE", "nmi")
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import nature_style as ns  # noqa: E402
import nature_picto as P  # noqa: E402
import nature_v49_fig2 as F2  # noqa: E402
import nature_v49_fig3 as F3  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.image import imread  # noqa: E402

W, H = 180.0, 189.0          # the figure (v58: a third row, g and h, for PandemicEnv and the strongest central designs; 153 mm before)
CW, CH = 183.0, 98.0         # the drawing of panels a to c, in its own millimetres
ANT, BEEC, BIRD, WOLF = "#B5452F", "#A87800", "#2A78D6", "#55606B"
DONE = ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (1, 2))      # (column, row) of the areas already searched
SEARCHED = P.tint(P.MOSAIC, 0.86)
BODY, NOTE = 5.0, 5.0
ICONS = {}


def load_icons():
    """the animal icons of Table 1 (paper_nmi/figures/table_icons), rasterized for the draft"""
    tmp = Path(tempfile.mkdtemp())
    for a in ("bee", "ant", "bird", "wolf"):
        out = tmp / f"icon_{a}"
        subprocess.run(["pdftoppm", "-png", "-r", "2400", "-singlefile", str(ROOT / f"paper_nmi/figures/table_icons/icon_{a}.pdf"),
                        str(out)], check=True)
        im = imread(str(out) + ".png")[..., :3]
        alpha = np.clip((0.985 - im.min(axis=2)) / 0.06, 0.0, 1.0)
        ICONS[a] = np.dstack([im, alpha])


def icon(cv, name, x, y, s, z=9):
    xl, yl = cv.get_xlim(), cv.get_ylim()
    cv.imshow(ICONS[name], extent=(x, x + s, y + s, y), zorder=z, interpolation="lanczos")
    cv.set_xlim(xl)
    cv.set_ylim(yl)


def tag(cv, x, y, animal, name, source, col, s=5.0, z=9):
    """a mechanism and the animals it comes from: icon, name in the animal's colour, source in grey"""
    icon(cv, animal, x, y, s, z=z)
    P.text(cv, x + s + 1.0, y + 0.3 * s, name, size=BODY, color=col, bold=True, z=z)
    P.text(cv, x + s + 1.0, y + 0.8 * s, source, size=NOTE, color=P.MUTED, z=z)


def head(cv, x, letter, title, sub):
    P.text(cv, x + 2.0, 5.4, letter, size=8, bold=True)
    P.text(cv, x + 6.5, 5.4, title, size=6.5, bold=True)
    P.text(cv, x + 2.0, 9.8, sub, size=BODY, color=P.MUTED)


def numbered(cv, x, y, n, col=P.DRONE):
    P.circle(cv, x, y, 1.35, fill="white", edge=col, lw=0.5, z=7)
    P.text(cv, x, y + 0.08, str(n), size=5.0, color=col, ha="center", bold=True, z=8)


def scene(cv, sx, sy, side):
    d = side / 4
    P.rect(cv, sx, sy, side, side, fill="#F7F7F2", edge=P.FAINT, lw=0.5, z=1)
    for c, r in DONE:
        P.rect(cv, sx + c * d, sy + r * d, d, d, fill=SEARCHED, z=1.05)
    fw = 0.13 * side
    P.rect(cv, sx + side - fw, sy, fw, side, fill=P.FIRE_LIGHT, z=1.1)
    P.line(cv, P.flames(cv, sx + side - fw, sy, sy + side, amp=0.03 * side), P.FIRE, 0.8, 3)
    for k in range(1, 4):
        P.line(cv, [(sx + k * d, sy), (sx + k * d, sy + side)], P.RULE, 0.4, 1.5)
        P.line(cv, [(sx, sy + k * d), (sx + side, sy + k * d)], P.RULE, 0.4, 1.5)
    for r in range(4):          # v52 (round 12, F-2): the 16 areas are numbered, as b and c name areas 7, 9, 11, 13, 14, 15
        for c in range(4):
            P.text(cv, sx + c * d + 0.8, sy + r * d + 1.5, str(4 * r + c + 1), size=5.0, color=P.MUTED, z=1.6)
    P.base_station(cv, sx + 0.5 * side, sy + 0.5 * side, 4.6, arcs=1, z=3)
    # v52: drone 4 stands at the trapped victim in area 15 (it stood in area 16, away from the victim it waits at)
    # and drone 5 is clear of the number of area 15 (it stays within the radio range of drone 3)
    pos = {1: (7.0, 27.0), 2: (9.0, 7.5), 3: (15.0, 34.5), 4: (34.6, 40.9), 5: (22.4, 37.4), 6: (33.0, 9.0), 7: (39.5, 27.0),
           8: (24.0, 46.6)}
    fx, fy = sx + pos[3][0], sy + pos[3][1]
    P.circle(cv, fx, fy, 12.0, fill=P.tint(P.RADIO, 0.93), edge=P.RADIO, lw=0.6, ls=(0, (2.2, 1.6)), z=1.2, alpha=0.85)
    for k in (1, 5):                                        # records merge with the two drones in range
        P.arrow(cv, [(fx, fy), (sx + pos[k][0], sy + pos[k][1])], color=P.RADIO, lw=0.7, head=2.6, both=True, z=3.5)
    for k, (dx, dy) in pos.items():
        P.drone(cv, sx + dx, sy + dy, 3.3, color=P.MOSAIC if k == 3 else P.DRONE, z=5)
        numbered(cv, sx + dx + 2.6, sy + dy - 2.3, k, col=P.MOSAIC if k == 3 else P.DRONE)
    P.circle(cv, fx, fy, 3.1, fill="none", edge=P.MOSAIC, lw=0.9, z=6)
    P.person(cv, fx + 3.6, fy + 3.4, 2.7, z=6)                                       # seen by drone 3 itself
    vx, vy = sx + 35.6, sy + 45.9
    P.person(cv, vx, vy, 2.7, z=6)                                                   # trapped: drone 4 waits alone
    P.circle(cv, vx, vy, 2.4, fill="none", edge=P.VICTIM, lw=0.6, z=5.5)
    P.arrow(cv, [(vx - 2.6, vy + 0.6), (sx + pos[8][0] + 2.6, sy + pos[8][1] + 0.4)], color=P.VICTIM, lw=0.75, head=2.8,
            ls=(0, (1.8, 1.3)), rad=0.0, z=6)
    ox, oy = sx + 5.5, sy + 44.0
    P.person(cv, ox, oy, 2.7, color=P.tint(P.VICTIM, 0.62), z=4)                      # a sighting 11 time steps old
    P.circle(cv, ox, oy, 2.4, fill="none", edge=P.tint(P.VICTIM, 0.62), lw=0.5, ls=(0, (1.2, 1.2)), z=4)


def block_a(cv, x0, w):
    P.box(cv, x0, 1.5, w, CH - 3.0, fill=P.BG_A, r=1.6)
    head(cv, x0, "a", "One moment in a district", "Eight drones search 16 areas as the fire advances.")
    sx, sy, side = x0 + 3.5, 13.0, 50.0
    scene(cv, sx, sy, side)
    y, lx, tx = 67.8, x0 + 5.6, x0 + 10.2
    P.drone(cv, lx, y, 2.8, color=P.MOSAIC)
    P.circle(cv, lx, y, 2.5, fill="none", edge=P.MOSAIC, lw=0.8, z=6)
    P.text(cv, tx, y, "drone 3, whose record is opened in b", size=BODY)
    y += 5.2
    P.circle(cv, lx, y, 2.1, fill=P.tint(P.RADIO, 0.93), edge=P.RADIO, lw=0.6, ls=(0, (2.2, 1.6)))
    P.text(cv, tx, y, "its radio range: drones 1 and 5 are within it", size=BODY)
    y += 5.2
    P.rect(cv, lx - 2.0, y - 2.0, 4.0, 4.0, fill=SEARCHED, edge=P.RULE, lw=0.4)
    P.text(cv, tx, y, "areas already searched", size=BODY)
    y += 5.2
    P.person(cv, lx, y, 2.7)
    P.text(cv, tx, y, "a victim that drone 3 has seen itself", size=BODY)
    y += 5.2
    P.person(cv, lx, y, 2.7)
    P.circle(cv, lx, y, 2.3, fill="none", edge=P.VICTIM, lw=0.6)
    P.text(cv, tx, y, "a trapped victim: drone 4 calls a second drone", size=BODY)
    y += 5.2
    P.person(cv, lx, y, 2.7, color=P.tint(P.VICTIM, 0.62))
    P.circle(cv, lx, y, 2.3, fill="none", edge=P.tint(P.VICTIM, 0.62), lw=0.5, ls=(0, (1.2, 1.2)))
    P.text(cv, tx, y, "a sighting by another drone, 11 time steps old", size=BODY)


def mini_map(cv, x, y, c):
    for i in range(4):
        for j in range(4):
            done = (i, j) in DONE
            P.rect(cv, x + i * c, y + j * c, c, c, fill=SEARCHED if done else "white", edge=P.RULE, lw=0.35, z=11)
            if done:
                P.tick(cv, x + (i + 0.5) * c, y + (j + 0.5) * c, r=0.62, color=P.MOSAIC, lw=0.6, z=12)


def block_b(cv, x0, w):
    P.box(cv, x0, 1.5, w, CH - 3.0, fill="#FAF5F7", r=1.6)
    head(cv, x0, "b", "What drone 3 knows: the record it carries",
         "Every drone keeps its own copy; no drone or base holds the only one.")
    cx, cy, cw, ch = x0 + 2.5, 13.0, w - 5.0, 64.0
    P.rrect(cv, cx, cy, cw, ch, 1.6, fill="white", edge=P.MOSAIC, lw=0.8, z=10)
    P.rrect(cv, cx + 0.3, cy + 0.3, cw - 0.6, 5.2, 1.3, fill=P.MOSAIC, z=10.1)
    P.text(cv, cx + 2.2, cy + 3.0, "Record of drone 3", size=5.8, color="white", bold=True, z=11)
    lx, tgx = cx + 2.2, cx + cw - 24.6

    y = cy + 9.2                                            # 1. the map of searched areas
    P.text(cv, lx, y, "Areas searched", size=5.4, bold=True, z=11)
    mini_map(cv, lx + 0.4, y + 2.6, 2.9)
    P.text(cv, lx + 14.6, y + 8.4, "a trace of finished work\nthat other drones read\nbefore they choose", size=BODY,
           color=P.MUTED, z=11, ls=1.2)
    tag(cv, tgx, y + 4.4, "ant", "Map of finished work", "ants and termites", ANT, z=12)      # v81: names of Fig. 1c
    P.line(cv, [(cx + 1.5, cy + 24.6), (cx + cw - 1.5, cy + 24.6)], P.RULE, 0.4, 11)

    y = cy + 28.0                                           # 2. sightings, with who saw them and when
    P.text(cv, lx, y, "Victims seen: by how many drones, and when", size=5.4, bold=True, z=11)
    rows = [("area 14", "2 drones", "1 time step ago", P.INK, P.VICTIM, False),
            ("area 15", "1 drone", "6 time steps ago", P.MUTED, P.tint(P.VICTIM, 0.35), False),
            ("area 13", "1 drone", "11 time steps ago", P.FAINT, P.tint(P.VICTIM, 0.62), True)]
    for k, (area, who, when, col, pc, old) in enumerate(rows):
        ry = y + 4.6 + 4.3 * k
        P.person(cv, lx + 1.2, ry, 2.5, color=pc, z=11)
        t = P.text(cv, lx + 3.6, ry, f"{area} · {who} · {when}", size=BODY, color=col, z=11)
        if old:
            bb = t.get_window_extent(cv.figure.canvas.get_renderer()).transformed(cv.transData.inverted())
            P.line(cv, [(bb.x0, ry), (bb.x1, ry)], P.FAINT, 0.5, 12)
    P.text(cv, lx + 3.6, y + 17.4, "no longer offered", size=NOTE, color=ANT, z=11, italic=True)
    tag(cv, tgx, y + 3.2, "bee", "First-hand reports", "honeybee scouts", BEEC, z=12)
    tag(cv, tgx, y + 11.6, "ant", "Old reports fade", "ant trails", ANT, z=12)
    P.line(cv, [(cx + 1.5, cy + 48.4), (cx + cw - 1.5, cy + 48.4)], P.RULE, 0.4, 11)

    y = cy + 51.8                                           # 3. what each drone is doing
    P.text(cv, lx, y, "What each drone is doing", size=5.4, bold=True, z=11)
    for k, (n, what) in enumerate(((1, "searching area 9"), (4, "at a trapped victim, alone"))):
        ry = y + 4.2 + 4.0 * k
        P.drone(cv, lx + 1.3, ry, 2.5, z=11)
        P.text(cv, lx + 3.6, ry, f"drone {n} · {what}", size=BODY, color=P.INK if k else P.MUTED, z=11)
    tag(cv, tgx, y + 2.8, "wolf", "Calls to partners", "wolves, large prey", WOLF, z=12)

    y = cy + ch + 2.4                                       # below the card: records merge within radio range
    P.record_card(cv, x0 + 7.5, y + 8.2, 7.4, 9.2, col=P.MOSAIC, rows=3, z=5)
    P.record_card(cv, x0 + 22.5, y + 8.2, 7.4, 9.2, col=P.MOSAIC_NB, rows=3, z=5)
    P.arrow(cv, [(x0 + 11.9, y + 8.2), (x0 + 18.1, y + 8.2)], color=P.RADIO, lw=0.8, head=3.0, both=True, z=6)
    P.text(cv, x0 + 7.5, y + 1.6, "drone 3", size=NOTE, color=P.MUTED, ha="center")
    P.text(cv, x0 + 22.5, y + 1.6, "drone 5", size=NOTE, color=P.MUTED, ha="center")
    P.text(cv, x0 + 28.6, y + 3.2, "At every time step, records merge\nwithin radio range; the newer report is kept.", size=BODY,
           ls=1.2)
    tag(cv, x0 + 28.6, y + 8.4, "bird", "News via neighbours", "starlings track six or seven neighbours", BIRD)


def block_c(cv, x0, w):
    P.box(cv, x0, 1.5, w, CH - 3.0, fill=P.BG_C, r=1.6)
    head(cv, x0, "c", "Who decides the next task", "The drone's own model, from what its record offers.")
    hl = "bg:" + P.tint(P.MOSAIC, 0.86)
    lines = ["Your options:", "1  search area 7", [("2  help at the victim, area 15", hl)], "3  search area 11",
             "Reply with one number."]
    h = P.trace(cv, x0 + 2.5, 13.0, w - 5.0, "What drone 3's model reads (schematic)", lines, size=5.0, head_size=5.2)
    y = 13.0 + h
    ax_, ay_ = x0 + 9.0, y + 6.6
    P.arrow(cv, [(ax_, y + 0.6), (ax_, ay_ - 3.6)], color=P.MUTED, lw=0.7, head=2.8)
    P.agent(cv, ax_, ay_, 4.6, edge=P.MOSAIC, accent=P.MOSAIC, z=6)
    P.text(cv, ax_ + 4.6, ay_ - 1.3, "drone 3's language model", size=BODY)
    P.text(cv, ax_ + 4.6, ay_ + 2.0, "replies “2” and joins drone 4", size=BODY, color=P.MOSAIC_TXT, bold=True)

    y0 = ay_ + 6.8
    P.line(cv, [(x0 + 2.5, y0), (x0 + w - 2.5, y0)], P.RULE, 0.5, 2)
    P.text(cv, x0 + 2.5, y0 + 3.6, "Where a coordinator is available", size=5.8, bold=True)
    P.text(cv, x0 + 2.5, y0 + 8.6, "the team starts under it, and follows it\nonly while it serves the drones promptly", size=BODY,
           color=P.MUTED, ls=1.2)
    yc = y0 + 16.4
    P.agent(cv, x0 + 6.0, yc, 4.6, edge=P.COORD, accent=P.COORD, z=6)
    P.arrow(cv, [(x0 + 9.6, yc), (x0 + 16.4, yc)], color=P.COORD, lw=0.8, head=3.0)
    P.text(cv, x0 + 13.0, yc - 2.2, "orders", size=NOTE, color=P.COORD, ha="center")
    P.drone(cv, x0 + 19.2, yc, 3.3)
    tag(cv, x0 + 23.0, yc - 2.9, "bee", "Drop a slow coordinator", "honeybee foragers", BEEC)
    sig = ["9 or more idle drones await orders", "half of the orders in a reply cannot be used",
           "no word from the base for 6 time steps"]
    ys = yc + 6.6
    P.text(cv, x0 + 2.5, ys - 1.7, "any one of these signals:", size=BODY, color=P.MUTED)      # v52: one is enough
    for k, s in enumerate(sig):
        ry = ys + 5.1 * k
        P.rrect(cv, x0 + 2.5, ry, w - 5.0, 4.4, 1.0, fill="white", edge=P.tint(P.COORD, 0.45), lw=0.5, z=3)
        P.circle(cv, x0 + 5.2, ry + 2.2, 0.75, fill=P.COORD, z=4)
        P.text(cv, x0 + 7.4, ry + 2.25, s, size=BODY, z=5)
    ye = ys + 5.1 * 3 + 0.1
    P.arrow(cv, [(x0 + w / 2, ye - 0.6), (x0 + w / 2, ye + 2.6)], color=P.MOSAIC, lw=0.8, head=3.0)
    P.pill(cv, x0 + w / 2, ye + 5.6, "the drones decide for themselves", color=P.MOSAIC, size=5.2, ha="center")


def switch_key(L, x, y, pitch=3.2):
    """the key of panel e (the right half of the key row of scripts/nature_v49_fig3.py); round 41 (second pass): the
    two rows pitch mm apart (3.2 before)"""
    from matplotlib.patches import Rectangle
    ax = L.ax(x, y, 62.0, 6.4)
    ax.set_xlim(0, 62.0)
    ax.set_ylim(6.4, 0)
    ax.axis("off")
    r1, r2, B = 1.4, 1.4 + pitch, F3.BODY
    ax.text(0, r1, "Gemini 2.5 Flash-Lite:", fontsize=B, va="center", ha="left", color=F3.INK2)
    ax.add_patch(Rectangle((23.0, r1 - 0.9), 3.4, 1.8, fc=ns.tint(F3.MAG, 0.24), ec=F3.MAG, lw=0.6))
    ax.text(27.4, r1, "mean", fontsize=B, va="center", ha="left", color=F3.INK)
    # round 41: "one seed" moved in from 50.5 mm, so that the key ends under e (it stood under f's plots)
    ax.plot([R41["e_seed_x"]], [r1], "o", ms=2.2, mfc="white", mec=F3.INK2, mew=0.4)
    ax.text(R41["e_seed_x"] + 1.6, r1, "one seed", fontsize=B, va="center", ha="left", color=F3.INK)
    ax.text(0, r2, "Gemini 3.1 Flash-Lite:", fontsize=B, va="center", ha="left", color=F3.INK2)
    ax.plot([23.0, 26.4], [r2, r2], color=GAIN2, lw=1.3, solid_capstyle="butt")
    ax.text(27.4, r2, "mean", fontsize=B, va="center", ha="left", color=F3.INK)


# round 41: the layout of the second row (mm). Before: d's plot at 16.0 and 33.0 wide, e at 80, f at 143 with plots at
# 156.0, 18.6 wide, from Y + 4.6 over 37.4 mm (key included).
# Round 41, second pass (the author: "the layout can be optimized further so that it is aligned and looks nicer"): one
# top (Y + top) for d and e's upper plot and one x-axis baseline (Y + base) for d, e's lower plot and f's lower plot
# (first pass: d from Y + 9.0 to 42.0, e's plots ended at Y + 37.5, f's at Y + 45.2); d's two long end labels on two
# lines and 3.0 mm apart (2.7); e and f placed so that the gaps between the panels are even (d's labels to e's y labels
# and e's plots to f's y labels 8.5 mm; each title 3.8 mm from the next letter); the rows of f's key 2.5 mm apart (2.0)
# and of e's key 2.5 mm apart (3.2), e's key as low as before; the y labels of e's and of f's two plots aligned.
R41 = dict(top=8.0, base=40.2,
           d_x=13.3, d_w=31.7, d_pitch=3.0,
           e_x=67.5, e_heights=(20.5, 3.5, 8.2), e_seed_x=36.6, e_key_y=47.4, e_key_pitch=2.5,
           f_x=132.0, f_plot_x=141.4, f_w=34.0, f_plot_y=14.2, f_key_y=3.15, f_key_pitch=2.5, f_gap=2.0,
           f_top_share=0.46)

GAIN2 = "#4d4d4d"       # v52: the second model's mean in e (it was the dark red that stands for NatureSwarm in d and f)


# ----------------------------------------------------------------------------- round 34: d and e from X-2
# The mock referees of v78 asked for the default NatureSwarm in every main figure. Panels d and e drew the switch of
# mosaic-adapt-v1 (network-wide sharing without fading in teams of eight or fewer) on the seeds of P-adaptive-mosaic.
# They now draw the registered X-2 (experiments/r14/x2/episodes; Gemini 2.5 Flash-Lite and Gemini 3.1 Flash-Lite): the
# default NatureSwarm (`frozen`, mosaic-11101-con-f10) and the same with a coordinator (`frozen-coord`, the switch of
# Methods M2), against the coordinator and response-threshold drones. With 16 or more drones every drone starts idle and
# the base announces the switch at time step 0 (nine or more idle drones), so the design with a coordinator runs
# exactly as the one without; X-2 ran it at 8 drones only (registration, section on what a variant reduces to).
X2 = ns.ROOT / "experiments/r14/x2/episodes"
X2_MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]


def _x2(part, cell, arm, model):
    import json
    from glob import glob
    return {int(Path(q).stem[1:]): json.loads(Path(q).read_text())
            for q in glob(str(X2 / part / model / cell / arm / "s*.json"))}


def x2_scale():
    """{series: {N: % rescued}}, mean of both worlds, both models and ten seeds (20 or 40 episodes per point)"""
    out = {"hierarchy": {}, "threshold2-v2": {}, "frozen": {}, "frozen-coord": {}}
    for n in (8, 16, 32, 128):
        for arm in out:
            src = arm
            if arm == "frozen-coord" and n > 8:
                src = "frozen"                     # identical by construction (see above)
            v = [100 * r["score"] for m in X2_MODELS for w in ("simple", "complex")
                 for r in _x2("span", f"{w}-{n}", src, m).values()]
            if v:
                assert len(v) == 40, (arm, n, len(v))
                out[arm][n] = float(np.mean(v))
    return out


def x2_switch():
    """sw for F3.adaptive_panel_v25 from X-2's four 8-drone missions (seeds 142110 to 142121): per-seed gains of NatureSwarm
    with a coordinator over the coordinator (Gemini 2.5 Flash-Lite), its mean, the mean of Gemini 3.1 Flash-Lite, the
    share of drones that switched (Gemini 2.5 Flash-Lite); and the gain of both models when the base fell silent or radios
    lost range"""
    sw, both = {}, []
    for k in ("rescue-clustered", "rescue-misinfo", "rescue-basefail", "rescue-blackout"):
        g = {}
        sh = []
        for m in X2_MODELS:
            fc, hi = _x2("std", k, "frozen-coord", m), _x2("std", k, "hierarchy", m)
            assert sorted(fc) == sorted(hi) and len(fc) == 12, (k, m, len(fc), len(hi))
            g[m] = [100 * (fc[s]["score"] - hi[s]["score"]) for s in sorted(fc)]
            if m == X2_MODELS[0]:
                sh = [100 * fc[s]["router"]["drones_switched"] / fc[s]["n"] for s in sorted(fc)]
            if k in ("rescue-basefail", "rescue-blackout"):
                both += g[m]
        sw[k] = dict(gains=g[X2_MODELS[0]], gain=float(np.mean(g[X2_MODELS[0]])), gain2=float(np.mean(g[X2_MODELS[1]])),
                     share=float(np.mean(sh)), both=float(np.mean(g[X2_MODELS[0]] + g[X2_MODELS[1]])))
    return sw, float(np.mean(both))


def stages_x2(ax, S, pitch=None):
    """d: the four designs against team size (X-2); round 41 (second pass): pitch, the end labels' line pitch in mm
    (8.3 points of the axis before, 2.7 mm on the 33 mm plot)"""
    VIOLET, TEAL, MAG, DARK, INK2, INK3 = F2.VIOLET, F2.TEAL, F2.MAG, F2.DARK, F2.INK2, F2.INK3
    ax.set_xscale("log", base=2)
    xy = lambda k: (sorted(S[k]), [S[k][n] for n in sorted(S[k])])  # noqa: E731
    ax.plot(*xy("frozen-coord"), color=MAG, lw=5.2, alpha=0.26, solid_capstyle="round", solid_joinstyle="round", zorder=2)
    ax.plot(*xy("hierarchy"), color=VIOLET, lw=0.9, marker="o", ms=2.4, mec="white", mew=0.4, zorder=3)
    ax.plot(*xy("threshold2-v2"), color=TEAL, lw=0.9, marker="^", ms=2.6, mec="white", mew=0.4, zorder=3)
    ax.plot(*xy("frozen"), color=DARK, lw=1.1, marker="D", ms=2.4, mec=DARK, mew=0.6, zorder=6)
    ns.log2_axis(ax, [8, 16, 32, 64, 128], lim=(6.6, 150))
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.text(7.2, 8.0, "Gemini 2.5 and 3.1 Flash-Lite, new seeds", fontsize=F2.BODY, color=INK2, va="top", ha="left")
    ax.set_xlabel("Team size (drones)")
    ax.set_ylabel("Victims rescued (%)")
    a, c = S["frozen-coord"][128], S["hierarchy"][128]
    ax.annotate("", (113, a - 1.8), (113, c + 1.8), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.6,
                                                                  mutation_scale=6, shrinkA=0, shrinkB=0), zorder=7)
    ax.text(109, 24.0, F2.sgn(a - c) + " points over the\ncoordinator at 128 drones", fontsize=F2.BODY, ha="right",
            va="center", color=INK2, linespacing=1.1)
    ends = [(S["frozen-coord"][128] + 0.6, "NatureSwarm with a coordinator"), (S["frozen"][128], "NatureSwarm"),
            (S["threshold2-v2"][128], "Response-threshold drones"), (S["hierarchy"][128], "Coordinator")]
    if pitch is None:
        ns.end_labels(ax, 131, ends, 143, 8.3, lo=38, hi=99, size=F2.BODY)
    else:       # round 41 (second pass): the long labels on two lines (same words), NatureSwarm's level with its line
        ends[0] = (ends[0][0], "NatureSwarm with\na coordinator")
        ends[2] = (ends[2][0], "Response-threshold\ndrones")
        gap = 100.0 * pitch / (ax.get_position().height * ax.figure.get_figheight() * 25.4)    # mm to axis points
        ns.end_labels(ax, 131, ends, 143, gap, lo=38, hi=S["frozen"][128] + 1.5 * gap, size=F2.BODY)
    return round(a - c, 1)


def align_ylabels(fig, axes):
    """round 41 (second pass): the y labels of plots stacked in one panel end at one x (the leftmost of their right
    edges). fig.align_ylabels does nothing for axes placed by position (no gridspec), as here."""
    fig.canvas.draw()
    R = fig.canvas.get_renderer()
    x1 = min(a.yaxis.label.get_window_extent(R).x1 for a in axes)
    for a in axes:
        a.yaxis.set_label_coords(a.transAxes.inverted().transform((x1, 0.0))[0], 0.5)


def build(outdir=None):
    F2.NSW_V52 = True
    F3.GAIN2_COL = GAIN2
    ns.apply()
    plt.rcParams.update({"xtick.labelsize": F2.BODY, "ytick.labelsize": F2.BODY, "legend.fontsize": F2.BODY,
                         "axes.labelsize": F2.BODY})
    load_icons()
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))
    L = P.Layout(fig, W, H)
    cv = L.canvas(0.0, 0.0, W, W * CH / CW, w_mm=CW, h_mm=CH)
    fig.canvas.draw()
    block_a(cv, 1.5, 57.5)
    block_b(cv, 60.5, 67.0)
    block_c(cv, 129.0, 52.5)

    # ---- the row of results
    Y = W * CH / CW + 2.0
    F2.letter(L, 1, Y, "d")
    F2.title(L, 5, Y + 0.2, "Adaptive Mosaic tracked the better design")
    S2 = x2_scale()
    T, BASE = R41["top"], R41["base"]                       # round 41 (second pass): one top, one x-axis baseline
    # round 41: was (16.0, Y + 9.0, 33.0, 33.0); second pass: from the common top to the common baseline
    d128 = stages_x2(L.ax(R41["d_x"], Y + T, R41["d_w"], BASE - T), S2, pitch=R41["d_pitch"])
    sw, gain = x2_switch()
    XE, XF = R41["e_x"], R41["f_x"]                         # round 41: e was at 80 mm, f at 143 mm
    F3.letter(L, XE, Y, "e")
    F3.title(L, XE + 4, Y + 0.2, "Mosaic left the coordinator when contact was lost")
    n0 = len(fig.axes)
    hg, gp, hs = R41["e_heights"]                           # round 41 (second pass): T to BASE (Y + 9.0 to 37.5 before)
    assert abs(hg + gp + hs - (BASE - T)) < 1e-9, R41
    F3.adaptive_panel_v25(fig, L, sw, gain, XE, Y + T - 1.0, 62.0, heights=R41["e_heights"])
    e_axes = fig.axes[n0:]
    switch_key(L, XE + 14.0, Y + R41["e_key_y"], pitch=R41["e_key_pitch"])     # round 41: was at Y + 46.8
    F2.letter(L, XF, Y, "f")
    F2.title(L, XF + 4, Y + 0.2, "Up to 1,024 drones")
    # round 41: plots R41["f_w"] mm wide (18.6 before) over the whole height below the key, the key in four rows at the
    # panel letter (was five rows inside the 37.4 mm, above plots 12.0 and 11.4 mm tall); second pass: the plots end at
    # the common baseline
    n0 = len(fig.axes)
    F2.to_1024(fig, L, R41["f_plot_x"], Y + R41["f_plot_y"], R41["f_w"], BASE - R41["f_plot_y"],
               key=(XF, Y + R41["f_key_y"], 180.0 - XF), top_share=R41["f_top_share"], gap=R41["f_gap"],
               key_pitch=R41["f_key_pitch"])
    f_axes = [a for a in fig.axes[n0:] if a.axison]

    # ---- v58: the third row, PandemicEnv (scripts/nmi_fig2_row3.py)
    import nmi_fig2_row3 as R3
    Y3 = Y + 53.5
    F2.letter(L, 1, Y3, "g")
    F2.title(L, 5, Y3 + 0.2, "PandemicEnv: one day, 256 counties around Dallas")
    cv3 = L.canvas(0.0, Y3 + 3.5, W, 32.0)
    mp = R3.county_map(cv3, 4.0, 0.5, 38.0, 31.0)
    R3.map_key(cv3, 46.0, 6.0)
    F2.letter(L, 80, Y3, "h")
    F2.title(L, 84, Y3 + 0.2, "NatureSwarm averted more of the variant and of all infections")
    pe = R3.pandemic_both(fig, L, 94.0, Y3 + 6.5, 58.0, 20.0)      # round 28 (LG-5): variant and all infections
    print("g", mp, "h", pe)
    ns.polish(fig)
    for axes in (e_axes, f_axes):        # round 41 (second pass): after polish, which moves the spines outward
        align_ylabels(fig, axes)
    probs = ns.lint(fig, max_h=190 * ns.MM, max_w=180.5 * ns.MM)
    assert not probs or os.environ.get("FIG_DRAFT"), probs
    ns.save(fig, "nat_v44_fig_natureswarm", outdir=outdir, tight=False)
    print("row of results from", round(Y, 1), "mm; gain (both models, silent base and radio loss)", round(gain, 1))
    print("d (X-2):", {k: {n: round(v, 1) for n, v in s.items()} for k, s in S2.items()}, "d at 128:", d128)
    print("e (X-2):", {k: {q: (round(v, 1) if not isinstance(v, list) else len(v)) for q, v in d.items()} for k, d in sw.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    build(a.outdir)
