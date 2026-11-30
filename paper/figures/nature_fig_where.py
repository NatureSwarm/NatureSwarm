"""Fig. 4 of the Nature draft: where local rules should lose.

Local rules lose when the work is coupled, but only to a centre that can read; on a language task the same reading limit
appears. Two pre-registered studies, every plotted value parsed from experiments/RESULTS_NC.md:
  "## Coupled districts: where local rules should lose"    b, c (64 drones, both worlds; 32-drone crossovers)
  "## A text-based team task without generator cues"        e, f (accuracy, prompt tokens, reading failures, T1-T4)
In e the one-call coordinator (it reads every document in one call) is drawn as the bold mean of the three inexpensive
models (the accuracy table's 'mean of the three cheap models' row; RESULTS gives no per-size interval for that mean, so
it has no band), with each model's line thin beneath it.
The two schematics are drawn from the code and stored episodes, never typed: a, victims per district at c = 0 and
c = 0.75 and the donor-to-hotspot moves, from the greedy planner's stored episodes (result['coupled']); d, the ring and
where one case's documents sit, from the task generator (textenv/cases.py), as in scripts/nature_fig_text.py.
v7 redesign: a and d are drawn with Fig. 1's icons (scripts/nature_picto.py: base stations, drones, victims; agents as
chips, case documents) on pastel boxes; d adds a real excerpt of two of the case's documents, read from the same
generator call; Mosaic's rows in c are flagged in the Mosaic colours; neighbour exchange in e is no longer drawn in a
Mosaic colour (it is not Mosaic).
Style: scripts/nature_style.py.

  python3 scripts/nature_fig_where.py [--results path] [--out name] [--outdir dir]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(package_root()))
import nature_style as ns
import matplotlib.patheffects as pe  # noqa: E402
import nature_picto as P  # noqa: E402
import nature_typeset as nt  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CPL = "## Coupled districts: where local rules should lose"
TXT = "## A text-based team task without generator cues"  # the pre-registered clean replication
CS = [0.0, 0.25, 0.5, 0.75]
TSIZES = [4, 8, 16, 32, 64]
EP = ns.ROOT / "experiments/nc/coupled/episodes/rescue/planner"
LIGHT = "#b3b3b3"


def section(res, head):
    i = res.index(head)
    j = res.find("\n## ", i + 5)
    return res[i:j if j > 0 else None]


def sub(text, head, until="\n### "):
    i = text.index(head)
    j = text.find(until, i + len(head))
    return text[i:j if j > 0 else None]


def rows(text):
    for line in text.splitlines():
        if line.startswith("|") and not line.startswith("|---"):
            yield [c.strip() for c in line.strip().strip("|").split("|")]


def num(s):
    m = re.match(r"[+-]?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(m.group()) if m else None


def ci(s):
    m = re.match(r"([+-]?[\d.]+) \[([+-]?[\d.]+), ([+-]?[\d.]+)\]", s)
    return tuple(float(x) for x in m.groups()) if m else None


def sg(v, d=1):
    """signed number with a true minus sign"""
    return f"{v:+.{d}f}".replace("-", "−")


def parse(res):
    D = {}
    C = section(res, CPL)
    for r in rows(sub(C, "### Pre-registered primary tests")):
        if r[0] in ("K1", "K2", "K3", "K4"):
            D[r[0]] = (ci(r[3]), r[-1])
    part = sub(C, "### Fraction rescued by coupling, arm, size and world")
    both = part[part.index("**64 drones, both worlds"):]
    both = both[:both.index("By model")]
    D["lev"] = {r[0]: [ci(x)[0] for x in r[1:5]] for r in rows(both) if len(r) == 5 and r[0] != "arm"}
    D["adv"] = {}
    adv = part[part.index("Local advantage at 64 drones, both worlds"):] if "Local advantage" in part else \
        C[C.index("Local advantage at 64 drones, both worlds"):]
    adv = adv[:adv.index("\n### ")]
    for r in rows(adv):
        if len(r) == 6 and r[0] != "difference":
            D["adv"][r[0]] = [ci(x) for x in r[1:5]]
    D["cross"] = {}
    for r in rows(sub(C, "### Crossovers")):
        if len(r) == 9 and r[0] in ("32", "64") and r[1] == "both":
            D["cross"][(int(r[0]), r[2])] = r[7]
    assert all(D["cross"].get((32, f"best local design minus {k}")) == "none up to 0.75"
               for k in ("raw-report coordinator", "state-table coordinator")), "panel b: the best local design no " \
        "longer stays ahead of both inexpensive coordinators with 32 drones"
    arg = sub(C, "### Gemini 4 Argon coordinator under coupling")
    D["argon"] = {}
    for r in rows(arg):
        if len(r) == 10 and r[0] in ("simple", "complex"):
            D["argon"][(r[0], float(r[1]))] = {"argon": num(r[3]), "best": num(r[6]), "plan": num(r[7])}
    m = re.search(r"minus the cheap best local design ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]",
                  sub(C, "### Summary"))
    D["argon_best75"] = tuple(float(x) for x in m.groups())
    CT = "## The coordinator with a planner tool in coupled districts"
    if CT in res:
        S = section(res, CT)
        both = S[S.index("**Both worlds (mean of the two worlds)"):]
        both = both[:both.index("By model")]
        for r in rows(both):
            if r[0] == "tool-using coordinator":
                D["lev"]["tool-using coordinator"] = [ci(x)[0] for x in r[1:5]]
        tests = {r[0]: ci(r[3]) for r in rows(S) if len(r) > 3 and ci(r[3])}
        D["tool_minus_local"] = [tests["SQ3-LOCAL-c0"], tests["SQ3-LOCAL-c25"], tests["SQ3-LOCAL-c50"], tests["Q1"]]
    T = section(res, TXT)
    for r in rows(sub(T, "### Pre-registered primary tests")):
        if r[0] in ("T1", "T2", "T3", "T4"):
            D[r[0]] = (ci(r[3]), r[-1])
    D["acc"] = {}
    for r in rows(sub(T, "### Accuracy by design and team size")):
        if len(r) == 8 and r[0] != "design":
            D["acc"][(r[0], r[1])] = [num(x) if x != "-" else None for x in r[2:7]]
    D["tok"] = {}
    for r in rows(sub(T, "### Coordinator accuracy and prompt length")):
        if len(r) == 4 and r[0] != "model":
            D["tok"][(r[0], int(r[1]))] = num(r[2])
    rf = sub(T, "### Reading failures")
    D["fail"] = {}
    for r in rows(rf.split("Coordinator reading failure by model")[1]):
        if len(r) == 6 and r[0] != "model":
            D["fail"][("coordinator", r[0])] = [num(x) for x in r[1:6]]
    for r in rows(rf.split("Coordinator reading failure by model")[0]):
        if len(r) == 7 and r[1] == "mean of the three cheap models" and r[0] != "coordinator":
            D["fail"][(r[0], "mean")] = [num(x.split("/")[1].strip()) if "/" in x and x.split("/")[1].strip() != "-" else None
                                         for x in r[2:7]]
    return D


# ----------------------------------------------------------------------------- a: the coupling, from stored episodes
def coupling_log(world="simple"):
    c0 = json.loads((EP / f"{world}-c0-64/centre-greedy/s0.json").read_text())["result"]["coupled"]
    c75 = json.loads((EP / f"{world}-c75-64/centre-greedy/s0.json").read_text())["result"]["coupled"]
    v0 = {d[0]: d[1] for d in c0["districts"]}
    v75 = {d[0]: d[1] for d in c75["districts"]}
    pairs = sorted({(m[1], m[2]) for m in c75["moved"]})
    return v0, v75, set(c75["hotspots"]), pairs


def panel_a(L, x, y, w, h):
    """a: the coupled world with Fig. 1's icons: 4 x 2 districts of eight drones, hotspots shaded, victims moved from
    donor districts to hotspots; victims per district at c = 0 and c = 0.75 (stored greedy-planner episodes).
    Check round 1: the two states are two maps, one above the other (c = 0, then c = 0.75 with the moves), instead of
    one map with "18→4" in every district; the panel now fills the column down to b's axis"""
    v0, v75, hot, pairs = coupling_log()
    L.bg(x, y, w, h, fill=P.BG_A)
    cv = L.canvas(x, y, w, h)
    cols, dsz, X0 = 4, 10.6, 1.8
    HOT = "#FBE0D3"

    def world(Y0, vals, moves, title):
        P.text(cv, X0, Y0 - 2.0, title, 5.6, P.INK, va="center")
        pos = {k: (X0 + (k % cols) * dsz, Y0 + (1 - k // cols) * dsz) for k in vals}
        for k, (cx, cy) in pos.items():
            P.rect(cv, cx, cy, dsz, dsz, fill=HOT if k in hot else "white", edge=P.FAINT, lw=0.45, z=1)
            P.base_station(cv, cx + 0.42 * dsz, cy + 0.62 * dsz, 3.0, arcs=1, z=3)
            if not moves:        # check round 2 (lighter): drones and victims drawn once, in the c = 0 map; the
                P.drone(cv, cx + 0.8 * dsz, cy + 0.22 * dsz, 1.6, z=4)          # c = 0.75 map keeps the bases,
                P.person(cv, cx + 0.16 * dsz, cy + 0.2 * dsz, 1.6, z=4)        # the counts and the moves
            P.text(cv, cx + dsz - 0.6, cy + dsz - 0.6, f"{vals[k]}", 5.1, P.INK, ha="right", va="bottom",
                   bold=moves and k in hot, z=6)
        if moves:
            for d, hh in pairs:
                (dx, dy), (hx, hy) = pos[d], pos[hh]
                # check round 2: each arrow leaves the donor's base station and stops short of the hotspot's,
                # instead of starting and ending on the mast icons
                a = (dx + 0.42 * dsz, dy + 0.55 * dsz)
                b = (hx + 0.42 * dsz, hy + 0.55 * dsz)
                # a diagonal move from the right bows the other way, clear of the hotspot's count in its corner
                diag = dx > hx and dy != hy
                rad = -0.25 if diag else 0.25
                if diag:                 # and ends beside, not on, the head of the move from below
                    b = (hx + 0.52 * dsz, hy + 0.42 * dsz)
                import matplotlib.patches as mpatches
                cv.add_patch(mpatches.FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=2.6, color=P.VICTIM,
                                                      lw=0.6, zorder=7, shrinkA=7.5, shrinkB=9.5,
                                                      connectionstyle=f"arc3,rad={rad}", joinstyle="miter",
                                                      capstyle="butt"))
    # v36 model check: the icons are named (they were explained only by Fig. 1)
    world(6.4, v0, False, "c = 0 (icons: base station, drones, victims)")
    world(33.8, v75, True, "c = 0.75")
    yy = 33.8 + 2 * dsz + 2.2
    P.rect(cv, X0, yy + 0.2, 2.6, 2.0, fill=HOT, edge=P.FAINT, lw=0.4)
    P.text(cv, X0 + 3.4, yy + 1.2, "hotspot", 5.1, va="center")
    P.line(cv, [(X0 + 15.0, yy + 1.2), (X0 + 18.5, yy + 1.2)], P.VICTIM, 0.7)
    P.text(cv, X0 + 19.3, yy + 1.2, "victims moved", 5.1, va="center")

    # numbers, victims per district (simple world, 64 drones); the legend says so


# ----------------------------------------------------------------------------- b: centre minus best local design
def panel_b(ax, D, xlabel="Coupling c (share of each donor district's victims moved)"):
    ax.axhspan(0, 30, color=ns.TINT["centre"], lw=0, zorder=0)
    ax.axhspan(-50, 0, color=ns.TINT["local"], lw=0, zorder=0)
    ax.axhline(0, color=ns.INK2, lw=0.6, zorder=1)
    lines = [("best local design minus raw-report coordinator", "Raw-report coordinator",
              ns.MODEL_RAMP["Gemini 2.5 Flash-Lite"], "o", "-", True),
             ("best local design minus state-table coordinator", "State-table coordinator", "#9a9a9a", "o",
              (0, (3, 1.6)), False),
             ("best local design minus greedy planner", "Greedy planner (no model)", ns.COL["greedy planner"], "X",
              (0, (3, 1.6)), True)]
    ends = []
    seg = {}                       # v21: line values, so two labels can point where their lines separate
    for key, lab, c, mk, ls, filled in lines:
        v = D["adv"][key]
        ys = [-100 * x[0] for x in v]
        lo = [-100 * x[2] for x in v]
        hi = [-100 * x[1] for x in v]
        ax.fill_between(CS, lo, hi, color=c, alpha=0.12, lw=0, zorder=2)
        ax.plot(CS, ys, color=c, lw=1.0, ls=ls, zorder=3)
        ax.plot(CS, ys, lw=0, marker=mk, ms=3.2, color=c, mfc=c if filled else "white", mec=c, mew=0.7, zorder=4)
        ends.append((ys[-1], lab))
        seg[lab] = ys
    if "tool_minus_local" in D:
        c = ns.COL["tool-using coordinator"]
        v = D["tool_minus_local"]
        ys = [100 * x[0] for x in v]
        ax.fill_between(CS, [100 * x[1] for x in v], [100 * x[2] for x in v], color=c, alpha=0.12, lw=0, zorder=2)
        ax.plot(CS, ys, color=c, lw=1.1, zorder=3)
        ax.plot(CS, ys, lw=0, marker="P", ms=3.6, color=c, zorder=4)
        ends.append((ys[-1], "Coordinator, planner tool"))
        seg["Coordinator, planner tool"] = ys
    # Gemini 4 Argon: c = 0 (stored) and c = 0.75, minus the cheap best local design, both worlds
    A = D["argon"]
    a0 = 100 * np.mean([A[(w, 0.0)]["argon"] - A[(w, 0.0)]["best"] for w in ("simple", "complex")])
    a75 = D["argon_best75"]
    c = ns.MODEL_RAMP["Gemini 4 Argon"]
    ax.plot([0, 0.75], [a0, 100 * a75[0]], color=c, lw=1.0, ls=(0, (1, 1.4)), zorder=3)
    ax.plot([0.75, 0.75], [100 * a75[1], 100 * a75[2]], color=c, lw=0.7, zorder=3)
    ax.plot([0, 0.75], [a0, 100 * a75[0]], lw=0, marker="*", ms=5.4, color=c, zorder=5)
    ends.append((100 * a75[0], "Coordinator, Gemini 4 Argon"))
    ys = ns.spread([y for y, _ in ends], 5.6, hi=21)      # v35b: 4.2 to 5.6 apart, so the top keylines do not cross
    XS = 0.6                       # v21: the greedy planner's and the tool-user's ends coincide at c = 0.75, so
    for (y, lab), yl in zip(ends, ys):         # the tool-user's keyline goes to its own line where the two separate
        if lab == "Coordinator, planner tool":
            v = seg[lab]
            ns.label(ax, (XS, v[2] + (v[3] - v[2]) * (XS - 0.5) / 0.25), lab, xytext=(0.83, yl), size=5.6)
        else:
            ns.label(ax, (0.75, y), lab, xytext=(0.83, yl), size=5.6)
    ax.set_xlim(-0.05, 0.78)
    ax.set_ylim(-48, 22)           # v21: room under the bands for the K1 box
    ax.set_xticks(CS)
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75"])
    ax.set_yticks([-40, -30, -20, -10, 0, 10, 20])
    ax.set_yticklabels(["−40", "−30", "−20", "−10", "0", "+10", "+20"])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Central minus district-local design (points)")
    from matplotlib.transforms import blended_transform_factory
    bt = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(0.02, 19.5, "Central design ahead", transform=bt, ha="left", va="top", fontsize=6.2, fontweight="bold")
    ax.text(0.98, -1.8, "Local rules ahead", transform=bt, ha="right", va="top", fontsize=6.2, fontweight="bold")
    # the absence of a crossover against the inexpensive centres, and the 32-drone crossover of threshold drones
    raw = D["adv"]["best local design minus raw-report coordinator"]
    # v22: one line in the box; the slope, the greedy planner's K2 lead and the 32-drone threshold crossover moved to
    # the legend (paper_nature/notes/figure_review_v22/moved_text.md). The values are still checked here.
    # v28: a plain direct label under the lines instead of a boxed callout with an arrow
    ax.text(0.75, -100 * raw[3][0] - 17.0, "no crossover up to c = 0.75", ha="right", va="top", fontsize=5.4,
            color=ns.INK2)
    cr = [D["cross"].get((32, f"threshold drones minus {k}")) for k in ("raw-report coordinator",
                                                                       "state-table coordinator")]
    cs = [re.match(r"c\* = ([\d.]+)", x).group(1) for x in cr if x and x.startswith("c*")]
    assert len(cs) == 2, cr                              # threshold drones crossed both inexpensive coordinators


# ----------------------------------------------------------------------------- c: coupling-by-design heatmap
HEAT = [("threshold drones", "Response threshold"), ("district-bound planner", "District-bound planner"),
        ("Mosaic, neighbour-only relay", "Mosaic, neighbour-only"), ("best local design", "Better district-local"),
        ("greedy planner", "Greedy planner"), ("tool-using coordinator", "Coordinator, planner tool"),
        ("Mosaic, whole-network relay", "Mosaic, whole network"),
        ("state-table coordinator", "State-table coordinator"), ("raw-report coordinator", "Raw-report coordinator"),
        ("argon", "Coordinator, Gemini 4 Argon")]


def panel_c(ax, D):
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    M, A = [], []
    for key, _ in HEAT:
        if key == "argon":
            v = [np.mean([D["argon"][(w, c)]["argon"] for w in ("simple", "complex")]) if (("simple", c) in D["argon"])
                 else np.nan for c in CS]
        else:
            v = D["lev"][key]
        v = np.array(v, float)
        M.append(100 * (v - v[0]))
        A.append([f"{100 * x:.0f}" if np.isfinite(x) else "" for x in v])
    M = np.array(M)
    cmap = LinearSegmentedColormap.from_list("bg", ["#a6611a", "#dfc27d", "#f5f5f5", "#80cdc1", "#018571"])
    norm = TwoSlopeNorm(vmin=-20, vcenter=0, vmax=20)
    im = ns.heatmap(ax, M, cmap, norm, row_labels=[lab for _, lab in HEAT], col_labels=["0", "0.25", "0.5", "0.75"],
                    annotate=A, size=5.3, light_text=0.62)
    for i, (key, _) in enumerate(HEAT):
        for j in range(4):
            if not np.isfinite(M[i, j]):
                ax.text(j, i, "–", ha="center", va="center", fontsize=5.3, color=ns.INK3)
    ax.set_xlabel("Coupling c")
    # v30 ('lighten'): the note on the dual encoding (numbers, victims rescued; colour, change from c = 0; dashes, not
    # run) is in the legend, and the Mosaic rows are marked by their labels only (no frames)
    ax.tick_params(axis="y", labelsize=5.6)
    for i, (key, _) in enumerate(HEAT):        # Mosaic rows: labels in the Mosaic colours
        if key.startswith("Mosaic"):
            col = ns.COL["Mosaic, neighbour-only"] if "neighbour" in key else ns.COL["Mosaic"]
            ax.get_yticklabels()[i].set_color(col)
            ax.get_yticklabels()[i].set_fontweight("bold")
    return im


# ----------------------------------------------------------------------------- d: the text task, from the generator
def panel_d(L, x, y, w, h):
    """d: the text task drawn from its generator (instance 0, 8 agents, the first case with far documents): agents
    on a ring as chips, the case's documents beside the agents that hold them, and a real excerpt of two documents"""
    from natureswarm.textenv import cases as TC
    team = TC.make_team(8, 0, 0)
    case = next(c for c in team.cases if c.far)
    docs = team.case_docs(case.idx)
    n = team.n
    L.bg(x, y, w, h, fill=P.BG_B)
    cv = L.canvas(x, y, w, h)
    cx, cy, R = w * 0.5, 14.5, 8.6
    P.circle(cv, cx, cy, R, fill=None, edge=P.FAINT, lw=0.5, z=1)
    pos = {}
    for a in range(n):
        ang = -math.pi / 2 + 2 * math.pi * (a - case.idx) / n
        pos[a] = (cx + R * math.cos(ang), cy + R * math.sin(ang), ang)
    held = {}
    for d in docs:
        held.setdefault(d.holder, []).append(d)
    for a in range(n):
        ax_, ay_, ang = pos[a]
        home = a == case.idx
        P.agent(cv, ax_, ay_, 2.4, fill=P.tint(P.COORD, 0.7) if home else "white", edge=P.COORD if home else P.DRONE,
                z=4)
        for k, d in enumerate(held.get(a, [])):
            r = R + 4.2
            t = (k - (len(held[a]) - 1) / 2) * 2.6
            gx = cx + r * math.cos(ang) - t * math.sin(ang)
            gy = cy + r * math.sin(ang) + t * math.cos(ang)
            col = P.INK if d.reliable else BEE_DARK
            P.document(cv, gx, gy, 1.9, 2.4, col=col, fill="white" if d.reliable else "#FFF4D6", z=5, lines=2)
    far = [d for d in docs if d.far]
    fx, fy, fang = pos[far[0].holder]
    steps = TC.ring_dist(far[0].holder, case.idx, n)
    P.text(cv, cx, cy, f"{n} agents,\n{n} cases", 5.2, P.MUTED, ha="center", va="center")
    hx, hy, _ = pos[case.idx]
    P.text(cv, hx, hy + 3.9, "own agent", 5.0, P.COORD, ha="center", va="top").set_bbox(
        dict(boxstyle="square,pad=0.1", fc=P.BG_B, ec="none"))     # v21: the ring no longer runs through the words
    fdx = cx + (R + 4.2) * math.cos(fang)
    fdy = cy + (R + 4.2) * math.sin(fang)
    P.line(cv, [(fdx + 1.6, fdy + 0.6), (cx + 4.0, cy + R + 3.4)], P.FAINT, 0.4, z=3)
    P.text(cv, cx + 4.4, cy + R + 3.4, f"two documents,\n{steps} steps away", 5.0, P.INK, va="center")
    # a real excerpt of two of this case's documents (generator text)
    tip = next(d for d in docs if not d.reliable)
    srch = next(d for d in far if "own" in d.text)
    # v30 ('lighten'): the excerpt on a plain card, without the header strip naming the case
    size = 5.3
    width = int((w - 2.0 - 2 * 1.3) / (size / cv.mm2pt * P.CHAR_W))
    first = srch.text[:srch.text.index(".") + 1]          # its first sentence, verbatim
    tip1 = tip.text[:tip.text.index(", and")]              # the tip-off up to its second clause, then [...]
    k_at = tip1.find(" at ", tip1.find("seen"))            # check round 1: shorter, cut before the time
    tip1 = tip1[:k_at] if k_at > 0 else tip1
    assert first in srch.text and tip1 in tip.text
    lines = [{"label": f"A far document, {steps} steps away"}] + nt.flow([(first, None, False)], width) + \
        [{"label": "A misleading tip-off (the tinted document)"}] + nt.flow([(tip1, "#FFF4D6", False), ("[...]", None, False)], width)
    nt.excerpt_card(cv, 1.0, 31.2, w - 2.0, lines, size=size, lsp=1.22)


BEE_DARK = "#9A6F00"


# ----------------------------------------------------------------------------- e: text accuracy
def panel_e(ax, D):
    ends = []
    for m in ns.MODEL_ORDER:
        v = D["acc"][("coordinator", m)]
        c, mk = ns.MODEL_RAMP[m], ns.MODEL_MARK[m]
        xs = [n for n, x in zip(TSIZES, v) if x is not None]
        ys = [100 * x for x in v if x is not None]
        argon = m == "Gemini 4 Argon"
        # the three inexpensive models thin (their mean is the bold line below); Argon as before
        ax.plot(xs, ys, color=c, lw=1.0 if argon else 0.55, zorder=4,
                ls="-" if len(xs) == len(TSIZES) else (0, (1, 1.4)))
        ax.plot(xs, ys, lw=0, marker=mk, ms=4.8 if mk == "*" else 2.2, color=c, zorder=5)
        ends.append((ys[-1], f"Coordinator, {m}" if argon else m))
    cm = D["acc"].get(("coordinator", "mean of the three cheap models"))
    if cm:
        per = [D["acc"][("coordinator", m)] for m in ("Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B")]
        assert all(abs(np.mean(col) - x) < 0.0015 for col, x in zip(zip(*per), cm)), cm    # the mean of the thin lines
        c = ns.COL["coordinator"]
        ax.plot(TSIZES, [100 * x for x in cm], color=c, lw=2.0, zorder=6, solid_capstyle="round")
        ax.plot(TSIZES, [100 * x for x in cm], lw=0, marker="o", ms=3.4, color=c, mec="white", mew=0.5, zorder=7)
        bold_line = [100 * x for x in cm]
    pc = D["acc"].get(("coordinator, one call per case", "mean of the three cheap models"))
    if pc:
        c = ns.COL["tool-using coordinator"]
        ax.plot(TSIZES, [100 * x for x in pc], color=c, lw=1.1, zorder=4)
        ax.plot(TSIZES, [100 * x for x in pc], lw=0, marker="P", ms=3.4, color=c, zorder=5)
        per_case = [100 * x for x in pc]
    for key, lab, c, mk, ls, filled in (
            ("neighbour exchange", "Neighbour exchange", "#4D6B7A", "D", "-", True),
            ("threshold (self-selection)", "Evidence threshold", ns.COL["threshold"], "^", "-", True),
            ("board", "Board", ns.INK3, "P", (0, (3, 1.6)), True),
            ("solitary", "Solitary", LIGHT, "o", (0, (1, 1.2)), False)):
        v = D["acc"][(key, "mean of the three cheap models")]
        ax.plot(TSIZES, [100 * x for x in v], color=c, lw=0.9, ls=ls, zorder=3)
        ax.plot(TSIZES, [100 * x for x in v], lw=0, marker=mk, ms=2.7, color=c, mfc=c if filled else "white", mec=c,
                mew=0.6, zorder=3)
        ends.append((100 * v[-1], lab))
    ns.log2_axis(ax, TSIZES, lim=(3.4, 75))
    ax.set_ylim(0, 104)
    ys = ns.spread([y for y, _ in ends], 7.6, lo=4, hi=104)     # check round 1: 6.3 to 7.0; round 2: 7.6
    for (y, lab), yl in zip(ends, ys):
        ns.label(ax, (64, y), lab, xytext=(88, yl), size=5.5)
    # v30 (co-author item 9): the two ways of calling the coordinator named on their own lines. The one-call label
    # runs along the bold line between 8 and 32 agents (rotation from the display slope of that segment).
    if cm:
        ax.figure.canvas.draw()
        (x0, y0), (x1, y1) = ax.transData.transform([(8, bold_line[1]), (32, bold_line[3])])
        ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
        ax.annotate("One call for all cases", (16, bold_line[2]), xytext=(1.8, 3.2), textcoords="offset points",
                    rotation=ang, rotation_mode="anchor", ha="center", va="bottom", fontsize=5.6,
                    color=ns.COL["coordinator"], zorder=9,      # check round 2: in its line's colour, not bold
                    path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])   # v42: halo over thin lines
    if pc:
        # v42 (art review): kept under its line (above it, it ran into Argon's 100% line), with a white halo
        xm = 28.0
        ym = float(np.interp(math.log2(xm), [math.log2(n) for n in TSIZES], per_case))
        ax.annotate("One call per case", (xm, ym), xytext=(0, -3.2), textcoords="offset points", ha="center",
                    va="top", fontsize=5.6, color="#A84300", zorder=9,   # the orange line's text shade
                    path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
    ax.set_xlabel("Team size (agents = cases)")
    ax.set_ylabel("Cases answered correctly (%)")


# ----------------------------------------------------------------------------- f: reading failures
def panel_f(ax, D):
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    rws = [(("coordinator", m), f"Coordinator, {m}" if m == "Gemini 4 Argon" else m) for m in ns.MODEL_ORDER] + [
        (("board", "mean"), "Board"), (("neighbour exchange", "mean"), "Neighbour exchange"),
        (("threshold (self-selection)", "mean"), "Evidence threshold")]
    M = np.array([[np.nan if x is None else 100 * x for x in D["fail"][k]] for k, _ in rws])
    cmap = LinearSegmentedColormap.from_list("ink", ["#eef1f6", "#b4c0d4", "#6c7f9f", "#33466b", "#0f1b33"])
    norm = Normalize(0, 90)
    A = [[f"{x:.0f}" if np.isfinite(x) else "–" for x in r] for r in M]       # v28: '–', not run
    im = ns.heatmap(ax, M, cmap, norm, row_labels=[lab for _, lab in rws], col_labels=[str(n) for n in TSIZES],
                    annotate=A, size=5.3, light_text=0.5)
    ax.axhline(3.5, color="white", lw=2.0)
    toks = [np.mean([D["tok"][(m, n)] for m in ("Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B")])
            for n in TSIZES]
    for j, t in enumerate(toks):
        ax.text(j, -0.75, ns.kfmt(round(t, -2)), ha="center", va="bottom", fontsize=5.2, color=ns.INK2)
    ax.text(4.5, -1.45, "coordinator prompt, tokens per call", ha="right", va="bottom", fontsize=5.2, color=ns.INK2)
    ax.set_xlabel("Team size (agents)")
    ax.tick_params(axis="y", labelsize=5.6)
    return im


def head(fig, x, y, letter, text):
    fig.text(x, y, letter, fontsize=8, fontweight="bold", va="top", ha="left")
    ns.lead(fig, x + 0.022, y - 0.003, text, va="top", linespacing=1.15)    # v35b: bold two-tier title


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ns.ROOT / "experiments/RESULTS_NC.md"))
    ap.add_argument("--out", default="nat_fig4_where")
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    D = parse(Path(a.results).read_text())
    ns.apply()
    H = 160                        # v36: 158 to 160 mm, room for f's note under its axis title
    fig = plt.figure(figsize=(ns.DOUBLE, H * ns.MM))
    L = P.Layout(fig, ns.DOUBLE / ns.MM, H)
    # v20: hotspots keep their victims; only the other districts hand a share c on (v16 said "each district's")
    head(fig, 0.008, 0.988, "a", "**Setup.** A share c of victims\nmoves to a hotspot")
    panel_a(L, 1.0, 12.0, 46.0, 61.5)       # check round 1: two maps; bottom at b's axis (was 30.5 high)
    head(fig, 0.255, 0.988, "b", "**Coupling.** Local rules' lead shrank, and planners pulled ahead")
    b = fig.add_axes([0.30, 0.535, 0.255, 0.37])
    panel_b(b, D)
    # v36: what the lines, bands and stars of b are, and which design "district-local" is, above the axes
    L.text(50.7, 6.9, "lines, smaller models' mean (the greedy planner uses no model); bands and bar,\n95% confidence intervals; "
           "stars, Argon's coordinator; district-local design: the smaller\nmodels' better of response threshold "
           "and neighbour-only Mosaic",
           size=5.4, color=ns.INK2, linespacing=1.12)
    head(fig, 0.70, 0.988, "c", "**Per design.** Designs bound to their\ndistrict lose as the work moves")
    c = fig.add_axes([0.825, 0.575, 0.155, 0.33])
    im = panel_c(c, D)
    L.text(132.0, 8.6, "numbers, % rescued; shade, change from c = 0;\ndash, not run; rows run by a model: smaller models'\n"
           "mean unless Argon's; Mosaic rows in Mosaic's colour", size=5.4, color=ns.INK2, linespacing=1.12)     # v36
    ns.colorbar(fig, im, [0.825, 0.497, 0.155, 0.009], orientation="horizontal",
                label="Change from c = 0 (points)", ticks=[-20, -10, 0, 10, 20],
                ticklabels=["−20", "−10", "0", "10", "20"], size=5.2)
    head(fig, 0.008, 0.425, "d", "**Text task.** One agent per case")
    panel_d(L, 1.0, 100.0, 46.0, 57.0)
    t1 = D["T1"][0]
    head(fig, 0.255, 0.425, "e", f"**Text.** Smaller-model coordinators lost {-100 * t1[0]:.1f} points per doubling")
    e = fig.add_axes([0.30, 0.07, 0.255, 0.28])
    panel_e(e, D)
    L.text(50.7, 96.6, "bold, one-call coordinator, mean of three smaller models; thin, each model\nstars, Argon's "
           "coordinator (4 and 64 agents); other lines, smaller models' mean", size=5.4, color=ns.INK2,
           linespacing=1.12)          # v36
    # v30 (co-author item 10): RESULTS_NC.md, "### Reading failures": 1 - the accuracy on the cases whose answering
    # call read documents that settle the case; for the coordinator and the board every case is such a case
    head(fig, 0.70, 0.425, "f", "**Reading.** Wrong answers when the prompt\nheld the deciding documents (% of such cases)")
    f = fig.add_axes([0.825, 0.07, 0.155, 0.25])
    panel_f(f, D)
    L.text(132.0, 155.4, "dash, not run; top four rows, one-call coordinators;\nother rows, smaller "
           "models' mean", size=5.4, color=ns.INK2, linespacing=1.12)     # v36
    nt.harmonize(fig)
    ns.lint(fig)
    ns.save(fig, a.out, outdir=a.outdir or None, tight=False)


if __name__ == "__main__":
    main()
