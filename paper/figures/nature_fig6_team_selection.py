"""Fig. 6 of the Nature draft: group-level selection designs teams.

Every plotted value and every number in a title is parsed from experiments/RESULTS_NC.md; no number is typed by hand.
  a  the selection loop (schematic); population size, generations, the stratified start, the new genes' values and the
     first population drawn are parsed from "## Evolution across regimes" (intro text; the 64-drone line 0 at
     generation 0)
  b  share of central genomes by generation, one line per condition and line (Gemini 2.5 Flash-Lite, two lines per
     condition; Gemini 3.1 Flash-Lite, one line with 64 drones)        "## Supplementary visual results",
     "### Evolution: gene trajectories", cross-checked against the central-share columns of "## Evolution across
     regimes" and "### Check B: evolution in R1 with Gemini 3.1 Flash-Lite"
  c  held-out gain of the line winners over the coordinator: P4-R1, P4-R2 (pre-registered), B3 (check B, pre-
     registered), S1 (8 drones, descriptive)                              "## Evolution across regimes", "## Robustness
                                                                           checks ..."
  d  an ablation ladder at 64 drones: hand-made Mosaic, Mosaic with neighbour-only relay, the evolved winner, and the
     winner forced back to whole-network relay, with input tokens per call  "Matched decomposition in R1"
     (exploratory) and the held-out table of "## Evolution across regimes" (the coordinator's reference line)
  e  the frontier-model study: share of central genomes by generation, Gemini 4 Argon against Gemini 2.5 Flash-Lite
     with 16 drones, parsed from "## Group-level selection with a frontier model (pre-registered)" when that section
     exists; otherwise a marked placeholder (the team size then comes from rescueenv/evo_span.py, read as text)
v7 redesign: a is drawn with Fig. 1's icons (a hub coordinator and a Mosaic tile) on a pastel box; b brings back the
stacked population bars of the v3 figure: for every line and generation, central genomes, other local designs,
Mosaic with whole-network relay and Mosaic with neighbour-only (contact) relay, from the same gene-trajectory table
(central / Mosaic / contact relay counts), so Mosaic shows in its own colour; c draws bars with 95% intervals.
Parsers: scripts/nature_fig_selection.py (section, sub, rows, ci and the gene-trajectory table).
Style: scripts/nature_style.py (183 mm wide; black text, keylines).

v30 (co-author feedback): c carries a footnote that the registrations behind its filled rows were written before the
runs and committed after they began (true of all three, not only the Gemini 3.1 Flash-Lite row); one text size.

  python3 scripts/nature_fig6_team_selection.py [--results path] [--out name] [--outdir dir]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nature_style as ns  # noqa: E402
import nature_picto as P  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402
import nature_fig_selection as FS  # noqa: E402

EVO = FS.EVO
CHK = FS.CHK
FRONTIER = "## Group-level selection with a frontier model"
MINUS = "−"
WORDS = {1: "one", 2: "two", 3: "three", 4: "four"}
FLASH, FLASH31, ARGON = "Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "Gemini 4 Argon"
FAMCOL = {"coordinator": ns.COL["coordinator"], "two-level coordinator": ns.COL["two-level coordinator"],
          "Mosaic": ns.COL["Mosaic"], "threshold": ns.COL["threshold"], "bee": ns.COL["bee"],
          "solitary": ns.COL["solitary"], "wolf": ns.COL["ant"]}
CENTRAL = ("coordinator", "two-level coordinator")
SMALL = 5.8                # v30: one size for ticks and in-plot text (titles and axis labels 6.5, letters 8)


def sg(v, d=1):
    return f"{v:+.{d}f}".replace("-", MINUS)


# ----------------------------------------------------------------------------- parsing
def parse(res):
    D = FS.parse(res)
    E = FS.section(res, EVO)
    intro = E.split("\n### ")[0]
    m = re.search(r"(\d+) genomes, (\d+) generations, a stratified start \((\d+) central, (\d+) self-deciding", intro)
    D["N"], D["G"], D["start_c"], D["start_d"] = (int(x) for x in m.groups())
    D["fade"] = re.search(r"fade (\d+), (\d+) or (\d+) ticks", intro).groups()
    D["levels"] = re.search(r"central with (\d+) or (\d+) levels", intro).groups()
    D["n_drones"] = {"R0": int(re.search(r"R0, [^:]+: rescue-clustered with (\d+) drones", intro).group(1)),
                     "R1": int(re.search(r"R1, [^:]+: .*? with (\d+) drones", intro).group(1)),
                     "R2": int(re.search(r"R2, [^:]+: rescue-basefail with (\d+) drones", intro).group(1))}
    # the populations of the 64-drone line 0 (panel a draws its generation 0) and the central share of every line
    D["comp"], share = {}, {}
    for r in FS.rows(FS.sub(E, "### Evolution: best genome and population by generation")):
        if len(r) == 9 and r[0] in ("R0", "R1", "R2"):
            D["comp"][(r[0], int(r[1]), int(r[2]))] = [(c.rsplit(" ", 1)[0], int(c.rsplit(" ", 1)[1]))
                                                       for c in r[8].split("; ")]
            share[(r[0], FLASH, r[1], int(r[2]))] = float(r[7])
    C = FS.section(res, CHK)
    for r in FS.rows(FS.sub(C, "### Check B: evolution in R1 with Gemini 3.1 Flash-Lite")):
        if len(r) == 9 and r[0] == FLASH31:
            share[("R1", FLASH31, r[1], int(r[2]))] = float(r[7])
    for L in D["lines"]:                                     # the two sources must agree
        for g, c in enumerate(L["counts"]):
            assert abs(share[(L["regime"], L["model"], L["line"], g)] - c[0] / D["N"]) < 0.051, (L, g)
    # c: the verdicts and the 8-drone secondary interval
    D["verdict"] = {}
    for r in FS.rows(FS.sub(E, "### Pre-registered primary tests")):
        if r[0] in ("P4-R1", "P4-R2"):
            D["verdict"][r[0]] = r[-1]
            D["seeds_" + r[0]] = int(r[2])
    for r in FS.rows(FS.sub(C, "### Check B: pre-registered predictions")):
        if r[0] == "B3":
            D["verdict"]["B3"] = r[-1]
    for r in FS.rows(FS.sub(E, "### Secondary measures (descriptive, no correction)")):
        if r[0] == "S1":
            D["S1"] = FS.ci(r[3])
            D["seeds_S1"] = int(r[2])
    # d: the matched decomposition in R1 (exploratory)
    dec = E[E.index("Matched decomposition in R1"):]
    dec = dec[:dec.index("\n### ")]
    D["ladder"] = {}
    for r in FS.rows(dec):
        if len(r) == 6 and r[0] != "design":
            D["ladder"][r[0]] = {"key": r[1], "seeds": int(r[2]), "y": FS.ci(r[3]), "tok": float(r[5])}
    lad = D["ladder"]
    named = [k for k in lad if "named Mosaic" in k][0]
    win = [k for k in lad if "winner" in k][0]
    assert abs(lad[named]["y"][0] - D["held"]["Mosaic"][1]) < 1e-9
    assert abs(lad[win]["y"][0] - D["held"][[k for k in D["held"] if lad[win]["key"] in k][0]][1]) < 1e-9
    D["coord_R1"] = D["held"]["coordinator"][1]
    D["frontier"] = parse_frontier(res)
    D["sp"] = parse_search_power(res)
    return D


def parse_search_power(res):
    """v30 (P-search-power, registered study; this view descriptive): the five new line winners of truncation evolution
    and of random search per condition, each minus the coordinator on the same held-out seeds"""
    i = res.index("## v30 reviewer studies: figure data (descriptive)")
    sec = res[i:res.find("\n## ", i + 5)]
    t = sec[sec.index("### P-search-power: line winners minus the coordinator"):]
    out = {}
    for r in FS.rows(t):
        if len(r) == 4 and r[0][:2] in ("R0", "R1", "R2"):
            out[r[0][:2]] = {"A": FS.ci(r[2]), "B": FS.ci(r[3]), "coord": float(r[1])}
    assert sorted(out) == ["R0", "R1", "R2"], out
    return out


def _num_cell(s, N):
    """share of central genomes in one table cell: '3', '3/10', '3 / 2 / 1 / 1' (central first), '0.3', '30%'"""
    s = s.strip().replace("−", "-")
    if not s or s in ("-", "–", "n/a", "NA"):
        return None
    m = re.fullmatch(r"(\d+)\s*/\s*(\d+)", s)
    if m:
        return int(m.group(1)) / int(m.group(2))
    nums = re.findall(r"\d+(?:\.\d+)?", s)
    if not nums:
        return None
    if "%" in s:
        return float(nums[0]) / 100
    v = float(nums[0])
    return v if "." in nums[0] and v <= 1 else v / N


def _model_of(cells):
    txt = " ".join(cells)
    if "Argon" in txt:
        return ARGON
    if "2.5 Flash-Lite" in txt or re.search(r"\bFlash-Lite\b", txt):
        return FLASH
    return None


def parse_frontier(res):
    """The frontier-model study, when its section exists: {model: {line: [share by generation]}}, the team size and
    the genomes per generation. Accepts any table of the section with columns g0, g1, ... whose rows name the model
    (and a line); the table whose heading or preceding text mentions central genomes is preferred."""
    i = res.find(FRONTIER)
    if i < 0:
        return None
    j = res.find("\n## ", i + 5)
    S = res[i:j if j > 0 else None]
    m = re.search(r"(\d+) genomes", S)
    N = int(m.group(1)) if m else 10
    m = re.search(r"with (\d+) drones", S) or re.search(r"(\d+) drones", S)
    n = int(m.group(1)) if m else None
    lines = S.splitlines()
    tables, k = [], 0
    while k < len(lines):
        if lines[k].startswith("|"):
            k0 = k
            while k < len(lines) and lines[k].startswith("|"):
                k += 1
            ctx = " ".join(lines[max(0, k0 - 4):k0]).lower()
            tables.append((ctx, lines[k0:k]))
        k += 1
    best = None
    for ctx, tb in tables:
        head = [c.strip().lower() for c in tb[0].strip().strip("|").split("|")]
        gcols = {int(h[1:]): c for c, h in enumerate(head) if re.fullmatch(r"g\d+", h)}
        if 0 not in gcols:
            continue
        lcol = next((c for c, h in enumerate(head) if h.startswith("line")), None)
        data = {}
        for line in tb[1:]:
            if line.startswith("|---") or line.startswith("| ---"):
                continue
            r = [c.strip() for c in line.strip().strip("|").split("|")]
            mod = _model_of(r[:min(gcols.values())])
            if mod is None:
                continue
            ln = r[lcol] if lcol is not None else "all"
            if ln.lower() in ("mean", "all lines", "both", "pooled"):
                ln = "mean"
            vals = [_num_cell(r[gcols[g]], N) if gcols[g] < len(r) else None for g in sorted(gcols)]
            data.setdefault(mod, {})[ln] = vals
        if not data:
            continue
        score = (("central" in ctx or "central" in " ".join(head)) * 4 + (lcol is not None and head[lcol] == "line") * 2
                 + len(data))
        if best is None or score > best[0]:
            best = (score, data)
    m = re.search(r"Observed: pattern ([A-E])\.\s*(A mixed outcome)?", S)
    pattern = (m.group(1), bool(m.group(2))) if m else None
    if best is None:
        return {"n": n, "N": N, "data": None, "pattern": pattern}
    data = best[1]
    for mod in data:                                     # keep the per-line rows when there are any
        if len(data[mod]) > 1:
            data[mod].pop("mean", None)
    return {"n": n, "N": N, "data": data, "pattern": pattern}


def planned_size():
    """Team size of the planned frontier study, read as text from its regime module (no import)."""
    p = ns.ROOT / "rescueenv/evo_span.py"
    try:
        m = re.search(r"R3 = SimpleNamespace\([^)]*\bn=(\d+)", p.read_text())
        return int(m.group(1)) if m else None
    except OSError:
        return None


# ----------------------------------------------------------------------------- a: the selection loop (schematic)
def chip(ax, x, y, s, fam, edge=None, lw=0.4):
    c = FAMCOL[fam]
    ax.add_patch(FancyBboxPatch((x, y), s, s, boxstyle=f"round,pad=0,rounding_size={s * 0.22}", fc=c,
                                ec=edge or "white", lw=lw, zorder=4))
    if fam in CENTRAL:                                   # a hub: one agent decides
        cx, cy = x + s / 2, y + s / 2
        for a in np.linspace(0, 2 * np.pi, 7)[:-1]:
            ax.plot([cx, cx + 0.32 * s * np.cos(a)], [cy, cy + 0.32 * s * np.sin(a)], color="white", lw=0.45,
                    zorder=5, solid_capstyle="round")
        ax.plot([cx], [cy], "o", ms=1.6, color="white", zorder=6, mew=0)
    else:                                                # local rules: each drone decides
        for dx, dy in ((0.3, 0.32), (0.7, 0.32), (0.5, 0.7)):
            ax.plot([x + dx * s], [y + dy * s], "o", ms=1.15, color="white", zorder=5, mew=0)


def arrow(ax, p0, p1, rad=0.0, color=None, lw=0.7):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=6, color=color or ns.INK2, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=3))


def box(ax, x, y, w, h, fc="#f3f3f3"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec="none", zorder=1))


def population(D, line, gen):
    """the families of one population, central first (as drawn in panel a)"""
    comp = D["comp"][("R1", line, gen)]
    order = list(CENTRAL) + ["solitary", "bee", "threshold", "wolf", "Mosaic"]
    fams = [f for f, c in sorted(comp, key=lambda fc: order.index(fc[0])) for _ in range(c)]
    assert len(fams) == D["N"]
    return fams


def chip_row(ax, x0, y, fams, s, gap, t):
    for k, f in enumerate(fams):
        chip(ax, x0 + k * (s + gap), y, s, f)
    nc = sum(f in CENTRAL for f in fams)
    for a, b, lab in ((0, nc, "central"), (nc, len(fams), "drones decide")):
        if b <= a:
            continue
        xa, xb = x0 + a * (s + gap), x0 + b * (s + gap) - gap
        ax.plot([xa, xa, xb, xb], [y - 0.5, y - 0.9, y - 0.9, y - 0.5], color=ns.INK3, lw=0.4, zorder=3)
        ax.text((xa + xb) / 2, y - 1.3, lab if (b - a) > 1 or len(lab) < 9 else "", ha="center", va="top", **t)
    return nc


def panel_a(ax, D, W, H):
    """W, H: the axes' size in mm (data units are millimetres, so shapes keep their proportions)."""
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    N, G = D["N"], D["G"]
    t = dict(fontsize=5.5, color=ns.INK, zorder=8, linespacing=1.12)
    bt = dict(fontsize=6.0, fontweight="bold", color=ns.INK, zorder=8, linespacing=1.1, va="top")
    s, gap = 2.9, 0.7
    LW = N * (s + gap) - gap + 2.4                       # width of the population boxes
    # 1, generation 0: the stratified start of the 64-drone line 0
    g0 = population(D, 0, 0)
    assert sum(f in CENTRAL for f in g0) == D["start_c"]
    yA = H - 17.5
    box(ax, 0.0, yA, LW, 17.5)
    ax.text(1.2, H - 0.9, "A genome is a whole team design", **bt)
    ax.text(1.2, H - 3.6, "who decides, the channel, the relay\nof records and when reports fade", va="top", **t)
    chip_row(ax, 1.2, yA + 3.4, g0, s, gap, t)
    # 2, the team runs the mission
    bx, bw = LW + 4.2, W - LW - 4.2
    by, bh = H - 26.0, 26.0
    box(ax, bx, by, bw, bh)
    ax.text(bx + 1.2, H - 0.9, "Each team runs\nthe mission", **bt)
    cy = by + bh - 11.0
    cx = bx + bw * 0.28
    for a_ in np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 6:
        px, py = cx + 3.3 * np.cos(a_), cy + 3.3 * np.sin(a_)
        ax.plot([cx, px], [cy, py], color=ns.COL["coordinator"], lw=0.5, zorder=4)
        ax.plot([px], [py], "o", ms=1.9, color=ns.INK, zorder=5, mew=0)
    ax.plot([cx], [cy], "o", ms=3.4, color=ns.COL["coordinator"], zorder=5, mew=0)
    dp = [(u, v) for u, v in ((0.0, 2.2), (2.5, 3.2), (4.8, 1.8), (0.9, -1.1), (3.6, -0.9), (5.9, -2.6))]
    dx0 = bx + bw * 0.58
    dp = [(dx0 + u, cy + v) for u, v in dp]
    for i_ in range(len(dp)):
        for j_ in range(i_ + 1, len(dp)):
            if np.hypot(dp[i_][0] - dp[j_][0], dp[i_][1] - dp[j_][1]) < 3.3:
                ax.plot([dp[i_][0], dp[j_][0]], [dp[i_][1], dp[j_][1]], color=ns.COL["Mosaic"], lw=0.5, zorder=4)
    for px, py in dp:
        ax.plot([px], [py], "o", ms=1.9, color=ns.INK, zorder=5, mew=0)
    ax.text(cx, cy - 4.6, "a centre", ha="center", va="top", **t)
    ax.text(dx0 + 3.0, cy - 4.6, "local rules", ha="center", va="top", **t)
    ax.text(bx + 1.2, by + 1.0, "fitness: share of\nvictims rescued", va="bottom", **t)
    arrow(ax, (LW + 0.4, yA + 9.0), (bx - 0.4, yA + 9.0))
    # 3, the next generation: the same line at generation 1
    g1 = population(D, 0, 1)
    hB = 15.5
    box(ax, 0.0, 0.0, LW, hB)
    ax.text(1.2, hB - 0.9, "The best half is kept; mutated\ncopies fill the rest", **bt)
    chip_row(ax, 1.2, 3.4, g1, s, gap, t)
    arrow(ax, (bx + bw * 0.45, by - 0.4), (LW + 0.4, hB * 0.55), rad=-0.3)
    xr = LW * 0.5
    arrow(ax, (xr, hB + 0.3), (xr, yA - 0.3))
    ax.text(xr + 1.0, (hB + yA) / 2, f"next generation;\n{G} generations in all", va="center", **t)


# ----------------------------------------------------------------------------- v7: a (Fig. 1 icons) and b (stacked)
def chip_mm(cv, x, y, s, fam):
    """a genome as a chip in its family colour (y down, millimetres): hub glyph if central, three dots if local"""
    c = FAMCOL[fam]
    P.rrect(cv, x, y, s, s, s * 0.22, fill=c, z=4)
    cx, cy = x + s / 2, y + s / 2
    if fam in CENTRAL:
        for a in np.linspace(0, 2 * np.pi, 7)[:-1]:
            P.line(cv, [(cx, cy), (cx + 0.32 * s * np.cos(a), cy + 0.32 * s * np.sin(a))], "white", 0.45, z=5)
        P.circle(cv, cx, cy, 0.09 * s, fill="white", z=6)
    else:
        for dx, dy in ((0.3, 0.68), (0.7, 0.68), (0.5, 0.3)):
            P.circle(cv, x + dx * s, y + dy * s, 0.08 * s, fill="white", z=5)


def panel_a_v7(L, x, y, w, h, D):
    L.bg(x, y, w, h, fill=P.BG_A)
    cv = L.canvas(x, y, w, h)
    N, G = D["N"], D["G"]
    s, gap = 3.1, 0.75
    rw = N * (s + gap) - gap
    g0, g1 = population(D, 0, 0), population(D, 0, 1)
    assert sum(f in CENTRAL for f in g0) == D["start_c"]

    def row(y0, fams, title, sub=None):
        P.box(cv, 2.0, y0, rw + 3.0, 16.8 if sub else 12.5, fill="white", edge=P.RULE, r=1.0, z=0.5)
        P.text(cv, 3.4, y0 + 2.4, title, SMALL, bold=True, va="center")
        if sub:
            P.text(cv, 3.4, y0 + 4.6, sub, SMALL, P.MUTED, va="top", ls=1.1)
        yy = y0 + (10.2 if sub else 6.0)
        for k, f in enumerate(fams):
            chip_mm(cv, 3.5 + k * (s + gap), yy, s, f)
        nc = sum(f in CENTRAL for f in fams)
        for a_, b_, lab in ((0, nc, "coordinator"), (nc, len(fams), "drones decide")):   # check round 1: as in b
            if b_ <= a_:
                continue
            xa, xb = 3.5 + a_ * (s + gap), 3.5 + b_ * (s + gap) - gap
            P.line(cv, [(xa, yy + s + 0.5), (xa, yy + s + 0.9), (xb, yy + s + 0.9), (xb, yy + s + 0.5)], P.FAINT,
                   0.4)
            if (b_ - a_) > 1:
                P.text(cv, (xa + xb) / 2, yy + s + 1.2, lab, SMALL, P.MUTED, ha="center", va="top")
    row(2.0, g0, "A genome is a whole team design",
        "who decides, the channel, how records\nare relayed, when reports fade")   # check round 1: "are relayed"
    row(h - 15.0, g1, "Best half kept; mutants fill the rest")
    # the team runs the mission
    bx = rw + 9.0
    bw = w - bx - 2.0
    P.box(cv, bx, 2.0, bw, h - 4.0, fill="white", edge=P.RULE, r=1.0, z=0.5)
    P.text(cv, bx + 1.4, 5.3, "Each design runs the\nmission as a whole team", SMALL, bold=True, va="center", ls=1.1)
    iy = h * 0.34                    # v36: icons 4 mm higher, room for the tile key under them
    P.hub(cv, bx + bw * 0.3, iy, P.COORD, dx=2.6, dy=2.6, s=1.8)
    P.mosaic_tile(cv, bx + bw * 0.72, iy, P.MOSAIC, dx=3.3, dy=2.8, s=1.8)
    P.text(cv, bx + bw * 0.3, iy + 6.0, "a coordinator", SMALL, ha="center", va="top")   # check round 1: as in b
    P.text(cv, bx + bw * 0.72, iy + 6.0, "local rules\n(e.g. Mosaic)", SMALL, ha="center", va="top", ls=1.1)
    # v36: what the tile colours of the genome rows are
    P.text(cv, bx + 1.4, iy + 10.6, "tiles: dark purple, one-level and\nlight purple, two-level coordinator;\n"
           "gold, bee; blue, response threshold;\ncrimson, Mosaic;\nlight grey, solitary;\ndark grey, wolf pack", SMALL, P.MUTED, va="top", ls=1.1)
    P.text(cv, bx + 1.4, h - 8.8, "fitness: share of victims\nrescued, on training seeds", SMALL, P.MUTED,
           va="center", ls=1.1)                                    # v21: above the return arrow (was h - 6.0, on it)
    P.arrow(cv, [(rw + 5.2, 9.0), (bx - 0.4, 9.0)], P.INK, 0.6, head=3.0)
    P.arrow(cv, [(bx + bw * 0.5, h - 2.6), (rw + 5.2, h - 9.0)], P.INK, 0.6, head=3.0, rad=-0.25)
    P.arrow(cv, [(rw * 0.5, h - 15.4), (rw * 0.5, 19.2)], P.INK, 0.6, head=3.0)
    P.text(cv, rw * 0.5 + 1.4, (h - 15.4 + 19.2) / 2, f"next generation; {G} in all", SMALL, va="center")


MOS_NB, MOS_WN, OTHER, CENT = ns.COL["Mosaic, neighbour-only"], ns.COL["Mosaic"], "#CFCFCF", ns.COL["coordinator"]


def panel_b_v7(L, x, y, w, h, D):
    """b: population composition by generation, one mini chart per line"""
    N, G = D["N"], D["G"]
    groups = [("R0", f"{D['n_drones']['R0']} drones"), ("R1", f"{D['n_drones']['R1']} drones"),
              ("R2", f"{D['n_drones']['R2']} drones, base fails")]
    charts = []
    for rg, lab in groups:
        Ls = [Ln for Ln in D["lines"] if Ln["regime"] == rg]
        charts.append((rg, lab, Ls))
    n = sum(len(Ls) for _, _, Ls in charts)
    gapg, gapl = 5.0, 1.6                  # check round 2: narrower gutters, wider bars
    cw = (w - 8.0 - gapg * (len(charts) - 1) - gapl * (n - len(charts))) / n
    xx = x + 8.0
    finals, axes = [], []
    for gi, (rg, lab, Ls) in enumerate(charts):
        x0 = xx
        for li, Ln in enumerate(Ls):
            ax = L.ax(xx, y + 6.5, cw, h - 13.0)
            axes.append(ax)
            if rg == "R0" or True:
                for g, c in enumerate(Ln["counts"]):
                    if (Ln["model"] == FLASH):
                        comp = dict(D["comp"][(rg, int(Ln["line"]), g)])
                        assert comp.get("Mosaic", 0) == c[1] and sum(comp.get(f, 0) for f in CENTRAL) == c[0], (Ln, g)
                    cen, mos, nb = c[0], c[1], c[2]
                    oth = N - cen - mos
                    assert oth >= 0 and nb <= mos
                    bottom = 0
                    for v, col in ((cen, CENT), (oth, OTHER), (mos - nb, MOS_WN), (nb, MOS_NB)):
                        ax.bar(g, v / N, bottom=bottom, width=0.78, color=col, lw=0, zorder=2)
                        bottom += v / N
                cs = [c[0] / N for c in Ln["counts"]]
                # check round 1: a slightly heavier share line (0.7 to 0.9 pt, markers 1.8 to 2.2 pt)
                ax.plot(range(G), cs, color="white", lw=2.0, zorder=3)
                ax.plot(range(G), cs, color=ns.INK, lw=0.9, zorder=4, marker="o", ms=2.2, mfc="white", mew=0.6)
                finals.append(Ln["counts"][-1])
            ax.set_xlim(-0.6, G - 0.4)
            ax.set_ylim(0, 1)
            ax.set_xticks(range(G))
            ax.set_xticklabels([str(g) for g in range(G)], fontsize=SMALL)
            ax.tick_params(axis="x", length=0, pad=1.5)
            ax.set_yticks([0, 0.5, 1])
            if gi == 0 and li == 0:
                ax.set_yticklabels(["0", "50", "100"], fontsize=SMALL)
                ax.set_ylabel("Genomes (%)", fontsize=6.5, labelpad=1.5)
            else:
                ax.set_yticklabels([])
            for sp in ("left", "bottom"):
                ax.spines[sp].set_linewidth(0.4)
            mlab = "3.1 Flash-Lite" if Ln["model"] == FLASH31 else f"line {Ln['line']}"
            ax.set_title(mlab, fontsize=SMALL, color=ns.INK2, pad=1.5, loc="center", fontweight="normal", linespacing=1.0)
            xx += cw + gapl
        xx += gapg - gapl
        L.text((x0 + xx - gapg) / 2, y + 1.2, lab, size=SMALL, ha="center", fontweight="bold")
    L.text(x + 8.0 + (xx - gapg - x - 8.0) / 2, y + h - 3.6, "Generation", size=6.5, ha="center")
    # key
    lv = D["levels"]                     # central control with one or two levels, parsed from the study's intro
    items = [(CENT, f"coordinator, {lv[0]} or {lv[1]} levels"), (MOS_WN, "Mosaic, whole-network relay"),
             (OTHER, "other local designs"), (MOS_NB, "Mosaic, neighbour-only relay")]
    for k, (col, lab) in enumerate(items):
        kx = x + 8.0 + (k % 2) * 30.0
        ky = y + h + 0.4 + (k // 2) * 3.0
        L.fig.patches.append(plt.Rectangle((kx / L.W, 1 - (ky + 1.0) / L.H), 2.4 / L.W, 2.0 / L.H, fc=col, ec="none",
                                           transform=L.fig.transFigure))
        L.text(kx + 3.2, ky - 0.95, lab, size=SMALL)
    kx, ky = x + 8.0 + 64.0, y + h + 0.4
    L.fig.lines.append(plt.Line2D([kx / L.W, (kx + 3.0) / L.W], [1 - ky / L.H] * 2, color=ns.INK, lw=0.9,
                                  marker="o", ms=2.2, mfc="white", mew=0.6, transform=L.fig.transFigure))
    L.text(kx + 4.0, ky - 0.95, "coordinator share", size=SMALL)
    big = sum(1 for c in finals if c[1] >= N / 2)
    return big, len(finals), Ls


# ----------------------------------------------------------------------------- b, e: central genomes by generation
def axes_central(ax, G, first=True):
    ax.axhline(0.5, color=ns.INK3, lw=0.5, ls=(0, (1.2, 1.4)), zorder=1)
    ax.set_xlim(-0.35, G - 1 + 0.35)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xticks(range(G))
    ax.set_yticks([0, 0.5, 1])
    if first:
        ax.set_yticklabels(["0", "0.5", "1"])
        ax.set_ylabel("Share of coordinator genomes")      # check round 1: one word for it, as in a and b
    else:
        ax.set_yticklabels([])
    ax.set_xlabel("Generation")


def series(ax, xs, ys, color, marker, filled, size=3.2, lw=1.0, ls="-"):
    xs = [x for x, y in zip(xs, ys) if y is not None]
    ys = [y for y in ys if y is not None]
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=3)
    ax.plot(xs, ys, lw=0, marker=marker, ms=size * (1.6 if marker == "*" else 1), color=color,
            mfc=color if filled else "white", mec=color, mew=0.7, zorder=4)


def key(ax, x, y, items, dx=0.0, size=5.6):
    """a one-line key in axes coordinates: [(colour, marker, filled, text, width)]"""
    for c, mk, filled, txt, w in items:
        ax.plot([x], [y], transform=ax.transAxes, marker=mk, ms=3.2 * (1.6 if mk == "*" else 1), color=c,
                mfc=c if filled else "white", mec=c, mew=0.7, lw=0, clip_on=False, zorder=8)
        ax.text(x + 0.045 + dx, y, txt, transform=ax.transAxes, fontsize=size, va="center", ha="left", zorder=8)
        x += w


def panel_b(axs, D):
    N, G = D["N"], D["G"]
    names = {"R0": f"{D['n_drones']['R0']} drones", "R1": f"{D['n_drones']['R1']} drones",
             "R2": f"{D['n_drones']['R2']} drones, base fails"}
    for k, (ax, rg) in enumerate(zip(axs, ("R0", "R1", "R2"))):
        axes_central(ax, G, first=k == 0)
        Ls = [L for L in D["lines"] if L["regime"] == rg]
        dodge = np.linspace(-0.09, 0.09, len(Ls)) if len(Ls) > 1 else [0.0]
        for L, dx in zip(Ls, dodge):
            ys = [c[0] / N for c in L["counts"]]
            xs = [g + dx for g in range(len(ys))]
            m31 = L["model"] == FLASH31
            series(ax, xs, ys, ns.MODEL_RAMP[L["model"]], ns.MODEL_MARK[L["model"]], filled=m31 or L["line"] == "0")
        ax.text(0.5, 1.03, names[rg], transform=ax.transAxes, ha="center", va="bottom", fontsize=6.0)
    axs[0].text(G - 1 + 0.3, 0.5 + 0.03, "start", ha="right", va="bottom", fontsize=5.4, color=ns.INK2)
    c25, c31 = ns.MODEL_RAMP[FLASH], ns.MODEL_RAMP[FLASH31]
    key(axs[0], 0.0, 1.27, [(c25, "o", True, "", 0.09), (c25, "o", False, f"{FLASH}, two lines", 1.55),
                            (c31, "s", True, f"{FLASH31}, one line", 1.0)], dx=0.01)


def panel_e(ax, D):
    F = D["frontier"]
    G = D["G"]
    axes_central(ax, G, first=True)
    if not F or not F.get("data"):
        n = (F or {}).get("n") or planned_size()
        for ln in list(ax.lines):                        # no reference line behind the placeholder
            ln.remove()
        ax.add_patch(FancyBboxPatch((0.03, 0.10), 0.94, 0.80, transform=ax.transAxes, boxstyle="round,pad=0.0",
                                    fc="#f4f4f4", ec=ns.INK3, lw=0.6, ls=(0, (3, 2)), zorder=6))
        ax.text(0.5, 0.80, "PLACEHOLDER", transform=ax.transAxes, ha="center", va="center", fontsize=6.0,
                fontweight="bold", zorder=7)
        ax.text(0.5, 0.45, "Pre-registered study\nstill running:\nGemini 4 Argon\nagainst Gemini 2.5\nFlash-Lite"
                + (f", {n} drones" if n else ""), transform=ax.transAxes, ha="center", va="center", fontsize=5.5,
                zorder=7, linespacing=1.15)
        return None
    data = F["data"]
    finals, items = {}, []
    for mod in (FLASH, ARGON):
        if mod not in data:
            continue
        lines_ = data[mod]
        dodge = np.linspace(-0.08, 0.08, len(lines_)) if len(lines_) > 1 else [0.0]
        for k, ((ln, ys), dx) in enumerate(zip(sorted(lines_.items()), dodge)):
            xs = [g + dx for g in range(len(ys))]
            series(ax, xs, ys, ns.MODEL_RAMP[mod], ns.MODEL_MARK[mod], filled=k == 0)
        gl = max(len(ys) for ys in lines_.values()) - 1      # the final generation: lines that reached it
        last = [ys[gl] for ys in lines_.values() if len(ys) > gl and ys[gl] is not None]
        if not last:
            last = [next((v for v in reversed(ys) if v is not None), None) for ys in lines_.values()]
            last = [v for v in last if v is not None]
        finals[mod] = float(np.mean(last)) if last else None
        nl = len(lines_)
        items.append((ns.MODEL_RAMP[mod], ns.MODEL_MARK[mod], True, mod + (f", {nl} lines" if nl > 1 else ""), 1.0))
    if F.get("n"):
        ax.set_xlabel(f"Generation ({F['n']} drones)")
    for k, it in enumerate(items[::-1]):
        key(ax, -0.14, 1.045 + 0.085 * k, [it], dx=0.015, size=SMALL)   # check round 2: clear of the right edge
    return finals


# ----------------------------------------------------------------------------- c: winners minus the coordinator
def panel_c(ax, D):
    n = D["n_drones"]
    rows_ = [(f"{n['R0']} drones", D["S1"], False, "R0"),
             (f"{n['R1']} drones", D["P4-R1"], D["verdict"]["P4-R1"] == "supported", "R1"),
             (f"{n['R1']} drones,\n{FLASH31}", D["B3"], D["verdict"]["B3"] == "supported", None),
             (f"{n['R2']} drones, base fails", D["P4-R2"], D["verdict"]["P4-R2"] == "supported", "R2")]
    ns.zero(ax, axis="x", color=ns.INK3, lw=0.5)
    c = ns.COL["evolved"]
    SP = D["sp"]
    his = []
    for i, (lab, (m, lo, hi), reg, rg) in enumerate(rows_):
        y = len(rows_) - 1 - i
        yb = y + (0.13 if rg else 0.0)          # v30: room under the bar for the five new lines of each method
        m, lo, hi = 100 * m, 100 * lo, 100 * hi
        # v35: one style for every row; test status is given in Methods and Supplementary Data 1, not drawn
        ax.barh(yb, m, height=0.42 if rg else 0.56, color=P.tint(c, 0.45), edgecolor=c, lw=0.7, zorder=2)
        ax.plot([lo, hi], [yb, yb], color=ns.INK, lw=0.9, solid_capstyle="butt", zorder=3)
        ax.text(-0.04, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=SMALL,
                linespacing=1.1)
        ax.text(hi + 0.8, yb, sg(m), fontsize=SMALL, va="center", ha="left")
        his.append(hi)
        if rg:                                  # v30 (P-search-power): winners of the five new lines per method
            for k, (meth, filled) in enumerate((("A", True), ("B", False))):
                v, l_, h_ = (100 * x for x in SP[rg][meth])
                yy = y - 0.20 - 0.17 * k
                ax.plot([l_, h_], [yy, yy], color=ns.INK2, lw=0.6, solid_capstyle="butt", zorder=3)
                ax.plot([v], [yy], marker="o", ms=2.6, mfc=c if filled else "white", mec=c, mew=0.7, lw=0,
                        zorder=4)
                his.append(h_)
                # v36: the direct labels on the first row moved to the key above the panel (key_c)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(rows_) - 0.4)
    hi_all = max(his)
    ax.set_xlim(min(-2.0, min(min(100 * r[1][1] for r in rows_),
                              min(100 * SP[g][mm][1] for g in SP for mm in "AB")) - 1.5), max(hi_all + 6, 30.5))
    ax.set_xticks([0, 10, 20, 30])                     # check round 2: the axis line ends at its last tick
    ax.spines["bottom"].set_bounds(0, 30)
    assert hi_all <= 31
    ax.set_xlabel("Winners minus the coordinator\n(percentage points)", linespacing=1.1)
    hs = [plt.Rectangle((0, 0), 1, 1, fc=P.tint(c, 0.45), ec=c, lw=0.7),
          plt.Rectangle((0, 0), 1, 1, fc="white", ec=c, lw=0.7, hatch="//////")]
    # v30 (feedback item 17): every registered row (64 drones, Gemini 3.1 Flash-Lite, base fails) rests on a
    # registration written before its runs and committed to the repository after they began (Supplementary Table of
    # registrations: evolution across conditions; stronger coordinator and second model for evolution), so the note
    # goes with the legend entry, not with the Gemini 3.1 Flash-Lite bar alone
    # check round 1: no legend padding, so the swatch starts where the footnote does
    # check round 2: key and footnote start where the panel title does, the footnote 2 mm under the key
    # v35: the status key and its footnote are gone (legends and figures no longer mark test status)
    del hs
    reg = [100 * r[1][0] for r in rows_ if r[2]]
    return min(reg), max(reg)


def key_c(kx):
    """v36: one key for c above the bars (millimetres, y down): bar, circles filled and open, interval line"""
    c = ns.COL["evolved"]
    kx.set_xlim(0, 56)
    kx.set_ylim(11, 0)
    kx.axis("off")
    rows = ["bar: mean of the line winners (lines of b)", "filled circle: mean of five new lines, truncation evolution",
            "open circle: mean of five new lines, random search", "black or grey line: 95% confidence interval"]
    for k, txt in enumerate(rows):
        y = 1.2 + 2.7 * k
        if k == 0:
            kx.add_patch(plt.Rectangle((0.3, y - 0.8), 3.0, 1.6, fc=P.tint(c, 0.45), ec=c, lw=0.7))
        elif k in (1, 2):
            kx.plot([1.8], [y], marker="o", ms=2.6, mfc=c if k == 1 else "white", mec=c, mew=0.7, lw=0)
        else:
            kx.plot([0.3, 3.3], [y, y], color=ns.INK, lw=0.9)
        kx.text(4.4, y, txt, fontsize=SMALL, va="center", ha="left", color=ns.INK)


# ----------------------------------------------------------------------------- d: the ablation ladder at 64 drones
def ladder_rows(D):
    L = D["ladder"]
    k = {"named": [x for x in L if "named Mosaic" in x][0], "win": [x for x in L if "winner" in x][0],
         "relay": [x for x in L if x.startswith("relay switched")][0],
         "fade": [x for x in L if x.startswith("fade switched")][0]}
    # the rung with neighbour-only relay is the winner with fading switched off (the named Mosaic plus contact relay)
    assert L[k["fade"]]["key"].replace("-con-", "-net-") == L[k["named"]]["key"]
    assert L[k["relay"]]["key"] == L[k["win"]]["key"].replace("-con-", "-net-")
    # label, row, colour, filled (registered held-out design), exploratory, relay drawn in the pictogram
    return [("Hand-made Mosaic", L[k["named"]], ns.COL["Mosaic"], True, False, "net"),
            ("with neighbour-only relay", L[k["fade"]], ns.COL["evolved"], False, True, "con"),
            ("with fading reports too:\nthe evolved winner", L[k["win"]], ns.COL["evolved"], True, False, "con"),
            None,
            ("Winner forced back to\nwhole-network relay", L[k["relay"]], ns.COL["Mosaic"], False, True, "net")]


def relay_glyph(ax, x, y, kind, w=5.2, h=2.6):
    """whole-network relay (every drone reached through the base station's network) or neighbour-only relay (records
    pass between drones in radio range), in the glyph axes' units: the same five drones in both"""
    xs = np.linspace(x, x + w, 5)
    yd = y + h * 0.82
    if kind == "net":
        bx_, by_ = x + w / 2, y + h * 0.08          # v56 fact check: a connected mesh, the base one more relay
        ax.plot(xs, [yd] * 5, color=ns.INK3, lw=0.6, zorder=2)
        for i0 in range(3):
            t_ = np.linspace(0, np.pi, 14)
            ax.plot(np.linspace(xs[i0], xs[i0 + 2], 14), yd - 0.30 * h * np.sin(t_), color=ns.INK3, lw=0.4, zorder=2)
        ax.plot([xs[1], bx_, xs[3]], [yd, by_, yd], color=ns.INK3, lw=0.4, zorder=2)
        ax.plot([bx_], [by_], marker="^", ms=2.8, color=ns.INK, zorder=4, mew=0)
    else:
        ax.plot(xs, [yd] * 5, color=ns.INK3, lw=0.6, zorder=2)
    ax.plot(xs, [yd] * 5, "o", ms=1.7, color=ns.INK, zorder=3, mew=0, lw=0)


def panel_d(ax, bx, gx, D, gw, h_mm, direct=False):
    """direct (v41): the first glyph of each relay kind carries its own label ("whole network", "neighbours")"""
    R = ladder_rows(D)
    y, ys = 0.0, []
    for row in R:
        if row is None:
            y -= 0.3                                       # check round 2: a smaller gap before the reverse test
            continue
        ys.append(y)
        y -= 1.0
    yl = (y + 0.45, 0.62)
    gh = 3.4 * (yl[1] - yl[0]) / h_mm                     # glyph height: 3.4 mm in data units
    ns.zero(ax, axis="x", value=100 * D["coord_R1"], color=ns.INK3, lw=0.6, ls=(0, (2.5, 1.5)))
    ax.text(100 * D["coord_R1"], yl[1] + 0.03, "Coordinator", ha="center", va="bottom", fontsize=SMALL)
    rows = [r for r in R if r]
    seen = set()
    for (lab, r, c, filled, expl, relay), yy in zip(rows, ys):
        m, lo, hi = (100 * v for v in r["y"])
        ax.plot([lo, hi], [yy, yy], color=c, lw=0.9, solid_capstyle="butt", zorder=3)
        ax.plot([m], [yy], marker="D", ms=3.8, color=c, mfc=c, mec=c, mew=0.9, lw=0, zorder=4)   # v35: one style
        ax.text(hi + 1.8, yy, f"{m:.1f}%", fontsize=SMALL, va="center", ha="left")    # v21: off the interval end
        gx.text(-0.18, yy, lab, transform=gx.get_yaxis_transform(),     # check round 2: 1 mm more air
                ha="right", va="center", fontsize=SMALL, linespacing=1.1)
        relay_glyph(gx, 0.5, yy - 0.5 * gh, relay, w=gw - 1.0, h=gh)
        if direct and relay not in seen:
            seen.add(relay)
            # under the glyph's box, clear of the row label
            gx.text(0.5 * gw, yy - 0.5 * gh - 0.04, {"net": "whole network", "con": "neighbours"}[relay], ha="center",
                    va="top", fontsize=SMALL, color=ns.INK2)
        bx.barh([yy], [r["tok"]], height=0.42, color="#d9d9d9", ec="none", zorder=2)
        bx.text(r["tok"] + 90, yy, f"{r['tok']:,.0f}", fontsize=SMALL, va="center", ha="left")
    gx.text(0.5 * gw, yl[1] + 0.03, "Relay", ha="center", va="bottom", fontsize=SMALL)
    for a in (ax, bx, gx):
        a.set_ylim(*yl)
        a.set_yticks([])
        a.spines["left"].set_visible(False)
    gx.set_xlim(0, gw)
    gx.axis("off")
    ax.set_xlim(60, 106)
    ax.set_xticks([60, 70, 80, 90, 100])
    ax.spines["bottom"].set_bounds(60, 100)
    ax.set_xlabel("Victims rescued (%)")
    tmax = max(r[1]["tok"] for r in rows)
    bx.set_xlim(0, tmax * 1.38)
    bx.set_xticks([0, 1000, 2000, 3000])
    bx.set_xticklabels(["0", "1k", "2k", "3k"])
    bx.tick_params(axis="x", labelsize=SMALL)
    bx.spines["bottom"].set_bounds(0, 3000)
    bx.set_xlabel("Prompt tokens\nper drone call", linespacing=1.1)
    named, nb, win, rev = (r[1] for r in rows)
    gain = (nb["y"][0] - named["y"][0]) / (win["y"][0] - named["y"][0])
    undo = (win["y"][0] - rev["y"][0]) / (win["y"][0] - named["y"][0])
    tok = nb["tok"] / named["tok"]
    return gain, undo, tok


class _Lead:
    """v35b: a panel title drawn when its text is known, as a bold label and the finding (ns.lead)"""

    def __init__(self, fig, x, y):
        self.fig, self.x, self.y = fig, x, y

    def set_text(self, text):
        ns.lead(self.fig, self.x, self.y, text, va="top", linespacing=1.15)


def head(fig, x, y, letter, text):
    fig.text(x, y, letter, fontsize=8, fontweight="bold", va="top", ha="left")
    t = _Lead(fig, x + 0.022, y - 0.004)
    if text:
        t.set_text(text)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ns.ROOT / "experiments/RESULTS_NC.md"))
    ap.add_argument("--out", default="nat_fig6_team_selection")
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    D = parse(Path(a.results).read_text())
    ns.apply()
    plt.rcParams.update({"xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "legend.fontsize": SMALL})
    W, H = ns.DOUBLE, 150 * ns.MM
    fig = plt.figure(figsize=(W, H))
    L = P.Layout(fig, 183.0, 150.0)
    T2, Y2, H2 = 1 - 66.0 / 150, 0.07, 0.405      # check round 1: row 2 plots 3 mm taller, less air under titles
    L.head(1.0, 1.0, "a", "**Setup.** Evolution acts on whole team designs")
    panel_a_v7(L, 1.0, 6.5, 84.0, 54.0, D)
    g3 = max(Ln["counts"][3][0] for Ln in D["lines"])
    word = "none" if g3 == 0 else "at most one"  # v28 review: the final populations still held a few central genomes
    # check round 2: b starts 3 mm higher and its bars are 3 mm taller (10 mm of empty space sat under the title)
    big, nl, _ = panel_b_v7(L, 89.0, 8.0, 93.0, 47.0, D)
    # v22: one line; the Mosaic share of the final populations moved to the legend
    L.head(89.0, 1.0, "b", f"**Selection.** By generation 3, {word} coordinator genome per line")
    assert big and nl
    # c
    t = head(fig, 0.008, T2, "c", "")
    C = fig.add_axes([0.135, Y2, 0.165, H2 - 0.03])
    lo, hi = panel_c(C, D)
    n = D["n_drones"]
    assert n["R0"] == 8 and D["verdict"]["P4-R1"] == D["verdict"]["P4-R2"] == D["verdict"]["B3"] == "supported", \
        "panel c's title names the registered rows (64 drones, a failed base) and leaves out the 8-drone row"
    t.set_text("**Winners.** Line winners minus the coordinator")
    key_c(L.ax(2.0, 71.0, 56.0, 11.0))   # v30: with the new lines of evolution and random search (v22: "Evolved winners ...")
    assert lo < hi
    # d
    t = head(fig, 0.335, T2, "d", "")
    gw = 8.0
    G_ = fig.add_axes([0.448, Y2, gw * ns.MM / W, H2])
    Dd = fig.add_axes([0.50, Y2, 0.155, H2])
    Bx = fig.add_axes([0.668, Y2, 0.088, H2])
    gain, undo, tok = panel_d(Dd, Bx, G_, D, gw, H2 * H / ns.MM)
    assert gain > 0.5 and undo > 0.5 and 0.4 < tok < 0.6, (gain, undo, tok)
    t.set_text(f"**Relay.** With {D['n_drones']['R1']} drones, neighbour-only relay made most of the gain")
    L.text(64.6, 70.2, "Gemini 2.5 Flash-Lite; relay glyph: through the base station's network (triangle) or\nbetween radio "
           "neighbours (chain); diamonds, means with 95% intervals, colour as in b;\ndashed, the coordinator; grey bars, "
           "prompt tokens per drone call",
           size=5.4, color=ns.INK2, linespacing=1.1)     # v36
    # e
    t = head(fig, 0.79, T2, "e", "")
    E_ = fig.add_axes([0.845, Y2, 0.135, H2 - 0.065])     # v36: 4.5 mm shorter, room for the note above its key     # shorter: its key sits above it, under a four-line title
    fin = panel_e(E_, D)
    L.text(146.0, 74.4, "filled, line 0; open, line 1;\ndotted, the starting share", size=SMALL, color=ns.INK2,
           linespacing=1.1)      # v36: the two lines per model and the reference line, named
    if fin is None:
        t.set_text("**Frontier model.** With a frontier model, does\nevolution keep the coordinator?")
    else:
        fa, ff = fin.get(ARGON), fin.get(FLASH)
        G_ = D["G"]
        done = all(len(ys) >= G_ and ys[G_ - 1] is not None for m_ in D["frontier"]["data"].values()
                   for ys in m_.values()) and fa is not None and ff is not None
        if not done:
            msg = "**Frontier model.** With a frontier model, does\nevolution keep the coordinator?\n(partial results)"
        elif fa is not None and ff is not None and fa >= 0.5 and ff <= 0.1:
            F = D["frontier"]
            nl = {len(v) for v in F["data"].values()}
            per = WORDS[nl.pop()] + " lines per model" if len(nl) == 1 else "lines per model"
            pat = F.get("pattern")
            outcome = "mixed" if pat and pat[1] else (f"pattern {pat[0]}" if pat else "not yet stated")
            msg = "**Frontier model.** Argon lines\nkept more coordinator genomes"   # v22: size, lines, outcome to legend
            assert per and outcome
        elif fa is not None and ff is not None and fa <= 0.1 and ff <= 0.1:
            msg = "**Frontier model.** Even with a frontier model,\nevolution removed the coordinator"
        elif fa is not None and ff is not None and fa >= 0.5 and ff >= 0.5:
            msg = "**Frontier model.** Evolution kept the coordinator\nwith both models"
        else:
            msg = "**Frontier model.** Final share of coordinator genomes:\n" + ", ".join(
                f"{m_.split()[-1] if 'Argon' in m_ else 'Flash-Lite'} {v:.2f}" for m_, v in fin.items()
                if v is not None)
        t.set_text(msg)
    ns.lint(fig)
    ns.save(fig, a.out, outdir=a.outdir or None, tight=False)


if __name__ == "__main__":
    main()
