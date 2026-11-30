"""Fig. 7 of the Nature draft: the level of selection mattered little for these teams.

Every plotted value and every number in a title is parsed from experiments/RESULTS_NC.md; no number is typed by hand.
  a  the four life cycles (schematic): individual (I), group (G), kin (K) and random (R) selection; teams, drones,
     generations and migration are parsed from the intro of "## Levels of selection: natural, group and kin selection"
  b  the measured dilemma: effect of a drone's own gene on its credit against the effect of its teammates' genes
     (contextual analysis in the evolution episodes of I, G and R; primary split credit): the costless share gene
     ("Secondary measures") and the costly share and help genes ("Measured dilemma (contextual analysis)")
  c  final frequency of the cooperative gene under I, G, K and R: the costless study split by gene (share and help,
     replicates 0-4: runs from the per-gene list of "Secondary measures" (amendment A2), bars the generation-8 share and
     help frequencies of "Trajectories", checked against each other and against the per-replicate mean cooperation of
     "Primary tests"), the registered costly share arm and the exploratory costly help arm (every run, generation 8 of
     the trajectory tables)
  d  held-out team score of the final populations by regime, and the anchors (all cooperative, all selfish,
     coordinator), for each study   costless "Held-out team scores"; costly arms' held-out tables
v7 redesign: a is drawn in the language of Fig. 1's selection box (teams as circles of drones; a drone with the
cooperative gene in Fig. 1's colour for 'drone shares its finds', a selfish one in grey; rings and crosses for what
is copied and what is lost) on pastel cards; c shows bars (means) with one point per run; in d the all-cooperative
anchor, which is hand-made Mosaic, is highlighted in the Mosaic colour.
Parsers: scripts/nature_fig_selection.py (section, sub, rows, ci and the costly section's parser).
Style: scripts/nature_style.py (183 mm wide; black text, keylines). Regime colours (Wong 2011) as scripts/nc_levels.py.

v30 (co-author feedback): c names the four life cycles in one legend line instead of I/G/K/R under every bar group;
one text size for ticks and labels.

  python3 scripts/nature_fig7_levels.py [--results path] [--out name] [--outdir dir]
"""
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

REG = FS.REG
RCOL = FS.RCOL
RNAME = {"I": "Individual (I)", "G": "Group (G)", "K": "Kin (K)", "R": "Random (R)"}
NUM = FS.NUM
MINUS = "−"
SMALL = 5.8                # v30: one size for ticks and in-plot text (titles and axis labels 6.5, letters 8)


def sg(v, d=2):
    return f"{v:+.{d}f}".replace("-", MINUS)


# ----------------------------------------------------------------------------- parsing
def parse(res):
    D = FS.parse(res)
    assert D["cost"] and {"share", "help"} <= set(D["cost"]["arms"]), "the costly study's arms are missing"
    L = FS.section(res, FS.LEV)
    intro = L.split("\n### ")[0]
    m = re.search(r"(\d+) teams of (\d+) drones, (\d+) evaluated generations", intro)
    D["teams"], D["size"], D["gens"] = (int(x) for x in m.groups())
    D["migr"] = int(re.search(r"teams copied with (\d+)% migration", intro).group(1))
    # the costless study's final cooperation (mean of the share and help genes) per replicate of the primary tests
    pt = FS.sub(L, "### Primary tests")
    fin = {}
    for rg in REG:
        m = re.search(rf"\b{rg} final cooperation ((?:{NUM}, )*{NUM})", pt)
        fin[rg] = [float(x) for x in m.group(1).split(", ")]
        assert abs(np.mean(fin[rg]) - D["cl_traj"][rg][-1]) < 0.0015, (rg, fin[rg], D["cl_traj"][rg])
    D["cl_final"] = fin
    # the costless study by gene: runs (two decimals, "Secondary measures") and their means (generation 8 of the
    # trajectories, three decimals); the mean of the two genes in each run is the run's mean cooperation
    sec = FS.sub(L, "### Secondary measures")
    m = re.search(r"final frequency of each free gene \(generation 8\), per replicate: ([^\n]*?)\. Differences", sec)
    gene = {g: {} for g in ("share", "help")}
    for rg, sh, he in re.findall(rf"\b(I|G|K|R) share ((?:{NUM}, )*{NUM}), help ((?:{NUM}, )*{NUM})", m.group(1)):
        gene["share"][rg] = [float(x) for x in sh.split(", ")]
        gene["help"][rg] = [float(x) for x in he.split(", ")]
    traj = FS.sub(L, "### Trajectories (mean over replicates)")
    gmean, cur = {"share": {}, "help": {}}, None
    for r in FS.rows(traj):
        if len(r) == 11 and r[1] != "measure":
            cur = r[0].split()[0] if r[0] else cur
            for g in gmean:
                if cur in REG and r[1] == f"{g} frequency":
                    gmean[g][cur] = float(r[10])
    for rg in REG:
        for g in gene:
            assert len(gene[g][rg]) == len(fin[rg]) and abs(np.mean(gene[g][rg]) - gmean[g][rg]) < 0.006, (g, rg)
        for a, b, c in zip(gene["share"][rg], gene["help"][rg], fin[rg]):
            assert abs((a + b) / 2 - c) < 0.006, (rg, a, b, c)
    D["cl_gene"], D["cl_gene_mean"] = gene, gmean
    # the per-gene contrasts with individual selection (exploratory, two-sided): none excludes 0, so "selecting
    # individuals did not clearly lower cooperation" holds for each gene as well as for their mean (P1, P2)
    D["cl_gene_I"] = {}
    for r in FS.rows(sec):
        if len(r) == 5 and r[0] in ("share", "help") and r[1] in ("I - G", "I - R"):
            D["cl_gene_I"][(r[0], r[1])] = FS.ci(r[2])
    assert len(D["cl_gene_I"]) == 4, D["cl_gene_I"]
    D["cl_P1"] = D["cl_tests"]["P1"]
    for cn, arm in D["cost"]["arms"].items():
        for rg in REG:
            runs = arm["runs"][rg]
            assert abs(np.mean([r[-1] for r in runs]) - arm["mean"][rg][-1]) < 0.0015, (cn, rg)
    return D


def gene_studies(D):
    """panel c: the costless study split by gene (runs and the trajectory means), then the costly arms"""
    out = [{"name": f"Costless: {g}", "kind": "registered", "costly": False, "final": D["cl_gene"][g],
            "mean": D["cl_gene_mean"][g], "P1": D["cl_P1"]} for g in ("share", "help")]
    for st in studies(D)[1:]:
        out.append(dict(st, name=st["name"], costly=True, mean={rg: np.mean(v) for rg, v in st["final"].items()}))
    return out


def studies(D):
    """(name, kind, final gene per regime and run, held-out per regime, anchors, P1 verdict) per study"""
    out = [{"name": "Costless:\nshare and help", "short": "Costless: both genes", "kind": "registered", "final": D["cl_final"],
            "held": D["cl_held"], "anchor": D["cl_anchor"], "P1": D["cl_P1"]}]
    for cn in ("share", "help"):
        a = D["cost"]["arms"][cn]
        out.append({"name": f"Costly: {cn}", "short": f"Costly: {cn}", "kind": a["kind"],
                    "final": {rg: [r[-1] for r in a["runs"][rg]] for rg in REG}, "held": a["held"],
                    "anchor": a["anchor"], "P1": a["tests"].get("P1", "")})
    return out


def anchor(A, which):
    keys = {"coop": ("pure cooperative (= hand-made Mosaic)", "all cooperative (= hand-made Mosaic)"),
            "selfish": ("pure selfish", "all selfish"), "coord": ("hand-made coordinator",)}[which]
    for k in keys:
        if k in A and A[k]:
            return A[k]
    raise KeyError(which)


# ----------------------------------------------------------------------------- a: the four life cycles
def team(ax, x, y, genes, col, w, h, lw=0.5, ring=None, ring_col=None, ring_ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={h * 0.3}", fc="white",
                                ec=col, lw=lw, zorder=3))
    n = len(genes)
    xs = x + w * (np.arange(n) + 0.5) / n
    for k, (xx, g) in enumerate(zip(xs, genes)):
        ax.plot([xx], [y + h / 2], "o", ms=2.3, mfc=ns.INK if g else "white", mec=ns.INK, mew=0.5, zorder=5)
        if ring is not None and k in ring:
            ax.plot([xx], [y + h / 2], "o", ms=4.6, mfc="none", mec=ring_col, mew=0.8, zorder=6, ls="none")


COOP, SELF = "#E0A100", "#B9B9B9"         # Fig. 1: 'drone shares its finds' and 'does not'


def team_c(cv, cx, cy, r, genes, ring=None, cross=False, col=None, drones=None, z=4):
    """a team as a circle of four drones (Fig. 1's selection box); ring: a team copied (circle in col); drones:
    indices of drones copied (ringed in col)"""
    P.circle(cv, cx, cy, r, fill="white", edge=P.FAINT, lw=0.4, z=z)
    for k, ((dx, dy), g) in enumerate(zip(((-1, -1), (1, -1), (-1, 1), (1, 1)), genes)):
        P.circle(cv, cx + dx * r * 0.42, cy + dy * r * 0.42, r * 0.26, fill=COOP if g else SELF, z=z + 0.2)
        if drones and k in drones:
            P.circle(cv, cx + dx * r * 0.42, cy + dy * r * 0.42, r * 0.42, fill=None, edge=col, lw=0.7, z=z + 0.3)
    if ring:
        P.circle(cv, cx, cy, r + 0.55, fill=None, edge=col, lw=0.9, z=z + 0.3)
    if cross:
        P.cross(cv, cx, cy, r * 0.75, P.INK, 0.6)


def panel_a(L, x, y, w, h, D):
    """a: the four life cycles, one card each"""
    L.bg(x, y, w, h, fill=P.BG_A)
    cv = L.canvas(x, y, w, h)
    up = [[1, 1, 0, 1], [0, 1, 0, 0], [1, 0, 1, 1]]
    clon = [[1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1]]
    spec = {
        "I": ("drones copied by\ntheir own rescues", up, dict(drones={0: [2], 1: [1], 2: [3]}),
              "offspring form new\nteams at random", [[1, 0, 1, 0], [1, 1, 0, 1], [0, 1, 1, 0]]),
        "G": ("mixed teams copied\nby team score", up, dict(win=0, lose=1),
              f"{D['migr']}% of drones move\nbetween teams", [[1, 1, 0, 1], [1, 1, 0, 1], [1, 0, 1, 1]]),
        "K": ("clonal teams copied\nby team score", clon, dict(win=0, lose=1),
              "clonal teams copied", [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]),
        "R": ("drones copied\nat random", up, dict(drones={0: [2], 1: [0], 2: [1]}),
              "offspring form new\nteams at random", [[0, 1, 0, 0], [1, 0, 1, 1], [0, 1, 1, 0]]),
    }
    cw = (w - 2.0 - 3 * 1.6) / 4
    r = 2.4
    for i, rg in enumerate(REG):
        x0 = 1.0 + i * (cw + 1.6)
        col = RCOL[rg]
        P.box(cv, x0, 1.0, cw, h - 2.0, fill="white", edge=P.tint(col, 0.55), r=1.0, z=0.5)
        P.circle(cv, x0 + 2.4, 3.8, 0.9, fill=col, z=3)
        P.text(cv, x0 + 3.8, 3.8, RNAME[rg], SMALL, bold=True, va="center")
        sel, before, how, after, after_g = spec[rg]
        cy0, cy1 = 10.6, h - 9.8
        xs = [x0 + cw / 2 + (k - 1) * (2 * r + 2.2) for k in range(3)]
        for k, g in enumerate(before):
            team_c(cv, xs[k], cy0, r, g, ring=how.get("win") == k, cross=how.get("lose") == k, col=col,
                   drones=how.get("drones", {}).get(k))
        P.arrow(cv, [(x0 + 3.0, cy0 + r + 1.4), (x0 + 3.0, cy1 - r - 1.4)], col, 0.9, head=3.0)
        P.text(cv, x0 + 4.6, (cy0 + cy1) / 2, sel, SMALL, va="center", ls=1.1)
        for k, g in enumerate(after_g):
            team_c(cv, xs[k], cy1, r, g)
        P.text(cv, x0 + cw / 2, h - 4.4, after, SMALL, P.MUTED, ha="center", va="center", ls=1.08)
    return COOP, SELF


# ----------------------------------------------------------------------------- b: the measured dilemma
def panel_b(ax, D):
    dil = D["cost"]["dil"]
    pts = [("Costless: share", D["cl_dil_evo"], "o", False),
           ("Costly: share", dil[("share", "evolution")][:2], "s", True),
           ("Costly: help", dil[("help", "evolution")][:2], "^", True)]
    xs = [v for _, (o, t), _, _ in pts for v in o[1:]]
    ys = [v for _, (o, t), _, _ in pts for v in t[1:]]
    xl = (min(xs) - 0.12, max(max(xs) + 0.3, 0.42))
    yl = (min(min(ys) - 0.2, -0.15), max(ys) + 0.3)
    ns.regime(ax, xl[0], 0, 0, yl[1], ns.TINT["local"])
    ax.axhline(0, color=ns.INK3, lw=0.5, zorder=1)
    ax.axvline(0, color=ns.INK3, lw=0.5, zorder=1)
    ax.text(xl[0] + 0.03, 0.03, "Social dilemma", fontsize=SMALL,
            fontweight="bold", va="bottom", ha="left", linespacing=1.12, zorder=7)
    labs = ["Costless:\nshare", "Costly:\nshare", "Costly:\nhelp"]
    # check round 2: the help label on two lines, up and to the right of its marker, so that its keyline meets the
    # marker from the side instead of running down the vertical interval (it sat on the interval's top end)
    at = [(0.13, 0.17), (0.07, 0.68), (-0.27, 0.95)]
    for (lab, (o, t), mk, filled), lab2, (lx, ly) in zip(pts, labs, at):
        ax.plot([o[1], o[2]], [t[0]] * 2, color=ns.INK, lw=0.7, zorder=3)
        ax.plot([o[0]] * 2, [t[1], t[2]], color=ns.INK, lw=0.7, zorder=3)
        ax.plot([o[0]], [t[0]], marker=mk, ms=3.8, color=ns.INK, mfc=ns.INK if filled else "white", mec=ns.INK,
                mew=0.8, zorder=4, lw=0)
        ns.label(ax, (o[0], t[0]), lab2, xytext=(lx, ly), size=SMALL, va="center")
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_xlabel("Own gene: effect on the actor's\ncredit (victims rescued)", linespacing=1.1)
    ax.set_ylabel("Teammates' genes: effect on a\ndrone's credit (victims rescued)", linespacing=1.1)
    ok = (pts[0][1][0][1] <= 0 <= pts[0][1][0][2]
          and all(o[2] < 0 and t[1] > 0 for _, (o, t), _, _ in pts[1:]))
    return ok


# ----------------------------------------------------------------------------- c: final gene frequency
def swarm(v, sx, sy, d=0.9, half=0.3):
    """horizontal offsets (data units) for the run markers: the even spread in run order used before, except that a
    marker that would overlap one already placed (tied runs, e.g. several at 1.00) moves to the nearest free offset
    within +-half; d: marker diameter in mm; sx, sy: mm per data unit"""
    v = np.asarray(v, float)
    n = len(v)
    pref = (np.arange(n) - (n - 1) / 2) * (0.5 / max(n - 1, 1))
    grid = np.arange(-half, half + 1e-9, d / sx / 4)
    out = np.zeros(n)
    for i in range(n):
        def free(c):
            return all(((c - out[j]) * sx) ** 2 + ((v[i] - v[j]) * sy) ** 2 >= (0.95 * d) ** 2 for j in range(i))
        cands = [pref[i]] + sorted(grid, key=lambda c: abs(c - pref[i]))
        out[i] = next((c for c in cands if free(c)), pref[i])
    return out


def panel_c(ax, S, D):
    ax.axhline(0.5, color=ns.INK3, lw=0.5, ls=(0, (1.2, 1.4)), zorder=1)
    ticks, labs = [], []
    step = 4.8
    xr_ = (len(S) - 1) * step + 3
    bb = ax.get_position()
    fw, fh = ax.figure.get_size_inches() * 25.4
    sx = bb.width * fw / (xr_ + 2.2 + 0.7)          # mm per data unit, for the limits set below
    sy = bb.height * fh / 1.06
    for s, st in enumerate(S):
        for r, rg in enumerate(REG):
            x = s * step + r
            v = st["final"][rg]
            jit = swarm(v, sx, sy)          # check round 2: tied runs side by side (they overlapped at 1.00)
            ax.bar(x, st["mean"][rg], width=0.72, color=P.tint(RCOL[rg], 0.62), edgecolor=RCOL[rg], lw=0.6, zorder=2)
            ax.plot(x + jit, v, "o", ms=2.1, mfc="white", mec=RCOL[rg], mew=0.6, zorder=3)
            # v28: 95% bootstrap interval of the mean over runs (percentile, 10,000 resamples, fixed seed)
            rng = np.random.default_rng(0)
            vv = np.asarray(v, float)
            bs = vv[rng.integers(0, len(vv), (10000, len(vv)))].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            ax.plot([x, x], [lo, hi], color=ns.INK, lw=0.7, zorder=4, solid_capstyle="butt")
            ticks.append(x)
            labs.append(rg)
        ax.text(s * step + 1.5, -0.06, st["name"] + f"\n{len(st['final']['I'])} runs", ha="center", va="top",
                fontsize=SMALL, linespacing=1.12, transform=ax.transData)
    xr = (len(S) - 1) * step + 3                     # the last cluster's R
    ax.text(xr + 1.95, 0.5 + 0.015, "start", ha="right", va="bottom", fontsize=SMALL, color=ns.INK2)
    # v30 (feedback item 19): one legend line names the four life cycles; no repeated I/G/K/R under the bars
    ax.set_xticks([])
    from matplotlib.patches import Rectangle
    hs = [Rectangle((0, 0), 1, 1, fc=P.tint(RCOL[rg], 0.62), ec=RCOL[rg], lw=0.6) for rg in REG]
    ax.legend(hs, [RNAME[rg] for rg in REG], loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=4, fontsize=SMALL,
              handlelength=1.1, handletextpad=0.45, columnspacing=1.4, frameon=False, borderaxespad=0.0)
    ax.set_xlim(-0.7, xr + 2.2)
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])  # check round 2: "0.00" too, as the others
    ax.set_ylabel("Final frequency of\nthe cooperative gene", linespacing=1.1)
    ax.spines["bottom"].set_visible(False)
    # the title: only clonal teams raised the costly genes (kin highest in both costly arms), and selecting individuals
    # did not clearly lower cooperation (no registered P1 held; no per-gene I contrast excludes 0)
    costly = [st for st in S if st["costly"]]
    assert len(costly) == 2 and len(S) == 4
    kin = [st["mean"]["K"] for st in costly]
    others = [max(st["mean"][rg] for rg in "IGR") for st in costly]
    gene_i = all(lo <= 0 <= hi for _, lo, hi in D["cl_gene_I"].values())
    return all(k > o for k, o in zip(kin, others)) and not any(st["P1"] == "supported" for st in S) and gene_i


# ----------------------------------------------------------------------------- d: held-out team score
def panel_d(axs, S):
    rows = [(rg, RNAME[rg]) for rg in REG] + [None, ("coop", "All cooperative (Mosaic)"), ("selfish", "All selfish"),
                                              ("coord", "Coordinator")]
    lo_all, hi_all, spread, above = [], [], [], True
    for st in S:
        for rg in REG:
            (m, lo, hi), runs = st["held"][rg]
            lo_all += [lo] + runs
            hi_all += [hi] + runs
        for k in ("coop", "selfish", "coord"):
            a = anchor(st["anchor"], k)
            lo_all.append(a[1])
            hi_all.append(a[2])
        means = [st["held"][rg][0][0] for rg in REG]
        spread.append(100 * (max(means) - min(means)))
        above &= min(means) > anchor(st["anchor"], "selfish")[0]
    xl = (np.floor(100 * min(lo_all) / 5) * 5 - 1, np.ceil(100 * max(hi_all) / 5) * 5 + 1)
    for j, (ax, st) in enumerate(zip(axs, S)):
        y = 0.0
        for row in rows:
            if row is None:
                y -= 0.5
                continue
            key, lab = row
            if key in REG:
                (m, lo, hi), runs = st["held"][key]
                c = RCOL[key]
                ax.plot([100 * lo, 100 * hi], [y, y], color=c, lw=0.9, solid_capstyle="butt", zorder=3)
                ax.plot([100 * r for r in runs], [y] * len(runs), "o", ms=1.5, color=c, alpha=0.6, mew=0, zorder=3)
                ax.plot([100 * m], [y], "o", ms=3.4, color=c, mew=0, zorder=4)
            else:
                m, lo, hi = anchor(st["anchor"], key)
                mk = {"coop": "D", "selfish": "s", "coord": "o"}[key]
                c = {"coop": ns.COL["Mosaic"], "selfish": ns.INK2, "coord": ns.COL["coordinator"]}[key]
                if key == "coop":
                    ax.axhspan(y - 0.45, y + 0.45, color=P.MOSAIC_BAND, lw=0, zorder=0)
                ax.plot([100 * lo, 100 * hi], [y, y], color=c, lw=0.9 if key == "coop" else 0.8,
                        solid_capstyle="butt", zorder=3)
                ax.plot([100 * m], [y], marker=mk, ms=3.8 if key == "coop" else 3.4,
                        mfc=c if key == "coop" else "white", mec=c, mew=0.8, lw=0, zorder=4)
            if j == 0:
                tt = ax.text(-0.06, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center",
                             fontsize=SMALL)
                if key == "coop":
                    tt.set_color(ns.COL["Mosaic"])
                    tt.set_fontweight("bold")
            y -= 1.0
        ax.set_ylim(y + 0.5, 0.6)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlim(*xl)
        ax.set_xticks([t for t in range(int(np.ceil(xl[0] / 10) * 10), int(xl[1]) + 1, 20)])
        ax.text(0.5, 1.02, st["short"],
                transform=ax.transAxes, ha="center", va="bottom", fontsize=SMALL, linespacing=1.1)
    axs[1].set_xlabel("Held-out victims rescued (%)")
    return max(spread), above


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
    ap.add_argument("--out", default="nat_fig7_levels")
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    D = parse(Path(a.results).read_text())
    S = studies(D)
    ns.apply()
    plt.rcParams.update({"xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "legend.fontsize": SMALL})
    W, H = ns.DOUBLE, 122 * ns.MM
    fig = plt.figure(figsize=(W, H))
    T1, T2 = 0.985, 0.47
    head(fig, 0.008, T1, "a", f"**Setup.** Four life cycles ({D['teams']} teams of {D['size']} drones, "
                              f"{D['gens']} generations)")
    L = P.Layout(fig, W / ns.MM, H / ns.MM)
    coop, self_ = panel_a(L, 1.0, 7.5, 117.0, 44.0, D)
    kc = L.canvas(70.0, 2.4, 50.0, 3.0)
    for k, (c_, lab) in enumerate(((coop, "cooperative gene (shares or helps)"), (self_, "selfish"))):
        xk = 0.8 + k * 37.0
        P.circle(kc, xk, 1.5, 0.85, fill=c_, z=3)
        P.text(kc, xk + 1.6, 1.5, lab, SMALL, va="center")
    # v36: the rings and crosses of a, named once under the four cards
    L.text(2.0, 53.4, "ringed, a team or drone copied; crossed, a team removed; not every drone or team is drawn",
           size=SMALL, color=ns.INK2)
    t = head(fig, 0.665, T1, "b", "")
    B = fig.add_axes([0.765, 0.585, 0.215, 0.33])     # check round 1: 3.7 mm taller, less air under the title
    ok = panel_b(B, D)
    assert ok, "panel b's title no longer matches the data"
    # v20: the costless study found no detectable cost (v16: "that the costless study lacked")
    t.set_text("**Dilemma.** Costly worlds created a social dilemma")
    L.text(127.0, 5.4, "lines, 95% intervals; filled, costly worlds; open, costless;\nlabels, world and gene", size=SMALL,
           linespacing=1.1,
           color=ns.INK2)               # v36
    t = head(fig, 0.008, T2, "c", "")
    # check round 1: c's zero line (its axes start 0.03 below zero) on d's axis line
    C = fig.add_axes([0.075, 0.10 - 0.275 * 0.03 / 1.06, 0.43, 0.275])
    ok = panel_c(C, gene_studies(D), D)
    assert ok, "panel c's title no longer matches the data"
    t.set_text("**Costly genes.** Clonal teams raised the costly genes most")
    L.text(5.0, 69.2, "bars, means over runs; circles, runs; black lines, 95% confidence "
           "intervals; dotted, start", size=SMALL, color=ns.INK2)      # v36
    t = head(fig, 0.53, T2, "d", "")
    ds = [fig.add_axes([0.67 + k * 0.11, 0.10, 0.095, 0.275]) for k in range(3)]
    spread, above = panel_d(ds, S)
    assert above
    t.set_text(f"**Team scores.** Held-out scores differed by at most {spread:.1f} points across levels")
    L.text(101.0, 69.2, "large marker and line, mean and 95% interval; small dots, runs; shaded, Mosaic",
           size=SMALL, color=ns.INK2)   # v36   # v22: rest to the legend
    ns.lint(fig)
    ns.save(fig, a.out, outdir=a.outdir or None, tight=False)


if __name__ == "__main__":
    main()
