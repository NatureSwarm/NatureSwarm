"""Fig. 6 of the Nature draft: selection on whole teams favours local rules, and the level of selection matters little
while sharing costs the sharer nothing.

Every plotted value is parsed from experiments/RESULTS_NC.md:
  "## Supplementary visual results", "Evolution: gene trajectories"   a, b (genomes per generation and line)
  "## Evolution across regimes", "## Robustness checks ..." (check B) c (held-out winners against the coordinator)
  "## Levels of selection: natural, group and kin selection"          d, e, f (the costless study)
  "## Levels of selection when cooperation is costly"                 d, e, f (the costly study, when present)
Style: scripts/nature_style.py. Regime colours follow the two levels-of-selection figures (Wong 2011).

  python3 scripts/nature_fig_selection.py [--results path] [--out name] [--outdir dir]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nature_style as ns  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SUPP = "## Supplementary visual results"
EVO = "## Evolution across regimes"
CHK = "## Robustness checks: a stronger coordinator and a second model for evolution"
LEV = "## Levels of selection: natural, group and kin selection"
COST = "## Levels of selection when cooperation is costly"
REG = ["I", "G", "K", "R"]
RCOL = {"I": "#D55E00", "G": "#0072B2", "K": "#009E73", "R": "#8a8a8a"}     # as scripts/nc_levels.py
RLS = {"I": "-", "G": (0, (4, 1.6)), "K": (0, (4, 1.2, 1, 1.2)), "R": (0, (1, 1.2))}
RNAME = {"I": "I, individual", "G": "G, group", "K": "K, kin (clonal)", "R": "R, random"}
NUM = r"[+-]?\d+(?:\.\d+)?"


def section(res, head):
    if head not in res:
        return None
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


def ci(s):
    m = re.search(rf"({NUM}) \[({NUM}), ({NUM})\]", s)
    return tuple(float(x) for x in m.groups()) if m else None


def parse(res):
    D = {}
    # a, b: genomes per generation and line (central / Mosaic / Mosaic with contact relay / Mosaic with fading)
    sv = section(res, SUPP)
    g = sub(sv, "### Evolution: gene trajectories")
    D["lines"] = []
    for r in rows(g):
        if len(r) == 8 and r[0] in ("R0", "R1", "R2"):
            counts = [tuple(int(x) for x in c.split("/")) for c in r[3:8]]
            D["lines"].append({"regime": r[0], "model": r[1], "line": r[2], "counts": counts})
    # c: held-out line winners against the coordinator
    E = section(res, EVO)
    for r in rows(sub(E, "### Pre-registered primary tests")):
        if r[0] in ("P4-R1", "P4-R2"):
            D[r[0]] = ci(r[3])
    held = sub(E, "### Held-out test: fraction rescued by regime and design")
    D["held"] = {}
    for r in rows(held.split("Rank of each design")[0]):
        if len(r) == 4 and r[0] != "design":
            D["held"][r[0]] = [ci(x)[0] for x in r[1:4]]
    C = section(res, CHK)
    for r in rows(sub(C, "### Check B: pre-registered predictions")):
        if r[0] == "B3":
            D["B3"] = ci(r[2])
    # d, e, f: the costless study
    L = section(res, LEV)
    traj = sub(L, "### Trajectories (mean over replicates)")
    D["cl_traj"], cur = {}, None
    for r in rows(traj):
        if len(r) == 11 and r[1] != "measure":
            if r[0]:
                cur = r[0].split()[0]
            if cur in REG and r[1] == "cooperation":
                D["cl_traj"][cur] = [float(x) for x in r[2:11]]
    ho = sub(L, "### Held-out team scores (frozen final populations)")
    D["cl_held"], D["cl_anchor"] = {}, {}
    for r in rows(ho.split("Extended held-out worlds")[0]):
        if len(r) == 5 and r[0] != "population":
            k = r[0].split()[0]
            if k in REG:
                D["cl_held"][k] = (ci(r[1]), [float(x) for x in r[2].split(",")])
            elif r[0].startswith("anchor"):
                D["cl_anchor"][r[0].replace("anchor: ", "")] = ci(r[1])
    sec = sub(L, "### Secondary measures")
    m = re.search(rf"share own ({NUM}) \[({NUM}), ({NUM})\], teammates ({NUM}) \[({NUM}), ({NUM})\]", sec)
    D["cl_dil_evo"] = (tuple(float(x) for x in m.groups()[:3]), tuple(float(x) for x in m.groups()[3:]))
    dl = sub(L, "### Measured social dilemma (contextual analysis, C1 randomized teams)")
    D["cl_dil_rand"] = {r[0]: (ci(r[1]), ci(r[2])) for r in rows(dl) if r[0] in ("share", "help", "relay")}
    pt = sub(L, "### Primary tests")
    D["cl_tests"] = {r[0]: r[-1] for r in rows(pt) if re.fullmatch(r"P\d", r[0])}
    # the costly study, when its section exists
    S = section(res, COST)
    D["cost"] = None
    if S:
        D["cost"] = parse_costly(S)
    return D


def parse_costly(S):
    out = {"dil": {}, "arms": {}}
    if "### Measured dilemma (contextual analysis)" in S:
        for r in rows(sub(S, "### Measured dilemma (contextual analysis)")):
            if len(r) == 7 and r[0] != "candidate" and r[2].startswith("split"):
                out["dil"][(r[0], "evolution" if r[1].startswith("evolution") else "randomized")] = (ci(r[3]),
                                                                                                    ci(r[4]), r[5])
    for m in re.finditer(r"### Evolution, (registered|exploratory) arm: (\w+)", S):
        kind, cn = m.group(1), m.group(2)
        j = S.find("\n### ", m.end())
        blk = S[m.start():j if j > 0 else None]
        arm = {"kind": kind, "runs": {}, "mean": {}, "held": {}, "anchor": {}, "tests": {}}
        for r in rows(blk):
            if len(r) == 12 and r[0] == cn and r[1] in REG:
                vals = [float(x) for x in r[3:12] if x != "-"]
                if r[2].startswith("run"):
                    arm["runs"].setdefault(r[1], []).append(vals)
                elif r[2] == "mean":
                    arm["mean"][r[1]] = vals
            if len(r) == 6 and r[0] == cn:
                if r[1].startswith("anchor"):
                    arm["anchor"][r[1].replace("anchor: ", "")] = ci(r[2])
                else:
                    k = r[1].split()[0]
                    if k in REG:
                        arm["held"][k] = (ci(r[2]), [float(x) for x in r[3].split(",")])
            if len(r) == 10 and re.fullmatch(r"P\d", r[0]):
                arm["tests"][r[0]] = r[-1]
        out["arms"][cn] = arm
    return out


# ----------------------------------------------------------------------------- a, b: heatmaps of the populations
def line_rows(D):
    order = [("R0", "Gemini 2.5 Flash-Lite"), ("R1", "Gemini 2.5 Flash-Lite"), ("R1", "Gemini 3.1 Flash-Lite"),
             ("R2", "Gemini 2.5 Flash-Lite")]
    out = []
    for rg, m in order:
        for L in D["lines"]:
            if L["regime"] == rg and L["model"] == m:
                out.append(L)
    return out


COND = {"R0": "8 drones", "R1": "64 drones", "R2": "base fails"}


def panel_ab(ax, D, which):
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    L = line_rows(D)
    k = 0 if which == "central" else 2
    M = np.array([[c[k] for c in x["counts"]] for x in L], float)
    hue = ns.COL["coordinator"] if which == "central" else ns.COL["evolved"]
    cmap = LinearSegmentedColormap.from_list(which, ["#f4f4f4", hue])
    labs = [f"{COND[x['regime']]}, Gemini 3.1" if "3.1" in x["model"] else f"{COND[x['regime']]}, line {x['line']}"
            for x in L]
    ns.heatmap(ax, M, cmap, Normalize(0, 10), row_labels=labs if which == "central" else None,
               col_labels=[str(g) for g in range(M.shape[1])], annotate=[[f"{int(v)}" for v in r] for r in M],
               size=5.4, light_text=0.55)
    for y in (1.5, 4.5):
        ax.axhline(y, color="white", lw=2.0)
    ax.set_xlabel("Generation")
    ax.tick_params(axis="y", labelsize=5.6)
    ax.set_title("Central genomes (of 10)" if which == "central" else "With neighbour-only relay (of 10)",
                 fontsize=5.8, loc="left", pad=3, color=ns.INK, fontweight="normal")


# ----------------------------------------------------------------------------- c: held-out winners minus the coordinator
def ns_sg(v, d=1):
    return f"{v:+.{d}f}".replace("-", "−")


def panel_c(ax, D):
    H = D["held"]
    coord = H["coordinator"]
    win = {i: [v[i] for k, v in H.items() if f"winner R{i}/" in k] for i in range(3)}
    r0 = 100 * (np.mean(win[0]) - coord[0])
    rows_ = [("8 drones", (r0, None, None)), ("64 drones", tuple(100 * x for x in D["P4-R1"])),
             ("64 drones, Gemini 3.1", tuple(100 * x for x in D["B3"])),
             ("Base fails", tuple(100 * x for x in D["P4-R2"]))]
    ns.zero(ax, axis="x")
    c = ns.COL["evolved"]
    for i, (lab, (m, lo, hi)) in enumerate(rows_):
        y = len(rows_) - 1 - i
        if lo is not None:
            ax.plot([lo, hi], [y, y], color=c, lw=0.9, solid_capstyle="butt")
        ax.plot([m], [y], marker="D", ms=3.6, color=c, mfc=c if lo is not None else "white", mec=c, mew=0.8, lw=0)
        ax.text(-0.04, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=5.8)
        ax.text((m if lo is None else hi) + 1.0, y, ns_sg(m) + ("" if lo is None else " *"), fontsize=5.5,
                va="center", ha="left")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.7, len(rows_) - 0.3)
    ax.set_xlim(-3, 30)
    ax.set_xlabel("Line winners minus the coordinator (points)")
    ax.text(1.0, 1.0, "*, pre-registered, both tests; open, descriptive", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=5.2, color=ns.INK2)


# ----------------------------------------------------------------------------- d: the measured dilemma
def panel_d(ax, D):
    xl, yl = (-1.15, 0.85), (-0.75, 1.45)
    ax.add_patch(plt.Rectangle((xl[0], 0), -xl[0], yl[1], fc=ns.TINT["local"], ec="none", zorder=0))
    ax.axhline(0, color=ns.INK3, lw=0.5, zorder=1)
    ax.axvline(0, color=ns.INK3, lw=0.5, zorder=1)
    ax.text(-0.9, yl[1] - 0.04, "Social dilemma:\ncostly to the actor,\ngood for teammates", fontsize=5.4,
            fontweight="bold", va="top", ha="left", linespacing=1.15)
    ax.text(xl[1] - 0.03, yl[1] - 0.04, "No cost to\nthe actor", fontsize=5.4, fontweight="bold", va="top",
            ha="right", linespacing=1.15)
    pts = [("Share, costless\n(evolution)", D["cl_dil_evo"], ns.INK, "o", True, (0.31, -0.06))]
    lab_at = {("share", "evolution"): (0.08, 0.12), ("help", "evolution"): (0.10, 0.12),
              ("relay", "randomized"): (0.06, -0.12), ("help", "randomized"): (-0.62, -0.20),
              ("share", "randomized"): (0.06, -0.24)}
    if D["cost"]:
        for (cn, src), (o2, t2, _) in D["cost"]["dil"].items():
            lab = f"{cn.capitalize()}, costly\n({'evolution' if src == 'evolution' else 'premise teams'})"
            pts.append((lab, (o2, t2), ns.COL["Mosaic"], "s", src == "evolution", lab_at[(cn, src)]))
    for lab, (o_, t_), c, mk, filled, (dx, dy) in pts:
        ax.plot([o_[1], o_[2]], [t_[0]] * 2, color=c, lw=0.6, zorder=3, alpha=0.9)
        ax.plot([o_[0]] * 2, [t_[1], t_[2]], color=c, lw=0.6, zorder=3, alpha=0.9)
        ax.plot([o_[0]], [t_[0]], marker=mk, ms=3.6, color=c, mfc=c if filled else "white", mec=c, mew=0.8, zorder=4,
                lw=0)
        if lab.startswith("Relay"):                    # crowded corner: one line with a leader line
            ns.label(ax, (o_[0], t_[0]), lab.replace("\n", " "), xytext=(-0.30, 1.02), size=5.2)
            continue
        ax.text(o_[0] + dx, t_[0] + dy, lab, fontsize=5.2, ha="left", va="center", color=ns.INK, zorder=6,
                linespacing=1.1)
    if not D["cost"]:
        ax.text(0.5, 0.12, "costly-cooperation study: pending", transform=ax.transAxes, ha="center", fontsize=5.6,
                color=ns.INK3)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_xlabel("Own gene: effect on the actor's credit (victims)")
    ax.set_ylabel("Teammates' genes: effect on a drone's credit (victims)")


# ----------------------------------------------------------------------------- e: cooperation by generation
def panel_e(axs, D):
    ax = axs[0]
    for rg in REG:
        v = D["cl_traj"][rg]
        ax.plot(range(len(v)), v, color=RCOL[rg], ls=RLS[rg], lw=1.1)
    titles = ["Costless:\nshare and help"]
    arms = (D["cost"] or {}).get("arms", {})
    for ax, cn in zip(axs[1:], ("share", "help")):
        a = arms.get(cn)
        titles.append(f"Costly: {cn}\n" + ("(registered)" if a and a["kind"] == "registered" else "(exploratory)"))
        if not a:
            ax.text(0.5, 0.5, "pending", transform=ax.transAxes, ha="center", va="center", fontsize=5.6,
                    color=ns.INK3)
            continue
        for rg in REG:
            for run in a["runs"].get(rg, []):
                ax.plot(range(len(run)), run, color=RCOL[rg], lw=0.35, alpha=0.4)
            v = a["mean"].get(rg)
            if v:
                ax.plot(range(len(v)), v, color=RCOL[rg], ls=RLS[rg], lw=1.2)
    for k, ax in enumerate(axs):
        ax.set_title(titles[k], fontsize=5.6, loc="left", pad=2, color=ns.INK, fontweight="normal", linespacing=1.1)
        ax.set_ylim(0, 1)
        ax.set_xlim(0, 8)
        ax.set_xticks([0, 4, 8])
        ax.axhline(0.5, color=ns.RULE, lw=0.5, zorder=0)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Cooperative gene frequency")
        ax.set_xlabel("Generation")
    hs = [plt.Line2D([], [], color=RCOL[rg], ls=RLS[rg], lw=1.2) for rg in REG]
    axs[0].legend(hs, [RNAME[rg] for rg in REG], loc="lower left", bbox_to_anchor=(0.0, 1.22), ncol=4, fontsize=5.4,
                  handlelength=2.2, columnspacing=0.9, borderaxespad=0)


# ----------------------------------------------------------------------------- f: held-out team score
def panel_f(ax, D):
    blocks = [("Costless", D["cl_held"], D["cl_anchor"])]
    arms = (D["cost"] or {}).get("arms", {})
    for cn in ("share", "help"):
        if cn in arms and arms[cn]["held"]:
            blocks.append((f"Costly, {cn}", arms[cn]["held"], arms[cn]["anchor"]))
    y, ticks = 0.0, []
    for name, held, anchor in blocks:
        top = y
        for rg in REG:
            if rg not in held:
                continue
            (m, lo, hi), runs = held[rg]
            ax.plot([100 * lo, 100 * hi], [y, y], color=RCOL[rg], lw=0.9, solid_capstyle="butt")
            ax.plot([100 * r for r in runs], [y] * len(runs), lw=0, marker="o", ms=1.3, color=RCOL[rg], alpha=0.5)
            ax.plot([100 * m], [y], marker="o", ms=3.2, color=RCOL[rg], lw=0)
            y -= 1
        mid = (top + y + 1) / 2
        for keys, mk in ((("pure cooperative (= hand-made Mosaic)", "all cooperative (= hand-made Mosaic)"), "D"),
                         (("pure selfish", "all selfish"), "s"), (("hand-made coordinator",), "o")):
            for key in keys:
                if key in anchor and anchor[key]:
                    ax.plot([100 * anchor[key][0]], [mid], marker=mk, ms=3.4, mfc="white", mec=ns.INK, mew=0.7, lw=0,
                            zorder=5)
        ticks.append((mid, name))
        y -= 0.9
    for yy, name in ticks:
        ax.text(-0.05, yy, name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=5.8)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y + 0.4, 0.6)
    ax.set_xlabel("Held-out victims rescued (%)")
    hs = [plt.Line2D([], [], marker=mk, ms=3.2, mfc="white", mec=ns.INK, mew=0.7, lw=0) for mk in ("D", "s", "o")]
    ax.legend(hs, ["all cooperative", "all selfish", "coordinator"], loc="lower left", bbox_to_anchor=(-0.55, 1.0),
              ncol=3, fontsize=5.3, handletextpad=0.2, columnspacing=0.7, borderaxespad=0.1)


def head(fig, x, y, letter, text):
    fig.text(x, y, letter, fontsize=8, fontweight="bold", va="top", ha="left")
    fig.text(x + 0.022, y - 0.003, text, fontsize=6.5, va="top", ha="left", linespacing=1.15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ns.ROOT / "experiments/RESULTS_NC.md"))
    ap.add_argument("--out", default="nat_fig6_selection")
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    D = parse(Path(a.results).read_text())
    ns.apply()
    H = 160
    fig = plt.figure(figsize=(ns.DOUBLE, H * ns.MM))
    head(fig, 0.008, 0.988, "a", "Selection on whole teams\nall but removed central genomes ...")
    A = fig.add_axes([0.135, 0.585, 0.15, 0.30])
    panel_ab(A, D, "central")
    head(fig, 0.29, 0.988, "b", "... and spread neighbour-only\nrelay where teams were large")
    B = fig.add_axes([0.30, 0.585, 0.15, 0.30])
    panel_ab(B, D, "contact")
    head(fig, 0.53, 0.988, "c", "Evolved designs beat the coordinator\non held-out seeds")
    C = fig.add_axes([0.70, 0.585, 0.27, 0.30])
    panel_c(C, D)
    head(fig, 0.008, 0.455, "d", "Sharing cost the sharer nothing in the first\nstudy; costly worlds created a dilemma")
    Dd = fig.add_axes([0.075, 0.07, 0.255, 0.30])
    panel_d(Dd, D)
    head(fig, 0.375, 0.455, "e", "Individual selection did not clearly lower\ncooperation; costly helping leaned the "
                                 "predicted way")
    es = [fig.add_axes([0.41 + k * 0.106, 0.07, 0.096, 0.255]) for k in range(3)]
    panel_e(es, D)
    head(fig, 0.735, 0.455, "f", "Held-out team scores hardly\ndepended on the level of selection")
    F = fig.add_axes([0.83, 0.07, 0.15, 0.30])
    panel_f(F, D)
    ns.lint(fig)
    ns.save(fig, a.out, outdir=a.outdir or None, tight=False)


if __name__ == "__main__":
    main()
