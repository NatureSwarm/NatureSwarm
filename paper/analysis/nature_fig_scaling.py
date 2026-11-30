"""Fig. 2 of the Nature draft: inexpensive centres fall behind as the team grows, because what they read grows with it.

Every plotted value is parsed from experiments/RESULTS_NC.md, except the district-to-district matrices of panel c,
which are recomputed from the stored 128-drone episodes with the functions of scripts/nc_supp_visuals.py (site_matrix,
span_eps; the shares in their titles are parsed from that script's section of RESULTS_NC.md). No model is called.

  a  NatureEnv small colonies: score of each original design (main grid)              "## Main grid"
  b  victims rescued by team size, the raw-report coordinator of each model against the best decentralized design
     (small multiples; both worlds)                                                    "## Span-of-control regime map"
  c  where site assignments send drones with 128 drones (district by district)         stored episodes; supp visuals
  d  Mosaic with whole-network and neighbour-only relay, and threshold drones          "## Competent centres", study D
  e  victims rescued against list price per episode with 128 drones                    span study, check A, study D

  python3 scripts/nature_fig_scaling.py [--results path] [--out name] [--outdir dir]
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

SIZES = [8, 16, 32, 64, 128]
MEAN = "mean of the three cheap models"
MAP = "## Span-of-control regime map (figure data)"
CC = "## Competent centres and a same-model comparison"
SPAN = "## Span of control: team size and environment complexity"
CHK = "## Robustness checks: a stronger coordinator and a second model for evolution"
INF = "## Information load and a capable centre under stress"
SUPP = "## Supplementary visual results"
BP = "## A coordinator with a planner tool, and span-of-control breakpoints"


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
    return tuple(float(x) for x in m.groups())


def first_table(text):
    return next(b for b in text.split("\n\n")[1:] if b.lstrip().startswith("|"))


def parse(res):
    D = {}
    # a: NatureEnv main grid, design means with the 95% two-way cluster-bootstrap interval (missions and models
    # resampled; the table "Fig. 2a: cluster-bootstrap intervals of the design means" replaced the episode-level
    # intervals after round 3). Keys keep the results file's design names ("hierarchy" for the coordinator).
    head = "### Fig. 2a: cluster-bootstrap intervals of the design means"
    block = res[res.index(head):]
    block = block[:block.index("\n### ", 10)]
    nat = {}
    for r in rows(block):
        if len(r) >= 5 and r[0] in ("solitary", "bee", "ant", "flock", "coordinator", "broadcast"):
            m = re.match(r"\[([\d.]+), ([\d.]+)\]", r[4])
            nat["hierarchy" if r[0] == "coordinator" else r[0]] = (float(r[2]), float(m.group(1)), float(m.group(2)))
    assert len(nat) == 6, nat
    D["nat"] = nat
    # b: regime-map points (raw-report coordinator per model: centre and comparator levels, difference)
    S = section(res, MAP)
    D["pts"] = {}
    for r in rows(sub(S, "### Points of the regime map")):
        if len(r) == 8 and r[0] != "arm":
            D["pts"][(r[0], r[1], int(r[2]))] = {"x": num(r[3]), "centre": num(r[4]), "comp": num(r[5]),
                                                  "y": ci(r[6])}
    D["span"] = {}
    for r in rows(sub(S, "### Regime boundaries").split("Guide line")[0]):
        if len(r) == 4 and r[0] != "model":
            D["span"][r[0]] = r[1]
    # d, e: fraction rescued by arm and world (competent-centre study)
    C = section(res, CC)
    part = sub(C, "### Fraction rescued by team size and arm")
    D["score"] = {}
    for world, label, nxt in (("simple", "**Simple world**", "**Complex world**"), ("complex", "**Complex world**",
                                                                                     "By model")):
        block = part[part.index(label):]
        block = block[:block.index(nxt)]
        for r in rows(block):
            if len(r) >= 7 and r[0] != "arm":
                D["score"][(world, r[0], r[1])] = [num(x) if x != "-" else None for x in r[2:7]]
    tok = C[C.index("Prompt tokens per call of every arm"):]
    tok = tok[:tok.index("Descriptive mechanism predictions")]
    D["tokens"] = {(r[0], r[1]): [num(x) if x != "-" else None for x in r[2:7]] for r in rows(tok)
                   if len(r) == 8 and r[0] != "arm"}
    # d: study D primary test D2 (neighbour-only minus whole-network Mosaic, 128 drones)
    inf = section(res, INF)
    for r in rows(sub(inf, "### Study D: pre-registered primary tests")):
        if r[0] == "D2":
            D["D2"] = ci(r[3])
    # e: list price per episode with 128 drones (as scripts/nature_fig_capacity.py)
    span = section(res, SPAN)
    cost = {}
    for r in rows(first_table(span[span.index("RescueEnv list-price cost per episode by design and team size"):])):
        if r[0] in ("coordinator", "threshold2", "roost", "bee"):
            cost[r[0]] = [num(x) for x in r[1:6]]
    chk = section(res, CHK)
    for r in rows(chk[chk.index("### Check A: tokens, latency and cost"):]):
        if r[0].startswith("list-price cost"):
            cost["argon"] = [num(x) for x in r[1:5]]
            break
    cc = [r for r in rows(first_table(inf[inf.index("### Study D: calls, tokens and cost"):]))
          if len(r) > 1 and r[1] == "Mosaic, contact relay"]
    cost["contact"] = [sum(num(r[k]) for r in cc) / len(cc) for k in range(2, 7)]     # mean of the three models
    D["cost"] = cost
    # c: within-district shares (supplementary visual results)
    sv = section(res, SUPP)
    blk = sv[sv.index("Within-district share of site assignments by team size"):]
    D["within"] = {r[0]: num(r[4]) for r in rows(first_table(blk)) if len(r) == 5 and r[0] != "design"}
    return D


# ----------------------------------------------------------------------------- panels
def panel_a(ax, D):
    nat = D["nat"]
    order = sorted(nat, key=lambda d: nat[d][0])
    for i, d in enumerate(order):
        key = "coordinator" if d == "hierarchy" else d
        m, lo, hi = (100 * x for x in nat[d])
        ns.dot_ci(ax, i, m, lo, hi, ns.COL[key], marker=ns.MARK.get(key, "o"), size=3.6)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(["Coordinator" if d == "hierarchy" else d.capitalize() for d in order])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(54, 80)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xticks([60, 70, 80])
    ax.set_xlabel("Score, 24 missions (0 to 100)")


def gap_panel(ax, D, model, first):
    pts = [D["pts"].get(("raw-report coordinator", model, n)) for n in SIZES]
    xs = [n for n, p in zip(SIZES, pts) if p]
    ce = [100 * p["centre"] for p in pts if p]
    co = [100 * p["comp"] for p in pts if p]
    fx = np.exp(np.linspace(np.log(xs[0]), np.log(xs[-1]), 200))
    fc = np.interp(np.log(fx), np.log(xs), ce)
    fo = np.interp(np.log(fx), np.log(xs), co)
    ax.fill_between(fx, fc, fo, where=fc >= fo, color=ns.TINT["centre"], lw=0, zorder=1, interpolate=True)
    ax.fill_between(fx, fc, fo, where=fc < fo, color=ns.TINT["local"], lw=0, zorder=1, interpolate=True)
    bc = ns.COL["best decentralized design"]
    ax.plot(xs, co, color=bc, lw=1.0, marker="^", ms=2.8, zorder=3)
    c, mk = ns.MODEL_RAMP[model], ns.MODEL_MARK[model]
    ax.plot(xs, ce, color=c, lw=1.1, marker=mk, ms=4.6 if mk == "*" else 3.0, zorder=4)
    ns.log2_axis(ax, SIZES, lim=(6.6, 150))
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    if not first:
        ax.set_yticklabels([])
    d128 = pts[-1]["y"][0]
    bp = D["span"].get(model, "")
    if bp.startswith("beyond"):
        line2 = "ahead at every size"
    elif "or fewer" in bp:
        line2 = "behind at every size"
    else:
        line2 = f"falls behind at {bp} drones"
    ax.text(0.03, 0.03, f"128 drones: {d128:+.1f} points".replace("-", "−"), transform=ax.transAxes, fontsize=5.4,
            ha="left", va="bottom", color=ns.INK)
    ax.set_title(f"{model}\n{line2}", fontsize=5.8, color=ns.INK, loc="left", pad=3, fontweight="normal",
                 linespacing=1.15)


def district_matrices():
    import nc_supp_visuals as V
    out = {}
    for key, design, models in (("coordinator, inexpensive", "hierarchy", V.CHEAP),
                                ("coordinator, Argon", "hierarchy", [V.STRONG]),
                                ("Mosaic", "roost-v1", V.CHEAP), ("fixed threshold", "threshold2-v2", V.CHEAP)):
        eps = V.span_eps(models, V.WORLDS, 128, design)
        M = np.mean([V.site_matrix(e) for e in eps], axis=0)
        out[key] = (M[np.ix_(V.HORDER, V.HORDER)], len(eps))
    return out, V.QUAD


def panel_c(fig, rects, D):
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.patches import Rectangle
    mats, quad = district_matrices()
    cmap = LinearSegmentedColormap.from_list("ink", ["#eef1f6", "#b4c0d4", "#6c7f9f", "#33466b", "#0f1b33"])
    cmap.set_bad("white")
    norm = LogNorm(vmin=0.0003, vmax=0.08)
    titles = [("coordinator, inexpensive", "Coordinator, inexpensive models", ns.MODEL_RAMP["Gemini 2.5 Flash-Lite"]),
              ("coordinator, Argon", "Coordinator, Gemini 4 Argon", ns.MODEL_RAMP["Gemini 4 Argon"]),
              ("Mosaic", "Mosaic, whole-network relay", ns.COL["Mosaic"]),
              ("fixed threshold", "Threshold drones", ns.COL["threshold"])]
    axes, im = [], None
    for k, (key, lab, col) in enumerate(titles):
        ax = fig.add_axes(rects[k])
        M, n = mats[key]
        im = ax.imshow(np.ma.masked_equal(M, 0), cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")
        for b in (3.5, 7.5, 11.5):
            ax.axhline(b, color="#dcdcdc", lw=0.35, zorder=3)
            ax.axvline(b, color="#dcdcdc", lw=0.35, zorder=3)
        for q in range(4):
            ax.add_patch(Rectangle((4 * q - 0.5, 4 * q - 0.5), 4, 4, fill=False, ec=ns.INK3, lw=0.45, zorder=4))
        ax.set_xlim(-0.5, 15.5)
        ax.set_ylim(15.5, -0.5)
        ax.set_xticks([1.5, 5.5, 9.5, 13.5])
        ax.set_yticks([1.5, 5.5, 9.5, 13.5])
        ax.set_xticklabels(quad, fontsize=5.2)
        ax.set_yticklabels(quad if k == 0 else [], fontsize=5.2)
        ax.tick_params(length=0, pad=1.5)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(ns.INK3)
            sp.set_linewidth(0.45)
        ax.plot([0.0, 0.16], [1.035, 1.035], transform=ax.transAxes, color=col, lw=2.2, solid_capstyle="butt",
                clip_on=False)
        ax.text(0.19, 1.035, lab, transform=ax.transAxes, fontsize=5.6, va="center", ha="left", color=ns.INK)
        w = D["within"].get(key)
        ax.text(1.0, 1.10, f"within district {100 * w:.1f}%" if 99 < 100 * w < 99.95 else f"within district {100 * w:.0f}%", transform=ax.transAxes, fontsize=5.6, va="bottom",
                ha="right", color=ns.INK, fontweight="bold")
        if k == 0:
            ax.set_ylabel("District of the drone", fontsize=5.8, labelpad=1.5)
        ax.set_xlabel("District of the site", fontsize=5.8, labelpad=1.5)
        axes.append(ax)
    return axes, im


def mean_worlds(D, arm, model):
    a, b = D["score"].get(("simple", arm, model)), D["score"].get(("complex", arm, model))
    return [None if x is None or y is None else (x + y) / 2 for x, y in zip(a, b)]


def panel_d(ax, D):
    lines = [("threshold drones", "Threshold drones", ns.COL["threshold"], "^", "-", True),
             ("Mosaic, whole-network relay", "Mosaic, whole-network relay", ns.COL["Mosaic"], "D", (0, (3, 1.6)),
              False),
             ("Mosaic, neighbour-only relay", "Mosaic, neighbour-only relay", ns.COL["evolved"], "D", "-", True)]
    ends = []
    for arm, lab, c, mk, ls, filled in lines:
        v = [100 * x for x in mean_worlds(D, arm, MEAN)]
        ax.plot(SIZES, v, color=c, lw=1.0, ls=ls, zorder=3)
        ax.plot(SIZES, v, lw=0, marker=mk, ms=2.8, color=c, mfc=c if filled else "white", mec=c, mew=0.7, zorder=4)
        t = D["tokens"][(arm, MEAN)]
        ends.append((v[-1], f"{lab}\n{t[0]:,.0f} → {t[-1]:,.0f} tokens per call"))
    ns.log2_axis(ax, SIZES, lim=(6.6, 150))
    ax.set_ylim(55, 90)
    ys = ns.spread([y for y, _ in ends], 7.6)
    for (y, txt), yl in zip(ends, ys):
        ns.label(ax, (128, y), txt, xytext=(172, yl), size=5.5)
    d2 = D["D2"]
    wn = [100 * x for x in mean_worlds(D, "Mosaic, whole-network relay", MEAN)]
    no = [100 * x for x in mean_worlds(D, "Mosaic, neighbour-only relay", MEAN)]
    ax.annotate("", (128, no[-1] - 0.6), (128, wn[-1] + 0.6),
                arrowprops=dict(arrowstyle="-|>", color=ns.COL["evolved"], lw=0.8, mutation_scale=5, shrinkA=0,
                                shrinkB=0), zorder=5)
    ns.callout(ax, (118, (wn[-1] + no[-1]) / 2), (40, 60.5),
               f"Neighbour-only relay at 128 drones:\n{100 * d2[0]:+.1f} points [{100 * d2[1]:+.1f}, "
               f"{100 * d2[2]:+.1f}], pre-registered", color=ns.COL["evolved"])
    ax.set_xlabel("Team size (drones)")
    ax.set_ylabel("Victims rescued (%)")


def panel_e(ax, D):
    cost = D["cost"]
    pts = [("Coordinator, inexpensive", "raw-report coordinator", MEAN, cost["coordinator"][-1],
            ns.MODEL_RAMP["Gemini 2.5 Flash-Lite"], "o", True),
           ("Coordinator, Gemini 4 Argon", "raw-report coordinator", "Gemini 4 Argon", cost["argon"][-1],
            ns.MODEL_RAMP["Gemini 4 Argon"], "*", True),
           ("Threshold drones", "threshold drones", MEAN, cost["threshold2"][-1], ns.COL["threshold"], "^", True),
           ("Mosaic, whole network", "Mosaic, whole-network relay", MEAN, cost["roost"][-1], ns.COL["Mosaic"], "D",
            False),
           ("Mosaic, neighbour-only", "Mosaic, neighbour-only relay", MEAN, cost["contact"][-1], ns.COL["evolved"], "D",
            True)]
    # label positions (data coordinates of the text; the keyline runs to the mark)
    lab_pos = {"Coordinator, inexpensive": (0.085, None, "left"), "Coordinator, Gemini 4 Argon": (1.3, 96, "left"),
               "Threshold drones": (0.16, 90, "right"), "Mosaic, whole network": (1.15, 63, "left"),
               "Mosaic, neighbour-only": (0.36, 52, "left")}
    for lab, arm, model, c, col, mk, filled in pts:
        s = D["score"][("simple", arm, model)][-1]
        x = D["score"][("complex", arm, model)][-1]
        m = 100 * (s + x) / 2
        ax.plot([c, c], [100 * x, 100 * s], color=col, lw=0.7, zorder=2, solid_capstyle="butt")
        ax.plot([c], [m], lw=0, marker=mk, ms=5.4 if mk == "*" else 3.6, color=col, mfc=col if filled else "white",
                mec=col, mew=0.8, zorder=4)
        tx, ty, ha = lab_pos[lab]
        ns.label(ax, (c, m), lab, xytext=(tx, m if ty is None else ty), size=5.5, ha=ha)
    ax.set_xscale("log")
    ax.set_xlim(0.025, 2.4)
    ax.set_xticks([0.03, 0.1, 0.3, 1])
    ax.set_xticklabels(["0.03", "0.1", "0.3", "1"])
    ax.minorticks_off()
    ax.set_ylim(20, 100)
    ax.set_xlabel("List price per episode, 128 drones (US$)")
    ax.set_ylabel("Victims rescued, 128 drones (%)")
    ratio = cost["argon"][-1] / cost["threshold2"][-1]
    return ratio


def head(fig, x, y, letter, text):
    fig.text(x, y, letter, fontsize=8, fontweight="bold", va="top", ha="left")
    fig.text(x + 0.022, y - 0.003, text, fontsize=6.5, va="top", ha="left", linespacing=1.15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ns.ROOT / "experiments/RESULTS_NC.md"))
    ap.add_argument("--out", default="nat_fig2_scaling")
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    D = parse(Path(a.results).read_text())
    ns.apply()
    H = 160
    fig = plt.figure(figsize=(ns.DOUBLE, H * ns.MM))
    # row 1: a and the four small multiples of b
    ax = fig.add_axes([0.105, 0.715, 0.135, 0.205])
    panel_a(ax, D)
    head(fig, 0.008, 0.985, "a", "Small colonies: the coordinator\nleads with every model")
    head(fig, 0.30, 0.985, "b", "As teams grow, inexpensive coordinators fall behind the best decentralized design; "
                                "the frontier coordinator stays ahead")
    x0, w, gap = 0.33, 0.135, 0.028
    for k, m in enumerate(ns.MODEL_ORDER):
        b = fig.add_axes([x0 + k * (w + gap), 0.715, w, 0.165])
        gap_panel(b, D, m, k == 0)
        if k == 0:
            b.set_ylabel("Victims rescued (%)")
        b.set_xlabel("Team size (drones)")
    # key for b
    hs = [plt.Line2D([], [], color=ns.MODEL_RAMP["Gemini 2.5 Flash-Lite"], marker="o", ms=3, lw=1.0),
          plt.Line2D([], [], color=ns.COL["best decentralized design"], marker="^", ms=3, lw=1.0),
          plt.Rectangle((0, 0), 1, 1, fc=ns.TINT["centre"], ec="none"),
          plt.Rectangle((0, 0), 1, 1, fc=ns.TINT["local"], ec="none")]
    fig.legend(hs, ["Coordinator (marker: model)", "Best decentralized design, same cells", "Centre ahead",
                    "Local rules ahead"], loc="upper left", bbox_to_anchor=(0.322, 0.962), ncol=4, fontsize=5.6,
               handlelength=1.8, columnspacing=1.2, frameon=False)
    # row 2: c, district matrices
    head(fig, 0.008, 0.615, "c", "Reading every report scatters drones across districts unless the model is strong; "
                                 "local rules keep them home (128 drones, 16 districts)")
    rects = [[0.075 + k * 0.205, 0.352, 0.165, 0.165 * 183 / H] for k in range(4)]
    axes, im = panel_c(fig, rects, D)
    ns.colorbar(fig, im, [0.905, 0.362, 0.010, 0.17], label="Share of site assignments",
                ticks=[0.001, 0.003, 0.01, 0.03], ticklabels=["0.1%", "0.3%", "1%", "3%"])
    # row 3: d and e
    head(fig, 0.008, 0.262, "d", "Relaying records only to neighbours keeps a local design's\nprompt short and its "
                                 "large team working")
    d = fig.add_axes([0.075, 0.05, 0.22, 0.163])
    panel_d(d, D)
    head(fig, 0.545, 0.262, "e", "The frontier coordinator's lead costs about {:.0f} times the price\nof inexpensive "
                                 "threshold drones")
    e = fig.add_axes([0.595, 0.05, 0.25, 0.163])
    ratio = panel_e(e, D)
    for t in fig.texts:
        if "{:.0f}" in t.get_text():
            t.set_text(t.get_text().format(ratio))
    ns.lint(fig)
    ns.save(fig, a.out, outdir=a.outdir or None, tight=False)


if __name__ == "__main__":
    main()
