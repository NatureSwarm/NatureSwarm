"""Fig. 1 (data panels) of the Nature draft: the span-of-control regime map.

Every plotted value is parsed from experiments/RESULTS_NC.md, so the figure cannot drift from the results file:
  "## Span-of-control regime map (figure data)"   points (read load, centre minus best decentralized design), regime
                                                  boundaries (read load at each model's breakpoint), local read load
  "## A coordinator with a planner tool, ..."      E1 (tool-using minus state-table coordinator, 128 drones); the
                                                  tool-using coordinator's prompt tokens per call and exponent
  "## Competent centres and a same-model ..."      prompt tokens per call of every arm by team size, with exponents
Style: scripts/nature_style.py (183 mm wide; black labels with keylines; regime tints).

  b  the regime map: x, read load (prompt tokens per call of the deciding call); y, centre minus the best
     decentralized design (points), matched team size and world; one point per model and team size
  c  read load against team size: the centre's prompt grows with the team, a drone's does not

  python3 scripts/nature_fig_regime_map.py [--results path] [--out name] [--outdir dir]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nature_style as ns  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

MAP = "## Span-of-control regime map (figure data)"
BP = "## A coordinator with a planner tool, and span-of-control breakpoints"
CC = "## Competent centres and a same-model comparison"
SIZES = [8, 16, 32, 64, 128]
MEAN = "mean of the three cheap models"
CHEAP = ["gpt-oss 20B", "Gemini 3.1 Flash-Lite", "Gemini 2.5 Flash-Lite"]
YLIM = (-37, 14)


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
    m = re.match(r"([+-]?[\d.]+) \[([+-]?[\d.]+), ([+-]?[\d.]+)\]", s.replace(",", ", ").replace(",  ", ", "))
    return tuple(float(x) for x in m.groups())


def parse(res):
    D = {"pts": {}, "span": {}, "local": {}, "tokens": {}, "exp": {}}
    S = section(res, MAP)
    for r in rows(sub(S, "### Points of the regime map")):
        if len(r) == 8 and r[0] != "arm":
            D["pts"][(r[0], r[1], int(r[2]))] = {"x": num(r[3]), "centre": num(r[4]), "comp": num(r[5]),
                                                  "y": ci(r[6])}
    reg = sub(S, "### Regime boundaries")
    for r in rows(reg.split("Read load of the decentralized designs")[0]):
        if len(r) == 4 and r[0] != "model":
            D["span"][r[0]] = {"nstar": r[1], "x": num(r[2]), "bound": r[3]}
    for r in rows(reg.split("Read load of the decentralized designs")[1]):
        if len(r) == 6 and r[0] != "design":
            D["local"][r[0]] = [num(x) for x in r[1:6]]
    m = re.search(r"centre minus comparator = ([+-][\d.]+) ([+-][\d.]+) x log2\(read load\) points \(R\^2 ([\d.]+)\)",
                  reg)
    D["fit"] = tuple(float(x) for x in m.groups())
    B = section(res, BP)
    for r in rows(sub(B, "### Pre-registered primary tests")):
        if r[0] in ("E1", "E2", "E3"):
            D[r[0]] = ci(r[3])
    for r in rows(sub(B, "### Tokens, calls and cost")):
        if len(r) == 8 and r[0] == "tool-using coordinator" and r[1] == "prompt tokens per call":
            D["tokens"][("tool-using coordinator", MEAN)] = [num(x) for x in r[2:7]]
            D["exp"][("tool-using coordinator", MEAN)] = num(r[7])
    C = section(res, CC)
    tok = C[C.index("Prompt tokens per call of every arm"):]
    tok = tok[:tok.index("Descriptive mechanism predictions")]
    for r in rows(tok):
        if len(r) == 8 and r[0] != "arm":
            D["tokens"][(r[0], r[1])] = [num(x) if x != "-" else None for x in r[2:7]]
            D["exp"][(r[0], r[1])] = num(r[7])
    PAD = "## Reading without more to do: padding the coordinator's prompt (pre-registered)"
    if PAD in res:
        P = section(res, PAD)
        tok = {}
        for r in rows(P):
            if len(r) == 9 and r[2] in ("foreign", "neutral") and r[3] in ("32", "64", "128") and r[0] in CHEAP:
                tok.setdefault((r[2], int(r[3])), []).append(num(r[5]))
        frac = None
        for r in rows(sub(P, "### Fraction rescued and order quality by model")):
            if r[0] == "all three" and r[1] == "both" and frac is None:
                frac = [num(x) for x in r[2:12]]
        comp8 = sum(D["pts"][(RAW, m, 8)]["comp"] for m in CHEAP) / len(CHEAP)
        x8 = sum(D["pts"][(RAW, m, 8)]["x"] for m in CHEAP) / len(CHEAP)
        D["pad"] = {}
        for k, typ in enumerate(("foreign", "neutral")):
            xs = [x8] + [sum(tok[(typ, L)]) / len(tok[(typ, L)]) for L in (32, 64, 128)]
            fs = [frac[0]] + frac[1 + 3 * k: 4 + 3 * k]
            D["pad"][typ] = (xs, [100 * (f - comp8) for f in fs])
    return D


# ----------------------------------------------------------------------------- styling of the arms
RAW = "raw-report coordinator"
LIGHT = "#b3b3b3"  # recessive grey for the state-table and per-district coordinators
PADC = "#4d4d4d"  # the 8-drone coordinator with a padded prompt (dark grey)
ARMS = {  # arm: (colour, marker, line style, filled, marker size, key text)
    "tool-using coordinator": (ns.COL["tool-using coordinator"], "P", "-", True, 3.8, "Coordinator with a planner tool"),
    "state-table coordinator": (LIGHT, "o", (0, (3, 1.6)), False, 3.0,
                                "State-table coordinator"),
    "sharded coordinator": (LIGHT, "s", (0, (1, 1.2)), False, 2.8,
                            "Per-district coordinators"),
    "greedy planner": (ns.COL["greedy planner"], "X", (0, (3, 1.6)), True, 3.4,
                       "Greedy planner (no model; drawn at its table's size)"),
}
XLIM = (560, 32000)


def series(D, arm, model):
    pts = [(n, D["pts"].get((arm, model, n))) for n in SIZES]
    return [(n, p) for n, p in pts if p]


def mark(ax, x, y, color, marker, filled, ms, z=5):
    ax.plot([x], [y], marker=marker, ms=ms, color=color, mfc=color if filled else "white", mec=color, mew=0.7, lw=0,
            zorder=z)


def panel_map(ax, D):
    # --- regimes: the zero line and the inexpensive models' span (read load at their breakpoints)
    cheap = [D["span"][m] for m in CHEAP if m in D["span"]]
    s0, s1 = min(s["x"] for s in cheap), max(s["x"] for s in cheap)
    ns.regime(ax, XLIM[0], XLIM[1], 0, YLIM[1], ns.TINT["centre"])
    ns.regime(ax, XLIM[0], XLIM[1], YLIM[0], 0, ns.TINT["local"])
    ns.regime(ax, s0, s1, YLIM[0], YLIM[1], "#ffffff", z=0.5)
    for x in (s0, s1):
        ax.axvline(x, color=ns.INK3, lw=0.5, ls=(0, (2.5, 1.5)), zorder=1)
    ax.axhline(0, color=ns.INK2, lw=0.6, zorder=1)
    within = [float(s["nstar"]) for s in cheap if s["bound"] == "-"]
    ns.callout(ax, (s1, YLIM[1] - 1.6), (s1 * 1.06, YLIM[1] - 1.6),
               f"span of the Gemini Flash-Lite models: {round(min(within))} to {round(max(within))} drones",
               color=ns.INK3, box=False, size=5.8)
    # two halves only: the sign of the difference is the regime
    from matplotlib.transforms import blended_transform_factory
    bt = blended_transform_factory(ax.transAxes, ax.transData)
    t = dict(fontsize=6.4, fontweight="bold", color=ns.INK, zorder=8)
    ax.text(0.988, 0.9, "Centre ahead", transform=bt, ha="right", va="bottom", **t)
    ax.text(0.988, -0.9, "Local rules ahead", transform=bt, ha="right", va="top", **t)
    # per-district coordinators: short prompts, still behind (a plain callout)
    sx = [D["pts"][("sharded coordinator", MEAN, n)]["x"] for n in SIZES]
    sy = [D["pts"][("sharded coordinator", MEAN, n)]["y"][0] for n in SIZES]
    ns.callout(ax, (sx[0] * 1.02, sy[0] - 1.0), (585, -29.5),
               f"Per-district coordinators read\n{min(sx):,.0f} to {max(sx):,.0f} tokens per call,\n"
               f"yet trail by {-max(sy):.0f} to {-min(sy):.0f} points", color=LIGHT, size=5.6)
    # --- the greedy planner and the better-bookkept centres (means of the three inexpensive models)
    for arm, (c, mk, ls, filled, ms, _) in ARMS.items():
        model = "no model" if arm == "greedy planner" else MEAN
        S = series(D, arm, model)
        xs, ys = [p["x"] for _, p in S], [p["y"][0] for _, p in S]
        ax.plot(xs, ys, color=c, lw=0.8, ls=ls, zorder=3)
        for x, y in zip(xs, ys):
            mark(ax, x, y, c, mk, filled, ms, z=4)
        p = S[-1][1]
        ax.plot([p["x"]] * 2, p["y"][1:], color=c, lw=0.6, zorder=3.5, solid_capstyle="butt")
    # --- the 8-drone coordinator with its prompt padded to large-team length (mean of the three inexpensive models)
    if "pad" in D:
        for typ, filled, ls in (("foreign", True, "-"), ("neutral", False, (0, (2, 1.2)))):
            xs, ys = D["pad"][typ]
            ax.plot(xs, ys, color=PADC, lw=0.9, ls=ls, zorder=4.2)
            for x, y in zip(xs[1:], ys[1:]):
                mark(ax, x, y, PADC, "v", filled, 3.4, z=4.4)
        xe, ye = D["pad"]["foreign"][0][-1], D["pad"]["foreign"][1][-1]
        ax.text(xe * 1.09, ye + 1.6, "8 drones, prompt\npadded to this length\n(filled, foreign reports;\nopen, unrelated text)",
                ha="left", va="center", fontsize=5.6, color=ns.INK, linespacing=1.15, zorder=8)
    # --- the raw-report coordinator, one line per model (off-scale points: arrow at the floor with the value)
    ends = {}
    for m in ns.MODEL_ORDER:
        S = series(D, RAW, m)
        c, mk = ns.MODEL_RAMP[m], ns.MODEL_MARK[m]
        ms = 5.2 if mk == "*" else 3.4
        xs, ys = [p["x"] for _, p in S], [p["y"][0] for _, p in S]
        ax.plot(xs, ys, color=c, lw=1.0, zorder=5, solid_capstyle="butt")
        off = []
        for x, y in zip(xs, ys):
            if y < YLIM[0]:
                off.append((x, y))
            else:
                mark(ax, x, y, c, mk, True, ms, z=6)
        p = S[-1][1]
        if p["y"][1] > YLIM[0]:
            ax.plot([p["x"]] * 2, p["y"][1:], color=c, lw=0.6, zorder=5.5, solid_capstyle="butt")
        for x, y in off:
            ax.annotate("", (x, YLIM[0]), (x, YLIM[0] + 2.6), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.7,
                        mutation_scale=5, shrinkA=0, shrinkB=0), zorder=7, annotation_clip=False)
            ax.text(x * 0.95, YLIM[0] + 1.2, f"{y:+.1f}".replace("-", "\u2212"), ha="right", va="center",
                    fontsize=5.2, color=ns.INK, zorder=8)
        ends[m] = (xs, ys, off)
    ax.set_xscale("log", base=2)
    ticks = [1000, 2000, 4000, 8000, 16000, 32000]
    ax.set_xticks(ticks)
    ax.set_xticklabels([ns.kfmt(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_yticks([-30, -20, -10, 0, 10])
    ax.set_yticklabels(["\u221230", "\u221220", "\u221210", "0", "+10"])
    ax.set_xlabel("Read load of the agent that decides (prompt tokens per call)")
    ax.set_ylabel("Centre minus best decentralized design (percentage points)")
    return ends, (s0, s1)


def annotate_map(ax, D, ends, span):
    # model labels at the 128-drone ends, inside the right zone (black text, keyline)
    for m in ns.MODEL_ORDER:
        xs, ys, off = ends[m]
        if off:
            x, y = off[-1][0], YLIM[0] + 1.3
            ns.label(ax, (x * 1.04, y), m, xytext=(x * 1.38, y + 1.2), size=5.8)
        else:
            ns.label(ax, (xs[-1], ys[-1]), m, xytext=(xs[-1] * 1.38, ys[-1]), size=5.8)
    # the frontier model: team sizes along its line
    S = series(D, RAW, "Gemini 4 Argon")
    for k, (n, p) in enumerate(S):
        last = k == len(S) - 1
        ax.annotate(f"{n} drones" if last else f"{n}", (p["x"], p["y"][0]), xytext=(-3.5 if last else 0, 4.0),
                    textcoords="offset points", ha="right" if last else "center", va="bottom", fontsize=5.0,
                    color=ns.INK2, zorder=9)
    # the planner tool's jump at 128 drones (E1, pre-registered)
    st = D["pts"][("state-table coordinator", MEAN, 128)]
    tl = D["pts"][("tool-using coordinator", MEAN, 128)]
    col = ns.COL["tool-using coordinator"]
    xa = max(st["x"], tl["x"]) * 1.22                         # the arrow stands to the right of both points
    for p_ in (st, tl):
        ax.plot([p_["x"] * 1.05, xa * 1.03], [p_["y"][0]] * 2, color=col, lw=0.5, ls=(0, (1, 1.2)), zorder=6.5)
    ax.annotate("", (xa, tl["y"][0]), (xa, st["y"][0]),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9, mutation_scale=6, shrinkA=0, shrinkB=0),
                zorder=7)
    e1 = D["E1"]
    ns.callout(ax, (xa * 1.02, 2.9), (xa * 1.07, 2.9),
               f"Planner's proposal at\n128 drones: {100 * e1[0]:+.1f} points\n[{100 * e1[1]:+.1f}, "
               f"{100 * e1[2]:+.1f}], pre-registered", color=col, arrow=False)


def key(ax):
    """one row above the map: the centres drawn as means of the three inexpensive models, and the planner"""
    hs = [plt.Line2D([], [], color=c, ls=ls, lw=0.8, marker=mk, ms=ms, mfc=c if f else "white", mec=c, mew=0.7)
          for c, mk, ls, f, ms, _ in ARMS.values()]
    ax.legend(hs, [v[5] for v in ARMS.values()], loc="lower left", bbox_to_anchor=(-0.005, 1.0), ncol=4,
              fontsize=5.6, handlelength=2.2, handletextpad=0.4, columnspacing=1.1, borderaxespad=0.15,
              frameon=False)


def panel_tokens(ax, D):
    """read load at 8 and at 128 drones (slope chart on a log axis), with the ratio"""
    lines = [  # key in the token tables, label, colour, marker, style, filled
        (("raw-report coordinator", MEAN), "Coordinator", ns.MODEL_RAMP["Gemini 2.5 Flash-Lite"], "o", "-", True),
        (("raw-report coordinator", "Gemini 4 Argon"), "Coordinator, Argon", ns.MODEL_RAMP["Gemini 4 Argon"], "*",
         "-", True),
        (("tool-using coordinator", MEAN), "With planner tool", ns.COL["tool-using coordinator"], "P", "-", True),
        (("state-table coordinator", MEAN), "State table", LIGHT, "o", (0, (3, 1.6)), False),
        (("Mosaic, whole-network relay", MEAN), "Mosaic, whole network", ns.COL["Mosaic"], "D", (0, (3, 1.6)), False),
        (("Mosaic, neighbour-only relay", MEAN), "Mosaic, neighbours", ns.COL["evolved"], "D", "-", True),
        (("sharded coordinator", MEAN), "Per district", LIGHT, "s", (0, (1, 1.2)), False),
        (("threshold drones", MEAN), "Threshold drones", ns.COL["threshold"], "^", "-", True),
    ]
    ends = []
    for key_, lab, c, mk, ls, filled in lines:
        v = D["tokens"].get(key_)
        if not v or v[0] is None or v[-1] is None:
            continue
        ax.plot([0, 1], [v[0], v[-1]], color=c, lw=0.9, ls=ls, zorder=3)
        for x, y in ((0, v[0]), (1, v[-1])):
            mark(ax, x, y, c, mk, filled, 4.6 if mk == "*" else 2.8, z=4)
        ends.append((v[-1], f"{lab}  \u00d7{v[-1] / v[0]:.1f}"))
    ax.set_yscale("log", base=2)
    yt = [1000, 2000, 4000, 8000, 16000]
    ax.set_yticks(yt)
    ax.set_yticklabels([ns.kfmt(t) for t in yt])
    ax.minorticks_off()
    ax.set_ylim(560, 20000)
    ax.set_xlim(-0.25, 1.25)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["8", "128"])
    pos = ns.spread([math.log2(y) for y, _ in ends], 0.33, hi=math.log2(20000) - 0.15)
    for (y, txt), yl in zip(ends, pos):
        ns.label(ax, (1.08, y), txt, xytext=(1.45, 2 ** yl), size=5.4)
    ax.set_xlabel("Team size (drones)")
    ax.set_ylabel("Read load (prompt tokens per call)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ns.ROOT / "experiments/RESULTS_NC.md"))
    ap.add_argument("--out", default="nat_fig1_regime_map")
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    D = parse(Path(a.results).read_text())
    ns.apply()
    fig = plt.figure(figsize=(ns.DOUBLE, 104 * ns.MM))
    ax = fig.add_axes([0.065, 0.095, 0.665, 0.77])
    ends, span = panel_map(ax, D)
    annotate_map(ax, D, ends, span)
    key(ax)
    TOP = 0.985
    fig.text(0.008, TOP, "b", fontsize=8, fontweight="bold", va="top", ha="left")
    fig.text(0.030, TOP - 0.004, "A centre keeps up only within its model's span of control; a frontier model or a "
             "planner tool extends the span", fontsize=6.5, va="top", ha="left")
    c = fig.add_axes([0.80, 0.095, 0.06, 0.77])
    panel_tokens(c, D)
    fig.text(0.752, TOP, "c", fontsize=8, fontweight="bold", va="top", ha="left")
    fig.text(0.774, TOP - 0.004, "A centre's prompt grows with\nits team; a drone's does not", fontsize=6.5,
             va="top", ha="left", linespacing=1.15)
    ns.lint(fig)
    ns.save(fig, a.out, outdir=a.outdir or None, tight=False)


if __name__ == "__main__":
    main()
