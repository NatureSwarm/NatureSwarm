"""Fig. 3 of the Nature draft: better bookkeeping, a planner tool, and each model's breakpoint.

Merges the competent-centre figure (nat_fig_centre_plus) with the planner-tool figure (nat_fig_planner_tool). Every
plotted value is parsed from experiments/RESULTS_NC.md, so the figure cannot drift from the results file:
  "## A coordinator with a planner tool, ..."       a (both worlds), c (kinds of change), d (changes by model and size),
                                                    E1-E3; the breakpoints of the tool-using coordinator
  "## Span-of-control regime map (figure data)"     b (centre minus best decentralized design and read load, per model)
  "## Competent centres and a same-model ..."       e (Gemini 4 Argon as coordinator and as threshold drones), SC4
Style: scripts/nature_style.py.

  a  victims rescued by team size, both worlds, means of the three inexpensive models: the raw-report, state-table,
     per-district and tool-using coordinators, the greedy planner and the best decentralized design
  b  per model (small multiples): each centre minus the best decentralized design against its read load
  c  what the models changed in the planner's proposals: proposal kind by order kind, net effect
  d  net effect of the changes per 100 orders, by model and team size
  e  the same frontier model as the coordinator and as threshold drones

  python3 scripts/nature_fig_centres.py [--results path] [--out name] [--outdir dir]
"""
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
CHEAP = ["Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B"]
BP = "## A coordinator with a planner tool, and span-of-control breakpoints"
MAP = "## Span-of-control regime map (figure data)"
CC = "## Competent centres and a same-model comparison"
HELP, HURT = "#018571", "#a6611a"            # diverging poles (BrBG): changes that helped (teal) or hurt (brown)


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


def parse(res):
    D = {"both": {}, "changes": {}, "kinds": {}, "pts": {}, "bp": {}, "argon": {}}
    B = section(res, BP)
    for r in rows(sub(B, "### Pre-registered primary tests")):
        if r[0] in ("E1", "E2", "E3"):
            D[r[0]] = ci(r[3])
    part = sub(B, "### Fraction rescued by team size")
    both = part[part.index("Both worlds (mean of the two worlds' means"):]
    both = both[:both.index("By model")]
    for r in rows(both):
        if len(r) == 7 and r[0] != "arm":
            D["both"][r[0]] = [num(x) for x in r[2:7]]
    ch = sub(B, "### Changes to the planner's proposals")
    for r in rows(ch.split("By world")[0]):
        if len(r) == 11 and r[0] != "model":
            D["changes"][(r[0], int(r[1]))] = {"orders": num(r[2]), "changed": num(r[3]), "help": num(r[7]),
                                               "hurt": num(r[8]), "net": num(r[10])}
    kinds = ch[ch.index("Kinds of change"):]
    kinds = kinds[:kinds.index("Per cell")]
    for r in rows(kinds):
        if len(r) == 5 and "->" in r[0]:
            a, b = [x.strip() for x in r[0].split("->")]
            D["kinds"][(a, b)] = {"n": num(r[1]), "help": num(r[3]), "hurt": num(r[4])}
    bp = sub(B, "### Exploratory: span of control as a breakpoint").split("**Capacity")[0]
    for r in rows(bp):
        if len(r) == 8 and r[0] != "comparison":
            D["bp"][(r[0], r[1])] = r[3]
    S = section(res, MAP)
    for r in rows(sub(S, "### Points of the regime map")):
        if len(r) == 8 and r[0] != "arm":
            D["pts"][(r[0], r[1], int(r[2]))] = {"x": num(r[3]), "y": ci(r[6])}
    C = section(res, CC)
    arg = sub(C, "### The same-model comparison")
    for r in rows(arg.split("Calls, tokens per call")[0]):
        if len(r) == 5 and r[0] != "drones":
            D["argon"][(int(r[0]), r[1], r[2])] = num(r[4])
    for r in rows(sub(C, "### Secondary tests (no correction)")):
        if r[0] in ("SC4-coord-128", "SC4-coord-32", "SC4-cheap-128"):
            D[r[0]] = ci(r[3])
    return D


# ----------------------------------------------------------------------------- a
ARMS_A = [  # key in the both-worlds table, label, colour, marker, line style, filled
    ("greedy planner", "Greedy planner (no model)", ns.COL["greedy planner"], "X", (0, (3, 1.6)), True),
    ("tool-using coordinator", "Coordinator with a planner tool", ns.COL["tool-using coordinator"], "P", "-", True),
    ("best decentralized design", "Best decentralized design", ns.COL["best decentralized design"], "^", "-", True),
    ("sharded coordinator", "Per-district coordinators", ns.COL["sharded coordinator"], "s", (0, (1, 1.2)), False),
    ("state-table coordinator", "State-table coordinator", ns.COL["state-table coordinator"], "o", (0, (3, 1.6)),
     False),
    ("raw-report coordinator", "Raw-report coordinator", ns.MODEL_RAMP["Gemini 2.5 Flash-Lite"], "o", "-", True),
]


def panel_a(ax, D):
    ends = []
    for key, lab, c, mk, ls, filled in ARMS_A:
        v = [100 * x for x in D["both"][key]]
        ax.plot(SIZES, v, color=c, lw=1.1 if key == "tool-using coordinator" else 0.9, ls=ls, zorder=3)
        ax.plot(SIZES, v, lw=0, marker=mk, ms=3.8 if mk == "P" else 3.0, color=c, mfc=c if filled else "white",
                mec=c, mew=0.7, zorder=4)
        ends.append((v[-1], lab))
    ns.log2_axis(ax, SIZES, lim=(6.6, 150))
    ax.set_ylim(20, 95)
    ys = ns.spread([y for y, _ in ends], 4.6)
    for (y, lab), yl in zip(ends, ys):
        ns.label(ax, (128, y), lab, xytext=(168, yl), size=5.6)
    # E1 at 128 drones: the tool's lift over the state-table coordinator
    st, tl = 100 * D["both"]["state-table coordinator"][-1], 100 * D["both"]["tool-using coordinator"][-1]
    col = ns.COL["tool-using coordinator"]
    ax.annotate("", (118, tl - 1.0), (118, st + 1.0), arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9,
                                                                      mutation_scale=6, shrinkA=0, shrinkB=0), zorder=6)
    e1, e3 = D["E1"], D["E3"]
    ns.callout(ax, (118, st - 1.0), (122, 27.5),
               f"Planner's proposal, 128 drones (pre-registered):\n{100 * e1[0]:+.1f} points [{100 * e1[1]:+.1f}, "
               f"{100 * e1[2]:+.1f}] over the state table\n{100 * e3[0]:+.1f} [{100 * e3[1]:+.1f}, "
               f"{100 * e3[2]:+.1f}] over the best decentralized design", color=col, ha="right", size=5.5, arrow=False)
    ax.set_xlabel("Team size (drones)")
    ax.set_ylabel("Victims rescued (%)")


# ----------------------------------------------------------------------------- b
B_ARMS = [  # arm, colour, marker, line style, filled, size
    ("state-table coordinator", "#b3b3b3", "o", (0, (3, 1.6)), False, 2.6),     # recessive, as in Fig. 1b
    ("sharded coordinator", "#b3b3b3", "s", (0, (1, 1.2)), False, 2.4),
    ("tool-using coordinator", ns.COL["tool-using coordinator"], "P", "-", True, 3.4),
]
BYL = (-66, 12)


def panel_b(ax, D, model, first):
    ax.axhspan(0, BYL[1], color=ns.TINT["centre"], lw=0, zorder=0)
    ax.axhspan(BYL[0], 0, color=ns.TINT["local"], lw=0, zorder=0)
    ax.axhline(0, color=ns.INK2, lw=0.6, zorder=1)
    for arm, c, mk, ls, filled, ms in B_ARMS:
        P = [D["pts"].get((arm, model, n)) for n in SIZES]
        xs, ys = [p["x"] for p in P if p], [p["y"][0] for p in P if p]
        ax.plot(xs, ys, color=c, lw=0.8, ls=ls, zorder=3)
        ax.plot(xs, ys, lw=0, marker=mk, ms=ms, color=c, mfc=c if filled else "white", mec=c, mew=0.6, zorder=4)
    P = [D["pts"].get(("raw-report coordinator", model, n)) for n in SIZES]
    xs, ys = [p["x"] for p in P if p], [p["y"][0] for p in P if p]
    c, mk = ns.MODEL_RAMP[model], ns.MODEL_MARK[model]
    ax.plot(xs, ys, color=c, lw=1.0, zorder=5)
    ax.plot(xs, ys, lw=0, marker=mk, ms=3.0, color=c, zorder=6)
    ax.set_xscale("log", base=2)
    t = [1000, 4000, 16000]
    ax.set_xticks(t)
    ax.set_xticklabels([ns.kfmt(v) for v in t])
    ax.minorticks_off()
    ax.set_xlim(600, 20000)
    ax.set_ylim(*BYL)
    ax.set_yticks([-60, -40, -20, 0])
    ax.set_yticklabels(["−60", "−40", "−20", "0"] if first else [])
    raw = D["bp"].get(("raw-report coordinator vs best decentralized design", model), "")
    tool = D["pts"][("tool-using coordinator", model, 128)]["y"][0]
    raw_t = f"falls behind at {raw} drones" if raw[0].isdigit() and "fewer" not in raw else (
        "behind at every size" if "fewer" in raw else raw)
    ax.set_title(f"{model}\n{raw_t}\nwith the tool, 128 drones: {tool:+.1f}".replace(": -", ": −"),
                 fontsize=5.6, loc="left", pad=3, color=ns.INK, linespacing=1.18, fontweight="normal")


# ----------------------------------------------------------------------------- c, d
def diverging():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("helphurt", [HURT, "#dfc27d", "#f5f5f5", "#80cdc1", HELP])


def panel_c(ax, D):
    from matplotlib.colors import TwoSlopeNorm
    props, ords = ["search", "site", "return"], ["search", "site", "return", "relay"]
    M = np.full((3, 4), np.nan)
    A = [[None] * 4 for _ in range(3)]
    for i, p in enumerate(props):
        for j, o in enumerate(ords):
            k = D["kinds"].get((p, o))
            if k:
                M[i, j] = 100 * (k["help"] - k["hurt"])
                A[i][j] = f"{k['n']:,.0f}"
    norm = TwoSlopeNorm(vmin=-45, vcenter=0, vmax=45)
    im = ns.heatmap(ax, M, diverging(), norm, row_labels=[f"{p}" for p in props], col_labels=ords, annotate=A,
                    size=5.4, light_text=0.62)
    for i in range(3):
        for j in range(4):
            if not np.isfinite(M[i, j]):
                ax.text(j, i, "–", ha="center", va="center", fontsize=5.4, color=ns.INK3)
    ax.set_xlabel("Order the model gave instead")
    ax.set_ylabel("Planner's proposal")
    ax.xaxis.set_label_position("bottom")
    return im


def panel_d(ax, D):
    from matplotlib.colors import TwoSlopeNorm
    rws = CHEAP + ["all three models"]
    M = np.array([[D["changes"][(m, n)]["net"] for n in SIZES] for m in rws])
    A = [[f"{D['changes'][(m, n)]['net']:+.1f}\n{100 * D['changes'][(m, n)]['changed']:.0f}%".replace("-", "−")
          for n in SIZES] for m in rws]
    norm = TwoSlopeNorm(vmin=-2.5, vcenter=0, vmax=2.5)
    im = ns.heatmap(ax, M, diverging(), norm, row_labels=[m if m != "all three models" else "All three" for m in rws],
                    col_labels=[str(n) for n in SIZES], annotate=A, size=5.0, light_text=0.62)
    ax.axhline(2.5, color="white", lw=2.0)
    ax.set_xlabel("Team size (drones)")
    return im


# ----------------------------------------------------------------------------- e
def panel_e(ax, D):
    arms = [("Argon coordinator (check A)", "Argon as coordinator", ns.MODEL_RAMP["Gemini 4 Argon"], "*",
             True),
            ("Argon threshold drones", "Argon as threshold drones", ns.COL["threshold"], "^", False),
            ("cheap threshold drones", "Inexpensive threshold drones", ns.COL["threshold"], "^", True)]
    for gi, n in enumerate((32, 128)):
        for ai, (key, lab, c, mk, filled) in enumerate(arms):
            y = gi * 4.2 + (2 - ai)
            s, x = D["argon"][(n, "simple", key)], D["argon"][(n, "complex", key)]
            m = 100 * (s + x) / 2
            ax.plot([100 * x, 100 * s], [y, y], color=c, lw=0.7, zorder=2, solid_capstyle="butt")
            ax.plot([m], [y], lw=0, marker=mk, ms=5.2 if mk == "*" else 3.4, color=c, mfc=c if filled else "white",
                    mec=c, mew=0.8, zorder=3)
            if gi == 1:
                ax.text(-0.04, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=5.5)
            else:
                ax.text(-0.04, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=5.5)
        ax.text(1.0, gi * 4.2 + 2.75, f"{n} drones", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=5.5, color=ns.INK2)
        t = D[f"SC4-coord-{n}"]
        ax.text(1.0, gi * 4.2 - 0.45, f"drones minus coordinator {100 * t[0]:+.1f} [{100 * t[1]:+.1f}, "
                f"{100 * t[2]:+.1f}]".replace("-", "−").replace("+−", "−"),
                transform=ax.get_yaxis_transform(), ha="right", va="top", fontsize=5.2, color=ns.INK)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-1.6, 7.3)
    ax.set_xlim(55, 100)
    ax.set_xlabel("Victims rescued (%)")


def head(fig, x, y, letter, text):
    fig.text(x, y, letter, fontsize=8, fontweight="bold", va="top", ha="left")
    fig.text(x + 0.022, y - 0.003, text, fontsize=6.5, va="top", ha="left", linespacing=1.15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ns.ROOT / "experiments/RESULTS_NC.md"))
    ap.add_argument("--out", default="nat_fig3_centres")
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    D = parse(Path(a.results).read_text())
    ns.apply()
    H = 150
    fig = plt.figure(figsize=(ns.DOUBLE, H * ns.MM))
    head(fig, 0.008, 0.985, "a", "With the planner's proposal, an inexpensive centre stops\ndeclining as the team grows and leads local rules "
                                 "at 128 drones")
    ax = fig.add_axes([0.075, 0.585, 0.235, 0.33])
    panel_a(ax, D)
    head(fig, 0.50, 0.985, "b", "Inexpensive centres fall behind by 8 or 9 drones (gpt-oss 20B at every\nsize); the planner tool puts all three level or ahead at 128 drones")
    for k, m in enumerate(CHEAP):
        b = fig.add_axes([0.545 + k * 0.152, 0.585, 0.13, 0.25])
        panel_b(b, D, m, k == 0)
        if k == 0:
            b.set_ylabel("Centre minus best decentralized\ndesign (percentage points)", fontsize=6.0)
        b.set_xlabel("Read load (tokens per call)", fontsize=6.0)
    hs = [plt.Line2D([], [], color=ns.MODEL_RAMP["Gemini 2.5 Flash-Lite"], marker="o", ms=3, lw=1.0)] + [
        plt.Line2D([], [], color=c, ls=ls, marker=mk, ms=ms + 0.3, mfc=c if f else "white", mec=c, lw=0.8)
        for _, c, mk, ls, f, ms in B_ARMS]
    fig.legend(hs, ["Raw reports (marker: model)", "State table", "Per district", "Planner tool"],
               loc="upper left", bbox_to_anchor=(0.515, 0.935), ncol=4, fontsize=5.6, handlelength=2.0,
               columnspacing=1.0, frameon=False)
    # row 2
    head(fig, 0.008, 0.46, "c", "Changing a proposal to send a drone to a site\nhurt; pulling a drone off a site "
                                "helped")
    c = fig.add_axes([0.085, 0.135, 0.24, 0.255])
    im = panel_c(c, D)
    ns.colorbar(fig, im, [0.105, 0.052, 0.20, 0.011], orientation="horizontal",
                label="Helped minus hurt (% of changed orders)", ticks=[-40, -20, 0, 20, 40],
                ticklabels=["−40", "−20", "0", "20", "40"], size=5.4)
    head(fig, 0.38, 0.46, "d", "Edits cost more good orders than they fixed\nat almost every size")
    d = fig.add_axes([0.475, 0.135, 0.215, 0.255])
    imd = panel_d(d, D)
    d.text(1.0, 1.02, "per cell: net per 100 orders; share of proposals changed", transform=d.transAxes,
           ha="right", va="bottom", fontsize=5.0, color=ns.INK2)
    ns.colorbar(fig, imd, [0.49, 0.052, 0.185, 0.011], orientation="horizontal",
                label="Helped minus hurt (per 100 orders)", ticks=[-2, -1, 0, 1, 2],
                ticklabels=["−2", "−1", "0", "1", "2"], size=5.4)
    head(fig, 0.73, 0.46, "e", "The same frontier model does better\nas the centre than as drones")
    e = fig.add_axes([0.86, 0.135, 0.13, 0.255])
    panel_e(e, D)
    ns.lint(fig)
    ns.save(fig, a.out, outdir=a.outdir or None, tight=False)


if __name__ == "__main__":
    main()
