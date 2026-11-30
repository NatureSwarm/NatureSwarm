"""A coordinator with a planner tool, and span-of-control breakpoints (registrations/prereg_planner_tool.md).

Every value is parsed from the section "## A coordinator with a planner tool, and span-of-control breakpoints" of
experiments/RESULTS_NC.md (written by scripts/nc_planner_tool.py), so the figure cannot drift from the results file.
Style: scripts/nature_style.py (183 mm wide; direct labels).

  a  victims rescued by team size (simple and complex world): raw-report, state-table and tool-using coordinators
     (cheap models: mean of three), the greedy planner, and the best decentralized design
  b  left: share of the planner's proposals the models changed, by team size and model; right: changed orders that
     helped and hurt by the order-quality rule, per 100 orders (three models pooled)
  c  exploratory: the team size from which each model's coordinator stays behind (breakpoint), with 95% intervals

  python3 scripts/nature_fig_planner_tool.py [--results path] [--out name]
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

HEAD = "## A coordinator with a planner tool, and span-of-control breakpoints"
SIZES = [8, 16, 32, 64, 128]
CHEAP = "mean of the three cheap models"
PURPLE, PURPLE_L, PURPLE_D = ns.COL["coordinator"], ns.COL["two-level coordinator"], "#3d2a85"
TOOLC = "#2d1b69"
STYLE = {  # arm: colour, marker, line style, filled, label
    "raw-report coordinator": (PURPLE_L, "o", (0, (3, 1.5)), False, "raw-report\ncoordinator"),
    "state-table coordinator": (PURPLE, "o", "-", True, "state-table\ncoordinator"),
    "tool-using coordinator": (TOOLC, "P", "-", True, "tool-using\ncoordinator"),
    "greedy planner": (ns.INK2, "X", (0, (1, 1.2)), True, "greedy planner\n(no model)"),
    "best decentralized design": (ns.COL["threshold"], "^", "-", True, "best decentralized\ndesign"),
}
MODELS = ["Gemini 4 Argon", "Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B"]
CHEAP_MODELS = ["Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B"]
BP = {  # breakpoint rows of panel c: comparison label in the table, marker, filled, offset, legend text
    "raw-report coordinator vs best decentralized design": ("o", True, 0.0, "raw-report coordinator vs best decentralized design"),
    "raw-report coordinator vs threshold drones (same model)": ("^", False, -0.24, "raw-report coordinator vs threshold drones"),
    "raw-report coordinator vs its own model's threshold drones (32 and 128 drones, seeds 0-1)":
        ("^", False, -0.24, None),
    "tool-using coordinator vs best decentralized design": ("P", True, 0.24, "tool-using coordinator vs best decentralized design"),
}
LEFT, RIGHT = 5.2, 196.0          # where '8 or fewer' and 'beyond 128' are drawn on the team-size axis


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


def size_value(s):
    """('in' | 'below' | 'beyond', team size) from a table entry."""
    s = s.strip()
    if s.startswith("beyond"):
        return "beyond", math.inf
    if "or fewer" in s:
        return "below", 8.0
    v = num(s)
    return ("in", v) if v is not None else ("na", None)


def parse(res):
    S = section(res, HEAD)
    out = {"score": {}, "changes": {}, "bp": {}}
    part = sub(S, "### Fraction rescued by team size")
    for world, label, nxt in (("simple", "**Simple world**", "**Complex world**"),
                              ("complex", "**Complex world**", "Both worlds")):
        block = part[part.index(label):]
        block = block[:block.index(nxt)]
        for r in rows(block):
            if len(r) >= 7 and r[0] != "arm":
                out["score"][(world, r[0], r[1])] = [num(x) if x != "-" else None for x in r[2:7]]
    ch = sub(S, "### Changes to the planner's proposals")
    first = ch.split("By world")[0]
    for r in rows(first):
        if len(r) == 11 and r[0] != "model":
            out["changes"][(r[0], int(r[1]))] = {"orders": num(r[2]), "changed": num(r[3]), "novalid": num(r[4]),
                                                 "q_prop": num(r[5]), "q_eff": num(r[6]), "help": num(r[7]),
                                                 "hurt": num(r[8]), "neutral": num(r[9]), "net": num(r[10])}
    bp = sub(S, "### Exploratory: span of control as a breakpoint")
    bp = bp.split("**Capacity and leave-one-model-out prediction**")[0]
    for r in rows(bp):
        if len(r) == 8 and r[0] != "comparison":
            lo, hi = [x.strip() for x in r[4].strip("[]").split(",")]
            out["bp"][(r[0], r[1])] = {"x": size_value(r[3]), "lo": size_value(lo), "hi": size_value(hi),
                                       "beyond": num(r[5]), "tokens": r[7]}
    return out


def spread(ys, gap):
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [ys[i] for i in order]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + gap)
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def panel_a(ax, D, world, labels):
    ys, items = [], []
    for arm, (c, mk, ls, filled, lab) in STYLE.items():
        model = "no model" if arm == "greedy planner" else CHEAP
        v = D["score"].get((world, arm, model))
        if v is None:
            continue
        xs = [n for n, y in zip(SIZES, v) if y is not None]
        yy = [100 * y for y in v if y is not None]
        if not yy:
            continue
        ax.plot(xs, yy, color=c, lw=1.0, ls=ls, marker=mk, ms=3.0, mfc=c if filled else "white", mec=c, mew=0.7,
                zorder=4 if arm == "tool-using coordinator" else 3)
        ys.append(yy[-1])
        items.append((lab, c))
    ax.set_xscale("log", base=2)
    ax.set_xticks(SIZES)
    ax.set_xticklabels([str(n) for n in SIZES])
    ax.minorticks_off()
    ax.set_xlim(6.5, 150)
    ax.set_xlabel("Drones")
    ax.set_ylim(20 if world == "complex" else 40, 100)
    ns.ygrid(ax)
    ns.title(ax, f"{world.capitalize()} world")
    if labels:
        for (lab, c), y in zip(items, spread(ys, 7.5)):
            ax.annotate(lab, (128, y), xytext=(5, 0), textcoords="offset points", color=c, fontsize=5.4,
                        va="center", ha="left", annotation_clip=False)


def panel_b1(ax, D):
    ys, items = [], []
    for m in CHEAP_MODELS:
        v = [D["changes"].get((m, n)) for n in SIZES]
        xs = [n for n, x in zip(SIZES, v) if x]
        yy = [100 * x["changed"] for x in v if x]
        if not yy:
            continue
        c = ns.MODEL_RAMP[m]
        ax.plot(xs, yy, color=c, lw=1.0, marker="o", ms=2.8, mec=c, mfc=c)
        ys.append(yy[-1])
        items.append((m, c))
    v = [D["changes"].get(("all three models", n)) for n in SIZES]
    xs = [n for n, x in zip(SIZES, v) if x]
    yy = [100 * x["changed"] for x in v if x]
    if yy:
        ax.plot(xs, yy, color=ns.INK, lw=1.2, marker="o", ms=2.8, mfc="white", mec=ns.INK, zorder=4)
        ys.append(yy[-1])
        items.append(("all three", ns.INK))
    ax.set_xscale("log", base=2)
    ax.set_xticks(SIZES)
    ax.set_xticklabels([str(n) for n in SIZES])
    ax.minorticks_off()
    ax.set_xlim(6.5, 150)
    top = max(ys + [10]) if ys else 10
    ax.set_ylim(0, max(10, math.ceil(1.15 * max([100 * x["changed"] for x in D["changes"].values()] + [top]) / 5) * 5))
    ax.set_xlabel("Drones")
    ax.set_ylabel("Proposals changed (%)")
    ns.ygrid(ax)
    ns.title(ax, "Edits to the plan")
    handles = [plt.Line2D([], [], color=c, lw=1.2 if lab == "all three" else 1.0, marker="o", ms=2.8,
                          mfc="white" if lab == "all three" else c, mec=c,
                          label="all three models" if lab == "all three" else lab) for lab, c in items]
    ax.legend(handles=handles, loc="upper right", fontsize=5.2, handlelength=1.4, borderaxespad=0.2,
              labelspacing=0.35, frameon=False)


def panel_b2(ax, D):
    xs, helps, hurts, nets = [], [], [], []
    for i, n in enumerate(SIZES):
        x = D["changes"].get(("all three models", n))
        if not x or not x["orders"]:
            continue
        xs.append(i)
        helps.append(100 * x["help"] / x["orders"])
        hurts.append(-100 * x["hurt"] / x["orders"])
        nets.append(x["net"])
    ax.bar(xs, helps, width=0.62, color=ns.INK2, lw=0)
    ax.bar(xs, hurts, width=0.62, color="white", edgecolor=ns.INK2, lw=0.6, hatch="//////")
    ax.plot(xs, nets, lw=0, marker="D", ms=3.0, color=TOOLC, zorder=4)
    ns.zero(ax)
    ax.set_xticks(range(len(SIZES)))
    ax.set_xticklabels([str(n) for n in SIZES])
    ax.set_xlim(-0.6, len(SIZES) - 0.4)
    lim = max([abs(v) for v in helps + hurts + nets] + [1.0]) * 1.25
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Drones")
    ax.set_ylabel("Changed orders per 100 orders")
    ns.title(ax, "Did the edits help?")
    if xs:
        k = xs[-1]
        ax.annotate("helped", (k, helps[-1]), xytext=(9, 3), textcoords="offset points", fontsize=5.2,
                    color=ns.INK2, ha="left", va="bottom", annotation_clip=False)
        ax.annotate("hurt", (k, hurts[-1]), xytext=(9, -3), textcoords="offset points", fontsize=5.2,
                    color=ns.INK2, ha="left", va="top", annotation_clip=False)
        ax.annotate("net", (k, nets[-1]), xytext=(9, 0), textcoords="offset points", fontsize=5.2,
                    color=TOOLC, ha="left", va="center", annotation_clip=False)


def _pos(v):
    kind, x = v
    if kind == "beyond":
        return RIGHT
    if kind == "below":
        return LEFT
    return x


def panel_c(ax, D):
    ymap = {m: len(MODELS) - 1 - i for i, m in enumerate(MODELS)}
    shown = {}
    for (comp, model), r in D["bp"].items():
        if comp not in BP or model not in ymap or r["x"][0] == "na":
            continue
        mk, filled, dy, lab = BP[comp]
        c = ns.MODEL_RAMP.get(model, ns.INK2)
        if comp.startswith("tool-using"):
            c = TOOLC
        y = ymap[model] + dy
        x, lo, hi = _pos(r["x"]), _pos(r["lo"]), _pos(r["hi"])
        ax.plot([lo, hi], [y, y], color=c, lw=0.9, solid_capstyle="butt", zorder=3)
        ax.plot([x], [y], marker=mk, ms=3.6, color=c, mfc=c if filled else "white", mec=c, mew=0.8, lw=0, zorder=4)
        if r["x"][0] == "beyond":
            ax.annotate("", (RIGHT + 40, y), (RIGHT + 6, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.7,
                                                                             mutation_scale=5), annotation_clip=False)
        if r["x"][0] == "below":
            ax.annotate("", (LEFT - 0.9, y), (LEFT - 0.2, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.7,
                                                                              mutation_scale=5), annotation_clip=False)
        if lab and filled == (comp.startswith("raw")) or (lab and comp.startswith("raw-report coordinator vs thr")):
            shown[comp] = (mk, filled)
    for m, y in ymap.items():
        ax.text(-0.02, y, m, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=5.6,
                color=ns.MODEL_RAMP.get(m, ns.INK2) if m != "gpt-oss 20B" else "#8f80c4")
    ax.axvspan(4.0, 7.0, color="#f3f3f3", lw=0, zorder=0)
    ax.axvspan(150, 300, color="#f3f3f3", lw=0, zorder=0)
    ax.set_xscale("log", base=2)
    ax.set_xlim(4.0, 300)
    ax.set_xticks([LEFT] + SIZES + [RIGHT])
    ax.set_xticklabels(["behind\nat 8"] + [str(n) for n in SIZES] + ["beyond\n128"])
    ax.minorticks_off()
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(MODELS) - 0.4)
    ax.set_xlabel("Team size from which the centre stays behind (drones)")
    ns.title(ax, "Span of control as a breakpoint (exploratory)")
    ax.xaxis.grid(True, color="#ececec", lw=0.4)
    handles = []
    for comp in ("raw-report coordinator vs best decentralized design",
                 "raw-report coordinator vs threshold drones (same model)",
                 "tool-using coordinator vs best decentralized design"):
        mk, filled, dy, lab = BP[comp]
        if not any(k[0] == comp for k in D["bp"]):
            continue
        c = TOOLC if comp.startswith("tool") else ns.INK2
        handles.append(plt.Line2D([], [], marker=mk, color=c, mfc=c if filled else "white", mec=c, lw=0.9, ms=3.4,
                                  label=lab))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.02, -0.36), fontsize=5.2, ncol=1,
              handletextpad=0.4, borderaxespad=0, frameon=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ns.ROOT / "experiments/RESULTS_NC.md"))
    ap.add_argument("--out", default="nat_fig_planner_tool")
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    D = parse(Path(a.results).read_text())
    ns.apply()
    plt.rcParams["savefig.bbox"] = "standard"           # the whole 183 mm canvas
    fig = plt.figure(figsize=(ns.DOUBLE, 132 * ns.MM))
    a1 = fig.add_axes([0.065, 0.60, 0.20, 0.34])
    a2 = fig.add_axes([0.31, 0.60, 0.20, 0.34])
    panel_a(a1, D, "simple", labels=False)
    panel_a(a2, D, "complex", labels=True)
    a1.set_ylabel("Victims rescued (%)")
    ns.letter(a1, "a", x=-0.3)
    b1 = fig.add_axes([0.745, 0.60, 0.15, 0.34])
    panel_b1(b1, D)
    ns.letter(b1, "b", x=-0.45)
    b2 = fig.add_axes([0.745, 0.10, 0.15, 0.34])
    panel_b2(b2, D)
    c = fig.add_axes([0.19, 0.22, 0.42, 0.22])
    panel_c(c, D)
    ns.letter(c, "c", x=-0.30, y=1.10)
    out = Path(a.outdir) if a.outdir else ns.FIGDIR
    fig.savefig(out / f"{a.out}.pdf", bbox_inches=None)
    fig.savefig(out / f"{a.out}.png", dpi=300, bbox_inches=None)
    plt.close(fig)
    print("wrote", out / a.out)


if __name__ == "__main__":
    main()
