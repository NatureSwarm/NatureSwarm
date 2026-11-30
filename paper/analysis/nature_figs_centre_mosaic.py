"""Figs. 3 and 4 of the Nature draft, drawn natively in the house style (scripts/nature_style.py).

Fig. 3 (nat_fig3_centre): a single centre is easy to mislead, cut off or slow down.
  a  nest-site selection with two lying scouts: change in score per design (18 cells) and the share of episodes that
     chose the promoted cavity; the pre-registered coordinator-versus-bee comparison is marked.
  b  drone rescue under disruption: change in victims rescued from the reference mission (15 cells), one column per
     disruption, with the coordinator's rank among the 15 designs.
  c  realistic constraints: realistic minus idealized score in the same cell (27 cells, cluster-bootstrap intervals).
  d  share of agent-ticks spent waiting, idealized and realistic.
  e  a frontier centre under stress (study E): change of the inexpensive coordinators and the Gemini 4 Argon
     coordinator with lying scouts, a silent base and the realistic constraints, with the pre-registered verdicts.
Fig. 4 (nat_fig4_mosaic): Mosaic on held-out cells.
  a  fragile missions: score per design with 95% bootstrap intervals over the 12 cells of each mission.
  b  the seven pre-registered primary outcomes (Mosaic minus comparator, two-way cluster-bootstrap intervals).
  c  list price per episode against score on the 30 held-out missions, with the router.
Extended Data (nat_ed_infoload): study D, Mosaic with neighbour-only against whole-network relay.
  a  the difference by team size in both worlds; b  by model at 128 drones; c  prompt tokens per call by team size
     with the exponents; d  duplicate, stale and cross-district site choices of the two variants.

Every summary value (means, intervals, ranks, shares, verdicts) is parsed from experiments/RESULTS_NC.md. The faint
dots are the cells behind those means, read from the stored episodes with the analysis code that wrote each section
(scripts/nc_targeted.py, rescue_robustness.py, nc_realistic.py, nc_design_confirm.py); the script stops if their mean
differs from the value in RESULTS_NC.md. Fig. 3e and the study D figure use RESULTS_NC.md values only. The intervals
of Fig. 4a are not in RESULTS_NC.md; they are recomputed with the bootstrap of scripts/nc_design_confirm.py (boot_ci)
around the means it reports. Scores are shown on the 0 to 100 scale of the text (RESULTS fractions times 100). No
model calls.

  python3 scripts/nature_figs_centre_mosaic.py   # writes nat_fig3_centre, nat_fig4_mosaic, nat_ed_infoload (.pdf, .png)
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nature_style as ns  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import transforms  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

RES = (ns.ROOT / "experiments/RESULTS_NC.md").read_text()
GREY = "#8f8f8f"                                   # designs without a colour of their own in ns.COL
BAND = "#f2eff9"                                   # light tint behind the coordinator's rows
BAND_M = "#fbeef3"                                 # light tint behind Mosaic's rows
CI_RE = re.compile(r"([+-]?\d+\.\d+) \[([+-]?\d+\.\d+), ([+-]?\d+\.\d+)\]")


# ----------------------------------------------------------------------------- RESULTS_NC.md
def section(head):
    i = RES.index(head + "\n")
    j = RES.find("\n## ", i + 5)
    return RES[i:j if j > 0 else None]


def sub(text, head):
    i = text.index(head + "\n")
    j = text.find("\n### ", i + 5)
    return text[i:j if j > 0 else None]


def table_after(text, marker):
    """the first Markdown table after `marker`, as lists of cells (separator row dropped)"""
    out, started = [], False
    for line in text[text.index(marker):].splitlines():
        if line.startswith("|"):
            started = True
            if not line.startswith("|---"):
                out.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif started:
            break
    return out


def ci(s):
    """'+0.412 [+0.329, +0.499]' -> (41.2, 32.9, 49.9) on the 0 to 100 scale"""
    return tuple(100 * float(x) for x in CI_RE.search(s).groups())


def same(what, a, b, tol=0.051):
    """a cell mean recomputed from the episodes must equal the value in RESULTS_NC.md (0 to 100 scale, 3 decimals)"""
    if not abs(a - b) <= tol:
        raise SystemExit(f"{what}: episodes give {a:.3f}, RESULTS_NC.md {b:.3f}")


# ----------------------------------------------------------------------------- summary values
NEST = ["solitary", "bee", "ant", "flock", "hierarchy", "broadcast", "bee-noassess"]
RESCUE11 = ["solitary", "bee", "ant", "flock", "hierarchy", "broadcast", "threshold", "wolf", "school", "slime",
            "firefly"]
RESCUE15 = RESCUE11 + ["bee-verify", "school-strict", "flock-verified", "ant-noentry"]
DISRUPT = [("rescue-basefail", "### Basefail (rescue-basefail)", "base silent, ticks 15 to 44"),
           ("rescue-blackout", "### Blackout (rescue-blackout)", "radios reach 3 cells, not 12"),
           ("rescue-misinfo", "### Misinfo (rescue-misinfo)", "false reports")]
REAL = ["solitary", "bee", "ant", "flock", "roost", "board", "broadcast", "coordinator", "two-level coordinator"]
FRAGILE = [("nest-k7-liars", "nature", "lying scouts"), ("trail-block-early", "nature", "early block"),
           ("rescue-clustered", "rescue", "reference"), ("rescue-misinfo", "rescue", "false reports"),
           ("rescue-basefail", "rescue", "base failure"), ("rescue-blackout", "rescue", "radio loss")]
CONF_NATURE = ["solitary", "bee", "board", "hierarchy", "roost-v3"]
CONF_RESCUE = ["solitary", "bee", "broadcast", "hierarchy", "roost-v1"]

NAME = {"solitary": "solitary", "bee": "bee", "ant": "ant", "flock": "flock", "hierarchy": "coordinator",
        "coordinator": "coordinator", "broadcast": "broadcast", "board": "board", "threshold": "original threshold",
        "wolf": "wolf", "school": "school", "slime": "slime mould", "firefly": "firefly",
        "bee-noassess": "bee, no own inspection", "roost": "Mosaic", "roost-v3": "Mosaic", "roost-v1": "Mosaic",
        "Roost": "Mosaic", "two-level coordinator": "two-level coordinator", "Solitary": "solitary", "Bee": "bee",
        "Board": "board", "Coordinator": "coordinator", "Broadcast": "broadcast", "Router (hand-set)": "router"}


def colour(name):
    if name == "bee, no own inspection":
        return ns.COL["bee"]
    if name == "original threshold":               # ns.COL["threshold"] is the fixed design; this is the original
        return GREY
    return ns.COL.get(name, GREY)


def marker(name):
    if name == "bee, no own inspection":
        return ns.MARK["bee"]
    if name == "original threshold":
        return ns.MARK["threshold"]
    return ns.MARK.get(name, "o")


def summaries():
    S = {}
    # Fig. 3a: nest-k7-liars minus nest-k7-static in the same cell, and the promoted cavity
    tg = section("## NatureEnv targeted missions and iterated designs")
    mis = sub(tg, "### Misinformation: nest-k7-liars against nest-k7-static")
    S["nest"] = {r[0]: ci(r[5]) for r in table_after(mis, "Paired differences on nest-k7-liars") if r[0] in NEST}
    loss = {r[0]: (ci(r[2])[0], 100 * float(r[5])) for r in table_after(mis, "Misinformation loss") if r[0] in NEST}
    S["promoted"] = {o: loss[o][1] for o in NEST}
    for o in NEST:
        same(f"nest {o}: change = -loss", S["nest"][o][0], -loss[o][0], 0.001)
    line = section("## Bee robustness checks (round 2)").split("Mean loss per design (score on nest-k7-static minus "
                                                                 "nest-k7-liars)")[1].split("\n")[0]
    for o, v, share in re.findall(r"([a-z-]+) (-?\d\.\d+), (\d\.\d+)", line):
        same(f"nest {o}: Bee robustness line", -100 * float(v), S["nest"][o][0], 0.001)
        same(f"nest {o}: promoted share", 100 * float(share), S["promoted"][o], 0.001)
    h1a = next(r for r in table_after(tg, "### Planned comparisons, family A") if r[0] == "H1a")
    S["H1a"] = {"diff": ci(h1a[4]), "cells": h1a[5], "held": h1a[8] == "yes"}
    # Fig. 3b: loss relative to rescue-clustered, and the coordinator's rank among the 15 designs
    rr = section("## RescueEnv robustness and iterated designs")
    S["rescue"], S["rank"] = {}, {}
    for mi, head, _ in DISRUPT:
        t = table_after(sub(rr, head), "| design")
        S["rescue"][mi] = {r[0]: ci(r[5]) for r in t if r[0] in RESCUE11}
        rescued = {r[0]: float(r[2].split()[0]) for r in t if r[0] in RESCUE15}
        assert len(rescued) == 15 and len(S["rescue"][mi]) == 11, mi
        h = rescued["hierarchy"]
        if any(v == h for o, v in rescued.items() if o != "hierarchy"):
            raise SystemExit(f"{mi}: tie at three decimals, the rank is not determined by RESULTS_NC.md")
        S["rank"][mi] = 1 + sum(v > h for v in rescued.values())
    summ = sub(rr, "### Summary").split("\n- ")
    for mi, bullet in (("rescue-basefail", "Base failure"), ("rescue-blackout", "With radios reaching 3 cells"),
                       ("rescue-misinfo", "False reports")):
        text = next(b for b in summ if b.startswith(bullet))
        same(f"rank {mi} in the summary", float(re.search(r"rank(?:ed|ing) (\d+) of 15", text).group(1)),
             S["rank"][mi], 0)
    # Fig. 3c, d: realistic-constraint worlds
    rl = section("## Realistic-constraint worlds: latency, bandwidth and continuous time")
    t = table_after(sub(rl, "### Scores in both conditions and the change caused by the constraints"), "| design")
    S["real"] = {r[0]: {"change": ci(r[3]), "cells": int(r[4])} for r in t if r[0] in REAL}
    t = table_after(sub(rl, "### Waiting share and time to first action"), "| design")
    S["wait"] = {r[0]: (100 * float(r[1]), 100 * float(r[2])) for r in t if r[0] in REAL}
    assert len(S["real"]) == len(S["wait"]) == 9
    # Fig. 4a: scores by mission on the held-out cells
    cf = section("## Developed nature-inspired design: development and held-out confirmation")
    t = table_after(sub(cf, "### Confirmation scores (normalized score; NatureEnv)"), "By mission")
    head = t[0]
    S["conf"] = {}
    for r in t:
        if r[0] in ("nest-k7-liars", "trail-block-early"):
            S["conf"][r[0]] = {o: 100 * float(r[head.index(o)]) for o in CONF_NATURE}
    t = table_after(sub(cf, "### Confirmation scores (rescued fraction; RescueEnv)"), "| mission")
    head = t[0]
    for r in t:
        if r[0].startswith("rescue-"):
            S["conf"][r[0]] = {o: 100 * float(r[head.index(o)]) for o in CONF_RESCUE}
    # Fig. 4b: the seven pre-registered primary outcomes
    t = table_after(sub(cf, "### Pre-registered primary outcomes"), "| id")
    S["prim"] = [{"id": r[0], "text": r[1], "ci": ci(r[3]), "verdict": r[8],
                  "margin": -3.0 if "margin -0.03" in r[1] else 0.0} for r in t if re.fullmatch(r"H\d", r[0])]
    assert [p["id"] for p in S["prim"]] == [f"H{i}" for i in range(1, 8)]
    # Fig. 4c: cost and score on the held-out cells (router study)
    rt = section("## Behaviour router: context-sensitive nature-inspired features")
    t = table_after(sub(rt, "### Cost, efficiency, latency proxy and losses (held-out cells)"), "| world")
    S["cost"] = [{"world": r[0], "design": NAME[r[1]], "episodes": int(r[2]), "score": 100 * float(r[3]),
                  "usd": float(r[5])} for r in t[1:] if r[1] in NAME]
    S.update(info_load())
    same("E1 cheap coordinators = Fig. 3a coordinator", S["E"]["E1"]["cheap"][0], S["nest"]["hierarchy"][0], 0.001)
    return S


ARGON, CHEAP = "coordinator, Gemini 4 Argon", "coordinator, three cheap models"
D_DESIGNS = {"Mosaic, contact relay": "Mosaic, neighbour-only relay",
             "Mosaic, network relay": "Mosaic, whole-network relay",
             "coordinator": "coordinator", "bee": "bee", "threshold2": "fixed threshold"}
D_MODELS = ["Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B"]


def neg(t):
    """a loss with its interval -> the change with its interval"""
    m, lo, hi = t
    return -m, -hi, -lo


def info_load():
    """study D (Extended Data figure) and study E (Fig. 3e)"""
    il = section("## Information load and a capable centre under stress")
    E = {}
    for key, head in (("E1", "### Study E1: misinformation in nest-site selection"),
                      ("E2", "### Study E2: base failure in drone rescue")):
        rows_ = {r[0]: r for r in table_after(sub(il, head), "| design")}
        E[key] = {"argon": neg(ci(rows_[ARGON][4])), "cheap": neg(ci(rows_[CHEAP][4]))}
    t = table_after(sub(il, "### Study E3: the realistic-constraint layer"), "| mission")
    rows_ = {r[1]: r for r in t if r[0] == "all"}
    E["E3"] = {}
    for k, name in (("argon", ARGON), ("cheap", "coordinator, cheap models")):
        r = rows_[name]
        E["E3"][k] = ci(r[4])
        E["E3"]["wait_" + k] = (100 * float(r[5]), 100 * float(r[6]))
    E["verdict"] = {r[0]: r[-1] for r in table_after(sub(il, "### Study E: pre-registered tests"), "| test")}
    same("E1 cheap coordinators = Fig. 3a coordinator", E["E1"]["cheap"][0],
         -float(re.search(r"cheap coordinators (\d\.\d+)", sub(il, "### Study E: summary")).group(1)) * 100, 0.001)
    D = {}
    head = "### Study D: contact Mosaic against network Mosaic, the coordinator and threshold2, by size"
    t = table_after(sub(il, head), "| world")
    D["diff"] = {r[0]: [ci(c) for c in r[2:7]] for r in t if r[1] == "contact minus network Mosaic"}
    t = table_after(sub(il, "### Study D: secondary tests (no correction)"), "| test")
    D["by_model"] = {m: ci(next(r[3] for r in t if r[0] == f"SD1-D2-{m}")) for m in D_MODELS}
    D["by_world_128"] = {w: ci(next(r[3] for r in t if r[0] == f"SD1-D2-{w}")) for w in ("simple", "complex")}
    t = table_after(sub(il, "### Study D: pre-registered primary tests"), "| test")
    D["prim"] = {r[0]: {"ci": ci(r[3]), "verdict": r[-1]} for r in t if r[0] in ("D1", "D2", "D3")}
    for w in ("simple", "complex"):                  # the 128-drone column is the SD1 row of that world
        same(f"D 128 drones {w}", D["diff"][w][-1][0], D["by_world_128"][w][0], 0.001)
    t = table_after(sub(il, "### Study D: information load and mechanism"), "| design")
    D["mech"] = {(D_DESIGNS[r[0]], r[1]): ([float(x) for x in r[2:7]], CI_RE.search(r[7]) and
                                            tuple(float(x) for x in CI_RE.search(r[7]).groups()))
                 for r in t if r[0] in D_DESIGNS}
    return {"E": E, "D": D}


# ----------------------------------------------------------------------------- cells from the stored episodes
def cells(S):
    """the cells behind the means of RESULTS_NC.md, from the episodes and the analysis code of each section"""
    cwd, argv = os.getcwd(), sys.argv
    os.chdir(ns.ROOT)
    sys.path.insert(0, str(package_root()))
    sys.argv = sys.argv[:1]                          # nc_analysis reads sys.argv[1] at import
    import nc_targeted as T
    import rescue_robustness as RR
    import nc_realistic as NR
    import nc_design_confirm as DC
    from nc_design_run import RESCUE_CONFIRM
    sys.argv = argv
    C = {}
    # 3a
    df, _ = T.dataset()
    ref = T.add_norm(df, df[df.model.isin(T.MODELS) & df.seed.isin(range(6))])
    A = ref[ref.model.isin(T.MODELS) & ref.seed.isin(range(6))]
    liars, static = T.cells(A, "nest-k7-liars"), T.cells(A, "nest-k7-static")
    C["nest"] = {o: 100 * (liars[o] - static[o]).dropna().to_numpy() for o in NEST}
    for o in NEST:
        assert len(C["nest"][o]) == 18
        same(f"nest {o}", C["nest"][o].mean(), S["nest"][o][0])
    # 3b
    rdf = RR.load(str(ns.ROOT / "experiments/nc/rescue_robust"))
    w = RR.cells(rdf, "score")
    designs = [o for o in RR.MAIN_ORGS + RR.VARIANTS if (rdf.org == o).any()]
    C["rescue"] = {}
    for mi, _, _ in DISRUPT:
        C["rescue"][mi] = {o: 100 * RR.loss(w, mi, o).dropna().to_numpy() for o in RESCUE11}
        for o in RESCUE11:
            assert len(C["rescue"][mi][o]) == 15
            same(f"{mi} {o}", C["rescue"][mi][o].mean(), S["rescue"][mi][o][0])
        same(f"{mi} rank", RR.rank_of(rdf, mi, "hierarchy", designs)[0], S["rank"][mi], 0)
    # 3c, d
    rd = NR.load()
    P = rd[rd.model.isin(NR.PRIMARY_MODELS)]
    W, Ww = NR.wide(P), NR.wide(P, "wait")
    C["real"], C["wait"] = {}, {}
    for x in NR.DESIGNS:
        d = NR.change(W, x)
        lab = NR.DLABEL[x]
        C["real"][lab] = (100 * d["diff"].to_numpy(), d.mission.str.contains("migrate").to_numpy())
        same(f"realistic change {lab}", C["real"][lab][0].mean(), S["real"][lab]["change"][0])
        assert len(d) == S["real"][lab]["cells"]
        C["wait"][lab] = 100 * Ww[(x, "realistic")].dropna().to_numpy()
        same(f"waiting {lab} idealized", 100 * Ww[(x, "ideal")].mean(), S["wait"][lab][0])
        same(f"waiting {lab} realistic", C["wait"][lab].mean(), S["wait"][lab][1])
    # 4a
    ne = DC.nature_confirm("roost-v3")
    re_ = DC.load_rescue(DC.RE_MODELS, DC.RE_SEEDS, DC.RE_REF + ["roost-v1"], RESCUE_CONFIRM)
    C["conf"] = {}
    for mi, world, _ in FRAGILE:
        frame, val, orgs = (ne, "norm", CONF_NATURE) if world == "nature" else (re_, "score", CONF_RESCUE)
        C["conf"][mi] = {}
        for o in orgs:
            v = frame[(frame.mission == mi) & (frame.org == o)][val].dropna().to_numpy()
            assert len(v) == 12, (mi, o, len(v))
            lo, hi = DC.boot_ci(v)                   # the interval of the confirmation figure (4000 resamples)
            C["conf"][mi][o] = (100 * v, 100 * lo, 100 * hi)
            same(f"held-out {mi} {o}", 100 * v.mean(), S["conf"][mi][o])
    os.chdir(cwd)
    return C


# ----------------------------------------------------------------------------- drawing helpers
class Canvas:
    """a figure laid out in millimetres from its top-left corner"""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w * ns.MM, h * ns.MM))

    def axes(self, x, y, w, h):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h])

    def text(self, x, y, s, **kw):
        kw = {"fontsize": 6.5, "color": ns.INK2, "va": "baseline", "ha": "left", **kw}
        return self.fig.text(x / self.w, 1 - y / self.h, s, **kw)

    def letter(self, x, y, s):
        self.text(x, y, s, fontsize=8, fontweight="bold", color=ns.INK)

    def rule(self, x0, x1, y, color=ns.RULE):
        self.fig.add_artist(plt.Line2D([x0 / self.w, x1 / self.w], [1 - y / self.h] * 2, color=color, lw=0.5,
                                       transform=self.fig.transFigure))


def rows_axis(ax, labels, ys=None, show=True, bold=(), colours=None):
    ys = list(range(len(labels))) if ys is None else ys
    ax.set_yticks(ys)
    ax.set_yticklabels(labels if show else [])
    ax.set_ylim(max(ys) + 0.6, min(ys) - 0.6)        # first row at the top
    ax.tick_params(axis="y", length=0, pad=2)
    ax.spines["left"].set_visible(False)
    if show:
        for t in ax.get_yticklabels():
            if t.get_text() in bold:
                t.set_fontweight("bold")
            if colours and t.get_text() in colours:
                t.set_color(colours[t.get_text()])


def band(ax, y, color=BAND):
    ax.axhspan(y - 0.5, y + 0.5, color=color, lw=0, zorder=0)


def jitter(n, seed, half=0.24):
    return np.random.default_rng(seed).uniform(-half, half, n)


def dots(ax, y, values, color, seed, marker="o", ms=1.7, alpha=0.38, half=0.24):
    ax.plot(values, y + jitter(len(values), seed, half), ls="none", marker=marker, ms=ms, mew=0, color=color,
            alpha=alpha, zorder=2)


def mean_ci(ax, y, m, lo, hi, name, filled=True, size=3.1, lw=1.0):
    ns.dot_ci(ax, y, m, lo, hi, colour(name), marker=marker(name), size=size, lw=lw, filled=filled, z=4)


def xticks(ax, ticks, minus=True):
    ax.set_xticks(ticks)
    ax.set_xticklabels([(f"{t:g}".replace("-", "−") if minus else f"{t:g}") for t in ticks])


# ----------------------------------------------------------------------------- Fig. 3
def fig3(S, C):
    ns.apply()
    cv = Canvas(183, 121)
    top, h1 = 15.0, 43.0

    # a: lying scouts at the nest -------------------------------------------------------------------------------
    names = [NAME[o] for o in NEST]
    ys = [0, 1, 2, 3, 4, 5, 6.45]                    # the knockout sits a little apart from the six designs
    labels = names[:-1] + ["bee, no own\ninspection"]
    ax = cv.axes(19.5, top, 33.5, h1)
    rows_axis(ax, labels, ys, bold=("coordinator",), colours={"coordinator": ns.COL["coordinator"]})
    band(ax, ys[NEST.index("hierarchy")])
    ns.zero(ax, "x")
    for k, (o, y) in enumerate(zip(NEST, ys)):
        n = NAME[o]
        dots(ax, y, C["nest"][o], colour(n), seed=10 + k)
        mean_ci(ax, y, *S["nest"][o], n, filled=o != "bee-noassess")
    ax.set_xlim(-78, 72)
    xticks(ax, [-50, 0, 50])
    ax.set_xlabel("change in score with\ntwo lying scouts (points)", linespacing=1.1)
    # the pre-registered comparison of coordinator and bee (held after Holm correction)
    yb, yc, xb = ys[NEST.index("bee")], ys[NEST.index("hierarchy")], 63
    ax.plot([xb - 3, xb, xb, xb - 3], [yb, yb, yc, yc], color=ns.INK, lw=0.5, zorder=5, solid_joinstyle="miter")
    if S["H1a"]["held"]:
        ax.text(xb + 2.5, (yb + yc) / 2, "*", fontsize=8, ha="left", va="center", color=ns.INK)
    # promoted cavity
    axp = cv.axes(56.5, top, 13.5, h1)
    rows_axis(axp, labels, ys, show=False)
    band(axp, ys[NEST.index("hierarchy")])
    for o, y in zip(NEST, ys):
        n = NAME[o]
        v = S["promoted"][o]
        # a light bar from 0 (a share, so it cannot be read as an interval) with the design's marker at its end
        light = tuple(1 - 0.3 * (1 - c) for c in to_rgb(colour(n)))      # the design colour blended with white
        axp.barh(y, v, height=0.46, left=0, color=light, lw=0, zorder=3)
        axp.plot([v], [y], marker=marker(n), ms=3.2, color=colour(n), mfc=colour(n) if o != "bee-noassess" else "white",
                 mec=colour(n), mew=0.8, ls="none", zorder=4)
    axp.set_xlim(-6, 106)
    xticks(axp, [0, 50, 100])
    axp.set_xlabel("chose it (%)")
    cv.text(56.5, top - 2.4, "promoted cavity", fontsize=6, color=ns.INK2)
    cv.letter(0, 4.2, "a")
    cv.text(4.2, 4.2, "Nest-site selection with two lying scouts")

    # b: drone rescue under disruption --------------------------------------------------------------------------
    names = [NAME[o] for o in RESCUE11]
    x0, w, gap = 96.0, 27.0, 2.2
    for k, (mi, _, ttl) in enumerate(DISRUPT):
        ax = cv.axes(x0 + k * (w + gap), top, w, h1)
        rows_axis(ax, names, show=k == 0, bold=("coordinator",), colours={"coordinator": ns.COL["coordinator"]})
        band(ax, RESCUE11.index("hierarchy"))
        ns.zero(ax, "x")
        for j, o in enumerate(RESCUE11):
            n = NAME[o]
            dots(ax, j, C["rescue"][mi][o], colour(n), seed=100 * k + j)
            mean_ci(ax, j, *S["rescue"][mi][o], n)
        ax.set_xlim(-43, 43)
        xticks(ax, [-30, 0, 30])
        cx = x0 + k * (w + gap)
        cv.text(cx, top - 5.4, ttl, fontsize=6, color=ns.INK2)
        cv.text(cx, top - 2.4, f"coordinator ranks {S['rank'][mi]} of 15", fontsize=6, color=ns.COL["coordinator"])
    cv.text(x0 + 1.5 * w + gap, top + h1 + 7.6,
            "change in victims rescued from the reference mission (percentage points)", fontsize=6.5, color=ns.INK,
            ha="center")
    cv.letter(75.5, 4.2, "b")
    cv.text(79.7, 4.2, "Drone rescue under disruption, 11 original designs")

    # c: realistic constraints, change per design -------------------------------------------------------------
    top2, h2 = 82.0, 32.0
    names = [NAME[o] for o in REAL]
    ax = cv.axes(25.0, top2, 44.5, h2)
    rows_axis(ax, names, bold=("coordinator",), colours={"coordinator": ns.COL["coordinator"]})
    band(ax, REAL.index("coordinator"))
    ns.zero(ax, "x")
    for j, o in enumerate(REAL):
        n = NAME[o]
        vals, mig = C["real"][o]
        dots(ax, j, vals[~mig], colour(n), seed=300 + j, half=0.22)
        dots(ax, j, vals[mig], colour(n), seed=400 + j, marker="^", ms=2.0, half=0.22)
        mean_ci(ax, j, *S["real"][o]["change"], n)
    ax.set_xlim(-53, 25)
    xticks(ax, [-40, -20, 0, 20])
    ax.set_xlabel("realistic minus idealized (points)")
    ax.text(1.0, 1.03, "dots, drone-rescue cells;\ntriangles, migration cells", transform=ax.transAxes,
            fontsize=5.6, color=ns.INK3, ha="right", va="bottom", linespacing=1.1)
    cv.letter(0, top2 - 7.4, "c")
    cv.text(4.2, top2 - 7.4, "Realistic constraints")

    # d: waiting ----------------------------------------------------------------------------------------------
    ax = cv.axes(73.0, top2, 34.0, h2)
    rows_axis(ax, names, show=False)
    band(ax, REAL.index("coordinator"))
    for j, o in enumerate(REAL):
        n = NAME[o]
        a, b = S["wait"][o]
        c = colour(n)
        dots(ax, j, C["wait"][o], c, seed=500 + j, half=0.22)
        ax.plot([a, b], [j, j], color=c, lw=0.9, zorder=3, solid_capstyle="butt")
        ax.plot([a], [j], marker=marker(n), ms=3.2, mfc="white", mec=c, mew=0.8, ls="none", zorder=4)
        ax.plot([b], [j], marker=marker(n), ms=3.3, color=c, mec=c, ls="none", zorder=5)
    j = REAL.index("coordinator")
    a, b = S["wait"]["coordinator"]
    ns.end_label(ax, a, j - 0.62, "idealized", ns.INK3, dx=-2, ha="left", size=5.6)
    ns.end_label(ax, b, j - 0.62, "realistic", ns.INK3, dx=0, ha="center", size=5.6)
    ax.set_xlim(-2, 62)
    xticks(ax, [0, 20, 40, 60])
    ax.set_xlabel("agent-ticks waiting (%)")
    cv.letter(70.5, top2 - 7.4, "d")
    cv.text(74.7, top2 - 7.4, "Waiting")

    # e: a frontier centre under stress (study E) -------------------------------------------------------------
    E = S["E"]
    cheap_c, argon_c = ns.MODEL_RAMP["Gemini 3.1 Flash-Lite"], ns.MODEL_RAMP["Gemini 4 Argon"]
    groups = [("E1", "lying scouts"), ("E2", "base silent"), ("E3", "realistic\nconstraints")]
    ax = cv.axes(129.5, top2, 51.5, h2)
    yc = [2.95 * g + 0.25 for g in range(3)]
    ya = [y + 0.95 for y in yc]
    ax.set_yticks([(c + a) / 2 for c, a in zip(yc, ya)])
    ax.set_yticklabels([g[1] for g in groups], linespacing=1.0)
    ax.set_ylim(ya[-1] + 0.65, yc[0] - 0.85)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.spines["left"].set_visible(False)
    ns.zero(ax, "x")
    for (key, _), y1, y2 in zip(groups, yc, ya):
        ns.dot_ci(ax, y1, *E[key]["cheap"], cheap_c, marker="o", size=3.1, lw=1.0, z=4)
        ns.dot_ci(ax, y2, *E[key]["argon"], argon_c, marker="o", size=3.1, lw=1.0, z=4)
    # pre-registered tests: E1a (Argon's loss minus the cheap coordinators'), E2b and E3b (Argon's own change)
    v = E["verdict"]
    mark = {"supported": "*", "bootstrap only": "(*)"}
    if v["E1a"] in mark:
        xb = 4.0
        ax.plot([xb - 2.2, xb, xb, xb - 2.2], [yc[0], yc[0], ya[0], ya[0]], color=ns.INK, lw=0.5, zorder=5)
        ax.text(xb + 1.2, (yc[0] + ya[0]) / 2, mark[v["E1a"]], fontsize=8 if v["E1a"] == "supported" else 6.5,
                ha="left", va="center", color=ns.INK)
    for key, test, g in (("E2", "E2b", 1), ("E3", "E3b", 2)):
        if v[test] in mark:
            ax.text(E[key]["argon"][2] + 1.5, ya[g], mark[v[test]], ha="left", va="center", color=ns.INK,
                    fontsize=8 if v[test] == "supported" else 6.5)
    for k, y, c in (("cheap", yc[2], cheap_c), ("argon", ya[2], argon_c)):
        ax.text(9.5, y, f"waiting {E['E3']['wait_' + k][1]:.0f}%", ha="right", va="center", fontsize=5.6, color=c)
    ax.set_xlim(-57, 10)
    xticks(ax, [-40, -20, 0])
    ax.set_xlabel("change under the stress (points)")
    ax.text(0.0, 1.03, "light, inexpensive models;\ndark, Gemini 4 Argon", transform=ax.transAxes, fontsize=5.6,
            color=ns.INK3, ha="left", va="bottom", linespacing=1.1)
    cv.letter(110.5, top2 - 7.4, "e")
    cv.text(114.7, top2 - 7.4, "A frontier centre under stress")
    ns.save(cv.fig, "nat_fig3_centre")


# ----------------------------------------------------------------------------- Fig. 4
def fig4(S, C):
    ns.apply()
    cv = Canvas(183, 107)

    # a: fragile missions on held-out cells ---------------------------------------------------------------------
    top, h1 = 14.5, 24.0
    rowlab = ["solitary", "bee", "board or broadcast", "coordinator", "Mosaic"]
    x0, w, gap, ggap = 21.5, 23.8, 2.2, 5.0
    xs = []
    for k in range(6):
        xs.append(x0 + k * (w + gap) + (ggap if k >= 2 else 0))
    for k, (mi, world, ttl) in enumerate(FRAGILE):
        ax = cv.axes(xs[k], top, w, h1)
        rows_axis(ax, rowlab, show=k == 0, bold=("Mosaic",), colours={"Mosaic": ns.COL["Mosaic"]})
        band(ax, 4, BAND_M)
        orgs = CONF_NATURE if world == "nature" else CONF_RESCUE
        for j, o in enumerate(orgs):
            n = NAME[o]
            v, lo, hi = C["conf"][mi][o]
            dots(ax, j, v, colour(n), seed=700 + 10 * k + j)
            mean_ci(ax, j, S["conf"][mi][o], lo, hi, n)
        ax.set_xlim(24, 104)
        xticks(ax, [50, 75, 100])
        cv.text(xs[k], top - 2.2, ttl, fontsize=6, color=ns.INK2)
    cv.text(xs[0], top - 6.4, "NatureEnv", fontsize=6, color=ns.INK, fontweight="bold")
    cv.rule(xs[0], xs[1] + w, top - 5.5)
    cv.text(xs[2], top - 6.4, "Drone rescue", fontsize=6, color=ns.INK, fontweight="bold")
    cv.rule(xs[2], xs[5] + w, top - 5.5)
    cv.text((xs[0] + xs[1] + w) / 2, top + h1 + 6.6, "score", fontsize=6.5, color=ns.INK, ha="center")
    cv.text((xs[2] + xs[5] + w) / 2, top + h1 + 6.6, "victims rescued (%)", fontsize=6.5, color=ns.INK, ha="center")
    cv.letter(0, 4.0, "a")
    cv.text(4.2, 4.0, "Missions where central pooling is fragile, held-out cells")

    # b: the seven pre-registered primary outcomes ------------------------------------------------------------
    top2, h2 = 57.5, 38.0
    lab = {"H1": "vs coordinator", "H2": "vs solitary", "H3": "lying scouts", "H4": "early block",
           "H5": "base failure", "H6": "false reports", "H7": "radio loss"}
    ys = [0.45, 1.45, 3.8, 4.8, 5.8, 6.8, 7.8]
    ax = cv.axes(30.0, top2, 54.0, h2)
    rows_axis(ax, [lab[p["id"]] for p in S["prim"]], ys)
    ax.set_ylim(8.35, -0.65)
    ns.zero(ax, "x")
    trans = transforms.blended_transform_factory(ax.transAxes, ax.transData)
    for y, s in ((-0.4, "24 standard missions"), (2.75, "fragile missions,\nvs coordinator")):
        ax.text(-0.04, y, s, transform=trans, ha="right", va="center", fontsize=6, color=ns.INK, fontweight="bold",
                linespacing=1.05)
    for p, y in zip(S["prim"], ys):
        m, lo, hi = p["ci"]
        held = p["verdict"] == "held"
        ns.dot_ci(ax, y, m, lo, hi, ns.COL["Mosaic"], marker=ns.MARK["Mosaic"], size=3.3, lw=1.0, filled=held, z=4)
        if p["margin"]:
            ax.plot([p["margin"]] * 2, [y - 0.33, y + 0.33], color=ns.INK, lw=0.8, zorder=5)
            ax.annotate("margin", (p["margin"], y), xytext=(-3, 0), textcoords="offset points", ha="right",
                        va="center", fontsize=5.6, color=ns.INK3)
    ax.set_xlim(-13, 47)
    xticks(ax, [0, 20, 40])
    ax.set_xlabel("Mosaic minus comparator (points)")
    ax.text(1.0, 1.0, "filled, held under both tests;\nopen, cluster bootstrap only",
            transform=ax.transAxes, fontsize=5.6, color=ns.INK3, ha="right", va="top", linespacing=1.1)
    cv.letter(0, top2 - 5.5, "b")
    cv.text(4.2, top2 - 5.5, "Pre-registered primary outcomes")

    # c: cost against score on the 30 held-out missions ------------------------------------------------------
    ax = cv.axes(104.0, top2, 77.0, h2)
    pts = {}
    for r in S["cost"]:
        pts.setdefault(r["design"], {})[r["world"]] = (r["usd"], r["score"])
    for n, d in pts.items():
        c = colour(n)
        small = n == "router"
        if len(d) == 2:
            (xa, ya), (xb, yb) = d["NatureEnv"], d["RescueEnv"]
            ax.plot([xa, xb], [ya, yb], color=c, lw=0.5, alpha=0.45, zorder=2)
        for world, (x, y) in d.items():
            filled = world == "NatureEnv"
            ax.plot([x], [y], marker=marker(n), ms=3.2 if small else 4.2, color=c, mfc=c if filled else "white",
                    mec=c, mew=0.9, ls="none", zorder=4)
    place = {"solitary": ("NatureEnv", 5, -1, "left"), "bee": ("NatureEnv", 5, 0, "left"),
             "board": ("NatureEnv", 5, 0, "left"), "coordinator": ("NatureEnv", 0, -6, "center"),
             "Mosaic": ("NatureEnv", 0, -7, "center"), "router": ("NatureEnv", 0, 6, "center"),
             "broadcast": ("RescueEnv", 5, 0, "left")}
    for n, (world, dx, dy, ha) in place.items():
        x, y = pts[n][world]
        ax.annotate(n, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=6,
                    color=colour(n) if n in ("coordinator", "Mosaic", "bee", "router") else ns.INK2)
    ax.set_xscale("log")
    ax.set_xlim(0.0016, 0.018)
    ax.set_xticks([0.002, 0.005, 0.01])
    ax.set_xticklabels(["0.002", "0.005", "0.01"])
    ax.minorticks_off()
    ax.set_ylim(64, 90)
    ax.set_yticks([65, 70, 75, 80, 85, 90])
    ax.set_xlabel("list price per episode (US$)")
    ax.set_ylabel("score or victims rescued (%)")
    ax.text(0.02, 0.98, "filled, NatureEnv (26 missions)\nopen, drone rescue (4 missions)", transform=ax.transAxes,
            fontsize=5.6, color=ns.INK3, ha="left", va="top", linespacing=1.15)
    cv.letter(95.5, top2 - 5.5, "c")
    cv.text(99.7, top2 - 5.5, "Cost and score, held-out cells")
    ns.save(cv.fig, "nat_fig4_mosaic")


# ----------------------------------------------------------------------------- Extended Data: study D
SIZES = [8, 16, 32, 64, 128]
NEIGH, WHOLE = "Mosaic, neighbour-only relay", "Mosaic, whole-network relay"
D_COL = {NEIGH: ns.COL["evolved"], WHOLE: ns.COL["Mosaic"], "coordinator": ns.COL["coordinator"], "bee": ns.COL["bee"],
         "fixed threshold": ns.COL["threshold"]}
D_MARK = {NEIGH: "D", WHOLE: "D", "coordinator": "o", "bee": "s", "fixed threshold": "^"}


def size_axis(ax, lo=6.6, hi=150):
    ax.set_xscale("log", base=2)
    ax.set_xticks(SIZES)
    ax.set_xticklabels([str(n) for n in SIZES])
    ax.minorticks_off()
    ax.set_xlim(lo, hi)


def fig_ed_infoload(S):
    ns.apply()
    D = S["D"]
    cv = Canvas(183, 104)
    top, h1 = 11.5, 34.5
    held = {"supported": "held under both tests", "bootstrap only": "held under the cluster bootstrap only"}

    # a: neighbour-only minus whole-network Mosaic by team size ---------------------------------------------------
    ax = cv.axes(14.0, top, 60.0, h1)
    ns.zero(ax)
    c = D_COL[NEIGH]
    for w, f, lab in (("simple", 1 / 1.06, "simple world"), ("complex", 1.06, "complex world")):
        xs = [n * f for n in SIZES]
        v = D["diff"][w]
        ax.plot(xs, [m for m, _, _ in v], color=c, lw=0.8, zorder=3, alpha=0.9)
        for x, (m, lo, hi) in zip(xs, v):
            ax.plot([x, x], [lo, hi], color=c, lw=0.9, zorder=3, solid_capstyle="butt")
            ax.plot([x], [m], marker="D", ms=3.0, color=c, mfc=c if w == "simple" else "white", mec=c, mew=0.8,
                    ls="none", zorder=4)
        ns.end_label(ax, xs[-1], v[-1][0] + (2.2 if w == "complex" else -2.2), lab, ns.INK2, dx=4, size=5.8)
    size_axis(ax, 6.6, 230)
    ax.set_ylim(-19, 16)
    ax.set_yticks([-15, -10, -5, 0, 5, 10, 15])
    ax.set_yticklabels([f"{t:g}".replace("-", "\u2212") for t in (-15, -10, -5, 0, 5, 10, 15)])
    ax.set_xlabel("drones (one district per 8)")
    ax.set_ylabel("neighbour-only minus\nwhole-network relay (points)", linespacing=1.1)
    d1 = D["prim"]["D1"]
    ax.text(0.02, 0.97, f"slope per doubling {d1['ci'][0]:+.1f} [{d1['ci'][1]:.1f}, {d1['ci'][2]:.1f}],\n"
            f"pre-registered, {held.get(d1['verdict'], 'not held')}", transform=ax.transAxes,
            fontsize=5.6, color=ns.INK3, ha="left", va="top", linespacing=1.1)
    cv.letter(0, 4.2, "a")
    cv.text(4.2, 4.2, "Mosaic: neighbour-only minus whole-network relay")

    # b: the same difference by model at 128 drones ----------------------------------------------------------
    rows = D_MODELS + ["three models"]
    ys = [0, 1, 2, 3.35]
    ax = cv.axes(121.0, top, 60.0, h1)
    rows_axis(ax, rows, ys, bold=("three models",))
    ns.zero(ax, "x")
    for m, y in zip(D_MODELS, ys):
        ns.dot_ci(ax, y, *D["by_model"][m], c, marker="D", size=3.1, lw=1.0, z=4)
    d2 = D["prim"]["D2"]
    ns.dot_ci(ax, ys[-1], *d2["ci"], c, marker="D", size=3.4, lw=1.0, z=4)
    if d2["verdict"] == "supported":
        ax.text(d2["ci"][2] + 0.6, ys[-1], "*", fontsize=8, ha="left", va="center", color=ns.INK)
    ax.set_xlim(-1.5, 21)
    xticks(ax, [0, 5, 10, 15, 20])
    ax.set_xlabel("neighbour-only minus whole-network relay,\n128 drones (points)", linespacing=1.1)
    cv.letter(87.5, 4.2, "b")
    cv.text(91.7, 4.2, "By model, 128 drones, both worlds")

    # c: prompt tokens per call by team size -----------------------------------------------------------------
    top2, h2 = 66.0, 31.0
    ax = cv.axes(14.0, top2, 42.0, h2)
    order = ["coordinator", WHOLE, NEIGH, "fixed threshold", "bee"]
    for n in order:
        v, e = D["mech"][(n, "prompt tokens per call")]
        col = D_COL[n]
        ax.plot(SIZES, v, color=col, lw=1.0, marker=D_MARK[n], ms=2.6, zorder=3,
                mfc="white" if n == WHOLE else col, mec=col, mew=0.8)
        dy = {"fixed threshold": 1.5, "bee": -2.5}.get(n, 0)
        ns.end_label(ax, SIZES[-1], v[-1], f"{n}, {e[0]:.2f}", col, dx=4, dy=dy, size=5.8)
    size_axis(ax, 6.6, 150)
    ax.set_yscale("log")
    ax.set_ylim(650, 20000)
    ax.set_yticks([1000, 3000, 10000])
    ax.set_yticklabels(["1,000", "3,000", "10,000"])
    ax.minorticks_off()
    ax.set_xlabel("drones")
    ax.set_ylabel("prompt tokens per call")
    cv.letter(0, top2 - 7.2, "c")
    cv.text(4.2, top2 - 7.2, "Prompt length")
    ax.text(0.02, 1.02, "number: exponent of prompt tokens in team size", transform=ax.transAxes, fontsize=5.6,
            color=ns.INK3, ha="left", va="bottom")

    # d: duplicate, stale and cross-district shares of site assignments --------------------------------------
    for k, (meas, ttl) in enumerate((("duplicate share", "duplicate"), ("stale share", "stale"),
                                     ("cross-district share", "cross-district"))):
        ax = cv.axes(103.0 + k * 27.0, top2, 23.0, h2)
        for n in (WHOLE, NEIGH):
            v = [100 * x for x in D["mech"][(n, meas)][0]]
            col = D_COL[n]
            ax.plot(SIZES, v, color=col, lw=1.0, marker="D", ms=2.6, mfc="white" if n == WHOLE else col, mec=col,
                    mew=0.8, zorder=3)
        size_axis(ax, 6.6, 150)
        ax.set_xticks([8, 32, 128])
        ax.set_xticklabels(["8", "32", "128"])
        ax.set_ylim(0, 60)
        ax.set_yticks([0, 20, 40, 60])
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("site assignments (%)")
        cv.text(103.0 + k * 27.0, top2 - 1.6, ttl, fontsize=6, color=ns.INK2)
        if k == 1:
            ax.set_xlabel("drones")
        if k == 0:
            vn = [100 * x for x in D["mech"][(NEIGH, meas)][0]]
            ax.text(0.04, 0.97, "whole-network", transform=ax.transAxes, ha="left", va="top", fontsize=5.8,
                    color=D_COL[WHOLE])
            ax.annotate("neighbour-only", (SIZES[2], vn[2]), xytext=(0, -7), textcoords="offset points", ha="center",
                        fontsize=5.8, color=D_COL[NEIGH])
    cv.letter(95.0, top2 - 7.2, "d")
    cv.text(99.2, top2 - 7.2, "Site choices of Mosaic's drones")
    ns.save(cv.fig, "nat_ed_infoload")


def report(S):
    print("Fig. 3a  change with two lying scouts (points) and promoted cavity (%)")
    for o in NEST:
        print(f"  {NAME[o]:24s} {S['nest'][o][0]:+6.1f} [{S['nest'][o][1]:+6.1f}, {S['nest'][o][2]:+6.1f}]  "
              f"{S['promoted'][o]:3.0f}%")
    print(f"  H1a coordinator minus bee loss {S['H1a']['diff']}, held {S['H1a']['held']}")
    print("Fig. 3b  rank of the coordinator:", S["rank"])
    print("Fig. 3c  realistic minus idealized:", {o: S["real"][o]["change"] for o in REAL})
    print("Fig. 3d  waiting (%):", S["wait"])
    print("Fig. 4a  held-out means:", S["conf"])
    print("Fig. 4b  primary outcomes:", [(p["id"], p["ci"], p["verdict"]) for p in S["prim"]])
    print("Fig. 4c  cost and score:", [(r["world"], r["design"], r["usd"], r["score"]) for r in S["cost"]])
    print("Fig. 3e  study E:", S["E"])
    print("ED study D:", {k: v for k, v in S["D"].items() if k != "mech"})


if __name__ == "__main__":
    S = summaries()
    C = cells(S)
    report(S)
    fig3(S, C)
    fig4(S, C)
    fig_ed_infoload(S)
