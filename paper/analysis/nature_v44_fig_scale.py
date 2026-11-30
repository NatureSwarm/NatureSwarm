"""v44 scale figure (round 8, unit F-1, accepted by the author on 20 November 2026): the v49 Fig. 2 with a set-up band.

The band (panel d) draws what the scale experiment changes before any result is shown: the same task with 8, 32 and 128
drones, the coordinator joined to every district's base, and the prompt of one call as a page whose height is
proportional to its tokens, for the coordinator and for one response-threshold drone. Panel e gives the mean of the three
smaller models, the two numbers of the abstract. The page heights and the two lines are the values of the former panel f
(prompt tokens per call) and of the facets; the token line chart leaves the figure. Panels a to c, the facets (now f),
are drawn by the functions of scripts/nature_v49_fig2.py, so no plotted value changes. The former panels e (NatureSwarm
with a coordinator against team size) and g (teams of up to 1,024 drones) move to the figure on how NatureSwarm works
(scripts/nature_v44_fig_natureswarm.py, panels d and f).

  NATURE_FIG_STYLE=nmi python3 scripts/nature_v44_fig_scale.py [--outdir dir]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("NATURE_FIG_STYLE", "nmi")
import nature_style as ns  # noqa: E402
import nature_picto as P  # noqa: E402
import nature_fig_natureenv as NE  # noqa: E402
import nature_fig2_span as SP  # noqa: E402
import nature_v49_fig2 as F2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

W, H = 180.0, 176.0
BODY, TITLE, NOTE = F2.BODY, F2.TITLE, 5.2
SMALL = ["Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B"]
MS = "mean of the three cheap models"
VIOLET, TEAL = F2.VIOLET, F2.TEAL


# round 34 (mock referees of v78): the central designs that keep every span small, in the facets of f, and NatureSwarm in
# its default setting (reports fade after 10 time steps) in place of the earlier setting without fading
DIRS = {"Gemini 2.5 Flash-Lite": "gemini-2.5-flash-lite", "Gemini 3.1 Flash-Lite": "gemini-3.1-flash-lite",
        "gpt-oss 20B": "or_openai_gpt-oss-20b"}
SIZES5 = [8, 16, 32, 64, 128]
DISTRICT_C, TWO_C = "#4d4d4d", ns.COL["two-level coordinator"]


def _frac(paths):
    import json
    v = [json.loads(Path(p).read_text())["result"] for p in paths]
    return [r["rescued"] / r["victims"] for r in v]


def central_series(D):
    """{model: {"district": {N: %}, "two": {N: %}}}: coordinators for each district (registered round 28,
    experiments/nc/r28_district; with eight drones there is one district and the design is the coordinator itself, so its
    point is the coordinator's) and the two-level coordinator (the scale study, experiments/nc/span), both worlds and seeds
    0 to 2, six episodes per size"""
    from glob import glob
    out = {}
    for mo, md in DIRS.items():
        s = {"two": {}, "district": {}}
        for n in SIZES5:
            two = _frac([q for w in ("simple", "complex")
                         for q in glob(str(ns.ROOT / f"experiments/nc/span/rescue/{md}/{w}-{n}/hierarchy2/s*.json"))])
            assert len(two) == 6, (mo, n, len(two))
            s["two"][n] = 100 * float(np.mean(two))
            if n == 8:
                s["district"][n] = 100 * D["pts"][("raw-report coordinator", mo, 8)]["centre"]
                continue
            dc = _frac([q for w in ("simple", "complex") for q in
                        glob(str(ns.ROOT / f"experiments/nc/r28_district/episodes/rescue/{md}/{w}-{n}/district-coord/s*.json"))])
            if dc:
                assert len(dc) == 6, (mo, n, len(dc))
                s["district"][n] = 100 * float(np.mean(dc))
        if len(s["district"]) < len(SIZES5):
            s["district"] = {}
        out[mo] = s
    return out


def conf10_series():
    """{model: {N: fraction}}: NatureSwarm in its default setting (mosaic-11101-con-f10) on the scale study's worlds and
    seeds 0 to 2, Gemini models only (gpt-oss 20B was not rerun): Gemini 2.5 Flash-Lite from experiments/nc/frontier_span
    and, for 16 drones, experiments/nc/r34_conf10; Gemini 3.1 Flash-Lite from experiments/nc/r34_conf10"""
    from glob import glob
    out = {}
    # round 39 (a colleague: no NatureSwarm in gpt-oss 20B's facet): gpt-oss 20B's runs through OpenRouter, as the scale
    # study ran that model (scripts/r39_gptoss_nsw_run.py), in experiments/nc/r34_conf10
    for mo in ("Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B"):
        md, row = DIRS[mo], {}
        for n in SIZES5:
            ps = [q for w in ("simple", "complex") for root in ("frontier_span/span", "r34_conf10")
                  for q in glob(str(ns.ROOT / f"experiments/nc/{root}/rescue/{md}/{w}-{n}/mosaic-11101-con-f10/s[012].json"))]
            v = _frac(ps)
            if len(v) != 6:
                assert os.environ.get("FIG_DRAFT"), (mo, n, len(v))
                v = v or [float("nan")]
            row[n] = float(np.mean(v))
        out[mo] = row
    return out


def central_lines(axes, D):
    """the two central designs in each smaller model's facet (after span_facets, which recolours some markers)"""
    S = central_series(D)
    for ax, mo in zip(axes, ns.MODEL_ORDER):
        if mo not in S:
            continue
        two, dis = S[mo]["two"], S[mo]["district"]
        ax.plot(SIZES5, [two[n] for n in SIZES5], color=TWO_C, lw=0.8, ls=(0, (1.0, 1.1)), zorder=4.2)
        ax.plot(SIZES5, [two[n] for n in SIZES5], lw=0, marker="v", ms=2.6, mfc="white", mec=TWO_C, mew=0.7, zorder=4.3)
        if dis:
            ax.plot(SIZES5, [dis[n] for n in SIZES5], color=DISTRICT_C, lw=0.8, zorder=4.4)
            ax.plot(SIZES5, [dis[n] for n in SIZES5], lw=0, marker="s", ms=2.3, color=DISTRICT_C, mec="white", mew=0.3,
                    zorder=4.5)
    return S


def key_r34(fig, L, y):
    """the key of d to f in two rows (round 34: two more central designs; NatureSwarm in its default setting)"""
    ax = L.ax(0, y, W, 9.0)
    ax.set_xlim(0, W)
    ax.set_ylim(9.0, 0)
    ax.axis("off")
    items = [("Coordinator (shade: model)", dict(color=VIOLET, marker="o", ms=2.6, lw=1.0), 16.0, 2.0),
             ("Coordinator episodes", None, 58.0, 2.0),
             ("Matched control", dict(color=VIOLET, marker="o", ms=2.6, mfc="white", mew=0.7, lw=0.8,
                                      ls=(0, (2.5, 1.3))), 136.0, 6.4),     # v82: longer names, two rows
             ("Response-threshold drones", dict(color=TEAL, marker="^", ms=2.7, lw=0.9), 108.0, 2.0),
             ("District coordinators", dict(color=DISTRICT_C, marker="s", ms=2.3, lw=0.8), 16.0, 6.4),
             ("Two-level coordinator", dict(color=TWO_C, marker="v", ms=2.6, mfc="white", mew=0.7, lw=0.8,
                                            ls=(0, (1.0, 1.1))), 58.0, 6.4),
             ("NatureSwarm", dict(color=ns.COL["Mosaic, neighbour-only"], marker="D", ms=2.7, lw=0.9),
              108.0, 6.4)]
    for lab, sty, x, yy in items:
        if sty is None:
            ax.plot([x + 2.6], [yy], marker="o", ms=1.5, color=VIOLET, alpha=0.5, lw=0)
        else:
            ax.plot([x, x + 5.2], [yy, yy], **{k: v for k, v in sty.items() if k[0] != "m"}, clip_on=False)
            ax.plot([x + 2.6], [yy], lw=0, **{k: v for k, v in sty.items() if k[0] == "m" or k == "color"}, clip_on=False)
        ax.text(x + 6.4, yy, lab, fontsize=BODY, va="center", ha="left", color=F2.INK)


def band_data(D):
    sizes = SP.SIZES
    coord = [100 * np.mean([D["pts"][("raw-report coordinator", m, n)]["centre"] for m in SMALL]) for n in sizes]
    thr = [100 * np.mean([D["thr"][m][n] for m in SMALL]) for n in sizes]
    return sizes, coord, thr, D["tokens"][("raw-report coordinator", MS)], D["tokens"][("threshold drones", MS)]


def scene(cv, x, y, side, n_side, rng):
    """one world: n_side x n_side districts of eight drones, a base in each, victims, the fire front on the right"""
    d = side / n_side
    P.rect(cv, x, y, side, side, fill="#F7F7F2", edge=P.FAINT, lw=0.5, z=1)
    P.rect(cv, x + side - 0.16 * side, y, 0.16 * side, side, fill=P.FIRE_LIGHT, z=1.1)
    P.line(cv, P.flames(cv, x + side - 0.16 * side, y, y + side, amp=0.035 * side), P.FIRE, 0.7, 3)
    for k in range(1, n_side):
        P.line(cv, [(x + k * d, y), (x + k * d, y + side)], P.RULE, 0.4, 1.5)
        P.line(cv, [(x, y + k * d), (x + side, y + k * d)], P.RULE, 0.4, 1.5)
    bases = []
    for i in range(n_side):
        for j in range(n_side):
            cx, cy = x + (i + 0.5) * d, y + (j + 0.5) * d
            P.base_station(cv, cx, cy + 0.13 * d, 0.24 * d, arcs=1, z=3)
            bases.append((cx, cy - 0.11 * d))
            ang = rng.uniform(0, 2 * np.pi)
            for k in range(8):
                a, r = ang + k * 2 * np.pi / 8, (0.33 + 0.07 * (k % 2)) * d
                P.drone(cv, cx + r * np.cos(a), cy + r * np.sin(a), 0.15 * d, z=4)
            for k in range(2):
                a = ang + (k * 2.6 + 0.4)
                P.person(cv, cx + 0.19 * d * np.cos(a), cy + 0.19 * d * np.sin(a) + 0.04 * d, 0.13 * d, z=4.5)
    return bases


def page(cv, x, y_bottom, tokens, col, per_mm, sub, width=4.6):
    """a page whose height is proportional to the prompt tokens of one call, standing on y_bottom"""
    h = tokens / per_mm
    P.poly(cv, [(x, y_bottom - h), (x + width, y_bottom - h), (x + width, y_bottom), (x, y_bottom)], fill="white", edge=col,
           lw=0.6, z=4)
    n = max(1, int(h / 0.9))
    for k in range(n):
        yy = y_bottom - h + (k + 0.6) * h / n
        P.line(cv, [(x + 0.7, yy), (x + width - (0.7 if k % 3 else 1.6), yy)], P.tint(col, 0.45), 0.3, 4.2, cap="butt")
    P.text(cv, x + width / 2, y_bottom - h - 0.9, f"{tokens:,.0f}", size=BODY, color=col, ha="center", va="bottom", bold=True)
    P.text(cv, x + width / 2, y_bottom + 1.2, sub, size=NOTE, color=P.MUTED, ha="center", va="top", ls=1.1)


def band(L, D, Y):
    """panel d: the set-up drawing; panel e: the mean of the three smaller models"""
    sizes, coord, thr, tok_c, tok_n = band_data(D)
    F2.letter(L, 1, Y, "d")
    F2.title(L, 5, Y + 0.2, "One task, larger teams: what one reply must cover")
    cw, ch = 122.0, 44.5
    cv = L.canvas(2.0, Y + 4.4, cw, ch)
    rng = np.random.default_rng(3)
    P.text(cv, 3.0, 2.2, "Teams grow by districts of eight drones. The coordinator answers for every idle drone in one reply;",
           size=NOTE, color=P.MUTED)
    P.text(cv, 3.0, 4.8, "a response-threshold drone answers for itself. Pages: the prompt of one call, height to scale (tokens).",
           size=NOTE, color=P.MUTED)
    per_mm = max(tok_c) / 22.5                              # the longest prompt is 22.5 mm tall
    base_y = 36.8
    for k, n, n_side, side, x in ((0, 8, 1, 9.5, 4.0), (2, 32, 2, 15.5, 36.0), (4, 128, 4, 23.5, 74.0)):
        y = base_y - side
        bases = scene(cv, x, y, side, n_side, rng)
        hx, hy = x + side / 2, y - 4.4
        for bx, by in bases:
            P.line(cv, [(hx, hy + 1.5), (bx, by)], P.tint(P.COORD, 0.35), 0.35, 2.5)
        P.agent(cv, hx, hy, 3.0, edge=P.COORD, accent=P.COORD, z=6)
        if k == 0:
            P.text(cv, hx + 2.4, hy, "coordinator", size=NOTE, color=P.COORD, va="center")
        P.text(cv, x + side / 2, base_y + 1.4, f"{n} drones", size=BODY, bold=True, ha="center", va="top")
        P.text(cv, x + side / 2, base_y + 4.2, f"{n_side * n_side} district{'s' if n_side > 1 else ''}", size=NOTE,
               color=P.MUTED, ha="center", va="top")
        px = x + side + 2.6
        page(cv, px, base_y, tok_c[k], P.COORD, per_mm, f"{n}\norders")
        page(cv, px + 8.0, base_y, tok_n[k], P.THRESH, per_mm, "1\nchoice")
    P.rect(cv, 3.0, 9.0, 1.5, 1.8, fill="white", edge=P.COORD, lw=0.5)
    P.text(cv, 5.2, 9.9, "the coordinator's call", size=NOTE, color=P.COORD)
    P.rect(cv, 3.0, 12.0, 1.5, 1.8, fill="white", edge=P.THRESH, lw=0.5)
    P.text(cv, 5.2, 12.9, "one drone's call", size=NOTE, color=P.THRESH)

    F2.letter(L, 127, Y, "e")
    F2.title(L, 131, Y + 0.2, f"At 128 drones: {coord[-1]:.0f}% against {thr[-1]:.0f}% rescued")
    ax = L.ax(138.0, Y + 8.5, 24.0, 31.0)
    x = np.arange(len(sizes))
    ax.plot(x, thr, color=TEAL, lw=1.1, marker="^", ms=3.0, mfc=TEAL, mec="white", mew=0.4, zorder=4)
    ax.plot(x, coord, color=VIOLET, lw=1.4, marker="o", ms=3.2, mfc=VIOLET, mec="white", mew=0.4, zorder=5)
    ax.fill_between(x, coord, thr, where=np.array(thr) >= np.array(coord), color=P.tint(P.COORD, 0.84), lw=0, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.set_ylim(30, 92)
    ax.set_yticks([40, 60, 80])
    ax.set_xlim(-0.3, len(sizes) - 0.7)
    ax.set_xlabel("Team size (drones)", fontsize=BODY, labelpad=1.5)
    ax.set_ylabel("Victims rescued (%)", fontsize=BODY, labelpad=1.5)
    cv2 = L.canvas(163.0, Y + 6.0, 17.0, 38.0)
    y_t, y_c = 2.5 + 31.0 * (92 - thr[-1]) / 62.0, 2.5 + 31.0 * (92 - coord[-1]) / 62.0
    P.drone(cv2, 2.2, y_t, 2.8, color=P.THRESH)
    P.text(cv2, 4.6, y_t, f"{thr[-1]:.0f}%", size=7.0, bold=True, color=P.THRESH)
    P.text(cv2, 0.4, y_t + 2.6, "response-\nthreshold drones\ndecide for\nthemselves", size=NOTE, color=P.THRESH, va="top", ls=1.1)
    P.agent(cv2, 2.2, y_c, 2.6, edge=P.COORD, accent=P.COORD)
    P.text(cv2, 4.6, y_c, f"{coord[-1]:.0f}%", size=7.0, bold=True, color=P.COORD)
    P.text(cv2, 0.4, y_c + 2.6, "one coordinator\norders all 128", size=NOTE, color=P.COORD, va="top", ls=1.1)
    L.text(131.0, Y + 3.6, "mean of the three smaller models", size=NOTE, color=F2.INK2)
    return dict(coord=[round(v, 1) for v in coord], thr=[round(v, 1) for v in thr], tok_c=[round(v) for v in tok_c],
                tok_n=[round(v) for v in tok_n])


def build(outdir=None):
    ns.apply()
    plt.rcParams.update({"xtick.labelsize": BODY, "ytick.labelsize": BODY, "legend.fontsize": BODY,
                         "axes.labelsize": TITLE})
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))
    L = P.Layout(fig, W, H)
    org, fam, ko, conf = NE.load()
    NE.CMAP = ns.seq_cmap()
    D = SP.parse(F2.RES.read_text())
    NE.SORT_COLUMNS = True
    SP.ARGON_MOSAIC_LS = "-"
    SP.MATCHED = True
    SP.COMP_THRESHOLD = True
    SP.GAP_TEXT = "coordinator minus drones,\n128 drones: {:+.1f}"
    SP.MOSAIC_ALL = True
    SP.CROSSOVER_BASELINE = True
    SP.ARGON_COMP_LS = (0, (1.2, 1.2))
    assert all(D["led_by_model"].values()) and "of the three cheap models" in D["argon_comp"]
    D["mosaic_by_model"] = conf10_series()         # round 34: the default setting, Gemini facets only

    # ---- row 1: a, b tables; c the coordinator led with every model (as v49 Fig. 2)
    F2.letter(L, 1, 1, "a")
    F2.title(L, 5, 1.2, "Small teams: coordinator led")
    xa, xb, wa, wb, _ = F2.tables(fig, L, org, fam, conf, top=18.5)   # v50 (round 12, F-3): 3.5 mm lower, clear of the title of b
    top = 15.0                                                           # panel c stays where it was
    F2.letter(L, xb - 3.5, 1, "b")
    F2.title(L, xb, 1.2, "Held-out: Mosaic closed the gap")
    cx = 143.0
    F2.letter(L, 116, 1, "c")
    F2.title(L, 120, 1.2, "The coordinator led with every model")
    F2.by_model(fig, L, cx + 3.0, top, 180 - cx - 4.0, 7 * 5.2)

    # ---- row 2: d the set-up band, e the mean of the three smaller models
    Y = 58.5
    vals = band(L, D, Y)

    # ---- row 3: f one facet per model
    Y3 = Y + 50.5
    F2.letter(L, 1, Y3, "f")
    F2.title(L, 5, Y3 + 0.2, "Each model: smaller models' coordinators fell behind as teams grew")
    axes = F2.span_facets(fig, L, D, 16.0, Y3 + 11.5, 37.5, 4.6, 36.0)
    cen = central_lines(axes, D)
    Y4 = Y3 + 11.5 + 36.0 + 8.0
    key_r34(fig, L, Y4)
    ns.polish(fig)
    probs = ns.lint(fig, max_h=(H + 0.5) * ns.MM, max_w=180.5 * ns.MM)
    assert not probs or os.environ.get("FIG_DRAFT"), probs
    ns.save(fig, "nat_v44_fig_scale", outdir=outdir, tight=False)
    print("height (mm):", H, "key strip at", Y4, vals)
    print("central designs (%):", {m: {k: {n: round(v, 1) for n, v in s.items()} for k, s in d.items()} for m, d in cen.items()})
    print("NatureSwarm, default setting (%):", {m: {n: round(100 * v, 1) for n, v in r.items()}
                                                for m, r in D["mosaic_by_model"].items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    build(a.outdir)
