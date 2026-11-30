"""v49 Fig. 5 of the Nature draft: one-reply coordinators duplicated orders and faltered in a text task.

Five panels, 180 x 185 mm (plan: paper_nature/notes/figure_plan_v49.md, FINAL PANEL SET and Section 6, Fig. 5). Every
plotted value is a stored value; no value of an existing panel changed.

  a  two maps of time step 12 of one 32-drone episode (replayed from the call cache by scripts/nature_fig9_readwrite.py,
     identical to v38 Fig. 5a) with drone 5, drone 11 and the site 5 east, 10 south of B1 ringed and numbered 1, 2, 3
  b  verbatim excerpts of the two calls (scripts/nature_fig9_readwrite.py, v38 Fig. 5b), the same numerals at the lines
     they refer to
  c  NEW view of stored data (promoted from Supplementary Fig. 33, scripts/nc_supp_visuals.py fig_districts): district
     to district site assignments with 128 drones, coordinator (experiments/nc/span, three smaller models, both worlds,
     seeds 0-2) against neighbour-only Mosaic (experiments/nc/info_load/span, mosaic-11101-con-f0, same cells), and the
     share by distance between the drone's district and the site's
  d  load per call, prompt tokens and orders per call against team size (v38 Fig. 5c, RESULTS_NC.md parsed by
     scripts/nature_fig9_readwrite.parse_results), stacked on one axis; the order quality of v38 Fig. 5c right is the
     small plot below (same bins, at least 30 calls per point)
  e  text task (v38 Fig. 5d data, scripts/nature_fig_where.parse), six designs with direct labels

  python3 scripts/nature_v49_fig5.py [--outdir dir]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import os
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
sys.path.insert(0, str(package_root()))
import nature_style as ns  # noqa: E402
import nature_picto as P  # noqa: E402
import nature_typeset as nt  # noqa: E402
import nature_fig9_readwrite as RW  # noqa: E402
import nature_fig_where as WH  # noqa: E402
import nc_supp_visuals as SV  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb  # noqa: E402
from matplotlib.patches import Rectangle, Circle  # noqa: E402

W, H = 180.0, (184.5 if ns.NMI else 190.0)      # v16: the map key has two rows in the NMI variant
BODY, TITLE = 5.8, 6.5
INK, INK2, INK3 = ns.INK, ns.INK2, ns.INK3
VIOLET = ns.COL["coordinator"]
MOS = ns.COL["Mosaic, neighbour-only"]
ARGON = "Gemini 4 Argon"
MINUS = "−"
RING = "#1b1b1b"
V14 = ns.NMI      # second design round of the Nature Machine Intelligence variant (paper_nmi/notes/figure_design_v14.md)
EMPH = "normal" if ns.NMI else "bold"      # in-panel emphasis: none in the Nature Machine Intelligence variant


def letter(L, x, y, s):
    L.fig.text(x / L.W, 1 - y / L.H, s, fontsize=8, fontweight="bold", va="top", ha="left", color=INK)


def title(L, x, y, s, w=None):
    L.text(x, y, s, size=TITLE, fontweight=ns.TITLE_WEIGHT)


def tint(c, f):
    return tuple(1 - (1 - v) * f for v in to_rgb(c))


# ============================================================================= a, b: maps and calls
def num_chip(ax, x, y, s, size=5.2, r=1.25, mm=True):
    """numbered disc in a mm canvas"""
    P.circle(ax, x, y, r, fill=RING, edge="white", lw=0.4, z=20)
    P.text(ax, x, y + 0.05, s, size, color="white", ha="center", bold=True, z=21)


def ring_on_map(ax, xy, label, off, k):
    """ring around a drone or site on a map (data coordinates) with its numeral beside it"""
    ax.add_patch(Circle(xy, 2.7, fill=False, ec=RING, lw=0.9, zorder=12))
    ax.annotate(label, xy, xytext=off, textcoords="offset points", fontsize=5.8, fontweight="bold", color="white",
                ha="center", va="center", zorder=14,
                bbox=dict(boxstyle="circle,pad=0.18", fc=RING, ec="none"))


def hero(fig, L, R, MY=7.0, MAP=52.0):
    tick = R["tick"]
    C, M, cls_c, cls_m, tok_c = R["C"], R["M"], R["cls_c"], R["cls_m"], R["tok_c"]
    aid_m, tok_d, toks = R["aid"], R["tok_d"], R["toks"]
    XR = 92.0
    cc, cm = VIOLET, MOS
    RW.RING_TEXT = ""
    letter(L, 1, 0.5, "a")
    L.text(5.0, 1.3, f"Coordinator, time step {tick}", size=TITLE, fontweight=ns.TITLE_WEIGHT)
    L.text(XR + 4.0, 1.3, f"Neighbour-only Mosaic, time step {tick}", size=TITLE, fontweight=ns.TITLE_WEIGHT)

    def accent(x, y0, y1, col):
        if ns.NMI:      # the NMI variant has no coloured bars beside the maps and the excerpts; the titles name the design
            return
        L.fig.add_artist(plt.Line2D([x / W, x / W], [1 - y0 / H, 1 - y1 / H], color=col, lw=2.0,
                                    solid_capstyle="butt", transform=fig.transFigure))
    accent(1.0, MY, MY + MAP, cc)
    accent(XR, MY, MY + MAP, cm)
    KM = MAP / 56.0
    axa = L.ax(2.6, MY, MAP, MAP)
    RW.draw_map(axa, C, "coordinator", KM)
    axb = L.ax(XR + 1.6, MY, MAP, MAP)
    RW.draw_map(axb, M, "Mosaic", KM)
    # numbered rings: 1 the coordinator's drone that was sent to a covered site, 2 the Mosaic drone that chose it,
    # 3 the site (5 east, 10 south of B1) in both maps
    X = R["X"]
    posC = {d["aid"]: d["pos"] for d in C["snap"]["drones"] if d["alive"]}
    posM = {d["aid"]: d["pos"] for d in M["snap"]["drones"] if d["alive"]}
    ch = next(c for a, c, r in C["assign"] if a == X["aid"])
    tC = RW.target(C, X["aid"], ch)
    ch2 = next(c for a, c, r in M["assign"] if a == aid_m)
    tM = RW.target(M, aid_m, ch2)
    ring_on_map(axa, tC, "3", (7, 6), KM)
    ring_on_map(axa, posC[X["aid"]], "1", (-8, 5), KM)
    ring_on_map(axb, tM, "3", (7, 6), KM)
    ring_on_map(axb, posM[aid_m], "2", (-8, 5), KM)
    # counts beside the maps
    nd, nu, ns_ = cls_c.count("duplicate"), cls_c.count("useful"), cls_c.count("stale")
    RW.side_counts(L, 2.6 + MAP + 2.0, MY + 1.0, 17.0, [
        ("One call", None, not ns.NMI), (f"{tok_c:,} tokens in", None, False), (f"{len(cls_c)} orders out", None, False),
        None, (f"{nu} useful", "useful", False), (f"{nd} duplicate", "duplicate", False)]
        + ([] if ns.NMI and not (ns_ or cls_m.count("stale")) else [(f"{ns_} stale", "stale", False)]), size=5.8)
    md, mu, ms_ = cls_m.count("duplicate"), cls_m.count("useful"), cls_m.count("stale")
    RW.side_counts(L, XR + 1.6 + MAP + 2.0, MY + 1.0, 17.0, [
        (f"{RW.WORDS[len(cls_m)].capitalize()} calls", None, not ns.NMI),
        (f"{min(toks):,} to {max(toks):,}\ntokens in each", None, False), ("one choice each", None, False),
        None, (f"{mu} useful", "useful", False), (f"{md} duplicate", "duplicate", False)]
        + ([] if ns.NMI and not (ns_ or ms_) else [(f"{ms_} stale", "stale", False)]), size=5.8)
    # rescue pair at the foot of the maps
    ky = MY + MAP - 3.0
    for x_, v_, c_ in ((2.6 + MAP + 2.0, "79%", cc), (XR + 1.6 + MAP + 2.0, "96%", cm)):
        L.text(x_, ky - 5.0, "Whole episode,\nvictims rescued", size=BODY, color=INK2)
        L.text(x_, ky + 0.8, v_, size=7.0 if ns.NMI else 7.5, fontweight=EMPH, color=INK if ns.NMI else c_)
    ky = MY + MAP - 2.0
    # compact key: map symbols
    kv = L.canvas(1.0, ky + 3.0, 178.0, 9.0)
    rend = fig.canvas.get_renderer()
    pt = KM / P.MM_PT
    xk = [1.6]

    def item(draw, w, text):
        draw(xk[0])
        t = P.text(kv, xk[0] + w + 0.9, 2.2, text, BODY)
        xk[0] += w + 0.9 + t.get_window_extent(rend).width / fig.dpi * 25.4 + 3.6
    item(lambda x: P.circle(kv, x + 1.45 * pt, 2.2, 1.45 * pt, fill=RW.DRONE_INK, z=5), 2.9 * pt,
         "drone that ordered or chose")
    item(lambda x: P.circle(kv, x + 1.0 * pt, 2.2, 1.0 * pt, fill="white", edge="#8A8A8A", lw=0.5, z=5), 2.0 * pt,
         "other drone")
    wmax = max(x["normal"] + x["trapped"] for cap in (C, M) for x in cap["snap"]["sites"])

    def victims(x):
        for k, w_ in enumerate((1, 4)):
            P.circle(kv, x + [0.6, 3.0][k], 2.2, (1.7 + 0.85 * w_) / 2 * pt, fill=P.INK, z=5)
        P.circle(kv, x + 5.6, 2.2, (1.7 + 0.85 * 2) / 2 * pt, fill="white", edge=P.INK, lw=0.5, z=5)
    if ns.NMI:
        # v16 (author, 14 November 2026): every symbol has its own entry. A filled site has been found by the team and an
        # open one has not; one entry used to show both under "victim site". Two rows; the order classes are beside
        # each map and the numbered chips are in the legend.
        def found(x):
            for k, w_ in enumerate((1, wmax)):
                P.circle(kv, x + [0.6, 3.0][k], 2.2, (1.7 + 0.85 * w_) / 2 * pt, fill=P.INK, z=5)
        item(found, 4.2, f"victim site found, 1 to {wmax} waiting")
        item(lambda x: P.circle(kv, x + 0.9, 2.2, (1.7 + 0.85 * 2) / 2 * pt, fill="white", edge=P.INK, lw=0.5, z=5), 1.8,
             "site not yet found")
        item(lambda x: P.text(kv, x + 0.6, 2.2, "2", BODY, ha="center"), 1.2, "two drones, same order")
        assert xk[0] < 183.0, xk
    else:
        item(victims, 6.4, f"victim site, 1 to {wmax} waiting")
        item(lambda x: P.rect(kv, x, 1.3, 1.8, 1.8, fill="#F6C9A8", z=5), 1.8, "fire")
        item(lambda x: P.line(kv, [(x, 2.2), (x + 4.0, 2.2)], "#9A9A9A", 0.4, ls=(0, (1.6, 1.2))), 4.0, "radio link")
        item(lambda x: P.text(kv, x + 0.6, 2.2, "2", BODY, ha="center"), 1.2, "two drones, same order")
        item(lambda x: num_chip(kv, x + 1.2, 2.2, "1", 5.5, 1.15), 2.4, "1 drone 5, 2 drone 11, 3 site (b)")
        assert xk[0] < 179.5, xk
    xk[0] = 1.6
    kv2 = kv

    def item2(draw, w, text):
        draw(xk[0])
        t = P.text(kv, xk[0] + w + 0.9, 6.6, text, BODY)
        xk[0] += w + 0.9 + t.get_window_extent(rend).width / fig.dpi * 25.4 + 3.6
    if ns.NMI:
        item2(lambda x: P.rect(kv, x, 5.7, 1.8, 1.8, fill=P.INK, z=5), 1.8, "base")
        item2(lambda x: P.rect(kv, x, 5.7, 1.8, 1.8, fill="#F6C9A8", z=5), 1.8, "fire")
        item2(lambda x: P.line(kv, [(x, 6.6), (x + 4.0, 6.6)], "#9A9A9A", 0.4, ls=(0, (1.6, 1.2))), 4.0, "radio link")
        item2(lambda x: P.circle(kv, x + 1.0, 6.6, 1.0, fill=None, edge=RW.USEFUL, lw=0.9, z=5), 2.0,
              "order to a site within 2 cells (drawn as a ring, no arrow)")
    else:
        item2(lambda x: P.rect(kv, x, 5.7, 1.8, 1.8, fill=P.INK, z=5), 1.8, "base")
        item2(lambda x: P.circle(kv, x + 1.0, 6.6, 1.0, fill=None, edge=RW.USEFUL, lw=0.9, z=5), 2.0,
              "green ring: target within 2 cells, no arrow")
        item2(lambda x: P.line(kv, [(x, 6.6), (x + 4.0, 6.6)], RW.USEFUL, 0.9), 4.0, "useful order")
        item2(lambda x: P.line(kv, [(x, 6.6), (x + 4.0, 6.6)], RW.DUP, 1.35, ls=RW.CLS_LS["duplicate"]), 4.0,
              "duplicate")
        item2(lambda x: P.line(kv, [(x, 6.6), (x + 4.0, 6.6)], RW.STALE, 1.35, ls=RW.CLS_LS["stale"]), 4.0, "stale")
    # ---- b: the calls
    RY = ky + (14.0 if ns.NMI else 15.0)
    letter(L, 1, RY, "b")
    L.text(5.0, RY + 0.8, "Coordinator's call: every report in, an order for every idle drone out", size=TITLE,
           fontweight=ns.TITLE_WEIGHT)
    L.text(XR + 4.0, RY + 0.8, "Mosaic drone's call: its neighbours' records in, one choice out", size=TITLE,
           fontweight=ns.TITLE_WEIGHT)
    CW, CY = 80.0, RY + 5.6
    pc = L.canvas(2.6, CY, CW + 6, 40)
    maxc = int((CW - 2 * 1.3) / (5.6 / pc.mm2pt * P.CHAR_W))
    Xc = RW.coord_excerpt(C, maxc, maxc)
    Xc["tok"] = tok_c
    lines_c = RW.coord_short(C, Xc, maxc)
    hc = nt.excerpt_card(pc, 0.0, 0.0, CW, lines_c,
                         foot=f"Option {Xc['opt']}: {Xc['heading']} drones there for {Xc['waiting']} victims")
    pd_ = L.canvas(XR + 1.6, CY, CW + 6, 40)
    Y = RW.mosaic_excerpt(M, aid_m, maxc, maxc)
    import re
    rec_m = re.search(r"\((\d+) waiting.*?at tick (\d+);", Y["chosen"])
    foot = None
    if Y["cls"] != "useful" and rec_m:
        sm = next(x for x in M["snap"]["sites"] if x["sid"] == Y["row"][4])
        foot = f"Its record: {rec_m.group(1)} waiting, in truth {sm['normal'] + sm['trapped']}"
    lines_m = RW.mosaic_short(M, aid_m, Y, tok_d, maxc)
    hd = nt.excerpt_card(pd_, 0.0, 0.0, CW, lines_m, foot=foot)
    accent(1.0, CY, CY + hc, cc)
    accent(XR, CY, CY + hd, cm)
    # numerals at the lines they refer to (chips right of the cards)
    lh = 5.6 / pc.mm2pt * 1.3

    def line_y(lines, pred):
        for k, ln in enumerate(lines):
            if isinstance(ln, dict):
                continue
            if pred("".join(t for t, _, _ in ln)):
                return 1.3 + lh * (k + 0.5)
        raise KeyError

    yc3 = line_y(lines_c, lambda s: "south of base" in s)
    yc1 = line_y(lines_c, lambda s: s.startswith("DRONE"))
    ym3 = line_y(lines_m, lambda s: "south of base" in s)
    ym2 = line_y(lines_m, lambda s: s.startswith("DECISION"))
    num_chip(pc, CW + 3.0, yc3, "3", 5.5, 1.3)
    num_chip(pc, CW + 3.0, yc1, "1", 5.5, 1.3)
    num_chip(pd_, CW + 3.0, ym3, "3", 5.5, 1.3)
    num_chip(pd_, CW + 3.0, ym2, "2", 5.5, 1.3)
    return max(CY + hc, CY + hd), Xc, Y


# ============================================================================= c: where orders went
def district_data():
    out = {}
    for lab, kind in (("coordinator", "hierarchy"), ("mosaic", "mosaic")):
        eps = []
        for m in SV.CHEAP:
            for w in SV.WORLDS:
                for s in SV.SEEDS:
                    if kind == "hierarchy":
                        r = SV.span_ep(m, w, 128, "hierarchy", s)
                    else:
                        f = (ROOT / "experiments/nc/info_load/span/rescue" / m.replace("/", "_") / f"{w}-128"
                             / RW.MOSAIC_KEY / f"s{s}.json")
                        r = json.loads(f.read_text()) if f.exists() else None
                    if r is not None:
                        eps.append(r)
        M = np.mean([SV.site_matrix(e) for e in eps], axis=0)
        ds = np.mean([SV.dist_shares(e, 4) for e in eps], axis=0)
        out[lab] = dict(M=M[np.ix_(SV.HORDER, SV.HORDER)], ds=ds, n=len(eps),
                        nper=float(np.mean([sum(1 for a in e["result"]["span"]["assign"] if a[3] == "site")
                                            for e in eps])))
    return out


def districts(fig, L, Dd, x0, y0):
    norm = LogNorm(vmin=0.0003, vmax=0.08)
    S = 24.0
    ims = []
    for k, (lab, col, name) in enumerate((("coordinator", VIOLET, "Coordinator"),
                                           ("mosaic", MOS, "Neighbour-only Mosaic"))):
        ax = L.ax(x0 + 8.0 + k * (S + 7.0), y0 + 7.0, S, S)
        cmap = LinearSegmentedColormap.from_list("c", ["#f1f1f1", tint(col, 0.35), tint(col, 0.7), col, "#111111"])
        cmap.set_bad("white")
        M = Dd[lab]["M"]
        ax.imshow(np.ma.masked_equal(M, 0), cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")
        for b in (3.5, 7.5, 11.5):
            ax.axhline(b, color="#d9d9d9", lw=0.4, zorder=3)
            ax.axvline(b, color="#d9d9d9", lw=0.4, zorder=3)
        for q in range(4):
            ax.add_patch(Rectangle((4 * q - 0.5, 4 * q - 0.5), 4, 4, fill=False, ec="#6a6a6a", lw=0.6, zorder=4))
        ax.set_xlim(-0.5, 15.5)
        ax.set_ylim(15.5, -0.5)
        ax.set_xticks([1.5, 5.5, 9.5, 13.5])
        ax.set_yticks([1.5, 5.5, 9.5, 13.5])
        ax.set_xticklabels(SV.QUAD, fontsize=5.4)
        ax.set_yticklabels(SV.QUAD if k == 0 else [], fontsize=5.4)
        ax.tick_params(length=0, pad=1.5)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#9a9a9a")
            sp.set_linewidth(0.4)
        ax.set_xlabel("district of the site", fontsize=BODY, labelpad=1.0)
        if k == 0:
            ax.set_ylabel("district of the drone", fontsize=BODY, labelpad=1.0)
        L.text(x0 + 8.0 + k * (S + 7.0), y0 + 3.6, name, size=BODY, fontweight=EMPH, color=INK if ns.NMI else col)
        ims.append(ax)
    # distance bars
    by = y0 + 7.0 + S + 11.0
    L.text(x0 + 8.0, by - 5.6, "Share of site assignments by distance", size=BODY, color=INK2)
    for j_, t_ in enumerate(("same district", "next district", "two or more away")):
        L.text(x0 + 8.0 + (0.0, 0.46, 0.76)[j_] * (2 * S + 7.0), by - 2.0, t_, size=5.6, color=INK)
    ax = L.ax(x0 + 8.0, by, 2 * S + 7.0, 11.0)
    ax.set_xlim(0, 1)
    ax.set_ylim(1.6, -0.6)
    ax.axis("off")
    labs = ["within the district", "next district", "two or more away"]
    for i, (lab, col) in enumerate((("coordinator", VIOLET), ("mosaic", MOS))):
        ds = Dd[lab]["ds"]
        left = 0.0
        for j, f in enumerate((1.0, 0.5, 0.22)):
            ax.barh(i, ds[j], left=left, height=0.8, color=tint(col, f), ec="white", lw=0.6)
            if ds[j] > 0.07:
                ax.text(left + ds[j] / 2, i, (("Coordinator " if i == 0 else "Neighbour-only Mosaic ") if j == 0 else "")
                        + f"{100 * ds[j]:.0f}%", fontsize=5.6, ha="center", va="center",
                        color="white" if f >= 1.0 else INK, fontweight="bold" if j == 0 and not ns.NMI else "normal")
            left += ds[j]
    ky = by + 14.5
    ga = L.ax(x0 + 8.0, ky, 24.0, 1.8)
    ga.imshow(np.linspace(0, 1, 64)[None, :], aspect="auto",
              cmap=LinearSegmentedColormap.from_list("g", ["#f1f1f1", "#a3a9b1", "#3d434b"] if V14 else
                                                     ["#f1f1f1", "#9a9a9a", "#111111"]))
    ga.axis("off")
    L.text(x0 + 8.0 + 25.5, ky + 0.9, "matrix cells, 0.03% to 8% (log)", size=5.6, color=INK2)
    if ns.NMI:      # the model key sits under d and e, which use it (build)
        return ims
    # model key for d and e
    my = ky + 5.0
    L.text(x0 + 8.0, my, "Single models: thin lines in e, markers in d (bottom)", size=BODY, fontweight="bold", color=INK)
    for j, nm in enumerate(("Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B", "Gemini 4 Argon")):
        ka = L.ax(x0 + 8.0 + (j % 2) * 26.0, my + 3.4 + (j // 2) * 3.4 - 1.5, 3.0, 3.0)
        ka.axis("off")
        ka.set_xlim(0, 1); ka.set_ylim(0, 1)
        ka.plot([0.5], [0.5], marker=ns.MODEL_MARK[nm], ms=4.6 if nm == ARGON else 3.2, color=ns.MODEL_RAMP[nm],
                mec="white", mew=0.3, lw=0, clip_on=False)
        L.text(x0 + 12.0 + (j % 2) * 26.0, my + 3.4 + (j // 2) * 3.4, nm, size=5.6, color=INK)
    return ims


# ============================================================================= d: load per call
def load(fig, L, D, x0, y0, w, h, orders_only=False):
    cc, ca, cm = VIOLET, ns.MODEL_RAMP["Gemini 4 Argon"], MOS
    S, SA = D["sizes"], D["argon_sizes"]
    axs = []
    specs = (("coord_L", "argon_L", "mosaic_L", "Tokens per call", (500, 3e5), [1e3, 1e4, 1e5]),
             ("coord_B", "argon_B", None, "Orders per call", (0.6, 600), [1, 10, 100]))
    if orders_only:     # NMI: tokens per call are in Fig. 2f; this panel keeps what only it shows
        specs = specs[1:]
    for k, (kc, ka, km, ylab, ylim, yt) in enumerate(specs):
        ax = L.ax(x0, y0 + k * (h + 3.0), w, h)
        axs.append(ax)
        ax.plot(SA, D[ka], color=ca, lw=1.0, ls=(0, (3, 1.4)), zorder=3)
        ax.plot(SA, D[ka], lw=0, marker="*", ms=4.2, color=ca, mec="white", mew=0.3, zorder=4)
        lw_ = 1.0 if ns.NMI else 1.3
        ax.plot(S, D[kc], color=cc, lw=lw_, zorder=5)
        ax.plot(S, D[kc], lw=0, marker="o", ms=3.0, color=cc, mec="white", mew=0.4, zorder=6)
        if km:
            ax.plot(S, D[km], color=cm, lw=lw_, zorder=5)
            ax.plot(S, D[km], lw=0, marker="D", ms=2.6, color=cm, mec="white", mew=0.4, zorder=6)
        else:
            ax.plot(S, [1.0] * len(S), color=cm, lw=lw_, zorder=5)
            ax.plot(S, [1.0] * len(S), lw=0, marker="D", ms=2.6, color=cm, mec="white", mew=0.4, zorder=6)
        ns.log2_axis(ax, [8, 32, 128, 512], labels=["8", "32", "128", "512"], lim=(6.2, 2600))
        ax.set_yscale("log")
        ax.set_ylim(*ylim)
        ax.set_yticks(yt)
        ax.set_yticklabels([ns.kfmt(v) if v >= 1000 else f"{v:.0f}" for v in yt])
        ax.minorticks_off()
        ax.set_ylabel(ylab, labelpad=1.5)
        if k < len(specs) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Team size (drones)", labelpad=1.0)
        ax.set_xlim(6.2, 1500)
    kw = dict(fontsize=5.6, ha="left", va="center")
    if orders_only:
        o = axs[0]
        o.text(*((7.4, 60) if V14 else (10, 30)), "Coordinator,\nsmaller models", color=INK if V14 else cc, fontsize=BODY,
               ha="left", va="center")
        o.text(300, 400, "Argon's\ncoordinator", color=INK if V14 else ca, fontsize=BODY, ha="right", va="center")
        o.text(40, 1.25, "A drone: one order per call", color=INK if V14 else cm, fontsize=BODY, ha="left",
               va="bottom")
        return axs
    t, o = axs
    t.text(10, 1.9e4, "Coordinator,\nsmaller models", color=cc, fontsize=5.6, ha="left", va="center")
    t.text(1100, D["argon_L"][-1], "Argon\n(to 1,024)", color=ca, **kw)
    t.text(185, 1.55e3, "Neighbour-only\nMosaic drone", color=cm, fontsize=5.6, ha="left", va="center")
    o.text(10, 40, "Coordinator", color=cc, fontsize=5.6, ha="left", va="center")
    o.text(1100, D["argon_B"][-1], "Argon", color=ca, **kw)
    o.text(150, 1.0, "one per call", color=cm, fontsize=5.6, ha="left", va="bottom")
    return axs


def quality(fig, L, D, x0, y0, w, h):
    Q = RW.quality_bins(D)
    ca = ns.MODEL_RAMP["Gemini 4 Argon"]
    ax = L.ax(x0, y0, w, h)

    def xpos(hi):
        return math.log2(hi / 1000.0)
    rows = Q["argon"]
    ax.plot([xpos(r[1]) for r in rows], [r[3] for r in rows], color=ca, lw=1.0, ls=(0, (3, 1.4)))
    ax.plot([xpos(r[1]) for r in rows], [r[3] for r in rows], lw=0, marker="*", ms=4.2, color=ca, mec="white", mew=0.3)
    for name in ("Gemini 2.5 Flash-Lite", "gpt-oss 20B", "Gemini 3.1 Flash-Lite"):
        col, mk = ns.MODEL_RAMP[name], ns.MODEL_MARK[name]
        rr = [r for r in Q["per_model"][name] if r[2] >= RW.MIN_CALLS]
        xs, ys = [xpos(r[1]) for r in rr], [r[3] for r in rr]
        ax.plot(xs, ys, color=col, lw=0.8, zorder=5)
        ax.plot(xs, ys, lw=0, marker=mk, ms=2.4, color=col, mec="white", mew=0.3, zorder=6)
    ax.set_xticks([1, 3, 5, 7])
    ax.set_xticklabels(["<2", "4–8", "16–32", "64–128"], fontsize=5.6)
    ax.set_xticks([2, 4, 6], minor=True)
    ax.tick_params(axis="x", which="minor", length=1.5)
    ax.set_xlim(0.6, 7.4)
    ax.set_ylim(0.4, 1.02)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Prompt tokens per call (thousands)", labelpad=1.0)
    ax.set_ylabel("Orders useful (share)", labelpad=1.5)
    if not ns.NMI:
        ax.text(0.97, 0.05, "coordinators only", transform=ax.transAxes, fontsize=5.6, ha="right",
                va="bottom", color=INK2)
    L.text(x0, y0 - 2.6, "Coordinator's order quality", size=BODY, fontweight=EMPH, color=INK)
    return ax


# ============================================================================= e: text task
def text_task(ax, D8):
    TS = WH.TSIZES
    acc = D8["acc"]
    cm = acc[("coordinator", "mean of the three cheap models")]
    pc = acc[("coordinator, one call per case", "mean of the three cheap models")]
    ends = []

    def line(v, **kw):
        ys = [100 * x for x in v]
        return ys

    # thin model lines of the coordinator (violet ramp, no labels: the bold line is their mean)
    for m in ("Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B"):
        v = acc[("coordinator", m)]
        ax.plot(TS, [100 * x for x in v], color=ns.MODEL_RAMP[m], lw=0.5, zorder=3, alpha=0.9)
        if ns.NMI:      # the model's marker at the end of its thin line, as in the key under d and e
            ax.plot([TS[-1]], [100 * v[-1]], marker=ns.MODEL_MARK[m], ms=2.4, color=ns.MODEL_RAMP[m], mec="white",
                    mew=0.3, lw=0, zorder=4, clip_on=False)
    va = acc[("coordinator", ARGON)]
    xs = [n for n, x in zip(TS, va) if x is not None]
    ys = [100 * x for x in va if x is not None]
    ca = ns.MODEL_RAMP[ARGON]
    ax.plot(xs, ys, lw=0, marker="*", ms=4.8, color=ca, zorder=5)
    ends.append((ys[-1], "Argon's coordinator\n(4 and 64 agents)", ca))
    # the design lines
    spec = [("neighbour exchange", "Neighbour exchange", "#46515c" if V14 else "#4D6B7A", "D", "-"),
            ("threshold (self-selection)", "Evidence threshold", ns.COL["threshold"], "^", "-"),
            ("board", "Board", ns.INK3, "P", (0, (3, 1.6)))]
    for key, lab, c, mk, ls in spec:
        v = acc[(key, "mean of the three cheap models")]
        ax.plot(TS, [100 * x for x in v], color=c, lw=1.0, ls=ls, zorder=3)
        ax.plot(TS, [100 * x for x in v], lw=0, marker=mk, ms=2.7, color=c, zorder=3)
        ends.append((100 * v[-1], lab, c))
    ax.plot(TS, [100 * x for x in pc], color=VIOLET, lw=1.1, ls=(0, (3, 1.6)), zorder=4)
    ax.plot(TS, [100 * x for x in pc], lw=0, marker="o", ms=2.6, mfc="white", mec=VIOLET, mew=0.7, zorder=5)
    ends.append((100 * pc[-1], "Coordinator,\none call per case", VIOLET))
    ax.plot(TS, [100 * x for x in cm], color=VIOLET, lw=1.4 if ns.NMI else 2.0, zorder=6, solid_capstyle="round")
    ax.plot(TS, [100 * x for x in cm], lw=0, marker="o", ms=3.4, color=VIOLET, mec="white", mew=0.5, zorder=7)
    ends.append((100 * cm[-1], "Coordinator,\nall cases in one call", VIOLET))
    ns.log2_axis(ax, TS, lim=(3.4, 66))
    ax.set_ylim(0, 104)
    ys_ = ns.spread([y for y, _, _ in ends], 9.5, lo=3, hi=102)
    if V14:
        ns.end_labels(ax, 65.5, [(y, lab) for y, lab, _ in ends], 76, 5.6, lo=4, hi=101, size=BODY)
    for (y, lab, c), yl in (() if V14 else zip(ends, ys_)):
        ns.label(ax, (64, y), lab, xytext=(74, yl), size=5.6, color=tuple(v * 0.75 for v in to_rgb(c)))
    ax.set_xlabel("Team size (agents)", labelpad=1.0)
    ax.set_ylabel("Cases correct (%)", labelpad=1.5)
    # signed gap at 64 agents
    XG = 52 if V14 else 60      # second round: the arrow stands clear of the markers at 64 agents
    ax.annotate("", xy=(XG, 100 * acc[("neighbour exchange", "mean of the three cheap models")][-1] - (1.5 if V14 else 0)),
                xytext=(XG, 100 * cm[-1] + (4.5 if V14 else 0)),
                arrowprops=(dict(arrowstyle="-|>", color=INK2, lw=0.5, shrinkA=0, shrinkB=0, mutation_scale=5)
                            if V14 else dict(arrowstyle="-|>", color=INK2, lw=0.6, shrinkA=0, shrinkB=0)))
    gap = 100 * (acc[("neighbour exchange", "mean of the three cheap models")][-1] - cm[-1])
    ax.text(49.5 if V14 else 57, 100 * cm[-1] + gap / 2 + (6 if V14 else 0), f"+{gap:.0f}\npoints",
            fontsize=BODY if ns.NMI else 6.0, fontweight=EMPH,
            color=INK2 if ns.NMI else "#4D6B7A",
            ha="right", va="center", path_effects=[pe.withStroke(linewidth=2.4, foreground="white")])


# ============================================================================= build
# ============================================================================= v28: Fig. 5 with the evolution panels
# Author, 17 November 2026: the evolution results belong in the main text, which already has six display items. The
# two panels of this figure that only support a sentence of the text (c, where drones were sent; d, orders per call)
# move to Supplementary Fig. 26 (build_where below), and two panels of the evolution figure (genomes by generation;
# the frontier model with 16 drones) take their place. The full evolution figure stays as Supplementary Fig. 25.
MERGE_EVO = ns.NMI


NO_TEXT = os.environ.get("FIG5_TEXT_TASK", "0") != "1"     # v29: no text-task panel unless asked


def merged_bottom(fig, L, D8, Y2):
    import nature_v49_fig6 as F6
    DE = F6.TS.parse((ROOT / "experiments/RESULTS_NC.md").read_text())
    letter(L, 1, Y2, "c")
    title(L, 5, Y2 + 0.2, "Text task: accuracy against team size")
    ax = L.ax(11.0, Y2 + 8.0, 24.0, 44.0)
    text_task(ax, D8)
    ky = Y2 + 8.0 + 44.0 + 11.0
    L.text(3.0, ky, "Single models (thin lines in c)", size=BODY, color=INK2)
    for j, nm in enumerate(("Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B", "Gemini 4 Argon")):
        xk, yk = 3.0 + (j % 2) * 29.0, ky + 3.6 + (j // 2) * 3.4
        ka = L.ax(xk, yk - 0.4, 3.0, 3.0)
        ka.axis("off")
        ka.set_xlim(0, 1); ka.set_ylim(0, 1)
        ka.plot([0.5], [0.5], marker=ns.MODEL_MARK[nm], ms=4.4 if nm == ARGON else 3.0, color=ns.MODEL_RAMP[nm],
                mec="white", mew=0.3, lw=0, clip_on=False)
        L.text(xk + 3.4, yk, nm, size=BODY, color=INK)
    letter(L, 66, Y2, "d")
    title(L, 70, Y2 + 0.2, "Evolution: genomes by generation")
    F6.genomes(L, 64.0, Y2 + 5.0, 86.0, 54.0, DE)
    letter(L, 152, Y2, "e")
    title(L, 156, Y2 + 0.2, "Argon, 16 drones")
    F6.frontier(L.ax(159.0, Y2 + 11.0, 20.5, 38.0), DE)
    return ky + 3.6 + 3.4 + 3.5


def merged_bottom_v29(fig, L, Y2):
    """v29 (author, 18 November 2026): the text task left the main text (Supplementary Note 6 keeps it), so the
    bottom row holds the two evolution panels only, now c (genomes by generation) and d (Argon with 16 drones)."""
    import nature_v49_fig6 as F6
    DE = F6.TS.parse((ROOT / "experiments/RESULTS_NC.md").read_text())
    letter(L, 1, Y2, "c")
    title(L, 5, Y2 + 0.2, "Evolution: genomes by generation")
    F6.genomes(L, 2.0, Y2 + 5.0, 120.0, 54.0, DE)
    letter(L, 136, Y2, "d")
    title(L, 140, Y2 + 0.2, "Argon, 16 drones")
    F6.frontier(L.ax(146.0, Y2 + 11.0, 30.0, 38.0), DE)
    return Y2 + 5.0 + 54.0 + 2.0


def merged_bottom_v32(fig, L, Y2):
    """v32 (author, 18 November 2026): d shows what evolution found with 64 drones (relay to neighbours only) in place
    of the frontier model with 16 drones, which stays in Supplementary Fig. 25c; c is unchanged."""
    import nature_v49_fig6 as F6
    DE = F6.TS.parse((ROOT / "experiments/RESULTS_NC.md").read_text())
    letter(L, 1, Y2, "c")
    title(L, 5, Y2 + 0.2, "Evolution: genomes by generation")
    F6.genomes(L, 2.0, Y2 + 5.0, 112.0, 54.0, DE)
    letter(L, 118, Y2, "d")
    title(L, 122, Y2 + 0.2, "Evolution chose neighbour-only relay (64 drones)")
    rows = [r for r in F6.TS.ladder_rows(DE) if r]
    names = ["Team-wide NatureSwarm", "Neighbour-only NatureSwarm", "Evolved winner", "Evolved winner,\nteam-wide relay"]
    cols = [MOS, "#7d1035", "#7d1035", MOS]
    ax = L.ax(150.0, Y2 + 9.0, 26.0, 38.0)
    coord = 100 * DE["coord_R1"]
    ax.axvline(coord, color=VIOLET, lw=0.8, ls=(0, (2.5, 1.5)))
    ax.text(coord, -0.75, f"Coordinator {coord:.1f}%", color=VIOLET, fontsize=BODY, ha="center", va="bottom")
    for i, ((lab, r, *_), nm, c) in enumerate(zip(rows, names, cols)):
        m, lo, hi = (100 * v for v in r["y"])
        ax.plot([lo, hi], [i, i], color=c, lw=1.0)
        ax.plot([m], [i], marker="D", ms=4.2, color=c, mec=c if i in (0, 3) else "white", mew=0.8 if i in (0, 3) else 0.4,
                mfc=c if i in (1, 2) else "white", zorder=6)
        ax.text(hi + 1.2, i, f"{m:.1f}%", fontsize=BODY, va="center", color=INK)
        ax.text(57.0, i, nm, fontsize=BODY, va="center", ha="right", color=INK, linespacing=1.05)
    ax.set_ylim(3.6, -1.0); ax.set_yticks([])
    ax.set_xlim(60, 100); ax.set_xticks([60, 80, 100])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Victims rescued (%)", labelpad=1.0)
    return Y2 + 5.0 + 54.0 + 2.0


NUMWORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def population_winners(res, TS):
    """Kind of each population's winner (the best genome of its last generation) from the two tables of winners in
    experiments/RESULTS_NC.md: 'cen' a coordinator, 'net' or 'nb' NatureSwarm with whole-network or neighbour relay,
    'oth' another decentralized design. Keys as the lines of TS.parse: (regime, model, line)."""
    FS = TS.FS

    def kind(family, central, mech):
        if central != "no":
            return "cen"
        if family != "Mosaic":
            return "oth"
        assert ("relay contact" in mech) != ("relay network" in mech), mech
        return "nb" if "relay contact" in mech else "net"

    out = {}
    for r in FS.rows(FS.sub(FS.section(res, FS.EVO), "### The winners and their mechanisms")):
        if len(r) == 8 and r[0] in ("R0", "R1", "R2"):
            out[(r[0], TS.FLASH, r[1])] = kind(r[3], r[4], r[5])
    t = FS.sub(FS.section(res, FS.CHK), "### Check B: evolution in R1 with Gemini 3.1 Flash-Lite")
    for r in FS.rows(t[t.index("Winners (best genome of the final generation)"):]):
        if len(r) == 7 and r[0] in (TS.FLASH, TS.FLASH31):
            k = kind(r[3], r[4], r[5])
            assert out.setdefault(("R1", r[0], r[1]), k) == k, r      # the first study's two populations, listed again
    return out


def merged_bottom_v51(fig, L, Y2):
    """v51 (author, 21 November 2026, round 12: "the bottom-right panel does not look good; make it better-looking and
    more informative"). Same stored values as v32 (experiments/RESULTS_NC.md through nature_fig6_team_selection).
    c: the whole-network genomes in a lighter pink, every chart named as one of the independent populations of its
    condition, and a triangle in the colour of each population's winner. d: one row per design, from its
    whole-network version (open) to its neighbour-relay version (filled), the paired difference on the row, the
    coordinator as a row of its own whose mean runs down as the dashed line, and the prompt tokens per drone call of the
    same four designs (the fourth column of the same table) as bars below."""
    import re
    import nature_v49_fig6 as F6
    TS = F6.TS
    FS = TS.FS
    res = (ROOT / "experiments/RESULTS_NC.md").read_text()
    DE = TS.parse(res)
    NET, NBC = ns.COL["Mosaic"], ns.COL["Mosaic, neighbour-only"]      # whole-network relay, neighbour relay
    win = population_winners(res, TS)
    letter(L, 1, Y2, "c")
    title(L, 5, Y2 + 0.2, "Evolution: genomes by generation")
    n0 = len(fig.axes)
    F6.genomes(L, 2.0, Y2 + 5.0, 110.0, 56.0, DE, net_col=ns.tint(NET, 0.55), nb_word="neighbour relay",
               pop_labels=True, winners=win)
    for a in fig.axes[n0:]:      # ns.polish moves the axes of the first chart 2 pt outward: the other charts follow it
        if a.axison and not a.spines["left"].get_visible():
            a.spines["bottom"].set_position(("outward", 2.0))

    # ---- d: stored values of the matched comparison with 64 drones
    named, nb, evo, evo_net = (r[1] for r in TS.ladder_rows(DE) if r)      # asserted there: each pair differs in relay only
    E = FS.section(res, FS.EVO)
    model = re.search(r"Model: (Gemini [\w.\- ]+?), temperature", E.split("\n### ")[0]).group(1)
    held = FS.sub(E, "### Held-out test: fraction rescued by regime and design")
    assert held.split("\n\n")[1].startswith(model), held[:200]
    crow = next(r for r in FS.rows(held.split("Rank of each design")[0]) if r[0] == "coordinator")
    coord = tuple(100 * v for v in FS.ci(crow[2]))
    assert abs(coord[0] - 100 * DE["coord_R1"]) < 1e-9
    seeds = {r["seeds"] for r in (named, nb, evo, evo_net)} | {int(re.search(r"n=(\d+)", crow[2]).group(1))}
    assert len(seeds) == 1, seeds
    n_seeds = seeds.pop()
    # differences paired by seed (the table's column "winner minus this design"); they must agree with the means
    dec = E[E.index("Matched decomposition in R1"):]
    dec = dec[:dec.index("\n### ")]
    minus = {r[1]: FS.ci(r[4])[0] for r in FS.rows(dec) if len(r) == 6 and FS.ci(r[4])}
    pairs = [("NatureSwarm", None, named, nb, 100 * (minus[named["key"]] - minus[nb["key"]])),
             ("Evolved winner", None, evo_net, evo, 100 * minus[evo_net["key"]])]
    for _, _, a, b, d in pairs:
        assert abs(d - 100 * (b["y"][0] - a["y"][0])) < 0.15, (a, b, d)
    # which population of c the evolved winner comes from
    hk = next(k for k in DE["held"] if k.startswith(evo["key"]))
    rg, ln = re.search(r"\(winner (R\d)/(\d+)\)", hk).groups()
    same = sorted(q["line"] for q in DE["lines"] if q["regime"] == rg and q["model"] == TS.FLASH)
    assert rg == "R1" and model == TS.FLASH and win[(rg, TS.FLASH, ln)] == "nb"
    pairs[1] = ("Evolved winner", f"population {same.index(ln) + 1} in c") + pairs[1][2:]

    XD = 115.5
    letter(L, XD, Y2, "d")
    title(L, XD + 4, Y2 + 0.2, "Neighbour relay beat the coordinator")
    L.text(XD + 4.0, Y2 + 3.5, f"{DE['n_drones']['R1']} drones, {model}, {NUMWORD.get(n_seeds, n_seeds)} new seeds",
           size=BODY, color=INK2)
    XA, WA = 137.0, 35.0
    dia = dict(marker="D", ms=4.6, lw=0, zorder=6)
    kax = L.ax(XD + 4.0, Y2 + 7.0, 60.0, 3.0)
    kax.set_xlim(0, 60.0); kax.set_ylim(3.0, 0); kax.axis("off")
    kax.plot([1.0], [1.5], mfc="white", mec=NET, mew=0.9, clip_on=False, **dia)
    kax.text(2.9, 1.5, "whole-network relay", fontsize=BODY, va="center", color=INK)
    # round 26: the labels read "network-wide sharing" and "neighbour sharing" (longer), so the keys move right and the
    # interval key is written "95% CI" to stay inside the page
    kax.plot([25.4], [1.5], mfc=NBC, mec=NBC, mew=0.9, clip_on=False, **dia)
    kax.text(27.3, 1.5, "neighbour relay", fontsize=BODY, va="center", color=INK)
    kax.plot([46.6, 50.2], [1.5, 1.5], color=INK2, lw=1.1, solid_capstyle="butt", clip_on=False)
    kax.text(51.0, 1.5, "95% CI", fontsize=BODY, va="center", color=INK)

    ax = L.ax(XA, Y2 + 11.4, WA, 23.5)
    lab = dict(transform=ax.get_yaxis_transform(), ha="right", fontsize=BODY, color=INK)
    cm, clo, chi = coord
    ax.plot([cm, cm], [0.0, 2.55], color=VIOLET, lw=0.8, ls=(0, (2.5, 1.5)), zorder=1)
    ax.plot([clo, chi], [0, 0], color=VIOLET, lw=1.1, solid_capstyle="butt", zorder=3)
    ax.plot([cm], [0], marker="o", ms=4.2, color=VIOLET, mec="white", mew=0.4, lw=0, zorder=6)
    ax.text(chi + 1.0, 0, f"{cm:.1f}%", fontsize=BODY, va="center", ha="left", color=INK)
    ax.text(-0.045, 0, "Central coordinator" if ns.NMI else "Coordinator", va="center", **lab)   # round 39
    for i, (nm, sub, a, b, d) in enumerate(pairs, start=1):
        (ma, la, ha_), (mb, lb, hb) = (tuple(100 * v for v in q["y"]) for q in (a, b))
        ax.plot([ma, mb], [i, i], color=INK3, lw=0.5, zorder=2)
        ax.plot([la, ha_], [i, i], color=NET, lw=1.1, solid_capstyle="butt", zorder=3)
        ax.plot([lb, hb], [i, i], color=NBC, lw=1.1, solid_capstyle="butt", zorder=3)
        ax.plot([ma], [i], mfc="white", mec=NET, mew=0.9, **dia)
        ax.plot([mb], [i], mfc=NBC, mec=NBC, mew=0.9, **dia)
        ax.text(la - 1.0, i, f"{ma:.1f}%", fontsize=BODY, va="center", ha="right", color=INK)
        ax.text(hb + 1.0, i, f"{mb:.1f}%", fontsize=BODY, va="center", ha="left", color=INK)
        ax.text((ma + mb) / 2, i - 0.2, f"{d:+.1f} points", fontsize=BODY, va="bottom", ha="center", color=INK)
        ax.text(-0.045, i - (0.17 if sub else 0.0), nm, va="center", **lab)
        if sub:
            ax.text(-0.045, i + 0.2, sub, va="center", **{**lab, "fontsize": 5.5, "color": INK2})
    ax.set_ylim(2.55, -0.45); ax.set_yticks([])
    ax.set_xlim(55, 100); ax.set_xticks([60, 70, 80, 90, 100])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(60, 100)
    ax.set_xlabel("Victims rescued (%)", labelpad=1.0)

    # prompt tokens per drone call of the same four designs
    L.text(XA, Y2 + 44.3, "Prompt tokens per drone call", size=BODY, color=INK)
    tx = L.ax(XA, Y2 + 47.6, WA, 10.4)
    tl = dict(transform=tx.get_yaxis_transform(), ha="right", va="center", fontsize=BODY, color=INK)
    for i, (nm, sub, a, b, d) in enumerate(pairs):
        tx.barh([i - 0.2], [a["tok"]], height=0.32, fc="white", ec=NET, lw=0.8, zorder=3)
        tx.barh([i + 0.2], [b["tok"]], height=0.32, fc=NBC, ec=NBC, lw=0.8, zorder=3)
        t = tx.text(a["tok"] + 110, i - 0.2, f"{a['tok']:,.0f}", fontsize=BODY, va="center", ha="left", color=INK)
        tx.annotate(f"{chr(215)}{a['tok'] / b['tok']:.1f}", xy=(1, 0.5), xycoords=t, xytext=(3.0, 0),
                    textcoords="offset points", fontsize=BODY, va="center", ha="left", color=INK2)
        tx.text(b["tok"] + 110, i + 0.2, f"{b['tok']:,.0f}", fontsize=BODY, va="center", ha="left", color=INK)
        tx.text(-0.045, i, nm, **tl)
    tx.set_ylim(1.5, -0.5); tx.set_yticks([])
    tx.set_xlim(0, max(q["tok"] for q in (named, nb, evo, evo_net)) / 0.72)
    tx.set_xticks([])
    tx.spines["bottom"].set_visible(False)
    return Y2 + 5.0 + 56.0


def build_where(outdir=None):
    """Supplementary Fig. 26 of the NMI version: panels c and d of the v27 Fig. 5, unchanged."""
    ns.apply()
    plt.rcParams.update({"xtick.labelsize": BODY, "ytick.labelsize": BODY, "legend.fontsize": BODY,
                         "axes.labelsize": BODY, "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans"})
    HW = 74.0
    fig = plt.figure(figsize=(W * ns.MM, HW * ns.MM))
    L = P.Layout(fig, W, HW)
    R = {"D": RW.parse_results(RW.RESULTS.read_text())}     # stored results only: no episode replay needed
    letter(L, 1, 0.5, "a")
    title(L, 5, 0.7, "Where drones were sent")
    districts(fig, L, district_data(), 0.0, 2.5)
    letter(L, 66, 0.5, "b")
    title(L, 70, 0.7, "One call, many orders")
    load(fig, L, R["D"], 80.0, 8.5, 30.0, 44.0, orders_only=True)
    if V14:
        ns.polish(fig)
    print(ns.lint(fig, max_h=HW * ns.MM + 0.5, max_w=180.5 * ns.MM))
    ns.save(fig, "nat_v49_fig5_where", outdir=outdir, tight=False)


def build_texttask(outdir=None):
    """v29: Supplementary Fig. 27 of the NMI version, the text task panel that was Fig. 5c (drawn the same way)."""
    ns.apply()
    plt.rcParams.update({"xtick.labelsize": BODY, "ytick.labelsize": BODY, "legend.fontsize": BODY,
                         "axes.labelsize": BODY, "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans"})
    WT, HT = 90.0, 72.0
    fig = plt.figure(figsize=(WT * ns.MM, HT * ns.MM))
    L = P.Layout(fig, WT, HT)
    D8 = WH.parse(RW.RESULTS.read_text())
    ax = L.ax(11.0, 3.0, 24.0, 44.0)
    text_task(ax, D8)
    ky = 3.0 + 44.0 + 11.0
    L.text(3.0, ky, "Single models (thin lines)", size=BODY, color=INK2)
    for j, nm in enumerate(("Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B", "Gemini 4 Argon")):
        xk, yk = 3.0 + (j % 2) * 29.0, ky + 3.6 + (j // 2) * 3.4
        ka = L.ax(xk, yk - 0.4, 3.0, 3.0)
        ka.axis("off"); ka.set_xlim(0, 1); ka.set_ylim(0, 1)
        ka.plot([0.5], [0.5], marker=ns.MODEL_MARK[nm], ms=4.4 if nm == ARGON else 3.0, color=ns.MODEL_RAMP[nm],
                mec="white", mew=0.3, lw=0, clip_on=False)
        L.text(xk + 3.4, yk, nm, size=BODY, color=INK)
    ns.polish(fig)
    print(ns.lint(fig, max_h=HT * ns.MM + 0.5, max_w=WT * ns.MM + 0.5))
    ns.save(fig, "nat_v49_texttask", outdir=outdir, tight=False)


def build_bottom(outdir=None):
    """The new bottom row of the NMI Fig. 5 (c, text task; d and e, evolution) on its own canvas. Panels a and b are
    those of the v27 drawing (nat_v49_fig5_episode_v27_nmi.pdf): they replay a stored episode through the reply cache,
    which no longer holds every reply, so scripts/nmi_fig5_compose.py stacks the v27 top and this row into one PDF."""
    ns.apply()
    plt.rcParams.update({"xtick.labelsize": BODY, "ytick.labelsize": BODY, "legend.fontsize": BODY,
                         "axes.labelsize": BODY, "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans"})
    HB = 62.0 if NO_TEXT else 75.0
    fig = plt.figure(figsize=(W * ns.MM, HB * ns.MM))
    L = P.Layout(fig, W, HB)
    if NO_TEXT:
        used = merged_bottom_v51(fig, L, 1.0)
    else:
        D8 = WH.parse(RW.RESULTS.read_text())
        used = merged_bottom(fig, L, D8, 1.0)
    ns.polish(fig)
    print("height used (mm):", used)
    print(ns.lint(fig, max_h=HB * ns.MM + 0.5, max_w=180.5 * ns.MM))
    ns.save(fig, "nat_v49_fig5_bottom", outdir=outdir, tight=False)


def build(outdir=None):
    ns.apply()
    plt.rcParams.update({"xtick.labelsize": BODY, "ytick.labelsize": BODY, "legend.fontsize": BODY,
                         "axes.labelsize": BODY, "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans"})
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))
    L = P.Layout(fig, W, H)
    R = RW.prepare()
    if V14:         # a paler highlight behind the decisive lines of the excerpts
        RW.HL = {"duplicate": "#FCEFD3", "useful": "#E4F2E8", "stale": "#FBE1D9"}
    R["X"] = None
    # the duplicate-order facts are needed before the rings: coord_excerpt reads them
    R["X"] = RW.coord_excerpt(R["C"], 60, 60)
    D8 = WH.parse(RW.RESULTS.read_text())
    bottom, Xc, Y = hero(fig, L, R)
    Y2 = bottom + 4.5
    if MERGE_EVO:
        used = merged_bottom(fig, L, D8, Y2)
        ns.polish(fig)
        print("height used (mm):", used)
        print(ns.lint(fig, max_h=190 * ns.MM, max_w=180.5 * ns.MM))
        ns.save(fig, "nat_v49_fig5_episode", outdir=outdir, tight=False)
        return
    letter(L, 1, Y2, "c")
    title(L, 5, Y2 + 0.2, "Where drones were sent")
    districts(fig, L, district_data(), 0.0, Y2 + 2.0)
    letter(L, 66, Y2, "d")
    hh = 15.5
    if ns.NMI:      # a panel has to carry a statement of the text (author, 13 November 2026): one call, many orders
        title(L, 70, Y2 + 0.2, "One call, many orders")
        if V14:
            load(fig, L, R["D"], 80.0, Y2 + 8.0, 30.0, 44.0, orders_only=True)
        else:
            load(fig, L, R["D"], 80.0, Y2 + 9.0, 34.0, 3 * hh + 11.5, orders_only=True)
    else:
        title(L, 70, Y2 + 0.2, "Load per call")
        load(fig, L, R["D"], 80.0, Y2 + 5.0, 34.0, hh)
        quality(fig, L, R["D"], 80.0, Y2 + 5.0 + 2 * hh + 3.0 + 12.5, 38.0, hh)
    XE = 117 if V14 else 121
    letter(L, XE, Y2, "e")
    title(L, XE + 4, Y2 + 0.2, "Text task: accuracy against team size" if ns.NMI else "Text task, same limit")
    ax = L.ax(129.0, Y2 + 8.0, 28.0, 44.0) if V14 else L.ax(134.0, Y2 + 5.0, 24.0, 3 * hh + 15.5)
    text_task(ax, D8)
    used = Y2 + 5.0 + 3 * hh + 15.5 + 9
    if V14:         # the model key in two rows under d and e, where the shorter plots leave room
        ky = Y2 + 8.0 + 44.0 + 11.0
        L.text(121.0, ky, "Single models (thin lines in e)", size=BODY, color=INK2)
        for j, nm in enumerate(("Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B", "Gemini 4 Argon")):
            xk, yk = 121.0 + (j % 2) * 29.0, ky + 3.6 + (j // 2) * 3.4
            ka = L.ax(xk, yk - 0.4, 3.0, 3.0)
            ka.axis("off")
            ka.set_xlim(0, 1); ka.set_ylim(0, 1)
            ka.plot([0.5], [0.5], marker=ns.MODEL_MARK[nm], ms=4.4 if nm == ARGON else 3.0, color=ns.MODEL_RAMP[nm],
                    mec="white", mew=0.3, lw=0, clip_on=False)
            L.text(xk + 3.4, yk, nm, size=BODY, color=INK)
        used += 3.5
        ns.polish(fig)
    elif ns.NMI:    # one-row model key under d and e
        ky = used - 1.2
        L.text(50.0, ky, "Single models (thin lines in e):", size=BODY, color=INK)
        xk = 50.0 + 38.0
        for nm in ("Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B", "Gemini 4 Argon"):
            ka = L.ax(xk, ky - 0.4, 3.0, 3.0)
            ka.axis("off")
            ka.set_xlim(0, 1); ka.set_ylim(0, 1)
            ka.plot([0.5], [0.5], marker=ns.MODEL_MARK[nm], ms=4.4 if nm == ARGON else 3.0, color=ns.MODEL_RAMP[nm],
                    mec="white", mew=0.3, lw=0, clip_on=False)
            L.text(xk + 3.4, ky, nm, size=BODY, color=INK)
            xk += 3.4 + 0.98 * len(nm) + 3.0
        used += 3.5
    probs = ns.lint(fig, max_h=190 * ns.MM, max_w=180.5 * ns.MM)
    print("height used (mm):", used)
    print(probs)
    ns.save(fig, "nat_v49_fig5_episode", outdir=outdir, tight=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--where", action="store_true", help="draw Supplementary Fig. 26 (NMI) instead")
    ap.add_argument("--bottom", action="store_true", help="draw only the v28 bottom row of the NMI Fig. 5")
    ap.add_argument("--texttask", action="store_true", help="draw Supplementary Fig. 27 of the NMI version (v29)")
    a = ap.parse_args()
    build_where(a.outdir) if a.where else build_bottom(a.outdir) if a.bottom else build_texttask(a.outdir) if a.texttask else build(a.outdir)
