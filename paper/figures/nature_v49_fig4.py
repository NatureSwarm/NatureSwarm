"""v49 Fig. 4 of the Nature draft: a law fitted on small teams located the coordinator's limit.

Six panels, 180 x 190 mm (plan: paper_nature/notes/figure_plan_v49.md, FINAL PANEL SET, Fig. 4). Every plotted value is
a stored value (experiments/RESULTS_NC.md and experiments/nc/laws); no value of an existing panel changed.

  a  NEW view of stored data (promoted from Supplementary Fig. 18 and Fig. 1): coordinator advantage D(N) over the best
     decentralized design against team size for the seven models with raw-report coordinators (RESULTS_NC.md "## Laws
     of span of control, time and selection ...", "### Data: every stored D(N) point"). Lines: the law (log-linear in
     N) fitted per model on 8 to 32 drones, solid over the fitted sizes, dashed beyond (the stored leave-one-model-out
     predictions, experiments/nc/laws/figure_data/span_predictions_by_candidate.csv, are on the same line); band: the
     95% prediction interval of Argon's line (tau_m from the other models' errors, scripts/nature_fig8_laws.parse_span).
  b  parity plot, the 17 held-out points (v38 Fig. 4a data, same values and intervals, scripts/nature_fig8_laws.py), now
     in points with the six candidate laws' errors as a strip inside (stored table, same MAE values).
  c  breakpoints (promoted from Supplementary Fig. 23f; scripts/nature_fig_planner_tool.parse, RESULTS_NC.md "## A coordinator
     with a planner tool, and span-of-control breakpoints").
  d  padding (v38 Fig. 4b data: scripts/nature_fig3_bookkeeping.parse).
  e  planner tool (v38 Fig. 4c data, same tables; five curves plus the greedy planner as the dashed reference; the
     matched control stays in Fig. 2d).
  f  coupling (v38 Fig. 4d data: scripts/nature_fig_where.parse).

  python3 scripts/nature_v49_fig4.py [--outdir dir]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import re
import sys
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
sys.path.insert(0, str(package_root()))
import nature_style as ns  # noqa: E402
import nature_picto as P  # noqa: E402
import nature_fig8_laws as LW  # noqa: E402
import nature_fig_selection as FS  # noqa: E402
import nature_fig3_bookkeeping as BK  # noqa: E402
import nature_fig_where as WH  # noqa: E402
import nature_fig_planner_tool as PT  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

W, H = 180.0, (174.0 if ns.NMI else 190.0)
BODY, TITLE = 5.8, 6.5
EMPH = "normal" if ns.NMI else "bold"      # in-panel emphasis: none in the Nature Machine Intelligence variant
RES = ROOT / "experiments/RESULTS_NC.md"
INK, INK2, INK3 = ns.INK, ns.INK2, ns.INK3
VIOLET = ns.COL["coordinator"]
TEAL = ns.COL["threshold"]
TOOL = ns.COL["tool-using coordinator"]
GREEDY = ns.COL["greedy planner"]
ARGON = "Gemini 4 Argon"
MINUS = "−"
SIZES = [8, 16, 32, 64, 128]
V14 = ns.NMI      # second design round of the Nature Machine Intelligence variant (paper_nmi/notes/figure_design_v14.md)
# v34 (author, 18 November 2026): plain names for the six laws of the inset of b
PLAIN = {"loglin": "our law", "saturating": "levels off", "mech_L": "from prompt length",
         "persist": "no change after 32", "pooled": "one slope for all", None: "linear in team size"}
NO_BAND = ns.NMI  # v34 (author, 18 November 2026): no prediction band in panel a; its width beyond 128 drones confused more
                  # than it helped (each model's interval stays in the filled and open markers and in panel b)


def sgn(v, d=1):
    return f"{v:+.{d}f}".replace("-", MINUS)


def title(L, x, y, s):
    L.text(x, y, s, size=TITLE, fontweight=ns.TITLE_WEIGHT)


def letter(L, x, y, s):
    L.fig.text(x / L.W, 1 - y / L.H, s, fontsize=8, fontweight="bold", va="top", ha="left", color=INK)


def band(L, y, h, s, tint):
    ax = L.ax(0, y, W, h)
    ax.set_xlim(0, W)
    ax.set_ylim(h, 0)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), W, h, fc=tint, ec="none"))
    ax.text(1.8, h / 2 + 0.1, s, fontsize=TITLE, fontweight="bold", va="center", ha="left", color=INK)


# ============================================================================= stored data
def data():
    txt = RES.read_text()
    S = FS.section(txt, LW.LAWS)
    A = LW.parse_span(S)
    dn = {}
    for r in FS.rows(FS.sub(S, "### Data: every stored D(N) point")):
        if len(r) == 7 and ", raw-report coordinator" in r[0] and "check A" not in r[0] and "contact" not in r[0]:
            m = r[0].split(", raw-report")[0]
            if m not in LW.MSTY:
                continue
            dn[m] = {int(k): LW.num(v) for k, v in re.findall(rf"(\d+): ({LW.NUM})", r[1])}
    g = A["pts"]
    fit = {}
    for m in dn:
        h = g[g.model == m].sort_values("n")
        x = np.log2(h.n.values.astype(float))
        s = (h.pred.values[-1] - h.pred.values[0]) / (x[-1] - x[0])
        c = h.pred.values[0] - s * x[0]
        assert np.allclose(c + s * x, h.pred.values, atol=2e-6), m          # the stored predictions lie on a line
        fit[m] = (c, s)
    tm = {}
    for m in dn:
        h = g[g.model == m]
        tm[m] = float(np.mean(h.half.values / (LW.Z95 * np.log2(h.n.values / 32.0))))
    return dict(A=A, dn=dn, fit=fit, tm=tm, D4=BK.parse(txt), CE=PT.parse(txt), WH=WH.parse(txt), g=g)


# ============================================================================= a: the law
ORDER = ["Gemini 4 Argon", "Gemini 3.6 Flash", "Gemini 2.5 Flash", "Llama 4 Maverick", "Gemini 3.1 Flash-Lite",
         "Gemini 2.5 Flash-Lite", "gpt-oss 20B"]
SHORT = {"Gemini 4 Argon": "Gemini 4 Argon", "Gemini 3.6 Flash": "Gemini 3.6 Flash",
         "Gemini 2.5 Flash": "Gemini 2.5 Flash", "Llama 4 Maverick": "Llama 4 Maverick",
         "Gemini 3.1 Flash-Lite": "Gemini 3.1 Flash-Lite", "Gemini 2.5 Flash-Lite": "Gemini 2.5 Flash-Lite",
         "gpt-oss 20B": "gpt-oss 20B"}


def law_panel(ax, Dd):
    dn, fit, g, tm = Dd["dn"], Dd["fit"], Dd["g"], Dd["tm"]
    ax.axhline(0, color=INK2, lw=0.6, zorder=1)
    # prediction band of Argon's line
    c, s = fit[ARGON]
    nn = np.linspace(5, 10, 60)
    ctr = 100 * (c + s * nn)
    half = 100 * LW.Z95 * tm[ARGON] * (nn - 5)
    ax.fill_between(nn, ctr - half, ctr + half, color=LW.MSTY[ARGON][0], alpha=0.10, lw=0, zorder=2)
    ends = {}
    for m in ORDER:
        col, mk = LW.MSTY[m]
        c, s = fit[m]
        last = 10 if m == ARGON else 7
        x0 = np.linspace(3, 5, 20)
        x1 = np.linspace(5, last, 30)
        ax.plot(x0, 100 * (c + s * x0), color=col, lw=0.9 if ns.NMI else 1.1, zorder=3, solid_capstyle="round")
        ax.plot(x1, 100 * (c + s * x1), color=col, lw=0.7 if ns.NMI else 0.9, ls=(0, (3.2, 1.8)), zorder=3)
        ms = 5.8 if mk == "*" else 3.9
        for n, v in sorted(dn[m].items()):
            x = np.log2(n)
            if n <= 32:
                ax.plot([x], [100 * v], marker=mk, ms=ms, color=col, mec="white", mew=0.35, lw=0, zorder=5)
            else:
                r = g[(g.model == m) & (g.n == n)].iloc[0]
                if r.inside:
                    ax.plot([x], [100 * v], marker=mk, ms=ms, color=col, mec="white", mew=0.35, lw=0, zorder=5)
                else:
                    ax.plot([x], [100 * v], marker=mk, ms=ms, mfc="white", mec=col, mew=0.9, lw=0, zorder=5)
                if m in LW.LATE_MODELS or (m == ARGON and n > 128):
                    ax.plot([x], [100 * v], marker="o", ms=ms + 2.4, mfc="none", mec=col, mew=0.45, lw=0, zorder=4)
        n_last = max(dn[m])
        ends[m] = (np.log2(n_last), 100 * dn[m][n_last])
    ax.set_xlim(2.7, 11.25)
    ax.set_ylim(-70, 16)
    ax.set_xticks(range(3, 11))
    ax.set_xticklabels(["8", "16", "32", "64", "128", "256", "512", "1,024"])
    ax.set_yticks([-60, -40, -20, 0])
    ax.set_yticklabels([MINUS + "60", MINUS + "40", MINUS + "20", "0"])
    ax.set_xlabel("Team size (drones)")
    ax.set_ylabel("Coordinator advantage (points)")
    ax.spines["bottom"].set_bounds(3, 10)
    # direct labels (model, signed advantage at its largest size), coloured as the line
    lab_y = {"Gemini 3.6 Flash": 6.5, "Gemini 2.5 Flash": -9.5, "Gemini 3.1 Flash-Lite": -20.5,
             "Llama 4 Maverick": -29.5, "Gemini 2.5 Flash-Lite": -39.5, "gpt-oss 20B": -53.0}
    for m in ORDER[1:]:
        x, y = ends[m]
        col, mk = LW.MSTY[m]
        gx = 7.45 if m != "Gemini 3.6 Flash" else 7.25
        ns.label(ax, (x + 0.12, y), "", xytext=(gx - 0.05, lab_y[m]), size=BODY)
        ax.plot([gx + 0.1], [lab_y[m]], marker=mk, ms=3.4, color=col, mec="white", mew=0.3, lw=0, clip_on=False)
        ax.text(gx + 0.28, lab_y[m], SHORT[m], fontsize=BODY, va="center", ha="left", color=INK, zorder=6)
        ncol = col if col != "#ad9be0" else "#7d62c4"
        ax.text(11.2, lab_y[m], f"{sgn(y)} at {2 ** int(round(x))}", fontsize=BODY, va="center", ha="right",
                color=INK2 if ns.NMI else ncol, fontweight=EMPH, zorder=6)
    x, y = ends[ARGON]
    ax.plot([7.55], [11.6], marker="*", ms=5.8, color=LW.MSTY[ARGON][0], mec="white", mew=0.3, lw=0, clip_on=False)
    ax.text(7.73, 11.6, SHORT[ARGON], fontsize=BODY, va="center", ha="left",
            color=INK if ns.NMI else LW.MSTY[ARGON][0], fontweight=EMPH)
    ax.text(11.2, 11.6, f"{sgn(y)} at 1,024", fontsize=BODY, va="center", ha="right",
            color=INK2 if ns.NMI else LW.MSTY[ARGON][0], fontweight=EMPH)
    ax.text(11.2, 16.0, "advantage at the largest size", fontsize=BODY, va="center", ha="right", color=INK2)
    ax.text(11.2, -59.5, "95% prediction interval,\nGemini 4 Argon", fontsize=BODY, va="center", ha="right",
            color=INK2 if ns.NMI else LW.MSTY[ARGON][0], linespacing=1.1)
    ax.text(2.85, 15.4, "Coordinator ahead", fontsize=BODY, va="top", ha="left", color=INK2, fontweight=EMPH)
    ax.text(2.85, -42.0 if ns.NMI else -46.0, "Decentralized ahead", fontsize=BODY, va="top", ha="left", color=INK2,
            fontweight=EMPH)
    if ns.NMI:      # the marker key of a and b, in the free lower left (it replaces the key strip under the figure)
        for k, (kw, lab) in enumerate(((dict(ms=3.2, color=VIOLET, mec="white", mew=0.35), "inside its interval"),
                                       (dict(ms=3.2, mfc="white", mec=VIOLET, mew=0.9), "outside"),
                                       (dict(ms=5.4, mfc="none", mec=VIOLET, mew=0.45), "run after the law"))):
            yk = -48.6 - 3.7 * k
            ax.plot([3.0], [yk], marker="o", lw=0, zorder=6, **kw)
            ax.text(3.17, yk, lab, fontsize=BODY, va="center", ha="left", color=INK, zorder=6)
    # the fitting range and the extrapolation
    ax.annotate("", (5.0, -67.5), (3.0, -67.5), arrowprops=dict(arrowstyle="<|-|>", color=INK2, lw=0.5,
                                                                mutation_scale=4, shrinkA=0, shrinkB=0))
    ax.text(4.0, -64.9, "law fitted on 8 to 32", fontsize=BODY, va="bottom", ha="center", color=INK2)
    ax.text(8.6, -65.0, "law's prediction, not fitted", fontsize=BODY, va="bottom", ha="center", color=INK2)
    ax.annotate("", (5.1, -67.5), (10.0, -67.5), arrowprops=dict(arrowstyle="-|>", color=INK3, lw=0.5, ls=(0, (2, 1.5)),
                                                                  mutation_scale=4, shrinkA=0, shrinkB=0))


DODGE = {"Gemini 4 Argon": -0.11, "Gemini 3.6 Flash": 0.11}      # log2 units, at 128 drones only (v51)


def law_panel_v14(ax, Dd):
    """Second NMI round of panel a, same values: each model is named at the end of its own line with its advantage at
    128 drones (no leaders, no separate column of numbers inside the prediction band), and a hairline at 32 drones
    separates the sizes the law was fitted on from those it predicts (it replaces two arrows on the axis)."""
    dn, fit, g, tm = Dd["dn"], Dd["fit"], Dd["g"], Dd["tm"]
    ax.axhline(0, color=ns.AXIS, lw=0.5, zorder=1)
    c, s = fit[ARGON]
    nn = np.linspace(5, 10, 60)
    ctr = 100 * (c + s * nn)
    half = 100 * LW.Z95 * tm[ARGON] * (nn - 5)
    if not NO_BAND:
        ax.fill_between(nn, ctr - half, ctr + half, color=ns.tint(LW.MSTY[ARGON][0], 0.085), lw=0, zorder=0)
    ax.plot([5.0, 5.0], [-70, 9.5], color=ns.NEUTRAL2, lw=0.5, zorder=0)
    ends = {}
    for m in ORDER:
        col, mk = LW.MSTY[m]
        c, s = fit[m]
        last = 10 if m == ARGON else 7
        x0 = np.linspace(3, 5, 20)
        x1 = np.linspace(5, last, 30)
        ax.plot(x0, 100 * (c + s * x0), color=col, lw=0.9, zorder=3, solid_capstyle="round")
        ax.plot(x1, 100 * (c + s * x1), color=col, lw=0.7, ls=(0, (3.2, 1.8)), zorder=3)
        ms = (6.0 if mk == "*" else 3.9) if V50 else (5.2 if mk == "*" else 3.3)
        zp = 7 if V50 and m == ARGON else 5        # v51 (round 12): Argon's star at 128 lay under another model's ring
        for n, v in sorted(dn[m].items()):
            x = np.log2(n)
            if V50 and n == 128 and m in DODGE:    # v51: the two marks coincided (advantages 2.7 and 2.2 points)
                x += DODGE[m]
            late = n > 32 and (m in LW.LATE_MODELS or (m == ARGON and n > 128))
            inside = n <= 32 or bool(g[(g.model == m) & (g.n == n)].iloc[0].inside)
            if inside or NO_BAND:      # v34: without the band, no open markers (panel b shows each interval)
                ax.plot([x], [100 * v], marker=mk, ms=ms, color=col, mec="white", mew=0.35, lw=0, zorder=zp)
            else:
                ax.plot([x], [100 * v], marker=mk, ms=ms, mfc="white", mec=col, mew=0.8, lw=0, zorder=5)
            if late:
                ax.plot([x], [100 * v], marker="o", ms=ms + 2.0, mfc="none", mec=col, mew=0.4, lw=0, zorder=4)
        n_last = max(dn[m])
        ends[m] = (np.log2(n_last), 100 * dn[m][n_last])
    ax.set_xlim(2.7, 10.35)
    ax.set_ylim(-70, 16)
    ax.set_xticks(range(3, 11))
    ax.set_xticklabels(["8", "16", "32", "64", "128", "256", "512", "1,024"])
    ax.set_yticks([-60, -40, -20, 0])
    ax.set_yticklabels([MINUS + "60", MINUS + "40", MINUS + "20", "0"])
    ax.set_xlabel("Team size (drones)")
    ax.set_ylabel("Coordinator advantage (points)")
    ax.spines["bottom"].set_bounds(3, 10)
    ax.spines["left"].set_bounds(-60, 0)
    # each model at the end of its line: name, then its advantage at 128 drones
    six = ORDER[1:]
    ys = ns.spread([ends[m][1] for m in six[1:]], 4.3, lo=-66, hi=-9.5)
    for m, yl in zip(six, [8.8] + list(ys)):       # Gemini 3.6 Flash sits above the zero line, clear of Argon's points
        x, y = ends[m]
        col_, mk_ = LW.MSTY[m]         # the model's marker before its name, as in b
        ax.plot([x + 0.37], [yl], marker=mk_, ms=2.9, color=col_, mec="white", mew=0.3, lw=0, zorder=6)
        t = ax.text(x + 0.52, yl, SHORT[m], fontsize=BODY, va="center", ha="left", color=INK, zorder=6)
        ax.annotate(sgn(y) + (" at 128" if m == six[0] else ""), xy=(1, 0.5), xycoords=t, xytext=(3.0, 0),
                    textcoords="offset points", fontsize=BODY, va="center", ha="left", color=INK2, zorder=6)
        if abs(yl - y) > 1.2:
            ax.plot([x + 0.12, x + 0.28], [y + (1.6 if yl > y else -1.0), yl], color=INK3, lw=0.35, zorder=2)
    x, y = ends[ARGON]
    t = ax.text(10.22, 14.2, f"{sgn(y)} at 1,024", fontsize=BODY, va="center", ha="right", color=INK2, zorder=6)
    t2 = ax.annotate(SHORT[ARGON], xy=(0, 0.5), xycoords=t, xytext=(-3.0, 0), textcoords="offset points",
                     fontsize=BODY, va="center", ha="right", color=INK, zorder=6)
    bb = t2.get_window_extent(ax.figure.canvas.get_renderer())       # the star sits just left of the name
    xs_, ys_ = ax.transData.inverted().transform((bb.x0, (bb.y0 + bb.y1) / 2))
    ax.plot([xs_ - 0.15], [ys_], marker="*", ms=4.4, color=LW.MSTY[ARGON][0], mec="white", mew=0.3, lw=0, zorder=6)
    ax.plot([x, x], [y + 4.6, 12.3], color=INK3, lw=0.35, zorder=2)
    if not NO_BAND:
        ax.text(10.22, -47.0, "band: 95% prediction\ninterval, Gemini 4 Argon", fontsize=BODY, va="center", ha="right",
                color=INK2, linespacing=1.1)
    ax.text(2.85, 15.4, "Coordinator ahead", fontsize=BODY, va="top", ha="left", color=INK2)
    ax.text(2.85, -41.0, "Decentralized ahead", fontsize=BODY, va="top", ha="left", color=INK2)
    keys = ((dict(ms=3.0, color=VIOLET, mec="white", mew=0.35), "inside its interval"),
            (dict(ms=3.0, mfc="white", mec=VIOLET, mew=0.8), "outside"),
            (dict(ms=5.0, mfc="none", mec=VIOLET, mew=0.4), "run after the law"))
    for k, (kw, lab) in enumerate(keys[2:] if NO_BAND else keys):
        yk = (-58.0 if NO_BAND else -50.5) - 3.7 * k
        ax.plot([3.0], [yk], marker="o", lw=0, zorder=6, **kw)
        ax.text(3.17, yk, lab, fontsize=BODY, va="center", ha="left", color=INK, zorder=6)
    ax.text(4.92, -68.6, "law fitted on 8 to 32", fontsize=BODY, va="bottom", ha="right", color=INK2)
    ax.text(5.10, -68.6, "its prediction, not fitted", fontsize=BODY, va="bottom", ha="left", color=INK2)


# ============================================================================= a (v29 proposal): one small panel per model
MULTI = __import__("os").environ.get("FIG4A_MULTIPLES") == "1"
TICKLAB = {3: "8", 5: "32", 7: "128", 10: "1,024"}


def law_panel_multiples(L, x0, y0, w, h, Dd):
    """v29 proposal for panel a (author, 17 November 2026: "I don't understand what the dark lines and their colours
    mean"). Same stored values as law_panel_v14, drawn as small multiples: one panel per model, each with its own 95%
    prediction band, so no colour has to identify a model. Panels share the y scale and the millimetres per doubling;
    Argon's panel is longer because its runs reach 1,024 drones."""
    dn, fit, g, tm = Dd["dn"], Dd["fit"], Dd["g"], Dd["tm"]
    col = VIOLET
    gap, ylab, keyh, th, xl = 2.4, 7.5, 7.2, 2.9, 4.6
    cw = (w - ylab - 3 * gap) / 4.0
    per = cw / 4.0
    rh = (h - keyh - 2 * th - xl - 4.4) / 2.0
    # key: what every mark means, once
    kx = L.ax(x0, y0, w, keyh)
    kx.set_xlim(0, w); kx.set_ylim(keyh, 0); kx.axis("off")
    yk1, yk2 = 1.7, 5.1
    kx.plot([1.2], [yk1], marker="o", ms=2.8, color=col, mec="white", mew=0.3, lw=0)
    kx.text(2.4, yk1, "observed", fontsize=BODY, va="center", color=INK)
    kx.plot([15.5], [yk1], marker="o", ms=2.8, mfc="white", mec=col, mew=0.8, lw=0)
    kx.text(16.7, yk1, "outside its own 95% prediction interval", fontsize=BODY, va="center", color=INK)
    kx.plot([60.5], [yk1], marker="o", ms=4.8, mfc="none", mec=col, mew=0.4, lw=0)
    kx.text(62.0, yk1, "run after the law was written", fontsize=BODY, va="center", color=INK)
    kx.plot([0.4, 2.4], [yk2, yk2], color=col, lw=0.9)
    kx.text(3.2, yk2, "law fitted on 8 to 32 drones", fontsize=BODY, va="center", color=INK)
    kx.plot([33.0, 36.4], [yk2, yk2], color=col, lw=0.7, ls=(0, (3.2, 1.8)))
    kx.text(37.2, yk2, "its prediction", fontsize=BODY, va="center", color=INK)
    kx.add_patch(Rectangle((55.0, yk2 - 1.0), 3.2, 2.0, fc=ns.tint(col, 0.13), ec="none"))
    kx.text(59.0, yk2, "its 95% prediction interval", fontsize=BODY, va="center", color=INK)

    def mini(ax, m, xmax, show_y):
        c, s = fit[m]
        ax.axhline(0, color=ns.AXIS, lw=0.45, zorder=1)
        ax.axvline(5, color=ns.NEUTRAL2, lw=0.5, zorder=0)
        xx = np.linspace(5, xmax, 40)
        ctr = 100 * (c + s * xx)
        half = 100 * LW.Z95 * tm[m] * (xx - 5)
        ax.fill_between(xx, ctr - half, ctr + half, color=ns.tint(col, 0.13), lw=0, zorder=0)
        xf = np.linspace(3, 5, 20)
        ax.plot(xf, 100 * (c + s * xf), color=col, lw=0.9, zorder=3, solid_capstyle="round")
        ax.plot(xx, ctr, color=col, lw=0.7, ls=(0, (3.2, 1.8)), zorder=3)
        for n, v in sorted(dn[m].items()):
            x = np.log2(n)
            late = n > 32 and (m in LW.LATE_MODELS or (m == ARGON and n > 128))
            inside = n <= 32 or bool(g[(g.model == m) & (g.n == n)].iloc[0].inside)
            if inside:
                ax.plot([x], [100 * v], marker="o", ms=2.8, color=col, mec="white", mew=0.3, lw=0, zorder=5)
            else:
                ax.plot([x], [100 * v], marker="o", ms=2.8, mfc="white", mec=col, mew=0.8, lw=0, zorder=5)
            if late:
                ax.plot([x], [100 * v], marker="o", ms=4.8, mfc="none", mec=col, mew=0.4, lw=0, zorder=4)
        ax.set_xlim(2.75, xmax + 0.25)
        ax.set_ylim(-72, 16)
        ticks = [3, 5, 7] + ([10] if xmax == 10 else [])
        ax.set_xticks(ticks)
        ax.set_xticklabels([TICKLAB[k] for k in ticks])
        ax.set_yticks([-60, -40, -20, 0])
        ax.set_yticklabels([MINUS + "60", MINUS + "40", MINUS + "20", "0"] if show_y else [])
        ax.spines["left"].set_bounds(-60, 0)
        ax.spines["bottom"].set_bounds(3, xmax)
        ax.tick_params(length=2.0, pad=1.2)

    rows = [[(ARGON, 0, 10), ("Gemini 3.1 Flash-Lite", 2, 7), ("Gemini 2.5 Flash-Lite", 3, 7)],
            [("gpt-oss 20B", 0, 7), ("Gemini 3.6 Flash", 1, 7), ("Gemini 2.5 Flash", 2, 7), ("Llama 4 Maverick", 3, 7)]]
    ytop = y0 + keyh + 1.0
    for r, row in enumerate(rows):
        yr = ytop + r * (th + rh + xl + 1.6)
        for m, cidx, xmax in row:
            xa = x0 + ylab + cidx * (cw + gap)
            wa = per * (xmax - 3) + (0.0 if xmax == 7 else 0.0)
            L.text(xa, yr, SHORT[m], size=BODY, color=INK)
            mini(L.ax(xa, yr + th, wa, rh), m, xmax, show_y=(cidx == 0))
    L.text(x0 + ylab + 2 * (cw + gap), ytop + 2 * (th + rh + xl + 1.6) - 1.4, "Team size (drones)", size=BODY,
           color=INK, ha="center")
    ylab_ax = L.ax(x0, ytop + th, 3.0, 2 * rh + th + xl + 1.6)
    ylab_ax.axis("off")
    ylab_ax.text(0.5, 0.5, "Coordinator advantage (points)", rotation=90, fontsize=BODY, va="center", ha="center",
                 color=INK, transform=ylab_ax.transAxes)


def parity_multiples(ax, Dd):
    """v29 proposal for panel b, read with the small multiples of a: one colour; filled inside, open outside the
    model's own interval, ringed if run after the law; the two results outside their interval are named."""
    g = Dd["g"]
    A = Dd["A"]
    lo, hi = -70.0, 18.0
    col = VIOLET
    ax.plot([lo, hi], [lo, hi], color=INK3, lw=0.5, ls=(0, (2.5, 1.5)), zorder=1)
    ax.text(-52.0, -49.5, "observed = predicted", fontsize=BODY, color=INK2, ha="center", va="bottom", rotation=45,
            rotation_mode="anchor")
    for _, r in g.iterrows():
        p, o, hf = 100 * r.pred, 100 * r.obs, 100 * r.half
        ax.plot([p, p], [p - hf, min(p + hf, hi - 0.5)], color=col, lw=0.5, alpha=0.30, solid_capstyle="butt", zorder=2)
        if p + hf > hi:                       # the interval runs past the top: an arrowhead, as in v14
            ax.plot([p], [hi - 1.2], marker="^", ms=2.4, color=col, alpha=0.6, mew=0, lw=0, zorder=2)
        if r.inside:
            ax.plot([p], [o], marker="o", ms=2.8, color=col, mec="white", mew=0.3, lw=0, zorder=5)
        else:
            ax.plot([p], [o], marker="o", ms=2.8, mfc="white", mec=col, mew=0.8, lw=0, zorder=5)
            ax.annotate(f"{SHORT[r.model]}, {int(r.n)}", xy=(p, o), xytext=(4, -1), textcoords="offset points",
                        fontsize=BODY, color=INK, va="center", ha="left")
        if r.model in LW.LATE_MODELS or (r.model == ARGON and r.n > 128):
            ax.plot([p], [o], marker="o", ms=4.8, mfc="none", mec=col, mew=0.4, lw=0, zorder=4)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ticks = [-60, -40, -20, 0]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([MINUS + str(-k) if k else "0" for k in ticks])
    ax.set_yticklabels([MINUS + str(-k) if k else "0" for k in ticks])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Predicted advantage (points)", labelpad=1.5)
    ax.set_ylabel("Observed advantage (points)", labelpad=1.5)
    ax.text(hi - 1.0, lo + 3.0, f"{A['k_in']} of {A['n']} inside\ntheir interval", fontsize=BODY, va="bottom",
            ha="right", color=INK, linespacing=1.1, bbox=dict(fc="white", ec="none", pad=0.6), zorder=6)
    ia = ax.inset_axes([0.42, 0.60, 0.22, 0.27] if NO_BAND else [0.29, 0.60, 0.42, 0.27])
    ia.patch.set_alpha(0.0)
    vals = [(A["cand"][name], (PLAIN.get(key, short) if NO_BAND else short), key == "loglin") for name, key, short in LW.CANDS]
    ys = np.arange(len(vals))[::-1]
    for y, (v, short, hero) in zip(ys, vals):
        ia.barh(y, 100 * v, height=0.62, color=VIOLET if hero else ns.COOLGREY, lw=0)
        ia.text(-1.0, y, short, fontsize=BODY, va="center", ha="right", color=INK)
        ia.text(100 * v + 1.2, y, f"{100 * v:.1f}", fontsize=BODY, va="center", ha="left", color=INK)
    ia.set_xlim(0, 80)
    ia.set_ylim(-0.6, len(vals) - 0.4)
    ia.set_xticks([])
    ia.set_yticks([])
    for sp in ia.spines.values():
        sp.set_visible(False)
    ia.plot([0, 0], [-0.6, len(vals) - 0.4], color=ns.AXIS, lw=0.5)
    ax.text(0.03, 0.99, "Mean absolute error of\nsix laws (points)", transform=ax.transAxes, fontsize=BODY, va="top",
            ha="left", color=INK2, linespacing=1.1)


# ============================================================================= b: parity with the error strip
def parity(ax, Dd):
    g = Dd["g"]
    A = Dd["A"]
    lo, hi = -70.0, 18.0
    ax.plot([lo, hi], [lo, hi], color=INK3, lw=0.5, ls=(0, (2.5, 1.5)), zorder=1)
    for _, r in g.iterrows():
        c, mk = LW.MSTY[r.model]
        p, o, h = 100 * r.pred, 100 * r.obs, 100 * r.half
        top = min(p + h, hi - 0.5)
        ax.plot([p, p], [p - h, top], color=c, lw=0.5 if V14 else 0.6, alpha=0.28, solid_capstyle="butt", zorder=2)
        if p + h > hi:
            ax.plot([p], [hi - 1.2], marker="^", ms=2.4, color=c, alpha=0.6, mew=0, lw=0, zorder=2)
    for _, r in g.iterrows():
        c, mk = LW.MSTY[r.model]
        p, o = 100 * r.pred, 100 * r.obs
        ms = (4.6 if mk == "*" else 2.9) if V14 else (5.2 if mk == "*" else 3.2)
        if r.inside:
            ax.plot([p], [o], marker=mk, ms=ms, color=c, mec="white", mew=0.35, lw=0, zorder=5)
        else:
            ax.plot([p], [o], marker=mk, ms=ms, mfc="white", mec=c, mew=0.9, lw=0, zorder=5)
        if r.model in LW.LATE_MODELS or (r.model == ARGON and r.n > 128):
            ax.plot([p], [o], marker="o", ms=ms + (1.7 if V14 else 2.2), mfc="none", mec=c, mew=0.4 if V14 else 0.45,
                    lw=0, zorder=4)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ticks = [-60, -40, -20, 0]
    for f in (ax.set_xticks, ax.set_yticks):
        f(ticks)
    ax.set_xticklabels([MINUS + str(-t) if t else "0" for t in ticks])
    ax.set_yticklabels([MINUS + str(-t) if t else "0" for t in ticks])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Predicted advantage (points)", labelpad=1.5)
    ax.set_ylabel("Observed advantage (points)", labelpad=1.5)
    n_in = A["k_in"]
    if ns.NMI and not NO_BAND:
        ax.text(hi - 1.0, lo + 3.0, f"{n_in} of {A['n']} inside\nthe interval", fontsize=BODY, va="bottom", ha="right",
                color=INK, linespacing=1.1, bbox=dict(fc="white", ec="none", pad=0.6), zorder=6)
    elif not ns.NMI:
        ax.text(hi - 1.0, lo + 3.0, f"{n_in} of {A['n']} inside\nthe interval", fontsize=BODY, va="bottom", ha="right",
                color=INK, fontweight="bold", linespacing=1.1, bbox=dict(fc="white", ec="none", pad=0.6), zorder=6)
    # six laws' mean absolute errors, in the empty lower right
    ia = ax.inset_axes([0.42, 0.60, 0.22, 0.27] if NO_BAND else [0.29, 0.60, 0.42, 0.27])
    ia.patch.set_alpha(0.0)
    vals = [(A["cand"][name], (PLAIN.get(key, short) if NO_BAND else short), key == "loglin") for name, key, short in LW.CANDS]
    ys = np.arange(len(vals))[::-1]
    for y, (v, short, hero) in zip(ys, vals):
        ia.barh(y, 100 * v, height=0.62 if V14 else 0.66, color=VIOLET if hero else (ns.COOLGREY if V14 else "#bdbdbd"),
                lw=0)
        ia.text(-1.0, y, short, fontsize=BODY, va="center", ha="right", color=INK,
                fontweight="bold" if hero and not ns.NMI else "normal")
        ia.text(100 * v + 1.2, y, f"{100 * v:.1f}", fontsize=BODY, va="center", ha="left", color=INK)
    ia.set_xlim(0, 80)
    ia.set_ylim(-0.6, len(vals) - 0.4)
    ia.set_xticks([])
    ia.set_yticks([])
    for sp in ia.spines.values():
        sp.set_visible(False)
    ia.plot([0, 0], [-0.6, len(vals) - 0.4], color=ns.AXIS if V14 else INK, lw=0.5)
    ax.text(0.03, 0.99, ("Prediction error, 17 larger\nteams (mean, points)" if NO_BAND else "Error of six laws\n(mean, points)"), transform=ax.transAxes, fontsize=BODY, va="top",
            ha="left", color=INK2, linespacing=1.1)


def parity_v51(L, x0, y0, side, Dd):
    """v51 (round 12, unit F-5): the panel of predicted against observed advantage, same values. The comparison of the
    six forms stood inside the plot, on the intervals; it is now a column of bars at the right of the plot. Seven of the
    17 points lie within a few points of zero, so an inset in the freed corner shows that region enlarged (points only;
    their intervals are in the main plot). Markers are larger, the diagonal is named, and nothing is cut off below."""
    g, A = Dd["g"], Dd["A"]
    ax = L.ax(x0, y0, side, side)
    lo, hi = -70.0, 18.0
    ax.plot([lo, hi], [lo, hi], color=INK3, lw=0.5, ls=(0, (2.5, 1.5)), zorder=1)
    for _, r in g.iterrows():
        c, mk = LW.MSTY[r.model]
        p, h = 100 * r.pred, 100 * r.half
        ax.plot([p, p], [max(p - h, lo), min(p + h, hi - 0.5)], color=c, lw=0.5, alpha=0.28, solid_capstyle="butt",
                zorder=2)
        if p + h > hi:
            ax.plot([p], [hi - 1.2], marker="^", ms=2.4, color=c, alpha=0.6, mew=0, lw=0, zorder=2)
        assert p - h > lo, (r.model, r.n)

    def points(a, scale):
        for _, r in g.iterrows():
            c, mk = LW.MSTY[r.model]
            p, o = 100 * r.pred, 100 * r.obs
            ms = (5.0 if mk == "*" else 3.2) * scale
            z = 7 if r.model == ARGON else 5
            if r.inside:
                a.plot([p], [o], marker=mk, ms=ms, color=c, mec="white", mew=0.35, lw=0, zorder=z)
            else:
                a.plot([p], [o], marker=mk, ms=ms, mfc="white", mec=c, mew=0.9, lw=0, zorder=z)
            if r.model in LW.LATE_MODELS or (r.model == ARGON and r.n > 128):
                a.plot([p], [o], marker="o", ms=ms + 1.8, mfc="none", mec=c, mew=0.4, lw=0, zorder=z - 1)
    points(ax, 1.0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ticks = [-60, -40, -20, 0]
    for f in (ax.set_xticks, ax.set_yticks):
        f(ticks)
    ax.set_xticklabels([MINUS + str(-t) if t else "0" for t in ticks])
    ax.set_yticklabels([MINUS + str(-t) if t else "0" for t in ticks])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Predicted advantage (points)", labelpad=1.5)
    ax.set_ylabel("Observed advantage (points)", labelpad=1.5)
    ax.text(hi - 1.0, lo + 1.6, "dashed: predicted = observed", fontsize=BODY, va="bottom", ha="right", color=INK2)
    # the crowded region near zero, enlarged in the corner that the intervals leave free
    zx, zy = (-9.5, 4.5), (-1.5, 7.5)
    near = g[(100 * g.pred > zx[0]) & (100 * g.pred < zx[1]) & (100 * g.obs > zy[0]) & (100 * g.obs < zy[1])]
    assert len(near) == 7, len(near)
    iw = 0.435                                 # ends left of the intervals at -22 and -20 points, which reach up to zero
    ia = ax.inset_axes([0.085, 0.655, iw, iw * (zy[1] - zy[0]) / (zx[1] - zx[0])])
    ix0, ix1, iy0 = lo + 0.085 * (hi - lo), lo + (0.085 + iw) * (hi - lo), lo + 0.655 * (hi - lo)
    for _, r in g.iterrows():                  # the inset hides no interval and no point
        if ix0 - 1.0 < 100 * r.pred < ix1 + 1.0:
            assert 100 * (r.pred + r.half) < iy0 - 1.0 and 100 * r.obs < iy0 - 1.0, (r.model, r.n)
    ia.plot([zx[0], zx[1]], [zx[0], zx[1]], color=INK3, lw=0.5, ls=(0, (2.5, 1.5)), zorder=1)
    ia.axhline(0, color=ns.NEUTRAL2, lw=0.4, zorder=0)
    points(ia, 1.15)
    ia.set_xlim(*zx)
    ia.set_ylim(*zy)
    ia.set_xticks([-8, -4, 0, 4])
    ia.set_xticklabels([MINUS + "8", MINUS + "4", "0", "4"])
    ia.set_yticks([0, 4])
    ia.tick_params(length=1.5, pad=1.0, labelsize=BODY)
    for sp in ia.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.4)
        sp.set_color(INK3)
    ia.set_title("near zero, enlarged", fontsize=BODY, color=INK2, pad=1.5, loc="left", fontweight="normal")
    ax.plot([zx[0], zx[1], zx[1], zx[0], zx[0]], [zy[0], zy[0], zy[1], zy[1], zy[0]], color=INK3, lw=0.4, zorder=3)
    # the six forms' mean absolute errors: bars beside the plot
    bw = W - (x0 + side + 3.0) - 0.4
    bx = L.ax(x0 + side + 3.0, y0, bw, side)
    bx.set_xlim(0, bw)
    bx.set_ylim(side, 0)
    bx.axis("off")
    bx.text(0, 0.4, "Mean error on the\n17 larger teams (points)", fontsize=BODY, va="top", ha="left", color=INK2,
            linespacing=1.1)
    vals = [(100 * A["cand"][name], PLAIN.get(key, short), key == "loglin") for name, key, short in LW.CANDS]
    assert len(vals) == 6
    top, pitch, full = 7.6, (side - 7.6) / 6, bw - 6.5
    vmax = max(v for v, _, _ in vals)
    for k, (v, lab, hero) in enumerate(vals):
        yy = top + k * pitch
        bx.text(0, yy, lab, fontsize=BODY, va="top", ha="left", color=INK)
        bx.add_patch(Rectangle((0, yy + 2.75), full * v / vmax, 1.5, fc=VIOLET if hero else ns.COOLGREY, lw=0))
        bx.text(full * v / vmax + 0.8, yy + 3.5, f"{v:.1f}", fontsize=BODY, va="center", ha="left", color=INK)
    return vals


# ============================================================================= c: breakpoints
def breakpoints_nmi(ax, Dd):
    """NMI drawing of panel c: one row per model, ordered by the size at which its coordinator fell behind. Two
    comparators only (the two the text cites); a model whose coordinator was behind at every size, or ahead at every
    size, gets a line of text in its row instead of a marker in a side column. The planner-tool coordinator, which
    never fell behind, is left to panel e. Same stored values as the Nature Communications panel."""
    D = Dd["CE"]
    BP = [("raw-report coordinator vs best decentralized design", "o", True, -0.17),
          ("raw-report coordinator vs threshold drones (same model)", "^", False, 0.17)]
    rows = ["gpt-oss 20B", "Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "Gemini 4 Argon"]
    ymap = {m: i for i, m in enumerate(rows)}
    LO, HI = 8.0, 128.0
    for comp, mk, filled, dy in BP:
        for m in rows[1:3]:
            r = D["bp"][(comp, m)]
            c = ns.MODEL_RAMP[m]
            y = ymap[m] + dy
            x = r["x"][1]
            lo = LO if r["lo"][0] == "below" else r["lo"][1]
            hi = r["hi"][1]
            ax.plot([lo, hi], [y, y], color=c, lw=0.8, solid_capstyle="butt", zorder=3)
            ax.plot([x], [y], marker=mk, ms=3.6, color=c, mfc=c if filled else "white", mec=c, mew=0.8, lw=0, zorder=4)
            ax.text(hi * 1.07, y, f"{x:.1f}", fontsize=BODY, va="center", ha="left", color=INK)
    ax.text(LO * 1.04, ymap["gpt-oss 20B"], "behind at every size tested", fontsize=BODY, va="center", ha="left",
            color=INK2)
    ax.text(HI / 1.04, ymap[ARGON], "ahead at every size tested", fontsize=BODY, va="center", ha="right",
            color=INK2)
    for yy in (() if V14 else (0.5, 1.5, 2.5)):
        ax.axhline(yy, color=ns.RULE, lw=0.4, zorder=0)
    if V14:      # the two rows that carry a sentence get a quiet band; the others a hairline at each team size
        for yy in (ymap["gpt-oss 20B"], ymap[ARGON]):
            ax.axhspan(yy - 0.4, yy + 0.4, color=ns.NEUTRAL, lw=0, zorder=0)
        for n in SIZES:
            ax.plot([n, n], [0.62, 2.38], color=ns.NEUTRAL2, lw=0.4, zorder=0)
    # key inside the panel, in the free upper right
    for k, (mk, filled, lab) in enumerate((("o", True, "against the best decentralized design"),
                                           ("^", False, "against response-threshold drones"))):
        yk = (-0.92 if V14 else -0.62) + 0.26 * k
        ax.plot([34.0], [yk], marker=mk, ms=3.4, color=VIOLET, mfc=VIOLET if filled else "white", mec=VIOLET, mew=0.8,
                lw=0, zorder=4, clip_on=False)
        ax.text(37.5, yk, lab, fontsize=BODY, va="center", ha="left", color=INK, clip_on=False)
    ax.set_xscale("log", base=2)
    ax.set_xlim(LO / 1.09, HI)
    ax.spines["bottom"].set_bounds(LO, HI)
    ax.set_xticks(SIZES)
    ax.set_xticklabels([str(n) for n in SIZES])
    ax.minorticks_off()
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r.replace(" Flash-Lite", "\nFlash-Lite") if "Flash-Lite" in r else r for r in rows])
    ax.tick_params(axis="y", length=0, pad=2)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Team size from which the coordinator stayed behind (drones)")


def breakpoints(ax, Dd):
    D = Dd["CE"]
    LEFT, RIGHT = 5.2, 196.0
    BP = [("raw-report coordinator vs best decentralized design", "o", True, -0.27),
          ("raw-report coordinator vs threshold drones (same model)", "^", False, 0.0),
          ("tool-using coordinator vs best decentralized design", "P", True, 0.27)]
    rows = ["Gemini 4 Argon", "Gemini 3.1 Flash-Lite", "Gemini 2.5 Flash-Lite", "gpt-oss 20B"]
    ymap = {m: i for i, m in enumerate(rows)}

    def pos(v):
        return RIGHT if v[0] == "beyond" else LEFT if v[0] == "below" else v[1]
    for comp, mk, filled, dy in BP:
        for m in rows:
            key = (comp, m)
            if m == ARGON and "threshold" in comp:
                key = ("raw-report coordinator vs its own model's threshold drones (32 and 128 drones, seeds 0-1)", m)
            r = D["bp"].get(key)
            if r is None or r["x"][0] == "na":
                continue
            c = TOOL if comp.startswith("tool") else ns.MODEL_RAMP[m]
            y = ymap[m] + dy
            x, lo, hi = pos(r["x"]), pos(r["lo"]), pos(r["hi"])
            ax.plot([lo, hi], [y, y], color=c, lw=0.9, solid_capstyle="butt", zorder=3)
            ax.plot([x], [y], marker=mk, ms=3.9 if mk == "P" else 3.3, color=c, mfc=c if filled else "white", mec=c,
                    mew=0.8, lw=0, zorder=4)
            if r["x"][0] == "in":
                ax.text(x * 1.08, y - 0.17, f"{r['x'][1]:.1f}", fontsize=BODY, va="bottom", ha="left", color=INK)
    for yy in (0.5, 1.5, 2.5):
        ax.axhline(yy, color=ns.RULE, lw=0.4, zorder=0)
    ax.axvspan(4.0, 6.6, color=ns.TINT["neutral"], lw=0, zorder=0)
    ax.axvspan(152, 300, color=ns.TINT["neutral"], lw=0, zorder=0)
    ax.set_xscale("log", base=2)
    ax.set_xlim(4.0, 300)
    ax.set_xticks([LEFT] + SIZES + [RIGHT])
    ax.set_xticklabels(["behind\nat 8"] + [str(n) for n in SIZES] + ["not\nbehind"])
    ax.minorticks_off()
    ax.set_ylim(len(rows) - 0.45, -0.7)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r.replace(" Flash-Lite", "\nFlash-Lite") if "Flash-Lite" in r else r for r in rows])
    for lab, m in zip(ax.get_yticklabels(), rows):
        lab.set_color(INK)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Team size from which the coordinator stays behind")


# ============================================================================= c (NMI): options x decision pace
OC_HEAD = "## v45 S2: options x cadence factorial (pre-registered)"
OC_ARMS = [("F2", "all options", "every 2nd step"), ("F1", "all options", "every step"),
           ("D2", "own district", "every 2nd step"), ("D1", "own district", "every step")]


def options_cadence():
    """Stored values of the registered two-by-two control (experiments/RESULTS_NC.md, section OC_HEAD): fraction
    rescued by team size for the four coordinator arms and for response-threshold drones (mean of the two worlds), the
    loss per doubling of each arm against those drones with its 95% interval, and the shares of the loss removed."""
    S = FS.section(RES.read_text(), OC_HEAD)
    dec = FS.sub(S, "### Registered decomposition")
    slope, share = {}, {}
    for r in FS.rows(dec):
        m = re.match(rf"b_(F2|F1|D2|D1) ", r[0])
        v = re.match(rf"({FS.NUM}) \[({FS.NUM}), ({FS.NUM})\]", r[1]) if len(r) == 2 else None
        if m and v:
            slope[m.group(1)] = tuple(-100 * float(x) for x in v.groups())        # loss per doubling, points
        s = re.match(r"(-?\d+)% \[(-?\d+)%, (-?\d+)%\]", r[1]) if len(r) == 2 else None
        if s and r[0].startswith("share"):
            share["options" if "menu" in r[0] else "pace"] = tuple(int(x) for x in s.groups())
    assert set(slope) == {"F2", "F1", "D2", "D1"} and set(share) == {"options", "pace"}, (slope, share)
    desc = S[S.index("Fraction rescued, mean over models and seeds:"):S.index("Fraction rescued by model")]
    cur = {}
    for r in FS.rows(desc):
        if len(r) == 7 and r[0] in ("simple", "complex"):
            cur.setdefault(r[1].split()[0], []).append([float(x) for x in r[2:]])
    assert set(cur) == {"F2", "F1", "D2", "D1", "T"} and all(len(v) == 2 for v in cur.values()), cur.keys()
    curves = {k: [100 * (a + b) / 2 for a, b in zip(*v)] for k, v in cur.items()}  # mean of the two worlds
    return dict(slope=slope, share=share, curves=curves)


def options_panel(axl, axb, O):
    """Left: victims rescued by team size, four coordinator arms and response-threshold drones. Right: each arm's
    loss per doubling against those drones (bars, 95% intervals). Colour marks the options (all, or the drone's own
    district); an open mark and a dashed line mark a decision at every time step. The bars label the arms."""
    DARK, LIGHT = VIOLET, ns.tint(VIOLET, 0.52)
    sty = {"F2": (DARK, "-", True), "F1": (DARK, (0, (3, 1.6)), False), "D2": (LIGHT, "-", True), "D1": (LIGHT, (0, (3, 1.6)), False)}
    axl.plot(SIZES, O["curves"]["T"], color=TEAL, lw=0.9, zorder=3)
    axl.plot(SIZES, O["curves"]["T"], lw=0, marker="^", ms=2.9, color=TEAL, mec="white", mew=0.4, zorder=4)
    # v82 (round 39, a colleague: a and b need to be clearer): the left chart keeps the coordinator's usual pace (every
    # second time step) for its two option sets, named at the line ends; the bars on the right compare the paces
    left = {k: v for k, v in sty.items() if k in ("F2", "D2")} if V50 else sty
    for k, (c, ls, filled) in left.items():
        axl.plot(SIZES, O["curves"][k], color=c, lw=1.0, ls=ls, zorder=5)
        axl.plot(SIZES, O["curves"][k], lw=0, marker="o", ms=3.0, color=c, mfc=c if filled else "white", mec=c, mew=0.8, zorder=6)
    ns.log2_axis(axl, SIZES, lim=(6.6, 150))
    axl.set_ylim(28, 97)
    axl.set_yticks([30, 50, 70, 90])
    axl.set_xlabel("Team size (drones)")
    axl.set_ylabel("Victims rescued (%)")
    axl.text(128, O["curves"]["T"][-1] + 5.0, "response-threshold\ndrones", fontsize=BODY, color=INK, ha="right", va="bottom", linespacing=1.05)
    # the two pairs of coordinator curves are named at their ends; the mark of the decision pace is keyed below them
    if V50:
        for lab, k in (("coordinator,\nall districts'\noptions", "F2"), ("coordinator,\nown district's\noptions", "D2")):
            axl.text(160, O["curves"][k][-1], lab, fontsize=BODY, color=INK, ha="left", va="center", linespacing=1.0,
                     clip_on=False)
    for lab, ks in ((() if V50 else (("all\noptions", ("F2", "F1")), ("own\ndistrict", ("D2", "D1"))))):
        axl.text(160, np.mean([O["curves"][k][-1] for k in ks]), lab, fontsize=BODY, color=INK, ha="left", va="center", linespacing=1.05, clip_on=False)
    for i, (lab, filled, ls) in enumerate(() if V50 else (("every 2nd step", True, "-"), ("every step", False, (0, (3, 1.6))))):
        yk = 39.5 - 6.0 * i
        axl.plot([8.6, 12.4], [yk, yk], color=INK2, lw=0.9, ls=ls, zorder=3)
        axl.plot([10.3], [yk], lw=0, marker="o", ms=3.0, color=INK2, mfc=INK2 if filled else "white", mec=INK2, mew=0.8, zorder=4)
        axl.text(13.6, yk, lab, fontsize=BODY, color=INK, ha="left", va="center")
    # bars: the arms in the order of the two-by-two design
    xs = {"F2": 0.0, "F1": 1.08, "D2": 2.62, "D1": 3.7}
    for k, (c, ls, filled) in sty.items():
        v, a, b = O["slope"][k]
        lo, hi = min(a, b), max(a, b)
        axb.bar([xs[k]], [v], width=0.78, color=c if filled else "white", edgecolor=c, linewidth=0.9, zorder=3,
                hatch=None if filled else "////")
        axb.plot([xs[k], xs[k]], [lo, hi], color=INK, lw=0.7, zorder=5)
        axb.text(xs[k] + 0.07, hi + 0.35, f"{v:.1f}", fontsize=BODY, ha="center", va="bottom", color=INK)
    axb.set_xlim(-0.75, 4.45)
    axb.set_ylim(0, 17.5)
    axb.set_yticks([0, 5, 10, 15])
    axb.set_xticks([xs[k] for k in ("F2", "F1", "D2", "D1")])
    axb.set_xticklabels(["every\n2nd\nstep", "every\nstep", "every\n2nd\nstep", "every\nstep"], linespacing=1.0)
    axb.tick_params(axis="x", length=0, pad=1.5)
    axb.set_ylabel("Loss per doubling (points)")
    for x0, x1, lab in (((-0.45, 1.53, "all districts'\noptions"), (2.17, 4.15, "own district's\noptions")) if V50 else
                        ((-0.45, 1.53, "all options"), (2.17, 4.15, "own-district\noptions"))):
        axb.plot([x0, x1], [-6.6, -6.6], color=INK3, lw=0.5, clip_on=False)
        axb.text((x0 + x1) / 2, -7.2, lab, fontsize=BODY, ha="center", va="top", color=INK, clip_on=False, linespacing=1.05)
    so, sp = O["share"]["options"], O["share"]["pace"]
    axb.text(4.42, 17.6, f"own-district\noptions removed\n{so[0]}% of the loss;\nevery step, {sp[0]}%", fontsize=BODY, ha="right",
             va="top", color=INK2, linespacing=1.08)


# ============================================================================= f (NMI): more calls did not help
BUDGET = ROOT / "experiments/nc/v59/cost_performance.csv"


def budget_data():
    """The budget-matched study with 128 drones (stored values; experiments/nc/v59/cost_performance.csv, panel b of
    Supplementary Fig. 24): victims rescued and model calls per episode of five designs, mean of the three smaller
    models, both worlds and four new seeds. The gaps printed in the Results are checked here."""
    import csv
    rows = [r for r in csv.DictReader(BUDGET.open()) if r["panel"] == "b"]
    pick = {"hierarchy": "as\nusual", "centre-batched": "drones'\ntoken\nbudget", "centre-batched1-e1": "drones'\nnumber\nof calls",
            "threshold2-v2": "Response-\nthreshold\ndrones", "mosaic-11101-con-f10": "NatureSwarm" if V50 else "Neighbour-\nonly\nNatureSwarm"}
    out = {r["arm"]: (pick[r["arm"]], float(r["rescued"]), float(r["calls"])) for r in rows if r["arm"] in pick}
    T = out["threshold2-v2"][1]
    assert round(T - out["centre-batched"][1], 1) == 36.6 and round(T - out["centre-batched1-e1"][1], 1) == 41.8, out
    return [out[k] for k in ("hierarchy", "centre-batched", "centre-batched1-e1", "threshold2-v2", "mosaic-11101-con-f10")]


def budget_panel(ax, rows):
    cols = [VIOLET, ns.tint(VIOLET, 0.55), ns.tint(VIOLET, 0.30), TEAL, ns.COL["Mosaic, neighbour-only"]]
    for i, ((lab, v, calls), c) in enumerate(zip(rows, cols)):
        ax.bar([i], [v], width=0.68, color=c, edgecolor=VIOLET if i < 3 else c, linewidth=0.6, zorder=3)
        ax.text(i, v + 2.0, f"{v:.0f}%", fontsize=BODY, ha="center", va="bottom", color=INK)
        ax.text(i, 4.0, f"{calls:,.0f}", fontsize=BODY, ha="center", va="bottom", color="white" if i in (0, 3, 4) else INK)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylim(0, 97)
    ax.set_yticks([0, 25, 50, 75])
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], linespacing=1.0)
    ax.tick_params(axis="x", length=0, pad=2.0)
    ax.set_ylabel("Victims rescued (%)")
    ax.text(-0.6, 91.0, "numbers in bars: model calls per episode", fontsize=BODY, ha="left", va="center", color=INK2)
    ax.plot([-0.34, 2.34], [-31.5, -31.5], color=INK3, lw=0.5, clip_on=False)      # the three coordinator bars
    ax.text(1.0, -33.0, "coordinator", fontsize=BODY, ha="center", va="top", color=INK, clip_on=False)


# ============================================================================= d: padding
def padding(ax, D):
    c = VIOLET
    xs, ys = D["real"][0], [100 * v for v in D["real"][1]]
    ax.plot(xs, ys, color=c, lw=1.1 if ns.NMI else 1.4, zorder=4)
    ax.plot(xs, ys, lw=0, marker="o", ms=3.3 if ns.NMI else 3.8, color=c, mec="white", mew=0.4, zorder=5)
    for n, x, y in zip(SIZES, xs, ys):
        ax.annotate(f"{n}", (x, y), xytext=(-3.5, -3.5), textcoords="offset points",
                    ha="right", va="top", fontsize=BODY, color=INK2)
    PADC = "#4d4d4d"
    for typ, filled, ls in (("foreign", True, "-"), ("neutral", False, (0, (2.2, 1.3)))):
        px, py = D["pad"][typ]
        ax.plot(px, [100 * v for v in py], color=PADC, lw=0.8 if ns.NMI else 1.0, ls=ls, zorder=3)
        for k, (x, y) in enumerate(zip(px[1:], py[1:])):
            last = V50 and k == len(px) - 2        # v51: at the longest prompt the two marks coincided
            ax.plot([x * ((0.955 if filled else 1.047) if last else 1.0)], [100 * y], lw=0, marker="v",
                    ms=3.2 if ns.NMI else 3.8, color=PADC, mfc=PADC if filled else "white", mec=PADC, mew=0.8, zorder=4)
    xe = xs[-1]
    yr, yp = ys[-1], 100 * D["pad"]["foreign"][1][-1]
    ax.annotate("", (xe * 1.62, yr), (xe * 1.62, yp), arrowprops=dict(arrowstyle="<|-|>", color=INK2, lw=0.6,
                                                                        mutation_scale=5, shrinkA=0, shrinkB=0))
    for yy in (yr, yp):
        ax.plot([xe * 1.08, xe * 1.62], [yy, yy], color=INK3, lw=0.4, ls=(0, (1.5, 1.2)), zorder=1)
    ax.text(xe * 1.74, (yr + yp) / 2, sgn(yr - yp) + "\npoints", fontsize=BODY, va="center", ha="left",
            color=INK if ns.NMI else VIOLET, fontweight=EMPH)
    ax.text(xe, yp + 2.6, f"{yp:.1f}%", fontsize=BODY, va="bottom", ha="center", color=INK, fontweight=EMPH)
    ax.text(xe * 1.12, yr - 1.5, f"{yr:.1f}%", fontsize=BODY, va="top", ha="left", color=INK if ns.NMI else VIOLET,
            fontweight=EMPH)
    t = dict(fontsize=BODY, linespacing=1.12, color=INK)
    if V50:      # v82 (round 39): a two-line key at the top, each sample with its line and mark
        for yy, filled, ls, lab in ((95.0, False, (0, (2.2, 1.3)), "8 drones, prompt padded with unrelated text"),
                                    (90.2, True, "-", "8 drones, prompt padded with other districts' reports")):
            ax.plot([1000, 1500], [yy, yy], color=PADC, lw=0.8, ls=ls, zorder=3)
            ax.plot([1225], [yy], lw=0, marker="v", ms=3.2, color=PADC, mfc=PADC if filled else "white", mec=PADC,
                    mew=0.8, zorder=4)
            ax.text(1650, yy, lab, ha="left", va="center", fontsize=BODY, color=INK)
    else:
        ax.text(1000, 95.5, "8 drones, padded with unrelated text", ha="left", va="top", **t)
        ax.text(4700, 72.0, "8 drones, padded with\nother districts' reports" if ns.NMI else "8 drones, padded\nwith foreign reports", ha="left", va="top", **t)
    if V14:
        ax.text(4300, 41.0, "Real teams of\n8 to 128 drones", ha="right", va="center", color=VIOLET if V50 else INK, fontsize=BODY,
                linespacing=1.12)      # v16: under the line, clear of the size labels (it sat on the label of 64)
    else:
        ax.text(760, 47, "Real teams of\n8 to 128 drones", ha="left", va="top", color=VIOLET,
                fontweight=EMPH, fontsize=BODY, linespacing=1.12)
    ax.set_xscale("log", base=2)
    tk = [1000, 2000, 4000, 8000, 16000]
    ax.set_xticks(tk)
    ax.set_xticklabels([ns.kfmt(v) for v in tk])
    ax.minorticks_off()
    ax.set_xlim(700, 40000)
    ax.set_ylim(28, 97)
    ax.set_yticks([30, 50, 70, 90])
    ax.set_xlabel("Prompt tokens per call of the coordinator")
    ax.set_ylabel("Victims rescued (%)")
    ax.spines["bottom"].set_bounds(700, 20000)


# ============================================================================= e: planner tool
PL = [("raw-report coordinator", "Coordinator", VIOLET, "o", "-", True, 1.0),
      ("state-table coordinator", "State table", "#7d7d7d", "o", (0, (3, 1.6)), False, 0.9),
      ("sharded coordinator", "Per district", "#7d7d7d", "s", (0, (1, 1.2)), False, 0.9),
      ("threshold drones", "Response-threshold drones", TEAL, "^", "-", True, 1.0),
      ("tool-using coordinator", "Planner tool", TOOL, "P", "-", True, 1.9),
      ("greedy planner", "Greedy planner (no model)", GREEDY, "X", (0, (3, 1.6)), True, 0.9)]


def planner(ax, D):
    ends = []
    for key, lab, c, mk, ls, filled, lw in PL:
        if ns.NMI and key == "sharded coordinator":      # v26: the per-district coordinators are left to the SI
            continue
        if V50 and key == "state-table coordinator":     # v51: the open circle on a dashed line is the matched control
            mk = "s"                                     # of Fig. 3f and of panel a; the state table has its own mark
        v = [100 * x for x in D["both"][key]]
        tool = key == "tool-using coordinator"
        ax.plot(SIZES, v, color=c, lw=(1.3 if tool else 0.8) if ns.NMI else lw, ls=ls, zorder=4 if tool else 3)
        ax.plot(SIZES, v, lw=0, marker=mk, ms=(3.6 if mk == "P" else 2.8) if ns.NMI else 4.4 if mk == "P" else 3.2, color=c, mfc=c if filled else "white", mec=c,
                mew=0.7, zorder=5 if tool else 4)
        ends.append((v[-1], lab, c, tool))
    ns.log2_axis(ax, SIZES, lim=(6.6, 150))
    ax.set_ylim(28, 97)
    ax.set_yticks([30, 50, 70, 90])
    ys = ns.spread([e[0] for e in ends], 5.0, hi=96)
    XA = 150
    if V14:
        ns.end_labels(ax, 160, [(e[0], e[1]) for e in ends], 232, 5.6, lo=30, hi=96, size=BODY, stub=200)
    for (y, lab, c, tool), yl in (() if V14 else zip(ends, ys)):
        ns.label(ax, (128 * 1.05, y), "", xytext=(228, yl), size=BODY)
        ax.text(238, yl, lab, fontsize=BODY, va="center", ha="left", color=c if (tool or lab == "Coordinator") else INK,
                fontweight="bold" if (tool or lab == "Coordinator") and not ns.NMI else "normal", clip_on=False)
    tu = 100 * D["both"]["tool-using coordinator"][-1]
    st_ = 100 * D["both"]["state-table coordinator"][-1]
    ax.plot([128 * 1.03, XA], [st_, st_], color=TOOL, lw=0.4, zorder=2)
    ax.plot([128 * 1.03, XA], [tu, tu], color=TOOL, lw=0.4, zorder=2)
    ax.annotate("", (XA, tu - 1.0), (XA, st_ + 0.4), arrowprops=dict(arrowstyle="-|>", color=TOOL, lw=0.6,
                                                                     ls=(0, (2.5, 1.5)), mutation_scale=6,
                                                                     shrinkA=0, shrinkB=0), zorder=2)
    if V50:      # v51 (round 12): the arrow could be read as a gain over the coordinator's line
        ax.text(XA * 1.06, 62.0, sgn(100 * D["E1"][0]) + " points:\nplanner tool minus\nstate table", fontsize=BODY,
                ha="left", va="center", color=INK, linespacing=1.1, clip_on=False)
    else:
        ax.text(XA * 1.06, 58.0 if not V14 else 57.5, sgn(100 * D["E1"][0]) + (" points" if V14 else " over\nstate table"),
                fontsize=BODY, ha="left", va="center", color=INK if V14 else TOOL, fontweight=EMPH, clip_on=False)
    ax.set_xlabel("Team size (drones)")
    ax.set_ylabel("Victims rescued (%)")


# ============================================================================= f: coupling
def coupling(ax, Dd):
    D = Dd["WH"]
    CS = WH.CS
    ax.axhline(0, color=INK2, lw=0.6, zorder=1)
    lines = [("best local design minus raw-report coordinator", "Coordinator", VIOLET, "o", "-", True),
             ("best local design minus state-table coordinator", "State table", "#7d7d7d", "o", (0, (3, 1.6)), False),
             ("best local design minus greedy planner", "Greedy planner", GREEDY, "X", (0, (3, 1.6)), True)]
    ends = []
    seg = {}
    for key, lab, c, mk, ls, filled in lines:
        v = D["adv"][key]
        ys = [-100 * x[0] for x in v]
        ax.fill_between(CS, [-100 * x[2] for x in v], [-100 * x[1] for x in v], color=c, alpha=0.12, lw=0, zorder=2)
        ax.plot(CS, ys, color=c, lw=0.8 if ns.NMI else 1.0, ls=ls, zorder=3)
        ax.plot(CS, ys, lw=0, marker=mk, ms=2.8 if ns.NMI else 3.2, color=c, mfc=c if filled else "white", mec=c,
                mew=0.7, zorder=4)
        ends.append((ys[-1], lab, c))
        seg[lab] = ys
    v = D["tool_minus_local"]
    ys = [100 * x[0] for x in v]
    ax.fill_between(CS, [100 * x[1] for x in v], [100 * x[2] for x in v], color=TOOL, alpha=0.14, lw=0, zorder=2)
    ax.plot(CS, ys, color=TOOL, lw=1.2 if ns.NMI else 1.6, zorder=3)
    ax.plot(CS, ys, lw=0, marker="P", ms=3.4 if ns.NMI else 4.0, color=TOOL, zorder=4)
    ends.append((ys[-1], "Planner tool", TOOL))
    # v53: NatureSwarm on new seeds (v50 S6; adaptive NatureSwarm minus the better of threshold drones and the
    # district-bound planner, two Gemini models, both worlds, mean over 10 instances; interval: bootstrap over instances;
    # paper_nature/notes/v53_fig4f_naturesw_curve.json from experiments/nc/v50/mosaic-coupled-districts episodes)
    import json
    NSW = json.loads((ROOT / "paper_nature/notes/v53_fig4f_naturesw_curve.json").read_text())
    nv = [NSW[str(c)] for c in CS]
    cn = ns.COL["Mosaic, neighbour-only"]
    ax.fill_between(CS, [100 * x[1] for x in nv], [100 * x[2] for x in nv], color=cn, alpha=0.09, lw=0, zorder=2)
    ax.plot(CS, [100 * x[0] for x in nv], color=cn, lw=1.1 if ns.NMI else 1.4, zorder=3)
    ax.plot(CS, [100 * x[0] for x in nv], lw=0, marker="D", ms=2.6, color=cn, zorder=4)
    ends.append((100 * nv[-1][0], "Adaptive NatureSwarm" if V14 else "NatureSwarm", cn))      # v16: which setting ran
    A = D["argon"]
    a0 = 100 * np.mean([A[(w, 0.0)]["argon"] - A[(w, 0.0)]["best"] for w in ("simple", "complex")])
    a75 = D["argon_best75"]
    ca = ns.MODEL_RAMP[ARGON]
    ax.plot([0, 0.75], [a0, 100 * a75[0]], color=ca, lw=1.0, ls=(0, (1, 1.4)), zorder=3)
    ax.plot([0.75, 0.75], [100 * a75[1], 100 * a75[2]], color=ca, lw=0.7, zorder=3)
    ax.plot([0, 0.75], [a0, 100 * a75[0]], lw=0, marker="*", ms=5.6, color=ca, zorder=5)
    ends.append((100 * a75[0], "Argon's coordinator", ca))
    ys = ns.spread([e[0] for e in ends], 5.4, hi=23)
    if V14:
        ns.end_labels(ax, 0.765, [(e[0], e[1]) for e in ends], 0.87, 6.2, lo=-50, hi=23, size=BODY)
    for (y, lab, c), yl in (() if V14 else zip(ends, ys)):
        if lab == "Planner tool":
            v = seg.get(lab)
            ns.label(ax, (0.75, y), "", xytext=(0.84, yl), size=BODY)
        else:
            ns.label(ax, (0.75, y), "", xytext=(0.84, yl), size=BODY)
        ax.text(0.855, yl, lab, fontsize=BODY, va="center", ha="left", clip_on=False,
                color=c if lab in ("Coordinator", "Planner tool", "Argon's coordinator") or lab.startswith("NatureSwarm") else INK,
                fontweight="bold" if (lab in ("Coordinator", "Planner tool") or lab.startswith("NatureSwarm"))
                and not ns.NMI else "normal")
    # signed numbers at the end of the two lines the text quotes
    if not ns.NMI:
        ax.text(0.375, -52.5, "no crossover for coordinator\nor state table up to 0.75", fontsize=BODY, va="bottom",
                ha="center", color=INK2, linespacing=1.1)
    ax.set_xlim(-0.05, 0.79)
    ax.set_ylim(-54, 24)
    ax.set_xticks(CS)
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75"])
    ax.set_yticks([-40, -20, 0, 20])
    ax.set_yticklabels([MINUS + "40", MINUS + "20", "0", "+20"])
    ax.set_xlabel("Coupling $c$ (share of victims moved)")
    ax.set_ylabel("Design minus district-local (points)" if ns.NMI else "Design minus local (points)")
    ax.text(0.02, 22.6, "Design ahead", fontsize=BODY, va="top", ha="left", fontweight=EMPH,
            color=INK2 if ns.NMI else INK)
    ax.text(0.02, -7.0, "District-local designs ahead" if ns.NMI else "Local rules ahead", fontsize=BODY, va="top", ha="left", fontweight=EMPH,
            color=INK2 if ns.NMI else INK)
    return ends


# ============================================================================= key strip
def key_strip(fig, L, y):
    ax = L.ax(0, y, W, 10.0)
    ax.set_xlim(0, W)
    ax.set_ylim(10.0, 0)
    ax.axis("off")

    def item(x, yy, lab, line=None, mk=None, **mkw):
        if line:
            ax.plot([x, x + 6.0], [yy, yy], **line, clip_on=False)
        if mk:
            ax.plot([x + 3.0], [yy], marker=mk, lw=0, clip_on=False, **mkw)
        ax.text(x + 7.4, yy, lab, fontsize=BODY, va="center", ha="left", color=INK)
        return x + 7.4 + 0.95 * len(lab) + 3.0

    r1, r2, r3 = 1.5, 5.0, 8.5
    x = 1.5
    ax.text(x, r1, "a, b", fontsize=BODY, va="center", ha="left", color=INK, fontweight="bold")
    x = item(x + 6.0, r1 - 7.4 + 0, "", None) if False else x + 6.5
    x = item(x, r1, "Law fitted on 8 to 32 drones", dict(color=VIOLET, lw=1.2))
    x = item(x, r1, "Its prediction", dict(color=VIOLET, lw=1.0, ls=(0, (3.2, 1.8))))
    ax.add_patch(Rectangle((x, r1 - 1.3), 6.0, 2.6, fc=LW.MSTY[ARGON][0], alpha=0.18, ec="none", clip_on=False))
    ax.text(x + 7.4, r1, "95% interval", fontsize=BODY, va="center", ha="left", color=INK)
    x = x + 7.4 + 0.95 * len("95% interval") + 3.0
    x = item(x, r1, "Observed, inside the interval", None, "o", ms=3.2, color=VIOLET, mec="white", mew=0.35)
    x = item(x, r1, "outside", None, "o", ms=3.2, mfc="white", mec=VIOLET, mew=0.9)
    x = item(x, r1, "run after the law", None, "o", ms=5.4, mfc="none", mec=VIOLET, mew=0.45)
    x = 1.5
    ax.text(x, r2, "c", fontsize=BODY, va="center", ha="left", color=INK, fontweight="bold")
    x = x + 3.5
    x = item(x, r2, "Coordinator against the best decentralized design", None, "o", ms=3.3, color=VIOLET, mec=VIOLET)
    x = item(x, r2, "against response-threshold drones of its model", None, "^", ms=3.3, mfc="white", mec=VIOLET, mew=0.8)
    x = item(x, r2, "Planner tool (panel e) against the best decentralized design", None, "P", ms=4.0, color=TOOL, mec=TOOL)
    x = 1.5
    ax.text(x, r3, "d", fontsize=BODY, va="center", ha="left", color=INK, fontweight="bold")
    x = x + 3.5
    x = item(x, r3, "Real teams", dict(color=VIOLET, lw=1.3), "o", ms=3.0, color=VIOLET, mec="white", mew=0.3)
    x = item(x, r3, "Eight drones, padded with foreign reports", dict(color="#4d4d4d", lw=1.0), "v", ms=3.4,
             color="#4d4d4d", mec="#4d4d4d")
    x = item(x, r3, "with unrelated text", dict(color="#4d4d4d", lw=1.0, ls=(0, (2.2, 1.3))), "v", ms=3.4, mfc="white",
             mec="#4d4d4d", mew=0.8)
    x = item(x, r3, "e, f: bands, 95% confidence intervals", None)


# v50 (author, 21 November 2026, round 12, ST-1 and ST-2): the Results give the controls on why coordinators fall behind
# before the law, so with NATURE_FIG4_V50=1 the two control rows come first (panels a to d) and the law row last (e, f).
# Every panel is drawn by the same function as before; only its place and letter change.
import os as _os
V50 = bool(_os.environ.get("NATURE_FIG4_V50"))
ROWS = (106.5, 0.5, 53.5) if V50 else (0.5, 71.0, 124.0)            # top of the law row, of the first and second control row
LET = dict(a="e", b="f", c="a", d="b", e="c", f="d") if V50 else {x: x for x in "abcdef"}
R18 = V50 and ns.NMI and _os.environ.get("FIG4A_MULTIPLES") != "1"   # v59: the law row of round 18 (nmi_fig4_law_r18.py)


# ============================================================================= build
def build(outdir=None):
    ns.apply()
    plt.rcParams.update({"xtick.labelsize": BODY, "ytick.labelsize": BODY, "legend.fontsize": BODY,
                         "axes.labelsize": BODY})
    Hh = 178.0 if V50 else H
    fig = plt.figure(figsize=(W * ns.MM, Hh * ns.MM))
    L = P.Layout(fig, W, Hh)
    Dd = data()
    D4 = Dd["D4"]

    # ---- row 1: the law
    Y1 = ROWS[0]
    if R18:      # v59 (round 18, L-1 to L-3): the law on the coordinator's own rescues, and its mechanism
        import nmi_fig4_law_r18 as LR
        letter(L, 1, Y1, LET["a"])
        title(L, 5, Y1 + 0.2, "Each doubling cost the coordinator a fixed share")
        L.text(5.0, Y1 + 3.5, "lines: the law fitted on 8 to 32 drones, dashed where it predicts;", size=BODY, color=INK2)
        L.text(5.0, Y1 + 6.3, "band: response-threshold drones run by the three smaller models", size=BODY, color=INK2)
        LR.own_law(L.ax(14.0, Y1 + 9.0, 64.0, 51.0))
        letter(L, 84, Y1, LET["b"])
        ax_f = L.ax(96.0, Y1 + 13.0, 36.0, 36.0)
        mae_all, mae_six = LR.parity(ax_f)
        title(L, 88, Y1 + 0.2, "Predictions for larger teams")
        L.text(88.0, Y1 + 3.5, f"17 teams, not fitted; mean error {mae_six:.1f} points", size=BODY, color=INK2)
        L.text(88.0, Y1 + 6.3, "for six models at 64 and 128 drones", size=BODY, color=INK2)
        if LR.l7_mae() is not None:
            L.text(88.0, Y1 + 9.1, f"open diamonds: four new models (error {LR.l7_mae():.2f})", size=BODY, color=INK2)
        letter(L, 137, Y1, "g")
        r = LR.mechanism(L.ax(150.0, Y1 + 13.0, 29.0, 36.0))
        title(L, 141, Y1 + 0.2, "Misplaced orders set the pace")
        L.text(141.0, Y1 + 3.5, f"seven models (correlation {r:.2f})", size=BODY, color=INK2)
        L.text(141.0, Y1 + 6.3, "and two run to 32 drones", size=BODY, color=INK2)
    else:
        letter(L, 1, Y1, LET["a"])
        title(L, 5, Y1 + 0.2, "A constant loss per doubling")
        if MULTI:    # v29 proposal: one small panel per model
            law_panel_multiples(L, 6.5, Y1 + 5.0, 93.0, 59.0, Dd)
        elif V14:    # one grid for the three rows: left plots start at 14 mm, the right column at 100 mm
            law_panel_v14(L.ax(14.0, Y1 + 5.8, 84.0, 54.0), Dd)
        else:
            law_panel(L.ax(14.0, Y1 + 5.8, 101.0, 54.0), Dd)
        XB = 105 if V14 else 121
        letter(L, XB, Y1, LET["b"])
        if V50 and not MULTI:
            vals = parity_v51(L, 115.0, Y1 + 20.8, 39.0, Dd)
            title(L, XB + 4, Y1 + 0.2, f"Predictions for larger teams: mean error {vals[0][0]:.1f} points")
            L.text(XB + 4.0, Y1 + 3.5, "17 larger teams, not fitted; vertical lines, 95% prediction intervals", size=BODY, color=INK2)
            L.text(XB + 4.0, Y1 + 6.3, "(arrowheads, cut off); rings, run after the law was written", size=BODY, color=INK2)
        else:
            title(L, XB + 4, Y1 + 0.2, "Predicted against observed")
        if V50 and not MULTI:
            pass
        elif MULTI:
            parity_multiples(L.ax(119.0, Y1 + 5.8, 54.0, 54.0), Dd)
        else:
            parity(L.ax(119.0 if V14 else 127.0, Y1 + 5.8, 54.0 if V14 else 49.0, 54.0), Dd)

    # ---- row 2: where the limit falls, and what it is not
    Y2 = ROWS[1]
    letter(L, 1, Y2, LET["c"])
    if ns.NMI:      # v25: the two-by-two control of the coordinator's options and decision pace takes this place
        OC = options_cadence()
        title(L, 5, Y2 + 0.2, "The whole team's options drove the loss, more than timing")
        L.text(5.0, Y2 + 3.5, "mean of the three smaller models, new worlds; loss against response-threshold drones", size=BODY, color=INK2)
        options_panel(L.ax(14.0, Y2 + 6.5, 30.0, 32.0), L.ax(67.0, Y2 + 6.5, 30.0, 26.0), OC)
    else:
        title(L, 5, Y2 + 0.2, "Where each coordinator fell behind")
        breakpoints(L.ax(24.0, Y2 + 6.5, 68.0, 32.0), Dd)
    XD = 105 if V14 else 100
    letter(L, XD, Y2, LET["d"])
    title(L, XD + 4, Y2 + 0.2, "Long prompts alone cost little")
    L.text(XD + 4.0, Y2 + 3.5, "mean of the three smaller models", size=BODY, color=INK2)
    padding(L.ax(119.0 if V14 else 112.0, Y2 + 6.5, 56.0 if V14 else 60.0, 32.0), D4)

    # ---- row 3: what shifts the limit
    Y3 = ROWS[2]
    letter(L, 1, Y3, LET["e"])
    title(L, 5, Y3 + 0.2, "A planner tool held rescues level")
    L.text(5.0, Y3 + 3.5, "mean of the three smaller models", size=BODY, color=INK2)
    planner(L.ax(14.0 if V14 else 13.0, Y3 + 6.5, 46.0, 32.0), D4)
    letter(L, XD, Y3, LET["f"])
    if ns.NMI:      # v26 (author, 17 November 2026): the coupled world moves to the SI; the budget check takes its place
        title(L, XD + 4, Y3 + 0.2, "More calls did not close the gap")
        L.text(XD + 4.0, Y3 + 3.5, "128 drones, new seeds; mean of the three smaller models", size=BODY, color=INK2)
        budget_panel(L.ax(115.0, Y3 + 6.5, 61.5, 28.0), budget_data())     # v81: wider, so the bar labels do not meet
    else:
        title(L, XD + 4, Y3 + 0.2, "Planners overtook local rules")
        L.text(XD + 4.0, Y3 + 3.5, "64 drones; mean of the three smaller models", size=BODY, color=INK2)
        coupling(L.ax(112.0, Y3 + 6.5, 42.0, 32.0), Dd)
    if ns.NMI:                      # every series is labelled inside its panel; the marker key of a and b is in b
        used = max(Y3 + 6.5 + 32.0 + 9.5, Y1 + 5.8 + 54.0 + 9.5)
    else:
        key_strip(fig, L, Y3 + 6.5 + 32.0 + 9.5)
        used = Y3 + 6.5 + 32.0 + 9.5 + 10.0
    if V14:
        ns.polish(fig)
    probs = ns.lint(fig, max_h=190 * ns.MM, max_w=180.5 * ns.MM)
    print("height used (mm):", used)
    import os
    assert not probs or os.environ.get("FIG4_DRAFT"), probs
    ns.save(fig, ("nat_v50_fig_why" if V50 else "nat_v49_fig4_law") + ("_multi" if MULTI else ""), outdir=outdir, tight=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    build(a.outdir)
