"""Fig. 8 of the Nature draft (v16): simple laws predicted where centres fail.

Stored data only (no model call). Every plotted value is read from the stored tables and figure data of the laws
section and of the real-time study, and checked against experiments/RESULTS_NC.md; every number printed in the figure
is parsed from RESULTS_NC.md (sections "## Laws of span of control, time and selection: model comparison and
validation ..." and "## When a frontier centre loses in real time (pre-registered)"). No number is typed by hand.
  a  the span law across models: observed against predicted centre advantage D(N) at the sizes beyond the fitting range
     (leave-one-model-out protocol, slopes calibrated per model on 8-32 drones; the 17 held-out points of nine models'
     raw-report coordinators, five of them Argon's 64-1,024), with the law's interval point +/- 1.96 tau_m (log2 N - 5),
     tau_m from the other models' errors (the section's coverage rule, 15 of 17); inset: mean absolute error of the main
     candidate laws in the same protocol      experiments/nc/laws/figure_data/span_predictions_by_candidate.csv
                                              RESULTS: summary, candidate table, leave-one-model-out errors, D(N) table
  b  the time term. Left: waiting share against coordinator call time in ticks per call for the 54 language-model
     coordinator cells that fitted the waiting law, with W = 1 - (1 - W_0)(1 - W_lat(D)) for the mesh radio (W_0 at 32
     and 64 drones) and an ideal radio (W_0 = the latency-only cells' mean idealized waiting share)
                                              experiments/nc/laws/rt_wait_cells.csv, time_law.json
     Right: change in fraction rescued against extra waiting share for the 39 cells that fitted k (the realistic study's
     27 Flash-Lite cells and E3's 12 Argon cells) with dS = -k dW, and gpt-oss 20B's 15 cells (not fitted)
                                              experiments/nc/laws/rt_pairs.csv
  c  the prospective test: the law's registered predictions for the real-time study (two-world means with registered
     95% intervals; registrations/law_predictions_realtime.md, commit bfdc10c09) for Argon's flat coordinator and its
     scaled hierarchy, against the observed scores (means over both worlds and seeds 0-3 with 95% cluster-bootstrap
     intervals), with neighbour-only (contact-relay) Mosaic and threshold drones run by Gemini 2.5 Flash-Lite
                                              experiments/nc/laws/predictions_realtime.json,
                                              experiments/nc/realtime_crossing/figure_data.csv; RESULTS tables
  d  the selection law: predicted against observed final gene frequency for the 14 non-random gene and regime cells,
     rank-based tournament law (realized variances) and linear law (T3, mean variances), premise coefficients (out of
     sample)                                  experiments/nc/laws/figure_data/selection_final_frequencies.csv
Style: scripts/nature_style.py (black text, keylines, direct labels; model ramp and design colours), 180 mm wide.

v30 (co-author feedback): c is drawn in percent of victims rescued (values x 100), and the 256-drone point is labelled
with the observed and the predicted percentage in a gap between the two axes; one text size for ticks and labels.

  python3 scripts/nature_fig8_laws.py [--results path] [--out name] [--outdir dir]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nature_style as ns  # noqa: E402
import nature_picto as P  # noqa: E402
import nature_fig_selection as FS  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LAWS = "## Laws of span of control, time and selection: model comparison and validation"
RT = "## When a frontier centre loses in real time (pre-registered)"
LAWDIR = ns.ROOT / "experiments/nc/laws"
RTDIR = ns.ROOT / "experiments/nc/realtime_crossing"
LAWFILE = ns.ROOT / "paper_nc/notes/law_predictions_realtime.md"
NUM = FS.NUM
MINUS = "−"
Z95 = 1.959963984540054
ARGON = "Gemini 4 Argon"
# panel a: models with held-out points (colour, marker); the four of the model ramp keep their colours and markers
MSTY = {"gpt-oss 20B": (ns.MODEL_RAMP["gpt-oss 20B"], "v"),
        "Gemini 3.1 Flash-Lite": (ns.MODEL_RAMP["Gemini 3.1 Flash-Lite"], "s"),
        "Gemini 2.5 Flash-Lite": (ns.MODEL_RAMP["Gemini 2.5 Flash-Lite"], "o"),
        ARGON: (ns.MODEL_RAMP[ARGON], "*"),
        "Gemini 3.6 Flash": ("#4f3992", "D"),           # as in the v15 Fig. 8 (a step of the ramp)
        "Gemini 2.5 Flash": ("#4d4d4d", "s"),
        "Llama 4 Maverick": ("#8c8c8c", "^")}
# inset of a: candidate (RESULTS name, CSV key or None, short label)
CANDS = [("T1 log-linear (per model)", "loglin", "the law"),
         ("saturating in log N", "saturating", "saturating"),
         ("mechanistic, errors on log tokens", "mech_L", "mechanistic"),
         ("persistence", "persist", "persistence"),
         ("shared slope, model intercepts", "pooled", "one slope"),
         ("straight line in N", None, "line in N")]
RTN = [16, 32, 64, 128, 256]
RT_SERIES = {"flat": "Argon flat coordinator", "hier": "Argon scaled hierarchy",
             "mosaic": "Mosaic (contact relay), Flash-Lite", "thr": "threshold2, Flash-Lite",
             "best": "best decentralized design"}
GENE = {"costless share (C2)": "costless share", "costless help (C2)": "costless help",
        "costly share arm": "costly share", "costly help arm": "costly help"}
RCOL = dict(FS.RCOL, G25=FS.RCOL["G"])
RMARK = {"I": "o", "G": "o", "G25": "s", "K": "o"}
SMALL = 5.6                # v30: one size for ticks and in-plot text (titles and axis labels 6.5, letters 8)


def num(s):
    return float(s.strip().replace(MINUS, "-").replace(",", ""))


def first(s):
    return float(re.search(NUM, s.replace(MINUS, "-")).group(0))


def near(a, b, tol):
    return abs(a - b) <= tol + 1e-12


def sg(v, d=3):
    return f"{v:+.{d}f}".replace("-", MINUS)


def f3(v, d=3):
    return f"{v:.{d}f}".replace("-", MINUS)


def table_after(text, marker, ncol):
    """rows with ncol cells of the first table after marker (header row skipped)"""
    i = text.index(marker)
    out, started = [], False
    for ln in text[i:].splitlines()[1:]:
        if ln.startswith("|"):
            if not started:
                started = True
                continue
            if not ln.startswith("|---"):
                r = [c.strip() for c in ln.strip().strip("|").split("|")]
                if len(r) == ncol:
                    out.append(r)
        elif started:
            break
    return out


# ----------------------------------------------------------------------------- parsing and checks
def parse(res):
    S = FS.section(res, LAWS)
    R = FS.section(res, RT)
    assert S and R, "a source section is missing from RESULTS_NC.md"
    C = parse_rt(S, R)
    C["k4"] = parse_k4(res)
    return {"a": parse_span(S), "b": parse_time(S), "c": C, "d": parse_sel(S)}


def parse_span(S):
    summ = FS.sub(S, "### Summary")
    m = re.search(r"\((\d+) test points beyond 32 drones, (\w+) of them Argon's 64-1,024\)", summ)
    npts = int(m.group(1))
    m = re.search(rf"tau = ({NUM}) per doubling beyond 32 drones \(leave-one-model-out errors; (\d+) of (\d+) held-out "
                  r"points inside the interval built from the other models\)", summ)
    tau, k_in, k_all = float(m.group(1)), int(m.group(2)), int(m.group(3))
    assert k_all == npts
    # candidates: leave-one-model-out MAE (calibration to 32 drones), raw-report coordinators of nine models
    cand = {r[0]: first(r[1]) for r in table_after(S, "**raw-report coordinators, nine models**", 12)}
    # leave-one-model-out errors of T1 by model and size
    lerr = {(r[0], int(r[1])): num(r[2]) for r in table_after(S, "Leave-one-model-out errors by model and size", 9)}
    # observed D(N) of every raw-report series
    dn = {}
    for r in FS.rows(FS.sub(S, "### Data: every stored D(N) point")):
        if len(r) == 7 and ", raw-report coordinator" in r[0]:
            dn[r[0]] = {int(k): num(v) for k, v in re.findall(rf"(\d+): ({NUM})", r[1])}
    # stored predictions (figure data) and their agreement with the section
    E = pd.read_csv(LAWDIR / "figure_data/span_predictions_by_candidate.csv")
    g = E[(E.protocol == "lomo") & (E.n_fit == 32) & (E.candidate == "loglin")].copy()
    assert len(g) == npts, len(g)
    g["x"] = np.log2(g.n / 8)
    for _, r in g.iterrows():
        assert near(r.err, lerr[(r.model, int(r.n))], 6e-4), (r.model, r.n)
        assert near(r.obs - r.pred, r.err, 1e-9)
        key = r.series.replace(" | ", ", ")
        assert near(r.obs, dn[key][int(r.n)], 6e-4), (key, r.n)
    for name, key, _ in CANDS:
        if key:
            h = E[(E.protocol == "lomo") & (E.n_fit == 32) & (E.candidate == key)]
            assert near(float(h.err.abs().mean()), cand[name], 6e-4), (name, h.err.abs().mean())
    # the interval: tau over all held-out errors, and tau_m from the other models' errors for each model's points
    t_all = float(np.sqrt(np.mean(np.square(g.err / (g.x - 2)))))
    assert near(t_all, tau, 6e-5), (t_all, tau)
    half, inside = [], []
    for _, r in g.iterrows():
        o = g[g.model != r.model]
        t_m = float(np.sqrt(np.mean(np.square(o.err / (o.x - 2)))))
        half.append(Z95 * t_m * (r.x - 2))
        inside.append(abs(r.err) <= half[-1])
    g["half"], g["inside"] = half, inside
    assert int(g.inside.sum()) == k_in, (g.inside.sum(), k_in)
    assert set(g.model) <= set(MSTY), sorted(set(g.model))
    return {"pts": g, "tau": tau, "k_in": k_in, "n": npts, "cand": cand}


def parse_time(S):
    t = FS.sub(S, "### The time term")
    m = re.search(rf"W_lat\(D\) = ({NUM}) D\^h/\(D\^h \+ ({NUM})\^h\), h = ({NUM}), fitted on (\d+) language-model "
                  rf"coordinator cells \(fit MAE ({NUM}), leave-one-cell-out ({NUM})\)", t)
    wl = {"W_inf": float(m.group(1)), "D50": float(m.group(2)), "h": float(m.group(3)), "cells": int(m.group(4)),
          "mae": float(m.group(5))}
    m = re.search(rf"logit W_0 = ({NUM}) \(clustered\), ({NUM}) \(wildfire\) \+ ({NUM}) log2\(N/32\)", t)
    radio = {"rt-clustered": float(m.group(1)), "rt-wildfire": float(m.group(2)), "b": float(m.group(3))}
    krow = next(r for r in FS.rows(t) if r[0].startswith("pooled, through the origin"))
    k = float(krow[1])
    nk = sum(int(x) for x in re.search(r"\(realistic (\d+) \+ E3 (\d+)\)", krow[0]).groups())
    sets = {}
    for r in FS.rows(t):
        if len(r) == 7 and r[0] in ("realistic27 (Gemini Flash-Lite models)", "E3 (Gemini 4 Argon)",
                                    "gpt-oss 20B (realistic study)"):
            sets[r[0]] = {"n": int(r[1]), "dS": num(r[2]), "dW": num(r[3]), "k_own": num(r[4])}
    assert len(sets) == 3, sets
    # stored parameters (full precision), checked against the section
    J = json.loads((LAWDIR / "time_law.json").read_text())
    for a, b in (("W_inf", 0.0005), ("D50", 0.0005), ("h", 0.005)):
        assert near(J["wlat"][a], wl[a], b), a
    assert J["wlat"]["cells"] == wl["cells"] and near(J["w_fit"]["mae"], wl["mae"], 5e-4)
    assert near(J["radio"]["b"], radio["b"], 5e-4)
    assert all(near(J["radio"]["a"][w], radio[w], 5e-4) for w in ("rt-clustered", "rt-wildfire"))
    assert near(J["k_origin"]["k"], k, 5e-4)
    # cells of the waiting law (54) and of the score-loss fit (39), with gpt-oss 20B's 15 cells as a further set
    C = pd.read_csv(LAWDIR / "rt_wait_cells.csv")
    assert len(C) == wl["cells"]
    th = (J["wlat"]["W_inf"], J["wlat"]["D50"], J["wlat"]["h"])
    assert near(float(np.mean(np.abs(C.W_hat - C.W_real))), wl["mae"], 5e-4)
    Pp = pd.read_csv(LAWDIR / "rt_pairs.csv")
    raw = (Pp.src == "realistic") & (Pp.cond == "realistic") & (Pp.design == "hierarchy")
    K27 = Pp[raw & Pp.model.isin(["Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite"])]
    K12 = Pp[(Pp.src == "e3") & (Pp.cond == "realistic")]
    G15 = Pp[raw & (Pp.model == "gpt-oss 20B")]
    K = pd.concat([K27, K12])
    assert len(K) == nk
    kk = float(-(K.dW @ K.dS) / (K.dW @ K.dW))
    assert near(kk, k, 5e-4), kk
    for nm, Sx in (("realistic27 (Gemini Flash-Lite models)", K27), ("E3 (Gemini 4 Argon)", K12),
                   ("gpt-oss 20B (realistic study)", G15)):
        s = sets[nm]
        assert len(Sx) == s["n"] and near(Sx.dS.mean(), s["dS"], 6e-4) and near(Sx.dW.mean(), s["dW"], 6e-4), nm
    # Argon's mean extra waiting in the summary sentence (0.63 against 0.31)
    summ = FS.sub(S, "### Summary")
    m = re.search(rf"its drones wait ({NUM}) more of their time against ({NUM})", summ)
    assert near(float(m.group(1)), sets["E3 (Gemini 4 Argon)"]["dW"], 0.006)
    assert near(float(m.group(2)), sets["realistic27 (Gemini Flash-Lite models)"]["dW"], 0.006)
    return {"wl": wl, "th": th, "radio": radio, "k": k, "k_full": J["k_origin"]["k"], "nk": nk, "sets": sets,
            "wait": C, "K27": K27, "K12": K12, "G15": G15, "J": J}


def parse_rt(S, R):
    # registered predictions (laws section) and the law file committed before the study
    reg = {}
    for r in table_after(S, "### Registered predictions for the real-time span study", 9):
        if re.fullmatch(r"\d+", r[0]):
            reg[int(r[0])] = {"flat": FS.ci(r[3]), "hier": FS.ci(r[4]), "mosaic": num(r[5]), "thr": num(r[6]),
                              "gap": FS.ci(r[7])}
    assert sorted(reg) == RTN, reg
    m = re.search(rf"N\* \(flat centre against the better of contact Mosaic and threshold2\): below 16 drones, P = "
                  rf"({NUM}) \(beyond 256: ({NUM})\); hierarchy: below 16, P = ({NUM})", S)
    p_flat, p_hier = float(m.group(1)), float(m.group(3))
    J = json.loads((LAWDIR / "predictions_realtime.json").read_text())
    pts = {}
    for p in J["point"]:
        pts.setdefault(p["n"], []).append(p)
    for n in RTN:
        I = J["intervals"][f"both|{n}"]
        for key, js, ji in (("flat", "S_flat", "S_flat"), ("hier", "S_hier", "S_hier")):
            pm = float(np.mean([p[js] for p in pts[n]]))
            assert near(pm, reg[n][key][0], 6e-4) and near(I[ji][0], reg[n][key][1], 6e-4) and \
                near(I[ji][1], reg[n][key][2], 6e-4), (n, key)
            reg[n][key] = (pm, I[ji][0], I[ji][1])
    assert near(J["nstar_flat"]["p_below_16"], p_flat, 5e-4) and near(J["nstar_hier"]["p_below_16"], p_hier, 5e-4)
    law_md = LAWFILE.read_text()
    for r in table_after(law_md, "## Predictions (mean of the two worlds; 95% intervals)", 12):
        n = int(r[0])
        assert FS.ci(r[4]) == tuple(round(v, 3) for v in reg[n]["flat"]) or \
            all(near(a, b, 6e-4) for a, b in zip(FS.ci(r[4]), reg[n]["flat"])), n
        assert all(near(a, b, 6e-4) for a, b in zip(FS.ci(r[5]), reg[n]["hier"])), n
    # observed scores (RESULTS table, with the cluster-bootstrap intervals printed there)
    rt = FS.sub(R, "### Fraction rescued by team size")
    obs = {}
    for r in FS.rows(rt):
        if len(r) == 7 and r[1] == "realistic":
            for key, name in RT_SERIES.items():
                if r[0] == name:
                    obs[key] = {n: FS.ci(c) for n, c in zip(RTN, r[2:])}
    assert set(obs) == set(RT_SERIES), sorted(obs)
    # v28: Argon's own neighbour-only Mosaic (registered P6 arm, 32 and 64 drones only; 6 instances each)
    am = {}
    for r in FS.rows(rt):
        if len(r) == 7 and r[0] == "Mosaic (contact relay), Argon" and r[1] == "realistic":
            am = {n: FS.ci(c) for n, c in zip(RTN, r[2:]) if FS.ci(c)}
    assert sorted(am) == [32, 64], am
    # the stored figure data hold the same means
    F = pd.read_csv(RTDIR / "figure_data.csv")
    for key, name in RT_SERIES.items():
        for n in RTN:
            v = F[(F.series == name) & (F.cond == "realistic") & (F.n == n)]["mean"].iloc[0]
            assert near(v, obs[key][n][0], 6e-4), (key, n)
    # the law's prediction against the observed scores (descriptive table): same law values
    for r in FS.rows(rt):
        if len(r) == 6 and re.fullmatch(r"\d+", r[0]) and r[1] in (RT_SERIES["flat"], RT_SERIES["hier"]):
            key = "flat" if r[1] == RT_SERIES["flat"] else "hier"
            assert near(num(r[2]), reg[int(r[0])][key][0], 6e-4), r
    summ = FS.sub(R, "### Summary")
    m = re.search(r"The law \(registered in amendment L\) predicted N\* below 16 with interval \[below 16, below 16\]: "
                  r"observed inside, \*\*yes\*\*", summ)
    assert m, "the N* verdict changed"
    m = re.search(rf"inside the law's predicted interval at 16, 32, 64, 128 drones; outside at 256 drones \(({NUM}) "
                  rf"against \[({NUM}), ({NUM})\]\)", summ)
    dr256 = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    nst = FS.sub(R, "### The crossing size N* (P4)")
    assert re.search(r"N\* \(crossing rule: [^)]*\) = below 16, 95% bootstrap interval \[16, 16\]", nst)
    # which registered score intervals hold the observed mean (descriptive; the figure marks the one outside)
    out = [(k, n) for k in ("flat", "hier") for n in RTN if not reg[n][k][1] <= obs[k][n][0] <= reg[n][k][2]]
    return {"reg": reg, "obs": obs, "argon_mosaic": am, "p_flat": p_flat, "p_hier": p_hier, "dr256": dr256, "outside": out}


def parse_k4(res):
    """v30 (P-concurrency, registered): Gemini 2.5 Flash-Lite's Mosaic (contact relay) and threshold2 with at most four
    calls in flight per team, seeds 0 to 2, from the study's descriptive table"""
    i = res.index("## P-concurrency")
    sec = res[i:res.find("\n## ", i + 5)]
    t = sec[sec.index("### Fraction rescued by team size (descriptive)"):]
    t = t[:t.index("Differences from")]
    out = {}
    for r in FS.rows(t):
        if len(r) == 7 and r[1] == "K = 4":
            key = {"Mosaic (contact relay), Flash-Lite": "mosaic", "threshold2, Flash-Lite": "thr"}.get(r[0])
            if key:
                out[key] = {n: FS.ci(c) for n, c in zip(RTN, r[2:])}
    assert set(out) == {"mosaic", "thr"}, out
    return out


def parse_sel(S):
    sel = FS.sub(S, "### The selection law")
    comp = {}
    for r in FS.rows(sel):
        if len(r) == 12 and r[0] in ("T3 linear response", "rank-based tournament response",
                                     "no selection (drift only)"):
            comp[(r[0], r[1], r[2])] = {"mae": float(r[3]), "inside": r[5]}
    rank = comp[("rank-based tournament response", "premise", "realized each generation")]
    lin = comp[("T3 linear response", "premise", "mean over generations (T3)")]
    drift = comp[("no selection (drift only)", "-", "-")]
    m = re.search(r"Final frequency \((\d+) non-random gene and regime cells\)", sel)
    ncell = int(m.group(1))
    tab = {}
    for r in FS.rows(sel):
        if len(r) == 11 and r[0] in GENE and r[1] in RCOL:
            mo = re.match(rf"({NUM}) \(({NUM})\)", r[3])
            tab[(r[0], r[1])] = {"runs": int(r[2]), "obs": float(mo.group(1)), "lin": float(r[4]), "rank": float(r[5])}
    F = pd.read_csv(LAWDIR / "figure_data/selection_final_frequencies.csv")
    F = F[F.regime != "R"]
    assert len(F) == ncell
    rows_ = []
    for _, f in F.iterrows():
        t = tab[(f.label, f.regime)]
        assert near(f.final_obs, t["obs"], 6e-4) and near(f["final|rank|premise|realized"], t["rank"], 6e-4) and \
            near(f["final|linear|premise|meanvar"], t["lin"], 6e-4), (f.label, f.regime)
        rows_.append({"gene": f.label, "rg": f.regime, "obs": f.final_obs, "rank": f["final|rank|premise|realized"],
                      "lin": f["final|linear|premise|meanvar"], "runs": int(f.runs)})
    X = pd.DataFrame(rows_)
    assert near(float((X["rank"] - X.obs).abs().mean()), rank["mae"], 6e-4)
    assert near(float((X["lin"] - X.obs).abs().mean()), lin["mae"], 6e-4)
    assert near(float((0.5 - X.obs).abs().mean()), drift["mae"], 6e-4)
    return {"X": X, "rank": rank, "lin": lin, "drift": drift, "n": ncell}


# ----------------------------------------------------------------------------- helpers
def label(ax, xy, text, xytext, size=None, ha="left", va="center", ls=1.1, coords="data", **kw):
    t = ns.label(ax, xy, text, xytext=xytext, size=size or SMALL, ha=ha, va=va, coords=coords, **kw)
    t.set_linespacing(ls)
    return t


def fmt_tick(v):
    return "0" if abs(v) < 1e-12 else f"{v:g}".replace("-", MINUS)


def ticks(ax, axis, vals):
    (ax.set_xticks if axis == "x" else ax.set_yticks)(vals)
    (ax.set_xticklabels if axis == "x" else ax.set_yticklabels)([fmt_tick(v) for v in vals])


def w_lat(D, th):
    W_inf, D50, h = th
    D = np.asarray(D, float)
    return W_inf * D ** h / (D ** h + D50 ** h)


def logistic(z):
    return 1.0 / (1.0 + math.exp(-z))


# ----------------------------------------------------------------------------- a: the span law across models
KEY_CI_ROW = True                  # v45: False in nature_v38_figs.fig3
RING_LATE = False                  # v45: set by nature_v38_figs.fig4
LATE_MODELS = ("Gemini 3.6 Flash", "Gemini 2.5 Flash", "Llama 4 Maverick")   # the out-of-sample models (M5)


def panel_a(ax, A):
    g = A["pts"]
    lo, hi, xr = -0.72, 0.17, 0.42
    ax.plot([lo, hi], [lo, hi], color=ns.INK3, lw=0.5, ls=(0, (2.5, 1.5)), zorder=1)
    for _, r in g.iterrows():
        c, mk = MSTY[r.model]
        ax.plot([r.pred, r.pred], [r.pred - r.half, r.pred + r.half], color=c, lw=0.7, alpha=0.35,
                solid_capstyle="butt", zorder=2)
        if r.pred + r.half > hi:           # v21: an interval that runs past the top of the axis ends in a small head
            ax.plot([r.pred], [hi - 0.012], marker="^", ms=2.4, color=c, alpha=0.6, mew=0, lw=0, zorder=2)
    for _, r in g.iterrows():
        c, mk = MSTY[r.model]
        ms = 5.2 if mk == "*" else 3.2
        if r.inside:
            ax.plot([r.pred], [r.obs], marker=mk, ms=ms, color=c, mec="white", mew=0.35, lw=0, zorder=5)
        else:
            ax.plot([r.pred], [r.obs], marker=mk, ms=ms, mfc="white", mec=c, mew=0.9, lw=0, zorder=5)
        if RING_LATE and (r.model in LATE_MODELS or (r.model == ARGON and r.n > 128)):
            # v45 (review item 7): teams whose runs came after the law was written (Supplementary Note 11)
            ax.plot([r.pred], [r.obs], marker="o", ms=ms + 2.2, mfc="none", mec=c, mew=0.45, lw=0, zorder=4)
    ax.set_xlim(lo, xr)
    ax.set_ylim(lo, hi)
    ax.spines["bottom"].set_bounds(lo, hi)
    ticks(ax, "x", [-0.6, -0.4, -0.2, 0])
    ticks(ax, "y", [-0.6, -0.4, -0.2, 0])
    ax.set_xlabel("Predicted coordinator advantage $D(N)$", labelpad=1.5)
    ax.set_ylabel("Observed coordinator advantage $D(N)$\n(difference in fraction rescued)", linespacing=1.1)
    ax.set_aspect("equal", adjustable="box")

    def at(m, n, dx=0.0, dy=0.0):
        r = g[(g.model == m) & (g.n == n)].iloc[0]
        return r.pred + dx, r.obs + dy
    # direct labels in a column right of the diagonal
    xl = 0.075
    rows = [("Gemini 3.6 Flash", 64, "Gemini 3.6 Flash", 0.115),
            (ARGON, 64, "Gemini 4 Argon,\n64 to 1,024 drones", 0.005),
            ("Gemini 2.5 Flash", 64, "Gemini 2.5 Flash", -0.10),
            ("Llama 4 Maverick", 64, "Llama 4 Maverick", -0.18),
            ("Gemini 3.1 Flash-Lite", 128, "Gemini 3.1\nFlash-Lite", -0.28),
            ("Gemini 2.5 Flash-Lite", 64, "Gemini 2.5\nFlash-Lite", -0.39),
            ("gpt-oss 20B", 64, "gpt-oss 20B", -0.475)]
    for m, n, txt, y in rows:
        label(ax, at(m, n, 0.012), txt, (xl, y), size=SMALL)
    # v36: one key for the marks of a, in the label column below the model names (open marker, bars, arrowheads,
    # diagonal); it replaces "(open: outside the interval)" in the gpt-oss 20B label
    c = ns.INK2
    yk = [-0.535, -0.578, -0.621, -0.664]
    ax.plot([xl + 0.005, xl + 0.045], [yk[0]] * 2, color=ns.INK3, lw=0.5, ls=(0, (2.5, 1.5)), clip_on=False)
    ax.text(xl + 0.06, yk[0], "observed = predicted", fontsize=SMALL, va="center")
    ax.plot([xl + 0.025] * 2, [yk[1] - 0.018, yk[1] + 0.018], color=c, lw=0.7, alpha=0.35, clip_on=False)
    ax.text(xl + 0.06, yk[1], "the law's 95% interval", fontsize=SMALL, va="center")
    # v36 model check: the arrowhead is drawn on a stem of the interval bar, as in the plot, so that it is not read
    # as Llama 4 Maverick's grey triangle; "outside it" named the interval
    ax.plot([xl + 0.025] * 2, [yk[2] - 0.018, yk[2] + 0.008], color=c, lw=0.7, alpha=0.35, clip_on=False)
    ax.plot([xl + 0.025], [yk[2] + 0.012], marker="^", ms=2.4, color=c, alpha=0.6, mew=0, clip_on=False)
    ax.text(xl + 0.06, yk[2], "interval runs past the axis", fontsize=SMALL, va="center")
    # v42 (art review): the key mark is an open triangle, as the two points outside the interval are drawn
    ax.plot([xl + 0.025], [yk[3]], marker="v", ms=3.2, mfc="white", mec=c, mew=0.9, clip_on=False)
    ax.text(xl + 0.06, yk[3], "open symbol: outside the interval", fontsize=SMALL, va="center")
    if RING_LATE:
        ax.plot([xl + 0.025], [yk[3] - 0.043], marker="o", ms=5.0, mfc="none", mec=c, mew=0.45, clip_on=False)
        ax.text(xl + 0.06, yk[3] - 0.043, "ring: run after the law was written", fontsize=SMALL, va="center")


def inset_a(ia, A):
    """mean absolute error of the main candidate laws (leave one model out, calibration to 32 drones)"""
    vals = [A["cand"][name] for name, _, _ in CANDS]
    ys = np.arange(len(CANDS))[::-1]
    for y, v, (name, key, short) in zip(ys, vals, CANDS):
        c = ns.MODEL_RAMP["Gemini 2.5 Flash-Lite"] if key == "loglin" else "#bdbdbd"
        ia.barh(y, v, height=0.64, color=c, lw=0)
        ia.text(v + 0.016, y, f3(v), fontsize=SMALL, va="center", ha="left")      # check round 1: more air
        ia.text(-0.024, y, short, fontsize=SMALL, va="center", ha="right")       # between label, bar and value
    ia.set_xlim(0, 0.45)
    ia.set_ylim(-0.6, len(CANDS) - 0.4)
    ia.set_yticks([])
    ia.set_xticks([])
    for s in ("left", "bottom", "top", "right"):
        ia.spines[s].set_visible(False)
    ia.axvline(0, color=ns.INK, lw=0.4)
    ia.text(-0.385, len(CANDS) - 0.3, "Mean absolute error,\nmodel left out", fontsize=SMALL, va="bottom",
            ha="left", linespacing=1.1)


# ----------------------------------------------------------------------------- b: the time term
def panel_b1(ax, B):
    C, th = B["wait"], B["th"]
    rd = B["radio"]
    Dg = np.linspace(0.0, 3.2, 200)
    w0 = {n: float(np.mean([logistic(rd[w] + rd["b"] * math.log2(n / 32)) for w in ("rt-clustered", "rt-wildfire")]))
          for n in (32, 64)}
    w_ideal = float(C[C.cond == "latency"].W_ideal.mean())
    lo = 1 - (1 - w0[32]) * (1 - w_lat(Dg, th))
    hi = 1 - (1 - w0[64]) * (1 - w_lat(Dg, th))
    ax.fill_between(Dg, lo, hi, color="#dcdcdc", lw=0, zorder=1)
    ax.plot(Dg, lo, color=ns.INK2, lw=0.7, zorder=2)
    ax.plot(Dg, hi, color=ns.INK2, lw=0.7, zorder=2)
    ax.plot(Dg, 1 - (1 - w_ideal) * (1 - w_lat(Dg, th)), color=ns.INK2, lw=0.8, ls=(0, (3, 1.5)), zorder=2)
    sty = {"Gemini 2.5 Flash-Lite": "o", "Gemini 3.1 Flash-Lite": "s", "gpt-oss 20B": "v", ARGON: "*"}
    for _, r in C.iterrows():
        c, mk = ns.MODEL_RAMP[r.model], sty[r.model]
        ms = 4.6 if mk == "*" else 2.8
        if r.cond == "realistic":
            ax.plot([r.D], [r.W_real], marker=mk, ms=ms, color=c, mec="white", mew=0.3, lw=0, zorder=4, alpha=0.9)
        else:
            ax.plot([r.D], [r.W_real], marker=mk, ms=ms, mfc="white", mec=c, mew=0.7, lw=0, zorder=4)
    ax.set_xlim(0, 3.2)
    ax.set_ylim(0, 1.04)
    ticks(ax, "x", [0, 1, 2, 3])
    ticks(ax, "y", [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Coordinator call time\n(ticks of 10 s per call)", linespacing=1.1, labelpad=1.5)
    ax.set_ylabel("Share of time drones waited", labelpad=2)
    D50 = B["wl"]["D50"]
    ax.axvline(D50, ymax=0.84, color=ns.INK3, lw=0.4, ls=(0, (1.2, 1.4)), zorder=0)
    label(ax, (D50, 0.05), f"half of the rise\nat {B['wl']['D50']:.2f} ticks", (1.05, 0.09), size=SMALL)
    # v36 model check: the two solid curves and the shading between them are named
    ax.text(3.18, float(hi[-1]) + 0.03, "fit, mesh radio: 32 drones\n(lower), 64 (upper), shaded\nbetween",
            fontsize=SMALL, ha="right", va="bottom", linespacing=1.1)
    label(ax, (2.45, float(1 - (1 - w_ideal) * (1 - w_lat(2.45, th)))), "fit, ideal radio", (2.0, 0.42), size=SMALL)
    # v36: the model and radio labels ("smaller models", "Argon", "Argon, ideal radio (open)") moved to key_b
    return w0, w_ideal


def panel_b2(ax, B):
    k = B["k_full"]
    xg = np.array([0.0, 0.8])
    ax.plot(xg, -k * xg, color=ns.INK, lw=0.9, zorder=3)
    ns.zero(ax, color=ns.RULE, lw=0.4)
    sty = {"Gemini 2.5 Flash-Lite": "o", "Gemini 3.1 Flash-Lite": "s", ARGON: "*"}
    for Sx in (B["K27"], B["K12"]):
        for _, r in Sx.iterrows():
            c, mk = ns.MODEL_RAMP[r.model], sty[r.model]
            ax.plot([r.dW], [r.dS], marker=mk, ms=4.6 if mk == "*" else 2.8, color=c, mec="white", mew=0.3, lw=0,
                    alpha=0.85, zorder=4)
    for _, r in B["G15"].iterrows():
        ax.plot([r.dW], [r.dS], marker="v", ms=2.8, color=ns.MODEL_RAMP["gpt-oss 20B"], mec="white", mew=0.3, lw=0,
                alpha=0.85, zorder=3)
    s = B["sets"]
    for nm in ("E3 (Gemini 4 Argon)", "realistic27 (Gemini Flash-Lite models)"):
        ax.plot([s[nm]["dW"]], [s[nm]["dS"]], marker="P", ms=4.6, color=ns.INK, mec="white", mew=0.5, lw=0, zorder=6)
    a, f, o = s["E3 (Gemini 4 Argon)"], s["realistic27 (Gemini Flash-Lite models)"], s["gpt-oss 20B (realistic study)"]
    # v22: short labels; the cell counts, the two means and gpt-oss 20B's own slope moved to the legend
    label(ax, (a["dW"] + 0.01, a["dS"] - 0.01), "Argon mean", (0.79, -0.72), size=SMALL, ha="right", va="top")
    label(ax, (f["dW"] - 0.01, f["dS"] - 0.01), "Flash-Lite mean\n(2.5 and 3.1 pooled)", (0.015, -0.56), size=SMALL, va="top")
    label(ax, (0.70, -k * 0.70), f"fitted line, slope {MINUS}{B['k']:.3f}", (0.79, 0.10), size=SMALL, ha="right",
          va="top")
    # v36: gpt-oss 20B's triangles are named in key_b ("not fitted")
    assert o["k_own"] > 0 and a["n"] and f["n"]
    ax.set_xlim(0, 0.8)
    ax.set_ylim(-1.05, 0.12)
    ticks(ax, "x", [0, 0.2, 0.4, 0.6, 0.8])
    ticks(ax, "y", [-1.0, -0.8, -0.6, -0.4, -0.2, 0])
    ax.set_xlabel("Extra share of time waited\n(slow minus ideal links)", linespacing=1.1, labelpad=1.5)
    ax.set_ylabel("Change in fraction rescued", labelpad=2)


def key_b(kx):
    """v36: one key for both subplots of b (which model each marker shape is, filled against open, the crosses),
    in a strip between the panel title and the axes. Axes in millimetres, y down."""
    kx.set_xlim(0, 84)
    kx.set_ylim(5.4, 0)
    kx.axis("off")
    x = 0.0
    for m, mk, txt in (("Gemini 2.5 Flash-Lite", "o", "Gemini 2.5 Flash-Lite"),
                       ("Gemini 3.1 Flash-Lite", "s", "Gemini 3.1 Flash-Lite"),
                       ("gpt-oss 20B", "v", "gpt-oss 20B"),
                       (ARGON, "*", "Gemini 4 Argon")):
        kx.plot([x + 1.0], [1.2], marker=mk, ms=4.6 if mk == "*" else 2.8, color=ns.MODEL_RAMP[m], mec="white",
                mew=0.3)
        kx.text(x + 2.4, 1.2, txt, fontsize=SMALL, va="center", ha="left")
        x += {"o": 24.5, "s": 24.5, "v": 15.5, "*": 0}[mk]
    kx.plot([1.0], [4.0], marker="o", ms=2.8, color=ns.INK2, mec="white", mew=0.3)
    kx.plot([3.0], [4.0], marker="o", ms=2.8, mfc="white", mec=ns.INK2, mew=0.7)
    kx.text(4.4, 4.0, "left: filled, slow mesh radio; open, ideal radio", fontsize=SMALL, va="center", ha="left")
    kx.plot([49.0], [4.0], marker="P", ms=4.0, color=ns.INK, mec="white", mew=0.5)
    kx.text(50.4, 4.0, "right: group mean; gpt-oss 20B not fitted", fontsize=SMALL, va="center", ha="left")


# ----------------------------------------------------------------------------- c: the prospective test
BAND = "#e6e0f4"


def panel_c(axs, Cc):
    """v30: percent of victims rescued (the registered law and the RESULTS tables give fractions; x 100 for
    display only), and the 256-drone gap labelled at the point.
    v36 (author: 'unclear what each line represents'): one key below the two subplots (key_c) names every mark,
    with the design, the model that ran it and the condition; the scattered labels and the second key are gone.
    The Flash-Lite reference designs, their four-call rerun and Argon's own Mosaic are drawn identically in both
    subplots, so that the subplots differ only in the Argon design under test."""
    reg, obs = Cc["reg"], Cc["obs"]
    F = 100.0
    dark = ns.MODEL_RAMP[ARGON]
    am, k4 = Cc["argon_mosaic"], Cc["k4"]
    for dk in ("mosaic", "thr"):
        assert all(k4[dk][n][0] > obs["flat"][n][0] for n in RTN)     # the rerun stays above Argon's coordinator
    for ax, key, mk, name in ((axs[0], "flat", "*", "Argon, single coordinator"),
                              (axs[1], "hier", "s", "Argon, two-level hierarchy")):
        ns.log2_axis(ax, RTN, lim=(13.0, 315.0))
        ax.spines["bottom"].set_bounds(16, 256)
        xs = np.array(RTN, float)
        ax.fill_between(xs, [F * reg[n][key][1] for n in RTN], [F * reg[n][key][2] for n in RTN], color=BAND, lw=0,
                        zorder=1)
        ax.plot(xs, [F * reg[n][key][0] for n in RTN], color=dark, lw=0.9, ls=(0, (1.2, 1.3)), zorder=2)
        # Gemini 2.5 Flash-Lite's local designs (lines), and the same designs with at most four concurrent calls
        for dk, col, dm in (("mosaic", ns.COL["Mosaic"], "D"), ("thr", ns.COL["threshold"], "^")):
            off = 2 ** (-0.06 if dk == "mosaic" else 0.06)
            ax.plot(xs * off, [F * obs[dk][n][0] for n in RTN], color=col, lw=0.8, marker=dm, ms=2.8, mec="white",
                    mew=0.3, zorder=3)
            off4 = 2 ** (-0.17 if dk == "mosaic" else 0.17)
            ax.plot([n * off4 for n in RTN], [F * k4[dk][n][0] for n in RTN], lw=0, marker="x", ms=2.6, mew=0.7,
                    color=col, zorder=6)
        # Argon's own neighbour-only Mosaic (32 and 64 drones)
        for n, (m_, l_, h_) in am.items():
            xo = n * 2 ** 0.13
            ax.plot([xo, xo], [F * l_, F * h_], color=ns.COL["Mosaic, neighbour-only"], lw=0.7, zorder=4)
            ax.plot([xo], [F * m_], marker="D", ms=3.0, mfc="white", mec=ns.COL["Mosaic, neighbour-only"], mew=0.8,
                    zorder=6, lw=0)
        # v46: Argon's own neighbour-only Mosaic with at most four calls in flight (v45 S1, new seeds 4500-4503)
        for n, (m_, l_, h_) in Cc.get("argon_k4", {}).items():
            xo = n * 2 ** 0.30
            ax.plot([xo, xo], [F * l_, F * h_], color=ns.COL["Mosaic, neighbour-only"], lw=0.7, zorder=4)
            ax.plot([xo], [F * m_], marker="o", ms=3.0, mfc="white", mec=ns.COL["Mosaic, neighbour-only"], mew=0.8,
                    zorder=6, lw=0)
        # the Argon design under test: observed means with 95% intervals
        for n in RTN:
            m, l, h = obs[key][n]
            ax.plot([n, n], [F * l, F * h], color=dark, lw=0.8, solid_capstyle="butt", zorder=4)
        ax.plot(xs, [F * obs[key][n][0] for n in RTN], color=dark, lw=0.9, marker=mk, ms=5.0 if mk == "*" else 3.2,
                mec="white", mew=0.35, zorder=5)
        for n in RTN:
            if (key, n) in Cc["outside"]:
                ax.plot([n], [F * obs[key][n][0]], marker="o", ms=7.5, mfc="none", mec=ns.INK, mew=0.6, zorder=6)
        ax.set_ylim(15, 106)
        ticks(ax, "y", [20, 40, 60, 80, 100])
        ax.set_xlabel("Team size (drones)", labelpad=1.5)
        ax.text(0.5, 1.03, name, transform=ax.transAxes, ha="center", va="bottom", fontsize=SMALL)
    axs[0].set_ylabel("Victims rescued\nin real time (%)", labelpad=2, linespacing=1.1)
    axs[1].set_yticklabels([])
    a0 = axs[0]
    # v20: no crossing was observed (16 drones, the smallest size run, already had the centre behind)
    assert all(obs["flat"][16][0] < obs[k][16][0] for k in ("mosaic", "thr"))
    assert Cc["p_flat"] > 0.5          # v22: the crossing note moved to the legend
    # v30: the largest gap, observed against predicted at 256 drones, labelled beside the point (in the gap)
    m, l, h = obs["flat"][256]
    p = reg[256]["flat"]
    assert not p[1] <= m <= p[2]
    a0.plot([256], [F * p[0]], marker="_", ms=6.0, mew=1.1, color=dark, zorder=6)
    for v, word in ((p[0], "predicted"), (m, "observed")):
        a0.text(256 * 1.3, F * v, f"{F * v:.1f}%\n{word}", fontsize=SMALL, ha="left", va="center", linespacing=1.05,
                color=ns.INK)


KEY_ARGON_K4 = False


def key_c(kx, stack=False, pred_text="The law's prediction for that design", argon=True):
    """v36: the one key of panel c, in two columns (the Argon design under test; the reference designs, drawn the
    same way in both subplots). Axes in millimetres, y down. v38: stack=True puts the second column under the first
    (a key 50 mm wide and 33 mm tall), and pred_text names the dotted line."""
    kx.set_xlim(0, 50 if stack else 100)
    kx.set_ylim(((33.5 if argon else 15.5) + (2.75 if KEY_ARGON_K4 else 0.0)) if stack else 17, 0)
    kx.axis("off")
    dark = ns.MODEL_RAMP[ARGON]
    mos, thr, mos_n = ns.COL["Mosaic"], ns.COL["threshold"], ns.COL["Mosaic, neighbour-only"]
    dy, tx = 2.75, 7.2

    def row(x, y, text):
        kx.text(x + tx, y, text, fontsize=SMALL, va="center", ha="left", color=ns.INK)

    def seg(x, y, **kw):
        kx.plot([x + 0.4, x + 5.6], [y, y], **kw)

    xa, xb = 0.0, (0.0 if stack else 50.0)
    yb0 = 0.6 + 6 * dy + 0.8 if stack and argon else 0.6
    if argon:
        kx.text(xa, 0.6, "Gemini 4 Argon design under test", fontsize=SMALL, fontweight="bold", va="center",
                ha="left")
    kx.text(xb, yb0, "Reference designs (same in both subplots)", fontsize=SMALL, fontweight="bold", va="center",
            ha="left")
    if argon:                        # v45 (nc2026 F2): Fig. 3d labels the Argon marks in the plot instead
        y = 0.6 + dy
        seg(xa, y, color=dark, lw=0.9)
        kx.plot([xa + 3.0], [y], marker="*", ms=5.0, color=dark, mec="white", mew=0.35)
        kx.plot([xa + 3.0, xa + 3.0], [y - 1.0, y + 1.0], color=dark, lw=0.8)
        row(xa, y, "Single coordinator (left), observed")
        y += dy
        seg(xa, y, color=dark, lw=0.9)
        kx.plot([xa + 3.0], [y], marker="s", ms=3.2, color=dark, mec="white", mew=0.35)
        kx.plot([xa + 3.0, xa + 3.0], [y - 1.0, y + 1.0], color=dark, lw=0.8)
        row(xa, y, "Two-level hierarchy (right), observed")
        y += dy
        seg(xa, y, color=dark, lw=0.9, ls=(0, (1.2, 1.3)))
        row(xa, y, pred_text)
        y += dy
        kx.fill_between([xa + 0.4, xa + 5.6], [y - 0.9] * 2, [y + 0.9] * 2, color=BAND, lw=0)
        row(xa, y, "95% interval of the prediction")
        y += dy
        kx.plot([xa + 3.0], [y], marker="o", ms=6.0, mfc="none", mec=ns.INK, mew=0.6)
        row(xa, y, "Observed outside that interval")
    y = yb0 + dy
    seg(xb, y, color=mos, lw=0.8)
    kx.plot([xb + 3.0], [y], marker="D", ms=2.8, color=mos, mec="white", mew=0.3)
    row(xb, y, "Neighbour-only Mosaic, Gemini 2.5 Flash-Lite")
    y += dy
    seg(xb, y, color=thr, lw=0.8)
    kx.plot([xb + 3.0], [y], marker="^", ms=2.8, color=thr, mec="white", mew=0.3)
    row(xb, y, "Response threshold, Gemini 2.5 Flash-Lite")
    y += dy
    kx.plot([xb + 1.8], [y], marker="x", ms=2.6, mew=0.7, color=mos)
    kx.plot([xb + 4.2], [y], marker="x", ms=2.6, mew=0.7, color=thr)
    row(xb, y, "The same two, at most four concurrent calls")
    y += dy
    kx.plot([xb + 3.0, xb + 3.0], [y - 1.0, y + 1.0], color=mos_n, lw=0.7)
    kx.plot([xb + 3.0], [y], marker="D", ms=3.0, mfc="white", mec=mos_n, mew=0.8)
    row(xb, y, "Neighbour-only Mosaic, Gemini 4 Argon")
    if KEY_ARGON_K4:                 # v46: the four-call rerun of Argon's own Mosaic (new seeds)
        y += dy
        kx.plot([xb + 3.0, xb + 3.0], [y - 1.0, y + 1.0], color=mos_n, lw=0.7)
        kx.plot([xb + 3.0], [y], marker="o", ms=3.0, mfc="white", mec=mos_n, mew=0.8)
        row(xb, y, "The same, at most four concurrent calls (new seeds)")
    if KEY_CI_ROW:                   # v45 (nc2026 F2): Fig. 3 drops this row, which its legend states
        y += dy
        kx.plot([xb + 3.0, xb + 3.0], [y - 1.0, y + 1.0], color=ns.INK2, lw=0.8)
        row(xb, y, "Vertical bars, 95% confidence intervals")


# ----------------------------------------------------------------------------- d: the selection law
def panel_d(ax, Dd):
    X = Dd["X"]
    ax.plot([0, 1], [0, 1], color=ns.INK3, lw=0.5, ls=(0, (2.5, 1.5)), zorder=1)
    for _, r in X.iterrows():
        c = RCOL[r.rg]
        ax.plot([r["lin"], r["rank"]], [r.obs, r.obs], color=c, lw=0.5, alpha=0.6, zorder=2)
        mk = RMARK[r.rg]
        ax.plot([r["lin"]], [r.obs], marker=mk, ms=3.2, mfc="white", mec=c, mew=0.8, lw=0, zorder=4)
        ax.plot([r["rank"]], [r.obs], marker=mk, ms=3.4, color=c, mec="white", mew=0.35, lw=0, zorder=5)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_aspect("equal", adjustable="box")
    for axis in ("x", "y"):
        (ax.set_xticks if axis == "x" else ax.set_yticks)([0, 0.25, 0.5, 0.75, 1])
        # check round 2: every tick with two decimals (a bare "0" beside "1.00" read as inconsistent)
        (ax.set_xticklabels if axis == "x" else ax.set_yticklabels)(["0.00", "0.25", "0.50", "0.75", "1.00"])
    ax.set_xlabel("Predicted final frequency\n(coefficients from separate teams)", linespacing=1.1, labelpad=1.5)
    ax.set_ylabel("Observed final frequency\nof the cooperative gene", linespacing=1.1)
    pick = {(r.gene, r.rg): r for _, r in X.iterrows()}
    a = pick[("costless help (C2)", "K")]
    label(ax, (a["lin"] + 0.025, a.obs - 0.01), "costless help,\nclonal teams", (0.30, 0.10), size=SMALL)
    b = pick[("costless share (C2)", "K")]
    label(ax, (b["lin"] - 0.02, b.obs + 0.015), "costless share,\nclonal teams", (0.36, 0.96), size=SMALL,
          ha="center", va="top")


def key_d(kx, Dd):
    """v36: life cycles, then the two laws (filled and open), the joining line and the diagonal, in one column"""
    kx.axis("off")
    kx.set_xlim(0, 1)
    kx.set_ylim(0, 1)
    y = 0.98
    for rg, name in (("I", "Individual (I)"), ("G", "Group (G)"), ("G25", "Group, 25%\nmigration"), ("K", "Kin (K)")):
        two = "\n" in name
        if two:
            y -= 0.03
        kx.plot([0.06], [y], marker=RMARK[rg], ms=3.4, color=RCOL[rg], mec="white", mew=0.3, lw=0, clip_on=False)
        kx.text(0.16, y, name, fontsize=SMALL, va="center", ha="left", linespacing=1.1)
        y -= 0.11 if two else 0.075
    y -= 0.03
    kx.plot([0.06], [y], marker="o", ms=3.4, color=ns.INK2, mec="white", mew=0.3, lw=0, clip_on=False)
    kx.text(0.16, y, f"filled: rank law\nMAE {Dd['rank']['mae']:.3f}", fontsize=SMALL, va="center", ha="left",
            linespacing=1.1)
    y -= 0.12
    kx.plot([0.06], [y], marker="o", ms=3.2, mfc="white", mec=ns.INK2, mew=0.8, lw=0, clip_on=False)
    kx.text(0.16, y, f"open: linear law\nMAE {Dd['lin']['mae']:.3f}", fontsize=SMALL, va="center", ha="left",
            linespacing=1.1)
    y -= 0.12
    kx.plot([0.0, 0.12], [y, y], color=ns.INK2, lw=0.5, alpha=0.6, clip_on=False)
    kx.text(0.16, y, "line: one cell's\ntwo predictions", fontsize=SMALL, va="center", ha="left", linespacing=1.1)
    y -= 0.12
    kx.plot([0.0, 0.12], [y, y], color=ns.INK3, lw=0.5, ls=(0, (2.5, 1.5)), clip_on=False)
    kx.text(0.16, y, "predicted =\nobserved", fontsize=SMALL, va="center", ha="left", linespacing=1.1)
    y -= 0.155
    kx.text(0.16, y, f"no selection\n(not drawn)\nMAE {Dd['drift']['mae']:.3f}", fontsize=SMALL, va="center",
            ha="left", linespacing=1.1)


# ----------------------------------------------------------------------------- figure
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ns.ROOT / "experiments/RESULTS_NC.md"))
    ap.add_argument("--out", default="nat_fig8_laws")
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    D = parse(Path(a.results).read_text())
    ns.apply()
    plt.rcParams.update({"xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "legend.fontsize": SMALL})
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                         "mathtext.sf": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                         "mathtext.bf": "Liberation Sans:bold"})
    W, H = 180.0, 150.0              # v36: 128 to 150 mm, room for the keys of b and c outside the data
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))
    L = P.Layout(fig, W, H)
    A, B, Cc, Dd = D["a"], D["b"], D["c"], D["d"]
    # a
    L.head(1.0, 1.0, "a", f"**Span law.** The law placed {A['k_in']} of {A['n']} larger-team advantages in its interval")
    pa = L.ax(13.0, 10.0, 61.0, 48.0)
    panel_a(pa, A)
    ia = pa.inset_axes([0.19, 0.625, 0.19, 0.27])    # check round 2: 10% more row pitch in the inset
    inset_a(ia, A)
    # b
    L.head(84.0, 1.0, "b", "**Waiting term.** Slow calls made drones wait, and rescues fell with waiting")
    kb = L.ax(91.0, 5.6, 89.0, 5.4)
    key_b(kb)
    b1 = L.ax(95.0, 14.0, 34.0, 44.0)
    panel_b1(b1, B)
    b2 = L.ax(143.0, 14.0, 34.5, 44.0)
    panel_b2(b2, B)
    # c
    assert Cc["outside"] == [("flat", 256)], Cc["outside"]
    L.head(1.0, 73.0, "c", "**Real time.** Argon's coordinator trailed local rules at every size from 16 to 256 drones")
    c1 = L.ax(14.0, 83.0, 40.0, 34.0)          # v30: a gap between the two axes holds the 256-drone labels of c1
    c2 = L.ax(67.0, 83.0, 40.0, 34.0)
    panel_c((c1, c2), Cc)
    kc = L.ax(8.0, 130.0, 100.0, 17.0)         # v36: the one key of c, below both subplots
    key_c(kc)
    # d
    L.head(113.0, 73.0, "d", "**Selection law.** A rank law predicted final gene frequencies")
    # v36 model check (after the re-check): which teams and model the selection study ran
    L.text(117.5, 78.6, "Mosaic teams of Gemini 2.5 Flash-Lite drones (Fig. 10)", size=SMALL, color=ns.INK2)
    pd_ = L.ax(124.0, 84.0, 34.0, 34.0)
    panel_d(pd_, Dd)
    kx = L.ax(160.0, 82.0, 20.0, 46.0)
    key_d(kx, Dd)
    probs = ns.lint(fig, max_w=180 * ns.MM)
    assert not probs, probs
    ns.save(fig, a.out, outdir=a.outdir or None, tight=False)


if __name__ == "__main__":
    main()
