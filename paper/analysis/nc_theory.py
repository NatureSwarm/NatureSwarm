#!/usr/bin/env python3
"""A quantitative theory of span of control and multilevel selection (paper_nature/notes/theory_note.md).

Deterministic analyses of stored episodes (no language-model call; fixed bootstrap seeds):

T1  the span-of-control law D(N) = D_8 - beta log2(N/8) (scripts/nc_span_theory_run.py holds the registered fit and
    prediction code): back-tests fitted on 8-32 drones and tested at 64 and 128 drones for the four stored models,
    leave-one-model-out prediction intervals, competing functional forms, the law on all sizes with a curvature term,
    and the order-error accounting behind it.
T2  the read-and-book decomposition S = S0 - alpha log2 L - b log2 B: alpha from the padding study, b from the
    raw-report coordinator's real scaling, and predictions for the centres whose read load L and bookkeeping load B
    grow differently with the team (the planner-tool, state-table, sharded and two-level coordinators).
T3  multilevel selection: the multilevel Price equation with contextual-analysis fitness (own and teammates' gene),
    the tournaments' selection gradients and the measured team-composition variances; predicted between- and
    within-team selection per generation and final gene frequencies with drift envelopes, against the measured
    partitions and frequencies, for the costless share and help genes and the costly share and help arms.
OOS the pre-registered out-of-sample test (registrations/prereg_span_theory.md): the registered predictions
    (experiments/nc/span_theory/predictions.json) and, when the test episodes exist, their evaluation.

Appends "## A quantitative theory of span of control and multilevel selection (T1-T3 exploratory; out-of-sample test
pre-registered)" at the end of experiments/RESULTS_NC.md (re-read just before; append only; --replace-own replaces this
script's own section only while it is the last one).

  python3 scripts/nc_theory.py [--boot 2000] [--print] [--no-md] [--replace-own] [--json out.json]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import math
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_span_theory_run as T  # noqa: E402

warnings.filterwarnings("ignore")
HEAD = ("## A quantitative theory of span of control and multilevel selection (T1-T3 exploratory; out-of-sample test "
        "pre-registered)")
RESULTS = ROOT / "experiments/RESULTS_NC.md"
RAW, TAB, SHD, TOOL, H2 = "hierarchy", "centre-table", "centre-shard", "centre-tool", "hierarchy2"
CHEAP, ARGON = list(T.CHEAP), T.ARGON
STORED = CHEAP + [ARGON]
MLAB = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
        "or/openai/gpt-oss-20b": "gpt-oss 20B", ARGON: "Gemini 4 Argon", "or/google/gemini-3.6-flash":
        "Gemini 3.6 Flash"}
WSETS = {"both": ("simple", "complex"), "simple": ("simple",), "complex": ("complex",)}
Z = T.Z95
N_D = 8                                   # drones per team (levels studies)


# ----------------------------------------------------------------------------- formatting
def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def s4(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.4f}"


def civ(m, lo, hi, f=s3):
    return f"{f(m)} [{f(lo)}, {f(hi)}]"


def nfmt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if np.isinf(v):
        return "beyond 128" if v > 0 else "-"
    return f"{v:.1f}"


def md_table(head, rows):
    return (["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def slope(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2 or np.ptp(x[ok]) == 0:
        return np.nan
    return float(np.polyfit(x[ok], y[ok], 1)[0])


# ----------------------------------------------------------------------------- resampling of world instances
def inst_boot(frames: dict, stat, B: int, seed: int = 0) -> tuple:
    """frames: {name: DataFrame(world, seed, value[, model])}. stat: {name: mean value} -> float. Each resample draws the
    three seeds with replacement within each world type (the same draw for every frame: centres, models and arms on
    the same world instances stay paired); the mean of a frame is the mean over its rows with the drawn
    multiplicities. Returns (estimate, lo, hi)."""
    inst = {}
    for k, d in frames.items():
        g = d.groupby(["world", "seed"]).value.agg(["sum", "count"])
        inst[k] = {(w, s): (r["sum"], r["count"]) for (w, s), r in g.iterrows()}
    worlds = sorted({w for d in inst.values() for w, _ in d})
    seeds = {w: sorted({s for d in inst.values() for ww, s in d if ww == w}) for w in worlds}

    def means(draw):
        out = {}
        for k, d in inst.items():
            tot = cnt = 0.0
            for w in worlds:
                for s in draw[w]:
                    if (w, s) in d:
                        tot += d[(w, s)][0]
                        cnt += d[(w, s)][1]
            out[k] = tot / cnt if cnt else np.nan
        return out
    est = stat(means(seeds))
    rng = np.random.default_rng(seed)
    vals = [stat(means({w: list(rng.choice(seeds[w], len(seeds[w]))) for w in worlds})) for _ in range(B)]
    vals = np.array([v for v in vals if np.isfinite(v)])
    return float(est), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def series(df: pd.DataFrame, value: str, xcol: str = "x", by=("world", "model", "seed")) -> pd.DataFrame:
    """Per series: least-squares slope of value on xcol."""
    out = []
    for k, g in df.groupby(list(by)):
        out.append(dict(zip(by, k), value=slope(g[xcol], g[value])))
    return pd.DataFrame(out)


# ============================================================================= T1
def t1_data(al) -> dict:
    """Per model and world set: D(N) by size, the calibration fit (8-32), predictions at 64 and 128, errors."""
    out = {}
    for m in [x for x in STORED + [T.MODEL] if x in set(al.model)]:
        for wk, ws in WSETS.items():
            cur = T.curve(al, m, ws)
            if not cur:
                continue
            ns, D = T.d_by_size(cur)
            if not ns:
                continue
            calcur = {k: v for k, v in cur.items() if k[1] in T.CAL_SIZES}
            D8, beta = T.law_fit(ns, D)
            obs = dict(zip(ns, D))
            cal_ns = [n for n in ns if n in T.CAL_SIZES]
            lin = np.polyfit([float(n) for n in cal_ns], [obs[n] for n in cal_ns], 1)
            out[(m, wk)] = {"cur": cur, "calcur": calcur, "sizes": ns, "D": D, "obs": obs, "D8": D8, "beta": beta,
                            "cal_sizes": cal_ns,
                            "pred": {n: T.law_pred(D8, beta, n) for n in T.TEST_SIZES},
                            "lin": {n: float(np.polyval(lin, n)) for n in T.TEST_SIZES},
                            "persist": {n: obs[max(cal_ns)] for n in T.TEST_SIZES}}
    return out


def tau_of(errs: list) -> float:
    z = [e / (T.x_of(n) - 2.0) for n, e in errs]
    return float(math.sqrt(np.mean(np.square(z)))) if z else np.nan


def t1_backtest(al, B: int) -> dict:
    """Back-tests on the four stored models: errors of the law and of the alternatives at 64 and 128 drones, the
    leave-one-model-out interval (tau from the other three models) and whether the observation falls inside; N*
    predicted from 8-32 drones against the breakpoint table's N*."""
    import nc_planner_tool as P
    data = t1_data(al)
    res = {}
    for wk in WSETS:
        errs = {m: [(n, data[(m, wk)]["obs"][n] - data[(m, wk)]["pred"][n]) for n in T.TEST_SIZES
                    if n in data[(m, wk)]["obs"]] for m in STORED if (m, wk) in data}
        tau_all = tau_of([e for v in errs.values() for e in v])
        for m in STORED:
            if (m, wk) not in data:
                continue
            d = data[(m, wk)]
            tau_lomo = tau_of([e for mm, v in errs.items() if mm != m for e in v])
            fits = T.boot_fits(d["calcur"], B)
            rows = {}
            for n in T.TEST_SIZES:
                if n not in d["obs"]:
                    continue
                p = T.predictive(d["D8"], d["beta"], fits, tau_lomo, n)
                o = d["obs"][n]
                rows[n] = {"obs": o, "pred": p["point"], "err": o - p["point"], "pi": p["pi"],
                           "inside": p["pi"][0] <= o <= p["pi"][1], "pi_s": p["pi_sampling"],
                           "inside_s": p["pi_sampling"][0] <= o <= p["pi_sampling"][1],
                           "lin_err": o - d["lin"][n], "persist_err": o - d["persist"][n]}
            nsp, kind = T.law_nstar(d["D8"], d["beta"])
            x, okind = P.crossing(d["sizes"], d["D"])
            obs_n = np.inf if okind == "beyond" else (8.0 if okind == "below" else 2 ** x)
            res[(m, wk)] = {"D8": d["D8"], "beta": d["beta"], "tau_lomo": tau_lomo, "tau_all": tau_all, "rows": rows,
                            "nstar_pred": (nsp, kind), "nstar_obs": (obs_n, okind),
                            "D8_ci": [float(np.nanpercentile(fits[:, 0], 2.5)), float(np.nanpercentile(fits[:, 0], 97.5))],
                            "beta_ci": [float(np.nanpercentile(fits[:, 1], 2.5)),
                                        float(np.nanpercentile(fits[:, 1], 97.5))]}
    return {"data": data, "res": res}


def t1_allsize(al, B: int) -> dict:
    """The law on every size run (least squares of D on x) and with a curvature term (D on x and x^2), with 95%
    intervals over resampled world instances (both worlds)."""
    out = {}
    for m in [x for x in STORED + [T.MODEL] if x in set(al.model)]:
        cur = T.curve(al, m, WSETS["both"])
        if not cur:
            continue
        worlds = sorted({w for w, _, _ in cur})
        seeds = {w: sorted({s for ww, _, s in cur if ww == w}) for w in worlds}
        ns, D = T.d_by_size(cur, seeds)
        if len(ns) < 4:
            continue

        def fit(ns_, D_):
            x = np.array([T.x_of(n) for n in ns_])
            y = np.array(D_)
            b1, b0 = np.polyfit(x, y, 1)
            c2 = np.polyfit(x, y, 2)[0]
            pred = b0 + b1 * x
            r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2) if np.ptp(y) > 0 else np.nan
            return b0, -b1, c2, r2
        est = fit(ns, D)
        rng = np.random.default_rng(3)
        bs = []
        for _ in range(B):
            draw = {w: list(rng.choice(seeds[w], len(seeds[w]))) for w in worlds}
            bn, bd = T.d_by_size(cur, draw)
            if len(bn) == len(ns):
                bs.append(fit(bn, bd))
        bs = np.array(bs)
        out[m] = {"sizes": ns, "D": D, "D8": est[0], "beta": est[1], "c2": est[2], "r2": est[3],
                  "D8_ci": np.percentile(bs[:, 0], [2.5, 97.5]).tolist(),
                  "beta_ci": np.percentile(bs[:, 1], [2.5, 97.5]).tolist(),
                  "c2_ci": np.percentile(bs[:, 2], [2.5, 97.5]).tolist()}
    return out


def order_errors(al, cl) -> pd.DataFrame:
    """Per raw-report coordinator episode: shares of ordered drones with no valid order, a duplicate or stale site
    order, and an order to another district (per call summed, then over the episode), with the coordinator's and the
    comparator's score."""
    c = cl[(cl.design == RAW) & (cl.agent == -1) & (cl.ready > 0)]
    key = ["world", "n", "model", "seed"]
    g = c.groupby(key)[["ready", "missing", "dup", "stale", "far"]].sum().reset_index()
    g["e_book"] = (g.missing + g.dup + g.stale) / g.ready
    g["e_far"] = g.far / g.ready
    rows = []
    for m in [x for x in STORED + [T.MODEL] if x in set(al.model)]:
        cur = T.curve(al, m, WSETS["both"])
        for (w, n, s), (cv, bv) in cur.items():
            r = g[(g.world == w) & (g.n == n) & (g.model == m) & (g.seed == s)]
            if len(r):
                rows.append({"world": w, "n": n, "model": m, "seed": s, "x": T.x_of(n), "S_c": cv, "S_b": bv,
                             "D": cv - bv, "e_book": float(r.e_book.iloc[0]), "e_far": float(r.e_far.iloc[0])})
    return pd.DataFrame(rows)


def t1_mechanism(al, cl, B: int) -> dict:
    """Slopes per doubling (mean over series world x seed, 95% interval over resampled world instances) of the
    coordinator's score, the comparator's score, D, and the order-error shares; kappa = -(coordinator slope) / (error
    slope): the score lost per unit of the bad-order share, which the order-error derivation takes as common to models."""
    E = order_errors(al, cl)
    out = {}
    for m, g in E.groupby("model"):
        fr = {k: series(g, k, by=("world", "seed")) for k in ("S_c", "S_b", "D", "e_book", "e_far")}
        res = {k: inst_boot({"a": v}, lambda mm: mm["a"], B, seed=4) for k, v in fr.items()}
        res["kappa_book"] = inst_boot({"s": fr["S_c"], "e": fr["e_book"]},
                                      lambda mm: -mm["s"] / mm["e"] if mm["e"] > 1e-9 else np.nan, B, seed=5)
        out[m] = res
        out[m]["levels"] = g.groupby("n")[["S_c", "S_b", "D", "e_book", "e_far"]].mean().to_dict()
    return out


# ============================================================================= T2
def t2_frames(al, cl):
    """Per-series slopes per doubling of the team (x = log2(N/8)) of the coordinator's score, log2 read load L (prompt
    tokens of the deciding call) and log2 bookkeeping load B (idle drones ordered per deciding call; for the planner-tool
    coordinator also the orders it writes that change the planner's proposal), for the three cheap models."""
    import nc_planner_tool as P
    key = ["world", "n", "design", "model", "seed"]
    c = cl[cl.model.isin(CHEAP)]
    dec = c[((c.design.isin([RAW, TAB, TOOL])) & (c.agent == -1)) | ((c.design.isin([SHD, H2])) & (c.agent <= -2))]
    dec = dec[dec.ready > 0]
    Bm = dec.groupby(key).agg(B=("ready", "mean"), L=("prompt", "mean")).reset_index()
    A = al[al.model.isin(CHEAP) & al.design.isin([RAW, TAB, TOOL, SHD, H2])].merge(Bm, on=key, how="left")
    A["x"] = np.log2(A.n / 8.0)
    A["lL"], A["lB"] = np.log2(A.L), np.log2(A.B)
    D = P.tool_rows()
    D = D[D.model.isin(CHEAP)]
    g = D.groupby(["world", "n", "model", "seed", "call"]).agg(orders=("changed", "size"),
                                                               changed=("changed", "sum")).reset_index()
    e = g.groupby(["world", "n", "model", "seed"]).agg(Bw=("changed", "mean"), Ball=("orders", "mean")).reset_index()
    e["design"] = TOOL
    A = A.merge(e, on=["world", "n", "model", "seed", "design"], how="left")
    A["lBw"] = np.log2(A.Bw.clip(lower=1e-3))
    A["w"] = A.Bw / A.Ball
    return A


def t2_padding(B: int) -> dict:
    """alpha: minus the slope of fraction rescued per doubling of prompt tokens per call when only the prompt grows (the
    padding study's four points per series: unpadded 8-drone coordinator, padded to the 32-, 64- and 128-drone
    lengths), per padding type and pooled, all three cheap models and each model."""
    import nc_read_padding as RP
    E, _ = RP.load()
    E = E[E.model.isin(CHEAP)]
    out = {"E": E}
    fr = {}
    for kind in ("foreign", "neutral"):
        d = RP.pad_series(E, kind)
        fr[kind] = d
    both = pd.concat([fr["foreign"], fr["neutral"]])
    fr["both"] = both
    out["frames"] = fr
    for kind, d in fr.items():
        out[kind] = inst_boot({"a": d}, lambda mm: -mm["a"], B, seed=6)
        for m in CHEAP:
            out[(kind, m)] = inst_boot({"a": d[d.model == m]}, lambda mm: -mm["a"], B, seed=6)
    return out


ARMS = [(RAW, "raw-report coordinator"), (TAB, "state-table coordinator"), (TOOL, "tool-using coordinator"),
        (SHD, "sharded coordinator (district calls)"), (H2, "two-level coordinator (group calls)")]


def t2_model(al, cl, B: int) -> dict:
    """alpha from padding; lambda (dlog2 L / dlog2 N) and theta (dlog2 B / dlog2 N) per arm; b from the raw-report
    coordinator, b = (-s_raw - alpha lambda_raw) / theta_raw; predicted slopes s_pred = -(alpha lambda + b theta) for the
    other arms against the observed slopes, all on paired resamples of world instances."""
    A = t2_frames(al, cl)
    pad = t2_padding(B)
    alpha_fr = pad["frames"]["both"]
    fr = {"alpha": alpha_fr}
    for d, _ in ARMS:
        X = A[A.design == d]
        fr[f"s|{d}"] = series(X, "score")
        fr[f"l|{d}"] = series(X, "lL")
        fr[f"t|{d}"] = series(X, "lB")
    X = A[A.design == TOOL]
    fr["tw|tool"] = series(X, "lBw")
    for m in CHEAP:
        fr[f"alpha|{m}"] = alpha_fr[alpha_fr.model == m]
        Xm = A[(A.design == RAW) & (A.model == m)]
        fr[f"s|raw|{m}"] = series(Xm, "score")
        fr[f"l|raw|{m}"] = series(Xm, "lL")
        fr[f"t|raw|{m}"] = series(Xm, "lB")
        for d in (TOOL, TAB):
            Xd = A[(A.design == d) & (A.model == m)]
            fr[f"s|{d}|{m}"] = series(Xd, "score")
            fr[f"l|{d}|{m}"] = series(Xd, "lL")
            fr[f"t|{d}|{m}"] = series(Xd, "lB")

    def b_of(mm, sfx=""):
        return (-mm[f"s|{RAW}"] - (-mm["alpha"]) * mm[f"l|{RAW}"]) / mm[f"t|{RAW}"]

    stats = {"alpha": lambda mm: -mm["alpha"], "b": b_of}
    for d, _ in ARMS:
        stats[f"obs|{d}"] = (lambda dd: lambda mm: mm[f"s|{dd}"])(d)
        stats[f"lam|{d}"] = (lambda dd: lambda mm: mm[f"l|{dd}"])(d)
        stats[f"theta|{d}"] = (lambda dd: lambda mm: mm[f"t|{dd}"])(d)
        stats[f"pred|{d}"] = (lambda dd: lambda mm: (-mm["alpha"]) * -mm[f"l|{dd}"] - b_of(mm) * mm[f"t|{dd}"])(d)
        stats[f"read|{d}"] = (lambda dd: lambda mm: (-mm["alpha"]) * -mm[f"l|{dd}"])(d)
        stats[f"miss|{d}"] = (lambda dd: lambda mm: mm[f"s|{dd}"] - ((-mm["alpha"]) * -mm[f"l|{dd}"]
                                                                   - b_of(mm) * mm[f"t|{dd}"]))(d)
    stats["theta_w|tool"] = lambda mm: mm["tw|tool"]
    stats["pred_w|tool"] = lambda mm: (-mm["alpha"]) * -mm[f"l|{TOOL}"] - b_of(mm) * mm["tw|tool"]
    stats["read_share|raw"] = lambda mm: (-mm["alpha"]) * mm[f"l|{RAW}"] / -mm[f"s|{RAW}"]
    for m in CHEAP:
        stats[f"alpha|{m}"] = (lambda mm_, m=m: -mm_[f"alpha|{m}"])
        stats[f"obs|raw|{m}"] = (lambda mm_, m=m: mm_[f"s|raw|{m}"])
        stats[f"bm|{m}"] = (lambda mm_, m=m: (-mm_[f"s|raw|{m}"] + mm_[f"alpha|{m}"] * mm_[f"l|raw|{m}"])
                            / mm_[f"t|raw|{m}"])
        stats[f"read_share|{m}"] = (lambda mm_, m=m: -mm_[f"alpha|{m}"] * mm_[f"l|raw|{m}"] / -mm_[f"s|raw|{m}"])
        stats[f"pred_pooled_b|raw|{m}"] = (lambda mm_, m=m: mm_[f"alpha|{m}"] * mm_[f"l|raw|{m}"]
                                           - b_of(mm_) * mm_[f"t|raw|{m}"])
        for d in (TOOL, TAB):
            stats[f"obs|{d}|{m}"] = (lambda mm_, m=m, d=d: mm_[f"s|{d}|{m}"])
            stats[f"pred_own|{d}|{m}"] = (lambda mm_, m=m, d=d: mm_[f"alpha|{m}"] * mm_[f"l|{d}|{m}"]
                                          - (0.0 if d == TOOL else
                                             (-mm_[f"s|raw|{m}"] + mm_[f"alpha|{m}"] * mm_[f"l|raw|{m}"])
                                             / mm_[f"t|raw|{m}"] * mm_[f"t|{d}|{m}"]))
    res = {k: inst_boot(fr, f, B, seed=7) for k, f in stats.items()}
    lev = A.groupby(["design", "n"])[["score", "L", "B", "Bw", "w"]].mean()
    return {"res": res, "pad": pad, "levels": lev}


# ============================================================================= T3
def _expected(f) -> np.ndarray:
    """Expected offspring under binary tournaments on fitness f (2 x share of wins against the others, ties half)."""
    f = np.asarray(f, float).round(9)
    n = len(f)
    return np.array([2 * (np.sum(f < f[a]) + 0.5 * (np.sum(f == f[a]) - 1)) / (n - 1) for a in range(n)])


def _cov(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(((a - a.mean()) * (b - b.mean())).mean())


def _ols(X, y):
    X, y = np.asarray(X, float), np.asarray(y, float)
    return np.linalg.lstsq(X, y, rcond=None)[0]


def t3_studies() -> list:
    """(study label, gene label, gene index, candidate, histories, premise records, evolution records, module)."""
    import nc_levels as NL
    import nc_levels_costly as NLC
    from natureswarm.rescueenv import levels as L
    from natureswarm.rescueenv import levels_costly as LC
    out = []
    H = NL.histories(NL.MODEL, "C2")
    cand = L.CANDIDATES["C2"]
    prem = [rec for cn, lab, rec in NL.premise_records(NL.MODEL, ["C1"]) if lab.startswith("random")]
    evo, seen = [], set()
    reps0 = [k for k in range(5) if all((rg, k) in H for rg in ("I", "G", "K", "R"))]
    for (rg, k), h in H.items():
        if rg not in ("I", "G", "R") or k not in reps0:
            continue
        for gen, key, rec in NL.evo_episodes(NL.MODEL, h):
            ident = (rec["mission"], key, rec["seed"])
            if ident not in seen:
                seen.add(ident)
                evo.append(rec)
    reps = [k for k in range(5) if all((rg, k) in H for rg in ("I", "G", "K", "R"))]   # the registered units (0-4)
    H = {(rg, k): h for (rg, k), h in H.items() if k in reps}
    prem_all = prem
    for gi, gl in ((0, "share"), (1, "help")):
        out.append({"study": "costless", "gene": gl, "gi": gi, "cand": cand, "H": H, "prem": prem, "evo": evo,
                    "prem_team": prem_all, "label": f"costless {gl} (C2)", "reps": reps})
    for cn in ("share", "help"):
        Hc = NLC.histories(cn)
        cc = LC.CANDIDATES[cn]
        allc = [rec for lab, rec in NLC.premise_records(cn)]
        premc = [rec for lab, rec in NLC.premise_records(cn) if lab.startswith("random")]
        reps = [k for k in range(20) if all((rg, k) in Hc for rg in ("I", "G", "K", "R"))]
        Hc = {(rg, k): h for (rg, k), h in Hc.items() if k in reps}
        evoc, seen = [], set()
        for (rg, k), h in Hc.items():
            if rg not in ("I", "G", "R"):
                continue
            for gen, key, rec in NLC.evo_episodes(h):
                ident = (rec["mission"], key, rec["seed"])
                if ident not in seen:
                    seen.add(ident)
                    evoc.append(rec)
        out.append({"study": "costly", "gene": cn, "gi": cc.gene, "cand": cc, "H": Hc, "prem": premc, "evo": evoc,
                    "prem_team": allc, "label": f"costly {cn} arm", "reps": reps})
    return out


def contextual(recs, gi) -> dict:
    """Credit (split rule) on own gene and teammates' mean of that gene, with the other genes (own and teammates') and a
    mission effect as controls; one row per drone-episode. Returns own (minus the cost c), mates (the benefit b)."""
    rows, y = [], []
    for rec in recs:
        lv = rec["result"]["levels"]
        gs = [tuple(int(v) for v in g) for g in lv["genomes"]]
        cr = lv["credit"]["split"]
        free = [k for k in range(3) if len({g[k] for g in gs}) > 1 or k == gi]
        for i, g in enumerate(gs):
            oth = [gs[j] for j in range(len(gs)) if j != i]
            r = {"const": 1.0, "wild": float("wildfire" in rec["mission"] or "fire3" in rec["mission"])}
            for k in range(3):
                r[f"own{k}"] = float(g[k])
                r[f"mate{k}"] = float(np.mean([o[k] for o in oth]))
            rows.append(r)
            y.append(float(cr[i]))
    D = pd.DataFrame(rows)
    cols = ["const", "wild"] + [c for c in D.columns if c.startswith(("own", "mate")) and D[c].std() > 1e-9]
    cols = [c for c in cols if c in D]
    beta = _ols(D[cols].to_numpy(), y)
    b = dict(zip(cols, beta))
    return {"own": b.get(f"own{gi}", np.nan), "mates": b.get(f"mate{gi}", np.nan), "n": len(y),
            "all": {k: (b.get(f"own{k}", 0.0), b.get(f"mate{k}", 0.0)) for k in range(3)}}


def team_coef(recs, gi) -> float:
    """tau: team score on the team-mean gene (other genes' team means and a mission effect as controls)."""
    rows, y = [], []
    for rec in recs:
        gs = [tuple(int(v) for v in g) for g in rec["result"]["levels"]["genomes"]]
        r = {"const": 1.0, "wild": float("wildfire" in rec["mission"] or "fire3" in rec["mission"])}
        for k in range(3):
            r[f"t{k}"] = float(np.mean([g[k] for g in gs]))
        rows.append(r)
        y.append(float(rec["result"]["score"]))
    D = pd.DataFrame(rows)
    cols = ["const", "wild"] + [c for c in D.columns if c.startswith("t") and D[c].std() > 1e-9]
    b = dict(zip(cols, _ols(D[cols].to_numpy(), y)))
    return {"tau": float(b.get(f"t{gi}", np.nan)), "all": {k: float(b.get(f"t{k}", 0.0)) for k in range(3)}}


def history_terms(h, gi, other=()) -> list:
    """Per generation of one run: the gene's frequency p, team-composition variances (V_b: variance of team means;
    V_w: mean within-team variance; both 1/n), the tournaments' selection gradients (slope of expected offspring on
    credit among the 64 drones; on team score among the 8 teams), the realized Price terms (between, within,
    transmission) and the same terms with expected offspring."""
    from natureswarm.rescueenv import levels as L
    hist = h["history"]
    rg = h["regime"]
    out = []
    for i, x in enumerate(hist):
        teams = [L.team_from_key(k) for k in x["teams"]]
        z = np.array([[float(g[gi]) for g in t] for t in teams])
        if i + 1 < len(hist):
            nxt, par = [L.team_from_key(k) for k in hist[i + 1]["teams"]], hist[i + 1]["parents_of_this"]
        else:
            nxt, par = [[tuple(g) for g in t] for t in h["next_population"]], h["next_parents"]
        par = [[tuple(p) for p in row] for row in par]
        realized = L.price(teams, lambda g: float(g[gi]), L.offspring_counts(par), nxt)
        cred = np.array(x["credit"], float)
        ts = np.array(x["team_score"], float)
        Zt = z.mean(axis=1)
        e_ind = _expected(cred.flatten()).reshape(cred.shape)
        e_team = _expected(ts)
        s_I = _cov(e_ind.flatten(), cred.flatten()) / max(1e-12, np.var(cred.flatten()))
        s_T = _cov(e_team, ts) / max(1e-12, np.var(ts))
        if rg == "I":
            w = e_ind / e_ind.mean()
        elif rg in ("G", "G25", "K"):
            w = np.repeat((e_team / e_team.mean())[:, None], z.shape[1], axis=1)
        else:
            w = np.ones_like(z)
        W = w.mean(axis=1)
        exp_b = _cov(W, Zt)
        exp_w = float((((w - W[:, None]) * (z - Zt[:, None])).mean(axis=1)).mean())
        cross = {}
        for k in other:
            y = np.array([[float(g[k]) for g in t] for t in teams])
            Yt = y.mean(axis=1)
            cross[k] = (_cov(Zt, Yt), float((((z - Zt[:, None]) * (y - Yt[:, None])).mean(axis=1)).mean()))
        out.append({"gen": x["generation"], "p": float(z.mean()), "Vb": float(np.var(Zt)),
                    "Vw": float(z.var(axis=1).mean()), "s_I": s_I, "s_T": s_T, "cross": cross,
                    "between": realized["between"], "within": realized["within"],
                    "transmission": realized["transmission"], "dz": realized["dz"],
                    "exp_between": exp_b, "exp_within": exp_w, "p_next": float(np.mean([g[gi] for t in nxt for g in t]))})
    return out


def t3_predict(st: dict, coefs: dict, tau: float, terms: dict, mu: float = 0.02, tau_all: dict = None) -> dict:
    """Predicted per-generation terms for each regime from the contextual coefficients (own = -c, mates = b), the team
    coefficient tau and each regime's measured variances and selection gradients (means over its generations):
    I: between s_I (own + mates) V_b, within s_I (own - mates/(n-1)) V_w; G, G25, K: between s_T tau V_b, within 0;
    R: 0 and 0. Final frequency: p_0 = 0.5 plus eight generations of selection and mutation mu (1 - 2p), iterated
    with the variances scaled by p(1-p) / their mean p(1-p). Drift envelope (SD of a run's final frequency without
    selection): I and R, 64 parents drawn per generation, sqrt(sum p(1-p)/64); G and G25, 8 parent teams,
    sqrt(sum V_b/8); K, 8 clonal teams, sqrt(p(1-p)(1-(7/8)^8))."""
    own, mates = coefs["own"], coefs["mates"]
    out = {}
    for rg, rows in terms.items():
        if not rows:
            continue
        Vb = np.mean([r["Vb"] for r in rows])
        Vw = np.mean([r["Vw"] for r in rows])
        pq = np.mean([r["p"] * (1 - r["p"]) for r in rows])
        sI = np.mean([r["s_I"] for r in rows])
        sT = np.mean([r["s_T"] for r in rows])
        # correlated free genes (the costless study's share and help): their covariances with this gene carry their
        # own effects (the multivariate form of the same terms)
        ks = sorted({k for r in rows for k in r["cross"]})
        Cb = {k: np.mean([r["cross"][k][0] for r in rows]) for k in ks}
        Cw = {k: np.mean([r["cross"][k][1] for r in rows]) for k in ks}
        ca, ta = coefs.get("all", {}), (tau_all or {})
        xb_I = sum((ca[k][0] + ca[k][1]) * Cb[k] for k in ks if k in ca)
        xw_I = sum((ca[k][0] - ca[k][1] / (N_D - 1)) * Cw[k] for k in ks if k in ca)
        xb_T = sum(ta.get(k, 0.0) * Cb[k] for k in ks)
        if rg == "I":
            pb, pw = sI * ((own + mates) * Vb + xb_I), sI * ((own - mates / (N_D - 1)) * Vw + xw_I)
        elif rg in ("G", "G25", "K"):
            pb, pw = sT * (tau * Vb + xb_T), 0.0
        else:
            pb, pw = 0.0, 0.0
        p = 0.5
        for _ in range(8):
            scale = p * (1 - p) / pq if pq > 0 else 0.0
            p = min(1.0, max(0.0, p + (pb + pw) * scale + mu * (1 - 2 * p)))
        if rg in ("I", "R"):
            drift = math.sqrt(8 * 0.25 / 64)
        elif rg in ("G", "G25"):
            drift = math.sqrt(8 * Vb / 8)
        else:
            drift = math.sqrt(0.25 * (1 - (7 / 8) ** 8))
        r_reg = (Vb - Vw / (N_D - 1)) / (Vb + Vw) if Vb + Vw > 0 else np.nan
        out[rg] = {"between": pb, "within": pw, "total": pb + pw, "final": p, "drift_sd": drift, "Vb": Vb, "Vw": Vw,
                   "Cb": Cb, "Cw": Cw,
                   "s_I": sI, "s_T": sT, "r": r_reg,
                   "hamilton": (sI * (Vb + Vw) * (own + r_reg * mates)) if rg == "I" else np.nan}
    return out


def t3(B: int) -> list:
    out = []
    for st in t3_studies():
        gi = st["gi"]
        terms = defaultdict(list)
        finals = defaultdict(list)
        for (rg, k), h in sorted(st["H"].items()):
            rows = history_terms(h, gi, other=[k for k in st["cand"].free if k != gi])
            terms[rg] += rows
            finals[rg].append(float(np.mean([g[gi] for t in h["next_population"] for g in t])))
        coef_p = contextual(st["prem"], gi) if st["prem"] else {"own": np.nan, "mates": np.nan, "n": 0}
        coef_e = contextual(st["evo"], gi)
        tp = team_coef(st["prem_team"], gi) if st["prem_team"] else {"tau": np.nan, "all": {}}
        te = team_coef(st["evo"], gi)
        tau_p, tau_e = tp["tau"], te["tau"]
        pred_p = t3_predict(st, coef_p, tau_p, terms, tau_all=tp["all"])
        pred_e = t3_predict(st, coef_e, tau_e, terms, tau_all=te["all"])
        meas = {}
        for rg, rows in terms.items():
            per_run = defaultdict(list)
            meas[rg] = {k: float(np.mean([r[k] for r in rows])) for k in ("between", "within", "transmission", "dz",
                                                                          "exp_between", "exp_within")}
            v = np.array(finals[rg])
            meas[rg]["final_mean"] = float(v.mean())
            meas[rg]["final_sd"] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
            meas[rg]["runs"] = len(v)
            meas[rg]["finals"] = v.tolist()
            # 95% interval of the per-generation terms over generation steps (bootstrap)
            rng = np.random.default_rng(8)
            for k in ("between", "within", "exp_between", "exp_within"):
                a = np.array([r[k] for r in rows])
                bs = a[rng.integers(0, len(a), size=(B, len(a)))].mean(axis=1)
                meas[rg][k + "_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out.append({"label": st["label"], "study": st["study"], "gene": st["gene"], "coef_p": coef_p,
                    "coef_e": coef_e, "tau_p": tau_p, "tau_e": tau_e, "pred_p": pred_p, "pred_e": pred_e,
                    "meas": meas})
    return out


# ============================================================================= OOS
def oos(al, cl=None) -> dict:
    if not T.PREDICTIONS.exists():
        return {}
    pred = json.loads(T.PREDICTIONS.read_text())
    ok, why = T.predictions_registered()
    out = {"pred": pred, "registered": (ok, why)}
    have = [n for n in T.TEST_SIZES if all(T.ep_path(j).exists() for j in T.jobs(sizes=[n], worlds=tuple(pred["worlds"])))]
    if not have:
        return out
    out["eval"] = T.evaluate(al, pred)
    # descriptive: each world separately (tau from that world's back-test), the law on all five sizes
    per = {}
    for wk in ("simple", "complex"):
        ws = WSETS[wk]
        cur = T.curve(al, pred["model"], ws)
        calcur = {k: v for k, v in cur.items() if k[1] in T.CAL_SIZES}
        ns, D = T.d_by_size(calcur)
        D8, beta = T.law_fit(ns, D)
        tau = T.backtest(al, worlds=ws)["tau"]
        fits = T.boot_fits(calcur, 2000)
        obs = dict(zip(*T.d_by_size(cur)))
        per[wk] = {"D8": D8, "beta": beta, "tau": tau, "obs": obs,
                   "pred": {n: T.predictive(D8, beta, fits, tau, n) for n in T.TEST_SIZES}}
    out["per_world"] = per
    # mechanism by size (the span study's measures)
    A = al[(al.model == pred["model"]) & (al.design == RAW)]
    out["mech"] = A.groupby("n")[["score", "in_coord", "out_coord", "quality", "dup_ord", "stale_ord", "far_ord",
                                  "trunc_coord", "calls"]].mean()
    rows = [json.loads(x) for x in T.CALL_LOG.read_text().splitlines() if x.strip()] if T.CALL_LOG.exists() else []
    out["calls_log"] = rows
    # spend
    led = T.ledger_rows()
    ep = [r for r in led if r.get("row") == "episode"]
    out["spend"] = {"total": T.ledger_total(), "probe": sum(r["api_usd"] for r in led if r.get("row") == "probe"),
                    "episodes": {n: (sum(1 for r in ep if r["n"] == n), sum(r["api_usd"] for r in ep if r["n"] == n))
                                 for n in T.CAL_SIZES + T.TEST_SIZES},
                    "episode_rows": len(ep)}
    return out


# ============================================================================= markdown
def md_t1(BT, ALL, MECH) -> list:
    L = ["### T1. The span-of-control law", "",
         ("Model: D(N) = D_8 - beta log2(N/8), D(N) the raw-report coordinator's fraction rescued minus the best "
          "decentralized design (the breakpoint table's D(N): per cell the best of bee, Mosaic and threshold2 with the "
          "same model; for Gemini 4 Argon and any model without its own decentralized runs, those designs each "
          "averaged over the three cheap models), the mean of the two worlds' means over seeds 0-2. Derivation "
          "(theory note T1): if each order the centre writes wastes a drone's time with a probability that rises by a "
          "constant amount per doubling of the load it tracks per call, the loss per wasted order is constant and the "
          "decentralized designs' score is nearly flat in N, the advantage falls linearly in log2 N and the breakpoint "
          "is N* = 8 x 2^(D_8/beta). Back-test: the law fitted on 8, 16 and 32 drones (Argon: 8 and 32) and tested at "
          "64 and 128 drones; leave-one-model-out interval: the registered rule of the out-of-sample test "
          "(point +/- 1.96 sqrt(se_fit^2 + (tau (x - 2))^2), se_fit over 2,000 resamples of world instances) with tau "
          "measured on the other three models; 'strict': the sampling-only interval. Alternatives: a straight line in "
          "N fitted on the same sizes, and persistence (D(32))."), ""]
    rows = []
    for wk in WSETS:
        for m in STORED:
            r = BT["res"].get((m, wk))
            if not r:
                continue
            for n, x in r["rows"].items():
                rows.append([wk, MLAB[m], civ(r["D8"], *r["D8_ci"]), civ(r["beta"], *r["beta_ci"]), n, s3(x["pred"]),
                             s3(x["obs"]), s3(x["err"]), f"[{s3(x['pi'][0])}, {s3(x['pi'][1])}]",
                             "yes" if x["inside"] else "no", "yes" if x["inside_s"] else "no", s3(x["lin_err"]),
                             s3(x["persist_err"])])
    L += md_table(["worlds", "model", "D_8 (fit 8-32) [95% CI]", "beta (fit 8-32) [95% CI]", "N", "predicted D(N)",
                   "observed D(N)", "error (observed - predicted)", "leave-one-model-out 95% interval", "inside",
                   "inside (strict)", "error, straight line in N", "error, persistence"], rows) + [""]
    # summary of errors
    rows = []
    for wk in WSETS:
        errs = defaultdict(list)
        for m in STORED:
            r = BT["res"].get((m, wk))
            if not r:
                continue
            for n, x in r["rows"].items():
                errs[(n, "law")].append(x["err"])
                errs[(n, "lin")].append(x["lin_err"])
                errs[(n, "per")].append(x["persist_err"])
                errs[(n, "in")].append(x["inside"])
                errs[(n, "ins")].append(x["inside_s"])
        for n in T.TEST_SIZES:
            rm = lambda v: float(np.sqrt(np.mean(np.square(v)))) if v else np.nan  # noqa: E731
            rows.append([wk, n, f3(rm(errs[(n, "law")])), f3(rm(errs[(n, "lin")])), f3(rm(errs[(n, "per")])),
                         f3(rm([e for e, m in zip(errs[(n, "law")], STORED) if m != "or/openai/gpt-oss-20b"])),
                         f"{sum(errs[(n, 'in')])} of {len(errs[(n, 'in')])}",
                         f"{sum(errs[(n, 'ins')])} of {len(errs[(n, 'ins')])}"])
    L += ["Root-mean-square error over the four stored models (and without gpt-oss 20B), and coverage of the "
          "intervals:", ""]
    L += md_table(["worlds", "N", "RMSE, law", "RMSE, straight line in N", "RMSE, persistence",
                   "RMSE, law, without gpt-oss 20B", "inside the leave-one-model-out interval", "inside (strict)"],
                  rows) + [""]
    rows = []
    for m in STORED:
        r = BT["res"].get((m, "both"))
        if not r:
            continue
        nsp, kind = r["nstar_pred"]
        no, okind = r["nstar_obs"]
        pt = {"in": (f"beyond 128 ({nsp:,.0f})" if nsp > 128 else nfmt(nsp)), "below": "8 or fewer",
              "never": "never"}[kind]
        ob = {"in": nfmt(no), "below": "8 or fewer", "beyond": "beyond 128"}[okind]
        rows.append([MLAB[m], pt, ob, f3(r["tau_lomo"])])
    L += ["Breakpoint N* predicted from 8-32 drones (both worlds) and observed (the breakpoint table's crossing rule "
          "over every size run):", ""]
    L += md_table(["model", "N* predicted (law, 8-32 drones)", "N* observed", "tau of the other three models"],
                  rows) + [""]
    rows = []
    for m, r in ALL.items():
        rows.append([MLAB.get(m, m), ", ".join(f"{n}: {s3(d)}" for n, d in zip(r["sizes"], r["D"])),
                     civ(r["D8"], *r["D8_ci"]), civ(r["beta"], *r["beta_ci"]), f3(r["r2"]), civ(r["c2"], *r["c2_ci"])])
    L += ["The law on every size run (both worlds; least squares on the size means) and the curvature term c2 of "
          "D = a + b x + c2 x^2 (below 0: the decline accelerates; 95% intervals over resampled world instances):", ""]
    L += md_table(["model", "D(N) by team size", "D_8 [95% CI]", "beta [95% CI]", "R^2 of the line",
                   "c2 [95% CI]"], rows) + [""]
    rows = []
    for m, r in MECH.items():
        kap = (civ(*r["kappa_book"], f=f3) if r["e_book"][1] > 0 else
               "undefined (the error share does not rise)")
        rows.append([MLAB.get(m, m), civ(*r["S_c"]), civ(*r["S_b"]), civ(*r["D"]), civ(*r["e_book"]),
                     civ(*r["e_far"]), kap])
    L += [("Order-error accounting (both worlds; slopes per doubling of the team, mean over series, 95% intervals over "
           "resampled world instances): the coordinator's score, the comparator's score, D, the share of ordered "
           "drones with no valid order or a duplicate or stale site order ('bookkeeping errors'), the share sent to "
           "another district, and kappa = -(coordinator slope) / (bookkeeping-error slope), the score lost per unit of "
           "the bookkeeping-error share, which the derivation takes as common to the models:"), ""]
    L += md_table(["model", "coordinator", "comparator", "D", "bookkeeping-error share", "cross-district share",
                   "kappa"], rows) + [""]
    return L


def md_t2(R2) -> list:
    r = R2["res"]
    lev = R2["levels"]
    L = ["### T2. Reading and bookkeeping", "",
         ("Model: S = S0 - alpha log2 L - b log2 B for a centre's fraction rescued S, with L its prompt tokens per "
          "deciding call (read load) and B the orders it must write and keep consistent per call (bookkeeping load: "
          "idle drones ordered per call). Across team sizes L ~ N^lambda and B ~ N^theta, so the slope per doubling of "
          "the team is s = -(alpha lambda + b theta). alpha is identified by the padding study (only L grows: the "
          "slope of fraction rescued per doubling of prompt tokens, foreign and neutral padding pooled, 18 + 18 "
          "series); b by the raw-report coordinator's real scaling, b = (-s_raw - alpha lambda_raw) / theta_raw. The "
          "other centres are predictions: the planner-tool coordinator (the planner supplies a consistent order for "
          "every drone, so its bookkeeping load is removed and s = -alpha lambda), the state-table coordinator (it "
          "writes every order), the sharded and the two-level coordinators (their deciding calls keep L and B nearly "
          "constant). Slopes are means over series (world, model, seed; three cheap models), lambda and theta the "
          "slopes of log2 L and log2 B per doubling of N; 95% intervals over 2,000 paired resamples of world "
          "instances (every arm and the padding series resampled together)."), ""]
    L += [f"- alpha (padding, both types) = {civ(*r['alpha'], f=s4)} per doubling of prompt tokens (foreign "
          f"{civ(*R2['pad']['foreign'], f=s4)}, neutral {civ(*R2['pad']['neutral'], f=s4)}).",
          f"- b (raw-report coordinator) = {civ(*r['b'], f=s4)} per doubling of the orders per call; reading's share of "
          f"the raw coordinator's decline, alpha lambda / |s_raw| = {civ(*r['read_share|raw'], f=f3)}.", ""]
    rows = []
    for d, lab in ARMS:
        rows.append([lab, civ(*r[f"lam|{d}"], f=f3), civ(*r[f"theta|{d}"], f=f3), civ(*r[f"read|{d}"], f=s4),
                     civ(*r[f"pred|{d}"], f=s4) if d != RAW else "(fitted)", civ(*r[f"obs|{d}"], f=s4),
                     civ(*r[f"miss|{d}"], f=s4) if d != RAW else "-"])
    rows.append(["tool-using coordinator, bookkeeping removed (the T2 prediction)", civ(*r[f"lam|{TOOL}"], f=f3), "0",
                 civ(*r[f"read|{TOOL}"], f=s4), civ(*r[f"read|{TOOL}"], f=s4), civ(*r[f"obs|{TOOL}"], f=s4),
                 s4(r[f"obs|{TOOL}"][0] - r[f"read|{TOOL}"][0])])
    rows.append(["tool-using coordinator, B = orders that change the proposal", civ(*r[f"lam|{TOOL}"], f=f3),
                 civ(*r["theta_w|tool"], f=f3), civ(*r[f"read|{TOOL}"], f=s4), civ(*r["pred_w|tool"], f=s4),
                 civ(*r[f"obs|{TOOL}"], f=s4), s4(r[f"obs|{TOOL}"][0] - r["pred_w|tool"][0])])
    L += md_table(["centre", "lambda (log2 L per doubling)", "theta (log2 B per doubling)",
                   "reading term -alpha lambda", "predicted slope", "observed slope", "observed - predicted"], rows)
    L += [""]
    rows = []
    for d, lab in ARMS:
        for n in T.CAL_SIZES + T.TEST_SIZES:
            if (d, n) in lev.index:
                x = lev.loc[(d, n)]
                rows.append([lab, n, f3(x.score), f"{x.L:,.0f}", f"{x.B:.1f}",
                             f"{x.Bw:.2f} ({x.w:.3f})" if d == TOOL and np.isfinite(x.Bw) else "-"])
    L += ["Levels (mean of the three cheap models over worlds and seeds): fraction rescued, read load L and bookkeeping "
          "load B per deciding call; for the planner-tool coordinator also the orders per call that change the "
          "proposal (and their share of its orders):", ""]
    L += md_table(["centre", "drones", "fraction rescued", "L (prompt tokens per call)", "B (orders per call)",
                   "orders changing the proposal per call (share)"], rows) + [""]
    rows = []
    for m in CHEAP:
        rows.append([MLAB[m], civ(*r[f"alpha|{m}"], f=s4), civ(*r[f"obs|raw|{m}"], f=s4), civ(*r[f"bm|{m}"], f=s4),
                     civ(*r[f"read_share|{m}"], f=f3), civ(*r[f"pred_pooled_b|raw|{m}"], f=s4),
                     civ(*r[f"pred_own|{TOOL}|{m}"], f=s4), civ(*r[f"obs|{TOOL}|{m}"], f=s4),
                     civ(*r[f"pred_own|{TAB}|{m}"], f=s4), civ(*r[f"obs|{TAB}|{m}"], f=s4)])
    L += ["By model (alpha and b of each model; the raw coordinator's slope predicted with the pooled b; the "
          "planner-tool coordinator's slope -alpha_m lambda; the state-table coordinator's with the model's own "
          "alpha_m and b_m):", ""]
    L += md_table(["model", "alpha_m (padding)", "raw coordinator slope", "b_m", "reading share of the raw decline",
                   "raw slope predicted with the pooled b", "tool-using: predicted", "tool-using: observed",
                   "state-table: predicted", "state-table: observed"], rows) + [""]
    return L


RGLAB = {"I": "I (individual)", "G": "G (group, mixed teams)", "G25": "G25 (group, 25% migration)",
         "K": "K (kin, clonal teams)", "R": "R (random)"}


def md_t3(R3) -> list:
    L = ["### T3. Multilevel selection", "",
         ("Model: the multilevel Price equation, delta p = Cov_teams(W, Z) + E_teams[Cov_within(w, z)] + transmission, "
          "with relative fitness w from the regime's tournaments. Under I a drone's expected number of offspring is "
          "about 1 + s_I (credit - mean credit), s_I the binary tournaments' selection gradient (the slope of expected "
          "offspring on credit, measured in each generation), and credit = c0 - c z + b z_mates (contextual analysis: "
          "own gene, teammates' mean gene). Then between-team selection = s_I (b - c) V_b and within-team selection = "
          "s_I (-c - b/(n-1)) V_w, with V_b the variance of team means and V_w the mean within-team variance; their "
          "sum is s_I V (r b - c), Hamilton's rule with the regression relatedness r = (V_b - V_w/(n-1)) / V. Under G, "
          "G25 and K the tournaments act on team score T = t0 + tau Z: between = s_T tau V_b, within = 0 (offspring "
          "teams copy a whole team; in K teams are clonal, V_w = 0, r = 1). Under R both are 0. Predicted final "
          "frequency: eight generations of selection plus mutation 0.02 (1 - 2p) from p = 0.5; drift envelope: the SD "
          "of a run's final frequency without selection (I, R: 64 parents per generation; G: 8 parent teams; K: 8 "
          "clonal teams). Coefficients: 'premise' = the randomized teams of the premise stage (independent of "
          "evolution: an out-of-sample prediction; costless genes: the C1 randomized teams, relay free); 'evolution' "
          "= the evolution episodes of I, G and R (in sample). tau: team score on the team-mean gene (premise "
          "randomized teams; evolution episodes). Measured: the realized Price terms (realized offspring), the same "
          "terms with expected offspring (the selection the tournaments exert, without their sampling noise), means "
          "over generation steps with 95% bootstrap intervals; final frequency: mean over runs (SD across runs)."), ""]
    rows = []
    for st in R3:
        cp, ce = st["coef_p"], st["coef_e"]
        rows.append([st["label"], f"{-cp['own']:+.2f} / {cp['mates']:+.2f}", s3(st["tau_p"]),
                     f"{-ce['own']:+.2f} / {ce['mates']:+.2f}", s3(st["tau_e"]),
                     f"{cp['n']} / {ce['n']}"])
    L += md_table(["gene", "premise: c / b (victims)", "premise: tau", "evolution: c / b", "evolution: tau",
                   "drone-episodes (premise / evolution)"], rows) + [""]
    rows = []
    for st in R3:
        for rg in ("I", "G", "G25", "K", "R"):
            if rg not in st["meas"]:
                continue
            m, pp, pe = st["meas"][rg], st["pred_p"].get(rg, {}), st["pred_e"].get(rg, {})
            def ok(pred, meas, ci):
                if pred is None or not np.isfinite(pred):
                    return "-"
                ins = "in" if ci[0] - 1e-12 <= pred <= ci[1] + 1e-12 else "out"
                sg = "sign" if (np.sign(pred) == np.sign(meas) or (abs(pred) < 1e-3 and abs(meas) < 1e-3)) else "opposite"
                return f"{ins}, {sg}"
            rows.append([st["label"], RGLAB[rg], f3(pp.get("Vb")) + " / " + f3(pp.get("Vw")), s3(pp.get("r")),
                         s4(pp.get("between")), s4(pe.get("between")), civ(m["exp_between"], *m["exp_between_ci"], f=s4),
                         civ(m["between"], *m["between_ci"], f=s4),
                         ok(pp.get("between"), m["exp_between"], m["exp_between_ci"]) + " / "
                         + ok(pe.get("between"), m["exp_between"], m["exp_between_ci"]),
                         s4(pp.get("within")), s4(pe.get("within")), civ(m["exp_within"], *m["exp_within_ci"], f=s4),
                         civ(m["within"], *m["within_ci"], f=s4),
                         ok(pp.get("within"), m["exp_within"], m["exp_within_ci"]) + " / "
                         + ok(pe.get("within"), m["exp_within"], m["exp_within_ci"])])
    L += ["Per-generation selection on the gene, predicted and measured (inside: the prediction lies in the 95% "
          "interval of the measured term with expected offspring; sign: the prediction and that measurement have the "
          "same sign, or both are below 0.001 in size):", ""]
    L += md_table(["gene", "regime", "V_b / V_w (measured)", "r (from V_b, V_w)", "between: predicted (premise)",
                   "between: predicted (evolution)", "between: measured, expected offspring",
                   "between: measured, realized", "between: premise / evolution vs expected",
                   "within: predicted (premise)", "within: predicted (evolution)",
                   "within: measured, expected offspring", "within: measured, realized",
                   "within: premise / evolution vs expected"], rows) + [""]
    rows = []
    for st in R3:
        m, pp, pe = st["meas"], st["pred_p"], st["pred_e"]
        if "K" in m and "G" in m and m["G"]["exp_between"] != 0:
            rows.append([st["label"], f"{pp['K']['Vb'] / pp['G']['Vb']:.1f}", f"{pp['K']['s_T'] / pp['G']['s_T']:.2f}",
                         f"{pp['K']['between'] / pp['G']['between']:.1f}",
                         f"{m['K']['exp_between'] / m['G']['exp_between']:.1f}", f"{m['K']['between'] / m['G']['between']:.1f}"
                         if m["G"]["between"] else "-"])
    L += ["Kin against group selection: the theory's between-team term is s_T tau V_b in both, so K / G = (V_b ratio) x "
          "(s_T ratio) whatever tau is:", ""]
    L += md_table(["gene", "V_b, K / G", "s_T, K / G", "predicted K / G", "measured K / G (expected offspring)",
                   "measured K / G (realized)"], rows) + [""]
    rows = []
    for st in R3:
        m, pp, pe = st["meas"].get("I"), st["pred_p"].get("I"), st["pred_e"].get("I")
        if not m:
            continue
        cp, ce = st["coef_p"], st["coef_e"]
        rows.append([st["label"], s3(pp["r"]), f"{pp['r'] * cp['mates'] + cp['own']:+.3f}",
                     f"{pe['r'] * ce['mates'] + ce['own']:+.3f}", s4(pp["total"]), s4(pe["total"]),
                     s4(m["exp_between"] + m["exp_within"]), s4(m["between"] + m["within"]), s4(m["dz"])])
    L += ["Hamilton's rule under individual selection: total selection = s_I V (r b - c) (premise and evolution "
          "coefficients) against the measured sum of the two Price terms and the measured change per generation:", ""]
    L += md_table(["gene", "r", "r b - c (premise)", "r b - c (evolution)", "predicted total (premise)",
                   "predicted total (evolution)", "measured total, expected offspring", "measured total, realized",
                   "measured change per generation"], rows) + [""]
    rows = []
    for st in R3:
        for rg in ("I", "G", "G25", "K", "R"):
            if rg not in st["meas"]:
                continue
            m, pp, pe = st["meas"][rg], st["pred_p"].get(rg, {}), st["pred_e"].get(rg, {})
            dsd = pp.get("drift_sd", np.nan)
            lo_p, hi_p = pp.get("final", np.nan) - Z * dsd / math.sqrt(m["runs"]), pp.get("final", np.nan) + Z * dsd / math.sqrt(m["runs"])
            lo_e, hi_e = pe.get("final", np.nan) - Z * dsd / math.sqrt(m["runs"]), pe.get("final", np.nan) + Z * dsd / math.sqrt(m["runs"])
            rows.append([st["label"], RGLAB[rg], m["runs"], f"{f3(pp.get('final'))} [{f3(lo_p)}, {f3(hi_p)}]",
                         f"{f3(pe.get('final'))} [{f3(lo_e)}, {f3(hi_e)}]", f"{f3(m['final_mean'])} ({f3(m['final_sd'])})",
                         f3(dsd), "yes" if lo_p <= m["final_mean"] <= hi_p else "no",
                         "yes" if lo_e <= m["final_mean"] <= hi_e else "no"])
    L += ["Final gene frequency (generation 8): predicted from p = 0.5 with the drift interval of a mean over the runs "
          "(1.96 x drift SD / sqrt(runs)), and measured (mean over runs, SD across runs, against the drift SD of one "
          "run):", ""]
    L += md_table(["gene", "regime", "runs", "predicted (premise) [drift interval]",
                   "predicted (evolution) [drift interval]", "measured mean (SD)", "drift SD of one run",
                   "inside (premise)", "inside (evolution)"], rows) + [""]
    return L


def md_oos(O) -> list:
    if not O:
        return ["### Out-of-sample test of T1 (pre-registered)", "", "Predictions not yet registered.", ""]
    p = O["pred"]
    ev = O.get("eval") or {}
    L = ["### Out-of-sample test of T1 (pre-registered)", "",
         ("Pre-registration: paper_nc/notes/prereg_span_theory.md, committed and pushed in a6c80b8 (2026-11-04 "
          "16:36:37 UTC) before the first calibration episode (16:36:53 UTC); amendments R1 (probe rows), R2 (two runner "
          "bugs found during calibration, fixed with tests: the 32-drone calibration cells ran twice, the episode files "
          "keep the copy that finished last; a loader fix) and P (the numeric predictions), the last committed with "
          f"experiments/nc/span_theory/predictions.json in {O['registered'][1][:7] if O['registered'][0] else '?'} "
          "(2026-11-04 16:54:30 UTC) and pushed before any 64- or 128-drone episode; the runner refused the test stage "
          "until predictions.json was committed, unchanged and on the remote. Code: scripts/nc_span_theory_run.py (the "
          "span runner's episode path, scripts/nc_span_run.py, unchanged), tests/test_span_theory.py; episodes "
          "experiments/nc/span_theory/span; ledger experiments/nc/span_theory/spend.jsonl. The 8-, 16- and 32-drone "
          "episodes are calibration; the 64- and 128-drone episodes are the test."), "",
         (f"Model: {MLAB.get(p['model'], p['model'])} (OpenRouter google/gemini-3.6-flash, US$0.75 / US$3.75 per million "
          "input / output tokens), never run in the span worlds before; chosen by the registered rule among the "
          "probed candidates priced between the inexpensive models and Gemini 4 Argon (criteria: price, temperature "
          "and seed accepted, replies within the span reply budget with an order for every idle drone, at most 30 s "
          "per call, closest to the geometric midpoint of the price tiers). Raw-report coordinator, both span worlds, "
          "seeds 0-2, everything else as the span study and check A; comparator: check A's rule (per cell the best of "
          "bee, Mosaic and threshold2, each averaged over the three inexpensive models; stored)."), "",
         (f"Calibration: D(8) = {s3(p['D_calibration'][0])}, D(16) = {s3(p['D_calibration'][1])}, D(32) = "
          f"{s3(p['D_calibration'][2])}; D_8 = {civ(p['D8'], *p['D8_ci'])}, beta = {civ(p['beta'], *p['beta_ci'])} per "
          f"doubling; tau = {p['tau']:.4f} (the four stored models' back-tests). Registered breakpoint N* = "
          f"{p['nstar']['point']:.0f} drones [{p['nstar']['pi'][0]:.0f}, beyond any size]; P(N* beyond 128) = "
          f"{p['nstar']['p_beyond_128']:.3f}."), ""]
    rows = []
    for n in T.TEST_SIZES:
        q = p["D"][str(n)]
        e = ev.get("tests", {}).get(str(n))
        rows.append([n, s3(q["point"]), f"[{s3(q['pi'][0])}, {s3(q['pi'][1])}]",
                     f"[{s3(q['pi_sampling'][0])}, {s3(q['pi_sampling'][1])}]", f3(q["p_negative"]),
                     s3(e["observed"]) if e else "-", s3(e["error"]) if e else "-",
                     ("yes" if e["inside"] else "no") if e else "-",
                     ("yes" if e["inside_sampling"] else "no") if e else "-"])
    L += md_table(["N", "predicted D(N)", "registered 95% interval", "sampling-only interval (strict)", "P(D < 0)",
                   "observed D(N)", "error (observed - predicted)", "inside (H1, H2)", "inside, strict (H4)"], rows)
    L += [""]
    if not ev:
        return L + ["Test episodes not yet complete.", ""]
    ns = ev["nstar"]
    obs_cat = "beyond 128" if ns["kind"] == "beyond" else ("8 or fewer" if ns["kind"] == "below" else f"{ns['value']:.1f}")
    pred_cat = "beyond 128" if p["nstar"]["p_beyond_128"] > 0.5 else "at most 128"
    obs_beyond = ns["kind"] == "beyond"
    t128, t64 = ev["tests"].get("128"), ev["tests"].get("64")
    L += ["Verdicts (registered tests, section 6 of the pre-registration):", ""]
    L += [f"- H1 (primary): D(128) observed {s3(t128['observed'])}, predicted {s3(t128['point'])}, registered interval "
          f"[{s3(t128['pi'][0])}, {s3(t128['pi'][1])}]: " + ("**T1 holds at 128 drones**." if t128["inside"] else
                                                              "**T1 fails at 128 drones** ("
                                                              + ("below" if t128["error"] < 0 else "above")
                                                              + " the interval)."),
          f"- H2: D(64) observed {s3(t64['observed'])}, predicted {s3(t64['point'])}: "
          + ("inside" if t64["inside"] else "outside") + " its registered interval.",
          f"- H3: observed N* {obs_cat} (95% interval over resampled world instances: "
          + "[" + ", ".join("beyond 128" if not np.isfinite(v) else f"{2 ** v:.0f}" for v in ns["ci_log2"]) + "]"
          + f"); predicted category {pred_cat} (probability "
          f"{max(p['nstar']['p_beyond_128'], 1 - p['nstar']['p_beyond_128']):.3f}): "
          + ("correct" if (obs_beyond == (pred_cat == "beyond 128")) else "wrong") + ".",
          "- H4 (strict): D(64) " + ("inside" if t64["inside_sampling"] else "outside") + ", D(128) "
          + ("inside" if t128["inside_sampling"] else "outside") + " the sampling-only intervals.",
          "- H5: absolute errors at 64 / 128 drones: law " + f"{abs(t64['error']):.3f} / {abs(t128['error']):.3f}; "
          + "; ".join(f"{lab} {abs(t64['alt_errors'][k]):.3f} / {abs(t128['alt_errors'][k]):.3f}"
                      for k, lab in (("persistence", "persistence"), ("linear_in_N", "straight line in N"),
                                     ("stored_mean_slope", "stored models' mean beta")))
          + ". " + "; ".join(
              f"{'Against' if k == 'persistence' else 'against'} {lab} the law's error is " + (
                  "smaller at both sizes" if abs(t64["error"]) < abs(t64["alt_errors"][k]) and abs(t128["error"]) <
                  abs(t128["alt_errors"][k]) else "larger at both sizes" if abs(t64["error"]) >= abs(
                      t64["alt_errors"][k]) and abs(t128["error"]) >= abs(t128["alt_errors"][k]) else
                  ("larger at 64 and smaller at 128 drones" if abs(t64["error"]) >= abs(t64["alt_errors"][k]) else
                   "smaller at 64 and larger at 128 drones"))
              for k, lab in (("persistence", "persistence"), ("linear_in_N", "the straight line in N"),
                             ("stored_mean_slope", "the stored models' mean beta"))) + ".", ""]
    L += ["D(N) by size, observed (both worlds): " + ", ".join(f"{n}: {s3(d)}" for n, d in zip(ev["sizes"], ev["D"]))
          + ".", ""]
    rows = []
    for wk, r in O["per_world"].items():
        for n in T.TEST_SIZES:
            q = r["pred"][n]
            o = r["obs"].get(n)
            rows.append([wk, s3(r["D8"]), s3(r["beta"]), f3(r["tau"]), n, s3(q["point"]),
                         f"[{s3(q['pi'][0])}, {s3(q['pi'][1])}]", s3(o) if o is not None else "-",
                         ("yes" if o is not None and q["pi"][0] <= o <= q["pi"][1] else "no")])
    L += ["Descriptive: each world separately (fit on that world's calibration, tau from that world's back-test):", ""]
    L += md_table(["world", "D_8", "beta", "tau", "N", "predicted", "registered-rule interval", "observed", "inside"],
                  rows) + [""]
    m = O["mech"]
    rows = []
    for n, x in m.iterrows():
        rows.append([int(n), f3(x.score), f"{x.in_coord:,.0f}", f"{x.out_coord:,.0f}", f3(x.quality), f3(x.dup_ord),
                     f3(x.stale_ord), f3(x.far_ord), f3(x.trunc_coord), f"{x.calls:.1f}"])
    L += [f"Descriptive mechanism of {MLAB.get(p['model'], p['model'])}'s coordinator (mean over worlds and seeds; the "
          "span study's measures; output tokens include reasoning):", ""]
    L += md_table(["drones", "fraction rescued", "prompt tokens per call", "output tokens per call", "order quality",
                   "duplicate (share of site orders)", "stale", "to another district", "truncated replies",
                   "calls per episode"], rows) + [""]
    sp = O["spend"]
    L += [f"Spend (live API, ledger): US${sp['total']:.3f} of the US$30 cap: probes US${sp['probe']:.3f}; episodes "
          + "; ".join(f"{n} drones {c} runs US${u:.3f}" for n, (c, u) in sp["episodes"].items())
          + " (the 32-drone row counts both copies of each duplicated cell, amendment R2). Budget rule: step 0 at both "
          "checks (nothing dropped).", ""]
    return L


def md_intro() -> list:
    return [("Exploratory models T1-T3 (written after the experiments they describe; theory note "
             "paper_nature/notes/theory_note.md, derivations and assumptions) tested on stored episodes, and one "
             "pre-registered out-of-sample test of T1 with a coordinator model never run in the span worlds "
             "(paper_nc/notes/prereg_span_theory.md). Code: scripts/nc_theory.py (this section; deterministic, no "
             "model call; 2,000 resamples of world instances unless stated), scripts/nc_span_theory_run.py (the "
             "registered fit, predictions and evaluation of the out-of-sample test), tests/test_theory.py, "
             "tests/test_span_theory.py."), ""]


def md_summary(BT, ALL, R2, R3, O) -> list:
    r = R2["res"]
    L = ["### Summary", ""]
    e128 = {m: BT["res"][(m, "both")]["rows"][128]["err"] for m in STORED if (m, "both") in BT["res"]}
    txt = ("T1 (span-of-control law D(N) = D_8 - beta log2(N/8), fitted on 8-32 drones): errors at 128 drones "
           + ", ".join(f"{MLAB[m]} {s3(e)}" for m, e in e128.items())
           + "; the law holds for three of the four stored models and fails for gpt-oss 20B, whose decline "
             f"accelerates (curvature {civ(ALL['or/openai/gpt-oss-20b']['c2'], *ALL['or/openai/gpt-oss-20b']['c2_ci'])}). "
             "A straight line in N fitted to the same points fails for all (RMSE 0.32 at 128 drones). ")
    txt += (f"T2 (reading and bookkeeping): alpha = {s4(r['alpha'][0])} per doubling of prompt tokens (padding), "
            f"b = {s4(r['b'][0])} per doubling of orders per call (raw coordinator); reading is "
            f"{f3(r['read_share|raw'][0])} of the raw coordinator's decline; predicted slopes: planner-tool "
            f"coordinator {s4(r['read|' + TOOL][0])} (observed {s4(r['obs|' + TOOL][0])}, holds), sharded "
            f"{s4(r['pred|' + SHD][0])} (observed {s4(r['obs|' + SHD][0])}, holds), state-table "
            f"{s4(r['pred|' + TAB][0])} (observed {s4(r['obs|' + TAB][0])}, fails), two-level "
            f"{s4(r['pred|' + H2][0])} (observed {s4(r['obs|' + H2][0])}, fails). ")
    fin = []
    for st in R3:
        for rg in ("I", "K"):
            if rg in st["meas"]:
                fin.append(f"{st['label']} {rg} predicted {f3(st['pred_p'][rg]['final'])} (premise) / "
                           f"{f3(st['pred_e'][rg]['final'])} (evolution), observed {f3(st['meas'][rg]['final_mean'])}")
    txt += ("T3 (multilevel Price equation with contextual fitness): final frequencies " + "; ".join(fin) + ". ")
    if O.get("eval"):
        t = O["eval"]["tests"]
        txt += (f"Out-of-sample test (Gemini 3.6 Flash; registered before the 64- and 128-drone episodes): predicted "
                f"D(64) {s3(O['pred']['D']['64']['point'])}, observed {s3(t['64']['observed'])}; predicted D(128) "
                f"{s3(O['pred']['D']['128']['point'])} [{s3(O['pred']['D']['128']['pi'][0])}, "
                f"{s3(O['pred']['D']['128']['pi'][1])}], observed {s3(t['128']['observed'])}: "
                + ("inside the registered interval (H1 holds)" if t["128"]["inside"] else "outside (H1 fails)") + ".")
    return L + [txt, ""]


def md_files() -> list:
    return ["### Files", "",
            ("scripts/nc_theory.py, scripts/nc_span_theory_run.py, tests/test_theory.py, tests/test_span_theory.py, "
             "paper_nature/notes/theory_note.md, paper_nc/notes/prereg_span_theory.md, experiments/nc/span_theory "
             "(episodes, predictions.json, spend.jsonl, span_calls.jsonl; decision logs not in git)."), ""]


def build(B: int) -> tuple:
    al, cl = T.load_all()
    BT = t1_backtest(al, B)
    ALL = t1_allsize(al, B)
    MECH = t1_mechanism(al, cl, B)
    R2 = t2_model(al, cl, B)
    R3 = t3(B)
    O = oos(al, cl)
    md = [HEAD, ""] + md_intro() + md_summary(BT, ALL, R2, R3, O) + md_t1(BT, ALL, MECH) + md_t2(R2) + md_t3(R3) \
        + md_oos(O) + md_files()
    ctx = {"BT": BT, "ALL": ALL, "MECH": MECH, "R2": R2, "R3": R3, "O": O}
    return "\n".join(md) + "\n", ctx


def append(md: str, replace_own: bool, path: Path = None):
    path = path or RESULTS
    text = path.read_text()
    if HEAD in text:
        if not replace_own:
            raise SystemExit("section exists; use --replace-own")
        i = text.index(HEAD)
        if "\n## " in text[i + len(HEAD):]:
            raise SystemExit("the section is not the last one; refusing to replace")
        text = text[:i].rstrip("\n") + "\n\n"
    else:
        text = text.rstrip("\n") + "\n\n"
    path.write_text(text + md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--replace-own", action="store_true")
    a = ap.parse_args()
    md, ctx = build(a.boot)
    if a.print:
        print(md)
    if not a.no_md:
        append(md, a.replace_own)


if __name__ == "__main__":
    main()
