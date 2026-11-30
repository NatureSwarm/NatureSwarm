#!/usr/bin/env python3
"""Analysis of the competent-centre study (registrations/prereg_competent_centre.md).

Arms (experiments/nc/competent_centre/span): A the state-table coordinator, B the sharded coordinator (three cheap
models), C the greedy planner (no model), D threshold drones run by Gemini 4 Argon; against the stored span study
(experiments/nc/span: the raw-report coordinator, threshold2, Mosaic with whole-network relay, bee, solitary, the
two-level coordinator, the router), the information-load study (experiments/nc/info_load/span: Mosaic with
neighbour-only relay; the board for the capacity curve) and check A (experiments/nc/strong_checks/span: the Argon
coordinator). Primary C1-C4 (Holm within each method) with the span study's statistics (scripts/nc_span.py: load,
series_slopes, cells, test, boot, mean_ci, holm). The exploratory capacity curve uses every stored call record and
mechanism log of these studies.

Appends "## Competent centres and a same-model comparison" at the end of experiments/RESULTS_NC.md (re-read just
before; append only; --replace-own replaces this script's own section only when it is the last one).

  python3 scripts/nc_centre.py [--boot 10000] [--no-md] [--print]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_centre_run as NC  # noqa: E402
import nc_evo_regimes as AN  # noqa: E402
import nc_span as NS  # noqa: E402

HEAD = "## Competent centres and a same-model comparison"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
TAB, SHD, GRD, RAW, H2 = "centre-table", "centre-shard", "centre-greedy", "hierarchy", "hierarchy2"
THR, MOS, BEE, SOL, CON, ROUTER, BOARD = ("threshold2-v2", "roost-v1", "bee", "solitary", "mosaic-11101-con-f0",
                                          "router-v2", "board")
NATURE = [BEE, MOS, THR]
ARGON, PLAN = NC.ARGON, "planner"
CHEAP = list(NC.CHEAP)
SIZES = list(NC.SIZES)
MLAB = dict(NS.MLABEL, **{ARGON: "Gemini 4 Argon", PLAN: "no model"})
DLAB = {RAW: "raw-report coordinator", TAB: "state-table coordinator", SHD: "sharded coordinator",
        GRD: "greedy planner", THR: "threshold drones", MOS: "Mosaic, whole-network relay",
        CON: "Mosaic, neighbour-only relay", BEE: "bee", SOL: "solitary", H2: "two-level coordinator",
        ROUTER: "router", BOARD: "board", "best": "best decentralized design"}
CAP_DESIGN = {RAW: "coordinator", TAB: "state-table coordinator", SHD: "sharded coordinator", H2: "two-level coordinator",
              THR: "threshold drones", MOS: "Mosaic, whole-network relay", CON: "Mosaic, neighbour-only relay",
              BEE: "bee", SOL: "solitary", ROUTER: "router", BOARD: "board"}
SOURCES = (("span", ROOT / "experiments/nc/span"), ("centre", NC.SPAN_OUT),
           ("info", ROOT / "experiments/nc/info_load/span"), ("strong", ROOT / "experiments/nc/strong_checks/span"))
TRUNC = ("MAX_TOKENS", "length")
f3, s3, pfmt, md_table = AN.f3, AN.s3, AN.pfmt, AN.md_table


def civ(m, lo, hi, sign=True):
    f = s3 if sign else f3
    return f"{f(m)} [{f(lo)}, {f(hi)}]"


def verdict(ha, hb, est=None, alt=None):
    if ha is None or not np.isfinite(ha):
        return "-"
    right = est is None or (est > 0 if alt == "greater" else est < 0)
    if ha < 0.05 and hb < 0.05 and right:
        return "supported"
    return "bootstrap only" if (ha < 0.05 and right) else "not supported"


def for_against(r, alt):
    if r.get("pos") is None:
        return "-"
    return f"{r['pos']} / {r['neg']}" if alt == "greater" else f"{r['neg']} / {r['pos']}"


# ----------------------------------------------------------------------------- data
def load(sources=SOURCES) -> tuple:
    """(al: one row per episode of every arm and comparator, with the derived columns; cl: one row per centre call)"""
    keep = NS.DATA
    frames, calls = [], []
    try:
        for src, path in sources:
            NS.DATA = path
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df, cl = NS.load()
            if not len(df):
                continue
            df = df[df.env == "rescue"].copy()
            if src == "span":
                df = df[df.model.isin(CHEAP)]
            elif src == "info":
                df = df[df.model.isin(CHEAP) & df.design.isin([CON, BOARD])]
            elif src == "strong":
                df = df[(df.model == ARGON) & (df.design == RAW)]
            elif src == "centre":
                df = df[df.design.isin([TAB, SHD, GRD]) | ((df.design == THR) & (df.model == ARGON))]
            df["src"] = src
            frames.append(df)
            if len(cl):
                cl = cl.merge(df[["world", "n", "design", "model", "seed"]].drop_duplicates(),
                              on=["world", "n", "design", "model", "seed"])
                cl["src"] = src
                calls.append(cl)
    finally:
        NS.DATA = keep
    al = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    cl = pd.concat(calls, ignore_index=True) if calls else pd.DataFrame()
    if len(al):
        al = al[al.design != BOARD].copy()                      # the board enters the capacity curve only
        grp = al.design.isin([H2, SHD])           # group or district coordinators (the two-level top call is agent -1)
        al["in_centre"] = al.in_group.where(grp, al.in_coord)
        al["out_centre"] = al.out_coord.where(al.out_coord.notna(), np.nan)
        al["l2centre"] = np.log2(al.in_centre.where(al.in_centre > 0))
        al["l2drone"] = np.log2(al.in_drone.where(al.in_drone > 0))
        al["list_price"] = [NC.list_cost(m, i, o) for m, i, o in zip(al.model, al.in_tok, al.out_tok)]
        al["tok_call"] = al.in_tok / al.calls.clip(lower=1)
        al = add_best(al)
    return al, cl


def add_best(al: pd.DataFrame) -> pd.DataFrame:
    """Rows of design 'best': per cell (world, N, cheap model, seed) the highest score of bee, Mosaic and threshold2."""
    D = al[al.model.isin(CHEAP) & al.design.isin(NATURE)]
    W = D.pivot_table(index=["world", "n", "model", "seed"], columns="design", values=["score", "auc"], aggfunc="mean")
    if not len(W):
        return al
    rows = []
    for (w, n, m, s), r in W.iterrows():
        sc = [r[("score", d)] for d in NATURE if ("score", d) in r.index]
        au = [r[("auc", d)] for d in NATURE if ("auc", d) in r.index]
        if len(sc) == 3 and np.all(np.isfinite(sc)):
            rows.append({"env": "rescue", "world": w, "n": n, "model": m, "seed": s, "design": "best",
                         "score": max(sc), "auc": max(au), "src": "derived", "inst": f"{w}|{s}"})
    return pd.concat([al, pd.DataFrame(rows)], ignore_index=True)


def cheap(al):
    return al[al.model.isin(CHEAP)]


def cell_means(al, design, n, value="score", models=CHEAP):
    """{(world, seed): mean over the models of value} for one design and size."""
    D = al[(al.design == design) & (al.n == n) & al.model.isin(models)]
    return D.groupby(["world", "seed"])[value].mean().to_dict()


def best_avg(al, n, value="score"):
    """Check A's D: per (world, seed), the highest of bee, Mosaic and threshold2, each averaged over the cheap models."""
    per = {d: cell_means(al, d, n, value) for d in NATURE}
    keys = set.intersection(*[set(v) for v in per.values()]) if all(per.values()) else set()
    return {k: max(per[d][k] for d in NATURE) for k in keys}


def pair_cells(a: dict, b: dict) -> pd.DataFrame:
    ks = sorted(set(a) & set(b))
    return pd.DataFrame([{"world": w, "seed": s, "model": "x", "value": a[(w, s)] - b[(w, s)]} for w, s in ks],
                        columns=["world", "seed", "model", "value"])


def one_model_cells(al, design, model, n, value="score"):
    D = al[(al.design == design) & (al.model == model) & (al.n == n)]
    return {(w, s): float(v) for (w, s), v in D.groupby(["world", "seed"])[value].mean().items()}


# ----------------------------------------------------------------------------- tests
def two_sided(d: pd.DataFrame, B: int) -> dict:
    rl = NS.test(d, "less", B)
    rg = NS.test(d, "greater", B)
    r = dict(rl)
    r["p_a"] = min(1.0, 2 * min(rl["p_a"], rg["p_a"]))
    r["p_b"] = min(1.0, 2 * min(rl["p_b"], rg["p_b"])) if np.isfinite(rl["p_b"]) else np.nan
    return r


def primary(al: pd.DataFrame, B: int) -> list:
    A = cheap(al)
    s1 = NS.series_slopes(A, TAB, RAW)
    c2 = NS.cells(A, TAB, "best", "rescue", n=128)
    c3 = NS.cells(A, SHD, "best", "rescue", n=128)
    s4 = NS.series_slopes(A, TAB, RAW, value="l2centre")
    T = [("C1", "slope per doubling of state-table minus raw-report coordinator (fraction rescued) > 0", "series",
          "greater", s1),
         ("C2", "128 drones: state-table coordinator minus the best decentralized design < 0", "cells", "less",
          c2.drop(columns=["n"]) if len(c2) else c2),
         ("C3", "128 drones: sharded coordinator minus the best decentralized design < 0", "cells", "less",
          c3.drop(columns=["n"]) if len(c3) else c3),
         ("C4", "prompt-token exponent in N of state-table minus raw-report coordinator < 0", "series", "less", s4)]
    res = [NS.test(d, alt, B) if len(d) >= 2 else None for _, _, _, alt, d in T]
    pa = NS.holm([r["p_a"] if r else np.nan for r in res])
    pb = NS.holm([r["p_b"] if r else np.nan for r in res])
    return [{"test": i, "text": txt, "unit": u, "alt": alt, "data": d, "r": r, "holm_a": ha, "holm_b": hb,
             "verdict": verdict(ha, hb, r["est"], alt) if r else "not run"}
            for (i, txt, u, alt, d), r, ha, hb in zip(T, res, pa, pb)]


def secondary(al: pd.DataFrame, B: int) -> list:
    """Rows (id, text, units, alt, result); alt 'two' for two-sided."""
    A = cheap(al)
    out = []
    for w in ("simple", "complex"):
        Aw = A[A.world == w]
        out.append((f"SC1-C1-{w}", f"{w} world: slope of state-table minus raw coordinator > 0", "series", "greater",
                    NS.series_slopes(Aw, TAB, RAW)))
        for k, d in (("C2", TAB), ("C3", SHD)):
            c = NS.cells(Aw, d, "best", "rescue", n=128)
            out.append((f"SC1-{k}-{w}", f"{w} world, 128 drones: {DLAB[d]} minus best < 0", "cells", "less",
                        c.drop(columns=["n"]) if len(c) else c))
        out.append((f"SC1-C4-{w}", f"{w} world: token exponent of state-table minus raw < 0", "series", "less",
                    NS.series_slopes(Aw, TAB, RAW, value="l2centre")))
    out.append(("SC1-B-slope", "slope per doubling of sharded minus raw coordinator > 0", "series", "greater",
                NS.series_slopes(A, SHD, RAW)))
    out.append(("SC1-B-tokens", "token exponent in N of sharded (per call) minus raw coordinator < 0", "series", "less",
                NS.series_slopes(A, SHD, RAW, value="l2centre")))
    c = NS.cells(A, SHD, TAB, "rescue", n=128)
    out.append(("SC1-B-A", "128 drones: sharded minus state-table coordinator (two-sided)", "cells", "two",
                c.drop(columns=["n"]) if len(c) else c))
    for d, lab in ((THR, "threshold2"), (CON, "neighbour-only Mosaic")):
        for a in (TAB, SHD):
            c = NS.cells(A, a, d, "rescue", n=128)
            out.append((f"SC2-{a}-{lab}", f"128 drones: {DLAB[a]} minus {lab} (two-sided)", "cells", "two",
                        c.drop(columns=["n"]) if len(c) else c))
    out.append(("SC2-eff-C1", "efficiency: slope of state-table minus raw coordinator > 0", "series", "greater",
                NS.series_slopes(A, TAB, RAW, value="auc")))
    for k, d in (("C2", TAB), ("C3", SHD)):
        c = NS.cells(A, d, "best", "rescue", n=128, value="auc")
        out.append((f"SC2-eff-{k}", f"efficiency, 128 drones: {DLAB[d]} minus best < 0", "cells", "less",
                    c.drop(columns=["n"]) if len(c) else c))
    for m in CHEAP:
        Am = A[A.model == m]
        for k, d in (("C2", TAB), ("C3", SHD)):
            c = NS.cells(Am, d, "best", "rescue", n=128)
            out.append((f"SC1-{k}-{MLAB[m]}", f"128 drones, {MLAB[m]}: {DLAB[d]} minus best < 0 (bootstrap only)",
                        "cells", "less-boot", c.drop(columns=["n"]) if len(c) else c))
    # the greedy planner (models averaged for the comparators, as check A's A2)
    g128 = one_model_cells(al, GRD, PLAN, 128)
    out.append(("SC3-best", "128 drones: greedy planner minus the best decentralized design (models averaged; two-sided)",
                "cells", "two", pair_cells(g128, best_avg(al, 128))))
    out.append(("SC3-threshold2", "128 drones: greedy planner minus threshold2 (models averaged; two-sided)", "cells",
                "two", pair_cells(g128, cell_means(al, THR, 128))))
    out.append(("SC3-table", "128 drones: greedy planner minus state-table coordinator (models averaged; two-sided)",
                "cells", "two", pair_cells(g128, cell_means(al, TAB, 128))))
    gs = NS.series_slopes(al[al.model == PLAN], GRD, None)
    out.append(("SC3-slope", "slope per doubling of the greedy planner's fraction rescued (two-sided)", "series", "two",
                gs))
    # the same-model comparison
    for n in (128, 32):
        at = one_model_cells(al, THR, ARGON, n)
        if not at:
            continue
        out.append((f"SC4-coord-{n}", f"{n} drones: Argon threshold drones minus the Argon coordinator (two-sided)",
                    "cells", "two", pair_cells(at, one_model_cells(al, RAW, ARGON, n))))
        out.append((f"SC4-cheap-{n}", f"{n} drones: Argon threshold drones minus the cheap threshold drones (two-sided)",
                    "cells", "two", pair_cells(at, cell_means(al, THR, n))))
        out.append((f"SC4-best-{n}", f"{n} drones: Argon threshold drones minus the cheap models' best decentralized "
                    "design (descriptive)", "cells", "two", pair_cells(at, best_avg(al, n))))
        out.append((f"SC4-con-{n}", f"{n} drones: Argon threshold drones minus neighbour-only Mosaic of the cheap "
                    "models (descriptive)", "cells", "two", pair_cells(at, cell_means(al, CON, n))))
    res = []
    for i, txt, u, alt, d in out:
        if d is None or len(d) < 2:
            res.append((i, txt, u, alt, None, d))
            continue
        if alt == "two":
            r = two_sided(d, B)
        elif alt == "less-boot":
            r = NS.test(d, "less", B)
            r["p_b"] = np.nan
        else:
            r = NS.test(d, alt, B)
        res.append((i, txt, u, alt, r, d))
    return res


# ----------------------------------------------------------------------------- tables
def by_size(al, design, w=None, value="score", model=None, models=None):
    D = al[al.design == design]
    if w is not None:
        D = D[D.world == w]
    if model is not None:
        D = D[D.model == model]
    elif models is not None:
        D = D[D.model.isin(models)]
    return [D[D.n == n][value].mean() if len(D[D.n == n]) else np.nan for n in SIZES]


def slope_text(al, design, w, models, B, value="score"):
    D = al[al.model.isin(models) & (al.world == w)]
    s = NS.series_slopes(D, design, None, value=value)
    if len(s) < 2:
        return "-"
    m, lo, hi = NS.mean_ci(s, B)
    return civ(m, lo, hi)


def fmt_row(v, fmt="{:.3f}"):
    return [fmt.format(x) if x is not None and np.isfinite(x) else "-" for x in v]


SCORE_ROWS = [(RAW, CHEAP), (TAB, CHEAP), (SHD, CHEAP), (GRD, [PLAN]), (THR, CHEAP), (CON, CHEAP), (MOS, CHEAP),
              (BEE, CHEAP), ("best", CHEAP), (H2, CHEAP), (RAW, [ARGON]), (THR, [ARGON])]


def score_tables(al, B) -> list:
    L = ["### Fraction rescued by team size and arm", "",
         "Mean over seeds 0-2 (and over the three cheap models where the model column says so). Slope: mean over series "
         "(model, seed) of the least-squares slope on log2(N / 8), per doubling, with the 95% cluster-bootstrap "
         "interval. 'best decentralized design' is the per-cell highest of bee, Mosaic (whole-network relay) and "
         "threshold2 (the comparator of C2 and C3). Argon arms ran only at the sizes shown.", ""]
    for w in ("simple", "complex"):
        L += [f"**{w.capitalize()} world**", ""]
        rows = []
        for d, ms in SCORE_ROWS:
            v = by_size(al, d, w, models=ms)
            if not np.any(np.isfinite(v)):
                continue
            lab = "mean of the three cheap models" if ms == CHEAP else MLAB[ms[0]]
            rows.append([DLAB[d], lab] + fmt_row(v) + [slope_text(al, d, w, ms, B)])
        L += md_table(["arm", "model", "8 drones", "16 drones", "32 drones", "64 drones", "128 drones",
                       "slope per doubling [95% CI]"], rows) + [""]
    L += ["By model (fraction rescued, mean over both worlds and seeds):", ""]
    rows = []
    for m in CHEAP:
        for d in (RAW, TAB, SHD, THR, CON, "best"):
            v = by_size(al, d, None, model=m)
            if np.any(np.isfinite(v)):
                rows.append([MLAB[m], DLAB[d]] + fmt_row(v))
    L += md_table(["model", "arm", "8", "16", "32", "64", "128"], rows) + [""]
    L += ["Paired differences in the same cell (world, N, model, seed), mean with the 95% cluster-bootstrap interval:", ""]
    rows = []
    A = cheap(al)
    for w in ("simple", "complex", None):
        for a, b in ((TAB, RAW), (TAB, "best"), (SHD, RAW), (SHD, "best"), (SHD, TAB), (TAB, THR)):
            row = ["both" if w is None else w, f"{DLAB[a]} minus {DLAB[b]}"]
            for n in SIZES:
                c = NS.cells(A, a, b, "rescue", world=w, n=n)
                row.append(civ(*NS.mean_ci(c.drop(columns=["n"]), B)) if len(c) >= 2 else "-")
            rows.append(row)
    L += md_table(["world", "comparison", "8", "16", "32", "64", "128"], rows) + [""]
    return L


def test_tables(P, SEC) -> list:
    L = ["### Pre-registered primary tests", "",
         "One-sided tests. (a) cluster bootstrap over world instances (seeds resampled within world type, models fixed; "
         "10000 resamples). (b) the span study's mixed model (random intercept for the world instance, fixed model "
         "effects, sum-coded world effect; least squares where the random intercept is not identifiable), t reference "
         "with 4 degrees of freedom. Holm within each method over C1-C4. Supported: both Holm-adjusted p values below "
         "0.05 with the estimate in the predicted direction.", ""]
    rows = []
    for t in P:
        r = t["r"]
        if r is None:
            rows.append([t["test"], t["text"], "-", "-", "-", "-", "-", "-", "-", "-", "-", "not run"])
            continue
        rows.append([t["test"], t["text"], f"{r['units']} {t['unit']}", civ(r["est"], r["lo"], r["hi"]),
                     f"[{s3(r['lo2'])}, {s3(r['hi2'])}]", for_against(r, t["alt"]), pfmt(r["p_a"]), pfmt(t["holm_a"]),
                     f"{s3(r['lmm'])} ({r['se']:.3f}), {r['df']}" + (" OLS" if r.get("ols") else ""), pfmt(r["p_b"]),
                     pfmt(t["holm_b"]), t["verdict"]])
    L += md_table(["test", "prediction", "units", "estimate [95% CI]", "two-way CI", "for / against", "p(a)",
                   "Holm p(a)", "model estimate (SE), df", "p(b)", "Holm p(b)", "verdict"], rows) + [""]
    L += ["### Secondary tests (no correction)", "",
          "Same methods; two-sided where marked (p = twice the smaller one-sided p). The planner and same-model rows use "
          "cells (world, seed) with the cheap comparators averaged over their three models (as check A's A2); method (b) "
          "is then least squares with a sum-coded world effect (t reference with instances minus world types degrees "
          "of freedom).", ""]
    rows = []
    for i, txt, u, alt, r, d in SEC:
        if r is None:
            rows.append([i, txt, "-", "-", "-", "-", "-"])
            continue
        rows.append([i, txt, f"{r['units']} {u}", civ(r["est"], r["lo"], r["hi"]),
                     for_against(r, "greater" if alt == "greater" else "less") if alt != "two" else
                     f"{r['pos']} + / {r['neg']} -", pfmt(r["p_a"]),
                     pfmt(r["p_b"]) if np.isfinite(r["p_b"]) else "-"])
    L += md_table(["test", "comparison", "units", "estimate [95% CI]", "for / against", "p(a)", "p(b)"], rows) + [""]
    return L


def mechanism(al, cl, B) -> list:
    L = ["### Mechanism: what the centres read and how good their orders are", "",
         "Per centre call with at least one idle drone (mean over calls, then over seeds and the three cheap models): "
         "idle drones ordered, prompt tokens, output tokens (visible and reasoning), prompt tokens per order, the share "
         "of ordered drones with no valid order, duplicate and stale site assignments (judged against the true state "
         "of the world), order quality (valid, not duplicate, not stale), truncated replies and orders sent to another "
         "district; per episode the centre calls and the idle share of drone-ticks. The sharded coordinator's calls are "
         "its district calls; the greedy planner's epochs are calls without a prompt; the raw-report and two-level "
         "coordinators are the span study's (the two-level coordinator: its group coordinators).", ""]
    C = cl[cl.model.isin(CHEAP + [PLAN])].copy() if len(cl) else cl
    if len(C):
        C["per_order"] = C.prompt / C.ready.clip(lower=1)
        C["miss_s"] = C.missing / C.ready
        C["dup_s"] = C.dup / C.ready
        C["stale_s"] = C.stale / C.ready
        C["far_s"] = C.far / C.ready
    designs = [(RAW, -1), (TAB, -1), (SHD, -2), (GRD, -1), (H2, -2)]
    meas = [("idle drones ordered per call", "ready", "{:.1f}"), ("prompt tokens per call", "prompt", "{:.0f}"),
            ("output tokens per call", "out", "{:.0f}"), ("prompt tokens per order", "per_order", "{:.0f}"),
            ("no valid order (share)", "miss_s", "{:.3f}"), ("duplicate (share)", "dup_s", "{:.3f}"),
            ("stale (share)", "stale_s", "{:.3f}"), ("order quality", "quality", "{:.3f}"),
            ("truncated replies", "trunc", "{:.3f}"), ("to another district (share)", "far_s", "{:.3f}")]
    rows = []
    for w in ("simple", "complex"):
        for d, ag in designs:
            if not len(C):
                continue
            Dd = C[(C.design == d) & (C.world == w) & ((C.agent == -1) if ag == -1 else (C.agent <= -2))]
            if not len(Dd):
                continue
            for lab, col, fm in meas:
                if d == GRD and col in ("prompt", "out", "per_order", "trunc"):
                    continue
                v = []
                for n in SIZES:
                    g = Dd[Dd.n == n]
                    if not len(g) or not g[col].notna().any():
                        v.append(np.nan)
                        continue
                    v.append(g.groupby(["model", "seed"])[col].mean().mean())
                ex = "-"
                if col == "prompt" and np.all(np.isfinite(v)):
                    ex = s3(float(np.polyfit(np.log2(np.array(SIZES) / 8), np.log2(v), 1)[0]))
                rows.append([w, DLAB[d], lab] + fmt_row(v, fm) + [ex])
            for lab, col, fm in (("centre calls per episode", None, "{:.1f}"), ("idle share", "idle", "{:.3f}")):
                v = []
                for n in SIZES:
                    E = al[(al.design == d) & (al.world == w) & (al.n == n) & al.model.isin(CHEAP + [PLAN])]
                    if not len(E):
                        v.append(np.nan)
                        continue
                    if col is None:
                        g = Dd[Dd.n == n]
                        v.append(g.groupby(["model", "seed"]).size().mean() if len(g) else np.nan)
                    else:
                        v.append(E[col].mean())
                rows.append([w, DLAB[d], lab] + fmt_row(v, fm) + ["-"])
    L += md_table(["world", "centre", "measure", "8", "16", "32", "64", "128", "exponent in N"], rows) + [""]
    # tokens per call of every arm (the prompt panel of the figure)
    L += ["Prompt tokens per call of every arm (centre calls for the centres, drone calls for the drones; mean over "
          "worlds, seeds and models), and the exponent in N (slope of log2 tokens per call on log2 N, mean over series):",
          ""]
    rows = []
    for d, ms, col in ((RAW, CHEAP, "in_centre"), (TAB, CHEAP, "in_centre"), (SHD, CHEAP, "in_centre"),
                       (H2, CHEAP, "in_centre"), (THR, CHEAP, "in_drone"), (CON, CHEAP, "in_drone"),
                       (MOS, CHEAP, "in_drone"), (BEE, CHEAP, "in_drone"), (RAW, [ARGON], "in_centre"),
                       (THR, [ARGON], "in_drone")):
        v = by_size(al, d, None, value=col, models=ms)
        if not np.any(np.isfinite(v)):
            continue
        D = al[al.model.isin(ms)].copy()
        D["lt"] = np.log2(D[col].where(D[col] > 0))
        s = NS.series_slopes(D, d, None, value="lt")
        ex = civ(*NS.mean_ci(s, B)) if len(s) >= 2 else "-"
        rows.append([DLAB[d], "mean of the three cheap models" if ms == CHEAP else MLAB[ms[0]]] + fmt_row(v, "{:.0f}")
                    + [ex])
    L += md_table(["arm", "model", "8", "16", "32", "64", "128", "exponent in N [95% CI]"], rows) + [""]
    # descriptive predictions
    L += ["Descriptive mechanism predictions (registered MC1-MC4):", ""]
    A = cheap(al).copy()
    s = NS.series_slopes(A, TAB, None, value="l2centre")
    mc1 = NS.mean_ci(s, B) if len(s) >= 2 else (np.nan,) * 3
    mx = cl[(cl.design == SHD) & (cl.agent <= -2)].groupby("n").prompt.max() if len(cl) else pd.Series(dtype=float)
    q = {}
    for w in ("simple", "complex"):
        for d in (TAB, RAW):
            g = cl[(cl.design == d) & (cl.agent == -1) & (cl.world == w) & (cl.n == 128) & cl.model.isin(CHEAP)] \
                if len(cl) else cl
            q[(w, d)] = (g.groupby(["model", "seed"]).apply(lambda x: x.dup.sum() / x.ready.sum()).mean()
                         if len(g) else np.nan)
    far = cl[(cl.design == SHD) & cl.model.isin(CHEAP)] if len(cl) else cl
    L += [f"- MC1: the state-table coordinator's prompt-token exponent in N is below 0.7: {civ(*mc1)} "
          f"({'held' if mc1[0] < 0.7 else 'did not hold'}).",
          f"- MC2: the sharded coordinator's largest prompt per call stays below 1,500 tokens at every size: largest "
          + ", ".join(f"{int(n)} drones {v:.0f}" for n, v in mx.items())
          + f" ({'held' if len(mx) and (mx < 1500).all() else 'did not hold'}).",
          f"- MC3: with 128 drones the state-table coordinator's duplicate share of ordered drones is below the raw "
          f"coordinator's: simple {f3(q[('simple', TAB)])} against {f3(q[('simple', RAW)])}, complex "
          f"{f3(q[('complex', TAB)])} against {f3(q[('complex', RAW)])} "
          f"({'held' if q[('simple', TAB)] < q[('simple', RAW)] and q[('complex', TAB)] < q[('complex', RAW)] else 'did not hold'}).",
          f"- MC4: the sharded coordinator's cross-district share is 0: {f3(far.far.sum() / max(1, far.ready.sum()))} "
          "(by construction).", ""]
    return L


def argon_tables(al, B) -> list:
    L = ["### The same-model comparison: Gemini 4 Argon as coordinator and as threshold drones", "",
         "Argon threshold drones (this study) and the Argon coordinator (check A) on the same cells, with the cheap "
         "models' designs of the same cells (mean over the three models) for reference; fraction rescued, mean over the "
         "seeds that ran (cells: world and seed).", ""]
    rows = []
    for n in (32, 128):
        at = one_model_cells(al, THR, ARGON, n)
        if not at:
            continue
        seeds = sorted({s for _, s in at})
        for w in ("simple", "complex"):
            ks = [(w, s) for s in seeds if (w, s) in at]
            if not ks:
                continue
            ref = {"Argon threshold drones": at, "Argon coordinator (check A)": one_model_cells(al, RAW, ARGON, n),
                   "cheap threshold drones": cell_means(al, THR, n), "cheap raw-report coordinator": cell_means(al, RAW, n),
                   "cheap state-table coordinator": cell_means(al, TAB, n),
                   "cheap sharded coordinator": cell_means(al, SHD, n),
                   "cheap neighbour-only Mosaic": cell_means(al, CON, n),
                   "cheap best decentralized design": best_avg(al, n),
                   "greedy planner": one_model_cells(al, GRD, PLAN, n)}
            for lab, v in ref.items():
                xs = [v[k] for k in ks if k in v]
                rows.append([n, w, lab, ", ".join(str(s) for _, s in ks), f3(np.mean(xs)) if xs else "-"])
    L += md_table(["drones", "world", "arm", "seeds", "fraction rescued"], rows) + [""]
    D = al[(al.model == ARGON) & (al.design == THR)]
    if len(D):
        rows = []
        for n in sorted(D.n.unique()):
            g = D[D.n == n]
            ch = al[(al.design == THR) & al.model.isin(CHEAP) & (al.n == n)]
            rows.append([n, "Argon threshold drones", len(g), f"{g.calls.mean():.0f}", f"{g.in_drone.mean():.0f}",
                         f"{g.out_drone.mean():.0f}", f3(g.dup_own.mean()), f3(g.stale_own.mean()),
                         f"{g.trunc_drone.mean():.3f}", f"{g.list_price.mean():.3f}", f"{g.api_cost.mean():.3f}"])
            rows.append([n, "cheap threshold drones (three models)", len(ch), f"{ch.calls.mean():.0f}",
                         f"{ch.in_drone.mean():.0f}", f"{ch.out_drone.mean():.0f}", f3(ch.dup_own.mean()),
                         f3(ch.stale_own.mean()), f"{ch.trunc_drone.mean():.3f}", f"{ch.list_price.mean():.3f}",
                         f"{ch.api_cost.mean():.3f}"])
            ac = al[(al.design == RAW) & (al.model == ARGON) & (al.n == n)]
            if len(ac):
                rows.append([n, "Argon coordinator (check A)", len(ac), f"{ac.calls.mean():.0f}",
                             f"{ac.in_centre.mean():.0f}", f"{ac.out_tok.sum() / ac.calls.sum():.0f}", "-", "-", "-",
                             f"{ac.list_price.mean():.3f}", f"{ac.api_cost.mean():.3f}"])
        L += ["Calls, tokens per call (prompt; output with reasoning), the duplicate and stale shares of the drones' own "
              "site choices, truncated replies and list price per episode (US$):", ""]
        L += md_table(["drones", "arm", "episodes", "calls", "prompt tokens per call", "output tokens per call",
                       "duplicate (own)", "stale (own)", "truncated", "list price", "API spend"], rows) + [""]
    return L


def cost_tables(al) -> list:
    L = ["### Cost", "", "List price per episode (US$; cached calls priced as made; Argon US$2 / US$10 per million input "
         "/ output tokens) and prompt tokens per decision (all prompt tokens of the episode over its decisions: orders "
         "of the centres, choices of the drones), mean over worlds, models and seeds.", ""]
    rows = []
    for d, ms in ((RAW, CHEAP), (TAB, CHEAP), (SHD, CHEAP), (GRD, [PLAN]), (THR, CHEAP), (CON, CHEAP), (MOS, CHEAP),
                  (RAW, [ARGON]), (THR, [ARGON])):
        D = al[(al.design == d) & al.model.isin(ms)]
        if not len(D):
            continue
        lab = "three cheap models" if ms == CHEAP else MLAB[ms[0]]
        lp = [D[D.n == n].list_price.mean() if len(D[D.n == n]) else np.nan for n in SIZES]
        nd = np.array([decisions(r) for r in D.itertuples()], float)
        dec = D.assign(tpd=np.where(nd > 0, D.in_tok / np.maximum(nd, 1), np.nan))
        tp = [dec[dec.n == n].tpd.mean() if len(dec[dec.n == n]) else np.nan for n in SIZES]
        rows.append([DLAB[d], lab, "list price"] + fmt_row(lp, "{:.4f}"))
        rows.append([DLAB[d], lab, "prompt tokens per decision"] + fmt_row(tp, "{:.0f}"))
    L += md_table(["arm", "model", "measure", "8", "16", "32", "64", "128"], rows) + [""]
    rows = []
    for d in (TAB, SHD):
        for m in CHEAP:
            D = al[(al.design == d) & (al.model == m)]
            if len(D):
                rows.append([DLAB[d], MLAB[m]] + fmt_row([D[D.n == n].list_price.mean() if len(D[D.n == n]) else np.nan
                                                          for n in SIZES], "{:.4f}"))
    L += ["By model (list price per episode, US$):", ""] + md_table(["arm", "model", "8", "16", "32", "64", "128"],
                                                                     rows) + [""]
    return L


_DEC = {}                     # (src, world, n, design, model, seed) -> decisions (assignments), from capacity_rows()


def decisions(r) -> int:
    return _DEC.get((r.src, r.world, int(r.n), r.design, r.model, int(r.seed)), 0)


# ----------------------------------------------------------------------------- the capacity curve (exploratory)
BIN = 0.25


def capacity_rows(sources=SOURCES) -> tuple:
    """Per (source, model, design, world, N, seed, token bin): site decisions and the good ones (neither duplicate
    nor stale), main measure; and the variant (centre calls: order quality weighted by drones ordered; drones: own site
    choices)."""
    main, var = {}, {}
    for src, base in sources:
        for f in sorted((base / "rescue").glob("*/*/*/s*.json")):
            if f.name.endswith(".logs.jsonl") or ".calls" in f.name:
                continue
            model, cell, design = f.parts[-4], f.parts[-3], f.parts[-2]
            if design not in CAP_DESIGN:
                continue
            r = json.loads(f.read_text())
            m = r["model"]
            if src == "span" and m not in CHEAP:
                continue
            if src == "info" and design not in (CON, BOARD):
                continue
            if src == "strong" and not (m == ARGON and design == RAW):
                continue
            if src == "centre" and design not in (TAB, SHD, THR):
                continue
            sp = r["result"].get("span") or {}
            _DEC[(src, r["world"], int(r["n"]), design, m, int(r["seed"]))] = len(sp.get("assign", []))
            tok = {(c[1], c[2]): c[3] for c in r.get("calls") or []}
            scalls = sp.get("calls", [])
            key0 = (src, m, CAP_DESIGN[design], r["world"], int(r["n"]), int(r["seed"]))
            dup_by_call = {}
            for a in sp.get("assign", []):
                t, aid, call, kind = a[0], a[1], a[2], a[3]
                if call >= 0:
                    ct, agent = scalls[call][0], scalls[call][1]
                    p = tok.get((ct, agent))
                else:
                    p = tok.get((t, aid))
                if kind == "site" and a[6] == 0:
                    bad = True
                elif kind == "site":
                    bad = a[5] >= a[6] > 0
                else:
                    bad = None
                if call >= 0:
                    dup_by_call.setdefault(call, 0)
                    if bad:
                        dup_by_call[call] += 1
                if bad is None or p is None or p <= 0:
                    continue
                b = round(np.log2(p) / BIN) * BIN
                k = key0 + (b,)
                x = main.setdefault(k, [0, 0, 0.0])
                x[0] += 1
                x[1] += int(not bad)
                x[2] += np.log2(p)
                if call < 0:
                    y = var.setdefault(k, [0, 0.0, 0.0])
                    y[0] += 1
                    y[1] += int(not bad)
                    y[2] += np.log2(p)
            for i, (t, agent, ready, menu, sites, missing, chars) in enumerate(scalls):
                if ready <= 0:
                    continue
                p = tok.get((t, agent))
                if p is None or p <= 0:
                    continue
                good = ready - missing - dup_by_call.get(i, 0)
                b = round(np.log2(p) / BIN) * BIN
                y = var.setdefault(key0 + (b,), [0, 0.0, 0.0])
                y[0] += ready
                y[1] += max(0, good)
                y[2] += ready * np.log2(p)
    cols = ["src", "model", "design", "world", "n", "seed", "bin", "trials", "good", "lt_sum"]
    M = pd.DataFrame([k + tuple(v) for k, v in main.items()], columns=cols)
    V = pd.DataFrame([k + tuple(v) for k, v in var.items()], columns=cols)
    for D in (M, V):
        if len(D):
            D["lt"] = D.lt_sum / D.trials
    return M, V


def glm(D: pd.DataFrame, form: str):
    import patsy
    import statsmodels.api as sm
    y = np.column_stack([D.good.to_numpy(float), (D.trials - D.good).to_numpy(float)])
    X = patsy.dmatrix(form, D, return_type="dataframe")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sm.GLM(y, X, family=sm.families.Binomial()).fit()


def capacity_fits(D: pd.DataFrame) -> list:
    """Per model and pooled: deviance-based R^2 of tokens alone, design alone, both; what the design term adds."""
    out = []
    groups = [(MLAB[m], D[D.model == m]) for m in CHEAP + [ARGON] if (D.model == m).any()]
    groups.append(("all models (model-specific intercepts and token slopes)", D))
    for lab, g in groups:
        if g.design.nunique() < 2 or len(g) < 10:
            continue
        pooled = g.model.nunique() > 1
        base = "C(model)" if pooled else "1"
        tokf = "C(model) + C(model):lt" if pooled else "lt"
        f0 = glm(g, base)
        ft = glm(g, tokf)
        fd = glm(g, f"{base} + C(design)")
        fb = glm(g, f"{tokf} + C(design)")
        r2 = {k: 1 - f.deviance / f0.deviance for k, f in (("tok", ft), ("des", fd), ("both", fb))}
        slope = (float(ft.params["lt"]) if not pooled else np.nan)
        out.append({"group": lab, "decisions": int(g.trials.sum()), "designs": int(g.design.nunique()),
                    "slope": slope, "slope_both": float(fb.params["lt"]) if not pooled else np.nan,
                    "intercept": float(ft.params["Intercept"]) if not pooled else np.nan,
                    "r2_tok": r2["tok"], "r2_des": r2["des"], "r2_both": r2["both"],
                    "design_adds": r2["both"] - r2["tok"], "tokens_add": r2["both"] - r2["des"],
                    "aic_tok": ft.aic, "aic_both": fb.aic, "lr": ft.deviance - fb.deviance,
                    "lr_df": int(fb.df_model - ft.df_model), "fit_tok": ft, "fit_both": fb})
    return out


def capacity_points(D: pd.DataFrame) -> pd.DataFrame:
    """One point per model, design and N: decisions, mean log2 prompt tokens, quality."""
    g = D.groupby(["model", "design", "n"]).agg(trials=("trials", "sum"), good=("good", "sum"), lt=("lt_sum", "sum"))
    g["lt"] = g["lt"] / g["trials"]
    g["q"] = g["good"] / g["trials"]
    return g.reset_index()


def residuals(D: pd.DataFrame, fits: list) -> pd.DataFrame:
    """Per model and design: observed quality minus the tokens-only fit's prediction (decision-weighted)."""
    rows = []
    for f in fits:
        if f["group"].startswith("all"):
            continue
        m = [k for k, v in MLAB.items() if v == f["group"]][0]
        g = D[D.model == m]
        lo = f["fit_tok"].params["Intercept"] + f["fit_tok"].params["lt"] * g["lt"]
        pred = 1 / (1 + np.exp(-lo))
        g = g.assign(pred=pred * g.trials)
        for d, h in g.groupby("design"):
            rows.append({"model": f["group"], "design": d, "decisions": int(h.trials.sum()),
                         "observed": h.good.sum() / h.trials.sum(), "predicted": h.pred.sum() / h.trials.sum()})
    return pd.DataFrame(rows)


def capacity_md(M: pd.DataFrame, V: pd.DataFrame) -> list:
    L = ["### Exploratory: the capacity curve (decision quality against what an agent reads)", "",
         "Added as registered in section 10 of the pre-registration and labelled exploratory (no test). Every stored "
         "call record and mechanism log of the span study (all designs, three cheap models), the information-load "
         "study (Mosaic with neighbour-only relay; the board), check A (the Argon coordinator) and this study (the "
         "state-table and sharded coordinators; Argon threshold drones; the planner has no prompt). Unit: one decision "
         "(one drone's assignment: an order of a centre call or a drone's own choice); x = log2 of the prompt tokens "
         "of the call that made it. Main measure, the same for every design: among site assignments, the share that is "
         "neither duplicate nor stale (judged against the true state). Binomial logistic regressions on counts by "
         "episode and token bin (0.25 in log2 tokens); R^2 = 1 - deviance / deviance of the intercept-only fit (per "
         "model; pooled: model intercepts); 'design adds' = R^2 with tokens and design minus R^2 with tokens alone. "
         "Episodes are clustered, so the likelihood-ratio statistics are descriptive.", ""]
    for name, D in (("Main measure (site assignments neither duplicate nor stale, every design)", M),
                    ("Variant (centres: order quality per call, weighted by drones ordered; drones: own site choices)", V)):
        if not len(D):
            continue
        F = capacity_fits(D)
        L += [f"**{name}**", ""]
        rows = [[f["group"], f"{f['decisions']:,}", f["designs"],
                 s3(f["slope"]) if np.isfinite(f["slope"]) else "-",
                 s3(f["slope_both"]) if np.isfinite(f["slope_both"]) else "-",
                 f"{f['r2_tok']:.3f}", f"{f['r2_des']:.3f}", f"{f['r2_both']:.3f}", f"{f['design_adds']:+.3f}",
                 f"{f['tokens_add']:+.3f}", f"{f['lr']:.0f} ({f['lr_df']})", f"{f['aic_tok'] - f['aic_both']:.0f}"]
                for f in F]
        L += md_table(["model", "decisions", "designs", "token slope (log-odds per doubling)",
                       "token slope with design", "R^2 tokens", "R^2 design", "R^2 both", "design adds",
                       "tokens add", "LR design (df)", "AIC tokens minus both"], rows) + [""]
        if D is M:
            R = residuals(D, F)
            if len(R):
                L += ["Per model and design: decision-weighted quality observed and predicted by the tokens-only fit "
                      "of the model (main measure):", ""]
                L += md_table(["model", "design", "decisions", "observed", "predicted from tokens", "difference"],
                              [[r.model, r.design, f"{r.decisions:,}", f3(r.observed), f3(r.predicted),
                                s3(r.observed - r.predicted)] for r in R.itertuples()]) + [""]
            P = capacity_points(D)
            L += ["Points of the figure (main measure; per model, design and team size; mean prompt tokens of the "
                  "decisions' calls):", ""]
            L += md_table(["model", "design", "N", "decisions", "mean prompt tokens", "quality"],
                          [[MLAB.get(r.model, r.model), r.design, r.n, f"{r.trials:,}", f"{2 ** r.lt:.0f}", f3(r.q)]
                           for r in P.itertuples() if r.trials >= 30]) + [""]
            L += ["Tokens-only fits per model (for the figure): " + "; ".join(
                f"{f['group']} intercept {f['intercept']:+.3f}, slope {f['slope']:+.3f}"
                for f in F if np.isfinite(f["slope"])) + ".", ""]
    return L


# ----------------------------------------------------------------------------- spend, summary, writing
def spend_md() -> list:
    rows = NC.ledger_rows()
    L = ["### Spend", ""]
    by = {}
    for r in rows:
        if r.get("row") in ("calibration", "episode", "failed_attempt"):
            k = (r.get("arm", "-"), r["row"])
            b = by.setdefault(k, [0, 0.0, 0.0])
            b[0] += 1
            b[1] += float(r.get("api_usd", 0.0))
            b[2] += float(r.get("list_usd", 0.0) or 0.0)
    L += md_table(["arm", "ledger rows", "rows", "API spend (US$)", "list price (US$)"],
                  [[a, k, n, f"{s:.3f}", f"{lp:.3f}"] for (a, k), (n, s, lp) in sorted(by.items())]) + [""]
    proc = [r for r in rows if r.get("row") == "process"]
    L += [f"Ledger total (calibration, episodes and failed attempts): US${NC.ledger_total():.3f} of the US$40 cap. "
          f"Runner processes: {len(proc)}; their clients' API spend: US${sum(r.get('client_api_usd', 0) for r in proc):.3f} "
          "(the ledger's episode rows count each episode once; the failed-attempt rows hold the spend of attempts that "
          "were rerun from the cache or not finished).", ""]
    return L


def summary(al, P, SEC) -> list:
    A = cheap(al)
    t = {x["test"]: x for x in P}

    def sz(d, w, n, models=CHEAP):
        v = by_size(al, d, w, models=models)
        return v[SIZES.index(n)]
    L = ["### Summary", ""]
    parts = []
    for i in ("C1", "C2", "C3", "C4"):
        x = t[i]
        if x["r"] is None:
            parts.append(f"{i} not run")
            continue
        parts.append(f"{i} {civ(x['r']['est'], x['r']['lo'], x['r']['hi'])} ({x['verdict']}; Holm p(a) "
                     f"{pfmt(x['holm_a'])}, p(b) {pfmt(x['holm_b'])})")
    L.append("Pre-registered primary tests: " + "; ".join(parts) + ".")
    for w in ("simple", "complex"):
        L.append(f"In the {w} world with 8 and 128 drones (mean of the three cheap models): raw-report coordinator "
                 f"{f3(sz(RAW, w, 8))} and {f3(sz(RAW, w, 128))}; state-table coordinator {f3(sz(TAB, w, 8))} and "
                 f"{f3(sz(TAB, w, 128))}; sharded coordinator {f3(sz(SHD, w, 8))} and {f3(sz(SHD, w, 128))}; threshold "
                 f"drones {f3(sz(THR, w, 8))} and {f3(sz(THR, w, 128))}; neighbour-only Mosaic {f3(sz(CON, w, 8))} and "
                 f"{f3(sz(CON, w, 128))}; best decentralized design {f3(sz('best', w, 8))} and {f3(sz('best', w, 128))}; "
                 f"greedy planner {f3(sz(GRD, w, 8, [PLAN]))} and {f3(sz(GRD, w, 128, [PLAN]))}.")
    s = {i: (r, d) for i, txt, u, alt, r, d in SEC}
    for n in (128, 32):
        k = f"SC4-coord-{n}"
        if k in s and s[k][0] is not None:
            r = s[k][0]
            c = s[f"SC4-cheap-{n}"][0]
            L.append(f"Same model, {n} drones: Argon threshold drones minus the Argon coordinator "
                     f"{civ(r['est'], r['lo'], r['hi'])} (two-sided p(a) {pfmt(r['p_a'])}, p(b) {pfmt(r['p_b'])}; "
                     f"{r['units']} cells); minus the cheap threshold drones {civ(c['est'], c['lo'], c['hi'])}.")
    return ["### Summary", "", " ".join(L[2:]), ""]


def header() -> list:
    return [HEAD, "",
            "Pre-registered in paper_nc/notes/prereg_competent_centre.md (written 2026-11-03 23:05 UTC and pushed at "
            "23:07 UTC, before any language-model episode; amendments in its section 11). Code: rescueenv/centre_plus.py "
            "(the centres), scripts/nc_centre_run.py (runner; the span runner's code path), scripts/nc_centre.py (this "
            "analysis), tests/test_centre.py; episodes in experiments/nc/competent_centre/span. Worlds, sizes, seeds, "
            "models and engine settings as in the span study. Arms: A, the coordinator reading a compact state table "
            "computed at base from what reached it by radio (sites with victims reported waiting, drones on each, drones "
            "still needed; the search areas of districts with idle drones; the idle drones), one call ordering every "
            "idle drone; B, one coordinator call per district per epoch with its district's table and a one-line summary "
            "of the other districts, ordering the idle drones in its district; C, a greedy planner on the same table "
            "(no model); D, the span study's threshold drones run by Gemini 4 Argon (its default reasoning; reply budget "
            "2,000 tokens). Comparators: the span study's stored episodes (raw-report coordinator, threshold2, Mosaic "
            "with whole-network relay, bee), Mosaic with neighbour-only relay (information-load study) and the Argon "
            "coordinator (check A), same cells.", ""]


def files_md() -> list:
    return ["### Files", "",
            "paper_nc/notes/prereg_competent_centre.md, rescueenv/centre_plus.py, scripts/nc_centre_run.py, "
            "scripts/nc_centre.py, scripts/nature_fig_centre_plus.py (figure, values parsed from this section), "
            "tests/test_centre.py, experiments/nc/competent_centre (episodes, dry run, calibration, spend ledger), "
            "paper_nc/figures/nat_fig_centre_plus.pdf/png, paper_nature/notes/fig_caption_centre_plus.md.", ""]


def build(B: int) -> tuple:
    al, cl = load()
    P = primary(al, B)
    SEC = secondary(al, B)
    M, V = capacity_rows()                          # also fills _DEC (decisions per episode) for the cost table
    L = header() + summary(al, P, SEC) + test_tables(P, SEC) + score_tables(al, B) + mechanism(al, cl, B) \
        + argon_tables(al, B) + cost_tables(al) + capacity_md(M, V) + spend_md() + files_md()
    return "\n".join(L).rstrip() + "\n", {"al": al, "cl": cl, "P": P, "SEC": SEC, "M": M, "V": V}


def append(md: str, replace_own: bool, path: Path = None):
    path = path or RESULTS
    text = path.read_text()                          # re-read just before appending
    if HEAD + "\n" in text:
        if not replace_own:
            raise SystemExit(f"{HEAD} already in {path}; use --replace-own to replace this script's own section")
        i = text.index(HEAD + "\n")
        if "\n## " in text[i + len(HEAD):]:
            raise SystemExit("the existing section is not the last one; not replacing")
        text = text[:i].rstrip("\n") + "\n"
    path.write_text(text.rstrip("\n") + "\n\n" + md.rstrip("\n") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--replace-own", action="store_true")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    md, _ = build(a.boot)
    if a.print:
        print(md)
    if not a.no_md:
        append(md, a.replace_own)


if __name__ == "__main__":
    main()
