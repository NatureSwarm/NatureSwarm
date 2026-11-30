#!/usr/bin/env python3
"""Analysis of the span-of-control study (pre-registered in registrations/prereg_span.md).

Reads experiments/nc/span/<env>/<model>/<cell>/<design>/s<seed>.json and writes the section
"## Span of control: team size and environment complexity" at the end of experiments/RESULTS_NC.md (only that
section) and the figure paper_nc/figures/fig_span.pdf/png.

Primary family (Holm over six within each method): P1 slope of coordinator minus the per-cell best of bee, roost and
threshold2 on log2 N (RescueEnv, both worlds) < 0; P2 that slope steeper in the complex world; P3 roost minus
coordinator at 128 drones in the complex world > 0; P4 the coordinator's advantage over the mean of bee and roost
smaller with 28 cavities than with 7 (NatureEnv nest, same N); P5 the coordinator's order quality per call declines
with log2 prompt tokens; P6 slope of two-level minus single coordinator > 0. Method (a): cluster bootstrap over world
instances (seeds resampled within world type, models fixed). Method (b): mixed model with a random intercept for the
world instance and fixed model (and world) effects, t reference with instances minus world types degrees of freedom.

The mechanism re-analysis of the scaling study (--replay) replays its stored coordinator episodes from the call cache
with instrumented subclasses (no API call; a cache miss stops the replay) and stores the result in
experiments/nc/span/scaling_replay.json, which the section reads.

  python3 scripts/nc_span.py [--boot 10000] [--replay] [--no-md] [--no-fig]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import math
import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = paper_root()
os.chdir(ROOT)
sys.path.insert(0, str(package_root()))

DATA = Path("experiments/nc/span")
REPLAY = DATA / "scaling_replay.json"
PILOT = Path("experiments/nc/span_pilot")
OUT_MD = Path("experiments/RESULTS_NC.md")
HEAD = "## Span of control: team size and environment complexity"
FIG = str(fig_out() / "fig_span")
MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b"]
MLABEL = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
          "or/openai/gpt-oss-20b": "gpt-oss 20B"}
R_DESIGNS = ["solitary", "bee", "threshold2-v2", "roost-v1", "hierarchy", "hierarchy2", "router-v2"]
N_DESIGNS = ["solitary", "bee", "roost-v3", "hierarchy-wide", "hierarchy2"]
DLABEL = {"solitary": "solitary", "bee": "bee", "threshold2-v2": "threshold2", "roost-v1": "roost", "roost-v3": "roost",
          "hierarchy": "coordinator", "hierarchy-wide": "coordinator", "hierarchy2": "two-level coordinator",
          "router-v2": "router"}
PAL = {"solitary": "#8a8a8a", "bee": "#e0a100", "threshold2-v2": "#2a78d6", "roost-v1": "#c2185b", "roost-v3": "#c2185b",
       "hierarchy": "#6b4fb5", "hierarchy-wide": "#6b4fb5", "hierarchy2": "#a08fd6", "router-v2": "#1baf7a"}
NATURE_RD = ["bee", "roost-v1", "threshold2-v2"]
SIZES_R = [8, 16, 32, 64, 128]
SIZES_N = [10, 30, 100]
TRUNC = ("MAX_TOKENS", "length")
WLABEL = {"simple": "simple world", "complex": "complex world"}


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def g3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def pfmt(p):
    if p is None or not np.isfinite(p):
        return "-"
    return f"{p:.4f}" if p >= 0.0001 else f"{p:.1e}"


# ----------------------------------------------------------------------------- data
def load():
    rows, calls = [], []
    for f in sorted(DATA.glob("*/*/*/*/s*.json")):
        try:
            r = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        res, env, n, d = r["result"], r["env"], int(r["n"]), r["design"]
        score = float(res["score"])
        if env == "nature" and r["world"] == "forage-wide":
            score = score / n                                    # food per agent
        C = r.get("calls") or []
        drone = [c for c in C if c[2] >= 0]
        coord = [c for c in C if c[2] == -1]
        group = [c for c in C if c[2] <= -2]
        rec = {"env": env, "world": r["world"], "n": n, "design": d, "model": r["model"], "seed": int(r["seed"]),
               "score": score, "auc": float(res.get("auc", np.nan)), "lost": res.get("lost", np.nan),
               "calls": r["llm"]["calls"], "parse_fail": r["llm"]["parse_failures"],
               "unread": r["llm"].get("order_failures", 0), "in_tok": r["llm"]["prompt_tokens"],
               "out_tok": r["llm"]["output_tokens"], "list_cost": r["llm"]["cost_usd"],
               "api_cost": (r.get("api") or {}).get("cost_usd", 0.0), "api_calls": (r.get("api") or {}).get("calls", 0),
               "cached": (r.get("api") or {}).get("cached", 0), "wall": r.get("wall_s", np.nan),
               "in_drone": np.mean([c[3] for c in drone]) if drone else np.nan,
               "out_drone": np.mean([c[4] for c in drone]) if drone else np.nan,
               "in_coord": np.mean([c[3] for c in coord]) if coord else np.nan,
               "out_coord": np.mean([c[4] for c in coord]) if coord else np.nan,
               "max_coord": max([c[3] for c in coord]) if coord else np.nan,
               "in_group": np.mean([c[3] for c in group]) if group else np.nan,
               "max_group": max([c[3] for c in group]) if group else np.nan,
               "trunc_coord": np.mean([c[5] in TRUNC for c in coord + group]) if coord + group else np.nan,
               "trunc_drone": np.mean([c[5] in TRUNC for c in drone]) if drone else np.nan,
               "missing_orders": res.get("missing_orders", np.nan)}
        if env == "rescue":
            sp = res.get("span", {})
            A = sp.get("assign", [])
            own = [a for a in A if a[2] < 0 and a[3] == "site"]
            ordered = [a for a in A if a[2] >= 0]
            rec["idle"] = sp.get("idle_ticks", 0) / max(1, sp.get("alive_ticks", 1))
            rec["dup_own"] = np.mean([a[5] >= a[6] > 0 for a in own]) if own else np.nan
            rec["stale_own"] = np.mean([a[6] == 0 for a in own]) if own else np.nan
            rec["site_share_own"] = len(own) / max(1, sum(1 for a in A if a[2] < 0))
            osites = [a for a in ordered if a[3] == "site"]
            rec["dup_ord"] = np.mean([a[5] >= a[6] > 0 for a in osites]) if osites else np.nan
            rec["stale_ord"] = np.mean([a[6] == 0 for a in osites]) if osites else np.nan
            # exploratory (amendment A2): orders and own choices that send a drone to another district
            go_own = [a for a in A if a[2] < 0 and len(a) > 8 and a[3] in ("site", "search")]
            go_ord = [a for a in ordered if len(a) > 8 and a[3] in ("site", "search")]
            rec["far_own"] = np.mean([a[8] != a[7] for a in go_own]) if go_own else np.nan
            rec["far_ord"] = np.mean([a[8] != a[7] for a in go_ord]) if go_ord else np.nan
            sites = [a for a in A if a[3] == "site"]
            rec["dup_all"] = np.mean([a[5] >= a[6] > 0 for a in sites]) if sites else np.nan
            rec["stale_all"] = np.mean([a[6] == 0 for a in sites]) if sites else np.nan
            go_all = go_own + go_ord
            rec["far_all"] = np.mean([a[8] != a[7] for a in go_all]) if go_all else np.nan
            rec["victims"] = res.get("victims", np.nan)
            rec["switch"] = (res.get("router") or {}).get("central_share", np.nan)
            by = {}
            for a in ordered:
                by.setdefault(a[2], []).append(a)
            tok = {(c[1], c[2]): c for c in C}
            qs = []
            for i, (t, agent, ready, menu, sites, missing, chars) in enumerate(sp.get("calls", [])):
                if ready <= 0:
                    continue
                aa = by.get(i, [])
                dup = sum(1 for a in aa if a[3] == "site" and a[5] >= a[6] > 0)
                stale = sum(1 for a in aa if a[3] == "site" and a[6] == 0)
                far = sum(1 for a in aa if len(a) > 8 and a[3] in ("site", "search") and a[8] != a[7])
                q = (ready - missing - dup - stale) / ready
                qs.append(q)
                c = tok.get((t, agent))
                calls.append({"world": r["world"], "n": n, "design": d, "model": r["model"], "seed": int(r["seed"]),
                              "t": t, "agent": agent, "ready": ready, "menu": menu, "sites": sites, "missing": missing,
                              "dup": dup, "stale": stale, "far": far, "quality": q, "chars": chars,
                              "prompt": c[3] if c else np.nan, "out": c[4] if c else np.nan,
                              "trunc": (c[5] in TRUNC) if c else np.nan})
            rec["quality"] = np.mean(qs) if qs else np.nan
        rows.append(rec)
    df = pd.DataFrame(rows)
    cl = pd.DataFrame(calls)
    if len(df):
        df["inst"] = df.world + "|" + df.seed.astype(str)
    if len(cl):
        cl["inst"] = cl.world + "|" + cl.seed.astype(str)
    return df, cl


def x_of(n, env="rescue"):
    return np.log2(np.asarray(n, float) / (8.0 if env == "rescue" else 10.0))


# ----------------------------------------------------------------------------- statistics
def series_slopes(df: pd.DataFrame, a: str, b, value: str = "score", env: str = "rescue") -> pd.DataFrame:
    """Per series (world, model, seed): the least-squares slope on x of value(a) - value(b); b may be a list (per-cell
    maximum) or None (value(a) alone)."""
    D = df[df.env == env]
    W = D.pivot_table(index=["world", "model", "seed", "n"], columns="design", values=value, aggfunc="mean")
    if a not in W:
        return pd.DataFrame(columns=["world", "model", "seed", "value"])
    if b is None:
        diff = W[a]
    elif isinstance(b, list):
        if not all(x in W for x in b):
            return pd.DataFrame(columns=["world", "model", "seed", "value"])
        diff = W[a] - W[b].max(axis=1, skipna=False)
    else:
        if b not in W:
            return pd.DataFrame(columns=["world", "model", "seed", "value"])
        diff = W[a] - W[b]
    out = []
    for (w, m, s), g in diff.dropna().groupby(level=[0, 1, 2]):
        ns = g.index.get_level_values(3).to_numpy()
        if len(ns) < 3:
            continue
        out.append({"world": w, "model": m, "seed": s, "value": float(np.polyfit(x_of(ns, env), g.to_numpy(), 1)[0])})
    return pd.DataFrame(out, columns=["world", "model", "seed", "value"])


def cells(df: pd.DataFrame, a: str, b, env: str, world=None, n=None, value: str = "score") -> pd.DataFrame:
    D = df[df.env == env]
    if world is not None:
        D = D[D.world == world]
    if n is not None:
        D = D[D.n == n]
    W = D.pivot_table(index=["world", "n", "model", "seed"], columns="design", values=value, aggfunc="mean")
    if a not in W:
        return pd.DataFrame(columns=["world", "n", "model", "seed", "value"])
    bb = b if isinstance(b, list) else [b]
    if not all(x in W for x in bb):
        return pd.DataFrame(columns=["world", "n", "model", "seed", "value"])
    v = W[a] - (W[bb].mean(axis=1, skipna=False) if isinstance(b, list) else W[b])
    out = v.dropna().reset_index()
    out.columns = ["world", "n", "model", "seed", "value"]
    return out


def p4_cells(df: pd.DataFrame, value: str = "score") -> pd.DataFrame:
    """Per (N, model, seed): advantage A = coordinator - (bee + roost) / 2 with 28 cavities minus with 7."""
    a28 = cells(df, "hierarchy-wide", ["bee", "roost-v3"], "nature", world="nest-k28", value=value)
    a7 = cells(df, "hierarchy-wide", ["bee", "roost-v3"], "nature", world="nest-k7", value=value)
    m = a28.merge(a7, on=["n", "model", "seed"], suffixes=("28", "7"))
    return pd.DataFrame({"world": "nest", "n": m.n, "model": m.model, "seed": m.seed, "value": m.value28 - m.value7})


def _groups(d: pd.DataFrame):
    worlds = sorted(d.world.unique())
    return worlds, {w: sorted(d.loc[d.world == w, "seed"].unique()) for w in worlds}


def boot(d: pd.DataFrame, stat, B: int, seed: int = 0, two_way: bool = False) -> np.ndarray:
    """Cluster bootstrap: seeds (world instances) resampled with replacement within each world type, models fixed (or
    also resampled with two_way); stat(index array) on the resampled rows."""
    worlds, seeds = _groups(d)
    models = sorted(d.model.unique())
    idx = {(w, s, m): np.flatnonzero(((d.world == w) & (d.seed == s) & (d.model == m)).to_numpy())
           for w in worlds for s in seeds[w] for m in models}
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        mm = rng.choice(models, len(models)) if two_way else models
        parts = []
        for w in worlds:
            for s in rng.choice(seeds[w], len(seeds[w])):
                for m in mm:
                    parts.append(idx[(w, s, m)])
        out[b] = stat(np.concatenate(parts) if parts else np.array([], int))
    return out[np.isfinite(out)]


def stat_mean(d):
    v = d["value"].to_numpy(float)
    return lambda ix: float(v[ix].mean()) if len(ix) else np.nan


def stat_world_diff(d, hi="complex", lo="simple"):
    v = d["value"].to_numpy(float)
    w = d["world"].to_numpy()

    def f(ix):
        a, b = v[ix][w[ix] == hi], v[ix][w[ix] == lo]
        return float(a.mean() - b.mean()) if len(a) and len(b) else np.nan
    return f


def ols_coef(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def p5_design(c: pd.DataFrame):
    """Rows of the P5 regression: quality ~ log2 prompt + model and world fixed effects."""
    c = c[np.isfinite(c.prompt) & (c.prompt > 0)]
    X = [np.log2(c.prompt.to_numpy(float))]
    for m in sorted(c.model.unique())[1:]:
        X.append((c.model == m).to_numpy(float))
    for w in sorted(c.world.unique())[1:]:
        X.append((c.world == w).to_numpy(float))
    X.append(np.ones(len(c)))
    return c, c.quality.to_numpy(float), np.column_stack(X)


def stat_p5(c: pd.DataFrame):
    _, y, X = p5_design(c)

    def f(ix):
        if len(ix) < 5:
            return np.nan
        return float(ols_coef(y[ix], X[ix])[0])
    return f


def lmm(d: pd.DataFrame, form: str, pick, groups: str = "inst") -> dict:
    """REML mixed model with a random intercept for the world instance; pick(fit) -> (estimate, variance)."""
    import statsmodels.formula.api as smf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = []
        for method in ("lbfgs", "powell", "nm"):
            try:
                f = smf.mixedlm(form, d, groups=d[groups]).fit(reml=True, method=method)
                fe = f.bse[list(f.fe_params.index)].values          # as scripts/nc_realistic.py: fixed effects only
                if np.all(np.isfinite(fe)) and np.isfinite(f.llf):
                    fits.append(f)
            except Exception:  # noqa: BLE001 - try the next optimizer
                continue
    if not fits:
        # no usable mixed-model fit (e.g. one unit per world instance): ordinary least squares with the same fixed
        # effects, flagged in the tables
        try:
            f = smf.ols(form, d).fit()
            est, var = pick(f)
            return {"est": float(est), "se": float(math.sqrt(max(var, 0.0))), "ols": True}
        except Exception:  # noqa: BLE001 - the test counts as not supported
            return {"est": np.nan, "se": np.nan, "ols": True}
    f = max(fits, key=lambda x: x.llf)
    est, var = pick(f)
    return {"est": float(est), "se": float(math.sqrt(max(var, 0.0))), "ols": False}


def _fe(f):
    return f.fe_params if hasattr(f, "fe_params") else f.params


def pick_mean_models(f):
    names = [n for n in _fe(f).index if n.startswith("C(model)")]
    w = np.ones(len(names)) / len(names)
    cov = f.cov_params().loc[names, names].to_numpy()
    return float(w @ _fe(f)[names].to_numpy()), float(w @ cov @ w)


def pick_coef(name):
    def f(fit):
        return float(_fe(fit)[name]), float(fit.cov_params().loc[name, name])
    return f


def test(d: pd.DataFrame, alt: str, B: int, kind: str = "mean", df_t: int = None, calls: pd.DataFrame = None) -> dict:
    """One-sided test with both methods. kind: mean (P1, P3, P4, P6), world (P2: complex minus simple), p5."""
    if kind == "p5":
        base = calls
        stat = stat_p5(calls)
        est = stat(np.arange(len(p5_design(calls)[0])))
        cc = p5_design(calls)[0].copy()
        cc["lp"] = np.log2(cc.prompt)
        mm = lmm(cc, "quality ~ lp + C(model) + C(world)", pick_coef("lp"))
        bs = boot(cc, stat_p5(cc), B)
        bs2 = boot(cc, stat_p5(cc), B, seed=1, two_way=True)
        n_units, pos, neg = len(cc), None, None
        k_inst = cc.inst.nunique() - cc.world.nunique()
    else:
        base = d
        if kind == "world":
            stat = stat_world_diff(d)
            form, pick = "value ~ 0 + C(model) + C(world, Treatment('simple'))", pick_coef(
                "C(world, Treatment('simple'))[T.complex]")
        else:
            stat = stat_mean(d)
            if d.world.nunique() > 1 and "n" not in d:
                form = "value ~ 0 + C(model) + C(world, Sum)"
            elif "n" in d and d.n.nunique() > 1:
                form = "value ~ 0 + C(model) + C(n, Sum)"
            else:
                form = "value ~ 0 + C(model)"
            pick = pick_mean_models
        dd = d.copy()
        dd["inst"] = dd.world.astype(str) + "|" + dd.seed.astype(str)
        if "n" in dd:
            dd["n"] = dd["n"].astype(str)
        est = stat(np.arange(len(d)))
        mm = lmm(dd, form, pick)
        bs = boot(d, stat, B)
        bs2 = boot(d, stat, B, seed=1, two_way=True)
        n_units = len(d)
        pos, neg = int((d.value > 1e-9).sum()), int((d.value < -1e-9).sum())
        k_inst = dd.inst.nunique() - dd.world.nunique()
    df_t = df_t if df_t is not None else k_inst
    lo, hi = np.percentile(bs, [2.5, 97.5]) if len(bs) else (np.nan, np.nan)
    lo2, hi2 = np.percentile(bs2, [2.5, 97.5]) if len(bs2) else (np.nan, np.nan)
    if len(bs):
        p_a = max(((bs >= 0) if alt == "less" else (bs <= 0)).mean(), 1.0 / B)
    else:
        p_a = np.nan
    se = mm["se"]
    if se is None or not np.isfinite(se) or df_t <= 0:
        p_b = np.nan
    elif se > 0:
        tt = mm["est"] / se
        p_b = float(stats.t.cdf(tt, df_t) if alt == "less" else stats.t.sf(tt, df_t))
    else:
        p_b = 0.0 if (mm["est"] < 0) == (alt == "less") and mm["est"] != 0 else 1.0
    return {"units": n_units, "est": float(est), "lo": float(lo), "hi": float(hi), "lo2": float(lo2), "hi2": float(hi2),
            "p_a": float(p_a), "lmm": mm["est"], "se": se, "df": df_t, "p_b": p_b, "pos": pos, "neg": neg,
            "ols": mm.get("ols", False)}


def holm(ps: list) -> list:
    ps = [1.0 if (p is None or not np.isfinite(p)) else p for p in ps]
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [1.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def mean_ci(d: pd.DataFrame, B: int, stat=None) -> tuple:
    if not len(d):
        return (np.nan, np.nan, np.nan)
    stat = stat or stat_mean(d)
    bs = boot(d, stat, B)
    return (stat(np.arange(len(d))),) + (tuple(np.percentile(bs, [2.5, 97.5])) if len(bs) else (np.nan, np.nan))


# ----------------------------------------------------------------------------- the tests
def primary(df: pd.DataFrame, cl: pd.DataFrame, B: int) -> list:
    out = []
    s1 = series_slopes(df, "hierarchy", NATURE_RD)
    out.append(("P1", "RescueEnv: slope per doubling of coordinator minus the best of bee, roost and threshold2 < 0",
                "series", test(s1, "less", B) if len(s1) else None))
    out.append(("P2", "the slope of P1 is steeper in the complex world (complex minus simple < 0)", "series",
                test(s1, "less", B, kind="world") if s1.world.nunique() == 2 else None))
    c3 = cells(df, "roost-v1", "hierarchy", "rescue", world="complex", n=128)
    out.append(("P3", "128 drones, complex world: roost minus coordinator > 0", "cells",
                test(c3.drop(columns=["n"]), "greater", B) if len(c3) else None))
    c4 = p4_cells(df)
    out.append(("P4", "NatureEnv nest: coordinator minus mean of bee and roost, 28 minus 7 cavities < 0", "cells",
                test(c4, "less", B) if len(c4) else None))
    c5 = cl[(cl.design == "hierarchy") & (cl.agent == -1)] if len(cl) else cl
    out.append(("P5", "coordinator calls: slope of order quality on log2 prompt tokens < 0", "calls",
                test(None, "less", B, kind="p5", calls=c5) if len(c5) > 10 else None))
    s6 = series_slopes(df, "hierarchy2", "hierarchy")
    out.append(("P6", "slope per doubling of two-level minus single coordinator > 0", "series",
                test(s6, "greater", B) if len(s6) else None))
    pa = holm([r[3]["p_a"] if r[3] else np.nan for r in out])
    pb = holm([r[3]["p_b"] if r[3] else np.nan for r in out])
    return [(i, txt, unit, r, a, b) for (i, txt, unit, r), a, b in zip(out, pa, pb)]


def secondary(df: pd.DataFrame, B: int) -> list:
    out = []
    s1 = []
    for b in NATURE_RD:
        s = series_slopes(df, "hierarchy", b)
        s1.append((f"S1-{DLABEL[b]}", f"slope of coordinator minus {DLABEL[b]} < 0", test(s, "less", B) if len(s) else None))
    pa = holm([r[2]["p_a"] if r[2] else np.nan for r in s1])
    pb = holm([r[2]["p_b"] if r[2] else np.nan for r in s1])
    out += [(i, t, r, a, b) for (i, t, r), a, b in zip(s1, pa, pb)]
    se = series_slopes(df, "hierarchy", NATURE_RD, value="auc")
    if len(se):
        out.append(("S2-P1", "efficiency: slope of coordinator minus the best nature-inspired design < 0",
                    test(se, "less", B), None, None))
        if se.world.nunique() == 2:
            out.append(("S2-P2", "efficiency: that slope steeper in the complex world", test(se, "less", B, kind="world"),
                        None, None))
    s6e = series_slopes(df, "hierarchy2", "hierarchy", value="auc")
    if len(s6e):
        out.append(("S2-P6", "efficiency: slope of two-level minus single coordinator > 0", test(s6e, "greater", B),
                    None, None))
    s1all = series_slopes(df, "hierarchy", NATURE_RD)
    for w in ("simple", "complex"):
        s = s1all[s1all.world == w]
        if len(s):
            out.append((f"S3-P1-{w}", f"P1 in the {w} world", test(s, "less", B), None, None))
    c3 = cells(df, "roost-v1", "hierarchy", "rescue", world="complex", n=128).drop(columns=["n"])
    for m in MODELS:
        s = c3[c3.model == m]
        if len(s):
            out.append((f"S3-P3-{MLABEL[m]}", f"P3 with {MLABEL[m]}", test(s, "greater", B), None, None))
    c4 = p4_cells(df)
    for n in SIZES_N:
        s = c4[c4.n == n].drop(columns=["n"])
        if len(s):
            out.append((f"S3-P4-N{n}", f"P4 with {n} scouts", test(s, "less", B), None, None))
    sf = series_slopes(df[df.world == "forage-wide"], "hierarchy-wide", None, env="nature")
    wf = df[(df.env == "nature") & (df.world == "forage-wide")]
    if len(wf):
        P = wf.pivot_table(index=["world", "model", "seed", "n"], columns="design", values="score")
        if all(x in P for x in ("hierarchy-wide", "bee", "roost-v3")):
            v = (P["hierarchy-wide"] - P[["bee", "roost-v3"]].mean(axis=1, skipna=False)).dropna()
            rows = []
            for (w, m, s), g in v.groupby(level=[0, 1, 2]):
                ns = g.index.get_level_values(3).to_numpy()
                if len(ns) >= 2:
                    rows.append({"world": w, "model": m, "seed": s,
                                 "value": float(np.polyfit(x_of(ns, "nature"), g.to_numpy(), 1)[0])})
            sf = pd.DataFrame(rows, columns=["world", "model", "seed", "value"])
            if len(sf):
                out.append(("S4", "forage-wide: slope of coordinator minus mean of bee and roost (food per agent) < 0",
                            test(sf, "less", B), None, None))
    return out


# ----------------------------------------------------------------------------- the scaling-study replay
def replay(B_unused=None) -> dict:
    """Replay the scaling study's coordinator episodes from the call cache with instrumented subclasses."""
    import dataclasses
    import threading
    from natureswarm.llm import LLMClient, LLMError
    from natureswarm.natureenv.common import DecisionEngine
    from natureswarm.natureenv import scaling as NSC
    from natureswarm.rescueenv.mission import RescueMission
    from natureswarm.rescueenv.missions import ALL_MISSIONS
    from natureswarm.rescueenv.orgs import ORGS as RORGS
    from natureswarm.rescueenv.run import MAX_OUTPUT, thinking_for

    class CacheOnly(LLMClient):
        def _request(self, *a, **k):
            raise LLMError("cache miss")

    class Rows:
        def __init__(self, client):
            self.client, self.stats, self.rows = client, client.stats, []
            self._lock = threading.Lock()

        def generate(self, model, user, system=None, **kw):
            r = self.client.generate(model, user, system, **kw)
            m = re.match(r"(?:Tick|Round) (\d+) of", user or "")
            coord = (system or "").startswith(("You coordinate", "You lead"))
            with self._lock:
                self.rows.append([int(m.group(1)) if m else -1, -1 if coord else 0, int(r.prompt_tokens),
                                  int(r.output_tokens + r.thought_tokens), str(r.finish_reason or "")])
            return r

    class LoggedRescue(RescueMission):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.mlog = {"calls": [], "assign": [], "idle": 0, "alive": 0}
            self._cur = -1

        def coordinate(self, ready, t):
            u0 = self.counts["unread_orders"]
            sites = sum(1 for k in self.board.values() if k.waiting > 0)
            self._cur = len(self.mlog["calls"])
            self.mlog["calls"].append([t, len(ready), sites, 0])
            super().coordinate(ready, t)
            self.mlog["calls"][self._cur][3] = self.counts["unread_orders"] - u0
            self._cur = -1

        def assign(self, d, choice, t, src_override=None):
            if self._cur >= 0:
                kind, payload, _ = choice
                already = need = 0
                if kind == "site":
                    n, k = self.waiting(self.sites[payload[0]])
                    need = n + 2 * k
                    already = sum(1 for o in self.drones if o is not d and o.alive and o.task and
                                  o.task.get("kind") in ("site", "stage") and o.task.get("sid") == payload[0])
                self.mlog["assign"].append([self._cur, kind, already, need])
            return super().assign(d, choice, t, src_override)

        def move(self, t):
            alive = [d for d in self.drones if d.alive]
            self.mlog["alive"] += len(alive)
            self.mlog["idle"] += sum(1 for d in alive if d.idle)
            return super().move(t)

    client = CacheOnly(max_concurrency=64)
    out = {"rescue": [], "nature": [], "dropped": []}
    for n, mission, folder in [(8, "rescue-clustered", "rescue_robust"), (16, "rescue-scale16", "rescue_robust"),
                               (32, "rescue-scale32", "rescue_robust"), (64, "rescue-scale64", "scaling"),
                               (128, "rescue-scale128", "scaling")]:
        if mission not in ALL_MISSIONS:
            ALL_MISSIONS[mission] = dataclasses.replace(ALL_MISSIONS["rescue-scale32"], name=mission, n_drones=n)
        for seed in range(3):
            p = Path(f"experiments/nc/{folder}/gemini-2.5-flash-lite/{mission}/hierarchy/s{seed}.json")
            if not p.exists():
                continue
            old = json.loads(p.read_text())
            rows = Rows(client)
            eng = DecisionEngine(rows, "gemini-2.5-flash-lite", temperature=0.7, base_seed=seed,
                                 thinking=thinking_for("gemini-2.5-flash-lite"), max_output_tokens=MAX_OUTPUT)
            try:
                m = LoggedRescue(ALL_MISSIONS[mission], RORGS["hierarchy"], eng, seed)
                res = m.run()
            except LLMError as e:
                out["dropped"].append([mission, seed, str(e)])
                continue
            same = res["score"] == old["result"]["score"] and eng.calls == old["llm"]["calls"]
            if not same:
                out["dropped"].append([mission, seed, "not reproduced"])
                continue
            co = [r for r in rows.rows if r[1] == -1]
            calls = []
            for i, (t, ready, sites, miss) in enumerate(m.mlog["calls"]):
                aa = [a for a in m.mlog["assign"] if a[0] == i]
                dup = sum(1 for a in aa if a[1] == "site" and a[2] >= a[3] > 0)
                stale = sum(1 for a in aa if a[1] == "site" and a[3] == 0)
                c = next((r for r in co if r[0] == t), None)
                calls.append([n, seed, t, ready, sites, miss, dup, stale, c[2] if c else None, c[3] if c else None,
                              c[4] if c else ""])
            out["rescue"].append({"n": n, "seed": seed, "score": res["score"], "auc": res["auc"],
                                  "idle": m.mlog["idle"] / max(1, m.mlog["alive"]), "calls": calls,
                                  "site_orders": sum(1 for a in m.mlog["assign"] if a[1] == "site"),
                                  "orders": len(m.mlog["assign"])})
    # NatureEnv: nest-k7-static and forage-dense with the wide coordinator
    from natureswarm.natureenv.forage import ForageMission
    from natureswarm.natureenv.nest import NestMission

    def logged(base):
        class L(base):
            def _coordinate(self, rnd, scouts):
                u0 = self.missing_orders
                moves = super()._coordinate(rnd, scouts)
                self.mlog.append([rnd, len(scouts), self.missing_orders - u0,
                                  sum(1 for _, mv in moves if mv[0] == "stay")])
                return moves

            def coordinate(self, col, idle, tick, eng):
                u0 = self.missing_orders[col.cid]
                self._rest = 0
                super().coordinate(col, idle, tick, eng)
                self.mlog.append([tick, len(idle), self.missing_orders[col.cid] - u0, self._rest])

            def start_trip(self, col, a, choice, tick):
                if choice[0] == "rest":
                    self._rest = getattr(self, "_rest", 0) + 1
                return super().start_trip(col, a, choice, tick)
        return L

    LNest, LForage = logged(NestMission), logged(ForageMission)
    for mission in ("nest-k7-static", "forage-dense"):
        for n in (10, 30, 50, 100, 200):
            for seed in range(3):
                p = Path(f"experiments/nc/scaling/gemini-2.5-flash-lite/{mission}/hierarchy-wide-n{n}/s{seed}.json")
                if not p.exists():
                    continue
                old = json.loads(p.read_text())
                rows = Rows(client)
                eng = DecisionEngine(rows, "gemini-2.5-flash-lite", temperature=0.7, base_seed=seed, thinking=None,
                                     max_output_tokens=350, workers=64)
                base, dense = NSC.SCALING_MISSIONS[mission]
                from natureswarm.natureenv.missions import spec
                fam, cfg = spec(base)
                cfg = dataclasses.replace(cfg, n_agents=n) if fam == "nest" else dataclasses.replace(cfg, n0=n, n_max=n)
                try:
                    m = (LNest if fam == "nest" else LForage)(cfg, NSC.SCALING_ORGS["hierarchy-wide"], eng, seed)
                    m.mlog = []
                    if dense:
                        for pt in m.patches:
                            if math.isfinite(pt.volume):
                                pt.volume *= n / 8.0
                    res = m.run()
                except LLMError as e:
                    out["dropped"].append([mission, n, seed, str(e)])
                    continue
                if not (res["score"] == old["result"]["score"] and eng.calls == old["llm"]["calls"]):
                    out["dropped"].append([mission, n, seed, "not reproduced"])
                    continue
                co = [r for r in rows.rows if r[1] == -1]
                out["nature"].append({"mission": mission, "n": n, "seed": seed, "score": res["score"],
                                      "how": res.get("how"), "decision_round": res.get("decision_round"),
                                      "log": m.mlog, "coord": co})
    REPLAY.write_text(json.dumps(out))
    return out


# ----------------------------------------------------------------------------- tables
def slope_ci(d: pd.DataFrame, B: int) -> str:
    if not len(d):
        return "-"
    m, lo, hi = mean_ci(d, B)
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def exponent(df: pd.DataFrame, design: str, value: str, env: str = "rescue", world=None) -> pd.DataFrame:
    D = df[(df.env == env) & (df.design == design)]
    if world is not None:
        D = D[D.world == world]
    rows = []
    for (w, m, s), g in D.groupby(["world", "model", "seed"]):
        g = g[np.isfinite(g[value]) & (g[value] > 0)]
        if g.n.nunique() >= 3:
            rows.append({"world": w, "model": m, "seed": s,
                         "value": float(np.polyfit(np.log(g.n.to_numpy(float)), np.log(g[value].to_numpy(float)), 1)[0])})
    return pd.DataFrame(rows, columns=["world", "model", "seed", "value"])


def by_n(df, env, world, design, value, sizes):
    D = df[(df.env == env) & (df.design == design)]
    if world is not None:
        D = D[D.world == world]
    return [D[D.n == n][value].mean() if len(D[D.n == n]) else np.nan for n in sizes]


def fmtrow(vals, fmt="{:.3f}"):
    return [("-" if (v is None or not np.isfinite(v)) else fmt.format(v)) for v in vals]


def build(df: pd.DataFrame, cl: pd.DataFrame, B: int) -> str:
    R = df[df.env == "rescue"]
    N = df[df.env == "nature"]
    prim = primary(df, cl, B)
    sec = secondary(df, B)
    L = [HEAD, ""]
    L += ["Pre-registered in paper_nc/notes/prereg_span.md (written before any language-model episode; deviations and "
          "amendments at the end). Code: rescueenv/span.py (the D-district RescueEnv world), natureenv/span.py (nest-site "
          "selection with 7 or 28 cavities, foraging with patches growing with the colony), scripts/nc_span_run.py "
          "(runner), scripts/nc_span.py (this analysis), tests/test_span.py; episodes in experiments/nc/span. Models: "
          + ", ".join(MLABEL[m] for m in MODELS if m in set(df.model)) + "; temperature 0.7; seeds 0-2.", ""]
    L += ["RescueEnv: N drones work in N / 8 districts, each a copy of the standard 35 x 35 world (its own rubble, "
          "fire, victims and base station; district A1 is the standard world of the seed), so drone density, victim "
          "density and fire density are those of the standard mission at every N, and the base station network "
          "reaches every drone. Simple world: the world of rescue-clustered (18 victims per district, a quarter "
          "trapped, one slow fire). Complex world: the world of rescue-wildfire (two ignitions, fast spread) with half "
          "of the victims trapped and 6 more appearing at tick 25 in every district (24 victims per district). Score: "
          "fraction rescued; efficiency: mean rescued fraction over the 60 ticks. Designs: solitary, bee, threshold2 "
          "(threshold2-v2), roost (roost-v1), coordinator (one call every two ticks, one order per idle drone, reply "
          "budget 40 tokens per idle drone, at least 700), two-level coordinator (one group coordinator per district "
          "and a top coordinator), router (router-v2). NatureEnv: nest-site selection with 7 (nest-k7-static) or 28 "
          "cavities, and forage-wide (round(7 N / 8) patches with the standard food each), N = 10, 30, 100; "
          "coordinator = hierarchy-wide (reply budget the larger of 600 and 400 + 20 N tokens), roost = roost-v3.", ""]
    counts = df.groupby(["env", "model"]).size()
    L += ["Episodes: " + "; ".join(f"{e} {MLABEL.get(m, m)} {v}" for (e, m), v in counts.items()) + ".", ""]
    # ---- summary
    L += ["### Summary", "", summary(df, cl, prim, B), ""]
    # ---- score tables
    L += ["### RescueEnv: fraction rescued by team size (mean over models and seeds)", "",
          "Slope: mean over series (world type, model, seed) of the least-squares slope on log2 N, per doubling of N, "
          "with the 95% cluster-bootstrap interval (seeds resampled within world type, models fixed).", ""]
    for w in ("simple", "complex"):
        L += [f"**{WLABEL[w].capitalize()}**", "",
              "| design | " + " | ".join(f"{n} drones" for n in SIZES_R) + " | slope per doubling [95% CI] | efficiency, 8 drones | efficiency, 128 drones |",
              "|---|" + "---|" * (len(SIZES_R) + 3)]
        for d in R_DESIGNS:
            if d not in set(R.design):
                continue
            vals = by_n(df, "rescue", w, d, "score", SIZES_R)
            ef = by_n(df, "rescue", w, d, "auc", SIZES_R)
            sl = series_slopes(df[df.world == w], d, None)
            L.append(f"| {DLABEL[d]} | " + " | ".join(fmtrow(vals)) + f" | {slope_ci(sl, B)} | {g3(ef[0])} | {g3(ef[-1])} |")
        L.append("")
    L += ["By model (fraction rescued, mean over both worlds and seeds):", "",
          "| model | design | " + " | ".join(f"{n}" for n in SIZES_R) + " | slope per doubling |", "|---|---|" + "---|" * (len(SIZES_R) + 1)]
    for m in MODELS:
        if m not in set(R.model):
            continue
        for d in R_DESIGNS:
            D = df[df.model == m]
            if d not in set(D[D.env == "rescue"].design):
                continue
            vals = by_n(D, "rescue", None, d, "score", SIZES_R)
            sl = series_slopes(D, d, None)
            L.append(f"| {MLABEL[m]} | {DLABEL[d]} | " + " | ".join(fmtrow(vals)) + f" | {f3(sl.value.mean()) if len(sl) else '-'} |")
    L.append("")
    # ---- coordinator minus comparators by N
    L += ["### RescueEnv: the coordinator against the nature-inspired designs", "",
          "Mean paired difference in the same cell (world, N, model, seed) with the 95% cluster-bootstrap interval. "
          "'best' is the per-cell highest score of bee, roost and threshold2 (the pre-registered comparator of P1).", "",
          "| world | comparison | " + " | ".join(f"{n} drones" for n in SIZES_R) + " |", "|---|---|" + "---|" * len(SIZES_R)]
    for w in ("simple", "complex"):
        for lab, a, b in [("coordinator minus best", "hierarchy", NATURE_RD), ("coordinator minus bee", "hierarchy", "bee"),
                          ("coordinator minus roost", "hierarchy", "roost-v1"),
                          ("coordinator minus threshold2", "hierarchy", "threshold2-v2"),
                          ("two-level minus coordinator", "hierarchy2", "hierarchy"),
                          ("roost minus two-level", "roost-v1", "hierarchy2")]:
            vals = []
            for n in SIZES_R:
                if isinstance(b, list):
                    c = cells_best(df, a, b, w, n)
                else:
                    c = cells(df, a, b, "rescue", world=w, n=n).drop(columns=["n"])
                if len(c):
                    m, lo, hi = mean_ci(c, B)
                    vals.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                else:
                    vals.append("-")
            L.append(f"| {w} | {lab} | " + " | ".join(vals) + " |")
    L.append("")
    # ---- primary tests
    L += ["### Pre-registered primary tests", "",
          "One-sided tests. (a) cluster bootstrap over world instances (seeds resampled within world type, models fixed; "
          f"{B} resamples). (b) mixed model with a random intercept for the world instance and fixed effects for model "
          "(and world type when both are pooled), t reference with the stated degrees of freedom. Holm within each "
          "method over the six tests. Supported: both Holm-adjusted p values below 0.05. Two-way interval: models also "
          "resampled (sensitivity). Units: series slopes per doubling of N (P1, P2, P6), cells (P3, P4) or coordinator "
          "calls (P5; slope per doubling of prompt tokens).", "",
          "| test | prediction | units | estimate [95% CI] | two-way CI | for / against | p(a) | Holm p(a) | mixed-model estimate (SE), df | p(b) | Holm p(b) | supported |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, txt, unit, r, ha, hb in prim:
        if r is None:
            L.append(f"| {i} | {txt} | - | not available | - | - | - | - | - | - | - | no |")
            continue
        sup = "yes" if (ha < 0.05 and hb < 0.05) else ("bootstrap only" if ha < 0.05 else "no")
        fa = "-" if r["pos"] is None else (f"{r['pos']} / {r['neg']}" if i not in ("P1", "P2", "P4") else f"{r['neg']} / {r['pos']}")
        L.append(f"| {i} | {txt} | {r['units']} {unit} | {r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | "
                 f"[{r['lo2']:+.3f}, {r['hi2']:+.3f}] | {fa} | {pfmt(r['p_a'])} | {pfmt(ha)} | "
                 f"{r['lmm']:+.3f} ({r['se']:.3f}), {r['df']}{' (OLS)' if r['ols'] else ''} | {pfmt(r['p_b'])} | {pfmt(hb)} | {sup} |")
    L.append("")
    # ---- secondary
    L += ["### Pre-registered secondary tests", "",
          "S1: Holm within the family of three; the others without correction. Same methods as the primary tests.", "",
          "| test | prediction | units | estimate [95% CI] | p(a) | Holm p(a) | mixed-model estimate (SE), df | p(b) | Holm p(b) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for i, txt, r, ha, hb in sec:
        if r is None:
            L.append(f"| {i} | {txt} | - | not available | - | - | - | - | - |")
            continue
        L.append(f"| {i} | {txt} | {r['units']} | {r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | {pfmt(r['p_a'])} | "
                 f"{pfmt(ha) if ha is not None else '-'} | {r['lmm']:+.3f} ({r['se']:.3f}), {r['df']}{' (OLS)' if r['ols'] else ''} | {pfmt(r['p_b'])} | "
                 f"{pfmt(hb) if hb is not None else '-'} |")
    L.append("")
    # ---- NatureEnv
    L += nature_tables(df, B)
    # ---- mechanism
    L += mechanism_tables(df, cl, B)
    L += mechanism_predictions(df, cl, B)
    L += replay_tables()
    L += cost_tables(df)
    L += deviations(df)
    L += ["### Figure and files", "",
          "paper_nc/figures/fig_span.pdf/png: (a) fraction rescued by team size in the complex world (mean over models "
          "and seeds); (b) coordinator minus the per-cell best of bee, roost and threshold2 by team size in both worlds "
          "(95% cluster-bootstrap intervals); (c) the coordinator's prompt tokens per call and order quality by team size; "
          "(d) NatureEnv nest-site selection: the coordinator's advantage over the mean of bee and roost with 7 and 28 "
          "cavities by colony size (with 100 scouts, Gemini 2.5 Flash-Lite and gpt-oss 20B only). Files: paper_nc/notes/prereg_span.md, rescueenv/span.py, natureenv/span.py, "
          "scripts/nc_span_run.py, scripts/nc_span.py, tests/test_span.py, experiments/nc/span.", ""]
    return "\n".join(L)


def cells_best(df, a, b, world, n):
    D = df[(df.env == "rescue") & (df.world == world) & (df.n == n)]
    W = D.pivot_table(index=["world", "model", "seed"], columns="design", values="score")
    if a not in W or not all(x in W for x in b):
        return pd.DataFrame(columns=["world", "model", "seed", "value"])
    v = (W[a] - W[b].max(axis=1, skipna=False)).dropna().reset_index()
    v.columns = ["world", "model", "seed", "value"]
    return v


def forage_check(seeds: int = 6) -> dict:
    """Random-policy check of forage-wide (no model calls): food per agent, empty trips and exhausted patches."""
    from natureswarm.natureenv.common import DecisionEngine
    from natureswarm.natureenv import span as NSP
    from natureswarm.natureenv.run import random_policy
    out = {}
    for n in SIZES_N:
        f, e, x = [], [], []
        for seed in range(seeds):
            m = NSP.make("forage-wide", "solitary", DecisionEngine(None, "x", policy=random_policy, base_seed=seed), seed, n)
            r = m.run()
            c = m.colonies[0]
            f.append(r["score"] / n)
            e.append(c.empty_trips / max(1, len(c.trips)))
            x.append(sum(1 for p in m.patches if p.volume <= 0) / len(m.patches))
        out[n] = (float(np.mean(f)), float(np.mean(e)), float(np.mean(x)))
    return out


def nature_tables(df, B) -> list:
    N = df[df.env == "nature"]
    if not len(N):
        return []
    L = ["### NatureEnv: nest-site selection with 7 and 28 cavities, and foraging with patches growing with N", "",
         "Nest: chosen quality over the best quality. Foraging: food per agent. Mean over models and seeds. Under budget-rule "
         "step 2, Gemini 3.1 Flash-Lite ran neither forage-wide nor nest-site selection with 100 scouts, so those cells "
         "average Gemini 2.5 Flash-Lite and gpt-oss 20B.", "",
         "| mission | design | " + " | ".join(f"N={n}" for n in SIZES_N) + " | input tokens per call, N=10 | N=100 |",
         "|---|---|" + "---|" * (len(SIZES_N) + 2)]
    for w in ("nest-k7", "nest-k28", "forage-wide"):
        for d in N_DESIGNS:
            if d not in set(N[N.world == w].design):
                continue
            vals = by_n(df, "nature", w, d, "score", SIZES_N)
            col = "in_coord" if d == "hierarchy-wide" else ("in_group" if d == "hierarchy2" else "in_drone")
            tk = by_n(df, "nature", w, d, col, SIZES_N)
            L.append(f"| {w} | {DLABEL[d]} | " + " | ".join(fmtrow(vals)) + f" | {fmtrow([tk[0]], '{:.0f}')[0]} | {fmtrow([tk[-1]], '{:.0f}')[0]} |")
    L.append("")
    L += ["Coordinator minus the mean of bee and roost (same cell), by number of cavities and colony size (95% cluster-"
          "bootstrap intervals over seeds, models fixed), and P4's difference:", "",
          "| N | 7 cavities | 28 cavities | 28 minus 7 |", "|---|---|---|---|"]
    c4 = p4_cells(df)
    for n in SIZES_N:
        a7 = cells(df, "hierarchy-wide", ["bee", "roost-v3"], "nature", world="nest-k7", n=n).drop(columns=["n"])
        a28 = cells(df, "hierarchy-wide", ["bee", "roost-v3"], "nature", world="nest-k28", n=n).drop(columns=["n"])
        dd = c4[c4.n == n].drop(columns=["n"])
        L.append(f"| {n} | " + " | ".join(
            (lambda r: "-" if not np.isfinite(r[0]) else f"{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]")(mean_ci(x, B))
            for x in (a7.assign(world="k7"), a28.assign(world="k28"), dd)) + " |")
    L.append("")
    if "forage-wide" in set(N.world):
        fc = forage_check()
        L += ["Caveat on forage-wide (found after the runs): exploring a direction finds the nearest patch there that the "
              "forager does not know yet, so with many foragers the explorers converge on the same near patches, empty "
              "them and return to them. Food per agent therefore falls at 100 agents for every design, including foragers "
              "that choose at random (6 seeds, no model calls): " + "; ".join(
                  f"N = {n}: food per agent {v[0]:.2f}, trips that found an exhausted patch {v[1]:.2f}, patches exhausted "
                  f"{v[2]:.2f}" for n, v in fc.items()) + ". forage-wide does not hold food per agent constant as "
              "intended, so S4 compares designs within a harder world at 100 agents.", ""]
    nf = N[N.design == "hierarchy-wide"]
    if len(nf):
        L += ["NatureEnv coordinator: input tokens per call, unread orders per episode and truncated replies (share of "
              "coordinator calls), mean over models and seeds:", "",
              "| mission | measure | " + " | ".join(f"N={n}" for n in SIZES_N) + " |", "|---|---|" + "---|" * len(SIZES_N)]
        for w in ("nest-k7", "nest-k28", "forage-wide"):
            for lab, col, fm in (("input tokens per call", "in_coord", "{:.0f}"), ("largest prompt", "max_coord", "{:.0f}"),
                                 ("output tokens per call", "out_coord", "{:.0f}"),
                                 ("unread orders per episode", "missing_orders", "{:.1f}"),
                                 ("truncated replies", "trunc_coord", "{:.3f}")):
                L.append(f"| {w} | {lab} | " + " | ".join(fmtrow(by_n(df, "nature", w, "hierarchy-wide", col, SIZES_N), fm)) + " |")
        L.append("")
    return L


def mechanism_tables(df, cl, B) -> list:
    R = df[df.env == "rescue"]
    if not len(R):
        return []
    L = ["### Mechanism: what the coordinator reads and writes", "",
         "Per coordinator call (mean over calls, then over models and seeds): idle drones ordered, prompt and output "
         "tokens (thinking included), the share of ordered drones with no valid order (missing or out of range; the "
         "drone returns to base), duplicate assignments (sent to a site already approached or worked by as many drones "
         "as it can use: normal + 2 x trapped victims waiting, in truth), stale assignments (no victim waiting there any "
         "more), order quality (the share with a valid, non-duplicate, non-stale order) and truncated replies. Idle: "
         "share of alive drone-ticks spent idle after the decisions of the tick.", ""]
    if len(cl):
        L += ["| world | design | measure | " + " | ".join(f"{n}" for n in SIZES_R) + " | exponent in N [95% CI] |",
              "|---|---|---|" + "---|" * (len(SIZES_R) + 1)]
        for w in ("simple", "complex"):
            for d, agents, lab in (("hierarchy", [-1], "coordinator"), ("hierarchy2", "groups", "two-level, group coordinators")):
                C = cl[(cl.world == w) & (cl.design == d)]
                C = C[C.agent <= -2] if agents == "groups" else C[C.agent == -1]
                if not len(C):
                    continue
                E = C.groupby(["world", "n", "model", "seed"]).agg(ready=("ready", "mean"), prompt=("prompt", "mean"),
                                                                   out=("out", "mean"), miss=("missing", "sum"),
                                                                   dup=("dup", "sum"), stale=("stale", "sum"),
                                                                   q=("quality", "mean"), trunc=("trunc", "mean"),
                                                                   tot=("ready", "sum"), mx=("prompt", "max"),
                                                                   far=("far", "sum")).reset_index()
                E["miss_s"], E["dup_s"], E["stale_s"] = E.miss / E.tot, E.dup / E.tot, E.stale / E.tot
                E["far_s"] = E.far / E.tot
                for mlab, col, fm in (("idle drones ordered per call", "ready", "{:.1f}"),
                                      ("prompt tokens per call", "prompt", "{:.0f}"), ("largest prompt", "mx", "{:.0f}"),
                                      ("output tokens per call", "out", "{:.0f}"), ("no valid order (share)", "miss_s", "{:.3f}"),
                                      ("duplicate (share)", "dup_s", "{:.3f}"), ("stale (share)", "stale_s", "{:.3f}"),
                                      ("order quality", "q", "{:.3f}"), ("truncated replies", "trunc", "{:.3f}"),
                                      ("to another district (share; exploratory, A2)", "far_s", "{:.3f}")):
                    vals = [E[E.n == n][col].mean() if len(E[E.n == n]) else np.nan for n in SIZES_R]
                    ex = "-"
                    if col in ("prompt", "out", "mx", "ready"):
                        xr = []
                        for (ww, m, s), g in E.groupby(["world", "model", "seed"]):
                            g = g[np.isfinite(g[col]) & (g[col] > 0)]
                            if g.n.nunique() >= 3:
                                xr.append({"world": ww, "model": m, "seed": s, "value": float(np.polyfit(
                                    np.log(g.n.to_numpy(float)), np.log(g[col].to_numpy(float)), 1)[0])})
                        ex = slope_ci(pd.DataFrame(xr), B) if xr else "-"
                    L.append(f"| {w} | {lab} | {mlab} | " + " | ".join(fmtrow(vals, fm)) + f" | {ex} |")
        L.append("")
    L += ["Every design: prompt tokens per call (drone calls; coordinators: their calls), idle share, and the duplicate "
          "and stale shares of the site assignments it makes (own choices for the decentralized designs, orders for the "
          "coordinators, both for the router); mean over worlds, models and seeds. Exponent: slope of log prompt tokens per call on log N "
          "(mean over series, 95% cluster-bootstrap interval).", "",
          "| design | measure | " + " | ".join(f"{n}" for n in SIZES_R) + " | exponent in N |", "|---|---|" + "---|" * (len(SIZES_R) + 1)]
    for d in R_DESIGNS:
        if d not in set(R.design):
            continue
        col = "in_coord" if d in ("hierarchy",) else ("in_group" if d == "hierarchy2" else "in_drone")
        Rd = R[R.design == d].copy()
        if d == "router-v2":
            Rd["tok"] = Rd.in_drone.where(np.isfinite(Rd.in_drone), Rd.in_coord)
            col = "tok"
        ex = exponent(Rd.assign(env="rescue"), d, col)
        kind = "all" if d == "router-v2" else ("ord" if d in ("hierarchy", "hierarchy2") else "own")
        for lab, c, fm in (("prompt tokens per call", col, "{:.0f}"), ("idle share", "idle", "{:.3f}"),
                           ("duplicate share", f"dup_{kind}", "{:.3f}"), ("stale share", f"stale_{kind}", "{:.3f}"),
                           ("to another district (share; exploratory)", f"far_{kind}", "{:.3f}")):
            vals = [Rd[Rd.n == n][c].mean() if len(Rd[Rd.n == n]) else np.nan for n in SIZES_R]
            L.append(f"| {DLABEL[d]} | {lab} | " + " | ".join(fmtrow(vals, fm)) + f" | {slope_ci(ex, B) if lab.startswith('prompt') and len(ex) else ''} |")
    L.append("")
    if len(cl):
        C = cl[(cl.design == "hierarchy") & (cl.agent == -1) & np.isfinite(cl.prompt)]
        if len(C):
            bins = [0, 2000, 4000, 8000, 16000, 32000, 10 ** 9]
            C = C.assign(bin=pd.cut(C.prompt, bins, right=False))
            L += ["Order quality of the coordinator's calls by prompt length (all worlds, sizes, models and seeds; P5 is the "
                  "within-coordinator regression):", "", "| prompt tokens | calls | order quality | no valid order | duplicate | stale |",
                  "|---|---|---|---|---|---|"]
            for b, g in C.groupby("bin", observed=True):
                tot = g.ready.sum()
                L.append(f"| {int(b.left)}-{int(b.right) if b.right < 10 ** 8 else 'more'} | {len(g)} | {g.quality.mean():.3f} | "
                         f"{g.missing.sum() / tot:.3f} | {g.dup.sum() / tot:.3f} | {g.stale.sum() / tot:.3f} |")
            L.append("")
            L += ["By model (coordinator calls): order quality and truncated replies by team size.", "",
                  "| model | measure | " + " | ".join(f"{n}" for n in SIZES_R) + " |", "|---|---|" + "---|" * len(SIZES_R)]
            for m in MODELS:
                Cm = C[C.model == m]
                if not len(Cm):
                    continue
                L.append(f"| {MLABEL[m]} | order quality | " + " | ".join(fmtrow([Cm[Cm.n == n].quality.mean() for n in SIZES_R])) + " |")
                L.append(f"| {MLABEL[m]} | truncated replies | " + " | ".join(fmtrow([Cm[Cm.n == n].trunc.mean() for n in SIZES_R])) + " |")
                L.append(f"| {MLABEL[m]} | output tokens per call | " + " | ".join(fmtrow([Cm[Cm.n == n].out.mean() for n in SIZES_R], "{:.0f}")) + " |")
            L.append("")
    return L


def call_exponent(cl: pd.DataFrame, design: str, agents: str, value: str, agg: str = "mean") -> pd.DataFrame:
    """Per series: slope of log(value per episode) on log N for coordinator calls (agents 'top' = -1, 'groups' <= -2)."""
    C = cl[(cl.design == design)]
    C = C[C.agent == -1] if agents == "top" else C[C.agent <= -2]
    E = C.groupby(["world", "model", "seed", "n"])[value].agg(agg).reset_index()
    rows = []
    for (w, m, s), g in E.groupby(["world", "model", "seed"]):
        g = g[np.isfinite(g[value]) & (g[value] > 0)]
        if g.n.nunique() >= 3:
            rows.append({"world": w, "model": m, "seed": s,
                         "value": float(np.polyfit(np.log(g.n.to_numpy(float)), np.log(g[value].to_numpy(float)), 1)[0])})
    return pd.DataFrame(rows, columns=["world", "model", "seed", "value"])


def mechanism_predictions(df: pd.DataFrame, cl: pd.DataFrame, B: int) -> list:
    R = df[df.env == "rescue"]
    if not len(R) or not len(cl):
        return []
    L = ["### Descriptive mechanism predictions (M1-M5) and outcomes", ""]
    out = []

    def ci(d):
        return mean_ci(d, B) if len(d) else (np.nan, np.nan, np.nan)

    e = ci(call_exponent(cl, "hierarchy", "top", "prompt"))
    o = ci(call_exponent(cl, "hierarchy", "top", "out"))
    g = ci(call_exponent(cl, "hierarchy2", "groups", "prompt", "max"))
    out.append(f"M1: the coordinator's prompt tokens per call grow with an exponent of at least 0.7: {e[0]:+.2f} "
               f"[{e[1]:+.2f}, {e[2]:+.2f}] ({'held' if e[1] >= 0.7 else 'did not hold'}); its output tokens per call "
               f"grow: {o[0]:+.2f} [{o[1]:+.2f}, {o[2]:+.2f}] ({'held' if o[1] > 0 else 'did not hold'}); the largest prompt "
               f"of the two-level coordinator's group coordinators grows with an exponent below 0.4: {g[0]:+.2f} "
               f"[{g[1]:+.2f}, {g[2]:+.2f}] ({'held' if g[2] < 0.4 else 'did not hold'}).")
    C = cl[(cl.design == "hierarchy") & (cl.agent == -1)].copy()
    C["bad"] = 1 - C.quality
    E = C.groupby(["world", "model", "seed", "n"]).bad.mean().reset_index()
    ser = []
    for (w, m, sd), gg in E.groupby(["world", "model", "seed"]):
        if gg.n.nunique() >= 3:
            ser.append({"world": w, "model": m, "seed": sd, "value": float(np.polyfit(x_of(gg.n), gg.bad, 1)[0])})
    ser = pd.DataFrame(ser, columns=["world", "model", "seed", "value"])
    a = ci(ser)
    ws = {w: ci(ser[ser.world == w]) for w in ("simple", "complex")}
    held = a[1] > 0 and ws["complex"][0] > ws["simple"][0]
    out.append(f"M2: the coordinator's share of ordered drones without a valid, non-duplicate, non-stale order rises "
               f"with N, more in the complex world: slope per doubling {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}] (simple "
               f"{ws['simple'][0]:+.3f}, complex {ws['complex'][0]:+.3f}) ({'held' if held else 'did not hold'}).")
    parts = []
    for d, lim, op in (("solitary", 0.1, "<"), ("bee", 0.1, "<"), ("threshold2-v2", 0.1, "<"), ("roost-v1", 0.5, ">")):
        x = ci(exponent(df, d, "in_drone"))
        ok = x[2] < lim if op == "<" else x[1] > lim
        parts.append(f"{DLABEL[d]} {x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}] ({'held' if ok else 'did not hold'})")
    out.append("M3: prompt tokens per call stay flat (exponent below 0.1) for solitary, bee and threshold2 and grow "
               "with an exponent above 0.5 for the roost: " + "; ".join(parts) + ".")
    rows, ok = [], True
    for n in SIZES_R:
        Rn = R[R.n == n]
        c1, c2 = Rn[Rn.design == "hierarchy"].idle.mean(), Rn[Rn.design == "hierarchy2"].idle.mean()
        dec = Rn[Rn.design.isin(["solitary", "bee", "threshold2-v2", "roost-v1"])].groupby("design").idle.mean().max()
        ok = ok and c1 > dec and c2 > dec
        rows.append(f"{n} drones: coordinator {c1:.3f}, two-level {c2:.3f}, highest decentralized {dec:.3f}")
    out.append("M4: idle drone-ticks are a larger share for the coordinators than for the decentralized designs at every "
               "N: " + "; ".join(rows) + f" ({'held' if ok else 'did not hold'}).")
    T = cl[cl.design.isin(["hierarchy", "hierarchy2"])].groupby(["model", "n"]).trunc.mean()
    worst = T.max() if len(T) else np.nan
    out.append(f"M5: truncated coordinator replies below 5% of calls at every N for every model: highest share "
               f"{worst:.3f} ({', '.join(f'{MLABEL.get(m, m)} with {n} drones' for (m, n), v in T.items() if v == worst)}) "
               f"({'held' if worst < 0.05 else 'did not hold'}).")
    C5 = cl[(cl.design == "hierarchy") & (cl.agent == -1)]
    per = []
    for m in MODELS:
        Cm = C5[C5.model == m]
        if len(Cm) > 10:
            _, y, X = p5_design(Cm)
            b = ols_coef(y, X)[0]
            bs = boot(p5_design(Cm)[0], stat_p5(p5_design(Cm)[0]), B)
            lo, hi = np.percentile(bs, [2.5, 97.5]) if len(bs) else (np.nan, np.nan)
            per.append(f"{MLABEL[m]} {b:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    if per:
        out.append("Exploratory: P5 (order quality per doubling of the coordinator's prompt tokens, world fixed effects) "
                   "fitted separately for each model, 95% cluster-bootstrap intervals: " + "; ".join(per) + ".")
    F = cl[(cl.design == "hierarchy") & (cl.agent == -1)]
    if "far" in F and len(F):
        fs = [F[F.n == n].far.sum() / max(1, F[F.n == n].ready.sum()) for n in SIZES_R]
        out.append("Exploratory (amendment A2): share of the coordinator's ordered drones sent to another district, by "
                   "team size: " + ", ".join(f"{n} drones {v:.3f}" for n, v in zip(SIZES_R, fs)) + ".")
    return L + ["- " + x for x in out] + [""]


def replay_tables() -> list:
    if not REPLAY.exists():
        return ["### Mechanism re-analysis of the scaling study", "", "Not run.", ""]
    rp = json.loads(REPLAY.read_text())
    L = ["### Mechanism re-analysis of the scaling study (replayed from the call cache)", "",
         "The coordinator episodes of the scaling study (Gemini 2.5 Flash-Lite, seeds 0-2; RescueEnv rescue-clustered "
         "world in a fixed 35 x 35 area with the standard radio; NatureEnv nest-k7-static and forage-dense with the wide "
         "coordinator) were replayed from the call cache with instrumented subclasses that change no call. "
         f"Reproduced exactly: {len(rp['rescue'])} RescueEnv and {len(rp['nature'])} NatureEnv episodes; dropped (cache "
         f"miss or not reproduced): {len(rp['dropped'])}.", ""]
    if rp["rescue"]:
        L += ["RescueEnv (fixed area), per coordinator call: mean over calls and seeds.", "",
              "| drones | calls per episode | idle drones ordered per call | prompt tokens | output tokens | no valid order | duplicate | stale | order quality | truncated | idle share | rescued |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in SIZES_R:
            E = [e for e in rp["rescue"] if e["n"] == n]
            if not E:
                continue
            C = [c for e in E for c in e["calls"]]
            tot = sum(c[3] for c in C)
            q = [((c[3] - c[5] - c[6] - c[7]) / c[3]) for c in C if c[3] > 0]
            pt = [c[8] for c in C if c[8]]
            ot = [c[9] for c in C if c[9] is not None]
            tr = [c[10] in TRUNC for c in C]
            L.append(f"| {n} | {len(C) / len(E):.1f} | {tot / max(1, len(C)):.1f} | {np.mean(pt):.0f} | {np.mean(ot):.0f} | "
                     f"{sum(c[5] for c in C) / tot:.3f} | {sum(c[6] for c in C) / tot:.3f} | {sum(c[7] for c in C) / tot:.3f} | "
                     f"{np.mean(q):.3f} | {np.mean(tr):.3f} | {np.mean([e['idle'] for e in E]):.3f} | "
                     f"{np.mean([e['score'] for e in E]):.3f} |")
        C = [c for e in rp["rescue"] for c in e["calls"] if c[3] > 0 and c[8]]
        if len(C) > 5:
            y = np.array([(c[3] - c[5] - c[6] - c[7]) / c[3] for c in C])
            x = np.log2(np.array([c[8] for c in C], float))
            b, a = np.polyfit(x, y, 1)
            rho = stats.spearmanr(x, y)
            L += ["", f"Across these calls, order quality changed by {b:+.3f} per doubling of the coordinator's prompt "
                  f"tokens (least squares; {len(C)} calls; Spearman rho {rho.statistic:+.3f}, p = {pfmt(rho.pvalue)}).", ""]
    if rp["nature"]:
        L += ["NatureEnv, wide coordinator, per call (mean over calls and seeds): agents ordered, prompt and output tokens, "
              "unread orders (share of agents ordered), the same without the call that commits the colony (in nest-site "
              "selection the orders of that call have no effect, and the coordinator often leaves them out), agents told "
              "to stay at the nest or rest (share; unread orders default to it), truncated replies.", "",
              "| mission | N | calls per episode | agents ordered | prompt tokens | output tokens | unread (share) | unread, committing call excluded | stay or rest (share) | truncated | score |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for mission in ("nest-k7-static", "forage-dense"):
            for n in (10, 30, 50, 100, 200):
                E = [e for e in rp["nature"] if e["mission"] == mission and e["n"] == n]
                if not E:
                    continue
                lg = [x for e in E for x in e["log"]]
                lx = [x for e in E for x in e["log"] if not (e.get("how") == "coordinator" and mission.startswith("nest")
                                                             and x[0] + 1 == e.get("decision_round"))]
                co = [x for e in E for x in e["coord"]]
                tot = sum(x[1] for x in lg)
                sc = np.mean([e["score"] / (n if mission == "forage-dense" else 1) for e in E])
                L.append(f"| {mission} | {n} | {len(lg) / len(E):.1f} | {tot / max(1, len(lg)):.1f} | "
                         f"{np.mean([x[2] for x in co]):.0f} | {np.mean([x[3] for x in co]):.0f} | {sum(x[2] for x in lg) / max(1, tot):.3f} | "
                         f"{sum(x[2] for x in lx) / max(1, sum(x[1] for x in lx)):.3f} | "
                         f"{sum(x[3] for x in lg) / max(1, tot):.3f} | {np.mean([x[4] in TRUNC for x in co]):.3f} | {sc:.3f} |")
        L.append("")
    return L


RUN_LOGS = [("pilot", "experiments/nc/span_pilot.log"), ("main grid, Gemini 2.5 Flash-Lite", "experiments/nc/span_main_25.log"),
            ("router, Gemini 2.5 Flash-Lite", "experiments/nc/span_router_25.log"),
            ("main grid, Gemini 3.1 Flash-Lite", "experiments/nc/span_main_31.log"),
            ("main grid, Gemini 3.1 Flash-Lite, second process (smallest cells)", "experiments/nc/span_main_31b.log"),
            ("router, Gemini 3.1 Flash-Lite", "experiments/nc/span_router_31.log"),
            ("main grid, gpt-oss 20B, first process (interrupted)", "experiments/nc/span_main_oss.log"),
            ("main grid, gpt-oss 20B, restarted with more parallel episodes", "experiments/nc/span_main_oss2.log"),
            ("router, gpt-oss 20B", "experiments/nc/span_router_oss.log")]
# the first gpt-oss process was stopped before it printed its client totals: its spend is the cost of the gpt-oss calls
# it wrote to the call cache while it ran (from its start to the restart)
INTERRUPTED = {"experiments/nc/span_main_oss.log": ("or/openai/gpt-oss-20b", "2026-11-03 14:46:20", "2026-11-03 15:01:40")}


def run_spend() -> list:
    """(label, API spend of uncached calls, how measured) for every runner process of the study."""
    import datetime as dt
    out = []
    for lab, f in RUN_LOGS:
        p = Path(f)
        if not p.exists():
            continue
        m = re.search(r"llm (\{.*\})", p.read_text())
        if m:
            out.append((lab, float(json.loads(m.group(1)).get("api_cost_usd", 0.0)), "runner's client total"))
        elif f in INTERRUPTED:
            model, a, b = INTERRUPTED[f]
            t0 = dt.datetime.fromisoformat(a).replace(tzinfo=dt.timezone.utc).timestamp()
            t1 = dt.datetime.fromisoformat(b).replace(tzinfo=dt.timezone.utc).timestamp()
            c = 0.0
            for q in Path(".cache/llm").glob("*/*.json"):
                st = q.stat().st_mtime
                if t0 <= st < t1:
                    try:
                        r = json.loads(q.read_text())
                    except (OSError, json.JSONDecodeError):
                        continue
                    if r.get("model") == model:
                        c += float(r.get("cost_usd", 0.0))
            out.append((lab, c, f"cost of the {model} calls written to the call cache from {a} to {b} UTC"))
    return out


def cost_tables(df) -> list:
    if not len(df):
        return []
    L = ["### Calls, tokens and cost", "",
         "List-price cost recorded with the episodes (cached calls priced as if made) and the API spend of the uncached "
         "calls recorded with each episode. Calls first paid by the pilot or by the interrupted gpt-oss process count as "
         "cached in these episode records; the spend of every runner process, pilot included, follows below.", "",
         "| arm | model | episodes | calls | input tokens | output tokens | list-price cost ($) | API spend recorded with the episodes ($) | cached calls | mean wall time (s) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for (e, m), g in df.groupby(["env", "model"]):
        L.append(f"| {e} | {MLABEL.get(m, m)} | {len(g)} | {int(g.calls.sum()):,} | {int(g.in_tok.sum()):,} | {int(g.out_tok.sum()):,} | "
                 f"{g.list_cost.sum():.2f} | {g.api_cost.sum():.2f} | {int(g.cached.sum()):,} | {g.wall.mean():.0f} |")
    L.append(f"| all | all | {len(df)} | {int(df.calls.sum()):,} | {int(df.in_tok.sum()):,} | {int(df.out_tok.sum()):,} | "
             f"{df.list_cost.sum():.2f} | {df.api_cost.sum():.2f} | {int(df.cached.sum()):,} | {df.wall.mean():.0f} |")
    L.append("")
    R = df[df.env == "rescue"]
    if len(R):
        L += ["RescueEnv list-price cost per episode by design and team size (mean over worlds, models and seeds):", "",
              "| design | " + " | ".join(f"{n}" for n in SIZES_R) + " |", "|---|" + "---|" * len(SIZES_R)]
        for d in R_DESIGNS:
            if d in set(R.design):
                L.append(f"| {DLABEL[d]} | " + " | ".join(fmtrow(by_n(df, "rescue", None, d, "list_cost", SIZES_R), "{:.4f}")) + " |")
        L.append("")
    sp = run_spend()
    if sp:
        L += ["API spend by runner process (the runners' printed per-episode sums count episodes loaded from another "
              "process's files twice, so the client totals are used):", "", "| process | API spend ($) | measured as |",
              "|---|---|---|"]
        for lab, c, how in sp:
            L.append(f"| {lab} | {c:.2f} | {how} |")
        L.append(f"| total, pilot included | {sum(c for _, c, _ in sp):.2f} | |")
        L.append("")
    pf = df.groupby(["env", "design"]).apply(lambda g: 1000 * g.parse_fail.sum() / max(1, g.calls.sum()),
                                             include_groups=False)
    L += ["Parse failures per 1000 calls: " + "; ".join(f"{'RescueEnv' if e == 'rescue' else 'NatureEnv'} "
                                                        f"{DLABEL.get(k, k)} {v:.1f}" for (e, k), v in pf.items()) + ".", ""]
    return L


CACHED_NEST = {"solitary", "bee", "hierarchy-wide", "hierarchy2"}       # replayed from the scaling study (2.5 Flash-Lite)


def dry_cost(job, dry: dict) -> float:
    """Raw dry-run cost of one job: prompt characters / 4.3 tokens and 100 output tokens per call plus 8 per order, at
    the model's list price. Cells that replay earlier calls cost 0, the router 0.1 of its dry cost (its calls are those
    of the coordinator or the roost)."""
    from natureswarm.llm import PRICES_PER_M
    env, w, n, d, m, s = job
    v = dry.get(f"{env}|{w}|{n}|{d}")
    if v is None:
        return 0.0
    if env == "nature" and m == "gemini-2.5-flash-lite" and w == "nest-k7" and (d in CACHED_NEST or
                                                                               (d == "roost-v3" and n == 100)):
        return 0.0
    pi, po = PRICES_PER_M[m]
    c = (v["chars"] / 4.3 * pi + (v["calls"] * 100 + v["orders"] * 8) * po) / 1e6
    return 0.1 * c if d.startswith("router") else c


def budget(df: pd.DataFrame) -> dict:
    """The pre-registered projection: pilot spend / dry-run cost of the pilot cells (per model) scales the dry-run cost
    of every remaining cell; reduction steps until pilot spend + projection <= US$64."""
    sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    import nc_span_run as RUN
    p = DATA / "dry_run.json"
    if not p.exists() or not PILOT.exists():
        return {}
    dry = json.loads(p.read_text())
    pilot = set(RUN.pilot_jobs())
    key = {}
    for f in PILOT.glob("*/*/*/*/s*.json"):          # the pilot episodes (moved there after amendment A1)
        r = json.loads(f.read_text())
        key[(r["env"], r["world"], int(r["n"]), r["design"], r["model"], int(r["seed"]))] = (r.get("api") or {}).get("cost_usd", 0.0)
    spent = {m: sum(key.get(j, 0.0) for j in pilot if j[4] == m) for m in MODELS}
    raw = {m: sum(dry_cost(j, dry) for j in pilot if j[4] == m) for m in MODELS}
    ratio = {m: (spent[m] / raw[m] if raw[m] > 0 else 1.0) for m in MODELS}
    out = {"pilot_spend": sum(spent.values()), "pilot_by_model": spent, "ratio": ratio, "steps": []}
    for k in range(6):
        js = [j for j in RUN.budget_rule_jobs(k) if j not in pilot]
        proj = sum(dry_cost(j, dry) * ratio[j[4]] for j in js)
        out["steps"].append({"step": k, "episodes": len(RUN.budget_rule_jobs(k)), "projected_rest": proj,
                             "projected_total": out["pilot_spend"] + proj})
    ok = [x["step"] for x in out["steps"] if x["projected_total"] <= 64.0]
    out["chosen"] = ok[0] if ok else None
    return out


def deviations(df: pd.DataFrame = None) -> list:
    head = ["### Pilot, budget rule and deviations", ""]
    b = budget(df) if df is not None else {}
    if b:
        head += [f"Pilot (pre-registered, 42 episodes): API spend US${b['pilot_spend']:.2f} ("
                 + ", ".join(f"{MLABEL[m]} US${v:.2f}" for m, v in b["pilot_by_model"].items()) + "). Measured spend over "
                 "the rule-based dry run's projection for the same cells: "
                 + ", ".join(f"{MLABEL[m]} {v:.2f}" for m, v in b["ratio"].items()) + ". Projected total (pilot plus the "
                 "rest of the grid) by reduction step of the budget rule: "
                 + "; ".join(f"step {x['step']}: {x['episodes']} episodes, US${x['projected_total']:.1f}" for x in b["steps"])
                 + f". Applied: step {b['chosen']} (the first with a projected total of at most US$64).", ""]
    p = DATA / "DEVIATIONS.md"
    if not p.exists():
        return head + ["No other deviation from the pre-registration.", ""]
    return head + [p.read_text().strip(), ""]


def summary(df, cl, prim, B) -> str:
    parts = []
    sup = [i for i, _, _, r, a, b in prim if r is not None and a < 0.05 and b < 0.05]
    boot_only = [i for i, _, _, r, a, b in prim if r is not None and a < 0.05 and not b < 0.05]
    parts.append(f"Pre-registered primary predictions supported under both methods after Holm correction: "
                 f"{', '.join(sup) if sup else 'none'}; under the cluster bootstrap alone: "
                 f"{', '.join(boot_only) if boot_only else 'none'}.")
    est = {i: r for i, _, _, r, _, _ in prim if r is not None}
    if "P1" in est:
        r = est["P1"]
        parts.append(f"Per doubling of the team, the coordinator's score minus the per-cell best of bee, roost and "
                     f"threshold2 changed by {r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] (P1).")
    if "P2" in est:
        r = est["P2"]
        parts.append(f"That slope was {r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] steeper in the complex world than in "
                     f"the simple one (P2; negative means steeper).")
    if "P3" in est:
        r = est["P3"]
        parts.append(f"With 128 drones in the complex world the roost minus the coordinator was {r['est']:+.3f} "
                     f"[{r['lo']:+.3f}, {r['hi']:+.3f}] (P3).")
    if "P4" in est:
        r = est["P4"]
        parts.append(f"In nest-site selection the coordinator's advantage over the bee and the roost changed by "
                     f"{r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] from 7 to 28 cavities (P4).")
    if "P5" in est:
        r = est["P5"]
        parts.append(f"The coordinator's order quality changed by {r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] per "
                     f"doubling of its prompt tokens (P5).")
    if "P6" in est:
        r = est["P6"]
        parts.append(f"The two-level coordinator minus the coordinator changed by {r['est']:+.3f} [{r['lo']:+.3f}, "
                     f"{r['hi']:+.3f}] per doubling (P6).")
    R = df[df.env == "rescue"]
    for w in ("simple", "complex"):
        vals = {d: by_n(df, "rescue", w, d, "score", SIZES_R) for d in ("hierarchy", "hierarchy2", "roost-v1", "bee",
                                                                         "threshold2-v2", "solitary")}
        if all(np.isfinite(v[0]) and np.isfinite(v[-1]) for v in vals.values()):
            parts.append(f"In the {w} world the coordinator rescued {vals['hierarchy'][0]:.3f} with 8 drones and "
                         f"{vals['hierarchy'][-1]:.3f} with 128; the roost {vals['roost-v1'][0]:.3f} and "
                         f"{vals['roost-v1'][-1]:.3f}; threshold2 {vals['threshold2-v2'][0]:.3f} and "
                         f"{vals['threshold2-v2'][-1]:.3f}; the bee {vals['bee'][0]:.3f} and {vals['bee'][-1]:.3f}; the "
                         f"two-level coordinator {vals['hierarchy2'][0]:.3f} and {vals['hierarchy2'][-1]:.3f}; solitary "
                         f"drones {vals['solitary'][0]:.3f} and {vals['solitary'][-1]:.3f}.")
    s1 = series_slopes(df, "hierarchy", NATURE_RD)
    if len(s1) and s1.world.nunique() == 2:
        parts.append(f"P2 did not hold: per doubling, the coordinator lost ground to the best nature-inspired design at "
                     f"about the same rate in both worlds (simple {s1[s1.world == 'simple'].value.mean():+.3f}, complex "
                     f"{s1[s1.world == 'complex'].value.mean():+.3f}).")
    sl = {d: series_slopes(df, d, None) for d in ("solitary", "bee", "threshold2-v2", "roost-v1", "hierarchy", "hierarchy2")}
    if all(len(v) for v in sl.values()):
        parts.append("Score slopes per doubling, pooled over both worlds: " + ", ".join(
            f"{DLABEL[d]} {v.value.mean():+.3f}" for d, v in sl.items()) + ". Of the nature-inspired designs, those "
                     "that read bounded local information (bee, threshold2) and solitary drones stayed nearly flat; the "
                     "roost, whose records reach every drone through the base network, declined.")
    R128 = df[(df.env == "rescue") & (df.n == 128) & (df.design == "hierarchy")]
    R8 = df[(df.env == "rescue") & (df.n == 8) & (df.design == "hierarchy")]
    if len(R128) and len(R8):
        parts.append("The coordinator's fraction rescued (mean over both worlds) went from 8 to 128 drones: " + "; ".join(
            f"{MLABEL[m]} {R8[R8.model == m].score.mean():.3f} to {R128[R128.model == m].score.mean():.3f}"
            for m in MODELS if m in set(R128.model)) + ".")
    if len(cl):
        C = cl[(cl.design == "hierarchy") & (cl.agent == -1)]
        if len(C) and C.n.nunique() > 1:
            a, b = C[C.n == C.n.min()], C[C.n == C.n.max()]
            parts.append(f"The coordinator's prompt grew from {a.prompt.mean():.0f} tokens per call with {int(a.n.min())} "
                         f"drones to {b.prompt.mean():.0f} with {int(b.n.max())}, and its order quality from "
                         f"{a.quality.mean():.3f} to {b.quality.mean():.3f} (missing {b.missing.sum() / b.ready.sum():.3f}, "
                         f"duplicate {b.dup.sum() / b.ready.sum():.3f}, stale {b.stale.sum() / b.ready.sum():.3f} of the "
                         f"drones ordered at the largest size). The decline of order quality differed by model (see the "
                         f"mechanism section; P5's two-way interval, which also resamples models, includes zero).")
            if "far" in C:
                parts.append(f"Exploratory (added after the pilot): the share of the coordinator's ordered drones sent to "
                             f"another district rose from {C[C.n == 16].far.sum() / max(1, C[C.n == 16].ready.sum()):.3f} "
                             f"with 16 drones to {b.far.sum() / max(1, b.ready.sum()):.3f} with 128.")
    return " ".join(parts)


# ----------------------------------------------------------------------------- figure
def figure(df: pd.DataFrame, cl: pd.DataFrame, B: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6.2, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": 0.6})
    fig, axs = plt.subplots(2, 2, figsize=(180 / 25.4, 4.6))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.94, bottom=0.1, wspace=0.62, hspace=0.5)
    xs = np.arange(len(SIZES_R))
    # a: score by N, complex world
    ax = axs[0, 0]
    for d in ["solitary", "bee", "threshold2-v2", "roost-v1", "hierarchy2", "hierarchy"]:
        v = by_n(df, "rescue", "complex", d, "score", SIZES_R)
        if not np.isfinite(v).any():
            continue
        ax.plot(xs, v, marker="o", ms=3, lw=1.3 if d in ("hierarchy", "roost-v1") else 0.9, color=PAL[d],
                label=DLABEL[d], ls="--" if d == "hierarchy2" else "-")
    lo_a = np.nanmin([np.nanmin(by_n(df, "rescue", "complex", d, "score", SIZES_R)) for d in
                      ["solitary", "bee", "threshold2-v2", "roost-v1", "hierarchy2", "hierarchy"]])
    ax.set_ylim(bottom=lo_a - 0.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(n) for n in SIZES_R])
    ax.set_xlabel("drones (districts = drones / 8)")
    ax.set_ylabel("fraction rescued")
    ax.set_title("a  Complex world: score by team size", loc="left", fontweight="bold")
    ax.legend(loc="lower left", frameon=False, ncol=3, handlelength=1.4, columnspacing=0.6, fontsize=5.6)
    ax.grid(axis="y", color="#eeeeee", lw=0.5)
    # b: coordinator minus best nature-inspired design
    ax = axs[0, 1]
    for w, col, off in (("simple", "#7a7a7a", -0.08), ("complex", "#b5452f", 0.08)):
        m, lo, hi = [], [], []
        for n in SIZES_R:
            c = cells_best(df, "hierarchy", NATURE_RD, w, n)
            r = mean_ci(c, B) if len(c) else (np.nan, np.nan, np.nan)
            m.append(r[0]), lo.append(r[1]), hi.append(r[2])
        m, lo, hi = map(np.array, (m, lo, hi))
        ok = np.isfinite(m)
        if ok.any():
            ax.errorbar(xs[ok] + off, m[ok], yerr=[m[ok] - lo[ok], hi[ok] - m[ok]], fmt="o-", ms=3, lw=1.0,
                        elinewidth=0.8, color=col, label=WLABEL[w])
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(n) for n in SIZES_R])
    ax.set_xlabel("drones")
    ax.set_ylabel("coordinator minus best of\nbee, roost, threshold2")
    ax.set_title("b  Coordinator minus nature-inspired best", loc="left", fontweight="bold")
    ax.legend(loc="lower left", frameon=False)
    # c: prompt tokens and order quality
    ax = axs[1, 0]
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    if len(cl):
        C = cl[(cl.design == "hierarchy") & (cl.agent == -1)]
        for w, col in (("simple", "#7a7a7a"), ("complex", "#b5452f")):
            Cw = C[C.world == w]
            if not len(Cw):
                continue
            pt = [Cw[Cw.n == n].prompt.mean() for n in SIZES_R]
            q = [Cw[Cw.n == n].quality.mean() for n in SIZES_R]
            ax.plot(xs, pt, marker="s", ms=3, lw=0.9, color=col, ls="--")
            ax2.plot(xs, q, marker="o", ms=3, lw=1.2, color=col)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(n) for n in SIZES_R])
    ax.set_xlabel("drones")
    ax.set_ylabel("prompt tokens per call (dashed)")
    ax2.set_ylabel("order quality (solid)")
    ax2.set_ylim(0, 1.02)
    ax.set_title("c  Coordinator: context and orders", loc="left", fontweight="bold")
    ax.legend(handles=[Line2D([0], [0], color="#7a7a7a", lw=1, label="simple"),
                       Line2D([0], [0], color="#b5452f", lw=1, label="complex")], loc="center left", frameon=False)
    # d: NatureEnv k=7 vs 28
    ax = axs[1, 1]
    xn = np.arange(len(SIZES_N))
    for w, col, off, lab in (("nest-k7", "#2a78d6", -0.08, "7 cavities"), ("nest-k28", "#e0a100", 0.08, "28 cavities")):
        m, lo, hi = [], [], []
        for n in SIZES_N:
            c = cells(df, "hierarchy-wide", ["bee", "roost-v3"], "nature", world=w, n=n).drop(columns=["n"])
            r = mean_ci(c, B) if len(c) else (np.nan, np.nan, np.nan)
            m.append(r[0]), lo.append(r[1]), hi.append(r[2])
        m, lo, hi = map(np.array, (m, lo, hi))
        ok = np.isfinite(m)
        if ok.any():
            ax.errorbar(xn[ok] + off, m[ok], yerr=[m[ok] - lo[ok], hi[ok] - m[ok]], fmt="o-", ms=3, lw=1.0, elinewidth=0.8,
                        color=col, label=lab)
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xticks(xn)
    ax.set_xticklabels([str(n) for n in SIZES_N])
    ax.set_xlabel("scouts")
    ax.set_ylabel("coordinator minus\nmean of bee and roost")
    ax.set_title("d  Nest-site selection: 7 against 28 cavities", loc="left", fontweight="bold")
    ax.legend(loc="lower left", frameon=False)
    Path(FIG).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG + ".pdf")
    fig.savefig(FIG + ".png", dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def write_md(text: str):
    md = OUT_MD.read_text()
    if HEAD in md:
        i = md.index(HEAD)
        j = md.find("\n## ", i + len(HEAD))
        tail = md[j + 1:] if j >= 0 else ""
        md = md[:i].rstrip("\n") + "\n\n" + text.rstrip("\n") + "\n" + ("\n" + tail if tail else "")
    else:
        md = md.rstrip("\n") + "\n\n\n" + text.rstrip("\n") + "\n"
    OUT_MD.write_text(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--replay", action="store_true", help="replay the scaling study's coordinator episodes first")
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--no-fig", action="store_true")
    a = ap.parse_args()
    if a.replay:
        rp = replay()
        print(f"replayed {len(rp['rescue'])} RescueEnv and {len(rp['nature'])} NatureEnv episodes; dropped {rp['dropped']}")
    df, cl = load()
    print(df.groupby(["env", "model", "world"]).size().to_string())
    text = build(df, cl, a.boot)
    if a.no_md:
        print(text)
    else:
        write_md(text)
        print(f"wrote {OUT_MD}")
    if not a.no_fig:
        figure(df, cl, min(a.boot, 4000))
        print(f"wrote {FIG}.pdf/png")


if __name__ == "__main__":
    main()
