#!/usr/bin/env python3
"""Analysis of the reading-without-more-to-do study (registrations/prereg_read_padding.md).

Padded episodes (experiments/nc/read_padding/span: the span study's 8-drone raw-report coordinator whose prompt carries
a foreign-report or neutral padding block matched to the length of the same model's prompt at 32, 64 or 128 drones)
against the stored span episodes (experiments/nc/span: the unpadded 8-drone coordinator; the real coordinator and the
best of bee, roost and threshold2 at 8, 32, 64 and 128 drones) and check A (experiments/nc/strong_checks/span: the
Argon coordinator at 8 and 128 drones). Primary P1-P3 (Holm within each method) with the span study's statistics
(scripts/nc_span.py: load, test, boot, holm); secondary S1-S6 as registered.

Appends "## Reading without more to do: padding the coordinator's prompt (pre-registered)" at the end of
experiments/RESULTS_NC.md (re-read just before; append only; --replace-own replaces this script's own section only
when it is the last one).

  python3 scripts/nc_read_padding.py [--boot 10000] [--no-md] [--print]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import os
import tempfile
import warnings
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_read_padding_run as R  # noqa: E402
import nc_span as NS  # noqa: E402

HEAD = "## Reading without more to do: padding the coordinator's prompt (pre-registered)"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
PREREG = "paper_nc/notes/prereg_read_padding.md"
REG_COMMIT, REG_TIME = "c0da376", "2026-11-04 07:16:36 UTC"
RAW = "hierarchy"
NATURE = ["bee", "roost-v1", "threshold2-v2"]
CHEAP, ARGON = list(R.CHEAP), R.ARGON
LEVELS, KINDS = list(R.LEVELS), list(R.KINDS)
SIZES = [8, 32, 64, 128]
MLAB = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
        "or/openai/gpt-oss-20b": "gpt-oss 20B", ARGON: "Gemini 4 Argon"}
KLAB = {"foreign": "foreign reports", "neutral": "neutral text", "none": "unpadded", "real": "real team"}
TRUNC = ("MAX_TOKENS", "length")
warnings.filterwarnings("ignore")


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def pfmt(p):
    return "-" if p is None or not np.isfinite(p) else (f"{p:.4f}" if p >= 0.0001 else "<0.0001")


def civ(m, lo, hi, f=s3):
    return f"{f(m)} [{f(lo)}, {f(hi)}]"


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


# ----------------------------------------------------------------------------- data
def source_files() -> list:
    """(path, relative path in the combined tree) of every episode the analysis reads."""
    out = []
    for p in sorted(R.SPAN_OUT.glob("rescue/*/*/pad-*/s*.json")):
        out.append((p, p.relative_to(R.SPAN_OUT)))
    for m in CHEAP:
        for w in R.WORLDS:
            for n in SIZES:
                for d in [RAW] + NATURE:
                    for s in R.SEEDS:
                        p = R.stored_path(m, w, n, s, d)
                        if p.exists():
                            out.append((p, p.relative_to(ROOT / "experiments/nc/span")))
    for w in R.WORLDS:
        for n in (8, 128):
            for s in R.SEEDS:
                p = R.stored_path(ARGON, w, n, s)
                if p.exists():
                    out.append((p, p.relative_to(ROOT / "experiments/nc/strong_checks/span")))
    return out


def extras(p: Path) -> dict:
    """Per episode, from its JSON: coordinator latency, truncation and output tokens per call, and the padding log."""
    r = json.loads(p.read_text())
    C = [c for c in r.get("calls") or [] if c[2] == -1]
    pad = (r["result"].get("span") or {}).get("padding") or {}
    rows = pad.get("rows") or []
    return {"lat": float(np.mean([c[7] for c in C])) if C else np.nan,
            "trunc": float(np.mean([c[5] in TRUNC for c in C])) if C else np.nan,
            "n_coord": len(C), "pad_chars": float(np.mean([x[1] for x in rows])) if rows else 0.0,
            "pad_districts": float(np.mean([x[2] for x in rows])) if rows else 0.0,
            "foreign_orders": float(np.mean([x[3] for x in rows])) if rows else np.nan,
            "target_chars": pad.get("target_chars", 0),
            "api": (r.get("api") or {}).get("cost_usd", 0.0)}


def load() -> tuple:
    """(E: one row per episode with kind and level, cl: one row per coordinator call)."""
    files = source_files()
    tmp = Path(tempfile.mkdtemp(prefix="read_padding_"))
    for p, rel in files:
        q = tmp / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(p, q)
    keep = NS.DATA
    NS.DATA = tmp
    try:
        df, cl = NS.load()
    finally:
        NS.DATA = keep
    df = df[df.env == "rescue"].copy()
    kind, level = [], []
    for d, n in zip(df.design, df.n):
        if d.startswith("pad-"):
            k, L = d.split("-")[1], int(d.split("-")[2])
        elif d == RAW:
            k, L = ("none", 8) if n == 8 else ("real", int(n))
        else:
            k, L = "nature", int(n)
        kind.append(k)
        level.append(L)
    df["kind"], df["level"] = kind, level
    key = ["world", "n", "design", "model", "seed"]
    if len(cl):
        cl = cl[cl.agent == -1].copy()
        cl["nvalid"] = cl.missing / cl.ready
        cl["dupr"] = cl.dup / cl.ready
        cl["staler"] = cl.stale / cl.ready
        comp = cl.groupby(key)[["nvalid", "dupr", "staler"]].mean().reset_index()
        df = df.merge(comp, on=key, how="left")
    ex = []
    by = {(str(rel.parts[1]), str(rel.parts[2]), str(rel.parts[3]), str(rel.parts[4])): p for p, rel in files}
    for _, r in df.iterrows():
        if r.design == RAW or r.design.startswith("pad-"):
            cell = f"{r.world}-{r.n}"
            p = by[(r.model.replace("/", "_"), cell, r.design, f"s{r.seed}.json")]
            ex.append(extras(p))
        else:
            ex.append({})
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(ex)], axis=1)
    df["tok"] = df.in_coord
    df["x"] = np.log2(df.tok.where(df.tok > 0))
    return df, cl


# ----------------------------------------------------------------------------- series and cells
def _slope(x, y):
    return float(np.polyfit(np.asarray(x, float), np.asarray(y, float), 1)[0])


def pad_series(E: pd.DataFrame, kind: str, value: str = "score", models=None) -> pd.DataFrame:
    """Per series (model, world, seed): the slope of value on x over the unpadded episode and the three padded levels
    (the inexpensive models unless models is given)."""
    models = CHEAP if models is None else models
    out = []
    for (m, w, s), g in E[E.kind.isin(["none", kind])].groupby(["model", "world", "seed"]):
        if m not in models:
            continue
        g = g[(g.kind == "none") | (g.kind == kind)]
        if len(g) < 4 or g[[value, "x"]].isna().any().any():
            continue
        out.append({"world": w, "model": m, "seed": s, "value": _slope(g.x, g[value])})
    return pd.DataFrame(out, columns=["world", "model", "seed", "value"])


def best(E: pd.DataFrame) -> pd.DataFrame:
    D = E[E.kind == "nature"]
    W = D.pivot_table(index=["model", "world", "seed", "n"], columns="design", values="score", aggfunc="mean")
    W = W[[d for d in NATURE if d in W]].dropna()
    return W.max(axis=1).rename("best").reset_index() if len(W.columns) == 3 else pd.DataFrame(
        columns=["model", "world", "seed", "n", "best"])


def real_series(E: pd.DataFrame, value: str = "score", gap: bool = True) -> pd.DataFrame:
    """Per series (model, world, seed) of the stored span episodes: the slope of (raw coordinator - per-cell best of bee,
    roost and threshold2) or of the raw coordinator alone on log2 of its prompt tokens per call, N = 8, 32, 64, 128."""
    C = E[(E.design == RAW) & E.model.isin(CHEAP) & E.n.isin(SIZES)]
    if gap:
        C = C.merge(best(E), on=["model", "world", "seed", "n"])
        C = C.assign(y=C[value] - C.best)
    else:
        C = C.assign(y=C[value])
    out = []
    for (m, w, s), g in C.groupby(["model", "world", "seed"]):
        if len(g) < 4:
            continue
        out.append({"world": w, "model": m, "seed": s, "value": _slope(g.x, g.y)})
    return pd.DataFrame(out, columns=["world", "model", "seed", "value"])


def pad_cells(E: pd.DataFrame, kind: str, level: int, value: str, minus: str = "none", models=None) -> pd.DataFrame:
    """Per cell (model, world, seed): value(kind, level) - value(minus at the same level, or unpadded); the inexpensive
    models unless models is given (Argon's cells enter only S6)."""
    models = CHEAP if models is None else models
    A = E[(E.kind == kind) & (E.level == level)].set_index(["model", "world", "seed"])[value]
    if minus == "none":
        B_ = E[E.kind == "none"].set_index(["model", "world", "seed"])[value]
    else:
        B_ = E[(E.kind == minus) & (E.level == level)].set_index(["model", "world", "seed"])[value]
    d = (A - B_).dropna().reset_index()
    d.columns = ["model", "world", "seed", "value"]
    d = d[d.model.isin(models)]
    return d[["world", "model", "seed", "value"]]


def diff_series(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    m = a.merge(b, on=["world", "model", "seed"], suffixes=("_a", "_b"))
    return pd.DataFrame({"world": m.world, "model": m.model, "seed": m.seed, "value": m.value_a - m.value_b})


# ----------------------------------------------------------------------------- tests
def test1(d: pd.DataFrame, alt: str, B: int) -> dict:
    if not len(d):
        return None
    return NS.test(d.reset_index(drop=True), alt, B)


def test2(d: pd.DataFrame, B: int) -> dict:
    """Two-sided: twice the smaller one-sided p of each method."""
    if not len(d):
        return None
    a = NS.test(d.reset_index(drop=True), "less", B)
    b = NS.test(d.reset_index(drop=True), "greater", B)
    return dict(a, p_a=min(1.0, 2 * min(a["p_a"], b["p_a"])), p_b=min(1.0, 2 * min(a["p_b"], b["p_b"])))


def verdict(ha, hb, est, alt):
    if ha is None or not np.isfinite(ha):
        return "-"
    right = est > 0 if alt == "greater" else est < 0
    if ha < 0.05 and hb < 0.05 and right:
        return "supported"
    return "bootstrap only" if (ha < 0.05 and right) else "not supported"


def share(num: pd.DataFrame, den: pd.DataFrame, B: int) -> tuple:
    """(mean num) / (mean den) over the matched series, with the 95% cluster-bootstrap interval (same resample)."""
    m = num.merge(den, on=["world", "model", "seed"], suffixes=("", "_den")).reset_index(drop=True)
    if not len(m):
        return (np.nan, np.nan, np.nan, np.nan, np.nan)
    v, dd = m.value.to_numpy(float), m.value_den.to_numpy(float)

    def stat(ix):
        if not len(ix) or dd[ix].mean() >= 0:
            return np.nan
        return float(v[ix].mean() / dd[ix].mean())
    est = stat(np.arange(len(m)))
    bs = NS.boot(m, stat, B)
    lo, hi = np.percentile(bs, [2.5, 97.5]) if len(bs) else (np.nan, np.nan)
    return est, float(lo), float(hi), float(v.mean()), float(dd.mean())


def mean_ci(d: pd.DataFrame, B: int) -> tuple:
    if not len(d):
        return (np.nan, np.nan, np.nan)
    return NS.mean_ci(d.reset_index(drop=True), B)


def primary(E: pd.DataFrame, B: int) -> list:
    out = [("P1", "foreign-report padding: slope of fraction rescued on log2 prompt tokens per call < 0", "18 series",
            "less", test1(pad_series(E, "foreign"), "less", B)),
           ("P2", "neutral padding: slope of fraction rescued on log2 prompt tokens per call < 0", "18 series",
            "less", test1(pad_series(E, "neutral"), "less", B)),
           ("P3", "128-drone length, foreign-report padding: order quality minus unpadded < 0", "18 cells",
            "less", test1(pad_cells(E, "foreign", 128, "quality"), "less", B))]
    ha = NS.holm([t[4]["p_a"] if t[4] else np.nan for t in out])
    hb = NS.holm([t[4]["p_b"] if t[4] else np.nan for t in out])
    return [dict(id=i, pred=p, units=u, alt=a, r=r, ha=x, hb=y,
                 verdict=verdict(x, y, r["est"], a) if r else "-") for (i, p, u, a, r), x, y in zip(out, ha, hb)]


def secondary(E: pd.DataFrame, B: int) -> list:
    S = []

    def add(i, pred, d, alt, two=False):
        r = test2(d, B) if two else test1(d, alt, B)
        S.append(dict(id=i, pred=pred, units=len(d), alt=alt, r=r, two=two))
    for w in R.WORLDS:
        add(f"S1-P1-{w}", f"P1 in the {w} world", pad_series(E, "foreign").query("world == @w"), "less")
        add(f"S1-P2-{w}", f"P2 in the {w} world", pad_series(E, "neutral").query("world == @w"), "less")
        add(f"S1-P3-{w}", f"P3 in the {w} world", pad_cells(E, "foreign", 128, "quality").query("world == @w"), "less")
    for m in CHEAP:
        add(f"S1-P1-{MLAB[m]}", f"P1 with {MLAB[m]}", pad_series(E, "foreign", models=[m]), "less")
        add(f"S1-P2-{MLAB[m]}", f"P2 with {MLAB[m]}", pad_series(E, "neutral", models=[m]), "less")
        add(f"S1-P3-{MLAB[m]}", f"P3 with {MLAB[m]}", pad_cells(E, "foreign", 128, "quality", models=[m]), "less")
    add("S1-P3-neutral", "128-drone length, neutral padding: order quality minus unpadded < 0",
        pad_cells(E, "neutral", 128, "quality"), "less")
    for k in KINDS:
        add(f"S2-quality-{k}", f"{KLAB[k]}: slope of order quality on log2 prompt tokens < 0",
            pad_series(E, k, "quality"), "less")
        add(f"S2-efficiency-{k}", f"{KLAB[k]}: slope of efficiency on log2 prompt tokens < 0", pad_series(E, k, "auc"),
            "less")
    add("S3-slope-score", "foreign minus neutral: slope of fraction rescued (two-sided)",
        diff_series(pad_series(E, "foreign"), pad_series(E, "neutral")), None, two=True)
    add("S3-slope-quality", "foreign minus neutral: slope of order quality (two-sided)",
        diff_series(pad_series(E, "foreign", "quality"), pad_series(E, "neutral", "quality")), None, two=True)
    for L in LEVELS:
        add(f"S3-{L}-score", f"foreign minus neutral at the {L}-drone length: fraction rescued (two-sided)",
            pad_cells(E, "foreign", L, "score", minus="neutral"), None, two=True)
        add(f"S3-{L}-quality", f"foreign minus neutral at the {L}-drone length: order quality (two-sided)",
            pad_cells(E, "foreign", L, "quality", minus="neutral"), None, two=True)
    return S


# ----------------------------------------------------------------------------- tables
def by_cell(E, model, world, kind, level, value):
    d = E[(E.kind == kind) & (E.level == level)]
    if model is not None:
        d = d[d.model == model]
    else:
        d = d[d.model.isin(CHEAP)]
    if world is not None:
        d = d[d.world == world]
    v = d[value].dropna()
    return float(v.mean()) if len(v) else np.nan


def score_tables(E, value: str, label: str) -> list:
    head = ["model", "world", "unpadded (8)"] + [f"foreign {L}" for L in LEVELS] + [f"neutral {L}" for L in LEVELS] \
        + [f"real team {L}" for L in LEVELS]
    rows = []
    for m in CHEAP + [None]:
        for w in R.WORLDS + [None]:
            r = [MLAB[m] if m else "all three", w or "both", f3(by_cell(E, m, w, "none", 8, value))]
            r += [f3(by_cell(E, m, w, k, L, value)) for k in KINDS for L in LEVELS]
            r += [f3(by_cell(E, m, w, "real", L, value)) for L in LEVELS]
            rows.append(r)
    return [f"{label} (mean over seeds; 'all three' averages the three models; 'real team' is the span study's "
            "coordinator with that many drones, for reference):", ""] + md_table(head, rows) + [""]


def component_table(E) -> list:
    head = ["model", "measure", "unpadded (8)"] + [f"foreign {L}" for L in LEVELS] + [f"neutral {L}" for L in LEVELS] \
        + [f"real team {L}" for L in LEVELS]
    rows = []
    for m in CHEAP + [None]:
        for v, lab in (("nvalid", "no valid order"), ("dupr", "duplicate"), ("staler", "stale"),
                       ("tok", "prompt tokens per call"), ("out_coord", "output tokens per call"),
                       ("lat", "latency per call (s)"), ("trunc", "truncated replies"),
                       ("foreign_orders", "orders for drones not its own, per call"), ("n_coord", "coordinator calls"),
                       ("idle", "idle share of drone-ticks")):
            fmt = (lambda x: "-" if not np.isfinite(x) else f"{x:,.0f}") if v in ("tok", "out_coord") else (
                (lambda x: "-" if not np.isfinite(x) else f"{x:.1f}") if v in ("lat", "n_coord") else f3)
            r = [MLAB[m] if m else "all three", lab, fmt(by_cell(E, m, None, "none", 8, v))]
            r += [fmt(by_cell(E, m, None, k, L, v)) for k in KINDS for L in LEVELS]
            r += [fmt(by_cell(E, m, None, "real", L, v)) for L in LEVELS]
            rows.append(r)
    return ["Order-quality components and mechanism, per coordinator call (mean over calls, then over worlds and seeds; "
            "shares of the drones ordered):", ""] + md_table(head, rows) + [""]


def target_table(E) -> list:
    tg = R.load_targets()
    head = ["model", "world", "type", "level", "target T(m, w, L)", "realised prompt tokens per call", "ratio",
            "block characters (target)", "foreign districts per block"]
    rows, bad = [], 0
    for m in CHEAP + [ARGON]:
        for w in R.WORLDS:
            for k in KINDS:
                for L in LEVELS:
                    d = E[(E.model == m) & (E.world == w) & (E.kind == k) & (E.level == L)]
                    if not len(d):
                        continue
                    T = tg[m][w][str(L)]["T"]
                    real = float(d.tok.mean())
                    bad += abs(real / T - 1) > 0.10
                    rows.append([MLAB[m], w, k, L, f"{T:,.0f}", f"{real:,.0f}", f"{real / T:.3f}",
                                 f"{d.pad_chars.mean():,.0f} ({int(d.target_chars.iloc[0]):,})",
                                 f"{d.pad_districts.mean():.1f}" if k == "foreign" else "-"])
    return rows, head, bad


def primary_rows(P):
    rows = []
    for t in P:
        r = t["r"]
        if r is None:
            rows.append([t["id"], t["pred"], t["units"]] + ["-"] * 9)
            continue
        fa = (f"{r['neg']} / {r['pos']}" if t["alt"] == "less" else f"{r['pos']} / {r['neg']}")
        rows.append([t["id"], t["pred"], t["units"], civ(r["est"], r["lo"], r["hi"]), f"[{s3(r['lo2'])}, {s3(r['hi2'])}]",
                     fa, pfmt(r["p_a"]), pfmt(t["ha"]),
                     f"{s3(r['lmm'])} ({f3(r['se'])}), {r['df']}" + (" (OLS)" if r.get("ols") else ""), pfmt(r["p_b"]),
                     pfmt(t["hb"]), t["verdict"]])
    return rows


def secondary_rows(S):
    rows = []
    for t in S:
        r = t["r"]
        if r is None:
            rows.append([t["id"], t["pred"], t["units"], "-", "-", "-", "-"])
            continue
        rows.append([t["id"], t["pred"], t["units"], civ(r["est"], r["lo"], r["hi"]), pfmt(r["p_a"]),
                     f"{s3(r['lmm'])} ({f3(r['se'])}), {r['df']}" + (" (OLS)" if r.get("ols") else ""), pfmt(r["p_b"])])
    return rows


def shares(E, B) -> dict:
    out = {}
    den = {"gap": real_series(E, "score", gap=True), "own": real_series(E, "score", gap=False),
           "quality": real_series(E, "quality", gap=False)}
    for k in KINDS:
        num = {"gap": pad_series(E, k), "own": pad_series(E, k), "quality": pad_series(E, k, "quality")}
        for c in ("gap", "own", "quality"):
            out[(k, c, "all")] = share(num[c], den[c], B)
            for m in CHEAP:
                out[(k, c, m)] = share(num[c][num[c].model == m], den[c][den[c].model == m], B)
    return out


def share_rows(SH, E, B):
    rows = []
    lab = {"gap": "fraction rescued, gap to the best decentralized design (S4 main)",
           "own": "fraction rescued, the coordinator alone", "quality": "order quality"}
    for c in ("gap", "own", "quality"):
        for m in [None] + CHEAP:
            key = m or "all"
            r = [lab[c], MLAB[m] if m else "all three"]
            for k in KINDS:
                est, lo, hi, nm, dm = SH[(k, c, key)]
                r += [s3(nm), civ(est, lo, hi, f3) if dm < 0 else "undefined (real slope not below 0)"]
            r.insert(2, s3(SH[("foreign", c, key)][4]))
            rows.append(r)
    return rows


def slope_rows(E, B):
    rows = []
    for m in [None] + CHEAP:
        ms = [m] if m else CHEAP
        r = [MLAB[m] if m else "all three"]
        for d in (pad_series(E, "foreign", models=ms), pad_series(E, "neutral", models=ms),
                  real_series(E, "score", True).query("model in @ms"), real_series(E, "score", False).query("model in @ms"),
                  pad_series(E, "foreign", "quality", models=ms), pad_series(E, "neutral", "quality", models=ms),
                  real_series(E, "quality", False).query("model in @ms")):
            r.append(civ(*mean_ci(d, B)))
        rows.append(r)
    return rows


def lat_slopes(E, B):
    rows = []
    E2 = E.assign(llat=np.log2(E.lat.where(E.lat > 0)))
    for k in KINDS:
        r = [KLAB[k]]
        for m in [None] + CHEAP:
            d = pad_series(E2, k, "llat", models=[m] if m else CHEAP)
            r.append(civ(*mean_ci(d, B)))
        rows.append(r)
    return rows


def argon(E, B) -> dict:
    A = E[E.model == ARGON]
    out = {"cells": [], "tests": []}
    if not len(A[A.kind.isin(KINDS)]):
        return out
    for w in R.WORLDS:
        for s in R.SEEDS:
            g = A[(A.world == w) & (A.seed == s)]
            row = {"world": w, "seed": s}
            for k, L in (("none", 8), ("real", 128), ("foreign", 128), ("neutral", 128)):
                x = g[(g.kind == k) & (g.level == L)]
                row[k] = (float(x.score.iloc[0]) if len(x) else np.nan, float(x.quality.iloc[0]) if len(x) else np.nan,
                          float(x.tok.iloc[0]) if len(x) else np.nan)
            out["cells"].append(row)

    def cells(a, b, i):
        d = [{"world": c["world"], "model": ARGON, "seed": c["seed"], "value": c[a][i] - c[b][i]} for c in out["cells"]
             if np.isfinite(c[a][i]) and np.isfinite(c[b][i])]
        return pd.DataFrame(d, columns=["world", "model", "seed", "value"])
    for a, b, lab in (("foreign", "none", "foreign padding (128 length) minus unpadded"),
                      ("neutral", "none", "neutral padding (128 length) minus unpadded"),
                      ("foreign", "neutral", "foreign minus neutral padding (128 length)"),
                      ("foreign", "real", "foreign padding (128 length) minus the real 128-drone coordinator"),
                      ("neutral", "real", "neutral padding (128 length) minus the real 128-drone coordinator"),
                      ("real", "none", "real 128-drone coordinator minus unpadded 8-drone (check A)")):
        for i, v in ((0, "fraction rescued"), (1, "order quality")):
            d = cells(a, b, i)
            if len(d) >= 2:
                out["tests"].append((lab, v, len(d), test2(d, B)))
    for k in KINDS:
        num = cells(k, "none", 0)
        den = cells("real", "none", 0)
        m = num.merge(den, on=["world", "model", "seed"], suffixes=("", "_d"))
        out[f"share_{k}"] = (float(m.value.mean() / m.value_d.mean()) if len(m) and m.value_d.mean() != 0 else np.nan,
                             float(m.value.mean()) if len(m) else np.nan, float(m.value_d.mean()) if len(m) else np.nan)
    return out


def spend() -> dict:
    rows = R.ledger_rows()
    tot = R.ledger_total()
    by = {}
    for r in rows:
        if r.get("row") in ("calibration", "episode", "failed_attempt"):
            k = (r.get("stage"), r.get("row"))
            by[k] = by.get(k, 0.0) + float(r.get("api_usd", 0.0))
    lst = sum(float(r.get("list_usd", 0.0)) for r in rows if r.get("row") == "episode")
    procs = [r for r in rows if r.get("row") == "process"]
    return {"total": tot, "by": by, "list": lst, "procs": procs,
            "episodes": sum(1 for r in rows if r.get("row") == "episode"),
            "failed": sum(1 for r in rows if r.get("row") == "failed_attempt")}


# ----------------------------------------------------------------------------- interpretation (section 9)
def interpret(P, SH) -> list:
    out = []
    for t, k in ((P[0], "foreign"), (P[1], "neutral")):
        est, lo, hi, _, _ = SH[(k, "gap", "all")]
        sup = t["verdict"] == "supported"
        if sup and np.isfinite(est) and est >= 0.5:
            v = (f"{KLAB[k]}: {t['id']} supported and the share is {f3(est)} [{f3(lo)}, {f3(hi)}] (at least 0.5): padding "
                 "reproduces most of the decline; by section 9, reading is the main limit.")
        elif sup:
            v = (f"{KLAB[k]}: {t['id']} supported and the share is {f3(est)} [{f3(lo)}, {f3(hi)}] (below 0.5): padding "
                 "reproduces part of the decline; by section 9, reading is part of the limit and the rest comes from the "
                 "larger coordination problem.")
        elif np.isfinite(hi) and hi < 0.25:
            v = (f"{KLAB[k]}: {t['id']} not supported ({t['verdict']}) and the upper 95% bound of the share is {f3(hi)} "
                 f"(share {f3(est)} [{f3(lo)}, {f3(hi)}]), below 0.25.")
        else:
            v = (f"{KLAB[k]}: {t['id']} not supported ({t['verdict']}); the share is {f3(est)} [{f3(lo)}, {f3(hi)}], its "
                 "upper bound 0.25 or more: by section 9 the test is inconclusive about the size of the effect.")
        out.append(v)
    none_both = all(t["verdict"] != "supported" for t in P[:2]) and all(
        np.isfinite(SH[(k, "gap", "all")][2]) and SH[(k, "gap", "all")][2] < 0.25 for k in KINDS)
    if none_both:
        out.append("Neither padding type is supported and both shares' upper bounds are below 0.25: by section 9, "
                   "reading more does not by itself make this coordinator fail; its decline with team size comes "
                   "mainly from the larger coordination problem.")
    return out


# ----------------------------------------------------------------------------- the section
def build(B: int) -> tuple:
    E, cl = load()
    P = primary(E, B)
    S = secondary(E, B)
    SH = shares(E, B)
    AR = argon(E, B)
    SP = spend()
    rep = json.loads(R.REPRO.read_text())
    chk = json.loads(R.CHECK.read_text())
    tg = R.load_targets()
    n_pad = int(E.kind.isin(KINDS).sum())
    n_pad_cheap = int((E.kind.isin(KINDS) & E.model.isin(CHEAP)).sum())
    L = [HEAD, ""]
    L += [(f"Pre-registered in {PREREG} (registration committed in {REG_COMMIT} at {REG_TIME}, before any episode of "
           "this study; amendments in its section 10). Code: rescueenv/read_padding.py (the padded coordinator and the "
           "padding blocks), scripts/nc_read_padding_run.py (runner, replays, targets, calibration, checks, budget rule), "
           "scripts/nc_read_padding.py (this analysis), tests/test_read_padding.py; episodes in "
           "experiments/nc/read_padding/span; inputs in experiments/nc/read_padding/inputs; spend ledger "
           "experiments/nc/read_padding/spend.jsonl."), ""]
    L += [("Question. In the span-of-control study the raw-report coordinator of the three inexpensive models fell "
           "behind the best decentralized design by 0.085 of fraction rescued per doubling of the team from 8 to 128 "
           "drones, while its prompt grew from about 1,000 to about 14,000 tokens per call. Team size changes the prompt "
           "length, the number of orders and the coordination problem together. Here the team stays at 8 drones (one "
           "district: the span study's 8-drone world, the same drones, the same 8 orders at most per call, the same menu "
           "of options, the same reply budget rule and parser) and only the prompt grows: a padding block brings the "
           "coordinator's prompt to the mean length of the same model's coordinator prompt with 32, 64 and 128 drones."),
          ""]
    L += ["### Padding construction and checks", ""]
    L += [("- Where: one block inserted after the coverage line (the end of the coordinator's reports) and before "
           "'Idle drones awaiting orders' (the start of the orders section); the system prompt is unchanged. Tests "
           "(rule-based policies and a scripted model through the real parser) show that padded and unpadded episodes "
           "are identical in score, every choice, every drone position and every call's number of options, default, "
           "reply budget and tick, and that removing the block gives back the unpadded prompt exactly."),
          ("- Foreign reports: 'Reports from other teams', with a header saying that the disaster region is larger, that "
           "other teams work in other districts from their own bases under their own coordinators, that this coordinator "
           "does not command them and cannot order them, and that their sites are beyond its drones' reach; then district "
           "blocks (burning areas, the drones there, the sites reported to that base, the coverage of its 16 areas) whose "
           "lines are the real coordinator prompts of the same model's stored 128-drone span episodes at the same tick "
           "(15 other districts of the same world and seed, then the districts of the other seeds and of the other world, "
           "renamed so that no district name or drone id repeats; the own district A1, every line naming it and drones "
           "0-7 left out); then 'End of the reports from other teams.'"),
          ("- Neutral text: 'Background document', labelled as not about the mission, with the opening chapters of Pride "
           "and Prejudice (Project Gutenberg eBook 1342, public domain), the same block at every call of a cell."),
          (f"- Replays: {sum(1 for r in rep['episodes'] if r['ok'])} of {len(rep['episodes'])} stored episodes reproduced "
           "exactly from the call cache with no new call (the 8-drone coordinator episodes through this study's class "
           "without padding, the unpadded cells of this study; the 128-drone episodes whose prompts give the foreign "
           "reports; three inexpensive models and Gemini 4 Argon, both worlds, seeds 0-2)."),
          (f"- Block check: every block of every cell at every even tick: "
           f"{'all within' if chk['all_ok'] else 'NOT all within'} 400 characters of the target (neutral within 7), with "
           "no own-district line, own drone id, option line or order line."),
          (f"- Calibration: 96 calls (US${sum(float(r.get('api_usd', 0)) for r in R.ledger_rows() if r.get('row') == 'calibration'):.3f}) "
           "measured characters per added prompt token: foreign "
           + ", ".join(f"{MLAB[m]} {tg['chars_per_token'][m]['foreign']['128']:.2f}" for m in CHEAP + [ARGON])
           + "; neutral " + ", ".join(f"{MLAB[m]} {tg['chars_per_token'][m]['neutral']['128']:.2f}" for m in CHEAP + [ARGON])
           + " (at the 128-drone length)."), ""]
    trows, thead, tbad = target_table(E)
    L += [f"Realised prompt length per call against the target (mean over seeds; {tbad} of {len(trows)} padded cells "
          "outside 10% of the target):", ""] + md_table(thead, trows) + [""]

    L += ["### Summary", ""]
    p1, p2, p3 = P
    sh_f, sh_n = SH[("foreign", "gap", "all")], SH[("neutral", "gap", "all")]
    real_gap = sh_f[4]
    sl = slope_rows(E, B)
    L += [(f"Episodes: {n_pad} padded ({n_pad_cheap} with the inexpensive models, {n_pad - n_pad_cheap} with Gemini 4 "
           f"Argon). P1 (foreign reports): {p1['verdict']}, slope {civ(p1['r']['est'], p1['r']['lo'], p1['r']['hi'])} "
           f"of fraction rescued per doubling of prompt tokens. P2 (neutral text): {p2['verdict']}, "
           f"{civ(p2['r']['est'], p2['r']['lo'], p2['r']['hi'])}. P3 (order quality at the 128-drone length, foreign "
           f"reports, minus unpadded): {p3['verdict']}, {civ(p3['r']['est'], p3['r']['lo'], p3['r']['hi'])}. The real "
           f"coordinator's gap to the best decentralized design changed by {s3(real_gap)} per doubling of its prompt "
           f"tokens over 8, 32, 64 and 128 drones; padding reproduces a share of {civ(sh_f[0], sh_f[1], sh_f[2], f3)} of "
           f"it with foreign reports and {civ(sh_n[0], sh_n[1], sh_n[2], f3)} with neutral text. Fraction rescued, mean "
           f"over the three models and both worlds: unpadded {f3(by_cell(E, None, None, 'none', 8, 'score'))}; foreign "
           + ", ".join(f"{L_} {f3(by_cell(E, None, None, 'foreign', L_, 'score'))}" for L_ in LEVELS) + "; neutral "
           + ", ".join(f"{L_} {f3(by_cell(E, None, None, 'neutral', L_, 'score'))}" for L_ in LEVELS)
           + "; the real coordinator with 32, 64 and 128 drones "
           + ", ".join(f3(by_cell(E, None, None, 'real', L_, 'score')) for L_ in LEVELS) + "."), ""]
    s1 = {t["id"]: t["r"] for t in S}
    per = []
    for m in CHEAP:
        a, b = s1.get(f"S1-P1-{MLAB[m]}"), s1.get(f"S1-P2-{MLAB[m]}")
        if a and b:
            per.append(f"{MLAB[m]} foreign {civ(a['est'], a['lo'], a['hi'])} (share {f3(SH[('foreign', 'gap', m)][0])}), "
                       f"neutral {civ(b['est'], b['lo'], b['hi'])} (share {f3(SH[('neutral', 'gap', m)][0])})")
    mech = []
    for v, lab, fmt in (("out_coord", "output tokens per call", "{:,.0f}"), ("lat", "latency per call (s)", "{:.1f}"),
                        ("dupr", "duplicate share", "{:.3f}"), ("staler", "stale share", "{:.3f}"),
                        ("quality", "order quality", "{:.3f}")):
        mech.append(f"{lab} {fmt.format(by_cell(E, None, None, 'none', 8, v))} unpadded, "
                    f"{fmt.format(by_cell(E, None, None, 'foreign', 128, v))} with foreign reports and "
                    f"{fmt.format(by_cell(E, None, None, 'neutral', 128, v))} with neutral text at the 128-drone length, "
                    f"{fmt.format(by_cell(E, None, None, 'real', 128, v))} for the real 128-drone coordinator")
    L += [("By model (slope of fraction rescued per doubling of prompt tokens, S1; share of the real gap decline, S4): "
           + "; ".join(per) + ". Mechanism (mean over the three models): " + "; ".join(mech) + "."), ""]
    L += ["Interpretation fixed in advance (section 9 of the pre-registration):", ""]
    L += [f"- {x}" for x in interpret(P, SH)]
    s3f = [t for t in S if t["id"] == "S3-slope-score"][0]
    if s3f["r"]:
        r = s3f["r"]
        fv = ("foreign reports hurt more than neutral text" if (r["p_a"] < 0.05 and r["p_b"] < 0.05 and r["est"] < 0)
              else "neutral text hurt more than foreign reports (unexpected)" if (r["p_a"] < 0.05 and r["p_b"] < 0.05)
              else "no detectable difference between foreign reports and neutral text")
        L += [f"- Foreign minus neutral (S3, slope of fraction rescued): {civ(r['est'], r['lo'], r['hi'])}, two-sided p "
              f"{pfmt(r['p_a'])} (bootstrap) and {pfmt(r['p_b'])} (mixed model): {fv}."]
    L += [""]

    L += ["### Pre-registered primary tests", ""]
    L += [("One-sided tests. (a) cluster bootstrap over world instances (seeds resampled within world type, models fixed; "
           f"{B} resamples). (b) mixed model with a random intercept for the world instance and fixed effects for model "
           "and a sum-coded world, t reference with the stated degrees of freedom. Holm within each method over P1-P3. "
           "Supported: both Holm-adjusted p values below 0.05. Two-way interval: models also resampled (sensitivity). "
           "Units: series slopes per doubling of prompt tokens per call (P1, P2; four points per series: unpadded and "
           "the 32-, 64- and 128-drone lengths) or cells (P3)."), ""]
    L += md_table(["test", "prediction", "units", "estimate [95% CI]", "two-way CI", "for / against", "p(a)",
                   "Holm p(a)", "mixed-model estimate (SE), df", "p(b)", "Holm p(b)", "verdict"], primary_rows(P)) + [""]
    L += ["### Fraction rescued and order quality by model, world, padding type and level", ""]
    L += score_tables(E, "score", "Fraction rescued")
    L += score_tables(E, "quality", "Order quality per coordinator call")
    L += score_tables(E, "auc", "Efficiency (mean rescued fraction over the 60 ticks)")
    L += component_table(E)
    L += ["### Pre-registered secondary tests", ""]
    L += ["S1-S3, no correction. One-sided unless marked two-sided (twice the smaller one-sided p of each method).", ""]
    L += md_table(["test", "prediction", "units", "estimate [95% CI]", "p(a)", "mixed-model estimate (SE), df", "p(b)"],
                  secondary_rows(S)) + [""]
    L += ["### Share of the real decline reproduced (S4)", ""]
    L += [("Slopes per doubling of prompt tokens per call, mean over series (model, world, seed) with 95% cluster-bootstrap "
           "intervals. Padded: the four points of each series (unpadded, 32, 64, 128). Real: the span study's coordinator "
           "with 8, 32, 64 and 128 drones on log2 of its own prompt tokens per call; 'gap' is the coordinator minus the "
           "per-cell best of bee, roost and threshold2 (the span study's P1 comparator; for a padded series the comparator "
           "is the 8-drone best, the same at every level, so its slope is the padded slope)."), ""]
    L += md_table(["model", "foreign: fraction rescued", "neutral: fraction rescued", "real: gap to the best",
                   "real: coordinator alone", "foreign: order quality", "neutral: order quality",
                   "real: order quality"], sl) + [""]
    L += [("Share = mean padded slope / mean real slope (same series; the interval recomputes both on each resample). "
           "1 means that padding reproduces the whole decline per doubling of read load, 0 none of it."), ""]
    L += md_table(["real series", "model", "real slope", "foreign slope", "foreign share [95% CI]", "neutral slope",
                   "neutral share [95% CI]"], share_rows(SH, E, B)) + [""]
    L += ["Latency: slope of log2 latency per call on log2 prompt tokens (per doubling of prompt tokens, mean over "
          "series):", ""]
    L += md_table(["padding", "all three"] + [MLAB[m] for m in CHEAP], lat_slopes(E, B)) + [""]
    if AR["cells"]:
        L += ["### Gemini 4 Argon at the 128-drone length (S6)", ""]
        rows = []
        for c in AR["cells"]:
            rows.append([c["world"], c["seed"]] + [f"{f3(c[k][0])} / {f3(c[k][1])} / "
                                                   + ("-" if not np.isfinite(c[k][2]) else f"{c[k][2]:,.0f}")
                                                   for k in ("none", "foreign", "neutral", "real")])
        L += ["Fraction rescued / order quality / prompt tokens per call, per cell:", ""]
        L += md_table(["world", "seed", "unpadded 8 drones (check A)", "foreign padding, 128 length",
                       "neutral padding, 128 length", "real 128 drones (check A)"], rows) + [""]
        rows = [[lab, v, n, civ(r["est"], r["lo"], r["hi"]), pfmt(r["p_a"]),
                 f"{s3(r['lmm'])} ({f3(r['se'])}), {r['df']}" + (" (OLS)" if r.get("ols") else ""), pfmt(r["p_b"])]
                for lab, v, n, r in AR["tests"]]
        L += ["Paired differences per cell (two-sided; bootstrap over seeds within world; linear model with a sum-coded "
              "world):", ""]
        L += md_table(["comparison", "measure", "cells", "estimate [95% CI]", "p(a)", "model estimate (SE), df", "p(b)"],
                      rows) + [""]
        for k in KINDS:
            sh, nm, dm = AR.get(f"share_{k}", (np.nan, np.nan, np.nan))
            L += [f"- Share of Argon's own decline (fraction rescued, padded minus unpadded over real 128 minus real 8, "
                  f"pooled over cells), {KLAB[k]}: {s3(nm)} / {s3(dm)} = {f3(sh)}."]
        L += [""]
    L += ["### Spend", ""]
    by = SP["by"]
    amend = [ln[4:] for ln in (ROOT / PREREG).read_text().splitlines() if ln.startswith("### A")]
    L += [(f"Ledger total (live API spend): US${SP['total']:.3f} of the US$40 cap: calibration "
           f"US${by.get(('calibration', 'calibration'), 0.0):.3f}; stage A (inexpensive models) "
           f"US${by.get(('A', 'episode'), 0.0):.3f}; stage B (Argon, foreign) US${by.get(('B', 'episode'), 0.0):.3f}; "
           f"stage C (Argon, neutral) US${by.get(('C', 'episode'), 0.0):.3f}; failed attempts "
           f"US${sum(v for (st, rw), v in by.items() if rw == 'failed_attempt'):.3f} ({SP['failed']} attempts). "
           f"{SP['episodes']} episodes in the ledger; list price of their calls US${SP['list']:.3f}.")]
    for r in SP["procs"]:
        L += [f"- process {r.get('proc')} (stage {r.get('stage')}): {r.get('episodes_run')} episodes, {r.get('failed')} "
              f"failed, client API spend US${float(r.get('client_api_usd', 0)):.3f}, {r.get('client_calls')} calls "
              f"({r.get('client_cache_hits')} from the cache)."]
    L += [""]
    L += ["### Amendments and deviations", ""]
    L += [f"Recorded in {PREREG}, section 10 (nothing in sections 1-9 was changed):", ""]
    L += [f"- {a}" for a in amend] + [""]
    return "\n".join(L) + "\n", {"E": E, "P": P, "S": S, "SH": SH, "AR": AR}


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
