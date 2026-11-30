#!/usr/bin/env python3
"""Analysis of the robustness checks (registrations/prereg_strong_checks.md).

Check A: the span study's coordinator with a strong model (episodes in experiments/nc/strong_checks/span) against the
span study's stored episodes on the same cells (experiments/nc/span). Primary A1-A3 (Holm within each method) with the
span study's statistics (scripts/nc_span.py: load, series_slopes, test, boot, mean_ci). Check B: regime R1 of the
evolution study with Gemini 3.1 Flash-Lite (experiments/nc/strong_checks/evo), B1-B3 with the evolution study's
statistics (scripts/nc_evo_regimes.py: one_sided, ci). Appends "## Robustness checks: a stronger coordinator and a second
model for evolution" to experiments/RESULTS_NC.md (re-read just before; append only; --replace-own replaces a section
this script appended earlier, which must be the last one) and draws paper_nc/figures/fig_strong_checks.pdf/png.

  python3 scripts/nc_strong_checks.py [--boot 10000] [--no-md] [--no-fig] [--replace-own] [--print]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_evo_regimes as AN  # noqa: E402
import nc_evo_regimes_run as ER  # noqa: E402
import nc_span as NS  # noqa: E402  (sets the working directory to the repository root)
import nc_strong_checks_run as S  # noqa: E402
from natureswarm.rescueenv import evo_regimes as E  # noqa: E402

HEAD = "## Robustness checks: a stronger coordinator and a second model for evolution"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
FIG = fig_out() / "fig_strong_checks"
STRONG, SECOND, FIRST = S.STRONG, S.SECOND, ER.MODEL
SLAB = "Gemini 4 Argon"
CHEAP = list(NS.MODELS)
MLAB = dict(NS.MLABEL, **{STRONG: SLAB})
DEC = ["bee", "roost-v1", "threshold2-v2"]
DLAB = {"bee": "bee", "roost-v1": "Mosaic", "threshold2-v2": "threshold2", "hierarchy": "coordinator",
        "hierarchy2": "two-level coordinator", "solitary": "solitary"}
SIZES = [8, 16, 32, 64, 128]
TRUNC = ("MAX_TOKENS", "length")
f3, s3, pfmt = AN.f3, AN.s3, AN.pfmt


def md_table(head, rows):
    return AN.md_table(head, rows)


def civ(m, lo, hi, sign=True):
    f = s3 if sign else f3
    return f"{f(m)} [{f(lo)}, {f(hi)}]"


# ----------------------------------------------------------------------------- check A: data
def load_a(span_dir: Path = None, strong_dir: Path = None):
    """(strong episodes, strong coordinator calls, span episodes, span calls) via scripts/nc_span.py load()."""
    keep = NS.DATA
    try:
        NS.DATA = strong_dir or S.A_OUT
        sdf, scl = NS.load()
        NS.DATA = span_dir or keep
        df, cl = NS.load()
    finally:
        NS.DATA = keep
    if len(sdf):
        sdf = sdf[(sdf.env == "rescue") & (sdf.model == STRONG)].copy()
        scl = scl[scl.model == STRONG].copy() if len(scl) else scl
    if len(df):
        df = df[(df.env == "rescue") & df.model.isin(CHEAP)].copy()
        cl = cl[cl.model.isin(CHEAP)].copy() if len(cl) else cl
    if len(sdf):                                   # list price of the strong model's tokens (the episode records
        sdf["list_price"] = [S.list_cost(STRONG, i, o) for i, o in zip(sdf.in_tok, sdf.out_tok)]   # OpenRouter's cost)
    if len(df):
        df["list_price"] = df.list_cost
    return sdf, scl, df, cl


def span_mean(df, design, w, n, s):
    """The span study's mean score of a design over its three models in a cell (None unless all three are stored)."""
    v = df[(df.design == design) & (df.world == w) & (df.n == n) & (df.seed == s)]
    return float(v.score.mean()) if v.model.nunique() == len(CHEAP) else None


def best_dec(df, w, n, s, model=None):
    """D: the highest of bee, Mosaic and threshold2, each averaged over the three models (or within one model)."""
    if model is None:
        vals = [span_mean(df, d, w, n, s) for d in DEC]
    else:
        vals = []
        for d in DEC:
            v = df[(df.design == d) & (df.world == w) & (df.n == n) & (df.seed == s) & (df.model == model)].score
            vals.append(float(v.iloc[0]) if len(v) else None)
    return None if any(v is None for v in vals) else max(vals)


def strong_score(sdf, w, n, s, design="hierarchy"):
    v = sdf[(sdf.design == design) & (sdf.world == w) & (sdf.n == n) & (sdf.seed == s)].score
    return float(v.iloc[0]) if len(v) else None


def cells_vs(sdf, df, n, other, design="hierarchy", world=None) -> pd.DataFrame:
    """Per cell (world, seed): strong coordinator minus `other` ('D', 'Dm:<model>', 'cheap' = the span coordinator's
    mean over models, or a span design's mean over models)."""
    rows = []
    for w in ("simple", "complex"):
        if world is not None and w != world:
            continue
        for s in sorted(sdf.seed.unique()) if len(sdf) else []:
            a = strong_score(sdf, w, n, s, design)
            if other == "D":
                b = best_dec(df, w, n, s)
            elif other.startswith("Dm:"):
                b = best_dec(df, w, n, s, other[3:])
            elif other == "cheap":
                b = span_mean(df, design, w, n, s)
            else:
                b = span_mean(df, other, w, n, s)
            if a is not None and b is not None:
                rows.append({"world": w, "model": STRONG, "seed": int(s), "value": a - b})
    return pd.DataFrame(rows, columns=["world", "model", "seed", "value"])


def series_vs(sdf, df, other, design="hierarchy") -> pd.DataFrame:
    """Per series (world, seed): slope on log2(N / 8) of strong coordinator minus `other` (as cells_vs)."""
    rows = []
    sizes = sorted(sdf.n.unique()) if len(sdf) else []
    for w in ("simple", "complex"):
        for s in sorted(sdf.seed.unique()) if len(sdf) else []:
            xs, ys = [], []
            for n in sizes:
                c = cells_vs(sdf[sdf.seed == s], df, n, other, design, world=w)
                if len(c):
                    xs.append(np.log2(n / 8.0))
                    ys.append(float(c.value.iloc[0]))
            if len(xs) >= 3:
                rows.append({"world": w, "model": STRONG, "seed": int(s), "value": float(np.polyfit(xs, ys, 1)[0])})
    return pd.DataFrame(rows, columns=["world", "model", "seed", "value"])


def check_a(B: int, sdf=None, scl=None, df=None, cl=None) -> dict:
    if sdf is None:
        sdf, scl, df, cl = load_a()
    out = {"sdf": sdf, "scl": scl, "df": df, "cl": cl}
    if not len(sdf):
        out["P"] = []
        return out
    s1 = NS.series_slopes(sdf, "hierarchy", None)
    c2 = cells_vs(sdf, df, 128, "D")
    c5 = scl[(scl.design == "hierarchy") & (scl.agent == -1)] if len(scl) else scl
    tests = [("A1", f"slope per doubling of the {SLAB} coordinator's fraction rescued < 0", "series",
              NS.test(s1, "less", B) if len(s1) >= 2 else None),
             ("A2", f"128 drones: {SLAB} coordinator minus the best of bee, Mosaic and threshold2 (span study) < 0",
              "cells", NS.test(c2, "less", B) if len(c2) >= 2 else None),
             ("A3", f"{SLAB} coordinator calls: slope of order quality on log2 prompt tokens < 0", "calls",
              NS.test(None, "less", B, kind="p5", calls=c5) if len(c5) > 10 else None)]
    pa = NS.holm([t[3]["p_a"] if t[3] else np.nan for t in tests])
    pb = NS.holm([t[3]["p_b"] if t[3] else np.nan for t in tests])
    P = []
    for (i, txt, unit, r), ha, hb in zip(tests, pa, pb):
        v = "-"
        if r is not None:
            v = "supported" if (ha < 0.05 and hb < 0.05) else ("bootstrap only" if ha < 0.05 else "not supported")
        P.append({"test": i, "text": txt, "unit": unit, "r": r, "holm_a": ha, "holm_b": hb, "verdict": v})
    out["P"] = P
    out["s1"], out["c2"] = s1, c2
    return out


# ----------------------------------------------------------------------------- check A: markdown
def a_tables(A: dict, B: int) -> list:
    sdf, df = A["sdf"], A["df"]
    L = []
    if not len(sdf):
        return ["No check-A episode is stored.", ""]
    sizes_s = sorted(sdf.n.unique())
    L += ["### Check A: fraction rescued by team size", "",
          f"Mean over seeds 0-2 (the span study's designs: mean over its three models as well) on the same cells. "
          f"Slope: mean over the three series (seeds) of the least-squares slope on log2(N / 8), per doubling, with the "
          f"95% cluster-bootstrap interval; the {SLAB} slope uses the sizes it ran ({', '.join(map(str, sizes_s))}).", ""]
    for w in ("simple", "complex"):
        L += [f"**{NS.WLABEL[w].capitalize()}**", "",
              "| design | model | " + " | ".join(f"{n} drones" for n in SIZES) + " | slope per doubling [95% CI] |",
              "|---|---|" + "---|" * (len(SIZES) + 1)]
        vals = []
        for n in SIZES:
            x = [strong_score(sdf, w, n, s) for s in (0, 1, 2)]
            x = [y for y in x if y is not None]
            vals.append(np.mean(x) if x else np.nan)
        s1 = A["s1"][A["s1"].world == w] if "s1" in A else pd.DataFrame()
        L.append(f"| coordinator | {SLAB} | " + " | ".join(NS.fmtrow(vals)) + f" | {NS.slope_ci(s1, B)} |")
        for d in ["hierarchy", "hierarchy2", "solitary", "bee", "threshold2-v2", "roost-v1"]:
            for m in ([None] + (CHEAP if d == "hierarchy" else [])):
                D = df[(df.design == d) & (df.world == w)]
                if m is not None:
                    D = D[D.model == m]
                vals = [D[D.n == n].score.mean() if len(D[D.n == n]) else np.nan for n in SIZES]
                ss = NS.series_slopes(D.assign(env="rescue"), d, None)
                L.append(f"| {DLAB[d]} | {MLAB[m] if m else 'mean of the three models'} | " + " | ".join(NS.fmtrow(vals))
                         + f" | {NS.slope_ci(ss, B)} |")
        L.append("")
    # differences by size
    L += ["### Check A: the strong coordinator against the span study's designs", "",
          "Mean paired difference over the cells (world, seed) with the 95% cluster-bootstrap interval (seeds resampled "
          "within world type). D = the highest of bee, Mosaic and threshold2 in the cell, each averaged over the span "
          "study's three models (the comparator of A2); 'span coordinator' = the coordinator's mean over the three "
          "models.", "",
          "| world | comparison | " + " | ".join(f"{n} drones" for n in sizes_s) + " |", "|---|---|" + "---|" * len(sizes_s)]
    comps = [("D", f"{SLAB} coordinator minus D"), ("threshold2-v2", f"{SLAB} coordinator minus threshold2"),
             ("roost-v1", f"{SLAB} coordinator minus Mosaic"), ("bee", f"{SLAB} coordinator minus bee"),
             ("cheap", f"{SLAB} coordinator minus span coordinator")]
    for w in (None, "simple", "complex"):
        for o, lab in comps:
            row = []
            for n in sizes_s:
                c = cells_vs(sdf, df, n, o, world=w)
                row.append(civ(*NS.mean_ci(c, B)) if len(c) else "-")
            L.append(f"| {'both' if w is None else w} | {lab} | " + " | ".join(row) + " |")
    L.append("")
    return L


def a_primary_md(A: dict) -> list:
    L = ["### Check A: pre-registered primary tests", "",
         "One-sided tests. (a) cluster bootstrap over world instances (seeds resampled within world type; 10000 "
         "resamples). (b) the span study's linear model (random intercept for the world instance where identifiable, "
         "else least squares; sum-coded world effect), t reference with 4 degrees of freedom. Holm within each method "
         "over A1-A3. Supported: both Holm-adjusted p values below 0.05.", "",
         "| test | prediction | units | estimate [95% CI] | for / against | p(a) | Holm p(a) | model estimate (SE), df | "
         "p(b) | Holm p(b) | verdict |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in A["P"]:
        r = t["r"]
        if r is None:
            L.append(f"| {t['test']} | {t['text']} | - | - | - | - | - | - | - | - | not run |")
            continue
        fa = "-" if r["pos"] is None else f"{r['neg']} / {r['pos']}"
        L.append(f"| {t['test']} | {t['text']} | {r['units']} {t['unit']} | {civ(r['est'], r['lo'], r['hi'])} | {fa} | "
                 f"{pfmt(r['p_a'])} | {pfmt(t['holm_a'])} | {s3(r['lmm'])} ({r['se']:.3f}){' OLS' if r['ols'] else ''}, "
                 f"{r['df']} | {pfmt(r['p_b'])} | {pfmt(t['holm_b'])} | {t['verdict']} |")
    L += ["", "'for / against': units with a difference in the predicted direction / against it (A1, A2; A3 has none).",
          ""]
    return L


def a_secondary_md(A: dict, B: int) -> list:
    sdf, df = A["sdf"], A["df"]
    if not len(sdf):
        return []
    L = ["### Check A: pre-registered secondary measures", "", "No correction. Intervals: 95% cluster bootstrap.", "",
         "| measure | comparison | units | estimate [95% CI] | one-sided p (direction) |", "|---|---|---|---|---|"]
    s2 = series_vs(sdf, df, "cheap")
    if len(s2):
        r = NS.test(s2, "greater", B)
        L.append(f"| SA2 | slope per doubling of {SLAB} coordinator minus span coordinator | {len(s2)} series | "
                 f"{civ(r['est'], r['lo'], r['hi'])} | {pfmt(r['p_a'])} (> 0: the strong model declines less) |")
    s3_ = series_vs(sdf, df, "D")
    if len(s3_):
        r = NS.test(s3_, "less", B)
        L.append(f"| SA3 | slope per doubling of {SLAB} coordinator minus D (the span study's P1) | {len(s3_)} series | "
                 f"{civ(r['est'], r['lo'], r['hi'])} | {pfmt(r['p_a'])} (< 0) |")
    for w in ("simple", "complex"):
        c = cells_vs(sdf, df, 128, "D", world=w)
        if len(c):
            m, lo, hi = NS.mean_ci(c, B)
            L.append(f"| SA5 | A2 in the {w} world | {len(c)} cells | {civ(m, lo, hi)} | - |")
    for m_ in CHEAP:
        c = cells_vs(sdf, df, 128, "Dm:" + m_)
        if len(c):
            r = NS.test(c, "less", B)
            L.append(f"| SA5 | A2 with D within {MLAB[m_]} | {len(c)} cells | {civ(r['est'], r['lo'], r['hi'])} | "
                     f"{pfmt(r['p_a'])} (< 0) |")
    ex = NS.exponent(sdf.assign(env="rescue"), "hierarchy", "in_coord")
    if len(ex):
        m, lo, hi = NS.mean_ci(ex, B)
        L.append(f"| MA1 | exponent in N of the {SLAB} coordinator's prompt tokens per call (predicted at least 0.7) | "
                 f"{len(ex)} series | {civ(m, lo, hi)} | {'held' if m >= 0.7 else 'did not hold'} |")
    L.append("")
    return L


def a_mechanism_md(A: dict, B: int) -> list:
    sdf, scl, df, cl = A["sdf"], A["scl"], A["df"], A["cl"]
    if not len(scl):
        return []
    sizes_s = sorted(sdf.n.unique())
    L = ["### Check A: what the coordinator reads and writes", "",
         "Per coordinator call with at least one idle drone (mean over calls, then over seeds; the span coordinator: "
         "then over its three models), as in the span study: idle drones ordered, prompt tokens, output tokens "
         "(visible and reasoning), the share of ordered drones with no valid order, duplicate and stale assignments, "
         "order quality, truncated replies, the share of orders sent to another district, latency per call; per "
         "episode the idle share. MA2: truncated replies below 5% of calls at every size.", "",
         "| world | coordinator | measure | " + " | ".join(f"{n}" for n in sizes_s) + " |",
         "|---|---|---|" + "---|" * len(sizes_s)]

    def per_episode(C):
        E_ = C.groupby(["world", "n", "model", "seed"]).agg(
            ready=("ready", "mean"), prompt=("prompt", "mean"), out=("out", "mean"), miss=("missing", "sum"),
            dup=("dup", "sum"), stale=("stale", "sum"), q=("quality", "mean"), trunc=("trunc", "mean"),
            tot=("ready", "sum"), far=("far", "sum")).reset_index()
        E_["miss_s"], E_["dup_s"], E_["stale_s"], E_["far_s"] = (E_.miss / E_.tot, E_.dup / E_.tot, E_.stale / E_.tot,
                                                                  E_.far / E_.tot)
        return E_.groupby(["world", "n", "model"]).mean(numeric_only=True).reset_index()

    meas = (("idle drones ordered per call", "ready", "{:.1f}"), ("prompt tokens per call", "prompt", "{:.0f}"),
            ("output tokens per call", "out", "{:.0f}"), ("no valid order (share)", "miss_s", "{:.3f}"),
            ("duplicate (share)", "dup_s", "{:.3f}"), ("stale (share)", "stale_s", "{:.3f}"),
            ("order quality", "q", "{:.3f}"), ("truncated replies", "trunc", "{:.3f}"),
            ("to another district (share)", "far_s", "{:.3f}"))
    for w in ("simple", "complex"):
        for lab, C in ((SLAB, scl[(scl.world == w) & (scl.design == "hierarchy") & (scl.agent == -1)]),
                       ("span (three models)", cl[(cl.world == w) & (cl.design == "hierarchy") & (cl.agent == -1)])):
            if not len(C):
                continue
            Ep = per_episode(C)
            for mlab, col, fm in meas:
                vals = [Ep[Ep.n == n][col].mean() if len(Ep[Ep.n == n]) else np.nan for n in sizes_s]
                L.append(f"| {w} | {lab} | {mlab} | " + " | ".join(NS.fmtrow(vals, fm)) + " |")
        for lab, D in ((SLAB, sdf[(sdf.world == w) & (sdf.design == "hierarchy")]),
                       ("span (three models)", df[(df.world == w) & (df.design == "hierarchy")])):
            vals = [D[D.n == n].idle.mean() if len(D[D.n == n]) else np.nan for n in sizes_s]
            L.append(f"| {w} | {lab} | idle share | " + " | ".join(NS.fmtrow(vals)) + " |")
    L.append("")
    # order quality by prompt length
    C = scl[(scl.design == "hierarchy") & (scl.agent == -1) & np.isfinite(scl.prompt)]
    Cs = cl[(cl.design == "hierarchy") & (cl.agent == -1) & np.isfinite(cl.prompt)] if len(cl) else cl
    bins = [0, 2000, 4000, 8000, 16000, 32000, 10 ** 9]
    L += ["Order quality of the coordinators' calls by prompt length (all worlds, sizes and seeds):", "",
          "| prompt tokens | calls, " + SLAB + " | order quality, " + SLAB + " | calls, span (three models) | "
          "order quality, span (three models) |", "|---|---|---|---|---|"]
    a = C.assign(bin=pd.cut(C.prompt, bins, right=False))
    b = Cs.assign(bin=pd.cut(Cs.prompt, bins, right=False)) if len(Cs) else None
    for bb in a.bin.cat.categories:
        ga = a[a.bin == bb]
        gb = b[b.bin == bb] if b is not None else pd.DataFrame()
        if not len(ga) and not len(gb):
            continue
        L.append(f"| {int(bb.left)}-{int(bb.right) if bb.right < 10 ** 8 else 'more'} | {len(ga)} | "
                 f"{f3(ga.quality.mean()) if len(ga) else '-'} | {len(gb)} | {f3(gb.quality.mean()) if len(gb) else '-'} |")
    L.append("")
    # P5 of the span study by model, as a reference for A3
    rows = []
    for m in CHEAP:
        cm = Cs[Cs.model == m]
        if len(cm) > 10:
            r = NS.test(None, "less", B, kind="p5", calls=cm)
            rows.append(f"{MLAB[m]} {civ(r['est'], r['lo'], r['hi'])}")
    if rows:
        L += ["For reference (span study, exploratory there): order quality per doubling of the coordinator's prompt "
              "tokens fitted for each model: " + "; ".join(rows) + ".", ""]
    return L


def a_cost_md(A: dict) -> list:
    sdf = A["sdf"]
    if not len(sdf):
        return []
    sizes_s = sorted(sdf.n.unique())
    calls_log = [json.loads(x) for x in S.CALL_LOG.read_text().splitlines()] if S.CALL_LOG.exists() else []
    calls_log = [r for r in calls_log if r["model"] == STRONG and not r["cached"]]
    L = ["### Check A: tokens, latency and cost", "",
         f"{SLAB} coordinator, mean per episode over worlds and seeds (list price US$2 / US$10 per million input / output "
         f"tokens; output includes reasoning; API spend = OpenRouter's reported cost of the uncached calls).", "",
         "| measure | " + " | ".join(f"{n} drones" for n in sizes_s) + " |", "|---|" + "---|" * len(sizes_s)]
    lat = {n: [] for n in sizes_s}
    for f in sorted(S.A_OUT.glob("rescue/*/*/hierarchy/s*.json")):
        r = json.loads(f.read_text())
        if r["model"] == STRONG:
            lat[int(r["n"])] += [c[7] for c in r["calls"] if not c[6]]
    D = sdf[sdf.design == "hierarchy"]
    for lab, col, fm in (("episodes", None, "{:.0f}"), ("calls", "calls", "{:.1f}"), ("input tokens", "in_tok", "{:.0f}"),
                         ("output tokens (visible and reasoning)", "out_tok", "{:.0f}"),
                         ("list-price cost (US$)", "list_price", "{:.3f}"), ("API spend (US$)", "api_cost", "{:.3f}"),
                         ("wall time (s)", "wall", "{:.0f}")):
        if col is None:
            vals = [float(len(D[D.n == n])) for n in sizes_s]
        else:
            vals = [D[D.n == n][col].mean() for n in sizes_s]
        L.append(f"| {lab} | " + " | ".join(NS.fmtrow(vals, fm)) + " |")
    L.append("| latency per call, median (s) | " + " | ".join(
        NS.fmtrow([np.median(lat[n]) if lat[n] else np.nan for n in sizes_s], "{:.1f}")) + " |")
    L.append("| latency per call, 90th percentile (s) | " + " | ".join(
        NS.fmtrow([np.percentile(lat[n], 90) if lat[n] else np.nan for n in sizes_s], "{:.1f}")) + " |")
    L.append("")
    if calls_log:
        cl_ = pd.DataFrame(calls_log)
        bins = [0, 2000, 4000, 8000, 16000, 10 ** 9]
        cl_["bin"] = pd.cut(cl_.prompt_tokens, bins, right=False)
        L += [f"Reasoning and visible output tokens per call by prompt length (call log of the uncached {SLAB} calls, "
              f"calibration excluded; {len(cl_)} calls; reasoning tokens in all: {int(cl_.reasoning_tokens.sum()):,}, "
              f"visible output: {int(cl_.output_tokens.sum()):,}, input: {int(cl_.prompt_tokens.sum()):,}):", "",
              "| prompt tokens | calls | reasoning tokens per call | visible output tokens per call | truncated | "
              "latency per call, mean (s) |", "|---|---|---|---|---|---|"]
        for bb, g in cl_.groupby("bin", observed=True):
            L.append(f"| {int(bb.left)}-{int(bb.right) if bb.right < 10 ** 8 else 'more'} | {len(g)} | "
                     f"{g.reasoning_tokens.mean():.0f} | {g.output_tokens.mean():.0f} | "
                     f"{sum(x in TRUNC for x in g.finish)} | {g.latency_s.mean():.1f} |")
        L.append("")
    tot = D[["calls", "in_tok", "out_tok", "list_price", "api_cost"]].sum()
    L += [f"Totals ({len(D)} episodes): {int(tot.calls):,} calls, {int(tot.in_tok):,} input tokens, "
          f"{int(tot.out_tok):,} output tokens, list price US${tot.list_price:.2f}, API spend US${tot.api_cost:.2f}. "
          f"The span study's coordinator (three cheap models) cost US$" +
          f"{A['df'][(A['df'].design == 'hierarchy') & A['df'].n.isin(sizes_s)].list_cost.mean():.4f} per episode on "
          "the same sizes (list price, mean).", ""]
    # list price and API spend per episode next to the span study's coordinator and threshold2 (same sizes)
    dfa = A["df"]
    L += ["List price and API spend per episode (US$; mean over worlds and seeds) of the coordinator with "
          f"{SLAB} and, on the same sizes, of the span study's coordinator and threshold2 with each of its models (API "
          "spend counts only uncached calls, so it is below the list price where an episode replayed cached calls).", "",
          "| design | model | measure | " + " | ".join(f"{n} drones" for n in sizes_s) + " |",
          "|---|---|---|" + "---|" * len(sizes_s)]
    L.append(f"| coordinator | {SLAB} | list price | " + " | ".join(
        NS.fmtrow([D[D.n == n].list_price.mean() for n in sizes_s], "{:.4f}")) + " |")
    L.append(f"| coordinator | {SLAB} | API spend | " + " | ".join(
        NS.fmtrow([D[D.n == n].api_cost.mean() for n in sizes_s], "{:.4f}")) + " |")
    for d in ("hierarchy", "threshold2-v2"):
        for m_ in CHEAP:
            x = dfa[(dfa.design == d) & (dfa.model == m_)]
            for lab, col in (("list price", "list_cost"), ("API spend", "api_cost")):
                L.append(f"| {DLAB[d]} | {MLAB[m_]} | {lab} | " + " | ".join(
                    NS.fmtrow([x[x.n == n][col].mean() if len(x[x.n == n]) else np.nan for n in sizes_s], "{:.4f}"))
                    + " |")
    L.append("")
    # exploratory (added after the results were seen): the comparison is asymmetric in model cost
    c_strong = D[D.n == 128].list_price.mean() if len(D[D.n == 128]) else np.nan
    rows = []
    for d in ("threshold2-v2", "roost-v1", "bee", "hierarchy"):
        x = dfa[(dfa.design == d) & (dfa.n == 128)]
        if len(x) and np.isfinite(c_strong):
            rp = np.mean([S.list_cost(STRONG, i, o) for i, o in zip(x.in_tok, x.out_tok)])
            rows.append(f"{DLAB[d]} US${x.list_cost.mean():.3f} with the span study's models, US${rp:.2f} re-priced "
                        f"({rp / c_strong:.1f} times the {SLAB} coordinator; {x.calls.mean():,.0f} calls)")
    if rows:
        L += [f"Exploratory (added after the results were seen): with 128 drones the {SLAB} coordinator cost "
              f"US${c_strong:.3f} per episode (list price). The span study's designs with 128 drones, list price per "
              f"episode with their own models and with their stored token counts re-priced at {SLAB}'s list price "
              "(mean over worlds, models and seeds; reasoning tokens as the cheap models produced them): "
              + "; ".join(rows) + ". The decentralized designs of this comparison ran on the cheap models only; "
              "running them on the strong model was not part of the check.", ""]
    return L


# ----------------------------------------------------------------------------- check B
def b_load(out: Path = None) -> dict:
    out = out or S.B_OUT
    H = {}
    for ln in S.B_LINES:
        hp = ER.history_path(SECOND, S.B_REGIME, ln, out)
        if hp.exists():
            H[ln] = json.loads(hp.read_text())
    H25 = {}
    for ln in E.LINES:
        hp = ER.history_path(FIRST, S.B_REGIME, ln)
        if hp.exists():
            H25[ln] = json.loads(hp.read_text())
    W = {ln: h[-1]["population"][0]["genome"] for ln, h in H.items() if len(h) == E.GENERATIONS}
    root = out / "episodes" / SECOND / S.B_REGIME
    sc, ef, cost = {}, {}, {}
    if root.exists():
        for kdir in sorted(root.iterdir()):
            for s in E.HELDOUT_SEEDS[S.B_REGIME]:
                p = kdir / f"s{s}.json"
                if p.exists():
                    rec = json.loads(p.read_text())
                    sc.setdefault(kdir.name, {})[s] = rec["result"]["score"]
                    ef.setdefault(kdir.name, {})[s] = rec["result"]["auc"]
                    cost.setdefault(kdir.name, {})[s] = rec["llm"]["cost_usd"]
    sc25 = {}
    root25 = ER.OUT / "episodes" / FIRST / S.B_REGIME
    for k in sc:
        for s in E.HELDOUT_SEEDS[S.B_REGIME]:
            p = root25 / k / f"s{s}.json"
            if p.exists():
                sc25.setdefault(k, {})[s] = json.loads(p.read_text())["result"]["score"]
    return {"H": H, "H25": H25, "W": W, "sc": sc, "ef": ef, "cost": cost, "sc25": sc25}


def per_seed(sc: dict, plus: list, minus: list) -> list:
    keys = set(plus) | set(minus)
    seeds = [s for s in E.HELDOUT_SEEDS[S.B_REGIME] if all(s in sc.get(k, {}) for k in keys)]
    return [float(np.mean([sc[k][s] for k in plus]) - np.mean([sc[k][s] for k in minus])) for s in seeds]


def final_genes(hists: dict) -> dict:
    pop = [p["genome"] for h in hists.values() for p in h[-1]["population"]]
    fam = Counter(E.family(g) for g in pop)
    mos = [E.relevant(g) for g in pop if E.family(g) == "mosaic"]
    thr = [E.relevant(g) for g in pop if E.family(g) == "threshold"]
    return {"n": len(pop), "families": fam, "mosaic": len(mos),
            "contact": sum(r["mos_relay"] == "contact" for r in mos), "fade": sum(r["mos_fade"] > 0 for r in mos),
            "verify": sum(r["mos_verify"] for r in mos), "status": sum(r["mos_status"] for r in mos),
            "coverage": sum(r["mos_coverage"] for r in mos), "pairing": sum(r["mos_pairing"] for r in mos),
            "threshold": len(thr), "local": sum(r["thr_local"] for r in thr), "areas": sum(r["thr_areas"] for r in thr),
            "adaptive": sum(r["thr_adaptive"] for r in thr)}


def check_b(B: int, out: Path = None) -> dict:
    d = b_load(out)
    H, W, sc = d["H"], d["W"], d["sc"]
    coord = E.key(E.NAMED["coordinator"])
    wk = [E.key(g) for _, g in sorted(W.items())]
    dec = [not E.is_central(g) for g in W.values()]
    d["B1"] = (sum(dec), len(dec), AN.verdict(sum(dec), len(dec)) if dec else "-")
    fg = final_genes({ln: h for ln, h in H.items() if len(h) == E.GENERATIONS}) if W else None
    d["final"] = fg
    if fg is None:
        d["B2"] = None
    elif fg["mosaic"] < 2:
        d["B2"] = (fg["contact"], fg["mosaic"], "not testable")
    else:
        d["B2"] = (fg["contact"], fg["mosaic"], "supported" if fg["contact"] > fg["mosaic"] / 2 else "not supported")
    v = per_seed(sc, wk, [coord]) if wk and coord in sc else []
    r = AN.one_sided(np.array(v), B) if v else None
    if r is not None:
        r["verdict"] = ("supported" if (r["p_a"] < 0.05 and r["p_b"] < 0.05) else
                        ("bootstrap only" if r["p_a"] < 0.05 else "not supported"))
    d["B3"] = r
    d["wk"] = wk
    return d


def b_md(Bd: dict, B: int) -> list:
    H, H25, W, sc, ef, cost, sc25 = Bd["H"], Bd["H25"], Bd["W"], Bd["sc"], Bd["ef"], Bd["cost"], Bd["sc25"]
    L = ["### Check B: evolution in R1 with Gemini 3.1 Flash-Lite", ""]
    if not H:
        return L + ["No check-B line is stored.", ""]
    L += ["Fitness: fraction rescued on the generation's training seed (one 64-drone world). Central share: genomes of "
          "the generation that are central (the start is 0.5). Composition: expressed families of the 10 genomes. "
          "Lines 2 and 3 have their own stratified start, mutations and training seeds; lines 0 and 1 are the evolution "
          "study's Gemini 2.5 Flash-Lite lines, for comparison.", "",
          "| model | line | generation | training seed | best genome | best fitness | mean fitness | central share | "
          "composition |", "|---|---|---|---|---|---|---|---|---|"]
    for model, hs in ((SECOND, H), (FIRST, H25)):
        for ln, h in sorted(hs.items()):
            for g in h:
                pop = g["population"]
                comp = Counter(E.FAMILY_LABEL[p["family"]] for p in pop)
                L.append(f"| {MLAB[model]} | {ln} | {g['generation']} | {', '.join(map(str, g['seeds']))} | "
                         f"{E.label(pop[0]['key'])} | {pop[0]['fitness']:.3f} | "
                         f"{np.mean([p['fitness'] for p in pop]):.3f} | {AN.share_central(g):.1f} | "
                         + "; ".join(f"{k} {v}" for k, v in comp.most_common()) + " |")
    L.append("")
    # winners
    L += ["Winners (best genome of the final generation) and their mechanisms:", "",
          "| model | line | winner | family | central | mechanisms | final fitness |", "|---|---|---|---|---|---|---|"]
    for model, hs in ((SECOND, H), (FIRST, H25)):
        for ln, h in sorted(hs.items()):
            if len(h) != E.GENERATIONS:
                L.append(f"| {MLAB[model]} | {ln} | (line stopped after {len(h)} generations) | - | - | - | - |")
                continue
            p = h[-1]["population"][0]
            g = p["genome"]
            mech = E.mechanisms(g)
            ms = "; ".join(f"{k} {('on' if v else 'off') if isinstance(v, bool) else v}" for k, v in mech.items()
                           if k not in ("central", "family")) or "-"
            L.append(f"| {MLAB[model]} | {ln} | {E.label(g)} | {E.FAMILY_LABEL[E.family(g)]} | "
                     f"{'yes' if E.is_central(g) else 'no'} | {ms} | {p['fitness']:.3f} |")
    L.append("")
    # final-generation genes
    L += ["Final generation (lines pooled; 10 genomes per line): families, and for the Mosaic and threshold genomes the "
          "number that carry each gene.", "",
          "| model | lines | families | Mosaic genomes | threshold genomes |", "|---|---|---|---|---|"]
    for model, hs in ((SECOND, {k: v for k, v in H.items() if len(v) == E.GENERATIONS}), (FIRST, H25)):
        if not hs:
            continue
        fg = final_genes(hs)
        fams = "; ".join(f"{E.FAMILY_LABEL[k]} {v}" for k, v in fg["families"].most_common())
        L.append(f"| {MLAB[model]} | {', '.join(map(str, sorted(hs)))} | {fams} | {fg['mosaic']}: contact "
                 f"{fg['contact']}, fade {fg['fade']}, verify {fg['verify']}, status {fg['status']}, coverage "
                 f"{fg['coverage']}, pairing {fg['pairing']} | {fg['threshold']}: local {fg['local']}, areas "
                 f"{fg['areas']}, adaptive {fg['adaptive']} |")
    L.append("")
    # central share by generation
    rows = []
    for model, hs in ((SECOND, H), (FIRST, H25)):
        if hs:
            gens = max(len(h) for h in hs.values())
            vals = [np.mean([AN.share_central(h[g]) for h in hs.values() if len(h) > g]) for g in range(gens)]
            rows.append(f"{MLAB[model]} " + ", ".join(f"{v:.2f}" for v in vals))
    L += ["Central share by generation (mean over lines): " + "; ".join(rows) + ".", ""]
    # held-out
    if sc:
        coord = E.key(E.NAMED["coordinator"])
        named_keys = {E.key(g): n for n, g in E.NAMED.items()}
        g0 = ER.winners(FIRST).get(S.B_EXTRA)
        k0 = E.key(g0) if g0 else None
        wk = Bd["wk"]
        means = {k: np.mean(list(v.values())) for k, v in sc.items()}
        order = sorted(sc, key=lambda k: -means[k])
        rank = {k: i + 1 for i, k in enumerate(order)}
        L += ["### Check B: held-out test in R1 with Gemini 3.1 Flash-Lite", "",
              "Mean over the R1 held-out seeds (200-204) with the 95% bootstrap interval; the Gemini 2.5 Flash-Lite "
              "column is the evolution study's held-out score of the same design on the same seeds (where it ran).", "",
              "| design | role | fraction rescued, Gemini 3.1 Flash-Lite [95% CI] (n) | rank | efficiency | US$ per "
              "episode (list price) | fraction rescued, Gemini 2.5 Flash-Lite |", "|---|---|---|---|---|---|---|"]
        for k in order:
            role = []
            if k in named_keys:
                role.append("named")
            role += [f"winner, line {ln}" for ln, g in sorted(W.items()) if E.key(g) == k]
            if k == k0:
                role.append("Gemini 2.5 Flash-Lite R1 line-0 winner")
            m, lo, hi = AN.ci(list(sc[k].values()), B)
            v25 = sc25.get(k)
            L.append(f"| {E.label(k)} | {', '.join(role) or '-'} | {f3(m)} [{f3(lo)}, {f3(hi)}] (n={len(sc[k])}) | "
                     f"{rank[k]} | {f3(np.mean(list(ef[k].values())))} | {np.mean(list(cost[k].values())):.4f} | "
                     f"{f3(np.mean(list(v25.values()))) if v25 else '-'} |")
        L.append("")
        # tests and secondary
        L += ["### Check B: pre-registered predictions", "",
              "| prediction | rule or test | outcome | verdict |", "|---|---|---|---|"]
        b1 = Bd["B1"]
        L.append(f"| B1 | every check-B line ends with a decentralized best genome | {b1[0]} of {b1[1]} | {b1[2]} |")
        b2 = Bd["B2"]
        if b2 is not None:
            L.append(f"| B2 | more than half of the final generation's Mosaic genomes carry contact relay | "
                     f"{b2[0]} of {b2[1]} | {b2[2]} |")
        r = Bd["B3"]
        if r is not None:
            L.append(f"| B3 | held-out: winner(s) minus the coordinator > 0 (per seed; (a) bootstrap, (b) t test, df "
                     f"{r['df']}) | {civ(r['est'], r['lo'], r['hi'])}, seeds for / against {r['pos']} / {r['neg']}, "
                     f"p(a) {pfmt(r['p_a'])}, t {r['t']:.2f}, p(b) {pfmt(r['p_b'])} | {r['verdict']} |")
        L.append("")
        L += ["Secondary (descriptive; per-seed differences, 95% bootstrap intervals):", "",
              "| measure | comparison | seeds | estimate [95% CI] |", "|---|---|---|---|"]
        named_in = [k for k in sc if k in named_keys]
        if wk and named_in:
            best_named = max(named_in, key=lambda k: means[k])
            for lab, other in ((f"the best named design ({E.label(best_named)})", best_named),
                               ("Mosaic", E.key(E.NAMED["mosaic"])), ("threshold2", E.key(E.NAMED["threshold2"])),
                               ("the coordinator, efficiency", None)):
                if other is None:
                    v = per_seed(ef, wk, [coord]) if coord in ef else []
                elif other in sc:
                    v = per_seed(sc, wk, [other])
                else:
                    v = []
                if v:
                    L.append(f"| SB2 | winner(s) minus {lab} | {len(v)} | {civ(*AN.ci(v, B))} |")
        mos = [k for k in sc if k.startswith("mosaic-")]
        con = [k for k in mos if "-con-" in k]
        net = [k for k in mos if "-net-" in k]
        if con and net:
            v = per_seed(sc, con, net)
            L.append(f"| SB4 | held-out Mosaic designs with contact relay ({len(con)}) minus network relay ({len(net)}) | "
                     f"{len(v)} | {civ(*AN.ci(v, B))} |")
        if k0 and k0 in sc:
            for lab, other in (("the coordinator", coord), ("Mosaic", E.key(E.NAMED["mosaic"]))):
                if other in sc:
                    v = per_seed(sc, [k0], [other])
                    L.append(f"| SB5 | the Gemini 2.5 Flash-Lite R1 line-0 winner ({k0}) minus {lab} | {len(v)} | "
                             f"{civ(*AN.ci(v, B))} |")
        L.append("")
    return L


# ----------------------------------------------------------------------------- spend
def spend_md() -> list:
    rows = S.ledger_rows()
    by = {}
    procs = []
    for r in rows:
        if r.get("row") in ("episode", "check"):
            chk = r.get("check", S._check_of(r))
            stage = r.get("stage") or ("episode" if chk == "A" else r.get("why", "").split("/")[0])
            if chk == "B":
                stage = "evolution" if str(r.get("why", "")).startswith("R1/") else r.get("why", "")
            k = (chk, stage, r.get("model", ""))
            v = by.setdefault(k, [0, 0.0, 0.0])
            v[0] += 1
            v[1] += float(r.get("api_usd", 0.0))
            v[2] += float(r.get("list_usd", 0.0) or 0.0)
        elif r.get("row") == "process":
            procs.append(r)
    L = ["### Spend", "", "Ledger: experiments/nc/strong_checks/spend.jsonl (one row per calibration call and per episode "
         "run; cached calls cost nothing).", "", "| check | stage | model | rows | API spend (US$) | list price (US$) |",
         "|---|---|---|---|---|---|"]
    for (c, st, m), v in sorted(by.items()):
        L.append(f"| {c} | {st} | {MLAB.get(m, m)} | {v[0]} | {v[1]:.3f} | {v[2]:.3f} |")
    tot_a = sum(v[1] for k, v in by.items() if k[0] == "A")
    tot_b = sum(v[1] for k, v in by.items() if k[0] == "B")
    lst = sum(v[2] for v in by.values())
    L.append(f"| total | | | {sum(v[0] for v in by.values())} | {tot_a + tot_b:.3f} | {lst:.3f} |")
    L += ["", f"Check A US${tot_a:.2f}, check B US${tot_b:.2f}; total US${tot_a + tot_b:.2f} of the US$40 cap.", ""]
    if procs:
        L += ["Runner processes (client totals): " + "; ".join(
            f"{p.get('proc')}: {p.get('episodes_run', 0)} episodes run, US${float(p.get('client_api_usd', 0.0)):.3f}"
            + (f", {int(p['client_reasoning_tokens']):,} reasoning tokens" if p.get("client_reasoning_tokens") else "")
            for p in procs) + ".", ""]
    return L


# ----------------------------------------------------------------------------- summary and build
def summary(A: dict, Bd: dict) -> list:
    out = []
    sdf, df = A["sdf"], A["df"]
    if len(sdf):
        P = {t["test"]: t for t in A["P"]}
        bits = []
        for w in ("simple", "complex"):
            ns = sorted(sdf.n.unique())
            s = [np.mean([x for x in (strong_score(sdf, w, n, k) for k in (0, 1, 2)) if x is not None]) for n in ns]
            c = [np.mean([x for x in (span_mean(df, "hierarchy", w, n, k) for k in (0, 1, 2)) if x is not None]) for n in ns]
            dd = [np.mean([x for x in (best_dec(df, w, n, k) for k in (0, 1, 2)) if x is not None]) for n in ns]
            bits.append(f"in the {w} world the {SLAB} coordinator rescued " + ", ".join(
                f"{v:.3f}" for v in s) + f" with {', '.join(map(str, ns))} drones (the span study's coordinator, mean of "
                f"its three models: " + ", ".join(f"{v:.3f}" for v in c) + "; the best of bee, Mosaic and threshold2: "
                + ", ".join(f"{v:.3f}" for v in dd) + ")")
        out.append("Check A (" + SLAB + " as the coordinator): " + "; ".join(bits) + ".")
        for i in ("A1", "A2", "A3"):
            t = P.get(i)
            if t and t["r"]:
                r = t["r"]
                out.append(f"{i}: {civ(r['est'], r['lo'], r['hi'])}, {t['verdict']} (Holm p(a) {pfmt(t['holm_a'])}, "
                           f"p(b) {pfmt(t['holm_b'])}).")
        B_ = A.get("boot_summary", 4000)
        s2, s3_ = series_vs(sdf, df, "cheap"), series_vs(sdf, df, "D")
        if len(s2) and len(s3_):
            m2, m3 = NS.mean_ci(s2, B_), NS.mean_ci(s3_, B_)
            out.append(f"Per doubling of the team, the {SLAB} coordinator gained {civ(*m2)} on the span study's "
                       f"coordinator (SA2) and changed by {civ(*m3)} relative to the best of bee, Mosaic and threshold2 "
                       "(SA3; the span study's P1 with the cheap coordinators was -0.085 [-0.096, -0.072]).")
        scl, cl = A.get("scl"), A.get("cl")
        if scl is not None and len(scl) and cl is not None and len(cl):
            ns = sorted(sdf.n.unique())

            def oq(C):
                C = C[(C.design == "hierarchy") & (C.agent == -1)]
                per = C.groupby(["world", "n", "model", "seed"]).quality.mean().reset_index()
                return [per[per.n == n].quality.mean() for n in ns]
            qa, qb = oq(scl), oq(cl)
            D_ = sdf[sdf.design == "hierarchy"]
            out.append(f"Order quality per call (mean over worlds and seeds) with {', '.join(map(str, ns))} drones: "
                       f"{SLAB} " + ", ".join(f"{v:.3f}" for v in qa) + "; the span study's coordinator "
                       + ", ".join(f"{v:.3f}" for v in qb) + f". Its prompt grew from {D_[D_.n == ns[0]].in_coord.mean():,.0f} "
                       f"to {D_[D_.n == ns[-1]].in_coord.mean():,.0f} tokens per call; no reply was truncated; list price "
                       f"per episode US${D_[D_.n == ns[0]].list_price.mean():.3f} to US${D_[D_.n == ns[-1]].list_price.mean():.3f}"
                       f" (check A in all: US${D_.list_price.sum():.2f}).")
    if Bd.get("H"):
        W = Bd["W"]
        out.append("Check B (Gemini 3.1 Flash-Lite, R1): " + (
            "; ".join(f"line {ln} ended with {E.label(g)} ({E.FAMILY_LABEL[E.family(g)]})" for ln, g in sorted(W.items()))
            if W else "no line finished") + ".")
        if Bd.get("B1"):
            out.append(f"B1: {Bd['B1'][0]} of {Bd['B1'][1]} lines decentralized, {Bd['B1'][2]}.")
        if Bd.get("B2"):
            out.append(f"B2: contact relay in {Bd['B2'][0]} of {Bd['B2'][1]} final Mosaic genomes, {Bd['B2'][2]}.")
        r = Bd.get("B3")
        if r:
            out.append(f"B3 (winner minus coordinator on the held-out seeds): {civ(r['est'], r['lo'], r['hi'])}, "
                       f"{r['verdict']} (p(a) {pfmt(r['p_a'])}, p(b) {pfmt(r['p_b'])}).")
    return [" ".join(out), ""] if out else []


INTRO = ("Pre-registered in paper_nc/notes/prereg_strong_checks.md (written 2026-11-03 20:10 UTC, before any "
         "language-model episode of these checks; amendments in its section 7). Code: scripts/nc_strong_checks_run.py "
         "(runner; it runs the registered code paths of scripts/nc_span_run.py and scripts/nc_evo_regimes_run.py with "
         "another model and output directory), scripts/nc_strong_checks.py (this analysis), tests/test_strong_checks.py; "
         "episodes in experiments/nc/strong_checks. Check A: the span study's coordinator (rescueenv/span.py, design "
         f"hierarchy) with {SLAB} (OpenRouter google/gemini-4-argon, Google's flagship reasoning model; list price US$2 "
         "/ US$10 per million input / output tokens; 1,048,576-token context; its default reasoning; temperature 0.7) in "
         "the simple and complex span worlds, seeds 0-2, everything else as in the span study; compared with the span "
         "study's stored episodes on the same cells. Check B: regime R1 of the evolution study (64 drones) with Gemini "
         "3.1 Flash-Lite: new evolutionary lines with the registered genome, population, generations, selection and seed "
         "rule, then the held-out test on the R1 held-out seeds. The roost is called Mosaic.")
FILES = ("paper_nc/figures/fig_strong_checks.pdf/png: (a) fraction rescued by team size (mean of the simple and complex "
         f"worlds and of seeds 0-2): the {SLAB} coordinator with its 95% cluster-bootstrap interval, the span study's "
         "coordinator and threshold2, Mosaic and bee (means of the span study's three models); (b) order quality per "
         f"coordinator call by team size, with {SLAB}'s mean prompt tokens per call under each size; (c) check B: "
         "held-out fraction rescued in R1 with Gemini 3.1 Flash-Lite (95% bootstrap intervals) and, for the same "
         "designs, Gemini 2.5 Flash-Lite (evolution study). Files: paper_nc/notes/prereg_strong_checks.md, "
         "scripts/nc_strong_checks_run.py, scripts/nc_strong_checks.py, tests/test_strong_checks.py, "
         "experiments/nc/strong_checks.")


def build_a(B: int, A: dict) -> list:
    A["boot_summary"] = B
    return (["### Check A: summary", ""] + summary(A, {}) + a_primary_md(A) + a_tables(A, B) + a_secondary_md(A, B)
            + a_mechanism_md(A, B) + a_cost_md(A))


def build_b(B: int, Bd: dict) -> list:
    return (["### Check B: summary", ""] + summary({"sdf": pd.DataFrame(), "df": pd.DataFrame(), "P": []}, Bd)
            + b_md(Bd, B) + spend_md() + ["### Figure and files", "", FILES, ""])


def build(B: int, A: dict = None, Bd: dict = None, part: str = "all") -> tuple:
    """part 'all': the whole section; 'a': the heading, check A and a line that check B follows (reported first, at
    the coordinator's request; prereg section 7); 'b': the check-B subsections, spend, figure and files, to append
    below a part-'a' section."""
    A = A if A is not None else (check_a(B) if part in ("all", "a") else None)
    Bd = Bd if Bd is not None else (check_b(B) if part in ("all", "b") else None)
    L = []
    if part in ("all", "a"):
        L += [HEAD, "", INTRO, ""] + build_a(B, A)
    if part == "a":
        L += ["Check B (regime R1 with Gemini 3.1 Flash-Lite) was still running when check A was reported; its results "
              "follow below in this section.", ""]
    if part in ("all", "b"):
        L += build_b(B, Bd)
    return "\n".join(L), {"A": A, "B": Bd}


# ----------------------------------------------------------------------------- figure
def figure(ctx: dict, B: int = 2000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6.2, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": 0.6})
    A, Bd = ctx["A"], ctx["B"]
    sdf, scl, df, cl = A["sdf"], A["scl"], A["df"], A["cl"]
    # the design colours of the other figures (scripts/nc_span.py PAL): coordinator, threshold2, Mosaic, bee
    C_COORD, C_THR, C_MOS, C_BEE, INK, MUTED = "#6b4fb5", "#2a78d6", "#c2185b", "#e0a100", "#52514e", "#8a8a8a"
    fig = plt.figure(figsize=(180 / 25.4, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.8, 0.85], wspace=0.9, left=0.06, right=0.975, top=0.89,
                          bottom=0.2)
    axa, axb, axc = (fig.add_subplot(gs[0, i]) for i in range(3))
    xs = {n: np.log2(n / 8.0) for n in SIZES}
    # a: fraction rescued by team size
    ends = []
    for d, col, mk, lab in (("threshold2-v2", C_THR, "s", "threshold2"), ("roost-v1", C_MOS, "D", "Mosaic"),
                            ("bee", C_BEE, "^", "bee"), ("hierarchy", C_COORD, "o", "coordinator, span models")):
        v = [df[(df.design == d) & (df.n == n)].score.mean() for n in SIZES]
        axa.plot([xs[n] for n in SIZES], v, color=col, lw=1.0, ls="--" if d == "hierarchy" else "-", marker=mk, ms=3.2,
                 mfc="white" if d == "hierarchy" else col, mec=col, label=lab, zorder=2)
        ends.append((v[-1], lab, col))
    if len(sdf):
        ns = sorted(sdf.n.unique())
        m, lo, hi = [], [], []
        for n in ns:
            c = sdf[(sdf.design == "hierarchy") & (sdf.n == n)][["world", "seed", "score"]].rename(columns={"score": "value"})
            c = c.assign(model=STRONG)
            r = NS.mean_ci(c, B)
            m.append(r[0]), lo.append(r[1]), hi.append(r[2])
        m, lo, hi = map(np.array, (m, lo, hi))
        X = [xs[n] for n in ns]
        axa.fill_between(X, lo, hi, color=C_COORD, alpha=0.15, lw=0, zorder=1)
        axa.plot(X, m, color=C_COORD, lw=2.0, marker="o", ms=4, label=f"coordinator, {SLAB}", zorder=3)
        ends.append((m[-1], f"{SLAB}", C_COORD))
    axa.set_xticks([xs[n] for n in SIZES])
    axa.set_xticklabels([str(n) for n in SIZES])
    axa.set_xlabel("drones (area grows with the team)")
    axa.set_ylabel("fraction rescued")
    lows = [v for line in axa.get_lines() for v in np.asarray(line.get_ydata(), float) if np.isfinite(v)]
    axa.set_ylim(min(0.3, (min(lows) if lows else 0.3) - 0.05), 1.0)
    axa.grid(axis="y", color="#eeeeee", lw=0.5)
    axa.set_title("a  Coordinator with a stronger model", loc="left", fontweight="bold")
    axa.legend(loc="lower left", frameon=False, handlelength=2.0, fontsize=5.6, borderaxespad=0.2)
    # b: order quality by team size (the prompt grows with the team; mean prompt tokens per call under each size)
    ptok = {}
    for C, col, ls, lab in ((cl, C_COORD, "--", "coordinator, span models"), (scl, C_COORD, "-", f"coordinator, {SLAB}")):
        if not len(C):
            continue
        C = C[(C.design == "hierarchy") & (C.agent == -1) & np.isfinite(C.prompt)]
        per = C.groupby(["world", "n", "model", "seed"]).agg(q=("quality", "mean"), p=("prompt", "mean")).reset_index()
        ns = [n for n in SIZES if len(per[per.n == n])]
        q = [per[per.n == n].q.mean() for n in ns]
        if ls == "-":
            ptok = {n: per[per.n == n].p.mean() for n in ns}
        axb.plot([xs[n] for n in ns], q, color=col, ls=ls, lw=2.0 if ls == "-" else 1.0, marker="o",
                 ms=4 if ls == "-" else 3.2, mfc=col if ls == "-" else "white", mec=col, label=lab)
    axb.set_xticks([xs[n] for n in SIZES])
    axb.set_xticklabels([f"{n}\n{ptok[n] / 1000:.1f}k" if n in ptok else f"{n}\n" for n in SIZES])
    axb.set_xlabel(f"drones / {SLAB} prompt tokens per call")
    axb.set_ylabel("order quality per call")
    lows = [v for line in axb.get_lines() for v in np.asarray(line.get_ydata(), float) if np.isfinite(v)]
    axb.set_ylim(min(0.4, (min(lows) if lows else 0.4) - 0.05), 1.0)
    axb.grid(axis="y", color="#eeeeee", lw=0.5)
    axb.set_title("b  Order quality", loc="left", fontweight="bold")
    axb.legend(loc="lower left", frameon=False, fontsize=5.6, handlelength=2.0)
    # c: check B held-out
    sc = Bd.get("sc") or {}
    if sc:
        W = Bd["W"]
        wk = {E.key(g): ln for ln, g in W.items()}
        coord = E.key(E.NAMED["coordinator"])
        means = {k: np.mean(list(v.values())) for k, v in sc.items()}
        order = sorted(sc, key=lambda k: means[k])
        for i, k in enumerate(order):
            m_, lo_, hi_ = AN.ci(list(sc[k].values()), B)
            col = C_MOS if k in wk else (C_COORD if k == coord else INK)
            axc.plot([lo_, hi_], [i, i], color=col, lw=1.0)
            axc.plot([m_], [i], "o", color=col, ms=4)
            v25 = Bd["sc25"].get(k)
            if v25:
                axc.plot([np.mean(list(v25.values()))], [i], "D", mfc="white", mec=MUTED, ms=3.6, mew=0.8)
        g0 = ER.winners(FIRST).get(S.B_EXTRA)
        k0 = E.key(g0) if g0 else None
        labels = []
        for k in order:
            lab = E.label(k)
            if k in wk:
                lab = f"winner, line {wk[k]}\n{lab}"
            elif k == k0:
                lab = f"2.5 Flash-Lite winner\n{lab}"
            labels.append(lab)
        axc.set_yticks(range(len(order)))
        axc.set_yticklabels(labels, fontsize=5.6, linespacing=0.95)
        axc.set_ylim(-0.6, len(order) - 0.4 + (1.2 if len(order) > 6 else 0.6))
        for t, k in zip(axc.get_yticklabels(), order):
            if k in wk:
                t.set_fontweight("bold")
        axc.set_xlabel("held-out fraction rescued (R1)")
        axc.set_xlim(0.4, 1.0)
        axc.grid(axis="x", color="#eeeeee", lw=0.5)
        from matplotlib.lines import Line2D
        axc.legend(handles=[Line2D([0], [0], marker="o", color=INK, lw=1.0, ms=4, label="3.1 Flash-Lite"),
                            Line2D([0], [0], marker="D", color="none", mfc="white", mec=MUTED, ms=3.6,
                                   label="2.5 Flash-Lite (earlier study)")],
                   loc="upper left", frameon=False, fontsize=5.4, borderaxespad=0.1)
    axc.set_title("c  Evolution with a second model", loc="left", fontweight="bold", x=-0.72)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(FIG) + ".pdf")
    fig.savefig(str(FIG) + ".png", dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def append(md: str, replace_own: bool):
    text = RESULTS.read_text()                       # re-read just before appending
    if HEAD + "\n" in text:
        if not replace_own:
            raise SystemExit(f"{HEAD} already in {RESULTS}; use --replace-own to replace this script's own section")
        i = text.index(HEAD + "\n")
        if "\n## " in text[i + len(HEAD):]:
            raise SystemExit("the existing section is not the last one; not replacing")
        text = text[:i].rstrip("\n") + "\n"
    RESULTS.write_text(text.rstrip("\n") + "\n\n" + md.rstrip("\n") + "\n")


def append_below_own(md: str):
    """Append the check-B part below this script's own part-A section, which must be the last section (append only)."""
    text = RESULTS.read_text()                       # re-read just before appending
    if HEAD + "\n" not in text:
        raise SystemExit(f"{HEAD} is not in {RESULTS}; append part a first")
    i = text.index(HEAD + "\n")
    if "\n## " in text[i + len(HEAD):]:
        raise SystemExit("this script's section is no longer the last one; not appending")
    if "### Check B: summary" in text[i:]:
        raise SystemExit("check B is already reported in this section")
    RESULTS.write_text(text.rstrip("\n") + "\n\n" + md.rstrip("\n") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--part", default="all", choices=["all", "a", "b"])
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--no-fig", action="store_true")
    ap.add_argument("--replace-own", action="store_true")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    md, ctx = build(a.boot, part=a.part)
    if a.print:
        print(md)
    if not a.no_fig:
        if ctx["A"] is None:
            ctx["A"] = check_a(min(a.boot, 4000))
        figure(ctx, min(a.boot, 4000))
    if not a.no_md:
        if a.part == "b":
            append_below_own(md)
        else:
            append(md, a.replace_own)


if __name__ == "__main__":
    main()
