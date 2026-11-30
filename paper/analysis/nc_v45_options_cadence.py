#!/usr/bin/env python3
"""Analysis of v45 S2 'options-x-cadence' (registrations/prereg_v45_options-x-cadence.md).

Units: series (world, model, seed) over N = 8..128. b_a = least-squares slope on log2(N / 8) of (arm a - threshold
drones). Menu effect M = ((b_D2 - b_F2) + (b_D1 - b_F1)) / 2; cadence effect C = ((b_F1 - b_F2) + (b_D1 - b_D2)) / 2;
interaction I = (b_D1 - b_F1) - (b_D2 - b_F2).
  F1 (primary) mean M > 0; F2 mean C > 0; F3 mean b_D1 < 0; F4 mean I two-sided.
Methods: (a) two-way cluster bootstrap (world instances within world type x models, 10,000 resamples); (b) REML mixed
model on the series values (fixed effects model and world type, sum-coded; random intercept for the world instance;
estimate = mean of model effects; t with instances minus world types = 6 df). Holm over F1-F4 within each method.
Supported = both Holm-adjusted p < 0.05 with the estimate in the predicted direction. Sensitivity: one-way bootstrap
(models fixed), sign counts. Registered decomposition (no test): M / (-b_F2), C / (-b_F2), b_D1 / b_F2 (ratios of
means, 95% two-way bootstrap intervals); the same contrasts on the 128-drone fraction rescued; per model and world.

Reads the compact records experiments/nc/v45/options-x-cadence/episodes (and, for a descriptive check, the stored
seeds 0-2 of F2, D1 and T); writes experiments/nc/v45/options-x-cadence/results.json and summary.md and appends (or
replaces) the section HEAD of experiments/RESULTS_NC.md.

  python3 scripts/nc_v45_options_cadence.py [--B 10000] [--no-write] [--episodes DIR]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

import nc_span as NS  # noqa: E402
import nc_v45_options_cadence_run as R  # noqa: E402

HEAD = "## v45 S2: options x cadence factorial (pre-registered)"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
OUT = R.OUT
F2, F1, D2, D1, THR = R.F2, R.F1, R.D2, R.D1, R.THR
ARMS4 = [F2, F1, D2, D1]
MODELS, SIZES = R.MODELS, R.SIZES
MLAB = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
        "or/openai/gpt-oss-20b": "gpt-oss 20B"}
ALAB = {F2: "F2 full menu, every 2nd tick (hierarchy)", F1: "F1 full menu, every tick (centre-e1)",
        D2: "D2 district menus, every 2nd tick (centre-local2)", D1: "D1 district menus, every tick (centre-local1)",
        THR: "T threshold drones"}
SHORT = {F2: "F2", F1: "F1", D2: "D2", D1: "D1", THR: "T"}


def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def pts(x):
    return "-" if x is None or not np.isfinite(x) else f"{100 * x:+.1f}"


def pf(p):
    if p is None or not np.isfinite(p):
        return "-"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |"
                                                                          for r in rows]


# ----------------------------------------------------------------------------- data
def load(base: Path = None) -> pd.DataFrame:
    base = base or R.COMPACT
    rows = []
    for f in sorted(base.glob("*/*/*/s*.json")):
        r = json.loads(f.read_text())
        m = r.get("mech") or {}
        o = r.get("orders") or {}
        c = r.get("calls") or {}
        rows.append({"env": "rescue", "world": r["world"], "n": int(r["n"]), "design": r["design"],
                     "model": r["model"], "seed": int(r["seed"]), "score": float(r["score"]),
                     "calls": c.get("n"), "coord_calls": c.get("coord_calls"), "in_tok": c.get("in_tok"),
                     "coord_in_tok": c.get("coord_in_tok"), "truncated": c.get("truncated"),
                     "idle": m.get("idle"), "quality": m.get("quality"), "dup_ord": m.get("dup_ord"),
                     "stale_ord": m.get("stale_ord"), "far_ord": m.get("far_ord"), "in_coord": m.get("in_coord"),
                     "ready": o.get("ready", 0), "missing": o.get("missing", 0),
                     "api": (r.get("api") or {}).get("cost_usd", 0.0), "list": r.get("list_usd"),
                     "api_calls": (r.get("api") or {}).get("calls", 0)})
    return pd.DataFrame(rows)


def complete(df: pd.DataFrame) -> tuple:
    """Registered: only complete world instances (all arms, sizes and models) enter the tests."""
    need = len(R.ARMS) * len(SIZES) * len(MODELS)
    keep = sorted(k for k, g in df.groupby(["world", "seed"]) if len(g.groupby(["design", "n", "model"])) == need)
    mask = [(w, s) in set(keep) for w, s in zip(df.world, df.seed)]
    return df[mask].copy(), keep


def slopes(df: pd.DataFrame) -> pd.DataFrame:
    """One row per series with b_F2, b_F1, b_D2, b_D1 and M, C, I."""
    out = None
    for a in ARMS4:
        s = NS.series_slopes(df, a, THR).rename(columns={"value": "b_" + SHORT[a]})
        out = s if out is None else out.merge(s, on=["world", "model", "seed"])
    out["M"] = ((out.b_D2 - out.b_F2) + (out.b_D1 - out.b_F1)) / 2
    out["C"] = ((out.b_F1 - out.b_F2) + (out.b_D1 - out.b_D2)) / 2
    out["I"] = (out.b_D1 - out.b_F1) - (out.b_D2 - out.b_F2)
    return out


def cells128(df: pd.DataFrame) -> pd.DataFrame:
    W = df[df.n == 128].pivot_table(index=["world", "model", "seed"], columns="design", values="score")
    o = pd.DataFrame(index=W.index)
    o["M"] = ((W[D2] - W[F2]) + (W[D1] - W[F1])) / 2
    o["C"] = ((W[F1] - W[F2]) + (W[D1] - W[D2])) / 2
    o["I"] = (W[D1] - W[F1]) - (W[D2] - W[F2])
    o["F2_T"] = W[F2] - W[THR]
    o["D1_T"] = W[D1] - W[THR]
    return o.reset_index()


def unit(d: pd.DataFrame, col: str) -> pd.DataFrame:
    return d[["world", "model", "seed"]].assign(value=d[col].to_numpy(float))


# ----------------------------------------------------------------------------- tests
def test(d: pd.DataFrame, alt: str, B: int) -> dict:
    """nc_span.test (mixed model, t with instances - world types df; one-way bootstrap) plus the registered two-way
    bootstrap p; alt 'two' = two-sided (twice the smaller tail share, capped at 1; mixed model 2 x t tail)."""
    r = NS.test(d, "less" if alt == "two" else alt, B)
    bs2 = NS.boot(d, NS.stat_mean(d), B, seed=1, two_way=True)
    bs1 = NS.boot(d, NS.stat_mean(d), B, seed=0)
    if alt == "two":
        lo_share, hi_share = (bs2 <= 0).mean(), (bs2 >= 0).mean()
        r["p_2w"] = float(min(1.0, max(2 * min(lo_share, hi_share), 1.0 / B)))
        r["p_1w"] = float(min(1.0, max(2 * min((bs1 <= 0).mean(), (bs1 >= 0).mean()), 1.0 / B)))
        if np.isfinite(r["se"]) and r["se"] > 0:
            r["p_b"] = float(2 * stats.t.sf(abs(r["lmm"] / r["se"]), r["df"]))
    else:
        r["p_2w"] = float(max(((bs2 >= 0) if alt == "less" else (bs2 <= 0)).mean(), 1.0 / B))
        r["p_1w"] = r["p_a"]
    r["alt"] = alt
    return r


def verdict(r, ha, hb):
    right = {"less": r["est"] < 0, "greater": r["est"] > 0, "two": True}[r["alt"]]
    if ha < 0.05 and hb < 0.05 and right:
        return "supported"
    if right and ha < 0.05:
        return "bootstrap only"
    if right and hb < 0.05:
        return "mixed model only"
    return "not supported"


SPECS = [("F1", "primary", "menu effect M on the slope vs threshold drones", "M", "greater"),
         ("F2", "secondary", "cadence effect C on the slope vs threshold drones", "C", "greater"),
         ("F3", "secondary", "slope of (D1 - threshold drones), both changes", "b_D1", "less"),
         ("F4", "secondary", "interaction I = (b_D1 - b_F1) - (b_D2 - b_F2)", "I", "two")]


def registered(S: pd.DataFrame, B: int) -> list:
    out = []
    for key, fam, lab, col, alt in SPECS:
        d = unit(S, col)
        r = test(d, alt, B)
        r.update(key=key, family=fam, label=lab, col=col,
                 per_model={m: float(d[d.model == m].value.mean()) for m in MODELS if (d.model == m).any()},
                 per_world={w: float(d[d.world == w].value.mean()) for w in sorted(d.world.unique())},
                 n_pos=int((d.value > 1e-12).sum()), n_neg=int((d.value < -1e-12).sum()))
        out.append(r)
    ha = NS.holm([r["p_2w"] for r in out])          # Holm over F1-F4 within each method (registered)
    hb = NS.holm([r["p_b"] for r in out])
    for r, a, b in zip(out, ha, hb):
        r["holm_2w"], r["holm_b"] = a, b
        r["verdict"] = verdict(r, a, b)
    return out


# ----------------------------------------------------------------------------- decomposition and descriptive
def ratio_ci(S: pd.DataFrame, num, den, B: int) -> tuple:
    """Ratio of means num / den over series, with a two-way bootstrap 95% interval (same resampling as the tests)."""
    d = S[["world", "model", "seed"]].copy()
    d["value"] = 0.0
    a = num(S).to_numpy(float)
    b = den(S).to_numpy(float)

    def stat(ix):
        return float(a[ix].mean() / b[ix].mean()) if len(ix) and b[ix].mean() != 0 else np.nan
    bs = NS.boot(d, stat, B, seed=2, two_way=True)
    est = stat(np.arange(len(d)))
    lo, hi = np.percentile(bs, [2.5, 97.5]) if len(bs) else (np.nan, np.nan)
    return est, float(lo), float(hi)


def mean_ci2(d: pd.DataFrame, B: int) -> tuple:
    if not len(d):
        return (np.nan, np.nan, np.nan)
    bs = NS.boot(d, NS.stat_mean(d), B, seed=3, two_way=True)
    return (float(d.value.mean()),) + tuple(float(x) for x in np.percentile(bs, [2.5, 97.5]))


def decomposition(S, C128, B) -> dict:
    den = lambda X: -X.b_F2  # noqa: E731
    out = {"menu_share": ratio_ci(S, lambda X: X.M, den, B),
           "cadence_share": ratio_ci(S, lambda X: X.C, den, B),
           "remainder_share": ratio_ci(S, lambda X: X.b_D1, lambda X: X.b_F2, B),
           "b": {c: mean_ci2(unit(S, c), B) for c in ("b_F2", "b_F1", "b_D2", "b_D1", "M", "C", "I")},
           "c128": {c: mean_ci2(unit(C128, c), B) for c in ("M", "C", "I", "F2_T", "D1_T")}}
    per = {}
    for grp, key in (("model", MODELS), ("world", ["simple", "complex"])):
        for k in key:
            X = S[S[grp] == k]
            Y = C128[C128[grp] == k]
            if not len(X):
                continue
            bF2 = X.b_F2.mean()
            per[f"{grp}:{k}"] = {"b_F2": float(bF2), "b_D1": float(X.b_D1.mean()), "M": float(X.M.mean()),
                                 "C": float(X.C.mean()), "I": float(X.I.mean()),
                                 "menu_share": float(X.M.mean() / -bF2) if bF2 else np.nan,
                                 "cadence_share": float(X.C.mean() / -bF2) if bF2 else np.nan,
                                 "c128_M": float(Y.M.mean()), "c128_C": float(Y.C.mean()),
                                 "c128_D1_T": float(Y.D1_T.mean())}
    out["per"] = per
    return out


def level_table(A):
    rows = []
    for w in ("simple", "complex"):
        for d in R.ARMS:
            X = A[(A.design == d) & (A.world == w)]
            rows.append([w, ALAB[d]] + [f"{X[X.n == n].score.mean():.3f}" if (X.n == n).any() else "-"
                                         for n in SIZES])
    return rows


def level_by_model(A):
    rows = []
    for m in MODELS:
        for d in R.ARMS:
            X = A[(A.design == d) & (A.model == m)]
            rows.append([MLAB[m], SHORT[d]] + [f"{X[X.n == n].score.mean():.3f}" if (X.n == n).any() else "-"
                                               for n in SIZES])
    return rows


def mechanism(A):
    rows = []
    for d in R.ARMS:
        for n in SIZES:
            X = A[(A.design == d) & (A.n == n)]
            if not len(X):
                continue
            unread = X.missing.sum() / max(1, X.ready.sum()) if d != THR else np.nan
            per_call = (X.coord_in_tok / X.coord_calls.replace(0, np.nan)).mean() if d != THR else \
                (X.in_tok / X.calls).mean()
            rows.append([SHORT[d], n, f"{X.calls.mean():.1f}", f"{per_call:,.0f}", f"{100 * X.idle.mean():.1f}",
                         "-" if d == THR else f"{100 * unread:.2f}",
                         "-" if d == THR else f"{100 * X.stale_ord.mean():.1f}",
                         "-" if d == THR else f"{100 * X.dup_ord.mean():.1f}",
                         "-" if d == THR else f"{100 * X.far_ord.mean():.1f}",
                         f"{X.truncated.sum():.0f}"])
    return rows


def stored_check(B: int) -> dict:
    """Descriptive: the stored seeds 0-2 (span study: hierarchy, threshold2-v2; P-cadence: centre-local1)."""
    frames = []
    keep = NS.DATA
    try:
        for base, designs in ((ROOT / "experiments/nc/span", (F2, THR)),
                              (ROOT / "experiments/nc/v30/P-cadence/span", (D1,))):
            if not base.exists():
                continue
            NS.DATA = base
            df, _ = NS.load()
            if len(df):
                frames.append(df[(df.env == "rescue") & df.design.isin(designs) & df.model.isin(MODELS)])
    finally:
        NS.DATA = keep
    if not frames:
        return {}
    df = pd.concat(frames)
    out = {}
    for a in (F2, D1):
        s = NS.series_slopes(df, a, THR)
        out["b_" + SHORT[a]] = mean_ci2(s, B) + (len(s),)
    return out


def spend():
    rows = R.CBR.ledger_rows(R.LEDGER)
    ep = [r for r in rows if r.get("row") == "episode"]
    fa = [r for r in rows if r.get("row") == "failed_attempt"]
    by = {}
    for r in ep:
        b = by.setdefault(r["model"], {"episodes": 0, "api": 0.0, "list": 0.0, "calls": 0, "trunc": 0})
        b["episodes"] += 1
        b["api"] += r["api_usd"]
        b["list"] += r["list_usd"]
        b["calls"] += r["calls"]
        b["trunc"] += r["truncated"]
    byarm = {}
    for r in ep:
        byarm[r["design"]] = byarm.get(r["design"], 0.0) + r["api_usd"]
    return {"by_model": by, "by_arm": byarm,
            "api_total": sum(r["api_usd"] for r in ep) + sum(r.get("api_usd", 0) for r in fa),
            "failed_attempts": len(fa), "failed_api": sum(r.get("api_usd", 0) for r in fa), "episodes": len(ep)}


# ----------------------------------------------------------------------------- report
def live8(A) -> int:
    """8-drone D cells that made API calls (cache miss, deviation D1)."""
    return int(((A.n == 8) & A.design.isin([D2, D1]) & (A.api_calls > 0)).sum())


def civ(t, f=s3):
    e, lo, hi = t[:3]
    return f"{f(e)} [{f(lo)}, {f(hi)}]"


def share(t):
    e, lo, hi = t
    return f"{100 * e:.0f}% [{100 * lo:.0f}%, {100 * hi:.0f}%]" if np.isfinite(e) else "-"


def build(B: int, base: Path = None, check: bool = True):
    al = load(base)
    A, keep = complete(al)
    n_all, n_used = len(al), len(A)
    sp = spend()
    if len(keep) < 4 or sorted({w for w, _ in keep}) != ["complex", "simple"] or \
            min(sum(1 for w, _ in keep if w == x) for x in ("simple", "complex")) < 2:
        md = "\n".join([HEAD, "", f"Too few complete world instances for the registered tests ({len(keep)}; at least 4, "
                        "2 per world type): descriptive results only.", ""])
        return md + "\n", {"instances": keep, "spend": sp}, md
    S = slopes(A)
    C128 = cells128(A)
    regs = registered(S, B)
    dec = decomposition(S, C128, B)
    chk = stored_check(B) if check else {}
    lv, lvm, mech = level_table(A), level_by_model(A), mechanism(A)
    L = [HEAD, "",
         "Registration: paper_nc/notes/prereg_v45_options-x-cadence.md (committed and pushed before the first held-out "
         "episode; amendment Z0 froze the code). Runner: scripts/nc_v45_options_cadence_run.py; analysis: "
         "scripts/nc_v45_options_cadence.py; compact episode records: experiments/nc/v45/options-x-cadence/episodes.",
         "",
         "Design: a 2 x 2 factorial of the span coordinator's menu (F: one menu of every district's areas and sites; "
         "D: each idle drone's district menu) and cadence (2: decides every second tick; 1: every tick), against "
         "response-threshold drones (T); span worlds simple and complex, 8-128 drones; Gemini 2.5 Flash-Lite, Gemini "
         f"3.1 Flash-Lite, gpt-oss 20B; held-out seeds 4500-4503. Episodes: {n_all} stored, {n_used} in complete world "
         f"instances ({len(keep)} of 8; {len(S)} series). Of the 48 eight-drone D cells, {48 - live8(A)} were served from the "
         f"call cache (one district: the D prompts are the F prompts) and {live8(A)} ran live after a cache miss "
         "(deviation D1 of the registration).", "",
         "### Registered tests", "",
         "b_a = slope per doubling of (arm a - threshold drones) in a series; M = ((b_D2 - b_F2) + (b_D1 - b_F1)) / 2, "
         "C = ((b_F1 - b_F2) + (b_D1 - b_D2)) / 2, I = (b_D1 - b_F1) - (b_D2 - b_F2). Methods: (a) two-way cluster "
         "bootstrap (world instances within world type and models resampled; 10,000 resamples); (b) REML mixed model "
         "(model and world type fixed, random intercept for the world instance; t with 6 df). Holm over F1-F4 within "
         "each method; supported = both adjusted p < 0.05 in the predicted direction.", ""]
    rows = []
    for r in regs:
        rows.append([r["key"], r["label"], {"greater": "> 0", "less": "< 0", "two": "two-sided"}[r["alt"]],
                     r["units"], s3(r["est"]), f"[{s3(r['lo2'])}, {s3(r['hi2'])}]",
                     f"{s3(r['lmm'])} ({f3(r['se'])})", pf(r["p_2w"]), pf(r["p_b"]), pf(r["holm_2w"]),
                     pf(r["holm_b"]), f"{r['n_pos']} / {r['n_neg']}", r["verdict"]])
    L += md_table(["test", "statistic", "prediction", "series", "estimate", "95% CI two-way", "mixed model (SE)",
                   "p two-way", "p mixed", "Holm p two-way", "Holm p mixed", "series + / -", "verdict"], rows) + [""]
    L += ["Sensitivity (one-way bootstrap, models fixed): " + "; ".join(
        f"{r['key']} p = {pf(r['p_1w'])}, 95% CI [{s3(r['lo'])}, {s3(r['hi'])}]" for r in regs) + ".", ""]
    L += ["Per model: " + "; ".join(f"{r['key']}: " + ", ".join(f"{MLAB[m]} {s3(v)}" for m, v in
                                                               r["per_model"].items()) for r in regs) + ".", ""]
    L += ["Per world: " + "; ".join(f"{r['key']}: " + ", ".join(f"{w} {s3(v)}" for w, v in r["per_world"].items())
                                   for r in regs) + ".", ""]
    L += ["### Registered decomposition (estimates with 95% two-way bootstrap intervals; no test)", ""]
    b = dec["b"]
    L += md_table(["quantity", "estimate [95% CI]"],
                  [["b_F2 (original coordinator vs T, per doubling)", civ(b["b_F2"])],
                   ["b_F1 (full menu, every tick)", civ(b["b_F1"])],
                   ["b_D2 (district menus, every 2nd tick)", civ(b["b_D2"])],
                   ["b_D1 (district menus, every tick)", civ(b["b_D1"])],
                   ["share of the decline removed by the menu, M / (-b_F2)", share(dec["menu_share"])],
                   ["share removed by the cadence, C / (-b_F2)", share(dec["cadence_share"])],
                   ["remainder, b_D1 / b_F2", share(dec["remainder_share"])],
                   ["128 drones: menu effect on fraction rescued (points)", civ(dec["c128"]["M"], pts)],
                   ["128 drones: cadence effect (points)", civ(dec["c128"]["C"], pts)],
                   ["128 drones: interaction (points)", civ(dec["c128"]["I"], pts)],
                   ["128 drones: F2 - T (points)", civ(dec["c128"]["F2_T"], pts)],
                   ["128 drones: D1 - T (points)", civ(dec["c128"]["D1_T"], pts)]]) + [""]
    L += ["Per model and world (series means; shares = mean M or C over -mean b_F2):", ""]
    L += md_table(["group", "b_F2", "b_D1", "M", "C", "I", "menu share", "cadence share", "128: M (pts)",
                   "128: C (pts)", "128: D1 - T (pts)"],
                  [[k.split(":", 1)[1] if not k.startswith("model") else MLAB[k.split(":", 1)[1]], s3(v["b_F2"]),
                    s3(v["b_D1"]), s3(v["M"]), s3(v["C"]), s3(v["I"]),
                    f"{100 * v['menu_share']:.0f}%" if np.isfinite(v["menu_share"]) else "-",
                    f"{100 * v['cadence_share']:.0f}%" if np.isfinite(v["cadence_share"]) else "-",
                    pts(v["c128_M"]), pts(v["c128_C"]), pts(v["c128_D1_T"])] for k, v in dec["per"].items()]) + [""]
    L += ["### Descriptive", "", "Fraction rescued, mean over models and seeds:", ""]
    L += md_table(["world", "arm"] + [str(n) for n in SIZES], lv) + [""]
    L += ["Fraction rescued by model, mean over worlds and seeds:", ""]
    L += md_table(["model", "arm"] + [str(n) for n in SIZES], lvm) + [""]
    L += ["Mechanism, mean over episodes (prompt tokens per coordinator call, or per drone call for T; idle: share of "
          "alive drone-ticks waiting for an order; unreadable: share of ordered drones with a missing or out-of-range "
          "order; stale / duplicate: share of site orders to a site already cleared / already assigned; far: share of "
          "area and site orders sending a drone to another district; truncated: replies cut by the budget, summed):",
          ""]
    L += md_table(["arm", "N", "calls / episode", "prompt tokens / call", "idle %", "unreadable %", "stale site %",
                   "duplicate site %", "far %", "truncated"], mech) + [""]
    if chk:
        L += [f"Stored seeds 0-2 (span study and P-cadence; not part of the tests): b_F2 {civ(chk['b_F2'])} "
              f"({chk['b_F2'][3]} series), b_D1 {civ(chk['b_D1'])} ({chk['b_D1'][3]} series).", ""]
    L += ["### Spend", "",
          f"Live API spend US${sp['api_total']:.3f} of the US$32 cap ({sp['episodes']} episodes in the ledger, "
          f"{sp['failed_attempts']} failed attempts costing US${sp['failed_api']:.3f}). By model: " + "; ".join(
              f"{MLAB.get(m, m)} {v['episodes']} episodes, API US${v['api']:.3f}, list US${v['list']:.3f}, "
              f"{v['calls']} calls, {v['trunc']} truncated" for m, v in sp["by_model"].items()) + ". By arm: "
          + ", ".join(f"{SHORT.get(k, k)} US${v:.2f}" for k, v in sorted(sp["by_arm"].items())) + ".", ""]
    md = "\n".join(L) + "\n"
    res = {"registered": [{k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in r.items()}
                          for r in regs],
           "decomposition": dec, "stored_check": chk, "spend": sp, "instances": [list(k) for k in keep],
           "episodes": n_all, "episodes_used": n_used, "series": S.to_dict("records")}
    return md, res, summary_md(regs, dec, sp, keep, n_all, A, chk)


def summary_md(regs, dec, sp, keep, n_all, A, chk) -> str:
    R_ = {r["key"]: r for r in regs}
    lv = A.groupby(["design", "world", "n"]).score.mean()
    b = dec["b"]
    L = ["# v45 S2 summary: options x cadence factorial", "",
         "Generated by scripts/nc_v45_options_cadence.py. Registration: paper_nc/notes/prereg_v45_options-x-cadence.md "
         "(pre-registration commit 261d48a55, pushed before any held-out episode; amendment Z0 froze the code). Full "
         "tables: experiments/RESULTS_NC.md, section \"" + HEAD[3:] + "\".", "",
         "## What ran", "",
         f"Four coordinator arms crossing menu (full vs district) with cadence (every 2nd tick vs every tick) and "
         f"response-threshold drones as the reference; span worlds simple and complex, 8-128 drones; Gemini 2.5 "
         f"Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B; held-out seeds 4500-4503. {n_all} of 600 episodes stored; "
         f"{len(keep)} of 8 world instances complete. Of the 48 eight-drone D cells {48 - live8(A)} came from the call "
         f"cache and {live8(A)} ran live after a cache miss (deviation D1).", "",
         "## Registered outcomes", "",
         "Supported = both Holm-adjusted p < 0.05 (two-way cluster bootstrap; mixed model with 6 df) in the predicted "
         "direction (F4 two-sided).", ""]
    L += md_table(["test", "estimate", "95% CI two-way", "mixed model (SE)", "p two-way / mixed",
                   "Holm p two-way / mixed", "verdict"],
                  [[f"{r['key']}: {r['label']}", s3(r["est"]), f"[{s3(r['lo2'])}, {s3(r['hi2'])}]",
                    f"{s3(r['lmm'])} ({f3(r['se'])})", f"{pf(r['p_2w'])} / {pf(r['p_b'])}",
                    f"{pf(r['holm_2w'])} / {pf(r['holm_b'])}", r["verdict"]] for r in regs]) + [""]
    L += ["## Decomposition (registered, no test)", "",
          f"- Original coordinator against threshold drones: b_F2 = {civ(b['b_F2'])} per doubling; full menu every "
          f"tick b_F1 = {civ(b['b_F1'])}; district menus every 2nd tick b_D2 = {civ(b['b_D2'])}; both changes "
          f"b_D1 = {civ(b['b_D1'])}.",
          f"- Share of the decline removed by the menu: {share(dec['menu_share'])}; by the cadence: "
          f"{share(dec['cadence_share'])}; remaining with both: {share(dec['remainder_share'])}.",
          f"- At 128 drones (fraction rescued, points): menu effect {civ(dec['c128']['M'], pts)}, cadence effect "
          f"{civ(dec['c128']['C'], pts)}, interaction {civ(dec['c128']['I'], pts)}; F2 - T "
          f"{civ(dec['c128']['F2_T'], pts)}, D1 - T {civ(dec['c128']['D1_T'], pts)}.", ""]
    L += ["## Descriptive", "",
          "- Fraction rescued at 128 drones (simple / complex): " + "; ".join(
              f"{SHORT[d]} {lv[(d, 'simple', 128)]:.3f} / {lv[(d, 'complex', 128)]:.3f}" for d in R.ARMS) + ".",
          "- Fraction rescued at 8 drones (simple / complex): " + "; ".join(
              f"{SHORT[d]} {lv[(d, 'simple', 8)]:.3f} / {lv[(d, 'complex', 8)]:.3f}" for d in R.ARMS) + "."]
    if chk:
        L += [f"- Stored seeds 0-2 (not tested): b_F2 {civ(chk['b_F2'])}, b_D1 {civ(chk['b_D1'])}."]
    L += ["", "## Interpretation (fixed in advance, section 6 of the registration)", ""]
    f1, f2, f3_, f4 = (R_[k]["verdict"] == "supported" for k in ("F1", "F2", "F3", "F4"))
    if f1 and not f2:
        L.append("- F1 supported, F2 not: the menu scope carries the part of the decline that P-cadence removed.")
    elif f2 and not f1:
        L.append("- F2 supported, F1 not: decision frequency carries the part of the decline that P-cadence removed.")
    elif f1 and f2:
        L.append("- F1 and F2 supported: each removes part of the decline; shares above.")
    else:
        L.append("- Neither F1 nor F2 supported: on these seeds neither factor detectably reduces the decline.")
    L.append("- F4 " + ("supported: the two changes do not simply add up." if f4 else
                        "not supported: no detectable interaction between menu and cadence."))
    L.append("- F3 " + ("supported: with both asymmetries removed the coordinator still declines against threshold "
                        "drones." if f3_ else
                        "not supported: on these seeds the matched coordinator no longer detectably declines "
                        "against threshold drones."))
    L.append("- These results concern the turn-based span worlds and three small models.")
    L += ["", "## Deviations", "",
          "- Amendment Z0 (engineering notes and file hashes only), committed and pushed before the first held-out "
          "episode.",
          f"- D1: {live8(A)} eight-drone D2 cells (gpt-oss 20B) missed the call cache, because their F2 twin's tick-0 "
          "reply had been overwritten by the parallel F1 episode with the same tick-0 prompt; they ran live (an "
          "independent sample of the same prompt sequence, about US$0.001 each). Logged in section 10 of the "
          "registration after block 4500, before blocks 4501-4503.",
          "- After the data were seen, only report text of scripts/nc_v45_options_cadence.py changed (the count of "
          "cache-served cells and this list); no statistic, unit or test changed.",
          "- Gemini 2.5 Flash-Lite threshold-drone replies hit the reply budget 348 times (the stored span study's engine "
          "settings, unchanged; a truncated reply is parsed as in every earlier study).", "",
          "## Spend", "",
          f"US${sp['api_total']:.3f} of live API spend against the US$32 cap (estimate US$26.6); " + "; ".join(
              f"{MLAB.get(m, m)} US${v['api']:.3f} ({v['episodes']} episodes)" for m, v in sp["by_model"].items())
          + f"; {sp['failed_attempts']} failed attempts (US${sp['failed_api']:.3f}). Ledger: "
          "experiments/nc/v45/options-x-cadence/spend.jsonl.", ""]
    return "\n".join(L) + "\n"


def write_results(md: str):
    text = RESULTS.read_text()
    if HEAD in text:
        a = text.index(HEAD)
        b = text.find("\n## ", a + len(HEAD))
        text = text[:a] + md.rstrip("\n") + ("\n" + text[b:] if b >= 0 else "\n")
    else:
        text = text.rstrip("\n") + "\n\n" + md
    RESULTS.write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--no-check", action="store_true", help="skip the stored seeds 0-2 check (slow)")
    ap.add_argument("--episodes", default="")
    a = ap.parse_args()
    md, res, summ = build(a.B, Path(a.episodes) if a.episodes else None, check=not a.no_check)
    print(md)
    print(summ)
    if not a.no_write:
        write_results(md)
        (OUT / "summary.md").write_text(summ)
        (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
