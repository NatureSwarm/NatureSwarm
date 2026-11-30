#!/usr/bin/env python3
"""Analysis of the text-based team task (pre-registered in registrations/prereg_text_task.md).

Reads experiments/nc/text_task/episodes/<model>/<design>/n<N>/i<inst>_t<team>.json and appends the section
"## A text-based team task" at the end of experiments/RESULTS_NC.md (re-read just before writing; append only; if the
section is already the last section of the file, it is replaced by the newer version, nothing else is touched).

Primary (one-sided; Holm over T1-T4 within each method): T1 slope per doubling of the inexpensive coordinator's accuracy
< 0 (18 series of model and instance); T2 with 64 agents best local design minus coordinator > 0 (18 cells); T3 the
coefficient of log2 prompt tokens per coordinator call in a regression of the coordinator's cell accuracy with model
fixed effects < 0 (90 cells); T4 with 4 agents coordinator minus best local design > -0.05 (non-inferiority). Method
(a): cluster bootstrap over the six task instances (models fixed); (b): mixed model with a random intercept for the
instance and fixed model effects, t reference with 5 degrees of freedom (scripts/nc_span.py boot, lmm, test, holm).

  python3 scripts/nc_text.py [--boot 10000] [--no-md] [--print]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import gzip
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_span as NS  # noqa: E402  (boot, lmm, test, holm, pick_coef)

EP = ROOT / "experiments/nc/text_task/episodes"
LEDGER = ROOT / "experiments/nc/text_task/spend.jsonl"
DRY = ROOT / "experiments/nc/text_task/dry_run.json"
OUT_MD = ROOT / "experiments/RESULTS_NC.md"
HEAD = "## A text-based team task"
CHEAP = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b"]
ARGON = "or/google/gemini-4-argon"
MLABEL = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
          "or/openai/gpt-oss-20b": "gpt-oss 20B", ARGON: "Gemini 4 Argon"}
DESIGNS = ["coordinator", "board", "neighbour", "threshold", "solitary"]
DLABEL = {"coordinator": "coordinator", "board": "board", "neighbour": "neighbour exchange",
          "threshold": "threshold (self-selection)", "solitary": "solitary"}
LOCAL = ["neighbour", "threshold", "solitary"]
SIZES = [4, 8, 16, 32, 64]
MARGIN = -0.05
MEAN3 = "mean of the three cheap models"
TRUNC = ("MAX_TOKENS", "length")


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def pfmt(p):
    return "-" if p is None or not np.isfinite(p) else (f"{p:.4f}" if p >= 0.0001 else "<0.0001")


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


# ----------------------------------------------------------------------------- loading
def frames(recs: list) -> tuple:
    """(episodes, cases) DataFrames from episode records."""
    E, Cs = [], []
    for r in recs:
        C = r["calls"]
        pt = {(c[0], c[1]): c[2] for c in C}
        E.append({"design": r["design"], "model": r["model"], "n": r["n"], "inst": r["inst"], "team": r["team"],
                  "accuracy": r["accuracy"], "cases": len(r["cases"]), "calls": len(C),
                  "prompt": float(np.mean([c[2] for c in C])) if C else np.nan,
                  "prompt_max": max((c[2] for c in C), default=np.nan),
                  "output": float(np.mean([c[3] for c in C])) if C else np.nan,
                  "prompt_total": sum(c[2] for c in C), "output_total": sum(c[3] for c in C),
                  "truncated": sum(1 for c in C if c[4] in TRUNC), "list_usd": r.get("list_usd", 0.0),
                  "api_usd": (r.get("api") or {}).get("cost_usd", 0.0),
                  "rounds": max((c[1] for c in C), default=0) + 1})
        for c in r["cases"]:
            Cs.append({"design": r["design"], "model": r["model"], "n": r["n"], "inst": r["inst"], "team": r["team"],
                       "case": c["case"], "far": bool(c["far"]), "mislead": c["mislead"], "correct": bool(c["correct"]),
                       "sufficient": bool(c["sufficient"]), "n_consistent": c["n_consistent"], "error": c["error"],
                       "round": c["round"], "prompt": pt.get((c["agent"], c["round"]), np.nan),
                       "pos": c["case"] / max(1, r["n"] - 1)})
    return pd.DataFrame(E), pd.DataFrame(Cs)


def load(ep: Path = EP) -> tuple:
    recs = [json.loads(p.read_text()) for p in sorted(ep.glob("*/*/n*/i*_t*.json"))]
    return frames(recs)


def cell_acc(cs: pd.DataFrame) -> pd.DataFrame:
    """accuracy of each cell (design, model, n, inst) over its 64 cases"""
    return cs.groupby(["design", "model", "n", "inst"]).correct.mean().rename("acc").reset_index()


def cell_prompt(ep: pd.DataFrame) -> pd.DataFrame:
    """mean prompt tokens per call of each cell (calls weighted equally)"""
    g = ep.groupby(["design", "model", "n", "inst"])
    return (g.prompt_total.sum() / g.calls.sum()).rename("tokens").reset_index()


# ----------------------------------------------------------------------------- unit values
def x_of(n):
    return np.log2(np.asarray(n, float) / 4.0)


def as_units(df: pd.DataFrame, value: str = "value") -> pd.DataFrame:
    out = pd.DataFrame({"world": "text", "model": df.model.to_numpy(), "seed": df.inst.to_numpy(),
                        "value": df[value].to_numpy(float)})
    return out


def series_slopes(acc: pd.DataFrame, design, minus=None, models=CHEAP) -> pd.DataFrame:
    """per series (model, instance): least-squares slope on x of acc(design) [- acc(minus)]; minus may be 'best' (the
    best local design per size, chosen by pooled mean) or a design."""
    W = acc[acc.model.isin(models)].pivot_table(index=["model", "inst", "n"], columns="design", values="acc")
    if design not in W:
        return pd.DataFrame(columns=["model", "inst", "value"])
    v = W[design].copy()
    if minus == "best":
        b = best_local(acc, models)
        v = v - pd.Series([W.loc[i, b[i[2]]] if b.get(i[2]) in W else np.nan for i in W.index], index=W.index)
    elif minus is not None:
        v = v - W[minus]
    rows = []
    for (m, u), g in v.dropna().groupby(level=[0, 1]):
        ns = g.index.get_level_values(2).to_numpy()
        if len(ns) >= 3:
            rows.append({"model": m, "inst": u, "value": float(np.polyfit(x_of(ns), g.to_numpy(), 1)[0])})
    return pd.DataFrame(rows, columns=["model", "inst", "value"])


def best_local(acc: pd.DataFrame, models=CHEAP) -> dict:
    """size -> the local design with the highest mean accuracy over the models and instances (registered rule)"""
    out = {}
    A = acc[acc.model.isin(models) & acc.design.isin(LOCAL)]
    for n, g in A.groupby("n"):
        means = g.groupby("design").acc.mean()
        out[int(n)] = str(means.idxmax())
    return out


def cell_diff(acc: pd.DataFrame, a, b, n, models=CHEAP, per_cell_max: bool = False) -> pd.DataFrame:
    """per cell (model, instance) at size n: acc(a) - acc(b); a or b may be 'best' (best local design)"""
    A = acc[(acc.n == n) & acc.model.isin(models)].pivot_table(index=["model", "inst"], columns="design", values="acc")
    bl = best_local(acc, models).get(n)

    def col(x):
        if x == "best":
            if per_cell_max:
                return A[[d for d in LOCAL if d in A]].max(axis=1)
            return A[bl] if bl in A else pd.Series(np.nan, index=A.index)
        return A[x] if x in A else pd.Series(np.nan, index=A.index)
    v = (col(a) - col(b)).dropna().rename("value").reset_index()
    return v


# ----------------------------------------------------------------------------- tests
def run_test(units: pd.DataFrame, alt: str, B: int, margin: float = 0.0) -> dict:
    """nc_span.test on unit values (world 'text', seed = instance) against a margin (T4)."""
    if not len(units):
        return None
    d = as_units(units)
    d["value"] = d["value"] - margin
    r = NS.test(d, alt, B)
    for k in ("est", "lo", "hi", "lo2", "hi2", "lmm"):
        r[k] = r[k] + margin
    return r


def two_sided(units: pd.DataFrame, B: int) -> dict:
    if not len(units):
        return None
    g, l_ = run_test(units, "greater", B), run_test(units, "less", B)
    r = dict(g)
    r["p_a"] = min(1.0, 2 * min(g["p_a"], l_["p_a"]))
    r["p_b"] = min(1.0, 2 * min(g["p_b"], l_["p_b"])) if np.isfinite(g["p_b"]) else np.nan
    return r


def t3_rows(acc: pd.DataFrame, tok: pd.DataFrame, models=CHEAP, design="coordinator") -> pd.DataFrame:
    a = acc[(acc.design == design) & acc.model.isin(models)]
    t = tok[(tok.design == design) & tok.model.isin(models)]
    m = a.merge(t, on=["design", "model", "n", "inst"])
    m = m[np.isfinite(m.tokens) & (m.tokens > 0)]
    m["ltok"] = np.log2(m.tokens.to_numpy(float))
    return m


def t3_test(rows: pd.DataFrame, alt: str, B: int) -> dict:
    """coefficient of log2 tokens in acc ~ lt + model fixed effects; (a) bootstrap over instances, (b) mixed model with a
    random intercept for the instance; t reference with instances - 1 degrees of freedom."""
    if len(rows) < 5:
        return None
    d = pd.DataFrame({"world": "text", "model": rows.model.to_numpy(), "seed": rows.inst.to_numpy(),
                      "value": rows.acc.to_numpy(float), "ltok": rows["ltok"].to_numpy(float)})
    models = sorted(d.model.unique())
    X = np.column_stack([d["ltok"].to_numpy()] + [(d.model == m).to_numpy(float) for m in models])
    y = d.value.to_numpy()

    def stat(ix):
        if len(ix) < len(models) + 2 or np.ptp(X[ix, 0]) == 0:
            return np.nan
        return float(np.linalg.lstsq(X[ix], y[ix], rcond=None)[0][0])
    est = stat(np.arange(len(d)))
    bs = NS.boot(d, stat, B)
    bs2 = NS.boot(d, stat, B, seed=1, two_way=True)
    dd = d.copy()
    dd["inst"] = dd.seed.astype(str)
    mm = NS.lmm(dd, "value ~ ltok + C(model)", NS.pick_coef("ltok"))
    df_t = d.seed.nunique() - 1
    p_a = max(((bs >= 0) if alt == "less" else (bs <= 0)).mean(), 1.0 / B) if len(bs) else np.nan
    se = mm["se"]
    if se is None or not np.isfinite(se) or se <= 0:
        p_b = np.nan
    else:
        tt = mm["est"] / se
        p_b = float(stats.t.cdf(tt, df_t) if alt == "less" else stats.t.sf(tt, df_t))
    lo, hi = np.percentile(bs, [2.5, 97.5]) if len(bs) else (np.nan, np.nan)
    lo2, hi2 = np.percentile(bs2, [2.5, 97.5]) if len(bs2) else (np.nan, np.nan)
    return {"units": len(d), "est": est, "lo": float(lo), "hi": float(hi), "lo2": float(lo2), "hi2": float(hi2),
            "p_a": float(p_a), "lmm": mm["est"], "se": se, "df": df_t, "p_b": p_b, "pos": None, "neg": None,
            "ols": mm.get("ols", False)}


def primary(acc, tok, B) -> list:
    out = []
    s1 = series_slopes(acc, "coordinator")
    out.append(("T1", "slope per doubling of the inexpensive coordinator's accuracy < 0", f"{len(s1)} series",
                run_test(s1, "less", B), 0.0))
    c2 = cell_diff(acc, "best", "coordinator", 64)
    out.append(("T2", "64 agents: best local design minus coordinator > 0", f"{len(c2)} cells",
                run_test(c2, "greater", B), 0.0))
    r3 = t3_rows(acc, tok)
    out.append(("T3", "coordinator: accuracy on log2 prompt tokens per call (model fixed effects) < 0",
                f"{len(r3)} cells", t3_test(r3, "less", B), 0.0))
    c4 = cell_diff(acc, "coordinator", "best", 4)
    out.append(("T4", "4 agents: coordinator minus best local design > -0.05 (non-inferiority)", f"{len(c4)} cells",
                run_test(c4, "greater", B, margin=MARGIN), MARGIN))
    return out


def verdict(r, ha, hb, alt, margin=0.0) -> str:
    if r is None:
        return "not run"
    ok_dir = (r["est"] < margin) if alt == "less" else (r["est"] > margin)
    if ha < 0.05 and hb < 0.05 and ok_dir:
        return "supported"
    if ha < 0.05 and ok_dir:
        return "bootstrap only"
    return "not supported"


def secondary(acc, tok, cs, B) -> list:
    out = []
    for m in CHEAP:
        lab = MLABEL[m]
        s = series_slopes(acc, "coordinator", models=[m])
        out.append((f"S1-T1-{lab}", f"{lab}: slope per doubling of the coordinator < 0 (bootstrap only)",
                    s, "less", True, 0.0))
        c = cell_diff(acc, "best", "coordinator", 64, models=[m])
        out.append((f"S1-T2-{lab}", f"{lab}, 64 agents: best local minus coordinator > 0 (bootstrap only)",
                    c, "greater", True, 0.0))
        c = cell_diff(acc, "coordinator", "best", 4, models=[m])
        out.append((f"S1-T4-{lab}", f"{lab}, 4 agents: coordinator minus best local > -0.05 (bootstrap only)",
                    c, "greater", True, MARGIN))
    for n in (64, 4):
        out.append((f"S2-board-{n}", f"{n} agents: board minus coordinator (two-sided)",
                    cell_diff(acc, "board", "coordinator", n), "two", False, 0.0))
    for d in ("board", "neighbour", "threshold", "solitary"):
        out.append((f"S2-slope-{d}", f"slope per doubling of {DLABEL[d]} (two-sided)", series_slopes(acc, d), "two",
                    False, 0.0))
    for n in (8, 16, 32):
        out.append((f"S2-best-{n}", f"{n} agents: best local design minus coordinator (two-sided)",
                    cell_diff(acc, "best", "coordinator", n), "two", False, 0.0))
    out.append(("S2-P1", "slope per doubling of coordinator minus best local design < 0",
                series_slopes(acc, "coordinator", "best"), "less", False, 0.0))
    out.append(("S2-T2-max", "64 agents: per-cell best local design minus coordinator > 0 (sensitivity)",
                cell_diff(acc, "best", "coordinator", 64, per_cell_max=True), "greater", False, 0.0))
    out.append(("S2-T4-max", "4 agents: coordinator minus per-cell best local design > -0.05 (sensitivity)",
                cell_diff(acc, "coordinator", "best", 4, per_cell_max=True), "greater", False, MARGIN))
    rf = reading_cells(cs)
    W = rf[(rf.n == 64) & rf.model.isin(CHEAP)].pivot_table(index=["model", "inst"], columns="design", values="rfail")
    if "coordinator" in W and "board" in W:
        v = (W["coordinator"] - W["board"]).dropna().rename("value").reset_index()
        out.append(("S3-read-64", "64 agents: reading failure of coordinator minus board (two-sided)", v, "two", False,
                    0.0))
    res = []
    for name, desc, units, alt, boot_only, margin in out:
        if units is None or not len(units):
            res.append((name, desc, units, None, boot_only))
            continue
        r = two_sided(units, B) if alt == "two" else run_test(units, alt, B, margin=margin)
        r["alt"] = alt
        r["margin"] = margin
        res.append((name, desc, units, r, boot_only))
    return res


def reading_cells(cs: pd.DataFrame) -> pd.DataFrame:
    g = cs.groupby(["design", "model", "n", "inst"])
    suff = g.sufficient.mean().rename("suff")
    s = cs[cs.sufficient].groupby(["design", "model", "n", "inst"])
    acc_s = s.correct.mean().rename("acc_suff")
    out = pd.concat([suff, acc_s], axis=1).reset_index()
    out["rfail"] = 1.0 - out["acc_suff"]
    return out


def mean_ci(units: pd.DataFrame, B: int) -> tuple:
    if units is None or not len(units):
        return (np.nan, np.nan, np.nan)
    d = as_units(units)
    v = d.value.to_numpy(float)
    bs = NS.boot(d, lambda ix: float(v[ix].mean()) if len(ix) else np.nan, B)
    return (float(v.mean()),) + (tuple(np.percentile(bs, [2.5, 97.5])) if len(bs) else (np.nan, np.nan))


def argon_rows(acc, B) -> list:
    """S6: per instance, Argon minus the cheap arms averaged over their models."""
    rows = []
    A = acc.pivot_table(index=["design", "model", "n"], columns="inst", values="acc")
    for n in SIZES:
        if ("coordinator", ARGON, n) not in A.index:
            continue
        arg = A.loc[("coordinator", ARGON, n)]
        cheap_coord = acc[(acc.design == "coordinator") & acc.model.isin(CHEAP) & (acc.n == n)].groupby("inst").acc.mean()
        bl = best_local(acc).get(n)
        cheap_best = acc[(acc.design == bl) & acc.model.isin(CHEAP) & (acc.n == n)].groupby("inst").acc.mean()
        for lab, ref in (("Argon coordinator", None), ("minus inexpensive coordinators", cheap_coord),
                         (f"minus best local design of the inexpensive models ({DLABEL.get(bl, bl)})", cheap_best)):
            v = arg if ref is None else (arg - ref)
            v = v.dropna()
            u = pd.DataFrame({"model": ARGON, "inst": v.index, "value": v.to_numpy()})
            rows.append((n, lab, mean_ci(u, B), len(u)))
    if ("neighbour", ARGON, 64) in A.index and ("coordinator", ARGON, 64) in A.index:
        v = (A.loc[("neighbour", ARGON, 64)] - A.loc[("coordinator", ARGON, 64)]).dropna()
        u = pd.DataFrame({"model": ARGON, "inst": v.index, "value": v.to_numpy()})
        r = two_sided(u, B)
        rows.append((64, "Argon neighbour exchange minus Argon coordinator (two-sided p(a), p(b): "
                         f"{pfmt(r['p_a'])}, {pfmt(r['p_b'])})", (r["est"], r["lo"], r["hi"]), len(u)))
    return rows


# ----------------------------------------------------------------------------- the section
def build(ep: pd.DataFrame, cs: pd.DataFrame, B: int) -> str:
    acc = cell_acc(cs)
    tok = cell_prompt(ep)
    P = primary(acc, tok, B)
    ha = NS.holm([r[3]["p_a"] if r[3] else np.nan for r in P])
    hb = NS.holm([r[3]["p_b"] if r[3] else np.nan for r in P])
    alts = {"T1": "less", "T2": "greater", "T3": "less", "T4": "greater"}
    V = {r[0]: verdict(r[3], ha[i], hb[i], alts[r[0]], r[4]) for i, r in enumerate(P)}
    bl = best_local(acc)
    L = [HEAD, ""]
    L.append(
        "Pre-registered in paper_nc/notes/prereg_text_task.md (written 2026-11-04 02:10 UTC and pushed at 02:11 UTC in "
        "commit 1d66f20, before any language-model episode; amendments in its section 11). Code: textenv/cases.py "
        "(generator, layout, ground-truth solver), textenv/team.py (designs, prompts, reading and scoring), "
        "scripts/nc_text_run.py (runner, spend ledger, budget rule), scripts/nc_text.py (this analysis), "
        "tests/test_text.py; episodes in experiments/nc/text_task/episodes. Task: a team of N agents on a ring (N = 4, 8, "
        "16, 32, 64) works on N theft cases, one per agent; in each case one of four suspects is guilty, and the evidence "
        "is six short natural-language documents (a scene clue, a search or register inventory in which the clue item "
        "belongs to the culprit and a decoy, three alibi records for the innocents, and one unreliable statement: the "
        "culprit's unconfirmed alibi or an accusation of an innocent), drawn from templates with paraphrase variety. "
        "Each agent holds six documents (two of its own case and two of each neighbour's); no single agent's documents "
        "settle any case, and in a quarter of the cases from N = 8 two documents lie N/2 - 1 steps away on the ring. "
        "Designs: coordinator (one call reads every document and answers every case), board (every agent reads every "
        "document and answers its own case), neighbour exchange (documents passed to ring neighbours for two rounds, "
        "then each answers its own case), threshold (an agent answers once its reliable evidence rules out the other "
        "suspects, otherwise asks for the documents one and then two steps away), solitary. Six task instances (seeds "
        "0-2, two task sets each) of 64 cases per size; models Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B "
        "(the span study's routes and settings), and Gemini 4 Argon by the budget rule. Accuracy = share of cases "
        "answered with the culprit. Best local design at each size (registered rule: highest mean over models and "
        "instances among neighbour, threshold and solitary): "
        + ", ".join(f"{n} agents {DLABEL.get(bl.get(n), '-')}" for n in SIZES) + ".")
    L.append("")
    # summary
    m3 = acc[acc.model.isin(CHEAP)].groupby(["design", "n"]).acc.mean()

    def g(d, n):
        return m3.get((d, n), np.nan)
    summ = ["### Summary", ""]
    parts = []
    for i, (name, desc, units, r, margin) in enumerate(P):
        if r is None:
            parts.append(f"{name} not run")
            continue
        parts.append(f"{name} {s3(r['est'])} [{s3(r['lo'])}, {s3(r['hi'])}] ({V[name]}; Holm p(a) {pfmt(ha[i])}, "
                     f"p(b) {pfmt(hb[i])})")
    summ.append("Pre-registered primary tests: " + "; ".join(parts) + ". Accuracy with 4 and 64 agents (mean of the "
                "three cheap models): " + "; ".join(f"{DLABEL[d]} {f3(g(d, 4))} and {f3(g(d, 64))}" for d in DESIGNS)
                + ".")
    ar = acc[(acc.model == ARGON) & (acc.design == "coordinator")].groupby("n").acc.mean()
    if len(ar):
        summ.append("Gemini 4 Argon coordinator: " + ", ".join(f"{n} agents {f3(ar.get(n, np.nan))}" for n in SIZES
                                                               if n in ar.index) + ".")
    L += summ + [""]
    # primary table
    L += ["### Pre-registered primary tests", "",
          "One-sided tests. (a) cluster bootstrap over the six task instances (models fixed; 10000 resamples). (b) mixed "
          "model of the unit values with a random intercept for the instance and fixed model effects (least squares where "
          "the random intercept is not identifiable), t reference with 5 degrees of freedom. Holm within each method over "
          "T1-T4. Supported: both Holm-adjusted p values below 0.05 with the estimate in the predicted direction (beyond "
          "the margin for T4). Units: series = model and instance over the five sizes; cells = model and instance at one "
          "size; T3 uses the 90 coordinator cells. Accuracy as a share (0 to 1); slopes per doubling of the team.", ""]
    rows = []
    for i, (name, desc, units, r, margin) in enumerate(P):
        if r is None:
            rows.append([name, desc, units, "-", "-", "-", "-", "-", "-", "-", "-", "not run"])
            continue
        fa = "-" if r["pos"] is None else (f"{r['pos']} / {r['neg']}" if alts[name] == "greater" and margin == 0 else
                                          f"{r['neg']} / {r['pos']}" if alts[name] == "less" else
                                          f"{r['pos']} / {r['neg']} (vs margin)")
        rows.append([name, desc, units, f"{s3(r['est'])} [{s3(r['lo'])}, {s3(r['hi'])}]", f"[{s3(r['lo2'])}, {s3(r['hi2'])}]",
                     fa, pfmt(r["p_a"]), pfmt(ha[i]), f"{s3(r['lmm'])} ({f3(r['se'])}), {r['df']}" +
                     (" OLS" if r.get("ols") else ""), pfmt(r["p_b"]), pfmt(hb[i]), V[name]])
    L += md_table(["test", "prediction", "units", "estimate [95% CI]", "two-way CI", "for / against", "p(a)",
                   "Holm p(a)", "model estimate (SE), df", "p(b)", "Holm p(b)", "verdict"], rows) + [""]
    # secondary
    S = secondary(acc, tok, cs, B)
    L += ["### Secondary tests (no correction)", "",
          "Same methods; two-sided where marked (p = twice the smaller one-sided p). Per-model rows use the bootstrap only.",
          ""]
    rows = []
    for name, desc, units, r, boot_only in S:
        if r is None:
            rows.append([name, desc, "-", "-", "-", "-", "-"])
            continue
        fa = (f"{r['pos']} + / {r['neg']} -" if r["alt"] == "two" else
              (f"{r['pos']} / {r['neg']}" if r["alt"] == "greater" else f"{r['neg']} / {r['pos']}"))
        if r["margin"] != 0:
            fa += " (sign vs margin)"
        rows.append([name, desc, f"{len(units)}", f"{s3(r['est'])} [{s3(r['lo'])}, {s3(r['hi'])}]", fa, pfmt(r["p_a"]),
                     "-" if boot_only else pfmt(r["p_b"])])
    L += md_table(["test", "comparison", "units", "estimate [95% CI]", "for / against", "p(a)", "p(b)"], rows) + [""]
    # accuracy table
    L += ["### Accuracy by design and team size", "",
          "Share of cases answered correctly (64 cases per instance and size; six instances). Mean of the three cheap "
          "models and per model. Slope: mean over series (model, instance) of the least-squares slope on log2(N / 4), per "
          "doubling, with the 95% cluster-bootstrap interval. Information ceiling: the oracle policy's accuracy (answers "
          "from the reliable documents the design's call reads; dry run, no model).", ""]
    dry = json.loads(DRY.read_text()) if DRY.exists() else {"ceiling": {}}
    rows = []
    for d in DESIGNS:
        for m in [MEAN3] + CHEAP + [ARGON]:
            ms = CHEAP if m == MEAN3 else [m]
            a = acc[(acc.design == d) & acc.model.isin(ms)]
            if not len(a):
                continue
            vals = [a[a.n == n].groupby("model").acc.mean().mean() if (a.n == n).any() else np.nan for n in SIZES]
            if m == ARGON:
                sl = series_slopes(acc, d, models=[ARGON])
            else:
                sl = series_slopes(acc, d, models=ms)
            e, lo, hi = mean_ci(sl, B) if len(sl) else (np.nan, np.nan, np.nan)
            rows.append([DLABEL[d], m if m == MEAN3 else MLABEL[m]] + [f3(v) for v in vals] +
                        [f"{s3(e)} [{s3(lo)}, {s3(hi)}]" if np.isfinite(e) else "-"])
        rows.append([DLABEL[d], "information ceiling (no model)"] +
                    [f3(dry["ceiling"].get(f"{d}|{n}", np.nan)) for n in SIZES] + ["-"])
    L += md_table(["design", "model", "4 agents", "8 agents", "16 agents", "32 agents", "64 agents",
                   "slope per doubling [95% CI]"], rows) + [""]
    # far and local cases
    L += ["### Far and local cases", "",
          "Accuracy on local cases (all documents within one ring step of home) and far cases (two documents N/2 - 1 steps "
          "away), from 8 agents, mean of the three cheap models.", ""]
    rows = []
    cc = cs[cs.model.isin(CHEAP) & (cs.n >= 8)]
    for d in DESIGNS:
        r_ = [DLABEL[d]]
        for n in SIZES[1:]:
            x = cc[(cc.design == d) & (cc.n == n)]
            loc = x[~x.far].groupby("model").correct.mean().mean() if len(x) else np.nan
            far = x[x.far].groupby("model").correct.mean().mean() if len(x) else np.nan
            r_.append(f"{f3(loc)} / {f3(far)}")
        rows.append(r_)
    L += md_table(["design", "8 agents (local / far)", "16 agents", "32 agents", "64 agents"], rows) + [""]
    # coordinator and prompt length
    L += ["### Coordinator accuracy and prompt length", "",
          "Per model and size: mean prompt tokens per coordinator call and accuracy (mean of six instances, 95% bootstrap "
          "interval over instances). Exponent: least-squares slope of log2 mean prompt tokens on log2 N.", ""]
    rows = []
    for m in CHEAP + [ARGON]:
        for n in SIZES:
            a = acc[(acc.design == "coordinator") & (acc.model == m) & (acc.n == n)]
            t = tok[(tok.design == "coordinator") & (tok.model == m) & (tok.n == n)]
            if not len(a):
                continue
            u = pd.DataFrame({"model": m, "inst": a.inst.to_numpy(), "value": a.acc.to_numpy()})
            e, lo, hi = mean_ci(u, B)
            rows.append([MLABEL[m], n, f"{t.tokens.mean():.0f}", f"{f3(e)} [{f3(lo)}, {f3(hi)}]"])
    L += md_table(["model", "agents", "prompt tokens per call", "accuracy [95% CI]"], rows) + [""]
    expo = []
    for m in CHEAP + [ARGON]:
        t = tok[(tok.design == "coordinator") & (tok.model == m)].groupby("n").tokens.mean()
        if len(t) >= 2:
            expo.append(f"{MLABEL[m]} {np.polyfit(np.log2(t.index.to_numpy(float)), np.log2(t.to_numpy()), 1)[0]:.2f}")
    L += ["Prompt-token exponent in N of the coordinator: " + ", ".join(expo) + ".", ""]
    # Argon
    AR = argon_rows(acc, B)
    if AR:
        L += ["### Gemini 4 Argon (descriptive)", "",
              "Per instance; the inexpensive arms are averaged over their three models in each instance; 95% bootstrap "
              "intervals over instances.", ""]
        L += md_table(["agents", "quantity", "estimate [95% CI]", "instances"],
                      [[n, lab, f"{s3(e[0]) if 'minus' in lab else f3(e[0])} [{s3(e[1]) if 'minus' in lab else f3(e[1])}, "
                                f"{s3(e[2]) if 'minus' in lab else f3(e[2])}]", k] for n, lab, e, k in AR]) + [""]
    # reading
    rf = reading_cells(cs)
    L += ["### Reading failures", "",
          "Per design and size (mean over models): the share of cases whose answering call read documents that settle the "
          "case (sufficient), the accuracy on those cases, and the reading failure (1 - that accuracy: the evidence was in "
          "the prompt but the answer was wrong). For the coordinator and the board every case is settled by the prompt.", ""]
    rows = []
    for m in [MEAN3] + [ARGON]:
        ms = CHEAP if m == MEAN3 else [m]
        for d in DESIGNS:
            x = rf[(rf.design == d) & rf.model.isin(ms)]
            if not len(x):
                continue
            cells = []
            for n in SIZES:
                y = x[x.n == n]
                if not len(y):
                    cells.append("-")
                    continue
                suff = y.groupby("model").suff.mean().mean()
                rfl = y.groupby("model").rfail.mean().mean() if y.rfail.notna().any() else np.nan
                cells.append(f"{f3(suff)} / {f3(rfl)}")
            rows.append([DLABEL[d], m if m == MEAN3 else MLABEL[m]] + cells)
    L += md_table(["design", "model", "4 agents (sufficient / reading failure)", "8 agents", "16 agents", "32 agents",
                   "64 agents"], rows) + [""]
    rows = []
    for m in CHEAP + [ARGON]:
        x = rf[(rf.design == "coordinator") & (rf.model == m)]
        if len(x):
            rows.append([MLABEL[m]] + [f3(x[x.n == n].rfail.mean()) if (x.n == n).any() else "-" for n in SIZES])
    L += ["Coordinator reading failure by model:", ""]
    L += md_table(["model", "4 agents", "8 agents", "16 agents", "32 agents", "64 agents"], rows) + [""]
    # error types
    L += ["### Error types", "",
          "Share of all cases (mean of the three cheap models) answered with the decoy (shares the clue item; has an alibi), "
          "the accused innocent (accusation cases), another innocent, a name of another case (cross), no readable name "
          "(invalid) or no answer line (missing).", ""]
    kinds = ["correct", "decoy", "accused", "other", "cross", "invalid", "missing"]
    rows = []
    for m in [MEAN3, ARGON]:
        ms = CHEAP if m == MEAN3 else [m]
        for d in DESIGNS:
            for n in (4, 16, 64):
                x = cs[(cs.design == d) & cs.model.isin(ms) & (cs.n == n)]
                if not len(x):
                    continue
                sh = x.groupby("model").error.value_counts(normalize=True).unstack(fill_value=0.0).mean()
                rows.append([DLABEL[d], m if m == MEAN3 else MLABEL[m], n] + [f3(sh.get(k, 0.0)) for k in kinds])
    L += md_table(["design", "model", "agents"] + kinds, rows) + [""]
    # tokens and cost
    L += ["### Tokens and cost", "",
          "Per episode (one team of N agents with N cases): calls, mean prompt and output tokens per call (output includes "
          "reasoning), list price (US$; cached calls priced as made; Argon US$2 / US$10 per million tokens), list price per "
          "case and truncated replies per 1,000 calls; mean over episodes, then over the three cheap models.", ""]
    rows = []
    for m in [MEAN3] + CHEAP + [ARGON]:
        ms = CHEAP if m == MEAN3 else [m]
        for d in DESIGNS:
            for n in SIZES:
                x = ep[(ep.design == d) & ep.model.isin(ms) & (ep.n == n)]
                if not len(x):
                    continue
                gm = x.groupby("model")
                calls = gm.calls.mean().mean()
                pt = (gm.prompt_total.sum() / gm.calls.sum()).mean()
                ot = (gm.output_total.sum() / gm.calls.sum()).mean()
                usd = gm.list_usd.mean().mean()
                trunc = (gm.truncated.sum() / gm.calls.sum()).mean() * 1000
                rows.append([DLABEL[d], m if m == MEAN3 else MLABEL[m], n, f"{calls:.1f}", f"{pt:.0f}", f"{ot:.0f}",
                             f"{usd:.4f}", f"{usd / n:.5f}", f"{trunc:.1f}"])
    L += md_table(["design", "model", "agents", "calls per episode", "prompt tokens per call", "output tokens per call",
                   "list price per episode", "list price per case", "truncated per 1,000 calls"], rows) + [""]
    th = ep[(ep.design == "threshold") & ep.model.isin(CHEAP)]
    if len(th):
        r0 = cs[(cs.design == "threshold") & cs.model.isin(CHEAP)]
        L += ["Threshold rounds (share of cases answered at round 0 / 1 / 2, mean of the cheap models): " +
              ", ".join(f"{n} agents " + " / ".join(f3(r0[r0.n == n].groupby('model')['round'].apply(lambda s: (s == k).mean()).mean())
                                                    for k in (0, 1, 2)) for n in SIZES if (r0.n == n).any()) + ".", ""]
    # no-model references
    if DRY.exists():
        L += ["### No-model references (dry run)", "",
              "Random answers and two mention-count heuristics with every document of the team (the suspect named in the "
              "most, or the fewest, documents); no language model. Chance is 0.25.", ""]
        rows = [[n, f3(dry["random"].get(f"coordinator|{n}", np.nan)), f3(dry["heuristic"][str(n)]["most"]),
                 f3(dry["heuristic"][str(n)]["least"])] for n in SIZES]
        L += md_table(["agents", "random", "most-mentioned", "least-mentioned"], rows) + [""]
    # exploratory
    L += ["### Exploratory (added before the results were seen; not pre-registered tests)", "",
          "Coordinator accuracy by the position of a case in its roster (first, middle and last thirds), mean of the three "
          "cheap models, 32 and 64 agents.", ""]
    rows = []
    for n in (32, 64):
        x = cs[(cs.design == "coordinator") & cs.model.isin(CHEAP) & (cs.n == n)]
        if len(x):
            th_ = pd.cut(x.pos, [-0.01, 1 / 3, 2 / 3, 1.01], labels=["first", "middle", "last"])
            v = x.groupby([th_, "model"], observed=False).correct.mean().groupby(level=0, observed=False).mean()
            rows.append([n] + [f3(v.get(k, np.nan)) for k in ("first", "middle", "last")])
    L += md_table(["agents", "first third", "middle third", "last third"], rows) + [""]
    L += posthoc_lines(cs)
    # spend
    L += spend_lines()
    return "\n".join(L) + "\n"


def generator_cues() -> dict:
    """Post hoc (amendment A3): properties of the generator, counted over every case of the study."""
    from natureswarm.textenv import cases as TC
    tot = st = shared = far = far_cue = 0
    for n in SIZES:
        for i in TC.INSTANCES:
            for t in TC.teams_for(n, i):
                tm = TC.make_team(n, i, t)
                for c in tm.cases:
                    tot += 1
                    s = [d for d in tm.case_docs(c.idx) if not d.reliable][0]
                    st += int(c.culprit in s.mentions and (s.kind == "claim" or s.mentions[0] != c.culprit))
                    shared += int(sorted(j for j in range(4) if c.items[j] == c.item) == sorted([c.culprit, c.decoy]))
                    if c.far:
                        far += 1
                        loc = [d for d in tm.case_docs(c.idx) if not d.far]
                        kinds = {d.kind for d in loc}
                        far_cue += int(("inventory" in kinds and any(d.kind == "alibi" and d.alibi == c.decoy
                                                                       for d in loc)) or any(not d.reliable for d in loc))
    return {"cases": tot, "statement": st, "shared": shared, "far": far, "far_cue": far_cue}


def posthoc_lines(cs: pd.DataFrame) -> list:
    """Exploratory, added after the results were seen (amendment A3): cues in the generator and far-case accuracy."""
    g = generator_cues()
    L = ["### Exploratory, added after the results were seen: cues in the generator", "",
         f"By construction the unreliable statement names the culprit in every case ({g['statement']} of {g['cases']}: "
         "the culprit makes the unconfirmed claim, or is the person the accusation clears), and the inventory lists the "
         f"clue item as the one item two suspects share (the culprit and the decoy; {g['shared']} of {g['cases']}). The "
         "ground-truth solver and the information ceilings give these cues no weight. A reader who uses them can settle "
         f"every far case from the four documents near home ({g['far_cue']} of {g['far']}: with the inventory near home, "
         "the shared item and the decoy's alibi; with the clue near home, the statement), so the solver-based ceilings of "
         "the local designs (0.85-0.91) understate what their text allows. Gemini 4 Argon's neighbour exchange used them "
         "(its replies name the shared item as the likely item from the scene and the suspect with only an unreliable "
         "alibi); the cheap models did not (below). The paired primary comparisons are unaffected (every design read the "
         "same documents), but a template-aware rule without a language model could answer these cases from the "
         "statement alone.", "",
         "Accuracy on local and far cases with 64 agents (far cases: two documents 31 steps from home).", ""]
    rows = []
    for m in CHEAP + [ARGON]:
        for d in ("coordinator", "board", "neighbour", "threshold", "solitary"):
            x = cs[(cs.design == d) & (cs.model == m) & (cs.n == 64)]
            if not len(x):
                continue
            rows.append([MLABEL[m], DLABEL[d], f3(x[~x.far].correct.mean()), f3(x[x.far].correct.mean()),
                         int(x.far.sum())])
    L += md_table(["model", "design", "local cases", "far cases", "far cases (n)"], rows) + [""]
    return L


def spend_lines() -> list:
    if not LEDGER.exists():
        return []
    R = [json.loads(x) for x in LEDGER.read_text().splitlines() if x.strip()]
    E = [r for r in R if r.get("row") == "episode"]
    F = [r for r in R if r.get("row") == "failed_attempt"]
    tot = sum(r["api_usd"] for r in E) + sum(r.get("api_usd", 0.0) for r in F)
    by = Counter()
    lst = Counter()
    cnt = Counter()
    for r in E:
        k = (r.get("stage", ""), MLABEL.get(r["model"], r["model"]))
        by[k] += r["api_usd"]
        lst[k] += r["list_usd"]
        cnt[k] += 1
    L = ["### Spend", "",
         f"Live API spend in the ledger (experiments/nc/text_task/spend.jsonl): US${tot:.3f} of the US$80 cap "
         f"({len(E)} episodes; {len(F)} failed attempts costing US${sum(r.get('api_usd', 0.0) for r in F):.3f}). "
         "List price counts cached calls as made.", ""]
    keyf = lambda r: (r["model"], r["design"], r["n"], r["inst"], r["team"])
    dup = Counter(keyf(r) for r in E)
    dups = [k for k, v in dup.items() if v > 1]
    if dups:
        what = Counter((MLABEL.get(k[0], k[0]), k[2]) for k in dups)
        extra = sum(sorted(r["api_usd"] for r in E if keyf(r) == k)[0] for k in dups)
        L += ["Episodes that ran twice (amendment A3: two processes of one model started the same episode at the same time; "
              "the run that finished later is the one on disk, chosen by finish time, not by outcome): "
              + ", ".join(f"{m} with {n} agents {v}" for (m, n), v in sorted(what.items()))
              + f"; the cheaper run of each pair cost US${extra:.3f}. Ledger rows count both runs.", ""]
    L += md_table(["stage", "model", "episodes", "API spend (US$)", "list price (US$)"],
                  [[k[0], k[1], cnt[k], f"{by[k]:.3f}", f"{lst[k]:.3f}"] for k in sorted(by)]) + [""]
    return L


# ----------------------------------------------------------------------------- writing (append only)
def append_section(text: str, path: Path = OUT_MD):
    """Append the section at the end of the file (re-read just before). If the file's last section is already this
    section, it is replaced by the new version; nothing else is touched."""
    cur = path.read_text()
    i = cur.rfind("\n" + HEAD + "\n")
    if i >= 0 and cur.find("\n## ", i + 1) < 0:
        new = cur[:i + 1] + text
        path.write_text(new)
        return "replaced"
    with open(path, "a") as fh:
        fh.write(("\n" if not cur.endswith("\n") else "") + "\n" + text)
    return "appended"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    ep, cs = load()
    text = build(ep, cs, a.boot)
    if a.print:
        print(text)
    if not a.no_md:
        print(append_section(text), "section", HEAD, "in", OUT_MD)


if __name__ == "__main__":
    main()
