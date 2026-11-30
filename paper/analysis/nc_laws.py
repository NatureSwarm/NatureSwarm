#!/usr/bin/env python3
"""Laws of span of control, time and selection: model comparison and validation on stored data (no model call).

Deterministic analyses of stored episodes (no language-model call, no API cost; fixed resampling seeds):

data     one table of every stored D(N) point of a centre (the coordinator's score minus the best decentralized design)
         with its ingredients per coordinator call: the span study (three inexpensive models, two worlds, 8-128 drones),
         check A and the frontier-span study (Gemini 4 Argon, 8-1,024 drones, the comparator with contact-relay Mosaic),
         Gemini 3.6 Flash and the four calibrated and two tested models of the second out-of-sample test, the planner-
         tool, state-table, sharded, two-level and batched coordinators, and the text task (4-64 agents) as a second
         domain; prompt tokens L, orders per call B, output tokens, order quality and its error shares, latency.
span     candidate forms of D(N) (the log-linear law T1, a power law with a shared exponent, a straight line in N, a
         saturating form in log N, a two-regime form, a shared slope with model intercepts, a hierarchical slope
         predicted by a measured covariate of the model, and a mechanistic two-step law: order errors on log prompt
         tokens per model, score loss per unit of order error shared across models), each validated by
         leave-one-model-out prediction and by extrapolation in N (fit on 8-32 or 8-64 drones, predict the larger sizes,
         including Argon at 128-1,024); ranked by predictive error.
time     the time term: per-call latency from the measured call speeds, T = overhead + L / prefill + O / decode; the
         coordinator's ticks per call; a waiting-share law W fitted on the stored realistic-constraint cells; the score
         loss under the constraints as a function of W, with leave-one-out errors; the combined law
         S_centre(N, model, time) tested against every stored realistic-constraint cell.
predict  the combined law's predictions for the pre-registered real-time study (Gemini 4 Argon flat coordinator and a
         deepened hierarchy, rt-clustered and rt-wildfire, 16-256 drones; contact-relay Mosaic and threshold2) and the
         crossing size N* with a prediction interval from the validation errors; written to
         registrations/law_predictions_realtime.md and experiments/nc/laws/predictions_realtime.json.
select   the selection law T3 against alternatives (a rank-based tournament response, measured relatedness, the
         realized variances of each generation), premise-team and evolution-episode coefficients cross-validated, and
         the frontier-model group-selection study.
md       the section appended at the end of experiments/RESULTS_NC.md, figure data and experiments/nc/laws/summary.md.

  python3 scripts/nc_laws.py data | span | time | predict | select | md | all [--boot 1000] [--no-md]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import glob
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
warnings.filterwarnings("ignore")

OUT = ROOT / "experiments/nc/laws"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
PRED_MD = ROOT / "paper_nc/notes/law_predictions_realtime.md"
PRED_JSON = OUT / "predictions_realtime.json"
HEAD = ("## Laws of span of control, time and selection: model comparison and validation (stored data; exploratory, "
        "with the real-time predictions registered before their test)")
RAW, TAB, SHD, TOOL, H2, BAT = "hierarchy", "centre-table", "centre-shard", "centre-tool", "hierarchy2", "centre-batched"
THR, MOS, BEE, CON, MCF = "threshold2-v2", "roost-v1", "bee", "mosaic-11101-con-f0", "mosaic-11101-con-f10"
CHEAP = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b"]
ARGON_OR, ARGON_G = "or/google/gemini-4-argon", "gemini-4-argon"
ARGON = "Gemini 4 Argon"
MLAB = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
        "or/openai/gpt-oss-20b": "gpt-oss 20B", ARGON_OR: ARGON, ARGON_G: ARGON,
        "or/google/gemini-3.6-flash": "Gemini 3.6 Flash", "or/google/gemini-2.5-flash": "Gemini 2.5 Flash",
        "or/meta-llama/llama-4-maverick": "Llama 4 Maverick", "or/mistralai/mistral-medium-3.1": "Mistral Medium 3.1",
        "or/openai/gpt-oss-120b": "gpt-oss 120B"}
DLAB = {RAW: "raw-report coordinator", TAB: "state-table coordinator", SHD: "sharded coordinator",
        TOOL: "planner-tool coordinator", H2: "two-level coordinator", BAT: "batched coordinator"}
# list prices (US$ per million input / output tokens) for the price-tier covariate
PRICE = {"gemini-2.5-flash-lite": (0.10, 0.40), "gemini-3.1-flash-lite": (0.25, 1.50),
         "or/openai/gpt-oss-20b": (0.03, 0.14), ARGON: (2.00, 10.00), "Gemini 3.6 Flash": (0.75, 3.75),
         "or/google/gemini-2.5-flash": (0.30, 2.50), "or/meta-llama/llama-4-maverick": (0.15, 0.60),
         "or/mistralai/mistral-medium-3.1": (0.40, 2.00), "or/openai/gpt-oss-120b": (0.05, 0.25)}
SEEDS = (0, 1, 2)
Z95 = 1.959963984540054


# ============================================================================= formatting
def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def f2(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.2f}"


def md_table(head, rows):
    return (["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def x8(n):
    return np.log2(np.asarray(n, float) / 8.0)


# ============================================================================= 1. the D(N) table
def _latency_index() -> dict:
    """{(world, n, design, model, seed): (mean latency of uncached centre calls (s), uncached calls)} from the raw
    call rows [i, tick, agent, prompt, output, finish, cached, latency_s, budget] of every span-world episode store."""
    out = {}
    dirs = ["span", "strong_checks/span", "span_theory/span", "span_theory2/span", "frontier_span/span", "centre/span",
            "planner_tool/span", "batched_centre/span", "competent_centre/span"]
    for d in dirs:
        for f in glob.glob(str(ROOT / "experiments/nc" / d / "rescue/*/*/*/s*.json")):
            try:
                r = json.loads(Path(f).read_text())
            except (json.JSONDecodeError, OSError):
                continue
            C = [c for c in (r.get("calls") or []) if len(c) > 7 and c[2] < 0 and not c[6]]
            if not C:
                continue
            k = (r["world"], int(r["n"]), r["design"], r["model"], int(r["seed"]))
            out[k] = (float(np.mean([c[7] for c in C])), len(C))
    return out


def span_cells() -> pd.DataFrame:
    """One row per centre episode (cell: series, world, N, seed) with the centre's score, the comparator's score, D and
    the per-call ingredients."""
    import nc_frontier_span as FS
    import nc_planner_tool as P
    import nc_span_theory2_run as T2
    al, cl = T2.load_all()
    lat = _latency_index()
    dec = cl[((cl.design.isin([RAW, TAB, TOOL])) & (cl.agent == -1)) | ((cl.design.isin([SHD, H2])) & (cl.agent <= -2))]
    dec = dec[dec.ready > 0]
    key = ["world", "n", "design", "model", "seed"]
    perc = dec.groupby(key).agg(B=("ready", "mean"), L=("prompt", "mean"), O=("out", "mean"),
                                calls_dec=("ready", "size")).reset_index()
    rows = []

    def add(series, study, model, design, comp_rule, cur, src_al, perc_df):
        for (w, n, s), (cv, bv) in cur.items():
            e = src_al[(src_al.world == w) & (src_al.n == n) & (src_al.design == design) & (src_al.model == model)
                       & (src_al.seed == s)]
            p = perc_df[(perc_df.world == w) & (perc_df.n == n) & (perc_df.design == design)
                        & (perc_df.model == model) & (perc_df.seed == s)]
            e0 = e.iloc[0] if len(e) else None
            lt = lat.get((w, n, design, model, s), (np.nan, 0))
            rows.append({"series": series, "study": study, "model": MLAB.get(model, model), "model_id": model,
                         "design": design, "comparator": comp_rule, "world": w, "n": int(n), "seed": int(s),
                         "S_c": cv, "S_b": bv, "D": cv - bv,
                         "L": float(p.L.iloc[0]) if len(p) else (float(e0.in_coord) if e0 is not None else np.nan),
                         "B": float(p.B.iloc[0]) if len(p) else np.nan,
                         "O": float(p.O.iloc[0]) if len(p) else (float(e0.out_coord) if e0 is not None else np.nan),
                         "quality": float(e0.quality) if e0 is not None else np.nan,
                         "dup": float(e0.dup_ord) if e0 is not None else np.nan,
                         "stale": float(e0.stale_ord) if e0 is not None else np.nan,
                         "far": float(e0.far_ord) if e0 is not None else np.nan,
                         "trunc": float(e0.trunc_coord) if e0 is not None else np.nan,
                         "idle": float(e0.idle) if e0 is not None else np.nan,
                         "latency_s": lt[0], "latency_calls": lt[1]})

    # raw-report coordinators of every model (T1's comparator rule) and the other centres of the cheap models
    models = [m for m in al[al.design == RAW].model.unique() if m != ARGON_OR]
    for m in models:
        comp = "best" if m in CHEAP else "cheap-best"
        cur = P.curves(al, RAW, m, comp)
        study = ("span" if m in CHEAP else "oos1" if m.endswith("3.6-flash") else "oos2")
        add(f"{MLAB.get(m, m)} | {DLAB[RAW]}", study, m, RAW, comp, cur, al, perc)
        if m in CHEAP:
            cur = P.curves(al, RAW, m, "best+con")
            add(f"{MLAB.get(m, m)} | {DLAB[RAW]} | with contact Mosaic", "span", m, RAW, "best+con", cur, al, perc)
    for d in (TAB, SHD, TOOL, H2):
        for m in CHEAP:
            cur = P.curves(al, d, m, "best")
            add(f"{MLAB[m]} | {DLAB[d]}", "centres", m, d, "best", cur, al, perc)
    # Argon, check A (OpenRouter) with check A's comparator, 8-128
    cur = P.curves(al, RAW, ARGON_OR, "cheap-best")
    add(f"{ARGON} | {DLAB[RAW]} | check A comparator", "checkA", ARGON_OR, RAW, "cheap-best", cur, al, perc)
    # Argon 8-1,024 with the frontier-span comparator (threshold2, network Mosaic, contact Mosaic fade 10; Flash-Lite)
    fs = FS.load_all()
    tb, tbc, st, stc = fs["tb"], fs["tb_calls"], fs["strong"], fs["strong_calls"]
    fal = pd.concat([st.assign(srcx="strong"), tb[tb.design == RAW].assign(srcx="frontier")], ignore_index=True)
    fcl = pd.concat([stc, tbc], ignore_index=True)
    fdec = fcl[(fcl.design == RAW) & (fcl.agent == -1) & (fcl.ready > 0)]
    fperc = fdec.groupby(key).agg(B=("ready", "mean"), L=("prompt", "mean"), O=("out", "mean"),
                                  calls_dec=("ready", "size")).reset_index()
    cur = {}
    for w in ("simple", "complex"):
        for n in (8, 32, 64, 128, 256, 512, 1024):
            for s in SEEDS:
                a = FS.argon(fs, w, n, s) if n >= 128 else FS.argon(fs, w, n, s, anchor="stored")
                b, _ = FS.comparator(fs, w, n, s, version=2)
                if a is not None and b is not None:
                    cur[(w, n, s)] = (a, b)
    # which Argon row each cell uses: stored check A below 128; at 128 the Gemini API anchor where it ran
    rows_before = len(rows)
    for (w, n, s), (cv, bv) in cur.items():
        mid = ARGON_OR
        if n >= 128:
            x = tb[(tb.design == RAW) & (tb.model == ARGON_G) & (tb.world == w) & (tb.n == n) & (tb.seed == s)]
            if len(x):
                mid = ARGON_G
        add(f"{ARGON} | {DLAB[RAW]} | frontier comparator", "frontier", mid, RAW, "frontier-2", {(w, n, s): (cv, bv)},
            fal, fperc)
    # the scaled hierarchy of the frontier study (two levels to 256, three from 512), against the same comparator
    for w in ("simple", "complex"):
        for n in (128, 256, 512, 1024):
            for s in SEEDS:
                v = FS.scaled(fs, w, n, s)
                b, _ = FS.comparator(fs, w, n, s, version=2)
                if v is not None and b is not None:
                    rows.append({"series": f"{ARGON} | scaled hierarchy | frontier comparator", "study": "frontier",
                                 "model": ARGON, "model_id": ARGON_G, "design": "scaled-hierarchy",
                                 "comparator": "frontier-2", "world": w, "n": n, "seed": s, "S_c": v, "S_b": b,
                                 "D": v - b})
    del rows_before
    # the batched coordinator (32 and 128 drones; the same comparator rule as the span study)
    import nc_batched_centre as NB
    bal, bcl = NB.load()
    bperc = bcl[(bcl.agent <= -1) & (bcl.ready > 0)].groupby(key).agg(
        B=("ready", "mean"), L=("prompt", "mean"), O=("out", "mean"), calls_dec=("ready", "size")).reset_index()
    for m in CHEAP:
        cur = P.curves(bal, NB.BAT, m, "best")
        add(f"{MLAB[m]} | {DLAB[BAT]}", "batched", m, NB.BAT, "best", cur, bal, bperc)
    df = pd.DataFrame(rows)
    df["x"] = x8(df.n)
    return df


def text_cells() -> pd.DataFrame:
    """The text task (4-64 agents) and its replication without generator cues: the coordinator's accuracy minus the
    best local design (the registered rule: the local design with the highest mean accuracy over the cheap models at
    that size), per model, size and task instance, with prompt tokens per coordinator call."""
    import nc_text as NT
    rows = []
    for study, ep in (("text", NT.EP), ("text-clean", ROOT / "experiments/nc/text_task_clean/episodes")):
        if not Path(ep).exists():
            continue
        E, Cs = NT.load(Path(ep))
        acc = NT.cell_acc(Cs)
        tok = NT.cell_prompt(E)
        bl = NT.best_local(acc, NT.CHEAP)
        W = acc.pivot_table(index=["model", "n", "inst"], columns="design", values="acc")
        cheapW = acc[acc.model.isin(NT.CHEAP)].pivot_table(index=["n", "inst"], columns="design", values="acc",
                                                           aggfunc="mean")
        for (m, n, u), r in W.iterrows():
            if "coordinator" not in r or not np.isfinite(r["coordinator"]):
                continue
            b = bl.get(int(n))
            if m in NT.CHEAP:
                comp = r.get(b, np.nan)
                rule = "best local (same model)"
            else:
                comp = cheapW.loc[(n, u), b] if (n, u) in cheapW.index and b in cheapW else np.nan
                rule = "best local (cheap mean)"
            t = tok[(tok.design == "coordinator") & (tok.model == m) & (tok.n == n) & (tok.inst == u)]
            rows.append({"series": f"{MLAB.get(m, m)} | text coordinator | {study}", "study": study,
                         "model": MLAB.get(m, m), "model_id": m, "design": "coordinator", "comparator": rule,
                         "world": "text", "n": int(n), "seed": u, "S_c": float(r["coordinator"]), "S_b": float(comp),
                         "D": float(r["coordinator"]) - float(comp),
                         "L": float(t.tokens.iloc[0]) if len(t) else np.nan})
    df = pd.DataFrame(rows)
    if len(df):
        df["x"] = np.log2(df.n / 4.0)
    return df


def points(cells: pd.DataFrame, by=("series",)) -> pd.DataFrame:
    """D(N) points: per series and size, the mean over seeds within each world, then over the worlds present ('both'
    when both span worlds are present), with the ingredients averaged the same way."""
    vals = ["S_c", "S_b", "D", "L", "B", "O", "quality", "dup", "stale", "far", "trunc", "idle", "latency_s"]
    vals = [v for v in vals if v in cells]
    g = cells.groupby(list(by) + ["study", "model", "design", "comparator", "world", "n"])
    w = g[vals].mean().reset_index()
    w["seeds"] = g.size().values
    out = []
    for k, h in w.groupby(list(by) + ["study", "model", "design", "comparator", "n"]):
        r = dict(zip(list(by) + ["study", "model", "design", "comparator", "n"], k))
        worlds = sorted(h.world)
        r["worlds"] = "+".join(worlds)
        for v in vals:
            r[v] = float(h[v].mean()) if h[v].notna().any() else np.nan
        r["seeds"] = int(h.seeds.sum())
        out.append(r)
    P = pd.DataFrame(out)
    P["x"] = x8(P.n) if not (P.study.astype(str).str.startswith("text")).all() else np.log2(P.n / 4.0)
    return P


def cmd_data(args):
    OUT.mkdir(parents=True, exist_ok=True)
    C = span_cells()
    C.to_csv(OUT / "span_cells.csv", index=False)
    Tc = text_cells()
    Tc.to_csv(OUT / "text_cells.csv", index=False)
    Pp = points(C)
    Pp.to_csv(OUT / "span_points.csv", index=False)
    if len(Tc):
        Pt = points(Tc)
        Pt["x"] = np.log2(Pt.n / 4.0)
        Pt.to_csv(OUT / "text_points.csv", index=False)
    R = rt_cells()
    R.to_csv(OUT / "rt_cells.csv", index=False)
    print(f"span cells {len(C)}, points {len(Pp)}; text cells {len(Tc)}; realistic cells {len(R)}")


# ============================================================================= realistic-constraint cells
def rt_cells() -> pd.DataFrame:
    """Every stored realistic-constraint episode of a centre or a decentralized design: the realistic-constraint study
    (two Gemini models and gpt-oss 20B, five missions, idealized / realistic / latency-only), study E3 (Gemini 4 Argon,
    rt-clustered and rt-wildfire, 32 and 64 drones, idealized and realistic) and the frontier-span real-time arm
    (Argon and threshold2, span simple world, 128-512 drones, latency only, with the turn-based episodes of the same
    cells). Per episode: score, waiting share, the centre's calls and their simulated seconds (timing rows), prompt and
    output tokens per centre call, ticks occupied per coordinator cycle, orders applied and stale."""
    rows = []

    def one(f, src):
        try:
            r = json.loads(Path(f).read_text())
        except (json.JSONDecodeError, OSError):
            return
        res = r["result"]
        rt = res.get("realtime") or {}
        tm = r.get("timing") or []
        coord = [t for t in tm if t[1] < 0]
        top = [t for t in tm if t[1] == -1]
        mission = r.get("mission") or f"{r.get('world')}-{r.get('n')}"
        n = int(r["n"]) if "n" in r else (64 if mission.endswith("64") else 32 if mission.endswith("32") else 50)
        design = r.get("org") or r.get("design")
        rows.append({"src": src, "cond": r.get("condition") or ("rt" if src == "frontier-rt" else "tb"),
                     "mission": mission, "world": r.get("world"), "n": n,
                     "design": {"hierarchy-wide": RAW, "roost-v3": MOS}.get(design, design), "model": r["model"],
                     "seed": int(r["seed"]), "score": float(res["score"]),
                     "wait": float(rt.get("wait_share", np.nan)) if rt else np.nan,
                     "stale": rt.get("orders_stale", np.nan) if rt else np.nan,
                     "applied": rt.get("orders_applied", np.nan) if rt else np.nan,
                     "cycles": rt.get("coord_cycles", np.nan) if rt else np.nan,
                     "cticks": rt.get("coord_ticks", np.nan) if rt else np.nan,
                     "wait_ticks": rt.get("wait_ticks", np.nan) if rt else np.nan,
                     "alive_ticks": rt.get("alive_ticks", np.nan) if rt else np.nan,
                     "coord_calls": len(coord),
                     "sec": float(np.mean([t[4] for t in coord])) if coord else np.nan,
                     "sec_top": float(np.mean([t[4] for t in top])) if top else np.nan,
                     "L": float(np.mean([t[2] for t in coord])) if coord else np.nan,
                     "O": float(np.mean([t[3] for t in coord])) if coord else np.nan})
    for f in glob.glob(str(ROOT / "experiments/nc/realistic/*/*/*/*/s*.json")):
        if not f.endswith("calls.json"):
            one(f, "realistic")
    for f in glob.glob(str(ROOT / "experiments/nc/info_load/stress/e3/*/*/*/*/s*.json")):
        if not f.endswith("calls.json"):
            one(f, "e3")
    for f in glob.glob(str(ROOT / "experiments/nc/frontier_span/realtime/rescue/*/*/*/s*.json")):
        one(f, "frontier-rt")
    D = pd.DataFrame(rows)
    D["model"] = D.model.map(lambda m: MLAB.get(m, m))
    return D


# ============================================================================= 2. candidate forms of D(N)
# Each candidate: fit_shared(train points) -> theta (parameters shared across series), fit_one(theta, calibration
# points of one series) -> phi, predict(theta, phi, rows) -> D. Points carry x = log2(N/8) (text: log2(N/4)), D,
# S_c, S_b, L, quality and far.
def _ols(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.ptp(x) == 0:
        return float(np.mean(y)), 0.0
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


def _series_fe_slope(df, xcol, ycol):
    """Within-series (fixed-effects) least-squares slope of ycol on xcol."""
    num = den = 0.0
    for _, g in df.groupby("series"):
        if len(g) < 2:
            continue
        xc = g[xcol] - g[xcol].mean()
        num += float((xc * (g[ycol] - g[ycol].mean())).sum())
        den += float((xc ** 2).sum())
    return num / den if den > 0 else np.nan


def _basis(kind, theta, x, n):
    if kind == "pl":
        g = theta
        return (np.power(np.asarray(n, float) / NREF[0], g) - 1) / g if abs(g) > 1e-9 else np.asarray(x, float) * math.log(2)
    if kind == "sat":
        s = theta
        return s * (1 - np.exp(-np.asarray(x, float) / s))
    if kind == "brk":
        xb, rho = theta
        x = np.asarray(x, float)
        return np.minimum(x, xb) + rho * np.maximum(0.0, x - xb)
    return np.asarray(x, float)


NREF = [8.0]          # the size where x = 0 (8 drones; 4 agents in the text task)


def _profile_sse(train, kind, theta):
    sse = 0.0
    for _, g in train.groupby("series"):
        if len(g) < 3:
            continue
        h = _basis(kind, theta, g.x, g.n)
        a, c = _ols(h, g.D)
        sse += float(((g.D - a - c * h) ** 2).sum())
    return sse


GRID = {"pl": list(np.round(np.linspace(-1.0, 1.0, 41), 3)), "sat": [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 20, 50],
        "brk": [(2.0, r) for r in np.round(np.linspace(-0.5, 2.5, 31), 2)]}


class Cand:
    name = ""
    label = ""
    needs = ()

    def fit_shared(self, train):
        return None

    def fit_one(self, theta, cal):
        raise NotImplementedError

    def predict(self, theta, phi, rows):
        raise NotImplementedError


class Persist(Cand):
    name, label = "persist", "persistence (D at the largest calibration size)"

    def fit_one(self, theta, cal):
        return float(cal.sort_values("x").D.iloc[-1])

    def predict(self, theta, phi, rows):
        return np.full(len(rows), phi)


class LogLin(Cand):
    name, label = "loglin", "T1 log-linear, per-model D_8 and beta"

    def fit_one(self, theta, cal):
        return _ols(cal.x, cal.D)

    def predict(self, theta, phi, rows):
        return phi[0] + phi[1] * rows.x.to_numpy(float)


class LogLinCentre(Cand):
    """The centre's own score log-linear in N (per-model intercept and slope), the comparator held at its calibration
    mean (the decentralized designs are nearly flat in N)."""
    name, label = "loglin_centre", "centre's score log-linear per model, comparator flat"

    def fit_one(self, theta, cal):
        a, b = _ols(cal.x, cal.S_c)
        return (a, b, float(cal.S_b.mean()))

    def predict(self, theta, phi, rows):
        return phi[0] + phi[1] * rows.x.to_numpy(float) - phi[2]


class LinN(Cand):
    name, label = "linN", "straight line in N, per model"

    def fit_one(self, theta, cal):
        return _ols(cal.n, cal.D)

    def predict(self, theta, phi, rows):
        return phi[0] + phi[1] * rows.n.to_numpy(float)


class Basis(Cand):
    """D = a + c h(x; theta) with theta shared across series, chosen on the training series' profile SSE."""
    def __init__(self, kind, name, label):
        self.kind, self.name, self.label = kind, name, label

    def fit_shared(self, train):
        grid = GRID[self.kind]
        if self.kind == "brk" and (train.x > 2.0 + 1e-9).sum() == 0:
            return (2.0, 1.0)                     # no point beyond 32: the second regime is not identified (= T1)
        sse = [_profile_sse(train, self.kind, t) for t in grid]
        return grid[int(np.argmin(sse))]

    def fit_one(self, theta, cal):
        return _ols(_basis(self.kind, theta, cal.x, cal.n), cal.D)

    def predict(self, theta, phi, rows):
        return phi[0] + phi[1] * _basis(self.kind, theta, rows.x, rows.n)


class Pooled(Cand):
    """A slope shared across models (within-series least squares on the training points), model intercepts from the
    calibration points; 'anchor' uses D at the largest calibration size (the second test's registered pooled slope)."""
    def __init__(self, anchor=False):
        self.anchor = anchor
        self.name = "pooled_anchor" if anchor else "pooled"
        self.label = ("shared slope, anchored at D(32)" if anchor else "shared slope, model intercepts")

    def fit_shared(self, train):
        return _series_fe_slope(train, "x", "D")

    def fit_one(self, theta, cal):
        if self.anchor:
            c = cal.sort_values("x").iloc[-1]
            return float(c.D - theta * c.x)
        return float(np.mean(cal.D - theta * cal.x))

    def predict(self, theta, phi, rows):
        return phi + theta * rows.x.to_numpy(float)


def _cov_value(cal, cov):
    """A measured covariate of the model from its calibration sizes."""
    c = cal.sort_values("x")
    if cov == "q8":
        return float(c.quality.iloc[0])
    if cov == "eta":                               # rise of the bad-order share per doubling of prompt tokens
        ok = c.quality.notna() & c.L.notna()
        return _ols(np.log2(c.L[ok]), 1 - c.quality[ok])[1] if ok.sum() >= 2 else np.nan
    if cov == "price":
        return float(c.price.iloc[0])
    return np.nan


class Hier(Cand):
    """Partial pooling of the slope: each model's calibrated slope shrunk toward the training models' slope (mean, or
    predicted by a measured covariate) with weights from the calibrated slope's sampling variance and the between-model
    variance of slopes (method of moments on the training series)."""
    def __init__(self, cov=None):
        self.cov = cov
        self.name = f"hier_{cov}" if cov else "hier"
        self.label = {None: "hierarchical slope (partial pooling to the mean)",
                      "q8": "hierarchical slope predicted by order quality at 8 drones",
                      "eta": "hierarchical slope predicted by the error rise per doubling of prompt tokens (8-32)",
                      "price": "hierarchical slope predicted by the price tier"}[cov]

    def fit_shared(self, train):
        per = []
        res = []
        for s, g in train.groupby("series"):
            if len(g) < 2:
                continue
            a, b = _ols(g.x, g.D)
            cal = g[g.n <= CAL_MAX[0]]
            z = _cov_value(cal, self.cov) if self.cov else 0.0
            per.append((b, z))
            if len(cal) >= 3:
                a2, b2 = _ols(cal.x, cal.D)
                res += list(cal.D - a2 - b2 * cal.x)
        b = np.array([p[0] for p in per])
        z = np.array([p[1] for p in per])
        if self.cov and np.isfinite(z).sum() >= 3 and np.ptp(z[np.isfinite(z)]) > 0:
            ok = np.isfinite(z)
            c0, c1 = _ols(z[ok], b[ok])
            resid = b[ok] - c0 - c1 * z[ok]
            tau2 = float(np.var(resid, ddof=2)) if ok.sum() > 2 else float(np.var(resid))
        else:
            c0, c1 = float(np.mean(b)), 0.0
            tau2 = float(np.var(b, ddof=1)) if len(b) > 1 else 0.01
        sig2 = float(np.sum(np.square(res)) / max(1, len(res) - 2 * max(1, len(res) // 3))) if res else 0.01
        return {"c0": c0, "c1": c1, "tau2": max(tau2, 1e-6), "sig2": max(sig2, 1e-6)}

    def fit_one(self, theta, cal):
        a, b = _ols(cal.x, cal.D)
        sxx = float(((cal.x - cal.x.mean()) ** 2).sum())
        z = _cov_value(cal, self.cov) if self.cov else 0.0
        bp = theta["c0"] + theta["c1"] * (z if np.isfinite(z) else 0.0)
        v = theta["sig2"] / sxx if sxx > 0 else np.inf
        w = (1 / v) / (1 / v + 1 / theta["tau2"]) if np.isfinite(v) else 0.0
        bb = w * b + (1 - w) * bp
        return (float(np.mean(cal.D - bb * cal.x)), float(bb), float(w))

    def predict(self, theta, phi, rows):
        return phi[0] + phi[1] * rows.x.to_numpy(float)


class Mech(Cand):
    """Two-step mechanistic law: (i) the model's bad-order share e = 1 - order quality (+ the cross-district share in
    the 'far' variant) rises linearly in log2 of what it must track per call (prompt tokens L, or orders per call B),
    fitted on its own calibration calls, with L(N) or B(N) extrapolated as a power of N from the calibration sizes;
    (ii) the centre's score falls by kappa per unit of e, kappa shared across models (within-series slope of S_c on e
    over the training points); the comparator is held at its calibration mean."""
    def __init__(self, load="L", far=False):
        self.load, self.far = load, far
        self.name = f"mech_{load}" + ("_far" if far else "")
        self.label = (f"mechanistic: errors on log2 {'prompt tokens' if load == 'L' else 'orders per call'}"
                      + (", cross-district orders counted as errors" if far else "") + "; shared kappa")

    def _e(self, d):
        e = 1 - d.quality
        return e + d.far.fillna(0) if self.far else e

    def fit_shared(self, train):
        t = train[train.quality.notna()].copy()
        t["e"] = self._e(t)
        return _series_fe_slope(t, "e", "S_c")          # dS_c / de (negative)

    def fit_one(self, theta, cal):
        c = cal[cal.quality.notna() & cal[self.load].notna()]
        if len(c) < 2:
            return None
        e = self._e(c)
        ll = np.log2(c[self.load])
        e0, eta = _ols(ll, e)
        g0, g1 = _ols(np.log2(c.n), ll)              # log2 load on log2 N
        a = float(np.mean(c.S_c - theta * e))
        return {"e0": e0, "eta": eta, "g0": g0, "g1": g1, "a": a, "Sb": float(cal.S_b.mean())}

    def predict(self, theta, phi, rows):
        if phi is None or not np.isfinite(theta):
            return np.full(len(rows), np.nan)
        ll = phi["g0"] + phi["g1"] * np.log2(rows.n.to_numpy(float))
        e = np.clip(phi["e0"] + phi["eta"] * ll, 0.0, 1.5)
        return phi["a"] + theta * e - phi["Sb"]


def candidates(mech=True) -> list:
    out = [Persist(), LogLin(), LogLinCentre(), LinN(), Basis("pl", "power", "power law in N, shared exponent"),
           Basis("sat", "saturating", "saturating in log2 N, shared scale"),
           Basis("brk", "two_regime", "two regimes, break at 32, shared slope ratio"),
           Pooled(), Pooled(anchor=True), Hier(), Hier("price")]
    if mech:                                     # these need the order-quality measures of the span worlds
        out += [Hier("q8"), Hier("eta"), Mech("L"), Mech("B"), Mech("L", far=True)]
    return out


CAL_MAX = [32]


def validate(P: pd.DataFrame, cands: list, protocol: str, n_fit: int = 32) -> pd.DataFrame:
    """Prediction errors of every candidate. 'lomo': shared parameters from the other series' points (all sizes), the
    held-out series' own parameters from its points up to n_fit; scored beyond n_fit. 'extrap': every parameter from
    the points up to n_fit of every series; scored beyond n_fit."""
    rows = []
    CAL_MAX[0] = n_fit
    series = sorted(P.series.unique())
    for c in cands:
        if protocol == "extrap":
            th = c.fit_shared(P[P.n <= n_fit])
        for s in series:
            G = P[P.series == s]
            cal, test = G[G.n <= n_fit], G[G.n > n_fit]
            if not len(test) or len(cal) < 2:
                continue
            if protocol == "lomo":
                th = c.fit_shared(P[P.series != s])
            try:
                phi = c.fit_one(th, cal)
                pred = c.predict(th, phi, test)
            except Exception:                         # noqa: BLE001
                pred = np.full(len(test), np.nan)
            for (_, r), p in zip(test.iterrows(), pred):
                rows.append({"protocol": protocol, "n_fit": n_fit, "candidate": c.name, "label": c.label,
                             "series": s, "model": r.model, "n": int(r.n), "x": float(r.x), "obs": float(r.D),
                             "pred": float(p), "err": float(r.D - p),
                             "theta": json.dumps(th if not isinstance(th, (np.floating, float)) else float(th),
                                                 default=float)})
    return pd.DataFrame(rows)


def summarize(E: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (pr, nf, c), g in E.groupby(["protocol", "n_fit", "candidate"]):
        e = g.err.dropna()
        ar = g[g.model == ARGON].err.dropna()
        out.append({"protocol": pr, "n_fit": nf, "candidate": c, "label": g.label.iloc[0], "points": len(e),
                    "missing": int(g.err.isna().sum()), "MAE": float(e.abs().mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
                    "max_abs": float(e.abs().max()), "bias": float(e.mean()),
                    "MAE_argon": float(ar.abs().mean()) if len(ar) else np.nan,
                    "MAE_no_argon": float(g[g.model != ARGON].err.dropna().abs().mean()),
                    "MAE_per_model": float(g.dropna(subset=["err"]).groupby("model").err.apply(
                        lambda v: v.abs().mean()).mean())})
    S = pd.DataFrame(out)
    S["rank"] = S.groupby(["protocol", "n_fit"]).MAE.rank(method="min")
    return S.sort_values(["protocol", "n_fit", "MAE"])


def boot_rank(E: pd.DataFrame, B: int, seed: int = 11) -> pd.DataFrame:
    """Share of resamples of the test series (series drawn with replacement) in which each candidate has the smallest
    MAE: how robust the ranking is to which models happened to be tested."""
    rng = np.random.default_rng(seed)
    out = []
    for (pr, nf), g in E.groupby(["protocol", "n_fit"]):
        W = g.pivot_table(index=["series", "n"], columns="candidate", values="err").abs()
        W = W.dropna(axis=1, how="any")
        ser = sorted({i[0] for i in W.index})
        wins = defaultdict(int)
        for _ in range(B):
            draw = rng.choice(ser, len(ser))
            M = pd.concat([W.loc[[i for i in W.index if i[0] == s]] for s in draw]).mean()
            wins[M.idxmin()] += 1
        for c in W.columns:
            out.append({"protocol": pr, "n_fit": nf, "candidate": c, "p_best": wins[c] / B})
    return pd.DataFrame(out)


def span_sets(P: pd.DataFrame) -> dict:
    raw = P[(P.design == RAW) & (P.study.isin(["span", "oos1", "oos2", "frontier"]))
            & ~P.series.str.contains("contact Mosaic")].copy()
    cen = P[(P.study.isin(["span", "centres"])) & ~P.series.str.contains("contact Mosaic")].copy()
    return {"raw": raw, "centres": cen}


def add_price(P):
    P = P.copy()
    inv = {v: k for k, v in MLAB.items()}
    def pr(m):
        k = m if m in PRICE else inv.get(m, m)
        p = PRICE.get(k) or PRICE.get(m)
        return math.log10(0.75 * p[0] + 0.25 * p[1]) if p else np.nan
    P["price"] = P.model.map(pr)
    return P


def cmd_span(args):
    P = add_price(pd.read_csv(OUT / "span_points.csv"))
    sets = span_sets(P)
    E = []
    for set_name, S in sets.items():
        NREF[0] = 8.0
        for pr, nf in (("lomo", 32), ("extrap", 32), ("extrap", 64)):
            e = validate(S, candidates(), pr, nf)
            e["set"] = set_name
            E.append(e)
    Tp = pd.read_csv(OUT / "text_points.csv")
    if len(Tp):
        Tp = add_price(Tp)
        for study in ("text", "text-clean"):
            S = Tp[Tp.study == study]
            NREF[0] = 4.0
            for pr in ("lomo", "extrap"):
                e = validate(S, candidates(mech=False), pr, 16)
                e["set"] = study
                E.append(e)
        NREF[0] = 8.0
    E = pd.concat(E, ignore_index=True)
    E.to_csv(OUT / "span_validation_errors.csv", index=False)
    Ssum = pd.concat([summarize(g).assign(set=k) for k, g in E.groupby("set")], ignore_index=True)
    Ssum.to_csv(OUT / "span_validation_summary.csv", index=False)
    R = pd.concat([boot_rank(g, args.boot).assign(set=k) for k, g in E.groupby("set")], ignore_index=True)
    R.to_csv(OUT / "span_rank_robustness.csv", index=False)
    pd.set_option("display.width", 250)
    print(Ssum[["set", "protocol", "n_fit", "candidate", "points", "missing", "MAE", "RMSE", "max_abs", "bias",
                "MAE_argon", "MAE_no_argon"]].round(3).to_string())


# ============================================================================= 3. the time term
TICK_S = 10.0
SPEEDS = {"Gemini 2.5 Flash-Lite": (0.47, 18300.0, 324.0), "Gemini 3.1 Flash-Lite": (0.79, 18300.0, 358.0),
          "gpt-oss 20B": (0.53, 18300.0, 113.0), ARGON: (2.78, 18300.0, 86.0)}   # natureenv/realtime.py; E3's Argon
ARGON_SPEED_FS = (3.69, 17468.0, 131.7)                                          # frontier-span real-time arm


def call_s(speed, L, O):
    o, p, d = speed
    return o + np.asarray(L, float) / p + np.asarray(O, float) / d


def rt_pairs() -> pd.DataFrame:
    """Coordinator cells (mission, design, model, seed) with the idealized (or turn-based) and the constrained episode:
    S_ideal, S_real, W_ideal, W_real, the coordinator's ticks per cycle D (coord_ticks / coord_cycles), its simulated
    seconds per call and its prompt and output tokens per call."""
    R = pd.read_csv(OUT / "rt_cells.csv")
    R["D"] = R.cticks / R.cycles
    out = []
    # realistic study and E3: idealized vs realistic (and latency-only), same mission, design, model, seed
    for src in ("realistic", "e3"):
        X = R[R.src == src]
        I = X[X.cond == "ideal"].set_index(["mission", "design", "model", "seed"])
        for cond in ("realistic", "latency"):
            for _, r in X[X.cond == cond].iterrows():
                k = (r.mission, r.design, r.model, r.seed)
                if k not in I.index:
                    continue
                i = I.loc[k]
                i = i.iloc[0] if isinstance(i, pd.DataFrame) else i
                out.append({"src": src, "cond": cond, "mission": r.mission, "world": r.mission.rsplit("-", 1)[0],
                            "n": int(r.n), "design": r.design, "model": r.model, "seed": int(r.seed),
                            "S_ideal": float(i.score), "S_real": float(r.score), "W_ideal": float(i.wait),
                            "W_real": float(r.wait), "D": float(r.D) if np.isfinite(r.D) else np.nan,
                            "sec": float(r.sec), "sec_top": float(r.sec_top), "L": float(r.L), "O": float(r.O),
                            "stale": r.stale, "applied": r.applied})
    # frontier-span real-time arm (latency only, span simple world): real time vs the turn-based episode of the cell
    import nc_frontier_span as FS
    fs = FS.load_all()
    X = R[R.src == "frontier-rt"]
    for _, r in X.iterrows():
        tbd = fs["tb"] if r.n > 128 or r.design != RAW else fs["tb"]
        t = tbd[(tbd.design == r.design) & (tbd.model.map(lambda m: MLAB.get(m, m)) == r.model) & (tbd.world == "simple")
                & (tbd.n == r.n) & (tbd.seed == r.seed)]
        if not len(t):
            continue
        t = t.iloc[0]
        out.append({"src": "frontier-rt", "cond": "latency", "mission": f"span-simple-{int(r.n)}", "world": "span-simple",
                    "n": int(r.n), "design": r.design, "model": r.model, "seed": int(r.seed), "S_ideal": float(t.score),
                    "S_real": float(r.score), "W_ideal": float(t.idle), "W_real": float(r.wait),
                    "D": float(r.D) if np.isfinite(r.D) else np.nan, "sec": float(r.sec), "sec_top": float(r.sec_top),
                    "L": float(r.L), "O": float(r.O), "stale": r.stale, "applied": r.applied})
    P = pd.DataFrame(out)
    P["dS"] = P.S_real - P.S_ideal
    P["dW"] = P.W_real - P.W_ideal
    return P


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _expit(z):
    return 1 / (1 + np.exp(-z))


def w_lat(D, th):
    """Waiting share added by the coordinator's latency in a world without radio delays: a saturating (Hill) rise with
    the ticks per call D, W_inf D^h / (D^h + D_50^h)."""
    winf, d50, h = th
    D = np.maximum(np.asarray(D, float), 0.0)
    return winf * D ** h / (D ** h + d50 ** h)


def w_radio(world, n, th_r):
    """Waiting share of a coordinator with negligible latency under the radio constraints: logistic in log2 N with a
    world intercept (fitted on the rule-based coordinator's realistic cells, 10 seeds per mission)."""
    a = th_r["a"].get(world, np.mean(list(th_r["a"].values())))
    return _expit(a + th_r["b"] * np.log2(np.asarray(n, float) / 32.0))


def fit_radio(P) -> dict:
    X = P[(P.src == "realistic") & (P.cond == "realistic") & (P.model == "classic") & (P.design == RAW)
          & ~P.world.str.contains("migrate")]
    y = _logit(X.W_real.to_numpy())
    worlds = sorted(X.world.unique())
    A = np.column_stack([(X.world == w).astype(float) for w in worlds] + [np.log2(X.n / 32.0)])
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    return {"a": dict(zip(worlds, coef[:-1].tolist())), "b": float(coef[-1]), "cells": len(X)}


def w_pred(rows, th_r, th_l):
    """W = 1 - (1 - W_0)(1 - W_lat(D)): the latency-free waiting share W_0 (radio law in the rt worlds; the idealized /
    turn-based waiting share where the radio is ideal) composed with the latency term."""
    W0 = np.where(rows.cond.to_numpy() == "realistic", w_radio_rows(rows, th_r), rows.W_ideal.to_numpy(float))
    return 1 - (1 - W0) * (1 - w_lat(rows.D.to_numpy(float), th_l))


def w_radio_rows(rows, th_r):
    return np.array([w_radio(w, n, th_r) for w, n in zip(rows.world, rows.n)], float)


def fit_wlat(rows, th_r, x0=(0.6, 0.8, 3.0)):
    from scipy.optimize import least_squares
    r = rows.dropna(subset=["D", "W_real"])

    def res(p):
        return w_pred(r, th_r, p) - r.W_real.to_numpy(float)
    sol = least_squares(res, x0, bounds=([0.05, 0.05, 0.5], [1.0, 5.0, 12.0]))
    return tuple(float(v) for v in sol.x)


def coord_rows(P, design=RAW, llm_only=True):
    X = P[(P.design == design) & ~P.world.str.contains("migrate")]
    if llm_only:
        X = X[X.model != "classic"]
    return X.dropna(subset=["D"])


def fit_k(rows, intercept=False):
    """Score loss per unit of extra waiting share: dS = -k dW (least squares through the origin, or with an
    intercept c)."""
    x, y = rows.dW.to_numpy(float), rows.dS.to_numpy(float)
    if intercept:
        b, c = np.polyfit(x, y, 1)
        return {"k": float(-b), "c": float(c)}
    return {"k": float(-(x @ y) / (x @ x)), "c": 0.0}


def loo_k(rows, intercept=False):
    e = []
    for i in range(len(rows)):
        tr = rows.drop(rows.index[i])
        f = fit_k(tr, intercept)
        r = rows.iloc[i]
        e.append(r.dS - (f["c"] - f["k"] * r.dW))
    return np.array(e)


def cmd_time(args):
    P = rt_pairs()
    P.to_csv(OUT / "rt_pairs.csv", index=False)
    res = {}
    # (a) latency from first principles: the simulated call seconds equal o + L/p + O/d (realistic layer), and the
    # ticks per cycle D track seconds / tick
    X = P[(P.design == RAW) & P.D.notna() & (P.model != "classic")]
    res["D_vs_sec"] = {"slope": float(np.polyfit(X.sec / TICK_S, X.D, 1)[0]),
                       "mae": float(np.mean(np.abs(X.D - X.sec / TICK_S))), "cells": len(X)}
    # (b) waiting: radio law on the rule-based coordinator, latency term on the language-model coordinators
    th_r = fit_radio(P)
    C = coord_rows(P)
    C = C[C.cond.isin(["realistic", "latency"])]
    th_l = fit_wlat(C, th_r)
    C = C.assign(W_hat=w_pred(C, th_r, th_l))
    res["radio"] = th_r
    res["wlat"] = {"W_inf": th_l[0], "D50": th_l[1], "h": th_l[2], "cells": len(C)}
    # leave-one-cell-out and leave-one-source-out errors of the waiting law
    loo = []
    for i in range(len(C)):
        tr = C.drop(C.index[i])
        t = fit_wlat(tr, th_r, th_l)
        loo.append(float(w_pred(C.iloc[[i]], th_r, t)[0] - C.iloc[i].W_real))
    C["W_loo_err"] = loo
    groups = {"without E3 (Argon, rt worlds)": C.src == "e3", "without the frontier real-time arm": C.src == "frontier-rt",
              "without gpt-oss 20B": C.model == "gpt-oss 20B"}
    res["w_lso"] = {}
    for g, mask in groups.items():
        t = fit_wlat(C[~mask], th_r, th_l)
        e = w_pred(C[mask], th_r, t) - C[mask].W_real.to_numpy(float)
        res["w_lso"][g] = {"theta": t, "mae": float(np.mean(np.abs(e))), "bias": float(np.mean(e)), "cells": int(mask.sum())}
    res["w_fit"] = {"mae": float(np.mean(np.abs(C.W_hat - C.W_real))), "loo_mae": float(np.mean(np.abs(C.W_loo_err)))}
    # the two-level coordinator's latency: the cycle's ticks (group calls plus the top call) or the group calls alone
    Hc = P[(P.design == H2) & (P.cond == "realistic") & (P.src == "realistic") & ~P.world.str.contains("migr")
           & (P.model != "classic")].dropna(subset=["D"])
    H1 = Hc.assign(D=np.maximum(Hc.D - Hc.sec_top / TICK_S, 0.0))
    res["hier_D_check"] = {"mae_cycle": float(np.mean(np.abs(w_pred(Hc, th_r, th_l) - Hc.W_real))),
                           "mae_d1": float(np.mean(np.abs(w_pred(H1, th_r, th_l) - H1.W_real))), "cells": len(Hc)}
    # (c) score loss on the extra waiting share: the realistic study's 27 cells (two Gemini models, five missions incl.
    # migration) and E3's 12 Argon cells; gpt-oss 20B, the two-level coordinator, the rule-based coordinator, the
    # latency-only cells and the frontier real-time arm as further tests
    K27 = P[(P.src == "realistic") & (P.cond == "realistic") & (P.design == RAW)
            & P.model.isin(["Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite"])]
    K12 = P[(P.src == "e3") & (P.cond == "realistic")]
    K = pd.concat([K27, K12])
    res["k_cells"] = {"realistic27": len(K27), "e3": len(K12)}
    for nm, inter in (("origin", False), ("intercept", True)):
        f = fit_k(K, inter)
        e = loo_k(K.reset_index(drop=True), inter)
        res[f"k_{nm}"] = dict(f, loo_mae=float(np.mean(np.abs(e))), loo_rmse=float(np.sqrt(np.mean(e ** 2))),
                              fit_mae=float(np.mean(np.abs(K.dS - (f["c"] - f["k"] * K.dW)))))
    # null model (no time term: the mean change of the other cells) and a model-specific k (leave one cell out within
    # the model's cells)
    Kr = K.reset_index(drop=True)
    e0 = np.array([Kr.dS.iloc[i] - Kr.dS.drop(i).mean() for i in range(len(Kr))])
    res["k_null"] = {"loo_mae": float(np.mean(np.abs(e0))), "loo_rmse": float(np.sqrt(np.mean(e0 ** 2)))}
    em = []
    for i in range(len(Kr)):
        tr = Kr.drop(i)
        tr = tr[tr.model == Kr.model.iloc[i]]
        f = fit_k(tr)
        em.append(Kr.dS.iloc[i] + f["k"] * Kr.dW.iloc[i])
    em = np.array(em)
    res["k_model"] = {m: fit_k(Kr[Kr.model == m])["k"] for m in Kr.model.unique()}
    res["k_model"].update({"loo_mae": float(np.mean(np.abs(em))), "loo_rmse": float(np.sqrt(np.mean(em ** 2)))})
    # the same on mission-and-model means (seeds averaged: the unit the new study reports)
    Km = K.groupby(["src", "mission", "model"])[["dS", "dW"]].mean().reset_index()
    e1 = loo_k(Km)
    e2 = np.array([Km.dS.iloc[i] - Km.dS.drop(i).mean() for i in range(len(Km))])
    res["k_means"] = {"k": fit_k(Km)["k"], "loo_mae": float(np.mean(np.abs(e1))), "null_loo_mae": float(np.mean(np.abs(e2))),
                      "cells": len(Km)}
    # resampled parameters (cells drawn with replacement within each source) for the prediction intervals
    rng = np.random.default_rng(21)
    boots = []
    for b in range(args.boot):
        Cb = pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1 << 30)))
                        for _, g in C.groupby("src")])
        Kb = pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1 << 30)))
                        for _, g in K.groupby("src")])
        Rb = P[(P.src == "realistic") & (P.cond == "realistic") & (P.model == "classic") & (P.design == RAW)
               & ~P.world.str.contains("migrate")]
        Rb = Rb.sample(len(Rb), replace=True, random_state=int(rng.integers(1 << 30)))
        try:
            trb = fit_radio(Rb)
            tlb = fit_wlat(Cb, trb, th_l)
        except Exception:                                   # noqa: BLE001
            continue
        kA = fit_k(Kb[Kb.model == ARGON])["k"] if (Kb.model == ARGON).any() else np.nan
        boots.append({"a_cl": trb["a"].get("rt-clustered"), "a_wf": trb["a"].get("rt-wildfire"), "b": trb["b"],
                      "W_inf": tlb[0], "D50": tlb[1], "h": tlb[2], "k": fit_k(Kb)["k"], "k_argon": kA})
    pd.DataFrame(boots).to_csv(OUT / "time_law_boot.csv", index=False)
    res["k_by_set"] = {}
    sets = {"realistic27 (Gemini Flash-Lite models)": K27, "E3 (Gemini 4 Argon)": K12,
            "gpt-oss 20B (realistic study)": P[(P.src == "realistic") & (P.cond == "realistic") & (P.design == RAW)
                                               & (P.model == "gpt-oss 20B")],
            "rule-based coordinator": P[(P.src == "realistic") & (P.cond == "realistic") & (P.design == RAW)
                                        & (P.model == "classic")],
            "two-level coordinator (LLM)": P[(P.src == "realistic") & (P.cond == "realistic") & (P.design == H2)
                                             & (P.model != "classic")],
            "latency-only cells": P[(P.src == "realistic") & (P.cond == "latency") & P.design.isin([RAW, H2])],
            "frontier real-time arm (Argon)": P[(P.src == "frontier-rt") & (P.design == RAW)],
            "frontier real-time arm (threshold2)": P[(P.src == "frontier-rt") & (P.design == THR)]}
    kk = res["k_origin"]["k"]
    for nm, S in sets.items():
        if not len(S):
            continue
        own = fit_k(S) if (S.dW.abs() > 1e-6).any() else {"k": np.nan}
        e = S.dS - (-kk * S.dW)
        res["k_by_set"][nm] = {"cells": len(S), "k_own": own["k"], "dS": float(S.dS.mean()), "dW": float(S.dW.mean()),
                               "err_mae_pooled_k": float(np.mean(np.abs(e))), "err_bias_pooled_k": float(np.mean(e))}
    # (d) the combined law on every stored constrained cell: dS_hat = -k (W_hat - W_ideal), W_hat from the waiting
    # law with D from the first-principles latency (the cell's own tokens and its model's speed)
    A = P[P.cond.isin(["realistic", "latency"]) & P.design.isin([RAW, H2])].dropna(subset=["D"]).copy()
    A["W_hat"] = w_pred(A, th_r, th_l)
    A["dS_hat"] = -kk * (A.W_hat - A.W_ideal)
    A["S_hat"] = A.S_ideal + A.dS_hat
    A["err"] = A.S_real - A.S_hat
    A["err_wobs"] = A.S_real - (A.S_ideal - kk * A.dW)
    A.to_csv(OUT / "rt_combined_cells.csv", index=False)
    comb = []
    for (src, cond, d, m), g in A.groupby(["src", "cond", "design", "model"]):
        comb.append({"src": src, "cond": cond, "design": d, "model": m, "cells": len(g), "S_real": float(g.S_real.mean()),
                     "S_hat": float(g.S_hat.mean()), "W_real": float(g.W_real.mean()), "W_hat": float(g.W_hat.mean()),
                     "mae": float(np.mean(np.abs(g.err))), "bias": float(np.mean(g.err)),
                     "mae_wobs": float(np.mean(np.abs(g.err_wobs)))})
    res["combined"] = comb
    (OUT / "time_law.json").write_text(json.dumps(res, indent=1, default=float))
    C.to_csv(OUT / "rt_wait_cells.csv", index=False)
    print(json.dumps({k: v for k, v in res.items() if k != "combined"}, indent=1, default=float))
    print(pd.DataFrame(comb).round(3).to_string())


# ============================================================================= 4. predictions for the real-time study
PRED_SIZES = (16, 32, 64, 128, 256)
PRED_WORLDS = ("rt-clustered", "rt-wildfire")
SEEDS_NEW = 3            # the new study's seeds per world and size (assumed: seeds 0-2, as every earlier study)
GROUP = 10               # drones per group coordinator (rescueenv/realtime.py hierarchy2)
MAXRATIO = 1.3           # parallel group calls: the slowest over the mean (gpt-oss 20B's stored ratio, a reasoning model)


def _lin(xs, ys):
    b, a = np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 1)
    return float(a), float(b)


def argon_tokens() -> dict:
    """Gemini 4 Argon's prompt and output tokens per flat-coordinator call in the rt worlds (E3, realistic condition;
    output includes reasoning) as linear functions of N (a header plus a line per drone; an order per idle drone), and
    as power laws in N (the slower growth between 32 and 64 drones), from the mission means at 32 and 64 drones."""
    P = pd.read_csv(OUT / "rt_pairs.csv")
    X = P[(P.src == "e3") & (P.cond == "realistic")].groupby(["world", "n"])[["L", "O"]].mean().reset_index()
    out = {"cells": X.to_dict("records")}
    out["L_lin"] = _lin(X.n, X.L)
    out["O_lin"] = _lin(X.n, X.O)
    out["L_pow"] = _lin(np.log2(X.n), np.log2(X.L))
    out["O_pow"] = _lin(np.log2(X.n), np.log2(X.O))
    # group and top calls of the two-level coordinator (the stored inexpensive models' prompts; nearly flat in N)
    R = pd.read_csv(OUT / "rt_cells.csv")
    H = R[(R.design == H2) & (R.src == "realistic") & (R.cond == "realistic") & ~R.mission.str.contains("migr")]
    out["Lg_lin"] = _lin(H.n, H.L)
    return out


def tokens_at(tok, n, kind="lin"):
    if kind == "lin":
        return tok["L_lin"][0] + tok["L_lin"][1] * n, tok["O_lin"][0] + tok["O_lin"][1] * n
    return 2 ** (tok["L_pow"][0] + tok["L_pow"][1] * math.log2(n)), 2 ** (tok["O_pow"][0] + tok["O_pow"][1] * math.log2(n))


def flat_D(tok, n, speed=None, kind="lin"):
    L, O = tokens_at(tok, n, kind)
    return float(call_s(speed or SPEEDS[ARGON], L, O)) / TICK_S, L, O


def hier_D(tok, n, speed=None, depth=2):
    """Ticks per cycle of a hierarchy with group coordinators of GROUP drones (parallel calls; the slowest is
    MAXRATIO times the mean) and depth - 1 levels above them (each call: a short prompt and Argon's fixed output);
    the drones' orders leave after the group calls (D1); the cycle lasts D1 + the upper calls."""
    sp = speed or SPEEDS[ARGON]
    Lg = tok["Lg_lin"][0] + tok["Lg_lin"][1] * n
    Og = tok["O_lin"][0] + tok["O_lin"][1] * GROUP
    D1 = MAXRATIO * float(call_s(sp, Lg, Og)) / TICK_S
    G = math.ceil(n / GROUP)
    Lt = 600.0 + 30.0 * min(G, GROUP if depth > 2 else G)
    Ot = tok["O_lin"][0]
    Dt = float(call_s(sp, Lt, Ot)) / TICK_S
    return D1 + (depth - 1) * Dt, D1, Dt


def dec_levels() -> dict:
    """Contact-relay Mosaic and threshold2 (Gemini 2.5 Flash-Lite) under the realistic constraints in the rt worlds:
    not stored, so predicted flat in N from the stored data: the realistic score of the stored Mosaic (roost-v1,
    network relay; Gemini 2.5 Flash-Lite) in the rt worlds at 32-64 drones, plus each design's turn-based difference
    from network Mosaic in the span worlds at 8-32 drones (where network Mosaic is not limited by its prompt), plus the
    design's slope per doubling in the span worlds (32-1,024), plus the real-time change of threshold2 (frontier arm,
    latency only) minus Mosaic's realistic change."""
    import nc_frontier_span as FS
    fs = FS.load_all()
    R = pd.read_csv(OUT / "rt_cells.csv")
    M = R[(R.design == MOS) & (R.src == "realistic") & (R.model == "Gemini 2.5 Flash-Lite") & ~R.mission.str.contains("migr")]
    base = float(M[M.cond == "realistic"].score.mean())
    base_ideal = float(M[M.cond == "ideal"].score.mean())
    sd_cell = float(M[M.cond == "realistic"].score.std()) if len(M) > 1 else 0.0
    rows = {}
    for w in ("simple", "complex"):
        for n in (8, 32, 64, 128, 256, 512, 1024):
            for s in SEEDS:
                t = FS.score(fs["span"] if n <= 128 else fs["tb"], THR, FS.CHEAP, w, n, s)
                m = FS.score(fs["span"], MOS, FS.CHEAP, w, n, s) if n <= 128 else None
                c = FS.score(fs["tb"], MCF, FS.CHEAP, w, n, s)
                rows[(w, n, s)] = (t, m, c)
    def diff(i, sizes):
        v = [r[i] - r[1] for (w, n, s), r in rows.items() if n in sizes and r[i] is not None and r[1] is not None]
        return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    def slope(i):
        ss = []
        for w in ("simple", "complex"):
            for s in SEEDS:
                xs = [(math.log2(n / 32), r[i]) for (ww, n, ss_), r in rows.items() if ww == w and ss_ == s and n >= 32
                      and r[i] is not None]
                if len(xs) >= 3:
                    ss.append(np.polyfit([a for a, _ in xs], [b for _, b in xs], 1)[0])
        return float(np.mean(ss)), float(np.std(ss, ddof=1)) if len(ss) > 1 else 0.0
    P = pd.read_csv(OUT / "rt_pairs.csv")
    thr_rt = P[(P.src == "frontier-rt") & (P.design == THR)]
    rt_thr = float(thr_rt.dS.mean()) if len(thr_rt) else 0.0
    mos_ch = base - base_ideal
    out = {"base_mosaic_rt_real": base, "base_mosaic_rt_ideal": base_ideal, "sd_cell": sd_cell, "cells": int(len(M) // 2),
           "rt_change_threshold2": rt_thr, "rt_change_mosaic": mos_ch}
    for i, nm in ((2, "contact Mosaic"), (0, "threshold2")):
        d, dsd = diff(i, (8, 32))
        b, bsd = slope(i)
        out[nm] = {"diff_from_network_mosaic": d, "diff_sd": dsd, "slope": b, "slope_sd": bsd,
                   "rt_extra": (rt_thr - mos_ch) if nm == "threshold2" else 0.0}
    return out


def predict_all(boot: pd.DataFrame, res: dict, tok: dict, dec: dict, speed=None, kind="lin", k_choice="argon",
                hier_depth=2, sizes=PRED_SIZES) -> pd.DataFrame:
    """Point predictions (from the fitted parameters) for the flat coordinator, the hierarchy and the decentralized
    designs, by world and size."""
    th_r = res["radio"]
    th_l = (res["wlat"]["W_inf"], res["wlat"]["D50"], res["wlat"]["h"])
    k = res["k_model"].get(ARGON) if k_choice == "argon" else res["k_origin"]["k"]
    kh = k
    P = pd.read_csv(OUT / "rt_pairs.csv")
    E3 = P[(P.src == "e3")]
    W_id = float(E3.W_ideal.mean())
    Hid = P[(P.design == H2) & (P.src == "realistic") & (P.cond == "realistic") & ~P.world.str.contains("migr")]
    W_id_h = float(Hid.W_ideal.mean())
    beta_c = res.get("argon_centre_slope", 0.0)
    rows = []
    for w in PRED_WORLDS:
        for n in sizes:
            D, L, O = flat_D(tok, n, speed, kind)
            W0 = float(w_radio(w, n, th_r))
            W = 1 - (1 - W0) * (1 - float(w_lat(D, th_l)))
            S_id = min(1.0, 1.0 + beta_c * max(0.0, math.log2(n / 64.0)))
            S = max(0.0, S_id - k * (W - W_id))
            Dh, D1, Dt = hier_D(tok, n, speed, depth=hier_depth if n >= 128 else 2)
            Wh = 1 - (1 - W0) * (1 - float(w_lat(Dh, th_l)))
            Sh = max(0.0, 1.0 - kh * (Wh - W_id_h))
            row = {"world": w, "n": n, "L": L, "O": O, "T_s": D * TICK_S, "D": D, "W0": W0, "W": W, "S_ideal": S_id,
                   "S_flat": S, "D_h": Dh, "D1_h": D1, "W_h": Wh, "S_hier": Sh}
            for nm in ("contact Mosaic", "threshold2"):
                d = dec[nm]
                v = dec["base_mosaic_rt_real"] + d["diff_from_network_mosaic"] + d["rt_extra"] \
                    + d["slope"] * math.log2(n / 32.0)
                row[f"S_{nm}"] = min(1.0, v)
            row["S_best_dec"] = max(row["S_contact Mosaic"], row["S_threshold2"])
            row["gap_flat"] = row["S_flat"] - row["S_best_dec"]
            row["gap_hier"] = row["S_hier"] - row["S_best_dec"]
            rows.append(row)
    return pd.DataFrame(rows)


def nstar(sizes, gap):
    """Crossing size (log2-interpolated): the size from which the centre stays behind; 'below' if behind at the
    smallest size, 'beyond' if ahead at the largest."""
    sizes, gap = list(sizes), list(gap)
    if gap[-1] >= 0:
        return float("inf")
    ok = [i for i in range(len(sizes)) if gap[i] >= 0]
    if not ok:
        return -1.0
    i = max(ok)
    x0, x1 = math.log2(sizes[i]), math.log2(sizes[i + 1])
    return 2 ** (x0 + (x1 - x0) * gap[i] / (gap[i] - gap[i + 1]))


def cmd_predict(args):
    res = json.loads((OUT / "time_law.json").read_text())
    boot = pd.read_csv(OUT / "time_law_boot.csv")
    # Argon's own centre slope in the turn-based span worlds beyond 64 drones (the frontier series; both worlds)
    Pp = pd.read_csv(OUT / "span_points.csv")
    A = Pp[Pp.series == f"{ARGON} | {DLAB[RAW]} | frontier comparator"]
    A = A[A.n >= 64]
    res["argon_centre_slope"] = float(np.polyfit(np.log2(A.n), A.S_c, 1)[0])
    tok = argon_tokens()
    dec = dec_levels()
    base = predict_all(boot, res, tok, dec)
    # Monte Carlo over the resampled law parameters, the token-growth form, the hierarchy's slowest-group ratio, the
    # transfer of the decentralized levels and the residual scatter of a three-seed mean
    E = pd.read_csv(OUT / "rt_combined_cells.csv")
    eA = E[(E.model == ARGON) & (E.src == "e3")]
    resid_sd = float(np.std(eA.err - eA.err.mean(), ddof=1))       # per-cell scatter around the law (Argon, E3)
    bias_sd = float(abs(eA.err.mean()))                               # the law's mean error on its own fitting cells
    fr = E[(E.model == ARGON) & (E.src == "frontier-rt")]
    transfer_sd = float(np.sqrt(np.mean(fr.err ** 2))) if len(fr) else 0.05   # out-of-sample (another world)
    rng = np.random.default_rng(31)
    draws = []
    sizes = PRED_SIZES
    for i in range(len(boot)):
        b = boot.iloc[i]
        r2 = json.loads(json.dumps(res))
        r2["radio"] = {"a": {"rt-clustered": b.a_cl, "rt-wildfire": b.a_wf}, "b": b.b}
        r2["wlat"] = {"W_inf": b.W_inf, "D50": b.D50, "h": b.h}
        r2["k_model"] = dict(res["k_model"], **{ARGON: b.k_argon if np.isfinite(b.k_argon) else res["k_model"][ARGON]})
        global MAXRATIO
        keep = MAXRATIO
        MAXRATIO = float(rng.uniform(1.05, 1.4))
        kind = "lin" if rng.random() < 0.5 else "pow"
        d2 = json.loads(json.dumps(dec))
        for nm in ("contact Mosaic", "threshold2"):
            d2[nm]["diff_from_network_mosaic"] += rng.normal(0, d2[nm]["diff_sd"] / math.sqrt(6))
            d2[nm]["slope"] += rng.normal(0, d2[nm]["slope_sd"] / math.sqrt(6))
        d2["base_mosaic_rt_real"] += rng.normal(0, 0.02)
        pr = predict_all(boot, r2, tok, d2, kind=kind)
        MAXRATIO = keep
        noise = rng.normal(0, math.sqrt(resid_sd ** 2 / SEEDS_NEW + transfer_sd ** 2 / 2), len(pr))
        noise_h = rng.normal(0, math.sqrt(resid_sd ** 2 / SEEDS_NEW + transfer_sd ** 2), len(pr))
        pr["S_flat"] = np.clip(pr.S_flat + noise, 0, 1)
        pr["S_hier"] = np.clip(pr.S_hier + noise_h, 0, 1)
        for nm in ("contact Mosaic", "threshold2"):
            pr[f"S_{nm}"] = np.clip(pr[f"S_{nm}"] + rng.normal(0, dec["sd_cell"] / math.sqrt(SEEDS_NEW) + 0.01, len(pr)), 0, 1)
        pr["S_best_dec"] = pr[["S_contact Mosaic", "S_threshold2"]].max(axis=1)
        pr["draw"] = i
        draws.append(pr)
    Dr = pd.concat(draws, ignore_index=True)
    Dr["gap_flat"] = Dr.S_flat - Dr.S_best_dec
    Dr["gap_hier"] = Dr.S_hier - Dr.S_best_dec
    Dr.to_csv(OUT / "predictions_realtime_draws.csv.gz", index=False)

    def q(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out = {"law": "S_centre(N, model, time) = S_ideal(N) - k_model [W(N) - W_ideal]",
           "parameters": {"radio": res["radio"], "wlat": res["wlat"], "k_argon": res["k_model"][ARGON],
                          "k_pooled": res["k_origin"]["k"], "argon_centre_slope": res["argon_centre_slope"],
                          "argon_speed": SPEEDS[ARGON], "tick_s": TICK_S, "tokens": tok, "decentralized": dec,
                          "resid_sd": resid_sd, "bias_sd": bias_sd, "transfer_sd": transfer_sd,
                          "group": GROUP, "maxratio": MAXRATIO, "seeds_new": SEEDS_NEW,
                          "W_ideal_argon": float(pd.read_csv(OUT / "rt_pairs.csv").query("src == 'e3'").W_ideal.mean()),
                          "S_ideal_e3": float(pd.read_csv(OUT / "rt_pairs.csv").query("src == 'e3'").S_ideal.mean())},
           "point": base.to_dict("records"), "intervals": {}}
    for w in list(PRED_WORLDS) + ["both"]:
        for n in sizes:
            g = Dr[(Dr.n == n) & ((Dr.world == w) if w != "both" else True)]
            if w == "both":
                g = g.groupby("draw")[["S_flat", "S_hier", "S_contact Mosaic", "S_threshold2", "S_best_dec",
                                        "gap_flat", "gap_hier"]].mean()
            out["intervals"][f"{w}|{n}"] = {c: q(g[c]) for c in ("S_flat", "S_hier", "S_contact Mosaic", "S_threshold2",
                                                                  "gap_flat", "gap_hier")}
            out["intervals"][f"{w}|{n}"]["p_flat_behind"] = float(np.mean(g.gap_flat < 0))
            out["intervals"][f"{w}|{n}"]["p_hier_behind"] = float(np.mean(g.gap_hier < 0))
            out["intervals"][f"{w}|{n}"]["p_hier_above_flat"] = float(np.mean(g.S_hier > g.S_flat))
            out["intervals"][f"{w}|{n}"]["hier_minus_flat"] = q(g.S_hier - g.S_flat)
    # N* (both worlds pooled) for the flat centre and the hierarchy, point and interval over draws
    bb = base.groupby("n")[["gap_flat", "gap_hier"]].mean()
    G = Dr.groupby(["draw", "n"])[["gap_flat", "gap_hier"]].mean().reset_index()
    ns_f = [nstar(sizes, g.sort_values("n").gap_flat) for _, g in G.groupby("draw")]
    ns_h = [nstar(sizes, g.sort_values("n").gap_hier) for _, g in G.groupby("draw")]
    def ns_sum(pt, v):
        v = np.array(v)
        return {"point": pt, "p_below_16": float(np.mean(v == -1.0)), "p_beyond_256": float(np.mean(np.isinf(v))),
                "interior": [float(x) for x in np.percentile(v[(v > 0) & np.isfinite(v)], [2.5, 50, 97.5])]
                if ((v > 0) & np.isfinite(v)).sum() > 20 else None}
    out["nstar_flat"] = ns_sum(nstar(sizes, bb.gap_flat), ns_f)
    out["nstar_hier"] = ns_sum(nstar(sizes, bb.gap_hier), ns_h)
    # the law extended below 16 drones (8 and 4) to say where the flat centre would cross
    low = predict_all(boot, res, tok, dec, sizes=(4, 8, 16))
    out["below_16"] = low.groupby("n")[["S_flat", "S_best_dec", "gap_flat", "W", "D"]].mean().reset_index().to_dict("records")
    # sensitivity: the frontier study's Argon speed, the pooled k, power-law tokens, a three-level hierarchy from 128
    sens = {}
    for nm, kw in (("frontier-span Argon speed (3.69 s, 17,468 and 131.7 tokens/s)", {"speed": ARGON_SPEED_FS}),
                   ("pooled k (all fitted cells)", {"k_choice": "pooled"}),
                   ("tokens as a power of N", {"kind": "pow"}),
                   ("three levels from 128 drones", {"hier_depth": 3})):
        s = predict_all(boot, res, tok, dec, **kw)
        sens[nm] = s.groupby("n")[["S_flat", "S_hier", "S_best_dec", "D", "D_h"]].mean().reset_index().to_dict("records")
    out["sensitivity"] = sens
    registered = PRED_MD.exists() and PRED_JSON.exists() and not args.force
    pj = OUT / "predictions_realtime_rerun.json" if registered else PRED_JSON
    pm = OUT / "predictions_realtime_rerun.md" if registered else PRED_MD
    pj.write_text(json.dumps(out, indent=1, default=float))
    write_pred_md(out, base, pm)
    if registered:
        same = json.loads(PRED_JSON.read_text())["point"] == json.loads(pj.read_text())["point"]
        print(f"registered predictions kept; rerun written to {pj.name} (point predictions identical: {same})")
    print(base.round(3).to_string())
    print(json.dumps({k: out[k] for k in ("nstar_flat", "nstar_hier")}, indent=1, default=float))


def write_pred_md(out, base, path=None):
    pa = out["parameters"]
    tl = json.loads((OUT / "time_law.json").read_text())
    hd, kc = tl["hier_D_check"], tl["k_cells"]
    wl = pa["wlat"]
    rd = pa["radio"]
    L = ["# Registered predictions of the time-extended span law for the real-time span study", "",
         "Written by scripts/nc_laws.py (`python3 scripts/nc_laws.py time` then `predict`) from stored episodes only "
         "(no model call). These predictions were fixed, committed and pushed **before the study's main episodes**; "
         "the law, its parameters and the interval method below are final for that test. Source data and code: "
         "experiments/nc/laws/ (rt_pairs.csv, time_law.json, time_law_boot.csv, predictions_realtime.json, "
         "predictions_realtime_draws.csv.gz), scripts/nc_laws.py; results section "
         "'## Laws of span of control, time and selection ...' of experiments/RESULTS_NC.md.", "",
         "## Study settings assumed", "",
         "Realistic-constraint worlds rt-clustered and rt-wildfire (rescueenv/realtime.py, Constraints REALISTIC: "
         "latency from each call's tokens at the registered speeds, ticks of 10 s, mesh radio with K = 4 messages per "
         "node and tick and 10% reception loss); 16, 32, 64, 128 and 256 drones; Gemini 4 Argon's flat (raw-report) "
         "coordinator (design hierarchy) at E3's registered call speed (overhead 2.78 s, prefill 18,300 tokens/s, decode "
         "86 tokens/s); a deepened hierarchy of Argon coordinators (group coordinators of about ten drones in parallel, "
         "as rescueenv/realtime.py hierarchy2, with one level above them; a sensitivity row adds a third level from 128 "
         f"drones); contact-relay Mosaic and threshold2 with Gemini 2.5 Flash-Lite. Intervals are for the mean over "
         f"{SEEDS_NEW} seeds per world and size (and for the mean of the two worlds). If the study's settings differ, "
         "the law's formulas below give the prediction for the settings actually run; only the numbers here are "
         "registered.", "",
         "## The law", "",
         "S_centre(N, model, time) = S_ideal(N, model) - k_model [W(N) - W_ideal], with", "",
         "- latency per call T(N) = overhead + L(N) / prefill + O(N) / decode (first principles; the realistic layer's "
         "own rule), and ticks per coordinator cycle D(N) = T(N) / 10 s (stored cells: D = "
         f"{res_d(pa):.2f} x T/10 s);",
         f"- L(N) = {pa['tokens']['L_lin'][0]:.0f} + {pa['tokens']['L_lin'][1]:.1f} N prompt tokens and O(N) = "
         f"{pa['tokens']['O_lin'][0]:.0f} + {pa['tokens']['O_lin'][1]:.2f} N output tokens (reasoning included) per flat-"
         "coordinator call: Argon's E3 calls in the rt worlds at 32 and 64 drones, linear in N (a line per drone, an "
         "order per idle drone; the power-law alternative enters the interval);",
         f"- the waiting share W = 1 - (1 - W_0)(1 - W_lat(D)): W_0 the latency-free waiting share under the radio "
         f"constraints, logit W_0 = a_world + {rd['b']:.3f} log2(N/32) (a = {rd['a']['rt-clustered']:.3f} clustered, "
         f"{rd['a']['rt-wildfire']:.3f} wildfire; the rule-based coordinator's {rd['cells']} realistic cells), and W_lat(D) = "
         f"{wl['W_inf']:.3f} D^h / (D^h + {wl['D50']:.3f}^h), h = {wl['h']:.2f} (fitted on the {wl['cells']} stored language-model "
         "coordinator cells: the realistic-constraint study's three models, E3's Argon cells, the latency-only cells and "
         "the frontier-span real-time arm);",
         f"- k_Argon = {pa['k_argon']:.3f} (score lost per unit of extra waiting share; E3's {kc['e3']} cells; pooled over "
         f"the {kc['realistic27'] + kc['e3']} cells of the realistic study and E3, k = {pa['k_pooled']:.3f}); W_ideal = "
         f"Argon's idealized waiting share in E3 ({pa['W_ideal_argon']:.3f});",
         f"- S_ideal(N) = 1.000 at 16-64 drones (E3: mean {pa['S_ideal_e3']:.3f} over its {kc['e3']} idealized cells), "
         "declining beyond 64 drones by "
         f"Argon's own centre slope in the turn-based span worlds, {pa['argon_centre_slope']:+.4f} per doubling;",
         f"- the hierarchy: its drones' orders leave after the slowest group call (D1 = {MAXRATIO:.1f} x the mean group call; group "
         "prompts as the stored two-level coordinators', Argon's output for ten drones) and its cycle lasts D1 plus the "
         "upper calls; the waiting law takes the cycle's ticks (D1 plus the upper calls), as for the stored two-level "
         f"cells (waiting-share MAE {hd['mae_cycle']:.3f} with the cycle, {hd['mae_d1']:.3f} with D1 alone); the same k; "
         "S_ideal = 1.000;",
         f"- contact-relay Mosaic and threshold2: flat in N at the stored network Mosaic's realistic score in the rt "
         f"worlds with Gemini 2.5 Flash-Lite ({pa['decentralized']['base_mosaic_rt_real']:.3f}, 12 cells) plus each "
         "design's turn-based difference from network Mosaic in the span worlds at 8-32 drones, its span-world slope per "
         "doubling (32-1,024 drones) and, for threshold2, its real-time change in the frontier arm minus Mosaic's "
         "realistic change.", "",
         "Interval method: 95% intervals from 2.5 and 97.5 percentiles over draws that combine (i) the law's parameters "
         "re-fitted on cells resampled with replacement within each source, (ii) the token-growth form (linear or power), "
         "(iii) the hierarchy's slowest-group ratio (uniform 1.05-1.4), (iv) the decentralized levels' transfer "
         "uncertainty and (v) residual scatter: the law's per-cell scatter on Argon's E3 cells divided by the seeds "
         f"(SD {pa['resid_sd']:.3f} per cell) plus its out-of-sample error on the frontier real-time arm (RMSE "
         f"{pa['transfer_sd']:.3f}, halved in variance for the flat centre). N*: the size from which the centre's "
         "two-world mean stays below the better of contact Mosaic and threshold2, interpolated in log2 N.", "",
         "## Predictions (mean of the two worlds; 95% intervals)", ""]
    rows = []
    for n in PRED_SIZES:
        b = base[base.n == n]
        it = out["intervals"][f"both|{n}"]
        rows.append([n, f"{b.T_s.mean():.1f}", f"{b.D.mean():.2f}", f"{b.W.mean():.3f}",
                     f"{b.S_flat.mean():.3f} [{it['S_flat'][0]:.3f}, {it['S_flat'][1]:.3f}]",
                     f"{b.S_hier.mean():.3f} [{it['S_hier'][0]:.3f}, {it['S_hier'][1]:.3f}]",
                     f"{b['S_contact Mosaic'].mean():.3f} [{it['S_contact Mosaic'][0]:.3f}, {it['S_contact Mosaic'][1]:.3f}]",
                     f"{b['S_threshold2'].mean():.3f} [{it['S_threshold2'][0]:.3f}, {it['S_threshold2'][1]:.3f}]",
                     f"{b.gap_flat.mean():+.3f} [{it['gap_flat'][0]:+.3f}, {it['gap_flat'][1]:+.3f}]",
                     f"{it['p_flat_behind']:.3f}",
                     f"{b.gap_hier.mean():+.3f} [{it['gap_hier'][0]:+.3f}, {it['gap_hier'][1]:+.3f}]",
                     f"{it['p_hier_above_flat']:.3f}"])
    L += md_table(["N", "Argon call (s)", "ticks per call D", "waiting share W (flat)", "Argon flat coordinator",
                   "Argon hierarchy", "contact Mosaic", "threshold2", "flat minus best decentralized",
                   "P(flat behind)", "hierarchy minus best decentralized", "P(hierarchy above flat)"], rows) + [""]
    rows = []
    for n in PRED_SIZES:
        b = base[base.n == n]
        it = out["intervals"][f"both|{n}"]
        rows.append([n, f"{(b.S_hier - b.S_flat).mean():+.3f} [{it['hier_minus_flat'][0]:+.3f}, "
                        f"{it['hier_minus_flat'][1]:+.3f}]", f"{it['p_hier_above_flat']:.3f}", f"{b.D_h.mean():.2f}",
                     f"{b.D1_h.mean():.2f}", f"{b.W_h.mean():.3f}"])
    L += ["Hierarchy minus flat coordinator (mean of the two worlds; 95% interval), and the hierarchy's ticks per cycle "
          "(D, group calls plus the upper call), ticks until its orders leave (D1) and predicted waiting share:", ""]
    L += md_table(["N", "hierarchy minus flat", "P(hierarchy above flat)", "D hierarchy", "D1 hierarchy",
                   "W hierarchy"], rows) + [""]
    L += ["By world (point predictions; 95% intervals for a three-seed mean):", ""]
    rows = []
    for _, b in base.iterrows():
        it = out["intervals"][f"{b.world}|{int(b.n)}"]
        rows.append([b.world, int(b.n), f"{b.S_flat:.3f} [{it['S_flat'][0]:.3f}, {it['S_flat'][1]:.3f}]",
                     f"{b.S_hier:.3f} [{it['S_hier'][0]:.3f}, {it['S_hier'][1]:.3f}]",
                     f"{b['S_contact Mosaic']:.3f}", f"{b['S_threshold2']:.3f}", f"{b.W:.3f}", f"{b.W_h:.3f}"])
    L += md_table(["world", "N", "Argon flat coordinator", "Argon hierarchy", "contact Mosaic", "threshold2",
                   "W flat", "W hierarchy"], rows) + [""]
    nf, nh = out["nstar_flat"], out["nstar_hier"]
    def nfmt(d):
        pt = d["point"]
        s = ("below 16 (the centre trails at every registered size)" if pt == -1.0 else
             "beyond 256" if np.isinf(pt) else f"{pt:.1f}")
        s += f"; P(below 16) = {d['p_below_16']:.3f}, P(beyond 256) = {d['p_beyond_256']:.3f}"
        if d["interior"]:
            s += f"; interior draws: median {d['interior'][1]:.1f} [{d['interior'][0]:.1f}, {d['interior'][2]:.1f}]"
        return s
    L += ["## Crossing size N*", "",
          f"- Flat Argon coordinator against the better of contact Mosaic and threshold2: N* = {nfmt(nf)}.",
          f"- Argon hierarchy against the same comparator: N* = {nfmt(nh)}.", ""]
    lo = out["below_16"]
    L += ["The law extended below the registered sizes (descriptive, not registered): "
          + "; ".join(f"{int(r['n'])} drones: flat {r['S_flat']:.3f}, best decentralized {r['S_best_dec']:.3f}, "
                      f"gap {r['gap_flat']:+.3f} (D {r['D']:.2f}, W {r['W']:.3f})" for r in lo) + ".", ""]
    L += ["## Sensitivity (point predictions, mean of the two worlds; not the registered numbers)", ""]
    rows = []
    for nm, rr in out["sensitivity"].items():
        for r in rr:
            rows.append([nm, int(r["n"]), f"{r['D']:.2f}", f"{r['S_flat']:.3f}", f"{r['D_h']:.2f}", f"{r['S_hier']:.3f}",
                         f"{r['S_best_dec']:.3f}"])
    L += md_table(["variant", "N", "D flat", "Argon flat", "D hierarchy", "Argon hierarchy", "best decentralized"],
                  rows) + [""]
    L += ["## What the law assumes and where it is weakest", "",
          "- The steep rise of the waiting share between 0.5 and 0.8 ticks per call is identified by the contrast between "
          "gpt-oss 20B (about 0.5 ticks per call, little extra waiting) and Gemini 4 Argon (0.7-1.0 ticks, much more); "
          "latency and model identity are confounded in the stored cells. At 16 drones Argon's calls (about 6 s) sit on "
          "that rise, so the 16-drone prediction is the most uncertain.",
          "- k differs between models in the stored cells (Gemini Flash-Lite models lose less per unit of waiting than "
          "Argon and gpt-oss 20B); Argon's own k is used.",
          "- No stored episode has contact Mosaic or threshold2 in the rt worlds or Argon's hierarchy under the "
          "constraints; their levels are transferred as stated above.",
          "- The law has no term for the radio's effect on order freshness beyond the waiting share, and none for a "
          "hierarchy's better use of local reports.", ""]
    path = path or PRED_MD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")


def res_d(pa):
    try:
        return json.loads((OUT / "time_law.json").read_text())["D_vs_sec"]["slope"]
    except Exception:                       # noqa: BLE001
        return float("nan")


# ============================================================================= 5. the selection law
N_TEAM = 8
MU = 0.02


def _genes(rec):
    return [tuple(int(v) for v in g) for g in rec["result"]["levels"]["genomes"]]


def _group_key(recs):
    """Pairs are formed within the same world instance (mission and seed) where several records share it, otherwise
    within the mission."""
    from collections import Counter
    c = Counter((r["mission"], r["seed"]) for r in recs)
    use_seed = np.mean([v > 1 for v in c.values()]) > 0.5
    return (lambda r: (r["mission"], r["seed"])) if use_seed else (lambda r: r["mission"])


def pairwise_drone(recs, free):
    """Pairwise dominance of drones (binary tournaments on credit, ties half): P(i beats j) - 1/2 regressed on the
    differences of own genes and of teammates' mean genes (no intercept: the comparison is antisymmetric). Returns
    {k: (gamma_own, gamma_mates)} and the number of pairs."""
    key = _group_key(recs)
    G = defaultdict(list)
    for r in recs:
        gs = _genes(r)
        cr = r["result"]["levels"]["credit"]["split"]
        for i, g in enumerate(gs):
            oth = [gs[j] for j in range(len(gs)) if j != i]
            x = [float(g[k]) for k in free] + [float(np.mean([o[k] for o in oth])) for k in free]
            G[key(r)].append((id(r), float(cr[i]), np.array(x)))
    X, y = [], []
    for rows in G.values():
        for a in range(len(rows)):
            for b in range(a + 1, len(rows)):
                if rows[a][0] == rows[b][0]:
                    continue                                  # teammates meet only in I's population tournaments
                ca, cb = rows[a][1], rows[b][1]
                X.append(rows[a][2] - rows[b][2])
                y.append((1.0 if ca > cb + 1e-9 else 0.0 if cb > ca + 1e-9 else 0.5) - 0.5)
    X, y = np.array(X), np.array(y)
    ok = X.std(axis=0) > 1e-9
    beta = np.zeros(X.shape[1])
    beta[ok] = np.linalg.lstsq(X[:, ok], y, rcond=None)[0]
    m = len(free)
    ties = float(np.mean(y == 0.0))
    return {k: (float(beta[i]), float(beta[m + i])) for i, k in enumerate(free)}, len(y), ties


def pairwise_team(recs, free):
    key = _group_key(recs)
    G = defaultdict(list)
    for r in recs:
        gs = _genes(r)
        G[key(r)].append((float(r["result"]["score"]), np.array([np.mean([g[k] for g in gs]) for k in free], float)))
    X, y = [], []
    for rows in G.values():
        for a in range(len(rows)):
            for b in range(a + 1, len(rows)):
                X.append(rows[a][1] - rows[b][1])
                ta, tb = rows[a][0], rows[b][0]
                y.append((1.0 if ta > tb + 1e-9 else 0.0 if tb > ta + 1e-9 else 0.5) - 0.5)
    X, y = np.array(X), np.array(y)
    if not len(X):
        return {k: 0.0 for k in free}, 0, np.nan
    ok = X.std(axis=0) > 1e-9
    beta = np.zeros(X.shape[1])
    beta[ok] = np.linalg.lstsq(X[:, ok], y, rcond=None)[0]
    return {k: float(beta[i]) for i, k in enumerate(free)}, len(y), float(np.mean(y == 0.0))


def gradients(kind, coef, tcoef, gi, free, sI=None, sT=None):
    """Expected-offspring gradients: g_own[k], g_mates[k] (drones, I) and g_team[k] (teams, G, G25, K). Linear (T3):
    s_I times the contextual credit coefficients, s_T times the team coefficient; rank: twice the pairwise-dominance
    slopes (the binary tournament's expected offspring is twice the probability of winning)."""
    if kind == "linear":
        ca = coef["all"]
        go = {k: sI * ca[k][0] for k in free}
        gm = {k: sI * ca[k][1] for k in free}
        gt = {k: sT * tcoef["all"].get(k, 0.0) for k in free}
    else:
        go = {k: 2 * coef[k][0] for k in free}
        gm = {k: 2 * coef[k][1] for k in free}
        gt = {k: 2 * tcoef.get(k, 0.0) for k in free}
    return go, gm, gt


def gen_terms(rg, r, gi, go, gm, gt):
    """Predicted between- and within-team selection on gene gi in one generation from its realized composition
    (variances and the covariances with the other free genes)."""
    Cb = {gi: r["Vb"], **{k: v[0] for k, v in r["cross"].items()}}
    Cw = {gi: r["Vw"], **{k: v[1] for k, v in r["cross"].items()}}
    if rg == "I":
        b = sum((go[k] + gm[k]) * Cb[k] for k in Cb if k in go)
        w = sum((go[k] - gm[k] / (N_TEAM - 1)) * Cw[k] for k in Cw if k in go)
    elif rg in ("G", "G25", "K"):
        b, w = sum(gt[k] * Cb[k] for k in Cb if k in gt), 0.0
    else:
        b = w = 0.0
    return b, w


def iterate_final(rows, terms_fn, mean_var=True, n_gen=8):
    """Final frequency after the generations: p0 = 0.5, each step adds the predicted selection and mutation
    MU (1 - 2p). mean_var: T3's rule (the mean terms scaled by p(1-p) / mean p(1-p)); otherwise the realized
    composition of each generation."""
    p = 0.5
    pq = np.mean([x["p"] * (1 - x["p"]) for x in rows])
    if mean_var:
        tb = np.mean([terms_fn(x)[0] + terms_fn(x)[1] for x in rows])
        for _ in range(n_gen):
            sc = p * (1 - p) / pq if pq > 0 else 0.0
            p = min(1.0, max(0.0, p + tb * sc + MU * (1 - 2 * p)))
        return p
    for x in rows:
        b, w = terms_fn(x)
        p = min(1.0, max(0.0, p + b + w + MU * (1 - 2 * p)))
    return p


def selection_study(st):
    import nc_theory as TH
    gi = st["gi"]
    free = sorted(set(st["cand"].free) | {gi})
    other = [k for k in free if k != gi]
    terms = defaultdict(list)
    runs = defaultdict(list)
    finals = defaultdict(list)
    for (rg, k), h in sorted(st["H"].items()):
        rows = TH.history_terms(h, gi, other=other)
        terms[rg] += rows
        runs[rg].append(rows)
        finals[rg].append(float(np.mean([g[gi] for t in h["next_population"] for g in t])))
    co = {"premise": (TH.contextual(st["prem"], gi), TH.team_coef(st["prem_team"], gi)),
          "evolution": (TH.contextual(st["evo"], gi), TH.team_coef(st["evo"], gi))}
    pw = {"premise": (pairwise_drone(st["prem"], free), pairwise_team(st["prem_team"], free)),
          "evolution": (pairwise_drone(st["evo"], free), pairwise_team(st["evo"], free))}
    out = []
    for rg in sorted(terms):
        rows = terms[rg]
        sI = float(np.mean([x["s_I"] for x in rows]))
        sT = float(np.mean([x["s_T"] for x in rows]))
        meas_b = float(np.mean([x["exp_between"] for x in rows]))
        meas_w = float(np.mean([x["exp_within"] for x in rows]))
        rec = {"study": st["study"], "gene": st["gene"], "label": st["label"], "regime": rg, "runs": len(finals[rg]),
               "final_obs": float(np.mean(finals[rg])), "final_sd": float(np.std(finals[rg], ddof=1)),
               "meas_between": meas_b, "meas_within": meas_w, "meas_total": meas_b + meas_w,
               "real_total": float(np.mean([x["between"] + x["within"] for x in rows])),
               "dp_obs": float(np.mean([x["p_next"] - x["p"] for x in rows])), "Vb": float(np.mean([x["Vb"] for x in rows])),
               "Vw": float(np.mean([x["Vw"] for x in rows])), "s_I": sI, "s_T": sT}
        for src in ("premise", "evolution"):
            for kind in ("linear", "rank"):
                if kind == "linear":
                    go, gm, gt = gradients("linear", co[src][0], co[src][1], gi, free, sI, sT)
                else:
                    go, gm, gt = gradients("rank", pw[src][0][0], pw[src][1][0], gi, free)
                fn = (lambda x, go=go, gm=gm, gt=gt: gen_terms(rg, x, gi, go, gm, gt))
                b = float(np.mean([fn(x)[0] for x in rows]))
                w = float(np.mean([fn(x)[1] for x in rows]))
                tag = f"{kind}|{src}"
                rec[f"between|{tag}"], rec[f"within|{tag}"] = b, w
                rec[f"final|{tag}|meanvar"] = iterate_final(rows, fn, True, n_gen=len(rows) // max(1, len(runs[rg])))
                rec[f"final|{tag}|realized"] = float(np.mean([iterate_final(rr, fn, False) for rr in runs[rg]]))
                # per-generation error against the measured terms (realized composition of each generation)
                rec[f"gen_err|{tag}"] = float(np.mean([abs(fn(x)[0] + fn(x)[1] - x["exp_between"] - x["exp_within"])
                                                        for x in rows]))
        if rg in ("I", "R"):
            rec["drift_sd"] = math.sqrt(len(rows) / max(1, len(finals[rg])) * 0.25 / 64)
        elif rg in ("G", "G25"):
            rec["drift_sd"] = math.sqrt(len(rows) / max(1, len(finals[rg])) * rec["Vb"] / 8)
        else:
            rec["drift_sd"] = math.sqrt(0.25 * (1 - (7 / 8) ** 8))
        out.append(rec)
    coefs = {"study": st["study"], "gene": st["gene"], "label": st["label"]}
    for src in ("premise", "evolution"):
        c, t = co[src]
        (pd_, npairs, ties), (pt, tpairs, tties) = pw[src]
        coefs.update({f"c|{src}": -c["own"], f"b|{src}": c["mates"], f"tau|{src}": t["tau"],
                      f"g_own|{src}": pd_[gi][0], f"g_mates|{src}": pd_[gi][1], f"g_team|{src}": pt.get(gi, np.nan),
                      f"pairs|{src}": npairs, f"ties|{src}": ties, f"team_pairs|{src}": tpairs, f"team_ties|{src}": tties})
    # coefficient transfer: each source's linear credit model predicting the other's drone credits (correlation)
    for a, b in (("premise", "evolution"), ("evolution", "premise")):
        recs = st["prem"] if b == "premise" else st["evo"]
        ca = co[a][0]["all"]
        pred, obs = [], []
        for r in recs:
            gs = _genes(r)
            cr = r["result"]["levels"]["credit"]["split"]
            for i, g in enumerate(gs):
                oth = [gs[j] for j in range(len(gs)) if j != i]
                pred.append(sum(ca[k][0] * g[k] + ca[k][1] * np.mean([o[k] for o in oth]) for k in ca))
                obs.append(float(cr[i]))
        coefs[f"transfer_r|{a}->{b}"] = float(np.corrcoef(pred, obs)[0, 1]) if np.std(pred) > 0 else np.nan
    return out, coefs


def evo_span_law(reps: int = 2000, seed: int = 41) -> pd.DataFrame:
    """The frontier-model group-selection study (regime R3, 16 drones): one-step predictions of the number of central
    genomes in the next generation from the measured fitness of each generation, under the study's rule (the best half
    survives, ties broken at random; five children of binary-tournament parents on rank; control flips with
    probability 0.2), against a linear (fitness-proportional, Price) response with the same mutation; and a forecast
    of every later generation from generation 0 alone (the fitness of central and decentralized genomes drawn from
    their generation-0 means and SD)."""
    import nc_evo_span as EV
    H = EV.histories()
    rng = np.random.default_rng(seed)
    rows = []

    def rank_next(f, z, R):
        n = len(f)
        cnt = np.zeros(R)
        for r in range(R):
            order = np.lexsort((rng.random(n), -np.asarray(f)))
            par = [z[i] for i in order[: n // 2]]
            kids = []
            for _ in range(n - n // 2):
                a, b = rng.choice(len(par), 2, replace=False)
                c = par[min(a, b)]
                kids.append(1 - c if rng.random() < 0.2 else c)
            cnt[r] = sum(par) + sum(kids)
        return cnt
    for (m, ln), h in sorted(H.items()):
        cc = [sum(p["central"] for p in g["population"]) for g in h]
        for gq in range(len(h) - 1):
            pop = h[gq]["population"]
            f = np.array([p["fitness"] for p in pop], float)
            z = np.array([int(p["central"]) for p in pop])
            rk = rank_next(f, z, reps)
            p_sel = float((f * z).sum() / f.sum())
            lin = len(z) * (p_sel + 0.1 * (1 - 2 * p_sel))
            rows.append({"model": MLAB.get(m, m), "line": ln, "gen": gq, "central": cc[gq], "obs_next": cc[gq + 1],
                         "rank_next": float(rk.mean()), "rank_lo": float(np.percentile(rk, 2.5)),
                         "rank_hi": float(np.percentile(rk, 97.5)), "linear_next": lin,
                         "fit_central": float(f[z == 1].mean()) if z.sum() else np.nan,
                         "fit_self": float(f[z == 0].mean()) if (1 - z).sum() else np.nan, "kind": "one-step"})
        # forecast from generation 0
        pop = h[0]["population"]
        f = np.array([p["fitness"] for p in pop], float)
        z = np.array([int(p["central"]) for p in pop])
        mc, sc = f[z == 1].mean(), f[z == 0].mean()
        sd = float(np.sqrt((np.var(f[z == 1], ddof=1) + np.var(f[z == 0], ddof=1)) / 2))
        traj = np.zeros((reps, len(h)))
        traj_lin = np.zeros(len(h))
        traj_lin[0] = z.sum()
        pl = z.mean()
        for r in range(reps):
            zz = z.copy()
            traj[r, 0] = zz.sum()
            for gq in range(1, len(h)):
                ff = np.where(zz == 1, mc, sc) + rng.normal(0, sd, len(zz))
                order = np.lexsort((rng.random(len(zz)), -ff))
                par = [zz[i] for i in order[: len(zz) // 2]]
                kids = []
                for _ in range(len(zz) - len(zz) // 2):
                    a, b = rng.choice(len(par), 2, replace=False)
                    c = par[min(a, b)]
                    kids.append(1 - c if rng.random() < 0.2 else c)
                zz = np.array(par + kids)
                traj[r, gq] = zz.sum()
        for gq in range(1, len(h)):
            fbar = pl * mc + (1 - pl) * sc
            ps = pl * mc / fbar
            pl = ps + 0.1 * (1 - 2 * ps)
            traj_lin[gq] = 10 * pl
        for gq in range(1, len(h)):
            rows.append({"model": MLAB.get(m, m), "line": ln, "gen": gq, "central": cc[0], "obs_next": cc[gq],
                         "rank_next": float(traj[:, gq].mean()), "rank_lo": float(np.percentile(traj[:, gq], 2.5)),
                         "rank_hi": float(np.percentile(traj[:, gq], 97.5)), "linear_next": float(traj_lin[gq]),
                         "fit_central": float(mc), "fit_self": float(sc), "kind": "forecast from generation 0"})
    return pd.DataFrame(rows)


def cmd_select(args):
    import nc_theory as TH
    S = TH.t3_studies()
    recs, coefs = [], []
    for st in S:
        o, c = selection_study(st)
        recs += o
        coefs.append(c)
    R = pd.DataFrame(recs)
    C = pd.DataFrame(coefs)
    R.to_csv(OUT / "selection_cells.csv", index=False)
    C.to_csv(OUT / "selection_coefficients.csv", index=False)
    # scores of each law: final frequency (MAE over the non-random regimes; inside the drift interval of a mean over
    # runs) and the per-generation selection (mean over generations of the predicted minus the measured term, expected
    # offspring)
    Q = R[R.regime != "R"]
    out = []
    for kind in ("linear", "rank"):
        for src in ("premise", "evolution"):
            for var in ("meanvar", "realized"):
                col = f"final|{kind}|{src}|{var}"
                e = Q[col] - Q.final_obs
                half = 1.96 * Q.drift_sd / np.sqrt(Q.runs)
                tot = Q[f"between|{kind}|{src}"] + Q[f"within|{kind}|{src}"]
                out.append({"law": {"linear": "T3 linear response", "rank": "rank-based tournament response"}[kind],
                            "coefficients": src, "variances": {"meanvar": "mean over generations (T3)",
                                                               "realized": "realized each generation"}[var],
                            "cells": len(Q), "final_MAE": float(e.abs().mean()), "final_bias": float(e.mean()),
                            "inside_drift": int((e.abs() <= half).sum()),
                            "dir_correct": int((np.sign(Q[col] - 0.5) == np.sign(Q.final_obs - 0.5)).sum()),
                            "term_MAE": float((tot - Q.meas_total).abs().mean()),
                            "between_MAE": float((Q[f"between|{kind}|{src}"] - Q.meas_between).abs().mean()),
                            "within_MAE": float((Q[f"within|{kind}|{src}"] - Q.meas_within).abs().mean()),
                            "gen_MAE": float(Q[f"gen_err|{kind}|{src}"].mean()),
                            "total_sign": int((np.sign(tot) == np.sign(Q.meas_total)).sum())})
    # the null law: no selection (mutation only from 0.5 stays 0.5)
    e0 = 0.5 - Q.final_obs
    out.append({"law": "no selection (drift only)", "coefficients": "-", "variances": "-", "cells": len(Q),
                "final_MAE": float(e0.abs().mean()), "final_bias": float(e0.mean()),
                "inside_drift": int((e0.abs() <= 1.96 * Q.drift_sd / np.sqrt(Q.runs)).sum()),
                "dir_correct": 0, "term_MAE": float(Q.meas_total.abs().mean()), "between_MAE": float(Q.meas_between.abs().mean()),
                "within_MAE": float(Q.meas_within.abs().mean()), "gen_MAE": np.nan, "total_sign": 0})
    L = pd.DataFrame(out)
    L.to_csv(OUT / "selection_law_comparison.csv", index=False)
    EVS = evo_span_law(reps=args.boot)
    EVS.to_csv(OUT / "selection_evo_span.csv", index=False)
    ev = []
    for kind, g in EVS.groupby("kind"):
        ev.append({"kind": kind, "transitions": len(g), "rank_MAE": float((g.rank_next - g.obs_next).abs().mean()),
                   "linear_MAE": float((g.linear_next - g.obs_next).abs().mean()),
                   "rank_inside": int(((g.obs_next >= g.rank_lo) & (g.obs_next <= g.rank_hi)).sum())})
    pd.DataFrame(ev).to_csv(OUT / "selection_evo_span_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(L.round(4).to_string())
    print(C.round(4).to_string())
    print(pd.DataFrame(ev).round(3).to_string())


# ============================================================================= 6. write-up
CLAB = {"persist": "persistence", "loglin": "T1 log-linear (per model)", "loglin_centre": "centre log-linear, comparator flat",
        "linN": "straight line in N", "power": "power law, shared exponent", "saturating": "saturating in log N",
        "two_regime": "two regimes (break at 32)", "pooled": "shared slope, model intercepts",
        "pooled_anchor": "shared slope from the last calibration size", "hier": "hierarchical slope (to the mean)",
        "hier_price": "hierarchical slope ~ price tier", "hier_q8": "hierarchical slope ~ order quality at 8",
        "hier_eta": "hierarchical slope ~ error rise per token doubling", "mech_L": "mechanistic, errors on log tokens",
        "mech_B": "mechanistic, errors on log orders", "mech_L_far": "mechanistic, cross-district orders as errors"}
SETLAB = {"raw": "raw-report coordinators, nine models", "centres": "five centre designs, three inexpensive models",
          "text": "text task", "text-clean": "text task without generator cues"}


def _git_first(path):
    import subprocess
    r = subprocess.run(["git", "log", "--diff-filter=A", "--format=%h %cI", "--", str(path)], cwd=ROOT,
                       capture_output=True, text=True).stdout.strip().splitlines()
    return r[-1] if r else "not committed"


def figure_data():
    """Tidy figure data (experiments/nc/laws/figure_data)."""
    fd = OUT / "figure_data"
    fd.mkdir(exist_ok=True)
    P = pd.read_csv(OUT / "span_points.csv")
    E = pd.read_csv(OUT / "span_validation_errors.csv")
    keep = ["loglin", "saturating", "pooled", "mech_L", "mech_L_far", "persist"]
    a = E[(E.set == "raw") & E.candidate.isin(keep)][["protocol", "n_fit", "candidate", "series", "model", "n", "obs",
                                                       "pred", "err"]]
    a.to_csv(fd / "span_predictions_by_candidate.csv", index=False)
    P[P.design == RAW][["series", "model", "n", "S_c", "S_b", "D", "L", "B", "O", "quality", "far", "latency_s"]].to_csv(
        fd / "span_points_raw.csv", index=False)
    C = pd.read_csv(OUT / "rt_combined_cells.csv")
    C[["src", "cond", "mission", "design", "model", "seed", "D", "W_ideal", "W_real", "W_hat", "S_ideal", "S_real",
       "S_hat", "dS", "dW"]].to_csv(fd / "time_cells.csv", index=False)
    res = json.loads((OUT / "time_law.json").read_text())
    th = (res["wlat"]["W_inf"], res["wlat"]["D50"], res["wlat"]["h"])
    Dg = np.round(np.linspace(0, 3, 61), 3)
    pd.DataFrame({"D_ticks": Dg, "W_lat": w_lat(Dg, th)}).to_csv(fd / "time_wlat_curve.csv", index=False)
    pj = json.loads(PRED_JSON.read_text())
    rows = []
    for r in pj["point"]:
        it = pj["intervals"][f"{r['world']}|{r['n']}"]
        rows.append({k: r[k] for k in ("world", "n", "D", "W", "S_flat", "S_hier", "S_contact Mosaic", "S_threshold2")}
                    | {"S_flat_lo": it["S_flat"][0], "S_flat_hi": it["S_flat"][1], "S_hier_lo": it["S_hier"][0],
                       "S_hier_hi": it["S_hier"][1]})
    pd.DataFrame(rows).to_csv(fd / "predictions_realtime.csv", index=False)
    S = pd.read_csv(OUT / "selection_cells.csv")
    S.to_csv(fd / "selection_final_frequencies.csv", index=False)
    pd.read_csv(OUT / "selection_evo_span.csv").to_csv(fd / "selection_evo_span.csv", index=False)


def section_md() -> str:
    P = pd.read_csv(OUT / "span_points.csv")
    Cc = pd.read_csv(OUT / "span_cells.csv")
    Tp = pd.read_csv(OUT / "text_points.csv")
    Ssum = pd.read_csv(OUT / "span_validation_summary.csv")
    E = pd.read_csv(OUT / "span_validation_errors.csv")
    Rk = pd.read_csv(OUT / "span_rank_robustness.csv")
    tl = json.loads((OUT / "time_law.json").read_text())
    pj = json.loads(PRED_JSON.read_text())
    SL = pd.read_csv(OUT / "selection_law_comparison.csv")
    SC = pd.read_csv(OUT / "selection_cells.csv")
    CO = pd.read_csv(OUT / "selection_coefficients.csv")
    EV = pd.read_csv(OUT / "selection_evo_span.csv")
    EVs = pd.read_csv(OUT / "selection_evo_span_summary.csv")
    RC = pd.read_csv(OUT / "rt_combined_cells.csv")
    reg = _git_first(PRED_MD)
    raw = Ssum[Ssum.set == "raw"]

    def sget(pr, nf, c, col="MAE", st="raw"):
        v = Ssum[(Ssum.set == st) & (Ssum.protocol == pr) & (Ssum.n_fit == nf) & (Ssum.candidate == c)][col]
        return float(v.iloc[0]) if len(v) else np.nan

    def best(pr, nf, st="raw", col="MAE"):
        g = Ssum[(Ssum.set == st) & (Ssum.protocol == pr) & (Ssum.n_fit == nf)].sort_values(col)
        return g.candidate.iloc[0], float(g[col].iloc[0])
    gE = E[(E.set == "raw") & (E.protocol == "lomo") & (E.candidate == "loglin")]
    tau = float(np.sqrt(np.mean(np.square(gE.err / (gE.x - 2)))))
    # leave-one-model-out tau and coverage of the T1 interval in the LOMO protocol
    cov = []
    for m in gE.model.unique():
        o = gE[gE.model != m]
        t_m = float(np.sqrt(np.mean(np.square(o.err / (o.x - 2)))))
        g = gE[gE.model == m]
        cov += list(np.abs(g.err) <= Z95 * t_m * (g.x - 2))
    k = tl["k_origin"]
    kb = tl["k_by_set"]
    wl, rd = tl["wlat"], tl["radio"]
    L = [HEAD, "",
         ("Exploratory model comparison on stored episodes only (no model call, no API cost). Code: scripts/nc_laws.py "
          "(`data`, `span`, `time`, `predict`, `select`, `md`); tables and figure data in experiments/nc/laws (span_cells, "
          "span_points, text_points, span_validation_errors and _summary, span_rank_robustness, rt_cells, rt_pairs, "
          "rt_combined_cells, time_law.json, time_law_boot, predictions_realtime.json and _draws, selection_cells, "
          "selection_coefficients, selection_law_comparison, selection_evo_span, figure_data/); plain-language summary "
          "experiments/nc/laws/summary.md. The real-time predictions for the pre-registered real-time span study were "
          f"written by this script and committed and pushed in {reg} before that study's main episodes "
          "(paper_nc/notes/law_predictions_realtime.md); the comparisons below were written afterwards, so every "
          "part of this section except those predictions is exploratory."), ""]
    # ---------------------------------------------------------------- summary
    b_l, b_lv = best("lomo", 32)
    b_e, b_ev = best("extrap", 32)
    b_e6, b_e6v = best("extrap", 64)
    pb = Rk[(Rk.set == "raw")]
    margin = max(sget(pr, nf, "loglin") - best(pr, nf)[1] for pr, nf in (("lomo", 32), ("extrap", 32), ("extrap", 64)))
    margin_m = max(sget(pr, nf, "loglin", "MAE_per_model") - best(pr, nf, col="MAE_per_model")[1]
                   for pr, nf in (("lomo", 32), ("extrap", 32), ("extrap", 64)))
    qv = {m: P[(P.series == f"{m} | {DLAB[RAW]}")].sort_values("n") for m in ("Gemini 3.1 Flash-Lite", "Gemini 2.5 Flash-Lite")}
    L += ["### Summary", ""]
    L += [f"- Span law. Over the nine models' raw-report coordinators ({int(raw[(raw.protocol == 'lomo') & (raw.candidate == 'loglin')].points.iloc[0])} "
          f"test points beyond 32 drones, five of them Argon's 64-1,024), T1's per-model log-linear form has a mean "
          f"absolute error of {sget('lomo', 32, 'loglin'):.3f} in leave-one-model-out prediction and "
          f"{sget('extrap', 32, 'loglin'):.3f} / {sget('extrap', 64, 'loglin'):.3f} when every model is fitted on "
          f"8-32 / 8-64 drones; the lowest errors were {CLAB[b_l]} {b_lv:.3f}, {CLAB[b_e]} {b_ev:.3f} and {CLAB[b_e6]} "
          f"{b_e6v:.3f}. The largest margin of any candidate over T1 in any protocol is {margin:.3f} (by point) and "
          f"{margin_m:.3f} (per model); in resamples of the test models the best candidate changes often (table "
          "below). The pooled slope loses "
          f"(MAE {sget('lomo', 32, 'pooled'):.3f} leave-one-model-out, {sget('extrap', 32, 'pooled'):.3f} from 8-32 drones), "
          f"because it predicts Argon's flat advantage to fall like the others' (Argon MAE {sget('lomo', 32, 'pooled', 'MAE_argon'):.3f}); "
          f"without Argon it is also worse than T1 ({sget('lomo', 32, 'pooled', 'MAE_no_argon'):.3f} against "
          f"{sget('lomo', 32, 'loglin', 'MAE_no_argon'):.3f}). A straight line in N fails "
          f"({sget('lomo', 32, 'linN'):.3f}).",
          f"- The mechanistic two-step law (order errors on log prompt tokens, a shared kappa) predicts Argon best among "
          f"the forms with a slope (MAE {sget('lomo', 32, 'mech_L', 'MAE_argon'):.3f} against T1's "
          f"{sget('lomo', 32, 'loglin', 'MAE_argon'):.3f}) but fails for Gemini 3.1 and 2.5 Flash-Lite, whose error "
          "shares do not map onto their losses; counting cross-district orders as errors captures gpt-oss 20B's "
          f"accelerating decline and gives the smallest worst-case error from 8-32 drones "
          f"({sget('extrap', 32, 'mech_L_far', 'max_abs'):.3f} against T1's {sget('extrap', 32, 'loglin', 'max_abs'):.3f}) "
          f"but loses on Argon. Persistence is best for Argon (MAE {sget('lomo', 32, 'persist', 'MAE_argon'):.3f}) and "
          "worst for the declining models. So the mechanistic law wins only where its error measure tracks the loss, "
          "and no single form fits both the declining inexpensive models and Argon's flat 64-1,024.",
          f"- Selected span law: T1, D(N) = D_8 - beta_m log2(N/8), with beta_m calibrated per model on 8-32 drones and "
          f"the prediction interval point +/- 1.96 tau (log2 N - 5), tau = {tau:.4f} per doubling beyond 32 drones "
          f"(leave-one-model-out errors; {int(np.sum(cov))} of {len(cov)} held-out points inside the interval built from "
          "the other models).",
          f"- Time. The waiting share follows W = 1 - (1 - W_0)(1 - W_lat(D)): a radio term W_0 (logit-linear in log2 N, "
          f"slope {rd['b']:.3f}) and a steep latency term W_lat = {wl['W_inf']:.2f} D^h/(D^h + {wl['D50']:.2f}^h), "
          f"h = {wl['h']:.1f}, in ticks per call D = T/10 s with T = overhead + L/prefill + O/decode (fit MAE "
          f"{tl['w_fit']['mae']:.3f}, leave-one-cell-out {tl['w_fit']['loo_mae']:.3f} over {wl['cells']} cells). The score "
          f"lost per unit of extra waiting is k = {k['k']:.3f} pooled over the realistic study's 27 cells and E3's 12 "
          f"(leave-one-out MAE {k['loo_mae']:.3f} against {tl['k_null']['loo_mae']:.3f} with no time term; on "
          f"mission means {tl['k_means']['loo_mae']:.3f} against {tl['k_means']['null_loo_mae']:.3f}). Every set of constrained "
          "coordinator cells both waits more and scores less. The pooled k times the observed extra waiting gives "
          f"Argon's mean loss in E3 as {k['k'] * kb['E3 (Gemini 4 Argon)']['dW']:.3f} (observed "
          f"{-kb['E3 (Gemini 4 Argon)']['dS']:.3f}) and the Flash-Lite cells' as "
          f"{k['k'] * kb['realistic27 (Gemini Flash-Lite models)']['dW']:.3f} (observed "
          f"{-kb['realistic27 (Gemini Flash-Lite models)']['dS']:.3f}), so time accounts for why Argon loses more than "
          f"the inexpensive coordinators (its drones wait {kb['E3 (Gemini 4 Argon)']['dW']:.2f} more of their time "
          f"against {kb['realistic27 (Gemini Flash-Lite models)']['dW']:.2f}), but not for all of the loss: k differs between models "
          f"(Flash-Lite cells {kb['realistic27 (Gemini Flash-Lite models)']['k_own']:.2f}, Argon "
          f"{kb['E3 (Gemini 4 Argon)']['k_own']:.2f}, gpt-oss 20B {kb['gpt-oss 20B (realistic study)']['k_own']:.2f}), "
          "and latency is confounded with model identity in the stored cells.",
          f"- Registered real-time predictions (rt-clustered and rt-wildfire, 16-256 drones; committed in {reg}): Argon's "
          "flat coordinator " + ", ".join(f"{r['n']}: {r['S_flat']:.3f}" for r in pj['point'] if r['world'] == 'rt-clustered')
          + "; the hierarchy " + ", ".join(f"{r['n']}: {r['S_hier']:.3f}" for r in pj['point'] if r['world'] == 'rt-clustered')
          + "; contact Mosaic and threshold2 near flat at "
          + f"{np.mean([r['S_contact Mosaic'] for r in pj['point']]):.3f} and {np.mean([r['S_threshold2'] for r in pj['point']]):.3f}. "
          f"N*: below 16 drones for the flat centre (P = {pj['nstar_flat']['p_below_16']:.3f}) and for the hierarchy "
          f"(P = {pj['nstar_hier']['p_below_16']:.3f}): under realistic constraints the law predicts that no registered "
          "size has a centre ahead.",
          f"- Selection. With the premise teams' coefficients (out of sample), the rank-based tournament response with "
          f"each generation's realized variances predicts final gene frequencies best (MAE "
          f"{float(SL[(SL.law.str.startswith('rank')) & (SL.coefficients == 'premise') & SL.variances.str.startswith('realized')].final_MAE.iloc[0]):.3f}, "
          f"T3 {float(SL[(SL.law.str.startswith('T3')) & (SL.coefficients == 'premise') & SL.variances.str.startswith('mean')].final_MAE.iloc[0]):.3f}, "
          f"no selection {float(SL[SL.law.str.startswith('no')].final_MAE.iloc[0]):.3f}); per-generation selection terms "
          "from premise coefficients do not beat zero, while the rank form with the evolution episodes' coefficients "
          f"(in sample) does (MAE {float(SL[(SL.law.str.startswith('rank')) & (SL.coefficients == 'evolution')].term_MAE.iloc[0]):.4f} "
          f"against {float(SL[SL.law.str.startswith('no')].term_MAE.iloc[0]):.4f}). In the frontier group-selection "
          f"study the truncation (rank) rule predicts the next generation's central genomes with MAE "
          f"{float(EVs[EVs.kind == 'one-step'].rank_MAE.iloc[0]):.2f} genomes against "
          f"{float(EVs[EVs.kind == 'one-step'].linear_MAE.iloc[0]):.2f} for a linear response.", ""]
    # ---------------------------------------------------------------- data
    L += ["### Data: every stored D(N) point", "",
          ("D(N) = the centre's fraction rescued minus the best decentralized design in the cell, the mean of the two "
           "span worlds' means over seeds. Comparators: the span study's rule for the inexpensive models (per cell the "
           "best of bee, Mosaic and threshold2 with the same model; a variant adds contact-relay Mosaic), check A's rule "
           "for every other model (each design averaged over the three inexpensive models, then the best), and the "
           "frontier-span comparator for Argon at 8-1,024 drones (the best of threshold2, network Mosaic and contact "
           "Mosaic with fade 10, Gemini 2.5 Flash-Lite). Ingredients per deciding call (mean over calls, then cells): "
           "prompt tokens L, orders per call B (idle drones ordered), output tokens O (reasoning included), order quality "
           "(1 minus the no-valid-order, duplicate and stale shares), the cross-district share and the API latency of "
           "uncached calls. Text task: the coordinator's accuracy minus the registered best local design, 4-64 agents."), ""]
    cnt = Cc.groupby("study").agg(cells=("D", "size"), series=("series", "nunique")).reset_index()
    L += md_table(["study", "series", "cells"], [[r.study, r.series, r.cells] for r in cnt.itertuples()]
                  + [["text tasks", Tp.series.nunique(), int(Tp.seeds.sum())]]) + [""]
    rows = []
    for s, g in P[P.design.isin([RAW, TAB, SHD, TOOL, H2, BAT])].groupby("series"):
        g = g.sort_values("n")
        rows.append([s.replace(" | ", ", "), ", ".join(f"{int(r.n)}: {r.D:+.3f}" for r in g.itertuples()),
                     ", ".join(f"{r.L:,.0f}" if np.isfinite(r.L) else "-" for r in g.itertuples()),
                     ", ".join(f"{r.B:.1f}" if np.isfinite(r.B) else "-" for r in g.itertuples()),
                     ", ".join(f"{r.quality:.2f}" if np.isfinite(r.quality) else "-" for r in g.itertuples()),
                     ", ".join(f"{r.far:.2f}" if np.isfinite(r.far) else "-" for r in g.itertuples()),
                     ", ".join(f"{r.latency_s:.1f}" if np.isfinite(r.latency_s) else "-" for r in g.itertuples())])
    L += md_table(["series", "D(N) by size", "L", "B", "order quality", "cross-district share", "latency (s)"], rows) + [""]
    rows = [[s.replace(" | ", ", "), ", ".join(f"{int(r.n)}: {r.D:+.3f}" for r in g.sort_values("n").itertuples())]
            for s, g in P[~P.design.isin([RAW, TAB, SHD, TOOL, H2, BAT])].groupby("series")]
    rows += [[s.replace(" | ", ", "), ", ".join(f"{int(r.n)}: {r.D:+.3f}" for r in g.sort_values("n").itertuples())]
             for s, g in Tp.groupby("series")]
    L += md_table(["series (other designs; text tasks)", "D(N) by size"], rows) + [""]
    # ---------------------------------------------------------------- candidates
    L += ["### Candidate span laws and their validation", "",
          ("Candidates for D(N), x = log2(N/8): persistence (D at the largest calibration size); T1 (per-model intercept "
           "and slope in x); the centre's own score log-linear with the comparator held flat; a straight line in N; a "
           "power law ((N/8)^g - 1)/g with g shared across models; a saturating form s(1 - exp(-x/s)) with s shared; two "
           "regimes with a break at 32 drones and a shared ratio of the slopes beyond and before it; a shared slope with "
           "model intercepts (mean residual, or anchored at D(32) as the second test's registered alternative); "
           "hierarchical slopes, the model's calibrated slope shrunk toward the training models' mean or toward a "
           "regression on a measured covariate (order quality at 8 drones, the rise of the bad-order share per doubling "
           "of prompt tokens over 8-32 drones, or the price tier), with weights from the calibrated slope's sampling "
           "variance and the between-model variance; and the mechanistic two-step law: (i) each model's bad-order share "
           "e = 1 - order quality (optionally plus the cross-district share) linear in log2 L (or log2 B) on its "
           "calibration calls, with L(N) extrapolated as a power of N; (ii) the centre's score S_c = a_m - kappa e, "
           "kappa shared (within-model slope over the training points), and the comparator flat. Validation: "
           "leave-one-model-out ('lomo': shared parameters from the other models' points at every size, the model's own "
           "parameters from its points up to 32 drones, scored beyond 32) and extrapolation in N ('extrap': every "
           "parameter from all models' points up to 32 or 64 drones, scored beyond). Errors are observed minus "
           "predicted; MAE over points and the mean over models of each model's MAE ('per model'), so that Argon's five "
           "points do not dominate."), ""]
    for st in ("raw", "centres", "text", "text-clean"):
        g = Ssum[Ssum.set == st]
        if not len(g):
            continue
        prot = sorted({(r.protocol, int(r.n_fit)) for r in g.itertuples()}, key=lambda t: (t[0] != "lomo", t[1]))
        rows = []
        for c in [c for c in CLAB if c in set(g.candidate)]:
            r = [CLAB[c]]
            for pr, nf in prot:
                h = g[(g.protocol == pr) & (g.n_fit == nf) & (g.candidate == c)]
                if not len(h):
                    r += ["-"] * 3
                    continue
                h = h.iloc[0]
                r += [f"{h.MAE:.3f} ({h.MAE_per_model:.3f})", f"{h.max_abs:.3f}", s3(h.bias)]
            if st == "raw":
                h = g[(g.protocol == "lomo") & (g.candidate == c)].iloc[0]
                r += [f3(h.MAE_argon), f3(h.MAE_no_argon)]
            rows.append(r)
        head = ["candidate"]
        lo = "4" if st.startswith("text") else "8"
        for pr, nf in prot:
            lab = f"{pr} {(lo + '-' + str(nf)) if pr == 'extrap' else '(cal. to ' + str(nf) + ')'}"
            head += [f"{lab}: MAE (per model)", f"{lab}: max", f"{lab}: bias"]
        if st == "raw":
            head += ["lomo: Argon MAE", "lomo: MAE without Argon"]
        pts = int(g.points.iloc[0])
        L += [f"**{SETLAB[st]}** ({pts} test points in the first protocol):", ""] + md_table(head, rows) + [""]
    # rank robustness
    rows = []
    W = Rk[Rk.set == "raw"].pivot_table(index="candidate", columns=["protocol", "n_fit"], values="p_best")
    for c in [c for c in CLAB if c in W.index]:
        rows.append([CLAB[c]] + [f"{W.loc[c, col]:.2f}" for col in W.columns])
    L += ["Share of resamples of the test models (raw-report coordinators; models drawn with replacement) in which each "
          "candidate has the smallest MAE:", ""]
    L += md_table(["candidate"] + [f"{a} {b}" for a, b in W.columns], rows) + [""]
    # per-model errors
    keep = ["loglin", "saturating", "pooled_anchor", "hier_price", "mech_L", "mech_L_far", "persist"]
    g = E[(E.set == "raw") & (E.protocol == "lomo") & E.candidate.isin(keep)]
    Wm = g.pivot_table(index=["model", "n"], columns="candidate", values="err")
    rows = [[m, n] + [s3(Wm.loc[(m, n), c]) for c in keep] for (m, n) in Wm.index]
    L += ["Leave-one-model-out errors by model and size (observed minus predicted):", ""]
    L += md_table(["model", "N"] + [CLAB[c] for c in keep], rows) + [""]
    def thv(pr, nf, c):
        v = E[(E.set == "raw") & (E.protocol == pr) & (E.n_fit == nf) & (E.candidate == c)].theta
        vals = sorted({x for x in v})
        return vals
    parts = []
    for c, nm in (("power", "exponent g"), ("saturating", "scale s"), ("two_regime", "(break, slope ratio)"),
                  ("pooled", "shared slope"), ("mech_L", "kappa"), ("mech_L_far", "kappa")):
        def fm(vals):
            out = []
            for x in vals:
                y = json.loads(x)
                out.append(f"{y:.3f}" if isinstance(y, (int, float)) else "(" + ", ".join(f"{z:.1f}" for z in y) + ")")
            return out
        e32, e64 = fm(thv("extrap", 32, c)), fm(thv("extrap", 64, c))
        lv = [json.loads(x) for x in thv("lomo", 32, c)]
        rng_ = (f"{min(lv):.3f} to {max(lv):.3f}" if all(isinstance(x, (int, float)) for x in lv)
                else ", ".join("(" + ", ".join(f"{z:.1f}" for z in x) + ")" for x in lv))
        parts.append(f"{CLAB[c]}: {nm} {', '.join(e32)} (fit 8-32), {', '.join(e64)} (fit 8-64), {rng_} over the "
                     "leave-one-model-out folds")
    L += ["Shared parameters (raw-report coordinators): " + "; ".join(parts) + ". (The two-regime ratio cannot be "
          "estimated from 8-32 drones and is then 1, which makes the form T1; a saturating scale near 50 doublings is "
          "a straight line in log N.)", ""]
    Tl = Ssum[Ssum.set == "text"]
    Tc = Ssum[Ssum.set == "text-clean"]
    L += [f"Second domain (text task, 4-64 agents, calibration to 16): T1's MAE {float(Tl[(Tl.protocol == 'lomo') & (Tl.candidate == 'loglin')].MAE.iloc[0]):.3f}; "
          f"best {CLAB[Tl[Tl.protocol == 'lomo'].sort_values('MAE').candidate.iloc[0]]} "
          f"{Tl[Tl.protocol == 'lomo'].MAE.min():.3f} (the comparator at four agents is noisy); without generator cues "
          f"T1 {float(Tc[(Tc.protocol == 'lomo') & (Tc.candidate == 'loglin')].MAE.iloc[0]):.3f}, best "
          f"{CLAB[Tc[Tc.protocol == 'lomo'].sort_values('MAE').candidate.iloc[0]]} {Tc[Tc.protocol == 'lomo'].MAE.min():.3f}. "
          "The order-error measures do not exist in the text task, so the mechanistic and covariate forms that need "
          "them were not run there.", ""]
    L += [f"Selected law: T1 with tau = {tau:.4f} per doubling beyond 32 drones (point +/- 1.96 tau (log2 N - 5)); "
          f"held-out coverage {int(np.sum(cov))} of {len(cov)}. It holds for the declining models and the frontier model "
          "up to 128 drones; it misses gpt-oss 20B's acceleration (errors to "
          f"{float(gE[gE.model == 'gpt-oss 20B'].err.min()):+.3f}) and Argon's flat 256-1,024 (errors to "
          f"{float(gE[gE.model == ARGON].err.max()):+.3f}, the projected crossing that did not come).", ""]
    # ---------------------------------------------------------------- time
    L += ["### The time term", "",
          (f"Latency: the realistic layer charges each call T = overhead + L/prefill + O/decode (natureenv/realtime.py; "
           f"Argon at E3's registered 2.78 s, 18,300 and 86 tokens/s; the inexpensive models at their registered "
           f"speeds), and the coordinator's ticks per cycle follow D = {tl['D_vs_sec']['slope']:.3f} x T/10 s over "
           f"{tl['D_vs_sec']['cells']} cells (MAE {tl['D_vs_sec']['mae']:.3f} ticks). Waiting: W = 1 - (1 - W_0)(1 - W_lat(D)) with "
           f"W_0 the latency-free waiting share under the radio (logit W_0 = {rd['a']['rt-clustered']:.3f} (clustered), "
           f"{rd['a']['rt-wildfire']:.3f} (wildfire) + {rd['b']:.3f} log2(N/32), the rule-based coordinator's "
           f"{rd['cells']} cells), or the idealized waiting share where the radio is ideal (latency-only cells, the "
           f"frontier real-time arm), and W_lat(D) = {wl['W_inf']:.3f} D^h/(D^h + {wl['D50']:.3f}^h), h = {wl['h']:.2f}, "
           f"fitted on {wl['cells']} language-model coordinator cells (fit MAE {tl['w_fit']['mae']:.3f}, leave-one-cell-out "
           f"{tl['w_fit']['loo_mae']:.3f}). Score loss: S_real - S_ideal = -k (W_real - W_ideal)."), ""]
    rows = [[g, v["cells"], f"{v['mae']:.3f}", s3(v["bias"]), ", ".join(f"{x:.2f}" for x in v["theta"])]
            for g, v in tl["w_lso"].items()]
    L += ["Waiting law, leave one source out (fit without the source, predict its cells):", ""]
    L += md_table(["left out", "cells", "MAE", "bias", "W_inf, D50, h refitted"], rows) + [""]
    rows = [["pooled, through the origin (realistic 27 + E3 12)", f"{k['k']:.3f}", f"{k['fit_mae']:.3f}", f"{k['loo_mae']:.3f}",
             f"{k['loo_rmse']:.3f}"],
            ["pooled, with an intercept", f"{tl['k_intercept']['k']:.3f} (c {tl['k_intercept']['c']:+.3f})",
             f"{tl['k_intercept']['fit_mae']:.3f}", f"{tl['k_intercept']['loo_mae']:.3f}", f"{tl['k_intercept']['loo_rmse']:.3f}"],
            ["per model", ", ".join(f"{m} {v:.3f}" for m, v in tl["k_model"].items() if m not in ("loo_mae", "loo_rmse")),
             "-", f"{tl['k_model']['loo_mae']:.3f}", f"{tl['k_model']['loo_rmse']:.3f}"],
            ["no time term (mean change)", "-", "-", f"{tl['k_null']['loo_mae']:.3f}", f"{tl['k_null']['loo_rmse']:.3f}"],
            ["pooled, mission-and-model means", f"{tl['k_means']['k']:.3f}", "-",
             f"{tl['k_means']['loo_mae']:.3f} (no time term {tl['k_means']['null_loo_mae']:.3f})", "-"]]
    L += ["Score loss on the extra waiting share (fitting cells; leave-one-out errors):", ""]
    L += md_table(["fit", "k", "fit MAE", "leave-one-out MAE", "leave-one-out RMSE"], rows) + [""]
    rows = [[nm, v["cells"], s3(v["dS"]), f"{v['dW']:.3f}", f3(v["k_own"]), f"{v['err_mae_pooled_k']:.3f}",
             s3(v["err_bias_pooled_k"])] for nm, v in kb.items()]
    L += ["By set of cells (mean change of score and of waiting share; the set's own k; errors with the pooled k and the "
          "observed waiting share):", ""]
    L += md_table(["cells", "n", "score change", "waiting change", "own k", "MAE, pooled k", "bias, pooled k"], rows) + [""]
    rows = [[c["src"], c["cond"], DLAB.get(c["design"], c["design"]), c["model"], c["cells"], f"{c['S_real']:.3f}",
             f"{c['S_hat']:.3f}", f"{c['W_real']:.3f}", f"{c['W_hat']:.3f}", f"{c['mae']:.3f}", s3(c["bias"])]
            for c in tl["combined"]]
    L += ["The combined law S_real = S_ideal - k (W_hat - W_ideal), with W_hat from the waiting law and D from the "
          "first-principles latency of each cell's own tokens, against every stored constrained centre cell (pooled k):", ""]
    L += md_table(["source", "condition", "centre", "model", "cells", "observed", "predicted", "W observed", "W predicted",
                   "MAE", "bias"], rows) + [""]
    L += [("For a new team size the combined law takes S_ideal(N) from the span law (the centre's own turn-based "
           "slope), T(N) from the tokens' growth in N, W(N) from the waiting law and k from the model's stored cells: "
           "S_centre(N, model, time) = S_ideal(N) - k_model [1 - (1 - W_0(N))(1 - W_lat(T(N)/10 s)) - W_ideal]."), ""]
    # ---------------------------------------------------------------- predictions
    L += ["### Registered predictions for the real-time span study", "",
          (f"Fixed in paper_nc/notes/law_predictions_realtime.md, committed and pushed in {reg} before the study's main "
           "episodes (the file holds the law, its parameters, the interval method and sensitivity rows). Mean of the two "
           "worlds, 95% intervals for three-seed means:"), ""]
    rows = []
    for n in PRED_SIZES:
        b = [r for r in pj["point"] if r["n"] == n]
        it = pj["intervals"][f"both|{n}"]
        mean = lambda kk: float(np.mean([r[kk] for r in b]))  # noqa: E731
        rows.append([n, f"{mean('T_s'):.1f}", f"{mean('W'):.3f}",
                     f"{mean('S_flat'):.3f} [{it['S_flat'][0]:.3f}, {it['S_flat'][1]:.3f}]",
                     f"{mean('S_hier'):.3f} [{it['S_hier'][0]:.3f}, {it['S_hier'][1]:.3f}]",
                     f"{mean('S_contact Mosaic'):.3f}", f"{mean('S_threshold2'):.3f}",
                     f"{mean('gap_flat'):+.3f} [{it['gap_flat'][0]:+.3f}, {it['gap_flat'][1]:+.3f}]",
                     f"{it['p_hier_above_flat']:.2f}"])
    L += md_table(["N", "Argon call (s)", "W flat", "Argon flat", "Argon hierarchy", "contact Mosaic", "threshold2",
                   "flat minus best decentralized", "P(hierarchy above flat)"], rows) + [""]
    L += [("The study's pre-registration (paper_nc/notes/prereg_realtime_crossing.md) runs seeds 0-4 and the "
           "two-level hierarchy of rescueenv/realtime.py (groups of about ten); the registered intervals were built for "
           "three-seed means, so they are somewhat wider than a five-seed mean needs."), ""]
    L += [f"N* (flat centre against the better of contact Mosaic and threshold2): below 16 drones, P = "
          f"{pj['nstar_flat']['p_below_16']:.3f} (beyond 256: {pj['nstar_flat']['p_beyond_256']:.3f}); hierarchy: below 16, "
          f"P = {pj['nstar_hier']['p_below_16']:.3f}.", ""]
    # ---------------------------------------------------------------- selection
    L += ["### The selection law", "",
          ("Stored outcomes: the costless share and help genes (C2) under I, G, G25, K and R (five runs each) and the "
           "costly share and help arms under I, G, K and R (seven or eight runs), eight generations of 64 drones in 8 "
           "teams; the premise stage's randomized teams; the evolution episodes; and the frontier-model group-selection "
           "study (regime R3, 16 drones, two Gemini 2.5 Flash-Lite and two Gemini 4 Argon lines). Laws: T3 (linear "
           "response: expected offspring = 1 + s (credit - mean), credit linear in own and teammates' genes, team "
           "tournaments s_T tau); a rank-based tournament response (expected offspring = twice the probability of "
           "winning a binary tournament, ties half, estimated directly as pairwise-dominance slopes on the differences "
           "of own and teammates' genes, or of team-mean genes, so that ties and noise shrink the response); each with "
           "the mean variances of T3's iteration or each generation's realized variances and covariances. With measured "
           "relatedness r, Hamilton's rule s V (r b - c) is algebraically the sum of the two I terms, so it gives the "
           "same prediction as the linear law. Coefficients from the premise teams predict the evolution runs out of "
           "sample; the evolution episodes' coefficients are in sample."), ""]
    rows = [[r.law, r.coefficients, r.variances, f"{r.final_MAE:.3f}", s3(r.final_bias), f"{int(r.inside_drift)} of {int(r.cells)}",
             f"{int(r.dir_correct)}", f"{r.term_MAE:.4f}", f"{r.between_MAE:.4f}", f"{r.within_MAE:.4f}",
             f4(r.gen_MAE), f"{int(r.total_sign)}"] for r in SL.itertuples()]
    L += ["Final frequency (14 non-random gene and regime cells) and the per-generation selection (predicted minus "
          "measured with expected offspring):", ""]
    L += md_table(["law", "coefficients", "variances", "final MAE", "final bias", "inside drift interval",
                   "direction right", "total-term MAE", "between MAE", "within MAE", "per-generation MAE", "total sign right"],
                  rows) + [""]
    rows = [[r.label, r.regime, r.runs, f"{r.final_obs:.3f}", f"{r._asdict()['_10']:.3f}" if False else
             f"{getattr(r, 'final_obs'):.3f}"] for r in SC.itertuples()][:0]
    cols = ["final|linear|premise|meanvar", "final|rank|premise|realized", "final|linear|evolution|meanvar",
            "final|rank|evolution|realized"]
    rows = [[r["label"], r["regime"], int(r["runs"]), f"{r['final_obs']:.3f} ({r['final_sd']:.3f})"]
            + [f"{r[c]:.3f}" for c in cols] + [s4(r["meas_total"]), s4(r["between|linear|premise"] + r["within|linear|premise"]),
                                               s4(r["between|rank|premise"] + r["within|rank|premise"])]
            for _, r in SC.iterrows()]
    L += md_table(["gene", "regime", "runs", "observed final (SD)", "T3 premise", "rank, realized, premise",
                   "T3 evolution", "rank, realized, evolution", "measured total per generation", "T3 premise total",
                   "rank premise total"], rows) + [""]
    rows = [[r["label"], f"{r['c|premise']:+.3f} / {r['b|premise']:+.3f}", f"{r['tau|premise']:+.3f}",
             f"{r['g_own|premise']:+.4f} / {r['g_mates|premise']:+.4f}", f"{r['g_team|premise']:+.3f}",
             f"{r['ties|premise']:.2f} / {r['team_ties|premise']:.2f}",
             f"{r['c|evolution']:+.3f} / {r['b|evolution']:+.3f}", f"{r['tau|evolution']:+.3f}",
             f"{r['g_own|evolution']:+.4f} / {r['g_mates|evolution']:+.4f}", f"{r['g_team|evolution']:+.3f}",
             f"{r['ties|evolution']:.2f} / {r['team_ties|evolution']:.2f}",
             f"{r['transfer_r|premise->evolution']:+.3f} / {r['transfer_r|evolution->premise']:+.3f}"]
            for _, r in CO.iterrows()]
    L += ["Coefficients (linear: cost c and benefit b of the credit model, tau; rank: pairwise-dominance slopes on own "
          "and teammates' genes and on the team-mean gene; tied pairs), premise and evolution, and the transfer of "
          "the credit model (correlation of predicted with observed drone credits, premise to evolution / evolution to "
          "premise):", ""]
    L += md_table(["gene", "premise c / b", "premise tau", "premise rank own / mates", "premise rank team",
                   "premise ties (drones / teams)", "evolution c / b", "evolution tau", "evolution rank own / mates",
                   "evolution rank team", "evolution ties", "transfer r"], rows) + [""]
    rows = [[r["model"], r["line"], r["gen"], r["central"], r["obs_next"], f"{r['rank_next']:.2f} [{r['rank_lo']:.0f}, {r['rank_hi']:.0f}]",
             f"{r['linear_next']:.2f}", f3(r["fit_central"]), f3(r["fit_self"])] for _, r in EV[EV.kind == "one-step"].iterrows()]
    L += ["Frontier group-selection study: central genomes in the next generation, predicted from the measured fitness "
          "of each generation by the study's own rule (truncation to the best half, binary-tournament parents on rank, "
          "control flips with probability 0.2) and by a linear (fitness-proportional) response with the same mutation:", ""]
    L += md_table(["model", "line", "generation", "central", "observed next", "rank rule [95%]", "linear",
                   "mean fitness, central", "mean fitness, decentralized"], rows) + [""]
    rows = [[r.kind, r.transitions, f"{r.rank_MAE:.2f}", f"{r.linear_MAE:.2f}", f"{r.rank_inside} of {r.transitions}"]
            for r in EVs.itertuples()]
    L += md_table(["prediction", "transitions", "rank rule MAE (genomes)", "linear MAE", "inside the rank rule's 95% range"],
                  rows) + [""]
    # ---------------------------------------------------------------- failures
    L += ["### What each law fails to explain", "",
          f"- T1 (selected span law): gpt-oss 20B's accelerating decline (errors to {float(gE[gE.model == 'gpt-oss 20B'].err.min()):+.3f} "
          f"at 128 drones) and Argon's flat 64-1,024 drones after its 8-32 drop (errors to {float(gE[gE.model == ARGON].err.max()):+.3f}). "
          "Per-model slopes from three sizes are noisy; partial pooling did not help on these nine models, and the "
          "pooled slope fails on Argon.",
          "- The mechanistic law: the score lost per unit of bad orders is not shared across models (Gemini 3.1 "
          f"Flash-Lite's order quality falls from {qv['Gemini 3.1 Flash-Lite'].quality.iloc[0]:.3f} to "
          f"{qv['Gemini 3.1 Flash-Lite'].quality.iloc[-1]:.3f} over 8-128 drones while its centre loses "
          f"{qv['Gemini 3.1 Flash-Lite'].S_c.iloc[0] - qv['Gemini 3.1 Flash-Lite'].S_c.iloc[-1]:.3f}; Gemini 2.5 "
          f"Flash-Lite's quality goes from {qv['Gemini 2.5 Flash-Lite'].quality.iloc[0]:.3f} to "
          f"{qv['Gemini 2.5 Flash-Lite'].quality.iloc[-1]:.3f} while it loses "
          f"{qv['Gemini 2.5 Flash-Lite'].S_c.iloc[0] - qv['Gemini 2.5 Flash-Lite'].S_c.iloc[-1]:.3f}); it works where the measured errors carry the loss (Argon, Gemini 2.5 Flash, Llama 4 "
          "Maverick; gpt-oss 20B once cross-district orders count). Order errors are measured only in the span worlds.",
          "- The time term: the steep rise of waiting between 0.5 and 0.8 ticks per call rests on one model on each side "
          "(gpt-oss 20B, Argon); k differs between models; the radio's own effect (orders based on old reports, lost "
          "orders) enters only through the waiting share; the two-level coordinator loses more than the law predicts "
          f"for the Flash-Lite models (bias {float([c['bias'] for c in tl['combined'] if c['design'] == H2 and c['model'] == 'Gemini 3.1 Flash-Lite' and c['cond'] == 'realistic'][0]):+.3f} "
          "for Gemini 3.1 Flash-Lite); the frontier real-time arm's losses are larger than the pooled k predicts.",
          "- The selection laws: the per-generation selection terms are small next to their sampling noise, so neither "
          "law predicts them out of sample better than zero; the costless help gene under kin selection reverses "
          "between the premise and evolution coefficients; the drone-credit models transfer poorly between the premise "
          "teams and the evolution episodes (correlations of predicted with observed drone credits at most "
          f"{float(CO[[c for c in CO.columns if c.startswith('transfer_r')]].abs().max().max()):.3f} in size).", ""]
    L += ["### Files", "",
          "scripts/nc_laws.py; experiments/nc/laws (tables, figure_data/, summary.md); "
          "paper_nc/notes/law_predictions_realtime.md (registered predictions).", ""]
    return "\n".join(L)


def f4(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.4f}"


def s4(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.4f}"


def summary_md() -> str:
    Ssum = pd.read_csv(OUT / "span_validation_summary.csv")
    tl = json.loads((OUT / "time_law.json").read_text())
    pj = json.loads(PRED_JSON.read_text())
    SL = pd.read_csv(OUT / "selection_law_comparison.csv")
    EVs = pd.read_csv(OUT / "selection_evo_span_summary.csv")
    reg = _git_first(PRED_MD)

    def sget(pr, nf, c, col="MAE"):
        v = Ssum[(Ssum.set == "raw") & (Ssum.protocol == pr) & (Ssum.n_fit == nf) & (Ssum.candidate == c)][col]
        return float(v.iloc[0])
    kb = tl["k_by_set"]
    margin = max(sget(pr, nf, "loglin") - Ssum[(Ssum.set == "raw") & (Ssum.protocol == pr) & (Ssum.n_fit == nf)].MAE.min()
                 for pr, nf in (("lomo", 32), ("extrap", 32), ("extrap", 64)))
    Pp = pd.read_csv(OUT / "span_points.csv")
    d1024 = float(Pp[(Pp.series == f"{ARGON} | {DLAB[RAW]} | frontier comparator") & (Pp.n == 1024)].D.iloc[0])
    fl = [r for r in pj["point"] if r["world"] == "rt-clustered"]
    hm = [(r["n"], r["S_hier"] - r["S_flat"]) for r in fl]
    xs = [i for i in range(len(hm) - 1) if hm[i][1] < 0 <= hm[i + 1][1]]
    if xs:
        i = xs[0]
        x0, x1 = math.log2(hm[i][0]), math.log2(hm[i + 1][0])
        hx = f"{2 ** (x0 + (x1 - x0) * (-hm[i][1]) / (hm[i + 1][1] - hm[i][1])):.0f} drones"
    else:
        hx = "no registered size"
    rk = SL[(SL.law.str.startswith("rank")) & (SL.coefficients == "premise") & SL.variances.str.startswith("realized")].iloc[0]
    t3 = SL[(SL.law.str.startswith("T3")) & (SL.coefficients == "premise") & SL.variances.str.startswith("mean")].iloc[0]
    L = ["# Laws of span of control, time and selection: what the stored data support", "",
         "Plain-language summary for writers. Numbers come from scripts/nc_laws.py on stored episodes (no model call); "
         "details and tables in experiments/RESULTS_NC.md, section 'Laws of span of control, time and selection'.", "",
         "## Span of control", "",
         f"- We compared {len(CLAB)} ways of describing how a central coordinator's lead over the best decentralized team "
         f"changes with team size, on nine models, predicting sizes the fit had not seen. The simplest law we already "
         f"had, a constant loss per doubling of the team with each model's own rate, predicted as well as anything "
         f"else: average error {sget('lomo', 32, 'loglin'):.3f} (fraction rescued) for a model left out of the fit, "
         f"{sget('extrap', 32, 'loglin'):.3f} when every model was fitted on 8-32 drones. No alternative was better by "
         f"more than {margin:.3f} in any test.",
         f"- A single rate shared by all models does worse ({sget('lomo', 32, 'pooled'):.3f}), mainly because the "
         "frontier model, Gemini 4 Argon, hardly declines at all. A straight line in team size is far worse.",
         "- A mechanistic version (the coordinator writes more bad orders as its prompt grows, and each bad order costs "
         "the same) works for some models, including Argon, but not for others: models differ in how much a bad order "
         "costs them. It explains gpt-oss 20B's accelerating decline only if orders sent to another district count as "
         "bad orders.",
         f"- Where the law fails: it overpredicts the frontier model's decline beyond 128 drones (Argon still led by "
         f"{d1024:.3f} at 1,024) and underpredicts the steepest inexpensive model's decline (gpt-oss 20B).", "",
         "## Time", "",
         f"- Under realistic constraints (calls take simulated time, a lossy mesh radio), a coordinator's drones spend "
         f"much of their time waiting for orders. The radio alone makes them wait about "
         f"{100 * float(w_radio('rt-clustered', 32, tl['radio'])):.0f}% of the time with 32 drones; slow calls add more, "
         f"and the extra waiting rises steeply once a call takes more than about {tl['wlat']['D50'] * 10:.0f} seconds "
         f"({tl['wlat']['D50']:.2f} of a 10-second tick).",
         f"- Each extra unit of waiting share costs about {tl['k_origin']['k']:.2f} of the score (fraction rescued). "
         f"With that rate, the extra waiting accounts for a loss of {tl['k_origin']['k'] * kb['E3 (Gemini 4 Argon)']['dW']:.2f} "
         f"of the {-kb['E3 (Gemini 4 Argon)']['dS']:.2f} the frontier model's coordinator lost under realistic "
         f"constraints, and for why it lost more than the inexpensive ones: its calls are slower and its drones waited {kb['E3 (Gemini 4 Argon)']['dW']:.2f} more of "
         f"their time against {kb['realistic27 (Gemini Flash-Lite models)']['dW']:.2f}. It does not explain everything: "
         "models differ in how much waiting costs them, and slow calls and model identity cannot be separated in the "
         "stored data.",
         f"- Registered prediction (committed in {reg}, before the real-time span study's main episodes): in the "
         "realistic worlds Argon's flat coordinator rescues "
         + ", ".join(f"{r['S_flat']:.2f} at {r['n']}" for r in fl)
         + " drones, a deeper hierarchy about " + ", ".join(f"{r['S_hier']:.2f}" for r in fl)
         + f", and inexpensive contact-relay Mosaic and threshold2 about {np.mean([r['S_contact Mosaic'] for r in pj['point']]):.2f} "
           f"and {np.mean([r['S_threshold2'] for r in pj['point']]):.2f} at every size. The predicted crossing size is "
           f"below 16 drones (probability {pj['nstar_flat']['p_below_16']:.2f}): in real time the centre is not "
           "expected to lead at any size tested, and the hierarchy is expected to overtake the flat coordinator "
           f"near {hx}.", "",
         "## Selection", "",
         f"- Tournaments respond to ranks, and many drones tie. A version of the selection law that uses the "
         f"probability of winning a tournament (ties counted) and the actual mix of genes in each generation predicted "
         f"final gene frequencies best from the premise teams (average error {rk.final_MAE:.3f}, against "
         f"{t3.final_MAE:.3f} for the linear law and {float(SL[SL.law.str.startswith('no')].final_MAE.iloc[0]):.3f} "
         "for no selection).",
         "- Neither law predicts the small per-generation selection terms better than zero when the coefficients come "
         "from other episodes; these terms are within their noise.",
         f"- In the frontier-model group-selection study, the rank rule (keep the best half) predicts how many central "
         f"genomes the next generation has to within {float(EVs[EVs.kind == 'one-step'].rank_MAE.iloc[0]):.1f} of 10, "
         f"against {float(EVs[EVs.kind == 'one-step'].linear_MAE.iloc[0]):.1f} for a linear response.", ""]
    return "\n".join(L)


def cmd_md(args):
    figure_data()
    (OUT / "summary.md").write_text(summary_md() + "\n")
    md = section_md()
    (OUT / "section.md").write_text(md + "\n")
    if args.no_md:
        print(md[:3000])
        return
    text = RESULTS.read_text()
    if HEAD in text:
        raise SystemExit("the section is already in RESULTS_NC.md")
    RESULTS.write_text(text.rstrip("\n") + "\n\n" + md + "\n")
    print(f"appended {len(md):,} characters to {RESULTS}")


# ============================================================================= main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "span", "time", "predict", "select", "md", "all"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite the registered predictions (never after registration)")
    a = ap.parse_args()
    cmds = ["data", "span", "time", "predict", "select", "md"] if a.cmd == "all" else [a.cmd]
    for c in cmds:
        globals()[f"cmd_{c}"](a)


if __name__ == "__main__":
    main()
