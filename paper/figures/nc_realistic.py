#!/usr/bin/env python3
"""Analysis of the realistic-constraint study (pre-registered in registrations/prereg_realistic.md).

Reads experiments/nc/realistic/<condition>/<model>/<mission>/<design>/s<seed>.json and writes the section
"## Realistic-constraint worlds: latency, bandwidth and continuous time" of experiments/RESULTS_NC.md and the figure
paper_nc/figures/fig_realistic.pdf/png.

Primary family (Holm within each method): H1 the constraints lower the coordinator's score; H2 for bee, ant, flock and
roost the advantage over the coordinator grows under the constraints (difference in differences); H3 under the
constraints each of the four scores above the coordinator. Method (a): cluster bootstrap over missions with seeds
resampled within mission and model (models fixed). Method (b): mixed model with a random intercept for mission and fixed
model effects, t reference with missions - 1 degrees of freedom. Supported when both Holm-adjusted p values are below 0.05.

  python3 scripts/nc_realistic.py [--boot 10000] [--no-md] [--no-fig]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import nsw_display  # noqa: F401  (figure text shows NatureSwarm)
import json
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = paper_root()
os.chdir(ROOT)
sys.path.insert(0, str(package_root()))

DATA = Path("experiments/nc/realistic")
OUT_MD = Path("experiments/RESULTS_NC.md")
HEAD = "## Realistic-constraint worlds: latency, bandwidth and continuous time"
FIG = str(fig_out() / "fig_realistic")
PRIMARY_MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
MLABEL = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
          "or/openai/gpt-oss-20b": "gpt-oss 20B", "classic": "rule-based"}
DESIGNS = ["solitary", "bee", "ant", "flock", "roost", "board", "broadcast", "coordinator", "two-level"]
DLABEL = {"solitary": "solitary", "bee": "bee", "ant": "ant", "flock": "flock", "roost": "roost", "board": "board",
          "broadcast": "broadcast", "coordinator": "coordinator", "two-level": "two-level coordinator"}
ORG2D = {"hierarchy": "coordinator", "hierarchy-wide": "coordinator", "hierarchy2": "two-level", "roost-v1": "roost",
         "roost-v3": "roost"}
NATURE = ["bee", "ant", "flock", "roost"]
MISSIONS = ["rt-clustered-32", "rt-wildfire-32", "rt-clustered-64", "rt-wildfire-64", "rt-migrate-f10-50"]
MISSION_LABEL = {"rt-clustered-32": "clustered, 32 drones", "rt-wildfire-32": "wildfire, 32 drones",
                 "rt-clustered-64": "clustered, 64 drones", "rt-wildfire-64": "wildfire, 64 drones",
                 "rt-migrate-f10-50": "migration with hawks, 50 birds"}
PAL = {"solitary": "#8a8a8a", "bee": "#e0a100", "ant": "#b5452f", "flock": "#2a78d6", "coordinator": "#6b4fb5",
       "two-level": "#a08fd6", "broadcast": "#1baf7a", "board": "#7fd3b0", "roost": "#c2185b"}


# ----------------------------------------------------------------------------- data
def load() -> pd.DataFrame:
    rows = []
    for f in sorted(DATA.glob("*/*/*/*/s*.json")):
        try:
            r = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        res, rt = r["result"], r["result"].get("realtime", {})
        mesh = rt.get("mesh") or {}
        timing = np.array(r.get("timing") or [[0, 0, 0, 0, 0.0]], float)
        coord = timing[timing[:, 1] < 0] if len(timing) else timing
        agent = timing[timing[:, 1] >= 0] if len(timing) else timing
        n_agents = 64 if r["mission"].endswith("64") else 32 if r["mission"].endswith("32") else 50
        rec = {"cond": r["condition"], "model": r["model"], "mission": r["mission"], "world": r["world"],
               "org": r["org"], "design": ORG2D.get(r["org"], r["org"]), "seed": int(r["seed"]), "n": n_agents,
               "score": float(res["score"]), "auc": float(res.get("auc", np.nan)), "wait": float(rt.get("wait_share", np.nan)),
               "first": float(rt.get("first_action", np.nan)), "calls": r["llm"]["calls"],
               "parse_fail": r["llm"]["parse_failures"], "unread": r["llm"].get("order_failures", 0),
               "in_tok": r["llm"]["prompt_tokens"], "out_tok": r["llm"]["output_tokens"],
               "list_cost": r["llm"]["cost_usd"], "api_cost": (r.get("api") or {}).get("cost_usd", 0.0),
               "api_calls": (r.get("api") or {}).get("calls", 0), "wall": r.get("wall_s", np.nan),
               "agent_s": float(agent[:, 4].mean()) if len(agent) else np.nan,
               "coord_s": float(coord[:, 4].mean()) if len(coord) else np.nan,
               "coord_out": float(coord[:, 3].mean()) if len(coord) else np.nan,
               "delayed": rt.get("decisions_delayed", 0), "think": rt.get("think_ticks", 0),
               "coord_ticks": rt.get("coord_ticks", 0), "coord_cycles": rt.get("coord_cycles", 0),
               "tx": mesh.get("transmissions", 0), "rx_dropped": mesh.get("rx_dropped", 0), "lost": mesh.get("lost", 0),
               "expired": mesh.get("expired", 0), "suppressed": mesh.get("suppressed", 0)}
        at = rt.get("reports_at_base", rt.get("reports_at_coord", 0))
        rec["reports"] = at
        rec["report_age"] = rt.get("report_age", 0) / at if at else np.nan
        rec["orders_applied"] = rt.get("orders_applied", np.nan)
        rec["orders_stale"] = rt.get("orders_stale", np.nan)
        rec["lead_received"] = rt.get("lead_received", np.nan)
        rec["rescued"] = res.get("rescued", np.nan)
        rec["lost_agents"] = res.get("lost", np.nan)
        rec["first_rescue"] = res.get("first_rescue", np.nan)
        rows.append(rec)
    return pd.DataFrame(rows)


def wide(df: pd.DataFrame, value: str = "score") -> pd.DataFrame:
    """Cells (mission, model, seed) x columns (design, condition)."""
    return df.pivot_table(index=["mission", "model", "seed"], columns=["design", "cond"], values=value, aggfunc="mean")


def cell_frame(s: pd.Series) -> pd.DataFrame:
    d = s.dropna().reset_index()
    d.columns = ["mission", "model", "seed", "diff"]
    return d


# ----------------------------------------------------------------------------- statistics
def cube(d: pd.DataFrame):
    missions, models, seeds = sorted(d.mission.unique()), sorted(d.model.unique()), sorted(d.seed.unique())
    A = np.full((len(missions), len(models), len(seeds)), np.nan)
    A[d.mission.map({m: i for i, m in enumerate(missions)}).to_numpy(),
      d.model.map({m: i for i, m in enumerate(models)}).to_numpy(),
      d.seed.map({s: i for i, s in enumerate(seeds)}).to_numpy()] = d["diff"].to_numpy()
    return A


def boot(d: pd.DataFrame, B: int, seed: int = 0, two_way: bool = False) -> np.ndarray:
    """Cluster bootstrap over missions (models fixed, or also resampled with two_way), seeds within cells."""
    A = cube(d)
    nm, nc, ns = A.shape
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, B, 500):
        b = min(500, B - start)
        im = rng.integers(0, nm, (b, nm))
        ic = rng.integers(0, nc, (b, nc)) if two_way else np.broadcast_to(np.arange(nc), (b, nc))
        isd = rng.integers(0, ns, (b, nm, nc, ns))
        X = A[im[:, :, None, None], ic[:, None, :, None], isd]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out.append(np.nanmean(X.reshape(b, -1), axis=1))
    bs = np.concatenate(out)
    return bs[np.isfinite(bs)]


def lmm(d: pd.DataFrame) -> dict:
    """Mixed model: random intercept for mission, fixed effect per model; the grand mean over models and its SE."""
    import statsmodels.formula.api as smf
    nm = d.mission.nunique()
    models = sorted(d.model.unique())
    form = "diff ~ 0 + C(model)" if len(models) > 1 else "diff ~ 1"
    if d["diff"].std() < 1e-12:
        return {"est": float(d["diff"].mean()), "se": 0.0, "df": nm - 1}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = []
        for method in ("lbfgs", "powell", "nm"):
            try:
                f = smf.mixedlm(form, d, groups=d["mission"]).fit(reml=True, method=method)
                fe = f.bse[[n for n in f.fe_params.index]].values
                if np.all(np.isfinite(fe)) and np.isfinite(f.llf):
                    fits.append(f)
            except Exception:  # noqa: BLE001 - try the next optimizer
                continue
    if not fits:
        return {"est": float(d["diff"].mean()), "se": np.nan, "df": nm - 1}
    f = max(fits, key=lambda x: x.llf)
    names = [n for n in f.fe_params.index]
    w = np.ones(len(names)) / len(names)
    cov = f.cov_params().loc[names, names].to_numpy()
    return {"est": float(w @ f.fe_params[names].to_numpy()), "se": float(np.sqrt(w @ cov @ w)), "df": nm - 1}


def test(d: pd.DataFrame, alt: str, B: int) -> dict:
    """One-sided test of mean(diff) (alt 'greater' or 'less' than 0) with both methods; interval from method (a)."""
    bs = boot(d, B)
    lo, hi = np.percentile(bs, [2.5, 97.5]) if len(bs) else (np.nan, np.nan)
    p_a = max(((bs <= 0) if alt == "greater" else (bs >= 0)).mean(), 1.0 / B) if len(bs) else np.nan
    mm = lmm(d)
    se = mm["se"]
    if se is None or not np.isfinite(se) or mm["df"] <= 0:
        p_b = np.nan                                  # no usable fit: the test counts as not supported
    elif se > 0:
        tt = mm["est"] / se
        p_b = float(stats.t.sf(tt, mm["df"]) if alt == "greater" else stats.t.cdf(tt, mm["df"]))
    else:                                             # every cell has the same value
        p_b = 0.0 if (mm["est"] > 0) == (alt == "greater") and mm["est"] != 0 else 1.0
    b2 = boot(d, B, seed=1, two_way=True)
    lo2, hi2 = np.percentile(b2, [2.5, 97.5]) if len(b2) else (np.nan, np.nan)
    w, l = int((d["diff"] > 1e-9).sum()), int((d["diff"] < -1e-9).sum())
    return {"cells": len(d), "mean": float(d["diff"].mean()), "lo": float(lo), "hi": float(hi), "p_a": float(p_a),
            "lmm": mm["est"], "lmm_se": mm["se"], "df": mm["df"], "p_b": p_b, "lo2": float(lo2), "hi2": float(hi2),
            "pos": w, "neg": l, "missions": d.mission.nunique(), "models": d.model.nunique()}


def ci(d: pd.DataFrame, B: int) -> tuple:
    bs = boot(d, B)
    return (float(d["diff"].mean()),) + (tuple(np.percentile(bs, [2.5, 97.5])) if len(bs) else (np.nan, np.nan))


def holm(ps: list) -> list:
    ps = [1.0 if (p is None or not np.isfinite(p)) else p for p in ps]
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [1.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def fp(p) -> str:
    if p is None or not np.isfinite(p):
        return "-"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def g2(x) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:.2f}"


def f3(x) -> str:
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.3f}"


def g3(x) -> str:
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"


# ----------------------------------------------------------------------------- analyses
def primary(W: pd.DataFrame, B: int) -> list:
    C = "coordinator"
    out = []
    d = cell_frame(W[(C, "realistic")] - W[(C, "ideal")])
    out.append(("H1", "the constraints lower the coordinator's score (realistic minus idealized < 0)", "less", d))
    for i, x in enumerate(NATURE):
        d = cell_frame((W[(x, "realistic")] - W[(C, "realistic")]) - (W[(x, "ideal")] - W[(C, "ideal")]))
        out.append((f"H2{'abcd'[i]}", f"{x}: advantage over the coordinator grows under the constraints", "greater", d))
    for i, x in enumerate(NATURE):
        d = cell_frame(W[(x, "realistic")] - W[(C, "realistic")])
        out.append((f"H3{'abcd'[i]}", f"{x} scores above the coordinator under the constraints", "greater", d))
    res = [(h, txt, alt, d, test(d, alt, B)) for h, txt, alt, d in out]
    ha = holm([r[4]["p_a"] for r in res])
    hb = holm([r[4]["p_b"] for r in res])
    return [(h, txt, alt, d, dict(t, holm_a=a, holm_b=b, supported=bool(a < 0.05 and b < 0.05)))
            for (h, txt, alt, d, t), a, b in zip(res, ha, hb)]


def change(W: pd.DataFrame, design: str) -> pd.DataFrame:
    return cell_frame(W[(design, "realistic")] - W[(design, "ideal")])


# ----------------------------------------------------------------------------- rendering
def primary_three(df: pd.DataFrame, B: int) -> list:
    """Pre-registered sensitivity: the primary family with gpt-oss 20B added (cells it has)."""
    models = PRIMARY_MODELS + ["or/openai/gpt-oss-20b"]
    Q = df[df.model.isin(models)]
    if Q.model.nunique() < 3:
        return []
    res = primary(wide(Q), B)
    L = ["Sensitivity (pre-registered): the same tests with gpt-oss 20B added as a third model.\n",
         "| test | cells | mean [95% CI] | Holm p(a) | mixed-model mean (SE) | Holm p(b) | supported |",
         "|---|---|---|---|---|---|---|"]
    for h, txt, alt, d, t in res:
        L.append(f"| {h} | {t['cells']} | {t['mean']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] | {fp(t['holm_a'])} | "
                 f"{t['lmm']:+.3f} ({t['lmm_se']:.3f}) | {fp(t['holm_b'])} | {'yes' if t['supported'] else 'no'} |")
    L.append("")
    return L


def score_tables(df: pd.DataFrame, B: int) -> list:
    L = []
    P = df[df.model.isin(PRIMARY_MODELS)]
    W = wide(P)
    L.append("### Scores in both conditions and the change caused by the constraints\n")
    L.append("Mean over the two Gemini models and seeds 0-2 (score: fraction rescued in RescueEnv, fraction arrived in "
             "migration). Change: realistic minus idealized in the same cell (mission, model, seed); 95% interval from "
             "the cluster bootstrap over missions (models fixed, seeds resampled within cells).\n")
    L.append("| design | idealized | realistic | change [95% CI] | cells | cells up / down |")
    L.append("|---|---|---|---|---|---|")
    for x in DESIGNS:
        if (x, "ideal") not in W or (x, "realistic") not in W:
            continue
        d = change(W, x)
        m, lo, hi = ci(d, B)
        L.append(f"| {DLABEL[x]} | {W[(x, 'ideal')].mean():.3f} | {W[(x, 'realistic')].mean():.3f} | {m:+.3f} "
                 f"[{lo:+.3f}, {hi:+.3f}] | {len(d)} | {int((d['diff'] > 1e-9).sum())} / {int((d['diff'] < -1e-9).sum())} |")
    L.append("")
    L.append("By mission (mean over models and seeds; idealized / realistic):\n")
    ms = [m for m in MISSIONS if m in set(P.mission)]
    L.append("| design | " + " | ".join(MISSION_LABEL[m] for m in ms) + " |")
    L.append("|---|" + "---|" * len(ms))
    for x in DESIGNS:
        cells = []
        for m in ms:
            a = P[(P.design == x) & (P.mission == m) & (P.cond == "ideal")].score
            b = P[(P.design == x) & (P.mission == m) & (P.cond == "realistic")].score
            cells.append(f"{a.mean():.3f} / {b.mean():.3f}" if len(a) and len(b) else "-")
        L.append(f"| {DLABEL[x]} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("By model (mean over missions and seeds; idealized / realistic / change):\n")
    mods = [m for m in PRIMARY_MODELS if m in set(P.model)]
    L.append("| design | " + " | ".join(MLABEL[m] for m in mods) + " |")
    L.append("|---|" + "---|" * len(mods))
    for x in DESIGNS:
        cells = []
        for md in mods:
            Q = P[(P.design == x) & (P.model == md)]
            Wm = wide(Q)
            if (x, "ideal") in Wm and (x, "realistic") in Wm:
                dd = (Wm[(x, "realistic")] - Wm[(x, "ideal")]).dropna()
                cells.append(f"{Wm[(x, 'ideal')].mean():.3f} / {Wm[(x, 'realistic')].mean():.3f} / {dd.mean():+.3f}")
            else:
                cells.append("-")
        L.append(f"| {DLABEL[x]} | " + " | ".join(cells) + " |")
    L.append("")
    return L


def primary_table(res: list) -> list:
    L = ["### Pre-registered primary tests\n",
         "Cells: mission x model x seed (two Gemini models, seeds 0-2). p(a): cluster bootstrap over missions, one-sided. "
         "p(b): mixed model (mission random intercept, model fixed effects), t reference with missions - 1 degrees of "
         "freedom. Holm within each method over the nine tests. Supported: both Holm-adjusted p values below 0.05. "
         "Two-way interval: missions and models both resampled (sensitivity).\n",
         "| test | prediction | cells | mean [95% CI] | two-way CI | cells for / against | p(a) | Holm p(a) | "
         "mixed-model mean (SE) | p(b) | Holm p(b) | supported |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for h, txt, alt, d, t in res:
        fa, ag = (t["pos"], t["neg"]) if alt == "greater" else (t["neg"], t["pos"])
        L.append(f"| {h} | {txt} | {t['cells']} | {t['mean']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] | "
                 f"[{t['lo2']:+.3f}, {t['hi2']:+.3f}] | {fa} / {ag} | {fp(t['p_a'])} | {fp(t['holm_a'])} | "
                 f"{t['lmm']:+.3f} ({t['lmm_se']:.3f}) | {fp(t['p_b'])} | {fp(t['holm_b'])} | "
                 f"{'yes' if t['supported'] else 'no'} |")
    L.append("")
    return L


def efficiency_table(df: pd.DataFrame, B: int) -> list:
    """Secondary measure added after the pilot (amendment): efficiency, the mean rescued or arrived fraction over ticks."""
    P = df[df.model.isin(PRIMARY_MODELS)]
    W = wide(P, "auc")
    C = "coordinator"
    L = ["### Efficiency (secondary measure added after the pilot)\n",
         "Efficiency: the mean over ticks of the fraction rescued (RescueEnv) or arrived (migration); it rewards early "
         "rescues and arrivals. Two Gemini models, seeds 0-2; 95% intervals from the cluster bootstrap over missions.\n",
         "| design | idealized | realistic | change [95% CI] | minus coordinator, idealized | minus coordinator, realistic | "
         "difference in differences [95% CI] |",
         "|---|---|---|---|---|---|---|"]
    for x in DESIGNS:
        if (x, "ideal") not in W or (x, "realistic") not in W:
            continue
        m, lo, hi = ci(cell_frame(W[(x, "realistic")] - W[(x, "ideal")]), B)
        if x == C:
            L.append(f"| {DLABEL[x]} | {W[(x, 'ideal')].mean():.3f} | {W[(x, 'realistic')].mean():.3f} | {m:+.3f} "
                     f"[{lo:+.3f}, {hi:+.3f}] | - | - | - |")
            continue
        a = (W[(x, "ideal")] - W[(C, "ideal")]).mean()
        b = (W[(x, "realistic")] - W[(C, "realistic")]).mean()
        dm, dlo, dhi = ci(cell_frame((W[(x, "realistic")] - W[(C, "realistic")]) - (W[(x, "ideal")] - W[(C, "ideal")])), B)
        L.append(f"| {DLABEL[x]} | {W[(x, 'ideal')].mean():.3f} | {W[(x, 'realistic')].mean():.3f} | {m:+.3f} "
                 f"[{lo:+.3f}, {hi:+.3f}] | {a:+.3f} | {b:+.3f} | {dm:+.3f} [{dlo:+.3f}, {dhi:+.3f}] |")
    L.append("")
    return L


def comparison_table(W: pd.DataFrame, B: int) -> list:
    L = ["### Paired comparisons with the coordinator in both conditions\n",
         "Design minus coordinator in the same cell, idealized and realistic, and their difference (the change in the "
         "advantage caused by the constraints). Two Gemini models; 95% intervals as above.\n",
         "| design | idealized: minus coordinator | realistic: minus coordinator | difference in differences |",
         "|---|---|---|---|"]
    C = "coordinator"
    for x in DESIGNS:
        if x == C or (x, "ideal") not in W:
            continue
        a = ci(cell_frame(W[(x, "ideal")] - W[(C, "ideal")]), B)
        b = ci(cell_frame(W[(x, "realistic")] - W[(C, "realistic")]), B)
        c = ci(cell_frame((W[(x, "realistic")] - W[(C, "realistic")]) - (W[(x, "ideal")] - W[(C, "ideal")])), B)
        L.append(f"| {DLABEL[x]} | " + " | ".join(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" for m, lo, hi in (a, b, c)) + " |")
    L.append("")
    return L


def secondary(df: pd.DataFrame, W: pd.DataFrame, B: int) -> tuple:
    """Secondary predictions P1-P6 (lines for the table, and one-line outcomes)."""
    P = df[df.model.isin(PRIMARY_MODELS)]
    out = []
    # P1
    for x in ("bee", "ant"):
        m, lo, hi = ci(change(W, x), B)
        out.append(("P1", f"{x} loses little (95% interval of the change within -0.05 to +0.05)",
                    f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]", lo >= -0.05 and hi <= 0.05))
    # P2
    conv = (W[("board", "realistic")] - W[("board", "ideal")] + W[("broadcast", "realistic")] - W[("broadcast", "ideal")]) / 2
    loc = (W[("bee", "realistic")] - W[("bee", "ideal")] + W[("ant", "realistic")] - W[("ant", "ideal")]) / 2
    m, lo, hi = ci(cell_frame(conv - loc), B)
    out.append(("P2", "board and broadcast lose more than bee and ant (difference of changes < 0)",
                f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]", hi < 0))
    # P3
    d3 = (W[("two-level", "realistic")] - W[("two-level", "ideal")]) - (W[("coordinator", "realistic")] - W[("coordinator", "ideal")])
    m, lo, hi = ci(cell_frame(d3), B)
    out.append(("P3", "the two-level coordinator does not lose less than the coordinator (change difference not above 0)",
                f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]", not lo > 0))
    # P4: coordinator change at 64 minus at 32, paired by world, model and seed
    ch = (W[("coordinator", "realistic")] - W[("coordinator", "ideal")]).dropna().reset_index()
    ch.columns = ["mission", "model", "seed", "c"]
    ch = ch[ch.mission.str.startswith("rt-") & ~ch.mission.str.contains("migrate")]
    if len(ch):
        ch["world"] = ch.mission.str.extract(r"rt-(\w+)-\d+")[0]
        ch["size"] = ch.mission.str.extract(r"-(\d+)$")[0].astype(int)
        pv = ch.pivot_table(index=["world", "model", "seed"], columns="size", values="c")
        if 32 in pv and 64 in pv:
            dd = (pv[64] - pv[32]).dropna().reset_index()
            dd.columns = ["mission", "model", "seed", "diff"]
            m, lo, hi = ci(dd, B)
            out.append(("P4", "the coordinator loses more with 64 drones than with 32 (change at 64 minus change at 32 < 0)",
                        f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]", hi < 0))
    # P5
    Ww = wide(P, "wait")
    for x in ("coordinator", "two-level"):
        m, lo, hi = ci(cell_frame(Ww[(x, "realistic")] - Ww[(x, "ideal")]), B)
        out.append(("P5", f"waiting share of the {DLABEL[x]} rises by more than 0.05", f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]", lo > 0.05))
    for x in ("solitary", "bee", "ant", "flock", "roost", "board", "broadcast"):
        if (x, "ideal") in Ww:
            m, lo, hi = ci(cell_frame(Ww[(x, "realistic")] - Ww[(x, "ideal")]), B)
            out.append(("P5", f"waiting share of {x} rises by less than 0.03", f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]", hi < 0.03))
    Wf = wide(P, "first")
    coord_f = pd.concat([Wf[("coordinator", "realistic")] - Wf[("coordinator", "ideal")],
                         Wf[("two-level", "realistic")] - Wf[("two-level", "ideal")]], axis=1).mean(axis=1)
    dec = [x for x in ("solitary", "bee", "ant", "flock", "roost", "board", "broadcast") if (x, "ideal") in Wf]
    dec_f = pd.concat([Wf[(x, "realistic")] - Wf[(x, "ideal")] for x in dec], axis=1).mean(axis=1)
    m, lo, hi = ci(cell_frame(coord_f - dec_f), B)
    out.append(("P5", "time to first action: the coordinators' delay exceeds the decentralized designs' (difference > 0)",
                f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}] ticks", lo > 0))
    # P6
    for world in ("rescue", "nature"):
        Q = P[P.world == world]
        if not len(Q):
            continue
        Wq = wide(Q)
        for x in NATURE:
            if (x, "ideal") not in Wq:
                continue
            d = cell_frame((Wq[(x, "realistic")] - Wq[("coordinator", "realistic")]) - (Wq[(x, "ideal")] - Wq[("coordinator", "ideal")]))
            m, lo, hi = ci(d, B) if d.mission.nunique() > 1 else (d["diff"].mean(),) + tuple(_seed_ci(d, B))
            out.append(("P6", f"{'RescueEnv' if world == 'rescue' else 'migration'}: {x} gains on the coordinator under the constraints",
                        f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]", m > 0))
    return out


def _seed_ci(d: pd.DataFrame, B: int):
    rng = np.random.default_rng(0)
    x = d["diff"].to_numpy()
    bs = rng.choice(x, (B, len(x))).mean(axis=1)
    return np.percentile(bs, [2.5, 97.5])


def wait_table(df: pd.DataFrame) -> list:
    P = df[df.model.isin(PRIMARY_MODELS)]
    L = ["### Waiting share and time to first action\n",
         "Waiting share: share of agent-ticks in which an alive agent neither moves nor works because it waits for its "
         "own decision or for orders. Time to first action: mean over agents of the first tick at which an agent starts "
         "a task (drones) or flies (birds), in ticks of 10 s. Means over the two Gemini models, missions and seeds.\n",
         "| design | waiting share idealized | waiting share realistic | first action idealized | first action realistic | "
         "decisions delayed per episode | mean simulated call (s) | mean coordinator call (s) |",
         "|---|---|---|---|---|---|---|---|"]
    for x in DESIGNS:
        a, b = P[(P.design == x) & (P.cond == "ideal")], P[(P.design == x) & (P.cond == "realistic")]
        if not len(a) or not len(b):
            continue
        L.append(f"| {DLABEL[x]} | {a.wait.mean():.3f} | {b.wait.mean():.3f} | {a['first'].mean():.2f} | "
                 f"{b['first'].mean():.2f} | {b.delayed.mean():.1f} | {g2(b.agent_s.mean())} | "
                 + (f"{b.coord_s.mean():.2f}" if np.isfinite(b.coord_s.mean()) else "-") + " |")
    L.append("")
    return L


def traffic_table(df: pd.DataFrame) -> list:
    P = df[df.model.isin(PRIMARY_MODELS) & (df.cond == "realistic")]
    L = ["### Radio traffic under the constraints\n",
         "Per episode, means over the two Gemini models and seeds (realistic condition). Transmissions and receptions "
         "dropped (more than K = 4 arriving at a node in one tick) are per agent and tick. Report age: ticks between a "
         "report's sending and its arrival at the coordinator (coordinators only). Orders stale: orders that reached a "
         "drone no longer idle in the same idle period.\n",
         "| mission | design | transmissions per agent-tick | receptions dropped per agent-tick | receptions lost per episode | reports reaching "
         "the coordinator | report age (ticks) | orders applied | orders stale |",
         "|---|---|---|---|---|---|---|---|---|"]
    ticks = {"rt-migrate-f10-50": 48}
    for m in MISSIONS:
        for x in DESIGNS:
            Q = P[(P.mission == m) & (P.design == x)]
            if not len(Q):
                continue
            at = Q.n.iloc[0] * ticks.get(m, 60)
            coord = x in ("coordinator", "two-level")
            L.append(f"| {MISSION_LABEL[m]} | {DLABEL[x]} | {Q.tx.mean() / at:.2f} | {Q.rx_dropped.mean() / at:.2f} | "
                     f"{Q.lost.mean():.0f} | " + (f"{Q.reports.mean():.0f} | {Q.report_age.mean():.2f}" if coord else "- | -")
                     + " | " + (f"{Q.orders_applied.mean():.0f} | {Q.orders_stale.mean():.0f}"
                                if coord and Q.world.iloc[0] == "rescue" else "- | -") + " |")
    L.append("")
    return L


def classic_table(df: pd.DataFrame) -> list:
    Q = df[df.model == "classic"]
    if not len(Q):
        return []
    L = ["### Manipulation check: rule-based policies (no language model)\n",
         "The rule-based policies of rescueenv/classic.py and natureenv/classic.py (designs they support), seeds 0-9, "
         "in both conditions. Means over seeds.\n",
         "| mission | design | score idealized | score realistic | waiting share idealized | waiting share realistic | "
         "report age at the coordinator (ticks) |",
         "|---|---|---|---|---|---|---|"]
    ok = {"rescue": ["solitary", "bee", "ant", "flock", "coordinator", "broadcast"],
          "nature": ["solitary", "bee", "ant", "flock", "coordinator", "board", "broadcast"]}
    for m in MISSIONS:
        for x in DESIGNS:
            a = Q[(Q.mission == m) & (Q.design == x) & (Q.cond == "ideal")]
            b = Q[(Q.mission == m) & (Q.design == x) & (Q.cond == "realistic")]
            if not len(a) or not len(b) or x not in ok[a.world.iloc[0]]:
                continue
            L.append(f"| {MISSION_LABEL[m]} | {DLABEL[x]} | {a.score.mean():.3f} | {b.score.mean():.3f} | {a.wait.mean():.3f} | "
                     f"{b.wait.mean():.3f} | " + (f"{b.report_age.mean():.2f}" if x == "coordinator" else "-") + " |")
    L.append("")
    return L


def extra_models(df: pd.DataFrame, B: int) -> list:
    """gpt-oss 20B (secondary replication) and the sensitivity conditions, when present."""
    L = []
    Q = df[df.model == "or/openai/gpt-oss-20b"]
    if len(Q):
        W = wide(Q)
        L += ["### Secondary replication: gpt-oss 20B\n",
              f"Missions: {', '.join(sorted(Q.mission.unique()))}; seeds {', '.join(map(str, sorted(Q.seed.unique())))}.\n",
              "| design | idealized | realistic | change [95% CI] | minus coordinator, idealized | minus coordinator, realistic |",
              "|---|---|---|---|---|---|"]
        for x in DESIGNS:
            if (x, "ideal") not in W or (x, "realistic") not in W:
                continue
            m, lo, hi = ci(change(W, x), B)
            a = (W[(x, "ideal")] - W[("coordinator", "ideal")]).mean()
            b = (W[(x, "realistic")] - W[("coordinator", "realistic")]).mean()
            L.append(f"| {DLABEL[x]} | {W[(x, 'ideal')].mean():.3f} | {W[(x, 'realistic')].mean():.3f} | {m:+.3f} "
                     f"[{lo:+.3f}, {hi:+.3f}] | {a:+.3f} | {b:+.3f} |")
        L.append("")
    for cond, title in (("latency", "latency only (idealized channels with decision latency)"),
                        ("edge", "slow on-board inference (decode 30 tokens/s)")):
        S = df[(df.cond == cond) & df.model.isin(PRIMARY_MODELS)]
        if not len(S):
            continue
        L += [f"### Sensitivity: {title}\n",
              f"Gemini 2.5 Flash-Lite; missions {', '.join(sorted(S.mission.unique()))}; paired with the idealized and "
              "realistic episodes of the same cells.\n",
              "| design | idealized | " + cond + " | realistic | " + cond + " minus idealized | waiting share (" + cond + ") |",
              "|---|---|---|---|---|---|"]
        cells = S[["mission", "model", "seed"]].drop_duplicates()
        base = df.merge(cells, on=["mission", "model", "seed"])
        for x in DESIGNS:
            a = base[(base.design == x) & (base.cond == "ideal")].set_index(["mission", "model", "seed"]).score
            b = base[(base.design == x) & (base.cond == cond)].set_index(["mission", "model", "seed"]).score
            c = base[(base.design == x) & (base.cond == "realistic")].set_index(["mission", "model", "seed"]).score
            w = base[(base.design == x) & (base.cond == cond)].wait
            if not len(b):
                continue
            L.append(f"| {DLABEL[x]} | {a.mean():.3f} | {b.mean():.3f} | {c.mean():.3f} | {(b - a).dropna().mean():+.3f} | "
                     f"{w.mean():.3f} |")
        L.append("")
    return L


def cost_table(df: pd.DataFrame) -> list:
    L = ["### Calls, tokens and cost\n",
         "| condition | model | episodes | calls | input tokens | output tokens (thinking included) | list-price cost ($) | "
         "API spend of uncached calls ($) | mean wall time per episode (s) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for (c, md), Q in df[df.model != "classic"].groupby(["cond", "model"]):
        L.append(f"| {c} | {MLABEL.get(md, md)} | {len(Q)} | {Q.calls.sum():,} | {Q.in_tok.sum():,} | {Q.out_tok.sum():,} | "
                 f"{Q.list_cost.sum():.2f} | {Q.api_cost.sum():.2f} | {Q.wall.mean():.0f} |")
    t = df[df.model != "classic"]
    L.append(f"| all | all | {len(t)} | {t.calls.sum():,} | {t.in_tok.sum():,} | {t.out_tok.sum():,} | "
             f"{t.list_cost.sum():.2f} | {t.api_cost.sum():.2f} | {t.wall.mean():.0f} |")
    L.append("")
    return L


def audit_table(df: pd.DataFrame) -> list:
    P = df[df.model.isin(PRIMARY_MODELS)]
    L = ["### Parse failures and unread orders\n",
         "Parse failures per 1000 calls, and coordinator orders that could not be read per coordinator call (the drone "
         "then returns to base), two Gemini models:\n",
         "| design | parse failures idealized | parse failures realistic | unread orders per call idealized | "
         "unread orders per call realistic |",
         "|---|---|---|---|---|"]
    for x in DESIGNS:
        a, b = P[(P.design == x) & (P.cond == "ideal")], P[(P.design == x) & (P.cond == "realistic")]
        if not len(a) or not len(b):
            continue
        coord = x in ("coordinator", "two-level")
        L.append(f"| {DLABEL[x]} | {1000 * a.parse_fail.sum() / max(1, a.calls.sum()):.1f} | "
                 f"{1000 * b.parse_fail.sum() / max(1, b.calls.sum()):.1f} | "
                 + (f"{a.unread.sum() / max(1, a.calls.sum()):.2f} | {b.unread.sum() / max(1, b.calls.sum()):.2f} |"
                    if coord else "- | - |"))
    L.append("")
    return L


def write_md(text: str, marker: str = HEAD):
    body = OUT_MD.read_text() if OUT_MD.exists() else "# NatureEnv results (Nature Communications version)\n\n"
    if marker in body:
        head, rest = body.split(marker, 1)
        nxt = rest.find("\n## ")
        body = head + text + (rest[nxt + 1:] if nxt >= 0 else "")
    else:
        body += "\n" + text
    OUT_MD.write_text(body)


# ----------------------------------------------------------------------------- figure
def figure(df: pd.DataFrame, res: list, B: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6.2, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": 0.6})
    P = df[df.model.isin(PRIMARY_MODELS)]
    W = wide(P)
    Ww = wide(P, "wait")
    ds = [x for x in DESIGNS if (x, "ideal") in W and (x, "realistic") in W]
    short = dict(DLABEL, **{"two-level": "two-level coord.", "roost": "Mosaic"})      # figure text shows the display name
    y = np.arange(len(ds))[::-1]
    # v36 (figure clarity): no key inside a data area. One shared key above the panels (open against filled, the
    # models), a note under each title for that panel's own marks, titles that state the finding. Values unchanged.
    fig, axs = plt.subplots(2, 2, figsize=(180 / 25.4, 5.0), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.83, bottom=0.10, wspace=0.12, hspace=0.75)
    K = dict(fontsize=6.3, color="#222222", va="center", ha="left")
    kx, ky = 0.005, 0.975
    fig.text(kx, ky, "Colour, design (rows).", **K)
    h1 = fig.text(0.13, ky, "", **K)
    fig.lines.append(Line2D([0.215], [ky], transform=fig.transFigure, marker="o", ls="", mfc="white", mec="#555555",
                            ms=4))
    fig.text(0.225, ky, "Open marks and bars: idealized (turn-based, instant and unlimited messages).", **K)
    fig.lines.append(Line2D([0.215], [ky - 0.03], transform=fig.transFigure, marker="o", ls="", color="#555555", ms=4))
    fig.text(0.225, ky - 0.03, "Filled: realistic (message delays, limited radio bandwidth, continuous time).", **K)
    fig.text(kx, ky - 0.06, "Teams run by Gemini 2.5 and 3.1 Flash-Lite; drone rescue (32 and 64 drones) and "
             "migration past hawks (50 birds); seeds 0 to 2; 27 cells per design.", **K)
    del h1
    for ax in axs.ravel():
        ax.set_yticks(y)
        ax.set_yticklabels([short[x] for x in ds])
        ax.grid(axis="x", color="#eeeeee", lw=0.5)
        ax.set_ylim(-0.6, len(ds) - 0.4)
    # a: score in both conditions
    ax = axs[0, 0]
    for yi, x in zip(y, ds):
        a, b = W[(x, "ideal")].dropna(), W[(x, "realistic")].dropna()
        ax.plot([a.mean(), b.mean()], [yi, yi], color="#bbbbbb", lw=0.8, zorder=1)
        ax.scatter([a.mean()], [yi], s=16, facecolor="white", edgecolor=PAL[x], lw=1.0, zorder=3)
        ax.scatter([b.mean()], [yi], s=16, color=PAL[x], zorder=3)
    ax.set_xlabel("score (mean over missions, models and seeds)")
    ax.set_title("a  Mosaic led under the constraints", loc="left",
                 fontweight="bold", pad=22)
    ax.text(0, 1.035, "Marks, means of the 27 cells; grey line joins\na design's two conditions",
            transform=ax.transAxes, fontsize=6.2, color="#555555", va="bottom")
    # b: change caused by the constraints
    ax = axs[0, 1]
    for yi, x in zip(y, ds):
        d = change(W, x)
        m, lo, hi = ci(d, B)
        ax.errorbar([m], [yi], xerr=[[m - lo], [hi - m]], fmt="o", ms=3.5, color=PAL[x], ecolor=PAL[x], elinewidth=0.9)
        for world, mk, off in (("rescue", "s", 0.22), ("nature", "^", -0.22)):
            dw = d[d.mission.str.contains("migrate") == (world == "nature")]
            if len(dw):
                ax.scatter([dw["diff"].mean()], [yi + off], marker=mk, s=9, color=PAL[x], alpha=0.6, lw=0)
    ax.axvline(0, color="#999999", lw=0.6)
    ax.set_xlabel("realistic minus idealized (same cell)")
    ax.set_title("b  The two coordinators lost most", loc="left", fontweight="bold", pad=22)
    ax.text(0, 1.035, "Circle and bar, all missions (mean, 95% CI);\nsmall square, drone-rescue mean; small triangle, migration mean", transform=ax.transAxes, fontsize=6.2, color="#555555", va="bottom")
    # c: advantage over the coordinator
    ax = axs[1, 0]
    for yi, x in zip(y, ds):
        if x == "coordinator":
            ax.text(0.01, yi, "the reference (zero)", ha="left", va="center", fontsize=6, color="#777777")
            continue
        a = ci(cell_frame(W[(x, "ideal")] - W[("coordinator", "ideal")]), B)
        b = ci(cell_frame(W[(x, "realistic")] - W[("coordinator", "realistic")]), B)
        ax.annotate("", xy=(b[0], yi), xytext=(a[0], yi), arrowprops=dict(arrowstyle="-|>", color=PAL[x], lw=0.9,
                                                                          mutation_scale=6, shrinkA=2, shrinkB=2))
        ax.scatter([a[0]], [yi], s=14, facecolor="white", edgecolor=PAL[x], lw=0.9, zorder=3)
        ax.errorbar([b[0]], [yi], xerr=[[b[0] - b[1]], [b[2] - b[0]]], fmt="o", ms=3.2, color=PAL[x], elinewidth=0.7,
                    zorder=3)
    ax.axvline(0, color="#999999", lw=0.6)
    ax.set_xlabel("design minus coordinator (same cell)")
    ax.set_title("c  Every design but one gained on the coordinator", loc="left",
                 fontweight="bold", pad=22)
    ax.text(0, 1.035, "Open, idealized mean; arrow, to the realistic mean\n(filled); bar, 95% CI of the realistic difference",
            transform=ax.transAxes, fontsize=6.2, color="#555555", va="bottom")
    # d: waiting share
    ax = axs[1, 1]
    for yi, x in zip(y, ds):
        a, b = Ww[(x, "ideal")].mean(), Ww[(x, "realistic")].mean()
        ax.barh([yi + 0.18], [a], height=0.34, color="white", edgecolor=PAL[x], lw=0.8)
        ax.barh([yi - 0.18], [b], height=0.34, color=PAL[x])
    ax.set_xlabel("share of agent-ticks spent waiting for a decision or orders")
    ax.set_title("d  Only coordinator teams waited much", loc="left", fontweight="bold", pad=22)
    ax.text(0, 1.035, "Upper bar (open), idealized; lower bar (filled),\nrealistic; means of the 27 cells",
            transform=ax.transAxes, fontsize=6.2, color="#555555", va="bottom")
    Path(FIG).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG + ".pdf")
    fig.savefig(FIG + ".png", dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def build(df: pd.DataFrame, B: int) -> str:
    P = df[df.model.isin(PRIMARY_MODELS)]
    W = wide(P)
    res = primary(W, B)
    sec = secondary(df, W, B)
    n_ep = len(df[df.model != "classic"])
    L = [HEAD, "",
         "Pre-registered in paper_nc/notes/prereg_realistic.md (deviations at the end). The constraint layer is in "
         "natureenv/realtime.py and rescueenv/realtime.py, the runner and this analysis in scripts/nc_realistic_run.py and "
         "scripts/nc_realistic.py, and the episodes in experiments/nc/realistic. Each mission runs in two conditions on the "
         "same seeds and worlds. In the idealized condition (the standard mission) messages are free and instantaneous, "
         "and the world waits for every call. In the realistic condition each call occupies simulated time computed from "
         "its own token counts and measured token rates, with ticks of 10 s. Agents that wait for a decision or for "
         "orders do not act, and a coordinator makes one call at a time. Messages travel over a mesh radio with the "
         "mission's range at one hop per tick. Each node sends and receives at most 4 messages per tick, and 10% of "
         "receptions are lost. "
         "Missions: the RescueEnv worlds of rescue-clustered and rescue-wildfire with 32 and 64 drones, and migration "
         "with hawks and 50 birds. Models: "
         f"{', '.join(MLABEL[m] for m in PRIMARY_MODELS if m in set(P.model))}; seeds "
         f"{', '.join(map(str, sorted(P.seed.unique())))}. Language-model episodes: {n_ep}.", ""]
    sup = [r for r in res if r[4]["supported"]]
    L.append("### Summary\n")
    L.append(summary_text(res, W, B, df))
    L.append("")
    L += primary_table(res)
    L += primary_three(df, B)
    L += score_tables(df, B)
    L += comparison_table(W, B)
    L += efficiency_table(df, B)
    L.append("### Secondary predictions and outcomes\n")
    L.append("| prediction | statement | estimate [95% CI] | held |")
    L.append("|---|---|---|---|")
    for k, txt, est, held in sec:
        L.append(f"| {k} | {txt} | {est} | {'yes' if held else 'no'} |")
    L.append("")
    L += wait_table(df)
    L += traffic_table(df)
    L += classic_table(df)
    L += extra_models(df, B)
    L += audit_table(df)
    L += cost_table(df)
    L += deviations()
    L += ["### Figure and files\n",
          f"Figure: {FIG}.pdf/png (a: score in both conditions; b: change caused by the constraints, pooled with 95% "
          "interval and per world; c: advantage of each design over the coordinator, idealized (open) to realistic "
          "(filled, 95% interval); d: waiting share). Episodes: experiments/nc/realistic/<condition>/<model>/<mission>/"
          "<design>/s<seed>.json with per-call timing rows. Pre-registration: paper_nc/notes/prereg_realistic.md.", ""]
    return "\n".join(L)


def summary_text(res, W, B, df=None) -> str:
    nat = {r[0]: r[4] for r in res}
    h1 = nat["H1"]
    a_only = [h for h, t in nat.items() if t["holm_a"] < 0.05 and not t["supported"]]
    sup = [h for h, t in nat.items() if t["supported"]]
    parts = [f"Under the constraints the coordinator's score changed by {h1['mean']:+.3f} [{h1['lo']:+.3f}, "
             f"{h1['hi']:+.3f}], and it fell in {h1['neg']} of {h1['cells']} cells and rose in none."
             if h1["pos"] == 0 else
             f"Under the constraints the coordinator's score changed by {h1['mean']:+.3f} [{h1['lo']:+.3f}, {h1['hi']:+.3f}]."]
    parts.append("Pre-registered primary tests supported under both methods after Holm correction: "
                 + (", ".join(sup) if sup else "none") + ".")
    if a_only:
        parts.append("Significant under the cluster bootstrap alone (Holm), but not under the mixed model with 4 degrees "
                     "of freedom: " + ", ".join(a_only) + ".")
    h2 = [nat["H2" + "abcd"[i]]["mean"] for i in range(4)]
    parts.append(f"The advantage of the four nature-inspired designs over the coordinator grew under the constraints by "
                 f"{min(h2):+.3f} to {max(h2):+.3f} (difference in differences of the score, H2).")
    h3 = [nat["H3" + "abcd"[i]] for i in range(4)]
    parts.append(f"Under the constraints their score minus the coordinator's ranged from {min(t['mean'] for t in h3):+.3f} "
                 f"to {max(t['mean'] for t in h3):+.3f}, and every 95% interval included zero (H3)."
                 if all(t["lo"] < 0 < t["hi"] for t in h3) else
                 f"Under the constraints their score minus the coordinator's ranged from {min(t['mean'] for t in h3):+.3f} "
                 f"to {max(t['mean'] for t in h3):+.3f} (H3).")
    if df is not None:
        P = df[df.model.isin(PRIMARY_MODELS)]
        for world, name in (("rescue", "RescueEnv"), ("nature", "migration")):
            Wq = wide(P[P.world == world])
            if ("coordinator", "ideal") not in Wq:
                continue
            c = (Wq[("coordinator", "realistic")] - Wq[("coordinator", "ideal")]).mean()
            dd = [((Wq[(x, "realistic")] - Wq[("coordinator", "realistic")]) - (Wq[(x, "ideal")] - Wq[("coordinator", "ideal")])).mean()
                  for x in NATURE]
            parts.append(f"In {name} the coordinator's score changed by {c:+.3f}, and the nature-inspired designs' "
                         f"advantage over it changed by {min(dd):+.3f} to {max(dd):+.3f}.")
    ch = {x: change(W, x)["diff"].mean() for x in DESIGNS if (x, "ideal") in W and (x, "realistic") in W}
    worst = min(ch, key=ch.get)
    parts.append(f"The largest loss under the constraints was that of the {DLABEL[worst]} ({ch[worst]:+.3f}).")
    if df is not None:
        P = df[df.model.isin(PRIMARY_MODELS)]
        wa = P.groupby(["design", "cond"]).wait.mean()
        Wa = wide(P, "auc")
        parts.append(f"The coordinator's agents spent {wa[('coordinator', 'ideal')]:.2f} of their time waiting for orders "
                     f"in the idealized world and {wa[('coordinator', 'realistic')]:.2f} under the constraints; decentralized "
                     f"agents waited at most {max(wa[(x, 'realistic')] for x in DESIGNS if x not in ('coordinator', 'two-level')):.2f}.")
        ca = (Wa[("coordinator", "realistic")] - Wa[("coordinator", "ideal")]).mean()
        dec = [x for x in DESIGNS if x not in ("coordinator", "two-level") and (x, "realistic") in Wa]
        above = [x for x in dec if ci(cell_frame(Wa[(x, "realistic")] - Wa[("coordinator", "realistic")]), B)[1] > 0]
        parts.append(f"In efficiency (mean fraction rescued or arrived over time, a secondary measure added after the "
                     f"pilot) the coordinator lost {ca:+.3f}. Under the constraints the efficiency of {len(above)} of the "
                     f"{len(dec)} decentralized designs was above the coordinator's, with 95% intervals above zero.")
    return " ".join(parts)


def deviations() -> list:
    p = Path("experiments/nc/realistic/DEVIATIONS.md")
    if not p.exists():
        return ["### Pilot, budget rule and deviations\n", "No deviation from the pre-registration.", ""]
    return ["### Pilot, budget rule and deviations\n", p.read_text().strip(), ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--no-fig", action="store_true")
    a = ap.parse_args()
    df = load()
    print(df.groupby(["cond", "model", "mission"]).size().to_string())
    text = build(df, a.boot)
    if a.no_md:
        print(text)
    else:
        write_md(text)
        print(f"wrote {OUT_MD}")
    if not a.no_fig:
        figure(df[df.model != "classic"], None, min(a.boot, 4000))
        print(f"wrote {FIG}.pdf/png")


if __name__ == "__main__":
    main()
