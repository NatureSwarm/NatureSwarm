#!/usr/bin/env python3
"""Developed nature-inspired design (the roost): development tables and the pre-registered held-out confirmation.

Protocol: registrations/design_dev_protocol.md; pre-registration: registrations/prereg_confirm_nature.md.
Designs: natureenv/roost.py and rescueenv/roost.py; runner scripts/nc_design_run.py.

  python3 scripts/nc_design_confirm.py dev [--versions roost-v1,roost-v1-nq]     # development tables (stdout)
  python3 scripts/nc_design_confirm.py confirm [--boot 10000]                      # confirmation, RESULTS_NC.md, figure
  python3 scripts/nc_design_confirm.py confirm --fig-only                          # the figure only (RESULTS_NC.md untouched)

Normalized score (NatureEnv): nest-site selection and migration the score, competition the food share, foraging the
food divided by the largest food that any of the reference designs (solitary, bee, hierarchy, board) collected in the
same mission and seed over the models of the block; the developed design never sets the scale.
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import os
import sys
import warnings
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = paper_root()
os.chdir(ROOT_DIR)
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

NE_ROOTS = ["experiments/nc/main", "experiments/nc/targeted", "experiments/nc/design_dev", "experiments/nc/design_confirm"]
RE_ROOTS = ["experiments/nc/rescue_robust", "experiments/nc/design_dev/rescue", "experiments/nc/design_confirm/rescue"]
REF = ["solitary", "bee", "hierarchy", "board"]
RE_REF = ["solitary", "bee", "broadcast", "hierarchy"]
DEV_MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
FAMILIES = ["nest", "forage", "compete", "migrate"]
MODEL_LABEL = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
               "or/openai/gpt-oss-20b": "gpt-oss 20B", "or/google/gemma-3-12b-it": "Gemma 3 12B"}


# ----------------------------------------------------------------------------- data
def _ne_row(f: str) -> dict:
    d = json.loads(Path(f).read_text())
    r, st = d["result"], d["llm"]
    row = {"model": d["model"], "mission": d["mission"], "family": d["family"], "org": d["org"], "seed": d["seed"],
           "score": r.get("score"), "share": r.get("share"), "food": r.get("food"), "calls": st["calls"],
           "parse_failures": st["parse_failures"], "in_tok": st["prompt_tokens"], "out_tok": st["output_tokens"],
           "cost": st["cost_usd"], "how": r.get("how"), "decision_round": r.get("decision_round"),
           "target_chosen": r.get("target_chosen"), "lost": r.get("lost"), "cohesion": r.get("cohesion"),
           "file": f}
    if d["mission"].startswith("trail-block"):
        rt = r.get("routes") or {}
        blocked = [int(k) for k, v in rt.items() if v.get("blocked_from") is not None]
        if blocked:
            b, t0 = blocked[0], rt[str(blocked[0])]["blocked_from"]
            late = [p for t, p in r.get("trips", []) if t >= t0 + 28]
            row["blocked_share"] = (sum(1 for p in late if p == b) / len(late)) if late else np.nan
    return row


def load_nature(models: list, seeds: list, orgs: list, missions: list = None) -> pd.DataFrame:
    """Episodes of these models, seeds and organizations from every NatureEnv root (the first root that has a cell
    wins; the same cell in two roots is the same request served from the call cache)."""
    seen, rows = set(), []
    for root in NE_ROOTS:
        for md in models:
            for org in orgs:
                for f in sorted(glob(f"{root}/{md.replace('/', '_')}/*/{org}/s*.json")):
                    p = Path(f)
                    seed = int(p.stem[1:])
                    mission = p.parts[-3]
                    if seed not in seeds or (missions is not None and mission not in missions):
                        continue
                    key = (md, mission, org, seed)
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append(_ne_row(f))
    return pd.DataFrame(rows)


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    base = df[df.family.eq("forage") & df.org.isin(REF)]
    mx = base.groupby(["mission", "seed"]).food.max().to_dict()

    def norm(r):
        if r.family in ("nest", "migrate"):
            return r.score
        if r.family == "compete":
            return r.share
        m = mx.get((r.mission, r.seed))
        return r.food / m if m else np.nan
    df["norm"] = df.apply(norm, axis=1)
    return df


def load_rescue(models: list, seeds: list, orgs: list, missions: list) -> pd.DataFrame:
    seen, rows = set(), []
    for root in RE_ROOTS:
        for md in models:
            for org in orgs:
                for mission in missions:
                    for f in sorted(glob(f"{root}/{md.replace('/', '_')}/{mission}/{org}/s*.json")):
                        seed = int(Path(f).stem[1:])
                        if seed not in seeds or (md, mission, org, seed) in seen:
                            continue
                        seen.add((md, mission, org, seed))
                        d = json.loads(Path(f).read_text())
                        r, st = d["result"], d["llm"]
                        c = r["counts"]
                        rows.append({"model": md, "mission": mission, "org": org, "seed": seed, "score": r["score"],
                                     "auc": r["auc"], "lost": r["lost"], "calls": st["calls"],
                                     "parse_failures": st["parse_failures"], "in_tok": st["prompt_tokens"],
                                     "out_tok": st["output_tokens"], "cost": st["cost_usd"],
                                     "violations": r["audit"]["violations"],
                                     "phantom_assign_healthy": c.get("phantom_assign_healthy", 0),
                                     "phantom_ticks": c.get("phantom_ticks", 0), "first": r["first_rescue"]})
    return pd.DataFrame(rows)


def paired(df: pd.DataFrame, a: str, b: str, value: str = "norm") -> pd.DataFrame:
    piv = df.pivot_table(index=["model", "mission", "seed"], columns="org", values=value)
    if a not in piv or b not in piv:
        return pd.DataFrame(columns=["model", "mission", "seed", "diff"])
    return (piv[a] - piv[b]).dropna().rename("diff").reset_index()


def boot_ci(x, B=4000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = rng.choice(x, size=(B, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(b, [2.5, 97.5]))


# ----------------------------------------------------------------------------- development tables
def dev_tables(versions: list, rescue_versions: list) -> str:
    from nc_design_run import NATURE_FRAGILE, NATURE_STD, RESCUE_DEV
    out = []
    if versions:
        df = load_nature(DEV_MODELS, [0, 1, 2], REF + versions, NATURE_STD + NATURE_FRAGILE)
        df = normalize(df)
        orgs = REF + [v for v in versions if v in set(df.org)]
        fam = df[df.mission.isin(NATURE_STD)].pivot_table(index="family", columns="org", values="norm").reindex(FAMILIES)
        allm = df[df.mission.isin(NATURE_STD)].groupby("org").norm.mean()
        out.append("NatureEnv development set (Gemini 2.5 and 3.1 Flash-Lite, seeds 0-2). Normalized score by family "
                   "(24 standard missions) and on the two fragile-pooling missions:\n")
        out.append("| row | " + " | ".join(orgs) + " |")
        out.append("|---|" + "---|" * len(orgs))
        for f in FAMILIES:
            out.append(f"| {f} | " + " | ".join(f"{fam.loc[f, o]:.3f}" if o in fam else "-" for o in orgs) + " |")
        out.append("| 24 standard missions | " + " | ".join(f"{allm.get(o, np.nan):.3f}" for o in orgs) + " |")
        for m in NATURE_FRAGILE:
            g = df[df.mission == m].groupby("org").norm.mean()
            out.append(f"| {m} | " + " | ".join(f"{g.get(o, np.nan):.3f}" for o in orgs) + " |")
        g = df[df.mission == "nest-k7-liars"].groupby("org").target_chosen.mean()
        out.append("| liars: promoted cavity chosen | " + " | ".join(f"{g.get(o, np.nan):.2f}" for o in orgs) + " |")
        g = df[df.mission == "trail-block-early"].groupby("org").blocked_share.mean()
        out.append("| trail-block-early: blocked-path share from tick 46 | " + " | ".join(f"{g.get(o, np.nan):.2f}" for o in orgs) + " |")
        g = df.groupby("org").cost.mean()
        out.append("| US$ per episode | " + " | ".join(f"{g.get(o, np.nan):.4f}" for o in orgs) + " |")
        g = df.groupby("org").apply(lambda x: x.parse_failures.sum() / max(1, x.calls.sum()))
        out.append("| parse failures per call | " + " | ".join(f"{g.get(o, np.nan):.3f}" for o in orgs) + " |")
        out.append("| episodes | " + " | ".join(f"{int((df.org == o).sum())}" for o in orgs) + " |")
        out.append("\nDevelopment objective (mean over the 26 missions of the paired difference from the coordinator) "
                   "and the difference from the board on the 24 standard missions, with 95% bootstrap intervals over cells:\n")
        out.append("| design | minus hierarchy, 26 missions | minus hierarchy, 24 standard | minus board, 24 standard | "
                   "minus bee, 24 standard | minus solitary, 24 standard | nest-k7-liars minus board |")
        out.append("|---|---|---|---|---|---|---|")
        for v in ["board", "bee"] + [v for v in versions if v in set(df.org)]:
            cells = []
            d26 = paired(df, v, "hierarchy")
            per_m = d26.groupby("mission")["diff"].mean()
            cells.append(f"{per_m.mean():+.3f} [{boot_ci(d26['diff'])[0]:+.3f}, {boot_ci(d26['diff'])[1]:+.3f}]")
            for ref in ["hierarchy", "board", "bee", "solitary"]:
                d = paired(df[df.mission.isin(NATURE_STD)], v, ref)
                if v == ref or d.empty:
                    cells.append("-")
                    continue
                lo, hi = boot_ci(d["diff"])
                cells.append(f"{d['diff'].mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
            d = paired(df[df.mission == "nest-k7-liars"], v, "board")
            cells.append("-" if v == "board" or d.empty else f"{d['diff'].mean():+.3f} ({len(d)} cells)")
            out.append(f"| {v} | " + " | ".join(cells) + " |")
        per = df.pivot_table(index="mission", columns="org", values="norm")
        out.append("\nBy mission (normalized score):\n")
        out.append("| mission | " + " | ".join(orgs) + " |")
        out.append("|---|" + "---|" * len(orgs))
        for m in NATURE_STD + NATURE_FRAGILE:
            if m in per.index:
                out.append(f"| {m} | " + " | ".join(f"{per.loc[m, o]:.3f}" if o in per and not np.isnan(per.loc[m, o]) else "-" for o in orgs) + " |")
        out.append("\nBy model (24 standard missions):\n")
        bym = df[df.mission.isin(NATURE_STD)].pivot_table(index="model", columns="org", values="norm")
        out.append("| model | " + " | ".join(orgs) + " |")
        out.append("|---|" + "---|" * len(orgs))
        for md in bym.index:
            out.append(f"| {MODEL_LABEL.get(md, md)} | " + " | ".join(f"{bym.loc[md, o]:.3f}" if o in bym else "-" for o in orgs) + " |")
        if "migrate" in set(df.family):
            mig = df[df.family == "migrate"].groupby("org")[["lost", "cohesion"]].mean()
            out.append("\nMigration: birds lost per episode and mean nearest-neighbour distance: "
                       + "; ".join(f"{o} {mig.loc[o, 'lost']:.2f}, {mig.loc[o, 'cohesion']:.1f}" for o in orgs if o in mig.index) + ".")
        nest = df[df.family == "nest"]
        if not nest.empty:
            g = nest.groupby("org").decision_round.mean()
            out.append("Nest-site selection: mean decision round: " + "; ".join(f"{o} {g.get(o, np.nan):.2f}" for o in orgs) + ".")
    if rescue_versions:
        rd = load_rescue(["gemini-2.5-flash-lite"], [0, 1, 2], RE_REF + ["wolf"] + rescue_versions, RESCUE_DEV)
        orgs = RE_REF + ["wolf"] + [v for v in rescue_versions if v in set(rd.org)]
        out.append("\nRescueEnv development set (Gemini 2.5 Flash-Lite, seeds 0-2). Rescued fraction:\n")
        out.append("| mission | " + " | ".join(orgs) + " |")
        out.append("|---|" + "---|" * len(orgs))
        piv = rd.pivot_table(index="mission", columns="org", values="score")
        for m in RESCUE_DEV:
            out.append(f"| {m} | " + " | ".join(f"{piv.loc[m, o]:.3f}" if o in piv else "-" for o in orgs) + " |")
        out.append("| mean of the 3 missions | " + " | ".join(f"{piv[o].mean():.3f}" if o in piv else "-" for o in orgs) + " |")
        g = rd[rd.mission == "rescue-misinfo"].groupby("org").phantom_assign_healthy.mean()
        out.append("| misinfo: healthy drones sent to phantom sites | " + " | ".join(f"{g.get(o, np.nan):.1f}" for o in orgs) + " |")
        g = rd.groupby("org").cost.mean()
        out.append("| US$ per episode | " + " | ".join(f"{g.get(o, np.nan):.4f}" for o in orgs) + " |")
        g = rd.groupby("org").violations.sum()
        out.append("| provenance violations | " + " | ".join(f"{int(g.get(o, 0))}" for o in orgs) + " |")
        out.append("\nObjective (mean over the 3 missions of the paired difference from the coordinator):\n")
        out.append("| design | minus hierarchy | cells |")
        out.append("|---|---|---|")
        for v in [o for o in orgs if o != "hierarchy"]:
            d = paired(rd, v, "hierarchy", "score")
            out.append(f"| {v} | {d.groupby('mission')['diff'].mean().mean():+.3f} | {len(d)} |")
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------- confirmation (pre-registered)
HEAD = "## Developed nature-inspired design: development and held-out confirmation"
FROZEN = {"nature": "roost-v3", "rescue": "roost-v1"}   # registrations/prereg_confirm_nature.md
NE_BLOCKS = [(["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"], [3, 4, 5]),
             (["or/openai/gpt-oss-20b", "or/google/gemma-3-12b-it"], [0, 1, 2])]
RE_MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b", "or/google/gemma-3-12b-it"]
RE_SEEDS = [3, 4, 5]
SCALE_N = 100
PAL = {"solitary": "#8a8a8a", "bee": "#e0a100", "ant": "#b5452f", "flock": "#2a78d6", "hierarchy": "#6b4fb5",
       "broadcast": "#1baf7a", "board": "#1baf7a", "roost": "#c2185b"}


def cube(d: pd.DataFrame):
    missions, models, seeds = sorted(d.mission.unique()), sorted(d.model.unique()), sorted(d.seed.unique())
    A = np.full((len(missions), len(models), len(seeds)), np.nan)
    mi = {m: i for i, m in enumerate(missions)}
    mo = {m: i for i, m in enumerate(models)}
    se = {s: i for i, s in enumerate(seeds)}
    A[d.mission.map(mi).to_numpy(), d.model.map(mo).to_numpy(), d.seed.map(se).to_numpy()] = d["diff"].to_numpy()
    return A


def boot_samples(d: pd.DataFrame, B: int, seed: int = 0, chunk: int = 500) -> np.ndarray:
    """Two-way (mission x model) cluster bootstrap with seeds resampled within cells, as scripts/nc_robust_stats.py:
    the mean paired difference of each resample (with one mission, models and seeds are resampled)."""
    A = cube(d)
    nm, nc, ns = A.shape
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, B, chunk):
        b = min(chunk, B - start)
        im = rng.integers(0, nm, (b, nm))
        ic = rng.integers(0, nc, (b, nc))
        isd = rng.integers(0, ns, (b, nm, nc, ns))
        X = A[im[:, :, None, None], ic[:, None, :, None], isd]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out.append(np.nanmean(X.reshape(b, -1), axis=1))
    bs = np.concatenate(out)
    return bs[np.isfinite(bs)]              # a resample of empty cells only (incomplete data) has no mean


def lmm(d: pd.DataFrame) -> dict:
    """Mixed model of the paired difference with crossed random intercepts for mission and model (model only when
    there is one mission), REML, the best of four optimizers (scripts/nc_robust_stats.py mixed)."""
    import statsmodels.formula.api as smf
    d = d.copy()
    d["one"] = 1
    vc = {"model": "0 + C(model)"}
    if d.mission.nunique() > 1:
        vc["mission"] = "0 + C(mission)"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.mixedlm("diff ~ 1", d, groups="one", vc_formula=vc, re_formula="0")
        fits = []
        for method in ("lbfgs", "powell", "nm", "cg"):
            try:
                f = m.fit(reml=True, method=method)
            except Exception:  # noqa: BLE001
                continue
            se = float(f.bse["Intercept"])
            if np.isfinite(se) and np.isfinite(f.llf) and se < 10 * d["diff"].std() + 1e-9:
                fits.append(f)
        conv = [f for f in fits if f.converged] or fits
        fit = max(conv, key=lambda f: f.llf) if conv else None
    G = min(d.mission.nunique(), d.model.nunique()) if d.mission.nunique() > 1 else d.model.nunique()
    if fit is None:
        return {"est": float(d["diff"].mean()), "se": np.nan, "df": G - 1}
    return {"est": float(fit.fe_params["Intercept"]), "se": float(fit.bse["Intercept"]), "df": G - 1}


def one_test(d: pd.DataFrame, margin: float, B: int) -> dict:
    """One-sided test of mean(diff) > margin: cluster bootstrap (share of resampled means at or below the margin),
    mixed model with a t(G - 1) reference, and the exact sign test of the cells against the margin."""
    from scipy import stats
    bs = boot_samples(d, B)
    p_boot = max((bs <= margin).mean(), 1.0 / B)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    mm = lmm(d)
    p_t = float(stats.t.sf((mm["est"] - margin) / mm["se"], mm["df"])) if np.isfinite(mm["se"]) and mm["se"] > 0 else (
        0.0 if mm["est"] > margin else 1.0)
    w, l = int((d["diff"] > margin + 1e-9).sum()), int((d["diff"] < margin - 1e-9).sum())
    p_sign = float(stats.binomtest(w, w + l, alternative="greater").pvalue) if w + l else 1.0
    return {"cells": len(d), "mean": float(d["diff"].mean()), "lo": float(lo), "hi": float(hi), "p_boot": float(p_boot),
            "lmm_est": mm["est"], "lmm_se": mm["se"], "df": mm["df"], "p_t": p_t, "wins": w, "losses": l,
            "p_sign": p_sign, "missions": d.mission.nunique(), "models": d.model.nunique()}


def holm(ps: list) -> list:
    ps = [1.0 if (p is None or not np.isfinite(p)) else p for p in ps]
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [1.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def nature_confirm(design: str) -> pd.DataFrame:
    from nc_design_run import NATURE_FRAGILE, NATURE_STD
    parts = []
    for models, seeds in NE_BLOCKS:
        df = load_nature(models, seeds, REF + [design], NATURE_STD + NATURE_FRAGILE)
        if not df.empty:
            parts.append(normalize(df))         # the scale of each block comes from its own reference designs
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def scaling_confirm(design: str) -> pd.DataFrame:
    """100-agent episodes: the frozen design (experiments/nc/design_confirm) and the scaling experiment's designs."""
    rows = []
    for f in glob(f"experiments/nc/design_confirm/gemini-2.5-flash-lite/*/{design}-n{SCALE_N}/s*.json") + \
            glob(f"experiments/nc/scaling/gemini-2.5-flash-lite/*/*-n{SCALE_N}/s*.json"):
        d = json.loads(Path(f).read_text())
        r, st = d["result"], d["llm"]
        n = d.get("n_agents") or SCALE_N
        org = d["org"].replace("hierarchy-wide", "hierarchy")
        val = r["score"] if d["mission"] != "forage-dense" else r["food"] / n
        rows.append({"model": d["model"], "mission": d["mission"], "org": org, "seed": d["seed"], "value": val,
                     "calls": st["calls"], "in_tok": st["prompt_tokens"], "cost": st["cost_usd"],
                     "in_per_call": st["prompt_tokens"] / max(1, st["calls"])})
    return pd.DataFrame(rows)


def two_sided(d: pd.DataFrame, B: int) -> dict:
    from scipy import stats
    bs = boot_samples(d, B)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    mm = lmm(d)
    p_t = float(2 * stats.t.sf(abs(mm["est"] / mm["se"]), mm["df"])) if np.isfinite(mm["se"]) and mm["se"] > 0 else np.nan
    w, l = int((d["diff"] > 1e-9).sum()), int((d["diff"] < -1e-9).sum())
    return {"cells": len(d), "mean": float(d["diff"].mean()), "lo": float(lo), "hi": float(hi),
            "p_boot": float(max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1.0 / B)), "lmm_est": mm["est"],
            "lmm_se": mm["se"], "df": mm["df"], "p_t": p_t, "wins": w, "losses": l,
            "p_sign": float(stats.binomtest(w, w + l).pvalue) if w + l else 1.0}


def fp(p):
    return "-" if p is None or not np.isfinite(p) else (f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}")


def api_spend(paths: list) -> float:
    """Live API spend reported by the runners at the end of each log (calls not served from the call cache)."""
    tot = 0.0
    for f in paths:
        for line in Path(f).read_text().splitlines():
            if line.startswith("done ") and "llm {" in line:
                tot += json.loads(line.split("llm ", 1)[1]).get("api_cost_usd", 0.0)
    return tot


def dev_objectives(versions: list, rversions: list) -> tuple:
    """Development objective of every logged version (development cells only)."""
    from nc_design_run import NATURE_FRAGILE, NATURE_STD, RESCUE_DEV
    df = normalize(load_nature(DEV_MODELS, [0, 1, 2], REF + versions, NATURE_STD + NATURE_FRAGILE))
    rows = []
    for v in ["board", "bee"] + versions:
        d = paired(df, v, "hierarchy")
        std = paired(df[df.mission.isin(NATURE_STD)], v, "board") if v != "board" else None
        rows.append({"design": v, "objective": d.groupby("mission")["diff"].mean().mean(),
                     "minus_board": np.nan if std is None else std["diff"].mean(),
                     "liars": df[(df.mission == "nest-k7-liars") & (df.org == v)].norm.mean(),
                     "tbe": df[(df.mission == "trail-block-early") & (df.org == v)].norm.mean(),
                     "std": df[(df.mission.isin(NATURE_STD)) & (df.org == v)].norm.mean()})
    rd = load_rescue(["gemini-2.5-flash-lite"], [0, 1, 2], RE_REF + ["wolf"] + rversions, RESCUE_DEV)
    rrows = []
    for v in ["broadcast", "bee", "wolf"] + rversions:
        d = paired(rd, v, "hierarchy", "score")
        rrows.append({"design": v, "objective": d.groupby("mission")["diff"].mean().mean(),
                      "mean": rd[rd.org == v].score.mean()})
    return pd.DataFrame(rows), pd.DataFrame(rrows)


def confirm(B: int, write: bool = True, fig: bool = None):
    from nc_design_run import NATURE_FRAGILE, NATURE_STD, RESCUE_CONFIRM
    from natureswarm.natureenv import roost as nroost
    from natureswarm.rescueenv import roost as rroost
    D, R = FROZEN["nature"], FROZEN["rescue"]
    ne = nature_confirm(D)
    re_ = load_rescue(RE_MODELS, RE_SEEDS, RE_REF + [R], RESCUE_CONFIRM)
    std = ne[ne.mission.isin(NATURE_STD)]
    P = [("H1", "24 standard missions: roost minus coordinator (non-inferiority, margin -0.03)",
          paired(std, D, "hierarchy"), -0.03),
         ("H2", "24 standard missions: roost minus solitary agents", paired(std, D, "solitary"), 0.0),
         ("H3", "nest-k7-liars (misinformation): roost minus coordinator",
          paired(ne[ne.mission == "nest-k7-liars"], D, "hierarchy"), 0.0),
         ("H4", "trail-block-early (early block): roost minus coordinator",
          paired(ne[ne.mission == "trail-block-early"], D, "hierarchy"), 0.0),
         ("H5", "rescue-basefail (base failure): roost minus coordinator",
          paired(re_[re_.mission == "rescue-basefail"], R, "hierarchy", "score"), 0.0),
         ("H6", "rescue-misinfo (false reports): roost minus coordinator",
          paired(re_[re_.mission == "rescue-misinfo"], R, "hierarchy", "score"), 0.0),
         ("H7", "rescue-blackout (radio loss): roost minus coordinator",
          paired(re_[re_.mission == "rescue-blackout"], R, "hierarchy", "score"), 0.0)]
    prim = []
    for hid, text, d, margin in P:
        t = one_test(d, margin, B) if len(d) else {"cells": 0}
        t.update({"id": hid, "text": text, "margin": margin})
        prim.append(t)
    hb = holm([t.get("p_boot", np.nan) for t in prim])
    ht = holm([t.get("p_t", np.nan) for t in prim])
    for t, a, b in zip(prim, hb, ht):
        t["holm_boot"], t["holm_t"] = a, b
        t["verdict"] = ("held" if a < 0.05 and b < 0.05 else "held under the bootstrap only" if a < 0.05 else
                        "held under the mixed model only" if b < 0.05 else "not held")
    S = [("S1", "24 standard missions: roost minus board", paired(std, D, "board"), None),
         ("S2", "24 standard missions: roost minus bee", paired(std, D, "bee"), None),
         ("S3", "nest-k7-liars: roost minus board (predicted > 0)", paired(ne[ne.mission == "nest-k7-liars"], D, "board"), 0.0),
         ("S4", "trail-block-early: roost minus board", paired(ne[ne.mission == "trail-block-early"], D, "board"), None),
         ("S5", "rescue-clustered: roost minus coordinator (non-inferiority, margin -0.03)",
          paired(re_[re_.mission == "rescue-clustered"], R, "hierarchy", "score"), -0.03),
         ("S6", "RescueEnv, four missions: roost minus broadcast", paired(re_, R, "broadcast", "score"), None),
         ("S7", "RescueEnv, four missions: roost minus bee", paired(re_, R, "bee", "score"), None)]
    for fam in FAMILIES:
        S.append((f"S8-{fam}", f"family {fam}: roost minus coordinator", paired(std[std.family == fam], D, "hierarchy"), None))
    sec = []
    for sid, text, d, margin in S:
        t = (one_test(d, margin, B) if margin is not None else two_sided(d, B)) if len(d) else {"cells": 0}
        t.update({"id": sid, "text": text, "margin": margin})
        sec.append(t)
    sc = scaling_confirm(D)
    md = render(ne, re_, prim, sec, sc, D, R, B)
    if write:
        sys.argv = sys.argv[:1]
        from nc_analysis import write_md
        write_md(md, HEAD)
    if write if fig is None else fig:
        figure(ne, re_, prim, sc, D, R)
    print(md)


def render(ne, re_, prim, sec, sc, D, R, B) -> str:
    from nc_design_run import NATURE_FRAGILE, NATURE_STD
    L = [HEAD + "\n"]
    L.append(PREAMBLE.format(D=D, R=R, B=B) + "\n")
    L.append(summary_text(ne, re_, prim, sec, sc, D, R))
    # development history
    from natureswarm.natureenv import roost as nroost
    from natureswarm.rescueenv import roost as rroost
    ob, rob = dev_objectives(list(nroost.VERSIONS), list(rroost.VERSIONS))
    L.append("### Development history (development cells only)\n")
    L.append("Every version that was run, with its development scores (experiments/nc/design_dev/log.md has the full "
             "tables). Objective: mean over the 26 development missions of the paired difference from the coordinator. "
             "Standard: mean normalized score on the 24 standard missions.\n")
    L.append("| design | round | objective | standard | minus board, standard | nest-k7-liars | trail-block-early |")
    L.append("|---|---|---|---|---|---|---|")
    rnd = {"roost-v1": 1, "roost-v1-nq": 1, "roost-v2": 2, "roost-v2-nq": 2, "roost-v3": 3, "roost-v3-nq": 3, "roost-v4": 4}
    for _, r in ob.iterrows():
        tag = " (frozen)" if r.design == D else ""
        L.append(f"| {r.design}{tag} | {rnd.get(r.design, '-')} | {r.objective:+.3f} | {r['std']:.3f} | "
                 + ("-" if not np.isfinite(r.minus_board) else f"{r.minus_board:+.3f}") + f" | {r.liars:.3f} | {r.tbe:.3f} |")
    L.append("\nRescueEnv (Gemini 2.5 Flash-Lite, seeds 0-2, three missions). Objective: mean over the three missions of the "
             "paired difference in rescued fraction from the coordinator.\n")
    L.append("| design | objective | mean rescued |")
    L.append("|---|---|---|")
    for _, r in rob.iterrows():
        tag = " (frozen)" if r.design == R else ""
        L.append(f"| {r.design}{tag} | {r.objective:+.3f} | {r['mean']:.3f} |")
    # primary
    L.append("\n### Pre-registered primary outcomes\n")
    L.append("One-sided tests of the predicted direction against the margin (0, or -0.03 for non-inferiority). Cells are "
             "model x mission x seed. Interval: 95% two-way cluster bootstrap (missions and models resampled, seeds within "
             f"cells; {B} resamples). Bootstrap p: share of resampled means at or below the margin. Mixed model: crossed "
             "random intercepts for mission and model (model only for one mission), t reference with G - 1 df. Holm over "
             "the seven primary outcomes, separately for each method. A prediction holds when both Holm-adjusted p values "
             "are below 0.05.\n")
    L.append("| id | outcome | cells | mean [95% cluster CI] | bootstrap p (Holm) | mixed model (SE), df | t p (Holm) | cells above/below margin | verdict |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for t in prim:
        if not t.get("cells"):
            L.append(f"| {t['id']} | {t['text']} | 0 | - | - | - | - | - | no data |")
            continue
        L.append(f"| {t['id']} | {t['text']} | {t['cells']} | {t['mean']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] | "
                 f"{fp(t['p_boot'])} ({fp(t['holm_boot'])}) | {t['lmm_est']:+.3f} ({t['lmm_se']:.3f}), {t['df']} | "
                 f"{fp(t['p_t'])} ({fp(t['holm_t'])}) | {t['wins']}/{t['losses']} | {t['verdict']} |")
    L.append("\n### Pre-registered secondary outcomes (no family correction)\n")
    L.append("| id | outcome | cells | mean [95% cluster CI] | bootstrap p | mixed model (SE), df | t p | cells higher/lower | sign p |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for t in sec:
        if not t.get("cells"):
            L.append(f"| {t['id']} | {t['text']} | 0 | - | - | - | - | - | - |")
            continue
        side = "one-sided" if t["margin"] is not None else "two-sided"
        L.append(f"| {t['id']} | {t['text']} ({side}) | {t['cells']} | {t['mean']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] | "
                 f"{fp(t['p_boot'])} | {t['lmm_est']:+.3f} ({t['lmm_se']:.3f}), {t['df']} | {fp(t['p_t'])} | "
                 f"{t['wins']}/{t['losses']} | {fp(t['p_sign'])} |")
    # scores
    orgs = ["solitary", "bee", "board", "hierarchy", D]
    L.append("\n### Confirmation scores (normalized score; NatureEnv)\n")
    L.append("Cells: Gemini 2.5 and 3.1 Flash-Lite with seeds 3-5, gpt-oss 20B and Gemma 3 12B with seeds 0-2.\n")
    L.append("| row | " + " | ".join(orgs) + " | episodes per design |")
    L.append("|---|" + "---|" * (len(orgs) + 1))
    s24 = ne[ne.mission.isin(NATURE_STD)]
    fam = s24.pivot_table(index="family", columns="org", values="norm")
    for f in FAMILIES:
        L.append(f"| {f} | " + " | ".join(f"{fam.loc[f, o]:.3f}" if o in fam else "-" for o in orgs) + " | - |")
    g = s24.groupby("org").norm.mean()
    L.append("| 24 standard missions | " + " | ".join(f"{g.get(o, np.nan):.3f}" for o in orgs)
             + f" | {int((s24.org == D).sum())} |")
    for m in NATURE_FRAGILE:
        g = ne[ne.mission == m].groupby("org").norm.mean()
        L.append(f"| {m} | " + " | ".join(f"{g.get(o, np.nan):.3f}" for o in orgs) + f" | {int(((ne.mission == m) & (ne.org == D)).sum())} |")
    g = ne[ne.mission == "nest-k7-liars"].groupby("org").target_chosen.mean()
    L.append("| nest-k7-liars: promoted cavity chosen | " + " | ".join(f"{g.get(o, np.nan):.2f}" for o in orgs) + " | - |")
    g = ne[ne.mission == "trail-block-early"].groupby("org").blocked_share.mean()
    L.append("| trail-block-early: blocked-path share of trips from tick 46 | " + " | ".join(f"{g.get(o, np.nan):.2f}" for o in orgs) + " | - |")
    L.append("\nExploratory (not pre-registered): nest-k7-liars by model, normalized score and whether the promoted "
             "cavity was chosen (share of the three seeds):\n")
    L.append("| model | " + " | ".join(orgs) + " |")
    L.append("|---|" + "---|" * len(orgs))
    lm = ne[ne.mission == "nest-k7-liars"]
    for md in sorted(lm.model.unique()):
        g = lm[lm.model == md].groupby("org")
        sc_, tc = g.norm.mean(), g.target_chosen.mean()
        L.append(f"| {MODEL_LABEL.get(md, md)} | " + " | ".join(f"{sc_.get(o, np.nan):.3f} ({tc.get(o, np.nan):.2f})" for o in orgs) + " |")
    L.append("\nBy model (24 standard missions):\n")
    L.append("| model | " + " | ".join(orgs) + " | roost minus coordinator |")
    L.append("|---|" + "---|" * (len(orgs) + 1))
    bym = s24.pivot_table(index="model", columns="org", values="norm")
    for m in bym.index:
        L.append(f"| {MODEL_LABEL.get(m, m)} | " + " | ".join(f"{bym.loc[m, o]:.3f}" if o in bym else "-" for o in orgs)
                 + f" | {bym.loc[m, D] - bym.loc[m, 'hierarchy']:+.3f} |")
    L.append("\nBy mission (24 standard missions and the two fragile missions):\n")
    per = ne.pivot_table(index="mission", columns="org", values="norm")
    L.append("| mission | " + " | ".join(orgs) + " |")
    L.append("|---|" + "---|" * len(orgs))
    for m in NATURE_STD + NATURE_FRAGILE:
        if m in per.index:
            L.append(f"| {m} | " + " | ".join(f"{per.loc[m, o]:.3f}" if o in per and np.isfinite(per.loc[m, o]) else "-" for o in orgs) + " |")
    # rescue
    rorgs = ["solitary", "bee", "broadcast", "hierarchy", R]
    L.append("\n### Confirmation scores (rescued fraction; RescueEnv)\n")
    L.append("Cells: Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B and Gemma 3 12B with seeds 3-5 (RescueEnv "
             "development used Gemini 2.5 Flash-Lite with seeds 0-2 only).\n")
    L.append("| mission | " + " | ".join(rorgs) + " | episodes per design |")
    L.append("|---|" + "---|" * (len(rorgs) + 1))
    rp = re_.pivot_table(index="mission", columns="org", values="score")
    for m in RESCUE_CONFIRM_ORDER:
        if m in rp.index:
            L.append(f"| {m} | " + " | ".join(f"{rp.loc[m, o]:.3f}" if o in rp else "-" for o in rorgs)
                     + f" | {int(((re_.mission == m) & (re_.org == R)).sum())} |")
    g = re_[re_.mission == "rescue-misinfo"].groupby("org").phantom_assign_healthy.mean()
    L.append("| misinfo: healthy drones sent to phantom sites per episode | " + " | ".join(f"{g.get(o, np.nan):.1f}" for o in rorgs) + " | - |")
    g = re_.groupby("org").violations.sum()
    L.append("| provenance violations | " + " | ".join(f"{int(g.get(o, 0))}" for o in rorgs) + " | - |")
    L.append("\nBy model (mean of the four RescueEnv missions):\n")
    L.append("| model | " + " | ".join(rorgs) + " |")
    L.append("|---|" + "---|" * len(rorgs))
    rbm = re_.pivot_table(index="model", columns="org", values="score")
    for m in rbm.index:
        L.append(f"| {MODEL_LABEL.get(m, m)} | " + " | ".join(f"{rbm.loc[m, o]:.3f}" if o in rbm else "-" for o in rorgs) + " |")
    # large N
    L.append(f"\n### Large colony: {SCALE_N} agents (pre-registered secondary)\n")
    if sc.empty or D not in set(sc.org):
        L.append("No episodes of the frozen design at this size.\n")
    else:
        sorgs = [o for o in ["solitary", "bee", "ant", "flock", "broadcast", "board", "hierarchy", "hierarchy2", D] if o in set(sc.org)]
        L.append(f"Gemini 2.5 Flash-Lite, seeds 0-2, the scaling experiment's missions (experiments/nc/scaling; "
                 "hierarchy is its coordinator with a reply budget that grows with the colony). Nest and migration: "
                 "score; forage-dense: food per agent. Mean over seeds.\n")
        L.append("| mission | " + " | ".join(sorgs) + " |")
        L.append("|---|" + "---|" * len(sorgs))
        sp = sc.pivot_table(index="mission", columns="org", values="value")
        for m in sp.index:
            L.append(f"| {m} | " + " | ".join(f"{sp.loc[m, o]:.3f}" if o in sp and np.isfinite(sp.loc[m, o]) else "-" for o in sorgs) + " |")
        ip = sc.pivot_table(index="mission", columns="org", values="in_per_call")
        L.append("| input tokens per call (mean of missions) | " + " | ".join(f"{ip[o].mean():.0f}" if o in ip else "-" for o in sorgs) + " |")
        cp = sc.pivot_table(index="mission", columns="org", values="cost")
        L.append("| US$ per episode (mean of missions) | " + " | ".join(f"{cp[o].mean():.3f}" if o in cp else "-" for o in sorgs) + " |")
        L.append("\nPaired differences at 100 agents (mission x seed cells; for each mission the difference in its own "
                 "unit):\n")
        L.append("| comparison | cells | per mission (mean over seeds) | cells higher/lower |")
        L.append("|---|---|---|---|")
        sc2 = sc.rename(columns={"value": "v"})
        for ref in ["hierarchy", "board", "bee", "solitary"]:
            if ref not in set(sc2.org):
                continue
            d = paired(sc2, D, ref, "v")
            if d.empty:
                continue
            per_m = d.groupby("mission")["diff"].mean()
            w, l = int((d["diff"] > 1e-9).sum()), int((d["diff"] < -1e-9).sum())
            L.append(f"| roost minus {ref} | {len(d)} | " + "; ".join(f"{m} {v:+.3f}" for m, v in per_m.items())
                     + f" | {w}/{l} |")
    # cost
    L.append("\n### Cost\n")
    L.append("| design | NatureEnv US$ per episode | NatureEnv calls | NatureEnv input tokens | RescueEnv US$ per episode | RescueEnv calls |")
    L.append("|---|---|---|---|---|---|")
    for o in orgs:
        g = ne[ne.org == o]
        r = re_[re_.org == (R if o == D else o)]
        L.append(f"| {o} | {g.cost.mean():.4f} | {g.calls.mean():.1f} | {g.in_tok.mean():.0f} | "
                 + (f"{r.cost.mean():.4f} | {r.calls.mean():.1f}" if len(r) else "- | -") + " |")
    dev_spend = api_spend(sorted(glob("experiments/nc/design_dev/*.log") + glob("experiments/nc/design_dev/rescue/*.log")))
    conf_spend = api_spend(sorted(glob("experiments/nc/design_confirm/*.log") + glob("experiments/nc/design_confirm/rescue/*.log")))
    L.append(f"\nLive API spend logged by the runners (calls not served from the call cache): development US${dev_spend:.2f}, "
             f"confirmation US${conf_spend:.2f}, total US${dev_spend + conf_spend:.2f}. List prices recorded with the "
             f"episodes analysed here (cached calls priced as if made): NatureEnv frozen design US${ne[ne.org == D].cost.sum():.2f}, "
             f"RescueEnv frozen design US${re_[re_.org == R].cost.sum():.2f}.\n")
    L.append("\n### Figure and files\n")
    L.append("paper_nc/figures/fig_confirm.pdf/png: (a) development objective of every NatureEnv version, with the board and "
             "the bee on the same cells; (b) normalized score by family on the held-out cells; (c) the seven primary "
             "outcomes with 95% cluster bootstrap intervals (filled: the prediction held under both methods; the red tick "
             "marks the non-inferiority margin); (d) the 100-agent colonies, each mission relative to the best of the "
             "designs shown; (e) the fragile-pooling missions on held-out cells.")
    L.append("\nFiles: paper_nc/notes/design_dev_protocol.md, paper_nc/notes/prereg_confirm_nature.md, "
             "experiments/nc/design_dev/log.md, natureenv/roost.py, rescueenv/roost.py, tests/test_roost.py, "
             "scripts/nc_design_run.py, scripts/nc_design_confirm.py, experiments/nc/design_dev, experiments/nc/design_confirm.\n")
    return "\n".join(L) + "\n"


def figure(ne, re_, prim, sc, D, R, out: str = str(fig_out() / "fig_confirm")):
    """paper_nc/figures/fig_confirm.pdf/png: 180 mm wide, 6-8 pt text, the organization colours."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from nc_design_run import NATURE_STD
    from natureswarm.natureenv import roost as nroost
    from natureswarm.rescueenv import roost as rroost
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "legend.fontsize": 6, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    col = dict(PAL)
    col[D] = col[R] = PAL["roost"]
    lab = {"solitary": "Solitary", "bee": "Bee", "board": "Board", "hierarchy": "Coordinator", "broadcast": "Broadcast",
           D: "Roost", R: "Roost"}
    hatch = {"board": "/////"}

    def bar(ax, x, v, o, w, err=None):
        ax.bar(x, v, w, color=col[o], hatch=hatch.get(o), edgecolor="white", lw=0.0)
        if err is not None:
            ax.errorbar([x], [v], yerr=[[err[0]], [err[1]]], fmt="none", ecolor="#333333", elinewidth=0.5)

    def handles(orgs):
        return [Patch(facecolor=col[o], hatch=hatch.get(o), edgecolor="white", label=lab[o]) for o in orgs]

    fig = plt.figure(figsize=(7.09, 6.3))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.55], height_ratios=[1, 1, 1.05], hspace=0.75, wspace=0.42)
    # a: development history
    ax = fig.add_subplot(gs[0, 0])
    ob, rob = dev_objectives(list(nroost.VERSIONS), list(rroost.VERSIONS))
    obi = ob.set_index("design")
    vs = list(nroost.VERSIONS)
    y = [float(obi.loc[v, "objective"]) for v in vs]
    xs = np.arange(len(vs))
    ax.axhline(0, color="#999999", lw=0.6)
    for ref, ls in (("board", (0, (3, 1.5))), ("bee", ":")):
        yy = float(obi.loc[ref, "objective"])
        ax.axhline(yy, color=PAL[ref], lw=0.8, ls=ls)
        ax.text(-0.4, yy + 0.003, lab[ref], fontsize=6, color=PAL[ref], va="bottom", ha="left")
    ax.plot(xs, y, color=PAL["roost"], lw=0.8, marker="o", ms=3, zorder=3)
    if D in vs:
        i = vs.index(D)
        ax.plot([i], [y[i]], marker="o", ms=7, mfc="none", mec="black", mew=0.7, zorder=4)
        ax.annotate("frozen", (i, y[i]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=6)
    ax.set_ylim(top=max(y) + 0.025)
    ax.set_xticks(xs)
    ax.set_xticklabels([v.replace("roost-", "").replace("-nq", "\nwithout\nquorum") for v in vs], linespacing=1.0)
    ax.set_ylabel("Minus coordinator\n(development cells)")
    ax.set_title("a  Development rounds (NatureEnv)", loc="left", fontweight="bold")
    # b: confirmation, standard missions by family
    ax = fig.add_subplot(gs[0, 1])
    orgs = ["solitary", "bee", "board", "hierarchy", D]
    s24 = ne[ne.mission.isin(NATURE_STD)]
    fams = FAMILIES + ["all"]
    w = 0.16
    for j, o in enumerate(orgs):
        for k, f in enumerate(fams):
            g = s24[(s24.org == o) & ((s24.family == f) if f != "all" else True)].norm.dropna()
            if g.empty:
                continue
            lo, hi = boot_ci(g.values)
            bar(ax, k + (j - 2) * w, g.mean(), o, w * 0.92, (g.mean() - lo, hi - g.mean()))
    ax.set_xticks(np.arange(len(fams)))
    ax.set_xticklabels(["Nest", "Forage", "Compete", "Migrate", "All 24"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Normalized score")
    ax.legend(handles=handles(orgs), ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              handlelength=1.2, columnspacing=1.0)
    ax.set_title("b  Standard missions, held-out cells", loc="left", fontweight="bold", y=1.13)
    # c: pre-registered outcomes
    ax = fig.add_subplot(gs[1, 0])
    names = {"H1": "Standard, vs coordinator", "H2": "Standard, vs solitary", "H3": "Liars (nest)",
             "H4": "Early block (trail)", "H5": "Base failure (rescue)", "H6": "False reports (rescue)",
             "H7": "Radio loss (rescue)"}          # plain labels; the test IDs are mapped in Supplementary Table 18
    for i, t in enumerate(prim):
        yy = len(prim) - 1 - i
        if not t.get("cells"):
            continue
        held = t.get("verdict") == "held"
        ax.plot([t["lo"], t["hi"]], [yy, yy], color="#444444", lw=0.9, solid_capstyle="round")
        ax.plot([t["mean"]], [yy], marker="o", ms=4, color=PAL["roost"], mfc=PAL["roost"] if held else "white",
                mec=PAL["roost"], mew=1.0, zorder=3)
        if t["margin"] != 0:
            ax.plot([t["margin"]] * 2, [yy - 0.35, yy + 0.35], color="#c0392b", lw=0.8)
    ax.axvline(0, color="#999999", lw=0.6)
    ax.set_yticks(range(len(prim)))
    ax.set_yticklabels([names[t["id"]] for t in prim][::-1])
    ax.set_xlabel("Roost minus comparator\n(95% cluster bootstrap interval)")
    ax.set_title("c  Pre-registered outcomes", loc="left", fontweight="bold")
    # d: large colony
    ax = fig.add_subplot(gs[1, 1])
    if not sc.empty and D in set(sc.org):
        sorgs = [o for o in ["solitary", "bee", "board", "hierarchy", D] if o in set(sc.org)]
        mis = ["nest-k7-static", "migrate-f10-hawks", "forage-dense"]
        for j, o in enumerate(sorgs):
            for k, m in enumerate(mis):
                g = sc[(sc.org == o) & (sc.mission == m)]["value"]
                ref = sc[(sc.mission == m) & sc.org.isin(sorgs)].groupby("org")["value"].mean().max()
                if len(g) and ref:
                    bar(ax, k + (j - (len(sorgs) - 1) / 2) * 0.16, g.mean() / ref, o, 0.15)
        ax.set_xticks(range(len(mis)))
        ax.set_xticklabels(["Nest-site selection", "Migration with hawks", "Foraging (dense)"])
        ax.set_ylabel("Relative to the best\nof these designs")
        ax.set_ylim(0, 1.08)
        ax.legend(handles=handles(sorgs), ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  handlelength=1.2, columnspacing=1.0)
    else:
        ax.text(0.5, 0.5, "no large-colony episodes", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
    ax.set_title(f"d  Colonies of {SCALE_N} agents (Gemini 2.5 Flash-Lite)", loc="left", fontweight="bold", y=1.13)
    # e: fragile missions, scores by design
    ax = fig.add_subplot(gs[2, :])
    groups = [("nest-k7-liars", ne, "norm", ["solitary", "bee", "board", "hierarchy", D]),
              ("trail-block-early", ne, "norm", ["solitary", "bee", "board", "hierarchy", D]),
              ("rescue-clustered", re_, "score", ["solitary", "bee", "broadcast", "hierarchy", R]),
              ("rescue-misinfo", re_, "score", ["solitary", "bee", "broadcast", "hierarchy", R]),
              ("rescue-basefail", re_, "score", ["solitary", "bee", "broadcast", "hierarchy", R]),
              ("rescue-blackout", re_, "score", ["solitary", "bee", "broadcast", "hierarchy", R])]
    w = 0.15
    for i, (m, df, val, os_) in enumerate(groups):
        for j, o in enumerate(os_):
            g = df[(df.mission == m) & (df.org == o)][val].dropna()
            if g.empty:
                continue
            lo, hi = boot_ci(g.values)
            bar(ax, i + (j - 2) * w, g.mean(), o, w * 0.92, (g.mean() - lo, hi - g.mean()))
    ax.axvline(1.5, color="#cccccc", lw=0.6)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(["NatureEnv\nnest, two liars", "NatureEnv\ntrail, early block", "RescueEnv\nreference",
                        "RescueEnv\nfalse reports", "RescueEnv\nbase failure", "RescueEnv\nradio loss"])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.legend(handles=handles(["solitary", "bee", "board", "broadcast", "hierarchy", D]), ncol=6, frameon=False,
              loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.0)
    ax.set_title("e  Missions where central pooling is fragile, held-out cells", loc="left", fontweight="bold", y=1.12)
    fig.savefig(str(out) + ".pdf", bbox_inches="tight")
    fig.savefig(str(out) + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def summary_text(ne, re_, prim, sec, sc, D, R) -> str:
    """Plain-language summary; every number comes from the tables of this section."""
    from nc_design_run import NATURE_STD
    P = {t["id"]: t for t in prim}
    Sx = {t["id"]: t for t in sec}
    held = [t["id"] for t in prim if t.get("verdict") == "held"]
    boot_only = [t["id"] for t in prim if t.get("verdict") == "held under the bootstrap only"]
    s24 = ne[ne.mission.isin(NATURE_STD)]
    m = s24.groupby("org").norm.mean()

    def ci(t):
        return f"{t['mean']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}]"
    words = {0: "None", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "All seven"}
    out = ["### Summary\n"]
    out.append(f"{words[len(held)]} of the seven pre-registered primary predictions held under both cluster-robust "
               f"methods after Holm correction" + (f" ({', '.join(held)})." if held else "."))
    if boot_only:
        ht = sorted({round(P[h]["holm_t"], 3) for h in boot_only})
        idx = [int(h[1:]) for h in boot_only]
        listed = (f"H{idx[0]} to H{idx[-1]}" if len(idx) > 2 and idx == list(range(idx[0], idx[-1] + 1))
                  else " and ".join(boot_only) if len(idx) <= 2 else ", ".join(boot_only))
        out.append(f"{listed} held under the two-way cluster bootstrap alone. With four models the mixed "
                   f"model has three degrees of freedom, and it left them at Holm-adjusted p values of "
                   + (f"{ht[0]:.3f}" if len(ht) == 1 else f"{ht[0]:.3f} to {ht[-1]:.3f}") + ".")
    h1 = P["H1"]
    out.append(f"On the 24 standard missions (held-out cells) the roost scored {m.get(D, np.nan):.3f}, the coordinator "
               f"{m.get('hierarchy', np.nan):.3f}, the board {m.get('board', np.nan):.3f}, the bee {m.get('bee', np.nan):.3f} "
               f"and solitary agents {m.get('solitary', np.nan):.3f}.")
    out.append(f"The roost minus the coordinator was {ci(h1)}, so the roost was not worse than the coordinator on these "
               "cells, but non-inferiority at the margin of -0.03 did not reach the pre-registered bar"
               if h1.get("verdict") != "held" else
               f"The roost minus the coordinator was {ci(h1)}, and non-inferiority at the margin of -0.03 held (H1)")
    out[-1] += (", and a lead over the coordinator was not shown." if h1.get("lo", 0) <= 0 else ".")
    out.append(f"The gain over solitary agents was {ci(P['H2'])} (H2).")
    for hid, what in (("H3", "With two unreliable scouts (nest-k7-liars)"), ("H4", "With the shortest path blocked early"),
                      ("H5", "When the base station failed"), ("H6", "With false reports from faulty drones"),
                      ("H7", "With radios reaching 3 cells")):
        t = P.get(hid)
        if t and t.get("cells"):
            out.append(f"{what}, the roost minus the coordinator was {ci(t)} ({hid}).")
    liar = ne[ne.mission == "nest-k7-liars"].groupby("org").target_chosen.mean()
    t1, t3 = Sx.get("S1"), Sx.get("S3")
    out.append(f"Against the board the roost differed by {ci(t1)} on the standard missions and by {ci(t3)} with "
               f"unreliable scouts. There the roost chose the promoted cavity in {liar.get(D, np.nan):.2f} of episodes, "
               f"the board in {liar.get('board', np.nan):.2f} and the coordinator in {liar.get('hierarchy', np.nan):.2f}.")
    if liar.get(D, 0) > 0:
        lm = ne[(ne.mission == "nest-k7-liars") & (ne.org == D)]
        gem = lm[lm.model.isin(DEV_MODELS)].target_chosen.mean()
        new = lm[~lm.model.isin(DEV_MODELS)].target_chosen.mean()
        out.append(f"In development the roost had never chosen the promoted cavity. On held-out cells it chose it in "
                   f"{gem:.2f} of episodes with the two Gemini models and in {new:.2f} with gpt-oss 20B and Gemma 3 12B "
                   "(exploratory split), so this protection did not carry over to the new models.")
    t5 = Sx.get("S5")
    if t5 and t5.get("cells"):
        out.append(f"On the RescueEnv reference mission the roost minus the coordinator was {ci(t5)}.")
    if not sc.empty and D in set(sc.org):
        d = paired(sc.rename(columns={"value": "v"}), D, "hierarchy", "v")
        if not d.empty:
            w, l = int((d["diff"] > 1e-9).sum()), int((d["diff"] < -1e-9).sum())
            out.append(f"With {SCALE_N} agents the roost scored higher than the coordinator in {w} of {len(d)} mission x "
                       f"seed cells, lower in {l} and the same in {len(d) - w - l}.")
    c = ne.groupby("org").cost.mean()
    out.append(f"The roost cost US${c.get(D, np.nan):.4f} per NatureEnv episode, against US${c.get('hierarchy', np.nan):.4f} "
               f"for the coordinator and US${c.get('board', np.nan):.4f} for the board.")
    if h1.get("lo", 0) <= 0:
        names = {"H3": "unreliable scouts", "H4": "the early block", "H5": "base failure", "H6": "false reports",
                 "H7": "radio loss"}
        strict = [names[h] for h in held if h in names]
        out.append("In short, the roost did not demonstrably beat the coordinator on the standard missions. Its "
                   "advantages lie in the missions where central pooling is fragile, and "
                   + (("only " + strict[0] + " passed") if len(strict) == 1 else (", ".join(strict) + " passed") if strict
                      else "none of them passed") + " the strict test.")
    return out[0] + " ".join(x for x in out[1:] if x) + "\n"


RESCUE_CONFIRM_ORDER = ["rescue-clustered", "rescue-misinfo", "rescue-basefail", "rescue-blackout"]
PREAMBLE = ("Protocol: paper_nc/notes/design_dev_protocol.md (written before any episode of the new design). "
            "Pre-registration: paper_nc/notes/prereg_confirm_nature.md (written after development and before any "
            "confirmation episode, with the SHA-256 of the frozen code). Code: natureenv/roost.py (frozen NatureEnv "
            "design {D}), rescueenv/roost.py (frozen RescueEnv design {R}); runner scripts/nc_design_run.py; this analysis "
            "scripts/nc_design_confirm.py; development log experiments/nc/design_dev/log.md; episodes in "
            "experiments/nc/design_dev (development) and experiments/nc/design_confirm (confirmation, with the comparator "
            "cells that did not exist before). Normalized score as in the main grid, except that foraging food is divided "
            "by the largest food that any of the reference designs (solitary, bee, hierarchy, board) collected in the same "
            "mission and seed over the models of the block (the two Gemini models with seeds 3-5, and gpt-oss 20B with "
            "Gemma 3 12B on seeds 0-2); the roost never sets the scale.")


def fingerprint(nature: str, rescue: str) -> dict:
    """SHA-256 of the design files, and of the outcomes of the frozen designs with the uniformly random policy (no
    model calls) on every confirmation mission at seeds 3 and 0, and at 100 agents on the scaling missions: any change
    of the code the designs run on (shared mission modules included) changes the second hash."""
    import hashlib
    from natureswarm.natureenv import roost as nroost
    from natureswarm.natureenv.common import DecisionEngine
    from natureswarm.natureenv.run import random_policy
    from natureswarm.rescueenv import roost as rroost
    from natureswarm.rescueenv.run import random_policy as rescue_random
    from nc_design_run import NATURE_FRAGILE, NATURE_STD, RESCUE_CONFIRM, SCALE_MISSIONS
    files = {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ("natureenv/roost.py", "rescueenv/roost.py")}
    out = []
    for seed in (3, 0):
        for m in NATURE_STD + NATURE_FRAGILE:
            e = DecisionEngine(None, "fake", policy=random_policy, base_seed=seed)
            o = DecisionEngine(None, "fake", policy=random_policy, base_seed=seed + 7919)
            r = nroost.make(m, nature, e, seed, opp_engine=o).run()
            out.append([m, seed, r["score"], e.calls])
        for m in RESCUE_CONFIRM:
            e = DecisionEngine(None, "fake", policy=rescue_random, base_seed=seed)
            r = rroost.make(m, rescue, e, seed).run()
            out.append([m, seed, r["score"], e.calls, r["audit"]["violations"]])
    for m in SCALE_MISSIONS:
        e = DecisionEngine(None, "fake", policy=random_policy, base_seed=0, workers=4)
        r = nroost.make(m, nature, e, 0, n_agents=100).run()
        out.append([m, 100, r["score"], e.calls])
    behaviour = hashlib.sha256(json.dumps(out, sort_keys=True, default=str).encode()).hexdigest()
    return {"files": files, "behaviour": behaviour, "n_outcomes": len(out)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dev", "confirm", "fingerprint"])
    ap.add_argument("--versions", default="")
    ap.add_argument("--rescue-versions", default="")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--fig-only", action="store_true", help="draw the figure without writing RESULTS_NC.md")
    a = ap.parse_args()
    if a.cmd == "fingerprint":
        print(json.dumps(fingerprint(a.versions or "roost-v3", a.rescue_versions or "roost-v1"), indent=1))
        return
    if a.cmd == "dev":
        print(dev_tables([v for v in a.versions.split(",") if v], [v for v in a.rescue_versions.split(",") if v]))
        return
    confirm(a.boot, write=not (a.no_md or a.fig_only), fig=True if a.fig_only else None)


if __name__ == "__main__":
    main()
