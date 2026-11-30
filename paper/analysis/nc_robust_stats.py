#!/usr/bin/env python3
"""Cluster-robust inference for the paired gains of each design over the solitary colony, in the NatureEnv main grid
(experiments/nc/main, six main organizations) and the RescueEnv main grid (experiments/nc/rescue_main, eleven
organizations). Writes the section "## Cluster-robust inference" of experiments/RESULTS_NC.md.

The unit of the paired design is the cell (model, mission, seed): each design is compared with the solitary colony
of the same model in the same habitat. Cells that share a mission or a model are not independent, so two methods
replace the episode bootstrap and the sign test over cells:

(a) Two-way cluster bootstrap. Each resample draws missions with replacement and models with replacement,
    independently, and then seeds with replacement within every drawn (mission, model) cell. The statistic is the
    mean paired difference over the resampled cells. Percentile intervals; the two-sided p value is twice the
    smaller tail share of resamples at or beyond zero (at least 1/B). Resampling both factors at once (the
    "pigeonhole" bootstrap) counts the residual variance more than once, so the intervals are conservative.
(b) Linear mixed model of the paired difference with crossed random intercepts for mission and model:
        diff_cms = mu + a_m + b_c + e_cms,   a_m ~ N(0, s_mission^2),  b_c ~ N(0, s_model^2)
    fitted by REML with statsmodels MixedLM. MixedLM handles only nested groups directly; crossed effects are fitted
    in its documented way, with all rows in one group and one variance component per factor (vc_formula). The test
    of mu uses the Wald z of MixedLM and, because there are only 8 (NatureEnv) or 4 (RescueEnv) models, also a t
    reference with G - 1 degrees of freedom, G the number of clusters of the smaller factor (7 in NatureEnv, 3 in
    RescueEnv), the small-cluster rule for multiway clustering of Cameron, Gelbach and Miller (2011). A sensitivity
    fit adds variance components for the mission x model interaction and for the habitat (mission x seed).

One Holm adjustment per confirmatory family: the five NatureEnv designs against solitary agents, and the ten
RescueEnv designs against solitary drones, applied separately to each method. A gain is called robust when the
Holm-adjusted p value is below 0.05 under both the cluster bootstrap and the mixed model (t reference).

The coordinator's NatureEnv gain is also decomposed by mission family and with and without the four hawk missions.

  python3 scripts/nc_robust_stats.py [--boot 10000] [--no-md]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = paper_root()
os.chdir(ROOT_DIR)
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_argv, sys.argv = sys.argv, sys.argv[:1]          # nc_analysis reads sys.argv[1] at import
from nc_analysis import ORGS as NE_ORGS, load as ne_load, normalize, write_md  # noqa: E402
sys.argv = _argv

HEAD = "## Cluster-robust inference"
NE_ROOT, RE_ROOT = Path("experiments/nc/main"), Path("experiments/nc/rescue_main")
# the eight NatureEnv and four RescueEnv models of the submitted manuscript
NE_BASE = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/google/gemma-3-12b-it", "or/openai/gpt-oss-20b",
           "vllm/llama3.1-8b", "vllm/mistral-7b", "vllm/olmo2-7b", "vllm/qwen3-8b"]
RE_BASE = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/google/gemma-3-12b-it", "or/openai/gpt-oss-20b"]
HAWK = "hawks"
LABEL = {"or/xiaomi/mimo-v2.6-pro": "MiMo-V2.6-Pro"}
FAMILY_ORDER = ["nest", "forage", "compete", "migrate"]


# ----------------------------------------------------------------------------- data
def natureenv(models=None) -> pd.DataFrame:
    """Paired differences (design minus solitary) per cell, with the normalized score computed on the models used."""
    df = ne_load(NE_ROOT, replication=True)
    df = df[df.org.isin(NE_ORGS)]
    if models is not None:
        df = df[df.model.isin(models)]
    df = normalize(df)
    return paired(df, "norm", NE_ORGS)


def rescueenv(models=None) -> pd.DataFrame:
    _a, sys.argv = sys.argv, sys.argv[:1]
    from rescue_analysis import load as re_load  # noqa: E402
    from natureswarm.rescueenv.orgs import MAIN_ORGS
    sys.argv = _a
    df = re_load(str(RE_ROOT), "main", replication=True)
    df = df[df.org.isin(MAIN_ORGS)]
    if models is not None:
        df = df[df.model.isin(models)]
    return paired(df, "score", MAIN_ORGS)


def paired(df: pd.DataFrame, value: str, orgs: list) -> pd.DataFrame:
    keys = ["model", "mission", "seed"]
    piv = df.pivot_table(index=keys, columns="org", values=value)
    fam = df.drop_duplicates("mission").set_index("mission")["family"]
    rows = []
    for o in orgs[1:]:
        if o not in piv:
            continue
        d = (piv[o] - piv["solitary"]).dropna().rename("diff").reset_index()
        d["org"] = o
        rows.append(d)
    out = pd.concat(rows, ignore_index=True)
    out["family"] = out.mission.map(fam)
    out["hawks"] = out.mission.str.contains(HAWK)
    return out


# ----------------------------------------------------------------------------- (a) cluster bootstrap
def cube(d: pd.DataFrame):
    missions, models, seeds = sorted(d.mission.unique()), sorted(d.model.unique()), sorted(d.seed.unique())
    A = np.full((len(missions), len(models), len(seeds)), np.nan)
    mi = {m: i for i, m in enumerate(missions)}
    mo = {m: i for i, m in enumerate(models)}
    se = {s: i for i, s in enumerate(seeds)}
    A[d.mission.map(mi).to_numpy(), d.model.map(mo).to_numpy(), d.seed.map(se).to_numpy()] = d["diff"].to_numpy()
    return A


def cluster_boot(d: pd.DataFrame, B: int, seed: int = 0, chunk: int = 500) -> dict:
    """Two-way (mission x model) cluster bootstrap with seeds resampled within cells."""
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
    est = float(np.nanmean(A))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return {"est": est, "lo": float(lo), "hi": float(hi), "p": float(max(p, 1.0 / B)), "se": float(bs.std(ddof=1)),
            "n_missions": nm, "n_models": nc}


# ----------------------------------------------------------------------------- (b) mixed model
def anova_se(d: pd.DataFrame) -> float:
    """Closed-form standard error of the grand mean for crossed random intercepts in the balanced layout
    (missions x models x seeds): sqrt((MS_mission + MS_model - MS_residual) / (I J K)), with negative variance
    estimates set to zero. Used to check the REML fit."""
    A = cube(d)
    if np.isnan(A).any():
        return np.nan
    I, J, K = A.shape
    g = A.mean()
    msa = J * K * ((A.mean(axis=(1, 2)) - g) ** 2).sum() / (I - 1)
    msb = I * K * ((A.mean(axis=(0, 2)) - g) ** 2).sum() / (J - 1)
    fit = A.mean(axis=(1, 2))[:, None, None] + A.mean(axis=(0, 2))[None, :, None] - g
    mse = ((A - fit) ** 2).sum() / (I * J * K - I - J + 1)
    sa2, sb2 = max((msa - mse) / (J * K), 0.0), max((msb - mse) / (I * K), 0.0)
    return float(np.sqrt(sa2 / I + sb2 / J + mse / (I * J * K)))


def mixed(d: pd.DataFrame, sensitivity: bool = False) -> dict:
    import statsmodels.formula.api as smf
    d = d.copy()
    d["one"] = 1
    d["habitat"] = d.mission + ":s" + d.seed.astype(str)
    d["cell"] = d.mission + ":" + d.model
    vc = {"mission": "0 + C(mission)", "model": "0 + C(model)"}
    if sensitivity:
        vc.update({"cell": "0 + C(cell)", "habitat": "0 + C(habitat)"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.mixedlm("diff ~ 1", d, groups="one", vc_formula=vc, re_formula="0")
        fits = []
        for method in ("lbfgs", "powell", "nm", "cg"):
            try:
                f = m.fit(reml=True, method=method)
            except Exception:  # noqa: BLE001 - try the next optimizer
                continue
            se = float(f.bse["Intercept"])
            # keep fits with a usable standard error (a variance component on the boundary can make it explode)
            if np.isfinite(se) and np.isfinite(f.llf) and se < 10 * d["diff"].std() + 1e-9:
                fits.append(f)
        # the optimizers do not always reach the REML maximum for crossed components: keep the converged fit with the
        # highest restricted likelihood (in the balanced main-effects model it reproduces the ANOVA estimator)
        conv = [f for f in fits if f.converged] or fits
        fit = max(conv, key=lambda f: f.llf) if conv else None
    if fit is None:
        return {"est": np.nan, "se": np.nan, "p_z": np.nan}
    est, se = float(fit.fe_params["Intercept"]), float(fit.bse["Intercept"])
    names = list(m.exog_vc.names) if hasattr(m, "exog_vc") else list(vc)
    comps = {n: float(v) for n, v in zip(names, fit.vcomp)}
    return {"est": est, "se": se, "p_z": float(2 * stats.norm.sf(abs(est / se))), "vc": comps,
            "resid": float(fit.scale), "converged": bool(fit.converged)}


def holm(ps: list) -> list:
    ps = [1.0 if (p is None or not np.isfinite(p)) else p for p in ps]
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [1.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def episode_ci(x: np.ndarray, B: int = 4000, seed: int = 0):
    rng = np.random.default_rng(seed)
    b = rng.choice(x, size=(B, len(x)), replace=True).mean(axis=1)
    return np.percentile(b, [2.5, 97.5])


def family_table(P: pd.DataFrame, B: int) -> pd.DataFrame:
    rows = []
    for o in P.org.unique():
        d = P[P.org == o]
        bt = cluster_boot(d, B)
        lmm = mixed(d)
        g_df = min(d.mission.nunique(), d.model.nunique()) - 1      # t(G - 1), G = clusters of the smaller factor
        t_p = float(2 * stats.t.sf(abs(lmm["est"] / lmm["se"]), g_df)) if np.isfinite(lmm["se"]) else np.nan
        sens = mixed(d, sensitivity=True)
        chk = anova_se(d)
        if np.isfinite(chk) and abs(chk - lmm["se"]) > 0.05 * chk:
            print(f"warning: {o}: REML standard error {lmm['se']:.4f} differs from the ANOVA value {chk:.4f}", flush=True)
        w, l = int((d["diff"] > 1e-9).sum()), int((d["diff"] < -1e-9).sum())
        elo, ehi = episode_ci(d["diff"].to_numpy())
        rows.append({"org": o, "cells": len(d), "mean": d["diff"].mean(), "ep_lo": elo, "ep_hi": ehi,
                     "sign_p": stats.binomtest(w, w + l).pvalue if w + l else 1.0,
                     "boot_lo": bt["lo"], "boot_hi": bt["hi"], "boot_p": bt["p"],
                     "lmm_est": lmm["est"], "lmm_se": lmm["se"], "anova_se": chk, "lmm_pz": lmm["p_z"], "t_df": g_df, "lmm_pt": t_p,
                     "sd_mission": np.sqrt(max(lmm.get("vc", {}).get("mission", np.nan), 0)),
                     "sd_model": np.sqrt(max(lmm.get("vc", {}).get("model", np.nan), 0)),
                     "sd_resid": np.sqrt(lmm.get("resid", np.nan)),
                     "sens_se": sens["se"], "sens_pz": sens["p_z"]})
    T = pd.DataFrame(rows)
    T["sign_holm"] = holm(T.sign_p.tolist())
    T["boot_holm"] = holm(T.boot_p.tolist())
    T["lmm_holm_z"] = holm(T.lmm_pz.tolist())
    T["lmm_holm_t"] = holm(T.lmm_pt.tolist())
    T["sens_holm"] = holm(T.sens_pz.tolist())
    T["robust"] = (T.boot_holm < 0.05) & (T.lmm_holm_t < 0.05)
    return T


def fp(p):
    return "-" if p is None or not np.isfinite(p) else (f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}")


def render(T: pd.DataFrame, title: str, n_models: int, n_missions: int) -> list:
    out = [f"### {title}\n",
           f"{n_missions} missions, {n_models} models, 3 seeds. Columns: mean paired gain over the solitary colony; the "
           "episode-level bootstrap interval and the sign test over cells used so far (Holm-adjusted here); the two-way "
           "cluster bootstrap over missions and models (seeds resampled within cells); the crossed mixed model "
           "(estimate, standard error, Wald-z and t p values, Holm-adjusted within the family); and the "
           "sensitivity fit with mission x model and habitat components. Robust: Holm p < 0.05 under both the cluster "
           "bootstrap and the mixed model with the t reference.\n",
           "| design | cells | gain | episode CI | sign p (Holm) | cluster-bootstrap CI | bootstrap p (Holm) | "
           "LMM gain (SE) | LMM z p (Holm) | t df | LMM t p (Holm) | SD mission / model / residual | "
           "sensitivity SE, z p (Holm) | robust |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in T.iterrows():
        out.append(f"| {r.org} | {r.cells} | {r['mean']:+.3f} | [{r.ep_lo:+.3f}, {r.ep_hi:+.3f}] | "
                   f"{fp(r.sign_p)} ({fp(r.sign_holm)}) | [{r.boot_lo:+.3f}, {r.boot_hi:+.3f}] | {fp(r.boot_p)} ({fp(r.boot_holm)}) | "
                   f"{r.lmm_est:+.3f} ({r.lmm_se:.3f}) | {fp(r.lmm_pz)} ({fp(r.lmm_holm_z)}) | {r.t_df} | "
                   f"{fp(r.lmm_pt)} ({fp(r.lmm_holm_t)}) | {r.sd_mission:.3f} / {r.sd_model:.3f} / {r.sd_resid:.3f} | "
                   f"{r.sens_se:.3f}, {fp(r.sens_pz)} ({fp(r.sens_holm)}) | {'yes' if r.robust else 'no'} |")
    keep = T[T.robust].org.tolist()
    lost = T[(T.sign_holm < 0.05) & ~T.robust].org.tolist()
    gain = T.set_index("org")["mean"]
    out.append(f"\nRobust gains or losses: {', '.join(f'{o} ({gain[o]:+.3f})' for o in keep) or 'none'}. "
               f"Significant by the Holm-adjusted sign test over cells but not robust: {', '.join(lost) or 'none'}.\n")
    return out


def decomposition(P: pd.DataFrame, B: int, org: str = "hierarchy", label: str = "the eight pre-specified models") -> list:
    """The coordinator's NatureEnv gain by mission family and with and without the hawk missions (cluster bootstrap
    over the missions of each subset and the models)."""
    h = P[P.org == org]
    out = [f"### Decomposition of the {org} gain in NatureEnv ({label})\n",
           "Gain over the solitary colony, with two-way cluster-bootstrap intervals over the missions of each subset and the "
           "models. Share: the subset's part of the pooled gain (sum of its cell differences over the sum of all cell "
           "differences). In the hierarchy the coordinator sets one heading for all birds, so the flock moves as one body and "
           "no bird is ever alone; a hawk takes a bird in its zone only when fewer than two others are within 8 units (with "
           "probability 0.2 per tick, natureenv/migrate.py).\n",
           "| subset | missions | cells | gain [cluster-bootstrap 95% CI] | share of pooled gain |", "|---|---|---|---|---|"]
    total = h["diff"].sum()
    subsets = [("all missions", h)] + [(f"family: {f}", h[h.family == f]) for f in FAMILY_ORDER if (h.family == f).any()]
    subsets += [("hawk missions (4)", h[h.hawks]), ("without hawk missions", h[~h.hawks]),
                ("migration without hawks", h[(h.family == "migrate") & ~h.hawks]),
                ("without migration", h[h.family != "migrate"])]
    for name, d in subsets:
        bt = cluster_boot(d, B)
        out.append(f"| {name} | {d.mission.nunique()} | {len(d)} | {bt['est']:+.3f} [{bt['lo']:+.3f}, {bt['hi']:+.3f}] | "
                   f"{d['diff'].sum() / total:.2f} |")
    # every design without the hawk missions: does the ranking hold?
    out.append("\nAll designs with and without the four hawk missions (gain over solitary, cluster-bootstrap 95% CI):\n")
    out.append("| design | all missions | without hawk missions | hawk missions only | without migration |")
    out.append("|---|---|---|---|---|")
    for o in P.org.unique():
        d = P[P.org == o]
        cells = []
        for sub in (d, d[~d.hawks], d[d.hawks], d[d.family != "migrate"]):
            bt = cluster_boot(sub, B)
            cells.append(f"{bt['est']:+.3f} [{bt['lo']:+.3f}, {bt['hi']:+.3f}]")
        out.append(f"| {o} | " + " | ".join(cells) + " |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--no-md", action="store_true")
    a = ap.parse_args()
    md = [HEAD + "\n",
          "Written by scripts/nc_robust_stats.py. The paired design compares each design with the solitary colony of the same "
          "model in the same habitat (mission and seed). Cells that share a mission or a model are not independent, so the "
          f"gains are tested with a two-way cluster bootstrap ({a.boot} resamples of missions and models, seeds resampled "
          "within cells) and with a linear mixed model of the paired difference with crossed random intercepts for mission "
          "and model (statsmodels MixedLM, REML). MixedLM fits only nested groups directly, so the crossed effects are "
          "fitted with every row in one group and one variance component per factor, which is the documented way to fit "
          "crossed random effects in statsmodels. The optimizers do not always reach the REML maximum, so each model is "
          "fitted with four of them and the converged fit with the highest restricted likelihood is kept; its standard error "
          "of the mean gain equals the closed-form ANOVA estimator of the balanced layout (checked in the script). "
          "With so few models the Wald z test is liberal, so a t reference "
          "with G - 1 degrees of freedom is reported as well, G being the number of clusters of the smaller factor "
          "(the models: 7 df with eight NatureEnv models, 3 with four RescueEnv models). The two-way bootstrap counts the "
          "residual variance more than once and is conservative, but with four or five models it rests on few distinct "
          "resamples of the model factor. "
          "One Holm adjustment is "
          "applied per confirmatory family (the five NatureEnv designs against solitary agents, and the ten RescueEnv "
          "designs against solitary drones), separately for each test. The confirmatory analysis uses the pre-specified "
          "models (eight in NatureEnv, four in RescueEnv). The sets that add the stronger-model replication "
          "(MiMo-V2.6-Pro, section \"Stronger model replication\") are a sensitivity check only.\n"]
    ne_models = sorted({m for m in ne_load(NE_ROOT, replication=True).model.unique()})
    re_models = sorted({p.name for p in RE_ROOT.iterdir() if p.is_dir()})
    sets = [("NatureEnv, the eight pre-specified models (confirmatory)", natureenv(NE_BASE), "ne8")]
    extra_ne = [m for m in ne_models if m not in NE_BASE]
    if extra_ne:
        sets.append((f"NatureEnv sensitivity check: the eight models plus the stronger-model replication "
                     f"({', '.join(LABEL.get(m, m) for m in extra_ne)}; scores normalized over all {len(ne_models)} models)",
                     natureenv(None), "neall"))
    sets.append(("RescueEnv, the four pre-specified models (confirmatory)", rescueenv(RE_BASE), "re4"))
    re_extra = [m for m in re_models if m.replace("_", "/") not in [x.replace("_", "/") for x in RE_BASE]]
    if re_extra:
        P_all = rescueenv(None)
        sets.append((f"RescueEnv sensitivity check: the four models plus the stronger-model replication "
                     f"({', '.join(LABEL.get(m, m) for m in sorted(set(P_all.model) - set(RE_BASE)))})", P_all, "reall"))
    results = {}
    for title, P, tag in sets:
        T = family_table(P, a.boot)
        results[tag] = (T, P)
        md += render(T, title, P.model.nunique(), P.mission.nunique())
        print(title)
        print(T[["org", "mean", "boot_lo", "boot_hi", "boot_holm", "lmm_est", "lmm_se", "lmm_holm_z", "t_df",
                 "lmm_holm_t", "sign_holm", "robust"]].round(4).to_string())
    md += decomposition(results["ne8"][1], a.boot)
    if "neall" in results:
        md.append("")
        h = results["neall"][1]
        h = h[h.org == "hierarchy"]
        bt_all, bt_nh = cluster_boot(h, a.boot), cluster_boot(h[~h.hawks], a.boot)
        md.append(f"Sensitivity check with the stronger-model replication added ({h.model.nunique()} models): hierarchy gain {bt_all['est']:+.3f} [{bt_all['lo']:+.3f}, "
                  f"{bt_all['hi']:+.3f}], without the hawk missions {bt_nh['est']:+.3f} [{bt_nh['lo']:+.3f}, "
                  f"{bt_nh['hi']:+.3f}]; share of the pooled gain from the hawk missions "
                  f"{h[h.hawks]['diff'].sum() / h['diff'].sum():.2f}.\n")
    text = "\n".join(md) + "\n"
    if not a.no_md:
        write_md(text, HEAD)
    print(text)


if __name__ == "__main__":
    main()
