#!/usr/bin/env python3
"""Round 18, analysis B1: the span-of-control law written on the coordinator's own rescues, its spans against the same
model's response-threshold drones, and what in the coordinator's orders grows with the team.

Exploratory. Stored data only (no model call, no network). Written after looking at the stored order measures of
experiments/nc/laws/span_cells.csv on 21 November 2026, so none of this is a registered test; it is the basis for one
(paper_nmi/notes/round18/registration_draft_L7.md).

Part 1, the law on the coordinator's own score. S_c(N) = S_8 - beta log2(N/8), fitted by least squares on the mean
coordinator score at 8, 16 and 32 drones (mean over seeds within each world type, then the mean of the two world types,
as for D in the manuscript), and its predictions for every larger size that was run. The seven models of the law, with
the series of the stored law table (experiments/review_r14/a2_fixed_comparator.py SERIES). Beside it, the present law
on D (best of three; recomputed by A2) for the same sizes.

Part 2, the span against the same model's response-threshold drones: N* = 8 * 2^((S_8 - T)/beta), with T the mean
score of that model's response-threshold drones over all the sizes at which they ran (their score changes little with
team size). Same-model threshold drones ran for the three smaller models (8 to 128 drones), Gemini 4 Argon (32 and 128)
and Gemini 3.6 Flash (8, and 128 in the simple world); none for Gemini 2.5 Flash and Llama 4 Maverick.

Part 3, the orders. For each model and size, the share of site and search orders that sent a drone into another
district ('far', rescueenv/span.py via scripts/nc_span.py far_ord) and the share of site orders to a site that already
had as many drones as it could use ('dup'), averaged as above. (a) The within-model relation of S_c to these shares,
one slope shared by all models (model fixed effects), with every size. (b) Each model's growth of 'far' per doubling
against its loss per doubling beta. (c) Leave one model out: beta predicted as kappa x (growth of 'far' per doubling),
kappa from the other models, the growth from the model's own 8 to 32 drones only, against beta fitted on 8 to 32 and
against beta over all sizes.

  python3 experiments/law_r18/b1_law_reanalysis.py
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import a2_fixed_comparator as A2  # noqa: E402

OUT = paper_root() / "experiments/law_r18"
NC = ROOT / "experiments/nc"
SEVEN = A2.SEVEN
SHORT = ["Mistral Medium 3.1", "gpt-oss 120B"]          # ran with 8 to 32 drones only
CAL = (8, 16, 32)
BOOT, BOOT_SEED = 10000, 0


def x8(n):
    return np.log2(np.asarray(n, float) / 8.0)


def cells(name):
    t = pd.read_csv(A2.CELLS)
    return t[t.series == A2.SERIES[name]].copy()


def by_size(T, col):
    """mean over seeds within each world type, then the mean of the world types; sizes present in every world type"""
    g = T.groupby(["n", "world"])[col].mean().unstack("world")
    g = g.dropna()
    return {int(n): float(v) for n, v in g.mean(axis=1).items()}


def fit(points, cal=CAL):
    ns = [n for n in sorted(points) if n in cal]
    if len(ns) < 2:
        return float("nan"), float("nan")
    b1, b0 = np.polyfit(x8(ns), [points[n] for n in ns], 1)
    return float(b0), float(-b1)


def slope_all(points, top=None):
    ns = [n for n in sorted(points) if top is None or n <= top]
    b1, _ = np.polyfit(x8(ns), [points[n] for n in ns], 1)
    return float(b1)


def boot_beta(T, cal=CAL, b=BOOT):
    """seeds resampled within world type (scripts/nc_span.py), the fit on the resampled cell means"""
    rng = np.random.default_rng(BOOT_SEED)
    worlds = sorted(T.world.unique())
    seeds = {w: sorted(T[T.world == w].seed.unique()) for w in worlds}
    piv = {(w, int(n), int(s)): v for w, n, s, v in T[["world", "n", "seed", "S_c"]].itertuples(index=False)}
    out = []
    for _ in range(b):
        draw = {w: rng.choice(seeds[w], len(seeds[w])) for w in worlds}
        pts = {}
        for n in cal:
            per = [np.mean([piv[(w, n, int(s))] for s in draw[w] if (w, n, int(s)) in piv] or [np.nan]) for w in worlds]
            if np.all(np.isfinite(per)):
                pts[n] = float(np.mean(per))
        if len(pts) >= 2:
            out.append(fit(pts)[1])
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def own_threshold():
    """mean score of the same model's response-threshold drones over the sizes it ran at (two world types weighted
    equally where both ran)"""
    src = {"Gemini 2.5 Flash-Lite": (NC / "span", "gemini-2.5-flash-lite"),
           "Gemini 3.1 Flash-Lite": (NC / "span", "gemini-3.1-flash-lite"),
           "gpt-oss 20B": (NC / "span", "or/openai/gpt-oss-20b"),
           A2.ARGON: (NC / "competent_centre/span", "or/google/gemini-4-argon"),
           "Gemini 3.6 Flash": (NC / "reviewer_checks/span", "or/google/gemini-3.6-flash")}
    out = {}
    for name, (root, mid) in src.items():
        s = A2.scores(root, mid, A2.THR)
        by_n = {}
        for (w, n, seed), v in s.items():
            by_n.setdefault(n, {}).setdefault(w, []).append(v)
        per_n = {n: float(np.mean([np.mean(v) for v in d.values()])) for n, d in by_n.items()}
        out[name] = {"sizes": sorted(per_n), "by_size": per_n, "level": float(np.mean(list(per_n.values()))),
                     "episodes": len(s)}
    return out


def nstar(S8, beta, T):
    lead = S8 - T
    if not (np.isfinite(lead) and np.isfinite(beta)):
        return float("nan"), "not computable"
    if lead <= 0:
        return 8.0, "below 8"
    if beta <= 0:
        return float("inf"), "never"
    return 8.0 * 2 ** (lead / beta), "in"


def main():
    res = {"models": {}, "note": "exploratory; stored data only"}
    thr = own_threshold()
    Sc, far, dup = {}, {}, {}
    for name in SEVEN + SHORT:
        T = cells(name)
        Sc[name], far[name], dup[name] = by_size(T, "S_c"), by_size(T.assign(far=T.far.fillna(0.0)), "far"), \
            by_size(T, "dup")
        S8, beta = fit(Sc[name])
        row = {"S_c": Sc[name], "far": far[name], "dup": dup[name], "S8_fit": S8, "beta": beta,
               "beta_ci": boot_beta(T) if name in SEVEN else None, "pred": {}, "err": {}}
        for n, v in Sc[name].items():
            if n > max(CAL):
                p = S8 - beta * float(x8(n))
                row["pred"][n], row["err"][n] = p, v - p
        # the present law on D, recomputed by A2 (best of three; cross-model comparators for four models)
        res["models"][name] = row
        if name in thr:
            t = thr[name]
            row["own_threshold"] = t
            row["nstar_own_threshold"] = nstar(S8, beta, t["level"])
    a2 = json.loads((ROOT / "experiments/review_r14/a2_results.json").read_text())
    for name in SEVEN:
        p = a2["part2"]["cross_model_fixed"][name]["present"] if "part2" in a2 else None
        if p:
            res["models"][name]["present_law_err"] = {int(k): v for k, v in p["err"].items()}

    # part 1 summaries
    def mae(names, top=128, key="err"):
        e = [abs(v) for m in names for n, v in res["models"][m].get(key, {}).items() if int(n) <= top]
        return float(np.mean(e)) if e else float("nan"), len(e)
    six = [m for m in SEVEN if m != "gpt-oss 20B"]
    res["mae"] = {"own_score_six_64_128": mae(six), "own_score_seven_64_128": mae(SEVEN),
                  "own_score_seven_all_larger": mae(SEVEN, top=10 ** 6),
                  "present_six_64_128": mae(six, key="present_law_err"),
                  "present_seven_64_128": mae(SEVEN, key="present_law_err"),
                  "present_seven_all_larger": mae(SEVEN, top=10 ** 6, key="present_law_err")}

    # part 3a: one within-model slope of S_c on the far share (and on far + dup), every size
    rows = [(m, n, Sc[m][n], far[m][n], dup[m].get(n, np.nan)) for m in SEVEN + SHORT for n in Sc[m]]
    C = pd.DataFrame(rows, columns=["model", "n", "S_c", "far", "dup"])
    C["x"] = x8(C.n)

    def fe_slope(df, xs):
        d = df.copy()
        for c in ["S_c"] + xs:
            d[c] = d[c] - d.groupby("model")[c].transform("mean")
        X = d[xs].to_numpy(float)
        coef, *_ = np.linalg.lstsq(X, d.S_c.to_numpy(float), rcond=None)
        r = d.S_c - X @ coef
        return [float(c) for c in coef], float(1 - (r ** 2).sum() / (d.S_c ** 2).sum())
    k_far, r2_far = fe_slope(C, ["far"])
    k_x, r2_x = fe_slope(C, ["x"])
    k_both, r2_both = fe_slope(C, ["far", "x"])
    Cd = C.dropna(subset=["dup"])
    k_fd, r2_fd = fe_slope(Cd, ["far", "dup"])
    res["within_model"] = {"rows": len(C), "kappa_far": k_far[0], "r2_far": r2_far, "slope_x_alone": k_x[0],
                           "r2_x": r2_x, "far_and_x": k_both, "r2_far_and_x": r2_both,
                           "far_and_dup": k_fd, "r2_far_and_dup": r2_fd, "rows_far_and_dup": len(Cd)}

    # part 3b: growth of 'far' per doubling against beta, across models
    tab = []
    for m in SEVEN + SHORT:
        top = 128
        tab.append({"model": m, "beta_8_32": res["models"][m]["beta"],
                    "beta_all": -slope_all(Sc[m], top), "far_growth_all": slope_all(far[m], top),
                    "far_growth_8_32": slope_all({n: v for n, v in far[m].items() if n <= 32}),
                    "far_at_largest": far[m][max(far[m])], "largest": max(far[m])})
    G = pd.DataFrame(tab)
    res["across_models"] = tab
    s7 = G[G.model.isin(SEVEN)]
    res["corr"] = {"seven_all_sizes": float(np.corrcoef(s7.far_growth_all, s7.beta_all)[0, 1]),
                   "nine_8_32": float(np.corrcoef(G.far_growth_8_32, G.beta_8_32)[0, 1]),
                   "seven_8_32": float(np.corrcoef(s7.far_growth_8_32, s7.beta_8_32)[0, 1])}

    # part 3c: leave one model out, beta from the far growth at 8 to 32 drones
    lomo = []
    for m in SEVEN:
        k = fe_slope(C[C.model != m], ["far"])[0][0]
        g = G[G.model == m].iloc[0]
        lomo.append({"model": m, "kappa_others": k, "beta_pred": -k * g.far_growth_8_32,
                     "beta_8_32": g.beta_8_32, "beta_all": g.beta_all})
    L = pd.DataFrame(lomo)
    res["lomo"] = lomo
    res["lomo_mae"] = {"vs_beta_all": float((L.beta_pred - L.beta_all).abs().mean()),
                       "fit_8_32_vs_beta_all": float((L.beta_8_32 - L.beta_all).abs().mean())}

    (OUT / "b1_results.json").write_text(json.dumps(res, indent=1, default=float))
    pd.DataFrame(tab).to_csv(OUT / "b1_across_models.csv", index=False)
    C.to_csv(OUT / "b1_cells.csv", index=False)

    # console summary (points)
    P = 100.0
    print("Part 1: the law on the coordinator's own rescues (fit 8-32)")
    for m in SEVEN:
        r = res["models"][m]
        e = ", ".join(f"{n}: {v * P:+.1f}" for n, v in sorted(r["err"].items(), key=lambda kv: int(kv[0])))
        pe = ", ".join(f"{n}: {v * P:+.1f}" for n, v in sorted(r.get("present_law_err", {}).items()))
        ci = r["beta_ci"]
        print(f"  {m:22s} S8 {r['S8_fit'] * P:5.1f}  beta {r['beta'] * P:4.1f} [{ci[0] * P:.1f}, {ci[1] * P:.1f}]  "
              f"errors {e}  | present law {pe}")
    for k, (v, nn) in res["mae"].items():
        print(f"  MAE {k}: {v * P:.2f} points over {nn}")
    print("Part 2: spans against the same model's response-threshold drones")
    for m in SEVEN:
        r = res["models"][m]
        if "own_threshold" in r:
            t = r["own_threshold"]
            ns_, kind = r["nstar_own_threshold"]
            print(f"  {m:22s} threshold drones {t['level'] * P:.1f}% (sizes {t['sizes']}, {t['episodes']} episodes)  "
                  f"N* {ns_:.1f} ({kind})")
    w = res["within_model"]
    print(f"Part 3a: S_c on far share, one slope: {w['kappa_far'] * 1:.3f} per unit (R2 {w['r2_far']:.2f}); "
          f"on log2 N alone {w['slope_x_alone'] * P:.1f} points per doubling (R2 {w['r2_x']:.2f}); both: far "
          f"{w['far_and_x'][0]:.3f}, x {w['far_and_x'][1] * P:.1f} (R2 {w['r2_far_and_x']:.2f}); far and dup "
          f"{w['far_and_dup'][0]:.3f}, {w['far_and_dup'][1]:.3f} (R2 {w['r2_far_and_dup']:.2f})")
    print("Part 3b:")
    print(G.assign(**{c: G[c] * P for c in ["beta_8_32", "beta_all", "far_growth_all", "far_growth_8_32",
                                             "far_at_largest"]}).round(1).to_string(index=False))
    print("  correlations:", {k: round(v, 2) for k, v in res["corr"].items()})
    print("Part 3c (leave one model out):")
    print(L.assign(beta_pred=L.beta_pred * P, beta_8_32=L.beta_8_32 * P, beta_all=L.beta_all * P).round(2)
          .to_string(index=False))
    print("  MAE of beta:", {k: round(v * P, 2) for k, v in res["lomo_mae"].items()})


if __name__ == "__main__":
    main()
