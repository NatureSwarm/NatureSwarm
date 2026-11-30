#!/usr/bin/env python3
"""Round 14, analysis A1: what the coordinator's replies looked like as teams grew.

Plan: paper_nmi/notes/round14/analysis_plan_r14.md (A1), committed before this script was written.
Stored data only (no model call, no network): the scale study's episodes,
experiments/nc/span/rescue/<model>/<world>-<N>/<design>/s<seed>.json, designs `hierarchy` (the coordinator) and
`threshold2-v2` (response-threshold drones); three smaller models, simple and complex world, 8 to 128 drones, seeds 0-2.

What is stored per coordinator episode (rescueenv/span.py, _SpanMission.coordinate / log_call / assign):
  result.span.calls   one row per coordinator call  [tick, agent, idle drones ordered, menu options, sites listed,
                      orders with no usable order (missing, unreadable or out of range), prompt characters]
  result.span.assign  one row per order  [tick, drone, call, kind, site, drones already tasked to the site, drones the
                      site can use (normal + 2 x trapped victims waiting, in truth), district of drone, of target]
  result.choices      one row per order  [tick, drone, reason, kind, source, flag]; for a coordinator the flag is
                      int(1 <= n <= len(menu)) with n = got.get(drone, len(menu)), so it is 0 only for an order that was
                      read but names no option (out of range) and 1 for a missing or unreadable order (which the code
                      turns into the last option, return to base). Hence per call:
                          out of range (ii)        = orders of the call with flag 0
                          missing / unreadable (i) = calls[5] - out of range
                          valid (iii)              = orders - calls[5]
  calls               one row per API call [i, tick, agent, prompt tokens, output tokens, finish reason, cached, s, budget]
  result.span.idle_ticks / alive_ticks   drone-steps on which a drone was still idle after the step's decisions
The raw reply text is not stored in the episode files, so a line that is absent and a line that is present but not
readable cannot be told apart: both are category (i). The finish reason of the call (API error, cut off by the reply
budget, completed) is stored and is reported.

  python3 experiments/review_r14/a1_orders.py
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
SPAN = ROOT / "experiments/nc/span/rescue"
OUT = paper_root() / "experiments/review_r14"
MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b"]
MLAB = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
        "or/openai/gpt-oss-20b": "gpt-oss 20B"}
WORLDS = ["simple", "complex"]
SIZES = [8, 16, 32, 64, 128]
SEEDS = [0, 1, 2]
COORD, THR = "hierarchy", "threshold2-v2"
TRUNC = ("MAX_TOKENS", "length")
BOOT, BOOT_SEED = 10000, 0


def x8(n):
    return np.log2(np.asarray(n, float) / 8.0)


def path(model, world, n, design, seed) -> Path:
    return SPAN / model.replace("/", "_") / f"{world}-{n}" / design / f"s{seed}.json"


# ----------------------------------------------------------------------------- data
def load():
    eps, calls = [], []
    for m in MODELS:
        for w in WORLDS:
            for n in SIZES:
                for s in SEEDS:
                    r = json.loads(path(m, w, n, COORD, s).read_text())
                    t = json.loads(path(m, w, n, THR, s).read_text())
                    res, sp = r["result"], r["result"]["span"]
                    A, ch = sp["assign"], res["choices"]
                    assert len(A) == len(ch) and all(a[0] == c[0] and a[1] == c[1] and a[3] == c[3] for a, c in zip(A, ch))
                    assert all(a[2] >= 0 for a in A), "an order without a coordinator call"
                    api = {(c[1], c[2]): c for c in r["calls"]}
                    oor_by = {}
                    for a, c in zip(A, ch):
                        if c[5] == 0:
                            assert a[3] == "return", "an out-of-range order that did not return the drone to base"
                            oor_by[a[2]] = oor_by.get(a[2], 0) + 1
                    per_call = {}
                    for a in A:
                        per_call[a[2]] = per_call.get(a[2], 0) + 1
                    tot = dict(orders=0, unusable=0, oor=0, miss_error=0, miss_cut=0, miss_done=0)
                    for i, (tick, agent, ready, menu, nsites, miss, chars) in enumerate(sp["calls"]):
                        assert per_call.get(i, 0) == ready, "orders of a call do not match its idle drones"
                        oor = oor_by.get(i, 0)
                        assert oor <= miss
                        fin = api[(tick, agent)][5] if (tick, agent) in api else None
                        kind = "error" if fin == "error" else "cut" if fin in TRUNC else "done"
                        tot["orders"] += ready
                        tot["unusable"] += miss
                        tot["oor"] += oor
                        tot[f"miss_{kind}"] += miss - oor
                        calls.append({"model": m, "world": w, "n": n, "seed": s, "tick": tick, "orders": ready,
                                      "menu_options": menu, "sites_listed": nsites, "unusable": miss,
                                      "missing_or_unreadable": miss - oor, "out_of_range": oor, "finish": fin,
                                      "prompt_tokens": api[(tick, agent)][3] if (tick, agent) in api else np.nan,
                                      "output_tokens": api[(tick, agent)][4] if (tick, agent) in api else np.nan})
                    assert tot["unusable"] == r["llm"]["order_failures"] == res["counts"]["unread_orders"]
                    site = [a for a in A if a[3] == "site"]
                    kinds = {k: sum(1 for a in A if a[3] == k) for k in ("search", "site", "relay", "return")}
                    assert sum(kinds.values()) == len(A)
                    eps.append({
                        "model": m, "world": w, "n": n, "seed": s,
                        "coord_score": float(res["score"]), "thr_score": float(t["result"]["score"]),
                        "diff": float(res["score"]) - float(t["result"]["score"]),
                        "calls": len(sp["calls"]), "orders": tot["orders"], "unusable": tot["unusable"],
                        "missing_or_unreadable": tot["unusable"] - tot["oor"], "out_of_range": tot["oor"],
                        "valid": tot["orders"] - tot["unusable"],
                        "missing_api_error": tot["miss_error"], "missing_cut_off": tot["miss_cut"],
                        "missing_completed_reply": tot["miss_done"],
                        "site_orders": len(site),
                        "site_enough": sum(1 for a in site if a[5] >= a[6] > 0),       # as many drones as it can use
                        "site_none_waiting": sum(1 for a in site if a[6] == 0),        # no victim waiting there
                        "orders_search": kinds["search"], "orders_relay": kinds["relay"],
                        "orders_return_valid": kinds["return"] - tot["unusable"],
                        "idle_ticks": int(sp["idle_ticks"]), "alive_ticks": int(sp["alive_ticks"]),
                        "thr_calls": int(t["llm"]["calls"]), "thr_parse_failures": int(t["llm"]["parse_failures"]),
                        "coord_calls_cut_off": sum(1 for c in r["calls"] if c[2] < 0 and c[5] in TRUNC),
                        "coord_calls_error": sum(1 for c in r["calls"] if c[2] < 0 and c[5] == "error")})
    E = pd.DataFrame(eps)
    E["usable_share"] = E.valid / E.orders
    return E, pd.DataFrame(calls)


# ----------------------------------------------------------------------------- tables
def rates(g: pd.DataFrame) -> dict:
    o, so = g.orders.sum(), g.site_orders.sum()
    idle_steps = o + g.idle_ticks.sum()            # drone-steps on which a drone was idle when decisions were due
    return {
        "episodes": len(g), "orders": int(o),
        "missing_or_unreadable": int(g.missing_or_unreadable.sum()), "out_of_range": int(g.out_of_range.sum()),
        "share_missing_or_unreadable": g.missing_or_unreadable.sum() / o, "share_out_of_range": g.out_of_range.sum() / o,
        "share_valid": g.valid.sum() / o, "share_unusable": g.unusable.sum() / o,
        "max_episode_share_unusable": float((g.unusable / g.orders).max()),
        "episodes_with_unusable": int((g.unusable > 0).sum()),
        "site_orders": int(so),
        "site_share_enough": g.site_enough.sum() / so, "site_share_none_waiting": g.site_none_waiting.sum() / so,
        "site_share_enough_or_none": (g.site_enough.sum() + g.site_none_waiting.sum()) / so,
        "idle_drone_steps": int(idle_steps),
        "idle_steps_unusable_order": g.unusable.sum() / idle_steps,
        "idle_steps_no_order_issued": g.idle_ticks.sum() / idle_steps,
        "idle_steps_without_usable_order": (g.unusable.sum() + g.idle_ticks.sum()) / idle_steps,
        "idle_share_of_alive_steps": g.idle_ticks.sum() / g.alive_ticks.sum(),
        "coord_rescued": g.coord_score.mean(), "thr_rescued": g.thr_score.mean(), "diff": g["diff"].mean(),
        "thr_parse_failure_share": g.thr_parse_failures.sum() / g.thr_calls.sum()}


def by_model_size(E: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in MODELS + ["all three"]:
        for n in SIZES:
            g = E[(E.n == n)] if m == "all three" else E[(E.model == m) & (E.n == n)]
            rows.append({"model": MLAB.get(m, m), "n": n, **rates(g)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- loss per doubling
def series_slopes(E: pd.DataFrame) -> pd.DataFrame:
    """As scripts/nc_span.py series_slopes: per series (world, model, seed) the least-squares slope of the paired
    difference on log2(N/8)."""
    out = []
    for (w, m, s), g in E.groupby(["world", "model", "seed"]):
        g = g.sort_values("n")
        assert list(g.n) == SIZES
        out.append({"world": w, "model": m, "seed": s, "value": float(np.polyfit(x8(g.n), g["diff"], 1)[0])})
    return pd.DataFrame(out)


def cluster_boot(d: pd.DataFrame, B=BOOT, seed=BOOT_SEED) -> tuple:
    """scripts/nc_span.py boot: seeds resampled with replacement within each world type, models fixed."""
    worlds = sorted(d.world.unique())
    seeds = {w: sorted(d.loc[d.world == w, "seed"].unique()) for w in worlds}
    models = sorted(d.model.unique())
    v = d["value"].to_numpy(float)
    idx = {(w, s, m): np.flatnonzero(((d.world == w) & (d.seed == s) & (d.model == m)).to_numpy())
           for w in worlds for s in seeds[w] for m in models}
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        parts = []
        for w in worlds:
            for s in rng.choice(seeds[w], len(seeds[w])):
                for m in models:
                    parts.append(idx[(w, s, m)])
        out[b] = v[np.concatenate(parts)].mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def cell_slope(E: pd.DataFrame, keep: pd.Series) -> dict:
    """Loss per doubling from the kept episodes: per (model, world) the mean paired difference of the kept episodes at
    each size, its least-squares slope on log2(N/8), then the mean of the six slopes. With every episode kept this
    equals the mean of the 18 series slopes (the slope is linear in the differences)."""
    K = E[keep]
    slopes, per_model = [], {}
    for (m, w), g in K.groupby(["model", "world"]):
        c = g.groupby("n")["diff"].mean()
        assert list(c.index) == SIZES, "a size lost all its episodes"
        b = float(np.polyfit(x8(c.index), c.values, 1)[0])
        slopes.append(b)
        per_model.setdefault(m, []).append(b)
    return {"slope": float(np.mean(slopes)), "episodes": int(keep.sum()),
            "by_model": {MLAB[m]: float(np.mean(v)) for m, v in per_model.items()}}


def pooled_slope(E: pd.DataFrame, keep: pd.Series) -> float:
    """Least-squares slope of the kept episodes' paired differences on log2(N/8) with one intercept per (model, world).
    It needs no complete cells; with every episode kept it equals the mean of the 18 series slopes."""
    return fe_regress(E[keep], ["model", "world"], [])["slope_per_doubling"]


def better_half(E: pd.DataFrame, cell: list) -> pd.Series:
    """Episodes whose share of usable orders is at or above the median of their cell (ties are kept)."""
    med = E.groupby(cell).usable_share.transform("median")
    return E.usable_share >= med


def top_k(E: pd.DataFrame, cell: list, k: int) -> pd.Series:
    """The k episodes of each cell with the highest share of usable orders (ties by the lower seed, then world)."""
    keep = pd.Series(False, index=E.index)
    for _, g in E.groupby(cell):
        o = g.sort_values(["usable_share", "seed", "world"], ascending=[False, True, True])
        keep[o.index[:k]] = True
    return keep


def fe_regress(D: pd.DataFrame, fe: list, covars: list) -> dict:
    """Least squares of the paired difference on log2(N/8) and the covariates with one intercept per level of fe."""
    lev = D[fe].astype(str).agg("|".join, axis=1)
    X = [x8(D.n)] + [D[c].to_numpy(float) for c in covars]
    X += [(lev == u).to_numpy(float) for u in sorted(lev.unique())]
    X = np.column_stack(X)
    y = D["diff"].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    dof = len(y) - np.linalg.matrix_rank(X)
    cov = (res @ res / dof) * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    out = {"slope_per_doubling": float(beta[0]), "slope_se": float(se[0]), "rows": len(y), "dof": int(dof)}
    for j, c in enumerate(covars):
        out[f"coef_{c}"] = float(beta[1 + j])
        out[f"se_{c}"] = float(se[1 + j])
    return out


def tests(E: pd.DataFrame) -> dict:
    S = series_slopes(E)
    lo, hi = cluster_boot(S)
    T = {"i_reported": {"slope": float(S.value.mean()), "ci": [lo, hi], "series": len(S),
                        "series_negative": int((S.value < 0).sum()),
                        "by_model": {MLAB[m]: float(S[S.model == m].value.mean()) for m in MODELS}}}
    allk = pd.Series(True, index=E.index)
    base = cell_slope(E, allk)
    assert abs(base["slope"] - T["i_reported"]["slope"]) < 1e-12
    variants = {
        "ii_primary_at_or_above_cell_median": better_half(E, ["model", "world", "n"]),      # cell: model, world, size
        "ii_sens_best_episode_of_cell": top_k(E, ["model", "world", "n"], 1),
        "ii_sens_best_three_of_six": top_k(E, ["model", "n"], 3),                          # cell: model, size
        "ii_sens_no_unusable_order": E.unusable == 0}
    assert abs(pooled_slope(E, allk) - base["slope"]) < 1e-9
    for k, keep in variants.items():
        try:
            r = cell_slope(E, keep)
        except AssertionError as e:                      # a (model, world, size) left without an episode
            r = {"slope": None, "episodes": int(keep.sum()), "note": str(e), "by_model": {}}
        r["pooled_slope"] = pooled_slope(E, keep)
        r["pooled_by_model"] = {MLAB[m]: pooled_slope(E, keep & (E.model == m)) for m in MODELS}
        use = r["slope"] if r["slope"] is not None else r["pooled_slope"]
        r["estimator_for_verdict"] = "mean of six cell-mean slopes" if r["slope"] is not None else "pooled least squares"
        r["loss_minus_reported_points"] = 100 * (base["slope"] - use)       # positive: a larger loss per doubling
        r["share_of_decline_removed"] = 1 - use / base["slope"]
        T[k] = r
    # (iii) regression across cells (model, world, size; mean over seeds) and across episodes
    E = E.assign(unusable_share=1 - E.usable_share)
    C = E.groupby(["model", "world", "n"], as_index=False).agg(diff=("diff", "mean"), orders=("orders", "sum"),
                                                              unusable=("unusable", "sum"))
    C["unusable_share"] = C.unusable / C.orders
    reg = {}
    for name, D, fe in (("cells", C, ["model", "world"]), ("episodes", E, ["model", "world", "seed"])):
        a = fe_regress(D, fe, [])
        b = fe_regress(D, fe, ["unusable_share"])
        reg[name] = {"without_covariate": a, "with_unusable_share": b,
                     "share_of_decline_explained": 1 - b["slope_per_doubling"] / a["slope_per_doubling"],
                     "sd_unusable_share": float(D.unusable_share.std()), "max_unusable_share": float(D.unusable_share.max())}
    # the same without fixed effects for the model (the model then no longer absorbs gpt-oss 20B's level)
    a = fe_regress(C.assign(one="1"), ["one"], [])
    b = fe_regress(C.assign(one="1"), ["one"], ["unusable_share"])
    reg["cells_no_fixed_effects"] = {"without_covariate": a, "with_unusable_share": b,
                                     "share_of_decline_explained": 1 - b["slope_per_doubling"] / a["slope_per_doubling"]}
    T["iii_regression"] = reg
    return T


# ----------------------------------------------------------------------------- output
def pct(x, d=2):
    return f"{100 * x:.{d}f}"


def summary(E, CL, BM, T) -> str:
    g128 = BM[BM.n == 128].set_index("model")
    worst128 = float(g128.share_unusable.drop("all three").max())
    rare = worst128 < 0.05
    ii = T["ii_primary_at_or_above_cell_median"]
    within2 = abs(ii["loss_minus_reported_points"]) <= 2.0
    worst_ep128 = float((E[E.n == 128].unusable / E[E.n == 128].orders).max())
    sens = [T[k]["loss_minus_reported_points"] for k in T if k.startswith("ii_sens")]
    expl = [T["iii_regression"][k]["share_of_decline_explained"] for k in ("cells", "episodes", "cells_no_fixed_effects")]
    expl_ii = [T[k]["share_of_decline_removed"] for k in T if k.startswith("ii_")]
    third = max(expl + expl_ii) > 1 / 3
    tot = rates(E)
    bad = CL[CL.unusable > 0]
    L = ["# A1. What the coordinator's replies looked like as teams grew", "",
         "Script: `experiments/review_r14/a1_orders.py` (stored data only; rerun from the repository root). "
         "Machine-readable: `a1_by_model_size.csv`, `a1_episodes.csv`, `a1_calls_with_unusable_orders.csv`, "
         "`a1_results.json`.", "",
         "## Data", "",
         "The scale study: `experiments/nc/span/rescue`, designs `hierarchy` (coordinator) and `threshold2-v2` "
         "(response-threshold drones), Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite and gpt-oss 20B, simple and complex "
         f"world, 8 to 128 drones, seeds 0 to 2: {len(E)} coordinator episodes, {len(CL)} coordinator calls, "
         f"{tot['orders']:,} order lines (one per idle drone per call).", "",
         "Per-order records are stored (`result.span.calls`, `result.span.assign`, `result.choices`), so the rates below "
         "are counts, not estimates. The raw reply text is not stored with the episodes. A line that is absent and a "
         "line that is present but unreadable therefore cannot be separated (both are category i); a line that was read "
         "but names no option on the list (category ii) can, because the code logs it with a different flag. The finish "
         "reason of each call is stored.", "",
         "## Headline", "",
         f"- Unusable orders (i + ii) were {pct(tot['share_unusable'])}% of all order lines "
         f"({int(E.unusable.sum())} of {tot['orders']:,}): {int(E.missing_or_unreadable.sum())} missing or unreadable, "
         f"{int(E.out_of_range.sum())} readable but naming no option. They sat in {len(bad)} of {len(CL)} calls and "
         f"{int((E.unusable > 0).sum())} of {len(E)} episodes.",
         f"- At 128 drones: " + "; ".join(f"{m} {pct(g128.loc[m, 'share_unusable'])}%" for m in g128.index)
         + f". The highest single episode at any size: {pct(float((E.unusable / E.orders).max()))}%.",
         f"- Of the {int(E.missing_or_unreadable.sum())} missing or unreadable orders, "
         f"{int(E.missing_api_error.sum())} came from calls that ended in an API error (the whole reply lost), "
         f"{int(E.missing_cut_off.sum())} from replies cut off by the reply budget and "
         f"{int(E.missing_completed_reply.sum())} from completed replies that left drones out.",
         f"- Loss per doubling against response-threshold drones: (i) as reported "
         f"{pct(-T['i_reported']['slope'], 1)} points [{pct(-T['i_reported']['ci'][1], 1)}, "
         f"{pct(-T['i_reported']['ci'][0], 1)}], {T['i_reported']['series_negative']} of {T['i_reported']['series']} "
         f"series negative; (ii) on the better half of each cell {pct(-ii['slope'], 1)} points "
         f"({ii['loss_minus_reported_points']:+.2f} points relative to (i), that is, a slightly larger loss; "
         f"{ii['episodes']} of {len(E)} episodes kept); "
         f"(iii) with the share of unusable orders as a covariate across cells "
         f"{pct(-T['iii_regression']['cells']['with_unusable_share']['slope_per_doubling'], 1)} points "
         f"(share of the decline explained {pct(T['iii_regression']['cells']['share_of_decline_explained'], 1)}%).", "",
         "## Rates by model and team size", "",
         "Pooled over the six episodes of a model and size (two worlds, three seeds). Shares of order lines: (i) missing or "
         "unreadable, (ii) readable but naming no option on the list, (iii) valid. Site orders: share sent to a site "
         "that already had as many drones heading there or working there as it could use (the code's 'duplicate': "
         "already >= need > 0, need = open-ground victims + 2 x trapped victims waiting, in truth, orders of the same "
         "reply counted), and share sent to a site where no victim was waiting any more ('stale': need = 0). Idle "
         "drone-steps: steps on which a drone was idle when decisions were due (order lines plus the steps on which an "
         "idle drone received no order because the coordinator decides at every other step); the share left without a "
         "usable order is split into 'no order issued' and 'unusable order'. A drone with an unusable order is sent "
         "back to base, so it is not idle afterwards.", "",
         "| model | drones | order lines | (i) missing or unreadable % | (ii) no such option % | (iii) valid % | "
         "highest episode, unusable % | site orders | to a site with enough drones % | to a site with no victim waiting % | "
         "idle drone-steps | without a usable order %: no order issued | unusable order | total | idle share of all "
         "drone-steps % | coordinator rescued % | threshold drones rescued % |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in BM.iterrows():
        L.append(f"| {r.model} | {r.n} | {r.orders:,} | {pct(r.share_missing_or_unreadable)} | "
                 f"{pct(r.share_out_of_range)} | {pct(r.share_valid)} | {pct(r.max_episode_share_unusable)} | "
                 f"{r.site_orders:,} | {pct(r.site_share_enough, 1)} | {pct(r.site_share_none_waiting, 1)} | "
                 f"{r.idle_drone_steps:,} | {pct(r.idle_steps_no_order_issued, 1)} | {pct(r.idle_steps_unusable_order)} | "
                 f"{pct(r.idle_steps_without_usable_order, 1)} | {pct(r.idle_share_of_alive_steps, 1)} | "
                 f"{pct(r.coord_rescued, 1)} | {pct(r.thr_rescued, 1)} |")
    L += ["",
          "For comparison, unreadable decisions of the response-threshold drones (which also take the last option, "
          "return to base): "
          + "; ".join(f"{MLAB[m]} {int(E[E.model == m].thr_parse_failures.sum())} of {int(E[E.model == m].thr_calls.sum()):,} calls "
                      f"({pct(E[E.model == m].thr_parse_failures.sum() / E[E.model == m].thr_calls.sum())}%)" for m in MODELS)
          + ".", "",
          "## Every call with an unusable order", "",
          "| model | world | drones | seed | time step | idle drones ordered | unusable | of which no such option | "
          "finish reason | output tokens |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in bad.sort_values(["model", "n", "world", "seed", "tick"]).iterrows():
        L.append(f"| {MLAB[r.model]} | {r.world} | {r.n} | {r.seed} | {r.tick} | {r.orders} | {r.unusable} | "
                 f"{r.out_of_range} | {r.finish} | {int(r.output_tokens)} |")
    L += ["", "## Test: loss per doubling against response-threshold drones", "",
          "(i) is the manuscript's estimate: the mean over the 18 series (model, world, seed) of the least-squares slope "
          "of coordinator minus response-threshold drones on log2(N/8), with the cluster-bootstrap interval of "
          "scripts/nc_span.py (seeds resampled within world type, models fixed, 10,000 resamples, seed 0). "
          "(ii) keeps, in each cell (model, world, size; three episodes), the episodes whose share of usable orders is at "
          "or above the cell's median; because most cells have no unusable order at all, ties at 100% are all kept, so "
          "this drops exactly the episodes that had more unusable orders than the median episode of their cell. The "
          "slope is then the mean over the six (model, world) pairs of the slope of the kept episodes' mean difference. "
          "Three stricter or differently defined subsets are given as sensitivity checks; the strictest (no unusable "
          "order at all) leaves one cell empty (all three of gpt-oss 20B's simple-world episodes with 128 drones had two "
          "or three unusable orders), so for it only the pooled least-squares slope with one intercept per model and "
          "world exists. That estimator is shown for every row; with all episodes it equals (i). The plan did not say "
          "how to split a cell of three episodes; the rule was written into the script before the slopes were "
          "computed. 'Share of the decline removed' is one minus the ratio of the subset's slope to (i); a negative "
          "value means that the decline is steeper without the dropped episodes.", "",
          "| estimate | episodes used | loss per doubling (points) | the same by pooled least squares | loss minus the "
          "loss in (i) (points) | share of the decline removed | "
          + " | ".join(MLAB[m] for m in MODELS) + " |", "|---|---|---|---|---|---|---|---|---|",
          f"| (i) as reported | {len(E)} | {pct(-T['i_reported']['slope'], 2)} "
          f"[{pct(-T['i_reported']['ci'][1], 1)}, {pct(-T['i_reported']['ci'][0], 1)}] | "
          f"{pct(-T['i_reported']['slope'], 2)} | - | - | "
          + " | ".join(pct(-T['i_reported']['by_model'][MLAB[m]], 2) for m in MODELS) + " |"]
    names = {"ii_primary_at_or_above_cell_median": "(ii) at or above the cell median of usable orders (primary)",
             "ii_sens_best_episode_of_cell": "(ii) sensitivity: the single best episode of each cell",
             "ii_sens_best_three_of_six": "(ii) sensitivity: best three of six, cell = model and size",
             "ii_sens_no_unusable_order": "(ii) sensitivity: only episodes without any unusable order"}
    for k, nm in names.items():
        r = T[k]
        first = pct(-r["slope"], 2) if r.get("slope") is not None else "no episode left in one cell"
        bm = r["by_model"] if r.get("slope") is not None else r["pooled_by_model"]
        L.append(f"| {nm} | {r['episodes']} | {first} | {pct(-r['pooled_slope'], 2)} | "
                 f"{r['loss_minus_reported_points']:+.2f} | {pct(r['share_of_decline_removed'], 1)}% | "
                 + " | ".join(pct(-bm[MLAB[m]], 2) for m in MODELS) + " |")
    R = T["iii_regression"]
    L += ["", "(iii) Least squares of the paired difference on log2(N/8), with and without the share of unusable "
          "orders as a covariate. 'Explained' is one minus the ratio of the two slopes on log2(N/8).", "",
          "| units | fixed effects | rows | slope per doubling without the covariate (points, SE) | with the covariate "
          "(points, SE) | coefficient of the unusable share (points per 1% of orders, SE) | share of the decline "
          "explained | largest unusable share in a row |", "|---|---|---|---|---|---|---|---|"]
    for k, lab, fe in (("cells", "cells (model, world, size)", "model x world"),
                       ("episodes", "episodes", "series (model, world, seed)"),
                       ("cells_no_fixed_effects", "cells (model, world, size)", "none")):
        a, b = R[k]["without_covariate"], R[k]["with_unusable_share"]
        mx = R[k].get("max_unusable_share", R["cells"]["max_unusable_share"])
        L.append(f"| {lab} | {fe} | {a['rows']} | {100 * a['slope_per_doubling']:+.2f} ({100 * a['slope_se']:.2f}) | "
                 f"{100 * b['slope_per_doubling']:+.2f} ({100 * b['slope_se']:.2f}) | "
                 f"{b['coef_unusable_share']:+.2f} ({b['se_unusable_share']:.2f}) | "
                 f"{pct(R[k]['share_of_decline_explained'], 1)}% | {pct(mx)}% |")
    L += ["", "## Verdict against the plan's criterion", "",
          f"- Unusable orders under 5% at 128 drones: **{'yes' if rare else 'no'}** (highest model "
          f"{pct(worst128)}%, all three {pct(g128.loc['all three', 'share_unusable'])}%, highest single 128-drone "
          f"episode {pct(worst_ep128)}%).",
          f"- Loss per doubling in (ii) within 2 points of (i): **{'yes' if within2 else 'no'}** "
          f"(primary {ii['loss_minus_reported_points']:+.2f} points; sensitivity checks "
          f"{min(sens):+.2f} to {max(sens):+.2f} points).",
          f"- Unusable orders explain more than a third of the decline: **{'yes' if third else 'no'}** (largest "
          f"share of the decline removed in (ii) and its sensitivity checks {pct(max(expl_ii), 1)}%, that is, none: the "
          f"loss per doubling is larger, not smaller, without the episodes that had more unusable orders; largest share "
          f"explained in the regressions of (iii) {pct(max(expl), 1)}%).",
          ""]
    if (rare or within2) and not third:
        L.append("**The wording stands, and the rates are to be reported.** The decline with team size is not a "
                 "formatting failure: at every size and for every model at least "
                 f"{pct(float(BM.share_valid.min()), 1)}% of the order lines were valid.")
    else:
        L.append("**The wording must change:** the Results must say how much of the decline unusable orders explain.")
    dup = E.assign(d=E.site_enough / E.site_orders).groupby(["model", "n"]).d.mean()
    pooled = {m: BM[BM.model == MLAB[m]].set_index("n").site_share_enough for m in MODELS}
    allm = BM[BM.model == "all three"].set_index("n").site_share_enough

    def rng_(v):
        return f"{pct(min(v), 1)}% to {pct(max(v), 1)}%"
    L += ["", "## Notes for the manuscript", "",
          "- The main text says duplicate orders 'made up 28% to 35% of the site orders of Gemini 2.5 Flash-Lite's "
          "coordinator at every team size'. The stored episodes give that range when the share is computed in each "
          "episode and then averaged over the six episodes of a size ("
          + ", ".join(f"{n} drones {pct(dup[(MODELS[0], n)], 1)}%" for n in SIZES)
          + f"); pooled over the site orders of a size it is {rng_(pooled[MODELS[0]].values)}. No contradiction.",
          "- That sentence concludes that duplicates 'probably cannot by themselves explain a decline that grew with "
          "the team'. This holds for Gemini 2.5 Flash-Lite and gpt-oss 20B (mean of episodes "
          f"{rng_([dup[(MODELS[2], n)] for n in SIZES])}, no trend), but not for Gemini 3.1 Flash-Lite, whose "
          "coordinator sent a growing share of its site orders to sites that already had enough drones: "
          + ", ".join(f"{n} drones {pct(dup[(MODELS[1], n)], 1)}%" for n in SIZES)
          + f" (pooled over the three models {pct(allm[8], 1)}% with 8 drones and {pct(allm[128], 1)}% with 128). "
          "The sentence names one model only; the other two are in the table above.",
          "- gpt-oss 20B is the model with most unusable orders, and its coordinator also declined fastest; "
          f"{int((bad.finish == 'error').sum())} of its calls ended in an API error "
          f"({int(E.missing_api_error.sum())} orders) and {int(bad.finish.isin(TRUNC).sum())} were cut off by the reply "
          f"budget ({int(E.missing_cut_off.sum())} orders). Its loss per doubling does not shrink when the episodes "
          "with more unusable orders are left out (table above).",
          "- The share of idle drone-steps without a usable order is almost entirely the coordinator's pace (it decides "
          "at every other step): no order was issued on "
          f"{pct(float(BM.idle_steps_no_order_issued.min()), 1)}% to {pct(float(BM.idle_steps_no_order_issued.max()), 1)}% "
          "of idle drone-steps over all models and sizes, with no trend in team size (pooled over the three models "
          + ", ".join(f"{n}: {pct(float(BM[(BM.model == 'all three') & (BM.n == n)].idle_steps_no_order_issued.iloc[0]), 1)}%"
                      for n in SIZES)
          + f"); unusable orders add at most {pct(float(BM.idle_steps_unusable_order.max()))}% of idle drone-steps in "
          "any model and size.",
          "", "## What could not be computed", "",
          "- Whether a category (i) order was absent from the reply or present in a form the parser could not read: the "
          "reply text is not stored with the episodes (only in the call cache, which this analysis did not replay).",
          "- Whether a valid order was the one the model meant (for example a number read from a malformed line): the "
          "same limit. The stored flags say only that the line was read and named an option on the list."]
    return "\n".join(L) + "\n"


def main():
    E, CL = load()
    BM = by_model_size(E)
    T = tests(E)
    E.assign(model=E.model.map(MLAB)).to_csv(OUT / "a1_episodes.csv", index=False)
    BM.to_csv(OUT / "a1_by_model_size.csv", index=False)
    CL[CL.unusable > 0].assign(model=lambda d: d.model.map(MLAB)).to_csv(OUT / "a1_calls_with_unusable_orders.csv",
                                                                         index=False)
    res = {"episodes": len(E), "coordinator_calls": len(CL), "all": rates(E), "tests": T,
           "by_model_size": json.loads(BM.to_json(orient="records"))}
    (OUT / "a1_results.json").write_text(json.dumps(res, indent=1))
    md = summary(E, CL, BM, T)
    (OUT / "a1_summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
