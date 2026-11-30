#!/usr/bin/env python3
"""Round 14, analysis A2: the span-of-control law against one fixed comparator.

Plan: paper_nmi/notes/round14/analysis_plan_r14.md (A2), committed before this script was written.
Stored data only (no model call, no network).

The manuscript's law: D(N) = D_8 - beta log2(N/8), N* = 8 * 2^(D_8/beta), fitted by least squares on the D(N) points
of 8, 16 and 32 drones (scripts/nc_span_theory_run.py law_fit; scripts/nc_laws.py points: D(N) is the mean over seeds
within each world type, then the mean of the two world types). Its comparator is the best of three decentralized
designs in each cell (world, N, seed): bee, roost-v1 (NatureSwarm with whole-network relay) and threshold2-v2
(response-threshold drones), run by the same model for the three smaller models (scripts/nc_planner_tool.py curves,
rule 'best').

Part 1 (the plan): the same fit with the comparator fixed to response-threshold drones run by the same model, for every
model that has such runs at 8, 16 and 32 drones: Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite and gpt-oss 20B
(experiments/nc/span/rescue). Reported beside the best-of-three values, which this script recomputes from the episodes
and checks against the stored law table (experiments/nc/laws/span_cells.csv).

Part 2 (nearest recoverable, labelled as such): the other models of the law have no same-model response-threshold runs
at 8 to 32 drones. Stored: Gemini 4 Argon's threshold drones at 32 and 128 drones (seeds 0-1,
experiments/nc/competent_centre) and Gemini 3.6 Flash's at 8 drones (seeds 0-2) and at 128 drones in the simple world
(seed 0; experiments/nc/reviewer_checks). (a) The observed same-model differences at those sizes (no fit possible).
(b) The law refitted for all nine models against a fixed comparator that is not the same model: response-threshold
drones run by the model(s) whose designs the manuscript already uses as that model's comparator (Gemini 2.5 Flash-Lite
for Argon; the mean of the three smaller models for the others). This removes the best-of-several selection but not the
cross-model comparison.

  python3 experiments/review_r14/a2_fixed_comparator.py
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
NC = ROOT / "experiments/nc"
OUT = paper_root() / "experiments/review_r14"
CELLS = NC / "laws/span_cells.csv"
CHEAP = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b"]
MLAB = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
        "or/openai/gpt-oss-20b": "gpt-oss 20B"}
ARGON = "Gemini 4 Argon"
RAW, THR, MOS, BEE = "hierarchy", "threshold2-v2", "roost-v1", "bee"
BEST3 = [BEE, MOS, THR]
DLAB = {BEE: "bee", MOS: "NatureSwarm, whole-network relay", THR: "response-threshold drones"}
WORLDS = ["simple", "complex"]
CAL = (8, 16, 32)
BOOT, BOOT_SEED = 10000, 0
# the law's series in the stored table (scripts/nature_v49_fig4.py data(): Argon's is the 'frontier comparator' series)
SERIES = {"Gemini 2.5 Flash-Lite": "Gemini 2.5 Flash-Lite | raw-report coordinator",
          "Gemini 3.1 Flash-Lite": "Gemini 3.1 Flash-Lite | raw-report coordinator",
          "gpt-oss 20B": "gpt-oss 20B | raw-report coordinator",
          ARGON: "Gemini 4 Argon | raw-report coordinator | frontier comparator",
          "Gemini 3.6 Flash": "Gemini 3.6 Flash | raw-report coordinator",
          "Gemini 2.5 Flash": "Gemini 2.5 Flash | raw-report coordinator",
          "Llama 4 Maverick": "Llama 4 Maverick | raw-report coordinator",
          "Mistral Medium 3.1": "Mistral Medium 3.1 | raw-report coordinator",
          "gpt-oss 120B": "gpt-oss 120B | raw-report coordinator"}
SEVEN = ["Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B", ARGON, "Gemini 3.6 Flash", "Gemini 2.5 Flash",
         "Llama 4 Maverick"]


def x8(n):
    return np.log2(np.asarray(n, float) / 8.0)


def scores(root: Path, model: str, design: str) -> dict:
    """{(world, N, seed): fraction rescued} of one design and model in a span-format episode store."""
    out = {}
    for f in sorted((root / "rescue" / model.replace("/", "_")).glob(f"*/{design}/s*.json")):
        r = json.loads(f.read_text())
        assert r["design"] == design and r["model"].replace("/", "_") == model.replace("/", "_")
        out[(r["world"], int(r["n"]), int(r["seed"]))] = float(r["result"]["score"])
    return out


# ----------------------------------------------------------------------------- the law
def d_points(cur: dict, seeds: dict = None) -> tuple:
    """(sizes, D): D(N) = mean over world types of the mean over seeds of coordinator minus comparator; a size counts
    when every world type has it (scripts/nc_laws.py points; scripts/nc_planner_tool.py bp_stat for a drawn seed list)."""
    worlds = sorted({w for w, _, _ in cur})
    ns, D = [], []
    for n in sorted({n for _, n, _ in cur}):
        per = []
        for w in worlds:
            ss = seeds[w] if seeds else sorted({s for ww, nn, s in cur if ww == w and nn == n})
            v = [cur[(w, n, s)][0] - cur[(w, n, s)][1] for s in ss if (w, n, s) in cur]
            if not v or (seeds and len(v) != len(ss)):
                per = None
                break
            per.append(np.mean(v))
        if per and len(per) == len(worlds):
            ns.append(n)
            D.append(float(np.mean(per)))
    return ns, D


def law_fit(ns, D, cal=CAL) -> tuple:
    pts = [(float(x8(n)), d) for n, d in zip(ns, D) if n in cal]
    if len(pts) < 2:
        return float("nan"), float("nan")
    b1, b0 = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
    return float(b0), float(-b1)


def law_nstar(D8, beta) -> tuple:
    if not (np.isfinite(D8) and np.isfinite(beta)):
        return float("nan"), "not fitted"
    if D8 <= 0:
        return 8.0, "below 8"
    if beta <= 0:
        return float("inf"), "never"
    return 8.0 * 2 ** (D8 / beta), "in"


def crossing(ns, D) -> tuple:
    """Observed crossing (scripts/nc_planner_tool.py crossing): the size from which D stays below 0, interpolated on
    log2 N."""
    if D[-1] >= 0:
        return float("inf"), f"beyond {ns[-1]}"
    ok = [i for i in range(len(ns)) if D[i] >= 0]
    if not ok:
        return float(ns[0]), f"below {ns[0]}"
    i = max(ok)
    x0, x1, y0, y1 = math.log2(ns[i]), math.log2(ns[i + 1]), D[i], D[i + 1]
    return 2 ** (x0 + (x1 - x0) * y0 / (y0 - y1)), "in"


def fit_row(cur: dict, seeds: dict = None) -> dict:
    ns, D = d_points(cur, seeds)
    cal = [n for n in ns if n in CAL]
    D8, beta = law_fit(ns, D)
    nstar, kind = law_nstar(D8, beta)
    obs_x, obs_kind = crossing(ns, D)
    row = {"sizes": ns, "D": D, "calibration_sizes": cal, "D8": D8, "beta": beta, "nstar": nstar, "nstar_kind": kind,
           "observed_crossing": obs_x, "observed_crossing_kind": obs_kind, "pred": {}, "err": {}}
    for n, d in zip(ns, D):
        if n > max(CAL) and np.isfinite(D8):
            p = D8 - beta * float(x8(n))
            row["pred"][n] = p
            row["err"][n] = d - p                       # observed minus predicted
    e = [abs(row["err"][n]) for n in (64, 128) if n in row["err"]]
    row["mae_64_128"] = float(np.mean(e)) if e else float("nan")
    ea = [abs(v) for v in row["err"].values()]
    row["mae_all_larger"] = float(np.mean(ea)) if ea else float("nan")
    return row


# ----------------------------------------------------------------------------- part 1
def part1() -> dict:
    stored = pd.read_csv(CELLS)
    out, curves = {}, {}
    for m in CHEAP:
        S = {d: scores(NC / "span", m, d) for d in [RAW] + BEST3}
        keys = sorted(S[RAW])
        assert all(k in S[d] for d in BEST3 for k in keys) and len(keys) == 30
        best = {k: max(S[d][k] for d in BEST3) for k in keys}
        # the stored law table holds the same coordinator and best-of-three scores
        T = stored[stored.series == SERIES[MLAB[m]]]
        assert len(T) == 30
        for _, r in T.iterrows():
            k = (r.world, int(r.n), int(r.seed))
            assert abs(r.S_c - S[RAW][k]) < 1e-9 and abs(r.S_b - best[k]) < 1e-9, (m, k)
        cur_b = {k: (S[RAW][k], best[k]) for k in keys}
        cur_t = {k: (S[RAW][k], S[THR][k]) for k in keys}
        curves[m] = (cur_b, cur_t)
        which = {}
        for k in keys:
            top = [d for d in BEST3 if S[d][k] == best[k]]
            which.setdefault(k[1], []).append(top)
        ns = sorted(which)
        out[MLAB[m]] = {
            "best_of_three": fit_row(cur_b), "fixed_threshold": fit_row(cur_t),
            "threshold_is_best_or_tied": {n: int(sum(THR in t for t in which[n])) for n in ns},
            "cells_per_size": {n: len(which[n]) for n in ns},
            "best_minus_threshold": {n: float(np.mean([best[k] - S[THR][k] for k in keys if k[1] == n])) for n in ns},
            "rescued": {d: {n: float(np.mean([np.mean([S[d][k] for k in keys if k[1] == n and k[0] == w])
                                              for w in WORLDS])) for n in ns} for d in [RAW] + BEST3}}
    # bootstrap of the fits: seeds resampled within each world type, the same draw for every model and comparator
    rng = np.random.default_rng(BOOT_SEED)
    seeds0 = {w: [0, 1, 2] for w in WORLDS}
    draws = {m: {"best": [], "thr": []} for m in CHEAP}
    dmae, dmae_m = [], {m: [] for m in CHEAP}
    for _ in range(BOOT):
        sd = {w: list(rng.choice(seeds0[w], len(seeds0[w]))) for w in WORLDS}
        mb, mt = [], []
        for m in CHEAP:
            rb, rt = fit_row(curves[m][0], sd), fit_row(curves[m][1], sd)
            draws[m]["best"].append((rb["D8"], rb["beta"], rb["mae_64_128"]))
            draws[m]["thr"].append((rt["D8"], rt["beta"], rt["mae_64_128"]))
            mb.append(rb["mae_64_128"])
            mt.append(rt["mae_64_128"])
            dmae_m[m].append(rt["mae_64_128"] - rb["mae_64_128"])
        dmae.append(np.mean(mt) - np.mean(mb))
    for m in CHEAP:
        for key, name in (("best", "best_of_three"), ("thr", "fixed_threshold")):
            A = np.array(draws[m][key])
            out[MLAB[m]][name]["boot_ci"] = {"D8": [float(np.percentile(A[:, 0], 2.5)), float(np.percentile(A[:, 0], 97.5))],
                                             "beta": [float(np.percentile(A[:, 1], 2.5)), float(np.percentile(A[:, 1], 97.5))],
                                             "mae_64_128": [float(np.percentile(A[:, 2], 2.5)),
                                                            float(np.percentile(A[:, 2], 97.5))]}
        out[MLAB[m]]["mae_fixed_minus_best_ci"] = [float(np.percentile(dmae_m[m], 2.5)), float(np.percentile(dmae_m[m], 97.5))]
    mb = float(np.mean([out[MLAB[m]]["best_of_three"]["mae_64_128"] for m in CHEAP]))
    mt = float(np.mean([out[MLAB[m]]["fixed_threshold"]["mae_64_128"] for m in CHEAP]))
    out["_pooled"] = {"mae_best_of_three": mb, "mae_fixed_threshold": mt, "fixed_minus_best": mt - mb,
                      "fixed_minus_best_ci": [float(np.percentile(dmae, 2.5)), float(np.percentile(dmae, 97.5))],
                      "share_of_resamples_fixed_no_worse": float(np.mean(np.array(dmae) <= 0)),
                      "resamples": BOOT, "resampling": "seeds within world type, the same draw for the three models"}
    return out


# ----------------------------------------------------------------------------- part 2
def part2() -> dict:
    stored = pd.read_csv(CELLS)
    thr_cheap = {m: scores(NC / "span", m, THR) for m in CHEAP}
    thr_g25_big = scores(NC / "frontier_span/span", "gemini-2.5-flash-lite", THR)        # 256 to 1,024 drones
    out = {"cross_model_fixed": {}, "same_model_observed": {}}
    for name, series in SERIES.items():
        T = stored[stored.series == series]
        present = {(r.world, int(r.n), int(r.seed)): (float(r.S_c), float(r.S_b)) for _, r in T.iterrows()}
        fixed, missing = {}, []
        for k, (sc, _) in present.items():
            if name in MLAB.values():                      # same model: part 1's comparator
                m = [mm for mm in CHEAP if MLAB[mm] == name][0]
                t = thr_cheap[m].get(k)
            elif name == ARGON:                            # Gemini 2.5 Flash-Lite's threshold drones
                t = thr_cheap[CHEAP[0]].get(k) if k[1] <= 128 else thr_g25_big.get(k)
            else:                                          # the mean of the three smaller models' threshold drones
                v = [thr_cheap[m].get(k) for m in CHEAP]
                t = float(np.mean(v)) if all(x is not None for x in v) else None
            if t is None:
                missing.append(k)
            else:
                fixed[k] = (sc, t)
        out["cross_model_fixed"][name] = {
            "comparator_run_by": ("the same model" if name in MLAB.values() else "Gemini 2.5 Flash-Lite" if name == ARGON
                                  else "mean of the three smaller models"),
            "present": fit_row(present), "fixed_threshold": fit_row(fixed), "cells": len(present),
            "cells_without_threshold_episode": [list(k) for k in missing]}
    # same-model threshold drones where they ran: observed differences only
    arg_c = scores(NC / "strong_checks/span", "or/google/gemini-4-argon", RAW)            # check A (OpenRouter), 8 to 128
    arg_t = scores(NC / "competent_centre/span", "or/google/gemini-4-argon", THR)
    f36_c = scores(NC / "span_theory/span", "or/google/gemini-3.6-flash", RAW)
    f36_t = scores(NC / "reviewer_checks/span", "or/google/gemini-3.6-flash", THR)
    for name, C, Tt in ((ARGON, arg_c, arg_t), ("Gemini 3.6 Flash", f36_c, f36_t)):
        rows = []
        for n in sorted({k[1] for k in Tt}):
            cells = sorted(k for k in Tt if k[1] == n and k in C)
            per_w = {w: [C[k] - Tt[k] for k in cells if k[0] == w] for w in WORLDS}
            have = [w for w in WORLDS if per_w[w]]
            rows.append({"n": n, "cells": [list(k) for k in cells], "worlds": have,
                         "coordinator": float(np.mean([np.mean([C[k] for k in cells if k[0] == w]) for w in have])),
                         "own_threshold": float(np.mean([np.mean([Tt[k] for k in cells if k[0] == w]) for w in have])),
                         "D": float(np.mean([np.mean(per_w[w]) for w in have])),
                         "cell_differences": [float(C[k] - Tt[k]) for k in cells]})
        out["same_model_observed"][name] = rows
    a = {r["n"]: r["D"] for r in out["same_model_observed"][ARGON]}
    out["argon_same_model_change_per_doubling_32_to_128"] = (a[128] - a[32]) / 2.0
    return out


# ----------------------------------------------------------------------------- output
def pts(v, d=1):
    return "-" if v is None or not np.isfinite(v) else f"{100 * v:+.{d}f}"


def nstar_txt(r) -> str:
    if r["nstar_kind"] == "in":
        return f"{r['nstar']:.1f}"
    return {"below 8": "below 8 (behind at 8 drones)", "never": "never (no decline fitted)"}.get(r["nstar_kind"], "-")


def cross_txt(r) -> str:
    return f"{r['observed_crossing']:.1f}" if r["observed_crossing_kind"] == "in" else r["observed_crossing_kind"]


def summary(P1, P2) -> str:
    pool = P1["_pooled"]
    no_worse = pool["mae_fixed_threshold"] <= pool["mae_best_of_three"]
    L = ["# A2. The law against one fixed comparator", "",
         "Script: `experiments/review_r14/a2_fixed_comparator.py` (stored data only; rerun from the repository root). "
         "Machine-readable: `a2_results.json`, `a2_fits.csv`, `a2_points.csv`.", "",
         "## What was computed", "",
         "The law D(N) = D_8 - beta log2(N/8) was refitted by least squares on the D(N) points of 8, 16 and 32 drones "
         "(the manuscript's procedure), once with the manuscript's comparator (in every cell of world, size and seed, "
         "the best of the bee design, NatureSwarm with whole-network relay and response-threshold drones run by the same "
         "model) and once with the comparator fixed to response-threshold drones run by the same model. D(N) is the mean "
         "over seeds within each world type, then the mean of the two world types. Errors are observed minus predicted "
         "at 64 and 128 drones, in points. Same-model response-threshold runs at 8, 16 and 32 drones exist for three of "
         "the law's models: Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite and gpt-oss 20B (seeds 0 to 2, both worlds). "
         "The recomputed best-of-three scores equal the stored law table (`experiments/nc/laws/span_cells.csv`) in "
         "every cell.", "",
         "## Part 1: same-model fixed comparator (three smaller models)", "",
         "| model | comparator | D(8) | D(16) | D(32) | D(64) | D(128) | D_8 (fit) | beta, points per doubling | N* (law) "
         "| observed crossing | predicted 64 | predicted 128 | error 64 | error 128 | mean abs. error 64, 128 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in [MLAB[x] for x in CHEAP]:
        for key, lab in (("best_of_three", "best of three (present)"), ("fixed_threshold", "response-threshold (fixed)")):
            r = P1[m][key]
            D = dict(zip(r["sizes"], r["D"]))
            L.append(f"| {m} | {lab} | " + " | ".join(pts(D[n]) for n in (8, 16, 32, 64, 128))
                     + f" | {pts(r['D8'])} | {100 * r['beta']:.1f} | {nstar_txt(r)} | {cross_txt(r)} | "
                     f"{pts(r['pred'][64])} | {pts(r['pred'][128])} | {pts(r['err'][64])} | {pts(r['err'][128])} | "
                     f"{100 * r['mae_64_128']:.1f} |")
    L += ["",
          "95% bootstrap intervals of the fits (10,000 resamples of seeds within world type; three seeds per world, so "
          "these are rough):", "",
          "| model | comparator | D_8 | beta | mean abs. error 64, 128 | fixed minus best-of-three, mean abs. error |",
          "|---|---|---|---|---|---|"]
    for m in [MLAB[x] for x in CHEAP]:
        for key, lab in (("best_of_three", "best of three"), ("fixed_threshold", "response-threshold (fixed)")):
            c = P1[m][key]["boot_ci"]
            d = P1[m]["mae_fixed_minus_best_ci"]
            L.append(f"| {m} | {lab} | [{pts(c['D8'][0])}, {pts(c['D8'][1])}] | [{100 * c['beta'][0]:.1f}, "
                     f"{100 * c['beta'][1]:.1f}] | [{100 * c['mae_64_128'][0]:.1f}, {100 * c['mae_64_128'][1]:.1f}] | "
                     + (f"{pts(P1[m]['fixed_threshold']['mae_64_128'] - P1[m]['best_of_three']['mae_64_128'])} "
                        f"[{pts(d[0])}, {pts(d[1])}]" if key == "fixed_threshold" else "") + " |")
    L += ["",
          f"Mean absolute error at 64 and 128 drones over the three models (six points): best of three "
          f"{100 * pool['mae_best_of_three']:.1f} points, fixed response-threshold comparator "
          f"{100 * pool['mae_fixed_threshold']:.1f} points; difference {pts(pool['fixed_minus_best'])} points "
          f"[{pts(pool['fixed_minus_best_ci'][0])}, {pts(pool['fixed_minus_best_ci'][1])}]; the fixed comparator's error "
          f"was no larger in {100 * pool['share_of_resamples_fixed_no_worse']:.0f}% of the resamples.", "",
          "How much the best-of-three rule moved the comparator (best of three minus response-threshold drones, mean over "
          "the six cells of a size, in points), and in how many of the six cells response-threshold drones were the best "
          "or tied for it:", "",
          "| model | 8 | 16 | 32 | 64 | 128 |", "|---|---|---|---|---|---|"]
    for m in [MLAB[x] for x in CHEAP]:
        L.append(f"| {m} | " + " | ".join(f"{pts(P1[m]['best_minus_threshold'][n])} ({P1[m]['threshold_is_best_or_tied'][n]} of 6)"
                                          for n in (8, 16, 32, 64, 128)) + " |")
    L += ["", "## Part 2: models without same-model response-threshold runs at 8 to 32 drones (nearest recoverable)", "",
          "Not recoverable: a same-model fit for Gemini 4 Argon, Gemini 3.6 Flash, Gemini 2.5 Flash, Llama 4 Maverick, "
          "Mistral Medium 3.1 and gpt-oss 120B. No response-threshold episode run by Gemini 2.5 Flash, Llama 4 Maverick, "
          "Mistral Medium 3.1 or gpt-oss 120B is stored. Argon's own threshold drones ran at 32 and 128 drones only "
          "(seeds 0 and 1), Gemini 3.6 Flash's at 8 drones (seeds 0 to 2) and at 128 drones in the simple world (seed 0), "
          "so neither has two calibration sizes.", "",
          "(a) Observed same-model differences where they exist (coordinator minus the same model's response-threshold "
          "drones, same worlds and seeds; no fit):", "",
          "| model | drones | cells (world, seed) | coordinator % | own threshold drones % | difference (points) | "
          "cell differences (points) |", "|---|---|---|---|---|---|---|"]
    for name, rows in P2["same_model_observed"].items():
        for r in rows:
            L.append(f"| {name} | {r['n']} | {len(r['cells'])} ({', '.join(r['worlds'])}) | {100 * r['coordinator']:.1f} | "
                     f"{100 * r['own_threshold']:.1f} | {pts(r['D'])} | "
                     + ", ".join(pts(v) for v in r["cell_differences"]) + " |")
    L += ["",
          f"Argon's coordinator against Argon's own threshold drones changed by "
          f"{pts(P2['argon_same_model_change_per_doubling_32_to_128'])} points per doubling between 32 and 128 drones "
          "(two sizes, four cells each; descriptive).", "",
          "(b) The law for all nine models with a fixed comparator that is not the same model: response-threshold drones "
          "run by the model(s) whose designs the manuscript already uses as that model's comparator. 'Present' is the "
          "stored law table (for Argon the best of response-threshold drones, NatureSwarm with whole-network relay and "
          "NatureSwarm with neighbour relay and fading run by Gemini 2.5 Flash-Lite; for the five other models the best "
          "of the three designs after averaging each over the three smaller models).", "",
          "| model | threshold drones run by | comparator | D_8 (fit) | beta | N* (law) | error 64 | error 128 | error 256 | "
          "error 512 | error 1,024 | mean abs. error 64, 128 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in P2["cross_model_fixed"].items():
        for key, lab in (("present", "present"), ("fixed_threshold", "response-threshold (fixed)")):
            f = r[key]
            L.append(f"| {name} | {r['comparator_run_by']} | {lab} | {pts(f['D8'])} | {100 * f['beta']:.1f} | "
                     f"{nstar_txt(f)} | " + " | ".join(pts(f["err"].get(n)) for n in (64, 128, 256, 512, 1024))
                     + f" | {('%.1f' % (100 * f['mae_64_128'])) if np.isfinite(f['mae_64_128']) else '-'} |")
    seven_p = [P2["cross_model_fixed"][m]["present"] for m in SEVEN]
    seven_f = [P2["cross_model_fixed"][m]["fixed_threshold"] for m in SEVEN]
    six = [i for i, m in enumerate(SEVEN) if m != "gpt-oss 20B"]

    def mae(rows, idx, sizes):
        return 100 * float(np.mean([abs(rows[i]["err"][n]) for i in idx for n in sizes if n in rows[i]["err"]]))
    all17_p = 100 * float(np.mean([abs(v) for r in seven_p for v in r["err"].values()]))
    all17_f = 100 * float(np.mean([abs(v) for r in seven_f for v in r["err"].values()]))
    n17 = sum(len(r["err"]) for r in seven_p)
    two = [MLAB[m] for m in CHEAP if MLAB[m] != "gpt-oss 20B"]
    two_b = 100 * float(np.mean([P1[m]["best_of_three"]["mae_64_128"] for m in two]))
    two_t = 100 * float(np.mean([P1[m]["fixed_threshold"]["mae_64_128"] for m in two]))
    L += ["",
          f"Over the manuscript's seven models: mean absolute error at 64 and 128 drones, six models without gpt-oss "
          f"20B: present {mae(seven_p, six, (64, 128)):.2f} points (the manuscript's 2.8), fixed "
          f"{mae(seven_f, six, (64, 128)):.2f}; all seven: present {mae(seven_p, range(7), (64, 128)):.2f}, fixed "
          f"{mae(seven_f, range(7), (64, 128)):.2f}; all {n17} larger teams (with Argon's 256 to 1,024): present "
          f"{all17_p:.2f} (the stored 5.4), fixed {all17_f:.2f}. In this table only the three smaller models are "
          "compared with their own model's drones.", "",
          "## Verdict against the plan's criterion", "",
          f"- Errors at 64 and 128 drones with the fixed same-model comparator no worse than with the best of three: "
          f"**{'yes' if no_worse else 'no'}** ({100 * pool['mae_fixed_threshold']:.1f} against "
          f"{100 * pool['mae_best_of_three']:.1f} points over the three models that have same-model runs; by model: "
          + "; ".join(f"{MLAB[m]} {100 * P1[MLAB[m]]['fixed_threshold']['mae_64_128']:.1f} against "
                      f"{100 * P1[MLAB[m]]['best_of_three']['mae_64_128']:.1f}" for m in CHEAP)
          + f"; without gpt-oss 20B, which the manuscript sets apart, {two_t:.1f} against {two_b:.1f}). The interval "
          f"of the difference over three seeds per world is {pts(pool['fixed_minus_best_ci'][0])} to "
          f"{pts(pool['fixed_minus_best_ci'][1])} points.", ""]
    if no_worse:
        L.append("**By the plan's rule the fixed comparator becomes the main analysis** for the three smaller models. "
                 "The wording that must change with it: D_8, beta and N* (table above), the worked example of Gemini "
                 "3.1 Flash-Lite, and the sentence that the law 'placed the smaller models' span of control at about "
                 "ten drones'.")
    else:
        g25, g31, oss = (P1[MLAB[m]] for m in CHEAP)
        big = sum(P1[MLAB[m]]["threshold_is_best_or_tied"][n] for m in CHEAP for n in (64, 128))
        nbig = sum(P1[MLAB[m]]["cells_per_size"][n] for m in CHEAP for n in (64, 128))
        gap = 100 * max(abs(P1[MLAB[m]]["best_minus_threshold"][n]) for m in CHEAP for n in (64, 128))
        L.append("**By the plan's rule the best-of-three comparator stays the main analysis (the wording stands), and "
                 "the fixed-comparator fits are reported beside it.** The two comparators differ only in small teams: "
                 f"with 64 and 128 drones response-threshold drones were the best of the three in {big} of {nbig} "
                 f"cells, so the observed D(64) and D(128) agree to within {gap:.1f} points, while with 8 drones the "
                 "best-of-three rule "
                 f"lowers the coordinator's advantage by {100 * g25['best_minus_threshold'][8]:.1f} points (Gemini 2.5 "
                 f"Flash-Lite) and {100 * g31['best_minus_threshold'][8]:.1f} points (Gemini 3.1 Flash-Lite). Against "
                 "response-threshold drones alone the fitted loss per doubling is therefore larger for the two Gemini "
                 f"models ({100 * g25['fixed_threshold']['beta']:.1f} and {100 * g31['fixed_threshold']['beta']:.1f} "
                 f"points against {100 * g25['best_of_three']['beta']:.1f} and {100 * g31['best_of_three']['beta']:.1f}), "
                 f"D_8 is positive and N* is later ({nstar_txt(g25['fixed_threshold'])} and "
                 f"{nstar_txt(g31['fixed_threshold'])} drones against {nstar_txt(g25['best_of_three'])} and "
                 f"{nstar_txt(g31['best_of_three'])}); for gpt-oss 20B both comparators put the coordinator behind at 8 "
                 f"drones. The stored episodes cannot say how much of the {100 * g25['best_minus_threshold'][8]:.1f} and "
                 f"{100 * g31['best_minus_threshold'][8]:.1f} points is selection among three noisy scores and how much "
                 "is a real lead of the other two designs in small teams.")
    g31b, g31t = P1["Gemini 3.1 Flash-Lite"]["best_of_three"], P1["Gemini 3.1 Flash-Lite"]["fixed_threshold"]
    L += ["", "## Notes for the manuscript", "",
          f"- The manuscript's worked example is reproduced: Gemini 3.1 Flash-Lite, best of three, D_8 "
          f"{pts(g31b['D8'])} points, beta {100 * g31b['beta']:.1f}, N* {g31b['nstar']:.1f}, predictions "
          f"{pts(g31b['pred'][64])} and {pts(g31b['pred'][128])}, observed {pts(dict(zip(g31b['sizes'], g31b['D']))[64])} "
          f"and {pts(dict(zip(g31b['sizes'], g31b['D']))[128])}. Against its own response-threshold drones the same "
          f"model gives D_8 {pts(g31t['D8'])}, beta {100 * g31t['beta']:.1f} and N* {nstar_txt(g31t)}.",
          "- The main text words that example as 'the coordinator led the best decentralized design by 1.4 points "
          f"with eight drones'. The 1.4 points are the fitted intercept D_8; the observed lead with eight drones was "
          f"{pts(dict(zip(g31b['sizes'], g31b['D']))[8])} points.",
          "- The main text says 'The law placed the smaller models' span of control at about ten drones'. The stored "
          "best-of-three fits (also in paper_nmi/tables/supp_theory_backtest.tex) give N* = "
          f"{g31b['nstar']:.1f} for Gemini 3.1 Flash-Lite only; for Gemini 2.5 Flash-Lite and gpt-oss 20B the fitted "
          f"D_8 is negative ({pts(P1['Gemini 2.5 Flash-Lite']['best_of_three']['D8'])} and "
          f"{pts(P1['gpt-oss 20B']['best_of_three']['D8'])} points), which puts the law's crossing below 8 drones "
          f"(the formula gives {8 * 2 ** (P1['Gemini 2.5 Flash-Lite']['best_of_three']['D8'] / P1['Gemini 2.5 Flash-Lite']['best_of_three']['beta']):.1f} "
          f"and {8 * 2 ** (P1['gpt-oss 20B']['best_of_three']['D8'] / P1['gpt-oss 20B']['best_of_three']['beta']):.1f}). "
          "'About ten' could not be reproduced as a statement about the three models; 'ten drones or fewer' would "
          "agree with the fits. Against response-threshold drones alone the law's values are "
          + ", ".join(nstar_txt(P1[MLAB[m]]["fixed_threshold"]) for m in CHEAP) + ".",
          "- The main text's observed crossings against response-threshold drones ('about 10 drones with Gemini 2.5 "
          "Flash-Lite, at about 21 with Gemini 3.1 Flash-Lite and at every size with gpt-oss 20B') are reproduced by "
          "the interpolation rule: "
          + "; ".join(f"{MLAB[m]} {cross_txt(P1[MLAB[m]]['fixed_threshold'])}" for m in CHEAP) + ".",
          "- The referees' second point (Argon compared with another model's designs) cuts the other way in the stored "
          "data: Argon's own response-threshold drones rescued fewer victims than Gemini 2.5 Flash-Lite's, so Argon's "
          "coordinator leads its own threshold drones by much more than it leads the smaller model's designs (part 2a "
          "against the 'present' row of part 2b).",
          "", "## What could not be computed", "",
          "- A same-model fixed-comparator fit for Gemini 4 Argon, Gemini 3.6 Flash, Gemini 2.5 Flash, Llama 4 Maverick, "
          "Mistral Medium 3.1 and gpt-oss 120B (missing: response-threshold episodes run by these models at 8, 16 and "
          "32 drones). Part 2 gives the nearest recoverable quantities and says what each is.",
          "- Prediction errors beyond 128 drones for the three smaller models (no larger teams were run with their "
          "coordinators)."]
    return "\n".join(L) + "\n"


def tables(P1, P2):
    fits, points = [], []
    for m in [MLAB[x] for x in CHEAP]:
        for key in ("best_of_three", "fixed_threshold"):
            r = P1[m][key]
            fits.append({"part": 1, "model": m, "comparator": key, "comparator_run_by": "the same model",
                         "D8": r["D8"], "beta": r["beta"], "nstar": r["nstar"], "nstar_kind": r["nstar_kind"],
                         "observed_crossing": r["observed_crossing"], "observed_crossing_kind": r["observed_crossing_kind"],
                         **{f"err_{n}": r["err"].get(n) for n in (64, 128, 256, 512, 1024)}, "mae_64_128": r["mae_64_128"]})
            for n, d in zip(r["sizes"], r["D"]):
                points.append({"part": 1, "model": m, "comparator": key, "n": n, "D": d, "pred": r["pred"].get(n)})
    for name, rr in P2["cross_model_fixed"].items():
        for key in ("present", "fixed_threshold"):
            r = rr[key]
            fits.append({"part": 2, "model": name, "comparator": key, "comparator_run_by": rr["comparator_run_by"],
                         "D8": r["D8"], "beta": r["beta"], "nstar": r["nstar"], "nstar_kind": r["nstar_kind"],
                         "observed_crossing": r["observed_crossing"], "observed_crossing_kind": r["observed_crossing_kind"],
                         **{f"err_{n}": r["err"].get(n) for n in (64, 128, 256, 512, 1024)}, "mae_64_128": r["mae_64_128"]})
            for n, d in zip(r["sizes"], r["D"]):
                points.append({"part": 2, "model": name, "comparator": key, "n": n, "D": d, "pred": r["pred"].get(n)})
    pd.DataFrame(fits).to_csv(OUT / "a2_fits.csv", index=False)
    pd.DataFrame(points).to_csv(OUT / "a2_points.csv", index=False)


def main():
    P1, P2 = part1(), part2()
    (OUT / "a2_results.json").write_text(json.dumps({"part1": P1, "part2": P2}, indent=1, default=float))
    tables(P1, P2)
    md = summary(P1, P2)
    (OUT / "a2_summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
