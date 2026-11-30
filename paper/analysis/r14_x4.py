#!/usr/bin/env python3
"""Round 14, experiment X-4: analysis of the added seeds (registration: registrations/prereg_r14_x4.md).

Six registered comparisons, each as a paired difference on the same world and seed:
  T1  scale study: change of (coordinator minus response-threshold drones) per doubling of the team between 8 and 128
      drones, (D128 - D8) / 4                                                      registered direction: below 0
  T2  scale study, 128 drones: coordinator minus response-threshold drones           below 0
  T3  scale study, 128 drones: coordinator minus NatureSwarm (neighbour relay)       below 0
  T4  eight drones: the coordinator with a silent base minus the coordinator with a working base   below 0
  T5  eight drones, radio loss: NatureSwarm (whole-network relay) minus the coordinator            above 0
  T6  real time, Gemini 4 Argon: NatureSwarm minus the coordinator, mean of 32 and 64 drones       above 0

Units: world instances (world type and seed). The unit value is the mean over the models that ran on the instance (T1
to T5: Gemini 2.5 Flash-Lite and Gemini 3.1 Flash-Lite; T6: Gemini 4 Argon, mean of the two team sizes). An instance
enters a test only if every episode that test needs is stored; nothing is imputed. New seeds: 140400 to 140406 for the
scale and real-time comparisons (two world types, 14 instances) and 140400 to 140413 for the eight-drone comparisons T4
and T5 (one world type, 14 instances; amendment A1 of the registration).

Three analyses of every comparison: (a) the new seeds alone (the replication); (b) the original seeds, the same models
(for reference); (c) new and original seeds pooled. Statistics over the units: mean, 95% t interval, one-sample t test
and exact sign-flip permutation test (all 2^n sign patterns, statistic the mean), each one-sided in the registered
direction and two-sided; Holm over the six comparisons, separately for each method and each analysis. A comparison
replicates if, on the new seeds alone, the mean has the registered sign, the 95% t interval excludes zero and both
Holm-adjusted one-sided P values are below 0.05.

Writes experiments/r14/x4/summary.md, results.json, cells.csv and units.csv (no model call).

  python3 scripts/r14_x4.py [--no-write] [--allow-incomplete]
  python3 scripts/r14_x4.py --selftest         # planted data, the manuscript's numbers from the stored episodes
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import itertools
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = paper_root()
NC = ROOT / "experiments/nc"
NEW = ROOT / "experiments/r14/x4"

G25, G31, GPT, GEMMA, ARGON = ("gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b",
                               "or/google/gemma-3-12b-it", "gemini-4-argon")
FLASH = (G25, G31)
MLAB = {G25: "Gemini 2.5 Flash-Lite", G31: "Gemini 3.1 Flash-Lite", GPT: "gpt-oss 20B", GEMMA: "Gemma 3 12B",
        ARGON: "Gemini 4 Argon"}
COORD, THR = "hierarchy", "threshold2-v2"
NSW_NEIGHBOUR, NSW_NETWORK, NSW_ARGON = "mosaic-11101-con-f0", "roost-v1", "mosaic-11101-con-f10"
NEW_SEEDS = tuple(range(140400, 140407))            # scale and real time
DISRUPT_SEEDS = tuple(range(140400, 140414))        # the eight-drone missions (amendment A1: fourteen seeds)
SEEDS_OF = {"T1": NEW_SEEDS, "T2": NEW_SEEDS, "T3": NEW_SEEDS, "T4": DISRUPT_SEEDS, "T5": DISRUPT_SEEDS, "T6": NEW_SEEDS}
SCALE_WORLDS, RT_WORLDS, RT_SIZES = ("simple", "complex"), ("clustered", "wildfire"), (32, 64)
ORIG_SEEDS = {"T1": (0, 1, 2), "T2": (0, 1, 2), "T3": (0, 1, 2), "T4": (0, 1, 2, 3, 4), "T5": (3, 4, 5), "T6": (0, 1, 2)}

TESTS = {   # id: (label, registered direction, unit of the value, the manuscript's sentence and number)
    "T1": ("Scale study: change of coordinator minus response-threshold drones per doubling, 8 to 128 drones", -1,
           "points per doubling", "10.0 points per doubling (CI 8.3 to 11.6): three models, slope over five sizes"),
    "T2": ("Scale study, 128 drones: coordinator minus response-threshold drones", -1, "points",
           "41.3% against 79.2% (-37.9 points): three models"),
    "T3": ("Scale study, 128 drones: coordinator minus NatureSwarm (neighbour relay)", -1, "points",
           "41.3% against 78.9% (-37.6 points): three models"),
    "T4": ("Eight drones: the coordinator with a silent base minus with a working base", -1, "points",
           "lost 17.8 points (CI 13.7 to 21.1): three models"),
    "T5": ("Eight drones, radio loss: NatureSwarm (whole-network relay) minus the coordinator", +1, "points",
           "+24.1 points (CI 14.8 to 32.4): four models"),
    "T6": ("Real time, Gemini 4 Argon: NatureSwarm minus the coordinator, mean of 32 and 64 drones", +1, "points",
           "+25.0 points (CI 15.3 to 34.7)"),
}
ALPHA = 0.05
EXACT_MAX, FLIP_B, FLIP_SEED = 20, 200000, 14     # the exact test's largest n; the fallback above it
ZERO = 1e-9     # points: a unit closer to zero than this has no sign (amendment A2: float residues such as 5e-15)


def md(m: str) -> str:
    return m.replace("/", "_")


def read(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def score(p: Path):
    r = read(p)
    return None if r is None else float(r["result"]["score"])


def api_failures(p: Path) -> int:
    """Calls of a real-time episode that failed at the API's limits (finish reason API_LIMIT or API_TIMEOUT, the
    original study's rule: the episode goes on as if the reply had no readable order). Rows of rec['calls']:
    [prompt, output, reasoning, finish, cached, latency s, cost, reply budget]."""
    r = read(p)
    return 0 if r is None else sum(1 for c in (r.get("calls") or []) if len(c) > 3 and str(c[3]).startswith("API_"))


# ----------------------------------------------------------------------------- where the episodes are
class Store:
    """Paths of the episodes of one source: 'new' (experiments/r14/x4, or another root in tests) or 'orig' (the stored
    studies each comparison comes from)."""

    def __init__(self, source: str, root: Path = None):
        self.source, self.root = source, root or (NEW if source == "new" else NC)

    def scale(self, model, world, n, design, seed) -> Path:
        if self.source == "new":
            base = self.root / "scale/rescue"
        else:                       # the scale study; neighbour-relay NatureSwarm ran in the information-load study
            base = self.root / ("info_load/span/rescue" if design == NSW_NEIGHBOUR else "span/rescue")
        return base / md(model) / f"{world}-{n}" / design / f"s{seed}.json"

    def disrupt(self, model, mission, design, seed) -> Path:
        if self.source == "new":
            return self.root / "disrupt" / md(model) / mission / design / f"s{seed}.json"
        # as scripts/nc_design_confirm.py load_rescue: the first root that holds the episode supplies it
        ps = [self.root / r / md(model) / mission / design / f"s{seed}.json"
              for r in ("rescue_robust", "design_dev/rescue", "design_confirm/rescue")]
        return next((p for p in ps if p.exists()), ps[0])

    def realtime(self, world, n, design, seed) -> Path:
        base = (self.root / "realtime/main/realistic" if self.source == "new"
                else self.root / "realtime_crossing/main/realistic")
        return base / ARGON / f"rt-{world}-{n}" / design / f"s{seed}.json"


# ----------------------------------------------------------------------------- cells: one paired difference each
def cells(test: str, st: Store, seeds, models=None) -> tuple:
    """(rows, missing): rows are {test, source, model, world, seed, value in points, a, b}; missing lists the cells of
    the plan whose episodes are not all stored."""
    rows, missing = [], []

    def add(model, world, seed, vals: dict, value_fn):
        if any(v is None for v in vals.values()):
            missing.append({"test": test, "source": st.source, "model": model, "world": world, "seed": seed,
                            "episodes_missing": [k for k, v in vals.items() if v is None]})
            return
        rows.append({"test": test, "source": st.source, "model": model, "world": world, "seed": seed,
                     "value": 100.0 * value_fn(vals), **{k: 100.0 * v for k, v in vals.items()}})

    if test in ("T1", "T2", "T3"):
        other = NSW_NEIGHBOUR if test == "T3" else THR
        for m in models or FLASH:
            for w in SCALE_WORLDS:
                for s in seeds:
                    v = {"coordinator_128": score(st.scale(m, w, 128, COORD, s)),
                         "other_128": score(st.scale(m, w, 128, other, s))}
                    if test == "T1":
                        v.update(coordinator_8=score(st.scale(m, w, 8, COORD, s)),
                                 other_8=score(st.scale(m, w, 8, other, s)))
                        add(m, w, s, v, lambda x: ((x["coordinator_128"] - x["other_128"])
                                                   - (x["coordinator_8"] - x["other_8"])) / 4.0)
                    else:
                        add(m, w, s, v, lambda x: x["coordinator_128"] - x["other_128"])
    elif test == "T4":
        for m in models or FLASH:
            for s in seeds:
                v = {"silent_base": score(st.disrupt(m, "rescue-basefail", COORD, s)),
                     "working_base": score(st.disrupt(m, "rescue-clustered", COORD, s))}
                add(m, "rescue-clustered", s, v, lambda x: x["silent_base"] - x["working_base"])
    elif test == "T5":
        for m in models or FLASH:
            for s in seeds:
                v = {"natureswarm": score(st.disrupt(m, "rescue-blackout", NSW_NETWORK, s)),
                     "coordinator": score(st.disrupt(m, "rescue-blackout", COORD, s))}
                add(m, "rescue-clustered", s, v, lambda x: x["natureswarm"] - x["coordinator"])
    elif test == "T6":
        for w in RT_WORLDS:
            for s in seeds:
                v = {}
                for n in RT_SIZES:
                    v[f"natureswarm_{n}"] = score(st.realtime(w, n, NSW_ARGON, s))
                    v[f"coordinator_{n}"] = score(st.realtime(w, n, COORD, s))
                add(ARGON, f"rt-{w}", s, v, lambda x: float(np.mean([x[f"natureswarm_{n}"] - x[f"coordinator_{n}"]
                                                                     for n in RT_SIZES])))
                if rows and rows[-1]["world"] == f"rt-{w}" and rows[-1]["seed"] == s:
                    rows[-1]["api_failures"] = sum(api_failures(st.realtime(w, n, d, s)) for n in RT_SIZES
                                                   for d in (NSW_ARGON, COORD))
    else:
        raise KeyError(test)
    return rows, missing


def units(rows: list, n_models: int) -> pd.DataFrame:
    """One value per world instance: the mean over the models; an instance on which a model is missing is left out."""
    if not rows:
        return pd.DataFrame(columns=["source", "world", "seed", "value", "models"])
    d = pd.DataFrame(rows)
    g = d.groupby(["source", "world", "seed"], sort=True).agg(value=("value", "mean"), models=("model", "nunique"))
    return g[g.models == n_models].reset_index()


# ----------------------------------------------------------------------------- statistics over units
def signflip(v, direction: int) -> dict:
    """Sign-flip permutation test of the mean, one-sided in the registered direction and two-sided. Exact (all 2^n
    sign patterns) up to 20 units, which covers every registered test (at most 20 world instances); above that, as in
    the sensitivity analysis over model-world-seed cells, FLIP_B random sign patterns with a fixed seed."""
    v = np.asarray(v, float)
    n, tol = len(v), 1e-9
    if n == 0:
        return {"perm_one": np.nan, "perm_two": np.nan, "perm_min_two": np.nan, "perm_method": "no unit"}
    obs = float(v.mean())
    if n > EXACT_MAX:
        signs = np.random.default_rng(FLIP_SEED).choice(np.array([-1.0, 1.0]), size=(FLIP_B, n))
        m = signs @ v / n
        one = int((direction * m >= direction * obs - tol).sum())
        two = int((np.abs(m) >= abs(obs) - tol).sum())
        return {"perm_one": (one + 1) / (FLIP_B + 1), "perm_two": (two + 1) / (FLIP_B + 1),
                "perm_min_two": 2.0 / 2 ** n, "perm_method": f"{FLIP_B:,} random sign patterns, seed {FLIP_SEED}"}
    total, one, two = 2 ** n, 0, 0
    ar = np.arange(n)
    for start in range(0, total, 1 << 16):
        idx = np.arange(start, min(total, start + (1 << 16)), dtype=np.int64)
        m = (1.0 - 2.0 * ((idx[:, None] >> ar) & 1)) @ v / n
        one += int((direction * m >= direction * obs - tol).sum())
        two += int((np.abs(m) >= abs(obs) - tol).sum())
    return {"perm_one": one / total, "perm_two": two / total, "perm_min_two": 2.0 / total,
            "perm_method": f"exact, all {total:,} sign patterns"}


def unit_stats(v, direction: int) -> dict:
    v = np.asarray(v, float)
    n = len(v)
    out = {"n": n, "values": [float(x) for x in v]}
    if n == 0:
        return {**out, "mean": np.nan, "sd": np.nan, "t_lo": np.nan, "t_hi": np.nan, "t_one": np.nan, "t_two": np.nan,
                "same_sign": 0, "zero": 0, **signflip(v, direction)}
    mean = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else np.nan
    if n > 1 and sd > 0:
        se = sd / np.sqrt(n)
        half = float(stats.t.ppf(0.975, n - 1) * se)
        t = mean / se
        t_two = float(2 * stats.t.sf(abs(t), n - 1))
        t_one = float(stats.t.sf(direction * t, n - 1))
    elif n > 1:                     # every unit equal: no spread to test against
        half = 0.0
        t_two = t_one = 0.0 if mean * direction > 0 else 1.0
    else:
        half, t_two, t_one = np.nan, np.nan, np.nan
    out.update(mean=mean, sd=sd, t_lo=mean - half, t_hi=mean + half, t_one=t_one, t_two=t_two,
               same_sign=int((direction * v > ZERO).sum()), zero=int((np.abs(v) <= ZERO).sum()),
               min=float(v.min()), max=float(v.max()))
    out.update(signflip(v, direction))
    return out


def holm(ps: list) -> list:
    """Holm's adjustment (scripts/nc_span.py holm); a missing P value counts as 1."""
    ps = [1.0 if (p is None or not np.isfinite(p)) else float(p) for p in ps]
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [1.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def verdict(r: dict, direction: int) -> tuple:
    """The registered criteria: (holds, the criteria that fail)."""
    fails = []
    if not r["n"]:
        return False, ["no complete world instance"]
    if not r["mean"] * direction > 0:
        fails.append("the mean does not have the registered sign")
    if not (r["t_lo"] > 0 or r["t_hi"] < 0):
        fails.append("the 95% t interval includes zero")
    if not r["holm_t_one"] < ALPHA:
        fails.append(f"t test, Holm-adjusted one-sided P = {r['holm_t_one']:.4f}")
    if not r["holm_perm_one"] < ALPHA:
        fails.append(f"sign-flip test, Holm-adjusted one-sided P = {r['holm_perm_one']:.4f}")
    return (not fails), fails


def family(per_test: dict) -> dict:
    """Add the Holm-adjusted P values over the six comparisons (each method separately) and the verdicts."""
    ids = list(TESTS)
    for key in ("t_one", "perm_one", "t_two", "perm_two"):
        adj = holm([per_test[t][key] for t in ids])
        for t, a in zip(ids, adj):
            per_test[t]["holm_" + key] = a
    for t in ids:
        ok, fails = verdict(per_test[t], TESTS[t][1])
        per_test[t]["holds"], per_test[t]["fails"] = ok, fails
    return per_test


# ----------------------------------------------------------------------------- the analysis
def build(new_root: Path = None, seeds_of: dict = None) -> dict:
    new, orig = Store("new", new_root), Store("orig")
    seeds_of = seeds_of or SEEDS_OF
    C, U, missing = [], {}, []
    res = {"new": {}, "orig": {}, "pooled": {}}
    for t, (_, direction, _, _) in TESTS.items():
        n_models = 1 if t == "T6" else len(FLASH)
        rn, mn = cells(t, new, seeds_of[t])
        ro, mo = cells(t, orig, ORIG_SEEDS[t])
        assert not mo, f"stored episodes of the original study are missing: {mo[:3]}"
        C += rn + ro
        missing += mn
        un, uo = units(rn, n_models), units(ro, n_models)
        U[t] = pd.concat([un, uo], ignore_index=True)
        res["new"][t] = unit_stats(un.value.values, direction)
        res["orig"][t] = unit_stats(uo.value.values, direction)
        res["pooled"][t] = unit_stats(np.concatenate([un.value.values, uo.value.values]), direction)
        for k, u in (("new", un), ("orig", uo), ("pooled", U[t])):
            res[k][t]["units"] = [f"{w} s{s}" for w, s in zip(u.world, u.seed)]
        cd = pd.DataFrame(rn) if rn else pd.DataFrame(columns=["model", "value"])
        res["new"][t]["by_model"] = {m: float(x) for m, x in cd.groupby("model").value.mean().items()}
        res["new"][t]["cells"] = unit_stats(cd.value.values, direction) if len(cd) else None
        co = pd.DataFrame(ro)
        res["orig"][t]["by_model"] = {m: float(x) for m, x in co.groupby("model").value.mean().items()}
        if t == "T6":               # registered sensitivity: without the instances that hold a call failed at the API's limits
            bad = [r for r in rn if r.get("api_failures")]
            res["new"][t]["api_failures"] = {
                "calls": int(sum(r["api_failures"] for r in bad)), "instances": [f"{r['world']} s{r['seed']}" for r in bad],
                "without_them": unit_stats([r["value"] for r in rn if not r.get("api_failures")], direction)}
    for k in res:
        family(res[k])
    cells_df = pd.DataFrame(C)
    units_df = pd.concat([u.assign(test=t) for t, u in U.items()], ignore_index=True)
    return {"tests": res, "cells": cells_df, "units": units_df, "missing": missing,
            "descriptive": descriptive(new, orig, seeds_of), "episodes": inventory(new, seeds_of)}


def manuscript_numbers() -> dict:
    """The manuscript's numbers from the stored episodes, with the models the manuscript used (a check of the loaders)."""
    orig = Store("orig")
    three, four = (G25, G31, GPT), (G25, G31, GPT, GEMMA)
    out = {}
    for t, models, n_models in (("T2", three, 3), ("T3", three, 3), ("T4", three, 3), ("T5", four, 4), ("T6", None, 1)):
        rows, _ = cells(t, orig, ORIG_SEEDS[t], models)
        out[t] = float(units(rows, n_models).value.mean())
    # the manuscript's loss per doubling: the least-squares slope over 8, 16, 32, 64 and 128 drones, three models
    sl = []
    for m in three:
        for w in SCALE_WORLDS:
            for s in (0, 1, 2):
                d = [score(orig.scale(m, w, n, COORD, s)) - score(orig.scale(m, w, n, THR, s)) for n in (8, 16, 32, 64, 128)]
                sl.append(100 * np.polyfit(np.arange(5.0), d, 1)[0])
    out["T1_five_sizes_three_models"] = float(np.mean(sl))
    rows, _ = cells("T1", orig, (0, 1, 2), three)
    out["T1_two_sizes_three_models"] = float(units(rows, 3).value.mean())
    sl = [100 * np.polyfit(np.arange(5.0), [score(orig.scale(m, w, n, COORD, s)) - score(orig.scale(m, w, n, THR, s))
                                            for n in (8, 16, 32, 64, 128)], 1)[0]
          for m in FLASH for w in SCALE_WORLDS for s in (0, 1, 2)]
    out["T1_five_sizes_two_models"] = float(np.mean(sl))
    rates = {}
    for d, lab in ((COORD, "coordinator"), (THR, "response-threshold drones"), (NSW_NEIGHBOUR, "NatureSwarm")):
        for models, ml in ((three, "three models"), (FLASH, "two Flash-Lite models")):
            rates[f"{lab}, 128 drones, {ml}"] = float(np.mean([np.mean([score(orig.scale(m, w, 128, d, s))
                                                                         for m in models for s in (0, 1, 2)])
                                                                for w in SCALE_WORLDS]) * 100)
    out["rates"] = rates
    return out


def descriptive(new: Store, orig: Store, seeds_of: dict) -> dict:
    """Registered descriptive outcomes (no test): rates by design, the secondary contrasts and the replies."""
    out = {"rates": [], "secondary": {}, "replies": []}
    new_seeds, disrupt_seeds = seeds_of["T2"], seeds_of["T4"]
    for st, seeds in ((new, new_seeds), (orig, (0, 1, 2))):
        for n in (8, 128):
            for d, lab in ((COORD, "coordinator"), (THR, "response-threshold drones"),
                           (NSW_NEIGHBOUR, "NatureSwarm (neighbour relay)")):
                for m in FLASH:
                    by_world = []
                    for w in SCALE_WORLDS:
                        x = [score(st.scale(m, w, n, d, s)) for s in seeds]
                        x = [v for v in x if v is not None]
                        if x:
                            by_world.append(float(np.mean(x)))
                    if len(by_world) == 2:
                        out["rates"].append({"source": st.source, "drones": n, "design": lab, "model": MLAB[m],
                                             "rescued": 100 * float(np.mean(by_world))})

    def sec(name, direction_hint, fn, worlds, orig_seeds, n_models=2):
        r = {}
        mine = disrupt_seeds if worlds == ("rescue-clustered",) else new_seeds
        for st, seeds in ((new, mine), (orig, orig_seeds)):
            vals = []
            for w in worlds:
                for s in seeds:
                    x = [fn(st, m, w, s) for m in (FLASH if n_models == 2 else (ARGON,))]
                    if all(v is not None for v in x):
                        vals.append(100 * float(np.mean(x)))
            r[st.source] = unit_stats(vals, direction_hint)
        out["secondary"][name] = r

    def diff(a, b):
        return None if a is None or b is None else a - b

    sec("Scale, 8 drones: coordinator minus response-threshold drones (the anchor)", +1,
        lambda st, m, w, s: diff(score(st.scale(m, w, 8, COORD, s)), score(st.scale(m, w, 8, THR, s))),
        SCALE_WORLDS, (0, 1, 2))
    sec("Scale: change of coordinator minus NatureSwarm per doubling, 8 to 128 drones", -1,
        lambda st, m, w, s: (lambda a, b: None if a is None or b is None else (a - b) / 4.0)(
            diff(score(st.scale(m, w, 128, COORD, s)), score(st.scale(m, w, 128, NSW_NEIGHBOUR, s))),
            diff(score(st.scale(m, w, 8, COORD, s)), score(st.scale(m, w, 8, NSW_NEIGHBOUR, s)))),
        SCALE_WORLDS, (0, 1, 2))
    sec("Silent base: NatureSwarm (whole-network relay) minus the coordinator", +1,
        lambda st, m, w, s: diff(score(st.disrupt(m, "rescue-basefail", NSW_NETWORK, s)),
                                 score(st.disrupt(m, "rescue-basefail", COORD, s))), ("rescue-clustered",), (3, 4, 5))
    sec("Silent base: NatureSwarm's own change against a working base", -1,
        lambda st, m, w, s: diff(score(st.disrupt(m, "rescue-basefail", NSW_NETWORK, s)),
                                 score(st.disrupt(m, "rescue-clustered", NSW_NETWORK, s))), ("rescue-clustered",), (3, 4, 5))
    sec("Radio loss: the coordinator's change against the standard mission", -1,
        lambda st, m, w, s: diff(score(st.disrupt(m, "rescue-blackout", COORD, s)),
                                 score(st.disrupt(m, "rescue-clustered", COORD, s))), ("rescue-clustered",), (0, 1, 2, 3, 4))
    sec("Radio loss: NatureSwarm's own change against the standard mission", -1,
        lambda st, m, w, s: diff(score(st.disrupt(m, "rescue-blackout", NSW_NETWORK, s)),
                                 score(st.disrupt(m, "rescue-clustered", NSW_NETWORK, s))), ("rescue-clustered",), (3, 4, 5))
    for n in RT_SIZES:
        sec(f"Real time, {n} drones: Argon's NatureSwarm minus Argon's coordinator", +1,
            lambda st, m, w, s, n=n: diff(score(st.realtime(w, n, NSW_ARGON, s)), score(st.realtime(w, n, COORD, s))),
            RT_WORLDS, (0, 1, 2), n_models=1)
    for n in RT_SIZES:
        for d, lab in ((COORD, "Argon's coordinator"), (NSW_ARGON, "Argon's NatureSwarm")):
            for st, seeds in ((new, new_seeds), (orig, (0, 1, 2))):
                x = [score(st.realtime(w, n, d, s)) for w in RT_WORLDS for s in seeds]
                x = [v for v in x if v is not None]
                if x:
                    out["rates"].append({"source": st.source, "drones": n, "design": lab + ", real time",
                                         "model": MLAB[ARGON], "rescued": 100 * float(np.mean(x))})
    return out


def settings_problems(part: str, r: dict, want: dict) -> list:
    """What a stored new episode records about itself against the registered cell and settings (an empty list if all
    agree). Planted test episodes carry no settings and are not checked."""
    if "seed" not in r:
        return []
    bad = []

    def eq(name, got, exp):
        if got != exp:
            bad.append(f"{name}: {got!r}, registered {exp!r}")
    eq("seed", r.get("seed"), want["seed"])
    eq("model", r.get("model"), want["model"])
    if part == "scale":
        eq("world", r.get("world"), want["world"])
        eq("drones", r.get("n"), want["n"])
        eq("design", r.get("design"), want["design"])
        eq("reply budget", (r.get("engine") or {}).get("max_output_tokens"), 700)
        eq("thinking", (r.get("engine") or {}).get("thinking"), 0 if want["model"] == G25 else None)
    elif part == "disrupt":
        eq("mission", r.get("mission"), want["mission"])
        eq("design", r.get("org"), want["design"])
        eq("non-default engine settings", r.get("engine"), None)       # rescueenv/run.py records them only if changed
    else:
        eq("mission", r.get("mission"), f"rt-{want['world']}-{want['n']}")
        eq("design", r.get("design"), want["design"])
        eq("condition", r.get("condition"), "realistic")
        eq("reply budget", (r.get("engine") or {}).get("max_output_tokens"), 32768)
        eq("call speed", (r.get("constraints") or {}).get("speed"), [2.78, 18300.0, 86.0])
    return bad


def inventory(new: Store, seeds_of: dict) -> dict:
    """Stored and missing episodes of the plan, the replies' reading failures and the recorded settings, by part."""
    plan = []
    for s in seeds_of["T2"]:
        plan += [("scale", new.scale(m, w, n, d, s), {"seed": s, "model": m, "world": w, "n": n, "design": d})
                 for m in FLASH for w in SCALE_WORLDS for n in (8, 128) for d in (COORD, THR, NSW_NEIGHBOUR)]
    for s in seeds_of["T4"]:
        plan += [("disrupt", new.disrupt(m, mi, d, s), {"seed": s, "model": m, "mission": mi, "design": d})
                 for m in FLASH for mi in ("rescue-clustered", "rescue-basefail", "rescue-blackout")
                 for d in (COORD, NSW_NETWORK)]
    for s in seeds_of["T6"]:
        plan += [("realtime", new.realtime(w, n, d, s), {"seed": s, "model": ARGON, "world": w, "n": n, "design": d})
                 for w in RT_WORLDS for n in RT_SIZES for d in (COORD, NSW_ARGON)]
    out = {}
    for part, p, want in plan:
        b = out.setdefault(part, {"planned": 0, "stored": 0, "calls": 0, "parse_failures": 0, "order_failures": 0,
                                  "settings_problems": []})
        b["planned"] += 1
        r = read(p)
        if r is not None:
            b["stored"] += 1
            llm = r.get("llm") or {}
            for k in ("calls", "parse_failures", "order_failures"):
                b[k] += int(llm.get(k) or 0)
            b["settings_problems"] += [f"{p.relative_to(new.root)}: {x}" for x in settings_problems(part, r, want)]
    return out


def spend(root: Path = None) -> dict:
    p = (root or NEW) / "spend.jsonl"
    if not p.exists():
        return {}
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    eps = pd.DataFrame([r for r in rows if r.get("row") == "episode"])
    if not len(eps):
        return {}
    g = eps.groupby(["stage", "part", "model", "n", "design"]).agg(
        episodes=("list_usd", "size"), list_usd=("list_usd", "mean"), list_max=("list_usd", "max"),
        calls=("calls", "mean"), wall_min=("wall_s", lambda x: float(np.mean(x)) / 60.0)).reset_index()
    main = eps[eps.stage == "main"]
    return {"by_cell": g.to_dict("records"), "api_usd_episode_rows": float(eps.api_usd.sum()),
            "list_usd_episode_rows": float(eps.list_usd.sum()),
            "main_replies_cut_off": int(main.truncated.sum()) if len(main) else 0,
            "main_calls": int(main.calls.sum()) if len(main) else 0,
            "main_calls_from_cache": int(main.cached.sum()) if len(main) else 0,
            "main_api_failures": int(main.api_failures.sum()) if len(main) else 0}


# ----------------------------------------------------------------------------- report
def f1(x) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:+.1f}"


def pf(p) -> str:
    if p is None or not np.isfinite(p):
        return "-"
    return f"{p:.4f}" if p >= 0.0001 else f"{p:.1e}"


def signs(r: dict) -> str:
    """'11 of 14 (2 zero)': units with the registered sign, and those that are zero."""
    return f"{r['same_sign']} of {r['n']}" + (f" ({r['zero']} zero)" if r.get("zero") else "")


def reading(t: str, R: dict) -> str:
    """Which rows of the registration's decision rule (section 7) apply to a comparison, with the numbers they call for."""
    r, o, q = R["new"][t], R["orig"][t], R["pooled"][t]
    d = TESTS[t][1]
    est = lambda x: f"{f1(x['mean'])} [{f1(x['t_lo'])}, {f1(x['t_hi'])}] over {x['n']} instances"   # noqa: E731
    models = "" if t == "T6" else (" It says that the replication used the two Gemini Flash-Lite models and gives the "
                                   f"original estimate for those two ({f1(o['mean'])}).")
    excl = r["n"] > 1 and (r["t_lo"] > 0 or r["t_hi"] < 0)
    if r["n"] > 1 and r["mean"] * d < 0 and excl:
        out = (f"**opposite sign** with a t interval that excludes zero ({est(r)}): the claim is withdrawn and the "
               "reversal is reported in the Results.")
    elif r["holds"]:
        out = (f"**replicates**: the sentence stays; the text adds that the result was replicated on the new seeds "
               f"({est(r)}) and gives the pooled estimate ({est(q)})." + models)
    elif q["holds"]:
        out = (f"**does not replicate, but holds on the pooled seeds**: the main text says at the sentence that carries "
               f"the number that on the new seeds the difference was {est(r)}, that it did not pass the registered "
               f"criteria on the new seeds alone, and gives the pooled estimate ({est(q)}); the number leaves the "
               "abstract or the abstract is reworded to what the pooled estimate supports.")
    else:
        out = (f"**does not replicate and does not hold on the pooled seeds**: reported as not replicated with both "
               f"estimates (new {est(r)}; pooled {est(q)}); the claim is withdrawn from the abstract and from the main "
               "findings.")
    if r["n"] > 1 and not (r["t_lo"] <= o["mean"] <= r["t_hi"]):
        gap = d * (o["mean"] - q["mean"])
        out += (f" **The original same-model estimate ({f1(o['mean'])}) lies outside the new seeds' interval**: the "
                f"text gives the pooled estimate ({est(q)}) as the best estimate and says that the original seeds "
                f"{'overstated' if gap > 0 else 'understated'} it by {abs(gap):.1f} points.")
    return out


def stat_row(t: str, r: dict, what: str) -> str:
    return (f"| {t} | {what} | {r['n']} | {f1(r['mean'])} | [{f1(r['t_lo'])}, {f1(r['t_hi'])}] | "
            f"{f1(r.get('min'))} to {f1(r.get('max'))} | {signs(r)} | {pf(r['t_one'])} | "
            f"{pf(r['holm_t_one'])} | {pf(r['perm_one'])} | {pf(r['holm_perm_one'])} | {pf(r['perm_two'])} | "
            f"{pf(r['holm_perm_two'])} | {'**holds**' if r['holds'] else '**does not hold**'} |")


def summary(B: dict, complete: bool) -> str:
    R = B["tests"]
    head = ("| test | seeds | units | mean | 95% t interval | range of units | units with the registered sign | "
            "t, one-sided P | Holm | sign-flip, one-sided P | Holm | sign-flip, two-sided P | Holm | registered criteria |")
    L = ["# Round 14, experiment X-4: the headline comparisons on new seeds", "",
         "Registration: `paper_nc/notes/prereg_r14_x4.md`. Runner: `scripts/r14_x4_run.py`. This file is written by "
         "`scripts/r14_x4.py` from the stored episodes (`cells.csv`, `units.csv`, `results.json` hold the numbers).", ""]
    if not complete:
        L += ["**The run is not complete**: " + "; ".join(
            f"{k} {v['stored']} of {v['planned']} episodes" for k, v in B["episodes"].items())
            + ". The tables below use the complete world instances only and are not the registered result.", ""]
    L += ["Values are percentage points of victims rescued (T1: points per doubling of the team). Unit: a world instance "
          "(world type and seed), the mean over the models that ran on it. New seeds: 140400 to 140406 for the scale and "
          "real-time comparisons (two world types) and 140400 to 140413 for the eight-drone comparisons T4 and T5 (one "
          "world type; amendment A1), 14 instances each. One-sided P values are in the registered direction; Holm over "
          "the six comparisons, separately for each method.", "",
          "## The comparisons", ""]
    for t, (lab, d, unit, ms) in TESTS.items():
        L.append(f"- **{t}** {lab} ({unit}; registered direction {'above' if d > 0 else 'below'} 0). Manuscript: {ms}.")
    L += ["", "## Replication: the new seeds alone (registered primary analysis)", "", head, "|" + "---|" * 14]
    for t in TESTS:
        L.append(stat_row(t, R["new"][t], "new"))
    L += ["", "Verdicts:", ""]
    for t in TESTS:
        r, o, q = R["new"][t], R["orig"][t], R["pooled"][t]
        inside = (r["n"] > 1 and r["t_lo"] <= o["mean"] <= r["t_hi"])
        pooled = (f" Pooled with the original seeds: {f1(q['mean'])} [{f1(q['t_lo'])}, {f1(q['t_hi'])}] over {q['n']} "
                  f"instances; the registered criteria {'hold' if q['holds'] else 'do not hold'} on the pooled seeds.")
        if r["holds"]:
            L.append(f"- **{t} replicated**: {f1(r['mean'])} [{f1(r['t_lo'])}, {f1(r['t_hi'])}] over {r['n']} new world "
                     f"instances; the original seeds, same models, gave {f1(o['mean'])}, which lies "
                     f"{'inside' if inside else 'outside'} the new interval." + pooled)
        else:
            L.append(f"- **{t} did not replicate**: {f1(r['mean'])} [{f1(r['t_lo'])}, {f1(r['t_hi'])}] over {r['n']} new "
                     f"world instances ({'; '.join(r['fails'])}); the original seeds, same models, gave {f1(o['mean'])}"
                     + (f", which lies {'inside' if inside else 'outside'} the new interval." if r["n"] > 1 else ".")
                     + pooled)
    L += ["", "## Reading by the registered decision rule (registration, section 7)", ""]
    for t in TESTS:
        L.append(f"- **{t}** {reading(t, R)}")
    L += ["", "Whatever the reading, the limits of the registration's section 12 are stated with it: the replication "
          "covers two of the three (T1 to T4) or four (T5) models behind the manuscript's numbers.",
          "", "## The original seeds with the same models (reference) and the pooled seeds", "", head, "|" + "---|" * 14]
    for t in TESTS:
        L.append(stat_row(t, R["orig"][t], "original " + ", ".join(str(s) for s in ORIG_SEEDS[t])))
        L.append(stat_row(t, R["pooled"][t], "pooled"))
    notes = [f"{t}, {lab}: {'; '.join(R[k][t]['fails'])}" for t in TESTS for k, lab in (("orig", "original seeds alone"),
                                                                                      ("pooled", "pooled"))
             if not R[k][t]["holds"]]
    L += ["", ("Criteria not met in this table: " + ". ".join(notes) + ". The original seeds alone are three to six "
               "world instances, with which the exact test cannot pass Holm over six comparisons (the limit that "
               "analysis A3 found)." if notes else "Every row of this table meets the four criteria.")]
    L += ["", "By model, mean of the paired differences (points):", ""]
    for t in TESTS:
        bn, bo = R["new"][t]["by_model"], R["orig"][t]["by_model"]
        L.append(f"- {t}: new " + (", ".join(f"{MLAB[m]} {f1(v)}" for m, v in bn.items()) or "-")
                 + "; original " + ", ".join(f"{MLAB[m]} {f1(v)}" for m, v in bo.items()) + ".")
    L += ["", "Sensitivity (not the registered unit): every combination of model, world and seed as a unit, new seeds.",
          "", "| test | cells | mean | 95% t interval | cells with the registered sign | sign-flip, two-sided P |",
          "|---|---|---|---|---|---|"]
    for t in TESTS:
        c = R["new"][t]["cells"]
        if c:
            L.append(f"| {t} | {c['n']} | {f1(c['mean'])} | [{f1(c['t_lo'])}, {f1(c['t_hi'])}] | {signs(c)} | "
                     f"{pf(c['perm_two'])} |")
    af = R["new"]["T6"].get("api_failures") or {"calls": 0, "instances": [], "without_them": None}
    if af["calls"]:
        w = af["without_them"]
        L += ["", f"Registered sensitivity for T6: {af['calls']} Argon calls failed at the API's limits, in the instances "
              f"{', '.join(af['instances'])}; without these instances T6 is {f1(w['mean'])} [{f1(w['t_lo'])}, "
              f"{f1(w['t_hi'])}] over {w['n']} instances (sign-flip, one-sided P = {pf(w['perm_one'])})."]
    else:
        L += ["", "Registered sensitivity for T6: no Argon call failed at the API's limits, so there is nothing to "
              "leave out."]
    D = B["descriptive"]
    L += ["", "## Descriptive outcomes (registered, no test)", "",
          "Victims rescued (%), mean of the two worlds' means over seeds (real time: mean over worlds and seeds).", "",
          "| seeds | drones | design | model | rescued (%) |", "|---|---|---|---|---|"]
    for r in D["rates"]:
        L.append(f"| {'new' if r['source'] == 'new' else 'original 0-2'} | {r['drones']} | {r['design']} | {r['model']} | "
                 f"{r['rescued']:.1f} |")
    L += ["", "Secondary contrasts over world instances (points; mean and 95% t interval; no test in the family).", "",
          "| contrast | new: units | new | original: units | original |", "|---|---|---|---|---|"]
    for name, r in D["secondary"].items():
        a, b = r["new"], r["orig"]
        L.append(f"| {name} | {a['n']} | {f1(a['mean'])} [{f1(a['t_lo'])}, {f1(a['t_hi'])}] | {b['n']} | "
                 f"{f1(b['mean'])} [{f1(b['t_lo'])}, {f1(b['t_hi'])}] |")
    L += ["", "## Episodes, replies and spend", "",
          "| part | planned | stored | calls | replies that could not be read | orders that could not be read |",
          "|---|---|---|---|---|---|"]
    for k, v in B["episodes"].items():
        L.append(f"| {k} | {v['planned']} | {v['stored']} | {v['calls']:,} | {v['parse_failures']:,} | "
                 f"{v['order_failures']:,} |")
    probs = [x for v in B["episodes"].values() for x in v["settings_problems"]]
    L += ["", ("Every stored episode records the registered cell, seed, model and settings."
               if not probs else "**Episodes whose recorded settings differ from the registration**: " + "; ".join(probs))]
    if B["missing"]:
        L += ["", f"Cells of the plan without all their episodes ({len(B['missing'])}): "
              + "; ".join(sorted({f"{m['test']} {MLAB.get(m['model'], m['model'])} {m['world']} s{m['seed']}"
                                  for m in B["missing"]})[:60]) + "."]
    sp = B.get("spend") or {}
    if sp:
        L += ["", f"Ledger (`spend.jsonl`): episode rows US${sp['api_usd_episode_rows']:.2f} of uncached calls, "
              f"US${sp['list_usd_episode_rows']:.2f} at list price; total by the ledger rule US${sp['total']:.2f} of "
              f"the US$150 cap. Main run: {sp['main_replies_cut_off']:,} replies cut off at the reply budget, "
              f"{sp['main_api_failures']:,} calls failed at the API's limits, {sp['main_calls_from_cache']:,} of "
              f"{sp['main_calls']:,} calls were answered from the call cache (an episode whose first prompts and call "
              "seeds equal another's: the eight-drone missions share their first time steps on a seed, and the "
              "eight-drone simple scale world is the standard mission).", "",
              "| stage | part | model | drones | design | episodes | list price per episode (US$) | largest | calls | "
              "wall time (min) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in sp["by_cell"]:
            L.append(f"| {r['stage']} | {r['part']} | {MLAB.get(r['model'], r['model'])} | {r['n']} | {r['design']} | "
                     f"{r['episodes']} | {r['list_usd']:.4f} | {r['list_max']:.4f} | {r['calls']:.0f} | "
                     f"{r['wall_min']:.1f} |")
    return "\n".join(L) + "\n"


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


# ----------------------------------------------------------------------------- self-test
def selftest():
    # 1. the exact test against brute force, and against the round-14 analysis A3 where its script is present
    rng = np.random.default_rng(0)
    for n in (3, 5, 7, 10):
        v = rng.normal(1.0, 2.0, n)
        pats = np.array(list(itertools.product([1.0, -1.0], repeat=n)))
        m = pats @ v / n
        s = signflip(v, +1)
        assert abs(s["perm_one"] - (m >= v.mean() - 1e-9).mean()) < 1e-12
        assert abs(s["perm_two"] - (np.abs(m) >= abs(v.mean()) - 1e-9).mean()) < 1e-12
    assert signflip([1, 2, 3, 4, 5, 6, 7], +1)["perm_one"] == 1 / 128 and signflip([1, 2, 3, 4, 5, 6, 7], -1)["perm_one"] == 1.0
    assert signflip([-1, -2, -3, 0, -5, -6, -7], -1)["perm_one"] == 2 / 128
    u = unit_stats([-10.0, -12.0, -8.0, -11.0, -9.0, -13.0, -7.0], -1)
    assert abs(u["mean"] + 10) < 1e-12 and u["t_hi"] < 0 and u["same_sign"] == 7 and u["perm_two"] == 2 / 128
    tt = stats.ttest_1samp(u["values"], 0.0, alternative="less")
    assert abs(tt.pvalue - u["t_one"]) < 1e-12
    assert holm([0.01, 0.04, 0.03, 0.5]) == [0.04, 0.09, 0.09, 0.5]
    z = unit_stats([5.3e-15, 1.0, 2.0, -1.0, 0.0], +1)                # amendment A2: a float residue has no sign
    assert z["same_sign"] == 2 and z["zero"] == 2 and signs(z) == "2 of 5 (2 zero)"
    a3 = ROOT / "experiments/review_r14/a3_per_seed.py"
    if a3.exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location("a3_per_seed", a3)
        A3 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(A3)
        for n in (5, 6, 12):
            v = rng.normal(-1.0, 1.5, n)
            mine, theirs = signflip(v, int(np.sign(v.mean()))), A3.signflip(v)
            assert abs(mine["perm_two"] - theirs["p_two_sided"]) < 1e-12
            assert abs(mine["perm_one"] - theirs["p_one_sided"]) < 1e-12
            x, y = unit_stats(v, -1), A3.unit_test(v)
            assert abs(x["t_lo"] - y["t_lo"]) < 1e-9 and abs(x["t_hi"] - y["t_hi"]) < 1e-9
    # 2. the manuscript's numbers from the stored episodes (the loaders read the episodes the manuscript used)
    M = manuscript_numbers()
    want = {"T2": -37.9, "T3": -37.6, "T4": -17.8, "T5": 24.1, "T6": 25.0, "T1_five_sizes_three_models": -10.0}
    for k, v in want.items():
        assert round(M[k], 1) == v, (k, M[k])
    assert round(M["rates"]["coordinator, 128 drones, three models"], 1) == 41.3
    assert round(M["rates"]["response-threshold drones, 128 drones, three models"], 1) == 79.2
    assert round(M["rates"]["NatureSwarm, 128 drones, three models"], 1) == 78.9
    # 3. planted episodes in the runner's layout: units, verdicts, pooling and the missing-cell rule
    tmp = Path(tempfile.mkdtemp(prefix="r14_x4_selftest_"))
    try:
        st = Store("new", tmp)
        g = np.random.default_rng(1)

        def put(p: Path, x: float):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"result": {"score": float(np.clip(x, 0, 1))},
                                     "llm": {"calls": 10, "parse_failures": 0, "order_failures": 1}}))
        for s in DISRUPT_SEEDS:
            for m in FLASH:
                for mi, c, nsw in (("rescue-clustered", 0.85, 0.80), ("rescue-basefail", 0.85, 0.80),   # no loss planted
                                   ("rescue-blackout", 0.60, 0.80)):
                    put(st.disrupt(m, mi, COORD, s), c + g.normal(0, 0.05))
                    put(st.disrupt(m, mi, NSW_NETWORK, s), nsw + g.normal(0, 0.03))
        for s in NEW_SEEDS:
            for m in FLASH:
                for w in SCALE_WORLDS:
                    put(st.scale(m, w, 8, COORD, s), 0.85 + g.normal(0, 0.03))
                    put(st.scale(m, w, 8, THR, s), 0.80 + g.normal(0, 0.03))
                    put(st.scale(m, w, 8, NSW_NEIGHBOUR, s), 0.80 + g.normal(0, 0.03))
                    put(st.scale(m, w, 128, COORD, s), 0.50 + g.normal(0, 0.03))
                    put(st.scale(m, w, 128, THR, s), 0.80 + g.normal(0, 0.03))
                    put(st.scale(m, w, 128, NSW_NEIGHBOUR, s), 0.80 + g.normal(0, 0.03))
            for w in RT_WORLDS:
                for n in RT_SIZES:
                    put(st.realtime(w, n, COORD, s), 0.70 + g.normal(0, 0.05))
                    put(st.realtime(w, n, NSW_ARGON, s), 0.97)
        B = build(tmp)
        N = B["tests"]["new"]
        assert [N[t]["n"] for t in TESTS] == [14, 14, 14, 14, 14, 14], [N[t]["n"] for t in TESTS]
        assert N["T4"]["units"][-1] == f"rescue-clustered s{DISRUPT_SEEDS[-1]}" and len(set(N["T5"]["units"])) == 14
        assert N["T2"]["units"][-1] == f"simple s{NEW_SEEDS[-1]}" and N["T6"]["units"][-1] == f"rt-wildfire s{NEW_SEEDS[-1]}"
        assert all(N[t]["holds"] for t in ("T1", "T2", "T3", "T5", "T6")), {t: N[t]["fails"] for t in TESTS}
        assert not N["T4"]["holds"] and N["T4"]["fails"], "a planted null must not replicate"
        assert abs(N["T2"]["mean"] + 30) < 3 and abs(N["T1"]["mean"] + 8.75) < 1.5 and abs(N["T6"]["mean"] - 27) < 4
        P = B["tests"]["pooled"]
        assert [P[t]["n"] for t in TESTS] == [20, 20, 20, 19, 17, 20]
        assert not B["missing"] and all(v["stored"] == v["planned"] for v in B["episodes"].values())
        assert [B["episodes"][k]["planned"] for k in ("scale", "disrupt", "realtime")] == [168, 168, 56]
        summary(B, True)
        assert "replicates" in reading("T2", B["tests"]) and "does not replicate" in reading("T4", B["tests"])
        assert N["T6"]["api_failures"]["calls"] == 0
        pth = st.realtime("wildfire", 64, COORD, NEW_SEEDS[2])           # one call failed at the API's limits
        rec = json.loads(pth.read_text())
        rec["calls"] = [[1000, 200, 50, "STOP", 0, 9.0, 0.004, 32768], [0, 0, 0, "API_TIMEOUT", 0, 0.0, 0.0, 32768]]
        pth.write_text(json.dumps(rec))
        A = build(tmp)["tests"]["new"]["T6"]["api_failures"]
        assert A["calls"] == 1 and A["instances"] == [f"rt-wildfire s{NEW_SEEDS[2]}"] and A["without_them"]["n"] == 13
        assert not any(v["settings_problems"] for v in B["episodes"].values())
        q = st.realtime("clustered", 32, COORD, NEW_SEEDS[1])            # an episode stored with another reply budget
        rec = json.loads(q.read_text())
        rec.update(seed=NEW_SEEDS[1], model=ARGON, mission="rt-clustered-32", design=COORD, condition="realistic",
                   engine={"max_output_tokens": 2000}, constraints={"speed": [2.78, 18300.0, 86.0]})
        q.write_text(json.dumps(rec))
        pr = build(tmp)["episodes"]["realtime"]["settings_problems"]
        assert len(pr) == 1 and "reply budget" in pr[0], pr
        st.scale(G31, "complex", 128, THR, NEW_SEEDS[0]).unlink()        # one episode missing
        B2 = build(tmp)
        N2 = B2["tests"]["new"]
        assert [N2[t]["n"] for t in TESTS] == [13, 13, 14, 14, 14, 14] and len(B2["missing"]) == 2
        st.disrupt(G25, "rescue-blackout", COORD, DISRUPT_SEEDS[9]).unlink()     # an added seed without one episode
        N3 = build(tmp)["tests"]["new"]
        assert [N3[t]["n"] for t in TESTS] == [13, 13, 14, 14, 13, 14]
        summary(B2, False)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("self-test passed; the manuscript's numbers from the stored episodes:", json.dumps(jsonable(M), indent=1))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--allow-incomplete", action="store_true", help="write the summary although episodes are missing")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    B = build()
    complete = all(v["stored"] == v["planned"] for v in B["episodes"].values())
    sp = spend()
    if sp:
        sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
        import nc_frontier_span_run as FSR
        sp["total"] = FSR.ledger_total(NEW / "spend.jsonl")
    B["spend"] = sp
    text = summary(B, complete)
    print(text)
    if a.no_write or (not complete and not a.allow_incomplete):
        if not complete and not a.no_write:
            print("not written: the run is incomplete (use --allow-incomplete to write an interim summary)")
        return
    NEW.mkdir(parents=True, exist_ok=True)
    (NEW / "summary.md").write_text(text)
    B["cells"].to_csv(NEW / "cells.csv", index=False)
    B["units"].to_csv(NEW / "units.csv", index=False)
    (NEW / "results.json").write_text(json.dumps(jsonable({
        "tests": B["tests"], "descriptive": B["descriptive"], "episodes": B["episodes"], "missing": B["missing"],
        "spend": B["spend"], "manuscript_numbers": manuscript_numbers(), "complete": complete}), indent=1))


if __name__ == "__main__":
    main()
