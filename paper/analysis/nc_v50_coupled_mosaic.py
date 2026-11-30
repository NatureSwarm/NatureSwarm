#!/usr/bin/env python3
"""Analysis of v50 S6 'mosaic-coupled-districts' (registrations/prereg_v50_mosaic-coupled-districts.md).

Episodes: experiments/nc/v50/mosaic-coupled-districts/episodes (held-out seeds 5010-5014; arms hierarchy, centre-tool,
threshold2-v2, mosaic-11101-con-f0, adaptive; the two planners without a model; Gemini 2.5 Flash-Lite and Gemini 3.1
Flash-Lite carry the tests, gpt-oss 20B is descriptive). Statistics as the coupled study (scripts/nc_coupled.py,
scripts/nc_span.py: cluster bootstrap over world instances, mixed model with the t reference, Holm within each method).

Primary, 64 drones (Holm over the four, within each method):
  M1  slope on c of (adaptive Mosaic - better district-local design) > 0       (20 series: 2 worlds x 5 seeds x 2 models)
  M2  c = 0.75: adaptive Mosaic - raw-report coordinator > 0                    (20 series)
  M3  c = 0.75: adaptive Mosaic (models averaged) - greedy planner, two-sided   (10 cells)
  M4  c = 0.75: adaptive Mosaic - coordinator with the planner tool, two-sided  (20 series)
The better district-local design L is, per (world, c, model, seed), the higher of threshold drones (same model) and the
district-bound planner. Only complete seed blocks enter the tests (at least three are needed).

Appends '## v50 S6: Mosaic in coupled districts on new seeds (pre-registered)' at the end of experiments/RESULTS_NC.md
(re-read just before writing; append mode; nothing is written if the section is already there), writes results.json and
summary.md in the study directory.

  python3 scripts/nc_v50_coupled_mosaic.py [--boot 10000] [--sboot 4000] [--no-md] [--print]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_coupled as NCA  # noqa: E402
import nc_span as NS  # noqa: E402
import nc_v50_coupled_mosaic_run as R  # noqa: E402
from natureswarm.rescueenv import coupled as CW  # noqa: E402

HEAD = "## v50 S6: Mosaic in coupled districts on new seeds (pre-registered)"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
OUT = R.OUT
RAW, TOOL, THR, MCON, ADAPT = "hierarchy", "centre-tool", "threshold2-v2", "mosaic-11101-con-f0", "adaptive"
PLAN, DPLAN, LOCAL = CW.PLAN, CW.DPLAN, "LOCAL"
GEM = list(R.GEMINI)
CS = list(R.CS)
DLAB = {RAW: "raw-report coordinator", TOOL: "coordinator with planner tool", THR: "threshold drones",
        MCON: "Mosaic, neighbour-only, no fading", ADAPT: "adaptive Mosaic", PLAN: "greedy planner",
        DPLAN: "district-bound planner", LOCAL: "better district-local design"}
s3, f3, pfmt, md_table, civ = NCA.s3, NCA.f3, NCA.pfmt, NCA.md_table, NCA.civ


# ----------------------------------------------------------------------------- data
def load(path: Path = None) -> pd.DataFrame:
    keep = NS.DATA
    NS.DATA = path or R.EPIS
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df, _ = NS.load()
    finally:
        NS.DATA = keep
    if not len(df):
        return df
    df = df[(df.env == "rescue")].copy()
    wc = df.world.map(CW.parse_world)
    df["world"], df["c"] = [x[0] for x in wc], [x[1] for x in wc]
    df["inst"] = df.world + "|" + df.seed.astype(str)
    return df


def complete_seeds(df: pd.DataFrame, models=None) -> list:
    """Seeds whose block is complete: every Gemini arm cell and both planners (2 worlds x 2 sizes x 4 couplings)."""
    models = models or GEM
    out = []
    for s in sorted(df.seed.unique()):
        d = df[df.seed == s]
        ok = all(len(d[(d.model == m) & (d.design == a)]) == 16 for m in models for a in R.LLM_DESIGNS)
        ok = ok and all(len(d[(d.model == R.PLANNER) & (d.design == a)]) == 16 for a in R.V.PLANNERS)
        if ok:
            out.append(int(s))
    return out


def with_local(df: pd.DataFrame) -> pd.DataFrame:
    """Rows LOCAL: per (world, c, n, model, seed) the higher of threshold drones (same model) and the district-bound
    planner (no model)."""
    P = df[(df.model == R.PLANNER) & (df.design == DPLAN)].set_index(["world", "c", "n", "seed"]).score
    rows = []
    for _, r in df[df.design == THR].iterrows():
        k = (r.world, r.c, r.n, r.seed)
        if k in P.index:
            rows.append({"env": "rescue", "world": r.world, "c": r.c, "n": r.n, "model": r.model, "seed": r.seed,
                         "design": LOCAL, "score": max(float(r.score), float(P.loc[k])), "inst": r.inst,
                         "auc": np.nan})
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True) if rows else df


def wide(df, n, models, value="score"):
    D = df[(df.n == n) & df.model.isin(models)]
    return D.pivot_table(index=["world", "c", "model", "seed"], columns="design", values=value, aggfunc="mean")


def planner_by_cell(df, n, design, value="score") -> dict:
    D = df[(df.n == n) & (df.model == R.PLANNER) & (df.design == design)]
    return D.groupby(["world", "c", "seed"])[value].mean().to_dict()


def _slope(cs, ys):
    return float(np.polyfit(np.asarray(cs, float), np.asarray(ys, float), 1)[0])


def series(df, n, a, b, models, value="score", world=None) -> pd.DataFrame:
    """Per series (world, model, seed): slope on c of a - b (b None: a alone)."""
    W = wide(df, n, models, value)
    cols = ["world", "model", "seed", "value"]
    if a not in W or (b is not None and b not in W):
        return pd.DataFrame(columns=cols)
    v = (W[a] - (W[b] if b is not None else 0.0)).dropna()
    out = []
    for (w, m, s), g in v.groupby(level=["world", "model", "seed"]):
        if world is not None and w != world:
            continue
        cs = g.index.get_level_values("c").to_numpy()
        if len(cs) >= 3:
            out.append({"world": w, "model": m, "seed": s, "value": _slope(cs, g.to_numpy())})
    return pd.DataFrame(out, columns=cols)


def cells(df, n, c, a, b, models, value="score", world=None) -> pd.DataFrame:
    W = wide(df, n, models, value)
    cols = ["world", "model", "seed", "value"]
    if a not in W or b not in W:
        return pd.DataFrame(columns=cols)
    v = (W[a] - W[b]).dropna()
    v = v[np.isclose(v.index.get_level_values("c"), c)]
    out = v.reset_index().rename(columns={0: "value"})[cols]
    return (out[out.world == world] if world is not None else out).reset_index(drop=True)


def planner_cells(df, n, c, a, planner, models, value="score", world=None) -> pd.DataFrame:
    """Per cell (world, seed): mean over models of a minus the planner (no model)."""
    A = df[(df.n == n) & (df.design == a) & df.model.isin(models)].groupby(["world", "c", "seed"])[value].mean().to_dict()
    B_ = planner_by_cell(df, n, planner, value)
    ks = sorted(k for k in set(A) & set(B_) if np.isclose(k[1], c) and (world is None or k[0] == world))
    return pd.DataFrame([{"world": w, "seed": s, "model": "x", "value": A[(w, cc, s)] - B_[(w, cc, s)]}
                         for w, cc, s in ks], columns=["world", "seed", "model", "value"])


def planner_series(df, n, a, planner, models, value="score", world=None) -> pd.DataFrame:
    A = df[(df.n == n) & (df.design == a) & df.model.isin(models)].groupby(["world", "c", "seed"])[value].mean().to_dict()
    B_ = planner_by_cell(df, n, planner, value)
    out = []
    for w in ("simple", "complex"):
        if world is not None and w != world:
            continue
        for s in sorted({k[2] for k in A if k[0] == w}):
            cs = [c for c in CS if (w, c, s) in A and (w, c, s) in B_]
            if len(cs) >= 3:
                out.append({"world": w, "seed": s, "model": "x",
                            "value": _slope(cs, [A[(w, c, s)] - B_[(w, c, s)] for c in cs])})
    return pd.DataFrame(out, columns=["world", "seed", "model", "value"])


# ----------------------------------------------------------------------------- tests
def verdict(ha, hb, est, alt):
    if ha is None or hb is None or not np.isfinite(ha):
        return "-"
    if alt == "two":
        if ha < 0.05 and hb < 0.05:
            return "supported (" + ("positive" if est > 0 else "negative") + ")"
        return "bootstrap only (" + ("positive" if est > 0 else "negative") + ")" if ha < 0.05 else "not supported"
    right = est > 0 if alt == "greater" else est < 0
    if ha < 0.05 and hb < 0.05 and right:
        return "supported"
    return "bootstrap only" if (ha < 0.05 and right) else "not supported"


def tests(df, n, models, B, world=None, tag="") -> list:
    T = [("M1" + tag, "slope on c of (adaptive Mosaic - better district-local design) > 0", "series", "greater",
          series(df, n, ADAPT, LOCAL, models, world=world)),
         ("M2" + tag, "c = 0.75: adaptive Mosaic - raw-report coordinator > 0", "cells", "greater",
          cells(df, n, 0.75, ADAPT, RAW, models, world=world)),
         ("M3" + tag, "c = 0.75: adaptive Mosaic (models averaged) - greedy planner, two-sided", "cells", "two",
          planner_cells(df, n, 0.75, ADAPT, PLAN, models, world=world)),
         ("M4" + tag, "c = 0.75: adaptive Mosaic - coordinator with the planner tool, two-sided", "cells", "two",
          cells(df, n, 0.75, ADAPT, TOOL, models, world=world))]
    res = [NCA.run_test(d, alt, B) for _, _, _, alt, d in T]
    pa = NS.holm([r["p_a"] if r else np.nan for r in res])
    pb = NS.holm([r["p_b"] if r else np.nan for r in res])
    return [{"test": i, "text": t, "unit": u, "alt": alt, "data": d, "r": r, "holm_a": ha, "holm_b": hb,
             "verdict": verdict(ha, hb, r["est"], alt) if r else "not run"}
            for (i, t, u, alt, d), r, ha, hb in zip(T, res, pa, pb)]


def secondary(df, B) -> list:
    out = []
    for w in ("simple", "complex"):                                          # S2 per world
        for p in tests(df, 64, GEM, B, world=w):
            out.append((f"S2-{p['test']}-{w}", f"64 drones, {w} world: {p['text']}", p["unit"], p["alt"], p["data"]))
    for p in tests(df, 32, GEM, B):                                          # S1 at 32 drones
        out.append((f"S1-{p['test']}-32", f"32 drones: {p['text']}", p["unit"], p["alt"], p["data"]))
    for n in (64, 32):
        out.append((f"S3-slope-{n}", f"{n} drones: slope on c of (adaptive - neighbour-only Mosaic without fading), "
                    "two-sided", "series", "two", series(df, n, ADAPT, MCON, GEM)))
        out.append((f"S3-c75-{n}", f"{n} drones, c = 0.75: adaptive - neighbour-only Mosaic without fading, two-sided",
                    "cells", "two", cells(df, n, 0.75, ADAPT, MCON, GEM)))
        out.append((f"S3-c0-{n}", f"{n} drones, c = 0: adaptive - neighbour-only Mosaic without fading, two-sided",
                    "cells", "two", cells(df, n, 0.0, ADAPT, MCON, GEM)))
        out.append((f"S4-THR-slope-{n}", f"{n} drones: slope on c of (adaptive - threshold drones)", "series", "two",
                    series(df, n, ADAPT, THR, GEM)))
        out.append((f"S4-THR-c75-{n}", f"{n} drones, c = 0.75: adaptive - threshold drones", "cells", "two",
                    cells(df, n, 0.75, ADAPT, THR, GEM)))
        out.append((f"S4-DPLAN-slope-{n}", f"{n} drones: slope on c of (adaptive - district-bound planner), models "
                    "averaged", "series", "two", planner_series(df, n, ADAPT, DPLAN, GEM)))
        out.append((f"S4-DPLAN-c75-{n}", f"{n} drones, c = 0.75: adaptive - district-bound planner, models averaged",
                    "cells", "two", planner_cells(df, n, 0.75, ADAPT, DPLAN, GEM)))
    return [(i, t, u, alt, NCA.run_test(d, alt, B), d) for i, t, u, alt, d in out]


def crossing(df, n, world, B_unused=None):
    """S5: the coupling at which (adaptive Mosaic - greedy planner), models averaged, changes sign (linear
    interpolation of the cell means over c), or the sign at each end."""
    ds = []
    for c in CS:
        d = planner_cells(df, n, c, ADAPT, PLAN, GEM, world=world)
        ds.append(float(d.value.mean()) if len(d) else np.nan)
    for (c0, c1), (a, b) in zip(zip(CS, CS[1:]), zip(ds, ds[1:])):
        if np.isfinite(a) and np.isfinite(b) and a * b < 0:
            return ds, c0 + (c1 - c0) * a / (a - b)
    return ds, None


# ----------------------------------------------------------------------------- tables
def arm_mean(df, design, n, c, world=None, models=None, value="score"):
    models = [R.PLANNER] if design in (PLAN, DPLAN) else (models or GEM)
    D = df[(df.design == design) & (df.n == n) & df.model.isin(models) & np.isclose(df.c, c)]
    if world is not None:
        D = D[D.world == world]
    return float(D.groupby(["world", "seed", "model"])[value].mean().mean()) if len(D) else np.nan


def score_tables(df) -> list:
    L = ["", "### Mean fraction of victims rescued by arm and coupling (new seeds; Gemini models averaged; planners have "
         "no model)", ""]
    arms = [RAW, TOOL, THR, MCON, ADAPT, PLAN, DPLAN]
    for n in (64, 32):
        for w in ("simple", "complex", None):
            rows = [[DLAB[a]] + [f3(arm_mean(df, a, n, c, w)) for c in CS] +
                    [s3(_slope(CS, [arm_mean(df, a, n, c, w) for c in CS])
                        if all(np.isfinite(arm_mean(df, a, n, c, w)) for c in CS) else np.nan)] for a in arms]
            L += [f"**{n} drones, {w or 'both worlds'}**", ""]
            L += md_table(["design"] + [f"c = {c}" for c in CS] + ["slope on c"], rows) + [""]
    return L


def test_table(title, P) -> list:
    rows = []
    for p in P:
        r = p["r"]
        if r is None:
            continue
        rows.append([p["test"], p["text"], r["units"], s3(r["est"]), f"[{s3(r['lo'])}, {s3(r['hi'])}]",
                     f"[{s3(r['lo2'])}, {s3(r['hi2'])}]", pfmt(r["p_a"]), pfmt(r["p_b"]), pfmt(p["holm_a"]),
                     pfmt(p["holm_b"]), p["verdict"]])
    return ["", f"### {title}", ""] + md_table(
        ["test", "hypothesis", "units", "estimate", "95% CI (a)", "95% CI (b, two-way)", "p (a) bootstrap",
         "p (b) mixed model", "Holm (a)", "Holm (b)", "verdict"], rows) + [""]


def sec_table(title, S) -> list:
    rows = [[i, t, r["units"], s3(r["est"]), f"[{s3(r['lo'])}, {s3(r['hi'])}]", pfmt(r["p_a"]), pfmt(r["p_b"])]
            for i, t, u, alt, r, d in S if r is not None]
    return ["", f"### {title}", ""] + md_table(
        ["id", "quantity", "units", "estimate", "95% CI", "p (a)", "p (b)"], rows) + [""]


def gap_table(df) -> list:
    L = ["", "### Mosaic's position against the planner as c grows (S5)", ""]
    rows = []
    for n in (64, 32):
        for w in ("simple", "complex", None):
            ds, x = crossing(df, n, w)
            rows.append([n, w or "both"] + [s3(d) for d in ds] + [("c = %.2f" % x) if x is not None else "none in 0-0.75"])
    return L + md_table(["drones", "world"] + [f"c = {c}" for c in CS] + ["sign change"], rows) + [""]


def mechanism_table(df, base_dir: Path) -> list:
    """Away share of drone-ticks and cross-district rescue credit, per arm (c = 0.75, 64 drones; Gemini)."""
    rows = []
    for d in [RAW, TOOL, THR, MCON, ADAPT]:
        D = df[(df.design == d) & (df.n == 64) & df.model.isin(GEM) & np.isclose(df.c, 0.75)]
        xs, cr, ho, do = [], [], [], []
        for _, r in D.iterrows():
            f = base_dir / "rescue" / r.model.replace("/", "_") / f"{CW.world_name(r.world, r.c)}-{r.n}" / r.design / f"s{r.seed}.json"
            try:
                x = NCA._extra(f)
            except (OSError, KeyError, ValueError):
                continue
            xs.append(x.get("away", np.nan))
            cr.append(x.get("credit_away", np.nan))
            ho.append(x.get("hot_rescued", np.nan))
            do.append(x.get("donor_rescued", np.nan))
        rows.append([DLAB[d], len(xs), f3(np.nanmean(xs)) if xs else "-", f3(np.nanmean(cr)) if xs else "-",
                     f3(np.nanmean(ho)) if xs else "-", f3(np.nanmean(do)) if xs else "-"])
    return ["", "### Mechanism at 64 drones, c = 0.75 (Gemini models; descriptive)", ""] + md_table(
        ["design", "episodes", "away share of drone-ticks", "rescue credits outside the drone's home district",
         "share rescued in hotspots", "share rescued in donor districts"], rows) + [""]


def cost_table(df) -> list:
    rows = []
    for m in GEM + [R.OSS]:
        for d in [RAW, TOOL, THR, MCON, ADAPT]:
            D = df[(df.model == m) & (df.design == d)]
            if not len(D):
                continue
            rows.append([m, DLAB[d]] + [f"{D[D.n == n].list_cost.mean():.3f}" if len(D[D.n == n]) else "-"
                                        for n in (32, 64)] + [f"{D[D.n == 64].calls.mean():.0f}" if len(D[D.n == 64]) else "-"])
    return ["", "### List price per episode (US$) and calls at 64 drones (S8)", ""] + md_table(
        ["model", "design", "US$ at 32 drones", "US$ at 64 drones", "calls at 64"], rows) + [""]


def stored_table(df) -> list:
    """S7: new-seed against stored-seed (0-2) means of the arms shared with the coupled studies (64 drones)."""
    stored = pd.concat([load(NCA.NC.EPIS), load(ROOT / "experiments/nc/coupled_tool/episodes")], ignore_index=True)
    rows = []
    for d, lab in ((RAW, RAW), (THR, THR), (MCON, MCON), (TOOL, TOOL), (PLAN, PLAN), (DPLAN, DPLAN)):
        for c in (0.25, 0.5, 0.75):
            a = arm_mean(stored[stored.seed.isin([0, 1, 2])], d, 64, c)
            b = arm_mean(df, d, 64, c)
            rows.append([DLAB[d], c, f3(a), f3(b), s3(b - a) if np.isfinite(a) and np.isfinite(b) else "-"])
    return ["", "### New-seed against stored-seed means, 64 drones, Gemini models averaged (S7, descriptive)", ""] + md_table(
        ["design", "c", "stored seeds 0-2", "new seeds", "difference"], rows) + [""]


def spend_table() -> list:
    rows = NCA.NC.ledger_rows(R.LEDGER)
    ep = [r for r in rows if r.get("row") == "episode"]
    tot = sum(float(r.get("api_usd", 0)) for r in rows if r.get("row") in ("episode", "failed_attempt", "adjustment"))
    by = {}
    for r in ep:
        by.setdefault((r["proc"].split("-")[0], r["model"]), [0, 0.0])
        by[(r["proc"].split("-")[0], r["model"])][0] += 1
        by[(r["proc"].split("-")[0], r["model"])][1] += float(r.get("api_usd", 0))
    L = ["", "### Spend (US$, API cost of uncached calls; ledger experiments/nc/v50/mosaic-coupled-districts/spend.jsonl)", ""]
    L += md_table(["stage", "model", "episodes", "US$"], [[k[0], k[1], v[0], f"{v[1]:.2f}"] for k, v in sorted(by.items())])
    return L + ["", f"Total ledger: US${tot:.2f} (cap US$90)", ""]


# ----------------------------------------------------------------------------- build
def build(B: int, SB: int) -> tuple:
    df_all = load()
    seeds = complete_seeds(df_all)
    df = df_all[df_all.seed.isin(seeds)].copy()
    df = with_local(df)
    info = [f"Complete seed blocks entering the tests: {seeds} ({len(seeds)}); the tests need at least three."]
    if len(seeds) < 3:
        info.append("Fewer than three complete blocks: everything below is descriptive.")
    P = tests(df, 64, GEM, B)
    SEC = secondary(df, SB)
    oss_seeds = complete_seeds(df_all, [R.OSS])                      # blocks complete for gpt-oss (descriptive stage)
    oss = tests(with_local(df_all[df_all.seed.isin(oss_seeds)].copy()), 64, [R.OSS], SB, tag="-oss") if oss_seeds else []
    if oss_seeds:
        info.append(f"gpt-oss 20B blocks complete: {oss_seeds} (descriptive).")
    L = [HEAD, "",
         "Registered in paper_nc/notes/prereg_v50_mosaic-coupled-districts.md (committed before any held-out episode); "
         "code frozen by hash in its amendment Z0. Held-out seeds 5010-5014, the coupled worlds of "
         "paper_nc/notes/prereg_coupled_worlds.md (32 and 64 drones, c = 0, 0.25, 0.5, 0.75). The Mosaic of the primary "
         "tests is the adaptive Mosaic (mosaic-adapt-v1), which in these worlds is neighbour-only Mosaic with 10-tick "
         "fading from tick 0.", ""] + info + [""]
    L += test_table("Primary tests at 64 drones (Gemini 2.5 Flash-Lite and Gemini 3.1 Flash-Lite; Holm over M1-M4 "
                    "within each method)", P)
    L += sec_table("Secondary quantities (no correction; two-sided unless noted)", SEC)
    if oss:
        L += test_table("gpt-oss 20B replication of M1-M4 (S6, descriptive; Holm over the four)", oss)
    L += score_tables(df) + gap_table(df) + mechanism_table(df, R.EPIS) + cost_table(df) + stored_table(df) + spend_table()
    return "\n".join(L).rstrip() + "\n", {"seeds": seeds, "P": P, "SEC": SEC, "OSS": oss}


def jsonable(P, SEC, OSS, seeds) -> dict:
    def r(x):
        return None if x is None else {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                                       for k, v in x.items() if k != "data"}
    return {"seeds": seeds,
            "primary": [{"test": p["test"], "text": p["text"], "alt": p["alt"], "r": r(p["r"]), "holm_a": p["holm_a"],
                         "holm_b": p["holm_b"], "verdict": p["verdict"]} for p in P],
            "secondary": [{"id": i, "text": t, "alt": alt, "r": r(x)} for i, t, u, alt, x, d in SEC],
            "oss": [{"test": p["test"], "r": r(p["r"]), "holm_a": p["holm_a"], "holm_b": p["holm_b"],
                     "verdict": p["verdict"]} for p in OSS]}


def append(md: str, path: Path = None):
    path = path or RESULTS
    text = path.read_text()
    if HEAD + "\n" in text:
        raise SystemExit(f"{HEAD} already in {path}; not appending again")
    with open(path, "a") as fh:
        fh.write(("\n" if not text.endswith("\n") else "") + "\n" + md.rstrip("\n") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--sboot", type=int, default=4000)
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    md, d = build(a.boot, a.sboot)
    (OUT / "results.json").write_text(json.dumps(jsonable(d["P"], d["SEC"], d["OSS"], d["seeds"]), indent=1, default=str))
    (OUT / "results.md").write_text(md)
    if a.print:
        print(md)
    if not a.no_md:
        append(md)


if __name__ == "__main__":
    main()
