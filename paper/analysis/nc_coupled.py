#!/usr/bin/env python3
"""Analysis of the coupled-districts study (registrations/prereg_coupled_worlds.md).

Episodes: experiments/nc/coupled/episodes (c = 0.25, 0.5, 0.75 for the cheap arms and Argon; the two planners at every
c including 0), and the stored c = 0 comparators: experiments/nc/span (raw-report coordinator, threshold drones,
Mosaic with whole-network relay), experiments/nc/info_load/span (Mosaic with neighbour-only relay),
experiments/nc/competent_centre/span (state-table coordinator) and experiments/nc/strong_checks/span (the Argon
coordinator). Primary K1-K4 (Holm within each method) with the span study's statistics (scripts/nc_span.py: load,
boot, test, holm). Descriptive: crossovers, mechanism, tokens, cost.

Appends "## Coupled districts: where local rules should lose" at the end of experiments/RESULTS_NC.md: the file is
re-read just before writing and opened in append mode; if the section is already there, nothing is written.

  python3 scripts/nc_coupled.py [--boot 10000] [--no-md] [--print] [--out path]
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

import nc_coupled_run as NC  # noqa: E402
import nc_span as NS  # noqa: E402
from natureswarm.rescueenv import coupled as CW  # noqa: E402
from natureswarm.rescueenv import span as RS  # noqa: E402

HEAD = "## Coupled districts: where local rules should lose"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
RAW, TAB, PLAN, DPLAN, THR, MCON, MNET = CW.RAW, CW.TABLE, CW.PLAN, CW.DPLAN, CW.THR, CW.MCON, CW.MNET
LOCAL, BEST = "LOCAL", "BEST"
ARGON, PLANNER = NC.ARGON, NC.PLANNER
CHEAP = list(NC.CHEAP)
CS = [0.0] + list(CW.LEVELS)
SIZES = list(CW.SIZES)
WORLDS = ["simple", "complex"]
MLAB = dict(NS.MLABEL, **{ARGON: "Gemini 4 Argon", PLANNER: "no model"})
DLAB = {RAW: "raw-report coordinator", TAB: "state-table coordinator", PLAN: "greedy planner",
        DPLAN: "district-bound planner", THR: "threshold drones", MCON: "Mosaic, neighbour-only relay",
        MNET: "Mosaic, whole-network relay", LOCAL: "best local design", BEST: "best decentralized design"}
ARMS = [RAW, TAB, PLAN, DPLAN, THR, MCON, MNET, LOCAL]
SOURCES = (("coupled", NC.EPIS), ("span", ROOT / "experiments/nc/span"), ("info", ROOT / "experiments/nc/info_load/span"),
           ("centre", ROOT / "experiments/nc/competent_centre/span"),
           ("strong", ROOT / "experiments/nc/strong_checks/span"))


def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def pfmt(p):
    return "-" if p is None or not np.isfinite(p) else (f"{p:.4f}" if p >= 0.0001 else "<0.0001")


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |"
                                                                       for r in rows]


def civ(m, lo, hi):
    return f"{s3(m)} [{s3(lo)}, {s3(hi)}]"


def verdict(ha, hb, est, alt):
    if ha is None or not np.isfinite(ha):
        return "-"
    right = est > 0 if alt == "greater" else est < 0
    if ha < 0.05 and hb < 0.05 and right:
        return "supported"
    return "bootstrap only" if (ha < 0.05 and right) else "not supported"


# ----------------------------------------------------------------------------- data
def _extra(path: Path) -> dict:
    """Coupled-world measures of one episode file (also for the stored c = 0 episodes): cross-district site choices,
    the away share, rescue credits outside the home district and rescued in hotspots and donors."""
    r = json.loads(path.read_text())
    res, n = r["result"], int(r["n"])
    G = RS.geometry(n // RS.PER_DISTRICT)
    A = res.get("span", {}).get("assign", [])
    own = [a for a in A if a[2] < 0 and a[3] == "site"]
    ordd = [a for a in A if a[2] >= 0 and a[3] == "site"]
    out = {"xsite_own": np.mean([a[8] != a[7] for a in own]) if own else np.nan,
           "xsite_ord": np.mean([a[8] != a[7] for a in ordd]) if ordd else np.nan,
           "n_site": len(own) + len(ordd)}
    allsite = own + ordd
    out["xsite"] = np.mean([a[8] != a[7] for a in allsite]) if allsite else np.nan
    cp = res.get("coupled")
    if cp is not None:
        out["away"] = float(cp["away_share"])
        cr = cp["credits"]
        tot = sum(x[2] for x in cr)
        out["credit_away"] = (sum(x[2] for x in cr if x[0] != x[1]) / tot) if tot else np.nan
        hs = set(CW.HOTSPOTS.get(G.D, ()))
        d = cp["districts"]
        hv, hr = sum(x[1] for x in d if x[0] in hs), sum(x[2] for x in d if x[0] in hs)
        dv, dr = sum(x[1] for x in d if x[0] not in hs), sum(x[2] for x in d if x[0] not in hs)
        out["hot_rescued"] = hr / hv if hv else np.nan
        out["donor_rescued"] = dr / dv if dv else np.nan
    else:                                         # stored c = 0 episodes: the away share from the trace
        away = alive = 0
        for frame in res.get("trace", []):
            for aid, (x, y, al) in enumerate(frame):
                if al:
                    alive += 1
                    away += int(G.district_of((x, y)) != aid // RS.PER_DISTRICT)
        out["away"] = away / alive if alive else np.nan
        out["credit_away"] = out["hot_rescued"] = out["donor_rescued"] = np.nan
    return out


def load(sources=SOURCES) -> tuple:
    """(al: one row per episode with world (simple / complex) and c; cl: one row per centre call)."""
    keep = NS.DATA
    frames, calls = [], []
    try:
        for src, path in sources:
            NS.DATA = path
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df, cl = NS.load()
            if not len(df):
                continue
            df = df[(df.env == "rescue") & df.n.isin(SIZES)].copy()
            if src == "coupled":
                wc = df.world.map(CW.parse_world)
                df["world"], df["c"] = [x[0] for x in wc], [x[1] for x in wc]
                df["world_dir"] = [CW.world_name(w, c) for w, c in zip(df.world, df.c)]
            else:
                df["c"] = 0.0
                df["world_dir"] = df.world
                if src == "span":
                    df = df[df.model.isin(CHEAP) & df.design.isin([RAW, THR, MNET])]
                elif src == "info":
                    df = df[df.model.isin(CHEAP) & (df.design == MCON)]
                elif src == "centre":
                    df = df[df.model.isin(CHEAP) & (df.design == TAB)]
                elif src == "strong":
                    df = df[(df.model == ARGON) & (df.design == RAW) & (df.n == 64)]
            df["src"] = src
            ex = []
            for _, x in df.iterrows():
                f = path / "rescue" / x.model.replace("/", "_") / f"{x.world_dir}-{x.n}" / x.design / f"s{x.seed}.json"
                ex.append(_extra(f))
            df = pd.concat([df.reset_index(drop=True), pd.DataFrame(ex)], axis=1)
            frames.append(df)
            if len(cl):
                cl = cl[cl.n.isin(SIZES)].copy()
                if src == "coupled":
                    wc = cl.world.map(CW.parse_world)
                    cl["world"], cl["c"] = [x[0] for x in wc], [x[1] for x in wc]
                else:
                    cl["c"] = 0.0
                cl = cl.merge(df[["world", "c", "n", "design", "model", "seed"]].drop_duplicates(),
                              on=["world", "c", "n", "design", "model", "seed"])
                cl["src"] = src
                calls.append(cl)
    finally:
        NS.DATA = keep
    al = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    cl = pd.concat(calls, ignore_index=True) if calls else pd.DataFrame()
    if len(al):
        al["inst"] = al.world + "|" + al.seed.astype(str)
        al["list_price"] = [NC.list_cost(m, i, o) for m, i, o in zip(al.model, al.in_tok, al.out_tok)]
        al["in_call"] = al.in_coord.where(al.design.isin([RAW, TAB]), al.in_drone)
        al = add_local(al)
    return al, cl


def add_local(al: pd.DataFrame) -> pd.DataFrame:
    """Rows LOCAL (per cell the higher of THR and MCON, same model) and BEST (the highest of THR, MCON, MNET)."""
    D = al[al.model.isin(CHEAP) & al.design.isin([THR, MCON, MNET])]
    rows = []
    for (w, c, n, m, s), g in D.groupby(["world", "c", "n", "model", "seed"]):
        v = {d: g[g.design == d] for d in (THR, MCON, MNET)}
        if all(len(v[d]) for d in (THR, MCON)):
            for name, ds in ((LOCAL, (THR, MCON)), (BEST, (THR, MCON, MNET))):
                if not all(len(v[d]) for d in ds):
                    continue
                k = max(ds, key=lambda d: float(v[d].score.iloc[0]))
                rows.append({"env": "rescue", "world": w, "c": c, "n": n, "model": m, "seed": s, "design": name,
                             "score": float(v[k].score.iloc[0]), "auc": max(float(v[d].auc.iloc[0]) for d in ds),
                             "src": "derived", "inst": f"{w}|{s}", "pick": k})
    return pd.concat([al, pd.DataFrame(rows)], ignore_index=True) if rows else al


# ----------------------------------------------------------------------------- units
def wide(al, n, value="score", models=None):
    """value by (world, c, model, seed) x design, at size n."""
    D = al[(al.n == n) & (al.model.isin(models or CHEAP))]
    return D.pivot_table(index=["world", "c", "model", "seed"], columns="design", values=value, aggfunc="mean")


def _slope(cs, ys):
    cs, ys = np.asarray(cs, float), np.asarray(ys, float)
    return float(np.polyfit(cs, ys, 1)[0])


def series(al, n, a, b=None, value="score", world=None) -> pd.DataFrame:
    """Per series (world, model, seed) at size n: slope on c of a - b (b None: a alone); cheap models."""
    W = wide(al, n, value)
    out = []
    if a not in W or (b is not None and b not in W):
        return pd.DataFrame(columns=["world", "model", "seed", "value"])
    v = W[a] - (W[b] if b is not None else 0.0)
    for (w, m, s), g in v.dropna().groupby(level=["world", "model", "seed"]):
        if world is not None and w != world:
            continue
        cs = g.index.get_level_values("c").to_numpy()
        if len(cs) >= 3:
            out.append({"world": w, "model": m, "seed": s, "value": _slope(cs, g.to_numpy())})
    return pd.DataFrame(out, columns=["world", "model", "seed", "value"])


def cells(al, n, c, a, b, value="score", world=None) -> pd.DataFrame:
    """Per cell (world, model, seed) at size n and coupling c: a - b (cheap models)."""
    W = wide(al, n, value)
    if a not in W or b not in W:
        return pd.DataFrame(columns=["world", "model", "seed", "value"])
    v = (W[a] - W[b]).dropna()
    v = v[np.isclose(v.index.get_level_values("c"), c)]
    out = v.reset_index()
    out = out.rename(columns={0: "value"})[["world", "model", "seed", "value"]]
    if world is not None:
        out = out[out.world == world]
    return out.reset_index(drop=True)


def avg_by_ws(al, n, design, value="score", models=None) -> dict:
    """{(world, c, seed): mean over models of value}."""
    ms = [PLANNER] if design in (PLAN, DPLAN) else (models or CHEAP)
    D = al[(al.n == n) & (al.design == design) & al.model.isin(ms)]
    return D.groupby(["world", "c", "seed"])[value].mean().to_dict()


def avg_cells(al, n, c, a, b, value="score", world=None, b_models=None) -> pd.DataFrame:
    """Per cell (world, seed): mean over models of a minus mean over models of b (the planner has no model)."""
    A, B_ = avg_by_ws(al, n, a, value), avg_by_ws(al, n, b, value, b_models)
    ks = sorted(k for k in set(A) & set(B_) if np.isclose(k[1], c) and (world is None or k[0] == world))
    return pd.DataFrame([{"world": w, "seed": s, "model": "x", "value": A[(w, cc, s)] - B_[(w, cc, s)]}
                         for w, cc, s in ks], columns=["world", "seed", "model", "value"])


def avg_series(al, n, a, b, value="score", world=None) -> pd.DataFrame:
    """Per series (world, seed): slope on c of the model-averaged a - b."""
    A, B_ = avg_by_ws(al, n, a, value), avg_by_ws(al, n, b, value)
    out = []
    for w in WORLDS:
        if world is not None and w != world:
            continue
        for s in sorted({k[2] for k in A if k[0] == w}):
            cs = [c for c in CS if (w, c, s) in A and (w, c, s) in B_]
            if len(cs) >= 3:
                out.append({"world": w, "seed": s, "model": "x",
                            "value": _slope(cs, [A[(w, c, s)] - B_[(w, c, s)] for c in cs])})
    return pd.DataFrame(out, columns=["world", "seed", "model", "value"])


def argon_cells(al, ref: str) -> pd.DataFrame:
    """ARGON at 64 drones and c = 0.75 minus a reference per cell (world, seed)."""
    A = al[(al.n == 64) & (al.design == RAW) & (al.model == ARGON)]
    a = A.groupby(["world", "c", "seed"]).score.mean().to_dict()
    if ref == "argon-c0":
        b = {(w, 0.75, s): v for (w, c, s), v in a.items() if c == 0.0}
    else:
        b = avg_by_ws(al, 64, ref)
    ks = sorted(k for k in a if np.isclose(k[1], 0.75) and k in b)
    return pd.DataFrame([{"world": w, "seed": s, "model": "x", "value": a[(w, c, s)] - b[(w, c, s)]} for w, c, s in ks],
                        columns=["world", "seed", "model", "value"])


# ----------------------------------------------------------------------------- tests
def two_sided(d: pd.DataFrame, B: int) -> dict:
    rl, rg = NS.test(d, "less", B), NS.test(d, "greater", B)
    r = dict(rl)
    r["p_a"] = min(1.0, 2 * min(rl["p_a"], rg["p_a"]))
    r["p_b"] = min(1.0, 2 * min(rl["p_b"], rg["p_b"])) if np.isfinite(rl["p_b"]) else np.nan
    return r


def run_test(d, alt, B):
    if d is None or len(d) < 2:
        return None
    if alt == "two":
        return two_sided(d, B)
    return NS.test(d, alt, B)


def primary(al, B, n=64, world=None, tag="") -> list:
    T = [("K1", "slope on c of the best local design minus the raw-report coordinator < 0", "series", "less",
          series(al, n, LOCAL, RAW, world=world)),
         ("K2", "c = 0.75: greedy planner minus the best local design (models averaged) > 0", "cells", "greater",
          avg_cells(al, n, 0.75, PLAN, LOCAL, world=world)),
         ("K3", "c = 0.75: whole-network minus neighbour-only Mosaic > 0", "cells", "greater",
          cells(al, n, 0.75, MNET, MCON, world=world)),
         ("K4", "slope on c of threshold drones' fraction rescued < 0", "series", "less",
          series(al, n, THR, None, world=world))]
    res = [run_test(d, alt, B) for _, _, _, alt, d in T]
    pa = NS.holm([r["p_a"] if r else np.nan for r in res])
    pb = NS.holm([r["p_b"] if r else np.nan for r in res])
    return [{"test": i + tag, "text": txt, "unit": u, "alt": alt, "data": d, "r": r, "holm_a": ha, "holm_b": hb,
             "verdict": verdict(ha, hb, r["est"], alt) if r else "not run"}
            for (i, txt, u, alt, d), r, ha, hb in zip(T, res, pa, pb)]


def secondary(al, B) -> list:
    out = []
    for w in WORLDS:                                               # S1: per world at 64; and at 32
        for p in primary(al, B, 64, w):
            out.append((f"S1-{p['test']}-{w}", f"64 drones, {w} world: {p['text']}", p["unit"], p["alt"], p["data"]))
    for p in primary(al, B, 32):
        out.append((f"S1-{p['test']}-32", f"32 drones: {p['text']}", p["unit"], p["alt"], p["data"]))
    for w in WORLDS:
        for p in primary(al, B, 32, w):
            out.append((f"S1-{p['test']}-32-{w}", f"32 drones, {w} world: {p['text']}", p["unit"], p["alt"],
                        p["data"]))
    for n in (64, 32):                                            # S2
        out.append((f"S2-THR-RAW-{n}", f"{n} drones: slope on c of threshold drones minus raw-report coordinator < 0",
                    "series", "less", series(al, n, THR, RAW)))
        out.append((f"S2-MCON-RAW-{n}", f"{n} drones: slope on c of neighbour-only Mosaic minus raw-report coordinator "
                    "< 0", "series", "less", series(al, n, MCON, RAW)))
        out.append((f"S2-LOCAL-TAB-{n}", f"{n} drones: slope on c of the best local design minus the state-table "
                    "coordinator < 0", "series", "less", series(al, n, LOCAL, TAB)))
        out.append((f"S2-PLAN-LOCAL-{n}", f"{n} drones: slope on c of the greedy planner minus the best local design "
                    "(models averaged) > 0", "series", "greater", avg_series(al, n, PLAN, LOCAL)))
        out.append((f"S2-MNET-MCON-{n}", f"{n} drones: slope on c of whole-network minus neighbour-only Mosaic > 0",
                    "series", "greater", series(al, n, MNET, MCON)))
    for n in (64, 32):                                            # S3
        for d in (RAW, TAB, MCON, MNET):
            out.append((f"S3-{d}-{n}", f"{n} drones: slope on c of {DLAB[d]} (two-sided)", "series", "two",
                        series(al, n, d, None)))
        for d in (PLAN, DPLAN):
            S = avg_series_one(al, n, d)
            out.append((f"S3-{d}-{n}", f"{n} drones: slope on c of the {DLAB[d]} (two-sided)", "series", "two", S))
    for a, b in ((TAB, LOCAL), (RAW, LOCAL)):                     # S4
        out.append((f"S4-{a}-{b}", f"64 drones, c = 0.75: {DLAB[a]} minus {DLAB[b]} (two-sided)", "cells", "two",
                    cells(al, 64, 0.75, a, b)))
    for b in (TAB, MNET, DPLAN):
        out.append((f"S4-{PLAN}-{b}", f"64 drones, c = 0.75: greedy planner minus {DLAB[b]} (models averaged; "
                    "two-sided)", "cells", "two", avg_cells(al, 64, 0.75, PLAN, b)))
    for ref, lab in (("argon-c0", "the Argon coordinator at c = 0"), (LOCAL, "the cheap best local design"),
                     (PLAN, "the greedy planner"), (RAW, "the cheap raw-report coordinator")):   # S5
        out.append((f"S5-{ref}", f"64 drones, c = 0.75: Argon coordinator minus {lab} (two-sided)", "cells", "two",
                    argon_cells(al, ref)))
    out.append(("S6-K1-eff", "64 drones, efficiency: slope on c of best local minus raw-report coordinator < 0",
                "series", "less", series(al, 64, LOCAL, RAW, value="auc")))
    out.append(("S6-K2-eff", "64 drones, c = 0.75, efficiency: greedy planner minus best local (models averaged) > 0",
                "cells", "greater", avg_cells(al, 64, 0.75, PLAN, LOCAL, value="auc")))
    out.append(("S6-K3-eff", "64 drones, c = 0.75, efficiency: whole-network minus neighbour-only Mosaic > 0", "cells",
                "greater", cells(al, 64, 0.75, MNET, MCON, value="auc")))
    return [(i, txt, u, alt, run_test(d, alt, B), d) for i, txt, u, alt, d in out]


def avg_series_one(al, n, d) -> pd.DataFrame:
    A = avg_by_ws(al, n, d)
    out = []
    for w in WORLDS:
        for s in sorted({k[2] for k in A if k[0] == w}):
            cs = [c for c in CS if (w, c, s) in A]
            if len(cs) >= 3:
                out.append({"world": w, "seed": s, "model": "x", "value": _slope(cs, [A[(w, c, s)] for c in cs])})
    return pd.DataFrame(out, columns=["world", "seed", "model", "value"])


# ----------------------------------------------------------------------------- crossovers
def crossing(ds: list) -> tuple:
    """(kind, c*) for a difference curve at CS: kind 'behind' (<= 0 at c = 0), 'cross' (first reaches 0, c* by
    linear interpolation) or 'none' (above 0 up to 0.75)."""
    if not np.isfinite(ds[0]):
        return ("-", np.nan)
    if ds[0] <= 0:
        return ("behind", 0.0)
    for i in range(1, len(ds)):
        if np.isfinite(ds[i]) and ds[i] <= 0:
            return ("cross", CS[i - 1] + (CS[i] - CS[i - 1]) * ds[i - 1] / (ds[i - 1] - ds[i]))
    return ("none", np.nan)


def curve_cells(al, n, a, b) -> dict:
    """{(world, seed): [model-averaged a - b at each c]}."""
    A, B_ = avg_by_ws(al, n, a), avg_by_ws(al, n, b)
    out = {}
    for w in WORLDS:
        for s in sorted({k[2] for k in A if k[0] == w}):
            out[(w, s)] = [A.get((w, c, s), np.nan) - B_.get((w, c, s), np.nan) for c in CS]
    return out


def crossover(al, n, a, b, world, B, seed=0) -> dict:
    """The crossover of the mean curve (models and seeds averaged; worlds weighted equally when pooled) and its
    cluster-bootstrap distribution (seeds resampled within world)."""
    cc = curve_cells(al, n, a, b)
    ws = WORLDS if world is None else [world]
    seeds = {w: sorted(s for (ww, s) in cc if ww == w) for w in ws}
    if not all(seeds.values()):
        return {"curve": [np.nan] * len(CS), "kind": "-", "c": np.nan}

    def mean_curve(pick):
        return np.mean([np.mean([cc[(w, s)] for s in pick[w]], axis=0) for w in ws], axis=0)
    m = mean_curve(seeds)
    kind, cstar = crossing(list(m))
    rng = np.random.default_rng(seed)
    kinds, cvals = [], []
    for _ in range(B):
        pick = {w: list(rng.choice(seeds[w], len(seeds[w]))) for w in ws}
        k, v = crossing(list(mean_curve(pick)))
        kinds.append(k)
        if k == "cross":
            cvals.append(v)
    lo, hi = (np.percentile(cvals, [2.5, 97.5]) if len(cvals) >= 20 else (np.nan, np.nan))
    return {"curve": list(m), "kind": kind, "c": cstar, "lo": lo, "hi": hi,
            "p_none": float(np.mean([k == "none" for k in kinds])), "p_behind": float(np.mean([k == "behind" for k in
                                                                                                 kinds])),
            "p_cross": float(np.mean([k == "cross" for k in kinds]))}


def cross_text(x) -> str:
    if x["kind"] == "behind":
        return "behind at c = 0"
    if x["kind"] == "none":
        return "none up to 0.75"
    if x["kind"] == "cross":
        iv = f" [{x['lo']:.2f}, {x['hi']:.2f}]" if np.isfinite(x.get("lo", np.nan)) else ""
        return f"c* = {x['c']:.2f}{iv}"
    return "-"


# ----------------------------------------------------------------------------- tables
def arm_value(al, design, n, c, world=None, value="score", models=None):
    if design in (PLAN, DPLAN):
        ms = [PLANNER]
    elif models is None:
        ms = CHEAP
    else:
        ms = models
    D = al[(al.design == design) & (al.n == n) & np.isclose(al.c, c) & al.model.isin(ms)]
    if world is not None:
        D = D[D.world == world]
    return float(D[value].mean()) if len(D) else np.nan


def arm_ci(al, design, n, c, world, B, value="score"):
    ms = [PLANNER] if design in (PLAN, DPLAN) else CHEAP
    D = al[(al.design == design) & (al.n == n) & np.isclose(al.c, c) & al.model.isin(ms)]
    if world is not None:
        D = D[D.world == world]
    if not len(D):
        return (np.nan, np.nan, np.nan)
    d = pd.DataFrame({"world": D.world, "model": D.model, "seed": D.seed, "value": D[value]}).reset_index(drop=True)
    return NS.mean_ci(d, B)


def score_tables(al, B) -> list:
    L = ["### Fraction rescued by coupling, arm, size and world", "",
         "Mean over seeds 0-2 and the three cheap models (planners: no model). c = 0 is the stored tiled world (the "
         "planners rerun there). 'best local design' is the per-cell higher of threshold drones and neighbour-only "
         "Mosaic (same model); 'best decentralized design' adds whole-network Mosaic. Slope: mean over series of the "
         "least-squares slope on c with its 95% cluster-bootstrap interval.", ""]
    for n in (64, 32):
        for w in WORLDS:
            L.append(f"**{n} drones, {w} world**")
            L.append("")
            rows = []
            for d in ARMS + [BEST]:
                vals = [arm_value(al, d, n, c, w) for c in CS]
                if d in (PLAN, DPLAN):
                    sl = avg_series_one(al, n, d)
                    sl = sl[sl.world == w]
                else:
                    sl = series(al, n, d, None, world=w)
                if len(sl) >= 2:
                    m, lo, hi = NS.mean_ci(sl, B)
                    st = civ(m, lo, hi)
                else:
                    st = "-"
                rows.append([DLAB[d]] + [f3(v) for v in vals] + [st])
            L += md_table(["arm", "c = 0", "c = 0.25", "c = 0.5", "c = 0.75", "slope on c [95% CI]"], rows)
            L.append("")
    L.append("**64 drones, both worlds (mean of the two worlds), with 95% cluster-bootstrap intervals over world "
             "instances**")
    L.append("")
    rows = []
    for d in ARMS:
        cs = []
        for c in CS:
            m, lo, hi = arm_ci(al, d, 64, c, None, B)
            cs.append(f"{f3(m)} [{f3(lo)}, {f3(hi)}]")
        rows.append([DLAB[d]] + cs)
    L += md_table(["arm", "c = 0", "c = 0.25", "c = 0.5", "c = 0.75"], rows)
    L.append("")
    L.append("By model, 64 drones (both worlds, mean over seeds):")
    L.append("")
    rows = []
    for m in CHEAP:
        for d in (RAW, TAB, THR, MCON, MNET, LOCAL):
            rows.append([MLAB[m], DLAB[d]] + [f3(arm_value(al, d, 64, c, None, models=[m])) for c in CS])
    L += md_table(["model", "arm", "c = 0", "c = 0.25", "c = 0.5", "c = 0.75"], rows)
    L.append("")
    return L


def test_tables(P, SEC) -> list:
    L = ["### Pre-registered primary tests (64 drones)", "",
         "One-sided tests. (a) cluster bootstrap over world instances (seeds resampled within world type, models fixed; "
         "10000 resamples). (b) the span study's mixed model (random intercept for the world instance, fixed model "
         "effects, sum-coded world effect; least squares where the random intercept is not identifiable, as for K2), t "
         "reference with 4 degrees of freedom. Holm within each method over K1-K4. Supported: both Holm-adjusted p "
         "values below 0.05 with the estimate in the predicted direction. Slopes are per unit of c (the change from "
         "c = 0 to 0.75 is 0.75 times the slope).", ""]
    rows = []
    for p in P:
        r = p["r"]
        if r is None:
            rows.append([p["test"], p["text"], "-", "-", "-", "-", "-", "-", "-", "-", "-", "not run"])
            continue
        fa = (f"{r['pos']} / {r['neg']}" if p["alt"] == "greater" else f"{r['neg']} / {r['pos']}")
        rows.append([p["test"], p["text"], f"{r['units']} {p['unit']}", civ(r["est"], r["lo"], r["hi"]),
                     f"[{s3(r['lo2'])}, {s3(r['hi2'])}]", fa, pfmt(r["p_a"]), pfmt(p["holm_a"]),
                     f"{s3(r['lmm'])} ({f3(r['se'])}), {r['df']}" + (" OLS" if r.get("ols") else ""), pfmt(r["p_b"]),
                     pfmt(p["holm_b"]), p["verdict"]])
    L += md_table(["test", "prediction", "units", "estimate [95% CI]", "two-way CI", "for / against", "p(a)",
                   "Holm p(a)", "model estimate (SE), df", "p(b)", "Holm p(b)", "verdict"], rows)
    L += ["", "### Secondary tests (no correction)", "",
          "Same methods; two-sided where marked (p = twice the smaller one-sided p). Rows with the planner or Argon use "
          "cells or series (world, seed) with the cheap arms averaged over their three models; method (b) is then least "
          "squares with a sum-coded world effect.", ""]
    rows = []
    for i, txt, u, alt, r, d in SEC:
        if r is None:
            rows.append([i, txt, "-", "-", "-", "-", "-"])
            continue
        fa = (f"{r['pos']} + / {r['neg']} -" if alt == "two" else
              (f"{r['pos']} / {r['neg']}" if alt == "greater" else f"{r['neg']} / {r['pos']}"))
        rows.append([i, txt, f"{r['units']} {u}", civ(r["est"], r["lo"], r["hi"]), fa, pfmt(r["p_a"]), pfmt(r["p_b"])])
    L += md_table(["test", "comparison", "units", "estimate [95% CI]", "for / against", "p(a)", "p(b)"], rows)
    L.append("")
    return L


CROSS_L = [THR, MCON, LOCAL, MNET]
CROSS_X = [RAW, TAB, PLAN]


def crossover_tables(al, B) -> tuple:
    L = ["### Crossovers", "",
         "Mean difference (fraction rescued; models and seeds averaged, both worlds weighted equally when pooled) of each "
         "local or decentralized design minus each centre at every c, and the crossover c*: the first coupling at which "
         "the difference reaches 0 (linear interpolation between levels). 'behind at c = 0': the design already trails "
         "in the tiled world; 'none up to 0.75': it leads at every c. Interval: 95% cluster bootstrap over world "
         "instances among resamples that cross; the shares of resamples that cross, that never cross and that trail at "
         "c = 0 follow.", ""]
    X = {}
    rows = []
    for n in (64, 32):
        for w in (None, "simple", "complex"):
            for a in CROSS_L:
                for b in CROSS_X:
                    x = crossover(al, n, a, b, w, B)
                    X[(n, w, a, b)] = x
                    rows.append([n, w or "both", f"{DLAB[a]} minus {DLAB[b]}"] + [s3(v) for v in x["curve"]]
                                + [cross_text(x), f"{x.get('p_cross', np.nan):.2f} / {x.get('p_none', np.nan):.2f} / "
                                   f"{x.get('p_behind', np.nan):.2f}"])
    L += md_table(["drones", "world", "difference", "c = 0", "c = 0.25", "c = 0.5", "c = 0.75", "crossover",
                   "share cross / none / behind"], rows)
    L.append("")
    L.append("Local advantage at 64 drones, both worlds, with 95% cluster-bootstrap intervals (the values of Fig. c):")
    L.append("")
    rows = []
    for a in (LOCAL, THR, MCON):
        for b in CROSS_X:
            vals = []
            for c in CS:
                d = avg_cells(al, 64, c, a, b)
                if len(d) >= 2:
                    m, lo, hi = NS.mean_ci(d, B)
                    vals.append(civ(m, lo, hi))
                else:
                    vals.append("-")
            rows.append([f"{DLAB[a]} minus {DLAB[b]}"] + vals + [cross_text(X[(64, None, a, b)])])
    L += md_table(["difference", "c = 0", "c = 0.25", "c = 0.5", "c = 0.75", "crossover"], rows)
    L.append("")
    return L, X


def mech_tables(al, B) -> list:
    L = ["### Mechanism: cross-district work, prompt tokens and decision quality", "",
         "Cross-district site choices: share of site assignments that send a drone to a site in another district than "
         "the one it is in (drones: their own choices; centres and planners: their orders). Away: share of alive "
         "drone-ticks a drone spends outside its home district (every second tick). Credits away: share of rescue "
         "credits earned outside the home district; rescued in hotspots and donors: in the districts that are hotspots "
         "(B1, and C2 with 64 drones) and in the others (both from this study's log: c > 0, and the planners, which "
         "this study also ran at c = 0). Prompt tokens per call: centres' coordinator calls, "
         "drones' own calls. Means over models (planners: no model), worlds and seeds, by size.", ""]
    for n in (64, 32):
        L.append(f"**{n} drones**")
        L.append("")
        rows = []
        for d in (RAW, TAB, PLAN, DPLAN, THR, MCON, MNET):
            for key, lab in (("xsite", "cross-district site choices"), ("away", "drone-ticks away from home"),
                             ("credit_away", "rescue credits away from home"), ("hot_rescued", "rescued in hotspots"),
                             ("donor_rescued", "rescued in donor districts"), ("in_call", "prompt tokens per call"),
                             ("dup_all", "duplicate share of site assignments"),
                             ("stale_all", "stale share of site assignments")):
                if key == "in_call" and d in (PLAN, DPLAN):
                    continue
                vals = [arm_value(al, d, n, c, None, value=key) for c in CS]
                if not np.any(np.isfinite(vals)):
                    continue
                fmt = (lambda v: "-" if not np.isfinite(v) else f"{v:,.0f}") if key == "in_call" else f3
                rows.append([DLAB[d], lab] + [fmt(v) for v in vals])
        L += md_table(["arm", "measure", "c = 0", "c = 0.25", "c = 0.5", "c = 0.75"], rows)
        L.append("")
    # descriptive mechanism predictions
    thr = {(n, c): arm_value(al, THR, n, c, None, value="xsite") for n in SIZES for c in CS}
    mk1 = all(np.isfinite(v) and v < 0.10 for v in thr.values())
    sl = series(al, 64, MNET, None, value="xsite")
    m2 = float(sl.value.mean()) if len(sl) else np.nan
    net75, con75 = arm_value(al, MNET, 64, 0.75, None, value="xsite"), arm_value(al, MCON, 64, 0.75, None, value="xsite")
    pl = [arm_value(al, PLAN, 64, c, None, value="away") for c in CS]
    dp = [arm_value(al, DPLAN, 64, c, None, value="away") for c in CS]
    plsl = _slope(CS, pl) if all(np.isfinite(pl)) else np.nan
    L += ["Descriptive mechanism predictions:", "",
          f"- MK1 (threshold drones' cross-district share of own site choices below 0.10 at every c and size): "
          f"{'held' if mk1 else 'did not hold'}; largest {max(thr.values()):.3f} "
          f"({', '.join(f'{n} drones c = {c}: {v:.3f}' for (n, c), v in sorted(thr.items()))}).",
          f"- MK2 (whole-network Mosaic's cross-district share rises with c, and exceeds neighbour-only Mosaic's at "
          f"c = 0.75 with 64 drones): mean slope {s3(m2)}; at c = 0.75 {f3(net75)} against {f3(con75)}; "
          f"{'held' if (np.isfinite(m2) and m2 > 0 and net75 > con75) else 'did not hold'}.",
          f"- MK3 (the planner's away share rises with c; the district-bound planner's near 0): planner "
          f"{', '.join(f3(v) for v in pl)} (slope {s3(plsl)}); district-bound planner {', '.join(f3(v) for v in dp)}; "
          f"{'held' if (np.isfinite(plsl) and plsl > 0 and max(dp) < 0.05) else 'did not hold'}.", ""]
    return L


def argon_tables(al, SEC, B) -> list:
    A = al[(al.model == ARGON) & (al.design == RAW) & (al.n == 64)]
    if not len(A):
        return ["### Gemini 4 Argon coordinator under coupling", "", "Not run.", ""]
    L = ["### Gemini 4 Argon coordinator under coupling (64 drones)", "",
         "The raw-report coordinator run by Gemini 4 Argon at c = 0.75 (this study) and at c = 0 (stored, check A), with "
         "the cheap arms on the same cells (mean of the three cheap models; planners: no model).", ""]
    rows = []
    for w in WORLDS:
        seeds = sorted(A[(A.world == w) & np.isclose(A.c, 0.75)].seed.unique())
        if not seeds:
            continue
        for c in (0.0, 0.75):
            a = A[(A.world == w) & np.isclose(A.c, c) & A.seed.isin(seeds)]
            row = [w, f"{c}", ", ".join(map(str, seeds)), f3(a.score.mean())]
            for d in (RAW, TAB, LOCAL, PLAN):
                ms = [PLANNER] if d == PLAN else CHEAP
                D = al[(al.design == d) & (al.n == 64) & np.isclose(al.c, c) & (al.world == w) & al.seed.isin(seeds)
                       & al.model.isin(ms)]
                row.append(f3(D.score.mean()) if len(D) else "-")
            row.append(f"{a.list_price.mean():.3f}" if len(a) else "-")
            row.append(f"{a.in_coord.mean():,.0f}" if len(a) else "-")
            rows.append(row)
    L += md_table(["world", "c", "seeds", "Argon coordinator", "cheap raw-report coordinator",
                   "cheap state-table coordinator", "cheap best local design", "greedy planner",
                   "Argon list price per episode (US$)", "Argon prompt tokens per call"], rows)
    L.append("")
    return L


def cost_tables(al) -> list:
    L = ["### Cost", "", "List price per episode (US$; all calls priced as made) by arm and size, mean over worlds, "
         "seeds and c > 0 (cheap models).", ""]
    rows = []
    for d in (RAW, TAB, THR, MCON, MNET):
        for m in CHEAP:
            vals = []
            for n in SIZES:
                D = al[(al.design == d) & (al.model == m) & (al.n == n) & (al.c > 0)]
                vals.append(f"{D.list_price.mean():.4f}" if len(D) else "-")
            rows.append([DLAB[d], MLAB[m]] + vals)
    L += md_table(["arm", "model", "32 drones", "64 drones"], rows)
    L.append("")
    return L


def spend_md() -> list:
    rows = NC.ledger_rows()
    ep = [r for r in rows if r.get("row") == "episode"]
    fa = [r for r in rows if r.get("row") == "failed_attempt"]
    by = {}
    for r in ep:
        k = (r["model"], r["n"])
        x = by.setdefault(k, {"episodes": 0, "api": 0.0, "list": 0.0})
        x["episodes"] += 1
        x["api"] += r["api_usd"]
        x["list"] += r["list_usd"]
    L = ["### Spend", "", f"Ledger: experiments/nc/coupled/spend.jsonl. Live API spend US${NC.ledger_total():.3f} of the "
         f"US$70 cap: {len(ep)} episode rows, {len(fa)} failed attempts (US${sum(r['api_usd'] for r in fa):.3f}).", ""]
    L += md_table(["model", "drones", "episodes", "API spend (US$)", "list price (US$)"],
                  [[MLAB.get(m, m), n, v["episodes"], f"{v['api']:.3f}", f"{v['list']:.3f}"]
                   for (m, n), v in sorted(by.items())])
    L.append("")
    return L


def header() -> list:
    return [HEAD, "",
            "Pre-registered in paper_nc/notes/prereg_coupled_worlds.md (written and pushed on 2026-11-04 at 02:14 UTC, "
            "before any language-model episode; amendments in its section 11). Code: rescueenv/coupled.py (the coupled "
            "worlds and the district-bound planner), scripts/nc_coupled_run.py (runner; the span runner's code path), "
            "scripts/nc_coupled.py (this analysis), tests/test_coupled.py; episodes in experiments/nc/coupled/episodes.",
            "",
            "Design. The span study's tiled worlds (simple and complex; 32 and 64 drones in 4 or 8 districts of 35 by 35 "
            "cells, one base and eight drones each; the base network reaches every drone) with a coupling c: one district "
            "in four is a hotspot (32 drones: B1; 64 drones: B1 and C2) and every other district hands a fraction c of "
            "its victims, as whole sites moved to new positions inside its nearest hotspot, to it (nested in c; exact "
            "counts; totals of victims, sites, drones, the map, rubble and fire unchanged). c = 0, 0.25, 0.5, 0.75; at "
            "c = 0.75 a hotspot holds 3.25 times a district's victims and a donor a quarter, so drones must leave their "
            "district. Arms: raw-report and state-table coordinators, threshold drones, Mosaic with neighbour-only and "
            "with whole-network relay (Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B; the span runner's "
            "settings), the greedy planner and a district-bound planner (no model; descriptive), and the raw-report "
            "coordinator run by Gemini 4 Argon at 64 drones and c = 0.75. Seeds 0-2. c = 0 cells are the stored episodes "
            "of the span, information-load, competent-centre and check-A studies (this study's runner reproduces them "
            "exactly from the call cache). 'Best local design': per cell the higher of threshold drones and neighbour-only "
            "Mosaic.", ""]


def summary(al, P, SEC, X) -> list:
    def v(d, c, w=None, n=64):
        return f3(arm_value(al, d, n, c, w))
    parts = []
    for p in P:
        r = p["r"]
        if r:
            parts.append(f"{p['test']} {civ(r['est'], r['lo'], r['hi'])} ({p['verdict']}; Holm p(a) "
                         f"{pfmt(p['holm_a'])}, p(b) {pfmt(p['holm_b'])})")
    txt = "Pre-registered primary tests (64 drones): " + "; ".join(parts) + "."
    lines = ["### Summary", "", txt]
    for w in WORLDS:
        lines.append(f"With 64 drones in the {w} world, from c = 0 to c = 0.75 (mean of the three cheap models): "
                     + "; ".join(f"{DLAB[d]} {v(d, 0.0, w)} to {v(d, 0.75, w)}" for d in (RAW, TAB, THR, MCON, MNET,
                                                                                           LOCAL))
                     + f"; greedy planner {v(PLAN, 0.0, w)} to {v(PLAN, 0.75, w)}; district-bound planner "
                     f"{v(DPLAN, 0.0, w)} to {v(DPLAN, 0.75, w)}.")
    cx = [f"{DLAB[a]} minus {DLAB[b]}: {cross_text(X[(64, None, a, b)])}" for a in (LOCAL, THR, MCON)
          for b in (RAW, TAB, PLAN)]
    lines.append("Crossovers at 64 drones (both worlds): " + "; ".join(cx) + ".")
    sec = {i: r for i, _, _, _, r, _ in SEC}
    if sec.get("S5-argon-c0") is not None:
        a0 = np.mean([arm_value(al, RAW, 64, 0.0, w, models=[ARGON]) for w in WORLDS])
        a1 = np.mean([arm_value(al, RAW, 64, 0.75, w, models=[ARGON]) for w in WORLDS])
        parts = [f"{lab} {civ(sec[k]['est'], sec[k]['lo'], sec[k]['hi'])}" for k, lab in
                 (("S5-argon-c0", "minus itself at c = 0"), ("S5-LOCAL", "minus the cheap best local design"),
                  ("S5-centre-greedy", "minus the greedy planner")) if sec.get(k) is not None]
        lines.append(f"Gemini 4 Argon coordinator, 64 drones (both worlds): {f3(a0)} at c = 0 and {f3(a1)} at c = 0.75; "
                     f"at c = 0.75 " + "; ".join(parts) + " (secondary, two-sided).")
    lines.append("")
    return lines


def files_md() -> list:
    return ["### Files", "",
            "- paper_nc/notes/prereg_coupled_worlds.md (pre-registration and amendments)",
            "- rescueenv/coupled.py, scripts/nc_coupled_run.py, scripts/nc_coupled.py, tests/test_coupled.py",
            "- experiments/nc/coupled/episodes (episodes; decision logs gzipped, not tracked), "
            "experiments/nc/coupled/spend.jsonl (ledger), experiments/nc/coupled/dry_run.json, "
            "experiments/nc/coupled/replay_c0.json (c = 0 replay)",
            "- paper_nc/figures/nat_fig_coupled.pdf/png (scripts/nature_fig_coupled.py, values parsed from this "
            "section); legend paper_nature/notes/fig_caption_coupled.md", ""]


def replay_md() -> list:
    p = NC.REPLAY
    if not p.exists():
        return []
    r = json.loads(p.read_text())
    return ["### Replay of c = 0", "", f"Every stored c = 0 comparator cell replayed through this study's runner from the "
            f"call cache (no request): {r['identical']} of {r['jobs']} identical (score, curve, counts, mechanism log, "
            f"choices and calls), {r['different']} different, {r['missing']} not replayable.", ""]


def build(B: int) -> tuple:
    al, cl = load()
    P = primary(al, B)
    SEC = secondary(al, B)
    CX, X = crossover_tables(al, B)
    L = header() + summary(al, P, SEC, X) + test_tables(P, SEC) + score_tables(al, B) + CX + mech_tables(al, B) \
        + argon_tables(al, SEC, B) + cost_tables(al) + spend_md() + replay_md() + files_md()
    return "\n".join(L).rstrip() + "\n", {"al": al, "cl": cl, "P": P, "SEC": SEC, "X": X}


def append(md: str, path: Path = None):
    """Append the section at the end of the results file (re-read just before; append mode; never rewrites)."""
    path = path or RESULTS
    text = path.read_text()
    if HEAD + "\n" in text:
        raise SystemExit(f"{HEAD} already in {path}; not appending again")
    with open(path, "a") as fh:
        fh.write(("\n" if not text.endswith("\n") else "") + "\n" + md.rstrip("\n") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    md, _ = build(a.boot)
    if a.out:
        Path(a.out).write_text(md)
    if a.print:
        print(md)
    if not a.no_md:
        append(md)


if __name__ == "__main__":
    main()
