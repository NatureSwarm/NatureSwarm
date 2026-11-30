#!/usr/bin/env python3
"""v28 reanalyses of stored runs for the v27 referee points (no model call, no API cost; fixed resampling seeds).

A  Comparator envelope. The span contrasts used the per-cell best of bee, Mosaic (whole-network relay) and response-
   threshold drones. Here the same contrasts are computed against each fixed decentralized design: the slope per
   doubling of the raw-report coordinator (and the planner-tool coordinator) minus that design (the span study's test:
   cluster bootstrap over world instances, the two-way bootstrap that also resamples models, and the mixed model);
   the 128-drone gap by model; the breakpoint N* (the planner-tool analysis's crossing rule); the T1 span law's
   leave-one-model-out coverage (scripts/nc_laws.py rule); and the real-time study's tests P1, P2 and N* against
   Gemini 2.5 Flash-Lite's Mosaic or threshold drones alone.
B  Real time. Argon-run Mosaic (32 and 64 drones) beside the other real-time arms (data for Fig. 8c), and decision
   cadence: decision epochs per tick, ticks between a drone's becoming idle and its next decision, and waiting shares,
   in the turn-based span worlds and in both conditions of the real-time study.
C  The greedy planner (no language model): where it wins and loses, collated from stored analyses, plus its 128-drone
   gap to each fixed design.
D  Evolution: the genome space supplied, lines, evaluations and distinct genomes per line, and the strongest held-out
   baselines (named designs and the round-1 random-search arm).
E  Registration timing (Supplementary Table 8, with first-commit dates from git) and the Mosaic hub-failure tests.

Writes experiments/nc/v28/*.csv and appends (or replaces) the section HEAD at the end of experiments/RESULTS_NC.md.

  python3 scripts/nc_v28_analyses.py [--boot 10000] [--bp-boot 2000] [--no-md]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import math
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

import nc_planner_tool as P  # noqa: E402
import nc_span as NS  # noqa: E402

OUT = ROOT / "experiments/nc/v28"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
HEAD = "## v28 reanalyses of stored runs: fixed comparators, decision cadence, the greedy planner, evolution's baselines and registration timing"
RAW, TOOL, TAB, GRD = P.RAW, P.TOOL, P.TAB, P.GRD
BEE, MOS, THR, CON = P.BEE, P.MOS, P.THR, P.CON
CHEAP, ARGON = P.CHEAP, P.ARGON
MLAB = P.MLAB
COMPS = [("best", "best of bee, Mosaic (whole network) and threshold drones (the registered envelope)"),
         ("best+con", "best of those and neighbour-only Mosaic"),
         (BEE, "bee"), (MOS, "Mosaic, whole-network relay"), (THR, "response-threshold drones"),
         (CON, "Mosaic, neighbour-only relay")]
CLAB = dict(COMPS)
Z95 = 1.959963984540054


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def pts(x):
    """A fraction as signed percentage points with one decimal."""
    return "-" if x is None or not np.isfinite(x) else f"{100 * x:+.1f}"


def pf(p):
    if p is None or not np.isfinite(p):
        return "-"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |"
                                                                          for r in rows]


# ============================================================================= A: fixed comparators
def comp_frame(A: pd.DataFrame, comp) -> pd.DataFrame:
    """Per (world, n, model, seed): the comparator's score (a design, or the per-cell maximum of a set)."""
    ds = {"best": P.NATURE, "best+con": P.NATURE + [CON]}.get(comp, [comp])
    W = A[A.design.isin(ds)].pivot_table(index=["world", "n", "model", "seed"], columns="design", values="score",
                                         aggfunc="mean")
    if not all(d in W for d in ds):
        return pd.DataFrame(columns=["world", "n", "model", "seed", "ref"])
    r = W[ds].max(axis=1, skipna=False).dropna().rename("ref").reset_index()
    return r


def diff_cells(A: pd.DataFrame, design: str, comp, n=None) -> pd.DataFrame:
    C = A[A.design == design].groupby(["world", "n", "model", "seed"]).score.mean().rename("c").reset_index()
    m = C.merge(comp_frame(A, comp), on=["world", "n", "model", "seed"])
    m["value"] = m.c - m.ref
    if n is not None:
        m = m[m.n == n]
    return m


def slopes(A, design, comp) -> pd.DataFrame:
    d = diff_cells(A, design, comp)
    out = []
    for (w, mo, s), g in d.groupby(["world", "model", "seed"]):
        if g.n.nunique() < 3:
            continue
        out.append({"world": w, "model": mo, "seed": int(s),
                    "value": float(np.polyfit(np.log2(g.n.to_numpy(float) / 8.0), g.value.to_numpy(float), 1)[0])})
    return pd.DataFrame(out, columns=["world", "model", "seed", "value"])


def part_a_span(al: pd.DataFrame, B: int, bpB: int) -> tuple:
    A = al[al.model.isin(CHEAP)].copy()
    rows_s, rows_g, rows_m, rec = [], [], [], []
    for design, dlab in ((RAW, "raw-report coordinator"), (TOOL, "coordinator with a planner tool")):
        for comp, clab in COMPS:
            s = slopes(A, design, comp)
            r = NS.test(s, "less" if design == RAW else "greater", B)
            per = s.groupby("model").value.mean()
            rows_s.append([dlab, clab, len(s), f"{s3(r['est'])} [{s3(r['lo'])}, {s3(r['hi'])}]",
                           f"[{s3(r['lo2'])}, {s3(r['hi2'])}]", f"{int((s.value < 0).sum())} / {int((s.value > 0).sum())}",
                           f"{s3(r['lmm'])} ({f3(r['se'])}), {r['df']}", pf(r['p_a']), pf(r['p_b']),
                           "; ".join(f"{MLAB[m]} {s3(per[m])}" for m in CHEAP if m in per)])
            rec.append({"part": "A1", "design": design, "comp": comp, "units": len(s), "est": r["est"], "lo": r["lo"],
                        "hi": r["hi"], "lo2": r["lo2"], "hi2": r["hi2"], "lmm": r["lmm"], "se": r["se"],
                        "df": r["df"], "p_a": r["p_a"], "p_b": r["p_b"],
                        **{f"slope|{m}": float(per.get(m, np.nan)) for m in CHEAP}})
            c = diff_cells(A, design, comp, n=128)
            pooled = NS.test(c[["world", "model", "seed", "value"]], "less" if design == RAW else "greater", B)
            g = [dlab, clab, len(c), f"{pts(pooled['est'])} [{pts(pooled['lo'])}, {pts(pooled['hi'])}]", pf(pooled["p_b"])]
            for m in CHEAP:
                cm = c[c.model == m][["world", "model", "seed", "value"]]
                e, lo, hi = NS.mean_ci(cm, B)
                g.append(f"{pts(e)} [{pts(lo)}, {pts(hi)}]")
                rec.append({"part": "A2", "design": design, "comp": comp, "model": m, "est": e, "lo": lo, "hi": hi})
            rec.append({"part": "A2", "design": design, "comp": comp, "model": "pooled", "est": pooled["est"],
                        "lo": pooled["lo"], "hi": pooled["hi"], "p_b": pooled["p_b"]})
            rows_g.append(g)
    # breakpoints
    for comp, clab in COMPS:
        for m in CHEAP:
            cur = P.curves(al, RAW, m, comp)
            if not cur:
                continue
            bp = P.breakpoint(cur, bpB)
            x0 = math.log2(bp["sizes"][0]) + 1e-12
            ci = (f"[{P.nfmt(bp['lo'], 'below' if bp['lo'] <= x0 else None)}, "
                  f"{P.nfmt(bp['hi'], 'below' if bp['hi'] <= x0 else None)}]")
            rows_m.append([clab, MLAB[m], ", ".join(f"{n}: {pts(v)}" for n, v in zip(bp["sizes"], bp["D"])),
                           P.nfmt(bp["x"], bp["kind"], bp["sizes"][0]), ci])
            rec.append({"part": "A3", "design": RAW, "comp": comp, "model": m, "nstar_log2": bp["x"],
                        "kind": bp["kind"], "lo": bp["lo"], "hi": bp["hi"]})
    return rows_s, rows_g, rows_m, rec


# ---------------------------------------------------------------- A4: the span law against fixed comparators
def law_cells(al: pd.DataFrame) -> pd.DataFrame:
    """The T1 law's raw-report series (stored D(N) cells of scripts/nc_laws.py) with the comparator replaced by each
    fixed design: the same model's design (span study), the mean of that design over the three cheap models (other
    models' series, as check A's comparator), Gemini 2.5 Flash-Lite's design (Argon's frontier series, as its
    frontier comparator; neighbour-only Mosaic there is the fade-10 variant the frontier study ran)."""
    import nc_frontier_span as FS
    C = pd.read_csv(ROOT / "experiments/nc/laws/span_cells.csv")
    C = C[(C.design == RAW) & C.study.isin(["span", "oos1", "oos2", "frontier"])
          & ~C.series.str.contains("contact Mosaic")].copy()
    fs = FS.load_all()
    sc = al[al.model.isin(CHEAP)].groupby(["design", "model", "world", "n", "seed"]).score.mean()
    cheap_mean = al[al.model.isin(CHEAP)].groupby(["design", "world", "n", "seed", "model"]).score.mean() \
        .groupby(["design", "world", "n", "seed"]).agg(["mean", "size"])

    def ref(row, d):
        k = (row.world, int(row.n), int(row.seed))
        if row.study == "span":
            return sc.get((d, row.model_id) + k, np.nan)
        if row.study == "frontier":
            if d == CON:
                v = FS.score(fs["tb"], FS.MCF, FS.CHEAP, *k)
                return np.nan if v is None else v
            if int(row.n) <= 128:
                return sc.get((d, FS.CHEAP) + k, np.nan)
            v = FS.score(fs["tb"], d, FS.CHEAP, *k)
            return np.nan if v is None else v
        x = cheap_mean.loc[(d,) + k] if (d,) + k in cheap_mean.index else None
        return float(x["mean"]) if x is not None and x["size"] == 3 else np.nan
    for d in (BEE, MOS, THR, CON):
        C[f"S_{d}"] = [ref(r, d) for r in C.itertuples()]
    return C


def law_points(C: pd.DataFrame, col: str) -> pd.DataFrame:
    c = C.assign(D=C.S_c - C[col]).dropna(subset=["D"])
    w = c.groupby(["series", "model", "world", "n"]).D.mean().reset_index()
    p = w.groupby(["series", "model", "n"]).D.agg(["mean", "size"]).reset_index().rename(columns={"mean": "D"})
    # both worlds where the series ran both (the law's points: mean of the two worlds' means)
    nw = c.groupby(["series"]).world.nunique()
    p = p[[r.size == nw[r.series] for r in p.itertuples()]]
    p["x"] = np.log2(p.n / 8.0)
    return p[["series", "model", "n", "x", "D"]]


def t1_lomo(Pp: pd.DataFrame) -> dict:
    """T1 (per-model OLS of D on x over 8-32 drones) predicting beyond 32; tau and leave-one-model-out coverage of
    point +/- 1.96 tau_m (x - 2), tau_m from the other models' errors (scripts/nc_laws.py)."""
    E = []
    for s, g in Pp.groupby("series"):
        cal, test = g[g.n <= 32], g[g.n > 32]
        if len(cal) < 2 or not len(test):
            continue
        b, a = np.polyfit(cal.x, cal.D, 1)
        for r in test.itertuples():
            E.append({"series": s, "model": r.model, "n": int(r.n), "x": r.x, "obs": r.D, "pred": a + b * r.x,
                      "err": r.D - (a + b * r.x)})
    E = pd.DataFrame(E)
    if not len(E):
        return {"E": E, "tau": np.nan, "cov": 0, "pts": 0}
    tau = float(np.sqrt(np.mean(np.square(E.err / (E.x - 2)))))
    cov = []
    for m in E.model.unique():
        o, g = E[E.model != m], E[E.model == m]
        t_m = float(np.sqrt(np.mean(np.square(o.err / (o.x - 2))))) if len(o) else np.nan
        cov += list(np.abs(g.err) <= Z95 * t_m * (g.x - 2))
    return {"E": E, "tau": tau, "cov": int(np.sum(cov)), "pts": len(cov), "mae": float(E.err.abs().mean())}


def part_a_law(al: pd.DataFrame) -> tuple:
    C = law_cells(al)
    rows, rec = [], []
    cols = [("S_b", "as stored (the envelope of the law's points)")] + [(f"S_{d}", CLAB[d]) for d in (BEE, MOS, THR, CON)]
    for col, lab in cols:
        Pp = law_points(C, col)
        r = t1_lomo(Pp)
        E = r["E"]
        arg = E[E.model == "Gemini 4 Argon"] if len(E) else E
        rows.append([lab, Pp.series.nunique(), r["pts"], f"{r['cov']} of {r['pts']}", f"{r['tau']:.4f}",
                     f"{r.get('mae', np.nan):.3f}",
                     ", ".join(f"{int(x.n)}: {s3(x.err)}" for x in arg.itertuples()) if len(arg) else "-"])
        rec.append({"part": "A4", "comp": col, "series": Pp.series.nunique(), "points": r["pts"], "covered": r["cov"],
                    "tau": r["tau"], "mae": r.get("mae", np.nan)})
    return rows, rec


# ---------------------------------------------------------------- A5 and B: real time
def rt_load() -> pd.DataFrame:
    import nc_realtime_crossing as R
    df = R.load()
    extra = []
    for f in sorted((R.OUT / "main").glob("*/*/*/*/s*.json")):
        r = json.loads(f.read_text())
        arm = R.ARM_OF.get((r["design"], r["model"]))
        if arm is None:
            continue
        rt = r["result"].get("realtime") or {}
        tm = r.get("timing") or []
        ticks = len(r["result"].get("curve") or []) or 60
        drone_calls = sum(1 for x in tm if x[1] >= 0)
        extra.append({"arm": arm, "cond": r["condition"], "world": r["world"], "n": int(r["n"]), "seed": int(r["seed"]),
                      "ticks": ticks, "alive_ticks": rt.get("alive_ticks", np.nan),
                      "wait_ticks": rt.get("wait_ticks", np.nan), "drone_calls": drone_calls})
    return df.merge(pd.DataFrame(extra), on=["arm", "cond", "world", "n", "seed"], how="left")


def part_a_realtime(df: pd.DataFrame, B: int) -> tuple:
    import nc_realtime_crossing as R
    rows, rec = [], []

    def ref_fn(kind):
        if kind == "B":
            return lambda cond, w, n, s: R.best(df, cond, w, n, s)[0]
        return lambda cond, w, n, s: R.val(df, kind, cond, w, n, s)
    for kind, lab in (("B", "best of Flash-Lite's Mosaic and threshold drones (registered)"),
                      ("M", "Flash-Lite neighbour-only Mosaic"), ("T", "Flash-Lite threshold drones")):
        rf = ref_fn(kind)

        def Dr(w, n, s, rf=rf):
            return R.diff(R.val(df, "A", "realistic", w, n, s), rf("realistic", w, n, s))
        p1 = NS.test(R.units_mean(Dr, R.POOL_P1)[["world", "model", "seed", "value"]], "less", B)
        p2 = NS.test(R.units_slope(Dr, R.SIZES, min_points=4)[["world", "model", "seed", "value"]], "less", B)
        bys = []
        for n in R.SIZES:
            v = [Dr(w, n, s) for w in R.WORLDS for s in R.SEEDS]
            v = [x for x in v if x is not None]
            bys.append((n, float(np.mean(v)) if v else np.nan))
        x, kind_n = R.crossing([n for n, _ in bys], [d for _, d in bys])
        nstar = {"below": "below 16", "beyond": "beyond 256"}.get(kind_n) or f"{2 ** x:.0f}"
        rows.append([lab, f"{pts(p1['est'])} [{pts(p1['lo'])}, {pts(p1['hi'])}]", pf(p1["p_a"]), pf(p1["p_b"]),
                     f"{pts(p2['est'])} [{pts(p2['lo'])}, {pts(p2['hi'])}]", pf(p2["p_a"]), pf(p2["p_b"]),
                     ", ".join(f"{n}: {pts(d)}" for n, d in bys), nstar])
        rec.append({"part": "A5", "comp": kind, "p1": p1["est"], "p1_lo": p1["lo"], "p1_hi": p1["hi"],
                    "p1_pa": p1["p_a"], "p1_pb": p1["p_b"], "p2": p2["est"], "p2_lo": p2["lo"], "p2_hi": p2["hi"],
                    "p2_pa": p2["p_a"], "p2_pb": p2["p_b"], "nstar": nstar})
    return rows, rec


def part_b(df: pd.DataFrame, al: pd.DataFrame, B: int) -> tuple:
    """Fig. 8c data with Argon's Mosaic, and decision cadence."""
    lab = {"A": "Argon coordinator", "S": "Argon two-level coordinator", "AM": "Argon neighbour-only Mosaic",
           "M": "Flash-Lite neighbour-only Mosaic", "T": "Flash-Lite threshold drones"}
    fig, rows_f = [], []
    for arm in ("A", "S", "AM", "M", "T"):
        for n in sorted(df.n.unique()):
            d = df[(df.arm == arm) & (df.cond == "realistic") & (df.n == n)]
            if not len(d):
                continue
            e, lo, hi = NS.mean_ci(d.assign(value=d.score, model=arm)[["world", "model", "seed", "value"]], B)
            fig.append({"arm": arm, "label": lab[arm], "n": int(n), "cells": len(d),
                        "seeds": ",".join(map(str, sorted(d.seed.unique()))), "mean": e, "lo": lo, "hi": hi})
    F = pd.DataFrame(fig)
    for arm in ("AM", "A", "M", "T"):
        g = F[(F.arm == arm) & F.n.isin([32, 64])]
        rows_f.append([lab[arm]] + [f"{100 * r.mean:.1f} [{100 * r.lo:.1f}, {100 * r.hi:.1f}] ({r.cells}; seeds {r.seeds})"
                                    for r in g.itertuples()])
    # paired: Argon Mosaic minus Argon coordinator on the AM cells, and minus Flash-Lite Mosaic
    import nc_realtime_crossing as R
    am_seeds = sorted(df[df.arm == "AM"].seed.unique())
    pair = []
    for other, olab in (("A", "Argon coordinator"), ("M", "Flash-Lite neighbour-only Mosaic"),
                        ("T", "Flash-Lite threshold drones")):
        u = R.units_mean(lambda w, n, s, o=other: R.diff(R.val(df, "AM", "realistic", w, n, s),
                                                         R.val(df, o, "realistic", w, n, s)), R.POOL_P6, seeds=am_seeds)
        r = NS.test(u[["world", "model", "seed", "value"]], "greater", B)
        pair.append([f"Argon neighbour-only Mosaic minus {olab}", len(u),
                     f"{pts(r['est'])} [{pts(r['lo'])}, {pts(r['hi'])}]", pf(r["p_a"]), pf(r["p_b"])])
    # cadence in real time
    cad = []
    for cond in ("ideal", "realistic"):
        for arm in ("A", "M", "T"):
            d = df[(df.arm == arm) & (df.cond == cond)]
            for n in (16, 64, 256):
                x = d[d.n == n]
                if not len(x):
                    continue
                if arm == "A" and x.coord_cycles.sum() == 0:
                    ep, gap, per = np.nan, np.nan, np.nan            # epochs are not counted without the constraints
                elif arm == "A":
                    ep = (x.coord_cycles / x.ticks).mean()
                    gap = (x.ticks / x.coord_cycles.clip(lower=1)).mean()
                    per = (x.applied / x.alive_ticks).mean()
                else:
                    ep, gap = np.nan, np.nan
                    per = (x.drone_calls / x.alive_ticks).mean()
                cad.append([cond, lab[arm], n, f3(ep) if np.isfinite(ep) else "-",
                            f"{gap:.2f}" if np.isfinite(gap) else "-", f3(per), f"{x.wait.mean():.3f}",
                            f"{x.score.mean():.3f}"])
    # cadence in the turn-based span worlds: share of alive drone-ticks idle (waiting for a decision)
    tb = []
    A = al[al.model.isin(CHEAP) | (al.model == "planner")]
    for d, dl in ((RAW, "raw-report coordinator"), (TAB, "state-table coordinator"), (TOOL, "coordinator with a planner tool"),
                  (GRD, "greedy planner (no model)"), (THR, "response-threshold drones"), (CON, "Mosaic, neighbour-only relay"),
                  (MOS, "Mosaic, whole-network relay"), (BEE, "bee")):
        x = A[A.design == d]
        tb.append([dl] + [f"{x[x.n == n].idle.mean():.3f}" for n in (8, 32, 128)])
    return F, rows_f, pair, cad, tb


# ============================================================================= C: greedy planner
def section(text: str, head: str) -> str:
    i = text.find(head)
    if i < 0:
        return ""
    j = text.find("\n## ", i + len(head))
    return text[i:j if j > 0 else len(text)]


def grab(sec: str, pattern: str, group=1, flags=0):
    m = re.search(pattern, sec, flags)
    return m.group(group) if m else "-"


def part_c(al: pd.DataFrame, B: int, results: str) -> tuple:
    rows = []
    A = al
    plan = A[A.design == GRD].groupby(["world", "n", "seed"]).score.mean()
    for comp, clab in COMPS:
        ref = comp_frame(A[A.model.isin(CHEAP)], comp).groupby(["world", "n", "seed"]).ref.mean()  # models averaged
        k = plan.index.intersection(ref.index)
        d = (plan[k] - ref[k]).rename("value").reset_index().assign(model="planner")
        c = d[d.n == 128][["world", "model", "seed", "value"]]
        e, lo, hi = NS.mean_ci(c, B)
        rows.append([clab, len(c), f"{pts(e)} [{pts(lo)}, {pts(hi)}]"])
    chk = section(results, "## Reviewer checks: Gemini 3.6 Flash's own comparator and the planner under failures")
    cpl = section(results, "## Coupled districts: where local rules should lose")
    ctl = section(results, "## The coordinator with a planner tool in coupled districts")
    fail = []
    for name in ("base silent (ticks 15-44)", "radios reach 3 cells", "false reports", "slow, lossy links (mesh radio)"):
        m = re.search(r"^\| " + re.escape(name) + r" \| (\d+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \| "
                      r"([^|]+) \| ([^|]+) \|", chk, re.M)
        if m:
            fail.append([name, m.group(2).strip(), m.group(4).strip(), m.group(6).strip(), m.group(7).strip(),
                         m.group(8).strip()])
    k2 = grab(cpl, r"\| K2 \| [^|]+ \| 6 cells \| ([^|]+) \|")
    argon_minus_plan = grab(cpl, r"minus the greedy planner ([+-][0-9.]+ \[[^\]]+\])")
    tool_minus_argon = grab(ctl, r"Tool-using coordinator minus the Argon coordinator at c = 0.75 \(secondary, two-sided\): "
                                 r"([+-][0-9.]+ \[[^\]]+\])")
    dist = grab(cpl, r"S3-centre-greedy-district-64 \| [^|]+ \| 6 series \| ([^|]+) \|")
    facts = {"K2": k2.strip(), "argon_minus_planner_c075": argon_minus_plan, "tool_minus_argon_c075": tool_minus_argon,
             "district_planner_slope_c": dist.strip()}
    return rows, fail, facts


# ============================================================================= D: evolution
def part_d(results: str) -> tuple:
    base = ROOT / "experiments/nc/evo_regimes/evolve"
    rows = []
    lines = []
    for mdir in sorted(base.iterdir()):
        for rdir in sorted(mdir.iterdir()):
            for f in sorted(rdir.glob("line*.json")):
                lines.append((mdir.name, rdir.name, f))
    sc_evo = ROOT / "experiments/nc/strong_checks/evo"
    for f in sorted(sc_evo.rglob("line*.json")):
        lines.append(("gemini-3.1-flash-lite (second model)", f.parent.name, f))
    space = None
    for model, reg, f in lines:
        h = json.loads(f.read_text())
        keys = [g["key"] for gen in h for g in gen["population"]]
        evals = sum(len(g.get("scores") or {}) for gen in h for g in gen["population"])
        rows.append([model, reg, f.stem, len(h), len(keys), len(set(keys)), evals, h[-1]["population"][0]["key"]])
    uni = {}
    for model, reg, f in lines:
        h = json.loads(f.read_text())
        uni.setdefault((model, reg), set()).update(g["key"] for gen in h for g in gen["population"])
    for (model, reg), u in uni.items():
        rows.append([model, reg, "all lines", "-", "-", len(u), "-", "-"])
    ev = section(results, "## Evolution across regimes")
    m1 = section(results, "## Searching the design space of whole teams: a colony evolver against five search methods")
    held = {}
    for d in ("coordinator", "threshold2", "Mosaic", "mosaic-11101-con-f10 (winner R1/0)", "mosaic-10110-con-f20 (winner R2/1)"):
        m = re.search(r"^\| " + re.escape(d) + r" \| ([^|]+) \| ([^|]+) \| ([^|]+) \|", ev, re.M)
        held[d] = [x.strip() for x in m.groups()] if m else ["-"] * 3
    s2 = {k: grab(ev, r"\| " + k + r" \| [^|]+ \| \d+ \| ([^|]+) \|").strip() for k in ("S2-R0", "S2-R1", "S2-R2")}
    j = m1.find("### Held-out fraction rescued by method and regime")
    m1 = m1[j:m1.find("### Secondary", j)] if j >= 0 else ""
    meth = {}
    for k in ("A truncation evolution", "B random search", "C TPE", "D LLM designer \\(ADAS-style\\)",
              "E LLM island evolution \\(FunSearch-style\\)", "colony-v5 colony evolver", "anchor: threshold drones",
              "anchor: hand-made Mosaic", "anchor: coordinator"):
        m = re.search(r"^\| " + k + r" \| ([^|]+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \|", m1, re.M)
        meth[k.replace("\\", "")] = [x.strip() for x in m.groups()] if m else ["-"] * 4
    genome = grab(ev, r"(\d+) distinct designs")
    return rows, held, s2, meth, genome, space


# ============================================================================= E: registration and Mosaic tests
def git_date(commit: str) -> str:
    try:
        return subprocess.run(["git", "show", "-s", "--format=%cI", commit], cwd=ROOT, capture_output=True,
                              text=True, timeout=30).stdout.strip()[:16] or "-"
    except Exception:  # noqa: BLE001
        return "-"


def git_first_add(fname: str) -> str:
    try:
        out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%h", "--", f"paper_nc/notes/{fname}"],
                             cwd=ROOT, capture_output=True, text=True, timeout=60).stdout.split()
        return out[-1] if out else "-"
    except Exception:  # noqa: BLE001
        return "-"


def part_e(results: str) -> tuple:
    tex = (ROOT / "paper_nature/supplement.tex").read_text()
    i = tex.find(r"\label{tab:supp-prereg}")
    body = tex[i:tex.find(r"\end{longtable}", i)]
    rows = []
    for ln in body.splitlines():
        m = re.match(r"(.+?) & \\texttt\{(.+?)\} & \\texttt\{([0-9a-f]+)\} & (.+?) \\\\\s*$", ln.strip())
        if not m:
            continue
        study, fname, commit, timing = m.groups()
        fname = fname.replace("\\_", "_")
        t = timing.lower()
        cat = ("committed after runs began" if re.search(r"committed after (they|it) began", t) else
               "development protocol, before development" if ("before development" in t or "before any router" in t)
               else
               "audit note" if "audit note" in t else
               "analysis plan, before analysis" if "before analysis" in t else
               "predictions, before the study's runs" if "predictions" in fname or "before the study's runs" in t else
               "committed before runs")
        first = git_first_add(fname)
        rows.append([study.replace("\\_", "_"), fname, commit, first, "yes" if first.startswith(commit) else "no",
                     git_date(commit), cat])
    cats = pd.Series([r[6] for r in rows]).value_counts()
    con = section(results, "## Developed nature-inspired design: development and held-out confirmation")
    H = []
    for k in range(1, 8):
        m = re.search(r"^\| H" + str(k) + r" \| ([^|]+) \| (\d+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \| "
                      r"([^|]+) \|", con, re.M)
        if m:
            H.append(["H" + str(k)] + [x.strip() for x in m.groups()])
    return rows, cats, H


# ============================================================================= assembly
def build(B: int, bpB: int) -> tuple:
    OUT.mkdir(parents=True, exist_ok=True)
    results = RESULTS.read_text()
    al, _ = P.load()
    s_rows, g_rows, m_rows, recA = part_a_span(al, B, bpB)
    law_rows, recL = part_a_law(al)
    rt = rt_load()
    rt_rows, recR = part_a_realtime(rt, B)
    F, rows_f, pair, cad, tb = part_b(rt, al, B)
    c_rows, c_fail, c_facts = part_c(al, B, results)
    d_rows, d_held, d_s2, d_meth, d_genome, _ = part_d(results)
    e_rows, e_cats, e_H = part_e(results)
    pd.DataFrame(recA + recL + recR).to_csv(OUT / "fixed_comparators.csv", index=False)
    F.to_csv(OUT / "fig8c_realtime_arms.csv", index=False)

    L = [HEAD, "",
         ("Stored episodes only (no model call, no API cost). Code: scripts/nc_v28_analyses.py, which reuses the loaders "
          "and statistics of scripts/nc_span.py, scripts/nc_planner_tool.py, scripts/nc_laws.py and "
          "scripts/nc_realtime_crossing.py; tables in experiments/nc/v28 (fixed_comparators.csv, "
          "fig8c_realtime_arms.csv). Everything here is exploratory and was computed after the v27 referee reports. "
          f"Bootstrap: {B:,} cluster resamples of world instances (seeds within world type, models fixed); two-way: "
          f"models also resampled; breakpoints: {bpB:,} resamples. Mixed model: the span study's model (random "
          "intercept for the world instance, fixed effects for model), t reference with world instances minus world "
          "types degrees of freedom. 'Points' are percentage points of victims rescued."), ""]
    L += ["### A1. Slope per doubling of the coordinator minus each fixed decentralized design", "",
          ("Units: series (world, model, seed) of the three inexpensive models, 8 to 128 drones; slope of the cell "
           "difference on log2(N/8). The first row reproduces the span study's registered P1. Signs: series with a "
           "negative / positive slope. p(a): one-sided bootstrap (raw-report: slope < 0; planner tool: slope > 0); "
           "p(b): the mixed model's one-sided p."), ""]
    L += md_table(["centre", "comparator", "series", "slope [95% CI]", "two-way 95% CI", "negative / positive",
                   "mixed model (SE), df", "p(a)", "p(b)", "mean slope by model"], s_rows) + [""]
    L += ["### A2. With 128 drones: each centre minus each fixed design (percentage points)", "",
          "Pooled: the three inexpensive models, both worlds, seeds 0-2 (18 cells); p(b): the mixed model's one-sided "
          "p (raw-report: gap below zero; planner tool: gap above zero). By model: 6 cells each.", ""]
    L += md_table(["centre", "comparator", "cells", "pooled [95% CI]", "p(b)"] + [MLAB[m] for m in CHEAP], g_rows) + [""]
    L += ["### A3. Breakpoint N* against each fixed design", "",
          "D(N) in percentage points (mean of the two worlds' means over seeds 0-2); N* and its interval by the "
          "planner-tool analysis's crossing rule.", ""]
    L += md_table(["comparator", "model", "D(N) by team size", "N*", "95% interval"], m_rows) + [""]
    L += ["### A4. The T1 span law with each fixed comparator", "",
          ("Raw-report series of the law's model comparison (span study, the out-of-sample models and Argon's frontier "
           "series to 1,024 drones) with D recomputed against each fixed design: the same model's design for the three "
           "inexpensive models; that design averaged over the three inexpensive models for the other models; Gemini "
           "2.5 Flash-Lite's design for Argon (neighbour-only Mosaic there is the fade-10 variant the frontier study "
           "ran; bee and whole-network Mosaic were not run beyond 128 drones, so those rows lack Argon's 256-1,024 "
           "points). T1: per-series least squares of D on log2(N/8) over 8-32 drones; held-out points beyond 32 drones; "
           "coverage: inside point +/- 1.96 tau_m (log2 N - 5) with tau_m from the other models' errors."), ""]
    L += md_table(["comparator", "series", "held-out points", "covered", "tau", "MAE", "Argon errors (observed minus predicted)"],
                  law_rows) + [""]
    L += ["### A5. The real-time study against each Flash-Lite design alone", "",
          ("Argon's flat coordinator minus the comparator under the realistic constraints (seeds 0-3, both worlds). "
           "P1: pooled over 32-256 drones; P2: slope per doubling over 16-256 drones; N*: the registered crossing "
           "rule. p(a), p(b): one-sided bootstrap and linear-model p (registered methods; no Holm here)."), ""]
    L += md_table(["comparator", "P1 [95% CI]", "p(a)", "p(b)", "P2 per doubling [95% CI]", "p(a)", "p(b)",
                   "D by size", "N*"], rt_rows) + [""]
    L += ["### B. Real time: Argon's own Mosaic and decision cadence", "",
          ("Fraction rescued (%) under the realistic constraints with 32 and 64 drones, mean over cells with the 95% "
           "cluster-bootstrap interval (cells; seeds). Argon's neighbour-only Mosaic (fade 10) is the only Argon "
           "decentralized design run in real time; no Argon threshold drones or Argon Mosaic were run at 16, 128 or "
           "256 drones. The full series for Fig. 8c is in experiments/nc/v28/fig8c_realtime_arms.csv."), ""]
    L += md_table(["arm", "32 drones", "64 drones"], rows_f) + [""]
    L += ["Paired on the Argon-Mosaic cells (world instances; mean over 32 and 64 drones; one-sided for > 0):", ""]
    L += md_table(["difference", "instances", "estimate [95% CI]", "p(a)", "p(b)"], pair) + [""]
    L += [("Decision cadence in the real-time study. Coordinator: decision epochs per tick (it may decide on even ticks "
           "once its previous call has returned), mean ticks between epochs, and orders applied per alive drone-tick. "
           "Drones: model calls per alive drone-tick (a drone calls when idle; in the realistic condition its decision "
           "takes the call's simulated time). Waiting: share of alive drone-ticks spent waiting for a decision. The "
           "real-time layer logs the coordinator's epochs and applied orders only under the constraints ('-')."), ""]
    L += md_table(["condition", "arm", "drones", "epochs per tick", "ticks between epochs",
                   "decisions per drone-tick", "waiting share", "fraction rescued"], cad) + [""]
    L += [("Turn-based span worlds (no call time): share of alive drone-ticks idle, by design and team size (mean over "
           "worlds, seeds 0-2 and the three inexpensive models). Every centre here decides every 2 ticks; drones decide "
           "when idle. No stored run gives a coordinator a one-tick cadence or restricts it to its drones' district "
           "menus with that cadence; the batched coordinator keeps the two-tick epochs."), ""]
    L += md_table(["design", "8 drones", "32 drones", "128 drones"], tb) + [""]
    lc = al[(al.design == RAW) & al.model.isin(CHEAP)].groupby("model").list_cost.agg(["sum", "size"])
    L += [("List price of the stored raw-report coordinator episodes of the span study (the cells a cadence-equalized "
           "rerun would repeat): " + "; ".join(f"{MLAB[m]} US${lc.loc[m, 'sum']:.2f} over {int(lc.loc[m, 'size'])} "
                                              "episodes" for m in CHEAP if m in lc.index) + "."), ""]
    L += ["### C. The greedy planner (no language model)", "",
          "With 128 drones: planner minus each comparator (comparators averaged over the three inexpensive models; 6 "
          "cells, both worlds, seeds 0-2; percentage points).", ""]
    L += md_table(["comparator", "cells", "planner minus comparator [95% CI]"], c_rows) + [""]
    L += ["Under failures (from 'Reviewer checks ... check B'; loss = baseline minus failure, fractions):", ""]
    L += md_table(["failure", "planner's loss [95% CI]", "coordinator's loss", "Mosaic's loss (seeds 3-5)",
                   "planner minus Mosaic", "Argon coordinator's loss"], c_fail) + [""]
    L += [(f"Coupled districts (64 drones, c = 0.75): greedy planner minus the best local design {c_facts['K2']} "
           f"(registered K2); Gemini 4 Argon's raw-report coordinator minus the greedy planner "
           f"{c_facts['argon_minus_planner_c075']}; the coordinator with a planner tool minus Argon's coordinator "
           f"{c_facts['tool_minus_argon_c075']}; slope on c of the district-bound planner {c_facts['district_planner_slope_c']}. "
           "The planner was not run in NatureEnv, so the lying-scouts mission has no planner result."), ""]
    L += ["### D. Evolution: what was supplied and the strongest baselines", "",
          (f"Genome space supplied (evolution across conditions): {d_genome} distinct designs (control: one- or two-level "
           "coordinator or self-deciding drones; channels: none, bee with 4 variants, threshold with 3 genes, wolf with "
           "roles on or off, Mosaic with five binary genes, relay network or contact, fade 0, 10 or 20). Per line: "
           "generations, genomes evaluated, distinct genomes, scored training episodes and the final best genome."), ""]
    L += md_table(["model", "condition", "line", "generations", "genomes evaluated", "distinct", "training episodes",
                   "final best"], d_rows) + [""]
    L += ["Held-out fraction rescued (evolution across conditions; Gemini 2.5 Flash-Lite):", ""]
    L += md_table(["design", "R0 small, benign", "R1 64 drones", "R2 base failure"],
                  [[k] + v for k, v in d_held.items()]) + [""]
    L += [(f"Winners minus the best named design in each condition (secondary S2): R0 {d_s2['S2-R0']}; R1 "
           f"{d_s2['S2-R1']}; R2 {d_s2['S2-R2']}."), ""]
    L += ["Search-method round 1 (same genome and budget per line, four lines per method; held-out):", ""]
    L += md_table(["method", "R0", "R1 (64 drones)", "R2", "T coupled"], [[k] + v for k, v in d_meth.items()]) + [""]
    L += ["### E. Registration timing and the Mosaic hub-failure tests", "",
          ("Supplementary Table 8, with the first commit that added each file (git) and that commit's date (UTC). "
           "Category from the table's timing column."), ""]
    L += md_table(["study", "file", "commit (table)", "first commit adding it", "same", "date", "category"], e_rows) + [""]
    after = int(e_cats.get("committed after runs began", 0))
    same = sum(1 for r in e_rows if r[4] == "yes")
    L += ["Counts: " + "; ".join(f"{k} {v}" for k, v in e_cats.items()) + f" (total {len(e_rows)}); files not "
          f"committed after runs began: {len(e_rows) - after}; table commit equal to the first commit adding the file: "
          f"{same} of {len(e_rows)}. The first main grids have no file (only models and grids were fixed in advance; "
          "Table 'The studies at a glance').", ""]
    L += ["Mosaic confirmation (held-out cells; Holm-adjusted p in brackets):", ""]
    L += md_table(["test", "prediction", "units", "estimate [95% CI]", "p(a) (Holm)", "mixed model (SE), df",
                   "p(b) (Holm)", "for / against", "outcome"], e_H) + [""]
    md = "\n".join(L) + "\n"
    return md, {"A": recA, "L": recL, "R": recR, "F": F, "pair": pair, "cad": cad, "tb": tb, "C": c_rows,
                "Cf": c_fail, "Cx": c_facts, "D": d_rows, "Dh": d_held, "Ds2": d_s2, "Dm": d_meth, "E": e_rows,
                "Ec": e_cats, "H": e_H}


def write_md(md: str):
    text = RESULTS.read_text()
    i = text.find(HEAD)
    if i >= 0:
        j = text.find("\n## ", i + len(HEAD))
        text = text[:i] + md.rstrip("\n") + ("\n" + text[j:] if j > 0 else "\n")
    else:
        text = text.rstrip("\n") + "\n\n" + md
    RESULTS.write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--bp-boot", type=int, default=10000)
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    md, _ = build(a.boot, a.bp_boot)
    if a.print or a.no_md:
        print(md)
    if not a.no_md:
        write_md(md)


if __name__ == "__main__":
    main()
