#!/usr/bin/env python3
"""Analysis of P-concurrency (pre-registered in registrations/prereg_p-concurrency.md; written before any episode).

Cells: (world, N, seed), worlds rt-clustered and rt-wildfire, N = 16-256, seeds of the complete K = 4 seed blocks (0-3
when all four ran). New: arms M (Mosaic with contact relay, fade 10) and T (threshold2), Gemini 2.5 Flash-Lite, under
the realistic constraints with at most K calls in flight (conditions q4, q16; experiments/nc/v30/P-concurrency/main).
Stored (experiments/nc/realtime_crossing/main/realistic, never rerun): arm A (Gemini 4 Argon flat coordinator, one call
at a time) and arms M and T without a cap. B_c = the best decentralized design of a cell in condition c (the higher
score of M and T; ties to Mosaic, the real-time study's rule); B^eff_c = the higher rescue speed (mean of the rescue
curve over the episode's ticks) of M and T.

Registered family (prereg section 6), Holm within each method over C1-C7:
  C1  K=4: A - B_q4, mean over 32-256 drones per world instance, < 0                        (primary)
  C2  K=4: least-squares slope of A - B_q4 on log2 N (16-256), < 0
  C3  K=4: M_q4 - A, mean over 128-256 drones, > 0
  C4  K=4: T_q4 - A, mean over 128-256 drones, > 0
  C5  B_q4 - B_uncapped (fraction rescued), 128-256 drones, < 0
  C6  B^eff_q4 - B^eff_uncapped (rescue speed), 128-256 drones, < 0
  C7  (M_q4 - T_q4) - (M_unc - T_unc) in rescue speed, 128-256 drones, < 0
Methods (as in the real-time study, scripts/nc_realtime_crossing.py): (a) cluster bootstrap over world instances, seeds
resampled within worlds (10,000 resamples; scripts/nc_span.py test); (b) linear model with sum-coded world effects, t
reference (df: instances minus worlds). The two-way bootstrap (models x world instances) of scripts/nc_span.py equals the
one-way bootstrap here (one model per arm) and is reported only as the interval it gives. Supported: both Holm-adjusted p
below 0.05 and the estimate in the predicted direction ('bootstrap only' when only (a) is).
Manipulation check M1 (not in the family): waiting share of each arm, K=4 minus uncapped, at 256 drones, > 0.

  python3 scripts/nc_v30_p_concurrency.py analyze [--write]    # --write: results.json, summary.md, RESULTS_NC.md section
  python3 scripts/nc_v30_p_concurrency.py planted              # the tests on planted data (no episode needed)
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_realtime_crossing as RX  # noqa: E402
import nc_span as NS  # noqa: E402

OUT = ROOT / "experiments/nc/v30/P-concurrency"
STORED = ROOT / "experiments/nc/realtime_crossing"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
PREREG = "paper_nc/notes/prereg_p-concurrency.md"
HEADING = "## P-concurrency: real time with at most 4 or 16 model calls in flight (pre-registered)"
BOOT = 10000
CAP = 15.0
WORLDS = RX.WORLDS
SIZES = RX.SIZES
SEEDS = (0, 1, 2, 3)
POOL_C1 = (32, 64, 128, 256)
POOL_BIG = (128, 256)
U = "realistic"                      # the stored uncapped condition
LABEL = {"A": "Argon flat coordinator (stored)", "M": "Mosaic (contact relay), Flash-Lite",
         "T": "threshold2, Flash-Lite", "B": "best decentralized design"}
COND_LABEL = {U: "no cap (stored)", "q4": "K = 4", "q16": "K = 16"}


# ----------------------------------------------------------------------------- data
def _load(out: Path) -> pd.DataFrame:
    keep = RX.OUT
    RX.OUT = out
    try:
        return RX.load("main")
    finally:
        RX.OUT = keep


def queue_stats(out: Path = OUT) -> pd.DataFrame:
    rows = []
    for f in sorted((out / "main").glob("*/*/*/*/s*.json")):
        r = json.loads(f.read_text())
        q = (r.get("llm") or {}).get("queue") or {}
        rows.append({"cond": r["condition"], "design": r["design"], "world": r["world"], "n": int(r["n"]),
                     "seed": int(r["seed"]), "mean_wait_s": q.get("mean_wait_s", np.nan),
                     "max_wait_s": q.get("max_wait_s", np.nan), "share_over_tick": q.get("share_wait_over_tick", np.nan)})
    return pd.DataFrame(rows)


def load() -> tuple:
    """(data frame of stored and new cells, seeds of the complete K = 4 blocks, seeds of complete K = 16 256-drone blocks)."""
    st = _load(STORED)
    st = st[(st.cond == U) & st.arm.isin(["A", "M", "T"]) & st.seed.isin(SEEDS)]
    new = _load(OUT) if (OUT / "main").exists() else st.iloc[0:0]
    new = new[new.arm.isin(["M", "T"])]
    df = pd.concat([st, new], ignore_index=True)
    return df, complete_seeds(df, "q4", SIZES), complete_seeds(df, "q16", (256,))


def complete_seeds(df, cond, sizes) -> list:
    out = []
    for s in SEEDS:
        sub = df[(df.cond == cond) & (df.seed == s)]
        need = {(a, w, n) for a in ("M", "T") for w in WORLDS for n in sizes}
        if need <= set(zip(sub.arm, sub.world, sub.n)):
            out.append(s)
    return out


# ----------------------------------------------------------------------------- per-cell quantities
def v(df, arm, cond, w, n, s, col="score"):
    return RX.val(df, arm, cond, w, n, s, col)


def B(df, cond, w, n, s):
    return RX.best(df, cond, w, n, s)[0]


def Beff(df, cond, w, n, s):
    xs = [x for x in (v(df, "M", cond, w, n, s, "eff"), v(df, "T", cond, w, n, s, "eff")) if x is not None]
    return max(xs) if len(xs) == 2 else None


def d(a, b):
    return None if a is None or b is None else a - b


def D(df, cond, w, n, s):
    return d(v(df, "A", U, w, n, s), B(df, cond, w, n, s))


def C7(df, w, n, s):
    a = d(v(df, "M", "q4", w, n, s, "eff"), v(df, "T", "q4", w, n, s, "eff"))
    b = d(v(df, "M", U, w, n, s, "eff"), v(df, "T", U, w, n, s, "eff"))
    return d(a, b)


# ----------------------------------------------------------------------------- registered tests
FAMILY = [
    ("C1", "K=4: Argon flat coordinator minus the best decentralized design, pooled over 32-256 drones, < 0", "less"),
    ("C2", "K=4: slope of that difference per doubling of N (16-256 drones) < 0", "less"),
    ("C3", "K=4: Mosaic minus the Argon flat coordinator, 128-256 drones, > 0", "greater"),
    ("C4", "K=4: threshold2 minus the Argon flat coordinator, 128-256 drones, > 0", "greater"),
    ("C5", "the cap's cost to the best decentralized design (fraction rescued, K=4 minus no cap), 128-256 drones, < 0",
     "less"),
    ("C6", "the same in rescue speed (mean fraction rescued over the episode), 128-256 drones, < 0", "less"),
    ("C7", "rescue speed: (Mosaic minus threshold2) under K=4 minus the same without a cap, 128-256 drones, < 0", "less"),
]


def unit_frames(df, seeds) -> dict:
    um, us = RX.units_mean, RX.units_slope
    return {
        "C1": um(lambda w, n, s: D(df, "q4", w, n, s), POOL_C1, seeds=seeds, min_sizes=len(POOL_C1)),
        "C2": us(lambda w, n, s: D(df, "q4", w, n, s), SIZES, seeds=seeds, min_points=len(SIZES)),
        "C3": um(lambda w, n, s: d(v(df, "M", "q4", w, n, s), v(df, "A", U, w, n, s)), POOL_BIG, seeds=seeds,
                 min_sizes=2),
        "C4": um(lambda w, n, s: d(v(df, "T", "q4", w, n, s), v(df, "A", U, w, n, s)), POOL_BIG, seeds=seeds,
                 min_sizes=2),
        "C5": um(lambda w, n, s: d(B(df, "q4", w, n, s), B(df, U, w, n, s)), POOL_BIG, seeds=seeds, min_sizes=2),
        "C6": um(lambda w, n, s: d(Beff(df, "q4", w, n, s), Beff(df, U, w, n, s)), POOL_BIG, seeds=seeds, min_sizes=2),
        "C7": um(lambda w, n, s: C7(df, w, n, s), POOL_BIG, seeds=seeds, min_sizes=2),
    }


def registered_tests(df, seeds, B_: int = BOOT) -> list:
    U_ = unit_frames(df, seeds)
    T = []
    for name, text, alt in FAMILY:
        u = U_[name]
        r = NS.test(u[["world", "model", "seed", "value"]], alt, B_) if len(u) >= 4 else None
        T.append({"test": name, "text": text, "alt": alt, "unit": "instances", "d": u, "r": r})
    ha = NS.holm([t["r"]["p_a"] if t["r"] else np.nan for t in T])
    hb = NS.holm([t["r"]["p_b"] if t["r"] else np.nan for t in T])
    for t, a, b in zip(T, ha, hb):
        t["holm_a"], t["holm_b"] = a, b
        r = t["r"]
        if r is None:
            t["verdict"] = "not testable (fewer than two complete seed blocks)"
            continue
        right = (r["est"] < 0) if t["alt"] == "less" else (r["est"] > 0)
        t["verdict"] = ("supported" if (a < 0.05 and b < 0.05 and right) else
                        ("bootstrap only" if (a < 0.05 and right) else "not supported"))
    return T


def manipulation(df, seeds, B_: int = BOOT) -> list:
    out = []
    for arm in ("M", "T"):
        vals = {(w, s): d(v(df, arm, "q4", w, 256, s, "wait"), v(df, arm, U, w, 256, s, "wait"))
                for w in WORLDS for s in seeds}
        vals = {k: x for k, x in vals.items() if x is not None}
        m, lo, hi, k = RX.mean_ci(vals, B_)
        out.append({"arm": arm, "mean": m, "lo": lo, "hi": hi, "instances": k, "held": bool(lo > 0)})
    return out


# ----------------------------------------------------------------------------- descriptive tables
def series_table(df, seeds, col="score", B_: int = 2000) -> list:
    rows = []
    specs = [("A", U)] + [(a, c) for c in ("q4", "q16", U) for a in ("M", "T", "B")]
    for arm, cond in specs:
        by = {}
        for n in SIZES:
            vals = {}
            for w in WORLDS:
                for s in seeds:
                    if arm == "B":
                        x = B(df, cond, w, n, s) if col == "score" else (Beff(df, cond, w, n, s) if col == "eff" else None)
                    else:
                        x = v(df, arm, cond, w, n, s, col)
                    if x is not None and np.isfinite(x):
                        vals[(w, s)] = x
            if vals:
                by[n] = RX.mean_ci(vals, B_)
        if by:
            rows.append({"arm": arm, "cond": cond, "by": by})
    return rows


def diff_table(df, seeds, B_: int = 2000) -> list:
    out = []
    for lab, fn in (("A minus best decentralized, K = 4", lambda w, n, s: D(df, "q4", w, n, s)),
                    ("A minus best decentralized, K = 16", lambda w, n, s: D(df, "q16", w, n, s)),
                    ("A minus best decentralized, no cap (stored)", lambda w, n, s: D(df, U, w, n, s))):
        by = {}
        for n in SIZES:
            vals = {(w, s): fn(w, n, s) for w in WORLDS for s in seeds if fn(w, n, s) is not None}
            if vals:
                by[n] = RX.mean_ci(vals, B_)
        if by:
            out.append({"label": lab, "by": by})
    return out


def cost_table(df, seeds) -> list:
    rows = []
    sub = df[df.seed.isin(seeds) & df.arm.isin(["M", "T"])]
    for (arm, cond, n), g in sub.groupby(["arm", "cond", "n"]):
        rows.append({"arm": arm, "cond": cond, "n": int(n), "episodes": len(g), "calls": float(g.calls.mean()),
                     "prompt_per_call": float((g.prompt / g.calls).mean()), "list_usd": float(g.list_usd.mean()),
                     "wait": float(g.wait.mean()), "eff": float(g.eff.mean()), "score": float(g.score.mean()),
                     "first_action": float(g.first_action.mean()), "truncated": int(g.truncated.sum()),
                     "api_fail": int(g.api_fail.sum())})
    return rows


def queue_table(q: pd.DataFrame) -> list:
    if q.empty:
        return []
    rows = []
    for (cond, design, n), g in q.groupby(["cond", "design", "n"]):
        rows.append({"cond": cond, "arm": "M" if design.startswith("mosaic") else "T", "n": int(n), "episodes": len(g),
                     "mean_wait_s": float(g.mean_wait_s.mean()), "max_wait_s": float(g.max_wait_s.max()),
                     "share_over_tick": float(g.share_over_tick.mean())})
    return rows


def ledger() -> dict:
    import nc_frontier_span_run as FSR
    p = OUT / "spend.jsonl"
    rows = FSR.ledger_rows(p) if p.exists() else []
    eps = [r for r in rows if r.get("row") == "episode"]
    by = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for r in eps:
        k = (r["arm"], r["cond"])
        by[k][0] += 1
        by[k][1] += float(r.get("api_usd", 0))
        by[k][2] += float(r.get("list_usd", 0))
    stops = [r for r in rows if r.get("row") == "stop"]
    return {"total": FSR.ledger_total(p) if p.exists() else 0.0, "cap": CAP, "stops": stops,
            "engineering": sum(float(r.get("api_usd", 0)) for r in rows if r.get("row") == "check"),
            "by_arm": {f"{a}|{c}": {"episodes": x[0], "api_usd": round(x[1], 4), "list_usd": round(x[2], 4)}
                       for (a, c), x in sorted(by.items())}}


# ----------------------------------------------------------------------------- formatting
def f3(x, sign=False):
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x:+.3f}" if sign else f"{x:.3f}"


def civ(m, lo, hi, sign=False):
    return f"{f3(m, sign)} [{f3(lo, sign)}, {f3(hi, sign)}]"


def pf(p):
    if p is None or not np.isfinite(p):
        return "-"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def md_table(head, rows) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def tests_md(T) -> list:
    rows = []
    for t in T:
        r = t["r"]
        if r is None:
            rows.append([t["test"], t["text"], "-", "-", "-", "-", "-", "-", "-", "-", t["verdict"]])
            continue
        fa = f"{r['pos']} / {r['neg']}" if t["alt"] == "greater" else f"{r['neg']} / {r['pos']}"
        se = f"{f3(r['lmm'], True)} ({r['se']:.3f}), {r['df']}" if r["se"] is not None and np.isfinite(r["se"]) else "-"
        rows.append([t["test"], t["text"], f"{r['units']} instances", civ(r["est"], r["lo"], r["hi"], True), fa,
                     pf(r["p_a"]), pf(t["holm_a"]), se, pf(r["p_b"]), pf(t["holm_b"]), t["verdict"]])
    return md_table(["test", "prediction", "units", "estimate [95% CI]", "for / against", "p(a)", "Holm p(a)",
                     "model estimate (SE), df", "p(b)", "Holm p(b)", "verdict"], rows)


def series_md(rows, full: int, sign=False) -> list:
    out = []
    for r in rows:
        lab = LABEL[r["arm"]]
        out.append([lab, COND_LABEL[r["cond"]]] + [
            (civ(*r["by"][n][:3], sign=sign) + (f" (n={r['by'][n][3]})" if r["by"][n][3] != full else ""))
            if n in r["by"] else "-" for n in SIZES])
    return md_table(["series", "condition"] + [str(n) for n in SIZES], out)


def diff_md(rows, full: int) -> list:
    return md_table(["difference", *map(str, SIZES)], [[r["label"]] + [
        (civ(*r["by"][n][:3], sign=True) + (f" (n={r['by'][n][3]})" if r["by"][n][3] != full else ""))
        if n in r["by"] else "-" for n in SIZES] for r in rows])


def interpretation(T, M1) -> list:
    V = {t["test"]: t["verdict"] for t in T}
    sup = lambda k: V.get(k) == "supported"  # noqa: E731
    out = []
    if sup("C1") and sup("C2"):
        out.append("C1 and C2 supported: with at most four calls in flight the decentralized designs still beat the "
                   "frontier flat coordinator in real time, by a margin that still widens with each doubling: the "
                   "real-time ranking does not rest on unlimited parallel calls.")
    elif sup("C1"):
        out.append("C1 supported, C2 not: under a four-call limit the decentralized designs still lead the frontier "
                   "coordinator over 32-256 drones, but the widening of the gap with team size is not established.")
    else:
        out.append(f"C1 {V.get('C1')}: under a four-call limit the real-time lead of the decentralized designs over the "
                   "frontier coordinator is not established; the stored ranking depends on parallel calls.")
    both = sup("C3") and sup("C4")
    out.append(("C3 and C4 supported: each decentralized design on its own keeps its lead over the coordinator at "
                "128-256 drones, where the queue binds." if both else
                f"C3 {V.get('C3')}, C4 {V.get('C4')}: at 128-256 drones, where the queue binds, not every decentralized "
                "design keeps its lead over the coordinator on its own."))
    c5, c6 = sup("C5"), sup("C6")
    if c5 and c6:
        txt = "the cap lowers both the best decentralized design's final score and its rescue speed at 128-256 drones."
    elif c6:
        txt = ("the cap slows the best decentralized design's rescues at 128-256 drones without a detectable loss in the "
               "fraction finally rescued.")
    elif c5:
        txt = "the cap lowers the best decentralized design's final score at 128-256 drones."
    else:
        txt = ("no detectable cost of the cap to the best decentralized design at 128-256 drones, in fraction rescued or "
               "in rescue speed.")
    out.append(f"C5 {V.get('C5')}, C6 {V.get('C6')}: {txt}")
    out.append("C7 supported: the cap costs Mosaic (more and longer calls) more rescue speed than threshold2, so a "
               "throughput limit favours the design with fewer, shorter calls." if sup("C7") else
               f"C7 {V.get('C7')}: no evidence that the cap reorders the two decentralized designs in rescue speed.")
    held = [m["arm"] for m in M1 if m["held"]]
    out.append(f"Manipulation check M1 (waiting share at 256 drones, K=4 minus no cap, interval above 0): "
               f"{'held for both arms' if len(held) == 2 else ('held for ' + ', '.join(held) if held else 'not held')}.")
    return out


# ----------------------------------------------------------------------------- analysis
def analyze(B_: int = BOOT, write: bool = False, df=None, seeds=None, seeds16=None) -> dict:
    if df is None:
        df, seeds, seeds16 = load()
    seeds = list(seeds if seeds is not None else complete_seeds(df, "q4", SIZES))
    seeds16 = list(seeds16 or [])
    RX._IDX.clear()
    T = registered_tests(df, seeds, B_) if len(seeds) >= 2 else [
        {"test": n, "text": t, "alt": a, "r": None, "verdict": "not testable (fewer than two complete seed blocks)",
         "holm_a": np.nan, "holm_b": np.nan, "d": None} for n, t, a in FAMILY]
    M1 = manipulation(df, seeds, B_) if seeds else []
    sc = series_table(df, seeds, "score")
    ef = series_table(df, seeds, "eff")
    wt = series_table(df, seeds, "wait")
    dt = diff_table(df, seeds)
    ct = cost_table(df, seeds)
    qt = queue_table(queue_stats())
    led = ledger()
    rep = json.loads((OUT / "replay.json").read_text()) if (OUT / "replay.json").exists() else {}
    full = 2 * len(seeds)
    res = {"seeds_q4": seeds, "seeds_q16_256": seeds16,
           "tests": [{k: (val if k != "d" else (val.to_dict("records") if val is not None else None))
                      for k, val in t.items()} for t in T],
           "manipulation": M1, "score": _jsonable(sc), "eff": _jsonable(ef), "wait": _jsonable(wt),
           "differences": _jsonable(dt), "cost": ct, "queue": qt, "ledger": led, "replay": rep,
           "interpretation": interpretation(T, M1) if seeds and len(seeds) >= 2 else []}
    md = report_md(res, T, sc, ef, wt, dt, ct, qt, led, rep, full)
    if write:
        (OUT / "results.json").write_text(json.dumps(res, indent=1, default=_default))
        (OUT / "summary.md").write_text("\n".join(summary_md(res, T, sc, dt, led)) + "\n")
        text = RESULTS.read_text()
        sec = "\n".join(md) + "\n"
        if HEADING in text:
            a = text.index(HEADING)
            b = text.find("\n## ", a + len(HEADING))
            text = text[:a] + sec + (text[b + 1:] if b >= 0 else "")
        else:
            text = text.rstrip("\n") + "\n\n" + sec
        RESULTS.write_text(text)
    return {"res": res, "md": md}


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def _jsonable(rows) -> list:
    out = []
    for r in rows:
        r2 = {k: x for k, x in r.items() if k != "by"}
        r2["by"] = {str(n): {"mean": m, "lo": lo, "hi": hi, "cells": c} for n, (m, lo, hi, c) in r["by"].items()}
        out.append(r2)
    return out


def _cell(rows, arm, cond, n):
    for r in rows:
        if r["arm"] == arm and r["cond"] == cond and n in r["by"]:
            return r["by"][n]
    return None


def report_md(res, T, sc, ef, wt, dt, ct, qt, led, rep, full) -> list:
    seeds = res["seeds_q4"]
    L = [HEADING, "",
         f"Pre-registered in {PREREG} (registration and deviations there). Code: natureenv/realtime_queue.py (the queue "
         "rule: at most K calls in service at once per episode, first in, first out, each call occupying its server for "
         "its own simulated latency; a decision's delay is queue wait plus latency, converted to ticks by the realistic "
         "layer's unchanged rule), scripts/nc_v30_p_concurrency_run.py (runner: the real-time study's code path with the "
         "cap as a flag), scripts/nc_v30_p_concurrency.py (this analysis), tests/test_p_concurrency.py. Episodes, ledger "
         "and dry run in experiments/nc/v30/P-concurrency. Arms: Mosaic with contact relay and fade 10 (M) and threshold2 "
         "(T), both run by Gemini 2.5 Flash-Lite with the real-time study's settings; realistic constraints (decision "
         "latency from each call's token counts at the registered speed, ticks of 10 s, mesh radio) plus the cap. "
         "Comparators: the real-time study's stored cells (Gemini 4 Argon's flat coordinator, which makes one call at a "
         "time and so is unchanged by any cap of at least one call, and M and T without a cap), same worlds and seeds. "
         f"Seeds of the complete K = 4 blocks: {', '.join(map(str, seeds)) or 'none'} ({full} world instances per size).",
         ""]
    L += ["### Summary", ""] + [f"- {x}" for x in res["interpretation"]] + [
        f"- Spend: US${led['total']:.2f} of the US${CAP:.0f} cap (ledger rule of the real-time study).", ""]
    L += ["### Pre-registered tests (C1-C7)", "",
          "Units: world instances (world, seed). (a) cluster bootstrap, seeds within worlds (10,000 resamples); (b) linear "
          "model with sum-coded world effects, t reference (df: instances minus worlds). Holm over C1-C7 within each "
          "method. Supported: both Holm-adjusted p below 0.05 and the estimate in the predicted direction. 'for / "
          "against': units in the predicted direction / against it. The two-way bootstrap (models x world instances) "
          "equals (a) here: one model per arm.", ""] + tests_md(T) + [""]
    if res["manipulation"]:
        L += ["Manipulation check M1 (registered, not in the family): waiting share at 256 drones, K = 4 minus no cap.", ""]
        L += md_table(["arm", "mean [95% CI]", "instances", "interval above 0"],
                      [[LABEL[m["arm"]], civ(m["mean"], m["lo"], m["hi"], True), m["instances"],
                        "yes" if m["held"] else "no"] for m in res["manipulation"]]) + [""]
    L += ["### Fraction rescued by team size (descriptive)", "",
          "Mean over cells (both worlds, the seeds above) with the 95% cluster-bootstrap interval (2,000 resamples).", ""]
    L += series_md(sc, full) + [""]
    L += ["Differences from the Argon flat coordinator (stored; negative: the coordinator rescues fewer):", ""]
    L += diff_md(dt, full) + [""]
    L += ["### Rescue speed and waiting (descriptive)", "",
          "Rescue speed: mean over the episode's ticks of the fraction rescued (the real-time study's 'efficiency').", ""]
    L += series_md(ef, full) + [""]
    L += ["Waiting share (drone-ticks spent waiting for a decision, over alive drone-ticks):", ""]
    L += series_md([r for r in wt if r["arm"] != "B"], full) + [""]
    if qt:
        L += ["Queue waits per call under the cap (simulated seconds; one tick is 10 s):", ""]
        L += md_table(["condition", "arm", "N", "episodes", "mean wait (s)", "max wait (s)", "calls waiting over a tick"],
                      [[COND_LABEL[r["cond"]], LABEL[r["arm"]], r["n"], r["episodes"], f"{r['mean_wait_s']:.2f}",
                        f"{r['max_wait_s']:.1f}", f"{r['share_over_tick']:.3f}"] for r in qt]) + [""]
    if rep:
        L += ["No-spend replay (registered as descriptive; prereg section 3): the stored uncapped episodes' call timings "
              "through the queue rule with the request pattern held fixed (no feedback), all eight cells per size:", ""]
        L += md_table(["arm", "K", *map(str, SIZES)],
                      [[LABEL[a], k] + [f"{rep[f'{a}|q{k}|{n}']['mean_wait_s']:.2f} s"
                                        f" ({rep[f'{a}|q{k}|{n}']['share_over_tick']:.2f})" for n in SIZES]
                       for a in ("M", "T") for k in (4, 16)]) + [
            "", "Cells: mean queue wait per call (share of calls waiting longer than one tick).", ""]
    L += ["### Calls and cost (descriptive)", ""]
    L += md_table(["arm", "condition", "N", "episodes", "calls per episode", "prompt tokens per call",
                   "list US$ per episode", "cut off", "failed at the API"],
                  [[LABEL[r["arm"]], COND_LABEL[r["cond"]], r["n"], r["episodes"], f"{r['calls']:.0f}",
                    f"{r['prompt_per_call']:.0f}", f"{r['list_usd']:.3f}", r["truncated"], r["api_fail"]]
                   for r in sorted(ct, key=lambda r: (r["arm"], r["cond"], r["n"]))]) + [""]
    L += ["Spend ledger (experiments/nc/v30/P-concurrency/spend.jsonl):", ""]
    L += md_table(["arm and condition", "episodes", "API US$", "list US$"],
                  [[f"{LABEL[k.split('|')[0]]}, {COND_LABEL[k.split('|')[1]]}", x["episodes"], f"{x['api_usd']:.3f}",
                    f"{x['list_usd']:.3f}"] for k, x in led["by_arm"].items()]
                  + [["engineering checks", "-", f"{led['engineering']:.4f}", f"{led['engineering']:.4f}"]]) + [
        "", f"Total spend (ledger rule): US${led['total']:.2f} of the US${CAP:.0f} cap.", ""] + stop_lines(led) + [""]
    return L


def stop_lines(led) -> list:
    """The registered stopping rule's decision (prereg section 5), from the ledger's stop rows."""
    out = []
    for r in led.get("stops", []):
        k, s, sizes = r["block"]
        out.append(f"Stopping rule (prereg section 5): the block K = {k}, seed {s} ({len(sizes)} sizes) did not start: "
                   f"ledger US${r['ledger_usd']:.2f} + 1.25 x its projected US${r['projected_usd']:.2f} exceeds "
                   f"US${CAP - 0.10:.2f}. The study ended there"
                   + (", so stage 2 (K = 16) did not run; K = 16 is described only by the no-spend replay and the "
                      "rule-based dry run." if k == 4 else "."))
    return out


def summary_md(res, T, sc, dt, led) -> list:
    seeds = res["seeds_q4"]
    L = ["# P-concurrency: real time with a bounded number of concurrent model calls", "",
         f"Pre-registration: {PREREG}. Analysis: scripts/nc_v30_p_concurrency.py. Full tables: experiments/RESULTS_NC.md, "
         f"section '{HEADING[3:]}'.", "",
         "What ran: the real-time study's two decentralized arms run by Gemini 2.5 Flash-Lite (Mosaic with contact relay "
         "and threshold2) under the realistic constraints with at most four calls in flight per team (one first-in, "
         f"first-out queue), both rt worlds, 16-256 drones, seeds {', '.join(map(str, seeds))}; compared with the stored "
         "cells of Gemini 4 Argon's flat coordinator (one call at a time) and of the same arms without a cap.", ""]
    n_new = sum(r["episodes"] for r in res["cost"] if r["cond"] != U)
    L += [f"Episodes: {n_new} new (K = 4); spend US${led['total']:.2f} of the US${CAP:.0f} cap."] + stop_lines(led) + [
        "", "## Registered tests", ""]
    for t in T:
        r = t["r"]
        L.append(f"- {t['test']} ({t['text']}): " + (
            f"{civ(r['est'], r['lo'], r['hi'], True)}, Holm p(a) {pf(t['holm_a'])}, p(b) {pf(t['holm_b'])}: "
            f"{t['verdict']}." if r else t["verdict"] + "."))
    L += ["", "## What it means", ""] + [f"- {x}" for x in res["interpretation"]] + [""]
    L += ["## Descriptive extras (not registered tests)", ""]
    a = _cell(sc, "A", U, 256)
    b4 = _cell(sc, "B", "q4", 256)
    if a and b4:
        L.append(f"- Fraction rescued at 256 drones: stored coordinator {a[0]:.3f}; best decentralized design under K = 4 "
                 f"{b4[0]:.3f} [{b4[1]:.3f}, {b4[2]:.3f}]. Under K = 4 both decentralized designs rescued every victim in "
                 "every cell from 32 drones on (so C3 and C4 have the same estimate), as without a cap.")
    ef, wt, qt = res["eff"], res["wait"], res["queue"]

    def cell(rows, arm, cond, n):
        for r in rows:
            if r["arm"] == arm and r["cond"] == cond and str(n) in r["by"]:
                return r["by"][str(n)]["mean"]
        return float("nan")
    L.append(f"- Rescue speed at 256 drones (mean fraction rescued over the episode): best decentralized design "
             f"{cell(ef, 'B', U, 256):.3f} without a cap, {cell(ef, 'B', 'q4', 256):.3f} with K = 4; stored coordinator "
             f"{cell(ef, 'A', U, 256):.3f}.")
    L.append(f"- Waiting share at 256 drones: Mosaic {cell(wt, 'M', U, 256):.3f} without a cap and "
             f"{cell(wt, 'M', 'q4', 256):.3f} with K = 4; threshold2 {cell(wt, 'T', U, 256):.3f} and "
             f"{cell(wt, 'T', 'q4', 256):.3f}; drones under the stored coordinator {cell(wt, 'A', U, 256):.3f}.")
    qm = {(r["arm"], r["n"]): r for r in qt if r["cond"] == "q4"}
    if ("M", 256) in qm and ("T", 256) in qm:
        L.append(f"- Mean queue wait per call at 256 drones: Mosaic {qm[('M', 256)]['mean_wait_s']:.1f} s "
                 f"({qm[('M', 256)]['share_over_tick']:.0%} of calls waited over one 10-s tick), threshold2 "
                 f"{qm[('T', 256)]['mean_wait_s']:.1f} s ({qm[('T', 256)]['share_over_tick']:.0%}).")
    L += ["- Limits: three seed blocks (six world instances) instead of four, because seed 0 cost more than projected and "
          "the registered spend rule stopped the study before seed 3; the stored comparators are taken on the same "
          "seeds 0-2. K = 16 did not run; the no-spend replay puts its mean queue wait at most 1.8 s per call at any size. "
          "The coordinator was not rerun: it makes one call at a time, so a cap of four calls cannot change it.", ""]
    return L


# ----------------------------------------------------------------------------- planted data
def planted(B_: int = 2000) -> dict:
    """The tests on planted data: the stored uncapped M and T cells relabelled as K = 4, so C5-C7 are exactly 0 and
    C1-C4 equal the real-time study's comparisons (C1 = its P1 restricted to seeds 0-3)."""
    st = _load(STORED)
    st = st[(st.cond == U) & st.arm.isin(["A", "M", "T"]) & st.seed.isin(SEEDS)]
    fake = st[st.arm.isin(["M", "T"])].copy()
    fake["cond"] = "q4"
    df = pd.concat([st, fake], ignore_index=True)
    RX._IDX.clear()
    T = registered_tests(df, list(SEEDS), B_)
    return {t["test"]: (round(t["r"]["est"], 4), t["verdict"]) for t in T}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["analyze", "planted"])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--boot", type=int, default=BOOT)
    a = ap.parse_args()
    if a.cmd == "planted":
        print(json.dumps(planted(), indent=1))
        return
    out = analyze(a.boot, a.write)
    print("\n".join(out["md"]))


if __name__ == "__main__":
    main()
