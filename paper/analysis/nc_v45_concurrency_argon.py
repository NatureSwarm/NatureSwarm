#!/usr/bin/env python3
"""Analysis of v45 S1 'concurrency-argon-mosaic' (pre-registered in registrations/prereg_v45_concurrency-argon-mosaic.md;
written before any held-out episode).

Cells: (world, N, seed), worlds rt-clustered and rt-wildfire, N = 32 and 64, held-out seeds 4500-4503 (those whose stage-1
block is complete). Arms, all Gemini 4 Argon under the realistic constraints: AM_q4 (neighbour-only Mosaic,
mosaic-11101-con-f10, at most four calls in flight), A_q4 (flat raw-report coordinator, same cap; it makes one call at a
time, so the cap cannot bind), AM_unc (Mosaic without a cap; stage 2). Compact episode records:
experiments/nc/v45/concurrency-argon-mosaic/episodes.

Registered family (prereg section 5), one value per world instance (world, seed), D_N = AM_q4 - A_q4:
  A1  mean of D_32 and D_64 > 0                         (primary)
  A2  D_64 > 0
  A3  D_32 > 0
  A4  AM_q4 - AM_unc, mean over 32 and 64, < 0          (only if at least two stage-2 seed blocks completed)
Methods (as P-concurrency, scripts/nc_v30_p_concurrency.py, and scripts/nc_span.py test): (a) cluster bootstrap over world
instances, seeds resampled within worlds (10,000 resamples; one-sided p, at least 1/10,000); (b) linear model with
sum-coded world effects, intercept against t with instances minus worlds degrees of freedom. Holm over A1-A4 within each
method (A1-A3 when A4 is not testable). Supported: both Holm-adjusted p < 0.05 and the estimate in the predicted
direction; 'bootstrap only' when only (a) passes.
Manipulation check M1 (outside the family): waiting share, AM_q4 minus AM_unc at 64 drones, 95% interval above 0.

  python3 scripts/nc_v45_concurrency_argon.py analyze [--write]   # --write: results.json, summary.md, RESULTS_NC.md section
  python3 scripts/nc_v45_concurrency_argon.py planted             # the tests on planted data (no episode needed)
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_realtime_crossing as RX  # noqa: E402
import nc_span as NS  # noqa: E402

OUT = ROOT / "experiments/nc/v45/concurrency-argon-mosaic"
STORED = ROOT / "experiments/nc/realtime_crossing"
PCC = ROOT / "experiments/nc/v30/P-concurrency"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
PREREG = "paper_nc/notes/prereg_v45_concurrency-argon-mosaic.md"
HEADING = "## v45 S1: Argon's Mosaic and coordinator in real time with four calls in flight (pre-registered)"
BOOT = 10000
CAP = 80.0
WORLDS = ("clustered", "wildfire")
SIZES = (32, 64)
SEEDS = (4500, 4501, 4502, 4503)
LABELS = ("AM_q4", "A_q4", "AM_unc")
LABEL = {"AM_q4": "Argon Mosaic, K = 4", "A_q4": "Argon coordinator, K = 4", "AM_unc": "Argon Mosaic, no cap",
         "A_st": "Argon coordinator, no cap (stored, seeds 0-3)", "AM_st": "Argon Mosaic, no cap (stored, seeds 0-2)",
         "M_pcc": "Flash-Lite Mosaic, K = 4 (P-concurrency, seeds 0-2)",
         "T_pcc": "Flash-Lite threshold2, K = 4 (P-concurrency, seeds 0-2)"}
LAB_OF = {("mosaic-11101-con-f10", "q4"): "AM_q4", ("hierarchy", "q4"): "A_q4",
          ("mosaic-11101-con-f10", "realistic"): "AM_unc"}


# ----------------------------------------------------------------------------- data
def load(out: Path = OUT) -> pd.DataFrame:
    rows = []
    for f in sorted((out / "episodes").glob("*/*/*/s*.json")):
        r = json.loads(f.read_text())
        lab = LAB_OF.get((r["design"], r["condition"]))
        if lab is None or r["model"] != "gemini-4-argon":
            continue
        q = r.get("queue") or {}
        rows.append({"label": lab, "world": r["world"], "n": int(r["n"]), "seed": int(r["seed"]),
                     "score": float(r["score"]), "eff": float(r["eff"]) if r.get("eff") is not None else np.nan,
                     "wait": float(r["wait_share"]) if r.get("wait_share") is not None else np.nan,
                     "first_action": r.get("first_action"), "calls": int(r["calls"]),
                     "prompt": int(r["prompt_tokens"]), "out": int(r["output_tokens"]),
                     "reasoning": int(r["reasoning_tokens"]), "truncated": int(r["truncated"]),
                     "api_fail": int(r["api_failures"]), "cached": int(r.get("cached_calls", 0)),
                     "list_usd": float(r["list_usd"]), "api_usd": float(r["api_usd"]),
                     "mean_wait_s": float(q.get("mean_wait_s", 0.0)), "max_wait_s": float(q.get("max_wait_s", 0.0)),
                     "p90_wait_s": float(q.get("p90_wait_s", 0.0)),
                     "share_over_tick": float(q.get("share_wait_over_tick", 0.0)),
                     "wall_s": float(r.get("wall_s") or 0.0)})
    return pd.DataFrame(rows, columns=["label", "world", "n", "seed", "score", "eff", "wait", "first_action", "calls",
                                       "prompt", "out", "reasoning", "truncated", "api_fail", "cached", "list_usd",
                                       "api_usd", "mean_wait_s", "max_wait_s", "p90_wait_s", "share_over_tick",
                                       "wall_s"])


def complete_seeds(df, labels) -> list:
    out = []
    for s in SEEDS:
        sub = df[df.seed == s]
        need = {(lab, w, n) for lab in labels for w in WORLDS for n in SIZES}
        if need <= set(zip(sub.label, sub.world, sub.n)):
            out.append(s)
    return out


def stored_refs() -> pd.DataFrame:
    """Descriptive references only (prereg section 2): the real-time study's Argon arms (A seeds 0-3, AM seeds 0-2,
    realistic) and P-concurrency's Flash-Lite arms at K = 4 (seeds 0-2), 32 and 64 drones."""
    rows = []
    for src, lab_of, seeds in ((STORED, {"A": "A_st", "AM": "AM_st"}, (0, 1, 2, 3)),
                               (PCC, {"M": "M_pcc", "T": "T_pcc"}, (0, 1, 2))):
        keep = RX.OUT
        RX.OUT = src
        try:
            d = RX.load("main")
        finally:
            RX.OUT = keep
        cond = "realistic" if src == STORED else "q4"
        d = d[(d.cond == cond) & d.arm.isin(list(lab_of)) & d.n.isin(SIZES) & d.seed.isin(seeds)].copy()
        d["label"] = d.arm.map(lab_of)
        rows.append(d[["label", "world", "n", "seed", "score", "eff", "wait", "calls", "list_usd"]])
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------- per-cell quantities
_IDX = {}


def v(df, lab, w, n, s, col="score"):
    key = (id(df), len(df), col)
    if key not in _IDX:
        _IDX[key] = {(r.label, r.world, int(r.n), int(r.seed)): float(getattr(r, col)) for r in df.itertuples()}
    return _IDX[key].get((lab, w, int(n), int(s)))


def d(a, b):
    return None if a is None or b is None else a - b


def units(fn, sizes, seeds) -> pd.DataFrame:
    rows = []
    for w in WORLDS:
        for s in seeds:
            xs = [fn(w, n, s) for n in sizes]
            if all(x is not None and np.isfinite(x) for x in xs):
                rows.append({"world": w, "model": "gemini-4-argon", "seed": int(s), "value": float(np.mean(xs))})
    return pd.DataFrame(rows, columns=["world", "model", "seed", "value"])


FAMILY = [
    ("A1", "Argon Mosaic (K = 4) minus Argon coordinator (K = 4), mean over 32 and 64 drones, > 0", "greater",
     "AM_q4", "A_q4", SIZES),
    ("A2", "the same at 64 drones, > 0", "greater", "AM_q4", "A_q4", (64,)),
    ("A3", "the same at 32 drones, > 0", "greater", "AM_q4", "A_q4", (32,)),
    ("A4", "Argon Mosaic, K = 4 minus no cap, mean over 32 and 64 drones, < 0 (the cap's cost)", "less",
     "AM_q4", "AM_unc", SIZES),
]


def registered_tests(df, seeds1, seeds2, B_: int = BOOT) -> list:
    T = []
    for name, text, alt, a, b, sizes in FAMILY:
        seeds = seeds2 if name == "A4" else seeds1
        u = units(lambda w, n, s: d(v(df, a, w, n, s), v(df, b, w, n, s)), sizes, seeds)
        ok = len(seeds) >= 2 and len(u) >= 4
        r = NS.test(u, alt, B_) if ok else None
        T.append({"test": name, "text": text, "alt": alt, "seeds": list(seeds), "d": u, "r": r})
    fam = [t for t in T if t["r"] is not None]
    ha = NS.holm([t["r"]["p_a"] for t in fam])
    hb = NS.holm([t["r"]["p_b"] for t in fam])
    for t in T:
        t["holm_a"] = t["holm_b"] = np.nan
    for t, a, b in zip(fam, ha, hb):
        t["holm_a"], t["holm_b"] = a, b
    for t in T:
        r = t["r"]
        if r is None:
            t["verdict"] = ("not testable (fewer than two complete stage-2 seed blocks)" if t["test"] == "A4" else
                            "not testable (fewer than two complete stage-1 seed blocks)")
            continue
        right = (r["est"] < 0) if t["alt"] == "less" else (r["est"] > 0)
        t["verdict"] = ("supported" if (t["holm_a"] < 0.05 and t["holm_b"] < 0.05 and right) else
                        ("bootstrap only" if (t["holm_a"] < 0.05 and right) else "not supported"))
    return T


def mean_ci(vals: dict, B_: int) -> tuple:
    return RX.mean_ci(vals, B_)


def manipulation(df, seeds2, B_: int = BOOT) -> dict:
    vals = {(w, s): d(v(df, "AM_q4", w, 64, s, "wait"), v(df, "AM_unc", w, 64, s, "wait"))
            for w in WORLDS for s in seeds2}
    vals = {k: x for k, x in vals.items() if x is not None}
    if not vals:
        return {}
    m, lo, hi, k = mean_ci(vals, B_)
    return {"mean": m, "lo": lo, "hi": hi, "instances": k, "held": bool(lo > 0)}


# ----------------------------------------------------------------------------- descriptive tables
def series(df, labels, seeds_of, col="score", B_: int = 2000) -> list:
    rows = []
    for lab in labels:
        by = {}
        for n in SIZES:
            vals = {(w, s): v(df, lab, w, n, s, col) for w in WORLDS for s in seeds_of(lab)}
            vals = {k: x for k, x in vals.items() if x is not None and np.isfinite(x)}
            if vals:
                by[n] = mean_ci(vals, B_)
        if by:
            rows.append({"label": lab, "by": by})
    return rows


def diffs(df, seeds1, seeds2, col, B_: int = 2000) -> list:
    out = []
    for lab, a, b, seeds in (("Mosaic K = 4 minus coordinator K = 4", "AM_q4", "A_q4", seeds1),
                             ("Mosaic K = 4 minus Mosaic no cap", "AM_q4", "AM_unc", seeds2),
                             ("Mosaic no cap minus coordinator K = 4", "AM_unc", "A_q4", seeds2)):
        by = {}
        for n in SIZES:
            vals = {(w, s): d(v(df, a, w, n, s, col), v(df, b, w, n, s, col)) for w in WORLDS for s in seeds}
            vals = {k: x for k, x in vals.items() if x is not None}
            if vals:
                by[n] = mean_ci(vals, B_)
        if by:
            out.append({"label": lab, "by": by})
    return out


def per_world(df, seeds) -> list:
    rows = []
    for w in WORLDS:
        for n in SIZES:
            r = {"world": w, "n": n}
            for lab in LABELS:
                xs = [v(df, lab, w, n, s) for s in seeds]
                xs = [x for x in xs if x is not None]
                r[lab] = (float(np.mean(xs)), len(xs)) if xs else None
            rows.append(r)
    return rows


def cost_table(df) -> list:
    rows = []
    for (lab, n), g in df.groupby(["label", "n"]):
        rows.append({"label": lab, "n": int(n), "episodes": len(g), "calls": float(g.calls.mean()),
                     "prompt_per_call": float((g.prompt / g.calls).mean()), "out_per_call": float((g.out / g.calls).mean()),
                     "list_usd": float(g.list_usd.mean()), "api_usd": float(g.api_usd.mean()),
                     "mean_wait_s": float(g.mean_wait_s.mean()), "p90_wait_s": float(g.p90_wait_s.mean()),
                     "max_wait_s": float(g.max_wait_s.max()), "share_over_tick": float(g.share_over_tick.mean()),
                     "truncated": int(g.truncated.sum()), "api_fail": int(g.api_fail.sum()),
                     "cached": int(g.cached.sum()), "wall_h": float(g.wall_s.mean() / 3600)})
    return rows


def ledger() -> dict:
    import nc_frontier_span_run as FSR
    p = OUT / "spend.jsonl"
    rows = FSR.ledger_rows(p) if p.exists() else []
    by = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for r in rows:
        if r.get("row") == "episode":
            lab = LAB_OF.get((r["design"], r["cond"]), r["arm"])
            by[lab][0] += 1
            by[lab][1] += float(r.get("api_usd", 0))
            by[lab][2] += float(r.get("list_usd", 0))
    return {"total": FSR.ledger_total(p) if p.exists() else 0.0, "cap": CAP,
            "stops": [r for r in rows if r.get("row") == "stop"],
            "engineering": sum(float(r.get("api_usd", 0)) for r in rows if r.get("row") == "check"),
            "by_arm": {k: {"episodes": x[0], "api_usd": round(x[1], 4), "list_usd": round(x[2], 4)}
                       for k, x in sorted(by.items())}}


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
        se = (f"{f3(r['lmm'], True)} ({r['se']:.3f}), {r['df']}" if r["se"] is not None and np.isfinite(r["se"])
              else "-")
        rows.append([t["test"], t["text"], f"{r['units']} instances", civ(r["est"], r["lo"], r["hi"], True), fa,
                     pf(r["p_a"]), pf(t["holm_a"]), se, pf(r["p_b"]), pf(t["holm_b"]), t["verdict"]])
    return md_table(["test", "prediction", "units", "estimate [95% CI]", "for / against", "p(a)", "Holm p(a)",
                     "model estimate (SE), df", "p(b)", "Holm p(b)", "verdict"], rows)


def series_md(rows, sign=False) -> list:
    return md_table(["series", *map(str, SIZES)], [[LABEL.get(r["label"], r["label"])] + [
        (civ(*r["by"][n][:3], sign=sign) + f" (n={r['by'][n][3]})") if n in r["by"] else "-" for n in SIZES]
        for r in rows])


def diff_md(rows) -> list:
    return md_table(["difference", *map(str, SIZES)], [[r["label"]] + [
        (civ(*r["by"][n][:3], sign=True) + f" (n={r['by'][n][3]})") if n in r["by"] else "-" for n in SIZES]
        for r in rows])


def interpretation(T, M1) -> list:
    V = {t["test"]: t for t in T}
    out = []
    a1 = V["A1"]
    if a1["r"] is None:
        out.append("A1 not testable: fewer than two complete stage-1 seed blocks; all results are descriptive.")
    elif a1["verdict"] == "supported":
        out.append("A1 supported: Argon's own Mosaic keeps its real-time lead over Argon's coordinator with at most four "
                   "calls in flight at the sizes of the reported result; the lead does not rest on unlimited parallel "
                   "calls.")
    elif a1["r"]["est"] > 0:
        out.append(f"A1 {a1['verdict']} with a positive estimate: the direction is as before, but the lead is not "
                   "established under the cap.")
    else:
        out.append(f"A1 {a1['verdict']} with an estimate at or below 0: the 25-point real-time result depends on parallel "
                   "throughput; the paper must say so in the sentence that reports it.")
    if V["A2"]["r"] is not None and V["A3"]["r"] is not None:
        out.append(f"A2 (64 drones, where the cap binds hardest) {V['A2']['verdict']}, estimate "
                   f"{f3(V['A2']['r']['est'], True)}; A3 (32 drones) {V['A3']['verdict']}, estimate "
                   f"{f3(V['A3']['r']['est'], True)}.")
    a4 = V["A4"]
    if a4["r"] is None:
        out.append(f"A4 {a4['verdict']}.")
    else:
        out.append(f"A4 {a4['verdict']}: the cap's cost to Argon's Mosaic (K = 4 minus no cap) is "
                   f"{f3(a4['r']['est'], True)} in fraction rescued.")
    if M1:
        out.append(f"Manipulation check M1 (waiting share at 64 drones, K = 4 minus no cap): "
                   f"{civ(M1['mean'], M1['lo'], M1['hi'], True)}, {'held' if M1['held'] else 'not held'}.")
    out.append("Scope: one cap per team on one provider account; no statement about other caps, other models' speeds or "
               "a cap shared with the coordinator's own account.")
    return out


def amendments() -> list:
    """Section 10 of the pre-registration (amendments and deviations), verbatim."""
    t = (ROOT / PREREG).read_text()
    m = re.search(r"^## 10\..*?$(.*)", t, re.M | re.S)
    return [x for x in (m.group(1).strip().splitlines() if m else [])]


def stop_lines(led) -> list:
    return [f"Stopping rule (prereg section 7): block {r['block']} did not start: ledger US${r['ledger_usd']:.2f} + 1.25 x "
            f"its projection US${r['projected_usd']:.2f} would exceed US$79.00." for r in led.get("stops", [])]


# ----------------------------------------------------------------------------- analysis
def analyze(B_: int = BOOT, write: bool = False, df=None) -> dict:
    df = load() if df is None else df
    _IDX.clear()
    seeds1 = complete_seeds(df, ("AM_q4", "A_q4"))
    seeds2 = [s for s in complete_seeds(df, ("AM_unc",)) if s in seeds1]
    T = registered_tests(df, seeds1, seeds2, B_)
    M1 = manipulation(df, seeds2, B_)
    seeds_of = lambda lab: seeds2 if lab == "AM_unc" else seeds1  # noqa: E731
    sc, ef, wt = (series(df, LABELS, seeds_of, c) for c in ("score", "eff", "wait"))
    dsc, def_ = diffs(df, seeds1, seeds2, "score"), diffs(df, seeds1, seeds2, "eff")
    try:
        ref = stored_refs()
        rsc = series(ref, ("A_st", "AM_st", "M_pcc", "T_pcc"),
                     lambda lab: (0, 1, 2, 3) if lab == "A_st" else (0, 1, 2), "score")
    except Exception as ex:  # noqa: BLE001 - descriptive only
        print("stored references unavailable:", ex)
        rsc = []
    _IDX.clear()
    pw = per_world(df, seeds1)
    ct = cost_table(df[df.seed.isin(seeds1)])
    led = ledger()
    res = {"seeds_stage1": seeds1, "seeds_stage2": seeds2,
           "tests": [{k: (val if k != "d" else val.to_dict("records")) for k, val in t.items()} for t in T],
           "manipulation": M1, "score": _jsonable(sc), "eff": _jsonable(ef), "wait": _jsonable(wt),
           "diff_score": _jsonable(dsc), "diff_eff": _jsonable(def_), "stored_refs": _jsonable(rsc),
           "per_world": pw, "cost": ct, "ledger": led, "interpretation": interpretation(T, M1)}
    md = report_md(res, T, sc, ef, wt, dsc, def_, rsc, pw, ct, led)
    if write:
        (OUT / "results.json").write_text(json.dumps(res, indent=1, default=_default))
        (OUT / "summary.md").write_text("\n".join(summary_md(res, T, led)) + "\n")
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
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def _jsonable(rows) -> list:
    return [{"label": r["label"], "by": {str(n): {"mean": m, "lo": lo, "hi": hi, "cells": c}
                                         for n, (m, lo, hi, c) in r["by"].items()}} for r in rows]


def report_md(res, T, sc, ef, wt, dsc, def_, rsc, pw, ct, led) -> list:
    s1, s2 = res["seeds_stage1"], res["seeds_stage2"]
    L = [HEADING, "",
         f"Pre-registered in {PREREG} (amendments and deviations in its section 10). Code: "
         "scripts/nc_v45_concurrency_argon_run.py (runner: a wrapper of P-concurrency's runner, itself the real-time "
         "study's code path, with the queue rule natureenv/realtime_queue.py at K = 4 and Argon's registered speed), "
         "scripts/nc_v45_concurrency_argon.py (this analysis), tests/test_v45_concurrency_argon.py. Compact episode "
         "records, ledger and dry run in experiments/nc/v45/concurrency-argon-mosaic. All arms Gemini 4 Argon (reply "
         "budget 32,768 tokens, default reasoning, temperature 0.7), realistic constraints (decision latency at 2.78 s + "
         "prompt/18,300 + output/86 s per call, ticks of 10 s, mesh radio). rt-clustered and rt-wildfire, 32 and 64 "
         f"drones. Held-out seeds with a complete stage-1 block: {', '.join(map(str, s1)) or 'none'}; with a complete "
         f"stage-2 block: {', '.join(map(str, s2)) or 'none'}.", ""]
    L += ["### Summary", ""] + [f"- {x}" for x in res["interpretation"]] + [
        f"- Spend: US${led['total']:.2f} of the US${CAP:.0f} cap (ledger rule of the real-time study).", ""]
    L += ["### Pre-registered tests (A1-A4)", "",
          "Units: world instances (world, seed). (a) cluster bootstrap, seeds within worlds (10,000 resamples); (b) linear "
          "model with sum-coded world effects, t reference (df: instances minus worlds). Holm over the testable members "
          "of A1-A4 within each method. Supported: both Holm-adjusted p below 0.05 and the estimate in the predicted "
          "direction. 'for / against': instances in the predicted direction / against it.", ""] + tests_md(T) + [""]
    m = res["manipulation"]
    if m:
        L += ["Manipulation check M1 (registered, not in the family): waiting share at 64 drones, Mosaic K = 4 minus "
              f"no cap: {civ(m['mean'], m['lo'], m['hi'], True)} over {m['instances']} instances; interval above 0: "
              f"{'yes' if m['held'] else 'no'}.", ""]
    L += ["### Fraction rescued (descriptive)", "",
          "Mean over world instances with the 95% cluster-bootstrap interval (2,000 resamples).", ""]
    L += series_md(sc) + [""] + diff_md(dsc) + [""]
    if rsc:
        L += ["Stored references (other seeds, descriptive only, not rerun):", ""] + series_md(rsc) + [""]
    L += ["Per world (mean over seeds; fraction rescued):", ""]
    L += md_table(["world", "N", *[LABEL[x] for x in LABELS]],
                  [[r["world"], r["n"]] + [f"{r[x][0]:.3f} ({r[x][1]})" if r[x] else "-" for x in LABELS] for r in pw])
    L += ["", "### Rescue speed and waiting (descriptive)", "",
          "Rescue speed: mean over the episode's ticks of the fraction rescued so far.", ""]
    L += series_md(ef) + [""] + diff_md(def_) + [""]
    L += ["Waiting share (drone-ticks waiting for a decision over alive drone-ticks):", ""] + series_md(wt) + [""]
    L += ["### Queue, calls and cost (descriptive)", ""]
    L += md_table(["arm", "N", "episodes", "calls per episode", "prompt tokens per call", "output tokens per call",
                   "mean queue wait (s)", "p90 wait (s)", "max wait (s)", "calls waiting over a tick",
                   "list US$ per episode", "API US$ per episode", "cut off", "failed at the API", "cached calls",
                   "wall h"],
                  [[LABEL[r["label"]], r["n"], r["episodes"], f"{r['calls']:.0f}", f"{r['prompt_per_call']:.0f}",
                    f"{r['out_per_call']:.0f}", f"{r['mean_wait_s']:.1f}", f"{r['p90_wait_s']:.1f}",
                    f"{r['max_wait_s']:.1f}", f"{r['share_over_tick']:.3f}", f"{r['list_usd']:.3f}",
                    f"{r['api_usd']:.3f}", r["truncated"], r["api_fail"], r["cached"], f"{r['wall_h']:.2f}"]
                   for r in sorted(ct, key=lambda r: (r["label"], r["n"]))]) + [""]
    L += ["Spend ledger (experiments/nc/v45/concurrency-argon-mosaic/spend.jsonl):", ""]
    L += md_table(["arm", "episodes", "API US$", "list US$"],
                  [[LABEL.get(k, k), x["episodes"], f"{x['api_usd']:.3f}", f"{x['list_usd']:.3f}"]
                   for k, x in led["by_arm"].items()]
                  + [["engineering checks", "-", f"{led['engineering']:.4f}", f"{led['engineering']:.4f}"]]) + [
        "", f"Total spend (ledger rule: uncached calls at list price): US${led['total']:.2f} of the US${CAP:.0f} cap.",
        ""] + stop_lines(led) + [""]
    return L


def summary_md(res, T, led) -> list:
    s1, s2 = res["seeds_stage1"], res["seeds_stage2"]
    L = ["# v45 S1 concurrency-argon-mosaic: Argon's Mosaic and coordinator in real time with four calls in flight", "",
         f"Pre-registration: {PREREG}. Analysis: scripts/nc_v45_concurrency_argon.py. Full tables: "
         f"experiments/RESULTS_NC.md, section '{HEADING[3:]}'.", "",
         "What ran: Gemini 4 Argon's neighbour-only Mosaic and Argon's flat coordinator, realistic real-time constraints "
         "with at most four model calls in flight per team (one first-in, first-out queue at Argon's registered call "
         "speed), rt-clustered and rt-wildfire, 32 and 64 drones; stage 2: Argon's Mosaic without a cap on the same "
         f"seeds. Stage-1 seeds complete: {', '.join(map(str, s1)) or 'none'}; stage-2 seeds complete: "
         f"{', '.join(map(str, s2)) or 'none'}.", "", "## Registered tests", ""]
    for t in T:
        r = t["r"]
        L.append(f"- {t['test']} ({t['text']}): " + (
            f"{civ(r['est'], r['lo'], r['hi'], True)} over {r['units']} instances; p(a) {pf(r['p_a'])} (Holm "
            f"{pf(t['holm_a'])}), p(b) {pf(r['p_b'])} (Holm {pf(t['holm_b'])}), model estimate {f3(r['lmm'], True)}; "
            f"{t['verdict']}." if r else t["verdict"] + "."))
    m = res["manipulation"]
    if m:
        L.append(f"- M1 (waiting share at 64 drones, Mosaic K = 4 minus no cap): {civ(m['mean'], m['lo'], m['hi'], True)}; "
                 f"{'held' if m['held'] else 'not held'}.")
    L += ["", "## What it means", ""] + [f"- {x}" for x in res["interpretation"]] + [""]
    L += ["## Descriptive", ""]
    for key, name in (("score", "fraction rescued"), ("eff", "rescue speed"), ("wait", "waiting share")):
        for r in res[key]:
            L.append(f"- {name}, {LABEL[r['label']]}: " + "; ".join(
                f"{n} drones {r['by'][n]['mean']:.3f} [{r['by'][n]['lo']:.3f}, {r['by'][n]['hi']:.3f}]"
                for n in r["by"]))
    for r in res["cost"]:
        L.append(f"- {LABEL[r['label']]}, {r['n']} drones: {r['calls']:.0f} calls per episode, mean queue wait "
                 f"{r['mean_wait_s']:.1f} s ({r['share_over_tick']:.0%} of calls waited over a tick), list "
                 f"US${r['list_usd']:.2f} per episode, {r['truncated']} cut off, {r['api_fail']} failed at the API.")
    L += ["", "## Deviations and amendments (pre-registration section 10, verbatim)", ""] + (amendments() or ["None."])
    L += ["", "## Spend", "",
          f"US${led['total']:.2f} of the US${CAP:.0f} cap (uncached calls at list price; ledger "
          "experiments/nc/v45/concurrency-argon-mosaic/spend.jsonl)."] + stop_lines(led) + [""]
    return L


# ----------------------------------------------------------------------------- planted data
def planted(B_: int = 2000, effect: float = 0.2, cost: float = -0.1) -> dict:
    """Planted cells: coordinator 0.7 + noise, Mosaic K = 4 = coordinator + effect, no cap = K = 4 - cost."""
    rng = np.random.default_rng(0)
    rows = []
    for w in WORLDS:
        for n in SIZES:
            for s in SEEDS:
                a = 0.7 + rng.normal(0, 0.03)
                mq = a + effect + rng.normal(0, 0.03)
                for lab, x, wt in (("A_q4", a, 0.5), ("AM_q4", mq, 0.3), ("AM_unc", mq - cost, 0.1)):
                    rows.append({"label": lab, "world": w, "n": n, "seed": s, "score": x, "eff": x / 2, "wait": wt})
    df = pd.DataFrame(rows)
    _IDX.clear()
    T = registered_tests(df, list(SEEDS), list(SEEDS), B_)
    out = {t["test"]: (round(t["r"]["est"], 4), t["verdict"]) for t in T}
    out["M1"] = manipulation(df, list(SEEDS), B_)["held"]
    return out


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
