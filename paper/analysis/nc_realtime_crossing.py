#!/usr/bin/env python3
"""Analysis of the real-time crossing study (pre-registered in registrations/prereg_realtime_crossing.md).

Cells: (world, N, seed), worlds rt-clustered and rt-wildfire, N = 16, 32, 64, 128, 256, seeds 0-4 (the main stage; the
pilot's seed 7 is in no test). B(cond, cell): the best inexpensive decentralized design of the cell, the higher of
Mosaic with contact relay (arm M) and threshold2 (arm T), both run by Gemini 2.5 Flash-Lite, in the same condition.
D_R = Argon flat coordinator (arm A) minus B under the realistic constraints; D_I the same without constraints;
I = D_R - D_I (the interaction: Argon's change under the constraints minus the best decentralized design's).

Registered tests (section 7 of the pre-registration): two methods, each one-sided unless stated, Holm within each method
over P1, P2, P3a, P3b, P5 and P6 (P6 only if arm AM ran):
  (a) cluster bootstrap over world instances: seeds resampled with replacement within each world (10,000 resamples;
      p = share of resamples on the wrong side of 0, at least 1 / B; scripts/nc_span.py test);
  (b) the span studies' linear model on one value per world instance (value ~ sum-coded world; the intercept, i.e. the
      mean of the two worlds' means), t reference with world instances minus worlds degrees of freedom (8 with seeds
      0-4; scripts/nc_span.py test, which falls back to least squares with one value per instance).
Supported: both Holm-adjusted p values below 0.05 and the estimate in the predicted direction. P5 is two-sided (p =
twice the smaller one-sided p). P4 (N*) is an estimate with a registered decision rule, not in the Holm family.

  python3 scripts/nc_realtime_crossing.py analyze [--write]      # tables, tests, figure data; --write appends the
                                                                 # results section to experiments/RESULTS_NC.md
  python3 scripts/nc_realtime_crossing.py figure
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_span as NS  # noqa: E402

OUT = ROOT / "experiments/nc/realtime_crossing"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
FIG = fig_out() / "fig_realtime_crossing"
LAW_JSON = OUT / "law_registered.json"
HEADING = "## When a frontier centre loses in real time (pre-registered)"
BOOT = 10000
ARGON, CHEAP = "gemini-4-argon", "gemini-2.5-flash-lite"
WORLDS = ("clustered", "wildfire")
SIZES = (16, 32, 64, 128, 256)
POOL_P1 = (32, 64, 128, 256)
POOL_P5 = (128, 256)
POOL_P6 = (32, 64)
SEEDS = (0, 1, 2, 3, 4)
ARM_OF = {("hierarchy", ARGON): "A", ("hierarchy2", ARGON): "S", ("mosaic-11101-con-f10", CHEAP): "M",
          ("threshold2-v2", CHEAP): "T", ("mosaic-11101-con-f10", ARGON): "AM"}
LABEL = {"A": "Argon flat coordinator", "S": "Argon scaled hierarchy", "M": "Mosaic (contact relay), Flash-Lite",
         "T": "threshold2, Flash-Lite", "AM": "Mosaic (contact relay), Argon", "B": "best decentralized design"}


def x_of(n) -> float:
    return math.log2(n)


# ----------------------------------------------------------------------------- data
def load(stage: str = "main") -> pd.DataFrame:
    rows = []
    for f in sorted((OUT / stage).glob("*/*/*/*/s*.json")):
        r = json.loads(f.read_text())
        res = r["result"]
        rt = res.get("realtime") or {}
        mesh = rt.get("mesh") or {}
        C = r.get("calls") or []
        arm = ARM_OF.get((r["design"], r["model"]))
        if arm is None:
            continue
        p_in, p_out = (2.0, 10.0) if r["model"] == ARGON else (0.10, 0.40)
        prompt = sum(c[0] for c in C)
        out = sum(c[1] + c[2] for c in C)
        applied, stale = rt.get("orders_applied", 0), rt.get("orders_stale", 0)
        tm = r.get("timing") or []           # [tick, agent, prompt tokens, output tokens, simulated seconds]
        h2 = []
        if r["design"] == "hierarchy2":
            by = {}
            for t, ag, _, _, sec in tm:
                b = by.setdefault(t, [0.0, 0.0])
                if ag <= -2:
                    b[0] = max(b[0], sec)
                elif ag == -1:
                    b[1] += sec
            h2 = [[t, 0, v[0], v[1]] for t, v in sorted(by.items())]
        coord_s = [x[4] for x in tm if x[1] == -1] if r["design"] == "hierarchy" else []
        thr = res.get("thr") or {}
        rows.append({
            "arm": arm, "cond": r["condition"], "world": r["world"], "n": int(r["n"]), "seed": int(r["seed"]),
            "design": r["design"], "model": r["model"], "score": float(res["score"]),
            "eff": float(np.mean(res["curve"])) if res.get("curve") else np.nan,
            "wait": float(rt.get("wait_share", np.nan)), "first_action": float(rt.get("first_action", np.nan)),
            "coord_cycles": rt.get("coord_cycles", 0), "coord_ticks": rt.get("coord_ticks", 0),
            "applied": applied, "stale": stale, "stale_share": stale / (applied + stale) if (applied + stale) else np.nan,
            "reports_at_base": rt.get("reports_at_base", 0),
            "report_age": rt.get("report_age", 0) / rt["reports_at_base"] if rt.get("reports_at_base") else np.nan,
            "delivered_up": mesh.get("delivered_up", 0), "delivered_contact": mesh.get("delivered_contact", 0),
            "rx_dropped": mesh.get("rx_dropped", 0), "transmissions": mesh.get("transmissions", 0),
            "calls": len(C), "prompt": prompt, "out": out, "reasoning": sum(c[2] for c in C),
            "truncated": sum(1 for c in C if c[3] in ("MAX_TOKENS", "length")),
            "api_fail": sum(1 for c in C if str(c[3]).startswith("API_")),
            "list_usd": (prompt * p_in + out * p_out) / 1e6, "api_usd": float((r.get("api") or {}).get("cost_usd", 0.0)),
            "sim_s": float(sum(t[4] for t in r.get("timing") or [])),
            "h2_D1": float(np.mean([x[2] for x in h2])) if h2 else np.nan,
            "h2_D2": float(np.mean([x[3] for x in h2])) if h2 else np.nan,
            "coord_s": float(np.mean(coord_s)) if coord_s else np.nan,
            "post_age": thr["post_age"] / thr["posts_read"] if thr.get("posts_read") else np.nan,
            "span": (r.get("span") or {}).get("direct_reports"),
            "span_by_kind": (r.get("span") or {}).get("by_kind") or {},
            "wall_s": r.get("wall_s")})
    return pd.DataFrame(rows)


_IDX = {}


def val(df, arm, cond, w, n, s, col="score"):
    """The value of one cell (an index per data frame and column, built once)."""
    key = (id(df), len(df), col)
    if key not in _IDX:
        _IDX[key] = {(r.arm, r.cond, r.world, int(r.n), int(r.seed)): float(getattr(r, col)) for r in df.itertuples()}
    return _IDX[key].get((arm, cond, w, int(n), int(s)))


def best(df, cond, w, n, s):
    """(score, design) of the best inexpensive decentralized design of the cell (Mosaic contact or threshold2)."""
    m, t = val(df, "M", cond, w, n, s), val(df, "T", cond, w, n, s)
    c = [(v, k) for v, k in ((m, "M"), (t, "T")) if v is not None]
    if not c:
        return None, None
    return max(c, key=lambda z: (z[0], z[1] == "M"))


def diff(a, b):
    return None if a is None or b is None else a - b


def D(df, cond, w, n, s, arm="A"):
    return diff(val(df, arm, cond, w, n, s), best(df, cond, w, n, s)[0])


def I(df, w, n, s):
    return diff(D(df, "realistic", w, n, s), D(df, "ideal", w, n, s))


def units_mean(fn, sizes, seeds=SEEDS, min_sizes=None) -> pd.DataFrame:
    """One value per world instance: the mean of fn(world, N, seed) over the sizes where it is defined."""
    rows = []
    for w in WORLDS:
        for s in seeds:
            v = [fn(w, n, s) for n in sizes]
            v = [x for x in v if x is not None and np.isfinite(x)]
            if v and len(v) >= (min_sizes or 1):
                rows.append({"world": w, "model": ARGON, "seed": int(s), "value": float(np.mean(v)), "sizes": len(v)})
    return pd.DataFrame(rows, columns=["world", "model", "seed", "value", "sizes"])


def units_slope(fn, sizes, seeds=SEEDS, min_points=3) -> pd.DataFrame:
    """One value per world instance: the least-squares slope on log2 N of fn(world, N, seed)."""
    rows = []
    for w in WORLDS:
        for s in seeds:
            xs, ys = [], []
            for n in sizes:
                v = fn(w, n, s)
                if v is not None and np.isfinite(v):
                    xs.append(x_of(n))
                    ys.append(float(v))
            if len(xs) >= min_points:
                rows.append({"world": w, "model": ARGON, "seed": int(s), "value": float(np.polyfit(xs, ys, 1)[0]),
                             "sizes": len(xs)})
    return pd.DataFrame(rows, columns=["world", "model", "seed", "value", "sizes"])


# ----------------------------------------------------------------------------- statistics
def _frame(units: dict) -> pd.DataFrame:
    return pd.DataFrame([{"world": w, "model": ARGON, "seed": s, "value": v} for (w, s), v in units.items()])


def boot_mean(units: dict, B: int = BOOT, seed: int = 0) -> tuple:
    """(mean, lower, upper, one-sided p for 'mean < 0') by the cluster bootstrap (seeds within worlds)."""
    r = NS.test(_frame(units), "less", B)
    return r["est"], r["lo"], r["hi"], r["p_a"]


def model_mean(units: dict) -> tuple:
    """(estimate, SE, df, one-sided p for 'mean < 0') by the linear model with sum-coded world effects."""
    r = NS.test(_frame(units), "less", 200)
    return r["lmm"], r["se"], r["df"], r["p_b"]


def crossing(ns, Dv) -> tuple:
    """(log2 N*, kind): the breakpoint table's crossing rule (scripts/nc_planner_tool.py, scripts/nc_frontier_span.py):
    the size from which D stays below 0, interpolated on log2 N; 'beyond' when D at the largest size is >= 0; 'below'
    when D < 0 at every size (log2 N* = log2 of the smallest size)."""
    ns, Dv = list(ns), list(Dv)
    if not ns or not np.all(np.isfinite(Dv)):
        return np.nan, "na"
    if Dv[-1] >= 0:
        return float("inf"), "beyond"
    ok = [i for i in range(len(ns)) if Dv[i] >= 0]
    if not ok:
        return math.log2(ns[0]), "below"
    i = max(ok)
    x0, x1, y0, y1 = math.log2(ns[i]), math.log2(ns[i + 1]), Dv[i], Dv[i + 1]
    return x0 + (x1 - x0) * y0 / (y0 - y1), "in"


def d_by_size(df, cond="realistic", draw=None, sizes=SIZES):
    """Mean D over the cells of each size (draw: {world: [seeds]} of a bootstrap resample)."""
    ns, out = [], []
    for n in sizes:
        v = []
        for w in WORLDS:
            for s in (draw[w] if draw else SEEDS):
                x = D(df, cond, w, n, s)
                if x is not None:
                    v.append(x)
        if v:
            ns.append(n)
            out.append(float(np.mean(v)))
    return ns, out


def nstar(df, B: int = BOOT, seed: int = 3, cond: str = "realistic") -> dict:
    """P4: N* by the crossing rule on the mean D by size, and its 95% cluster-bootstrap interval (seeds resampled within
    worlds, the same draw at every size; 'below' counts as the smallest size, 'beyond' as infinity)."""
    ns, Dv = d_by_size(df, cond)
    x, kind = crossing(ns, Dv)
    seeds = {w: sorted(df[(df.world == w) & (df.arm == "A") & (df.cond == cond)].seed.unique()) for w in WORLDS}
    rng = np.random.default_rng(seed)
    draws, kinds = [], []
    for _ in range(B):
        dr = {w: list(rng.choice(seeds[w], len(seeds[w]))) for w in WORLDS if len(seeds[w])}
        if len(dr) < len(WORLDS):
            break
        n2, d2 = d_by_size(df, cond, dr)
        if n2 != ns:
            continue
        xx, kk = crossing(n2, d2)
        draws.append(2 ** xx if np.isfinite(xx) else float("inf"))
        kinds.append(kk)
    draws = np.array(draws, float)
    lo, hi = (np.percentile(draws, [2.5, 97.5]) if len(draws) else (np.nan, np.nan))
    return {"sizes": ns, "D": Dv, "log2": x, "kind": kind, "point": (2 ** x if np.isfinite(x) else float("inf")),
            "lo": float(lo), "hi": float(hi), "draws": len(draws),
            "share": {k: float(np.mean([kk == k for kk in kinds])) if kinds else np.nan for k in ("below", "in", "beyond")}}


def seeds_of(df) -> list:
    return sorted(int(x) for x in df[df.arm == "A"].seed.unique()) if len(df) else []


def seed_text(df) -> str:
    s = seeds_of(df)
    return f"{s[0]}-{s[-1]}" if s and s == list(range(s[0], s[-1] + 1)) else ", ".join(map(str, s))


def nkind(ns: dict) -> str:
    return {"below": "below 16", "beyond": "beyond 256"}.get(ns["kind"]) or f"{ns['point']:.0f}"


def nstr(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if not np.isfinite(v):
        return "beyond 256"
    return f"{v:.0f}"


def registered_tests(df, B: int = BOOT) -> list:
    T = []

    def add(name, text, unit, d, alt):
        r = None
        if d is not None and len(d) >= 2:
            if alt == "two-sided":
                lo = NS.test(d[["world", "model", "seed", "value"]], "less", B)
                hi = NS.test(d[["world", "model", "seed", "value"]], "greater", B)
                r = dict(lo, p_a=min(1.0, 2 * min(lo["p_a"], hi["p_a"])), p_b=min(1.0, 2 * min(lo["p_b"], hi["p_b"])))
            else:
                r = NS.test(d[["world", "model", "seed", "value"]], alt, B)
        T.append({"test": name, "text": text, "unit": unit, "d": d, "r": r, "alt": alt})

    ideal_sizes = [n for n in SIZES if any(D(df, "ideal", w, n, s) is not None for w in WORLDS for s in SEEDS)]
    add("P1", "realistic: Argon flat minus the best decentralized design, pooled over 32-256 drones, < 0", "instances",
        units_mean(lambda w, n, s: D(df, "realistic", w, n, s), POOL_P1), "less")
    add("P2", "realistic: slope of that difference per doubling of N (16-256 drones) < 0", "instances",
        units_slope(lambda w, n, s: D(df, "realistic", w, n, s), SIZES, min_points=4), "less")
    add("P3a", "interaction (realistic minus idealized) of that difference, pooled over 32-256 drones, < 0", "instances",
        units_mean(lambda w, n, s: I(df, w, n, s), POOL_P1), "less")
    add("P3b", f"slope of the interaction per doubling of N ({ideal_sizes[0] if ideal_sizes else '-'}-256 drones) < 0",
        "instances", units_slope(lambda w, n, s: I(df, w, n, s), ideal_sizes, min_points=3), "less")
    add("P5", "realistic: scaled hierarchy minus the best decentralized design, 128-256 drones (two-sided)", "instances",
        units_mean(lambda w, n, s: D(df, "realistic", w, n, s, arm="S"), POOL_P5), "two-sided")
    if (df.arm == "AM").any():
        am_seeds = sorted(df[df.arm == "AM"].seed.unique())
        add("P6", "realistic: Argon-run Mosaic minus the Argon flat coordinator, 32-64 drones, > 0", "instances",
            units_mean(lambda w, n, s: diff(val(df, "AM", "realistic", w, n, s), val(df, "A", "realistic", w, n, s)),
                       POOL_P6, seeds=am_seeds), "greater")
    ha = NS.holm([t["r"]["p_a"] if t["r"] else np.nan for t in T])
    hb = NS.holm([t["r"]["p_b"] if t["r"] else np.nan for t in T])
    for t, a, b in zip(T, ha, hb):
        t["holm_a"], t["holm_b"] = a, b
        r = t["r"]
        if r is None:
            t["verdict"] = "not testable"
        elif t["alt"] == "two-sided":
            sign = "positive" if r["est"] > 0 else "negative"
            t["verdict"] = (f"{sign} (both tests)" if (a < 0.05 and b < 0.05) else
                            (f"{sign} (bootstrap only)" if a < 0.05 else "no sign established"))
        else:
            right = (r["est"] < 0) if t["alt"] == "less" else (r["est"] > 0)
            t["verdict"] = ("supported" if (a < 0.05 and b < 0.05 and right) else
                            ("bootstrap only" if (a < 0.05 and right) else "not supported"))
    return T


# ----------------------------------------------------------------------------- formatting
def f3(x, sign=True):
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x:+.3f}" if sign else f"{x:.3f}"


def civ(m, lo, hi, sign=True):
    if m is None or not np.isfinite(m):
        return "-"
    return f"{f3(m, sign)} [{f3(lo, sign)}, {f3(hi, sign)}]"


def pf(p):
    if p is None or not np.isfinite(p):
        return "-"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def mean_ci(vals: dict, B: int) -> tuple:
    """Mean and 95% cluster-bootstrap interval over {(world, seed): value} (seeds within worlds)."""
    if not vals:
        return (np.nan, np.nan, np.nan, 0)
    d = _frame(vals)
    if len(d) == 1:
        v = float(d.value.iloc[0])
        return (v, v, v, 1)
    m, lo, hi = NS.mean_ci(d, B)
    return (m, lo, hi, len(d))


def tests_md(T) -> list:
    rows = []
    for t in T:
        r = t["r"]
        if r is None:
            rows.append([t["test"], t["text"], "-", "-", "-", "-", "-", "-", "-", "-", t["verdict"]])
            continue
        fa = (f"{r['pos']} / {r['neg']}" if t["alt"] in ("greater", "two-sided") else f"{r['neg']} / {r['pos']}")
        rows.append([t["test"], t["text"], f"{r['units']} {t['unit']}", civ(r["est"], r["lo"], r["hi"]), fa, pf(r["p_a"]),
                     pf(t["holm_a"]), f"{f3(r['lmm'])} ({r['se']:.3f}), {r['df']}" if np.isfinite(r["se"]) else "-",
                     pf(r["p_b"]), pf(t["holm_b"]), t["verdict"]])
    return md_table(["test", "prediction", "units", "estimate [95% CI]", "for / against", "p(a)", "Holm p(a)",
                     "model estimate (SE), df", "p(b)", "Holm p(b)", "verdict"], rows)


# ----------------------------------------------------------------------------- tables
def score_table(df, B: int) -> tuple:
    """[(label, cond, {N: (mean, lo, hi, cells)})] and figure-data rows."""
    out, fig = [], []
    series = [("A", None), ("S", None), ("M", None), ("T", None), ("AM", None), ("B", None)]
    for cond in ("realistic", "ideal"):
        for arm, _ in series:
            by = {}
            for n in SIZES:
                vals = {}
                for w in WORLDS:
                    for s in SEEDS:
                        v = best(df, cond, w, n, s)[0] if arm == "B" else val(df, arm, cond, w, n, s)
                        if v is not None:
                            vals[(w, s)] = v
                if vals:
                    by[n] = mean_ci(vals, B)
                    fig.append({"series": LABEL[arm], "arm": arm, "cond": cond, "n": n, "mean": by[n][0],
                                "lower": by[n][1], "upper": by[n][2], "cells": by[n][3]})
            if by:
                out.append((LABEL[arm], cond, by))
    for cond, lab, fn in (("realistic", "D_R = Argon flat minus best decentralized", lambda w, n, s: D(df, "realistic", w, n, s)),
                          ("ideal", "D_I = the same, idealized", lambda w, n, s: D(df, "ideal", w, n, s)),
                          ("realistic", "I = D_R minus D_I", lambda w, n, s: I(df, w, n, s)),
                          ("realistic", "scaled hierarchy minus best decentralized", lambda w, n, s: D(df, "realistic", w, n, s, "S")),
                          ("ideal", "scaled hierarchy minus best decentralized, idealized", lambda w, n, s: D(df, "ideal", w, n, s, "S"))):
        by = {}
        for n in SIZES:
            vals = {(w, s): fn(w, n, s) for w in WORLDS for s in SEEDS if fn(w, n, s) is not None}
            if vals:
                by[n] = mean_ci(vals, B)
                fig.append({"series": lab, "arm": "D", "cond": cond, "n": n, "mean": by[n][0], "lower": by[n][1],
                            "upper": by[n][2], "cells": by[n][3]})
        if by:
            out.append((lab, cond, by))
    return out, fig


FULL = [0]                               # world instances of a complete cell (set in analyze)


def score_md(tab, sign_rows=False) -> list:
    rows = []
    for lab, cond, by in tab:
        sign = lab.startswith(("D_", "I ", "scaled"))
        full = FULL[0] or max(v[3] for v in by.values())
        rows.append([lab, cond] + [(civ(*by[n][:3], sign=sign) + (f" (n={by[n][3]})" if by[n][3] != full else ""))
                                   if n in by else "-" for n in SIZES])
    return md_table(["series", "condition"] + [str(n) for n in SIZES], rows)


def per_world_md(df) -> list:
    rows = []
    for w in WORLDS:
        for arm in ("A", "S", "M", "T", "AM"):
            for cond in ("realistic", "ideal"):
                cells = []
                for n in SIZES:
                    v = [val(df, arm, cond, w, n, s) for s in SEEDS]
                    v = [x for x in v if x is not None]
                    cells.append(f"{np.mean(v):.3f}" + (f" (n={len(v)})" if len(v) != len(seeds_of(df)) else "") if v else "-")
                if any(c != "-" for c in cells):
                    rows.append([f"rt-{w}", LABEL[arm], cond] + cells)
    return md_table(["world", "design", "condition"] + [str(n) for n in SIZES], rows)


def best_md(df) -> list:
    rows = []
    for cond in ("realistic", "ideal"):
        for n in SIZES:
            c = {"M": 0, "T": 0}
            for w in WORLDS:
                for s in SEEDS:
                    b = best(df, cond, w, n, s)[1]
                    if b:
                        c[b] += 1
            if sum(c.values()):
                rows.append([cond, n, c["M"], c["T"]])
    return md_table(["condition", "N", "cells: Mosaic (contact) best", "cells: threshold2 best"], rows)


def mech_md(df) -> list:
    """Per arm and size, means over episodes (both worlds, seeds) in each condition."""
    cols = [("wait", "waiting share", 3), ("first_action", "first action (tick)", 2), ("coord_cycles", "coordinator cycles", 1),
            ("stale_share", "stale orders (share)", 3), ("report_age", "report age at base (ticks)", 2),
            ("delivered_up", "reports delivered by radio", 0), ("delivered_contact", "deliveries by contact", 0),
            ("rx_dropped", "receptions dropped (bandwidth)", 0), ("coord_s", "flat coordinator call (simulated s)", 1),
            ("h2_D1", "group batch (simulated s)", 1), ("h2_D2", "top call per cycle (simulated s; 0 without one)", 1),
            ("post_age", "age of the base post read (ticks)", 2), ("eff", "efficiency", 3)]
    rows = []
    for cond in ("realistic", "ideal"):
        for arm in ("A", "S", "M", "T", "AM"):
            for n in SIZES:
                x = df[(df.arm == arm) & (df.cond == cond) & (df.n == n)]
                if not len(x):
                    continue
                r = [cond, LABEL[arm], n, len(x)]
                for c, _, dgt in cols:
                    v = x[c].astype(float)
                    v = v[np.isfinite(v)]
                    r.append(f"{v.mean():.{dgt}f}" if len(v) else "-")
                rows.append(r)
    return md_table(["condition", "design", "N", "episodes"] + [c[1] for c in cols], rows)


def cost_md(df) -> list:
    rows = []
    for (arm, cond, n), x in df.groupby(["arm", "cond", "n"]):
        rows.append([LABEL[arm], cond, n, len(x), f"{x.calls.mean():.0f}", f"{x.prompt.mean() / max(1, x.calls.mean()):.0f}",
                     f"{x.out.mean() / max(1, x.calls.mean()):.0f}", f"{x.reasoning.mean() / max(1, x.calls.mean()):.0f}",
                     int(x.truncated.sum()), int(x.api_fail.sum()), f"{x.list_usd.mean():.3f}", f"{x.api_usd.sum():.2f}",
                     f"{x.wall_s.mean():.0f}"])
    return md_table(["design", "condition", "N", "episodes", "calls per episode", "prompt tokens per call",
                     "output tokens per call (with reasoning)", "reasoning tokens per call", "cut off", "failed at the limit",
                     "list US$ per episode", "API US$ total", "wall s per episode"], rows)


def span_md(df) -> list:
    rows = []
    for (arm, n), x in df[df.cond == "realistic"].groupby(["arm", "n"]):
        kinds = {}
        for bk in x.span_by_kind:
            for k, v in bk.items():
                d = kinds.setdefault(k, [0, 0, 0])
                d[0] = max(d[0], v["max_reports"])
                d[1] = max(d[1], v["max_orders"])
                d[2] += v["calls"]
        desc = "; ".join(f"{k}: reads {v[0]}, orders {v[1]}, {v[2] / len(x):.0f} calls" for k, v in sorted(kinds.items()))
        rows.append([LABEL[arm], n, x.span.iloc[0], desc or "-"])
    return md_table(["design", "N", "direct reports (rule)", "measured per kind of agent (realistic)"], rows)


def R_CAP() -> float:
    import nc_realtime_crossing_run as R
    return R.HARD_CAP


def ledger_md() -> tuple:
    import nc_realtime_crossing_run as R
    rows, by = R.ledger_rows(), {}
    for r in rows:
        if r.get("row") == "episode":
            k = (r["stage"], r["arm"])
            d = by.setdefault(k, [0, 0.0, 0.0])
            d[0] += 1
            d[1] += float(r["api_usd"])
            d[2] += float(r["list_usd"])
        elif r.get("row") == "check":
            d = by.setdefault(("engineering", "-"), [0, 0.0, 0.0])
            d[0] += 1
            d[1] += float(r.get("api_usd", 0))
            d[2] += float(r.get("list_usd", r.get("api_usd", 0)))
    tab = md_table(["stage", "arm", "rows", "API spend (US$)", "list price (US$)"],
                   [[k[0], k[1], v[0], f"{v[1]:.3f}", f"{v[2]:.3f}"] for k, v in sorted(by.items())])
    return tab, R.ledger_total()


def latency_md() -> list:
    """The latency model on this study's uncached Gemini 4 Argon calls (descriptive; section 5 and amendment P) and the
    calls failed at the API's limits."""
    import nc_realtime_crossing_run as R
    out = []
    try:
        sp = R.speed_check()
        out.append(f"Latency check (descriptive; the simulated time uses E3's registered speed): over {sp['calls']} uncached "
                   f"Gemini 4 Argon calls of this study (pilot and main stage) the measured latency had a median of "
                   f"{sp['median_latency_s']:.1f} s; the registered rule on these calls gives overhead "
                   f"{sp['overhead']:.2f} s, prefill {sp['prefill']:,.0f} tokens/s"
                   f"{' (measured)' if sp['prefill_measured'] else ' (the common value; not measurable)'}, decode "
                   f"{sp['decode']:.1f} tokens/s; median error of the predicted latency: E3's speed "
                   f"{sp['registered (E3)']['median_error_s']:+.1f} s, the frontier-span speed "
                   f"{sp['frontier span (S)']['median_error_s']:+.1f} s. The client's latency includes the wait for a "
                   "free connection and the API's queueing under this study's load (many parallel calls), so it measures "
                   "the service under load, not the model's speed.")
    except Exception as e:  # noqa: BLE001 - descriptive only
        out.append(f"Latency check: not available ({type(e).__name__}).")
    fl = R.FAIL_LOG
    n = len([x for x in fl.read_text().splitlines() if x.strip()]) if fl.exists() else 0
    out.append("")
    out.append(f"Gemini 4 Argon calls failed at the API's limits (experiments/nc/realtime_crossing/argon_failures.jsonl, "
               f"pilot included): {n}.")
    return out


# ----------------------------------------------------------------------------- the law (amendment L)
LAW_MD = ROOT / "paper_nc/notes/law_predictions_realtime.md"
LAW_SRC = ROOT / "experiments/nc/laws/predictions_realtime.json"
LAW_ARMS = {"S_flat": "A", "S_hier": "S", "S_contact Mosaic": "M", "S_threshold2": "T"}


def law() -> dict:
    return json.loads(LAW_JSON.read_text()) if LAW_JSON.exists() else {}


def register_law(write: bool = False) -> dict:
    """The law's registered numbers as this analysis reads them (amendment L): N* of the flat centre with its interval on
    the registered order ('below 16' < N* in 16-256 < 'beyond 256'; the interval is the 2.5th to 97.5th percentiles of
    the law's draws on that order: 'below 16' alone when more than 97.5% of its draws are below 16), and the predicted
    two-world mean scores of the four arms under the realistic constraints and of the flat centre's difference."""
    import hashlib
    import subprocess
    src = json.loads(LAW_SRC.read_text())
    ns = src["nstar_flat"]
    pb, pe = float(ns["p_below_16"]), float(ns["p_beyond_256"])
    interior = ns.get("interior")

    def q(p):                                   # quantile on the registered order
        if p < pb:
            return {"kind": "below"}
        if p >= 1 - pe:
            return {"kind": "beyond"}
        if interior is None:
            raise SystemExit("the law's file gives no interior distribution of N*; the interval cannot be read")
        return {"kind": "in", "value": float(np.percentile(interior, 100 * (p - pb) / max(1e-12, 1 - pb - pe)))}
    point = {"kind": "below"} if ns["point"] == -1 else ({"kind": "beyond"} if not np.isfinite(ns["point"]) else
                                                          {"kind": "in", "value": float(ns["point"])})
    scores, gap, gap_ci = {}, {}, {}
    for n in SIZES:
        rows = [r for r in src["point"] if r["n"] == n]
        for k, arm in LAW_ARMS.items():
            scores[f"{arm}|realistic|{n}"] = float(np.mean([r[k] for r in rows]))
        gap[str(n)] = float(np.mean([r["gap_flat"] for r in rows]))
        gap_ci[str(n)] = src["intervals"][f"both|{n}"]["gap_flat"]
    commit = subprocess.run(["git", "log", "-1", "--format=%H", "--", str(LAW_MD.relative_to(ROOT))], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    out = {"file": str(LAW_MD.relative_to(ROOT)), "commit": commit,
           "sha256_md": hashlib.sha256(LAW_MD.read_bytes()).hexdigest(),
           "sha256_json": hashlib.sha256(LAW_SRC.read_bytes()).hexdigest(),
           "nstar": {"point": point, "lo": q(0.025), "hi": q(0.975), "p_below_16": pb, "p_beyond_256": pe},
           "scores": scores, "D": gap, "D_ci": gap_ci,
           "assumed": "E3's Argon speed (2.78 s, 18,300 and 86 tokens/s); hierarchy2 with groups of about ten; "
                      "intervals for three-seed means"}
    if write:
        LAW_JSON.write_text(json.dumps(out, indent=1))
    return out


def order_key(v: dict) -> tuple:
    return {"below": (-1, 0.0), "in": (0, float(v.get("value", 0.0))), "beyond": (1, 0.0)}[v["kind"]]


def inside(obs: dict, lo: dict, hi: dict) -> bool:
    """The registered test: the observed N* lies within the law's interval on the order below < in-range < beyond."""
    return order_key(lo) <= order_key(obs) <= order_key(hi)


def kstr(v: dict) -> str:
    return {"below": "below 16", "beyond": "beyond 256"}.get(v["kind"]) or f"{v['value']:.0f}"


def law_md(ns: dict) -> list:
    L = law()
    if not L:
        return ["The law's predictions were not registered before the main stage (amendment W); no law test.", ""]
    obs = {"kind": ns["kind"], "value": ns["point"]} if ns["kind"] == "in" else {"kind": ns["kind"]}
    ok = inside(obs, L["nstar"]["lo"], L["nstar"]["hi"])
    out = [f"The law's prediction ({L['file']}, commit {L['commit'][:9]}, registered in amendment L): N* of the flat "
           f"centre = {kstr(L['nstar']['point'])}, 95% interval [{kstr(L['nstar']['lo'])}, {kstr(L['nstar']['hi'])}] "
           f"(P(below 16) = {L['nstar']['p_below_16']:.3f}, P(beyond 256) = {L['nstar']['p_beyond_256']:.3f}). "
           f"Observed N* = {kstr(obs)} (bootstrap interval [{nstr(ns['lo'])}, {nstr(ns['hi'])}]). Registered test: "
           f"observed N* inside the law's interval: **{'yes' if ok else 'no'}**. The law assumed "
           f"{L['assumed']}; this study ran those settings.", ""]
    return out


def law_vs_observed_md(df, B: int) -> list:
    L = law()
    if not L:
        return []
    rows = []
    for n in SIZES:
        for arm in ("A", "S", "M", "T"):
            pred = L["scores"].get(f"{arm}|realistic|{n}")
            vals = {(w, s): val(df, arm, "realistic", w, n, s) for w in WORLDS for s in SEEDS}
            vals = {k: v for k, v in vals.items() if v is not None}
            m, lo, hi, c = mean_ci(vals, B)
            rows.append([n, LABEL[arm], f"{pred:.3f}" if pred is not None else "-", civ(m, lo, hi, sign=False), c,
                         f3(m - pred) if (pred is not None and np.isfinite(m)) else "-"])
        vals = {(w, s): D(df, "realistic", w, n, s) for w in WORLDS for s in SEEDS}
        vals = {k: v for k, v in vals.items() if v is not None}
        m, lo, hi, c = mean_ci(vals, B)
        ci = L["D_ci"][str(n)]
        rows.append([n, "D_R (flat minus best decentralized)", f"{L['D'][str(n)]:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]",
                     civ(m, lo, hi), c, f3(m - L["D"][str(n)]) if np.isfinite(m) else "-"])
    return (["The law's predicted scores (two-world means, realistic) against the observed ones (descriptive):", ""]
            + md_table(["N", "series", "law", "observed [95% CI]", "cells", "observed minus law"], rows) + [""])


# ----------------------------------------------------------------------------- figure
def figure(df=None, path: Path = FIG, B: int = 2000):
    """(a) realistic and (b) idealized fraction rescued by team size per arm (95% cluster-bootstrap bands; the law's
    predicted realistic curves dotted in a), (c) D_R, D_I and the scaled hierarchy's difference with the crossing N*.
    v36 (figure clarity): redrawn in the house style (scripts/nature_style.py). Every line carries its design, the
    model that ran it and the condition in one key below a and b (shared) and one key below c; no key sits in a data
    area, the scattered notes ("lines at 1.0 overlap", the N* sentence) moved into the keys, and the titles state the
    finding. Plotted values are those of score_table (unchanged); x is shown in percent."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nature_style as ns
    ns.apply()
    df = load() if df is None else df
    _, fig_rows = score_table(df, B)
    ns_ = nstar(df, B)
    L = law()
    F = pd.DataFrame(fig_rows)
    P = 100.0
    dark = ns.MODEL_RAMP["Gemini 4 Argon"]
    STY = {  # arm: colour, marker, filled, label (design, model)
        "A": (dark, "*", True, "Single coordinator, Gemini 4 Argon"),
        "S": (ns.COL["two-level coordinator"], "s", True, "Two-level hierarchy, Gemini 4 Argon"),
        "M": (ns.COL["Mosaic"], "D", True, "Neighbour-only Mosaic, Gemini 2.5 Flash-Lite"),
        "T": (ns.COL["threshold"], "^", True, "Response threshold, Gemini 2.5 Flash-Lite"),
        "AM": (ns.COL["Mosaic, neighbour-only"], "D", False, "Neighbour-only Mosaic, Gemini 4 Argon"),
    }
    OFF = {"A": 0.0, "S": 0.0, "M": -0.05, "T": 0.05, "AM": 0.12}     # small x offsets so overlapping marks show
    MS = {"*": 4.6, "s": 2.9, "D": 2.7, "^": 3.0}
    W, H = 183.0, 86.0
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))

    def add(x0, y0, w, h):
        return fig.add_axes([x0 / W, y0 / H, w / W, h / H])

    ya, ha = 36.0, 38.0
    ax = [add(13.0, ya, 47.0, ha), add(70.0, ya, 47.0, ha), add(133.0, ya, 47.0, ha)]

    def xaxis(a):
        ns.log2_axis(a, list(SIZES), lim=(13.5, 300.0))
        a.spines["bottom"].set_bounds(16, 256)
        a.set_xlabel("Team size (drones)", labelpad=1.5)

    def mark(a, x, y, arm, z=5):
        c, mk, filled, _ = STY[arm]
        a.plot(x, y, color=c, lw=0, marker=mk, ms=MS[mk], mfc=c if filled else "white", mec="white" if filled else c,
               mew=0.35 if filled else 0.8, zorder=z)

    for k, cond in enumerate(("realistic", "ideal")):
        a = ax[k]
        xaxis(a)
        if cond == "realistic" and L.get("scores"):
            for arm in ("A", "S"):
                pts = sorted((int(kk.split("|")[2]), v) for kk, v in L["scores"].items()
                             if kk.split("|")[0] == arm and kk.split("|")[1] == "realistic")
                a.plot([p[0] for p in pts], [P * p[1] for p in pts], color=STY[arm][0], lw=0.9, ls=(0, (1.2, 1.3)),
                       zorder=2)
        for arm in ("A", "S", "M", "T", "AM"):
            x = F[(F.arm == arm) & (F.cond == cond)].sort_values("n")
            if not len(x):
                continue
            c = STY[arm][0]
            xs = x.n.values * 2 ** OFF[arm]
            if arm == "AM":      # two sizes only: bars, no line
                for xi, lo, hi in zip(xs, x.lower, x.upper):
                    a.plot([xi, xi], [P * lo, P * hi], color=c, lw=0.7, zorder=4)
            else:
                a.fill_between(xs, P * x.lower, P * x.upper, color=c, alpha=0.14, lw=0, zorder=1)
                a.plot(xs, P * x["mean"], color=c, lw=0.9, zorder=3)
            mark(a, xs, P * x["mean"].values, arm)
        a.set_ylim(0, 104)
        a.set_yticks([0, 25, 50, 75, 100])
        a.set_ylabel("Victims rescued (%)" if k == 0 else "", labelpad=2)
    ax[1].set_yticklabels([])
    for lab, ls, arm in (("D_R = Argon flat minus best decentralized", "-", "A"),
                         ("D_I = the same, idealized", (0, (3.0, 1.6)), "A"),
                         ("scaled hierarchy minus best decentralized", "-", "S")):
        x = F[(F.series == lab)].sort_values("n")
        if len(x):
            c = STY[arm][0]
            ax[2].fill_between(x.n, P * x.lower, P * x.upper, color=c, alpha=0.14, lw=0, zorder=1)
            ax[2].plot(x.n, P * x["mean"], color=c, lw=0.9, ls=ls, zorder=3)
            mark(ax[2], x.n.values, P * x["mean"].values, arm)
    if L.get("D"):
        pts = sorted((int(kk), v) for kk, v in L["D"].items())
        ax[2].plot([p[0] for p in pts], [P * p[1] for p in pts], color=dark, lw=0.9, ls=(0, (1.2, 1.3)), zorder=2)
    ns.zero(ax[2], color=ns.INK3, lw=0.5)
    xaxis(ax[2])
    ax[2].set_ylim(-85, 15)
    ax[2].set_yticks([-75, -50, -25, 0])
    ax[2].set_ylabel("Difference in victims\nrescued (points)", labelpad=2, linespacing=1.1)
    assert ns_["kind"] == "below", ns_          # the title and key below state that N* lies below 16 drones
    titles = ("Under realistic constraints, both Argon designs\nrescued fewer victims than local rules",
              "In turn-based time, every design rescued\nevery victim from 32 drones on",
              "The single coordinator stayed behind at every\nsize, and by more as the team grew")
    for a, s, t in zip(ax, "abc", titles):
        a.text(-0.20 if s != "b" else -0.06, 1.04, s, transform=a.transAxes, fontsize=8, fontweight="bold",
               va="bottom", ha="left")
        a.text(-0.06 if s != "b" else 0.04, 1.04, t, transform=a.transAxes, fontsize=6.5, va="bottom", ha="left",
               linespacing=1.15)
    ax[0].text(0.0, -0.0, "", transform=ax[0].transAxes)

    # ---- keys (axes in millimetres, y down)
    def keyax(x0, w):
        k = add(x0, 0.5, w, 22.0)
        k.set_xlim(0, w)
        k.set_ylim(22.0, 0)
        k.axis("off")
        return k

    def row(k, x, y, text):
        k.text(x + 7.0, y, text, fontsize=6, va="center", ha="left")

    def line_key(k, x, y, arm, ls="-", band=True, marker=True):
        c, mk, filled, _ = STY[arm]
        if band:
            k.fill_between([x + 0.4, x + 5.6], [y - 0.9] * 2, [y + 0.9] * 2, color=c, alpha=0.14, lw=0)
        k.plot([x + 0.4, x + 5.6], [y, y], color=c, lw=0.9, ls=ls)
        if marker:
            k.plot([x + 3.0], [y], marker=mk, ms=MS[mk], color=c, mfc=c if filled else "white",
                   mec="white" if filled else c, mew=0.35 if filled else 0.8)

    dy = 3.0
    k1 = keyax(13.0, 106.0)
    k1.text(0, 0.8, "a, b (same marks in both)", fontsize=6, fontweight="bold", va="center")
    y = 0.8 + dy
    for arm in ("A", "S", "M", "T"):
        line_key(k1, 0, y, arm)
        row(k1, 0, y, STY[arm][3])
        y += dy
    c = STY["AM"][0]
    k1.plot([3.0, 3.0], [y - 1.0, y + 1.0], color=c, lw=0.7)
    k1.plot([3.0], [y], marker="D", ms=MS["D"], mfc="white", mec=c, mew=0.8)
    row(k1, 0, y, STY["AM"][3] + " (a; 32, 64 drones)")
    xb = 70.0
    y = 0.8 + dy
    row(k1, xb - 7.0, y, "Lines and marks, means")
    y += dy * 1.5
    k1.fill_between([xb + 0.4, xb + 5.6], [y - 0.9] * 2, [y + 0.9] * 2, color=ns.INK3, alpha=0.2, lw=0)
    row(k1, xb, y, "Shading in the line's colour, 95%\nconfidence interval (bars: open diamonds)")
    y += dy * 2.0
    k1.plot([xb + 0.4, xb + 2.7], [y, y], color=STY["A"][0], lw=0.9, ls=(0, (1.2, 1.3)))
    k1.plot([xb + 3.3, xb + 5.6], [y, y], color=STY["S"][0], lw=0.9, ls=(0, (1.2, 1.3)))
    row(k1, xb, y, "The law's prediction for the coordinator\nand the hierarchy (in a; in c, coordinator)")
    y += dy * 2.0
    row(k1, xb - 7.0, y, "Above 99% the Flash-Lite lines overlap; in b,\nall four lines lie at 100% from 32 drones on")
    k2 = keyax(133.0, 50.0)
    k2.text(0, 0.8, "c, each design minus the best local one", fontsize=6, fontweight="bold", va="center")
    y = 0.8 + dy
    line_key(k2, 0, y, "A")
    row(k2, 0, y, "Single coordinator, realistic")
    y += dy
    line_key(k2, 0, y, "A", ls=(0, (3.0, 1.6)))
    row(k2, 0, y, "Single coordinator, turn-based")
    y += dy
    line_key(k2, 0, y, "S")
    row(k2, 0, y, "Two-level hierarchy, realistic")
    y += dy
    line_key(k2, 0, y, "A", ls=(0, (1.2, 1.3)), band=False, marker=False)
    row(k2, 0, y, "The law's prediction, single coordinator")
    y += dy * 1.45
    row(k2, -7.0, y, "Best local design: the higher of the two\nFlash-Lite designs in each world and seed")
    ns.lint(fig)
    path.parent.mkdir(parents=True, exist_ok=True)
    ns.save(fig, path.name, outdir=path.parent, tight=False)
    F.to_csv(OUT / "figure_data.csv", index=False)
    return F


# ----------------------------------------------------------------------------- the section
def interpretation(T, ns) -> list:
    v = {t["test"]: t["verdict"] for t in T}
    s = []
    p1, p2 = v.get("P1") == "supported", v.get("P2") == "supported"
    if p1 and p2:
        s.append("P1 and P2 supported: under the realistic constraints even the frontier centre lost to the best "
                 "inexpensive decentralized design, and its deficit deepened with every doubling of the team.")
    elif p1:
        s.append("P1 supported, P2 not: under the realistic constraints the frontier centre lost to the best "
                 "inexpensive decentralized design, but the deficit did not measurably deepen with team size over "
                 "16-256 drones (a cost of time and radio that does not grow detectably with N here).")
    elif p2:
        s.append("P2 supported, P1 not: the centre's position worsened with team size under the constraints, but no "
                 "pooled loss over 32-256 drones was established.")
    else:
        s.append("Neither P1 nor P2 supported: no evidence that the realistic constraints make the frontier centre lose "
                 "to the inexpensive decentralized designs in these worlds.")
    p3a, p3b = v.get("P3a") == "supported", v.get("P3b") == "supported"
    s.append({(True, True): "P3a and P3b supported: the constraints cost the centre more than the decentralized designs, "
                            "and more so the larger the team: the loss is caused by real time, not by the worlds.",
              (True, False): "P3a supported, P3b not: the constraints cost the centre more than the decentralized "
                             "designs, by an amount that did not detectably grow with N.",
              (False, True): "P3b supported, P3a not: the constraints' extra cost to the centre grew with N, but its "
                             "pooled size over 32-256 drones was not established.",
              (False, False): "P3a and P3b not supported: no evidence that the constraints cost the centre more than "
                              "the decentralized designs."}[(p3a, p3b)])
    p5 = v.get("P5", "not testable")
    if p5.startswith("positive (both"):
        s.append("P5 positive: at 128-256 drones the scaled hierarchy (at most 16 direct reports, group calls in "
                 "parallel) scored above the best decentralized design even under the constraints: organizing the "
                 "centre recovers what the flat centre lost.")
    elif p5.startswith("negative (both"):
        s.append("P5 negative: at 128-256 drones even the scaled hierarchy scored below the best decentralized design "
                 "under the constraints: the cost lies in central control over a shared radio and in waiting for "
                 "orders, not only in one centre's span.")
    else:
        s.append(f"P5: {p5}: no sign established for the scaled hierarchy against the best decentralized design at "
                 "128-256 drones under the constraints.")
    if "P6" in v:
        s.append("P6 supported: run by Gemini 4 Argon itself, Mosaic scored above Argon's flat centre under the "
                 "constraints: the decentralized designs' advantage comes from the organization, not from the model."
                 if v["P6"] == "supported" else
                 f"P6 {v['P6']}: the Argon-run Mosaic was not shown to score above Argon's flat centre; the "
                 "organization and the model are not separated by this arm.")
    s.append(f"P4: N* = {nkind(ns)}, 95% bootstrap interval [{nstr(ns['lo'])}, "
             f"{nstr(ns['hi'])}]; resamples below the smallest size {ns['share']['below']:.2f}, crossing inside the "
             f"range {ns['share']['in']:.2f}, beyond 256 {ns['share']['beyond']:.2f}. Registered expectation (N* <= 32, "
             f"judged by the interval's upper end): {'met' if np.isfinite(ns['hi']) and ns['hi'] <= 32 else 'not met'}.")
    return s


def summary_md(T, ns, df) -> list:
    v = {t["test"]: t for t in T}

    def one(name):
        t = v[name]
        r = t["r"]
        if r is None:
            return f"{name} not testable"
        return (f"{name} {civ(r['est'], r['lo'], r['hi'])}, {t['verdict']} (Holm p(a) {pf(t['holm_a'])}, "
                f"p(b) {pf(t['holm_b'])})")
    L = law()
    lawtxt = ""
    if L:
        obs = {"kind": ns["kind"], "value": ns["point"]} if ns["kind"] == "in" else {"kind": ns["kind"]}
        lawtxt = (f" The law (registered in amendment L) predicted N* {kstr(L['nstar']['point'])} with interval "
                  f"[{kstr(L['nstar']['lo'])}, {kstr(L['nstar']['hi'])}]: observed inside, "
                  f"**{'yes' if inside(obs, L['nstar']['lo'], L['nstar']['hi']) else 'no'}**.")
        d256 = [D(df, "realistic", w, 256, s) for w in WORLDS for s in SEEDS]
        d256 = [x for x in d256 if x is not None]
        ins, outs = [], []
        for n in SIZES:
            dn = [D(df, "realistic", ww, n, s) for ww in WORLDS for s in SEEDS]
            dn = [x for x in dn if x is not None]
            if dn:
                lo, hi = L["D_ci"][str(n)]
                (ins if lo <= np.mean(dn) <= hi else outs).append((n, float(np.mean(dn)), lo, hi))
        if ins or outs:
            lawtxt += (" The observed mean D_R lay inside the law's predicted interval at "
                       + (", ".join(str(x[0]) for x in ins) or "no size") + " drones"
                       + ("" if not outs else "; outside at " + "; ".join(
                           f"{n} drones ({m:+.3f} against [{lo:+.3f}, {hi:+.3f}])" for n, m, lo, hi in outs)) + ".")

    def w(arm, n, cond="realistic"):
        x = df[(df.arm == arm) & (df.cond == cond) & (df.n == n)]
        return float(x.wait.mean()) if len(x) else np.nan
    di = [D(df, "ideal", ww, n, s) for ww in WORLDS for n in SIZES if n >= 32 for s in SEEDS]
    di = [x for x in di if x is not None]
    import nc_realtime_crossing_run as R
    def sc(arm, ns_, cond="realistic"):
        x = df[(df.arm == arm) & (df.cond == cond) & df.n.isin(ns_)].groupby("n").score.mean()
        return (float(x.min()), float(x.max())) if len(x) else (np.nan, np.nan)
    def rg(x):
        return f"{x[0]:.2f}" if round(x[0], 2) == round(x[1], 2) else f"{x[0]:.2f}-{x[1]:.2f}"
    a_small, a_256 = sc("A", (16, 32)), sc("A", (256,))
    dec = sc("M", SIZES) + sc("T", SIZES)
    s_rng, am_rng, a_mid = sc("S", SIZES), sc("AM", (32, 64)), sc("A", (32, 64))
    out = ["### Summary", "",
           "Registered tests (Holm over six tests within each method; supported = both tests): "
           + "; ".join(one(k) for k in ("P1", "P2", "P3a", "P3b", "P5", "P6") if k in v) + ". "
           f"P4: N* {nkind(ns)} (95% bootstrap interval [{nstr(ns['lo'])}, {nstr(ns['hi'])}]; every resample below 16 "
           f"drones: {ns['share']['below']:.2f})." + lawtxt, "",
           "Under the realistic constraints the Argon flat coordinator's drones waited "
           f"{w('A', 16):.2f} of their time at 16 drones and {w('A', 256):.2f} at 256 (Mosaic {w('M', 16):.3f} and "
           f"{w('M', 256):.3f}, threshold2 {w('T', 16):.3f} and {w('T', 256):.3f}); its mean score was "
           f"{rg(a_small)} at 16 and 32 drones and {a_256[0]:.2f} at 256, while Mosaic with contact relay "
           f"and threshold2, run by Gemini 2.5 Flash-Lite, scored {min(dec):.2f}-{max(dec):.2f} at every size. Without "
           f"the constraints every design rescued every victim from 32 drones on (D_I = {np.mean(di):+.3f} at 32-256 "
           f"drones), so P3a's estimate equals P1's. The scaled hierarchy did not escape ({rg(s_rng)} "
           f"under the constraints), and Mosaic run by Gemini 4 Argon itself scored {rg(am_rng)} at "
           f"32-64 drones, where Argon's flat centre scored {rg(a_mid)}. Spend: "
           f"US${R.ledger_total():.2f} of the US${R.HARD_CAP:.0f} cap.", ""]
    return out


def analyze(B: int = BOOT, write: bool = False, df=None) -> str:
    df = load() if df is None else df
    FULL[0] = 2 * len(seeds_of(df))
    T = registered_tests(df, B)
    ns = nstar(df, B)
    ns_i = nstar(df, B, cond="ideal")
    tab, _ = score_table(df, B)
    L = ["", HEADING, "",
         "Pre-registered in paper_nc/notes/prereg_realtime_crossing.md (registration, amendments and deviations "
         "there). Code: rescueenv/realtime_crossing.py (the 16- to 256-drone rt worlds, the scaled hierarchy, contact "
         "Mosaic and threshold2 over the mesh radio), scripts/nc_realtime_crossing_run.py (runner, ledger, cap rule), "
         "scripts/nc_realtime_crossing.py (this analysis), tests/test_realtime_crossing.py; episodes, call log and "
         "spend ledger in experiments/nc/realtime_crossing. Worlds: rt-clustered and rt-wildfire (the standard 35 x 35 "
         "world with one base and 18 victims; N drones; the realistic-constraint study's rule). Conditions: realistic "
         "(decision latency from each call's token counts at measured speeds, ticks of 10 s; mesh radio, one hop per "
         "tick, 4 messages per node and tick, 10% losses) and idealized (turn-based control), same seeds. Gemini 4 "
         "Argon on the Gemini API (US$2 / US$10 per million tokens; reply budget 32,768; default reasoning; "
         "temperature 0.7; study E3's registered speed, 2.78 s + prompt / 18,300 + output / 86 tokens/s); Gemini 2.5 "
         "Flash-Lite (0.47 s, 18,300, 324 tokens/s). Arms: Argon flat raw-report coordinator (design hierarchy), Argon "
         "scaled hierarchy (rescueenv/realtime.py hierarchy2: groups of about ten in parallel and a top coordinator), "
         "Mosaic with contact relay and fade 10 and threshold2 (Gemini 2.5 Flash-Lite); the cap rule's step 3 cut the "
         f"optional Argon-run Mosaic and seed 4; amendment R restored the Argon-run Mosaic (realistic, 32 and 64 drones, "
         f"seeds 0-2) under a cap raised to US$230 (seeds {seed_text(df)}).", "",
         ] + summary_md(T, ns, df) + [
         "### Pre-registered tests", "",
         f"Units: world instances (world, seed). (a) cluster bootstrap, seeds within worlds ({B} resamples); (b) linear "
         "model with sum-coded world effects, t reference (df: instances minus worlds). Holm within each method. "
         "Supported: both Holm-adjusted p below 0.05 and the estimate in the predicted direction. 'for / against': "
         "units in the predicted direction / against it (P5: positive / negative).", ""]
    L += tests_md(T) + [""]
    L += ["### The crossing size N* (P4)", "",
          f"Mean D_R by size (realistic): " + ", ".join(f"{n}: {d:+.3f}" for n, d in zip(ns["sizes"], ns["D"])) + ". "
          f"N* (crossing rule: the size from which D_R stays below 0, interpolated on log2 N) = {nkind(ns)}, "
          f"95% bootstrap interval [{nstr(ns['lo'])}, {nstr(ns['hi'])}] ({ns['draws']} draws; below "
          f"{ns['share']['below']:.2f}, in {ns['share']['in']:.2f}, beyond {ns['share']['beyond']:.2f}). Idealized "
          f"control: mean D_I by size " + ", ".join(f"{n}: {d:+.3f}" for n, d in zip(ns_i["sizes"], ns_i["D"]))
          + f"; N* = {nkind(ns_i)}.", ""]
    L += law_md(ns)
    L += ["### Interpretation fixed in advance (pre-registration section 8)", ""] + [f"- {x}" for x in interpretation(T, ns)] + [""]
    L += ["### Fraction rescued by team size", "",
          f"Mean over cells (both worlds, seeds {seed_text(df)}; n = cells where it differs from "
          f"{2 * len(seeds_of(df))}) with the 95% cluster-bootstrap interval.", ""]
    L += score_md(tab) + [""]
    L += law_vs_observed_md(df, B)
    L += ["By world (mean over seeds):", ""] + per_world_md(df) + [""]
    L += ["Which design is the best decentralized design per cell:", ""] + best_md(df) + [""]
    L += ["### Waiting, stale orders and the radio", "", "Means over episodes.", ""] + mech_md(df) + [""]
    L += ["### Span: direct reports read and orders written", ""] + span_md(df) + [""]
    L += ["### Calls, tokens and cost", ""] + cost_md(df) + [""]
    L += latency_md() + [""]
    tab_l, tot = ledger_md()
    L += ["Spend ledger (experiments/nc/realtime_crossing/spend.jsonl):", ""] + tab_l + ["",
          f"Total spend (ledger rule: engineering rows plus each process's latest client total, with reconciliation "
          f"rows for stopped processes): US${tot:.2f} of the US${R_CAP():.0f} cap (US$200 at registration, raised to "
          "US$230 by the authors in amendment R to restore arm AM).", ""]
    L += ["### Figure", "", "paper_nc/figures/fig_realtime_crossing.pdf/png: fraction rescued by team size for each "
          "arm (a) under the realistic constraints, with the law's predicted curves for the two Argon centres (dotted), "
          "and (b) in the idealized control; (c) D_R, D_I and the scaled hierarchy's difference from the best "
          "decentralized design, with N* (and its interval when it lies inside the range) and the law's predicted D_R "
          "(dotted). Bands: 95% cluster-bootstrap intervals. Figure data: experiments/nc/realtime_crossing/"
          "figure_data.csv (the score table above).", ""]
    text = "\n".join(L)
    if write:
        figure(df)
        cur = RESULTS.read_text()
        if HEADING in cur:
            raise SystemExit("the section is already in RESULTS_NC.md")
        RESULTS.write_text(cur.rstrip("\n") + "\n" + text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["analyze", "figure", "register-law"])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--boot", type=int, default=BOOT)
    a = ap.parse_args()
    if a.cmd == "figure":
        figure(B=min(a.boot, 2000))
        return
    if a.cmd == "register-law":
        print(json.dumps(register_law(a.write), indent=1))
        return
    print(analyze(a.boot, a.write))


if __name__ == "__main__":
    main()
