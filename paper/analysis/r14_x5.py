#!/usr/bin/env python3
"""Analysis of round-14 experiment X-5 (registered in registrations/prereg_r14_x5.md; written before any registered
episode exists).

Episodes: experiments/r14/x5/episodes (scripts/r14_x5_run.py). Unit of analysis: the world instance (world, seed); every
difference is paired on the same world and seed. Outcome: fraction of victims rescued at the end of the episode.

Family A (Gemini 4 Argon, the paper's setting: 10 s per step, fitted latency constants, four calls in flight, 32 drones):
  H1  NatureSwarm minus the serial coordinator > 0
  H2  NatureSwarm minus the pipelined coordinator > 0
Family F (Gemini 2.5 Flash-Lite, 32 drones, four calls in flight): NatureSwarm minus the serial coordinator, two-sided, at
  F2, F10, F30   2, 10 and 30 s per step (fitted constants)
  Fx0.5, Fx2     10 s per step with the latency constants x 0.5 and x 2 (only if the stage ran)
Two methods per test, as in the earlier registered real-time studies (scripts/nc_span.py test): (a) cluster bootstrap over
world instances, seeds resampled within worlds (10,000 resamples); (b) linear model with a sum-coded world effect, t
reference with instances minus worlds degrees of freedom. Holm within each family and method. A one-sided test is
supported when both Holm-adjusted p values are below 0.05 and the estimate has the predicted sign; a two-sided test
establishes a sign ('positive' / 'negative') on the same condition, with p = 2 x the smaller one-sided p.
Sensitivity (reported, no decision): the t interval over instances and the exact sign-flip permutation p value.
Crossover (estimate): on the axis r = call time relative to one step, relative to the paper's setting (r = 10 / seconds
per step x latency factor), the r at which the mean lead reaches zero, interpolated on log2 r, on each side of r = 1.

  python3 scripts/r14_x5.py analyze [--write]     # --write: experiments/r14/x5/results.json and summary.md
  python3 scripts/r14_x5.py planted               # the tests on planted data (no episode needed)
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_span as NS  # noqa: E402

OUT = ROOT / "experiments/r14/x5"
PREREG = "paper_nc/notes/prereg_r14_x5.md"
ARGON, CHEAP = "gemini-4-argon", "gemini-2.5-flash-lite"
WORLDS = ("clustered", "wildfire")
SEEDS = (145001, 145002, 145003, 145004)
BOOT = 10000
CAP = 70.0
CONDS = {"s10": (10.0, 1.0), "s2": (2.0, 1.0), "s30": (30.0, 1.0), "s10x0.5": (10.0, 0.5), "s10x2": (10.0, 2.0)}
COND_LABEL = {"s10": "10 s per step (the paper's setting)", "s2": "2 s per step", "s30": "30 s per step",
              "s10x0.5": "10 s per step, latency x 0.5", "s10x2": "10 s per step, latency x 2"}
ARM_LABEL = {"NS": "NatureSwarm", "serial": "serial coordinator", "pipe": "pipelined coordinator"}
MODEL_LABEL = {ARGON: "Gemini 4 Argon", CHEAP: "Gemini 2.5 Flash-Lite"}
F_TESTS = (("F2", "s2"), ("F10", "s10"), ("F30", "s30"), ("Fx0.5", "s10x0.5"), ("Fx2", "s10x2"))


def ratio(cond: str) -> float:
    """Call time relative to one step, relative to the paper's setting."""
    tick, f = CONDS[cond]
    return 10.0 / tick * f


# ----------------------------------------------------------------------------- data
def load(out: Path = OUT) -> pd.DataFrame:
    rows = []
    for f in sorted((out / "episodes").glob("*/*/*/*/s*.json")):
        r = json.loads(f.read_text())
        q, p, rt = r.get("queue") or {}, r.get("pipeline") or {}, r.get("realtime") or {}
        rows.append({"model": r["model"], "arm": r["arm"], "cond": r["cond"], "world": r["world"], "n": int(r["n"]),
                     "seed": int(r["seed"]), "stage": r["stage"], "score": float(r["score"]),
                     "eff": float(r["eff"]) if r.get("eff") is not None else np.nan,
                     "wait": float(r["wait_share"]) if r.get("wait_share") is not None else np.nan,
                     "calls": int(r["calls"]), "prompt": int(r["prompt_tokens"]), "out": int(r["output_tokens"]),
                     "truncated": int(r["truncated"]), "api_fail": int(r["api_failures"]),
                     "cached": int(r.get("cached_calls", 0)), "list_usd": float(r["list_usd"]),
                     "api_usd": float(r["api_usd"]), "mean_wait_s": float(q.get("mean_wait_s", 0.0)),
                     "share_over_tick": float(q.get("share_wait_over_tick", 0.0)),
                     "peak": int(q.get("peak_in_service", 0)), "sim_call_s": r.get("sim_call_s_mean"),
                     "orders_applied": rt.get("orders_applied", 0), "orders_stale": rt.get("orders_stale", 0),
                     "drones_per_call": (p.get("drones_ordered", 0) / p["calls"]) if p.get("calls") else np.nan,
                     "unread": (r.get("counts") or {}).get("unread_orders", 0), "wall_s": float(r.get("wall_s") or 0.0)})
    cols = ["model", "arm", "cond", "world", "n", "seed", "stage", "score", "eff", "wait", "calls", "prompt", "out",
            "truncated", "api_fail", "cached", "list_usd", "api_usd", "mean_wait_s", "share_over_tick", "peak",
            "sim_call_s", "orders_applied", "orders_stale", "drones_per_call", "unread", "wall_s"]
    return pd.DataFrame(rows, columns=cols)


def cell(df, model, arm, cond, n, col="score") -> dict:
    g = df[(df.model == model) & (df.arm == arm) & (df.cond == cond) & (df.n == n)]
    return {(r.world, int(r.seed)): float(getattr(r, col)) for r in g.itertuples()}


def paired(df, model, a, b, cond, n, col="score", seeds=None) -> pd.DataFrame:
    """One row per world instance on which both arms ran: value = arm a minus arm b."""
    xa, xb = cell(df, model, a, cond, n, col), cell(df, model, b, cond, n, col)
    rows = [{"world": w, "model": model, "seed": s, "value": xa[(w, s)] - xb[(w, s)]}
            for (w, s) in sorted(set(xa) & set(xb)) if seeds is None or s in seeds]
    return pd.DataFrame(rows, columns=["world", "model", "seed", "value"])


def stored_capped(n: int = 32) -> pd.DataFrame:
    """NatureSwarm minus the serial coordinator per world instance in the stored four-call study of the same cell
    (experiments/nc/v45/concurrency-argon-mosaic, Argon, 10 s per step, four calls in flight, seeds 4500-4503)."""
    base = ROOT / "experiments/nc/v45/concurrency-argon-mosaic/episodes/q4"
    sc = {}
    for f in sorted(base.glob(f"rt-*-{n}/*/s*.json")):
        r = json.loads(f.read_text())
        sc[(r["world"], int(r["seed"]), r["design"])] = float(r["score"])
    rows = [{"world": w, "model": ARGON, "seed": s, "value": sc[(w, s, "mosaic-11101-con-f10")] - sc[(w, s, "hierarchy")]}
            for (w, s, d) in sorted(sc) if d == "hierarchy" and (w, s, "mosaic-11101-con-f10") in sc]
    return pd.DataFrame(rows, columns=["world", "model", "seed", "value"])


def complete_seeds(df, model, arms, cond, n) -> list:
    out = []
    for s in SEEDS:
        if all((w, s) in cell(df, model, a, cond, n) for a in arms for w in WORLDS):
            out.append(s)
    return out


# ----------------------------------------------------------------------------- statistics
def sign_flip(vals) -> float:
    """Exact two-sided sign-flip permutation p of the mean over the units (all 2^n sign patterns; n <= 16 here)."""
    v = np.asarray(vals, float)
    n = len(v)
    if n == 0 or n > 20:
        return float("nan")
    obs = abs(v.mean())
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    return float((np.abs((signs * v).mean(axis=1)) >= obs - 1e-12).mean())


def t_interval(vals) -> tuple:
    v = np.asarray(vals, float)
    n = len(v)
    if n < 2:
        return (float("nan"), float("nan"))
    se = v.std(ddof=1) / math.sqrt(n)
    h = stats.t.ppf(0.975, n - 1) * se
    return (float(v.mean() - h), float(v.mean() + h))


def one_test(u: pd.DataFrame, alt: str, B: int) -> dict:
    """alt: 'greater', 'less' or 'two-sided'. Needs at least two seeds in each world that has data and four instances."""
    if len(u) < 4 or u.groupby("world").seed.nunique().min() < 2:
        return None
    g = NS.test(u, "greater", B)
    if alt == "two-sided":
        ls = NS.test(u, "less", B)
        g["p_a"] = min(1.0, 2 * min(g["p_a"], ls["p_a"]))
        g["p_b"] = min(1.0, 2 * min(g["p_b"], ls["p_b"])) if np.isfinite(g["p_b"]) and np.isfinite(ls["p_b"]) else float("nan")
    elif alt == "less":
        g = NS.test(u, "less", B)
    g["t_lo"], g["t_hi"] = t_interval(u.value)
    g["p_flip"] = sign_flip(u.value)
    g["values"] = [round(float(x), 4) for x in u.value]
    return g


def family(tests: list, B: int) -> list:
    """tests: dicts with name, text, alt, d (units). Holm within the family, separately for each method."""
    for t in tests:
        t["r"] = one_test(t["d"], t["alt"], B)
        t["holm_a"] = t["holm_b"] = float("nan")
    fam = [t for t in tests if t["r"] is not None]
    for t, a, b in zip(fam, NS.holm([t["r"]["p_a"] for t in fam]), NS.holm([t["r"]["p_b"] for t in fam])):
        t["holm_a"], t["holm_b"] = a, b
    for t in tests:
        r = t["r"]
        if r is None:
            t["verdict"] = "not testable (fewer than two complete seeds per world)"
            continue
        both, boot = t["holm_a"] < 0.05 and t["holm_b"] < 0.05, t["holm_a"] < 0.05
        if t["alt"] == "two-sided":
            sign = "positive" if r["est"] > 0 else "negative"
            t["verdict"] = sign if both else (f"{sign} (bootstrap only)" if boot else "no sign established")
        else:
            right = r["est"] > 0 if t["alt"] == "greater" else r["est"] < 0
            t["verdict"] = "supported" if (both and right) else ("bootstrap only" if (boot and right) else "not supported")
    return tests


def mean_ci(u: pd.DataFrame, B: int) -> tuple:
    if not len(u):
        return (float("nan"),) * 3 + (0,)
    if len(u) == 1 or u.groupby("world").seed.nunique().min() < 2:
        m = float(u.value.mean())
        return (m, float("nan"), float("nan"), len(u))
    m, lo, hi = NS.mean_ci(u, B)
    return (float(m), float(lo), float(hi), len(u))


def cross_side(rs: list, leads: list):
    """Moving away from r = 1 along rs (sorted by distance from 1; rs[0] = 1): the first r at which the lead reaches 0,
    interpolated on log2 r. Returns ('at', 1.0) if the lead at r = 1 is <= 0, ('inside', r*) or ('none', inf)."""
    if leads[0] <= 0:
        return ("at", 1.0)
    for i in range(1, len(rs)):
        if leads[i] <= 0:
            x0, x1 = math.log2(rs[i - 1]), math.log2(rs[i])
            x = x0 + (x1 - x0) * leads[i - 1] / (leads[i - 1] - leads[i])
            return ("inside", float(2 ** x))
    return ("none", float("inf"))


def crossover(df, model, n, conds, B: int, seed: int = 0) -> dict:
    """The crossover of the lead (NatureSwarm minus serial coordinator) on each side of the paper's setting, with a
    cluster-bootstrap interval (seeds resampled within worlds, the same resample for every condition; 'none' counts as
    infinity on the slow side and as 0 on the fast side)."""
    conds = [c for c in conds if len(paired(df, model, "NS", "serial", c, n))]
    if "s10" not in conds:
        return {}
    seeds = sorted(set.intersection(*[set(paired(df, model, "NS", "serial", c, n).seed) for c in conds]))
    val = {c: {(r.world, int(r.seed)): r.value for r in paired(df, model, "NS", "serial", c, n).itertuples()} for c in conds}
    inst = [(w, s) for w in WORLDS for s in seeds if all((w, s) in val[c] for c in conds)]
    if len(inst) < 4:
        return {}
    sides = {"slower calls (r > 1)": sorted([c for c in conds if ratio(c) >= 1], key=ratio),
             "faster calls (r < 1)": sorted([c for c in conds if ratio(c) <= 1], key=lambda c: -ratio(c))}
    rng = np.random.default_rng(seed)
    by_w = {w: [s for (w2, s) in inst if w2 == w] for w in WORLDS}
    out = {"conditions": conds, "instances": len(inst), "lead": {c: float(np.mean([val[c][i] for i in inst])) for c in conds}}
    draws = []
    for _ in range(B):
        draws.append([(w, s) for w in WORLDS if by_w[w] for s in rng.choice(by_w[w], len(by_w[w]))])
    for name, cs in sides.items():
        if len(cs) < 2:
            continue
        rs = [ratio(c) for c in cs]
        kind, r = cross_side(rs, [out["lead"][c] for c in cs])
        bs = [cross_side(rs, [float(np.mean([val[c][i] for i in dr])) for c in cs]) for dr in draws]
        far = name.startswith("slower")
        xs = np.array([(b[1] if b[0] != "none" else (np.inf if far else 0.0)) for b in bs])
        lo, hi = np.percentile(xs, [2.5, 97.5])
        out[name] = {"kind": kind, "r": r, "lo": float(lo), "hi": float(hi), "range": [min(rs), max(rs)],
                     "share_none": float(np.mean([b[0] == "none" for b in bs])),
                     "share_inside": float(np.mean([b[0] == "inside" for b in bs])),
                     "share_at": float(np.mean([b[0] == "at" for b in bs]))}
    return out


# ----------------------------------------------------------------------------- the registered analysis
def registered(df, B: int = BOOT) -> dict:
    A = family([
        {"name": "H1", "alt": "greater", "text": "Argon, paper's setting, 32 drones: NatureSwarm minus the serial coordinator > 0",
         "d": paired(df, ARGON, "NS", "serial", "s10", 32)},
        {"name": "H2", "alt": "greater", "text": "Argon, paper's setting, 32 drones: NatureSwarm minus the pipelined coordinator > 0",
         "d": paired(df, ARGON, "NS", "pipe", "s10", 32)},
    ], B)
    F = family([{"name": name, "alt": "two-sided", "cond": c,
                 "text": f"Flash-Lite, 32 drones, {COND_LABEL[c]}: NatureSwarm minus the serial coordinator (two-sided)",
                 "d": paired(df, CHEAP, "NS", "serial", c, 32)} for name, c in F_TESTS
                if len(paired(df, CHEAP, "NS", "serial", c, 32)) or name in ("F2", "F10", "F30")], B)
    S = []
    for name, alt, text, args in (
            ("S1", "two-sided", "Argon, 32 drones: pipelined minus serial coordinator", (ARGON, "pipe", "serial", "s10", 32, "score")),
            ("S2a", "two-sided", "Argon, 32 drones, rescue speed: NatureSwarm minus serial coordinator", (ARGON, "NS", "serial", "s10", 32, "eff")),
            ("S2b", "two-sided", "Argon, 32 drones, rescue speed: NatureSwarm minus pipelined coordinator", (ARGON, "NS", "pipe", "s10", 32, "eff")),
            ("S3a", "two-sided", "Argon, 64 drones: NatureSwarm minus serial coordinator", (ARGON, "NS", "serial", "s10", 64, "score")),
            ("S3b", "two-sided", "Argon, 64 drones: NatureSwarm minus pipelined coordinator", (ARGON, "NS", "pipe", "s10", 64, "score")),
            ("S3c", "two-sided", "Argon, 64 drones: pipelined minus serial coordinator", (ARGON, "pipe", "serial", "s10", 64, "score"))):
        s64 = complete_seeds(df, ARGON, ("NS", "serial", "pipe"), "s10", 64) if args[4] == 64 else None
        u = paired(df, *args, seeds=s64)
        S.append({"name": name, "alt": alt, "text": text, "d": u, "r": one_test(u, alt, B)})
    both = [s for s in complete_seeds(df, ARGON, ("NS", "serial", "pipe"), "s10", 64)
            if s in complete_seeds(df, ARGON, ("NS", "serial", "pipe"), "s10", 32)]
    for name, a, b in (("S4a", "NS", "serial"), ("S4b", "NS", "pipe")):
        u32, u64 = paired(df, ARGON, a, b, "s10", 32, seeds=both), paired(df, ARGON, a, b, "s10", 64, seeds=both)
        u = u32.copy()
        if len(u32) and len(u64) == len(u32):
            u["value"] = (u32.value.to_numpy() + u64.value.to_numpy()) / 2
        else:
            u = u.iloc[0:0]
        S.append({"name": name, "alt": "two-sided", "d": u, "r": one_test(u, "two-sided", B),
                  "text": f"Argon, mean of 32 and 64 drones (the paper's quantity): {ARM_LABEL[a]} minus {ARM_LABEL[b]}"})
    new32, old32 = paired(df, ARGON, "NS", "serial", "s10", 32), stored_capped(32)
    u = pd.concat([new32, old32], ignore_index=True) if len(new32) and len(old32) else new32.iloc[0:0]
    S.append({"name": "S5", "alt": "two-sided", "d": u, "r": one_test(u, "two-sided", B),
              "text": "Argon, 32 drones: NatureSwarm minus serial coordinator, this check's instances together with the "
                      "eight stored instances of the same cell (seeds 4500-4503)"})
    X = crossover(df, CHEAP, 32, list(CONDS), min(B, 10000))
    leads = {t["cond"]: t["r"]["est"] for t in F if t["r"] is not None}
    return {"A": A, "F": F, "S": S, "crossover": X, "seeds64": complete_seeds(df, ARGON, ("NS", "serial", "pipe"), "s10", 64),
            "sign_kept": bool(leads) and all(v > 0 for v in leads.values()), "leads": leads}


def decision(R: dict) -> list:
    """The registered decision rule (prereg section 8), applied to the verdicts."""
    V = {t["name"]: t for t in R["A"]}
    out = []
    h1, h2 = V["H1"], V["H2"]
    if h1["r"] is None or h2["r"] is None:
        return ["Family A is not testable (fewer than two complete seeds per world): all results are descriptive."]
    e1, e2 = h1["r"]["est"], h2["r"]["est"]
    if h1["verdict"] == "supported":
        out.append(f"H1 supported ({e1:+.3f}): on fresh worlds NatureSwarm run by Argon again led Argon's serial coordinator "
                   "at the paper's setting with four calls in flight (32 drones).")
    else:
        out.append(f"H1 {h1['verdict']} ({e1:+.3f}): the lead over the serial coordinator under the four-call cap was not "
                   "re-established on these worlds with 32 drones; the paper must say so beside the 11.8-point result.")
    if h2["verdict"] == "supported":
        out.append(f"H2 supported ({e2:+.3f}): NatureSwarm also led the coordinator that issues batches as they become "
                   "ready. The timing claim may stand as worded, with the pipelined result reported beside it and its "
                   "scope stated (one frontier-model cell).")
    elif e2 > 0:
        out.append(f"H2 {h2['verdict']} with a positive estimate ({e2:+.3f}): a lead over the pipelined coordinator is not "
                   "established. The paper restates the timing claim as a property of a coordinator that answers one call "
                   "at a time and reports the pipelined result beside it.")
    else:
        out.append(f"H2 {h2['verdict']} with an estimate at or below zero ({e2:+.3f}): the lead disappears against the "
                   "pipelined coordinator. The paper restates the timing claim as a property of a coordinator that answers "
                   "one call at a time and reports the pipelined result beside it.")
    F = [t for t in R["F"] if t["r"] is not None]
    if F:
        pos = [t["name"] for t in F if t["verdict"] == "positive"]
        neg = [t["name"] for t in F if t["verdict"].startswith("negative")]
        if R["sign_kept"]:
            out.append("Flash-Lite sweep: the lead over the serial coordinator kept its sign at every condition run "
                       f"({', '.join(t['name'] for t in F)}); established at {', '.join(pos) or 'none'}.")
        else:
            out.append("Flash-Lite sweep: the lead over the serial coordinator did not keep its sign: estimate at or below "
                       f"zero at {', '.join(t['name'] for t in F if t['r']['est'] <= 0)}"
                       + (f" (negative sign established at {', '.join(neg)})" if neg else "")
                       + "; the paper reports where it vanishes (crossover below) and limits the timing claim to that range.")
    out.append("Scope: one frontier-model cell (Argon, the paper's setting; 32 drones, and 64 where the cap allowed) and a "
               "sweep with a cheaper model; one cap of four calls; two worlds; four seeds.")
    return out


# ----------------------------------------------------------------------------- report
def f3(x, sign=True):
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x:+.3f}" if sign else f"{x:.3f}"


def pf(p):
    if p is None or not np.isfinite(p):
        return "-"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def md_table(head, rows) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def tests_md(T, holm=True) -> list:
    rows = []
    for t in T:
        r = t["r"]
        if r is None:
            rows.append([t["name"], t["text"], len(t["d"]), "-", "-", "-", "-", "-", "-", "-", "-", t.get("verdict", "not testable")])
            continue
        rows.append([t["name"], t["text"], r["units"], f"{f3(r['est'])} [{f3(r['lo'])}, {f3(r['hi'])}]",
                     f"{r['pos']} / {r['neg']}", pf(r["p_a"]), pf(t.get("holm_a")) if holm else "-",
                     pf(r["p_b"]), pf(t.get("holm_b")) if holm else "-", f"[{f3(r['t_lo'])}, {f3(r['t_hi'])}]",
                     pf(r["p_flip"]), t.get("verdict", "descriptive")])
    return md_table(["test", "contrast", "instances", "estimate [95% bootstrap CI]", "positive / negative", "p(a)",
                     "Holm p(a)", "p(b)", "Holm p(b)", "95% t interval", "sign-flip p", "verdict"], rows)


def describe(df, B: int = 2000) -> list:
    rows = []
    for (model, cond, n, arm), g in df.groupby(["model", "cond", "n", "arm"]):
        u = g.rename(columns={"score": "value"})[["world", "model", "seed", "value"]]
        m, lo, hi, k = mean_ci(u, B)
        rows.append({"model": model, "cond": cond, "n": int(n), "arm": arm, "episodes": k, "score": m, "lo": lo, "hi": hi,
                     "eff": float(g.eff.mean()), "wait": float(g.wait.mean()), "calls": float(g.calls.mean()),
                     "mean_wait_s": float(g.mean_wait_s.mean()), "share_over_tick": float(g.share_over_tick.mean()),
                     "sim_call_s": float(pd.to_numeric(g.sim_call_s).mean()), "peak": int(g.peak.max()),
                     "drones_per_call": float(g.drones_per_call.mean()), "stale": float(g.orders_stale.mean()),
                     "applied": float(g.orders_applied.mean()), "list_usd": float(g.list_usd.mean()),
                     "api_usd": float(g.api_usd.mean()), "truncated": int(g.truncated.sum()),
                     "api_fail": int(g.api_fail.sum()), "unread": int(g.unread.sum()), "wall_min": float(g.wall_s.mean() / 60)})
    return rows


def ledger() -> dict:
    import nc_frontier_span_run as FSR
    p = OUT / "spend.jsonl"
    rows = FSR.ledger_rows(p) if p.exists() else []
    by = {}
    for r in rows:
        if r.get("row") == "episode":
            k = r.get("stage")
            by.setdefault(k, [0, 0.0])
            by[k][0] += 1
            by[k][1] += float(r.get("api_usd", 0.0))
    return {"total": FSR.ledger_total(p) if p.exists() else 0.0, "by_stage": by,
            "stops": [r for r in rows if r.get("row") == "stop"]}


def summary_md(R: dict, D: list, led: dict, df) -> list:
    L = ["# Round 14, experiment X-5: the timing model behind NatureSwarm's real-time lead (a small sensitivity check)", "",
         f"Registration: {PREREG}. Runner: scripts/r14_x5_run.py. Analysis: scripts/r14_x5.py (this file is written by it). "
         "Unit: world instance (world, seed); every difference is paired on the same world and seed; outcome: fraction of "
         "victims rescued.", "",
         f"Episodes analysed: {len(df)}. Argon seeds complete with 64 drones: {', '.join(map(str, R['seeds64'])) or 'none'}.",
         "", "## Decision rule applied", ""] + [f"- {x}" for x in decision(R)] + [""]
    L += ["## Family A: Gemini 4 Argon at the paper's setting, 32 drones (Holm over H1 and H2)", ""] + tests_md(R["A"]) + [""]
    L += ["## Family F: Gemini 2.5 Flash-Lite, 32 drones, NatureSwarm minus the serial coordinator (two-sided; Holm over "
          "the conditions run)", ""] + tests_md(R["F"]) + [""]
    X = R["crossover"]
    if X:
        L += ["Crossover of the lead on the axis r (call time relative to one step, relative to the paper's setting; "
              f"{X['instances']} instances, conditions {', '.join(X['conditions'])}): mean lead by condition "
              + ", ".join(f"{c} (r = {ratio(c):.2f}) {f3(v)}" for c, v in sorted(X["lead"].items(), key=lambda kv: ratio(kv[0]))) + ".", ""]
        for side in ("slower calls (r > 1)", "faster calls (r < 1)"):
            if side in X:
                s = X[side]
                where = {"none": f"none within the range run (r from {s['range'][0]:.2f} to {s['range'][1]:.2f})",
                         "at": "the lead is at or below zero at the paper's setting itself",
                         "inside": f"r = {s['r']:.2f}"}[s["kind"]]
                L.append(f"- Toward {side}: crossover {where}; bootstrap: no crossing in {s['share_none']:.0%} of "
                         f"resamples, a crossing inside the range in {s['share_inside']:.0%}; 95% interval of r "
                         f"[{s['lo']:.2f}, {s['hi']:.2f}].")
        L.append("")
    L += ["## Secondary contrasts (no correction; two-sided)", ""] + tests_md(R["S"], holm=False) + [""]
    L += ["## Cells (descriptive)", ""]
    L += md_table(["model", "condition", "drones", "design", "episodes", "rescued [95% CI]", "rescue speed", "waiting share",
                   "calls", "simulated s per call", "queue wait s", "calls waiting over a step", "peak calls in service",
                   "drones per call", "orders applied / stale", "US$ per episode", "cut off", "failed at API",
                   "unreadable orders", "wall min"],
                  [[MODEL_LABEL[r["model"]], COND_LABEL[r["cond"]], r["n"], ARM_LABEL[r["arm"]], r["episodes"],
                    f"{f3(r['score'], False)} [{f3(r['lo'], False)}, {f3(r['hi'], False)}]", f3(r["eff"], False),
                    f3(r["wait"], False), f"{r['calls']:.0f}", f"{r['sim_call_s']:.1f}", f"{r['mean_wait_s']:.1f}",
                    f"{r['share_over_tick']:.2f}", r["peak"],
                    f"{r['drones_per_call']:.1f}" if np.isfinite(r["drones_per_call"]) else "-",
                    f"{r['applied']:.0f} / {r['stale']:.0f}" if r["arm"] != "NS" else "-", f"{r['list_usd']:.3f}",
                    r["truncated"], r["api_fail"], r["unread"], f"{r['wall_min']:.1f}"]
                   for r in sorted(D, key=lambda r: (r["model"], ratio(r["cond"]), r["n"], r["arm"]))]) + [""]
    L += ["## Spend", "", f"US${led['total']:.2f} of the US${CAP:.0f} cap (uncached calls at list price; "
          "experiments/r14/x5/spend.jsonl). By stage: "
          + "; ".join(f"{k} {v[0]} episodes US${v[1]:.2f}" for k, v in sorted(led["by_stage"].items(), key=lambda kv: str(kv[0]))) + "."]
    L += [f"The block rule did not start block {r['block']}: ledger US${r['ledger_usd']:.2f} + 1.25 x US${r['projected_usd']:.2f} "
          "would pass US$68.50." for r in led["stops"]] + [""]
    return L


def _clean(o):
    if isinstance(o, pd.DataFrame):
        return o.to_dict("records")
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def analyze(B: int = BOOT, write: bool = False, df=None) -> dict:
    df = load() if df is None else df
    R = registered(df, B)
    D = describe(df)
    led = ledger()
    md = summary_md(R, D, led, df)
    if write:
        (OUT / "results.json").write_text(json.dumps(_clean({"registered": R, "decision": decision(R), "cells": D,
                                                              "ledger": led}), indent=1))
        (OUT / "summary.md").write_text("\n".join(md) + "\n")
    return {"R": R, "md": md}


# ----------------------------------------------------------------------------- planted data
def planted(B: int = 2000) -> dict:
    """Planted cells: Argon serial 0.80 + noise, NatureSwarm = serial + 0.12, pipelined = NatureSwarm (no lead);
    Flash-Lite lead +0.05, +0.05, +0.08, +0.04 at r = 1/3, 1/2, 1, 2 and -0.10 at r = 5 (a crossover between 2 and 5)."""
    rng = np.random.default_rng(0)
    rows = []

    def add(model, arm, cond, n, w, s, x):
        rows.append({"model": model, "arm": arm, "cond": cond, "world": w, "n": n, "seed": s, "stage": "planted",
                     "score": x, "eff": x / 2, "wait": 0.3, "calls": 10, "prompt": 1, "out": 1, "truncated": 0,
                     "api_fail": 0, "cached": 0, "list_usd": 0.0, "api_usd": 0.0, "mean_wait_s": 0.0,
                     "share_over_tick": 0.0, "peak": 1, "sim_call_s": 1.0, "orders_applied": 0, "orders_stale": 0,
                     "drones_per_call": 1.0, "unread": 0, "wall_s": 1.0})
    lead = {"s30": 0.05, "s10x0.5": 0.05, "s10": 0.08, "s10x2": 0.04, "s2": -0.10}
    for w in WORLDS:
        for s in SEEDS:
            for n in (32, 64):
                a = 0.80 + rng.normal(0, 0.02)
                ns = a + 0.12 + rng.normal(0, 0.02)
                add(ARGON, "serial", "s10", n, w, s, a)
                add(ARGON, "NS", "s10", n, w, s, ns)
                add(ARGON, "pipe", "s10", n, w, s, ns + rng.normal(0, 0.02))
            for c, d in lead.items():
                a = 0.70 + rng.normal(0, 0.02)
                add(CHEAP, "serial", c, 32, w, s, a)
                add(CHEAP, "NS", c, 32, w, s, a + d + rng.normal(0, 0.02))
    df = pd.DataFrame(rows)
    R = registered(df, B)
    out = {t["name"]: (round(t["r"]["est"], 4), t["verdict"]) for t in R["A"] + R["F"]}
    out["crossover"] = R["crossover"]["slower calls (r > 1)"]
    out["sign_kept"] = R["sign_kept"]
    out["decision"] = decision(R)
    summary_md(R, describe(df, 200), {"total": 0.0, "by_stage": {}, "stops": []}, df)      # the report renders
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["analyze", "planted"])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--boot", type=int, default=BOOT)
    a = ap.parse_args()
    if a.cmd == "planted":
        print(json.dumps(_clean(planted()), indent=1))
        return
    print("\n".join(analyze(a.boot, a.write)["md"]))


if __name__ == "__main__":
    main()
