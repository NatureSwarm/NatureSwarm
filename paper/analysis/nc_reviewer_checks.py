#!/usr/bin/env python3
"""Analysis of the two reviewer checks (registrations/prereg_reviewer_checks.md; runner scripts/nc_reviewer_checks_run.py).

Check A: D(N) = Gemini 3.6 Flash's raw-report coordinator (stored, experiments/nc/span_theory/span) minus its own best
local design (per cell the better of its threshold drones and its neighbour-only Mosaic; experiments/nc/reviewer_checks/
span), the mean of the two worlds' means over seeds, with 8 and 128 drones; at 128 drones against the lead design alone
where the other design did not run (an upper bound on D against the best). Tests with the span study's statistics
(scripts/nc_span.py test: cluster bootstrap over world instances and the t test with world fixed effects).

Check B: the greedy planner's loss under each failure (baseline minus failure, same world instance), against the
stored losses of the inexpensive coordinator and of Mosaic in the same cells; descriptive verdict: a loss of more than
4 points.

Appends "## Reviewer checks: Gemini 3.6 Flash's own comparator and the planner under failures (pre-registered)" at the
end of experiments/RESULTS_NC.md (re-read just before; append mode; --replace-own replaces this script's own section
only while it is the last one).

  python3 scripts/nc_reviewer_checks.py [--boot 10000] [--print] [--no-md] [--replace-own]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_reviewer_checks_run as R  # noqa: E402
import nc_span as NS  # noqa: E402

HEAD = "## Reviewer checks: Gemini 3.6 Flash's own comparator and the planner under failures (pre-registered)"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
BOOT = 10000
THRESHOLD = 0.04                                   # check B: a loss of more than 4 points
CHEAP = ("gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b")
REAL_MODELS = ("gemini-2.5-flash-lite", "gemini-3.1-flash-lite")          # the realistic study's primary models
REAL_SECONDARY = ("or/openai/gpt-oss-20b",)
NATURE = ("bee", "roost-v1", "threshold2-v2")       # check A's comparator designs (span study)
DLAB = {R.THR: "threshold drones", R.CON: "neighbour-only Mosaic", "best": "own best local design",
        "lead": "lead design", "cheap-best": "check A's comparator (cheap models' best)"}
FLAB = {"rescue-basefail": "base silent (ticks 15-44)", "rescue-blackout": "radios reach 3 cells",
        "rescue-misinfo": "false reports", "realistic": "slow, lossy links (mesh radio)"}


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def pfmt(p):
    if p is None or not np.isfinite(p):
        return "-"
    return f"{p:.2g}" if p >= 1e-4 else "<1e-4"


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"] + \
           ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def score_of(p: Path):
    return float(json.loads(p.read_text())["result"]["score"]) if p.exists() else None


# ----------------------------------------------------------------------------- check A
def coord_scores(n: int) -> dict:
    out = {}
    for w in R.WORLDS:
        for s in R.SEEDS:
            v = score_of(R.THEORY_SPAN / "rescue" / R.MODEL.replace("/", "_") / f"{w}-{n}" / R.COORD / f"s{s}.json")
            if v is not None:
                out[(w, s)] = v
    return out


def cheap_best(n: int) -> dict:
    """Check A's comparator: per (world, seed) the highest of bee, Mosaic and threshold2, each averaged over the three
    cheap models (stored span study)."""
    per = {}
    for d in NATURE:
        for w in R.WORLDS:
            for s in R.SEEDS:
                v = [score_of(ROOT / "experiments/nc/span/rescue" / m.replace("/", "_") / f"{w}-{n}" / d / f"s{s}.json")
                     for m in CHEAP]
                if all(x is not None for x in v):
                    per.setdefault(d, {})[(w, s)] = float(np.mean(v))
    keys = set.intersection(*[set(v) for v in per.values()]) if len(per) == len(NATURE) else set()
    return {k: max(per[d][k] for d in NATURE) for k in keys}


def a_lead() -> str:
    rows = [r for r in R.ledger_rows() if r.get("row") == "budget" and r.get("stage") == "a128"]
    return rows[-1]["lead"] if rows else R.lead_design()


def comparator(n: int, comp: str, base: Path = None) -> dict:
    thr, con = R.episode_scores(R.THR, n, base), R.episode_scores(R.CON, n, base)
    if comp == R.THR:
        return thr
    if comp == R.CON:
        return con
    if comp == "best":
        return {k: max(thr[k], con[k]) for k in thr if k in con}
    if comp == "lead":
        return thr if a_lead() == R.THR else con
    if comp == "cheap-best":
        return cheap_best(n)
    raise ValueError(comp)


def a_cells(n: int, comp: str, base: Path = None) -> pd.DataFrame:
    co, ref = coord_scores(n), comparator(n, comp, base)
    rows = [{"world": w, "seed": s, "model": "x", "value": co[(w, s)] - ref[(w, s)]} for (w, s) in sorted(co)
            if (w, s) in ref]
    return pd.DataFrame(rows, columns=["world", "seed", "model", "value"])


def d_stat(c: pd.DataFrame) -> float:
    """The breakpoint table's D: mean over worlds of the mean over seeds."""
    if not len(c):
        return float("nan")
    return float(c.groupby("world").value.mean().mean())


def testable(c: pd.DataFrame) -> bool:
    return len(c) > 0 and all(c[c.world == w].seed.nunique() >= 2 for w in R.WORLDS)


def a_test(c: pd.DataFrame, B: int) -> dict:
    """One-sided tests both ways (span study's statistics); verdict by the registered rule."""
    out = {"D": d_stat(c), "cells": len(c), "by_world": {w: float(c[c.world == w].value.mean())
                                                          for w in R.WORLDS if (c.world == w).any()}}
    if not testable(c):
        out["verdict"] = "not tested (fewer than 2 world instances per world)"
        return out
    g, l = NS.test(c, "greater", B), NS.test(c, "less", B)
    out.update(g=g, l=l)
    if g["p_a"] < 0.05 and np.isfinite(g["p_b"]) and g["p_b"] < 0.05 and g["est"] > 0:
        out["verdict"] = "ahead (supported)"
    elif l["p_a"] < 0.05 and np.isfinite(l["p_b"]) and l["p_b"] < 0.05 and l["est"] < 0:
        out["verdict"] = "behind (supported)"
    elif g["p_a"] < 0.05 and g["est"] > 0:
        out["verdict"] = "ahead (bootstrap only)"
    elif l["p_a"] < 0.05 and l["est"] < 0:
        out["verdict"] = "behind (bootstrap only)"
    else:
        out["verdict"] = "not resolved"
    return out


def descriptive_direction(c: pd.DataFrame) -> str:
    bw = [c[c.world == w].value.mean() for w in R.WORLDS if (c.world == w).any()]
    if not bw:
        return "-"
    if all(v > 0 for v in bw):
        return "ahead in every world (descriptive)"
    if all(v < 0 for v in bw):
        return "behind in every world (descriptive)"
    return "mixed across worlds (descriptive)"


def a_mech(n: int, design: str) -> dict:
    """Calls, tokens, truncation, parse failures and spend per episode of Gemini 3.6 Flash's episodes."""
    rows = []
    for w in R.WORLDS:
        for s in R.SEEDS:
            p = R.a_path(("rescue", w, n, design, R.MODEL, s))
            if not p.exists():
                continue
            r = json.loads(p.read_text())
            C = r["calls"]
            rows.append({"calls": len(C), "prompt": np.mean([c[3] for c in C]) if C else np.nan,
                         "out": np.mean([c[4] for c in C]) if C else np.nan,
                         "trunc": sum(1 for c in C if c[5] in ("MAX_TOKENS", "length")) / max(1, len(C)),
                         "parse": r["llm"]["parse_failures"] / max(1, r["llm"]["calls"]),
                         "api": (r.get("api") or {}).get("cost_usd", 0.0), "wall": r.get("wall_s")})
    if not rows:
        return {}
    D = pd.DataFrame(rows)
    return {"episodes": len(D), **{k: float(D[k].mean()) for k in D.columns}}


def a_md(B: int) -> tuple:
    lead = a_lead()
    L = ["### Check A: the coordinator against Gemini 3.6 Flash's own local designs", ""]
    sc = []
    for n in R.A_SIZES:
        for lab, sco in (("coordinator", coord_scores(n)), (DLAB[R.THR], R.episode_scores(R.THR, n)),
                         (DLAB[R.CON], R.episode_scores(R.CON, n))):
            row = [lab, n]
            for w in R.WORLDS:
                row.append(" / ".join(f3(sco.get((w, s))) for s in R.SEEDS))
            vals = [np.mean([sco[(w, s)] for s in R.SEEDS if (w, s) in sco]) for w in R.WORLDS
                    if any((w, s) in sco for s in R.SEEDS)]
            row.append(f3(float(np.mean(vals))) if len(vals) == len(R.WORLDS) else "-")
            sc.append(row)
    L += ["Fraction rescued per episode (seeds 0 / 1 / 2; '-' not run) and the mean of the two worlds' means. Every "
          "design run by Gemini 3.6 Flash; the coordinator's episodes are the stored ones of the span-law test.", ""]
    L += md_table(["design", "drones", "simple world", "complex world", "mean"], sc) + [""]
    res, rows = {}, []
    specs = [(8, "best"), (128, "best"), (128, "lead"), (8, R.THR), (8, R.CON), (128, R.THR), (128, R.CON),
             (8, "cheap-best"), (128, "cheap-best")]
    for n, comp in specs:
        c = a_cells(n, comp)
        if not len(c):
            rows.append([f"D({n}) vs {DLAB[comp] if comp != 'lead' else 'lead design (' + DLAB[lead] + ')'}", 0]
                        + ["-"] * 7)
            continue
        t = a_test(c, B)
        res[(n, comp)] = t
        g = t.get("g")
        lab = DLAB[comp] if comp != "lead" else f"lead design ({DLAB[lead]})"
        bw = "; ".join(f"{w} {s3(v)}" for w, v in t["by_world"].items())
        rows.append([f"D({n}) vs {lab}", t["cells"], s3(t["D"]) + (f" [{s3(g['lo'])}, {s3(g['hi'])}]" if g else ""),
                     bw, pfmt(g["p_a"]) if g else "-",
                     (f"{s3(g['lmm'])} ({g['se']:.3f}), {g['df']}" + (" OLS" if g.get("ols") else "")) if g else "-",
                     pfmt(g["p_b"]) if g else "-", pfmt(t["l"]["p_a"]) + " / " + pfmt(t["l"]["p_b"]) if g else "-",
                     t["verdict"] if g else descriptive_direction(c)])
    L += ["D(N): coordinator minus comparator per world instance, the mean of the two worlds' means over the seeds run, "
          "with the 95% cluster-bootstrap interval (seeds resampled within world type, 10,000 resamples). p(a): "
          "one-sided bootstrap p for D > 0; t model: estimate (SE), degrees of freedom (world instances minus world "
          "types; OLS with a sum-coded world effect, as the span study when each instance has one value); p(b): its "
          "one-sided p for D > 0; 'less': the same two p values for D < 0. Verdict by the registered rule; with fewer "
          "than two seeds in a world no test is possible and the direction is descriptive. The lead design is the "
          f"one run first at 128 drones ({DLAB[lead]}); D against it bounds D against the best local design from "
          "above.", ""]
    L += md_table(["comparison", "world instances", "D [95% CI]", "by world", "p(a)", "t model (SE), df", "p(b)",
                   "less: p(a) / p(b)", "verdict"], rows) + [""]
    mech = []
    for n in R.A_SIZES:
        for d in R.A_DESIGNS:
            m = a_mech(n, d)
            if m:
                mech.append([DLAB[d], n, m["episodes"], f"{m['calls']:.0f}", f"{m['prompt']:.0f}", f"{m['out']:.0f}",
                             f"{m['trunc']:.3f}", f"{m['parse']:.3f}", f"{m['api']:.3f}", f"{m['wall']:.0f}"])
    L += ["Gemini 3.6 Flash's drones: per episode means of calls, prompt tokens and output tokens (visible and "
          "reasoning) per call, share of calls cut off by the reply budget, share of decisions not readable, live API "
          "spend (US$) and wall time (s).", ""]
    L += md_table(["design", "drones", "episodes", "calls", "prompt / call", "output / call", "cut off", "unreadable",
                   "US$ per episode", "wall s"], mech) + [""]
    return L, res


# ----------------------------------------------------------------------------- check B
def mdir(m: str) -> str:
    return m.replace("/", "_")


def b_planner() -> dict:
    """{(condition, mission, seed): fraction rescued} of the planner's episodes."""
    return {j: score_of(R.b_path(j)) for j in R.b_jobs() if R.b_path(j).exists()}


def stored_std(design: str, mission: str, seed: int, model: str):
    """Stored standard-mission episodes: the coordinator in experiments/nc/rescue_robust (seeds 0-4) and
    experiments/nc/design_confirm (seed 5); Mosaic (roost-v1) in experiments/nc/design_confirm (seeds 3-5)."""
    if design == "hierarchy" and seed <= 4:
        p = ROOT / "experiments/nc/rescue_robust" / mdir(model) / mission / design / f"s{seed}.json"
    else:
        p = ROOT / "experiments/nc/design_confirm/rescue" / mdir(model) / mission / design / f"s{seed}.json"
    return score_of(p)


def stored_real(design: str, cond: str, mission: str, seed: int, model: str):
    return score_of(ROOT / "experiments/nc/realistic" / cond / mdir(model) / mission / design / f"s{seed}.json")


def argon_std(mission: str, seed: int):
    return score_of(R.IL.E_OUT / "e2" / mdir(R.IL.ARGON) / mission / "hierarchy" / f"s{seed}.json")


def argon_real(cond: str, mission: str, seed: int):
    return score_of(R.IL.E_OUT / "e3" / cond / mdir(R.IL.ARGON) / mission / "hierarchy" / f"s{seed}.json")


def loss_cells(fail: str, who: str, seeds, models=CHEAP) -> pd.DataFrame:
    """Per cell: loss = baseline minus failure, same world instance (and model). who: planner, hierarchy, roost-v1,
    argon. Standard missions: cells (seed[, model]); fail 'realistic': cells (mission, seed[, model]), ideal minus
    realistic."""
    P = b_planner()
    rows = []
    if fail != "realistic":
        for s in seeds:
            if who == "planner":
                a, b = P.get(("standard", R.B_BASE, s)), P.get(("standard", fail, s))
                if a is not None and b is not None:
                    rows.append({"cluster": s, "seed": s, "model": "planner", "value": a - b})
            elif who == "argon":
                a, b = argon_std(R.B_BASE, s), argon_std(fail, s)
                if a is not None and b is not None:
                    rows.append({"cluster": s, "seed": s, "model": "argon", "value": a - b})
            else:
                for m in models:
                    a, b = stored_std(who, R.B_BASE, s, m), stored_std(who, fail, s, m)
                    if a is not None and b is not None:
                        rows.append({"cluster": s, "seed": s, "model": m, "value": a - b})
    else:
        for mi in R.B_REAL:
            for s in seeds:
                if who == "planner":
                    a, b = P.get(("ideal", mi, s)), P.get(("realistic", mi, s))
                    if a is not None and b is not None:
                        rows.append({"cluster": mi, "seed": s, "model": "planner", "value": a - b})
                elif who == "argon":
                    a, b = argon_real("ideal", mi, s), argon_real("realistic", mi, s)
                    if a is not None and b is not None:
                        rows.append({"cluster": mi, "seed": s, "model": "argon", "value": a - b})
                else:
                    for m in models:
                        a, b = stored_real(who, "ideal", mi, s, m), stored_real(who, "realistic", mi, s, m)
                        if a is not None and b is not None:
                            rows.append({"cluster": mi, "seed": s, "model": m, "value": a - b})
    return pd.DataFrame(rows, columns=["cluster", "seed", "model", "value"])


def per_cell(c: pd.DataFrame) -> pd.Series:
    """Mean over models per cell (cluster, seed)."""
    return c.groupby(["cluster", "seed"]).value.mean()


def boot_ci(v: pd.Series, B: int, seed: int = 0) -> tuple:
    """Mean of per-cell values and its 95% percentile interval over B resamples of the clusters (seeds in the standard
    missions; missions, with their seeds, in the realistic layer)."""
    if not len(v):
        return float("nan"), float("nan"), float("nan")
    cl = sorted(set(v.index.get_level_values(0)))
    groups = {k: v.xs(k, level=0).to_numpy(float) for k in cl}
    rng = np.random.default_rng(seed)
    bs = np.empty(B)
    for b in range(B):
        draw = rng.choice(len(cl), len(cl))
        bs[b] = np.concatenate([groups[cl[i]] for i in draw]).mean()
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def diff_cells(a: pd.Series, b: pd.Series) -> pd.Series:
    k = a.index.intersection(b.index)
    return (a.loc[k] - b.loc[k]).sort_index()


def b_md(B: int) -> tuple:
    out = {}
    L = ["### Check B: the greedy planner under the failures that define a fragile centre", ""]
    rows, crow = [], []
    std_seeds = (0, 1, 2, 3, 4)
    for fail in R.B_FAIL + ("realistic",):
        seeds = std_seeds if fail != "realistic" else R.B_REAL_SEEDS
        pl = per_cell(loss_cells(fail, "planner", seeds))
        co = per_cell(loss_cells(fail, "hierarchy", seeds, CHEAP if fail != "realistic" else REAL_MODELS))
        mo = per_cell(loss_cells(fail, "roost-v1", (3, 4, 5) if fail != "realistic" else seeds,
                                 CHEAP if fail != "realistic" else REAL_MODELS))
        m, lo, hi = boot_ci(pl, B)
        verdict = ("loses more than 4 points" if m > THRESHOLD else "loses 4 points or less") if np.isfinite(m) else "-"
        cm, clo, chi = boot_ci(co, B)
        dm = boot_ci(diff_cells(pl, co), B)
        out[fail] = {"planner": (m, lo, hi), "coordinator": (cm, clo, chi), "planner_minus_coord": dm,
                     "cells": len(pl), "verdict": verdict}
        if fail != "realistic":
            pl35 = per_cell(loss_cells(fail, "planner", (3, 4, 5)))
            co35 = per_cell(loss_cells(fail, "hierarchy", (3, 4, 5)))
            mm = boot_ci(mo, B)
            pm = boot_ci(diff_cells(pl35, mo), B)
            out[fail].update(mosaic=mm, planner_minus_mosaic=pm, planner35=boot_ci(pl35, B),
                             coord35=boot_ci(co35, B))
            ar = per_cell(loss_cells(fail, "argon", std_seeds))
        else:
            mm = boot_ci(mo, B)
            pm = boot_ci(diff_cells(pl, mo), B)
            out[fail].update(mosaic=mm, planner_minus_mosaic=pm)
            ar = per_cell(loss_cells(fail, "argon", seeds))
        out[fail]["argon"] = boot_ci(ar, B) if len(ar) else (np.nan, np.nan, np.nan)
        out[fail]["argon_cells"] = len(ar)

        def civ(t):
            return f"{s3(t[0])} [{s3(t[1])}, {s3(t[2])}]" if np.isfinite(t[0]) else "-"
        rows.append([FLAB[fail], len(pl), civ((m, lo, hi)), verdict, civ(out[fail]["coordinator"]),
                     civ(out[fail]["planner_minus_coord"]), civ(out[fail]["mosaic"]),
                     civ(out[fail]["planner_minus_mosaic"]),
                     civ(out[fail]["argon"]) + (f" ({out[fail]['argon_cells']} cells)" if len(ar) else "")])
    L += ["Loss = baseline minus failure in the same world instance (fraction rescued; 0.04 = 4 points). Base silent, "
          "radios 3 cells, false reports: rescue-clustered minus the failure mission, 8 drones; the planner's loss and "
          "the coordinator's over seeds 0-4 (the robustness study's cells; the coordinator averaged over Gemini 2.5 "
          "Flash-Lite, Gemini 3.1 Flash-Lite and gpt-oss 20B); Mosaic (roost-v1) over seeds 3-5 (design-confirmation "
          "cells, the same three models), and the planner minus Mosaic on those seeds. Slow, lossy links: idealized "
          "minus realistic, rt-clustered-32/64 and rt-wildfire-32/64, seeds 0-2 (12 cells; the coordinator and Mosaic "
          "averaged over the two Gemini Flash-Lite models where they ran, as in the realistic-constraint study); the "
          "planner has no model call, so under the realistic condition it meets only the mesh radio. Intervals: 95% "
          "percentile intervals over 10,000 resamples of seeds (standard missions) or missions with their seeds "
          "(realistic layer). Verdict: the registered descriptive threshold (a mean loss of more than 4 points). "
          "Context: the Gemini 4 Argon coordinator of the capable-centre study where it ran (base failure, seeds 0-4; "
          "realistic layer, 12 cells).", ""]
    L += md_table(["failure", "cells", "planner's loss [95% CI]", "verdict", "coordinator's loss", "planner minus "
                   "coordinator", "Mosaic's loss (seeds 3-5)", "planner minus Mosaic", "Argon coordinator's loss"],
                  rows) + [""]
    # scores and manipulation checks
    P = b_planner()
    srow = []
    for cond, mi in [("standard", R.B_BASE)] + [("standard", f) for f in R.B_FAIL] + \
                    [(c, m) for c in R.B_CONDS for m in R.B_REAL]:
        seeds = R.B_SEEDS if cond == "standard" else R.B_REAL_SEEDS
        v = [P.get((cond, mi, s)) for s in seeds]
        srow.append([cond, mi, " / ".join(f3(x) for x in v), f3(float(np.mean([x for x in v if x is not None])))
                     if any(x is not None for x in v) else "-"])
    L += ["The planner's fraction rescued per seed and its mean.", ""]
    L += md_table(["condition", "mission", "per seed", "mean"], srow) + [""]
    L += manip_md()
    sec = []
    for fail in R.B_FAIL:
        o = out[fail]

        def civ(t):
            return f"{s3(t[0])} [{s3(t[1])}, {s3(t[2])}]" if np.isfinite(t[0]) else "-"
        sec.append([FLAB[fail], civ(o["planner35"]), civ(o["coord35"]), civ(o["mosaic"])])
        allp = per_cell(loss_cells(fail, "planner", R.B_SEEDS))
        o["planner_all"] = boot_ci(allp, B)
    L += ["Secondary: the three designs on the same seeds 3-5 (loss; the coordinator's seed 5 from the design-"
          "confirmation cells).", ""]
    L += md_table(["failure", "planner", "coordinator", "Mosaic"], sec) + [""]
    gs = []
    for fail in ("realistic",):
        for m in REAL_SECONDARY:
            co = per_cell(loss_cells(fail, "hierarchy", R.B_REAL_SEEDS, (m,)))
            mo = per_cell(loss_cells(fail, "roost-v1", R.B_REAL_SEEDS, (m,)))
            gs.append([FLAB[fail], "gpt-oss 20B", len(co), f"{s3(boot_ci(co, B)[0])}", f"{s3(boot_ci(mo, B)[0])}"])
    L += ["Secondary replication (realistic-constraint study): gpt-oss 20B's coordinator and Mosaic.", ""]
    L += md_table(["failure", "model", "cells", "coordinator's loss", "Mosaic's loss"], gs) + [""]
    return L, out


def manip_md() -> list:
    rows = []
    for j in R.b_jobs():
        p = R.b_path(j)
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        res, cn = r["result"], r["result"]["counts"]
        cond, mi, s = j
        rows.append({"cond": cond, "mission": mi, "orders_down": sum(1 for c in res["choices"] if 15 <= c[0] < 45),
                     "link": cn.get("link_ticks", 0) / max(1, cn.get("alive_ticks", 1)),
                     "phantom": cn.get("phantom_assign", 0), "phantom_healthy": cn.get("phantom_assign_healthy", 0),
                     "plans": cn.get("coord_calls", 0), "calls": r["llm"]["calls"],
                     "wait": (res.get("realtime") or {}).get("wait_share", np.nan),
                     "stale": (res.get("realtime") or {}).get("orders_stale", np.nan)})
    if not rows:
        return []
    D = pd.DataFrame(rows).groupby(["cond", "mission"]).mean(numeric_only=True).reset_index()
    out = [[r.cond, r.mission, f"{r.plans:.1f}", f"{r.orders_down:.1f}", f"{r.link:.3f}", f"{r.phantom:.1f}",
            f"{r.phantom_healthy:.1f}", f3(r.wait), f"{r.stale:.1f}" if np.isfinite(r.stale) else "-", f"{r.calls:.0f}"]
           for r in D.itertuples()]
    return (["Manipulation checks (means per episode): planning epochs; orders given during ticks 15-44; share of "
             "drone-ticks linked to the base; orders to phantom sites (all drones / healthy drones); waiting share and "
             "stale orders in the realistic layer; model calls (must be 0).", ""]
            + md_table(["condition", "mission", "plans", "orders in ticks 15-44", "linked share", "phantom orders",
                        "to healthy drones", "waiting share", "stale orders", "model calls"], out) + [""])


# ----------------------------------------------------------------------------- spend and writing
def spend_md() -> list:
    rows = R.ledger_rows()
    probe = sum(float(r.get("api_usd", 0.0)) for r in rows if r.get("row") == "probe")
    eps = [r for r in rows if r.get("row") == "episode"]
    by = {}
    for r in eps:
        k = (r["design"], int(r["n"]))
        b = by.setdefault(k, [0, 0.0])
        b[0] += 1
        b[1] += float(r["api_usd"])
    L = ["### Spend", ""]
    L += md_table(["design", "drones", "episodes", "API spend (US$)"],
                  [[DLAB.get(d, d), n, k, f"{s:.3f}"] for (d, n), (k, s) in sorted(by.items())]) + [""]
    fails = [r for r in rows if r.get("row") == "failed"]
    L += [f"Probe calls: US${probe:.3f}. Ledger total (probe calls and every runner process's client spend, failed "
          f"attempts included): US${R.ledger_total():.3f} of the US${R.HARD_CAP:.0f} cap. Failed attempts: "
          f"{len(fails)}. Check B made no model call.", ""]
    return L


def build(B: int) -> tuple:
    la, ra = a_md(B)
    lb, rb = b_md(B)
    L = [HEAD, "", "Pre-registration: paper_nc/notes/prereg_reviewer_checks.md (registration commit and amendments "
                   "there). Runner scripts/nc_reviewer_checks_run.py, planner module rescueenv/planner_std.py, this "
                   "analysis scripts/nc_reviewer_checks.py; episodes in experiments/nc/reviewer_checks.", ""]
    return L + la + lb + spend_md(), ra, rb


def write(L: list, replace_own: bool = False):
    text = RESULTS.read_text()
    body = "\n".join(L).rstrip() + "\n"
    if HEAD in text:
        i = text.index(HEAD)
        if not replace_own or "\n## " in text[i + len(HEAD):]:
            raise SystemExit("the section exists (and is not the last one, or --replace-own was not given)")
        RESULTS.write_text(text[:i] + body)
        return
    with open(RESULTS, "a") as fh:
        fh.write(("\n" if not text.endswith("\n\n") else "") + body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--replace-own", action="store_true")
    a = ap.parse_args()
    L, ra, rb = build(a.boot)
    if a.print or a.no_md:
        print("\n".join(L))
    if not a.no_md and not a.print:
        write(L, a.replace_own)
        print("appended", HEAD)


if __name__ == "__main__":
    main()
