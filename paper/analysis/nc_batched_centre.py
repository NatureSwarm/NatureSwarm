#!/usr/bin/env python3
"""Analysis of the batched-coordinator study (registrations/prereg_batched_centre.md).

centre-batched (experiments/nc/batched_centre/span): the span study's raw-report coordinator called once per batch of at
most 8 idle drones at each decision tick, three cheap models, both span worlds, 32 and 128 drones, seeds 0-2; against
the stored single-call coordinator (hierarchy) and the best decentralized design (per cell the highest of bee, Mosaic
roost-v1 and threshold2-v2 with the same model) of the span study (experiments/nc/span), loaded as the planner-tool and
competent-centre analyses load them (scripts/nc_centre.py load, add_best). Primary E1-E3 (Holm within each method) with
the span study's statistics (scripts/nc_span.py: cells, test, mean_ci, holm); the order-fate measures (no valid order,
duplicate and stale site assignments, order quality) as scripts/nc_span.py load() defines them.

Appends "## A batched coordinator: one call per batch of eight idle drones (pre-registered)" at the end of
experiments/RESULTS_NC.md (re-read just before; append mode; --replace-own replaces this script's own section only while
it is the last one).

  python3 scripts/nc_batched_centre.py [--boot 10000] [--no-md] [--print]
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

import nc_batched_centre_run as R  # noqa: E402
import nc_centre as NCA  # noqa: E402
import nc_span as NS  # noqa: E402

HEAD = "## A batched coordinator: one call per batch of eight idle drones (pre-registered)"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
BAT, RAW = R.DESIGN, R.SINGLE
NATURE = list(NCA.NATURE)                       # bee, Mosaic (roost-v1), threshold2-v2
CHEAP = list(NCA.CHEAP)
SIZES = list(R.SIZES)                           # 32, 128
WORLDS = ["simple", "complex"]
MARGIN = 0.03                                   # E3 non-inferiority margin, fixed in the pre-registration
TRUNC = ("MAX_TOKENS", "length")
MLAB = dict(NCA.MLAB)
DLAB = {BAT: "batched coordinator", RAW: "single-call coordinator", "best": "best decentralized design"}
f3, s3, pfmt, md_table = NCA.f3, NCA.s3, NCA.pfmt, NCA.md_table
civ, verdict, for_against = NCA.civ, NCA.verdict, NCA.for_against


def sources() -> tuple:
    """Built at call time (the planner-tool study's amendment A1: a default bound at import kept a replaced list from
    reaching the loader)."""
    return (("span", R.STORED), ("batched", R.SPAN_OUT))


# ----------------------------------------------------------------------------- data
def load(srcs=None) -> tuple:
    """(al: one row per episode, the stored span designs of the cheap models and the batched coordinator, with the
    best decentralized design added per cell; cl: one row per coordinator call)."""
    srcs = sources() if srcs is None else srcs
    al, cl = NCA.load(srcs)
    if len(al) and "src" in al:
        al = al[(al.src != "batched") | (al.design == BAT)].copy()
    if len(cl) and "src" in cl:
        cl = cl[(cl.src != "batched") | (cl.design == BAT)].copy()
    return al, cl


def episode_mech(r: dict) -> dict:
    """The order-fate and cost measures of one coordinator episode (single-call or batched), as scripts/nc_span.py
    load() defines them: drones ordered (idle drones in the coordinator's calls), no valid order (missing or out of
    range), duplicate (a site assignment where the site already had as many drones working at or flying to it as its
    waiting victims can use, in truth; a[5] >= a[6] > 0) and stale (a site assignment where no victim waited any more;
    a[6] == 0) as shares of the drones ordered, order quality = 1 - those three shares; the share of site and search
    orders that stay in the drone's own district; calls, tokens (output includes reasoning) and list price."""
    res = r["result"]
    sp = res.get("span") or {}
    log = sp.get("calls", [])
    A = [a for a in sp.get("assign", []) if a[2] >= 0]
    coord = [c for c in (r.get("calls") or []) if c[2] < 0]
    ordered = sum(c[2] for c in log)
    missing = sum(c[5] for c in log)
    dup = sum(1 for a in A if a[3] == "site" and a[5] >= a[6] > 0)
    stale = sum(1 for a in A if a[3] == "site" and a[6] == 0)
    go = [a for a in A if len(a) > 8 and a[3] in ("site", "search")]
    pin, pout = sum(c[3] for c in coord), sum(c[4] for c in coord)
    ticks = len({c[0] for c in log})
    nc = max(1, len(coord))
    return {"world": r["world"], "n": int(r["n"]), "design": r["design"], "model": r["model"], "seed": int(r["seed"]),
            "score": float(res["score"]), "calls": len(coord), "ticks": ticks, "calls_tick": len(coord) / max(1, ticks),
            "orders": ordered, "orders_call": ordered / nc, "in_call": pin / nc, "out_call": pout / nc,
            "in_ep": pin, "out_ep": pout, "trunc": float(np.mean([c[5] in TRUNC for c in coord])) if coord else np.nan,
            "missing": missing / max(1, ordered), "dup": dup / max(1, ordered), "stale": stale / max(1, ordered),
            "quality": (ordered - missing - dup - stale) / max(1, ordered),
            "inside": float(np.mean([a[8] == a[7] for a in go])) if go else np.nan,
            "list_usd": R.list_cost(r["model"], pin, pout), "api_usd": float((r.get("api") or {}).get("cost_usd", 0.0))}


def mech(dirs=None) -> pd.DataFrame:
    """One row per coordinator episode of the registered cells: the stored single-call coordinator and the batched one."""
    dirs = dirs if dirs is not None else ((R.STORED, RAW), (R.SPAN_OUT, BAT))
    out = []
    for base, d in dirs:
        for m in CHEAP:
            for w in WORLDS:
                for n in SIZES:
                    for f in sorted((base / "rescue" / m.replace("/", "_") / f"{w}-{n}" / d).glob("s*.json")):
                        r = json.loads(f.read_text())
                        if int(r["seed"]) in R.SEEDS:
                            out.append(episode_mech(r))
    return pd.DataFrame(out)


def position_rows(base: Path = None) -> pd.DataFrame:
    """Exploratory: one row per call of the batched coordinator with its position in the tick (batch k of K) and its
    order fate (drones ordered, no valid order, duplicate, stale)."""
    base = base or R.SPAN_OUT
    out = []
    for f in sorted((base / "rescue").glob(f"*/*/{BAT}/s*.json")):
        r = json.loads(f.read_text())
        sp = r["result"]["span"]
        by = {}
        for a in sp["assign"]:
            if a[2] >= 0:
                by.setdefault(a[2], []).append(a)
        cols = sp["batched_cols"]
        for row in sp["batched"]:
            b = dict(zip(cols, row))
            c = sp["calls"][b["call"]]
            aa = by.get(b["call"], [])
            out.append({"world": r["world"], "n": int(r["n"]), "model": r["model"], "seed": int(r["seed"]),
                        "k": b["batch"], "K": b["batches"], "ordered": c[2], "missing": c[5],
                        "dup": sum(1 for a in aa if a[3] == "site" and a[5] >= a[6] > 0),
                        "stale": sum(1 for a in aa if a[3] == "site" and a[6] == 0)})
    return pd.DataFrame(out)


def drop_n(c):
    return c.drop(columns=["n"]) if len(c) and "n" in c else c


def shift(d, by):
    d = d.copy()
    d["value"] = d["value"] + by
    return d


def adv(A: pd.DataFrame, design: str) -> pd.DataFrame:
    """Per cell (world, N, model, seed): the design's fraction rescued minus the best decentralized design's."""
    return NS.cells(A, design, "best", "rescue")


def decline(A: pd.DataFrame, design: str) -> pd.DataFrame:
    """Per (world, model, seed): the change of the design's advantage over the best decentralized design from 32 to 128
    drones (two doublings), adv(128) - adv(32)."""
    a = adv(A, design)
    W = a.pivot_table(index=["world", "model", "seed"], columns="n", values="value")
    if 32 not in W or 128 not in W:
        return pd.DataFrame(columns=["world", "model", "seed", "value"])
    v = (W[128] - W[32]).dropna().reset_index()
    v.columns = ["world", "model", "seed", "value"]
    return v


def e2_cells(A: pd.DataFrame) -> pd.DataFrame:
    """E2: per (world, model, seed), the batched coordinator's change of advantage from 32 to 128 drones minus the
    single-call coordinator's (the best decentralized design cancels: equal to (B - S at 128) - (B - S at 32))."""
    b, s = decline(A, BAT), decline(A, RAW)
    m = b.merge(s, on=["world", "model", "seed"], suffixes=("_b", "_s"))
    return pd.DataFrame({"world": m.world, "model": m.model, "seed": m.seed, "value": m.value_b - m.value_s},
                        columns=["world", "model", "seed", "value"])


# ----------------------------------------------------------------------------- tests
def primary(al: pd.DataFrame, B: int) -> list:
    A = NCA.cheap(al)
    e1 = drop_n(NS.cells(A, BAT, RAW, "rescue", n=128))
    e2 = e2_cells(A)
    e3 = drop_n(NS.cells(A, BAT, "best", "rescue", n=128))
    T_ = [("E1", "128 drones: batched minus single-call coordinator > 0", "greater", e1, 0.0),
          ("E2", "change of the advantage over the best decentralized design from 32 to 128 drones: batched minus "
                 "single-call coordinator > 0", "greater", e2, 0.0),
          ("E3", f"128 drones: batched coordinator minus the best decentralized design > -{MARGIN:.2f} "
                 "(non-inferiority)", "greater", e3, MARGIN)]
    res = [NS.test(shift(d, sh), alt, B) if len(d) >= 2 else None for _, _, alt, d, sh in T_]
    pa = NS.holm([r["p_a"] if r else np.nan for r in res])
    pb = NS.holm([r["p_b"] if r else np.nan for r in res])
    out = []
    for (i, txt, alt, d, sh), r, ha, hb in zip(T_, res, pa, pb):
        if r is not None:
            for k in ("est", "lo", "hi", "lo2", "hi2", "lmm"):
                r[k] = r[k] - sh                    # report the difference; the test is on difference + margin
            if sh:
                r["pos"] = int((d.value > -sh + 1e-9).sum())
                r["neg"] = int((d.value < -sh - 1e-9).sum())
        out.append({"test": i, "text": txt, "unit": "cells", "alt": alt, "data": d, "r": r, "holm_a": ha, "holm_b": hb,
                    "margin": sh, "verdict": verdict(ha, hb, (r["est"] + sh) if r else None, alt) if r else "not run"})
    return out


def secondary(al: pd.DataFrame, B: int) -> list:
    A = NCA.cheap(al)
    out = []
    for w in WORLDS:
        Aw = A[A.world == w]
        out.append((f"SB1-E1-{w}", f"{w} world, 128 drones: batched minus single-call > 0", "greater",
                    drop_n(NS.cells(Aw, BAT, RAW, "rescue", n=128)), 0.0))
        out.append((f"SB1-E2-{w}", f"{w} world: change of advantage 32 to 128, batched minus single-call > 0",
                    "greater", e2_cells(Aw), 0.0))
        out.append((f"SB1-E3-{w}", f"{w} world, 128 drones: batched minus best > -{MARGIN:.2f}", "greater",
                    drop_n(NS.cells(Aw, BAT, "best", "rescue", n=128)), MARGIN))
    for m in CHEAP:
        Am = A[A.model == m]
        out.append((f"SB1-E1-{MLAB[m]}", f"128 drones, {MLAB[m]}: batched minus single-call > 0 (bootstrap only)",
                    "greater-boot", drop_n(NS.cells(Am, BAT, RAW, "rescue", n=128)), 0.0))
        out.append((f"SB1-E2-{MLAB[m]}", f"{MLAB[m]}: change of advantage 32 to 128, batched minus single-call > 0 "
                    "(bootstrap only)", "greater-boot", e2_cells(Am), 0.0))
        out.append((f"SB1-E3-{MLAB[m]}", f"128 drones, {MLAB[m]}: batched minus best > -{MARGIN:.2f} (bootstrap only)",
                    "greater-boot", drop_n(NS.cells(Am, BAT, "best", "rescue", n=128)), MARGIN))
    out.append(("SB2-32", "32 drones: batched minus single-call coordinator (two-sided)", "two",
                drop_n(NS.cells(A, BAT, RAW, "rescue", n=32)), 0.0))
    out.append(("SB2-best-32", "32 drones: batched coordinator minus best decentralized design (two-sided)", "two",
                drop_n(NS.cells(A, BAT, "best", "rescue", n=32)), 0.0))
    out.append(("SB3-batched", "batched coordinator: change of advantage over best from 32 to 128 drones "
                "(two-sided)", "two", decline(A, BAT), 0.0))
    out.append(("SB3-single", "single-call coordinator (stored): change of advantage over best from 32 to 128 drones "
                "(two-sided)", "two", decline(A, RAW), 0.0))
    res = []
    for i, txt, alt, d, sh in out:
        if d is None or len(d) < 2:
            res.append((i, txt, alt, None, d, sh))
            continue
        dd = shift(d, sh)
        if alt == "two":
            r = NCA.two_sided(dd, B)
        elif alt.endswith("-boot"):
            r = NS.test(dd, alt[:-5], B)
            r["p_b"] = np.nan
        else:
            r = NS.test(dd, alt, B)
        for k in ("est", "lo", "hi"):
            r[k] -= sh
        if sh:
            r["pos"], r["neg"] = int((d.value > -sh + 1e-9).sum()), int((d.value < -sh - 1e-9).sum())
        res.append((i, txt, alt, r, d, sh))
    return res


def holds(t: dict) -> bool:
    return t is not None and t.get("verdict") == "supported"


def interpret(P: list, al: pd.DataFrame) -> tuple:
    """The registered interpretation rule (pre-registration section 8): (case, text)."""
    t = {x["test"]: x for x in P}
    e1, e2, e3 = holds(t.get("E1")), holds(t.get("E2")), holds(t.get("E3"))
    ds = decline(NCA.cheap(al), RAW)
    lost = -float(ds.value.mean()) if len(ds) else np.nan
    gain = t["E2"]["r"]["est"] if t.get("E2") and t["E2"]["r"] else np.nan
    share = gain / lost if lost and np.isfinite(lost) and lost > 0 and np.isfinite(gain) else np.nan
    if any(t.get(i) is None or t[i]["r"] is None for i in ("E1", "E2", "E3")):
        return 0, "The primary tests could not all be run; the registered rule gives no interpretation."
    if not e1:
        return 1, ("Case 1 (E1 not supported): writing every order in one reply is not the cause of the decline; "
                   "cutting each reply to at most eight orders did not detectably raise the coordinator's fraction "
                   "rescued with 128 drones.")
    if e3:
        return 2, ("Case 2 (E1 and E3 supported): writing every order in one reply accounts for most of the decline; "
                   "with at most eight orders per reply the coordinator rescues, with 128 drones, at least as many as the "
                   f"best decentralized design within {MARGIN:.2f}.")
    if e2:
        return 3, ("Case 3 (E1 and E2 supported, E3 not): writing every order in one reply accounts for part of the "
                   "decline and keeping a large team's orders consistent for the rest; batching recovered "
                   f"{f3(share)} of the single-call coordinator's loss of advantage from 32 to 128 drones "
                   f"({f3(gain)} of {f3(lost)}; descriptive).")
    return 4, ("Case 4 (E1 supported, E2 and E3 not): batching raises the coordinator with 128 drones, but its gain "
               "from 32 to 128 drones is not detectably larger than at 32 drones; the decline with team size is not "
               "explained by one-reply output.")


# ----------------------------------------------------------------------------- tables
def by_cell(al, design, model=None, world=None, n=None, value="score"):
    D = al[al.design == design]
    D = D[D.model.isin(CHEAP)] if model is None else D[D.model == model]
    if world is not None:
        D = D[D.world == world]
    if n is not None:
        D = D[D.n == n]
    return D[value].mean() if len(D) else np.nan


def both(al, design, model, n):
    """Mean of the two worlds' means."""
    v = [by_cell(al, design, model, w, n) for w in WORLDS]
    return float(np.mean(v)) if all(np.isfinite(v)) else np.nan


def test_md(P, SEC) -> list:
    L = ["### Pre-registered primary tests", "",
         "One-sided tests, one value per cell (world, model, seed; 18 cells). (a) cluster bootstrap over world instances "
         "(seeds resampled within world type, models fixed; 10,000 resamples). (b) the span study's mixed model "
         "(random intercept for the world instance, fixed model effects, sum-coded world effect), t reference with 4 "
         "degrees of freedom. Holm within each method over E1-E3. E2's value per cell is the batched coordinator's "
         "change of advantage over the best decentralized design from 32 to 128 drones minus the single-call "
         "coordinator's (two doublings; the best design cancels, so it equals (batched - single at 128) - (batched - "
         f"single at 32)). E3 is a non-inferiority test with a margin of {MARGIN:.2f}: the estimate shown is batched "
         f"minus best, the test is on that difference plus {MARGIN:.2f} (for / against count cells above / below "
         f"-{MARGIN:.2f}). Supported: both Holm-adjusted p values below 0.05 with the estimate in the predicted "
         "direction.", ""]
    rows = []
    for t in P:
        r = t["r"]
        if r is None:
            rows.append([t["test"], t["text"]] + ["-"] * 9 + ["not run"])
            continue
        rows.append([t["test"], t["text"], f"{r['units']} cells", civ(r["est"], r["lo"], r["hi"]),
                     f"[{s3(r['lo2'])}, {s3(r['hi2'])}]", for_against(r, t["alt"]), pfmt(r["p_a"]), pfmt(t["holm_a"]),
                     f"{s3(r['lmm'])} ({r['se']:.3f}), {r['df']}" + (" OLS" if r.get("ols") else ""), pfmt(r["p_b"]),
                     pfmt(t["holm_b"]), t["verdict"]])
    L += md_table(["test", "prediction", "units", "estimate [95% CI]", "two-way CI", "for / against", "p(a)",
                   "Holm p(a)", "model estimate (SE), df", "p(b)", "Holm p(b)", "verdict"], rows) + [""]
    L += ["### Secondary tests (registered, no correction)", "",
          "Same methods; two-sided where marked (p = twice the smaller one-sided p); non-inferiority rows test the "
          f"difference plus {MARGIN:.2f} and show the difference; per-model rows bootstrap only.", ""]
    rows = []
    for i, txt, alt, r, d, sh in SEC:
        if r is None:
            rows.append([i, txt, "-", "-", "-", "-", "-"])
            continue
        fa = (f"{r['pos']} + / {r['neg']} -" if alt == "two" else
              for_against(r, "greater" if alt.startswith("greater") else "less"))
        rows.append([i, txt, f"{r['units']} cells", civ(r["est"], r["lo"], r["hi"]), fa, pfmt(r["p_a"]),
                     pfmt(r["p_b"]) if np.isfinite(r["p_b"]) else "-"])
    L += md_table(["test", "comparison", "units", "estimate [95% CI]", "for / against", "p(a)", "p(b)"], rows) + [""]
    return L


def score_md(al, B) -> list:
    L = ["### Fraction rescued", "",
         "Mean over seeds 0-2. Best decentralized design: per cell the highest of bee, Mosaic (roost-v1) and threshold2 "
         "with the same model (the span study's episodes). Both worlds: the mean of the two worlds' means. Advantage: "
         "the design minus the best decentralized design; change: advantage with 128 drones minus with 32 (two "
         "doublings).", ""]
    rows = []
    for m in CHEAP + [None]:
        for d in (BAT, RAW, "best"):
            row = [MLAB[m] if m else "mean of the three cheap models", DLAB[d]]
            for w in WORLDS + [None]:
                for n in SIZES:
                    if m is None:
                        v = np.mean([by_cell(al, d, mm, w, n) if w else both(al, d, mm, n) for mm in CHEAP])
                    else:
                        v = by_cell(al, d, m, w, n) if w else both(al, d, m, n)
                    row.append(f3(v))
            rows.append(row)
    L += md_table(["model", "design", "simple 32", "simple 128", "complex 32", "complex 128", "both 32", "both 128"],
                  rows) + [""]
    A = NCA.cheap(al)
    rows = []
    for w in WORLDS + [None]:
        Aw = A if w is None else A[A.world == w]
        for d in (BAT, RAW):
            a = adv(Aw, d)
            row = ["both" if w is None else w, DLAB[d]]
            for n in SIZES:
                c = drop_n(a[a.n == n])
                row.append(civ(*NS.mean_ci(c, B)) if len(c) >= 2 else "-")
            dc = decline(Aw, d)
            row.append(civ(*NS.mean_ci(dc, B)) if len(dc) >= 2 else "-")
            row.append(s3(dc.value.mean() / 2) if len(dc) else "-")
            rows.append(row)
        c32, c128 = drop_n(NS.cells(Aw, BAT, RAW, "rescue", n=32)), drop_n(NS.cells(Aw, BAT, RAW, "rescue", n=128))
        rows.append(["both" if w is None else w, "batched minus single-call",
                     civ(*NS.mean_ci(c32, B)) if len(c32) >= 2 else "-",
                     civ(*NS.mean_ci(c128, B)) if len(c128) >= 2 else "-", "-", "-"])
    L += ["Advantage over the best decentralized design and its change from 32 to 128 drones (mean over cells with the "
          "95% cluster-bootstrap interval; three cheap models):", ""]
    L += md_table(["world", "design", "32 drones", "128 drones", "change 32 to 128", "change per doubling"], rows) + [""]
    rows = []
    for m in CHEAP:
        Am = A[A.model == m]
        r = [MLAB[m]]
        for d in (BAT, RAW):
            a = adv(Am, d)
            for n in SIZES:
                r.append(s3(a[a.n == n].value.mean()) if len(a[a.n == n]) else "-")
        r.append(s3(e2_cells(Am).value.mean()) if len(e2_cells(Am)) else "-")
        rows.append(r)
    L += ["By model (advantage over the best decentralized design, mean over both worlds and seeds):", ""]
    L += md_table(["model", "batched, 32", "batched, 128", "single-call, 32", "single-call, 128",
                   "E2 value (batched minus single-call change)"], rows) + [""]
    return L


MECH_COLS = [("calls", "coordinator calls per episode", "{:.1f}"), ("ticks", "decision ticks", "{:.1f}"),
             ("calls_tick", "calls per decision tick", "{:.2f}"), ("orders_call", "drones ordered per call", "{:.1f}"),
             ("in_call", "prompt tokens per call", "{:,.0f}"), ("out_call", "output tokens per call", "{:,.0f}"),
             ("in_ep", "prompt tokens per episode", "{:,.0f}"), ("out_ep", "output tokens per episode", "{:,.0f}"),
             ("trunc", "truncated replies (share)", "{:.3f}"), ("missing", "no valid order (share)", "{:.3f}"),
             ("dup", "duplicate site order (share)", "{:.3f}"), ("stale", "stale site order (share)", "{:.3f}"),
             ("quality", "order quality", "{:.3f}"), ("inside", "inside own district (share)", "{:.3f}"),
             ("list_usd", "list price per episode (US$)", "{:.4f}"), ("api_usd", "API spend per episode (US$)", "{:.4f}")]


def mech_md(M: pd.DataFrame, B: int) -> list:
    L = ["### Order quality, calls, tokens and cost", "",
         "Per coordinator episode, then the mean over episodes (seeds, worlds and, where pooled, models). Drones ordered: "
         "idle drones in the coordinator's calls. No valid order: missing or out of range (the drone returns to base). "
         "Duplicate: a site order where the site already had as many drones working at or flying to it as its waiting "
         "victims can use (normal + 2 x trapped, in truth). Stale: a site order where no victim waited any more. Order "
         "quality: the share of drones ordered with a valid, non-duplicate, non-stale order (the span study's order-fate "
         "rule, pooled over the episode's orders). Inside own district: the share of site and search orders whose "
         "target lies in the district where the drone is. Output tokens include reasoning. List price: tokens at list "
         "prices (the stored single-call episodes' calls were all uncached). Stored single-call coordinator: the span "
         "study's episodes of the same cells.", ""]
    if not len(M):
        return L + ["No episode.", ""]
    for m in [None] + CHEAP:
        g = M if m is None else M[M.model == m]
        rows = []
        for key, lab, fmt in MECH_COLS:
            row = [lab]
            for n in SIZES:
                for d in (RAW, BAT):
                    x = g[(g.design == d) & (g.n == n)][key]
                    row.append(fmt.format(x.mean()) if len(x) and np.isfinite(x.mean()) else "-")
            rows.append(row)
        L += [f"**{'All three cheap models' if m is None else MLAB[m]}**", ""]
        L += md_table(["measure", "single-call, 32", "batched, 32", "single-call, 128", "batched, 128"], rows) + [""]
    rows = []
    for key, lab in (("quality", "order quality"), ("dup", "duplicate share"), ("stale", "stale share"),
                     ("missing", "no valid order"), ("inside", "inside own district")):
        row = [lab]
        for n in SIZES:
            W = M[M.n == n].pivot_table(index=["world", "model", "seed"], columns="design", values=key)
            if BAT in W and RAW in W:
                v = (W[BAT] - W[RAW]).dropna().reset_index()
                v.columns = ["world", "model", "seed", "value"]
                row.append(civ(*NS.mean_ci(v, B)) if len(v) >= 2 else "-")
            else:
                row.append("-")
        rows.append(row)
    L += ["Batched minus single-call coordinator in the same cell (mean with the 95% cluster-bootstrap interval; "
          "descriptive, registered secondary measures):", ""]
    L += md_table(["measure", "32 drones", "128 drones"], rows) + [""]
    return L


def position_md(Q: pd.DataFrame) -> list:
    L = ["### Exploratory: order fate by the call's place in the tick", "",
         "Exploratory (specified in the pre-registration before any episode; no test). Batched coordinator, all models "
         "and worlds pooled: drones ordered and the shares with no valid order, duplicate and stale site orders, by the "
         "call's position among the calls of its tick (call 1 reads no earlier orders; calls 2 and later read the "
         "orders already given).", ""]
    if not len(Q):
        return L + ["No episode.", ""]
    rows = []
    for n in SIZES:
        g = Q[Q.n == n]
        for lab, h in (("only call of its tick", g[g.K == 1]), ("call 1 of several", g[(g.K > 1) & (g.k == 0)]),
                       ("calls 2-4", g[(g.k >= 1) & (g.k <= 3)]), ("calls 5-8", g[(g.k >= 4) & (g.k <= 7)]),
                       ("calls 9-16", g[g.k >= 8])):
            o = h.ordered.sum()
            if not o:
                continue
            rows.append([n, lab, len(h), int(o), f3(h.missing.sum() / o), f3(h.dup.sum() / o), f3(h.stale.sum() / o),
                         f3(1 - (h.missing.sum() + h.dup.sum() + h.stale.sum()) / o)])
    L += md_table(["drones", "call", "calls", "drones ordered", "no valid order", "duplicate", "stale",
                   "order quality"], rows) + [""]
    return L


def spend_md() -> list:
    rows = R.ledger_rows()
    L = ["### Spend", ""]
    by = {}
    for r in rows:
        if r.get("row") in ("episode", "failed_attempt"):
            k = (MLAB.get(r.get("model") or (r.get("job") or [None] * 5)[4], "-"), r["row"])
            b = by.setdefault(k, [0, 0.0, 0.0])
            b[0] += 1
            b[1] += float(r.get("api_usd", 0.0))
            b[2] += float(r.get("list_usd", 0.0) or 0.0)
    L += md_table(["model", "ledger rows", "rows", "API spend (US$)", "list price (US$)"],
                  [[m, k, n, f"{s:.3f}", f"{lp:.3f}"] for (m, k), (n, s, lp) in sorted(by.items())]) + [""]
    proc = [r for r in rows if r.get("row") == "process"]
    L += [f"Ledger total (episodes and failed attempts): US${R.ledger_total():.3f} of the US${R.HARD_CAP:.0f} cap. "
          f"Runner processes: {len(proc)}; their clients' API spend: "
          f"US${sum(r.get('client_api_usd', 0) for r in proc):.3f}.", ""]
    return L


def summary(al, P, M, case_text) -> list:
    t = {x["test"]: x for x in P}
    parts = []
    for i in ("E1", "E2", "E3"):
        x = t[i]
        if x["r"] is None:
            parts.append(f"{i} not run")
            continue
        parts.append(f"{i} {civ(x['r']['est'], x['r']['lo'], x['r']['hi'])} ({x['verdict']}; Holm p(a) "
                     f"{pfmt(x['holm_a'])}, p(b) {pfmt(x['holm_b'])})")
    L = ["Pre-registered primary tests (E1, E3: 128 drones; E2: change from 32 to 128 drones; E3 shows batched minus "
         f"best, tested against -{MARGIN:.2f}): " + "; ".join(parts) + "."]
    for n in SIZES:
        L.append(f"With {n} drones (both worlds, mean of the three cheap models): batched coordinator "
                 f"{f3(np.mean([both(al, BAT, m, n) for m in CHEAP]))}, single-call coordinator "
                 f"{f3(np.mean([both(al, RAW, m, n) for m in CHEAP]))}, best decentralized design "
                 f"{f3(np.mean([both(al, 'best', m, n) for m in CHEAP]))}.")
    if len(M):
        g = M[M.n == 128]
        q = {d: g[g.design == d].quality.mean() for d in (BAT, RAW)}
        c = {d: g[g.design == d].calls.mean() for d in (BAT, RAW)}
        L.append(f"With 128 drones the order quality was {f3(q[BAT])} (batched) against {f3(q[RAW])} (single call), "
                 f"with {NCA.fmt_row([c[BAT]], '{:.1f}')[0]} against {NCA.fmt_row([c[RAW]], '{:.1f}')[0]} coordinator "
                 "calls per episode.")
    L.append("Registered interpretation: " + case_text)
    return ["### Summary", "", " ".join(L), ""]


def header() -> list:
    return [HEAD, "",
            "Pre-registered in paper_nc/notes/prereg_batched_centre.md (committed and pushed before any language-model "
            "episode of this study; changes in its section 10). Code: rescueenv/centre_batched.py (the design), "
            "scripts/nc_batched_centre_run.py (runner; the span runner's code path), scripts/nc_batched_centre.py (this "
            "analysis), tests/test_batched_centre.py; episodes in experiments/nc/batched_centre/span. The batched "
            "coordinator is the span study's raw-report coordinator (hierarchy) called once per batch of at most eight "
            "idle drones at each decision tick (idle drones sorted by id, in consecutive batches of eight); every call "
            "reads the single-call coordinator's full prompt with its list of drones to order restricted to its batch "
            "and, from the second call of a tick on, the orders already given at this tick in the earlier calls; reply "
            "budget per call 2,000 + 40 tokens per drone in the call. With one batch the prompt is the single-call "
            "coordinator's, byte for byte (the 18 stored 8-drone episodes replay exactly from the call cache). Three "
            "cheap models, both span worlds, 32 and 128 drones, seeds 0-2 (36 episodes). Comparators (stored, same "
            "cells): the single-call coordinator and the best decentralized design of the span study.", ""]


def files_md() -> list:
    return ["### Files", "",
            "paper_nc/notes/prereg_batched_centre.md, rescueenv/centre_batched.py, scripts/nc_batched_centre_run.py, "
            "scripts/nc_batched_centre.py, tests/test_batched_centre.py, experiments/nc/batched_centre (episodes, dry run, "
            "cache replay, projection, spend ledger; decision logs gzipped and not in git).", ""]


def build(B: int, al=None, cl=None, M=None, Q=None) -> tuple:
    if al is None:
        al, cl = load()
    M = mech() if M is None else M
    Q = position_rows() if Q is None else Q
    P = primary(al, B)
    SEC = secondary(al, B)
    case, text = interpret(P, al)
    L = (header() + summary(al, P, M, text) + test_md(P, SEC) + score_md(al, B) + mech_md(M, B) + position_md(Q)
         + ["### Interpretation (registered rule)", "", text, ""] + spend_md() + files_md())
    return "\n".join(L).rstrip() + "\n", {"al": al, "cl": cl, "P": P, "SEC": SEC, "M": M, "Q": Q, "case": case}


def append(md: str, replace_own: bool, path: Path = None):
    """Append the section at the end (append mode). With replace_own, an earlier version of this section is replaced
    only while it is the last section of the file."""
    path = path or RESULTS
    text = path.read_text()                          # re-read just before writing
    if HEAD + "\n" in text:
        if not replace_own:
            raise SystemExit(f"{HEAD} already in {path}; use --replace-own to replace this script's own section")
        i = text.index(HEAD + "\n")
        if "\n## " in text[i + len(HEAD):]:
            raise SystemExit("the existing section is not the last one; not replacing")
        path.write_text(text[:i].rstrip("\n") + "\n")
        text = path.read_text()
    with open(path, "a") as fh:
        fh.write(("\n" if text.endswith("\n") else "\n\n") + md.rstrip("\n") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--replace-own", action="store_true")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        md, _ = build(a.boot)
    if a.print:
        print(md)
    if not a.no_md:
        append(md, a.replace_own)


if __name__ == "__main__":
    main()
