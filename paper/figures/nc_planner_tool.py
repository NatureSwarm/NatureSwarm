#!/usr/bin/env python3
"""Analysis of the planner-tool study and the span-of-control breakpoints (registrations/prereg_planner_tool.md).

Arm E (experiments/nc/planner_tool/span): the state-table coordinator with the greedy planner's proposal in its prompt
(centre-tool), three cheap models; against the stored competent-centre arms (experiments/nc/competent_centre/span: the
state-table coordinator A, the sharded coordinator B, the greedy planner C), the span study (experiments/nc/span: the
raw-report coordinator, threshold2, Mosaic, bee), the information-load study (Mosaic with neighbour-only relay) and
check A (the Argon coordinator). Primary E1-E3 (Holm within each method) with the span study's statistics
(scripts/nc_span.py: series_slopes, cells, test, mean_ci, holm) and the competent-centre loader (scripts/nc_centre.py:
load, add_best). The exploratory breakpoint analysis (section 10 of the pre-registration) uses stored episodes only.

Appends "## A coordinator with a planner tool, and span-of-control breakpoints" at the end of experiments/RESULTS_NC.md
(re-read just before; append mode; --replace-own replaces this script's own section only while it is the last one).

  python3 scripts/nc_planner_tool.py [--boot 10000] [--no-md] [--print]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_centre as NCA  # noqa: E402
import nc_planner_tool_run as T  # noqa: E402
import nc_span as NS  # noqa: E402

HEAD = "## A coordinator with a planner tool, and span-of-control breakpoints"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
TOOL = T.DESIGN
TAB, SHD, GRD, RAW, H2 = NCA.TAB, NCA.SHD, NCA.GRD, NCA.RAW, NCA.H2
THR, MOS, BEE, CON = NCA.THR, NCA.MOS, NCA.BEE, NCA.CON
NATURE = NCA.NATURE
ARGON, PLAN = NCA.ARGON, NCA.PLAN
CHEAP = list(NCA.CHEAP)
SIZES = list(NCA.SIZES)
MARGIN = 0.03                                   # E3 (and SE4) non-inferiority margin, fixed in the pre-registration
Q0, Q0_SENS = 0.75, (0.70, 0.80)                # capacity level (section 10)
MLAB = dict(NCA.MLAB)
DLAB = dict(NCA.DLAB, **{TOOL: "tool-using coordinator", "best": "best decentralized design",
                         "best+con": "best local design incl. neighbour-only Mosaic"})
SOURCES = NCA.SOURCES + (("tool", T.SPAN_OUT),)
f3, s3, pfmt, md_table = NCA.f3, NCA.s3, NCA.pfmt, NCA.md_table
civ, verdict, for_against = NCA.civ, NCA.verdict, NCA.for_against
INF = float("inf")


# ----------------------------------------------------------------------------- data
def load(sources=SOURCES) -> tuple:
    al, cl = NCA.load(sources)
    if len(al) and "src" in al:
        al = al[(al.src != "tool") | (al.design == TOOL)].copy()
    return al, cl


def tool_rows(base: Path = None) -> pd.DataFrame:
    """One row per order of arm E (the change log), with the episode's cell."""
    base = base or T.SPAN_OUT
    out = []
    for f in sorted((base / "rescue").glob(f"*/*/{TOOL}/s*.json")):
        r = json.loads(f.read_text())
        sp = r["result"].get("span") or {}
        cols = sp.get("tool_cols")
        for x in sp.get("tool", []):
            d = dict(zip(cols, x))
            d.update(world=r["world"], n=int(r["n"]), model=r["model"], seed=int(r["seed"]))
            out.append(d)
    D = pd.DataFrame(out)
    if len(D):
        D["p_bad"] = (D.p_kind == "site") & (D.p_already >= D.p_need)
        D["o_bad"] = (D.o_kind == "site") & (D.o_already >= D.o_need)
        D["novalid"] = D.order == 0
        D["help"] = (D.changed == 1) & D.p_bad & ~D.o_bad
        D["hurt"] = (D.changed == 1) & ~D.p_bad & D.o_bad
        D["neutral"] = (D.changed == 1) & ~D["help"] & ~D["hurt"]
    return D


def planner_quality(al_files=None) -> pd.DataFrame:
    """Per planner episode: the share of its orders that are neither duplicate nor stale site assignments."""
    out = []
    for f in sorted((NCA.NC.SPAN_OUT / "rescue" / PLAN).glob(f"*/{GRD}/s*.json")):
        r = json.loads(f.read_text())
        A = (r["result"].get("span") or {}).get("assign", [])
        bad = sum(1 for a in A if a[3] == "site" and a[5] >= a[6])
        out.append({"world": r["world"], "n": int(r["n"]), "seed": int(r["seed"]), "orders": len(A), "bad": bad})
    return pd.DataFrame(out)


def planner_diff(al, design, n=None, value="score", models=CHEAP) -> pd.DataFrame:
    """Per cell (world, N, model, seed) of `design`: its value minus the planner's in the same world instance."""
    D = al[(al.design == design) & al.model.isin(models)]
    if n is not None:
        D = D[D.n == n]
    C = al[(al.design == GRD) & (al.model == PLAN)].groupby(["world", "n", "seed"])[value].mean()
    rows = [{"world": r["world"], "n": int(r["n"]), "model": r["model"], "seed": int(r["seed"]),
             "value": float(r[value]) - float(C[(r["world"], r["n"], r["seed"])])}
            for _, r in D.iterrows() if (r["world"], r["n"], r["seed"]) in C.index]
    return pd.DataFrame(rows, columns=["world", "n", "model", "seed", "value"])


def drop_n(c):
    return c.drop(columns=["n"]) if len(c) and "n" in c else c


def shift(d, by):
    d = d.copy()
    d["value"] = d["value"] + by
    return d


# ----------------------------------------------------------------------------- tests
def primary(al: pd.DataFrame, B: int) -> list:
    A = NCA.cheap(al)
    e1 = drop_n(NS.cells(A, TOOL, TAB, "rescue", n=128))
    e2 = drop_n(planner_diff(al, TOOL, 128))
    e3 = drop_n(NS.cells(A, TOOL, "best", "rescue", n=128))
    T_ = [("E1", "128 drones: tool-using minus state-table coordinator > 0", "greater", e1, 0.0),
          ("E2", "128 drones: tool-using coordinator minus the greedy planner alone < 0", "less", e2, 0.0),
          ("E3", f"128 drones: tool-using coordinator minus the best decentralized design > -{MARGIN:.2f} "
                 "(non-inferiority)", "greater", e3, MARGIN)]
    res = [NS.test(shift(d, sh), alt, B) if len(d) >= 2 else None for _, _, alt, d, sh in T_]
    pa = NS.holm([r["p_a"] if r else np.nan for r in res])
    pb = NS.holm([r["p_b"] if r else np.nan for r in res])
    out = []
    for (i, txt, alt, d, sh), r, ha, hb in zip(T_, res, pa, pb):
        if r is not None:
            for k in ("est", "lo", "hi", "lo2", "hi2", "lmm"):
                r[k] = r[k] - sh                    # report E - best; the test is on E - best + margin
            if sh:
                r["pos"] = int((d.value > -sh + 1e-9).sum())
                r["neg"] = int((d.value < -sh - 1e-9).sum())
        out.append({"test": i, "text": txt, "unit": "cells", "alt": alt, "data": d, "r": r, "holm_a": ha, "holm_b": hb,
                    "margin": sh, "verdict": verdict(ha, hb, (r["est"] + sh) if r else None, alt) if r else "not run"})
    return out


def secondary(al: pd.DataFrame, B: int) -> list:
    A = NCA.cheap(al)
    out = []
    for w in ("simple", "complex"):
        Aw = A[A.world == w]
        out.append((f"SE1-E1-{w}", f"{w} world, 128 drones: tool-using minus state-table coordinator > 0", "cells",
                    "greater", drop_n(NS.cells(Aw, TOOL, TAB, "rescue", n=128)), 0.0))
        out.append((f"SE1-E2-{w}", f"{w} world, 128 drones: tool-using coordinator minus planner < 0", "cells", "less",
                    drop_n(planner_diff(al[al.world == w], TOOL, 128)), 0.0))
        out.append((f"SE1-E3-{w}", f"{w} world, 128 drones: tool-using minus best > -{MARGIN:.2f}", "cells", "greater",
                    drop_n(NS.cells(Aw, TOOL, "best", "rescue", n=128)), MARGIN))
    for m in CHEAP:
        Am = A[A.model == m]
        out.append((f"SE1-E1-{MLAB[m]}", f"128 drones, {MLAB[m]}: tool-using minus state-table > 0 (bootstrap only)",
                    "cells", "greater-boot", drop_n(NS.cells(Am, TOOL, TAB, "rescue", n=128)), 0.0))
        out.append((f"SE1-E2-{MLAB[m]}", f"128 drones, {MLAB[m]}: tool-using minus planner < 0 (bootstrap only)",
                    "cells", "less-boot", drop_n(planner_diff(al, TOOL, 128, models=[m])), 0.0))
        out.append((f"SE1-E3-{MLAB[m]}", f"128 drones, {MLAB[m]}: tool-using minus best > -{MARGIN:.2f} (bootstrap "
                    "only)", "cells", "greater-boot", drop_n(NS.cells(Am, TOOL, "best", "rescue", n=128)), MARGIN))
    out.append(("SE3-slope", "slope per doubling of the tool-using coordinator's fraction rescued (two-sided)", "series",
                "two", NS.series_slopes(A, TOOL, None), 0.0))
    out.append(("SE3-best", "slope per doubling of tool-using minus best decentralized design (two-sided)", "series",
                "two", NS.series_slopes(A, TOOL, "best"), 0.0))
    pdn = planner_diff(al, TOOL)
    if len(pdn):
        pdn = pdn.assign(design="d", env="rescue")
        P = pdn.rename(columns={"value": "score"})
        out.append(("SE3-planner", "slope per doubling of tool-using coordinator minus planner (two-sided)", "series",
                    "two", NS.series_slopes(P, "d", None), 0.0))
    out.append(("SE4-planner-noninf", f"128 drones: tool-using minus planner > -{MARGIN:.2f} (non-inferiority)", "cells",
                "greater", drop_n(planner_diff(al, TOOL, 128)), MARGIN))
    for d, lab in ((THR, "threshold2"), (CON, "neighbour-only Mosaic"), (SHD, "sharded coordinator")):
        out.append((f"SE4-{lab}", f"128 drones: tool-using coordinator minus {lab} (two-sided)", "cells", "two",
                    drop_n(NS.cells(A, TOOL, d, "rescue", n=128)), 0.0))
    res = []
    for i, txt, u, alt, d, sh in out:
        if d is None or len(d) < 2:
            res.append((i, txt, u, alt, None, d, sh))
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
        res.append((i, txt, u, alt, r, d, sh))
    return res


# ----------------------------------------------------------------------------- tables
SCORE_ROWS = [(RAW, CHEAP), (TAB, CHEAP), (TOOL, CHEAP), (GRD, [PLAN]), (SHD, CHEAP), ("best", CHEAP), (THR, CHEAP),
              (CON, CHEAP)]


def test_md(P, SEC) -> list:
    L = ["### Pre-registered primary tests", "",
         "One-sided tests with 128 drones, one value per cell (world, model, seed). (a) cluster bootstrap over world "
         "instances (seeds resampled within world type, models fixed; 10000 resamples). (b) the span study's mixed "
         "model (random intercept for the world instance, fixed model effects, sum-coded world effect), t reference "
         "with 4 degrees of freedom. Holm within each method over E1-E3. E2 pairs each cell with the planner episode of "
         f"its world instance (the planner has no model). E3 is a non-inferiority test with a margin of {MARGIN:.2f}: "
         f"the estimate shown is tool-using minus best, and the test is on that difference plus {MARGIN:.2f} (for / "
         f"against count cells above / below -{MARGIN:.2f}). Supported: both Holm-adjusted p values below 0.05 with the "
         "estimate in the predicted direction.", ""]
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
    L += ["### Secondary tests (no correction)", "",
          "Same methods; two-sided where marked (p = twice the smaller one-sided p); non-inferiority rows test the "
          f"difference plus {MARGIN:.2f} and show the difference.", ""]
    rows = []
    for i, txt, u, alt, r, d, sh in SEC:
        if r is None:
            rows.append([i, txt, "-", "-", "-", "-", "-"])
            continue
        fa = (f"{r['pos']} + / {r['neg']} -" if alt == "two" else
              for_against(r, "greater" if alt.startswith("greater") else "less"))
        rows.append([i, txt, f"{r['units']} {u}", civ(r["est"], r["lo"], r["hi"]), fa, pfmt(r["p_a"]),
                     pfmt(r["p_b"]) if np.isfinite(r["p_b"]) else "-"])
    L += md_table(["test", "comparison", "units", "estimate [95% CI]", "for / against", "p(a)", "p(b)"], rows) + [""]
    return L


def score_md(al, B) -> list:
    L = ["### Fraction rescued by team size", "",
         "Mean over seeds 0-2 (and over the three cheap models where the model column says so); slope: mean over series "
         "(model, seed) of the least-squares slope on log2(N / 8), per doubling, with the 95% cluster-bootstrap interval. "
         "'best decentralized design' is the per-cell highest of bee, Mosaic (whole-network relay) and threshold2 with "
         "the same model (the comparator of E3). Stored comparators as in the competent-centre section.", ""]
    for w in ("simple", "complex"):
        L += [f"**{w.capitalize()} world**", ""]
        rows = []
        for d, ms in SCORE_ROWS:
            v = NCA.by_size(al, d, w, models=ms)
            if not np.any(np.isfinite(v)):
                continue
            lab = "mean of the three cheap models" if ms == CHEAP else MLAB[ms[0]]
            rows.append([DLAB[d], lab] + NCA.fmt_row(v) + [NCA.slope_text(al, d, w, ms, B)])
        L += md_table(["arm", "model", "8 drones", "16 drones", "32 drones", "64 drones", "128 drones",
                       "slope per doubling [95% CI]"], rows) + [""]
    L += ["Both worlds (mean of the two worlds' means; the values of panel a of the figure):", ""]
    rows = []
    for d, ms in SCORE_ROWS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            v = [np.nanmean([NCA.by_size(al, d, w, models=ms)[i] for w in ("simple", "complex")]) for i in range(5)]
        if np.any(np.isfinite(v)):
            rows.append([DLAB[d], "mean of the three cheap models" if ms == CHEAP else MLAB[ms[0]]] + NCA.fmt_row(v))
    L += md_table(["arm", "model", "8", "16", "32", "64", "128"], rows) + [""]
    L += ["By model (fraction rescued, mean over both worlds and seeds):", ""]
    rows = []
    for m in CHEAP:
        for d in (RAW, TAB, TOOL, "best"):
            v = NCA.by_size(al, d, None, model=m)
            if np.any(np.isfinite(v)):
                rows.append([MLAB[m], DLAB[d]] + NCA.fmt_row(v))
    rows.append(["no model", DLAB[GRD]] + NCA.fmt_row(NCA.by_size(al, GRD, None, model=PLAN)))
    L += md_table(["model", "arm", "8", "16", "32", "64", "128"], rows) + [""]
    L += ["Paired differences in the same cell (world, N, model, seed; the planner: same world instance), mean with the "
          "95% cluster-bootstrap interval:", ""]
    rows = []
    A = NCA.cheap(al)
    for w in ("simple", "complex", None):
        Aw = A if w is None else A[A.world == w]
        alw = al if w is None else al[al.world == w]
        for lab, fn in (("tool-using minus state-table coordinator", lambda n: NS.cells(Aw, TOOL, TAB, "rescue", n=n)),
                        ("tool-using coordinator minus planner", lambda n: planner_diff(alw, TOOL, n)),
                        ("tool-using minus best decentralized design", lambda n: NS.cells(Aw, TOOL, "best", "rescue", n=n)),
                        ("tool-using minus raw-report coordinator", lambda n: NS.cells(Aw, TOOL, RAW, "rescue", n=n))):
            row = ["both" if w is None else w, lab]
            for n in SIZES:
                c = drop_n(fn(n))
                row.append(civ(*NS.mean_ci(c, B)) if len(c) >= 2 else "-")
            rows.append(row)
    L += md_table(["world", "comparison", "8", "16", "32", "64", "128"], rows) + [""]
    return L


def change_md(al, cl, D: pd.DataFrame, PQ: pd.DataFrame) -> list:
    L = ["### Changes to the planner's proposals", "",
         "From the change log of every order of the tool-using coordinator. Changed: a valid order whose effect differs "
         "from the proposal. No valid order: the drone followed the proposal by default. Order quality: the share of "
         "orders in effect that are neither duplicate nor stale site assignments (judged against the true state at "
         "the moment of assignment; other orders count as good), for the orders in effect and, by the same rule at the "
         "same moment, for the proposals. Among changed orders: help (proposal bad, order good), hurt (proposal good, "
         "order bad), neutral (both good or both bad); net = help - hurt per 100 orders. Pooled over seeds; the "
         "planner's own orders (its episodes) for reference.", ""]
    if not len(D):
        return L + ["No episode of the tool-using coordinator.", ""]

    def summ(g):
        k = len(g)
        ch = int(g.changed.sum())
        return {"orders": k, "changed": ch / k, "novalid": g.novalid.mean(), "q_eff": 1 - g.o_bad.mean(),
                "q_prop": 1 - g.p_bad.mean(), "help": int(g["help"].sum()), "hurt": int(g["hurt"].sum()),
                "neutral": int(g["neutral"].sum()), "net": 100 * (g["help"].sum() - g["hurt"].sum()) / k}
    rows = []
    for m in CHEAP + [None]:
        for n in SIZES:
            g = D[(D.n == n) & ((D.model == m) if m else True)]
            if not len(g):
                continue
            s = summ(g)
            rows.append([MLAB[m] if m else "all three models", n, f"{s['orders']:,}", f3(s["changed"]), f3(s["novalid"]),
                         f3(s["q_prop"]), f3(s["q_eff"]), s["help"], s["hurt"], s["neutral"], f"{s['net']:+.2f}"])
    L += md_table(["model", "drones", "orders", "changed (share)", "no valid order (share)", "quality of proposals",
                   "quality of orders in effect", "help", "hurt", "neutral", "net per 100 orders"], rows) + [""]
    rows = []
    for w in ("simple", "complex"):
        for n in SIZES:
            g = D[(D.n == n) & (D.world == w)]
            if not len(g):
                continue
            s = summ(g)
            pq = PQ[(PQ.world == w) & (PQ.n == n)] if len(PQ) else PQ
            q_plan = 1 - pq.bad.sum() / pq.orders.sum() if len(pq) else np.nan
            ta = cl[(cl.design == TAB) & (cl.agent == -1) & (cl.world == w) & (cl.n == n) & cl.model.isin(CHEAP)] \
                if len(cl) else cl
            q_tab = ta.groupby(["model", "seed"]).quality.mean().mean() if len(ta) else np.nan
            rows.append([w, n, f3(s["changed"]), f3(s["q_prop"]), f3(s["q_eff"]), f3(q_plan), f3(q_tab),
                         f"{s['net']:+.2f}"])
    L += ["By world (three models pooled), with the planner's own order quality (its episodes) and the state-table "
          "coordinator's order quality per call (competent-centre definition: valid, not duplicate, not stale):", ""]
    L += md_table(["world", "drones", "changed (share)", "quality of proposals", "quality of orders in effect",
                   "planner's own orders", "state-table coordinator", "net per 100 orders"], rows) + [""]
    C = D[D.changed == 1]
    if len(C):
        k = C.groupby(["p_kind", "o_kind"]).size().sort_values(ascending=False)
        tot = len(C)
        rows = [[f"{a} -> {b}", f"{v:,}", f3(v / tot),
                 f3(C[(C.p_kind == a) & (C.o_kind == b)]["help"].mean()),
                 f3(C[(C.p_kind == a) & (C.o_kind == b)]["hurt"].mean())] for (a, b), v in k.items()]
        L += ["Kinds of change (proposal kind -> order kind), all models and sizes:", ""]
        L += md_table(["change", "orders", "share of changes", "help (share)", "hurt (share)"], rows) + [""]
    # the effect of changes on rescues, per cell
    pdn = planner_diff(al, TOOL)
    if len(pdn):
        cs = D.groupby(["world", "n", "model", "seed"]).changed.mean().rename("share").reset_index()
        M = pdn.merge(cs, on=["world", "n", "model", "seed"])
        rows = []
        for lab, g in [("all sizes", M)] + [(f"{n} drones", M[M.n == n]) for n in SIZES]:
            if len(g) >= 4 and g.share.nunique() > 1:
                rho, p = stats.spearmanr(g.share, g.value)
                rows.append([lab, len(g), f"{rho:+.3f}", pfmt(p)])
        L += ["Per cell: rank correlation (Spearman) between the share of orders changed and the tool-using "
              "coordinator's fraction rescued minus the planner's (same world instance); descriptive:", ""]
        L += md_table(["cells", "n", "rho", "p"], rows) + [""]
    return L


def mech_md(al, cl, B) -> list:
    L = ["### Tokens, calls and cost", "",
         "Per coordinator call (mean over calls, then over seeds and models): prompt and output tokens (visible and "
         "reasoning), truncated replies; per episode the calls and list price (US$; cached calls priced as made) and API "
         "spend. Exponent: mean over series of the slope of log2 prompt tokens per call on log2 N, with the 95% "
         "cluster-bootstrap interval.", ""]
    rows = []
    for d, ms, col in ((RAW, CHEAP, "in_centre"), (TAB, CHEAP, "in_centre"), (TOOL, CHEAP, "in_centre")):
        v = NCA.by_size(al, d, None, value=col, models=ms)
        if not np.any(np.isfinite(v)):
            continue
        Dd = al[al.model.isin(ms)].copy()
        Dd["lt"] = np.log2(Dd[col].where(Dd[col] > 0))
        s = NS.series_slopes(Dd, d, None, value="lt")
        rows.append([DLAB[d], "prompt tokens per call"] + NCA.fmt_row(v, "{:.0f}")
                     + [civ(*NS.mean_ci(s, B)) if len(s) >= 2 else "-"])
        o = NCA.by_size(al, d, None, value="out_coord", models=ms)
        rows.append([DLAB[d], "output tokens per call"] + NCA.fmt_row(o, "{:.0f}") + ["-"])
        tr = NCA.by_size(al, d, None, value="trunc_coord", models=ms)
        rows.append([DLAB[d], "truncated replies (share)"] + NCA.fmt_row(tr, "{:.3f}") + ["-"])
        ca = NCA.by_size(al, d, None, value="calls", models=ms)
        rows.append([DLAB[d], "calls per episode"] + NCA.fmt_row(ca, "{:.1f}") + ["-"])
    L += md_table(["arm", "measure", "8", "16", "32", "64", "128", "exponent in N [95% CI]"], rows) + [""]
    t128 = {d: NCA.by_size(al, d, None, value="in_centre", models=CHEAP)[-1] for d in (TAB, TOOL)}
    if np.isfinite(t128[TOOL]):
        r = t128[TOOL] / t128[TAB]
        L += [f"Descriptive prediction ME1 (E's prompt tokens per call with 128 drones at most 1.25 x the state-table "
              f"coordinator's): {t128[TOOL]:.0f} against {t128[TAB]:.0f}, ratio {r:.3f} "
              f"({'held' if r <= 1.25 else 'did not hold'}).", ""]
    rows = []
    for m in CHEAP:
        D = al[(al.design == TOOL) & (al.model == m)]
        if not len(D):
            continue
        rows.append([MLAB[m], "list price"] + NCA.fmt_row([D[D.n == n].list_price.mean() if (D.n == n).any() else np.nan
                                                           for n in SIZES], "{:.4f}"))
        rows.append([MLAB[m], "API spend"] + NCA.fmt_row([D[D.n == n].api_cost.mean() if (D.n == n).any() else np.nan
                                                          for n in SIZES], "{:.4f}"))
        A = al[(al.design == TAB) & (al.model == m)]
        rows.append([MLAB[m], "state-table coordinator, list price"] + NCA.fmt_row(
            [A[A.n == n].list_price.mean() if (A.n == n).any() else np.nan for n in SIZES], "{:.4f}"))
    L += ["List price and API spend per episode of the tool-using coordinator (US$), by model:", ""]
    L += md_table(["model", "measure", "8", "16", "32", "64", "128"], rows) + [""]
    return L


# ----------------------------------------------------------------------------- span of control as a breakpoint
def crossing(ns, D) -> tuple:
    """(log2 N*, kind): the size from which D stays below 0. kind 'in' (interpolated), 'beyond' (D(max) >= 0) or
    'below' (D < 0 at every size; log2 N* = log2 of the smallest size)."""
    ns, D = list(ns), list(D)
    if not ns or not np.all(np.isfinite(D)):
        return np.nan, "na"
    if D[-1] >= 0:
        return INF, "beyond"
    ok = [i for i in range(len(ns)) if D[i] >= 0]
    if not ok:
        return math.log2(ns[0]), "below"
    i = max(ok)
    x0, x1, y0, y1 = math.log2(ns[i]), math.log2(ns[i + 1]), D[i], D[i + 1]
    return x0 + (x1 - x0) * y0 / (y0 - y1), "in"


def interp_log(ns, ys, x):
    """log2 y at log2 N = x, interpolated in log2 y on log2 N (linear extrapolation from the end segments)."""
    lx, ly = np.log2(np.asarray(ns, float)), np.log2(np.asarray(ys, float))
    if x <= lx[0]:
        return float(ly[0] + (x - lx[0]) * (ly[1] - ly[0]) / (lx[1] - lx[0]))
    if x >= lx[-1]:
        return float(ly[-1] + (x - lx[-1]) * (ly[-1] - ly[-2]) / (lx[-1] - lx[-2]))
    return float(np.interp(x, lx, ly))


def curves(al, design, model, comp, worlds=("simple", "complex")) -> dict:
    """{(world, N, seed): (coordinator, comparator)} for one model; comp: 'best', 'best+con', a design (same model), or
    'cheap-best' / 'cheap-best+con' (designs averaged over the three cheap models, then the highest), or 'own-thr'
    (the same model's threshold drones)."""
    C = al[(al.design == design) & (al.model == model) & al.world.isin(worlds)]
    co = C.groupby(["world", "n", "seed"]).score.mean().to_dict()

    def cheap_best(designs):
        per = {}
        for d in designs:
            X = al[(al.design == d) & al.model.isin(CHEAP)].groupby(["world", "n", "seed"]).score.mean()
            per[d] = X.to_dict()
        keys = set.intersection(*[set(v) for v in per.values()])
        return {k: max(per[d][k] for d in designs) for k in keys}
    if comp in ("cheap-best", "cheap-best+con"):
        ref = cheap_best(NATURE + ([CON] if comp.endswith("con") else []))
    elif comp in ("best", "best+con"):
        X = al[al.model == model]
        W = X.pivot_table(index=["world", "n", "seed"], columns="design", values="score", aggfunc="mean")
        ds = NATURE + ([CON] if comp.endswith("con") else [])
        if not all(d in W for d in ds):
            return {}
        ref = W[ds].max(axis=1, skipna=False).dropna().to_dict()
    elif comp == "own-thr":
        ref = al[(al.design == THR) & (al.model == model)].groupby(["world", "n", "seed"]).score.mean().to_dict()
    else:
        ref = al[(al.design == comp) & (al.model == model)].groupby(["world", "n", "seed"]).score.mean().to_dict()
    return {k: (co[k], ref[k]) for k in co if k in ref}


def bp_stat(cur: dict, seeds_by_world: dict) -> tuple:
    """(sizes, D) with D(N) = mean over worlds of mean over the given seeds (with multiplicity) of coordinator minus
    comparator; sizes where every world has every drawn seed."""
    ns = sorted({n for _, n, _ in cur})
    out_n, out_d = [], []
    for n in ns:
        per_w = []
        for w, ss in seeds_by_world.items():
            v = [cur[(w, n, s)][0] - cur[(w, n, s)][1] for s in ss if (w, n, s) in cur]
            if len(v) != len(ss) or not v:
                per_w = None
                break
            per_w.append(np.mean(v))
        if per_w:
            out_n.append(n)
            out_d.append(float(np.mean(per_w)))
    return out_n, out_d


def breakpoint(cur: dict, B: int, seed: int = 0) -> dict:
    worlds = sorted({w for w, _, _ in cur})
    seeds = {w: sorted({s for ww, _, s in cur if ww == w}) for w in worlds}
    ns, D = bp_stat(cur, seeds)
    x, kind = crossing(ns, D)
    rng = np.random.default_rng(seed)
    xs = []
    for _ in range(B):
        draw = {w: list(rng.choice(seeds[w], len(seeds[w]))) for w in worlds}
        bn, bd = bp_stat(cur, draw)
        bx, _ = crossing(bn, bd)
        xs.append(bx)
    xs = np.array([v for v in xs if not np.isnan(v)])
    big = 1e6                                    # 'beyond 128' as +infinity in the percentile interval
    if len(xs):
        lo, hi = np.percentile(np.where(np.isinf(xs), big, xs), [2.5, 97.5])
        lo, hi = (INF if lo >= big / 2 else lo), (INF if hi >= big / 2 else hi)
    else:
        lo, hi = np.nan, np.nan
    return {"sizes": ns, "D": D, "x": x, "kind": kind, "lo": float(lo), "hi": float(hi),
            "beyond": float(np.mean(np.isinf(xs))) if len(xs) else np.nan,
            "below": float(np.mean(xs <= math.log2(ns[0]) + 1e-12)) if len(xs) and ns else np.nan}


def nfmt(x, kind=None, smallest=8):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    if np.isinf(x):
        return "beyond 128"
    if kind == "below":
        return f"{smallest} or fewer"
    return f"{2 ** x:.1f}"


def tokens_by_size(al, design, model) -> tuple:
    D = al[(al.design == design) & (al.model == model)]
    g = D.groupby("n").in_centre.mean()
    g = g[g.notna() & (g > 0)]
    return list(g.index), list(g.values)


def bp_rows(al, B) -> tuple:
    """The breakpoint table: (rows, results {(label, model): bp})."""
    specs = []
    for m in CHEAP:
        specs.append(("raw-report coordinator vs best decentralized design", RAW, m, "best", ("simple", "complex")))
    specs.append(("raw-report coordinator vs best decentralized design", RAW, ARGON, "cheap-best", ("simple", "complex")))
    for w in ("simple", "complex"):
        for m in CHEAP:
            specs.append((f"{w} world: raw-report coordinator vs best decentralized design", RAW, m, "best", (w,)))
        specs.append((f"{w} world: raw-report coordinator vs best decentralized design", RAW, ARGON, "cheap-best", (w,)))
    for m in CHEAP:
        specs.append(("raw-report coordinator vs best local design incl. neighbour-only Mosaic", RAW, m, "best+con",
                      ("simple", "complex")))
    specs.append(("raw-report coordinator vs best local design incl. neighbour-only Mosaic", RAW, ARGON,
                  "cheap-best+con", ("simple", "complex")))
    for comp, lab in ((THR, "threshold drones"), (CON, "neighbour-only Mosaic")):
        for m in CHEAP:
            specs.append((f"raw-report coordinator vs {lab} (same model)", RAW, m, comp, ("simple", "complex")))
    specs.append(("raw-report coordinator vs its own model's threshold drones (32 and 128 drones, seeds 0-1)", RAW,
                  ARGON, "own-thr", ("simple", "complex")))
    for d in (TAB, SHD, TOOL):
        for m in CHEAP:
            specs.append((f"{DLAB[d]} vs best decentralized design", d, m, "best", ("simple", "complex")))
    rows, res = [], {}
    for lab, d, m, comp, ws in specs:
        cur = curves(al, d, m, comp, ws)
        if not cur:
            continue
        bp = breakpoint(cur, B)
        ns, ts = tokens_by_size(al[al.world.isin(ws)], d, m)
        if np.isinf(bp["x"]):
            tok = f"more than {ts[-1]:,.0f}" if ts else "-"
        elif np.isnan(bp["x"]) or len(ts) < 2:
            tok = "-"
        else:
            tok = f"{2 ** interp_log(ns, ts, bp['x']):,.0f}"
        x0 = math.log2(bp["sizes"][0]) + 1e-12 if bp["sizes"] else 3.0
        ci = (f"[{nfmt(bp['lo'], 'below' if bp['lo'] <= x0 else None)}, "
              f"{nfmt(bp['hi'], 'below' if bp['hi'] <= x0 else None)}]")
        rows.append([lab, MLAB[m], ", ".join(f"{n}: {s3(v)}" for n, v in zip(bp["sizes"], bp["D"])),
                     nfmt(bp["x"], bp["kind"], bp["sizes"][0] if bp["sizes"] else 8), ci, f3(bp["beyond"]),
                     f3(bp["below"]), tok])
        res[(lab, m)] = dict(bp, tokens=tok, design=d, comp=comp)
    return rows, res


def capacity(cl, model, designs, q0) -> dict:
    """Logistic fit of order quality per call (good = valid, not duplicate, not stale; trials = drones ordered) on
    log2 prompt tokens for the given (design, agent filter) pairs; K = tokens at which the fit reaches q0."""
    import statsmodels.api as sm
    parts = []
    for d, ag in designs:
        g = cl[(cl.design == d) & (cl.model == model)]
        g = g[(g.agent == -1) if ag == -1 else (g.agent <= -2)]
        parts.append(g)
    g = pd.concat(parts) if parts else pd.DataFrame()
    g = g[np.isfinite(g.prompt) & (g.prompt > 0) & (g.ready > 0)] if len(g) else g
    if len(g) < 10:
        return {"K": np.nan, "kind": "na", "calls": len(g)}
    good = (g.ready - g.missing - g.dup - g.stale).clip(lower=0).to_numpy(float)
    y = np.column_stack([good, g.ready.to_numpy(float) - good])
    X = sm.add_constant(np.log2(g.prompt.to_numpy(float)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    a, b = float(f.params[0]), float(f.params[1])
    lmax, lmin = float(np.log2(g.prompt.max())), float(np.log2(g.prompt.min()))
    out = {"a": a, "b": b, "calls": len(g), "tok_min": 2 ** lmin, "tok_max": 2 ** lmax,
           "q_at_min": 1 / (1 + math.exp(-(a + b * lmin))), "q_at_max": 1 / (1 + math.exp(-(a + b * lmax)))}
    if b >= 0:
        return dict(out, K=INF, kind="beyond")
    x = (math.log(q0 / (1 - q0)) - a) / b
    if x > lmax:
        return dict(out, K=INF, kind="beyond", K_extrap=2 ** x)
    return dict(out, K=2 ** x, kind="in")


def interval_dist(a, b) -> float:
    """Distance between two intervals (lo, hi) on the log2 scale (0 if they overlap)."""
    if a[1] < b[0]:
        return b[0] - a[1]
    if b[1] < a[0]:
        return a[0] - b[1]
    return 0.0


def loo(obs: dict, nk: dict) -> list:
    """Leave-one-model-out: obs {model: (log2 N*, kind)}, nk {model: (log2 N_K or lower bound, censored)}; the offset b
    is the mean of (log2 N* - log2 N_K) over the other models with a finite N* and a finite N_K."""
    out = []
    for h in obs:
        others = [m for m in obs if m != h and obs[m][1] == "in" and not nk[m][1] and np.isfinite(nk[m][0])]
        if not others:
            out.append({"model": h, "b": np.nan, "pred": (np.nan, np.nan), "obs": None, "dist": np.nan, "n_train": 0})
            continue
        b = float(np.mean([obs[m][0] - nk[m][0] for m in others]))
        p = nk[h][0] + b
        pred = (p, INF) if nk[h][1] else (p, p)
        x, kind = obs[h]
        o = {"in": (x, x), "beyond": (7.0, INF), "below": (-INF, 3.0)}[kind]
        out.append({"model": h, "b": b, "pred": pred, "obs": o, "dist": interval_dist(pred, o), "n_train": len(others)})
    return out


def capacity_md(al, cl, BP: dict) -> list:
    L = ["**Capacity and leave-one-model-out prediction**", "",
         f"Capacity K(q0): the prompt length (tokens per call) at which a binomial logistic fit of order quality per "
         f"call on log2 prompt tokens reaches q0 = {Q0:.2f} (sensitivity {Q0_SENS[0]:.2f} and {Q0_SENS[1]:.2f}); "
         "'beyond' when the fitted slope is not negative or the crossing lies beyond the longest prompt observed "
         "(then N_K is a lower bound). Own: the raw-report coordinator's calls (the same episodes as the breakpoint). "
         "Independent: the calls of the state-table, sharded and two-level (group) coordinators of the same model. "
         "N_K: the team size at which the model's raw-report coordinator prompt reaches K (log2 N interpolated on log2 "
         "tokens per call; linear extrapolation beyond the sizes run). Prediction for a held-out model: log2 N_K + b, "
         "with b the mean of log2 N* - log2 N_K over the other models with a finite breakpoint and a finite N_K. "
         "Distance: between the predicted and observed values on the log2 scale (0 when an interval and a censored "
         "value overlap); agreement within one doubling when it is at most 1.", ""]
    obs = {}
    for m in CHEAP + [ARGON]:
        r = BP.get(("raw-report coordinator vs best decentralized design", m))
        if r:
            obs[m] = (r["x"], r["kind"])
    out_rows, loo_rows = [], []
    for variant, designs, models in (("own", [(RAW, -1)], CHEAP + [ARGON]),
                                     ("independent", [(TAB, -1), (SHD, -2), (H2, -2)], CHEAP)):
        for q0 in (Q0,) + Q0_SENS:
            nk = {}
            for m in models:
                c = capacity(cl, m, designs, q0)
                ns, ts = tokens_by_size(al, RAW, m)
                if c["kind"] == "na" or len(ns) < 2:
                    continue
                if c["kind"] == "beyond":
                    kk = c["tok_max"]
                    lt = np.log2(np.asarray(ts, float))
                    ln = np.log2(np.asarray(ns, float))
                    xk = float(np.interp(math.log2(kk), lt, ln, right=ln[-1] + (math.log2(kk) - lt[-1]) *
                                         (ln[-1] - ln[-2]) / (lt[-1] - lt[-2])))
                    nk[m] = (xk, True)
                else:
                    lt = np.log2(np.asarray(ts, float))
                    ln = np.log2(np.asarray(ns, float))
                    v = math.log2(c["K"])
                    if v <= lt[0]:
                        xk = ln[0] + (v - lt[0]) * (ln[1] - ln[0]) / (lt[1] - lt[0])
                    elif v >= lt[-1]:
                        xk = ln[-1] + (v - lt[-1]) * (ln[-1] - ln[-2]) / (lt[-1] - lt[-2])
                    else:
                        xk = float(np.interp(v, lt, ln))
                    nk[m] = (xk, False)
                out_rows.append([variant, f"{q0:.2f}", MLAB[m], c["calls"], f"{c['b']:+.3f}",
                                 f"{c['q_at_min']:.3f} at {c['tok_min']:,.0f}", f"{c['q_at_max']:.3f} at {c['tok_max']:,.0f}",
                                 ("beyond " + f"{c['tok_max']:,.0f}") if c["kind"] == "beyond" else f"{c['K']:,.0f}",
                                 (">= " if nk[m][1] else "") + f"{2 ** nk[m][0]:.1f}",
                                 nfmt(*obs[m]) if m in obs else "-"])
            sub = {m: obs[m] for m in nk if m in obs}
            for r in loo(sub, nk):
                if r["obs"] is None:
                    loo_rows.append([variant, f"{q0:.2f}", MLAB[r["model"]], r["n_train"], "-", "-", "-", "-", "-"])
                    continue
                p = r["pred"]
                ptxt = (">= " if np.isinf(p[1]) else "") + f"{2 ** p[0]:.1f}"
                loo_rows.append([variant, f"{q0:.2f}", MLAB[r["model"]], r["n_train"], f"{r['b']:+.2f}", ptxt,
                                 nfmt(*sub[r["model"]]), f"{r['dist']:.2f}", "yes" if r["dist"] <= 1 else "no"])
    L += md_table(["capacity", "q0", "model", "calls", "token slope (log-odds per doubling)", "fitted quality, shortest",
                   "fitted quality, longest", "K (tokens)", "N_K (drones)", "observed N*"], out_rows) + [""]
    L += ["Leave-one-model-out predictions of the breakpoint (raw-report coordinator vs best decentralized design, both "
          "worlds):", ""]
    L += md_table(["capacity", "q0", "held-out model", "models used for b", "b (doublings)", "predicted N*",
                   "observed N*", "distance (doublings)", "within one doubling"], loo_rows) + [""]
    return L


def breakpoint_md(al, cl, B) -> tuple:
    L = ["### Exploratory: span of control as a breakpoint", "",
         "Exploratory (pre-registration section 10; stored episodes only, no new spend). D(N): coordinator minus the "
         "comparator, the mean of the two worlds' means over seeds 0-2 (Argon's own threshold drones: seeds 0-1). Best "
         "decentralized design: per cell the highest of bee, Mosaic and threshold2 with the same model; for Gemini 4 "
         "Argon, which ran no local design at every size, the highest of those designs each averaged over the three "
         "cheap models (check A's comparator). N*: the team size from which the coordinator stays behind, interpolated "
         "on log2 N between the last size with D >= 0 and the next; '8 or fewer' when D < 0 at every size; 'beyond 128' "
         "when D(128) >= 0. Interval: 95% percentile interval over 10,000 cluster-bootstrap resamples of world "
         "instances (seeds within world type, coordinator and comparator paired); 'beyond' and 'below': the shares of "
         "resamples beyond 128 and at 8 or fewer. Tokens: the coordinator's prompt tokens per call at N* (interpolated "
         "in log2 tokens on log2 N). The rows against threshold drones and neighbour-only Mosaic alone (the reviewers' "
         "crossing) were added to the registered variants; the rows for the state-table, sharded and tool-using "
         "coordinators are descriptive.", ""]
    rows, res = bp_rows(al, B)
    L += md_table(["comparison", "model", "D(N) by team size", "N*", "95% interval", "beyond 128 (share)",
                   "8 or fewer (share)", "prompt tokens per call at N*"], rows) + [""]
    L += capacity_md(al, cl, res)
    return L, res


# ----------------------------------------------------------------------------- spend, summary, writing
def spend_md() -> list:
    rows = T.ledger_rows()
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
    L += [f"Ledger total (episodes and failed attempts): US${T.ledger_total():.3f} of the US$30 cap. Runner processes: "
          f"{len(proc)}; their clients' API spend: US${sum(r.get('client_api_usd', 0) for r in proc):.3f}.", ""]
    return L


def summary(al, P, D, BP) -> list:
    t = {x["test"]: x for x in P}
    parts = []
    for i in ("E1", "E2", "E3"):
        x = t[i]
        if x["r"] is None:
            parts.append(f"{i} not run")
            continue
        parts.append(f"{i} {civ(x['r']['est'], x['r']['lo'], x['r']['hi'])} ({x['verdict']}; Holm p(a) "
                     f"{pfmt(x['holm_a'])}, p(b) {pfmt(x['holm_b'])})")
    L = ["Pre-registered primary tests (128 drones; E3 shows tool-using minus best, tested against "
         f"-{MARGIN:.2f}): " + "; ".join(parts) + "."]

    def sz(d, w, n, models=CHEAP):
        return NCA.by_size(al, d, w, models=models)[SIZES.index(n)]
    for w in ("simple", "complex"):
        L.append(f"In the {w} world with 8 and 128 drones (mean of the three cheap models): raw-report coordinator "
                 f"{f3(sz(RAW, w, 8))} and {f3(sz(RAW, w, 128))}; state-table coordinator {f3(sz(TAB, w, 8))} and "
                 f"{f3(sz(TAB, w, 128))}; tool-using coordinator {f3(sz(TOOL, w, 8))} and {f3(sz(TOOL, w, 128))}; "
                 f"greedy planner {f3(sz(GRD, w, 8, [PLAN]))} and {f3(sz(GRD, w, 128, [PLAN]))}; best decentralized "
                 f"design {f3(sz('best', w, 8))} and {f3(sz('best', w, 128))}.")
    if len(D):
        g = D[D.n == 128]
        L.append(f"With 128 drones the models changed {f3(g.changed.mean())} of the planner's proposals (by model: "
                 + ", ".join(f"{MLAB[m]} {f3(g[g.model == m].changed.mean())}" for m in CHEAP)
                 + f"; with 8 drones {f3(D[D.n == 8].changed.mean())}); of the changed orders with 128 drones "
                 f"{int(g['help'].sum())} helped and {int(g['hurt'].sum())} hurt by the order-quality rule.")
    bps = []
    for m in CHEAP + [ARGON]:
        r = BP.get(("raw-report coordinator vs best decentralized design", m))
        if r:
            bps.append(f"{MLAB[m]} {nfmt(r['x'], r['kind'], r['sizes'][0])}")
    L.append("Exploratory breakpoints of the raw-report coordinator against the best decentralized design: "
             + "; ".join(bps) + ".")
    return ["### Summary", "", " ".join(L), ""]


def header() -> list:
    return [HEAD, "",
            "Pre-registered in paper_nc/notes/prereg_planner_tool.md (committed and pushed at 2026-11-04 02:08 UTC, "
            "before any language-model episode; amendments in its section 11). Code: rescueenv/centre_plus.py "
            "(centre-tool, appended to the competent-centre code), scripts/nc_planner_tool_run.py (runner; the span "
            "runner's code path), scripts/nc_planner_tool.py (this analysis), tests/test_planner_tool.py; episodes in "
            "experiments/nc/planner_tool/span. Arm E: the competent-centre study's state-table coordinator (three cheap "
            "models; the span study's worlds, sizes 8 to 128, seeds 0-2 and engine settings) that also reads the greedy "
            "planner's proposed assignment, computed on the same table at the same moment, and may accept it or change "
            "any order; a drone without a valid order follows the proposal. Comparators (stored, same cells): the "
            "state-table coordinator, the greedy planner and the sharded coordinator (competent-centre study), the "
            "raw-report coordinator, threshold2, Mosaic and bee (span study), Mosaic with neighbour-only relay "
            "(information-load study) and the Argon coordinator (check A).", ""]


def files_md() -> list:
    return ["### Files", "",
            "paper_nc/notes/prereg_planner_tool.md, rescueenv/centre_plus.py, scripts/nc_planner_tool_run.py, "
            "scripts/nc_planner_tool.py, scripts/nature_fig_planner_tool.py (figure, values parsed from this section), "
            "tests/test_planner_tool.py, experiments/nc/planner_tool (episodes, dry run, spend ledger; decision logs "
            "gzipped and not in git), paper_nc/figures/nat_fig_planner_tool.pdf/png, "
            "paper_nature/notes/fig_caption_planner_tool.md.", ""]


def build(B: int) -> tuple:
    al, cl = load()
    P = primary(al, B)
    SEC = secondary(al, B)
    D = tool_rows()
    PQ = planner_quality()
    BPL, BP = breakpoint_md(al, cl, B)
    L = header() + summary(al, P, D, BP) + test_md(P, SEC) + score_md(al, B) + change_md(al, cl, D, PQ) \
        + mech_md(al, cl, B) + BPL + spend_md() + files_md()
    return "\n".join(L).rstrip() + "\n", {"al": al, "cl": cl, "P": P, "SEC": SEC, "D": D, "BP": BP}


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
    md, _ = build(a.boot)
    if a.print:
        print(md)
    if not a.no_md:
        append(md, a.replace_own)


if __name__ == "__main__":
    main()
