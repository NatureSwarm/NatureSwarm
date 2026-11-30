#!/usr/bin/env python3
"""Analysis of the coordinator with a planner tool in coupled districts (registrations/prereg_coupled_tool.md).

Arm (experiments/nc/coupled_tool/episodes; c = 0.25, 0.5, 0.75, 64 drones): centre-tool, the state-table coordinator
that reads the greedy planner's proposal and may change any order (rescueenv/centre_plus.py), run by the three cheap
models in the coupled worlds (rescueenv/coupled.py). c = 0: the planner-tool study's stored 64-drone episodes
(experiments/nc/planner_tool/span), which this study's runner replays identically from the call cache (any c = 0 cell
that did not would be run here and replace the stored one). Comparators (stored, same cells): the coupled study's
episodes and its c = 0 sources, loaded by scripts/nc_coupled.py load() (raw-report and state-table coordinators,
threshold drones, Mosaic with neighbour-only and whole-network relay, the greedy and the district-bound planners, the
Argon coordinator; the best local design per cell). Statistics: scripts/nc_span.py (test, holm, mean_ci) as the coupled
study (cluster bootstrap over world instances; the span study's mixed model; Holm within each method over Q1-Q3).

Appends "## The coordinator with a planner tool in coupled districts (pre-registered)" at the end of
experiments/RESULTS_NC.md: the file is re-read just before writing and opened in append mode; if the section is already
there, nothing is written.

  python3 scripts/nc_coupled_tool.py [--boot 10000] [--no-md] [--print] [--out path]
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
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_coupled as AN  # noqa: E402
import nc_coupled_tool_run as T  # noqa: E402
import nc_span as NS  # noqa: E402
from natureswarm.rescueenv import coupled as CW  # noqa: E402

HEAD = "## The coordinator with a planner tool in coupled districts (pre-registered)"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
TOOL = T.TOOL
RAW, TAB, PLAN, DPLAN, THR, MCON, MNET = AN.RAW, AN.TAB, AN.PLAN, AN.DPLAN, AN.THR, AN.MCON, AN.MNET
LOCAL, BEST = AN.LOCAL, AN.BEST
ARGON, PLANNER = AN.ARGON, AN.PLANNER
CHEAP = list(AN.CHEAP)
CS = list(AN.CS)                                  # 0, 0.25, 0.5, 0.75
WORLDS = list(AN.WORLDS)
N = 64
MARGIN = 0.03                                     # SQ6 non-inferiority margin (the planner-tool study's)
MLAB = dict(AN.MLAB)
DLAB = dict(AN.DLAB, **{TOOL: "tool-using coordinator", ARGON: "Argon coordinator"})
f3, s3, pfmt, md_table, civ, verdict = AN.f3, AN.s3, AN.pfmt, AN.md_table, AN.civ, AN.verdict


# ----------------------------------------------------------------------------- data
def load(epis: Path = None, tool_span: Path = None, comparators=None) -> tuple:
    """(al, cl): the coupled study's frame (scripts/nc_coupled.py load()) plus this study's arm: its episodes at every c
    it ran and the planner-tool study's stored 64-drone cells at c = 0 (unless this study ran that cell itself)."""
    epis, tool_span = epis or T.EPIS, tool_span or T.TOOL_SPAN
    al, cl = AN.load() if comparators is None else comparators
    al = al[al.design != TOOL].copy() if len(al) else al
    parts, cparts = [], []
    if epis.exists():
        a2, c2 = AN.load(sources=(("coupled", epis),))
        if len(a2):
            a2 = a2[(a2.design == TOOL) & (a2.n == N)].copy()
            a2["src"] = "ctool"
            parts.append(a2)
            if len(c2):
                cparts.append(c2[(c2.design == TOOL) & (c2.n == N)].assign(src="ctool"))
    if tool_span.exists():
        a3, c3 = AN.load(sources=(("ptool", tool_span),))
        if len(a3):
            a3 = a3[(a3.design == TOOL) & (a3.n == N)].copy()
            ran0 = set()
            if parts:
                x = parts[0]
                ran0 = {(w, m, s) for w, c, m, s in zip(x.world, x.c, x.model, x.seed) if c == 0.0}
            a3 = a3[[(w, m, s) not in ran0 for w, m, s in zip(a3.world, a3.model, a3.seed)]]
            a3["src"] = "ptool"
            parts.append(a3)
            if len(c3):
                c3 = c3[(c3.design == TOOL) & (c3.n == N)]
                c3 = c3[[(w, m, s) not in ran0 for w, m, s in zip(c3.world, c3.model, c3.seed)]]
                cparts.append(c3.assign(src="ptool"))
    if parts:
        tl = pd.concat(parts, ignore_index=True)
        tl["in_call"] = tl["in_coord"]
        al = pd.concat([al, tl], ignore_index=True)
    if cparts:
        cl = pd.concat([cl] + cparts, ignore_index=True)
    return al, cl


# ----------------------------------------------------------------------------- units
def cells(al, c, a, b, value="score", world=None, models=None) -> pd.DataFrame:
    """Per cell (world, model, seed) at 64 drones and coupling c: a - b with the same model (scripts/nc_coupled.py
    cells)."""
    d = AN.cells(al, N, c, a, b, value=value, world=world)
    return d[d.model.isin(models)].reset_index(drop=True) if models else d


def plan_cells(al, c, a=TOOL, ref=PLAN, value="score", world=None, models=None) -> pd.DataFrame:
    """Per cell (world, model, seed): a minus the planner (no model) of the same world instance at the same c (the
    planner enters each instance once per model, as E2 of the planner-tool study)."""
    D = al[(al.design == a) & (al.n == N) & np.isclose(al.c, c) & al.model.isin(models or CHEAP)]
    P = al[(al.design == ref) & (al.model == PLANNER) & (al.n == N) & np.isclose(al.c, c)]
    p = P.groupby(["world", "seed"])[value].mean().to_dict()
    rows = [{"world": r.world, "model": r.model, "seed": int(r.seed), "value": float(getattr(r, value)) -
             float(p[(r.world, r.seed)])} for r in D.itertuples() if (r.world, r.seed) in p
            and (world is None or r.world == world)]
    return pd.DataFrame(rows, columns=["world", "model", "seed", "value"])


def series(al, a, b=None, value="score", world=None, models=None, ref_planner=False) -> pd.DataFrame:
    """Per series (world, model, seed): least-squares slope on c of a - b over every level run (scripts/nc_coupled.py
    series() when every series has at least three levels; with two levels the slope is the difference over the gap).
    ref_planner: b is the planner of the same world instance."""
    if not ref_planner:
        S = AN.series(al, N, a, b, value=value, world=world)
        if len(S):
            return S[S.model.isin(models)].reset_index(drop=True) if models else S
    out = []
    for w in WORLDS:
        if world is not None and w != world:
            continue
        for m in (models or CHEAP):
            for s in sorted(al[(al.world == w) & (al.design == a) & (al.model == m)].seed.unique()):
                cs, ys = [], []
                for c in CS:
                    if ref_planner:
                        d = plan_cells(al, c, a, b or PLAN, value, w, [m])
                    elif b is None:
                        D = al[(al.design == a) & (al.n == N) & np.isclose(al.c, c) & (al.world == w)
                               & (al.model == m)]
                        d = pd.DataFrame({"seed": D.seed, "value": D[value]})
                    else:
                        d = cells(al, c, a, b, value, w, [m])
                    d = d[d.seed == s]
                    if len(d):
                        cs.append(c)
                        ys.append(float(d.value.iloc[0]))
                if len(cs) >= 2:
                    out.append({"world": w, "model": m, "seed": int(s), "value": AN._slope(cs, ys)})
    return pd.DataFrame(out, columns=["world", "model", "seed", "value"])


def argon_cells(al, c) -> pd.DataFrame:
    """Per cell (world, seed) at 64 drones and coupling c: the tool-using coordinator (mean of the three cheap models)
    minus the Argon coordinator (raw reports)."""
    A = al[(al.n == N) & (al.design == RAW) & (al.model == ARGON) & np.isclose(al.c, c)]
    a = A.groupby(["world", "seed"]).score.mean().to_dict()
    t = AN.avg_by_ws(al, N, TOOL)
    rows = [{"world": w, "seed": s, "model": "x", "value": t[(w, cc, s)] - a[(w, s)]}
            for (w, cc, s) in sorted(t) if np.isclose(cc, c) and (w, s) in a]
    return pd.DataFrame(rows, columns=["world", "seed", "model", "value"])


def shift(d, by):
    d = d.copy()
    d["value"] = d["value"] + by
    return d


# ----------------------------------------------------------------------------- tests
def primary(al, B, world=None, tag="") -> list:
    T_ = [("Q1", "c = 0.75: tool-using coordinator minus the best local design > 0", "cells", "greater",
           cells(al, 0.75, TOOL, LOCAL, world=world)),
          ("Q2", "c = 0.75: tool-using coordinator minus the greedy planner < 0", "cells", "less",
           plan_cells(al, 0.75, world=world)),
          ("Q3", "slope on c of the tool-using coordinator minus the best local design > 0", "series", "greater",
           series(al, TOOL, LOCAL, world=world))]
    res = [AN.run_test(d, alt, B) for _, _, _, alt, d in T_]
    pa = NS.holm([r["p_a"] if r else np.nan for r in res])
    pb = NS.holm([r["p_b"] if r else np.nan for r in res])
    return [{"test": i + tag, "text": txt, "unit": u, "alt": alt, "data": d, "r": r, "holm_a": ha, "holm_b": hb,
             "verdict": verdict(ha, hb, r["est"], alt) if r else "not run"}
            for (i, txt, u, alt, d), r, ha, hb in zip(T_, res, pa, pb)]


def secondary(al, B) -> list:
    out = []
    for w in WORLDS:                                                   # SQ1: per world
        for p in primary(al, B, w):
            out.append((f"SQ1-{p['test']}-{w}", f"{w} world: {p['text']}", p["unit"], p["alt"], p["data"]))
    for m in CHEAP:                                                    # SQ2: per model (bootstrap only)
        out.append((f"SQ2-Q1-{MLAB[m]}", f"{MLAB[m]}: c = 0.75, tool-using minus best local design > 0", "cells",
                    "greater", cells(al, 0.75, TOOL, LOCAL, models=[m])))
        out.append((f"SQ2-Q2-{MLAB[m]}", f"{MLAB[m]}: c = 0.75, tool-using minus greedy planner < 0", "cells", "less",
                    plan_cells(al, 0.75, models=[m])))
        out.append((f"SQ2-Q3-{MLAB[m]}", f"{MLAB[m]}: slope on c of tool-using minus best local design > 0",
                    "series", "greater", series(al, TOOL, LOCAL, models=[m])))
    for c in CS[:-1]:                                                  # SQ3: the other levels (two-sided)
        out.append((f"SQ3-LOCAL-c{int(100 * c)}", f"c = {c}: tool-using coordinator minus the best local design "
                    "(two-sided)", "cells", "two", cells(al, c, TOOL, LOCAL)))
        out.append((f"SQ3-PLAN-c{int(100 * c)}", f"c = {c}: tool-using coordinator minus the greedy planner "
                    "(two-sided)", "cells", "two", plan_cells(al, c)))
    out.append(("SQ4-PLAN-slope", "slope on c of the tool-using coordinator minus the greedy planner (two-sided)",
                "series", "two", series(al, TOOL, PLAN, ref_planner=True)))
    out.append(("SQ4-TOOL-slope", "slope on c of the tool-using coordinator's fraction rescued (two-sided)", "series",
                "two", series(al, TOOL, None)))
    for b in (TAB, RAW, THR, MCON, MNET, BEST):                       # SQ5: c = 0.75 against every other arm
        out.append((f"SQ5-{b}", f"c = 0.75: tool-using coordinator minus {DLAB[b]} (two-sided)", "cells", "two",
                    cells(al, 0.75, TOOL, b)))
    out.append((f"SQ5-{DPLAN}", "c = 0.75: tool-using coordinator minus the district-bound planner (two-sided)",
                "cells", "two", plan_cells(al, 0.75, ref=DPLAN)))
    out.append(("SQ6-PLAN-noninf", f"c = 0.75: tool-using coordinator minus the greedy planner > -{MARGIN:.2f} "
                "(non-inferiority)", "cells", "noninf", plan_cells(al, 0.75)))
    for c in (0.75, 0.0):                                              # SQ7: against the Argon coordinator
        out.append((f"SQ7-ARGON-c{int(100 * c)}", f"c = {c}: tool-using coordinator (mean of the three cheap models) "
                    "minus the Argon coordinator (two-sided)", "cells", "two", argon_cells(al, c)))
    out.append(("SQ8-Q1-eff", "c = 0.75, efficiency: tool-using coordinator minus the best local design > 0", "cells",
                "greater", cells(al, 0.75, TOOL, LOCAL, value="auc")))
    out.append(("SQ8-Q2-eff", "c = 0.75, efficiency: tool-using coordinator minus the greedy planner < 0", "cells",
                "less", plan_cells(al, 0.75, value="auc")))
    res = []
    for i, txt, u, alt, d in out:
        if alt == "noninf":
            r = AN.run_test(shift(d, MARGIN), "greater", B) if len(d) >= 2 else None
            if r is not None:
                for k in ("est", "lo", "hi", "lo2", "hi2", "lmm"):
                    r[k] = r[k] - MARGIN
                r["pos"], r["neg"] = int((d.value > -MARGIN).sum()), int((d.value < -MARGIN).sum())
            res.append((i, txt, u, "greater", r, d))
        else:
            res.append((i, txt, u, alt, AN.run_test(d, alt, B), d))
    return res


# ----------------------------------------------------------------------------- the change log
_SITES = {}


def site_districts(kind: str, c: float, seed: int) -> dict:
    """{site id: district} of the world (kind, c, seed) with 64 drones (the world is built, not run)."""
    key = (kind, round(c, 4), seed)
    if key not in _SITES:
        from natureswarm.natureenv.common import DecisionEngine
        m = CW.make(kind, N, CW.PLAN, DecisionEngine(None, "x", base_seed=seed), seed, c)
        _SITES[key] = {s.sid: m.geo.district_of(s.pos) for s in m.sites}
    return _SITES[key]


def tool_log(al) -> pd.DataFrame:
    """One row per order of the tool-using coordinator (the episodes in al): the planner-tool study's change log
    (rescueenv/centre_plus.py TOOL_ROW) with its order-quality rule (scripts/nc_planner_tool.py tool_rows: a site order
    is bad when the drones already on the site cover what its waiting victims can use, so stale orders are bad too),
    joined with the span study's assignment log for the drone's district, and the districts of the proposed and of the
    ordered target (site: the district of the site in this world; search: the district of the area)."""
    D = al[(al.design == TOOL) & (al.n == N) & al.model.isin(CHEAP)]
    out = []
    for r in D.itertuples():
        base = T.EPIS if r.src == "ctool" else T.TOOL_SPAN
        f = base / "rescue" / r.model.replace("/", "_") / f"{r.world_dir}-{N}" / TOOL / f"s{r.seed}.json"
        rec = json.loads(f.read_text())
        sp = rec["result"]["span"]
        cols = sp["tool_cols"]
        dd = {(a[0], a[1], a[2]): a[7] for a in sp["assign"]}
        sd = site_districts(r.world, float(r.c), int(r.seed))
        for x in sp.get("tool", []):
            d = dict(zip(cols, x))
            d.update(world=r.world, c=float(r.c), model=r.model, seed=int(r.seed))
            d["d_dist"] = dd.get((d["t"], d["aid"], d["call"]), -1)
            for p in ("p", "o"):
                k, tg = d[f"{p}_kind"], d[f"{p}_target"]
                d[f"{p}_dist"] = sd.get(tg, -1) if k == "site" else (tg // 16 if k == "search" else -1)
            out.append(d)
    L = pd.DataFrame(out)
    if len(L):
        L["p_bad"] = (L.p_kind == "site") & (L.p_already >= L.p_need)
        L["o_bad"] = (L.o_kind == "site") & (L.o_already >= L.o_need)
        L["novalid"] = L.order == 0
        L["help"] = (L.changed == 1) & L.p_bad & ~L.o_bad
        L["hurt"] = (L.changed == 1) & ~L.p_bad & L.o_bad
        L["neutral"] = (L.changed == 1) & ~L["help"] & ~L["hurt"]
        L["p_xsite"] = (L.p_kind == "site") & (L.p_dist != L.d_dist)
        L["o_xsite"] = (L.o_kind == "site") & (L.o_dist != L.d_dist)
    return L


def summ(g) -> dict:
    k = len(g)
    ps, os_ = g[g.p_kind == "site"], g[g.o_kind == "site"]
    return {"orders": k, "changed": g.changed.mean(), "novalid": g.novalid.mean(), "q_prop": 1 - g.p_bad.mean(),
            "q_eff": 1 - g.o_bad.mean(), "help": int(g["help"].sum()), "hurt": int(g["hurt"].sum()),
            "neutral": int(g["neutral"].sum()), "net": 100 * (g["help"].sum() - g["hurt"].sum()) / k,
            "p_x": ps.p_xsite.mean() if len(ps) else np.nan, "o_x": os_.o_xsite.mean() if len(os_) else np.nan}


# ----------------------------------------------------------------------------- tables
def arm_value(al, design, c, world=None, value="score", models=None):
    if design == ARGON:
        D = al[(al.design == RAW) & (al.model == ARGON) & (al.n == N) & np.isclose(al.c, c)]
        if world is not None:
            D = D[D.world == world]
        return float(D[value].mean()) if len(D) else np.nan
    return AN.arm_value(al, design, N, c, world, value, models)


def arm_ci(al, design, c, world, B, value="score"):
    return AN.arm_ci(al, design, N, c, world, B, value)


ARMS = [TOOL, PLAN, LOCAL, BEST, THR, MCON, MNET, TAB, RAW, DPLAN]


def test_md(P, SEC) -> list:
    L = ["### Pre-registered primary tests (64 drones)", "",
         "One-sided tests. (a) cluster bootstrap over world instances (seeds resampled within world type, models fixed; "
         "10000 resamples). (b) the span study's mixed model (random intercept for the world instance, fixed model "
         "effects, sum-coded world effect), t reference with 4 degrees of freedom. Holm within each method over Q1-Q3. "
         "Q1 and Q3 pair each cell with the best local design of the same model (per cell the higher of threshold "
         "drones and neighbour-only Mosaic); Q2 pairs each cell with the greedy planner of its world instance (no "
         "model). Supported: both Holm-adjusted p values below 0.05 with the estimate in the predicted direction. "
         "Slopes are per unit of c (the change from c = 0 to 0.75 is 0.75 times the slope).", ""]
    rows = []
    for p in P:
        r = p["r"]
        if r is None:
            rows.append([p["test"], p["text"], "-", "-", "-", "-", "-", "-", "-", "-", "-", "not run"])
            continue
        fa = f"{r['pos']} / {r['neg']}" if p["alt"] == "greater" else f"{r['neg']} / {r['pos']}"
        rows.append([p["test"], p["text"], f"{r['units']} {p['unit']}", civ(r["est"], r["lo"], r["hi"]),
                     f"[{s3(r['lo2'])}, {s3(r['hi2'])}]", fa, pfmt(r["p_a"]), pfmt(p["holm_a"]),
                     f"{s3(r['lmm'])} ({f3(r['se'])}), {r['df']}" + (" OLS" if r.get("ols") else ""), pfmt(r["p_b"]),
                     pfmt(p["holm_b"]), p["verdict"]])
    L += md_table(["test", "prediction", "units", "estimate [95% CI]", "two-way CI", "for / against", "p(a)",
                   "Holm p(a)", "model estimate (SE), df", "p(b)", "Holm p(b)", "verdict"], rows)
    L += ["", "### Secondary tests (no correction)", "",
          "Same methods; two-sided where marked (p = twice the smaller one-sided p). SQ2 (one model each) is reported "
          "with the bootstrap only. SQ6 is a non-inferiority test with a margin of 0.03 (the estimate is the "
          "difference; the test is on the difference plus 0.03; for / against count cells above / below -0.03). SQ7 "
          "uses cells (world, seed) with the tool-using coordinator averaged over its three models; method (b) is then "
          "least squares with a sum-coded world effect.", ""]
    rows = []
    for i, txt, u, alt, r, d in SEC:
        if r is None:
            rows.append([i, txt, "-", "-", "-", "-", "-"])
            continue
        fa = (f"{r['pos']} + / {r['neg']} -" if alt == "two" else
              (f"{r['pos']} / {r['neg']}" if alt == "greater" else f"{r['neg']} / {r['pos']}"))
        pb = "-" if i.startswith("SQ2") else pfmt(r["p_b"])
        rows.append([i, txt, f"{r['units']} {u}", civ(r["est"], r["lo"], r["hi"]), fa, pfmt(r["p_a"]), pb])
    L += md_table(["test", "comparison", "units", "estimate [95% CI]", "for / against", "p(a)", "p(b)"], rows)
    L.append("")
    return L


def score_md(al, B) -> list:
    L = ["### Fraction rescued by arm, world and coupling (64 drones)", "",
         "Mean over seeds 0-2 and the three cheap models (planners: no model; Argon: the raw-report coordinator run by "
         "Gemini 4 Argon, c = 0 and 0.75 only). The tool-using coordinator at c = 0 is the planner-tool study's stored "
         "cells (replayed identically through this study's runner). Comparators: the coupled study's episodes and its "
         "c = 0 sources. 'best local design': per cell the higher of threshold drones and neighbour-only Mosaic (same "
         "model); 'best decentralized design' adds whole-network Mosaic. Slope: mean over series (world, model, seed) "
         "of the least-squares slope on c, with its 95% cluster-bootstrap interval.", ""]
    for w in WORLDS:
        L += [f"**{w.capitalize()} world**", ""]
        rows = []
        for d in ARMS + [ARGON]:
            vals = [arm_value(al, d, c, w) for c in CS]
            if d in (PLAN, DPLAN):
                sl = AN.avg_series_one(al, N, d)
                sl = sl[sl.world == w]
            elif d == ARGON:
                sl = pd.DataFrame()
            else:
                sl = series(al, d, None, world=w)
            st = civ(*NS.mean_ci(sl, B)) if len(sl) >= 2 else "-"
            rows.append([DLAB[d]] + [f3(v) for v in vals] + [st])
        L += md_table(["arm", "c = 0", "c = 0.25", "c = 0.5", "c = 0.75", "slope on c [95% CI]"], rows) + [""]
    L += ["**Both worlds (mean of the two worlds), with 95% cluster-bootstrap intervals over world instances**", ""]
    rows = []
    for d in ARMS + [ARGON]:
        vals = []
        for c in CS:
            if d == ARGON:
                v = arm_value(al, ARGON, c)
                vals.append(f3(v))
                continue
            m, lo, hi = arm_ci(al, d, c, None, B)
            vals.append(f"{f3(m)} [{f3(lo)}, {f3(hi)}]")
        rows.append([DLAB[d]] + vals)
    L += md_table(["arm", "c = 0", "c = 0.25", "c = 0.5", "c = 0.75"], rows) + [""]
    L += ["By model (both worlds, mean over seeds):", ""]
    rows = []
    for m in CHEAP:
        for d in (TOOL, LOCAL, BEST, TAB, RAW):
            rows.append([MLAB[m], DLAB[d]] + [f3(arm_value(al, d, c, None, models=[m])) for c in CS])
    rows.append(["no model", DLAB[PLAN]] + [f3(arm_value(al, PLAN, c)) for c in CS])
    L += md_table(["model", "arm", "c = 0", "c = 0.25", "c = 0.5", "c = 0.75"], rows) + [""]
    L += ["Paired differences (fraction rescued) of the tool-using coordinator in the same cell (world, model, seed; "
          "the planners: same world instance), mean with the 95% cluster-bootstrap interval:", ""]
    rows = []
    for w in [None] + WORLDS:
        for lab, fn in (("minus the best local design", lambda c, w: cells(al, c, TOOL, LOCAL, world=w)),
                        ("minus the greedy planner", lambda c, w: plan_cells(al, c, world=w)),
                        ("minus the best decentralized design", lambda c, w: cells(al, c, TOOL, BEST, world=w)),
                        ("minus the state-table coordinator", lambda c, w: cells(al, c, TOOL, TAB, world=w)),
                        ("minus the raw-report coordinator", lambda c, w: cells(al, c, TOOL, RAW, world=w)),
                        ("minus the district-bound planner", lambda c, w: plan_cells(al, c, ref=DPLAN, world=w))):
            vals = []
            for c in CS:
                d = fn(c, w)
                vals.append(civ(*NS.mean_ci(d, B)) if len(d) >= 2 else "-")
            rows.append([w or "both", f"tool-using coordinator {lab}"] + vals)
    L += md_table(["world", "difference", "c = 0", "c = 0.25", "c = 0.5", "c = 0.75"], rows) + [""]
    return L


def cross_md(al, B) -> list:
    """Descriptive: the coupled study's crossover rule for the local designs against the tool-using coordinator."""
    L = ["### Crossovers against the tool-using coordinator (descriptive)", "",
         "The coupled study's crossover rule (scripts/nc_coupled.py crossover): mean difference of each local or "
         "decentralized design minus the tool-using coordinator (models and seeds averaged; both worlds weighted equally "
         "when pooled) at every c; c* is the first coupling at which it reaches 0 (linear interpolation); 'behind at "
         "c = 0' if it is at or below 0 already at c = 0; 'none up to 0.75' if it stays above 0. Shares of 10,000 "
         "cluster-bootstrap resamples that cross, never cross, and trail at c = 0.", ""]
    rows = []
    for w in (None, "simple", "complex"):
        for a in (LOCAL, THR, MCON, MNET):
            x = AN.crossover(al, N, a, TOOL, w, B)
            rows.append([w or "both", f"{DLAB[a]} minus {DLAB[TOOL]}"] + [s3(v) for v in x["curve"]]
                        + [AN.cross_text(x), f"{x.get('p_cross', np.nan):.2f} / {x.get('p_none', np.nan):.2f} / "
                           f"{x.get('p_behind', np.nan):.2f}"])
    L += md_table(["world", "difference", "c = 0", "c = 0.25", "c = 0.5", "c = 0.75", "crossover",
                   "share cross / none / behind"], rows) + [""]
    return L


def change_md(al, LG: pd.DataFrame) -> tuple:
    L = ["### Changes to the planner's proposals", "",
         "From the change log of every order of the tool-using coordinator (the planner-tool study's log and rules). "
         "Changed: a valid order whose effect differs from the proposal. No valid order: the drone followed the "
         "proposal by default. Order quality: the share of orders that are not site assignments to a site whose "
         "waiting victims are already covered by the drones on it (duplicate or stale; judged against the true state at "
         "the moment of assignment; other orders count as good), for the orders in effect and, by the same rule at the "
         "same moment, for the proposals. Among changed orders: help (proposal bad, order good), hurt (proposal good, "
         "order bad), neutral (both good or both bad); net = help - hurt per 100 orders. Cross-district: the share of "
         "site proposals (site orders in effect) whose site lies in another district than the one the drone is in. "
         "Pooled over seeds.", ""]
    if not len(LG):
        return L + ["No episode of the tool-using coordinator.", ""], {}
    out = {}
    rows = []
    for m in CHEAP + [None]:
        for c in CS:
            g = LG[np.isclose(LG.c, c) & ((LG.model == m) if m else True)]
            if not len(g):
                continue
            s = summ(g)
            out[(m, c)] = s
            rows.append([MLAB[m] if m else "all three models", c, f"{s['orders']:,}", f3(s["changed"]),
                         f3(s["novalid"]), f3(s["q_prop"]), f3(s["q_eff"]), s["help"], s["hurt"], s["neutral"],
                         f"{s['net']:+.2f}", f3(s["p_x"]), f3(s["o_x"])])
    L += md_table(["model", "c", "orders", "changed (share)", "no valid order (share)", "quality of proposals",
                   "quality of orders in effect", "help", "hurt", "neutral", "net per 100 orders",
                   "cross-district site proposals", "cross-district site orders in effect"], rows) + [""]
    rows = []
    for w in WORLDS:
        for c in CS:
            g = LG[np.isclose(LG.c, c) & (LG.world == w)]
            if not len(g):
                continue
            s = summ(g)
            out[(w, c)] = s
            rows.append([w, c, f3(s["changed"]), f3(s["q_prop"]), f3(s["q_eff"]), s["help"], s["hurt"],
                         f"{s['net']:+.2f}", f3(s["p_x"]), f3(s["o_x"])])
    L += ["By world (three models pooled):", ""]
    L += md_table(["world", "c", "changed (share)", "quality of proposals", "quality of orders in effect", "help", "hurt",
                   "net per 100 orders", "cross-district site proposals", "cross-district site orders in effect"],
                  rows) + [""]
    # changed orders: where they send drones
    C = LG[LG.changed == 1]
    rows = []
    for c in CS:
        g = C[np.isclose(C.c, c)]
        if not len(g):
            continue
        ps, os_ = g[g.p_kind == "site"], g[g.o_kind == "site"]
        rows.append([c, f"{len(g):,}", f3(len(ps) / len(g)), f3(ps.p_xsite.mean() if len(ps) else np.nan),
                     f3(len(os_) / len(g)), f3(os_.o_xsite.mean() if len(os_) else np.nan)])
    L += ["Changed orders only (three models and both worlds pooled): the share whose proposal was a site and, of "
          "those, the share in another district; the share whose order is a site and, of those, the share in another "
          "district:", ""]
    L += md_table(["c", "changed orders", "proposal a site", "of which cross-district", "order a site",
                   "of which cross-district"], rows) + [""]
    for lab, sel in (("c = 0.75", np.isclose(C.c, 0.75)), ("c > 0, pooled", C.c > 0)):
        g = C[sel]
        if not len(g):
            continue
        k = g.groupby(["p_kind", "o_kind"]).size().sort_values(ascending=False)
        tot = len(g)
        rows = [[f"{a} -> {b}", f"{v:,}", f3(v / tot), f3(g[(g.p_kind == a) & (g.o_kind == b)]["help"].mean()),
                 f3(g[(g.p_kind == a) & (g.o_kind == b)]["hurt"].mean())] for (a, b), v in k.items()]
        L += [f"Kinds of change (proposal kind -> order kind), {lab}, all models and worlds:", ""]
        L += md_table(["change", "orders", "share of changes", "help (share)", "hurt (share)"], rows) + [""]
    rows = []
    for lab, cs in (("c > 0", [x for x in CS if x > 0]), ("c = 0.75", [0.75]), ("all c", CS)):
        pts = []
        for c in cs:
            d = plan_cells(al, c)
            sh = LG[np.isclose(LG.c, c)].groupby(["world", "model", "seed"]).changed.mean().rename("share")
            M = d.merge(sh.reset_index(), on=["world", "model", "seed"])
            if len(M):
                pts.append(M)
        M = pd.concat(pts, ignore_index=True) if pts else pd.DataFrame()
        if len(M) >= 4 and M.share.nunique() > 1:
            rho, p = stats.spearmanr(M.share.to_numpy(float), M.value.to_numpy(float))
            rows.append([lab, len(M), f"{rho:+.3f}", pfmt(p)])
    L += ["Per cell: rank correlation (Spearman) between the share of orders changed and the tool-using coordinator's "
          "fraction rescued minus the planner's (same world instance and c); descriptive:", ""]
    L += md_table(["cells", "n", "rho", "p"], rows) + [""]
    return L, out


def mech_md(al) -> list:
    L = ["### Cross-district work and the hotspots", "",
         "The coupled study's measures (scripts/nc_coupled.py): cross-district site choices (share of site assignments "
         "that send a drone to a site in another district than the one it is in; centres and planners: their orders), "
         "drone-ticks away from the home district, rescue credits earned away from home, and the fraction rescued in "
         "hotspots and in donor districts (from the coupled log: c > 0; the tool-using coordinator's c = 0 cells are "
         "stored span episodes without that log). Means over models (planners: no model), worlds and seeds.", ""]
    rows = []
    for d in (TOOL, PLAN, DPLAN, TAB, RAW, THR, MCON, MNET):
        for key, lab in (("xsite", "cross-district site choices"), ("away", "drone-ticks away from home"),
                         ("credit_away", "rescue credits away from home"), ("hot_rescued", "rescued in hotspots"),
                         ("donor_rescued", "rescued in donor districts"),
                         ("dup_all", "duplicate share of site assignments"),
                         ("stale_all", "stale share of site assignments")):
            vals = [arm_value(al, d, c, None, value=key) for c in CS]
            if not np.any(np.isfinite(vals)):
                continue
            rows.append([DLAB[d], lab] + [f3(v) for v in vals])
    L += md_table(["arm", "measure", "c = 0", "c = 0.25", "c = 0.5", "c = 0.75"], rows) + [""]
    return L


def cost_md(al, cl) -> list:
    L = ["### Tokens, calls and cost", "",
         "Per coordinator call (mean over calls, then over seeds and models): prompt and output tokens (output includes "
         "reasoning), truncated replies; per episode the coordinator calls and the list price (US$; all calls priced "
         "as made; the stored c = 0 cells as they were made).", ""]
    rows = []
    for d in (TOOL, TAB, RAW):
        for key, lab, fmt in (("in_coord", "prompt tokens per call", "{:,.0f}"),
                              ("out_coord", "output tokens per call", "{:,.0f}"),
                              ("trunc_coord", "truncated replies (share)", "{:.3f}"),
                              ("calls", "calls per episode", "{:.1f}"), ("list_price", "list price per episode (US$)",
                                                                         "{:.4f}")):
            vals = [arm_value(al, d, c, None, value=key) for c in CS]
            rows.append([DLAB[d], lab] + [("-" if not np.isfinite(v) else fmt.format(v)) for v in vals])
    L += md_table(["arm", "measure", "c = 0", "c = 0.25", "c = 0.5", "c = 0.75"], rows) + [""]
    rows = []
    for m in CHEAP:
        rows.append([MLAB[m]] + [("-" if not np.isfinite(v) else f"{v:.4f}") for v in
                                 [arm_value(al, TOOL, c, None, value="list_price", models=[m]) for c in CS]])
    L += ["List price per episode of the tool-using coordinator (US$), by model:", ""]
    L += md_table(["model", "c = 0", "c = 0.25", "c = 0.5", "c = 0.75"], rows) + [""]
    return L


def spend_md() -> list:
    rows = T.ledger_rows()
    ep = [r for r in rows if r.get("row") == "episode"]
    fa = [r for r in rows if r.get("row") == "failed_attempt"]
    pr = [r for r in rows if r.get("row") == "process"]
    by = {}
    for r in ep:
        k = (r["model"], r["c"])
        x = by.setdefault(k, {"episodes": 0, "api": 0.0, "list": 0.0, "calls": 0})
        x["episodes"] += 1
        x["api"] += r["api_usd"]
        x["list"] += r["list_usd"]
        x["calls"] += r["calls"]
    L = ["### Spend", "", f"Ledger: experiments/nc/coupled_tool/spend.jsonl. Live API spend US${T.ledger_total():.3f} "
         f"of the US$15 cap: {len(ep)} episode rows, {len(fa)} failed attempts "
         f"(US${sum(r['api_usd'] for r in fa):.3f}); {len(pr)} runner process(es), their clients' API spend "
         f"US${sum(r.get('client_api_usd', 0.0) for r in pr):.3f}.", ""]
    L += md_table(["model", "c", "episodes", "calls", "API spend (US$)", "list price (US$)"],
                  [[MLAB.get(m, m), c, v["episodes"], f"{v['calls']:,}", f"{v['api']:.3f}", f"{v['list']:.3f}"]
                   for (m, c), v in sorted(by.items())])
    L.append("")
    return L


def replay_md() -> list:
    p = T.REPLAY
    if not p.exists():
        return []
    r = json.loads(p.read_text())
    return ["### Replay of c = 0", "", f"Every stored c = 0 cell of the tool-using coordinator with 64 drones "
            f"(planner-tool study) replayed through this study's runner from the call cache (no request): "
            f"{r['identical']} of {r['jobs']} identical (score, curve, counts, mechanism and change logs, choices and "
            f"calls), {r['different']} different, {r['missing']} not replayable.", ""]


def predictions_md(al, CH: dict) -> list:
    """The descriptive predictions MT1-MT3 of the pre-registration (no test)."""
    s75, s0 = CH.get((None, 0.75)), CH.get((None, 0.0))
    L = ["Descriptive predictions (pre-registration section 5; no test):", ""]
    if s75:
        L.append(f"- MT1 (pooled over models and worlds at c = 0.75, changed orders that hurt outnumber those that "
                 f"help): {s75['hurt']} hurt against {s75['help']} help; "
                 f"{'held' if s75['hurt'] > s75['help'] else 'did not hold'}.")
        L.append(f"- MT2 (share of proposals changed at c = 0.75 at most 0.20): {f3(s75['changed'])} "
                 f"(c = 0: {f3(s0['changed']) if s0 else '-'}); {'held' if s75['changed'] <= 0.20 else 'did not hold'}.")
    t75, p75 = arm_value(al, TOOL, 0.75, None, "xsite"), arm_value(al, PLAN, 0.75, None, "xsite")
    if np.isfinite(t75) and np.isfinite(p75):
        L.append(f"- MT3 (the tool-using coordinator's cross-district share of site orders in effect at c = 0.75 above "
                 f"the greedy planner's: the model's changes send drones across districts more often than the "
                 f"proposals do): {f3(t75)} against {f3(p75)}; {'held' if t75 > p75 else 'did not hold'}.")
    return L + [""]


def interpretation(P, SEC) -> list:
    """The reading that section 9 of the pre-registration fixes for each outcome (written before the results)."""
    v = {p["test"]: p for p in P}
    L = []
    q1, q2, q3 = v.get("Q1"), v.get("Q2"), v.get("Q3")
    if q1 and q1["r"]:
        r = q1["r"]
        if q1["verdict"] == "supported":
            t = ("with work crossing districts, an inexpensive model running a centre that uses the planner as a tool "
                 "rescues more than the best local design run by the same model; the local designs' lead over "
                 "inexpensive centres in the coupled worlds, which held at every coupling for the raw-report and "
                 "state-table coordinators, is a property of centres whose language model does its own bookkeeping, "
                 "not of inexpensive centres as such")
        elif r["hi"] < 0:
            t = ("local rules still beat the inexpensive centre even with the tool when the work crosses districts "
                 "(interval wholly below 0); the claim fails in the coupled worlds")
        else:
            t = "the tool-using centre did not detectably beat the best local design when the work crosses districts"
        if q1["verdict"] == "bootstrap only":
            t += " (the bootstrap supports the prediction, the mixed model does not)"
        L.append(f"- Q1 {q1['verdict']}: {t}.")
    if q2 and q2["r"]:
        r = q2["r"]
        if q2["verdict"] == "supported":
            t = ("the inexpensive model's edits cost rescues relative to the planner alone even when the work is "
                 "coupled; the competent part of the tool-using centre is the planner, and the claim reads: an "
                 "inexpensive model can run a centre if a planner keeps the books, at the cost of its own edits")
        elif r["lo"] >= -MARGIN and r["hi"] <= MARGIN:
            t = ("the 95% interval of tool-using minus planner lies inside [-0.03, +0.03]: the model mostly passes the "
                 "plan through and the tool-using centre performs as the planner does")
        elif r["lo"] > 0:
            t = ("tool-using minus planner is above 0 (not predicted; interval wholly above 0): the model's edits add "
                 "value when the work is coupled")
        else:
            t = "no detectable cost of the model's edits relative to the planner alone (estimate and interval above)"
        if q2["verdict"] == "bootstrap only":
            t += " (the bootstrap supports the prediction, the mixed model does not)"
        L.append(f"- Q2 {q2['verdict']}: {t}.")
    if q3 and q3["r"]:
        if q3["verdict"] == "supported":
            t = ("the tool-using centre's lead over the best local design grows with coupling, so the coupling itself "
                 "favours the centre with a planner over local rules")
        elif q3["verdict"] == "bootstrap only":
            t = ("the lead grew with coupling by the bootstrap (Holm p(a) below 0.05) but not by the mixed model "
                 "(Holm p(b) above 0.05), so by the registered criterion its growth is not established; the comparison "
                 "at c = 0.75 (Q1) stands on its own")
        else:
            t = ("no detectable growth of the tool-using centre's lead over the best local design with coupling; the "
                 "comparison at c = 0.75 (Q1) stands on its own")
        L.append(f"- Q3 {q3['verdict']}: {t}.")
    if q1 and q2 and q1["r"] and q2["r"]:
        if q1["verdict"] == "supported" and q2["verdict"] == "supported":
            t = ("the inexpensive model can run a centre that beats local rules when work crosses districts if a "
                 "planner keeps the books, but the planner alone does better still")
        elif q1["verdict"] == "supported":
            t = ("the inexpensive model can run a centre that beats local rules when work crosses districts if a "
                 "planner keeps the books, with no detectable cost of its edits")
        else:
            t = ("the claim that an inexpensive model can run a centre if a planner keeps the books does not extend "
                 "to work that crosses districts")
        L.append(f"- Joint reading: {t}.")
    sec = {i: r for i, _, _, _, r, _ in SEC}
    r = sec.get("SQ7-ARGON-c75")
    if r is not None:
        if r["hi"] < 0:
            t = ("a frontier model reading raw reports still rescues more than the inexpensive models with the planner "
                 "(interval wholly below 0)")
        elif r["lo"] > 0:
            t = "the inexpensive models with the planner rescue more than the frontier coordinator reading raw reports"
        else:
            t = "the inexpensive models with the planner are not detectably behind the frontier coordinator"
        L.append(f"- SQ7 (Argon, c = 0.75): {t}.")
    return L


def summary(al, P, SEC, CH) -> list:
    parts = []
    for p in P:
        r = p["r"]
        if r:
            parts.append(f"{p['test']} {civ(r['est'], r['lo'], r['hi'])} ({p['verdict']}; Holm p(a) "
                         f"{pfmt(p['holm_a'])}, p(b) {pfmt(p['holm_b'])})")
    lines = ["### Summary", "", "Pre-registered primary tests (64 drones): " + "; ".join(parts) + "."]
    for w in WORLDS + [None]:
        lab = f"the {w} world" if w else "both worlds (mean of the two worlds)"
        lines.append(f"With 64 drones in {lab}, at c = 0 and c = 0.75 (mean of the three cheap models; planners: no "
                     "model): " + "; ".join(f"{DLAB[d]} {f3(arm_value(al, d, 0.0, w))} and "
                                           f"{f3(arm_value(al, d, 0.75, w))}"
                                           for d in (TOOL, PLAN, LOCAL, BEST, TAB, RAW, ARGON)) + ".")
    sec = {i: r for i, _, _, _, r, _ in SEC}
    if sec.get("SQ7-ARGON-c75") is not None:
        r = sec["SQ7-ARGON-c75"]
        lines.append(f"Tool-using coordinator minus the Argon coordinator at c = 0.75 (secondary, two-sided): "
                     f"{civ(r['est'], r['lo'], r['hi'])} (p(a) {pfmt(r['p_a'])}, p(b) {pfmt(r['p_b'])}).")
    s75, s0 = CH.get((None, 0.75)), CH.get((None, 0.0))
    if s75:
        lines.append(f"Share of the planner's proposals changed: {f3(s0['changed']) if s0 else '-'} at c = 0 and "
                     f"{f3(s75['changed'])} at c = 0.75 (pooled over models and worlds); at c = 0.75 {s75['help']} "
                     f"changed orders helped and {s75['hurt']} hurt by the order-quality rule (net "
                     f"{s75['net']:+.2f} per 100 orders); cross-district site orders in effect "
                     f"{f3(arm_value(al, TOOL, 0.75, None, 'xsite'))} against the planner's "
                     f"{f3(arm_value(al, PLAN, 0.75, None, 'xsite'))}.")
    lines.append(f"Live API spend US${T.ledger_total():.3f} of the US$15 cap.")
    lines += ["", "Interpretation fixed in the pre-registration (section 9):", ""] + interpretation(P, SEC)
    lines.append("")
    return lines


def header() -> list:
    return [HEAD, "",
            "Pre-registered in paper_nc/notes/prereg_coupled_tool.md (committed and pushed before any language-model "
            "episode; time and commit in its section 11). Code: scripts/nc_coupled_tool_run.py (runner; a thin wrapper "
            "that runs the registered centre-tool class of rescueenv/centre_plus.py in the registered coupled worlds of "
            "rescueenv/coupled.py through the span runner's code path), scripts/nc_coupled_tool.py (this analysis, "
            "reusing scripts/nc_coupled.py and scripts/nc_span.py), tests/test_coupled_tool.py; episodes in "
            "experiments/nc/coupled_tool/episodes.", "",
            "Design. The arm is the planner-tool study's tool-using coordinator (the state-table coordinator that reads "
            "the greedy planner's proposed assignment, computed on the same table, and may accept it or change any "
            "order; a drone without a valid order follows the proposal; the same prompts, reply budget and engine "
            "settings), run by Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite and gpt-oss 20B in the coupled study's "
            "worlds with 64 drones (8 districts; hotspots B1 and C2; a fraction c of every donor district's victims "
            "moved into its hotspot), both worlds, c = 0, 0.25, 0.5 and 0.75, seeds 0-2. c = 0: the planner-tool "
            "study's stored cells (replayed identically through this runner). Comparators: the coupled study's stored "
            "episodes in the same cells.", ""]


def files_md() -> list:
    return ["### Files", "",
            "- paper_nc/notes/prereg_coupled_tool.md (pre-registration and amendments)",
            "- scripts/nc_coupled_tool_run.py, scripts/nc_coupled_tool.py, tests/test_coupled_tool.py",
            "- experiments/nc/coupled_tool/episodes (episodes; decision logs gzipped, not tracked), "
            "experiments/nc/coupled_tool/spend.jsonl (ledger), experiments/nc/coupled_tool/dry_run.json, "
            "experiments/nc/coupled_tool/replay_c0.json (c = 0 replay)", ""]


def build(B: int, data=None) -> tuple:
    al, cl = data if data is not None else load()
    P = primary(al, B)
    SEC = secondary(al, B)
    LG = tool_log(al)
    CL, CH = change_md(al, LG)
    L = (header() + summary(al, P, SEC, CH) + test_md(P, SEC) + score_md(al, B) + cross_md(al, B) + CL
         + predictions_md(al, CH) + mech_md(al) + cost_md(al, cl) + spend_md() + replay_md() + files_md())
    return "\n".join(L).rstrip() + "\n", {"al": al, "cl": cl, "P": P, "SEC": SEC, "LG": LG, "CH": CH}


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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        md, _ = build(a.boot)
    if a.out:
        Path(a.out).write_text(md)
    if a.print:
        print(md)
    if not a.no_md:
        append(md)


if __name__ == "__main__":
    main()
