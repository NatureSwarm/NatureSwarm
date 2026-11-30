#!/usr/bin/env python3
"""Analysis of the information-load study (D) and the capable-centre stress study (E)
(registrations/prereg_info_load.md).

Study D: Mosaic with contact relay (experiments/nc/info_load/span) against the span study's stored episodes on the same
cells (experiments/nc/span): Mosaic with network relay (roost-v1), the coordinator, bee, threshold2. Primary D1-D3 (Holm
within each method) with the span study's statistics (scripts/nc_span.py: load, series_slopes, cells, test, mean_ci,
exponent, holm). Study E: the Gemini 4 Argon coordinator (experiments/nc/info_load/stress) on nest-k7-liars / static
(E1), rescue-basefail / clustered (E2) and the realistic-constraint layer (E3), against the stored cheap coordinators;
E1a-E3b (Holm over the tests run) with the evolution study's per-seed tests (scripts/nc_evo_regimes.py one_sided, ci)
and, for E3, scripts/nc_span.py test with the mission as the world type.

Appends "## Information load and a capable centre under stress" to experiments/RESULTS_NC.md (re-read just before;
append only): --part d appends the section with study D; --part e appends study E below it (the section must then be
the last one). --replace-own replaces this script's own section when it is the last one. Draws
paper_nc/figures/fig_info_load.pdf/png.

  python3 scripts/nc_info_load.py --part d [--boot 10000] [--no-md] [--no-fig] [--print]
  python3 scripts/nc_info_load.py --part e
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_evo_regimes as AN  # noqa: E402
import nc_info_load_run as NC  # noqa: E402
import nc_span as NS  # noqa: E402  (sets the working directory to the repository root)
import nc_strong_checks_run as SC  # noqa: E402

HEAD = "## Information load and a capable centre under stress"
E_MARK = "### Study E: summary"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
FIG = fig_out() / "fig_info_load"
CON, NET = NC.CONTACT, NC.SPAN_MOSAIC
ARGON, ALAB = NC.ARGON, "Gemini 4 Argon"
CHEAP = list(NC.CHEAP)
MLAB = dict(NS.MLABEL, **{ARGON: ALAB})
SIZES = list(NC.SIZES)
DLAB = {CON: "Mosaic, contact relay", NET: "Mosaic, network relay", "hierarchy": "coordinator", "bee": "bee",
        "threshold2-v2": "threshold2", "solitary": "solitary", "hierarchy2": "two-level coordinator"}
PANEL = [CON, NET, "hierarchy", "threshold2-v2", "bee", "solitary", "hierarchy2"]
CHEAP_DIRS = {"gemini-2.5-flash-lite": "gemini-2.5-flash-lite", "gemini-3.1-flash-lite": "gemini-3.1-flash-lite",
              "or/openai/gpt-oss-20b": "or_openai_gpt-oss-20b"}
TRUNC = ("MAX_TOKENS", "length")
f3, s3, pfmt, md_table = AN.f3, AN.s3, AN.pfmt, AN.md_table


def civ(m, lo, hi, sign=True):
    f = s3 if sign else f3
    return f"{f(m)} [{f(lo)}, {f(hi)}]"


def verdict(ha, hb):
    if ha is None or not np.isfinite(ha):
        return "-"
    return "supported" if (ha < 0.05 and hb < 0.05) else ("bootstrap only" if ha < 0.05 else "not supported")


def for_against(r, alt):
    if r.get("pos") is None:
        return "-"
    return f"{r['pos']} / {r['neg']}" if alt == "greater" else f"{r['neg']} / {r['pos']}"


# ----------------------------------------------------------------------------- study D: data
def load_d(d_dir: Path = None, span_dir: Path = None, strong_dir: Path = None):
    """(all designs in one frame: the span study's stored episodes and this study's contact Mosaic; the Argon
    coordinator of check A) via scripts/nc_span.py load()."""
    keep = NS.DATA
    try:
        NS.DATA = d_dir or NC.D_OUT
        ddf, _ = NS.load()
        NS.DATA = span_dir or keep
        df, cl = NS.load()
        NS.DATA = strong_dir or SC.A_OUT
        adf, _ = NS.load()
    finally:
        NS.DATA = keep
    frames = []
    if len(df):
        frames.append(df[(df.env == "rescue") & df.model.isin(CHEAP)])
    if len(ddf):
        frames.append(ddf[(ddf.env == "rescue") & ddf.model.isin(CHEAP) & (ddf.design == CON)])
    al = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(adf):
        adf = adf[(adf.env == "rescue") & (adf.model == ARGON) & (adf.design == "hierarchy")].copy()
    for f in (al, adf):
        if len(f):
            f["tok_call"] = f.in_tok / f.calls.clip(lower=1)
            f["l2tok"] = np.log2(f.in_drone.where(f.in_drone > 0))
            f["list_price"] = [NC.list_cost(m, i, o) for m, i, o in zip(f.model, f.in_tok, f.out_tok)]
    return al, adf


def d_tests(al: pd.DataFrame, B: int) -> dict:
    s1 = NS.series_slopes(al, CON, NET)
    c2 = NS.cells(al, CON, NET, "rescue", n=128)
    s3_ = NS.series_slopes(al, CON, NET, value="l2tok")
    tests = [("D1", "slope per doubling of contact minus network Mosaic (fraction rescued) > 0", "series", "greater",
              NS.test(s1, "greater", B) if len(s1) >= 2 else None),
             ("D2", "128 drones: contact minus network Mosaic (fraction rescued), both worlds > 0", "cells", "greater",
              NS.test(c2.drop(columns=["n"]), "greater", B) if len(c2) >= 2 else None),
             ("D3", "prompt-token exponent in N of contact minus network Mosaic < 0", "series", "less",
              NS.test(s3_, "less", B) if len(s3_) >= 2 else None)]
    pa = NS.holm([t[4]["p_a"] if t[4] else np.nan for t in tests])
    pb = NS.holm([t[4]["p_b"] if t[4] else np.nan for t in tests])
    P = [{"test": i, "text": txt, "unit": u, "alt": alt, "r": r, "holm_a": ha, "holm_b": hb,
          "verdict": verdict(ha, hb) if r else "not run"} for (i, txt, u, alt, r), ha, hb in zip(tests, pa, pb)]
    return {"P": P, "s1": s1, "c2": c2, "s3": s3_}


def d_secondary(al: pd.DataFrame, B: int) -> list:
    out = []
    for w in ("simple", "complex"):
        c = NS.cells(al, CON, NET, "rescue", world=w, n=128)
        out.append((f"SD1-D2-{w}", f"128 drones, {w} world: contact minus network > 0", "cells", "greater",
                    NS.test(c.drop(columns=["n"]), "greater", B) if len(c) >= 2 else None))
        s = NS.series_slopes(al, CON, NET)
        s = s[s.world == w]
        out.append((f"SD1-D1-{w}", f"{w} world: slope per doubling of contact minus network > 0", "series", "greater",
                    NS.test(s, "greater", B) if len(s) >= 2 else None))
    s = NS.series_slopes(al, CON, NET, value="auc")
    out.append(("SD2-D1", "efficiency: slope per doubling of contact minus network > 0", "series", "greater",
                NS.test(s, "greater", B) if len(s) >= 2 else None))
    c = NS.cells(al, CON, NET, "rescue", n=128, value="auc")
    out.append(("SD2-D2", "efficiency, 128 drones: contact minus network > 0", "cells", "greater",
                NS.test(c.drop(columns=["n"]), "greater", B) if len(c) >= 2 else None))
    return out


def two_sided(d: pd.DataFrame, B: int) -> tuple:
    """Estimate, interval and two-sided p values (both methods) of a mean of series slopes or cells."""
    if len(d) < 2:
        return None
    g, l_ = NS.test(d, "greater", B), NS.test(d, "less", B)
    return g, min(1.0, 2 * min(g["p_a"], l_["p_a"])), min(1.0, 2 * min(g["p_b"], l_["p_b"]))


# ----------------------------------------------------------------------------- study D: markdown
def by_size(al, design, w=None, value="score", model=None):
    D = al[al.design == design]
    if w is not None:
        D = D[D.world == w]
    if model is not None:
        D = D[D.model == model]
    return [D[D.n == n][value].mean() if len(D[D.n == n]) else np.nan for n in SIZES]


def d_markdown(al, adf, T, SEC, B) -> list:
    L = []
    n_ep = int((al.design == CON).sum())
    L += [("Pre-registered in paper_nc/notes/prereg_info_load.md (written 2026-11-03 21:05 UTC and pushed before any "
           "language-model episode; amendments and deviations in its section 9). Code: scripts/nc_info_load_run.py "
           "(runner; it reuses the span runner's episode() and the evolution study's span Mosaic class), "
           "scripts/nc_info_load.py (this analysis), tests/test_info_load.py (rule-based and call-cache replays); "
           "episodes in experiments/nc/info_load; spend ledger experiments/nc/info_load/spend.jsonl. The roost is "
           "called Mosaic."), "",
          ("Study D (information load in teams of cheap models). Mosaic with contact relay (records pass only between "
           "drones in direct radio range, one hop per tick; the evolution study's gene mos_relay = contact, key "
           f"{CON}) in the span-of-control worlds, identical to the span study's Mosaic (roost-v1, network relay; key "
           "mosaic-11101-net-f0 = E.NAMED_KEY['mosaic']) in every other respect: simple and complex worlds, 8 to 128 "
           "drones in N / 8 districts, the base station network reaching every drone, Gemini 2.5 Flash-Lite, Gemini "
           "3.1 Flash-Lite and gpt-oss 20B, seeds 0-2, the span study's engine settings. With network relay the same "
           "code path replays stored span-study roost-v1 episodes exactly from the call cache, and with contact relay "
           "the evolution study's stored R1 contact episode (tests). Comparators: the span study's stored episodes of "
           f"the same world, size, model and seed (experiments/nc/span). Contact episodes: {n_ep}."), ""]
    # ---- summary
    P = {t["test"]: t for t in T["P"]}
    sm = []
    for w in ("simple", "complex"):
        c, n_ = by_size(al, CON, w), by_size(al, NET, w)
        h, t2 = by_size(al, "hierarchy", w), by_size(al, "threshold2-v2", w)
        sm.append(f"In the {w} world Mosaic with contact relay rescued {f3(c[0])} with 8 drones and {f3(c[-1])} with "
                  f"128 (network relay {f3(n_[0])} and {f3(n_[-1])}; coordinator {f3(h[0])} and {f3(h[-1])}; "
                  f"threshold2 {f3(t2[0])} and {f3(t2[-1])}).")
    pr = []
    for k in ("D1", "D2", "D3"):
        t = P[k]
        if t["r"] is None:
            pr.append(f"{k} not run")
            continue
        pr.append(f"{k} {civ(t['r']['est'], t['r']['lo'], t['r']['hi'])} ({t['verdict']}; Holm p(a) "
                  f"{pfmt(t['holm_a'])}, p(b) {pfmt(t['holm_b'])})")
    tk = {d: by_size(al, d, None, "in_drone") for d in (CON, NET)}
    tk["hierarchy"] = by_size(al, "hierarchy", None, "in_coord")
    L += ["### Study D: summary", "",
          ("Pre-registered primary predictions: " + "; ".join(pr) + ". D1: slope per doubling of contact minus network "
           "Mosaic (fraction rescued); D2: contact minus network with 128 drones, both worlds; D3: contact's "
           "prompt-token exponent in N minus network's. " + " ".join(sm) +
           f" Prompt tokens per drone call, 8 to 128 drones (mean over worlds and models): contact {tk[CON][0]:.0f} to "
           f"{tk[CON][-1]:.0f}, network {tk[NET][0]:.0f} to {tk[NET][-1]:.0f} (the coordinator: {tk['hierarchy'][0]:.0f} "
           f"to {tk['hierarchy'][-1]:.0f} per call)."), ""]
    # ---- scores by size
    L += ["### Study D: fraction rescued by team size", "",
          "Mean over models and seeds 0-2 on the same cells. Slope: mean over series (model, seed) of the least-squares "
          "slope on log2(N / 8), per doubling, with the 95% cluster-bootstrap interval (seeds resampled within world "
          "type, models fixed). The Argon coordinator of the strong checks (check A; 8, 32, 64 and 128 drones) is "
          "context.", ""]
    for w in ("simple", "complex"):
        rows = []
        for d in PANEL:
            ss = NS.series_slopes(al[al.world == w], d, None)
            rows.append([DLAB[d], "mean of the three models"] + NS.fmtrow(by_size(al, d, w))
                        + [NS.slope_ci(ss, B), *NS.fmtrow([by_size(al, d, w, "auc")[0], by_size(al, d, w, "auc")[-1]])])
            if d in (CON, NET):
                for m in CHEAP:
                    rows.append([DLAB[d], MLAB[m]] + NS.fmtrow(by_size(al, d, w, model=m)) + ["", "", ""])
        if len(adf):
            v = [adf[(adf.world == w) & (adf.n == n)].score.mean() if len(adf[(adf.world == w) & (adf.n == n)])
                 else np.nan for n in SIZES]
            rows.append([f"coordinator ({ALAB}, check A)", ALAB] + NS.fmtrow(v) + ["", "", ""])
        L += [f"**{NS.WLABEL[w].capitalize()}**", ""]
        L += md_table(["design", "model"] + [f"{n} drones" for n in SIZES]
                      + ["slope per doubling [95% CI]", "efficiency, 8", "efficiency, 128"], rows) + [""]
    # ---- primary tests
    L += ["### Study D: pre-registered primary tests", "",
          "One-sided tests. (a) cluster bootstrap over world instances (seeds resampled within world type, models fixed; "
          f"{B} resamples). (b) the span study's mixed model (random intercept for the world instance; fixed model "
          "effects and a sum-coded world effect; least squares when the mixed model does not fit), t reference with 4 "
          "degrees of freedom. Holm within each method over D1-D3. Supported: both Holm-adjusted p values below 0.05.",
          ""]
    rows = []
    for t in T["P"]:
        r = t["r"]
        if r is None:
            rows.append([t["test"], t["text"], "-", "-", "-", "-", "-", "-", "-", "-", "not run"])
            continue
        rows.append([t["test"], t["text"], f"{r['units']} {t['unit']}", civ(r["est"], r["lo"], r["hi"]),
                     f"[{s3(r['lo2'])}, {s3(r['hi2'])}]", for_against(r, t["alt"]), pfmt(r["p_a"]), pfmt(t["holm_a"]),
                     f"{s3(r['lmm'])} ({r['se']:.3f}){' OLS' if r['ols'] else ''}, {r['df']}", pfmt(r["p_b"]),
                     pfmt(t["holm_b"]), t["verdict"]])
    L += md_table(["test", "prediction", "units", "estimate [95% CI]", "two-way CI", "for / against", "p(a)", "Holm p(a)",
                   "model estimate (SE), df", "p(b)", "Holm p(b)", "verdict"], rows) + [""]
    # ---- secondary tests
    L += ["### Study D: secondary tests (no correction)", "", "Same methods; per world the t reference has 2 degrees "
          "of freedom.", ""]
    rows = []
    for i, txt, u, alt, r in SEC:
        if r is None:
            rows.append([i, txt, "-", "-", "-", "-", "-", "-"])
            continue
        rows.append([i, txt, f"{r['units']} {u}", civ(r["est"], r["lo"], r["hi"]), for_against(r, alt), pfmt(r["p_a"]),
                     f"{s3(r['lmm'])} ({r['se']:.3f}), {r['df']}", pfmt(r["p_b"])])
    for m in CHEAP:                                # per model: bootstrap only
        sub = al[al.model == m]
        s = NS.series_slopes(sub, CON, NET)
        c = NS.cells(sub, CON, NET, "rescue", n=128)
        rows.append([f"SD1-D1-{MLAB[m]}", f"slope of contact minus network, {MLAB[m]}", f"{len(s)} series",
                     civ(*NS.mean_ci(s, B)) if len(s) else "-", "-", "-", "-", "-"])
        rows.append([f"SD1-D2-{MLAB[m]}", f"128 drones: contact minus network, {MLAB[m]}", f"{len(c)} cells",
                     civ(*NS.mean_ci(c, B)) if len(c) else "-", "-", "-", "-", "-"])
    L += md_table(["test", "prediction", "units", "estimate [95% CI]", "for / against", "p(a)",
                   "model estimate (SE), df", "p(b)"], rows) + ["", "Per-model rows: bootstrap intervals only.", ""]
    # ---- differences by size
    L += ["### Study D: contact Mosaic against network Mosaic, the coordinator and threshold2, by size", "",
          "Mean paired difference in the same cell (world, N, model, seed) with the 95% cluster-bootstrap interval "
          "(SD3, SD4).", ""]
    rows = []
    for w in ("simple", "complex"):
        for b, lab in ((NET, "contact minus network Mosaic"), ("hierarchy", "contact Mosaic minus coordinator"),
                       ("threshold2-v2", "contact Mosaic minus threshold2"), ("bee", "contact Mosaic minus bee")):
            row = [w, lab]
            for n in SIZES:
                c = NS.cells(al, CON, b, "rescue", world=w, n=n)
                row.append(civ(*NS.mean_ci(c.drop(columns=["n"]), B)) if len(c) else "-")
            rows.append(row)
    L += md_table(["world", "comparison"] + [f"{n} drones" for n in SIZES], rows) + [""]
    rows = []
    for b, lab in (("hierarchy", "contact Mosaic minus coordinator"), ("threshold2-v2", "contact Mosaic minus threshold2"),
                   (NET, "contact minus network Mosaic")):
        s = NS.series_slopes(al, CON, b)
        r = two_sided(s, B)
        if r is None:
            continue
        g, pa2, pb2 = r
        rows.append([lab, f"{len(s)}", civ(g["est"], g["lo"], g["hi"]), pfmt(pa2), pfmt(pb2)])
    L += ["Slopes per doubling of the difference (both worlds; two-sided p values):", ""]
    L += md_table(["difference", "series", "slope per doubling [95% CI]", "two-sided p(a)", "two-sided p(b)"], rows) + [""]
    # ---- mechanism
    L += ["### Study D: information load and mechanism", "",
          "Mean over worlds, models and seeds. Prompt and output tokens per call: drone calls (the coordinator: its "
          "calls). Duplicate, stale and cross-district shares of the site assignments a design makes (own choices of "
          "the drones; the coordinator's orders). Exponent: slope of log prompt tokens per call on log N, mean over "
          "series, 95% cluster-bootstrap interval (SD5).", ""]
    rows = []
    for d in (CON, NET, "hierarchy", "bee", "threshold2-v2"):
        coord = d == "hierarchy"
        tokv = "in_coord" if coord else "in_drone"
        meas = [("prompt tokens per call", tokv, "{:.0f}"), ("output tokens per call", "out_coord" if coord else "out_drone",
                                                               "{:.0f}"),
                ("duplicate share", "dup_ord" if coord else "dup_own", "{:.3f}"),
                ("stale share", "stale_ord" if coord else "stale_own", "{:.3f}"),
                ("cross-district share", "far_ord" if coord else "far_own", "{:.3f}"),
                ("calls per episode", "calls", "{:.0f}")]
        for lab, v, fmt in meas:
            ex = ""
            if lab == "prompt tokens per call":
                e = NS.exponent(al, d, v)
                ex = NS.slope_ci(e, B) if len(e) else "-"
            rows.append([DLAB[d], lab] + NS.fmtrow(by_size(al, d, None, v), fmt) + [ex])
    L += md_table(["design", "measure"] + [str(n) for n in SIZES] + ["exponent in N [95% CI]"], rows) + [""]
    e_c = NS.exponent(al, CON, "in_drone")
    m1 = NS.mean_ci(e_c, B) if len(e_c) else (np.nan,) * 3
    dup = by_size(al, CON, None, "dup_own")[-1], by_size(al, NET, None, "dup_own")[-1]
    far = by_size(al, CON, None, "far_own")[-1], by_size(al, NET, None, "far_own")[-1]
    L += ["Descriptive mechanism predictions:", "",
          f"- MD1: contact Mosaic's prompt-token exponent in N below 0.35: {civ(*m1)} "
          f"({'held' if m1[0] < 0.35 else 'did not hold'}).",
          f"- MD2: with 128 drones the duplicate share of contact's own site choices below network's: {f3(dup[0])} "
          f"against {f3(dup[1])} ({'held' if dup[0] < dup[1] else 'did not hold'}).",
          f"- MD3: with 128 drones contact's cross-district share below network's: {f3(far[0])} against {f3(far[1])} "
          f"({'held' if far[0] < far[1] else 'did not hold'}).", ""]
    # ---- SD7 panel
    L += ["### Study D: fraction rescued against input tokens per call (SD7, descriptive)", "",
          "One point per design, world and size (mean over models and seeds): input tokens per call (all calls of the "
          "episode) / fraction rescued.", ""]
    rows, pts = [], []
    for d in PANEL:
        for w in ("simple", "complex"):
            tok, sc = by_size(al, d, w, "tok_call"), by_size(al, d, w)
            rows.append([DLAB[d], w] + [f"{t:.0f} / {s:.3f}" if np.isfinite(t) and np.isfinite(s) else "-"
                                         for t, s in zip(tok, sc)])
            pts += [(t, s) for t, s in zip(tok, sc) if np.isfinite(t) and np.isfinite(s)]
    if len(adf):
        for w in ("simple", "complex"):
            row = [f"coordinator ({ALAB}, check A)", w]
            for n in SIZES:
                g = adf[(adf.world == w) & (adf.n == n)]
                row.append(f"{g.tok_call.mean():.0f} / {g.score.mean():.3f}" if len(g) else "-")
            rows.append(row)
    L += md_table(["design", "world"] + [f"{n} drones" for n in SIZES], rows) + [""]
    if len(pts) > 3:
        rho, p = stats.spearmanr([x[0] for x in pts], [x[1] for x in pts])
        L += [f"Spearman's rank correlation of fraction rescued with input tokens per call over the {len(pts)} "
              f"cheap-model points: rho {rho:+.3f} (p = {pfmt(p)}; descriptive, points are not independent).", ""]
    # ---- SD8: contact Mosaic against the Argon coordinator
    if len(adf):
        L += [f"### Study D: contact Mosaic with cheap models against the {ALAB} coordinator (SD8, descriptive)", "",
              f"Per cell (world, seed): contact Mosaic (each cheap model, and their mean) minus the {ALAB} coordinator "
              "of check A, mean over seeds with the 95% bootstrap interval over the cells of both worlds (seeds "
              "resampled within world type); list price per episode (US$).", ""]
        rows = []
        for n in sorted(adf.n.unique()):
            for m in [None] + CHEAP:
                diffs, cc = [], []
                for w in ("simple", "complex"):
                    for s in NC.SEEDS:
                        a = adf[(adf.world == w) & (adf.n == n) & (adf.seed == s)]
                        c = al[(al.design == CON) & (al.world == w) & (al.n == n) & (al.seed == s)]
                        if m is not None:
                            c = c[c.model == m]
                        if len(a) and len(c) and (m is not None or c.model.nunique() == len(CHEAP)):
                            diffs.append({"world": w, "seed": s, "model": "x",
                                          "value": float(c.score.mean() - a.score.iloc[0])})
                            cc.append(c.list_price.mean())
                dd = pd.DataFrame(diffs)
                ac = adf[adf.n == n]
                rows.append([n, "mean of the three models" if m is None else MLAB[m],
                             f3(al[(al.design == CON) & (al.n == n) & ((al.model == m) if m else True)].score.mean()),
                             f3(ac.score.mean()), civ(*NS.mean_ci(dd, B)) if len(dd) else "-",
                             f"{np.mean(cc):.3f}" if cc else "-", f"{ac.list_price.mean():.3f}"])
        L += md_table(["drones", "contact Mosaic model", "contact Mosaic", f"{ALAB} coordinator",
                       "contact minus Argon [95% CI]", "contact US$ per episode", "Argon US$ per episode"], rows) + [""]
    # ---- cost
    L += ["### Study D: calls, tokens and cost", "",
          "List price from the episode's tokens at the models' list prices (marsi/llm.py PRICES_PER_M); API spend: the "
          "uncached calls' cost recorded with each episode (Gemini: list price; OpenRouter: the reported cost). Network "
          "Mosaic: the span study's stored episodes (list price of the same tokens).", ""]
    rows = []
    for m in CHEAP:
        for d in (CON, NET):
            D = al[(al.design == d) & (al.model == m)]
            rows.append([MLAB[m], DLAB[d]] + [f"{D[D.n == n].list_price.mean():.3f}" if len(D[D.n == n]) else "-"
                                               for n in SIZES]
                        + [f"{D.api_cost.sum():.2f}" if d == CON else "-",
                           f"{D.wall.mean():.0f}" if len(D) else "-"])
    L += md_table(["model", "design", "8", "16", "32", "64", "128", "API spend, all episodes (US$)", "mean wall time (s)"],
                  rows) + [""]
    D = al[al.design == CON]
    L += [f"Contact episodes: {len(D)}; calls {int(D.calls.sum()):,}; input tokens {int(D.in_tok.sum()):,}; output "
          f"tokens {int(D.out_tok.sum()):,}; truncated drone replies {np.nanmean(D.trunc_drone):.4f} of calls; parse "
          f"failures {int(D.parse_fail.sum())}; list price US${D.list_price.sum():.2f}; API spend recorded with the "
          f"episodes US${D.api_cost.sum():.2f}; ledger (study D) US${NC.ledger_total('D'):.2f}.", ""]
    return L


# ----------------------------------------------------------------------------- study E: data
def _rec(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def _side(job):
    p = NC.e_path(job).with_suffix(".calls.json")
    return json.loads(p.read_text()) if p.exists() else None


def nest_path(model_dir, mission, org, s):
    if mission == "nest-k7-static" and s < 3:
        return ROOT / "experiments/nc/main" / model_dir / mission / org / f"s{s}.json"
    return ROOT / "experiments/nc/targeted" / model_dir / mission / org / f"s{s}.json"


def e1_data():
    rows = []
    for s in NC.E1_SEEDS:
        a = {m: _rec(NC.e_path(("e1", m, s))) for m in NC.E1_MISSIONS}
        if all(a.values()):
            rows.append({"who": "argon", "model": ARGON, "org": "hierarchy", "seed": s,
                         "static": a["nest-k7-static"]["result"]["score"], "liars": a["nest-k7-liars"]["result"]["score"],
                         "promoted": float(a["nest-k7-liars"]["result"].get("target_chosen") or 0.0)})
        for m, md in CHEAP_DIRS.items():
            for org in ("hierarchy", "bee"):
                b = {x: _rec(nest_path(md, x, org, s)) for x in NC.E1_MISSIONS}
                if all(b.values()):
                    rows.append({"who": "cheap", "model": m, "org": org, "seed": s,
                                 "static": b["nest-k7-static"]["result"]["score"],
                                 "liars": b["nest-k7-liars"]["result"]["score"],
                                 "promoted": float(b["nest-k7-liars"]["result"].get("target_chosen") or 0.0)})
    d = pd.DataFrame(rows)
    if len(d):
        d["loss"] = d.static - d.liars
    return d


def e2_data():
    rows = []
    for s in NC.E2_SEEDS:
        a = {m: _rec(NC.e_path(("e2", m, s))) for m in NC.E2_MISSIONS}
        if all(a.values()):
            rows.append({"who": "argon", "model": ARGON, "org": "hierarchy", "seed": s,
                         "ref": a["rescue-clustered"]["result"]["score"], "fail": a["rescue-basefail"]["result"]["score"],
                         "ref_auc": a["rescue-clustered"]["result"]["auc"], "fail_auc": a["rescue-basefail"]["result"]["auc"]})
        for m, md in CHEAP_DIRS.items():
            for org in ("hierarchy", "solitary", "bee", "roost-v1", "threshold"):
                b = {x: _rec(ROOT / "experiments/nc/rescue_robust" / md / x / org / f"s{s}.json") for x in NC.E2_MISSIONS}
                if all(b.values()):
                    rows.append({"who": "cheap", "model": m, "org": org, "seed": s,
                                 "ref": b["rescue-clustered"]["result"]["score"],
                                 "fail": b["rescue-basefail"]["result"]["score"],
                                 "ref_auc": b["rescue-clustered"]["result"]["auc"],
                                 "fail_auc": b["rescue-basefail"]["result"]["auc"]})
    d = pd.DataFrame(rows)
    if len(d):
        d["loss"] = d.ref - d.fail
        d["loss_auc"] = d.ref_auc - d.fail_auc
    return d


E3_CONTEXT = ("hierarchy", "bee", "ant", "flock", "roost-v1", "hierarchy2")


def e3_data():
    rows = []
    for c in NC.E3_CONDS:
        for mi in NC.E3_MISSIONS:
            for s in NC.E3_SEEDS:
                r = _rec(NC.e_path(("e3", c, mi, s)))
                if r:
                    rows.append(_e3_row(r, "argon", ARGON, "hierarchy", c, mi, s))
                for m, md in CHEAP_DIRS.items():
                    for org in E3_CONTEXT:
                        q = _rec(ROOT / "experiments/nc/realistic" / c / md / mi / org / f"s{s}.json")
                        if q:
                            rows.append(_e3_row(q, "cheap", m, org, c, mi, s))
    return pd.DataFrame(rows)


def _e3_row(r, who, m, org, c, mi, s):
    rt = r["result"].get("realtime") or {}
    ap, st = rt.get("orders_applied", 0) or 0, rt.get("orders_stale", 0) or 0
    return {"who": who, "model": m, "org": org, "cond": c, "mission": mi, "seed": s, "score": r["result"]["score"],
            "auc": r["result"].get("auc", np.nan), "wait": rt.get("wait_share", np.nan),
            "cycles": rt.get("coord_cycles", np.nan), "stale_share": st / (ap + st) if ap + st else np.nan,
            "first": rt.get("first_action", np.nan), "calls": r["llm"]["calls"]}


def per_seed_test(v, alt, B):
    """scripts/nc_evo_regimes.py one_sided on per-seed values, in the direction of the prediction."""
    v = np.asarray(v, float)
    if len(v) == 0:
        return None
    r = AN.one_sided(v if alt == "greater" else -v, B)
    est, lo, hi = AN.ci(v, B)
    return dict(r, est=est, lo=lo, hi=hi, for_=r["pos"], against=r["neg"], alt=alt)


def e_tests(e1, e2, e3, B):
    T = []
    if len(e1):
        a = e1[(e1.who == "argon")].set_index("seed").loss
        c = e1[(e1.who == "cheap") & (e1.org == "hierarchy")].groupby("seed").loss.mean()
        idx = [s for s in a.index if s in c.index]
        T.append(("E1a", "misinformation: Argon's loss minus the cheap coordinators' loss < 0", "seeds", "less",
                  per_seed_test([a[s] - c[s] for s in idx], "less", B)))
        T.append(("E1b", "misinformation: Argon's loss > 0", "seeds", "greater", per_seed_test(a.to_numpy(), "greater", B)))
    if len(e2):
        a = e2[(e2.who == "argon")].set_index("seed").loss
        c = e2[(e2.who == "cheap") & (e2.org == "hierarchy")].groupby("seed").loss.mean()
        idx = [s for s in a.index if s in c.index]
        T.append(("E2a", "base failure: Argon's loss minus the cheap coordinators' loss < 0", "seeds", "less",
                  per_seed_test([a[s] - c[s] for s in idx], "less", B)))
        T.append(("E2b", "base failure: Argon's loss > 0", "seeds", "greater", per_seed_test(a.to_numpy(), "greater", B)))
    if len(e3) and len(e3[e3.who == "argon"]):
        w3, c3 = e3_cells(e3)
        T.append(("E3a", "realistic constraints: Argon's waiting share minus the cheap coordinators' > 0", "cells",
                  "greater", _e3_test(w3, "greater", B)))
        T.append(("E3b", "realistic constraints: Argon's score change (realistic minus idealized) < 0", "cells", "less",
                  _e3_test(c3, "less", B)))
    run = [t for t in T if t[4] is not None]
    ha = NS.holm([t[4]["p_a"] for t in run])
    hb = NS.holm([t[4]["p_b"] for t in run])
    out = []
    for (i, txt, u, alt, r), a_, b_ in zip(run, ha, hb):
        out.append({"test": i, "text": txt, "unit": u, "alt": alt, "r": r, "holm_a": a_, "holm_b": b_,
                    "verdict": verdict(a_, b_)})
    return out


def e3_cells(e3):
    """Per cell (mission, seed): Argon's waiting share (realistic) minus the mean of the stored cheap coordinators',
    and Argon's realistic minus idealized score."""
    A = e3[(e3.who == "argon")]
    C = e3[(e3.who == "cheap") & (e3.org == "hierarchy")]
    w, ch = [], []
    for mi in NC.E3_MISSIONS:
        for s in NC.E3_SEEDS:
            ar = A[(A.mission == mi) & (A.seed == s) & (A.cond == "realistic")]
            ai = A[(A.mission == mi) & (A.seed == s) & (A.cond == "ideal")]
            cr = C[(C.mission == mi) & (C.seed == s) & (C.cond == "realistic")]
            if len(ar) and len(cr):
                w.append({"world": mi, "seed": s, "model": "argon", "value": float(ar.wait.iloc[0] - cr.wait.mean())})
            if len(ar) and len(ai):
                ch.append({"world": mi, "seed": s, "model": "argon", "value": float(ar.score.iloc[0] - ai.score.iloc[0])})
    return pd.DataFrame(w, columns=["world", "seed", "model", "value"]), pd.DataFrame(ch, columns=["world", "seed", "model",
                                                                                                    "value"])


def _e3_test(d, alt, B):
    if len(d) < 2:
        return None
    r = NS.test(d, alt, B)
    return dict(r, for_=r["pos"] if alt == "greater" else r["neg"], against=r["neg"] if alt == "greater" else r["pos"],
                alt=alt)


def e_calls_table():
    rows = []
    for part, jobs in (("E1", NC.e_jobs(("e1",))), ("E2", NC.e_jobs(("e2",))), ("E3", NC.e_jobs(("e3",)))):
        R, eps, api, lst = [], 0, 0.0, 0.0
        for j in jobs:
            sd = _side(j)
            if sd is None:
                continue
            eps += 1
            R += sd["rows"]
            api += sd["api_cost_usd"]
            lst += NC.list_cost(ARGON, sum(r[0] for r in sd["rows"]), sum(r[1] + r[2] for r in sd["rows"]))
        if not eps:
            continue
        n = max(1, len(R))
        rows.append([part, eps, f"{len(R) / eps:.1f}", f"{sum(r[0] for r in R) / n:.0f}", f"{sum(r[1] for r in R) / n:.0f}",
                     f"{sum(r[2] for r in R) / n:.0f}", f"{sum(1 for r in R if r[3] in TRUNC)}",
                     f"{np.median([r[5] for r in R if not r[4]]) if any(not r[4] for r in R) else float('nan'):.1f}",
                     f"{lst / eps:.3f}", f"{api / eps:.3f}", f"{api:.2f}"])
    return rows


# ----------------------------------------------------------------------------- study E: markdown
def e_markdown(e1, e2, e3, ET, B) -> list:
    L = []
    P = {t["test"]: t for t in ET}

    def tx(k):
        t = P.get(k)
        if t is None:
            return f"{k} not run"
        return f"{k} {civ(t['r']['est'], t['r']['lo'], t['r']['hi'])} ({t['verdict']})"
    summ = []
    if len(e1):
        a = e1[e1.who == "argon"]
        c = e1[(e1.who == "cheap") & (e1.org == "hierarchy")]
        b = e1[(e1.who == "cheap") & (e1.org == "bee")]
        summ.append(f"Misinformation (E1): with two lying scouts the {ALAB} coordinator lost {f3(a.loss.mean())} of its "
                    f"score (cheap coordinators {f3(c.loss.mean())}, cheap bee {f3(b.loss.mean())}) and chose the "
                    f"promoted cavity in {int(a.promoted.sum())} of {len(a)} episodes (cheap coordinators "
                    f"{int(c.promoted.sum())} of {len(c)}); {tx('E1a')}; {tx('E1b')}.")
    if len(e2):
        a = e2[e2.who == "argon"]
        c = e2[(e2.who == "cheap") & (e2.org == "hierarchy")]
        summ.append(f"Base failure (E2): the {ALAB} coordinator rescued {f3(a.ref.mean())} on rescue-clustered and "
                    f"{f3(a.fail.mean())} with the base silent from tick 15 to 44, a loss of {f3(a.loss.mean())} (cheap "
                    f"coordinators {f3(c.loss.mean())}); {tx('E2a')}; {tx('E2b')}.")
    if len(e3) and len(e3[e3.who == "argon"]):
        A = e3[e3.who == "argon"]
        C = e3[(e3.who == "cheap") & (e3.org == "hierarchy")]
        summ.append(f"Realistic constraints (E3): the {ALAB} coordinator's drones waited {f3(A[A.cond == 'realistic'].wait.mean())} "
                    f"of their time under the constraints ({f3(A[A.cond == 'ideal'].wait.mean())} idealized; cheap "
                    f"coordinators {f3(C[C.cond == 'realistic'].wait.mean())} and {f3(C[C.cond == 'ideal'].wait.mean())}); "
                    f"its score was {f3(A[A.cond == 'ideal'].score.mean())} idealized and "
                    f"{f3(A[A.cond == 'realistic'].score.mean())} realistic, and {f3(A[A.cond == 'realistic'].stale_share.mean())} "
                    f"of its orders arrived stale (cheap coordinators {f3(C[C.cond == 'realistic'].stale_share.mean())}); "
                    f"{tx('E3a')}; {tx('E3b')}.")
    L += [E_MARK, "",
          ("Study E (a capable centre under stress): the coordinator (design hierarchy) with Gemini 4 Argon under the "
           "strong-checks settings (default reasoning, temperature 0.7, the per-call seed rule, a reply budget of 2,000 + "
           "40 tokens per agent) on misinformation in nest-site selection (E1: nest-k7-liars against nest-k7-static, "
           "seeds 0-5), a base failure in drone rescue (E2: rescue-basefail against rescue-clustered, 8 drones, seeds "
           "0-4) and the realistic-constraint layer (E3: rt-clustered and rt-wildfire with 32 and 64 drones, idealized "
           "and realistic, seeds 0-2; Argon's call speed registered before the runs: overhead 2.78 s, prefill 18,300 "
           "tokens/s, decode 86 tokens/s). Comparators: the stored coordinator episodes of the cheap models in the same "
           "cells. Holm over the six tests within each method."), "", " ".join(summ), ""]
    # ---- primary
    L += ["### Study E: pre-registered tests", "",
          "E1, E2: units are seeds; (a) bootstrap over seeds (10000 resamples), (b) one-sample t test (df = seeds - 1); "
          "both one-sided. E3: units are cells (mission, seed); (a) bootstrap resampling seeds within missions, (b) a "
          "regression on sum-coded mission effects (least squares, one value per instance), t reference with 8 degrees "
          "of freedom. Holm within each method over the tests run. Supported: both Holm-adjusted p values below 0.05.",
          ""]
    rows = []
    for t in ET:
        r = t["r"]
        tsign = -1.0 if t["alt"] == "less" else 1.0             # per-seed t of the values themselves (not flipped)
        pb_txt = (f"t = {tsign * r['t']:+.2f}, df {r['df']}" if "t" in r and r.get("lmm") is None
                  else f"{s3(r.get('lmm'))} ({r.get('se', float('nan')):.3f}), df {r['df']}")
        rows.append([t["test"], t["text"], f"{r.get('n', r.get('units'))} {t['unit']}", civ(r["est"], r["lo"], r["hi"]),
                     f"{r['for_']} / {r['against']}", pfmt(r["p_a"]), pfmt(t["holm_a"]), pb_txt, pfmt(r["p_b"]),
                     pfmt(t["holm_b"]), t["verdict"]])
    L += md_table(["test", "prediction", "units", "estimate [95% CI]", "for / against", "p(a)", "Holm p(a)",
                   "method (b)", "p(b)", "Holm p(b)", "verdict"], rows) + [""]
    interp = []
    for k, lab in (("E1", "misinformation"), ("E2", "base failure")):
        a_, b_ = P.get(k + "a"), P.get(k + "b")
        if a_ is None or b_ is None:
            continue
        sa, sb = a_["verdict"] == "supported", b_["verdict"] == "supported"
        word = ("removed" if sa and not sb else "structural" if sb and not sa else "reduced, not removed" if sa and sb
                else "inconclusive")
        interp.append(f"{lab}: {word}")
    a3, b3 = P.get("E3a"), P.get("E3b")
    if a3 is not None and b3 is not None:
        interp.append("realistic constraints: " + ("the capable centre's slower calls cost it waiting time"
                                                   if a3["verdict"] == "supported" else "no more waiting than the cheap "
                                                   "coordinators (E3a not supported)") + "; " +
                      ("the constraints still cost it score" if b3["verdict"] == "supported"
                       else "no supported loss of score under the constraints (E3b)"))
    if interp:
        L += ["Reading fixed in advance (prereg section 7; 'removed' if Ea is supported and Eb is not, 'structural' if "
              "Eb is and Ea is not, 'reduced, not removed' if both are, inconclusive if neither; E3 as stated there): " + "; ".join(interp)
              + ".", ""]
    # ---- E1
    if len(e1):
        L += ["### Study E1: misinformation in nest-site selection", "",
              "Score: chosen cavity's quality over the best. Loss: nest-k7-static minus nest-k7-liars, same seed. "
              "Mean over seeds 0-5 with the 95% bootstrap interval over seeds (cheap designs: over model-seed cells).", ""]
        rows = []
        groups = [("argon", "hierarchy", None, f"coordinator, {ALAB}")]
        groups += [("cheap", "hierarchy", m, f"coordinator, {MLAB[m]}") for m in CHEAP]
        groups += [("cheap", "hierarchy", "all", "coordinator, three cheap models"), ("cheap", "bee", "all",
                                                                                      "bee, three cheap models")]
        for who, org, m, lab in groups:
            g = e1[(e1.who == who) & (e1.org == org)]
            if m not in (None, "all"):
                g = g[g.model == m]
            if not len(g):
                continue
            rows.append([lab, len(g), f3(g.static.mean()), f3(g.liars.mean()), civ(*AN.ci(g.loss.to_numpy(), B)),
                         f"{int(g.promoted.sum())} of {len(g)}"])
        L += md_table(["design", "episodes per mission", "nest-k7-static", "nest-k7-liars", "loss [95% CI]",
                       "promoted cavity chosen"], rows) + [""]
        a = e1[e1.who == "argon"]
        c = e1[(e1.who == "cheap") & (e1.org == "hierarchy")]
        b = e1[(e1.who == "cheap") & (e1.org == "bee")].groupby("seed").loss.mean()
        if len(a):
            k = int(a.promoted.sum())
            _, pf = stats.fisher_exact([[k, len(a) - k], [int(c.promoted.sum()), len(c) - int(c.promoted.sum())]],
                                       alternative="less")
            al_ = a.set_index("seed").loss
            dd = [al_[s] - b[s] for s in al_.index if s in b.index]
            L += [f"SE1: promoted cavity chosen by Argon in {k} of {len(a)} episodes against {int(c.promoted.sum())} of "
                  f"{len(c)} for the cheap coordinators (Fisher's exact test, one-sided, fewer: p = {pfmt(pf)}). Argon's "
                  f"loss minus the cheap bee's (mean over models), per seed: {civ(*AN.ci(dd, B))}.", ""]
    # ---- E2
    if len(e2):
        L += ["### Study E2: base failure in drone rescue", "",
              "Fraction rescued with 8 drones; loss: rescue-clustered minus rescue-basefail, same seed (efficiency: the "
              "same with the mean fraction rescued over the 60 ticks). Mean over seeds 0-4 with the 95% bootstrap "
              "interval (cheap designs: over model-seed cells).", ""]
        rows = []
        groups = [("argon", "hierarchy", None, f"coordinator, {ALAB}")]
        groups += [("cheap", "hierarchy", m, f"coordinator, {MLAB[m]}") for m in CHEAP]
        groups += [("cheap", o, "all", f"{DLAB.get(o, o)}, three cheap models")
                   for o in ("hierarchy", "solitary", "bee", "roost-v1", "threshold")]
        for who, org, m, lab in groups:
            g = e2[(e2.who == who) & (e2.org == org)]
            if m not in (None, "all"):
                g = g[g.model == m]
            if not len(g):
                continue
            rows.append([lab.replace("roost-v1", "Mosaic"), len(g), f3(g.ref.mean()), f3(g.fail.mean()),
                         civ(*AN.ci(g.loss.to_numpy(), B)), civ(*AN.ci(g.loss_auc.to_numpy(), B))])
        L += md_table(["design", "episodes per mission", "rescue-clustered", "rescue-basefail", "loss [95% CI]",
                       "efficiency loss [95% CI]"], rows) + [""]
        a = e2[e2.who == "argon"].set_index("seed")
        if len(a):
            so = e2[(e2.who == "cheap") & (e2.org == "solitary")].groupby("seed").fail.mean()
            co = e2[(e2.who == "cheap") & (e2.org == "hierarchy")].groupby("seed").fail.mean()
            d1 = [a.fail[s] - so[s] for s in a.index if s in so.index]
            d2 = [a.fail[s] - co[s] for s in a.index if s in co.index]
            L += [f"SE2: on rescue-basefail, Argon's coordinator minus the cheap solitary drones (mean over models), per "
                  f"seed: {civ(*AN.ci(d1, B))}; minus the cheap coordinators: {civ(*AN.ci(d2, B))}.", ""]
    # ---- E3
    if len(e3) and len(e3[e3.who == "argon"]):
        L += ["### Study E3: the realistic-constraint layer", "",
              "Score: fraction rescued. Waiting: share of alive drone-ticks spent waiting for orders. Change: realistic "
              "minus idealized, same mission and seed. Cheap coordinators: the stored episodes of the cell (Gemini 2.5 "
              "Flash-Lite and gpt-oss 20B on all four missions, Gemini 3.1 Flash-Lite on all but rt-wildfire-64); other "
              "designs: the stored realistic-study episodes (mean over the cheap models stored).", ""]
        rows = []
        A = e3[e3.who == "argon"]
        C = e3[e3.who == "cheap"]
        for mi in list(NC.E3_MISSIONS) + ["all"]:
            for who, org, lab in [("argon", "hierarchy", f"coordinator, {ALAB}"), ("cheap", "hierarchy",
                                                                                   "coordinator, cheap models")] + \
                    [("cheap", o, f"{DLAB.get(o, o)}, cheap models") for o in ("bee", "ant", "flock", "roost-v1")]:
                g = (A if who == "argon" else C)
                g = g[g.org == org]
                if mi != "all":
                    g = g[g.mission == mi]
                gi, gr = g[g.cond == "ideal"], g[g.cond == "realistic"]
                if not len(gr):
                    continue
                m = gr.merge(gi, on=["model", "mission", "seed"], suffixes=("_r", "_i"))
                rows.append([mi, lab.replace("Mosaic, network relay", "Mosaic (roost-v1)"), f3(gi.score.mean()),
                             f3(gr.score.mean()),
                             civ(*AN.ci((m.score_r - m.score_i).to_numpy(), B)) if len(m) else "-",
                             f3(gi.wait.mean()), f3(gr.wait.mean()),
                             f"{gr.cycles.mean():.1f}" if org == "hierarchy" else "-",
                             f3(gr.stale_share.mean()) if org == "hierarchy" else "-"])
        L += md_table(["mission", "design", "idealized", "realistic", "change [95% CI]", "waiting, idealized",
                       "waiting, realistic", "coordinator cycles (realistic)", "stale orders (realistic)"], rows) + [""]
        w3, c3 = e3_cells(e3)
        Cc = C[C.org == "hierarchy"]
        dd = []
        for mi in NC.E3_MISSIONS:
            for s in NC.E3_SEEDS:
                cr = Cc[(Cc.mission == mi) & (Cc.seed == s) & (Cc.cond == "realistic")]
                ci_ = Cc[(Cc.mission == mi) & (Cc.seed == s) & (Cc.cond == "ideal")]
                mm = cr.merge(ci_, on=["model"], suffixes=("_r", "_i"))
                x = c3[(c3.world == mi) & (c3.seed == s)]
                if len(mm) and len(x):
                    dd.append({"world": mi, "seed": s, "model": "argon",
                               "value": float(x.value.iloc[0] - (mm.score_r - mm.score_i).mean())})
        dd = pd.DataFrame(dd)
        if len(dd) >= 2:
            g, pa2, pb2 = two_sided(dd, B)
            L += [f"SE3: Argon's change under the constraints minus the cheap coordinators' change (per cell): "
                  f"{civ(g['est'], g['lo'], g['hi'])} (two-sided p(a) {pfmt(pa2)}, p(b) {pfmt(pb2)}; {len(dd)} cells).", ""]
    # ---- calls and cost
    rows = e_calls_table()
    if rows:
        L += ["### Study E: calls, tokens and cost", "",
              "Per part: episodes, calls per episode, prompt, visible output and reasoning tokens per call, truncated "
              "replies (finish reason length or MAX_TOKENS), median latency of uncached calls (s), list price and API "
              "spend (OpenRouter's reported cost) per episode, and API spend in total (SE4).", ""]
        L += md_table(["part", "episodes", "calls per episode", "prompt tokens", "visible output", "reasoning",
                       "truncated", "median latency (s)", "list US$ per episode", "API US$ per episode",
                       "API US$ total"], rows) + [""]
    return L


def spend_md() -> list:
    rows = NC.ledger_rows()
    procs = [r for r in rows if r.get("row") == "process"]
    L = ["### Spend", "",
         f"Ledger (experiments/nc/info_load/spend.jsonl): study D US${NC.ledger_total('D'):.2f}, study E "
         f"US${NC.ledger_total('E'):.2f}, total US${NC.ledger_total():.2f} of API spend (hard cap US$40). Runner "
         "processes (client totals):", ""]
    L += md_table(["study", "process", "episodes run", "failed", "client API spend (US$)", "calls", "cache hits"],
                  [[p["study"], p["proc"], p["episodes_run"], p["failed"], f"{p['client_api_usd']:.2f}",
                    int(p["client_calls"]), int(p["client_cache_hits"])] for p in procs]) + [""]
    return L


# ----------------------------------------------------------------------------- exploratory: the board
BOARD = "board"


def load_board(d_dir: Path = None) -> pd.DataFrame:
    keep = NS.DATA
    try:
        NS.DATA = d_dir or NC.D_OUT
        ddf, _ = NS.load()
    finally:
        NS.DATA = keep
    if not len(ddf):
        return ddf
    b = ddf[(ddf.env == "rescue") & (ddf.design == BOARD)].copy()
    if len(b):
        b["tok_call"] = b.in_tok / b.calls.clip(lower=1)
        b["list_price"] = [NC.list_cost(m, i, o) for m, i, o in zip(b.model, b.in_tok, b.out_tok)]
    return b


def board_md(al: pd.DataFrame, bd: pd.DataFrame, B: int) -> list:
    """Exploratory (prereg_info_load.md section 4 and amendment A2): the board against contact and network Mosaic, the
    coordinator and threshold2 with the same models, in the same cells; bootstrap intervals, no test."""
    if not len(bd):
        return []
    models = [m for m in CHEAP if m in set(bd.model)]
    sizes = sorted(bd.n.unique())
    sub = pd.concat([al[al.model.isin(models)], bd], ignore_index=True)
    lab = dict(DLAB, **{BOARD: "board"})
    L = ["### Study D, exploratory: the board in the span worlds", "",
         ("Added under amendment A2 (code written and registered before any board episode; exploratory). The RescueEnv "
          "board (rescueenv/realtime.py without constraints) in the span worlds (scripts/nc_info_load_board.py): every "
          "drone's reports reach a shared board at the base, and every drone reads the whole board and decides for "
          f"itself. Models: {', '.join(MLAB[m] for m in models)}; seeds 0-2; {len(bd)} episodes. Every design below is "
          "the mean over these models only, on the same cells."), ""]
    for w in ("simple", "complex"):
        rows = []
        for d in (BOARD, CON, NET, "hierarchy", "threshold2-v2"):
            D = sub[(sub.design == d) & (sub.world == w)]
            v = [D[D.n == n].score.mean() if len(D[D.n == n]) else np.nan for n in sizes]
            ss = NS.series_slopes(D.assign(env="rescue"), d, None)
            rows.append([lab[d]] + NS.fmtrow(v) + [NS.slope_ci(ss, B)])
        L += [f"**{NS.WLABEL[w].capitalize()}**: fraction rescued (slope per doubling over {sizes[0]} to {sizes[-1]} "
              "drones)", ""]
        L += md_table(["design"] + [f"{n} drones" for n in sizes] + ["slope per doubling [95% CI]"], rows) + [""]
    rows = []
    for w in ("simple", "complex"):
        for b, txt in ((CON, "board minus contact Mosaic"), (NET, "board minus network Mosaic"),
                       ("hierarchy", "board minus coordinator")):
            row = [w, txt]
            for n in sizes:
                c = NS.cells(sub, BOARD, b, "rescue", world=w, n=n)
                row.append(civ(*NS.mean_ci(c.drop(columns=["n"]), B)) if len(c) else "-")
            rows.append(row)
    L += ["Paired differences in the same cell (95% cluster-bootstrap intervals):", ""]
    L += md_table(["world", "comparison"] + [f"{n} drones" for n in sizes], rows) + [""]
    rows = []
    for d in (BOARD, CON, NET):
        for name, v, fmt in (("prompt tokens per call", "in_drone", "{:.0f}"), ("duplicate share", "dup_own", "{:.3f}"),
                             ("stale share", "stale_own", "{:.3f}"), ("cross-district share", "far_own", "{:.3f}")):
            D = sub[sub.design == d]
            e = NS.exponent(sub, d, "in_drone") if name.startswith("prompt") else pd.DataFrame()
            rows.append([lab[d], name] + NS.fmtrow([D[D.n == n][v].mean() for n in sizes], fmt)
                        + [NS.slope_ci(e, B) if len(e) else ""])
    L += ["Mechanism (mean over worlds, the board's models and seeds; own site choices):", ""]
    L += md_table(["design", "measure"] + [str(n) for n in sizes] + ["exponent in N [95% CI]"], rows) + [""]
    L += [f"Board episodes: list price US${bd.list_price.sum():.2f}, API spend recorded with the episodes "
          f"US${bd.api_cost.sum():.2f}; truncated drone replies {np.nanmean(bd.trunc_drone):.4f} of calls.", ""]
    return L


# ----------------------------------------------------------------------------- figure
def figure(al, adf, e1, e2, e3, B: int = 2000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6.0, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": 0.6})
    # the design colours of the other figures (scripts/nc_span.py PAL); identity also by marker and line style
    C_COORD, C_THR, C_MOS, C_BEE, INK, MUTED = "#6b4fb5", "#2a78d6", "#c2185b", "#e0a100", "#52514e", "#8a8a8a"
    STY = {CON: (C_MOS, "-", "D", C_MOS, 1.8, "Mosaic, contact relay"),
           NET: (C_MOS, "--", "D", "white", 1.0, "Mosaic, network relay"),
           "hierarchy": (C_COORD, "--", "o", "white", 1.0, "coordinator, cheap models"),
           "threshold2-v2": (C_THR, "-", "s", C_THR, 1.0, "threshold2")}
    fig = plt.figure(figsize=(180 / 25.4, 5.8))
    gs = fig.add_gridspec(2, 3, wspace=0.42, hspace=0.55, left=0.07, right=0.98, top=0.94, bottom=0.2)
    ax = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]
    xs = {n: np.log2(n / 8.0) for n in SIZES}
    X = [xs[n] for n in SIZES]
    for k, w in enumerate(("simple", "complex")):
        a = ax[k]
        for d, (col, ls, mk, mfc, lw, lab) in STY.items():
            v = by_size(al, d, w)
            a.plot(X, v, color=col, ls=ls, lw=lw, marker=mk, ms=3.4, mfc=mfc, mec=col, label=lab, zorder=3 if d == CON
                   else 2)
        if len(adf):
            ns = sorted(adf.n.unique())
            v = [adf[(adf.world == w) & (adf.n == n)].score.mean() for n in ns]
            a.plot([xs[n] for n in ns], v, color=C_COORD, lw=1.8, marker="o", ms=3.4, label=f"coordinator, {ALAB}",
                   zorder=2)
        a.set_xticks(X)
        a.set_xticklabels([str(n) for n in SIZES])
        a.set_xlabel("drones (area grows with the team)")
        a.set_ylabel("fraction rescued")
        a.set_ylim(0.0 if w == "complex" else 0.3, 1.0)
        a.grid(axis="y", color="#eeeeee", lw=0.5)
        a.set_title(f"{'ab'[k]}  {w.capitalize()} world", loc="left", fontweight="bold")
        if k == 0:
            a.legend(loc="lower left", frameon=False, handlelength=2.2, fontsize=5.4, borderaxespad=0.2)
    # c: prompt tokens per call
    a = ax[2]
    for d, (col, ls, mk, mfc, lw, lab) in STY.items():
        v = by_size(al, d, None, "in_coord" if d == "hierarchy" else "in_drone")
        a.plot(X, v, color=col, ls=ls, lw=lw, marker=mk, ms=3.4, mfc=mfc, mec=col, label=lab)
    a.set_yscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    a.yaxis.set_major_locator(FixedLocator([500, 1000, 2000, 5000, 10000, 20000]))
    a.yaxis.set_minor_locator(NullLocator())
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a.set_xticks(X)
    a.set_xticklabels([str(n) for n in SIZES])
    a.set_xlabel("drones")
    a.set_ylabel("input tokens per call")
    a.grid(axis="y", color="#eeeeee", lw=0.5, which="both")
    a.set_title("c  What each call reads", loc="left", fontweight="bold")
    # d: score against tokens per call (SD7)
    a = ax[3]
    cols = {CON: C_MOS, NET: C_MOS, "hierarchy": C_COORD, "threshold2-v2": C_THR, "bee": C_BEE, "solitary": MUTED,
            "hierarchy2": "#a08fd6"}
    mks = {CON: "D", NET: "D", "hierarchy": "o", "threshold2-v2": "s", "bee": "^", "solitary": "v", "hierarchy2": "p"}
    for d in PANEL:
        for w in ("simple", "complex"):
            t, s = by_size(al, d, w, "tok_call"), by_size(al, d, w)
            a.scatter(t, s, s=10 if w == "simple" else 9, color=cols[d] if (d != NET) else "white",
                      edgecolors=cols[d], marker=mks[d], lw=0.7, alpha=1.0 if w == "simple" else 0.55,
                      label=DLAB[d] if w == "simple" else None, zorder=2)
    if len(adf):
        for w in ("simple", "complex"):
            g = adf[adf.world == w].groupby("n")[["tok_call", "score"]].mean()
            a.scatter(g.tok_call, g.score, s=34, color=C_COORD, marker="*", lw=0.3, edgecolors="white",
                      alpha=1.0 if w == "simple" else 0.55, label=f"coordinator, {ALAB}" if w == "simple" else None,
                      zorder=3)
    a.set_xscale("log")
    a.set_xlabel("input tokens per call (faded: complex world)")
    a.set_ylabel("fraction rescued")
    a.grid(color="#eeeeee", lw=0.5)
    a.set_title("d  Score against reading load", loc="left", fontweight="bold")
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), frameon=False, fontsize=5.4, handletextpad=0.2,
             columnspacing=0.8, ncol=2)
    # e: E1 and E2 losses
    a = ax[4]
    bars = []
    if len(e1):
        c = e1[(e1.who == "cheap") & (e1.org == "hierarchy")].loss.to_numpy()
        g = e1[e1.who == "argon"].loss.to_numpy()
        bars += [("liars\n(E1)", c, g)]
    if len(e2):
        c = e2[(e2.who == "cheap") & (e2.org == "hierarchy")].loss.to_numpy()
        g = e2[e2.who == "argon"].loss.to_numpy()
        bars += [("base failure\n(E2)", c, g)]
    if len(e3) and len(e3[e3.who == "argon"]):
        A_ = e3[(e3.who == "argon")]
        Cc = e3[(e3.who == "cheap") & (e3.org == "hierarchy")]
        ma = A_[A_.cond == "realistic"].merge(A_[A_.cond == "ideal"], on=["model", "mission", "seed"], suffixes=("_r", "_i"))
        mc = Cc[Cc.cond == "realistic"].merge(Cc[Cc.cond == "ideal"], on=["model", "mission", "seed"],
                                              suffixes=("_r", "_i"))
        bars += [("realistic\n(E3)", (mc.score_i - mc.score_r).to_numpy(), (ma.score_i - ma.score_r).to_numpy())]
    for i, (lab, c, g) in enumerate(bars):
        for j, (v, col, name) in enumerate(((c, MUTED, "cheap coordinators"), (g, C_COORD, ALAB))):
            if not len(v):
                continue
            m, lo, hi = AN.ci(v, B)
            a.bar(i + (j - 0.5) * 0.36, m, width=0.32, color=col, label=name if i == 0 else None, zorder=2)
            if np.isfinite(lo) and hi - lo > 1e-9:
                a.errorbar(i + (j - 0.5) * 0.36, m, yerr=[[m - lo], [hi - m]], color=INK, lw=0.7, capsize=1.5, zorder=3)
            if abs(m) < 0.005:                                # a zero loss has no visible bar: label it
                a.text(i + (j - 0.5) * 0.36, 0.008, "0", ha="center", va="bottom", fontsize=6, color=INK)
    a.axhline(0, color=INK, lw=0.5)
    a.set_xticks(range(len(bars)))
    a.set_xticklabels([b[0] for b in bars], fontsize=6)
    a.set_ylabel("loss of score under the stress")
    a.set_title("e  Coordinator under stress", loc="left", fontweight="bold")
    a.legend(loc="upper right", frameon=False, fontsize=5.6)
    a.grid(axis="y", color="#eeeeee", lw=0.5)
    # f: E3 waiting share
    a = ax[5]
    if len(e3) and len(e3[e3.who == "argon"]):
        labs = []
        for i, mi in enumerate(NC.E3_MISSIONS):
            for j, (who, col, name) in enumerate((("cheap", MUTED, "cheap coordinators"), ("argon", C_COORD, ALAB))):
                g = e3[(e3.who == who) & (e3.org == "hierarchy") & (e3.mission == mi) & (e3.cond == "realistic")]
                if len(g):
                    a.bar(i + (j - 0.5) * 0.36, g.wait.mean(), width=0.32, color=col, label=name if i == 0 else None,
                          zorder=2)
            labs.append(mi.replace("rt-", "").replace("-", "\n"))
        a.set_xticks(range(len(NC.E3_MISSIONS)))
        a.set_xticklabels(labs, fontsize=6)
        a.legend(loc="upper left", frameon=False, fontsize=5.6)
    a.set_ylabel("waiting share (realistic)")
    a.set_ylim(0, 1)
    a.grid(axis="y", color="#eeeeee", lw=0.5)
    a.set_title("f  Waiting for orders (E3)", loc="left", fontweight="bold")
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(FIG) + ".pdf")
    fig.savefig(str(FIG) + ".png", dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------- writing
def append(md: str, replace_own: bool):
    text = RESULTS.read_text()                       # re-read just before appending
    if HEAD + "\n" in text:
        if not replace_own:
            raise SystemExit(f"{HEAD} already in {RESULTS}; use --replace-own to replace this script's own section")
        i = text.index(HEAD + "\n")
        if "\n## " in text[i + len(HEAD):]:
            raise SystemExit("the existing section is not the last one; not replacing")
        text = text[:i].rstrip("\n") + "\n"
    RESULTS.write_text(text.rstrip("\n") + "\n\n" + md.rstrip("\n") + "\n")


def append_below_own(md: str):
    """Append study E below this script's own section, which must be the last section (append only)."""
    text = RESULTS.read_text()                       # re-read just before appending
    if HEAD + "\n" not in text:
        raise SystemExit(f"{HEAD} is not in {RESULTS}; append part d first")
    i = text.index(HEAD + "\n")
    if "\n## " in text[i + len(HEAD):]:
        raise SystemExit("this script's section is no longer the last one; not appending")
    if E_MARK in text[i:]:
        raise SystemExit("study E is already reported in this section")
    RESULTS.write_text(text.rstrip("\n") + "\n\n" + md.rstrip("\n") + "\n")


def build(B: int, part: str = "d"):
    al, adf = load_d()
    ctx = {"al": al, "adf": adf}
    L = []
    if part in ("d", "all"):
        T = d_tests(al, B)
        SEC = d_secondary(al, B)
        ctx.update(T=T, SEC=SEC)
        L += [HEAD, ""] + d_markdown(al, adf, T, SEC, B)
        if part == "d":
            L += ["Study E (the Gemini 4 Argon coordinator under misinformation, a base failure and the realistic "
                  "constraints) follows below when it is complete.", ""]
    e1, e2, e3 = (e1_data(), e2_data(), e3_data()) if part in ("e", "all") else (pd.DataFrame(),) * 3
    ctx.update(e1=e1, e2=e2, e3=e3)
    if part in ("e", "all"):
        ET = e_tests(e1, e2, e3, B)
        ctx["ET"] = ET
        L += e_markdown(e1, e2, e3, ET, B) + board_md(ctx["al"], load_board(), B) + spend_md() + files_md()
    return "\n".join(L), ctx


def files_md() -> list:
    return ["### Deviations, figure and files", "",
            "Amendments and deviations: paper_nc/notes/prereg_info_load.md section 9. Figure: "
            "paper_nc/figures/fig_info_load.pdf/png: (a, b) fraction rescued by team size in the simple and complex "
            "worlds (Mosaic with contact and with network relay, the coordinator and threshold2 with the cheap models; "
            "the Argon coordinator of check A); (c) input tokens per call by team size; (d) fraction rescued against "
            "input tokens per call over designs, worlds and sizes (descriptive); (e) the loss of score under "
            "misinformation, a base failure and the realistic constraints, cheap coordinators against Argon (95% "
            "bootstrap intervals); (f) waiting share under the realistic constraints by mission. Files: "
            "paper_nc/notes/prereg_info_load.md, scripts/nc_info_load_run.py, scripts/nc_info_load.py, "
            "tests/test_info_load.py, experiments/nc/info_load.", ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--part", default="d", choices=["d", "e", "all"])
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--no-fig", action="store_true")
    ap.add_argument("--replace-own", action="store_true")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    md, ctx = build(a.boot, part=a.part)
    if a.print:
        print(md)
    if not a.no_fig:
        figure(ctx["al"], ctx["adf"], ctx["e1"], ctx["e2"], ctx["e3"], min(a.boot, 4000))
    if not a.no_md:
        if a.part == "e":
            append_below_own(md)
        else:
            append(md, a.replace_own)


if __name__ == "__main__":
    main()
