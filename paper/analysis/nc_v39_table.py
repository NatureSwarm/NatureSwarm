#!/usr/bin/env python3
"""v39: headline estimates against one fixed, registered comparator, the matched-control series for the scaling panel
(Fig. 2c) and the rows of a main-text Table 1. Stored episodes only: no model call, no new experiment.

What it computes (everything exploratory, recomputed from stored data after the v37 reviews):
  A. Span of control (experiments/nc/span with the stored comparators, and the P-cadence arm centre-local1 of
     experiments/nc/v30/P-cadence/span): the coordinator's and the matched control's slope per doubling against
     response-threshold drones (threshold2-v2) and against the registered envelope (per-cell best of bee, Mosaic and
     threshold drones), each with the one-way (models fixed) and two-way (models also resampled) cluster bootstrap;
     the slope of matched control minus coordinator; the 128-drone gaps; how often threshold drones are the envelope.
  B. Fig. 2c data: per model and team size, the mean of the two worlds' means over seeds 0-2 for the coordinator, the
     matched control, threshold drones and the envelope (the convention of scripts/nature_fig2_span.py).
  C. NatureEnv main grid (8 models, 24 missions, seeds 0-2): coordinator minus bee colonies (the runner-up), two-way
     cluster bootstrap over missions and models (the estimator of scripts/nc_robust_stats.py).
  D. Table 1: about ten headline estimates with comparator, 95% interval and units; the rows not computed here are
     copied from the named sections of experiments/RESULTS_NC.md (and checked against that file's text).

Writes the section HEAD of experiments/RESULTS_NC.md (replacing an earlier version of the same section only),
experiments/nc/v39/fig2c_matched.csv, experiments/nc/v39/table1.csv and experiments/nc/v39/results.json.

  python3 scripts/nc_v39_table.py [--B 10000] [--no-write]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

import nc_centre as NCA  # noqa: E402
import nc_planner_tool as P  # noqa: E402
import nc_span as NS  # noqa: E402
import nc_v28_analyses as V  # noqa: E402
import nc_v30_p_cadence_run as R  # noqa: E402

HEAD = "## v39: headline estimates against a fixed comparator, the matched-control series and Table 1 (stored data)"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
OUT = ROOT / "experiments/nc/v39"
NEW, RAW, THR, TOOL = R.DESIGN, NCA.RAW, NCA.THR, P.TOOL
BEST = "best"
CHEAP = list(NCA.CHEAP)
SIZES = list(R.SIZES)
MLAB = dict(P.MLAB)


# ----------------------------------------------------------------------------- helpers
def pp(x, sign=True) -> str:
    """percentage points with one decimal (fractions in, points out)"""
    return "-" if x is None or not np.isfinite(x) else (f"{100 * x:+.1f}" if sign else f"{100 * x:.1f}")


def iv(lo, hi) -> str:
    """a Table 1 interval: 'lo to hi' in points, minus signs only"""
    return f"{100 * lo:.1f} to {100 * hi:.1f}"


def ci_pp(e, lo, hi) -> str:
    return f"{pp(e)} [{pp(lo)}, {pp(hi)}]"


def boot_ci(d: pd.DataFrame, B: int, two_way: bool) -> tuple:
    """mean of d.value with the span study's cluster bootstrap (world instances within world type; models fixed, or
    also resampled when two_way), 95% percentile interval"""
    stat = NS.stat_mean(d)
    bs = NS.boot(d, stat, B, seed=1 if two_way else 0, two_way=two_way)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(stat(np.arange(len(d)))), float(lo), float(hi)


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
           ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


# ----------------------------------------------------------------------------- A, B: span of control
def load_span():
    al, _ = NCA.load(P.SOURCES + (("cadence", R.SPAN_OUT),))
    al = al[al.model.isin(CHEAP)].copy()
    # P-cadence's registered fallback keeps complete world instances; all six are complete (RESULTS_NC.md)
    D = al[al.design == NEW]
    keep = {k for k, g in D.groupby(["world", "seed"]) if len(g.groupby(["model", "n"])) == len(CHEAP) * len(SIZES)}
    assert len(keep) == 6, keep
    return al[[((w, s) in keep) for w, s in zip(al.world, al.seed)]].copy()


def span(A: pd.DataFrame, B: int) -> dict:
    out = {"slopes": [], "gaps128": []}
    for design in (RAW, NEW):
        for comp in (THR, BEST):
            s = V.slopes(A, design, comp)
            e1 = boot_ci(s, B, False)
            e2 = boot_ci(s, B, True)
            out["slopes"].append({"design": design, "comp": comp, "n": len(s), "est": e1[0], "lo1": e1[1],
                                  "hi1": e1[2], "lo2": e2[1], "hi2": e2[2],
                                  "neg": int((s.value < 0).sum()), "pos": int((s.value > 0).sum()),
                                  **{m: float(s[s.model == m].value.mean()) for m in CHEAP}})
    s = V.slopes(A, NEW, RAW)
    e1, e2 = boot_ci(s, B, False), boot_ci(s, B, True)
    out["new_minus_raw"] = {"n": len(s), "est": e1[0], "lo1": e1[1], "hi1": e1[2], "lo2": e2[1], "hi2": e2[2],
                            "pos": int((s.value > 0).sum()), "neg": int((s.value < 0).sum())}
    for design in (RAW, NEW, TOOL):
        for comp in (THR, BEST):
            d = V.diff_cells(A, design, comp, n=128)[["world", "model", "seed", "value"]]
            e1, e2 = boot_ci(d, B, False), boot_ci(d, B, True)
            out["gaps128"].append({"design": design, "comp": comp, "n": len(d), "est": e1[0], "lo1": e1[1],
                                   "hi1": e1[2], "lo2": e2[1], "hi2": e2[2]})
    # how often threshold drones are the envelope (per cell: world, n, model, seed)
    W = A[A.design.isin(P.NATURE)].pivot_table(index=["world", "n", "model", "seed"], columns="design",
                                                values="score", aggfunc="mean")
    top = W[P.NATURE].max(axis=1)
    is_thr = (W[THR] >= top - 1e-12)
    out["thr_is_best"] = {int(n): (int(is_thr.xs(n, level="n").sum()), int(is_thr.xs(n, level="n").size))
                          for n in SIZES}
    # B: Fig. 2c series, mean of the two worlds' means over seeds
    rows = []
    for m in CHEAP:
        for n in SIZES:
            r = {"model": m, "n": n}
            for d in (RAW, NEW, THR, BEST):
                X = A[(A.design == d) & (A.model == m) & (A.n == n)]
                r[d] = float(X.groupby("world").score.mean().mean())
            r["D_raw_thr"], r["D_new_thr"] = r[RAW] - r[THR], r[NEW] - r[THR]
            r["D_raw_best"], r["D_new_best"] = r[RAW] - r[BEST], r[NEW] - r[BEST]
            rows.append(r)
    out["fig2c"] = rows
    lv = {}
    for d in (RAW, NEW, THR, BEST):
        X = A[(A.design == d) & (A.n == 128)]
        lv[d] = float(X.groupby("world").score.mean().mean())
    out["levels128"] = lv
    return out


def argon_facet() -> list:
    """Fig. 2c's Argon facet: Argon's raw-report coordinator (check A, 8-128 drones) against four comparators, per size
    the mean of the two worlds' means over seeds (descriptive; for the text-legend consistency check)"""
    al, _ = NCA.load(P.SOURCES)
    ARG = P.ARGON
    C = al[(al.design == RAW) & (al.model == ARG)]
    cheap = al[al.model.isin(CHEAP)]

    def lvl(X):
        return X.groupby("world").score.mean().mean() if len(X) else np.nan
    rows = []
    for n in sorted(C.n.unique()):
        seeds = sorted(C[C.n == n].seed.unique())
        Xc = C[C.n == n]
        K = cheap[(cheap.n == n) & cheap.seed.isin(seeds)]
        # check A's comparator: each design averaged over the three cheap models (per world and seed), then the highest
        per = {d: K[K.design == d].groupby(["world", "seed"]).score.mean() for d in P.NATURE}
        env = pd.concat(per, axis=1).max(axis=1).groupby(level="world").mean().mean()
        thr_cheap = per[THR].groupby(level="world").mean().mean()
        thr_fl = lvl(K[(K.design == THR) & (K.model == "gemini-2.5-flash-lite")])
        own = al[(al.design == THR) & (al.model == ARG) & (al.n == n)]
        rows.append({"n": int(n), "seeds": ",".join(map(str, seeds)), "argon": float(lvl(Xc)), "cheap_env": float(env),
                     "thr_cheap": float(thr_cheap), "thr_flashlite": float(thr_fl),
                     "thr_argon": float(lvl(own)) if len(own) else np.nan,
                     "thr_argon_seeds": ",".join(map(str, sorted(own.seed.unique())))})
    return rows


# ----------------------------------------------------------------------------- C: NatureEnv small teams
def natureenv(B: int) -> dict:
    cwd = os.getcwd()
    import nc_robust_stats as RS  # noqa: E402  (changes the working directory to the repository root)
    try:
        Pd = RS.natureenv(RS.NE_BASE)
        piv = Pd.pivot_table(index=["model", "mission", "seed"], columns="org", values="diff")
        d = (piv["hierarchy"] - piv["bee"]).dropna().rename("diff").reset_index()
        r = RS.cluster_boot(d, B)
        r["cells"] = len(d)
        return r
    finally:
        os.chdir(cwd)


# ----------------------------------------------------------------------------- D: Table 1
# Rows copied from RESULTS_NC.md: (finding, comparison, estimate, 95% interval, units, source section, text that
# must occur in RESULTS_NC.md for the copy to be valid)
COPIED = {
    "mosaic": ("Mosaic in small teams, held-out conditions (24 standard missions)",
               "Mosaic minus the coordinator (NatureEnv score, 0 to 100)", "+4.0", "-0.5 to 10.7",
               "288 paired conditions; 4 models (2 new), 24 missions, new seeds",
               "Developed nature-inspired design: development and held-out confirmation (H1)",
               "| H1 | 24 standard missions: roost minus coordinator (non-inferiority, margin -0.03) | 288 | "
               "+0.040 [-0.005, +0.107]"),
    "radio": ("Hub failure: radio loss (rescue-blackout)", "Mosaic minus the coordinator (percentage points rescued)",
              "+24.1", "14.8 to 32.4", "12 conditions; 4 models x 3 seeds",
              "Developed nature-inspired design: development and held-out confirmation (H7)",
              "| H7 | rescue-blackout (radio loss): roost minus coordinator | 12 | +0.241 [+0.148, +0.324]"),
    "argon_tb": ("Frontier model, turn-based time, 32 to 128 drones",
                 "Argon's coordinator minus Argon's neighbour-only Mosaic (points)", "+4.3", "1.1 to 6.7",
                 "1 model; 5 world instances", "P-frontier-own (H1)",
                 "| H1 | mean over 32-128 drones of D > 0 | 5 | +0.043 [+0.011, +0.067]"),
    "argon_rt": ("Frontier model, simulated real time, 32 and 64 drones",
                 "Argon's neighbour-only Mosaic minus Argon's coordinator (points)", "+25.0", "15.3 to 34.7",
                 "1 model; 6 world instances", "When a frontier centre loses in real time (P6)",
                 "| P6 | realistic: Argon-run Mosaic minus the Argon flat coordinator, 32-64 drones, > 0 | 6 instances | "
                 "+0.250 [+0.153, +0.347]"),
    "text": ("Text task, 64 agents", "Neighbour exchange (the registered best local design at 64) minus the "
             "one-reply coordinator (accuracy points)", "+49.0", "43.4 to 54.0", "18 conditions; 3 models x 6 task "
             "instances", "A text-based team task without generator cues (T2)",
             "| T2 | 64 agents: best local design minus coordinator > 0 | 18 cells | +0.490 [+0.434, +0.540]"),
    "evo": ("Evolution with 64 drones (Gemini 2.5 Flash-Lite)", "Evolved winners minus the coordinator, held-out "
            "seeds (points)", "+17.4", "14.2 to 21.0", "1 model; 5 held-out seeds",
            "Evolution across regimes (P4-R1)",
            "| P4-R1 | R1: R1 winners minus the coordinator > 0 | 5 | +0.174 [+0.142, +0.210]"),
    "search": ("Evolution against random search, equal budget", "Truncation evolution minus random search, held-out "
               "rescues, three settings weighted equally (points)", "+3.1", "-0.8 to 7.1",
               "1 model; 15 line pairs x 15 world instances", "P-search-power (registered tests)",
               "**+0.031** (two-way cluster bootstrap over line pairs x world instances, 95% [-0.008, +0.071]"),
}


def table1(sp: dict, ne: dict) -> list:
    S = {(r["design"], r["comp"]): r for r in sp["slopes"]}
    G = {(r["design"], r["comp"]): r for r in sp["gaps128"]}
    nr = sp["new_minus_raw"]
    rows = [
        ("Small teams, NatureEnv (24 missions)", "Coordinator minus bee colonies, the runner-up (score, 0 to 100)",
         pp(ne["est"]), iv(ne['lo'], ne['hi']),
         f"{ne['cells']} paired conditions; {ne['n_models']} models x {ne['n_missions']} missions x 3 seeds"),
        COPIED["mosaic"][:5],
        ("Span of control, 8 to 128 drones", "Coordinator minus response-threshold drones, change per doubling of "
         "team size (points)", pp(S[(RAW, THR)]["est"]),
         iv(S[(RAW, THR)]['lo1'], S[(RAW, THR)]['hi1']),
         f"{S[(RAW, THR)]['n']} series; 3 models x 6 world instances"),
        ("Matched control: the drones' district options and decision speed",
         "Matched coordinator minus response-threshold drones, change per doubling (points)", pp(S[(NEW, THR)]["est"]),
         iv(S[(NEW, THR)]['lo1'], S[(NEW, THR)]['hi1']), f"{S[(NEW, THR)]['n']} series; 3 models x 6 "
         "world instances"),
        ("128 drones", "Coordinator minus response-threshold drones (points rescued)", pp(G[(RAW, THR)]["est"]),
         iv(G[(RAW, THR)]['lo1'], G[(RAW, THR)]['hi1']), f"{G[(RAW, THR)]['n']} conditions; 3 models x "
         "6 world instances"),
        ("128 drones, coordinator with a planner tool", "Planner-tool coordinator minus response-threshold drones "
         "(points rescued)", pp(G[(TOOL, THR)]["est"]), iv(G[(TOOL, THR)]['lo1'], G[(TOOL, THR)]['hi1']),
         f"{G[(TOOL, THR)]['n']} conditions; 3 models x 6 world instances"),
        COPIED["radio"][:5],
        COPIED["argon_tb"][:5],
        COPIED["argon_rt"][:5],
        COPIED["text"][:5],
        COPIED["evo"][:5],
        COPIED["search"][:5],
    ]
    return rows, nr


# ----------------------------------------------------------------------------- report
def build(B: int) -> tuple:
    text = RESULTS.read_text()
    for k, v in COPIED.items():
        assert v[6] in text, (k, v[6])
    A = load_span()
    sp = span(A, B)
    ne = natureenv(B)
    ag = argon_facet()
    rows, nr = table1(sp, ne)
    S = {(r["design"], r["comp"]): r for r in sp["slopes"]}
    G = {(r["design"], r["comp"]): r for r in sp["gaps128"]}
    DL = {RAW: "raw-report coordinator", NEW: "matched control (district menus, one-tick cadence)",
          TOOL: "coordinator with a planner tool"}
    CL = {THR: "response-threshold drones", BEST: "registered envelope (per-cell best of bee, Mosaic, threshold drones)"}
    L = [HEAD, "",
         "Stored episodes only (no model call, no API cost). Code: scripts/nc_v39_table.py, which reuses the loaders and "
         "bootstrap of scripts/nc_span.py, scripts/nc_centre.py, scripts/nc_planner_tool.py, scripts/nc_v28_analyses.py "
         "and scripts/nc_robust_stats.py; tables in experiments/nc/v39 (fig2c_matched.csv, table1.csv, results.json). "
         "Exploratory: computed after the v37 reviews; no test here is registered. Points are percentage points of "
         "victims rescued (RescueEnv) or of the 0-100 score (NatureEnv). One-way: world instances resampled within world "
         "type, models fixed (the span study's registered method (a)); two-way: models also resampled (P-cadence's "
         "registered method (a)); 10,000 resamples.", "",
         "### Comparators registered for the span-of-control claims", "",
         "- Span study (paper_nc/notes/prereg_span.md, P1): \"the coordinator's score minus the best nature-inspired "
         "design declines with log2 N. The comparator is fixed now: in every cell (world, N, model, seed) the highest "
         "score of bee, roost and threshold2 in that cell.\" Secondary S1 (Holm over three): \"P1 with each comparator "
         "separately: slope of coordinator - bee, coordinator - roost, coordinator - threshold2\".",
         "- Matched control (paper_nc/notes/prereg_p-cadence.md): \"Comparators (stored, same cells): response-threshold "
         "drones `threshold2-v2` (T, primary)\"; H1: \"mean over the 18 series of the slope of (centre-local1 - "
         "threshold2-v2) on x is below 0\"; S2: \"The decline survives against the registered envelope\".",
         "- Frontier span study (paper_nc/notes/prereg_frontier_span.md, section 3.4): the higher of Gemini 2.5 "
         "Flash-Lite's threshold2 and Mosaic, \"threshold2 alone where Mosaic did not run (512 and 1,024 drones)\".",
         "- Real-time study (paper_nc/notes/prereg_realtime_crossing.md): per cell, the higher of Flash-Lite's Mosaic "
         "with contact relay and threshold2.", "",
         "### Slopes per doubling: coordinator and matched control against threshold drones and the envelope", "",
         "Units: series (world, model, seed), 8 to 128 drones; slope of the cell difference on log2(N/8).", ""]
    L += md_table(["design", "comparator", "series", "slope (points) [95% one-way]", "95% two-way",
                   "negative / positive"] + [MLAB[m] for m in CHEAP],
                  [[DL[r["design"]], CL[r["comp"]], r["n"], ci_pp(r["est"], r["lo1"], r["hi1"]),
                    f"[{pp(r['lo2'])}, {pp(r['hi2'])}]", f"{r['neg']} / {r['pos']}"] + [pp(r[m]) for m in CHEAP]
                   for r in sp["slopes"]]) + [""]
    L += [f"Matched control minus coordinator, slope per doubling (points): "
          f"{ci_pp(nr['est'], nr['lo1'], nr['hi1'])} one-way, [{pp(nr['lo2'])}, {pp(nr['hi2'])}] two-way; "
          f"{nr['pos']} of {nr['n']} series positive. Share of the coordinator's decline against threshold drones that "
          f"remains in the matched control: {S[(NEW, THR)]['est'] / S[(RAW, THR)]['est']:.2f}; against the envelope: "
          f"{S[(NEW, BEST)]['est'] / S[(RAW, BEST)]['est']:.2f}.", ""]
    L += ["### With 128 drones: each centre minus each comparator (points rescued)", ""]
    L += md_table(["design", "comparator", "conditions", "estimate [95% one-way]", "95% two-way"],
                  [[DL[r["design"]], CL[r["comp"]], r["n"], ci_pp(r["est"], r["lo1"], r["hi1"]),
                    f"[{pp(r['lo2'])}, {pp(r['hi2'])}]"] for r in sp["gaps128"]]) + [""]
    L += ["Threshold drones were the envelope (highest of bee, Mosaic and threshold drones) in this many cells of each "
          "size: " + ", ".join(f"{n} drones {a} of {b}" for n, (a, b) in sp["thr_is_best"].items()) + ". Fraction "
          "rescued with 128 drones (mean of the two worlds' means over models and seeds): " + ", ".join(
              f"{DL.get(d, CL.get(d))} {pp(v, False)}%" for d, v in sp["levels128"].items()) + ".", ""]
    L += ["### Fig. 2c: matched-control series by model (fraction rescued, %)", "",
          "Mean of the two worlds' means over seeds 0-2 (the convention of Fig. 2c's coordinator line). D: design minus "
          "comparator in points. Gemini 4 Argon ran no matched control.", ""]
    L += md_table(["model", "drones", "coordinator", "matched control", "threshold drones", "envelope",
                   "D coordinator vs threshold", "D matched vs threshold"],
                  [[MLAB[r["model"]], r["n"], pp(r[RAW], False), pp(r[NEW], False), pp(r[THR], False),
                    pp(r[BEST], False), pp(r["D_raw_thr"]), pp(r["D_new_thr"])] for r in sp["fig2c"]]) + [""]
    L += ["### Fig. 2c, Argon facet: Argon's coordinator against four comparators (fraction rescued, %)", "",
          "Check A's cells (seeds as listed); comparators on the same world instances. Smaller models' envelope: bee, "
          "Mosaic and threshold drones each averaged over the three smaller models, then the highest (the comparator "
          "Fig. 2c draws for Argon). Argon's own threshold drones ran at 32 and 128 drones on seeds 0-1 only.", ""]
    L += md_table(["drones", "seeds", "Argon coordinator", "smaller models' envelope", "threshold drones, mean of the "
                   "smaller models", "Gemini 2.5 Flash-Lite threshold drones", "Argon threshold drones (seeds)"],
                  [[r["n"], r["seeds"], pp(r["argon"], False), pp(r["cheap_env"], False), pp(r["thr_cheap"], False),
                    pp(r["thr_flashlite"], False),
                    (f"{pp(r['thr_argon'], False)} ({r['thr_argon_seeds']})" if np.isfinite(r["thr_argon"]) else "-")]
                   for r in ag]) + [""]
    L += ["### NatureEnv small teams: coordinator minus the runner-up", "",
          f"Coordinator minus bee colonies (main grid; {ne['n_models']} models, {ne['n_missions']} missions, seeds 0-2; "
          f"normalized score as in Fig. 2a; two-way cluster bootstrap over missions and models, seeds within cells): "
          f"{ci_pp(ne['est'], ne['lo'], ne['hi'])} points over {ne['cells']} paired conditions.", ""]
    L += ["### Table 1 rows (draft for the main text)", "",
          "Rows 3 to 6 and 1 are computed here; the others are copied from the named sections of this file (the script "
          "checks that the quoted text is present). Intervals: rows 3 to 6 one-way (models fixed); row 1 and row 2 "
          "two-way over missions and models; the others as registered for their study.", ""]
    src = {COPIED[k][0]: COPIED[k][5] for k in COPIED}
    L += md_table(["#", "finding", "comparison", "estimate", "95% interval", "units", "source"],
                  [[i + 1, r[0], r[1], r[2], r[3], r[4], src.get(r[0], "this section")] for i, r in enumerate(rows)])
    L += [""]
    res = {"span": sp, "natureenv": ne, "argon_facet": ag, "table1": [dict(zip(["finding", "comparison", "estimate", "ci", "units"], r))
                                                   for r in rows]}
    return "\n".join(L) + "\n", res, rows


def write_results(md: str):
    text = RESULTS.read_text()
    if HEAD in text:
        a = text.index(HEAD)
        b = text.find("\n## ", a + len(HEAD))
        text = text[:a] + md.rstrip("\n") + ("\n" + text[b:] if b >= 0 else "\n")
    else:
        text = text.rstrip("\n") + "\n\n" + md
    RESULTS.write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    md, res, rows = build(a.B)
    print(md)
    if not a.no_write:
        write_results(md)
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(res["span"]["fig2c"]).rename(columns={RAW: "coordinator", NEW: "matched_control",
                                                           THR: "threshold_drones", BEST: "envelope"}).to_csv(
            OUT / "fig2c_matched.csv", index=False, float_format="%.4f")
        pd.DataFrame(res["table1"]).to_csv(OUT / "table1.csv", index=False)
        (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
