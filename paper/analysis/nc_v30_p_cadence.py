#!/usr/bin/env python3
"""Analysis of P-cadence (registrations/prereg_p-cadence.md): a coordinator with the drones' district menus and a
one-tick cadence (centre-local1), against the stored span-study comparators on the same cells.

Registered (section 5): H1 (primary): mean series slope of (centre-local1 - threshold2-v2) on log2(N / 8) < 0. Secondary
family (Holm over three): S1 slope of (centre-local1 - hierarchy) > 0; S2 slope of (centre-local1 - best) < 0; S3 mean
of (centre-local1 - threshold2-v2) at 128 drones < 0. Methods: (a) two-way cluster bootstrap (world instances within
world type x models, 10,000 resamples); (b) mixed model with a random intercept for the world instance, t with 4 df.
Supported = both Holm-adjusted one-sided p < 0.05 with the predicted sign. Sensitivity: the span study's one-way
bootstrap. Everything else is descriptive and labelled so.

Writes the section HEAD of experiments/RESULTS_NC.md (replacing an earlier version of the same section only) and
experiments/nc/v30/P-cadence/summary.md and results.json.

  python3 scripts/nc_v30_p_cadence.py [--B 10000] [--bpB 2000]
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

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

import nc_centre as NCA  # noqa: E402
import nc_planner_tool as P  # noqa: E402
import nc_span as NS  # noqa: E402
import nc_v28_analyses as V  # noqa: E402
import nc_v30_p_cadence_run as R  # noqa: E402

HEAD = "## P-cadence: a coordinator with district menus and a one-tick cadence (pre-registered)"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
OUT = R.OUT
NEW, RAW, THR = R.DESIGN, NCA.RAW, NCA.THR
CHEAP = list(NCA.CHEAP)
SIZES = R.SIZES
MLAB = dict(P.MLAB)
DLAB = dict(P.DLAB, **{NEW: "district-menu, one-tick coordinator"})
s3, f3, pts, pf, md_table = V.s3, V.f3, V.pts, V.pf, V.md_table


# ----------------------------------------------------------------------------- data
def load():
    al, cl = NCA.load(NCA.SOURCES + (("cadence", R.SPAN_OUT),))
    al = al[al.model.isin(CHEAP)].copy()
    cl = cl[cl.model.isin(CHEAP)].copy() if len(cl) else cl
    return al, cl


def complete_instances(al) -> pd.DataFrame:
    """Registered fallback (section 7): keep world instances complete for every model and size of the new arm."""
    D = al[al.design == NEW]
    full = D.groupby(["world", "seed"]).apply(lambda g: len(g.groupby(["model", "n"])) == len(CHEAP) * len(SIZES))
    keep = {k for k, v in full.items() if v}
    return al[[((w, s) in keep) for w, s in zip(al.world, al.seed)]].copy(), keep


# ----------------------------------------------------------------------------- tests
def test(d: pd.DataFrame, alt: str, B: int) -> dict:
    """NS.test (mixed model with 4 df, one-way bootstrap) plus the registered two-way bootstrap p."""
    r = NS.test(d[["world", "model", "seed", "value"]], alt, B)
    bs2 = NS.boot(d, NS.stat_mean(d), B, seed=1, two_way=True)
    r["p_2w"] = float(max(((bs2 >= 0) if alt == "less" else (bs2 <= 0)).mean(), 1.0 / B)) if len(bs2) else np.nan
    r["alt"] = alt
    return r


def verdict(r, ha, hb):
    right = (r["est"] < 0) if r["alt"] == "less" else (r["est"] > 0)
    if ha < 0.05 and hb < 0.05 and right:
        return "supported"
    if right and ha < 0.05:
        return "bootstrap only"
    if right and hb < 0.05:
        return "mixed model only"
    return "not supported"


def registered(A: pd.DataFrame, B: int) -> list:
    specs = [("H1", "primary", "slope of (new - threshold drones) per doubling", V.slopes(A, NEW, THR), "less"),
             ("S1", "secondary", "slope of (new - raw-report coordinator) per doubling", V.slopes(A, NEW, RAW),
              "greater"),
             ("S2", "secondary", "slope of (new - best of bee, Mosaic, threshold drones) per doubling",
              V.slopes(A, NEW, "best"), "less"),
             ("S3", "secondary", "new - threshold drones at 128 drones (fraction rescued)",
              V.diff_cells(A, NEW, THR, n=128)[["world", "model", "seed", "value"]], "less")]
    out = []
    for key, fam, lab, d, alt in specs:
        r = test(d, alt, B)
        r.update(key=key, family=fam, label=lab, per_model={m: float(d[d.model == m].value.mean()) for m in CHEAP},
                 per_world={w: float(d[d.world == w].value.mean()) for w in sorted(d.world.unique())},
                 against=int(((d.value > 0) if alt == "less" else (d.value < 0)).sum()),
                 agree=int(((d.value < 0) if alt == "less" else (d.value > 0)).sum()))
        out.append(r)
    for fam in ("primary", "secondary"):
        rows = [r for r in out if r["family"] == fam]
        ha = NS.holm([r["p_2w"] for r in rows])
        hb = NS.holm([r["p_b"] for r in rows])
        for r, a, b in zip(rows, ha, hb):
            r["holm_2w"], r["holm_b"] = a, b
            r["verdict"] = verdict(r, a, b)
    return out


# ----------------------------------------------------------------------------- descriptive
def level_table(A):
    rows = []
    for w in ("simple", "complex"):
        for d in (NEW, RAW, THR, "best", NCA.BEE, NCA.MOS, NCA.CON):
            X = A[(A.design == d) & (A.world == w)]
            if not len(X):
                continue
            rows.append([w, DLAB.get(d, d)] + [f"{X[X.n == n].score.mean():.3f}" if (X.n == n).any() else "-"
                                                for n in SIZES])
    return rows


def descriptive_slopes(A, B):
    rows = []
    for comp, clab in V.COMPS + [(RAW, "raw-report coordinator (stored)")]:
        for design in (NEW, RAW):
            if design == RAW and comp == RAW:
                continue
            s = V.slopes(A, design, comp)
            if not len(s):
                continue
            e, lo, hi = NS.mean_ci(s, B)
            bs2 = NS.boot(s, NS.stat_mean(s), B, seed=1, two_way=True)
            lo2, hi2 = np.percentile(bs2, [2.5, 97.5])
            per = s.groupby("model").value.mean()
            rows.append({"design": design, "comp": comp, "clab": clab, "n": len(s), "est": e, "lo2": lo2, "hi2": hi2,
                         "lo1": lo, "hi1": hi, **{m: float(per.get(m, np.nan)) for m in CHEAP}})
    return rows


def breakpoints(A, bpB):
    rows = []
    for comp, clab in V.COMPS:
        for m in CHEAP:
            for design in (NEW, RAW):
                cur = P.curves(A, design, m, comp)
                if not cur:
                    continue
                bp = P.breakpoint(cur, bpB)
                x0 = math.log2(bp["sizes"][0]) + 1e-12
                rows.append({"comp": comp, "clab": clab, "model": m, "design": design,
                             "D": ", ".join(f"{n}: {pts(v)}" for n, v in zip(bp["sizes"], bp["D"])),
                             "nstar": P.nfmt(bp["x"], bp["kind"], bp["sizes"][0]),
                             "ci": f"[{P.nfmt(bp['lo'], 'below' if bp['lo'] <= x0 else None)}, "
                                   f"{P.nfmt(bp['hi'], 'below' if bp['hi'] <= x0 else None)}]",
                             "x": bp["x"], "kind": bp["kind"]})
    return rows


def mechanism(A):
    rows = []
    for d in (NEW, RAW):
        for n in SIZES:
            X = A[(A.design == d) & (A.n == n)]
            if not len(X):
                continue
            rows.append([DLAB[d], n, f"{X.calls.mean():.1f}", f"{100 * X.idle.mean():.1f}",
                         f"{100 * X.quality.mean():.1f}",
                         f"{100 * X.dup_ord.mean():.1f}", f"{100 * X.stale_ord.mean():.1f}",
                         f"{100 * X.far_ord.mean():.1f}", f"{X.in_coord.mean():,.0f}",
                         f"{100 * X.trunc_coord.mean():.2f}"])
    return rows


def unread_share(cl):
    out = {}
    for d in (NEW, RAW):
        X = cl[cl.design == d]
        for n in SIZES:
            Y = X[X.n == n]
            out[(d, n)] = float(Y.missing.sum() / max(1, Y.ready.sum())) if len(Y) else np.nan
    return out


def spend():
    rows = R.CBR.ledger_rows(R.OUT / "spend.jsonl")
    ep = [r for r in rows if r.get("row") == "episode"]
    fa = [r for r in rows if r.get("row") == "failed_attempt"]
    by = {}
    for r in ep:
        b = by.setdefault(r["model"], {"episodes": 0, "api": 0.0, "list": 0.0, "calls": 0, "trunc": 0})
        b["episodes"] += 1
        b["api"] += r["api_usd"]
        b["list"] += r["list_usd"]
        b["calls"] += r["calls"]
        b["trunc"] += r["truncated"]
    return {"by_model": by, "api_total": sum(r["api_usd"] for r in ep) + sum(r.get("api_usd", 0) for r in fa),
            "failed_attempts": len(fa), "failed_api": sum(r.get("api_usd", 0) for r in fa), "episodes": len(ep)}


# ----------------------------------------------------------------------------- report
def civ(e, lo, hi, f=s3):
    return f"{f(e)} [{f(lo)}, {f(hi)}]"


def build(B, bpB):
    al, cl = load()
    A, keep = complete_instances(al)
    n_new = int((A.design == NEW).sum())
    regs = registered(A, B)
    lv = level_table(A)
    ds = descriptive_slopes(A, B)
    bps = breakpoints(A, bpB)
    mech = mechanism(A)
    unr = unread_share(cl)
    sp = spend()
    c8 = V.diff_cells(A, NEW, RAW, n=8)[["world", "model", "seed", "value"]]
    e8 = NS.mean_ci(c8, B)
    c128 = V.diff_cells(A, NEW, RAW, n=128)[["world", "model", "seed", "value"]]
    e128 = NS.mean_ci(c128, B)
    L = [HEAD, "",
         "Registration: paper_nc/notes/prereg_p-cadence.md (committed and pushed before the first episode). Analysis: "
         "scripts/nc_v30_p_cadence.py. Episodes: experiments/nc/v30/P-cadence/span (new arm `centre-local1`); "
         "comparators: the stored span-study episodes of the same cells.", "",
         f"Design: the raw-report coordinator with (i) district menus (each idle drone chooses among its district's 16 "
         f"areas and reported sites, relay and return) and (ii) a one-tick cadence (coord_every = 1); Gemini 2.5 "
         f"Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B; simple and complex span worlds; 8 to 128 drones; seeds 0 to "
         f"2. Episodes analysed: {n_new} of 90; complete world instances: {len(keep)} of 6.", "",
         "### Registered tests", "",
         "Methods: (a) two-way cluster bootstrap over world instances (within world type) and models, 10,000 "
         "resamples; (b) mixed model with a random intercept for the world instance, t with 4 df. Holm within each "
         "family; supported = both adjusted one-sided p < 0.05. One-way bootstrap (models fixed): sensitivity.", ""]
    rows = []
    for r in regs:
        rows.append([r["key"], r["label"], r["units"], s3(r["est"]), f"[{s3(r['lo2'])}, {s3(r['hi2'])}]",
                     f"[{s3(r['lo'])}, {s3(r['hi'])}]", f"{s3(r['lmm'])} ({f3(r['se'])})",
                     pf(r["p_2w"]), pf(r["p_b"]), pf(r["holm_2w"]), pf(r["holm_b"]),
                     f"{r['agree']} / {r['against']}", r["verdict"]])
    L += md_table(["test", "statistic", "units", "estimate", "95% CI two-way", "95% CI one-way", "mixed model (SE)",
                   "p two-way", "p mixed", "Holm p two-way", "Holm p mixed", "units with / against", "verdict"],
                  rows) + [""]
    L += ["Per model (mean of the units): " + "; ".join(
        f"{r['key']}: " + ", ".join(f"{MLAB[m]} {s3(r['per_model'][m])}" for m in CHEAP) for r in regs) + ".", ""]
    L += ["Per world: " + "; ".join(
        f"{r['key']}: " + ", ".join(f"{w} {s3(v)}" for w, v in r["per_world"].items()) for r in regs) + ".", ""]
    L += ["### Descriptive (not registered as tests)", "",
          "Fraction rescued, mean over models and seeds:", ""]
    L += md_table(["world", "design"] + [str(n) for n in SIZES], lv) + [""]
    L += [f"New arm minus the stored raw-report coordinator: with 8 drones (one district, so the menus are identical and "
          f"only the cadence differs) {civ(*e8, f=pts)} points; with 128 drones {civ(*e128, f=pts)} points (one-way "
          f"bootstrap intervals, 18 cells each).", ""]
    L += ["Slopes per doubling against every fixed comparator (series means; intervals two-way and one-way bootstrap):",
          ""]
    L += md_table(["design", "comparator", "series", "slope", "95% CI two-way", "95% CI one-way"]
                  + [MLAB[m] for m in CHEAP],
                  [[DLAB[r["design"]], r["clab"], r["n"], s3(r["est"]), f"[{s3(r['lo2'])}, {s3(r['hi2'])}]",
                    f"[{s3(r['lo1'])}, {s3(r['hi1'])}]"] + [s3(r[m]) for m in CHEAP] for r in ds]) + [""]
    L += ["Breakpoint N* (team size from which the coordinator stays behind the comparator; interpolated on log2 N; "
          "95% interval over seeds, 2,000 resamples):", ""]
    L += md_table(["comparator", "model", "design", "D(N) in points", "N*", "95% CI"],
                  [[r["clab"], MLAB[r["model"]], DLAB[r["design"]], r["D"], r["nstar"], r["ci"]] for r in bps]) + [""]
    L += ["Mechanism, mean over episodes (idle: share of alive drone-ticks waiting for an order; order quality: share of "
          "a call's ordered drones with a valid, non-duplicate, non-stale order; far: share of area and site orders "
          "sending a drone to another district):", ""]
    L += md_table(["design", "N", "calls / episode", "idle %", "order quality %", "duplicate site %", "stale site %",
                   "far %", "prompt tokens / call", "truncated %"], mech) + [""]
    L += ["Unreadable or out-of-range orders, share of ordered drones: " + "; ".join(
        f"{DLAB[d]} " + ", ".join(f"{n}: {100 * unr[(d, n)]:.2f}%" for n in SIZES if np.isfinite(unr[(d, n)]))
        for d in (NEW, RAW)) + ".", ""]
    L += ["### Spend", "",
          f"Live API spend US${sp['api_total']:.3f} of the US$6.00 cap ({sp['episodes']} episodes; "
          f"{sp['failed_attempts']} failed attempts costing US${sp['failed_api']:.3f}). By model: " + "; ".join(
              f"{MLAB[m]} {v['episodes']} episodes, API US${v['api']:.3f}, list US${v['list']:.3f}, {v['calls']} calls, "
              f"{v['trunc']} truncated" for m, v in sp["by_model"].items()) + ".", ""]
    S = summary_md(regs, ds, mech, sp, e8, e128, n_new, A)
    res = {"registered": [{k: (v if not isinstance(v, (np.floating, np.integer)) else float(v)) for k, v in r.items()}
                          for r in regs],
           "slopes": ds, "breakpoints": bps, "spend": sp, "episodes": n_new, "instances": sorted(map(list, keep)),
           "c8": list(e8), "c128": list(e128)}
    return "\n".join(L) + "\n", res, S


def rng(rows, i) -> str:
    v = [float(r[i]) for r in rows]
    return f"{min(v):.1f}% to {max(v):.1f}%"


def summary_md(regs, ds, mech, sp, e8, e128, n_new, A) -> str:
    """experiments/nc/v30/P-cadence/summary.md, every number computed here."""
    R_ = {r["key"]: r for r in regs}
    raw_thr = next(r for r in ds if r["design"] == RAW and r["comp"] == THR)
    h1 = R_["H1"]
    share = 1 - h1["est"] / raw_thr["est"]
    lv = A.groupby(["design", "world", "n"]).score.mean()
    calls = sum(v["calls"] for v in sp["by_model"].values())
    trunc = sum(v["trunc"] for v in sp["by_model"].values())
    L = ["# P-cadence summary: a coordinator with the drones' district menus and a one-tick cadence", "",
         "Generated by scripts/nc_v30_p_cadence.py. Registration: paper_nc/notes/prereg_p-cadence.md (committed and "
         "pushed before the first episode). Full tables: experiments/RESULTS_NC.md, section \"" + HEAD[3:] + "\".", "",
         "## What ran", "",
         f"The span study's raw-report coordinator with district-only menus for each idle drone and a one-tick cadence "
         f"(design centre-local1, rescueenv/centre_cadence.py); Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss "
         f"20B; simple and complex span worlds; 8 to 128 drones; seeds 0 to 2, paired with the stored comparators. "
         f"{n_new} of 90 episodes; {sp['failed_attempts']} failed attempts. Before any call: rule-based dry run and a "
         f"cache-only replay reproducing the stored 8-drone coordinator episodes exactly at the old cadence.", "",
         "## Registered outcomes", "",
         "Supported = both Holm-adjusted one-sided p < 0.05 (two-way cluster bootstrap over world instances and models; "
         "mixed model with a random intercept for the world instance, 4 df).", ""]
    L += md_table(["test", "estimate", "95% CI two-way", "mixed model (SE)", "Holm p bootstrap / mixed", "verdict"],
                  [[f"{r['key']}: {r['label']}", s3(r["est"]), f"[{s3(r['lo2'])}, {s3(r['hi2'])}]",
                    f"{s3(r['lmm'])} ({f3(r['se'])})", f"{pf(r['holm_2w'])} / {pf(r['holm_b'])}", r["verdict"]]
                   for r in regs]) + [""]
    L += [f"Stored raw-report coordinator against threshold drones on the same series: {s3(raw_thr['est'])} "
          f"[{s3(raw_thr['lo2'])}, {s3(raw_thr['hi2'])}] per doubling. H1 per model: "
          + ", ".join(f"{MLAB[m]} {s3(h1['per_model'][m])}" for m in CHEAP)
          + f"; {h1['agree']} of {h1['units']} series declined.", "",
          "## Descriptive extras (not registered tests)", "",
          f"- With 128 drones: new coordinator {lv[(NEW, 'simple', 128)]:.3f} (simple) and {lv[(NEW, 'complex', 128)]:.3f}"
          f" (complex); raw-report coordinator {lv[(RAW, 'simple', 128)]:.3f} and {lv[(RAW, 'complex', 128)]:.3f}; "
          f"threshold drones {lv[(THR, 'simple', 128)]:.3f} and {lv[(THR, 'complex', 128)]:.3f}.",
          f"- Cadence alone (8 drones, one district, identical menus): new minus raw-report coordinator "
          f"{civ(*e8, f=pts)} points; at 128 drones {civ(*e128, f=pts)} points.",
          f"- Idle drone-ticks waiting for orders: new coordinator {rng(mech[:5], 3)}, raw-report "
          f"{rng(mech[5:], 3)}; cross-district orders {rng(mech[:5], 7)} against {rng(mech[5:], 7)}; order quality {mech[0][4]}% (8) to {mech[4][4]}% (128) against "
          f"{mech[5][4]}% to {mech[9][4]}%; duplicate site assignments {mech[0][5]}% to {mech[4][5]}%; calls per "
          f"episode {mech[0][2]} to {mech[4][2]} against {mech[5][2]} to {mech[9][2]}.",
          "- Breakpoints against each fixed comparator: see RESULTS_NC.md (wide intervals).", "",
          "## Spend", "",
          f"US${sp['api_total']:.3f} of live API spend against the approved US$6.00 cap; " + "; ".join(
              f"{MLAB[m]} US${v['api']:.3f}" for m, v in sp["by_model"].items())
          + f"; {calls} calls, {trunc} truncated replies. Ledger: experiments/nc/v30/P-cadence/spend.jsonl.", "",
          "## What it means for the referee concern (W1)", ""]
    if h1["verdict"] == "supported":
        L += [f"Removing both asymmetries at once reduced the decline against threshold drones from "
              f"{s3(raw_thr['est'])} to {s3(h1['est'])} per doubling (about {100 * share:.0f}% of it), but the "
              f"remaining decline is negative under both registered methods. The decline survives a coordinator given "
              f"the drones' own menus and cadence; menu scope and cadence account for part of its size, not all of it."]
    else:
        L += [f"The decline against threshold drones went from {s3(raw_thr['est'])} to {s3(h1['est'])} per doubling "
              f"and H1 was {h1['verdict']}: the stored decline cannot be separated from menu scope and cadence."]
    return "\n".join(L) + "\n"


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
    ap.add_argument("--bpB", type=int, default=2000)
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    md, res, summ = build(a.B, a.bpB)
    print(md)
    print(summ)
    if not a.no_write:
        write_results(md)
        (OUT / "summary.md").write_text(summ)
        (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
