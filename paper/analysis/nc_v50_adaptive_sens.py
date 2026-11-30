#!/usr/bin/env python3
"""Analysis of v50 S7 'adaptive-threshold-sensitivity' (registrations/prereg_v50_adaptive-threshold-sensitivity.md).

Reads the compact episode records of scripts/nc_v50_adaptive_sens_run.py and uses the registered statistics unchanged
(scripts/nc_span.py test and holm through scripts/nc_v41_adaptive.py run_test): cluster bootstrap over world instances
(10,000 resamples) and REML mixed model with a random intercept for the world instance (condition fixed effects, t
reference with instances minus world types degrees of freedom, the convention of H2/H4 of P-adaptive-mosaic).

  N1-N4  variant (I5, I17, S3, S12) minus default D, mean over all registered instances > -0.03 (non-inferiority),
         Holm over four within each method; supported when both Holm-adjusted p < 0.05
  N5     worst variant; the same four tests restricted to binding instances (variant's first switch differs from D's)

  python3 scripts/nc_v50_adaptive_sens.py [--boot 10000] [--no-md] [--replace-own] [--print]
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

import nc_span as NS  # noqa: E402
import nc_v41_adaptive as NA  # noqa: E402
import nc_v50_adaptive_sens_run as RUN  # noqa: E402

HEAD = "## v50 S7 adaptive-threshold-sensitivity: do the adaptive Mosaic's hand-set switching thresholds matter? (pre-registered)"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
TABLES = RUN.OUT / "summary_tables.md"
MARGIN = 0.03
VARIANTS = ["adapt-I5", "adapt-I17", "adapt-S3", "adapt-S12"]
LAB = {"adaptive": "D (9 idle, 6 silent)", "adapt-I5": "I5 (5 idle)", "adapt-I17": "I17 (17 idle)",
       "adapt-S3": "S3 (3 silent)", "adapt-S12": "S12 (12 silent)", "hierarchy": "coordinator",
       "con-f10": "neighbour-only Mosaic with fading", "roost-v1": "hand-made Mosaic", "router-obs": "router-obs"}
s3, f3, pf, ci, table = NA.s3, NA.f3, NA.pf, NA.ci, NA.table


def load() -> pd.DataFrame:
    rows = []
    for p in sorted(RUN.R.COMPACT.glob("*/*/*/s*.json")):
        r = json.loads(p.read_text())
        rt = r.get("router") or {}
        c = r["calls"]
        rows.append({"kind": r["kind"], "cond": r["cond"], "world": r["world"], "n": int(r["n"]), "design": r["arm"],
                     "seed": int(r["seed"]), "score": r["score"], "calls": c["n"], "in_tok": c["in_tok"],
                     "out_tok": c["out_tok"], "list_usd": r["llm"].get("cost_usd", 0.0),
                     "api_usd": (r.get("api") or {}).get("cost_usd", 0.0),
                     "violations": r["violations"], "switched": rt.get("drones_switched"),
                     "first_switch": rt.get("first_switch"), "all_switched": rt.get("all_switched"),
                     "reasons": ",".join(rt.get("reasons") or [])})
    return pd.DataFrame(rows)


def pairs(df, a, b="adaptive") -> pd.DataFrame:
    """One row per world instance: a minus b, with the columns NS.test expects (world = cluster type, n = condition)."""
    D = df[df.design.isin([a, b])].assign(fs=lambda x: x.first_switch.fillna(-1.0))
    W = D.pivot_table(index=["kind", "cond", "world", "n", "seed"], columns="design", values="score", aggfunc="mean")
    F = D.pivot_table(index=["kind", "cond", "world", "n", "seed"], columns="design", values="fs", aggfunc="first")
    if a not in W or b not in W:
        return pd.DataFrame()
    d = (W[a] - W[b]).dropna().rename("value").reset_index()
    fa = F[a].reindex(pd.MultiIndex.from_frame(d[["kind", "cond", "world", "n", "seed"]])).to_numpy()
    fb = F[b].reindex(pd.MultiIndex.from_frame(d[["kind", "cond", "world", "n", "seed"]])).to_numpy()
    d["binding"] = [not (x == y) for x, y in zip(fa.astype(float), fb.astype(float))]
    d["model"] = RUN.G25
    d["n"] = d["cond"]                    # condition fixed effects
    return d


def test_set(frames: dict, B: int, label: str):
    T = {a: NA.run_test(d, "greater", B, shift=MARGIN) if d is not None and len(d) >= 2 else None for a, d in frames.items()}
    pa = NS.holm([T[a]["p_a"] if T[a] else np.nan for a in frames])
    pb = NS.holm([T[a]["p_b"] if T[a] else np.nan for a in frames])
    out = []
    for (a, r), ha, hb in zip(T.items(), pa, pb):
        v = "not run" if r is None else ("holds" if ha < 0.05 and hb < 0.05 else
                                         "bootstrap only" if ha < 0.05 else "mixed model only" if hb < 0.05 else "does not hold")
        out.append({"arm": a, "r": r, "holm_a": ha, "holm_b": hb, "verdict": v})
    return out


def markdown(df: pd.DataFrame, B: int) -> str:
    L = [HEAD, ""]
    n_ep = len(df)
    L.append("Pre-registration: paper_nc/notes/prereg_v50_adaptive-threshold-sensitivity.md (committed and pushed before any "
             "held-out episode; code frozen by hash in amendment Z0). Design variants: rescueenv/v50_adapt_variants.py "
             "(AdaptSpec of the frozen rescueenv/mosaic_adapt.py with one threshold moved); runner "
             "scripts/nc_v50_adaptive_sens_run.py; analysis scripts/nc_v50_adaptive_sens.py. Gemini 2.5 Flash-Lite; "
             f"{n_ep} compact episode records in experiments/nc/v50/adaptive-threshold-sensitivity/episodes; API spend "
             f"US${RUN.R.spent():.2f} (cap US$30).")
    L.append("")
    full = {a: pairs(df, a) for a in VARIANTS}
    L.append("### N1-N4: variant minus default D over all registered instances, non-inferiority margin -0.03 "
             "(Holm over four within each method)")
    L.append("")
    P = test_set(full, B, "all")
    rows = []
    for p in P:
        r = p["r"]
        rows.append([LAB[p["arm"]], r["units"] if r else "-", ci(r), f"{r['pos']} / {r['neg']}" if r else "-",
                     pf(r["p_a"]) if r else "-", pf(p["holm_a"]),
                     f"{s3(r['lmm'])} (SE {f3(r['se'])}, df {r['df']})" if r else "-", pf(r["p_b"]) if r else "-",
                     pf(p["holm_b"]), p["verdict"]])
    L += table(["variant", "instances", "mean difference [95% bootstrap CI]", "instances above / below 0", "bootstrap p",
                "Holm", "mixed model", "t p", "Holm", "non-inferior (N)"], rows)
    L.append("")
    L.append("p values test H0: difference <= -0.03. Instances where the variant is identical to D by construction "
             "enter with a difference of exactly 0 (dilution, stated in the registration).")
    L.append("")
    ests = [(a, NA.run_test(d, "greater", B)) for a, d in full.items() if len(d) >= 2]
    if ests:
        a, r = min(ests, key=lambda x: x[1]["est"])
        L.append(f"N5 (worst variant, secondary): {LAB[a]}, mean difference {ci(r)} (95% bootstrap interval; interval "
                 f"excludes 0: {'yes' if r['lo'] > 0 or r['hi'] < 0 else 'no'}). Variants whose interval excludes 0: "
                 + (", ".join(LAB[x] for x, rr in ests if rr['lo'] > 0 or rr['hi'] < 0) or "none") + ".")
        L.append("")
    L.append("### N5: the same four tests restricted to binding instances (first switch differs from D's; post hoc subset, descriptive)")
    L.append("")
    bind = {a: d[d.binding].reset_index(drop=True) for a, d in full.items()}
    rows = []
    for a, d in bind.items():
        if len(d) >= 2:
            r = NA.run_test(d, "greater", B, shift=MARGIN)
            r0 = NA.run_test(d, "greater", B)
            rows.append([LAB[a], len(d), f"{len(full[a])}", ci(r0), f"{pf(r['p_a'])} / {pf(r['p_b'])}"])
        else:
            rows.append([LAB[a], len(d), f"{len(full[a])}", "-", "-"])
    L += table(["variant", "binding instances", "all instances", "mean difference [95% bootstrap CI]",
                "p against -0.03 (bootstrap / t, uncorrected)"], rows)
    L.append("")
    # ---- by condition group
    L.append("### Mean fraction rescued by condition (seeds in brackets)")
    L.append("")
    arms = ["adaptive"] + VARIANTS + ["hierarchy", "con-f10", "roost-v1", "router-obs"]
    rows = []
    conds = [f"span-{w}-{n}" for w in RUN.WORLDS for n in RUN.SIZES] + RUN.MISSIONS
    for c in conds:
        row = [c]
        for a in arms:
            v = df[(df.cond == c) & (df.design == a)].score
            row.append(f"{v.mean():.3f} ({len(v)})" if len(v) else "-")
        rows.append(row)
    L += table(["condition"] + [LAB[a] for a in arms], rows)
    L.append("")
    L.append("### Variant minus D by condition (mean over seeds; [identical episodes / all])")
    L.append("")
    rows = []
    for c in conds:
        row = [c]
        for a in VARIANTS:
            d = full[a]
            d = d[d.cond == c]
            row.append(f"{d.value.mean():+.3f} [{int((d.value.abs() < 1e-12).sum())}/{len(d)}]" if len(d) else "-")
        rows.append(row)
    L += table(["condition"] + [LAB[a] for a in VARIANTS], rows)
    L.append("")
    # ---- switching
    L.append("### Switching (first switch tick over episodes; share of episodes with a switch at tick 0; share of drones "
             "switched by the end; calls per episode)")
    L.append("")
    rows = []
    for grp, sel in (("span 8 drones", (df.kind == "span") & (df.n == 8)), ("span 16 drones", (df.kind == "span") & (df.n == 16)),
                     ("span 32-128 drones", (df.kind == "span") & (df.n >= 32)),
                     ("rescue-clustered/-misinfo", df.cond.isin(["rescue-clustered", "rescue-misinfo"])),
                     ("rescue-basefail", df.cond == "rescue-basefail"), ("rescue-blackout", df.cond == "rescue-blackout")):
        for a in ["adaptive"] + VARIANTS:
            g = df[sel & (df.design == a)]
            if not len(g):
                continue
            fs = g.first_switch.dropna()
            nd = g.apply(lambda r: r.n if r.kind == "span" else 8, axis=1)
            rows.append([grp, LAB[a], len(g),
                         f"{fs.median():.0f} ({fs.min():.0f}-{fs.max():.0f}); {len(fs)}/{len(g)} switch" if len(fs) else "none",
                         f"{(fs == 0).sum() / len(g):.2f}", f"{(g.switched / nd).mean():.2f}", f"{g.calls.mean():.0f}",
                         f"{g.list_usd.mean():.4f}"])
    L += table(["group", "arm", "episodes", "first switch tick: median (range); episodes switching", "switch at tick 0",
                "drones switched", "calls", "list price (US$)"], rows)
    L.append("")
    L.append(f"Provenance violations {int(df.violations.sum())}. Episodes stored {n_ep}.")
    L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--replace-own", action="store_true")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    md = markdown(load(), a.boot)
    TABLES.parent.mkdir(parents=True, exist_ok=True)
    TABLES.write_text(md + "\n")
    if a.print:
        print(md)
    if not a.no_md:
        NA.HEAD, NA.RESULTS = HEAD, RESULTS
        NA.append(md, a.replace_own)
        print("appended to", RESULTS)


if __name__ == "__main__":
    main()
