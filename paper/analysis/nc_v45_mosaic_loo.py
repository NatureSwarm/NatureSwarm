#!/usr/bin/env python3
"""Analysis of v45 S4 'mosaic-loo' (registrations/prereg_v45_mosaic-loo.md).

L_m = fraction rescued of the intact design minus that of the design without module m, paired by cell (world or mission,
model, seed). Families (one-sided, L_m > 0; Holm within each family and method):
  primary   (span, 128 drones) coverage, status, verify, pairing
  secondary (span, 128 drones) contact (neighbour-only relay), fade
  failure   (rescue-blackout and rescue-basefail pooled, 8 drones) coverage, status, verify, pairing
Methods (scripts/nc_span.py test): (a) cluster bootstrap, seeds resampled within world type (or mission), models fixed,
10,000 resamples, one-sided p = share at or below 0 (at least 1/10,000); (b) REML mixed model on the cell differences,
fixed model effects, sum-coded world (mission) effect, random intercept for the world instance (mission-seed cell), t
with instances minus world types degrees of freedom (6 span; 18 missions). Supported = both Holm-adjusted p < 0.05 with
a positive estimate. Descriptive: L_m per model and world/mission, calls and prompt tokens per arm, Mosaic's counters.

Reads experiments/nc/v45/mosaic-loo/episodes (and S3's intact MN cells); writes results.json and appends (or replaces)
the section HEAD of experiments/RESULTS_NC.md.

  python3 scripts/nc_v45_mosaic_loo.py [--B 10000] [--no-write]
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
warnings.filterwarnings("ignore")

import nc_span as NS  # noqa: E402
import nc_v45_mosaic_loo_run as R  # noqa: E402

HEAD = "## v45 S4: Mosaic leave-one-out (pre-registered)"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
MLAB = {R.G25: "Gemini 2.5 Flash-Lite", R.OSS: "gpt-oss 20B"}
MODLAB = {"coverage": "coverage record", "status": "status of other drones", "verify": "sites found empty",
          "pairing": "calls for a second drone", "contact": "neighbour-only relay", "fade": "10-tick fading"}
FAMILIES = [("primary", "span", R.PRIMARY), ("secondary", "span", R.SECONDARY), ("failure", "std", R.PRIMARY)]
COUNTERS = ["roost_offers", "roost_merges", "mosaic_faded", "found", "decisions"]


def load(base: Path = None) -> pd.DataFrame:
    rows = []
    for j in R.all_jobs():
        p = R.compact_path(j) if base is None else base / R.rel(j)
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        kind = "std" if j[1] in R.MISSIONS else "span"
        arms = R.STD_ARMS if kind == "std" else R.SPAN_ARMS
        c = r.get("calls") or {}
        rows.append({"kind": kind, "world": j[1], "model": j[4], "seed": j[5], "design": j[3], "module": arms[j[3]],
                     "score": float(r["score"]), "dead": r.get("dead"), "calls": c.get("n"),
                     "in_tok": c.get("in_tok"), "out_tok": c.get("out_tok"),
                     "api": float(((r.get("api") or {}).get("cost_usd")) or 0.0),
                     "source": "S3" if p.is_relative_to(R.S3_COMPACT) else "S4",
                     **{f"c_{k}": (r.get("counts") or {}).get(k, 0) for k in COUNTERS},
                     **{f"t_{k}": (r.get("tasks") or {}).get(k, 0) for k in ("search", "site", "wait", "relay")}})
    return pd.DataFrame(rows)


def cells(A: pd.DataFrame, kind: str, module: str) -> pd.DataFrame:
    """Paired cell differences full - arm without module; complete instances only (every model present in the study's
    records for this kind)."""
    a = A[A.kind == kind]
    full = a[a.module == "full"].set_index(["world", "model", "seed"]).score
    arm = a[a.module == module].set_index(["world", "model", "seed"]).score
    d = (full - arm).dropna().rename("value").reset_index()
    if not len(d):
        return d
    models = sorted(d.model.unique())
    ok = d.groupby(["world", "seed"]).model.nunique()
    keep = set(ok[ok == len(models)].index)
    return d[[(w, s) in keep for w, s in zip(d.world, d.seed)]].reset_index(drop=True)


def registered(A: pd.DataFrame, B: int) -> list:
    out = []
    for fam, kind, mods in FAMILIES:
        res = []
        for m in mods:
            d = cells(A, kind, m)
            res.append((m, d, NS.test(d[["world", "seed", "model", "value"]], "greater", B) if len(d) >= 4 else None))
        ha = NS.holm([r[2]["p_a"] if r[2] else np.nan for r in res])
        hb = NS.holm([r[2]["p_b"] if r[2] else np.nan for r in res])
        for (m, d, t), pa, pb in zip(res, ha, hb):
            row = {"family": fam, "kind": kind, "module": m, "key": f"L_{m}" + (" (missions)" if kind == "std" else ""),
                   "cells": len(d), "models": sorted(d.model.unique()) if len(d) else [],
                   "holm_a": pa, "holm_b": pb}
            if t:
                row.update({k: t[k] for k in ("est", "lo", "hi", "lo2", "hi2", "p_a", "lmm", "se", "df", "p_b", "pos",
                                              "neg", "ols")})
                sup = t["est"] > 0 and pa < 0.05 and pb < 0.05
                hurts = t["est"] < 0 and t["hi"] < 0
                row["verdict"] = "supported" if sup else ("not supported; removing it helped (CI below 0)" if hurts
                                                          else "not supported")
            else:
                row["verdict"] = "not tested (too few cells)"
            out.append(row)
    return out


def descriptive(A: pd.DataFrame, B: int) -> dict:
    D = {"by_model_world": {}, "arms": {}}
    for fam, kind, mods in FAMILIES:
        for m in mods:
            d = cells(A, kind, m)
            for (w, md), g in d.groupby(["world", "model"]):
                D["by_model_world"][f"{kind}|{m}|{w}|{md}"] = {"mean": float(g.value.mean()), "n": int(len(g)),
                                                               "pos": int((g.value > 1e-9).sum()),
                                                               "neg": int((g.value < -1e-9).sum())}
    for (kind, design), g in A.groupby(["kind", "design"]):
        full = A[(A.kind == kind) & (A.module == "full")]
        D["arms"][f"{kind}|{design}"] = {
            "module_removed": g.module.iloc[0], "episodes": int(len(g)), "score": float(g.score.mean()),
            "score_by_world": {w: float(x.score.mean()) for w, x in g.groupby("world")},
            "score_by_model": {m: float(x.score.mean()) for m, x in g.groupby("model")},
            "calls": float(g.calls.mean()), "in_tok": float(g.in_tok.mean()),
            "tok_ratio": float(g.in_tok.mean() / full.in_tok.mean()) if len(full) else None,
            "dead": float(g.dead.mean()), "api": float(g.api.sum()),
            **{k: float(g[k].mean()) for k in g.columns if k.startswith(("c_", "t_"))}}
    return D


def spend() -> dict:
    rows = [r for r in R.CBR.ledger_rows(R.LEDGER) if r.get("row") in ("episode", "failed_attempt")]
    ep = [r for r in rows if r["row"] == "episode"]
    fa = [r for r in rows if r["row"] == "failed_attempt"]
    by = {}
    for r in ep:
        k = f"{MLAB.get(r['model'], r['model'])} {'missions' if r['world'] in R.MISSIONS else 'span'}" + \
            (" (development)" if r.get("seed", 0) < 4500 else "")
        v = by.setdefault(k, {"episodes": 0, "api": 0.0, "list": 0.0, "calls": 0})
        v["episodes"] += 1
        v["api"] += float(r.get("api_usd", 0))
        v["list"] += float(r.get("list_usd", 0))
        v["calls"] += int(r.get("calls", 0))
    return {"api_total": float(sum(float(r.get("api_usd", 0)) for r in rows)), "episodes": len(ep),
            "failed_attempts": len(fa), "failed_api": float(sum(float(r.get("api_usd", 0)) for r in fa)), "by": by}


def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def pf(x):
    if x is None or not np.isfinite(x):
        return "-"
    return "<0.0001" if x < 1e-4 else f"{x:.4f}"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |"
                                                                       for r in rows]


def build(B: int, base: Path = None):
    A = load(base)
    A = A[A.seed >= 4500]
    regs = registered(A, B)
    D = descriptive(A, B)
    sp = spend()
    n_span = int((A.kind == "span").sum())
    n_std = int((A.kind == "std").sum())
    n_s3 = int((A.source == "S3").sum())
    L = [HEAD, "",
         "Registration: paper_nc/notes/prereg_v45_mosaic-loo.md (commit 261d48a55, pushed before any held-out "
         "episode; amendment Z0 froze the code). Runner scripts/nc_v45_mosaic_loo_run.py, analysis "
         "scripts/nc_v45_mosaic_loo.py, compact records experiments/nc/v45/mosaic-loo/episodes.", "",
         f"Episodes: span 128 drones {n_span} of 112 ({n_s3} intact cells read from S3's MN cells), missions {n_std} "
         f"of 200. Models: Gemini 2.5 Flash-Lite and gpt-oss 20B; held-out seeds span 4500-4503, missions 4500-4509. "
         "L_m = intact minus the design without module m (fraction rescued); one-sided L_m > 0; supported = both "
         "Holm-adjusted p < 0.05 (bootstrap, models fixed; mixed model, t with 6 or 18 df).", "",
         "### Registered tests", ""]
    L += table(["family", "L_m", "cells", "estimate", "95% CI (bootstrap)", "mixed model (SE)", "p boot / mixed",
                "Holm p boot / mixed", "+/- cells", "verdict"],
               [[r["family"], f"{r['key']}: {MODLAB[r['module']]}", r["cells"], s3(r.get("est")),
                 f"[{s3(r.get('lo'))}, {s3(r.get('hi'))}]", f"{s3(r.get('lmm'))} ({r.get('se', float('nan')):.3f})",
                 f"{pf(r.get('p_a'))} / {pf(r.get('p_b'))}", f"{pf(r['holm_a'])} / {pf(r['holm_b'])}",
                 f"{r.get('pos', '-')}/{r.get('neg', '-')}", r["verdict"]] for r in regs]) + [""]
    L += ["### Fraction rescued, calls and prompt tokens per arm", ""]
    rows = []
    for kind, arms in (("span", R.SPAN_ARMS), ("std", R.STD_ARMS)):
        for d in arms:
            v = D["arms"].get(f"{kind}|{d}")
            if not v:
                continue
            ws = " / ".join(f"{x:.3f}" for x in v["score_by_world"].values())
            ms = " / ".join(f"{v['score_by_model'].get(m, float('nan')):.3f}" for m in R.MODELS)
            rows.append([("span 128" if kind == "span" else "missions"), d, v["module_removed"], v["episodes"],
                         f"{v['score']:.3f}", ws, ms, f"{v['calls']:.0f}", f"{v['in_tok'] / 1e6:.2f}M",
                         f"{v['tok_ratio']:.2f}" if v["tok_ratio"] else "-", f"{v['c_roost_offers']:.0f}",
                         f"{v['c_mosaic_faded']:.0f}", f"{v['t_site']:.0f}", f"{v['t_wait']:.0f}"])
    L += table(["condition", "arm", "removed", "episodes", "rescued", "by world (simple / complex; blackout / "
                "basefail)", "by model (G25 / gpt-oss)", "calls", "prompt tokens", "tokens / intact",
                "site offers", "faded reports", "site tasks", "wait tasks"], rows) + [""]
    L += ["### L_m per model and world or mission (mean of paired differences; cells positive / negative)", ""]
    rows = []
    for k, v in D["by_model_world"].items():
        kind, m, w, md = k.split("|")
        rows.append([kind, m, w, MLAB.get(md, md), s3(v["mean"]), v["n"], f"{v['pos']}/{v['neg']}"])
    L += table(["condition", "module", "world / mission", "model", "L_m", "cells", "+/-"], rows) + [""]
    L += ["### Spend", "",
          f"US${sp['api_total']:.3f} of live API spend against the US$28 cap (estimate US$24.2); {sp['episodes']} "
          f"episodes in the ledger, {sp['failed_attempts']} failed attempts (US${sp['failed_api']:.3f}). " + "; ".join(
              f"{k}: {v['episodes']} episodes, API US${v['api']:.3f}, list US${v['list']:.3f}, {v['calls']} calls"
              for k, v in sp["by"].items()) + ".", ""]
    md = "\n".join(L) + "\n"
    res = {"registered": regs, "descriptive": D, "spend": sp, "episodes": {"span": n_span, "std": n_std, "s3": n_s3}}
    return md, res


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
    ap.add_argument("--episodes", default="")
    a = ap.parse_args()
    md, res = build(a.B, Path(a.episodes) if a.episodes else None)
    print(md)
    if not a.no_write:
        write_results(md)
        (R.OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
