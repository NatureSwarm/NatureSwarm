#!/usr/bin/env python3
"""Analysis of v45 S3 'budget-matched' (registrations/prereg_v45_budget-matched.md).

Unit: cell (world, model, seed) at 128 drones, paired on the same world instance; value = difference of fraction
rescued between two arms.
  B1 (primary, token-matched) CB8 - T < 0; B2 (call-matched) CB1 - T < 0; B3 CB1 - H two-sided; B4 MN - CB8 > 0.
Methods (as scripts/nc_batched_centre.py / scripts/nc_span.py): (a) cluster bootstrap over world instances (seeds
resampled within world type, models fixed; 10,000 resamples; one-sided p = share of resamples on the wrong side; two-
sided = 2 x the smaller share); (b) mixed model (random intercept for the world instance, fixed model effects, sum-coded
world effect), t with instances minus world types df. Holm over B1-B4 within each method. Supported = both Holm-adjusted
p < 0.05 with the predicted sign (B3: either sign, reported). Sensitivity (not registered as a test): two-way bootstrap
(models also resampled). Manipulation checks per cell: calls CB1 / T in [0.67, 1.5]; prompt tokens CB8 / T >= 0.8.

Reads compact records: S3's (experiments/nc/v45/budget-matched/episodes) and S2's 128-drone T and H cells
(experiments/nc/v45/options-x-cadence/episodes); writes results.json, budget_response.png and appends (or replaces
its own) section HEAD of experiments/RESULTS_NC.md.

  python3 scripts/nc_v45_budget_matched.py [--B 10000] [--no-write]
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
warnings.filterwarnings("ignore")

import nc_span as NS  # noqa: E402
import nc_v45_budget_matched_run as R  # noqa: E402

HEAD = "## v45 S3: calls- and token-matched coordinator at 128 drones (pre-registered)"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
OUT = R.OUT
T, H, CB8, CB1, MN = R.T, R.H, R.CB8, R.CB1, R.MN
ARMS = R.ARMS
MODELS = R.MODELS
MLAB = {R.G25: "Gemini 2.5 Flash-Lite", R.G31: "Gemini 3.1 Flash-Lite", R.OSS: "gpt-oss 20B"}
ALAB = {T: "T threshold drones (threshold2-v2)", H: "H coordinator (hierarchy)",
        CB8: "CB8 batched coordinator, batches of 8 (token-matched)",
        CB1: "CB1 per-drone coordinator, batch 1 every tick (call-matched)", MN: "MN neighbour-only Mosaic (con-f10)"}
SPECS = [("B1", "primary", "CB8 - T (token-matched coordinator minus threshold drones)", CB8, T, "less"),
         ("B2", "secondary", "CB1 - T (call-matched coordinator minus threshold drones)", CB1, T, "less"),
         ("B3", "secondary", "CB1 - H (per-drone calls minus one call per tick), two-sided", CB1, H, "two"),
         ("B4", "secondary", "MN - CB8 (Mosaic minus token-matched coordinator)", MN, CB8, "greater")]


def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def pf(p):
    if p is None or not np.isfinite(p):
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def md_table(head, rows):
    return (["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])


# ----------------------------------------------------------------------------- data
def load(s3_base: Path = None, s2_base: Path = None) -> pd.DataFrame:
    s3_base, s2_base = s3_base or R.COMPACT, s2_base or R.S2_COMPACT
    rows = []
    for a in ARMS:
        base = s2_base if a in R.S2_ARMS else s3_base
        for m in MODELS:
            for w in R.WORLDS:
                for s in R.SEEDS:
                    p = base / m.replace("/", "_") / f"{w}-{R.N}" / a / f"s{s}.json"
                    if not p.exists():
                        continue
                    r = json.loads(p.read_text())
                    mech = r.get("mech") or {}
                    sites = "own" if a in (T, MN) else "ord"
                    rows.append({"arm": a, "model": m, "world": w, "seed": s, "score": float(r["score"]),
                                 "calls": r["calls"]["n"], "in_tok": r["calls"]["in_tok"],
                                 "out_tok": r["calls"]["out_tok"],
                                 "api_usd": float((r.get("api") or {}).get("cost_usd", 0.0) or 0.0),
                                 "list_usd": r.get("list_usd"), "unread": (r.get("llm") or {}).get("order_failures", 0),
                                 "truncated": r["calls"]["truncated"],
                                 "dup": mech.get(f"dup_{sites}"), "stale": mech.get(f"stale_{sites}"),
                                 "idle": mech.get("idle"), "coverage": r.get("coverage")})
    return pd.DataFrame(rows)


def cells(A: pd.DataFrame, a: str, b: str, col: str = "score", ratio: bool = False) -> pd.DataFrame:
    x = A[A.arm == a].set_index(["world", "model", "seed"])[col]
    y = A[A.arm == b].set_index(["world", "model", "seed"])[col]
    j = x.to_frame("a").join(y.to_frame("b"), how="inner")
    v = (j.a / j.b) if ratio else (j.a - j.b)
    return v.rename("value").reset_index()[["world", "model", "seed", "value"]]


def enough(d: pd.DataFrame) -> bool:
    """At least 4 world instances, 2 per world type (section 7)."""
    if not len(d):
        return False
    inst = d[["world", "seed"]].drop_duplicates()
    return len(inst) >= 4 and all((inst.world == w).sum() >= 2 for w in R.WORLDS)


# ----------------------------------------------------------------------------- tests
def test(d: pd.DataFrame, alt: str, B: int) -> dict:
    """nc_span.test (one-way cluster bootstrap p(a), mixed model p(b)); 'two' = two-sided (2 x the smaller one-sided
    p of each method); the two-way bootstrap p as sensitivity."""
    if alt == "two":
        rl, rg = NS.test(d, "less", B), NS.test(d, "greater", B)
        r = dict(rl)
        r["p_a"] = min(1.0, 2 * min(rl["p_a"], rg["p_a"]))
        r["p_b"] = min(1.0, 2 * min(rl["p_b"], rg["p_b"])) if np.isfinite(rl["p_b"]) else np.nan
    else:
        r = NS.test(d, alt, B)
    bs2 = NS.boot(d, NS.stat_mean(d), B, seed=1, two_way=True)
    if alt == "two":
        r["p_2w"] = float(min(1.0, max(2 * min((bs2 <= 0).mean(), (bs2 >= 0).mean()), 1.0 / B)))
    else:
        r["p_2w"] = float(max(((bs2 >= 0) if alt == "less" else (bs2 <= 0)).mean(), 1.0 / B))
    r["alt"] = alt
    r["models"] = sorted(d.model.unique())
    return r


def verdict(r, ha, hb):
    right = {"less": r["est"] < 0, "greater": r["est"] > 0, "two": True}[r["alt"]]
    if ha < 0.05 and hb < 0.05 and right:
        return "supported"
    if right and ha < 0.05:
        return "bootstrap only"
    if right and hb < 0.05:
        return "mixed model only"
    return "not supported"


def registered(A: pd.DataFrame, B: int) -> list:
    out = []
    for key, fam, lab, a, b, alt in SPECS:
        d = cells(A, a, b)
        out.append({"test": key, "family": fam, "text": lab, "a": a, "b": b, "alt": alt, "data": d,
                    "r": test(d, alt, B) if enough(d) else None})
    pa = NS.holm([t["r"]["p_a"] if t["r"] else np.nan for t in out])
    pb = NS.holm([t["r"]["p_b"] if t["r"] else np.nan for t in out])
    for t, ha, hb in zip(out, pa, pb):
        t["holm_a"], t["holm_b"] = ha, hb
        t["verdict"] = verdict(t["r"], ha, hb) if t["r"] else "not run (too few world instances)"
    return out


def checks(A: pd.DataFrame) -> dict:
    c1 = cells(A, CB1, T, "calls", ratio=True)
    c8 = cells(A, CB8, T, "in_tok", ratio=True)
    t1 = cells(A, CB1, T, "in_tok", ratio=True)
    k8 = cells(A, CB8, T, "calls", ratio=True)
    ok1 = ((c1.value >= 0.67) & (c1.value <= 1.5)) if len(c1) else pd.Series([], dtype=bool)
    ok8 = (c8.value >= 0.8) if len(c8) else pd.Series([], dtype=bool)
    return {"CB1_calls_vs_T": {"cells": len(c1), "met": int(ok1.sum()), "share": float(ok1.mean()) if len(c1) else None,
                               "mean": float(c1.value.mean()) if len(c1) else None,
                               "min": float(c1.value.min()) if len(c1) else None,
                               "max": float(c1.value.max()) if len(c1) else None,
                               "achieved": bool(len(c1) and ok1.mean() > 0.5)},
            "CB8_tokens_vs_T": {"cells": len(c8), "met": int(ok8.sum()), "share": float(ok8.mean()) if len(c8) else None,
                                "mean": float(c8.value.mean()) if len(c8) else None,
                                "min": float(c8.value.min()) if len(c8) else None,
                                "max": float(c8.value.max()) if len(c8) else None,
                                "achieved": bool(len(c8) and ok8.mean() > 0.5)},
            "CB1_tokens_vs_T_mean": float(t1.value.mean()) if len(t1) else None,
            "CB8_calls_vs_T_mean": float(k8.value.mean()) if len(k8) else None}


# ----------------------------------------------------------------------------- descriptive
def level_table(A: pd.DataFrame) -> list:
    rows = []
    for a in ARMS:
        x = A[A.arm == a]
        if not len(x):
            continue
        rows.append([ALAB[a], len(x), f3(x.score.mean()), f"{x.calls.mean():,.0f}", f"{x.in_tok.mean() / 1e6:.2f}",
                     f"{x.out_tok.mean() / 1e3:.0f}", f"{x.api_usd.mean():.3f}", f3(x.dup.astype(float).mean()),
                     f3(x.stale.astype(float).mean()), f"{x.unread.mean():.1f}", f3(x.idle.astype(float).mean())])
    return md_table(["arm", "episodes", "fraction rescued", "calls / episode", "prompt tokens (M) / episode",
                     "output tokens (k)", "API US$ / episode", "duplicate site choices", "stale site choices",
                     "unreadable orders", "idle share"], rows)


def by_model_world(A: pd.DataFrame) -> list:
    rows = []
    for m in MODELS:
        for w in R.WORLDS:
            x = A[(A.model == m) & (A.world == w)]
            r = [MLAB[m], w]
            for a in ARMS:
                y = x[x.arm == a]
                r.append(f"{y.score.mean():.3f} ({len(y)})" if len(y) else "-")
            rows.append(r)
    return md_table(["model", "world"] + [ALAB[a].split(" ")[0] for a in ARMS], rows)


def budget_response(A: pd.DataFrame) -> dict:
    """Descriptive: per model, least-squares slope of fraction rescued on log10 prompt tokens across all episodes of the
    three coordinator arms (H, CB8, CB1), and arm means of (log10 tokens, score)."""
    out = {}
    for m in MODELS:
        x = A[(A.model == m) & A.arm.isin([H, CB8, CB1])]
        sl = (float(np.polyfit(np.log10(x.in_tok), x.score, 1)[0]) if len(x) >= 3 and x.arm.nunique() >= 2
              else None)
        pts = {a: [float(np.log10(A[(A.model == m) & (A.arm == a)].in_tok).mean()),
                   float(A[(A.model == m) & (A.arm == a)].score.mean())]
               for a in ARMS if len(A[(A.model == m) & (A.arm == a)])}
        out[m] = {"coordinator_slope_per_decade": sl, "points": pts}
    return out


def plot(A: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {T: "#c0392b", H: "#7f8c8d", CB8: "#2c7fb8", CB1: "#08306b", MN: "#31a354"}
    mk = {R.G25: "o", R.G31: "s", R.OSS: "^"}
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=110)
    for a in ARMS:
        for m in MODELS:
            x = A[(A.arm == a) & (A.model == m)]
            if len(x):
                ax.scatter(x.in_tok / 1e6, x.score, s=14, alpha=0.35, color=col[a], marker=mk[m], linewidths=0)
                ax.scatter(x.in_tok.mean() / 1e6, x.score.mean(), s=70, color=col[a], marker=mk[m],
                           edgecolors="black", linewidths=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("prompt tokens per episode (millions, log scale)")
    ax.set_ylabel("fraction rescued (128 drones)")
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], marker="o", ls="", color=col[a], label=ALAB[a].split(" (")[0]) for a in ARMS]
    h2 = [Line2D([], [], marker=mk[m], ls="", color="black", label=MLAB[m]) for m in MODELS]
    ax.legend(handles=h1 + h2, fontsize=6.5, frameon=False, loc="best")
    ax.set_title("v45 S3: score against prompt-token budget (large marks: means)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def spend() -> dict:
    rows = R._rows()
    ep = [r for r in rows if r.get("row") == "episode"]
    fa = [r for r in rows if r.get("row") == "failed_attempt"]
    by = {}
    for r in ep + fa:
        d = r.get("design") or (r.get("job") or [None] * 6)[3]
        m = r.get("model") or (r.get("job") or [None] * 6)[4]
        s = r.get("seed") if r.get("seed") is not None else (r.get("job") or [None] * 6)[5]
        k = "pilot" if s == R.DEV_SEED else f"{d}|{m}"
        by[k] = by.get(k, 0.0) + float(r.get("api_usd", 0.0) or 0.0)
    return {"total_usd": round(sum(float(r.get("api_usd", 0.0) or 0.0) for r in ep + fa), 4),
            "episodes": len(ep), "failed_attempts": len(fa),
            "failed_usd": round(sum(float(r.get("api_usd", 0.0) or 0.0) for r in fa), 4),
            "by_arm_model": {k: round(v, 4) for k, v in sorted(by.items())}, "cap_usd": R.HARD_CAP}


# ----------------------------------------------------------------------------- report
def civ(r):
    return f"{s3(r['est'])} [{s3(r['lo'])}, {s3(r['hi'])}]"


def build(B: int):
    A = load()
    regs = registered(A, B)
    chk = checks(A)
    br = budget_response(A)
    sp = spend()
    L = [HEAD, "",
         "Pre-registration: paper_nc/notes/prereg_v45_budget-matched.md (registration commit 261d48a55; amendment Z0 "
         "before the first held-out episode). Runner scripts/nc_v45_budget_matched_run.py, analysis "
         "scripts/nc_v45_budget_matched.py, compact records experiments/nc/v45/budget-matched/episodes (T and H: S2's "
         "128-drone cells). Span worlds simple and complex, 128 drones, turn-based; Gemini 2.5 Flash-Lite, Gemini 3.1 "
         "Flash-Lite, gpt-oss 20B; held-out seeds 4500-4503. Unit: cell (world, model, seed); value: difference of "
         "fraction rescued. (a) cluster bootstrap over world instances, models fixed, 10,000 resamples; (b) mixed "
         "model, random intercept for the world instance, t with 6 df. Holm over B1-B4 within each method; supported "
         "= both Holm-adjusted p < 0.05 with the predicted sign.", "",
         "### Registered tests", ""]
    rows = []
    for t in regs:
        r = t["r"]
        if r is None:
            rows.append([t["test"], t["text"], t["alt"], "-", "-", "-", "-", "-", "-", "-", t["verdict"]])
            continue
        rows.append([t["test"], t["text"], {"less": "< 0", "greater": "> 0", "two": "two-sided"}[t["alt"]],
                     f"{r['units']} ({r['pos']}+/{r['neg']}-)", civ(r), pf(r["p_a"]), pf(t["holm_a"]),
                     f"{s3(r['lmm'])} ({f3(r['se'])})", pf(r["p_b"]), pf(t["holm_b"]), t["verdict"]])
    L += md_table(["test", "contrast", "prediction", "cells (+/-)", "estimate [95% CI]", "p(a)", "Holm p(a)",
                   "mixed model (SE)", "p(b)", "Holm p(b)", "verdict"], rows) + [""]
    L += ["Sensitivity (not a registered test): two-way bootstrap p (models also resampled): "
          + "; ".join(f"{t['test']} {pf(t['r']['p_2w'])}" for t in regs if t["r"]) + ".", ""]
    c1, c8 = chk["CB1_calls_vs_T"], chk["CB8_tokens_vs_T"]
    L += ["### Manipulation checks (registered, outside the family)", "",
          f"- CB1 calls / T calls in [0.67, 1.5]: {c1['met']} of {c1['cells']} cells (mean {f3(c1['mean'])}, range "
          f"{f3(c1['min'])}-{f3(c1['max'])}); call matching {'achieved' if c1['achieved'] else 'NOT achieved'}. CB1 "
          f"read {f3(chk['CB1_tokens_vs_T_mean'])} times T's prompt tokens.",
          f"- CB8 prompt tokens / T prompt tokens >= 0.8: {c8['met']} of {c8['cells']} cells (mean {f3(c8['mean'])}, "
          f"range {f3(c8['min'])}-{f3(c8['max'])}); token matching {'achieved' if c8['achieved'] else 'NOT achieved'}. "
          f"CB8 made {f3(chk['CB8_calls_vs_T_mean'])} times T's calls.", ""]
    L += ["### Fraction rescued, calls, tokens and order quality by arm (all models and worlds)", ""]
    L += level_table(A) + [""]
    L += ["Duplicate / stale site choices: share of site choices to a site already covered / already cleared, for the "
          "coordinator arms over its orders and for T and MN over the drones' own choices (scripts/nc_span.py load()).",
          "", "### Fraction rescued by model and world (episodes in brackets)", ""]
    L += by_model_world(A) + [""]
    L += ["### Budget response (descriptive)", "",
          "Slope of fraction rescued per tenfold increase of prompt tokens, coordinator arms (H, CB8, CB1) pooled, by "
          "model: " + "; ".join(f"{MLAB[m]} {s3(br[m]['coordinator_slope_per_decade'])}" for m in MODELS)
          + ". Plot: experiments/nc/v45/budget-matched/budget_response.png.", ""]
    L += [f"Spend: US${sp['total_usd']:.2f} of the US${sp['cap_usd']:.0f} cap ({sp['episodes']} episode rows, "
          f"{sp['failed_attempts']} failed attempts costing US${sp['failed_usd']:.2f}); ledger "
          "experiments/nc/v45/budget-matched/spend.jsonl.", ""]
    res = {"tests": [{k: v for k, v in t.items() if k != "data"} for t in regs], "checks": chk,
           "budget_response": br, "spend": sp, "n_episodes": {a: int((A.arm == a).sum()) for a in ARMS},
           "cells": {t["test"]: t["data"].to_dict("records") for t in regs},
           "means": {a: {m: float(A[(A.arm == a) & (A.model == m)].score.mean())
                         for m in MODELS if len(A[(A.arm == a) & (A.model == m)])} for a in ARMS}}
    return "\n".join(L) + "\n", res, A


def write_results(md: str, path: Path = None):
    path = path or RESULTS
    text = path.read_text()
    if HEAD in text:
        a = text.index(HEAD)
        b = text.find("\n## ", a + len(HEAD))
        if b >= 0:
            raise SystemExit("the existing S3 section is not the last one; not replacing")
        text = text[:a].rstrip("\n") + "\n\n" + md
    else:
        text = text.rstrip("\n") + "\n\n" + md
    path.write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    md, res, A = build(a.B)
    print(md)
    if a.no_write:
        return
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    plot(A, OUT / "budget_response.png")
    write_results(md)


if __name__ == "__main__":
    main()
