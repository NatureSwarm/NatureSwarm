#!/usr/bin/env python3
"""Analysis of P-adaptive-mosaic (registrations/prereg_adaptive_mosaic.md), as registered.

Reads the compact episode records of scripts/nc_v41_adaptive_run.py (experiments/nc/v41/adaptive_mosaic/episodes) and
uses the span study's statistics unchanged (scripts/nc_span.py: test, holm, series_slopes): (a) cluster bootstrap
over world instances (seeds resampled within the world type; on the standard missions, seeds within the mission),
10,000 resamples; (b) REML mixed model with a random intercept for the world instance, t reference with
instances minus world types degrees of freedom. A hypothesis holds when both Holm-adjusted p values (Holm over H1-H4
within each method) are below 0.05.

  H1  span worlds, 16-128 drones: adaptive minus router-v2 > 0
  H2  span worlds, 8-128 drones: adaptive minus the better of the coordinator and con-f10 in each world and size
      (chosen by held-out mean) > -0.03 (non-inferiority)
  H3  span worlds, 8-128 drones: adaptive minus hand-made Mosaic (roost-v1) > 0
  H4  rescue-basefail and rescue-blackout: adaptive minus the coordinator > 0

Writes the section '## P-adaptive-mosaic: ...' to experiments/RESULTS_NC.md (append; --replace-own replaces this
script's own section when it is the last one) and experiments/nc/v41/adaptive_mosaic/summary_tables.md.

  python3 scripts/nc_v41_adaptive.py [--boot 10000] [--no-md] [--print]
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

import nc_span as NS  # noqa: E402  (sets the working directory to the repository root)
import nc_v41_adaptive_run as RUN  # noqa: E402

HEAD = "## P-adaptive-mosaic: one adaptive Mosaic across team sizes and failures (pre-registered)"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
TABLES = RUN.OUT / "summary_tables.md"
G25, OSS = RUN.G25, RUN.OSS
MLAB = {G25: "Gemini 2.5 Flash-Lite", OSS: "gpt-oss 20B"}
ALAB = {"adaptive": "adaptive Mosaic", "hierarchy": "coordinator", "roost-v1": "hand-made Mosaic",
        "con-f10": "neighbour-only Mosaic with fading", "threshold2-v2": "response-threshold drones",
        "router-v2": "router-v2", "router-obs": "router-obs"}
MARGIN = 0.03


# ----------------------------------------------------------------------------- data
def load(root: Path = None) -> pd.DataFrame:
    rows = []
    for p in sorted((root or RUN.COMPACT).glob("*/*/*/s*.json")):
        r = json.loads(p.read_text())
        c = r["calls"]
        rows.append({"env": "rescue", "kind": r["kind"], "cond": r["cond"], "world": r["world"], "n": int(r["n"]),
                     "design": r["arm"], "model": r["model"], "seed": int(r["seed"]), "score": r["score"],
                     "auc": r["auc"], "calls": c["n"], "in_tok": c["in_tok"], "out_tok": c["out_tok"],
                     "tok_call": c["in_tok"] / max(1, c["n"]), "list_usd": r["llm"].get("cost_usd", 0.0),
                     "api_usd": (r.get("api") or {}).get("cost_usd", 0.0),
                     "cached_share": ((r.get("api") or {}).get("cached", 0) / max(1, c["n"])),
                     "violations": r["violations"], "parse_failures": r["llm"].get("parse_failures", 0),
                     "order_failures": r["llm"].get("order_failures", 0),
                     "switched": (r.get("router") or {}).get("drones_switched"),
                     "first_switch": (r.get("router") or {}).get("first_switch"),
                     "reasons": ",".join((r.get("router") or {}).get("reasons") or []),
                     "relay": ((r.get("router") or {}).get("adapt") or {}).get("relay")})
    return pd.DataFrame(rows)


def cells(df, a, b, kind, model=G25, sizes=None, value="score") -> pd.DataFrame:
    """Paired differences per (world, n, seed); b is an arm or a dict (world, n) -> arm."""
    D = df[(df.kind == kind) & (df.model == model)]
    if sizes is not None:
        D = D[D.n.isin(sizes)]
    W = D.pivot_table(index=["world", "n", "model", "seed"], columns="design", values=value, aggfunc="mean")
    if a not in W:
        return pd.DataFrame(columns=["world", "n", "model", "seed", "value"])
    if isinstance(b, dict):
        ref = pd.Series([W.loc[i, b[(i[0], i[1])]] if b.get((i[0], i[1])) in W else np.nan for i in W.index],
                        index=W.index)
    else:
        if b not in W:
            return pd.DataFrame(columns=["world", "n", "model", "seed", "value"])
        ref = W[b]
    out = (W[a] - ref).dropna().reset_index()
    out.columns = ["world", "n", "model", "seed", "value"]
    return out


def best_of(df, arms=("hierarchy", "con-f10"), model=G25) -> dict:
    """(world, n) -> the arm with the higher held-out mean (ties: the first)."""
    D = df[(df.kind == "span") & (df.model == model) & df.design.isin(arms)]
    m = D.groupby(["world", "n", "design"]).score.mean()
    out = {}
    for (w, n), g in m.groupby(level=[0, 1]):
        vals = {d: g.loc[(w, n, d)] for d in arms if (w, n, d) in g.index}
        if len(vals) == len(arms):
            out[(w, n)] = max(arms, key=lambda d: (round(vals[d], 12), -arms.index(d)))
    return out


def run_test(d: pd.DataFrame, alt: str, B: int, shift: float = 0.0, std: bool = False):
    if d is None or len(d) < 2:
        return None
    d = d.copy()
    d["value"] = d["value"] + shift
    if std:
        d = d.drop(columns=["n"])
    r = NS.test(d, alt, B)
    if shift:
        for k in ("est", "lo", "hi", "lo2", "hi2", "lmm"):
            if r.get(k) is not None and np.isfinite(r[k]):
                r[k] = r[k] - shift
        r["pos"] = int((d["value"] - shift > 1e-9).sum())
        r["neg"] = int((d["value"] - shift < -1e-9).sum())
    return r


def primary(df: pd.DataFrame, B: int) -> dict:
    big = [16, 32, 64, 128]
    best = best_of(df)
    h1 = cells(df, "adaptive", "router-v2", "span", sizes=big)
    h2 = cells(df, "adaptive", best, "span")
    h3 = cells(df, "adaptive", "roost-v1", "span")
    h4 = cells(df, "adaptive", "hierarchy", "std")
    h4 = h4[h4.world.isin(["rescue-basefail", "rescue-blackout"])]
    T = [("H1", "span worlds, 16-128 drones: adaptive minus router-v2 > 0", "greater", run_test(h1, "greater", B), h1),
         ("H2", "span worlds, 8-128 drones: adaptive minus the better of the coordinator and neighbour-only Mosaic "
                "with fading > -0.03", "greater", run_test(h2, "greater", B, shift=MARGIN), h2),
         ("H3", "span worlds, 8-128 drones: adaptive minus hand-made Mosaic > 0", "greater", run_test(h3, "greater", B), h3),
         ("H4", "rescue-basefail and rescue-blackout: adaptive minus the coordinator > 0", "greater",
          run_test(h4, "greater", B, std=True), h4)]
    pa = NS.holm([t[3]["p_a"] if t[3] else np.nan for t in T])
    pb = NS.holm([t[3]["p_b"] if t[3] else np.nan for t in T])
    out = []
    for (i, txt, alt, r, d), ha, hb in zip(T, pa, pb):
        v = "not run" if r is None else ("holds" if (ha < 0.05 and hb < 0.05) else
                                         ("bootstrap only" if ha < 0.05 else ("mixed model only" if hb < 0.05 else
                                                                              "does not hold")))
        out.append({"id": i, "text": txt, "r": r, "holm_a": ha, "holm_b": hb, "verdict": v, "cells": d})
    return {"P": out, "best": best}


def two_sided(d, B, std=False):
    if d is None or len(d) < 2:
        return None
    g = run_test(d, "greater", B, std=std)
    lo = run_test(d, "less", B, std=std)
    g["p2_a"] = min(1.0, 2 * min(g["p_a"], lo["p_a"]))
    g["p2_b"] = min(1.0, 2 * min(g["p_b"], lo["p_b"])) if np.isfinite(g["p_b"]) and np.isfinite(lo["p_b"]) else np.nan
    return g


# ----------------------------------------------------------------------------- formatting
def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def pf(p):
    return "-" if p is None or not np.isfinite(p) else (f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}")


def ci(r):
    return "-" if r is None else f"{s3(r['est'])} [{s3(r['lo'])}, {s3(r['hi'])}]"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def means_table(df, model, kind, arms, conds) -> list:
    D = df[(df.model == model) & (df.kind == kind)]
    rows = []
    for c in conds:
        row = [c]
        for a in arms:
            v = D[(D.cond == c) & (D.design == a)].score
            row.append(f"{v.mean():.3f} ({len(v)})" if len(v) else "-")
        rows.append(row)
    return table(["condition"] + [ALAB[a] for a in arms], rows)


def markdown(df: pd.DataFrame, B: int) -> str:
    P = primary(df, B)
    L = [HEAD, ""]
    n_ep = len(df)
    spend = RUN.spent()
    L.append("Pre-registration: paper_nc/notes/prereg_adaptive_mosaic.md (committed and pushed before any episode). "
             "Design: rescueenv/mosaic_adapt.py ('mosaic-adapt-v1'; tests/test_mosaic_adapt.py). Runner: "
             "scripts/nc_v41_adaptive_run.py; analysis: scripts/nc_v41_adaptive.py. Compact episode records: "
             f"experiments/nc/v41/adaptive_mosaic/episodes ({n_ep} episodes). API spend US${spend:.2f} "
             "(cap US$40; ledger experiments/nc/v41/adaptive_mosaic/spend.jsonl).")
    L.append("")
    L.append("What the adaptive design is: the coordinator by default; a drone that hears nothing from the base for 6 "
             "ticks switches to Mosaic on its own; the base hands the whole team to Mosaic when half of its last "
             "call's orders could not be read or when 9 or more idle drones await its orders at once. In Mosaic mode a "
             "team of more than 8 drones relays records to radio neighbours only and lets other drones' reports fade "
             "after 10 ticks; a team of 8 or fewer relays through the whole radio network with no expiry. What it "
             "reduces to, stated in advance: in the span worlds with 8 drones it is the coordinator (unless the "
             "base cannot read its own orders); from 16 drones it hands over at tick 0 and is neighbour-only Mosaic "
             "with fading; on the 8-drone missions it is router-obs. Its calls were served from the call cache of "
             "those arms where they coincide (cache share below).")
    L.append("")
    L.append("### Registered tests (H1-H4; Gemini 2.5 Flash-Lite; Holm within each method)")
    L.append("")
    rows = []
    for t in P["P"]:
        r = t["r"]
        rows.append([t["id"], t["text"], r["units"] if r else "-", ci(r), f"{r['pos']} / {r['neg']}" if r else "-",
                     pf(r["p_a"]) if r else "-", pf(t["holm_a"]), f"{s3(r['lmm'])} (SE {f3(r['se'])}, df {r['df']})" if r else "-",
                     pf(r["p_b"]) if r else "-", pf(t["holm_b"]), t["verdict"]])
    L += table(["test", "hypothesis", "cells", "mean difference [95% bootstrap CI]", "cells above / below 0",
                "bootstrap p", "Holm", "mixed model", "t p", "Holm", "verdict"], rows)
    L.append("")
    bst = P["best"]
    L.append("H2 comparator chosen by held-out mean in each world and size: "
             + "; ".join(f"{w} {n}: {ALAB[a]}" for (w, n), a in sorted(bst.items(), key=lambda x: (x[0][0], x[0][1]))) + ".")
    L.append("")
    # ---- by size
    L.append("### Fraction rescued by condition (Gemini 2.5 Flash-Lite; mean over seeds, episodes in brackets)")
    L.append("")
    span_conds = [f"span-{w}-{n}" for w in RUN.WORLDS for n in RUN.SIZES]
    L += means_table(df, G25, "span", RUN.SPAN_ARMS, span_conds)
    L.append("")
    L += means_table(df, G25, "std", RUN.STD_ARMS, RUN.MISSIONS)
    L.append("")
    # ---- differences by size
    L.append("### Adaptive minus each arm by team size (span worlds, both worlds pooled; Gemini 2.5 Flash-Lite; "
             "mean [95% bootstrap CI over world instances])")
    L.append("")
    rows = []
    for n in RUN.SIZES:
        row = [n]
        for b in ("hierarchy", "con-f10", "roost-v1", "threshold2-v2", "router-v2"):
            d = cells(df, "adaptive", b, "span", sizes=[n])
            row.append(ci(run_test(d, "greater", B)) if len(d) >= 2 else "-")
        rows.append(row)
    L += table(["drones", "minus coordinator", "minus neighbour-only Mosaic with fading", "minus hand-made Mosaic",
                "minus response-threshold drones", "minus router-v2"], rows)
    L.append("")
    # ---- secondary
    L.append("### Secondary (registered, no correction)")
    L.append("")
    sec = []
    d = cells(df, "adaptive", "con-f10", "span", sizes=[8])
    r = two_sided(d, B)
    sec.append(["S1", "8 span drones: adaptive minus neighbour-only Mosaic with fading (two-sided)", ci(r),
                f"bootstrap p {pf(r['p2_a'])}, t p {pf(r['p2_b'])}" if r else "-"])
    for n in RUN.SIZES:
        d = cells(df, "adaptive", "threshold2-v2", "span", sizes=[n])
        r = two_sided(d, B)
        sec.append([f"S2-{n}", f"{n} span drones: adaptive minus response-threshold drones (two-sided)", ci(r),
                    f"bootstrap p {pf(r['p2_a'])}, t p {pf(r['p2_b'])}" if r else "-"])
    D = df[(df.kind == "span") & (df.model == G25)]
    sl = NS.series_slopes(D, "adaptive", None)
    r = two_sided(sl.assign(n=0), B) if len(sl) >= 2 else None
    sec.append(["S3", "slope per doubling of the adaptive design's fraction rescued (8-128 drones; two-sided)", ci(r),
                f"bootstrap p {pf(r['p2_a'])}, t p {pf(r['p2_b'])}" if r else "-"])
    for b in ("hierarchy", "con-f10", "roost-v1", "threshold2-v2"):
        sl = NS.series_slopes(D, "adaptive", b)
        r = two_sided(sl.assign(n=0), B) if len(sl) >= 2 else None
        sec.append([f"S3-{b}", f"slope per doubling of adaptive minus {ALAB[b]} (two-sided)", ci(r),
                    f"bootstrap p {pf(r['p2_a'])}, t p {pf(r['p2_b'])}" if r else "-"])
    d = cells(df, "adaptive", "hierarchy", "std")
    d = d[d.world.isin(["rescue-clustered", "rescue-misinfo"])]
    r = run_test(d, "greater", B, shift=MARGIN, std=True)
    sec.append(["S4", "rescue-clustered and rescue-misinfo: adaptive minus the coordinator > -0.03 (non-inferiority)",
                ci(r), f"bootstrap p {pf(r['p_a'])}, t p {pf(r['p_b'])}" if r else "-"])
    for m in RUN.MISSIONS:
        d = cells(df, "adaptive", "hierarchy", "std")
        d = d[d.world == m]
        r = two_sided(d, B, std=True)
        sec.append([f"S4-{m}", f"{m}: adaptive minus the coordinator (two-sided)", ci(r),
                    f"bootstrap p {pf(r['p2_a'])}, t p {pf(r['p2_b'])}" if r else "-"])
    for b in ("roost-v1", "router-v2", "con-f10"):
        d = cells(df, "adaptive", b, "std")
        r = two_sided(d, B, std=True)
        sec.append([f"S5-{b}", f"four 8-drone missions: adaptive minus {ALAB[b]} (two-sided)", ci(r),
                    f"bootstrap p {pf(r['p2_a'])}, t p {pf(r['p2_b'])}" if r else "-"])
    L += table(["id", "comparison", "mean [95% bootstrap CI]", "p values"], sec)
    L.append("")
    # ---- switching, cache, cost
    L.append("### Switching, call cache and cost (Gemini 2.5 Flash-Lite)")
    L.append("")
    rows = []
    for kind, conds in (("span", span_conds), ("std", RUN.MISSIONS)):
        for c in conds:
            A = df[(df.model == G25) & (df.cond == c) & (df.design == "adaptive")]
            if not len(A):
                continue
            ref = "router-obs" if kind == "std" else ("con-f10" if int(c.split("-")[-1]) > 8 else "hierarchy")
            R = df[(df.model == G25) & (df.cond == c) & (df.design == ref)]
            same = A.merge(R, on="seed", suffixes=("", "_r"))
            ident = int((abs(same.score - same.score_r) < 1e-12).sum())
            C = df[(df.model == G25) & (df.cond == c)]
            price = {a: C[C.design == a].list_usd.mean() for a in ("adaptive", "con-f10", "hierarchy")}
            rows.append([c, f"{A.switched.mean():.1f}", "-" if A.first_switch.isna().all() else f"{A.first_switch.mean():.1f}",
                         ",".join(sorted({x for s in A.reasons for x in s.split(",") if x})) or "none",
                         A.relay.iloc[0], f"{A.cached_share.mean():.3f}", f"{ident} of {len(same)} ({ALAB[ref]})",
                         f"{A.tok_call.mean():.0f}", f"{price['adaptive']:.4f}", f"{price['con-f10']:.4f}",
                         f"{price['hierarchy']:.4f}"])
    L += table(["condition", "drones switched (mean)", "first switch tick (mean)", "switch reasons", "relay",
                "share of calls from cache", "episodes identical to", "input tokens per call",
                "list price adaptive (US$)", "con-f10", "coordinator"], rows)
    L.append("")
    # ---- gpt-oss replication
    O = df[df.model == OSS]
    if len(O):
        L.append("### Replication with gpt-oss 20B (descriptive, no tests)")
        L.append("")
        L += means_table(df, OSS, "span", RUN.OSS_ARMS, span_conds)
        L.append("")
        bo = best_of(df, model=OSS)
        rows = []
        for n in RUN.SIZES:
            row = [n]
            for b in ("hierarchy", "con-f10", "roost-v1", "threshold2-v2", bo):
                d = cells(df, "adaptive", b, "span", model=OSS, sizes=[n])
                row.append(ci(run_test(d, "greater", B)) if len(d) >= 2 else "-")
            rows.append(row)
        L += table(["drones", "minus coordinator", "minus neighbour-only Mosaic with fading", "minus hand-made Mosaic",
                    "minus response-threshold drones", "minus the better of coordinator and con-f10"], rows)
        L.append("")
    # ---- descriptive additions (written after the data; not registered)
    L.append("### Descriptive additions (written after the data; not registered)")
    L.append("")
    d = cells(df, "adaptive", bst, "span")
    rows = []
    for w in RUN.WORLDS:
        rows.append([w] + [s3(d[(d.world == w) & (d.n == n)].value.mean()) for n in RUN.SIZES])
    rows.append(["both"] + [s3(d[d.n == n].value.mean()) for n in RUN.SIZES])
    L.append("H2 by world and size: adaptive minus the better of the coordinator and neighbour-only Mosaic with fading "
             "(Gemini 2.5 Flash-Lite; mean over 3 seeds; the registered test pools all sizes):")
    L.append("")
    L += table(["world"] + [f"{n} drones" for n in RUN.SIZES], rows)
    L.append("")
    if len(O):
        bo = best_of(df, model=OSS)
        d = cells(df, "adaptive", bo, "span", model=OSS)
        L.append("The same with gpt-oss 20B: the better part was the coordinator at 8 drones and neighbour-only Mosaic "
                 "with fading from 16 drones in both worlds; adaptive minus it was "
                 + ", ".join(f"{s3(d[d.n == n].value.mean())} at {n}" for n in RUN.SIZES) + " drones.")
        L.append("")
    q = df.groupby("model")[["parse_failures", "order_failures", "calls"]].sum()
    L.append("Parse failures and unreadable coordinator orders by model: "
             + "; ".join(f"{MLAB.get(m, m)}: {int(r.calls)} calls, {int(r.parse_failures)} parse failures, "
                         f"unreadable orders {int(r.order_failures)}" for m, r in q.iterrows()) + ".")
    L.append("")
    L.append("Shared calls between missions: rescue-basefail is the world of rescue-clustered with the base silent from "
             "tick 15, so on the same seed their first ticks make identical calls, which the call cache served once. "
             "Pairs on these two missions are therefore correlated in their first 15 ticks, as in earlier studies that "
             "shared the cache.")
    L.append("")
    # ---- data quality
    L.append("### Data quality")
    L.append("")
    exp = len(RUN.jobs())
    L.append(f"Episodes stored {n_ep} of {exp} registered; provenance violations {int(df.violations.sum())}; "
             f"parse failures {int(df.parse_failures.sum())}; unreadable coordinator orders {int(df.order_failures.sum())}.")
    L.append("")
    return "\n".join(L)


def append(md: str, replace_own: bool):
    text = RESULTS.read_text()                       # re-read just before appending
    if HEAD + "\n" in text:
        if not replace_own:
            raise SystemExit(f"{HEAD} already in {RESULTS}; use --replace-own")
        i = text.index(HEAD + "\n")
        if "\n## " in text[i + len(HEAD):]:
            raise SystemExit("the existing section is not the last one; not replacing")
        text = text[:i].rstrip("\n") + "\n"
    RESULTS.write_text(text.rstrip("\n") + "\n\n" + md.rstrip("\n") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--replace-own", action="store_true")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    df = load()
    md = markdown(df, a.boot)
    TABLES.parent.mkdir(parents=True, exist_ok=True)
    TABLES.write_text(md + "\n")
    if a.print:
        print(md)
    if not a.no_md:
        append(md, a.replace_own)
        print("appended to", RESULTS)


if __name__ == "__main__":
    main()
