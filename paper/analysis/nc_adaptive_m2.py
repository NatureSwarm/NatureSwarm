#!/usr/bin/env python3
"""Analysis of the adaptive NatureSwarm's replication with a second model (protocol
registrations/prereg_adaptive_second_model.md): the two primary tests, the secondary descriptions and the derived
analysis of a switch set by each model's own span. Writes its section of experiments/RESULTS_NC.md and
experiments/nc/adaptive_m2/summary.json. No model call.

  python3 scripts/nc_adaptive_m2.py [--B 10000]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import nc_v41_adaptive as A  # noqa: E402

G31 = "gemini-3.1-flash-lite"
OUT = ROOT / "experiments/nc/adaptive_m2"
HEAD = "## Adaptive NatureSwarm with a second model (pre-registered)"
MLAB = {A.G25: "Gemini 2.5 Flash-Lite", A.OSS: "gpt-oss 20B", G31: "Gemini 3.1 Flash-Lite"}
MISS = [("rescue-clustered", "no failure"), ("rescue-misinfo", "false reports"), ("rescue-basefail", "base silent"),
        ("rescue-blackout", "radio loss")]
SIZES = [8, 16, 32, 64, 128]


def ci(r):
    return f"{100 * r['est']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]"


def selector_table(df, model):
    """Mean score of the coordinator and neighbour-only NatureSwarm by world and size, the law fitted on 8, 16 and 32
    drones (mean of the two worlds), and what three selectors would have scored."""
    D = df[(df.kind == "span") & (df.model == model) & df.design.isin(["hierarchy", "con-f10"])]
    m = D.groupby(["world", "n", "design"]).score.mean().unstack()
    adv = (m["hierarchy"] - m["con-f10"]).groupby(level=1).mean()          # coordinator advantage, mean of worlds
    x = np.log2(np.array([8, 16, 32]) / 8.0)
    y = np.array([adv[8], adv[16], adv[32]])
    slope, d8 = np.polyfit(x, y, 1)
    beta = -slope
    fit = {n: d8 - beta * np.log2(n / 8.0) for n in SIZES}
    nstar = 8 * 2 ** (d8 / beta) if beta > 0 else float("inf")
    pick = {"law": {n: ("hierarchy" if fit[n] > 0 else "con-f10") for n in SIZES},
            "threshold 9": {n: ("hierarchy" if n < 9 else "con-f10") for n in SIZES},
            "always coordinator": {n: "hierarchy" for n in SIZES},
            "always neighbour-only": {n: "con-f10" for n in SIZES}}
    res = {}
    for name, ch in pick.items():
        for label, sizes in (("held", [64, 128]), ("all", SIZES)):
            short, right, cellsn = [], 0, 0
            for w in sorted(set(m.index.get_level_values(0))):
                for n in sizes:
                    if (w, n) not in m.index:
                        continue
                    best = max(m.loc[(w, n), "hierarchy"], m.loc[(w, n), "con-f10"])
                    got = m.loc[(w, n), ch[n]]
                    short.append(best - got)
                    right += int(got >= best - 1e-12)
                    cellsn += 1
            res[(name, label)] = (right, cellsn, float(np.mean(short)) if short else float("nan"))
    return {"m": m, "adv": adv, "d8": float(d8), "beta": float(beta), "nstar": float(nstar), "fit": fit, "pick": pick,
            "res": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    a = ap.parse_args()
    df = A.load(OUT / "episodes")
    n_ep = len(df)
    L = [HEAD, "",
         "Protocol: paper_nc/notes/prereg_adaptive_second_model.md (committed and pushed before any episode). The frozen "
         "adaptive design (mosaic-adapt-v1, thresholds unchanged) with Gemini 3.1 Flash-Lite through the Google API, on "
         f"the conditions and seeds of P-adaptive-mosaic. Episodes stored: {n_ep} of 186; list price US$"
         f"{df.list_usd.sum():.2f}, API spend US${df.api_usd.sum():.2f}.", ""]
    # ---- primary tests
    r1 = A.cells(df, "adaptive", "hierarchy", "std", model=G31)
    r1 = r1[r1.world.isin(["rescue-basefail", "rescue-blackout"])]
    best = A.best_of(df, model=G31)
    r2 = A.cells(df, "adaptive", best, "span", model=G31)
    t1 = A.run_test(r1, "greater", a.B, std=True)
    t2 = A.run_test(r2, "greater", a.B, shift=A.MARGIN)
    pa = A.NS.holm([t["p_a"] if t else np.nan for t in (t1, t2)])
    pb = A.NS.holm([t["p_b"] if t else np.nan for t in (t1, t2)])
    L += ["### Registered tests (R1, R2; Holm within each method)", "",
          "| test | prediction | cells | estimate [95% CI], points | Holm P, bootstrap | Holm P, second test | verdict |",
          "|---|---|---|---|---|---|---|"]
    S = {"episodes": n_ep, "tests": {}}
    for tid, txt, t, d, ha, hb in (("R1", "rescue-basefail and rescue-blackout: adaptive minus the coordinator > 0", t1, r1, pa[0], pb[0]),
                                   ("R2", "span worlds, 8-128 drones: adaptive minus the better of the coordinator and "
                                          "neighbour-only NatureSwarm > -0.03", t2, r2, pa[1], pb[1])):
        if t is None:
            L.append(f"| {tid} | {txt} | {len(d)} | not run | - | - | not run |")
            continue
        v = "holds" if (ha < 0.05 and hb < 0.05) else ("bootstrap only" if ha < 0.05 else
                                                       ("second test only" if hb < 0.05 else "does not hold"))
        L.append(f"| {tid} | {txt} | {len(d)} | {ci(t)} | {ha:.4f} | {hb:.4f} | {v} |")
        S["tests"][tid] = {"est": t["est"], "lo": t["lo"], "hi": t["hi"], "holm_a": float(ha), "holm_b": float(hb),
                           "verdict": v, "cells": int(len(d))}
    L += ["", "R2 comparator by world and size (the arm with the higher mean of this run): " +
          "; ".join(f"{w} {n}: {'coordinator' if b == 'hierarchy' else 'neighbour-only'}" for (w, n), b in sorted(best.items())) + ".", ""]
    # ---- 8-drone missions
    s = df[df.kind == "std"]
    mm = 100 * s.groupby(["world", "design"]).score.mean().unstack()
    L += ["### Four 8-drone missions (fraction rescued, %, six seeds)", "",
          "| mission | coordinator | team-wide NatureSwarm | neighbour-only NatureSwarm | adaptive | adaptive minus coordinator [95% CI], points | drones switched (%) | list price per episode: coordinator / adaptive / neighbour-only (US$) |",
          "|---|---|---|---|---|---|---|---|"]
    S["missions"] = {}
    for k, lab in MISS:
        d = A.cells(df, "adaptive", "hierarchy", "std", model=G31)
        d = d[d.world == k]
        t = A.two_sided(d, a.B, std=True) if len(d) >= 2 else None
        g = s[(s.world == k) & (s.design == "adaptive")]
        sw = 100 * (g.switched / g.n).mean() if len(g) else float("nan")
        price = {dn: s[(s.world == k) & (s.design == dn)].list_usd.mean() for dn in ("hierarchy", "adaptive", "con-f10")}
        row = mm.loc[k] if k in mm.index else {}
        L.append(f"| {lab} | {row.get('hierarchy', float('nan')):.1f} | {row.get('roost-v1', float('nan')):.1f} | "
                 f"{row.get('con-f10', float('nan')):.1f} | {row.get('adaptive', float('nan')):.1f} | "
                 f"{ci(t) if t else '-'} | {sw:.1f} | {price['hierarchy']:.4f} / {price['adaptive']:.4f} / {price['con-f10']:.4f} |")
        S["missions"][k] = {"scores": {dn: float(row.get(dn, float('nan'))) for dn in ("hierarchy", "roost-v1", "con-f10", "adaptive")},
                            "gain": (t["est"] if t else None), "lo": (t["lo"] if t else None), "hi": (t["hi"] if t else None),
                            "switched": float(sw), "seed_gains": sorted(float(100 * v) for v in d.value),
                            "price": {dn: float(v) for dn, v in price.items()}}
    d = A.cells(df, "adaptive", "hierarchy", "std", model=G31)
    d = d[d.world.isin(["rescue-clustered", "rescue-misinfo"])]
    if len(d) >= 2:
        t = A.run_test(d, "greater", a.B, shift=A.MARGIN, std=True)
        L += ["", f"Without a hub failure (no failure, false reports; margin -0.03): adaptive minus the coordinator {ci(t)} points "
                  f"(bootstrap P {t['p_a']:.4f}, second test P {t['p_b']:.4f})."]
        S["no_failure"] = {"est": t["est"], "lo": t["lo"], "hi": t["hi"]}
    # ---- span worlds
    sp = df[df.kind == "span"]
    m = 100 * sp.groupby(["world", "n", "design"]).score.mean().unstack()
    L += ["", "### Span worlds (fraction rescued, %, three seeds)", "",
          "| world | drones | coordinator | neighbour-only NatureSwarm | adaptive | adaptive minus coordinator | adaptive minus the better fixed arm |",
          "|---|---|---|---|---|---|---|"]
    S["span"] = {}
    right = 0
    for (w, n), r in m.iterrows():
        if not {"hierarchy", "con-f10", "adaptive"} <= set(r.dropna().index):
            continue
        bst = max(r["hierarchy"], r["con-f10"])
        right += int(r["adaptive"] >= bst - 1e-9)
        L.append(f"| {w} | {n} | {r['hierarchy']:.1f} | {r['con-f10']:.1f} | {r['adaptive']:.1f} | "
                 f"{r['adaptive'] - r['hierarchy']:+.1f} | {r['adaptive'] - bst:+.1f} |")
        S["span"][f"{w}-{n}"] = {k: float(r[k]) for k in ("hierarchy", "con-f10", "adaptive")}
    L += ["", f"The adaptive stage ran the better of the two fixed designs in {right} of {len(S['span'])} world-and-size cells."]
    S["span_right"] = [right, len(S["span"])]
    g = A.cells(df, "adaptive", "hierarchy", "span", model=G31)
    for n in SIZES:
        dd = g[g.n == n]
        if len(dd):
            L.append(f"Adaptive minus the coordinator with {n} drones, mean of both worlds: {100 * dd.value.mean():+.1f} points.")
            S.setdefault("span_gain", {})[str(n)] = float(100 * dd.value.mean())
    # ---- derived: a switch set by each model's span
    L += ["", "### A switch set by each model's own span (descriptive; section 6 of the protocol; no model call)", "",
          "The span law D(N) = D_8 - beta log2(N/8) fitted to the coordinator's advantage over neighbour-only NatureSwarm "
          "at 8, 16 and 32 drones (mean of both worlds); the selector runs the coordinator where the fitted D(N) is "
          "positive and neighbour-only NatureSwarm otherwise. Shortfall = mean over world-and-size cells of the better "
          "fixed arm's fraction rescued minus the selected arm's, in points.", "",
          "| model | D_8 (points) | beta (points per doubling) | fitted crossover (drones) | selector | right choice, 64 and 128 drones | shortfall, 64 and 128 | right choice, all sizes | shortfall, all sizes |",
          "|---|---|---|---|---|---|---|---|---|"]
    first = A.load()
    S["selector"] = {}
    for model, frame in ((A.G25, first), (A.OSS, first), (G31, df)):
        fr = frame[(frame.kind == "span") & (frame.model == model)]
        if not {"hierarchy", "con-f10"} <= set(fr.design.unique()) or len(fr) == 0:
            continue
        T = selector_table(frame, model)
        S["selector"][model] = {"d8": T["d8"], "beta": T["beta"], "nstar": T["nstar"],
                                "pick": {k: v for k, v in T["pick"]["law"].items()}}
        for name in ("law", "threshold 9", "always coordinator", "always neighbour-only"):
            rh, ch, sh = T["res"][(name, "held")]
            ra, ca, sa = T["res"][(name, "all")]
            ns = "none (ahead at every size)" if not np.isfinite(T["nstar"]) else (f"{T['nstar']:.1f}" if 0 < T["nstar"] < 1e4 else ("below 8" if T["nstar"] <= 0 else "beyond 1,024"))
            L.append(f"| {MLAB[model]} | {100 * T['d8']:+.1f} | {100 * T['beta']:.1f} | {ns} | {name} | {rh} of {ch} | "
                     f"{100 * sh:.1f} | {ra} of {ca} | {100 * sa:.1f} |")
            S["selector"][model][name] = {"held": [rh, ch, 100 * sh], "all": [ra, ca, 100 * sa]}
    tot = {}
    for name in ("law", "threshold 9", "always coordinator", "always neighbour-only"):
        for lab in ("held", "all"):
            v = [S["selector"][mdl][name][lab] for mdl in S["selector"]]
            tot[(name, lab)] = (sum(x[0] for x in v), sum(x[1] for x in v), float(np.mean([x[2] for x in v])))
    L += ["", "Pooled over the models: " + "; ".join(
        f"{name}: {tot[(name, 'held')][0]} of {tot[(name, 'held')][1]} right with 64 and 128 drones (mean shortfall "
        f"{tot[(name, 'held')][2]:.1f} points), {tot[(name, 'all')][0]} of {tot[(name, 'all')][1]} over all sizes "
        f"({tot[(name, 'all')][2]:.1f} points)" for name in ("law", "threshold 9", "always coordinator", "always neighbour-only")) + "."]
    S["selector_pooled"] = {f"{k[0]}|{k[1]}": v for k, v in tot.items()}
    md = "\n".join(L) + "\n"
    t = A.RESULTS.read_text()
    if HEAD in t:
        i = t.index(HEAD)
        j = t.find("\n## ", i + 5)
        t = t[:i] + md + (t[j + 1:] if j > 0 else "")
    else:
        t = t.rstrip("\n") + "\n\n" + md
    A.RESULTS.write_text(t)
    (OUT / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    print(md)


if __name__ == "__main__":
    main()
