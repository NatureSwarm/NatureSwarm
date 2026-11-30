#!/usr/bin/env python3
"""Analysis of the shared-area study (registered in registrations/prereg_shared_area.md; runner
scripts/nc_shared_area_run.py). Prints the section for experiments/RESULTS_NC.md.

H1: slope per doubling of N of (coordinator minus response-threshold drones) < 0, pooled over models, worlds, seeds.
H2: the same for the coordinator minus neighbour-only NatureSwarm.
H3 (two-sided, descriptive): H1's slope minus the span study's slope over the same sizes (8 to 32 drones), models,
worlds and seeds.
Cluster bootstrap over world instances: seeds resampled within world, models kept (10,000 resamples)."""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import math
from pathlib import Path

import numpy as np

ROOT = paper_root()
SA = ROOT / "experiments/nc/shared_area"
SPAN = ROOT / "experiments/nc/span/rescue"
MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
LABEL = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite"}
WORLDS = ["simple", "complex"]
SIZES = [8, 16, 32]
SIZES64 = [8, 16, 32, 64]      # amendment A1
SEEDS = [0, 1, 2]
COORD, THR, MOS = "hierarchy", "threshold2-v2", "mosaic-11101-con-f0"
DNAME = {COORD: "coordinator", THR: "response-threshold drones", MOS: "neighbour-only NatureSwarm"}
B = 10000


def score(root, m, w, n, d, s):
    if root == SPAN and d == MOS:
        f = ROOT / f"experiments/nc/info_load/span/rescue/{m}/{w}-{n}/{d}/s{s}.json"
    else:
        f = root / m / f"{w}-{n}" / d / f"s{s}.json"
    return json.loads(f.read_text())["result"]["score"] if f.exists() else None


def table(root, other, sizes=None):
    """rows (model, world, seed, x = log2(N / 8), coordinator minus other)"""
    out = []
    for m in MODELS:
        for w in WORLDS:
            for s in SEEDS:
                for n in (sizes or SIZES):
                    a, b = score(root, m, w, n, COORD, s), score(root, m, w, n, other, s)
                    if a is not None and b is not None:
                        out.append((m, w, s, math.log2(n / 8), a - b))
    return out


def slope(rows):
    x = np.array([r[3] for r in rows]); y = np.array([r[4] for r in rows])
    # model-by-world-by-seed intercepts: slope within each series, pooled
    keys = sorted({(r[0], r[1], r[2]) for r in rows})
    xc, yc = [], []
    for k in keys:
        idx = [i for i, r in enumerate(rows) if (r[0], r[1], r[2]) == k]
        xc += list(x[idx] - x[idx].mean()); yc += list(y[idx] - y[idx].mean())
    xc, yc = np.array(xc), np.array(yc)
    return float((xc * yc).sum() / (xc * xc).sum())


def boot(rows_list, fn, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        pick = {w: rng.choice(SEEDS, size=len(SEEDS), replace=True) for w in WORLDS}
        draws = []
        for rows in rows_list:
            r2 = []
            for w in WORLDS:
                for j, s in enumerate(pick[w]):
                    r2 += [(r[0], r[1], f"{s}#{j}", r[3], r[4]) for r in rows if r[1] == w and r[2] == s]
            draws.append(r2)
        out.append(fn(*draws))
    return np.array(out)


def means(root, d, sizes=None):
    return {n: np.mean([v for m in MODELS for w in WORLDS for s in SEEDS
                        if (v := score(root, m, w, n, d, s)) is not None]) for n in (sizes or SIZES)}


def count(root):
    return sum(1 for m in MODELS for w in WORLDS for n in SIZES for d in (COORD, THR, MOS) for s in SEEDS
               if score(root, m, w, n, d, s) is not None)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def main():
    n_ep = count(SA)
    print("## Teams that grow in one shared area (registered)\n")
    print("Registered in paper_nc/notes/prereg_shared_area.md (committed f0af13d75 before any episode). Code: "
          "scripts/nc_shared_area_run.py (runner), scripts/nc_shared_area.py (this analysis). Episodes: "
          f"experiments/nc/shared_area ({n_ep} of 108). The standard RescueEnv world (one 35 x 35 area, one base) with "
          "8, 16 or 32 drones and the victim site groups multiplied by N / 8 (simple world: 18, 36, 72 victims; complex "
          "world: 24, 48, 96); the span study's designs, engine and settings otherwise. With 8 drones every episode "
          "reproduces the span study's 8-drone episode exactly.\n")
    print("### Fraction rescued (mean over two models, two worlds, seeds 0-2)\n")
    print("| design | 8 drones | 16 drones | 32 drones |\n|---|---|---|---|")
    for d in (COORD, THR, MOS):
        mm = means(SA, d)
        print(f"| {DNAME[d]} | " + " | ".join(f"{mm[n]:.3f}" for n in SIZES) + " |")
    print("\nBy model (mean over two worlds, seeds 0-2):\n")
    print("| model | design | 8 drones | 16 drones | 32 drones |\n|---|---|---|---|---|")
    for m in MODELS:
        for d in (COORD, THR, MOS):
            vals = [np.mean([v for w in WORLDS for s in SEEDS if (v := score(SA, m, w, n, d, s)) is not None]) for n in SIZES]
            print(f"| {LABEL[m]} | {DNAME[d]} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    print("\nThe span study over the same sizes, models, worlds and seeds (tiled districts):\n")
    print("| design | 8 drones | 16 drones | 32 drones |\n|---|---|---|---|")
    for d in (COORD, THR, MOS):
        mm = means(SPAN, d)
        print(f"| {DNAME[d]} | " + " | ".join(f"{mm[n]:.3f}" for n in SIZES) + " |")
    print("\n### Registered tests\n")
    res = []
    for name, other in (("H1", THR), ("H2", MOS)):
        rows = table(SA, other)
        est = slope(rows)
        bs = boot([rows], slope, seed=1 if name == "H1" else 2)
        p = max(float((bs >= 0).mean()), 1 / B)
        res.append((name, other, len(rows), est, np.percentile(bs, 2.5), np.percentile(bs, 97.5), p))
    adj = holm([r[6] for r in res])
    print("| test | prediction | paired cells | slope per doubling [95% CI] | p (one-sided) | Holm p | verdict |")
    print("|---|---|---|---|---|---|---|")
    for (name, other, k, est, lo, hi, p), pa in zip(res, adj):
        v = "supported" if pa < 0.05 and est < 0 else "not supported"
        print(f"| {name} | coordinator minus {DNAME[other]}, slope < 0 | {k} | {est:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
              f"{p:.4f} | {pa:.4f} | {v} |")
    sa, sp = table(SA, THR), table(SPAN, THR)
    d3 = slope(sa) - slope(sp)
    bs3 = boot([sa, sp], lambda a, b: slope(a) - slope(b), seed=3)
    print(f"\nH3 (two-sided, descriptive): span study slope over 8-32 drones (coordinator minus response-threshold "
          f"drones) {slope(sp):+.3f} per doubling ({len(sp)} cells); shared area minus span study {d3:+.3f} "
          f"[{np.percentile(bs3, 2.5):+.3f}, {np.percentile(bs3, 97.5):+.3f}].")
    print("\nBy model (shared area, coordinator minus response-threshold drones, slope per doubling): " + "; ".join(
        f"{LABEL[m]} {slope([r for r in sa if r[0] == m]):+.3f}" for m in MODELS) + ". By world: " + "; ".join(
        f"{w} {slope([r for r in sa if r[1] == w]):+.3f}" for w in WORLDS) + ".")
    sp32 = [r for r in sp if r[3] == 2]
    print(f"Span study, 32 drones, same models, worlds and seeds: coordinator minus response-threshold drones "
          f"{np.mean([r[4] for r in sp32]):+.3f} (mean of {len(sp32)} cells); minus neighbour-only NatureSwarm "
          f"{np.mean([r[4] for r in table(SPAN, MOS) if r[3] == 2]):+.3f}.")
    with8 = [r for r in sa if r[3] == 0]
    print(f"With 8 drones (both studies): coordinator minus response-threshold drones {np.mean([r[4] for r in with8]):+.3f}.")
    with32 = [r for r in sa if r[3] == 2]
    print(f"With 32 drones: coordinator minus response-threshold drones {np.mean([r[4] for r in with32]):+.3f} "
          f"(mean of {len(with32)} cells); minus neighbour-only NatureSwarm "
          f"{np.mean([r[4] for r in table(SA, MOS) if r[3] == 2]):+.3f}.")
    # ---- amendment A1: the same tests over 8 to 64 drones
    print("\n### Amendment A1: 8 to 64 drones (64 drones with sites at least 3 cells apart)\n")
    print("| design | 8 drones | 16 drones | 32 drones | 64 drones |\n|---|---|---|---|---|")
    for d in (COORD, THR, MOS):
        mm = means(SA, d, SIZES64)
        print(f"| {DNAME[d]} | " + " | ".join(f"{mm[n]:.3f}" for n in SIZES64) + " |")
    print("\nBy model:\n")
    print("| model | design | 8 drones | 16 drones | 32 drones | 64 drones |\n|---|---|---|---|---|---|")
    for m in MODELS:
        for d in (COORD, THR, MOS):
            vals = [np.mean([v for w in WORLDS for s in SEEDS if (v := score(SA, m, w, n, d, s)) is not None]) for n in SIZES64]
            print(f"| {LABEL[m]} | {DNAME[d]} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    print("\nThe span study, 8 to 64 drones, same models, worlds and seeds:\n")
    print("| design | 8 drones | 16 drones | 32 drones | 64 drones |\n|---|---|---|---|---|")
    for d in (COORD, THR, MOS):
        mm = means(SPAN, d, SIZES64)
        print(f"| {DNAME[d]} | " + " | ".join(f"{mm[n]:.3f}" for n in SIZES64) + " |")
    res = []
    for name, other in (("H1", THR), ("H2", MOS)):
        rows = table(SA, other, SIZES64)
        bs = boot([rows], slope, seed=11 if name == "H1" else 12)
        res.append((name, other, len(rows), slope(rows), np.percentile(bs, 2.5), np.percentile(bs, 97.5),
                    max(float((bs >= 0).mean()), 1 / B)))
    adj = holm([r[6] for r in res])
    print("\n| test (8 to 64 drones) | paired cells | slope per doubling [95% CI] | p (one-sided) | Holm p |\n|---|---|---|---|---|")
    for (name, other, k, est, lo, hi, p), pa in zip(res, adj):
        print(f"| {name}: coordinator minus {DNAME[other]} | {k} | {est:+.3f} [{lo:+.3f}, {hi:+.3f}] | {p:.4f} | {pa:.4f} |")
    for other in (THR, MOS):
        sa6, sp6 = table(SA, other, SIZES64), table(SPAN, other, SIZES64)
        bs3 = boot([sa6, sp6], lambda a, b: slope(a) - slope(b), seed=13)
        print(f"\nH3, coordinator minus {DNAME[other]}, 8 to 64 drones: span study {slope(sp6):+.3f} per doubling; shared area "
              f"{slope(sa6):+.3f}; difference {slope(sa6) - slope(sp6):+.3f} [{np.percentile(bs3, 2.5):+.3f}, {np.percentile(bs3, 97.5):+.3f}]. "
              "By model, shared area: " + "; ".join(f"{LABEL[m]} {slope([r for r in sa6 if r[0] == m]):+.3f}" for m in MODELS) + ".")
        r64, s64 = [r for r in sa6 if r[3] == 3], [r for r in sp6 if r[3] == 3]
        print(f"With 64 drones: shared area {np.mean([r[4] for r in r64]):+.3f} ({len(r64)} cells); span study "
              f"{np.mean([r[4] for r in s64]):+.3f} ({len(s64)} cells); by model, shared area: " + "; ".join(
              f"{LABEL[m]} {np.mean([r[4] for r in r64 if r[0] == m]):+.3f}" for m in MODELS) + ".")
    spend = []
    for f in SA.rglob("s*.json"):
        spend.append(json.loads(f.read_text())["api"]["cost_usd"])
    print(f"\nSpend: API US${sum(spend):.2f} for the episodes that were not cached ({len(spend)} episodes).")


if __name__ == "__main__":
    main()
