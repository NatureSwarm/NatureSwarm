#!/usr/bin/env python3
"""Analysis of the registered district-coordinator study (registrations/prereg_r28_district_coord.md).

H1: slope per doubling (8 to 128 drones) of district coordinators' fraction rescued > -0.03 (18 series; the 8-drone
cells are the span study's coordinator, identical by tests/test_district_coord.py). H2: 128 drones, district
coordinators minus response-threshold drones > -0.05 (18 cells). H3: coupled c = 0.75, 64 drones, district
coordinators minus NatureSwarm with neighbour sharing (mosaic-11101-con-f0) < 0 (18 cells). Cluster bootstrap over seeds
within world type, models fixed, 10,000 resamples; one-sided p; Holm over H1 to H3. Writes
experiments/nc/r28_district/results.json and results.md.

  python3 scripts/r28_district_coord.py
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import functools
import json
import random
import statistics as st
from pathlib import Path

ROOT = paper_root()
EP = ROOT / "experiments/nc/r28_district/episodes/rescue"
SPAN = ROOT / "experiments/nc/span/rescue"
SHARD = ROOT / "experiments/nc/competent_centre/span/rescue"
COUP = ROOT / "experiments/nc/coupled/episodes/rescue"
MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]          # amendment A1: gpt-oss 20B not run (HTTP 402)
WORLDS = ["simple", "complex"]
SEEDS = [0, 1, 2]
SIZES = [8, 16, 32, 64, 128]
B = 10000


@functools.lru_cache(maxsize=None)
def score(base, m, cell, design, s):
    p = base / m / cell / design / f"s{s}.json"
    return json.loads(p.read_text())["result"]["score"] if p.exists() else None


@functools.lru_cache(maxsize=None)
def dc(m, w, n, s):
    if n == 8:
        return score(SPAN, m, f"{w}-8", "hierarchy", s)
    return score(EP, m, f"{w}-{n}", "district-coord", s)


@functools.lru_cache(maxsize=None)
def _slope(ys):
    xs = [0, 1, 2, 3, 4]
    mx, my = st.mean(xs), st.mean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def slope(ys):
    return _slope(tuple(ys))


def boot(unit, rng):
    """unit(w, m, s) -> value; mean over cells; resample seeds within world type, models fixed."""
    obs = st.mean(unit(w, m, s) for w in WORLDS for m in MODELS for s in SEEDS)
    reps = []
    for _ in range(B):
        pick = {w: [rng.choice(SEEDS) for _ in SEEDS] for w in WORLDS}
        reps.append(st.mean(unit(w, m, s) for w in WORLDS for m in MODELS for s in pick[w]))
    reps.sort()
    return obs, reps[int(0.025 * B)], reps[int(0.975 * B) - 1], reps


def main():
    rng = random.Random(2811)
    missing = [(m, w, n, s) for m in MODELS for w in WORLDS for n in SIZES for s in SEEDS if dc(m, w, n, s) is None]
    missing += [(m, f"{w}-c75", 64, s) for m in MODELS for w in WORLDS for s in SEEDS
                if score(EP, m, f"{w}-c75-64", "district-coord", s) is None]
    out = {"missing": missing}
    if missing:
        print(len(missing), "cells missing")
    tests = {}
    o, lo, hi, reps = boot(lambda w, m, s: slope([dc(m, w, n, s) for n in SIZES]), rng)
    tests["H1"] = dict(est=o, lo=lo, hi=hi, p=sum(r <= -0.03 for r in reps) / B, cut=-0.03, side="greater",
                       n=sum(slope([dc(m, w, n, s) for n in SIZES]) > -0.03 for w in WORLDS for m in MODELS for s in SEEDS))
    f2 = lambda w, m, s: dc(m, w, 128, s) - score(SPAN, m, f"{w}-128", "threshold2-v2", s)  # noqa: E731
    o, lo, hi, reps = boot(f2, rng)
    tests["H2"] = dict(est=o, lo=lo, hi=hi, p=sum(r <= -0.05 for r in reps) / B, cut=-0.05, side="greater",
                       n=sum(f2(w, m, s) > -0.05 for w in WORLDS for m in MODELS for s in SEEDS))
    f3 = lambda w, m, s: (score(EP, m, f"{w}-c75-64", "district-coord", s)  # noqa: E731
                          - score(COUP, m, f"{w}-c75-64", "mosaic-11101-con-f0", s))
    o, lo, hi, reps = boot(f3, rng)
    tests["H3"] = dict(est=o, lo=lo, hi=hi, p=sum(r >= 0 for r in reps) / B, cut=0.0, side="less",
                       n=sum(f3(w, m, s) < 0 for w in WORLDS for m in MODELS for s in SEEDS))
    ps = sorted(tests.items(), key=lambda kv: kv[1]["p"])
    for i, (k, v) in enumerate(ps):
        v["holm"] = min(1.0, max(v2["p"] * (3 - j) for j, (_, v2) in enumerate(ps[:i + 1])))
        v["supported"] = v["holm"] < 0.05
    out["tests"] = tests
    # descriptive tables
    tab = {}
    for name, fn in (("district coordinators", lambda m, w, n, s: dc(m, w, n, s)),
                     ("coordinator", lambda m, w, n, s: score(SPAN, m, f"{w}-{n}", "hierarchy", s)),
                     ("response-threshold drones", lambda m, w, n, s: score(SPAN, m, f"{w}-{n}", "threshold2-v2", s)),
                     ("state-table district coordinators",
                      lambda m, w, n, s: score(SHARD, m, f"{w}-{n}", "centre-shard", s))):
        tab[name] = {}
        for n in SIZES:
            v = [fn(m, w, n, s) for m in MODELS for w in WORLDS for s in SEEDS]
            v = [x for x in v if x is not None]
            tab[name][n] = round(100 * st.mean(v), 1) if v else None
    out["by_size"] = tab
    coup = {}
    for name, d, base in (("district coordinators", "district-coord", EP), ("coordinator", "hierarchy", COUP),
                          ("response-threshold drones", "threshold2-v2", COUP),
                          ("NatureSwarm, neighbour sharing", "mosaic-11101-con-f0", COUP)):
        v = [score(base, m, f"{w}-c75-64", d, s) for m in MODELS for w in WORLDS for s in SEEDS]
        v = [x for x in v if x is not None]
        coup[name] = round(100 * st.mean(v), 1) if v else None
    out["coupled_c75_64"] = coup
    bym = {}
    for m in MODELS:
        bym[m] = {n: round(100 * st.mean(dc(m, w, n, s) for w in WORLDS for s in SEEDS), 1) for n in SIZES}
    out["district_by_model"] = bym
    sec = {}
    for name, fn in (("district coordinators", lambda m, w, s: [dc(m, w, n, s) for n in SIZES]),
                     ("coordinator", lambda m, w, s: [score(SPAN, m, f"{w}-{n}", "hierarchy", s) for n in SIZES]),
                     ("response-threshold drones",
                      lambda m, w, s: [score(SPAN, m, f"{w}-{n}", "threshold2-v2", s) for n in SIZES])):
        sec[f"slope, {name}"] = round(100 * st.mean(slope(fn(m, w, s)) for m in MODELS for w in WORLDS for s in SEEDS), 1)
    f128 = lambda w, m, s: dc(m, w, 128, s) - score(SPAN, m, f"{w}-128", "hierarchy", s)  # noqa: E731
    sec["128: district coordinators minus coordinator"] = [round(100 * x, 1) for x in boot(f128, rng)[:3]]
    fsh = lambda w, m, s: dc(m, w, 128, s) - score(SHARD, m, f"{w}-128", "centre-shard", s)  # noqa: E731
    sec["128: district coordinators minus state-table district coordinators"] = [round(100 * x, 1) for x in boot(fsh, rng)[:3]]
    for d in ("hierarchy", "threshold2-v2"):
        fc = lambda w, m, s, d=d: (score(EP, m, f"{w}-c75-64", "district-coord", s)  # noqa: E731
                                   - score(COUP, m, f"{w}-c75-64", d, s))
        sec[f"coupled: district coordinators minus {d}"] = [round(100 * x, 1) for x in boot(fc, rng)[:3]]
    out["secondary"] = sec
    spend = sum(json.loads(ln).get("api_usd", 0) for ln in (ROOT / "experiments/nc/r28_district/spend.jsonl")
                .read_text().splitlines() if ln.strip())
    out["api_usd"] = round(spend, 2)
    (ROOT / "experiments/nc/r28_district/results.json").write_text(json.dumps(out, indent=1))
    L = ["# Coordinators for each district with the standard prompt (registered)", "",
         "Registration: paper_nc/notes/prereg_r28_district_coord.md. Analysis: scripts/r28_district_coord.py.", "",
         "| test | estimate [95% CI] | cells or series in the predicted direction | p (one-sided) | Holm | supported |",
         "|---|---|---|---|---|---|"]
    for k in ("H1", "H2", "H3"):
        v = tests[k]
        L.append(f"| {k} | {v['est']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] | {v["n"]} / {2 * len(MODELS) * 3} | {v['p']:.4f} | "
                 f"{v['holm']:.4f} | {'yes' if v['supported'] else 'no'} |")
    L += ["", "Fraction rescued (%), mean of the two Gemini models, two worlds and seeds 0 to 2:", "",
          "| design | " + " | ".join(str(n) for n in SIZES) + " |", "|---" * (len(SIZES) + 1) + "|"]
    for k, v in tab.items():
        L.append(f"| {k} | " + " | ".join("-" if v[n] is None else f"{v[n]:.1f}" for n in SIZES) + " |")
    L += ["", "Coupled districts, c = 0.75, 64 drones (%): " + "; ".join(f"{k} {v}" for k, v in coup.items()),
          "", "Secondary (descriptive): " + "; ".join(f"{k}: {v}" for k, v in sec.items()),
          "", f"API spend US${out['api_usd']:.2f}."]
    (ROOT / "experiments/nc/r28_district/results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
