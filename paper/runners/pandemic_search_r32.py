#!/usr/bin/env python3
"""Round 32: an automated choice of NatureSwarm's mechanisms in PandemicEnv on the development region
(registrations/search_r32_pandemic_mechanisms.md, written before the episodes). Rules proxy only (no model).

  python3 scripts/pandemic_search_r32.py run [--procs 3]
  python3 scripts/pandemic_search_r32.py summary > experiments/pandemic/r32_search_summary.md
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import pandemic_run as R  # noqa: E402
from natureswarm.pandemicenv import designs_v4 as G4  # noqa: E402
from natureswarm.pandemicenv import task as T  # noqa: E402
from natureswarm.pandemicenv.model import Params  # noqa: E402

OUT = ROOT / "experiments/pandemic/r32_search"
SIZES, SEL_SEEDS, HELD_SEEDS = [16, 64, 256], [100, 101, 102], [103, 104, 105]
P6 = (2, 1, "count", 1, 0.5)


def genomes():
    out = []
    for rec, hop in itertools.product((0, 1, 2, 4), (0, 1)):
        out.append((rec, hop, "off", 0, 0.0))
        for stim, pace, res in itertools.product(("rate", "count"), (0, 1), (0.25, 0.5, 0.75)):
            out.append((rec, hop, stim, pace, res))
    return out


def gid(g):
    return f"r{g[0]}-h{g[1]}-{g[2]}" + (f"-p{g[3]}-res{g[4]}" if g[2] != "off" else "")


def kwargs(g):
    rec, hop, stim, pace, res = g
    kw = dict(recruit=rec, hop=bool(hop))
    if stim != "off":
        kw.update(load=True, stimulus=stim, theta0=300.0 if stim == "count" else 25.0, pace=bool(pace), reserve=res)
    return kw


def baseline(n, s):
    p = ROOT / f"experiments/pandemic/dev13/rule/houston-{n}/none/s{s}.json"
    return json.loads(p.read_text())["result"]


def episode(job):
    g, n, s = job
    p = OUT / gid(g) / f"houston-{n}" / f"s{s}.json"
    if p.exists():
        return json.loads(p.read_text())
    st = R.STAGES["dev6"]
    reg = R.region("houston", n)
    cal = R.calibration("houston", st.get("cal_n", n))
    task = T.OutbreakTask(reg, seed=s, beta0=cal["beta0"], rep=R.reporting(), params=Params(**st["params"]),
                          beta1=cal.get("beta1"), schedule=cal.get("schedule"), **st["task"])
    res = task.run(G4.SwarmRules(None, **kwargs(g)))
    b = baseline(n, s)
    rec = {"genome": list(g), "n": n, "seed": s,
           "variant": 100 * (1 - res["variant_infections"] / b["variant_infections"]),
           "all": 100 * (1 - res["all_infections"] / b["all_infections"]),
           "budget_used": res["alert_days_used"] / res["alert_budget"]}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec))
    return rec


def run(procs):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(g, n, s) for g in genomes() for n in SIZES for s in SEL_SEEDS]
    jobs.sort(key=lambda j: -j[1])                      # the long episodes first
    with ProcessPoolExecutor(procs) as ex:
        list(ex.map(episode, jobs, chunksize=4))
    fit = fitness_table()
    wins = [evolve(fit, seed) for seed in (1, 2)]
    held = {gid(g): None for g in [w[0] for w in wins] + [P6]}
    jobs = [(g, n, s) for g in [w[0] for w in wins] + [P6] for n in SIZES for s in HELD_SEEDS]
    with ProcessPoolExecutor(procs) as ex:
        list(ex.map(episode, jobs))
    print("done", len(fit), "genomes;", held.keys())


def score(g, seeds):
    recs = [episode((g, n, s)) for n in SIZES for s in seeds]
    return (float(np.mean([r["variant"] for r in recs])), float(np.mean([r["all"] for r in recs])),
            float(np.mean([r["budget_used"] for r in recs])))


def fitness_table():
    return {g: score(g, SEL_SEEDS) for g in genomes()}


def mutate(g, rng):
    rec, hop, stim, pace, res = g
    k = rng.randrange(5)
    if k == 0:
        rec = rng.choice([x for x in (0, 1, 2, 4) if x != rec])
    elif k == 1:
        hop = 1 - hop
    elif k == 2:
        stim = rng.choice([x for x in ("off", "rate", "count") if x != stim])
    elif k == 3:
        pace = 1 - pace
    else:
        res = rng.choice([x for x in (0.25, 0.5, 0.75) if x != res])
    if stim == "off":
        pace, res = 0, 0.0
    elif res == 0.0:
        res = 0.5
    return (rec, hop, stim, pace, res)


def evolve(fit, seed, pop=10, gens=5, keep=5):
    rng = random.Random(seed)
    P = rng.sample(genomes(), pop)
    history = []
    for gen in range(gens):
        P.sort(key=lambda g: -fit[g][0])
        history.append([gid(g) for g in P])
        if gen == gens - 1:
            break
        surv = P[:keep]
        kids = [mutate(rng.choice(surv), rng) for _ in range(pop - keep)]
        P = surv + kids
    return P[0], history


def summary():
    fit = fitness_table()
    order = sorted(fit, key=lambda g: -fit[g][0])
    rank = {g: i + 1 for i, g in enumerate(order)}
    print("# Round 32: automated choice of NatureSwarm's mechanisms in PandemicEnv (Houston, rules proxy)\n")
    print("Fitness: variant infections averted (%), mean over 16, 64 and 256 counties and seeds 100 to 102; all "
          "infections recorded, not selected on. Specification: paper_nc/notes/search_r32_pandemic_mechanisms.md.\n")
    print(f"P6's composition {gid(P6)}: rank {rank[P6]} of {len(fit)} (variant {fit[P6][0]:+.1f}, all {fit[P6][1]:+.1f}).\n")
    print("## The ten best genomes\n\n| rank | genome | variant | all infections | budget used |\n|---|---|---|---|---|")
    for g in order[:10]:
        print(f"| {rank[g]} | {gid(g)} | {fit[g][0]:+.1f} | {fit[g][1]:+.1f} | {100 * fit[g][2]:.0f}% |")
    print("\n## Best genome with each general-alert setting\n\n| setting | best genome | rank | variant | all |\n|---|---|---|---|---|")
    for stim in ("off", "rate", "count"):
        g = next(x for x in order if x[2] == stim)
        print(f"| {stim} | {gid(g)} | {rank[g]} | {fit[g][0]:+.1f} | {fit[g][1]:+.1f} |")
    print("\n## Evolution (two populations of ten, five generations)\n")
    for seed in (1, 2):
        w, hist = evolve(fit, seed)
        print(f"- population {seed}: winner {gid(w)} (rank {rank[w]}; variant {fit[w][0]:+.1f}, all {fit[w][1]:+.1f}); "
              f"best of each generation: " + ", ".join(h[0] for h in hist))
    print("\n## Held-out seeds 103 to 105\n\n| genome | variant | all infections |\n|---|---|---|")
    seen = set()
    for g in [evolve(fit, s)[0] for s in (1, 2)] + [P6]:
        if g in seen:
            continue
        seen.add(g)
        v, a, _ = score(g, HELD_SEEDS)
        print(f"| {gid(g)}{' (P6)' if g == P6 else ''} | {v:+.1f} | {a:+.1f} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("--procs", type=int, default=3)
    a = ap.parse_args()
    run(a.procs) if a.cmd == "run" else summary()
