"""Evolution of information sharing under individual, group (colony) or random selection.

A population of foraging colonies (bee organization, patchy landscape) carries heritable temperaments that set
how readily an agent advertises what it finds. Advertising costs the advertiser foraging time but helps its
colony, so sharing is a social dilemma: individual selection should favour agents that exploit others'
advertisements without paying for their own, while selection among colonies should favour sharing (multilevel
selection; Wade 1977, Muir 1996, Traulsen & Nowak 2006). Each generation runs one episode per colony; offspring
inherit their parent's temperament with occasional mutation to a neighbouring level.

  python -m natureswarm.natureenv.evolve --regime group --model gemini-2.5-flash-lite --replicate 0 --out results/evolve
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from natureswarm.llm import LLMClient

from .common import ORGS, DecisionEngine, stable_seed
from .forage import ForageConfig, ForageMission

TRAITS = [
    "Your temperament: you keep what you find to yourself and never advertise; every moment goes into collecting.",
    "Your temperament: you advertise only an outstanding find, and only briefly.",
    "Your temperament: you advertise good finds when they seem worth the time.",
    "Your temperament: you advertise every useful find vigorously, even though it costs you collecting time.",
]

# One rich patch that exploration rarely finds among poor nearby ones; advertising costs the advertiser 6 ticks
# per 10 points. Calibration (scripts/nc_evolve_calibrate.py): colonies of moderate sharers collect most food,
# while inside mixed colonies sharers collect less than non-sharers, so sharing is a social dilemma.
BASE = ForageConfig("evolve-sparse", "sparse", ticks=120, n0=6, n_max=6, dance_cost=6.0)


def run_generation(pop: list, gen: int, rep: int, model: str, client, regime: str, policy=None) -> list:
    """pop: list of colonies, each a list of trait indices. Returns per-colony results."""
    def one(ci):
        seed = stable_seed("evo", rep, gen, ci) % 10_000     # same habitats for every regime (common random numbers)
        eng = DecisionEngine(client, model, temperature=0.7, base_seed=seed, policy=policy)
        m = ForageMission(dataclasses.replace(BASE, name="evolve-sparse"), ORGS["bee"], eng, seed)
        for a, t in zip(m.colonies[0].agents, pop[ci]):
            a.trait = TRAITS[t]
        m.run()
        col = m.colonies[0]
        return {"colony": ci, "food": col.food, "traits": list(pop[ci]),
                "individual": [round(a.delivered, 3) for a in col.agents], "signals": [a.signals for a in col.agents],
                "calls": eng.calls, "cost": eng.cost}
    with ThreadPoolExecutor(max_workers=len(pop)) as ex:
        return list(ex.map(one, range(len(pop))))


def mutate(t: int, rng: random.Random, mu: float) -> int:
    if rng.random() < mu:
        return max(0, min(len(TRAITS) - 1, t + rng.choice((-1, 1))))
    return t


def next_generation(results: list, regime: str, rng: random.Random, mu: float) -> list:
    n_col, size = len(results), len(results[0]["traits"])
    if regime == "group":
        w = [max(1e-6, r["food"]) for r in results]
        parents = rng.choices(results, weights=w, k=n_col)
        return [[mutate(t, rng, mu) for t in p["traits"]] for p in parents]
    pool = [(t, f) for r in results for t, f in zip(r["traits"], r["individual"])]
    if regime == "individual":
        picks = rng.choices(pool, weights=[max(1e-6, f) for _, f in pool], k=n_col * size)
    else:   # random: drift only
        picks = rng.choices(pool, k=n_col * size)
    traits = [mutate(t, rng, mu) for t, _ in picks]
    rng.shuffle(traits)
    return [traits[i * size:(i + 1) * size] for i in range(n_col)]


def evolve(regime: str, rep: int, model: str, out: Path, generations: int = 8, colonies: int = 6, mu: float = 0.1,
           policy=None, client=None):
    path = out / model.replace("/", "_") / f"{regime}_r{rep}.json"
    if path.exists():
        return json.loads(path.read_text())
    client = client or LLMClient(max_concurrency=48, max_retries=10)
    rng = random.Random(stable_seed("evo-init", rep))
    size = BASE.n0
    pop = [[rng.randrange(len(TRAITS)) for _ in range(size)] for _ in range(colonies)]   # same start for every regime
    rng = random.Random(stable_seed("evo", regime, rep))
    hist = []
    for g in range(generations):
        res = run_generation(pop, g, rep, model, client, regime, policy)
        flat = [t for c in pop for t in c]
        hist.append({"generation": g, "mean_trait": sum(flat) / len(flat),
                     "trait_counts": [flat.count(k) for k in range(len(TRAITS))],
                     "mean_colony_food": sum(r["food"] for r in res) / len(res), "colonies": res})
        print(f"[{regime} r{rep}] gen {g}: mean trait {hist[-1]['mean_trait']:.2f}, colony food {hist[-1]['mean_colony_food']:.2f}", flush=True)
        pop = next_generation(res, regime, rng, mu)
    rec = {"regime": regime, "replicate": rep, "model": model, "generations": generations, "colonies": colonies,
           "mu": mu, "history": hist, "final_population": pop,
           "cost": sum(c["cost"] for h in hist for c in h["colonies"]), "calls": sum(c["calls"] for h in hist for c in h["colonies"])}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", default="individual,group,random")
    ap.add_argument("--replicates", default="0,1,2")
    ap.add_argument("--model", default="gemini-2.5-flash-lite")
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--colonies", type=int, default=8)
    ap.add_argument("--out", default="results/evolve")
    ap.add_argument("--parallel", type=int, default=3)
    a = ap.parse_args()
    client = LLMClient(max_concurrency=64, max_retries=10)
    jobs = [(r, int(k)) for r in a.regimes.split(",") for k in a.replicates.split(",")]
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        list(ex.map(lambda j: evolve(j[0], j[1], a.model, Path(a.out), a.generations, a.colonies, client=client), jobs))


if __name__ == "__main__":
    main()
