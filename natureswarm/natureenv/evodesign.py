"""Evolutionary search over organization designs, as an alternative to copying an animal collective.

A genome fixes the information channel (solitary, bee, ant, flock, hierarchy or broadcast) and every parameter of
the Org dataclass. Each generation, every genome runs once on each training mission with a seed drawn fresh for
that generation, and its fitness is its mean rank percentile within the population across missions (ranks make
missions with different score scales count equally). The best half survives, is re-evaluated on the next
generation's seeds, and produces the other half by mutation. The final best genomes are then run on all missions
with the main-grid seeds, so they can be compared with the hand-designed organizations episode by episode.

  python -m natureswarm.natureenv.evodesign search --replicate 0 --model gemini-2.5-flash-lite --out results/evodesign
  python -m natureswarm.natureenv.evodesign test --out results/evodesign --model gemini-2.5-flash-lite
"""
from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from natureswarm.llm import LLMClient

from .common import DecisionEngine, Org, stable_seed
from .missions import MISSIONS, make

KINDS = ["solitary", "bee", "ant", "flock", "hierarchy", "broadcast"]
TRAIN = ["nest-k7-late", "nest-k4-loss", "forage-renew", "trail-shortcut", "compete-patchy-vs-broadcast",
         "compete-growth-vs-hierarchy", "migrate-f10-hawks", "migrate-f30"]
LEVELS = [round(0.1 * k, 1) for k in range(10)]       # evaporation and attrition


def random_genome(rng: random.Random) -> dict:
    return {"kind": rng.choice(KINDS), "assess": rng.random() < 0.5, "graded": rng.random() < 0.5,
            "evaporation": rng.choice(LEVELS), "quorum": rng.random() < 0.5, "neighbours": rng.randint(1, 9),
            "separation": rng.random() < 0.5, "attrition": rng.choice(LEVELS)}


def relevant(g: dict) -> dict:
    """The genes that change behaviour for this channel; the others are neutral and drift."""
    keep = {"bee": ("assess", "graded", "quorum", "attrition"), "ant": ("graded", "evaporation"),
            "flock": ("neighbours", "separation")}.get(g["kind"], ())
    return {"kind": g["kind"], **{k: g[k] for k in keep}}


def name(g: dict) -> str:
    r = relevant(g)
    parts = [r["kind"]] + [f"{k[:3]}{int(v) if isinstance(v, bool) else v}" for k, v in r.items() if k != "kind"]
    return "evo-" + "-".join(str(p) for p in parts)


def to_org(g: dict) -> Org:
    return Org(name(g), g["kind"], assess=g["assess"], graded=g["graded"], evaporation=g["evaporation"],
               quorum=g["quorum"], neighbours=g["neighbours"], separation=g["separation"], attrition=g["attrition"])


def mutate(g: dict, rng: random.Random) -> dict:
    g = dict(g)
    if rng.random() < 0.2:
        g["kind"] = rng.choice([k for k in KINDS if k != g["kind"]])
    for k in ("assess", "graded", "quorum", "separation"):
        if rng.random() < 0.25:
            g[k] = not g[k]
    for k in ("evaporation", "attrition"):
        if rng.random() < 0.35:
            g[k] = min(0.9, max(0.0, round(g[k] + rng.choice((-0.2, -0.1, 0.1, 0.2)), 1)))
    if rng.random() < 0.35:
        g["neighbours"] = min(9, max(1, g["neighbours"] + rng.choice((-2, -1, 1, 2))))
    return g


def raw_score(fam: str, res: dict) -> float:
    if fam == "compete":
        return res["share"]
    if fam == "forage":
        return res["food"]
    return res["score"]


def run_one(g: dict, mission: str, seed: int, model: str, client, path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    fam, _ = MISSIONS[mission]
    eng = DecisionEngine(client, model, temperature=0.7, base_seed=seed)
    opp = DecisionEngine(client, model, temperature=0.7, base_seed=seed + 7919) if fam == "compete" else None
    t0 = time.time()
    res = make(mission, to_org(g), eng, seed, opp_engine=opp).run()
    res.pop("trace", None); res.pop("trips", None); res.pop("choices", None)
    st = eng.stats()
    if opp is not None:
        st["rival"] = opp.stats()
    rec = {"mission": mission, "family": fam, "org": name(g), "genome": g, "model": model, "seed": seed,
           "raw": raw_score(fam, res), "result": res, "llm": st, "wall_s": round(time.time() - t0, 1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))
    return rec


def rank_fitness(scores: list) -> list:
    """scores[i][m] -> mean over missions of the rank percentile (0 worst, 1 best; ties share the mean rank)."""
    n, fit = len(scores), [0.0] * len(scores)
    for m in range(len(scores[0])):
        col = [s[m] for s in scores]
        for i, v in enumerate(col):
            below = sum(1 for w in col if w < v)
            equal = sum(1 for w in col if w == v) - 1
            fit[i] += (below + 0.5 * equal) / max(1, n - 1)
    return [f / len(scores[0]) for f in fit]


def search(rep: int, model: str, out: Path, generations: int = 6, pop_size: int = 10, parallel: int = 16):
    rng = random.Random(stable_seed("evodesign", rep))
    client = LLMClient(max_concurrency=64, timeout_s=120, max_retries=10)
    pop = [random_genome(rng) for _ in range(pop_size)]
    run_dir = out / model.replace("/", "_") / f"r{rep}"
    history = []
    for gen in range(generations):
        seeds = {m: 1000 + stable_seed("evodesign-seed", rep, gen, m) % 9000 for m in TRAIN}
        jobs = [(i, m) for i in range(len(pop)) for m in TRAIN]
        with ThreadPoolExecutor(max_workers=parallel) as ex:
            recs = list(ex.map(lambda j: run_one(pop[j[0]], j[1], seeds[j[1]], model, client,
                                                 run_dir / f"g{gen}" / f"i{j[0]}" / f"{j[1]}.json"), jobs))
        by = {(i, m): r for (i, m), r in zip(jobs, recs)}
        scores = [[by[(i, m)]["raw"] for m in TRAIN] for i in range(len(pop))]
        fit = rank_fitness(scores)
        order = sorted(range(len(pop)), key=lambda i: -fit[i])
        history.append({"generation": gen, "seeds": seeds,
                        "population": [{"genome": pop[i], "name": name(pop[i]), "fitness": fit[i],
                                        "scores": dict(zip(TRAIN, scores[i]))} for i in order]})
        (run_dir / "history.json").write_text(json.dumps(history, indent=1))
        print(f"[r{rep} g{gen}] best {name(pop[order[0]])} fit {fit[order[0]]:.3f}; kinds "
              + ",".join(pop[i]["kind"] for i in order), flush=True)
        parents = [pop[i] for i in order[: pop_size // 2]]
        children = []
        while len(children) < pop_size - len(parents):
            a, b = rng.sample(range(len(parents)), 2)
            children.append(mutate(parents[min(a, b)], rng))     # binary tournament on rank
        pop = parents + children
    return history


def test(out: Path, model: str, seeds=(0, 1, 2), parallel: int = 16, top: int = 1):
    """Run each replicate's best final genome (and runner-up if top > 1) on every mission with the main-grid seeds."""
    client = LLMClient(max_concurrency=64, timeout_s=120, max_retries=10)
    genomes = {}
    for h in sorted((out / model.replace("/", "_")).glob("r*/history.json")):
        last = json.loads(h.read_text())[-1]["population"]
        for p in last[:top]:
            genomes[p["name"]] = p["genome"]
    jobs = [(g, m, s) for g in genomes.values() for m in MISSIONS for s in seeds]
    print(f"testing {len(genomes)} genome(s): {', '.join(genomes)}; {len(jobs)} episodes", flush=True)
    base = out / "test" / model.replace("/", "_")
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        list(ex.map(lambda j: run_one(j[0], j[1], j[2], model, client, base / j[1] / name(j[0]) / f"s{j[2]}.json"), jobs))
    print("done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["search", "test"])
    ap.add_argument("--replicates", default="0,1")
    ap.add_argument("--model", default="gemini-2.5-flash-lite")
    ap.add_argument("--out", default="results/evodesign")
    ap.add_argument("--generations", type=int, default=6)
    ap.add_argument("--pop", type=int, default=10)
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--top", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out)
    if a.cmd == "search":
        reps = [int(r) for r in a.replicates.split(",")]
        with ThreadPoolExecutor(max_workers=len(reps)) as ex:
            list(ex.map(lambda r: search(r, a.model, out, a.generations, a.pop, a.parallel), reps))
    else:
        test(out, a.model, parallel=a.parallel, top=a.top)


if __name__ == "__main__":
    main()
