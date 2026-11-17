"""(j) Whole-team evolution: what does selection on whole teams find? (paper Extended Data Fig. 1a, 1b, 1d, 1e)

A genome fixes a whole team design: central control with one or two levels, or drones that decide for themselves
with no channel, bee recruitment (four variants), response thresholds (three switches), wolf pairs or NatureSwarm
(five switchable components, relay through the whole network or between radio neighbours only, and reports that never
fade or fade after 10 or 20 time steps): 161 distinct designs. Each line holds ten genomes, five of them central at
the start, for five generations; fitness is the mean fraction of victims rescued on the generation's fresh training
seeds; the best half survives and the rest are mutants of tournament winners.

  R0  8 drones, the clustered-victims mission        R1  64 drones in eight districts (simple world)
  R2  8 drones, the base silent from time step 15 to 44

The paper ran two lines per setting with Gemini 2.5 Flash-Lite and one 64-drone line with Gemini 3.1 Flash-Lite, then
scored the seven named designs and the line winners on held-out seeds (200-209; 200-204 in R1): --heldout.

    natureswarm experiment team-evolution --smoke
    natureswarm experiment team-evolution --models gemini-2.5-flash-lite --regimes R0 --lines 0 --max-spend 5
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..engine import is_offline, make_client, make_engine
from ..rescueenv import evo_regimes as E
from . import common as C

NAME = "team-evolution"
CFG = C.config(NAME)                                       # configs/team-evolution.json
SMOKE = CFG["smoke"]
FAMILY_LABEL = {"coordinator": "coordinator", "two-level": "two-level coordinator", "solitary": "solitary", "bee": "bee",
                "threshold": "response-threshold", "wolf": "wolf", "mosaic": "NatureSwarm"}
REGIME_LABEL = {"R0": "8 drones", "R1": "64 drones", "R2": "8 drones, silent base"}


def describe(g: dict) -> str:
    """A genome's expressed design in the paper's words."""
    f, r = E.family(g), E.relevant(g)
    if f == "mosaic":
        parts = [k[4:] for k in ("mos_coverage", "mos_status", "mos_verify", "mos_majority", "mos_pairing") if r[k]]
        relay = "team-wide" if r["mos_relay"] == "network" else "neighbour-only"
        fade = "no fading" if not r["mos_fade"] else f"reports fade after {r['mos_fade']} time steps"
        return f"{relay} NatureSwarm ({fade}; {', '.join(parts) or 'no component'})"
    if f == "threshold":
        on = [n for k, n in (("thr_local", "local stimulus"), ("thr_areas", "area stimuli"), ("thr_adaptive", "adaptive")) if r[k]]
        return f"response-threshold ({', '.join(on) or 'plain'})"
    if f == "bee":
        return "bee" if r["bee"] == "standard" else f"bee ({r['bee']})"
    if f == "wolf":
        return "wolf" if r["wolf_roles"] else "wolf (no roles)"
    return FAMILY_LABEL[f]


class Evaluator:
    """Runs (or loads) the episode of a genome on a seed: <out>/<model>/<regime>/<design key>/s<seed>.json."""

    def __init__(self, model: str, out: Path, client, parallel: int, max_spend: float = 0.0, kw: dict = None):
        self.model, self.out, self.client, self.kw = model, Path(out), client, kw or {}
        self.pool = ThreadPoolExecutor(max_workers=parallel)
        self.lock, self.inflight, self.ran = threading.Lock(), {}, 0
        self.max_spend, self.spent0 = max_spend, C._api_spend(client)

    def path(self, regime, g, seed) -> Path:
        return self.out / self.model.replace("/", "_") / regime / E.key(g) / f"s{seed}.json"

    def submit(self, regime, g, seed):
        p = self.path(regime, g, seed)
        with self.lock:
            if str(p) not in self.inflight:
                self.inflight[str(p)] = self.pool.submit(self._episode, regime, g, seed, p)
            return self.inflight[str(p)]

    def _episode(self, regime, g, seed, p: Path) -> dict:
        if p.exists():
            return json.loads(p.read_text())
        if self.max_spend and C._api_spend(self.client) - self.spent0 >= self.max_spend:
            raise SystemExit(f"--max-spend {self.max_spend} reached; rerun to resume from the stored episodes")
        t0 = time.time()
        eng = make_engine(self.model, seed, "rescueenv", client=self.client, **self.kw)
        res = E.make(regime, g, eng, seed).run()
        res.pop("trace", None)
        rec = {"regime": regime, "model": self.model, "seed": seed, "key": E.key(g), "family": E.family(g),
               "design": describe(g), "genome": g, "score": res["score"], "result": res, "llm": eng.stats(),
               "wall_s": round(time.time() - t0, 1)}
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, default=str))
        tmp.rename(p)
        with self.lock:
            self.ran += 1
        return rec


def evolve_line(ev: Evaluator, regime: str, line: int, pop_size: int = E.POP, generations: int = E.GENERATIONS,
                seeds_per_gen: int = None, quiet: bool = False) -> list:
    """One line of truncation evolution (deterministic given its seed: a rerun loads the stored episodes). With the
    default population, generations and seeds this is the paper's line."""
    rng = E.line_rng(regime, line)
    pop = E.initial_population(rng, pop_size)
    hist = []
    hp = ev.out / ev.model.replace("/", "_") / regime / f"line{line}.json"
    for gen in range(generations):
        seeds = E.train_seeds(regime, line, gen, seeds_per_gen)
        futs = {(i, s): ev.submit(regime, pop[i], s) for i in range(len(pop)) for s in seeds}
        recs = {k: f.result() for k, f in futs.items()}
        scores = [sum(recs[(i, s)]["result"]["score"] for s in seeds) / len(seeds) for i in range(len(pop))]
        effs = [sum(recs[(i, s)]["result"]["auc"] for s in seeds) / len(seeds) for i in range(len(pop))]
        order = E.rank(pop, scores, effs)
        hist.append({"generation": gen, "seeds": seeds,
                     "population": [{"genome": pop[i], "key": E.key(pop[i]), "design": describe(pop[i]),
                                     "family": E.family(pop[i]), "central": E.is_central(pop[i]), "fitness": scores[i],
                                     "efficiency": effs[i]} for i in order]})
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(json.dumps(hist, indent=1))
        if not quiet:
            b = hist[-1]["population"][0]
            central = sum(p["central"] for p in hist[-1]["population"])
            print(f"  {REGIME_LABEL[regime]}, line {line}, generation {gen}: best {b['design']} "
                  f"({100 * b['fitness']:.1f}% rescued); {central} of {len(pop)} genomes central", flush=True)
        if gen < generations - 1:
            pop = E.next_generation(pop, order, rng)
    return hist


def heldout(ev: Evaluator, regime: str, winners: dict, seeds: list) -> list:
    """The named designs and the line winners on held-out seeds: rows (design, mean score, episodes)."""
    ds = {E.key(g): g for g in E.NAMED.values()}
    for g in winners.values():
        ds.setdefault(E.key(g), g)
    futs = {(k, s): ev.submit(regime, g, s) for k, g in ds.items() for s in seeds}
    rows = []
    for k, g in ds.items():
        sc = [futs[(k, s)].result()["score"] for s in seeds]
        won = [f"line {ln}" for (r, ln), w in winners.items() if r == regime and E.key(w) == k]
        rows.append({"regime": regime, "design": describe(g), "key": k, "score": C.mean(sc), "episodes": len(sc),
                     "winner_of": ", ".join(won)})
    return sorted(rows, key=lambda r: -r["score"])


def main(argv=None) -> int:
    ap = C.parser(NAME, __doc__)
    ap.add_argument("--regimes", default="", help="R0, R1, R2 (default: all three)")
    ap.add_argument("--lines", default="", help="line numbers (default 0,1)")
    ap.add_argument("--population", type=int, default=0, help="genomes per line (paper: 10)")
    ap.add_argument("--generations", type=int, default=0, help="generations (paper: 5)")
    ap.add_argument("--train-seeds", type=int, default=0, help="training seeds per generation (paper: 5; 1 with 64 drones)")
    ap.add_argument("--heldout", action="store_true", help="also score the named designs and the winners on held-out seeds")
    ap.add_argument("--heldout-seeds", default="", help="held-out seeds (default 200-209; 200-204 with 64 drones)")
    args = ap.parse_args(argv)
    out = C.out_dir(args, NAME)
    regimes = C.strs_arg(args.regimes) if args.regimes else (SMOKE["regimes"] if args.smoke else CFG["regimes"])
    lines = C.ints_arg(args.lines) if args.lines else (SMOKE["lines"] if args.smoke else CFG["lines"])
    pop = args.population or (SMOKE["population"] if args.smoke else CFG["population"])
    gens = args.generations or (SMOKE["generations"] if args.smoke else CFG["generations"])
    k = args.train_seeds or (SMOKE["train_seeds"] if args.smoke else None)
    models = C.models_of(args, CFG["models"])
    offline = all(is_offline(m) for m in models)
    if args.plan:
        for r in regimes:
            n = pop * gens * (k or CFG["train_seeds_per_generation"][r])
            print(f"{NAME}: {REGIME_LABEL[r]}: {len(lines)} lines x {gens} generations x {pop} genomes = at most {n * len(lines)} "
                  f"episodes per model (identical designs share episodes)")
        return 0
    if offline:
        print(C.SMOKE_BANNER if args.smoke else "Model-free run (no language model). The scores are not results of the paper.")
    client = make_client(models, concurrency=args.concurrency)
    for m in models:
        ev = Evaluator(m, out, client, args.parallel or (1 if offline else 8), args.max_spend, C.engine_kw(args))
        winners = {}
        for r in regimes:
            for ln in lines:
                hist = evolve_line(ev, r, ln, pop, gens, k, args.quiet)
                winners[(r, ln)] = hist[-1]["population"][0]["genome"]
                first, last = hist[0]["population"], hist[-1]["population"]
                print(f"{C.MODEL_LABEL.get(m, m)}, {REGIME_LABEL[r]}, line {ln}: winner {describe(winners[(r, ln)])}; "
                      f"central genomes {sum(p['central'] for p in first)} -> {sum(p['central'] for p in last)} of {pop}")
        if args.heldout or args.smoke:
            for r in regimes:
                seeds = (C.seeds_arg(args.heldout_seeds) if args.heldout_seeds
                         else (SMOKE["heldout_seeds"] if args.smoke else CFG["heldout_seeds"][r]))
                rows = heldout(ev, r, {kk: v for kk, v in winners.items() if kk[0] == r}, seeds)
                print(f"\nHeld-out seeds {seeds[0]}-{seeds[-1]}, {REGIME_LABEL[r]}: victims rescued (%)")
                for row in rows:
                    print(f"  {100 * row['score']:5.1f}  {row['design']}" + (f"   <- winner of {row['winner_of']}" if row["winner_of"] else ""))
                (out / m.replace("/", "_") / r).mkdir(parents=True, exist_ok=True)
                (out / m.replace("/", "_") / r / "heldout.json").write_text(json.dumps(rows, indent=1))
        ev.pool.shutdown(wait=True)
        print(f"{NAME}: {ev.ran} new episodes for {C.MODEL_LABEL.get(m, m)} in {out}"
              + ("" if offline else f"; API spend on uncached calls US${C._api_spend(client) - ev.spent0:.2f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
