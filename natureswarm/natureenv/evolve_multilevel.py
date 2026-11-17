"""Multilevel selection on costly cooperation in LLM collectives (pre-registration:
registrations/prereg_multilevel.md).

Two tasks carry a heritable cooperative temperament with four levels (0 = never cooperates, 3 = always does):
  share   foraging bee colonies (natureenv/forage.py) in a landscape where one rich, hidden patch feeds a colony only
          if its finder advertises it; advertising costs the advertiser collecting time (the temperaments of
          natureenv/evolve.py)
  alarm   migrating flocks (natureenv/alarm.py) whose birds can give an alarm call when they spot a hawk; a call warns
          the birds within earshot and raises the caller's own risk
Regimes (natureenv/evolve.py has the original three for sharing):
  individual  offspring drawn from the whole population in proportion to individual fitness (food delivered; survival),
              then dispersed at random among colonies
  group       offspring colonies founded from one parent colony each, drawn in proportion to colony fitness (colony
              food; survivors); no selection within colonies; a fraction `migration` of agents then moves at random
              between colonies (0.05 by default: assorted colonies)
  group-mixed the same with migration 0.5
  random      offspring drawn at random from the whole population (drift), then dispersed at random
Each generation runs one episode per colony; offspring inherit the parent's level and mutate to a neighbouring level
with probability mu. All regimes share the initial population, habitats and call seeds of a replicate, generation and
colony slot (common random numbers).

  python -m natureswarm.natureenv.evolve_multilevel calibrate --task share --landscape L1 --seeds 8
  python -m natureswarm.natureenv.evolve_multilevel evolve --task share --regimes individual,group,random --replicates 0,1,2
"""
from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .alarm import ALARM_TRAITS, AlarmConfig, AlarmMission
from .common import ORGS, DecisionEngine, stable_seed
from .evolve import TRAITS as SHARE_TRAITS
from .forage import FLOWERS, ForageConfig, ForageMission, Patch

OUT = Path("results/multilevel")


# ----------------------------------------------------------------------------- sharing with a colony benefit
@dataclass
class ShareConfig(ForageConfig):
    """Bee colony of six foragers; one rich patch that exploration rarely finds and that lasts the whole episode,
    among a few poor nearby patches that soon run out."""
    variant: str = "sparse"
    ticks: int = 120
    n0: int = 6
    n_max: int = 6
    dance_cost: float = 4.0
    rich_q: float = 1.0
    rich_volume: float = 400.0
    rich_find: float = 0.25
    rich_dist: tuple = (22.0, 26.0)
    poor_q: float = 0.15
    poor_volume: float = 4.0
    n_poor: int = 3


def share_patches(cfg: ShareConfig, seed: int) -> list:
    rng = random.Random(stable_seed("share", seed))          # the same layout for every candidate landscape
    secs = rng.sample(range(8), cfg.n_poor + 1)
    out = [Patch(0, secs[0], rng.uniform(*cfg.rich_dist), cfg.rich_q, cfg.rich_volume, text=rng.choice(FLOWERS["high"]),
                 find=cfg.rich_find)]
    for i, sec in enumerate(secs[1:], 1):
        out.append(Patch(i, sec, rng.uniform(8, 14), cfg.poor_q, cfg.poor_volume, text=rng.choice(FLOWERS["low"])))
    return out


class ShareMission(ForageMission):
    def __init__(self, cfg: ShareConfig, org, engine, seed: int):
        super().__init__(cfg, org, engine, seed)
        self.patches = share_patches(cfg, seed)


# Candidate landscapes screened before evolving (pre-registered; checked in this order, the first that passes the
# premise check is used).
LANDSCAPES = {
    "L1": ShareConfig("share"),
    "L2": ShareConfig("share", n_poor=0),
    "L3": ShareConfig("share", n_poor=0, dance_cost=6.0),
    "L4": ShareConfig("share", n_poor=0, rich_find=0.15),
}

# Alarm-call settings screened before evolving (pre-registered in the same way).
ALARM_SETTINGS = {
    "H1": AlarmConfig("alarm"),
    "H2": AlarmConfig("alarm", caller_factor=0.3, detect_p=0.4),
    "H3": AlarmConfig("alarm", caller_factor=0.6),
    "H4": AlarmConfig("alarm", kill_p=0.12),
    # exploratory, added after the premise checks failed (not pre-registered): H2 with warned birds protected but not
    # told about the call
    "H2-untold": AlarmConfig("alarm", caller_factor=0.3, detect_p=0.4, tell_warned=False),
}
ALARM_ORG = "flock"


def run_share(traits: list, seed: int, model: str, client, policy=None, setting: str = "L1") -> dict:
    eng = DecisionEngine(client, model, temperature=0.7, base_seed=seed, policy=policy)
    m = ShareMission(LANDSCAPES[setting], ORGS["bee"], eng, seed)
    for a, t in zip(m.colonies[0].agents, traits):
        a.trait = SHARE_TRAITS[t]
    res = m.run()
    col = m.colonies[0]
    rich_trips = sum(1 for _, pid in res["trips"] if pid == 0)
    return {"traits": list(traits), "col_fit": round(col.food, 4), "ind_fit": [round(a.delivered, 4) for a in col.agents],
            "acts": [a.signals for a in col.agents], "rich_trips": rich_trips, "n_trips": len(res["trips"]),
            "found_rich": int(0 in col.discovered), "calls": eng.calls, "parse_failures": eng.parse_failures,
            "cost": round(eng.cost, 6)}


def run_alarm(traits: list, seed: int, model: str, client, policy=None, setting: str = "H1") -> dict:
    eng = DecisionEngine(client, model, temperature=0.7, base_seed=seed, policy=policy)
    m = AlarmMission(ALARM_SETTINGS[setting], ORGS[ALARM_ORG], eng, seed, traits=[ALARM_TRAITS[t] for t in traits])
    res = m.run()
    al = res["alarm"]
    return {"traits": list(traits), "col_fit": sum(al["alive"]), "ind_fit": al["alive"], "acts": al["calls"],
            "spots": al["spots"], "arrived": al["arrived"], "informed": al["informed"], "kills": al["kills"],
            "events": al["events"], "unparsed": al["unparsed"], "calls": eng.calls,
            "parse_failures": eng.parse_failures, "cost": round(eng.cost, 6)}


TASKS = {"share": {"run": run_share, "traits": SHARE_TRAITS, "size": 6, "setting": "L1"},
         "alarm": {"run": run_alarm, "traits": ALARM_TRAITS, "size": 8, "setting": "H1"}}


# ----------------------------------------------------------------------------- rule-based stand-ins (no LLM)
def trait_of(system: str, traits: list) -> int:
    for i, t in enumerate(traits):
        if t in system:
            return i
    return -1


def rule_policy(d, rng):
    """Classic rule-based agents (natureenv/classic.py) whose cooperative act follows the temperament: used only to
    screen the mechanics of candidate settings at no cost before the LLM premise check."""
    from .classic import classic_policy
    t = trait_of(d.system, ALARM_TRAITS)
    if "ALARM" in d.fields:
        fields = d.fields
        d.fields = tuple(f for f in fields if f != "ALARM")
        out = classic_policy(d, rng)
        d.fields = fields
        out["alarm"] = float(rng.random() < [0.0, 0.2, 0.6, 1.0][max(t, 0)])
        out["parsed"] = True
        return out
    out = classic_policy(d, rng)
    t = trait_of(d.system, SHARE_TRAITS)
    if "SIGNAL" in d.fields and t >= 0:
        s = out.get("signal") or 0.0
        out["signal"] = [0.0, 3.0 if s >= 8 else 0.0, s if s >= 4 else 0.0, max(s, 8.0) if s > 0 else 0.0][t]
    return out


# ----------------------------------------------------------------------------- selection
def mutate(t: int, rng: random.Random, mu: float, levels: int) -> int:
    if rng.random() < mu:
        return max(0, min(levels - 1, t + rng.choice((-1, 1))))
    return t


def migrate(pop: list, rng: random.Random, m: float) -> list:
    """Each agent independently becomes a migrant with probability m; migrants are redistributed at random among the
    migrants' places."""
    slots = [(i, j) for i, c in enumerate(pop) for j in range(len(c)) if rng.random() < m]
    vals = [pop[i][j] for i, j in slots]
    rng.shuffle(vals)
    out = [list(c) for c in pop]
    for (i, j), v in zip(slots, vals):
        out[i][j] = v
    return out


def next_generation(results: list, regime: str, rng: random.Random, mu: float, levels: int, migration: float) -> list:
    n_col, size = len(results), len(results[0]["traits"])
    if regime.startswith("group"):
        parents = rng.choices(results, weights=[max(1e-6, r["col_fit"]) for r in results], k=n_col)
        pop = [[mutate(t, rng, mu, levels) for t in p["traits"]] for p in parents]
        return migrate(pop, rng, migration)
    pool = [(t, f) for r in results for t, f in zip(r["traits"], r["ind_fit"])]
    if regime == "individual":
        picks = rng.choices(pool, weights=[max(1e-6, f) for _, f in pool], k=n_col * size)
    elif regime == "random":
        picks = rng.choices(pool, k=n_col * size)
    else:
        raise ValueError(regime)
    traits = [mutate(t, rng, mu, levels) for t, _ in picks]
    rng.shuffle(traits)
    return [traits[i * size:(i + 1) * size] for i in range(n_col)]


MIGRATION = {"group": 0.05, "group-mixed": 0.5, "individual": 0.0, "random": 0.0}


def evolve(task: str, regime: str, rep: int, model: str, client, generations: int, colonies: int, mu: float = 0.1,
           setting: str | None = None, policy=None, out: Path = OUT, tag: str = "") -> dict:
    spec = TASKS[task]
    setting = setting or spec["setting"]
    safe = model.replace("/", "_") if policy is None else "rules"
    path = out / f"{task}{tag}" / safe / f"{regime}_r{rep}.json"
    levels, size = len(spec["traits"]), spec["size"]
    rec = json.loads(path.read_text()) if path.exists() else None
    if rec and len(rec["history"]) >= generations:
        return rec
    if rec is None:
        rng = random.Random(stable_seed("mls-init", task, rep))          # the same start for every regime
        pop = [[rng.randrange(levels) for _ in range(size)] for _ in range(colonies)]
        rec = {"task": task, "regime": regime, "replicate": rep, "model": model, "setting": setting, "colonies": colonies,
               "size": size, "mu": mu, "migration": MIGRATION[regime], "generations": generations, "history": [],
               "next_population": pop}
    while len(rec["history"]) < generations:
        g = len(rec["history"])
        pop = rec["next_population"]
        seeds = [stable_seed("mls", task, rep, g, ci) % 10_000 for ci in range(colonies)]
        with ThreadPoolExecutor(max_workers=colonies) as ex:
            res = list(ex.map(lambda ci: spec["run"](pop[ci], seeds[ci], model, client, policy, setting), range(colonies)))
        for ci, r in enumerate(res):
            r["colony"], r["seed"] = ci, seeds[ci]
        flat = [t for c in pop for t in c]
        h = {"generation": g, "mean_trait": sum(flat) / len(flat), "trait_counts": [flat.count(k) for k in range(levels)],
             "mean_col_fit": sum(r["col_fit"] for r in res) / colonies, "cost": round(sum(r["cost"] for r in res), 6),
             "colonies": res}
        rec["history"].append(h)
        rng = random.Random(stable_seed("mls-select", task, regime, rep, g))
        rec["next_population"] = next_generation(res, regime, rng, mu, levels, MIGRATION[regime])
        rec["cost"] = round(sum(x["cost"] for x in rec["history"]), 6)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(path)
        print(f"[{task} {regime} r{rep}] gen {g}: mean trait {h['mean_trait']:.2f}, colony fitness {h['mean_col_fit']:.2f}, "
              f"cost {h['cost']:.3f}", flush=True)
    return rec


# ----------------------------------------------------------------------------- premise check
def compositions(task: str, seeds: int) -> list:
    size = TASKS[task]["size"]
    half = size // 2
    jobs = [((t,) * size, s) for t in range(4) for s in range(seeds)]
    jobs += [((0,) * half + (3,) * (size - half), s) for s in range(2 * seeds)]
    return jobs


def calibrate(task: str, setting: str, model: str, client, seeds: int, policy=None, out: Path = OUT) -> list:
    safe = model.replace("/", "_") if policy is None else "rules"
    path = out / "calib" / f"{task}_{setting}_{safe}.json"
    if path.exists():
        return json.loads(path.read_text())
    run = TASKS[task]["run"]
    jobs = compositions(task, seeds)

    def one(job):
        mix, s = job
        seed = stable_seed("mls-calib", task, s) % 10_000
        r = run(list(mix), seed, model, client, policy, setting)
        r["seed"] = seed
        return r

    with ThreadPoolExecutor(32) as ex:
        res = list(ex.map(one, jobs))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res))
    return res


def log_spend(label: str, client, t0: float, before: dict):
    """Append the API spend of this command (calls that missed the disk cache) to OUT/spend.jsonl."""
    from natureswarm.llm import Stats
    d = Stats.delta(client.stats.snapshot(), before)
    OUT.mkdir(parents=True, exist_ok=True)
    row = {"label": label, "api_cost_usd": round(d.get("api_cost_usd", 0.0), 4), "api_calls": int(d.get("api_calls", 0)),
           "calls": int(d.get("calls", 0)), "nominal_cost_usd": round(d.get("cost_usd", 0.0), 4),
           "wall_s": round(time.time() - t0), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(OUT / "spend.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print("spend", json.dumps(row), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "evolve"])
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--setting", default=None, help="landscape (share) or hawk setting (alarm)")
    ap.add_argument("--model", default="gemini-2.5-flash-lite")
    ap.add_argument("--rules", action="store_true", help="rule-based stand-in agents (no LLM calls)")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--regimes", default="individual,group,random")
    ap.add_argument("--replicates", default="0,1,2")
    ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--colonies", type=int, default=16)
    ap.add_argument("--parallel", type=int, default=9)
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    from natureswarm.llm import LLMClient
    client = None if a.rules else LLMClient(max_concurrency=a.concurrency, timeout_s=120, max_retries=10)
    policy = rule_policy if a.rules else None
    t0, before = time.time(), (client.stats.snapshot() if client else None)
    setting = a.setting or TASKS[a.task]["setting"]
    try:
        if a.cmd == "calibrate":
            calibrate(a.task, setting, a.model, client, a.seeds, policy)
        else:
            jobs = [(r, int(k)) for k in a.replicates.split(",") for r in a.regimes.split(",")]

            def job(j):
                # an API failure (e.g. rate limit after all retries) restarts the run from its last saved generation;
                # the calls of the interrupted generation are replayed from the disk cache
                for attempt in range(6):
                    try:
                        return evolve(a.task, j[0], j[1], a.model, client, a.generations, a.colonies, setting=setting,
                                      policy=policy, tag=a.tag)
                    except Exception as e:      # noqa: BLE001
                        if attempt == 5:
                            raise
                        print(f"[{a.task} {j[0]} r{j[1]}] {type(e).__name__}: {str(e)[:120]}; resuming in 60 s", flush=True)
                        time.sleep(60)

            with ThreadPoolExecutor(max_workers=a.parallel) as ex:
                list(ex.map(job, jobs))
    finally:
        if client is not None:
            log_spend(f"{a.cmd} {a.task} {setting} {a.regimes if a.cmd == 'evolve' else ''} {a.replicates if a.cmd == 'evolve' else a.seeds}",
                      client, t0, before)


if __name__ == "__main__":
    main()
