#!/usr/bin/env python3
"""Run the pre-registered evolution-across-regimes study (registrations/prereg_evo_regimes.md).

Genomes, regimes, mutation and selection are in rescueenv/evo_regimes.py. Each regime (R0 small and benign, R1 64 drones,
R2 base failure) has two evolutionary lines of 10 genomes and 5 generations; every genome of a generation runs on that
generation's fresh training seeds; the best half survives and the other half are mutants. The final best genome of
every line and the seven named designs then run on held-out seeds in every regime.

Episodes: experiments/nc/evo_regimes/episodes/<model>/<regime>/<design key>/s<seed>.json (an existing file is never
rerun; genomes with the same expressed genes share their episodes), with per-call rows and the API spend of uncached
calls as in scripts/nc_span_run.py. Line histories: experiments/nc/evo_regimes/evolve/<model>/<regime>/line<k>.json.
Pilot episodes (seed 900, not analysed): experiments/nc/evo_regimes/pilot. Spend ledger (one row per episode run by a
process, and one per process with the client totals): experiments/nc/evo_regimes/spend.jsonl.

  python3 scripts/nc_evo_regimes_run.py dry                 # random-policy dry run: calls and prompt characters
  python3 scripts/nc_evo_regimes_run.py project             # cost projection from the dry run and stored episodes
  python3 scripts/nc_evo_regimes_run.py pilot --max-spend 3
  python3 scripts/nc_evo_regimes_run.py evolve --regimes R0,R1,R2 --max-spend 39
  python3 scripts/nc_evo_regimes_run.py heldout --model gemini-2.5-flash-lite --max-spend 39
  python3 scripts/nc_evo_regimes_run.py heldout --model gemini-3.1-flash-lite --regimes R0,R2   # second model (budget)
  python3 scripts/nc_evo_regimes_run.py explore             # exploratory, added after the results: R1 relay/fade
  python3 scripts/nc_evo_regimes_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import json
import os
import random
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from natureswarm.natureenv.common import DecisionEngine  # noqa: E402
from natureswarm.rescueenv import evo_regimes as E  # noqa: E402

OUT = ROOT / "experiments/nc/evo_regimes"
LEDGER = OUT / "spend.jsonl"
MODEL = "gemini-2.5-flash-lite"
SECOND = "gemini-3.1-flash-lite"
PILOT_SEED = 900
HARD_CAP = 40.0
RESERVE = {"R0": 0.03, "R1": 0.30, "R2": 0.03}     # US$ held per episode in flight (above any projected episode cost)


# ----------------------------------------------------------------------------- paths and records
def ep_path(model: str, regime: str, k: str, seed: int, stage: str = "main", out: Path = None) -> Path:
    root = (out or OUT) / ("pilot" if stage == "pilot" else "episodes")
    return root / model.replace("/", "_") / regime / k / f"s{seed}.json"


def history_path(model: str, regime: str, line: int, out: Path = None) -> Path:
    return (out or OUT) / "evolve" / model.replace("/", "_") / regime / f"line{line}.json"


def ledger_total() -> float:
    if not LEDGER.exists():
        return 0.0
    tot = 0.0
    for line in LEDGER.read_text().splitlines():
        r = json.loads(line)
        if r.get("row") == "episode" or r.get("row") == "check":
            tot += float(r.get("api_usd", 0.0))
    return tot


_ledger_lock = threading.Lock()


def ledger_write(row: dict):
    with _ledger_lock:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with open(LEDGER, "a") as fh:
            fh.write(json.dumps(dict(row, t=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))) + "\n")


class SpendCap(RuntimeError):
    pass


class Runner:
    """Runs episodes once (in-process de-duplication by path), records spend, and stops starting episodes at the cap."""

    def __init__(self, model: str, client, cap: float, parallel: int, proc: str, stage: str = "main", out: Path = None,
                 policy=None):
        self.model, self.client, self.cap, self.stage, self.proc = model, client, cap, stage, proc
        self.out, self.policy = out or OUT, policy           # policy: rule-based checks (tests); no ledger rows
        self.pool = ThreadPoolExecutor(max_workers=parallel)
        self.lock = threading.Lock()
        self.inflight = {}
        self.base = ledger_total()
        self.spent = 0.0
        self.reserved = 0.0
        self.ran = 0

    def submit(self, regime: str, g: dict, seed: int, why: str):
        p = ep_path(self.model, regime, E.key(g), seed, self.stage, self.out)
        with self.lock:
            if str(p) in self.inflight:
                return self.inflight[str(p)]
            f = self.pool.submit(self._episode, regime, g, seed, p, why)
            self.inflight[str(p)] = f
            return f

    def _episode(self, regime, g, seed, p: Path, why: str) -> dict:
        if p.exists():
            return json.loads(p.read_text())
        hold = RESERVE[regime] if self.policy is None else 0.0     # in-flight episodes count at a high estimate
        with self.lock:
            if self.cap and self.base + self.spent + self.reserved + hold > self.cap:
                raise SpendCap(f"spend cap ${self.cap:.2f} reached (${self.base + self.spent:.3f} spent, "
                               f"${self.reserved:.2f} in flight)")
            self.reserved += hold
        try:
            return self._run(regime, g, seed, p, why)
        finally:
            with self.lock:
                self.reserved -= hold

    def _run(self, regime, g, seed, p: Path, why: str) -> dict:
        from nc_span_run import SpanEngine, engine_settings
        st = engine_settings("rescue", self.model)
        eng = SpanEngine(self.client if self.policy is None else None, self.model, temperature=0.7, base_seed=seed,
                         policy=self.policy, **st)
        if eng.rec is None:                                  # rule-based run: nothing is paid
            from nc_span_run import CallRec

            class _Free:
                stats = None

                def generate(self, *a, **k):
                    raise RuntimeError("no model calls in a rule-based run")
            eng.rec = CallRec(_Free())
        t0 = time.time()
        res = E.make(regime, g, eng, seed).run()
        res.pop("trace", None)
        rec = {"regime": regime, "model": self.model, "seed": seed, "key": E.key(g), "family": E.family(g),
               "label": E.label(g), "genome": g, "relevant": E.relevant(g), "why": why, "result": res,
               "llm": eng.stats(), "engine": st, "calls": eng.rec.rows,
               "api": {"cost_usd": round(eng.rec.api_cost, 6), "calls": eng.rec.api_calls, "cached": eng.rec.cached},
               "wall_s": round(time.time() - t0, 1)}
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, default=str))
        with open(p.with_suffix(".logs.jsonl"), "w") as fh:
            for row in eng.samples:
                fh.write(json.dumps({"sample": True, **row}) + "\n")
            for row in eng.log:
                fh.write(json.dumps(row, default=str) + "\n")
        tmp.rename(p)
        with self.lock:
            self.spent += eng.rec.api_cost
            self.ran += 1
        if self.policy is not None:
            return rec
        ledger_write({"row": "episode", "proc": self.proc, "stage": self.stage, "why": why, "regime": regime,
                      "model": self.model, "key": E.key(g), "seed": seed, "api_usd": round(eng.rec.api_cost, 6),
                      "list_usd": eng.stats()["cost_usd"], "calls": eng.stats()["calls"], "api_calls": eng.rec.api_calls,
                      "wall_s": rec["wall_s"], "score": res["score"]})
        print(f"[{self.proc}] {why} {regime} {E.key(g)} s{seed} score={res['score']:.3f} calls={eng.stats()['calls']} "
              f"api=${eng.rec.api_cost:.4f} wall={rec['wall_s']}s total=${self.base + self.spent:.3f}", flush=True)
        return rec

    def close(self):
        self.pool.shutdown(wait=True)
        if self.policy is not None:
            return
        snap = self.client.stats.snapshot()["total"] if self.client is not None else {}
        ledger_write({"row": "process", "proc": self.proc, "stage": self.stage, "model": self.model,
                      "episodes_run": self.ran, "api_usd_episodes": round(self.spent, 6),
                      "client_api_usd": round(float(snap.get("api_cost_usd", 0.0)), 6),
                      "client_calls": snap.get("calls", 0), "client_cache_hits": snap.get("cache_hits", 0)})


def make_client(concurrency: int = 160):
    from natureswarm.llm import LLMClient
    return LLMClient(max_concurrency=concurrency, timeout_s=180, max_retries=30)


# ----------------------------------------------------------------------------- evolution
def evolve_line(run: Runner, regime: str, line: int, generations: int = E.GENERATIONS) -> list:
    """One evolutionary line (deterministic given its seed: rerunning it loads the stored episodes)."""
    rng = E.line_rng(regime, line)
    pop = E.initial_population(rng, E.POP)
    hist = []
    hp = history_path(run.model, regime, line, run.out)
    for gen in range(generations):
        seeds = E.train_seeds(regime, line, gen)
        futs = {(i, s): run.submit(regime, pop[i], s, f"{regime}/line{line}/g{gen}") for i in range(len(pop)) for s in seeds}
        recs = {k: f.result() for k, f in futs.items()}
        scores = [sum(recs[(i, s)]["result"]["score"] for s in seeds) / len(seeds) for i in range(len(pop))]
        effs = [sum(recs[(i, s)]["result"]["auc"] for s in seeds) / len(seeds) for i in range(len(pop))]
        order = E.rank(pop, scores, effs)
        hist.append({"generation": gen, "seeds": seeds,
                     "population": [{"genome": pop[i], "key": E.key(pop[i]), "family": E.family(pop[i]),
                                     "central": E.is_central(pop[i]), "fitness": scores[i], "efficiency": effs[i],
                                     "scores": {str(s): recs[(i, s)]["result"]["score"] for s in seeds},
                                     "list_usd": sum(recs[(i, s)]["llm"]["cost_usd"] for s in seeds) / len(seeds),
                                     "position": i} for i in order]})
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(json.dumps(hist, indent=1))
        b = hist[-1]["population"][0]
        print(f"== {regime} line{line} g{gen}: best {b['key']} fit {b['fitness']:.3f}; population "
              + ", ".join(p["key"] for p in hist[-1]["population"]), flush=True)
        if gen < generations - 1:
            pop = E.next_generation(pop, order, rng)
    return hist


def winners(model: str = MODEL, root: Path = None, generations: dict = None) -> dict:
    """{(regime, line): genome} of the best genome of each line's final generation (lines that finished; a line run
    with fewer generations under the budget rule is passed in `generations`)."""
    out = {}
    for r in E.REGIME_ORDER:
        for ln in E.LINES:
            hp = history_path(model, r, ln, root)
            if hp.exists():
                h = json.loads(hp.read_text())
                if len(h) == (generations or {}).get(r, E.GENERATIONS):
                    out[(r, ln)] = h[-1]["population"][0]["genome"]
    return out


def heldout_designs(model: str = MODEL, generations: dict = None) -> dict:
    """{key: genome}: the named designs and every line's winner."""
    ds = {E.key(g): g for g in E.NAMED.values()}
    for g in winners(model, generations=generations).values():
        ds.setdefault(E.key(g), g)
    return ds


# ----------------------------------------------------------------------------- dry run and projection
DRY_VARIANTS = {"wolf-noroles": dict(E.NAMED["wolf"], wolf_roles=False),
                "mosaic-contact": dict(E.NAMED["mosaic"], mos_relay="contact"),
                "mosaic-fade10": dict(E.NAMED["mosaic"], mos_fade=10),
                "mosaic-contact-nostatus": dict(E.NAMED["mosaic"], mos_relay="contact", mos_status=False),
                "threshold-orig": dict(E.NAMED["threshold2"], thr_local=False, thr_areas=False),
                "bee-verify": dict(E.NAMED["bee"], bee="verify")}


def dry_policy(rows):
    from nc_span_run import dry_policy as span_dry
    return span_dry(rows)


def dry(seeds=(1000, 1001)):
    res = {}
    gs = dict(E.NAMED, **DRY_VARIANTS)
    for regime in E.REGIME_ORDER:
        for name, g in gs.items():
            calls = chars = 0
            for s in seeds:
                rows = []
                E.make(regime, g, DecisionEngine(None, "dry", policy=dry_policy(rows), base_seed=s), s).run()
                calls += len(rows)
                chars += sum(r[1] for r in rows)
            res[f"{regime}|{name}"] = {"key": E.key(g), "calls": calls / len(seeds), "chars": chars / len(seeds)}
            print(regime, name, res[f"{regime}|{name}"], flush=True)
    (OUT / "dry_run.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "dry_run.json").write_text(json.dumps(res, indent=1))
    return res


def measured_costs(model: str = MODEL) -> dict:
    """List-price cost per episode of the named designs in each regime from stored episodes of earlier studies
    (Gemini 2.5 Flash-Lite): R0 rescue-clustered and R2 rescue-basefail (robustness, design development and fixes
    studies; the span study's 8-drone simple world for the two-level coordinator), R1 the span study's simple world
    with 64 drones. Missing designs are None."""
    import glob
    nc = ROOT / "experiments/nc"
    src = {
        ("R0", "coordinator"): "rescue_robust/{m}/rescue-clustered/hierarchy/s*.json",
        ("R0", "solitary"): "rescue_robust/{m}/rescue-clustered/solitary/s*.json",
        ("R0", "bee"): "rescue_robust/{m}/rescue-clustered/bee/s*.json",
        ("R0", "wolf"): "rescue_robust/{m}/rescue-clustered/wolf/s*.json",
        ("R0", "threshold2"): "design_fixes/dev_rescue/{m}/rescue-clustered/threshold2-v2/s*.json",
        ("R0", "mosaic"): "design_dev/rescue/{m}/rescue-clustered/roost-v1/s*.json",
        ("R0", "two-level"): "span/rescue/{m}/simple-8/hierarchy2/s*.json",
        ("R2", "coordinator"): "rescue_robust/{m}/rescue-basefail/hierarchy/s*.json",
        ("R2", "solitary"): "rescue_robust/{m}/rescue-basefail/solitary/s*.json",
        ("R2", "bee"): "rescue_robust/{m}/rescue-basefail/bee/s*.json",
        ("R2", "wolf"): "rescue_robust/{m}/rescue-basefail/wolf/s*.json",
        ("R2", "threshold2"): "rescue_robust/{m}/rescue-basefail/threshold/s*.json",
        ("R2", "mosaic"): "design_dev/rescue/{m}/rescue-basefail/roost-v1/s*.json",
        ("R2", "two-level"): "span/rescue/{m}/simple-8/hierarchy2/s*.json",
        ("R1", "coordinator"): "span/rescue/{m}/simple-64/hierarchy/s*.json",
        ("R1", "two-level"): "span/rescue/{m}/simple-64/hierarchy2/s*.json",
        ("R1", "solitary"): "span/rescue/{m}/simple-64/solitary/s*.json",
        ("R1", "bee"): "span/rescue/{m}/simple-64/bee/s*.json",
        ("R1", "threshold2"): "span/rescue/{m}/simple-64/threshold2-v2/s*.json",
        ("R1", "mosaic"): "span/rescue/{m}/simple-64/roost-v1/s*.json",
    }
    out = {}
    for (r, name), pat in src.items():
        fs = [f for f in glob.glob(str(nc / pat.format(m=model.replace("/", "_")))) if not f.endswith(".logs.jsonl")]
        cs = [json.loads(Path(f).read_text())["llm"]["cost_usd"] for f in fs]
        out[(r, name)] = sum(cs) / len(cs) if cs else None
    return out


def projection(dryres: dict = None, pilot_factor: dict = None, model_factor: float = 1.0) -> dict:
    """Projected list-price cost per episode for every dry-run design and regime: the measured cost of a named design,
    or the measured cost of the nearest named design scaled by the dry run's prompt characters (wolf -> solitary,
    Mosaic variants -> Mosaic, other variants -> their named design); times the pilot's measured/projected ratio of the
    regime when given."""
    dryres = dryres or json.loads((OUT / "dry_run.json").read_text())
    meas = measured_costs()
    near = {"wolf-noroles": "wolf", "mosaic-contact": "mosaic", "mosaic-fade10": "mosaic",
            "mosaic-contact-nostatus": "mosaic", "threshold-orig": "threshold2", "bee-verify": "bee"}
    out = {}
    for regime in E.REGIME_ORDER:
        for name in list(E.NAMED) + list(DRY_VARIANTS):
            ref = near.get(name, name)
            if (regime, ref) not in meas or meas[(regime, ref)] is None:
                ref = "solitary"                                  # the wolf at 64 drones: scaled from solitary
            base = meas[(regime, ref)]
            scale = dryres[f"{regime}|{name}"]["chars"] / max(1.0, dryres[f"{regime}|{ref}"]["chars"])
            c = base * (1.0 if ref == name else scale)
            if pilot_factor:
                c *= pilot_factor.get(regime, 1.0)
            out[(regime, name)] = c * model_factor
    return out


def budget_plan(proj: dict, spent: float = 0.0) -> list:
    """Projected spend by step of the pre-registered budget rule (prereg section 8). Evolution: every genome of every
    generation evaluated on new seeds with no duplicate (an upper bound), at the mean projected cost of the seven named
    designs of the regime ('mean') or at the most expensive one ('high'). Held-out: 13 designs (7 named + 6 winners).
    Second model: Gemini 3.1 Flash-Lite on the R0 and R2 held-out cells at 2.6 times the cost (the span study's ratio
    of the two models' list-price cost on the same RescueEnv episodes, US$43.16 / US$16.53).
    Steps: 0 everything; 1 no second model; 2 R1 held-out seeds 5 -> 4; 3 R1 lines run 4 generations; 4 one R1 line."""
    def mean_cost(r):
        return sum(proj[(r, n)] for n in E.NAMED) / len(E.NAMED)

    def high_cost(r):
        return max(proj[(r, n)] for n in list(E.NAMED) + list(DRY_VARIANTS))

    rows = []
    for step in range(5):
        r1_held = len(E.HELDOUT_SEEDS["R1"]) - (1 if step >= 2 else 0)
        evo_m = evo_h = held = 0.0
        for r in E.REGIME_ORDER:
            lines = 1 if (step >= 4 and r == "R1") else len(E.LINES)
            gens = E.GENERATIONS - 1 if (step >= 3 and r == "R1") else E.GENERATIONS
            n_ev = lines * gens * E.POP * E.TRAIN_SEEDS_PER_GEN[r]
            evo_m += n_ev * mean_cost(r)
            evo_h += n_ev * high_cost(r)
            held += 13 * (r1_held if r == "R1" else len(E.HELDOUT_SEEDS[r])) * mean_cost(r)
        second = 0.0 if step >= 1 else 13 * 2.6 * (len(E.HELDOUT_SEEDS["R0"]) * mean_cost("R0")
                                                   + len(E.HELDOUT_SEEDS["R2"]) * mean_cost("R2"))
        rows.append({"step": step, "evolution_mean": evo_m, "evolution_high": evo_h, "heldout": held,
                     "second_model": second, "total_mean": spent + evo_m + held + second,
                     "total_high": spent + evo_h + held + second})
    return rows


# ----------------------------------------------------------------------------- pilot
def pilot_jobs() -> list:
    """Pilot (pre-registered): seed 900, the seven named designs and Mosaic with contact relay, in every regime."""
    gs = dict(E.NAMED, **{"mosaic-contact": DRY_VARIANTS["mosaic-contact"]})
    return [(r, g) for r in E.REGIME_ORDER for g in gs.values()]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "project", "pilot", "evolve", "heldout", "explore", "status"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--regimes", default="R0,R1,R2")
    ap.add_argument("--lines", default="0,1")
    ap.add_argument("--parallel", type=int, default=24)
    ap.add_argument("--concurrency", type=int, default=160)
    ap.add_argument("--max-spend", type=float, default=HARD_CAP, help="stop starting episodes once the ledger's total "
                                                                      "API spend (all processes) reaches this many US$")
    ap.add_argument("--r1-seeds", type=int, default=len(E.HELDOUT_SEEDS["R1"]), help="held-out seeds in R1 (budget rule)")
    ap.add_argument("--r1-generations", type=int, default=E.GENERATIONS, help="generations of the R1 lines (budget rule)")
    a = ap.parse_args()
    cap = min(a.max_spend, HARD_CAP)
    regimes = a.regimes.split(",")
    if a.cmd == "dry":
        dry()
        return
    if a.cmd == "project":
        proj = projection()
        for k, v in sorted(proj.items()):
            print(k, f"{v:.4f}")
        for row in budget_plan(proj, ledger_total()):
            print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}))
        return
    if a.cmd == "status":
        print(f"ledger total API spend: ${ledger_total():.3f}")
        for r in E.REGIME_ORDER:
            for ln in E.LINES:
                hp = history_path(a.model, r, ln)
                if hp.exists():
                    h = json.loads(hp.read_text())
                    print(r, ln, f"{len(h)} generations; best", h[-1]["population"][0]["key"])
        return
    client = make_client(a.concurrency)
    proc = f"{a.cmd}-{a.model}-{os.getpid()}"
    if a.cmd == "pilot":
        run = Runner(a.model, client, cap, a.parallel, proc, stage="pilot")
        futs = [run.submit(r, g, PILOT_SEED, "pilot") for r, g in pilot_jobs() if r in regimes]
        for f in futs:
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                print("FAILED", type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
        run.close()
        return
    run = Runner(a.model, client, cap, a.parallel, proc)
    try:
        if a.cmd == "evolve":
            jobs = [(r, int(ln)) for r in regimes for ln in a.lines.split(",")]
            with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
                futs = {ex.submit(evolve_line, run, r, ln, a.r1_generations if r == "R1" else E.GENERATIONS): (r, ln)
                        for r, ln in jobs}
                for f, j in futs.items():
                    try:
                        f.result()
                    except Exception as e:  # noqa: BLE001
                        print("LINE FAILED", j, type(e).__name__, str(e)[:300], flush=True)
                        traceback.print_exc()
        elif a.cmd == "explore":
            # exploratory (added after seeing the results; not pre-registered): the R1 line 0 winner with one Mosaic
            # gene switched back to the roost's value, on the R1 held-out seeds
            w = winners(MODEL)[("R1", 0)]
            gs = [dict(w, mos_relay="network"), dict(w, mos_fade=0)]
            futs = [run.submit("R1", g, s, "explore") for g in gs for s in E.HELDOUT_SEEDS["R1"]]
            for f in futs:
                f.result()
        elif a.cmd == "heldout":
            ds = heldout_designs(MODEL, {"R1": a.r1_generations})
            jobs = []
            for r in regimes:
                seeds = E.HELDOUT_SEEDS[r][: a.r1_seeds] if r == "R1" else E.HELDOUT_SEEDS[r]
                jobs += [(r, g, s) for g in ds.values() for s in seeds]
            random.Random(0).shuffle(jobs)
            jobs.sort(key=lambda j: j[0] != "R1")            # the long 64-drone episodes first
            print(f"held-out: {len(ds)} designs ({', '.join(sorted(ds))}); {len(jobs)} episodes", flush=True)
            futs = [run.submit(r, g, s, "heldout") for r, g, s in jobs]
            fails = 0
            for f in futs:
                try:
                    f.result()
                except Exception as e:  # noqa: BLE001
                    fails += 1
                    print("FAILED", type(e).__name__, str(e)[:300], flush=True)
            print(f"held-out done; failures {fails}", flush=True)
    finally:
        run.close()
        print(f"process spend ${run.spent:.3f}; ledger total ${ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
