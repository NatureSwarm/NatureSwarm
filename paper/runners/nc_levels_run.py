#!/usr/bin/env python3
"""Run the pre-registered levels-of-selection study (registrations/prereg_levels_selection.md).

Genes, credit, regimes and operators are in rescueenv/levels.py. Stages, in the registered priority order:

  premise    per candidate (C1, C2, C3 in order): pure cooperative and pure selfish teams, mirrored mixed teams (4 + 4),
             rare mutants (one defector among cooperators, one cooperator among defectors) on both missions and the 12
             premise seeds; with C1 also two randomized teams per cell for the contextual analysis
  evolve     regimes I, G, K, R (and the optional G25), replicates 0-4, 8 evaluated generations of 8 teams of 8 drones
  heldout    the final population (generation 8) of every replicate on the held-out cells, with anchors (pure
             cooperative, pure selfish, the coordinator)

Episodes: experiments/nc/levels/episodes/<model>/<mission>/<team key>/s<seed>.json (an existing file is never rerun;
identical teams on the same seed share their episode), with per-call rows and the API spend of uncached calls (as
scripts/nc_span_run.py). Histories: experiments/nc/levels/evolve/<model>/<candidate>/<regime>/rep<k>.json. Spend
ledger: experiments/nc/levels/spend.jsonl (one row per episode run, one per failed attempt, one per process).

  python3 scripts/nc_levels_run.py dry
  python3 scripts/nc_levels_run.py project
  python3 scripts/nc_levels_run.py premise --candidate C1
  python3 scripts/nc_levels_run.py check                     # premise criteria of every candidate run so far
  python3 scripts/nc_levels_run.py evolve --candidate C1 --regimes I,G,K,R --reps 0
  python3 scripts/nc_levels_run.py heldout --candidate C1 --regimes I,G,K,R --reps 0-4 [--extended]
  python3 scripts/nc_levels_run.py anchors --candidate C1 [--extended]
  python3 scripts/nc_levels_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import json
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from natureswarm.natureenv.common import DecisionEngine  # noqa: E402
from natureswarm.rescueenv import levels as L  # noqa: E402

OUT = ROOT / "experiments/nc/levels"
LEDGER = OUT / "spend.jsonl"
MODEL = "gemini-2.5-flash-lite"
SECOND = "or/openai/gpt-oss-20b"
HARD_CAP = 40.0
CEILING = 38.0          # no episode starts if ledger + reserves in flight + its own reserve would exceed this
RESERVE = {MODEL: 0.03, SECOND: 0.02}            # US$ held per in-flight 8-drone episode (x3 with 16 drones)
WAIT_403 = 120          # s to wait after HTTP 403 "A valid API key or GCP project is required" (transient before)
TRIES = 40


def safe(model: str) -> str:
    return model.replace("/", "_")


# ----------------------------------------------------------------------------- paths and ledger
def ep_path(model: str, mission: str, key: str, seed: int, out: Path = None) -> Path:
    return (out or OUT) / "episodes" / safe(model) / mission / key / f"s{seed}.json"


def coord_path(model: str, mission: str, seed: int, out: Path = None) -> Path:
    return (out or OUT) / "episodes" / safe(model) / mission / "coordinator" / f"s{seed}.json"


def history_path(model: str, cand: str, regime: str, rep: int, out: Path = None) -> Path:
    return (out or OUT) / "evolve" / safe(model) / cand / regime / f"rep{rep}.json"


def ledger_rows() -> list:
    if not LEDGER.exists():
        return []
    return [json.loads(x) for x in LEDGER.read_text().splitlines() if x.strip()]


def ledger_total() -> float:
    return sum(float(r.get("api_usd", 0.0)) for r in ledger_rows() if r.get("row") in ("episode", "failed"))


_ledger_lock = threading.Lock()


def ledger_write(row: dict):
    with _ledger_lock:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with open(LEDGER, "a") as fh:
            fh.write(json.dumps(dict(row, study="levels",
                                     t=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))) + "\n")


class SpendCap(RuntimeError):
    pass


# ----------------------------------------------------------------------------- episodes
def run_episode(mission: str, team, seed: int, model: str, client=None, policy=None, coordinator: bool = False,
                holder: list = None):
    """One episode: a Mosaic team with one genome per drone (or the coordinator, coordinator=True). Returns
    (record, engine); the engine is also put in `holder` before the episode starts (so that a failed attempt's spend
    can be read)."""
    from nc_span_run import CallRec, SpanEngine, engine_settings
    st = engine_settings("rescue", model)
    eng = SpanEngine(client if policy is None else None, model, temperature=0.7, base_seed=seed, policy=policy, **st)
    if holder is not None:
        holder.append(eng)
    if eng.rec is None:
        class _Free:
            stats = None

            def generate(self, *a, **k):
                raise RuntimeError("no model calls in a rule-based run")
        eng.rec = CallRec(_Free())
    t0 = time.time()
    if coordinator:
        from natureswarm.rescueenv.mission import RescueMission
        from natureswarm.rescueenv.orgs import ORGS
        m = RescueMission(L.mission_config(mission), ORGS["hierarchy"], eng, seed)
        key = "coordinator"
    else:
        m = L.make(mission, team, eng, seed)
        key = L.team_key(team)
    res = m.run()
    res.pop("trace", None)
    rec = {"mission": mission, "model": model, "seed": seed, "key": key, "result": res, "llm": eng.stats(),
           "engine": st, "calls": eng.rec.rows,
           "api": {"cost_usd": round(eng.rec.api_cost, 6), "calls": eng.rec.api_calls, "cached": eng.rec.cached},
           "wall_s": round(time.time() - t0, 1)}
    return rec, eng


class Runner:
    """Runs each episode once (in-process de-duplication by path), records spend, waits out transient HTTP 403s, and
    stops starting episodes at the ceiling."""

    def __init__(self, model: str, client, parallel: int, proc: str, cap: float = CEILING, out: Path = None,
                 policy=None):
        self.model, self.client, self.proc, self.cap = model, client, proc, min(cap, CEILING)
        self.out, self.policy = out or OUT, policy
        self.pool = ThreadPoolExecutor(max_workers=parallel)
        self.lock = threading.Lock()
        self.inflight = {}
        self.reserved = 0.0
        self.spent = 0.0
        self.ran = self.failed = 0

    def submit(self, mission: str, team, seed: int, why: str, coordinator: bool = False):
        p = coord_path(self.model, mission, seed, self.out) if coordinator else \
            ep_path(self.model, mission, L.team_key(team), seed, self.out)
        with self.lock:
            if str(p) in self.inflight:
                return self.inflight[str(p)]
            f = self.pool.submit(self._episode, mission, team, seed, p, why, coordinator)
            self.inflight[str(p)] = f
            return f

    def _episode(self, mission, team, seed, p: Path, why: str, coordinator: bool) -> dict:
        if p.exists():
            return json.loads(p.read_text())
        size = 1 if (coordinator or len(team) <= 8) else 3
        hold = 0.0 if self.policy is not None else RESERVE.get(self.model, 0.03) * size
        with self.lock:
            if self.policy is None and ledger_total() + self.reserved + hold > self.cap:
                raise SpendCap(f"ceiling ${self.cap:.2f} reached (ledger ${ledger_total():.3f}, "
                               f"${self.reserved:.2f} in flight)")
            self.reserved += hold
        try:
            for attempt in range(TRIES):
                try:
                    return self._run(mission, team, seed, p, why, coordinator)
                except SpendCap:
                    raise
                except Exception as e:  # noqa: BLE001
                    msg = f"{type(e).__name__}: {str(e)[:200]}"
                    if self.policy is not None or attempt == TRIES - 1:
                        raise
                    wait = WAIT_403 if "403" in msg else 60
                    print(f"[{self.proc}] {why} {mission} s{seed} attempt {attempt}: {msg}; retry in {wait}s",
                          flush=True)
                    time.sleep(wait)
        finally:
            with self.lock:
                self.reserved -= hold

    def _run(self, mission, team, seed, p: Path, why: str, coordinator: bool) -> dict:
        holder = []
        try:
            rec, eng = run_episode(mission, team, seed, self.model, self.client, self.policy, coordinator, holder)
        except Exception as e:
            if self.policy is None and holder and holder[0].rec is not None and holder[0].rec.api_cost > 0:
                cost = holder[0].rec.api_cost              # calls paid before the failure (now cached)
                with self.lock:
                    self.spent += cost
                ledger_write({"row": "failed", "proc": self.proc, "stage": why.split("/")[0], "why": why,
                              "model": self.model, "mission": mission, "seed": seed, "api_usd": round(cost, 6),
                              "api_calls": holder[0].rec.api_calls, "error": f"{type(e).__name__}: {str(e)[:160]}"})
            raise
        rec["why"] = why
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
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
        if self.policy is None:
            st = eng.stats()
            ledger_write({"row": "episode", "proc": self.proc, "stage": why.split("/")[0], "why": why,
                          "model": self.model, "mission": mission, "team": rec["key"], "seed": seed,
                          "api_usd": round(eng.rec.api_cost, 6), "list_usd": st["cost_usd"], "calls": st["calls"],
                          "api_calls": eng.rec.api_calls, "prompt_tokens": st["prompt_tokens"],
                          "output_tokens": st["output_tokens"], "parse_failures": st["parse_failures"],
                          "wall_s": rec["wall_s"], "score": rec["result"]["score"]})
            print(f"[{self.proc}] {why} {mission} {rec['key']} s{seed} score={rec['result']['score']:.3f} "
                  f"calls={st['calls']} api=${eng.rec.api_cost:.4f} ledger=${ledger_total():.3f}", flush=True)
        return rec

    def close(self):
        self.pool.shutdown(wait=True)
        if self.policy is not None or self.client is None:
            return
        snap = self.client.stats.snapshot()["total"]
        ledger_write({"row": "process", "proc": self.proc, "model": self.model, "episodes_run": self.ran,
                      "api_usd_episodes": round(self.spent, 6),
                      "client_api_usd": round(float(snap.get("api_cost_usd", 0.0)), 6),
                      "client_calls": snap.get("calls", 0), "client_cache_hits": snap.get("cache_hits", 0)})


def make_client(concurrency: int = 160):
    from natureswarm.llm import LLMClient
    return LLMClient(max_concurrency=concurrency, timeout_s=180, max_retries=30)


# ----------------------------------------------------------------------------- premise stage
def premise(run: Runner, cand) -> list:
    jobs = L.premise_jobs(cand, contextual=(cand.name == "C1"))
    futs = [(lab, m, s, team, run.submit(m, team, s, f"premise/{cand.name}/{lab}")) for lab, m, s, team in jobs]
    out = []
    for lab, m, s, team, f in futs:
        out.append((lab, m, s, team, f.result()))
    return out


def load_premise(cand, model: str = MODEL, out: Path = None, contextual: bool = None) -> list:
    """(label, mission, seed, team, record) of a candidate's premise stage (None where not stored)."""
    ctx = (cand.name == "C1") if contextual is None else contextual
    rows = []
    for lab, m, s, team in L.premise_jobs(cand, contextual=ctx):
        p = ep_path(model, m, L.team_key(team), s, out)
        rows.append((lab, m, s, team, json.loads(p.read_text()) if p.exists() else None))
    return rows


def one_sided_t(v):
    """Mean, 95% t interval, t, df and one-sided p (mean > 0) of a vector."""
    v = np.asarray(v, float)
    n = len(v)
    m, sd = float(v.mean()), float(v.std(ddof=1)) if n > 1 else float("nan")
    if n < 2 or sd == 0:
        return {"n": n, "mean": m, "lo": m, "hi": m, "t": float("inf") if m > 0 else 0.0, "df": n - 1,
                "p": 0.0 if m > 0 else 1.0}
    se = sd / np.sqrt(n)
    h = stats.t.ppf(0.975, n - 1) * se
    t = m / se
    return {"n": n, "mean": m, "lo": m - h, "hi": m + h, "t": float(t), "df": n - 1, "p": float(stats.t.sf(t, n - 1))}


def premise_stats(cand, model: str = MODEL, rule: str = "split", out: Path = None) -> dict:
    """The registered premise criteria of a candidate (prereg section 5): (a) team benefit, per cell (mission, seed)
    pure cooperative minus pure selfish team score, one-sided t, p < 0.05; (b) individual cost, per cell the mean over
    the two mirrored mixed teams of (mean credit of defectors - mean credit of cooperators), one-sided t, p < 0.05.
    Also the rare-mutant contrasts and the Traulsen-Nowak yardstick (reported, not criteria)."""
    rows = load_premise(cand, model, out)
    by = {(lab, m, s): rec for lab, m, s, _, rec in rows}
    c = L.cooperator(cand)
    cells = [(m, s) for m in L.MISSIONS for s in L.PREMISE_SEEDS]
    if any(by.get((lab, m, s)) is None for m, s in cells for lab in ("coop", "selfish", "mixedA", "mixedB")):
        return {"complete": False}
    a = [by[("coop", m, s)]["result"]["score"] - by[("selfish", m, s)]["result"]["score"] for m, s in cells]
    b = []
    for m, s in cells:
        d = []
        for lab in ("mixedA", "mixedB"):
            r = by[(lab, m, s)]["result"]["levels"]
            cr = r["credit"][rule]
            co = [x for x, g in zip(cr, r["genomes"]) if tuple(g) == c]
            de = [x for x, g in zip(cr, r["genomes"]) if tuple(g) != c]
            d.append(np.mean(de) - np.mean(co))
        b.append(float(np.mean(d)))
    A, Bc = one_sided_t(a), one_sided_t(b)
    rare = {}
    for lab in ("rare_defector", "rare_cooperator"):
        v = []
        for m, s in cells:
            rec = by.get((lab, m, s))
            if rec is None:
                continue
            r = rec["result"]["levels"]
            cr = r["credit"][rule]
            j = s % L.N_DRONES
            v.append(cr[j] - np.mean([x for i, x in enumerate(cr) if i != j]))
        if v:
            rare[lab] = one_sided_t(v)
    # yardstick: B = net team gain per cooperator (victims), c = individual cost (credit); b/c = 1 + B/c vs 1 + n/m
    nv = np.mean([by[("coop", m, s)]["result"]["victims"] for m, s in cells])
    Bn = A["mean"] * nv / L.N_DRONES
    bc = 1 + Bn / Bc["mean"] if Bc["mean"] > 0 else float("nan")
    passed = A["p"] < 0.05 and A["mean"] > 0 and Bc["p"] < 0.05 and Bc["mean"] > 0
    return {"complete": True, "candidate": cand.name, "rule": rule, "a": A, "b": Bc, "a_values": a, "b_values": b,
            "rare": rare, "bc": bc, "bc_threshold": 1 + L.N_DRONES / L.N_TEAMS, "passed": bool(passed)}


def chosen_candidate(model: str = MODEL, out: Path = None):
    """The registered rule: the first candidate (C1, C2, C3) whose premise check passes; if none passes, the last one
    checked. Returns (name, {name: stats}) or (None, ...) while the check is incomplete."""
    res = {}
    for name in L.CANDIDATE_ORDER:
        st = premise_stats(L.CANDIDATES[name], model, out=out)
        res[name] = st
        if not st.get("complete"):
            return None, res
        if st["passed"]:
            return name, res
    return L.CANDIDATE_ORDER[-1], res


# ----------------------------------------------------------------------------- evolution
def evolve_line(run: Runner, cand, regime: str, rep: int, generations: int = L.GENERATIONS) -> dict:
    """One evolutionary run (deterministic given its seeds: rerunning it loads the stored episodes)."""
    hp = history_path(run.model, cand.name, regime, rep, run.out)
    rec = json.loads(hp.read_text()) if hp.exists() else None
    if rec is None:
        rec = {"candidate": cand.name, "regime": regime, "replicate": rep, "model": run.model, "mu": L.MU,
               "migration": L.MIGRATION.get(regime, 0.0), "history": [],
               "next_population": [[list(g) for g in t] for t in L.initial(regime, rep, cand)], "next_parents": None}
    while len(rec["history"]) < generations:
        gen = len(rec["history"])
        teams = [[tuple(g) for g in t] for t in rec["next_population"]]
        mission, seed = L.train_mission(gen), L.train_seed(rep, gen)
        futs = [run.submit(mission, t, seed, f"evolve/{cand.name}/{regime}/rep{rep}/g{gen}") for t in teams]
        eps = [f.result() for f in futs]
        team_fit = [e["result"]["score"] for e in eps]
        ind = [e["result"]["levels"]["credit"]["split"] for e in eps]
        ind_first = [e["result"]["levels"]["credit"]["first"] for e in eps]
        rng = L.selection_rng(regime, rep, gen)
        new, parents = L.next_generation(regime, teams, team_fit, ind, rng, cand.free)
        rec["history"].append({
            "generation": gen, "mission": mission, "seed": seed, "teams": [L.team_key(t) for t in teams],
            "parents_of_this": rec["next_parents"], "team_score": team_fit, "credit": ind, "credit_first": ind_first,
            "mean_cooperation": L.mean_cooperation(teams, cand), "gene_freq": L.gene_freq(teams),
            "variance": [L.variance_parts(teams, i) for i in range(3)],
            "prompt_tokens_per_call": [e["llm"]["prompt_tokens"] / max(1, e["llm"]["calls"]) for e in eps],
            "list_usd": [e["llm"]["cost_usd"] for e in eps]})
        rec["next_population"] = [[list(g) for g in t] for t in new]
        rec["next_parents"] = parents
        hp.parent.mkdir(parents=True, exist_ok=True)
        tmp = hp.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(hp)
        print(f"== {cand.name} {regime} rep{rep} g{gen} {mission}: coop {rec['history'][-1]['mean_cooperation']:.3f} "
              f"-> {L.mean_cooperation(new, cand):.3f}", flush=True)
    return rec


def final_population(model: str, cand: str, regime: str, rep: int, out: Path = None):
    hp = history_path(model, cand, regime, rep, out)
    if not hp.exists():
        return None
    rec = json.loads(hp.read_text())
    if len(rec["history"]) < L.GENERATIONS:
        return None
    return [[tuple(g) for g in t] for t in rec["next_population"]]


# ----------------------------------------------------------------------------- held-out cells
def heldout_cells(teams: list, extended: bool = False, seeds_per_team: int = 2) -> list:
    """(mission, seed, team) for a final population: primary, team j on seeds 200+j and 208+j of both missions;
    extended, team j on levels-fire3 and rescue-basefail seed 300+j, and teams j and j+4 merged (16 drones) on
    rescue-scale16 seed 300+j (j = 0-3)."""
    out = []
    if not extended:
        for j, t in enumerate(teams):
            for m in L.MISSIONS:
                for k in range(seeds_per_team):
                    out.append((m, L.HELDOUT_SEEDS[j + 8 * k], t))
        return out
    for j, t in enumerate(teams):
        for m in ("levels-fire3", "rescue-basefail"):
            out.append((m, L.EXT_SEEDS[j], t))
    for j in range(4):
        out.append(("rescue-scale16", L.EXT_SEEDS[j], list(teams[j]) + list(teams[j + 4])))
    return out


def anchor_cells(cand, extended: bool = False) -> list:
    """(label, mission, seed, team or None for the coordinator) on the held-out cells."""
    c, x = L.cooperator(cand), L.defector(cand)
    out = []
    if not extended:
        for m in L.MISSIONS:
            for s in L.HELDOUT_SEEDS:
                out += [("coop", m, s, [c] * 8), ("selfish", m, s, [x] * 8), ("coordinator", m, s, None)]
        return out
    for m in ("levels-fire3", "rescue-basefail"):
        for s in L.EXT_SEEDS:
            out += [("coop", m, s, [c] * 8), ("selfish", m, s, [x] * 8), ("coordinator", m, s, None)]
    for s in L.EXT_SEEDS[:4]:
        out += [("coop", "rescue-scale16", s, [c] * 16), ("selfish", "rescue-scale16", s, [x] * 16),
                ("coordinator", "rescue-scale16", s, None)]
    return out


# ----------------------------------------------------------------------------- dry run and projection
DRY_SEEDS = (1000, 1001)


def dry():
    from nc_span_run import dry_policy
    cand = L.CANDIDATES["C1"]
    c, x = L.cooperator(cand), L.defector(cand)
    S = L.mixed_slots(0)
    teams = {"coop": [c] * 8, "selfish": [x] * 8, "mixed": [c if i in S else x for i in range(8)],
             "random": L.random_team(0, 0, cand), "share_only_selfish": [(0, 1, 1)] * 8}
    res = {}
    for m in list(L.MISSIONS) + ["levels-fire3", "rescue-basefail"]:
        for name, t in teams.items():
            calls = chars = 0
            for s in DRY_SEEDS:
                rows = []
                L.make(m, t, DecisionEngine(None, "dry", policy=dry_policy(rows), base_seed=s), s).run()
                calls += len(rows)
                chars += sum(r[1] for r in rows)
            res[f"{m}|{name}"] = {"calls": calls / len(DRY_SEEDS), "chars": chars / len(DRY_SEEDS)}
            print(m, name, res[f"{m}|{name}"], flush=True)
    for name in ("coop", "selfish"):
        calls = chars = 0
        for s in DRY_SEEDS:
            rows = []
            L.make("rescue-scale16", teams[name] * 2, DecisionEngine(None, "dry", policy=dry_policy(rows), base_seed=s),
                   s).run()
            calls += len(rows)
            chars += sum(r[1] for r in rows)
        res[f"rescue-scale16|{name}"] = {"calls": calls / len(DRY_SEEDS), "chars": chars / len(DRY_SEEDS)}
        print("rescue-scale16", name, res[f"rescue-scale16|{name}"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dry_run.json").write_text(json.dumps(res, indent=1))
    return res


STORED_MOSAIC = {MODEL: ["experiments/nc/design_dev/rescue/gemini-2.5-flash-lite/rescue-clustered/roost-v1/s*.json",
                         "experiments/nc/design_confirm/rescue/gemini-2.5-flash-lite/rescue-clustered/roost-v1/s*.json",
                         "experiments/nc/evo_regimes/episodes/gemini-2.5-flash-lite/R0/mosaic-11101-net-f0/s2*.json"],
                 SECOND: ["experiments/nc/design_confirm/rescue/or_openai_gpt-oss-20b/rescue-clustered/roost-v1/s*.json"]}
INPUT_SHARE = 0.75      # share of a stored Mosaic episode's list price that is input tokens (Gemini 2.5 Flash-Lite)


def stored_mosaic_cost(model: str) -> float:
    import glob
    fs = [f for pat in STORED_MOSAIC[model] for f in glob.glob(str(ROOT / pat)) if not f.endswith(".logs.jsonl")]
    return float(np.mean([json.loads(Path(f).read_text())["llm"]["cost_usd"] for f in fs]))


def episode_cost(model: str, mission: str, comp: str, dryres: dict) -> float:
    """Projected list price of one episode: the stored hand-made Mosaic episodes on rescue-clustered (the pure
    cooperative team), scaled by the dry run's prompt characters (input share) and calls (output share)."""
    base = dryres["rescue-clustered|coop"]
    r = dryres[f"{mission}|{comp}"]
    return stored_mosaic_cost(model) * (INPUT_SHARE * r["chars"] / base["chars"] + (1 - INPUT_SHARE) * r["calls"] / base["calls"])


def projection(dryres: dict = None) -> dict:
    """Projected API spend per stage ('mean'; 'high' = 1.5 x mean), with no cache hit counted except where noted."""
    dryres = dryres or json.loads((OUT / "dry_run.json").read_text())

    def ec(mission, comp, model=MODEL):
        return episode_cost(model, mission, comp, dryres)

    mixed = {m: ec(m, "mixed") for m in L.MISSIONS}
    mix_avg = float(np.mean(list(mixed.values())))
    stages = {}
    prem1 = sum(ec(m, comp) for m in L.MISSIONS for comp in ("coop", "selfish", "mixed", "mixed", "mixed", "mixed",
                                                              "random", "random")) * len(L.PREMISE_SEEDS)
    stages["premise C1"] = prem1
    stages["premise C2 or C3 (each)"] = prem1 * 6 / 8
    n_evo = 4 * len(L.REPLICATES) * L.GENERATIONS * 8 - 2 * len(L.REPLICATES) * 8      # gen 0 shared by I, G, R
    stages["evolution I, G, K, R"] = n_evo * mix_avg
    stages["held-out primary"] = 4 * len(L.REPLICATES) * 32 * mix_avg
    stages["anchors primary"] = sum(ec(m, comp) for m in L.MISSIONS for comp in ("coop", "selfish")) * 16 + \
        2 * 16 * 0.0035
    ext = 8 * (ec("levels-fire3", "mixed") + ec("rescue-basefail", "mixed")) + 4 * ec("rescue-scale16", "coop")
    stages["held-out extended"] = 4 * len(L.REPLICATES) * ext
    stages["anchors extended"] = 8 * sum(ec(m, comp) for m in ("levels-fire3", "rescue-basefail") for comp in ("coop", "selfish")) \
        + 4 * (ec("rescue-scale16", "coop") + ec("rescue-scale16", "selfish")) + 20 * 0.004
    stages["G25 arm (evolution and primary held-out)"] = (len(L.REPLICATES) * (L.GENERATIONS - 1) * 8 +
                                                          len(L.REPLICATES) * 32) * mix_avg
    oss = float(np.mean([ec(m, "mixed", SECOND) for m in L.MISSIONS]))
    stages["gpt-oss 20B replication (3 replicates)"] = (4 * 3 * L.GENERATIONS * 8 - 2 * 3 * 8 + 4 * 3 * 16 + 64) * oss
    stages["extra replicates 5-6 (I, G, K, R)"] = (2 * (4 * L.GENERATIONS * 8 - 16) + 2 * 4 * 32) * mix_avg
    return {"per_episode": {f"{m}|{c}": ec(m, c) for m in list(L.MISSIONS) + ["levels-fire3", "rescue-basefail"]
                            for c in ("coop", "selfish", "mixed")} | {"rescue-scale16|coop": ec("rescue-scale16", "coop")},
            "stored_mosaic_cost": {MODEL: stored_mosaic_cost(MODEL), SECOND: stored_mosaic_cost(SECOND)},
            "stages": {k: {"mean": v, "high": 1.5 * v} for k, v in stages.items()}}


STAGE_ORDER = ["premise C1", "premise C2 or C3 (each)", "evolution I, G, K, R", "held-out primary", "anchors primary",
               "held-out extended", "anchors extended", "G25 arm (evolution and primary held-out)",
               "gpt-oss 20B replication (3 replicates)", "extra replicates 5-6 (I, G, K, R)"]


def may_start(stage: str, remaining_high: float, proj: dict = None) -> tuple:
    """Budget rule (prereg section 9): a stage starts only if the ledger total, plus the 'high' projection of the
    earlier stages still to run, plus 1.25 x the stage's 'mean' projection, is at most US$38."""
    proj = proj or projection()
    need = ledger_total() + remaining_high + 1.25 * proj["stages"][stage]["mean"]
    return need <= CEILING, need


# ----------------------------------------------------------------------------- main
def reps_arg(s: str) -> list:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "project", "premise", "check", "evolve", "heldout", "anchors", "status"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--candidate", default="C1")
    ap.add_argument("--regimes", default="I,G,K,R")
    ap.add_argument("--reps", default="0-4")
    ap.add_argument("--extended", action="store_true")
    ap.add_argument("--seeds-per-team", type=int, default=2)
    ap.add_argument("--parallel", type=int, default=48)
    ap.add_argument("--concurrency", type=int, default=160)
    ap.add_argument("--max-spend", type=float, default=CEILING)
    a = ap.parse_args()
    if a.cmd == "dry":
        dry()
        return
    if a.cmd == "project":
        print(json.dumps(projection(), indent=1))
        return
    if a.cmd == "status":
        print(f"ledger total API spend: ${ledger_total():.3f}")
        for p in sorted((OUT / "evolve").glob("*/*/*/rep*.json")) if (OUT / "evolve").exists() else []:
            h = json.loads(p.read_text())["history"]
            print(p.relative_to(OUT), len(h), "generations; coop", [round(x["mean_cooperation"], 3) for x in h])
        return
    if a.cmd == "check":
        name, res = chosen_candidate(a.model)
        for k, v in res.items():
            if v.get("complete"):
                print(k, "passed" if v["passed"] else "failed", "a", {x: round(y, 4) for x, y in v["a"].items()},
                      "b", {x: round(y, 4) for x, y in v["b"].items()})
        print("chosen:", name)
        return
    cand = L.CANDIDATES[a.candidate]
    client = make_client(a.concurrency)
    proc = f"{a.cmd}-{safe(a.model)}-{os.getpid()}"
    run = Runner(a.model, client, a.parallel, proc, cap=a.max_spend)
    try:
        if a.cmd == "premise":
            premise(run, cand)
            st = premise_stats(cand, a.model)
            print(json.dumps({k: v for k, v in st.items() if k not in ("a_values", "b_values")}, default=float))
        elif a.cmd == "evolve":
            jobs = [(r, k) for k in reps_arg(a.reps) for r in a.regimes.split(",")]
            with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
                futs = {ex.submit(evolve_line, run, cand, r, k): (r, k) for r, k in jobs}
                for f, j in futs.items():
                    try:
                        f.result()
                    except Exception as e:  # noqa: BLE001
                        print("RUN FAILED", j, type(e).__name__, str(e)[:300], flush=True)
                        traceback.print_exc()
        elif a.cmd == "heldout":
            futs = []
            for r in a.regimes.split(","):
                for k in reps_arg(a.reps):
                    teams = final_population(a.model, cand.name, r, k)
                    if teams is None:
                        print("no final population", r, k, flush=True)
                        continue
                    for m, s, t in heldout_cells(teams, a.extended, a.seeds_per_team):
                        futs.append(run.submit(m, t, s, f"heldout/{cand.name}/{r}/rep{k}"))
            fails = 0
            for f in futs:
                try:
                    f.result()
                except Exception as e:  # noqa: BLE001
                    fails += 1
                    print("FAILED", type(e).__name__, str(e)[:300], flush=True)
            print(f"held-out done; {len(futs)} episodes, failures {fails}", flush=True)
        elif a.cmd == "anchors":
            futs = [run.submit(m, t, s, f"anchor/{cand.name}/{lab}", coordinator=t is None)
                    for lab, m, s, t in anchor_cells(cand, a.extended)]
            fails = 0
            for f in futs:
                try:
                    f.result()
                except Exception as e:  # noqa: BLE001
                    fails += 1
                    print("FAILED", type(e).__name__, str(e)[:300], flush=True)
            print(f"anchors done; {len(futs)} episodes, failures {fails}", flush=True)
    finally:
        run.close()
        print(f"process spend ${run.spent:.3f}; ledger total ${ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
