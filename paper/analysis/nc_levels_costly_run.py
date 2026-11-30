#!/usr/bin/env python3
"""Run the pre-registered study "levels of selection when cooperation is costly" (registrations/prereg_levels_costly.md).

Worlds, genes, credit and candidates are in rescueenv/levels_costly.py; the selection operators are the first study's
(rescueenv/levels.py), unchanged. Stages, in the registered order:

  calibrate  rule-based calibration of the candidate worlds (rescueenv/heuristic_drone.py; no model call)
  dry        rule-based dry run (random choices; no model call) for the cost projection
  premise    per candidate (relay, help, share, in this order): pure cooperative and pure selfish teams, mirrored mixed
             teams (4 + 4), rare mutants and two randomized teams on the candidate's world and the 24 premise seeds
  evolve     regimes I, G, K, R, replicates 0..N-1 (N by the budget rule), 8 evaluated generations of 8 teams of 8
  heldout    the final population (generation 8) of every run on new seeds of the training world and on a world not
             seen in evolution; anchors: pure cooperative, pure selfish, the hand-made coordinator

Episodes: experiments/nc/levels_costly/episodes/<model>/<mission>/<team key>/s<seed>.json (an existing file is never
rerun; identical teams on the same seed share their episode). Decision logs, gzipped and kept out of git:
experiments/nc/levels_costly/decision_logs/... Histories: experiments/nc/levels_costly/evolve/<model>/<candidate>/
<regime>/rep<k>.json. Spend ledger: experiments/nc/levels_costly/spend.jsonl (one row per episode run, one per failed
attempt, one per process).

  python3 scripts/nc_levels_costly_run.py calibrate
  python3 scripts/nc_levels_costly_run.py dry
  python3 scripts/nc_levels_costly_run.py project
  python3 scripts/nc_levels_costly_run.py premise --candidate relay
  python3 scripts/nc_levels_costly_run.py check
  python3 scripts/nc_levels_costly_run.py replicates          # the budget rule for the number of runs per regime
  python3 scripts/nc_levels_costly_run.py evolve --candidate help --regimes I,G,K,R --reps 0-7
  python3 scripts/nc_levels_costly_run.py heldout --candidate help --reps 0-7
  python3 scripts/nc_levels_costly_run.py anchors --candidate help
  python3 scripts/nc_levels_costly_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import gzip
import json
import os
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from natureswarm.natureenv.common import DecisionEngine  # noqa: E402
from natureswarm.rescueenv import levels_costly as C  # noqa: E402

OUT = ROOT / "experiments/nc/levels_costly"
LEDGER = OUT / "spend.jsonl"
MODEL = "gemini-2.5-flash-lite"
HARD_CAP = 60.0
CEILING = 58.0          # no episode starts if ledger + reserves in flight + its own reserve would exceed this
BUDGET_RULE = 57.0      # stages and the number of runs are planned against this (prereg section 9)
RESERVE = 0.03          # US$ held per in-flight 8-drone episode
WAIT_403 = 120          # s to wait after HTTP 403 "A valid API key or GCP project is required" (transient before)
TRIES = 40
MIN_FREE_GB = 2.0       # no episode starts while the disk has less free space than this


def safe(model: str) -> str:
    return model.replace("/", "_")


# ----------------------------------------------------------------------------- paths and ledger
def ep_path(model: str, mission: str, key: str, seed: int, out: Path = None) -> Path:
    return (out or OUT) / "episodes" / safe(model) / mission / key / f"s{seed}.json"


def coord_path(model: str, mission: str, seed: int, out: Path = None) -> Path:
    return (out or OUT) / "episodes" / safe(model) / mission / "coordinator" / f"s{seed}.json"


def log_path(p: Path, out: Path = None) -> Path:
    """Decision log of an episode: the same relative path under decision_logs/, gzipped (kept out of git)."""
    base = out or OUT
    rel = p.relative_to(base / "episodes")
    return base / "decision_logs" / rel.with_suffix(".logs.jsonl.gz")


def history_path(model: str, cand: str, regime: str, rep: int, out: Path = None) -> Path:
    return (out or OUT) / "evolve" / safe(model) / cand / regime / f"rep{rep}.json"


def ledger_rows(ledger: Path = None) -> list:
    lg = ledger or LEDGER
    if not lg.exists():
        return []
    rows = []
    for x in lg.read_text().splitlines():
        if x.strip():
            try:
                rows.append(json.loads(x))
            except json.JSONDecodeError:
                rows.append({"row": "failed", "api_usd": 0.01, "note": "unreadable ledger row counted as US$0.01"})
    return rows


def ledger_total(ledger: Path = None) -> float:
    return sum(float(r.get("api_usd", 0.0)) for r in ledger_rows(ledger) if r.get("row") in ("episode", "failed"))


_ledger_lock = threading.Lock()


def ledger_write(row: dict, ledger: Path = None):
    lg = ledger or LEDGER
    with _ledger_lock:
        lg.parent.mkdir(parents=True, exist_ok=True)
        with open(lg, "a") as fh:
            fh.write(json.dumps(dict(row, study="levels_costly",
                                     t=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))) + "\n")


def free_gb() -> float:
    return shutil.disk_usage(str(ROOT)).free / 1e9


class SpendCap(RuntimeError):
    pass


# ----------------------------------------------------------------------------- episodes
def run_episode(mission: str, team, seed: int, model: str, client=None, policy=None, coordinator: bool = False,
                holder: list = None):
    """One episode: a Mosaic team with one genome per drone (or the coordinator). Returns (record, engine)."""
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
        m = C.make_coordinator(mission, eng, seed)
        key = "coordinator"
    else:
        m = C.make(mission, team, eng, seed)
        key = C.team_key(team)
    res = m.run()
    res.pop("trace", None)
    rec = {"mission": mission, "model": model, "seed": seed, "key": key, "result": res, "llm": eng.stats(),
           "engine": st, "calls": eng.rec.rows,
           "api": {"cost_usd": round(eng.rec.api_cost, 6), "calls": eng.rec.api_calls, "cached": eng.rec.cached},
           "wall_s": round(time.time() - t0, 1)}
    return rec, eng


class Runner:
    """Runs each episode once (in-process de-duplication by path), records spend, waits out transient HTTP 403s,
    pauses while the disk is nearly full and stops starting episodes at the ceiling."""

    def __init__(self, model: str, client, parallel: int, proc: str, cap: float = CEILING, out: Path = None,
                 policy=None):
        self.model, self.client, self.proc, self.cap = model, client, proc, min(cap, CEILING)
        self.out, self.policy = out or OUT, policy
        self.ledger = self.out / "spend.jsonl"
        self.pool = ThreadPoolExecutor(max_workers=parallel)
        self.lock = threading.Lock()
        self.inflight = {}
        self.reserved = 0.0
        self.spent = 0.0
        self.ran = self.failed = 0

    def submit(self, mission: str, team, seed: int, why: str, coordinator: bool = False):
        p = coord_path(self.model, mission, seed, self.out) if coordinator else \
            ep_path(self.model, mission, C.team_key(team), seed, self.out)
        with self.lock:
            if str(p) in self.inflight:
                return self.inflight[str(p)]
            f = self.pool.submit(self._episode, mission, team, seed, p, why, coordinator)
            self.inflight[str(p)] = f
            return f

    def _episode(self, mission, team, seed, p: Path, why: str, coordinator: bool) -> dict:
        if p.exists():
            return json.loads(p.read_text())
        while self.policy is None and free_gb() < MIN_FREE_GB:
            print(f"[{self.proc}] disk has {free_gb():.1f} GB free; pausing 120 s", flush=True)
            time.sleep(120)
        size = 1 if (coordinator or len(team) <= 8) else 3
        hold = 0.0 if self.policy is not None else RESERVE * size
        with self.lock:
            if self.policy is None and ledger_total(self.ledger) + self.reserved + hold > self.cap:
                raise SpendCap(f"ceiling ${self.cap:.2f} reached (ledger ${ledger_total(self.ledger):.3f}, "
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
                              "api_calls": holder[0].rec.api_calls, "error": f"{type(e).__name__}: {str(e)[:160]}"},
                             self.ledger)
            raise
        rec["why"] = why
        p.parent.mkdir(parents=True, exist_ok=True)
        lp = log_path(p, self.out)
        lp.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(lp, "wt") as fh:
            for row in eng.samples:
                fh.write(json.dumps({"sample": True, **row}) + "\n")
            for row in eng.log:
                fh.write(json.dumps(row, default=str) + "\n")
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(rec, default=str))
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
                          "wall_s": rec["wall_s"], "score": rec["result"]["score"]}, self.ledger)
            print(f"[{self.proc}] {why} {mission} {rec['key']} s{seed} score={rec['result']['score']:.3f} "
                  f"calls={st['calls']} api=${eng.rec.api_cost:.4f} ledger=${ledger_total(self.ledger):.3f}", flush=True)
        return rec

    def close(self):
        self.pool.shutdown(wait=True)
        if self.policy is not None or self.client is None:
            return
        snap = self.client.stats.snapshot()["total"]
        ledger_write({"row": "process", "proc": self.proc, "model": self.model, "episodes_run": self.ran,
                      "api_usd_episodes": round(self.spent, 6),
                      "client_api_usd": round(float(snap.get("api_cost_usd", 0.0)), 6),
                      "client_calls": snap.get("calls", 0), "client_cache_hits": snap.get("cache_hits", 0)},
                     self.ledger)


def make_client(concurrency: int = 16):
    from natureswarm.llm import LLMClient
    return LLMClient(max_concurrency=concurrency, timeout_s=180, max_retries=30)


# ----------------------------------------------------------------------------- premise stage
def premise(run: Runner, cand) -> list:
    futs = [(lab, m, s, team, run.submit(m, team, s, f"premise/{cand.name}/{lab}"))
            for lab, m, s, team in C.premise_jobs(cand)]
    return [(lab, m, s, team, f.result()) for lab, m, s, team, f in futs]


def load_premise(cand, model: str = MODEL, out: Path = None) -> list:
    rows = []
    for lab, m, s, team in C.premise_jobs(cand):
        p = ep_path(model, m, C.team_key(team), s, out)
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


def ols_cluster(X, y, groups):
    """OLS with CR1 cluster-robust standard errors; 95% t intervals with G - 1 df."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    XtX = np.linalg.pinv(X.T @ X)
    beta = XtX @ X.T @ y
    u = y - X @ beta
    n, k = X.shape
    garr = np.asarray(groups)
    gs = sorted(set(groups))
    meat = np.zeros((k, k))
    for g in gs:
        idx = garr == g
        s = X[idx].T @ u[idx]
        meat += np.outer(s, s)
    G = len(gs)
    V = XtX @ meat @ XtX * (G / (G - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(np.diag(V))
    h = stats.t.ppf(0.975, G - 1) * se
    return beta, se, beta - h, beta + h, G


def contextual(recs: list, cand, rule: str = "split") -> dict:
    """OLS of a drone's credit on its own free gene and the mean of that gene over its 7 teammates (CR1 errors by
    team-episode): the own coefficient is the cost to the actor (negative for a dilemma), the teammates' coefficient
    the benefit to teammates (positive)."""
    gi = cand.gene
    X, y, grp = [], [], []
    for rec in recs:
        lv = rec["result"]["levels"]
        gs = [tuple(g) for g in lv["genomes"]]
        for i, g in enumerate(gs):
            oth = [gs[j][gi] for j in range(len(gs)) if j != i]
            X.append([1.0, float(g[gi]), float(np.mean(oth))])
            y.append(lv["credit"][rule][i])
            grp.append(f"{rec['mission']}|{rec['key']}|{rec['seed']}")
    beta, se, lo, hi, G = ols_cluster(X, y, grp)
    return {"own": (float(beta[1]), float(lo[1]), float(hi[1])),
            "teammates": (float(beta[2]), float(lo[2]), float(hi[2])), "clusters": G, "n": len(y)}


def premise_stats(cand, model: str = MODEL, rule: str = "split", out: Path = None) -> dict:
    """The registered premise criteria (prereg section 4.2): (a) team benefit, per seed pure cooperative minus pure
    selfish team score, one-sided t, p < 0.05; (b) individual cost, per seed the mean over the two mirrored mixed
    teams of (mean credit of defectors - mean credit of cooperators), one-sided t, p < 0.05, and in the randomized
    teams an own-gene coefficient below 0 and a teammates' coefficient above 0; (c) rare-mutant invasion, a defector
    among cooperators out-earns the mean of its 7 residents (mean above 0)."""
    rows = load_premise(cand, model, out)
    by = {(lab, s): rec for lab, m, s, _, rec in rows}
    labs = ("coop", "selfish", "mixedA", "mixedB", "rare_defector", "rare_cooperator", "random0", "random1")
    if any(by.get((lab, s)) is None for s in C.PREMISE_SEEDS for lab in labs):
        return {"complete": False, "candidate": cand.name}
    co = C.cooperator(cand)
    a = [by[("coop", s)]["result"]["score"] - by[("selfish", s)]["result"]["score"] for s in C.PREMISE_SEEDS]
    b = []
    for s in C.PREMISE_SEEDS:
        d = []
        for lab in ("mixedA", "mixedB"):
            r = by[(lab, s)]["result"]["levels"]
            cr = r["credit"][rule]
            cc = [x for x, g in zip(cr, r["genomes"]) if tuple(g) == co]
            de = [x for x, g in zip(cr, r["genomes"]) if tuple(g) != co]
            d.append(np.mean(de) - np.mean(cc))
        b.append(float(np.mean(d)))
    rare, slot = {}, {}
    for lab, pure in (("rare_defector", "coop"), ("rare_cooperator", "selfish")):
        v, w = [], []
        for s in C.PREMISE_SEEDS:
            cr = by[(lab, s)]["result"]["levels"]["credit"][rule]
            j = s % C.N_DRONES
            v.append(cr[j] - np.mean([x for i, x in enumerate(cr) if i != j]))
            w.append(cr[j] - by[(pure, s)]["result"]["levels"]["credit"][rule][j])
        rare[lab], slot[lab] = one_sided_t(v), one_sided_t(w)
    ctx = contextual([by[(f"random{k}", s)] for s in C.PREMISE_SEEDS for k in (0, 1)], cand, rule)
    A, Bc = one_sided_t(a), one_sided_t(b)
    nv = np.mean([by[("coop", s)]["result"]["victims"] for s in C.PREMISE_SEEDS])
    Bn = A["mean"] * nv / C.N_DRONES                   # net team gain per cooperator (victims)
    bc = 1 + Bn / Bc["mean"] if Bc["mean"] > 0 else float("nan")
    crit = {"a": bool(A["mean"] > 0 and A["p"] < 0.05),
            "b": bool(Bc["mean"] > 0 and Bc["p"] < 0.05 and ctx["own"][0] < 0 and ctx["teammates"][0] > 0),
            "c": bool(rare["rare_defector"]["mean"] > 0)}
    return {"complete": True, "candidate": cand.name, "rule": rule, "a": A, "b": Bc, "a_values": a, "b_values": b,
            "rare": rare, "slot": slot, "contextual": ctx, "bc": bc, "bc_threshold": 1 + C.N_DRONES / C.N_TEAMS,
            "criteria": crit, "passed": all(crit.values())}


def chosen_candidate(model: str = MODEL, out: Path = None):
    """The registered rule: the first candidate (relay, help, share) whose premise check passes; if none passes, the
    candidate whose larger p value of criteria (a) and (b) is smallest. Returns (name, {name: stats}); name is None
    while the check is incomplete."""
    res = {}
    for name in C.CANDIDATE_ORDER:
        st = premise_stats(C.CANDIDATES[name], model, out=out)
        res[name] = st
        if not st.get("complete"):
            return None, res
        if st["passed"]:
            return name, res
    best = min(C.CANDIDATE_ORDER, key=lambda n: (max(res[n]["a"]["p"], res[n]["b"]["p"]), C.CANDIDATE_ORDER.index(n)))
    return best, res


# ----------------------------------------------------------------------------- evolution
def evolve_line(run: Runner, cand, regime: str, rep: int, generations: int = C.GENERATIONS) -> dict:
    """One evolutionary run (deterministic given its seeds: rerunning it loads the stored episodes and history)."""
    hp = history_path(run.model, cand.name, regime, rep, run.out)
    rec = json.loads(hp.read_text()) if hp.exists() else None
    if rec is None:
        rec = {"candidate": cand.name, "regime": regime, "replicate": rep, "model": run.model, "mu": C.MU,
               "migration": C.MIGRATION.get(regime, 0.0), "world": cand.world, "history": [],
               "next_population": [[list(g) for g in t] for t in C.initial(regime, rep, cand)], "next_parents": None}
    while len(rec["history"]) < generations:
        gen = len(rec["history"])
        teams = [[tuple(g) for g in t] for t in rec["next_population"]]
        seed = C.train_seed(rep, gen)
        futs = [run.submit(cand.world, t, seed, f"evolve/{cand.name}/{regime}/rep{rep}/g{gen}") for t in teams]
        eps = [f.result() for f in futs]
        team_fit = [e["result"]["score"] for e in eps]
        ind = [e["result"]["levels"]["credit"]["split"] for e in eps]
        rng = C.selection_rng(regime, rep, gen)
        new, parents = C.next_generation(regime, teams, team_fit, ind, rng, cand.free)
        rec["history"].append({
            "generation": gen, "mission": cand.world, "seed": seed, "teams": [C.team_key(t) for t in teams],
            "parents_of_this": rec["next_parents"], "team_score": team_fit, "credit": ind,
            "credit_first": [e["result"]["levels"]["credit"]["first"] for e in eps],
            "credit_both": [e["result"]["levels"]["credit"]["both"] for e in eps],
            "mean_cooperation": C.mean_cooperation(teams, cand), "gene_freq": C.gene_freq(teams),
            "variance": [C.variance_parts(teams, i) for i in range(3)],
            "prompt_tokens_per_call": [e["llm"]["prompt_tokens"] / max(1, e["llm"]["calls"]) for e in eps],
            "list_usd": [e["llm"]["cost_usd"] for e in eps]})
        rec["next_population"] = [[list(g) for g in t] for t in new]
        rec["next_parents"] = parents
        hp.parent.mkdir(parents=True, exist_ok=True)
        tmp = hp.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(hp)
        print(f"== {cand.name} {regime} rep{rep} g{gen}: coop {rec['history'][-1]['mean_cooperation']:.3f} "
              f"-> {C.mean_cooperation(new, cand):.3f}", flush=True)
    return rec


def final_population(model: str, cand: str, regime: str, rep: int, out: Path = None):
    hp = history_path(model, cand, regime, rep, out)
    if not hp.exists():
        return None
    rec = json.loads(hp.read_text())
    if len(rec["history"]) < C.GENERATIONS:
        return None
    return [[tuple(g) for g in t] for t in rec["next_population"]]


# ----------------------------------------------------------------------------- held-out cells
def heldout_cells(teams: list, cand, seeds_per_team: int = 2) -> list:
    """(mission, seed, team) for a final population: team j on seeds 200+j and 208+j of the training world and on seed
    300+j of the world not seen in evolution (the training world with three fire ignitions)."""
    out = []
    for j, t in enumerate(teams):
        for k in range(seeds_per_team):
            out.append((cand.world, C.HELDOUT_SEEDS[j + 8 * k], t))
        out.append((cand.unseen, C.UNSEEN_SEEDS[j], t))
    return out


def anchor_cells(cand) -> list:
    """(label, mission, seed, team or None for the coordinator) on the held-out cells."""
    c, x = C.cooperator(cand), C.defector(cand)
    out = []
    for m, seeds in ((cand.world, C.HELDOUT_SEEDS), (cand.unseen, C.UNSEEN_SEEDS)):
        for s in seeds:
            out += [("coop", m, s, [c] * 8), ("selfish", m, s, [x] * 8), ("coordinator", m, s, None)]
    return out


# ----------------------------------------------------------------------------- calibration (rule-based, no model)
def _calib_one(args):
    from natureswarm.rescueenv.heuristic_drone import heuristic_policy
    world, team, seed = args
    r = C.make(world, team, DecisionEngine(None, "heuristic", policy=heuristic_policy, base_seed=seed), seed).run()
    return {"score": r["score"], "credit": r["levels"]["credit"]["split"], "genomes": r["levels"]["genomes"],
            "post_ticks": sum(r["costly"]["post_ticks"]), "trapped_rescued": r["trapped_rescued"]}


def calibrate(workers: int = 3) -> dict:
    """The premise compositions of every candidate under the rule-based heuristic drone (no randomized teams): the
    team benefit and the individual cost a world can hold before any language-model episode."""
    res = {}
    for name in C.CANDIDATE_ORDER:
        cand = C.CANDIDATES[name]
        jobs = [(lab, s, (w, team, s)) for lab, w, s, team in C.premise_jobs(cand) if not lab.startswith("random")]
        with ProcessPoolExecutor(workers) as ex:
            out = list(ex.map(_calib_one, [j[2] for j in jobs]))
        by = {(lab, s): r for (lab, s, _), r in zip(jobs, out)}
        a = [by[("coop", s)]["score"] - by[("selfish", s)]["score"] for s in C.PREMISE_SEEDS]
        b, rd = [], []
        for s in C.PREMISE_SEEDS:
            d = []
            for lab in ("mixedA", "mixedB"):
                r = by[(lab, s)]
                cc = [x for x, g in zip(r["credit"], r["genomes"]) if tuple(g) == C.ALL_ON]
                de = [x for x, g in zip(r["credit"], r["genomes"]) if tuple(g) != C.ALL_ON]
                d.append(np.mean(de) - np.mean(cc))
            b.append(float(np.mean(d)))
            cr, j = by[("rare_defector", s)]["credit"], s % 8
            rd.append(cr[j] - np.mean([x for i, x in enumerate(cr) if i != j]))
        res[name] = {"world": cand.world, "coop_score": float(np.mean([by[("coop", s)]["score"] for s in C.PREMISE_SEEDS])),
                     "selfish_score": float(np.mean([by[("selfish", s)]["score"] for s in C.PREMISE_SEEDS])),
                     "a": one_sided_t(a), "b": one_sided_t(b), "rare_defector": one_sided_t(rd),
                     "post_ticks_coop": float(np.mean([by[("coop", s)]["post_ticks"] for s in C.PREMISE_SEEDS])),
                     "trapped_rescued_coop": float(np.mean([by[("coop", s)]["trapped_rescued"] for s in C.PREMISE_SEEDS])),
                     "trapped_rescued_selfish": float(np.mean([by[("selfish", s)]["trapped_rescued"]
                                                               for s in C.PREMISE_SEEDS]))}
        print(name, json.dumps({k: (round(v["mean"], 3), round(v["p"], 4)) if isinstance(v, dict) else v
                                for k, v in res[name].items()}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration.json").write_text(json.dumps(res, indent=1))
    return res


# ----------------------------------------------------------------------------- dry run and projection
DRY_SEEDS = (1000, 1001)


def dry():
    from nc_span_run import dry_policy
    res = {}
    for name in C.CANDIDATE_ORDER:
        cand = C.CANDIDATES[name]
        c, x = C.cooperator(cand), C.defector(cand)
        S = C.mixed_slots(0)
        teams = {"coop": [c] * 8, "selfish": [x] * 8, "mixed": [c if i in S else x for i in range(8)]}
        for m in (cand.world, cand.unseen):
            for comp, t in list(teams.items()) + [("coordinator", None)]:
                calls = chars = 0
                for s in DRY_SEEDS:
                    rows = []
                    e = DecisionEngine(None, "dry", policy=dry_policy(rows), base_seed=s)
                    (C.make_coordinator(m, e, s) if t is None else C.make(m, t, e, s)).run()
                    calls += len(rows)
                    chars += sum(r[1] for r in rows)
                res[f"{m}|{comp}"] = {"calls": calls / len(DRY_SEEDS), "chars": chars / len(DRY_SEEDS)}
                print(m, comp, res[f"{m}|{comp}"], flush=True)
    rows = []
    for s in DRY_SEEDS:
        from natureswarm.rescueenv import levels as L
        L.make("rescue-clustered", [L.ALL_ON] * 8, DecisionEngine(None, "dry", policy=dry_policy(rows), base_seed=s),
               s).run()
    res["rescue-clustered|coop"] = {"calls": len(rows) / len(DRY_SEEDS), "chars": sum(r[1] for r in rows) / len(DRY_SEEDS)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dry_run.json").write_text(json.dumps(res, indent=1))
    return res


STORED_MOSAIC = ["experiments/nc/design_dev/rescue/gemini-2.5-flash-lite/rescue-clustered/roost-v1/s*.json",
                 "experiments/nc/design_confirm/rescue/gemini-2.5-flash-lite/rescue-clustered/roost-v1/s*.json",
                 "experiments/nc/evo_regimes/episodes/gemini-2.5-flash-lite/R0/mosaic-11101-net-f0/s2*.json"]
INPUT_SHARE = 0.75      # share of a stored Mosaic episode's list price that is input tokens (Gemini 2.5 Flash-Lite)


def stored_mosaic_cost() -> float:
    import glob
    fs = [f for pat in STORED_MOSAIC for f in glob.glob(str(ROOT / pat)) if not f.endswith(".logs.jsonl")]
    return float(np.mean([json.loads(Path(f).read_text())["llm"]["cost_usd"] for f in fs]))


def episode_cost(mission: str, comp: str, dryres: dict) -> float:
    """Projected list price of one episode: the stored hand-made Mosaic episodes on rescue-clustered, scaled by the dry
    run's prompt characters (input share) and calls (output share) relative to rescue-clustered."""
    base = dryres["rescue-clustered|coop"]
    r = dryres[f"{mission}|{comp}"]
    return stored_mosaic_cost() * (INPUT_SHARE * r["chars"] / base["chars"] + (1 - INPUT_SHARE) * r["calls"] / base["calls"])


def projection(dryres: dict = None, reps: int = C.MAX_REPLICATES, cand_name: str = None) -> dict:
    """Projected API spend per stage ('mean'; 'high' = 1.5 x mean), with no cache hit counted. Evolution, held-out
    and anchors are projected for one candidate (the chosen one, or the most expensive one before the premise)."""
    dryres = dryres or json.loads((OUT / "dry_run.json").read_text())
    stages = {}
    for name in C.CANDIDATE_ORDER:
        cand = C.CANDIDATES[name]
        w = cand.world
        stages[f"premise {name}"] = len(C.PREMISE_SEEDS) * (episode_cost(w, "coop", dryres) + episode_cost(w, "selfish", dryres)
                                                            + 6 * episode_cost(w, "mixed", dryres))
    names = [cand_name] if cand_name else C.CANDIDATE_ORDER
    worst = {}
    for name in names:
        cand = C.CANDIDATES[name]
        mix = episode_cost(cand.world, "mixed", dryres)
        mix_u = episode_cost(cand.unseen, "mixed", dryres)
        n_evo = 4 * reps * C.GENERATIONS * 8 - 2 * reps * 8                # generation 0 shared by I, G and R
        st = {"evolution": n_evo * mix, "held-out": 4 * reps * (16 * mix + 8 * mix_u),
              "anchors": sum(16 * episode_cost(cand.world, comp, dryres) + 8 * episode_cost(cand.unseen, comp, dryres)
                             for comp in ("coop", "selfish", "coordinator"))}
        if not worst or sum(st.values()) > sum(worst.values()):
            worst = st
    stages.update(worst)
    return {"per_episode": {k: episode_cost(k.split("|")[0], k.split("|")[1], dryres) for k in dryres
                            if not k.startswith("rescue-clustered")},
            "stored_mosaic_cost": stored_mosaic_cost(), "replicates": reps, "candidate": cand_name,
            "stages": {k: {"mean": v, "high": 1.5 * v} for k, v in stages.items()}}


def replicates_rule(cand_name: str) -> dict:
    """The registered budget rule for the number of runs per regime (prereg section 9): the largest N in 8, 7, 6 for
    which the ledger total plus the 'high' projection of evolution, held-out and anchors is at most US$57; if even 6
    does not fit, 6 runs with one training-world seed per team in the held-out test; then 5 runs."""
    led = ledger_total()
    for n in (8, 7, 6):
        st = projection(reps=n, cand_name=cand_name)["stages"]
        need = led + st["evolution"]["high"] + st["held-out"]["high"] + st["anchors"]["high"]
        if need <= BUDGET_RULE:
            return {"replicates": n, "seeds_per_team": 2, "need": need, "ledger": led}
    st = projection(reps=6, cand_name=cand_name)["stages"]
    need = led + st["evolution"]["high"] + st["held-out"]["high"] * 16 / 24 + st["anchors"]["high"]
    if need <= BUDGET_RULE:
        return {"replicates": 6, "seeds_per_team": 1, "need": need, "ledger": led}
    return {"replicates": 5, "seeds_per_team": 1, "need": need, "ledger": led}


# ----------------------------------------------------------------------------- main
def reps_arg(s: str) -> list:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "dry", "project", "premise", "check", "replicates", "evolve",
                                    "heldout", "anchors", "status"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--candidate", default="relay")
    ap.add_argument("--regimes", default="I,G,K,R")
    ap.add_argument("--reps", default="0-7")
    ap.add_argument("--seeds-per-team", type=int, default=2)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-spend", type=float, default=CEILING)
    a = ap.parse_args()
    if a.cmd == "calibrate":
        calibrate()
        return
    if a.cmd == "dry":
        dry()
        return
    if a.cmd == "project":
        print(json.dumps(projection(), indent=1))
        return
    if a.cmd == "status":
        print(f"ledger total API spend: ${ledger_total():.3f}; disk free {free_gb():.1f} GB")
        for p in sorted((OUT / "evolve").glob("*/*/*/rep*.json")) if (OUT / "evolve").exists() else []:
            h = json.loads(p.read_text())["history"]
            print(p.relative_to(OUT), len(h), "generations; coop", [round(x["mean_cooperation"], 3) for x in h])
        return
    if a.cmd == "check":
        name, res = chosen_candidate(a.model)
        for k, v in res.items():
            if v.get("complete"):
                print(k, "passed" if v["passed"] else "failed", v["criteria"],
                      "a", {x: round(y, 4) for x, y in v["a"].items()}, "b", {x: round(y, 4) for x, y in v["b"].items()},
                      "contextual own/teammates", round(v["contextual"]["own"][0], 3),
                      round(v["contextual"]["teammates"][0], 3),
                      "rare defector", round(v["rare"]["rare_defector"]["mean"], 3))
        print("chosen:", name)
        return
    if a.cmd == "replicates":
        print(json.dumps(replicates_rule(a.candidate)))
        return
    cand = C.CANDIDATES[a.candidate]
    client = make_client(a.concurrency)
    proc = f"{a.cmd}-{a.candidate}-{os.getpid()}"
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
        elif a.cmd in ("heldout", "anchors"):
            futs = []
            if a.cmd == "heldout":
                for r in a.regimes.split(","):
                    for k in reps_arg(a.reps):
                        teams = final_population(a.model, cand.name, r, k)
                        if teams is None:
                            print("no final population", r, k, flush=True)
                            continue
                        for m, s, t in heldout_cells(teams, cand, a.seeds_per_team):
                            futs.append(run.submit(m, t, s, f"heldout/{cand.name}/{r}/rep{k}"))
            else:
                futs = [run.submit(m, t, s, f"anchor/{cand.name}/{lab}", coordinator=t is None)
                        for lab, m, s, t in anchor_cells(cand)]
            fails = 0
            for f in futs:
                try:
                    f.result()
                except Exception as e:  # noqa: BLE001
                    fails += 1
                    print("FAILED", type(e).__name__, str(e)[:300], flush=True)
            print(f"{a.cmd} done; {len(futs)} episodes, failures {fails}", flush=True)
    finally:
        run.close()
        print(f"process spend ${run.spent:.3f}; ledger total ${ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
