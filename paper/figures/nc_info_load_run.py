#!/usr/bin/env python3
"""Information load and a capable centre under stress (pre-registered in registrations/prereg_info_load.md).

Study D (information load in teams of cheap models): Mosaic with contact relay (records pass only between drones in
direct radio range, one hop per tick; rescueenv/evo_regimes.py gene mos_relay = contact) in the span-of-control worlds
(rescueenv/span.py: simple and complex, 8 to 128 drones in N / 8 districts, the base station network reaching every
drone), identical to the span study's Mosaic (roost-v1, network relay) in every other respect, with the span study's
three cheap models, seeds 0-2 and engine settings. The comparator is the stored span study (experiments/nc/span).

The episodes run through the span runner's own code path (scripts/nc_span_run.py episode(), SpanEngine,
engine_settings); main() points its output directory at experiments/nc/info_load/span and its world module at
SpanWorlds, which builds the Mosaic designs of this study with the evolution study's span Mosaic class
(rescueenv/evo_regimes.py span_classes(D).Mosaic, the _Mosaic mixin on the span study's roost) and passes every other
design to rescueenv/span.py unchanged. With relay = network this path is the span study's roost-v1 (tests replay stored
episodes from the call cache); with relay = contact it is the evolution study's mosaic-11101-con-f0.

Study E (a capable centre under stress): the coordinator (design hierarchy) with Gemini 4 Argon under the strong-checks
settings (scripts/nc_strong_checks_run.py: STRONG, its default reasoning, temperature 0.7, the per-call seed rule, a
reply budget of 2,000 + 40 tokens per agent, which is never below the span rule) in
  E1  NatureEnv nest-k7-liars and nest-k7-static, seeds 0-5 (natureenv/run.py episode(), unchanged)
  E2  RescueEnv rescue-basefail and rescue-clustered, 8 drones, seeds 0-4 (rescueenv/run.py episode(), unchanged)
  E3  the realistic-constraint layer (scripts/nc_realistic_run.py episode(), unchanged; bound in main() to this study's
      directory, to Argon's registered call speed and to the reply budget) on rt-clustered-32/64 and rt-wildfire-32/64,
      idealized and realistic, seeds 0-2.
The registered runners and worlds stay byte-identical (tests/test_info_load.py checks their hashes); this module points
their output directories, world module, conditions and engine settings at this study only inside main().

Episodes: experiments/nc/info_load/span/rescue/<model>/<world>-<N>/<design>/s<seed>.json (study D; the layout of
experiments/nc/span) and experiments/nc/info_load/stress/{e1,e2,e3}/... (study E, the layouts of the reused runners;
each E episode has a sidecar <episode>.calls.json with one row per call). Spend ledger:
experiments/nc/info_load/spend.jsonl (one row per episode run and one per process).

  python3 scripts/nc_info_load_run.py dry               # study D: rule-based dry run of the contact cells (no calls)
  python3 scripts/nc_info_load_run.py speed             # study E3: Argon's call speed by the registered rule
  python3 scripts/nc_info_load_run.py project           # cost projections and the budget rule
  python3 scripts/nc_info_load_run.py d --models gemini-2.5-flash-lite --cap 8 --parallel 30
  python3 scripts/nc_info_load_run.py e --parts e1,e2 --cap 6
  python3 scripts/nc_info_load_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import dataclasses
import datetime as dt
import glob
import json
import os
import random
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_realistic_run as RR  # noqa: E402
import nc_span_run as SR  # noqa: E402
import nc_strong_checks_run as SC  # noqa: E402
from natureswarm.rescueenv import evo_regimes as E  # noqa: E402
from natureswarm.rescueenv import span as RS  # noqa: E402
from natureswarm.rescueenv.orgs import RescueOrg  # noqa: E402

OUT = ROOT / "experiments/nc/info_load"
D_OUT = OUT / "span"
E_OUT = OUT / "stress"
LEDGER = OUT / "spend.jsonl"
HARD_CAP = 40.0                       # US$ of API spend, both studies together
CEILING = 38.0                        # a later stage starts only if ledger + 1.25 x its projection stays at or below

# ----------------------------------------------------------------------------- study D
CHEAP = list(SR.MODELS)               # Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B
WORLDS = list(SR.RESCUE_WORLDS)       # simple, complex
SIZES = list(RS.SIZES)                # 8, 16, 32, 64, 128
SEEDS = list(SR.SEEDS)                # 0, 1, 2


def genome(relay: str) -> dict:
    """The evolution study's named Mosaic genome (= roost-v1) with the relay gene set."""
    return dict(E.NAMED["mosaic"], mos_relay=relay)


CONTACT = E.key(genome("contact"))    # mosaic-11101-con-f0: the design this study runs
NETWORK = E.key(genome("network"))    # mosaic-11101-net-f0 = E.NAMED_KEY["mosaic"] (roost-v1); replay tests only
RELAY_OF = {CONTACT: "contact", NETWORK: "network"}
SPAN_MOSAIC = "roost-v1"              # the span study's Mosaic (network relay), the comparator
RESERVE_D = {8: 0.05, 16: 0.08, 32: 0.15, 64: 0.35, 128: 1.00}   # US$ held per episode in flight (above projections)


def mosaic_spec(relay: str) -> E.MosaicSpec:
    """The MosaicSpec of the genome (the construction of rescueenv/evo_regimes.py org_and_spec)."""
    r = E.relevant(genome(relay))
    return E.MosaicSpec(coverage=r["mos_coverage"], status=r["mos_status"], verify=r["mos_verify"],
                        pairing=r["mos_pairing"], majority=r["mos_majority"], relay=r["mos_relay"], fade=r["mos_fade"])


def make_mosaic(world: str, n: int, relay: str, engine, seed: int):
    """Mosaic in a span world: the span study's configuration (base_reach, coord_floor = 2000) and the evolution study's
    span Mosaic class (the _Mosaic mixin on the span study's roost class); only the relay gene differs between the two
    relays."""
    cfg = RS.span_config(world, n)
    S = E.span_classes(cfg.districts)
    return S.Mosaic(cfg, RescueOrg(E.key(genome(relay)), "roost"), engine, seed, mosaic_spec(relay))


class SpanWorlds:
    """Stands in for rescueenv.span inside scripts/nc_span_run.py episode() (bound by bind_d(), never at import): the
    Mosaic designs of this study are built by make_mosaic; every other design and every other name is rescueenv.span's."""

    def __getattr__(self, name):
        return getattr(RS, name)

    @staticmethod
    def make(world, n, design, engine, seed, base_reach=True, coord_floor=2000):
        if design in RELAY_OF:
            if not base_reach or coord_floor != 2000:
                raise ValueError("this study's Mosaic runs only in the span study's configuration")
            return make_mosaic(world, n, RELAY_OF[design], engine, seed)
        return RS.make(world, n, design, engine, seed, base_reach, coord_floor)


def bind_d(out: Path = None):
    """Point the span runner at this study (output directory and world module)."""
    SR.OUT = out or D_OUT
    SR.RS = SpanWorlds()


def d_jobs(models=None, worlds=None, sizes=None, seeds=None, design=CONTACT) -> list:
    return [("rescue", w, n, design, m, s) for m in (models or CHEAP) for w in (worlds or WORLDS)
            for n in (sizes or SIZES) for s in (seeds if seeds is not None else SEEDS)]


def d_step_jobs(step: int) -> list:
    """The study-D grid after reduction step `step` of the budget rule (0 = the full core grid): step 1, Gemini 3.1
    Flash-Lite at 128 drones on seeds 0-1 only; step 2, Gemini 3.1 Flash-Lite without 128 drones; step 3, as step 2 and
    Gemini 2.5 Flash-Lite at 128 drones on seeds 0-1 only."""
    out = []
    for j in d_jobs():
        _, w, n, d, m, s = j
        g31, g25 = m == "gemini-3.1-flash-lite", m == "gemini-2.5-flash-lite"
        if step >= 1 and g31 and n == 128 and s > 1:
            continue
        if step >= 2 and g31 and n == 128:
            continue
        if step >= 3 and g25 and n == 128 and s > 1:
            continue
        out.append(j)
    return out


def stored_span(world, n, design, seed, model):
    return SC.stored_span(world, n, design, seed, model)


# ----------------------------------------------------------------------------- study E
ARGON = SC.STRONG                     # or/google/gemini-4-argon (check A of the strong checks)
ARGON_PRICE = SC.STRONG_PRICE         # US$2 / US$10 per million input / output tokens (reasoning billed as output)
ARGON_THINKING = SC.STRONG_THINKING   # None: the model's default reasoning (rescueenv/run.py thinking_for)
COORD_FLOOR = 2000                    # the span study's coordinator floor (amendment A1), as in check A
E1_MISSIONS = ("nest-k7-liars", "nest-k7-static")
E1_SEEDS = tuple(range(6))
E2_MISSIONS = ("rescue-basefail", "rescue-clustered")
E2_SEEDS = tuple(range(5))
E3_MISSIONS = ("rt-clustered-32", "rt-clustered-64", "rt-wildfire-32", "rt-wildfire-64")
E3_CONDS = ("ideal", "realistic")
E3_SEEDS = (0, 1, 2)
DESIGN = "hierarchy"
SPEED_LOG = ROOT / "experiments/nc/strong_checks/span_calls.jsonl"   # check A's call log (655 uncached Argon calls)
PREFILL_COMMON = 18300.0             # the registered prefill rate of every model whose prefill could not be measured
ARGON_SPEED = (2.78, 18300.0, 86.0)  # (overhead s, prefill tokens/s, decode tokens/s), by argon_speed() (registered)
RESERVE_E = {"e1": 0.30, "e2": 0.40, "e3": 1.20}                  # US$ held per episode in flight


def budget(n_agents: int) -> int:
    """Argon's reply budget per call: 2,000 + 40 tokens per agent of the team. It is at least the span study's rule for
    the coordinator (the larger of 700, 600, 40 per idle drone ordered and 2,000 + 40 per idle drone ordered) and the
    other missions' coordinator rules (RescueEnv: the larger of 700, 600 and 40 per idle drone; NatureEnv: 600)."""
    return COORD_FLOOR + 40 * n_agents


def argon_speed(path: Path = SPEED_LOG) -> dict:
    """The registered rule (registrations/prereg_info_load.md, section 3.4), the median regression of
    registrations/prereg_realistic.md: over the uncached Argon calls, latency (s) on prompt tokens and output tokens
    (visible and reasoning); overhead = intercept, decode = 1 / output coefficient; prefill = 1 / prompt coefficient
    when that coefficient is positive and its 95% interval excludes 0, otherwise the common 18,300 tokens/s (as for the
    models whose prefill could not be measured), with overhead and decode refitted on latency - prompt / 18,300."""
    import numpy as np
    import statsmodels.api as sm
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r["model"] == ARGON and not r["cached"]]
    p = np.array([r["prompt_tokens"] for r in rows], float)
    o = np.array([r["output_tokens"] + r["reasoning_tokens"] for r in rows], float)
    lat = np.array([r["latency_s"] for r in rows], float)
    f = sm.QuantReg(lat, sm.add_constant(np.column_stack([p, o]))).fit(q=0.5)
    lo, hi = f.conf_int(0.05)[1]
    if f.params[1] > 0 and lo > 0:
        res = {"overhead": float(f.params[0]), "prefill": float(1.0 / f.params[1]), "decode": float(1.0 / f.params[2]),
               "prefill_measured": True}
    else:
        g = sm.QuantReg(lat - p / PREFILL_COMMON, sm.add_constant(o)).fit(q=0.5)
        res = {"overhead": float(g.params[0]), "prefill": PREFILL_COMMON, "decode": float(1.0 / g.params[1]),
               "prefill_measured": False}
    res.update(calls=len(rows), prompt_coef=float(f.params[1]), prompt_ci=(float(lo), float(hi)),
               prompt_range=(float(p.min()), float(p.max())), output_range=(float(o.min()), float(o.max())))
    return res


def e_path(job) -> Path:
    part = job[0]
    if part in ("e1", "e2"):
        _, mission, seed = job
        return E_OUT / part / ARGON.replace("/", "_") / mission / DESIGN / f"s{seed}.json"
    _, cond, mission, seed = job
    return E_OUT / "e3" / cond / ARGON.replace("/", "_") / mission / DESIGN / f"s{seed}.json"


def e_jobs(parts=("e1", "e2", "e3"), e3_missions=E3_MISSIONS) -> list:
    out = []
    if "e1" in parts:
        out += [("e1", m, s) for m in E1_MISSIONS for s in E1_SEEDS]
    if "e2" in parts:
        out += [("e2", m, s) for m in E2_MISSIONS for s in E2_SEEDS]
    if "e3" in parts:
        out += [("e3", c, m, s) for c in E3_CONDS for m in e3_missions for s in E3_SEEDS]
    return out


def e3_conditions() -> dict:
    """The realistic layer's conditions with Argon's registered call speed (the idealized condition has no latency)."""
    from natureswarm.natureenv.realtime import IDEAL, REALISTIC
    return {"ideal": IDEAL, "realistic": dataclasses.replace(REALISTIC, speed=ARGON_SPEED)}


_RR_SETTINGS = RR.engine_settings


def e3_settings(mission: str, model: str) -> dict:
    """The realistic runner's engine settings with Argon's reply budget."""
    from natureswarm.rescueenv import realtime as rrt
    st = dict(_RR_SETTINGS(mission, model))
    st["max_output_tokens"] = budget(rrt.MISSIONS[mission].n_drones)
    return st


def bind_e3(out: Path = None):
    """Point the realistic runner at this study: output directory, Argon's call speed, the reply budget."""
    RR.OUT = out or (E_OUT / "e3")
    RR.CONDITIONS = e3_conditions()
    RR.engine_settings = e3_settings


class Calls:
    """Per-episode client wrapper: one row per call [prompt tokens, output tokens, reasoning tokens, finish reason,
    cached, latency s, cost, reply budget], and the API spend of uncached calls. It changes nothing about the call."""

    def __init__(self, client):
        self.client, self.stats = client, client.stats
        self.rows, self.api_cost, self.api_calls, self.cached = [], 0.0, 0, 0
        self._lock = threading.Lock()

    def generate(self, model, user, system=None, **kw):
        r = self.client.generate(model, user, system, **kw)
        with self._lock:
            self.rows.append([int(r.prompt_tokens), int(r.output_tokens), int(r.thought_tokens),
                              str(r.finish_reason or ""), int(bool(r.cached)), round(float(r.latency_s), 3),
                              round(float(r.cost_usd), 6), int(kw.get("max_output_tokens", 0))])
            if r.cached:
                self.cached += 1
            else:
                self.api_calls += 1
                self.api_cost += float(r.cost_usd)
        return r


def e_episode(job, client) -> dict:
    """One study-E episode through the registered runner of its mission (E3 needs bind_e3())."""
    p = e_path(job)
    if p.exists():
        return json.loads(p.read_text())
    calls = Calls(client)
    part = job[0]
    if part == "e1":
        from natureswarm.natureenv.run import episode as ne_episode
        rec = ne_episode(job[1], DESIGN, ARGON, job[2], E_OUT / "e1", calls, max_output_tokens=budget(10),
                         thinking="auto")
    elif part == "e2":
        from natureswarm.rescueenv.missions import ALL_MISSIONS
        from natureswarm.rescueenv.run import episode as re_episode
        rec = re_episode(job[1], DESIGN, ARGON, job[2], E_OUT / "e2", calls,
                         max_output_tokens=budget(ALL_MISSIONS[job[1]].n_drones))
    else:
        assert RR.OUT == E_OUT / "e3" and RR.engine_settings is e3_settings, "bind_e3() first"
        rec = RR.episode(job[1], ARGON, job[2], DESIGN, job[3], calls)
    side = {"rows": calls.rows, "api_cost_usd": round(calls.api_cost, 6), "api_calls": calls.api_calls,
            "cached": calls.cached,
            "columns": ["prompt", "output", "reasoning", "finish", "cached", "latency_s", "cost_usd", "max_tokens"]}
    p.with_suffix(".calls.json").write_text(json.dumps(side))
    rec["_side"] = side
    return rec


# ----------------------------------------------------------------------------- ledger
_lock = threading.Lock()


class SpendCap(RuntimeError):
    pass


def ledger_rows(path: Path = None) -> list:
    path = path or LEDGER
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def ledger_total(study: str = None) -> float:
    """API spend (US$) recorded in the ledger's episode rows (optionally of one study: D or E)."""
    return sum(float(r.get("api_usd", 0.0)) for r in ledger_rows()
               if r.get("row") == "episode" and (study is None or r.get("study") == study))


def ledger_write(row: dict):
    with _lock:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with open(LEDGER, "a") as fh:
            fh.write(json.dumps(dict(row, t=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))) + "\n")


def list_cost(model: str, prompt_tokens: float, output_tokens: float) -> float:
    return SC.list_cost(model, prompt_tokens, output_tokens)


def make_client(concurrency: int = 160):
    from natureswarm.llm import LLMClient
    return LLMClient(max_concurrency=concurrency, timeout_s=600, max_retries=30)


# ----------------------------------------------------------------------------- running
def _pool_run(jobs, one, parallel: int, tag: str) -> int:
    fails = 0
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {ex.submit(one, j): j for j in jobs}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as e:  # noqa: BLE001 - report and continue
                fails += 1
                print(f"[{tag}] FAILED", futs[f], type(e).__name__, str(e)[:300], flush=True)
                if not isinstance(e, SpendCap):
                    traceback.print_exc()
    return fails


def _process_row(study, proc, client, ran, fails):
    snap = client.stats.snapshot()["total"] if client is not None else {}
    ledger_write({"row": "process", "study": study, "proc": proc, "episodes_run": ran, "failed": fails,
                  "client_api_usd": round(float(snap.get("api_cost_usd", 0.0)), 6),
                  "client_calls": snap.get("calls", 0), "client_cache_hits": snap.get("cache_hits", 0),
                  "client_prompt_tokens": snap.get("prompt_tokens", 0),
                  "client_output_tokens": snap.get("output_tokens", 0),
                  "client_reasoning_tokens": snap.get("thought_tokens", 0)})


def run_d(jobs: list, client, cap: float, parallel: int = 30, proc: str = "d"):
    """Study-D episodes through scripts/nc_span_run.py episode() (bind_d() first). Stops starting episodes when the
    ledger total plus this process's reserves in flight plus the new episode's reserve would exceed `cap`."""
    assert SR.OUT != ROOT / "experiments/nc/span" and isinstance(SR.RS, SpanWorlds), "bind_d() first"
    st = {"reserved": 0.0, "ran": 0}
    lk = threading.Lock()

    def one(j):
        if SR.done(j):
            return json.loads(SR.path(j).read_text())
        hold = RESERVE_D[j[2]]
        with lk:
            if ledger_total() + st["reserved"] + hold > min(cap, HARD_CAP):
                raise SpendCap(f"cap ${cap:.2f}: ${ledger_total():.3f} spent, ${st['reserved']:.2f} held")
            st["reserved"] += hold
        try:
            rec = SR.episode(j, client)
        finally:
            with lk:
                st["reserved"] -= hold
        api = (rec.get("api") or {}).get("cost_usd", 0.0)
        C = rec.get("calls") or []
        lst = list_cost(j[4], sum(c[3] for c in C), sum(c[4] for c in C))
        with lk:
            st["ran"] += 1
        ledger_write({"row": "episode", "study": "D", "proc": proc, "model": j[4], "world": j[1], "n": j[2],
                      "design": j[3], "seed": j[5], "api_usd": round(api, 6), "list_usd": round(lst, 6),
                      "calls": len(C), "prompt_tokens": sum(c[3] for c in C), "output_tokens": sum(c[4] for c in C),
                      "truncated": sum(1 for c in C if c[5] in ("MAX_TOKENS", "length")), "wall_s": rec.get("wall_s"),
                      "score": rec["result"]["score"]})
        print(f"[D {proc}] {j[4]} {j[1]}-{j[2]} s{j[5]} score={rec['result']['score']:.3f} calls={len(C)} "
              f"api=${api:.3f} list=${lst:.3f} wall={rec.get('wall_s')}s ledger=${ledger_total():.3f}", flush=True)
        return rec

    jobs = sorted(jobs, key=lambda j: (-j[2], j[4], j[1], j[5]))         # the largest teams first
    fails = _pool_run(jobs, one, parallel, f"D {proc}")
    _process_row("D", proc, client, st["ran"], fails)
    return st, fails


def run_e(jobs: list, client, cap: float, parallel: int = 12, proc: str = "e"):
    st = {"reserved": 0.0, "ran": 0}
    lk = threading.Lock()

    def one(j):
        if e_path(j).exists():
            return json.loads(e_path(j).read_text())
        hold = RESERVE_E[j[0]]
        with lk:
            if ledger_total() + st["reserved"] + hold > min(cap, HARD_CAP):
                raise SpendCap(f"cap ${cap:.2f}: ${ledger_total():.3f} spent, ${st['reserved']:.2f} held")
            st["reserved"] += hold
        try:
            rec = e_episode(j, client)
        finally:
            with lk:
                st["reserved"] -= hold
        side = rec.get("_side", {})
        rows = side.get("rows", [])
        api = side.get("api_cost_usd", 0.0)
        lst = list_cost(ARGON, sum(r[0] for r in rows), sum(r[1] + r[2] for r in rows))
        with lk:
            st["ran"] += 1
        ledger_write({"row": "episode", "study": "E", "part": j[0], "proc": proc, "model": ARGON, "job": list(j),
                      "api_usd": round(api, 6), "list_usd": round(lst, 6), "calls": len(rows),
                      "prompt_tokens": sum(r[0] for r in rows), "output_tokens": sum(r[1] for r in rows),
                      "reasoning_tokens": sum(r[2] for r in rows),
                      "truncated": sum(1 for r in rows if r[3] in ("MAX_TOKENS", "length")),
                      "wall_s": rec.get("wall_s"), "score": rec["result"]["score"]})
        print(f"[E {proc}] {j} score={rec['result']['score']:.3f} calls={len(rows)} api=${api:.3f} "
              f"wall={rec.get('wall_s')}s ledger=${ledger_total():.3f}", flush=True)
        return rec

    jobs = sorted(jobs, key=lambda j: (j[0] != "e3", j))
    fails = _pool_run(jobs, one, parallel, f"E {proc}")
    _process_row("E", proc, client, st["ran"], fails)
    return st, fails


# ----------------------------------------------------------------------------- dry run and projections
DRY = OUT / "dry_run.json"


def dry(path: Path = DRY, sizes=None, worlds=None) -> dict:
    """Study D, before registration: the span runner's rule-based dry run (random choices; no model call) of the
    contact cells on seed 0, as experiments/nc/span/dry_run.json holds it for the span study's designs."""
    bind_d()
    res = json.loads(path.read_text()) if path.exists() else {}
    for w in (worlds or WORLDS):
        for n in (sizes or SIZES):
            k = f"rescue|{w}|{n}|{CONTACT}"
            if k in res:
                continue
            rows = []
            t0 = time.time()
            SR.episode(("rescue", w, n, CONTACT, "dry", 0), None, policy=SR.dry_policy(rows))
            res[k] = {"calls": len(rows), "chars": sum(r[1] for r in rows), "wall_s": round(time.time() - t0, 1)}
            print(k, res[k], flush=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res, indent=1))
    return res


def d_projection(dry_res: dict = None) -> dict:
    """List-price projection of every study-D cell (world, N, model, seed) from the stored span-study roost-v1 episode of
    the same cell: its calls times the dry run's ratio of contact to network calls, its prompt tokens per call times the
    dry run's ratio of prompt characters per call, its output tokens per call unchanged ('mean'); 'high' = the larger
    of the stored network episode's cost and 1.5 x 'mean'."""
    dry_res = dry_res if dry_res is not None else json.loads(DRY.read_text())
    span_dry = json.loads((ROOT / "experiments/nc/span/dry_run.json").read_text())
    out = {}
    for w in WORLDS:
        for n in SIZES:
            c, nw = dry_res[f"rescue|{w}|{n}|{CONTACT}"], span_dry[f"rescue|{w}|{n}|{SPAN_MOSAIC}"]
            r_calls = c["calls"] / nw["calls"]
            r_tok = (c["chars"] / c["calls"]) / (nw["chars"] / nw["calls"])
            for m in CHEAP:
                for s in SEEDS:
                    rec = stored_span(w, n, SPAN_MOSAIC, s, m)
                    C = rec["calls"]
                    calls = len(C) * r_calls
                    pin = sum(x[3] for x in C) / len(C) * r_tok * calls
                    pout = sum(x[4] for x in C) / len(C) * calls
                    mean = list_cost(m, pin, pout)
                    net = list_cost(m, sum(x[3] for x in C), sum(x[4] for x in C))
                    out[(w, n, m, s)] = {"calls": calls, "prompt_per_call": pin / calls, "mean": mean,
                                         "high": max(net, 1.5 * mean), "network": net, "r_calls": r_calls,
                                         "r_tok": r_tok}
    return out


def d_plan(proj: dict) -> list:
    rows = []
    for step in range(4):
        ks = [(j[1], j[2], j[4], j[5]) for j in d_step_jobs(step)]
        rows.append({"step": step, "episodes": len(ks), "mean": sum(proj[k]["mean"] for k in ks),
                     "high": sum(proj[k]["high"] for k in ks)})
    return rows


def e_projection() -> dict:
    """List-price projection of study E per episode: the stored cheap coordinators' calls and prompt tokens per call of
    the same mission and seeds (mean over the cheap models stored), prompt tokens times check A's calibrated ratio
    (1.011), and check A's mean output tokens (visible and reasoning) per call at the nearest team size ('mean';
    'high' = 2 x 'mean')."""
    def out_per_call(n):
        fs = [f for f in glob.glob(str(ROOT / f"experiments/nc/strong_checks/span/rescue/{ARGON.replace('/', '_')}/"
                                            f"*-{n}/hierarchy/s*.json")) if not f.endswith("jsonl")]
        o = [c[4] for f in fs for c in json.loads(Path(f).read_text())["calls"]]
        return sum(o) / len(o)
    o8, o32, o64 = out_per_call(8), out_per_call(32), out_per_call(64)
    res = {}

    def stored(paths):
        recs = [json.loads(Path(p).read_text()) for p in paths if Path(p).exists()]
        calls = sum(r["llm"]["calls"] for r in recs) / len(recs)
        ptok = sum(r["llm"]["prompt_tokens"] for r in recs) / sum(r["llm"]["calls"] for r in recs)
        return calls, ptok, len(recs)
    for m in E1_MISSIONS:
        paths = []
        for md in ("gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or_openai_gpt-oss-20b"):
            for s in E1_SEEDS:
                for root in ("targeted", "main"):
                    paths.append(ROOT / f"experiments/nc/{root}/{md}/{m}/hierarchy/s{s}.json")
        calls, ptok, k = stored(paths)
        mean = list_cost(ARGON, calls * ptok * 1.011, calls * o8)
        res[("e1", m)] = {"calls": calls, "prompt_per_call": ptok, "stored": k, "mean": mean, "high": 2 * mean,
                          "episodes": len(E1_SEEDS)}
    for m in E2_MISSIONS:
        paths = [ROOT / f"experiments/nc/rescue_robust/{md}/{m}/hierarchy/s{s}.json"
                 for md in ("gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or_openai_gpt-oss-20b") for s in E2_SEEDS]
        calls, ptok, k = stored(paths)
        mean = list_cost(ARGON, calls * ptok * 1.011, calls * o8)
        res[("e2", m)] = {"calls": calls, "prompt_per_call": ptok, "stored": k, "mean": mean, "high": 2 * mean,
                          "episodes": len(E2_SEEDS)}
    for c in E3_CONDS:
        for m in E3_MISSIONS:
            paths = [ROOT / f"experiments/nc/realistic/{c}/{md}/{m}/hierarchy/s{s}.json"
                     for md in ("gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or_openai_gpt-oss-20b")
                     for s in E3_SEEDS]
            calls, ptok, k = stored(paths)
            o = o32 if m.endswith("32") else o64
            mean = list_cost(ARGON, calls * ptok * 1.011, calls * o)
            res[("e3", c, m)] = {"calls": calls, "prompt_per_call": ptok, "stored": k, "mean": mean, "high": 2 * mean,
                                 "episodes": len(E3_SEEDS)}
    return res


def e_stage_totals(ep: dict) -> dict:
    tot = {}
    for k, v in ep.items():
        part = k[0] if k[0] != "e3" else ("e3-32" if k[2].endswith("32") else "e3-64")
        t = tot.setdefault(part, {"episodes": 0, "mean": 0.0, "high": 0.0})
        t["episodes"] += v["episodes"]
        t["mean"] += v["mean"] * v["episodes"]
        t["high"] += v["high"] * v["episodes"]
    return tot


def stage_allowed(stage_projection: float, committed_high: float = 0.0) -> bool:
    """Budget rule: a stage starts only if the ledger total, the 'high' projection of what earlier stages still have to
    run, and 1.25 x the stage's own projection stay at or below CEILING."""
    return ledger_total() + committed_high + 1.25 * stage_projection <= CEILING


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "speed", "project", "d", "e", "status"])
    ap.add_argument("--models", default="")
    ap.add_argument("--worlds", default="")
    ap.add_argument("--sizes", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--step", type=int, default=0, help="study-D budget-rule step")
    ap.add_argument("--parts", default="e1,e2")
    ap.add_argument("--e3-sizes", default="32,64")
    ap.add_argument("--parallel", type=int, default=30)
    ap.add_argument("--concurrency", type=int, default=160)
    ap.add_argument("--cap", type=float, default=HARD_CAP, help="this process stops starting episodes at this ledger "
                                                                "total (US$; never above the hard cap)")
    a = ap.parse_args()
    if a.cmd == "dry":
        dry(sizes=[int(x) for x in a.sizes.split(",")] if a.sizes else None,
            worlds=a.worlds.split(",") if a.worlds else None)
        return
    if a.cmd == "speed":
        print(json.dumps(argon_speed(), indent=1))
        return
    if a.cmd == "project":
        pd_ = d_projection()
        for w in WORLDS:
            for n in SIZES:
                for m in CHEAP:
                    v = [pd_[(w, n, m, s)] for s in SEEDS]
                    print(f"  D {w:7s} {n:4d} {m:24s} calls {sum(x['calls'] for x in v) / 3:7.0f} prompt/call "
                          f"{sum(x['prompt_per_call'] for x in v) / 3:6.0f} mean ${sum(x['mean'] for x in v) / 3:.3f} "
                          f"network ${sum(x['network'] for x in v) / 3:.3f} (r_calls {v[0]['r_calls']:.2f}, "
                          f"r_tok {v[0]['r_tok']:.2f})")
        for m in CHEAP:
            print(f"D {m}: mean ${sum(v['mean'] for k, v in pd_.items() if k[2] == m):.2f}, "
                  f"high ${sum(v['high'] for k, v in pd_.items() if k[2] == m):.2f}")
        for row in d_plan(pd_):
            print("D plan", json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}))
        ep = e_projection()
        for k, v in ep.items():
            print("  E", k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in v.items()})
        for k, v in e_stage_totals(ep).items():
            print("E stage", k, {x: (round(y, 2) if isinstance(y, float) else y) for x, y in v.items()})
        print(f"ledger: D ${ledger_total('D'):.3f}, E ${ledger_total('E'):.3f}, total ${ledger_total():.3f}")
        return
    if a.cmd == "status":
        print(f"ledger: D ${ledger_total('D'):.3f}, E ${ledger_total('E'):.3f}, total ${ledger_total():.3f}")
        bind_d()
        js = d_step_jobs(a.step)
        print(f"D: {sum(SR.done(j) for j in js)} of {len(js)} episodes done")
        ej = e_jobs()
        print(f"E: {sum(e_path(j).exists() for j in ej)} of {len(ej)} episodes done")
        return
    client = make_client(a.concurrency)
    if a.cmd == "d":
        bind_d()
        js = d_step_jobs(a.step)
        if a.models:
            js = [j for j in js if j[4] in a.models.split(",")]
        if a.worlds:
            js = [j for j in js if j[1] in a.worlds.split(",")]
        if a.sizes:
            js = [j for j in js if j[2] in [int(x) for x in a.sizes.split(",")]]
        if a.seeds:
            js = [j for j in js if j[5] in [int(x) for x in a.seeds.split(",")]]
        print(f"study D: {len(js)} episodes ({sum(1 for j in js if not SR.done(j))} to run); cap ${a.cap:.2f}; "
              f"ledger ${ledger_total():.3f}", flush=True)
        st, fails = run_d(js, client, a.cap, a.parallel, proc=f"d-{os.getpid()}")
        print(f"study D done: {st['ran']} run, {fails} failed; ledger ${ledger_total():.3f}", flush=True)
        return
    if a.cmd == "e":
        parts = a.parts.split(",")
        sizes = [int(x) for x in a.e3_sizes.split(",")]
        if "e3" in parts:
            bind_e3()
        js = e_jobs(parts, tuple(m for m in E3_MISSIONS if int(m.rsplit("-", 1)[1]) in sizes))
        if a.seeds:
            js = [j for j in js if j[-1] in [int(x) for x in a.seeds.split(",")]]
        random.Random(0).shuffle(js)
        print(f"study E: {len(js)} episodes ({sum(1 for j in js if not e_path(j).exists())} to run); cap ${a.cap:.2f}; "
              f"ledger ${ledger_total():.3f}", flush=True)
        st, fails = run_e(js, client, a.cap, a.parallel, proc=f"e-{os.getpid()}")
        print(f"study E done: {st['ran']} run, {fails} failed; ledger ${ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
