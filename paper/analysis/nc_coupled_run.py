#!/usr/bin/env python3
"""Coupled districts: where local rules should lose (pre-registered in registrations/prereg_coupled_worlds.md).

Worlds: the span-of-control worlds (rescueenv/span.py: simple and complex, 32 and 64 drones in N / 8 districts, the base
station network reaching every drone, coordinator reply-budget floor 2,000) with coupling c (rescueenv/coupled.py:
uneven demand; a fraction c of every donor district's victims moved into one hotspot district in four). c = 0.25, 0.5
and 0.75 run here; c = 0 is the stored span worlds (experiments/nc/span, experiments/nc/info_load/span,
experiments/nc/competent_centre/span, experiments/nc/strong_checks/span), which this runner's path reproduces exactly
from the call cache (tests/test_coupled.py). Seeds 0-2.

Arms (the job's design and model):
  cheap  the raw-report coordinator (hierarchy), the state-table coordinator (centre-table), threshold drones
         (threshold2-v2), Mosaic with neighbour-only relay (mosaic-11101-con-f0) and Mosaic with whole-network relay
         (roost-v1), each run by Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite and gpt-oss 20B with the span runner's
         engine settings (scripts/nc_span_run.py engine_settings)
  plan   the greedy planner (centre-greedy) and the district-bound planner (centre-greedy-district), no model
         (model 'planner'), at c = 0, 0.25, 0.5 and 0.75 (free)
  argon  the raw-report coordinator run by Gemini 4 Argon with the span runner's settings (as check A of
         scripts/nc_strong_checks_run.py), 64 drones, c = 0.75, if the budget rule allows
Episodes run through the span runner's own code path (scripts/nc_span_run.py episode(), SpanEngine, CallRec); bind()
points its output directory at experiments/nc/coupled/episodes and its world module at CoupledWorlds (world names
'simple-c25' = simple world, c = 0.25). Importing this module changes nothing. Decision logs are gzipped after each
episode (<episode>.logs.jsonl.gz; not tracked by git).

Spend ledger: experiments/nc/coupled/spend.jsonl (one row per episode, per failed attempt and per process; the format of
experiments/nc/info_load/spend.jsonl). In-flight reserves and spend of every process: experiments/nc/coupled/held/.

  python3 scripts/nc_coupled_run.py dry                  # rule-based dry run (random orders; no call), seed 0
  python3 scripts/nc_coupled_run.py project              # cost projections and the budget rule
  python3 scripts/nc_coupled_run.py run --stage plan
  python3 scripts/nc_coupled_run.py run --stage s64 --models gemini-2.5-flash-lite --parallel 8 --concurrency 16
  python3 scripts/nc_coupled_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import gzip
import json
import os
import random
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_span_run as SR  # noqa: E402
from natureswarm.rescueenv import coupled as CW  # noqa: E402
from natureswarm.rescueenv import span as RS  # noqa: E402

OUT = ROOT / "experiments/nc/coupled"
EPIS = OUT / "episodes"
LEDGER = OUT / "spend.jsonl"
HELD = OUT / "held"
DRY = OUT / "dry_run.json"
HARD_CAP = 70.0                       # US$ of live API spend, this study in all
CEILING = 67.0                        # no episode starts if ledger + every process's reserves + its reserve exceed this
GUARD_MARGIN = 1.0                    # live guard: no call starts once ledger + all in-flight spend > HARD_CAP - this
MIN_FREE_GB = 2.0                     # no episode starts while the disk has less free space (it waits)

CHEAP = list(SR.MODELS)               # Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B
ARGON = "or/google/gemini-4-argon"    # scripts/nc_strong_checks_run.py STRONG
ARGON_PRICE = (2.0, 10.0)             # scripts/nc_strong_checks_run.py STRONG_PRICE (US$ per 1M input / output tokens)
PLANNER = "planner"                   # rescueenv/centre_plus.py NO_MODEL
WORLDS = list(SR.RESCUE_WORLDS)       # simple, complex
SIZES = list(CW.SIZES)                # 32, 64
LEVELS = list(CW.LEVELS)              # 0.25, 0.5, 0.75 (c = 0 is stored)
SEEDS = list(SR.SEEDS)                # 0, 1, 2
CHEAP_DESIGNS = list(CW.DESIGNS_LLM)  # hierarchy, centre-table, threshold2-v2, mosaic-11101-con-f0, roost-v1
PLAN_DESIGNS = [CW.PLAN, CW.DPLAN]
ATTEMPTS = 8                          # an episode that fails (API error) is rerun from the call cache
WAIT_STEP, MAX_WAIT = 30.0, 4 * 3600.0
TRANSIENT = ("HTTP 403", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "giving up after", "Timeout",
             "ConnectionError", "RemoteDisconnected", "SSLError", "ProxyError", "Connection")


# ----------------------------------------------------------------------------- the span runner, pointed at this study
class CoupledWorlds:
    """Stands in for rescueenv.span inside scripts/nc_span_run.py episode() (bound by bind(), never at import): the
    world name carries the coupling ('simple-c25'); every design is built by rescueenv/coupled.py make()."""

    def __getattr__(self, name):
        return getattr(RS, name)

    @staticmethod
    def make(world, n, design, engine, seed, base_reach=True, coord_floor=2000):
        if not base_reach or coord_floor != 2000:
            raise ValueError("the coupled worlds run only in the span study's configuration")
        kind, c = CW.parse_world(world)
        return CW.make(kind, n, design, engine, seed, c)


def bind(out: Path = None):
    """Point the span runner at this study (output directory and world module)."""
    SR.OUT = out or EPIS
    SR.RS = CoupledWorlds()


def list_cost(model: str, prompt_tokens: float, output_tokens: float) -> float:
    if model == PLANNER:
        return 0.0
    if model == ARGON:
        p = ARGON_PRICE
    else:
        from natureswarm.llm import PRICES_PER_M
        p = PRICES_PER_M[model]
    return (prompt_tokens * p[0] + output_tokens * p[1]) / 1e6


# ----------------------------------------------------------------------------- jobs
def cheap_jobs(models=None, designs=None, worlds=None, sizes=None, levels=None, seeds=None) -> list:
    return [("rescue", CW.world_name(w, c), n, d, m, s) for m in (models or CHEAP) for d in (designs or CHEAP_DESIGNS)
            for w in (worlds or WORLDS) for n in (sizes or SIZES) for c in (levels or LEVELS)
            for s in (seeds if seeds is not None else SEEDS)]


def plan_jobs(levels=(0.0,) + tuple(LEVELS)) -> list:
    return [("rescue", CW.world_name(w, c), n, d, PLANNER, s) for d in PLAN_DESIGNS for w in WORLDS for n in SIZES
            for c in levels for s in SEEDS]


def argon_jobs(seeds=None) -> list:
    return [("rescue", CW.world_name(w, 0.75), 64, CW.RAW, ARGON, s) for w in WORLDS
            for s in (seeds if seeds is not None else SEEDS)]


def stage_jobs(stage: str, models=None) -> list:
    """Stages in the priority order of the budget rule: s64 (the primary tests), s32, argon (seeds 0-2; step 1: seeds
    0-1; step 2: seed 0); plan (no spend)."""
    if stage == "plan":
        return plan_jobs()
    if stage == "s64":
        return cheap_jobs(models=models, sizes=[64])
    if stage == "s32":
        return cheap_jobs(models=models, sizes=[32])
    if stage == "cheap":
        return cheap_jobs(models=models, sizes=[64]) + cheap_jobs(models=models, sizes=[32])
    if stage.startswith("argon"):
        step = int(stage[5:] or 0)
        return argon_jobs([[0, 1, 2], [0, 1], [0]][step])
    raise ValueError(stage)


# ----------------------------------------------------------------------------- ledger, reserves and the live guard
_lock = threading.Lock()


def ledger_rows(path: Path = None) -> list:
    path = path or LEDGER
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def ledger_total(path: Path = None, model: str = None) -> float:
    """API spend (US$) of every row that paid for calls: episodes and failed attempts."""
    return sum(float(r.get("api_usd", 0.0)) for r in ledger_rows(path)
               if r.get("row") in ("episode", "failed_attempt", "adjustment") and (model is None or r.get("model") == model))


def ledger_write(row: dict, path: Path = None):
    path = path or LEDGER
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as fh:
            fh.write(json.dumps(dict(row, t=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))) + "\n")


def held_files(held: Path = None) -> dict:
    held = held or HELD
    out = {}
    for f in held.glob("*.json") if held.exists() else []:
        try:
            out[f.stem] = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError):
            continue
    return out


def held_total(held: Path = None, key: str = "usd", skip: str = None) -> float:
    return sum(float(v.get(key, 0.0)) for k, v in held_files(held).items() if k != skip)


class SpendCap(RuntimeError):
    pass


_LIVE = set()                          # the Spend wrappers of this process's attempts in flight
_CACHE = {"t": 0.0, "usd": 0.0, "others": 0.0, "path": None}


class Spend:
    """Client wrapper for one attempt at an episode: the API spend of its uncached calls. It changes no call. Live
    guard: no call starts once the ledger total plus the in-flight spend of every process (this process's own, and the
    others' as their held files report it, refreshed every 15 s) exceeds HARD_CAP - GUARD_MARGIN."""

    def __init__(self, client, ledger: Path = None, held: Path = None, proc: str = None, report=None):
        self.client, self.stats, self.ledger, self.held, self.proc = client, client.stats, ledger, held, proc
        self.api, self.calls = 0.0, 0
        self.report = report
        self._lk = threading.Lock()

    def _outside(self) -> tuple:
        now = time.time()
        if now - _CACHE["t"] > 15.0 or _CACHE["path"] != self.ledger:
            _CACHE.update(t=now, usd=ledger_total(self.ledger), path=self.ledger,
                          others=held_total(self.held, "live", skip=self.proc))
            if self.report:
                self.report()
        return _CACHE["usd"], _CACHE["others"]

    def generate(self, model, user, system=None, **kw):
        paid, others = self._outside()
        live = sum(w.api for w in list(_LIVE))
        if paid + others + live > HARD_CAP - GUARD_MARGIN:
            raise SpendCap(f"hard-cap guard: ledger ${paid:.2f} + in flight ${others + live:.2f}")
        r = self.client.generate(model, user, system, **kw)
        if not r.cached:
            with self._lk:
                self.api += float(r.cost_usd)
                self.calls += 1
        return r


def make_client(concurrency: int = 16):
    from natureswarm.llm import LLMClient
    return LLMClient(max_concurrency=concurrency, timeout_s=600, max_retries=30)


def free_gb() -> float:
    return shutil.disk_usage("/").free / 1e9


def gzip_log(job):
    """Gzip the decision log the span runner wrote next to the episode (<episode>.logs.jsonl -> .logs.jsonl.gz)."""
    p = SR.path(job).with_suffix(".logs.jsonl")
    if p.exists():
        with open(p, "rb") as src, gzip.open(str(p) + ".gz", "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)
        p.unlink()


# ----------------------------------------------------------------------------- projections and reserves
def stored_c0(world: str, n: int, design: str, model: str, seed: int):
    """The stored c = 0 episode of a cell (the study that ran it), or None."""
    m = model.replace("/", "_")
    if design == CW.MCON:
        p = ROOT / "experiments/nc/info_load/span/rescue" / m / f"{world}-{n}" / design / f"s{seed}.json"
    elif design in (CW.TABLE, CW.PLAN):
        p = ROOT / "experiments/nc/competent_centre/span/rescue" / m / f"{world}-{n}" / design / f"s{seed}.json"
    elif model == ARGON:
        p = ROOT / "experiments/nc/strong_checks/span/rescue" / m / f"{world}-{n}" / design / f"s{seed}.json"
    else:
        p = ROOT / "experiments/nc/span/rescue" / m / f"{world}-{n}" / design / f"s{seed}.json"
    return json.loads(p.read_text()) if p.exists() else None


def dry(path: Path = DRY) -> dict:
    """Before registration: the span runner's rule-based dry run (random orders; no call) on seed 0 of every world,
    size, coupling (0 to 0.75) and language-model design (calls and prompt characters)."""
    bind()
    res = json.loads(path.read_text()) if path.exists() else {}
    for d in CHEAP_DESIGNS:
        for w in WORLDS:
            for n in SIZES:
                for c in [0.0] + LEVELS:
                    k = f"{w}|{n}|{c}|{d}"
                    if k in res:
                        continue
                    rows = []
                    SR.episode(("rescue", CW.world_name(w, c), n, d, "dry", 0), None, policy=SR.dry_policy(rows))
                    res[k] = {"calls": len(rows), "chars": sum(r[1] for r in rows),
                              "coord_calls": sum(1 for r in rows if r[0] < 0), "orders": sum(r[2] for r in rows)}
                    print(k, res[k], flush=True)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(res, indent=1))
    return res


def projection(dry_res: dict = None) -> dict:
    """List-price projection per job: the stored c = 0 episode of the same cell (world, size, design, model, seed),
    times the dry run's ratio of prompt characters at c to those at c = 0 (seed 0, the same world, size and design).
    'high' = 1.5 x 'mean'."""
    dry_res = dry_res if dry_res is not None else json.loads(DRY.read_text())
    out = {}
    for j in cheap_jobs() + argon_jobs():
        _, wc, n, d, m, s = j
        w, c = CW.parse_world(wc)
        rec = stored_c0(w, n, d, m, s)
        C = rec["calls"]
        base = list_cost(m, sum(x[3] for x in C), sum(x[4] for x in C))
        r = dry_res[f"{w}|{n}|{c}|{d}"]["chars"] / dry_res[f"{w}|{n}|0.0|{d}"]["chars"]
        out[j] = {"c0": base, "ratio": r, "mean": base * r, "high": 1.5 * base * r}
    return out


def stage_totals(proj: dict) -> dict:
    tot = {}
    for st in ("s64", "s32", "argon0", "argon1", "argon2"):
        js = stage_jobs(st)
        tot[st] = {"episodes": len(js), "mean": sum(proj[j]["mean"] for j in js),
                   "high": sum(proj[j]["high"] for j in js)}
    return tot


def stage_allowed(stage_mean: float, committed_high: float = 0.0, ledger: float = None) -> bool:
    """Budget rule: a stage starts only if the ledger total, the 'high' projection of what earlier stages still have
    to run and 1.25 x the stage's own 'mean' projection stay at or below CEILING."""
    led = ledger_total() if ledger is None else ledger
    return led + committed_high + 1.25 * stage_mean <= CEILING


def reserve(job, proj: dict = None) -> float:
    """US$ held per episode in flight: 2 x its 'mean' projection (planner: 0)."""
    if job[4] == PLANNER:
        return 0.0
    proj = proj if proj is not None else _proj()
    return max(0.005, 2.0 * proj[job]["mean"])


_P = {}


def _proj() -> dict:
    if "p" not in _P:
        _P["p"] = projection()
    return _P["p"]


# ----------------------------------------------------------------------------- running
def run(jobs_: list, client, cap: float, parallel: int = 8, proc: str = "run", ledger: Path = None,
        held: Path = None, sleep=time.sleep, proj: dict = None, ahead: dict = None) -> tuple:
    """Episodes through scripts/nc_span_run.py episode() (bind() first). An episode starts only if the ledger total,
    the reserves of every process in flight (held/) and its own reserve stay at or below min(cap, CEILING), and while
    the disk has at least MIN_FREE_GB free. ahead: {job: [jobs of higher priority]}: a job also counts the 'high'
    projection of those not yet finished (the stage priority of the budget rule). A failed attempt (API error) is
    logged with its spend and rerun after a pause (its calls come from the cache)."""
    assert SR.OUT != ROOT / "experiments/nc/span" and isinstance(SR.RS, CoupledWorlds), "bind() first"
    held = held or HELD
    st = {"reserved": 0.0, "ran": 0}
    lk = threading.Lock()
    hf = held / f"{proc}.json"

    def write_held():
        held.mkdir(parents=True, exist_ok=True)
        live = sum(w.api for w in list(_LIVE))
        hf.write_text(json.dumps({"usd": round(st["reserved"], 4), "live": round(live, 4), "pid": os.getpid()}))

    def one(j):
        if SR.done(j):
            return json.loads(SR.path(j).read_text())
        hold = reserve(j, proj) if client is not None else 0.0
        top = min(cap, CEILING, HARD_CAP)
        waited = 0.0
        while True:
            with lk:
                disk_ok = free_gb() >= MIN_FREE_GB
                paid = ledger_total(path=ledger)
                spent = paid + held_total(held)
                if ahead and ahead.get(j):
                    P_ = proj if proj is not None else _proj()
                    spent += sum(P_[x]["high"] for x in ahead[j] if not SR.done(x))
                if disk_ok and (client is None or spent + hold <= top):
                    st["reserved"] += hold
                    write_held()
                    break
                if client is not None and (paid + st["reserved"] + hold > top or waited >= MAX_WAIT):
                    raise SpendCap(f"cap ${top:.2f}: ${paid:.3f} spent, ${spent - paid:.2f} held")
            if not disk_ok:
                print(f"[{proc}] disk: {free_gb():.2f} GB free < {MIN_FREE_GB} GB; waiting", flush=True)
            sleep(WAIT_STEP)
            waited += WAIT_STEP
        try:
            for attempt in range(ATTEMPTS):
                w = Spend(client, ledger, held, proc, report=write_held) if client is not None else None
                if w is not None:
                    _LIVE.add(w)
                try:
                    rec = SR.episode(j, w)
                    break
                except Exception as e:  # noqa: BLE001 - log the attempt, retry transient API errors
                    msg = f"{type(e).__name__}: {str(e)[:300]}"
                    if isinstance(e, SpendCap) or "hard-cap guard" in msg:
                        msg = "SpendCap: " + msg
                    ledger_write({"row": "failed_attempt", "proc": proc, "job": list(j), "model": j[4],
                                  "attempt": attempt, "api_usd": round(w.api if w else 0.0, 6), "error": msg}, ledger)
                    if attempt + 1 >= ATTEMPTS or msg.startswith("SpendCap") or not any(x in msg for x in TRANSIENT):
                        raise
                    pause = min(900.0, 60.0 * 2 ** attempt)
                    print(f"[{proc}] {j} attempt {attempt} failed ({msg[:120]}); retry in {pause:.0f}s", flush=True)
                    sleep(pause)
                finally:
                    _LIVE.discard(w)
        finally:
            with lk:
                st["reserved"] -= hold
                write_held()
        gzip_log(j)
        api = (rec.get("api") or {}).get("cost_usd", 0.0)
        C = rec.get("calls") or []
        pin, pout = sum(c[3] for c in C), sum(c[4] for c in C)
        w_, c_ = CW.parse_world(j[1])
        with lk:
            st["ran"] += 1
        ledger_write({"row": "episode", "proc": proc, "model": j[4], "world": w_, "c": c_, "n": j[2],
                      "design": j[3], "seed": j[5], "api_usd": round(api, 6), "list_usd": round(list_cost(j[4], pin, pout), 6),
                      "calls": len(C), "prompt_tokens": pin, "output_tokens": pout,
                      "truncated": sum(1 for c in C if c[5] in ("MAX_TOKENS", "length")), "wall_s": rec.get("wall_s"),
                      "reserve_usd": round(hold, 4)}, ledger)
        print(f"[{proc}] {j[4]} {j[3]} {j[1]}-{j[2]} s{j[5]} calls={len(C)} api=${api:.3f} wall={rec.get('wall_s')}s "
              f"ledger=${ledger_total(path=ledger):.3f} free={free_gb():.1f}GB", flush=True)
        return rec

    jobs_ = sorted(jobs_, key=lambda j: (-j[2], -CW.parse_world(j[1])[1], j[3], j[4], j[1], j[5]))
    fails = 0
    try:
        with ThreadPoolExecutor(max_workers=parallel) as ex:
            futs = {ex.submit(one, j): j for j in jobs_}
            for f in as_completed(futs):
                try:
                    f.result()
                except Exception as e:  # noqa: BLE001 - report and continue
                    fails += 1
                    print(f"[{proc}] FAILED", futs[f], type(e).__name__, str(e)[:300], flush=True)
                    if not isinstance(e, SpendCap):
                        traceback.print_exc()
    finally:
        if hf.exists():
            hf.unlink()
    snap = client.stats.snapshot()["total"] if client is not None else {}
    ledger_write({"row": "process", "proc": proc, "episodes_run": st["ran"], "failed": fails,
                  "client_api_usd": round(float(snap.get("api_cost_usd", 0.0)), 6),
                  "client_calls": snap.get("calls", 0), "client_cache_hits": snap.get("cache_hits", 0),
                  "client_prompt_tokens": snap.get("prompt_tokens", 0),
                  "client_output_tokens": snap.get("output_tokens", 0),
                  "client_reasoning_tokens": snap.get("thought_tokens", 0)}, ledger)
    return st, fails


# ----------------------------------------------------------------------------- full replay of c = 0
REPLAY = OUT / "replay_c0.json"


def cache_only_client():
    """A client that answers only from the call cache (a miss raises; no request is made)."""
    from natureswarm.llm import LLMClient

    class CacheOnly(LLMClient):
        def __init__(self):
            super().__init__(api_key="cache-only", max_concurrency=16, cache_dir=str(ROOT / ".cache/llm"))

        def _read_cache(self, key):
            r = super()._read_cache(key)
            if r is None:
                raise LookupError("not cached")
            return r

        def _request(self, *a, **k):
            raise LookupError("blocked")
    return CacheOnly()


def replay_all(tmp: Path, parallel: int = 4, path: Path = REPLAY) -> dict:
    """Every stored c = 0 cell of this study's designs (the comparators of every test), replayed through this
    runner's path from the call cache (no request), compared with the stored episode (result fields score, auc,
    curve, counts, span and choices; the calls). The planners run without a model. Writes a summary."""
    import nc_span_run as SR_
    bind(tmp)
    client = cache_only_client()
    jobs = [("rescue", CW.world_name(w, 0.0), n, d, m, s) for m in CHEAP for d in CHEAP_DESIGNS for w in WORLDS
            for n in SIZES for s in SEEDS]
    jobs += [("rescue", CW.world_name(w, 0.0), n, CW.PLAN, PLANNER, s) for w in WORLDS for n in SIZES for s in SEEDS]
    jobs += [("rescue", CW.world_name(w, 0.0), 64, CW.RAW, ARGON, s) for w in WORLDS for s in SEEDS]
    out = {}

    def one(j):
        _, wc, n, d, m, s = j
        w, _c = CW.parse_world(wc)
        rec = stored_c0(w, n, d, m, s)
        if rec is None:
            return j, "no stored episode"
        try:
            new = SR_.episode(j, None if m == PLANNER else client)
        except LookupError:
            return j, "not in the call cache"
        nr = json.loads(json.dumps(new["result"], default=str))          # the stored form (as episode() writes it)
        same = all(nr[k] == rec["result"][k] for k in ("score", "auc", "curve", "counts", "span", "choices"))
        same = same and sorted(c[:6] for c in new["calls"]) == sorted(c[:6] for c in rec["calls"])
        return j, "identical" if same else "DIFFERENT"
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        for j, v in ex.map(one, jobs):
            out["|".join(map(str, j))] = v
            print(j, v, flush=True)
    summ = {"jobs": len(jobs), "identical": sum(v == "identical" for v in out.values()),
            "different": sum(v == "DIFFERENT" for v in out.values()),
            "missing": sum(v not in ("identical", "DIFFERENT") for v in out.values()), "cells": out}
    path.write_text(json.dumps(summ, indent=1))
    return summ


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "project", "run", "status", "replay"])
    ap.add_argument("--tmp", default="")
    ap.add_argument("--stage", default="s64")
    ap.add_argument("--models", default="")
    ap.add_argument("--designs", default="")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--cap", type=float, default=CEILING)
    ap.add_argument("--proc", default="")
    a = ap.parse_args()
    if a.cmd == "dry":
        dry()
        return
    if a.cmd == "replay":
        r = replay_all(Path(a.tmp), a.parallel)
        print({k: v for k, v in r.items() if k != "cells"})
        return
    if a.cmd == "project":
        P = projection()
        for k, v in stage_totals(P).items():
            print("stage", k, {x: (round(y, 2) if isinstance(y, float) else y) for x, y in v.items()})
        for d in CHEAP_DESIGNS:
            for n in SIZES:
                js = [j for j in cheap_jobs(designs=[d], sizes=[n])]
                print(f"  {d:22s} N={n}: mean ${sum(P[j]['mean'] for j in js):.2f} (c0 ${sum(P[j]['c0'] for j in js):.2f})"
                      f" ratio {min(P[j]['ratio'] for j in js):.2f}-{max(P[j]['ratio'] for j in js):.2f}")
        print(f"ledger ${ledger_total():.3f}; held ${held_total():.2f}; free {free_gb():.1f} GB")
        return
    bind()
    if a.cmd == "status":
        print(f"ledger ${ledger_total():.3f}; held ${held_total():.2f}; live ${held_total(key='live'):.2f}; "
              f"free {free_gb():.1f} GB")
        for stg in ("plan", "s64", "s32", "argon0"):
            js = stage_jobs(stg)
            print(f"{stg}: {sum(SR.done(j) for j in js)} of {len(js)} episodes done")
        return
    js = stage_jobs(a.stage, models=a.models.split(",") if a.models else None)
    if a.designs:
        js = [j for j in js if j[3] in a.designs.split(",")]
    client = None if a.stage == "plan" else make_client(a.concurrency)
    random.Random(0).shuffle(js)
    proc = a.proc or f"{a.stage}-{os.getpid()}"
    print(f"{len(js)} episodes ({sum(1 for j in js if not SR.done(j))} to run); cap ${a.cap:.2f}; "
          f"ledger ${ledger_total():.3f}; held ${held_total():.2f}; free {free_gb():.1f} GB", flush=True)
    s64 = stage_jobs("s64")                     # the 32-drone episodes yield to the unfinished 64-drone ones
    ahead = {j: s64 for j in js if j[2] == 32 and j[4] != PLANNER}
    st, fails = run(js, client, a.cap, a.parallel, proc=proc, ahead=ahead)
    print(f"done: {st['ran']} run, {fails} failed; ledger ${ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
