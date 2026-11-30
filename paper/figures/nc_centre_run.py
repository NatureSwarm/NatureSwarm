#!/usr/bin/env python3
"""Competent centres and a same-model comparison (pre-registered in registrations/prereg_competent_centre.md).

Arms in the span-of-control worlds (rescueenv/span.py: simple and complex, 8 to 128 drones in N / 8 districts, the base
station network reaching every drone; seeds 0-2; everything as in the span study, including the coordinator reply
budget rule of its amendment A1):
  A  centre-table   the coordinator reading a compact state table (rescueenv/centre_plus.py), three cheap models
  B  centre-shard   one coordinator call per district per epoch, each with its district's table and a one-line summary
  C  centre-greedy  a greedy planner on the same table, no language model (model name 'planner')
  D  threshold2-v2  the span study's fixed threshold drones run by Gemini 4 Argon (the strong-checks model and its
                    default reasoning), 128 drones (and 32 if the budget allows), with a reply budget of 2,000 tokens
                    per drone call (room for reasoning; the cheap models' 700 would cut some replies off)
The cheap models are the span study's (Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B) with its engine
settings (scripts/nc_span_run.py engine_settings). Episodes run through the span runner's own code path
(scripts/nc_span_run.py episode(), SpanEngine); bind() points its output directory at experiments/nc/competent_centre/span,
its world module at CentreWorlds (the new designs from rescueenv/centre_plus.py, every other design from
rescueenv/span.py unchanged) and its engine settings at centre_settings (Argon's drone budget; every other model's
settings unchanged). Importing this module changes nothing.

Spend ledger: experiments/nc/competent_centre/spend.jsonl (one row per calibration call, per episode, per failed
attempt and per process). In-flight reserves of every process are in experiments/nc/competent_centre/held/<proc>.json.

  python3 scripts/nc_centre_run.py dry                 # rule-based dry run of arms A and B (seed 0; no call)
  python3 scripts/nc_centre_run.py calibrate           # arm D: Argon on 20 dry-run threshold2 prompts (no episode)
  python3 scripts/nc_centre_run.py project             # cost projections and the budget rule
  python3 scripts/nc_centre_run.py run --arms A,B --models gemini-2.5-flash-lite --parallel 12 --concurrency 12
  python3 scripts/nc_centre_run.py run --arms C
  python3 scripts/nc_centre_run.py run --arms D --sizes 128 --seeds 0,1,2 --concurrency 48
  python3 scripts/nc_centre_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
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

import nc_span_run as SR  # noqa: E402
import nc_strong_checks_run as SC  # noqa: E402
from natureswarm.rescueenv import centre_plus as CP  # noqa: E402
from natureswarm.rescueenv import span as RS  # noqa: E402

OUT = ROOT / "experiments/nc/competent_centre"
SPAN_OUT = OUT / "span"
LEDGER = OUT / "spend.jsonl"
HELD = OUT / "held"
DRY = OUT / "dry_run.json"
CALIB = OUT / "calibration.json"
HARD_CAP = 40.0                        # US$ of live API spend, this study in all
CEILING = 38.0                         # no episode starts if ledger + every process's reserves + its reserve exceed this

CHEAP = list(SR.MODELS)                # Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B
WORLDS = list(SR.RESCUE_WORLDS)        # simple, complex
SIZES = list(RS.SIZES)                 # 8, 16, 32, 64, 128
SEEDS = list(SR.SEEDS)                 # 0, 1, 2
ARGON = SC.STRONG                      # or/google/gemini-4-argon
ARGON_PRICE = SC.STRONG_PRICE          # US$2 / US$10 per million input / output tokens (reasoning billed as output)
ARGON_THINKING = SC.STRONG_THINKING    # None: the model's default reasoning
ARGON_DRONE_BUDGET = 2000              # arm D: reply budget per drone call (visible and reasoning tokens)
D_DESIGN = "threshold2-v2"             # the span study's fixed threshold design
ARM_DESIGN = {"A": "centre-table", "B": "centre-shard", "C": "centre-greedy", "D": D_DESIGN}
ARM_OF = {v: k for k, v in ARM_DESIGN.items()}
# US$ held per episode in flight (amendment A1: 1.5 x the largest projected 'mean' of the size for A and B, 1.25 x for
# D, the factor of the budget rule; the registered values were 0.02-0.25, 0.03-0.50 and 2.5 / 9.0, which held more
# for four D episodes than the rule allows for them and refused episodes the rule allows)
RESERVE = {"A": {8: 0.01, 16: 0.02, 32: 0.03, 64: 0.05, 128: 0.07},
           "B": {8: 0.015, 16: 0.03, 32: 0.06, 64: 0.12, 128: 0.25},
           "C": {n: 0.0 for n in SIZES},
           "D": {8: 0.5, 16: 1.0, 32: 1.9, 64: 3.7, 128: 7.4}}
ATTEMPTS = 8                           # an episode that fails (API error) is rerun from the call cache
WAIT_STEP, MAX_WAIT = 30.0, 4 * 3600.0  # amendment A1: seconds between checks, longest wait for reserves in flight
TRANSIENT = ("HTTP 403", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "giving up after", "Timeout",
             "ConnectionError", "RemoteDisconnected", "SSLError", "ProxyError")


# ----------------------------------------------------------------------------- the span runner, pointed at this study
class CentreWorlds:
    """Stands in for rescueenv.span inside scripts/nc_span_run.py episode() (bound by bind(), never at import): the
    designs of rescueenv/centre_plus.py are built there; every other design and every other name is rescueenv.span's."""

    def __getattr__(self, name):
        return getattr(RS, name)

    @staticmethod
    def make(world, n, design, engine, seed, base_reach=True, coord_floor=2000):
        if design in CP.DESIGNS:
            if not base_reach or coord_floor != 2000:
                raise ValueError("the centres run only in the span study's configuration")
            return CP.make(world, n, design, engine, seed)
        return RS.make(world, n, design, engine, seed, base_reach, coord_floor)


_SR_SETTINGS = SR.engine_settings


def centre_settings(env: str, model: str) -> dict:
    """The span runner's engine settings; Argon's drone calls get a reply budget of ARGON_DRONE_BUDGET."""
    st = dict(_SR_SETTINGS(env, model))
    if model == ARGON:
        st["max_output_tokens"] = ARGON_DRONE_BUDGET
    return st


def bind(out: Path = None):
    """Point the span runner at this study (output directory, world module, engine settings)."""
    SR.OUT = out or SPAN_OUT
    SR.RS = CentreWorlds()
    SR.engine_settings = centre_settings


def jobs(arms=("A", "B", "C", "D"), models=None, worlds=None, sizes=None, seeds=None) -> list:
    out = []
    for arm in arms:
        d = ARM_DESIGN[arm]
        ms = [CP.NO_MODEL] if arm == "C" else ([ARGON] if arm == "D" else (models or CHEAP))
        sz = sizes or ([128] if arm == "D" else SIZES)
        out += [("rescue", w, n, d, m, s) for m in ms for w in (worlds or WORLDS) for n in sz
                for s in (seeds if seeds is not None else SEEDS)]
    return out


def d_steps(n: int) -> list:
    """Arm D at one size, by step of the budget rule: 0 both worlds, seeds 0-2; 1 seeds 0-1; 2 seed 0."""
    return [jobs(["D"], sizes=[n], seeds=s) for s in ([0, 1, 2], [0, 1], [0])]


# ----------------------------------------------------------------------------- ledger and reserves
_lock = threading.Lock()


def ledger_rows(path: Path = None) -> list:
    path = path or LEDGER
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def ledger_total(arm: str = None, path: Path = None) -> float:
    """API spend (US$) of every row that paid for calls: calibration, episodes and failed attempts."""
    return sum(float(r.get("api_usd", 0.0)) for r in ledger_rows(path)
               if r.get("row") in ("calibration", "episode", "failed_attempt") and (arm is None or r.get("arm") == arm))


def ledger_write(row: dict, path: Path = None):
    path = path or LEDGER
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as fh:
            fh.write(json.dumps(dict(row, t=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))) + "\n")


def held_total(held: Path = None) -> float:
    held = held or HELD
    tot = 0.0
    for f in held.glob("*.json") if held.exists() else []:
        try:
            tot += float(json.loads(f.read_text()).get("usd", 0.0))
        except (json.JSONDecodeError, OSError):
            continue
    return tot


def list_cost(model: str, prompt_tokens: float, output_tokens: float) -> float:
    if model == CP.NO_MODEL:
        return 0.0
    return SC.list_cost(model, prompt_tokens, output_tokens)


class SpendCap(RuntimeError):
    pass


GUARD_MARGIN = 0.5                     # live guard: no call starts once ledger + in-flight spend > HARD_CAP - this
_LIVE = set()                          # the Spend wrappers of this process's attempts in flight
_LEDGER_CACHE = {"t": 0.0, "usd": 0.0, "path": None}


def _ledger_cached(path: Path = None, every: float = 15.0) -> float:
    now = time.time()
    if now - _LEDGER_CACHE["t"] > every or _LEDGER_CACHE["path"] != path:
        _LEDGER_CACHE.update(t=now, usd=ledger_total(path=path), path=path)
    return _LEDGER_CACHE["usd"]


class Spend:
    """Client wrapper for one attempt at an episode: the API spend of its uncached calls. It changes no call. A live
    guard protects the hard cap: no call starts once the ledger total plus the spend of this process's attempts in
    flight exceeds HARD_CAP - GUARD_MARGIN (the attempt then fails and is logged; it is not retried)."""

    def __init__(self, client, ledger: Path = None):
        self.client, self.stats, self.ledger = client, client.stats, ledger
        self.api, self.calls = 0.0, 0
        self._lk = threading.Lock()

    def generate(self, model, user, system=None, **kw):
        live = sum(w.api for w in list(_LIVE))
        if _ledger_cached(self.ledger) + live > HARD_CAP - GUARD_MARGIN:
            raise SpendCap(f"hard-cap guard: ledger ${_ledger_cached(self.ledger):.2f} + in flight ${live:.2f}")
        r = self.client.generate(model, user, system, **kw)
        if not r.cached:
            with self._lk:
                self.api += float(r.cost_usd)
                self.calls += 1
        return r


def make_client(concurrency: int = 12):
    from natureswarm.llm import LLMClient
    return LLMClient(max_concurrency=concurrency, timeout_s=600, max_retries=30)


# ----------------------------------------------------------------------------- running
def run(jobs_: list, client, cap: float, parallel: int = 12, proc: str = "run", ledger: Path = None,
        held: Path = None, sleep=time.sleep) -> tuple:
    """Episodes through scripts/nc_span_run.py episode() (bind() first). An episode starts only if the ledger total,
    the reserves of every process in flight (held/) and its own reserve stay at or below min(cap, CEILING). A failed
    attempt (API error) is logged with its spend and rerun after a pause (its calls come from the cache)."""
    assert SR.OUT != ROOT / "experiments/nc/span" and isinstance(SR.RS, CentreWorlds), "bind() first"
    held = held or HELD
    st = {"reserved": 0.0, "ran": 0}
    lk = threading.Lock()
    hf = held / f"{proc}.json"

    def write_held():
        held.mkdir(parents=True, exist_ok=True)
        hf.write_text(json.dumps({"usd": round(st["reserved"], 4), "pid": os.getpid()}))

    def one(j):
        if SR.done(j):
            return json.loads(SR.path(j).read_text())
        arm = ARM_OF[j[3]]
        hold = RESERVE[arm][j[2]]
        top = min(cap, CEILING, HARD_CAP)
        waited = 0.0
        while True:                       # amendment A1: wait while only reserves in flight block the episode
            with lk:
                paid = ledger_total(path=ledger)
                spent = paid + held_total(held)
                if client is None or spent + hold <= top:                         # no client: no spend (arm C)
                    st["reserved"] += hold
                    write_held()
                    break
                if paid + st["reserved"] + hold > top or waited >= MAX_WAIT:
                    raise SpendCap(f"cap ${top:.2f}: ${paid:.3f} spent, ${spent - paid:.2f} held")
            sleep(WAIT_STEP)
            waited += WAIT_STEP
        try:
            for attempt in range(ATTEMPTS):
                w = Spend(client, ledger) if client is not None else None
                if w is not None:
                    _LIVE.add(w)
                try:
                    rec = SR.episode(j, w)
                    break
                except Exception as e:  # noqa: BLE001 - log the attempt, retry transient API errors
                    msg = f"{type(e).__name__}: {str(e)[:300]}"
                    if isinstance(e, SpendCap) or "hard-cap guard" in msg:
                        msg = "SpendCap: " + msg
                    ledger_write({"row": "failed_attempt", "arm": arm, "proc": proc, "job": list(j), "attempt": attempt,
                                  "api_usd": round(w.api if w else 0.0, 6), "error": msg}, ledger)
                    if attempt + 1 >= ATTEMPTS or not any(x in msg for x in TRANSIENT):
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
        api = (rec.get("api") or {}).get("cost_usd", 0.0)
        C = rec.get("calls") or []
        pin, pout = sum(c[3] for c in C), sum(c[4] for c in C)
        lst = list_cost(j[4], pin, pout)
        with lk:
            st["ran"] += 1
        ledger_write({"row": "episode", "arm": arm, "proc": proc, "model": j[4], "world": j[1], "n": j[2],
                      "design": j[3], "seed": j[5], "api_usd": round(api, 6), "list_usd": round(lst, 6),
                      "calls": len(C), "prompt_tokens": pin, "output_tokens": pout,
                      "truncated": sum(1 for c in C if c[5] in ("MAX_TOKENS", "length")), "wall_s": rec.get("wall_s"),
                      "score": rec["result"]["score"]}, ledger)
        print(f"[{proc}] {arm} {j[4]} {j[1]}-{j[2]} s{j[5]} score={rec['result']['score']:.3f} calls={len(C)} "
              f"api=${api:.3f} list=${lst:.3f} wall={rec.get('wall_s')}s ledger=${ledger_total(path=ledger):.3f}",
              flush=True)
        return rec

    jobs_ = sorted(jobs_, key=lambda j: (-j[2], j[4], j[1], j[5]))     # the largest teams first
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


# ----------------------------------------------------------------------------- dry run, calibration, projections
def dry(path: Path = DRY) -> dict:
    """Arms A and B, before registration: the span runner's rule-based dry run (random orders; no call) on seed 0 of
    every world and size, as experiments/nc/span/dry_run.json holds it for the span study's coordinator."""
    bind()
    res = json.loads(path.read_text()) if path.exists() else {}
    for d in ("centre-table", "centre-shard"):
        for w in WORLDS:
            for n in SIZES:
                k = f"rescue|{w}|{n}|{d}"
                if k in res:
                    continue
                rows = []
                SR.episode(("rescue", w, n, d, "dry", 0), None, policy=SR.dry_policy(rows))
                res[k] = {"calls": len(rows), "chars": sum(r[1] for r in rows),
                          "coord_calls": sum(1 for r in rows if r[0] < 0), "orders": sum(r[2] for r in rows)}
                print(k, res[k], flush=True)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(res, indent=1))
    return res


CALIB_TICKS = (5, 15, 25, 35, 45)


def calibration_prompts() -> list:
    """Threshold2 drone prompts with 128 drones from the rule-based dry run (seed 0, both worlds): at ticks 5, 15, 25,
    35 and 45 the first two drones deciding (20 prompts)."""
    out = []
    for w in WORLDS:
        got = []

        def pol(d, rng, _got=got):
            if d.tick in CALIB_TICKS and sum(1 for g in _got if g["tick"] == d.tick) < 2:
                _got.append({"world": w, "tick": d.tick, "agent": d.agent, "system": d.system, "prompt": d.prompt})
            return SR.dry_policy([])(d, rng)
        RS.make(w, 128, D_DESIGN, SR.SpanEngine(None, "dry", policy=pol, base_seed=0), 0).run()
        out += got
    return out


def calibrate() -> list:
    """Arm D, before registration: Argon (default reasoning, temperature 0.7, reply budget ARGON_DRONE_BUDGET) on the
    calibration prompts, without the cache; every call is in the ledger."""
    from natureswarm.llm import LLMClient
    client = LLMClient(max_concurrency=10, timeout_s=600, max_retries=30, use_cache=False)
    ps = calibration_prompts()

    def one(c):
        r = client.generate(ARGON, c["prompt"], c["system"], temperature=0.7, seed=424242 + c["tick"] * 1000 + c["agent"],
                            max_output_tokens=ARGON_DRONE_BUDGET, thinking=ARGON_THINKING, tag="calibrate")
        row = {"row": "calibration", "arm": "D", "model": ARGON, "world": c["world"], "tick": c["tick"],
               "agent": c["agent"], "prompt_chars": len(c["prompt"]) + len(c["system"]),
               "prompt_tokens": r.prompt_tokens, "output_tokens": r.output_tokens, "reasoning_tokens": r.thought_tokens,
               "finish": r.finish_reason, "latency_s": round(r.latency_s, 2), "api_usd": round(float(r.cost_usd), 6),
               "list_usd": round(list_cost(ARGON, r.prompt_tokens, r.output_tokens + r.thought_tokens), 6),
               "decision_line": "DECISION:" in (r.text or "").upper()}
        ledger_write(row)
        return row
    with ThreadPoolExecutor(max_workers=10) as ex:
        rows = list(ex.map(one, ps))
    CALIB.write_text(json.dumps(rows, indent=1))
    return rows


def stored(world, n, design, seed, model):
    return SC.stored_span(world, n, design, seed, model)


def projection(dry_res: dict = None, calib: list = None) -> dict:
    """List-price projection per episode. A: the stored span-study coordinator episode of the same cell, its calls
    times the dry run's ratio of A to coordinator calls, its prompt tokens per call times the dry run's ratio of
    prompt characters per call, its output tokens per call unchanged. B: the same with B's dry-run ratios and the
    output tokens per group-coordinator call of the stored two-level coordinator episode of the cell (the same number
    of drones per call). D: per cell, the stored cheap threshold2 episodes' mean calls and Gemini 3.1 Flash-Lite's
    prompt tokens per call times check A's Argon / Gemini 3.1 Flash-Lite token ratio (1.011), and the calibration's mean
    output tokens per call (visible and reasoning). 'high' = the larger of 1.5 x 'mean' and (A, B) the stored
    coordinator episode's cost."""
    dry_res = dry_res if dry_res is not None else json.loads(DRY.read_text())
    calib = calib if calib is not None else json.loads(CALIB.read_text())
    span_dry = json.loads((ROOT / "experiments/nc/span/dry_run.json").read_text())
    out = {}
    for arm, d in (("A", "centre-table"), ("B", "centre-shard")):
        for w in WORLDS:
            for n in SIZES:
                c, raw = dry_res[f"rescue|{w}|{n}|{d}"], span_dry[f"rescue|{w}|{n}|hierarchy"]
                r_calls = c["calls"] / raw["calls"]
                r_tok = (c["chars"] / c["calls"]) / (raw["chars"] / raw["calls"])
                for m in CHEAP:
                    for s in SEEDS:
                        rec = stored(w, n, "hierarchy", s, m)
                        C = [x for x in rec["calls"] if x[2] == -1]
                        calls = len(C) * r_calls
                        pin = sum(x[3] for x in C) / len(C) * r_tok * calls
                        if arm == "A":
                            opc = sum(x[4] for x in C) / len(C)
                        else:
                            h2 = stored(w, n, "hierarchy2", s, m)
                            G = [x for x in h2["calls"] if x[2] <= -2]
                            opc = sum(x[4] for x in G) / len(G)
                        mean = list_cost(m, pin, opc * calls)
                        raw_cost = list_cost(m, sum(x[3] for x in C), sum(x[4] for x in C))
                        out[(arm, w, n, m, s)] = {"calls": calls, "prompt_per_call": pin / calls, "out_per_call": opc,
                                                  "mean": mean, "high": max(1.5 * mean, raw_cost if arm == "A" else 0)}
    good = [r for r in calib if r.get("row") == "calibration"]
    o = sum(r["output_tokens"] + r["reasoning_tokens"] for r in good) / len(good)
    for w in WORLDS:
        for n in (32, 128):
            for s in SEEDS:
                recs = [stored(w, n, D_DESIGN, s, m) for m in CHEAP]
                calls = sum(len(x["calls"]) for x in recs) / len(recs)
                r31 = stored(w, n, D_DESIGN, s, "gemini-3.1-flash-lite")
                ppc = sum(x[3] for x in r31["calls"]) / len(r31["calls"]) * 1.011
                mean = list_cost(ARGON, ppc * calls, o * calls)
                out[("D", w, n, ARGON, s)] = {"calls": calls, "prompt_per_call": ppc, "out_per_call": o, "mean": mean,
                                              "high": 1.5 * mean}
    return out


def stage_totals(proj: dict) -> dict:
    tot = {}
    for (arm, w, n, m, s), v in proj.items():
        key = arm if arm != "D" else f"D-{n}"
        t = tot.setdefault(key, {"episodes": 0, "mean": 0.0, "high": 0.0})
        t["episodes"] += 1
        t["mean"] += v["mean"]
        t["high"] += v["high"]
    for n in (32, 128):
        for i, js in enumerate(d_steps(n)):
            ks = [("D", j[1], j[2], j[4], j[5]) for j in js]
            tot[f"D-{n} step {i}"] = {"episodes": len(ks), "mean": sum(proj[k]["mean"] for k in ks),
                                      "high": sum(proj[k]["high"] for k in ks)}
    return tot


def stage_allowed(stage_mean: float, committed_high: float = 0.0) -> bool:
    """Budget rule: a stage starts only if the ledger total, the 'high' projection of what earlier stages still have to
    run, and 1.25 x the stage's own 'mean' projection stay at or below CEILING."""
    return ledger_total() + committed_high + 1.25 * stage_mean <= CEILING


def d_step(n: int, committed_high: float = 0.0, proj: dict = None) -> int:
    """The first arm-D step at size n that the budget rule allows (None if none)."""
    tot = stage_totals(proj or projection())
    for i in range(3):
        if stage_allowed(tot[f"D-{n} step {i}"]["mean"], committed_high):
            return i
    return None


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "calibrate", "project", "run", "status"])
    ap.add_argument("--arms", default="A,B,C")
    ap.add_argument("--models", default="")
    ap.add_argument("--worlds", default="")
    ap.add_argument("--sizes", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--parallel", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--cap", type=float, default=CEILING)
    ap.add_argument("--proc", default="")
    a = ap.parse_args()
    if a.cmd == "dry":
        dry()
        return
    if a.cmd == "calibrate":
        for r in calibrate():
            print(json.dumps(r), flush=True)
        return
    if a.cmd == "project":
        P = projection()
        for k, v in sorted(P.items()):
            if k[4] == 0:
                print("  ", k, {x: round(y, 4) for x, y in v.items()})
        for k, v in stage_totals(P).items():
            print("stage", k, {x: (round(y, 2) if isinstance(y, float) else y) for x, y in v.items()})
        print(f"ledger ${ledger_total():.3f}; held ${held_total():.2f}")
        return
    bind()
    if a.cmd == "status":
        print(f"ledger ${ledger_total():.3f} (A {ledger_total('A'):.3f}, B {ledger_total('B'):.3f}, "
              f"D {ledger_total('D'):.3f}); held ${held_total():.2f}")
        for arm in "ABCD":
            js = jobs([arm], sizes=[32, 128] if arm == "D" else None)
            print(f"{arm}: {sum(SR.done(j) for j in js)} of {len(js)} episodes done")
        return
    arms = a.arms.split(",")
    js = jobs(arms, models=a.models.split(",") if a.models else None,
              worlds=a.worlds.split(",") if a.worlds else None,
              sizes=[int(x) for x in a.sizes.split(",")] if a.sizes else None,
              seeds=[int(x) for x in a.seeds.split(",")] if a.seeds else None)
    client = None if arms == ["C"] else make_client(a.concurrency)
    random.Random(0).shuffle(js)
    proc = a.proc or f"{'-'.join(arms)}-{os.getpid()}"
    print(f"{len(js)} episodes ({sum(1 for j in js if not SR.done(j))} to run); cap ${a.cap:.2f}; "
          f"ledger ${ledger_total():.3f}; held ${held_total():.2f}", flush=True)
    st, fails = run(js, client, a.cap, a.parallel, proc=proc)
    print(f"done: {st['ran']} run, {fails} failed; ledger ${ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
