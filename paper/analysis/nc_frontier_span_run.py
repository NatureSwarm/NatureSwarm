#!/usr/bin/env python3
"""Where a frontier centre's span ends (pre-registered in registrations/prereg_frontier_span.md).

Arms (rescueenv/span.py worlds, districts of eight drones, the base station network reaching every drone; the larger
layouts of 256, 512 and 1,024 drones from rescueenv/frontier_span.py):
  A  Gemini 4 Argon raw-report coordinator (design hierarchy), turn-based: 128 (anchors on the Gemini API), 256, 512 and
     1,024 drones, simple and complex worlds, seeds 0-2
  H  Gemini 4 Argon two-level coordinator (design hierarchy2), turn-based: complex world, 128, 256 and 512 drones
     (1,024 optional), seeds 0-2
  T  threshold2 (threshold2-v2) with Gemini 2.5 Flash-Lite, turn-based: both worlds, 256, 512, 1,024 drones, seeds 0-2
  M  Mosaic (roost-v1) with Gemini 2.5 Flash-Lite, turn-based: both worlds, 256 drones, seeds 0-2
  R  real time (rescueenv/realtime.py, latency only): the Argon raw-report coordinator and threshold2 with Gemini 2.5
     Flash-Lite, simple world, 128, 256 and 512 drones, seeds 0-2
  X  optional: threshold2 with Gemini 4 Argon, complex world, 128 drones, seed 0
Pilot (excluded from every test): seed 7, complex world: A at 256, 512, 1,024; H at 256; T at 1,024.

The turn-based episodes run through the span runner's own code path (scripts/nc_span_run.py episode(), SpanEngine,
engine_settings; not edited): main() points its output directory at this study and wraps engine_settings so that every
Gemini 4 Argon call has the model's own output limit on the Gemini API (32,768 tokens) as its reply budget; every other
setting (temperature 0.7, the per-call seed rule, the model's default reasoning, the 700-token budget and no thinking for
Gemini 2.5 Flash-Lite, 32 workers) is the span study's. Real-time episodes mirror SR.episode() with
rescueenv/frontier_span.py make_rt() and a TimedEngine.

Episodes: experiments/nc/frontier_span/{span,realtime,pilot/span}/rescue/<model>/<world>-<N>/<design>/s<seed>.json (the
layout of experiments/nc/span; an existing file is never rerun, so every command resumes from the files). Ledger:
experiments/nc/frontier_span/spend.jsonl (one row per engineering call, per episode, per process and a checkpoint of each
process's client spend every 60 s). Argon call log: experiments/nc/frontier_span/argon_calls.jsonl.

  python3 scripts/nc_frontier_span_run.py dry [--sizes 256,512,1024]       # rule-based runs: time and prompt sizes
  python3 scripts/nc_frontier_span_run.py engineer                        # Argon on stored and 1,024-drone prompts
  python3 scripts/nc_frontier_span_run.py pilot
  python3 scripts/nc_frontier_span_run.py project                         # cost projection and the cap rule
  python3 scripts/nc_frontier_span_run.py run --arms A,T --step 3 [--parallel 6]
  python3 scripts/nc_frontier_span_run.py speed                           # Argon's call speed for the real-time arm
  python3 scripts/nc_frontier_span_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import json
import os
import random
import re
import subprocess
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
from natureswarm.natureenv.realtime import Constraints, TimedEngine, speed_of  # noqa: E402
from natureswarm.rescueenv import frontier_span as FS  # noqa: E402  (adds the 32-, 64- and 128-district layouts)
from natureswarm.rescueenv import span as RS  # noqa: E402

OUT = ROOT / "experiments/nc/frontier_span"
TB_OUT = OUT / "span"
RT_OUT = OUT / "realtime"
PILOT_OUT = OUT / "pilot"
LEDGER = OUT / "spend.jsonl"
CALL_LOG = OUT / "argon_calls.jsonl"
FAIL_LOG = OUT / "argon_failures.jsonl"
SPEED_FILE = OUT / "argon_speed.json"
PREREG = ROOT / "paper_nc/notes/prereg_frontier_span.md"
PROJECTIONS = OUT / "projections.json"
BRANCH = "claude/magical-franklin-qeyo7j"

ARGON = "gemini-4-argon"              # Gemini API (generativelanguage.googleapis.com), the model of check A
ARGON_PRICE = (2.0, 10.0)             # US$ per million input / output tokens (reasoning billed as output), read 2026-11-06
ARGON_BUDGET = 32768                  # the model's output limit on the Gemini API (models.get outputTokenLimit)
CHEAP = "gemini-2.5-flash-lite"
STORED_ARGON = "or/google/gemini-4-argon"   # check A's Argon (OpenRouter), experiments/nc/strong_checks/span
SEEDS = (0, 1, 2)
PILOT_SEED = 7
WORLDS = ("simple", "complex")
HARD_CAP = 270.0                      # raised from US$200 by the coordinating session (amendment A1)
SAFETY = 1.25
ARGON_TIMEOUT_S = 900.0               # a call that does not return in 900 s three times in a row failed at the limit
ARGON_TIMEOUTS = 3
OPERATIONAL_RETRIES = 30              # 429 / 5xx / network errors: retried with backoff, then the episode fails

# arms: (arm, mode, worlds, sizes, design, model); amendment A1: the scaled hierarchy S replaces the two-level arm H and
# the optional arm X (Argon threshold2) is dropped; Mosaic with contact relay and fade 10 (Mc) joins the comparators
SCALED = "scaled"                     # the scaled hierarchy: two levels up to 256 drones, three levels from 512
ARMS = {
    "A": ("tb", WORLDS, (128, 256, 512, 1024), "hierarchy", ARGON),
    "S": ("tb", ("complex",), (128, 256, 512, 1024), SCALED, ARGON),
    "T": ("tb", WORLDS, (256, 512, 1024), "threshold2-v2", CHEAP),
    "Mc": ("tb", WORLDS, (8, 32, 64, 128, 256, 512, 1024), FS.MOSAIC_CF, CHEAP),
    "M": ("tb", WORLDS, (256,), "roost-v1", CHEAP),
    "RA": ("rt", ("simple",), (128, 256, 512), "hierarchy", ARGON),
    "RT": ("rt", ("simple",), (128, 256, 512), "threshold2-v2", CHEAP),
}
END_ARMS = {"SS": ("tb", ("simple",), (128, 256, 512, 1024), SCALED, ARGON)}   # only if money is left at the end
PILOT = [("A", "complex", 256), ("A", "complex", 512), ("A", "complex", 1024), ("H", "complex", 256),
         ("T", "complex", 1024)]
PILOT_DESIGN = {"H": "hierarchy2"}


def design_of(arm: str, n: int) -> str:
    """The design an arm runs at size n (the scaled hierarchy: two levels at 128 and 256 drones, three from 512)."""
    d = (ARMS.get(arm) or END_ARMS[arm])[3]
    if d == SCALED:
        return "hierarchy2" if n <= 256 else FS.THREE
    return d


def depth_of(design: str) -> int:
    return {"hierarchy": 1, "hierarchy2": 2, FS.THREE: 3}.get(design, 0)

# The cap rule (prereg section 6, as amended in A1): cut steps in the registered order; step k drops the entries of every
# step <= k. P2's three complex-world seeds of the flat arm (and its comparators) are never cut.
CUTS = [
    ("full plan", lambda e: False),
    ("Mosaic (network) at 256 drones", lambda e: e["arm"] == "M"),
    ("real time, seed 2", lambda e: e["mode"] == "rt" and e["seed"] == 2),
    ("seed 2 at 1,024 drones in the simple world", lambda e: e["n"] == 1024 and e["world"] == "simple" and e["seed"] == 2),
    ("seed 1 at 1,024 drones in the simple world", lambda e: e["n"] == 1024 and e["world"] == "simple" and e["seed"] == 1),
    ("the scaled hierarchy's seed 2 at 1,024 drones", lambda e: e["arm"] == "S" and e["n"] == 1024 and e["seed"] == 2),
    ("the 128-drone Gemini API anchors (the stored check-A episodes are used instead)",
     lambda e: e["arm"] == "A" and e["n"] == 128),
    ("the scaled hierarchy's seed 1 at 1,024 drones", lambda e: e["arm"] == "S" and e["n"] == 1024 and e["seed"] == 1),
    ("real time, seed 1", lambda e: e["mode"] == "rt" and e["seed"] == 1),
    ("the scaled hierarchy's seed 2 at 128-512 drones", lambda e: e["arm"] == "S" and e["seed"] == 2),
]
CUTS_REGISTERED = [   # the cut order registered in f745535, superseded by amendment A1 (kept for the record)
    ("full plan", lambda e: False),
    ("optional: threshold2 with Gemini 4 Argon (X)", lambda e: e["arm"] == "X"),
    ("optional: the two-level coordinator at 1,024 drones", lambda e: e["arm"] == "H" and e["n"] == 1024),
    ("the coupled world (not in the plan: no hotspot layout beyond 64 drones)", lambda e: False),
    ("seed 2 at 1,024 drones in the simple world", lambda e: e["n"] == 1024 and e["world"] == "simple" and e["seed"] == 2),
    ("seed 1 at 1,024 drones in the simple world", lambda e: e["n"] == 1024 and e["world"] == "simple" and e["seed"] == 1),
    ("Mosaic at 256 drones in the simple world", lambda e: e["arm"] == "M" and e["world"] == "simple"),
    ("Mosaic at 256 drones in the complex world", lambda e: e["arm"] == "M"),
    ("the two-level coordinator, seed 2", lambda e: e["arm"] == "H" and e["seed"] == 2),
    ("real time, seed 2", lambda e: e["mode"] == "rt" and e["seed"] == 2),
    ("seed 2 at 1,024 drones in the complex world", lambda e: e["n"] == 1024 and e["seed"] == 2),
    ("the 128-drone Gemini API anchors (the stored check-A episodes are used instead)",
     lambda e: e["arm"] == "A" and e["n"] == 128),
]


# ----------------------------------------------------------------------------- plan
def entries(arms=None, stage: str = "main") -> list:
    out = []
    if stage == "pilot":
        for arm, w, n in PILOT:
            mode, m = "tb", (CHEAP if arm == "T" else ARGON)
            d = PILOT_DESIGN.get(arm) or design_of(arm, n)
            out.append({"arm": arm, "mode": mode, "world": w, "n": n, "design": d, "model": m, "seed": PILOT_SEED,
                        "stage": "pilot"})
        return out
    table = dict(ARMS, **END_ARMS) if stage == "end" else ARMS
    for arm in arms or table:
        mode, worlds, sizes, _, m = table[arm]
        for w in worlds:
            for n in sizes:
                for s in SEEDS:
                    out.append({"arm": arm, "mode": mode, "world": w, "n": n, "design": design_of(arm, n), "model": m,
                                "seed": s, "stage": "main"})
    return out


def step_entries(step: int, arms=None) -> list:
    """The main plan after cut step `step` (0 = the full plan)."""
    es = entries(arms)
    for k in range(1, step + 1):
        es = [e for e in es if not CUTS[k][1](e)]
    return es


def job_of(e: dict) -> tuple:
    return ("rescue", e["world"], e["n"], e["design"], e["model"], e["seed"])


def ep_path(e: dict) -> Path:
    root = (PILOT_OUT / ("span" if e["mode"] == "tb" else "realtime")) if e["stage"] == "pilot" else \
        (TB_OUT if e["mode"] == "tb" else RT_OUT)
    return root / "rescue" / e["model"].replace("/", "_") / f"{e['world']}-{e['n']}" / e["design"] / f"s{e['seed']}.json"


def done(e: dict) -> bool:
    return ep_path(e).exists()


# ----------------------------------------------------------------------------- ledger
_lock = threading.Lock()


def ledger_rows(path: Path = None) -> list:
    p = path or LEDGER
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def ledger_write(row: dict, path: Path = None):
    p = path or LEDGER
    with _lock:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a") as fh:
            fh.write(json.dumps(dict(row, t=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))) + "\n")


def ledger_total(path: Path = None, exclude_proc: str = None) -> float:
    """Spend so far (US$, uncached calls at list price): engineering rows plus, per process, the larger of its latest
    client total (checkpoint or process row) and the sum of its episode rows. A process that died mid-episode is counted
    up to its last checkpoint (at most 60 s old)."""
    tot, client, eps = 0.0, {}, {}
    for r in ledger_rows(path):
        if r.get("row") == "check":
            tot += float(r.get("api_usd", 0.0))
        elif r.get("row") in ("checkpoint", "process") and r.get("proc") != exclude_proc:
            client[r["proc"]] = max(client.get(r["proc"], 0.0), float(r.get("client_api_usd", 0.0)))
        elif r.get("row") == "episode" and r.get("proc") != exclude_proc:
            eps[r["proc"]] = eps.get(r["proc"], 0.0) + float(r.get("api_usd", 0.0))
    return tot + sum(max(client.get(p, 0.0), eps.get(p, 0.0)) for p in set(client) | set(eps))


def list_cost(model: str, prompt_tokens: float, output_tokens: float) -> float:
    from natureswarm.llm import PRICES_PER_M
    p = ARGON_PRICE if model == ARGON else PRICES_PER_M[model]
    return (prompt_tokens * p[0] + output_tokens * p[1]) / 1e6


def list_price(model: str) -> tuple:
    from natureswarm.llm import PRICES_PER_M
    return ARGON_PRICE if model == ARGON else PRICES_PER_M[model]


def register_price():
    """The Gemini API client prices calls from marsi/llm.py PRICES_PER_M, which does not list Gemini 4 Argon."""
    from natureswarm import llm
    llm.PRICES_PER_M.setdefault(ARGON, ARGON_PRICE)


# ----------------------------------------------------------------------------- clients
class Router:
    """One LLMClient per model: Gemini 4 Argon with one attempt per request (ArgonGuard retries) and a 900-s timeout;
    Gemini 2.5 Flash-Lite with the span study's client settings (180 s, 30 retries)."""

    def __init__(self, concurrency: int = 96, use_cache: bool = True, argon_concurrency: int = 16, cheap_retries: int = 30):
        from natureswarm.llm import LLMClient, Stats
        register_price()
        cache = ".cache/llm" if use_cache else None
        self.argon = LLMClient(max_concurrency=argon_concurrency, timeout_s=ARGON_TIMEOUT_S, max_retries=0, cache_dir=cache,
                               use_cache=use_cache)
        self.cheap = LLMClient(max_concurrency=concurrency, timeout_s=180, max_retries=cheap_retries, cache_dir=cache,
                               use_cache=use_cache)
        self.stats = Stats()            # not used for spend; spend() sums the two clients

    def generate(self, model, user, system=None, **kw):
        return (self.argon if model == ARGON else self.cheap).generate(model, user, system, **kw)

    def spend(self) -> dict:
        a, b = self.argon.stats.snapshot()["total"], self.cheap.stats.snapshot()["total"]
        return {k: float(a.get(k, 0.0)) + float(b.get(k, 0.0)) for k in set(a) | set(b)}


class CallLog:
    """Appends one row per Gemini 4 Argon call (prompt, visible output and reasoning tokens, finish reason, latency,
    cache hit, cost, reply budget, cached prompt tokens are not reported by the client). It changes nothing about the
    call."""

    def __init__(self, client, path: Path = CALL_LOG, proc: str = ""):
        self.client, self.stats, self.path, self.proc = client, client.stats, path, proc
        self._lk = threading.Lock()

    def generate(self, model, user, system=None, **kw):
        r = self.client.generate(model, user, system, **kw)
        if model == ARGON:
            row = {"model": model, "prompt_tokens": int(r.prompt_tokens), "output_tokens": int(r.output_tokens),
                   "reasoning_tokens": int(r.thought_tokens), "finish": str(r.finish_reason or ""),
                   "latency_s": round(float(r.latency_s), 3), "cached": bool(r.cached), "cost_usd": float(r.cost_usd),
                   "max_tokens": int(kw.get("max_output_tokens", 0)), "seed": int(kw.get("seed", 0)),
                   "idle": len(re.findall(r"^DRONE \d+: <option number>", user, flags=re.M)),
                   "proc": self.proc}
            with self._lk:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
        return r


def classify(err: str) -> str:
    """'limit' (HTTP 400: the request exceeds what the API accepts), 'timeout' (no reply within the timeout, or HTTP
    504 deadline exceeded) or 'operational' (429, other 5xx, network errors)."""
    if "HTTP 400" in err:
        return "limit"
    if "HTTP 504" in err or "Timeout" in err or "timed out" in err:
        return "timeout"
    return "operational"


class ArgonGuard:
    """The registered rule for calls that fail at the API's own limits (prereg section 4.3): a Gemini 4 Argon call that
    the API rejects as invalid (HTTP 400) or that does not return within ARGON_TIMEOUT_S on ARGON_TIMEOUTS consecutive
    attempts is recorded as failed at the limit; the episode goes on as if the reply had no readable order. Rate limits,
    other server errors and network errors are retried (OPERATIONAL_RETRIES times with backoff), then the episode fails
    and is rerun later (finished calls come from the cache)."""

    def __init__(self, client, path: Path = FAIL_LOG, proc: str = ""):
        self.client, self.stats, self.path, self.proc = client, client.stats, path, proc
        self.failures = 0

    def generate(self, model, user, system=None, **kw):
        if model != ARGON:
            return self.client.generate(model, user, system, **kw)
        from natureswarm.llm import LLMError, LLMResponse
        timeouts, ops, last = 0, 0, ""
        while True:
            try:
                return self.client.generate(model, user, system, **kw)
            except LLMError as e:
                last = str(e)
                kind = classify(last)
                if kind == "operational":
                    ops += 1
                    if ops > OPERATIONAL_RETRIES:
                        raise
                    time.sleep(min(60.0, 2 ** min(ops, 6)) + random.uniform(0, 1))
                    continue
                if kind == "timeout":
                    timeouts += 1
                    if timeouts < ARGON_TIMEOUTS:
                        continue
                self.failures += 1
                row = {"kind": kind, "error": last[:500], "seed": int(kw.get("seed", 0)),
                       "idle": len(re.findall(r"^DRONE \d+: <option number>", user, flags=re.M)),
                       "prompt_chars": len(user) + len(system or ""), "proc": self.proc,
                       "t": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
                with _lock:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    with open(self.path, "a") as fh:
                        fh.write(json.dumps(row) + "\n")
                return LLMResponse(text="", model=model, prompt_tokens=0, output_tokens=0, thought_tokens=0,
                                   latency_s=0.0, cached=False, finish_reason=f"API_{kind.upper()}", cost_usd=0.0)


def make_client(concurrency: int = 96, proc: str = "", use_cache: bool = True, argon_concurrency: int = 16,
                cheap_retries: int = 30):
    router = Router(concurrency, use_cache, argon_concurrency, cheap_retries)
    return ArgonGuard(CallLog(router, proc=proc), proc=proc), router


# ----------------------------------------------------------------------------- engine settings
_SR_SETTINGS = SR.engine_settings


def engine_settings(env: str, model: str) -> dict:
    """The span runner's settings; Gemini 4 Argon calls get the model's output limit as their reply budget, so that no
    reply is cut off by this study's settings (the span rule's budget, 2,000 + 40 tokens per idle drone, would exceed
    the limit from 769 idle drones on and leaves less room for reasoning at large prompts)."""
    st = dict(_SR_SETTINGS(env, model))
    if model == ARGON:
        st["max_output_tokens"] = ARGON_BUDGET
    return st


def bind(stage: str):
    """Point the span runner at this study (in main() only): output directory, engine settings and the world module
    (rescueenv/frontier_span.py FrontierWorlds: span.py's make() with the three-level coordinator and Mosaic with contact
    relay and fade 10 added)."""
    SR.OUT = (PILOT_OUT / "span") if stage == "pilot" else TB_OUT
    SR.engine_settings = engine_settings
    SR.RS = FS.FrontierWorlds()


# ----------------------------------------------------------------------------- span measure (amendment A1)
SPAN_OUT = OUT / "spanmeter"
_REPORT = re.compile(r"^- (drone|group|cluster) \d+", re.M)
_ORDER = re.compile(r"^(DRONE|GROUP|CLUSTER) \d+: <option", re.M)


def call_kind(user: str) -> str:
    o = {m.group(1) for m in _ORDER.finditer(user)}
    if "DRONE" in o:
        return "group" if "You coordinate group" in user else "coordinator"
    if "GROUP" in o and "You are the coordinator of cluster" in user:
        return "cluster"
    if o:
        return "top"
    return "drone"


class SpanMeter:
    """Per-episode client wrapper: per kind of agent (coordinator, group, cluster, top, drone), the calls, the largest
    number of direct reports read in one prompt (lines '- drone k', '- group k', '- cluster k') and of orders written
    in one reply's request (lines 'DRONE k:', 'GROUP k:', 'CLUSTER k:'), and the prompt tokens. It changes nothing
    about the call."""

    def __init__(self, client):
        self.client, self.stats = client, client.stats
        self.by = {}
        self._lk = threading.Lock()

    def generate(self, model, user, system=None, **kw):
        r = self.client.generate(model, user, system, **kw)
        k, nr, no = call_kind(user), len(_REPORT.findall(user)), len(_ORDER.findall(user))
        with self._lk:
            b = self.by.setdefault(k, {"calls": 0, "max_reports": 0, "max_orders": 0, "prompt_tokens": 0})
            b["calls"] += 1
            b["max_reports"] = max(b["max_reports"], nr)
            b["max_orders"] = max(b["max_orders"], no)
            b["prompt_tokens"] += int(r.prompt_tokens)
        return r


def span_path(e: dict) -> Path:
    return SPAN_OUT / e["stage"] / e["mode"] / e["model"] / f"{e['world']}-{e['n']}" / e["design"] / f"s{e['seed']}.json"


# ----------------------------------------------------------------------------- real-time episodes
class SpanTimedEngine(SR.SpanEngine, TimedEngine):
    """The span runner's recording engine on the realistic layer's timed engine: each decision keeps its token counts
    and simulated latency (TimedEngine), and the episode keeps the span runner's per-call rows and prompt samples."""


def argon_speed_fixed() -> tuple:
    if not SPEED_FILE.exists():
        raise SystemExit("Argon's call speed is not fixed yet: run `speed --write` after the turn-based episodes")
    s = json.loads(SPEED_FILE.read_text())
    return (s["overhead"], s["prefill"], s["decode"])


def rt_constraints(model: str) -> Constraints:
    """Latency only (the base network reaches every drone): Argon at its measured speed (argon_speed.json, fixed by
    the registered rule before the real-time stage), Gemini 2.5 Flash-Lite at the realistic study's registered speed."""
    if model == ARGON:
        return Constraints("latency", latency=True, network=False, speed=argon_speed_fixed())
    return Constraints("latency", latency=True, network=False)


def rt_episode(e: dict, client, constraints: Constraints = None) -> dict:
    p = ep_path(e)
    if p.exists():
        return json.loads(p.read_text())
    w, n, d, m, s = e["world"], e["n"], e["design"], e["model"], e["seed"]
    st = engine_settings("rescue", m)
    c = constraints or rt_constraints(m)
    eng = SpanTimedEngine(client, m, temperature=0.7, base_seed=s, constraints=c, **st)
    t0 = time.time()
    res = FS.make_rt(w, n, d, eng, s, constraints=c).run()
    rec = {"env": "rescue", "world": w, "n": n, "design": d, "model": m, "seed": s, "result": res, "llm": eng.stats(),
           "engine": st, "calls": eng.rec.rows if eng.rec else [],
           "api": ({"cost_usd": round(eng.rec.api_cost, 6), "calls": eng.rec.api_calls, "cached": eng.rec.cached}
                   if eng.rec else None),
           "wall_s": round(time.time() - t0, 1), "mode": "realtime",
           "constraints": {"name": c.name, "latency": c.latency, "network": c.network, "tick_s": c.tick_s,
                           "speed": list(speed_of(c, m))},
           "timing": eng.timing}
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    with open(p.with_suffix(".logs.jsonl"), "w") as fh:
        for row in eng.samples:
            fh.write(json.dumps({"sample": True, **row}) + "\n")
        for row in eng.log:
            fh.write(json.dumps(row, default=str) + "\n")
    tmp.rename(p)
    return rec


def episode(e: dict, client) -> dict:
    meter = SpanMeter(client)
    if e["mode"] == "rt":
        rec = rt_episode(e, meter)
    else:
        want = (PILOT_OUT / "span") if e["stage"] == "pilot" else TB_OUT
        assert SR.OUT == want and SR.engine_settings is engine_settings and isinstance(SR.RS, FS.FrontierWorlds), \
            "bind() the span runner first"
        rec = SR.episode(job_of(e), meter)
    if meter.by:
        p = span_path(e)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"depth": depth_of(e["design"]), "by_kind": meter.by}))
    return rec


# ----------------------------------------------------------------------------- running with the cap
RESERVE_DEFAULT = {(FS.THREE, 512): 16.0, (FS.THREE, 1024): 32.0, (FS.MOSAIC_CF, 8): 0.05, (FS.MOSAIC_CF, 32): 0.15,
                   (FS.MOSAIC_CF, 64): 0.3, (FS.MOSAIC_CF, 128): 0.6, (FS.MOSAIC_CF, 256): 1.2, (FS.MOSAIC_CF, 512): 2.5,
                   (FS.MOSAIC_CF, 1024): 5.0, ("hierarchy", 128): 1.5, ("hierarchy", 256): 3.0, ("hierarchy", 512): 6.0,
                   ("hierarchy", 1024): 12.0, ("hierarchy2", 128): 4.0, ("hierarchy2", 256): 8.0,
                   ("hierarchy2", 512): 16.0, ("hierarchy2", 1024): 32.0, ("threshold2-v2", 128): 0.5,
                   ("threshold2-v2", 256): 0.8, ("threshold2-v2", 512): 1.5, ("threshold2-v2", 1024): 3.0,
                   ("roost-v1", 256): 5.0}


def reserve(e: dict) -> float:
    """US$ held for an episode in flight: 1.5 x its projected cost once projections.json has the pilot-based
    projection, else the defaults above (Argon threshold2: 10 x the Flash-Lite value)."""
    key = (e["design"], e["n"])
    if PROJECTIONS.exists():
        pj = json.loads(PROJECTIONS.read_text()).get("cost", {}).get("per_episode", {})
        k = f"{e['arm']}|{e['world']}|{e['n']}"
        if k in pj:
            return 1.5 * float(pj[k])
    return RESERVE_DEFAULT.get(key, 3.0)


def run_entries(es: list, client, router, proc: str, parallel: int, cap: float = HARD_CAP,
                budget: float = None) -> tuple:
    """Run the entries (largest teams first; finished ones are loaded); stop starting episodes when the ledger total of
    the other processes (re-read before every episode) plus this process's client spend plus the reserves of its
    episodes in flight would exceed `cap`, or when this process's own spend plus its reserves would exceed `budget`
    (its share of the cap when several processes run at once)."""
    state = {"reserved": 0.0, "ran": 0, "failed": 0, "stopped": 0}
    lk = threading.Lock()
    stop = threading.Event()

    def live() -> float:
        return float(router.spend().get("api_cost_usd", 0.0))

    def checkpoint():
        while not stop.wait(60.0):
            ledger_write({"row": "checkpoint", "proc": proc, "client_api_usd": round(live(), 6)})

    threading.Thread(target=checkpoint, daemon=True).start()

    def one(e):
        if done(e):
            return json.loads(ep_path(e).read_text())
        hold = reserve(e)
        others = ledger_total(exclude_proc=proc)
        with lk:
            mine = live() + state["reserved"] + hold
            if others + mine > cap or (budget is not None and mine > budget):
                state["stopped"] += 1
                raise RuntimeError(f"cap ${cap:.2f} / budget {budget}: other processes ${others:.3f} + process "
                                   f"${live():.3f} + held ${state['reserved']:.2f} + ${hold:.2f}")
            state["reserved"] += hold
        t0 = time.time()
        try:
            rec = episode(e, client)
        finally:
            with lk:
                state["reserved"] -= hold
        C = rec.get("calls") or []
        api = (rec.get("api") or {}).get("cost_usd", 0.0)
        lst = list_cost(e["model"], sum(c[3] for c in C), sum(c[4] for c in C))
        res = rec["result"]
        ledger_write({"row": "episode", "proc": proc, "stage": e["stage"], "arm": e["arm"], "mode": e["mode"],
                      "model": e["model"], "world": e["world"], "n": e["n"], "design": e["design"], "seed": e["seed"],
                      "api_usd": round(api, 6), "list_usd": round(lst, 6), "calls": len(C),
                      "prompt_tokens": sum(c[3] for c in C), "output_tokens": sum(c[4] for c in C),
                      "truncated": sum(1 for c in C if c[5] in ("MAX_TOKENS", "length")),
                      "api_failures": sum(1 for c in C if str(c[5]).startswith("API_")),
                      "wall_s": rec.get("wall_s"), "score": res["score"],
                      "wait_share": (res.get("realtime") or {}).get("wait_share")})
        with lk:
            state["ran"] += 1
        print(f"[{e['stage']}] {e['arm']} {e['world']}-{e['n']} {e['design']} {e['model']} s{e['seed']} "
              f"score={res['score']:.3f} calls={len(C)} api=${api:.3f} list=${lst:.3f} wall={time.time() - t0:.0f}s "
              f"spent=${ledger_total(exclude_proc=proc) + live():.3f}", flush=True)
        return rec

    es = sorted(es, key=lambda e: (-e["n"] * (3 if e["model"] == ARGON else 1), e["arm"], e["world"], e["seed"]))
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {ex.submit(one, e): e for e in es}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as ex_:  # noqa: BLE001 - report and continue
                state["failed"] += 1
                e = futs[f]
                print("FAILED", e["arm"], e["world"], e["n"], e["design"], e["seed"], type(ex_).__name__,
                      str(ex_)[:300], flush=True)
                if not str(ex_).startswith("cap "):
                    traceback.print_exc()
    stop.set()
    snap = router.spend()
    ledger_write({"row": "process", "proc": proc, "episodes_run": state["ran"], "failed": state["failed"],
                  "stopped_by_cap": state["stopped"], "client_api_usd": round(float(snap.get("api_cost_usd", 0.0)), 6),
                  "client_calls": snap.get("calls", 0), "client_cache_hits": snap.get("cache_hits", 0),
                  "client_prompt_tokens": snap.get("prompt_tokens", 0),
                  "client_output_tokens": snap.get("output_tokens", 0),
                  "client_reasoning_tokens": snap.get("thought_tokens", 0),
                  "api_limit_failures": getattr(client, "failures", 0)})
    return state


# ----------------------------------------------------------------------------- dry run (no model call)
def dry(sizes, designs, worlds=("complex",), out: Path = OUT / "dry_run.json"):
    """Rule-based episodes (scripts/nc_span_run.py dry_policy) through the registered code path: the simulator's wall
    time and the prompts (characters, orders per coordinator call) at each size."""
    res = json.loads(out.read_text()) if out.exists() else {}
    for w in worlds:
        for n in sizes:
            for d in designs:
                k = f"{w}|{n}|{d}"
                if k in res:
                    continue
                rows = []
                t0 = time.time()
                rec = SR.episode(("rescue", w, n, d, "dry", 0), None, policy=SR.dry_policy(rows))
                coord = [r for r in rows if r[0] < 0]
                drone = [r for r in rows if r[0] >= 0]
                res[k] = {"wall_s": round(time.time() - t0, 1), "calls": len(rows), "coord_calls": len(coord),
                          "coord_chars_mean": round(sum(r[1] for r in coord) / max(1, len(coord))),
                          "coord_chars_max": max([r[1] for r in coord] or [0]),
                          "coord_orders_max": max([r[2] for r in coord] or [0]),
                          "drone_chars_mean": round(sum(r[1] for r in drone) / max(1, len(drone))),
                          "chars": sum(r[1] for r in rows), "score": rec["result"]["score"]}
                print(k, res[k], flush=True)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(res, indent=1))
    return res


# ----------------------------------------------------------------------------- engineering calls (no episode)
CALIB_SOURCE = "experiments/nc/span/rescue/gemini-3.1-flash-lite/simple-{n}/hierarchy/s0.logs.jsonl"
CALIB_CELLS = ((8, 10), (32, 10), (128, 10), (128, 0))      # check A's calibration prompts (strong checks section 1.2)


def calib_prompts() -> list:
    out = []
    for n, tick in CALIB_CELLS:
        rows = [json.loads(x) for x in (ROOT / CALIB_SOURCE.format(n=n)).read_text().splitlines() if x.strip()]
        s = [r for r in rows if r.get("sample") and r["agent"] < 0 and r["tick"] == tick][0]
        out.append({"n": n, "tick": tick, "system": s["system"], "prompt": s["prompt"], "source": "check A"})
    return out


def tick0_prompt(world: str, n: int, seed: int = 0) -> dict:
    """The coordinator's tick-0 prompt of a span world (every drone idle; nothing reported yet), from a rule-based run of
    the first tick only."""
    captured = {}

    class _Stop(Exception):
        pass

    def pol(d, rng):
        if d.agent < 0 and "prompt" not in captured:
            captured.update(system=d.system, prompt=d.prompt)
        raise _Stop

    eng = SR.SpanEngine(None, "dry", temperature=0.7, base_seed=seed, policy=pol, max_output_tokens=700)
    m = RS.make(world, n, "hierarchy", eng, seed)
    try:
        m.step(0)
    except _Stop:
        pass
    return {"n": n, "tick": 0, "system": captured["system"], "prompt": captured["prompt"], "source": f"{world} seed {seed}"}


def stream_call(model: str, system: str, user: str, max_tokens: int, seed: int) -> dict:
    """One streaming call (generateContent with server-sent events): time to the first streamed chunk, total time and
    the usage of the last chunk. The key is read from the environment or .env and never printed."""
    import requests
    from natureswarm.llm import API_ROOT, _ca_bundle, load_api_key
    body = {"contents": [{"role": "user", "parts": [{"text": user}]}],
            "systemInstruction": {"parts": [{"text": system}]},
            "generationConfig": {"temperature": 0.7, "seed": seed, "maxOutputTokens": max_tokens}}
    url = f"{API_ROOT}/{model}:streamGenerateContent?alt=sse"
    t0 = time.time()
    first, usage, finish, text = None, {}, "", []
    with requests.post(url, json=body, headers={"x-goog-api-key": load_api_key()}, stream=True,
                       timeout=ARGON_TIMEOUT_S, verify=_ca_bundle()) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            if first is None:
                first = time.time() - t0
            ch = json.loads(line[5:])
            usage = ch.get("usageMetadata") or usage
            c = (ch.get("candidates") or [{}])[0]
            finish = c.get("finishReason", finish)
            for p in (c.get("content") or {}).get("parts") or []:
                if not p.get("thought"):
                    text.append(p.get("text", ""))
    total = time.time() - t0
    return {"ttft_s": round(first or total, 3), "total_s": round(total, 3), "finish": finish,
            "prompt_tokens": int(usage.get("promptTokenCount", 0) or 0),
            "output_tokens": int(usage.get("candidatesTokenCount", 0) or 0),
            "reasoning_tokens": int(usage.get("thoughtsTokenCount", 0) or 0), "text": "".join(text)}


def engineer(big=((1024, "complex"), (512, "complex"))):
    """Before any episode: (i) check A's four calibration prompts with Gemini 4 Argon on the Gemini API (the provider
    differs from check A's OpenRouter route), streamed, to compare reasoning tokens and to measure time to first token
    and decode speed; (ii) the tick-0 coordinator prompts of 1,024 and 512 drones (every drone idle): context, output
    limit and latency at the largest prompts. No cache; seed 987654; ledger rows "check"."""
    register_price()
    rows = []
    prompts = calib_prompts() + [tick0_prompt(w, n) for n, w in big]
    for c in prompts:
        idle = [int(x) for x in re.findall(r"^DRONE (\d+): <option number>", c["prompt"], flags=re.M)]
        r = stream_call(ARGON, c["system"], c["prompt"], ARGON_BUDGET, 987654)
        orders = dict(re.findall(r"DRONE (\d+):\s*(\d+)", r["text"]))
        cost = list_cost(ARGON, r["prompt_tokens"], r["output_tokens"] + r["reasoning_tokens"])
        row = {"row": "check", "stage": "engineering", "model": ARGON, "n": c["n"], "tick": c["tick"],
               "source": c["source"], "budget": ARGON_BUDGET, "idle": len(idle), "prompt_chars": len(c["prompt"]) + len(c["system"]),
               "prompt_tokens": r["prompt_tokens"], "output_tokens": r["output_tokens"],
               "reasoning_tokens": r["reasoning_tokens"], "finish": r["finish"], "ttft_s": r["ttft_s"],
               "latency_s": r["total_s"], "orders_read": sum(1 for a in idle if str(a) in orders),
               "api_usd": round(cost, 6), "list_usd": round(cost, 6)}
        ledger_write(row)
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


# ----------------------------------------------------------------------------- Argon's call speed (real-time arm)
PREFILL_COMMON = 18300.0


def argon_speed(path: Path = CALL_LOG, model: str = ARGON, procs=None) -> dict:
    """The registered rule of the information-load study (scripts/nc_info_load_run.py argon_speed, after
    registrations/prereg_realistic.md): over the uncached calls, the median regression of latency (s) on prompt tokens
    and output tokens (visible and reasoning); overhead = intercept, decode = 1 / output coefficient; prefill = 1 /
    prompt coefficient when that coefficient is positive and its 95% interval excludes 0, otherwise the common 18,300
    tokens/s with overhead and decode refitted on latency - prompt / 18,300."""
    import numpy as np
    import statsmodels.api as sm
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r["model"] == model and not r["cached"] and r.get("finish", "") != ""
            and (procs is None or r.get("proc") in procs)]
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


def raw_coordinator_keys() -> set:
    """(call seed, prompt tokens) of every Gemini 4 Argon raw-coordinator call in the finished turn-based episodes of this
    study (pilot and arm A), to select those calls from the call log (which also holds two-level calls)."""
    from natureswarm.natureenv.common import stable_seed
    keys = set()
    for root in (PILOT_OUT / "span", TB_OUT):
        for f in sorted(root.glob(f"rescue/{ARGON}/*/hierarchy/s*.json")):
            r = json.loads(f.read_text())
            for c in r.get("calls") or []:
                if c[2] == -1:
                    keys.add((stable_seed(int(r["seed"]), -1, c[1]) % (2 ** 31), int(c[3])))
    return keys


def speed_rows_path(out: Path = OUT / "argon_speed_calls.jsonl") -> Path:
    """The call-log rows of the raw-coordinator calls (the rows the speed rule is applied to)."""
    keys = raw_coordinator_keys()
    rows = [x for x in CALL_LOG.read_text().splitlines() if x.strip()]
    keep = [x for x in rows if (json.loads(x)["seed"], json.loads(x)["prompt_tokens"]) in keys]
    out.write_text("\n".join(keep) + "\n")
    return out


def end_entries(cap: float = HARD_CAP) -> list:
    """Amendment A1: the scaled hierarchy in the simple world runs only with money left at the end of the plan, seed by
    seed (0, 1, 2), each seed only if the ledger total plus 1.25 times the projected cost of the seeds funded so far
    stays within the cap (projection: the complex world's measured cost of the same sizes)."""
    import numpy as np
    spent, out = ledger_total(), []
    cost = {}
    for r in ledger_rows():
        if r.get("row") == "episode" and r.get("stage") == "main" and r.get("arm") == "S":
            cost.setdefault(r["n"], []).append(float(r["list_usd"]))
    per_seed = sum(float(np.mean(v)) for v in cost.values()) if len(cost) == 4 else float("inf")
    funded = 0.0
    for s in SEEDS:
        es = [e for e in entries(["SS"], stage="end") if e["seed"] == s]
        todo = [e for e in es if not done(e)]
        need = per_seed * len(todo) / max(1, len(es))
        if spent + SAFETY * (funded + need) <= cap:
            funded += need
            out += es
    return out


# ----------------------------------------------------------------------------- registration gate
def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def registered() -> tuple:
    """(ok, why): the pre-registration and projections.json are committed, unchanged from HEAD and on the remote
    branch."""
    for p in (PREREG, PROJECTIONS):
        rel = str(p.relative_to(ROOT))
        if not p.exists():
            return False, f"{rel} is missing"
        if git("status", "--porcelain", "--", rel):
            return False, f"{rel} has uncommitted changes"
        c = git("log", "-1", "--format=%H", "--", rel)
        if not c:
            return False, f"{rel} is not committed"
        if f"origin/{BRANCH}" not in git("branch", "-r", "--contains", c):
            return False, f"{rel} ({c[:7]}) is not pushed to origin/{BRANCH}"
    return True, "ok"


# ----------------------------------------------------------------------------- main
def status():
    print(f"ledger total ${ledger_total():.3f}")
    for stage in ("pilot", "main"):
        es = entries(stage=stage)
        by = {}
        for e in es:
            k = (e["arm"], e["world"], e["n"])
            d = by.setdefault(k, [0, 0])
            d[0] += 1
            d[1] += int(done(e))
        for k, (a, b) in sorted(by.items()):
            print(f"  {stage:5s} {k[0]:2s} {k[1]:8s} N={k[2]:5d} {b}/{a}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "engineer", "pilot", "project", "run", "end", "speed", "status", "plan"])
    ap.add_argument("--arms", default="")
    ap.add_argument("--sizes", default="")
    ap.add_argument("--designs", default="hierarchy,threshold2-v2,roost-v1,hierarchy2")
    ap.add_argument("--worlds", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument("--argon-concurrency", type=int, default=16)
    ap.add_argument("--cheap-retries", type=int, default=30, help="retries of Gemini 2.5 Flash-Lite calls (rate limits)")
    ap.add_argument("--cap", type=float, default=HARD_CAP)
    ap.add_argument("--budget", type=float, default=None, help="this process's own spend limit (US$)")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--dry-out", default="", help="dry: file name under experiments/nc/frontier_span")
    a = ap.parse_args()
    if a.cmd == "status":
        return status()
    if a.cmd == "dry":
        SR.engine_settings = engine_settings
        SR.RS = FS.FrontierWorlds()
        dry([int(x) for x in (a.sizes or "256,512,1024").split(",")], a.designs.split(","),
            tuple(a.worlds.split(",")) if a.worlds else ("complex",), out=OUT / (a.dry_out or "dry_run.json"))
        return
    if a.cmd == "engineer":
        engineer()
        return
    if a.cmd == "speed":
        sp = argon_speed(speed_rows_path())
        print(json.dumps(sp, indent=1))
        if a.write:
            if SPEED_FILE.exists():
                raise SystemExit(f"{SPEED_FILE} exists; it is fixed once")
            SPEED_FILE.write_text(json.dumps(dict(sp, fixed_at=dt.datetime.now(dt.timezone.utc).isoformat(
                timespec="seconds")), indent=1))
        return
    if a.cmd in ("project", "plan"):
        import nc_frontier_span as AN
        AN.print_projection(a.step)
        return
    proc = f"{a.cmd}-{os.getpid()}"
    if a.cmd == "pilot":
        bind("pilot")
        es = entries(stage="pilot")
    else:
        ok, why = registered()
        if not ok:
            raise SystemExit(f"the main stage needs the committed and pushed registration: {why}")
        if a.step is None and a.cmd == "run":
            raise SystemExit("--step (the cap rule's step, from `project`) is required")
        bind("main")
        if a.cmd == "end":
            es = end_entries(a.cap)
        else:
            es = step_entries(a.step, a.arms.split(",") if a.arms else None)
    if a.worlds:
        es = [e for e in es if e["world"] in a.worlds.split(",")]
    if a.seeds:
        es = [e for e in es if e["seed"] in [int(x) for x in a.seeds.split(",")]]
    if a.sizes:
        es = [e for e in es if e["n"] in [int(x) for x in a.sizes.split(",")]]
    client, router = make_client(a.concurrency, proc, argon_concurrency=a.argon_concurrency,
                                 cheap_retries=a.cheap_retries)
    left = [e for e in es if not done(e)]
    print(f"{a.cmd}: {len(es)} episodes ({len(left)} to run); ledger ${ledger_total():.3f}; cap ${a.cap:.2f}", flush=True)
    st = run_entries(es, client, router, proc, a.parallel, min(a.cap, HARD_CAP), a.budget)
    print(f"{a.cmd} done: {st}; ledger ${ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
