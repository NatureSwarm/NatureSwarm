#!/usr/bin/env python3
"""When does a frontier centre lose in real time? (pre-registered in registrations/prereg_realtime_crossing.md)

Worlds: rescueenv/realtime_crossing.py MISSIONS, rt-clustered-N and rt-wildfire-N with N = 16, 32, 64, 128, 256 (the
realistic-constraint study's rule: the standard world with N drones). Conditions: "ideal" (natureenv/realtime.py IDEAL,
the turn-based control) and "realistic" (REALISTIC: decision latency from each call's token counts and the mesh radio).
Arms (seeds 0-4 unless the cap rule cuts):
  A   Gemini 4 Argon flat raw-report coordinator (design hierarchy)                   both conditions, 16-256 drones
  S   Gemini 4 Argon scaled hierarchy (hierarchy2: groups of about ten, two levels)    both conditions, 16-256 drones
  M   Mosaic with contact relay and fade 10, Gemini 2.5 Flash-Lite                     both conditions, 16-256 drones
  T   threshold2 (threshold2-v2), Gemini 2.5 Flash-Lite                                both conditions, 16-256 drones
  AM  optional: Mosaic with contact relay and fade 10 run by Gemini 4 Argon            realistic, 32 and 64, seeds 0-2
Pilot (excluded from every test): seed 7, rt-wildfire (PILOT below).

Settings: temperature 0.7, the per-call seed rule (stable_seed of the episode seed, agent and tick); Gemini 4 Argon on
the Gemini API (gemini-4-argon) with the model's output limit (32,768 tokens) as the reply budget of every call and its
default reasoning, at its call speed registered for study E3 (scripts/nc_info_load_run.py ARGON_SPEED: overhead 2.78 s,
prefill 18,300 tokens/s, decode 86 tokens/s); Gemini 2.5 Flash-Lite with the realistic study's settings
(700-token replies, thinking budget 0) and registered speed (0.47 s, 18,300 and 324 tokens/s). Ticks of 10 s.

Episodes: experiments/nc/realtime_crossing/<stage>/<cond>/<model>/<mission>/<design>/s<seed>.json (an existing file is
never rerun, so every command resumes from the files; a claim file guards an episode in flight); the decision log goes
next to it gzipped (.logs.jsonl.gz, not committed). Spend ledger: experiments/nc/realtime_crossing/spend.jsonl (the
frontier-span format: one row per engineering call, per episode, per process and a checkpoint of each process's client
spend every 60 s). Argon call log: experiments/nc/realtime_crossing/argon_calls.jsonl. Gemini 4 Argon calls are cached
(.cache/llm), so an interrupted episode replays its finished Argon calls; Gemini 2.5 Flash-Lite calls are not cached (the
disk has under 1 GB free; an interrupted Flash-Lite episode is rerun from its start).

  python3 scripts/nc_realtime_crossing_run.py dry                  # rule-based runs (no call): time, memory, prompt sizes
  python3 scripts/nc_realtime_crossing_run.py pilot [--parallel 4]
  python3 scripts/nc_realtime_crossing_run.py project              # cost projection and the cap rule's step
  python3 scripts/nc_realtime_crossing_run.py run --step K [--arms A,S] [--parallel 6]
  python3 scripts/nc_realtime_crossing_run.py speed                # the latency model on this study's Argon calls
  python3 scripts/nc_realtime_crossing_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import dataclasses
import datetime as dt
import gzip
import json
import os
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

import nc_frontier_span_run as FSR  # noqa: E402  (client guards, call log, speed rule, span meter)
from natureswarm.natureenv.realtime import IDEAL, REALISTIC, Constraints, TimedEngine, speed_of  # noqa: E402
from natureswarm.rescueenv import realtime_crossing as X  # noqa: E402

OUT = ROOT / "experiments/nc/realtime_crossing"
LEDGER = OUT / "spend.jsonl"
CALL_LOG = OUT / "argon_calls.jsonl"
FAIL_LOG = OUT / "argon_failures.jsonl"
CLAIMS = OUT / "claims"
DRY = OUT / "dry_run.json"
PROJECTIONS = OUT / "projections.json"
PREREG = ROOT / "paper_nc/notes/prereg_realtime_crossing.md"
LAW = ROOT / "paper_nc/notes/law_predictions_realtime.md"
BRANCH = "claude/magical-franklin-qeyo7j"

ARGON = FSR.ARGON                      # gemini-4-argon on the Gemini API
CHEAP = FSR.CHEAP                      # gemini-2.5-flash-lite
ARGON_PRICE = FSR.ARGON_PRICE          # US$2 / US$10 per million input / output tokens (reasoning billed as output)
ARGON_BUDGET = FSR.ARGON_BUDGET        # 32,768 tokens, the model's output limit on the Gemini API
ARGON_SPEED = (2.78, 18300.0, 86.0)    # study E3's registered speed (scripts/nc_info_load_run.py ARGON_SPEED)
ARGON_SPEED_ALT = (3.6908677256729585, 17467.64032694321, 131.73691239095012)   # frontier span S (descriptive only)
CHEAP_BUDGET = 700                     # rescueenv/run.py MAX_OUTPUT
HARD_CAP = 230.0                       # US$ of API spend, everything included: raised by the authors from US$200
HARD_CAP_REGISTERED = 200.0            # (amendment R) to restore arm AM
SAFETY = 1.25
PILOT_CAP = 15.0
SEEDS = (0, 1, 2, 3, 4)
PILOT_SEED = 7
CONDS = ("ideal", "realistic")
SIZES = X.SIZES
WORLDS = X.WORLDS

ARMS = {   # arm: (design, model, sizes, conditions, seeds)
    "A": (X.FLAT, ARGON, SIZES, CONDS, SEEDS),
    "S": (X.SCALED, ARGON, SIZES, CONDS, SEEDS),
    "M": (X.MOSAIC_CF, CHEAP, SIZES, CONDS, SEEDS),
    "T": (X.THRESHOLD2, CHEAP, SIZES, CONDS, SEEDS),
    "AM": (X.MOSAIC_CF, ARGON, (32, 64), ("realistic",), (0, 1, 2)),
}
ARM_LABEL = {"A": "Argon flat coordinator", "S": "Argon scaled hierarchy", "M": "Mosaic (contact), Flash-Lite",
             "T": "threshold2, Flash-Lite", "AM": "Mosaic (contact), Argon"}

# The cap rule (prereg section 6): step k drops the entries of every step <= k; the smallest step whose projection
# (spend so far + SAFETY x the projected cost of the episodes still to run) is within HARD_CAP is run.
CUTS = [
    ("full plan", lambda e: False),
    ("arm AM, seed 2 (AM keeps seeds 0 and 1)", lambda e: e["arm"] == "AM" and e["seed"] == 2),
    ("arm AM", lambda e: e["arm"] == "AM"),
    ("seed 4", lambda e: e["seed"] == 4),
    ("the idealized controls at 16 drones", lambda e: e["cond"] == "ideal" and e["n"] == 16),
    ("the scaled hierarchy at 16 and 32 drones", lambda e: e["arm"] == "S" and e["n"] in (16, 32)),
    ("seed 3", lambda e: e["seed"] == 3),
    ("the scaled hierarchy's idealized controls", lambda e: e["arm"] == "S" and e["cond"] == "ideal"),
]

# pilot (seed 7, rt-wildfire; excluded from every test): the costliest cells of each arm and one small Argon cell
PILOT = [("A", "realistic", 256), ("A", "ideal", 256), ("A", "realistic", 32), ("S", "realistic", 256),
         ("S", "ideal", 256), ("M", "realistic", 256), ("M", "ideal", 256), ("T", "realistic", 256),
         ("T", "ideal", 256), ("AM", "realistic", 32)]
PILOT_WORLD = "wildfire"


# ----------------------------------------------------------------------------- plan
def entry(arm, cond, world, n, seed, stage="main") -> dict:
    design, model = ARMS[arm][0], ARMS[arm][1]
    return {"arm": arm, "cond": cond, "world": world, "n": n, "design": design, "model": model, "seed": seed,
            "stage": stage, "mission": X.mission_name(world, n)}


def entries(arms=None, stage: str = "main") -> list:
    if stage == "pilot":
        return [entry(a, c, PILOT_WORLD, n, PILOT_SEED, "pilot") for a, c, n in PILOT]
    out = []
    for arm in arms or ARMS:
        _, _, sizes, conds, seeds = ARMS[arm]
        for c in conds:
            for w in WORLDS:
                for n in sizes:
                    for s in seeds:
                        out.append(entry(arm, c, w, n, s))
    return out


def step_entries(step: int, arms=None) -> list:
    es = entries(arms)
    for k in range(1, step + 1):
        es = [e for e in es if not CUTS[k][1](e)]
    return es


def amended_entries(arms=None) -> list:
    """Amendment R: the cap rule's step 3 plus arm AM restored (realistic, 32 and 64 drones, seeds 0-2); seed 4 stays cut
    and AM's idealized controls are not run (they do not fit the raised cap)."""
    es = step_entries(3) + entries(["AM"])
    return [e for e in es if arms is None or e["arm"] in arms]


def ep_path(e: dict) -> Path:
    return (OUT / e["stage"] / e["cond"] / e["model"].replace("/", "_") / e["mission"] / e["design"]
            / f"s{e['seed']}.json")


def done(e: dict) -> bool:
    return ep_path(e).exists()


# ----------------------------------------------------------------------------- settings
def constraints(cond: str, model: str) -> Constraints:
    """IDEAL, or REALISTIC with the model's registered speed (Gemini 4 Argon: study E3's)."""
    if cond == "ideal":
        return IDEAL
    if model == ARGON:
        return dataclasses.replace(REALISTIC, speed=ARGON_SPEED)
    return REALISTIC


def engine_settings(model: str) -> dict:
    from natureswarm.rescueenv.run import thinking_for
    if model == ARGON:
        return {"max_output_tokens": ARGON_BUDGET, "thinking": thinking_for(model), "workers": 16}
    return {"max_output_tokens": CHEAP_BUDGET, "thinking": thinking_for(model), "workers": 24}


# ----------------------------------------------------------------------------- ledger (the frontier-span format)
def ledger_rows() -> list:
    return FSR.ledger_rows(LEDGER)


def ledger_write(row: dict):
    FSR.ledger_write(row, LEDGER)


def ledger_total(exclude_proc: str = None) -> float:
    return FSR.ledger_total(LEDGER, exclude_proc)


def list_cost(model: str, prompt_tokens: float, output_tokens: float) -> float:
    return FSR.list_cost(model, prompt_tokens, output_tokens)


# ----------------------------------------------------------------------------- clients
class Router:
    """One LLMClient per model: Gemini 4 Argon with the call cache, one attempt per request (ArgonGuard retries) and a
    900-s timeout; Gemini 2.5 Flash-Lite without the cache (disk space), 180 s, 30 retries."""

    def __init__(self, concurrency: int = 64, argon_concurrency: int = 24, cheap_retries: int = 30):
        from natureswarm.llm import LLMClient, Stats
        FSR.register_price()
        self.argon = LLMClient(max_concurrency=argon_concurrency, timeout_s=FSR.ARGON_TIMEOUT_S, max_retries=0,
                               cache_dir=".cache/llm", use_cache=True)
        self.cheap = LLMClient(max_concurrency=concurrency, timeout_s=180, max_retries=cheap_retries, cache_dir=None,
                               use_cache=False)
        self.stats = Stats()

    def generate(self, model, user, system=None, **kw):
        return (self.argon if model == ARGON else self.cheap).generate(model, user, system, **kw)

    def spend(self) -> dict:
        a, b = self.argon.stats.snapshot()["total"], self.cheap.stats.snapshot()["total"]
        return {k: float(a.get(k, 0.0)) + float(b.get(k, 0.0)) for k in set(a) | set(b)}


def make_client(concurrency=64, proc="", argon_concurrency=24, cheap_retries=30):
    router = Router(concurrency, argon_concurrency, cheap_retries)
    return FSR.ArgonGuard(FSR.CallLog(router, path=CALL_LOG, proc=proc), path=FAIL_LOG, proc=proc), router


class Calls:
    """Per-episode client wrapper: one row per call [tick-free: prompt, output, reasoning, finish, cached, latency s,
    cost, reply budget] and the API spend of uncached calls (scripts/nc_info_load_run.py Calls). It changes nothing."""

    def __init__(self, client):
        self.client, self.stats = client, client.stats
        self.rows, self.api_cost, self.api_calls, self.cached = [], 0.0, 0, 0
        self._lk = threading.Lock()

    def generate(self, model, user, system=None, **kw):
        r = self.client.generate(model, user, system, **kw)
        with self._lk:
            self.rows.append([int(r.prompt_tokens), int(r.output_tokens), int(r.thought_tokens),
                              str(r.finish_reason or ""), int(bool(r.cached)), round(float(r.latency_s), 3),
                              round(float(r.cost_usd), 6), int(kw.get("max_output_tokens", 0))])
            if r.cached:
                self.cached += 1
            else:
                self.api_calls += 1
                self.api_cost += float(r.cost_usd)
        return r


# ----------------------------------------------------------------------------- one episode
def _claim(e: dict) -> Path:
    CLAIMS.mkdir(parents=True, exist_ok=True)
    key = re.sub(r"[^A-Za-z0-9_.-]", "_", str(ep_path(e).relative_to(OUT)))
    p = CLAIMS / (key + ".claim")
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            pid = int(p.read_text().split()[0])
            os.kill(pid, 0)
            raise RuntimeError(f"claimed by process {pid}: {key}")
        except (ProcessLookupError, ValueError, IndexError):
            p.unlink(missing_ok=True)            # a stale claim of a process that ended
            return _claim(e)
    os.write(fd, f"{os.getpid()} {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}\n".encode())
    os.close(fd)
    return p


def episode(e: dict, client, policy=None) -> dict:
    """Run one episode (or load it). policy: a rule-based policy (dry runs; nothing is written)."""
    p = ep_path(e)
    if policy is None and p.exists():
        return json.loads(p.read_text())
    c = constraints(e["cond"], e["model"])
    st = engine_settings(e["model"])
    meter = FSR.SpanMeter(client) if client is not None else None
    calls = Calls(meter) if meter is not None else None
    eng = TimedEngine(calls, e["model"], temperature=0.7, base_seed=e["seed"], policy=policy, constraints=c, **st)
    t0 = time.time()
    res = X.make(e["mission"], e["design"], eng, e["seed"], c).run()
    rec = {"arm": e["arm"], "stage": e["stage"], "condition": e["cond"], "mission": e["mission"], "world": e["world"],
           "n": e["n"], "design": e["design"], "model": e["model"], "seed": e["seed"], "result": res,
           "llm": eng.stats(), "engine": st, "timing": eng.timing,
           "constraints": {"name": c.name, "latency": c.latency, "network": c.network, "tick_s": c.tick_s,
                           "speed": list(speed_of(c, e["model"])) if c.latency else None, "k": c.k, "loss": c.loss},
           "calls": calls.rows if calls else [],
           "api": ({"cost_usd": round(calls.api_cost, 6), "calls": calls.api_calls, "cached": calls.cached}
                   if calls else None),
           "span": {"direct_reports": X.direct_reports(e["design"], e["n"]),
                    "by_kind": meter.by if meter is not None else {}},
           "wall_s": round(time.time() - t0, 1)}
    if policy is not None:
        return rec
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p.with_suffix(".logs.jsonl.gz"), "wt") as fh:
        for row in eng.log:
            fh.write(json.dumps(row, default=str) + "\n")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(p)
    return rec


# ----------------------------------------------------------------------------- running with the cap
RESERVE_DEFAULT = {"A": 1.5, "S": 4.0, "M": 1.0, "T": 0.4, "AM": 4.0}     # US$ per episode at 256 (AM: at 64)


def projection() -> dict:
    return json.loads(PROJECTIONS.read_text()) if PROJECTIONS.exists() else {}


def reserve(e: dict) -> float:
    """US$ held for an episode in flight: 1.5 x its projected cost once projections.json has it, else the defaults."""
    pj = projection().get("per_episode", {})
    k = f"{e['arm']}|{e['cond']}|{e['n']}"
    if k in pj:
        return 1.5 * float(pj[k])
    base = RESERVE_DEFAULT[e["arm"]]
    return base * (e["n"] / (64 if e["arm"] == "AM" else 256))


def run_entries(es: list, client, router, proc: str, parallel: int, cap: float = HARD_CAP, budget: float = None):
    """Run the entries (largest and costliest first); stop starting episodes when the ledger total of the other
    processes plus this process's client spend plus the reserves of its episodes in flight would exceed `cap` (or this
    process's own `budget`)."""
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
        claim = None
        t0 = time.time()
        try:
            claim = _claim(e)
            rec = episode(e, client)
        finally:
            if claim is not None:
                claim.unlink(missing_ok=True)
            with lk:
                state["reserved"] -= hold
        C = rec.get("calls") or []
        api = (rec.get("api") or {}).get("cost_usd", 0.0)
        lst = list_cost(e["model"], sum(c[0] for c in C), sum(c[1] + c[2] for c in C))
        res = rec["result"]
        ledger_write({"row": "episode", "proc": proc, "stage": e["stage"], "arm": e["arm"], "cond": e["cond"],
                      "model": e["model"], "world": e["world"], "n": e["n"], "design": e["design"], "seed": e["seed"],
                      "api_usd": round(api, 6), "list_usd": round(lst, 6), "calls": len(C),
                      "prompt_tokens": sum(c[0] for c in C), "output_tokens": sum(c[1] + c[2] for c in C),
                      "truncated": sum(1 for c in C if c[3] in ("MAX_TOKENS", "length")),
                      "api_failures": sum(1 for c in C if str(c[3]).startswith("API_")),
                      "wall_s": rec.get("wall_s")})
        with lk:
            state["ran"] += 1
        print(f"[{e['stage']}] {e['arm']} {e['cond']} {e['mission']} s{e['seed']} calls={len(C)} api=${api:.3f} "
              f"list=${lst:.3f} wall={time.time() - t0:.0f}s spent=${ledger_total(exclude_proc=proc) + live():.3f}",
              flush=True)
        return rec

    weight = {"A": 3, "S": 4, "AM": 3, "M": 1, "T": 1}
    es = sorted(es, key=lambda e: (-e["n"] * weight[e["arm"]], e["arm"], e["cond"], e["world"], e["seed"]))
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {ex.submit(one, e): e for e in es}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as ex_:  # noqa: BLE001 - report and continue
                state["failed"] += 1
                e = futs[f]
                print("FAILED", e["arm"], e["cond"], e["mission"], e["seed"], type(ex_).__name__, str(ex_)[:300],
                      flush=True)
                if not str(ex_).startswith(("cap ", "claimed ")):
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
def dry(out: Path = DRY, sizes=SIZES, worlds=WORLDS) -> dict:
    """Rule-based episodes (scripts/nc_span_run.py dry_policy: a random valid answer to every prompt) through this
    study's code path, both conditions, every arm's design at its model's speed: wall time, peak memory of the process,
    calls, prompt characters and orders requested per call."""
    import resource
    import nc_span_run as SR
    res = json.loads(out.read_text()) if out.exists() else {}
    for w in worlds:
        for n in sizes:
            for arm in ("A", "S", "M", "T", "AM"):
                for cond in CONDS:
                    if n not in ARMS[arm][2] or cond not in ARMS[arm][3]:
                        continue
                    k = f"{arm}|{cond}|{w}|{n}"
                    if k in res:
                        continue
                    rows = []
                    e = entry(arm, cond, w, n, 0, "dry")
                    rec = episode(e, None, policy=SR.dry_policy(rows))
                    coord = [r for r in rows if r[0] < 0]
                    res[k] = {"wall_s": rec["wall_s"], "calls": len(rows), "coord_calls": len(coord),
                              "chars": sum(r[1] for r in rows), "orders": sum(r[2] for r in rows),
                              "chars_max": max([r[1] for r in rows] or [0]), "score": rec["result"]["score"],
                              "wait_share": rec["result"]["realtime"]["wait_share"],
                              "maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}
                    print(k, res[k], flush=True)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(json.dumps(res, indent=1))
    return res


# ----------------------------------------------------------------------------- cost projection and the cap rule
def _proxy(d: dict, arm: str, out_tokens: float) -> float:
    """Cost proxy of a dry-run cell: calls x (prompt tokens x input price + output tokens x output price), prompt tokens
    estimated as characters / 4 and output tokens per call as the pilot's (scaled by orders requested for coordinators)."""
    pi, po = list_price_of(ARMS[arm][1])
    return (d["chars"] / 4.0) * pi / 1e6 + d["calls"] * out_tokens * po / 1e6


def list_price_of(model: str) -> tuple:
    return FSR.list_price(model)


def make_projection(write: bool = False) -> dict:
    """Per episode (arm, condition, N): the pilot's measured list price at the pilot's size, scaled to other sizes by the
    dry run's cost proxy (mean of the two worlds) with the pilot's output tokens per call (coordinators: per order
    requested); then the plan's total by cut step: spend so far + SAFETY x the cost of the episodes not yet run."""
    import numpy as np
    dryres = json.loads(DRY.read_text())
    pil = {}
    for r in ledger_rows():
        if r.get("row") == "episode" and r.get("stage") == "pilot":
            pil[(r["arm"], r["cond"], int(r["n"]))] = r
    per = {}
    detail = {}
    for arm, (design, model, sizes, conds, _) in ARMS.items():
        for cond in conds:
            ref = [(k, v) for k, v in pil.items() if k[0] == arm and k[1] == cond]
            if not ref:                          # no pilot cell: the other condition's pilot (same arm)
                ref = [(k, v) for k, v in pil.items() if k[0] == arm]
            if not ref:
                continue
            (_, rc, rn), r = max(ref, key=lambda kv: kv[0][2])
            dref = dryres.get(f"{arm}|{rc}|{PILOT_WORLD}|{rn}")
            dref_c = dryres.get(f"{arm}|{cond}|{PILOT_WORLD}|{rn}") or dref
            out_call = r["output_tokens"] / max(1, r["calls"])
            orders_ref = max(1.0, dref["orders"] / max(1, dref["calls"]))
            for n in sizes:
                ds = [dryres.get(f"{arm}|{cond}|{w}|{n}") for w in WORLDS]
                ds = [d for d in ds if d]
                if not ds:
                    continue
                if design in (X.FLAT, X.SCALED):
                    def out_tok(d):
                        return out_call * max(0.25, (d["orders"] / max(1, d["calls"])) / orders_ref) if d["orders"] else out_call
                else:
                    def out_tok(d):
                        return out_call
                prox = float(np.mean([_proxy(d, arm, out_tok(d)) for d in ds]))
                prox_ref = _proxy(dref_c, arm, out_tok(dref_c))
                # calibration: the pilot's list price over the proxy of the same cell
                cal = float(r["list_usd"]) / max(1e-9, _proxy(dref, arm, out_call))
                per[f"{arm}|{cond}|{n}"] = round(cal * prox, 4)
                detail[f"{arm}|{cond}|{n}"] = {"pilot_cell": f"{arm}|{rc}|{rn}", "calibration": round(cal, 3),
                                              "proxy": round(prox, 5), "proxy_pilot_cond": round(prox_ref, 5)}
    spent = ledger_total()
    steps = []
    for k, (name, _) in enumerate(CUTS):
        es = step_entries(k)
        todo = [e for e in es if not done(e)]
        need = sum(per.get(f"{e['arm']}|{e['cond']}|{e['n']}", reserve(e) / 1.5) for e in todo)
        steps.append({"step": k, "cut": name, "episodes": len(es), "to_run": len(todo), "projected_usd": round(need, 2),
                      "total_with_safety": round(spent + SAFETY * need, 2),
                      "fits": spent + SAFETY * need <= HARD_CAP})
    chosen = next((s["step"] for s in steps if s["fits"]), None)
    pj = {"per_episode": per, "detail": detail, "spent_at_projection": round(spent, 4), "cap": HARD_CAP,
          "safety": SAFETY, "steps": steps, "chosen_step": chosen,
          "written": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    if write:
        PROJECTIONS.write_text(json.dumps(pj, indent=1))
    return pj


# ----------------------------------------------------------------------------- the latency model on this study's calls
def speed_check() -> dict:
    """The registered speed rule (scripts/nc_info_load_run.py argon_speed) applied to this study's uncached Gemini 4
    Argon calls (descriptive: the registered speed is not changed), with the median absolute error of the registered
    speed's prediction."""
    import numpy as np
    sp = FSR.argon_speed(CALL_LOG, ARGON)
    rows = [json.loads(x) for x in CALL_LOG.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r["model"] == ARGON and not r["cached"] and r.get("finish", "") != ""]
    lat = np.array([r["latency_s"] for r in rows])
    sp.update(median_latency_s=float(np.median(lat)))
    for name, (o, pre, dec) in (("registered (E3)", ARGON_SPEED), ("frontier span (S)", ARGON_SPEED_ALT)):
        pred = np.array([o + r["prompt_tokens"] / pre + (r["output_tokens"] + r["reasoning_tokens"]) / dec for r in rows])
        sp[name] = {"speed": [o, pre, dec], "median_abs_error_s": float(np.median(np.abs(lat - pred))),
                    "median_error_s": float(np.median(lat - pred))}
    return sp


# ----------------------------------------------------------------------------- registration gates
def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def committed_and_pushed(p: Path) -> tuple:
    if not p.exists():
        return False, f"{p} is missing"
    rel = str(p.relative_to(ROOT))
    if git("status", "--porcelain", "--", rel):
        return False, f"{rel} has uncommitted changes"
    c = git("log", "-1", "--format=%H", "--", rel)
    if not c:
        return False, f"{rel} is not committed"
    if f"origin/{BRANCH}" not in git("branch", "-r", "--contains", c):
        return False, f"{rel} ({c[:7]}) is not pushed to origin/{BRANCH}"
    return True, "ok"


def registered(main: bool = True) -> tuple:
    """Pilot: the pre-registration is committed and pushed. Main stage: also projections.json, and either the law's
    predictions are on the branch and registered by amendment L (a heading '### L. ... law predictions fixed before the
    main stage'), or amendment W (a heading '### W. ... without the law's predictions') records that the main stage
    starts without them."""
    ok, why = committed_and_pushed(PREREG)
    if not ok or not main:
        return ok, why
    ok, why = committed_and_pushed(PROJECTIONS)
    if not ok:
        return ok, why
    text = PREREG.read_text()
    if re.search(r"^### L\. .*law predictions fixed before the main stage", text, re.M | re.I):
        return committed_and_pushed(LAW)
    if re.search(r"^### W\. .*without the law's predictions", text, re.M | re.I):
        return True, "ok (without the law's predictions)"
    return False, "the law's predictions are not registered (and no amendment records starting without them)"


# ----------------------------------------------------------------------------- main
def status():
    print(f"ledger total ${ledger_total():.3f}")
    for stage in ("pilot", "main"):
        by = {}
        for e in entries(stage=stage):
            k = (e["arm"], e["cond"], e["n"])
            d = by.setdefault(k, [0, 0])
            d[0] += 1
            d[1] += int(done(e))
        for k, (a, b) in sorted(by.items()):
            print(f"  {stage:5s} {k[0]:2s} {k[1]:9s} N={k[2]:4d} {b}/{a}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "pilot", "project", "run", "speed", "status", "plan"])
    ap.add_argument("--arms", default="")
    ap.add_argument("--conds", default="")
    ap.add_argument("--sizes", default="")
    ap.add_argument("--worlds", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--plan", default="", help="R: amendment R's plan (step 3 plus arm AM)")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--argon-concurrency", type=int, default=24)
    ap.add_argument("--cheap-retries", type=int, default=30)
    ap.add_argument("--cap", type=float, default=HARD_CAP)
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    if a.cmd == "status":
        return status()
    if a.cmd == "dry":
        dry(sizes=[int(x) for x in a.sizes.split(",")] if a.sizes else SIZES)
        return
    if a.cmd in ("project", "plan"):
        print(json.dumps(make_projection(a.write), indent=1))
        return
    if a.cmd == "speed":
        print(json.dumps(speed_check(), indent=1))
        return
    proc = f"{a.cmd}-{os.getpid()}"
    ok, why = registered(main=(a.cmd == "run"))
    if not ok:
        raise SystemExit(f"the {a.cmd} stage needs the committed and pushed registration: {why}")
    if a.cmd == "pilot":
        es = entries(stage="pilot")
        cap = min(a.cap, PILOT_CAP + sum(float(r.get("api_usd", 0)) for r in ledger_rows() if r.get("row") == "check"))
    else:
        if a.plan == "R":
            if not re.search(r"^### R\. ", PREREG.read_text(), re.M):
                raise SystemExit("plan R needs amendment R committed in the pre-registration")
            es = amended_entries(a.arms.split(",") if a.arms else None)
        elif a.step is None:
            raise SystemExit("--step (the cap rule's step, from `project`) or --plan R is required")
        else:
            es = step_entries(a.step, a.arms.split(",") if a.arms else None)
        cap = min(a.cap, HARD_CAP)
    for key, field, conv in (("conds", "cond", str), ("worlds", "world", str), ("seeds", "seed", int),
                             ("sizes", "n", int)):
        v = getattr(a, key)
        if v:
            es = [e for e in es if e[field] in [conv(x) for x in v.split(",")]]
    client, router = make_client(a.concurrency, proc, a.argon_concurrency, a.cheap_retries)
    left = [e for e in es if not done(e)]
    print(f"{a.cmd}: {len(es)} episodes ({len(left)} to run); ledger ${ledger_total():.3f}; cap ${cap:.2f}", flush=True)
    st = run_entries(es, client, router, proc, a.parallel, cap, a.budget)
    print(f"{a.cmd} done: {st}; ledger ${ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
