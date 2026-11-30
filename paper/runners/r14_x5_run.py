#!/usr/bin/env python3
"""Runner of round-14 experiment X-5 (registered in registrations/prereg_r14_x5.md): how NatureSwarm's real-time lead
over the coordinator depends on the timing model, and whether it survives a coordinator that does not answer one call at
a time.

Worlds rt-clustered and rt-wildfire (rescueenv/realtime_crossing.py MISSIONS), realistic constraints (decision latency
from each call's token counts, mesh radio) with at most four model calls in flight per team (natureenv/realtime_queue.py,
unchanged). Designs:
  NS      NatureSwarm with relay between neighbours and fading (mosaic-11101-con-f10, realtime_crossing.MOSAIC_CF)
  serial  the raw-report coordinator (hierarchy, rescueenv/realtime.py RealRescue): one call at a time
  pipe    the pipelined coordinator (hierarchy-pipelined, rescueenv/centre_pipelined.py; new in this study)
Conditions (seconds per time step, factor on the model's fitted latency constants):
  s10 (10 s, x1: the paper's setting), s2 (2 s), s30 (30 s), s10x0.5 (10 s, x0.5), s10x2 (10 s, x2).
Stages, in the registered order (a block starts only if the ledger plus 1.25 x the projected cost of the blocks still
running and of its own fits the cap; at most two blocks run at once):
  A32    Gemini 4 Argon, s10, 32 drones: NS, serial, pipe; one block per seed (both worlds)
  Fstep  Gemini 2.5 Flash-Lite, s2 / s10 / s30, 32 drones: NS, serial; one block per seed
  Flat   Gemini 2.5 Flash-Lite, s10x0.5 / s10x2, 32 drones: NS, serial; one block per seed
  A64    Gemini 4 Argon, s10, 64 drones: NS, serial, pipe; one block per seed, as many as the cap allows

This file adds no simulation code. Episodes follow the real-time studies' code path (scripts/nc_realtime_crossing_run.py
episode(): QueuedEngine with the per-call seed rule, temperature 0.7, the models' registered settings and speeds), written
here against this study's own directory so that no module global of an earlier runner is changed. One file per episode
(experiments/r14/x5/episodes/...; an existing file is never rerun), a spend ledger in the frontier-span format
(experiments/r14/x5/spend.jsonl), a claim file per episode in flight, and a hard stop: no call is sent once the ledger
plus the live spend reaches US$69.50 (cap US$70). Gemini 4 Argon calls use the shared call cache (.cache/llm), so an
interrupted episode replays its finished calls; Gemini 2.5 Flash-Lite calls are not cached.

  python3 scripts/r14_x5_run.py plan                 # the registered episodes by stage
  python3 scripts/r14_x5_run.py dry                  # rule-based episodes of every cell, development seed (no model call)
  python3 scripts/r14_x5_run.py fake                 # a fake model through the whole stack, temporary directory (no spend)
  python3 scripts/r14_x5_run.py ping                 # one Flash-Lite call (engineering ledger row)
  python3 scripts/r14_x5_run.py smoke                # the four smoke episodes (development seed, under US$2)
  python3 scripts/r14_x5_run.py project [--write]    # cost per episode and per block; projected total
  python3 scripts/r14_x5_run.py run [--stage A32,Fstep,Flat,A64] [--parallel 8]     # phase 2 only
  python3 scripts/r14_x5_run.py status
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
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_frontier_span_run as FSR  # noqa: E402  (ledger format, Argon guard, call log)
import nc_realtime_crossing_run as RC  # noqa: E402  (Router, Calls, engine settings; no global of it is changed)
from natureswarm.natureenv.realtime import REALISTIC, speed_of  # noqa: E402
from natureswarm.natureenv.realtime_queue import QueuedEngine, capped  # noqa: E402
from natureswarm.rescueenv import centre_pipelined as CP  # noqa: E402
from natureswarm.rescueenv import realtime_crossing as X  # noqa: E402

OUT = ROOT / "experiments/r14/x5"
PREREG = ROOT / "paper_nc/notes/prereg_r14_x5.md"
ARGON, CHEAP = RC.ARGON, RC.CHEAP
CAP = 70.0                        # US$, the whole experiment (smoke test included)
GUARD_LIMIT = 69.50               # no new call once ledger + live spend reaches this
BLOCK_LIMIT = 68.50               # a block starts only if ledger + SAFETY x its projection is at most this
SMOKE_CAP = 1.90                  # the smoke test's own hard stop (the brief: under US$2)
SAFETY = 1.25
K = 4                             # calls in flight per team
SEEDS = (145001, 145002, 145003, 145004)
DEV_SEED = 145090
WORLDS = X.WORLDS                 # clustered, wildfire
DESIGNS = {"NS": X.MOSAIC_CF, "serial": X.FLAT, "pipe": CP.NAME}
CONDS = {"s10": (10.0, 1.0), "s2": (2.0, 1.0), "s30": (30.0, 1.0), "s10x0.5": (10.0, 0.5), "s10x2": (10.0, 2.0)}
# stage -> (model, conditions, team size, arms)
STAGES = {
    "A32": (ARGON, ("s10",), 32, ("NS", "serial", "pipe")),
    "Fstep": (CHEAP, ("s2", "s10", "s30"), 32, ("NS", "serial")),
    "Flat": (CHEAP, ("s10x0.5", "s10x2"), 32, ("NS", "serial")),
    "A64": (ARGON, ("s10",), 64, ("NS", "serial", "pipe")),
}
ORDER = ("A32", "Fstep", "Flat", "A64")
SMOKE = [(ARGON, "pipe", "s10", "wildfire", 32), (ARGON, "serial", "s10", "wildfire", 32),
         (CHEAP, "NS", "s2", "wildfire", 32), (CHEAP, "serial", "s30", "wildfire", 32)]

_paths = {"out": OUT}


def out() -> Path:
    return _paths["out"]


def ledger() -> Path:
    return out() / "spend.jsonl"


# ----------------------------------------------------------------------------- plan
def entry(model: str, arm: str, cond: str, world: str, n: int, seed: int, stage: str) -> dict:
    return {"model": model, "arm": arm, "design": DESIGNS[arm], "cond": cond, "world": world, "n": int(n),
            "seed": int(seed), "stage": stage, "mission": X.mission_name(world, n)}


def block_entries(stage: str, seed: int) -> list:
    model, conds, n, arms = STAGES[stage]
    return [entry(model, a, c, w, n, seed, stage) for c in conds for a in arms for w in WORLDS]


def blocks(stages=ORDER) -> list:
    return [(st, s) for st in ORDER if st in stages for s in SEEDS]


def entries(stages=ORDER) -> list:
    return [e for b in blocks(stages) for e in block_entries(*b)]


def smoke_entries() -> list:
    return [entry(m, a, c, w, n, DEV_SEED, "smoke") for m, a, c, w, n in SMOKE]


def key(e: dict) -> str:
    return f"{e['model']}|{e['arm']}|{e['cond']}|{e['n']}"


def ep_path(e: dict) -> Path:
    sub = "smoke" if e["stage"] in ("smoke", "fake") else "episodes"
    return out() / sub / e["model"] / e["cond"] / e["mission"] / e["design"] / f"s{e['seed']}.json"


def done(e: dict) -> bool:
    return ep_path(e).exists()


# ----------------------------------------------------------------------------- settings
def model_speed(model: str) -> tuple:
    """(overhead s, prompt tokens/s, output tokens/s): Argon's speed of the real-time studies (study E3's), Flash-Lite's
    registered speed (natureenv/realtime.py SPEEDS)."""
    return tuple(RC.ARGON_SPEED) if model == ARGON else tuple(speed_of(REALISTIC, model))


def constraints(model: str, cond: str):
    """The realistic layer with `tick` seconds per time step, every call's service time multiplied by exactly f, and at
    most K calls in flight. For s10 this is the capped condition of the earlier studies (q4), field for field."""
    tick, f = CONDS[cond]
    sp = model_speed(model)
    base = dataclasses.replace(REALISTIC, speed=(sp[0] * f, sp[1] / f, sp[2] / f), tick_s=float(tick),
                               name=f"realistic-{cond}")
    return capped(K, base)


def make_mission(e: dict, eng, c):
    if e["design"] == CP.NAME:
        return CP.make(X.MISSIONS[e["mission"]], eng, e["seed"], c)
    return X.make(e["mission"], e["design"], eng, e["seed"], c)


# ----------------------------------------------------------------------------- ledger and clients
def ledger_write(row: dict):
    FSR.ledger_write(row, ledger())


def ledger_rows() -> list:
    return FSR.ledger_rows(ledger())


def ledger_total(exclude_proc: str = None) -> float:
    return FSR.ledger_total(ledger(), exclude_proc)


def smoke_total() -> float:
    return sum(float(r.get("api_usd", 0.0)) for r in ledger_rows() if r.get("row") == "episode" and r.get("stage") == "smoke")


def ensure_key():
    """The Gemini client needs a key value to start. In this environment the egress proxy adds the real key to requests
    to the Gemini API, so a placeholder is set when neither the environment nor .env holds one. No key is read, printed
    or written by this script."""
    from natureswarm.llm import LLMError, load_api_key
    try:
        load_api_key()
    except LLMError:
        os.environ["GEMINI_API_KEY"] = "proxy-injected"


class Guard:
    """The hard stop: refuses every new call once this study's ledger (other processes) plus this process's live spend
    reaches `limit`; in smoke mode also once the smoke episodes' spend plus this process's reaches SMOKE_CAP."""

    def __init__(self, client, router, proc: str, limit: float = GUARD_LIMIT, smoke: bool = False):
        self.client, self.stats, self.router, self.proc, self.limit, self.smoke = client, client.stats, router, proc, limit, smoke
        self.failures = 0
        self._others, self._n = None, 0
        self._smoke0 = smoke_total() if smoke else 0.0
        self._lk = threading.Lock()

    def live(self) -> float:
        return float(self.router.spend().get("api_cost_usd", 0.0))

    def spent(self) -> float:
        with self._lk:
            self._n += 1
            if self._others is None or self._n % 100 == 0:
                self._others = ledger_total(exclude_proc=self.proc)
            others = self._others
        return others + self.live()

    def generate(self, model, user, system=None, **kw):
        if self.spent() >= self.limit:
            raise RuntimeError(f"cap guard: spend reached ${self.limit:.2f}")
        if self.smoke and self._smoke0 + self.live() >= SMOKE_CAP:
            raise RuntimeError(f"cap guard: the smoke test reached ${SMOKE_CAP:.2f}")
        r = self.client.generate(model, user, system, **kw)
        self.failures = getattr(self.client, "failures", 0)
        return r


def make_client(proc: str, concurrency: int = 32, argon_concurrency: int = 32, smoke: bool = False):
    ensure_key()
    os.chdir(ROOT)                                   # the Argon call cache is .cache/llm under the repository root
    router = RC.Router(concurrency, argon_concurrency, 30)
    inner = FSR.ArgonGuard(FSR.CallLog(router, path=out() / "argon_calls.jsonl", proc=proc),
                           path=out() / "argon_failures.jsonl", proc=proc)
    return Guard(inner, router, proc, smoke=smoke), router


# ----------------------------------------------------------------------------- one episode
def _claim(e: dict) -> Path:
    d = out() / "claims"
    d.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", str(ep_path(e).relative_to(out())))
    p = d / (name + ".claim")
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            pid = int(p.read_text().split()[0])
            os.kill(pid, 0)
            raise RuntimeError(f"claimed by process {pid}: {name}")
        except (ProcessLookupError, ValueError, IndexError):
            p.unlink(missing_ok=True)                # a stale claim of a process that ended
            return _claim(e)
    os.write(fd, f"{os.getpid()} {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}\n".encode())
    os.close(fd)
    return p


def compact(e: dict, res: dict, eng, c, calls, wall: float) -> dict:
    """The episode record: everything the analysis reads, without the position trace."""
    rt = res.get("realtime") or {}
    C = calls.rows if calls is not None else []
    q = dict(eng.stats().get("queue") or {})
    rows = q.pop("rows", [])
    waits = sorted(r[2] for r in rows)
    pq = (lambda f: waits[min(len(waits) - 1, int(f * len(waits)))] if waits else 0.0)
    q.update({"p50_wait_s": pq(0.5), "p90_wait_s": pq(0.9)})
    # calls in service at once, from the queue rows (rounded to 1 ms: a call's end is taken 2 ms early)
    busy = sorted([(r[0] * c.tick_s + r[2], 1) for r in rows] + [(r[0] * c.tick_s + r[2] + r[3] - 0.002, -1) for r in rows],
                  key=lambda x: (x[0], x[1]))
    cur = peak = 0
    for _, step in busy:
        cur += step
        peak = max(peak, cur)
    q["peak_in_service"] = peak
    curve = res.get("curve") or []
    prompt, outp = sum(x[0] for x in C), sum(x[1] + x[2] for x in C)
    pipe = dict(res.get("pipeline") or {})
    prow = pipe.pop("rows", [])
    tm = eng.timing
    lat = sorted(x[5] for x in C if not x[4])
    return {
        "study": "r14_x5", "stage": e["stage"], "arm": e["arm"], "design": e["design"], "model": e["model"],
        "cond": e["cond"], "tick_s": c.tick_s, "latency_factor": CONDS[e["cond"]][1],
        "speed": list(speed_of(c, e["model"])), "inflight": int(getattr(c, "inflight", 0)),
        "mission": e["mission"], "world": e["world"], "n": e["n"], "seed": e["seed"],
        "score": float(res["score"]), "curve": [round(float(x), 4) for x in curve],
        "eff": round(sum(curve) / len(curve), 6) if curve else None,
        "wait_share": rt.get("wait_share"), "first_action": rt.get("first_action"),
        "realtime": {k: v for k, v in rt.items() if k != "mesh"}, "mesh": rt.get("mesh"),
        "counts": {k: v for k, v in (res.get("counts") or {}).items() if isinstance(v, (int, float))},
        "pipeline": pipe, "pipeline_rows": prow, "queue": q,
        "llm": {k: v for k, v in eng.stats().items() if k != "queue"},
        "calls": len(C), "prompt_tokens": prompt, "output_tokens": outp, "reasoning_tokens": sum(x[2] for x in C),
        "truncated": sum(1 for x in C if x[3] in ("MAX_TOKENS", "length")),
        "api_failures": sum(1 for x in C if str(x[3]).startswith("API_")),
        "cached_calls": sum(1 for x in C if x[4]),
        "list_usd": round(RC.list_cost(e["model"], prompt, outp), 6),
        "api_usd": round(float(calls.api_cost), 6) if calls is not None else 0.0,
        "sim_call_s": round(float(sum(t[4] for t in tm)), 2),
        "sim_call_s_mean": round(float(sum(t[4] for t in tm)) / len(tm), 3) if tm else None,
        "measured_latency_s_median": lat[len(lat) // 2] if lat else None,
        "choices": res.get("choices"), "call_rows": C, "wall_s": round(wall, 1)}


def episode(e: dict, client, policy=None) -> dict:
    """Run one episode and store it (or load it). policy: a rule-based policy (dry runs; nothing is written)."""
    p = ep_path(e)
    if policy is None and p.exists():
        return json.loads(p.read_text())
    c = constraints(e["model"], e["cond"])
    st = RC.engine_settings(e["model"])
    calls = RC.Calls(client) if client is not None else None
    eng = QueuedEngine(calls, e["model"], temperature=0.7, base_seed=e["seed"], policy=policy, constraints=c, **st)
    t0 = time.time()
    res = make_mission(e, eng, c).run()
    rec = compact(e, res, eng, c, calls, time.time() - t0)
    if policy is not None:
        return rec
    p.parent.mkdir(parents=True, exist_ok=True)
    logp = out() / "logs" / p.relative_to(out()).with_suffix(".logs.jsonl.gz")
    logp.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(logp, "wt") as fh:
        for row in eng.log:
            fh.write(json.dumps(row, default=str) + "\n")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(p)
    return rec


# ----------------------------------------------------------------------------- cost per episode
# Starting values (US$ per episode, list price) before any measurement of this study: Argon NatureSwarm and the serial
# coordinator from the stored capped episodes of the same cells (experiments/nc/v45/concurrency-argon-mosaic, 16 each);
# Flash-Lite from the stored real-time study; the pipelined coordinator from the dry run's calls at the serial
# coordinator's price per call. The smoke test and then the finished episodes of the run replace them.
START = {f"{ARGON}|NS|s10|32": 1.25, f"{ARGON}|serial|s10|32": 0.21, f"{ARGON}|pipe|s10|32": 0.45,
         f"{ARGON}|NS|s10|64": 2.10, f"{ARGON}|serial|s10|64": 0.29, f"{ARGON}|pipe|s10|64": 0.80,
         f"{CHEAP}|NS|*|32": 0.062, f"{CHEAP}|serial|*|32": 0.007}


def projections() -> dict:
    p = out() / "projections.json"
    return json.loads(p.read_text()).get("per_episode", {}) if p.exists() else {}


def measured() -> dict:
    """Mean API spend of the finished registered episodes by key (model|arm|cond|n)."""
    by = {}
    for r in ledger_rows():
        if r.get("row") == "episode" and r.get("stage") in STAGES:
            by.setdefault(f"{r['model']}|{r['arm']}|{r['cond']}|{r['n']}", []).append(float(r.get("list_usd", 0.0)))
    return {k: sum(v) / len(v) for k, v in by.items()}


def projected(e: dict, meas: dict = None, pj: dict = None) -> float:
    meas = measured() if meas is None else meas
    pj = projections() if pj is None else pj
    k = key(e)
    for src in (meas, pj, START):
        if k in src:
            return float(src[k])
    return float(START.get(f"{e['model']}|{e['arm']}|*|{e['n']}", 1.0))


def block_projection(b) -> float:
    meas, pj = measured(), projections()
    return sum(projected(e, meas, pj) for e in block_entries(*b) if not done(e))


# ----------------------------------------------------------------------------- running
def run_entries(es: list, client, router, proc: str, parallel: int) -> dict:
    state = {"ran": 0, "failed": 0, "stopped": 0}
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
            return
        claim = None
        t0 = time.time()
        try:
            claim = _claim(e)
            rec = episode(e, client)
        finally:
            if claim is not None:
                claim.unlink(missing_ok=True)
        ledger_write({"row": "episode", "proc": proc, "stage": e["stage"], "arm": e["arm"], "cond": e["cond"],
                      "model": e["model"], "world": e["world"], "n": e["n"], "design": e["design"], "seed": e["seed"],
                      "api_usd": rec["api_usd"], "list_usd": rec["list_usd"], "calls": rec["calls"],
                      "prompt_tokens": rec["prompt_tokens"], "output_tokens": rec["output_tokens"],
                      "truncated": rec["truncated"], "api_failures": rec["api_failures"],
                      "cached_calls": rec["cached_calls"], "wall_s": rec["wall_s"]})
        with lk:
            state["ran"] += 1
        print(f"[{e['stage']}] {e['model']} {e['arm']} {e['cond']} {e['mission']} s{e['seed']} calls={rec['calls']} "
              f"api=${rec['api_usd']:.3f} list=${rec['list_usd']:.3f} wall={time.time() - t0:.0f}s "
              f"spent=${ledger_total(exclude_proc=proc) + live():.3f}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, parallel)) as ex:
        futs = {ex.submit(one, e): e for e in es}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as ex_:  # noqa: BLE001 - report and go on
                e = futs[f]
                with lk:
                    state["stopped" if str(ex_).startswith("cap guard") else "failed"] += 1
                print("FAILED", e["model"], e["arm"], e["cond"], e["mission"], e["seed"], type(ex_).__name__,
                      str(ex_)[:300], flush=True)
                if not str(ex_).startswith(("cap guard", "claimed ")):
                    traceback.print_exc()
    stop.set()
    snap = router.spend()
    ledger_write({"row": "process", "proc": proc, "episodes_run": state["ran"], "failed": state["failed"],
                  "stopped_by_cap": state["stopped"], "client_api_usd": round(float(snap.get("api_cost_usd", 0.0)), 6),
                  "client_calls": snap.get("calls", 0), "client_cache_hits": snap.get("cache_hits", 0),
                  "api_limit_failures": getattr(client, "failures", 0)})
    return state


def run_blocks(stages, client, router, proc: str, parallel: int, inflight_blocks: int = 2) -> dict:
    """The registered blocks in the registered order, at most `inflight_blocks` at once. A block starts only if the
    ledger plus SAFETY x the projected cost of the unfinished episodes of every block still running and of its own is at
    most BLOCK_LIMIT (with one block at a time this is the plain rule: ledger + SAFETY x its projection). If a block
    does not fit while others run, the runner waits for them and asks again; the first block that does not fit with
    nothing running ends the run, and nothing after it is started. A failed or cut episode also ends the run. The rule
    reads spend only, never scores."""
    running = {}                                     # block -> (thread, projection at launch)
    result = {"stopped": None, "failed": []}
    lk = threading.Lock()

    def spent() -> float:
        return ledger_total(exclude_proc=proc) + float(router.spend().get("api_cost_usd", 0.0))

    def go(b, left):
        st = run_entries(left, client, router, proc, parallel)
        print(f"block {b} done: {st}; ledger ${spent():.3f}", flush=True)
        if st["failed"] or st["stopped"]:
            with lk:
                result["failed"].append(list(b))

    for b in blocks(stages):
        left = [e for e in block_entries(*b) if not done(e)]
        if not left:
            continue
        while True:
            for x in [x for x, (t, _) in running.items() if not t.is_alive()]:
                running.pop(x)
            proj = block_projection(b)
            held = sum(SAFETY * p for _, p in running.values())
            fits = spent() + held + SAFETY * proj <= BLOCK_LIMIT
            if result["failed"] or (fits and len(running) < max(1, inflight_blocks)) or not running:
                break
            time.sleep(20)
        if result["failed"]:
            result["stopped"] = "an episode failed or was cut by the hard stop"
            break
        if not fits:
            print(f"stop: block {b}: ledger ${spent():.3f} + held ${held:.2f} + {SAFETY} x ${proj:.3f} > ${BLOCK_LIMIT:.2f}",
                  flush=True)
            ledger_write({"row": "stop", "proc": proc, "block": list(b), "ledger_usd": round(spent(), 6),
                          "projected_usd": round(proj, 6)})
            result["stopped"] = list(b)
            break
        print(f"block {b}: {len(left)} episodes; ledger ${spent():.3f}; held ${held:.2f}; projected ${proj:.3f}", flush=True)
        ledger_write({"row": "block_start", "proc": proc, "block": list(b), "ledger_usd": round(spent(), 6),
                      "held_usd": round(held, 4), "projected_usd": round(proj, 6)})
        t = threading.Thread(target=go, args=(b, left))
        t.start()
        running[b] = (t, proj)
        time.sleep(1)
    for t, _ in list(running.values()):
        t.join()
    if result["failed"] and result["stopped"] is None:
        result["stopped"] = "an episode failed or was cut by the hard stop"
    return result


# ----------------------------------------------------------------------------- no-spend checks
def dry(path: Path = None, sizes=(32, 64)) -> dict:
    """Rule-based episodes (scripts/nc_span_run.py dry_policy: a random valid answer to every prompt) of every model,
    arm, condition, world and size on the development seed, through episode(): calls, prompt characters, waits."""
    import nc_span_run as SR
    path = path or (out() / "dry_run.json")
    res = json.loads(path.read_text()) if path.exists() else {}
    for model in (ARGON, CHEAP):
        for cond in CONDS:
            for n in sizes:
                for arm in DESIGNS:
                    for w in WORLDS:
                        k = f"{model}|{arm}|{cond}|{w}|{n}"
                        if k in res:
                            continue
                        rows = []
                        rec = episode(entry(model, arm, cond, w, n, DEV_SEED, "dry"), None, policy=SR.dry_policy(rows))
                        res[k] = {"calls": len(rows), "chars": sum(r[1] for r in rows), "orders": sum(r[2] for r in rows),
                                  "score": rec["score"], "wait_share": round(rec["wait_share"], 4),
                                  "sim_call_s_mean": rec["sim_call_s_mean"],
                                  "mean_wait_s": rec["queue"].get("mean_wait_s", 0.0),
                                  "max_wait_s": rec["queue"].get("max_wait_s", 0.0),
                                  "peak_in_service": rec["queue"].get("peak_in_service", 0), "wall_s": rec["wall_s"]}
                        print(k, res[k], flush=True)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(json.dumps(res, indent=1))
    return res


def fake() -> dict:
    """The whole stack (episode, queue, ledger, guard, claims, resume) with a fake model, in a temporary directory."""
    from natureswarm.llm import FakeLLM
    tmp = Path(tempfile.mkdtemp(prefix="r14x5_fake_", dir=os.environ.get("TMPDIR")))
    _paths["out"] = tmp
    try:
        fk = FakeLLM(lambda m, s, u: "Option 1 is fine.\nDECISION: 1\n" + "\n".join(f"DRONE {i}: {1 + i % 5}" for i in range(64)))

        class Rt:
            def spend(self):
                return fk.stats.snapshot()["total"]

        client = Guard(fk, Rt(), "fake")
        es = [entry(m, a, c, "wildfire", 32, DEV_SEED, "fake") for m, a, c in
              ((ARGON, "NS", "s10"), (ARGON, "serial", "s10"), (ARGON, "pipe", "s10"), (CHEAP, "NS", "s2"),
               (CHEAP, "serial", "s30"))]
        st = run_entries(es, client, Rt(), "fake", 2)
        st2 = run_entries(es, client, Rt(), "fake", 2)          # resume: nothing is rerun
        res = {"state": st, "resume_ran": st2["ran"], "ledger_usd": round(ledger_total(), 6)}
        for e in es:
            r = json.loads(ep_path(e).read_text())
            res[key(e)] = {k: r[k] for k in ("score", "calls", "wait_share", "list_usd")} | {
                "peak": r["queue"].get("peak_in_service"), "mean_wait_s": r["queue"].get("mean_wait_s")}
        print(json.dumps(res, indent=1), "dir", tmp)
        return res
    finally:
        _paths["out"] = OUT


def ping():
    """One Flash-Lite call through the plain client (an engineering ledger row)."""
    ensure_key()
    from natureswarm.llm import LLMClient
    c = LLMClient(max_concurrency=1, timeout_s=60, max_retries=2, use_cache=False)
    r = c.generate(CHEAP, "Reply with the single word OK.", None, temperature=0.7, seed=1, max_output_tokens=16, thinking=0)
    cost = RC.list_cost(CHEAP, r.prompt_tokens, r.output_tokens + r.thought_tokens)
    ledger_write({"row": "check", "stage": "engineering", "model": CHEAP, "text": r.text[:20],
                  "latency_s": round(r.latency_s, 2), "api_usd": round(cost, 6)})
    print("ping:", repr(r.text[:20]), f"{r.latency_s:.1f}s", f"${cost:.6f}")


# ----------------------------------------------------------------------------- projection
def project(write: bool = False) -> dict:
    """US$ per episode by key: the smoke episode of the same model and design, scaled to the cell by the dry run's ratio
    of prompt characters per episode, or the stored value of the same cell if that is larger; without a smoke episode,
    the stored value. Then the projected cost of every block and the cumulative total with the block rule applied."""
    dryp = out() / "dry_run.json"
    dryres = json.loads(dryp.read_text()) if dryp.exists() else {}
    smoke = {}
    for r in ledger_rows():
        if r.get("row") == "episode" and r.get("stage") == "smoke":
            smoke[(r["model"], r["arm"])] = r

    def proxy(model, arm, cond, n):
        ds = [dryres.get(f"{model}|{arm}|{cond}|{w}|{n}") for w in WORLDS]
        ds = [d for d in ds if d]
        return sum(d["chars"] for d in ds) / len(ds) if ds else None

    per, how = {}, {}
    for st in ORDER:
        model, conds, n, arms = STAGES[st]
        for c in conds:
            for a in arms:
                k = f"{model}|{a}|{c}|{n}"
                base = START.get(k, START.get(f"{model}|{a}|*|{n}"))
                s = smoke.get((model, a))
                if s is not None:
                    p0, p1 = proxy(model, a, s["cond"], int(s["n"])), proxy(model, a, c, n)
                    if p0 and p1:
                        est = round(float(s["list_usd"]) * p1 / p0, 4)
                        per[k] = max(est, base) if base is not None else est
                        how[k] = (f"smoke {s['cond']} {s['n']} drones (US${float(s['list_usd']):.3f}) x dry-run ratio "
                                  f"{p1 / p0:.2f} = {est:.3f}" + (f"; the larger of this and the stored value {base:.3f}"
                                                                 if base is not None else ""))
                        continue
                per[k], how[k] = base, "stored episodes of the same cell (no smoke episode of this model and design)"
    rows, cum = [], ledger_total()
    for b in blocks():
        cost = sum(per[key(e)] for e in block_entries(*b))
        fits = cum + SAFETY * cost <= BLOCK_LIMIT
        if fits:
            cum += cost
        rows.append({"block": list(b), "episodes": len(block_entries(*b)), "projected_usd": round(cost, 3),
                     "starts": fits, "cumulative_usd": round(cum, 3)})
    pj = {"per_episode": per, "source": how, "blocks": rows, "spent_at_projection": round(ledger_total(), 6),
          "projected_total_usd": round(cum, 2), "cap": CAP, "block_limit": BLOCK_LIMIT, "safety": SAFETY,
          "written": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    if write:
        (out() / "projections.json").write_text(json.dumps(pj, indent=1))
    return pj


def status():
    print(f"ledger total ${ledger_total():.4f} of ${CAP:.2f} (smoke episodes ${smoke_total():.4f})")
    for b in blocks():
        es = block_entries(*b)
        print(f"  {b[0]:6s} seed {b[1]}: {sum(done(e) for e in es)}/{len(es)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "dry", "fake", "ping", "smoke", "project", "run", "status"])
    ap.add_argument("--stage", default=",".join(ORDER))
    ap.add_argument("--parallel", type=int, default=8, help="episodes at once within a block")
    ap.add_argument("--inflight-blocks", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--argon-concurrency", type=int, default=32)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--go", action="store_true", help="phase 2: the registration has been reviewed and committed")
    a = ap.parse_args()
    if a.cmd == "plan":
        for st in ORDER:
            es = entries((st,))
            print(st, len(es), "episodes;", STAGES[st])
        print("total", len(entries()))
        return
    if a.cmd == "status":
        return status()
    if a.cmd == "dry":
        return dry()
    if a.cmd == "fake":
        return fake()
    if a.cmd == "ping":
        return ping()
    if a.cmd == "project":
        print(json.dumps(project(a.write), indent=1))
        return
    out().mkdir(parents=True, exist_ok=True)
    proc = f"{a.cmd}-{os.getpid()}"
    if a.cmd == "smoke":
        es = [e for e in smoke_entries() if not done(e)]
        client, router = make_client(proc, a.concurrency, a.argon_concurrency, smoke=True)
        order = sorted(es, key=lambda e: (e["model"] == ARGON, e["arm"] == "pipe"))      # cheapest first
        st = {"ran": 0, "failed": 0, "stopped": 0}
        for e in order:
            s = run_entries([e], client, router, proc, 1)
            for k2 in st:
                st[k2] += s[k2]
        print(f"smoke done: {st}; smoke episodes ${smoke_total():.4f}; ledger ${ledger_total():.4f}", flush=True)
        return
    if not a.go:
        raise SystemExit("the main run is phase 2: it starts only after the registration has been reviewed and committed "
                         "(then pass --go)")
    if not PREREG.exists():
        raise SystemExit(f"{PREREG} is missing")
    stages = tuple(s for s in a.stage.split(",") if s)
    client, router = make_client(proc, a.concurrency, a.argon_concurrency)
    print(json.dumps(run_blocks(stages, client, router, proc, a.parallel, a.inflight_blocks)), flush=True)
    print(f"ledger ${ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
