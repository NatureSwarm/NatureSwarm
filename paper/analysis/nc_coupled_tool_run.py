#!/usr/bin/env python3
"""The coordinator with a planner tool in coupled districts (pre-registered in registrations/prereg_coupled_tool.md).

Arm: centre-tool (rescueenv/centre_plus.py tool_class, arm E of registrations/prereg_planner_tool.md, unchanged): the
state-table coordinator that also reads the greedy planner's proposed assignment and may accept it or change any
order; a drone without a valid order follows the proposal. Worlds: the coupled districts of
registrations/prereg_coupled_worlds.md (rescueenv/coupled.py, unchanged: the span worlds, simple and complex, with a
fraction c of every donor district's victims moved into its hotspot), 64 drones, c = 0.25, 0.5 and 0.75, seeds 0-2,
the three cheap models with the span runner's engine settings (scripts/nc_span_run.py engine_settings). c = 0 is the
stored planner-tool study's 64-drone cells (experiments/nc/planner_tool/span), which this runner's path reproduces
from the call cache (replay; tests/test_coupled_tool.py).

This module is a thin wrapper: the centre-tool class of rescueenv/centre_plus.py inside the coupled-world mixin of
rescueenv/coupled.py (coupled_class), built by CoupledToolWorlds.make() below; every other design is rescueenv/coupled.py
make() unchanged. Episodes run through the span runner's code path (scripts/nc_span_run.py episode(), SpanEngine,
CallRec); bind() points its output directory at experiments/nc/coupled_tool/episodes and its world module at
CoupledToolWorlds (world names 'simple-c75' as in the coupled study). Importing this module changes nothing.

Spend ledger: experiments/nc/coupled_tool/spend.jsonl (one row per episode, per failed attempt and per process). Hard
cap US$15 of live API spend; one runner process at a time. Scores are never printed or written to the ledger.

  python3 scripts/nc_coupled_tool_run.py dry           # rule-based dry run (random orders; no call), seed 0
  python3 scripts/nc_coupled_tool_run.py replay --tmp DIR   # c = 0 from the call cache only (no request)
  python3 scripts/nc_coupled_tool_run.py project       # cost projection and the budget rule
  python3 scripts/nc_coupled_tool_run.py run --parallel 6 --concurrency 8
  python3 scripts/nc_coupled_tool_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import gzip
import json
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
from natureswarm.rescueenv import centre_plus as CP  # noqa: E402
from natureswarm.rescueenv import coupled as CW  # noqa: E402
from natureswarm.rescueenv import span as RS  # noqa: E402

OUT = ROOT / "experiments/nc/coupled_tool"
EPIS = OUT / "episodes"
LEDGER = OUT / "spend.jsonl"
DRY = OUT / "dry_run.json"
REPLAY = OUT / "replay_c0.json"
TOOL_SPAN = ROOT / "experiments/nc/planner_tool/span"     # the stored c = 0 cells (planner-tool study)
HARD_CAP = 15.0                       # US$ of live API spend, this study in all
CEILING = 13.0                        # no episode starts if ledger + reserves in flight + its reserve exceed this
GUARD_MARGIN = 0.5                    # live guard: no call starts once ledger + spend in flight > HARD_CAP - this
MIN_FREE = 2e9                        # bytes free on / below which no episode starts (it waits)

TOOL = CP.TOOL_DESIGN                 # centre-tool
CHEAP = list(SR.MODELS)               # Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B
WORLDS = list(SR.RESCUE_WORLDS)       # simple, complex
N = 64                                # the coupled study's decisive size
SEEDS = list(SR.SEEDS)                # 0, 1, 2
STAGES = {"s75": [0.75], "smid": [0.25, 0.5], "s0": [0.0]}
PRIORITY = ["s75", "s0", "smid"]      # s0 runs only for c = 0 cells that do not replay identically
ATTEMPTS = 8
TRANSIENT = ("HTTP 403", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "giving up after", "Timeout",
             "ConnectionError", "RemoteDisconnected", "SSLError", "ProxyError", "Connection")


# ----------------------------------------------------------------------------- the span runner, pointed at this study
def make_tool(kind: str, n: int, engine, seed: int, c: float):
    """centre-tool (rescueenv/centre_plus.py tool_class, unchanged) in the coupled world (rescueenv/coupled.py
    coupled_config and coupled_class, unchanged)."""
    cfg = CW.coupled_config(kind, n, c)
    return CW.coupled_class(CP.tool_class(cfg.districts))(cfg, CP.TOOL_ORG, engine, seed)


class CoupledToolWorlds:
    """Stands in for rescueenv.span inside scripts/nc_span_run.py episode() (bound by bind(), never at import): the
    world name carries the coupling ('simple-c75'); centre-tool is built by make_tool(), every other design by
    rescueenv/coupled.py make()."""

    def __getattr__(self, name):
        return getattr(RS, name)

    @staticmethod
    def make(world, n, design, engine, seed, base_reach=True, coord_floor=2000):
        if not base_reach or coord_floor != 2000:
            raise ValueError("the coupled worlds run only in the span study's configuration")
        kind, c = CW.parse_world(world)
        if design == TOOL:
            return make_tool(kind, n, engine, seed, c)
        return CW.make(kind, n, design, engine, seed, c)


def bind(out: Path = None):
    """Point the span runner at this study (output directory and world module; engine settings unchanged)."""
    SR.OUT = out or EPIS
    SR.RS = CoupledToolWorlds()


def jobs(levels=None, models=None, worlds=None, seeds=None) -> list:
    return [("rescue", CW.world_name(w, c), N, TOOL, m, s) for m in (models or CHEAP) for w in (worlds or WORLDS)
            for c in (levels if levels is not None else [0.75, 0.25, 0.5]) for s in (seeds if seeds is not None
                                                                                 else SEEDS)]


def stage_jobs(stage: str) -> list:
    return jobs(levels=STAGES[stage])


# ----------------------------------------------------------------------------- ledger
_lock = threading.Lock()


def ledger_rows(path: Path = None) -> list:
    path = path or LEDGER
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def ledger_total(path: Path = None) -> float:
    """API spend (US$) of every row that paid for calls: episodes and failed attempts."""
    return sum(float(r.get("api_usd", 0.0)) for r in ledger_rows(path) if r.get("row") in ("episode", "failed_attempt"))


def ledger_write(row: dict, path: Path = None):
    path = path or LEDGER
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as fh:
            fh.write(json.dumps(dict(row, t=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))) + "\n")


def list_cost(model: str, prompt_tokens: float, output_tokens: float) -> float:
    from natureswarm.llm import PRICES_PER_M
    pi, po = PRICES_PER_M[model]
    return (prompt_tokens * pi + output_tokens * po) / 1e6


class SpendCap(RuntimeError):
    pass


_LIVE = set()                          # the Spend wrappers of this process's attempts in flight
_LEDGER_CACHE = {"t": 0.0, "usd": 0.0, "path": None}


def _ledger_cached(path: Path = None, every: float = 15.0) -> float:
    now = time.time()
    if now - _LEDGER_CACHE["t"] > every or _LEDGER_CACHE["path"] != path:
        _LEDGER_CACHE.update(t=now, usd=ledger_total(path=path), path=path)
    return _LEDGER_CACHE["usd"]


class Spend:
    """Client wrapper for one attempt at an episode: the API spend of its uncached calls. It changes no call. Live guard:
    no call starts once the ledger total plus the spend of this process's attempts in flight exceeds HARD_CAP -
    GUARD_MARGIN (the attempt then fails, is logged and is not retried)."""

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


def make_client(concurrency: int = 8):
    from natureswarm.llm import LLMClient
    return LLMClient(max_concurrency=concurrency, timeout_s=600, max_retries=30)


def wait_for_disk(sleep=time.sleep, free=None, proc="run"):
    """Pause (60 s steps) while less than MIN_FREE bytes are free on /."""
    free = free or (lambda: shutil.disk_usage("/").free)
    while free() < MIN_FREE:
        print(f"[{proc}] less than 2 GB free on /; waiting", flush=True)
        sleep(60.0)


def gzip_log(job):
    """Gzip the decision log the span runner wrote next to the episode (<episode>.logs.jsonl -> .logs.jsonl.gz)."""
    p = SR.path(job).with_suffix(".logs.jsonl")
    if p.exists():
        with open(p, "rb") as src, gzip.open(str(p) + ".gz", "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)
        p.unlink()


# ----------------------------------------------------------------------------- projection and the budget rule
def stored_c0(world: str, model: str, seed: int, n: int = N):
    """The stored c = 0 episode of a cell (planner-tool study), or None."""
    p = TOOL_SPAN / "rescue" / model.replace("/", "_") / f"{world}-{n}" / TOOL / f"s{seed}.json"
    return json.loads(p.read_text()) if p.exists() else None


def dry(path: Path = DRY) -> dict:
    """Before registration: the span runner's rule-based dry run (random orders; no call) of centre-tool on seed 0 of
    both worlds at every coupling (0 to 0.75), 64 drones: calls and prompt characters."""
    bind()
    res = json.loads(path.read_text()) if path.exists() else {}
    for w in WORLDS:
        for c in [0.0, 0.25, 0.5, 0.75]:
            k = f"{w}|{N}|{c}|{TOOL}"
            if k in res:
                continue
            rows = []
            SR.episode(("rescue", CW.world_name(w, c), N, TOOL, "dry", 0), None, policy=SR.dry_policy(rows))
            res[k] = {"calls": len(rows), "chars": sum(r[1] for r in rows),
                      "coord_calls": sum(1 for r in rows if r[0] < 0), "orders": sum(r[2] for r in rows)}
            print(k, res[k], flush=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res, indent=1))
    return res


def projection(dry_res: dict = None, levels=(0.0, 0.25, 0.5, 0.75)) -> dict:
    """List-price projection per job: the stored c = 0 episode of the same cell (planner-tool study; world, model,
    seed; all calls priced as made) times the dry run's ratio of prompt characters at c to those at c = 0 (seed 0,
    the same world); 'high' = 1.5 x 'mean'. As the coupled study's projection."""
    dry_res = dry_res if dry_res is not None else json.loads(DRY.read_text())
    out = {}
    for j in jobs(levels=list(levels)):
        _, wc, n, d, m, s = j
        w, c = CW.parse_world(wc)
        rec = stored_c0(w, m, s)
        C = rec["calls"]
        base = list_cost(m, sum(x[3] for x in C), sum(x[4] for x in C))
        r = dry_res[f"{w}|{n}|{c}|{d}"]["chars"] / dry_res[f"{w}|{n}|0.0|{d}"]["chars"]
        out[j] = {"c0": base, "ratio": r, "mean": base * r, "high": 1.5 * base * r}
    return out


def stage_totals(proj: dict, done=None) -> dict:
    """Projected 'mean' and 'high' of the jobs of each stage not yet done."""
    done = done or (lambda j: False)
    tot = {}
    for st in STAGES:
        js = [j for j in stage_jobs(st) if j in proj and not done(j)]
        tot[st] = {"episodes": len(js), "mean": sum(proj[j]["mean"] for j in js),
                   "high": sum(proj[j]["high"] for j in js)}
    return tot


def budget_rule(proj: dict, stages: list, ledger: float = None, done=None) -> list:
    """The registered rule: a stage runs only if the ledger total, plus the 'high' projection of the higher-priority
    stages that run, plus 1.25 x the stage's own 'mean' projection is at most CEILING. stages: the stages asked for
    (s0 only when a c = 0 cell did not replay identically). Decisions use only spend, never scores."""
    led = ledger_total() if ledger is None else ledger
    t = stage_totals(proj, done)
    allowed, committed = [], 0.0
    for st in PRIORITY:
        if st not in stages:
            continue
        if led + committed + 1.25 * t[st]["mean"] <= CEILING:
            allowed.append(st)
            committed += t[st]["high"]
    return allowed


def reserve(job, proj: dict) -> float:
    """US$ held per episode in flight: 2 x its 'mean' projection (at least US$0.01)."""
    return max(0.01, 2.0 * proj[job]["mean"])


# ----------------------------------------------------------------------------- running
def run(jobs_: list, client, cap: float = CEILING, parallel: int = 6, proc: str = "run", ledger: Path = None,
        sleep=time.sleep, free=None, proj: dict = None) -> tuple:
    """Episodes through scripts/nc_span_run.py episode() (bind() first). An episode starts only if the ledger total, the
    reserves of this process's episodes in flight and its own reserve stay at or below min(cap, CEILING); otherwise it
    is refused (no call). A failed attempt (API error, e.g. the transient Gemini HTTP 403) is logged with its spend and
    rerun after a pause (its calls come from the cache). The score is not printed or logged (blind until the
    analysis)."""
    assert SR.OUT != ROOT / "experiments/nc/span" and isinstance(SR.RS, CoupledToolWorlds), "bind() first"
    proj = proj if proj is not None else projection()
    st = {"reserved": 0.0, "ran": 0}
    lk = threading.Lock()
    top = min(cap, CEILING, HARD_CAP)

    def one(j):
        if SR.done(j):
            return json.loads(SR.path(j).read_text())
        hold = reserve(j, proj) if client is not None else 0.0
        wait_for_disk(sleep, free, proc)
        with lk:
            paid = ledger_total(path=ledger)
            if paid + st["reserved"] + hold > top:
                raise SpendCap(f"cap ${top:.2f}: ${paid:.3f} spent, ${st['reserved']:.2f} held")
            st["reserved"] += hold
        rec = None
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
        gzip_log(j)
        api = (rec.get("api") or {}).get("cost_usd", 0.0)
        C = rec.get("calls") or []
        pin, pout = sum(c[3] for c in C), sum(c[4] for c in C)
        lst = list_cost(j[4], pin, pout)
        w_, c_ = CW.parse_world(j[1])
        with lk:
            st["ran"] += 1
        ledger_write({"row": "episode", "proc": proc, "model": j[4], "world": w_, "c": c_, "n": j[2], "design": j[3],
                      "seed": j[5], "api_usd": round(api, 6), "list_usd": round(lst, 6), "calls": len(C),
                      "prompt_tokens": pin, "output_tokens": pout,
                      "truncated": sum(1 for c in C if c[5] in ("MAX_TOKENS", "length")), "wall_s": rec.get("wall_s"),
                      "reserve_usd": round(hold, 4)}, ledger)
        print(f"[{proc}] {j[4]} {j[1]}-{j[2]} s{j[5]} done: calls={len(C)} api=${api:.4f} list=${lst:.4f} "
              f"wall={rec.get('wall_s')}s ledger=${ledger_total(path=ledger):.3f}", flush=True)
        return rec

    jobs_ = sorted(jobs_, key=lambda j: (-CW.parse_world(j[1])[1], j[4], j[1], j[5]))   # c = 0.75 first
    fails = 0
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
    snap = client.stats.snapshot()["total"] if client is not None else {}
    ledger_write({"row": "process", "proc": proc, "episodes_run": st["ran"], "failed": fails,
                  "client_api_usd": round(float(snap.get("api_cost_usd", 0.0)), 6),
                  "client_calls": snap.get("calls", 0), "client_cache_hits": snap.get("cache_hits", 0),
                  "client_prompt_tokens": snap.get("prompt_tokens", 0),
                  "client_output_tokens": snap.get("output_tokens", 0),
                  "client_reasoning_tokens": snap.get("thought_tokens", 0)}, ledger)
    return st, fails


# ----------------------------------------------------------------------------- replay of c = 0 from the call cache
def cache_only_client():
    """A client that answers only from the call cache (a miss raises; no request is made)."""
    import nc_coupled_run as NC
    return NC.cache_only_client()


def same_episode(new: dict, rec: dict) -> bool:
    """The replay criterion of the coupled study: result fields score, auc, curve, counts, span (with the change log)
    and choices, and the calls (first six columns)."""
    nr = json.loads(json.dumps(new["result"], default=str))          # the stored form (as episode() writes it)
    same = all(nr[k] == rec["result"][k] for k in ("score", "auc", "curve", "counts", "span", "choices"))
    return same and sorted(c[:6] for c in new["calls"]) == sorted(c[:6] for c in rec["calls"])


def replay(tmp: Path, parallel: int = 3, path: Path = REPLAY) -> dict:
    """Every stored c = 0 cell of the planner-tool study with 64 drones (both worlds, seeds 0-2, three models),
    replayed through this runner's path from the call cache (no request), compared with the stored episode."""
    bind(tmp)
    client = cache_only_client()
    js = jobs(levels=[0.0])
    out = {}

    def one(j):
        _, wc, n, d, m, s = j
        w, _c = CW.parse_world(wc)
        rec = stored_c0(w, m, s)
        if rec is None:
            return j, "no stored episode"
        try:
            new = SR.episode(j, client)
        except LookupError:
            return j, "not in the call cache"
        return j, "identical" if same_episode(new, rec) else "DIFFERENT"
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        for j, v in ex.map(one, js):
            out["|".join(map(str, j))] = v
            print(j, v, flush=True)
    summ = {"jobs": len(js), "identical": sum(v == "identical" for v in out.values()),
            "different": sum(v == "DIFFERENT" for v in out.values()),
            "missing": sum(v not in ("identical", "DIFFERENT") for v in out.values()), "cells": out}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summ, indent=1))
    return summ


def s0_jobs(path: Path = REPLAY) -> list:
    """The c = 0 cells this study must run itself: those whose replay was not identical."""
    if not path.exists():
        return stage_jobs("s0")
    cells = json.loads(path.read_text())["cells"]
    return [j for j in stage_jobs("s0") if cells.get("|".join(map(str, j))) != "identical"]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "replay", "project", "run", "status"])
    ap.add_argument("--tmp", default="")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--cap", type=float, default=CEILING)
    ap.add_argument("--proc", default="T1")
    a = ap.parse_args()
    if a.cmd == "dry":
        dry()
        return
    if a.cmd == "replay":
        r = replay(Path(a.tmp))
        print({k: v for k, v in r.items() if k != "cells"})
        return
    if a.cmd == "project":
        P = projection()
        for k, v in sorted(P.items()):
            if k[5] == 0:
                print("  ", k, {x: round(y, 4) for x, y in v.items()})
        for k, v in stage_totals(P).items():
            print("stage", k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items()})
        need = ["s75", "smid"] + (["s0"] if s0_jobs() else [])
        print(f"ledger ${ledger_total():.3f}; c = 0 cells to run here: {len(s0_jobs())}; "
              f"stages the budget rule allows now: {budget_rule(P, need)}")
        return
    bind()
    if a.cmd == "status":
        for stg in PRIORITY:
            js = stage_jobs(stg)
            print(f"{stg}: {sum(SR.done(j) for j in js)} of {len(js)} episodes done")
        print(f"ledger ${ledger_total():.3f}; free {shutil.disk_usage('/').free / 1e9:.1f} GB")
        return
    P = projection()
    s0 = s0_jobs()
    need = ["s75", "smid"] + (["s0"] if s0 else [])
    allowed = budget_rule(P, need, done=SR.done)
    js = []
    for stg in allowed:
        js += s0 if stg == "s0" else stage_jobs(stg)
    client = make_client(a.concurrency)
    random.Random(0).shuffle(js)
    print(f"{len(js)} episodes ({sum(1 for j in js if not SR.done(j))} to run); stages {allowed}; cap ${a.cap:.2f}; "
          f"ledger ${ledger_total():.3f}", flush=True)
    st, fails = run(js, client, a.cap, a.parallel, proc=a.proc, proj=P)
    print(f"done: {st['ran']} run, {fails} failed; ledger ${ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
