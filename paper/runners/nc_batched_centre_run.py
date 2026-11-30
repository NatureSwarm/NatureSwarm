#!/usr/bin/env python3
"""A batched coordinator (pre-registered in registrations/prereg_batched_centre.md).

centre-batched (rescueenv/centre_batched.py): the span study's raw-report coordinator, run by the three cheap models,
called once per batch of at most 8 idle drones at each decision tick instead of once for all idle drones; every call
reads the single-call coordinator's prompt with its list of drones to order restricted to its batch, plus the orders
already given at this tick in the earlier calls. Span-of-control worlds (rescueenv/span.py: simple and complex, 32 and
128 drones, the base station network reaching every drone; seeds 0-2), with the span study's engine settings
(scripts/nc_span_run.py engine_settings) and its episode code path (scripts/nc_span_run.py episode(), SpanEngine).
bind() points the span runner's output directory at experiments/nc/batched_centre/span and its world module at
BatchedWorlds (centre-batched from rescueenv/centre_batched.py, every other design from rescueenv/span.py unchanged).
Importing this module changes nothing.

Spend ledger: experiments/nc/batched_centre/spend.jsonl (one row per episode, per failed attempt and per process).
Hard cap US$40 of live API spend; one runner process at a time (a lock file); `run` refuses to start unless the
pre-registration is committed and its first commit is on the remote branch.

  python3 scripts/nc_batched_centre_run.py dry          # rule-based dry run (random orders; no call), seed 0
  python3 scripts/nc_batched_centre_run.py replay       # the stored 8-drone single-call episodes through the batched
                                                        # class, from the call cache only (no call can be made)
  python3 scripts/nc_batched_centre_run.py project      # cost projection and the budget rule
  python3 scripts/nc_batched_centre_run.py run --parallel 8 --concurrency 8
  python3 scripts/nc_batched_centre_run.py status
  python3 scripts/nc_batched_centre_run.py gzip-logs    # compress the decision logs (.logs.jsonl -> .gz)
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import fcntl
import gzip
import json
import math
import random
import shutil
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
from natureswarm.rescueenv import centre_batched as CB  # noqa: E402
from natureswarm.rescueenv import span as RS  # noqa: E402

OUT = ROOT / "experiments/nc/batched_centre"
SPAN_OUT = OUT / "span"
LEDGER = OUT / "spend.jsonl"
DRY = OUT / "dry_run.json"
PROJ = OUT / "projection.json"
REPLAY = OUT / "replay.json"
LOCK = OUT / "runner.lock"
PREREG = ROOT / "paper_nc/notes/prereg_batched_centre.md"
STORED = ROOT / "experiments/nc/span"              # the single-call coordinator (hierarchy) and the local designs
HARD_CAP = 40.0                        # US$ of live API spend, this study in all
CEILING = 38.0                         # no episode starts if ledger + reserves in flight + its reserve exceed this
GUARD_MARGIN = 0.5                     # live guard: no call starts once ledger + spend in flight > HARD_CAP - this
MIN_FREE = 2e9                         # bytes free on / below which no episode starts (it waits)

DESIGN = CB.DESIGN                     # centre-batched
SINGLE = "hierarchy"                   # the single-call coordinator of the span study
CHEAP = list(SR.MODELS)                # Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B
WORLDS = list(SR.RESCUE_WORLDS)        # simple, complex
SIZES = [32, 128]                      # the registered sizes
SEEDS = list(SR.SEEDS)                 # 0, 1, 2
RESERVE = {32: 0.12, 128: 1.20}        # US$ held per episode in flight (registered; about 2 x the largest 'mean')
ATTEMPTS = 8
TRANSIENT = ("HTTP 403", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "giving up after", "Timeout",
             "ConnectionError", "RemoteDisconnected", "SSLError", "ProxyError")


# ----------------------------------------------------------------------------- the span runner, pointed at this study
class BatchedWorlds:
    """Stands in for rescueenv.span inside scripts/nc_span_run.py episode() (bound by bind(), never at import):
    centre-batched is built from rescueenv/centre_batched.py; every other design and every other name is
    rescueenv.span's."""

    def __getattr__(self, name):
        return getattr(RS, name)

    @staticmethod
    def make(world, n, design, engine, seed, base_reach=True, coord_floor=2000):
        if design == DESIGN:
            if not base_reach or coord_floor != 2000:
                raise ValueError("the batched coordinator runs only in the span study's configuration")
            return CB.make(world, n, engine, seed)
        return RS.make(world, n, design, engine, seed, base_reach, coord_floor)


def bind(out: Path = None):
    """Point the span runner at this study (output directory and world module; engine settings unchanged)."""
    SR.OUT = out or SPAN_OUT
    SR.RS = BatchedWorlds()


def jobs(models=None, worlds=None, sizes=None, seeds=None) -> list:
    return [("rescue", w, n, DESIGN, m, s) for m in (models or CHEAP) for w in (worlds or WORLDS)
            for n in (sizes or SIZES) for s in (seeds if seeds is not None else SEEDS)]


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


# ----------------------------------------------------------------------------- the registration and the single runner
def git(*args) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def registered() -> tuple:
    """(ok, commit or reason): the pre-registration is committed and its first commit is on the remote branch."""
    if not PREREG.exists():
        return False, "the pre-registration does not exist"
    rel = str(PREREG.relative_to(ROOT))
    if not git("ls-files", rel):
        return False, "the pre-registration is not committed"
    first = git("log", "--diff-filter=A", "--format=%H", "--", rel).splitlines()
    if not first or not git("branch", "-r", "--contains", first[-1]):
        return False, "the registration commit is not on the remote"
    return True, first[-1]


def single_runner(path: Path = None):
    """An exclusive lock held for the life of the process (released by the system when the process ends)."""
    path = path or LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise SystemExit("another runner process of this study is running")
    return fh


# ----------------------------------------------------------------------------- running
def run(jobs_: list, client, cap: float = CEILING, parallel: int = 8, proc: str = "run", ledger: Path = None,
        sleep=time.sleep, free=None) -> tuple:
    """Episodes through scripts/nc_span_run.py episode() (bind() first). An episode starts only if the ledger total, the
    reserves of this process's episodes in flight and its own reserve stay at or below min(cap, CEILING); otherwise it
    is refused (no call). A failed attempt (API error, e.g. the transient Gemini HTTP 403) is logged with its spend and
    rerun after a pause (its calls come from the cache). The score is not printed or logged (blind until the
    analysis)."""
    assert SR.OUT != STORED and isinstance(SR.RS, BatchedWorlds), "bind() first"
    st = {"reserved": 0.0, "ran": 0}
    lk = threading.Lock()
    top = min(cap, CEILING, HARD_CAP)

    def one(j):
        if SR.done(j):
            return json.loads(SR.path(j).read_text())
        hold = RESERVE[j[2]]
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
                    ledger_write({"row": "failed_attempt", "proc": proc, "job": list(j), "attempt": attempt,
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
        api = (rec.get("api") or {}).get("cost_usd", 0.0)
        C = rec.get("calls") or []
        pin, pout = sum(c[3] for c in C), sum(c[4] for c in C)
        lst = list_cost(j[4], pin, pout)
        with lk:
            st["ran"] += 1
        ledger_write({"row": "episode", "proc": proc, "model": j[4], "world": j[1], "n": j[2], "design": j[3],
                      "seed": j[5], "api_usd": round(api, 6), "list_usd": round(lst, 6), "calls": len(C),
                      "prompt_tokens": pin, "output_tokens": pout,
                      "truncated": sum(1 for c in C if c[5] in ("MAX_TOKENS", "length")), "wall_s": rec.get("wall_s")},
                     ledger)
        print(f"[{proc}] {j[4]} {j[1]}-{j[2]} s{j[5]} done: calls={len(C)} api=${api:.4f} list=${lst:.4f} "
              f"wall={rec.get('wall_s')}s ledger=${ledger_total(path=ledger):.3f}", flush=True)
        return rec

    jobs_ = sorted(jobs_, key=lambda j: (-j[2], j[4], j[1], j[5]))     # the largest teams first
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


# ----------------------------------------------------------------------------- dry run, replay and projection
def dry(path: Path = DRY) -> dict:
    """Before registration: the span runner's rule-based dry run (random orders; no call) of the batched coordinator and,
    for the ratios, of the single-call coordinator, on seed 0 of both worlds with 8, 32 and 128 drones (8: the batched
    coordinator must reproduce the single-call coordinator exactly). Per cell: calls, prompt characters (system
    included), coordinator calls, orders, and for the batched coordinator the calls per decision tick and the
    characters per line of the orders-already-given section."""
    bind()
    res = json.loads(path.read_text()) if path.exists() else {}
    for w in WORLDS:
        for n in [8] + SIZES:
            for d in (SINGLE, DESIGN):
                k = f"rescue|{w}|{n}|{d}"
                if k in res:
                    continue
                rows = []
                rec = SR.episode(("rescue", w, n, d, "dry", 0), None, policy=SR.dry_policy(rows))
                sp = rec["result"]["span"]
                out = {"calls": len(rows), "chars": sum(r[1] for r in rows),
                       "coord_calls": sum(1 for r in rows if r[0] < 0), "orders": sum(r[2] for r in rows),
                       "ticks": len({c[0] for c in sp["calls"]})}
                if d == DESIGN:
                    B = sp["batched"]
                    out["given_lines"] = sum(b[5] for b in B)
                    out["given_chars"] = sum(b[6] for b in B)
                    out["max_calls_per_tick"] = max(b[3] for b in B)
                res[k] = out
                print(k, out, flush=True)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(res, indent=1))
    return res


def cache_client():
    """An LLM client that serves the call cache only: a call that is not cached raises LookupError; no request can be
    made (as scripts/nc_read_padding_run.py)."""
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

        def _session(self):
            raise LookupError("blocked")
    return CacheOnly()


def stored(world: str, n: int, seed: int, model: str, design: str = SINGLE) -> dict:
    p = STORED / "rescue" / model.replace("/", "_") / f"{world}-{n}" / design / f"s{seed}.json"
    return json.loads(p.read_text())


def replay_one(model: str, world: str, seed: int) -> dict:
    """The stored 8-drone single-call episode run through the batched class from the call cache only: identical
    prompts give identical cache keys, so the episode must be reproduced exactly with no call made."""
    rec = stored(world, 8, seed, model)
    eng = SR.SpanEngine(cache_client(), model, temperature=0.7, base_seed=seed, **SR.engine_settings("rescue", model))
    try:
        res = CB.make(world, 8, eng, seed).run()
    except LookupError as e:
        return {"model": model, "world": world, "seed": seed, "ok": False, "error": str(e)}
    new = json.loads(json.dumps(res, default=str))
    sp = dict(new["span"])
    batched = sp.pop("batched")
    sp.pop("batched_cols")
    out = {k: new.get(k) == rec["result"].get(k) for k in ("score", "auc", "curve", "counts", "choices", "tasks")}
    out["span"] = sp == rec["result"]["span"]
    out["calls"] = [c[:6] for c in eng.rec.rows] == [c[:6] for c in rec["calls"]]   # batch, tick, agent, tokens, finish
    out["one_batch_per_tick"] = all(b[3] == 1 for b in batched)
    out["ok"] = all(out.values())
    return {"model": model, "world": world, "seed": seed, **out, "calls_n": len(eng.rec.rows),
            "api_calls": eng.rec.api_calls, "api_cost": eng.rec.api_cost}


def replay(path: Path = REPLAY) -> dict:
    rows = []
    for m in CHEAP:
        for w in WORLDS:
            for s in SEEDS:
                r = replay_one(m, w, s)
                rows.append(r)
                print(f"replay {m} {w}-8 s{s}: ok={r['ok']} calls={r.get('calls_n')} api_calls={r.get('api_calls')}",
                      flush=True)
    out = {"episodes": rows, "all_ok": all(r["ok"] for r in rows),
           "api_calls": sum(r.get("api_calls", 0) for r in rows)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out


def stored_calls(rec: dict) -> list:
    """[(idle drones ordered, prompt tokens, output tokens, prompt characters)] of a stored single-call episode's
    coordinator calls (mechanism log joined with the call records by tick and agent)."""
    tok = {(c[1], c[2]): c for c in rec["calls"]}
    out = []
    for t, agent, ready, menu, sites, missing, chars in rec["result"]["span"]["calls"]:
        c = tok.get((t, agent))
        if c is not None and ready > 0:
            out.append((ready, c[3], c[4], chars))
    return out


def projection(dry_res: dict = None) -> dict:
    """List-price projection per episode (list price = API spend for uncached calls) from the stored single-call episode
    of the same cell (span study). Estimate 'split': every stored call with k idle drones becomes ceil(k / 8) calls,
    call j with the stored prompt tokens plus the orders-already-given section of 8 j lines (characters per line from
    the dry run, tokens per character of that stored call) and 120 characters for the changed lines, and each with the
    stored call's output tokens (writing 8 orders is assumed to cost as much as writing all of them). Estimate 'ratio'
    (as the planner-tool study): the stored calls times the dry run's ratio of batched to single-call calls, prompt
    tokens per call times the dry run's ratio of characters per call, output tokens per call unchanged. 'mean' = the
    larger of the two; 'high' = 1.5 x 'mean'."""
    dry_res = dry_res if dry_res is not None else json.loads(DRY.read_text())
    out = {}
    for w in WORLDS:
        for n in SIZES:
            b, a = dry_res[f"rescue|{w}|{n}|{DESIGN}"], dry_res[f"rescue|{w}|{n}|{SINGLE}"]
            r_calls = b["calls"] / a["calls"]
            r_tok = (b["chars"] / b["calls"]) / (a["chars"] / a["calls"])
            per_line = b["given_chars"] / max(1, b["given_lines"])
            for m in CHEAP:
                for s in SEEDS:
                    C = stored_calls(stored(w, n, s, m))
                    calls = sum(math.ceil(k / CB.BATCH) for k, _, _, _ in C)
                    pin = sum(p + (p / ch) * (CB.BATCH * j * per_line + 120)
                              for k, p, o, ch in C for j in range(math.ceil(k / CB.BATCH)))
                    pout = sum(o * math.ceil(k / CB.BATCH) for k, p, o, ch in C)
                    split = list_cost(m, pin, pout)
                    ratio = list_cost(m, sum(p for _, p, _, _ in C) / len(C) * r_tok * len(C) * r_calls,
                                      sum(o for _, _, o, _ in C) / len(C) * len(C) * r_calls)
                    mean = max(split, ratio)
                    out[(w, n, m, s)] = {"calls": calls, "prompt_tokens": pin, "output_tokens": pout,
                                         "split": split, "ratio": ratio, "mean": mean, "high": 1.5 * mean,
                                         "r_calls": r_calls, "r_tok": r_tok, "chars_per_given_line": per_line}
    return out


def step_jobs(step: int) -> list:
    """The registered budget steps: 0 every cell (36 episodes); 1 without seed 2 at 128 drones (30); 2 with seed 0 only
    at 128 drones (24). 32 drones always run on seeds 0-2."""
    keep = {0: SEEDS, 1: [0, 1], 2: [0]}[step]
    return [j for j in jobs() if j[2] != 128 or j[5] in keep]


def budget_rule(proj: dict, ledger: float = None) -> int:
    """The registered rule: the first step whose episodes satisfy ledger + 1.25 x their 'mean' <= CEILING; -1 if
    none (no episode runs)."""
    led = ledger_total() if ledger is None else ledger
    for step in (0, 1, 2):
        tot = sum(proj[(j[1], j[2], j[4], j[5])]["mean"] for j in step_jobs(step))
        if led + 1.25 * tot <= CEILING:
            return step
    return -1


def proj_summary(proj: dict) -> dict:
    out = {}
    for name, sel in (("32 drones", lambda k: k[1] == 32), ("128 drones", lambda k: k[1] == 128),
                      ("all", lambda k: True)):
        ks = [k for k in proj if sel(k)]
        out[name] = {"episodes": len(ks), "mean": sum(proj[k]["mean"] for k in ks),
                     "high": sum(proj[k]["high"] for k in ks), "calls": sum(proj[k]["calls"] for k in ks)}
    for m in CHEAP:
        for n in SIZES:
            ks = [k for k in proj if k[1] == n and k[2] == m]
            out[f"{m} {n}"] = {"episodes": len(ks), "max_mean": max(proj[k]["mean"] for k in ks),
                               "mean": sum(proj[k]["mean"] for k in ks) / len(ks)}
    return out


def gzip_logs(base: Path = SPAN_OUT) -> int:
    k = 0
    for f in sorted(base.glob("rescue/*/*/*/s*.logs.jsonl")):
        with open(f, "rb") as src, gzip.open(str(f) + ".gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
        f.unlink()
        k += 1
    return k


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "replay", "project", "run", "status", "gzip-logs"])
    ap.add_argument("--models", default="")
    ap.add_argument("--worlds", default="")
    ap.add_argument("--sizes", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--cap", type=float, default=CEILING)
    ap.add_argument("--proc", default="B1")
    a = ap.parse_args()
    if a.cmd == "dry":
        dry()
        return
    if a.cmd == "replay":
        r = replay()
        print(f"all ok: {r['all_ok']}; calls not served from the cache: {r['api_calls']}")
        return
    if a.cmd == "project":
        P = projection()
        for k, v in sorted(P.items()):
            if k[3] == 0:
                print("  ", k, {x: round(y, 4) for x, y in v.items()})
        S = proj_summary(P)
        for k, v in S.items():
            print("total", k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in v.items()})
        step = budget_rule(P)
        PROJ.write_text(json.dumps({"cells": {"|".join(map(str, k)): v for k, v in sorted(P.items())},
                                    "summary": S, "ledger": ledger_total(), "step": step,
                                    "episodes": len(step_jobs(step)) if step >= 0 else 0}, indent=1))
        print(f"ledger ${ledger_total():.3f}; budget step the rule allows now: {step}")
        return
    if a.cmd == "gzip-logs":
        print(f"compressed {gzip_logs()} decision logs")
        return
    bind()
    if a.cmd == "status":
        js = jobs()
        print(f"ledger ${ledger_total():.3f}; {sum(SR.done(j) for j in js)} of {len(js)} episodes done")
        return
    ok, why = registered()
    if not ok:
        raise SystemExit(f"not registered: {why}")
    lock = single_runner()
    step = budget_rule(projection())
    if step < 0:
        raise SystemExit("the budget rule allows no episode")
    js = step_jobs(step)
    if a.models:
        js = [j for j in js if j[4] in a.models.split(",")]
    if a.worlds:
        js = [j for j in js if j[1] in a.worlds.split(",")]
    if a.sizes:
        js = [j for j in js if j[2] in [int(x) for x in a.sizes.split(",")]]
    if a.seeds:
        js = [j for j in js if j[5] in [int(x) for x in a.seeds.split(",")]]
    client = make_client(a.concurrency)
    random.Random(0).shuffle(js)
    print(f"registration {why[:12]}; budget step {step}; {len(js)} episodes "
          f"({sum(1 for j in js if not SR.done(j))} to run); cap ${a.cap:.2f}; ledger ${ledger_total():.3f}", flush=True)
    st, fails = run(js, client, a.cap, a.parallel, proc=a.proc)
    print(f"done: {st['ran']} run, {fails} failed; ledger ${ledger_total():.3f}", flush=True)
    lock.close()


if __name__ == "__main__":
    main()
