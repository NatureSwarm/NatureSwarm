#!/usr/bin/env python3
"""Runner of the search-methods study (development protocol registrations/evo_dev_protocol.md; confirmation
pre-registration registrations/prereg_evo_methods.md). Methods and genome logic: rescueenv/evo_methods.py.

Episodes run as in scripts/nc_evo_regimes_run.py (Gemini 2.5 Flash-Lite, temperature 0.7, the span runner's engine
settings: 700-token replies, thinking budget 0): experiments/nc/evo_methods/episodes/<model>/<regime>/<key>/s<seed>.json
(decision logs gzipped next to them, never committed). An episode stored there, or a held-out episode of the evolution
study (experiments/nc/evo_regimes/episodes), is read, never rerun. Calls of the team model are cached in one SQLite file
per lane (.cache/evo_methods/<lane>.sqlite; the call cache's key and record format, compact on disk); the stored call
cache (.cache/llm) is read as well. Operator-model calls (Gemini 4 Argon through OpenRouter, its default reasoning,
temperature 0.7) use the call cache .cache/llm and are logged one row each in
experiments/nc/evo_methods/<phase>/ops/<method>/<regime>/line<k>.jsonl.

Line histories: experiments/nc/evo_methods/<phase>/lines/<method>/<regime>/line<k>.json; winner evaluations on the
development evaluation seeds (phase dev) or the held-out seeds (phase conf): .../<phase>/eval/<method>/<regime>/line<k>.json.
Spend ledger: experiments/nc/evo_methods/spend.jsonl (one row per episode, operator call, failed attempt and process;
each row names its phase and lane). One runner process per lane (a lane is a set of regimes; an exclusive lock per
lane). An episode or operator call starts only if the lane's spend in its phase, the reserves in flight and its own
reserve stay within the lane cap given to the process; a live guard stops calls once the lane's spend plus the spend in
flight exceeds the cap plus US$1. `run` refuses to start unless the phase's protocol is committed and on the remote.

  python3 scripts/nc_evo_methods_run.py dry                  # rule-based teams and a scripted operator model
  python3 scripts/nc_evo_methods_run.py replay               # stored lines and episodes from stored files and cache
  python3 scripts/nc_evo_methods_run.py fingerprint          # behaviour fingerprints (synthetic world, no call)
  python3 scripts/nc_evo_methods_run.py project              # cost projection and the budget rule
  python3 scripts/nc_evo_methods_run.py run --phase dev --methods A,B,C,D,E --regimes R1 --lines 0,1 --cap 60
  python3 scripts/nc_evo_methods_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import fcntl
import glob
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from natureswarm.natureenv.common import DecisionEngine, stable_seed  # noqa: E402
from natureswarm.rescueenv import evo_methods as M  # noqa: E402
from natureswarm.rescueenv import evo_regimes as E  # noqa: E402

OUT = ROOT / "experiments/nc/evo_methods"
STORED = ROOT / "experiments/nc/evo_regimes/episodes"
STORED_LINES = ROOT / "experiments/nc/evo_regimes/evolve"
LEDGER = OUT / "spend.jsonl"
CACHE_DIR = ROOT / ".cache/evo_methods"
PROTOCOL = {"dev": ROOT / "paper_nc/notes/evo_dev_protocol.md", "conf": ROOT / "paper_nc/notes/prereg_evo_methods.md"}
MODEL = "gemini-2.5-flash-lite"
OPS_MODEL = "gemini-4-argon"                  # Google's Gemini API (from 2026-11-05, prereg_evo_methods.md C3)
OPS_MODEL_OR = "or/google/gemini-4-argon"      # the OpenRouter route of the same model, used until the HTTP 402 at
                                               # 08:56 UTC; its cached calls are replayed (Operator.ask)
OPS_PRICE = (2.0, 10.0)                       # US$ per 1M tokens, input and output (thinking billed as output); Google's
                                               # published paid-tier price through 2026-11-30, equal to OpenRouter's


def _register_ops_price():
    """Google's price of the operator model in the client's price table, at run time (marsi/llm.py is pinned by the
    frozen-file tests of other studies, so it is not edited)."""
    from natureswarm.llm import PRICES_PER_M
    PRICES_PER_M.setdefault(OPS_MODEL, OPS_PRICE)


_register_ops_price()
OPS_MAX_TOKENS = 16000
OPS_TEMPERATURE = 0.7
DEV_CAP = 230.0                                # the protocol's development cap (US$)
TOTAL_CAP = 500.0                              # the study's cap; the confirmation gets TOTAL_CAP - development spend
GUARD_MARGIN = 1.0
RESERVE = {"R0": 0.03, "R1": 0.30, "R2": 0.03, "T": 0.30}
OPS_RESERVE = 0.20
MIN_FREE = 1.5e9
ATTEMPTS = 8
TRANSIENT = ("HTTP 403", "HTTP 408", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "giving up after",
             "Timeout", "timed out", "ConnectionError", "RemoteDisconnected", "SSLError", "ProxyError", "Connection")


# ----------------------------------------------------------------------------- ledger
_ledger_lock = threading.Lock()


def ledger_rows(path: Path = None) -> list:
    p = path or LEDGER
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def ledger_write(row: dict, path: Path = None):
    p = path or LEDGER
    with _ledger_lock:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a") as fh:
            fh.write(json.dumps(dict(row, t=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))) + "\n")


def spent(phase: str = None, lane: str = None, path: Path = None) -> float:
    """API spend (US$): per runner process, the larger of the sum of its rows that paid for calls (episodes, operator
    calls, failed attempts) and the largest client total it recorded (progress and process rows: every call of the
    process, also those of an episode cut short by a crash)."""
    rows, client = {}, {}
    for r in ledger_rows(path):
        if (phase is not None and r.get("phase") != phase) or (lane is not None and r.get("lane") != lane):
            continue
        pr = r.get("proc", "")
        if r.get("row") in ("episode", "operator", "failed_attempt"):
            rows[pr] = rows.get(pr, 0.0) + float(r.get("api_usd", 0.0))
        elif r.get("row") in ("progress", "process"):
            client[pr] = max(client.get(pr, 0.0), float(r.get("team_api_usd", 0.0)) + float(r.get("ops_api_usd", 0.0)))
    return float(sum(max(rows.get(p, 0.0), client.get(p, 0.0)) for p in set(rows) | set(client)))


class SpendCap(RuntimeError):
    pass


def phase_cap(phase: str, ledger: Path = None) -> float:
    """Development: DEV_CAP. Confirmation: the study cap minus the development spend."""
    return DEV_CAP if phase == "dev" else TOTAL_CAP - spent("dev", path=ledger)


# ----------------------------------------------------------------------------- the compact call cache
class CompactClient:
    """An LLMClient whose new cache records go to one SQLite file (zlib-compressed JSON of the LLMResponse, under the
    call cache's key) instead of one file per call; reads try that file, then the stored call cache. Nothing about a
    call changes."""

    def __new__(cls, db: Path, read_only: bool = False, **kw):
        from natureswarm.llm import LLMClient, LLMResponse

        class _C(LLMClient):
            def __init__(self):
                super().__init__(**kw)
                db.parent.mkdir(parents=True, exist_ok=True)
                self._db = sqlite3.connect(str(db), check_same_thread=False, timeout=60)
                self._db.execute("PRAGMA journal_mode=WAL")
                self._db.execute("PRAGMA synchronous=NORMAL")
                self._db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value BLOB)")
                self._db.commit()
                self._dblk = threading.Lock()
                self._ro = read_only

                self._others = []                         # the other lanes' cache files, read-only
                for f in sorted(db.parent.glob("*.sqlite")):
                    if f.resolve() != db.resolve():
                        c = sqlite3.connect(f"file:{f}?mode=ro", uri=True, check_same_thread=False, timeout=60)
                        self._others.append(c)

            def _read_cache(self, key):
                with self._dblk:
                    row = self._db.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
                    for c in self._others:
                        if row is not None:
                            break
                        try:
                            row = c.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
                        except sqlite3.Error:
                            row = None
                if row is not None:
                    return LLMResponse(**json.loads(zlib.decompress(row[0]).decode()))
                return LLMClient._read_cache(self, key)

            def _write_cache(self, key, r):
                if self._ro:
                    return
                blob = zlib.compress(json.dumps(r.to_dict(), ensure_ascii=False).encode(), 6)
                with self._dblk:
                    self._db.execute("INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)", (key, blob))
                    self._db.commit()
        return _C()


def cache_only_client(db: Path = None):
    """Serves the stored call cache (and a lane's SQLite cache) only: an uncached call raises LookupError."""
    from natureswarm.llm import LLMClient

    base = CompactClient(db, read_only=True, api_key="cache-only", max_concurrency=16, cache_dir=str(ROOT / ".cache/llm")) \
        if db is not None and db.exists() else None

    class CacheOnly(LLMClient):
        def __init__(self):
            super().__init__(api_key="cache-only", max_concurrency=16, cache_dir=str(ROOT / ".cache/llm"))

        def _read_cache(self, key):
            r = base._read_cache(key) if base is not None else super()._read_cache(key)
            if r is None:
                raise LookupError("not cached")
            return r

        def _write_cache(self, key, r):
            pass

        def _request(self, *a, **k):
            raise LookupError("blocked")

        def _session(self):
            raise LookupError("blocked")
    return CacheOnly()


# ----------------------------------------------------------------------------- spend control
class Guard:
    """Lane spend control of one process: reserves per episode or operator call in flight, and a live guard on calls."""

    def __init__(self, phase: str, lane: str, cap: float, ledger: Path = None):
        if cap > phase_cap(phase, ledger):
            raise SystemExit(f"cap {cap} above the {phase} phase cap {phase_cap(phase, ledger):.2f}")
        self.phase, self.lane, self.cap, self.ledger = phase, lane, cap, ledger
        self.base = spent(phase, lane, ledger)
        self.paid = 0.0
        self.reserved = 0.0
        self.live = set()
        self.lk = threading.Lock()

    def total(self) -> float:
        return self.base + self.paid

    def hold(self, amount: float):
        with self.lk:
            if self.total() + self.reserved + amount > self.cap:
                raise SpendCap(f"lane {self.lane} cap ${self.cap:.2f}: ${self.total():.3f} spent, ${self.reserved:.2f} held")
            self.reserved += amount

    def release(self, amount: float, paid: float):
        with self.lk:
            self.reserved -= amount
            self.paid += paid

    def check_call(self):
        live = sum(w.api for w in list(self.live))
        if self.total() + live > self.cap + GUARD_MARGIN:
            raise SpendCap(f"live guard: lane ${self.total():.2f} + in flight ${live:.2f}")


# Team-model requests that the Gemini API answers with HTTP 500 every time (the same prompt, system text and seed;
# found by replaying the episode from the cache and making the request directly; prereg_evo_methods.md section 10).
# Such a request gets an empty reply, which the decision engine treats as any unusable reply (a parse failure and its
# seeded fallback choice); the call is logged with its finish reason.
DETERMINISTIC_500 = {
    ("gemini-2.5-flash-lite", "c1553aba88f15d58c59cb92a28d97e23c2271bdec16935954549ac3d46471801",
     "5144cbf616d68b4db8d85718a99046da92c42ea91d817abac1735492f4e179e9", 1650155663),   # R2, roost-v1, seed 22019, tick 58
}


class Spend:
    """Client wrapper for one attempt (episode or operator call): API spend of its uncached calls; the live guard
    runs before every call."""

    def __init__(self, client, guard: Guard):
        self.client, self.stats, self.guard = client, client.stats, guard
        self.api, self.calls = 0.0, 0
        self._lk = threading.Lock()

    def generate(self, model, user, system=None, **kw):
        if self.guard is not None:
            self.guard.check_call()
        if (model, hashlib.sha256(user.encode()).hexdigest(), hashlib.sha256((system or "").encode()).hexdigest(),
                kw.get("seed")) in DETERMINISTIC_500:
            from natureswarm.llm import LLMResponse
            return LLMResponse(text="", model=model, finish_reason="HTTP_500_EVERY_TIME_EMPTY_REPLY")
        r = self.client.generate(model, user, system, **kw)
        if not r.cached:
            with self._lk:
                self.api += float(r.cost_usd)
                self.calls += 1
        return r


def wait_for_disk(proc: str):
    while shutil.disk_usage("/").free < MIN_FREE:
        print(f"[{proc}] less than {MIN_FREE / 1e9:.1f} GB free on /; waiting", flush=True)
        time.sleep(60)


# ----------------------------------------------------------------------------- registration and lock
def git(*args) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def registered(phase: str) -> tuple:
    p = PROTOCOL[phase]
    if not p.exists():
        return False, f"{p.name} does not exist"
    rel = str(p.relative_to(ROOT))
    if not git("ls-files", rel):
        return False, f"{p.name} is not committed"
    first = git("log", "--diff-filter=A", "--format=%H", "--", rel).splitlines()
    if not first or not git("branch", "-r", "--contains", first[-1]):
        return False, f"the commit of {p.name} is not on the remote"
    return True, first[-1]


def lane_lock(lane: str):
    path = OUT / f"runner_{lane}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise SystemExit(f"another runner process of lane {lane} is running")
    return fh


# ----------------------------------------------------------------------------- episodes
def ep_path(model: str, regime: str, key: str, seed: int, out: Path = None) -> Path:
    return (out or OUT) / "episodes" / model.replace("/", "_") / regime / key / f"s{seed}.json"


def stored_path(model: str, regime: str, key: str, seed: int) -> Path:
    return STORED / model.replace("/", "_") / regime / key / f"s{seed}.json"


def list_cost(prompt_tokens: float, output_tokens: float, model: str = MODEL) -> float:
    from natureswarm.llm import PRICES_PER_M
    if model in (OPS_MODEL, OPS_MODEL_OR):
        p = OPS_PRICE
    else:
        p = PRICES_PER_M[model]
    return (prompt_tokens * p[0] + output_tokens * p[1]) / 1e6


class Runner:
    """Runs each episode once (in-process de-duplication by path), with reserves, the live guard and retries of
    transient API errors; scores are not printed."""

    def __init__(self, client, guard: Guard, parallel: int, proc: str, out: Path = None, policy=None,
                 use_stored: bool = True, ledger: Path = None):
        self.client, self.guard, self.proc, self.out, self.policy = client, guard, proc, out or OUT, policy
        self.use_stored, self.ledger = use_stored, ledger
        self.pool = ThreadPoolExecutor(max_workers=parallel)
        self.lock = threading.Lock()
        self.inflight = {}
        self.ran = 0

    def submit(self, regime: str, g: dict, seed: int, why: str):
        p = ep_path(MODEL, regime, E.key(g), seed, self.out)
        with self.lock:
            if str(p) not in self.inflight:
                self.inflight[str(p)] = self.pool.submit(self._episode, regime, g, seed, p, why)
            return self.inflight[str(p)]

    def _episode(self, regime, g, seed, p: Path, why: str) -> dict:
        if p.exists():
            return json.loads(p.read_text())
        sp = stored_path(MODEL, regime, E.key(g), seed)
        if self.use_stored and regime != M.TRANSFER and sp.exists():
            return json.loads(sp.read_text())
        if self.policy is not None:
            return self._run(regime, g, seed, p, why, None)
        hold = RESERVE[regime]
        wait_for_disk(self.proc)
        self.guard.hold(hold)
        paid = 0.0
        try:
            for attempt in range(ATTEMPTS):
                w = Spend(self.client, self.guard)
                self.guard.live.add(w)
                try:
                    rec = self._run(regime, g, seed, p, why, w)
                    paid += w.api
                    return rec
                except Exception as e:  # noqa: BLE001
                    paid += w.api
                    msg = f"{type(e).__name__}: {str(e)[:300]}"
                    ledger_write({"row": "failed_attempt", "phase": self.guard.phase, "lane": self.guard.lane,
                                  "proc": self.proc, "why": why, "regime": regime, "key": E.key(g), "seed": seed,
                                  "attempt": attempt, "api_usd": round(w.api, 6), "error": msg}, self.ledger)
                    if isinstance(e, SpendCap) or attempt + 1 >= ATTEMPTS or not any(x in msg for x in TRANSIENT):
                        raise
                    pause = min(900.0, 60.0 * 2 ** attempt)
                    print(f"[{self.proc}] {regime} {E.key(g)} s{seed} attempt {attempt} failed ({msg[:100]}); retry in "
                          f"{pause:.0f}s", flush=True)
                    time.sleep(pause)
                finally:
                    self.guard.live.discard(w)
        finally:
            self.guard.release(hold, paid)

    def _run(self, regime, g, seed, p: Path, why: str, client) -> dict:
        from nc_span_run import CallRec, SpanEngine, engine_settings
        st = engine_settings("rescue", MODEL)
        eng = SpanEngine(client if self.policy is None else None, MODEL, temperature=0.7, base_seed=seed,
                         policy=self.policy, **st)
        if eng.rec is None:
            class _Free:
                stats = None

                def generate(self, *a, **k):
                    raise RuntimeError("no model calls in a rule-based run")
            eng.rec = CallRec(_Free())
        t0 = time.time()
        res = M.make(regime, g, eng, seed).run()
        res.pop("trace", None)
        C = eng.rec.rows
        pin, pout = sum(c[3] for c in C), sum(c[4] for c in C)
        rec = {"regime": regime, "model": MODEL, "seed": seed, "key": E.key(g), "family": E.family(g),
               "label": E.label(g), "genome": g, "relevant": E.relevant(g), "why": why, "result": res,
               "llm": eng.stats(), "engine": st, "calls": C,
               "api": {"cost_usd": round(eng.rec.api_cost, 6), "calls": eng.rec.api_calls, "cached": eng.rec.cached},
               "wall_s": round(time.time() - t0, 1)}
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, default=str))
        with gzip.open(str(p.with_suffix("")) + ".logs.jsonl.gz", "wt") as fh:
            for row in eng.samples:
                fh.write(json.dumps({"sample": True, **row}) + "\n")
            for row in eng.log:
                fh.write(json.dumps(row, default=str) + "\n")
        tmp.rename(p)
        with self.lock:
            self.ran += 1
        if self.policy is None:
            ledger_write({"row": "episode", "phase": self.guard.phase, "lane": self.guard.lane, "proc": self.proc,
                          "why": why, "regime": regime, "key": E.key(g), "seed": seed,
                          "api_usd": round(eng.rec.api_cost, 6), "list_usd": round(list_cost(pin, pout), 6),
                          "calls": len(C), "api_calls": eng.rec.api_calls, "prompt_tokens": pin, "output_tokens": pout,
                          "wall_s": rec["wall_s"]}, self.ledger)
            print(f"[{self.proc}] {why} {regime} {E.key(g)} s{seed} calls={len(C)} api=${eng.rec.api_cost:.4f} "
                  f"wall={rec['wall_s']}s lane=${self.guard.total():.2f}", flush=True)
        return rec

    def close(self):
        self.pool.shutdown(wait=True)


# ----------------------------------------------------------------------------- operator model
class OpText(str):
    call_id = None


class Operator:
    """Operator-model calls (Gemini 4 Argon) with reserves, the live guard, retries, the call cache and a log."""

    def __init__(self, client, guard: Guard, proc: str, out: Path = None, scripted=None, concurrency: int = 16,
                 ledger: Path = None):
        self.client, self.guard, self.proc, self.out, self.scripted = client, guard, proc, out or OUT, scripted
        self.pool = ThreadPoolExecutor(max_workers=concurrency)
        self.ledger = ledger
        self.lk = threading.Lock()

    def ask(self, ctx, kind: str, prompt: str, gen: int, attempt: int) -> OpText:
        h = hashlib.sha256(prompt.encode()).hexdigest()
        seed = stable_seed("evo-methods-op", ctx.phase, ctx.method, ctx.regime, ctx.line, gen, kind, h[:16], attempt) % (2 ** 31)
        row = {"method": ctx.method, "regime": ctx.regime, "line": ctx.line, "phase": ctx.phase, "gen": gen,
               "kind": kind, "attempt": attempt, "prompt_sha256": h, "prompt_chars": len(prompt), "seed": seed}
        replay = None
        if self.scripted is None:                   # a call already made on the OpenRouter route is replayed as made
            try:
                replay = self._or_cache().generate(OPS_MODEL_OR, prompt, M.SYSTEM_TEXT, temperature=OPS_TEMPERATURE,
                                                   seed=seed, max_output_tokens=OPS_MAX_TOKENS, thinking=None,
                                                   tag="operator")
            except LookupError:
                replay = None
        if self.scripted is not None:
            text = self.scripted(kind, prompt)
            row.update(reply=text, cached=True, prompt_tokens=len(prompt) // 4, output_tokens=len(text) // 4,
                       reasoning_tokens=0, api_usd=0.0, list_usd=0.0)
        elif replay is not None:
            r = replay
            text = r.text or ""
            row.update(reply=text, cached=True, route="openrouter (cached)", prompt_tokens=r.prompt_tokens,
                       output_tokens=r.output_tokens, reasoning_tokens=r.thought_tokens, finish=r.finish_reason,
                       latency_s=round(r.latency_s, 2), api_usd=0.0,
                       list_usd=round(list_cost(r.prompt_tokens, r.output_tokens + r.thought_tokens, OPS_MODEL_OR), 6),
                       provider=r.provider)
            ledger_write({"row": "operator", "phase": ctx.phase, "lane": self.guard.lane, "proc": self.proc,
                          "why": f"{ctx.method}/{ctx.regime}/line{ctx.line}/g{gen}/{kind}/a{attempt}",
                          "api_usd": 0.0, "list_usd": row["list_usd"], "prompt_tokens": r.prompt_tokens,
                          "output_tokens": r.output_tokens, "reasoning_tokens": r.thought_tokens, "cached": True,
                          "route": "openrouter"}, self.ledger)
        else:
            hold = OPS_RESERVE
            self.guard.hold(hold)
            paid = 0.0
            try:
                r, last = None, ""
                for att in range(4):
                    w = Spend(self.client, self.guard)
                    self.guard.live.add(w)
                    try:
                        r = w.generate(OPS_MODEL, prompt, M.SYSTEM_TEXT, temperature=OPS_TEMPERATURE, seed=seed,
                                       max_output_tokens=OPS_MAX_TOKENS, thinking=None, tag="operator")
                        paid += w.api
                        break
                    except Exception as e:  # noqa: BLE001
                        paid += w.api
                        last = f"{type(e).__name__}: {str(e)[:300]}"
                        ledger_write({"row": "failed_attempt", "phase": ctx.phase, "lane": self.guard.lane,
                                      "proc": self.proc, "why": f"operator/{ctx.method}", "regime": ctx.regime,
                                      "attempt": att, "api_usd": round(w.api, 6), "error": last}, self.ledger)
                        if isinstance(e, SpendCap) or not any(x in last for x in TRANSIENT):
                            raise
                        time.sleep(min(600.0, 30.0 * 2 ** att))
                    finally:
                        self.guard.live.discard(w)
                if r is None:
                    raise RuntimeError(f"operator call failed: {last}")
            finally:
                self.guard.release(hold, paid)
            text = r.text or ""
            lst = list_cost(r.prompt_tokens, r.output_tokens + r.thought_tokens, OPS_MODEL)
            row.update(reply=text, cached=bool(r.cached), route="google", prompt_tokens=r.prompt_tokens,
                       output_tokens=r.output_tokens, reasoning_tokens=r.thought_tokens, finish=r.finish_reason,
                       latency_s=round(r.latency_s, 2), api_usd=0.0 if r.cached else round(float(r.cost_usd), 6),
                       list_usd=round(lst, 6), provider=r.provider)
            ledger_write({"row": "operator", "phase": ctx.phase, "lane": self.guard.lane, "proc": self.proc,
                          "why": f"{ctx.method}/{ctx.regime}/line{ctx.line}/g{gen}/{kind}/a{attempt}",
                          "api_usd": row["api_usd"], "list_usd": row["list_usd"], "prompt_tokens": r.prompt_tokens,
                          "output_tokens": r.output_tokens, "reasoning_tokens": r.thought_tokens,
                          "cached": bool(r.cached), "route": "google"}, self.ledger)
        p = self.out / ctx.phase / "ops" / ctx.method / ctx.regime / f"line{ctx.line}.jsonl"
        with self.lk:
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a") as fh:
                row["call_id"] = f"{ctx.method}/{ctx.regime}/{ctx.line}/{gen}/{kind}/{attempt}/{h[:12]}"
                fh.write(json.dumps(dict(row, t=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))) + "\n")
        t = OpText(text)
        t.call_id = row["call_id"]
        return t

    def _or_cache(self):
        """A client that serves the stored call cache only (an uncached call raises LookupError; no request)."""
        if getattr(self, "_orc", None) is None:
            self._orc = cache_only_client()
        return self._orc

    def ask_many(self, ctx, jobs: dict, gen: int, attempt: int) -> dict:
        futs = {j: self.pool.submit(self.ask, ctx, kind, prompt, gen, attempt) for j, (kind, prompt) in jobs.items()}
        return {j: f.result() for j, f in futs.items()}


# ----------------------------------------------------------------------------- the context of a line
class RunCtx:
    def __init__(self, runner: Runner, op: Operator, phase: str, method: str, regime: str, line: int):
        self.runner, self.op, self.phase, self.method, self.regime, self.line = runner, op, phase, method, regime, line
        self.diag_cache = {}

    def seeds(self, gen):
        return M.train_seeds(self.phase, self.regime, self.line, gen)

    def initial(self):
        return M.initial(self.phase, self.regime, self.line)

    def rng(self, name):
        return M.method_rng(self.phase, name, self.regime, self.line)

    def evaluate(self, genomes, gen):
        seeds = self.seeds(gen)
        why = f"{self.phase}/{self.method}/{self.regime}/line{self.line}/g{gen}"
        futs = [[self.runner.submit(self.regime, g, s, why) for s in seeds] for g in genomes]
        return [summarize([f.result() for f in fs], seeds) for fs in futs]

    def ask(self, kind, prompt, gen, attempt):
        return self.op.ask(self, kind, prompt, gen, attempt)

    def ask_many(self, jobs, gen, attempt=0):
        return self.op.ask_many(self, jobs, gen, attempt)


def summarize(recs: list, seeds: list) -> dict:
    sc = [r["result"]["score"] for r in recs]
    return {"fitness": float(np.mean(sc)), "eff": float(np.mean([r["result"]["auc"] for r in recs])),
            "scores": {str(s): r["result"]["score"] for s, r in zip(seeds, recs)},
            "costs": {str(s): r["llm"]["cost_usd"] for s, r in zip(seeds, recs)},
            "tok": float(np.mean([r["llm"]["prompt_tokens"] / max(1, r["llm"]["calls"]) for r in recs])),
            "list_usd": float(sum(r["llm"]["cost_usd"] for r in recs)), "diag": M.diagnostics(recs)}


def line_path(phase: str, method: str, regime: str, line: int, kind: str = "lines", out: Path = None) -> Path:
    return (out or OUT) / phase / kind / method / regime / f"line{line}.json"


def eval_seeds(phase: str, regime: str) -> list:
    return M.DEV_EVAL_SEEDS[regime] if phase == "dev" else M.HELDOUT_SEEDS[regime]


def run_line(runner: Runner, op: Operator, phase: str, method: str, regime: str, line: int, out: Path = None) -> dict:
    """One line (deterministic: rerunning it reads the stored episodes and the cached operator calls), then its winner
    on the evaluation seeds of the phase."""
    out = out or OUT
    hp = line_path(phase, method, regime, line, "lines", out)
    if hp.exists():
        hist = json.loads(hp.read_text())
    else:
        opsf = out / phase / "ops" / method / regime / f"line{line}.jsonl"
        if opsf.exists():                                  # a rerun logs its (cached) calls afresh
            opsf.rename(opsf.with_suffix(f".jsonl.prev{int(time.time())}"))
        ctx = RunCtx(runner, op, phase, method, regime, line)
        hist = M.run_method(method, ctx, M.new_history(method, regime, line, phase))
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(json.dumps(hist, default=str))
        print(f"[{runner.proc}] == line done: {phase} {method} {regime} line{line}", flush=True)
    ep = line_path(phase, method, regime, line, "eval", out)
    if not ep.exists():
        w = hist["winner"]["genome"]
        seeds = eval_seeds(phase, regime)
        why = f"{phase}/{method}/{regime}/line{line}/eval"
        recs = [f.result() for f in [runner.submit(regime, w, s, why) for s in seeds]]
        ep.parent.mkdir(parents=True, exist_ok=True)
        ep.write_text(json.dumps({"method": method, "regime": regime, "line": line, "phase": phase,
                                  "key": E.key(w), "genome": w,
                                  "scores": {str(s): r["result"]["score"] for s, r in zip(seeds, recs)},
                                  "eff": {str(s): r["result"]["auc"] for s, r in zip(seeds, recs)},
                                  "costs": {str(s): r["llm"]["cost_usd"] for s, r in zip(seeds, recs)}}))
    return hist


# ----------------------------------------------------------------------------- dry run, replay, fingerprints
def dry(out: Path = None, methods=("A", "B", "C", "D", "E"), regimes=("R0", "R1", "R2", "T"), save: bool = True) -> dict:
    """Every method, line 0 of each regime, with the rule-based team policy of the evolution study's tests (random
    choices and orders; no call) and the scripted operator model, in a scratch directory. Records evaluations per
    line, generations, operator prompts (characters) and fills."""
    import tempfile
    from nc_span_run import dry_policy
    tmp = Path(tempfile.mkdtemp(prefix="evo_methods_dry_"))
    res = {}
    for regime in regimes:
        for m in methods:
            rows = []
            runner = Runner(None, None, 8, "dry", out=tmp, policy=dry_policy(rows), use_stored=False)
            model = M.ScriptedModel("dry")
            op = Operator(None, None, "dry", out=tmp, scripted=model)
            phase = "conf" if regime == M.TRANSFER else "dev"         # T is never part of development
            h = run_line(runner, op, phase, m, regime, 0, out=tmp)
            runner.close()
            opsf = tmp / phase / "ops" / m / regime / "line0.jsonl"
            ops = [json.loads(x) for x in opsf.read_text().splitlines()] if opsf.exists() else []
            res[f"{regime}|{m}"] = {
                "evaluations": len(h["evals"]), "generations": len(h["gens"]),
                "per_generation": [len(g["members"]) for g in h["gens"]],
                "seeds_per_generation": [len(g["seeds"]) for g in h["gens"]],
                "distinct_designs": len({e["key"] for e in h["evals"]}),
                "episodes": len({(e["key"], s) for e in h["evals"] for s in e["scores"]}),
                "winner": h["winner"]["key"], "operator_calls": len(ops),
                "prompt_chars_mean": float(np.mean([o["prompt_chars"] for o in ops])) if ops else 0.0,
                "prompt_chars_max": max([o["prompt_chars"] for o in ops]) if ops else 0,
                "by_kind": {k: sum(o["kind"] == k for o in ops) for k in sorted({o["kind"] for o in ops})},
                "fills": sum(ev.get("filled", 0) for ev in h["events"]),
                "team_calls": len(rows)}
            print(regime, m, res[f"{regime}|{m}"], flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    if save:
        (out or OUT).mkdir(parents=True, exist_ok=True)
        ((out or OUT) / "dry_run.json").write_text(json.dumps(res, indent=1))
    return res


def replay_stored_lines() -> list:
    """The evolution study's stored lines through run_A (its rng and start, its training seeds) with the stored
    episodes: every generation must be reproduced exactly; no call can be made."""
    out = []
    for r in E.REGIME_ORDER:
        for ln in E.LINES:
            stored = json.loads((STORED_LINES / MODEL / r / f"line{ln}.json").read_text())

            class Ctx:
                diag_cache = {}
                regime, line, phase = r, ln, "replay"

                def seeds(self, gen, _r=r, _ln=ln):
                    return E.train_seeds(_r, _ln, gen)

                def evaluate(self, genomes, gen, _r=r):
                    res = []
                    for g in genomes:
                        recs = [json.loads(stored_path(MODEL, _r, E.key(g), s).read_text()) for s in self.seeds(gen)]
                        res.append(summarize(recs, self.seeds(gen)))
                    return res
            rng = E.line_rng(r, ln)
            init = E.initial_population(rng, E.POP)
            h = M.run_A(Ctx(), M.new_history("A", r, ln, "replay"), init=init, rng=rng)
            ok = True
            for gen, gs in enumerate(stored):
                mine = [h["evals"][i] for i in h["gens"][gen]["members"]]
                order = h["gens"][gen]["order"]
                ranked = [mine[i] for i in order]
                ok &= [p["key"] for p in gs["population"]] == [e["key"] for e in ranked]
                ok &= all(abs(p["fitness"] - e["fitness"]) < 1e-12 for p, e in zip(gs["population"], ranked))
                ok &= gs["seeds"] == h["gens"][gen]["seeds"]
            ok &= h["winner"]["key"] == stored[-1]["population"][0]["key"]
            out.append({"regime": r, "line": ln, "ok": bool(ok), "winner": h["winner"]["key"]})
            print("replay stored line", r, ln, ok, flush=True)
    return out


ANCHORS = ("coordinator", "mosaic", "threshold2")       # the stored anchors of the evolution study (held-out)
T_STORED = ROOT / "experiments/nc/coupled/episodes/rescue/gemini-2.5-flash-lite/simple-c50-64"
T_NAMED = {"hierarchy": E.NAMED["coordinator"], "threshold2-v2": E.NAMED["threshold2"], "roost-v1": E.NAMED["mosaic"],
           "mosaic-11101-con-f0": dict(E.NAMED["mosaic"], mos_relay="contact")}


def replay_transfer(seeds=(0, 1, 2)) -> list:
    """The coupled study's stored episodes (simple world, 64 drones, c = 0.5) through this study's genome path for T,
    from the call cache only: identical prompts give identical cache keys, so each must be reproduced exactly."""
    from nc_span_run import SpanEngine, engine_settings
    out = []
    for d, g in T_NAMED.items():
        for s in seeds:
            rec = json.loads((T_STORED / d / f"s{s}.json").read_text())
            eng = SpanEngine(cache_only_client(), MODEL, temperature=0.7, base_seed=s, **engine_settings("rescue", MODEL))
            try:
                res = json.loads(json.dumps(M.make("T", g, eng, s).run(), default=str))
                ok = res["score"] == rec["result"]["score"] and res["curve"] == rec["result"]["curve"]
            except LookupError as e:
                ok, res = False, {"error": str(e)}
            out.append({"design": d, "seed": s, "ok": bool(ok), "api_calls": eng.rec.api_calls})
            print("replay T", d, s, ok, flush=True)
    return out


def replay(path: Path = None) -> dict:
    res = {"stored_lines": replay_stored_lines(), "transfer": replay_transfer()}
    res["all_ok"] = all(x["ok"] for x in res["stored_lines"] + res["transfer"])
    (path or OUT / "replay.json").parent.mkdir(parents=True, exist_ok=True)
    (path or OUT / "replay.json").write_text(json.dumps(res, indent=1))
    return res


def fingerprints(methods=("A", "B", "C", "D", "E")) -> dict:
    return {m: M.fingerprint(m) for m in methods}


# ----------------------------------------------------------------------------- projection
def stored_costs() -> dict:
    """Mean list-price cost per episode by (regime, key) and by (regime, family) over the evolution study's stored
    Gemini 2.5 Flash-Lite episodes (training and held-out), and T from the coupled study's stored c = 0.5 cells."""
    by_key, by_fam = {}, {}
    for f in glob.glob(str(STORED / MODEL / "*" / "*" / "s*.json")):
        rec = json.loads(Path(f).read_text())
        by_key.setdefault((rec["regime"], rec["key"]), []).append(rec["llm"]["cost_usd"])
        by_fam.setdefault((rec["regime"], rec["family"]), []).append(rec["llm"]["cost_usd"])
    for d, g in T_NAMED.items():
        for f in glob.glob(str(T_STORED / d / "s*.json")):
            rec = json.loads(Path(f).read_text())
            by_key.setdefault(("T", E.key(g)), []).append(rec["llm"]["cost_usd"])
            by_fam.setdefault(("T", E.family(g)), []).append(rec["llm"]["cost_usd"])
    return {"key": {k: float(np.mean(v)) for k, v in by_key.items()},
            "family": {k: float(np.mean(v)) for k, v in by_fam.items()}}


def projection(dry_res: dict = None, n_versions: int = 6, dev_lines: int = 2, base_lines: int = 2,
               conf_lines: int = 4, versions_llm: bool = True) -> dict:
    """List-price projection (list price = API spend for uncached calls).
    Evaluations: A-like lines at the stored lines' measured cost per line (evolution study ledger: R0 1.504, R1 2.941,
    R2 1.948; T = R1 x the stored T/R1 cost ratio of the named designs); B from its actual draws (deterministic; cost
    by key, else family); C, D, E and versions: the 40 evaluations after generation 0 at the mean cost of the stored
    Mosaic and threshold episodes of the regime ('mean') or the dearest stored family ('high'), generation 0 once per
    line index (shared by A, C, D, E and the versions). Winner evaluations: seeds x the mean stored cost of the Mosaic
    and threshold designs (high: the dearest family). Operator calls: prompt characters / 3.5 tokens from the dry run,
    output 1,500 tokens ('mean') or 5,000 ('high') at US$2 / US$10 per 1M; 10 % re-asks ('mean'), 50 % ('high')."""
    dry_res = dry_res or json.loads((OUT / "dry_run.json").read_text())
    C = stored_costs()
    fam = C["family"]
    line_cost = {"R0": 1.504, "R1": 2.941, "R2": 1.948}
    rT = np.mean([fam[("T", f)] / fam[("R1", f)] for f in ("coordinator", "threshold", "mosaic") if ("T", f) in fam])
    line_cost["T"] = line_cost["R1"] * rT

    def ev_cost(r, kind):
        dec = [fam[(r, f)] for f in ("mosaic", "threshold") if (r, f) in fam]
        if kind == "mean":
            return float(np.mean(dec)) * M.SEEDS_PER_GEN[r]
        return max(v for (rr, _), v in fam.items() if rr == r) * M.SEEDS_PER_GEN[r]

    def gen0(r):
        return line_cost[r] * 0.2                       # generation 0 is about a fifth of a stored line's cost

    def b_cost(phase, r, ln):
        rng = M.method_rng(phase, "B", r, ln)
        tot, seen = 0.0, set()
        for gen in range(M.GENERATIONS):
            for _ in range(M.POP):
                g = E.random_genome(rng)
                for s in M.train_seeds(phase, r, ln, gen):
                    if (E.key(g), s) in seen:
                        continue
                    seen.add((E.key(g), s))
                    tot += C["key"].get((r, E.key(g)), fam.get((r, E.family(g)), fam.get(("R1", E.family(g)), 0.1)))
        return tot

    def op_cost(r, m, kind):
        """Planned proposal calls of a line (D: one per generation after the start, 4; E and versions: one per child,
        40) times (1 + re-ask rate), prompts of the dry run's mean length (any regime when the regime's row is
        missing)."""
        planned = {"D": 4, "E": 40}.get(m, 40)
        rows = [v for k, v in dry_res.items() if k.endswith(f"|{'E' if m not in ('D', 'E') else m}") and v["prompt_chars_mean"]]
        d = dry_res.get(f"{r}|{m}") or (rows[0] if rows else {})
        chars = d.get("prompt_chars_mean", 12000.0)
        out_tok, extra = (1500, 0.1) if kind == "mean" else (5000, 0.5)
        return planned * (1 + extra) * (chars / 3.5 * OPS_PRICE[0] + out_tok * OPS_PRICE[1]) / 1e6

    def win_cost(phase, r, kind):
        seeds = len(eval_seeds(phase, r))
        return seeds * (ev_cost(r, kind) / M.SEEDS_PER_GEN[r])

    out = {}
    for phase, regimes, nb, nv in (("dev", M.DEV_REGIMES, base_lines, dev_lines), ("conf", M.ALL_REGIMES, conf_lines, conf_lines)):
        rows = {}
        for kind in ("mean", "high"):
            tot = {}
            for r in regimes:
                lines_b = range(nb)
                c = {}
                c["A"] = len(lines_b) * line_cost[r] * (1.0 if kind == "mean" else 1.5)
                c["B"] = sum(b_cost(phase, r, ln) for ln in lines_b) * (1.0 if kind == "mean" else 1.5)
                for m in ("C", "D", "E"):
                    c[m] = len(lines_b) * (40 * ev_cost(r, kind) + op_cost(r, m, kind))
                if phase == "dev":
                    c["versions"] = nv * n_versions * (40 * ev_cost(r, kind) + (op_cost(r, "v", kind) if versions_llm else 0.0))
                    c["eval"] = (5 * nb + n_versions * nv) * win_cost(phase, r, kind)
                else:
                    c["ours"] = nv * (40 * ev_cost(r, kind) + op_cost(r, "v", kind))
                    c["eval"] = 6 * nv * win_cost(phase, r, kind)
                    if r == "T":
                        c["anchors"] = 3 * len(M.HELDOUT_SEEDS["T"]) * ev_cost(r, "mean") / M.SEEDS_PER_GEN[r]
                tot[r] = c
            rows[kind] = {"by_regime": {r: {k: round(v, 2) for k, v in c.items()} for r, c in tot.items()},
                          "total": round(sum(sum(c.values()) for c in tot.values()), 2),
                          "by_lane": {r: round(sum(c.values()), 2) for r, c in tot.items()}}
        out[phase] = rows
    return out


# ----------------------------------------------------------------------------- main
def status():
    for phase in ("dev", "conf"):
        print(f"{phase}: ledger ${spent(phase):.3f}; by lane " + ", ".join(
            f"{ln} ${spent(phase, ln):.2f}" for ln in sorted({r.get('lane') for r in ledger_rows() if r.get('phase') == phase})))
        for p in sorted((OUT / phase / "lines").glob("*/*/line*.json")) if (OUT / phase / "lines").exists() else []:
            h = json.loads(p.read_text())
            ev = line_path(phase, h["method"], h["regime"], h["line"], "eval")
            print(f"  {h['method']} {h['regime']} line{h['line']}: winner {h['winner']['key']}"
                  + (" (evaluated)" if ev.exists() else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "replay", "fingerprint", "project", "run", "status"])
    ap.add_argument("--phase", default="dev", choices=["dev", "conf"])
    ap.add_argument("--methods", default="A,B,C,D,E")
    ap.add_argument("--regimes", default="R0,R1,R2")
    ap.add_argument("--lines", default="0,1")
    ap.add_argument("--cap", type=float, default=0.0, help="lane cap (US$, cumulative for the phase)")
    ap.add_argument("--lane", default=None, help="lane name (default: the regimes joined by '+')")
    ap.add_argument("--parallel", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=160)
    ap.add_argument("--ops-concurrency", type=int, default=16)
    ap.add_argument("--anchors", action="store_true", help="confirmation: the coordinator, hand-made Mosaic and the "
                                                           "threshold drones on T's held-out seeds")
    a = ap.parse_args()
    if a.cmd == "dry":
        prev = json.loads((OUT / "dry_run.json").read_text()) if (OUT / "dry_run.json").exists() else {}
        res = dry(methods=tuple(a.methods.split(",")), regimes=tuple(a.regimes.split(",")), save=False)
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / "dry_run.lock", "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            cur = json.loads((OUT / "dry_run.json").read_text()) if (OUT / "dry_run.json").exists() else prev
            cur.update(res)
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "dry_run.json").write_text(json.dumps(dict(sorted(cur.items())), indent=1))
        return
    if a.cmd == "replay":
        res = replay()
        print("all ok:", res["all_ok"])
        return
    if a.cmd == "fingerprint":
        fp = fingerprints(tuple(a.methods.split(",")))
        print(json.dumps(fp, indent=1))
        (OUT / "fingerprints.json").write_text(json.dumps(fp, indent=1))
        return
    if a.cmd == "project":
        pr = projection()
        print(json.dumps(pr, indent=1))
        (OUT / "projection.json").write_text(json.dumps(pr, indent=1))
        return
    if a.cmd == "status":
        status()
        return
    ok, why = registered(a.phase)
    if not ok:
        raise SystemExit(f"not registered: {why}")
    regimes = a.regimes.split(",")
    lane = a.lane or "+".join(regimes)
    lk = lane_lock(lane)  # noqa: F841 - held for the life of the process
    if a.cap <= 0:
        raise SystemExit("give --cap (the lane's cumulative cap for the phase)")
    proc = f"{a.phase}-{lane}-{os.getpid()}"
    guard = Guard(a.phase, lane, a.cap)
    team = CompactClient(CACHE_DIR / f"{lane}.sqlite", max_concurrency=a.concurrency, timeout_s=180, max_retries=30,
                         cache_dir=str(ROOT / ".cache/llm"))
    from natureswarm.llm import LLMClient
    opc = LLMClient(max_concurrency=a.ops_concurrency, timeout_s=600, max_retries=30, cache_dir=str(ROOT / ".cache/llm"))
    runner = Runner(team, guard, a.parallel, proc)
    op = Operator(opc, guard, proc, concurrency=a.ops_concurrency)
    stop = threading.Event()

    def progress():
        while not stop.wait(60.0):
            st, so = team.stats.snapshot()["total"], opc.stats.snapshot()["total"]
            ledger_write({"row": "progress", "phase": a.phase, "lane": lane, "proc": proc,
                          "team_api_usd": round(float(st.get("api_cost_usd", 0.0)), 6),
                          "ops_api_usd": round(float(so.get("api_cost_usd", 0.0)), 6), "episodes_run": runner.ran})
    threading.Thread(target=progress, daemon=True).start()
    jobs = [(m, r, int(ln)) for r in regimes for m in a.methods.split(",") for ln in a.lines.split(",")]
    jobs.sort(key=lambda j: (j[1] != "R1" and j[1] != "T", j))          # the long 64-drone lines first
    print(f"[{proc}] {len(jobs)} lines; lane cap ${a.cap:.2f}; lane spend so far ${guard.total():.3f}", flush=True)
    fails = 0
    anchor_futs = []
    if a.anchors and a.phase == "conf" and M.TRANSFER in regimes:
        for n in ANCHORS:
            for s_ in M.HELDOUT_SEEDS[M.TRANSFER]:
                anchor_futs.append(runner.submit(M.TRANSFER, E.NAMED[n], s_, f"conf/anchor/{n}/T"))
    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as ex:
        futs = {ex.submit(run_line, runner, op, a.phase, m, r, ln): (m, r, ln) for m, r, ln in jobs}
        for f, j in futs.items():
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"[{proc}] LINE FAILED {j} {type(e).__name__}: {str(e)[:300]}", flush=True)
                if not isinstance(e, SpendCap):
                    traceback.print_exc()
    for f in anchor_futs:
        try:
            f.result()
        except Exception as e:  # noqa: BLE001
            fails += 1
            print(f"[{proc}] ANCHOR FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
    runner.close()
    stop.set()
    snap_t = team.stats.snapshot()["total"]
    snap_o = opc.stats.snapshot()["total"]
    ledger_write({"row": "process", "phase": a.phase, "lane": lane, "proc": proc, "episodes_run": runner.ran,
                  "failed_lines": fails, "team_api_usd": round(float(snap_t.get("api_cost_usd", 0.0)), 6),
                  "team_calls": snap_t.get("calls", 0), "team_cache_hits": snap_t.get("cache_hits", 0),
                  "ops_api_usd": round(float(snap_o.get("api_cost_usd", 0.0)), 6), "ops_calls": snap_o.get("calls", 0),
                  "ops_cache_hits": snap_o.get("cache_hits", 0)})
    print(f"[{proc}] done; lane spend ${guard.total():.3f}; failed lines {fails}", flush=True)


if __name__ == "__main__":
    main()
