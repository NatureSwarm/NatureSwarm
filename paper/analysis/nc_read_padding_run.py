#!/usr/bin/env python3
"""Reading without more to do: padding the coordinator's prompt (pre-registered in registrations/prereg_read_padding.md).

The span study's raw-report coordinator with 8 drones (rescueenv/span.py, design hierarchy, one district; base network,
reply budget rule A1) reads a padding block (rescueenv/read_padding.py) that brings its prompt to the length the same
model's coordinator read with 32, 64 or 128 drones. Two padding types: reports of other teams (foreign) and a
background document (neutral). Models: the span study's three inexpensive models with its engine settings; Gemini 4
Argon at the 128-drone length by the budget rule. Seeds 0-2, both span worlds.

Episodes run through the span runner's own code path (scripts/nc_span_run.py episode(), SpanEngine, CallRec, engine
settings unchanged); bind() points its output directory at experiments/nc/read_padding/span and its world module at
PadWorlds (designs 'pad-<type>-<level>' from rescueenv/read_padding.py; every other design from rescueenv/span.py
unchanged). Importing this module changes nothing.

  python3 scripts/nc_read_padding_run.py replay       # cache only: reproduce the stored 8-drone episodes; capture the
                                                       # 128-drone prompts (foreign snapshots)
  python3 scripts/nc_read_padding_run.py targets      # token targets from the stored span episodes
  python3 scripts/nc_read_padding_run.py calibrate    # live: tokens per character of each padding type (ledger)
  python3 scripts/nc_read_padding_run.py check        # every block of every cell at every even tick (no call)
  python3 scripts/nc_read_padding_run.py project      # cost projection and the budget rule
  python3 scripts/nc_read_padding_run.py run --stage A [--models ...] [--parallel 12]
  python3 scripts/nc_read_padding_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import gzip
import hashlib
import json
import os
import random
import sys
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_span_run as SR  # noqa: E402
from natureswarm.rescueenv import read_padding as RP  # noqa: E402
from natureswarm.rescueenv import span as RS  # noqa: E402

OUT = ROOT / "experiments/nc/read_padding"
SPAN_OUT = OUT / "span"
INPUTS = RP.INPUTS
LEDGER = OUT / "spend.jsonl"
SNAP = INPUTS / "foreign_snapshots.json.gz"           # out of git (large); its content hash is registered
REPRO = INPUTS / "reproduction.json"
TARGETS = INPUTS / "targets.json"
CALIB = INPUTS / "calibration.json"
CHECK = INPUTS / "block_check.json"
SPAN_DATA = ROOT / "experiments/nc/span/rescue"
STRONG_DATA = ROOT / "experiments/nc/strong_checks/span/rescue"

CHEAP = list(SR.MODELS)                      # Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B
ARGON = "or/google/gemini-4-argon"           # check A's strong model (scripts/nc_strong_checks_run.py STRONG)
PRICE = {"gemini-2.5-flash-lite": (0.10, 0.40), "gemini-3.1-flash-lite": (0.25, 1.50),
         "or/openai/gpt-oss-20b": (0.018, 0.09), ARGON: (2.0, 10.0)}         # US$ per 1M input / output tokens
WORLDS = list(SR.RESCUE_WORLDS)              # simple, complex
SEEDS = list(SR.SEEDS)                       # 0, 1, 2
LEVELS = list(RP.LEVELS)                     # 32, 64, 128
KINDS = list(RP.KINDS)                       # foreign, neutral
HARD_CAP = 40.0
CEILING = 38.0
GUARD_MARGIN = 0.5
CALIB_SEED = 515151
CALIB_TICKS = (0, 20, 40)
INIT_CPT = {"foreign": 3.0, "neutral": 4.2}  # characters per token used to size the calibration blocks
ATTEMPTS = 8
TRANSIENT = ("HTTP 403", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "giving up after", "Timeout",
             "ConnectionError", "RemoteDisconnected", "SSLError", "ProxyError", "IncompleteRead", "ChunkedEncoding")


# ----------------------------------------------------------------------------- stored episodes
def stored_path(model: str, world: str, n: int, seed: int, design: str = "hierarchy") -> Path:
    base = STRONG_DATA if model == ARGON else SPAN_DATA
    return base / model.replace("/", "_") / f"{world}-{n}" / design / f"s{seed}.json"


def stored(model, world, n, seed, design="hierarchy") -> dict:
    return json.loads(stored_path(model, world, n, seed, design).read_text())


def coord_rows(rec: dict) -> list:
    return [c for c in rec["calls"] if c[2] == -1]


def other(world: str) -> str:
    return "complex" if world == "simple" else "simple"


def sources(world: str, seed: int) -> list:
    """Foreign padding of (world, seed): the 128-drone episodes of the same model in this order (world j = j-th)."""
    return [(world, seed), (world, (seed + 1) % 3), (world, (seed + 2) % 3),
            (other(world), seed), (other(world), (seed + 1) % 3), (other(world), (seed + 2) % 3)]


def models_all() -> list:
    return CHEAP + [ARGON]


# ----------------------------------------------------------------------------- cache-only replays
def cache_client():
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


def _same(res: dict, rows: list, rec: dict) -> dict:
    new = json.loads(json.dumps(res, default=str))
    out = {k: new.get(k) == rec["result"].get(k) for k in ("score", "auc", "curve", "counts", "span", "choices")}
    out["calls"] = sorted(c[:6] for c in rows) == sorted(c[:6] for c in rec["calls"])
    out["ok"] = all(out.values())
    return out


def replay_one(model: str, world: str, n: int, seed: int, capture: bool) -> dict:
    """Replay a stored raw-coordinator episode from the call cache (no call can be made). n = 8 runs through the padded
    class with no padder (the default path of this study); other sizes through rescueenv/span.py. capture: the
    coordinator prompts by tick, parsed into report lines."""
    rec = stored(model, world, n, seed)
    eng = SR.SpanEngine(cache_client(), model, temperature=0.7, base_seed=seed, **SR.engine_settings("rescue", model))
    prompts = {}
    orig = eng.run

    def run(decs):
        for d in decs:
            if d.agent == -1:
                prompts[d.tick] = (d.system, d.prompt)
        return orig(decs)
    eng.run = run
    t0 = time.time()
    try:
        m = RP.make(world, eng, seed) if n == 8 else RS.make(world, n, "hierarchy", eng, seed)
        res = m.run()
    except LookupError as e:
        return {"model": model, "world": world, "n": n, "seed": seed, "ok": False, "error": str(e)}
    out = {"model": model, "world": world, "n": n, "seed": seed, **_same(res, eng.rec.rows, rec),
           "score": res["score"] == rec["result"]["score"], "calls_n": len(eng.rec.rows),
           "api_cost": eng.rec.api_cost, "wall_s": round(time.time() - t0, 1)}
    if capture and n == 128:
        out["snap"] = {str(t): RP.parse_prompt(p) for t, (s, p) in sorted(prompts.items())}
    if capture and n == 8:
        out["prompts"] = {str(t): [s, p] for t, (s, p) in sorted(prompts.items())}
    return out


def canonical_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def replay_all(workers: int = 4) -> dict:
    jobs = [(m, w, n, s) for m in models_all() for w in WORLDS for n in (8, 128) for s in SEEDS]
    snaps, repro, prompts = {}, [], {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(replay_one, *j, True): j for j in jobs}
        for f in as_completed(futs):
            r = f.result()
            m, w, n, s = futs[f]
            if "snap" in r:
                snaps.setdefault(m, {}).setdefault(w, {})[str(s)] = r.pop("snap")
            if "prompts" in r:
                prompts.setdefault(m, {}).setdefault(w, {})[str(s)] = r.pop("prompts")
            repro.append(r)
            print(f"replay {m} {w}-{n} s{s}: ok={r['ok']} calls={r.get('calls_n')} api=${r.get('api_cost', 0):.4f} "
                  f"wall={r.get('wall_s')}s", flush=True)
    repro.sort(key=lambda r: (r["model"], r["world"], r["n"], r["seed"]))
    INPUTS.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(SNAP, "wb", mtime=0) as fh:
        fh.write(json.dumps(snaps, sort_keys=True).encode())
    with gzip.GzipFile(INPUTS / "calibration_prompts.json.gz", "wb", mtime=0) as fh:
        fh.write(json.dumps(prompts, sort_keys=True).encode())
    REPRO.write_text(json.dumps({"episodes": repro, "snapshots_sha256": canonical_hash(snaps),
                                 "all_ok": all(r["ok"] for r in repro)}, indent=1))
    return {"repro": repro, "snaps": snaps}


_SNAPS = {}


def snapshots() -> dict:
    if "s" not in _SNAPS:
        with gzip.open(SNAP, "rb") as fh:
            _SNAPS["s"] = json.loads(fh.read().decode())
    return _SNAPS["s"]


# ----------------------------------------------------------------------------- targets
def mean_prompt(model, world, n) -> float:
    """Mean over seeds of the episode's mean prompt tokens per coordinator call (stored raw-report coordinator)."""
    v = []
    for s in SEEDS:
        C = coord_rows(stored(model, world, n, s))
        v.append(sum(c[3] for c in C) / len(C))
    return sum(v) / len(v)


def targets() -> dict:
    out = {}
    for m in models_all():
        for w in WORLDS:
            t8 = mean_prompt(m, w, 8)
            d = out.setdefault(m, {}).setdefault(w, {"T8": round(t8, 1)})
            for L in LEVELS:
                if m == ARGON and L != 128:
                    continue
                tl = mean_prompt(m, w, L)
                d[str(L)] = {"T": round(tl, 1), "P": round(tl - t8, 1)}
    return out


def load_targets() -> dict:
    return json.loads(TARGETS.read_text())


def target_chars(model: str, world: str, kind: str, level: int, tg: dict = None) -> int:
    tg = tg or load_targets()
    return int(tg["chars"][model][world][kind][str(level)])


# ----------------------------------------------------------------------------- padders
_TEXT = {}


def background() -> str:
    if "t" not in _TEXT:
        _TEXT["t"] = RP.BACKGROUND.read_text(encoding="utf-8")
    return _TEXT["t"]


def padder(model: str, world: str, seed: int, kind: str, level: int, chars: int = None) -> RP.Padder:
    chars = chars if chars is not None else target_chars(model, world, kind, level)
    if kind == "neutral":
        return RP.Padder("neutral", level, chars, text=background())
    S = snapshots()[model]
    return RP.Padder("foreign", level, chars, worlds=[S[w][str(s)] for w, s in sources(world, seed)])


class PadWorlds:
    """Stands in for rescueenv.span inside scripts/nc_span_run.py episode() (bound by bind(), never at import)."""

    def __getattr__(self, name):
        return getattr(RS, name)

    @staticmethod
    def make(world, n, design, engine, seed, base_reach=True, coord_floor=2000):
        if design.startswith("pad-"):
            if n != 8 or not base_reach or coord_floor != 2000:
                raise ValueError("padding runs only in the span study's 8-drone configuration")
            kind, level = RP.parse_design(design)
            return RP.make(world, engine, seed, padder(engine.model, world, seed, kind, level))
        return RS.make(world, n, design, engine, seed, base_reach, coord_floor)


def bind(out: Path = None):
    SR.OUT = out or SPAN_OUT
    SR.RS = PadWorlds()


def jobs(stage: str, models=None, worlds=None, seeds=None, kinds=None, levels=None) -> list:
    if stage == "A":
        ms, ks, ls = models or CHEAP, kinds or KINDS, levels or LEVELS
    elif stage == "B":
        ms, ks, ls = [ARGON], ["foreign"], [128]
    elif stage == "C":
        ms, ks, ls = [ARGON], ["neutral"], [128]
    else:
        raise ValueError(stage)
    return [("rescue", w, 8, RP.design(k, L), m, s) for m in ms for w in (worlds or WORLDS) for k in ks for L in ls
            for s in (seeds if seeds is not None else SEEDS)]


def b_steps(stage: str) -> list:
    """Stages B and C by step of the budget rule: 0 both worlds, seeds 0-2; 1 seeds 0-1; 2 seed 0."""
    return [jobs(stage, seeds=s) for s in ([0, 1, 2], [0, 1], [0])]


# ----------------------------------------------------------------------------- ledger and spend guard
_lock = threading.Lock()


def ledger_rows(path: Path = None) -> list:
    path = path or LEDGER
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def ledger_total(path: Path = None, stage: str = None) -> float:
    return sum(float(r.get("api_usd", 0.0)) for r in ledger_rows(path)
               if r.get("row") in ("calibration", "episode", "failed_attempt") and (stage is None or r.get("stage") == stage))


def ledger_write(row: dict, path: Path = None):
    path = path or LEDGER
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as fh:
            fh.write(json.dumps(dict(row, t=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))) + "\n")


class SpendCap(RuntimeError):
    pass


_LIVE = set()


class Spend:
    """Client wrapper for one attempt at an episode: the API spend of its uncached calls; no call starts once the
    ledger total plus the spend of this process's attempts in flight exceeds HARD_CAP - GUARD_MARGIN."""

    def __init__(self, client, ledger: Path = None):
        self.client, self.stats, self.ledger = client, client.stats, ledger
        self.api, self.calls = 0.0, 0
        self._lk = threading.Lock()

    def generate(self, model, user, system=None, **kw):
        live = sum(w.api for w in list(_LIVE))
        led = ledger_total(self.ledger)
        if led + live > HARD_CAP - GUARD_MARGIN:
            raise SpendCap(f"hard-cap guard: ledger ${led:.2f} + in flight ${live:.2f}")
        r = self.client.generate(model, user, system, **kw)
        if not r.cached:
            with self._lk:
                self.api += float(r.cost_usd)
                self.calls += 1
        return r


def list_cost(model: str, pin: float, pout: float) -> float:
    a, b = PRICE[model]
    return (pin * a + pout * b) / 1e6


def gzip_logs(p: Path):
    lp = p.with_suffix(".logs.jsonl")
    if lp.exists():
        with open(lp, "rb") as src, gzip.GzipFile(str(lp) + ".gz", "wb", mtime=0) as dst:
            dst.write(src.read())
        lp.unlink()


def run(jobs_: list, client, stage: str, parallel: int = 12, proc: str = "run", ledger: Path = None,
        sleep=time.sleep) -> tuple:
    """Episodes through scripts/nc_span_run.py episode() (bind() first); a failed attempt (API error) is logged with its
    spend and rerun after a pause (its calls come from the cache). No episode starts once the ledger total reaches
    CEILING."""
    assert SR.OUT != ROOT / "experiments/nc/span" and isinstance(SR.RS, PadWorlds), "bind() first"
    st = {"ran": 0}
    lk = threading.Lock()

    def one(j):
        if SR.done(j):
            return None
        if ledger_total(ledger) >= CEILING:
            raise SpendCap(f"ceiling ${CEILING:.2f} reached")
        for attempt in range(ATTEMPTS):
            w = Spend(client, ledger)
            _LIVE.add(w)
            try:
                rec = SR.episode(j, w)
                break
            except Exception as e:  # noqa: BLE001 - log the attempt, retry transient API errors
                msg = f"{type(e).__name__}: {str(e)[:300]}"
                ledger_write({"row": "failed_attempt", "stage": stage, "proc": proc, "job": list(j), "attempt": attempt,
                              "api_usd": round(w.api, 6), "error": msg}, ledger)
                if isinstance(e, SpendCap) or attempt + 1 >= ATTEMPTS or not any(x in msg for x in TRANSIENT):
                    raise
                pause = min(900.0, 60.0 * 2 ** attempt)
                print(f"[{proc}] {j} attempt {attempt} failed ({msg[:120]}); retry in {pause:.0f}s", flush=True)
                sleep(pause)
            finally:
                _LIVE.discard(w)
        gzip_logs(SR.path(j))
        api = (rec.get("api") or {}).get("cost_usd", 0.0)
        C = rec.get("calls") or []
        pin, pout = sum(c[3] for c in C), sum(c[4] for c in C)
        with lk:
            st["ran"] += 1
        ledger_write({"row": "episode", "stage": stage, "proc": proc, "model": j[4], "world": j[1], "design": j[3],
                      "seed": j[5], "api_usd": round(api, 6), "list_usd": round(list_cost(j[4], pin, pout), 6),
                      "calls": len(C), "prompt_tokens": pin, "output_tokens": pout,
                      "truncated": sum(1 for c in C if c[5] in ("MAX_TOKENS", "length")), "wall_s": rec.get("wall_s")},
                     ledger)
        print(f"[{proc}] {j[4]} {j[1]} {j[3]} s{j[5]} calls={len(C)} api=${api:.3f} wall={rec.get('wall_s')}s "
              f"ledger=${ledger_total(ledger):.3f}", flush=True)                     # no score is printed
        return rec

    jobs_ = sorted(jobs_, key=lambda j: (-int(j[3].split("-")[-1]), j[4], j[1], j[5]))     # the longest prompts first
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
    ledger_write({"row": "process", "stage": stage, "proc": proc, "episodes_run": st["ran"], "failed": fails,
                  "client_api_usd": round(float(snap.get("api_cost_usd", 0.0)), 6),
                  "client_calls": snap.get("calls", 0), "client_cache_hits": snap.get("cache_hits", 0)}, ledger)
    return st, fails


def make_client(concurrency: int = 12, cache: bool = True):
    from natureswarm.llm import LLMClient
    return LLMClient(max_concurrency=concurrency, timeout_s=600, max_retries=30, use_cache=cache)


# ----------------------------------------------------------------------------- calibration
def calibration_items() -> list:
    """Per model and world (seed 0): the stored 8-drone episode's coordinator prompts at the first call at or after
    ticks 0, 20 and 40 (Argon: 20 only), unpadded and with each padding type at 32 and 128 drones (Argon: 128)."""
    with gzip.open(INPUTS / "calibration_prompts.json.gz", "rb") as fh:
        P = json.loads(fh.read().decode())
    tg = targets()
    items = []
    for m in models_all():
        for w in WORLDS:
            pr = P[m][w]["0"]
            ticks = sorted(int(t) for t in pr)
            for t0 in ((20,) if m == ARGON else CALIB_TICKS):
                t = min(x for x in ticks if x >= t0)
                system, prompt = pr[str(t)]
                items.append({"model": m, "world": w, "tick": t, "kind": "none", "level": 8, "chars": 0,
                              "system": system, "prompt": prompt})
                for k in KINDS:
                    for L in ((128,) if m == ARGON else (32, 128)):
                        c0 = int(tg[m][w][str(L)]["P"] * INIT_CPT[k])
                        block, used = padder(m, w, 0, k, L, chars=c0).block(t)
                        items.append({"model": m, "world": w, "tick": t, "kind": k, "level": L, "chars": len(block),
                                      "system": system, "prompt": RP.insert(prompt, block)})
    return items


def calibrate() -> list:
    """Live calls (no cache) on the calibration prompts: prompt tokens with and without each padding block. Short
    replies (64 tokens; Argon 256); every call is in the ledger."""
    client = make_client(16, cache=False)
    items = calibration_items()

    def one(i_c):
        i, c = i_c
        m = c["model"]
        st = SR.engine_settings("rescue", m)
        th = "low" if "gpt-oss" in m else st["thinking"]
        r = client.generate(m, c["prompt"], c["system"], temperature=0.7, seed=CALIB_SEED + i,
                            max_output_tokens=256 if m == ARGON else 64, thinking=th, tag="calibrate")
        row = {"row": "calibration", "stage": "calibration", "model": m, "world": c["world"], "tick": c["tick"],
               "kind": c["kind"], "level": c["level"], "block_chars": c["chars"],
               "prompt_chars": len(c["prompt"]) + len(c["system"]), "prompt_tokens": r.prompt_tokens,
               "output_tokens": r.output_tokens + r.thought_tokens, "finish": r.finish_reason,
               "api_usd": round(float(r.cost_usd), 6)}
        ledger_write(row)
        return row
    with ThreadPoolExecutor(max_workers=12) as ex:
        rows = list(ex.map(one, list(enumerate(items))))
    CALIB.write_text(json.dumps(rows, indent=1))
    return rows


def chars_per_token(rows: list) -> dict:
    """Per model, padding type and level: block characters per added prompt token (ratio of sums over the calibration
    prompts of that level, both worlds: padded minus unpadded prompt tokens of the same prompt). Levels 32 and 128 are
    measured (Argon: 128); 64 takes the mean of the two."""
    base = {(r["model"], r["world"], r["tick"]): r["prompt_tokens"] for r in rows if r["kind"] == "none"}
    out = {}
    for m in models_all():
        for k in KINDS:
            d = out.setdefault(m, {}).setdefault(k, {})
            for L in (32, 128):
                R = [r for r in rows if r["model"] == m and r["kind"] == k and r["level"] == L]
                if not R:
                    continue
                add = sum(r["prompt_tokens"] - base[(m, r["world"], r["tick"])] for r in R)
                d[str(L)] = sum(r["block_chars"] for r in R) / add
            if "32" in d:
                d["64"] = (d["32"] + d["128"]) / 2
    return out


def write_targets(rows: list = None) -> dict:
    rows = rows if rows is not None else json.loads(CALIB.read_text())
    tg = targets()
    cpt = chars_per_token(rows)
    chars = {m: {w: {k: {str(L): int(round(tg[m][w][str(L)]["P"] * cpt[m][k][str(L)])) for L in LEVELS
                         if str(L) in tg[m][w]} for k in KINDS} for w in WORLDS} for m in models_all()}
    out = dict(tg, chars=chars, chars_per_token=cpt)
    TARGETS.write_text(json.dumps(out, indent=1))
    return out


# ----------------------------------------------------------------------------- checks of every block
def check_blocks() -> dict:
    """Every block of every cell at every even tick: its length against the target, the districts it uses, and that it
    carries no order line, no option line and (foreign) no own-district line or own drone id."""
    import re
    tg = load_targets()
    res = {"cells": [], "all_ok": True}
    for m in models_all():
        for w in WORLDS:
            for s in SEEDS:
                for k in KINDS:
                    for L in LEVELS:
                        if str(L) not in tg["chars"][m][w][k] or (m == ARGON and L != 128):
                            continue
                        pd_ = padder(m, w, s, k, L)
                        lens, used, bad = [], [], 0
                        for t in range(0, 60, 2):
                            b, u = pd_.block(t)
                            lens.append(len(b))
                            used.append(u)
                            if (re.search(r"DRONE \d+: <option", b) or re.search(r"^\d+\. (Search|Go to|Hold|Return)", b,
                                                                                 flags=re.M)):
                                bad += 1
                            if k == "foreign" and (re.search(r"\bA1\b", b) or
                                                   any(int(x) < 8 for x in re.findall(r"^- drone (\d+):", b, flags=re.M))):
                                bad += 1
                        tgt = pd_.target
                        ok = bad == 0 and max(lens) <= tgt and min(lens) >= tgt - 400
                        res["all_ok"] &= ok
                        res["cells"].append({"model": m, "world": w, "seed": s, "kind": k, "level": L, "target": tgt,
                                             "min": min(lens), "max": max(lens), "districts_min": min(used),
                                             "districts_max": max(used), "bad": bad, "ok": ok})
    CHECK.write_text(json.dumps(res, indent=1))
    return res


# ----------------------------------------------------------------------------- projection and budget rule
def projection() -> dict:
    """List-price projection per episode: the stored 8-drone episode of the same model, world and seed: its coordinator
    calls, each with its own prompt tokens plus the cell's padding tokens P (target) and its own output tokens
    ('mean'); 'high' = 1.5 x 'mean'."""
    tg = load_targets()
    out = {}
    for stage in ("A", "B", "C"):
        for j in jobs(stage):
            _, w, n, d, m, s = j
            kind, L = RP.parse_design(d)
            C = coord_rows(stored(m, w, 8, s))
            P = tg[m][w][str(L)]["P"]
            mean = list_cost(m, sum(c[3] for c in C) + P * len(C), sum(c[4] for c in C))
            out[j] = {"stage": stage, "mean": mean, "high": 1.5 * mean}
    return out


def stage_mean(proj: dict, js: list) -> float:
    return sum(proj[j]["mean"] for j in js)


def stage_allowed(mean: float, ledger: float = None, factor: float = 1.0) -> bool:
    led = ledger_total() if ledger is None else ledger
    return led + 1.25 * mean * factor <= CEILING


def b_step(stage: str, proj: dict = None, ledger: float = None, factor: float = 1.0):
    """The first step of stage B or C that the budget rule allows (None if none)."""
    proj = proj or projection()
    for i, js in enumerate(b_steps(stage)):
        if stage_allowed(stage_mean(proj, js), ledger, factor):
            return i
    return None


def b_factor() -> float:
    """Stage C: measured API spend of the B episodes over their projected 'mean' (1 if B did not run)."""
    proj = projection()
    rows = [r for r in ledger_rows() if r.get("row") == "episode" and r.get("stage") == "B"]
    if not rows:
        return 1.0
    pm = sum(proj[("rescue", r["world"], 8, r["design"], r["model"], r["seed"])]["mean"] for r in rows)
    return sum(r["list_usd"] for r in rows) / pm


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["replay", "targets", "calibrate", "check", "project", "run", "status"])
    ap.add_argument("--stage", default="A", choices=["A", "B", "C"])
    ap.add_argument("--models", default="")
    ap.add_argument("--worlds", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--parallel", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--proc", default="")
    a = ap.parse_args()
    if a.cmd == "replay":
        r = replay_all(a.workers)
        print("all reproduced:", all(x["ok"] for x in r["repro"]))
        return
    if a.cmd == "targets":
        print(json.dumps(targets(), indent=1))
        return
    if a.cmd == "calibrate":
        rows = calibrate()
        tg = write_targets(rows)
        print(json.dumps(tg["chars_per_token"], indent=1))
        print(f"calibration spend ${sum(r['api_usd'] for r in rows):.4f}; ledger ${ledger_total():.4f}")
        return
    if a.cmd == "check":
        r = check_blocks()
        print("all ok:", r["all_ok"], "cells:", len(r["cells"]))
        for c in r["cells"]:
            if not c["ok"] or c["seed"] == 0:
                print(c)
        return
    if a.cmd == "project":
        P = projection()
        for stage in ("A", "B", "C"):
            js = jobs(stage)
            print(f"stage {stage}: {len(js)} episodes, mean ${stage_mean(P, js):.2f}, "
                  f"high ${sum(P[j]['high'] for j in js):.2f}")
        for stage in ("B", "C"):
            for i, js in enumerate(b_steps(stage)):
                print(f"  {stage} step {i}: {len(js)} episodes, mean ${stage_mean(P, js):.2f}")
        print(f"ledger ${ledger_total():.4f}; stage A allowed: {stage_allowed(stage_mean(P, jobs('A')))}")
        return
    bind()
    if a.cmd == "status":
        print(f"ledger ${ledger_total():.4f}")
        for stage in ("A", "B", "C"):
            js = jobs(stage)
            print(f"{stage}: {sum(SR.done(j) for j in js)} of {len(js)} episodes done")
        return
    js = jobs(a.stage, models=a.models.split(",") if a.models else None,
              worlds=a.worlds.split(",") if a.worlds else None,
              seeds=[int(x) for x in a.seeds.split(",")] if a.seeds else None)
    P = projection()
    if a.stage == "A":
        left = [j for j in js if not SR.done(j)]
        if not stage_allowed(stage_mean(P, left)):
            print("budget rule: stage A does not fit", flush=True)
            return
    else:
        prev = "A" if a.stage == "B" else "B"
        if sum(SR.done(j) for j in jobs(prev)) < len(jobs(prev)) and prev == "A":
            print("stage A has not finished", flush=True)
            return
        step = b_step(a.stage, P, factor=b_factor() if a.stage == "C" else 1.0)
        if step is None:
            print(f"budget rule: stage {a.stage} does not fit at any step", flush=True)
            return
        allowed = set(b_steps(a.stage)[step])
        js = [j for j in js if j in allowed]
        print(f"stage {a.stage}: step {step}, {len(js)} episodes", flush=True)
    client = make_client(a.concurrency)
    random.Random(0).shuffle(js)
    proc = a.proc or f"{a.stage}-{os.getpid()}"
    print(f"{len(js)} episodes ({sum(1 for j in js if not SR.done(j))} to run); ledger ${ledger_total():.3f}", flush=True)
    st, fails = run(js, client, a.stage, a.parallel, proc=proc)
    print(f"done: {st['ran']} run, {fails} failed; ledger ${ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
