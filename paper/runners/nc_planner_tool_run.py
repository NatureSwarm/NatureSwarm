#!/usr/bin/env python3
"""A coordinator with a planner tool (pre-registered in registrations/prereg_planner_tool.md).

Arm E, centre-tool (rescueenv/centre_plus.py): the state-table coordinator of the competent-centre study, run by the
three cheap models, also reads the greedy planner's proposed assignment (computed by greedy_plan() on the same table,
the proposal of centre-greedy) and may accept it or change any order; a drone without a valid order follows the
proposal. Span-of-control worlds (rescueenv/span.py: simple and complex, 8 to 128 drones in N / 8 districts, the base
station network reaching every drone; seeds 0-2), with the span study's engine settings (scripts/nc_span_run.py
engine_settings) and its episode code path (scripts/nc_span_run.py episode(), SpanEngine). bind() points the span
runner's output directory at experiments/nc/planner_tool/span and its world module at ToolWorlds (centre-tool from
rescueenv/centre_plus.py, every other design from rescueenv/span.py unchanged). Importing this module changes nothing.

Spend ledger: experiments/nc/planner_tool/spend.jsonl (one row per episode, per failed attempt and per process).
Hard cap US$30 of live API spend; one runner process at a time.

  python3 scripts/nc_planner_tool_run.py dry                 # rule-based dry run of arm E (seed 0; no call)
  python3 scripts/nc_planner_tool_run.py project             # cost projection and the budget rule
  python3 scripts/nc_planner_tool_run.py run --parallel 8 --concurrency 8
  python3 scripts/nc_planner_tool_run.py status
  python3 scripts/nc_planner_tool_run.py gzip-logs           # compress the decision logs (.logs.jsonl -> .gz)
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
from natureswarm.rescueenv import span as RS  # noqa: E402

OUT = ROOT / "experiments/nc/planner_tool"
SPAN_OUT = OUT / "span"
LEDGER = OUT / "spend.jsonl"
DRY = OUT / "dry_run.json"
CENTRE = ROOT / "experiments/nc/competent_centre"
HARD_CAP = 30.0                        # US$ of live API spend, this study in all
CEILING = 28.0                         # no episode starts if ledger + reserves in flight + its reserve exceed this
GUARD_MARGIN = 0.5                     # live guard: no call starts once ledger + spend in flight > HARD_CAP - this
MIN_FREE = 2e9                         # bytes free on / below which no episode starts (it waits)

DESIGN = CP.TOOL_DESIGN                # centre-tool
CHEAP = list(SR.MODELS)                # Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B
WORLDS = list(SR.RESCUE_WORLDS)        # simple, complex
SIZES = list(RS.SIZES)                 # 8, 16, 32, 64, 128
CORE = [8, 32, 128]                    # the registered core sizes (16 and 64 run if the budget rule allows)
SEEDS = list(SR.SEEDS)                 # 0, 1, 2
RESERVE = {8: 0.02, 16: 0.03, 32: 0.04, 64: 0.07, 128: 0.12}    # US$ held per episode in flight (registered)
ATTEMPTS = 8
TRANSIENT = ("HTTP 403", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "giving up after", "Timeout",
             "ConnectionError", "RemoteDisconnected", "SSLError", "ProxyError")


# ----------------------------------------------------------------------------- the span runner, pointed at this study
class ToolWorlds:
    """Stands in for rescueenv.span inside scripts/nc_span_run.py episode() (bound by bind(), never at import):
    centre-tool is built from rescueenv/centre_plus.py; every other design and every other name is rescueenv.span's."""

    def __getattr__(self, name):
        return getattr(RS, name)

    @staticmethod
    def make(world, n, design, engine, seed, base_reach=True, coord_floor=2000):
        if design == DESIGN:
            if not base_reach or coord_floor != 2000:
                raise ValueError("the tool-using coordinator runs only in the span study's configuration")
            return CP.make_tool(world, n, engine, seed)
        if design in CP.DESIGNS:
            return CP.make(world, n, design, engine, seed)
        return RS.make(world, n, design, engine, seed, base_reach, coord_floor)


def bind(out: Path = None):
    """Point the span runner at this study (output directory and world module; engine settings unchanged)."""
    SR.OUT = out or SPAN_OUT
    SR.RS = ToolWorlds()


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


# ----------------------------------------------------------------------------- running
def run(jobs_: list, client, cap: float = CEILING, parallel: int = 8, proc: str = "run", ledger: Path = None,
        sleep=time.sleep, free=None) -> tuple:
    """Episodes through scripts/nc_span_run.py episode() (bind() first). An episode starts only if the ledger total, the
    reserves of this process's episodes in flight and its own reserve stay at or below min(cap, CEILING); otherwise it
    is refused (no call). A failed attempt (API error, e.g. the transient Gemini HTTP 403) is logged with its spend and
    rerun after a pause (its calls come from the cache). The score is not printed or logged (blind until the
    analysis)."""
    assert SR.OUT != ROOT / "experiments/nc/span" and isinstance(SR.RS, ToolWorlds), "bind() first"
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


# ----------------------------------------------------------------------------- dry run and projection
def dry(path: Path = DRY) -> dict:
    """Before registration: the span runner's rule-based dry run (random orders; no call) of arm E on seed 0 of every
    world and size, as experiments/nc/competent_centre/dry_run.json holds it for the state-table coordinator."""
    bind()
    res = json.loads(path.read_text()) if path.exists() else {}
    for w in WORLDS:
        for n in SIZES:
            k = f"rescue|{w}|{n}|{DESIGN}"
            if k in res:
                continue
            rows = []
            SR.episode(("rescue", w, n, DESIGN, "dry", 0), None, policy=SR.dry_policy(rows))
            res[k] = {"calls": len(rows), "chars": sum(r[1] for r in rows),
                      "coord_calls": sum(1 for r in rows if r[0] < 0), "orders": sum(r[2] for r in rows)}
            print(k, res[k], flush=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res, indent=1))
    return res


def stored_table(world, n, seed, model) -> dict:
    p = CENTRE / "span/rescue" / model.replace("/", "_") / f"{world}-{n}" / "centre-table" / f"s{seed}.json"
    return json.loads(p.read_text())


def projection(dry_res: dict = None) -> dict:
    """List-price projection per episode (list price = API spend for uncached calls): the stored state-table episode of
    the same cell (competent-centre study, arm A), its calls times the dry run's ratio of E to A calls, its prompt
    tokens per call times the dry run's ratio of prompt characters per call, and its output tokens per call unchanged
    ('mean'); 'high' = 1.5 x 'mean'."""
    dry_res = dry_res if dry_res is not None else json.loads(DRY.read_text())
    a_dry = json.loads((CENTRE / "dry_run.json").read_text())
    out = {}
    for w in WORLDS:
        for n in SIZES:
            e, a = dry_res[f"rescue|{w}|{n}|{DESIGN}"], a_dry[f"rescue|{w}|{n}|centre-table"]
            r_calls = e["calls"] / a["calls"]
            r_tok = (e["chars"] / e["calls"]) / (a["chars"] / a["calls"])
            for m in CHEAP:
                for s in SEEDS:
                    C = [x for x in stored_table(w, n, s, m)["calls"] if x[2] == -1]
                    calls = len(C) * r_calls
                    pin = sum(x[3] for x in C) / len(C) * r_tok * calls
                    opc = sum(x[4] for x in C) / len(C)
                    mean = list_cost(m, pin, opc * calls)
                    out[(w, n, m, s)] = {"calls": calls, "prompt_per_call": pin / calls, "out_per_call": opc,
                                         "mean": mean, "high": 1.5 * mean, "r_calls": r_calls, "r_tok": r_tok}
    return out


def stage_totals(proj: dict) -> dict:
    tot = {}
    for name, sizes in (("core (8, 32, 128)", CORE), ("16 and 64", [16, 64])):
        ks = [k for k in proj if k[1] in sizes]
        tot[name] = {"episodes": len(ks), "mean": sum(proj[k]["mean"] for k in ks),
                     "high": sum(proj[k]["high"] for k in ks)}
    return tot


def budget_rule(proj: dict, ledger: float = None) -> list:
    """The registered rule: the core sizes run if ledger + 1.25 x their 'mean' <= CEILING; 16 and 64 drones run if
    ledger + 'high' of the core + 1.25 x their own 'mean' <= CEILING."""
    led = ledger_total() if ledger is None else ledger
    t = stage_totals(proj)
    sizes = []
    core = t["core (8, 32, 128)"]
    if led + 1.25 * core["mean"] <= CEILING:
        sizes += CORE
        if led + core["high"] + 1.25 * t["16 and 64"]["mean"] <= CEILING:
            sizes += [16, 64]
    return sorted(sizes)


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
    ap.add_argument("cmd", choices=["dry", "project", "run", "status", "gzip-logs"])
    ap.add_argument("--models", default="")
    ap.add_argument("--worlds", default="")
    ap.add_argument("--sizes", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--cap", type=float, default=CEILING)
    ap.add_argument("--proc", default="E")
    a = ap.parse_args()
    if a.cmd == "dry":
        dry()
        return
    if a.cmd == "project":
        P = projection()
        for k, v in sorted(P.items()):
            if k[3] == 0:
                print("  ", k, {x: round(y, 4) for x, y in v.items()})
        for k, v in stage_totals(P).items():
            print("stage", k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items()})
        print(f"ledger ${ledger_total():.3f}; sizes the budget rule allows now: {budget_rule(P)}")
        return
    if a.cmd == "gzip-logs":
        print(f"compressed {gzip_logs()} decision logs")
        return
    bind()
    if a.cmd == "status":
        js = jobs()
        print(f"ledger ${ledger_total():.3f}; {sum(SR.done(j) for j in js)} of {len(js)} episodes done")
        return
    sizes = [int(x) for x in a.sizes.split(",")] if a.sizes else budget_rule(projection())
    js = jobs(models=a.models.split(",") if a.models else None, worlds=a.worlds.split(",") if a.worlds else None,
              sizes=sizes, seeds=[int(x) for x in a.seeds.split(",")] if a.seeds else None)
    client = make_client(a.concurrency)
    random.Random(0).shuffle(js)
    print(f"{len(js)} episodes ({sum(1 for j in js if not SR.done(j))} to run); sizes {sizes}; cap ${a.cap:.2f}; "
          f"ledger ${ledger_total():.3f}", flush=True)
    st, fails = run(js, client, a.cap, a.parallel, proc=a.proc)
    print(f"done: {st['ran']} run, {fails} failed; ledger ${ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
