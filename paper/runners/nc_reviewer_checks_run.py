#!/usr/bin/env python3
"""Two reviewer-requested checks, pre-registered together (registrations/prereg_reviewer_checks.md).

Check A (the new model's own comparator). Gemini 3.6 Flash, whose raw-report coordinator ran in the span worlds in the
out-of-sample test of the span law (experiments/nc/span_theory/span), runs two decentralized designs in the same worlds:
threshold drones (threshold2-v2, the span study's fixed threshold design) and Mosaic with neighbour-only relay
(mosaic-11101-con-f0, the information-load study's design), with 8 and 128 drones, both worlds, seeds 0-2. D(N) is its
coordinator's fraction rescued minus its own best local design (per cell the better of the two), the mean of the two
worlds' means over seeds. The episodes run through the span runner's own code path (scripts/nc_span_run.py episode(),
SpanEngine, engine_settings), with the information-load study's world module (scripts/nc_info_load_run.py
SpanWorlds: neighbour-only Mosaic from rescueenv/evo_regimes.py, every other design from rescueenv/span.py unchanged);
main() points the span runner's output directory at experiments/nc/reviewer_checks/span and its engine settings at
a_settings (the drone reply budget of the pre-registration); importing this module changes nothing.

Check B (a centre with tools under the failures that define a fragile centre). The greedy planner (rescueenv/
centre_plus.py greedy_plan, no language model) as the centre of the standard drone missions (rescueenv/planner_std.py)
in rescue-clustered and its three failures (rescue-basefail, rescue-blackout, rescue-misinfo), seeds 0-5, and in the
realistic-constraint layer (rt-clustered-32/64, rt-wildfire-32/64, idealized and realistic, seeds 0-2). No call.

Ledger: experiments/nc/reviewer_checks/spend.jsonl (probe calls, episodes, per-process cumulative client spend, budget
decisions). Hard cap US$15 of live API spend for both checks.

  python3 scripts/nc_reviewer_checks_run.py prompts        # rule-based capture of drone prompts (no call)
  python3 scripts/nc_reviewer_checks_run.py probe          # Gemini 3.6 Flash on the captured prompts (no episode)
  python3 scripts/nc_reviewer_checks_run.py project
  python3 scripts/nc_reviewer_checks_run.py a8             # check A, 8 drones
  python3 scripts/nc_reviewer_checks_run.py a128           # check A, 128 drones by the budget rule
  python3 scripts/nc_reviewer_checks_run.py b              # check B (no call)
  python3 scripts/nc_reviewer_checks_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import json
import math
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_info_load_run as IL  # noqa: E402
import nc_span_run as SR  # noqa: E402

OUT = ROOT / "experiments/nc/reviewer_checks"
SPAN_OUT = OUT / "span"
ROBUST_OUT = OUT / "robust"
REAL_OUT = OUT / "realistic"
LEDGER = OUT / "spend.jsonl"
CALL_LOG = OUT / "span_calls.jsonl"
PROMPTS = OUT / "probe_prompts.json"
PREREG = ROOT / "paper_nc/notes/prereg_reviewer_checks.md"
THEORY_SPAN = ROOT / "experiments/nc/span_theory/span"           # the stored Gemini 3.6 Flash coordinator episodes

# ----------------------------------------------------------------------------- check A
MODEL = "or/google/gemini-3.6-flash"
PRICE = (0.75, 3.75)                      # US$ per 1M input / output tokens (reasoning billed as output)
THR = "threshold2-v2"                     # the span study's fixed threshold design
CON = IL.CONTACT                          # mosaic-11101-con-f0, Mosaic with neighbour-only relay
A_DESIGNS = (THR, CON)
COORD = "hierarchy"                       # the raw-report coordinator (stored, not rerun)
WORLDS = ("simple", "complex")
SEEDS = (0, 1, 2)
A_SIZES = (8, 128)
HARD_CAP = 15.0
SAFETY = 1.25                             # budget-rule factor on projections
RESERVE = {8: 0.40, 128: 6.0}             # US$ held per episode in flight
PROBE_DRONE_BUDGETS = (700, 2000)         # the span engine's budget and the competent-centre study's (arm D)

# ----------------------------------------------------------------------------- check B
PLANNER = "planner"                       # model name of the planner's episodes (no calls)
B_DESIGN = "centre-greedy"
B_BASE = "rescue-clustered"
B_FAIL = ("rescue-basefail", "rescue-blackout", "rescue-misinfo")
B_SEEDS = (0, 1, 2, 3, 4, 5)
B_REAL = ("rt-clustered-32", "rt-clustered-64", "rt-wildfire-32", "rt-wildfire-64")
B_CONDS = ("ideal", "realistic")
B_REAL_SEEDS = (0, 1, 2)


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


def ledger_total(path: Path = None) -> float:
    """Live API spend (US$): probe calls plus, per runner process, the largest cumulative client spend it recorded
    (every episode and every failed attempt of that process; cached calls are free)."""
    tot, procs = 0.0, {}
    for r in ledger_rows(path):
        if r.get("row") == "probe":
            tot += float(r.get("api_usd", 0.0))
        elif r.get("row") in ("progress", "process"):
            procs[r["proc"]] = max(procs.get(r["proc"], 0.0), float(r.get("client_api_usd", 0.0)))
    return tot + sum(procs.values())


def list_cost(prompt_tokens: float, output_tokens: float) -> float:
    return (prompt_tokens * PRICE[0] + output_tokens * PRICE[1]) / 1e6


def make_client(concurrency: int = 64, use_cache: bool = True):
    from natureswarm.llm import LLMClient
    return LLMClient(max_concurrency=concurrency, timeout_s=600.0, max_retries=30,
                     cache_dir=".cache/llm" if use_cache else None, use_cache=use_cache)


class CallLog:
    """Client wrapper appending one row per call (tokens, reasoning tokens, finish reason, latency, cache hit, cost,
    reply budget, provider) to a JSONL file. It changes nothing about the call."""

    def __init__(self, client, path: Path):
        self.client, self.stats, self.path = client, client.stats, path
        self._lk = threading.Lock()

    def generate(self, model, user, system=None, **kw):
        r = self.client.generate(model, user, system, **kw)
        row = {"model": model, "prompt_tokens": int(r.prompt_tokens), "output_tokens": int(r.output_tokens),
               "reasoning_tokens": int(r.thought_tokens), "finish": str(r.finish_reason or ""),
               "latency_s": round(float(r.latency_s), 3), "cached": bool(r.cached), "cost_usd": float(r.cost_usd),
               "max_tokens": int(kw.get("max_output_tokens", 0)), "provider": r.provider}
        with self._lk:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as fh:
                fh.write(json.dumps(row) + "\n")
        return r


# ----------------------------------------------------------------------------- probe (before registration)
PROBE_TICKS = (0, 10, 20, 35)


def capture_prompts(designs=A_DESIGNS, sizes=A_SIZES, worlds=WORLDS, ticks=PROBE_TICKS, seed: int = 0) -> list:
    """Drone prompts of each design, size and world from a rule-based run (scripts/nc_span_run.py dry_policy through
    the span runner's episode() with the information-load world module; no call): the first drone prompt at each of
    `ticks` (or the next tick with an idle drone)."""
    keep = SR.RS
    SR.RS = IL.SpanWorlds()
    out = []
    try:
        for d in designs:
            for n in sizes:
                for w in worlds:
                    got = {}
                    base = SR.dry_policy([])

                    def pol(dec, rng, got=got):
                        if dec.agent >= 0:
                            for tk in ticks:
                                if tk not in got and dec.tick >= tk:
                                    got[tk] = {"design": d, "n": n, "world": w, "tick": dec.tick, "agent": dec.agent,
                                               "system": dec.system, "prompt": dec.prompt}
                        return base(dec, rng)
                    SR.episode(("rescue", w, n, d, "dry", seed), None, policy=pol)
                    out += [got[k] for k in sorted(got)]
    finally:
        SR.RS = keep
    return out


def probe(prompts: list, budgets=PROBE_DRONE_BUDGETS, short_ticks=(10, 20)) -> list:
    """Gemini 3.6 Flash on captured drone prompts (no episode, no call cache): with every reply budget in `budgets`
    for the prompts at `short_ticks`, and with the largest budget for the others. Tokens, reasoning, finish reason,
    whether the reply gives a readable decision, latency and cost go into the ledger; decisions are not scored."""
    import random
    from natureswarm.natureenv.common import Decision, parse_decision
    client = make_client(16, use_cache=False)
    jobs = []
    for i, c in enumerate(prompts):
        for b in budgets:
            if b == max(budgets) or c["tick"] in short_ticks or c["tick"] - 1 in short_ticks:
                jobs.append((i, c, b))

    def one(job):
        i, c, b = job
        t0 = time.time()
        try:
            r = client.generate(MODEL, c["prompt"], c["system"], temperature=0.7, seed=424242 + i,
                                max_output_tokens=b, thinking=None, tag="probe")
            err = ""
        except Exception as e:  # noqa: BLE001 - record and continue
            r, err = None, f"{type(e).__name__}: {str(e)[:200]}"
        read = False
        if r is not None and r.text:
            n_opt = len(re.findall(r"^\d+\. ", c["prompt"], flags=re.M))
            dd = Decision(c["agent"], c["tick"], c["system"], c["prompt"], n_opt, ("DECISION",))
            out = parse_decision(r.text, dd, random.Random(0))
            read = bool(out.get("parsed")) and not out.get("fallback")
        row = {"row": "probe", "model": MODEL, "design": c["design"], "n": c["n"], "world": c["world"],
               "tick": c["tick"], "budget": b, "prompt_tokens": r.prompt_tokens if r else 0,
               "output_tokens": r.output_tokens if r else 0, "reasoning_tokens": r.thought_tokens if r else 0,
               "finish": r.finish_reason if r else "", "decision_read": read,
               "latency_s": round(r.latency_s, 2) if r else None, "wall_s": round(time.time() - t0, 2),
               "error": err, "api_usd": round(float(r.cost_usd), 6) if r else 0.0, "provider": r.provider if r else ""}
        ledger_write(row)
        print(json.dumps(row), flush=True)
        return row

    with ThreadPoolExecutor(max_workers=8) as ex:
        return list(ex.map(one, jobs))


# ----------------------------------------------------------------------------- check A: settings, jobs, budget rule
DRONE_BUDGET = 2000                       # reply budget per drone call of Gemini 3.6 Flash (visible and reasoning)
_SR_SETTINGS = SR.engine_settings


def a_settings(env: str, model: str) -> dict:
    """The span runner's engine settings (700 tokens, the model's default reasoning, 32 workers); Gemini 3.6 Flash's
    drone calls get a reply budget of DRONE_BUDGET (the competent-centre study's rule for a reasoning model's drones;
    pre-registration section 2.2). Every other model's settings are unchanged."""
    st = dict(_SR_SETTINGS(env, model))
    if model == MODEL:
        st["max_output_tokens"] = DRONE_BUDGET
    return st


def bind_a(out: Path = None):
    """Point the span runner at check A (output directory, world module, engine settings); main() only."""
    SR.OUT = out or SPAN_OUT
    SR.RS = IL.SpanWorlds()
    SR.engine_settings = a_settings


def a_jobs(sizes=A_SIZES, designs=A_DESIGNS, worlds=WORLDS, seeds=SEEDS) -> list:
    return [("rescue", w, n, d, MODEL, s) for d in designs for n in sizes for w in worlds for s in seeds]


def a_path(job, base: Path = None) -> Path:
    env, w, n, d, m, s = job
    return (base or SPAN_OUT) / env / m.replace("/", "_") / f"{w}-{n}" / d / f"s{s}.json"


def a_done(job, base: Path = None) -> bool:
    return a_path(job, base).exists()


def episode_scores(design: str, n: int, base: Path = None) -> dict:
    """{(world, seed): fraction rescued} of Gemini 3.6 Flash's finished episodes of one design and size."""
    out = {}
    for w in WORLDS:
        for s in SEEDS:
            p = a_path(("rescue", w, n, design, MODEL, s), base)
            if p.exists():
                out[(w, s)] = float(json.loads(p.read_text())["result"]["score"])
    return out


def lead_design(base: Path = None) -> str:
    """The design that runs first at 128 drones (prereg section 2.5): the one with the higher mean fraction rescued in
    Gemini 3.6 Flash's own 8-drone episodes (mean of the two worlds' means over seeds 0-2); threshold2-v2 on a tie or
    when an 8-drone cell is missing."""
    means = {}
    for d in A_DESIGNS:
        sc = episode_scores(d, 8, base)
        if len(sc) < len(WORLDS) * len(SEEDS):
            return THR
        means[d] = float(np.mean([np.mean([sc[(w, s)] for s in SEEDS]) for w in WORLDS]))
    return CON if means[CON] > means[THR] + 1e-12 else THR


def queue_128(lead: str) -> list:
    """The registered order of the 128-drone episodes: the lead design in both worlds seed by seed, then the other."""
    other = CON if lead == THR else THR
    return [("rescue", w, 128, d, MODEL, s) for d in (lead, other) for s in SEEDS for w in WORLDS]


def stored_cheap_tokens(design: str, n: int) -> tuple:
    """(mean calls per episode, mean prompt tokens per call) of the three cheap models' stored episodes of a design."""
    base = ROOT / ("experiments/nc/span" if design == THR else "experiments/nc/info_load/span")
    calls, prompt = [], []
    for m in SR.MODELS:
        for f in sorted((base / "rescue" / m.replace("/", "_")).glob(f"*-{n}/{design}/s*.json")):
            C = json.loads(f.read_text())["calls"]
            calls.append(len(C))
            prompt.append(sum(c[3] for c in C))
    return float(np.mean(calls)), float(np.sum(prompt) / np.sum(calls))


def measured(design: str, n: int, path: Path = None) -> list:
    """Live API spend of Gemini 3.6 Flash's finished episodes of one design and size (ledger episode rows)."""
    return [float(r["api_usd"]) for r in ledger_rows(path)
            if r.get("row") == "episode" and r.get("design") == design and int(r.get("n", 0)) == n]


def out_per_call(design: str, n: int, path: Path = None) -> float:
    rows = [r for r in ledger_rows(path) if r.get("row") == "episode" and r.get("design") == design
            and int(r.get("n", 0)) == n]
    c = sum(r["calls"] for r in rows)
    return sum(r["output_tokens"] for r in rows) / c if c else float("nan")


def projection(design: str, n: int, path: Path = None) -> float:
    """Projected live API spend (US$) of one Gemini 3.6 Flash episode (prereg section 5): the measured mean at that
    design and size once one has finished; at 128 drones before that, the measured 8-drone mean times the ratio R of
    the list cost that Gemini 3.6 Flash's measured output per call (visible and reasoning, 8 drones) would have on the
    cheap models' stored calls and prompts at 128 and at 8 drones; at 8 drones before any episode, the probe's mean
    spend per call (2,000-token budget) times the cheap models' stored calls per 8-drone episode."""
    got = measured(design, n, path)
    if got:
        return float(np.mean(got))
    if n == 8:
        pr = [float(r["api_usd"]) for r in ledger_rows(path) if r.get("row") == "probe" and r.get("design") == design
              and int(r["n"]) == 8 and int(r["budget"]) == max(PROBE_DRONE_BUDGETS)]
        return float(np.mean(pr)) * stored_cheap_tokens(design, 8)[0]
    m8 = measured(design, 8, path)
    if not m8:
        raise SystemExit(f"no measured 8-drone episode of {design}")
    o = out_per_call(design, 8, path)

    def cost(k):
        calls, p = stored_cheap_tokens(design, k)
        return calls * list_cost(p, o)
    return float(np.mean(m8)) * cost(n) / cost(8)


def gate(spent: float, held: float, nxt: float, cap: float = HARD_CAP) -> bool:
    """An episode starts only if the spend so far (ledger and live), the reserve still held for the episodes in flight
    and 1.25 x its own projection stay within the cap."""
    return spent + held + SAFETY * nxt <= cap


class Guard:
    """Client wrapper of check A: logs every call (CallLog) and refuses any call once the ledger total before this
    process plus this process's live spend reaches the cap minus US$0.10 (the episode then fails and is reported as
    missing; it is not retried). It changes nothing about the calls it lets through."""

    def __init__(self, client, base: float, path: Path = CALL_LOG, cap: float = HARD_CAP):
        self.inner = CallLog(client, path)
        self.client, self.stats, self.base, self.cap = client, client.stats, base, cap

    def live(self) -> float:
        return float(self.client.stats.snapshot()["total"].get("api_cost_usd", 0.0))

    def generate(self, model, user, system=None, **kw):
        if self.base + self.live() > self.cap - 0.10:
            raise RuntimeError(f"hard-cap guard: ${self.base + self.live():.3f} spent")
        return self.inner.generate(model, user, system, **kw)


class EpisodeSpend:
    """Per-episode wrapper of the Guard: the live API spend of this episode's uncached calls (for its reserve). It
    changes nothing about the calls."""

    def __init__(self, guard: Guard):
        self.guard, self.stats, self.api = guard, guard.stats, 0.0
        self._lk = threading.Lock()

    def generate(self, model, user, system=None, **kw):
        r = self.guard.generate(model, user, system, **kw)
        if not r.cached:
            with self._lk:
                self.api += float(r.cost_usd)
        return r


def run_a(js: list, client: Guard, proc: str, parallel: int = 2, cap: float = HARD_CAP) -> dict:
    """Run check-A episodes through scripts/nc_span_run.py episode() (bind_a() first), in the listed order, at most
    `parallel` at a time; each starts only if gate() allows it (if the next one does not fit, no later one starts:
    the queue is a priority order). The reserve of an episode in flight is 1.25 x its projection minus what it has
    spent so far. Writes an episode row and a cumulative 'progress' row after every episode and a 'process' row at the
    end."""
    assert SR.OUT == SPAN_OUT and SR.engine_settings is a_settings, "bind_a() first"
    base = ledger_total()
    held = {}                                            # job -> (reserve, EpisodeSpend)
    lk = threading.Lock()
    state = {"ran": 0, "failed": 0, "refused": []}
    todo = [j for j in js if not SR.done(j)]

    def one(j, w):
        try:
            rec = SR.episode(j, w)
        finally:
            with lk:
                held.pop(j, None)
        C = rec.get("calls") or []
        api = (rec.get("api") or {}).get("cost_usd", 0.0)
        ledger_write({"row": "episode", "proc": proc, "model": j[4], "world": j[1], "n": j[2], "design": j[3],
                      "seed": j[5], "api_usd": round(api, 6), "list_usd": round(list_cost(sum(c[3] for c in C),
                                                                                         sum(c[4] for c in C)), 6),
                      "calls": len(C), "prompt_tokens": sum(c[3] for c in C), "output_tokens": sum(c[4] for c in C),
                      "truncated": sum(1 for c in C if c[5] in ("MAX_TOKENS", "length")),
                      "parse_failures": rec["llm"].get("parse_failures"), "wall_s": rec.get("wall_s"),
                      "score": rec["result"]["score"]})
        ledger_write({"row": "progress", "proc": proc, "client_api_usd": round(client.live(), 6)})
        print(f"[{proc}] {j[3]} {j[1]}-{j[2]} s{j[5]} calls={len(C)} api=${api:.3f} wall={rec.get('wall_s')}s "
              f"total=${base + client.live():.3f}", flush=True)
        return rec

    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {}
        i = 0
        while i < len(todo) or futs:
            while i < len(todo) and len(futs) < parallel:
                j = todo[i]
                nxt = projection(j[3], j[2])
                w = EpisodeSpend(client)
                with lk:
                    spent = base + client.live()
                    hold = sum(max(0.0, r - e.api) for r, e in held.values())
                    ok = gate(spent, hold, nxt, cap)
                    if ok:
                        held[j] = (SAFETY * nxt, w)
                if not ok:
                    if not futs:                         # nothing in flight: the budget rule stops here
                        state["refused"] = todo[i:]
                        i = len(todo)
                        break
                    break                                # wait for an episode in flight, then re-check
                ledger_write({"row": "start", "proc": proc, "job": list(j), "projection": round(nxt, 4),
                              "spent": round(spent, 4), "held": round(hold, 4)})
                futs[ex.submit(one, j, w)] = j
                i += 1
            if not futs:
                break
            done = next(as_completed(list(futs)))
            j = futs.pop(done)
            try:
                done.result()
                state["ran"] += 1
            except Exception as e:  # noqa: BLE001 - report and continue
                state["failed"] += 1
                ledger_write({"row": "failed", "proc": proc, "job": list(j), "error": f"{type(e).__name__}: {e}"[:300]})
                print("FAILED", j, type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
    snap = client.stats.snapshot()["total"]
    ledger_write({"row": "process", "proc": proc, "episodes_run": state["ran"], "failed": state["failed"],
                  "refused": [list(j) for j in state["refused"]],
                  "client_api_usd": round(float(snap.get("api_cost_usd", 0.0)), 6), "client_calls": snap.get("calls", 0),
                  "client_cache_hits": snap.get("cache_hits", 0), "client_prompt_tokens": snap.get("prompt_tokens", 0),
                  "client_output_tokens": snap.get("output_tokens", 0),
                  "client_reasoning_tokens": snap.get("thought_tokens", 0)})
    return state


# ----------------------------------------------------------------------------- check B
def b_jobs() -> list:
    """(condition, mission, seed): the standard missions (condition 'standard'), seeds 0-5; the realistic layer,
    idealized and realistic, seeds 0-2."""
    return ([("standard", m, s) for m in (B_BASE,) + B_FAIL for s in B_SEEDS]
            + [(c, m, s) for c in B_CONDS for m in B_REAL for s in B_REAL_SEEDS])


def b_path(job) -> Path:
    cond, mission, seed = job
    if cond == "standard":
        return ROBUST_OUT / PLANNER / mission / B_DESIGN / f"s{seed}.json"
    return REAL_OUT / cond / PLANNER / mission / B_DESIGN / f"s{seed}.json"


def b_episode(job) -> dict:
    """One planner episode (rescueenv/planner_std.py; no model call: the engine refuses any call)."""
    from natureswarm.natureenv.common import DecisionEngine
    from natureswarm.natureenv.realtime import CONDITIONS
    from natureswarm.rescueenv import planner_std as PS
    p = b_path(job)
    if p.exists():
        return json.loads(p.read_text())
    cond, mission, seed = job
    eng = DecisionEngine(None, PLANNER, temperature=0.7, base_seed=seed, policy=PS.no_call)
    t0 = time.time()
    m = PS.make(mission, eng, seed, None if cond == "standard" else CONDITIONS[cond])
    res = m.run()
    rec = {"mission": mission, "condition": cond, "org": B_DESIGN, "model": PLANNER, "seed": seed, "result": res,
           "llm": eng.stats(), "wall_s": round(time.time() - t0, 1)}
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(p)
    return rec


def run_b(parallel: int = 8) -> int:
    from concurrent.futures import ProcessPoolExecutor
    js = [j for j in b_jobs() if not b_path(j).exists()]
    with ProcessPoolExecutor(max_workers=parallel) as ex:
        for j, r in zip(js, ex.map(b_episode, js)):
            print(f"done {j} wall={r['wall_s']}s calls={r['llm']['calls']}", flush=True)
    ledger_write({"row": "b_process", "episodes_run": len(js), "client_api_usd": 0.0})
    return len(js)


# ----------------------------------------------------------------------------- the registration gate
def git(*args) -> str:
    import subprocess
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def registered() -> tuple:
    """(ok, reason): the pre-registration is committed, unchanged from HEAD and its commit is on the remote."""
    rel = str(PREREG.relative_to(ROOT))
    if not PREREG.exists():
        return False, "the pre-registration does not exist"
    if not git("ls-files", rel):
        return False, "the pre-registration is not committed"
    first = git("log", "--diff-filter=A", "--format=%H", "--", rel).splitlines()
    if not first or not git("branch", "-r", "--contains", first[-1]):
        return False, "the registration commit is not on the remote"
    return True, first[-1]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prompts", "probe", "project", "a8", "a128", "b", "status"])
    ap.add_argument("--parallel", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=64)
    a = ap.parse_args()
    if a.cmd == "prompts":
        ps = capture_prompts()
        PROMPTS.parent.mkdir(parents=True, exist_ok=True)
        PROMPTS.write_text(json.dumps(ps))
        print(f"{len(ps)} prompts -> {PROMPTS}")
        return
    if a.cmd == "probe":
        probe(json.loads(PROMPTS.read_text()))
        print(f"ledger total ${ledger_total():.3f}")
        return
    if a.cmd == "status":
        print(f"ledger total ${ledger_total():.3f} of ${HARD_CAP:.2f}; registered: {registered()}")
        for n in A_SIZES:
            for d in A_DESIGNS:
                print(f"  A {d} N={n}: {len(episode_scores(d, n))}/6 episodes")
        print(f"  B: {sum(1 for j in b_jobs() if b_path(j).exists())}/{len(b_jobs())} episodes")
        return
    if a.cmd == "project":
        print({f"{d}/{n}": round(projection(d, n), 4) for d in A_DESIGNS for n in (8,)})
        if all(measured(d, 8) for d in A_DESIGNS):
            print({f"{d}/128": round(projection(d, 128), 4) for d in A_DESIGNS}, "lead:", lead_design())
        print(f"spent ${ledger_total():.3f}")
        return
    ok, why = registered()
    if not ok:
        raise SystemExit(f"refused: {why}")
    if a.cmd == "b":
        run_b(a.parallel or 8)
        return
    bind_a()
    client = Guard(make_client(a.concurrency), ledger_total())
    proc = f"{a.cmd}-{os.getpid()}"
    if a.cmd == "a8":
        js = a_jobs(sizes=(8,))
        par = a.parallel or 12
    else:
        if not all(len(episode_scores(d, 8)) == len(WORLDS) * len(SEEDS) for d in A_DESIGNS):
            raise SystemExit("the 8-drone stage is not complete")
        lead = lead_design()
        js = queue_128(lead)
        par = a.parallel or 2
        ledger_write({"row": "budget", "stage": "a128", "lead": lead, "spent": round(ledger_total(), 4),
                      "projection": {d: round(projection(d, 128), 4) for d in A_DESIGNS}, "registration": why})
        print(f"lead design {lead}; projections {[round(projection(d, 128), 3) for d in A_DESIGNS]}", flush=True)
    print(f"{a.cmd}: {len(js)} episodes listed ({sum(1 for j in js if not SR.done(j))} to run); "
          f"ledger ${ledger_total():.3f}", flush=True)
    st = run_a(js, client, proc, par)
    print(f"{a.cmd} done: {st['ran']} run, {st['failed']} failed, {len(st['refused'])} not started by the budget "
          f"rule; ledger ${ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
