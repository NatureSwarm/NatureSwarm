#!/usr/bin/env python3
"""Robustness checks pre-registered in registrations/prereg_strong_checks.md.

Check A (a stronger coordinator): the coordinator of the span-of-control study (rescueenv/span.py, design hierarchy)
with one strong frontier model, in the simple and complex span worlds with 8, 32 and 128 drones (64 if the budget
allows), seeds 0-2, everything else as in the span study. The episodes run through the span runner's own code path
(scripts/nc_span_run.py: SpanEngine, engine_settings, episode); only the model and the output directory differ.

Check B (a second model for evolution): regime R1 of the evolution-across-regimes study (rescueenv/evo_regimes.py) with
Gemini 3.1 Flash-Lite: new evolutionary lines (line indices 2 and 3: their own stratified start, mutations and training
seeds under the registered seed rule), then the held-out test of the line winners and the named designs on the R1
held-out seeds. Episodes run through the evolution runner's code path (scripts/nc_evo_regimes_run.py: Runner,
evolve_line); only the model, the line indices and the output directory differ.

The registered runners stay byte-identical: this module imports them and points their output directory and spend
ledger at experiments/nc/strong_checks (module attributes set in main(), never at import).

Episodes: experiments/nc/strong_checks/span/rescue/<model>/<world>-<N>/<design>/s<seed>.json (check A; the layout of
experiments/nc/span) and experiments/nc/strong_checks/evo/{episodes,evolve}/<model>/R1/... (check B; the layout of
experiments/nc/evo_regimes). Spend ledger: experiments/nc/strong_checks/spend.jsonl (one row per calibration call,
per episode and per process).

  python3 scripts/nc_strong_checks_run.py calibrate          # check A: calls on stored coordinator prompts, no episode
  python3 scripts/nc_strong_checks_run.py project            # cost projection of both checks and the budget rule
  python3 scripts/nc_strong_checks_run.py span --sizes 8,32,128 [--designs hierarchy]
  python3 scripts/nc_strong_checks_run.py evolve --lines 2
  python3 scripts/nc_strong_checks_run.py heldout [--extra]  # --extra: also the Gemini 2.5 Flash-Lite R1 line-0 winner
  python3 scripts/nc_strong_checks_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import glob
import json
import os
import random
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_evo_regimes_run as ER  # noqa: E402
import nc_span_run as SR  # noqa: E402
from natureswarm.rescueenv import evo_regimes as E  # noqa: E402

OUT = ROOT / "experiments/nc/strong_checks"
A_OUT = OUT / "span"
B_OUT = OUT / "evo"
LEDGER = OUT / "spend.jsonl"

# Check A: the strong model (OpenRouter list price read from the live model list on 2026-11-03: US$ per 1M tokens,
# input and output; reasoning tokens are billed as output)
STRONG = "or/google/gemini-4-argon"
STRONG_PRICE = (2.0, 10.0)
STRONG_THINKING = None              # the span runner's rule (rescueenv/run.py thinking_for): the model's default
A_SIZES = [8, 32, 128]
A_OPTIONAL_SIZES = [64]
A_DESIGNS = ["hierarchy"]
A_OPTIONAL_DESIGNS = ["hierarchy2"]
COMPARE_MODELS = SR.MODELS          # the span study's three models

# Check B: the second model
SECOND = "gemini-3.1-flash-lite"
B_REGIME = "R1"
B_LINES = (2, 3)                    # new lines: own stratified start, mutations and training seeds (registered rule)
B_EXTRA = ("R1", 0)                 # the Gemini 2.5 Flash-Lite R1 line-0 winner (contact relay), optional

HARD_CAP = 40.0                     # both checks together, list price
CAP_A = 20.0
CAP_B = 20.0
B_SECOND_LINE_CEILING = 38.0        # the second line runs only if ledger total + 1.25 x its projection stays below
RESERVE_A = {8: 0.15, 16: 0.25, 32: 0.4, 64: 0.7, 128: 1.5}  # US$ held per check-A episode in flight (~1.3 x projection)
CALL_LOG = OUT / "span_calls.jsonl"
RESERVE_B = 0.75                                             # US$ held per check-B (64-drone) episode in flight


# ----------------------------------------------------------------------------- ledger
_lock = threading.Lock()


def ledger_rows() -> list:
    if not LEDGER.exists():
        return []
    return [json.loads(x) for x in LEDGER.read_text().splitlines() if x.strip()]


def ledger_total(check: str = None) -> float:
    """API spend (US$) of calls recorded in the ledger (calibration and episode rows), optionally of one check."""
    tot = 0.0
    for r in ledger_rows():
        if r.get("row") in ("episode", "check") and (check is None or r.get("check", _check_of(r)) == check):
            tot += float(r.get("api_usd", 0.0))
    return tot


def _check_of(r: dict) -> str:
    return "A" if str(r.get("model", "")).startswith("or/") else "B"


def ledger_write(row: dict):
    with _lock:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with open(LEDGER, "a") as fh:
            fh.write(json.dumps(dict(row, t=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))) + "\n")


def list_cost(model: str, prompt_tokens: float, output_tokens: float) -> float:
    """List price of calls (output tokens include reasoning tokens)."""
    if model == STRONG:
        p = STRONG_PRICE
    else:
        from natureswarm.llm import PRICES_PER_M
        p = PRICES_PER_M[model]
    return (prompt_tokens * p[0] + output_tokens * p[1]) / 1e6


def make_client(concurrency: int = 64, timeout_s: float = 600.0, use_cache: bool = True):
    from natureswarm.llm import LLMClient
    return LLMClient(max_concurrency=concurrency, timeout_s=timeout_s, max_retries=30,
                     cache_dir=".cache/llm" if use_cache else None, use_cache=use_cache)


# ----------------------------------------------------------------------------- check A: calibration (no episode)
CALIB_SOURCE = "experiments/nc/span/rescue/gemini-3.1-flash-lite/simple-{n}/hierarchy/s0.logs.jsonl"
CALIB_TICK = 10
CALIB_CELLS = ((8, 10), (32, 10), (128, 10), (128, 0))      # (drones, tick); tick 0 orders every drone


def coord_budget(prompt: str, floor: int = 2000, engine_budget: int = 700) -> tuple:
    """The span coordinator's reply budget for a prompt (rescueenv/span.py): the larger of the engine budget, 600,
    40 per idle drone and coord_floor + 40 per idle drone; and the idle drones it orders."""
    idle = [int(x) for x in re.findall(r"^DRONE (\d+): <option number>", prompt, flags=re.M)]
    return max(engine_budget, 600, 40 * len(idle), floor + 40 * len(idle)), idle


def calibration_prompts(cells=CALIB_CELLS) -> list:
    out = []
    for n, tick in cells:
        rows = [json.loads(x) for x in (ROOT / CALIB_SOURCE.format(n=n)).read_text().splitlines()]
        s = [r for r in rows if r.get("sample") and r["agent"] < 0 and r["tick"] == tick][0]
        out.append({"n": n, "tick": s["tick"], "system": s["system"], "prompt": s["prompt"]})
    return out


def calibrate(settings=(None, "low"), cells=CALIB_CELLS) -> list:
    """Check A, before registration: the strong model on stored coordinator prompts of the span study (simple world,
    seed 0, ticks 10 and 0; no episode, no cache), with the model's default reasoning and with low effort, to project
    tokens, cost and latency and to check that replies fit the span study's reply budget. Every call is in the ledger."""
    client = make_client(16, use_cache=False)
    res = []
    for c in calibration_prompts(cells):
        budget, idle = coord_budget(c["prompt"])
        for th in settings:
            t0 = time.time()
            r = client.generate(STRONG, c["prompt"], c["system"], temperature=0.7, seed=987654, max_output_tokens=budget,
                                thinking=th, tag="calibrate")
            orders = dict(re.findall(r"DRONE (\d+):\s*(\d+)", r.text or ""))
            row = {"row": "check", "check": "A", "stage": "calibration", "model": STRONG, "n": c["n"], "tick": c["tick"],
                   "thinking": th if th is not None else "default", "budget": budget, "idle": len(idle),
                   "prompt_tokens": r.prompt_tokens, "output_tokens": r.output_tokens,
                   "reasoning_tokens": r.thought_tokens, "finish": r.finish_reason, "latency_s": round(r.latency_s, 2),
                   "wall_s": round(time.time() - t0, 2), "orders_read": sum(1 for a in idle if str(a) in orders),
                   "api_usd": round(float(r.cost_usd), 6),
                   "list_usd": round(list_cost(STRONG, r.prompt_tokens, r.output_tokens + r.thought_tokens), 6),
                   "provider": r.provider}
            ledger_write(row)
            res.append(row)
            print(json.dumps(row), flush=True)
    return res


# ----------------------------------------------------------------------------- check A: jobs and projection
def a_jobs(sizes=None, designs=None, worlds=None, seeds=None) -> list:
    return [("rescue", w, n, d, STRONG, s) for d in (designs or A_DESIGNS) for w in (worlds or SR.RESCUE_WORLDS)
            for n in (sizes or A_SIZES) for s in (seeds or SR.SEEDS)]


def stored_span(world: str, n: int, design: str, seed: int, model: str):
    p = ROOT / "experiments/nc/span/rescue" / model.replace("/", "_") / f"{world}-{n}" / design / f"s{seed}.json"
    return json.loads(p.read_text()) if p.exists() else None


def a_projection(calib: list = None) -> dict:
    """Projected list-price cost of every check-A cell: per stored span episode of the same cell (the three models),
    the coordinators' calls and prompt tokens; the strong model's prompt tokens scale by its calibrated ratio to
    Gemini 3.1 Flash-Lite's count of the same prompts, and every call is charged the calibrated output tokens (visible
    and reasoning) of the nearest calibrated size ('mean'; 'high' = 1.5 x the largest calibrated output of that size,
    capped by the reply budget)."""
    calib = calib if calib is not None else [r for r in ledger_rows() if r.get("stage") == "calibration"]
    th = STRONG_THINKING if STRONG_THINKING is not None else "default"
    cal = [r for r in calib if r.get("thinking") == th]
    if not cal:
        raise SystemExit("no calibration rows for the chosen reasoning setting")
    ratio = []
    for r in cal:
        n = r["n"]
        rows = [json.loads(x) for x in (ROOT / CALIB_SOURCE.format(n=n)).read_text().splitlines() if x.strip()]
        rec = stored_span("simple", n, "hierarchy", 0, "gemini-3.1-flash-lite")
        tok = {(c[1], c[2]): c[3] for c in rec["calls"]}
        tick = r.get("tick", CALIB_TICK)
        if (tick, -1) in tok:
            ratio.append(r["prompt_tokens"] / tok[(tick, -1)])
    pr = sum(ratio) / len(ratio) if ratio else 1.0
    out_by_n = {}
    for r in cal:
        out_by_n.setdefault(r["n"], []).append(r["output_tokens"] + r["reasoning_tokens"])
    sizes_cal = sorted(out_by_n)
    proj = {}
    for d in A_DESIGNS + A_OPTIONAL_DESIGNS:
        for w in SR.RESCUE_WORLDS:
            for n in A_SIZES + A_OPTIONAL_SIZES:
                near = min(sizes_cal, key=lambda x: abs(x - n) / max(x, n))
                o_mean = sum(out_by_n[near]) / len(out_by_n[near]) * (n / near) ** 0.5
                o_high = 1.5 * max(out_by_n[near]) * (n / near) ** 0.5
                for s in SR.SEEDS:
                    recs = [stored_span(w, n, d, s, m) for m in COMPARE_MODELS]
                    recs = [x for x in recs if x]
                    calls = sum(len(x["calls"]) for x in recs) / len(recs)
                    pin = sum(sum(c[3] for c in x["calls"]) for x in recs) / len(recs) * pr
                    budget = max(c[8] for x in recs for c in x["calls"])
                    proj[(d, w, n, s)] = {"calls": calls, "prompt_tokens": pin,
                                          "mean": list_cost(STRONG, pin, calls * min(o_mean, budget)),
                                          "high": list_cost(STRONG, pin, calls * min(o_high, budget))}
    return {"prompt_ratio": pr, "cells": proj}


def a_plan(proj: dict) -> list:
    """Projected check-A spend by step of the registered budget rule (registrations/prereg_strong_checks.md):
    step 0 core (coordinator, 8/32/128 drones) + 64 drones + the two-level coordinator at 8/32/128; step 1 core + 64;
    step 2 core; step 3 core with the 128-drone cells on seeds 0-1; step 4 core with 32 drones dropped."""
    cells = proj["cells"]
    calib = ledger_total("A")

    def tot(keys, kind):
        return sum(cells[k][kind] for k in keys)

    core = [("hierarchy", w, n, s) for w in SR.RESCUE_WORLDS for n in A_SIZES for s in SR.SEEDS]
    opt64 = [("hierarchy", w, 64, s) for w in SR.RESCUE_WORLDS for s in SR.SEEDS]
    two = [("hierarchy2", w, n, s) for w in SR.RESCUE_WORLDS for n in A_SIZES for s in SR.SEEDS]
    steps = [core + opt64 + two, core + opt64, core,
             [k for k in core if not (k[2] == 128 and k[3] == 2)],
             [k for k in core if k[2] != 32 and not (k[2] == 128 and k[3] == 2)]]
    return [{"step": i, "episodes": len(ks), "mean": calib + tot(ks, "mean"), "high": calib + tot(ks, "high")}
            for i, ks in enumerate(steps)]


def a_step_jobs(step: int) -> list:
    sizes = {0: A_SIZES + A_OPTIONAL_SIZES, 1: A_SIZES + A_OPTIONAL_SIZES}.get(step, A_SIZES)
    js = a_jobs(sizes=sizes)
    if step == 0:
        js += a_jobs(designs=A_OPTIONAL_DESIGNS)
    if step >= 3:
        js = [j for j in js if not (j[2] == 128 and j[5] == 2)]
    if step >= 4:
        js = [j for j in js if j[2] != 32]
    return js


# ----------------------------------------------------------------------------- check A: running
class CallLog:
    """Client wrapper that appends one row per call (prompt, visible output and reasoning tokens, finish reason,
    latency, cache hit, cost, reply budget) to a JSONL file; the span runner's per-episode rows count visible and
    reasoning tokens together. It changes nothing about the call."""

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


def a_path(job) -> Path:
    env, w, n, d, m, s = job
    return A_OUT / env / m.replace("/", "_") / f"{w}-{n}" / d / f"s{s}.json"


def run_span(jobs: list, client, cap: float = CAP_A, parallel: int = 24, proc: str = "span"):
    """Run check-A episodes through scripts/nc_span_run.py's episode() (its OUT pointed at A_OUT by main()); stop
    starting episodes when the check's ledger spend plus the reserve of the episodes in flight would exceed `cap`."""
    assert SR.OUT == A_OUT, "SR.OUT must point at the check-A directory"
    state = {"spent": ledger_total("A"), "reserved": 0.0, "ran": 0}
    lk = threading.Lock()

    def one(j):
        if SR.done(j):
            return json.loads(SR.path(j).read_text())
        hold = RESERVE_A.get(j[2], 3.0) * (2.0 if j[3] == "hierarchy2" else 1.0)
        with lk:
            if state["spent"] + state["reserved"] + hold > cap:
                raise ER.SpendCap(f"check-A cap ${cap:.2f}: ${state['spent']:.3f} spent, ${state['reserved']:.2f} held")
            state["reserved"] += hold
        try:
            rec = SR.episode(j, client)
        finally:
            with lk:
                state["reserved"] -= hold
        api = (rec.get("api") or {}).get("cost_usd", 0.0)
        C = rec.get("calls") or []
        lst = list_cost(STRONG if j[4] == STRONG else j[4], sum(c[3] for c in C), sum(c[4] for c in C))
        with lk:
            state["spent"] += api
            state["ran"] += 1
        ledger_write({"row": "episode", "check": "A", "proc": proc, "model": j[4], "world": j[1], "n": j[2],
                      "design": j[3], "seed": j[5], "api_usd": round(api, 6), "list_usd": round(lst, 6),
                      "calls": len(C), "prompt_tokens": sum(c[3] for c in C), "output_tokens": sum(c[4] for c in C),
                      "truncated": sum(1 for c in C if c[5] in ("MAX_TOKENS", "length")),
                      "wall_s": rec.get("wall_s"), "score": rec["result"]["score"]})
        print(f"[A] {j[1]}-{j[2]} {j[3]} s{j[5]} score={rec['result']['score']:.3f} calls={len(C)} api=${api:.3f} "
              f"list=${lst:.3f} wall={rec.get('wall_s')}s check-A total=${state['spent']:.3f}", flush=True)
        return rec

    jobs = sorted(jobs, key=lambda j: (-j[2], j[3], j[1], j[5]))           # the largest teams first
    fails = 0
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {ex.submit(one, j): j for j in jobs}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as e:  # noqa: BLE001 - report and continue
                fails += 1
                print("FAILED", futs[f], type(e).__name__, str(e)[:300], flush=True)
                if not isinstance(e, ER.SpendCap):
                    traceback.print_exc()
    snap = client.stats.snapshot()["total"] if client is not None else {}
    ledger_write({"row": "process", "check": "A", "proc": proc, "model": STRONG, "episodes_run": state["ran"],
                  "failed": fails, "client_api_usd": round(float(snap.get("api_cost_usd", 0.0)), 6),
                  "client_calls": snap.get("calls", 0), "client_cache_hits": snap.get("cache_hits", 0),
                  "client_prompt_tokens": snap.get("prompt_tokens", 0),
                  "client_output_tokens": snap.get("output_tokens", 0),
                  "client_reasoning_tokens": snap.get("thought_tokens", 0)})
    return state, fails


# ----------------------------------------------------------------------------- check B: projection
def b_costs() -> dict:
    """List-price cost per R1 episode with Gemini 3.1 Flash-Lite: measured in the span study's 64-drone simple world
    (= R1) for the coordinator, the two-level coordinator, solitary, bee, threshold2 and Mosaic; the wolf and Mosaic with
    contact relay from their Gemini 2.5 Flash-Lite R1 cost (evolution study) times the two models' cost ratio on the
    four self-deciding named designs."""
    def mean_cost(model, design):
        fs = glob.glob(str(ROOT / f"experiments/nc/span/rescue/{model}/simple-64/{design}/s*.json"))
        cs = [json.loads(Path(f).read_text())["llm"]["cost_usd"] for f in fs if not f.endswith(".jsonl")]
        return sum(cs) / len(cs)
    names = {"coordinator": "hierarchy", "two-level": "hierarchy2", "solitary": "solitary", "bee": "bee",
             "threshold2": "threshold2-v2", "mosaic": "roost-v1"}
    c31 = {k: mean_cost(SECOND, v) for k, v in names.items()}
    c25 = {k: mean_cost("gemini-2.5-flash-lite", v) for k, v in names.items()}
    ratio = sum(c31[k] / c25[k] for k in ("solitary", "bee", "threshold2", "mosaic")) / 4
    fam = {}
    for f in glob.glob(str(ROOT / "experiments/nc/evo_regimes/episodes/gemini-2.5-flash-lite/R1/*/s*.json")):
        if f.endswith(".jsonl"):
            continue
        r = json.loads(Path(f).read_text())
        k = "mosaic-contact" if r["family"] == "mosaic" and r["genome"]["mos_relay"] == "contact" else r["family"]
        fam.setdefault(k, []).append(r["llm"]["cost_usd"])
    c31["wolf"] = sum(fam["wolf"]) / len(fam["wolf"]) * ratio
    c31["mosaic-contact"] = sum(fam["mosaic-contact"]) / len(fam["mosaic-contact"]) * ratio
    return {"cost": c31, "ratio": ratio}


def b_plan(spent_a_projected: float = 0.0) -> list:
    """Projected check-B spend by step of the registered budget rule. Evolution per line: 'mean' = the Gemini 2.5
    Flash-Lite R1 lines' episodes per line (34.5 of 50 evaluations; genomes with equal expressed genes share an
    episode) at the mean cost of the seven named designs; 'high' = 50 evaluations at the cost of Mosaic with contact
    relay or the mean, whichever is higher, plus 10 at the named Mosaic. Held-out: 5 seeds x (7 named designs + one
    winner per line at the cost of Mosaic with contact relay) + the extra design. Steps: 0 two lines + extra;
    1 two lines; 2 one line + extra; 3 one line; 4 one line, held-out without solitary, bee, wolf and the two-level
    coordinator; 5 as 4 with 4 held-out seeds."""
    c = b_costs()["cost"]
    named = ["coordinator", "two-level", "solitary", "bee", "threshold2", "wolf", "mosaic"]
    mean_named = sum(c[k] for k in named) / len(named)
    line_mean = 34.5 * mean_named
    line_high = 40 * max(c["mosaic-contact"], mean_named) + 10 * c["mosaic"]
    win = c["mosaic-contact"]
    rows = []
    for step in range(6):
        lines = 2 if step <= 1 else 1
        extra = step in (0, 2)
        ds = named if step <= 3 else ["coordinator", "threshold2", "mosaic"]
        seeds = 4 if step >= 5 else 5
        held = seeds * (sum(c[k] for k in ds) + lines * win + (win if extra else 0.0))
        rows.append({"step": step, "lines": lines, "extra": extra, "heldout_designs": len(ds) + lines + int(extra),
                     "seeds": seeds, "evolution_mean": lines * line_mean, "evolution_high": lines * line_high,
                     "heldout": held, "total_mean": lines * line_mean + held, "total_high": lines * line_high + held})
    return rows


def b_heldout_step(total_spent: float) -> int:
    """Budget rule, held-out stage of check B (after line 2 has finished; check A's unspent allocation is then
    available): the first of steps 3, 4 and 5 whose held-out projection times 1.25 fits in HARD_CAP minus the ledger
    total; None if none fits."""
    for row in b_plan():
        if row["step"] >= 3 and total_spent + 1.25 * row["heldout"] <= HARD_CAP:
            return row["step"]
    return None


def b_optional(total_spent: float, line2_evolution_usd: float, winner_episode_usd: float) -> dict:
    """Budget rule, optional additions of check B (after check A and check B's core have finished), in this order:
    (i) line 3 and the held-out test of its winner, projected as line 2's measured evolution spend plus five episodes
    at the line-2 winner's measured held-out cost per episode; (ii) the Gemini 2.5 Flash-Lite R1 line-0 winner on the
    five held-out seeds at the projected cost of Mosaic with contact relay. Each runs only if the ledger total plus
    1.25 times its projection (after the additions before it) is at most B_SECOND_LINE_CEILING."""
    line3 = line2_evolution_usd + 5 * winner_episode_usd
    extra = 5 * b_costs()["cost"]["mosaic-contact"]
    run3 = total_spent + 1.25 * line3 <= B_SECOND_LINE_CEILING
    after = total_spent + (line3 if run3 else 0.0)
    return {"line3": run3, "line3_projection": line3, "extra": after + 1.25 * extra <= B_SECOND_LINE_CEILING,
            "extra_projection": extra}


# ----------------------------------------------------------------------------- check B: running
def bind_b():
    """Point the evolution runner's ledger at this study's ledger and raise its in-flight reserve for the dearer model."""
    ER.LEDGER = LEDGER
    ER.RESERVE = dict(ER.RESERVE, R1=RESERVE_B)


def b_runner(client, cap_b: float, parallel: int, proc: str):
    """ER.Runner for Gemini 3.1 Flash-Lite in B_OUT. Its cap counts the whole ledger, so it is set to the ledger total
    now plus what check B may still spend."""
    bind_b()
    left = cap_b - ledger_total("B")
    return ER.Runner(SECOND, client, ER.ledger_total() + max(0.0, left), parallel, proc, out=B_OUT)


def b_winners(lines=B_LINES, out: Path = None) -> dict:
    """{line: genome} of the best genome of the final (fifth) generation of each finished check-B line."""
    res = {}
    for ln in lines:
        hp = ER.history_path(SECOND, B_REGIME, ln, out or B_OUT)
        if hp.exists():
            h = json.loads(hp.read_text())
            if len(h) == E.GENERATIONS:
                res[ln] = h[-1]["population"][0]["genome"]
    return res


def b_heldout_designs(extra: bool = False, reduced: bool = False, out: Path = None) -> dict:
    """{key: genome}: the named designs (or, under budget step 4, the coordinator, threshold2 and Mosaic), every
    finished check-B line's winner and, with extra, the Gemini 2.5 Flash-Lite R1 line-0 winner."""
    keep = ["coordinator", "threshold2", "mosaic"] if reduced else list(E.NAMED)
    ds = {E.key(E.NAMED[n]): E.NAMED[n] for n in keep}
    for g in b_winners(out=out).values():
        ds.setdefault(E.key(g), g)
    if extra:
        g = ER.winners(ER.MODEL)[B_EXTRA]
        ds.setdefault(E.key(g), g)
    return ds


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "project", "span", "evolve", "heldout", "status"])
    ap.add_argument("--sizes", default="")
    ap.add_argument("--designs", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--step", type=int, default=None, help="check-A budget-rule step (span)")
    ap.add_argument("--lines", default="2")
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--reduced", action="store_true")
    ap.add_argument("--r1-seeds", type=int, default=len(E.HELDOUT_SEEDS["R1"]))
    ap.add_argument("--parallel", type=int, default=24)
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument("--cap", type=float, default=None, help="cap of this check (US$; default CAP_A or CAP_B)")
    a = ap.parse_args()
    if a.cmd == "calibrate":
        calibrate()
        return
    if a.cmd == "project":
        pa = a_projection()
        print(f"check A: strong/3.1 Flash-Lite prompt-token ratio {pa['prompt_ratio']:.3f}")
        for k, v in sorted(pa["cells"].items()):
            print("  A", k, {x: round(y, 3) for x, y in v.items()})
        for row in a_plan(pa):
            print("A plan", json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}))
        bc = b_costs()
        print("check B: Gemini 3.1 / 2.5 Flash-Lite cost ratio", round(bc["ratio"], 3),
              {k: round(v, 4) for k, v in bc["cost"].items()})
        for row in b_plan():
            print("B plan", json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}))
        print(f"ledger: A ${ledger_total('A'):.3f}, B ${ledger_total('B'):.3f}, total ${ledger_total():.3f}")
        return
    if a.cmd == "status":
        print(f"ledger: A ${ledger_total('A'):.3f}, B ${ledger_total('B'):.3f}, total ${ledger_total():.3f}")
        for ln in B_LINES:
            hp = ER.history_path(SECOND, B_REGIME, ln, B_OUT)
            if hp.exists():
                h = json.loads(hp.read_text())
                print(f"B line {ln}: {len(h)} generations; best {h[-1]['population'][0]['key']}")
        return
    if a.cmd == "span":
        SR.OUT = A_OUT
        if a.step is not None:
            js = a_step_jobs(a.step)
        else:
            js = a_jobs(sizes=[int(x) for x in a.sizes.split(",")] if a.sizes else None,
                        designs=a.designs.split(",") if a.designs else None,
                        seeds=[int(x) for x in a.seeds.split(",")] if a.seeds else None)
        cap = min(a.cap if a.cap is not None else CAP_A, HARD_CAP - ledger_total("B"))
        client = CallLog(make_client(a.concurrency), CALL_LOG)
        print(f"check A: {len(js)} episodes ({sum(1 for j in js if not SR.done(j))} to run); cap ${cap:.2f}", flush=True)
        state, fails = run_span(js, client, cap, a.parallel, proc=f"span-{os.getpid()}")
        print(f"check A done: {state['ran']} run, {fails} failed; ledger A ${ledger_total('A'):.3f}", flush=True)
        return
    cap_b = min(a.cap if a.cap is not None else CAP_B, HARD_CAP - ledger_total("A"))
    client = ER.make_client(a.concurrency)
    run = b_runner(client, cap_b, a.parallel, f"{a.cmd}-{SECOND}-{os.getpid()}")
    try:
        if a.cmd == "evolve":
            lines = [int(x) for x in a.lines.split(",")]
            assert all(ln in B_LINES for ln in lines)
            with ThreadPoolExecutor(max_workers=len(lines)) as ex:
                futs = {ex.submit(ER.evolve_line, run, B_REGIME, ln): ln for ln in lines}
                for f, ln in futs.items():
                    try:
                        f.result()
                    except Exception as e:  # noqa: BLE001
                        print("LINE FAILED", ln, type(e).__name__, str(e)[:300], flush=True)
                        traceback.print_exc()
        elif a.cmd == "heldout":
            ds = b_heldout_designs(extra=a.extra, reduced=a.reduced)
            seeds = E.HELDOUT_SEEDS[B_REGIME][: a.r1_seeds]
            jobs = [(g, s) for g in ds.values() for s in seeds]
            random.Random(0).shuffle(jobs)
            print(f"held-out: {len(ds)} designs ({', '.join(sorted(ds))}); {len(jobs)} episodes", flush=True)
            futs = [run.submit(B_REGIME, g, s, "heldout") for g, s in jobs]
            fails = 0
            for f in futs:
                try:
                    f.result()
                except Exception as e:  # noqa: BLE001
                    fails += 1
                    print("FAILED", type(e).__name__, str(e)[:300], flush=True)
            print(f"held-out done; failures {fails}", flush=True)
    finally:
        run.close()
        print(f"process spend ${run.spent:.3f}; ledger A ${ledger_total('A'):.3f}, B ${ledger_total('B'):.3f}",
              flush=True)


if __name__ == "__main__":
    main()
