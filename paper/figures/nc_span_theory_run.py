#!/usr/bin/env python3
"""Out-of-sample test of the span-of-control law T1 with a coordinator model the paper has never run in the span
worlds (registrations/prereg_span_theory.md).

T1: D(N) = D_8 - beta * log2(N / 8), where D(N) is the raw-report coordinator's fraction rescued minus the best
decentralized design at matched team size and world (for a model without its own decentralized runs, check A's
comparator: per cell the highest of bee, Mosaic and threshold2, each averaged over the three cheap models), the mean of
the two worlds' means over seeds 0-2 (the breakpoint table's D(N), scripts/nc_planner_tool.py bp_stat). The law
predicts the breakpoint N* = 8 * 2^(D_8 / beta).

Calibration stage: the new model's raw-report coordinator with 8, 16 and 32 drones in both span worlds, seeds 0-2.
From these runs alone the law's D_8 and beta are fitted and D(64), D(128) and N* are predicted with intervals fixed in
advance (the slope uncertainty beyond 32 drones, tau, measured on the four stored models' own 8-to-32 back-tests; the
calibration sampling error by cluster bootstrap). The predictions are written to experiments/nc/span_theory/
predictions.json and into an amendment of the pre-registration, committed and pushed, before any larger-team episode.
Test stage: 64 and 128 drones (the runner refuses to start it unless predictions.json is committed, unchanged and
pushed).

The episodes run through the span runner's own code path (scripts/nc_span_run.py: episode(), SpanEngine,
engine_settings; rescueenv/span.py design hierarchy), which is imported and not edited; only the model and the output
directory differ (SR.OUT is pointed at experiments/nc/span_theory/span in main() only, never at import).

Ledger: experiments/nc/span_theory/spend.jsonl (probe calls, episodes, per-process cumulative client spend). Hard cap
US$30 of live API spend for this test.

  python3 scripts/nc_span_theory_run.py probe --models or/google/gemini-3.6-flash,...   # stored prompts, no episode
  python3 scripts/nc_span_theory_run.py project
  python3 scripts/nc_span_theory_run.py calibrate [--sizes 8,16]
  python3 scripts/nc_span_theory_run.py predict [--boot 10000] [--write]
  python3 scripts/nc_span_theory_run.py test
  python3 scripts/nc_span_theory_run.py evaluate
  python3 scripts/nc_span_theory_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import json
import math
import os
import re
import subprocess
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

import nc_span_run as SR  # noqa: E402

OUT = ROOT / "experiments/nc/span_theory"
SPAN_OUT = OUT / "span"
LEDGER = OUT / "spend.jsonl"
CALL_LOG = OUT / "span_calls.jsonl"
PREDICTIONS = OUT / "predictions.json"
PREREG = ROOT / "paper_nc/notes/prereg_span_theory.md"
BRANCH = "claude/magical-franklin-qeyo7j"

# The new coordinator model (chosen before registration; prereg section 2). OpenRouter list prices read from the live
# model list on 2026-11-04 (US$ per 1M tokens, input and output; reasoning tokens billed as output).
MODEL = "or/google/gemini-3.6-flash"
CANDIDATES = {
    "or/google/gemini-3.6-flash": (0.75, 3.75),
    "or/moonshotai/kimi-k2.5": (0.50, 2.50),
    "or/z-ai/glm-4.7": (0.60, 2.20),
    "or/mistralai/mistral-medium-3.1": (0.40, 2.00),
    "or/deepseek/deepseek-v4-pro": (1.60, 3.20),
}
ARGON = "or/google/gemini-4-argon"
CHEAP = ("gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b")
DESIGN = "hierarchy"                      # the raw-report coordinator of the span study
WORLDS = ("simple", "complex")
SEEDS = (0, 1, 2)
CAL_SIZES = (8, 16, 32)
TEST_SIZES = (64, 128)
HARD_CAP = 30.0
SAFETY = 1.25                             # budget-rule factor on projections
RESERVE = {8: 0.10, 16: 0.20, 32: 0.40, 64: 0.80, 128: 1.60}   # US$ held per episode in flight
BOOT = 10000
Z95 = 1.959963984540054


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
    (every episode and every failed attempt of that process, cached calls free)."""
    tot, procs = 0.0, {}
    for r in ledger_rows(path):
        if r.get("row") == "probe":
            tot += float(r.get("api_usd", 0.0))
        elif r.get("row") in ("progress", "process"):
            procs[r["proc"]] = max(procs.get(r["proc"], 0.0), float(r.get("client_api_usd", 0.0)))
    return tot + sum(procs.values())


def price(model: str) -> tuple:
    if model in CANDIDATES:
        return CANDIDATES[model]
    if model == ARGON:
        return (2.0, 10.0)
    from natureswarm.llm import PRICES_PER_M
    return PRICES_PER_M[model]


def list_cost(model: str, prompt_tokens: float, output_tokens: float) -> float:
    p = price(model)
    return (prompt_tokens * p[0] + output_tokens * p[1]) / 1e6


def make_client(concurrency: int = 64, timeout_s: float = 600.0, use_cache: bool = True):
    from natureswarm.llm import LLMClient
    return LLMClient(max_concurrency=concurrency, timeout_s=timeout_s, max_retries=30,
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
PROBE_SOURCE = "experiments/nc/span/rescue/gemini-3.1-flash-lite/simple-{n}/hierarchy/s0.logs.jsonl"
PROBE_CELLS = ((8, 10), (32, 10), (128, 0))       # (drones, tick); tick 0 orders every drone (reply-budget check)


def coord_budget(prompt: str, floor: int = 2000, engine_budget: int = 700) -> tuple:
    """The span coordinator's reply budget for a prompt (rescueenv/span.py with coord_floor 2000, span amendment A1) and
    the idle drones it orders."""
    idle = [int(x) for x in re.findall(r"^DRONE (\d+): <option number>", prompt, flags=re.M)]
    return max(engine_budget, 600, 40 * len(idle), floor + 40 * len(idle)), idle


def probe_prompts(cells=PROBE_CELLS) -> list:
    out = []
    for n, tick in cells:
        rows = [json.loads(x) for x in (ROOT / PROBE_SOURCE.format(n=n)).read_text().splitlines() if x.strip()]
        s = [r for r in rows if r.get("sample") and r["agent"] < 0 and r["tick"] == tick][0]
        out.append({"n": n, "tick": s["tick"], "system": s["system"], "prompt": s["prompt"]})
    return out


def probe(models: list, cells=PROBE_CELLS) -> list:
    """Candidate models on stored coordinator prompts of the span study (simple world, seed 0; no episode, no call
    cache): format (an order line for every idle drone), tokens, reasoning, latency and cost. Orders are not scored.
    Every call goes into the ledger."""
    client = make_client(8, use_cache=False)
    res = []
    for m in models:
        for c in probe_prompts(cells):
            budget, idle = coord_budget(c["prompt"])
            t0 = time.time()
            try:
                r = client.generate(m, c["prompt"], c["system"], temperature=0.7, seed=424242,
                                    max_output_tokens=budget, thinking=None, tag="probe")
                err = ""
            except Exception as e:  # noqa: BLE001 - record and continue
                r, err = None, f"{type(e).__name__}: {str(e)[:200]}"
            orders = dict(re.findall(r"DRONE (\d+):\s*(\d+)", (r.text if r else "") or ""))
            row = {"row": "probe", "model": m, "n": c["n"], "tick": c["tick"], "budget": budget, "idle": len(idle),
                   "prompt_tokens": r.prompt_tokens if r else 0, "output_tokens": r.output_tokens if r else 0,
                   "reasoning_tokens": r.thought_tokens if r else 0, "finish": r.finish_reason if r else "",
                   "latency_s": round(r.latency_s, 2) if r else None, "wall_s": round(time.time() - t0, 2),
                   "orders_read": sum(1 for a in idle if str(a) in orders), "error": err,
                   "api_usd": round(float(r.cost_usd), 6) if r else 0.0, "provider": r.provider if r else ""}
            ledger_write(row)
            res.append(row)
            print(json.dumps(row), flush=True)
    return res


# ----------------------------------------------------------------------------- jobs, budget rule
def jobs(sizes=None, worlds=None, seeds=None, model: str = None) -> list:
    return [("rescue", w, n, DESIGN, model or MODEL, s) for w in (worlds or WORLDS) for n in (sizes or CAL_SIZES)
            for s in (seeds or SEEDS)]


def ep_path(job) -> Path:
    env, w, n, d, m, s = job
    return SPAN_OUT / env / m.replace("/", "_") / f"{w}-{n}" / d / f"s{s}.json"


def stored_cost_ratio(n: int, ref: int) -> float:
    """Mean list price per stored Argon coordinator episode at n drones over that at ref drones (check A), the scaling
    of a coordinator episode's cost with team size; 16 drones by log-linear interpolation between 8 and 32."""
    def mean_cost(k):
        fs = list((ROOT / "experiments/nc/strong_checks/span/rescue/or_google_gemini-4-argon").glob(
            f"*-{k}/{DESIGN}/s*.json"))
        vals = []
        for f in fs:
            C = json.loads(f.read_text())["calls"]
            vals.append(list_cost(ARGON, sum(c[3] for c in C), sum(c[4] for c in C)))
        return float(np.mean(vals)) if vals else float("nan")
    cost = {k: mean_cost(k) for k in (8, 32, 64, 128)}
    cost[16] = math.exp(0.5 * (math.log(cost[8]) + math.log(cost[32])))
    return cost[n] / cost[ref]


def measured_costs(model: str = None) -> dict:
    """{N: mean live API spend per episode of the new model} from the ledger's episode rows."""
    by = {}
    for r in ledger_rows():
        if r.get("row") == "episode" and r.get("model") == (model or MODEL):
            by.setdefault(int(r["n"]), []).append(float(r["api_usd"]))
    return {n: float(np.mean(v)) for n, v in by.items()}


def projection(costs: dict = None) -> dict:
    """Projected live API spend (US$) of each cell size per episode: measured where run; otherwise the largest measured
    size's cost scaled by the stored Argon coordinator's cost ratio."""
    costs = measured_costs() if costs is None else costs
    if not costs:
        raise SystemExit("no measured episode cost yet")
    ref = max(costs)
    return {n: costs.get(n, costs[ref] * stored_cost_ratio(n, ref)) for n in CAL_SIZES + TEST_SIZES}


def budget_step(spent: float, per_ep: dict, stage: str) -> int:
    """Registered budget rule (prereg section 6). Before the 32-drone calibration cells (stage 'cal32') and before the
    test stage ('test'), with S = ledger total and per-episode projections:
    step 0: everything (32-drone calibration; test with 64 and 128 drones in both worlds) if
            S + 1.25 x (remaining cells) <= 30;
    step 1: drop the 32-drone calibration cells (both worlds), if that fits;
    step 2: also drop the complex world from the test stage (simple world, 64 and 128 drones), if that fits;
    step 3: simple world, 128 drones only; None if nothing fits."""
    def cost(cells):
        return sum(per_ep[n] * len(SEEDS) for _, n in cells)
    test_both = [(w, n) for w in WORLDS for n in TEST_SIZES]
    cal32 = [(w, 32) for w in WORLDS] if stage == "cal32" else []
    options = [cal32 + test_both, test_both, [("simple", n) for n in TEST_SIZES], [("simple", 128)]]
    for step, cells in enumerate(options):
        if stage == "test" and step == 1:
            continue                         # the 32-drone cells are already run or dropped at the test stage
        if spent + SAFETY * cost(cells) <= HARD_CAP:
            return step
    return None


def step_jobs(step: int, stage: str) -> list:
    if stage == "cal32":
        return jobs(sizes=[32]) if step == 0 else []
    worlds = WORLDS if step in (0, 1) else ("simple",)
    sizes = TEST_SIZES if step in (0, 1, 2) else (128,)
    return jobs(sizes=sizes, worlds=worlds)


# ----------------------------------------------------------------------------- running
def run_episodes(js: list, client, proc: str, parallel: int = 12, cap: float = HARD_CAP) -> tuple:
    """Run episodes through scripts/nc_span_run.py episode() (SR.OUT pointed at SPAN_OUT by main()). Stop starting
    episodes when the ledger total before this process plus this process's live client spend plus the reserve of the
    episodes in flight would exceed the cap. Writes an episode row and a cumulative 'progress' row after every episode
    and a 'process' row at the end."""
    assert SR.OUT == SPAN_OUT, "SR.OUT must point at the span-theory directory"
    base = ledger_total()
    state = {"reserved": 0.0, "ran": 0}
    lk = threading.Lock()

    def live():
        snap = client.stats.snapshot()["total"] if client is not None else {}
        return float(snap.get("api_cost_usd", 0.0))

    def one(j):
        if SR.done(j):
            return json.loads(SR.path(j).read_text())
        hold = RESERVE.get(j[2], 2.0)
        with lk:
            if base + live() + state["reserved"] + hold > cap:
                raise RuntimeError(f"spend cap ${cap:.2f}: ${base + live():.3f} spent, ${state['reserved']:.2f} held")
            state["reserved"] += hold
        try:
            rec = SR.episode(j, client)
        finally:
            with lk:
                state["reserved"] -= hold
        api = (rec.get("api") or {}).get("cost_usd", 0.0)
        C = rec.get("calls") or []
        lst = list_cost(j[4], sum(c[3] for c in C), sum(c[4] for c in C))
        with lk:
            state["ran"] += 1
        ledger_write({"row": "episode", "proc": proc, "model": j[4], "world": j[1], "n": j[2], "design": j[3],
                      "seed": j[5], "api_usd": round(api, 6), "list_usd": round(lst, 6), "calls": len(C),
                      "prompt_tokens": sum(c[3] for c in C), "output_tokens": sum(c[4] for c in C),
                      "truncated": sum(1 for c in C if c[5] in ("MAX_TOKENS", "length")),
                      "wall_s": rec.get("wall_s"), "score": rec["result"]["score"]})
        ledger_write({"row": "progress", "proc": proc, "client_api_usd": round(live(), 6)})
        print(f"[{proc}] {j[1]}-{j[2]} s{j[5]} score={rec['result']['score']:.3f} calls={len(C)} api=${api:.3f} "
              f"list=${lst:.3f} wall={rec.get('wall_s')}s total=${base + live():.3f}", flush=True)
        return rec

    js = sorted(set(js), key=lambda j: (-j[2], j[1], j[5]))                # each episode once; the largest teams first
    fails = 0
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {ex.submit(one, j): j for j in js}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as e:  # noqa: BLE001 - report and continue
                fails += 1
                print("FAILED", futs[f], type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
    snap = client.stats.snapshot()["total"] if client is not None else {}
    ledger_write({"row": "process", "proc": proc, "model": MODEL, "episodes_run": state["ran"], "failed": fails,
                  "client_api_usd": round(float(snap.get("api_cost_usd", 0.0)), 6),
                  "client_calls": snap.get("calls", 0), "client_cache_hits": snap.get("cache_hits", 0),
                  "client_prompt_tokens": snap.get("prompt_tokens", 0),
                  "client_output_tokens": snap.get("output_tokens", 0),
                  "client_reasoning_tokens": snap.get("thought_tokens", 0)})
    return state, fails


# ----------------------------------------------------------------------------- the registered law and its predictions
def x_of(n) -> float:
    return math.log2(float(n) / 8.0)


def law_fit(ns: list, D: list, cal=CAL_SIZES) -> tuple:
    """(D_8, beta): least squares of D on log2(N / 8) over the calibration sizes present (beta = minus the slope)."""
    pts = [(x_of(n), d) for n, d in zip(ns, D) if n in cal and np.isfinite(d)]
    if len(pts) < 2:
        return float("nan"), float("nan")
    x, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    b1, b0 = np.polyfit(x, y, 1)
    return float(b0), float(-b1)


def law_pred(D8: float, beta: float, n) -> float:
    return D8 - beta * x_of(n)


def law_nstar(D8: float, beta: float) -> tuple:
    """(N*, kind): kind 'in' (N* = 8 * 2^(D_8/beta) > 8), 'below' (D_8 <= 0: behind from 8 drones on) or 'never'
    (D_8 > 0 and beta <= 0)."""
    if not (np.isfinite(D8) and np.isfinite(beta)):
        return float("nan"), "na"
    if D8 <= 0:
        return 8.0, "below"
    if beta <= 0:
        return float("inf"), "never"
    return 8.0 * 2 ** (D8 / beta), "in"


def load_all(with_new: bool = True):
    """The breakpoint analysis's frames (scripts/nc_planner_tool.py load) plus this test's episodes."""
    import nc_planner_tool as P
    from natureswarm import llm
    llm.PRICES_PER_M.setdefault(MODEL, price(MODEL))      # the loader's list-price column needs it (amendment R2)
    src = P.SOURCES + ((("theory", SPAN_OUT),) if with_new and SPAN_OUT.exists() else ())
    return P.load(src)


def curve(al, model: str, worlds=WORLDS) -> dict:
    """{(world, N, seed): (coordinator, comparator)}: the breakpoint table's comparator rule (same-model best for the
    cheap models, check A's cheap-best for every other model)."""
    import nc_planner_tool as P
    comp = "best" if model in CHEAP else "cheap-best"
    return P.curves(al, DESIGN, model, comp, worlds)


def d_by_size(cur: dict, seeds_by_world: dict = None) -> tuple:
    import nc_planner_tool as P
    seeds = seeds_by_world or {w: sorted({s for ww, _, s in cur if ww == w}) for w in sorted({k[0] for k in cur})}
    return P.bp_stat(cur, seeds)


def backtest(al, models=CHEAP + (ARGON,), worlds=WORLDS) -> dict:
    """The law fitted on each stored model's sizes up to 32 drones and its errors (observed minus predicted) at 64 and
    128; tau: the slope uncertainty beyond 32 drones, sqrt(mean(e^2 / (log2(N/32))^2)) over the models and sizes."""
    rows, z = {}, []
    for m in models:
        cur = curve(al, m, worlds)
        if not cur:
            continue
        ns, D = d_by_size(cur)
        D8, beta = law_fit(ns, D)
        obs = dict(zip(ns, D))
        err = {n: obs[n] - law_pred(D8, beta, n) for n in TEST_SIZES if n in obs}
        rows[m] = {"sizes": ns, "D": D, "D8": D8, "beta": beta, "pred": {n: law_pred(D8, beta, n) for n in TEST_SIZES},
                   "obs": {n: obs.get(n) for n in TEST_SIZES}, "err": err,
                   "cal_sizes": [n for n in ns if n in CAL_SIZES]}
        z += [e / (x_of(n) - x_of(32)) for n, e in err.items()]
    tau = float(math.sqrt(np.mean(np.square(z)))) if z else float("nan")
    return {"models": rows, "tau": tau, "n_errors": len(z)}


def boot_fits(cur: dict, B: int = BOOT, seed: int = 0) -> np.ndarray:
    """Cluster bootstrap of the calibration fit: seeds resampled within each world (the breakpoint table's
    resampling), D(N) recomputed on the calibration sizes and the law refitted; rows (D_8, beta)."""
    worlds = sorted({w for w, _, _ in cur})
    seeds = {w: sorted({s for ww, _, s in cur if ww == w}) for w in worlds}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        draw = {w: list(rng.choice(seeds[w], len(seeds[w]))) for w in worlds}
        ns, D = d_by_size(cur, draw)
        out.append(law_fit(ns, D))
    return np.array(out, float)


def predictive(D8: float, beta: float, fits: np.ndarray, tau: float, n, seed: int = 1) -> dict:
    """Predictive distribution of D(n) for n > 32: the bootstrap draws of the calibration fit plus a slope error
    delta ~ N(0, tau^2) beyond 32 drones, D(n) = D_8 - beta x - delta (x - 2). Returns the point prediction, the
    sampling-only and the registered 95% intervals and P(D(n) < 0)."""
    rng = np.random.default_rng(seed)
    x = x_of(n)
    samp = fits[:, 0] - fits[:, 1] * x
    samp = samp[np.isfinite(samp)]
    full = samp + rng.normal(0.0, tau, len(samp)) * (x - 2.0)
    pt = law_pred(D8, beta, n)
    se_fit = float(np.std(samp, ddof=1))
    half = Z95 * math.sqrt(se_fit ** 2 + (tau * (x - 2.0)) ** 2)
    return {"n": n, "point": pt, "se_fit": se_fit, "tau_term": tau * (x - 2.0),
            "pi_sampling": [float(np.percentile(samp, 2.5)), float(np.percentile(samp, 97.5))],
            "pi": [pt - half, pt + half], "p_negative": float(np.mean(full < 0))}


def nstar_draws(fits: np.ndarray, tau: float, seed: int = 2) -> np.ndarray:
    """N* of each predictive draw (the piecewise line D_8 - beta x - delta (x - 2)_+, crossing 0; 8 if D_8 <= 0;
    +inf if it never crosses)."""
    rng = np.random.default_rng(seed)
    out = []
    for (D8, beta), dl in zip(fits, rng.normal(0.0, tau, len(fits))):
        if not (np.isfinite(D8) and np.isfinite(beta)):
            continue
        if D8 <= 0:
            out.append(8.0)
            continue
        d2 = D8 - 2 * beta                                    # D at 32 drones on the fitted line
        if d2 <= 0:
            out.append(8.0 * 2 ** (D8 / beta))                # crossing within the calibration range
            continue
        s = beta + dl                                         # slope beyond 32 drones
        out.append(float("inf") if s <= 0 else 32.0 * 2 ** (d2 / s))
    return np.array(out, float)


def predictions(al, model: str = None, B: int = BOOT, worlds=WORLDS) -> dict:
    """The registered predictions for the new model from its calibration episodes (sizes 8 to 32 present)."""
    model = model or MODEL
    cur = curve(al, model, worlds)
    cur = {k: v for k, v in cur.items() if k[1] in CAL_SIZES}
    ns, D = d_by_size(cur)
    D8, beta = law_fit(ns, D)
    fits = boot_fits(cur, B)
    bt = backtest(al)
    tau = bt["tau"]
    ns_pt, kind = law_nstar(D8, beta)
    nd = nstar_draws(fits, tau)
    big = 1e9
    lo, hi = np.percentile(np.where(np.isinf(nd), big, nd), [2.5, 97.5])
    stored_beta = float(np.mean([r["beta"] for r in bt["models"].values()]))
    pred = {
        "model": model, "worlds": list(worlds), "calibration_sizes": ns, "D_calibration": D, "D8": D8, "beta": beta,
        "D8_ci": [float(np.nanpercentile(fits[:, 0], 2.5)), float(np.nanpercentile(fits[:, 0], 97.5))],
        "beta_ci": [float(np.nanpercentile(fits[:, 1], 2.5)), float(np.nanpercentile(fits[:, 1], 97.5))],
        "tau": tau, "backtest": {m: {k: v for k, v in r.items() if k in ("D8", "beta", "pred", "obs", "err")}
                                 for m, r in bt["models"].items()},
        "D": {str(n): predictive(D8, beta, fits, tau, n) for n in TEST_SIZES},
        "nstar": {"point": ns_pt, "kind": kind, "pi": [float(lo) if lo < big / 2 else float("inf"),
                                                       float(hi) if hi < big / 2 else float("inf")],
                  "p_beyond_128": float(np.mean(nd > 128)), "p_8_or_fewer": float(np.mean(nd <= 8.0 + 1e-9))},
        "alternatives": {"persistence": {str(n): D[ns.index(max(ns))] for n in TEST_SIZES},
                         "linear_in_N": {str(n): float(np.polyval(np.polyfit(
                             [float(k) for k in ns], D, 1), float(n))) for n in TEST_SIZES},
                         "stored_mean_slope": {str(n): float(D8 - stored_beta * x_of(n)) for n in TEST_SIZES},
                         "stored_mean_beta": stored_beta},
        "boot": B,
    }
    return pred


def evaluate(al, pred: dict, model: str = None) -> dict:
    """Observed D(64), D(128) and N* (the breakpoint table's crossing rule over every size run) against the registered
    predictions."""
    import nc_planner_tool as P
    model = model or pred["model"]
    cur = curve(al, model, tuple(pred["worlds"]))
    ns, D = d_by_size(cur)
    obs = dict(zip(ns, D))
    out = {"sizes": ns, "D": D, "tests": {}}
    for n in TEST_SIZES:
        p = pred["D"][str(n)]
        if n not in obs:
            continue
        o = obs[n]
        out["tests"][str(n)] = {"observed": o, "point": p["point"], "error": o - p["point"], "pi": p["pi"],
                                "inside": p["pi"][0] <= o <= p["pi"][1],
                                "inside_sampling": p["pi_sampling"][0] <= o <= p["pi_sampling"][1],
                                "alt_errors": {k: o - v[str(n)] for k, v in pred["alternatives"].items()
                                               if isinstance(v, dict)}}
    x, kind = P.crossing(ns, D)
    out["nstar"] = {"log2": x, "kind": kind, "value": (float("inf") if kind == "beyond" else
                                                        (8.0 if kind == "below" else 2 ** x))}
    bp = P.breakpoint(cur, BOOT)
    out["nstar"]["ci_log2"] = [bp["lo"], bp["hi"]]
    return out


# ----------------------------------------------------------------------------- the registration gate
def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def predictions_registered() -> tuple:
    """(ok, reason): predictions.json exists, is tracked, matches HEAD and HEAD is on the remote branch."""
    rel = str(PREDICTIONS.relative_to(ROOT))
    if not PREDICTIONS.exists():
        return False, "predictions.json does not exist"
    if not git("ls-files", rel):
        return False, "predictions.json is not committed"
    if git("diff", "HEAD", "--", rel):
        return False, "predictions.json differs from the committed version"
    last = git("log", "-1", "--format=%H", "--", rel)
    if not last or not git("branch", "-r", "--contains", last):
        return False, "the commit of predictions.json is not on the remote"
    return True, last


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "project", "calibrate", "predict", "test", "evaluate", "status"])
    ap.add_argument("--models", default="")
    ap.add_argument("--sizes", default="")
    ap.add_argument("--parallel", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--write", action="store_true", help="predict: write predictions.json")
    a = ap.parse_args()
    if a.cmd == "probe":
        probe([m for m in a.models.split(",") if m] or list(CANDIDATES))
        print(f"ledger total ${ledger_total():.3f}")
        return
    if a.cmd == "status":
        print(f"model {MODEL}; ledger total ${ledger_total():.3f} of ${HARD_CAP:.2f}")
        for n in CAL_SIZES + TEST_SIZES:
            js = jobs(sizes=[n])
            print(f"  N={n}: {sum(1 for j in js if ep_path(j).exists())}/{len(js)} episodes")
        print("predictions registered:", predictions_registered())
        return
    if a.cmd == "project":
        per = projection()
        print("per-episode projection (US$):", {n: round(v, 4) for n, v in per.items()})
        spent = ledger_total()
        print(f"spent ${spent:.3f}; step before 32-drone calibration: {budget_step(spent, per, 'cal32')}; "
              f"step before the test stage: {budget_step(spent, per, 'test')}")
        return
    if a.cmd in ("predict", "evaluate"):
        al, _ = load_all()
        if a.cmd == "predict":
            pred = predictions(al, B=a.boot)
            print(json.dumps(pred, indent=1, default=float))
            if a.write:
                if PREDICTIONS.exists():
                    raise SystemExit("predictions.json exists; it is never overwritten")
                PREDICTIONS.write_text(json.dumps(pred, indent=1, default=float) + "\n")
                print("written", PREDICTIONS)
        else:
            pred = json.loads(PREDICTIONS.read_text())
            print(json.dumps(evaluate(al, pred), indent=1, default=float))
        return
    SR.OUT = SPAN_OUT
    client = CallLog(make_client(a.concurrency), CALL_LOG)
    proc = f"{a.cmd}-{os.getpid()}"
    if a.cmd == "calibrate":
        sizes = [int(x) for x in a.sizes.split(",")] if a.sizes else [8, 16]
        small = [n for n in sizes if n in (8, 16)]
        js = jobs(sizes=small) if small else []          # amendment R2: an empty list no longer means every size
        if 32 in sizes:
            per = projection()
            step = budget_step(ledger_total(), per, "cal32")
            print(f"budget rule before the 32-drone cells: step {step}", flush=True)
            ledger_write({"row": "budget", "stage": "cal32", "step": step, "spent": round(ledger_total(), 4),
                          "per_episode": {str(k): round(v, 5) for k, v in per.items()}})
            js += step_jobs(step, "cal32") if step is not None else []
    else:
        ok, why = predictions_registered()
        if not ok:
            raise SystemExit(f"test stage refused: {why}")
        per = projection()
        step = budget_step(ledger_total(), per, "test")
        print(f"predictions registered in {why}; budget rule before the test stage: step {step}", flush=True)
        ledger_write({"row": "budget", "stage": "test", "step": step, "spent": round(ledger_total(), 4),
                      "per_episode": {str(k): round(v, 5) for k, v in per.items()}, "predictions_commit": why})
        if step is None:
            raise SystemExit("no step of the budget rule fits")
        js = step_jobs(step, "test")
    print(f"{a.cmd}: {len(js)} episodes ({sum(1 for j in js if not SR.done(j))} to run); "
          f"ledger ${ledger_total():.3f}", flush=True)
    state, fails = run_episodes(js, client, proc, a.parallel)
    print(f"{a.cmd} done: {state['ran']} run, {fails} failed; ledger ${ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
