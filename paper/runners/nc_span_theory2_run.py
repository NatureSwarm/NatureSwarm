#!/usr/bin/env python3
"""Second pre-registered out-of-sample test of the span-of-control law T1 (registrations/prereg_span_theory2.md).

T1: D(N) = D_8 - beta * log2(N / 8) and N* = 8 * 2^(D_8 / beta), with D(N) the raw-report coordinator's fraction rescued
minus the best decentralized design at matched team size and world (check A's comparator, stored: per cell the highest
of bee, Mosaic and threshold2, each averaged over the three inexpensive models), the mean of the two worlds' means over
seeds (the breakpoint table's D(N), scripts/nc_planner_tool.py bp_stat).

This runner reuses the first test's registered code, scripts/nc_span_theory_run.py, imported and not edited: the law
and its fit, the cluster bootstrap, the predictive intervals, the breakpoint draws, the stored back-test, the comparator
rule, the call log, the ledger functions, the per-size cost projection and the registration gate. New here:

- probes of several candidate models on the stored prompts of the first test, with the span runner's reasoning rule,
  and the registered criteria that pick at most four calibration candidates (prereg section 2);
- calibration of every candidate at 8, 16 and 32 drones with each cell run exactly once, also across processes (an
  exclusive claim file per episode; in the first test the 32-drone cells ran twice, its amendment R2);
- the selection of the two test models from calibration data alone (calibrated N* inside [24, 128], else closest);
- the sharp interval (tau from the back-test of the three stored models on which the law held), the first test's wide
  interval (tau of its four stored models) as secondary, and the two baselines of H1 (persistence of D(32); the stored
  models' mean beta applied from D(32));
- the budget rule under a US$40 cap (prereg section 7).

The episodes run through the span runner's own code path (scripts/nc_span_run.py episode(), SpanEngine,
engine_settings), which is imported and not edited; SR.OUT is pointed at experiments/nc/span_theory2/span in main()
only, never at import. Ledger: experiments/nc/span_theory2/spend.jsonl (probe calls, episodes, per-process cumulative
client spend).

  python3 scripts/nc_span_theory2_run.py probe [--models or/a,or/b]   # stored prompts, single calls, no episode
  python3 scripts/nc_span_theory2_run.py candidates                   # criteria (a)-(f) on the probe rows
  python3 scripts/nc_span_theory2_run.py calibrate                    # 8 and 16 drones, budget rule, 32 drones
  python3 scripts/nc_span_theory2_run.py predict [--boot 10000] [--write]
  python3 scripts/nc_span_theory2_run.py test                         # refused until predictions.json is pushed
  python3 scripts/nc_span_theory2_run.py evaluate [--md]
  python3 scripts/nc_span_theory2_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import json
import math
import os
import re
import socket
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
import nc_span_theory_run as T  # noqa: E402  (the first test's registered code, unchanged)

OUT = ROOT / "experiments/nc/span_theory2"
SPAN_OUT = OUT / "span"
LEDGER = OUT / "spend.jsonl"
CALL_LOG = OUT / "span_calls.jsonl"
PREDICTIONS = OUT / "predictions.json"
PREREG = ROOT / "paper_nc/notes/prereg_span_theory2.md"

# Candidates in the registered order (prereg section 2): OpenRouter id with the client's "or/" prefix -> (developer,
# list price in US$ per 1M input tokens, per 1M output tokens with reasoning billed as output, whether the entry lists
# temperature and seed among its supported parameters), read from the live OpenRouter model list on 2026-11-04 at
# 18:34 UTC.
CANDIDATES = {
    "or/mistralai/mistral-medium-3.1": ("Mistral", 0.40, 2.00, True),
    "or/google/gemini-2.5-flash": ("Google", 0.30, 2.50, True),
    "or/openai/gpt-oss-120b": ("OpenAI", 0.15, 0.60, True),
    "or/qwen/qwen3-235b-a22b-2507": ("Qwen", 0.09, 0.55, True),
    "or/meta-llama/llama-4-maverick": ("Meta", 0.188, 0.652, True),
    "or/google/gemini-3-flash-preview": ("Google", 0.50, 3.00, True),
}
STORED = tuple(T.CHEAP) + (T.ARGON, T.MODEL)          # every model already run as a coordinator in the span worlds
HELD = ("gemini-2.5-flash-lite", "gemini-3.1-flash-lite", T.ARGON)   # the stored models on which the law held
PRICE_CAP = (2.00, 10.00)                              # Gemini 4 Argon's list price (US$ per 1M input / output)
LATENCY_CAP = 30.0                                     # s per probe call
MAX_CAL = 4                                            # calibration candidates at most
NSTAR_RANGE = (24.0, 128.0)                            # calibrated N* inside: an interior crossover is predicted
N_TEST = 2                                             # test models
WORLDS, SEEDS, CAL_SIZES, TEST_SIZES, DESIGN = T.WORLDS, T.SEEDS, T.CAL_SIZES, T.TEST_SIZES, T.DESIGN
HARD_CAP = 40.0
SAFETY = T.SAFETY                                      # 1.25 on projections
RESERVE = dict(T.RESERVE)                              # US$ held per episode in flight
BOOT = T.BOOT
PROBE_SEED = 424242                                    # the first test's probe seed
ATTEMPTS = 3                                           # a cell still missing after three attempts is reported missing
INF = float("inf")


# ----------------------------------------------------------------------------- ledger and prices
def ledger_rows() -> list:
    return T.ledger_rows(LEDGER)


def ledger_write(row: dict):
    T.ledger_write(row, LEDGER)


def ledger_total(exclude: str = None) -> float:
    """The first test's ledger total (T.ledger_total: probe calls plus, per runner process, the largest cumulative
    client spend it recorded); with exclude, without that process's rows (the cap check adds its live spend)."""
    if exclude is None:
        return T.ledger_total(LEDGER)
    tot, procs = 0.0, {}
    for r in ledger_rows():
        if r.get("row") == "probe":
            tot += float(r.get("api_usd", 0.0))
        elif r.get("row") in ("progress", "process") and r.get("proc") != exclude:
            procs[r["proc"]] = max(procs.get(r["proc"], 0.0), float(r.get("client_api_usd", 0.0)))
    return tot + sum(procs.values())


def price(model: str) -> tuple:
    if model in CANDIDATES:
        return CANDIDATES[model][1:3]
    return T.price(model)


def list_cost(model: str, prompt_tokens: float, output_tokens: float) -> float:
    p = price(model)
    return (prompt_tokens * p[0] + output_tokens * p[1]) / 1e6


def label(model: str) -> str:
    names = {"or/mistralai/mistral-medium-3.1": "Mistral Medium 3.1", "or/google/gemini-2.5-flash": "Gemini 2.5 Flash",
             "or/openai/gpt-oss-120b": "gpt-oss 120B", "or/qwen/qwen3-235b-a22b-2507": "Qwen3 235B A22B Instruct 2507",
             "or/meta-llama/llama-4-maverick": "Llama 4 Maverick",
             "or/google/gemini-3-flash-preview": "Gemini 3 Flash Preview",
             "gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
             "or/openai/gpt-oss-20b": "gpt-oss 20B", T.ARGON: "Gemini 4 Argon", T.MODEL: "Gemini 3.6 Flash"}
    return names.get(model, model)


# ----------------------------------------------------------------------------- the registration gates
def _registered(path: Path) -> tuple:
    """The first test's gate (T.predictions_registered: tracked, unchanged from HEAD, on the remote) for another file."""
    keep = T.PREDICTIONS
    try:
        T.PREDICTIONS = path
        return T.predictions_registered()
    finally:
        T.PREDICTIONS = keep


def predictions_registered(path: Path = None) -> tuple:
    return _registered(path or PREDICTIONS)


def prereg_registered(path: Path = None) -> tuple:
    """(ok, commit): the pre-registration was committed (its first commit) and that commit is on the remote branch.
    Later amendments may be uncommitted while a stage runs; the first registration may not."""
    p = path or PREREG
    rel = str(p.relative_to(ROOT))
    if not p.exists():
        return False, "the pre-registration does not exist"
    if not T.git("ls-files", rel):
        return False, "the pre-registration is not committed"
    first = T.git("log", "--diff-filter=A", "--format=%H", "--", rel).splitlines()
    if not first or not T.git("branch", "-r", "--contains", first[-1]):
        return False, "the registration commit is not on the remote"
    return True, first[-1]


# ----------------------------------------------------------------------------- probes and the criteria
def probed_models(rows: list = None) -> set:
    rows = ledger_rows() if rows is None else rows
    return {r["model"] for r in rows if r.get("row") == "probe"}


def probe(models: list, cells=T.PROBE_CELLS, timeout_s: float = 180.0) -> list:
    """Candidates on the first test's stored coordinator prompts (simple world, seed 0, Gemini 3.1 Flash-Lite's span
    episodes: tick 10 with 8 and 32 drones, tick 0 with 128 drones), one call each: temperature 0.7, a fixed seed, the
    span study's reply budget for that prompt, the span runner's reasoning rule (rescueenv/run.py thinking_for: low
    effort for gpt-oss, the default for the others), no call cache. Orders are not scored. Every call goes into the
    ledger. A model already probed is not probed again (single calls only)."""
    from natureswarm.llm import LLMClient
    from natureswarm.rescueenv.run import thinking_for
    again = sorted(set(models) & probed_models())
    if again:
        raise SystemExit(f"already probed (single calls only): {again}")
    client = LLMClient(max_concurrency=8, timeout_s=timeout_s, max_retries=4, cache_dir=None, use_cache=False)
    prompts = T.probe_prompts(cells)

    def one_model(m):
        out = []
        for c in prompts:
            budget, idle = T.coord_budget(c["prompt"])
            t0 = time.time()
            try:
                r = client.generate(m, c["prompt"], c["system"], temperature=0.7, seed=PROBE_SEED,
                                    max_output_tokens=budget, thinking=thinking_for(m), tag="probe")
                err = ""
            except Exception as e:  # noqa: BLE001 - record and continue
                r, err = None, f"{type(e).__name__}: {str(e)[:200]}"
            orders = dict(re.findall(r"DRONE (\d+):\s*(\d+)", (r.text if r else "") or ""))
            row = {"row": "probe", "model": m, "n": c["n"], "tick": c["tick"], "budget": budget, "idle": len(idle),
                   "thinking": thinking_for(m), "prompt_tokens": r.prompt_tokens if r else 0,
                   "output_tokens": r.output_tokens if r else 0, "reasoning_tokens": r.thought_tokens if r else 0,
                   "finish": r.finish_reason if r else "", "latency_s": round(r.latency_s, 2) if r else None,
                   "wall_s": round(time.time() - t0, 2), "orders_read": sum(1 for a in idle if str(a) in orders),
                   "error": err, "api_usd": round(float(r.cost_usd), 6) if r else 0.0,
                   "provider": r.provider if r else ""}
            ledger_write(row)
            out.append(row)
            print(json.dumps(row), flush=True)
        return out
    with ThreadPoolExecutor(max_workers=max(1, len(models))) as ex:
        res = list(ex.map(one_model, models))
    return [r for x in res for r in x]


def base_name(model: str) -> str:
    return model.split("/")[-1]


def probe_verdicts(rows: list = None) -> dict:
    """Criterion (d) per probed candidate: every probe cell answered (the first call per cell counts), no error, the
    reply finished within the reply budget, an order line for every idle drone, at most 30 s per call."""
    rows = [r for r in (ledger_rows() if rows is None else rows) if r.get("row") == "probe"]
    cells = {(n, t) for n, t in T.PROBE_CELLS}
    out = {}
    for m in CANDIDATES:
        R = {}
        for r in rows:
            if r["model"] == m:
                R.setdefault((int(r["n"]), int(r["tick"])), r)
        if not R:
            continue
        fmt = all((not r.get("error")) and str(r.get("finish")) not in ("length", "MAX_TOKENS")
                  and int(r.get("orders_read", 0)) == int(r.get("idle", -1)) for r in R.values())
        lat = max((float(r["latency_s"]) if r.get("latency_s") is not None else INF) for r in R.values())
        complete = set(R) == cells
        out[m] = {"complete": complete, "format_ok": fmt, "max_latency_s": lat,
                  "meets_d": bool(complete and fmt and lat <= LATENCY_CAP)}
    return out


def blended_price(model: str) -> float:
    _, pin, pout, _ = CANDIDATES[model]
    return (3.0 * pin + pout) / 4.0


def criteria(rows: list = None) -> dict:
    """Criteria (a)-(f) of the pre-registration, applied in order, for every registered candidate."""
    pv = probe_verdicts(rows)
    stored = {base_name(m) for m in STORED}
    res = {}
    for m, (dev, pin, pout, temp_seed) in CANDIDATES.items():
        c = {"developer": dev, "price": (pin, pout), "blended": blended_price(m),
             "a": base_name(m) not in stored, "b": pin <= PRICE_CAP[0] and pout <= PRICE_CAP[1], "c": bool(temp_seed),
             "d": bool(pv.get(m, {}).get("meets_d", False)), "probe": pv.get(m)}
        c["a_to_d"] = c["a"] and c["b"] and c["c"] and c["d"]
        res[m] = c
    seen = set()
    for m in CANDIDATES:                                   # (e) one per developer, the first in the registered order
        c = res[m]
        c["e"] = c["a_to_d"] and c["developer"] not in seen
        if c["e"]:
            seen.add(c["developer"])
    pool = [m for m in CANDIDATES if res[m]["e"]]          # (f) at most four, by blended list price
    keep = set(sorted(pool, key=lambda m: (-res[m]["blended"], list(CANDIDATES).index(m)))[:MAX_CAL])
    for m in CANDIDATES:
        res[m]["f"] = m in keep
        res[m]["calibrate"] = m in keep
    return res


def calibration_candidates(rows: list = None) -> list:
    """The calibration candidates in the registered order."""
    cr = criteria(rows)
    return [m for m in CANDIDATES if cr[m]["calibrate"]]


# ----------------------------------------------------------------------------- jobs and the exclusive claim
def jobs(models, sizes=CAL_SIZES, worlds=WORLDS, seeds=SEEDS) -> list:
    return [("rescue", w, n, DESIGN, m, s) for m in models for w in worlds for n in sizes for s in seeds]


def ep_path(job) -> Path:
    env, w, n, d, m, s = job
    return SPAN_OUT / env / m.replace("/", "_") / f"{w}-{n}" / d / f"s{s}.json"


def claim_path(job) -> Path:
    return ep_path(job).with_suffix(".claim")


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def claim(job, proc: str):
    """Claim an episode with an exclusive file (O_CREAT | O_EXCL) next to its episode file; None if another process (or
    thread) holds it. A claim left by a dead process on this host is taken over once."""
    p = claim_path(job)
    p.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                info = json.loads(p.read_text())
            except (OSError, ValueError):
                return None                                # being written by its owner
            if info.get("host") == socket.gethostname() and not _alive(int(info.get("pid", -1))):
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass
                continue
            return None
        with os.fdopen(fd, "w") as fh:
            json.dump({"pid": os.getpid(), "host": socket.gethostname(), "proc": proc,
                       "t": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}, fh)
        return p
    return None


def run_episodes(js: list, client, proc: str, parallel: int = 12, cap: float = HARD_CAP) -> dict:
    """Run episodes through scripts/nc_span_run.py episode() (SR.OUT pointed at SPAN_OUT by main()), each at most once:
    a job listed twice is listed once, a finished episode is never rerun, and an episode is run only by the process that
    holds its claim. Stop starting episodes when the ledger total of the other processes plus this process's live client
    spend plus the reserve of the episodes in flight would exceed the cap. Writes an episode row and a cumulative
    'progress' row after every episode and a 'process' row at the end (the first test's ledger schema). Every call in
    one OS process passes the same proc (its client's spend is cumulative)."""
    assert SR.OUT == SPAN_OUT, "SR.OUT must point at the second span-theory directory"
    base = ledger_total(exclude=proc)
    state = {"reserved": 0.0, "ran": 0, "skipped": 0, "failed": 0, "done_before": 0}
    lk = threading.Lock()

    def live():
        snap = client.stats.snapshot()["total"] if client is not None else {}
        return float(snap.get("api_cost_usd", 0.0))

    def one(j):
        if SR.done(j):
            with lk:
                state["done_before"] += 1
            return None
        c = claim(j, proc)
        if c is None:
            with lk:
                state["skipped"] += 1
            print(f"[{proc}] {j[4]} {j[1]}-{j[2]} s{j[5]} is claimed by another process; not run here", flush=True)
            return None
        try:
            if SR.done(j):                                 # finished elsewhere between the check and the claim
                with lk:
                    state["done_before"] += 1
                return None
            hold = RESERVE.get(j[2], 2.0)
            with lk:
                if base + live() + state["reserved"] + hold > cap:
                    raise RuntimeError(f"spend cap ${cap:.2f}: ${base + live():.3f} spent, "
                                       f"${state['reserved']:.2f} held")
                state["reserved"] += hold
            try:
                rec = SR.episode(j, client)
            finally:
                with lk:
                    state["reserved"] -= hold
        finally:
            try:
                c.unlink()
            except FileNotFoundError:
                pass
        api = (rec.get("api") or {}).get("cost_usd", 0.0)
        C = rec.get("calls") or []
        lst = list_cost(j[4], sum(x[3] for x in C), sum(x[4] for x in C))
        with lk:
            state["ran"] += 1
        ledger_write({"row": "episode", "proc": proc, "model": j[4], "world": j[1], "n": j[2], "design": j[3],
                      "seed": j[5], "api_usd": round(api, 6), "list_usd": round(lst, 6), "calls": len(C),
                      "prompt_tokens": sum(x[3] for x in C), "output_tokens": sum(x[4] for x in C),
                      "truncated": sum(1 for x in C if x[5] in ("MAX_TOKENS", "length")),
                      "wall_s": rec.get("wall_s"), "score": rec["result"]["score"]})
        ledger_write({"row": "progress", "proc": proc, "client_api_usd": round(live(), 6)})
        print(f"[{proc}] {label(j[4])} {j[1]}-{j[2]} s{j[5]} score={rec['result']['score']:.3f} calls={len(C)} "
              f"api=${api:.3f} list=${lst:.3f} wall={rec.get('wall_s')}s total=${base + live():.3f}", flush=True)
        return rec

    js = sorted(set(js), key=lambda j: (-j[2], j[4], j[1], j[5]))        # each episode once; the largest teams first
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {ex.submit(one, j): j for j in js}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as e:  # noqa: BLE001 - report and continue
                with lk:
                    state["failed"] += 1
                print("FAILED", futs[f], type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
    snap = client.stats.snapshot()["total"] if client is not None else {}
    ledger_write({"row": "process", "proc": proc, "models": sorted({j[4] for j in js}), "episodes_run": state["ran"],
                  "failed": state["failed"], "skipped_claimed": state["skipped"],
                  "client_api_usd": round(float(snap.get("api_cost_usd", 0.0)), 6),
                  "client_calls": snap.get("calls", 0), "client_cache_hits": snap.get("cache_hits", 0),
                  "client_prompt_tokens": snap.get("prompt_tokens", 0),
                  "client_output_tokens": snap.get("output_tokens", 0),
                  "client_reasoning_tokens": snap.get("thought_tokens", 0)})
    return state


def run_with_attempts(js: list, client, proc: str, parallel: int, attempts: int = ATTEMPTS) -> list:
    """Up to three attempts per missing cell (a failed episode leaves no file); returns the cells still missing."""
    for k in range(attempts):
        todo = [j for j in js if not SR.done(j)]
        if not todo:
            return []
        print(f"[{proc}] attempt {k + 1}: {len(todo)} episodes; ledger ${ledger_total():.3f}", flush=True)
        st = run_episodes(todo, client, proc, parallel)
        if st["failed"] == 0 and st["skipped"] == 0:
            break
    return [j for j in js if not SR.done(j)]


# ----------------------------------------------------------------------------- budget rule
def measured_costs(model: str, rows: list = None) -> dict:
    """{N: mean live API spend per episode of a model} from the ledger's episode rows."""
    by = {}
    for r in (ledger_rows() if rows is None else rows):
        if r.get("row") == "episode" and r.get("model") == model:
            by.setdefault(int(r["n"]), []).append(float(r["api_usd"]))
    return {n: float(np.mean(v)) for n, v in by.items()}


def projections(models, rows: list = None) -> dict:
    """{model: {N: projected US$ per episode}}: measured where run, otherwise the largest measured size's cost times the
    stored Argon coordinator's cost ratio between the sizes (the first test's T.projection)."""
    return {m: T.projection(measured_costs(m, rows)) for m in models}


def test_cost(per: dict, models, seeds=SEEDS, sizes=TEST_SIZES, worlds=WORLDS) -> float:
    return sum(per[m][n] for m in models for n in sizes) * len(seeds) * len(worlds)


def budget_cal32(spent: float, per: dict, models: list) -> list:
    """Before the 32-drone calibration cells: keep every candidate if S + 1.25 x (their 32-drone cells + the full test of
    the two candidates with the highest projected test cost) <= US$40; otherwise drop candidates from the end of the
    registered order until it fits (a dropped candidate gets no 32-drone cells and cannot enter the test)."""
    keep = list(models)
    while keep:
        top = sorted(keep, key=lambda m: -test_cost(per, [m]))[:N_TEST]
        need = sum(per[m][32] for m in keep) * len(SEEDS) * len(WORLDS) + test_cost(per, top)
        if spent + SAFETY * need <= HARD_CAP:
            return keep
        keep = keep[:-1]
    return []


def test_options(models: list) -> list:
    """The registered steps of the test stage: (models, seeds, sizes), both worlds throughout."""
    ms = list(models)
    return [(ms, SEEDS, TEST_SIZES), (ms, (0, 1), TEST_SIZES), (ms[:1], SEEDS, TEST_SIZES), (ms[:1], SEEDS, (128,))]


def budget_test(spent: float, per: dict, models: list):
    for step, (ms, seeds, sizes) in enumerate(test_options(models)):
        if spent + SAFETY * test_cost(per, ms, seeds, sizes) <= HARD_CAP:
            return step
    return None


def test_jobs(step: int, models: list) -> list:
    ms, seeds, sizes = test_options(models)[step]
    return jobs(ms, sizes=sizes, seeds=seeds)


# ----------------------------------------------------------------------------- data and the registered computations
def load_all(with_new: bool = True):
    """The breakpoint analysis's frames (scripts/nc_planner_tool.py load), the first test's Gemini 3.6 Flash episodes
    (a stored model now) and this test's episodes."""
    import nc_planner_tool as P
    from natureswarm import llm
    for m in list(CANDIDATES) + [T.MODEL]:
        llm.PRICES_PER_M.setdefault(m, price(m))         # the loader's list-price column needs every model's price
    src = P.SOURCES + (("theory", T.SPAN_OUT),)
    if with_new and SPAN_OUT.exists():
        src = src + (("theory2", SPAN_OUT),)
    return P.load(src)


def stored_betas(al) -> dict:
    """{stored model: beta of the law fitted on every size run} (Argon: 8, 32, 64, 128)."""
    out = {}
    for m in STORED:
        cur = T.curve(al, m)
        ns, D = T.d_by_size(cur)
        out[m] = T.law_fit(ns, D, cal=tuple(ns))[1]
    return out


def taus(al) -> dict:
    sharp = T.backtest(al, models=HELD)
    wide = T.backtest(al)
    return {"sharp": sharp["tau"], "sharp_n_errors": sharp["n_errors"], "sharp_models": list(HELD),
            "wide": wide["tau"], "wide_n_errors": wide["n_errors"],
            "first_test_mean_beta": float(np.mean([r["beta"] for r in wide["models"].values()]))}


def range_distance(D8: float, beta: float, rng=NSTAR_RANGE) -> float:
    """Distance on the log2 scale from the law's N* = 8 * 2^(D_8 / beta) to the range (0 inside); infinite when the law
    predicts no decline (beta <= 0). D_8 <= 0 gives N* below 8."""
    if not (np.isfinite(D8) and np.isfinite(beta)) or beta <= 0:
        return INF
    l2 = 3.0 + D8 / beta
    lo, hi = math.log2(rng[0]), math.log2(rng[1])
    return float(max(lo - l2, l2 - hi, 0.0))


def calibration_fit(al, model: str, B: int = BOOT) -> tuple:
    """(summary, bootstrap fits) of a candidate's calibration: D(8), D(16), D(32), the law's D_8 and beta, N*."""
    cur = T.curve(al, model)
    cal = {k: v for k, v in cur.items() if k[1] in CAL_SIZES}
    ns, D = T.d_by_size(cal)
    D8, beta = T.law_fit(ns, D)
    fits = T.boot_fits(cal, B) if len(ns) >= 2 else np.empty((0, 2))
    pt, kind = T.law_nstar(D8, beta)
    l2 = 3.0 + D8 / beta if (np.isfinite(beta) and beta > 0) else (INF if np.isfinite(D8) and D8 > 0 else -INF)
    ok = len(fits) > 0
    s = {"model": model, "sizes": ns, "D": D, "D8": D8, "beta": beta,
         "D8_ci": [float(np.nanpercentile(fits[:, 0], 2.5)), float(np.nanpercentile(fits[:, 0], 97.5))] if ok else None,
         "beta_ci": [float(np.nanpercentile(fits[:, 1], 2.5)), float(np.nanpercentile(fits[:, 1], 97.5))] if ok else None,
         "nstar": pt, "kind": kind, "log2_nstar_law": l2, "distance": range_distance(D8, beta),
         "eligible": ns == list(CAL_SIZES), "cells": {f"{w}-{n}-s{sd}": list(v) for (w, n, sd), v in sorted(cal.items())}}
    return s, fits


def select(fits: dict, order: list) -> list:
    """The registered selection (prereg section 4): candidates with a complete calibration whose calibrated N* lies
    inside [24, 128] first, nearest the range's midpoint on the log2 scale first; then the others by their log2 distance
    to the range; ties by the registered order. The first two go to the test."""
    mid = 0.5 * (math.log2(NSTAR_RANGE[0]) + math.log2(NSTAR_RANGE[1]))

    def key(m):
        f = fits[m]
        if f["distance"] == 0:
            return (0, abs(f["log2_nstar_law"] - mid), order.index(m))
        return (1, f["distance"], order.index(m))
    elig = [m for m in order if m in fits and fits[m]["eligible"]]
    return sorted(elig, key=key)[:N_TEST]


def nstar_summary(nd: np.ndarray) -> dict:
    big = 1e9
    if not len(nd):
        return {}
    lo, hi = np.percentile(np.where(np.isinf(nd), big, nd), [2.5, 97.5])
    return {"pi": [float(lo) if lo < big / 2 else INF, float(hi) if hi < big / 2 else INF],
            "p_beyond_128": float(np.mean(nd > 128)), "p_8_or_fewer": float(np.mean(nd <= 8.0 + 1e-9)),
            "p_in_range": float(np.mean((nd >= NSTAR_RANGE[0]) & (nd <= NSTAR_RANGE[1])))}


def predict_model(s: dict, fits: np.ndarray, tau: dict, beta_pooled: float) -> dict:
    """The registered predictions for one test model from its calibration summary and bootstrap fits."""
    D8, beta, ns, D = s["D8"], s["beta"], s["sizes"], s["D"]
    D32 = D[ns.index(32)]
    out = {"D": {}, "baselines": {"persistence": {}, "pooled_slope": {}},
           "secondary_baselines": {"linear_in_N": {}, "first_test_mean_slope": {}}}
    lin = np.polyfit([float(k) for k in ns], D, 1)
    for n in TEST_SIZES:
        x = T.x_of(n)
        sh = T.predictive(D8, beta, fits, tau["sharp"], n)
        wd = T.predictive(D8, beta, fits, tau["wide"], n)
        out["D"][str(n)] = {"point": sh["point"], "sign": "+" if sh["point"] >= 0 else "-", "se_fit": sh["se_fit"],
                            "pi_sharp": sh["pi"], "pi_wide": wd["pi"], "pi_sampling": sh["pi_sampling"],
                            "p_negative_sharp": sh["p_negative"], "p_negative_wide": wd["p_negative"],
                            "tau_term_sharp": sh["tau_term"], "tau_term_wide": wd["tau_term"]}
        out["baselines"]["persistence"][str(n)] = float(D32)
        out["baselines"]["pooled_slope"][str(n)] = float(D32 - beta_pooled * (x - 2.0))
        out["secondary_baselines"]["linear_in_N"][str(n)] = float(np.polyval(lin, float(n)))
        out["secondary_baselines"]["first_test_mean_slope"][str(n)] = float(D8 - tau["first_test_mean_beta"] * x)
    pt, kind = s["nstar"], s["kind"]
    out["nstar"] = {"point": pt, "kind": kind,
                    "interior": bool(kind == "in" and NSTAR_RANGE[0] <= pt <= NSTAR_RANGE[1]),
                    "sharp": nstar_summary(T.nstar_draws(fits, tau["sharp"])),
                    "wide": nstar_summary(T.nstar_draws(fits, tau["wide"]))}
    return out


def predictions(al, B: int = BOOT, rows: list = None) -> dict:
    """Calibration fits of every candidate with calibration episodes, the selection, and the registered predictions for
    the test models."""
    order = calibration_candidates(rows)
    tau = taus(al)
    sb = stored_betas(al)
    beta_pooled = float(np.mean(list(sb.values())))
    cands, fits = {}, {}
    for m in order:
        s, f = calibration_fit(al, m, B)
        cands[m], fits[m] = s, f
    chosen = select(cands, order)
    return {"prereg": str(PREREG.relative_to(ROOT)), "worlds": list(WORLDS), "calibration_sizes": list(CAL_SIZES),
            "test_sizes": list(TEST_SIZES), "boot": B, "calibration_order": order, "tau": tau,
            "beta_pooled": beta_pooled, "stored_betas": sb, "nstar_range": list(NSTAR_RANGE),
            "candidates": cands, "test_models": chosen,
            "predictions": {m: predict_model(cands[m], fits[m], tau, beta_pooled) for m in chosen}}


# ----------------------------------------------------------------------------- evaluation
def nstar_inside(kind: str, value: float, pi: list) -> bool:
    """Observed N* inside a registered interval; 'beyond 128' counts as inside when the interval reaches beyond 128,
    '8 or fewer' when it reaches down to 8."""
    lo, hi = pi
    if kind == "beyond":
        return hi > 128
    if kind == "below":
        return lo <= 8.0
    return lo <= value <= hi


def judge(pred: dict, obs: dict, nstar_obs: dict) -> dict:
    """H1-H3 and the secondary rules from the observed D(N) of each test model ({model: {N: D}}) and its observed
    breakpoint ({model: {"kind", "value"}})."""
    rows = []
    for m in pred["test_models"]:
        p = pred["predictions"][m]
        for n in TEST_SIZES:
            if n not in obs.get(m, {}):
                continue
            o, q = obs[m][n], p["D"][str(n)]
            r = {"model": m, "n": n, "observed": o, "point": q["point"], "err_law": o - q["point"],
                 "inside_sharp": q["pi_sharp"][0] <= o <= q["pi_sharp"][1],
                 "inside_wide": q["pi_wide"][0] <= o <= q["pi_wide"][1],
                 "inside_sampling": q["pi_sampling"][0] <= o <= q["pi_sampling"][1],
                 "sign_pred": q["sign"], "sign_obs": "+" if o >= 0 else "-"}
            r["sign_ok"] = r["sign_pred"] == r["sign_obs"]
            for k, v in list(p["baselines"].items()) + list(p["secondary_baselines"].items()):
                r[f"err_{k}"] = o - v[str(n)]
            rows.append(r)

    def mae(k):
        return float(np.mean([abs(r[k]) for r in rows])) if rows else float("nan")
    out = {"rows": rows, "mae": {k: mae(f"err_{k}") for k in ("law", "persistence", "pooled_slope", "linear_in_N",
                                                               "first_test_mean_slope")}}
    a = out["mae"]
    out["H1"] = {"beats_persistence": a["law"] < a["persistence"], "beats_pooled_slope": a["law"] < a["pooled_slope"]}
    out["H1"]["holds"] = out["H1"]["beats_persistence"] and out["H1"]["beats_pooled_slope"]
    out["H2"] = {"inside": sum(r["inside_sharp"] for r in rows), "of": len(rows),
                 "holds": bool(rows) and all(r["inside_sharp"] for r in rows)}
    cross = {}
    for m in pred["test_models"]:
        p = pred["predictions"][m]
        no = nstar_obs.get(m)
        c = {"interior_predicted": p["nstar"]["interior"], "observed": no,
             "signs_ok": all(r["sign_ok"] for r in rows if r["model"] == m)}
        if p["nstar"]["interior"] and no:
            c["inside_sharp"] = nstar_inside(no["kind"], no["value"], p["nstar"]["sharp"]["pi"])
            c["inside_wide"] = nstar_inside(no["kind"], no["value"], p["nstar"]["wide"]["pi"])
        c["holds"] = c["signs_ok"] and c.get("inside_sharp", True)
        cross[m] = c
    out["H3"] = {"models": cross, "holds": bool(cross) and all(c["holds"] for c in cross.values())}
    out["secondary"] = {"inside_wide": sum(r["inside_wide"] for r in rows),
                        "inside_sampling": sum(r["inside_sampling"] for r in rows), "of": len(rows)}
    return out


def h1_bootstrap(cur_by_model: dict, pred: dict, B: int = 2000, seed: int = 0) -> dict:
    """Descriptive: the sampling uncertainty of the observed test values (world instances of the test episodes
    resampled within each world, the same draw at both test sizes; predictions held fixed): the share of resamples in
    which the law's MAE is smaller than each baseline's, and the 95% interval of the MAE differences."""
    rng = np.random.default_rng(seed)
    diffs = {"persistence": [], "pooled_slope": []}
    for _ in range(B):
        errs = {"law": [], "persistence": [], "pooled_slope": []}
        for m, cur in cur_by_model.items():
            test = {k: v for k, v in cur.items() if k[1] in TEST_SIZES}
            worlds = sorted({w for w, _, _ in test})
            seeds = {w: sorted({s for ww, _, s in test if ww == w}) for w in worlds}
            draw = {w: list(rng.choice(seeds[w], len(seeds[w]))) for w in worlds}
            ns, D = T.d_by_size(test, draw)
            p = pred["predictions"][m]
            for n, d in zip(ns, D):
                errs["law"].append(abs(d - p["D"][str(n)]["point"]))
                for k in ("persistence", "pooled_slope"):
                    errs[k].append(abs(d - p["baselines"][k][str(n)]))
        for k in diffs:
            diffs[k].append(np.mean(errs["law"]) - np.mean(errs[k]))
    return {k: {"p_law_better": float(np.mean(np.array(v) < 0)),
                "ci_mae_diff": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]} for k, v in diffs.items()}


def evaluate(al, pred: dict, B: int = BOOT) -> dict:
    import nc_planner_tool as P
    obs, nstar_obs, curves, sizes = {}, {}, {}, {}
    for m in pred["test_models"]:
        cur = T.curve(al, m)
        ns, D = T.d_by_size(cur)
        curves[m], sizes[m] = cur, dict(zip(ns, D))
        obs[m] = {n: d for n, d in zip(ns, D) if n in TEST_SIZES}
        x, kind = P.crossing(ns, D)
        bp = P.breakpoint(cur, B)
        nstar_obs[m] = {"kind": kind, "log2": x, "value": INF if kind == "beyond" else (8.0 if kind == "below" else 2 ** x),
                        "ci": [2 ** bp["lo"] if np.isfinite(bp["lo"]) else INF,
                               2 ** bp["hi"] if np.isfinite(bp["hi"]) else INF],
                        "p_beyond": bp["beyond"], "p_below": bp["below"],
                        "p_interior": 1.0 - bp["beyond"] - bp["below"]}
    out = judge(pred, obs, nstar_obs)
    out["D_by_size"] = sizes
    out["h1_bootstrap"] = h1_bootstrap(curves, pred, 2000)
    allfit = {}
    for m, cur in curves.items():
        ns, D = list(sizes[m]), list(sizes[m].values())
        D8, beta = T.law_fit(ns, D, cal=tuple(ns))
        res = np.array(D) - np.array([T.law_pred(D8, beta, n) for n in ns])
        r2 = 1 - float(np.sum(res ** 2)) / float(np.sum((np.array(D) - np.mean(D)) ** 2)) if len(ns) > 2 else float("nan")
        allfit[m] = {"D8": D8, "beta": beta, "r2": r2}
    out["all_size_fit"] = allfit
    re_sel = predictions(al, B=200)                          # the selection recomputed from the calibration episodes
    out["selection_reproduced"] = re_sel["test_models"] == pred["test_models"]
    return out


# ----------------------------------------------------------------------------- markdown
def f3(x) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def s3(x) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def iv(pi, f=s3) -> str:
    return f"[{f(pi[0])}, {f(pi[1])}]"


def nfmt(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if np.isinf(v):
        return "beyond any size" if v > 0 else "-"
    return f"{v:,.0f}" if v >= 10 else f"{v:.1f}"


def md_table(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |"
                                                                          for r in rows]


def md_probes(rows: list = None) -> list:
    rows = [r for r in (ledger_rows() if rows is None else rows) if r.get("row") == "probe"]
    out = []
    for m in CANDIDATES:
        R = [r for r in rows if r["model"] == m]
        for i, r in enumerate(R):
            out.append([f"{label(m)} ({m[3:]})" if i == 0 else "",
                        f"{CANDIDATES[m][1]:.3g} / {CANDIDATES[m][2]:.3g}" if i == 0 else "",
                        f"{r['n']} drones, tick {r['tick']}", f"{r['reasoning_tokens']:,}", f"{r['output_tokens']:,}",
                        r["finish"] or "-", f"{r['orders_read']} of {r['idle']}",
                        f"{r['latency_s']:.1f}" if r.get("latency_s") is not None else "-",
                        r.get("provider") or "-", (r.get("error") or "")[:60] or "-"])
    return md_table(["candidate (OpenRouter id)", "price in / out (US$ per 1M)", "prompt", "reasoning tokens",
                     "visible output", "finish", "orders for idle drones", "latency (s)", "provider", "error"], out)


def md_criteria(rows: list = None) -> list:
    cr = criteria(rows)
    yn = {True: "yes", False: "no"}
    out = []
    for m, c in cr.items():
        pv = c["probe"] or {}
        out.append([label(m), c["developer"], f"{c['blended']:.3f}", yn[c["a"]], yn[c["b"]], yn[c["c"]],
                    (yn[c["d"]] + (f" (max {pv['max_latency_s']:.1f} s)" if pv else " (not probed)")),
                    yn[c["e"]], yn[c["f"]], "**calibrate**" if c["calibrate"] else "dropped"])
    return md_table(["candidate", "developer", "blended price (3:1)", "(a) new", "(b) price", "(c) temperature, seed",
                     "(d) probes", "(e) one per developer", "(f) at most four", "outcome"], out)


def md_report(al, pred: dict, ev: dict = None) -> list:
    L = []
    t = pred["tau"]
    L += [f"tau (sharp, the three stored models on which the law held: {', '.join(label(m) for m in t['sharp_models'])}; "
          f"{t['sharp_n_errors']} errors) = {t['sharp']:.4f} per doubling beyond 32 drones; tau (wide, the first test's "
          f"rule, four stored models) = {t['wide']:.4f}. Pooled slope: the mean beta of the five stored models, each "
          f"fitted on every size run, = {pred['beta_pooled']:.4f} ("
          + ", ".join(f"{label(m)} {b:.4f}" for m, b in pred["stored_betas"].items()) + ").", ""]
    rows = []
    for m in pred["calibration_order"]:
        c = pred["candidates"][m]
        d = dict(zip(c["sizes"], c["D"]))
        rows.append([label(m), s3(d.get(8)), s3(d.get(16)), s3(d.get(32)),
                     f"{s3(c['D8'])} {iv(c['D8_ci'])}" if c["D8_ci"] else s3(c["D8"]),
                     f"{s3(c['beta'])} {iv(c['beta_ci'])}" if c["beta_ci"] else s3(c["beta"]),
                     ("8 or fewer" if c["kind"] == "below" else ("never" if c["kind"] == "never" else nfmt(c["nstar"]))),
                     f"{c['distance']:.2f}" if np.isfinite(c["distance"]) else "inf",
                     "**test**" if m in pred["test_models"] else "not tested"])
    L += ["Calibration (raw-report coordinator minus check A's comparator; mean of the two worlds' means over seeds 0-2; "
          "95% intervals over resampled world instances):", ""]
    L += md_table(["candidate", "D(8)", "D(16)", "D(32)", "D_8", "beta", "N* (law)", "log2 distance to [24, 128]",
                   "selection"], rows) + [""]
    rows = []
    for m in pred["test_models"]:
        p = pred["predictions"][m]
        for n in TEST_SIZES:
            q = p["D"][str(n)]
            o = next((r for r in (ev or {}).get("rows", []) if r["model"] == m and r["n"] == n), None)
            rows.append([label(m), n, s3(q["point"]), iv(q["pi_sharp"]), iv(q["pi_wide"]), iv(q["pi_sampling"]),
                         f3(q["p_negative_sharp"]), s3(p["baselines"]["persistence"][str(n)]),
                         s3(p["baselines"]["pooled_slope"][str(n)])]
                        + ([s3(o["observed"]), s3(o["err_law"]), "yes" if o["inside_sharp"] else "no",
                            "yes" if o["inside_wide"] else "no", "yes" if o["sign_ok"] else "no"] if o else
                           (["-"] * 5 if ev else [])))
    head = ["test model", "N", "predicted D(N)", "sharp 95% interval (H2)", "wide interval (first test's rule)",
            "sampling-only interval", "P(D < 0)", "persistence", "pooled slope"]
    if ev:
        head += ["observed D(N)", "error (observed - predicted)", "inside sharp", "inside wide", "sign as predicted"]
    L += md_table(head, rows) + [""]
    rows = []
    for m in pred["test_models"]:
        p = pred["predictions"][m]["nstar"]
        no = (ev or {}).get("H3", {}).get("models", {}).get(m, {}).get("observed")
        rows.append([label(m), ("8 or fewer" if p["kind"] == "below" else nfmt(p["point"])),
                     "yes" if p["interior"] else "no", iv(p["sharp"]["pi"], nfmt), f3(p["sharp"]["p_in_range"]),
                     f3(p["sharp"]["p_beyond_128"]), iv(p["wide"]["pi"], nfmt)]
                    + ([{"beyond": "beyond 128", "below": "8 or fewer"}.get(no["kind"], nfmt(no["value"])),
                        iv(no["ci"], nfmt), f3(no["p_interior"])] if no else (["-"] * 3 if ev else [])))
    head = ["test model", "N* (law)", "interior crossover predicted", "sharp 95% interval", "P(24 <= N* <= 128)",
            "P(N* > 128)", "wide interval"]
    if ev:
        head += ["observed N*", "95% interval (world instances)", "P(interior crossover), resampled"]
    L += md_table(head, rows) + [""]
    return L


def md_eval(ev: dict) -> list:
    L = []
    a = ev["mae"]
    L += ["Mean absolute error over the test models and both test sizes (H1; secondary predictors in the last two "
          "columns):", ""]
    L += md_table(["law", "persistence (D(32))", "pooled slope from D(32)", "straight line in N",
                   "first test's mean slope from D_8"],
                  [[f3(a["law"]), f3(a["persistence"]), f3(a["pooled_slope"]), f3(a["linear_in_N"]),
                    f3(a["first_test_mean_slope"])]]) + [""]
    hb = ev["h1_bootstrap"]
    L += ["Descriptive (world instances of the test episodes resampled, predictions fixed): share of resamples in which "
          f"the law's MAE is smaller: against persistence {hb['persistence']['p_law_better']:.3f} (MAE difference 95% "
          f"interval {iv(hb['persistence']['ci_mae_diff'])}); against the pooled slope "
          f"{hb['pooled_slope']['p_law_better']:.3f} ({iv(hb['pooled_slope']['ci_mae_diff'])}).", ""]
    rows = [[label(r["model"]), r["n"], s3(r["err_law"]), s3(r["err_persistence"]), s3(r["err_pooled_slope"]),
             s3(r["err_linear_in_N"]), s3(r["err_first_test_mean_slope"])] for r in ev["rows"]]
    L += md_table(["test model", "N", "error, law", "error, persistence", "error, pooled slope",
                   "error, straight line in N", "error, first test's mean slope"], rows) + [""]
    rows = []
    for m, d in ev["D_by_size"].items():
        f = ev["all_size_fit"][m]
        rows.append([label(m), ", ".join(f"{n}: {s3(v)}" for n, v in d.items()), s3(f["D8"]), s3(f["beta"]),
                     f3(f["r2"])])
    L += md_table(["test model", "D(N) by team size (observed)", "D_8, all sizes", "beta, all sizes", "R^2"], rows)
    L += [""]
    return L


def md_mech(al, models: list) -> list:
    rows = []
    for m in models:
        A = al[(al.model == m) & (al.design == DESIGN)]
        g = A.groupby("n")[["score", "in_coord", "out_coord", "quality", "dup_ord", "stale_ord", "far_ord",
                            "trunc_coord", "calls"]].mean()
        for n, x in g.iterrows():
            rows.append([label(m), int(n), f3(x.score), f"{x.in_coord:,.0f}", f"{x.out_coord:,.0f}", f3(x.quality),
                         f3(x.dup_ord), f3(x.stale_ord), f3(x.far_ord), f3(x.trunc_coord), f"{x.calls:.1f}"])
    return md_table(["model", "drones", "fraction rescued", "prompt tokens per call", "output tokens per call",
                     "order quality", "duplicate (share of site orders)", "stale", "to another district",
                     "truncated replies", "calls per episode"], rows)


def md_spend(rows: list = None) -> list:
    rows = ledger_rows() if rows is None else rows
    ep = [r for r in rows if r.get("row") == "episode"]
    probe = sum(float(r["api_usd"]) for r in rows if r.get("row") == "probe")
    parts = []
    for m in CANDIDATES:
        E = [r for r in ep if r["model"] == m]
        if E:
            parts.append(f"{label(m)} " + ", ".join(
                f"{n} drones {sum(1 for r in E if r['n'] == n)} runs US${sum(r['api_usd'] for r in E if r['n'] == n):.3f}"
                for n in CAL_SIZES + TEST_SIZES if any(r["n"] == n for r in E)))
    cells = {(r["model"], r["world"], r["n"], r["seed"]) for r in ep}
    return [f"Spend (live API, ledger experiments/nc/span_theory2/spend.jsonl): US${T.ledger_total(LEDGER):.3f} of the "
            f"US${HARD_CAP:.0f} cap; probes US${probe:.3f}; " + "; ".join(parts)
            + f". Episode rows {len(ep)}, distinct cells {len(cells)}."]


# ----------------------------------------------------------------------------- main
def status():
    print(f"ledger total ${ledger_total():.3f} of ${HARD_CAP:.2f}; pre-registration: {prereg_registered()}")
    for m in CANDIDATES:
        cnt = {n: sum(1 for j in jobs([m], sizes=[n], seeds=range(6)) if ep_path(j).exists())
               for n in CAL_SIZES + TEST_SIZES}
        print(f"  {label(m)}: " + ", ".join(f"N={n}: {c}" for n, c in cnt.items()))
    print("predictions registered:", predictions_registered())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "candidates", "calibrate", "predict", "test", "evaluate", "status"])
    ap.add_argument("--models", default="")
    ap.add_argument("--parallel", type=int, default=24)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--write", action="store_true", help="predict: write predictions.json")
    ap.add_argument("--md", action="store_true", help="evaluate: print the markdown tables")
    a = ap.parse_args()
    if a.cmd == "status":
        status()
        return
    if a.cmd == "candidates":
        print("\n".join(md_probes()))
        print()
        print("\n".join(md_criteria()))
        print("calibration candidates:", calibration_candidates())
        return
    if a.cmd in ("probe", "calibrate"):
        ok, why = prereg_registered()
        if not ok:
            raise SystemExit(f"{a.cmd} refused: {why}")
    if a.cmd == "probe":
        probe([m for m in a.models.split(",") if m] or list(CANDIDATES))
        print(f"ledger total ${ledger_total():.3f}")
        return
    if a.cmd in ("predict", "evaluate"):
        al, _ = load_all()
        if a.cmd == "predict":
            have = [j for j in jobs(CANDIDATES, sizes=TEST_SIZES, seeds=range(6)) if ep_path(j).exists()]
            if have:
                raise SystemExit(f"test-size episodes exist before the predictions: {have[:3]}")
            pred = predictions(al, B=a.boot)
            print(json.dumps(pred, indent=1, default=float))
            print("\n".join(md_report(al, pred)))
            if a.write:
                if PREDICTIONS.exists():
                    raise SystemExit("predictions.json exists; it is never overwritten")
                PREDICTIONS.write_text(json.dumps(pred, indent=1, default=float) + "\n")
                print("written", PREDICTIONS)
        else:
            pred = json.loads(PREDICTIONS.read_text())
            ev = evaluate(al, pred, B=a.boot)
            print(json.dumps({k: v for k, v in ev.items() if k != "rows"}, indent=1, default=float))
            if a.md:
                print("\n".join(md_report(al, pred, ev) + md_eval(ev)))
                print("\n".join(md_mech(al, pred["test_models"])))
                print()
                print("\n".join(md_spend()))
        return
    SR.OUT = SPAN_OUT
    client = T.CallLog(T.make_client(a.concurrency), CALL_LOG)
    proc = f"{a.cmd}-{os.getpid()}"
    if a.cmd == "calibrate":
        models = calibration_candidates()
        if not models:
            raise SystemExit("no calibration candidate")
        print(f"calibration candidates: {models}", flush=True)
        miss = run_with_attempts(jobs(models, sizes=(8, 16)), client, proc, a.parallel)
        costed = [m for m in models if measured_costs(m)]       # a candidate with no finished episode is dropped
        per = projections(costed)
        kept = budget_cal32(ledger_total(), per, costed)
        print(f"budget rule before the 32-drone cells: keep {kept}", flush=True)
        ledger_write({"row": "budget", "stage": "cal32", "kept": kept, "spent": round(ledger_total(), 4),
                      "per_episode": {m: {str(k): round(v, 5) for k, v in p.items()} for m, p in per.items()}})
        miss += run_with_attempts(jobs(kept, sizes=(32,)), client, proc, a.parallel)
    else:
        ok, why = predictions_registered()
        if not ok:
            raise SystemExit(f"test stage refused: {why}")
        pred = json.loads(PREDICTIONS.read_text())
        models = pred["test_models"]
        per = projections(models)
        step = budget_test(ledger_total(), per, models)
        print(f"predictions registered in {why}; test models {models}; budget rule before the test stage: step {step}",
              flush=True)
        ledger_write({"row": "budget", "stage": "test", "step": step, "spent": round(ledger_total(), 4),
                      "per_episode": {m: {str(k): round(v, 5) for k, v in p.items()} for m, p in per.items()},
                      "predictions_commit": why, "test_models": models})
        if step is None:
            raise SystemExit("no step of the budget rule fits")
        miss = run_with_attempts(test_jobs(step, models), client, proc, a.parallel)
    print(f"{a.cmd} done; missing cells: {miss}; ledger ${ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
