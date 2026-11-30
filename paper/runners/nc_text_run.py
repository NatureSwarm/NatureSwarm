#!/usr/bin/env python3
"""Run the pre-registered text-based team task (registrations/prereg_text_task.md).

Task: textenv/cases.py (generator, layout, solver); designs: textenv/team.py (coordinator, board, neighbour, threshold,
solitary). Sizes N = 4, 8, 16, 32, 64 agents (K = N cases, 6 documents per agent); task instances 0-5 (seeds 0-2 with
two task sets each), each 64 cases per size (64 / N teams). Models: Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite,
gpt-oss 20B (the span study's routes and reasoning settings); Gemini 4 Argon by the budget rule (stages S2-S4).

Episodes: experiments/nc/text_task/episodes/<model>/<design>/n<N>/i<inst>_t<team>.json (an existing file is never
rerun) with per-case rows and per-call rows [agent, round, prompt tokens, output tokens with thinking, finish reason,
cached, latency s, reply budget, cases]; replies go next to it in .logs.jsonl.gz (kept out of git). Spend ledger:
experiments/nc/text_task/spend.jsonl (one row per episode, failed attempt and process); in-flight reserves in
experiments/nc/text_task/held/<proc>.json. The runner prints no accuracy.

  python3 scripts/nc_text_run.py dry                       # rule-based dry run (no call): prompts, calls, ceilings
  python3 scripts/nc_text_run.py project                   # cost projections and the budget rule
  python3 scripts/nc_text_run.py plan --stage S1
  python3 scripts/nc_text_run.py run --stage S1 --models gemini-2.5-flash-lite --parallel 8 --concurrency 8
  python3 scripts/nc_text_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import gzip
import json
import os
import shutil
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))

from natureswarm.textenv import cases as TC  # noqa: E402
from natureswarm.textenv import team as TT  # noqa: E402

OUT = ROOT / "experiments/nc/text_task"
EP = OUT / "episodes"
LEDGER = OUT / "spend.jsonl"
HELD = OUT / "held"
DRY = OUT / "dry_run.json"
HARD_CAP = 80.0                        # US$ of live API spend, this study in all
CEILING = 76.0                         # no episode starts if ledger + every process's reserves + its reserve exceed this
GUARD_MARGIN = 0.5                     # live guard: no call starts once ledger + in-flight spend > HARD_CAP - this
MIN_FREE_GB = 2.0                      # no episode starts while the disk has less free space (waits)

CHEAP = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b"]   # the span study's models
ARGON = TT.ARGON                       # or/google/gemini-4-argon
ARGON_PRICE = (2.0, 10.0)              # US$ per million input / output tokens (reasoning billed as output)
DESIGNS = list(TT.DESIGNS)
SIZES = list(TC.SIZES)
INSTANCES = list(TC.INSTANCES)
ATTEMPTS = 8
TRANSIENT = ("HTTP 403", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "giving up after", "Timeout",
             "ConnectionError", "RemoteDisconnected", "SSLError", "ProxyError", "ChunkedEncodingError")
# assumed output tokens per call (visible and reasoning) for the projection: (mean, high)
OUT_LOCAL = {"cheap": (300, 700), "argon": (900, 2000)}
OUT_COORD = {"cheap": (300, 90), "argon": (1000, 250)}       # base + per case (mean); high = 2 x mean


# ----------------------------------------------------------------------------- jobs
def jobs(designs=None, models=None, sizes=None, insts=None) -> list:
    return [(d, m, n, i, t) for m in (models or CHEAP) for d in (designs or DESIGNS) for n in (sizes or SIZES)
            for i in (insts if insts is not None else INSTANCES) for t in TC.teams_for(n, i)]


def stage_jobs(stage: str) -> list:
    """S1 the main grid; S2 the Argon coordinator with 64 agents; S3 the Argon coordinator with 32, 16, 8 and 4 agents
    (run from the largest size down, each only if the rule allows); S4 Argon neighbour exchange with 64 agents."""
    if stage == "S1":
        return jobs()
    if stage == "S2":
        return jobs(["coordinator"], [ARGON], [64])
    if stage.startswith("S3"):
        sz = [int(stage.split("-")[1])] if "-" in stage else [32, 16, 8, 4]
        return jobs(["coordinator"], [ARGON], sz)
    if stage == "S4":
        return jobs(["neighbour"], [ARGON], [64])
    raise ValueError(stage)


def path(job) -> Path:
    d, m, n, i, t = job
    return EP / m.replace("/", "_") / d / f"n{n}" / f"i{i}_t{t}.json"


def done(job) -> bool:
    return path(job).exists()


# ----------------------------------------------------------------------------- prices
def list_cost(model: str, prompt_tokens: float, output_tokens: float) -> float:
    if model == ARGON:
        p = ARGON_PRICE
    else:
        from natureswarm.llm import PRICES_PER_M
        p = PRICES_PER_M[model]
    return (prompt_tokens * p[0] + output_tokens * p[1]) / 1e6


# ----------------------------------------------------------------------------- one episode
def episode(job, client, policy=None, write: bool = True) -> dict:
    p = path(job)
    if write and p.exists():
        return json.loads(p.read_text())
    d, m, n, i, t = job
    team = TC.make_team(n, i, t)
    caller = TT.Caller(client, m, workers=16, policy=policy)
    rec = TT.run_episode(team, d, m, caller)
    C = rec["calls"]
    rec["list_usd"] = round(list_cost(m, sum(c[2] for c in C), sum(c[3] for c in C)), 6) if policy is None else 0.0
    rec["engine"] = {"temperature": TT.TEMPERATURE, "thinking": TT.thinking(m) if policy is None else None,
                     "budget_base": TT.ARGON_BASE if m == ARGON else TT.BUDGET_BASE,
                     "budget_per_case": TT.BUDGET_PER_CASE}
    if not write:
        return rec
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    with gzip.open(str(p.with_suffix("")) + ".logs.jsonl.gz", "wt") as fh:
        for row in caller.log:
            fh.write(json.dumps(row) + "\n")
    tmp.rename(p)
    return rec


# ----------------------------------------------------------------------------- ledger and reserves
_lock = threading.Lock()


def ledger_rows(p: Path = None) -> list:
    p = p or LEDGER
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def ledger_total(p: Path = None) -> float:
    return sum(float(r.get("api_usd", 0.0)) for r in ledger_rows(p) if r.get("row") in ("episode", "failed_attempt"))


def ledger_write(row: dict, p: Path = None):
    p = p or LEDGER
    with _lock:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a") as fh:
            fh.write(json.dumps(dict(row, t=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))) + "\n")


def held_total(held: Path = None) -> float:
    held = held or HELD
    tot = 0.0
    for f in held.glob("*.json") if held.exists() else []:
        try:
            tot += float(json.loads(f.read_text()).get("usd", 0.0))
        except (json.JSONDecodeError, OSError):
            continue
    return tot


class SpendCap(RuntimeError):
    pass


_LIVE = set()
_LEDGER_CACHE = {"t": 0.0, "usd": 0.0}


def _ledger_cached(every: float = 15.0) -> float:
    now = time.time()
    if now - _LEDGER_CACHE["t"] > every:
        _LEDGER_CACHE.update(t=now, usd=ledger_total())
    return _LEDGER_CACHE["usd"]


class Spend:
    """Client wrapper for one attempt at an episode: the API spend of its uncached calls; a live guard stops new calls
    once the ledger total plus this process's spend in flight exceeds HARD_CAP - GUARD_MARGIN. It changes no call."""

    def __init__(self, client):
        self.client, self.stats = client, client.stats
        self.api, self.calls = 0.0, 0
        self._lk = threading.Lock()

    def generate(self, model, user, system=None, **kw):
        live = sum(w.api for w in list(_LIVE))
        if _ledger_cached() + live > HARD_CAP - GUARD_MARGIN:
            raise SpendCap(f"hard-cap guard: ledger ${_ledger_cached():.2f} + in flight ${live:.2f}")
        r = self.client.generate(model, user, system, **kw)
        if not r.cached:
            with self._lk:
                self.api += float(r.cost_usd)
                self.calls += 1
        return r


def free_gb() -> float:
    return shutil.disk_usage("/").free / 1e9


def make_client(concurrency: int = 8):
    from natureswarm.llm import LLMClient
    return LLMClient(max_concurrency=concurrency, timeout_s=600, max_retries=30)


# ----------------------------------------------------------------------------- projections
def _dry():
    return json.loads(DRY.read_text())


def project_job(job, dry=None) -> tuple:
    """(mean, high) list price of one episode from the dry run: prompt characters / 4 per token; output tokens per call
    as OUT_LOCAL / OUT_COORD; the threshold design's 'high' assumes three calls per agent."""
    dry = dry or _dry()
    d, m, n, i, t = job
    row = dry["episodes"][f"{d}|{n}"]
    tier = "argon" if m == ARGON else "cheap"
    pin_call = row["chars_per_call"] / 4.0
    if d == "coordinator":
        o_mean = OUT_COORD[tier][0] + OUT_COORD[tier][1] * n
        mean = list_cost(m, pin_call, o_mean)
        high = list_cost(m, pin_call, 2 * o_mean)
        return mean, max(high, mean)
    calls_mean = row["calls_oracle"]
    calls_high = row["calls_max"]
    mean = list_cost(m, calls_mean * pin_call, calls_mean * OUT_LOCAL[tier][0])
    high = list_cost(m, calls_high * row["chars_per_call_max"] / 4.0, calls_high * OUT_LOCAL[tier][1])
    return mean, high


def projection(stage: str, dry=None) -> dict:
    dry = dry or _dry()
    js = [j for j in stage_jobs(stage) if not done(j)]
    mean = sum(project_job(j, dry)[0] for j in js)
    high = sum(project_job(j, dry)[1] for j in js)
    by = defaultdict(lambda: [0.0, 0.0])
    for j in js:
        a, b = project_job(j, dry)
        by[j[1]][0] += a
        by[j[1]][1] += b
    return {"episodes": len(js), "mean": mean, "high": high, "by_model": {k: [round(v[0], 3), round(v[1], 3)]
                                                                         for k, v in by.items()}}


def project():
    dry = _dry()
    led = ledger_total()
    out = {"ledger": round(led, 4)}
    prior_high = 0.0
    for st in ("S1", "S2", "S3-32", "S3-16", "S3-8", "S3-4", "S4"):
        p = projection(st, dry)
        allowed = led + prior_high + 1.25 * p["mean"] <= CEILING
        out[st] = {**{k: (round(v, 3) if isinstance(v, float) else v) for k, v in p.items()},
                   "rule": round(led + prior_high + 1.25 * p["mean"], 3), "allowed": allowed}
        if allowed:
            prior_high += p["high"]
    print(json.dumps(out, indent=1))
    return out


# ----------------------------------------------------------------------------- running
def reserve(job, dry) -> float:
    return 1.5 * project_job(job, dry)[0]


def run(jobs_: list, client, cap: float, parallel: int = 8, proc: str = "run", stage: str = "", sleep=time.sleep) -> tuple:
    """Episodes start only if the ledger total, the reserves of every process in flight (held/) and their own reserve
    stay at or below min(cap, CEILING), and while the disk has at least MIN_FREE_GB free. A failed attempt (API error) is
    logged with its spend and rerun after a pause (its calls come from the cache)."""
    dry = _dry()
    st = {"reserved": 0.0, "ran": 0}
    lk = threading.Lock()
    hf = HELD / f"{proc}.json"

    def write_held():
        HELD.mkdir(parents=True, exist_ok=True)
        hf.write_text(json.dumps({"usd": round(st["reserved"], 4), "pid": os.getpid()}))

    def one(j):
        if done(j):
            return None
        hold = reserve(j, dry)
        top = min(cap, CEILING, HARD_CAP)
        waited = 0.0
        while True:
            with lk:
                paid = ledger_total()
                spent = paid + held_total()
                if spent + hold <= top and free_gb() >= MIN_FREE_GB:
                    st["reserved"] += hold
                    write_held()
                    break
                if paid + st["reserved"] + hold > top or waited >= 4 * 3600:
                    raise SpendCap(f"cap ${top:.2f}: ${paid:.3f} spent, ${spent - paid:.2f} held")
            if free_gb() < MIN_FREE_GB:
                print(f"[{proc}] disk free {free_gb():.1f} GB < {MIN_FREE_GB} GB: waiting", flush=True)
            sleep(30.0)
            waited += 30.0
        rec = None
        try:
            for attempt in range(ATTEMPTS):
                w = Spend(client)
                _LIVE.add(w)
                try:
                    rec = episode(j, w)
                    break
                except Exception as e:  # noqa: BLE001 - log the attempt, retry transient API errors
                    msg = f"{type(e).__name__}: {str(e)[:300]}"
                    ledger_write({"row": "failed_attempt", "study": "text", "stage": stage, "proc": proc,
                                  "job": list(j), "attempt": attempt, "api_usd": round(w.api, 6), "error": msg})
                    if isinstance(e, SpendCap) or attempt + 1 >= ATTEMPTS or not any(x in msg for x in TRANSIENT):
                        raise
                    pause = min(900.0, 60.0 * 2 ** attempt)
                    print(f"[{proc}] {j} attempt {attempt} failed ({msg[:120]}); retry in {pause:.0f}s", flush=True)
                    sleep(pause)
                finally:
                    _LIVE.discard(w)
        finally:
            with lk:
                st["reserved"] -= hold
                write_held()
        C = rec["calls"]
        pin, pout = sum(c[2] for c in C), sum(c[3] for c in C)
        api = rec["api"]["cost_usd"]
        with lk:
            st["ran"] += 1
        ledger_write({"row": "episode", "study": "text", "stage": stage, "proc": proc, "model": j[1], "design": j[0],
                      "n": j[2], "inst": j[3], "team": j[4], "api_usd": round(api, 6), "list_usd": rec["list_usd"],
                      "calls": len(C), "prompt_tokens": pin, "output_tokens": pout,
                      "truncated": sum(1 for c in C if c[4] in ("MAX_TOKENS", "length")), "wall_s": rec["wall_s"]})
        print(f"[{proc}] {j[1]} {j[0]} N={j[2]} i{j[3]} t{j[4]} calls={len(C)} api=${api:.4f} list=${rec['list_usd']:.4f} "
              f"wall={rec['wall_s']}s ledger=${ledger_total():.3f}", flush=True)
        return rec

    jobs_ = sorted(jobs_, key=lambda j: (-j[2], DESIGNS.index(j[0]), j[1], j[3], j[4]))     # the largest teams first
    fails = 0
    try:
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
    finally:
        if hf.exists():
            hf.unlink()
    snap = client.stats.snapshot()["total"]
    ledger_write({"row": "process", "study": "text", "stage": stage, "proc": proc, "episodes_run": st["ran"],
                  "failed": fails, "client_api_usd": round(float(snap.get("api_cost_usd", 0.0)), 6),
                  "client_calls": snap.get("calls", 0), "client_cache_hits": snap.get("cache_hits", 0),
                  "client_prompt_tokens": snap.get("prompt_tokens", 0),
                  "client_output_tokens": snap.get("output_tokens", 0),
                  "client_reasoning_tokens": snap.get("thought_tokens", 0)})
    return st, fails


# ----------------------------------------------------------------------------- dry run (no model call)
def dry(out: Path = DRY) -> dict:
    """Every design, size, instance and team with the oracle policy (answers from the reliable documents it reads; the
    threshold agent asks while they do not settle its case) and with random answers: calls and prompt characters per
    episode, the information ceiling of each design, and checks of the layout. No model is called."""
    res = {"episodes": {}, "ceiling": {}, "random": {}, "heuristic": {}, "layout": {}}
    for n in SIZES:
        layout = Counter()
        heur = Counter()
        for i in INSTANCES:
            for t in TC.teams_for(n, i):
                team = TC.make_team(n, i, t)
                for c in team.cases:
                    layout["cases"] += 1
                    layout["far"] += int(c.far)
                    layout["union_ok"] += int(TC.sufficient(c, team.docs))
                    layout["single_agent_sufficient"] += int(any(TC.sufficient(c, team.held(a)) for a in range(n)))
                    for r in (0, 1, 2):
                        layout[f"radius{r}_sufficient"] += int(TC.sufficient(c, TC.visible(team, c.idx, r)))
                    for least in (False, True):
                        heur["least" if least else "most"] += int(TT.mention_heuristic(team, c.idx, least) == c.culprit)
                layout["docs_per_agent_ok"] += int(all(len(team.held(a)) == TC.DOCS_PER_AGENT for a in range(n)))
                layout["teams"] += 1
        res["layout"][str(n)] = dict(layout)
        res["heuristic"][str(n)] = {k: v / layout["cases"] for k, v in heur.items()}
        for d in DESIGNS:
            agg = Counter()
            for i in INSTANCES:
                for t in TC.teams_for(n, i):
                    for pol_name, pol in (("oracle", TT.oracle_policy(0)), ("random", TT.random_policy(0))):
                        rec = episode((d, "dry", n, i, t), None, policy=pol, write=False)
                        C = rec["calls"]
                        agg[f"{pol_name}_correct"] += sum(r["correct"] for r in rec["cases"])
                        if pol_name == "oracle":
                            agg["episodes"] += 1
                            agg["cases"] += n
                            agg["calls"] += len(C)
                            agg["chars"] += sum(c[2] for c in C) * 4
                            agg["chars_max"] = max(agg["chars_max"], max(c[2] for c in C) * 4)
                            agg["sufficient"] += sum(r["sufficient"] for r in rec["cases"])
            calls_max = n * (TT.RADIUS + 1) if d == "threshold" else (1 if d == "coordinator" else n)
            res["episodes"][f"{d}|{n}"] = {
                "episodes": agg["episodes"], "calls_oracle": agg["calls"] / agg["episodes"], "calls_max": calls_max,
                "chars_per_call": agg["chars"] / agg["calls"], "chars_per_call_max": agg["chars_max"]}
            res["ceiling"][f"{d}|{n}"] = agg["oracle_correct"] / agg["cases"]
            res["random"][f"{d}|{n}"] = agg["random_correct"] / agg["cases"]
            res["episodes"][f"{d}|{n}"]["sufficient_share"] = agg["sufficient"] / agg["cases"]
            print(d, n, res["episodes"][f"{d}|{n}"], "ceiling", round(res["ceiling"][f"{d}|{n}"], 3), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    return res


def status():
    rows = ledger_rows()
    print(f"ledger ${ledger_total():.3f} (episodes {sum(1 for r in rows if r.get('row') == 'episode')}, failed attempts "
          f"{sum(1 for r in rows if r.get('row') == 'failed_attempt')}); held ${held_total():.3f}; disk {free_gb():.1f} GB free")
    for st in ("S1", "S2", "S3", "S4"):
        js = stage_jobs(st)
        c = Counter((j[1], j[0]) for j in js if done(j))
        tot = Counter((j[1], j[0]) for j in js)
        print(st, f"{sum(c.values())}/{len(js)}", {f"{m.split('/')[-1]}|{d}": f"{c[(m, d)]}/{v}" for (m, d), v in tot.items()})


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "project", "plan", "run", "status"])
    ap.add_argument("--stage", default="S1")
    ap.add_argument("--models", default="")
    ap.add_argument("--designs", default="")
    ap.add_argument("--sizes", default="")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--cap", type=float, default=CEILING)
    ap.add_argument("--proc", default="")
    a = ap.parse_args()
    if a.cmd == "dry":
        dry()
        return
    if a.cmd == "project":
        project()
        return
    if a.cmd == "status":
        status()
        return
    js = stage_jobs(a.stage)
    if a.models:
        js = [j for j in js if j[1] in a.models.split(",")]
    if a.designs:
        js = [j for j in js if j[0] in a.designs.split(",")]
    if a.sizes:
        js = [j for j in js if j[2] in [int(x) for x in a.sizes.split(",")]]
    left = [j for j in js if not done(j)]
    if a.cmd == "plan":
        print(f"{len(js)} episodes planned, {len(js) - len(left)} done, {len(left)} to run")
        for k, v in sorted(Counter((j[1], j[0], j[2]) for j in left).items()):
            print(f"  {k[0]:28s} {k[1]:12s} N={k[2]:3d} {v}")
        return
    if free_gb() < MIN_FREE_GB:
        raise SystemExit(f"disk free {free_gb():.1f} GB < {MIN_FREE_GB} GB")
    proc = a.proc or f"{a.stage}-{os.getpid()}"
    client = make_client(a.concurrency)
    t0 = time.time()
    st, fails = run(left, client, a.cap, parallel=a.parallel, proc=proc, stage=a.stage)
    print(f"[{proc}] done {st['ran']}, failed {fails}, {time.time() - t0:.0f}s, ledger ${ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
