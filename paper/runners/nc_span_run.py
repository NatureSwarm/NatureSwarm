#!/usr/bin/env python3
"""Run the pre-registered span-of-control study (registrations/prereg_span.md).

RescueEnv (rescueenv/span.py): worlds simple and complex, N = 8, 16, 32, 64, 128 drones (N / 8 districts), the base
station network reaching every drone; designs solitary, hierarchy (coordinator), hierarchy2 (two-level coordinator),
bee, roost-v1, threshold2-v2 and router-v2. NatureEnv (natureenv/span.py): nest-k7 and nest-k28 (nest-site selection
with 7 or 28 cavities) and forage-wide (patches growing with the colony), N = 10, 30, 100; designs solitary,
hierarchy-wide, hierarchy2, bee, roost-v3. Models: Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B; seeds 0-2.

Episodes go to experiments/nc/span/<env>/<model>/<cell>/<design>/s<seed>.json (an existing file is never rerun) with
per-call rows "calls": [batch, tick, agent, input tokens, output tokens with thinking, finish reason, cached, latency
s, reply budget] and the API spend of uncached calls; the decision log (replies, first prompts) goes next to it
(.logs.jsonl). Engine settings are those of the standard runners: RescueEnv as rescueenv/run.py (700-token replies,
Gemini 2.5 Flash-Lite without thinking, gpt-oss low effort), NatureEnv as the scaling study (350-token replies).

  python3 scripts/nc_span_run.py plan [--stage pilot|main]
  python3 scripts/nc_span_run.py run --stage pilot --parallel 24
  python3 scripts/nc_span_run.py run --models gemini-2.5-flash-lite --parallel 24 --max-spend 20
  python3 scripts/nc_span_run.py dry          # rule-based dry run of every cell: calls and prompt characters
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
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

from natureswarm.natureenv import span as NS  # noqa: E402
from natureswarm.natureenv.common import DecisionEngine, stable_seed  # noqa: E402
from natureswarm.rescueenv import span as RS  # noqa: E402

OUT = ROOT / "experiments/nc/span"
MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b"]
SEEDS = [0, 1, 2]
RESCUE_WORLDS = ["simple", "complex"]
NATURE_MISSIONS = ["nest-k7", "nest-k28", "forage-wide"]
PROMPT_SAMPLES = 12


# ----------------------------------------------------------------------------- jobs
def rescue_jobs(models=None, worlds=None, sizes=None, designs=None, seeds=None) -> list:
    return [("rescue", w, n, d, m, s) for m in (models or MODELS) for w in (worlds or RESCUE_WORLDS)
            for n in (sizes or RS.SIZES) for d in (designs or RS.DESIGNS) for s in (seeds or SEEDS)]


def nature_jobs(models=None, missions=None, sizes=None, designs=None, seeds=None) -> list:
    return [("nature", w, n, d, m, s) for m in (models or MODELS) for w in (missions or NATURE_MISSIONS)
            for n in (sizes or NS.SIZES) for d in (designs or NS.DESIGNS) for s in (seeds or SEEDS)]


def pilot_jobs() -> list:
    """The pre-registered pilot: seed 0 at the largest size of every arm with Gemini 2.5 Flash-Lite; for the two other
    models the complex world with 32 drones (every design) and the two coordinators with 128 drones."""
    other = ["gemini-3.1-flash-lite", "or/openai/gpt-oss-20b"]
    return (rescue_jobs(["gemini-2.5-flash-lite"], sizes=[128], seeds=[0])
            + rescue_jobs(other, worlds=["complex"], sizes=[32], seeds=[0])
            + rescue_jobs(other, worlds=["complex"], sizes=[128], designs=["hierarchy", "hierarchy2"], seeds=[0])
            + nature_jobs(["gemini-2.5-flash-lite"], missions=["nest-k28", "forage-wide"], sizes=[100], seeds=[0]))


def budget_rule_jobs(step: int) -> list:
    """The grid after reduction step `step` of the pre-registered budget rule (0 = the full grid)."""
    js = rescue_jobs() + nature_jobs()
    out = []
    for j in js:
        env, w, n, d, m, s = j
        g31 = m == "gemini-3.1-flash-lite"
        if step >= 1 and env == "nature" and w == "forage-wide" and g31:
            continue
        if step >= 2 and env == "nature" and w.startswith("nest") and g31 and n == 100:
            continue
        if step >= 3 and env == "rescue" and g31 and n == 128 and s > 0:
            continue
        if step >= 4 and env == "rescue" and g31 and n == 128:
            continue
        if step >= 5 and env == "rescue" and m == "gemini-2.5-flash-lite" and n == 128 and s > 1:
            continue
        out.append(j)
    return out


def path(job) -> Path:
    env, w, n, d, m, s = job
    cell = f"{w}-{n}" if env == "rescue" else f"{w}-n{n}"
    return OUT / env / m.replace("/", "_") / cell / d / f"s{s}.json"


def done(job) -> bool:
    return path(job).exists()


# ----------------------------------------------------------------------------- recording engine
class CallRec:
    """Per-episode client wrapper: one row per call [batch, tick, agent, input tokens, output tokens with thinking,
    finish reason, cached, latency s, reply budget] and the API spend of uncached calls. It changes nothing about the
    call."""

    def __init__(self, client):
        self.client, self.stats, self.rows = client, client.stats, []
        self.batch, self.tick, self.agents = -1, -1, {}
        self.api_cost, self.api_calls, self.cached = 0.0, 0, 0
        self._lock = threading.Lock()

    def generate(self, model, user, system=None, **kw):
        r = self.client.generate(model, user, system, **kw)
        with self._lock:
            self.rows.append([self.batch, self.tick, self.agents.get(kw.get("seed"), 0), int(r.prompt_tokens),
                              int(r.output_tokens + r.thought_tokens), str(r.finish_reason or ""), int(bool(r.cached)),
                              round(float(r.latency_s), 3), int(kw.get("max_output_tokens", 0))])
            if r.cached:
                self.cached += 1
            else:
                self.api_calls += 1
                self.api_cost += float(r.cost_usd)
        return r


class SpanEngine(DecisionEngine):
    """DecisionEngine that keeps per-call records and the first prompts (it changes nothing about the calls)."""

    def __init__(self, client, model, **kw):
        self.rec = CallRec(client) if client is not None else None
        super().__init__(self.rec, model, **kw)
        self.batches = 0
        self.samples = []

    def run(self, decisions: list) -> list:
        if not decisions:
            return []
        for d in decisions:
            if len(self.samples) < PROMPT_SAMPLES or (d.agent < 0 and sum(1 for x in self.samples if x["agent"] < 0) < 3):
                self.samples.append({"agent": d.agent, "tick": d.tick, "system": d.system, "prompt": d.prompt})
        if self.policy is not None or self.rec is None:
            return super().run(decisions)
        self.rec.batch, self.rec.tick = self.batches, decisions[0].tick
        self.rec.agents = {stable_seed(self.base_seed, d.agent, d.tick) % (2 ** 31): d.agent for d in decisions}
        self.batches += 1
        return super().run(decisions)


def engine_settings(env: str, model: str) -> dict:
    if env == "rescue":
        from natureswarm.rescueenv.run import MAX_OUTPUT, thinking_for
        return {"max_output_tokens": MAX_OUTPUT, "thinking": thinking_for(model), "workers": 32}
    return {"max_output_tokens": 350, "thinking": None, "workers": 64}


def episode(job, client, policy=None):
    p = path(job)
    if p.exists():
        return json.loads(p.read_text())
    env, w, n, d, m, s = job
    st = engine_settings(env, m)
    eng = SpanEngine(client if policy is None else None, m, temperature=0.7, base_seed=s, policy=policy, **st)
    t0 = time.time()
    mission = RS.make(w, n, d, eng, s) if env == "rescue" else NS.make(w, d, eng, s, n)
    res = mission.run()
    rec = {"env": env, "world": w, "n": n, "design": d, "model": m, "seed": s, "result": res, "llm": eng.stats(),
           "engine": st, "calls": eng.rec.rows if eng.rec else [],
           "api": ({"cost_usd": round(eng.rec.api_cost, 6), "calls": eng.rec.api_calls, "cached": eng.rec.cached}
                   if eng.rec else None),
           "wall_s": round(time.time() - t0, 1)}
    if policy is not None:
        return rec
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    with open(p.with_suffix(".logs.jsonl"), "w") as fh:
        for row in eng.samples:
            fh.write(json.dumps({"sample": True, **row}) + "\n")
        for row in eng.log:
            fh.write(json.dumps(row, default=str) + "\n")
    tmp.rename(p)
    return rec


# ----------------------------------------------------------------------------- rule-based dry run
def dry_policy(rows):
    from natureswarm.rescueenv.run import random_policy

    def pol(d, rng):
        out = random_policy(d, rng)
        for lab in ("DRONE", "SCOUT", "AGENT", "GROUP"):
            for i in re.findall(rf"^{lab} (\d+): <option number", d.prompt, flags=re.M):
                out[f"{lab.lower()}{i}"] = rng.randint(0 if lab == "GROUP" else 1, d.n_options)
        if "RECOMMEND:" in d.prompt:
            out["recommend"] = rng.randint(0, d.n_options)
        if "FOCUS:" in d.prompt:
            out["focus"] = rng.randint(1, d.n_options)
        rows.append([d.agent, len(d.system) + len(d.prompt),
                     len(re.findall(r"^(?:DRONE|SCOUT|AGENT|GROUP) \d+: <option", d.prompt, flags=re.M))])
        return out
    return pol


def dry(out_path: Path):
    res = {}
    for job in rescue_jobs(models=["dry"], seeds=[0]) + nature_jobs(models=["dry"], seeds=[0]):
        rows = []
        episode(job, None, policy=dry_policy(rows))
        env, w, n, d, m, s = job
        res[f"{env}|{w}|{n}|{d}"] = {"calls": len(rows), "chars": sum(r[1] for r in rows),
                                     "coord_calls": sum(1 for r in rows if r[0] < 0), "orders": sum(r[2] for r in rows)}
        print(env, w, n, d, res[f"{env}|{w}|{n}|{d}"], flush=True)
    out_path.write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "dry"])
    ap.add_argument("--stage", default="main", choices=["pilot", "main"])
    ap.add_argument("--step", type=int, default=0, help="reduction step of the budget rule applied to the main grid")
    ap.add_argument("--env", default="all", choices=["all", "rescue", "nature"])
    ap.add_argument("--models", default="")
    ap.add_argument("--sizes", default="")
    ap.add_argument("--designs", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--parallel", type=int, default=24)
    ap.add_argument("--concurrency", type=int, default=160)
    ap.add_argument("--retries", type=int, default=30)
    ap.add_argument("--max-spend", type=float, default=0.0, help="stop starting episodes once this runner's API spend "
                                                                 "of uncached calls exceeds this many US$ (0 = no cap)")
    a = ap.parse_args()
    if a.cmd == "dry":
        dry(OUT / "dry_run.json")
        return
    js = pilot_jobs() if a.stage == "pilot" else budget_rule_jobs(a.step)
    if a.env != "all":
        js = [j for j in js if j[0] == a.env]
    if a.models:
        js = [j for j in js if j[4] in a.models.split(",")]
    if a.sizes:
        js = [j for j in js if j[2] in [int(x) for x in a.sizes.split(",")]]
    if a.designs:
        js = [j for j in js if j[3] in a.designs.split(",")]
    if a.seeds:
        js = [j for j in js if j[5] in [int(x) for x in a.seeds.split(",")]]
    left = [j for j in js if not done(j)]
    if a.cmd == "plan":
        from collections import Counter
        print(f"{len(js)} episodes planned, {len(js) - len(left)} done, {len(left)} to run")
        for k, v in sorted(Counter((j[0], j[4], j[1], j[2]) for j in left).items()):
            print(f"  {k[0]:7s} {k[1]:24s} {k[2]:12s} N={k[3]:4d} {v}")
        return
    from natureswarm.llm import LLMClient
    client = LLMClient(max_concurrency=a.concurrency, timeout_s=180, max_retries=a.retries)
    random.Random(0).shuffle(left)
    left.sort(key=lambda j: -j[2] * (1.0 if j[0] == "nature" else 1.3))        # largest teams first
    t0, ok, failed = time.time(), 0, 0
    spend = {"api": 0.0}
    lock = threading.Lock()
    stop = threading.Event()

    def run_one(j):
        if stop.is_set():
            return None
        r = episode(j, client)
        with lock:
            spend["api"] += (r.get("api") or {}).get("cost_usd", 0.0)
            if a.max_spend and spend["api"] >= a.max_spend:
                stop.set()
        return r

    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(run_one, j): j for j in left}
        for f in as_completed(futs):
            try:
                r = f.result()
                if r is None:
                    continue
                ok += 1
                tot = client.stats.snapshot()["total"]
                print(f"[{ok}/{len(left)}] {time.time() - t0:.0f}s {futs[f]} score={r['result'].get('score'):.3f} "
                      f"calls={r['llm']['calls']} wall={r['wall_s']}s ep_spend={(r.get('api') or {}).get('cost_usd', 0):.4f} "
                      f"run_spend={spend['api']:.3f} retries={tot.get('retries', 0):.0f}", flush=True)
            except Exception as e:  # noqa: BLE001 - report and continue
                failed += 1
                print("FAILED", futs[f], type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
    print(f"done {ok}, failed {failed}, stopped by the spend cap: {stop.is_set()}, {time.time() - t0:.0f}s; "
          f"api spend ${spend['api']:.3f}; llm {json.dumps(client.stats.snapshot()['total'])}", flush=True)


if __name__ == "__main__":
    main()
