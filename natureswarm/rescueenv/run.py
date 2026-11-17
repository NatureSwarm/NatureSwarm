"""Run a grid of RescueEnv episodes (mission x organization x model x seed), in parallel, with resume.

  python -m natureswarm.rescueenv.run --missions all --orgs main --models gemini-2.5-flash-lite --seeds 0,1,2 \
      --out results/rescue_main --parallel 32 --concurrency 100
  python -m natureswarm.rescueenv.run --models classic --orgs all --seeds 0-9 --out results/rescue_classic --processes 4
Each episode writes <out>/<model>/<mission>/<org>/s<seed>.json and a decision log *.logs.jsonl next to it (the
LLM's replies, and the prompts of the first decisions so that they can be inspected). Model "classic" uses the
rule-based policies of rescueenv/classic.py (no LLM calls); "random" picks options at random.
The robustness missions run with --missions robust (or by name), the iterated designs with --orgs variants (or by name):
  python -m natureswarm.rescueenv.run --missions robust --orgs main,variants --models gemini-2.5-flash-lite --seeds 0-2 \
      --out results/rescue_robust
Language-model episodes also store calls_log: [tick, agent (-1 = coordinator), input tokens, output tokens with
thinking, latency in s, cached] for every call.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

from natureswarm.natureenv.common import DecisionEngine

from .missions import ALL_MISSIONS, FAMILIES, MISSIONS, ROBUST_MISSIONS, make
from .orgs import KNOCKOUTS, MAIN_ORGS, ORGS, VARIANTS

PROMPT_SAMPLES = 12          # prompts stored in the log for inspection (first decisions of the episode)
MAX_OUTPUT = 700             # reply budget: Gemini 2.5 Flash-Lite sometimes spends ~330 hidden thinking tokens even with
                             # a thinking budget of 0, which left an empty reply under the NatureEnv budget of 350


class RetryEmpty:
    """Client wrapper (opt-in, --retry-empty): when a reply has no text, ask again with another seed, up to twice,
    and charge every attempt's tokens and cost to the returned reply. Gemini 2.5 Flash-Lite sometimes returns a
    thought-only reply with no text even with a thinking budget of 0 (about 5% of calls in the main grid, more for
    some organizations than others). The main grid ran without this wrapper."""

    def __init__(self, client, tries: int = 2):
        self.client, self.tries = client, tries
        self.stats = client.stats

    def generate(self, model, user, system=None, **kw):
        r = self.client.generate(model, user, system, **kw)
        for k in range(self.tries):
            if r.text.strip():
                break
            kw2 = dict(kw, seed=(kw.get("seed", 0) + 7919 * (k + 1)) % (2 ** 31))
            r2 = self.client.generate(model, user, system, **kw2)
            r2.prompt_tokens += r.prompt_tokens
            r2.output_tokens += r.output_tokens
            r2.thought_tokens += r.thought_tokens
            r2.cost_usd += r.cost_usd
            r = r2
        return r


class CallLog:
    """Per-episode client wrapper that records every call (tick, agent, tokens, latency, cache hit); it changes
    nothing about the call."""

    def __init__(self, client):
        self.client, self.stats, self.rows = client, client.stats, []
        self._lock = threading.Lock()

    def generate(self, model, user, system=None, **kw):
        r = self.client.generate(model, user, system, **kw)
        m = re.match(r"Tick (\d+) of", user or "")
        a = re.match(r"You are drone (\d+) of", system or "")
        with self._lock:
            self.rows.append([int(m.group(1)) if m else -1, int(a.group(1)) if a else -1, int(r.prompt_tokens),
                              int(r.output_tokens + r.thought_tokens), round(float(r.latency_s), 3), int(bool(r.cached))])
        return r


def random_policy(d, rng):
    """Uniformly random option and fields (as natureenv.run.random_policy)."""
    out = {"decision": rng.randint(1, d.n_options), "parsed": True}
    for f in d.fields:
        if f != "DECISION":
            out[f.lower()] = float(rng.randint(0, 10))
    if d.want_message:
        out["message"] = "random agent"
    return out


def thinking_for(model: str):
    """Reasoning setting per model: gpt-oss needs a reasoning effort (low, as in NatureEnv); Gemini 2.5 Flash-Lite is
    asked for no thinking (budget 0); other models keep their default."""
    if "gpt-oss" in model:
        return "low"
    if model.startswith("gemini-2.5"):
        return 0
    return None


def episode_path(out_dir, model, mission, org, seed) -> Path:
    return Path(out_dir) / model.replace("/", "_") / mission / org / f"s{seed}.json"


def thinking_arg(s: str):
    """--thinking: "auto" (thinking_for), "default" (no reasoning field), an effort name, or an integer budget."""
    if s == "auto":
        return "auto"
    if s == "default":
        return None
    return int(s) if s.lstrip("-").isdigit() else s


def episode(mission, org_name, model, seed, out_dir, client=None, temperature=0.7, policy=None, keep_trace=True,
            max_output_tokens=None, thinking="auto"):
    path = episode_path(out_dir, model, mission, org_name, seed)
    if path.exists():
        return json.loads(path.read_text())
    if model == "classic" and policy is None:
        from .classic import classic_policy
        policy = classic_policy
    elif model == "random" and policy is None:
        policy = random_policy
    samples = []

    def recorder(d, rng):
        out = policy(d, rng)
        if len(samples) < PROMPT_SAMPLES:
            samples.append({"agent": d.agent, "tick": d.tick, "system": d.system, "prompt": d.prompt, "out": dict(out)})
        return out

    calls = CallLog(client) if client is not None and policy is None else None
    eng = DecisionEngine(calls or client, model, temperature=temperature, policy=recorder if policy else None, base_seed=seed,
                         thinking=thinking_for(model) if thinking == "auto" else thinking,
                         max_output_tokens=max_output_tokens or MAX_OUTPUT)
    if policy is None:                        # LLM: keep the first prompts as well
        orig = eng.run

        def run(decisions):
            for d in decisions:
                if len(samples) < PROMPT_SAMPLES:
                    samples.append({"agent": d.agent, "tick": d.tick, "system": d.system, "prompt": d.prompt})
            return orig(decisions)
        eng.run = run
    t0 = time.time()
    m = make(mission, ORGS[org_name], eng, seed)
    res = m.run()
    if not keep_trace:
        res.pop("trace", None)
    rec = {"mission": mission, "family": ALL_MISSIONS[mission].family, "org": org_name, "model": model, "seed": seed,
           "result": res, "llm": eng.stats(), "wall_s": round(time.time() - t0, 1)}
    if calls is not None:
        rec["calls_log"] = sorted(calls.rows)
    if (max_output_tokens or MAX_OUTPUT) != MAX_OUTPUT or thinking != "auto":   # non-default budget or reasoning
        rec["engine"] = {"max_output_tokens": eng.max_output_tokens, "thinking": eng.thinking}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    with open(path.with_suffix(".logs.jsonl"), "w") as fh:
        for row in samples:
            fh.write(json.dumps({"sample": True, **row}) + "\n")
        for row in eng.log:
            fh.write(json.dumps(row) + "\n")
    tmp.rename(path)
    return rec


def _job(args):
    mission, org, model, seed, out = args
    r = episode(mission, org, model, seed, out)
    return {"mission": mission, "org": org, "model": model, "seed": seed, "score": r["result"]["score"],
            "calls": r["llm"]["calls"], "parse_failures": r["llm"]["parse_failures"],
            "violations": r["result"]["audit"]["violations"]}


def seeds_arg(s: str) -> list:
    if "-" in s and "," not in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--missions", default="all", help="all (the eight default missions), a family name, robust, or comma-separated mission names")
    ap.add_argument("--orgs", default="main", help="main, knockouts, all, variants, or comma-separated (groups and names can be mixed)")
    ap.add_argument("--models", default="gemini-2.5-flash-lite")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="results/rescue_main")
    ap.add_argument("--parallel", type=int, default=32, help="episodes run at the same time (LLM models)")
    ap.add_argument("--processes", type=int, default=4, help="worker processes for classic and random")
    ap.add_argument("--concurrency", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--retry-empty", action="store_true", help="ask again when a reply has no text (off in the main grid)")
    ap.add_argument("--max-output-tokens", type=int, default=MAX_OUTPUT, help="reply budget per call, thinking included")
    ap.add_argument("--thinking", type=thinking_arg, default="auto",
                    help="auto (thinking_for), default, none/minimal/low/medium/high, or a token budget")
    a = ap.parse_args()
    if a.missions == "all":
        missions = list(MISSIONS)
    elif a.missions in FAMILIES:
        missions = [m for m, c in MISSIONS.items() if c.family == a.missions]
    elif a.missions == "robust":
        missions = list(ROBUST_MISSIONS)
    else:
        missions = a.missions.split(",")
    groups = {"main": MAIN_ORGS, "knockouts": KNOCKOUTS, "all": MAIN_ORGS + KNOCKOUTS, "variants": VARIANTS}
    orgs = [o for g in a.orgs.split(",") for o in groups.get(g, [g])]
    models = a.models.split(",")
    jobs = [(m, o, md, s) for md in models for m in missions for o in orgs for s in seeds_arg(a.seeds)]
    random.Random(0).shuffle(jobs)
    t0 = time.time()
    done = failed = 0
    if all(md in ("classic", "random") for md in models):
        with ProcessPoolExecutor(max_workers=a.processes) as ex:
            futs = {ex.submit(_job, (m, o, md, s, a.out)): (m, o, md, s) for m, o, md, s in jobs}
            for f in as_completed(futs):
                try:
                    r = f.result()
                    done += 1
                    if done % 50 == 0 or done == len(jobs):
                        print(f"[{done}/{len(jobs)}] {time.time() - t0:.0f}s last={r}", flush=True)
                except Exception as e:
                    failed += 1
                    print("FAILED", futs[f], type(e).__name__, str(e)[:300], flush=True)
        print(f"done {done}, failed {failed}, {time.time() - t0:.0f}s", flush=True)
        return
    from natureswarm.llm import LLMClient
    client = LLMClient(max_concurrency=a.concurrency, timeout_s=120, max_retries=10)
    if a.retry_empty:
        client = RetryEmpty(client)
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(episode, m, o, md, s, a.out, client, a.temperature, None, True, a.max_output_tokens,
                          a.thinking): (m, o, md, s) for m, o, md, s in jobs}
        for f in as_completed(futs):
            try:
                r = f.result()
                done += 1
                if done % 10 == 0 or done == len(jobs):
                    tot = client.stats.snapshot()["total"]
                    print(f"[{done}/{len(jobs)}] {time.time() - t0:.0f}s last={r['mission']}/{r['org']}/{r['model']} "
                          f"score={r['result']['score']:.3f} calls={r['llm']['calls']} cost so far "
                          f"${tot.get('cost_usd', 0):.3f}", flush=True)
            except Exception as e:
                failed += 1
                print("FAILED", futs[f], type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
    print(f"done {done}, failed {failed}, {time.time() - t0:.0f}s; llm {json.dumps(client.stats.snapshot()['total'])}",
          flush=True)


if __name__ == "__main__":
    main()
