#!/usr/bin/env python3
"""Run the pre-registered realistic-constraint experiment (registrations/prereg_realistic.md).

Each episode runs one mission, design, model and seed under one condition: "ideal" (the standard mission, no
constraints; the paired reference), "realistic" (decision latency and the mesh radio), and the declared sensitivity
conditions "latency" (latency only) and "edge" (slow on-board inference). Missions: rescueenv/realtime.py MISSIONS
(rt-clustered-32, rt-clustered-64, rt-wildfire-32, rt-wildfire-64) and natureenv/realtime.py NE_MISSIONS
(rt-migrate-f10-50). Designs: rescueenv/realtime.py DESIGNS and natureenv/realtime.py NE_DESIGNS (the same nine designs;
'hierarchy-wide' is the coordinator whose reply budget grows with the group, as in the scaling study). Model "classic"
runs the rule-based policies (no calls; a manipulation check of the constraint layer).

Episodes go to experiments/nc/realistic/<condition>/<model>/<mission>/<design>/s<seed>.json (an existing file is never
rerun) with the per-call timing rows [tick, agent, input tokens, output tokens with thinking, simulated seconds] and the
API spend of uncached calls; the decision log goes next to it (.logs.jsonl).

  python3 scripts/nc_realistic_run.py plan
  python3 scripts/nc_realistic_run.py run --seeds 0 --models gemini-2.5-flash-lite --conds realistic   # pilot
  python3 scripts/nc_realistic_run.py run --parallel 24
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import random
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))

from natureswarm.natureenv.realtime import CONDITIONS, NE_DESIGNS, NE_MISSIONS, TimedEngine, make_migrate  # noqa: E402
from natureswarm.rescueenv import realtime as rrt  # noqa: E402

OUT = ROOT / "experiments/nc/realistic"
MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
RESCUE_MISSIONS = list(rrt.MISSIONS)
NATURE_MISSIONS = list(NE_MISSIONS)
SEEDS = [0, 1, 2]
CONDS = ["ideal", "realistic"]


def designs_for(mission: str) -> list:
    return list(rrt.DESIGNS) if mission in rrt.MISSIONS else list(NE_DESIGNS)


def path(cond, model, mission, org, seed) -> Path:
    return OUT / cond / model.replace("/", "_") / mission / org / f"s{seed}.json"


class Spend:
    """Per-episode client wrapper: counts uncached calls and their cost (it changes nothing about the calls)."""

    def __init__(self, client):
        self.client, self.stats = client, client.stats
        self.api_cost = 0.0
        self.api_calls = self.cached = 0
        self._lock = threading.Lock()

    def generate(self, model, user, system=None, **kw):
        r = self.client.generate(model, user, system, **kw)
        with self._lock:
            if r.cached:
                self.cached += 1
            else:
                self.api_calls += 1
                self.api_cost += r.cost_usd
        return r


def engine_settings(mission: str, model: str) -> dict:
    """The settings of the standard runs whose worlds these missions share, so that identical prompts hit the cache:
    RescueEnv as rescueenv/run.py (700-token replies; Gemini 2.5 Flash-Lite without thinking), NatureEnv as the scaling
    study (350-token replies, the model's default reasoning; gpt-oss low effort)."""
    if mission in rrt.MISSIONS:
        from natureswarm.rescueenv.run import MAX_OUTPUT, thinking_for
        return {"max_output_tokens": MAX_OUTPUT, "thinking": thinking_for(model), "workers": 16}
    return {"max_output_tokens": 350, "thinking": None, "workers": 64}


def episode(cond, model, mission, org, seed, client):
    p = path(cond, model, mission, org, seed)
    if p.exists():
        return json.loads(p.read_text())
    C = CONDITIONS[cond]
    policy = None
    if model == "classic":
        if mission in rrt.MISSIONS:
            from natureswarm.rescueenv.classic import classic_policy
            policy = rrt.classic_adapter(classic_policy)
        else:
            from natureswarm.natureenv.classic import classic_policy
            policy = classic_policy
    spend = Spend(client) if client is not None and policy is None else None
    st = engine_settings(mission, model)
    eng = TimedEngine(spend, "gemini-2.5-flash-lite" if model == "classic" else model, temperature=0.7,
                      base_seed=seed, policy=policy, constraints=C, **st)
    t0 = time.time()
    m = rrt.make(mission, org, eng, seed, C) if mission in rrt.MISSIONS else make_migrate(mission, org, eng, seed, C)
    res = m.run()
    rec = {"mission": mission, "world": "rescue" if mission in rrt.MISSIONS else "nature", "org": org, "model": model,
           "seed": seed, "condition": cond, "constraints": C.__dict__ if hasattr(C, "__dict__") else str(C),
           "result": res, "llm": eng.stats(), "timing": eng.timing, "engine": st,
           "api": {"cost_usd": round(spend.api_cost, 6), "calls": spend.api_calls, "cached": spend.cached} if spend else None,
           "wall_s": round(time.time() - t0, 1)}
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    with open(p.with_suffix(".logs.jsonl"), "w") as fh:
        for row in eng.log:
            fh.write(json.dumps(row, default=str) + "\n")
    tmp.rename(p)
    return rec


def jobs(conds, models, missions, seeds, designs=None) -> list:
    out = []
    for c in conds:
        for md in models:
            for m in missions:
                for o in designs_for(m):
                    if designs and o not in designs:
                        continue
                    for s in seeds:
                        out.append((c, md, m, o, s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run"])
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--missions", default=",".join(RESCUE_MISSIONS + NATURE_MISSIONS))
    ap.add_argument("--designs", default="")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--parallel", type=int, default=24)
    ap.add_argument("--concurrency", type=int, default=160)
    ap.add_argument("--retries", type=int, default=30, help="retries per call (HTTP 429 back-off; the key is shared)")
    a = ap.parse_args()
    js = jobs(a.conds.split(","), a.models.split(","), a.missions.split(","), [int(s) for s in a.seeds.split(",")],
              a.designs.split(",") if a.designs else None)
    left = [j for j in js if not path(*j).exists()]
    if a.cmd == "plan":
        from collections import Counter
        print(f"{len(js)} episodes planned, {len(js) - len(left)} done, {len(left)} to run")
        for k, v in sorted(Counter((j[0], j[1], j[2]) for j in left).items()):
            print(f"  {k[0]:9s} {k[1]:24s} {k[2]:20s} {v}")
        return
    client = None
    if any(j[1] != "classic" for j in left):
        from natureswarm.llm import LLMClient
        client = LLMClient(max_concurrency=a.concurrency, timeout_s=120, max_retries=a.retries)
    random.Random(0).shuffle(left)
    left.sort(key=lambda j: -(64 if j[2].endswith("64") else 50 if "migrate" in j[2] else 32))   # large missions first
    t0, ok, failed = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(episode, *j, client): j for j in left}
        for f in as_completed(futs):
            try:
                r = f.result()
                ok += 1
                tot = client.stats.snapshot()["total"] if client else {}
                print(f"[{ok}/{len(left)}] {time.time() - t0:.0f}s {futs[f]} score={r['result']['score']:.3f} "
                      f"calls={r['llm']['calls']} wait={r['result']['realtime']['wait_share']:.3f} wall={r['wall_s']}s "
                      f"spend={tot.get('api_cost_usd', 0):.3f} retries={tot.get('retries', 0):.0f}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAILED", futs[f], type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
    tot = client.stats.snapshot()["total"] if client else {}
    print(f"done {ok}, failed {failed}, {time.time() - t0:.0f}s; llm {json.dumps(tot)}", flush=True)


if __name__ == "__main__":
    main()
