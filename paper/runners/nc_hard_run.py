#!/usr/bin/env python3
"""Run the harder held-out tier of NatureEnv with language models (plan: paper_nmi/notes/prereg_natureenv_hard.md).

  # the pre-registered grid: 8 missions x 7 designs x 4 models x 3 seeds = 672 episodes
  python3 scripts/nc_hard_run.py --max-usd 30

  # engineering runs (prompt checks; excluded from every analysis)
  python3 scripts/nc_hard_run.py --engineering --missions migrate-f30-barrier --designs bee \
      --models or/openai/gpt-oss-20b --seeds 900 --max-usd 1

  python3 scripts/nc_hard_run.py --list          # print the jobs that are still to run, start nothing

Resume: an episode whose file exists is not run again (experiments/nc/hard/main/<model>/<mission>/<design>/s<seed>.json,
with the decision log next to it), and every model call goes through the project's call cache. Spending cap: --max-usd
is required; no new episode starts once the list-price cost of the episodes run by this invocation has reached it
(cached calls count at their list price, so the cap errs on the safe side; episodes already under way finish).
Models: the two Gemini models through the Gemini API, gpt-oss 20B and Gemma 3 12B through OpenRouter, as in the main
grid. Keys are read from the environment (GEMINI_API_KEY, OPENROUTER_API_KEY) and never printed; where a network proxy
supplies them, set both variables to the word placeholder. Author: Kunlun Zhu.
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))

from natureswarm.natureenv.common import MAIN_ORGS, ORGS, DecisionEngine  # noqa: E402
from natureswarm.natureenv.hard import HARD, make_hard  # noqa: E402
from natureswarm.natureenv.run import default_thinking  # noqa: E402

MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b", "or/google/gemma-3-12b-it"]
SWARM = "roost-v3"                       # team-wide NatureSwarm in NatureEnv
DESIGNS = MAIN_ORGS + [SWARM]
SEEDS = [20, 21, 22]                     # not used by the rule-based dry runs (0 to 9) that set the mission parameters
OUT = "experiments/nc/hard/main"
ENGINEERING = "experiments/nc/hard/engineering"


def episode_path(out: str, model: str, mission: str, design: str, seed: int) -> Path:
    return ROOT / out / model.replace("/", "_") / mission / design / f"s{seed}.json"


def episode(mission: str, design: str, model: str, seed: int, out: str, client, engineering: bool = False,
            temperature: float = 0.7, max_output_tokens: int = 350) -> dict:
    path = episode_path(out, model, mission, design, seed)
    if path.exists():
        return json.loads(path.read_text())
    fam = HARD[mission][0]
    th = default_thinking(model)
    eng = DecisionEngine(client, model, temperature=temperature, base_seed=seed, thinking=th,
                         max_output_tokens=max_output_tokens)
    opp = None
    if fam == "compete":
        opp = DecisionEngine(client, model, temperature=temperature, base_seed=seed + 7919, thinking=th,
                             max_output_tokens=max_output_tokens)
    t0 = time.time()
    m = make_hard(mission, design if design == SWARM else ORGS[design], eng, seed, opp_engine=opp)
    res = m.run()
    st = eng.stats()
    if opp is not None:
        st["rival"] = opp.stats()
    rec = {"mission": mission, "family": fam, "org": design, "model": model, "seed": seed, "n_agents": None,
           "tier": "hard", "result": res, "llm": st, "wall_s": round(time.time() - t0, 1)}
    if engineering:
        rec["engineering"] = True
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".logs.jsonl"), "w") as fh:
        for row in eng.log:
            fh.write(json.dumps(row) + "\n")
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(rec))
    tmp.replace(path)                       # the episode file appears only when it is complete
    return rec


def cost_of(rec: dict) -> float:
    return rec["llm"]["cost_usd"] + rec["llm"].get("rival", {}).get("cost_usd", 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--missions", default="all", help="all, or comma-separated hard missions")
    ap.add_argument("--designs", default="all", help="all (the six organizations and roost-v3), or comma-separated")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--out", default=None)
    ap.add_argument("--engineering", action="store_true", help="prompt checks: written apart and marked, never analysed")
    ap.add_argument("--max-usd", type=float, default=None, help="spending cap of this invocation at list prices (required)")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--list", action="store_true", help="print the jobs still to run and stop")
    a = ap.parse_args()
    missions = list(HARD) if a.missions == "all" else a.missions.split(",")
    designs = DESIGNS if a.designs == "all" else a.designs.split(",")
    models = a.models.split(",")
    seeds = [int(s) for s in a.seeds.split(",")]
    for x in missions:
        assert x in HARD, f"not a hard mission: {x}"
    for x in designs:
        assert x in DESIGNS, f"not a design of this study: {x}"
    out = a.out or (ENGINEERING if a.engineering else OUT)
    if not a.engineering:
        assert not set(seeds) & set(range(10)), "seeds 0 to 9 set the mission parameters in the dry runs; use others"
    jobs = [(mi, de, mo, se) for mo in models for mi in missions for de in designs for se in seeds]
    todo = [j for j in jobs if not episode_path(out, j[2], j[0], j[1], j[3]).exists()]
    print(f"{len(jobs)} episodes in the selection, {len(jobs) - len(todo)} done, {len(todo)} to run -> {out}", flush=True)
    if a.list:
        for j in todo:
            print("  ", *j)
        return
    if not todo:
        return
    if a.max_usd is None:
        sys.exit("--max-usd is required: the spending cap of this invocation in US$ at list prices")
    import random
    random.Random(0).shuffle(todo)                 # spread the load over models and missions
    from natureswarm.llm import LLMClient
    client = LLMClient(max_concurrency=a.concurrency, timeout_s=120, max_retries=10)
    lock = threading.Lock()
    spent, done, failed, skipped = [0.0], 0, 0, 0
    t0 = time.time()

    def work(job):
        rec = episode(job[0], job[1], job[2], job[3], out, client, engineering=a.engineering)
        with lock:
            spent[0] += cost_of(rec)
        return rec

    queue, running = list(todo), {}
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        while queue or running:
            while queue and len(running) < a.parallel:
                with lock:
                    over = spent[0] >= a.max_usd
                if over:
                    skipped += len(queue)
                    queue = []
                    break
                job = queue.pop()
                running[ex.submit(work, job)] = job
            if not running:
                break
            finished, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for f in finished:
                job = running.pop(f)
                try:
                    r = f.result()
                    done += 1
                    st = r["llm"]
                    print(f"[{done}/{len(todo)}] {time.time() - t0:.0f}s {job[2]} {job[0]} {job[1]} s{job[3]} "
                          f"score={r['result'].get('score'):.3f} calls={st['calls']} parse_failures={st['parse_failures']} "
                          f"order_failures={st['order_failures']} spent=${spent[0]:.2f}", flush=True)
                except Exception as e:                       # the episode has no file and runs again on the next call
                    failed += 1
                    print("FAILED", job, type(e).__name__, str(e)[:300], flush=True)
                    traceback.print_exc()
    print(f"done {done}, failed {failed}, not started because the cap of ${a.max_usd:.2f} was reached {skipped}; "
          f"list-price cost of this invocation ${spent[0]:.2f}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
