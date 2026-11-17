"""Run a grid of NatureEnv episodes (mission x organization x model x seed), in parallel, with resume.

  python -m natureswarm.natureenv.run --missions all --orgs main --models gemini-2.5-flash-lite --seeds 0,1,2 \
      --out results/main --parallel 8
Each episode writes <out>/<model>/<mission>/<org>/s<seed>.json and a decision log *.logs.jsonl next to it.
"""
from __future__ import annotations

import argparse
import json
import random
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from natureswarm.llm import LLMClient

from .common import ITERATED, KNOCKOUTS, MAIN_ORGS, ORGS, VARIANTS, DecisionEngine
from .missions import FAMILIES, MISSIONS, TARGETED, make, spec


def random_policy(d, rng):
    out = {"decision": rng.randint(1, d.n_options), "parsed": True}
    for f in d.fields:
        if f != "DECISION":
            out[f.lower()] = float(rng.randint(0, 10))
    if d.want_message:
        out["message"] = "random agent"
    return out


def default_thinking(model: str):
    """Reasoning setting used in the grids: gpt-oss needs a reasoning effort (low); other models keep their default."""
    return "low" if "gpt-oss" in model else None


def thinking_arg(s: str):
    """--thinking: "auto" (the per-model rule above), "default" (no reasoning field), an effort name, or an integer budget."""
    if s == "auto":
        return "auto"
    if s == "default":
        return None
    return int(s) if s.lstrip("-").isdigit() else s


def episode(mission, org_name, model, seed, out_dir, client, n_agents=0, temperature=0.7, policy=None,
            max_output_tokens=350, thinking="auto"):
    safe = model.replace("/", "_")
    tag = f"n{n_agents}" if n_agents else ""
    path = Path(out_dir) / safe / mission / (org_name + (f"-{tag}" if tag else "")) / f"s{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    org = ORGS[org_name]
    th = default_thinking(model) if thinking == "auto" else thinking
    eng = DecisionEngine(client, model, temperature=temperature, policy=policy, base_seed=seed, thinking=th,
                         max_output_tokens=max_output_tokens)
    fam, cfg = spec(mission)
    opp = None
    if fam == "compete":
        opp = DecisionEngine(client, model, temperature=temperature, policy=policy, base_seed=seed + 7919, thinking=th,
                             max_output_tokens=max_output_tokens)
    t0 = time.time()
    m = make(mission, org, eng, seed, opp_engine=opp, n_agents=n_agents)
    res = m.run()
    st = eng.stats()
    if opp is not None:
        st["rival"] = opp.stats()
    rec = {"mission": mission, "family": fam, "org": org_name, "model": model, "seed": seed, "n_agents": n_agents or None,
           "result": res, "llm": st, "wall_s": round(time.time() - t0, 1)}
    if max_output_tokens != 350 or thinking != "auto":      # non-default reply budget or reasoning setting
        rec["engine"] = {"max_output_tokens": max_output_tokens, "thinking": th}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))
    with open(path.with_suffix(".logs.jsonl"), "w") as fh:
        for row in eng.log:
            fh.write(json.dumps(row) + "\n")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--missions", default="all", help="all, targeted, a family name, or comma-separated mission names")
    ap.add_argument("--orgs", default="main", help="main, knockouts, variants, all, or comma-separated")
    ap.add_argument("--models", default="gemini-2.5-flash-lite")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n-agents", default="0", help="comma-separated team sizes (0 = mission default)")
    ap.add_argument("--out", default="results/main")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--random-policy", action="store_true")
    ap.add_argument("--max-output-tokens", type=int, default=350, help="reply budget per call, thinking included")
    ap.add_argument("--thinking", type=thinking_arg, default="auto",
                    help="auto (gpt-oss low, others the model default), default, none/minimal/low/medium/high, or a token budget")
    a = ap.parse_args()
    if a.missions == "all":
        missions = list(MISSIONS)
    elif a.missions == "targeted":
        missions = list(TARGETED)
    elif a.missions in FAMILIES:
        missions = [m for m, (f, _) in MISSIONS.items() if f == a.missions]
    else:
        missions = a.missions.split(",")
    orgs = {"main": MAIN_ORGS, "knockouts": KNOCKOUTS, "variants": VARIANTS, "iterated": ITERATED,
            "all": MAIN_ORGS + KNOCKOUTS}.get(a.orgs) or a.orgs.split(",")
    client = LLMClient(max_concurrency=a.concurrency, timeout_s=120, max_retries=10)
    jobs = [(m, o, md, int(s), int(n)) for md in a.models.split(",") for m in missions for o in orgs
            for s in a.seeds.split(",") for n in a.n_agents.split(",")]
    random.Random(0).shuffle(jobs)          # spread load across models and missions
    done = failed = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(episode, m, o, md, s, a.out, client, n, a.temperature, random_policy if a.random_policy else None,
                          a.max_output_tokens, a.thinking): (m, o, md, s, n)
                for m, o, md, s, n in jobs}
        for f in as_completed(futs):
            try:
                r = f.result()
                done += 1
                if done % 10 == 0 or done == len(jobs):
                    print(f"[{done}/{len(jobs)}] {time.time() - t0:.0f}s last={r['mission']}/{r['org']}/{r['model']} "
                          f"score={r['result'].get('score')} calls={r['llm']['calls']}", flush=True)
            except Exception as e:
                failed += 1
                print("FAILED", futs[f], type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
    print(f"done {done}, failed {failed}, {time.time() - t0:.0f}s; llm {json.dumps(client.stats.snapshot()['total'])}", flush=True)


if __name__ == "__main__":
    main()
