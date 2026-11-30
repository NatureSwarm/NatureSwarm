#!/usr/bin/env python3
"""Round 39 (a colleague: Fig. 3f shows no NatureSwarm for gpt-oss 20B): the default NatureSwarm
(mosaic-11101-con-f10) run by gpt-oss 20B through OpenRouter, as the scale study ran that model, in the scale study's
district worlds (simple, complex), 8 to 128 drones, seeds 0 to 2. The design and engine are those of
scripts/r34_conf10_run.py (the same runs for the two Gemini models). Reported whatever the result.

  python3 scripts/r39_gptoss_nsw_run.py [--parallel 6] [--cap 15]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import nc_span_run as SR  # noqa: E402
from natureswarm.rescueenv import mosaic_adapt as MA  # noqa: E402
from natureswarm.rescueenv import span as RS  # noqa: E402

OUT = ROOT / "experiments/nc/r34_conf10/rescue"           # beside the Gemini runs of the same design
DESIGN = "mosaic-11101-con-f10"
M = "or/openai/gpt-oss-20b"
JOBS = [(w, n, s) for n in (8, 16, 32, 64, 128) for w in ("simple", "complex") for s in (0, 1, 2)]


def path(w, n, s):
    return OUT / M.replace("/", "_") / f"{w}-{n}" / DESIGN / f"s{s}.json"


def episode(job, client):
    w, n, s = job
    p = path(*job)
    if p.exists():
        return json.loads(p.read_text())
    st = SR.engine_settings("rescue", M)
    eng = SR.SpanEngine(client, M, temperature=0.7, base_seed=s, **st)
    t0 = time.time()
    res = MA.make_con_f10(RS.span_config(w, n), eng, s).run()
    rec = {"env": "rescue", "world": w, "n": n, "design": DESIGN, "model": M, "seed": s, "result": res,
           "llm": eng.stats(), "engine": st, "calls": eng.rec.rows,
           "api": {"cost_usd": round(eng.rec.api_cost, 6), "calls": eng.rec.api_calls, "cached": eng.rec.cached},
           "wall_s": round(time.time() - t0, 1)}
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(p)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--cap", type=float, default=15.0)
    a = ap.parse_args()
    from natureswarm.llm import LLMClient
    client = LLMClient(max_concurrency=96, timeout_s=240, max_retries=30)
    jobs = [j for j in sorted(JOBS, key=lambda j: j[1]) if not path(*j).exists()]
    print(len(jobs), "episodes to run", flush=True)
    spent, lock = [0.0], threading.Lock()

    def one(j):
        with lock:
            if spent[0] >= a.cap:
                print("cap reached, skipped", j, flush=True)
                return
        try:
            rec = episode(j, client)
        except Exception as e:  # noqa: BLE001
            print("FAILED", j, repr(e)[:300], flush=True)
            return
        with lock:
            spent[0] += rec["api"]["cost_usd"]
        r = rec["result"]
        print(j, f"rescued {r['rescued']}/{r['victims']} US${rec['api']['cost_usd']:.3f} (total {spent[0]:.2f})", flush=True)
    with ThreadPoolExecutor(a.parallel) as ex:
        list(ex.map(one, jobs))


if __name__ == "__main__":
    main()
