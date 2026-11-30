#!/usr/bin/env python3
"""Run the pre-registered NatureEnv targeted missions, iterated designs and reviewer-driven controls
(registrations/prereg_natureenv_targeted.md). Episodes already in experiments/nc/main are reused, not rerun; new
episodes go to experiments/nc/targeted (resume: an existing episode file is never rerun).

  python3 scripts/nc_targeted_run.py plan
  python3 scripts/nc_targeted_run.py run --part A --models gemini-2.5-flash-lite --seeds 0 --parallel 16
  python3 scripts/nc_targeted_run.py run --part B --parallel 16
  python3 scripts/nc_targeted_run.py run --part B --models or/openai/gpt-oss-20b,or/google/gemma-3-12b-it --parallel 16
  python3 scripts/nc_targeted_run.py run --part split --parallel 16      # round-2 split of flock-conditional
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import random
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))

from natureswarm.natureenv.missions import MISSIONS  # noqa: E402

MAIN = ROOT / "experiments/nc/main"
OUT = ROOT / "experiments/nc/targeted"
MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b"]
GEMINI = MODELS[:2]
SIX = ["solitary", "bee", "ant", "flock", "hierarchy", "broadcast"]

LIARS = SIX + ["bee-noassess", "bee-stop", "bee-rel", "ant-noentry", "board"]
EXPOSURE = SIX + ["bee-noquorum", "flock-conditional", "flock-quorum"]
FLUX = SIX + ["ant-noevap", "ant-noentry", "bee-ant", "bee-ant-fast"]
MIGRATE = SIX + ["flock-conditional", "bee-ant", "hierarchy-perbird"]

# family A: targeted missions and their base missions, three models, seeds 0-5
PART_A = {
    "nest-k7-liars": LIARS,
    "nest-k7-exposure": EXPOSURE,
    "nest-k7-static": list(dict.fromkeys(LIARS + EXPOSURE)),
    "forage-flux": FLUX,
    "forage-renew": FLUX,
    "migrate-f30-hawks-heavy": MIGRATE,
    "migrate-f30-hawks": MIGRATE,
    "migrate-f30": MIGRATE,
}
MIGRATION = [m for m, (f, _) in MISSIONS.items() if f == "migrate"]
CHANGE_ORGS = SIX + ["ant-noevap"]


def jobs(part: str, models=None, seeds=None) -> list:
    out = []
    if part == "A":
        for m in (models or MODELS):
            for mission, orgs in PART_A.items():
                for o in orgs:
                    for s in (seeds if seeds is not None else range(6)):
                        out.append((mission, o, m, s))
    elif part == "B":
        for m in (models or GEMINI):
            for s in (seeds if seeds is not None else range(3)):
                out += [(mission, "board", m, s) for mission in MISSIONS]
                out += [(mission, "hierarchy-perbird", m, s) for mission in MIGRATION]
        for s in (seeds if seeds is not None else range(6)):
            if models is None or "gemini-2.5-flash-lite" in models:
                out += [("trail-block-early", o, "gemini-2.5-flash-lite", s) for o in CHANGE_ORGS]
    elif part == "split":
        # round-2 reviewer-driven split of flock-conditional (exploratory, not pre-registered)
        for m in (models or GEMINI):
            for s in (seeds if seeds is not None else range(3)):
                for mission in MIGRATION + ["nest-k7-static", "forage-patchy"]:
                    out += [(mission, o, m, s) for o in ("flock-reports", "flock-onlybetter")]
    elif part in ("size", "size-wide"):
        for m in (models or ["gemini-2.5-flash-lite"]):
            for s in (seeds if seeds is not None else range(3)):
                for mission in ("forage-patchy", "nest-k7-static"):
                    for o in (SIX if part == "size" else ["hierarchy-wide"]):
                        for n in (40, 80):
                            out.append((mission, o, m, s, n))
    return [tuple(j) + ((0,) if len(j) == 4 else ()) for j in dict.fromkeys(out)]


def path_of(root: Path, mission, org, model, seed, n=0) -> Path:
    return root / model.replace("/", "_") / mission / (org + (f"-n{n}" if n else "")) / f"s{seed}.json"


def todo(js: list) -> list:
    return [j for j in js if not path_of(MAIN, *j).exists() and not path_of(OUT, *j).exists()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run"])
    ap.add_argument("--part", default="A", choices=["A", "B", "size", "size-wide", "split"])
    ap.add_argument("--models", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--missions", default="")
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=64)
    a = ap.parse_args()
    models = a.models.split(",") if a.models else None
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else None
    js = jobs(a.part, models, seeds)
    if a.missions:
        js = [j for j in js if j[0] in a.missions.split(",")]
    left = todo(js)
    if a.cmd == "plan":
        from collections import Counter
        print(f"part {a.part}: {len(js)} episodes planned, {len(js) - len(left)} reused or done, {len(left)} to run")
        for k, v in sorted(Counter((j[2], j[0]) for j in left).items()):
            print(f"  {k[0]:24s} {k[1]:28s} {v}")
        return
    from natureswarm.llm import LLMClient
    from natureswarm.natureenv.run import episode
    client = LLMClient(max_concurrency=a.concurrency, timeout_s=120, max_retries=10)
    random.Random(0).shuffle(left)
    t0, done, failed = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(episode, m, o, md, s, OUT, client, n): (m, o, md, s, n) for m, o, md, s, n in left}
        for f in as_completed(futs):
            try:
                r = f.result()
                done += 1
                if done % 10 == 0 or done == len(left):
                    print(f"[{done}/{len(left)}] {time.time() - t0:.0f}s last={r['mission']}/{r['org']}/{r['model']} "
                          f"s{r['seed']} score={r['result'].get('score')} calls={r['llm']['calls']} "
                          f"spend={client.stats.snapshot()['total'].get('api_cost_usd', 0):.3f}", flush=True)
            except Exception as e:
                failed += 1
                print("FAILED", futs[f], type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
    print(f"done {done}, failed {failed}, {time.time() - t0:.0f}s; llm {json.dumps(client.stats.snapshot()['total'])}",
          flush=True)


if __name__ == "__main__":
    main()
