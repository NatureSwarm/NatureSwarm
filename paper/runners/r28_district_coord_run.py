#!/usr/bin/env python3
"""Coordinators for each district with the standard prompt (registered in registrations/prereg_r28_district_coord.md).

Episodes run through the span runner's code path (scripts/nc_span_run.py episode(), SpanEngine with its call cache);
bind() points its output at experiments/nc/r28_district/episodes and its world module at Worlds below, which builds
rescueenv/district_coord.py in the span worlds ('simple', 'complex') and in the coupled worlds ('simple-c75').
Ledger experiments/nc/r28_district/spend.jsonl (one row per episode); hard cap US$15 of live API spend.

  python3 scripts/r28_district_coord_run.py dry       # rule-based dry run of every cell, seed 0 (no call)
  python3 scripts/r28_district_coord_run.py plan
  python3 scripts/r28_district_coord_run.py run --parallel 12
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import json
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_span_run as SR  # noqa: E402
from natureswarm.rescueenv import coupled as CW  # noqa: E402
from natureswarm.rescueenv import district_coord as DC  # noqa: E402
from natureswarm.rescueenv import span as RS  # noqa: E402

OUT = ROOT / "experiments/nc/r28_district"
EPIS = OUT / "episodes"
LEDGER = OUT / "spend.jsonl"
HARD_CAP = 15.0
MODELS = list(SR.MODELS)
SEEDS = [0, 1, 2]


class Worlds:
    def __getattr__(self, name):
        return getattr(RS, name)

    @staticmethod
    def make(world, n, design, engine, seed, base_reach=True, coord_floor=2000):
        assert design == DC.DESIGN and base_reach and coord_floor == 2000
        if "-c" in world:
            kind, c = CW.parse_world(world)
            return DC.make_cfg(CW.coupled_config(kind, n, c), engine, seed, coupled=True)
        return DC.make_cfg(RS.span_config(world, n), engine, seed)


def bind():
    SR.OUT = EPIS
    SR.RS = Worlds()


def jobs(models=None, seeds=None):
    js = [("rescue", w, n, DC.DESIGN, m, s) for m in (models or MODELS) for w in ("simple", "complex")
          for n in (16, 32, 64, 128) for s in (seeds or SEEDS)]
    js += [("rescue", CW.world_name(w, 0.75), 64, DC.DESIGN, m, s) for m in (models or MODELS)
           for w in ("simple", "complex") for s in (seeds or SEEDS)]
    return js


def ledger(row):
    with open(LEDGER, "a") as fh:
        fh.write(json.dumps(dict(row, t=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))) + "\n")


def spent():
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(ln).get("api_usd", 0.0) for ln in LEDGER.read_text().splitlines() if ln.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "plan", "run"])
    ap.add_argument("--parallel", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument("--models", default="")
    a = ap.parse_args()
    bind()
    js = jobs([m for m in a.models.split(",") if m] or None)
    if a.cmd == "dry":
        res = {}
        for j in jobs(["dry"], [0]):
            rows = []
            r = SR.episode(j, None, policy=SR.dry_policy(rows))
            res[f"{j[1]}|{j[2]}"] = {"calls": len(rows), "coord_calls": sum(1 for x in rows if x[0] < 0),
                                     "score": r["result"]["score"]}
            print(j[1], j[2], res[f"{j[1]}|{j[2]}"], flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "dry_run.json").write_text(json.dumps(res, indent=1))
        return
    left = [j for j in js if not SR.path(j).exists()]
    if a.cmd == "plan":
        print(f"{len(js)} episodes, {len(left)} to run; spent US${spent():.2f} of {HARD_CAP}")
        return
    from natureswarm.llm import LLMClient
    client = LLMClient(max_concurrency=a.concurrency, timeout_s=180, max_retries=30)
    left.sort(key=lambda j: -j[2])
    lock, t0, stop = threading.Lock(), time.time(), threading.Event()
    ledger({"row": "process", "episodes_left": len(left)})

    def one(j):
        if stop.is_set():
            return None
        with lock:
            if spent() > HARD_CAP - 1.0:
                stop.set()
                return None
        r = SR.episode(j, client)
        with lock:
            ledger({"row": "episode", "job": list(j), "api_usd": (r.get("api") or {}).get("cost_usd", 0.0)})
        return r

    done = 0
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(one, j): j for j in left}
        for f in as_completed(futs):
            try:
                r = f.result()
                if r is None:
                    continue
                done += 1
                print(f"[{done}/{len(left)}] {time.time() - t0:.0f}s {futs[f]} calls={r['llm']['calls']} "
                      f"spent={spent():.2f}", flush=True)
            except Exception as e:  # noqa: BLE001
                print("FAILED", futs[f], type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
    print(f"done {done}; stopped by the cap: {stop.is_set()}; spent US${spent():.2f}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
