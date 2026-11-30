#!/usr/bin/env python3
"""Real time in one area whose victims grow with the team (registered in registrations/prereg_r29_rt_shared.md).

Worlds rt-shared-{clustered,wildfire}-{16,32,64}: the crossing study's rt worlds (rescueenv/realtime_crossing.py
MISSIONS) with the victim site groups multiplied by N / 8 (sites at least 3 cells apart with 64 drones, as in the
shared-area study). Designs, constraints (REALISTIC with each model's registered speed), engines and clients are the
crossing study's (scripts/nc_realtime_crossing_run.py); solitary drones are rescueenv/realtime.py RealRescue with the
solitary organization. Each process runs one team size (the site spacing is a module-level setting of
rescueenv/world.py). Episodes in experiments/nc/r29_rt_shared/episodes; ledger spend.jsonl; hard cap US$80.

  python3 scripts/r29_rt_shared_run.py dry --size 64          # rule-based dry run (no call)
  python3 scripts/r29_rt_shared_run.py run --size 64 [--arms A,AM] [--parallel 16]
  python3 scripts/r29_rt_shared_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import dataclasses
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

import nc_frontier_span_run as FSR  # noqa: E402
import nc_realtime_crossing_run as XR  # noqa: E402
from natureswarm.natureenv.realtime import TimedEngine, speed_of  # noqa: E402
from natureswarm.rescueenv import realtime as RT  # noqa: E402
from natureswarm.rescueenv import realtime_crossing as X  # noqa: E402
from natureswarm.rescueenv import world as W  # noqa: E402

OUT = ROOT / "experiments/nc/r29_rt_shared"
EPIS = OUT / "episodes"
LEDGER = OUT / "spend.jsonl"
CALL_LOG = OUT / "argon_calls.jsonl"
FAIL_LOG = OUT / "argon_failures.jsonl"
HARD_CAP = 80.0
SEEDS = (0, 1, 2, 3)
WORLDS = ("clustered", "wildfire")
SOLITARY = "solitary"
ARMS = {"A": (X.FLAT, XR.ARGON, (16, 32, 64)), "AM": (X.MOSAIC_CF, XR.ARGON, (32, 64)),
        "T": (X.THRESHOLD2, XR.CHEAP, (16, 32, 64)), "M": (X.MOSAIC_CF, XR.CHEAP, (16, 32, 64)),
        "L": (SOLITARY, XR.CHEAP, (16, 32, 64))}


def mission(world: str, n: int) -> str:
    return f"rt-shared-{world}-{n}"


def setup(n: int):
    """Register the rt-shared worlds of size n and set the site spacing (one size per process)."""
    k = n // 8
    W.SITE_SPACING = 3 if n >= 64 else 4
    for w in WORLDS:
        base = X.MISSIONS[X.mission_name(w, n)]
        cfg = dataclasses.replace(base, name=mission(w, n), clusters=tuple(base.clusters) * k, singles=base.singles * k)
        assert base.late_group == 0 and sum(cfg.clusters) + cfg.singles == 18 * k
        X.MISSIONS[mission(w, n)] = cfg


def entries(n: int, arms=None) -> list:
    return [dict(arm=a, design=ARMS[a][0], model=ARMS[a][1], world=w, n=n, seed=s, mission=mission(w, n))
            for a in (arms or ARMS) if n in ARMS[a][2] for w in WORLDS for s in SEEDS]


def ep_path(e) -> Path:
    return EPIS / e["model"] / e["mission"] / e["design"] / f"s{e['seed']}.json"


def make(e, eng, c):
    cfg = X.MISSIONS[e["mission"]]
    if e["design"] == SOLITARY:
        return RT.RealRescue(cfg, RT.ORGS[SOLITARY], eng, e["seed"], c)
    return X.make(e["mission"], e["design"], eng, e["seed"], c)


def episode(e, client, policy=None) -> dict:
    p = ep_path(e)
    if policy is None and p.exists():
        return json.loads(p.read_text())
    c = XR.constraints("realistic", e["model"])
    st = XR.engine_settings(e["model"])
    meter = FSR.SpanMeter(client) if client is not None else None
    calls = XR.Calls(meter) if meter is not None else None
    eng = TimedEngine(calls, e["model"], temperature=0.7, base_seed=e["seed"], policy=policy, constraints=c, **st)
    t0 = time.time()
    res = make(e, eng, c).run()
    rec = {"arm": e["arm"], "mission": e["mission"], "world": e["world"], "n": e["n"], "design": e["design"],
           "model": e["model"], "seed": e["seed"], "result": res, "llm": eng.stats(), "engine": st,
           "constraints": {"name": c.name, "latency": c.latency, "network": c.network, "tick_s": c.tick_s,
                           "speed": list(speed_of(c, e["model"])) if c.latency else None, "k": c.k, "loss": c.loss},
           "site_spacing": W.SITE_SPACING,
           "api": ({"cost_usd": round(calls.api_cost, 6), "calls": calls.api_calls, "cached": calls.cached}
                   if calls else None),
           "wall_s": round(time.time() - t0, 1)}
    if policy is not None:
        return rec
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(p)
    return rec


def ledger(row):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as fh:
        fh.write(json.dumps(dict(row, t=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))) + "\n")


def spent() -> float:
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(x).get("api_usd", 0.0) for x in LEDGER.read_text().splitlines() if x.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "run", "status"])
    ap.add_argument("--size", type=int, default=16)
    ap.add_argument("--arms", default="")
    ap.add_argument("--parallel", type=int, default=12)
    a = ap.parse_args()
    if a.cmd == "status":
        for n in (16, 32, 64):
            es = entries(n)
            print(n, sum(ep_path(e).exists() for e in es), "of", len(es))
        print(f"spent US${spent():.2f} of {HARD_CAP}")
        return
    setup(a.size)
    es = entries(a.size, [x for x in a.arms.split(",") if x] or None)
    if a.cmd == "dry":
        from natureswarm.rescueenv.run import random_policy
        res = {}
        for e in es:
            if e["seed"] != 0:
                continue
            r = episode(e, None, policy=random_policy)
            res[f"{e['arm']}|{e['mission']}"] = r["result"]["score"]
            print(e["arm"], e["mission"], r["result"]["victims"], round(r["result"]["score"], 3), flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        f = OUT / "dry_run.json"
        d = json.loads(f.read_text()) if f.exists() else {}
        d.update(res)
        f.write_text(json.dumps(d, indent=1))
        return
    left = [e for e in es if not ep_path(e).exists()]
    router = XR.Router(64, 24, 30)
    FSR.register_price()
    client = FSR.ArgonGuard(FSR.CallLog(router, path=CALL_LOG, proc=f"r29-{a.size}"), path=FAIL_LOG,
                            proc=f"r29-{a.size}")
    lock, stop, t0 = threading.Lock(), threading.Event(), time.time()
    ledger({"row": "process", "size": a.size, "left": len(left)})

    def one(e):
        with lock:
            if stop.is_set() or spent() > HARD_CAP - 5.0:
                stop.set()
                return None
        r = episode(e, client)
        with lock:
            ledger({"row": "episode", "arm": e["arm"], "mission": e["mission"], "seed": e["seed"],
                    "api_usd": (r.get("api") or {}).get("cost_usd", 0.0)})
        return r

    done = 0
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(one, e): e for e in sorted(left, key=lambda e: e["arm"] not in ("AM", "A"))}
        for f in as_completed(futs):
            e = futs[f]
            try:
                r = f.result()
                if r is None:
                    continue
                done += 1
                print(f"[{done}/{len(left)}] {time.time() - t0:.0f}s {e['arm']} {e['mission']} s{e['seed']} "
                      f"wall={r['wall_s']} spent={spent():.2f}", flush=True)
            except Exception as ex_:  # noqa: BLE001
                print("FAILED", e["arm"], e["mission"], e["seed"], type(ex_).__name__, str(ex_)[:300], flush=True)
                traceback.print_exc()
    print(f"done {done}; stopped: {stop.is_set()}; spent US${spent():.2f}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
