#!/usr/bin/env python3
"""E2 development runner (design note registrations/e2_adapt_v2_design.md): Adaptive NatureSwarm v2
(rescueenv/adapt_v2.py) and the non-stationary events (rescueenv/events.py). This version has no command that calls a
model: `dry` runs every design and event with a rule-based policy, and `project` estimates the list price of an episode
from stored episodes. `dev` runs the development grid with model calls (section 6 of the design note; development
seeds only; cap US$15): the base's calls (coordinator, delegator) by BASE_MODEL, the drones' calls by Gemini 2.5
Flash-Lite, through TwoModelEngine.

  python3 scripts/nc_e2_dev_run.py dry                 # every design x condition at seed 0, rule-based (no call)
  python3 scripts/nc_e2_dev_run.py project             # list price per episode by model, design and team size
  python3 scripts/nc_e2_dev_run.py dev [--parallel 16]   # the development grid (model calls; cap US$15)
  python3 scripts/nc_e2_dev_run.py devsum              # table of the development grid

Conditions of the dry run: the stationary span world (simple) with 8, 16 and 64 drones, and every event with 64 drones.
Output: experiments/nc/e2_dev/dry_run.json and projection.json.
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import re
import sys
import time
from glob import glob
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from natureswarm.rescueenv import events as EV  # noqa: E402

OUT = ROOT / "experiments/nc/e2_dev"
G25 = "gemini-2.5-flash-lite"
ARGON = "gemini-4-argon"
STATIONARY = [8, 16, 64]
EVENT_N = 64
EVENTS = ["base-outage", "radio-cut", "slow-orders", "reinforce", "patchy-outage", "patchy-slow"]


def dry_jobs() -> list:
    """(world, n, design, event, seed)"""
    js = [("simple", n, d, "none", 0) for n in STATIONARY for d in EV.DESIGNS]
    js += [("simple", EVENT_N, d, e, 0) for e in EVENTS for d in EV.DESIGNS]
    return js


def policy(d, rng):
    from natureswarm.rescueenv.run import random_policy
    out = random_policy(d, rng)
    for i in re.findall(r"^DRONE (\d+): <option number>", d.prompt, flags=re.M):
        out[f"drone{i}"] = rng.randint(1, d.n_options)
    return out


def cmd_dry(a):
    from natureswarm.natureenv.common import DecisionEngine
    rows = {}
    for world, n, design, event, seed in dry_jobs():
        t0 = time.time()
        r = EV.make_event(world, n, design, event, DecisionEngine(None, "x", policy=policy, base_seed=seed), seed).run()
        a2 = r.get("adapt_v2") or {}
        rt = r.get("router") or {}
        key = f"{world}-{n}/{event}/{design}"
        rows[key] = {"score": round(r["score"], 3), "decisions": r["counts"]["decisions"],
                     "coord_calls": r["counts"]["coord_calls"], "lease_changes": a2.get("lease_changes"),
                     "central_share": None if rt.get("central_share") is None else round(rt["central_share"], 3),
                     "orders": r["events"]["orders"], "violations": r["audit"]["violations"],
                     "wall_s": round(time.time() - t0, 1)}
        print(key, rows[key], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dry_run.json").write_text(json.dumps(rows, indent=1))
    conds = [f"simple-{n}/none" for n in STATIONARY] + [f"simple-{EVENT_N}/{e}" for e in EVENTS]
    print("\nscore at seed 0 (rule-based policy)\n" + "design".ljust(18) + "".join(c.split("/")[1][:12].rjust(13) if
          "none" not in c else c.split("/")[0].rjust(13) for c in conds))
    for d in EV.DESIGNS:
        print(d.ljust(18) + "".join(f"{rows[f'{c.split('/')[0]}/{c.split('/')[1]}/{d}']['score']:13.3f}" for c in conds))


# ----------------------------------------------------------------------------- list price from stored episodes
STORED = {
    # (model, design) -> glob patterns with {w} (simple|complex) and {n}
    (G25, "hierarchy"): ["experiments/nc/span/rescue/gemini-2.5-flash-lite/{w}-{n}/hierarchy/s*.json"],
    (G25, "roost-v1"): ["experiments/nc/span/rescue/gemini-2.5-flash-lite/{w}-{n}/roost-v1/s*.json"],
    (G25, "con-f10"): ["experiments/nc/frontier_span/span/rescue/gemini-2.5-flash-lite/{w}-{n}/mosaic-11101-con-f10/s*.json",
                       "experiments/nc/info_load/span/rescue/gemini-2.5-flash-lite/{w}-{n}/*/s*.json",
                       "experiments/nc/v41/adaptive_mosaic/episodes/gemini-2.5-flash-lite/span-{w}-{n}/con-f10/s*.json"],
    (ARGON, "hierarchy"): ["experiments/nc/strong_checks/span/rescue/*gemini-4-argon/{w}-{n}/hierarchy/s*.json",
                           "experiments/nc/frontier_span/span/rescue/gemini-4-argon/{w}-{n}/hierarchy/s*.json"],
    (ARGON, "con-f10"): ["experiments/nc/v30/P-frontier-own/span/rescue/*gemini-4-argon/{w}-{n}/mosaic-11101-con-f10/s*.json"],
}


def stored_cost(model: str, design: str, n: int):
    v = []
    for pat in STORED.get((model, design), []):
        for w in ("simple", "complex"):
            for f in glob(str(ROOT / pat.format(w=w, n=n))):
                if f.endswith((".logs.jsonl", ".tmp")):
                    continue
                try:
                    d = json.loads(Path(f).read_text())
                except (OSError, ValueError):
                    continue
                c = (d.get("llm") or {}).get("cost_usd")
                if c is not None:
                    v.append(float(c))
    return (float(np.mean(v)), len(v)) if v else (None, 0)


def interp(model: str, design: str, n: int):
    """stored mean at n, else scaled from the nearest stored size (cost grows about linearly with the team)"""
    c, k = stored_cost(model, design, n)
    if c is not None:
        return c, f"stored ({k})"
    for m in (32, 64, 128, 16, 8):
        c, k = stored_cost(model, design, m)
        if c is not None:
            return c * n / m, f"scaled from {m} ({k})"
    return None, "none stored"


def cmd_project(a):
    dry = json.loads((OUT / "dry_run.json").read_text()) if (OUT / "dry_run.json").exists() else {}
    out = {}
    print("model".ljust(24) + "design".ljust(18) + "".join(f"{n:>10}" for n in (8, 16, 32, 64, 128)))
    for model in (G25, ARGON):
        for design in EV.DESIGNS:
            row = {}
            for n in (8, 16, 32, 64, 128):
                cen, src_c = interp(model, "hierarchy", n)
                swm, src_s = interp(model, "con-f10", n)
                if design == "hierarchy":
                    v, src = cen, src_c
                elif design == "con-f10":
                    v, src = swm, src_s
                elif design == "roost-v1":
                    v, src = interp(model, "roost-v1", n)
                    if v is None:
                        v, src = swm, "as con-f10: " + src_s
                elif design == "mosaic-adapt-v1":
                    v, src = (cen, src_c) if n <= 8 else (swm, src_s)
                else:                                     # the adapt-v2 variants: central share of the dry run
                    share = (dry.get(f"simple-{n}/none/{design}") or {}).get("central_share")
                    share = 0.5 if share is None else share
                    v = None if cen is None or swm is None else share * cen + (1 - share) * swm
                    if design == "adapt-v2-llm" and v is not None:
                        v += 0.002 * 60 / 4 * (5 if model == ARGON else 1)   # the delegator's calls (rough)
                    src = f"central share {share:.2f} x coordinator + rest x con-f10"
                row[n] = {"usd": None if v is None else round(v, 3), "source": src}
            out[f"{model}/{design}"] = row
            print(model.ljust(24) + design.ljust(18) + "".join(
                f"{row[n]['usd']:>10.3f}" if row[n]["usd"] is not None else f"{'-':>10}" for n in (8, 16, 32, 64, 128)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "projection.json").write_text(json.dumps(out, indent=1))


# ----------------------------------------------------------------------------- development grid (model calls)
import dataclasses  # noqa: E402
import os  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: E402

DEV = OUT / "dev"
LEDGER = OUT / "spend.jsonl"
DEV_CAP, DEV_HARD = 15.0, 14.5
DEV_SEEDS = [0, 1]
DEV_N = 32
DEV_WORLD = "complex"
DEV_EVENTS = ["none", "base-outage", "radio-cut", "slow-orders", "patchy-slow"]
# arm -> (design, spec overrides of the adapt-v2 variants)
DEV_ARMS = {
    "hierarchy": ("hierarchy", None), "con-f10": ("con-f10", None), "mosaic-adapt-v1": ("mosaic-adapt-v1", None),
    "v2-t2": ("adapt-v2", {"tau_out": 2.0}), "v2-t4": ("adapt-v2", {"tau_out": 4.0}),
    "v2-team": ("adapt-v2-team", {"tau_out": 4.0}), "v2-llm": ("adapt-v2-llm", None),
}
# a small grid with Gemini 2.5 Flash-Lite at the base: the capacity rule (idle drones per call or groups) at 64 drones
SMALL_ARMS = {"v2-idle": ("adapt-v2", {"cap_unit": "idle"}), "v2-group": ("adapt-v2", {"cap_unit": "group"}),
              "con-f10": ("con-f10", None), "hierarchy": ("hierarchy", None)}
SMALL_EVENTS = ["none", "slow-orders"]
C_STAR = {ARGON: 1024, G25: 9}


class TwoModelEngine:
    """Routes each decision by its agent: the base's calls (agent < 0: coordinator -1, delegator -2) to `base`, the
    drones' calls to `drones`. The reply budget the missions set around a coordinator call is the base engine's; the
    drones keep their own."""

    def __init__(self, base, drones):
        self.__dict__["base"], self.__dict__["drones"] = base, drones

    def run(self, decisions: list) -> list:
        b = [d for d in decisions if d.agent < 0]
        r = [d for d in decisions if d.agent >= 0]
        if b:
            self.base.run(b)
        if r:
            self.drones.run(r)
        return decisions

    def __getattr__(self, k):
        return getattr(self.__dict__["base"], k)

    def __setattr__(self, k, v):
        setattr(self.__dict__["base"], k, v)


def dev_jobs() -> list:
    js = [(DEV_WORLD, DEV_N, ev, arm, ARGON, s) for ev in DEV_EVENTS for arm in DEV_ARMS for s in DEV_SEEDS]
    js += [("simple", 64, ev, "small-" + arm, G25, s) for ev in SMALL_EVENTS for arm in SMALL_ARMS for s in DEV_SEEDS]
    return js


def dev_path(job) -> Path:
    world, n, ev, arm, base_model, s = job
    return DEV / base_model / f"{world}-{n}" / ev / arm / f"s{s}.json"


def dev_projection(job) -> float:
    world, n, ev, arm, base_model, s = job
    if base_model == G25:
        return {"small-con-f10": 0.11, "small-hierarchy": 0.03}.get(arm, 0.08)
    return {"hierarchy": 0.35, "con-f10": 0.06, "mosaic-adapt-v1": 0.15, "v2-llm": 0.45}.get(arm, 0.35)


def dev_episode(job, client) -> dict:
    import nc_frontier_span_run as FSR
    import nc_span_run as SR
    from natureswarm.rescueenv import adapt_v2 as A2
    world, n, ev, arm, base_model, s = job
    p = dev_path(job)
    if p.exists():
        return json.loads(p.read_text())
    design, over = (SMALL_ARMS[arm[6:]] if arm.startswith("small-") else DEV_ARMS[arm])
    st_b = FSR.engine_settings("rescue", base_model)
    st_d = SR.engine_settings("rescue", G25)
    eb = SR.SpanEngine(client, base_model, temperature=0.7, base_seed=s, **st_b)
    ed = SR.SpanEngine(client, G25, temperature=0.7, base_seed=s, **st_d)
    eng = TwoModelEngine(eb, ed)
    spec = None
    if design in A2.VERSIONS:
        spec = dataclasses.replace(A2.get_spec(design), c_star=C_STAR[base_model], **(over or {}))
    t0 = time.time()
    r = EV.make_event(world, n, design, ev, eng, s, spec=spec).run()
    rows = (eb.rec.rows if eb.rec else []) + (ed.rec.rows if ed.rec else [])
    api = sum((e.rec.api_cost if e.rec else 0.0) for e in (eb, ed))
    rec = {"world": world, "n": n, "event": ev, "arm": arm, "design": design, "spec": dataclasses.asdict(spec) if spec else None,
           "base_model": base_model, "drone_model": G25, "seed": s, "score": r["score"], "rescued": r["rescued"],
           "victims": r["victims"], "counts": r["counts"], "events": r.get("events"), "adapt_v2": r.get("adapt_v2"),
           "router": {k: v for k, v in (r.get("router") or {}).items() if k in ("central_share", "first_switch", "fired", "alarm")},
           "llm": {"base": eb.stats(), "drones": ed.stats()}, "api_usd": round(api, 6),
           "calls": {"base": len(eb.rec.rows) if eb.rec else 0, "drones": len(ed.rec.rows) if ed.rec else 0,
                     "truncated": int(sum(1 for x in rows if x[5] in ("MAX_TOKENS", "length")))},
           "wall_s": round(time.time() - t0, 1)}
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(p)
    return rec


def spent() -> float:
    if not LEDGER.exists():
        return 0.0
    return float(sum(json.loads(x).get("api_usd", 0.0) for x in LEDGER.read_text().splitlines() if x.strip()))


def cmd_dev(a):
    import nc_frontier_span_run as FSR
    from natureswarm.llm import LLMClient
    os.environ.setdefault("GEMINI_API_KEY", "placeholder")       # the network proxy injects the real key
    FSR.register_price()      # marsi/llm.py does not price Gemini 4 Argon; without this its calls count as US$0 (the
    #                           first development run, 19 November 2026, ran so: see the correction row in the ledger)
    js = [j for j in dev_jobs() if not dev_path(j).exists()]
    if a.only:
        js = [j for j in js if a.only in "/".join(map(str, j))]
    print(f"dev: {len(js)} episodes to run; ledger US${spent():.3f}", flush=True)
    client = LLMClient(max_concurrency=a.concurrency, timeout_s=900, max_retries=30)
    base, lk, state, stop = spent(), threading.Lock(), {"paid": 0.0, "res": 0.0}, threading.Event()
    js.sort(key=lambda j: -dev_projection(j))

    def one(j):
        if stop.is_set():
            return None
        pr = dev_projection(j)
        with lk:
            if base + state["paid"] + state["res"] + pr > DEV_HARD:
                stop.set()
                return None
            state["res"] += pr
        try:
            r = dev_episode(j, client)
        finally:
            with lk:
                state["res"] -= pr
        with lk:
            state["paid"] += r["api_usd"]
            with open(LEDGER, "a") as fh:
                fh.write(json.dumps({"job": "/".join(map(str, j)), "api_usd": r["api_usd"],
                                     "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        return r

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(one, j): j for j in js}
        for f in as_completed(futs):
            j = futs[f]
            try:
                r = f.result()
                if r is not None:
                    a2 = r.get("adapt_v2") or {}
                    print(f"{time.time() - t0:.0f}s {'/'.join(map(str, j))} score={r['score']:.3f} "
                          f"leases={a2.get('lease_changes')} api=${r['api_usd']:.3f} total=${base + state['paid']:.2f}",
                          flush=True)
            except Exception as e:  # noqa: BLE001
                print("FAILED", "/".join(map(str, j)), type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
    print(f"dev done; ledger US${spent():.3f}", flush=True)


def cmd_devsum(a):
    rows = {}
    for j in dev_jobs():
        p = dev_path(j)
        if p.exists():
            r = json.loads(p.read_text())
            rows.setdefault((j[4], j[0], j[1], j[3]), {}).setdefault(j[2], []).append(r["score"])
    evs = sorted({e for v in rows.values() for e in v}, key=lambda e: (DEV_EVENTS + SMALL_EVENTS).index(e))
    print("base model / world / arm".ljust(46) + "".join(e[:12].rjust(13) for e in evs) + "mean".rjust(8))
    for k in sorted(rows):
        v = rows[k]
        ms = [np.mean(v[e]) if e in v else float("nan") for e in evs]
        print(f"{k[0]} {k[1]}-{k[2]} {k[3]}".ljust(46) + "".join(f"{m:13.3f}" for m in ms) + f"{np.nanmean(ms):8.3f}")
    print(f"ledger US${spent():.3f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dry")
    sub.add_parser("project")
    d = sub.add_parser("dev")
    d.add_argument("--parallel", type=int, default=16)
    d.add_argument("--concurrency", type=int, default=48)
    d.add_argument("--only", default="")
    sub.add_parser("devsum")
    a = ap.parse_args()
    {"dry": cmd_dry, "project": cmd_project, "dev": cmd_dev, "devsum": cmd_devsum}[a.cmd](a)


if __name__ == "__main__":
    main()
