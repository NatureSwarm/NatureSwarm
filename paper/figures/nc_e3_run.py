#!/usr/bin/env python3
"""Runner of E3 (registration registrations/prereg_e3_adaptive.md): Adaptive NatureSwarm v2 against fixed designs on
missions whose conditions change during the episode, with Gemini 4 Argon at the base and Gemini 2.5 Flash-Lite drones.

Worlds: the span worlds (simple, complex) with 32 drones (four districts of eight), turn-based. Conditions: no event,
and five events (rescueenv/events.py: base-outage, radio-cut, slow-orders, patchy-outage, patchy-slow) in two windows,
early (steps 10 to 25) and late (steps 25 to 45). Arms (scripts/nc_e2_dev_run.py TwoModelEngine: the base's calls by
Argon, the drones' calls by Gemini 2.5 Flash-Lite):
  coordinator  hierarchy, Argon's coordinator                                   phase 1
  swarm        con-f10, neighbour-only NatureSwarm (Flash-Lite drones)          phase 1
  v2           adapt-v2 with the frozen development settings (section 3)       phase 2
  v2-llm       adapt-v2-llm, Argon grants and releases the leases              phase 2
  v2-team      adapt-v2-team, one lease for the whole team                     phase 2
  oracle       adapt-v2-oracle, leases set from the event schedule (privileged reference)   phase 2
Phase 2 runs after phase 1, so that calls an adaptive arm shares with the coordinator (until its first lease change)
are served from the call cache and the pairs are exact up to then.

Seeds (never used by any study): events 730-733; no event 730-735. Output experiments/nc/e3/<world>-32/<condition>/<arm>/
s<seed>.json; ledger experiments/nc/e3/spend.jsonl (Argon priced at US$2 / US$10 per million input / output tokens,
reasoning as output). Cap US$180: no episode starts once ledger + reserves + its projection would pass US$175.

  python3 scripts/nc_e3_run.py dry                      # every arm and condition at seed 730, rule-based (no call)
  python3 scripts/nc_e3_run.py run --phase 1 [--parallel 32]
  python3 scripts/nc_e3_run.py run --phase 2 [--parallel 32]
  python3 scripts/nc_e3_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import dataclasses
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_e2_dev_run as D  # noqa: E402

OUT = ROOT / "experiments/nc/e3"
LEDGER = OUT / "spend.jsonl"
PROTOCOL = ROOT / "paper_nc/notes/prereg_e3_adaptive.md"
CAP, HARD = 180.0, 175.0
ARGON, G25 = D.ARGON, D.G25
WORLDS = ["simple", "complex"]
N = 32
EVENTS = ["base-outage", "radio-cut", "slow-orders", "patchy-outage", "patchy-slow"]
WINDOWS = {"early": (10, 25), "late": (25, 45)}
EVENT_SEEDS = [730, 731, 732, 733]
NONE_SEEDS = [730, 731, 732, 733, 734, 735]
# frozen in development (registrations/e2_adapt_v2_design.md section 6; experiments/nc/e2_dev/dev_summary.txt)
FROZEN = dict(tau_out=4.0, tau_in=1.0, u_out=0.5, u_in=0.8, min_dwell=6, readmit_every=4, w=6, cap_unit="group",
              c_star=1024)
ARMS = {"coordinator": ("hierarchy", None, 1), "swarm": ("con-f10", None, 1),
        "v2": ("adapt-v2", FROZEN, 2), "v2-llm": ("adapt-v2-llm", FROZEN, 2),
        "v2-team": ("adapt-v2-team", dict(FROZEN, cap_unit="idle"), 2), "oracle": ("adapt-v2-oracle", FROZEN, 2)}
PROJ = {"coordinator": 0.42, "swarm": 0.07, "v2": 0.32, "v2-llm": 0.40, "v2-team": 0.32, "oracle": 0.30}


def conditions() -> list:
    return ["none"] + [f"{e}@{w}" for e in EVENTS for w in WINDOWS]


def event_of(cond: str):
    from natureswarm.rescueenv import events as EV
    if cond == "none":
        return "none"
    name, w = cond.split("@")
    a, b = WINDOWS[w]
    return dataclasses.replace(EV.EVENTS[name], start=a, end=b)


def jobs(phase: int = 0) -> list:
    out = []
    for w in WORLDS:
        for c in conditions():
            for arm, (_, _, ph) in ARMS.items():
                if phase and ph != phase:
                    continue
                for s in (NONE_SEEDS if c == "none" else EVENT_SEEDS):
                    out.append((w, c, arm, s))
    return out


def path(job) -> Path:
    w, c, arm, s = job
    return OUT / f"{w}-{N}" / c / arm / f"s{s}.json"


def episode(job, client, policy=None) -> dict:
    import nc_frontier_span_run as FSR
    import nc_span_run as SR
    from natureswarm.rescueenv import adapt_v2 as A2
    from natureswarm.rescueenv import events as EV
    w, c, arm, s = job
    p = path(job)
    if policy is None and p.exists():
        return json.loads(p.read_text())
    design, over, _ = ARMS[arm]
    if policy is None:
        st_b, st_d = FSR.engine_settings("rescue", ARGON), SR.engine_settings("rescue", G25)
    else:
        st_b, st_d = {"max_output_tokens": 32768}, {"max_output_tokens": 700}
    eb = SR.SpanEngine(client, ARGON, temperature=0.7, base_seed=s, policy=policy, **st_b)
    ed = SR.SpanEngine(client, G25, temperature=0.7, base_seed=s, policy=policy, **st_d)
    eng = D.TwoModelEngine(eb, ed)
    spec = dataclasses.replace(A2.get_spec(design), **over) if over else None
    t0 = time.time()
    r = EV.make_event(w, N, design, event_of(c), eng, s, spec=spec).run()
    api = sum((e.rec.api_cost if e.rec else 0.0) for e in (eb, ed))
    rows = (eb.rec.rows if eb.rec else []) + (ed.rec.rows if ed.rec else [])
    a2 = r.get("adapt_v2") or {}
    rec = {"world": w, "n": N, "condition": c, "arm": arm, "design": design, "seed": s,
           "spec": dataclasses.asdict(spec) if spec else None, "base_model": ARGON, "drone_model": G25,
           "score": r["score"], "rescued": r["rescued"], "victims": r["victims"], "curve": r.get("curve"),
           "counts": r["counts"], "events": r.get("events"),
           "adapt_v2": {k: a2.get(k) for k in ("lease_changes", "leases", "counts", "orders", "final", "dwell", "llm")},
           "llm": {"base": eb.stats(), "drones": ed.stats()}, "api_usd": round(api, 6),
           "calls": {"base": len(eb.rec.rows) if eb.rec else 0, "drones": len(ed.rec.rows) if ed.rec else 0,
                     "base_cached": eb.rec.cached if eb.rec else 0,
                     "truncated": int(sum(1 for x in rows if x[5] in ("MAX_TOKENS", "length")))},
           "wall_s": round(time.time() - t0, 1)}
    if policy is not None:
        return rec
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(p)
    return rec


def spent() -> float:
    if not LEDGER.exists():
        return 0.0
    return float(sum(json.loads(x).get("api_usd", 0.0) for x in LEDGER.read_text().splitlines() if x.strip()))


def registered() -> tuple:
    import subprocess

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    r = str(PROTOCOL.relative_to(ROOT))
    if not PROTOCOL.exists() or not git("ls-files", r):
        return False, f"{PROTOCOL.name} is not committed"
    first = git("log", "--diff-filter=A", "--format=%H", "--", r).splitlines()
    if not first or not git("branch", "-r", "--contains", first[-1]):
        return False, f"the commit of {PROTOCOL.name} is not on the remote"
    return True, first[-1]


def cmd_run(a):
    import nc_frontier_span_run as FSR
    from natureswarm.llm import LLMClient
    ok, why = registered()
    if not ok:
        raise SystemExit(f"not registered: {why}")
    os.environ.setdefault("GEMINI_API_KEY", "placeholder")       # the network proxy injects the real key
    FSR.register_price()                                         # Argon's list price (marsi/llm.py lacks it)
    js = [j for j in jobs(a.phase) if not path(j).exists()]
    print(f"phase {a.phase}: {len(js)} episodes to run; ledger US${spent():.2f}", flush=True)
    client = LLMClient(max_concurrency=a.concurrency, timeout_s=900, max_retries=30)
    base, lk, st, stop = spent(), threading.Lock(), {"paid": 0.0, "res": 0.0}, threading.Event()
    js.sort(key=lambda j: (-PROJ[j[2]], j))

    def one(j):
        if stop.is_set():
            return None
        pr = PROJ[j[2]]
        with lk:
            if base + st["paid"] + st["res"] + pr > HARD:
                stop.set()
                return None
            st["res"] += pr
        try:
            r = episode(j, client)
        finally:
            with lk:
                st["res"] -= pr
        with lk:
            st["paid"] += r["api_usd"]
            OUT.mkdir(parents=True, exist_ok=True)
            with open(LEDGER, "a") as fh:
                fh.write(json.dumps({"job": "/".join(map(str, j)), "api_usd": r["api_usd"],
                                     "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        return r

    t0, done, failed, skipped = time.time(), 0, 0, 0
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(one, j): j for j in js}
        for f in as_completed(futs):
            j = futs[f]
            try:
                r = f.result()
                if r is None:
                    skipped += 1
                    continue
                done += 1
                print(f"[{done}/{len(js)}] {time.time() - t0:.0f}s {'/'.join(map(str, j))} score={r['score']:.3f} "
                      f"leases={(r.get('adapt_v2') or {}).get('lease_changes')} api=${r['api_usd']:.3f} "
                      f"total=${base + st['paid']:.2f}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAILED", "/".join(map(str, j)), type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
    print(f"phase {a.phase}: done {done}, failed {failed}, not started (cap) {skipped}; ledger US${spent():.2f}",
          flush=True)


def cmd_dry(a):
    rows = {}
    for j in jobs():
        if j[3] != 730:
            continue
        r = episode(j, None, policy=D.policy)
        rows["/".join(map(str, j))] = {"score": round(r["score"], 3), "leases": r["adapt_v2"].get("lease_changes")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dry_run.json").write_text(json.dumps(rows, indent=1))
    print(len(rows), "dry episodes; e.g.", list(rows.items())[:4])


def cmd_status(a):
    for ph in (1, 2):
        js = jobs(ph)
        print(f"phase {ph}: {sum(path(j).exists() for j in js)} of {len(js)} stored")
    print(f"ledger US${spent():.2f} (cap US${CAP})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dry")
    r = sub.add_parser("run")
    r.add_argument("--phase", type=int, choices=[1, 2], required=True)
    r.add_argument("--parallel", type=int, default=32)
    r.add_argument("--concurrency", type=int, default=64)
    sub.add_parser("status")
    a = ap.parse_args()
    {"dry": cmd_dry, "run": cmd_run, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
