#!/usr/bin/env python3
"""Runner of E1 (registration registrations/prereg_e1_onehop.md): NatureSwarm with neighbour-only (one-hop) relay
against the coordinator in the failure missions and in simulated real time, run by the two smaller Gemini models.

Part A, turn-based, 8 drones (rescueenv standard missions): rescue-clustered (no failure), rescue-basefail (base silent
from tick 15 to 44), rescue-blackout (radios reach 3 cells), rescue-misinfo (false reports). Arms:
  hierarchy   the coordinator
  con-f10     NatureSwarm, neighbour-only relay with 10-tick fading (mosaic-11101-con-f10, rescueenv/mosaic_adapt.py
              make_con_f10, the evolution study's code path)
  roost-v1    NatureSwarm, team-wide (multi-hop) relay
  The episode code is scripts/nc_v41_adaptive_run.py's (build, compact, episode), unchanged; only paths and the jobs
  differ.
Part B, simulated real time (natureenv/realtime.py REALISTIC: decision latency from each call's tokens at the model's
registered speed, and the mesh radio), rt-clustered-N and rt-wildfire-N with N = 32 and 64. Arms:
  hierarchy              the flat coordinator (rescueenv/realtime_crossing.py FLAT, the realistic study's code path)
  mosaic-11101-con-f10   NatureSwarm with contact relay and 10-tick fading (realtime_crossing.py MOSAIC_CF; the
                         main text's neighbour-only NatureSwarm in real time)
  roost-v1               NatureSwarm, team-wide relay through the mesh (rescueenv/realtime.py RealRoostRescue)
Models: gemini-2.5-flash-lite and gemini-3.1-flash-lite on the Gemini API; temperature 0.7; rescueenv/run.py reply
budget (700 tokens; the coordinator max(700, 600, 40 per idle drone)) and thinking setting.
Seeds (never used by any study): Part A 710-717; Part B 710-713. Smoke run on development seed 0 (excluded).

Output: experiments/nc/e1_onehop/{A,B}/<model>/<mission>/<arm>/s<seed>.json (an existing file is never rerun);
smoke episodes under experiments/nc/e1_onehop/smoke/. Ledger experiments/nc/e1_onehop/spend.jsonl. Cap US$25: no
episode starts once ledger + reserves in flight + its projection would pass US$24; no call once this process's spend
plus the ledger passes US$24.5.

  python3 scripts/nc_e1_onehop_run.py dry               # rule-based run of every arm and mission (no call)
  python3 scripts/nc_e1_onehop_run.py smoke             # development seed 0, Gemini 2.5 Flash-Lite, one per arm
  python3 scripts/nc_e1_onehop_run.py run --part A [--parallel 16]
  python3 scripts/nc_e1_onehop_run.py run --part B [--parallel 8]
  python3 scripts/nc_e1_onehop_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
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

import nc_v41_adaptive_run as AR  # noqa: E402

OUT = ROOT / "experiments/nc/e1_onehop"
LEDGER = OUT / "spend.jsonl"
PROTOCOL = ROOT / "paper_nc/notes/prereg_e1_onehop.md"
CAP, HARD, CALL_GUARD = 25.0, 24.0, 24.5

MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
A_MISSIONS = ["rescue-clustered", "rescue-basefail", "rescue-blackout", "rescue-misinfo"]
A_ARMS = ["hierarchy", "con-f10", "roost-v1"]
A_SEEDS = list(range(710, 718))
B_MISSIONS = [f"rt-{w}-{n}" for w in ("clustered", "wildfire") for n in (32, 64)]
B_ARMS = ["hierarchy", "mosaic-11101-con-f10", "roost-v1"]
B_SEEDS = list(range(710, 714))
SMOKE_SEED = 0

# list price per episode (US$) for the cap rule: means of stored episodes (Gemini 2.5 Flash-Lite; Part A from the
# robustness study and P-adaptive-mosaic, Part B from the realistic and real-time crossing studies), x2.6 for
# Gemini 3.1 Flash-Lite (its stored real-time coordinator and team-wide episodes cost 2.4-2.7 times as much)
PROJ_A = {"hierarchy": 0.004, "con-f10": 0.015, "roost-v1": 0.015}
PROJ_B = {("hierarchy", 32): 0.008, ("hierarchy", 64): 0.011, ("mosaic-11101-con-f10", 32): 0.06,
          ("mosaic-11101-con-f10", 64): 0.14, ("roost-v1", 32): 0.055, ("roost-v1", 64): 0.14}


def projection(job) -> float:
    part, mission, arm, model, seed = job
    p = PROJ_A[arm] if part == "A" else PROJ_B[(arm, int(mission.rsplit("-", 1)[1]))]
    return p * (2.6 if model == "gemini-3.1-flash-lite" else 1.0)


def jobs(part: str) -> list:
    if part == "A":
        return [("A", m, a, md, s) for md in MODELS for m in A_MISSIONS for a in A_ARMS for s in A_SEEDS]
    return [("B", m, a, md, s) for md in MODELS for m in B_MISSIONS for a in B_ARMS for s in B_SEEDS]


def smoke_jobs() -> list:
    md = MODELS[0]
    return ([("A", m, a, md, SMOKE_SEED) for m in ("rescue-clustered", "rescue-basefail") for a in A_ARMS]
            + [("B", "rt-wildfire-32", a, md, SMOKE_SEED) for a in B_ARMS])


def out_path(job, stage: str) -> Path:
    part, mission, arm, model, seed = job
    return OUT / (part if stage == "main" else f"smoke/{part}") / model / mission / arm / f"s{seed}.json"


# ----------------------------------------------------------------------------- Part A: the v41 episode code
def episode_a(job, client, stage: str, policy=None) -> dict:
    part, mission, arm, model, seed = job
    p = out_path(job, stage)
    AR.COMPACT = p.parents[3]                      # AR.compact_path = COMPACT / model / cond / arm / s<seed>.json
    AR.PILOT = p.parents[3]
    AR.FULL = Path(os.environ.get("E1_SHM", "/dev/shm/e1_onehop")) / stage / "A"
    rec = AR.episode(("std", mission, arm, model, seed), client, pilot=False, policy=policy)
    rec["part"] = "A"
    return rec


# ----------------------------------------------------------------------------- Part B: real time
class Spend:
    """Per-episode client wrapper: counts uncached calls and their cost (changes nothing about the calls)."""

    def __init__(self, client):
        self.client, self.stats = client, client.stats
        self.api_cost, self.api_calls, self.cached = 0.0, 0, 0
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


def episode_b(job, client, stage: str, policy=None) -> dict:
    from natureswarm.natureenv.realtime import REALISTIC, TimedEngine, speed_of
    from natureswarm.rescueenv import realtime as RT
    from natureswarm.rescueenv import realtime_crossing as X
    from natureswarm.rescueenv.run import MAX_OUTPUT, thinking_for
    part, mission, arm, model, seed = job
    p = out_path(job, stage)
    if policy is None and p.exists():
        return json.loads(p.read_text())
    spend = Spend(client) if client is not None and policy is None else None
    st = {"max_output_tokens": MAX_OUTPUT, "thinking": thinking_for(model), "workers": 16}
    eng = TimedEngine(spend, model, temperature=0.7, base_seed=seed, policy=policy, constraints=REALISTIC, **st)
    t0 = time.time()
    m = RT.make(mission, arm, eng, seed, REALISTIC) if arm == "roost-v1" else X.make(mission, arm, eng, seed, REALISTIC)
    res = m.run()
    waits = None
    if isinstance(eng.timing, dict):
        waits = {k: eng.timing[k] for k in ("wait_share", "idle_share") if k in eng.timing}
    rec = {"part": "B", "mission": mission, "arm": arm, "model": model, "seed": seed, "n": int(mission.rsplit("-", 1)[1]),
           "world": mission.split("-")[1], "score": res["score"], "rescued": res.get("rescued"),
           "victims": res.get("victims"), "result": res, "llm": eng.stats(), "timing": eng.timing, "waits": waits,
           "engine": st, "speed": list(speed_of(REALISTIC, model)),
           "api": ({"cost_usd": round(spend.api_cost, 6), "calls": spend.api_calls, "cached": spend.cached}
                   if spend else None), "wall_s": round(time.time() - t0, 1)}
    if policy is not None:
        return rec
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(p)
    return rec


def episode(job, client, stage: str, policy=None) -> dict:
    return (episode_a if job[0] == "A" else episode_b)(job, client, stage, policy)


# ----------------------------------------------------------------------------- spend control
def ledger_rows() -> list:
    if not LEDGER.exists():
        return []
    return [json.loads(x) for x in LEDGER.read_text().splitlines() if x.strip()]


def spent() -> float:
    return float(sum(r.get("api_usd", 0.0) for r in ledger_rows()))


_LL = threading.Lock()


def ledger_add(row: dict):
    with _LL:
        OUT.mkdir(parents=True, exist_ok=True)
        with open(LEDGER, "a") as fh:
            fh.write(json.dumps(row) + "\n")


class Guarded:
    def __init__(self, client, base: float):
        self.client, self.stats, self.base = client, client.stats, base

    def generate(self, model, user, system=None, **kw):
        live = self.stats.snapshot()["total"].get("api_cost_usd", 0.0)
        if self.base + live > CALL_GUARD:
            raise RuntimeError(f"spend guard: US${self.base + live:.2f} > US${CALL_GUARD}")
        return self.client.generate(model, user, system, **kw)


def make_client(concurrency: int):
    from natureswarm.llm import LLMClient
    os.environ.setdefault("GEMINI_API_KEY", "placeholder")       # the network proxy injects the real key
    return LLMClient(max_concurrency=concurrency, timeout_s=180, max_retries=30)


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


def run_jobs(js: list, a, stage: str):
    ok, why = registered()
    if not ok:
        raise SystemExit(f"not registered: {why}")
    left = [j for j in js if not out_path(j, stage).exists()]
    print(f"{stage}: {len(js)} episodes, {len(js) - len(left)} stored, {len(left)} to run", flush=True)
    if not left:
        return
    base = spent()
    client = Guarded(make_client(a.concurrency), base)
    lk = threading.Lock()
    state = {"reserved": 0.0, "paid": 0.0}
    stop = threading.Event()
    left.sort(key=lambda j: -projection(j))

    def one(j):
        if stop.is_set():
            return None
        p = projection(j)
        with lk:
            if base + state["paid"] + state["reserved"] + p > HARD:
                stop.set()
                return None
            state["reserved"] += p
        try:
            r = episode(j, client, stage)
        finally:
            with lk:
                state["reserved"] -= p
        cost = (r.get("api") or {}).get("cost_usd", 0.0)
        with lk:
            state["paid"] += cost
        ledger_add({"row": "episode", "stage": stage, "job": "/".join(map(str, j)), "api_usd": cost,
                    "list_usd": r["llm"].get("cost_usd", 0.0), "api_calls": (r.get("api") or {}).get("calls"),
                    "cached": (r.get("api") or {}).get("cached"), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        return r

    t0, done, failed, skipped = time.time(), 0, 0, 0
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(one, j): j for j in left}
        for f in as_completed(futs):
            j = futs[f]
            try:
                r = f.result()
                if r is None:
                    skipped += 1
                    continue
                done += 1
                api = r.get("api") or {}
                print(f"[{done}/{len(left)}] {time.time() - t0:.0f}s {'/'.join(map(str, j))} score={r['score']:.3f} "
                      f"cached={api.get('cached')} api=${api.get('cost_usd', 0):.4f} total=${base + state['paid']:.3f}",
                      flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAILED", "/".join(map(str, j)), type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
    print(f"{stage}: done {done}, failed {failed}, not started (cap) {skipped}, {time.time() - t0:.0f}s; ledger "
          f"US${spent():.3f}", flush=True)


# ----------------------------------------------------------------------------- commands
def cmd_dry(a):
    """Every arm and mission at seed 710 with a rule-based policy (random choices, readable orders): no call."""
    import random
    import re
    from natureswarm.rescueenv.run import random_policy

    def pol(d, rng):
        out = random_policy(d, rng)
        for i in re.findall(r"^DRONE (\d+): <option number>", d.prompt, flags=re.M):
            out[f"drone{i}"] = rng.randint(1, d.n_options)
        return out
    rows = {}
    for part in ("A", "B"):
        for j in jobs(part):
            if j[3] != MODELS[0] or j[4] != 710:
                continue
            t0 = time.time()
            r = episode(j, None, "dry", policy=pol)
            rows["/".join(map(str, j[:3]))] = {"score": r["score"], "wall_s": round(time.time() - t0, 1)}
            print(j[:3], rows["/".join(map(str, j[:3]))], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dry_run.json").write_text(json.dumps(rows, indent=1))
    random.seed(0)


def cmd_smoke(a):
    run_jobs(smoke_jobs(), a, "smoke")


def cmd_run(a):
    run_jobs(jobs(a.part), a, "main")


def cmd_status(a):
    for part in ("A", "B"):
        js = jobs(part)
        n = sum(out_path(j, "main").exists() for j in js)
        print(f"part {part}: {n} of {len(js)} episodes stored")
    print(f"ledger US${spent():.3f} (cap US${CAP})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dry")
    for name in ("smoke", "run"):
        p = sub.add_parser(name)
        p.add_argument("--part", choices=["A", "B"], default="A")
        p.add_argument("--parallel", type=int, default=12)
        p.add_argument("--concurrency", type=int, default=48)
    sub.add_parser("status")
    a = ap.parse_args()
    {"dry": cmd_dry, "smoke": cmd_smoke, "run": cmd_run, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
