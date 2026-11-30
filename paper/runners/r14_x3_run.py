#!/usr/bin/env python3
"""Runner of round-14 experiment X-3 (registration registrations/prereg_r14_x3.md): a reversible, measured switch
between following the coordinator and deciding as in NatureSwarm (rescueenv/adapt_v3.py, design `adapt-v3`) against
the coordinator, NatureSwarm and the paper's one-way switch, on episodes whose conditions change.

Worlds: the span worlds (rescueenv/span.py), simple and complex, turn-based, the base network reaching every drone
except as an event cuts it. Models: Gemini 2.5 Flash-Lite and Gemini 3.1 Flash-Lite, the same model at the base and in
the drones (engine settings of scripts/nc_span_run.py). Conditions (CONDITIONS; events of rescueenv/events.py through
rescueenv/events_r14.py): the registered ones are listed in REGISTERED.

Arms (ARMS):
  coordinator  hierarchy                 always the coordinator
  swarm        con-f10                   always NatureSwarm, default setting (relay between neighbours, 10-step fading)
  oneway       mosaic-adapt-v1           the paper's one-way switch (9 idle drones, half of a reply unusable, 6 silent steps)
  leases       adapt-v2                  NOT part of the registered run (Amendment A1 of the registration): the district
                                         leases of E3 with the settings frozen there and C_STAR = 9,
                                         the module's value for these models (at most one district under a lease)
  v3           adapt-v3                  the new design, frozen in development (rescueenv/adapt_v3.py VERSIONS)
The fixed arms run first (phase 1) so that calls the switching arms share with them come from the call cache.

Output: experiments/r14/x3/<stage>/<model>/<world>/<condition>/<arm>/s<seed>.json, one compact file per episode
(stage: main, smoke or dev); spend ledger experiments/r14/x3/spend.jsonl (one row per episode, the API cost of its
uncached calls, also for an episode that failed part-way). Cap US$200 for the whole experiment, development included:
no episode starts once the ledger, the reserves of the episodes in flight and the episode's own projection would pass
US$195. An episode that is already stored is never rerun; the runner only writes under experiments/r14/x3 and the
shared call cache, so it can run beside the other round-14 experiments.

  python3 scripts/r14_x3_run.py dry                       # every registered condition and arm, one seed, no model call
  python3 scripts/r14_x3_run.py smoke                     # four episodes with model calls (cost and duration)
  python3 scripts/r14_x3_run.py run --phase 1 [--parallel 12]
  python3 scripts/r14_x3_run.py run --phase 2
  python3 scripts/r14_x3_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import dataclasses
import json
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

OUT = ROOT / "experiments/r14/x3"
LEDGER = OUT / "spend.jsonl"
PROTOCOL = ROOT / "paper_nc/notes/prereg_r14_x3.md"
CAP, HARD = 200.0, 195.0
G25, G31 = "gemini-2.5-flash-lite", "gemini-3.1-flash-lite"
MODELS = [G25, G31]
WORLDS = ["simple", "complex"]
_LOCK = threading.Lock()


# ----------------------------------------------------------------------------- conditions
def _conditions() -> dict:
    """name -> (drones, event). Events are built for the number of districts of the condition."""
    from natureswarm.rescueenv import events_r14 as E
    c = {}
    for n in (8, 16, 32, 64):
        c[f"none-{n}"] = (n, "none")
    for n in (16, 32, 64):
        D = n // 8
        c[f"reinforce-{n}"] = (n, E.reinforce(deploy_at=15, D=D))                 # 8 drones, then n from step 15
        c[f"surge-{n}"] = (n, E.reinforce(deploy_at=15, recall_at=40, keep=1, D=D))   # 8, n from step 15, 8 from step 40
        c[f"patchy-slow-{n}"] = (n, E.patchy_slow(((10, 40),)))                   # replies 4 steps late in half the districts
    for n in (8, 16, 32, 64):
        c[f"outage2-{n}"] = (n, E.outage(((10, 22), (34, 46))))                   # the base silent twice, 12 steps each
        c[f"slow2-{n}"] = (n, E.slow(((10, 22), (34, 46))))                       # replies 4 steps late twice
    return c


_COND = None


def conditions() -> dict:
    global _COND
    if _COND is None:
        _COND = _conditions()
    return _COND


# ----------------------------------------------------------------------------- arms
# the lease settings frozen in E3 (scripts/nc_e3_run.py FROZEN, arm v2); C_STAR is not the 1024 of Gemini 4 Argon there
# but the module's own value for the two Flash-Lite models (rescueenv/adapt_v2.py C_STAR_BY_MODEL: 9), set in build()
LEASES_E3 = dict(tau_out=4.0, tau_in=1.0, u_out=0.5, u_in=0.8, min_dwell=6, readmit_every=4, w=6, cap_unit="group")
ARMS = {
    # name: (design, spec overrides or None, phase)
    "coordinator": ("hierarchy", None, 1),
    "swarm": ("con-f10", None, 1),
    "oneway": ("mosaic-adapt-v1", None, 2),
    "leases": ("adapt-v2", LEASES_E3, 2),
    "v3": ("adapt-v3", None, 2),
}


def build(world: str, cond: str, arm, engine, seed: int):
    """arm: a name of ARMS, or (design, overrides) for development variants."""
    from natureswarm.rescueenv import adapt_v2 as A2
    from natureswarm.rescueenv import adapt_v3 as A3
    from natureswarm.rescueenv import events_r14 as E
    n, event = conditions()[cond]
    design, over = (ARMS[arm][0], ARMS[arm][1]) if isinstance(arm, str) else arm
    spec, c_star = None, 0
    if design in A2.VERSIONS:
        spec, c_star = dataclasses.replace(A2.get_spec(design), **(over or {})), 9
        assert all(A2.C_STAR_BY_MODEL[m] == c_star for m in MODELS)
    elif design in A3.VERSIONS:
        spec = dataclasses.replace(A3.get_spec(design), **(over or {}))
    return E.make(world, n, design, event, engine, seed, spec=spec, c_star=c_star)


# ----------------------------------------------------------------------------- one episode
def policy(d, rng):
    """Rule-based dry run: a random option for every decision and every order."""
    from natureswarm.rescueenv.run import random_policy
    out = random_policy(d, rng)
    for i in re.findall(r"^DRONE (\d+): <option number>", d.prompt, flags=re.M):
        out[f"drone{i}"] = rng.randint(1, d.n_options)
    return out


def path(stage: str, model: str, world: str, cond: str, arm: str, seed: int) -> Path:
    return OUT / stage / model / world / cond / arm / f"s{seed}.json"


def compact(res: dict) -> dict:
    """The parts of a mission result that the analysis reads (no trace, no per-choice rows)."""
    keep = ("score", "rescued", "victims", "dead", "first_rescue", "auc", "curve", "coverage", "lost", "lost_by",
            "trapped_rescued", "trapped_total", "late_rescued", "late_total", "counts", "tasks", "meter")
    rec = {k: res.get(k) for k in keep}
    rec["violations"] = (res.get("audit") or {}).get("violations")
    ev = res.get("events") or {}
    rec["events"] = {"orders": ev.get("orders"), "parked_at_end": ev.get("parked_at_end"), "log_rows": len(ev.get("log") or [])}
    sp = res.get("span") or {}
    calls = sp.get("calls") or []
    assign = sp.get("assign") or []
    rec["span"] = {"coord_calls": len(calls), "orders": int(sum(c[2] for c in calls)), "unreadable": int(sum(c[5] for c in calls)),
                   "largest_call": max((c[2] for c in calls), default=0),
                   "cross_district": sum(1 for a in assign if a[8] >= 0 and a[7] != a[8]), "assignments": len(assign),
                   "idle_ticks": sp.get("idle_ticks"), "alive_ticks": sp.get("alive_ticks")}
    rt = res.get("router") or {}
    if rt:
        rec["router"] = {"central_share": rt.get("central_share"), "first_switch": rt.get("first_switch"),
                         "all_switched": rt.get("all_switched"), "fired": rt.get("fired"), "alarm": rt.get("alarm"),
                         "switches": rt.get("switches")}
    a2 = res.get("adapt_v2") or {}
    if a2:
        rec["adapt_v2"] = {k: a2.get(k) for k in ("lease_changes", "leases", "orders", "final")}
    if res.get("adapt_v3"):
        rec["adapt_v3"] = res["adapt_v3"]
    return rec


def run_episode(model: str, world: str, cond: str, arm, seed: int, client, pol=None):
    """(compact record, engine). arm as in build()."""
    import nc_span_run as SR
    st = SR.engine_settings("rescue", model) if pol is None else {"max_output_tokens": 700}
    eng = SR.SpanEngine(client if pol is None else None, model, temperature=0.7, base_seed=seed, policy=pol, **st)
    t0 = time.time()
    try:
        res = build(world, cond, arm, eng, seed).run()
    except Exception:
        if eng.rec is not None and eng.rec.api_cost:
            ledger_row({"stage": "failed", "job": f"{model}/{world}/{cond}/{arm}/s{seed}", "api_usd": round(eng.rec.api_cost, 6)})
        raise
    rec = {"model": model, "world": world, "condition": cond, "n": conditions()[cond][0],
           "arm": arm if isinstance(arm, str) else arm[0], "seed": seed, **compact(res),
           "llm": eng.stats(), "api_usd": round(eng.rec.api_cost, 6) if eng.rec else 0.0,
           "calls": {"all": len(eng.rec.rows) if eng.rec else 0, "cached": eng.rec.cached if eng.rec else 0,
                     "base": sum(1 for x in eng.rec.rows if x[2] < 0) if eng.rec else 0,
                     "truncated": int(sum(1 for x in eng.rec.rows if x[5] in ("MAX_TOKENS", "length"))) if eng.rec else 0},
           "wall_s": round(time.time() - t0, 1)}
    return rec, eng


def store(p: Path, rec: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(p)


# ----------------------------------------------------------------------------- ledger
def ledger_row(row: dict):
    with _LOCK:
        OUT.mkdir(parents=True, exist_ok=True)
        with open(LEDGER, "a") as fh:
            fh.write(json.dumps({**row, "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")


def spent(stage: str = "") -> float:
    if not LEDGER.exists():
        return 0.0
    tot = 0.0
    for x in LEDGER.read_text().splitlines():
        if x.strip():
            r = json.loads(x)
            if not stage or str(r.get("stage", "")).startswith(stage):
                tot += float(r.get("api_usd", 0.0))
    return tot


class Budget:
    """No episode starts once the ledger + the reserves of the episodes in flight + its own projection would pass
    `hard` (the whole experiment), or once the stage's own spend would pass `stage_cap`."""

    def __init__(self, hard: float = HARD, stage: str = "", stage_cap: float = 0.0):
        self.hard, self.stage, self.stage_cap = hard, stage, stage_cap
        self.base, self.base_stage = spent(), spent(stage) if stage else 0.0
        self.paid, self.res, self.lock, self.stop = 0.0, 0.0, threading.Lock(), threading.Event()

    def reserve(self, proj: float) -> bool:
        with self.lock:
            if self.stop.is_set():
                return False
            over = self.base + self.paid + self.res + proj > self.hard
            if self.stage_cap and self.base_stage + self.paid + self.res + proj > self.stage_cap:
                over = True
            if over:
                self.stop.set()
                return False
            self.res += proj
            return True

    def settle(self, proj: float, paid: float):
        with self.lock:
            self.res -= proj
            self.paid += paid

    def total(self) -> float:
        return self.base + self.paid


# projected API cost per episode (US$): measured in development (experiments/r14/x3/dev) and the smoke test, by model and
# by the number of drones in the field; the adaptive arms are priced as the dearer of their two parts.
PROJ = {G25: {"coordinator": 0.0004, "swarm": 0.0017}, G31: {"coordinator": 0.0012, "swarm": 0.0050}}   # per drone


def projection(model: str, cond: str, design: str) -> float:
    n = conditions()[cond][0]
    per = PROJ[model]
    if design == "hierarchy":
        v = per["coordinator"]
    elif design in ("con-f10", "roost-v1", "mosaic-adapt-v1"):
        v = per["swarm"]
    else:                                               # adapt-v2, adapt-v3: drone calls and coordinator calls
        v = per["swarm"] + per["coordinator"]
    return n * v * 1.25


# ----------------------------------------------------------------------------- the registered grid
SEEDS = list(range(143000, 143010))                       # registered test seeds (never used in development)
DEV_SEED = 143905                                         # a development seed: the dry run and the smoke test
REG_CALM = ["none-8", "none-64"]                          # no event, at a small and at a large size
REG_EVENTS = ["reinforce-64", "outage2-8", "patchy-slow-32"]
REGISTERED = REG_CALM + REG_EVENTS
REG_MODELS = MODELS
REG_ARMS = ["coordinator", "swarm", "oneway", "v3"]         # Amendment A1: the leases arm is not run


def jobs(phase: int = 0) -> list:
    out = []
    for m in REG_MODELS:
        for w in WORLDS:
            for c in REGISTERED:
                for arm in REG_ARMS:
                    if phase and ARMS[arm][2] != phase:
                        continue
                    for s in SEEDS:
                        out.append((m, w, c, arm, s))
    return out


def run_jobs(js: list, stage: str, parallel: int, concurrency: int, budget: Budget, arms: dict = None) -> None:
    """js: (model, world, condition, arm name, seed); arms: name -> (design, overrides, ...) (default ARMS)."""
    from natureswarm.llm import LLMClient
    arms = arms or ARMS
    os.environ.setdefault("GEMINI_API_KEY", "placeholder")       # the network proxy injects the real key
    client = LLMClient(max_concurrency=concurrency, timeout_s=300, max_retries=30)
    js = [j for j in js if not path(stage, *j).exists()]
    js.sort(key=lambda j: (-conditions()[j[2]][0], j))
    print(f"{stage}: {len(js)} episodes to run; ledger US${spent():.2f} (cap US${CAP:.0f})", flush=True)
    t0, done, failed, skipped = time.time(), 0, 0, 0

    def one(j):
        m, w, c, name, s = j
        design, over = arms[name][0], arms[name][1]
        proj = projection(m, c, design)
        if not budget.reserve(proj):
            return None
        paid = 0.0
        try:
            rec, eng = run_episode(m, w, c, (design, over), s, client)
            rec["arm"], rec["design"], rec["overrides"] = name, design, over
            paid = rec["api_usd"]
            store(path(stage, m, w, c, name, s), rec)
            ledger_row({"stage": stage, "job": f"{m}/{w}/{c}/{name}/s{s}", "api_usd": paid})
            return rec
        finally:
            budget.settle(proj, paid)

    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {ex.submit(one, j): j for j in js}
        for f in as_completed(futs):
            j = futs[f]
            try:
                r = f.result()
                if r is None:
                    skipped += 1
                    continue
                done += 1
                a3 = r.get("adapt_v3") or {}
                print(f"[{done}/{len(js)}] {time.time() - t0:.0f}s {j[0][7:]}/{j[1]}/{j[2]}/{j[3]}/s{j[4]} score={r['score']:.3f} "
                      f"api=${r['api_usd']:.3f} cached={r['calls']['cached']}/{r['calls']['all']} wall={r['wall_s']:.0f}s "
                      + (f"changes={a3.get('n_changes')} follow={a3.get('follow_share'):.2f} " if a3 else "")
                      + f"total=${budget.total():.2f}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAILED", j, type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
    print(f"{stage}: done {done}, failed {failed}, not started (cap) {skipped}; {time.time() - t0:.0f}s; "
          f"ledger US${spent():.2f}", flush=True)


def registered() -> tuple:
    """The registration must be committed and must say that it was approved. (Work-in-progress snapshots of this
    repository are committed automatically, so a commit alone is not the review.)"""
    import subprocess

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    r = str(PROTOCOL.relative_to(ROOT))
    if not PROTOCOL.exists() or not git("ls-files", r):
        return False, f"{PROTOCOL.name} is not committed"
    lines = PROTOCOL.read_text().splitlines()
    if not any(x.startswith("Status: approved") for x in lines) or any(x.startswith("Status: awaiting review") for x in lines):
        return False, f"{PROTOCOL.name} has no line that starts with 'Status: approved' (it is still awaiting review)"
    if git("status", "--porcelain", "--", r):
        return False, f"{PROTOCOL.name} has changes that are not committed"
    first = git("log", "--diff-filter=A", "--format=%H", "--", r).splitlines()
    return True, (first[-1] if first else "")


def cmd_run(a):
    ok, why = registered()
    if not ok:
        raise SystemExit(f"not registered: {why}")
    if not REGISTERED:
        raise SystemExit("no registered condition")
    run_jobs(jobs(a.phase), "main", a.parallel, a.concurrency, Budget())


def cmd_dry(a):
    """Every registered condition and arm in both worlds on the development seed, with a rule-based policy."""
    rows = {}
    for w in WORLDS:
        for c in REGISTERED:
            for arm in REG_ARMS:
                rec, _ = run_episode("dry", w, c, arm, DEV_SEED, None, pol=policy)
                a3 = rec.get("adapt_v3") or {}
                rows[f"{w}/{c}/{arm}"] = {"score": round(rec["score"], 3), "decisions": rec["counts"]["decisions"],
                                          "coord_calls": rec["counts"]["coord_calls"], "violations": rec["violations"],
                                          "changes": a3.get("n_changes"), "follow_share": a3.get("follow_share"),
                                          "orders": a3.get("orders"), "meter_samples": len(rec["meter"]["samples"]),
                                          "wall_s": rec["wall_s"]}
                print(f"{w}/{c}/{arm}", rows[f"{w}/{c}/{arm}"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dry_run.json").write_text(json.dumps({"seed": DEV_SEED, "episodes_registered": len(jobs()), "rows": rows}, indent=1))
    print(len(rows), "dry episodes on seed", DEV_SEED, "; violations:", sum(r["violations"] or 0 for r in rows.values()),
          "; registered episodes:", len(jobs()), "(phase 1:", len(jobs(1)), ", phase 2:", len(jobs(2)), ")")


# the smoke test: four episodes on the development seed (which no development batch used), one per kind of cost
SMOKE = [(G25, "complex", "none-64", "v3", DEV_SEED), (G31, "complex", "reinforce-64", "v3", DEV_SEED),
         (G31, "simple", "outage2-8", "v3", DEV_SEED), (G25, "simple", "patchy-slow-32", "leases", DEV_SEED)]


def cmd_smoke(a):
    run_jobs(list(SMOKE), "smoke", 4, a.concurrency, Budget(stage="smoke", stage_cap=2.0))


def cmd_status(a):
    for ph in (1, 2):
        js = jobs(ph)
        print(f"phase {ph}: {sum(path('main', *j).exists() for j in js)} of {len(js)} stored")
    print(f"ledger US${spent():.2f} (dev US${spent('dev'):.2f}, smoke US${spent('smoke'):.2f}, main US${spent('main'):.2f}, "
          f"failed attempts US${spent('failed'):.2f}); cap US${CAP:.0f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dry")
    s = sub.add_parser("smoke")
    s.add_argument("--concurrency", type=int, default=96)
    r = sub.add_parser("run")
    r.add_argument("--phase", type=int, choices=[1, 2], required=True)
    r.add_argument("--parallel", type=int, default=12)
    r.add_argument("--concurrency", type=int, default=128)
    sub.add_parser("status")
    a = ap.parse_args()
    {"dry": cmd_dry, "smoke": cmd_smoke, "run": cmd_run, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
