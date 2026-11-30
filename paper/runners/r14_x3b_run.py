#!/usr/bin/env python3
"""Runner of round-14 experiment X-3b (registration registrations/prereg_r14_x3b.md): adapt-v3, exactly as frozen in
X-3 (rescueenv/adapt_v3.py VERSIONS, no constant changed), with Gemini 4 Argon, the one model of the manuscript whose
coordinator leads the same model's NatureSwarm in turn-based time.

Setting: the span worlds (simple, complex), 32 drones in four districts, turn-based. Conditions (those of
scripts/r14_x3_run.py): none-32 (no event) and outage2-32 (the base network silent in steps 10 to 21 and 34 to 45).
Arms, every call by Gemini 4 Argon (engine settings of scripts/nc_frontier_span_run.py: the model's default reasoning,
reply budget 32,768 tokens, temperature 0.7):
  coordinator  hierarchy      phase 1
  swarm        con-f10        phase 1     NatureSwarm, default setting
  v3           adapt-v3       phase 2     so that calls it shares with the coordinator come from the call cache
This script builds every episode with scripts/r14_x3_run.py (build, compact, the ledger), which it does not change.

Output: experiments/r14/x3/x3b-main/gemini-4-argon/<world>/<condition>/<arm>/s<seed>.json (smoke test: x3b-smoke).
Spend: the ledger of X-3, experiments/r14/x3/spend.jsonl, stages x3b-main, x3b-smoke and x3b-failed, so that the
US$200 cap of X-3 covers both studies. The extension's own cap is US$100, smoke test included: no episode starts once
the extension's ledger, the reserves of the episodes in flight and the episode's projection would pass US$97 (or the
whole ledger US$195), and no call is sent once the extension's spend passes US$99.50. A stored episode is never rerun.
Gemini 4 Argon episodes are long (every drone call reasons), so a run that is stopped (SIGTERM, Ctrl-C) first writes the
cost of the calls its unfinished episodes have made to the ledger (stage x3b-failed); those calls are in the call cache,
and a rerun replays them at no cost and goes on from there. `reconcile` does the same after a run that died without
that chance: it replays the unfinished episodes from the cache alone (no call is sent) and books what they cost.

  python3 scripts/r14_x3b_run.py dry                      # every condition and arm, one seed, no model call
  python3 scripts/r14_x3b_run.py smoke                    # three episodes on the development seed (at most US$4)
  python3 scripts/r14_x3b_run.py run --phase 1 [--parallel 16]
  python3 scripts/r14_x3b_run.py run --phase 2
  python3 scripts/r14_x3b_run.py status
  python3 scripts/r14_x3b_run.py reconcile [--stage x3b-smoke]   # book the cached calls of unfinished episodes (no call)
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import os
import signal
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import r14_x3_run as R  # noqa: E402

PROTOCOL = ROOT / "paper_nc/notes/prereg_r14_x3b.md"
ARGON = "gemini-4-argon"
MAIN, SMOKE_STAGE, FAILED = "x3b-main", "x3b-smoke", "x3b-failed"
EXT_CAP, EXT_HARD, CALL_GUARD = 100.0, 97.0, 99.5         # the extension, smoke test included
SMOKE_CAP = 4.0
WORLDS = list(R.WORLDS)
CALM, EVENT = "none-32", "outage2-32"
CONDS = [CALM, EVENT]
ARMS = {"coordinator": 1, "swarm": 1, "v3": 2}            # arm -> phase (designs: scripts/r14_x3_run.py ARMS)
SEEDS = list(range(143100, 143107))                       # the seven registered seeds (section 5 of the registration)
DEV_SEED = 143904                                         # development seed of X-3 that no episode has used
# projected API cost per episode (US$), a little above the measured ones (registration, section 11): the smoke test
# for the coordinator and adapt-v3, stored episodes of P-frontier-own for NatureSwarm run by Argon with 32 drones
PROJ = {"coordinator": 0.33, "swarm": 1.80, "v3": 1.15}


def path(stage: str, world: str, cond: str, arm: str, seed: int) -> Path:
    return R.path(stage, ARGON, world, cond, arm, seed)


def ext_spent() -> float:
    return R.spent("x3b")


class BudgetStop(RuntimeError):
    pass


_INFLIGHT = {}                                             # job name -> engine of an episode that is running


def _booked(job: str) -> float:
    """What the ledger already holds for the unfinished attempts of a job."""
    if not R.LEDGER.exists():
        return 0.0
    tot = 0.0
    for x in R.LEDGER.read_text().splitlines():
        if x.strip():
            r = json.loads(x)
            if r.get("stage") == FAILED and str(r.get("job", "")).startswith(job):
                tot += float(r.get("api_usd", 0.0))
    return tot


def _on_signal(signum, frame):
    """A stopped run books the calls its unfinished episodes have paid for, then exits."""
    for job, eng in list(_INFLIGHT.items()):
        cost = eng.rec.api_cost if eng.rec is not None else 0.0
        if cost:
            R.ledger_row({"stage": FAILED, "job": f"{job} (interrupted)", "api_usd": round(cost, 6)})
    os._exit(1)


class CallGuard:
    """Client wrapper: no call is sent once this process's spend plus the stage's ledger at start passes `limit`."""

    def __init__(self, client, base: float, limit: float):
        self.client, self.stats, self.base, self.limit = client, client.stats, base, limit
        self.paid, self._lk = 0.0, threading.Lock()

    def generate(self, model, user, system=None, **kw):
        with self._lk:
            if self.base + self.paid >= self.limit:
                raise BudgetStop(f"spend guard: US${self.base + self.paid:.2f} of US${self.limit:.2f}")
        r = self.client.generate(model, user, system, **kw)
        if not r.cached:
            with self._lk:
                self.paid += float(r.cost_usd)
        return r


def run_episode(world: str, cond: str, arm: str, seed: int, client, pol=None):
    """(compact record, engine); the record of scripts/r14_x3_run.py with Gemini 4 Argon's engine settings."""
    import nc_frontier_span_run as FSR
    import nc_span_run as SR
    st = FSR.engine_settings("rescue", ARGON) if pol is None else {"max_output_tokens": 700}
    eng = SR.SpanEngine(client if pol is None else None, ARGON if pol is None else "dry", temperature=0.7, base_seed=seed,
                        policy=pol, **st)
    t0 = time.time()
    job = f"{ARGON}/{world}/{cond}/{arm}/s{seed}"
    if pol is None:
        _INFLIGHT[job] = eng
    try:
        res = R.build(world, cond, arm, eng, seed).run()
    except Exception:
        _INFLIGHT.pop(job, None)
        if eng.rec is not None and eng.rec.api_cost:
            R.ledger_row({"stage": FAILED, "job": job, "api_usd": round(eng.rec.api_cost, 6)})
        raise
    rows = eng.rec.rows if eng.rec else []
    rec = {"model": ARGON if pol is None else "dry", "world": world, "condition": cond, "n": R.conditions()[cond][0],
           "arm": arm, "design": R.ARMS[arm][0], "seed": seed, **R.compact(res), "llm": eng.stats(), "engine": st,
           "api_usd": round(eng.rec.api_cost, 6) if eng.rec else 0.0,
           "calls": {"all": len(rows), "cached": eng.rec.cached if eng.rec else 0, "base": sum(1 for x in rows if x[2] < 0),
                     "truncated": int(sum(1 for x in rows if x[5] in ("MAX_TOKENS", "length"))),
                     "mean_latency_s": round(sum(x[7] for x in rows) / len(rows), 2) if rows else None},
           "wall_s": round(time.time() - t0, 1)}
    return rec, eng


def jobs(phase: int = 0) -> list:
    """(world, condition, arm, seed), seed by seed, so that a run cut short leaves complete seeds."""
    return [(w, c, arm, s) for s in SEEDS for w in WORLDS for c in CONDS for arm, ph in ARMS.items() if not phase or ph == phase]


def run_jobs(js: list, stage: str, parallel: int, concurrency: int, stage_cap: float, guard_limit: float) -> None:
    import nc_frontier_span_run as FSR
    from natureswarm.llm import LLMClient
    os.environ.setdefault("GEMINI_API_KEY", "placeholder")       # the network proxy injects the real key
    FSR.register_price()                                         # Gemini 4 Argon's list price (marsi/llm.py lacks it)
    js = [j for j in js if not path(stage, *j).exists()]
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    base = R.spent(stage) if stage == SMOKE_STAGE else ext_spent()
    client = CallGuard(LLMClient(max_concurrency=concurrency, timeout_s=900, max_retries=30), base, guard_limit)
    budget = R.Budget(hard=R.HARD, stage=(stage if stage == SMOKE_STAGE else "x3b"), stage_cap=stage_cap)
    print(f"{stage}: {len(js)} episodes to run; extension US${ext_spent():.2f} of US${EXT_CAP:.0f}; ledger of X-3 "
          f"US${R.spent():.2f} of US${R.CAP:.0f}", flush=True)
    t0, done, failed, skipped = time.time(), 0, 0, 0

    def one(j):
        w, c, arm, s = j
        proj = PROJ[arm]
        if not budget.reserve(proj):
            return None
        paid = 0.0
        try:
            rec, _ = run_episode(w, c, arm, s, client)
            paid = rec["api_usd"]
            R.store(path(stage, w, c, arm, s), rec)
            R.ledger_row({"stage": stage, "job": f"{ARGON}/{w}/{c}/{arm}/s{s}", "api_usd": paid})
            _INFLIGHT.pop(f"{ARGON}/{w}/{c}/{arm}/s{s}", None)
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
                print(f"[{done}/{len(js)}] {time.time() - t0:.0f}s {'/'.join(map(str, j))} score={r['score']:.3f} "
                      f"api=${r['api_usd']:.3f} cached={r['calls']['cached']}/{r['calls']['all']} wall={r['wall_s']:.0f}s "
                      + (f"changes={a3.get('n_changes')} follow={a3.get('follow_share'):.2f} " if a3 else "")
                      + f"extension=${budget.base_stage + budget.paid:.2f}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAILED", j, type(e).__name__, str(e)[:300], flush=True)
                if not isinstance(e, BudgetStop):
                    traceback.print_exc()
    print(f"{stage}: done {done}, failed {failed}, not started (cap) {skipped}; {time.time() - t0:.0f}s; extension "
          f"US${ext_spent():.2f}; ledger of X-3 US${R.spent():.2f}", flush=True)


def registered() -> tuple:
    """As scripts/r14_x3_run.py: the registration must be committed and its status line must say approved."""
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
    return True, ""


def frozen_design() -> tuple:
    """adapt-v3 must be the file registered in X-3 (its hash in registrations/prereg_r14_x3.md, section 14)."""
    import hashlib
    import re
    h = hashlib.sha256((ROOT / "rescueenv/adapt_v3.py").read_bytes()).hexdigest()
    m = re.search(r"^\| rescueenv/adapt_v3\.py \(new\) \| ([0-9a-f]{64}) \|$", R.PROTOCOL.read_text(), flags=re.M)
    return bool(m and m.group(1) == h), h


def cmd_run(a):
    ok, why = registered()
    if not ok:
        raise SystemExit(f"not registered: {why}")
    ok, h = frozen_design()
    if not ok:
        raise SystemExit(f"rescueenv/adapt_v3.py ({h[:12]}) is not the file registered in X-3")
    run_jobs(jobs(a.phase), MAIN, a.parallel, a.concurrency, EXT_HARD, CALL_GUARD)


def cmd_dry(a):
    rows = {}
    for w in WORLDS:
        for c in CONDS:
            for arm in ARMS:
                rec, _ = run_episode(w, c, arm, DEV_SEED, None, pol=R.policy)
                a3 = rec.get("adapt_v3") or {}
                rows[f"{w}/{c}/{arm}"] = {"score": round(rec["score"], 3), "decisions": rec["counts"]["decisions"],
                                          "coord_calls": rec["counts"]["coord_calls"], "violations": rec["violations"],
                                          "changes": a3.get("n_changes"), "follow_share": a3.get("follow_share"),
                                          "orders": a3.get("orders"), "meter_samples": len(rec["meter"]["samples"])}
                print(f"{w}/{c}/{arm}", rows[f"{w}/{c}/{arm}"], flush=True)
    out = R.OUT / "x3b_dry_run.json"
    out.write_text(json.dumps({"seed": DEV_SEED, "episodes_registered": len(jobs()), "frozen_design": frozen_design()[0],
                               "rows": rows}, indent=1))
    print(len(rows), "dry episodes on seed", DEV_SEED, "; violations:", sum(r["violations"] or 0 for r in rows.values()),
          "; registered episodes:", len(jobs()), "(phase 1:", len(jobs(1)), ", phase 2:", len(jobs(2)), "); adapt-v3 is the "
          "file registered in X-3:", frozen_design()[0])


# the smoke test: three episodes on the development seed, the cheap one and the two whose cost is not known from stored
# episodes (NatureSwarm run by Argon with 32 drones is: experiments/nc/v30/P-frontier-own)
SMOKE = [("complex", CALM, "coordinator", DEV_SEED), ("complex", CALM, "v3", DEV_SEED), ("simple", EVENT, "v3", DEV_SEED)]


def cmd_smoke(a):
    # the three start together; the call guard is the hard stop at US$4.00 of smoke-stage spend
    run_jobs(list(SMOKE), SMOKE_STAGE, 3, a.concurrency, SMOKE_CAP + 0.5, SMOKE_CAP)


class CacheOnly:
    """Client for `reconcile`: answers from the call cache and sends nothing; it adds up what the cached calls cost."""

    def __init__(self):
        from natureswarm.llm import LLMClient, Stats
        self.inner, self.stats, self.cost, self._lk = LLMClient(max_concurrency=1, max_retries=0), Stats(), 0.0, threading.Lock()

    def generate(self, model, user, system=None, *, temperature=0.0, seed=0, max_output_tokens=2048, thinking=None, **kw):
        gen = {"temperature": temperature, "seed": seed, "maxOutputTokens": max_output_tokens}
        if thinking is not None:
            gen["thinkingConfig"] = {"thinkingBudget": thinking} if isinstance(thinking, int) else {"thinkingLevel": thinking}
        body = {"contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": gen}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        r = self.inner._read_cache(self.inner.cache_key({"model": model, "body": body}))
        if r is None:
            raise BudgetStop("not in the call cache")
        r.cached = True
        with self._lk:
            self.cost += float(r.cost_usd)
        return r


def cmd_reconcile(a):
    """For every episode of the stage that is not stored: replay it from the call cache alone and book, as x3b-failed,
    the cost of its cached calls that the ledger does not hold yet. Run it only while no run of this script is active."""
    import nc_frontier_span_run as FSR
    os.environ.setdefault("GEMINI_API_KEY", "placeholder")       # the client is built but sends nothing
    FSR.register_price()
    js = list(SMOKE) if a.stage == SMOKE_STAGE else jobs()
    for w, c, arm, s in js:
        if path(a.stage, w, c, arm, s).exists():
            continue
        job, client = f"{ARGON}/{w}/{c}/{arm}/s{s}", CacheOnly()
        try:
            run_episode(w, c, arm, s, client)
        except Exception as e:  # noqa: BLE001  (the replay stops at the first call that is not cached)
            if not isinstance(e, BudgetStop) and "not in the call cache" not in str(e):
                print("  replay error", job, type(e).__name__, str(e)[:200])
        _INFLIGHT.pop(job, None)
        owed = round(client.cost - _booked(job), 6)
        print(f"{job}: cached calls US${client.cost:.4f}, booked US${_booked(job):.4f}, to book US${max(0.0, owed):.4f}")
        if owed > 0.0005:
            R.ledger_row({"stage": FAILED, "job": f"{job} (reconciled from the call cache)", "api_usd": owed})
    print(f"extension US${ext_spent():.2f}; ledger of X-3 US${R.spent():.2f}")


def cmd_status(a):
    for ph in (1, 2):
        js = jobs(ph)
        print(f"phase {ph}: {sum(path(MAIN, *j).exists() for j in js)} of {len(js)} stored")
    print(f"extension US${ext_spent():.2f} of US${EXT_CAP:.0f} (smoke US${R.spent(SMOKE_STAGE):.2f}, registered run "
          f"US${R.spent(MAIN):.2f}, failed attempts US${R.spent(FAILED):.2f}); ledger of X-3 US${R.spent():.2f} of "
          f"US${R.CAP:.0f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dry")
    s = sub.add_parser("smoke")
    s.add_argument("--concurrency", type=int, default=48)
    r = sub.add_parser("run")
    r.add_argument("--phase", type=int, choices=[1, 2], required=True)
    r.add_argument("--parallel", type=int, default=16)
    r.add_argument("--concurrency", type=int, default=64)
    sub.add_parser("status")
    c = sub.add_parser("reconcile")
    c.add_argument("--stage", default=MAIN, choices=[MAIN, SMOKE_STAGE])
    a = ap.parse_args()
    {"dry": cmd_dry, "smoke": cmd_smoke, "run": cmd_run, "status": cmd_status, "reconcile": cmd_reconcile}[a.cmd](a)


if __name__ == "__main__":
    main()
