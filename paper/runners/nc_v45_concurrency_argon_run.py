#!/usr/bin/env python3
"""v45 S1 'concurrency-argon-mosaic' (pre-registered in registrations/prereg_v45_concurrency-argon-mosaic.md):
Gemini 4 Argon's own neighbour-only Mosaic (mosaic-11101-con-f10, arm AM) and Argon's flat raw-report coordinator
(hierarchy, arm A) in the real-time simulation with at most K = 4 model calls in flight per team, rt-clustered and
rt-wildfire, 32 and 64 drones, held-out seeds 4500-4503; stage 2: Argon's Mosaic without a cap on the same seeds.

This file adds no simulation code. It is a wrapper of scripts/nc_v30_p_concurrency_run.py (P-concurrency), which is
itself the real-time study's registered code path (scripts/nc_realtime_crossing_run.py: episode(), run_entries(), the
Router / CallLog / ArgonGuard client stack, the ledger rule, Argon's settings: reply budget 32,768 tokens, default
reasoning, temperature 0.7, the per-call seed rule, study E3's registered speed 2.78 s, 18,300 and 86 tokens/s, ticks of
10 s). Changes, all at the wrapper level:
  - module paths: ledger, failure log and compact episode records in experiments/nc/v45/concurrency-argon-mosaic; the
    full episode records, decision logs, the per-call Argon log and claim files on /dev/shm (never in git);
  - the condition q4 maps to natureenv/realtime_queue.py capped(4) of the realistic layer at Argon's speed (P-concurrency's
    constraints()); the engine is QueuedEngine (equal to TimedEngine without a cap);
  - a compact record per episode (score, rescue curve, waiting share, queue waits, calls, tokens, list price, API spend);
  - the registered stopping rule (prereg section 7): blocks in the registered order, a block starts only if ledger +
    1.25 x its projection <= US$79.00 (and the v45 total stays within US$220); a hard guard refuses every new call once
    ledger + live spend reaches US$79.75.

  python3 scripts/nc_v45_concurrency_argon_run.py fake        # fake model through the whole stack, dev seed 7 (no spend)
  python3 scripts/nc_v45_concurrency_argon_run.py dry         # rule-based episodes, dev seed 7 (no spend)
  python3 scripts/nc_v45_concurrency_argon_run.py ping        # one Argon call (engineering ledger row)
  python3 scripts/nc_v45_concurrency_argon_run.py run --stage 1|2|all [--parallel 8] [--inflight-blocks 2]
  python3 scripts/nc_v45_concurrency_argon_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import collections
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_v30_p_concurrency_run as P  # noqa: E402
from natureswarm.natureenv.realtime_queue import QueuedEngine  # noqa: E402
from natureswarm.rescueenv import realtime_crossing as X  # noqa: E402

RC = P.RC
FSR = RC.FSR
OUT = ROOT / "experiments/nc/v45/concurrency-argon-mosaic"
V45 = ROOT / "experiments/nc/v45"
FULL = Path(os.environ.get("V45_S1_FULL", "/dev/shm/v45_s1"))
PREREG = ROOT / "paper_nc/notes/prereg_v45_concurrency-argon-mosaic.md"
CAP = 80.0                      # US$, prereg section 7
BLOCK_LIMIT = 79.00             # a block starts only if ledger + 1.25 x projection <= this
GUARD_LIMIT = 79.75             # no new call once ledger + live spend reaches this
V45_CAP = 220.0
SAFETY = 1.25
SEEDS = (4500, 4501, 4502, 4503)
DEV_SEED = 7                    # the real-time study's pilot seed: fake-model and dry runs only
SIZES = (32, 64)
WORLDS = X.WORLDS
ARGON = RC.ARGON
# arm label -> (real-time arm whose design and model it uses, condition)
ARMS = {"AM_q4": ("AM", "q4"), "A_q4": ("A", "q4"), "AM_unc": ("AM", "realistic")}
STAGE_ARMS = {"1": ("AM_q4", "A_q4"), "2": ("AM_unc",)}
# prereg section 7: per seed block, from the real-time study's ledger (list price)
ESTIMATE = {"1": 2 * (1.27 + 2.54) + 2 * (0.21 + 0.30), "2": 2 * (1.27 + 2.54)}
_orig_episode = RC.episode


# ----------------------------------------------------------------------------- plan
def entry(label: str, world: str, n: int, seed: int, stage: str = "main") -> dict:
    arm, cond = ARMS[label]
    e = RC.entry(arm, cond, world, n, seed, stage)
    e["label"] = label
    return e


def entries(labels=tuple(ARMS), seeds=SEEDS, sizes=SIZES, worlds=WORLDS) -> list:
    return [entry(lab, w, n, s) for s in seeds for lab in labels for w in worlds for n in sizes]


def blocks(stage: str) -> list:
    """Registered order (prereg section 7): stage 1 seed blocks 4500-4503 (8 episodes each), then stage 2 in the same seed
    order (4 episodes each)."""
    one = [("1", s) for s in SEEDS]
    two = [("2", s) for s in SEEDS]
    return {"1": one, "2": two, "all": one + two}[stage]


def block_entries(b) -> list:
    st, s = b
    return entries(labels=STAGE_ARMS[st], seeds=(s,))


# ----------------------------------------------------------------------------- paths and compact records
def compact_path(e: dict, out: Path = None) -> Path:
    out = out or OUT
    return (out / "episodes" / e["cond"] / e["mission"] / e["design"] / f"s{e['seed']}.json")


def compact(rec: dict) -> dict:
    """The compact episode record kept in git (prereg section 2: score, eff, waiting share, queue waits, calls, tokens,
    list price, API spend)."""
    res = rec["result"]
    rt = res.get("realtime") or {}
    mesh = rt.get("mesh") or {}
    C = rec.get("calls") or []
    q = dict((rec.get("llm") or {}).get("queue") or {})
    rows = q.pop("rows", [])
    waits = sorted(r[2] for r in rows)
    pq = (lambda f: waits[min(len(waits) - 1, int(f * len(waits)))] if waits else 0.0)
    q.update({"p50_wait_s": pq(0.5), "p90_wait_s": pq(0.9)})
    prompt = sum(c[0] for c in C)
    out = sum(c[1] + c[2] for c in C)
    curve = res.get("curve") or []
    applied, stale = rt.get("orders_applied", 0), rt.get("orders_stale", 0)
    tm = rec.get("timing") or []
    return {
        "arm": rec["arm"], "condition": rec["condition"], "mission": rec["mission"], "world": rec["world"],
        "n": int(rec["n"]), "design": rec["design"], "model": rec["model"], "seed": int(rec["seed"]),
        "stage": rec["stage"], "constraints": rec.get("constraints"),
        "score": float(res["score"]), "curve": [round(float(x), 4) for x in curve],
        "eff": round(sum(curve) / len(curve), 6) if curve else None,
        "wait_share": rt.get("wait_share"), "first_action": rt.get("first_action"),
        "coord_cycles": rt.get("coord_cycles", 0), "orders_applied": applied, "orders_stale": stale,
        "reports_at_base": rt.get("reports_at_base", 0),
        "mesh": {k: mesh.get(k) for k in ("delivered_up", "delivered_contact", "rx_dropped", "transmissions")},
        "queue": q,
        "calls": len(C), "prompt_tokens": prompt, "output_tokens": out, "reasoning_tokens": sum(c[2] for c in C),
        "truncated": sum(1 for c in C if c[3] in ("MAX_TOKENS", "length")),
        "api_failures": sum(1 for c in C if str(c[3]).startswith("API_")),
        "cached_calls": sum(1 for c in C if c[4]),
        "list_usd": round(RC.list_cost(rec["model"], prompt, out), 6),
        "api_usd": float((rec.get("api") or {}).get("cost_usd", 0.0)),
        "sim_call_s": round(float(sum(t[4] for t in tm)), 2),
        "wall_s": rec.get("wall_s")}


def episode(e: dict, client, policy=None) -> dict:
    """The real-time study's episode(); a run with a client also writes the compact record (the 'done' marker)."""
    cp = compact_path(e)
    if policy is None and cp.exists() and not RC.ep_path(e).exists():
        raise RuntimeError(f"compact record exists but the full record is gone: {cp}")
    rec = _orig_episode(e, client, policy)
    if policy is None:
        cp.parent.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_suffix(".tmp")
        tmp.write_text(json.dumps(compact(rec), indent=0))
        tmp.rename(cp)
    return rec


def done(e: dict) -> bool:
    return compact_path(e).exists()


def point_paths(out: Path = OUT, full: Path = FULL):
    global OUT
    P.point_paths(full)            # constraints q<K> (capped realistic at the model's speed), QueuedEngine
    OUT = out
    RC.OUT = full
    RC.LEDGER = out / "spend.jsonl"
    RC.CALL_LOG = full / "argon_calls.jsonl"
    RC.FAIL_LOG = out / "argon_failures.jsonl"
    RC.CLAIMS = full / "claims"
    RC.DRY = out / "dry_run.json"
    RC.PROJECTIONS = out / "projections.json"
    RC.PREREG = PREREG
    RC.episode = episode
    RC.done = done
    assert RC.TimedEngine is QueuedEngine
    out.mkdir(parents=True, exist_ok=True)
    full.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------- spend
def v45_others() -> float:
    """The other v45 studies' ledgers (each in the frontier-span ledger format)."""
    tot = 0.0
    for p in sorted(V45.glob("*/spend.jsonl")):
        if p.parent.name == OUT.name:
            continue
        try:
            tot += FSR.ledger_total(p)
        except Exception:  # noqa: BLE001 - a ledger in another format: sum its api_usd fields
            for line in p.read_text().splitlines():
                try:
                    tot += float(json.loads(line).get("api_usd", 0.0))
                except (ValueError, AttributeError):
                    pass
    return tot


class Guard(P.CapGuard):
    """P-concurrency's CapGuard with the registered margin: no new call once ledger + live spend >= US$79.75."""

    def generate(self, model, user, system=None, **kw):
        if self.spent() >= GUARD_LIMIT:
            raise RuntimeError(f"cap guard: spend reached ${GUARD_LIMIT:.2f}")
        r = self.client.generate(model, user, system, **kw)
        self.failures = getattr(self.client, "failures", 0)
        return r


def make_client(proc: str, concurrency: int, argon_concurrency: int):
    inner, router = RC.make_client(concurrency, proc, argon_concurrency, 30)
    return Guard(inner, router, proc, CAP), router


def block_measured(b):
    es = block_entries(b)
    if not all(done(e) for e in es):
        return None
    return sum(json.loads(compact_path(e).read_text())["api_usd"] for e in es)


def block_projection(b) -> float:
    st, _ = b
    meas = [m for m in (block_measured(x) for x in blocks(st)) if m is not None]
    return sum(meas) / len(meas) if meas else ESTIMATE[st]


# ----------------------------------------------------------------------------- the registered blocks
def run_blocks(stage: str, client, router, proc: str, parallel: int, inflight_blocks: int = 1) -> dict:
    """Blocks start in the registered order. With inflight_blocks > 1 the next block may start while earlier ones run,
    but only if ledger + 1.25 x (projections of every block still running) + 1.25 x its projection <= US$79.00 (stricter
    than the registered rule, which counts only the ledger); if that fails while blocks run, it waits for them and
    applies the registered rule (ledger + 1.25 x projection) when nothing runs."""
    running = {}                  # block -> (thread, projection)
    result = {"stopped": None, "failed": []}
    lk = threading.Lock()

    def go(b):
        es = [e for e in block_entries(b) if not done(e)]
        st = RC.run_entries(es, client, router, proc, parallel, cap=GUARD_LIMIT)
        print(f"block {b} done: {st}; ledger ${RC.ledger_total():.3f}", flush=True)
        if st["failed"] or st["stopped"]:
            with lk:
                result["failed"].append(list(b))

    for b in blocks(stage):
        if not [e for e in block_entries(b) if not done(e)]:
            continue
        if b[0] == "2":
            for x in blocks("1"):
                if x[1] == b[1]:
                    while x in running and running[x][0].is_alive():
                        time.sleep(30)
            if not all(done(e) for e in block_entries(("1", b[1]))):
                print(f"stage-2 block {b} needs the stage-1 block of its seed", flush=True)
                result["stopped"] = f"stage 1 seed {b[1]} incomplete"
                break
        proj = block_projection(b)
        while True:
            for x in [x for x, (t, _) in running.items() if not t.is_alive()]:
                running.pop(x)
            if result["failed"]:
                break
            spent = RC.ledger_total()
            held = sum(SAFETY * p for _, p in running.values())
            others = v45_others()
            fits = spent + held + SAFETY * proj <= BLOCK_LIMIT and others + spent + held + SAFETY * proj <= V45_CAP
            if fits and len(running) < inflight_blocks:
                break
            if not running:
                break
            time.sleep(30)
        if result["failed"]:
            print(f"stopping: a block failed {result['failed']}", flush=True)
            result["stopped"] = "block failed"
            break
        spent, others = RC.ledger_total(), v45_others()
        held = sum(SAFETY * p for _, p in running.values())
        if spent + held + SAFETY * proj > BLOCK_LIMIT or others + spent + held + SAFETY * proj > V45_CAP:
            print(f"stop: block {b}: ledger ${spent:.3f} + held ${held:.2f} + {SAFETY} x ${proj:.3f} > "
                  f"${BLOCK_LIMIT:.2f} (v45 others ${others:.2f})", flush=True)
            RC.ledger_write({"row": "stop", "proc": proc, "block": list(b), "ledger_usd": round(spent, 6),
                             "projected_usd": round(proj, 6), "v45_others_usd": round(others, 4)})
            result["stopped"] = f"block {b}"
            break
        print(f"block {b} starts: ledger ${spent:.3f}; held ${held:.2f}; projected ${proj:.3f}; "
              f"v45 others ${others:.2f}", flush=True)
        RC.ledger_write({"row": "block_start", "proc": proc, "block": list(b), "ledger_usd": round(spent, 6),
                         "held_usd": round(held, 4), "projected_usd": round(proj, 6)})
        t = threading.Thread(target=go, args=(b,), daemon=False)
        t.start()
        running[b] = (t, proj)
        time.sleep(5)
    for t, _ in list(running.values()):
        t.join()
    return result


# ----------------------------------------------------------------------------- no-spend checks (development seed)
def fake(sizes=(32,), worlds=("wildfire",)) -> dict:
    """The whole stack with a fake model (always option 1) on the development seed, each arm, in a temp dir."""
    import tempfile
    from natureswarm.llm import FakeLLM
    tmp = Path(tempfile.mkdtemp(prefix="v45s1_fake_", dir=os.environ.get("TMPDIR")))
    point_paths(tmp / "out", tmp / "full")
    fk = FakeLLM(lambda m, s, u: "Option 1 is fine.\nDECISION: 1\n" + "\n".join(
        f"DRONE {i}: 1" for i in range(256)))

    class Rt:
        def spend(self):
            return fk.stats.snapshot()["total"]

    client = Guard(fk, Rt(), "fake", CAP)
    res = {}
    for lab in ARMS:
        for w in worlds:
            for n in sizes:
                e = entry(lab, w, n, DEV_SEED, "fake")
                RC.run_entries([e], client, Rt(), "fake", 1, cap=GUARD_LIMIT)
                c = json.loads(compact_path(e).read_text())
                res[f"{lab}|{w}|{n}"] = {k: c[k] for k in ("score", "calls", "wait_share", "list_usd")} | {
                    "mean_wait_s": c["queue"].get("mean_wait_s"), "inflight": c["queue"].get("inflight")}
    print("fake:", json.dumps(res, indent=1), "dir", tmp)
    return res


def dry() -> dict:
    """Rule-based episodes (scripts/nc_span_run.py dry_policy) on the development seed: calls, prompt characters,
    waiting share and queue waits per arm, world and size (nothing is written but dry_run.json)."""
    import nc_span_run as SR
    point_paths()
    path = OUT / "dry_run.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for w in WORLDS:
        for n in SIZES:
            for lab in ARMS:
                key = f"{lab}|{w}|{n}"
                if key in res:
                    continue
                rows = []
                e = entry(lab, w, n, DEV_SEED, "dry")
                rec = RC.episode(e, None, policy=SR.dry_policy(rows))
                q = rec["llm"].get("queue", {})
                res[key] = {"calls": len(rows), "chars": sum(r[1] for r in rows), "score": rec["result"]["score"],
                            "wait_share": round(rec["result"]["realtime"]["wait_share"], 4),
                            "mean_wait_s": q.get("mean_wait_s", 0.0), "max_wait_s": q.get("max_wait_s", 0.0),
                            "share_over_tick": q.get("share_wait_over_tick", 0.0), "wall_s": rec["wall_s"]}
                print(key, res[key], flush=True)
                path.write_text(json.dumps(res, indent=1))
    return res


def ping():
    """One Argon call through the study's client stack (an engineering ledger row; no episode)."""
    point_paths()
    from natureswarm.rescueenv.run import thinking_for
    client, router = make_client(f"ping-{os.getpid()}", 4, 4)
    r = client.generate(ARGON, "Reply with the single word OK.", None, temperature=0.7, seed=1,
                        max_output_tokens=RC.ARGON_BUDGET, thinking=thinking_for(ARGON))
    cost = RC.list_cost(ARGON, r.prompt_tokens, r.output_tokens + r.thought_tokens)
    RC.ledger_write({"row": "check", "stage": "engineering", "model": ARGON, "text": r.text[:20],
                     "finish": str(r.finish_reason), "cached": bool(r.cached), "latency_s": round(r.latency_s, 2),
                     "api_usd": 0.0 if r.cached else round(cost, 6)})
    print("ping:", repr(r.text[:20]), r.finish_reason, f"{r.latency_s:.1f}s", f"${cost:.6f}", "cached" if r.cached else "")


def status():
    point_paths()
    print(f"ledger total ${RC.ledger_total():.3f} of ${CAP:.2f}; v45 others ${v45_others():.2f}")
    by = collections.defaultdict(lambda: [0, 0])
    for lab in ARMS:
        for e in entries(labels=(lab,)):
            k = (lab, e["seed"])
            by[k][0] += 1
            by[k][1] += int(done(e))
    for k, (a, b) in sorted(by.items()):
        print(f"  {k[0]:7s} s{k[1]} {b}/{a}")


def registered() -> tuple:
    keep = P.PREREG
    P.PREREG = PREREG
    try:
        return P.registered()
    finally:
        P.PREREG = keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fake", "dry", "ping", "run", "status"])
    ap.add_argument("--stage", default="1", choices=["1", "2", "all"])
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--inflight-blocks", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--argon-concurrency", type=int, default=48)
    a = ap.parse_args()
    if a.cmd == "status":
        return status()
    if a.cmd == "fake":
        return fake()
    if a.cmd == "dry":
        return dry()
    if a.cmd == "ping":
        return ping()
    ok, why = registered()
    if not ok:
        raise SystemExit(f"runs need the committed and pushed registration: {why}")
    if "### Z0" not in PREREG.read_text():
        raise SystemExit("runs need amendment Z0 (code hashes) committed in the pre-registration")
    point_paths()
    proc = f"run-{os.getpid()}"
    client, router = make_client(proc, a.concurrency, a.argon_concurrency)
    print(json.dumps(run_blocks(a.stage, client, router, proc, a.parallel, a.inflight_blocks)), flush=True)
    print(f"ledger ${RC.ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
