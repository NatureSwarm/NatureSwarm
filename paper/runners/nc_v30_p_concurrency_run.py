#!/usr/bin/env python3
"""P-concurrency (pre-registered in registrations/prereg_p-concurrency.md): the real-time study's two decentralized
arms run by Gemini 2.5 Flash-Lite (Mosaic with contact relay and fade 10, arm M; threshold2, arm T) under the realistic
constraints with at most K calls in flight per episode (natureenv/realtime_queue.py: one FIFO queue, K servers), K = 4
and K = 16, both rt worlds, 16-256 drones, seeds 0-3 (the real-time study's seeds), against the stored cells of that
study (Gemini 4 Argon's flat coordinator, which makes one call at a time, and the same arms without a cap).

This file adds no simulation code. It runs the real-time study's registered code path (scripts/nc_realtime_crossing_run.py:
episode(), run_entries(), the Router / CallLog / ArgonGuard client stack, the ledger rule, the Flash-Lite settings: 700-
token replies, thinking budget 0, temperature 0.7, the per-call seed rule, the registered speed 0.47 s, 18,300 and 324
tokens/s, ticks of 10 s) with three changes, all at the wrapper level (flags, not a fork): the module paths point at this
study's directory; the conditions q4 and q16 map to natureenv/realtime_queue.py capped(K) (REALISTIC plus the cap); the
engine is QueuedEngine, which equals TimedEngine when no cap is set. A spend guard refuses any new call once this
study's ledger total plus the live client spend reaches the cap.

  python3 scripts/nc_v30_p_concurrency_run.py fake       # fake model through the whole stack (no spend, temp dir)
  python3 scripts/nc_v30_p_concurrency_run.py dry        # rule-based episodes: calls, prompt size, waits (no spend)
  python3 scripts/nc_v30_p_concurrency_run.py replay     # stored call timings through the queue (no spend)
  python3 scripts/nc_v30_p_concurrency_run.py project [--write]
  python3 scripts/nc_v30_p_concurrency_run.py ping       # one call (engineering ledger row)
  python3 scripts/nc_v30_p_concurrency_run.py run --stage 1|2|all [--parallel 6]   # the registered blocks, in order
  python3 scripts/nc_v30_p_concurrency_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import collections
import glob
import heapq
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_realtime_crossing_run as RC  # noqa: E402
from natureswarm.natureenv.realtime import REALISTIC  # noqa: E402
from natureswarm.natureenv.realtime_queue import QueuedEngine, capped  # noqa: E402
from natureswarm.rescueenv import realtime_crossing as X  # noqa: E402

OUT = ROOT / "experiments/nc/v30/P-concurrency"
STORED = ROOT / "experiments/nc/realtime_crossing"
PREREG = ROOT / "paper_nc/notes/prereg_p-concurrency.md"
CAP = 15.0                                 # US$, approved cap (paper_nature/notes/v28_experiment_proposals.md)
GUARD_MARGIN = 0.10                        # refuse new calls this close to the cap
KS = (4, 16)
ARMS = {"M": X.MOSAIC_CF, "T": X.THRESHOLD2}
SIZES = X.SIZES
WORLDS = X.WORLDS
SEEDS = (0, 1, 2, 3)                       # the real-time study's seeds (seed 4 was cut there; 5+ never used)
SAFETY = 1.25
_orig_constraints = RC.constraints


def cond_of(k: int) -> str:
    return f"q{k}"


def constraints(cond: str, model: str):
    """q<K>: the realistic layer (REALISTIC, the model's registered speed) with at most K calls in flight."""
    if cond.startswith("q") and cond[1:].isdigit():
        return capped(int(cond[1:]), _orig_constraints("realistic", model))
    return _orig_constraints(cond, model)


def point_paths(out: Path = OUT):
    """Point the real-time study's runner at this study (its functions read these module globals at call time)."""
    RC.OUT = out
    RC.LEDGER = out / "spend.jsonl"
    RC.CALL_LOG = out / "argon_calls.jsonl"
    RC.FAIL_LOG = out / "argon_failures.jsonl"
    RC.CLAIMS = out / "claims"
    RC.DRY = out / "dry_run.json"
    RC.PROJECTIONS = out / "projections.json"
    RC.PREREG = PREREG
    RC.constraints = constraints
    RC.TimedEngine = QueuedEngine
    out.mkdir(parents=True, exist_ok=True)


def entries(ks=KS, seeds=SEEDS, arms=tuple(ARMS), sizes=SIZES, worlds=WORLDS) -> list:
    """The plan, seed by seed. K = 16 at 16 drones is not run: a cap of N calls never binds with N drones (each drone
    has at most one call outstanding), so those cells are the stored uncapped cells by construction."""
    out = []
    for k in ks:
        for s in seeds:
            for arm in arms:
                for w in worlds:
                    for n in sizes:
                        if k >= n:
                            continue
                        e = RC.entry(arm, cond_of(k), w, n, s)
                        e["design"], e["model"] = ARMS[arm], RC.CHEAP
                        out.append(e)
    return out


# ----------------------------------------------------------------------------- client with the spend guard
class CapGuard:
    """Refuses any call once this study's ledger total (other processes) plus this process's live client spend reaches
    cap - GUARD_MARGIN; the episode then fails and leaves no file."""

    def __init__(self, client, router, proc: str, cap: float):
        self.client, self.stats, self.router, self.proc, self.cap = client, client.stats, router, proc, cap
        self.failures = 0
        self._others, self._n = None, 0
        self._lk = threading.Lock()

    def spent(self) -> float:
        with self._lk:
            self._n += 1
            if self._others is None or self._n % 200 == 0:
                self._others = RC.ledger_total(exclude_proc=self.proc)
            others = self._others
        return others + float(self.router.spend().get("api_cost_usd", 0.0))

    def generate(self, model, user, system=None, **kw):
        if self.spent() >= self.cap - GUARD_MARGIN:
            raise RuntimeError(f"cap guard: spend reached ${self.cap - GUARD_MARGIN:.2f}")
        r = self.client.generate(model, user, system, **kw)
        self.failures = getattr(self.client, "failures", 0)
        return r


def make_client(proc: str, concurrency: int, cap: float):
    inner, router = RC.make_client(concurrency, proc, 4, 30)
    return CapGuard(inner, router, proc, cap), router


# ----------------------------------------------------------------------------- no-spend checks
def fake():
    """The whole stack (episode, queue, ledger, span meter) with a fake model that always answers option 1, one
    64-drone threshold2 episode at K = 4 and one uncapped, written to a temporary directory (no spend, nothing kept)."""
    from natureswarm.llm import FakeLLM
    tmp = Path(tempfile.mkdtemp(prefix="pcc_fake_", dir=os.environ.get("TMPDIR")))
    point_paths(tmp)
    fk = FakeLLM(lambda m, s, u: "Option 1 is fine.\nDECISION: 1")

    class Rt:
        def spend(self):
            return fk.stats.snapshot()["total"]

    client = CapGuard(fk, Rt(), "fake", CAP)
    res = {}
    for cond in ("q4", "realistic"):
        e = RC.entry("T", cond, "wildfire", 64, 7, "fake")
        RC.run_entries([e], client, Rt(), "fake", 1, cap=CAP)
        rec = json.loads(RC.ep_path(e).read_text())
        q = rec["llm"].get("queue", {})
        res[cond] = {"score": rec["result"]["score"], "calls": len(rec["calls"]),
                     "wait_share": round(rec["result"]["realtime"]["wait_share"], 4),
                     "mean_wait_s": q.get("mean_wait_s"), "inflight": q.get("inflight")}
    print("fake:", json.dumps(res), "dir", tmp)
    return res


def dry(sizes=SIZES, worlds=WORLDS):
    """Rule-based episodes (scripts/nc_span_run.py dry_policy) through this study's code path, uncapped, K = 4 and
    K = 16, seed 0: calls, prompt characters, waiting share and queue waits."""
    import nc_span_run as SR
    point_paths()
    path = OUT / "dry_run.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for w in worlds:
        for n in sizes:
            for arm, design in ARMS.items():
                for cond in ("realistic", "q4", "q16"):
                    key = f"{arm}|{cond}|{w}|{n}"
                    if key in res:
                        continue
                    rows = []
                    e = RC.entry(arm, cond, w, n, 0, "dry")
                    rec = RC.episode(e, None, policy=SR.dry_policy(rows))
                    q = rec["llm"].get("queue", {})
                    res[key] = {"calls": len(rows), "chars": sum(r[1] for r in rows), "score": rec["result"]["score"],
                                "wait_share": round(rec["result"]["realtime"]["wait_share"], 4),
                                "mean_wait_s": q.get("mean_wait_s", 0.0), "max_wait_s": q.get("max_wait_s", 0.0),
                                "wall_s": rec["wall_s"]}
                    print(key, res[key], flush=True)
                    path.write_text(json.dumps(res, indent=1))
    return res


def stored_cells(cond: str = "realistic") -> dict:
    """The real-time study's stored episodes: (arm, world, n, seed) -> record path."""
    out = {}
    for arm, design in (("A", X.FLAT), ("M", X.MOSAIC_CF), ("T", X.THRESHOLD2)):
        model = RC.ARGON if arm == "A" else RC.CHEAP
        for p in glob.glob(str(STORED / "main" / cond / model / "rt-*" / design / "s*.json")):
            q = Path(p)
            w, n = q.parent.parent.name.split("-")[1:3]
            out[(arm, w, int(n), int(q.stem[1:]))] = q
    return out


def replay(ks=KS) -> dict:
    """Descriptive, no spend: the stored uncapped episodes' call timings (tick, latency) through the queue rule, with
    the request pattern held fixed (no feedback): mean wait and the share of calls that would wait over one tick."""
    res = collections.defaultdict(list)
    for (arm, w, n, s), p in sorted(stored_cells().items()):
        if arm == "A":
            continue
        T = json.loads(p.read_text())["timing"]
        by = collections.defaultdict(list)
        for t, a, _, _, sec in T:
            by[t].append((a, sec))
        for k in ks:
            free = [0.0] * k
            waits = []
            for t in sorted(by):
                order = sorted(by[t], key=lambda x: str(x[0]))
                random.Random(f"replay|{s}|{t}").shuffle(order)
                for _, sec in order:
                    f = heapq.heappop(free)
                    st = max(t * 10.0, f)
                    heapq.heappush(free, st + sec)
                    waits.append(st - t * 10.0)
            res[f"{arm}|q{k}|{n}"].append([sum(waits) / len(waits), sum(1 for x in waits if x > 10) / len(waits)])
    out = {k: {"mean_wait_s": round(sum(v[0] for v in vs) / len(vs), 2),
               "share_over_tick": round(sum(v[1] for v in vs) / len(vs), 3), "episodes": len(vs)}
           for k, vs in sorted(res.items())}
    (OUT / "replay.json").write_text(json.dumps(out, indent=1))
    return out


def project(write: bool = False) -> dict:
    """Per episode (arm, K, N): the stored uncapped list price of the same arm and size (mean over worlds and seeds)
    times the dry run's ratio of prompt characters (K vs uncapped, mean of the worlds); totals by seed in plan order."""
    point_paths()
    dryres = json.loads((OUT / "dry_run.json").read_text())
    stored = collections.defaultdict(list)
    for r in RC.FSR.ledger_rows(STORED / "spend.jsonl"):
        if r.get("row") == "episode" and r.get("stage") == "main" and r.get("cond") == "realistic" and r["arm"] in ARMS:
            stored[(r["arm"], int(r["n"]))].append(float(r["list_usd"]))
    per = {}
    for arm in ARMS:
        for k in KS:
            for n in SIZES:
                base = sum(stored[(arm, n)]) / len(stored[(arm, n)])
                ratio = sum(dryres[f"{arm}|q{k}|{w}|{n}"]["chars"] / dryres[f"{arm}|realistic|{w}|{n}"]["chars"]
                            for w in WORLDS) / len(WORLDS)
                per[f"{arm}|q{k}|{n}"] = round(base * ratio, 4)
    plan = entries()
    cum, rows = 0.0, []
    for k in KS:
        for s in SEEDS:
            c = sum(per[f"{e['arm']}|{e['cond']}|{e['n']}"] for e in plan if e["cond"] == f"q{k}" and e["seed"] == s)
            cum += c
            rows.append({"K": k, "seed": s, "projected_usd": round(c, 3), "cumulative_usd": round(cum, 3),
                         "cumulative_with_safety": round(SAFETY * cum, 3), "fits": SAFETY * cum <= CAP})
    pj = {"per_episode": per, "by_seed": rows, "cap": CAP, "safety": SAFETY,
          "spent_at_projection": round(RC.ledger_total(), 6)}
    if write:
        (OUT / "projections.json").write_text(json.dumps(pj, indent=1))
    return pj


def ping():
    point_paths()
    from natureswarm.llm import LLMClient
    c = LLMClient(max_concurrency=1, timeout_s=60, max_retries=2, use_cache=False)
    r = c.generate(RC.CHEAP, "Reply with the single word OK.", None, temperature=0.7, seed=1, max_output_tokens=16,
                   thinking=0)
    cost = RC.list_cost(RC.CHEAP, r.prompt_tokens, r.output_tokens + r.thought_tokens)
    RC.ledger_write({"row": "check", "stage": "engineering", "model": RC.CHEAP, "text": r.text[:20],
                     "latency_s": round(r.latency_s, 2), "api_usd": round(cost, 6)})
    print("ping:", repr(r.text[:20]), f"{r.latency_s:.1f}s", f"${cost:.6f}")


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def registered() -> tuple:
    rel = str(PREREG.relative_to(ROOT))
    if not PREREG.exists():
        return False, f"{rel} is missing"
    if git("status", "--porcelain", "--", rel):
        return False, f"{rel} has uncommitted changes"
    c = git("log", "-1", "--format=%H", "--", rel)
    if not c:
        return False, f"{rel} is not committed"
    if f"origin/{RC.BRANCH}" not in git("branch", "-r", "--contains", c):
        return False, f"{rel} ({c[:7]}) is not pushed"
    return True, "ok"


# ----------------------------------------------------------------------------- the registered blocks (prereg section 5)
BLOCK_SAFETY = 1.25


def blocks(stage: str) -> list:
    """Stage 1: K = 4, one block per seed (20 episodes), seeds 0-3. Stage 2: K = 16, the four 256-drone episodes of one
    seed, seeds 0-3, then the four 128-drone episodes of one seed."""
    one = [(4, s, SIZES) for s in SEEDS]
    two = [(16, s, (256,)) for s in SEEDS] + [(16, s, (128,)) for s in SEEDS]
    return {"1": one, "2": two, "all": one + two}[stage]


def block_entries(b) -> list:
    k, s, sizes = b
    return entries(ks=(k,), seeds=(s,), sizes=sizes)


def block_measured(b):
    """Measured API spend of a complete block (ledger episode rows), else None."""
    es = block_entries(b)
    if not all(RC.done(e) for e in es):
        return None
    want = {(e["arm"], e["cond"], e["world"], e["n"], e["seed"]) for e in es}
    rows = {}
    for r in RC.ledger_rows():
        if r.get("row") == "episode":
            key = (r["arm"], r["cond"], r["world"], int(r["n"]), int(r["seed"]))
            if key in want:
                rows[key] = float(r.get("api_usd", 0.0))
    return sum(rows.values()) if len(rows) == len(want) else None


def block_projection(b) -> float:
    """The mean measured cost of the complete blocks of the same stage and sizes, else projections.json."""
    k, _, sizes = b
    same = [x for x in blocks("all") if x[0] == k and x[2] == sizes]
    meas = [m for m in (block_measured(x) for x in same) if m is not None]
    if meas:
        return sum(meas) / len(meas)
    per = json.loads((OUT / "projections.json").read_text())["per_episode"]
    return sum(per[f"{e['arm']}|{e['cond']}|{e['n']}"] for e in block_entries(b))


def run_blocks(stage: str, client, router, proc: str, parallel: int, cap: float) -> dict:
    limit = cap - GUARD_MARGIN
    for b in blocks(stage):
        k, s, sizes = b
        es = block_entries(b)
        left = [e for e in es if not RC.done(e)]
        if not left:
            continue
        if k == 16 and not all(RC.done(e) for x in blocks("1") for e in block_entries(x)):
            print("stage 2 needs a complete stage 1", flush=True)
            return {"stopped": "stage 1 incomplete"}
        spent, proj = RC.ledger_total(), block_projection(b)
        if spent + BLOCK_SAFETY * proj > limit:
            print(f"stop: block K={k} seed {s} sizes {sizes}: ledger ${spent:.3f} + {BLOCK_SAFETY} x ${proj:.3f} > "
                  f"${limit:.2f}", flush=True)
            RC.ledger_write({"row": "stop", "proc": proc, "block": [k, s, list(sizes)], "ledger_usd": round(spent, 6),
                             "projected_usd": round(proj, 6)})
            return {"stopped": f"K={k} seed {s} sizes {list(sizes)}"}
        print(f"block K={k} seed {s} sizes {list(sizes)}: {len(left)} of {len(es)} to run; ledger ${spent:.3f}; "
              f"projected ${proj:.3f}", flush=True)
        st = RC.run_entries(es, client, router, proc, parallel, cap=limit)
        print(f"block K={k} seed {s} done: {st}; ledger ${RC.ledger_total():.3f}", flush=True)
        if st["stopped"] or st["failed"]:
            print("stopping: an episode failed or was stopped by the cap rule", flush=True)
            return {"stopped": "episode failed or cap"}
    return {"stopped": None}


def status():
    point_paths()
    print(f"ledger total ${RC.ledger_total():.3f} of ${CAP:.2f}")
    by = collections.defaultdict(lambda: [0, 0])
    for e in entries():
        k = (e["cond"], e["seed"])
        by[k][0] += 1
        by[k][1] += int(RC.done(e))
    for k, (a, b) in sorted(by.items()):
        print(f"  {k[0]:4s} s{k[1]} {b}/{a}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fake", "dry", "replay", "project", "ping", "run", "status"])
    ap.add_argument("--stage", default="1", choices=["1", "2", "all"])
    ap.add_argument("--sizes", default="")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--cap", type=float, default=CAP)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    if a.cmd == "status":
        return status()
    if a.cmd == "fake":
        return fake()
    if a.cmd == "dry":
        return dry([int(x) for x in a.sizes.split(",")] if a.sizes else SIZES)
    if a.cmd == "replay":
        print(json.dumps(replay(), indent=1))
        return
    if a.cmd == "project":
        print(json.dumps(project(a.write), indent=1))
        return
    if a.cmd == "ping":
        return ping()
    ok, why = registered()
    if not ok:
        raise SystemExit(f"runs need the committed and pushed registration: {why}")
    cap = min(a.cap, CAP)
    point_paths()
    proc = f"run-{os.getpid()}"
    client, router = make_client(proc, a.concurrency, cap)
    print(json.dumps(run_blocks(a.stage, client, router, proc, a.parallel, cap)), flush=True)
    print(f"ledger ${RC.ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
