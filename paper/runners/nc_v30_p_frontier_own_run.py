#!/usr/bin/env python3
"""P-frontier-own (pre-registered in registrations/prereg_p-frontier-own.md): Gemini 4 Argon's own neighbour-only
Mosaic (contact relay, fade 10; rescueenv/frontier_span.py MOSAIC_CF) in turn-based time, both span worlds, 32, 64 and
128 drones, seeds 0-2 (18 episodes), against the stored Argon raw-report coordinator cells.

This file adds no simulation code. It runs the frontier-span study's registered turn-based code path
(scripts/nc_frontier_span_run.py: bind(), episode(), run_entries(), the Router / CallLog / ArgonGuard client stack and
the 32,768-token Argon reply budget; which in turn runs scripts/nc_span_run.py episode() and SpanEngine), with module
paths pointed at this study's directory (flags, not a fork). Changes against the frontier-span runner, all at the
wrapper level: output directory, ledger and call log of this study; no call cache (disk); a hard spend guard that
refuses any new Argon call once this study's ledger total plus the live client spend reaches the cap; episodes run seed
by seed (all six cells of seed 0, then seed 1, then seed 2).

  python3 scripts/nc_v30_p_frontier_own_run.py fake            # fake model through the whole stack (no spend)
  python3 scripts/nc_v30_p_frontier_own_run.py dry             # rule-based policy through the code path (no spend)
  python3 scripts/nc_v30_p_frontier_own_run.py ping            # one 'OK' call to Argon on the Gemini API (ledger row)
  python3 scripts/nc_v30_p_frontier_own_run.py run [--seeds 0] [--parallel 6]
  python3 scripts/nc_v30_p_frontier_own_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_frontier_span_run as R  # noqa: E402
import nc_span_run as SR  # noqa: E402
from natureswarm.rescueenv import frontier_span as FS  # noqa: E402

OUT = ROOT / "experiments/nc/v30/P-frontier-own"
PREREG = ROOT / "paper_nc/notes/prereg_p-frontier-own.md"
CAP = 80.0                                  # US$, approved cap (paper_nature/notes/v28_experiment_proposals.md)
GUARD_MARGIN = 0.25                         # refuse new Argon calls this close to the cap
OPENROUTER_ARGON = "or/google/gemini-4-argon"   # the same model through OpenRouter (check A's route)
ARM = "AO"                                  # Argon's own Mosaic
WORLDS = ("simple", "complex")
SIZES = (32, 64, 128)
SEEDS = (0, 1, 2)
# Projected list price per episode (US$): stored Flash-Lite contact-Mosaic call counts in the same cells (mean 290, 607,
# 1,249 calls at 32, 64, 128 drones) x the real-time study's measured Argon contact-Mosaic cost per call (US$0.0047).
PROJECTED = {32: 1.4, 64: 2.9, 128: 5.9}


def point_paths(out: Path = OUT):
    """Point the frontier-span runner's module paths at this study (its functions read them at call time)."""
    R.OUT = out
    R.TB_OUT = out / "span"
    R.PILOT_OUT = out / "fake"
    R.LEDGER = out / "spend.jsonl"
    R.CALL_LOG = out / "argon_calls.jsonl"
    R.FAIL_LOG = out / "argon_failures.jsonl"
    R.SPAN_OUT = out / "spanmeter"
    R.PROJECTIONS = out / "projections.json"
    R.PROJECTIONS.parent.mkdir(parents=True, exist_ok=True)
    pj = {"cost": {"per_episode": {f"{ARM}|{w}|{n}": PROJECTED[n] for w in WORLDS for n in SIZES}}}
    R.PROJECTIONS.write_text(json.dumps(pj, indent=1))


def entries(seeds=SEEDS, model: str = R.ARGON) -> list:
    return [{"arm": ARM, "mode": "tb", "world": w, "n": n, "design": FS.MOSAIC_CF, "model": model, "seed": s,
             "stage": "main"} for s in seeds for w in WORLDS for n in SIZES]


class CapGuard:
    """Refuses any Argon call once this study's ledger total (other processes) plus this process's live client spend
    reaches CAP - GUARD_MARGIN; the episode then fails and leaves no file, so the cap cannot be exceeded by more than
    the calls already in flight."""

    def __init__(self, client, router, proc: str, cap: float):
        self.client, self.stats, self.router, self.proc, self.cap = client, client.stats, router, proc, cap
        self.failures = 0
        self._others, self._n = None, 0
        self._lk = threading.Lock()

    def spent(self) -> float:
        with self._lk:
            self._n += 1
            if self._others is None or self._n % 50 == 0:
                self._others = R.ledger_total(exclude_proc=self.proc)
            others = self._others
        return others + float(self.router.spend().get("api_cost_usd", 0.0))

    def generate(self, model, user, system=None, **kw):
        if model == R.ARGON and self.spent() >= self.cap - GUARD_MARGIN:
            raise RuntimeError(f"cap guard: spend reached ${self.cap - GUARD_MARGIN:.2f}")
        r = self.client.generate(model, user, system, **kw)
        self.failures = getattr(self.client, "failures", 0)
        return r


def make_client(proc: str, argon_concurrency: int, cap: float, use_cache: bool = False):
    router = R.Router(96, use_cache, argon_concurrency, 30)
    inner = R.ArgonGuard(R.CallLog(router, path=R.CALL_LOG, proc=proc), path=R.FAIL_LOG, proc=proc)
    return CapGuard(inner, router, proc, cap), router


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
    if f"origin/{R.BRANCH}" not in git("branch", "-r", "--contains", c):
        return False, f"{rel} ({c[:7]}) is not pushed"
    return True, "ok"


def status():
    point_paths()
    print(f"ledger total ${R.ledger_total():.3f} of ${CAP:.2f}")
    for e in entries():
        p = R.ep_path(e)
        sc = json.loads(p.read_text())["result"]["score"] if p.exists() else None
        print(f"  s{e['seed']} {e['world']:8s} N={e['n']:4d} {'done' if sc is not None else '-'}"
              f"{'' if sc is None else f' {sc:.3f}'}")


def fake():
    """The whole stack (bind, episode, ledger, span meter) with a fake model that always answers option 1; written to a
    temporary directory (no spend, nothing kept)."""
    from natureswarm.llm import FakeLLM
    tmp = Path(tempfile.mkdtemp(prefix="pfo_fake_", dir=os.environ.get("TMPDIR")))
    point_paths(tmp)
    R.bind("main")
    fk = FakeLLM(lambda m, s, u: "1")

    class Rt:
        def spend(self):
            return fk.stats.snapshot()["total"]

    client = CapGuard(fk, Rt(), "fake", CAP)
    e = dict(entries(seeds=(7,))[0])
    st = R.run_entries([e], client, Rt(), "fake", 1, cap=CAP)
    rec = json.loads(R.ep_path(e).read_text())
    print("fake:", st, "score", rec["result"]["score"], "calls", len(rec["calls"]), "dir", tmp)


def dry():
    point_paths()
    R.SR.engine_settings = R.engine_settings
    R.SR.RS = FS.FrontierWorlds()
    R.dry([32, 64, 128], [FS.MOSAIC_CF], WORLDS, out=OUT / "dry_run.json")


def ping():
    point_paths()
    R.register_price()
    from natureswarm.llm import LLMClient
    c = LLMClient(max_concurrency=1, timeout_s=120, max_retries=2, use_cache=False)
    r = c.generate(R.ARGON, "Reply with the single word OK.", None, temperature=0.7, seed=1, max_output_tokens=2048)
    cost = R.list_cost(R.ARGON, r.prompt_tokens, r.output_tokens + r.thought_tokens)
    R.ledger_write({"row": "check", "stage": "engineering", "model": R.ARGON, "text": r.text[:20],
                    "latency_s": round(r.latency_s, 2), "api_usd": round(cost, 6)})
    print("ping:", repr(r.text[:20]), f"{r.latency_s:.1f}s", f"${cost:.5f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fake", "dry", "ping", "run", "status"])
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--argon-concurrency", type=int, default=48)
    ap.add_argument("--cap", type=float, default=CAP)
    ap.add_argument("--provider", default="gemini", choices=["gemini", "openrouter"],
                    help="openrouter: the same model through OpenRouter (amendment A3, when the Gemini API hangs)")
    ap.add_argument("--worlds", default="")
    ap.add_argument("--sizes", default="")
    a = ap.parse_args()
    if a.provider == "openrouter":
        # The frontier-span runner routes, budgets (32,768 tokens), logs and guards every call whose model equals its
        # module constant ARGON; pointing that constant at the OpenRouter id keeps every one of those rules.
        R.ARGON = OPENROUTER_ARGON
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
    cap = min(a.cap, CAP)
    point_paths()
    R.bind("main")
    proc = f"run-{os.getpid()}"
    client, router = make_client(proc, a.argon_concurrency, cap)
    for s in [int(x) for x in a.seeds.split(",")]:
        es = entries(seeds=(s,), model=R.ARGON)
        if a.worlds:
            es = [e for e in es if e["world"] in a.worlds.split(",")]
        if a.sizes:
            es = [e for e in es if e["n"] in [int(x) for x in a.sizes.split(",")]]
        left = [e for e in es if not R.done(e)]
        print(f"seed {s}: {len(left)} of {len(es)} to run; ledger ${R.ledger_total():.3f}; cap ${cap:.2f}", flush=True)
        st = R.run_entries(es, client, router, proc, a.parallel, cap=cap)
        print(f"seed {s} done: {st}; ledger ${R.ledger_total():.3f}", flush=True)
        if st["stopped"] or st["failed"]:
            print("stopping: an episode failed or was stopped by the cap rule", flush=True)
            break


if __name__ == "__main__":
    main()
