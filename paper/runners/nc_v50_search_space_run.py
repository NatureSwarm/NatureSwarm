#!/usr/bin/env python3
"""Stage-2 runner of v50 S9 'search-space-baseline' (registrations/prereg_v50_search-space-baseline.md).

A wrapper of scripts/nc_evo_regimes_run.py (Runner, make(), ledger format, call cache; no existing file edited) with its
own output directory, ledger, seeds, design list and spend control (study cap US$30, start-limit US$29.00; the sum of all
experiments/nc/v50/*/spend.jsonl is also kept under US$210). Full episode records (with logs) go to /dev/shm; the compact
records (no per-call rows, no logs) are copied to experiments/nc/v50/search-space-baseline/episodes.

  python3 scripts/nc_v50_search_space_run.py plan                 # designs and episodes per setting
  python3 scripts/nc_v50_search_space_run.py dry                  # rule-based run of every stage-2 cell on seed 5090, no call
  python3 scripts/nc_v50_search_space_run.py run --regimes R0     # paid; order R0, R2, R1 (cheapest first)
  python3 scripts/nc_v50_search_space_run.py compact
  python3 scripts/nc_v50_search_space_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import os
import re
import sys
import time
from glob import glob
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_evo_regimes_run as ER  # noqa: E402
import nc_v50_search_space as SS  # noqa: E402
from natureswarm.rescueenv import evo_regimes as E  # noqa: E402

OUT = SS.OUT
SHM = Path(os.environ.get("V50_S9_SHM", "/dev/shm/v50_s9"))
OVERALL_CAP = 210.0
STUDY_CAP, START_LIMIT, CALL_GUARD = 30.0, 29.0, 29.5
MODEL = SS.MODEL
SEEDS = SS.NEW_SEEDS
ORDER = ["R0", "R2", "R1"]
MIN_FREE_GB = 1.5

# point the reused runner's ledger at this study's
ER.LEDGER = OUT / "spend.jsonl"


def v50_total() -> float:
    tot = 0.0
    for p in glob(str(ROOT / "experiments/nc/v50/*/spend.jsonl")):
        for x in Path(p).read_text().splitlines():
            if x.strip():
                try:
                    tot += float(json.loads(x).get("api_usd", 0.0))
                except ValueError:
                    pass
    return tot


def free_gb() -> float:
    st = os.statvfs(str(ROOT))
    return st.f_bavail * st.f_frsize / 1e9


class Guarded(ER.Runner):
    """Runner that also keeps the v50 total (all ledgers) under the overall cap and the disk above the floor."""

    def _episode(self, regime, g, seed, p, why):
        if p.exists():
            return json.loads(p.read_text())
        hold = ER.RESERVE[regime]
        with self.lock:
            if v50_total() + self.reserved + hold > OVERALL_CAP:
                raise ER.SpendCap(f"v50 overall cap US${OVERALL_CAP} would be passed (total ${v50_total():.2f})")
        if free_gb() < MIN_FREE_GB:
            raise ER.SpendCap(f"free disk {free_gb():.2f} GB below {MIN_FREE_GB} GB")
        return super()._episode(regime, g, seed, p, why)


def jobs(regimes=ORDER, seeds=SEEDS) -> list:
    """[(regime, key, genome, seed, why)] in running order; seed-major within a design list so a cap stops evenly."""
    out = []
    for r in regimes:
        ds = SS.stage2_designs(r)
        for k, why in ds.items():
            for s in seeds:
                out.append((r, k, SS.stage2_genome(k), s, f"s9-{why}"))
    return out


def compact_all(src: Path = None, dst: Path = None) -> int:
    """Copy each full episode record without the per-call rows (kept: counts) into the git directory."""
    src, dst = src or (SHM / "episodes"), dst or (OUT / "episodes")
    n = 0
    for p in sorted(Path(src).glob("*/*/*/s*.json")):
        q = dst / p.relative_to(src)
        if q.exists():
            continue
        rec = json.loads(p.read_text())
        calls = rec.pop("calls", [])
        rec["calls_rows"] = len(calls)
        res = rec["result"]
        for k in ("trace",):
            res.pop(k, None)
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_text(json.dumps(rec, default=str))
        n += 1
    return n


def cmd_plan(a):
    for r in ORDER:
        ds = SS.stage2_designs(r)
        by = {}
        for k, w in ds.items():
            by[w] = by.get(w, 0) + 1
        print(r, len(ds), "designs x", len(SEEDS), "seeds =", len(ds) * len(SEEDS), "episodes", by)


def cmd_dry(a):
    """Rule-based run of every stage-2 cell on development seed 5090: no model call, no ledger row."""
    from natureswarm.natureenv.common import DecisionEngine
    t0 = time.time()
    bad = 0
    for r in ORDER:
        if r not in a.regimes.split(","):
            continue
        n = 0
        for k, why in SS.stage2_designs(r).items():
            g = SS.stage2_genome(k)
            assert E.key(g) == k
            rows = []
            try:
                res = E.make(r, g, DecisionEngine(None, "dry", policy=ER.dry_policy(rows), base_seed=SS.DEV_SEED),
                             SS.DEV_SEED).run()
                assert 0.0 <= res["score"] <= 1.0
                n += 1
            except Exception as e:  # noqa: BLE001
                bad += 1
                print("DRY FAIL", r, k, type(e).__name__, str(e)[:200], flush=True)
        print(f"dry {r}: {n} designs ok; {time.time() - t0:.0f}s", flush=True)
    print("failures", bad)
    if bad:
        sys.exit(1)


def cmd_run(a):
    regimes = [r for r in ORDER if r in a.regimes.split(",")]
    if v50_total() > OVERALL_CAP - 1.0:
        raise SystemExit(f"v50 total US${v50_total():.2f} too close to the overall cap")
    client = ER.make_client(a.concurrency)
    proc = f"s9-{os.getpid()}"
    run = Guarded(MODEL, client, START_LIMIT, a.parallel, proc, out=SHM)
    js = jobs(regimes)
    print(f"{len(js)} episodes planned; study ledger ${ER.ledger_total():.3f}; v50 total ${v50_total():.2f}", flush=True)
    capped = fails = 0
    try:
        futs = [(j, run.submit(j[0], j[2], j[3], j[4])) for j in js]
        for j, f in futs:
            try:
                f.result()
            except ER.SpendCap as e:
                capped += 1
                if capped == 1:
                    print("CAP:", e, flush=True)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAILED", j[0], j[1], j[3], type(e).__name__, str(e)[:200], flush=True)
    finally:
        run.close()
        n = compact_all()
        print(f"compacted {n}; process spend ${run.spent:.3f}; study ledger ${ER.ledger_total():.3f}; "
              f"capped {capped}; failed {fails}", flush=True)


def cmd_status(a):
    have = {}
    for r in ORDER:
        d = SS.stage2_designs(r)
        sc = SS.stored_scores(r, MODEL, OUT)
        have[r] = (sum(1 for k in d if k in sc and all(s in sc[k] for s in SEEDS)), len(d))
    print("complete designs", have, f"ledger ${ER.ledger_total():.3f} (cap {STUDY_CAP}); v50 total ${v50_total():.2f}; "
          f"free {free_gb():.1f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "dry", "run", "compact", "status"])
    ap.add_argument("--regimes", default="R0,R2,R1")
    ap.add_argument("--parallel", type=int, default=24)
    ap.add_argument("--concurrency", type=int, default=64)
    a = ap.parse_args()
    {"plan": cmd_plan, "dry": cmd_dry, "run": cmd_run, "status": cmd_status,
     "compact": lambda a: print(compact_all())}[a.cmd](a)


if __name__ == "__main__":
    main()
