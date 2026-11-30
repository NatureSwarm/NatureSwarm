#!/usr/bin/env python3
"""Runner of v50 S7 'adaptive-threshold-sensitivity' (registrations/prereg_v50_adaptive-threshold-sensitivity.md).

A thin wrapper around scripts/nc_v41_adaptive_run.py (reused unchanged: episode(), compact(), run_jobs(), Guarded, call
cache, ledger format) that swaps in this study's grid (new seeds), arms (the adaptive Mosaic with one threshold moved,
rescueenv/v50_adapt_variants.py), paths, protocol file and spend control (study cap US$30; v50 total cap US$210).

Arms: D (= 'adaptive', frozen default), adapt-I5, adapt-I17, adapt-S3, adapt-S12; references hierarchy, con-f10,
roost-v1 (8-drone cells) and router-obs (missions).
Phases: 1 references, 2 default D, 3 the four variants (so shared calls are served from the call cache).

  python3 scripts/nc_v50_adaptive_sens_run.py dry                  # rule-based run of every condition and arm, no call
  python3 scripts/nc_v50_adaptive_sens_run.py project
  python3 scripts/nc_v50_adaptive_sens_run.py pilot                # development pilot, seeds 5090-5092
  python3 scripts/nc_v50_adaptive_sens_run.py run --phase 1|2|3
  python3 scripts/nc_v50_adaptive_sens_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import os
import sys
import time
from glob import glob
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_v41_adaptive_run as R  # noqa: E402
from natureswarm.rescueenv import v50_adapt_variants as V  # noqa: E402

OUT = ROOT / "experiments/nc/v50/adaptive-threshold-sensitivity"
OVERALL_CAP = 210.0
STUDY_CAP, HARD, CALL_GUARD = 30.0, 29.0, 29.5
G25 = R.G25
WORLDS, SIZES, MISSIONS = R.WORLDS, R.SIZES, R.MISSIONS
SPAN_SEEDS = [5020, 5021, 5022, 5023, 5024, 5025]
STD_SEEDS = list(range(5020, 5032))
DEV_SEEDS = [5090, 5091, 5092]
REFS = ["hierarchy", "con-f10", "roost-v1", "router-obs"]
VARS = V.VARIANT_ARMS
PHASE_OF = {**{a: 1 for a in REFS}, "adaptive": 2, **{a: 3 for a in VARS}}

# ---- point the reused runner at this study
R.OUT = OUT
R.COMPACT = OUT / "episodes"
R.PILOT = OUT / "pilot"
R.LEDGER = OUT / "spend.jsonl"
R.SHM = Path(os.environ.get("V50_S7_SHM", "/dev/shm/v50_s7"))
R.FULL = R.SHM / "episodes"
R.CACHE_DB = R.SHM / "cache" / "main.sqlite"
R.PROTOCOL = ROOT / "paper_nc/notes/prereg_v50_adaptive-threshold-sensitivity.md"
R.CAP, R.HARD, R.CALL_GUARD = STUDY_CAP, HARD, CALL_GUARD


def arms_for(kind: str, n: int) -> list:
    a = ["hierarchy", "con-f10", "adaptive"] + VARS
    if kind == "std":
        return a + ["roost-v1", "router-obs"]
    return a + (["roost-v1"] if n == 8 else [])


def jobs(models=None, dev=False) -> list:
    ss = DEV_SEEDS if dev else SPAN_SEEDS
    ms = DEV_SEEDS if dev else STD_SEEDS
    out = [("span", (w, n), a, G25, s) for w in WORLDS for n in SIZES for s in ss for a in arms_for("span", n)]
    out += [("std", m, a, G25, s) for m in MISSIONS for s in ms for a in arms_for("std", 8)]
    return out


def pilot_jobs() -> list:
    """Development pilot (seeds 5090-5092; not analysed): I5 and S3 on rescue-basefail and span-simple-8, 6 episodes."""
    return [("std", "rescue-basefail", "adapt-I5", G25, 5090), ("std", "rescue-basefail", "adapt-S3", G25, 5090),
            ("std", "rescue-basefail", "adapt-S3", G25, 5091), ("span", ("simple", 8), "adapt-I5", G25, 5090),
            ("span", ("simple", 8), "adapt-S3", G25, 5090), ("span", ("simple", 8), "adapt-S3", G25, 5091)]


# ---- building: variants through the builder, everything else through the reused build()
_build0 = R.build


def build(job, engine):
    kind, cond, arm, md, s = job
    if arm in VARS:
        v = V.variant_of_arm(arm)
        return V.make_span(cond[0], cond[1], v, engine, s) if kind == "span" else V.make_mission(cond, v, engine, s)
    return _build0(job, engine)


R.build = build


# ---- projection (list price from stored v41 episodes of the same design) and replay factor
_projection0 = R.projection


def projection(job) -> float:
    kind, cond, arm, md, s = job
    j = (kind, cond, "adaptive" if arm in VARS else arm, md, s)
    return _projection0(j)


def replay_factor(job) -> float:
    kind, cond, arm, md, s = job
    if arm == "adaptive":
        return 0.0
    if arm in VARS:
        n = cond[1] if kind == "span" else 8
        return 0.1 if (n >= 32 or kind == "std") else 0.5      # identical trajectories come from the call cache
    return 1.0


R.projection = projection
R.replay_factor = replay_factor
R.jobs = jobs
R.pilot_jobs = pilot_jobs


# ---- spend control across all v50 ledgers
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


_ledger_add0 = R.ledger_add


def ledger_add(row):
    _ledger_add0(row)
    if v50_total() > OVERALL_CAP:
        print("v50 overall cap reached; stopping", flush=True)
        os._exit(3)


R.ledger_add = ledger_add


def check_overall():
    left = STUDY_CAP - R.spent()
    if v50_total() + max(left, 0.0) > OVERALL_CAP + 1e-9 and v50_total() > OVERALL_CAP - 1.0:
        raise SystemExit(f"v50 total US${v50_total():.2f} too close to US${OVERALL_CAP}")


def cmd_run(a):
    check_overall()
    js = [j for j in jobs() if PHASE_OF[j[2]] == a.phase]
    R.run_jobs(js, a, tag=f"phase{a.phase}")


def cmd_pilot(a):
    check_overall()
    R.run_jobs(pilot_jobs(), a, pilot=True, tag="pilot")


def cmd_project(a):
    js = [j for j in jobs() if not R.compact_path(j).exists()]
    by, tot = {}, 0.0
    for j in js:
        p = projection(j) * replay_factor(j)
        k = (j[0], j[2])
        by[k] = by.get(k, 0.0) + p
        tot += p
    for k, v in sorted(by.items()):
        print(f"{k[0]:5s} {k[1]:12s} US${v:7.3f}")
    print(f"{len(js)} episodes to run; projected API spend US${tot:.2f} (D counted as cache replay of con-f10/router-obs, "
          f"which phase 1 pays for); ledger US${R.spent():.3f}; v50 total US${v50_total():.3f}")


def cmd_status(a):
    js = jobs()
    have = [j for j in js if R.compact_path(j).exists()]
    print(f"{len(have)} of {len(js)} episodes stored; ledger US${R.spent():.3f} (cap US${STUDY_CAP}); v50 total US${v50_total():.3f}")


def cmd_dry(a):
    """Rule-based run (random decisions, readable orders) of every condition and arm on development seed 5090: no call."""
    import re
    from natureswarm.rescueenv.run import random_policy

    def pol(d, rng):
        out = random_policy(d, rng)
        for i in re.findall(r"^DRONE (\d+): <option number>", d.prompt, flags=re.M):
            out[f"drone{i}"] = rng.randint(1, d.n_options)
        return out
    rows, seen = {}, set()
    for j in jobs(dev=True):
        kind, cond, arm, md, s = j
        if s != 5090 or (kind, cond, arm) in seen:
            continue
        seen.add((kind, cond, arm))
        t0 = time.time()
        r = R.episode(j, None, policy=pol)
        k = str(R.rel(j).parent)
        rows[k] = {"score": r["score"], "violations": r["violations"],
                   "first_switch": (r["router"] or {}).get("first_switch"), "wall_s": round(time.time() - t0, 1)}
        print(k, rows[k], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dry_run.json").write_text(json.dumps(rows, indent=1, default=str))
    print(f"dry run: {len(rows)} condition-arm pairs, provenance violations in {sum(1 for v in rows.values() if v['violations'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "project", "pilot", "run", "status"])
    ap.add_argument("--phase", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--parallel", type=int, default=24)
    ap.add_argument("--concurrency", type=int, default=120)
    a = ap.parse_args()
    {"dry": cmd_dry, "project": cmd_project, "pilot": cmd_pilot, "run": cmd_run, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
