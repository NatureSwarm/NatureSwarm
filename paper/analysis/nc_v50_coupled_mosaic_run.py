#!/usr/bin/env python3
"""v50 S6 'mosaic-coupled-districts' runner (registrations/prereg_v50_mosaic-coupled-districts.md).

A wrapper of scripts/nc_coupled_run.py (the coupled-districts study's runner: the span runner's episode path, the
per-episode spend wrapper with its live guard, reserves, retries, ledger format) with this study's own output
directory, ledger, seed list, arm list, budget rule and compact episode records. Importing this module changes nothing;
main() binds the span runner to the coupled worlds with the v50 designs (rescueenv/v50_coupled_mosaic.py).

  python3 scripts/nc_v50_coupled_mosaic_run.py dry                 # rule-based dry run on a development seed (no call)
  python3 scripts/nc_v50_coupled_mosaic_run.py pilot               # development seeds 5095/5096, adaptive + centre-tool
  python3 scripts/nc_v50_coupled_mosaic_run.py planners            # the two planners, held-out seeds (free)
  python3 scripts/nc_v50_coupled_mosaic_run.py blocks              # held-out seed blocks within the cap
  python3 scripts/nc_v50_coupled_mosaic_run.py status

Episodes: experiments/nc/v50/mosaic-coupled-districts/episodes (compact records: the trace and the per-step choice
lists are dropped, everything the analysis reads is kept). Decision logs and the call cache of this study go to
/dev/shm (never to git). Ledger: .../spend.jsonl; the sum of every ledger under experiments/nc/v50 must stay at or
below the overall v50 cap, and the runner refuses to start a block otherwise.
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import gzip
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_coupled_run as NC  # noqa: E402
import nc_span_run as SR  # noqa: E402
from natureswarm.rescueenv import coupled as CW  # noqa: E402
from natureswarm.rescueenv import v50_coupled_mosaic as V  # noqa: E402

V50 = ROOT / "experiments/nc/v50"
OUT = V50 / "mosaic-coupled-districts"
EPIS = OUT / "episodes"
DEV = OUT / "dev"
LEDGER = OUT / "spend.jsonl"
SHM = Path("/dev/shm/v50_s6")
HELD = SHM / "held"
CACHE = SHM / "cache"
LOGS = SHM / "logs"
CAP = 90.0                            # US$, this study (list price of uncached calls)
BLOCK_RULE = 88.5                     # a block starts only if ledger + 1.25 x its projected cost <= this
GUARD_STOP = 89.5                     # no new call once ledger + live spend reaches this
V50_CAP = 210.0                       # overall cap over every v50 ledger
MIN_FREE_GB = 1.6                     # no episode starts below this (the task asks to keep at least 1.5 GB)

G25, G31, OSS = NC.CHEAP              # gemini-2.5-flash-lite, gemini-3.1-flash-lite, gpt-oss 20B
GEMINI = [G25, G31]
WORLDS = list(NC.WORLDS)
SIZES = list(NC.SIZES)
CS = [0.0, 0.25, 0.5, 0.75]
LLM_DESIGNS = list(V.DESIGNS)         # hierarchy, centre-tool, threshold2-v2, mosaic-11101-con-f0, adaptive
SEEDS = list(V.SEEDS)
DEV_SEEDS = list(V.DEV_SEEDS)
PLANNER = NC.PLANNER

# list-price cost per episode (US$; the pre-registration, section 8; 'adaptive' = 1.2 x the stored no-fading arm)
COST = {
    G25: {"hierarchy": (0.012, 0.023), "centre-tool": (0.008, 0.012), "threshold2-v2": (0.033, 0.063),
          "mosaic-11101-con-f0": (0.048, 0.105), "adaptive": (0.058, 0.126)},
    G31: {"hierarchy": (0.027, 0.053), "centre-tool": (0.015, 0.028), "threshold2-v2": (0.093, 0.180),
          "mosaic-11101-con-f0": (0.129, 0.246), "adaptive": (0.155, 0.295)},
    OSS: {"hierarchy": (0.003, 0.004), "centre-tool": (0.002, 0.002), "threshold2-v2": (0.007, 0.013),
          "mosaic-11101-con-f0": (0.010, 0.022), "adaptive": (0.012, 0.026)},
}


# ----------------------------------------------------------------------------- the span runner, pointed at this study
class V50Worlds(NC.CoupledWorlds):
    """Stands in for rescueenv.span inside scripts/nc_span_run.py episode(): world names carry the coupling
    ('simple-c25'); designs are built by rescueenv/v50_coupled_mosaic.py make()."""

    @staticmethod
    def make(world, n, design, engine, seed, base_reach=True, coord_floor=2000):
        if not base_reach or coord_floor != 2000:
            raise ValueError("the coupled worlds run only in the span study's configuration")
        kind, c = CW.parse_world(world)
        return V.make(kind, n, design, engine, seed, c)


def bind(out: Path = None):
    SR.OUT = out or EPIS
    SR.RS = V50Worlds()


def configure():
    """Point the coupled runner's module constants at this study."""
    NC.OUT, NC.EPIS, NC.LEDGER, NC.HELD = OUT, EPIS, LEDGER, HELD
    NC.HARD_CAP, NC.CEILING, NC.GUARD_MARGIN, NC.MIN_FREE_GB = GUARD_STOP + 0.5, BLOCK_RULE, 0.5, MIN_FREE_GB
    NC.gzip_log = finish


# ----------------------------------------------------------------------------- jobs
def jobs(models=None, designs=None, worlds=None, sizes=None, levels=None, seeds=None) -> list:
    return [("rescue", CW.world_name(w, c), n, d, m, s) for m in (models or GEMINI) for d in (designs or LLM_DESIGNS)
            for w in (worlds or WORLDS) for n in (sizes or SIZES) for c in (levels or CS)
            for s in (seeds if seeds is not None else SEEDS)]


def planner_jobs(seeds=None) -> list:
    return [("rescue", CW.world_name(w, c), n, d, PLANNER, s) for d in V.PLANNERS for w in WORLDS for n in SIZES
            for c in CS for s in (seeds if seeds is not None else SEEDS)]


def pilot_jobs() -> list:
    return [("rescue", CW.world_name(w, 0.75), 64, d, G25, s) for d in (V.ADAPT, V.TOOL) for w in WORLDS
            for s in DEV_SEEDS]


def estimate(job) -> float:
    return 0.0 if job[4] == PLANNER else COST[job[4]][job[3]][0 if job[2] == 32 else 1]


def proj(js: list) -> dict:
    return {j: {"mean": estimate(j), "high": 1.5 * estimate(j)} for j in js}


# ----------------------------------------------------------------------------- guards
def seed_used_elsewhere(seed: int) -> list:
    """Files under experiments/ (outside this study) whose name mentions the seed as an episode seed (s<seed>.json,
    -s<seed>., _s<seed>.): a held-out seed must not appear in any stored episode path."""
    r = subprocess.run(["find", str(ROOT / "experiments"), "-path", str(OUT), "-prune", "-o", "(", "-name",
                        f"s{seed}.*", "-o", "-name", f"*[-_]s{seed}[-_.]*", "-o", "-name", f"*seed{seed}*", ")",
                        "-print"], capture_output=True, text=True)
    return [x for x in r.stdout.splitlines() if x.strip()]


def other_ledgers_total(own: Path = None) -> float:
    own = own or LEDGER
    tot = 0.0
    for f in sorted(V50.glob("*/spend.jsonl")):
        if f.resolve() != Path(own).resolve():
            tot += NC.ledger_total(path=f)
    return tot


def v50_total(own: Path = None) -> float:
    return other_ledgers_total(own) + NC.ledger_total(path=own or LEDGER)


def refuse_if_over(projected: float, own: Path = None, cap: float = V50_CAP) -> None:
    """The overall v50 cap: no block starts if the total of every v50 ledger plus 1.25 x the block's projection would
    pass it."""
    t = v50_total(own)
    if t + 1.25 * projected > cap:
        raise SystemExit(f"refused: v50 total ${t:.2f} + 1.25 x ${projected:.2f} would pass ${cap:.0f}")


def block_allowed(ledger: float, projected: float, rule: float = BLOCK_RULE) -> bool:
    return ledger + 1.25 * projected <= rule


def projected_block(done_costs: list, estimate_usd: float) -> float:
    """Mean measured cost of the completed blocks of the same stage, else the estimate."""
    return sum(done_costs) / len(done_costs) if done_costs else estimate_usd


def block_cost(seed: int, models: list, ledger: Path = None) -> float:
    def sd(r):
        return r["seed"] if "seed" in r else (r.get("job") or [None] * 6)[5]
    return sum(float(r.get("api_usd", 0.0)) for r in NC.ledger_rows(ledger or LEDGER)
               if r.get("row") in ("episode", "failed_attempt") and sd(r) == seed and r.get("model") in models
               and r.get("proc", "").startswith("block"))


def remote_has_prereg() -> bool:
    """The pre-registration's first commit is on the remote."""
    f = "paper_nc/notes/prereg_v50_mosaic-coupled-districts.md"
    first = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", f], capture_output=True, text=True,
                           cwd=ROOT).stdout.split()
    if not first:
        return False
    r = subprocess.run(["git", "branch", "-r", "--contains", first[-1]], capture_output=True, text=True, cwd=ROOT)
    return bool(r.stdout.strip())


# ----------------------------------------------------------------------------- compact records
DROP = ("trace", "choices")


def compact(p: Path):
    """Rewrite an episode record without the per-tick trace and the per-step choice lists (the analysis reads
    neither)."""
    r = json.loads(p.read_text())
    for k in DROP:
        r["result"].pop(k, None)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, default=str, separators=(",", ":")))
    tmp.rename(p)


def finish(job):
    """After an episode: compact the record, move the decision log to /dev/shm (gzip) and keep the disk clear."""
    p = SR.path(job)
    log = p.with_suffix(".logs.jsonl")
    if log.exists():
        dest = LOGS / p.relative_to(SR.OUT).with_suffix(".logs.jsonl.gz")
        try:
            if shutil.disk_usage("/dev/shm").free > 2e9:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(log, "rb") as src, gzip.open(dest, "wb", compresslevel=3) as dst:
                    shutil.copyfileobj(src, dst)
        finally:
            log.unlink()
    if p.exists():
        compact(p)


def make_client(concurrency: int = 24):
    from natureswarm.llm import LLMClient
    CACHE.mkdir(parents=True, exist_ok=True)
    return LLMClient(max_concurrency=concurrency, timeout_s=600, max_retries=30, cache_dir=str(CACHE))


# ----------------------------------------------------------------------------- stages
def run_jobs(js: list, client, parallel: int, proc: str, out: Path = None):
    bind(out)
    configure()
    random.Random(0).shuffle(js)
    return NC.run(js, client, CAP, parallel, proc=proc, ledger=LEDGER, held=HELD, proj=proj(js))


def stage_dry(seed: int = DEV_SEEDS[0]):
    """Rule-based dry run (random orders; no call) of every arm and cell on one development seed."""
    bind(Path("/dev/shm/v50_s6/dryout"))
    n_ok = 0
    for d in LLM_DESIGNS:
        for w in WORLDS:
            for n in SIZES:
                for c in CS:
                    rows = []
                    rec = SR.episode(("rescue", CW.world_name(w, c), n, d, "dry", seed), None, policy=SR.dry_policy(rows))
                    n_ok += 1
                    print(d, w, n, c, "calls", len(rows), "score", round(rec["result"]["score"], 3), flush=True)
    for d in V.PLANNERS:
        for w in WORLDS:
            for n in SIZES:
                for c in CS:
                    rec = SR.episode(("rescue", CW.world_name(w, c), n, d, PLANNER, seed), None)
                    n_ok += 1
    print("dry run complete:", n_ok, "episodes")


def stage_blocks(models_stage: str, parallel: int, concurrency: int, only_seeds=None):
    assert remote_has_prereg(), "the pre-registration is not on the remote"
    for s in SEEDS:
        used = seed_used_elsewhere(s)
        assert not used, f"seed {s} appears in {used[:3]}"
    models = GEMINI if models_stage == "gemini" else [OSS]
    est = {s: sum(estimate(j) for j in jobs(models=models, seeds=[s])) for s in SEEDS}
    client = make_client(concurrency)
    done_costs = []
    for s in (only_seeds or SEEDS):
        js = jobs(models=models, seeds=[s])
        bind()
        todo = [j for j in js if not SR.done(j)]
        if not todo:
            done_costs.append(block_cost(s, models))
            continue
        ledger = NC.ledger_total(path=LEDGER)
        pj = projected_block(done_costs, est[s])
        if not block_allowed(ledger, pj):
            print(f"block {s}: not started: ledger ${ledger:.2f} + 1.25 x ${pj:.2f} > ${BLOCK_RULE}", flush=True)
            break
        refuse_if_over(pj)
        NC.HARD_CAP = min(GUARD_STOP, V50_CAP - 0.5 - other_ledgers_total()) + NC.GUARD_MARGIN
        print(f"block {s} ({models_stage}): {len(todo)} episodes; projected ${pj:.2f}; ledger ${ledger:.2f}; "
              f"other v50 ${other_ledgers_total():.2f}", flush=True)
        run_jobs(todo, client, parallel, proc=f"block-{models_stage}-{s}")
        c = block_cost(s, models)
        done_costs.append(c)
        print(f"block {s} done: ${c:.2f}; ledger ${NC.ledger_total(path=LEDGER):.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "pilot", "planners", "blocks", "status"])
    ap.add_argument("--stage", default="gemini", choices=["gemini", "oss"])
    ap.add_argument("--seeds", default="")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=24)
    a = ap.parse_args()
    if a.cmd == "dry":
        stage_dry()
        return
    if a.cmd == "status":
        bind()
        print(f"ledger ${NC.ledger_total(path=LEDGER):.3f}; other v50 ${other_ledgers_total():.2f}; "
              f"free {NC.free_gb():.1f} GB")
        for name, js in (("planners", planner_jobs()), ("gemini", jobs(models=GEMINI)), ("gpt-oss", jobs(models=[OSS]))):
            print(f"{name}: {sum(SR.done(j) for j in js)} of {len(js)} episodes done")
        return
    if a.cmd == "pilot":
        refuse_if_over(sum(estimate(j) for j in pilot_jobs()))
        run_jobs(pilot_jobs(), make_client(a.concurrency), min(a.parallel, 4), "pilot", out=DEV)
        return
    assert remote_has_prereg(), "the pre-registration is not on the remote"
    if a.cmd == "planners":
        for s in SEEDS:
            assert not seed_used_elsewhere(s), s
        run_jobs(planner_jobs(), None, a.parallel, "planners")
        return
    stage_blocks(a.stage, a.parallel, a.concurrency, [int(x) for x in a.seeds.split(",")] if a.seeds else None)


if __name__ == "__main__":
    main()
