#!/usr/bin/env python3
"""v45 S5 'code-only-baseline' (pre-registered in registrations/prereg_v45_code-only-baseline.md): decentralized
drones with no language model, played by code on the prompts of the language-model designs.

Arms (no model call; the engine has no client and a policy plays every decision):
  CT  code-only response-threshold drones: rescueenv/code_threshold.py code_threshold_policy on the threshold2-v2
      prompts (span worlds and the 8-drone missions)
  CM  code-only Mosaic drones: rescueenv/heuristic_drone.py heuristic_policy, unchanged, on the Mosaic prompts of the
      adaptive-Mosaic study: roost-v1 with 8 drones (span and missions), mosaic-11101-con-f10 (con-f10) from 16 drones
  CC  code-only coordinator (descriptive): rescueenv/classic.py classic_policy, unchanged, on the 8-drone missions
Worlds are built exactly as the adaptive-Mosaic study built them (scripts/nc_v41_adaptive_run.py build and episode
with policy=...; compact() gives the record).

Seeds: test span 600-602 and missions 600-605 (the adaptive-Mosaic study's held-out seeds, whose stored Gemini 2.5
Flash-Lite and gpt-oss 20B episodes are the comparators); descriptive 4500-4519 and span seeds 1-2. Development seeds
4580-4589: parse and crash checks only (zero fallback answers required).

Storage: compact records in experiments/nc/v45/code-only-baseline/episodes/code/<condition>/<arm>/s<seed>.json.
Ledger: experiments/nc/v45/code-only-baseline/spend.jsonl, process rows with zero spend (cap US$0).

  python3 scripts/nc_v45_code_only_run.py dev [--workers 3]     # development seeds, parse checks
  python3 scripts/nc_v45_code_only_run.py run [--workers 3]     # every registered episode
  python3 scripts/nc_v45_code_only_run.py status
  python3 scripts/nc_v45_code_only_run.py hashes                # SHA-256 of the frozen files (amendment Z0)
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

STUDY = "code-only-baseline"
OUT = ROOT / "experiments/nc/v45" / STUDY
COMPACT = OUT / "episodes"
LEDGER = OUT / "spend.jsonl"
PREREG = ROOT / "paper_nc/notes/prereg_v45_code-only-baseline.md"
CAP = 0.0
MODEL = "code"

WORLDS = ["simple", "complex"]
SIZES = [8, 16, 32, 64, 128]
MISSIONS = ["rescue-clustered", "rescue-misinfo", "rescue-blackout", "rescue-basefail"]
TEST_SPAN = [600, 601, 602]
TEST_STD = [600, 601, 602, 603, 604, 605]
EXTRA = list(range(4500, 4520))
SPAN_STUDY = [1, 2]
DEV = list(range(4580, 4590))
SPAN_ARMS = ["CT", "CM"]
STD_ARMS = ["CT", "CM", "CC"]
FROZEN = ["rescueenv/code_threshold.py", "rescueenv/heuristic_drone.py", "rescueenv/classic.py",
          "scripts/nc_v45_code_only_run.py", "scripts/nc_v45_code_only.py", "tests/test_code_threshold.py",
          "scripts/nc_v41_adaptive_run.py", "scripts/nc_span.py"]


def design(kind: str, cond, arm: str) -> str:
    """The language-model design whose prompts the code-only arm reads (the adaptive study's arm names)."""
    if arm == "CT":
        return "threshold2-v2"
    if arm == "CC":
        return "hierarchy"
    n = cond[1] if kind == "span" else 8
    return "roost-v1" if n == 8 else "con-f10"


def policy(arm: str):
    if arm == "CT":
        from natureswarm.rescueenv.code_threshold import code_threshold_policy
        return code_threshold_policy
    if arm == "CM":
        from natureswarm.rescueenv.heuristic_drone import heuristic_policy
        return heuristic_policy
    from natureswarm.rescueenv.classic import classic_policy
    return classic_policy


def jobs(seeds_span, seeds_std) -> list:
    out = [("span", (w, n), a, s) for w in WORLDS for n in SIZES for a in SPAN_ARMS for s in seeds_span]
    out += [("std", m, a, s) for m in MISSIONS for a in STD_ARMS for s in seeds_std]
    return out


def registered_jobs() -> list:
    return jobs(TEST_SPAN + EXTRA + SPAN_STUDY, TEST_STD + EXTRA)


def cond_name(kind, cond) -> str:
    return f"span-{cond[0]}-{cond[1]}" if kind == "span" else cond


def path(job, dev=False) -> Path:
    kind, cond, arm, s = job
    return (OUT / "dev" if dev else COMPACT) / MODEL / cond_name(kind, cond) / arm / f"s{s}.json"


class NoClient:
    """Stands in for a model client: any call raises (the study makes no model call)."""
    stats = None

    def generate(self, *a, **k):
        raise RuntimeError("code-only study: no model call is allowed")


def play(job_dev):
    job, dev = job_dev
    import nc_v41_adaptive_run as A
    import nc_span_run as SR
    kind, cond, arm, s = job
    p = path(job, dev)
    if p.exists():
        return json.loads(p.read_text())
    st = SR.engine_settings("rescue", MODEL)
    eng = SR.SpanEngine(None, MODEL, temperature=0.7, base_seed=s, policy=policy(arm), **st)
    eng.client = NoClient()
    t0 = time.time()
    ajob = (kind, cond, design(kind, cond, arm), MODEL, s)
    res = A.build(ajob, eng).run()
    rec = A.compact(ajob, res, eng, time.time() - t0)
    rec["arm"], rec["design"] = arm, ajob[2]
    rec["code"] = {"parse_failures": eng.parse_failures, "decisions": eng.calls}
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(p)
    return rec


def ledger_add(row: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as fh:
        fh.write(json.dumps(row) + "\n")


def registered() -> tuple:
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    r = str(PREREG.relative_to(ROOT))
    if not git("ls-files", r):
        return False, "pre-registration not committed"
    first = git("log", "--diff-filter=A", "--format=%H", "--", r).splitlines()
    if not first or not git("branch", "-r", "--contains", first[-1]):
        return False, "pre-registration commit not on the remote"
    txt = PREREG.read_text()
    if "Amendment Z0" not in txt:
        return False, "amendment Z0 (frozen hashes) not in the pre-registration"
    return True, first[-1]


def run_all(js: list, dev: bool, workers: int, tag: str):
    left = [j for j in js if not path(j, dev).exists()]
    print(f"{tag}: {len(js)} episodes, {len(js) - len(left)} stored, {len(left)} to run", flush=True)
    left.sort(key=lambda j: -(j[1][1] if j[0] == "span" else 8))
    t0, done, fails = time.time(), 0, 0
    ledger_add({"row": "process", "tag": tag, "start": time.strftime("%Y-%m-%d %H:%M:%S"), "episodes": len(left),
                "api_usd": 0.0})
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(play, (j, dev)): j for j in left}
        for f in as_completed(futs):
            j = futs[f]
            r = f.result()
            done += 1
            fails += r["code"]["parse_failures"]
            if done % 25 == 0 or r["code"]["parse_failures"]:
                print(f"[{done}/{len(left)}] {time.time() - t0:.0f}s {path(j, dev).relative_to(OUT)} "
                      + ("" if dev else f"score={r['score']:.3f} ") + f"pf={r['code']['parse_failures']}", flush=True)
    ledger_add({"row": "process", "tag": tag, "end": time.strftime("%Y-%m-%d %H:%M:%S"), "episodes": done,
                "parse_failures": fails, "api_usd": 0.0})
    print(f"{tag}: done {done} in {time.time() - t0:.0f}s, parse failures {fails}", flush=True)


def cmd_dev(a):
    run_all(jobs(DEV, DEV), True, a.workers, "dev")
    tot, by = 0, {}
    for j in jobs(DEV, DEV):
        r = json.loads(path(j, True).read_text())
        by.setdefault(j[2], [0, 0])
        by[j[2]][0] += r["code"]["parse_failures"]
        by[j[2]][1] += r["code"]["decisions"]
        tot += r["code"]["parse_failures"]
    print("development parse check (fallbacks / decisions):", by)
    (OUT / "dev_check.json").write_text(json.dumps({"seeds": DEV, "fallbacks_by_arm": by, "total_fallbacks": tot},
                                                  indent=1))


def cmd_run(a):
    ok, why = registered()
    if not ok:
        raise SystemExit(f"not registered: {why}")
    run_all(registered_jobs(), False, a.workers, "main")


def cmd_status(a):
    js = registered_jobs()
    have = [j for j in js if path(j).exists()]
    print(f"{len(have)} of {len(js)} episodes stored; cap US${CAP:.2f}, no model call")


def cmd_hashes(a):
    for f in FROZEN:
        print(hashlib.sha256((ROOT / f).read_bytes()).hexdigest(), f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dev", "run", "status", "hashes"])
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    {"dev": cmd_dev, "run": cmd_run, "status": cmd_status, "hashes": cmd_hashes}[a.cmd](a)


if __name__ == "__main__":
    main()
