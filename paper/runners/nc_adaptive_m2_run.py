#!/usr/bin/env python3
"""Runner of the adaptive NatureSwarm's replication with a second model (protocol
registrations/prereg_adaptive_second_model.md). It binds scripts/nc_v41_adaptive_run.py, unchanged, to Gemini 3.1
Flash-Lite, to the arms of the protocol and to experiments/nc/adaptive_m2.

  python3 scripts/nc_adaptive_m2_run.py project
  python3 scripts/nc_adaptive_m2_run.py run --phase 1 [--parallel 24]
  python3 scripts/nc_adaptive_m2_run.py run --phase 2
  python3 scripts/nc_adaptive_m2_run.py status
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import os
import sys
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import nc_v41_adaptive_run as R  # noqa: E402

G31 = "gemini-3.1-flash-lite"
R.OUT = ROOT / "experiments/nc/adaptive_m2"
R.COMPACT = R.OUT / "episodes"
R.PILOT = R.OUT / "pilot"
R.LEDGER = R.OUT / "spend.jsonl"
R.SHM = Path(os.environ.get("ADAPTIVE_M2_SHM", "/dev/shm/adaptive_m2"))
R.FULL = R.SHM / "episodes"
R.CACHE_DB = R.SHM / "cache" / "main.sqlite"
R.PROTOCOL = ROOT / "paper_nc/notes/prereg_adaptive_second_model.md"
R.CAP, R.HARD, R.CALL_GUARD = 30.0, 29.0, 29.5
R.STORED_SPAN[G31] = "gemini-3.1-flash-lite"
SPAN_ARMS = ["hierarchy", "con-f10", "adaptive"]
STD_ARMS = ["hierarchy", "roost-v1", "con-f10", "adaptive"]


def jobs(models=None):
    out = [("span", (w, n), a, G31, s) for w in R.WORLDS for n in R.SIZES for a in SPAN_ARMS for s in R.SPAN_SEEDS]
    out += [("std", m, a, G31, s) for m in R.MISSIONS for a in STD_ARMS for s in R.STD_SEEDS]
    return out


R.jobs = jobs
R.PHASE2 = ("adaptive",)

if __name__ == "__main__":
    R.OUT.mkdir(parents=True, exist_ok=True)
    R.main()
