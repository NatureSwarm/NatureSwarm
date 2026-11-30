#!/usr/bin/env python3
"""Round 39, amendment A3 of registrations/plan_r39_message_board.md: the message board run by Gemini 4 Argon in the
span worlds with 32, 64 and 128 drones, seeds 0 to 2, turn-based, through the code path of P-frontier-own
(scripts/nc_v30_p_frontier_own_run.py). This wrapper changes only the design (the board), the output directory, the
registration file, the cap and the projected prices; everything else (Router, CallLog, ArgonGuard, the 32,768-token
reply budget, the cap guard, seed-by-seed order) is that runner's.

  python3 scripts/r39_argon_board_run.py fake        # fake model through the whole stack (no spend)
  python3 scripts/r39_argon_board_run.py run [--seeds 0,1,2] [--parallel 6]
  python3 scripts/r39_argon_board_run.py status
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import sys
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_v30_p_frontier_own_run as PFO  # noqa: E402

PFO.OUT = ROOT / "experiments/nc/r39_board/argon"
PFO.PREREG = ROOT / "paper_nc/notes/plan_r39_message_board.md"
PFO.CAP = 230.0
PFO.ARM = "AB"                                   # Argon's board
PFO.PROJECTED = {32: 2.5, 64: 6.5, 128: 20.0}
DESIGN = "board"


def entries(seeds=PFO.SEEDS, model=None):
    model = model or PFO.R.ARGON
    return [{"arm": PFO.ARM, "mode": "tb", "world": w, "n": n, "design": DESIGN, "model": model, "seed": s,
             "stage": "main"} for s in seeds for w in PFO.WORLDS for n in PFO.SIZES]


PFO.entries = entries
_point = PFO.point_paths
PFO.point_paths = lambda out=None: _point(out or PFO.OUT)

if __name__ == "__main__":
    PFO.main()
