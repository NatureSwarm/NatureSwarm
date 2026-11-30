#!/usr/bin/env python3
"""Run registered in registrations/prereg_fig3c_fill.md: Gemini 4 Argon's coordinator on rescue-blackout and
rescue-misinfo (8 drones, seeds 0-4), through the code path of study E2 (scripts/nc_info_load_run.py e_episode,
rescueenv/run.py episode, both unchanged). Only the output directory and the spend ledger differ.

Amendment A1 of the protocol: the Gemini API route (gemini-4-argon) and the comparator rescue-clustered rerun on it.

Episodes: experiments/nc/fig3c_fill/stress/e2/<model>/<mission>/hierarchy/s<seed>.json (with <episode>.calls.json);
ledger: experiments/nc/fig3c_fill/spend.jsonl.

  python3 scripts/nc_fig3c_fill_run.py dry      # lists the jobs and the stored comparator episodes; no model call
  python3 scripts/nc_fig3c_fill_run.py run [--cap 3.0]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import sys
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import nc_info_load_run as IL  # noqa: E402

OUT = ROOT / "experiments/nc/fig3c_fill"
MISSIONS = ("rescue-blackout", "rescue-misinfo", "rescue-clustered")   # the comparator too (amendment A1)
GEMINI_ARGON = "gemini-4-argon"       # amendment A1: the Gemini API route; same model, same settings
SEEDS = tuple(range(5))
BASE = ROOT / "experiments/nc/info_load/stress/e2" / IL.ARGON.replace("/", "_") / "rescue-clustered" / IL.DESIGN


def jobs():
    return [("e2", m, s) for m in MISSIONS for s in SEEDS]


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "dry"
    cap = float(sys.argv[sys.argv.index("--cap") + 1]) if "--cap" in sys.argv else 3.0
    IL.OUT, IL.E_OUT, IL.LEDGER = OUT, OUT / "stress", OUT / "spend.jsonl"          # this run's directory only
    price = IL.SC.STRONG_PRICE                                                      # US$2 / US$10 per million tokens
    IL.ARGON = GEMINI_ARGON
    IL.list_cost = lambda model, pin, pout: (pin * price[0] + pout * price[1]) / 1e6
    for s in SEEDS:
        assert (BASE / f"s{s}.json").exists(), ("stored comparator missing", s)
    J = jobs()
    if cmd == "dry":
        for j in J:
            print(j, "->", IL.e_path(j).relative_to(ROOT), "(done)" if IL.e_path(j).exists() else "")
        print(len(J), "episodes; comparator:", BASE.relative_to(ROOT))
        return
    assert cmd == "run"
    st, fails = IL.run_e(J, IL.make_client(40), cap, parallel=15, proc="fig3c")
    print(f"done: {st['ran']} run, {fails} failed; ledger ${IL.ledger_total():.3f}")


if __name__ == "__main__":
    main()
