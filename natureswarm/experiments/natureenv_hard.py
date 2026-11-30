"""(k) NatureEnv: eight harder held-out missions (paper Supplementary Note 17).

Two missions per family, each derived from a standard or targeted mission and harder along one axis: twelve cavities
with two equally good ones (``nest-k12-rival``) or with one attribute seen per visit (``nest-k12-glimpse``), a network
of eight routes with a stretch blocked mid-episode (``trail-maze``), rich patches watched by a hunter
(``forage-risk``), competition on a landscape of patches that flower briefly (``compete-flux-vs-hierarchy``,
``compete-flux-vs-broadcast``), and migration past a ridge with two passes or in a crosswind
(``migrate-f30-barrier``, ``migrate-f30-crosswind``). The paper's run: the six first designs and team-wide
NatureSwarm, four models, seeds 20 to 22 (672 episodes, US$3.76 at list prices).

  --paper   print the stored summary of the paper's run (no model, no episode is run)
  --smoke   one mission per family, the seven designs, model-free policies (a few seconds)

Scores are normalized as the registered plan states: nest-site selection and migration use the mission's score,
competition the colony's share of the food, and the two foraging missions the food collected divided by the most any
of the seven designs collected on the same habitat with any model of the run.

    natureswarm experiment natureenv-hard --paper
    natureswarm experiment natureenv-hard --smoke
    natureswarm experiment natureenv-hard --models gemini-2.5-flash-lite --seeds 20-22 --max-spend 2
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .. import designs
from ..api import run_natureenv
from ..natureenv.missions import HARD, HARD_BASE
from . import common as C

NAME = "natureenv-hard"
CFG = C.config(NAME)                                       # configs/natureenv-hard.json
DESIGNS, MODELS, SEEDS = CFG["designs"], CFG["models"], CFG["seeds"]
SMOKE_MISSIONS = CFG["smoke"]["missions"]
SUMMARY = Path(__file__).resolve().parents[1] / "data" / "natureenv_hard_summary.json"


def jobs(args) -> list:
    missions = C.strs_arg(args.missions) if args.missions else (SMOKE_MISSIONS if args.smoke else CFG["missions"])
    for m in missions:
        if m not in HARD:
            raise SystemExit(f"{NAME}: '{m}' is not one of the harder missions ({', '.join(HARD)})")
    ds = C.strs_arg(args.designs) if args.designs else DESIGNS
    return [{"model": m, "cell": mi, "design": designs.resolve(d), "seed": s}
            for m in C.models_of(args, MODELS) for mi in missions for d in ds
            for s in C.seeds_of(args, SEEDS, CFG["smoke"]["seeds"])]


def normalize(recs: list) -> list:
    """Add 'norm' to every record (the normalized score of the registered plan, 0 to 1)."""
    best = defaultdict(float)
    for r in recs:
        if r["family"] == "forage":
            best[(r["mission"], r["seed"])] = max(best[(r["mission"], r["seed"])], r["result"].get("food") or 0.0)
    for r in recs:
        if r["family"] == "forage":
            top = best.get((r["mission"], r["seed"]))
            r["norm"] = (r["result"].get("food") or 0.0) / top if top else float("nan")
        elif r["family"] == "compete":
            r["norm"] = r["result"].get("share")
        else:
            r["norm"] = r["result"].get("score")
    return recs


def paper_summary() -> dict:
    """The stored summary of the paper's run (``natureswarm/data/natureenv_hard_summary.json``)."""
    return json.loads(SUMMARY.read_text())


def print_paper() -> None:
    S = paper_summary()
    ds = S["designs"]
    lab = {d: designs.label(d) for d in ds}
    print(f"Harder held-out missions of NatureEnv, the paper's run: {S['episodes']} episodes, "
          f"{len(S['models'])} models ({', '.join(C.MODEL_LABEL.get(m, m) for m in S['models'])}), seeds {S['seeds'][0]} to {S['seeds'][-1]}, "
          f"US${S['list_price_cost_usd']:.2f} at list prices. Stored numbers; nothing is run.\n")
    w = max(len(m) for m in S["missions"]) + 2
    print("Normalized score (0 to 100), mean over models and seeds")
    print("mission".ljust(w) + "".join(lab[d].rjust(24) for d in ds))
    for m in S["missions"]:
        print(m.ljust(w) + "".join(f"{100 * S['score_by_mission'][m][d]:.1f}".rjust(24) for d in ds))
    print("all eight".ljust(w) + "".join(f"{100 * S['score_all'][d]:.1f}".rjust(24) for d in ds))
    print("\nEach design minus the coordinator, score points [95% interval], paired over mission, model and seed")
    for r in S["minus_coordinator"]:
        print(f"  {lab[r['design']]:24s} {100 * r['difference']:+6.1f} [{100 * r['ci95'][0]:+.1f}, {100 * r['ci95'][1]:+.1f}]"
              f"   higher / lower {r['higher']} / {r['lower']}   Holm p {r['p_holm']:.2f}")
    print("\nDerived from: " + "; ".join(f"{m} from {b}" for m, b in HARD_BASE.items()))


def main(argv=None) -> int:
    ap = C.parser(NAME, __doc__)
    ap.add_argument("--paper", action="store_true", help="print the stored summary of the paper's run and stop")
    ap.add_argument("--missions", default="", help="comma-separated mission names (default: the eight harder missions)")
    ap.add_argument("--designs", default="", help="comma-separated designs (default: the seven designs of the paper's run)")
    args = ap.parse_args(argv)
    if args.paper:
        print_paper()
        return 0
    out = C.out_dir(args, NAME)
    kw = C.engine_kw(args)

    def one(job, client):
        return run_natureenv(job["cell"], job["design"], job["model"], job["seed"], client=client, **kw)
    recs = normalize(C.run(jobs(args), one, args, out, NAME))
    C.summary(recs, out, rows=("model", "cell"), value="norm", title="Normalized score by mission")
    C.policy_note(recs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
