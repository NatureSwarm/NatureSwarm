"""(a) NatureEnv: designs by mission and model (paper Fig. 3a-c).

The 24 missions (nest-site selection, foraging and trails, competition, migration) run by each design with each
model on the same habitats (a seed fixes the habitat for every design and model).

  --set main          the six first designs: coordinator, solitary, bee, ant, flock, broadcast (Fig. 3a, 3c;
                      eight models, seeds 0-2)
  --set confirmation  NatureSwarm with network-wide sharing, the message board, bee, solitary and the coordinator on the 24 missions
                      and the two missions where a hub can fail, nest-k7-liars and trail-block-early (Fig. 3b; seeds
                      3-5 for the two Gemini Flash-Lite models, seeds 0-2 for gpt-oss 20B and Gemma 3 12B)

Scores are normalized as in the paper: nest-site selection and migration use the mission's score, competition the
colony's share of the food, and foraging the food collected divided by the most any of the six first designs
collected on the same habitat with any model of the run.

    natureswarm experiment natureenv-grid --smoke
    natureswarm experiment natureenv-grid --models gemini-2.5-flash-lite --seeds 0-2 --max-spend 5
"""
from __future__ import annotations

from collections import defaultdict

from .. import designs
from ..api import run_natureenv
from ..natureenv.missions import MISSIONS
from . import common as C

NAME = "natureenv-grid"
CFG = C.config(NAME)                                       # configs/natureenv-grid.json
MAIN = CFG["sets"]["main"]["designs"]
MAIN_MODELS = CFG["sets"]["main"]["models"]
MAIN_SEEDS = CFG["sets"]["main"]["seeds"]
CONFIRMATION = CFG["sets"]["confirmation"]["designs"]
HUB_MISSIONS = CFG["sets"]["confirmation"]["extra_missions"]
CONFIRMATION_SEEDS = CFG["sets"]["confirmation"]["seeds_by_model"]
SMOKE_MISSIONS, SMOKE_DESIGNS = CFG["smoke"]["missions"], CFG["smoke"]["designs"]


def jobs(args) -> list:
    conf = args.set == "confirmation"
    if args.smoke:
        missions, ds = SMOKE_MISSIONS, SMOKE_DESIGNS
    else:
        missions = list(MISSIONS) + (HUB_MISSIONS if conf else [])
        ds = CONFIRMATION if conf else MAIN
    if args.missions:
        missions = C.strs_arg(args.missions)
    if args.designs:
        ds = C.strs_arg(args.designs)
    models = C.models_of(args, list(CONFIRMATION_SEEDS) if conf else MAIN_MODELS)
    out = []
    for m in models:
        seeds = C.seeds_of(args, CONFIRMATION_SEEDS.get(m, MAIN_SEEDS) if conf else MAIN_SEEDS, CFG["smoke"]["seeds"])
        out += [{"model": m, "cell": mi, "design": designs.resolve(d), "seed": s} for mi in missions for d in ds for s in seeds]
    return out


def normalize(recs: list) -> list:
    """Add 'norm' to every record (the paper's normalized score, 0 to 1)."""
    best = defaultdict(float)
    for r in recs:
        if r["family"] == "forage" and r["design"] in MAIN:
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


def main(argv=None) -> int:
    ap = C.parser(NAME, __doc__)
    ap.add_argument("--set", default="main", choices=["main", "confirmation"])
    ap.add_argument("--missions", default="", help="comma-separated mission names (default: the 24 missions)")
    ap.add_argument("--designs", default="", help="comma-separated designs (default: the set's designs)")
    args = ap.parse_args(argv)
    out = C.out_dir(args, NAME)
    kw = C.engine_kw(args)

    def one(job, client):
        return run_natureenv(job["cell"], job["design"], job["model"], job["seed"], client=client, **kw)
    recs = normalize(C.run(jobs(args), one, args, out, NAME))
    C.summary(recs, out, rows=("model", "family"), value="norm", title="Normalized score by mission family")
    C.policy_note(recs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
