"""(c) Hub failures: a silent base, radio loss, false reports, lying scouts and a blocked trail (paper Fig. 6a, 6b).

Five missions in which a hub can fail or be misled, each next to the mission it modifies (same world, seed by seed):

  silent base     rescue-basefail     the base station relays, stores and posts nothing from time step 15 to 44
  radio loss      rescue-blackout     radios reach 3 cells instead of 12
  false reports   rescue-misinfo      two of the eight drones report six phantom victim sites
  (reference)     rescue-clustered
  lying scouts    nest-k7-liars       two scouts advertise a poor cavity (reference: nest-k7-static)
  blocked trail   trail-block-early   the shortest path is blocked from time step 18 on (reference: trail-block)

Designs: the coordinator and NatureSwarm with network-wide sharing (Fig. 6a); --designs adds others, for example
response-threshold, natureswarm-adaptive or greedy-planner in the drone missions (Fig. 6b). The table gives each
design's score and NatureSwarm's difference from the coordinator in score points. Trail scores are the food
collected divided by the most any of the six first designs of the run collected on the same habitat (here the
coordinator, unless --designs adds bee or solitary, the paper's reference designs).

    natureswarm experiment hub-failures --smoke
    natureswarm experiment hub-failures --models gemini-2.5-flash-lite --max-spend 2
"""
from __future__ import annotations

from .. import designs
from ..api import run_natureenv, run_rescue
from . import common as C
from .natureenv_grid import normalize

NAME = "hub-failures"
CFG = C.config(NAME)                                       # configs/hub-failures.json
RESCUE, NATURE = CFG["rescue_missions"], CFG["natureenv_missions"]         # mission -> the disruption it holds
DESIGNS = CFG["designs"]
NATURE_SEEDS = CFG["natureenv_seeds_by_model"]              # the seeds of the confirmation set of natureenv-grid
MODELS = list(NATURE_SEEDS)
RESCUE_SEEDS = CFG["rescue_seeds"]


def jobs(args) -> list:
    ds = [designs.resolve(d) for d in (C.strs_arg(args.designs) if args.designs else DESIGNS)]
    missions = C.strs_arg(args.missions) if args.missions else list(RESCUE) + list(NATURE)
    out = []
    for m in C.models_of(args, MODELS):
        for mi in missions:
            env = "rescueenv" if mi in designs.RESCUE_MISSIONS else "natureenv"
            default = RESCUE_SEEDS if env == "rescueenv" else NATURE_SEEDS.get(m, [0, 1, 2])
            for d in ds:
                bed = "mission" if env == "rescueenv" else "natureenv"
                if d in designs.DESIGNS and not getattr(designs.DESIGNS[d], bed):
                    continue                                   # the design does not exist in this test bed
                out += [{"model": m, "cell": mi, "design": d, "seed": s, "env": env}
                        for s in C.seeds_of(args, default, CFG["smoke"]["seeds"])]
    return out


def main(argv=None) -> int:
    ap = C.parser(NAME, __doc__)
    ap.add_argument("--missions", default="", help="comma-separated missions (default: the five and their references)")
    ap.add_argument("--designs", default="", help="comma-separated designs (default: coordinator,natureswarm)")
    args = ap.parse_args(argv)
    out = C.out_dir(args, NAME)
    kw = C.engine_kw(args)

    def one(job, client):
        if job["env"] == "rescueenv":
            return run_rescue(job["design"], job["model"], job["seed"], mission=job["cell"], client=client, **kw)
        return run_natureenv(job["cell"], job["design"], job["model"], job["seed"], client=client, **kw)
    recs = C.run(jobs(args), one, args, out, NAME)
    normalize([r for r in recs if r["env"] == "natureenv"])          # adds 'norm' to the NatureEnv records
    for r in recs:
        if r["env"] == "rescueenv":
            r["norm"] = r["score"]
        r["disruption"] = {**RESCUE, **NATURE}.get(r["cell"], r["cell"])
    table = C.summary(recs, out, rows=("disruption", "cell"), value="norm", title="Score by mission")
    by = {}
    for t in table:
        by.setdefault((t["disruption"], t["cell"]), {})[t["design"]] = t["norm"]
    print("\nNatureSwarm, network-wide sharing minus the coordinator (score points):")
    for (name, cell), v in sorted(by.items()):
        if "coordinator" in v and "natureswarm" in v:
            print(f"  {name:22s} {cell:20s} {100 * (v['natureswarm'] - v['coordinator']):+6.1f}")
    C.policy_note(recs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
