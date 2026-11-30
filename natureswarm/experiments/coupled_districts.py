"""(h) Coupled districts: what if work crosses districts? (paper Supplementary Note 6)

One district in four becomes a hotspot, and every other district moves a share c of its victims, as whole sites, into
its nearest hotspot (c = 0, 0.25, 0.5 or 0.75). Designs that act within a district should lose as c grows; designs
that see the whole team should not.

Designs: the coordinator, the state-table coordinator, the coordinator with the planner tool, response-threshold
drones, NatureSwarm with neighbour or network-wide sharing, NatureSwarm with a coordinator (an earlier setting), the greedy
planner and the district-bound planner (the planners make no model call). The paper's tests concern 64 drones (seeds 0-2;
NatureSwarm with a coordinator ran on new seeds 5010-5014 with the two Gemini Flash-Lite models). The second table gives each design's rescues minus
those of the better district-local design (response-threshold drones or NatureSwarm with neighbour sharing) at each c.

    natureswarm experiment coupled-districts --smoke
    natureswarm experiment coupled-districts --models gemini-2.5-flash-lite --sizes 32 --coupling 0,0.75 --seeds 0
"""
from __future__ import annotations

from .. import designs
from ..api import run_rescue
from . import common as C

NAME = "coupled-districts"
CFG = C.config(NAME)                                       # configs/coupled-districts.json
DESIGNS, LEVELS, SMOKE = CFG["designs"], CFG["coupling"], CFG["smoke"]
SMOKE_DESIGNS = SMOKE["designs"]
PLANNERS = ("greedy-planner", "district-planner")
LOCAL = ("response-threshold", "natureswarm-neighbour")


def jobs(args) -> list:
    ds = [designs.resolve(d) for d in (C.strs_arg(args.designs) if args.designs else (SMOKE_DESIGNS if args.smoke else DESIGNS))]
    sizes = C.ints_arg(args.sizes) if args.sizes else (SMOKE["sizes"] if args.smoke else CFG["sizes"])
    levels = [float(x) for x in C.strs_arg(args.coupling)] if args.coupling else (SMOKE["coupling"] if args.smoke else LEVELS)
    worlds = C.strs_arg(args.worlds) if args.worlds else (SMOKE["worlds"] if args.smoke else CFG["worlds"])
    out = []
    for d in ds:
        for m in (["planner"] if d in PLANNERS else C.models_of(args, CFG["models"])):
            out += [{"model": m, "cell": f"{w}-{n}-c{int(round(100 * c)):02d}", "design": d, "seed": s, "world": w,
                     "n_drones": n, "coupling": c} for w in worlds for n in sizes for c in levels
                    for s in C.seeds_of(args, CFG["seeds"], SMOKE["seeds"])]
    return out


def main(argv=None) -> int:
    ap = C.parser(NAME, __doc__)
    ap.add_argument("--sizes", default="", help="32, 64 or both (default: both)")
    ap.add_argument("--coupling", default="", help="shares of victims moved into hotspots (default 0,0.25,0.5,0.75)")
    ap.add_argument("--worlds", default="", help="simple, complex or both")
    ap.add_argument("--designs", default="", help="comma-separated designs")
    args = ap.parse_args(argv)
    out = C.out_dir(args, NAME)
    kw = C.engine_kw(args)

    def one(job, client):
        return run_rescue(job["design"], job["model"], job["seed"], world=job["world"], n_drones=job["n_drones"],
                          coupling=job["coupling"], client=client, **kw)
    recs = C.run(jobs(args), one, args, out, NAME)
    table = C.summary(recs, out, rows=("cell",), title="Victims rescued (%), mean over models and seeds")
    by = {}
    for t in table:
        by.setdefault(t["cell"], {})[t["design"]] = t["score"]
    print("\nRescues minus those of the better district-local design (percentage points):")
    for cell, v in sorted(by.items()):
        local = [v[d] for d in LOCAL if d in v]
        if not local:
            continue
        print(f"  {cell:20s} " + "  ".join(f"{d} {100 * (s - max(local)):+.1f}" for d, s in sorted(v.items()) if d not in LOCAL))
    C.policy_note(recs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
