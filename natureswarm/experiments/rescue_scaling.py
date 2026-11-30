"""(b) RescueEnv: growing teams, 8 to 128 drones and up to 1,024 (paper Fig. 2f; Fig. 3d, 3e).

A team of N drones works in N / 8 districts, each a copy of the standard world with its own fire, victims and base;
the base stations form one network, so the coordinator hears and orders every drone at every size. Two worlds:
simple (clustered victims) and complex (wildfire, half the victims trapped, six more appearing at time step 25).

  --range small    8, 16, 32, 64, 128 drones; the three smaller models run every design (Fig. 3e; seeds 0-2)
  --range large    128, 256, 512, 1,024 drones; Gemini 4 Argon's coordinator against response-threshold drones and
                   NatureSwarm with neighbour sharing (reports fade after 10 time steps) run by Gemini 2.5 Flash-Lite (Fig. 2f)

Designs of the small range: coordinator, its matched control (district options and a decision at every time step),
response-threshold drones, NatureSwarm with network-wide or neighbour sharing, bee, solitary and the two-level coordinator.
Give --assign to run a design with another model than the rest, as the large range does:

    natureswarm experiment rescue-scaling --smoke
    natureswarm experiment rescue-scaling --models gemini-2.5-flash-lite --sizes 8,16,32 --seeds 0 --max-spend 3
    natureswarm experiment rescue-scaling --range large --sizes 128 --seeds 0 \\
        --assign coordinator=or/google/gemini-4-argon --models gemini-2.5-flash-lite --max-spend 20

In the paper the frontier model's replies could use up to 32,768 output tokens (--frontier-budget) and its drones,
like those of other reasoning models, 2,000 (--max-output-tokens 2000).
"""
from __future__ import annotations

from .. import designs
from ..api import run_rescue
from ..engine import FRONTIER_REPLY_BUDGET
from . import common as C

NAME = "rescue-scaling"
CFG = C.config(NAME)                                       # configs/rescue-scaling.json
SMALL, LARGE, SMOKE = CFG["ranges"]["small"], CFG["ranges"]["large"], CFG["smoke"]


def jobs(args) -> list:
    grid = SMOKE if args.smoke else (LARGE if args.range == "large" else SMALL)
    sizes = C.ints_arg(args.sizes) if args.sizes else grid["sizes"]
    worlds = C.strs_arg(args.worlds) if args.worlds else grid.get("worlds", CFG["worlds"])
    ds = C.strs_arg(args.designs) if args.designs else grid["designs"]
    assign = dict(x.split("=", 1) for x in C.strs_arg(args.assign))
    default_models = (LARGE if args.range == "large" else SMALL)["models"]
    if not args.assign and not args.smoke and not args.models:
        assign = dict(grid.get("assign") or {})             # 128 to 1,024 drones: Gemini 4 Argon is the coordinator
    out = []
    for d in ds:
        d = designs.resolve(d)
        models = [assign[d]] if d in assign else C.models_of(args, default_models)
        for m in models:
            out += [{"model": m, "cell": f"{w}-{n}", "design": d, "seed": s, "world": w, "n_drones": n}
                    for w in worlds for n in sizes for s in C.seeds_of(args, CFG["seeds"], SMOKE["seeds"])]
    return sorted(out, key=lambda j: -j["n_drones"])        # largest teams first


def main(argv=None) -> int:
    ap = C.parser(NAME, __doc__)
    ap.add_argument("--range", default="small", choices=["small", "large"])
    ap.add_argument("--sizes", default="", help="team sizes, e.g. 8,16,32 (default: the range's)")
    ap.add_argument("--worlds", default="", help="simple, complex or both (default: both)")
    ap.add_argument("--designs", default="", help="comma-separated designs (default: the range's)")
    ap.add_argument("--assign", default="", help="design=model pairs that override --models for a design")
    ap.add_argument("--frontier-budget", action="store_true",
                    help=f"give Gemini 4 Argon's calls {FRONTIER_REPLY_BUDGET} output tokens, as in the frontier-span study")
    args = ap.parse_args(argv)
    out = C.out_dir(args, NAME)

    def one(job, client):
        kw = C.engine_kw(args)
        if args.frontier_budget and "argon" in job["model"]:
            kw["max_output_tokens"] = FRONTIER_REPLY_BUDGET
        return run_rescue(job["design"], job["model"], job["seed"], world=job["world"], n_drones=job["n_drones"],
                          client=client, **kw)
    recs = C.run(jobs(args), one, args, out, NAME)
    for r in recs:
        r["size"] = f"{r['n_drones']:5d} drones"
    C.summary(recs, out, rows=("world", "size"), title="Victims rescued (%), mean over models and seeds")
    C.policy_note(recs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
