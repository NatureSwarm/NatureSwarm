"""(d) RescueEnv in simulated time (paper Fig. 6c, 6d).

Under the realistic constraints a model call occupies simulated time (an overhead plus prompt tokens over a prefill
rate plus output tokens over a decode rate; time steps of 10 s), a coordinator makes one call at a time while idle
drones wait for its orders, and messages travel over a mesh radio (one hop per time step, at most four messages per
node and time step, a reception lost with probability 0.1).

  --study crossing  (Fig. 6d) one area with one base and 16 to 256 drones; the coordinator and the two-level
                    coordinator run by Gemini 4 Argon against response-threshold drones and neighbour-only
                    NatureSwarm (reports fade after 10 time steps) run by Gemini 2.5 Flash-Lite, under the
                    constraints ("realistic") and as a turn-based control ("ideal"); seeds 0-3
  --study links     (Fig. 6c) slow, lossy links with 32 and 64 drones: the designs of the realistic-constraint study
                    with the two Gemini Flash-Lite models; seeds 0-2

Call speeds are the registered ones: Gemini 2.5 Flash-Lite 0.47 s per call plus prompt tokens at 18,300 and output
tokens at 324 per second; Gemini 4 Argon 2.78 s plus 18,300 and 86 per second (natureswarm/engine.py). The table also
gives the share of drone time steps spent waiting for a decision or for orders.

    natureswarm experiment realtime --smoke
    natureswarm experiment realtime --sizes 16,32 --seeds 0 --assign coordinator=gemini-4-argon \\
        --models gemini-2.5-flash-lite --designs coordinator,response-threshold --max-spend 10
"""
from __future__ import annotations

from .. import designs
from ..api import _record, run_rescue_realtime
from ..engine import FRONTIER_REPLY_BUDGET, make_engine, realtime_constraints
from . import common as C

NAME = "realtime"
CFG = C.config(NAME)                                       # configs/realtime.json
CROSSING, LINKS, SMOKE = CFG["studies"]["crossing"], CFG["studies"]["links"], CFG["smoke"]
CROSSING_DESIGNS, LINK_DESIGNS, LINK_MISSIONS = CROSSING["designs"], LINKS["designs"], LINKS["missions"]
CENTRAL = tuple(CROSSING["assign"])                        # the designs run by Gemini 4 Argon in the paper's study


def jobs(args) -> list:
    conds = C.strs_arg(args.conditions)
    assign = dict(x.split("=", 1) for x in C.strs_arg(args.assign))
    out = []
    if args.study == "crossing":
        sizes = C.ints_arg(args.sizes) if args.sizes else (SMOKE["crossing"]["sizes"] if args.smoke else CROSSING["sizes"])
        worlds = C.strs_arg(args.worlds) if args.worlds else (SMOKE["crossing"]["worlds"] if args.smoke else CROSSING["worlds"])
        ds = C.strs_arg(args.designs) if args.designs else CROSSING_DESIGNS
        cells = [(f"rt-{w}-{n}", {"world": w, "n_drones": n}) for w in worlds for n in sizes]
        seeds_default = CROSSING["seeds"]
        if not args.smoke and not args.models and not args.assign:
            assign = dict(CROSSING["assign"])
        default_models = CROSSING["models"]
    else:
        ds = C.strs_arg(args.designs) if args.designs else LINK_DESIGNS
        missions = C.strs_arg(args.missions) if args.missions else (SMOKE["links"]["missions"] if args.smoke else LINK_MISSIONS)
        cells = [(m, {"mission": m}) for m in missions]
        seeds_default = LINKS["seeds"]
        default_models = LINKS["models"]
    for d in ds:
        d = designs.resolve(d)
        for m in ([assign[d]] if d in assign else C.models_of(args, default_models)):
            out += [{"model": m, "cell": f"{cell}-{c}", "design": d, "seed": s, "condition": c, **kw}
                    for cell, kw in cells for c in conds for s in C.seeds_of(args, seeds_default, SMOKE["seeds"])]
    return out


def run_links(job, client, **kw) -> dict:
    import time
    t0 = time.time()
    c = realtime_constraints(job["model"], job["condition"])
    eng = make_engine(job["model"], job["seed"], "rescueenv", client=client, constraints=c, **kw)
    res = designs.make_rescue_links(job["design"], eng, job["seed"], job["mission"], c).run()
    res.pop("trace", None)
    return _record("rescueenv", {"mission": job["mission"], "condition": job["condition"]}, job["design"], job["model"],
                   job["seed"], res, eng, t0)


def main(argv=None) -> int:
    ap = C.parser(NAME, __doc__)
    ap.add_argument("--study", default="crossing", choices=["crossing", "links"])
    ap.add_argument("--sizes", default="", help="crossing: team sizes among 16,32,64,128,256")
    ap.add_argument("--worlds", default="", help="crossing: clustered, wildfire or both")
    ap.add_argument("--missions", default="", help="links: missions (default rt-clustered-32,rt-clustered-64,rt-wildfire-32,rt-wildfire-64)")
    ap.add_argument("--designs", default="", help="comma-separated designs (default: the study's)")
    ap.add_argument("--conditions", default=",".join(CFG["conditions"]), help="realistic (call time and mesh radio), ideal (turn-based control), latency")
    ap.add_argument("--assign", default="", help="design=model pairs that override --models for a design")
    args = ap.parse_args(argv)
    out = C.out_dir(args, NAME + ("" if args.study == "crossing" else "-links"))

    def one(job, client):
        kw = C.engine_kw(args)
        if "argon" in job["model"] and not args.max_output_tokens:
            kw["max_output_tokens"] = FRONTIER_REPLY_BUDGET
        if args.study == "links":
            rec = run_links(job, client, **kw)
        else:
            rec = run_rescue_realtime(job["design"], job["model"], job["seed"], world=job["world"],
                                      n_drones=job["n_drones"], condition=job["condition"], client=client, **kw)
        rec["wait_share"] = (rec["result"].get("realtime") or {}).get("wait_share")
        return rec
    recs = C.run(jobs(args), one, args, out, NAME)
    C.summary(recs, out, rows=("cell",), title="Victims rescued (%)", extra=("wait_share",))
    waits = [r for r in recs if r.get("wait_share") is not None]
    if waits:
        C.summary(waits, out / "waiting", rows=("cell",), value="wait_share",
                  title="Share of drone time steps spent waiting (%)")
    C.policy_note(recs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
