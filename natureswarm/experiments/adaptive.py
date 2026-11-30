"""(e) NatureSwarm with a coordinator (earlier setting): from the coordinator to NatureSwarm when the coordinator is overloaded or fails
(paper Supplementary Note 16).

NatureSwarm with a coordinator (an earlier setting) starts under the coordinator. The base hands the whole team over when 9 or more idle drones
await its orders at one time step or when half the orders of its last call cannot be read; a drone that hears nothing
from its base for 6 time steps switches alone. A team of more than 8 drones then relays records between radio
neighbours only and lets reports fade after 10 time steps; a team of 8 relays through the whole radio network.

  district worlds   simple and complex, 8 to 128 drones, new seeds 600-602 (Supplementary Note 16)
  missions          rescue-clustered, rescue-misinfo, rescue-basefail, rescue-blackout with 8 drones, seeds 600-605
                    (Supplementary Note 16)

Designs: the coordinator, NatureSwarm with a coordinator (an earlier setting), NatureSwarm with network-wide sharing,
NatureSwarm with neighbour sharing and fading, and
response-threshold drones. Models: Gemini 2.5 Flash-Lite, and Gemini 3.1 Flash-Lite as the replication. The table
also gives the share of drones that switched.

    natureswarm experiment adaptive --smoke
    natureswarm experiment adaptive --models gemini-2.5-flash-lite --part missions --max-spend 3
"""
from __future__ import annotations

from .. import designs
from ..api import run_rescue
from . import common as C

NAME = "adaptive"
CFG = C.config(NAME)                                       # configs/adaptive.json
DESIGNS, MODELS, SMOKE = CFG["designs"], CFG["models"], CFG["smoke"]
SIZES, SPAN_SEEDS = CFG["districts"]["sizes"], CFG["districts"]["seeds"]
MISSIONS, MISSION_SEEDS = CFG["missions"]["missions"], CFG["missions"]["seeds"]


def jobs(args) -> list:
    ds = [designs.resolve(d) for d in (C.strs_arg(args.designs) if args.designs else DESIGNS)]
    sizes = C.ints_arg(args.sizes) if args.sizes else (SMOKE["sizes"] if args.smoke else SIZES)
    worlds = SMOKE["worlds"] if args.smoke else CFG["districts"]["worlds"]
    missions = SMOKE["missions"] if args.smoke else MISSIONS
    out = []
    for m in C.models_of(args, MODELS):
        if args.part in ("all", "districts"):
            out += [{"model": m, "cell": f"{w}-{n}", "design": d, "seed": s, "world": w, "n_drones": n}
                    for w in worlds for n in sizes for d in ds for s in C.seeds_of(args, SPAN_SEEDS, SMOKE["seeds"])]
        if args.part in ("all", "missions"):
            out += [{"model": m, "cell": mi, "design": d, "seed": s, "mission": mi}
                    for mi in missions for d in ds for s in C.seeds_of(args, MISSION_SEEDS, SMOKE["seeds"])]
    return out


def switched_share(result: dict, n_drones: int):
    """Share of the drones that left the coordinator (None for designs that do not switch)."""
    rt = result.get("router") or {}
    if "per_drone" not in rt:
        return None
    return len(rt.get("per_drone") or {}) / float(n_drones)


def main(argv=None) -> int:
    ap = C.parser(NAME, __doc__)
    ap.add_argument("--part", default="all", choices=["all", "districts", "missions"])
    ap.add_argument("--sizes", default="", help="team sizes of the district worlds (default 8,16,32,64,128)")
    ap.add_argument("--designs", default="", help="comma-separated designs")
    args = ap.parse_args(argv)
    out = C.out_dir(args, NAME)
    kw = C.engine_kw(args)

    def one(job, client):
        if "mission" in job:
            rec = run_rescue(job["design"], job["model"], job["seed"], mission=job["mission"], client=client, **kw)
        else:
            rec = run_rescue(job["design"], job["model"], job["seed"], world=job["world"], n_drones=job["n_drones"],
                             client=client, **kw)
        rec["switched"] = switched_share(rec["result"], rec["n_drones"])
        return rec
    recs = C.run(jobs(args), one, args, out, NAME)
    table = C.summary(recs, out, rows=("model", "cell"), title="Victims rescued (%)")
    by = {}
    for t in table:
        by.setdefault((t["model"], t["cell"]), {})[t["design"]] = t["score"]
    sw = {}
    for r in recs:
        if r.get("switched") is not None:
            sw.setdefault((r["model"], r["cell"]), []).append(r["switched"])
    print("\nNatureSwarm with a coordinator (earlier setting) minus the coordinator (percentage points) and share of drones switched:")
    for key, v in sorted(by.items()):
        if "coordinator" in v and "natureswarm-adaptive" in v:
            s = sw.get(key)
            print(f"  {C.MODEL_LABEL.get(key[0], key[0]):24s} {key[1]:18s} "
                  f"{100 * (v['natureswarm-adaptive'] - v['coordinator']):+6.1f}   switched "
                  f"{'-' if not s else format(100 * C.mean(s), '.0f') + '%'}")
    C.policy_note(recs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
