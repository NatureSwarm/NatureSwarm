"""(i) Text task: does the limit need a map? (paper Supplementary Note 6)

Agents on a ring (4 to 64) each work on one theft case with four suspects. Six short documents settle a case; they
are split in pairs among the case's agent and its two neighbours, and from 8 agents on a quarter of the cases have one
pair almost half the ring away. Five designs set which documents each call reads and who answers:

  coordinator          one call reads every agent's documents and answers every case
  shared-board         every agent reads every agent's documents and answers its own case
  neighbour-exchange   documents pass two steps along the ring, then each agent answers its own case
  evidence-threshold   an agent answers when its reliable evidence settles the case, and otherwise reads one and then
                       two steps farther (at most three calls)
  solitary             each agent reads only its own documents

A task instance holds 64 cases at every team size (64 / N teams of N agents). The paper ran six instances with the
three smaller models, and Gemini 4 Argon's coordinator with 4 and 64 agents. --clean runs the replication without the
two cues found in the first generator and adds the coordinator called once per case (per-case-coordinator).

The model-free run uses the task's own solver on the documents each call reads, so it shows what each design could
score if every call read perfectly: the solitary design then scores what its own documents allow.

    natureswarm experiment text-task --smoke
    natureswarm experiment text-task --models gemini-2.5-flash-lite --sizes 4,16 --instances 0 --max-spend 2
"""
from __future__ import annotations

from .. import designs
from ..api import run_text
from ..textenv import cases as TC
from . import common as C

NAME = "text-task"
CFG = C.config(NAME)                                       # configs/text-task.json
DESIGNS, SMOKE = CFG["designs"], CFG["smoke"]


def jobs(args) -> list:
    ds = C.strs_arg(args.designs) if args.designs else DESIGNS + (CFG["clean_extra_designs"] if args.clean else [])
    ds = [designs.resolve(d) for d in ds]
    sizes = C.ints_arg(args.sizes) if args.sizes else (SMOKE["sizes"] if args.smoke else CFG["sizes"])
    insts = C.ints_arg(args.instances) if args.instances else (SMOKE["instances"] if args.smoke else CFG["instances"])
    out = []
    for m in C.models_of(args, CFG["models"]):
        for n in sizes:
            for i in insts:
                teams = TC.teams_for(n, i)[:SMOKE["teams_per_instance"]] if args.smoke else TC.teams_for(n, i)
                out += [{"model": m, "cell": f"n{n:02d}", "design": d, "seed": f"i{i}_t{t}", "n_agents": n,
                         "instance": i, "team": t} for d in ds for t in teams]
    return out


def main(argv=None) -> int:
    ap = C.parser(NAME, __doc__)
    ap.add_argument("--sizes", default="", help="team sizes among 4,8,16,32,64")
    ap.add_argument("--instances", default="", help="task instances 0-5 (comma-separated)")
    ap.add_argument("--designs", default="", help="comma-separated designs")
    ap.add_argument("--clean", action="store_true", help="the replication without generator cues")
    args = ap.parse_args(argv)
    out = C.out_dir(args, NAME + ("-clean" if args.clean else ""))

    def one(job, client):
        rec = run_text(job["design"], job["n_agents"], job["instance"], job["team"], job["model"], client=client,
                       clean=args.clean)
        rec["seed"] = job["seed"]
        return rec
    recs = C.run(jobs(args), one, args, out, NAME)
    C.summary(recs, out, rows=("model", "cell"), title="Cases answered correctly (%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
