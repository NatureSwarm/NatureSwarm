"""(g) Why a coordinator falls behind: prompt padding and stronger central designs (paper Fig. 4b, 4c).

  --part padding  (Fig. 4b) Is the limit in reading? The 8-drone coordinator keeps its drones, options and orders,
                  and its prompt is padded to the length the same model's coordinator reads with 32, 64 or 128 drones:
                  with reports of other teams ("foreign") or with unrelated text ("neutral", the opening chapters of
                  Pride and Prejudice). Target lengths per model are in natureswarm/data/read_padding/targets.json
                  (measured on the paper's episodes); a model that is not listed there uses Gemini 2.5 Flash-Lite's.
                  Foreign reports are taken from the coordinator prompts of 128-drone episodes of the same model
                  (--foreign-sources 6 as in the paper; they are run first, or replayed from the call cache if
                  "rescue-scaling" ran them).
  --part planner  (Fig. 4c) Do stronger central designs remove the limit? The raw-report coordinator, the
                  state-table coordinator, the per-district coordinator, the coordinator with the planner tool, the
                  two-level coordinator, the greedy planner (no model) and response-threshold drones, 8 to 128 drones.

    natureswarm experiment padding-planner --smoke
    natureswarm experiment padding-planner --part padding --models gemini-2.5-flash-lite --levels 32 --seeds 0
    natureswarm experiment padding-planner --part planner --models gemini-2.5-flash-lite --sizes 8,32 --seeds 0
"""
from __future__ import annotations

import json
import time

from .. import designs
from ..api import _record, run_rescue
from ..engine import is_offline, make_engine
from ..rescueenv import read_padding as RP
from ..rescueenv import span as RS
from . import common as C

NAME = "padding-planner"
CFG = C.config(NAME)                                       # configs/padding-planner.json
PLANNER_DESIGNS, SIZES, SMOKE = CFG["planner"]["designs"], CFG["planner"]["sizes"], CFG["smoke"]
DEFAULT_TARGET_MODEL = CFG["padding"]["target_model"]
_TARGETS, _SNAPS, _TEXT = {}, {}, {}


def targets() -> dict:
    if not _TARGETS:
        _TARGETS.update(json.loads((RP.INPUTS / "targets.json").read_text()))
    return _TARGETS


def target_chars(model: str, world: str, kind: str, level: int) -> int:
    chars = targets()["chars"]
    m = model if model in chars and str(level) in chars[model][world][kind] else DEFAULT_TARGET_MODEL
    return int(chars[m][world][kind][str(level)])


def background() -> str:
    if "t" not in _TEXT:
        _TEXT["t"] = RP.BACKGROUND.read_text(encoding="utf-8")
    return _TEXT["t"]


def other(world: str) -> str:
    return "complex" if world == "simple" else "simple"


def sources(world: str, seed: int, k: int = 6) -> list:
    """The 128-drone episodes whose reports pad (world, seed), in the paper's order: the same world and seed first,
    then the other seeds of that world, then the other world."""
    out = [(world, seed), (world, (seed + 1) % 3), (world, (seed + 2) % 3),
           (other(world), seed), (other(world), (seed + 1) % 3), (other(world), (seed + 2) % 3)]
    return out[:k]


def snapshot_series(model: str, world: str, seed: int, client, kw: dict) -> dict:
    """{time step: report lines} of the coordinator prompts of one 128-drone episode (run or replayed from the cache)."""
    key = (model, world, seed)
    if key not in _SNAPS:
        eng = make_engine(model, seed, "rescueenv", client=client, **kw)
        prompts, orig = {}, eng.run

        def run(decs):
            for d in decs:
                if d.agent == -1:
                    prompts[d.tick] = d.prompt
            return orig(decs)
        eng.run = run
        RS.make(world, 128, "hierarchy", eng, seed).run()
        _SNAPS[key] = {str(t): RP.parse_prompt(p) for t, p in sorted(prompts.items())}
    return _SNAPS[key]


def padder(job, client, kw, n_sources: int):
    kind, level = job["kind"], job["level"]
    if kind == "none":
        return None
    chars = job.get("chars") or target_chars(job["model"], job["world"], kind, level)
    if kind == "neutral":
        return RP.Padder("neutral", level, chars, text=background())
    worlds = [snapshot_series(job["model"], w, s, client, kw) for w, s in sources(job["world"], job["seed"] % 3, n_sources)]
    return RP.Padder("foreign", level, chars, worlds=worlds)


def run_padding(job, client, kw, n_sources: int) -> dict:
    t0 = time.time()
    pad = padder(job, client, kw, n_sources)
    eng = make_engine(job["model"], job["seed"], "rescueenv", client=client, **kw)
    res = RP.make(job["world"], eng, job["seed"], pad).run()
    res.pop("trace", None)
    rec = _record("rescueenv", {"world": job["world"], "n_drones": 8, "padding": job["kind"], "level": job["level"]},
                  "coordinator", job["model"], job["seed"], res, eng, t0)
    rec["design"] = job["design"]
    return rec


def jobs(args) -> list:
    out = []
    models = C.models_of(args, CFG["models"])
    worlds = SMOKE["worlds"] if args.smoke else CFG["worlds"]
    seeds = C.seeds_of(args, CFG["seeds"], SMOKE["seeds"])
    if args.part in ("all", "padding"):
        levels = C.ints_arg(args.levels) if args.levels else (SMOKE["levels"] if args.smoke else CFG["padding"]["levels"])
        kinds = C.strs_arg(args.kinds)
        for m in models:
            for w in worlds:
                for s in seeds:
                    out.append({"part": "padding", "model": m, "cell": f"pad-{w}", "design": "coordinator-unpadded",
                                "seed": s, "world": w, "kind": "none", "level": 8})
                    out += [{"part": "padding", "model": m, "cell": f"pad-{w}", "design": f"coordinator-{k}-{lv}",
                             "seed": s, "world": w, "kind": k, "level": lv, "chars": args.chars or None}
                            for k in kinds for lv in levels]
    if args.part in ("all", "planner"):
        sizes = C.ints_arg(args.sizes) if args.sizes else (SMOKE["sizes"] if args.smoke else SIZES)
        ds = [designs.resolve(d) for d in (C.strs_arg(args.designs) if args.designs else PLANNER_DESIGNS)]
        for d in ds:
            for m in (["planner"] if d == "greedy-planner" else models):
                out += [{"part": "planner", "model": m, "cell": f"{w}-{n}", "design": d, "seed": s, "world": w, "n_drones": n}
                        for w in worlds for n in sizes for s in seeds]
    return out


def main(argv=None) -> int:
    ap = C.parser(NAME, __doc__)
    ap.add_argument("--part", default="all", choices=["all", "padding", "planner"])
    ap.add_argument("--kinds", default=",".join(CFG["padding"]["kinds"]), help="padding kinds")
    ap.add_argument("--levels", default="", help="padding levels: the team sizes whose prompt length is matched (32,64,128)")
    ap.add_argument("--chars", type=int, default=0, help="padding length in characters (default: the model's target)")
    ap.add_argument("--foreign-sources", type=int, default=0, help="128-drone episodes that supply foreign reports (paper: 6)")
    ap.add_argument("--sizes", default="", help="planner part: team sizes (default 8,16,32,64,128)")
    ap.add_argument("--designs", default="", help="planner part: comma-separated designs")
    args = ap.parse_args(argv)
    out = C.out_dir(args, NAME)
    kw = C.engine_kw(args)
    n_sources = args.foreign_sources or (1 if args.smoke else 6)

    def one(job, client):
        if job["part"] == "padding":
            return run_padding(job, client, kw, n_sources)
        return run_rescue(job["design"], job["model"], job["seed"], world=job["world"], n_drones=job["n_drones"],
                          client=client, **kw)
    recs = C.run(jobs(args), one, args, out, NAME)
    pad = [r for r in recs if r.get("part") == "padding"]
    plan = [r for r in recs if r.get("part") == "planner"]
    if pad:
        C.summary(pad, out / "padding", rows=("model", "cell"), title="Padded 8-drone coordinator: victims rescued (%)")
    if plan:
        for r in plan:
            r["size"] = f"{r['n_drones']:4d} drones"
        C.summary(plan, out / "planner", rows=("world", "size"), title="Central designs: victims rescued (%), mean over models and seeds")
    C.policy_note([r for r in recs if is_offline(r["model"])])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
