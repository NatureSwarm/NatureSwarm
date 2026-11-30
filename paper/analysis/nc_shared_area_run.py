#!/usr/bin/env python3
"""Teams that grow in one shared area (registered in registrations/prereg_shared_area.md).

The standard RescueEnv world (one 35 x 35 area, one base) with N = 8, 16 or 32 drones, all starting at the base, and
the standard victim site groups multiplied by N / 8. Everything else is the span study's: its engine settings, its
mission classes for one district (rescueenv/span.py classes(1), with the number of drones per district set to N), the
base network reaching every drone and the coordinators' reply budget. With N = 8 the episode is the span study's
8-drone episode.

usage: python3 scripts/nc_shared_area_run.py [--workers 4] [--models ...] [--worlds ...] [--sizes ...] [--designs ...]
       python3 scripts/nc_shared_area_run.py --job MODEL WORLD N DESIGN SEED     (one episode; used by the pool)
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import dataclasses
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
OUT = ROOT / "experiments/nc/shared_area"
MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
WORLDS = ["simple", "complex"]
SIZES = [8, 16, 32, 64]
DESIGNS = ["hierarchy", "threshold2-v2", "mosaic-11101-con-f0"]
SEEDS = [0, 1, 2]


def path(m, w, n, d, s) -> Path:
    return OUT / m / f"{w}-{n}" / d / f"s{s}.json"


def shared_config(world: str, n: int):
    """the span study's config for one district of n drones, with the victim site groups multiplied by n / 8"""
    from natureswarm.rescueenv import span as RS
    from natureswarm.rescueenv import world as W
    RS.PER_DISTRICT = n                          # one district holds the whole team (read by span_config and classes)
    if n >= 64:                                  # amendment A1: 72 sites fit only at least 3 cells apart
        W.SITE_SPACING = 3
    base = RS.span_config(world, n)
    k = n // 8
    cfg = dataclasses.replace(base, name=f"shared-{world}-{n}", clusters=tuple(base.clusters) * k,
                              singles=base.singles * k, late_group=base.late_group * k if base.late_group else 0)
    assert cfg.districts == 1 and cfg.n_drones == n
    return cfg


def one(m, w, n, d, s):
    p = path(m, w, n, d, s)
    if p.exists():
        return
    import nc_span_run as SR
    from natureswarm.llm import LLMClient
    from natureswarm.rescueenv import span as RS
    cfg = shared_config(w, n)
    st = SR.engine_settings("rescue", m)
    eng = SR.SpanEngine(LLMClient(max_concurrency=32), m, temperature=0.7, base_seed=s, **st)
    t0 = time.time()
    if d.startswith("mosaic"):
        import nc_info_load_run as NC
        from natureswarm.rescueenv import evo_regimes as E
        from natureswarm.rescueenv.orgs import RescueOrg
        assert E.key(NC.genome("contact")) == d
        mission = E.span_classes(cfg.districts).Mosaic(cfg, RescueOrg(d, "roost"), eng, s, NC.mosaic_spec("contact"))
    else:
        mission = RS.make_cfg(cfg, d, eng, s)
    assert len(mission.drones) == n and all(tuple(x.pos) == tuple(mission.geo.bases[0]) for x in mission.drones)
    res = mission.run()
    rec = {"study": "shared_area", "world": w, "n": n, "design": d, "model": m, "seed": s,
           "victims": len(mission.victims), "sites": len(mission.sites), "result": res, "llm": eng.stats(),
           "engine": st, "calls": eng.rec.rows,
           "api": {"cost_usd": round(eng.rec.api_cost, 6), "calls": eng.rec.api_calls, "cached": eng.rec.cached},
           "wall_s": round(time.time() - t0, 1)}
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(p)
    print(f"{m} {w}-{n} {d} s{s}: rescued {res['score']:.3f}, API US${rec['api']['cost_usd']:.4f}, "
          f"{rec['wall_s']} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", nargs=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--worlds", nargs="*", default=WORLDS)
    ap.add_argument("--sizes", nargs="*", type=int, default=SIZES)
    ap.add_argument("--designs", nargs="*", default=DESIGNS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    a = ap.parse_args()
    if a.job:
        m, w, n, d, s = a.job
        one(m, w, int(n), d, int(s))
        return
    jobs = [(m, w, n, d, s) for m in a.models for w in a.worlds for n in sorted(a.sizes, reverse=True)
            for d in a.designs for s in a.seeds if not path(m, w, n, d, s).exists()]
    print(f"{len(jobs)} episodes to run", flush=True)

    def run(j):          # one process per episode: the number of drones per district is a module-level setting
        r = subprocess.run([sys.executable, __file__, "--job", *map(str, j)], capture_output=True, text=True,
                           env=dict(os.environ))
        sys.stdout.write(r.stdout)
        if r.returncode:
            sys.stdout.write(f"FAILED {j}: {r.stderr[-600:]}\n")
        sys.stdout.flush()
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, jobs))


if __name__ == "__main__":
    main()
