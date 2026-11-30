#!/usr/bin/env python3
"""P-cadence: a coordinator with the drones' district menus and a one-tick cadence (pre-registered in
registrations/prereg_p-cadence.md).

centre-local1 (rescueenv/centre_cadence.py), run by the three inexpensive models in the span worlds (simple and complex,
8, 16, 32, 64 and 128 drones, the base station network reaching every drone; seeds 0-2): 90 episodes. Comparators are
the stored span-study episodes of the same cells (experiments/nc/span), so nothing else is run.

This runner reuses scripts/nc_batched_centre_run.py (its ledger, live spend guard, reserves, retries, registration check,
single-runner lock, cache-only replay client and log compression) and scripts/nc_span_run.py (episode(), SpanEngine,
engine settings) unchanged: configure() points their module constants at this study. Importing this module changes
nothing.

Spend ledger: experiments/nc/v30/P-cadence/spend.jsonl. Hard cap US$6 of live API spend (the approved cap); no episode
starts once the ledger plus the reserves in flight would exceed US$5.70, and no call starts once the ledger plus the
spend in flight exceeds US$5.85.

  python3 scripts/nc_v30_p_cadence_run.py dry        # rule-based dry run (random orders; no call), seed 0
  python3 scripts/nc_v30_p_cadence_run.py replay     # stored 8-drone coordinator episodes through the new class with
                                                     # coord_every = 2, from the call cache only (no call can be made)
  python3 scripts/nc_v30_p_cadence_run.py project    # list-price projection from the stored coordinator and the dry run
  python3 scripts/nc_v30_p_cadence_run.py run --parallel 6 --concurrency 12
  python3 scripts/nc_v30_p_cadence_run.py status
  python3 scripts/nc_v30_p_cadence_run.py gzip-logs
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_batched_centre_run as CBR  # noqa: E402
import nc_span_run as SR  # noqa: E402
from natureswarm.rescueenv import centre_cadence as CC  # noqa: E402
from natureswarm.rescueenv import span as RS  # noqa: E402

OUT = ROOT / "experiments/nc/v30/P-cadence"
SPAN_OUT = OUT / "span"
PREREG = ROOT / "paper_nc/notes/prereg_p-cadence.md"
DESIGN = CC.DESIGN
SIZES = [8, 16, 32, 64, 128]
HARD_CAP = 6.0
CEILING = 5.70
GUARD_MARGIN = 0.15
# US$ held per episode in flight: about 2.5 x the stored coordinator's largest episode cost of the size (any model)
RESERVE = {8: 0.03, 16: 0.05, 32: 0.08, 64: 0.15, 128: 0.30}
MIN_FREE = 200e6                         # bytes free on / below which no episode starts (disk is small here)


class CadenceWorlds(CBR.BatchedWorlds):
    """Stands in for rescueenv.span inside scripts/nc_span_run.py episode(): centre-local1 from
    rescueenv/centre_cadence.py; every other design and name is rescueenv.span's."""

    @staticmethod
    def make(world, n, design, engine, seed, base_reach=True, coord_floor=2000):
        if design == DESIGN:
            if not base_reach or coord_floor != 2000:
                raise ValueError("centre-local1 runs only in the span study's configuration")
            return CC.make(world, n, engine, seed)
        return RS.make(world, n, design, engine, seed, base_reach, coord_floor)


def configure():
    """Point the batched-centre runner's constants and the span runner at this study."""
    CBR.OUT, CBR.SPAN_OUT = OUT, SPAN_OUT
    CBR.LEDGER, CBR.DRY, CBR.PROJ = OUT / "spend.jsonl", OUT / "dry_run.json", OUT / "projection.json"
    CBR.REPLAY, CBR.LOCK, CBR.PREREG = OUT / "replay.json", OUT / "runner.lock", PREREG
    CBR.HARD_CAP, CBR.CEILING, CBR.GUARD_MARGIN, CBR.MIN_FREE = HARD_CAP, CEILING, GUARD_MARGIN, MIN_FREE
    CBR.RESERVE, CBR.DESIGN, CBR.SIZES = RESERVE, DESIGN, SIZES
    CBR.BatchedWorlds = CadenceWorlds
    SR.OUT = SPAN_OUT
    SR.RS = CadenceWorlds()


def jobs(models=None, worlds=None, sizes=None, seeds=None) -> list:
    return [("rescue", w, n, DESIGN, m, s) for m in (models or CBR.CHEAP) for w in (worlds or CBR.WORLDS)
            for n in (sizes or SIZES) for s in (seeds if seeds is not None else CBR.SEEDS)]


def dry() -> dict:
    res = json.loads(CBR.DRY.read_text()) if CBR.DRY.exists() else {}
    for w in CBR.WORLDS:
        for n in SIZES:
            for d in ("hierarchy", DESIGN):
                k = f"rescue|{w}|{n}|{d}"
                if k in res:
                    continue
                rows = []
                rec = SR.episode(("rescue", w, n, d, "dry", 0), None, policy=SR.dry_policy(rows))
                sp = rec["result"]["span"]
                res[k] = {"calls": len(rows), "chars": sum(r[1] for r in rows), "orders": sum(r[2] for r in rows),
                          "ticks": len({c[0] for c in sp["calls"]}),
                          "cross": sum(1 for a in sp["assign"] if a[-1] >= 0 and a[-2] != a[-1]),
                          "assign": len(sp["assign"])}
                print(k, res[k], flush=True)
                CBR.DRY.parent.mkdir(parents=True, exist_ok=True)
                CBR.DRY.write_text(json.dumps(res, indent=1))
    return res


def replay() -> dict:
    """The stored 8-drone coordinator episodes through centre-local1 with coord_every = 2, from the call cache only: with
    one district its prompt is the standard prompt, so every episode must be reproduced exactly with no call made."""
    rows = []
    for m in CBR.CHEAP:
        for w in CBR.WORLDS:
            for s in CBR.SEEDS:
                rec = CBR.stored(w, 8, s, m)
                eng = SR.SpanEngine(CBR.cache_client(), m, temperature=0.7, base_seed=s,
                                    **SR.engine_settings("rescue", m))
                try:
                    res = CC.make(w, 8, eng, s, coord_every=2).run()
                except LookupError as e:
                    rows.append({"model": m, "world": w, "seed": s, "ok": False, "error": str(e)})
                    continue
                new = json.loads(json.dumps(res, default=str))
                sp = dict(new["span"])
                sp.pop("local"), sp.pop("local_cols")
                out = {k: new.get(k) == rec["result"].get(k) for k in ("score", "auc", "curve", "counts", "choices",
                                                                        "tasks")}
                out["span"] = sp == rec["result"]["span"]
                out["calls"] = [c[:6] for c in eng.rec.rows] == [c[:6] for c in rec["calls"]]
                out["ok"] = all(out.values())
                rows.append({"model": m, "world": w, "seed": s, **out, "api_calls": eng.rec.api_calls})
                print(f"replay {m} {w}-8 s{s}: ok={out['ok']} api_calls={eng.rec.api_calls}", flush=True)
    out = {"episodes": rows, "all_ok": all(r["ok"] for r in rows),
           "api_calls": sum(r.get("api_calls", 0) for r in rows)}
    CBR.REPLAY.parent.mkdir(parents=True, exist_ok=True)
    CBR.REPLAY.write_text(json.dumps(out, indent=1))
    return out


def projection() -> dict:
    """List price per cell: the stored coordinator episode's list price times the dry run's ratio of prompt characters
    (new / stored, same world and size; calls included in it); 'high' = 1.5 x that."""
    D = json.loads(CBR.DRY.read_text())
    out, tot = {}, 0.0
    for w in CBR.WORLDS:
        for n in SIZES:
            r = D[f"rescue|{w}|{n}|{DESIGN}"]["chars"] / D[f"rescue|{w}|{n}|hierarchy"]["chars"]
            rc = D[f"rescue|{w}|{n}|{DESIGN}"]["calls"] / D[f"rescue|{w}|{n}|hierarchy"]["calls"]
            for m in CBR.CHEAP:
                for s in CBR.SEEDS:
                    rec = CBR.stored(w, n, s, m)
                    C = rec["calls"]
                    base = CBR.list_cost(m, sum(c[3] for c in C), sum(c[4] for c in C))
                    est = base * max(r, rc)
                    out[f"{w}|{n}|{m}|{s}"] = {"stored": base, "ratio_chars": r, "ratio_calls": rc, "mean": est,
                                               "high": 1.5 * est}
                    tot += est
    return {"cells": out, "total_mean": tot, "total_high": 1.5 * tot}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "replay", "project", "run", "status", "gzip-logs"])
    ap.add_argument("--models", default="")
    ap.add_argument("--worlds", default="")
    ap.add_argument("--sizes", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--cap", type=float, default=CEILING)
    ap.add_argument("--proc", default="C1")
    a = ap.parse_args()
    configure()
    if a.cmd == "dry":
        dry()
        return
    if a.cmd == "replay":
        r = replay()
        print(f"all ok: {r['all_ok']}; calls not served from the cache: {r['api_calls']}")
        return
    if a.cmd == "project":
        P = projection()
        CBR.PROJ.write_text(json.dumps(P, indent=1))
        print(f"projected list price: mean ${P['total_mean']:.2f}, high ${P['total_high']:.2f}")
        return
    if a.cmd == "gzip-logs":
        print(f"compressed {CBR.gzip_logs(SPAN_OUT)} decision logs")
        return
    js = jobs()
    if a.cmd == "status":
        print(f"ledger ${CBR.ledger_total():.3f}; {sum(SR.done(j) for j in js)} of {len(js)} episodes done")
        return
    ok, why = CBR.registered()
    if not ok:
        raise SystemExit(f"not registered: {why}")
    lock = CBR.single_runner()
    if a.models:
        js = [j for j in js if j[4] in a.models.split(",")]
    if a.worlds:
        js = [j for j in js if j[1] in a.worlds.split(",")]
    if a.sizes:
        js = [j for j in js if j[2] in [int(x) for x in a.sizes.split(",")]]
    if a.seeds:
        js = [j for j in js if j[5] in [int(x) for x in a.seeds.split(",")]]
    client = CBR.make_client(a.concurrency)
    random.Random(0).shuffle(js)
    print(f"registration {why[:12]}; {len(js)} episodes ({sum(1 for j in js if not SR.done(j))} to run); "
          f"cap ${min(a.cap, CEILING):.2f}; ledger ${CBR.ledger_total():.3f}", flush=True)
    st, fails = CBR.run(js, client, a.cap, a.parallel, proc=a.proc)
    print(f"done: {st['ran']} run, {fails} failed; ledger ${CBR.ledger_total():.3f}", flush=True)
    lock.close()


if __name__ == "__main__":
    main()
