#!/usr/bin/env python3
"""v45 S4 'mosaic-loo' (pre-registered in registrations/prereg_v45_mosaic-loo.md): leave-one-out ablation of Mosaic's
modules at 128 drones (span worlds) and on two failure missions (8 drones).

Arms (no new class: every design is a genome of the evolution study, built through rescueenv/evo_regimes.py
org_and_spec and its classes, as rescueenv/mosaic_adapt.py make_con_f10):
  span 128   mosaic-11101-con-f10 (intact; S3's MN cells, read from S3's compact records), mosaic-01101-con-f10
             (-coverage), mosaic-10101-con-f10 (-status), mosaic-11001-con-f10 (-verify), mosaic-11100-con-f10
             (-pairing), mosaic-11101-net-f10 (-contact), mosaic-11101-con-f0 (-fade)
  missions   rescue-blackout and rescue-basefail, 8 drones: roost-v1 (intact; rescueenv/roost.py make, the adaptive-Mosaic
             study's path), mosaic-01101-net-f0, mosaic-10101-net-f0, mosaic-11001-net-f0, mosaic-11100-net-f0
             (rescueenv/evo_regimes.py's standard-mission dispatch: RoostRescue with the plain spec)
Models: Gemini 2.5 Flash-Lite (Google API, no thinking) and gpt-oss 20B (OpenRouter, low effort); temperature 0.7.
Held-out seeds: span 4500-4503, missions 4500-4509. Development: seed 0 (dry run, fake model) and one live mission check.

Code paths reused: scripts/nc_v41_adaptive_run.py compact() (the compact record of the adaptive-Mosaic study),
scripts/nc_batched_centre_run.py run() (ledger rows of every episode and failed attempt, reserves, live spend guard,
retries of transient API errors, registration check, single-runner lock) as S2 and S3 use it, scripts/nc_span_run.py
(SpanEngine, engine_settings, dry_policy) and scripts/nc_evo_methods_run.py CompactClient.

Storage: full records on /dev/shm/v45_s4/full (outside git; deleted at the end); compact records in
experiments/nc/v45/mosaic-loo/episodes/<model>/<condition>/<arm>/s<seed>.json.

Spend (cap US$28): ledger experiments/nc/v45/mosaic-loo/spend.jsonl. Blocks in the registered order: span seed blocks
4500-4503 with Gemini 2.5 Flash-Lite, the missions with Gemini 2.5 Flash-Lite, then the same with gpt-oss 20B. A block
starts only if ledger + 1.25 x its projection <= US$27.50 and the v45 total + 1.25 x the projection <= US$220; no call
starts once the ledger plus the spend in flight passes US$27.85.

  python3 scripts/nc_v45_mosaic_loo_run.py dry                      # rule-based run, development seed 0 (no call)
  python3 scripts/nc_v45_mosaic_loo_run.py fake                     # fake-model episodes, development seed 1
  python3 scripts/nc_v45_mosaic_loo_run.py devcheck                 # live missions, development seed 0 (cents)
  python3 scripts/nc_v45_mosaic_loo_run.py run --block G25-span-4500 [--parallel 12 --concurrency 64]
  python3 scripts/nc_v45_mosaic_loo_run.py run --all
  python3 scripts/nc_v45_mosaic_loo_run.py intact --block ...       # only if S3 has not stored an intact span cell
  python3 scripts/nc_v45_mosaic_loo_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_batched_centre_run as CBR  # noqa: E402
import nc_span_run as SR  # noqa: E402
from natureswarm.rescueenv import span as RS  # noqa: E402

STUDY = "mosaic-loo"
OUT = ROOT / "experiments/nc/v45" / STUDY
COMPACT = OUT / "episodes"
PILOT = OUT / "pilot"
LEDGER = OUT / "spend.jsonl"
PREREG = ROOT / "paper_nc/notes/prereg_v45_mosaic-loo.md"
S3_COMPACT = ROOT / "experiments/nc/v45/budget-matched/episodes"
SHM = Path(os.environ.get("V45_S4_SHM", "/dev/shm/v45_s4"))
FULL = SHM / "full"
CACHE_DB = SHM / "cache" / "main.sqlite"
V45 = ROOT / "experiments/nc/v45"
V45_STUDIES = ["concurrency-argon-mosaic", "options-x-cadence", "budget-matched", "mosaic-loo", "code-only-baseline"]
V45_CAP = 220.0

G25, OSS = "gemini-2.5-flash-lite", "or/openai/gpt-oss-20b"
MODELS = [G25, OSS]
MTAG = {G25: "G25", OSS: "OSS"}
WORLDS = ["simple", "complex"]
MISSIONS = ["rescue-blackout", "rescue-basefail"]
N = 128
SPAN_SEEDS = [4500, 4501, 4502, 4503]
STD_SEEDS = list(range(4500, 4510))

INTACT_SPAN = "mosaic-11101-con-f10"
SPAN_ARMS = {INTACT_SPAN: "full", "mosaic-01101-con-f10": "coverage", "mosaic-10101-con-f10": "status",
             "mosaic-11001-con-f10": "verify", "mosaic-11100-con-f10": "pairing", "mosaic-11101-net-f10": "contact",
             "mosaic-11101-con-f0": "fade"}
INTACT_STD = "roost-v1"
STD_ARMS = {INTACT_STD: "full", "mosaic-01101-net-f0": "coverage", "mosaic-10101-net-f0": "status",
            "mosaic-11001-net-f0": "verify", "mosaic-11100-net-f0": "pairing"}
PRIMARY = ["coverage", "status", "verify", "pairing"]
SECONDARY = ["contact", "fade"]

HARD_CAP, CEILING, GUARD_MARGIN = 28.0, 27.50, 0.15           # live guard at US$27.85
# registered projections (section 7): per span world instance, ablated arms only (intact counted in S3):
# Gemini 2.5 Flash-Lite 1.96 - 0.23 = 1.73, gpt-oss 20B 1.19 - 0.14 = 1.05; missions about US$0.02 per episode
PROJ = {("span", G25): 2 * 1.73, ("span", OSS): 2 * 1.05, ("std", G25): 100 * 0.02, ("std", OSS): 100 * 0.02}
RESERVE = {N: 1.0, 8: 0.05}                                   # US$ held per episode in flight
MIN_FREE = 1.5e9


# ----------------------------------------------------------------------------- designs
def genome(key: str) -> dict:
    """The evolution study's genome of a Mosaic key 'mosaic-<cov><sta><ver><maj><pair>-<relay>-f<fade>'."""
    from natureswarm.rescueenv import evo_regimes as E
    _, bits, relay, fade = key.split("-")
    g = dict(E.NAMED["mosaic"])
    for k, b in zip(("mos_coverage", "mos_status", "mos_verify", "mos_majority", "mos_pairing"), bits):
        g[k] = b == "1"
    g["mos_relay"] = {"con": "contact", "net": "network"}[relay]
    g["mos_fade"] = int(fade[1:])
    assert E.key(g) == key, (E.key(g), key)
    return g


def build_span(world: str, n: int, design: str, engine, seed: int):
    """A span Mosaic as rescueenv/mosaic_adapt.py make_con_f10, for any key (the intact arm through make_con_f10)."""
    from natureswarm.rescueenv import evo_regimes as E
    from natureswarm.rescueenv import mosaic_adapt as MA
    cfg = RS.span_config(world, n, True, 2000)
    if design == INTACT_SPAN:
        return MA.make_con_f10(cfg, engine, seed)
    if design not in SPAN_ARMS:
        raise ValueError(design)
    _, org, spec = E.org_and_spec(genome(design))
    return E.span_classes(cfg.districts).Mosaic(cfg, org, engine, seed, spec)


def build_std(mission: str, design: str, engine, seed: int):
    """A standard-mission Mosaic: roost-v1 as rescueenv/roost.py make (the adaptive-Mosaic study's path); the ablated
    keys through rescueenv/evo_regimes.py's dispatch for standard missions (plain roost: RoostRescue, plain spec)."""
    from natureswarm.rescueenv import evo_regimes as E
    from natureswarm.rescueenv import roost as RR
    from natureswarm.rescueenv.missions import ALL_MISSIONS
    if design == INTACT_STD:
        return RR.make(mission, "roost-v1", engine, seed)
    if design not in STD_ARMS:
        raise ValueError(design)
    _, org, spec = E.org_and_spec(genome(design))
    assert spec.relay == "network" and not spec.fade
    return E.RoostRescue(ALL_MISSIONS[mission], org, engine, seed, E._plain(spec))


class Worlds(CBR.BatchedWorlds):
    """Stands in for rescueenv.span inside the episode code (CBR.run checks the binding)."""

    @staticmethod
    def make(world, n, design, engine, seed, base_reach=True, coord_floor=2000):
        if world in MISSIONS:
            return build_std(world, design, engine, seed)
        if not base_reach or coord_floor != 2000:
            raise ValueError("S4 runs only in the span study's configuration")
        return build_span(world, n, design, engine, seed)


# ----------------------------------------------------------------------------- jobs (CBR format: env, world, n, design, model, seed)
def span_jobs(model: str, seed: int, intact: bool = False) -> list:
    return [("rescue", w, N, a, model, seed) for w in WORLDS for a in SPAN_ARMS if (a == INTACT_SPAN) == intact]


def std_jobs(model: str, seeds=None) -> list:
    return [("rescue", m, 8, a, model, s) for s in (seeds or STD_SEEDS) for m in MISSIONS for a in STD_ARMS]


def blocks() -> list:
    """Registered order: span seed blocks with Gemini 2.5 Flash-Lite, its missions, then the same with gpt-oss 20B."""
    out = []
    for m in MODELS:
        out += [(f"{MTAG[m]}-span-{s}", "span", m, span_jobs(m, s)) for s in SPAN_SEEDS]
        out.append((f"{MTAG[m]}-std", "std", m, std_jobs(m)))
    return out


def all_jobs() -> list:
    """Every registered episode, the intact span cells (S3's) included."""
    out = []
    for m in MODELS:
        for s in SPAN_SEEDS:
            out += span_jobs(m, s, intact=True) + span_jobs(m, s)
        out += std_jobs(m)
    return out


def cond(job) -> str:
    return job[1] if job[1] in MISSIONS else f"span-{job[1]}-{job[2]}"


def rel(job) -> Path:
    env, w, n, a, m, s = job
    return Path(m.replace("/", "_")) / cond(job) / a / f"s{s}.json"


def s3_path(job) -> Path:
    env, w, n, a, m, s = job
    return S3_COMPACT / m.replace("/", "_") / f"{w}-{n}" / a / f"s{s}.json"


def own_path(job) -> Path:
    return (PILOT if job[5] in (0, 1, 2) else COMPACT) / rel(job)


def compact_path(job) -> Path:
    """The intact span cells are S3's MN cells (registered: shared); S4's own copy only if S3 has none."""
    if job[3] == INTACT_SPAN and job[1] not in MISSIONS and s3_path(job).exists():
        return s3_path(job)
    return own_path(job)


def full_path(job) -> Path:
    return FULL / rel(job)


# ----------------------------------------------------------------------------- episodes
def v41_job(job) -> tuple:
    env, w, n, a, m, s = job
    return ("std", w, a, m, s) if w in MISSIONS else ("span", (w, n), a, m, s)


def compact(job, res: dict, eng, wall: float) -> dict:
    """scripts/nc_v41_adaptive_run.py compact(), plus the study's labels and Mosaic's mechanism counters."""
    import nc_v41_adaptive_run as AR
    rec = AR.compact(v41_job(job), res, eng, wall)
    rec["study"] = STUDY
    rec["design"] = job[3]
    rec["module_removed"] = (STD_ARMS if job[1] in MISSIONS else SPAN_ARMS)[job[3]]
    rec["list_usd"] = round(CBR.list_cost(job[4], rec["calls"]["in_tok"], rec["calls"]["out_tok"]), 6) \
        if job[4] in _prices() else None
    return rec


def _prices():
    from natureswarm.llm import PRICES_PER_M
    return PRICES_PER_M


def episode(job, client, policy=None):
    """scripts/nc_span_run.py episode() with the full record on /dev/shm and a compact record in the repository; returns
    the call rows CBR.run books."""
    cp = compact_path(job)
    if policy is None and cp.exists():
        return json.loads(cp.read_text())
    env, w, n, d, m, s = job
    st = SR.engine_settings(env, m if m in _prices() else G25)
    eng = SR.SpanEngine(client if policy is None else None, m, temperature=0.7, base_seed=s, policy=policy, **st)
    t0 = time.time()
    res = Worlds.make(w, n, d, eng, s).run()
    wall = time.time() - t0
    out = {"calls": eng.rec.rows if eng.rec else [],
           "api": ({"cost_usd": round(eng.rec.api_cost, 6), "calls": eng.rec.api_calls, "cached": eng.rec.cached}
                   if eng.rec else None), "wall_s": round(wall, 1)}
    if policy is not None:
        out["result"] = res
        return out
    rec = compact(job, res, eng, wall)
    fp = full_path(job)
    try:
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(json.dumps({"job": list(job), "result": res, "llm": eng.stats(), "engine": st,
                                  "calls": eng.rec.rows, "wall_s": rec["wall_s"]}, default=str))
    except OSError as e:                           # the full record is a convenience; the compact one is the data
        print("full record not written:", fp, e, flush=True)
    cp = own_path(job)
    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(cp)
    return out


# ----------------------------------------------------------------------------- spend
def v45_total() -> float:
    tot = 0.0
    for st in V45_STUDIES:
        p = V45 / st / "spend.jsonl"
        if not p.exists():
            continue
        for x in p.read_text().splitlines():
            try:
                r = json.loads(x)
            except json.JSONDecodeError:
                continue
            if r.get("row") in ("episode", "failed_attempt"):
                tot += float(r.get("api_usd", 0.0) or 0.0)
    return tot


def block_projection(kind: str, model: str) -> float:
    """The registered projection of a block, or the measured mean of the completed blocks of its kind and model if
    larger (measured from the ledger's episode rows)."""
    reg = PROJ[(kind, model)]
    done = [b for b in blocks() if b[1] == kind and b[2] == model and all(compact_path(j).exists() for j in b[3])]
    if not done:
        return reg
    rows = [r for r in CBR.ledger_rows(LEDGER) if r.get("row") == "episode" and r.get("model") == model
            and ((r.get("world") in MISSIONS) == (kind == "std")) and r.get("seed", 0) >= 4500]
    spent = sum(float(r.get("api_usd", 0.0)) for r in rows)
    return max(reg, spent / len(done))


def configure():
    CBR.OUT, CBR.SPAN_OUT, CBR.LEDGER, CBR.PREREG = OUT, FULL, LEDGER, PREREG
    CBR.LOCK = SHM / "runner.lock"
    CBR.HARD_CAP, CBR.CEILING, CBR.GUARD_MARGIN, CBR.MIN_FREE = HARD_CAP, CEILING, GUARD_MARGIN, MIN_FREE
    CBR.RESERVE = RESERVE
    CBR.BatchedWorlds = Worlds
    SR.OUT = FULL
    SR.RS = Worlds()
    SR.path = compact_path
    SR.done = lambda j: compact_path(j).exists()
    SR.episode = episode


def make_client(concurrency: int):
    from nc_evo_methods_run import CompactClient
    os.environ["OPENROUTER_API_KEY"] = "proxy-injected"
    CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
    return CompactClient(CACHE_DB, max_concurrency=concurrency, timeout_s=600, max_retries=30,
                         cache_dir=str(ROOT / ".cache/llm"))


def guard(kind: str, model: str, todo: list, name: str):
    led = CBR.ledger_total(LEDGER)
    proj = block_projection(kind, model)
    if todo and led + 1.25 * proj > CEILING:
        raise SystemExit(f"block {name} refused: ledger ${led:.2f} + 1.25 x ${proj:.2f} > ${CEILING}")
    tot = v45_total()
    if todo and tot + 1.25 * proj > V45_CAP:
        raise SystemExit(f"block {name} refused: v45 total ${tot:.2f} + 1.25 x ${proj:.2f} > ${V45_CAP}")
    free = shutil.disk_usage("/").free
    if free < MIN_FREE:
        raise SystemExit(f"block {name} refused: {free / 1e9:.2f} GB free on /")
    return led, proj, tot


def run_block(name: str, a) -> dict:
    ok, why = CBR.registered()
    if not ok:
        raise SystemExit(f"not registered: {why}")
    b = {x[0]: x for x in blocks()}[name]
    _, kind, model, js = b
    todo = [j for j in js if not compact_path(j).exists()]
    led, proj, tot = guard(kind, model, todo, name)
    print(f"registration {why[:12]}; block {name}: {len(js)} episodes, {len(todo)} to run; ledger ${led:.3f}; "
          f"projection ${proj:.2f}; v45 total ${tot:.2f}", flush=True)
    if not todo:
        return {"ran": 0}
    client = make_client(a.concurrency)
    st, fails = CBR.run(todo, client, CEILING, a.parallel, proc=f"S4-{name}", ledger=LEDGER)
    print(f"block {name}: {st['ran']} run, {fails} failed; ledger ${CBR.ledger_total(LEDGER):.3f}", flush=True)
    return {"ran": st["ran"], "fails": fails}


def run_intact(a):
    """Deviation path only: the intact span cells S3 has not stored, run by S4 into its own directory."""
    ok, why = CBR.registered()
    if not ok:
        raise SystemExit(f"not registered: {why}")
    models = a.models.split(",") if a.models else MODELS
    js = [j for m in models for s in SPAN_SEEDS for j in span_jobs(m, s, intact=True) if not compact_path(j).exists()]
    print(f"intact span cells missing from S3 and S4: {len(js)}", flush=True)
    if not js:
        return
    guard("span", models[0], js, "intact")
    st, fails = CBR.run(js, make_client(a.concurrency), CEILING, a.parallel, proc="S4-intact", ledger=LEDGER)
    print(f"intact: {st['ran']} run, {fails} failed; ledger ${CBR.ledger_total(LEDGER):.3f}", flush=True)


# ----------------------------------------------------------------------------- development
def dry() -> dict:
    """Rule-based run (random valid choices, no call) of every arm on development seed 0: calls, prompt characters,
    score is not used for anything."""
    path = OUT / "dry_run.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    js = [("rescue", w, N, a, "dry", 0) for w in WORLDS for a in SPAN_ARMS]
    js += [("rescue", m, 8, a, "dry", 0) for m in MISSIONS for a in STD_ARMS]
    for j in js:
        k = f"{j[1]}|{j[2]}|{j[3]}"
        if k in res:
            continue
        rows = []
        t0 = time.time()
        out = episode(j, None, policy=SR.dry_policy(rows))
        r = out["result"]
        res[k] = {"calls": len(rows), "chars": sum(x[1] for x in rows), "violations": r["audit"]["violations"],
                  "counts": {c: r["counts"].get(c) for c in ("roost_merges", "roost_offers", "mosaic_faded")},
                  "wall_s": round(time.time() - t0, 1)}
        print(k, res[k], flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=1))
    for grp, arms, intact in ((WORLDS, SPAN_ARMS, INTACT_SPAN), (MISSIONS, STD_ARMS, INTACT_STD)):
        for w in grp:
            n = 8 if w in MISSIONS else N
            base = res[f"{w}|{n}|{intact}"]["chars"]
            for a in arms:
                res[f"{w}|{n}|{a}"]["chars_ratio"] = round(res[f"{w}|{n}|{a}"]["chars"] / base, 3)
    path.write_text(json.dumps(res, indent=1))
    return res


def fake() -> dict:
    """Every arm with a deterministic fake model on development seed 1 (span at 16 drones, missions): every reply must
    be read (no parse or order failure)."""
    from nc_v45_options_cadence_run import FakeClient
    out = {}
    js = [("rescue", w, 16, a, "fake", 1) for w in WORLDS for a in SPAN_ARMS]
    js += [("rescue", m, 8, a, "fake", 1) for m in MISSIONS for a in STD_ARMS]
    for j in js:
        eng = SR.SpanEngine(FakeClient(), "fake", temperature=0.7, base_seed=1, **SR.engine_settings("rescue", G25))
        res = Worlds.make(j[1], j[2], j[3], eng, 1).run()
        rec = compact(("rescue", j[1], j[2], j[3], G25, 1), res, eng, 0.0)
        out[f"{j[1]}|{j[2]}|{j[3]}"] = {"calls": rec["calls"]["n"], "parse_failures": rec["llm"]["parse_failures"],
                                        "order_failures": rec["llm"]["order_failures"],
                                        "violations": rec["violations"], "bytes": len(json.dumps(rec, default=str))}
        print(j[1], j[3], out[f"{j[1]}|{j[2]}|{j[3]}"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fake_run.json").write_text(json.dumps(out, indent=1))
    return out


def devcheck(a):
    """Live check of both models on development seed 0 (the two missions, every arm): connectivity, readable replies
    and the ledger path. Its scores are not looked at for any decision (nothing is tuned)."""
    js = [j for m in MODELS for j in std_jobs(m, [0])]
    guard("std", G25, js, "devcheck")
    st, fails = CBR.run(js, make_client(a.concurrency), CEILING, a.parallel, proc="S4-devcheck", ledger=LEDGER)
    print(f"devcheck: {st['ran']} run, {fails} failed; ledger ${CBR.ledger_total(LEDGER):.3f}", flush=True)


def status():
    for name, kind, m, js in blocks():
        print(f"{name:18s} {sum(compact_path(j).exists() for j in js):3d} of {len(js)}")
    it = [j for m in MODELS for s in SPAN_SEEDS for j in span_jobs(m, s, intact=True)]
    print(f"intact span cells: {sum(s3_path(j).exists() for j in it)} from S3, "
          f"{sum(own_path(j).exists() for j in it)} own, of {len(it)}")
    print(f"ledger ${CBR.ledger_total(LEDGER):.3f}; v45 total ${v45_total():.3f}; "
          f"free {shutil.disk_usage('/').free / 1e9:.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "fake", "devcheck", "run", "intact", "status"])
    ap.add_argument("--block", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--models", default="")
    ap.add_argument("--parallel", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=64)
    a = ap.parse_args()
    configure()
    if a.cmd == "dry":
        dry()
        return
    if a.cmd == "fake":
        fake()
        return
    if a.cmd == "status":
        status()
        return
    lock = CBR.single_runner(SHM / "runner.lock")  # noqa: F841 - one spending process of this study at a time
    if a.cmd == "devcheck":
        devcheck(a)
        return
    if a.cmd == "intact":
        run_intact(a)
        return
    names = [b[0] for b in blocks()] if a.all else [a.block]
    for nm in names:
        if nm not in {b[0] for b in blocks()}:
            raise SystemExit(f"unknown block {nm}")
        run_block(nm, a)


if __name__ == "__main__":
    main()
