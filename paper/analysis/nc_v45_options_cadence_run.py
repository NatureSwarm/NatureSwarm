#!/usr/bin/env python3
"""v45 S2 'options-x-cadence' (pre-registered in registrations/prereg_v45_options-x-cadence.md): a 2 x 2 factorial of
the span coordinator's menu (F = the original full menu of every district; D = district menus) and cadence (2 = decide
every second tick; 1 = every tick), with response-threshold drones as the reference.

Arms (no new class; only names and configurations):
  hierarchy      F2  rescueenv/span.py design hierarchy, unchanged
  centre-e1      F1  design hierarchy with span_config(..., coord_every=1)
  centre-local2  D2  rescueenv/centre_cadence.py make(..., coord_every=2)
  centre-local1  D1  rescueenv/centre_cadence.py make() (coord_every = 1), unchanged
  threshold2-v2  T   response-threshold drones, unchanged
Worlds: span simple and complex, 8, 16, 32, 64, 128 drones, base network reaching every drone, coord_floor 2000.
Models: Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite (Google API), gpt-oss 20B (OpenRouter). Held-out seeds 4500-4503.

Code paths reused: scripts/nc_batched_centre_run.py run() (ledger rows, reserves, live spend guard, retries of transient
API errors, registration check, single-runner lock), scripts/nc_span_run.py (SpanEngine, engine_settings, dry_policy),
scripts/nc_evo_methods_run.py CompactClient (new cache records in one SQLite file on /dev/shm) and scripts/nc_span.py
load() (per-episode mechanism measures, applied to each full record to make its compact record).

Storage (disk is small): the full record of an episode goes to /dev/shm/v45_s2/full (outside git; deleted at the end);
the compact record (scores, counts, mechanism measures, token and call totals, spend) goes to
experiments/nc/v45/options-x-cadence/episodes/<model>/<world>-<n>/<arm>/s<seed>.json; the analysis reads only these.
The 8-drone D cells are run after the F cells of the same block with a cache-only client (with one district their
prompts are the F prompts byte for byte), so they cost nothing; a missing cache entry fails the episode.

Spend (cap US$32): ledger experiments/nc/v45/options-x-cadence/spend.jsonl. A seed block (one seed: both worlds, every
model, size and arm) starts only if ledger + 1.25 x its projected cost <= US$31.50 and the v45 total (all five ledgers)
+ 1.25 x the projection <= US$220; no call starts once the ledger plus the spend in flight passes US$31.85.

  python3 scripts/nc_v45_options_cadence_run.py dry        # rule-based run, development seed 0 (no call)
  python3 scripts/nc_v45_options_cadence_run.py fake       # fake-model episode of every arm, development seed 1
  python3 scripts/nc_v45_options_cadence_run.py run --block 4500 [--parallel 12 --concurrency 48]
  python3 scripts/nc_v45_options_cadence_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_batched_centre_run as CBR  # noqa: E402
import nc_span_run as SR  # noqa: E402
from natureswarm.rescueenv import centre_cadence as CC  # noqa: E402
from natureswarm.rescueenv import span as RS  # noqa: E402

STUDY = "options-x-cadence"
OUT = ROOT / "experiments/nc/v45" / STUDY
COMPACT = OUT / "episodes"
LEDGER = OUT / "spend.jsonl"
PREREG = ROOT / "paper_nc/notes/prereg_v45_options-x-cadence.md"
SHM = Path(os.environ.get("V45_S2_SHM", "/dev/shm/v45_s2"))
FULL = SHM / "full"
CACHE_DB = SHM / "cache" / "main.sqlite"
V45 = ROOT / "experiments/nc/v45"
V45_STUDIES = ["concurrency-argon-mosaic", "options-x-cadence", "budget-matched", "mosaic-loo", "code-only-baseline"]
V45_CAP = 220.0

F2, F1, D2, D1, THR = "hierarchy", "centre-e1", "centre-local2", "centre-local1", "threshold2-v2"
ARMS = [F2, F1, D2, D1, THR]
FACTORS = {F2: ("full", 2), F1: ("full", 1), D2: ("district", 2), D1: ("district", 1)}
MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b"]
WORLDS = ["simple", "complex"]
SIZES = [8, 16, 32, 64, 128]
SEEDS = [4500, 4501, 4502, 4503]
DEV_SEEDS = [0, 1, 2]
HARD_CAP, CEILING, GUARD_MARGIN = 32.0, 31.50, 0.15           # guard at US$31.85
BLOCK_PROJ = 2 * 3.32                                         # registered: US$3.32 per world instance, 2 per seed
MIN_FREE = 1.5e9
# US$ held per episode in flight (about 2.5 x the largest stored cost of the size for any arm and model)
RESERVE = {8: 0.03, 16: 0.06, 32: 0.12, 64: 0.25, 128: 0.60}


# ----------------------------------------------------------------------------- worlds
class Worlds(CBR.BatchedWorlds):
    """Stands in for rescueenv.span inside the episode code: the four coordinator arms by name; threshold2-v2 is
    rescueenv.span's."""

    @staticmethod
    def make(world, n, design, engine, seed, base_reach=True, coord_floor=2000):
        if not base_reach or coord_floor != 2000:
            raise ValueError("S2 runs only in the span study's configuration")
        if design == F2:
            return RS.make(world, n, "hierarchy", engine, seed)
        if design == F1:
            return RS.make_cfg(RS.span_config(world, n, True, 2000, coord_every=1), "hierarchy", engine, seed)
        if design == D2:
            return CC.make(world, n, engine, seed, coord_every=2)
        if design == D1:
            return CC.make(world, n, engine, seed, coord_every=1)
        if design == THR:
            return RS.make(world, n, THR, engine, seed)
        raise ValueError(design)


def jobs(seeds=None, models=None) -> list:
    return [("rescue", w, n, a, m, s) for s in (seeds or SEEDS) for m in (models or MODELS) for w in WORLDS
            for n in SIZES for a in ARMS]


def replayed(job) -> bool:
    """8-drone D cells: their prompts are the F cells' prompts, so they come from the call cache."""
    return job[2] == 8 and job[3] in (D2, D1)


def twin(job):
    env, w, n, a, m, s = job
    return (env, w, n, {D2: F2, D1: F1}[a], m, s)


def rel(job) -> Path:
    env, w, n, a, m, s = job
    return Path(m.replace("/", "_")) / f"{w}-{n}" / a / f"s{s}.json"


def compact_path(job) -> Path:
    return COMPACT / rel(job)


def full_path(job) -> Path:
    return FULL / rel(job)


# ----------------------------------------------------------------------------- compact records
_NS_LOCK = threading.Lock()


def ns_row(full: dict) -> tuple:
    """scripts/nc_span.py load() applied to one full record: (episode row, per-call totals)."""
    import nc_span as NS
    with _NS_LOCK:
        d = Path(tempfile.mkdtemp(dir=str(SHM) if SHM.exists() else None))
        try:
            p = d / "rescue" / "m" / f"{full['world']}-{full['n']}" / full["design"] / f"s{full['seed']}.json"
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps(full, default=str))
            keep = NS.DATA
            NS.DATA = d
            try:
                df, cl = NS.load()
            finally:
                NS.DATA = keep
        finally:
            shutil.rmtree(d, ignore_errors=True)
    row = df.iloc[0].to_dict()
    row = {k: (None if isinstance(v, float) and v != v else v) for k, v in row.items()
           if k not in ("env", "world", "n", "design", "model", "seed", "inst")}
    calls = {"ready": int(cl.ready.sum()) if len(cl) else 0, "missing": int(cl.missing.sum()) if len(cl) else 0,
             "dup": int(cl.dup.sum()) if len(cl) else 0, "stale": int(cl.stale.sum()) if len(cl) else 0,
             "far": int(cl.far.sum()) if len(cl) else 0, "coord_calls_with_orders": int(len(cl))}
    return row, calls


def compact(full: dict) -> dict:
    res = full["result"]
    C = full.get("calls") or []
    coord = [c for c in C if c[2] < 0]
    row, cl = ns_row(full)
    sp = res.get("span", {})
    return {"study": STUDY, "env": "rescue", "world": full["world"], "n": full["n"], "design": full["design"],
            "model": full["model"], "seed": full["seed"],
            "factors": dict(zip(("menu", "cadence"), FACTORS.get(full["design"], (None, None)))),
            "score": res["score"], "auc": res["auc"], "rescued": res["rescued"], "victims": res["victims"],
            "dead": res["dead"], "lost": res["lost"], "first_rescue": res["first_rescue"],
            "coverage": res["coverage"], "counts": res["counts"], "tasks": res["tasks"],
            "idle_ticks": sp.get("idle_ticks"), "alive_ticks": sp.get("alive_ticks"),
            "decision_ticks": len({c[0] for c in sp.get("calls", [])}),
            "mech": row, "orders": cl, "llm": full["llm"], "engine": full["engine"], "api": full["api"],
            "calls": {"n": len(C), "in_tok": int(sum(c[3] for c in C)), "out_tok": int(sum(c[4] for c in C)),
                      "coord_calls": len(coord), "coord_in_tok": int(sum(c[3] for c in coord)),
                      "coord_out_tok": int(sum(c[4] for c in coord)),
                      "drone_calls": len(C) - len(coord),
                      "truncated": int(sum(1 for c in C if c[5] in ("MAX_TOKENS", "length"))),
                      "cached": int(sum(1 for c in C if c[6]))},
            "list_usd": round(CBR.list_cost(full["model"], sum(c[3] for c in C), sum(c[4] for c in C)), 6)
            if full["model"] in _prices() else None,
            "wall_s": full["wall_s"]}


def _prices():
    from natureswarm.llm import PRICES_PER_M
    return PRICES_PER_M


def episode(job, client, policy=None):
    """scripts/nc_span_run.py episode() with the full record on /dev/shm and a compact record in the repository."""
    cp = compact_path(job)
    if policy is None and cp.exists():
        return json.loads(cp.read_text())
    env, w, n, d, m, s = job
    st = SR.engine_settings(env, m)
    eng = SR.SpanEngine(client if policy is None else None, m, temperature=0.7, base_seed=s, policy=policy, **st)
    t0 = time.time()
    res = Worlds.make(w, n, d, eng, s).run()
    full = {"env": env, "world": w, "n": n, "design": d, "model": m, "seed": s, "result": res, "llm": eng.stats(),
            "engine": st, "calls": eng.rec.rows if eng.rec else [],
            "api": ({"cost_usd": round(eng.rec.api_cost, 6), "calls": eng.rec.api_calls, "cached": eng.rec.cached}
                    if eng.rec else None),
            "wall_s": round(time.time() - t0, 1)}
    full = json.loads(json.dumps(full, default=str))
    if policy is not None:
        return full
    fp = full_path(job)
    try:
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(json.dumps(full))
    except OSError as e:                           # the full record is a convenience; the compact one is the data
        print("full record not written:", fp, e, flush=True)
    rec = compact(full)
    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(cp)
    return full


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


def block_projection(ledger: float, blocks_done: int) -> float:
    """The registered projection of a seed block, or the measured mean of the completed blocks if larger."""
    return max(BLOCK_PROJ, ledger / blocks_done) if blocks_done else BLOCK_PROJ


def configure():
    CBR.OUT, CBR.SPAN_OUT, CBR.LEDGER, CBR.PREREG = OUT, FULL, LEDGER, PREREG
    CBR.LOCK = SHM / "runner.lock"
    CBR.HARD_CAP, CBR.CEILING, CBR.GUARD_MARGIN, CBR.MIN_FREE = HARD_CAP, CEILING, GUARD_MARGIN, MIN_FREE
    CBR.RESERVE, CBR.SIZES = RESERVE, SIZES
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


def cache_only(concurrency: int = 16):
    from nc_evo_methods_run import cache_only_client
    return cache_only_client(CACHE_DB)


# ----------------------------------------------------------------------------- development
def dry() -> dict:
    """Rule-based run (random valid orders, no call) of every arm on development seed 0 at 8, 32 and 128 drones: calls,
    prompt characters, decision ticks."""
    path = OUT / "dry_run.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for w in WORLDS:
        for n in (8, 32, 128):
            for a in ARMS:
                k = f"{w}|{n}|{a}"
                if k in res:
                    continue
                rows = []
                rec = episode(("rescue", w, n, a, "dry", 0), None, policy=SR.dry_policy(rows))
                sp = rec["result"]["span"]
                res[k] = {"calls": len(rows), "chars": sum(r[1] for r in rows),
                          "coord_calls": sum(1 for r in rows if r[0] < 0), "orders": sum(r[2] for r in rows),
                          "decision_ticks": len({c[0] for c in sp["calls"]}),
                          "odd_ticks": len({c[0] for c in sp["calls"] if c[0] % 2}), "score": None}
                print(k, res[k], flush=True)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(res, indent=1))
    return res


class FakeClient:
    """A model stand-in for development runs: answers every prompt with a deterministic valid reply (for each
    'DRONE i: <option number' line an option drawn from a hash of the prompt; otherwise 'DECISION: k')."""

    def __init__(self):
        from natureswarm.llm import Stats
        self.stats = Stats()

    def generate(self, model, user, system=None, **kw):
        import hashlib
        import random as _r
        from natureswarm.llm import LLMResponse
        rng = _r.Random(hashlib.sha256((system or "").encode() + user.encode()).hexdigest())
        ids = re.findall(r"^DRONE (\d+): <option number", user, flags=re.M)
        nums = [int(x) for x in re.findall(r"^(\d+)\. ", user, flags=re.M)] or [1]
        hi = max(nums)
        if ids:
            text = "\n".join(f"DRONE {i}: {rng.randint(1, hi)}" for i in ids)
        else:
            text = f"REASON: fake\nDECISION: {rng.randint(1, hi)}"
        return LLMResponse(text=text, model=model, prompt_tokens=len(user) // 4, output_tokens=len(text) // 4,
                           thought_tokens=0, latency_s=0.0, finish_reason="STOP", cached=False, cost_usd=0.0)


# ----------------------------------------------------------------------------- run
def block_jobs(seed: int) -> tuple:
    js = jobs([seed])
    return [j for j in js if not replayed(j)], [j for j in js if replayed(j)]


def run_block(seed: int, a) -> dict:
    ok, why = CBR.registered()
    if not ok:
        raise SystemExit(f"not registered: {why}")
    led = CBR.ledger_total(LEDGER)
    done_blocks = sum(1 for s in SEEDS if s != seed and all(compact_path(j).exists() for j in jobs([s])))
    proj = block_projection(led, done_blocks)
    todo = [j for j in jobs([seed]) if not compact_path(j).exists()]
    if todo and led + 1.25 * proj > CEILING:
        raise SystemExit(f"block {seed} refused: ledger ${led:.2f} + 1.25 x ${proj:.2f} > ${CEILING}")
    tot = v45_total()
    if todo and tot + 1.25 * proj > V45_CAP:
        raise SystemExit(f"block {seed} refused: v45 total ${tot:.2f} + 1.25 x ${proj:.2f} > ${V45_CAP}")
    free = shutil.disk_usage("/").free
    if free < MIN_FREE:
        raise SystemExit(f"block {seed} refused: {free / 1e9:.2f} GB free on /")
    live, rep = block_jobs(seed)
    if a.models:
        live = [j for j in live if j[4] in a.models.split(",")]
        rep = [j for j in rep if j[4] in a.models.split(",")]
    print(f"registration {why[:12]}; block {seed}: {len(live)} live + {len(rep)} cache episodes "
          f"({sum(1 for j in live + rep if not compact_path(j).exists())} to run); ledger ${led:.3f}; projection "
          f"${proj:.2f}; v45 total ${tot:.2f}", flush=True)
    client = make_client(a.concurrency)
    st, fails = CBR.run(live, client, CEILING, a.parallel, proc=f"S2-{seed}", ledger=LEDGER)
    print(f"block {seed} live: {st['ran']} run, {fails} failed; ledger ${CBR.ledger_total(LEDGER):.3f}", flush=True)
    rep = [j for j in rep if compact_path(twin(j)).exists()]
    co = cache_only()
    st2, fails2 = CBR.run(rep, co, CEILING, a.parallel, proc=f"S2-{seed}-cache", ledger=LEDGER)
    print(f"block {seed} cache: {st2['ran']} run, {fails2} failed", flush=True)
    # deviation D1 (section 10): an 8-drone F1 and F2 episode share their tick-0 prompt; run in parallel, both call the
    # model and the later reply overwrites the cache entry, so one D twin cannot be replayed. Such a D cell runs live.
    miss = [j for j in rep if not compact_path(j).exists()]
    st3, fails3 = ({"ran": 0}, 0)
    if miss:
        st3, fails3 = CBR.run(miss, client, CEILING, a.parallel, proc=f"S2-{seed}-live8", ledger=LEDGER)
        print(f"block {seed} D cells run live after a cache miss: {st3['ran']} run, {fails3} failed", flush=True)
    return {"live": st, "fails": fails, "cache": st2, "fails_cache": fails2, "live8": st3, "fails_live8": fails3}


def status():
    for s in SEEDS:
        js = jobs([s])
        print(f"seed {s}: {sum(compact_path(j).exists() for j in js)} of {len(js)} episodes")
    print(f"ledger ${CBR.ledger_total(LEDGER):.3f}; v45 total ${v45_total():.3f}; "
          f"free {shutil.disk_usage('/').free / 1e9:.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "fake", "run", "status"])
    ap.add_argument("--block", type=int, default=None)
    ap.add_argument("--models", default="")
    ap.add_argument("--parallel", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=48)
    a = ap.parse_args()
    configure()
    if a.cmd == "dry":
        dry()
        return
    if a.cmd == "status":
        status()
        return
    if a.cmd == "fake":
        out = {}
        for ar in ARMS:
            for n in (8, 16):
                eng = SR.SpanEngine(FakeClient(), "fake", temperature=0.7, base_seed=1,
                                    **SR.engine_settings("rescue", "gemini-2.5-flash-lite"))
                res = Worlds.make("complex", n, ar, eng, 1).run()
                full = json.loads(json.dumps({"env": "rescue", "world": "complex", "n": n, "design": ar,
                                              "model": "fake", "seed": 1, "result": res, "llm": eng.stats(),
                                              "engine": {}, "calls": eng.rec.rows, "api": None, "wall_s": 0},
                                             default=str))
                c = compact(full)
                out[f"{ar}|{n}"] = {"score": c["score"], "calls": c["calls"], "unread": c["llm"]["order_failures"],
                                    "decision_ticks": c["decision_ticks"], "bytes": len(json.dumps(c))}
                print(ar, n, out[f"{ar}|{n}"], flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "fake_run.json").write_text(json.dumps(out, indent=1))
        return
    if a.block is None:
        raise SystemExit("--block SEED")
    if a.block not in SEEDS:
        raise SystemExit(f"{a.block} is not a held-out seed of S2")
    run_block(a.block, a)


if __name__ == "__main__":
    main()
