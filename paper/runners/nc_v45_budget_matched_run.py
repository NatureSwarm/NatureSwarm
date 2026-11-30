#!/usr/bin/env python3
"""v45 S3 'budget-matched' (pre-registered in registrations/prereg_v45_budget-matched.md): at 128 drones, the span
coordinator against response-threshold drones with prompt tokens matched (batched coordinator, batches of 8) or model
calls matched (per-drone coordinator: batches of one idle drone, every tick), with neighbour-only Mosaic as a cheap
reference.

Arms (128 drones; span simple and complex; base network reaching every drone; coord_floor 2000):
  threshold2-v2         T    response-threshold drones (S2's 128-drone cells, read from S2's compact records)
  hierarchy             H    raw-report coordinator (S2's 128-drone cells, read from S2's compact records)
  centre-batched        CB8  rescueenv/centre_batched.py make(), unchanged (batches of 8, every second tick)
  centre-batched1-e1    CB1  rescueenv/centre_batched.py make(..., batch=1, coord_every=1)
  mosaic-11101-con-f10  MN   rescueenv/mosaic_adapt.py make_con_f10 (the evolution study's code path; S4's intact arm)
Models: Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite (Google API), gpt-oss 20B (OpenRouter). Held-out seeds 4500-4503.

Code paths reused: scripts/nc_batched_centre_run.py run() (ledger rows, reserves, live spend guard, retries of transient
API errors, registration check, single-runner lock), scripts/nc_span_run.py (SpanEngine, engine_settings, dry_policy),
scripts/nc_evo_methods_run.py CompactClient (new cache records in one SQLite file on /dev/shm) and scripts/nc_span.py
load() (per-episode mechanism measures), as scripts/nc_v45_options_cadence_run.py (S2).

Storage: full records on /dev/shm/v45_s3/full (outside git; deleted at the end); compact records in
experiments/nc/v45/budget-matched/episodes/<model>/<world>-128/<arm>/s<seed>.json.

Spend (cap US$80): ledger experiments/nc/v45/budget-matched/spend.jsonl. Order: pilot (development seed 0); stage A
seed blocks 4500-4503 (CB8 and MN with the three models, CB1 with Gemini 2.5 Flash-Lite and gpt-oss 20B); stage B
seed blocks (CB1 with Gemini 3.1 Flash-Lite). A block starts only if ledger + 1.25 x its projection <= US$79.00 and the
v45 total + 1.25 x the projection <= US$220; no call starts once ledger + spend in flight passes US$79.75.

  python3 scripts/nc_v45_budget_matched_run.py dry               # rule-based run, development seed 0 (no call)
  python3 scripts/nc_v45_budget_matched_run.py replay            # stored batched episodes from the call cache
  python3 scripts/nc_v45_budget_matched_run.py pilot             # one CB1 episode, seed 0, simple, Gemini 2.5 FL
  python3 scripts/nc_v45_budget_matched_run.py run --stage A --block 4500 [--parallel 16 --concurrency 64]
  python3 scripts/nc_v45_budget_matched_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import os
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
from natureswarm.rescueenv import centre_batched as CB  # noqa: E402
from natureswarm.rescueenv import span as RS  # noqa: E402

STUDY = "budget-matched"
OUT = ROOT / "experiments/nc/v45" / STUDY
COMPACT = OUT / "episodes"
PILOT = OUT / "pilot"
LEDGER = OUT / "spend.jsonl"
PREREG = ROOT / "paper_nc/notes/prereg_v45_budget-matched.md"
S2_COMPACT = ROOT / "experiments/nc/v45/options-x-cadence/episodes"
SHM = Path(os.environ.get("V45_S3_SHM", "/dev/shm/v45_s3"))
FULL = SHM / "full"
CACHE_DB = SHM / "cache" / "main.sqlite"
V45 = ROOT / "experiments/nc/v45"
V45_STUDIES = ["concurrency-argon-mosaic", "options-x-cadence", "budget-matched", "mosaic-loo", "code-only-baseline"]
V45_CAP = 220.0

T, H, CB8, CB1, MN = "threshold2-v2", "hierarchy", "centre-batched", "centre-batched1-e1", "mosaic-11101-con-f10"
NEW_ARMS = [CB8, CB1, MN]
S2_ARMS = [T, H]
ARMS = [T, H, CB8, CB1, MN]
LABEL = {T: "T", H: "H", CB8: "CB8", CB1: "CB1", MN: "MN"}
G25, G31, OSS = "gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b"
MODELS = [G25, G31, OSS]
WORLDS = ["simple", "complex"]
N = 128
SEEDS = [4500, 4501, 4502, 4503]
DEV_SEED = 0
HARD_CAP, CEILING, GUARD_MARGIN = 80.0, 79.00, 0.25           # guard at US$79.75
# registered projection per world instance (section 7): CB8 0.82, MN 0.95, CB1 1.82 (G25) + 0.77 (gpt-oss) | 3.81 (G31)
PROJ = {"A": 2 * (0.82 + 0.95 + 1.82 + 0.77), "B": 2 * 3.81}
MIN_FREE = 1.5e9
RESERVE = {N: 1.5}                                            # US$ held per episode in flight


# ----------------------------------------------------------------------------- worlds
class Worlds(CBR.BatchedWorlds):
    """Stands in for rescueenv.span inside the episode code: the three new arms by name; the rest is rescueenv.span."""

    @staticmethod
    def make(world, n, design, engine, seed, base_reach=True, coord_floor=2000):
        if not base_reach or coord_floor != 2000:
            raise ValueError("S3 runs only in the span study's configuration")
        if design == CB8:
            return CB.make(world, n, engine, seed)
        if design == CB1:
            return CB.make(world, n, engine, seed, batch=1, coord_every=1)
        if design == MN:
            from natureswarm.rescueenv import mosaic_adapt as MA
            return MA.make_con_f10(RS.span_config(world, n, True, 2000), engine, seed)
        if design in (T, H):
            return RS.make(world, n, design, engine, seed)
        raise ValueError(design)


def stage_jobs(stage: str, seed: int) -> list:
    if stage == "A":
        out = [("rescue", w, N, a, m, seed) for m in MODELS for w in WORLDS for a in (CB8, MN)]
        out += [("rescue", w, N, CB1, m, seed) for m in (G25, OSS) for w in WORLDS]
        return out
    if stage == "B":
        return [("rescue", w, N, CB1, G31, seed) for w in WORLDS]
    raise ValueError(stage)


def jobs(seeds=None) -> list:
    return [j for s in (seeds or SEEDS) for st in ("A", "B") for j in stage_jobs(st, s)]


def rel(job) -> Path:
    env, w, n, a, m, s = job
    return Path(m.replace("/", "_")) / f"{w}-{n}" / a / f"s{s}.json"


def compact_path(job) -> Path:
    if job[3] in S2_ARMS:
        return S2_COMPACT / rel(job)
    if job[5] == DEV_SEED:
        return PILOT / rel(job)
    return COMPACT / rel(job)


def full_path(job) -> Path:
    return FULL / rel(job)


# ----------------------------------------------------------------------------- compact records
_NS_LOCK = threading.Lock()


def ns_row(full: dict) -> tuple:
    """scripts/nc_span.py load() applied to one full record: (episode row, per-call order totals)."""
    import nc_span as NS
    with _NS_LOCK:
        SHM.mkdir(parents=True, exist_ok=True)
        d = Path(tempfile.mkdtemp(dir=str(SHM)))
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


def _prices():
    from natureswarm.llm import PRICES_PER_M
    return PRICES_PER_M


def compact(full: dict) -> dict:
    res = full["result"]
    C = full.get("calls") or []
    coord = [c for c in C if c[2] < 0]
    row, cl = ns_row(full)
    sp = res.get("span", {})
    B = sp.get("batched") or []
    return {"study": STUDY, "env": "rescue", "world": full["world"], "n": full["n"], "design": full["design"],
            "model": full["model"], "seed": full["seed"],
            "score": res["score"], "auc": res["auc"], "rescued": res["rescued"], "victims": res["victims"],
            "dead": res["dead"], "lost": res["lost"], "first_rescue": res["first_rescue"],
            "coverage": res["coverage"], "counts": res["counts"], "tasks": res["tasks"],
            "idle_ticks": sp.get("idle_ticks"), "alive_ticks": sp.get("alive_ticks"),
            "decision_ticks": len({c[0] for c in sp.get("calls", [])}),
            "batched": ({"calls": len(B), "ticks": len({b[0] for b in B}), "ordered": int(sum(b[4] for b in B)),
                         "max_batches": max((b[3] for b in B), default=0),
                         "given_chars": int(sum(b[6] for b in B)), "prompt_chars": int(sum(b[7] for b in B))}
                        if B else None),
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


def episode(job, client, policy=None):
    """scripts/nc_span_run.py episode() with the full record on /dev/shm and a compact record in the repository."""
    cp = compact_path(job)
    if policy is None and cp.exists():
        return json.loads(cp.read_text())
    if job[3] in S2_ARMS and policy is None:
        raise RuntimeError(f"{job} is an S2 cell: S3 reads it, never runs it")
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


def stage_spend(stage: str, rows=None) -> tuple:
    """(US$ spent, completed seed blocks) of a stage from the ledger's episode and failed-attempt rows."""
    rows = rows if rows is not None else _rows()
    keys = {(j[1], j[3], j[4], j[5]) for s in SEEDS for j in stage_jobs(stage, s)}
    usd = 0.0
    for r in rows:
        if r.get("row") == "episode":
            k = (r.get("world"), r.get("design"), r.get("model"), r.get("seed"))
        elif r.get("row") == "failed_attempt" and r.get("job"):
            k = (r["job"][1], r["job"][3], r["job"][4], r["job"][5])
        else:
            continue
        if k in keys:
            usd += float(r.get("api_usd", 0.0) or 0.0)
    done = sum(1 for s in SEEDS if all(compact_path(j).exists() for j in stage_jobs(stage, s)))
    return usd, done


def _rows() -> list:
    if not LEDGER.exists():
        return []
    out = []
    for x in LEDGER.read_text().splitlines():
        try:
            out.append(json.loads(x))
        except json.JSONDecodeError:
            pass
    return out


def block_projection(stage: str, rows=None) -> float:
    """The registered projection of a seed block, or the measured mean of the completed blocks if larger."""
    usd, done = stage_spend(stage, rows if rows is not None else _rows())
    return max(PROJ[stage], usd / done) if done else PROJ[stage]


def configure():
    CBR.OUT, CBR.SPAN_OUT, CBR.LEDGER, CBR.PREREG = OUT, FULL, LEDGER, PREREG
    CBR.LOCK = SHM / "runner.lock"
    CBR.HARD_CAP, CBR.CEILING, CBR.GUARD_MARGIN, CBR.MIN_FREE = HARD_CAP, CEILING, GUARD_MARGIN, MIN_FREE
    CBR.RESERVE, CBR.SIZES = RESERVE, [N]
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


# ----------------------------------------------------------------------------- development
def dry() -> dict:
    """Rule-based run (random valid orders, no call) of every arm at 128 drones on development seed 0, both worlds:
    calls, prompt characters, decision ticks."""
    path = OUT / "dry_run.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for w in WORLDS:
        for a in ARMS:
            k = f"{w}|{N}|{a}"
            if k in res:
                continue
            rows = []
            rec = episode(("rescue", w, N, a, "dry", DEV_SEED), None, policy=SR.dry_policy(rows))
            sp = rec["result"]["span"]
            res[k] = {"calls": len(rows), "chars": sum(r[1] for r in rows),
                      "coord_calls": sum(1 for r in rows if r[0] < 0), "orders": sum(r[2] for r in rows),
                      "decision_ticks": len({c[0] for c in sp.get("calls", [])}),
                      "max_batches": max((b[3] for b in sp.get("batched") or []), default=None)}
            print(k, res[k], flush=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res, indent=1))
    for w in WORLDS:
        t = res[f"{w}|{N}|{T}"]
        for a in ARMS:
            r = res[f"{w}|{N}|{a}"]
            r["calls_vs_T"] = round(r["calls"] / t["calls"], 3)
            r["chars_vs_T"] = round(r["chars"] / t["chars"], 3)
    path.write_text(json.dumps(res, indent=1))
    return res


def replay(path: Path = None) -> dict:
    """Every stored batched episode (experiments/nc/batched_centre, 32 and 128 drones, seeds 0-2, three models) run
    through the changed rescueenv/centre_batched.py with its default batch, from the call cache only: the result and
    the call rows must be the stored ones (no call can be made)."""
    path = path or OUT / "replay_default.json"
    base = ROOT / "experiments/nc/batched_centre/span/rescue"
    rows = []
    for f in sorted(base.glob("*/*/centre-batched/s*.json")):
        rec = json.loads(f.read_text())
        m, w, n, s = rec["model"], rec["world"], int(rec["n"]), int(rec["seed"])
        eng = SR.SpanEngine(CBR.cache_client(), m, temperature=0.7, base_seed=s, **SR.engine_settings("rescue", m))
        try:
            res = CB.make(w, n, eng, s).run()
        except LookupError as e:
            rows.append({"file": str(f.relative_to(ROOT)), "ok": False, "error": str(e)[:200]})
            print(rows[-1], flush=True)
            continue
        new = json.loads(json.dumps(res, default=str))
        same = {"result": new == rec["result"],
                "calls": [c[:6] for c in eng.rec.rows] == [c[:6] for c in rec["calls"]]}
        rows.append({"file": str(f.relative_to(ROOT)), **same, "ok": all(same.values()),
                     "calls_n": len(eng.rec.rows), "api_calls": eng.rec.api_calls})
        print(rows[-1], flush=True)
    out = {"episodes": rows, "all_ok": bool(rows) and all(r["ok"] for r in rows),
           "api_calls": sum(r.get("api_calls", 0) for r in rows)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out


# ----------------------------------------------------------------------------- run
def guards(proj: float, todo: bool, what: str):
    led = CBR.ledger_total(LEDGER)
    if todo and led + 1.25 * proj > CEILING:
        raise SystemExit(f"{what} refused: ledger ${led:.2f} + 1.25 x ${proj:.2f} > ${CEILING}")
    tot = v45_total()
    if todo and tot + 1.25 * proj > V45_CAP:
        raise SystemExit(f"{what} refused: v45 total ${tot:.2f} + 1.25 x ${proj:.2f} > ${V45_CAP}")
    free = shutil.disk_usage("/").free
    if free < MIN_FREE:
        raise SystemExit(f"{what} refused: {free / 1e9:.2f} GB free on /")
    return led, tot


def pilot(a) -> dict:
    ok, why = CBR.registered()
    if not ok:
        raise SystemExit(f"not registered: {why}")
    j = ("rescue", "simple", N, CB1, G25, DEV_SEED)
    guards(1.8, not compact_path(j).exists(), "pilot")
    client = make_client(a.concurrency)
    st, fails = CBR.run([j], client, CEILING, 1, proc="S3-pilot", ledger=LEDGER)
    print(f"pilot: {st['ran']} run, {fails} failed; ledger ${CBR.ledger_total(LEDGER):.3f}", flush=True)
    return st


def run_block(stage: str, seeds: list, a) -> dict:
    """One or more seed blocks of a stage in one process (the rule is applied to the sum of their projections)."""
    ok, why = CBR.registered()
    if not ok:
        raise SystemExit(f"not registered: {why}")
    if not (OUT / "amendment_z0.ok").exists():
        raise SystemExit("amendment Z0 not marked as committed and pushed")
    if stage == "B":
        missing = [j for s in SEEDS for j in stage_jobs("A", s) if not compact_path(j).exists()]
        if missing:
            raise SystemExit(f"stage B waits for stage A ({len(missing)} episodes missing)")
    js = [j for seed in seeds for j in stage_jobs(stage, seed)]
    seed = ",".join(map(str, seeds))
    if a.models:
        js = [j for j in js if j[4] in a.models.split(",")]
    todo = [j for j in js if not compact_path(j).exists()]
    proj = block_projection(stage) * sum(1 for s in seeds if any(j[5] == s for j in todo))
    led, tot = guards(proj, bool(todo), f"stage {stage} block {seed}")
    print(f"registration {why[:12]}; stage {stage} block {seed}: {len(js)} episodes ({len(todo)} to run); ledger "
          f"${led:.3f}; projection ${proj:.2f}; v45 total ${tot:.2f}", flush=True)
    client = make_client(a.concurrency)
    st, fails = CBR.run(todo, client, CEILING, a.parallel, proc=f"S3-{stage}-{seed}", ledger=LEDGER)
    print(f"stage {stage} block {seed}: {st['ran']} run, {fails} failed; ledger ${CBR.ledger_total(LEDGER):.3f}",
          flush=True)
    return {"stage": stage, "seeds": seeds, "ran": st["ran"], "fails": fails}


def status():
    for st in ("A", "B"):
        for s in SEEDS:
            js = stage_jobs(st, s)
            print(f"stage {st} seed {s}: {sum(compact_path(j).exists() for j in js)} of {len(js)} episodes")
    s2 = [("rescue", w, N, a, m, s) for s in SEEDS for m in MODELS for w in WORLDS for a in S2_ARMS]
    print(f"S2 cells (T, H): {sum(compact_path(j).exists() for j in s2)} of {len(s2)}")
    print(f"ledger ${CBR.ledger_total(LEDGER):.3f}; v45 total ${v45_total():.3f}; "
          f"free {shutil.disk_usage('/').free / 1e9:.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "replay", "pilot", "run", "status"])
    ap.add_argument("--stage", choices=["A", "B"], default="A")
    ap.add_argument("--block", default="", help="held-out seed(s), comma-separated")
    ap.add_argument("--models", default="")
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=64)
    a = ap.parse_args()
    configure()
    if a.cmd == "dry":
        dry()
        return
    if a.cmd == "replay":
        r = replay()
        print("all_ok", r["all_ok"], "api_calls", r["api_calls"])
        return
    if a.cmd == "status":
        status()
        return
    lock = CBR.single_runner(SHM / "runner.lock")  # noqa: F841 - one spending process of this study at a time
    if a.cmd == "pilot":
        pilot(a)
        return
    seeds = [int(x) for x in a.block.split(",") if x]
    if not seeds or any(s not in SEEDS for s in seeds):
        raise SystemExit("--block must name held-out seeds of S3 (4500-4503)")
    run_block(a.stage, seeds, a)


if __name__ == "__main__":
    main()
