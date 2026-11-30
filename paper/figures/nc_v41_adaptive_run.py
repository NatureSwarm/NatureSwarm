#!/usr/bin/env python3
"""Runner of P-adaptive-mosaic (pre-registration registrations/prereg_adaptive_mosaic.md): one frozen adaptive Mosaic
(rescueenv/mosaic_adapt.py, 'mosaic-adapt-v1') against the coordinator, hand-made Mosaic, neighbour-only Mosaic with
fading, response-threshold drones and the routers, on new world seeds.

Conditions
  span   the span-of-control worlds (rescueenv/span.py), simple and complex, 8, 16, 32, 64 and 128 drones, the base
         network reaching every drone, the span study's engine settings; seeds 600, 601, 602
  std    the standard 8-drone missions rescue-clustered, rescue-misinfo, rescue-basefail, rescue-blackout; seeds 600-605
Arms
  adaptive      mosaic-adapt-v1
  hierarchy     the coordinator
  roost-v1      hand-made Mosaic (whole-network relay, no fading)
  con-f10       mosaic-11101-con-f10, the evolution study's 64-drone winner (neighbour-only relay, 10-tick fading)
  threshold2-v2 response-threshold drones
  router-v2     the frozen router
  router-obs    the observable router of round-3 control C1 (std only)
Models: Gemini 2.5 Flash-Lite (Google API; every condition); gpt-oss 20B (OpenRouter; span worlds; adaptive, hierarchy,
roost-v1, con-f10, threshold2-v2; descriptive replication).

Phases: arms whose calls the adaptive design or a router replays run first (phase 1: hierarchy, roost-v1, con-f10,
threshold2-v2, router-obs), then adaptive and router-v2 (phase 2), so that shared calls are served from the call cache
and the replayed episodes are identical (the cache share of every episode is stored and reported).

Storage: the disk of this machine is nearly full, so complete episodes (trace, choices, call rows, decision logs) go to
/dev/shm/v41_adaptive/episodes (outside git, packed at the end if space allows) and the call cache of new calls to
/dev/shm/v41_adaptive/cache/main.sqlite (reads also try the repository's call cache .cache/llm). A compact record of
every episode (scores, counts, router log summary, tokens, list price and API spend) is written to
experiments/nc/v41/adaptive_mosaic/episodes/<model>/<condition>/<arm>/s<seed>.json; the analysis reads only these.

Spend control (approved cap US$40): ledger experiments/nc/v41/adaptive_mosaic/spend.jsonl (one row per episode and per
connectivity call, with the API cost of uncached calls). No episode starts once ledger + reserves of the episodes in
flight + this episode's projection would pass US$39.00; no call is sent once the spend of this process plus the ledger
passes US$39.50.

  python3 scripts/nc_v41_adaptive_run.py dry                 # rule-based run of every condition and arm (no call)
  python3 scripts/nc_v41_adaptive_run.py project             # cost projection from the stored seeds 0-2
  python3 scripts/nc_v41_adaptive_run.py pilot               # development pilot on seeds 0-2 (registered)
  python3 scripts/nc_v41_adaptive_run.py run --phase 1 [--models ...] [--parallel 24]
  python3 scripts/nc_v41_adaptive_run.py run --phase 2
  python3 scripts/nc_v41_adaptive_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from glob import glob
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

OUT = ROOT / "experiments/nc/v41/adaptive_mosaic"
COMPACT = OUT / "episodes"
PILOT = OUT / "pilot"
LEDGER = OUT / "spend.jsonl"
SHM = Path(os.environ.get("V41_SHM", "/dev/shm/v41_adaptive"))
FULL = SHM / "episodes"
CACHE_DB = SHM / "cache" / "main.sqlite"
PROTOCOL = ROOT / "paper_nc/notes/prereg_adaptive_mosaic.md"
CAP, HARD, CALL_GUARD = 40.0, 39.0, 39.5

G25 = "gemini-2.5-flash-lite"
OSS = "or/openai/gpt-oss-20b"
WORLDS = ["simple", "complex"]
SIZES = [8, 16, 32, 64, 128]
MISSIONS = ["rescue-clustered", "rescue-misinfo", "rescue-basefail", "rescue-blackout"]
SPAN_SEEDS = [600, 601, 602]
STD_SEEDS = [600, 601, 602, 603, 604, 605]
SPAN_ARMS = ["hierarchy", "roost-v1", "con-f10", "threshold2-v2", "adaptive", "router-v2"]
STD_ARMS = ["hierarchy", "roost-v1", "con-f10", "threshold2-v2", "router-obs", "adaptive", "router-v2"]
OSS_ARMS = ["hierarchy", "roost-v1", "con-f10", "threshold2-v2", "adaptive"]
PHASE2 = ("adaptive", "router-v2")


# ----------------------------------------------------------------------------- jobs
def cond_name(kind: str, cond) -> str:
    return f"span-{cond[0]}-{cond[1]}" if kind == "span" else cond


def jobs(models=None) -> list:
    """(kind, condition, arm, model, seed) of every registered episode."""
    out = []
    for md in models or [G25, OSS]:
        if md == G25:
            out += [("span", (w, n), a, md, s) for w in WORLDS for n in SIZES for a in SPAN_ARMS for s in SPAN_SEEDS]
            out += [("std", m, a, md, s) for m in MISSIONS for a in STD_ARMS for s in STD_SEEDS]
        elif md == OSS:
            out += [("span", (w, n), a, md, s) for w in WORLDS for n in SIZES for a in OSS_ARMS for s in SPAN_SEEDS]
    return out


def pilot_jobs() -> list:
    """Registered development pilot (seeds 0-2, never held out): the adaptive design at 16 and 64 drones in the simple
    world and on rescue-basefail, then one replay check each (con-f10 at 16 drones and router-obs on rescue-basefail,
    seed 0), which must be served entirely from the call cache."""
    a = [("span", ("simple", n), "adaptive", G25, s) for n in (16, 64) for s in (0, 1, 2)]
    a += [("std", "rescue-basefail", "adaptive", G25, s) for s in (0, 1, 2)]
    b = [("span", ("simple", 16), "con-f10", G25, 0), ("std", "rescue-basefail", "router-obs", G25, 0)]
    return a + b


def rel(job) -> Path:
    kind, cond, arm, md, s = job
    return Path(md.replace("/", "_")) / cond_name(kind, cond) / arm / f"s{s}.json"


def compact_path(job, pilot=False) -> Path:
    return (PILOT if pilot else COMPACT) / rel(job)


def full_path(job, pilot=False) -> Path:
    return FULL / ("pilot" if pilot else "main") / rel(job)


# ----------------------------------------------------------------------------- building an episode
def build(job, engine):
    from natureswarm.rescueenv import fixes as FX
    from natureswarm.rescueenv import mosaic_adapt as MA
    from natureswarm.rescueenv import roost as RR
    from natureswarm.rescueenv import router as RT
    from natureswarm.rescueenv import router_obs as RO
    from natureswarm.rescueenv import span as SP
    from natureswarm.rescueenv.missions import ALL_MISSIONS, make as std_make
    from natureswarm.rescueenv.orgs import ORGS
    kind, cond, arm, md, s = job
    if kind == "span":
        w, n = cond
        if arm == "adaptive":
            return MA.make_span(w, n, MA.NAME, engine, s)
        if arm == "con-f10":
            return MA.make_con_f10(SP.span_config(w, n), engine, s)
        return SP.make(w, n, arm, engine, s)
    m = cond
    if arm == "adaptive":
        return MA.make(m, MA.NAME, engine, s)
    if arm == "con-f10":
        return MA.make_con_f10(ALL_MISSIONS[m], engine, s)
    if arm == "hierarchy":
        return std_make(m, ORGS["hierarchy"], engine, s)
    if arm == "roost-v1":
        return RR.make(m, "roost-v1", engine, s)
    if arm == "threshold2-v2":
        return FX.make(m, "threshold2-v2", engine, s)
    if arm == "router-v2":
        return RT.make(m, "router-v2", engine, s)
    if arm == "router-obs":
        return RO.make(m, "router-obs", engine, s)
    raise ValueError(arm)


def compact(job, res: dict, eng, wall: float) -> dict:
    kind, cond, arm, md, s = job
    rt = res.get("router") or {}
    rows = eng.rec.rows if getattr(eng, "rec", None) else []
    router = None
    if rt:
        if "per_drone" in rt:                     # router-obs and the adaptive design
            per = rt.get("per_drone") or {}
            reasons = sorted({r for v in per.values() for r in v[1]})
            router = {"drones_switched": len(per), "first_switch": rt.get("first_switch"),
                      "all_switched": rt.get("all_switched"), "alarm": rt.get("alarm"), "reasons": reasons,
                      "central_share": rt.get("central_share"), "adapt": rt.get("adapt"),
                      "switch_ticks": sorted(v[0] for v in per.values())}
        else:                                     # router-v2
            sw = rt.get("switches") or []
            router = {"drones_switched": len(eng_drones(res)) if sw else 0, "first_switch": sw[0][0] if sw else None,
                      "all_switched": sw[0][0] if sw else None, "reasons": sorted({r for x in sw for r in x[3]}),
                      "central_share": rt.get("central_share")}
    coord = [r for r in rows if r[2] == -1]
    return {"kind": kind, "cond": cond_name(kind, cond), "world": cond[0] if kind == "span" else cond,
            "n": cond[1] if kind == "span" else 8, "arm": arm, "model": md, "seed": s,
            "score": res["score"], "auc": res["auc"], "rescued": res["rescued"], "victims": res["victims"],
            "dead": res["dead"], "lost": res["lost"], "first_rescue": res["first_rescue"],
            "coverage": res["coverage"], "counts": res["counts"], "tasks": res["tasks"],
            "violations": res["audit"]["violations"], "router": router, "llm": eng.stats(),
            "api": ({"cost_usd": round(eng.rec.api_cost, 6), "calls": eng.rec.api_calls, "cached": eng.rec.cached}
                    if getattr(eng, "rec", None) else None),
            "calls": {"n": len(rows), "in_tok": int(sum(r[3] for r in rows)), "out_tok": int(sum(r[4] for r in rows)),
                      "coord_calls": len(coord), "coord_in_tok": int(sum(r[3] for r in coord)),
                      "truncated": int(sum(1 for r in rows if r[5] in ("MAX_TOKENS", "length")))},
            "wall_s": round(wall, 1)}


def eng_drones(res: dict) -> list:
    tr = res.get("trace") or []
    return list(range(len(tr[0]))) if tr else []


def episode(job, client, pilot=False, policy=None) -> dict:
    import nc_span_run as SR
    cp = compact_path(job, pilot)
    if policy is None and cp.exists():
        return json.loads(cp.read_text())
    kind, cond, arm, md, s = job
    st = SR.engine_settings("rescue", md)
    eng = SR.SpanEngine(client if policy is None else None, md, temperature=0.7, base_seed=s, policy=policy, **st)
    t0 = time.time()
    res = build(job, eng).run()
    rec = compact(job, res, eng, time.time() - t0)
    if policy is not None:
        return rec
    fp = full_path(job, pilot)
    try:
        fp.parent.mkdir(parents=True, exist_ok=True)
        full = {"job": [kind, list(cond) if kind == "span" else cond, arm, md, s], "result": res, "llm": eng.stats(),
                "engine": st, "calls": eng.rec.rows, "wall_s": rec["wall_s"]}
        fp.write_text(json.dumps(full, default=str))
        with open(fp.with_suffix(".logs.jsonl"), "w") as fh:
            for row in eng.samples:
                fh.write(json.dumps({"sample": True, **row}) + "\n")
            for row in eng.log:
                fh.write(json.dumps(row, default=str) + "\n")
    except OSError as e:                          # the full record is a convenience; the compact one is the data
        print("full record not written:", fp, e, flush=True)
    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(cp)
    return rec


# ----------------------------------------------------------------------------- projections from stored seeds 0-2
STORED_SPAN = {G25: "gemini-2.5-flash-lite", OSS: "or_openai_gpt-oss-20b"}
_PROJ = {}


def _mean_list(paths) -> float:
    v = []
    for p in paths:
        try:
            v.append(json.loads(Path(p).read_text())["llm"]["cost_usd"])
        except Exception:  # noqa: BLE001
            pass
    return float(np.mean(v)) if v else float("nan")


def projection(job) -> float:
    """List price of one episode: the mean of the stored episodes of the same design, size, world and model (seeds
    0-2); con-f10 from the stored contact-relay Mosaic of Study D (no fading) or the evolution study; the adaptive
    design and router-v2 as the design they replay."""
    kind, cond, arm, md, s = job
    key = (kind, cond, arm, md)
    if key in _PROJ:
        return _PROJ[key]
    base = {"adaptive": ("con-f10" if kind == "span" and cond[1] > 8 else ("hierarchy" if kind == "span" else "router-obs")),
            "router-v2": ("roost-v1" if kind == "span" and cond[1] >= 64 else ("hierarchy" if kind == "span" else "router-v2"))
            }.get(arm, arm)
    mdir = STORED_SPAN.get(md, md.replace("/", "_"))
    if kind == "span":
        w, n = cond
        if base == "con-f10":
            pats = [f"experiments/nc/info_load/span/rescue/{mdir}/{w}-{n}/*/s*.json"]
        else:
            pats = [f"experiments/nc/span/rescue/{mdir}/{w}-{n}/{base}/s*.json"]
    else:
        org = {"con-f10": "roost-v1"}.get(base, base)
        pats = [f"experiments/nc/rescue_robust/{mdir}/{cond}/{org}/s*.json",
                f"experiments/nc/design_confirm/rescue/{mdir}/{cond}/{org}/s*.json",
                f"experiments/nc/router_confirm/rescue/{mdir}/{cond}/{org}/s*.json",
                f"experiments/nc/round3_controls/c1_obs_router/{mdir}/{cond}/{org}/s*.json",
                f"experiments/nc/design_fixes/confirm_rescue/{mdir}/{cond}/{org}/s*.json",
                f"experiments/nc/design_dev/rescue/{mdir}/{cond}/{org}/s*.json"]
    files = [f for p in pats for f in glob(str(ROOT / p)) if not f.endswith(".logs.jsonl")]
    v = _mean_list(files)
    if not np.isfinite(v):
        v = 0.05 if kind == "std" else 0.3
    _PROJ[key] = v
    return v


def replay_factor(job) -> float:
    """Share of an episode's calls expected to be new: phase-2 episodes replay phase-1 calls (the adaptive design:
    the coordinator at 8 span drones, con-f10 from 16, router-obs on the standard missions; router-v2: the coordinator
    up to 32 span drones and hand-made Mosaic from 64), except router-v2 on the standard missions."""
    kind, cond, arm, md, s = job
    if arm not in PHASE2:
        return 1.0
    if arm == "router-v2" and kind == "std":
        return 1.0
    return 0.0


def cmd_project(a):
    js = [j for j in jobs() if not compact_path(j).exists()]
    tot, by = 0.0, {}
    for j in js:
        p = projection(j) * replay_factor(j)
        k = (j[3], j[0], j[2])
        by[k] = by.get(k, 0.0) + p
        tot += p
    for k, v in sorted(by.items()):
        print(f"{k[0]:26s} {k[1]:5s} {k[2]:14s} US${v:7.3f}")
    print(f"projected list price of {len(js)} episodes to run (replays in phase 2 counted as cached): US${tot:.2f}; "
          f"ledger so far US${spent():.3f}")


# ----------------------------------------------------------------------------- spend control
def ledger_rows() -> list:
    if not LEDGER.exists():
        return []
    return [json.loads(x) for x in LEDGER.read_text().splitlines() if x.strip()]


def spent() -> float:
    return float(sum(r.get("api_usd", 0.0) for r in ledger_rows()))


_LL = threading.Lock()


def ledger_add(row: dict):
    with _LL:
        OUT.mkdir(parents=True, exist_ok=True)
        with open(LEDGER, "a") as fh:
            fh.write(json.dumps(row) + "\n")


class Guarded:
    """Client wrapper: no call is sent once the ledger at start plus this process's API spend passes CALL_GUARD."""

    def __init__(self, client, base: float):
        self.client, self.stats, self.base = client, client.stats, base

    def generate(self, model, user, system=None, **kw):
        live = self.stats.snapshot()["total"].get("api_cost_usd", 0.0)
        if self.base + live > CALL_GUARD:
            raise RuntimeError(f"spend guard: US${self.base + live:.2f} > US${CALL_GUARD}")
        return self.client.generate(model, user, system, **kw)


def make_client(concurrency: int):
    from nc_evo_methods_run import CompactClient
    os.environ["OPENROUTER_API_KEY"] = "proxy-injected"
    CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
    return CompactClient(CACHE_DB, max_concurrency=concurrency, timeout_s=180, max_retries=30,
                         cache_dir=str(ROOT / ".cache/llm"))


def registered() -> tuple:
    import subprocess

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if not PROTOCOL.exists():
        return False, f"{PROTOCOL.name} does not exist"
    r = str(PROTOCOL.relative_to(ROOT))
    if not git("ls-files", r):
        return False, f"{PROTOCOL.name} is not committed"
    first = git("log", "--diff-filter=A", "--format=%H", "--", r).splitlines()
    if not first or not git("branch", "-r", "--contains", first[-1]):
        return False, f"the commit of {PROTOCOL.name} is not on the remote"
    return True, first[-1]


def run_jobs(js: list, a, pilot=False, tag="main"):
    ok_reg, why = registered()
    if not ok_reg:
        raise SystemExit(f"not registered: {why}")
    left = [j for j in js if not compact_path(j, pilot).exists()]
    print(f"{tag}: {len(js)} episodes, {len(js) - len(left)} stored, {len(left)} to run", flush=True)
    if not left:
        return
    base = spent()
    client = Guarded(make_client(a.concurrency), base)
    lk = threading.Lock()
    state = {"reserved": 0.0, "paid": 0.0}
    stop = threading.Event()
    left.sort(key=lambda j: -(j[1][1] if j[0] == "span" else 8))      # largest teams first

    def one(j):
        if stop.is_set():
            return None
        p = projection(j) * max(replay_factor(j), 0.1)
        with lk:
            if base + state["paid"] + state["reserved"] + p > HARD:
                stop.set()
                return None
            state["reserved"] += p
        try:
            r = episode(j, client, pilot)
        except Exception:
            with lk:
                state["reserved"] -= p
            raise
        cost = (r.get("api") or {}).get("cost_usd", 0.0)
        with lk:
            state["reserved"] -= p
            state["paid"] += cost
        ledger_add({"row": "episode", "tag": tag, "job": str(rel(j)), "api_usd": cost,
                    "list_usd": r["llm"].get("cost_usd", 0.0), "api_calls": (r.get("api") or {}).get("calls"),
                    "cached": (r.get("api") or {}).get("cached"), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        return r

    t0, done, failed, skipped = time.time(), 0, 0, 0
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(one, j): j for j in left}
        for f in as_completed(futs):
            j = futs[f]
            try:
                r = f.result()
                if r is None:
                    skipped += 1
                    continue
                done += 1
                api = r.get("api") or {}
                print(f"[{done}/{len(left)}] {time.time() - t0:.0f}s {rel(j)} score={r['score']:.3f} "
                      f"calls={r['calls']['n']} cached={api.get('cached')} api=${api.get('cost_usd', 0):.4f} "
                      f"total=${base + state['paid']:.3f}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAILED", rel(j), type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
    tot = client.stats.snapshot()["total"]
    print(f"{tag}: done {done}, failed {failed}, not started (cap) {skipped}, {time.time() - t0:.0f}s; ledger "
          f"US${spent():.3f}; llm {json.dumps(tot)}", flush=True)


def cmd_run(a):
    models = a.models.split(",") if a.models else None
    js = jobs(models)
    js = [j for j in js if (j[2] in PHASE2) == (a.phase == 2)]
    if a.kind:
        js = [j for j in js if j[0] == a.kind]
    run_jobs(js, a, tag=f"phase{a.phase}")


def cmd_pilot(a):
    js = pilot_jobs()
    run_jobs(js[:-2], a, pilot=True, tag="pilot")
    run_jobs(js[-2:], a, pilot=True, tag="pilot-replay")


def cmd_connect(a):
    ok_reg, why = registered()
    if not ok_reg:
        raise SystemExit(f"not registered: {why}")
    c = make_client(2)
    for md in (G25, OSS):
        r = c.generate(md, "Reply with the single word OK.", None, temperature=0.0, seed=int(time.time()) % 100000,
                       max_output_tokens=400, thinking=0 if md == G25 else "low")
        print(md, repr(r.text[:40]), r.cached, round(r.cost_usd, 6))
        ledger_add({"row": "connect", "tag": "connect", "job": md, "api_usd": 0.0 if r.cached else float(r.cost_usd),
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")})


# ----------------------------------------------------------------------------- dry run
def cmd_dry(a):
    """Every condition and arm at seed 600 with a rule-based policy (random decisions, readable orders): no call."""
    import re
    from natureswarm.rescueenv.run import random_policy
    rows = {}

    def pol(d, rng):
        out = random_policy(d, rng)
        for i in re.findall(r"^DRONE (\d+): <option number>", d.prompt, flags=re.M):
            out[f"drone{i}"] = rng.randint(1, d.n_options)
        return out
    seen = set()
    for j in jobs([G25]):
        kind, cond, arm, md, s = j
        if s != 600 or (kind, cond, arm) in seen:
            continue
        seen.add((kind, cond, arm))
        t0 = time.time()
        r = episode(j, None, policy=pol)
        rows[str(rel(j).parent)] = {"score": r["score"], "decisions": r["counts"].get("decisions"),
                                    "violations": r["violations"], "router": r["router"],
                                    "wall_s": round(time.time() - t0, 1)}
        print(rel(j).parent, rows[str(rel(j).parent)], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dry_run.json").write_text(json.dumps(rows, indent=1, default=str))
    bad = [k for k, v in rows.items() if v["violations"]]
    print(f"dry run: {len(rows)} condition-arm pairs, provenance violations in {len(bad)}")


def cmd_status(a):
    js = jobs()
    have = [j for j in js if compact_path(j).exists()]
    print(f"{len(have)} of {len(js)} episodes stored; ledger US${spent():.3f} (cap US${CAP})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "project", "pilot", "connect", "run", "status"])
    ap.add_argument("--phase", type=int, default=1, choices=[1, 2])
    ap.add_argument("--models", default="")
    ap.add_argument("--kind", default="", choices=["", "span", "std"])
    ap.add_argument("--parallel", type=int, default=24)
    ap.add_argument("--concurrency", type=int, default=160)
    a = ap.parse_args()
    {"dry": cmd_dry, "project": cmd_project, "pilot": cmd_pilot, "connect": cmd_connect, "run": cmd_run,
     "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
