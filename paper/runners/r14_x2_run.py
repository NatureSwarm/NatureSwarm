#!/usr/bin/env python3
"""Runner of round-14 experiment X-2 (registration registrations/prereg_r14_x2.md): one frozen NatureSwarm in the
RescueEnv comparisons that earlier ran with other settings, a sensitivity sweep of its three parameters, and a small
NatureEnv check of the version without its two additions.

Parts and arms (designs: rescueenv/r14_x2.py, natureenv/r14_x2.py; everything else is existing code, unchanged)
  span    district worlds (rescueenv/span.py) simple and complex, turn-based, the base network reaching every drone
            scale    8, 32, 128 drones: hierarchy (coordinator), threshold2-v2 (response-threshold drones),
                     frozen (mosaic-11101-con-f10), con-f0 (the earlier scale study's setting: no fading)
            fade     32, 128 drones: frozen-f5, frozen-f20
            switch   8 drones: frozen-coord; 16 drones: hierarchy, frozen, frozen-coord-i17
  std     the 8-drone missions rescue-clustered, rescue-basefail, rescue-blackout, rescue-misinfo: hierarchy, frozen,
          roost-v1 (whole-network relay, the earlier setting), frozen-coord, adapt-v1 (mosaic-adapt-v1, the earlier
          NatureSwarm with a coordinator), frozen-coord-s3, frozen-coord-s12
  nature  the 24 NatureEnv missions, Gemini 2.5 Flash-Lite: hierarchy, roost-v3; roost-v3-plain on the 12 nest-site and
          migration missions; solitary, bee, board on the 6 foraging missions (the scale of the foraging score)
Models: gemini-2.5-flash-lite and gemini-3.1-flash-lite (Gemini API), temperature 0.7, the engine settings of the earlier
studies (RescueEnv: scripts/nc_span_run.py engine_settings; NatureEnv: scripts/nc_design_run.py nature_episode).
Seeds (no earlier study used them, and nothing was simulated on them before the registration): span 142010-142019
(fade arms on 142010-142017), std 142110-142121, nature 142210-142217. Development seeds: 142900-142902 (dry run and
smoke test) and, for the rule-based `fake` grid, the registered seed plus 700; never analysed.

Order of a run: stage 1 the cheap cells (std, nature, span with 8 and 16 drones) in five phases, one after the other,
so that an arm that starts under the coordinator replays the coordinator's calls from this study's call cache and two
arms never race for the same call (phase 1 the arms that share no call with another arm; 2 frozen-coord and
frozen-coord-i17; 3 adapt-v1; 4 frozen-coord-s3; 5 frozen-coord-s12); stage 2 the span cells with 32 and 128 drones,
one seed block at a time in seed order. A block starts only if the ledger plus the block's projection stays within the
cap, so a cap stop leaves whole seeds missing, never half a seed.

Output: experiments/r14/x2/episodes/<part>/<model>/<cell>/<arm>/s<seed>.json, one file per episode (an existing file
is never rerun), decision logs next to them (*.logs.jsonl, not tracked by git); smoke episodes under
experiments/r14/x2/smoke/. Call cache of this study only: experiments/r14/x2/.cache/calls.sqlite (the repository's
call cache is neither read nor written). Ledger: experiments/r14/x2/spend.jsonl, one row per episode, per failed
attempt and per process heartbeat; the spend of a process is the larger of its episode rows and its last heartbeat, so
an episode cut short by a crash is still counted. Cap US$150: no episode starts once ledger + reserves in flight + its
own projection would pass US$147; no call is sent once the ledger at start plus this process's spend passes US$149.
The smoke test has its own limit of US$2.

  python3 scripts/r14_x2_run.py plan                 # episode counts and the projected spend
  python3 scripts/r14_x2_run.py dry                  # rule-based run of every cell and arm, identity checks; no call
  python3 scripts/r14_x2_run.py smoke                # four episodes on a development seed (under US$2)
  python3 scripts/r14_x2_run.py run [--stage 1|2] [--parallel 10] [--concurrency 48]
                                                     # refuses until the registration is committed with the line
                                                     # 'Status: registered' and the frozen files match its hashes
  python3 scripts/r14_x2_run.py status
  python3 scripts/r14_x2_run.py hashes               # SHA-256 of the frozen files, as the registration lists them
  python3 scripts/r14_x2_run.py fake --out DIR       # the registered grid with a rule-based policy (tests the analysis)
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

OUT = ROOT / "experiments/r14/x2"
LEDGER = OUT / "spend.jsonl"
CACHE_DB = OUT / ".cache" / "calls.sqlite"
PROTOCOL = ROOT / "paper_nc/notes/prereg_r14_x2.md"
CAP, HARD, CALL_GUARD = 150.0, 147.0, 149.0
SMOKE_CAP = 2.0
MIN_FREE = 1.5e9                      # bytes of free disk below which decision logs are not written

G25, G31 = "gemini-2.5-flash-lite", "gemini-3.1-flash-lite"
MODELS = [G25, G31]
WORLDS = ["simple", "complex"]
SCALE_SIZES = [8, 32, 128]
SCALE_ARMS = ["hierarchy", "threshold2-v2", "frozen", "con-f0"]
SCALE_SEEDS = list(range(142010, 142020))
FADE_SIZES = [32, 128]
FADE_ARMS = ["frozen-f5", "frozen-f20"]
FADE_SEEDS = SCALE_SEEDS[:8]
SWITCH_ARMS = {8: ["frozen-coord"], 16: ["hierarchy", "frozen", "frozen-coord-i17"]}
MISSIONS = ["rescue-clustered", "rescue-basefail", "rescue-blackout", "rescue-misinfo"]
STD_ARMS = ["hierarchy", "frozen", "roost-v1", "frozen-coord", "adapt-v1", "frozen-coord-s3", "frozen-coord-s12"]
STD_SEEDS = list(range(142110, 142122))
NATURE_MODEL = G25
NATURE_SEEDS = list(range(142210, 142218))
NATURE_REF = ["solitary", "bee", "board"]          # with hierarchy: the designs that set the scale of the foraging score
DEV_SEEDS = [142900, 142901, 142902]
FAKE_SHIFT = 700                      # the rule-based `fake` grid simulates the worlds of seed + 700, not the test worlds
PHASE = {"frozen-coord": 2, "frozen-coord-i17": 2, "adapt-v1": 3, "frozen-coord-s3": 4, "frozen-coord-s12": 5}
FROZEN_FILES = ["rescueenv/r14_x2.py", "natureenv/r14_x2.py", "scripts/r14_x2_run.py", "scripts/r14_x2.py",
                "tests/test_r14_x2.py", "rescueenv/mosaic_adapt.py", "rescueenv/router_obs.py", "rescueenv/router.py",
                "rescueenv/roost.py", "rescueenv/evo_regimes.py", "rescueenv/span.py", "rescueenv/mission.py",
                "rescueenv/fixes.py", "rescueenv/world.py", "rescueenv/missions.py", "rescueenv/orgs.py",
                "natureenv/roost.py", "natureenv/common.py", "natureenv/missions.py", "natureenv/nest.py",
                "natureenv/forage.py", "natureenv/migrate.py", "marsi/llm.py", "scripts/nc_span_run.py",
                "scripts/nc_v41_adaptive_run.py", "scripts/nc_evo_methods_run.py"]


# ----------------------------------------------------------------------------- jobs: (part, cell, arm, model, seed)
def nature_missions() -> dict:
    from natureswarm.natureenv.missions import MISSIONS as NM
    return {m: fam for m, (fam, _) in NM.items()}


def nature_arms(family: str) -> list:
    arms = ["hierarchy", "roost-v3"]
    if family in ("nest", "migrate"):
        arms.append("roost-v3-plain")
    if family == "forage":
        arms += NATURE_REF
    return arms


def span_jobs(seeds=None, fade_seeds=None, models=None) -> list:
    seeds = SCALE_SEEDS if seeds is None else seeds
    fade_seeds = FADE_SEEDS if fade_seeds is None else fade_seeds
    out = []
    for md in models or MODELS:
        for w in WORLDS:
            for s in seeds:
                out += [("span", (w, n), a, md, s) for n in SCALE_SIZES for a in SCALE_ARMS]
                out += [("span", (w, n), a, md, s) for n, arms in SWITCH_ARMS.items() for a in arms]
            for s in fade_seeds:
                out += [("span", (w, n), a, md, s) for n in FADE_SIZES for a in FADE_ARMS]
    return out


def std_jobs(seeds=None, models=None) -> list:
    return [("std", m, a, md, s) for md in models or MODELS for m in MISSIONS for a in STD_ARMS
            for s in (STD_SEEDS if seeds is None else seeds)]


def nature_jobs(seeds=None) -> list:
    return [("nature", m, a, NATURE_MODEL, s) for m, fam in nature_missions().items() for a in nature_arms(fam)
            for s in (NATURE_SEEDS if seeds is None else seeds)]


def jobs() -> list:
    """Every registered episode."""
    return span_jobs() + std_jobs() + nature_jobs()


def stage_of(job) -> int:
    """1: the cheap cells (std, nature, span with 8 and 16 drones); 2: span with 32 and 128 drones."""
    return 2 if job[0] == "span" and job[1][1] >= 32 else 1


def phase_of(job) -> int:
    return PHASE.get(job[2], 1)


def smoke_jobs() -> list:
    s = DEV_SEEDS[0]
    return [("span", ("simple", 128), "frozen", G31, s),            # the costliest kind of cell
            ("span", ("complex", 128), "con-f0", G25, s),           # the earlier setting, the other model and world
            ("std", "rescue-basefail", "frozen-coord", G25, s),     # the new class: the switch on a silent base
            ("nature", "nest-k7-loss", "roost-v3-plain", G25, s)]   # NatureEnv without the two additions


def cell_name(job) -> str:
    return f"{job[1][0]}-{job[1][1]}" if job[0] == "span" else job[1]


def rel(job) -> Path:
    part, cell, arm, md, s = job
    return Path(part) / md.replace("/", "_") / cell_name(job) / arm / f"s{s}.json"


def out_path(job, root: Path = None) -> Path:
    return (root or OUT / "episodes") / rel(job)


def job_id(job) -> str:
    return str(rel(job).with_suffix(""))


# ----------------------------------------------------------------------------- building an episode
def swarm_fade(arm: str):
    """Fading (time steps) of an arm that is NatureSwarm without a coordinator and with relay between neighbours."""
    return {"frozen": 10, "con-f0": 0, "frozen-f5": 5, "frozen-f20": 20}.get(arm)


def coord_spec(arm: str):
    from natureswarm.rescueenv import r14_x2 as X
    return {"frozen-coord": X.SPEC, "frozen-coord-i5": X.coord_spec(scale_orders=5),
            "frozen-coord-i17": X.coord_spec(scale_orders=17), "frozen-coord-s3": X.coord_spec(silence=3),
            "frozen-coord-s12": X.coord_spec(silence=12)}.get(arm)


def build_rescue(job, engine):
    from natureswarm.rescueenv import fixes as FX
    from natureswarm.rescueenv import mosaic_adapt as MA
    from natureswarm.rescueenv import r14_x2 as X
    from natureswarm.rescueenv import roost as RR
    from natureswarm.rescueenv import span as SP
    from natureswarm.rescueenv.missions import make as std_make
    from natureswarm.rescueenv.orgs import ORGS
    part, cell, arm, md, s = job
    fade, cs = swarm_fade(arm), coord_spec(arm)
    if part == "span":
        w, n = cell
        if fade is not None:
            return X.make_swarm_span(w, n, engine, s, fade)
        if cs is not None:
            return X.make_coord_span(w, n, engine, s, cs)
        if arm in ("hierarchy", "threshold2-v2"):
            return SP.make(w, n, arm, engine, s)
        raise ValueError(arm)
    if fade is not None:
        return X.make_swarm(cell, engine, s, fade)
    if cs is not None:
        return X.make_coord(cell, engine, s, cs)
    if arm == "hierarchy":
        return std_make(cell, ORGS["hierarchy"], engine, s)
    if arm == "roost-v1":
        return RR.make(cell, "roost-v1", engine, s)
    if arm == "adapt-v1":
        return MA.make(cell, MA.NAME, engine, s)
    if arm == "threshold2-v2":
        return FX.make(cell, "threshold2-v2", engine, s)
    raise ValueError(arm)


def free_bytes() -> float:
    try:
        return float(shutil.disk_usage(OUT if OUT.exists() else ROOT).free)
    except OSError:
        return float("inf")


def write_record(p: Path, rec: dict, log_rows=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    if log_rows is not None and free_bytes() > MIN_FREE:
        with open(p.with_suffix(".logs.jsonl"), "w") as fh:
            for row in log_rows:
                fh.write(json.dumps(row, default=str) + "\n")
    tmp.rename(p)


def episode_rescue(job, client, root: Path = None, policy=None, keep: bool = False) -> dict:
    """One RescueEnv episode through the span runner's engine (SpanEngine, engine_settings) and the compact record of
    scripts/nc_v41_adaptive_run.py, with the complete result added. `keep`: return the result without storing it."""
    import nc_span_run as SR
    import nc_v41_adaptive_run as AR
    p = out_path(job, root)
    if not keep and p.exists():
        return json.loads(p.read_text())
    part, cell, arm, md, s = job
    st = SR.engine_settings("rescue", md)
    eng = SR.SpanEngine(client if policy is None else None, md, temperature=0.7, base_seed=s, policy=policy, **st)
    t0 = time.time()
    try:
        res = build_rescue(job, eng).run()
    except Exception:
        if eng.rec is not None:
            ledger_add({"row": "failed_attempt", "job": job_id(job), "api_usd": round(eng.rec.api_cost, 6),
                        "api_calls": eng.rec.api_calls})
        raise
    rec = AR.compact((part, cell, arm, md, s), res, eng, time.time() - t0)
    rec.update({"part": part, "engine": st, "result": res, "call_rows": eng.rec.rows if eng.rec else []})
    if keep:
        return rec
    logs = [{"sample": True, **row} for row in eng.samples] + list(eng.log)
    write_record(p, rec, logs)
    return rec


class Spend:
    """Per-episode client wrapper: counts uncached calls and their cost (changes nothing about the calls)."""

    def __init__(self, client):
        self.client, self.stats = client, client.stats
        self.api_cost, self.api_calls, self.cached = 0.0, 0, 0
        self._lock = threading.Lock()

    def generate(self, model, user, system=None, **kw):
        r = self.client.generate(model, user, system, **kw)
        with self._lock:
            if r.cached:
                self.cached += 1
            else:
                self.api_calls += 1
                self.api_cost += float(r.cost_usd)
        return r


def build_nature(job, engine, opp):
    from natureswarm.natureenv import r14_x2 as NX
    from natureswarm.natureenv import roost as NR
    from natureswarm.natureenv.common import ORGS
    from natureswarm.natureenv.missions import make as std_make
    part, mission, arm, md, s = job
    if arm == "roost-v3-plain":
        return NX.make(mission, engine, s, opp_engine=opp)
    if arm in NR.VERSIONS:
        return NR.make(mission, arm, engine, s, opp_engine=opp)
    return std_make(mission, ORGS[arm], engine, s, opp_engine=opp)


def episode_nature(job, client, root: Path = None, policy=None, keep: bool = False) -> dict:
    """One NatureEnv episode with the settings and record of scripts/nc_design_run.py nature_episode (temperature 0.7,
    350-token replies, the model's default reasoning; the rival colony of a competition mission has its own engine)."""
    from natureswarm.natureenv.common import DecisionEngine
    from natureswarm.natureenv.missions import spec
    from natureswarm.natureenv.run import default_thinking
    p = out_path(job, root)
    if not keep and p.exists():
        return json.loads(p.read_text())
    part, mission, arm, md, s = job
    spend = Spend(client) if policy is None else None
    th = default_thinking(md)
    eng = DecisionEngine(spend, md, temperature=0.7, base_seed=s, thinking=th, max_output_tokens=350, workers=16,
                         policy=policy)
    fam = spec(mission)[0]
    opp = None
    if fam == "compete":
        opp = DecisionEngine(spend, md, temperature=0.7, base_seed=s + 7919, thinking=th, max_output_tokens=350,
                             policy=policy)
    t0 = time.time()
    try:
        res = build_nature(job, eng, opp).run()
    except Exception:
        if spend is not None:
            ledger_add({"row": "failed_attempt", "job": job_id(job), "api_usd": round(spend.api_cost, 6),
                        "api_calls": spend.api_calls})
        raise
    st = eng.stats()
    if opp is not None:
        st["rival"] = opp.stats()
    rec = {"part": "nature", "mission": mission, "family": fam, "org": arm, "arm": arm, "model": md, "seed": s,
           "result": res, "llm": st,
           "api": ({"cost_usd": round(spend.api_cost, 6), "calls": spend.api_calls, "cached": spend.cached}
                   if spend is not None else None), "wall_s": round(time.time() - t0, 1)}
    if keep:
        return rec
    write_record(p, rec, eng.log)
    return rec


def episode(job, client, root: Path = None, policy=None, keep: bool = False) -> dict:
    return (episode_nature if job[0] == "nature" else episode_rescue)(job, client, root, policy, keep)


def score_of(rec: dict):
    if rec.get("part") == "nature":
        r = rec["result"]
        return r.get("score") if r.get("score") is not None else r.get("share")
    return rec.get("score")


# ----------------------------------------------------------------------------- projections (list price per episode)
# Means of stored episodes of the same design, size and model (experiments/nc/span, info_load, v41, e1_onehop,
# design_confirm; Gemini 2.5 Flash-Lite and Gemini 3.1 Flash-Lite), rounded up; the registration, section 8, gives the
# table with the measured smoke-test episodes next to it.
P_SPAN = {
    "coord": {G25: {8: 0.0035, 16: 0.007, 32: 0.013, 128: 0.052}, G31: {8: 0.0085, 16: 0.016, 32: 0.029, 128: 0.108}},
    "thresh": {G25: {8: 0.011, 16: 0.022, 32: 0.043, 128: 0.172}, G31: {8: 0.028, 16: 0.060, 32: 0.115, 128: 0.468}},
    "swarm": {G25: {8: 0.013, 16: 0.027, 32: 0.056, 128: 0.250}, G31: {8: 0.032, 16: 0.069, 32: 0.148, 128: 0.630}},
}
P_STD = {"coord": {G25: 0.004, G31: 0.011}, "swarm": {G25: 0.015, G31: 0.039}}
P_NATURE = {"hierarchy": {"nest": 0.0027, "forage": 0.0020, "compete": 0.0023, "migrate": 0.0008},
            "roost": {"nest": 0.0131, "forage": 0.0041, "compete": 0.0047, "migrate": 0.0067},
            "ref": {"nest": 0.0150, "forage": 0.0050, "compete": 0.0050, "migrate": 0.0080}}


def projection(job) -> float:
    """Projected list price (US$) of one episode with no call served from the cache."""
    part, cell, arm, md, s = job
    if part == "nature":
        fam = nature_missions()[cell]
        kind = "hierarchy" if arm == "hierarchy" else ("roost" if arm.startswith("roost") else "ref")
        return P_NATURE[kind][fam] * (2.6 if md == G31 else 1.0)
    kind = "coord" if arm == "hierarchy" else ("thresh" if arm == "threshold2-v2" else "swarm")
    if part == "std":
        return P_STD[kind][md]
    return P_SPAN[kind][md][cell[1]]


def expected_new(job) -> float:
    """Projected API spend: arms that start under the coordinator replay its calls from the cache until they switch.
    frozen-coord with 8 district drones and frozen-coord-i17 with 16 stay under the coordinator unless half of a
    reply cannot be used; on the 8-drone missions about half of an episode is replayed."""
    part, cell, arm, md, s = job
    if arm in ("frozen-coord", "frozen-coord-i17") and part == "span":
        return 0.25 * projection(job)
    if arm in PHASE and part == "std":
        return 0.7 * projection(job)
    return projection(job)


# ----------------------------------------------------------------------------- ledger and spend control
_LL = threading.Lock()
PROC = f"{os.getpid()}-{int(time.time())}"


def ledger_rows() -> list:
    if not LEDGER.exists():
        return []
    out = []
    for x in LEDGER.read_text().splitlines():
        if x.strip():
            try:
                out.append(json.loads(x))
            except ValueError:
                pass
    return out


def ledger_add(row: dict):
    with _LL:
        OUT.mkdir(parents=True, exist_ok=True)
        with open(LEDGER, "a") as fh:
            fh.write(json.dumps(dict(row, proc=PROC, time=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")


def spent(tag: str = None) -> float:
    """API spend (US$) in the ledger: per process, the larger of the sum of its episode and failed-attempt rows and
    its last heartbeat (every uncached call the process paid for, also those of an episode cut short)."""
    rows, beat = {}, {}
    for r in ledger_rows():
        if tag is not None and r.get("tag") != tag:
            continue
        pr = r.get("proc", "")
        if r.get("row") in ("episode", "failed_attempt"):
            rows[pr] = rows.get(pr, 0.0) + float(r.get("api_usd", 0.0))
        elif r.get("row") == "heartbeat":
            beat[pr] = max(beat.get(pr, 0.0), float(r.get("api_usd", 0.0)))
    return float(sum(max(rows.get(p, 0.0), beat.get(p, 0.0)) for p in set(rows) | set(beat)))


class Guarded:
    """Client wrapper: no call is sent once the ledger at start plus this process's API spend passes the guard."""

    def __init__(self, client, base: float, guard: float):
        self.client, self.stats, self.base, self.guard = client, client.stats, base, guard

    def live(self) -> float:
        return float(self.stats.snapshot()["total"].get("api_cost_usd", 0.0))

    def generate(self, model, user, system=None, **kw):
        live = self.live()
        if self.base + live > self.guard:
            raise RuntimeError(f"spend guard: US${self.base + live:.2f} > US${self.guard}")
        return self.client.generate(model, user, system, **kw)


def make_client(concurrency: int):
    """The Gemini client of the earlier studies with this study's own call cache (one SQLite file; the repository's
    call cache is not used, so every call on a test seed is a new call of this study)."""
    from nc_evo_methods_run import CompactClient
    os.environ.setdefault("GEMINI_API_KEY", "placeholder")       # the network proxy injects the real key
    CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
    return CompactClient(CACHE_DB, max_concurrency=concurrency, timeout_s=180, max_retries=30, cache_dir=None)


def sha256(f: str) -> str:
    return hashlib.sha256((ROOT / f).read_bytes()).hexdigest()


def frozen_ok() -> tuple:
    """The frozen files have the hashes that the registration lists (for a file listed twice, the last entry: an
    amendment lists the new hash)."""
    if not PROTOCOL.exists():
        return False, f"{PROTOCOL.name} does not exist"
    rows = re.findall(r"\| `?([\w/.]+\.py)`? \| `?([0-9a-f]{64})`? \|", PROTOCOL.read_text())
    for f in FROZEN_FILES:
        listed = [h for g, h in rows if g == f]
        if not listed:
            return False, f"{f} has no hash in {PROTOCOL.name}"
        if sha256(f) != listed[-1]:
            return False, f"{f} differs from the hash in {PROTOCOL.name} (an amendment must list the new hash)"
    return True, f"{len(FROZEN_FILES)} frozen files match"


def registered() -> tuple:
    """The registration must be committed with the status line 'Status: registered', and the frozen files must have
    the hashes it lists."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    ok, why = frozen_ok()
    if not ok:
        return False, why
    r = str(PROTOCOL.relative_to(ROOT))
    if not git("ls-files", r) or not git("log", "--diff-filter=A", "--format=%H", "--", r):
        return False, f"{PROTOCOL.name} is not committed"
    if git("status", "--porcelain", "--", r):
        return False, f"{PROTOCOL.name} has uncommitted changes"
    if not re.search(r"^\**Status: registered", PROTOCOL.read_text(), flags=re.M):
        return False, (f"{PROTOCOL.name} is a draft: its status line must read 'Status: registered' (work-in-progress "
                       "commits of the repository can hold a draft, so a commit alone does not register it)")
    return True, git("log", "-1", "--format=%H", "--", r)


def run_pool(js: list, client, a, tag: str, root: Path, limit: float, base: float, state: dict) -> dict:
    """Run episodes in parallel threads; an episode starts only if ledger + paid + reserves + its projection <= limit."""
    left = [j for j in js if not out_path(j, root).exists()]
    print(f"{tag}: {len(js)} episodes, {len(js) - len(left)} stored, {len(left)} to run", flush=True)
    if not left:
        return {"done": 0, "failed": 0, "skipped": 0}
    lk = threading.Lock()
    stop = threading.Event()
    left.sort(key=lambda j: -projection(j))                      # the largest episodes first

    def one(j):
        if stop.is_set():
            return None
        p = expected_new(j)
        with lk:
            if base + state["paid"] + state["reserved"] + p > limit:
                stop.set()
                return None
            state["reserved"] += p
        try:
            r = episode(j, client, root)
        finally:
            with lk:
                state["reserved"] -= p
        cost = float((r.get("api") or {}).get("cost_usd", 0.0))
        with lk:
            state["paid"] += cost
        ledger_add({"row": "episode", "tag": tag, "job": job_id(j), "api_usd": cost,
                    "list_usd": r["llm"].get("cost_usd", 0.0), "api_calls": (r.get("api") or {}).get("calls"),
                    "cached": (r.get("api") or {}).get("cached"), "wall_s": r.get("wall_s")})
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
                sc = score_of(r)
                print(f"[{tag} {done}/{len(left)}] {time.time() - t0:.0f}s {job_id(j)} score={sc if sc is None else round(sc, 3)} "
                      f"calls={r['llm'].get('calls')} cached={api.get('cached')} api=${api.get('cost_usd', 0):.4f} "
                      f"wall={r.get('wall_s')}s total=${base + state['paid']:.3f}", flush=True)
            except Exception as e:  # noqa: BLE001 - report and continue; the episode is retried on the next run
                failed += 1
                print("FAILED", job_id(j), type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
            ledger_add({"row": "heartbeat", "tag": tag, "api_usd": round(client.live(), 6)})
    print(f"{tag}: done {done}, failed {failed}, not started (cap) {skipped}, {time.time() - t0:.0f}s; ledger "
          f"US${spent():.3f}", flush=True)
    return {"done": done, "failed": failed, "skipped": skipped}


def start_heartbeat(client, tag: str, every: float = 30.0) -> threading.Event:
    stop = threading.Event()

    def beat():
        last = -1.0
        while not stop.wait(every):
            v = round(client.live(), 6)
            if v != last:
                ledger_add({"row": "heartbeat", "tag": tag, "api_usd": v})
                last = v
    threading.Thread(target=beat, daemon=True).start()
    return stop


# ----------------------------------------------------------------------------- commands
def cmd_run(a):
    ok, why = registered()
    if not ok:
        raise SystemExit(f"not registered: {why}")
    base = spent()
    client = Guarded(make_client(a.concurrency), base, CALL_GUARD)
    state = {"paid": 0.0, "reserved": 0.0}
    hb = start_heartbeat(client, "main")
    root = OUT / "episodes"
    try:
        js = jobs()
        if a.stage in (0, 1):
            for ph in (1, 2, 3, 4, 5):                            # arms that replay the coordinator's calls come after it
                run_pool([j for j in js if stage_of(j) == 1 and phase_of(j) == ph], client, a, f"stage1-phase{ph}",
                         root, HARD, base, state)
        if a.stage in (0, 2):
            big = [j for j in js if stage_of(j) == 2]
            for s in SCALE_SEEDS:                                 # one seed block at a time, in seed order
                block = [j for j in big if j[4] == s]
                need = sum(expected_new(j) for j in block if not out_path(j, root).exists())
                if need == 0:
                    continue
                if base + state["paid"] + need > HARD:
                    print(f"stage 2 stops before seed {s}: ledger US${base + state['paid']:.2f} + block US${need:.2f} "
                          f"> US${HARD}", flush=True)
                    break
                r = run_pool(block, client, a, f"stage2-seed{s}", root, HARD, base, state)
                if r["failed"] or r["skipped"]:
                    print(f"stage 2 stops after seed {s}: {r['failed']} failed, {r['skipped']} not started; run again "
                          "to retry", flush=True)
                    break
    finally:
        hb.set()
        ledger_add({"row": "heartbeat", "tag": "main", "api_usd": round(client.live(), 6)})
    cmd_status(a)


def cmd_smoke(a):
    base = spent("smoke")
    if base >= SMOKE_CAP:
        raise SystemExit(f"smoke spend US${base:.2f} has reached its limit of US${SMOKE_CAP}")
    total = spent()
    client = Guarded(make_client(a.concurrency), base, SMOKE_CAP - 0.05)
    hb = start_heartbeat(client, "smoke")
    try:
        js = smoke_jobs()
        need = sum(projection(j) for j in js if not out_path(j, OUT / "smoke").exists())
        if base + need > SMOKE_CAP or total + need > HARD:
            raise SystemExit(f"smoke projection US${need:.2f} does not fit (smoke so far US${base:.2f})")
        run_pool(js, client, a, "smoke", OUT / "smoke", SMOKE_CAP, base, {"paid": 0.0, "reserved": 0.0})
    finally:
        hb.set()
        ledger_add({"row": "heartbeat", "tag": "smoke", "api_usd": round(client.live(), 6)})
    rows = []
    for j in js:
        p = out_path(j, OUT / "smoke")
        if p.exists():
            r = json.loads(p.read_text())
            api = r.get("api") or {}
            rows.append({"job": job_id(j), "score": score_of(r), "calls": r["llm"].get("calls"),
                         "list_usd": r["llm"].get("cost_usd"), "api_usd": api.get("cost_usd"), "wall_s": r.get("wall_s"),
                         "projection": projection(j), "parse_failures": r["llm"].get("parse_failures"),
                         "router": r.get("router")})
            print(rows[-1], flush=True)
    (OUT / "smoke" / "summary.json").write_text(json.dumps(rows, indent=1))
    print(f"smoke spend US${spent('smoke'):.3f}; ledger total US${spent():.3f}")


def dry_policy():
    from natureswarm.rescueenv.run import random_policy

    def pol(d, rng):
        out = random_policy(d, rng)
        for lab in ("DRONE", "SCOUT", "AGENT", "BIRD", "FORAGER", "GROUP"):
            for i in re.findall(rf"^{lab} (\d+): <option number", d.prompt, flags=re.M):
                out[f"{lab.lower()}{i}"] = rng.randint(1, d.n_options)
        return out
    return pol


def strip(rec: dict) -> str:
    """An episode's outcome without the fields that name the design or log its switching."""
    r = dict(rec["result"])
    for k in ("router", "span"):
        r.pop(k, None)
    r["counts"] = {k: v for k, v in r["counts"].items() if k not in ("roost_merges", "roost_offers", "mosaic_faded")}
    return json.dumps(r, sort_keys=True, default=str)


def cmd_dry(a):
    """Every cell and arm of the registered grid on development seed 142900 with a rule-based policy (random choices,
    readable orders), and the identities the registration states. No model call."""
    s = DEV_SEEDS[0]
    pol = dry_policy()
    rows, checks = {}, {}
    seen = set()
    js = span_jobs([s], [s], [G25]) + std_jobs([s], [G25]) + nature_jobs([s])
    recs = {}
    for j in js:
        k = (j[0], j[1], j[2])
        if k in seen:
            continue
        seen.add(k)
        t0 = time.time()
        r = episode(j, None, policy=pol, keep=True)
        recs[k] = r
        name = str(rel(j).parent).split("/", 2)
        key = f"{name[0]}/{name[2]}"
        rows[key] = {"score": score_of(r), "calls": r["llm"]["calls"], "wall_s": round(time.time() - t0, 1)}
        if j[0] != "nature":
            rt = r.get("router") or {}
            rows[key].update({"violations": r["violations"], "first_switch": rt.get("first_switch"),
                              "drones_switched": rt.get("drones_switched")})
        print(key, rows[key], flush=True)
    # identities with a rule-based policy (the same random choices given the same prompts)
    extra = []
    for w in WORLDS:
        for n in (8, 16, 32, 128):
            ref = {"swarm": recs.get(("span", (w, n), "frozen")), "coordinator": recs.get(("span", (w, n), "hierarchy"))}
            if ref["coordinator"] is None:
                ref["coordinator"] = episode(("span", (w, n), "hierarchy", G25, s), None, policy=pol, keep=True)
            from natureswarm.rescueenv import r14_x2 as X
            for arm, so in (("frozen-coord", 9), ("frozen-coord-i5", 5), ("frozen-coord-i17", 17),
                            ("frozen-coord-s3", 9), ("frozen-coord-s12", 9)):
                r = recs.get(("span", (w, n), arm)) or episode(("span", (w, n), arm, G25, s), None, policy=pol, keep=True)
                to = X.reduces_to(n, so)
                same = strip(r) == strip(ref[to])
                rt = r.get("router") or {}
                checks[f"span/{w}-{n}/{arm} == {to}"] = bool(same)
                extra.append((w, n, arm, to, same, rt.get("first_switch"), rt.get("drones_switched")))
                print(f"identity span {w}-{n} {arm}: {to}: {same} (first switch {rt.get('first_switch')}, "
                      f"switched {rt.get('drones_switched')})", flush=True)
    for m in MISSIONS:
        r5 = episode(("std", m, "frozen-coord-i5", G25, s), None, policy=pol, keep=True)
        r17 = episode(("std", m, "frozen-coord-i17", G25, s), None, policy=pol, keep=True)
        checks[f"std/{m}/frozen-coord-i5 == frozen"] = strip(r5) == strip(recs[("std", m, "frozen")])
        checks[f"std/{m}/frozen-coord-i17 == frozen-coord"] = strip(r17) == strip(recs[("std", m, "frozen-coord")])
    fams = nature_missions()
    for m, fam in fams.items():
        if fam in ("forage", "compete"):
            rp = episode(("nature", m, "roost-v3-plain", G25, s), None, policy=pol, keep=True)
            checks[f"nature/{m}/roost-v3-plain == roost-v3"] = (
                json.dumps(rp["result"], sort_keys=True, default=str)
                == json.dumps(recs[("nature", m, "roost-v3")]["result"], sort_keys=True, default=str))
    bad_v = [k for k, v in rows.items() if v.get("violations")]
    bad_c = [k for k, v in checks.items() if not v]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dry_run.json").write_text(json.dumps({"seed": s, "episodes": rows, "identities": checks}, indent=1, default=str))
    print(f"dry run: {len(rows)} cell-arm pairs; provenance violations in {len(bad_v)}; identities {len(checks) - len(bad_c)} "
          f"of {len(checks)} hold" + (f"; FAILED: {bad_c}" if bad_c else ""))
    if bad_v or bad_c:
        raise SystemExit(1)


def cmd_fake(a):
    """The registered grid (or its first --seeds seeds per part) with the rule-based policy, stored under --out in the
    layout of the real run: exercises paths, resume and the analysis without a model call. Never writes to OUT, and
    never simulates a test world: the episode stored under seed s is run on the development world of seed s + 700."""
    if not a.out:
        raise SystemExit("fake needs --out DIR")
    root = Path(a.out).resolve()
    if OUT in root.parents or root == OUT:
        raise SystemExit("--out must be outside experiments/r14/x2")
    k = a.seeds
    js = (span_jobs(SCALE_SEEDS[:k], FADE_SEEDS[:max(1, k - 1)]) + std_jobs(STD_SEEDS[:k]) + nature_jobs(NATURE_SEEDS[:k]))
    if a.max_n:
        js = [j for j in js if not (j[0] == "span" and j[1][1] > a.max_n)]
    pol = dry_policy()
    n = 0
    for j in js:
        p = out_path(j, root / "episodes")
        if p.exists():
            continue
        r = episode((j[0], j[1], j[2], j[3], j[4] + FAKE_SHIFT), None, policy=pol, keep=True)
        write_record(p, r)
        n += 1
    print(f"fake run: {n} episodes written under {root} ({len(js)} in the grid)")


def cmd_plan(a):
    js = jobs()
    by = {}
    for j in js:
        grp = ("span " + ("fade" if j[2] in FADE_ARMS else ("switch" if (j[2] in PHASE or j[1][1] == 16) else "scale"))
               if j[0] == "span" else j[0])
        k = (grp, j[3])
        e = by.setdefault(k, [0, 0.0, 0.0, 0])
        e[0] += 1
        e[1] += projection(j)
        e[2] += expected_new(j)
        e[3] += int(out_path(j).exists())
    tot = [0, 0.0, 0.0, 0]
    print(f"{'part':12s} {'model':24s} {'episodes':>8s} {'list US$':>9s} {'new US$':>9s} {'stored':>7s}")
    for k, e in sorted(by.items()):
        print(f"{k[0]:12s} {k[1]:24s} {e[0]:8d} {e[1]:9.2f} {e[2]:9.2f} {e[3]:7d}")
        tot = [tot[i] + e[i] for i in range(4)]
    print(f"{'total':12s} {'':24s} {tot[0]:8d} {tot[1]:9.2f} {tot[2]:9.2f} {tot[3]:7d}")
    s2 = {}
    for j in js:
        if stage_of(j) == 2:
            s2[j[4]] = s2.get(j[4], 0.0) + expected_new(j)
    print("stage 2 seed blocks (US$): " + ", ".join(f"{s}: {v:.2f}" for s, v in sorted(s2.items())))
    print(f"ledger US${spent():.3f} (smoke US${spent('smoke'):.3f}); cap US${CAP}, episodes start up to US${HARD}, "
          f"calls up to US${CALL_GUARD}")


def cmd_status(a):
    js = jobs()
    have = [j for j in js if out_path(j).exists()]
    by = {}
    for j in js:
        e = by.setdefault(j[0], [0, 0])
        e[0] += 1
        e[1] += int(out_path(j).exists())
    print(f"{len(have)} of {len(js)} episodes stored (" + ", ".join(f"{k} {v[1]}/{v[0]}" for k, v in sorted(by.items()))
          + f"); ledger US${spent():.3f} (cap US${CAP})")
    ok, why = registered()
    print("registration: " + (f"committed ({why[:10]}), frozen files match" if ok else why)
          + ("" if ok else f"; frozen files: {frozen_ok()[1]}"))


def cmd_hashes(a):
    for f in FROZEN_FILES:
        print(f"| `{f}` | `{sha256(f)}` |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "dry", "smoke", "run", "status", "hashes", "fake"])
    ap.add_argument("--stage", type=int, default=0, choices=[0, 1, 2], help="run: 1 cheap cells, 2 span 32/128, 0 both")
    ap.add_argument("--parallel", type=int, default=10, help="episodes in flight")
    ap.add_argument("--concurrency", type=int, default=48, help="model calls in flight")
    ap.add_argument("--out", default="", help="fake: directory for the rule-based episodes")
    ap.add_argument("--seeds", type=int, default=2, help="fake: seeds per part")
    ap.add_argument("--max-n", type=int, default=32, help="fake: largest team size run (0 = all)")
    a = ap.parse_args()
    {"plan": cmd_plan, "dry": cmd_dry, "smoke": cmd_smoke, "run": cmd_run, "status": cmd_status, "hashes": cmd_hashes,
     "fake": cmd_fake}[a.cmd](a)


if __name__ == "__main__":
    main()
