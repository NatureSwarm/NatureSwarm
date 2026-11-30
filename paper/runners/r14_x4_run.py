#!/usr/bin/env python3
"""Round 14, experiment X-4: more seeds for the headline comparisons (registration: registrations/prereg_r14_x4.md).

Three parts, each run through the registered code path of the study it repeats, with nothing but the seeds and the
output directory changed (this file adds no simulation code; it points the earlier runners' module paths at
experiments/r14/x4 inside this process only, the pattern of scripts/nc_info_load_run.py bind_d and
scripts/nc_v30_p_frontier_own_run.py point_paths):

  scale     the scale study at 8 and 128 drones (simple and complex world; Gemini 2.5 Flash-Lite and Gemini 3.1
            Flash-Lite): the coordinator (hierarchy) and response-threshold drones (threshold2-v2) as in
            scripts/nc_span_run.py episode(), NatureSwarm with relay between neighbours and no fading
            (mosaic-11101-con-f0) as in scripts/nc_info_load_run.py (SpanWorlds bound into the span runner).
  disrupt   the eight-drone missions rescue-clustered (working base), rescue-basefail (silent base) and rescue-blackout
            (radio loss), the coordinator (hierarchy) and NatureSwarm with whole-network relay (roost-v1), the two
            Flash-Lite models, as in rescueenv/run.py episode() with scripts/nc_design_run.py register_rescue().
  realtime  Gemini 4 Argon in simulated real time (realistic condition), rt-clustered and rt-wildfire with 32 and 64
            drones: the coordinator (arm A, hierarchy) and NatureSwarm with relay between neighbours and fading
            (arm AM, mosaic-11101-con-f10), as in scripts/nc_realtime_crossing_run.py episode().

Test seeds 140400 to 140406 for the scale and real-time parts and 140400 to 140413 for the disrupt part (amendment A1
of the registration: fourteen seeds, so that the silent-base and radio-loss comparisons have fourteen world instances);
development (dry run, fake run, smoke test) seed 140490, which enters no test.

Results: experiments/r14/x4/, one file per episode in the layout of the study it repeats
  scale/rescue/<model>/<world>-<N>/<design>/s<seed>.json
  disrupt/<model>/<mission>/<design>/s<seed>.json
  realtime/main/realistic/gemini-4-argon/rt-<world>-<N>/<design>/s<seed>.json
(smoke-test episodes under smoke/), decision logs gzipped next to them, the spend ledger spend.jsonl (one row per
episode, a checkpoint of each process's client spend every 60 s, one row per process), the Argon call log
argon_calls.jsonl, claims/ for episodes in flight. An existing episode file is never rerun, so every command resumes.

Spend: US$150 for the whole experiment (HARD_CAP), US$2 for the smoke test. No episode starts once the ledger plus 1.5
times the projected cost of the episodes in flight would pass the cap less US$3, and no call starts once the ledger
reaches the cap less US$2 (the episode then fails and leaves no file; its finished calls stay in the call cache). The
real-time part runs whole seeds in waves: two seeds first, to measure the cost of an Argon seed, then every further
seed that the cap funds at the measured cost.

  python3 scripts/r14_x4_run.py plan                 # episodes, projected cost (no call)
  python3 scripts/r14_x4_run.py dry                  # rule-based run of every kind of cell (no call)
  python3 scripts/r14_x4_run.py fake                 # the whole runner with a fake model in a temporary directory (no call)
  python3 scripts/r14_x4_run.py replay               # stored original episodes through this runner from the call cache (no call)
  python3 scripts/r14_x4_run.py smoke                # four episodes on the development seed, at most US$2
  python3 scripts/r14_x4_run.py run --registration-approved --part scale|disrupt|realtime|all [--seeds ...]
  python3 scripts/r14_x4_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_design_run as DR  # noqa: E402  (register_rescue: NatureSwarm with whole-network relay in the standard runner)
import nc_frontier_span_run as FSR  # noqa: E402  (client stack, ledger rule, Argon price and guards)
import nc_info_load_run as IL  # noqa: E402  (SpanWorlds, CONTACT: neighbour-relay NatureSwarm in the span worlds)
import nc_realtime_crossing_run as RC  # noqa: E402  (the real-time study's episode())
import nc_span_run as SR  # noqa: E402  (the scale study's episode())
from natureswarm.rescueenv import run as RRUN  # noqa: E402  (the standard eight-drone runner)

OUT = ROOT / "experiments/r14/x4"
PREREG = ROOT / "paper_nc/notes/prereg_r14_x4.md"
HARD_CAP = 150.0            # US$, the whole experiment (smoke test included)
SMOKE_CAP = 2.0             # US$, the smoke test
EPISODE_MARGIN = 3.0        # no episode starts once ledger + reserves would pass HARD_CAP - EPISODE_MARGIN
CALL_MARGIN = 2.0           # no call starts once the ledger reaches HARD_CAP - CALL_MARGIN (the calls in flight then,
                            # at most 64 Flash-Lite and 32 Argon per process, cost about US$1 at most)
SMOKE_CALL_MARGIN = 0.05    # the smoke test refused new calls from US$1.95 (too close: it was stopped by hand at 1.73)
RESERVE = 1.5               # reserve per episode in flight: RESERVE x its projected cost
FIRST_WAVE = 2              # real time: seeds whose cost is measured before the other seeds are committed
SAFETY = 1.25               # projections for the cap rule are multiplied by SAFETY
MIN_FREE_GB = 1.5           # no episode starts with less free disk than this

TEST_SEEDS = tuple(range(140400, 140407))     # seven new seeds; no stored episode or registered range holds them
DISRUPT_EXTRA = tuple(range(140407, 140414))  # amendment A1: seven further unused seeds, the disrupt part only
DISRUPT_SEEDS = TEST_SEEDS + DISRUPT_EXTRA    # the eight-drone missions run fourteen seeds (one world type per seed)
DEV_SEED = 140490                             # dry run, fake run and smoke test only

FLASH = ("gemini-2.5-flash-lite", "gemini-3.1-flash-lite")
ARGON = FSR.ARGON                             # gemini-4-argon on the Gemini API
COORD, THR = "hierarchy", "threshold2-v2"
NSW_NEIGHBOUR = IL.CONTACT                    # mosaic-11101-con-f0: relay between neighbours, no fading (scale study)
NSW_NETWORK = "roost-v1"                      # relay through the whole radio network, no fading (disruption missions)
NSW_ARGON = RC.X.MOSAIC_CF                    # mosaic-11101-con-f10: relay between neighbours, fading (real time)

SCALE_WORLDS = ("simple", "complex")
SCALE_SIZES = (8, 128)
SCALE_DESIGNS = (COORD, THR, NSW_NEIGHBOUR)
DISRUPT_MISSIONS = ("rescue-clustered", "rescue-basefail", "rescue-blackout")
DISRUPT_DESIGNS = (COORD, NSW_NETWORK)
RT_WORLDS = ("clustered", "wildfire")
RT_SIZES = (32, 64)
RT_ARMS = {"A": COORD, "AM": NSW_ARGON}
PARTS = ("scale", "disrupt", "realtime")
PART_SEEDS = {"scale": TEST_SEEDS, "disrupt": DISRUPT_SEEDS, "realtime": TEST_SEEDS}      # the registered seeds

# Projected list price per episode (US$), the mean of the stored episodes of the same cell in the study it repeats
# (experiments/nc/span and info_load/span, seeds 0-2, both worlds; rescue_robust, design_dev and design_confirm;
# realtime_crossing/spend.jsonl, seeds 0-2). The smoke test and the main run replace them by this experiment's own
# measured means where the ledger has them (projected()).
PROJ_SCALE = {
    ("gemini-2.5-flash-lite", 8, COORD): 0.0033, ("gemini-2.5-flash-lite", 8, THR): 0.0102,
    ("gemini-2.5-flash-lite", 8, NSW_NEIGHBOUR): 0.0124, ("gemini-2.5-flash-lite", 128, COORD): 0.0510,
    ("gemini-2.5-flash-lite", 128, THR): 0.1713, ("gemini-2.5-flash-lite", 128, NSW_NEIGHBOUR): 0.2605,
    ("gemini-3.1-flash-lite", 8, COORD): 0.0080, ("gemini-3.1-flash-lite", 8, THR): 0.0274,
    ("gemini-3.1-flash-lite", 8, NSW_NEIGHBOUR): 0.0310, ("gemini-3.1-flash-lite", 128, COORD): 0.1070,
    ("gemini-3.1-flash-lite", 128, THR): 0.4671, ("gemini-3.1-flash-lite", 128, NSW_NEIGHBOUR): 0.6267,
}
PROJ_DISRUPT = {("gemini-2.5-flash-lite", COORD): 0.0031, ("gemini-2.5-flash-lite", NSW_NETWORK): 0.0122,
                ("gemini-3.1-flash-lite", COORD): 0.0075, ("gemini-3.1-flash-lite", NSW_NETWORK): 0.0321}
PROJ_RT = {("A", 32): 0.209, ("A", 64): 0.304, ("AM", 32): 1.265, ("AM", 64): 2.540}

# The smoke test: four episodes on the development seed (projected US$1.56 together).
SMOKE = (
    {"part": "scale", "model": "gemini-2.5-flash-lite", "world": "simple", "n": 128, "design": COORD},
    {"part": "scale", "model": "gemini-3.1-flash-lite", "world": "complex", "n": 8, "design": NSW_NEIGHBOUR},
    {"part": "realtime", "arm": "A", "world": "clustered", "n": 32},
    {"part": "realtime", "arm": "AM", "world": "clustered", "n": 32},
)


class SpendCap(RuntimeError):
    """Raised instead of starting an episode or a call that the cap does not allow."""


# ----------------------------------------------------------------------------- jobs
def job(part: str, seed: int, stage: str = "main", **k) -> dict:
    j = {"part": part, "seed": int(seed), "stage": stage}
    if part == "scale":
        j.update(model=k["model"], world=k["world"], n=int(k["n"]), design=k["design"])
        j["cell"] = f"{j['world']}-{j['n']}"
    elif part == "disrupt":
        j.update(model=k["model"], mission=k["mission"], world=k["mission"], n=8, design=k["design"])
        j["cell"] = j["mission"]
    else:
        arm = k["arm"]
        j.update(model=ARGON, arm=arm, world=k["world"], n=int(k["n"]), design=RT_ARMS[arm])
        j["mission"] = RC.X.mission_name(j["world"], j["n"])
        j["cell"] = j["mission"]
    return j


def jobs(parts=PARTS, seeds=None) -> list:
    """The registered episodes of the parts: every registered seed of each part (PART_SEEDS), or, with `seeds`, those
    of them that are registered for the part (a seed that a part does not run is never added to it)."""
    out = []
    for part in PARTS:
        if part not in parts:
            continue
        for s in PART_SEEDS[part]:
            if seeds is not None and s not in seeds:
                continue
            if part == "scale":
                out += [job("scale", s, model=m, world=w, n=n, design=d) for m in FLASH for w in SCALE_WORLDS
                        for n in SCALE_SIZES for d in SCALE_DESIGNS]
            elif part == "disrupt":
                out += [job("disrupt", s, model=m, mission=mi, design=d) for m in FLASH for mi in DISRUPT_MISSIONS
                        for d in DISRUPT_DESIGNS]
            else:
                out += [job("realtime", s, arm=a, world=w, n=n) for w in RT_WORLDS for n in RT_SIZES for a in RT_ARMS]
    return out


def smoke_jobs() -> list:
    return [job(s["part"], DEV_SEED, "smoke", **{k: v for k, v in s.items() if k != "part"}) for s in SMOKE]


def part_root(j: dict, root: Path = None) -> Path:
    root = root or OUT
    return (root / "smoke" if j["stage"] == "smoke" else root) / j["part"]


def ep_path(j: dict, root: Path = None) -> Path:
    base, md = part_root(j, root), j["model"].replace("/", "_")
    if j["part"] == "scale":
        return base / "rescue" / md / j["cell"] / j["design"] / f"s{j['seed']}.json"
    if j["part"] == "disrupt":
        return base / md / j["mission"] / j["design"] / f"s{j['seed']}.json"
    return base / j["stage"] / "realistic" / md / j["mission"] / j["design"] / f"s{j['seed']}.json"


def done(j: dict, root: Path = None) -> bool:
    return ep_path(j, root).exists()


def base_projection(j: dict) -> float:
    if j["part"] == "scale":
        return PROJ_SCALE[(j["model"], j["n"], j["design"])]
    if j["part"] == "disrupt":
        return PROJ_DISRUPT[(j["model"], j["design"])]
    return PROJ_RT[(j["arm"], j["n"])]


def cost_key(j: dict) -> str:
    return "|".join(str(x) for x in (j["part"], j["model"], j["n"], j["design"]))


def measured(ledger: Path = None) -> dict:
    """Mean list price per kind of cell over this experiment's finished episodes (ledger rows; smoke and main)."""
    acc = {}
    for r in FSR.ledger_rows(ledger or OUT / "spend.jsonl"):
        if r.get("row") == "episode":
            acc.setdefault(r["cost_key"], []).append(float(r["list_usd"]))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def projected(j: dict, meas: dict = None) -> float:
    """Projected list price of an episode: this experiment's measured mean for its kind of cell, where one exists and
    is larger than half the stored studies' mean (a cached replay would otherwise understate it), else the stored
    studies' mean."""
    base = base_projection(j)
    m = (meas or {}).get(cost_key(j))
    return max(m, 0.5 * base) if m is not None else base


# ----------------------------------------------------------------------------- module paths (this process only)
def bind(root: Path = None):
    """Point the earlier runners at this experiment's directory. Nothing is written to their own directories and no
    file of theirs is edited; the bindings last for this process."""
    root = root or OUT
    SR.RS = IL.SpanWorlds()                       # the span worlds, with neighbour-relay NatureSwarm added (study D)
    DR.register_rescue()                          # roost-v1 in the standard runner (the confirmation study's path)
    FSR.register_price()                          # Gemini 4 Argon's list price in the client's price table
    RC.LEDGER = root / "spend.jsonl"
    RC.CALL_LOG = root / "argon_calls.jsonl"
    RC.FAIL_LOG = root / "argon_failures.jsonl"
    RC.CLAIMS = root / "claims"


def bind_stage(stage: str, root: Path = None):
    root = root or OUT
    base = root / "smoke" if stage == "smoke" else root
    SR.OUT = base / "scale"
    RC.OUT = base / "realtime"


# ----------------------------------------------------------------------------- clients
class CapGuard:
    """Outermost client wrapper: refuses every call once this experiment's ledger (the other processes) plus this
    process's live client spend reaches `limit`. The episode then fails and leaves no file, so the cap cannot be passed
    by more than the calls already in flight. It changes nothing about a call it lets through."""

    def __init__(self, client, backend, proc: str, limit: float, ledger: Path):
        self.client, self.stats, self.backend, self.proc = client, client.stats, backend, proc
        self.limit, self.ledger = limit, ledger
        self._others, self._at = 0.0, 0.0
        self._lk = threading.Lock()
        self.tripped = False

    def spent(self) -> float:
        with self._lk:
            if time.time() - self._at > 15.0:
                self._others, self._at = FSR.ledger_total(self.ledger, exclude_proc=self.proc), time.time()
            others = self._others
        return others + float(self.backend.spend().get("api_cost_usd", 0.0))

    def generate(self, model, user, system=None, **kw):
        if self.spent() >= self.limit:
            self.tripped = True
            raise SpendCap(f"cap guard: spend reached US${self.limit:.2f}; no further call is made")
        return self.client.generate(model, user, system, **kw)

    @property
    def failures(self) -> int:
        return getattr(self.client, "failures", 0)


class Meter:
    """Per-episode client wrapper: the episode's calls, tokens, list price and the spend of its uncached calls. It
    changes nothing about the call."""

    def __init__(self, client):
        self.client, self.stats = client, client.stats
        self.calls = self.cached = self.prompt = self.output = self.truncated = self.api_failures = 0
        self.api_usd = self.list_usd = 0.0
        self._lk = threading.Lock()

    def generate(self, model, user, system=None, **kw):
        r = self.client.generate(model, user, system, **kw)
        with self._lk:
            self.calls += 1
            self.prompt += int(r.prompt_tokens)
            self.output += int(r.output_tokens + r.thought_tokens)
            self.list_usd += float(r.cost_usd)
            fin = str(r.finish_reason or "")
            self.truncated += int(fin in ("MAX_TOKENS", "length"))
            self.api_failures += int(fin.startswith("API_"))
            if r.cached:
                self.cached += 1
            else:
                self.api_usd += float(r.cost_usd)
        return r


def make_client(proc: str, limit: float, root: Path = None, concurrency: int = 64, argon_concurrency: int = 32):
    """The frontier-span study's client stack (Router: one client per model, the call cache; CallLog; ArgonGuard) under
    this experiment's cap guard. The Gemini API key is injected by the session's network proxy, so the client is given a
    placeholder; no key is read, printed or written here."""
    root = root or OUT
    os.environ.setdefault("GEMINI_API_KEY", "placeholder")
    backend = FSR.Router(concurrency, True, argon_concurrency, 30)
    inner = FSR.ArgonGuard(FSR.CallLog(backend, path=root / "argon_calls.jsonl", proc=proc),
                           path=root / "argon_failures.jsonl", proc=proc)
    return CapGuard(inner, backend, proc, limit, root / "spend.jsonl"), backend


def ping(client, models, ledger: Path, proc: str):
    """One short uncached call per model before any episode (a missing key, a rejected request or a blocked host must
    stop the run here and not inside an episode). It goes through the run's own client stack, so a passing overload of
    the API (HTTP 429 or 503) is retried as it would be inside an episode. The cost is in the process's client spend; a
    ledger row records it."""
    from natureswarm.rescueenv.run import thinking_for
    for m in models:
        r = client.generate(m, "Reply with the single word OK.", None, temperature=0.7,
                            seed=int(time.time() * 1000) % (2 ** 31), max_output_tokens=2048, thinking=thinking_for(m))
        FSR.ledger_write({"row": "ping", "proc": proc, "model": m, "ok": bool(r.text.strip()),
                          "finish": str(r.finish_reason or ""), "latency_s": round(float(r.latency_s), 2),
                          "list_usd": round(float(r.cost_usd), 6)}, ledger)
        print(f"ping {m}: {'ok' if r.text.strip() else 'EMPTY REPLY'} in {r.latency_s:.1f}s (US${r.cost_usd:.5f})",
              flush=True)
        if not r.text.strip():
            raise SystemExit(f"{m} returned no text ({r.finish_reason}): nothing is run")


# ----------------------------------------------------------------------------- one episode
def claim(j: dict, root: Path) -> Path:
    d = root / "claims"
    d.mkdir(parents=True, exist_ok=True)
    key = re.sub(r"[^A-Za-z0-9_.-]", "_", str(ep_path(j, root).relative_to(root)))
    p = d / (key + ".claim")
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            pid = int(p.read_text().split()[0])
            os.kill(pid, 0)
        except (ProcessLookupError, ValueError, IndexError):
            p.unlink(missing_ok=True)            # a stale claim of a process that ended
            return claim(j, root)
        raise RuntimeError(f"claimed by process {pid}: {key}")
    os.write(fd, f"{os.getpid()} {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}\n".encode())
    os.close(fd)
    return p


def gzip_log(p: Path):
    """The earlier runners write the decision log next to the episode (<episode>.logs.jsonl); keep it gzipped."""
    src = p.with_suffix(".logs.jsonl")
    if src.exists():
        with open(src, "rb") as fi, gzip.open(str(src) + ".gz", "wb") as fo:
            shutil.copyfileobj(fi, fo)
        src.unlink()


def episode(j: dict, client, root: Path = None, policy=None) -> dict:
    """Run one episode through the registered code path of the study it repeats (or load it). policy: a rule-based
    policy for dry runs (scale and realtime then write nothing; disrupt writes under `root`, which the dry run points
    at a temporary directory)."""
    root = root or OUT
    p = ep_path(j, root)
    if policy is None and p.exists():
        return json.loads(p.read_text())
    if j["part"] == "scale":
        assert SR.OUT == part_root(j, root), "bind_stage() first"
        rec = SR.episode(("rescue", j["world"], j["n"], j["design"], j["model"], j["seed"]), client, policy=policy)
    elif j["part"] == "disrupt":
        rec = RRUN.episode(j["mission"], j["design"], j["model"], j["seed"], part_root(j, root), client, policy=policy)
    else:
        assert RC.OUT == part_root(j, root), "bind_stage() first"
        e = RC.entry(j["arm"], "realistic", j["world"], j["n"], j["seed"], j["stage"])
        assert e["design"] == j["design"] and e["model"] == j["model"] and RC.ep_path(e) == p
        rec = RC.episode(e, client, policy=policy)
    if policy is None and j["part"] in ("scale", "disrupt"):
        gzip_log(p)
    return rec


# ----------------------------------------------------------------------------- running under the cap
def run_jobs(js: list, client, backend, proc: str, parallel: int, cap: float, root: Path = None,
             earmark=None, reserve: float = RESERVE, episode_margin: float = EPISODE_MARGIN) -> dict:
    """Run the episodes (resuming from the files). An episode starts only if the ledger of the other processes, this
    process's live spend, `reserve` x the projected cost of this process's episodes in flight and of this one, and
    `earmark()` (money kept, at that moment, for episodes that must still be able to run) stay within
    cap - episode_margin."""
    root = root or OUT
    ledger = root / "spend.jsonl"
    meas = measured(ledger)
    state = {"reserved": 0.0, "ran": 0, "failed": 0, "stopped": 0, "skipped": 0}
    lk, stop = threading.Lock(), threading.Event()

    def live() -> float:
        return float(backend.spend().get("api_cost_usd", 0.0))

    def checkpoint():
        while not stop.wait(60.0):
            FSR.ledger_write({"row": "checkpoint", "proc": proc, "client_api_usd": round(live(), 6)}, ledger)

    threading.Thread(target=checkpoint, daemon=True).start()

    def one(j):
        if done(j, root):
            with lk:
                state["skipped"] += 1
            return None
        if shutil.disk_usage(root).free < MIN_FREE_GB * 2 ** 30:
            raise SpendCap(f"less than {MIN_FREE_GB} GB of disk free: no episode is started")
        hold = reserve * projected(j, meas)
        others = FSR.ledger_total(ledger, exclude_proc=proc)
        kept = float(earmark()) if earmark is not None else 0.0
        with lk:
            mine = live() + state["reserved"] + hold
            if others + mine + kept > cap - episode_margin:
                state["stopped"] += 1
                raise SpendCap(f"cap US${cap:.2f}: other processes {others:.3f} + this process {live():.3f} + held "
                               f"{state['reserved']:.2f} + {hold:.2f} + earmarked {kept:.2f}")
            state["reserved"] += hold
        c, t0 = None, time.time()
        meter = Meter(client)
        try:
            c = claim(j, root)
            rec = episode(j, meter, root)
        finally:
            if c is not None:
                c.unlink(missing_ok=True)
            with lk:
                state["reserved"] -= hold
        llm = rec.get("llm") or {}
        FSR.ledger_write({"row": "episode", "proc": proc, "stage": j["stage"], "part": j["part"], "model": j["model"],
                          "cell": j["cell"], "n": j["n"], "design": j["design"], "seed": j["seed"],
                          "cost_key": cost_key(j), "api_usd": round(meter.api_usd, 6),
                          "list_usd": round(meter.list_usd, 6), "calls": meter.calls, "cached": meter.cached,
                          "prompt_tokens": meter.prompt, "output_tokens": meter.output, "truncated": meter.truncated,
                          "api_failures": meter.api_failures, "parse_failures": llm.get("parse_failures"),
                          "order_failures": llm.get("order_failures"), "wall_s": round(time.time() - t0, 1)}, ledger)
        with lk:
            state["ran"] += 1
        print(f"[{j['stage']}] {j['part']} {j['model']} {j['cell']} {j['design']} s{j['seed']} calls={meter.calls} "
              f"api=${meter.api_usd:.3f} list=${meter.list_usd:.3f} wall={time.time() - t0:.0f}s "
              f"spent=${FSR.ledger_total(ledger, exclude_proc=proc) + live():.3f}", flush=True)
        return rec

    js = sorted(js, key=lambda j: (j["seed"], -projected(j, meas)))          # seed by seed, the costliest cells first
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {ex.submit(one, j): j for j in js}
        for f in as_completed(futs):
            j = futs[f]
            try:
                f.result()
            except SpendCap as e:
                print("NOT RUN (cap)", j["part"], j["model"], j["cell"], j["design"], j["seed"], str(e)[:200], flush=True)
            except Exception as e:  # noqa: BLE001 - report and go on; the episode left no file and is rerun on resume
                state["failed"] += 1
                print("FAILED", j["part"], j["model"], j["cell"], j["design"], j["seed"], type(e).__name__,
                      str(e)[:300], flush=True)
                if not str(e).startswith("claimed "):
                    traceback.print_exc()
    stop.set()
    snap = backend.spend()
    FSR.ledger_write({"row": "process", "proc": proc, "episodes_run": state["ran"], "failed": state["failed"],
                      "stopped_by_cap": state["stopped"], "client_api_usd": round(float(snap.get("api_cost_usd", 0.0)), 6),
                      "client_calls": snap.get("calls", 0), "client_cache_hits": snap.get("cache_hits", 0),
                      "client_prompt_tokens": snap.get("prompt_tokens", 0),
                      "client_output_tokens": snap.get("output_tokens", 0),
                      "client_reasoning_tokens": snap.get("thought_tokens", 0),
                      "api_limit_failures": getattr(client, "failures", 0)}, ledger)
    return state


def flash_earmark(root: Path = None) -> float:
    """SAFETY x the projected cost of the Flash-Lite episodes (scale and disrupt) that are not stored yet."""
    root = root or OUT
    meas = measured(root / "spend.jsonl")
    return SAFETY * sum(projected(j, meas) for j in jobs(("scale", "disrupt")) if not done(j, root))


def realtime_seeds(seeds, cap: float, root: Path = None) -> tuple:
    """The cap rule of the real-time part (registration, section 8): the Flash-Lite parts are funded first, then the
    Argon seeds run in order, a seed only if the ledger plus SAFETY x the projected cost of what remains of every seed up
    to it, plus SAFETY x the projected cost of the unfinished Flash-Lite episodes, stays within cap - EPISODE_MARGIN.
    Returns (seeds that run, earmark for the Flash-Lite parts, the rows of the decision)."""
    root = root or OUT
    meas = measured(root / "spend.jsonl")
    spent = FSR.ledger_total(root / "spend.jsonl")
    flash = flash_earmark(root)
    keep, need, rows = [], 0.0, []
    for s in seeds:
        block = SAFETY * sum(projected(j, meas) for j in jobs(("realtime",), (s,)) if not done(j, root))
        fits = spent + flash + need + block <= cap - EPISODE_MARGIN
        rows.append({"seed": s, "block_usd": round(block, 2), "fits": bool(fits)})
        if not fits:
            break
        keep.append(s)
        need += block
    return keep, flash, {"spent": round(spent, 3), "flash_earmark": round(flash, 2), "seeds": rows}


def complete_blocks(seeds, root: Path = None) -> list:
    """The seeds whose eight real-time episodes are all stored."""
    return [s for s in seeds if all(done(j, root) for j in jobs(("realtime",), (s,)))]


def next_wave(seeds, cap: float, root: Path = None, skip=()) -> tuple:
    """The next real-time seeds to run (registration, section 8, rule 3). Until FIRST_WAVE seeds are complete, the wave
    holds only as many of the next seeds as bring the complete ones to FIRST_WAVE: the stored studies' means project the
    cost of Argon's NatureSwarm poorly (the smoke-test episode was heading for about twice the stored mean), so the
    cost of a seed is measured on the first seeds before the rest are committed. After that, the wave holds every
    remaining seed that the cap rule funds at the measured means. `skip`: seeds this process has already tried (a seed
    with a failed episode is not retried in the same process). Returns (seeds of the wave, the rule's rows)."""
    have = complete_blocks(seeds, root)
    todo = [s for s in seeds if s not in have and s not in skip]
    keep, _, rows = realtime_seeds(todo, cap, root)
    if len(have) < FIRST_WAVE:
        keep = keep[:FIRST_WAVE - len(have)]
    return keep, dict(rows, complete_seeds=have, wave=keep)


# ----------------------------------------------------------------------------- plan, status
def plan(parts=PARTS, seeds=None, root: Path = None) -> dict:
    root = root or OUT
    meas = measured(root / "spend.jsonl")
    js = jobs(parts, seeds)
    by = {}
    for j in js:
        b = by.setdefault(j["part"], {"episodes": 0, "done": 0, "projected_usd": 0.0, "remaining_usd": 0.0})
        b["episodes"] += 1
        b["done"] += int(done(j, root))
        b["projected_usd"] += projected(j, meas)
        b["remaining_usd"] += 0.0 if done(j, root) else projected(j, meas)
    spent = FSR.ledger_total(root / "spend.jsonl")
    rem = sum(b["remaining_usd"] for b in by.values())
    return {"parts": {k: {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                      for k, v in by.items()},
            "episodes": len(js), "projected_usd": round(sum(b["projected_usd"] for b in by.values()), 2),
            "spent_usd": round(spent, 3), "remaining_usd": round(rem, 2),
            "spent_plus_safety_x_remaining": round(spent + SAFETY * rem, 2), "cap": HARD_CAP,
            "measured_cells": {k: round(v, 4) for k, v in sorted(meas.items())}}


def status(root: Path = None):
    root = root or OUT
    print(json.dumps(plan(root=root), indent=1))
    by = {}
    for j in jobs():
        k = (j["part"], j["seed"])
        d = by.setdefault(k, [0, 0])
        d[0] += 1
        d[1] += int(done(j, root))
    for (part, s), (a, b) in sorted(by.items()):
        print(f"  {part:9s} s{s} {b}/{a}")


# ----------------------------------------------------------------------------- dry run (no model call)
def stored_dry(j: dict):
    """The same cell in the dry run that the original study stored (seed 0, the same rule-based policy), if any."""
    nc = ROOT / "experiments/nc"
    if j["part"] == "scale":
        f = nc / ("info_load/dry_run.json" if j["design"] == NSW_NEIGHBOUR else "span/dry_run.json")
        return json.loads(f.read_text()).get(f"rescue|{j['world']}|{j['n']}|{j['design']}")
    if j["part"] == "realtime":
        return json.loads((nc / "realtime_crossing/dry_run.json").read_text()).get(
            f"{j['arm']}|realistic|{j['world']}|{j['n']}")
    return None


def dry(out: Path = None) -> dict:
    """Rule-based episodes (scripts/nc_span_run.py dry_policy: a random valid answer to every prompt) through each
    part's code path: every kind of cell of the plan (both scale worlds and sizes, the three eight-drone missions, both
    real-time worlds and sizes, every design), (a) on the development seed and (b) on seed 0, where the calls, prompt
    characters, orders requested and score must equal the dry run that the original study stored for the same cell
    (experiments/nc/span/dry_run.json, info_load/dry_run.json, realtime_crossing/dry_run.json; the eight-drone studies
    stored none). Records calls, prompt characters, orders, wall time and peak memory. Nothing is stored as an episode
    (the eight-drone runner writes into a temporary directory)."""
    import resource
    out = out or OUT / "dry_run.json"
    bind()
    tmp = Path(tempfile.mkdtemp(prefix="r14_x4_dry_"))
    bind_stage("main", tmp)
    res, checked, agree = {}, 0, 0
    for seed in (DEV_SEED, 0):
        cells = ([job("scale", seed, model="dry", world=w, n=n, design=d) for w in SCALE_WORLDS for n in SCALE_SIZES
                  for d in SCALE_DESIGNS]
                 + [job("disrupt", seed, model="dry", mission=mi, design=d) for mi in DISRUPT_MISSIONS
                    for d in DISRUPT_DESIGNS]
                 + [job("realtime", seed, arm=a, world=w, n=n) for w in RT_WORLDS for n in RT_SIZES for a in RT_ARMS])
        for j in cells:
            rows, t0 = [], time.time()
            rec = episode(j, None, tmp, policy=SR.dry_policy(rows))
            k = f"s{seed}|{j['part']}|{j['cell']}|{j['design']}"
            r = rec["result"]
            res[k] = {"calls": len(rows), "coordinator_calls": sum(1 for x in rows if x[0] < 0),
                      "prompt_chars": sum(x[1] for x in rows), "prompt_chars_max": max([x[1] for x in rows] or [0]),
                      "orders": sum(x[2] for x in rows), "victims": r.get("victims"),
                      "score_random_policy": r["score"], "wall_s": round(time.time() - t0, 1),
                      "maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}
            ref = stored_dry(j) if seed == 0 else None
            if ref is not None:
                same = (ref["calls"] == res[k]["calls"] and ref["chars"] == res[k]["prompt_chars"]
                        and ref.get("orders", res[k]["orders"]) == res[k]["orders"]
                        and ref.get("score", r["score"]) == r["score"])
                res[k]["equals_original_dry_run"] = bool(same)
                checked += 1
                agree += int(same)
            print(k, res[k], flush=True)
    # amendment A1: the disrupt part's cells on the seven added seeds, rule-based (no model call). Only that each cell
    # builds and runs is recorded (calls, prompt characters, wall time): the score of the random policy is not kept.
    added = {}
    for seed in DISRUPT_EXTRA:
        for j in [job("disrupt", seed, model="dry", mission=mi, design=d) for mi in DISRUPT_MISSIONS
                  for d in DISRUPT_DESIGNS]:
            rows, t0 = [], time.time()
            rec = episode(j, None, tmp, policy=SR.dry_policy(rows))
            added[f"s{seed}|{j['part']}|{j['cell']}|{j['design']}"] = {
                "calls": len(rows), "prompt_chars": sum(x[1] for x in rows), "victims": rec["result"].get("victims"),
                "wall_s": round(time.time() - t0, 1)}
    print(f"amendment A1: {len(added)} disrupt cells on seeds {DISRUPT_EXTRA[0]} to {DISRUPT_EXTRA[-1]} run with the "
          f"rule-based policy ({min(v['calls'] for v in added.values())} to {max(v['calls'] for v in added.values())} "
          "calls each)", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"seed 0 against the original studies' stored dry runs: {agree} of {checked} cells identical", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"written": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                               "development_seed": DEV_SEED, "original_dry_runs_compared": checked,
                               "original_dry_runs_identical": agree, "cells": res,
                               "disrupt_cells_on_the_added_seeds": added}, indent=1))
    return res


# ----------------------------------------------------------------------------- fake run (no model call)
def fake_reply(model, system, user) -> str:
    """Option 1 for every decision and every order requested."""
    lines = [f"{lab} {i}: 1" for lab, i in re.findall(r"^(DRONE|GROUP) (\d+): <option", user or "", flags=re.M)]
    return "\n".join(lines + ["DECISION: 1"])


class FakeBackend:
    def __init__(self):
        from natureswarm.llm import FakeLLM
        self.llm = FakeLLM(fake_reply)
        self.stats = self.llm.stats

    def generate(self, model, user, system=None, **kw):
        return self.llm.generate(model, user, system, **kw)

    def spend(self) -> dict:
        return self.llm.stats.snapshot()["total"]


def fake() -> dict:
    """The whole runner (bindings, the three code paths, meter, claims, ledger, resume, both cap rules) with a fake model
    that answers option 1, in a temporary directory: no call, no spend, nothing kept. Checks that every episode leaves
    one file, that a second pass runs nothing, that the ledger total equals the fake client's spend, that the episode
    rule stops episodes at a small cap and that the call guard stops an episode in flight without leaving a file."""
    tmp = Path(tempfile.mkdtemp(prefix="r14_x4_fake_"))
    bind(tmp)
    bind_stage("main", tmp)
    ledger = tmp / "spend.jsonl"
    js = ([job("scale", DEV_SEED, model=m, world="simple", n=8, design=d) for m in FLASH for d in SCALE_DESIGNS]
          + [job("disrupt", DEV_SEED, model=FLASH[0], mission=mi, design=d) for mi in DISRUPT_MISSIONS
             for d in DISRUPT_DESIGNS]
          + [job("realtime", DEV_SEED, arm=a, world="clustered", n=32) for a in RT_ARMS])
    def stack(proc, limit):
        """A client stack with its own fake backend, as a separate process has its own client"""
        bk = FakeBackend()
        inner = FSR.ArgonGuard(FSR.CallLog(bk, path=tmp / "argon_calls.jsonl", proc=proc),
                               path=tmp / "argon_failures.jsonl", proc=proc)
        return CapGuard(inner, bk, proc, limit, ledger), bk

    c1, b1 = stack("fake-1", 1e9)
    st1 = run_jobs(js, c1, b1, "fake-1", 4, cap=1e9, root=tmp)
    assert st1["ran"] == len(js) and st1["failed"] == 0, st1
    assert all(done(j, tmp) for j in js)
    assert not list(tmp.rglob("*.logs.jsonl")) and len(list(tmp.rglob("*.logs.jsonl.gz"))) == len(js)
    assert not list((tmp / "claims").glob("*.claim"))
    total1 = FSR.ledger_total(ledger)
    assert abs(total1 - b1.spend()["api_cost_usd"]) < 1e-6, (total1, b1.spend())
    eps = [r for r in FSR.ledger_rows(ledger) if r["row"] == "episode"]
    assert len(eps) == len(js) and abs(sum(r["api_usd"] for r in eps) - total1) < 1e-4
    rec = json.loads(ep_path(js[-1], tmp).read_text())
    assert rec["seed"] == DEV_SEED and rec["condition"] == "realistic" and rec["constraints"]["speed"] == [2.78, 18300.0, 86.0]
    assert rec["engine"]["max_output_tokens"] == 32768 and rec["design"] == NSW_ARGON and rec["model"] == ARGON
    rs = json.loads(ep_path(js[0], tmp).read_text())
    assert rs["engine"]["max_output_tokens"] == 700 and rs["engine"]["thinking"] == 0 and rs["seed"] == DEV_SEED
    # resume: a second pass runs nothing and makes no call
    c2, b2 = stack("fake-2", 1e9)
    st2 = run_jobs(js, c2, b2, "fake-2", 4, cap=1e9, root=tmp)
    assert st2["ran"] == 0 and st2["skipped"] == len(js) and not b2.spend().get("calls"), st2
    assert abs(FSR.ledger_total(ledger) - total1) < 1e-9
    # the episode rule: a cap just above the ledger starts nothing new
    more = [job("realtime", DEV_SEED, arm="AM", world="wildfire", n=32)]
    c3, b3 = stack("fake-3", 1e9)
    st3 = run_jobs(more, c3, b3, "fake-3", 1, cap=total1 + 0.5, root=tmp, episode_margin=0.0)
    assert st3["ran"] == 0 and st3["stopped"] == 1 and not done(more[0], tmp) and not b3.spend().get("calls"), st3
    # the same rule with money earmarked for the Flash-Lite parts
    c3b, b3b = stack("fake-3b", 1e9)
    st3b = run_jobs(more, c3b, b3b, "fake-3b", 1, cap=100.0, root=tmp, earmark=lambda: 99.0)
    assert st3b["ran"] == 0 and st3b["stopped"] == 1 and not done(more[0], tmp), st3b
    assert flash_earmark(tmp) > 25.0
    # the call guard: the limit is reached during the episode, which then fails and leaves no file
    c4, b4 = stack("fake-4", total1 + 0.05)
    st4 = run_jobs(more, c4, b4, "fake-4", 1, cap=1e9, root=tmp)
    assert st4["ran"] == 0 and c4.tripped and not done(more[0], tmp), st4
    over = b4.spend()["api_cost_usd"] - 0.05
    assert 0.0 <= over < 0.25, over
    assert abs(FSR.ledger_total(ledger) - (total1 + b4.spend()["api_cost_usd"])) < 1e-6      # the lost spend is counted
    # the real-time cap rule cuts whole seeds, in order
    keep, flash, rows = realtime_seeds(TEST_SEEDS, 60.0, tmp)
    assert keep == list(TEST_SEEDS[:len(keep)]) and 0 < len(keep) < len(TEST_SEEDS), (keep, rows)
    assert [len(jobs((p_,))) for p_ in PARTS] == [168, 168, 56] and len(jobs()) == 392
    assert {j["seed"] for j in jobs(("disrupt",))} == set(DISRUPT_SEEDS) and len(DISRUPT_SEEDS) == 14
    assert not jobs(("scale", "realtime"), DISRUPT_EXTRA) and len(jobs(seeds=DISRUPT_EXTRA)) == 84
    assert DEV_SEED not in DISRUPT_SEEDS and not set(DISRUPT_EXTRA) & set(TEST_SEEDS)
    wave, wrows = next_wave(TEST_SEEDS, HARD_CAP, tmp)
    assert wave == list(TEST_SEEDS[:FIRST_WAVE]) and wrows["complete_seeds"] == [], (wave, wrows)
    for s_ in TEST_SEEDS[:FIRST_WAVE]:               # once the first seeds are stored, the wave is every seed that fits
        for j in jobs(("realtime",), (s_,)):
            q = ep_path(j, tmp)
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_text("{}")
    wave2, wrows2 = next_wave(TEST_SEEDS, HARD_CAP, tmp, skip=set(wave))
    assert wrows2["complete_seeds"] == list(TEST_SEEDS[:FIRST_WAVE]) and wave2 == list(TEST_SEEDS[FIRST_WAVE:]), wrows2
    assert next_wave(TEST_SEEDS, HARD_CAP, tmp, skip=set(TEST_SEEDS))[0] == []
    res = {"episodes": len(js), "first_pass": st1, "second_pass": st2, "episode_rule": st3, "call_guard": st4,
           "call_guard_overshoot_usd": round(over, 4), "fake_spend_usd": round(total1, 4),
           "realtime_seeds_at_cap_60": keep, "realtime_rule": rows, "first_wave": wave, "second_wave": wave2}
    shutil.rmtree(tmp, ignore_errors=True)
    print("fake run passed:", json.dumps(res, indent=1))
    return res


# ----------------------------------------------------------------------------- replay of stored episodes (no call)
def original_episodes() -> list:
    """(job, stored file) of every original episode that the pooled analysis uses (scripts/r14_x4.py ORIG_SEEDS): the
    scale study and the information-load study (seeds 0-2), the robustness, development and confirmation studies
    (coordinator: working and silent base seeds 0-4, radio loss seeds 3-5; NatureSwarm: radio loss seeds 3-5) and the
    real-time study (seeds 0-2)."""
    nc, out = ROOT / "experiments/nc", []
    for m in FLASH:
        for w in SCALE_WORLDS:
            for n in SCALE_SIZES:
                for d in SCALE_DESIGNS:
                    base = nc / ("info_load/span/rescue" if d == NSW_NEIGHBOUR else "span/rescue")
                    out += [(job("scale", s, model=m, world=w, n=n, design=d), base / m / f"{w}-{n}" / d / f"s{s}.json")
                            for s in (0, 1, 2)]
        for mi, d, seeds in (("rescue-clustered", COORD, range(5)), ("rescue-basefail", COORD, range(5)),
                             ("rescue-blackout", COORD, (3, 4, 5)), ("rescue-blackout", NSW_NETWORK, (3, 4, 5))):
            for s in seeds:
                ps = [nc / r / m / mi / d / f"s{s}.json" for r in ("rescue_robust", "design_dev/rescue",
                                                                   "design_confirm/rescue")]
                out.append((job("disrupt", s, model=m, mission=mi, design=d), next(p for p in ps if p.exists())))
    for w in RT_WORLDS:
        for n in RT_SIZES:
            for a in RT_ARMS:
                out += [(job("realtime", s, arm=a, world=w, n=n),
                         nc / "realtime_crossing/main/realistic" / ARGON / f"rt-{w}-{n}" / RT_ARMS[a] / f"s{s}.json")
                        for s in (0, 1, 2)]
    return out


class CacheMiss(RuntimeError):
    pass


def cache_only_backend():
    """The run's client stack with the network removed: a call that is not in the call cache (.cache/llm) raises."""
    os.environ.setdefault("GEMINI_API_KEY", "placeholder")
    bk = FSR.Router(8, True, 8, 0)

    def no_network(model, body, key):
        raise CacheMiss("a call of this episode is not in the call cache")
    bk.argon._request = no_network
    bk.cheap._request = no_network
    return bk


def replay(out: Path = None) -> dict:
    """Every original episode of the pooled analysis, rerun through this runner's code path with its own seed from the
    call cache alone (no network, no spend, written to a temporary directory). An episode whose calls are all still in
    the cache must reproduce its stored score, call count and prompt tokens: this runner then sends the original
    study's prompts with the original settings. An episode whose first call is not in the cache cannot be replayed (the
    cache no longer holds it, or the original ran without the cache)."""
    out = out or OUT / "replay_check.json"
    tmp = Path(tempfile.mkdtemp(prefix="r14_x4_replay_"))
    bind(tmp)
    bind_stage("main", tmp)
    bk = cache_only_backend()
    rows = []
    for j, stored in original_episodes():
        ref = json.loads(stored.read_text())
        meter = Meter(FSR.ArgonGuard(bk, path=tmp / "argon_failures.jsonl", proc="replay"))
        row = {"part": j["part"], "model": j["model"], "cell": j["cell"], "design": j["design"], "seed": j["seed"],
               "stored": str(stored.relative_to(ROOT)), "stored_score": ref["result"]["score"],
               "stored_calls": ref["llm"]["calls"]}
        try:
            rec = episode(j, meter, tmp)
            row.update(replayed=True, score=rec["result"]["score"], calls=rec["llm"]["calls"],
                       same=bool(rec["result"]["score"] == ref["result"]["score"]
                                 and rec["llm"]["calls"] == ref["llm"]["calls"]
                                 and rec["llm"]["prompt_tokens"] == ref["llm"]["prompt_tokens"]))
        except CacheMiss:
            row.update(replayed=False, calls_found_before_the_miss=meter.cached)
        rows.append(row)
    assert not float(bk.spend().get("api_cost_usd", 0.0)) and not bk.spend().get("api_calls"), "the replay made a call"
    shutil.rmtree(tmp, ignore_errors=True)
    summ = {}
    for r in rows:
        k = f"{r['part']}|{r['model']}|{r['design']}"
        b_ = summ.setdefault(k, {"episodes": 0, "replayed": 0, "identical": 0, "partly_cached": 0})
        b_["episodes"] += 1
        b_["replayed"] += int(r["replayed"])
        b_["identical"] += int(bool(r.get("same")))
        b_["partly_cached"] += int((not r["replayed"]) and r["calls_found_before_the_miss"] > 0)
    for k, v in summ.items():
        print(k, v, flush=True)
    res = {"written": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "summary": summ,
           "episodes": len(rows), "replayed": sum(r["replayed"] for r in rows),
           "identical": sum(bool(r.get("same")) for r in rows),
           "replayed_but_different": [r for r in rows if r["replayed"] and not r["same"]], "rows": rows}
    print({k: res[k] for k in ("episodes", "replayed", "identical")}, "different:", len(res["replayed_but_different"]),
          flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    return res


# ----------------------------------------------------------------------------- registration gate
def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def registered(committed: bool, approved: bool = False) -> tuple:
    """Smoke test: the registration file exists. Main run: the file is committed and the person who starts the run
    passes --registration-approved, which says that the registration has been reviewed and that this experiment was
    told to proceed (work-in-progress snapshots also commit files, so a commit alone does not show a review). Later
    amendments are written into the file before the change they describe."""
    rel = str(PREREG.relative_to(ROOT))
    if not PREREG.exists():
        return False, f"{rel} is missing"
    if committed and not git("log", "-1", "--format=%H", "--", rel):
        return False, f"{rel} is not committed"
    if committed and not approved:
        return False, "--registration-approved was not given (the registration is reviewed before the main run)"
    return True, "ok"


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "dry", "fake", "replay", "smoke", "run", "status"])
    ap.add_argument("--part", default="all", choices=["all", *PARTS])
    ap.add_argument("--seeds", default="", help="comma-separated subset of the test seeds")
    ap.add_argument("--models", default="")
    ap.add_argument("--parallel", type=int, default=0, help="episodes at once (default: 8, real time 28, smoke 4)")
    ap.add_argument("--concurrency", type=int, default=64, help="Flash-Lite calls at once")
    ap.add_argument("--argon-concurrency", type=int, default=32, help="Gemini 4 Argon calls at once")
    ap.add_argument("--cap", type=float, default=HARD_CAP)
    ap.add_argument("--registration-approved", action="store_true",
                    help="main run only: the registration has been reviewed and committed, and the run was told to start")
    a = ap.parse_args()
    os.chdir(ROOT)                                # the call cache (.cache/llm) is relative to the repository root
    if a.cmd == "plan":
        print(json.dumps(plan(), indent=1))
        return
    if a.cmd == "status":
        return status()
    if a.cmd == "dry":
        dry()
        return
    if a.cmd == "fake":
        fake()
        return
    if a.cmd == "replay":
        replay()
        return
    ledger = OUT / "spend.jsonl"
    proc = f"{a.cmd}-{os.getpid()}"
    if a.cmd == "smoke":
        ok, why = registered(committed=False)
        if not ok:
            raise SystemExit(f"the smoke test needs the registration: {why}")
        if any(r.get("row") == "episode" and r.get("stage") == "main" for r in FSR.ledger_rows(ledger)):
            raise SystemExit("the main run has started: the smoke test is over")
        bind()
        bind_stage("smoke")
        cap = min(a.cap, SMOKE_CAP)
        client, backend = make_client(proc, cap - SMOKE_CALL_MARGIN, OUT, a.concurrency, a.argon_concurrency)
        js = smoke_jobs()
        left = [j for j in js if not done(j)]
        print(f"smoke: {len(js)} episodes on seed {DEV_SEED} ({len(left)} not stored); ledger "
              f"${FSR.ledger_total(ledger):.3f}; cap ${cap:.2f}", flush=True)
        if not left or FSR.ledger_total(ledger) + min(base_projection(j) for j in left) > cap:
            print("smoke: nothing is run (every episode is stored, or the smoke cap does not fund another)", flush=True)
            return
        ping(client, sorted({j["model"] for j in left}), ledger, proc)
        st = run_jobs(js, client, backend, proc, a.parallel or 4, cap, reserve=1.0, episode_margin=0.0)
        print(f"smoke done: {st}; ledger ${FSR.ledger_total(ledger):.3f}", flush=True)
        return
    ok, why = registered(committed=True, approved=a.registration_approved)
    if not ok:
        raise SystemExit(f"the main run needs the reviewed and committed registration: {why}")
    cap = min(a.cap, HARD_CAP)
    parts = PARTS if a.part == "all" else (a.part,)
    seeds = tuple(int(x) for x in a.seeds.split(",")) if a.seeds else None
    allowed = set().union(*(PART_SEEDS[p] for p in parts))
    if seeds is not None and not set(seeds) <= allowed:
        raise SystemExit(f"only the registered test seeds of the requested parts run: {sorted(set(seeds) - allowed)} "
                         "are not registered for them")
    rt_seeds = [s for s in TEST_SEEDS if seeds is None or s in seeds]
    bind()
    bind_stage("main")
    client, backend = make_client(proc, cap - CALL_MARGIN, OUT, a.concurrency, a.argon_concurrency)
    todo = [j for j in jobs(parts, seeds) if not done(j)]
    if not todo:
        print("every episode of the requested parts and seeds is stored: nothing is run", flush=True)
        return
    ping(client, sorted({j["model"] for j in todo}), ledger, proc)
    for part in parts:                            # the Flash-Lite parts first, then real time (the cap rule's order)
        if part != "realtime":
            js = jobs((part,), seeds)
            if a.models:
                js = [j for j in js if j["model"] in a.models.split(",")]
            left = [j for j in js if not done(j)]
            print(f"{part}: {len(js)} episodes ({len(left)} to run); ledger ${FSR.ledger_total(ledger):.3f}; "
                  f"cap ${cap:.2f}", flush=True)
            st = run_jobs(js, client, backend, proc, a.parallel or 8, cap)
            print(f"{part} done: {st}; ledger ${FSR.ledger_total(ledger):.3f}", flush=True)
            continue
        tried = set()
        while True:                               # waves of whole seeds, each funded at the costs measured so far
            keep, rows = next_wave(rt_seeds, cap, skip=tried)
            FSR.ledger_write({"row": "plan", "proc": proc, "part": part, **rows}, ledger)
            print(f"realtime: the cap rule's next wave is seeds {keep}: {json.dumps(rows)}", flush=True)
            if not keep:
                break
            js = jobs((part,), keep)
            st = run_jobs(js, client, backend, proc, a.parallel or 28, cap, earmark=flash_earmark)
            print(f"realtime wave {keep} done: {st}; ledger ${FSR.ledger_total(ledger):.3f}", flush=True)
            tried |= set(keep)
            if st["failed"] or st["stopped"]:     # a failed or refused episode: stop; the same command resumes
                print("realtime: an episode failed or was refused by the cap; no further wave is started", flush=True)
                break

if __name__ == "__main__":
    main()
