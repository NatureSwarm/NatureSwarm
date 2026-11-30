#!/usr/bin/env python3
"""Round 14, experiment X-1: NatureSwarm and response-threshold drones against the strongest central designs, in worlds
without independent districts, with reliable links, a silent base and radio loss (registration:
registrations/prereg_r14_x1.md).

This file adds no simulation code. It composes classes that exist and runs them:

  worlds      shared   one 35 x 35 area with one base and 64 drones, the victim site groups multiplied by 8
                       (scripts/nc_shared_area_run.py shared_config, amendment A1 of prereg_shared_area.md)
              coupled  eight districts with 64 drones, coupling c = 0.75: three quarters of every donor district's
                       victims lie in its hotspot (rescueenv/coupled.py, prereg_coupled_worlds.md)
              each in the simple and the complex kind (rescueenv/span.py WORLDS)
  conditions  reliable the base network reaches every drone (the configuration of those studies)
              silent   the base network relays, stores and posts nothing from time step 15 to 44
                       (rescueenv/events.py EventMixin, event base-outage with start 15, end 45, every base)
              radio    radios reach 3 cells instead of 12 during the whole episode and the base network reaches only
                       drones in radio contact (RescueConfig comms = 3.0, SpanConfig base_reach = False: the radio of
                       rescueenv/span.py; the same dynamics as the event radio-cut over the whole episode, checked by
                       the dry run)
  designs     mosaic-11101-con-f10  NatureSwarm, default setting: relay between neighbours, reports fade after 10 steps
              threshold2-v2         response-threshold drones
              centre-tool           the coordinator with the planner tool (rescueenv/centre_plus.py)
              hierarchy2            the two-level coordinator (rescueenv/realtime.py through rescueenv/span.py)
              centre-local1         the coordinator with each drone's own-district options, deciding at every time step
                                    (rescueenv/centre_cadence.py, coord_every = 1)
              hierarchy             the coordinator (reference)
              centre-greedy         the greedy planner alone, no language model (reference, free)
  models      Gemini 2.5 Flash-Lite and Gemini 3.1 Flash-Lite with the span runner's engine settings
              (scripts/nc_span_run.py engine_settings; temperature 0.7; per-call seeds from the episode seed)

Test seeds 140100 to 140107; development seeds 140190 and 140191 (dry run, fake run, smoke test), which enter no test.

One process per episode (the number of drones per district is a module-level setting of rescueenv/span.py, 64 in the
shared area and 8 in the coupled world). Results: experiments/r14/x1/
  episodes/<model>/<family>-<kind>-64/<condition>/<design>/s<seed>.json   one file per episode (never rerun if present)
  dev/...                                                                   the same layout for development seeds
  spend.jsonl      the ledger: one row per episode, per failed attempt and per orphaned attempt, with the spend of
                   its uncached calls and the list price of all its calls (no score is written to it)
  held/            one file per episode in flight: its reserve and the spend of its calls so far
  logs/            gzipped decision logs (not tracked by git)
  dry_run.json     the rule-based dry run (calls, prompt characters, checks)
The call cache of this study is kept per seed on /dev/shm/r14_x1/cache (never in the repository) and removed when a
seed block is complete. A silent-base episode runs after the reliable episode of the same cell, so the calls of time
steps 0 to 14 come from the cache and both episodes are identical until the base falls silent.

Spend: US$150 for the whole experiment, smoke test included (CAP); US$2 for the smoke test. No episode starts once the
ledger, the reserves of the episodes in flight (1.5 x their projected cost, or their spend so far if larger) and its
own reserve would pass CAP - 5; no call starts once the ledger plus the spend in flight reaches CAP - 2. A seed block
starts only if the ledger plus 1.25 x its projected cost is at most US$140.

  python3 scripts/r14_x1_run.py plan                  # the registered grid and its projected cost (no call)
  python3 scripts/r14_x1_run.py dry                   # rule-based run of every cell and the identity checks (no call)
  python3 scripts/r14_x1_run.py fake                  # the whole runner with a fake model in a temporary directory
  python3 scripts/r14_x1_run.py smoke                 # four episodes on a development seed, at most US$2
  python3 scripts/r14_x1_run.py run [--seeds ...] [--stage A|B2] [--parallel 6] [--concurrency 8]
  python3 scripts/r14_x1_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import dataclasses
import datetime as dt
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

OUT = ROOT / "experiments/r14/x1"
PREREG = ROOT / "paper_nc/notes/prereg_r14_x1.md"
SHM = Path("/dev/shm/r14_x1")
CAP = 150.0                 # US$, the whole experiment (development and smoke test included)
SMOKE_CAP = 2.0             # US$, the smoke test
EPISODE_MARGIN = 5.0        # no episode starts once ledger + reserves in flight + its reserve would pass cap - this
CALL_MARGIN = 2.0           # no call starts once ledger + spend in flight reaches cap - this
BLOCK_RULE = 140.0          # a seed block starts only if ledger + SAFETY x its projected cost is at most this
SAFETY = 1.25
RESERVE = 1.5               # reserve of an episode in flight: RESERVE x its projected cost
MIN_FREE_GB = 1.5           # no episode starts with less free disk (or less free /dev/shm) than this
ATTEMPTS = 6                # an episode that fails on an API error is rerun (its finished calls come from the cache)
TRANSIENT = ("HTTP 403", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "giving up after", "Timeout",
             "ConnectionError", "RemoteDisconnected", "SSLError", "ProxyError", "Connection")

N = 64                      # drones: the largest team both world families support
COUPLING = 0.75
FAMILIES = ["shared", "coupled"]
KINDS = ["simple", "complex"]
CONDS = ["reliable", "silent", "radio"]
SILENT = (15, 45)           # the base is silent from time step 15 to 44 (first step, first step back up)
RADIO_CELLS = 3.0           # radio range under radio loss (12 otherwise)
G25, G31 = "gemini-2.5-flash-lite", "gemini-3.1-flash-lite"
MODELS = [G25, G31]
PLANNER = "planner"         # the model name of the greedy planner's episodes (no call)
NSW, THR, TOOL, H2, LOC, RAW, PLAN = ("mosaic-11101-con-f10", "threshold2-v2", "centre-tool", "hierarchy2",
                                      "centre-local1", "hierarchy", "centre-greedy")
CENTRAL = [TOOL, H2, LOC]   # the engineered coordinators of the registered tests
STAGE_A = [NSW, TOOL, H2, LOC, RAW]
DESIGNS = [NSW, THR, TOOL, H2, LOC, RAW, PLAN]
LABEL = {NSW: "NatureSwarm", THR: "response-threshold drones", TOOL: "coordinator with the planner tool",
         H2: "two-level coordinator", LOC: "coordinator with own-district options, every time step",
         RAW: "coordinator", PLAN: "greedy planner (no model)"}
TEST_SEEDS = list(range(140100, 140108))
DEV_SEEDS = [140190, 140191]

# US$ list price per episode with reliable links and 64 drones (Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite): means of
# stored episodes of the same or the nearest design (experiments/nc/shared_area, v50/mosaic-coupled-districts,
# coupled_tool, span, v45/options-x-cadence), the shared-area central designs scaled by the dry run's prompt
# characters; NatureSwarm in the shared area is the stored mean of the setting without fading times 1.056, the ratio
# the smoke test measured for the default setting (the registration's table, section 8)
BASE = {
    ("shared", NSW): (0.349, 0.851), ("shared", THR): (0.134, 0.477), ("shared", TOOL): (0.008, 0.019),
    ("shared", H2): (0.041, 0.103), ("shared", LOC): (0.021, 0.048), ("shared", RAW): (0.015, 0.037),
    ("coupled", NSW): (0.115, 0.305), ("coupled", THR): (0.080, 0.229), ("coupled", TOOL): (0.012, 0.030),
    ("coupled", H2): (0.034, 0.085), ("coupled", LOC): (0.039, 0.089), ("coupled", RAW): (0.024, 0.056),
}


# ----------------------------------------------------------------------------- worlds, conditions, designs
def config(family: str, kind: str, cond: str, design: str, n: int = N):
    """The configuration of a cell. shared: scripts/nc_shared_area_run.py shared_config (it sets the number of drones
    per district of rescueenv/span.py to n and, with 64 drones, the site spacing to 3, for this process). coupled:
    rescueenv/coupled.py coupled_config with c = 0.75. Radio loss and the one-step cadence are configuration fields."""
    from natureswarm.rescueenv import coupled as CW
    from natureswarm.rescueenv import span as RS
    from natureswarm.rescueenv import world as W
    if family == "shared":
        import nc_shared_area_run as SA
        cfg = SA.shared_config(kind, n)
    else:
        if RS.PER_DISTRICT != 8 or W.SITE_SPACING != 4:
            raise RuntimeError("the coupled world needs a process that ran no shared-area cell")
        cfg = CW.coupled_config(kind, n, COUPLING)
    over = {}
    if cond == "radio":
        over.update(comms=RADIO_CELLS, base_reach=False)
    if design == LOC:
        over["coord_every"] = 1
    return dataclasses.replace(cfg, **over) if over else cfg


def silent_event():
    from natureswarm.rescueenv import events as EV
    return dataclasses.replace(EV.EVENTS["base-outage"], start=SILENT[0], end=SILENT[1])


def design_class(cfg, design: str, engine, seed: int) -> tuple:
    """(class, constructor arguments) of a design in the world of cfg: the class of the study that registered it."""
    from natureswarm.rescueenv import centre_cadence as CC
    from natureswarm.rescueenv import centre_plus as CP
    from natureswarm.rescueenv import evo_regimes as E
    from natureswarm.rescueenv import mosaic_adapt as MA
    from natureswarm.rescueenv import realtime as RT
    from natureswarm.rescueenv import span as RS
    from natureswarm.rescueenv.fixes import ORGS as FIX_ORGS, VERSIONS as FIX_VERSIONS
    from natureswarm.rescueenv.orgs import ORGS
    D = cfg.districts
    if design == NSW:
        _, org, spec = E.org_and_spec(MA.con_f10_genome())
        return E.span_classes(D).Mosaic, (cfg, org, engine, seed, spec)
    if design == THR:
        return RS.classes(D).Fix, (cfg, FIX_ORGS[THR], engine, seed, FIX_VERSIONS[THR])
    if design == TOOL:
        return CP.tool_class(D), (cfg, CP.TOOL_ORG, engine, seed)
    if design == H2:
        return RS.classes(D).Real, (cfg, RT.ORGS[H2], engine, seed)
    if design == LOC:
        return CC.local_class(D), (cfg, CC.ORG, engine, seed)
    if design == RAW:
        return RS.classes(D).Rescue, (cfg, ORGS[RAW], engine, seed)
    if design == PLAN:
        return CP.classes(D)[PLAN], (cfg, CP.ORGS[PLAN], engine, seed)
    raise ValueError(design)


def build(family: str, kind: str, cond: str, design: str, engine, seed: int, radio_by_event: bool = False):
    """One mission. radio_by_event (dry run only): radio loss through the event radio-cut over the whole episode
    instead of the configuration, to check that both give the same dynamics."""
    from natureswarm.rescueenv import coupled as CW
    from natureswarm.rescueenv import events as EV
    cfg = config(family, kind, "reliable" if (cond == "radio" and radio_by_event) else cond, design)
    cls, args = design_class(cfg, design, engine, seed)
    if family == "coupled":
        cls = CW.coupled_class(cls)
    if cond == "silent":
        return EV.with_events(cls)(*args, event=silent_event())
    if cond == "radio" and radio_by_event:
        ev = dataclasses.replace(EV.EVENTS["radio-cut"], start=0, end=10 ** 6, cut_comms=RADIO_CELLS)
        return EV.with_events(cls)(*args, event=ev)
    return cls(*args)


# ----------------------------------------------------------------------------- jobs
def job(family, kind, cond, design, model, seed) -> tuple:
    return (family, kind, cond, design, PLANNER if design == PLAN else model, int(seed))


def stage_of(j: tuple) -> str:
    return "B2" if (j[3] == THR and j[4] == G31) else ("B1" if j[3] == THR else "A")


def jobs(seeds=None, stage: str = None, conds=None) -> list:
    """The registered episodes. Stage A: NatureSwarm, the three engineered coordinators and the coordinator with both
    models, and the greedy planner; B1: response-threshold drones with Gemini 2.5 Flash-Lite; B2: with Gemini 3.1
    Flash-Lite (run last, if the budget rule allows)."""
    out = []
    for s in (TEST_SEEDS if seeds is None else seeds):
        for f in FAMILIES:
            for k in KINDS:
                for c in (conds or CONDS):
                    out.append(job(f, k, c, PLAN, PLANNER, s))
                    for m in MODELS:
                        for d in STAGE_A + [THR]:
                            out.append(job(f, k, c, d, m, s))
    return [j for j in out if stage is None or stage_of(j) == stage]


def smoke_jobs() -> list:
    s = DEV_SEEDS[0]
    return [job("shared", "simple", "reliable", NSW, G25, s), job("shared", "simple", "silent", NSW, G25, s),
            job("shared", "simple", "radio", NSW, G25, s), job("shared", "simple", "reliable", H2, G31, s)]


def ep_path(j: tuple, root: Path = None) -> Path:
    f, k, c, d, m, s = j
    sub = "episodes" if s in TEST_SEEDS else "dev"
    return (root or OUT) / sub / m / f"{f}-{k}-{N}" / c / d / f"s{s}.json"


def done(j: tuple, root: Path = None) -> bool:
    return ep_path(j, root).exists()


def key_of(j: tuple) -> str:
    return "__".join(str(x) for x in j)


def twin(j: tuple) -> tuple:
    """The reliable episode of the same cell (whose first 15 time steps a silent-base episode repeats)."""
    return (j[0], j[1], "reliable", j[3], j[4], j[5])


# ----------------------------------------------------------------------------- ledger and reserves
_lock = threading.Lock()


def ledger_rows(root: Path = None) -> list:
    p = (root or OUT) / "spend.jsonl"
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def spent(root: Path = None, stage: str = None) -> float:
    """US$ of uncached calls in the ledger: episodes, failed attempts and orphaned attempts."""
    return sum(float(r.get("api_usd", 0.0)) for r in ledger_rows(root)
               if r.get("row") in ("episode", "failed_attempt", "orphan") and (stage is None or r.get("stage") == stage))


def ledger_write(row: dict, root: Path = None):
    p = (root or OUT) / "spend.jsonl"
    line = json.dumps(dict(row, t=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))) + "\n"
    with _lock:
        p.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(p), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)      # one write per row: rows of several
        try:                                                                      # processes do not interleave
            os.write(fd, line.encode())
        finally:
            os.close(fd)


def held_dir(root: Path = None) -> Path:
    return (root or OUT) / "held"


def held_read(root: Path = None) -> dict:
    out = {}
    d = held_dir(root)
    for f in d.glob("*.json") if d.exists() else []:
        try:
            out[f.stem] = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError):
            continue
    return out


def held_write(key: str, row: dict, root: Path = None):
    d = held_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"{key}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(row))
    os.replace(tmp, d / f"{key}.json")


def held_drop(key: str, root: Path = None):
    try:
        (held_dir(root) / f"{key}.json").unlink()
    except FileNotFoundError:
        pass


def in_flight(root: Path = None, skip: str = None, live_only: bool = False) -> float:
    """US$ held by the episodes in flight: the larger of the reserve and the spend so far (live_only: the spend)."""
    tot = 0.0
    for k, v in held_read(root).items():
        if k != skip:
            live = float(v.get("live", 0.0))
            tot += live if live_only else max(float(v.get("reserve", 0.0)), live)
    return tot


def alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def sweep_orphans(root: Path = None) -> int:
    """Held files of processes that no longer exist: their spend goes to the ledger as an orphaned attempt."""
    n = 0
    for k, v in held_read(root).items():
        if not alive(v.get("pid")) and not alive(v.get("parent")):
            ledger_write({"row": "orphan", "stage": v.get("stage"), "job": v.get("job"), "model": (v.get("job") or [None] * 5)[4],
                          "api_usd": round(float(v.get("live", 0.0)), 6), "error": "process ended without a ledger row"}, root)
            held_drop(k, root)
            n += 1
    return n


def free_gb(path: str = "/") -> float:
    return shutil.disk_usage(path).free / 1e9


# ----------------------------------------------------------------------------- cost projection
def dry_factors(root: Path = None) -> dict:
    """{(family, design, condition): prompt characters relative to the reliable condition} from the dry run. For the
    silent base only the characters from time step 15 on count: the earlier calls repeat the reliable episode and come
    from the call cache."""
    p = (root or OUT) / "dry_run.json"
    if not p.exists():
        p = OUT / "dry_run.json"
    if not p.exists():
        return {}
    cells = json.loads(p.read_text()).get("cells", {})
    out = {}
    for f in FAMILIES:
        for d in DESIGNS:
            base = sum(cells.get(f"{f}|{k}|reliable|{d}", {}).get("chars", 0) for k in KINDS)
            for c in CONDS:
                v = sum(cells.get(f"{f}|{k}|{c}|{d}", {}).get("chars_late" if c == "silent" else "chars", 0)
                        for k in KINDS)
                if base > 0:
                    out[(f, d, c)] = v / base
    return out


_FACT = {}


def measured(root: Path = None) -> dict:
    """{(family, condition, design, model): mean US$ of uncached calls} of this study's finished test episodes (at
    least four per key)."""
    acc = {}
    for r in ledger_rows(root):
        if r.get("row") == "episode" and r.get("stage") in ("A", "B1", "B2"):
            j = r["job"]
            acc.setdefault((j[0], j[2], j[3], j[4]), []).append(float(r["api_usd"]))
    return {k: sum(v) / len(v) for k, v in acc.items() if len(v) >= 4}


def projected(j: tuple, meas: dict = None, root: Path = None) -> float:
    """US$ of uncached calls an episode is expected to cost: this study's measured mean for the same family,
    condition, design and model once four exist, else the table BASE times the dry run's ratio of prompt characters
    in the condition to those with reliable links (the method of prereg_coupled_worlds.md section 7)."""
    f, k, c, d, m, s = j
    if m == PLANNER:
        return 0.0
    if meas and (f, c, d, m) in meas:
        return meas[(f, c, d, m)]
    if "f" not in _FACT:
        _FACT["f"] = dry_factors(root)
    return BASE[(f, d)][MODELS.index(m)] * _FACT["f"].get((f, d, c), 1.0)


def list_cost(model: str, prompt_tokens: float, output_tokens: float) -> float:
    if model == PLANNER:
        return 0.0
    from natureswarm.llm import PRICES_PER_M
    p = PRICES_PER_M[model]
    return (prompt_tokens * p[0] + output_tokens * p[1]) / 1e6


# ----------------------------------------------------------------------------- one episode (child process)
class SpendCap(RuntimeError):
    pass


class Guard:
    """Client wrapper of one attempt at an episode: the spend of its uncached calls, reported to the held file every
    few seconds. It changes no call. No call starts once the ledger total plus the spend in flight of every process
    reaches cap - CALL_MARGIN."""

    def __init__(self, client, cap: float, key: str, held: dict, root: Path = None, stage: str = None):
        self.client, self.stats = client, client.stats
        self.cap, self.key, self.held, self.root, self.stage = cap, key, dict(held), root, stage
        self.api, self.calls = 0.0, 0
        self._lk, self._rep = threading.Lock(), threading.Lock()
        self._t, self._outside = 0.0, 0.0

    def report(self, force: bool = False):
        if not (force or time.time() - self._t > 5.0) or not self._rep.acquire(blocking=force):
            return                                        # one thread reports at a time; the others go on
        try:
            self._t = time.time()
            scope = "smoke" if self.stage == "smoke" else None
            self._outside = spent(self.root, scope) + in_flight(self.root, skip=self.key, live_only=True)
            held_write(self.key, dict(self.held, live=round(self.api, 6), pid=os.getpid()), self.root)
        finally:
            self._rep.release()

    def generate(self, model, user, system=None, **kw):
        self.report()
        margin = 0.05 if self.stage == "smoke" else CALL_MARGIN
        if self._outside + self.api >= self.cap - margin:
            raise SpendCap(f"cap guard: ledger and others US${self._outside:.2f} + this episode US${self.api:.2f} "
                           f"reach US${self.cap - margin:.2f}")
        r = self.client.generate(model, user, system, **kw)
        if not r.cached:
            with self._lk:
                self.api += float(r.cost_usd)
                self.calls += 1
        return r


class Fake:
    """A stand-in for the client (command fake): random valid answers, token counts from the text lengths and their
    list price as spend. No request is made."""

    def __init__(self):
        from natureswarm.llm import Stats
        self.stats = Stats()

    def generate(self, model, user, system=None, **kw):
        from natureswarm.llm import LLMResponse, nominal_cost
        rng = random.Random(hashlib.md5((user + str(kw.get("seed"))).encode()).hexdigest())
        nopt = max([int(x) for x in re.findall(r"^(\d+)\. ", user, flags=re.M)] or [1])
        ids = re.findall(r"^DRONE (\d+): <option number", user, flags=re.M)
        if ids:
            text = "\n".join(f"DRONE {i}: {rng.randint(1, nopt)}" for i in ids)
            if "RECOMMEND:" in user:
                text += "\nRECOMMEND: 0"
        elif "FOCUS" in user:
            text = "\n".join(f"GROUP {i}: 0" for i in re.findall(r"^GROUP (\d+): <", user, flags=re.M))
        else:
            text = f"DECISION: {rng.randint(1, nopt)}"
        pt, ot = (len(user) + len(system or "")) // 4, 40 + 6 * len(ids)
        return LLMResponse(text=text, model=model, prompt_tokens=pt, output_tokens=ot, finish_reason="STOP",
                           cost_usd=nominal_cost(model, pt, ot), latency_s=0.0)


def make_client(seed: int, concurrency: int):
    """The Gemini client of marsi/llm.py with this study's per-seed call cache on /dev/shm. Without a key in the
    environment the placeholder 'proxy-injected' is sent and the session's network proxy puts the real key into the
    request (the convention of the review scripts under paper_nature/notes); no key is read, printed or stored here."""
    if os.environ.get("R14_X1_FAKE"):
        return Fake()
    from natureswarm.llm import LLMClient, LLMError, load_api_key
    try:
        key = load_api_key()
    except LLMError:
        key = "proxy-injected"
    cache = SHM / "cache" / f"s{seed}"
    cache.mkdir(parents=True, exist_ok=True)
    return LLMClient(api_key=key, max_concurrency=concurrency, timeout_s=300, max_retries=30, cache_dir=str(cache))


def engine_for(model: str, seed: int, client=None, policy=None):
    import nc_span_run as SR
    if model == PLANNER or policy is not None:
        st = {"max_output_tokens": 700, "thinking": None, "workers": 32}
    else:
        st = SR.engine_settings("rescue", model)
    return SR.SpanEngine(client if policy is None else None, model, temperature=0.7, base_seed=seed, policy=policy,
                         **st), st


def compact(res: dict) -> dict:
    """The mission's result without the per-step trace and the per-decision choice list (the analysis reads neither)."""
    return {k: v for k, v in res.items() if k not in ("trace", "choices")}


def episode(j: tuple, client, root: Path = None) -> dict:
    """Run one episode and write its file (never if it exists)."""
    f, k, c, d, m, s = j
    p = ep_path(j, root)
    if p.exists():
        return json.loads(p.read_text())
    eng, st = engine_for(m, s, None if m == PLANNER else client)
    t0 = time.time()
    twin_done = bool(c == "silent" and done(twin(j), root))
    mission = build(f, k, c, d, eng, s)
    assert len(mission.drones) == N, len(mission.drones)
    res = mission.run()
    C = eng.rec.rows if eng.rec else []
    pin, pout = sum(x[3] for x in C), sum(x[4] for x in C)
    cfg = mission.cfg
    rec = {"study": "r14_x1", "family": f, "kind": k, "n": N, "coupling": COUPLING if f == "coupled" else None,
           "condition": c, "design": d, "model": m, "seed": s, "victims": len(mission.victims),
           "sites": len(mission.sites), "districts": cfg.districts,
           "config": {"comms": cfg.comms, "base_reach": bool(cfg.base_reach), "coord_every": cfg.coord_every,
                      "coord_floor": cfg.coord_floor, "silent": list(SILENT) if c == "silent" else None},
           "result": compact(res), "llm": eng.stats(), "engine": st, "calls": C,
           "api": {"cost_usd": round(eng.rec.api_cost, 6) if eng.rec else 0.0,
                   "calls": eng.rec.api_calls if eng.rec else 0, "cached": eng.rec.cached if eng.rec else 0},
           "list_usd": round(list_cost(m, pin, pout), 6),
           "truncated": sum(1 for x in C if x[5] in ("MAX_TOKENS", "length")),
           "twin_done": twin_done, "wall_s": round(time.time() - t0, 1)}
    if s in DEV_SEEDS or s == TEST_SEEDS[0]:
        rec["samples"] = eng.samples                     # the first prompts, for inspection
    p.parent.mkdir(parents=True, exist_ok=True)
    if eng.log:
        lp = (root or OUT) / "logs" / p.relative_to(root or OUT).with_suffix(".logs.jsonl.gz")
        lp.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(lp, "wt", compresslevel=6) as fh:
            for row in eng.log:
                fh.write(json.dumps(row, default=str) + "\n")
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(rec, default=str, separators=(",", ":")))
    os.replace(tmp, p)
    return rec


def child(j: tuple, cap: float, concurrency: int, root: Path = None, stage: str = None, sleep=time.sleep) -> int:
    """One episode in its own process, with retries on API errors. Exit code 0: stored; 2: failed; 3: stopped by the
    cap guard."""
    key = key_of(j)
    stage = stage or stage_of(j)
    held = held_read(root).get(key) or {"reserve": 0.0, "job": list(j), "stage": stage}
    held = dict(held, job=list(j), stage=stage, parent=os.getppid())
    client = None if j[4] == PLANNER else make_client(j[5], concurrency)
    code = 2
    try:
        for attempt in range(ATTEMPTS):
            g = Guard(client, cap, key, held, root, stage) if client is not None else None
            try:
                if g is not None:
                    g.report(force=True)
                rec = episode(j, g, root)
                ledger_write({"row": "episode", "stage": stage, "job": list(j), "model": j[4],
                              "api_usd": rec["api"]["cost_usd"], "list_usd": rec["list_usd"], "calls": len(rec["calls"]),
                              "cached": rec["api"]["cached"], "prompt_tokens": sum(x[3] for x in rec["calls"]),
                              "output_tokens": sum(x[4] for x in rec["calls"]), "truncated": rec["truncated"],
                              "parse_failures": rec["llm"]["parse_failures"],
                              "order_failures": rec["llm"]["order_failures"], "wall_s": rec["wall_s"]}, root)
                print(f"[x1] {j[4]} {j[0]}-{j[1]} {j[2]} {j[3]} s{j[5]}: calls {len(rec['calls'])} "
                      f"(cached {rec['api']['cached']}), US${rec['api']['cost_usd']:.4f} (list US${rec['list_usd']:.4f}), "
                      f"{rec['wall_s']:.0f} s", flush=True)
                return 0
            except BaseException as e:  # noqa: BLE001 - every attempt that paid for calls gets a ledger row
                msg = f"{type(e).__name__}: {str(e)[:300]}"
                ledger_write({"row": "failed_attempt", "stage": stage, "job": list(j), "model": j[4], "attempt": attempt,
                              "api_usd": round(g.api if g else 0.0, 6), "error": msg}, root)
                if isinstance(e, SpendCap):
                    print(f"[x1] {key}: stopped by the cap guard ({msg})", flush=True)
                    return 3
                if not isinstance(e, Exception) or attempt + 1 >= ATTEMPTS or not any(x in msg for x in TRANSIENT):
                    print(f"[x1] {key}: FAILED ({msg})", flush=True)
                    if not isinstance(e, Exception):
                        raise
                    import traceback
                    traceback.print_exc()
                    return 2
                pause = min(600.0, 30.0 * 2 ** attempt)
                print(f"[x1] {key}: attempt {attempt} failed ({msg[:120]}); retry in {pause:.0f} s", flush=True)
                sleep(pause)
        return code
    finally:
        held_drop(key, root)


# ----------------------------------------------------------------------------- running a set of episodes (parent)
def run_jobs(js: list, cap: float, parallel: int, concurrency: int, root: Path = None, stage: str = None,
             scope: str = None) -> dict:
    """Each episode in its own process (this file, command job). An episode starts only if the ledger (scope: the
    rows of that stage only, for the smoke test), the reserves in flight and its own reserve stay at or below
    cap - EPISODE_MARGIN (smoke test: cap), and while the disk has room; it waits while only reserves in flight block
    it. Returns counts."""
    sweep_orphans(root)
    meas = measured(root)
    todo = sorted([j for j in js if not done(j, root)], key=lambda j: -projected(j, meas, root))
    out = {"stored": len(js) - len(todo), "ran": 0, "failed": 0, "refused": 0}
    gate = threading.Lock()
    top = cap if scope == "smoke" else cap - EPISODE_MARGIN
    env = dict(os.environ)

    def one(j):
        key = key_of(j)
        hold = max(0.01, RESERVE * projected(j, meas, root)) if j[4] != PLANNER else 0.0
        waited = 0.0
        while True:
            with gate:
                paid = spent(root, scope)
                busy = in_flight(root)
                room = free_gb("/") >= MIN_FREE_GB and (not SHM.parent.exists() or free_gb(str(SHM.parent)) >= MIN_FREE_GB)
                if room and paid + busy + hold <= top:
                    held_write(key, {"reserve": round(hold, 4), "live": 0.0, "pid": os.getpid(), "parent": os.getpid(),
                                     "job": list(j), "stage": stage or stage_of(j)}, root)
                    break
                if paid + hold > top or waited > 4 * 3600:
                    return j, "refused", f"US${paid:.2f} spent + reserve US${hold:.2f} > US${top:.2f}"
            time.sleep(10.0)
            waited += 10.0
        cmd = [sys.executable, str(Path(__file__).resolve()), "job", *map(str, j), "--cap", str(cap),
               "--concurrency", str(concurrency)]
        if root is not None:
            cmd += ["--root", str(root)]
        if stage:
            cmd += ["--as-stage", stage]
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(ROOT))
        sys.stdout.write(r.stdout)
        if r.returncode not in (0, 3):
            sys.stdout.write(f"[x1] {key}: exit {r.returncode}: {r.stderr[-800:]}\n")
        sys.stdout.flush()
        left = held_read(root).get(key)
        if left is not None:                              # the process ended without clearing its held file
            ledger_write({"row": "orphan", "stage": stage or stage_of(j), "job": list(j), "model": j[4],
                          "api_usd": round(float(left.get("live", 0.0)), 6), "error": f"exit {r.returncode}"}, root)
            held_drop(key, root)
        return j, ("ran" if r.returncode == 0 and done(j, root) else "refused" if r.returncode == 3 else "failed"), ""

    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = [ex.submit(one, j) for j in todo]
        for f in as_completed(futs):
            j, what, why = f.result()
            out[what] += 1
            if what == "refused" and why:
                print(f"[x1] {key_of(j)}: not started ({why})", flush=True)
    return out


def purge_cache(seed: int):
    shutil.rmtree(SHM / "cache" / f"s{seed}", ignore_errors=True)


def block(seed: int, stage: str, cap: float, parallel: int, concurrency: int, root: Path = None) -> dict:
    """The episodes of one seed of a stage group ('A' = stages A and B1, 'B2'), reliable links and radio loss first,
    then the silent base (whose first 15 time steps repeat the reliable episode from the call cache). The block
    starts only if the ledger plus SAFETY x its projected cost is at most BLOCK_RULE."""
    js = [j for j in jobs([seed]) if (stage_of(j) == "B2") == (stage == "B2")]
    todo = [j for j in js if not done(j, root)]
    if not todo:
        return {"seed": seed, "stage": stage, "state": "complete"}
    meas = measured(root)
    proj = sum(projected(j, meas, root) for j in todo)
    paid = spent(root)
    rule = min(BLOCK_RULE, cap - EPISODE_MARGIN)
    if paid + SAFETY * proj > rule:
        return {"seed": seed, "stage": stage, "state": "not started", "ledger": round(paid, 2), "projected": round(proj, 2),
                "rule": rule}
    print(f"[x1] block {seed} ({stage}): {len(todo)} episodes to run, projected US${proj:.2f}; ledger US${paid:.2f}",
          flush=True)
    tot = {"ran": 0, "failed": 0, "refused": 0}
    for phase in (["reliable", "radio"], ["silent"]):
        r = run_jobs([j for j in todo if j[2] in phase], cap, parallel, concurrency, root)
        for k in tot:
            tot[k] += r[k]
    complete = all(done(j, root) for j in js)
    if complete and root is None:
        purge_cache(seed)                                 # no later episode shares a call with a complete block
    return {"seed": seed, "stage": stage, "state": "complete" if complete else "incomplete", **tot,
            "ledger": round(spent(root), 2)}


# ----------------------------------------------------------------------------- plan, status
def plan(root: Path = None) -> dict:
    meas = measured(root)
    out = {"episodes": {}, "projected_usd": {}, "per_design": {}}
    for st in ("A", "B1", "B2"):
        js = jobs(stage=st)
        left = [j for j in js if not done(j, root)]
        out["episodes"][st] = {"registered": len(js), "with_model": sum(1 for j in js if j[4] != PLANNER),
                               "stored": len(js) - len(left)}
        out["projected_usd"][st] = round(sum(projected(j, meas, root) for j in left), 2)
    for d in STAGE_A + [THR]:
        for m in MODELS:
            js = [j for j in jobs() if j[3] == d and j[4] == m]
            out["per_design"][f"{d}|{m}"] = round(sum(projected(j, meas, root) for j in js), 2)
    out["per_seed_block_usd"] = {st: round(sum(projected(j, meas, root) for j in jobs([TEST_SEEDS[0]])
                                               if (stage_of(j) == "B2") == (st == "B2")), 2) for st in ("A+B1", "B2")}
    out["ledger_usd"] = round(spent(root), 3)
    out["ledger_smoke_usd"] = round(spent(root, "smoke"), 3)
    out["total_if_all_run_usd"] = round(out["ledger_usd"] + sum(out["projected_usd"].values()), 2)
    out["cap_usd"] = CAP
    return out


def status(root: Path = None):
    print(f"ledger US${spent(root):.3f} of US${CAP:.0f} (smoke test US${spent(root, 'smoke'):.3f}); in flight "
          f"US${in_flight(root):.2f}; free disk {free_gb('/'):.1f} GB")
    for s in TEST_SEEDS:
        row = []
        for st in ("A", "B1", "B2"):
            js = jobs([s], stage=st)
            row.append(f"{st} {sum(done(j, root) for j in js)}/{len(js)}")
        print(f"  seed {s}: " + ", ".join(row))
    bad = [r for r in ledger_rows(root) if r.get("row") in ("failed_attempt", "orphan")]
    print(f"failed or orphaned attempts in the ledger: {len(bad)} (US${sum(float(r.get('api_usd', 0)) for r in bad):.3f})")


# ----------------------------------------------------------------------------- rule-based dry run and checks
def dry_policy(rows: list):
    """scripts/nc_span_run.py dry_policy (random valid answers) that also records (agent, time step, prompt hash)."""
    import nc_span_run as SR
    inner = SR.dry_policy([])

    def pol(d, rng):
        rows.append((d.agent, d.tick, hashlib.md5((d.system + d.prompt).encode()).hexdigest(),
                     len(d.system) + len(d.prompt)))
        return inner(d, rng)
    return pol


def dry_run_one(f, k, c, d, seed, radio_by_event=False) -> tuple:
    """(result, prompt rows, per time step [drones alive, drones linked to the base network]) with rule-based answers."""
    rows, links = [], []
    eng, _ = engine_for("dry", seed, policy=dry_policy(rows))
    m = build(f, k, c, d, eng, seed, radio_by_event=radio_by_event)
    step = m.step

    def watched(t):                                       # observes the links after each time step; changes nothing
        out = step(t)
        links.append([sum(1 for x in m.drones if x.alive), sum(1 for x in m.drones if x.alive and m.connected.get(x.aid))])
        return out
    m.step = watched
    return m.run(), rows, links


def same(a: dict, b: dict, keys=("score", "rescued", "dead", "curve", "counts", "lost", "tasks")) -> bool:
    return all(a.get(x) == b.get(x) for x in keys)


def dry_family(f: str, seed: int) -> dict:
    """Every cell of one world family with rule-based answers (no call), and the checks of the registration."""
    from natureswarm.rescueenv import centre_cadence as CC
    from natureswarm.rescueenv import centre_plus as CP
    from natureswarm.rescueenv import coupled as CW
    from natureswarm.rescueenv import mosaic_adapt as MA
    from natureswarm.rescueenv import span as RS
    cells, checks = {}, []
    for k in KINDS:
        base = {}
        for c in CONDS:
            for d in DESIGNS:
                res, rows, links = dry_run_one(f, k, c, d, seed)
                cn = res["counts"]
                link = cn.get("link_ticks", 0) / max(1, cn.get("alive_ticks", 1))
                coord_ticks = [x[0] for x in res.get("span", {}).get("calls", [])]
                cells[f"{f}|{k}|{c}|{d}"] = {"calls": len(rows), "chars": sum(r[3] for r in rows),
                                             "chars_late": sum(r[3] for r in rows if r[1] >= SILENT[0]),
                                             "score": round(res["score"], 4), "victims": res["victims"],
                                             "link_share": round(link, 3), "coord_calls": cn.get("coord_calls", 0)}
                if c == "reliable":
                    base[d] = (res, rows)
                    checks.append((f"{f} {k} {d}: with reliable links every drone is linked to the base network",
                                   all(a == b for a, b in links)))
                if c == "silent":
                    r0, rows0 = base[d][:2]
                    early = lambda rr: sorted((a, t, h) for a, t, h, _ in rr if t < SILENT[0])   # noqa: E731
                    checks.append((f"{f} {k} {d}: silent base repeats the reliable episode through time step 14 "
                                   "(same prompts, same rescues)",
                                   early(rows) == early(rows0) and res["curve"][:SILENT[0]] == r0["curve"][:SILENT[0]]))
                    checks.append((f"{f} {k} {d}: no drone is linked to the base network in time steps 15 to 44, every "
                                   "drone before and after",
                                   all((b == 0) if SILENT[0] <= t < SILENT[1] else (a == b)
                                       for t, (a, b) in enumerate(links))))
                    if d not in (NSW, THR):
                        checks.append((f"{f} {k} {d}: no order is given while the base is silent",
                                       not any(SILENT[0] <= t < SILENT[1] for t in coord_ticks)))
                    if d == NSW:
                        checks.append((f"{f} {k} {d}: NatureSwarm makes the same choices with a silent base (rule-based)",
                                       same(res, r0, ("score", "curve", "tasks", "lost"))))
                if c == "radio":
                    ev, _, links_ev = dry_run_one(f, k, c, d, seed, radio_by_event=True)
                    checks.append((f"{f} {k} {d}: radio loss by configuration equals the event radio-cut over the "
                                   "whole episode", same(res, ev) and links == links_ev))
                    checks.append((f"{f} {k} {d}: radio loss cuts links to the base network", link < 0.9))
        # the reliable cells are the classes of the studies that registered them
        cfg = config(f, k, "reliable", RAW)
        ref = {}
        if f == "shared":
            for d in (RAW, THR, H2):
                ref[d] = lambda e, s, d=d: RS.make_cfg(cfg, d, e, s)
            ref[TOOL] = lambda e, s: CP.make_tool_cfg(cfg, e, s)
            ref[PLAN] = lambda e, s: CP.make_cfg(cfg, PLAN, e, s)
            ref[LOC] = lambda e, s: CC.make_cfg(dataclasses.replace(cfg, coord_every=1), e, s)
            ref[NSW] = lambda e, s: MA.make_con_f10(cfg, e, s)
        else:
            from natureswarm.rescueenv import v50_coupled_mosaic as V
            for d in (RAW, THR, PLAN):
                ref[d] = lambda e, s, d=d: CW.make(k, N, d, e, s, COUPLING)
            ref[TOOL] = lambda e, s: V.make_tool(k, N, e, s, COUPLING)
            ref[NSW] = lambda e, s: V.make_con_f10(k, N, e, s, COUPLING)
        for d, mk in ref.items():
            eng, _ = engine_for("dry", seed, policy=dry_policy([]))
            checks.append((f"{f} {k} {d}: the reliable cell is the earlier study's episode (rule-based)",
                           same(mk(eng, seed).run(), base[d][0])))
        if f == "coupled":
            lg = base[RAW][0]["coupled"]
            checks.append((f"{f} {k}: coupling 0.75 with hotspots B1 and C2, no shortfall",
                           lg["c"] == COUPLING and lg["hotspots"] == [1, 6] and lg["shortfall"] == 0))
        else:
            v = base[RAW][0]["victims"]
            checks.append((f"{f} {k}: one area with {v} victims", v == (144 if k == "simple" else 192)))
    out = [[a, bool(b)] for a, b in checks]
    if f == "shared":
        out += replay_checks()
    return {"cells": cells, "checks": out}


def replay_checks() -> list:
    """Two stored shared-area episodes (64 drones) replayed through this runner's path from the repository's call
    cache only (a miss is reported, never requested)."""
    import nc_coupled_run as NC
    import nc_span_run as SR
    out = []
    for kind, d, m, s in (("simple", RAW, G25, 0), ("complex", THR, G25, 1)):
        p = ROOT / f"experiments/nc/shared_area/{m}/{kind}-64/{d}/s{s}.json"
        name = f"replay of the stored shared-area episode {kind}-64 {d} seed {s} from the call cache"
        if not p.exists():
            out.append([name + " (no stored episode)", None])
            continue
        old = json.loads(p.read_text())["result"]
        eng = SR.SpanEngine(NC.cache_only_client(), m, temperature=0.7, base_seed=s, **SR.engine_settings("rescue", m))
        try:
            res = json.loads(json.dumps(build("shared", kind, "reliable", d, eng, s).run(), default=str))
            out.append([name, bool(all(res[x] == old[x] for x in ("score", "curve", "counts", "choices"))
                                   and eng.rec.api_calls == 0)])
        except LookupError:
            out.append([name + " (not in the cache)", None])
    return out


def dry(seed: int = DEV_SEEDS[0], root: Path = None) -> dict:
    res = {"seed": seed, "cells": {}, "checks": []}
    for f in FAMILIES:                                    # one process per family (drones per district)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as fh:
            tmp = fh.name
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "dry-family", f, "--seed", str(seed),
                            "--tmp", tmp], cwd=str(ROOT), capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"dry run of {f} failed: {r.stderr[-1500:]}")
        part = json.loads(Path(tmp).read_text())
        os.unlink(tmp)
        res["cells"].update(part["cells"])
        res["checks"] += part["checks"]
    res["passed"] = sum(1 for _, ok in res["checks"] if ok)
    res["failed"] = [a for a, ok in res["checks"] if ok is False]
    res["skipped"] = [a for a, ok in res["checks"] if ok is None]
    p = (root or OUT) / "dry_run.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1))
    return res


# ----------------------------------------------------------------------------- the runner with a fake model
def fake() -> dict:
    """The runner end to end in a temporary directory with a fake model (no request): blocks, the two phases, the
    ledger, resuming, the cap rule and the guard. The fake model's spend is the list price of its fake tokens."""
    tmp = Path(tempfile.mkdtemp(prefix="r14_x1_fake_"))
    os.environ["R14_X1_FAKE"] = "1"
    out = {}
    try:
        some = [j for j in jobs([TEST_SEEDS[0]]) if j[0] == "coupled" and j[1] == "simple" and j[4] in (G25, PLANNER)
                and j[3] in (RAW, TOOL, LOC, PLAN)]
        r1 = run_jobs([j for j in some if j[2] != "silent"], 150.0, 4, 4, tmp)
        r2 = run_jobs([j for j in some if j[2] == "silent"], 150.0, 4, 4, tmp)
        paid = spent(tmp)
        rows = [r for r in ledger_rows(tmp) if r["row"] == "episode"]
        out["episodes"] = (r1, r2)
        assert r1["ran"] + r2["ran"] == len(some) == len(rows) and r1["failed"] == r2["failed"] == 0, (r1, r2, len(some))
        assert abs(paid - sum(json.loads(ep_path(j, tmp).read_text())["api"]["cost_usd"] for j in some)) < 1e-6
        assert all("score" not in r for r in ledger_rows(tmp)), "no score in the ledger"
        sil = json.loads(ep_path(next(j for j in some if j[2] == "silent" and j[3] == RAW), tmp).read_text())
        assert sil["twin_done"] and sil["config"]["silent"] == list(SILENT)
        r3 = run_jobs(some, 150.0, 4, 4, tmp)                                    # resuming: nothing runs twice
        assert r3["ran"] == 0 and r3["stored"] == len(some) and abs(spent(tmp) - paid) < 1e-9, r3
        more = [j for j in jobs([TEST_SEEDS[1]]) if j[0] == "coupled" and j[4] == G25 and j[3] in (RAW, LOC)
                and j[2] == "reliable"]
        cap = paid + EPISODE_MARGIN + 0.9 * RESERVE * min(projected(j, root=tmp) for j in more)   # room for no reserve
        r4 = run_jobs(more, cap, 2, 4, tmp)
        assert r4["ran"] == 0 and r4["refused"] == len(more), r4                 # the episode rule refuses them
        cap2 = spent(tmp) + CALL_MARGIN + 0.004                                  # the guard stops calls mid-episode
        held_write(key_of(more[0]), {"reserve": 0.0, "live": 0.0, "pid": os.getpid(), "parent": os.getpid(),
                                     "job": list(more[0]), "stage": "A"}, tmp)
        code = subprocess.run([sys.executable, str(Path(__file__).resolve()), "job", *map(str, more[0]), "--cap",
                               str(cap2), "--concurrency", "4", "--root", str(tmp)], capture_output=True, text=True,
                              cwd=str(ROOT), env=dict(os.environ)).returncode
        last = ledger_rows(tmp)[-1]
        assert code == 3 and last["row"] == "failed_attempt" and "SpendCap" in last["error"], (code, last)
        assert not done(more[0], tmp) and not held_read(tmp) and spent(tmp) <= cap2 - CALL_MARGIN + 0.02
        held_write("gone", {"reserve": 1.0, "live": 0.123, "pid": 2 ** 22 + 7, "parent": 2 ** 22 + 9, "job": list(more[1]),
                            "stage": "A"}, tmp)
        before = spent(tmp)
        assert sweep_orphans(tmp) == 1 and abs(spent(tmp) - before - 0.123) < 1e-9 and not held_read(tmp)
        b = block(TEST_SEEDS[2], "A", spent(tmp) + 1.0, 2, 4, tmp)               # the block rule
        assert b["state"] == "not started", b
        out.update(ledger=round(spent(tmp), 4), rows=len(ledger_rows(tmp)), refused=r4["refused"], guard_exit=code)
    finally:
        os.environ.pop("R14_X1_FAKE", None)
        shutil.rmtree(tmp, ignore_errors=True)
    return out


# ----------------------------------------------------------------------------- registration and seeds
def seed_used_elsewhere(seed: int) -> list:
    """Stored files outside this study whose name carries the seed as an episode seed."""
    r = subprocess.run(["find", str(ROOT / "experiments"), "-path", str(OUT), "-prune", "-o", "(", "-name",
                        f"s{seed}.*", "-o", "-name", f"*[-_]s{seed}[-_.]*", "-o", "-name", f"*seed{seed}*", ")",
                        "-print"], capture_output=True, text=True)
    return [x for x in r.stdout.splitlines() if x.strip()]


def registered() -> tuple:
    """(ok, why): the registration exists and is committed (the main run refuses to start otherwise)."""
    if not PREREG.exists():
        return False, f"{PREREG.relative_to(ROOT)} does not exist"
    r = subprocess.run(["git", "log", "--format=%H", "--", str(PREREG.relative_to(ROOT))], cwd=str(ROOT),
                       capture_output=True, text=True)
    if not r.stdout.strip():
        return False, "the registration is not committed yet"
    return True, r.stdout.split()[0][:9]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "dry", "dry-family", "fake", "smoke", "run", "status", "job"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--seeds", default="", help="comma-separated subset of the test seeds")
    ap.add_argument("--stage", default="all", choices=["all", "A", "B2"], help="A = stages A and B1; B2 last")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--cap", type=float, default=CAP)
    ap.add_argument("--root", default="")
    ap.add_argument("--as-stage", default="")
    ap.add_argument("--seed", type=int, default=DEV_SEEDS[0])
    ap.add_argument("--tmp", default="")
    a = ap.parse_args()
    os.chdir(ROOT)
    root = Path(a.root) if a.root else None
    cap = min(a.cap, CAP)
    if a.cmd == "job":
        f, k, c, d, m, s = a.args
        sys.exit(child((f, k, c, d, m, int(s)), cap, a.concurrency, root, a.as_stage or None))
    if a.cmd == "dry-family":
        Path(a.tmp).write_text(json.dumps(dry_family(a.args[0], a.seed)))
        return
    if a.cmd == "plan":
        print(json.dumps(plan(root), indent=1))
        return
    if a.cmd == "status":
        status(root)
        return
    if a.cmd == "dry":
        r = dry(a.seed, root)
        for key, v in r["cells"].items():
            print(f"{key:55s} calls {v['calls']:5d} chars {v['chars'] / 1e6:6.2f}M linked {v['link_share']:.2f} "
                  f"coordinator calls {v['coord_calls']}")
        print(f"checks passed {r['passed']}, failed {len(r['failed'])}, skipped {len(r['skipped'])}")
        for x in r["failed"]:
            print("FAILED:", x)
        for x in r["skipped"]:
            print("skipped:", x)
        sys.exit(1 if r["failed"] else 0)
    if a.cmd == "fake":
        print(json.dumps(fake(), indent=1, default=str))
        return
    if a.cmd == "smoke":
        js = smoke_jobs()
        assert all(j[5] in DEV_SEEDS for j in js) and len(js) <= 4
        cap = min(cap, SMOKE_CAP)
        print(f"smoke test: {len(js)} episodes on development seed {js[0][5]}, at most US${cap:.2f}; smoke spend so far "
              f"US${spent(root, 'smoke'):.3f}", flush=True)
        for phase in (["reliable", "radio"], ["silent"]):
            r = run_jobs([j for j in js if j[2] in phase], cap, a.parallel, a.concurrency, root, stage="smoke",
                         scope="smoke")
            print(json.dumps(r), flush=True)
        print(f"smoke spend US${spent(root, 'smoke'):.4f}")
        return
    # run: the registered episodes in seed blocks
    ok, why = registered()
    if not ok:
        sys.exit(f"refused: {why}; the main run starts only after the registration is committed")
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else list(TEST_SEEDS)
    assert set(seeds) <= set(TEST_SEEDS), "only the registered test seeds run"
    for s in seeds:
        used = seed_used_elsewhere(s)
        assert not used, f"seed {s} appears in {used[:3]}"
    print(f"registration at commit {why}; ledger US${spent(root):.2f} of US${cap:.0f}", flush=True)
    stages = ["A", "B2"] if a.stage == "all" else [a.stage]
    for st in stages:
        for s in seeds:
            b = block(s, st, cap, a.parallel, a.concurrency, root)
            print(f"[x1] {json.dumps(b)}", flush=True)
            if b["state"] == "not started":
                break
    status(root)


if __name__ == "__main__":
    main()
