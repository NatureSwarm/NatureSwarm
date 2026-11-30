#!/usr/bin/env python3
"""Run the pre-registered study of group-level selection with a frontier model (registrations/prereg_evo_span.md).

Regime R3 (rescueenv/evo_span.py: the span-of-control simple world with 16 drones in two districts) is added to
rescueenv/evo_regimes.py by register(); genomes, mutation, stratified start, selection, seeds and the building of every
design are that module's, unchanged. Episodes run through the evolution runner's own code path
(scripts/nc_evo_regimes_run.py: Runner._run, evolve_line) with the span runner's engine settings
(scripts/nc_span_run.py engine_settings, SpanEngine); bind() points the evolution runner's spend ledger at this study
and gives Gemini 4 Argon's calls a reply budget of 2,000 tokens (every other setting and every other model's settings
unchanged). The registered runners stay byte-identical; importing this module changes nothing.

SpanRunner (a subclass of the evolution runner's Runner) adds only bookkeeping: an in-flight reserve per model shared by
every runner of the process (an episode whose reserve does not fit waits for episodes in flight to finish), a hard-cap
check that re-reads the ledger before every episode, a live guard on every call, reruns of an episode after a transient
API error (its finished calls replay from the call cache), a per-process spend file (so that a crashed process's spend
on failed attempts still counts), and gzipped per-call logs.

Episodes: experiments/nc/evo_span/episodes/<model>/R3/<design key>/s<seed>.json (the layout of
experiments/nc/evo_regimes; an existing file is never rerun; genomes with the same expressed genes share an episode).
Line histories: experiments/nc/evo_span/evolve/<model>/R3/line<k>.json. Pilot: experiments/nc/evo_span/pilot. Spend
ledger: experiments/nc/evo_span/spend.jsonl (one row per check call, per episode, per failed attempt, per note and per
process). Every command is resumable: rerunning it loads the stored episodes and runs only what is missing.

  python3 scripts/nc_evo_span_run.py dry                       # rule-based dry run of R3 (no call)
  python3 scripts/nc_evo_span_run.py project                   # cost projection and the budget rule before any run
  python3 scripts/nc_evo_span_run.py check                     # one short call per model (API route; not an episode)
  python3 scripts/nc_evo_span_run.py pilot                     # seed 910 (not analysed)
  python3 scripts/nc_evo_span_run.py evolve --stage A          # Flash-Lite lines 0, 1 and Argon line 0
  python3 scripts/nc_evo_span_run.py plan                      # budget rule D1 after stage A (writes plan.json)
  python3 scripts/nc_evo_span_run.py heldout                   # stage B: held-out test (plan.json fixes Argon's seeds)
  python3 scripts/nc_evo_span_run.py evolve --stage C          # Argon line 1 if the plan allows, then its winner
  python3 scripts/nc_evo_span_run.py transfer                  # stage D: Flash-Lite winners with Argon (if it fits)
  python3 scripts/nc_evo_span_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import glob
import gzip
import json
import os
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_evo_regimes_run as ER  # noqa: E402
import nc_span_run as SR  # noqa: E402
from natureswarm.rescueenv import evo_regimes as E  # noqa: E402
from natureswarm.rescueenv import evo_span as ES  # noqa: E402

OUT = ROOT / "experiments/nc/evo_span"
LEDGER = OUT / "spend.jsonl"
PLAN = OUT / "plan.json"
DRY = OUT / "dry_run.json"
PROCS = OUT / "procs"                 # per-process spend files (client totals), removed when the process row is written
REGIME = ES.REGIME
FLASH, ARGON = ES.FLASH, ES.ARGON
HARD_CAP = 90.0                       # US$ of live API spend, this study in all (pilot and checks included)
FACTOR = 1.25                         # projections are multiplied by this in the budget rule
GUARD_MARGIN = 0.5                    # live guard: no call starts once ledger + unrecorded spend > cap - this
RESERVE = {FLASH: 0.10, ARGON: 2.00}  # US$ held per episode in flight (above any projected 16-drone episode)
ATTEMPTS = 6                          # an episode that fails on a transient API error is rerun (calls from the cache)
WAIT_STEP, MAX_WAIT = 30.0, 4 * 3600.0   # an episode whose reserve does not fit waits for episodes in flight
TRANSIENT = ("HTTP 403", "HTTP 408", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "giving up after",
             "Timeout", "timed out", "ConnectionError", "RemoteDisconnected", "SSLError", "ProxyError",
             "ChunkedEncodingError", "IncompleteRead")
STAGE_A = [(FLASH, 0), (FLASH, 1), (ARGON, 0)]
STAGE_C = [(ARGON, 1)]
STEPS = [(True, 5), (True, 4), (False, 5), (False, 4), (False, 3)]   # budget rule D1: (Argon line 1, Argon seeds)
LINE_EPISODES = 34.5                  # distinct episodes of a line whose population turns decentralized (the evolution
                                      # study's R1 lines: 69 episodes for two lines of 50 evaluations)


# ----------------------------------------------------------------------------- binding (main() only)
_SR_SETTINGS = SR.engine_settings


def settings(env: str, model: str) -> dict:
    """The span runner's engine settings; Gemini 4 Argon's calls get a reply budget of ES.ARGON_DRONE_BUDGET."""
    st = dict(_SR_SETTINGS(env, model))
    if model == ARGON:
        st["max_output_tokens"] = ES.ARGON_DRONE_BUDGET
    return st


def bind():
    """Point the evolution runner's ledger at this study, the span runner's engine settings at settings(), and add R3."""
    ER.LEDGER = LEDGER
    SR.engine_settings = settings
    ES.register()


# ----------------------------------------------------------------------------- ledger
def ledger_rows(path: Path = None) -> list:
    path = path or LEDGER
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def ledger_total(path: Path = None) -> float:
    """API spend (US$): check calls and episodes, plus, per process, the client's spend that no episode row holds
    (failed attempts): from its process row, or, for a process without one (running or crashed), from its spend file."""
    tot, closed = 0.0, set()
    for r in ledger_rows(path):
        if r.get("row") in ("episode", "check"):
            tot += float(r.get("api_usd", 0.0))
        elif r.get("row") == "process":
            closed.add(r.get("proc"))
            tot += max(0.0, float(r.get("client_api_usd", 0.0)) - float(r.get("api_usd_episodes", 0.0)))
    if path is None or path == LEDGER:
        for f in glob.glob(str(PROCS / "*.json")):
            try:
                p = json.loads(Path(f).read_text())
            except (OSError, ValueError):
                continue
            if p.get("proc") not in closed and p.get("proc") not in _LIVE:
                tot += max(0.0, float(p.get("client_api_usd", 0.0)) - float(p.get("api_usd_episodes", 0.0)))
    return tot


def ledger_write(row: dict):
    assert ER.LEDGER == LEDGER, "bind() first"
    ER.ledger_write(row)


_LCACHE = {"t": 0.0, "usd": 0.0}


def _ledger_cached(every: float = 10.0) -> float:
    now = time.time()
    if now - _LCACHE["t"] > every:
        _LCACHE.update(t=now, usd=ledger_total())
    return _LCACHE["usd"]


def model_spend(model: str, why_prefix: str = None, rows=None) -> float:
    return sum(float(r.get("api_usd", 0.0)) for r in (rows if rows is not None else ledger_rows())
               if r.get("row") == "episode" and r.get("model") == model
               and (why_prefix is None or str(r.get("why", "")).startswith(why_prefix)))


# ----------------------------------------------------------------------------- the runner
class SpendCap(ER.SpendCap):
    pass


_CAP_LOCK = threading.RLock()
_RUNNERS = []                          # live runners of this process (shared reserves and unrecorded spend)
_LIVE = set()                          # their process names (their spend files are counted through the runners)


def unrecorded_all() -> float:
    return sum(r.unrecorded() for r in list(_RUNNERS))


class Guard:
    """Client wrapper: no call starts once the ledger total plus this process's spend not yet in the ledger exceeds
    HARD_CAP - GUARD_MARGIN. It changes no call."""

    def __init__(self, client):
        self.client, self.stats = client, client.stats

    def api(self) -> float:
        return float(self.stats.snapshot()["total"].get("api_cost_usd", 0.0))

    def generate(self, model, user, system=None, **kw):
        if _ledger_cached() + unrecorded_all() > HARD_CAP - GUARD_MARGIN:
            raise SpendCap(f"hard-cap guard: ledger ${_ledger_cached():.2f} + unrecorded ${unrecorded_all():.2f}")
        return self.client.generate(model, user, system, **kw)


class SpanRunner(ER.Runner):
    """The evolution runner's Runner with this study's bookkeeping (reserves shared by the process's runners, cap check
    on the re-read ledger, waiting for reserves, reruns after transient errors, a spend file, gzipped logs). Episodes are
    built and run by Runner._run, unchanged."""

    def __init__(self, model, client, cap, parallel, proc, stage="main", out: Path = None, policy=None, sleep=time.sleep):
        if policy is None:
            assert ER.LEDGER == LEDGER and SR.engine_settings is settings, "bind() first"
            client = client if isinstance(client, Guard) else Guard(client)
        super().__init__(model, client, min(cap, HARD_CAP) if cap else cap, parallel, proc, stage, out or OUT, policy)
        self.sleep = sleep
        self.failed = 0
        if policy is None:
            with _CAP_LOCK:
                _RUNNERS.append(self)
                _LIVE.add(proc)
            self._write_proc()

    def unrecorded(self) -> float:
        """Paid calls of this runner's client that no ledger row holds yet (episodes in flight, failed attempts)."""
        if self.policy is not None or not isinstance(self.client, Guard):
            return 0.0
        return max(0.0, self.client.api() - self.spent)

    def _write_proc(self):
        if self.policy is not None:
            return
        PROCS.mkdir(parents=True, exist_ok=True)
        tmp = PROCS / f"{self.proc}.tmp"
        tmp.write_text(json.dumps({"proc": self.proc, "model": self.model, "client_api_usd": round(self.client.api(), 6),
                                   "api_usd_episodes": round(self.spent, 6),
                                   "t": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}))
        tmp.replace(PROCS / f"{self.proc}.json")

    def _reserve(self, hold: float):
        """Hold `hold` US$ for an episode: wait while episodes in flight hold the room; SpendCap when nothing is in
        flight (or after MAX_WAIT) and the ledger, the unrecorded spend and the reserve exceed the cap."""
        waited = 0.0
        while True:
            with _CAP_LOCK:
                paid = ledger_total() + unrecorded_all()
                held = sum(r.reserved for r in _RUNNERS)
                if paid + held + hold <= self.cap:
                    self.reserved += hold
                    return
                if held <= 0 or waited >= MAX_WAIT:
                    raise SpendCap(f"spend cap ${self.cap:.2f} reached (${paid:.3f} spent, ${held:.2f} held in flight, "
                                   f"${hold:.2f} needed)")
            self.sleep(WAIT_STEP)
            waited += WAIT_STEP

    def _episode(self, regime, g, seed, p: Path, why: str) -> dict:
        if p.exists():
            return json.loads(p.read_text())
        hold = RESERVE.get(self.model, 2.0) if self.policy is None else 0.0
        if self.policy is None and self.cap:
            self._reserve(hold)
        else:
            hold = 0.0
        try:
            for attempt in range(ATTEMPTS):
                try:
                    rec = self._run(regime, g, seed, p, why)
                    self._write_proc()
                    return rec
                except SpendCap:
                    self._write_proc()
                    raise
                except Exception as e:  # noqa: BLE001 - transient API errors are rerun from the cache
                    msg = f"{type(e).__name__}: {e}"
                    if self.policy is not None or attempt + 1 >= ATTEMPTS or not any(x in msg for x in TRANSIENT):
                        raise
                    with self.lock:
                        self.failed += 1
                    self._write_proc()
                    ledger_write({"row": "failed", "proc": self.proc, "stage": self.stage, "why": why, "regime": regime,
                                  "model": self.model, "key": E.key(g), "seed": seed, "attempt": attempt,
                                  "error": msg[:200], "process_unrecorded_usd": round(self.unrecorded(), 6)})
                    pause = min(600.0, 30.0 * 2 ** attempt)
                    print(f"[{self.proc}] {why} {E.key(g)} s{seed} attempt {attempt} failed ({msg[:120]}); "
                          f"retry in {pause:.0f}s", flush=True)
                    self.sleep(pause)
        finally:
            with _CAP_LOCK:
                self.reserved -= hold

    def _run(self, regime, g, seed, p: Path, why: str) -> dict:
        rec = super()._run(regime, g, seed, p, why)
        lp = p.with_suffix(".logs.jsonl")
        if lp.exists():
            with open(lp, "rb") as fi, gzip.open(str(lp) + ".gz", "wb") as fo:
                shutil.copyfileobj(fi, fo)
            lp.unlink()
        return rec

    def close(self):
        super().close()                                   # writes the process row (client totals)
        if self.policy is None:
            with _CAP_LOCK:
                if self in _RUNNERS:
                    _RUNNERS.remove(self)
                _LIVE.discard(self.proc)
            f = PROCS / f"{self.proc}.json"
            if f.exists():
                f.unlink()
            if self.failed:
                print(f"[{self.proc}] failed attempts rerun: {self.failed}", flush=True)


def make_client(model: str, concurrency: int = None):
    from natureswarm.llm import LLMClient
    if model == ARGON:
        return LLMClient(max_concurrency=concurrency or 64, timeout_s=600, max_retries=30)
    return LLMClient(max_concurrency=concurrency or 160, timeout_s=180, max_retries=30)


# ----------------------------------------------------------------------------- lines, winners, held-out designs
def history(model: str, line: int, out: Path = None) -> list:
    hp = ER.history_path(model, REGIME, line, out or OUT)
    return json.loads(hp.read_text()) if hp.exists() else None


def winners(model: str, out: Path = None) -> dict:
    """{line: genome} of the best genome of the final generation of each finished line of the model."""
    res = {}
    for ln in ES.LINES:
        h = history(model, ln, out)
        if h and len(h) == E.GENERATIONS:
            res[ln] = h[-1]["population"][0]["genome"]
    return res


def heldout_designs(model: str, out: Path = None) -> dict:
    """{key: genome} of the held-out test of a model (prereg section 5): Flash-Lite the seven named designs, neighbour-
    only Mosaic and every finished line's winner of either model; Argon the four core designs and its own winners."""
    nm = ES.named_genomes()
    ds = {E.key(nm[n]): nm[n] for n in ES.heldout_named(model)}
    for m in (ES.MODELS if model == FLASH else (ARGON,)):
        for ln in sorted(winners(m, out)):
            g = winners(m, out)[ln]
            ds.setdefault(E.key(g), g)
    return ds


def transfer_designs(out: Path = None) -> dict:
    """{key: genome}: the Flash-Lite line winners not already in Argon's held-out set (stage D)."""
    have = heldout_designs(ARGON, out)
    return {E.key(g): g for g in winners(FLASH, out).values() if E.key(g) not in have}


# ----------------------------------------------------------------------------- dry run and projection
def dry(seeds=(1000, 1001)) -> dict:
    """Rule-based dry run of R3 (random choices and orders, no call): calls and prompt characters per episode of every
    named design, neighbour-only Mosaic and the evolution runner's dry-run variants."""
    from natureswarm.natureenv.common import DecisionEngine
    ES.register()
    gs = dict(ES.named_genomes(), **ER.DRY_VARIANTS)
    res = {}
    for name, g in gs.items():
        calls = chars = 0
        for s in seeds:
            rows = []
            E.make(REGIME, g, DecisionEngine(None, "dry", policy=ER.dry_policy(rows), base_seed=s), s).run()
            calls += len(rows)
            chars += sum(r[1] for r in rows)
        res[name] = {"key": E.key(g), "calls": calls / len(seeds), "chars": chars / len(seeds)}
        print(name, res[name], flush=True)
    DRY.parent.mkdir(parents=True, exist_ok=True)
    DRY.write_text(json.dumps(res, indent=1))
    return res


STORED = {"coordinator": "hierarchy", "two-level": "hierarchy2", "solitary": "solitary", "bee": "bee",
          "threshold2": "threshold2-v2", "mosaic": "roost-v1", "mosaic-contact": "mosaic-11101-con-f0"}
CHEAP = ("gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or_openai_gpt-oss-20b")
ARGON_OUT = {"coordinator": 295.0, "two-level": 250.0}   # output tokens per call (visible and reasoning); drones 214
ARGON_CALLS = 342 / 277                # Argon threshold drones made 342 calls per 32-drone episode, the cheap models 277


def _stored(model_dir: str, design: str) -> list:
    pats = [f"experiments/nc/span/rescue/{model_dir}/simple-16/{design}/s*.json",
            f"experiments/nc/info_load/span/rescue/{model_dir}/simple-16/{design}/s*.json"]
    out = []
    for pat in pats:
        for f in glob.glob(str(ROOT / pat)):
            if not f.endswith(".jsonl"):
                out.append(json.loads(Path(f).read_text()))
    return out


def projection(dryres: dict = None) -> dict:
    """Projected cost per R3 episode (US$) by model and design: 'mean' and 'high'.
    Gemini 2.5 Flash-Lite: its stored span-study (and information-load) episodes of the 16-drone simple world, seeds
    0-2 (list price; the wolf and the dry-run variants from their nearest named design scaled by the dry run's prompt
    characters). Gemini 4 Argon: calls per episode of the three inexpensive models' stored episodes of the same cells
    (drone designs times Argon's measured ratio of calls, 342 / 277, on the same threshold cells), prompt tokens per call
    of the stored Gemini 3.1 Flash-Lite episodes times Argon's measured ratio on the same prompts (check A coordinator,
    competent-centre threshold drones), and output tokens per call (visible and reasoning) from Argon's stored episodes
    (coordinator 220 at 8 and 369 at 32 drones -> 295; threshold drones 214, used for every drone design; two-level
    250); 'high' = 1.25 x the calls and 1.5 x the output tokens."""
    dryres = dryres or (json.loads(DRY.read_text()) if DRY.exists() else dry())
    near = {"wolf": "solitary", "wolf-noroles": "solitary", "mosaic-contact-nostatus": "mosaic-contact",
            "mosaic-fade10": "mosaic", "threshold-orig": "threshold2", "bee-verify": "bee"}
    pairs = []
    for n, d, src in ((8, "hierarchy", "strong_checks"), (32, "hierarchy", "strong_checks"),
                      (32, "threshold2-v2", "competent_centre")):
        a = glob.glob(str(ROOT / f"experiments/nc/{src}/span/rescue/or_google_gemini-4-argon/simple-{n}/{d}/s*.json"))
        b = glob.glob(str(ROOT / f"experiments/nc/span/rescue/gemini-3.1-flash-lite/simple-{n}/{d}/s*.json"))
        ta = [c[3] for f in a if not f.endswith(".jsonl") for c in json.loads(Path(f).read_text())["calls"]]
        tb = [c[3] for f in b if not f.endswith(".jsonl") for c in json.loads(Path(f).read_text())["calls"]]
        if ta and tb:
            pairs.append((sum(ta) / len(ta)) / (sum(tb) / len(tb)))
    ratio = sum(pairs) / len(pairs) if pairs else 1.0
    out = {"ratio": ratio, "cost": {}}
    names = list(ES.named_genomes()) + list(ER.DRY_VARIANTS)
    for name in names:
        ref = near.get(name, name)
        scale = dryres[name]["chars"] / max(1.0, dryres[ref]["chars"]) if ref != name else 1.0
        fl = [r["llm"]["cost_usd"] for r in _stored("gemini-2.5-flash-lite", STORED[ref])]
        c_fl = sum(fl) / len(fl) * scale
        cheap = [r for m in CHEAP for r in _stored(m, STORED[ref])]
        calls = sum(len(r["calls"]) for r in cheap) / len(cheap)
        if ref not in ("coordinator", "two-level"):
            calls *= ARGON_CALLS
        r31 = [c for r in _stored("gemini-3.1-flash-lite", STORED[ref]) for c in r["calls"]]
        pt = sum(c[3] for c in r31) / len(r31) * ratio * scale
        ot = ARGON_OUT.get(ref, 214.0)
        p_in, p_out = ES.ARGON_PRICE
        mean = calls * (pt * p_in + ot * p_out) / 1e6
        high = 1.25 * calls * (pt * p_in + 1.5 * ot * p_out) / 1e6
        out["cost"][(FLASH, name)] = {"mean": c_fl, "high": 1.25 * c_fl}
        out["cost"][(ARGON, name)] = {"mean": mean, "high": high}
    return out


def _named7(model, proj, kind):
    return sum(proj["cost"][(model, n)][kind] for n in E.NAMED) / len(E.NAMED)


def _dearest(model, proj, kind):
    return max(v[kind] for (m, n), v in proj["cost"].items() if m == model)


def _decentral_mean(model, proj, kind):
    v = [proj["cost"][(model, n)][kind] for n in E.NAMED if n not in E.CENTRAL]
    return sum(v) / len(v)


def budget_plan(proj: dict, spent: float = 0.0) -> list:
    """Projected spend (US$) by step of the registered budget rule, before any run (prereg section 8).
    Evolution per line: 'mean' = LINE_EPISODES episodes at the mean projected cost of the seven named designs of the
    model; 'high' = 50 episodes (no duplicate) at the dearest projected design. Pilot: Flash-Lite's eight named designs
    and Argon's four core designs, one episode each. Held-out: Flash-Lite the eight named designs and four winners on 10
    seeds (a winner at the dearest projected design); Argon the four core designs and one winner per Argon line (at the
    dearest projected design) on k seeds. Transfer (stage D, not in the steps): two Flash-Lite winners with Argon on k
    seeds at the mean projected decentralized design."""
    rows = []
    pilot = {k: sum(proj["cost"][(FLASH, n)][k] for n in ES.heldout_named(FLASH))
             + sum(proj["cost"][(ARGON, n)][k] for n in ES.CORE) for k in ("mean", "high")}

    def line(model, k):
        return LINE_EPISODES * _named7(model, proj, k) if k == "mean" else 50 * _dearest(model, proj, k)
    for step, (line1, seeds) in enumerate(STEPS):
        row = {"step": step, "argon_line1": line1, "argon_seeds": seeds}
        for k in ("mean", "high"):
            fl_held = 10 * (sum(proj["cost"][(FLASH, n)][k] for n in ES.heldout_named(FLASH)) + 4 * _dearest(FLASH, proj, k))
            ar_held = seeds * (sum(proj["cost"][(ARGON, n)][k] for n in ES.CORE)
                               + (2 if line1 else 1) * _dearest(ARGON, proj, k))
            evo = 2 * line(FLASH, k) + (2 if line1 else 1) * line(ARGON, k)
            row[f"evolution_{k}"] = evo
            row[f"heldout_{k}"] = fl_held + ar_held
            row[f"transfer_{k}"] = 2 * seeds * _decentral_mean(ARGON, proj, k)
            row[f"total_{k}"] = spent + pilot[k] + evo + fl_held + ar_held
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- the budget rule after stage A
def measured_costs() -> dict:
    """{(model, key): mean API-independent cost per episode (US$; the list price of its calls, cached calls priced as
    when made)} over every stored episode of this study (pilot included), the highest and the mean of the model's
    decentralized keys."""
    by = {}
    for stage in ("episodes", "pilot"):
        for f in glob.glob(str(OUT / stage / "*" / REGIME / "*" / "s*.json")):
            r = json.loads(Path(f).read_text())
            by.setdefault((r["model"], r["key"]), []).append(float(r["llm"]["cost_usd"]))
    mean = {k: sum(v) / len(v) for k, v in by.items()}
    dear, dmean = {}, {}
    for m in ES.MODELS:
        dc = [c for (mm, k), c in mean.items() if mm == m and k not in E.CENTRAL]
        dear[m] = max(dc) if dc else 0.0
        dmean[m] = sum(dc) / len(dc) if dc else 0.0
    return {"mean": mean, "dearest_decentral": dear, "mean_decentral": dmean}


def decide(spent: float = None, mc: dict = None, line0_evolution: float = None, fl_winners=None, ar_winners=None) -> dict:
    """Budget rule D1 (prereg section 8), applied once after stage A: the first step of STEPS whose total
    spent + FACTOR x projection is at most HARD_CAP. Projection: Argon line 1 at the larger of Argon line 0's measured
    evolution spend and LINE_EPISODES x the mean measured cost of Argon's decentralized designs; each held-out design
    at its measured mean cost per episode in this study or, if not yet run, at the model's dearest measured
    decentralized design; Flash-Lite: its held-out designs (named, its winners, Argon line 0's winner) on 10 seeds, and
    Argon line 1's winner on 10 seeds; Argon: the core designs and line 0's winner on k seeds, and line 1's winner on k
    seeds."""
    spent = ledger_total() if spent is None else spent
    mc = mc or measured_costs()
    rows = ledger_rows()
    L0 = model_spend(ARGON, f"{REGIME}/line0/", rows) if line0_evolution is None else line0_evolution
    L1 = max(L0, LINE_EPISODES * mc["mean_decentral"][ARGON])
    fl_w = list(winners(FLASH).values()) if fl_winners is None else fl_winners
    ar_w = list(winners(ARGON).values()) if ar_winners is None else ar_winners

    def c(model, key):
        return mc["mean"].get((model, key), mc["dearest_decentral"][model])

    nm = ES.named_genomes()
    fl_keys = {E.key(nm[n]) for n in ES.heldout_named(FLASH)} | {E.key(g) for g in fl_w + ar_w}
    fl_held = len(ES.HELDOUT) * sum(c(FLASH, k) for k in fl_keys)
    core = {E.key(nm[n]) for n in ES.CORE} | {E.key(g) for g in ar_w}
    out = {"spent": round(spent, 4), "argon_line0_evolution": round(L0, 4), "argon_line1_projection": round(L1, 4),
           "cap": HARD_CAP, "factor": FACTOR, "steps": []}
    chosen = None
    for step, (line1, seeds) in enumerate(STEPS):
        ar_held = seeds * (sum(c(ARGON, k) for k in core) + (mc["dearest_decentral"][ARGON] if line1 else 0.0))
        fl_l1 = len(ES.HELDOUT) * mc["dearest_decentral"][FLASH] if line1 else 0.0
        proj = (L1 if line1 else 0.0) + fl_held + fl_l1 + ar_held
        total = spent + FACTOR * proj
        out["steps"].append({"step": step, "argon_line1": line1, "argon_seeds": seeds, "projection": round(proj, 3),
                             "total": round(total, 3), "fits": total <= HARD_CAP})
        if chosen is None and total <= HARD_CAP:
            chosen = step
    out["step"] = chosen
    if chosen is not None:
        out["argon_line1"], out["argon_seeds"] = STEPS[chosen]
    else:                                  # nothing fits: no second line; as many Argon seeds as the cap allows
        out["argon_line1"], out["argon_seeds"] = False, 3
    out["flash_seeds"] = len(ES.HELDOUT)
    return out


# ----------------------------------------------------------------------------- stages
def run_lines(runners: dict, lines: list):
    """Evolutionary lines [(model, line)] in parallel through the evolution runner's evolve_line."""
    with ThreadPoolExecutor(max_workers=len(lines)) as ex:
        futs = {ex.submit(ER.evolve_line, runners[m], REGIME, ln): (m, ln) for m, ln in lines}
        for f, j in futs.items():
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                print("LINE FAILED", j, type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()


def run_jobs(runners: dict, jobs: list) -> int:
    """jobs [(model, genome, seed, why)]: the long Argon episodes first."""
    jobs = sorted(jobs, key=lambda j: (j[0] != ARGON, j[2], E.key(j[1])))
    futs = [runners[m].submit(REGIME, g, s, why) for m, g, s, why in jobs]
    fails = 0
    for f in futs:
        try:
            f.result()
        except Exception as e:  # noqa: BLE001
            fails += 1
            print("FAILED", type(e).__name__, str(e)[:300], flush=True)
    return fails


def heldout_jobs(plan: dict, models=ES.MODELS) -> list:
    """Every held-out episode the registered test needs now (designs of finished lines; stored ones are skipped)."""
    out = []
    for m in models:
        seeds = ES.heldout_seeds(m, plan["argon_seeds"])
        out += [(m, g, s, "heldout") for g in heldout_designs(m).values() for s in seeds]
    return out


def check(models=ES.MODELS, seed: int = 1):
    """One short call per model to check the API route (not an episode); the spend is in the ledger."""
    for m in models:
        cl = make_client(m, 4)
        r = cl.generate(m, "Reply with the single word OK.", None, temperature=0.0, seed=seed,
                        max_output_tokens=200 if m == ARGON else 10, thinking=settings("rescue", m)["thinking"],
                        tag="check")
        row = {"row": "check", "model": m, "api_usd": round(float(r.cost_usd), 6) if not r.cached else 0.0,
               "prompt_tokens": r.prompt_tokens, "output_tokens": r.output_tokens, "reasoning_tokens": r.thought_tokens,
               "finish": r.finish_reason, "ok": "OK" in (r.text or "").upper(), "cached": bool(r.cached),
               "provider": r.provider}
        ledger_write(row)
        print(json.dumps(row), flush=True)


def note(text: str, **kw):
    ledger_write(dict({"row": "note", "note": text}, **kw))
    print("NOTE:", text, json.dumps(kw), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "project", "check", "pilot", "evolve", "plan", "heldout", "transfer",
                                    "status"])
    ap.add_argument("--stage", default="A")
    ap.add_argument("--parallel", type=int, default=24)
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--cap", type=float, default=HARD_CAP)
    ap.add_argument("--models", default=",".join(ES.MODELS), help="check: the models to check")
    ap.add_argument("--seed", type=int, default=1, help="check: the call's seed (another seed avoids the call cache)")
    a = ap.parse_args()
    bind()
    if a.cmd == "dry":
        dry()
        return
    if a.cmd == "project":
        proj = projection()
        print(f"Argon / Gemini 3.1 Flash-Lite prompt-token ratio {proj['ratio']:.3f}")
        for (m, n), v in sorted(proj["cost"].items()):
            print(f"  {ES.MSHORT[m]:10s} {n:24s} mean {v['mean']:.4f} high {v['high']:.4f}")
        for row in budget_plan(proj, ledger_total()):
            print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}))
        return
    if a.cmd == "status":
        print(f"ledger total API spend: ${ledger_total():.3f}")
        for m in ES.MODELS:
            for ln in ES.LINES:
                h = history(m, ln)
                if h:
                    b = h[-1]["population"][0]
                    print(ES.MSHORT[m], ln, f"{len(h)} generations; best {b['key']} {b['fitness']:.3f}; central per "
                          "generation " + ", ".join(str(sum(p['central'] for p in gh['population'])) for gh in h))
        if PLAN.exists():
            print("plan:", PLAN.read_text())
        return
    if a.cmd == "check":
        check(a.models.split(","), a.seed)
        return
    if a.cmd == "plan":
        if PLAN.exists():
            raise SystemExit(f"{PLAN} exists: the budget rule is applied once")
        if len(winners(FLASH)) < 2 or len(winners(ARGON)) < 1:
            raise SystemExit("stage A has not finished")
        d = decide()
        d["t"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        PLAN.write_text(json.dumps(d, indent=1))
        note("budget rule D1 applied", step=d["step"], argon_line1=d["argon_line1"], argon_seeds=d["argon_seeds"])
        print(json.dumps(d, indent=1))
        return
    cap = min(a.cap, HARD_CAP)
    runners = {m: SpanRunner(m, make_client(m, a.concurrency), cap, a.parallel, f"{a.cmd}{a.stage}-{ES.MSHORT[m]}-"
                             f"{os.getpid()}", stage="pilot" if a.cmd == "pilot" else "main") for m in ES.MODELS}
    try:
        if a.cmd == "pilot":
            nm = ES.named_genomes()
            jobs = [(m, nm[n], ES.PILOT_SEED, "pilot") for m in ES.MODELS for n in ES.heldout_named(m)]
            print(f"pilot: {len(jobs)} episodes", flush=True)
            print(f"pilot done; failures {run_jobs(runners, jobs)}", flush=True)
        elif a.cmd == "evolve":
            if a.stage == "A":
                run_lines(runners, STAGE_A)
            elif a.stage == "C":
                plan = json.loads(PLAN.read_text())
                if not plan.get("argon_line1"):
                    print("budget rule: no second Argon line", flush=True)
                    return
                h = history(ARGON, 1)
                if not h or len(h) < E.GENERATIONS:
                    spent = ledger_total()
                    mc = measured_costs()
                    need = FACTOR * (max(plan["argon_line0_evolution"], LINE_EPISODES * mc["mean_decentral"][ARGON])
                                     + plan["argon_seeds"] * mc["dearest_decentral"][ARGON]
                                     + len(ES.HELDOUT) * mc["dearest_decentral"][FLASH])
                    started = h is not None
                    if spent + need > HARD_CAP and not started:
                        note("Argon line 1 dropped at the re-check before stage C", spent=round(spent, 3),
                             need=round(need, 3))
                        return
                    run_lines(runners, STAGE_C)
                if len(winners(ARGON)) == 2:
                    jobs = heldout_jobs(plan)
                    print(f"held-out after Argon line 1: {len(jobs)} jobs (stored ones are skipped)", flush=True)
                    print(f"done; failures {run_jobs(runners, jobs)}", flush=True)
        elif a.cmd == "heldout":
            plan = json.loads(PLAN.read_text())
            jobs = heldout_jobs(plan)
            print(f"held-out: {len(jobs)} jobs (stored ones are skipped)", flush=True)
            print(f"held-out done; failures {run_jobs(runners, jobs)}", flush=True)
        elif a.cmd == "transfer":
            plan = json.loads(PLAN.read_text())
            seeds = ES.heldout_seeds(ARGON, plan["argon_seeds"])
            ds = transfer_designs()
            todo = [(ARGON, g, s, "transfer") for g in ds.values() for s in seeds
                    if not ER.ep_path(ARGON, REGIME, E.key(g), s, "main", OUT).exists()]
            mc = measured_costs()
            need = FACTOR * sum(mc["mean"].get((ARGON, E.key(g)), mc["dearest_decentral"][ARGON]) for _, g, _, _ in todo)
            spent = ledger_total()
            if todo and spent + need > HARD_CAP:
                note("transfer (stage D) dropped: it does not fit", spent=round(spent, 3), need=round(need, 3))
                return
            print(f"transfer: {len(todo)} episodes ({', '.join(sorted(ds))})", flush=True)
            print(f"transfer done; failures {run_jobs(runners, todo)}", flush=True)
    finally:
        for r in runners.values():
            r.close()
        print(f"ledger total ${ledger_total():.3f}", flush=True)


if __name__ == "__main__":
    main()
