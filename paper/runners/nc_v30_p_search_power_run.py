#!/usr/bin/env python3
"""Runner of P-search-power (pre-registration registrations/prereg_p-search-power.md): more lines of truncation
evolution (method A) and of random search with the same budget (method B) in the three conditions of the evolution
study (R0 8 drones, R1 64 drones, R2 base failure), with Gemini 2.5 Flash-Lite teams; each line's winner is re-run on
the stored held-out seeds.

Everything that decides what a line does is the search-methods study's round-1 code, used unchanged and imported, not
copied: rescueenv/evo_methods.py (run_A, run_B, the stratified start, the training-seed rule; fingerprinted) and
scripts/nc_evo_methods_run.py (episodes, the engine settings, spend control, the ledger rows, the compact call cache,
run_line). Both files are pinned by tests/test_evo_methods2.py. This wrapper only points the round-1 runner at a new
phase and directory:
  - phase 'sp': fresh line starts, method streams and training seeds (stable_seed tags of round 1 with phase 'sp';
    training seeds drawn from 120000-129999, a range no RescueEnv study has used; held-out seeds as in the paper:
    R0 and R2 200-209, R1 200-204, never used for training or selection);
  - data in experiments/nc/v30/P-search-power (sp/lines, sp/eval, spend.jsonl); episodes in its episodes/ directory
    (outside git, packed at the end); the team model's call cache in RAM (/dev/shm, disk space);
  - an episode of a design on a seed already stored by the evolution study or by round 1 is read, never rerun (the
    round-1 rule; in practice only held-out episodes of winners);
  - one process, one lane; blocks (line k of A and B in R0, R1 and R2) start by the registered budget rule; a hard
    guard: no episode starts once the ledger plus the reserves in flight would pass US$58.50, no call is sent once the
    spend plus the spend in flight passes US$59.00 (approved cap US$60).

  python3 scripts/nc_v30_p_search_power_run.py dry        # rule-based teams, line 0 of A and B in each regime, no call
  python3 scripts/nc_v30_p_search_power_run.py replay     # round-1 lines of A and B rebuilt from the stored episodes
  python3 scripts/nc_v30_p_search_power_run.py project    # block cost projection from round 1's measured episodes
  python3 scripts/nc_v30_p_search_power_run.py connect    # one connectivity call (ledger row)
  python3 scripts/nc_v30_p_search_power_run.py run [--parallel 96] [--route google|openrouter]
  python3 scripts/nc_v30_p_search_power_run.py status
  python3 scripts/nc_v30_p_search_power_run.py pack       # episodes/ -> episodes.tar.xz (outside git)
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_evo_methods_run as R  # noqa: E402
from natureswarm.rescueenv import evo_methods as M  # noqa: E402
from natureswarm.rescueenv import evo_regimes as E  # noqa: E402

PHASE = "sp"
LANE = "sp"
OUT = ROOT / "experiments/nc/v30/P-search-power"
LEDGER = OUT / "spend.jsonl"
PROTOCOL = ROOT / "paper_nc/notes/prereg_p-search-power.md"
CACHE_DIR = Path(os.environ.get("PSP_CACHE_DIR", "/dev/shm/p_search_power_cache"))
ROUND1_OUT = R.OUT                                    # experiments/nc/evo_methods (round 1)
TRAIN_RANGE = (120000, 130000)
METHODS = ("A", "B")
REGIMES = tuple(M.DEV_REGIMES)                        # R0, R1, R2
MAX_BLOCKS = 6                                        # lines 0-5 of each method in each regime
CAP = 60.0                                            # approved cap (US$)
HARD = 58.5                                           # no episode starts beyond it (reserves included)
GUARD_MARGIN = 0.5                                    # no call once spend + in flight > HARD + 0.5 = US$59.00
FACTOR = 1.25                                         # a block starts only if spend + 1.25 x projections fits
MIN_FREE = 0.30e9                                     # pause new episodes below 300 MB free on / (shared disk)
OR_MODEL = "or/google/gemini-2.5-flash-lite"          # contingency route of the same model (section 5)

# the round-1 code with this study's phase (the dict entry is new; no other phase changes)
M.TRAIN_RANGE.setdefault(PHASE, TRAIN_RANGE)
assert M.TRAIN_RANGE[PHASE] == TRAIN_RANGE
R.GUARD_MARGIN = GUARD_MARGIN
R.MIN_FREE = MIN_FREE


def block_projection() -> float:
    p = OUT / "projection.json"
    if p.exists():
        return float(json.loads(p.read_text())["block_mean_usd"])
    return 10.44


# ----------------------------------------------------------------------------- spend control and episodes
class Guard(R.Guard):
    """The round-1 guard on this study's ledger; its base is every row of the phase (all processes)."""

    def __init__(self, cap: float = HARD):
        if cap > HARD:
            raise SystemExit(f"cap {cap} above the hard limit {HARD}")
        self.phase, self.lane, self.cap, self.ledger = PHASE, LANE, cap, LEDGER
        self.base = R.spent(PHASE, None, LEDGER)
        self.paid, self.reserved, self.live = 0.0, 0.0, set()
        self.lk = threading.Lock()


class Runner(R.Runner):
    """The round-1 runner; an episode stored by round 1 (experiments/nc/evo_methods/episodes) is read as well as one
    of the evolution study (R.Runner reads those), never rerun."""

    def _episode(self, regime, g, seed, p: Path, why: str) -> dict:
        if self.policy is None and self.use_stored and not p.exists():
            q = R.ep_path(R.MODEL, regime, E.key(g), seed, ROUND1_OUT)
            if q.exists():
                return json.loads(q.read_text())
        return super()._episode(regime, g, seed, p, why)


class Route:
    """Contingency (registered): the same model through OpenRouter; the engine, prompts, seeds and paths unchanged."""

    def __init__(self, client):
        self.client, self.stats = client, client.stats

    def generate(self, model, user, system=None, **kw):
        return self.client.generate(OR_MODEL if model == R.MODEL else model, user, system, **kw)


def registered() -> tuple:
    if not PROTOCOL.exists():
        return False, f"{PROTOCOL.name} does not exist"
    rel = str(PROTOCOL.relative_to(ROOT))
    if not R.git("ls-files", rel):
        return False, f"{PROTOCOL.name} is not committed"
    first = R.git("log", "--diff-filter=A", "--format=%H", "--", rel).splitlines()
    if not first or not R.git("branch", "-r", "--contains", first[-1]):
        return False, f"the commit of {PROTOCOL.name} is not on the remote"
    return True, first[-1]


def lock():
    OUT.mkdir(parents=True, exist_ok=True)
    fh = open(OUT / "runner.lock", "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another runner process of this study is running")
    return fh


# ----------------------------------------------------------------------------- blocks
def jobs(k: int) -> list:
    return [(m, r, k) for r in REGIMES for m in METHODS]


def complete(k: int, out: Path = None) -> bool:
    return all(R.line_path(PHASE, m, r, k, "eval", out or OUT).exists() for m, r, _ in jobs(k))


def block_spend(rows: list = None) -> dict:
    """API spend of the rows that paid for calls (episodes, failed attempts), by block (line index in 'why')."""
    out = {}
    for r in rows if rows is not None else R.ledger_rows(LEDGER):
        if r.get("phase") != PHASE or r.get("row") not in ("episode", "failed_attempt"):
            continue
        parts = str(r.get("why", "")).split("/")
        if len(parts) >= 4 and parts[3].startswith("line"):
            k = int(parts[3][4:])
            out[k] = out.get(k, 0.0) + float(r.get("api_usd", 0.0))
    return out


def may_start(k: int, running: list, done: list) -> tuple:
    """The registered budget rule: block k starts only if the ledger total + 1.25 x the projected remaining cost of
    the running blocks + 1.25 x block k's projection is at most US$58.50. Projection: the mean measured cost of the
    complete blocks, or the round-1 projection before one is complete."""
    bs = block_spend()
    fin = [j for j in done if complete(j)]
    proj = float(np.mean([bs.get(j, 0.0) for j in fin])) if fin else block_projection()
    committed = sum(max(proj - bs.get(j, 0.0), 0.0) for j in running)
    total = R.spent(PHASE, None, LEDGER)
    need = total + FACTOR * committed + FACTOR * proj
    return need <= HARD, dict(block=k, total=round(total, 4), committed=round(committed, 4), projection=round(proj, 4),
                              need=round(need, 4), limit=HARD)


# ----------------------------------------------------------------------------- run
def run(a):
    ok, why = registered()
    if not ok:
        raise SystemExit(f"not registered: {why}")
    lk = lock()  # noqa: F841 - held for the life of the process
    proc = f"{PHASE}-{os.getpid()}"
    guard = Guard(HARD)
    team = R.CompactClient(CACHE_DIR / f"{LANE}.sqlite", max_concurrency=a.concurrency, timeout_s=180, max_retries=30,
                           cache_dir=str(ROOT / ".cache/llm"))
    if a.route == "openrouter":
        os.environ.setdefault("OPENROUTER_API_KEY", "proxy-injected")
        team = Route(team)
    runner = Runner(team, guard, a.parallel, proc, out=OUT, ledger=LEDGER)
    op = R.Operator(None, guard, proc, out=OUT, ledger=LEDGER)            # A and B never call an operator model
    stop = threading.Event()

    def progress():
        while not stop.wait(60.0):
            st = team.stats.snapshot()["total"]
            R.ledger_write({"row": "progress", "phase": PHASE, "lane": LANE, "proc": proc, "route": a.route,
                            "team_api_usd": round(float(st.get("api_cost_usd", 0.0)), 6), "ops_api_usd": 0.0,
                            "episodes_run": runner.ran}, LEDGER)
    threading.Thread(target=progress, daemon=True).start()
    R.ledger_write({"row": "start", "phase": PHASE, "lane": LANE, "proc": proc, "route": a.route,
                    "registration": why, "spend_so_far": round(guard.total(), 4)}, LEDGER)
    print(f"[{proc}] registration {why[:10]}; spend so far ${guard.total():.3f}; hard limit ${HARD:.2f}", flush=True)

    pool = ThreadPoolExecutor(max_workers=len(jobs(0)) * MAX_BLOCKS)
    futs, running, done, fails = {}, [], [], 0
    nxt = 0
    while True:
        for k in list(running):
            if all(f.done() for f in futs[k]):
                for f in futs[k]:
                    try:
                        f.result()
                    except Exception as e:  # noqa: BLE001
                        fails += 1
                        print(f"[{proc}] LINE FAILED block {k}: {type(e).__name__}: {str(e)[:300]}", flush=True)
                        if not isinstance(e, R.SpendCap):
                            traceback.print_exc()
                running.remove(k)
                done.append(k)
                R.ledger_write({"row": "block_end", "phase": PHASE, "lane": LANE, "proc": proc, "block": k,
                                "complete": complete(k), "block_usd": round(block_spend().get(k, 0.0), 4)}, LEDGER)
                print(f"[{proc}] block {k} ended; complete={complete(k)}", flush=True)
        started = False
        while nxt < MAX_BLOCKS:
            if complete(nxt):                       # a block finished by an earlier process
                done.append(nxt)
                nxt += 1
                continue
            ok_, info = may_start(nxt, running, done)
            if not ok_:
                break
            R.ledger_write(dict({"row": "block_start", "phase": PHASE, "lane": LANE, "proc": proc}, **info), LEDGER)
            print(f"[{proc}] block {nxt} starts: {info}", flush=True)
            futs[nxt] = [pool.submit(R.run_line, runner, op, PHASE, m, r, k, OUT) for m, r, k in jobs(nxt)]
            running.append(nxt)
            nxt += 1
            started = True
        if not running and not started:
            if nxt < MAX_BLOCKS:
                ok_, info = may_start(nxt, running, done)
                R.ledger_write(dict({"row": "stop", "phase": PHASE, "lane": LANE, "proc": proc,
                                     "reason": "the next block does not fit the budget rule"}, **info), LEDGER)
                print(f"[{proc}] stopping rule: block {nxt} does not fit: {info}", flush=True)
            break
        time.sleep(30.0)
    pool.shutdown(wait=True)
    runner.close()
    stop.set()
    st = team.stats.snapshot()["total"]
    R.ledger_write({"row": "process", "phase": PHASE, "lane": LANE, "proc": proc, "route": a.route,
                    "episodes_run": runner.ran, "failed_lines": fails,
                    "team_api_usd": round(float(st.get("api_cost_usd", 0.0)), 6), "ops_api_usd": 0.0,
                    "team_calls": st.get("calls", 0), "team_cache_hits": st.get("cache_hits", 0),
                    "complete_blocks": [k for k in range(MAX_BLOCKS) if complete(k)]}, LEDGER)
    print(f"[{proc}] done; study spend ${R.spent(PHASE, None, LEDGER):.3f}; failed lines {fails}", flush=True)


# ----------------------------------------------------------------------------- checks without model calls
def dry(save: bool = True) -> dict:
    """Line 0 of A and B in R0, R1 and R2 in phase 'sp' with the rule-based team policy (random valid answers; no
    call), in a scratch directory in RAM: budget, generations, seeds, the held-out evaluation and seed disjointness."""
    from nc_span_run import dry_policy
    tmp = Path(tempfile.mkdtemp(prefix="psp_dry_", dir="/dev/shm" if Path("/dev/shm").exists() else None))
    res = {}
    held = {s for r in REGIMES for s in M.HELDOUT_SEEDS[r]}
    try:
        for regime in REGIMES:
            for m in METHODS:
                rows = []
                runner = Runner(None, None, 8, "dry", out=tmp, policy=dry_policy(rows), use_stored=False)
                op = R.Operator(None, None, "dry", out=tmp, scripted=M.ScriptedModel("dry"))
                t0 = time.time()
                h = R.run_line(runner, op, PHASE, m, regime, 0, out=tmp)
                runner.close()
                ev = json.loads(R.line_path(PHASE, m, regime, 0, "eval", tmp).read_text())
                seeds = [s for g in h["gens"] for s in g["seeds"]]
                res[f"{regime}|{m}"] = {
                    "evaluations": len(h["evals"]), "generations": len(h["gens"]),
                    "per_generation": [len(g["members"]) for g in h["gens"]],
                    "seeds_per_generation": [len(g["seeds"]) for g in h["gens"]],
                    "train_seeds_in_range": all(TRAIN_RANGE[0] <= s < TRAIN_RANGE[1] for s in seeds),
                    "train_seeds_disjoint_from_heldout": not (set(seeds) & held),
                    "distinct_designs": len({e["key"] for e in h["evals"]}),
                    "episodes": len({(e["key"], s) for e in h["evals"] for s in e["scores"]}),
                    "winner": h["winner"]["key"], "winner_rule": h["winner"]["rule"],
                    "heldout_seeds": sorted(int(s) for s in ev["scores"]),
                    "team_calls": len(rows), "wall_s": round(time.time() - t0, 1)}
                print(regime, m, res[f"{regime}|{m}"], flush=True)
        a_seeds = {r: [g["seeds"] for g in json.loads(R.line_path(PHASE, "A", r, 0, "lines", tmp).read_text())["gens"]]
                   for r in REGIMES}
        b_seeds = {r: [g["seeds"] for g in json.loads(R.line_path(PHASE, "B", r, 0, "lines", tmp).read_text())["gens"]]
                   for r in REGIMES}
        res["A_and_B_share_training_seeds"] = a_seeds == b_seeds
        conf = {s for r in REGIMES for k in range(4) for g in range(M.GENERATIONS) for s in M.train_seeds("conf", r, k, g)}
        res["disjoint_from_round1_training_seeds"] = not (conf & {s for v in a_seeds.values() for x in v for s in x})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "dry_run.json").write_text(json.dumps(res, indent=1))
    return res


def replay(save: bool = True) -> dict:
    """Round 1's confirmation lines 0-3 of A and B in R0-R2 rebuilt through this wrapper (its Runner, run_line and
    the round-1 module) from the stored episodes only (a client that cannot make a request), in a scratch directory:
    every evaluation, generation and winner must equal the stored history, and the winner's held-out scores the
    stored evaluation."""
    tmp = Path(tempfile.mkdtemp(prefix="psp_replay_", dir="/dev/shm" if Path("/dev/shm").exists() else None))
    out = []
    try:
        for regime in REGIMES:
            for m in METHODS:
                for k in range(4):
                    g = Guard.__new__(Guard)
                    g.phase, g.lane, g.cap, g.ledger = "conf", "replay", 0.0, tmp / "ledger.jsonl"
                    g.base, g.paid, g.reserved, g.live, g.lk = 0.0, 0.0, 0.0, set(), threading.Lock()
                    runner = Runner(R.cache_only_client(), g, 16, "replay", out=tmp, ledger=tmp / "ledger.jsonl")
                    op = R.Operator(None, g, "replay", out=tmp, ledger=tmp / "ledger.jsonl")
                    try:
                        h = R.run_line(runner, op, "conf", m, regime, k, out=tmp)
                        st = json.loads(R.line_path("conf", m, regime, k, "lines", ROUND1_OUT).read_text())
                        sev = json.loads(R.line_path("conf", m, regime, k, "eval", ROUND1_OUT).read_text())
                        nev = json.loads(R.line_path("conf", m, regime, k, "eval", tmp).read_text())
                        same = ([(e["key"], e["fitness"], e["scores"]) for e in h["evals"]]
                                == [(e["key"], e["fitness"], e["scores"]) for e in st["evals"]]
                                and h["winner"]["key"] == st["winner"]["key"] and sev["scores"] == nev["scores"])
                        err = ""
                    except Exception as e:  # noqa: BLE001
                        same, err = False, f"{type(e).__name__}: {str(e)[:200]}"
                    runner.close()
                    out.append({"method": m, "regime": regime, "line": k, "ok": bool(same), "error": err,
                                "episodes_run": runner.ran})
                    print("replay", m, regime, k, same, err, flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    res = {"lines": out, "all_ok": all(x["ok"] and x["episodes_run"] == 0 for x in out)}
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "replay.json").write_text(json.dumps(res, indent=1))
    return res


def episode_cost(regime: str, key: str, seed: int):
    for root in (ROUND1_OUT / "episodes", R.STORED):
        p = root / R.MODEL / regime / key / f"s{seed}.json"
        if p.exists():
            return float(json.loads(p.read_text())["llm"]["cost_usd"])
    return None


def project(save: bool = True) -> dict:
    """Projected list price of one block (line k of A and B in R0, R1 and R2, with held-out evaluations) from round
    1's confirmation lines of A and B: the union of the (design, training seed) episodes of A and B line k in each
    regime at their measured cost (A and B line k share their training seeds, so a design both evaluate in a
    generation shares its episode), plus, as an upper estimate, every winner's held-out episodes at the mean held-out
    episode cost of its regime (stored held-out episodes are reused in practice)."""
    blocks, heldout = [], {}
    for r in REGIMES:
        hc = [c for c in (episode_cost(r, json.loads(R.line_path("conf", m, r, k, "eval", ROUND1_OUT).read_text())["key"], s)
                          for m in METHODS for k in range(4) for s in M.HELDOUT_SEEDS[r]) if c is not None]
        heldout[r] = float(np.mean(hc)) * len(M.HELDOUT_SEEDS[r]) * len(METHODS)
    for k in range(4):
        tot = 0.0
        for r in REGIMES:
            eps = set()
            for m in METHODS:
                h = json.loads(R.line_path("conf", m, r, k, "lines", ROUND1_OUT).read_text())
                eps |= {(e["key"], int(s)) for e in h["evals"] for s in e["scores"]}
            tot += sum(episode_cost(r, key, s) for key, s in eps)
        blocks.append(tot)
    train = float(np.mean(blocks))
    res = {"round1_block_training_usd": [round(x, 3) for x in blocks], "training_mean_usd": round(train, 3),
           "heldout_upper_usd": {r: round(v, 3) for r, v in heldout.items()},
           "block_mean_usd": round(train + sum(heldout.values()), 3)}
    s, k = 0.0, 0
    while k < MAX_BLOCKS and s + FACTOR * res["block_mean_usd"] <= HARD:
        s += res["block_mean_usd"]
        k += 1
    res["blocks_expected_by_rule_if_costs_equal_projection"] = k
    res["projected_spend_usd"] = round(s, 3)
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "projection.json").write_text(json.dumps(res, indent=1))
    return res


def connect(route: str = "google"):
    from natureswarm.llm import LLMClient
    c = LLMClient(max_concurrency=1, timeout_s=60, max_retries=2, cache_dir=None, use_cache=False)
    if route == "openrouter":
        os.environ.setdefault("OPENROUTER_API_KEY", "proxy-injected")
        c = Route(c)
    r = c.generate(R.MODEL, "Reply with the single word OK.", temperature=0.0, seed=0, max_output_tokens=8, thinking=0)
    R.ledger_write({"row": "episode", "phase": PHASE, "lane": "connect", "proc": f"connect-{os.getpid()}",
                    "why": f"connectivity ({route})", "route": route, "regime": "-", "key": "-", "seed": 0, "api_usd": round(float(r.cost_usd), 8),
                    "list_usd": round(float(r.cost_usd), 8), "calls": 1, "api_calls": 1,
                    "prompt_tokens": r.prompt_tokens, "output_tokens": r.output_tokens, "wall_s": round(r.latency_s, 2)},
                   LEDGER)
    print("reply:", repr(r.text.strip()[:20]), "latency", round(r.latency_s, 2), "s cost", r.cost_usd)


def status():
    print(f"spend ${R.spent(PHASE, None, LEDGER):.4f} of the hard limit ${HARD:.2f} (cap ${CAP:.2f})")
    print("by block", {k: round(v, 3) for k, v in sorted(block_spend().items())})
    for k in range(MAX_BLOCKS):
        st = []
        for m, r, _ in jobs(k):
            ln = R.line_path(PHASE, m, r, k, "lines", OUT).exists()
            ev = R.line_path(PHASE, m, r, k, "eval", OUT).exists()
            st.append(f"{m}{r}:{'E' if ev else 'L' if ln else '-'}")
        print(f"block {k}: " + " ".join(st))


def pack():
    """Episodes (JSON and gzipped decision logs) into one xz tarball next to them, outside git; loose files removed
    only after the archive has been read back completely."""
    src = OUT / "episodes"
    if not src.exists():
        print("nothing to pack")
        return
    dst = OUT / "episodes.tar.xz"
    subprocess.run(["tar", "-cJf", str(dst), "-C", str(OUT), "episodes"], check=True)
    n_files = sum(1 for p in src.rglob("*") if p.is_file())
    listed = subprocess.run(["tar", "-tJf", str(dst)], check=True, capture_output=True, text=True).stdout.splitlines()
    if sum(1 for x in listed if not x.endswith("/")) != n_files:
        raise SystemExit("archive check failed; loose files kept")
    shutil.rmtree(src)
    print(f"packed {n_files} files into {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "replay", "project", "connect", "run", "status", "pack"])
    ap.add_argument("--parallel", type=int, default=96)
    ap.add_argument("--concurrency", type=int, default=160)
    ap.add_argument("--route", default="google", choices=["google", "openrouter"])
    a = ap.parse_args()
    if a.cmd == "dry":
        dry()
    elif a.cmd == "replay":
        print("all ok:", replay()["all_ok"])
    elif a.cmd == "project":
        print(json.dumps(project(), indent=1))
    elif a.cmd == "connect":
        connect(a.route)
    elif a.cmd == "status":
        status()
    elif a.cmd == "pack":
        pack()
    else:
        run(a)


if __name__ == "__main__":
    main()
