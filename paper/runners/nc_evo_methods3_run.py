"""Runner of round 3 of the search-methods study (rescueenv/evo_methods3.py).

Protocol: registrations/evo_dev_protocol3.md (pilot and development); confirmation: registrations/prereg_evo_methods3.md.
Every language-model call of a phase is refused until that phase's protocol is committed and pushed (registered).
Spend: experiments/nc/evo_methods3/spend.jsonl (the round-1 ledger rules: per process the larger of its row sums and its
client totals); the pilot and development share DEV_CAP; the confirmation gets ROUND_CAP minus their spend.

Commands:
  fingerprint  fingerprints of the methods on the synthetic context with the scripted model (no call)
  dry          every method, line 0, in every regime with the rule-based team policy and the scripted operator model
               (no call): budgets, episodes, operator prompts, castes in the episodes
  pilot        the heterogeneity and headroom pilot (protocol section 4): fixed designs on the pilot worlds
  run          lines of methods in regimes, then each winner on the evaluation worlds of the phase
  status       lines, winners and spend
Episodes are stored once per (regime, design key, world) and never run twice (claims across lane processes); a
stopped line runs again from generation 0 and replays its stored episodes and cached or logged operator calls.
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import gzip
import hashlib
import json
import os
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
from natureswarm.rescueenv import evo_methods3 as M3  # noqa: E402

OUT = ROOT / "experiments/nc/evo_methods3"
LEDGER = OUT / "spend.jsonl"
CACHE_DIR = ROOT / ".cache/evo_methods3"
PROTOCOL = {"pilot3": ROOT / "paper_nc/notes/evo_dev_protocol3.md", "dev3": ROOT / "paper_nc/notes/evo_dev_protocol3.md",
            "conf3": ROOT / "paper_nc/notes/prereg_evo_methods3.md"}
MODEL = R.MODEL
ROUND_CAP = 300.0
DEV_CAP = 130.0
RESERVE = {"K1": 0.08, "K2": 0.04, "K3": 0.04, "Z": 0.08}
CLAIM_MAX_AGE = 2400.0
R.MIN_FREE = 1.0e9          # this runner waits below 1 GB free (the round-1 runner's 1.5 GB left no room on this disk)


def phase_cap3(phase: str, ledger: Path = None) -> float:
    ledger = ledger or LEDGER
    if phase in ("pilot3", "dev3"):
        return DEV_CAP - (R.spent("dev3" if phase == "pilot3" else "pilot3", path=ledger))
    return ROUND_CAP - R.spent("pilot3", path=ledger) - R.spent("dev3", path=ledger)


class Guard3(R.Guard):
    def __init__(self, phase: str, lane: str, cap: float, ledger: Path = None):
        ledger = ledger or LEDGER
        if cap > phase_cap3(phase, ledger) + 1e-9:
            raise SystemExit(f"cap {cap} above the {phase} cap {phase_cap3(phase, ledger):.2f}")
        self.phase, self.lane, self.cap, self.ledger = phase, lane, cap, ledger
        self.base = R.spent(phase, lane, ledger)
        self.paid, self.reserved, self.live = 0.0, 0.0, set()
        self.lk = threading.Lock()


def registered(phase: str) -> tuple:
    p = PROTOCOL[phase]
    if not p.exists():
        return False, f"{p.name} does not exist"
    rel = str(p.relative_to(ROOT))
    if not R.git("ls-files", rel):
        return False, f"{p.name} is not committed"
    first = R.git("log", "--diff-filter=A", "--format=%H", "--", rel).splitlines()
    if not first or not R.git("branch", "-r", "--contains", first[-1]):
        return False, f"the commit of {p.name} is not on the remote"
    return True, first[-1]


def ep_path(regime: str, key: str, seed: int, out: Path = None) -> Path:
    """Stored by the regime's configuration in force (a fallback variant has its own store)."""
    return (out or OUT) / "episodes" / MODEL / M3.regime_config(regime).name / key / f"s{seed}.json"


# ----------------------------------------------------------------------------- episodes
class Runner3:
    """Runs each episode once: in-process de-duplication by path, claim files across lane processes (the store is
    checked again once a claim is held), reserves, the live guard and retries of transient API errors."""

    def __init__(self, client, guard, parallel: int, proc: str, out: Path = None, policy=None, ledger: Path = None):
        self.client, self.guard, self.proc, self.out, self.policy = client, guard, proc, out or OUT, policy
        self.ledger = ledger or LEDGER
        self.pool = ThreadPoolExecutor(max_workers=parallel)
        self.lock = threading.Lock()
        self.inflight = {}
        self.ran = 0

    def submit(self, regime: str, g: dict, seed: int, why: str):
        p = ep_path(regime, M3.key3(g), seed, self.out)
        with self.lock:
            if str(p) not in self.inflight:
                self.inflight[str(p)] = self.pool.submit(self._episode, regime, g, seed, p, why)
            return self.inflight[str(p)]

    def _episode(self, regime, g, seed, p: Path, why: str) -> dict:
        if p.exists():
            return json.loads(p.read_text())
        if self.policy is not None:
            return self._run(regime, g, seed, p, why, None)
        claim = p.with_suffix(".claim")
        p.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                fd = os.open(str(claim), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{self.proc} {time.time()}\n".encode())
                os.close(fd)
                break
            except FileExistsError:
                while claim.exists() and not p.exists() and time.time() - claim.stat().st_mtime < CLAIM_MAX_AGE:
                    time.sleep(10.0)
                if p.exists():
                    return json.loads(p.read_text())
                if claim.exists() and time.time() - claim.stat().st_mtime >= CLAIM_MAX_AGE:
                    claim.unlink(missing_ok=True)
        if p.exists():
            claim.unlink(missing_ok=True)
            return json.loads(p.read_text())
        try:
            hold = RESERVE[regime]
            R.wait_for_disk(self.proc)
            self.guard.hold(hold)
            paid = 0.0
            try:
                for attempt in range(R.ATTEMPTS):
                    w = R.Spend(self.client, self.guard)
                    self.guard.live.add(w)
                    try:
                        rec = self._run(regime, g, seed, p, why, w)
                        paid += w.api
                        return rec
                    except Exception as e:  # noqa: BLE001
                        paid += w.api
                        msg = f"{type(e).__name__}: {str(e)[:300]}"
                        R.ledger_write({"row": "failed_attempt", "phase": self.guard.phase, "lane": self.guard.lane,
                                        "proc": self.proc, "why": why, "regime": regime, "key": M3.key3(g),
                                        "seed": seed, "attempt": attempt, "api_usd": round(w.api, 6), "error": msg},
                                       self.ledger)
                        if isinstance(e, R.SpendCap) or attempt + 1 >= R.ATTEMPTS or not any(x in msg for x in R.TRANSIENT):
                            raise
                        pause = min(900.0, 60.0 * 2 ** attempt)
                        print(f"[{self.proc}] {regime} {M3.key3(g)} s{seed} attempt {attempt} failed ({msg[:100]}); "
                              f"retry in {pause:.0f}s", flush=True)
                        time.sleep(pause)
                    finally:
                        self.guard.live.discard(w)
            finally:
                self.guard.release(hold, paid)
        finally:
            claim.unlink(missing_ok=True)

    def _run(self, regime, g, seed, p: Path, why: str, client) -> dict:
        from nc_span_run import CallRec, SpanEngine, engine_settings
        st = engine_settings("rescue", MODEL)
        eng = SpanEngine(client if self.policy is None else None, MODEL, temperature=0.7, base_seed=seed,
                         policy=self.policy, **st)
        if eng.rec is None:
            class _Free:
                stats = None

                def generate(self, *a, **k):
                    raise RuntimeError("no model calls in a rule-based run")
            eng.rec = CallRec(_Free())
        t0 = time.time()
        mission = M3.make3(regime, g, eng, seed)
        res = mission.run()
        res.pop("trace", None)
        res["castes"] = M3.caste_stats(mission, g)
        res["caste_class"] = type(mission).__name__
        C = eng.rec.rows
        pin, pout = sum(c[3] for c in C), sum(c[4] for c in C)
        rec = {"regime": regime, "regime_config": M3.regime_config(regime).name, "model": MODEL, "seed": seed,
               "key": M3.key3(g), "family": M3.family(g), "genome": g, "why": why, "result": res,
               "llm": eng.stats(), "engine": st, "calls": C,
               "api": {"cost_usd": round(eng.rec.api_cost, 6), "calls": eng.rec.api_calls, "cached": eng.rec.cached},
               "wall_s": round(time.time() - t0, 1)}
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, default=str))
        with gzip.open(str(p.with_suffix("")) + ".logs.jsonl.gz", "wt") as fh:
            for row in eng.samples:
                fh.write(json.dumps({"sample": True, **row}) + "\n")
            for row in eng.log:
                fh.write(json.dumps(row, default=str) + "\n")
        tmp.rename(p)
        with self.lock:
            self.ran += 1
        if self.policy is None:
            R.ledger_write({"row": "episode", "phase": self.guard.phase, "lane": self.guard.lane, "proc": self.proc,
                            "why": why, "regime": regime, "key": M3.key3(g), "seed": seed,
                            "api_usd": round(eng.rec.api_cost, 6), "list_usd": round(R.list_cost(pin, pout), 6),
                            "calls": len(C), "api_calls": eng.rec.api_calls, "prompt_tokens": pin,
                            "output_tokens": pout, "wall_s": rec["wall_s"]}, self.ledger)
            print(f"[{self.proc}] {why} {regime} {M3.key3(g)} s{seed} calls={len(C)} api=${eng.rec.api_cost:.4f} "
                  f"wall={rec['wall_s']}s lane=${self.guard.total():.2f}", flush=True)
        return rec

    def close(self):
        self.pool.shutdown(wait=True)


# ----------------------------------------------------------------------------- operator model
class Operator3:
    """Gemini 4 Argon calls (Google's Gemini API) with reserves, the live guard, retries, the call cache and a log
    per line. A line that runs again after a stop gets, for each call, the replies of its latest old log
    (line*.jsonl.prev<time>) in their logged order before the cache is asked."""

    def __init__(self, client, guard, proc: str, out: Path = None, scripted=None, concurrency: int = 12,
                 ledger: Path = None):
        self.client, self.guard, self.proc, self.out, self.scripted = client, guard, proc, out or OUT, scripted
        self.pool = ThreadPoolExecutor(max_workers=concurrency)
        self.ledger = ledger or LEDGER
        self.lk = threading.Lock()
        self._replay, self._rlk = {}, threading.Lock()

    def _queue(self, ctx) -> dict:
        key = (ctx.phase, ctx.method, ctx.regime, ctx.line)
        with self._rlk:
            if key not in self._replay:
                d = self.out / ctx.phase / "ops" / ctx.method / ctx.regime
                prev = sorted(d.glob(f"line{ctx.line}.jsonl.prev*"), key=lambda p: int(p.name.rsplit("prev", 1)[1]))
                q = {}
                if prev:
                    for x in prev[-1].read_text().splitlines():
                        if x.strip():
                            o = json.loads(x)
                            q.setdefault((o["gen"], o["kind"], o["attempt"], o["prompt_sha256"]), []).append(o)
                self._replay[key] = q
            return self._replay[key]

    def ask(self, ctx, kind: str, prompt: str, gen: int, attempt: int) -> str:
        h = hashlib.sha256(prompt.encode()).hexdigest()
        seed = R.stable_seed("evo-methods3-op", ctx.phase, ctx.method, ctx.regime, ctx.line, gen, kind, h[:16],
                             attempt) % (2 ** 31)
        row = {"method": ctx.method, "regime": ctx.regime, "line": ctx.line, "phase": ctx.phase, "gen": gen,
               "kind": kind, "attempt": attempt, "prompt_sha256": h, "prompt_chars": len(prompt), "seed": seed}
        o = None
        if self.scripted is None:
            q = self._queue(ctx)
            with self._rlk:
                lst = q.get((gen, kind, attempt, h))
                o = lst.pop(0) if lst else None
        if self.scripted is not None:
            text = self.scripted(kind, prompt)
            row.update(reply=text, cached=True, api_usd=0.0, list_usd=0.0)
        elif o is not None:
            text = o["reply"]
            row.update({k: v for k, v in o.items() if k not in ("t", "call_id")})
            row.update(cached=True, route="log replay", api_usd=0.0)
            R.ledger_write({"row": "operator", "phase": ctx.phase, "lane": self.guard.lane, "proc": self.proc,
                            "why": f"{ctx.method}/{ctx.regime}/line{ctx.line}/g{gen}/{kind}/a{attempt}",
                            "api_usd": 0.0, "list_usd": row.get("list_usd", 0.0), "cached": True,
                            "route": "log replay"}, self.ledger)
        else:
            hold = R.OPS_RESERVE
            self.guard.hold(hold)
            paid = 0.0
            try:
                r, last = None, ""
                for att in range(4):
                    w = R.Spend(self.client, self.guard)
                    self.guard.live.add(w)
                    try:
                        r = w.generate(R.OPS_MODEL, prompt, M3.SYSTEM_TEXT3, temperature=R.OPS_TEMPERATURE, seed=seed,
                                       max_output_tokens=R.OPS_MAX_TOKENS, thinking=None, tag="operator")
                        paid += w.api
                        break
                    except Exception as e:  # noqa: BLE001
                        paid += w.api
                        last = f"{type(e).__name__}: {str(e)[:300]}"
                        R.ledger_write({"row": "failed_attempt", "phase": ctx.phase, "lane": self.guard.lane,
                                        "proc": self.proc, "why": f"operator/{ctx.method}", "regime": ctx.regime,
                                        "attempt": att, "api_usd": round(w.api, 6), "error": last}, self.ledger)
                        if isinstance(e, R.SpendCap) or not any(x in last for x in R.TRANSIENT):
                            raise
                        time.sleep(min(600.0, 30.0 * 2 ** att))
                    finally:
                        self.guard.live.discard(w)
                if r is None:
                    raise RuntimeError(f"operator call failed: {last}")
            finally:
                self.guard.release(hold, paid)
            text = r.text or ""
            lst = R.list_cost(r.prompt_tokens, r.output_tokens + r.thought_tokens, R.OPS_MODEL)
            row.update(reply=text, cached=bool(r.cached), route="google", prompt_tokens=r.prompt_tokens,
                       output_tokens=r.output_tokens, reasoning_tokens=r.thought_tokens, finish=r.finish_reason,
                       latency_s=round(r.latency_s, 2), api_usd=0.0 if r.cached else round(float(r.cost_usd), 6),
                       list_usd=round(lst, 6))
            R.ledger_write({"row": "operator", "phase": ctx.phase, "lane": self.guard.lane, "proc": self.proc,
                            "why": f"{ctx.method}/{ctx.regime}/line{ctx.line}/g{gen}/{kind}/a{attempt}",
                            "api_usd": row["api_usd"], "list_usd": row["list_usd"], "prompt_tokens": r.prompt_tokens,
                            "output_tokens": r.output_tokens, "reasoning_tokens": r.thought_tokens,
                            "cached": bool(r.cached), "route": "google"}, self.ledger)
        p = self.out / ctx.phase / "ops" / ctx.method / ctx.regime / f"line{ctx.line}.jsonl"
        with self.lk:
            p.parent.mkdir(parents=True, exist_ok=True)
            row["call_id"] = f"{ctx.method}/{ctx.regime}/{ctx.line}/{gen}/{kind}/{attempt}/{h[:12]}"
            with open(p, "a") as fh:
                fh.write(json.dumps(dict(row, t=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))) + "\n")
        return text

    def ask_many(self, ctx, jobs: dict, gen: int, attempt: int) -> dict:
        futs = {j: self.pool.submit(self.ask, ctx, kind, prompt, gen, attempt) for j, (kind, prompt) in jobs.items()}
        return {j: f.result() for j, f in futs.items()}


class RunCtx3:
    def __init__(self, runner: Runner3, op: Operator3, phase: str, method: str, regime: str, line: int):
        self.runner, self.op, self.phase, self.method, self.regime, self.line = runner, op, phase, method, regime, line
        self.diag = {}
        self._rng = {}

    def seed(self, j):
        return M3.pool_seed(self.phase, self.regime, self.line, j)

    def rng(self, name):
        return self._rng.setdefault(name, M3.method_rng(self.phase, f"{self.method}/{name}", self.regime, self.line))

    def run(self, items, gen):
        why = f"{self.phase}/{self.method}/{self.regime}/line{self.line}/g{gen}"
        futs = [[self.runner.submit(self.regime, g, s, why) for s in seeds] for g, seeds in items]
        out = []
        for fs in futs:
            recs = [f.result() for f in fs]
            d = M3.diag3(recs)
            d["per_world"] = [M3.diag3([r]) for r in recs]
            out.append({"scores": [r["result"]["score"] for r in recs], "effs": [r["result"]["auc"] for r in recs],
                        "diag": d})
        return out

    def diag_per_world(self, i):
        return (self.diag.get(i) or {}).get("per_world") or [{}]

    def ask(self, kind, prompt, gen, attempt):
        return self.op.ask(self, kind, prompt, gen, attempt)

    def ask_many(self, jobs, gen, attempt=0):
        return self.op.ask_many(self, jobs, gen, attempt)


def line_path(phase, method, regime, line, kind="lines", out=None) -> Path:
    return (out or OUT) / phase / kind / method / regime / f"line{line}.json"


def eval_seeds(phase: str, regime: str) -> list:
    return M3.DEV_EVAL_SEEDS3[regime] if phase == "dev3" else M3.HELDOUT_SEEDS3[regime]


def run_line(runner, op, phase, method, regime, line, out=None) -> dict:
    out = out or OUT
    p = line_path(phase, method, regime, line, "lines", out)
    if p.exists():
        hist = json.loads(p.read_text())
    else:
        opsf = out / phase / "ops" / method / regime / f"line{line}.jsonl"
        if opsf.exists():
            opsf.rename(opsf.with_suffix(f".jsonl.prev{int(time.time())}"))
        ctx = RunCtx3(runner, op, phase, method, regime, line)
        hist = M3.run_method3(method, ctx, M3.new_history3(method, regime, line, phase))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(hist, default=str))
        print(f"[{runner.proc}] == done: {phase} {method} {regime} line{line} (used {hist['used']})", flush=True)
    ep = line_path(phase, method, regime, line, "eval", out)
    if not ep.exists():
        w = hist["winner"]["genome"]
        seeds = eval_seeds(phase, regime)
        recs = [f.result() for f in [runner.submit(regime, w, s, f"{phase}/{method}/{regime}/line{line}/eval") for s in seeds]]
        ep.parent.mkdir(parents=True, exist_ok=True)
        ep.write_text(json.dumps({"method": method, "regime": regime, "line": line, "phase": phase, "key": M3.key3(w),
                                  "genome": w, "scores": {str(s): r["result"]["score"] for s, r in zip(seeds, recs)},
                                  "eff": {str(s): r["result"]["auc"] for s, r in zip(seeds, recs)}}))
    return hist


# ----------------------------------------------------------------------------- pilot designs
def pilot_designs() -> dict:
    """Protocol section 4: three one-caste designs and three caste designs."""
    roost = M3.from_old(M3.E._named_genomes()["mosaic"])
    base = {k: roost[k] for k in M3.BASE_GENES}
    one = dict(M3.CASTE_DEFAULT)
    resc = dict(one, crowd=2, note="You are a rescuer: go to reported victim sites, above all trapped victims that need "
                                   "a second drone; search only when no site needs you.")
    scout = dict(one, radius=8, note="You are a scout: search the areas the team has seen least and report what you "
                                     "find; go to a site only when it is within 8 cells of you.")
    relay = dict(one, note="You are a relay drone: stay between the base and the drones far away, holding position as "
                           "a radio relay so that their reports reach the team; recharge when needed.")
    pairer = dict(one, note="You free trapped victims: answer calls for a second drone first, then go to reported "
                            "sites with trapped victims.")
    old2 = M3.from_old(dict(M3.E._named_genomes()["mosaic"], mos_majority=False, mos_fade=10))
    return {
        "roost-v1": roost,
        "mosaic-fade10": old2,
        "one-caste-crowd2-fade15": M3.canonical(dict(base, castes=[dict(one, crowd=2, fade=15)])),
        "rescuers6-scouts2": M3.canonical(dict(base, castes=[dict(resc, share=6), dict(scout, share=2)])),
        "roost6-relays2": M3.canonical(dict(base, castes=[dict(one, share=6), dict(relay, share=2)])),
        "rescuers4-scouts2-pairers2": M3.canonical(dict(base, castes=[dict(resc, share=4), dict(scout, share=2),
                                                                      dict(pairer, share=2)])),
    }


# ----------------------------------------------------------------------------- dry run, fingerprints
def dry(methods, regimes, out_file: Path) -> dict:
    """Rule-based team policy, scripted operator model: line 0 of each method in each regime (no call)."""
    from nc_span_run import dry_policy
    res = json.loads(out_file.read_text()) if out_file.exists() else {}
    for m in methods:
        for r in regimes:
            tmp = Path(tempfile.mkdtemp(prefix="evo3_dry_"))
            rows = []
            runner = Runner3(None, None, 8, "dry", out=tmp, policy=dry_policy(rows))
            op = Operator3(None, None, "dry", out=tmp, scripted=M3.ScriptedModel3("dry3"))
            t0 = time.time()
            phase = "conf3" if r == M3.TRANSFER3 else "dev3"
            h = run_line(runner, op, phase, m, r, 0, out=tmp)
            runner.close()
            opsf = tmp / phase / "ops" / m / r / "line0.jsonl"
            ops = [json.loads(x) for x in opsf.read_text().splitlines()] if opsf.exists() else []
            eps = list((tmp / "episodes").rglob("*.json"))
            classes = sorted({json.loads(p.read_text())["result"].get("caste_class") for p in eps})
            res[f"{r}|{m}"] = {"used": h["used"], "evaluations": len(h["evals"]),
                               "distinct_episodes": len(eps), "winner": h["winner"]["key"],
                               "winner_castes": M3.n_castes(h["winner"]["genome"]),
                               "operator_calls": len(ops), "by_kind": {k: sum(o["kind"] == k for o in ops) for k in
                                                                       sorted({o["kind"] for o in ops})},
                               "prompt_chars_mean": float(np.mean([o["prompt_chars"] for o in ops])) if ops else 0.0,
                               "team_calls": len(rows), "classes": classes, "wall_s": round(time.time() - t0, 1)}
            print(r, m, res[f"{r}|{m}"], flush=True)
            out_file.write_text(json.dumps(dict(sorted(res.items())), indent=1))
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
    return res


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fingerprint", "dry", "pilot", "run", "status"])
    ap.add_argument("--phase", default="dev3", choices=["pilot3", "dev3", "conf3"])
    ap.add_argument("--methods", default="A,D,E,G")
    ap.add_argument("--regimes", default="K1,K2,K3")
    ap.add_argument("--lines", default="0,1")
    ap.add_argument("--lane", default=None)
    ap.add_argument("--cap", type=float, default=0.0)
    ap.add_argument("--parallel", type=int, default=40)
    ap.add_argument("--concurrency", type=int, default=120)
    ap.add_argument("--ops-concurrency", type=int, default=12)
    ap.add_argument("--fallback", default="", help="regimes replaced by their fallback (protocol section 3)")
    a = ap.parse_args()
    fb = [x for x in a.fallback.split(",") if x]
    rif = OUT / "regimes_in_force.json"            # the pilot's headroom decision (protocol section 3)
    if rif.exists() and a.cmd != "pilot":
        fb += [r for r, v in json.loads(rif.read_text()).items() if v == "fallback" and r not in fb]
    for r in fb:
        M3.ACTIVE[r] = M3.FALLBACK3[r]
    if a.cmd == "fingerprint":
        fp = {m: M3.fingerprint3(m) for m in a.methods.split(",")}
        print(json.dumps(fp, indent=1))
        OUT.mkdir(parents=True, exist_ok=True)
        f = OUT / "fingerprints.json"
        cur = json.loads(f.read_text()) if f.exists() else {}
        cur.update(fp)
        f.write_text(json.dumps(cur, indent=1))
        return
    if a.cmd == "dry":
        OUT.mkdir(parents=True, exist_ok=True)
        dry(a.methods.split(","), a.regimes.split(","), OUT / "dry_run.json")
        return
    if a.cmd == "status":
        for ph in ("pilot3", "dev3", "conf3"):
            print(f"{ph}: spent ${R.spent(ph, path=LEDGER):.2f}; cap ${phase_cap3(ph):.2f}")
        for p in sorted((OUT).glob("*/eval/*/*/line*.json")):
            e = json.loads(p.read_text())
            print(f"  {e['phase']} {e['method']} {e['regime']} line{e['line']}: {e['key']} mean "
                  f"{np.mean(list(e['scores'].values())):.3f}")
        return
    phase = "pilot3" if a.cmd == "pilot" else a.phase
    ok, why = registered(phase)
    if not ok:
        raise SystemExit(f"not registered: {why}")
    lane = a.lane or ("pilot" if a.cmd == "pilot" else "+".join(a.regimes.split(",")))
    OUT.mkdir(parents=True, exist_ok=True)
    import fcntl
    lockf = open(OUT / f"runner_{lane}.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another runner of lane {lane} is running")
    if a.cap <= 0:
        raise SystemExit("give --cap")
    proc = f"{phase}-{lane}-{os.getpid()}"
    guard = Guard3(phase, lane, a.cap)
    team = R.CompactClient(CACHE_DIR / f"{lane}.sqlite", max_concurrency=a.concurrency, timeout_s=180, max_retries=30,
                           cache_dir=str(ROOT / ".cache/llm"))
    from natureswarm.llm import LLMClient
    opc = LLMClient(max_concurrency=a.ops_concurrency, timeout_s=600, max_retries=30, cache_dir=str(ROOT / ".cache/llm"))
    runner = Runner3(team, guard, a.parallel, proc)
    op = Operator3(opc, guard, proc, concurrency=a.ops_concurrency)
    stop = threading.Event()

    def progress():
        while not stop.wait(60.0):
            st, so = team.stats.snapshot()["total"], opc.stats.snapshot()["total"]
            R.ledger_write({"row": "progress", "phase": phase, "lane": lane, "proc": proc,
                            "team_api_usd": round(float(st.get("api_cost_usd", 0.0)), 6),
                            "ops_api_usd": round(float(so.get("api_cost_usd", 0.0)), 6), "episodes_run": runner.ran},
                           LEDGER)
    threading.Thread(target=progress, daemon=True).start()
    fails = 0
    print(f"[{proc}] lane cap ${a.cap:.2f}; spent ${guard.total():.3f}; regimes "
          f"{ {r: M3.regime_config(r).name for r in a.regimes.split(',')} }", flush=True)
    if a.cmd == "pilot":
        designs = pilot_designs()
        rows = {}
        futs = {(r, name, s): runner.submit(r, g, s, f"pilot3/{name}/{r}")
                for r in a.regimes.split(",") for name, g in designs.items() for s in M3.PILOT_SEEDS3}
        for k, f in futs.items():
            try:
                rows[k] = f.result()["result"]["score"]
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"[{proc}] FAILED {k} {type(e).__name__}: {str(e)[:200]}", flush=True)
        outp = OUT / "pilot.json"
        cur = json.loads(outp.read_text()) if outp.exists() else {}
        for (r, name, s), v in rows.items():
            cur.setdefault(f"{M3.regime_config(r).name}|{r}", {}).setdefault(name, {})[str(s)] = v
        outp.write_text(json.dumps(cur, indent=1))
    else:
        jobs = [(m, r, int(ln)) for r in a.regimes.split(",") for m in a.methods.split(",") for ln in a.lines.split(",")]
        with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as ex:
            futs = {ex.submit(run_line, runner, op, phase, m, r, ln): (m, r, ln) for m, r, ln in jobs}
            for f, j in futs.items():
                try:
                    f.result()
                except Exception as e:  # noqa: BLE001
                    fails += 1
                    print(f"[{proc}] JOB FAILED {j} {type(e).__name__}: {str(e)[:300]}", flush=True)
                    if not isinstance(e, R.SpendCap):
                        traceback.print_exc()
    runner.close()
    stop.set()
    st, so = team.stats.snapshot()["total"], opc.stats.snapshot()["total"]
    R.ledger_write({"row": "process", "phase": phase, "lane": lane, "proc": proc, "episodes_run": runner.ran,
                    "failed": fails, "team_api_usd": round(float(st.get("api_cost_usd", 0.0)), 6),
                    "team_calls": st.get("calls", 0), "team_cache_hits": st.get("cache_hits", 0),
                    "ops_api_usd": round(float(so.get("api_cost_usd", 0.0)), 6), "ops_calls": so.get("calls", 0),
                    "ops_cache_hits": so.get("cache_hits", 0)}, LEDGER)
    print(f"[{proc}] done; lane spend ${guard.total():.3f}; failed {fails}", flush=True)


if __name__ == "__main__":
    main()
