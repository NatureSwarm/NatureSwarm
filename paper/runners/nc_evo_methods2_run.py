#!/usr/bin/env python3
"""Runner of round 2 of the search-methods study (registrations/evo_dev_protocol2.md; confirmation
registrations/prereg_evo_methods2.md). Regimes, the metapopulation engine and the versions: rescueenv/evo_methods2.py;
the round-1 runner's episode code, spend control, ledger, compact caches and operator-model client are reused
(scripts/nc_evo_methods_run.py; Gemini 2.5 Flash-Lite teams and the Gemini 4 Argon operator model, both on Google's
Gemini API).

Data: experiments/nc/evo_methods2 (episodes/<model>/<regime>/<key>/s<seed>.json; <phase>/lines, eval, ops; ledger
spend.jsonl with phases dev2 and conf2). Round-2 caps: development US$110, confirmation US$190 minus the development
spend (phase_cap2). An episode is claimed by a lock file while it runs so that two lane processes never run it twice.
`run` refuses to start unless the phase's document is committed and on the remote.

  python3 scripts/nc_evo_methods2_run.py dry            # rule-based teams, scripted operator model, every regime
  python3 scripts/nc_evo_methods2_run.py replay         # the coupled study's stored c = 0.75 episodes through H1/H3
  python3 scripts/nc_evo_methods2_run.py fingerprint
  python3 scripts/nc_evo_methods2_run.py project
  python3 scripts/nc_evo_methods2_run.py run --phase dev2 --methods D,E --regimes H1,H2,H3 --lines 0,1 --lane base --cap 40
  python3 scripts/nc_evo_methods2_run.py run --phase dev2 --methods colony2-v1 --lines 0 --lane v1 --cap 12   # a metaline
  python3 scripts/nc_evo_methods2_run.py anchors --phase conf2 --regimes H1,H2,H3,X --lane anchors --cap 6
  python3 scripts/nc_evo_methods2_run.py status
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import glob
import gzip
import json
import os
import shutil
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
from natureswarm.natureenv.common import DecisionEngine  # noqa: E402
from natureswarm.rescueenv import evo_methods as M  # noqa: E402
from natureswarm.rescueenv import evo_methods2 as M2  # noqa: E402
from natureswarm.rescueenv import evo_regimes as E  # noqa: E402

OUT = ROOT / "experiments/nc/evo_methods2"
LEDGER = OUT / "spend.jsonl"
CACHE_DIR = ROOT / ".cache/evo_methods2"
PROTOCOL = {"dev2": ROOT / "paper_nc/notes/evo_dev_protocol2.md", "conf2": ROOT / "paper_nc/notes/prereg_evo_methods2.md"}
MODEL = R.MODEL
DEV_CAP = 110.0
ROUND_CAP = 190.0
RESERVE = {"H1": 0.15, "H2": 0.08, "H3": 0.15, "X": 0.04}
ANCHORS = R.ANCHORS
CLAIM_MAX_AGE = 2400.0


def phase_cap2(phase: str, ledger: Path = None) -> float:
    return DEV_CAP if phase == "dev2" else ROUND_CAP - R.spent("dev2", path=ledger or LEDGER)


class Guard2(R.Guard):
    def __init__(self, phase: str, lane: str, cap: float, ledger: Path = None):
        ledger = ledger or LEDGER
        if cap > phase_cap2(phase, ledger):
            raise SystemExit(f"cap {cap} above the {phase} cap {phase_cap2(phase, ledger):.2f}")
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


# ----------------------------------------------------------------------------- operator calls after a stop
class Operator2(R.Operator):
    """The round-1 operator; when a line runs again after a stop, a call whose generation, kind, attempt and prompt
    appear in the line's latest old log (line*.jsonl.prev<time>) gets the logged replies in their logged order before
    the call cache is asked. Copies of one prompt sent at once then get the replies they got before the stop (the call
    cache keeps one reply per prompt; pre-registration C4)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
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

    def ask(self, ctx, kind: str, prompt: str, gen: int, attempt: int):
        if self.scripted is not None:
            return super().ask(ctx, kind, prompt, gen, attempt)
        import datetime as dt
        import hashlib
        h = hashlib.sha256(prompt.encode()).hexdigest()
        q = self._queue(ctx)
        with self._rlk:
            lst = q.get((gen, kind, attempt, h))
            o = lst.pop(0) if lst else None
        if o is None:
            return super().ask(ctx, kind, prompt, gen, attempt)
        row = {k: v for k, v in o.items() if k not in ("t", "call_id")}
        row.update(cached=True, route="log replay", api_usd=0.0)
        R.ledger_write({"row": "operator", "phase": ctx.phase, "lane": self.guard.lane, "proc": self.proc,
                        "why": f"{ctx.method}/{ctx.regime}/line{ctx.line}/g{gen}/{kind}/a{attempt}", "api_usd": 0.0,
                        "list_usd": row.get("list_usd", 0.0), "prompt_tokens": row.get("prompt_tokens"),
                        "output_tokens": row.get("output_tokens"), "reasoning_tokens": row.get("reasoning_tokens"),
                        "cached": True, "route": "log replay"}, self.ledger)
        p = self.out / ctx.phase / "ops" / ctx.method / ctx.regime / f"line{ctx.line}.jsonl"
        with self.lk:
            p.parent.mkdir(parents=True, exist_ok=True)
            row["call_id"] = f"{ctx.method}/{ctx.regime}/{ctx.line}/{gen}/{kind}/{attempt}/{h[:12]}"
            with open(p, "a") as fh:
                fh.write(json.dumps(dict(row, t=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))) + "\n")
        t = R.OpText(row["reply"])
        t.call_id = row["call_id"]
        return t


# ----------------------------------------------------------------------------- episodes
class Runner2(R.Runner):
    """The round-1 runner on this study's regimes and store, with a claim file per episode in flight (another lane
    process that needs the same episode waits for it instead of running it again)."""

    def __init__(self, client, guard, parallel, proc, out=None, policy=None, ledger=None):
        super().__init__(client, guard, parallel, proc, out=out or OUT, policy=policy, use_stored=False,
                         ledger=ledger or LEDGER)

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
                t0 = time.time()
                while claim.exists() and not p.exists() and time.time() - claim.stat().st_mtime < CLAIM_MAX_AGE:
                    time.sleep(10.0)
                if p.exists():
                    return json.loads(p.read_text())
                if claim.exists() and time.time() - claim.stat().st_mtime >= CLAIM_MAX_AGE:
                    claim.unlink(missing_ok=True)                    # a stale claim of a dead process
        if p.exists():                       # another lane stored it between the first check and the claim (C2)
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
                                        "proc": self.proc, "why": why, "regime": regime, "key": E.key(g), "seed": seed,
                                        "attempt": attempt, "api_usd": round(w.api, 6), "error": msg}, self.ledger)
                        if isinstance(e, R.SpendCap) or attempt + 1 >= R.ATTEMPTS or not any(x in msg for x in R.TRANSIENT):
                            raise
                        pause = min(900.0, 60.0 * 2 ** attempt)
                        print(f"[{self.proc}] {regime} {E.key(g)} s{seed} attempt {attempt} failed ({msg[:100]}); retry "
                              f"in {pause:.0f}s", flush=True)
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
        res = M2.make(regime, g, eng, seed).run()
        res.pop("trace", None)
        C = eng.rec.rows
        pin, pout = sum(c[3] for c in C), sum(c[4] for c in C)
        rec = {"regime": regime, "model": MODEL, "seed": seed, "key": E.key(g), "family": E.family(g),
               "label": E.label(g), "genome": g, "relevant": E.relevant(g), "why": why, "result": res,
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
                            "why": why, "regime": regime, "key": E.key(g), "seed": seed,
                            "api_usd": round(eng.rec.api_cost, 6), "list_usd": round(R.list_cost(pin, pout), 6),
                            "calls": len(C), "api_calls": eng.rec.api_calls, "prompt_tokens": pin, "output_tokens": pout,
                            "wall_s": rec["wall_s"]}, self.ledger)
            print(f"[{self.proc}] {why} {regime} {E.key(g)} s{seed} calls={len(C)} api=${eng.rec.api_cost:.4f} "
                  f"wall={rec['wall_s']}s lane=${self.guard.total():.2f}", flush=True)
        return rec


# ----------------------------------------------------------------------------- the context of a deme or line
class RunCtx2:
    def __init__(self, runner, op, phase, method, regime, line, ring):
        self.runner, self.op, self.phase, self.method, self.regime, self.line = runner, op, phase, method, regime, line
        self.ring = list(ring)
        self.diag_cache = {}

    def seeds(self, gen):
        return M2.train_seeds(self.phase, self.regime, self.line, gen)

    def initial(self):
        return M2.initial(self.phase, self.regime, self.line)

    def rng(self, name):
        return M2.method_rng(self.phase, name, self.regime, self.line)

    def evaluate(self, genomes, gen):
        seeds = self.seeds(gen)
        why = f"{self.phase}/{self.method}/{self.regime}/line{self.line}/g{gen}"
        futs = [[self.runner.submit(self.regime, g, s, why) for s in seeds] for g in genomes]
        return [R.summarize([f.result() for f in fs], seeds) for fs in futs]

    def ask(self, kind, prompt, gen, attempt):
        return self.op.ask(self, kind, prompt, gen, attempt)

    def ask_many(self, jobs, gen, attempt=0):
        return self.op.ask_many(self, jobs, gen, attempt)


def line_path(phase, method, regime, line, kind="lines", out=None) -> Path:
    return (out or OUT) / phase / kind / method / regime / f"line{line}.json"


def eval_seeds(phase: str, regime: str) -> list:
    return M2.DEV_EVAL_SEEDS[regime] if phase == "dev2" else M2.HELDOUT_SEEDS[regime]


def evaluate_winner(runner, phase, method, regime, line, hist, out=None):
    ep = line_path(phase, method, regime, line, "eval", out)
    if ep.exists():
        return
    w = hist["winner"]["genome"]
    seeds = eval_seeds(phase, regime)
    why = f"{phase}/{method}/{regime}/line{line}/eval"
    recs = [f.result() for f in [runner.submit(regime, w, s, why) for s in seeds]]
    ep.parent.mkdir(parents=True, exist_ok=True)
    ep.write_text(json.dumps({"method": method, "regime": regime, "line": line, "phase": phase, "key": E.key(w),
                              "genome": w, "scores": {str(s): r["result"]["score"] for s, r in zip(seeds, recs)},
                              "eff": {str(s): r["result"]["auc"] for s, r in zip(seeds, recs)},
                              "costs": {str(s): r["llm"]["cost_usd"] for s, r in zip(seeds, recs)}}))


def run_lines(runner, op, phase, method, regimes, line, out=None) -> dict:
    """A baseline line in each regime (independent), or one metaline of a colony2 version over the regimes (its
    demes); then every winner on the phase's evaluation seeds. Deterministic: rerunning reads the stored episodes and
    the cached operator calls."""
    out = out or OUT
    ring = [r for r in M2.ALL_REGIMES if r in regimes]
    paths = {r: line_path(phase, method, r, line, "lines", out) for r in ring}
    if all(p.exists() for p in paths.values()):
        hists = {r: json.loads(paths[r].read_text()) for r in ring}
    else:
        if method not in M.BASELINES and any(p.exists() for p in paths.values()):
            raise RuntimeError(f"metaline {method} line{line}: some demes stored, others not; remove them to rerun")
        for r in ring:
            opsf = out / phase / "ops" / method / r / f"line{line}.jsonl"
            if opsf.exists() and not paths[r].exists():
                opsf.rename(opsf.with_suffix(f".jsonl.prev{int(time.time())}"))
        ctxs = {r: RunCtx2(runner, op, phase, method, r, line, ring) for r in ring}
        hists = {r: (json.loads(paths[r].read_text()) if paths[r].exists() else M.new_history(method, r, line, phase))
                 for r in ring}
        todo = {r: ctxs[r] for r in ring if not paths[r].exists()}
        M2.run_method2(method, todo if method in M.BASELINES else ctxs, hists)
        for r in todo:
            paths[r].parent.mkdir(parents=True, exist_ok=True)
            paths[r].write_text(json.dumps(hists[r], default=str))
        print(f"[{runner.proc}] == done: {phase} {method} line{line} ({', '.join(ring)})", flush=True)
    for r in ring:
        evaluate_winner(runner, phase, method, r, line, hists[r], out)
    return hists


# ----------------------------------------------------------------------------- dry run, replay, fingerprints, projection
DRY_CONFIG = dict(survival="lifecycle", b=5, parents="budders",
                  ops={"design_niche": 0.4, "cultural": 0.2, "recombine": 0.15, "mutate": 0.1, "migrant": 0.15},
                  aos={"alpha": 0.3, "p_min": 0.08}, migration=1, winner="lifetime")


def dry(methods=("A", "D", "E", "dry-meta"), out: Path = None) -> dict:
    """Every regime with the rule-based team policy and the scripted operator model: the baselines one regime at a
    time, and a provisional metapopulation configuration (DRY_CONFIG, the richest mix of operators: an upper bound on
    operator calls) over all four regimes; records evaluations, episodes, operator prompts and fills."""
    from nc_span_run import dry_policy
    M2.VERSIONS2.setdefault("dry-meta", DRY_CONFIG)
    import fcntl
    tmp = Path(tempfile.mkdtemp(prefix="evo_methods2_dry_"))
    res = {}

    def save():
        (out or OUT).mkdir(parents=True, exist_ok=True)
        with open((out or OUT) / "dry_run.lock", "w") as lf:            # several dry processes merge their rows
            fcntl.flock(lf, fcntl.LOCK_EX)
            f = (out or OUT) / "dry_run.json"
            cur = json.loads(f.read_text()) if f.exists() else {}
            cur.update(res)
            f.write_text(json.dumps(dict(sorted(cur.items())), indent=1))
    for m in methods:
        for regimes in ([[r] for r in M2.ALL_REGIMES] if m in M.BASELINES else [M2.ALL_REGIMES]):
            phase = "conf2" if M2.TRANSFER in regimes else "dev2"        # X exists in the confirmation only
            rows = []
            runner = Runner2(None, None, 8, "dry", out=tmp, policy=dry_policy(rows))
            model = M.ScriptedModel("dry2")
            op = R.Operator(None, None, "dry", out=tmp, scripted=model)
            hists = run_lines(runner, op, phase, m, regimes, 0, out=tmp)
            runner.close()
            for r in regimes:
                h = hists[r]
                opsf = tmp / phase / "ops" / m / r / "line0.jsonl"
                ops = [json.loads(x) for x in opsf.read_text().splitlines()] if opsf.exists() else []
                res[f"{r}|{m}"] = {
                    "evaluations": len(h["evals"]), "per_generation": [len(g["members"]) for g in h["gens"]],
                    "seeds_per_generation": [len(g["seeds"]) for g in h["gens"]],
                    "distinct_designs": len({e["key"] for e in h["evals"]}),
                    "episodes": len({(e["key"], s) for e in h["evals"] for s in e["scores"]}),
                    "winner": h["winner"]["key"], "operator_calls": len(ops),
                    "prompt_chars_mean": float(np.mean([o["prompt_chars"] for o in ops])) if ops else 0.0,
                    "by_kind": {k: sum(o["kind"] == k for o in ops) for k in sorted({o["kind"] for o in ops})},
                    "fills": sum(ev.get("filled", 0) for ev in h["events"]),
                    "migrants": sum(1 for ev in h["events"] if ev.get("kind") == "migrate"),
                    "team_calls_total": len(rows)}
                print(r, m, res[f"{r}|{m}"], flush=True)
            save()
    shutil.rmtree(tmp, ignore_errors=True)
    return res


C_STORED = ROOT / "experiments/nc/coupled/episodes/rescue/gemini-2.5-flash-lite"
C_NAMED = {"hierarchy": E.NAMED["coordinator"], "threshold2-v2": E.NAMED["threshold2"], "roost-v1": E.NAMED["mosaic"],
           "mosaic-11101-con-f0": dict(E.NAMED["mosaic"], mos_relay="contact")}


def replay(seeds=(0, 1, 2)) -> dict:
    """The coupled study's stored episodes of the simple and complex worlds at 32 drones and c = 0.75 through H1 and
    H3, from the call cache only (a client that cannot make a request): each must be reproduced exactly."""
    from nc_span_run import SpanEngine, engine_settings
    rows = []
    for regime, world in (("H1", "simple-c75-32"), ("H3", "complex-c75-32")):
        for d, g in C_NAMED.items():
            for s in seeds:
                rec = json.loads((C_STORED / world / d / f"s{s}.json").read_text())
                eng = SpanEngine(R.cache_only_client(), MODEL, temperature=0.7, base_seed=s, **engine_settings("rescue", MODEL))
                try:
                    res = json.loads(json.dumps(M2.make(regime, g, eng, s).run(), default=str))
                    ok = res["score"] == rec["result"]["score"] and res["curve"] == rec["result"]["curve"]
                except LookupError as e:
                    ok, res = False, {"error": str(e)}
                rows.append({"regime": regime, "design": d, "seed": s, "ok": bool(ok), "api_calls": eng.rec.api_calls})
                print("replay", regime, d, s, ok, flush=True)
    out = {"episodes": rows, "all_ok": all(r["ok"] for r in rows), "api_calls": sum(r["api_calls"] for r in rows)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "replay.json").write_text(json.dumps(out, indent=1))
    return out


def stored_costs() -> dict:
    """Mean list-price cost per episode by family: H1 and H3 from the coupled study's stored c = 0.75 cells (32 drones;
    coordinator, threshold, Mosaic); H2 and X scaled from the round-1 R0 and R2 stores by the dry run's prompt
    characters per episode (16 drones, 8 drones in the wildfire world)."""
    fam = {}
    for regime, world in (("H1", "simple-c75-32"), ("H3", "complex-c75-32")):
        for d, g in C_NAMED.items():
            cs = [json.loads(Path(f).read_text())["llm"]["cost_usd"] for f in glob.glob(str(C_STORED / world / d / "s*.json"))]
            if cs:
                fam.setdefault((regime, E.family(g)), []).extend(cs)
    base = R.stored_costs()["family"]
    return {k: float(np.mean(v)) for k, v in fam.items()}, base


def projection(dry_res: dict = None, dev_versions: int = 4, conf_lines: int = 3) -> dict:
    """List-price projection (= API spend for uncached calls). Per evaluation: the regime's mean stored cost of the
    decentralized families (threshold, Mosaic) x seeds per generation ('mean'), or 1.5 x ('high'); a line = 50
    evaluations x 0.65 (the sharing of designs within a line measured in round 1) + operator calls (dry-run calls x
    prompt chars / 3.5 x US$2 + 1,500 output tokens x US$10 per 1M; 'high' 5,000 tokens and 50% re-asks) + the winner
    evaluation. Development: D and E x 2 lines x 3 regimes; `dev_versions` metalines (line 0; the richest dry
    configuration's operator calls) and one line-1 check. Confirmation: ours, D, E, A x `conf_lines` lines x 4
    regimes, the winners on the held-out seeds, and the anchors (3 designs x the held-out seeds of each regime)."""
    dry_res = dry_res or json.loads((OUT / "dry_run.json").read_text())
    fam, base = stored_costs()
    chars = {}                               # mean prompt chars per episode of the named designs (dry run, rule-based)
    per_ep = {}
    for r in M2.ALL_REGIMES:
        if r in ("H1", "H3"):
            per_ep[r] = float(np.mean([fam[(r, "threshold")], fam[(r, "mosaic")]]))
        else:
            ref = "R2" if r == "H2" else "R0"
            scale = {"H2": 2.3, "X": 1.0}[r]        # 16 drones: about 2.3 x the 8-drone prompt characters (dry run)
            per_ep[r] = float(np.mean([base[(ref, "threshold")], base[(ref, "mosaic")]])) * scale
    out = {"per_episode": per_ep}

    def ev_cost(r, kind):
        return per_ep[r] * M2.SEEDS_PER_GEN[r] * (1.0 if kind == "mean" else 1.5)

    def op_cost(r, m, kind):
        d = dry_res.get(f"{r}|{m}") or {}
        calls, ch = d.get("operator_calls", 0), d.get("prompt_chars_mean", 12000.0)
        out_tok, extra = (1500, 0.1) if kind == "mean" else (5000, 0.5)
        return calls * (1 + extra) * (ch / 3.5 * R.OPS_PRICE[0] + out_tok * R.OPS_PRICE[1]) / 1e6

    def line_cost(r, m, kind):
        return 50 * ev_cost(r, kind) * 0.65 + op_cost(r, m, kind)

    def win_cost(r, phase, kind):
        return len(eval_seeds(phase, r)) * per_ep[r] * (1.0 if kind == "mean" else 1.5)

    for kind in ("mean", "high"):
        dev = {}
        for r in M2.DEV_REGIMES:
            dev[r] = {"D": 2 * (line_cost(r, "D", kind) + win_cost(r, "dev2", kind)),
                      "E": 2 * (line_cost(r, "E", kind) + win_cost(r, "dev2", kind)),
                      "versions": (dev_versions + 1) * (line_cost(r, "dry-meta", kind) + win_cost(r, "dev2", kind))}
        conf = {}
        for r in M2.ALL_REGIMES:
            conf[r] = {m: conf_lines * (line_cost(r, m if m != "ours" else "dry-meta", kind) + win_cost(r, "conf2", kind))
                       for m in ("ours", "D", "E", "A")}
            conf[r]["anchors"] = 3 * win_cost(r, "conf2", kind)
        out[kind] = {"dev": {"by_regime": {r: {k: round(v, 2) for k, v in c.items()} for r, c in dev.items()},
                             "total": round(sum(sum(c.values()) for c in dev.values()), 2)},
                     "conf": {"by_regime": {r: {k: round(v, 2) for k, v in c.items()} for r, c in conf.items()},
                              "total": round(sum(sum(c.values()) for c in conf.values()), 2),
                              "per_line": {m: round(sum(line_cost(r, m if m != "ours" else "dry-meta", kind)
                                                        + win_cost(r, "conf2", kind) for r in M2.ALL_REGIMES), 2)
                                           for m in ("ours", "D", "E", "A")}}}
    return out


def conf_plan(spent_dev: float, proj: dict) -> dict:
    """The confirmation step of the registered drop order: (0) 3 lines per method in H1, H2, H3 and X; (1) 2 lines;
    (2) 2 lines without H3. A step runs if 1.25 x its 'mean' projection fits in the confirmation cap; otherwise the
    study stops (the minimal confirmation is step 2)."""
    cap = ROUND_CAP - spent_dev
    by = proj["mean"]["conf"]["by_regime"]
    per3 = {r: sum(v for k, v in c.items() if k != "anchors") for r, c in by.items()}
    anchors = {r: c["anchors"] for r, c in by.items()}
    steps = [("0", {r: per3[r] + anchors[r] for r in by}),
             ("1", {r: per3[r] * 2 / 3 + anchors[r] for r in by}),
             ("2", {r: per3[r] * 2 / 3 + anchors[r] for r in by if r != "H3"})]
    for name, cells in steps:
        tot = sum(cells.values())
        if 1.25 * tot <= cap:
            return {"step": name, "projected": round(tot, 2), "cap": round(cap, 2), "lines": 3 if name == "0" else 2,
                    "regimes": list(cells)}
    return {"step": "stop", "cap": round(cap, 2), "projected_minimal": round(sum(steps[2][1].values()), 2)}


# ----------------------------------------------------------------------------- main
def status():
    for phase in ("dev2", "conf2"):
        rows = R.ledger_rows(LEDGER)
        lanes = sorted({r.get("lane") for r in rows if r.get("phase") == phase})
        print(f"{phase}: spent ${R.spent(phase, path=LEDGER):.2f}; cap ${phase_cap2(phase):.2f}; by lane "
              + ", ".join(f"{ln} ${R.spent(phase, ln, LEDGER):.2f}" for ln in lanes))
        root = OUT / phase / "lines"
        for p in sorted(root.glob("*/*/line*.json")) if root.exists() else []:
            h = json.loads(p.read_text())
            ev = line_path(phase, h["method"], h["regime"], h["line"], "eval")
            print(f"  {h['method']} {h['regime']} line{h['line']}: winner {h['winner']['key']}" + (" (evaluated)" if ev.exists() else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "replay", "fingerprint", "project", "run", "anchors", "status"])
    ap.add_argument("--phase", default="dev2", choices=["dev2", "conf2"])
    ap.add_argument("--methods", default="D,E")
    ap.add_argument("--regimes", default="H1,H2,H3")
    ap.add_argument("--lines", default="0,1")
    ap.add_argument("--lane", default=None)
    ap.add_argument("--cap", type=float, default=0.0, help="lane cap (US$, cumulative for the phase)")
    ap.add_argument("--parallel", type=int, default=60)
    ap.add_argument("--concurrency", type=int, default=150)
    ap.add_argument("--ops-concurrency", type=int, default=12)
    a = ap.parse_args()
    if a.cmd == "dry":
        dry(methods=tuple(a.methods.split(",")))
        return
    if a.cmd == "replay":
        print("all ok:", replay()["all_ok"])
        return
    if a.cmd == "fingerprint":
        fp = {m: M2.fingerprint2(m) for m in a.methods.split(",")}
        print(json.dumps(fp, indent=1))
        OUT.mkdir(parents=True, exist_ok=True)
        cur = json.loads((OUT / "fingerprints.json").read_text()) if (OUT / "fingerprints.json").exists() else {}
        cur.update(fp)
        (OUT / "fingerprints.json").write_text(json.dumps(cur, indent=1))
        return
    if a.cmd == "project":
        pr = projection()
        pr["conf_plan_if_dev_spends"] = {str(s): conf_plan(s, pr) for s in (60, 80, 100, 110)}
        print(json.dumps(pr, indent=1))
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "projection.json").write_text(json.dumps(pr, indent=1))
        return
    if a.cmd == "status":
        status()
        return
    ok, why = registered(a.phase)
    if not ok:
        raise SystemExit(f"not registered: {why}")
    regimes = [r for r in M2.ALL_REGIMES if r in a.regimes.split(",")]
    lane = a.lane or "+".join(regimes)
    OUT.mkdir(parents=True, exist_ok=True)
    lk = R.lane_lock(OUT / f"runner_{lane}.lock")  # noqa: F841
    if a.cap <= 0:
        raise SystemExit("give --cap")
    proc = f"{a.phase}-{lane}-{os.getpid()}"
    guard = Guard2(a.phase, lane, a.cap)
    team = R.CompactClient(CACHE_DIR / f"{lane}.sqlite", max_concurrency=a.concurrency, timeout_s=180, max_retries=30,
                           cache_dir=str(ROOT / ".cache/llm"))
    from natureswarm.llm import LLMClient
    opc = LLMClient(max_concurrency=a.ops_concurrency, timeout_s=600, max_retries=30, cache_dir=str(ROOT / ".cache/llm"))
    runner = Runner2(team, guard, a.parallel, proc)
    op = Operator2(opc, guard, proc, out=OUT, concurrency=a.ops_concurrency, ledger=LEDGER)
    stop = threading.Event()

    def progress():
        while not stop.wait(60.0):
            st, so = team.stats.snapshot()["total"], opc.stats.snapshot()["total"]
            R.ledger_write({"row": "progress", "phase": a.phase, "lane": lane, "proc": proc,
                            "team_api_usd": round(float(st.get("api_cost_usd", 0.0)), 6),
                            "ops_api_usd": round(float(so.get("api_cost_usd", 0.0)), 6), "episodes_run": runner.ran}, LEDGER)
    threading.Thread(target=progress, daemon=True).start()
    fails = 0
    if a.cmd == "anchors":
        futs = [runner.submit(r, E.NAMED[n], s, f"{a.phase}/anchor/{n}/{r}") for r in regimes for n in ANCHORS
                for s in eval_seeds(a.phase, r)]
        for f in futs:
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"[{proc}] ANCHOR FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
    else:
        jobs = [(m, int(ln)) for m in a.methods.split(",") for ln in a.lines.split(",")]
        print(f"[{proc}] {len(jobs)} jobs on {regimes}; lane cap ${a.cap:.2f}; spent ${guard.total():.3f}", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as ex:
            futs = {ex.submit(run_lines, runner, op, a.phase, m, regimes, ln): (m, ln) for m, ln in jobs}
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
    R.ledger_write({"row": "process", "phase": a.phase, "lane": lane, "proc": proc, "episodes_run": runner.ran,
                    "failed": fails, "team_api_usd": round(float(st.get("api_cost_usd", 0.0)), 6),
                    "team_calls": st.get("calls", 0), "team_cache_hits": st.get("cache_hits", 0),
                    "ops_api_usd": round(float(so.get("api_cost_usd", 0.0)), 6), "ops_calls": so.get("calls", 0),
                    "ops_cache_hits": so.get("cache_hits", 0)}, LEDGER)
    print(f"[{proc}] done; lane spend ${guard.total():.3f}; failed {fails}", flush=True)


if __name__ == "__main__":
    main()
