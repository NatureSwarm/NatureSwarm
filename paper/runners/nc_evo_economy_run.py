"""Runner of round 4 (the colony economy; natureenv/economy.py, natureenv/evo_economy.py).

Protocol registrations/evo_dev_protocol4.md; every paid call is refused until it is committed and pushed. Ledger
experiments/nc/evo_methods4/spend.jsonl (round-1 ledger rules). Caps: round 4 US$250 in all; the pilot US$15.

  python3 scripts/nc_evo_economy_run.py dry               rule-based agents and the scripted operator (no call)
  python3 scripts/nc_evo_economy_run.py pilot --cap 15    the pilot of protocol section 5
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_evo_methods_run as R  # noqa: E402
import nc_evo_methods3_run as R3  # noqa: E402
from natureswarm.natureenv import economy as EC  # noqa: E402
from natureswarm.natureenv import evo_economy as EV  # noqa: E402
from natureswarm.natureenv.common import DecisionEngine  # noqa: E402

OUT = ROOT / "experiments/nc/evo_methods4"
LEDGER = OUT / "spend.jsonl"
CACHE_DIR = ROOT / ".cache/evo_methods4"
PROTOCOL = ROOT / "paper_nc/notes/evo_dev_protocol4.md"
MODEL = "gemini-2.5-flash-lite"
ROUND_CAP, PILOT_CAP = 250.0, 15.0
RESERVE = 0.06
R.MIN_FREE = 1.0e9


class Guard4(R.Guard):
    def __init__(self, phase, lane, cap):
        # every round-4 phase and every other lane counts against the round cap (prereg C3: conf4c was missing here)
        lim = PILOT_CAP if phase == "pilot4" else ROUND_CAP - sum(R.spent(p, path=LEDGER) for p in
                                                                  ("pilot4", "dev4", "conf4", "conf4c")) \
            + R.spent(phase, lane, LEDGER)
        if cap > lim + 1e-9:
            raise SystemExit(f"cap {cap} above the {phase} limit {lim:.2f}")
        self.phase, self.lane, self.cap, self.ledger = phase, lane, cap, LEDGER
        self.base = R.spent(phase, lane, LEDGER)
        self.paid, self.reserved, self.live = 0.0, 0.0, set()
        self.lk = threading.Lock()


def registered(phase: str = "dev4") -> tuple:
    proto = ROOT / "paper_nc/notes/prereg_evo_methods4.md" if phase.startswith("conf4") else PROTOCOL
    rel = str(proto.relative_to(ROOT))
    if not proto.exists() or not R.git("ls-files", rel):
        return False, "protocol not committed"
    first = R.git("log", "--diff-filter=A", "--format=%H", "--", rel).splitlines()
    if not first or not R.git("branch", "-r", "--contains", first[-1]):
        return False, "protocol commit not on the remote"
    return True, first[-1]


def _ops_rows(p: Path) -> list:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _ops_key(o: dict) -> tuple:
    return o["gen"], o["kind"], o["attempt"], o["prompt_sha256"], o["reply"]


class Operator4(R3.Operator3):
    """Operator3 with one change to the replay after a stop (prereg_evo_methods4.md C3): a line replays the most
    complete of its old logs rather than only the latest. A rerun that is itself stopped leaves a log that is a prefix
    of the one it replayed; the latest log is then the shorter one, and replaying it alone would lose the logged
    replies after the prefix. Rule: start from the latest old log; an older log replaces it when the current choice is
    a prefix of it (same generation, kind, attempt, prompt hash and reply, in order) and it is longer. The choice is
    printed per line."""

    def _queue(self, ctx) -> dict:
        key = (ctx.phase, ctx.method, ctx.regime, ctx.line)
        with self._rlk:
            if key not in self._replay:
                d = self.out / ctx.phase / "ops" / ctx.method / ctx.regime
                prev = sorted(d.glob(f"line{ctx.line}.jsonl.prev*"), key=lambda p: int(p.name.rsplit("prev", 1)[1]))
                q, used = {}, None
                if prev:
                    used, rows = prev[-1], _ops_rows(prev[-1])
                    for p in reversed(prev[:-1]):
                        older = _ops_rows(p)
                        if len(older) > len(rows) and [_ops_key(o) for o in older[:len(rows)]] == [_ops_key(o) for o in rows]:
                            used, rows = p, older
                    for o in rows:
                        q.setdefault((o["gen"], o["kind"], o["attempt"], o["prompt_sha256"]), []).append(o)
                    print(f"[{self.proc}] replay {ctx.phase} {ctx.method} {ctx.regime} line{ctx.line}: {used.name} "
                          f"({len(rows)} replies; {len(prev)} old logs)", flush=True)
                self._replay[key] = q
            return self._replay[key]


def ep_path(world, g, seed, out=None):
    return (out or OUT) / "episodes" / world / EC.key(g) / f"s{seed}.json"


class Runner4:
    def __init__(self, client, guard, parallel, proc, policy=None, out=None):
        self.client, self.guard, self.proc, self.policy, self.out = client, guard, proc, policy, out or OUT
        self.pool = ThreadPoolExecutor(max_workers=parallel)
        self.lock, self.inflight, self.ran = threading.Lock(), {}, 0

    def submit(self, world, g, seed, why):
        p = ep_path(world, g, seed, self.out)
        with self.lock:
            if str(p) not in self.inflight:
                self.inflight[str(p)] = self.pool.submit(self._episode, world, g, seed, p, why)
            return self.inflight[str(p)]

    def _episode(self, world, g, seed, p, why):
        if p.exists():
            return json.loads(p.read_text())
        if self.policy is not None:
            return self._run(world, g, seed, p, why, None)
        R.wait_for_disk(self.proc)
        self.guard.hold(RESERVE)
        paid = 0.0
        try:
            for attempt in range(R.ATTEMPTS):
                w = R.Spend(self.client, self.guard)
                self.guard.live.add(w)
                try:
                    rec = self._run(world, g, seed, p, why, w)
                    paid += w.api
                    return rec
                except Exception as e:  # noqa: BLE001
                    paid += w.api
                    msg = f"{type(e).__name__}: {str(e)[:300]}"
                    R.ledger_write({"row": "failed_attempt", "phase": self.guard.phase, "lane": self.guard.lane,
                                    "proc": self.proc, "why": why, "world": world, "key": EC.key(g), "seed": seed,
                                    "attempt": attempt, "api_usd": round(w.api, 6), "error": msg}, LEDGER)
                    if isinstance(e, R.SpendCap) or attempt + 1 >= R.ATTEMPTS or not any(x in msg for x in R.TRANSIENT):
                        raise
                    time.sleep(min(900.0, 60.0 * 2 ** attempt))
                finally:
                    self.guard.live.discard(w)
        finally:
            self.guard.release(RESERVE, paid)

    def _run(self, world, g, seed, p, why, client):
        eng = DecisionEngine(client, MODEL, temperature=0.7, max_output_tokens=700, workers=8, thinking=0,
                             policy=self.policy, base_seed=seed)
        t0 = time.time()
        res = EC.Economy(EC.CONFIGS[world], g, eng, seed).run()
        rec = {"world": world, "seed": seed, "key": EC.key(g), "genome": EC.canonical(g), "why": why, "result": res,
               "llm": eng.stats(), "wall_s": round(time.time() - t0, 1)}
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, default=str))
        tmp.rename(p)
        with self.lock:
            self.ran += 1
        if self.policy is None:
            st = eng.stats()
            R.ledger_write({"row": "episode", "phase": self.guard.phase, "lane": self.guard.lane, "proc": self.proc,
                            "why": why, "world": world, "key": EC.key(g), "seed": seed, "api_usd": round(client.api, 6),
                            "list_usd": round(R.list_cost(st["prompt_tokens"], st["output_tokens"]), 6),
                            "calls": st["calls"], "prompt_tokens": st["prompt_tokens"],
                            "output_tokens": st["output_tokens"], "wall_s": rec["wall_s"]}, LEDGER)
            print(f"[{self.proc}] {why} {world} {EC.key(g)} s{seed} calls={st['calls']} api=${client.api:.4f} "
                  f"short={res['short']:.3f} long={res['long']:.3f} lane=${self.guard.total():.2f}", flush=True)
        return rec


class PilotCtx:
    """The operator's context for the pilot's design calls (Operator3 logs and caches them)."""

    def __init__(self, horizon, call):
        self.phase, self.method, self.regime, self.line = "pilot4", f"pilot-{horizon}", "economy-a", call


def pilot(runner, op, out):
    A_SEEDS, B_SEEDS, C_SEEDS = list(range(600, 606)), list(range(606, 610)), list(range(600, 604))
    rng = __import__("random").Random(4)
    designs = {n: EC.canonical(g) for n, g in EC.STARTS.items()}
    designs.update({f"random{i}": EC.random_genome(rng) for i in range(3)})
    # part A: dynamics and cost; part C: the held-out world
    fa = {(n, s): runner.submit("economy-a", g, s, f"pilot4/A/{n}") for n, g in designs.items() for s in A_SEEDS + B_SEEDS}
    fc = {(n, s): runner.submit("economy-b", g, s, f"pilot4/C/{n}") for n, g in EC.STARTS.items() for s in C_SEEDS}
    A = {k: f.result()["result"] for k, f in fa.items()}
    C = {k: f.result()["result"] for k, f in fc.items()}
    # part B: the operator's proposals at each horizon from the part-A archive (worlds 600-605)
    B = {}
    for hz in ("short", "long"):
        evs = [{"i": i, "gen": 0, "genome": g, "fitness": float(np.mean([A[(n, s)][hz] for s in A_SEEDS])),
                "scores": {str(s): A[(n, s)][hz] for s in A_SEEDS}} for i, (n, g) in enumerate(designs.items())]
        for call in range(3):
            prompt = EV.design_prompt(evs, hz, 4, 1, 4) + f"\n(Proposal round {call + 1}.)"
            reply = op.ask(PilotCtx(hz, call), "design", prompt, 1, 0)
            props = EV.parse(reply)
            disp = float(np.mean([EV.gdist(a[0], b[0]) for i, a in enumerate(props) for b in props[i + 1:]])) if len(props) > 1 else None
            fs = {(j, s): runner.submit("economy-a", g, s, f"pilot4/B/{hz}/{call}/{j}") for j, (g, _, _) in enumerate(props)
                  for s in B_SEEDS}
            res = {k: f.result()["result"] for k, f in fs.items()}
            B[f"{hz}/{call}"] = {"dispersion": disp, "proposals": [
                {"genome": g, "predicted": pr, "confidence": cf, "short": float(np.mean([res[(j, s)]["short"] for s in B_SEEDS])),
                 "long": float(np.mean([res[(j, s)]["long"] for s in B_SEEDS]))} for j, (g, pr, cf) in enumerate(props)]}
    outp = {"designs": designs,
            "A": {f"{n}|{s}": {k: v for k, v in r.items() if k != "log"} for (n, s), r in A.items()},
            "C": {f"{n}|{s}": {k: v for k, v in r.items() if k != "log"} for (n, s), r in C.items()}, "B": B}
    (out / "pilot.json").write_text(json.dumps(outp, indent=1, default=str))
    return outp


COND_WORLD = {"informed": "economy-a2", "blind": "economy-a2", "deceptive": "economy-a2-dec"}


def pilot2(runner, op, out):
    """The re-pilot (protocol C2): six designs without notes on worlds 600-609 of economy-a2 and economy-a2-dec; for
    each condition three operator calls of 4 proposals at the long horizon from the archive of the six designs on
    worlds 600-605, evaluated on worlds 606-609."""
    A_SEEDS, B_SEEDS = list(range(600, 606)), list(range(606, 610))
    rng = __import__("random").Random(4)
    designs = {n: EV.nonotes(g) for n, g in EC.STARTS.items()}
    designs.update({f"random{i}": EV.nonotes(EC.random_genome(rng)) for i in range(3)})
    A = {}
    for w in sorted(set(COND_WORLD.values())):
        fs = {(w, n, s): runner.submit(w, g, s, f"pilot4b/A/{n}") for n, g in designs.items() for s in A_SEEDS + B_SEEDS}
        A.update({k: f.result()["result"] for k, f in fs.items()})
    B = {}
    for cond, w in COND_WORLD.items():
        evs = [{"i": i, "gen": 0, "genome": g, "fitness": float(np.mean([A[(w, n, s)]["long"] for s in A_SEEDS])),
                "scores": {str(s): A[(w, n, s)]["long"] for s in A_SEEDS}} for i, (n, g) in enumerate(designs.items())]
        for call in range(3):
            prompt = EV.design_prompt(evs, "long", 4, 1, 4, cond) + f"\n(Proposal round {call + 1}.)"
            props = EV.parse(op.ask(PilotCtx(cond, call), "design", prompt, 1, 0), cond)
            disp = float(np.mean([EV.gdist(a[0], b[0]) for i, a in enumerate(props) for b in props[i + 1:]])) if len(props) > 1 else None
            fs = {(j, s): runner.submit(w, g, s, f"pilot4b/B/{cond}/{call}/{j}") for j, (g, _, _) in enumerate(props) for s in B_SEEDS}
            res = {k: f.result()["result"] for k, f in fs.items()}
            B[f"{cond}/{call}"] = {"dispersion": disp, "proposals": [
                {"genome": g, "predicted": pr, "confidence": cf, "long": float(np.mean([res[(j, s)]["long"] for s in B_SEEDS])),
                 "short": float(np.mean([res[(j, s)]["short"] for s in B_SEEDS]))} for j, (g, pr, cf) in enumerate(props)]}
    outp = {"designs": designs, "A": {f"{w}|{n}|{s}": {k: v for k, v in r.items() if k != "log"} for (w, n, s), r in A.items()},
            "B": B}
    (out / "pilot2.json").write_text(json.dumps(outp, indent=1, default=str))
    return outp


def pilot3(runner, op, out):
    """The stricter re-pilot (protocol C4): INFORMED, the strengthened BLIND and DECEPTIVE alike; six operator calls of
    4 proposals per condition (24) at the long horizon from the archive of the six designs on worlds 600-605,
    evaluated on worlds 606-609; BLIND uses a new map (gene order, level codes, value maps) for every call."""
    A_SEEDS, B_SEEDS = list(range(600, 606)), list(range(606, 610))
    rng = __import__("random").Random(4)
    designs = {n: EV.nonotes(g) for n, g in EC.STARTS.items()}
    designs.update({f"random{i}": EV.nonotes(EC.random_genome(rng)) for i in range(3)})
    worlds = {"informed": "economy-a2", "blind2": "economy-a2", "deceptive": "economy-a2-dec"}
    A = {}
    for w in sorted(set(worlds.values())):
        fs = {(w, n, s): runner.submit(w, g, s, f"pilot4c/A/{n}") for n, g in designs.items() for s in A_SEEDS + B_SEEDS}
        A.update({k: f.result()["result"] for k, f in fs.items()})
    B = {}
    for cond, w in worlds.items():
        evs = [{"i": i, "gen": 0, "genome": g, "fitness": float(np.mean([A[(w, n, s)]["long"] for s in A_SEEDS])),
                "scores": {str(s): A[(w, n, s)]["long"] for s in A_SEEDS}} for i, (n, g) in enumerate(designs.items())]
        for call in range(6):
            tag = f"\n(Proposal round {call + 1} of the stricter check.)"
            if cond == "blind2":
                bm = EV.BlindMap(1000 + call)
                props = EV.parse_blind2(op.ask(PilotCtx(cond, call), "design",
                                               EV.design_prompt_blind2(evs, 4, 1, 4, bm) + tag, 1, 0), bm)
            else:
                cnd = "informed"
                props = EV.parse(op.ask(PilotCtx(cond + "3", call), "design",
                                        EV.design_prompt(evs, "long", 4, 1, 4, cnd) + tag, 1, 0), cnd)
            disp = float(np.mean([EV.gdist(a[0], b[0]) for i, a in enumerate(props) for b in props[i + 1:]])) if len(props) > 1 else None
            fs = {(j, s): runner.submit(w, g, s, f"pilot4c/B/{cond}/{call}/{j}") for j, (g, _, _) in enumerate(props) for s in B_SEEDS}
            res = {k: f.result()["result"] for k, f in fs.items()}
            B[f"{cond}/{call}"] = {"dispersion": disp, "proposals": [
                {"genome": g, "predicted": pr, "confidence": cf, "long": float(np.mean([res[(j, s)]["long"] for s in B_SEEDS]))}
                for j, (g, pr, cf) in enumerate(props)]}
    (out / "pilot3.json").write_text(json.dumps({"designs": designs, "B": B,
                                                 "A": {f"{w}|{n}|{s}": {"long": r["long"]} for (w, n, s), r in A.items()}},
                                                indent=1, default=str))


WORLDS = {"dev4": {"informed": "economy-a2", "blind2": "economy-a2", "deceptive": "economy-a2-dec", "nosem": "economy-a2"},
          "conf4": {"informed": "economy-b2", "blind2": "economy-b2", "deceptive": "economy-b2-dec", "nosem": "economy-b2"},
          "conf4c": {"informed": "economy-c2", "blind2": "economy-c2", "deceptive": "economy-c2-dec", "nosem": "economy-c2"}}


class LineCtx:
    """A line's context: training worlds shared by the methods of a world (informed and blind share them), long-horizon
    fitness, and operator calls through Operator3 (logged per method-condition, replayed after a stop)."""

    def __init__(self, runner, op, phase, method, cond, world, line):
        self.runner, self.op, self.phase, self.cond, self.world, self.line = runner, op, phase, cond, world, line
        self.method, self.regime = f"{method}-{cond}", world
        self._rng = {}

    def seed(self, j):
        return EV.pool_seed("conf4" if self.phase.startswith("conf4") else self.phase, self.world, self.line, j)

    def rng(self, name):
        import random
        return self._rng.setdefault(name, random.Random(R.stable_seed("eco-rng", self.phase, name, self.world, self.cond,
                                                                      self.line)))

    def run(self, items, horizon):
        why = f"{self.phase}/{self.method}/{self.world}/line{self.line}"
        futs = [[self.runner.submit(self.world, g, s, why) for s in seeds] for g, seeds in items]
        return [[f.result()["result"][horizon] for f in fs] for fs in futs]

    def ask(self, kind, prompt, gen, attempt):
        return self.op.ask(self, kind, prompt, gen, attempt)


def line_path(phase, method, cond, line, kind="lines"):
    return OUT / phase / kind / method / cond / f"line{line}.json"


def run_line(runner, op, phase, method, cond, line):
    world = WORLDS[phase][cond]
    p = line_path(phase, method, cond, line)
    if p.exists():
        h = json.loads(p.read_text())
    else:
        opsf = OUT / phase / "ops" / f"{method}-{cond}" / world / f"line{line}.jsonl"
        if opsf.exists():
            opsf.rename(opsf.with_suffix(f".jsonl.prev{int(time.time())}"))
        ctx = LineCtx(runner, op, phase, method, cond, world, line)
        h = EV.run_method(method, ctx, EV.new_history(method, world, "long", line, phase, condition=cond))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(h, default=str))
        print(f"[{runner.proc}] == done: {phase} {method} {cond} line{line} (used {h['used']})", flush=True)
    ep = line_path(phase, method, cond, line, "eval")
    if not ep.exists():
        w = h["winner"]["genome"]
        seeds = EV.EVAL_SEEDS["conf4" if phase.startswith("conf4") else phase]
        recs = [f.result() for f in [runner.submit(world, w, s, f"{phase}/{method}-{cond}/eval") for s in seeds]]
        ep.parent.mkdir(parents=True, exist_ok=True)
        ep.write_text(json.dumps({"method": method, "cond": cond, "world": world, "line": line, "key": EC.key(w),
                                  "genome": w, "long": {str(s): r["result"]["long"] for s, r in zip(seeds, recs)},
                                  "short": {str(s): r["result"]["short"] for s, r in zip(seeds, recs)},
                                  "dead": {str(s): r["result"]["patches_dead"] for s, r in zip(seeds, recs)}}))
    return h


def lines_main(a):
    ok, why = registered(a.phase)
    if not ok:
        raise SystemExit(f"not registered: {why}")
    import fcntl
    lane = a.lane
    lockf = open(OUT / f"runner_{lane}.lock", "w")
    fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    proc = f"{a.phase}-{lane}-{os.getpid()}"
    guard = Guard4(a.phase, lane, a.cap)
    team = R.CompactClient(CACHE_DIR / f"{lane}.sqlite", max_concurrency=96, timeout_s=180, max_retries=30,
                           cache_dir=str(ROOT / ".cache/llm"))
    from natureswarm.llm import LLMClient
    opc = LLMClient(max_concurrency=6, timeout_s=600, max_retries=30, cache_dir=str(ROOT / ".cache/llm"))
    runner = Runner4(team, guard, a.parallel, proc)
    op = Operator4(opc, guard, proc, out=OUT, concurrency=6, ledger=LEDGER)
    stop = threading.Event()

    def progress():
        while not stop.wait(60.0):
            st, so = team.stats.snapshot()["total"], opc.stats.snapshot()["total"]
            R.ledger_write({"row": "progress", "phase": a.phase, "lane": lane, "proc": proc,
                            "team_api_usd": round(float(st.get("api_cost_usd", 0.0)), 6),
                            "ops_api_usd": round(float(so.get("api_cost_usd", 0.0)), 6), "episodes_run": runner.ran}, LEDGER)
    threading.Thread(target=progress, daemon=True).start()
    jobs = []
    for m in a.methods.split(","):
        for c in a.conds.split(","):
            if (m == "A") != (c in ("nosem",)) and not (m == "A" and c == "deceptive"):
                continue
            jobs += [(m, c, int(ln)) for ln in a.lines.split(",")]
    print(f"[{proc}] {len(jobs)} lines; cap ${a.cap:.2f}; spent ${guard.total():.3f}", flush=True)
    fails = 0
    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as ex:
        futs = {ex.submit(run_line, runner, op, a.phase, m, c, ln): (m, c, ln) for m, c, ln in jobs}
        for f, j in futs.items():
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"[{proc}] JOB FAILED {j} {type(e).__name__}: {str(e)[:300]}", flush=True)
    runner.pool.shutdown(wait=True)
    stop.set()
    st, so = team.stats.snapshot()["total"], opc.stats.snapshot()["total"]
    R.ledger_write({"row": "process", "phase": a.phase, "lane": lane, "proc": proc, "episodes_run": runner.ran,
                    "failed": fails, "team_api_usd": round(float(st.get("api_cost_usd", 0.0)), 6),
                    "ops_api_usd": round(float(so.get("api_cost_usd", 0.0)), 6)}, LEDGER)
    print(f"[{proc}] done; lane spend ${guard.total():.3f}; failed {fails}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "pilot", "pilot2", "pilot3", "fingerprint", "lines"])
    ap.add_argument("--cap", type=float, default=0.0)
    ap.add_argument("--phase", default="dev4")
    ap.add_argument("--methods", default="D,DBIO,GATED,A")
    ap.add_argument("--conds", default="informed,blind2,deceptive,nosem")
    ap.add_argument("--lines", default="0,1")
    ap.add_argument("--lane", default="dev")
    ap.add_argument("--parallel", type=int, default=24)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "lines":
        return lines_main(a)
    if a.cmd == "fingerprint":
        fp = {m: EV.fingerprint(m) for m in ("A", "D", "DBIO", "GATED", "GATED-v2", "GATED-v3")}
        (OUT / "fingerprints.json").write_text(json.dumps(fp, indent=1))
        print(fp)
        return
    if a.cmd == "dry":
        import random
        import tempfile

        def pol(d, rng):
            return {"decision": rng.randint(1, d.n_options)}
        tmp = Path(tempfile.mkdtemp(prefix="eco_dry_"))
        runner = Runner4(None, None, 8, "dry", policy=pol, out=tmp)

        class ScriptOp:
            def ask(self, ctx, kind, prompt, gen, attempt):
                return EV.Scripted("dry4")(kind, prompt)
        t0 = time.time()
        res = pilot2(runner, ScriptOp(), tmp)
        n_eps = len(list((tmp / "episodes").rglob("*.json")))
        print(json.dumps({"episodes": n_eps, "wall_s": round(time.time() - t0, 1),
                          "proposals": {k: len(v["proposals"]) for k, v in res["B"].items()}}))
        (OUT / "dry_run.json").write_text(json.dumps({"pilot_episodes": n_eps, "proposals":
                                                      {k: len(v["proposals"]) for k, v in res["B"].items()}}, indent=1))
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
        return
    ok, why = registered()
    if not ok:
        raise SystemExit(f"not registered: {why}")
    if a.cap <= 0:
        raise SystemExit("give --cap")
    import fcntl
    lockf = open(OUT / "runner_pilot.lock", "w")
    fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    proc = f"pilot4-pilot-{os.getpid()}"
    guard = Guard4("pilot4", "pilot", a.cap)
    team = R.CompactClient(CACHE_DIR / "pilot.sqlite", max_concurrency=96, timeout_s=180, max_retries=30,
                           cache_dir=str(ROOT / ".cache/llm"))
    from natureswarm.llm import LLMClient
    opc = LLMClient(max_concurrency=4, timeout_s=600, max_retries=30, cache_dir=str(ROOT / ".cache/llm"))
    runner = Runner4(team, guard, a.parallel, proc)
    op = R3.Operator3(opc, guard, proc, out=OUT, concurrency=4, ledger=LEDGER)
    stop = threading.Event()

    def progress():
        while not stop.wait(60.0):
            st, so = team.stats.snapshot()["total"], opc.stats.snapshot()["total"]
            R.ledger_write({"row": "progress", "phase": "pilot4", "lane": "pilot", "proc": proc,
                            "team_api_usd": round(float(st.get("api_cost_usd", 0.0)), 6),
                            "ops_api_usd": round(float(so.get("api_cost_usd", 0.0)), 6), "episodes_run": runner.ran}, LEDGER)
    threading.Thread(target=progress, daemon=True).start()
    {"pilot": pilot, "pilot2": pilot2, "pilot3": pilot3}[a.cmd](runner, op, OUT)
    runner.pool.shutdown(wait=True)
    stop.set()
    st, so = team.stats.snapshot()["total"], opc.stats.snapshot()["total"]
    R.ledger_write({"row": "process", "phase": "pilot4", "lane": "pilot", "proc": proc, "episodes_run": runner.ran,
                    "team_api_usd": round(float(st.get("api_cost_usd", 0.0)), 6),
                    "ops_api_usd": round(float(so.get("api_cost_usd", 0.0)), 6)}, LEDGER)
    print(f"[{proc}] done; spend ${guard.total():.3f}", flush=True)


if __name__ == "__main__":
    main()
