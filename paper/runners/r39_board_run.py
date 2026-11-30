#!/usr/bin/env python3
"""Round 39: the message board without a central organizer (registrations/plan_r39_message_board.md, written before
the test episodes). Every agent posts on one board and reads every post of the last 10 time steps (RescueEnv,
rescueenv/mission.py board_post and board_text) or of yesterday (PandemicEnv, pandemicenv/designs_board.py).

  python3 scripts/r39_board_run.py pilot                     # development seeds only (excluded from every analysis)
  python3 scripts/r39_board_run.py run --part scale|large|disrupt|capped|pandemic [--parallel 8] [--cap 300]
  python3 scripts/r39_board_run.py status

Parts (the worlds and seeds of the comparisons already in the paper):
  scale     RescueEnv district worlds (simple, complex), 8 to 128 drones, seeds 0 to 2, Gemini 2.5 and 3.1 Flash-Lite
            (as the scale study, experiments/nc/span, and the default NatureSwarm, experiments/nc/r34_conf10 and
            frontier_span)
  large     256, 512 and 1,024 drones, Gemini 2.5 Flash-Lite, the episodes of experiments/nc/frontier_span (complex
            seeds 0 to 2 at each size; simple seeds 0 to 2 at 256 and 512, seed 0 at 1,024)
  disrupt   8-drone missions of E1 Part A (rescue-clustered, rescue-basefail, rescue-blackout, rescue-misinfo), seeds
            710 to 717, both models (experiments/nc/e1_onehop/A)
  capped    board-recent30 (the 30 newest posts) at 128, 256 and 1,024 drones, Gemini 2.5 Flash-Lite, the episodes of
            `large` and the complex world at 128 (secondary)
  pandemic  PandemicEnv Dallas, 16 to 1,024 counties, seeds 400 to 402, both models (P6's stage settings)
Ledger: experiments/nc/r39_board/spend.jsonl (one row per episode).
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

OUT = ROOT / "experiments/nc/r39_board"
LEDGER = OUT / "spend.jsonl"
G25, G31 = "gemini-2.5-flash-lite", "gemini-3.1-flash-lite"
MODELS = [G25, G31]
SIZES = [8, 16, 32, 64, 128]
MISSIONS = ["rescue-clustered", "rescue-basefail", "rescue-blackout", "rescue-misinfo"]


def jobs(part):
    if part == "scale":
        return [("span", (w, n), "board", m, s) for n in SIZES for w in ("simple", "complex") for m in MODELS
                for s in (0, 1, 2)]
    if part == "large":
        out = [("span", ("complex", n), "board", G25, s) for n in (256, 512, 1024) for s in (0, 1, 2)]
        return out + [("span", ("simple", n), "board", G25, s) for n in (256, 512) for s in (0, 1, 2)] \
            + [("span", ("simple", 1024), "board", G25, 0)]
    if part == "capped":
        out = [("span", ("complex", n), "board-recent30", G25, s) for n in (128, 256, 1024) for s in (0, 1, 2)]
        return out + [("span", ("simple", 256), "board-recent30", G25, s) for s in (0, 1, 2)] \
            + [("span", ("simple", 1024), "board-recent30", G25, 0)]
    if part == "disrupt":
        return [("std", m_, "board", m, s) for m_ in MISSIONS for m in MODELS for s in range(710, 718)]
    if part == "pandemic":
        return [("pandemic", ("dallas", n), "board-all", m, s) for n in (16, 32, 64, 256, 1024) for m in MODELS
                for s in (400, 401, 402)]
    if part == "pandemic1024":       # amendment A2: the author chose 1,024 counties with Gemini 2.5 Flash-Lite, 3 seeds
        return [("pandemic", ("dallas", 1024), "board-all", G25, s) for s in (400, 401, 402)]
    raise ValueError(part)


def path(job, root=OUT):
    kind, cond, d, m, s = job
    if kind == "span":
        return root / "rescue" / m / f"{cond[0]}-{cond[1]}" / d / f"s{s}.json"
    if kind == "std":
        return root / "disrupt" / m / cond / d / f"s{s}.json"
    return root / "pandemic" / m / f"{cond[0]}-{cond[1]}" / d / f"s{s}.json"


def rescue_episode(job, client, root=OUT):
    import nc_span_run as SR
    from natureswarm.rescueenv import frontier_span  # noqa: F401  (adds the 32- to 128-district layouts, as in frontier_span)
    from natureswarm.rescueenv import span as RS
    from natureswarm.rescueenv.missions import make as std_make
    from natureswarm.rescueenv.orgs import ORGS
    kind, cond, d, m, s = job
    p = path(job, root)
    if p.exists():
        return json.loads(p.read_text())
    st = SR.engine_settings("rescue", m)
    eng = SR.SpanEngine(client, m, temperature=0.7, base_seed=s, **st)
    t0 = time.time()
    mission = RS.make(cond[0], cond[1], d, eng, s) if kind == "span" else std_make(cond, ORGS[d], eng, s)
    res = mission.run()
    rec = {"env": "rescue", "kind": kind, "cond": cond, "design": d, "model": m, "seed": s, "result": res,
           "llm": eng.stats(), "engine": st, "calls": eng.rec.rows,
           "api": {"cost_usd": round(eng.rec.api_cost, 6), "calls": eng.rec.api_calls, "cached": eng.rec.cached},
           "samples": eng.samples[:40], "wall_s": round(time.time() - t0, 1)}
    _write(p, rec)
    return rec


def pandemic_episode(job, client, root=OUT):
    import pandemic_run as R
    from natureswarm.pandemicenv import designs as G
    from natureswarm.pandemicenv import designs_board as GB
    G.LLM["board-all"] = GB.GlobalBoard
    R.STAGES.setdefault("r39", dict(R.STAGES["p5"], designs=["board-all"]))
    kind, (w, n), d, m, s = job
    p = path(job, root)
    if p.exists():
        return json.loads(p.read_text())
    rec = R.episode("r39", m, w, n, d, s, client)          # written by pandemic_run under experiments/pandemic/r39
    rec = {k: v for k, v in rec.items() if k not in ("frames",)} | {"frames_path": str(R.path("r39", m, w, n, d, s))}
    rec["api"] = {"cost_usd": (rec.get("llm") or {}).get("api_cost_usd", 0.0)}
    _write(p, rec)
    return rec


def _write(p, rec):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(p)


def episode(job, client, root=OUT):
    return (pandemic_episode if job[0] == "pandemic" else rescue_episode)(job, client, root)


def spent():
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(x)["usd"] for x in LEDGER.read_text().splitlines() if x.strip())


def run(part, parallel, cap, max_n=10 ** 6):
    from natureswarm.llm import LLMClient
    client = LLMClient(max_concurrency=160, timeout_s=240, max_retries=30)
    todo = [j for j in jobs(part) if not path(j).exists()
            and (j[1][1] if isinstance(j[1], tuple) else 8) <= max_n]      # --max-n: largest team or region to run
    todo.sort(key=lambda j: (j[1][1] if isinstance(j[1], tuple) else 8))
    print(len(todo), "episodes to run; spent so far US$%.2f" % spent(), flush=True)
    lock = threading.Lock()
    total = [spent()]

    def one(j):
        with lock:
            if total[0] >= cap:
                print("cap reached, skipped", j, flush=True)
                return
        try:
            rec = episode(j, client)
        except Exception as e:  # noqa: BLE001
            print("FAILED", j, repr(e)[:300], flush=True)
            return
        usd = float(rec["api"]["cost_usd"])
        with lock:
            total[0] += usd
            with open(LEDGER, "a") as fh:
                fh.write(json.dumps({"job": list(map(str, j)), "usd": usd, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
        r = rec["result"]
        score = (f"rescued {r['rescued']}/{r['victims']}" if "rescued" in r
                 else f"variant {r.get('variant_infections', 0):,.0f}")
        print(j, score, f"US${usd:.3f} (total {total[0]:.2f})", flush=True)
    with ThreadPoolExecutor(parallel) as ex:
        list(ex.map(one, todo))


def pilot():
    from natureswarm.llm import LLMClient
    client = LLMClient(max_concurrency=64, timeout_s=240, max_retries=20)
    root = OUT / "pilot"
    for j in [("span", ("complex", 32), "board", G25, 50), ("std", "rescue-misinfo", "board", G25, 50),
              ("pandemic", ("houston", 32), "board-all", G25, 9)]:
        rec = episode(j, client, root)
        r = rec["result"]
        print(j, {k: r[k] for k in ("score", "rescued", "victims") if k in r} or r.get("variant_infections"),
              "US$", rec["api"]["cost_usd"], flush=True)


def status():
    for part in ("scale", "large", "disrupt", "capped", "pandemic"):
        js = jobs(part)
        print(part, sum(path(j).exists() for j in js), "/", len(js))
    print("spent US$%.2f" % spent())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "run", "status"])
    ap.add_argument("--part", default="scale")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--cap", type=float, default=300.0)
    ap.add_argument("--max-n", type=int, default=10 ** 6)
    a = ap.parse_args()
    {"pilot": pilot, "status": status}.get(a.cmd, lambda: run(a.part, a.parallel, a.cap, a.max_n))()


if __name__ == "__main__":
    main()
