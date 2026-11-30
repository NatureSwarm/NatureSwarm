#!/usr/bin/env python3
"""Development round 13 for NatureSwarm in PandemicEnv (Houston region, development seeds; not a registered test;
written before the runs, 24 November 2026). Every variant tried is listed in PROXY or MODEL_VARIANTS and reported.

Question (gap analysis in experiments/pandemic/dev13_gap.md): can general alerts sent by absolute case load, with a
threshold paced by the shared budget ledger, close the gap in all infections to the state coordinator without losing
the variant? Step 1 tests the alert mechanisms with a rules proxy (pandemicenv/designs_v4.py SwarmRules: no model,
team moves by the detection program's greedy rule); step 2 runs the chosen mechanism with the county models.

  python3 scripts/pandemic_dev13_run.py proxy [--sizes 16,64,256]
  python3 scripts/pandemic_dev13_run.py run [--workers 6]          # step 2, the county models
  python3 scripts/pandemic_dev13_run.py summary > experiments/pandemic/dev13_summary.md
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import pandemic_run as R  # noqa: E402
from natureswarm.pandemicenv import designs as G  # noqa: E402
from natureswarm.pandemicenv import designs_v4 as G4  # noqa: E402
from natureswarm.pandemicenv import task as T  # noqa: E402
from natureswarm.pandemicenv.model import Params  # noqa: E402

STAGE = "dev13"
SEEDS = [100, 101, 102, 103, 104, 105]
# step 1: the rules proxy. p-* = variant alerts only (the proxy of the second version); the rest add general alerts
PROXY = {
    "p-base": dict(),
    "p-load-r05": dict(load=True, reserve=0.5),
    "p-load-r075": dict(load=True, reserve=0.75),
    "p-load-r1": dict(load=True, reserve=1.0),
    "p-load-r05-nopace": dict(load=True, reserve=0.5, pace=False),
    # second batch, after the first (written before it ran): the reserve, the spread of thresholds, the pacing step,
    # and wider calls for the variant (recruit 3 or 4 of the six partners)
    "p-load-r025": dict(load=True, reserve=0.25),
    "p-load-r0": dict(load=True, reserve=0.0),
    "p-load-r05-s0": dict(load=True, reserve=0.5, spread=0.0),
    "p-load-r05-step07": dict(load=True, reserve=0.5, step=0.7),
    "p-load-r05-step095": dict(load=True, reserve=0.5, step=0.95),
    "p-rec4": dict(recruit=4),
    "p-load-r05-rec4": dict(load=True, reserve=0.5, recruit=4),
}
RULES = ["none", "detect", "oracle"]
MODEL = "gemini-3.1-flash-lite"
# step 2, chosen after step 1 (the first setting tried, p-load-r05, was kept: no later setting was better at every size).
# swarm4 = the second version with general alerts by load; swarm2 and the coordinator are the references (64 and 256
# counties: the round-12 episodes on the same seeds and task, experiments/pandemic/dev12; 16 counties: run here)
MODEL_VARIANTS = {"swarm4": dict(load=True, reserve=0.5), "swarm2": dict(), "coordinator": None}
MODEL_SEEDS = [100, 101, 102]
DEV12 = {"swarm2": "swarm2-auto-hop", "coordinator": "coordinator"}


def episode(n, d, s, kw=None, model="rule", client=None):
    p = R.path(STAGE, model, "houston", n, d, s)
    if p.exists():
        return json.loads(p.read_text())
    st = R.STAGES["dev6"]
    reg = R.region("houston", n)
    cal = R.calibration("houston", st.get("cal_n", n))
    task = T.OutbreakTask(reg, seed=s, beta0=cal["beta0"], rep=R.reporting(), params=Params(**st["params"]),
                          beta1=cal.get("beta1"), schedule=cal.get("schedule"), **st["task"])
    calls = None
    if d in G.RULES_MAIN:
        des = G.make(d)
    elif model == "rule":
        des = G4.SwarmRules(None, **(kw or {}))
    else:
        from natureswarm.surgeenv.designs import Calls
        calls = Calls(client, model, s)
        des = G.Coordinator(calls) if d == "coordinator" else G4.Swarm4(calls, **(kw or {}))
    frames = []
    res = task.run(des, log=lambda tk, t: frames.append(R._frame(tk, t)))
    rec = {"study": "pandemic", "stage": STAGE, "world": "houston", "n": n, "design": d, "model": model, "seed": s,
           "options": kw or {}, "task_options": st["task"], "result": res, "frames": frames,
           "pop": np.asarray(reg.pop).tolist(), "partners": np.asarray(reg.partners).tolist(),
           "general_log": getattr(des, "general_log", [])}
    if calls is not None:
        rec["llm"] = calls.stats()
        rec["calls"] = calls.rows
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, default=str))
    return rec


def proxy(sizes):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(n, d, s, None) for n in sizes for d in RULES for s in SEEDS]
    jobs += [(n, d, s, kw) for n in sizes for d, kw in PROXY.items() for s in SEEDS]
    with ProcessPoolExecutor(8) as ex:
        list(ex.map(_one, jobs))


def _one(j):
    n, d, s, kw = j
    episode(n, d, s, kw)


def model_jobs(sizes):
    out = []
    for n in sizes:
        for d in MODEL_VARIANTS:
            if d in DEV12 and n in (64, 256):
                continue
            out += [(n, d, s) for s in MODEL_SEEDS if not R.path(STAGE, MODEL, "houston", n, d, s).exists()]
    return out


def run(sizes, workers, cap=25.0):
    from concurrent.futures import ThreadPoolExecutor
    from natureswarm.llm import LLMClient
    client = LLMClient(max_concurrency=96, max_retries=20)
    jobs = model_jobs(sizes)
    print(len(jobs), "model episodes", flush=True)
    spent = [0.0]

    def one(j):
        n, d, s = j
        if spent[0] >= cap:
            print("cap reached, skipped", j, flush=True)
            return
        try:
            rec = episode(n, d, s, MODEL_VARIANTS[d], MODEL, client)
            spent[0] += rec["llm"]["api_cost_usd"]
            r = rec["result"]
            print(j, f"variant {r['variant_infections']:,.0f} all {r['all_infections']:,.0f} "
                     f"US${rec['llm']['api_cost_usd']:.3f} (total {spent[0]:.2f})", flush=True)
        except Exception as e:  # noqa: BLE001
            print("FAILED", j, repr(e)[:300], flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, sorted(jobs)))


def _path(n, d, model, s):
    p = R.path(STAGE, model, "houston", n, d, s)
    if not p.exists() and model != "rule" and d in DEV12:
        p = R.path("dev12", model, "houston", n, DEV12[d], s)
    return p


def stats(n, d, model, seeds):
    out = []
    for s in seeds:
        p = _path(n, d, model, s)
        b = R.path(STAGE, "rule", "houston", n, "none", s)
        if not (p.exists() and b.exists()):
            continue
        E, B = json.loads(p.read_text()), json.loads(b.read_text())["result"]
        r = E["result"]
        pop = np.asarray(E["pop"], float)
        cov = tot = 0.0
        for fr in E["frames"]:
            a = np.zeros(len(pop), bool)
            a[list(fr["alerts"])] = True
            ai = np.asarray(fr["all_inf"], float)
            cov += ai[a].sum()
            tot += ai.sum()
        out.append([100 * (1 - r["variant_infections"] / B["variant_infections"]),
                    100 * (1 - r["all_infections"] / B["all_infections"]),
                    100 * r["alert_days_used"] / r["alert_budget"], 100 * cov / max(tot, 1),
                    (E.get("llm") or {}).get("api_cost_usd", 0.0)])
    return np.asarray(out) if out else None


def summary(sizes):
    print("# PandemicEnv development round 13 (Houston, development seeds; not a registered test)\n")
    print("Reduction against no action on the same seed (%), mean over seeds; budget used; share of all infections that "
          "occurred in counties under an alert (coverage).\n")
    print("| counties | design | seeds | variant | all infections | budget used | coverage | US$ |")
    print("|---|---|---|---|---|---|---|---|")
    for n in sizes:
        rows = [(d, "rule") for d in ("detect", "oracle")] + [(d, "rule") for d in PROXY] \
            + [(d, MODEL) for d in MODEL_VARIANTS]
        for d, m in rows:
            x = stats(n, d, m, SEEDS)
            if x is None:
                continue
            mu = x.mean(0)
            print(f"| {n} | {d} | {len(x)} | {mu[0]:+.1f} | {mu[1]:+.1f} | {mu[2]:.0f}% | {mu[3]:.0f}% | {x[:, 4].sum():.2f} |")
    print("\n## Step 2: the county models (Gemini 3.1 Flash-Lite), seeds 100 to 102, with the rules on the same seeds\n")
    print("| counties | design | variant | all infections | budget used | coverage | US$ |")
    print("|---|---|---|---|---|---|---|")
    total = 0.0
    for n in sizes:
        rows = [(d, "rule") for d in ("detect", "oracle", "p-base", "p-load-r05")] + [(d, MODEL) for d in MODEL_VARIANTS]
        for d, m in rows:
            x = stats(n, d, m, MODEL_SEEDS)
            if x is None or len(x) < len(MODEL_SEEDS):
                continue
            mu = x.mean(0)
            usd = x[:, 4].sum()
            total += usd if not (d in DEV12 and n in (64, 256)) else 0.0
            name = d + (" (round 12 episodes)" if d in DEV12 and n in (64, 256) else "")
            print(f"| {n} | {name} | {mu[0]:+.1f} | {mu[1]:+.1f} | {mu[2]:.0f}% | {mu[3]:.0f}% | {usd:.2f} |")
    print(f"\nAPI spend of this round US${total:.2f}.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["proxy", "run", "summary"])
    ap.add_argument("--sizes", default="16,64,256")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    sizes = [int(x) for x in a.sizes.split(",")]
    if a.cmd == "proxy":
        proxy(sizes)
    elif a.cmd == "run":
        run(sizes, a.workers)
    elif a.cmd == "summary":
        summary(sizes)
