#!/usr/bin/env python3
"""Round 34: control experiments for NatureSwarm in PandemicEnv on the P6 seeds (registrations/plan_r34_pandemic_controls.md,
written before the episodes). Episodes in experiments/pandemic/r34/<model>/dallas-<n>/<design>/s<seed>.json, the same
layout as P6.

  python3 scripts/pandemic_r34_run.py rules [--procs 3]
  python3 scripts/pandemic_r34_run.py run [--workers 8] [--cap 30]

Part C of registrations/plan_r34_rescue_and_seeds.md (three more seeds, 403 to 405, at 16 to 256 counties; the same
layout; NatureSwarm and the state coordinator through scripts/pandemic_run.py episode() with P6's settings):

  python3 scripts/pandemic_r34_run.py rules-c [--procs 3]
  python3 scripts/pandemic_r34_run.py run-c [--workers 8] [--cap 35]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import pandemic_run as R  # noqa: E402
from natureswarm.pandemicenv import designs as G  # noqa: E402
from natureswarm.pandemicenv import designs_v4 as G4  # noqa: E402
from natureswarm.pandemicenv import task as T  # noqa: E402
from natureswarm.pandemicenv.model import Params  # noqa: E402

OUT = ROOT / "experiments/pandemic/r34"
SIZES = [16, 32, 64, 256, 1024]
SEEDS = [400, 401, 402]
MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
SIZES_C = [16, 32, 64, 256]
SEEDS_C = [403, 404, 405]
G.LLM["swarm4"] = G4.Swarm4
R.STAGES["r34"] = dict(R.STAGES["p5"], seeds=SEEDS_C, rule_seeds=SEEDS_C, designs=["swarm4", "coordinator"],
                       alias={"swarm4": ("swarm4", dict(load=True, reserve=0.5))})     # P6's stage on new seeds
RULE_ARMS = {"detect-load": lambda: G4.DetectLoad(), "swarm-rules": lambda: G4.SwarmRules(None, load=True, reserve=0.5)}


def path(model, n, d, s):
    return OUT / model / f"dallas-{n}" / d / f"s{s}.json"


def episode(model, n, d, s, client=None):
    p = path(model, n, d, s)
    if p.exists():
        return json.loads(p.read_text())
    st = R.STAGES["p5"]
    reg = R.region("dallas", n)
    cal = R.calibration("dallas", st.get("cal_n", n))
    task = T.OutbreakTask(reg, seed=s, beta0=cal["beta0"], rep=R.reporting(), params=Params(**st["params"]),
                          beta1=cal.get("beta1"), schedule=cal.get("schedule"), **st["task"])
    calls = None
    if model == "rule":
        des = RULE_ARMS[d]()
    else:
        from natureswarm.surgeenv.designs import Calls
        calls = Calls(client, model, s)
        des = G4.CoordinatorLoad(calls)
    frames = []
    res = task.run(des, log=lambda tk, t: frames.append(R._frame(tk, t)))
    rec = {"study": "pandemic", "stage": "r34", "world": "dallas", "n": n, "design": d, "model": model, "seed": s,
           "task_options": st["task"], "result": res, "frames": frames, "pop": [float(x) for x in reg.pop],
           "general_log": getattr(des, "general_log", [])}
    if calls is not None:
        rec["llm"] = calls.stats()
        rec["calls"] = calls.rows
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(p)
    return rec


def _rule(j):
    n, d, s = j
    r = episode("rule", n, d, s)["result"]
    print("rule", n, d, s, f"variant {r['variant_infections']:,.0f} all {r['all_infections']:,.0f}", flush=True)


def rules(procs):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(n, d, s) for n in sorted(SIZES, reverse=True) for d in RULE_ARMS for s in SEEDS]
    with ProcessPoolExecutor(procs) as ex:
        list(ex.map(_rule, jobs))


def run(workers, cap):
    from natureswarm.llm import LLMClient
    client = LLMClient(max_concurrency=96, max_retries=20)
    jobs = [(m, n, "coordinator-load", s) for n in SIZES for m in MODELS for s in SEEDS
            if not path(m, n, "coordinator-load", s).exists()]
    print(len(jobs), "model episodes", flush=True)
    spent = [0.0]

    def one(j):
        if spent[0] >= cap:
            print("cap reached, skipped", j, flush=True)
            return
        try:
            rec = episode(*j, client=client)
        except Exception as e:  # noqa: BLE001
            print("FAILED", j, repr(e)[:300], flush=True)
            return
        spent[0] += rec["llm"]["api_cost_usd"]
        r = rec["result"]
        print(j, f"variant {r['variant_infections']:,.0f} all {r['all_infections']:,.0f} "
                 f"US${rec['llm']['api_cost_usd']:.3f} (total {spent[0]:.2f})", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))


def _rule_c(j):
    n, d, s = j
    r = (R.episode("r34", "rule", "dallas", n, d, s) if d in ("none", "detect") else episode("rule", n, d, s))["result"]
    print("rule", n, d, s, f"variant {r['variant_infections']:,.0f} all {r['all_infections']:,.0f}", flush=True)


def rules_c(procs):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(n, d, s) for n in sorted(SIZES_C, reverse=True) for d in ["none", "detect"] + list(RULE_ARMS)
            for s in SEEDS_C]
    with ProcessPoolExecutor(procs) as ex:
        list(ex.map(_rule_c, jobs))


def run_c(workers, cap):
    from natureswarm.llm import LLMClient
    client = LLMClient(max_concurrency=96, max_retries=20)
    jobs = [(m, n, d, s) for n in SIZES_C for d in ("coordinator", "swarm4") for m in MODELS for s in SEEDS_C
            if not path(m, n, d, s).exists()]
    print(len(jobs), "model episodes", flush=True)
    spent = [0.0]

    def one(j):
        m, n, d, s = j
        if spent[0] >= cap:
            print("cap reached, skipped", j, flush=True)
            return
        try:
            rec = R.episode("r34", m, "dallas", n, d, s, client=client)
        except Exception as e:  # noqa: BLE001
            print("FAILED", j, repr(e)[:300], flush=True)
            return
        spent[0] += rec["llm"]["api_cost_usd"]
        r = rec["result"]
        print(j, f"variant {r['variant_infections']:,.0f} all {r['all_infections']:,.0f} "
                 f"US${rec['llm']['api_cost_usd']:.3f} (total {spent[0]:.2f})", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rules", "run", "rules-c", "run-c"])
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cap", type=float, default=30.0)
    a = ap.parse_args()
    {"rules": lambda: rules(a.procs), "run": lambda: run(a.workers, a.cap), "rules-c": lambda: rules_c(a.procs),
     "run-c": lambda: run_c(a.workers, a.cap)}[a.cmd]()
