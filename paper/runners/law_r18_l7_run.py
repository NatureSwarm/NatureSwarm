#!/usr/bin/env python3
"""L-7: the registered test of the span-of-control law on four models never run as RescueEnv coordinators
(experiments/law_r18/REGISTRATION_L7.md; author's approval of 21 November 2026, round 18).

The episodes run through the scale study's own code path, imported and not edited: scripts/nc_span_run.py episode()
(SpanEngine, engine_settings, rescueenv/span.py), with SR.OUT pointed at experiments/law_r18/l7/span in main() only.
Claims, the per-episode ledger rows and the spend cap reuse scripts/nc_span_theory2_run.py (claim, run_episodes), with
its ledger, output directory and prices pointed at this study at run time; neither module is edited.

Stages, each refused until the previous gate holds:
  smoke      the registration committed and on the remote; one 8-drone and one 32-drone coordinator episode per model
             (simple world, seed 99, never analysed); a model fails if, in either episode, more than half of its order
             lines are unusable or a call errored after retries; failing models are replaced in the registered order
  calibrate  8, 16 and 32 drones, coordinator and response-threshold drones, both worlds, seeds 0-2
  predict    from the calibration episodes only; writes experiments/law_r18/l7/predictions_L7.json (never overwritten)
             and refuses if any 64- or 128-drone episode of a test model exists
  test       refused until predictions_L7.json is committed, unchanged and on the remote; 64 and 128 drones
  evaluate   the registered hypotheses H1-H4 and the secondary quantities

  python3 scripts/law_r18_l7_run.py smoke|calibrate|predict [--write]|test|evaluate|status [--models a,b]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import natureswarm.llm as LLM  # noqa: E402
import nc_span_run as SR  # noqa: E402
import nc_span_theory_run as T  # noqa: E402
import nc_span_theory2_run as T2  # noqa: E402

OUT = ROOT / "experiments/law_r18/l7"
SPAN_OUT = OUT / "span"
LEDGER = OUT / "spend.jsonl"
CALL_LOG = OUT / "calls.jsonl"
PREDICTIONS = OUT / "predictions_L7.json"
REGISTRATION = ROOT / "experiments/law_r18/REGISTRATION_L7.md"
B1 = ROOT / "experiments/law_r18/b1_results.json"

MODELS = ["gemma-4-26b-a4b-it", "gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-carbon"]
REPLACEMENTS = ["gemma-4-31b-it", "gemini-3.7-flash", "gemini-4-hydrogen"]
LABEL = {"gemma-4-26b-a4b-it": "Gemma 4 26B A4B", "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
         "gemini-3.8-flash": "Gemini 3.8 Flash", "gemini-4-carbon": "Gemini 4 Carbon", "gemma-4-31b-it": "Gemma 4 31B",
         "gemini-3.7-flash": "Gemini 3.7 Flash", "gemini-4-hydrogen": "Gemini 4 Hydrogen"}
# US$ per 1M input / output tokens (reasoning billed as output), for the spend cap. marsi/llm.py lists Gemini 3.5
# Flash-Lite and 3.8 Flash; the Gemma prices are OpenRouter's (marsi/llm.py), the others are assumptions (Argon's).
PRICES = {"gemma-4-26b-a4b-it": (0.026, 0.077), "gemma-4-31b-it": (0.10, 0.30), "gemini-3.5-flash-lite": (0.30, 2.50),
          "gemini-3.8-flash": (0.75, 3.75), "gemini-3.7-flash": (0.75, 3.75), "gemini-4-carbon": (2.0, 10.0),
          "gemini-4-hydrogen": (2.0, 10.0)}
COORD, THR = "hierarchy", "threshold2-v2"
DESIGNS = (COORD, THR)
WORLDS, SEEDS = ("simple", "complex"), (0, 1, 2)
CAL, TEST = (8, 16, 32), (64, 128)
SMOKE_SEED, SMOKE_SIZES = 99, (8, 32)
KAPPA = 0.6918937663716095            # frozen at registration: b1_results.json within_model.kappa_far (sign: loss)
CAP = 340.0   # Amendment 5 (22 November 2026): raised from 300 by the author to complete Gemini 4 Hydrogen's test
RESERVE = {8: 0.3, 16: 0.6, 32: 1.2, 64: 2.5, 128: 5.0}


def setup():
    """point the reused modules at this study (run time only)"""
    LLM.PRICES_PER_M.update(PRICES)                    # the client's cost_usd then carries these list prices
    SR.OUT = SPAN_OUT
    T2.SPAN_OUT = SPAN_OUT
    T2.LEDGER = LEDGER
    T2.RESERVE = RESERVE
    T2.price = lambda m: PRICES[m]
    T2.label = lambda m: LABEL.get(m, m)


def jobs(models, sizes, designs=DESIGNS, worlds=WORLDS, seeds=SEEDS):
    return [("rescue", w, n, d, m, s) for m in models for d in designs for w in worlds for n in sizes for s in seeds]


def registered(path: Path) -> tuple:
    rel = str(path.relative_to(ROOT))
    if not path.exists():
        return False, f"{rel} does not exist"
    if not T.git("ls-files", rel):
        return False, f"{rel} is not committed"
    if T.git("diff", "HEAD", "--", rel):
        return False, f"{rel} differs from the committed version"
    first = T.git("log", "--diff-filter=A", "--format=%H", "--", rel).splitlines()
    last = T.git("log", "-1", "--format=%H", "--", rel)
    if not first or not T.git("branch", "-r", "--contains", last):
        return False, f"the commit of {rel} is not on the remote"
    return True, last


def run(js, client, proc, parallel):
    missing = js
    for k in range(T2.ATTEMPTS):
        todo = [j for j in js if not SR.done(j)]
        if not todo:
            return []
        print(f"[{proc}] attempt {k + 1}: {len(todo)} episodes; ledger ${T2.ledger_total():.2f}", flush=True)
        st = T2.run_episodes(todo, client, proc, parallel, cap=CAP)
        missing = [j for j in js if not SR.done(j)]
        if st["failed"] == 0 and st["skipped"] == 0:
            break
    return missing


# ----------------------------------------------------------------------------- reading episodes
def load(job):
    p = SR.path(job)
    return json.loads(p.read_text()) if p.exists() else None


def order_shares(rec):
    """unusable share of order lines, and the share of site and search orders into another district (scripts/nc_span.py
    far_ord)"""
    sp = rec["result"]["span"]
    calls = sp.get("calls", [])
    ordered = sum(c[2] for c in calls if c[2] > 0)
    missing = sum(c[5] for c in calls if c[2] > 0)
    go = [a for a in sp.get("assign", []) if len(a) > 8 and a[3] in ("site", "search")]
    far = float(np.mean([a[8] != a[7] for a in go])) if go else 0.0
    return (missing / ordered if ordered else 1.0), far


def cell_means(model, design, sizes, what):
    """{N: mean over world types of the mean over seeds}; what: 'score' or 'far'; a size counts when every episode
    exists"""
    out = {}
    for n in sizes:
        per = []
        for w in WORLDS:
            v = []
            for s in SEEDS:
                r = load(("rescue", w, n, design, model, s))
                if r is None:
                    break
                v.append(float(r["result"]["score"]) if what == "score" else order_shares(r)[1])
            if len(v) != len(SEEDS):
                per = None
                break
            per.append(float(np.mean(v)))
        if per:
            out[n] = float(np.mean(per))
    return out


def x8(n):
    return math.log2(n / 8.0)


def slope(points):
    ns = sorted(points)
    b1, b0 = np.polyfit([x8(n) for n in ns], [points[n] for n in ns], 1)
    return float(b0), float(b1)


# ----------------------------------------------------------------------------- predictions
def taus():
    """per test size, the root mean square of the stored seven models' prediction errors (form A: fitted on 8-32;
    form B: kappa from the other models, leave one model out), from experiments/law_r18/b1_results.json"""
    b1 = json.loads(B1.read_text())
    out = {"A": {}, "B": {}}
    lomo = {r["model"]: r for r in b1["lomo"]}
    for n in TEST:
        ea, eb = [], []
        for m, r in lomo.items():
            S = {int(k): v for k, v in b1["models"][m]["S_c"].items()}
            if n not in S:
                continue
            ea.append(b1["models"][m]["err"][str(n)])
            beta = r["beta_pred"]
            s8 = np.mean([S[k] + beta * x8(k) for k in CAL if k in S])
            eb.append(S[n] - (s8 - beta * x8(n)))
        out["A"][n] = float(np.sqrt(np.mean(np.square(ea))))
        out["B"][n] = float(np.sqrt(np.mean(np.square(eb))))
    return out


def nstar(s8, beta, t):
    lead = s8 - t
    if lead <= 0:
        return {"value": 8.0, "kind": "below 8"}
    if beta <= 0:
        return {"value": None, "kind": "never"}
    return {"value": 8.0 * 2 ** (lead / beta), "kind": "in"}


def predictions(models):
    tau = taus()
    out = {"kappa": KAPPA, "tau": tau, "models": {}, "calibration_sizes": list(CAL), "test_sizes": list(TEST)}
    for m in models:
        S = cell_means(m, COORD, CAL, "score")
        F = cell_means(m, COORD, CAL, "far")
        R = cell_means(m, THR, CAL, "score")
        if len(S) < 3 or len(F) < 3 or len(R) < 3:
            out["models"][m] = {"missing": True}
            continue
        a0, a1 = slope(S)
        _, g = slope(F)
        betaA, s8A = -a1, a0
        betaB = KAPPA * g
        s8B = float(np.mean([S[n] + betaB * x8(n) for n in CAL]))
        t = float(np.mean(list(R.values())))
        row = {"S": S, "far": F, "T_cal": R, "T": t, "g": g, "A": {"S8": s8A, "beta": betaA, "nstar": nstar(s8A, betaA, t)},
               "B": {"S8": s8B, "beta": betaB, "nstar": nstar(s8B, betaB, t)}, "persistence": S[32], "pred": {}}
        for n in TEST:
            pa, pb = s8A - betaA * x8(n), s8B - betaB * x8(n)
            row["pred"][n] = {"A": pa, "A_pi": [pa - T.Z95 * tau["A"][n], pa + T.Z95 * tau["A"][n]],
                              "B": pb, "B_pi": [pb - T.Z95 * tau["B"][n], pb + T.Z95 * tau["B"][n]],
                              "B_behind_threshold": bool(pb < t)}
        out["models"][m] = row
    return out


# ----------------------------------------------------------------------------- evaluation
def evaluate(pred):
    ev = {"models": {}, "missing": []}
    eA, eB, eP = [], [], []
    beta_ok, sign_ok, n_models = 0, 0, 0
    for m, p in pred["models"].items():
        if p.get("missing"):
            ev["missing"].append(m)
            continue
        S = cell_means(m, COORD, CAL + TEST, "score")
        F = cell_means(m, COORD, CAL + TEST, "far")
        R = cell_means(m, THR, CAL + TEST, "score")
        if not all(n in S for n in TEST) or 128 not in R:
            ev["missing"].append(m)
            continue
        n_models += 1
        row = {"S": S, "far": F, "T": R, "err": {}}
        for n in TEST:
            pr = p["pred"][str(n)] if str(n) in p["pred"] else p["pred"][n]
            row["err"][n] = {"A": S[n] - pr["A"], "B": S[n] - pr["B"], "persistence": S[n] - p["persistence"],
                             "inside_A": pr["A_pi"][0] <= S[n] <= pr["A_pi"][1],
                             "inside_B": pr["B_pi"][0] <= S[n] <= pr["B_pi"][1]}
            eA.append(abs(S[n] - pr["A"]))
            eB.append(abs(S[n] - pr["B"]))
            eP.append(abs(S[n] - p["persistence"]))
        _, b = slope(S)
        row["beta_obs"] = -b
        row["beta_B_minus_obs"] = p["B"]["beta"] - (-b)
        beta_ok += abs(row["beta_B_minus_obs"]) <= 0.03
        pr128 = p["pred"]["128"] if "128" in p["pred"] else p["pred"][128]
        obs_behind = S[128] < R[128]
        row["behind_at_128_obs"], row["behind_at_128_pred"] = bool(obs_behind), bool(pr128["B_behind_threshold"])
        sign_ok += obs_behind == pr128["B_behind_threshold"]
        _, gall = slope(F)
        row["g_all"] = gall
        ev["models"][m] = row
    ev["mae"] = {"A": float(np.mean(eA)) if eA else None, "B": float(np.mean(eB)) if eB else None,
                 "persistence": float(np.mean(eP)) if eP else None, "predictions": len(eB)}
    ev["H1"] = bool(eB) and ev["mae"]["B"] <= 0.05 and ev["mae"]["B"] < ev["mae"]["persistence"]
    ev["H2"] = bool(eA) and ev["mae"]["A"] <= 0.05 and ev["mae"]["A"] < ev["mae"]["persistence"]
    need = 3 if n_models == 4 else max(1, n_models - 1)
    ev["H3"] = {"models_within_3": beta_ok, "of": n_models, "needed": need, "held": beta_ok >= need}
    ev["H4"] = {"signs_right": sign_ok, "of": n_models, "needed": need, "held": sign_ok >= need}
    b1 = json.loads(B1.read_text())
    bs = [r["beta_all"] for r in b1["across_models"] if r["largest"] >= 128]
    gs = [r["far_growth_all"] for r in b1["across_models"] if r["largest"] >= 128]
    for r in ev["models"].values():
        bs.append(r["beta_obs"])
        gs.append(r["g_all"])
    ev["corr_eleven"] = float(np.corrcoef(gs, bs)[0, 1]) if len(bs) > 2 else None
    return ev


# ----------------------------------------------------------------------------- smoke
def smoke(models, client, proc):
    js = [("rescue", "simple", n, COORD, m, SMOKE_SEED) for m in models for n in SMOKE_SIZES]
    run(js, client, proc, parallel=len(js))
    verdict = {}
    for m in models:
        why = []
        for n in SMOKE_SIZES:
            r = load(("rescue", "simple", n, COORD, m, SMOKE_SEED))
            if r is None:
                why.append(f"{n} drones: episode failed")
                continue
            un, _ = order_shares(r)
            if un > 0.5:
                why.append(f"{n} drones: {un:.0%} of order lines unusable")
            if any(c[5] == "error" for c in r.get("calls", [])):
                why.append(f"{n} drones: a call errored after retries")
        verdict[m] = {"pass": not why, "why": why}
    T2.ledger_write({"row": "smoke", "verdict": verdict})
    return verdict


def status():
    rows = T2.ledger_rows()
    print(f"ledger ${T2.ledger_total():.2f}")
    for m in MODELS + REPLACEMENTS:
        have = {n: sum(SR.done(j) for j in jobs([m], (n,))) for n in CAL + TEST}
        if any(have.values()):
            print(f"  {LABEL[m]}: " + ", ".join(f"{n}: {v}/12" for n, v in have.items()))
    for r in rows:
        if r.get("row") == "smoke":
            print("smoke:", json.dumps(r["verdict"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "calibrate", "predict", "test", "evaluate", "status"])
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    setup()
    models = [m for m in a.models.split(",") if m]
    assert all(m in PRICES for m in models), models
    if a.cmd == "status":
        status()
        return
    ok, why = registered(REGISTRATION)
    if not ok:
        raise SystemExit(f"{a.cmd} refused: {why}")
    if a.cmd == "predict":
        have = [j for j in jobs(models, TEST) if SR.done(j)]
        if have:
            raise SystemExit(f"test-size episodes exist before the predictions: {have[:3]}")
        pred = predictions(models)
        print(json.dumps(pred, indent=1, default=float))
        if a.write:
            if PREDICTIONS.exists():
                raise SystemExit("predictions_L7.json exists; it is never overwritten")
            PREDICTIONS.write_text(json.dumps(pred, indent=1, default=float) + "\n")
            print("written", PREDICTIONS)
        return
    if a.cmd == "evaluate":
        ev = evaluate(json.loads(PREDICTIONS.read_text()))
        (OUT / "evaluation_L7.json").write_text(json.dumps(ev, indent=1, default=float) + "\n")
        print(json.dumps(ev, indent=1, default=float))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    client = T.CallLog(T.make_client(a.concurrency), CALL_LOG)
    proc = f"{a.cmd}-{os.getpid()}"
    if a.cmd == "smoke":
        print(json.dumps(smoke(models, client, proc), indent=1))
        return
    if a.cmd == "calibrate":
        miss = run(jobs(models, CAL), client, proc, a.parallel)
    else:
        ok, why = registered(PREDICTIONS)
        if not ok:
            raise SystemExit(f"test stage refused: {why}")
        pred = json.loads(PREDICTIONS.read_text())
        ms = [m for m in models if m in pred["models"] and not pred["models"][m].get("missing")]
        miss = run(jobs(ms, TEST), client, proc, a.parallel)
    print(f"{a.cmd} done; missing: {miss}; ledger ${T2.ledger_total():.2f}", flush=True)


if __name__ == "__main__":
    main()
