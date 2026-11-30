#!/usr/bin/env python3
"""Analysis of the PandemicEnv pilot as registered (registrations/prereg_pandemic_pilot.md).

Outcome: the percentage reduction in variant infections by day 60 against the none rule on the same seed.
  Q1: coordinator minus NatureSwarm (swarm), by size and model (descriptive)
  Q2: coordinator minus board
  Q3: each design against the thresholds, EARS and oracle rules
Decision rule: (a) the simulator check passed; (b) the oracle reduces variant infections by at least 20% against none
(mean over the rule seeds, at every size); (c) the designs differ by more than the seed-to-seed spread of the rules
(largest difference between the three model designs, any size and model, above the median standard deviation of the
rules' reductions over seeds 0 to 2).

  python3 scripts/pandemic_analyze.py [--stage pilot]      # writes experiments/pandemic/<stage>/summary.{json,md}
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = paper_root()
OUT = ROOT / "experiments/pandemic"
RULES = ["none", "thresholds", "ears", "oracle"]
LLM = ["coordinator", "board", "swarm"]
NAMES = {"none": "no action", "thresholds": "CDC thresholds", "ears": "EARS alarms", "oracle": "oracle",
         "coordinator": "state coordinator", "board": "shared board", "swarm": "NatureSwarm"}


def load(stage):
    eps = {}
    for p in (OUT / stage).glob("*/*/*/s*.json"):
        r = json.loads(p.read_text())
        eps[(r["model"], r["n"], r["design"], r["seed"])] = r
    return eps


def reduction(eps, model, n, d, s):
    base = eps.get(("rule", n, "none", s))
    ep = eps.get((model, n, d, s))
    if not base or not ep:
        return None
    b = base["result"]["variant_infections"]
    return 100.0 * (b - ep["result"]["variant_infections"]) / max(b, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="pilot")
    a = ap.parse_args()
    eps = load(a.stage)
    sizes = sorted({k[1] for k in eps})
    models = sorted({k[0] for k in eps if k[0] != "rule"})
    rule_seeds = sorted({k[3] for k in eps if k[0] == "rule"})
    cal = {n: json.loads((OUT / "calibration" / f"dallas-{n}.json").read_text()) for n in sizes
           if (OUT / "calibration" / f"dallas-{n}.json").exists()}
    res = {"sizes": sizes, "models": models, "rule_seeds": rule_seeds, "calibration": {
        n: {k: c[k] for k in ("beta0", "check_mape", "check_spearman", "passed")} for n, c in cal.items()}}
    rules = {}
    for n in sizes:
        for d in RULES:
            v = [reduction(eps, "rule", n, d, s) for s in rule_seeds]
            v = [x for x in v if x is not None]
            inf = [eps[("rule", n, d, s)]["result"]["variant_infections"] for s in rule_seeds if ("rule", n, d, s) in eps]
            rules[f"{n}|{d}"] = {"reduction": v, "mean": float(np.mean(v)) if v else None,
                                 "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None, "infections": inf}
    res["rules"] = rules
    llm = {}
    for m in models:
        for n in sizes:
            for d in LLM:
                ep = eps.get((m, n, d, 0))
                if not ep:
                    continue
                r = ep["result"]
                llm[f"{m}|{n}|{d}"] = {"reduction": reduction(eps, m, n, d, 0), "infections": r["variant_infections"],
                                       "alerts": r["alerts"], "alert_days": r["alert_days_used"],
                                       "first_detection_day": r["first_detection_day"], "false_alerts": r["false_alerts"],
                                       "tests": r["tests"], "variant_positives": r["variant_positives"],
                                       "calls": ep["llm"]["calls"], "usd": ep["llm"]["api_cost_usd"],
                                       "prompt_tokens": ep["llm"]["prompt_tokens"], "cut": ep["llm"]["empty_or_cut"]}
    res["llm"] = llm
    q = {}
    for m in models:
        for n in sizes:
            g = lambda d: (llm.get(f"{m}|{n}|{d}") or {}).get("reduction")  # noqa: E731
            if g("coordinator") is not None and g("swarm") is not None:
                q[f"Q1|{m}|{n}"] = g("coordinator") - g("swarm")
            if g("coordinator") is not None and g("board") is not None:
                q[f"Q2|{m}|{n}"] = g("coordinator") - g("board")
    res["questions"] = q
    # decision rule
    a_ok = bool(cal) and all(c["passed"] for c in cal.values())
    b_ok = all((rules.get(f"{n}|oracle") or {}).get("mean") is not None and rules[f"{n}|oracle"]["mean"] >= 20
               for n in sizes)
    sds = [r["sd"] for k, r in rules.items() if r["sd"] is not None and not k.endswith("|none")]
    spread = float(np.median(sds)) if sds else None
    diffs = []
    for m in models:
        for n in sizes:
            v = [(llm.get(f"{m}|{n}|{d}") or {}).get("reduction") for d in LLM]
            v = [x for x in v if x is not None]
            if len(v) > 1:
                diffs.append(max(v) - min(v))
    c_ok = bool(diffs) and spread is not None and max(diffs) > spread
    res["decision"] = {"a_simulator_check": a_ok, "b_oracle_20pct": b_ok, "c_designs_differ": c_ok,
                       "largest_design_difference": max(diffs) if diffs else None, "rule_seed_sd_median": spread,
                       "main_study": bool(a_ok and b_ok and c_ok)}
    spend = sum(v["usd"] for v in llm.values())
    res["spend_usd"] = spend
    (OUT / a.stage / "summary.json").write_text(json.dumps(res, indent=1, default=str))
    L = [f"## PandemicEnv {a.stage}: outbreak testing (registered: paper_nc/notes/prereg_pandemic_pilot.md)", ""]
    for n, c in cal.items():
        L.append(f"- Calibration dallas-{n}: beta0 {c['beta0']:.2f}; check MAPE {100 * c['check_mape']:.1f}% (<= 25%), "
                 f"Spearman {c['check_spearman']:.2f} (>= 0.7): {'passed' if c['passed'] else 'failed'}.")
    L += ["", "Reduction in variant infections by day 60 against no action on the same seed (%); rules: seeds "
          + ", ".join(map(str, rule_seeds)) + "; model designs: seed 0.", "",
          "| design | " + " | ".join(f"{n} counties" for n in sizes) + " |", "|---|" + "---|" * len(sizes)]
    for d in RULES[1:]:
        L.append(f"| {NAMES[d]} (rule) | " + " | ".join(
            (lambda r: f"{r['mean']:+.0f} ({', '.join(f'{x:+.0f}' for x in r['reduction'])})" if r and r["mean"] is not None
             else "-")(rules.get(f"{n}|{d}")) for n in sizes) + " |")
    for m in models:
        for d in LLM:
            L.append(f"| {NAMES[d]}, {m} | " + " | ".join(
                (lambda r: f"{r['reduction']:+.0f}" if r and r["reduction"] is not None else "-")(llm.get(f"{m}|{n}|{d}"))
                for n in sizes) + " |")
    L += ["", "Variant infections with no action (seeds): " + "; ".join(
        f"{n} counties " + ", ".join(f"{x:,.0f}" for x in rules[f'{n}|none']['infections']) for n in sizes) + ".", ""]
    for k, v in q.items():
        L.append(f"- {k}: {v:+.1f} points")
    d = res["decision"]
    L += ["", f"Decision rule: (a) simulator check {'passed' if d['a_simulator_check'] else 'failed'}; (b) oracle at least "
          f"20% at every size: {'yes' if d['b_oracle_20pct'] else 'no'}; (c) largest difference between model designs "
          f"{d['largest_design_difference'] if d['largest_design_difference'] is None else round(d['largest_design_difference'], 1)}"
          f" points against a median rule seed spread of "
          f"{d['rule_seed_sd_median'] if d['rule_seed_sd_median'] is None else round(d['rule_seed_sd_median'], 1)}: "
          f"{'yes' if d['c_designs_differ'] else 'no'}. Main study: {'yes' if d['main_study'] else 'no'}.",
          f"Spend: US${spend:.2f}.", ""]
    (OUT / a.stage / "summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
