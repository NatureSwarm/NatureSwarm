#!/usr/bin/env python3
"""Analysis of the round-34 control experiments in PandemicEnv (registrations/plan_r34_pandemic_controls.md, written
before the episodes). Descriptive: every comparison is reported with a bootstrap interval and no test of significance.

Units as in P6: model x seed (6). A unit's value: the mean over the five sizes of the paired difference in the
reduction against no action on the same seed and size (variant and all infections). For a rule arm (no model) the
same rule episode is paired with each model's NatureSwarm episode.

  python3 scripts/pandemic_r34_analyze.py > experiments/pandemic/r34_summary.md
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
from pathlib import Path

import numpy as np

ROOT = paper_root()
OUT = ROOT / "experiments/pandemic"
SIZES, SEEDS = [16, 32, 64, 256, 1024], [400, 401, 402]
MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
SHORT = {"gemini-2.5-flash-lite": "2.5 FL", "gemini-3.1-flash-lite": "3.1 FL"}
R34 = {"detect-load", "swarm-rules", "coordinator-load"}


def rec(model, n, design, seed):
    stage = "r34" if (design in R34 or seed >= 403) else "p6"       # seeds 403 to 405: part C of plan_r34_rescue_and_seeds
    p = OUT / stage / model / f"dallas-{n}" / design / f"s{seed}.json"
    return json.loads(p.read_text()) if p.exists() else None


def red(metric, model, n, design, seed):
    r, b = rec(model, n, design, seed), rec("rule", n, "none", seed)
    if r is None or b is None:
        return None
    return 100 * (1 - r["result"][metric] / b["result"][metric])


def boot(vals):
    v = np.array(vals, float)
    rng = np.random.default_rng(0)
    b = rng.choice(v, size=(10000, len(v)), replace=True).mean(axis=1)
    return dict(mean=float(v.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)),
                units=[float(x) for x in v])


def arm(design, m):
    return ("rule", design) if design in ("detect-load", "swarm-rules", "detect") else (m, design)


def diag(E):
    """budget use by day 30, share of variant (and all) infections in counties under an alert, share of alert-days in
    counties with variant evidence (a sequenced variant case or a variant-positive test found there so far)"""
    res, fr = E["result"], E["frames"]
    n = len(E["pop"])
    used30 = sum(len(f["alerts"]) for f in fr if f["t"] < 30)
    vc = vt = ac = at = 0.0
    ev_days = days = 0
    seen = np.zeros(n, bool)
    for f in fr:
        a = np.zeros(n, bool)
        a[list(f["alerts"])] = True
        vi, ai = np.asarray(f["var_inf"], float), np.asarray(f["all_inf"], float)
        vc, vt, ac, at = vc + vi[a].sum(), vt + vi.sum(), ac + ai[a].sum(), at + ai.sum()
        for c in (f.get("seq") or []):
            seen[int(c)] = True
        for row in (f.get("found") or []):
            if row[2] > 0:
                seen[int(row[0])] = True
        ev_days += int(seen[a].sum())
        days += int(a.sum())
    llm = E.get("llm") or {}
    return dict(used=100 * res["alert_days_used"] / res["alert_budget"], used30=100 * used30 / res["alert_budget"],
                varcov=100 * vc / max(vt, 1.0), allcov=100 * ac / max(at, 1.0),
                evidence=100 * ev_days / max(days, 1), alerts=res["alerts"],
                unreadable=100 * llm.get("empty_or_cut", 0) / max(llm.get("calls", 0), 1) if llm else None,
                usd=llm.get("api_cost_usd", 0.0))


def main():
    print("# PandemicEnv round 34: control experiments on the P6 seeds (descriptive; Dallas, seeds 400 to 402)\n")
    print("Plan: paper_nc/notes/plan_r34_pandemic_controls.md (written before the episodes). NatureSwarm is P6's "
          "`swarm4`; no-action baselines and the P6 arms are P6's episodes.\n")
    designs = [("detection program (P6)", "rule", "detect"), ("detection program + general alerts", "rule", "detect-load"),
               ("NatureSwarm mechanisms, rule-made team moves", "rule", "swarm-rules")] + \
        [(f"{lab} ({SHORT[m]})", m, d) for m in MODELS for lab, d in
         (("NatureSwarm (P6)", "swarm4"), ("state coordinator (P6)", "coordinator"),
          ("state coordinator + general alerts", "coordinator-load"))]
    miss = []
    for metric, title in (("variant_infections", "variant infections"), ("all_infections", "all infections")):
        print(f"## Reduction in {title} against no action on the same seed (%, mean over seeds)\n")
        print("| design | " + " | ".join(str(n) for n in SIZES) + " | mean |\n|---|" + "---|" * (len(SIZES) + 1))
        for label, m, d in designs:
            cells, allv = [], []
            for n in SIZES:
                v = [red(metric, m, n, d, s) for s in SEEDS]
                if any(x is None for x in v):
                    miss.append((label, n))
                v = [x for x in v if x is not None]
                allv += v
                cells.append(f"{np.mean(v):+.1f}" if v else "-")
            print(f"| {label} | " + " | ".join(cells) + f" | {np.mean(allv):+.1f} |" if allv else " | - |")
        print()
    if miss:
        print("incomplete cells:", sorted(set(miss)))
    comps = [("C1", "NatureSwarm minus the detection program with general alerts", "swarm4", "detect-load"),
             ("C2", "NatureSwarm minus its mechanisms with rule-made team moves (what the county models add)",
              "swarm4", "swarm-rules"),
             ("C3", "NatureSwarm minus the state coordinator with general alerts", "swarm4", "coordinator-load"),
             ("C4", "state coordinator with general alerts minus the state coordinator", "coordinator-load",
              "coordinator")]
    out = {}
    print("## Paired comparisons (6 model x seed units; points; bootstrap 95% interval)\n")
    for key, label, a, b in comps:
        for metric in ("variant_infections", "all_infections"):
            units = []
            for m in MODELS:
                for s in SEEDS:
                    (ma, da), (mb, db) = arm(a, m), arm(b, m)
                    d = [red(metric, ma, n, da, s) - red(metric, mb, n, db, s) for n in SIZES
                         if red(metric, ma, n, da, s) is not None and red(metric, mb, n, db, s) is not None]
                    if len(d) == len(SIZES):
                        units.append(float(np.mean(d)))
            if len(units) < len(MODELS) * len(SEEDS):
                print(f"- {key} {metric}: incomplete ({len(units)} units)")
                continue
            r = boot(units)
            out[f"{key}_{metric}"] = dict(r, label=label)
            print(f"- {key} ({label}), {metric.replace('_', ' ')}: {r['mean']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]; "
                  "units " + ", ".join(f"{x:+.1f}" for x in units))
        print()
    print("## Why the two models' state coordinators differ (P6 and round 34; mean over sizes and seeds)\n")
    print("| design | budget used (%) | used by day 30 (%) | variant infections under an alert (%) | "
          "all infections under an alert (%) | alert-days in counties with variant evidence (%) | "
          "alerts per episode | unreadable replies (%) | US$ per episode |\n|---|---|---|---|---|---|---|---|---|")
    for label, m, d in designs:
        rows = [diag(E) for n in SIZES for s in SEEDS for E in [rec(m, n, d, s)] if E is not None]
        if not rows:
            continue
        mean = {k: np.mean([r[k] for r in rows if r[k] is not None]) if any(r[k] is not None for r in rows) else None
                for k in rows[0]}
        unr = "-" if mean["unreadable"] is None else f"{mean['unreadable']:.1f}"
        print(f"| {label} | {mean['used']:.0f} | {mean['used30']:.0f} | {mean['varcov']:.1f} | {mean['allcov']:.0f} | "
              f"{mean['evidence']:.1f} | {mean['alerts']:.0f} | {unr} | {mean['usd']:.2f} |")
        out[f"diag_{m}_{d}"] = {k: (None if v is None else float(v)) for k, v in mean.items()}
    print("\n### By size: state coordinators (P6), budget used by day 30 and variant infections under an alert (%)\n")
    print("| model | " + " | ".join(str(n) for n in SIZES) + " |\n|---|" + "---|" * len(SIZES))
    for m in MODELS:
        for d in ("coordinator", "coordinator-load"):
            cells = []
            for n in SIZES:
                rows = [diag(E) for s in SEEDS for E in [rec(m, n, d, s)] if E is not None]
                cells.append(f"{np.mean([r['used30'] for r in rows]):.0f} / {np.mean([r['varcov'] for r in rows]):.1f}"
                             if rows else "-")
            print(f"| {SHORT[m]} {d} | " + " | ".join(cells) + " |")
    six(out)
    (OUT / "r34_summary.json").write_text(json.dumps(out, indent=1))


SIZES_C, SEEDS6 = [16, 32, 64, 256], [400, 401, 402, 403, 404, 405]


def six(out):
    """part C of registrations/plan_r34_rescue_and_seeds.md: P6's comparisons and the round-34 comparisons on seeds 400
    to 405 at 16 to 256 counties (units model x seed, 12)"""
    print("\n## Six seeds (400 to 405), 16 to 256 counties (12 model x seed units; points; bootstrap 95% interval)\n")
    comps = [("D1", "NatureSwarm minus the state coordinator", "swarm4", "coordinator", "all_infections"),
             ("D2", "NatureSwarm minus the state coordinator", "swarm4", "coordinator", "variant_infections"),
             ("D3", "NatureSwarm minus the detection program", "swarm4", "detect", "variant_infections"),
             ("C1v", "NatureSwarm minus the detection program with general alerts", "swarm4", "detect-load",
              "variant_infections"),
             ("C1a", "NatureSwarm minus the detection program with general alerts", "swarm4", "detect-load",
              "all_infections")]
    for key, label, a, b, metric in comps:
        units, miss = [], 0
        for m in MODELS:
            for s in SEEDS6:
                (ma, da), (mb, db) = arm(a, m), arm(b, m)
                d = [red(metric, ma, n, da, s) for n in SIZES_C], [red(metric, mb, n, db, s) for n in SIZES_C]
                if any(x is None for x in d[0] + d[1]):
                    miss += 1
                    continue
                units.append(float(np.mean([x - y for x, y in zip(*d)])))
        if miss:
            print(f"- {key}: {miss} units incomplete")
            continue
        r = boot(units)
        out[f"six_{key}"] = dict(r, label=label, metric=metric)
        print(f"- {key} ({label}), {metric.replace('_', ' ')}: {r['mean']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]; "
              f"{sum(u > 0 for u in units)} of {len(units)} units above zero")


if __name__ == "__main__":
    main()
