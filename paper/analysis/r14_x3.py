#!/usr/bin/env python3
"""Analysis of round-14 experiment X-3 exactly as registered in registrations/prereg_r14_x3.md (episodes written by
scripts/r14_x3_run.py to experiments/r14/x3/main).

Outcome: fraction of victims rescued by time step 60. Unit of analysis: a world instance (world type, seed). An
instance's estimate is the mean, over the two models and over the conditions of the test, of the paired difference
(adapt-v3 minus the comparator on the same model, world, condition and seed). Methods, as in E3 (scripts/nc_e3.py) with
the cluster bootstrap of the Methods (M6): (a) bootstrap over instances, seeds resampled with replacement within each
world type, 10,000 resamples, one-sided p = share of resampled means at or below the null value (floor 1/10,000);
(b) one-sample t test on the instance means (df = instances - 1). Holm within each family and each method; a test is
supported only if both Holm-adjusted p values are below 0.05 and the estimate is on the predicted side.

  Q1 (events; Holm over the three comparators): adapt-v3 minus the coordinator, minus NatureSwarm, minus the one-way
     switch, each > 0, over the registered event conditions.
  Q2 (no event; Holm over the two sizes): adapt-v3 minus the better fixed design > -0.03 at each size; the better fixed
     design is the one of the coordinator and NatureSwarm with the higher mean in this study in each cell (model, world,
     size).
  Q3 (logs; descriptive, criteria fixed in the registration): the share of drones that follow the coordinator before,
     during and after each change of conditions.

  python3 scripts/r14_x3.py            # writes experiments/r14/x3/summary.json and summary.md
  python3 scripts/r14_x3.py --stage dev --seeds 143900,143901,143902   # the same tables on development episodes
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import r14_x3_run as R  # noqa: E402

B = 10000
MARGIN = 0.03
NAMES = {"coordinator": "the coordinator", "swarm": "NatureSwarm", "oneway": "the one-way switch (mosaic-adapt-v1)",
         "v3": "adapt-v3"}
NEW = "v3"


def load(stage: str, arms: list) -> dict:
    out = {}
    for p in (R.OUT / stage).glob("*/*/*/*/s*.json"):
        r = json.loads(p.read_text())
        if r["arm"] in arms:
            out[(r["model"], r["world"], r["condition"], r["arm"], r["seed"])] = r
    return out


def instance_values(eps, a: str, b, conds: list, models: list, seeds: list) -> dict:
    """{(world, seed): mean over models and conditions of score(a) - score(b)}; b is an arm name or a function
    (model, world, condition) -> arm name. Only instances complete in every cell."""
    out = {}
    for w in R.WORLDS:
        for s in seeds:
            d = []
            for m in models:
                for c in conds:
                    bb = b(m, w, c) if callable(b) else b
                    ka, kb = (m, w, c, a, s), (m, w, c, bb, s)
                    if ka in eps and kb in eps:
                        d.append(eps[ka]["score"] - eps[kb]["score"])
            if len(d) == len(models) * len(conds):
                out[(w, s)] = float(np.mean(d))
    return out


def test(vals: dict, null: float = 0.0, seed: int = 0) -> dict:
    keys = sorted(vals)
    v = np.array([vals[k] for k in keys])
    if len(v) < 3:
        return {"n": len(v)}
    rng = np.random.default_rng(seed)
    by = {w: np.array([vals[k] for k in keys if k[0] == w]) for w in sorted({k[0] for k in keys})}
    means = np.empty(B)
    for i in range(B):                                   # seeds resampled within each world type
        means[i] = np.concatenate([rng.choice(x, size=len(x), replace=True) for x in by.values()]).mean()
    p1 = max(float(np.mean(means <= null)), 1 / B)
    t = stats.ttest_1samp(v, null)
    tp1 = float(t.pvalue / 2 if t.statistic > 0 else 1 - t.pvalue / 2)
    return {"n": len(v), "mean": float(v.mean()), "lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5)),
            "p_boot": p1, "p_t": tp1, "df": len(v) - 1, "above": int((v > null).sum()), "below": int((v < null).sum())}


def holm(ps: list) -> list:
    order = np.argsort(ps)
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def family(tests: dict, nulls: dict) -> None:
    ks = [k for k in tests if tests[k].get("n", 0) >= 3]
    hb = holm([tests[k]["p_boot"] for k in ks])
    ht = holm([tests[k]["p_t"] for k in ks])
    for i, k in enumerate(ks):
        tests[k]["holm_boot"], tests[k]["holm_t"] = hb[i], ht[i]
        tests[k]["supported"] = bool(tests[k]["mean"] > nulls[k] and hb[i] < 0.05 and ht[i] < 0.05)
    for k in tests:
        tests[k].setdefault("supported", False)


def better_fixed(eps, models, seeds) -> dict:
    """(model, world, condition) -> the fixed design with the higher mean in this study (ties: the coordinator)."""
    out = {}
    for m in models:
        for w in R.WORLDS:
            for c in sorted({k[2] for k in eps}):
                mu = {}
                for arm in ("coordinator", "swarm"):
                    v = [eps[(m, w, c, arm, s)]["score"] for s in seeds if (m, w, c, arm, s) in eps]
                    mu[arm] = np.mean(v) if v else -1.0
                out[(m, w, c)] = "swarm" if mu["swarm"] > mu["coordinator"] else "coordinator"
    return out


# ----------------------------------------------------------------------------- Q3: what the logs show
def follow_series(r: dict, districts=None) -> np.ndarray:
    """Share of the drones in the field that follow the coordinator at every step (from the meter; all districts, or,
    for adapt-v3 with its per-district log, the given districts by their mode and the drones' contact)."""
    modes = r["meter"]["modes"]
    return np.array([(c / (c + s)) if (c + s) else np.nan for _, c, s in modes])


def district_follow(r: dict, ks: list, a: int, b: int) -> float:
    """adapt-v3: share of coordination rounds in steps [a, b) in which the districts ks were in following mode."""
    rows = [x for x in (r.get("adapt_v3") or {}).get("shares", []) if a <= x[0] < b and x[1] in ks]
    return float(np.mean([x[2] == "follow" for x in rows])) if rows else float("nan")


def q3(eps, models, seeds, ev: dict) -> dict:
    """ev: role -> condition name (outage, slow, reinforce)."""
    from natureswarm.rescueenv import events_r14 as E
    out = {}
    cond = R.conditions()
    rows = {}
    c = ev.get("outage")
    if c:
        n, e = cond[c]
        (a1, b1), (a2, b2) = e.spans()
        for m in models:
            for w in R.WORLDS:
                v = []
                for s in seeds:
                    r = eps.get((m, w, c, NEW, s))
                    if r is None:
                        continue
                    f = follow_series(r)
                    v.append([np.nanmean(f[:a1]), np.nanmean(f[a1 + 2:b1]), np.nanmean(f[b1 + 2:a2]), np.nanmean(f[a2 + 2:b2]),
                              np.nanmean(f[b2 + 2:])])
                if v:
                    rows[f"{m}|{w}"] = np.mean(v, axis=0).tolist() + [len(v)]
        out["outage"] = {"condition": c, "windows": [[a1, b1], [a2, b2]],
                         "columns": ["before", "first silence", "between", "second silence", "after"], "cells": rows}
    c = ev.get("slow")
    if c:
        n, e = cond[c]
        D = n // 8
        (a1, b1), = e.spans()
        aff, una = list(range(D // 2, D)), list(range(D // 2))
        rows = {}
        for m in models:
            for w in R.WORLDS:
                v = []
                for s in seeds:
                    r = eps.get((m, w, c, NEW, s))
                    if r is None:
                        continue
                    ch = r["adapt_v3"]["changes"]
                    left_aff = len({x[1] for x in ch if x[3] == "self" and x[1] in aff and a1 <= x[0] < b1 + 4})
                    left_una = len({x[1] for x in ch if x[3] == "self" and x[1] in una and a1 <= x[0] < b1 + 4})
                    v.append([district_follow(r, aff, 0, a1), district_follow(r, aff, a1 + 6, b1), district_follow(r, aff, b1 + 6, 60),
                              district_follow(r, una, 0, a1), district_follow(r, una, a1 + 6, b1), district_follow(r, una, b1 + 6, 60),
                              left_aff / len(aff), left_una / len(una), r["adapt_v3"]["orders"].get("late", 0)])
                if v:
                    rows[f"{m}|{w}"] = np.nanmean(v, axis=0).tolist() + [len(v)]
        out["slow"] = {"condition": c, "window": [a1, b1],
                       "columns": ["affected: before", "affected: during", "affected: after", "unaffected: before",
                                   "unaffected: during", "unaffected: after", "affected districts that left in the window",
                                   "unaffected districts that left in the window", "late orders per episode"], "cells": rows}
    c = ev.get("reinforce")
    if c:
        n, e = cond[c]
        rows = {}
        for m in models:
            for w in R.WORLDS:
                v = []
                for s in seeds:
                    r = eps.get((m, w, c, NEW, s))
                    if r is None:
                        continue
                    f = follow_series(r)
                    v.append([np.nanmean(f[:e.deploy_at]), np.nanmean(f[e.deploy_at:e.deploy_at + 6]), np.nanmean(f[e.deploy_at + 6:]),
                              r["adapt_v3"]["left"], r["adapt_v3"]["returned"]])
                if v:
                    rows[f"{m}|{w}"] = np.mean(v, axis=0).tolist() + [len(v)]
        out["reinforce"] = {"condition": c, "deploy_at": e.deploy_at,
                            "columns": ["before the reinforcement", "first six steps after", "later", "districts that left",
                                        "districts that returned"], "cells": rows}
    return out


def pooled(cells: dict, i: int) -> float:
    v = [x[i] for x in cells.values()]
    return float(np.mean(v)) if v else float("nan")


def q3_verdict(q: dict) -> dict:
    """The registered criteria (section 6 of the registration)."""
    v = {}
    if "outage" in q and q["outage"]["cells"]:
        c = q["outage"]["cells"]
        before, s1, mid, s2, after = (pooled(c, i) for i in range(5))
        v["leaves on silence"] = bool(max(s1, s2) <= 0.5 * before) if before > 0 else None
        v["returns after silence"] = bool(min(mid, after) >= 0.5 * before) if before > 0 else None
        v["outage cells in which both hold"] = sum(1 for x in c.values() if x[0] > 0 and max(x[1], x[3]) <= 0.5 * x[0]
                                                   and min(x[2], x[4]) >= 0.5 * x[0])
    if "slow" in q and q["slow"]["cells"]:
        c = q["slow"]["cells"]
        v["affected districts leave on slow replies"] = bool(pooled(c, 1) <= 0.5 * pooled(c, 0)) if pooled(c, 0) > 0 else None
        v["affected districts leave more than unaffected ones"] = bool(pooled(c, 6) > pooled(c, 7))
        v["affected districts return after the slow replies"] = bool(pooled(c, 2) >= 0.5 * pooled(c, 0)) if pooled(c, 0) > 0 else None
    if "reinforce" in q and q["reinforce"]["cells"]:
        c = q["reinforce"]["cells"]
        v["leaves after the reinforcement"] = bool(pooled(c, 2) <= 0.5 * pooled(c, 0)) if pooled(c, 0) > 0 else None
    return v


# ----------------------------------------------------------------------------- report
def f(r, k=100):
    if not r or r.get("n", 0) < 3:
        return "-"
    return f"{k * r['mean']:+.1f} [{k * r['lo']:+.1f}, {k * r['hi']:+.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="main")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--models", default="")
    ap.add_argument("--events", default="")
    ap.add_argument("--calm", default="")
    ap.add_argument("--new", default="v3")
    a = ap.parse_args()
    global NEW
    NEW = a.new
    NAMES.setdefault(NEW, f"adapt-v3 ({NEW})")
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else list(R.SEEDS)
    models = a.models.split(",") if a.models else list(R.REG_MODELS)
    events = a.events.split(",") if a.events else list(R.REG_EVENTS)
    calm = a.calm.split(",") if a.calm else list(R.REG_CALM)
    arms = ["coordinator", "swarm", "oneway", NEW]              # Amendment A1: the leases arm is not run
    eps = {k: v for k, v in load(a.stage, arms).items() if k[4] in seeds and k[0] in models}
    expected = len(models) * len(R.WORLDS) * (len(events) + len(calm)) * len(arms) * len(seeds)
    res = {"stage": a.stage, "episodes": len(eps), "expected": expected, "models": models, "seeds": seeds,
           "events": events, "calm": calm}

    q1 = {c: test(instance_values(eps, NEW, c, events, models, seeds)) for c in ("coordinator", "swarm", "oneway")}
    family(q1, {k: 0.0 for k in q1})
    bf = better_fixed(eps, models, seeds)
    q2 = {c: test(instance_values(eps, NEW, lambda m, w, cc: bf[(m, w, cc)], [c], models, seeds), null=-MARGIN) for c in calm}
    family(q2, {k: -MARGIN for k in q2})
    res["q1"], res["q2"] = q1, q2
    res["q1_all"] = bool(q1) and all(v["supported"] for v in q1.values())
    res["q2_all"] = bool(q2) and all(v["supported"] for v in q2.values())
    res["better_fixed"] = {"|".join(k): v for k, v in bf.items() if k[2] in calm}
    ev_roles = {"outage": next((c for c in events if c.startswith("outage")), None),
                "slow": next((c for c in events if c.startswith("patchy-slow")), None),
                "reinforce": next((c for c in events if c.startswith(("reinforce", "surge"))), None)}
    res["q3"] = q3(eps, models, seeds, ev_roles)
    res["q3_verdict"] = q3_verdict(res["q3"])

    sec = {}
    for m in models:
        for c in ("coordinator", "swarm", "oneway"):
            sec[f"{m}|events|{c}"] = test(instance_values(eps, NEW, c, events, [m], seeds))
        for c in calm:
            sec[f"{m}|{c}|better fixed"] = test(instance_values(eps, NEW, lambda mm, w, cc: bf[(mm, w, cc)], [c], [m], seeds), null=-MARGIN)
    for e in events:
        for c in ("coordinator", "swarm", "oneway"):
            sec[f"{e}|{c}"] = test(instance_values(eps, NEW, c, [e], models, seeds))
    for c in calm:
        for b in ("coordinator", "swarm", "oneway"):
            sec[f"{c}|{b}"] = test(instance_values(eps, NEW, b, [c], models, seeds))
    sec["swarm_minus_coordinator_events"] = test(instance_values(eps, "swarm", "coordinator", events, models, seeds))
    sec["oneway_minus_swarm_events"] = test(instance_values(eps, "oneway", "swarm", events, models, seeds))
    res["secondary"] = sec

    means, cost, logs, waits = {}, {}, {}, {}
    for (m, w, c, arm, s), r in eps.items():
        means.setdefault((m, c, arm), []).append(r["score"])
        cost.setdefault((m, arm), []).append(r.get("api_usd", 0.0))
        ws = [x[4] for x in (r.get("meter") or {}).get("samples", [])]
        if ws:
            waits.setdefault((c, arm), []).append(float(np.mean(ws)))
        if arm == NEW:
            a3 = r["adapt_v3"]
            logs.setdefault((m, c), []).append([a3["follow_share"], a3["left"], a3["returned"]])
    res["means"] = {"|".join(k): [float(np.mean(v)), len(v)] for k, v in means.items()}
    res["api_usd_per_episode"] = {"|".join(k): float(np.mean(v)) for k, v in cost.items()}
    res["v3_logs"] = {"|".join(k): np.mean(v, axis=0).tolist() for k, v in logs.items()}
    res["steps_without_work"] = {"|".join(k): float(np.mean(v)) for k, v in waits.items()}
    res["spend"] = {"all": R.spent(), "dev": R.spent("dev"), "smoke": R.spent("smoke"), "main": R.spent("main")}
    if res["q1_all"]:
        res["decision"] = "adaptive design enters the main text (Q1 holds against all three comparators)"
    else:
        res["decision"] = "the paper keeps its present framing and says so (Q1 does not hold against every comparator)"

    name = "summary" if a.stage == "main" else f"summary_{a.stage}"
    (R.OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=str))
    L = [f"## X-3: a reversible, measured switch on episodes whose conditions change ({a.stage})", "",
         f"Registration: paper_nc/notes/prereg_r14_x3.md. Runner scripts/r14_x3_run.py, analysis scripts/r14_x3.py, design "
         f"rescueenv/adapt_v3.py. Episodes: {len(eps)} of {expected}. Models: {', '.join(models)}. Seeds {seeds[0]}-{seeds[-1]}. "
         f"Event conditions: {', '.join(events)}; no event: {', '.join(calm)}. Differences in points of victims rescued; "
         "units are world instances (world type, seed), each the mean over the two models and the conditions of the test; "
         "95% bootstrap intervals (seeds resampled within world type).", "",
         "### Q1: on episodes with events, adapt-v3 minus each comparator > 0 (Holm over the three comparators)", "",
         "| comparator | instances | estimate [95% CI] | above / below | bootstrap p (Holm) | t p (Holm), df | verdict |",
         "|---|---|---|---|---|---|---|"]
    for k, h in q1.items():
        if h.get("n", 0) >= 3:
            L.append(f"| {NAMES[k]} | {h['n']} | {f(h)} | {h['above']} / {h['below']} | {h['p_boot']:.4f} ({h['holm_boot']:.4f}) | "
                     f"{h['p_t']:.4f} ({h['holm_t']:.4f}), {h['df']} | {'supported' if h['supported'] else 'not supported'} |")
    L += ["", f"Q1 against all three comparators: **{'yes' if res['q1_all'] else 'no'}**. Decision as registered: {res['decision']}.", "",
          "### Q2: without events, adapt-v3 minus the better fixed design > -3 points at each size (Holm over the sizes)", "",
          "| condition | instances | estimate [95% CI] | above / below -3 | bootstrap p (Holm) | t p (Holm), df | verdict |",
          "|---|---|---|---|---|---|---|"]
    for k, h in q2.items():
        if h.get("n", 0) >= 3:
            L.append(f"| {k} | {h['n']} | {f(h)} | {h['above']} / {h['below']} | {h['p_boot']:.4f} ({h['holm_boot']:.4f}) | "
                     f"{h['p_t']:.4f} ({h['holm_t']:.4f}), {h['df']} | {'supported' if h['supported'] else 'not supported'} |")
    L += ["", "Better fixed design by cell (this study's means): "
          + "; ".join(f"{k.replace('|', ' ')}: {NAMES[v]}" for k, v in sorted(res["better_fixed"].items())) + ".", "",
          "### Q3: what the logs show (share of drones or districts following the coordinator; means of episodes)", ""]
    for role, q in res["q3"].items():
        L += [f"**{q['condition']}** ({role})", "", "| model, world | " + " | ".join(q["columns"]) + " | episodes |",
              "|---|" + "---|" * (len(q["columns"]) + 1)]
        for cell, v in sorted(q["cells"].items()):
            L.append(f"| {cell.replace('|', ', ')} | " + " | ".join(f"{x:.2f}" for x in v[:-1]) + f" | {v[-1]} |")
        L.append("")
    L += ["Registered criteria: " + "; ".join(f"{k}: {v}" for k, v in res["q3_verdict"].items()) + ".", "",
          "### Secondary (registered, no correction)", "", "| comparison (adapt-v3 minus ...) | estimate [95% CI] |", "|---|---|"]
    for k, v in sec.items():
        L.append(f"| {k.replace('|', ' / ')} | {f(v)} |")
    L += ["", "### Mean fraction rescued (episodes)", "", "| model | condition | " + " | ".join(NAMES[x] for x in arms) + " |",
          "|---|---|" + "---|" * len(arms)]
    for m in models:
        for c in calm + events:
            L.append(f"| {m} | {c} | " + " | ".join(
                (lambda v: f"{v[0]:.3f} ({v[1]})" if v else "-")(res["means"].get(f"{m}|{c}|{x}")) for x in arms) + " |")
    L += ["", "Steps without work between two pieces of work (the meter; mean of episodes, both models): "
          + "; ".join(f"{c}: " + ", ".join(f"{NAMES[x]} {res['steps_without_work'][c + '|' + x]:.2f}" for x in arms
                                            if c + '|' + x in res["steps_without_work"]) for c in calm + events) + "."]
    L += ["", "adapt-v3 logs (share of drone-steps following; districts that left; districts that returned): "
          + "; ".join(f"{k.replace('|', ' ')}: {v[0]:.2f}, {v[1]:.1f}, {v[2]:.1f}" for k, v in sorted(res["v3_logs"].items())) + ".",
          "API spend per episode (US$): " + "; ".join(f"{k.replace('|', ' ')} {v:.3f}" for k, v in sorted(res["api_usd_per_episode"].items()))
          + f". Ledger: US${res['spend']['all']:.2f} in all (development US${res['spend']['dev']:.2f}, smoke US${res['spend']['smoke']:.2f}, "
          f"registered run US${res['spend']['main']:.2f}); cap US${R.CAP:.0f}.", ""]
    (R.OUT / f"{name}.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
