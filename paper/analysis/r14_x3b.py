#!/usr/bin/env python3
"""Analysis of round-14 experiment X-3b exactly as registered in registrations/prereg_r14_x3b.md (episodes written by
scripts/r14_x3b_run.py to experiments/r14/x3/x3b-main). The statistics are those of X-3 (scripts/r14_x3.py: test, holm,
family, instance_values, better_fixed), used unchanged.

Outcome: fraction of victims rescued by time step 60. Unit: a world instance (world type, seed). Methods: (a) bootstrap
over instances, seeds resampled within world type, 10,000 resamples, one-sided p; (b) one-sample t test on the instance
values. A test is supported only if both Holm-adjusted p values are below 0.05 and the estimate is on the predicted
side.

  N (non-inferiority; Holm over the two conditions): adapt-v3 minus the better fixed design > -0.03 without an event
    and with the base silent twice; the better fixed design is the one of the coordinator and NatureSwarm with the
    higher mean in this study in each cell (world, condition).
  S (superiority; Holm over the two fixed designs): on the mean of the two conditions, adapt-v3 minus the coordinator
    > 0 and adapt-v3 minus NatureSwarm > 0.

  python3 scripts/r14_x3b.py           # writes experiments/r14/x3/x3b_summary.json and x3b_summary.md
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import sys
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import r14_x3 as A  # noqa: E402
import r14_x3b_run as RB  # noqa: E402

R = RB.R
MARGIN = 0.03
NAMES = {"coordinator": "Argon's coordinator", "swarm": "NatureSwarm run by Argon", "v3": "adapt-v3 run by Argon"}
COND = {RB.CALM: "no event", RB.EVENT: "base silent twice"}


def f(r, k=100):
    if not r or r.get("n", 0) < 3:
        return "-"
    return f"{k * r['mean']:+.1f} [{k * r['lo']:+.1f}, {k * r['hi']:+.1f}]"


def main():
    arms, models, conds = list(RB.ARMS), [RB.ARGON], list(RB.CONDS)
    eps = A.load(RB.MAIN, arms)
    seeds = [s for s in RB.SEEDS if all((RB.ARGON, w, c, a, s) in eps for w in R.WORLDS for c in conds for a in arms)]
    partial = sorted({k[4] for k in eps} - set(seeds))
    eps = {k: v for k, v in eps.items() if k[4] in seeds}
    res = {"episodes": len(eps), "expected": len(RB.jobs()), "complete_seeds": seeds, "incomplete_seeds": partial}

    bf = A.better_fixed(eps, models, seeds)
    N = {c: A.test(A.instance_values(eps, "v3", lambda m, w, cc: bf[(m, w, cc)], [c], models, seeds), null=-MARGIN) for c in conds}
    A.family(N, {k: -MARGIN for k in N})
    S = {b: A.test(A.instance_values(eps, "v3", b, conds, models, seeds)) for b in ("coordinator", "swarm")}
    A.family(S, {k: 0.0 for k in S})
    res["N"], res["S"] = N, S
    res["all_supported"] = bool(N) and bool(S) and all(v["supported"] for v in list(N.values()) + list(S.values()))
    res["better_fixed"] = {f"{k[1]}|{k[2]}": v for k, v in bf.items() if k[2] in conds}
    if res["all_supported"]:
        res["decision"] = ("the paper may say that a measured, reversible switch followed a strong coordinator while it served "
                           "and took over when it failed")
    else:
        res["decision"] = "the paper says that the switch matched NatureSwarm and reports where it fell short"

    sec = {}
    for c in conds:
        for b in ("coordinator", "swarm"):
            sec[f"v3 minus {b} | {c}"] = A.test(A.instance_values(eps, "v3", b, [c], models, seeds))
        sec[f"coordinator minus swarm | {c}"] = A.test(A.instance_values(eps, "coordinator", "swarm", [c], models, seeds))
    for w in R.WORLDS:
        for b in ("coordinator", "swarm"):
            v = {k: x for k, x in A.instance_values(eps, "v3", b, conds, models, seeds).items() if k[0] == w}
            sec[f"v3 minus {b} | mean of the two conditions | {w} world"] = A.test(v)
    res["secondary"] = sec

    means, cost, wall, logs = {}, {}, {}, {}
    for (m, w, c, arm, s), r in eps.items():
        means.setdefault((w, c, arm), []).append(r["score"])
        cost.setdefault((c, arm), []).append(r.get("api_usd", 0.0))
        wall.setdefault((c, arm), []).append(r.get("wall_s", 0.0))
        if arm == "v3":
            a3 = r["adapt_v3"]
            o = a3["orders"]
            tot = sum(o.get(k, 0) for k in ("ok", "district", "surplus", "nowork", "unreadable", "late"))
            first = min((x[0] for x in a3["changes"] if x[3] == "self"), default=None)
            logs.setdefault((w, c), []).append([a3["follow_share"], a3["left"], a3["returned"], o.get("ok", 0) / max(1, tot),
                                                o.get("district", 0) / max(1, tot), o.get("surplus", 0) / max(1, tot),
                                                o.get("vetoed", 0) / max(1, tot), 60 if first is None else first])
    res["means"] = {"|".join(k): [float(np.mean(v)), len(v)] for k, v in means.items()}
    res["api_usd_per_episode"] = {"|".join(k): float(np.mean(v)) for k, v in cost.items()}
    res["wall_s_per_episode"] = {"|".join(k): float(np.mean(v)) for k, v in wall.items()}
    res["v3_logs"] = {"|".join(k): np.mean(v, axis=0).tolist() + [len(v)] for k, v in logs.items()}
    A.NEW = "v3"
    res["outage_log"] = A.q3(eps, models, seeds, {"outage": RB.EVENT}).get("outage")
    res["spend"] = {"extension": RB.ext_spent(), "x3_ledger": R.spent()}

    (R.OUT / "x3b_summary.json").write_text(json.dumps(res, indent=1, default=str))
    L = ["## X-3b: adapt-v3, as frozen in X-3, with Gemini 4 Argon (registered)", "",
         f"Registration: paper_nc/notes/prereg_r14_x3b.md. Runner scripts/r14_x3b_run.py, analysis scripts/r14_x3b.py. Episodes: "
         f"{len(eps)} of {res['expected']} (complete seeds {seeds}" + (f"; incomplete, not analysed: {partial}" if partial else "")
         + "). Span worlds, 32 drones, turn-based; every call by Gemini 4 Argon. Differences in points of victims rescued; "
         "units are world instances (world type, seed); 95% bootstrap intervals (seeds resampled within world type).", "",
         "### N: adapt-v3 minus the better fixed design > -3 points in each condition (Holm over the two conditions)", "",
         "| condition | instances | estimate [95% CI] | above / below -3 | bootstrap p (Holm) | t p (Holm), df | verdict |",
         "|---|---|---|---|---|---|---|"]
    for c, h in N.items():
        if h.get("n", 0) >= 3:
            L.append(f"| {COND[c]} | {h['n']} | {f(h)} | {h['above']} / {h['below']} | {h['p_boot']:.4f} ({h['holm_boot']:.4f}) | "
                     f"{h['p_t']:.4f} ({h['holm_t']:.4f}), {h['df']} | {'supported' if h['supported'] else 'not supported'} |")
    L += ["", "Better fixed design by cell (this study's means): "
          + "; ".join(f"{k.replace('|', ', ')}: {NAMES[v]}" for k, v in sorted(res["better_fixed"].items())) + ".", "",
          "### S: on the mean of the two conditions, adapt-v3 minus each fixed design > 0 (Holm over the two)", "",
          "| comparator | instances | estimate [95% CI] | above / below 0 | bootstrap p (Holm) | t p (Holm), df | verdict |",
          "|---|---|---|---|---|---|---|"]
    for b, h in S.items():
        if h.get("n", 0) >= 3:
            L.append(f"| {NAMES[b]} | {h['n']} | {f(h)} | {h['above']} / {h['below']} | {h['p_boot']:.4f} ({h['holm_boot']:.4f}) | "
                     f"{h['p_t']:.4f} ({h['holm_t']:.4f}), {h['df']} | {'supported' if h['supported'] else 'not supported'} |")
    L += ["", f"All four registered tests supported: **{'yes' if res['all_supported'] else 'no'}**. Reading as registered: "
          f"{res['decision']}.", "", "### Secondary (registered, no correction)", "", "| comparison | estimate [95% CI] |", "|---|---|"]
    for k, v in sec.items():
        L.append(f"| {k} | {f(v)} |")
    L += ["", "### Mean fraction rescued (episodes)", "", "| world | condition | " + " | ".join(NAMES[a] for a in arms) + " |",
          "|---|---|" + "---|" * len(arms)]
    for w in R.WORLDS:
        for c in conds:
            L.append(f"| {w} | {COND[c]} | " + " | ".join(
                (lambda v: f"{v[0]:.3f} ({v[1]})" if v else "-")(res["means"].get(f"{w}|{c}|{a}")) for a in arms) + " |")
    L += ["", "### What adapt-v3 did (means of episodes)", "",
          "| world | condition | share of drone-steps following | districts that stopped following | districts that returned | "
          "orders usable | out of district | surplus | orders not carried out | first step a district stopped following (60 = never) | episodes |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in sorted(res["v3_logs"].items()):
        w, c = k.split("|")
        L.append(f"| {w} | {COND[c]} | " + " | ".join(f"{x:.2f}" for x in v[:7]) + f" | {v[7]:.1f} | {v[8]} |")
    q = res["outage_log"]
    if q and q["cells"]:
        L += ["", f"Share of drones following around the two silences (steps {q['windows'][0][0]} to {q['windows'][0][1] - 1} and "
              f"{q['windows'][1][0]} to {q['windows'][1][1] - 1}):", "", "| world | " + " | ".join(q["columns"]) + " | episodes |",
              "|---|" + "---|" * (len(q["columns"]) + 1)]
        for cell, v in sorted(q["cells"].items()):
            L.append(f"| {cell.split('|')[1]} | " + " | ".join(f"{x:.2f}" for x in v[:-1]) + f" | {v[-1]} |")
    L += ["", "API spend per episode (US$): " + "; ".join(f"{COND[k.split('|')[0]]}, {NAMES[k.split('|')[1]]} {v:.2f}"
                                                         for k, v in sorted(res["api_usd_per_episode"].items()))
          + f". Extension US${res['spend']['extension']:.2f} of US${RB.EXT_CAP:.0f}; ledger of X-3 US${res['spend']['x3_ledger']:.2f} "
          f"of US${R.CAP:.0f}.", ""]
    (R.OUT / "x3b_summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
