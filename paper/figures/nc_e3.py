#!/usr/bin/env python3
"""Analysis of E3 as registered in registrations/prereg_e3_adaptive.md (episodes from scripts/nc_e3_run.py).

Units: world instances (world, seed). Event conditions: 8 instances (2 worlds x seeds 730-733), each the mean over its
ten event conditions; no event: 12 instances (2 worlds x seeds 730-735). Methods: (a) bootstrap over instances (10,000
resamples; one-sided p as the share of resamples at or below the null value, floor 1/10,000), (b) one-sample t test on
the instance means; Holm over H1 to H3 within each method. Writes experiments/nc/e3/summary.json and summary.md.

  python3 scripts/nc_e3.py
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import nc_e3_run as R  # noqa: E402

B = 10000
EVENT_CONDS = [c for c in R.conditions() if c != "none"]
NAMES = {"coordinator": "Argon's coordinator", "swarm": "NatureSwarm (Flash-Lite drones)", "v2": "coordinator leases (rule)",
         "v2-llm": "coordinator leases (Argon decides)", "v2-team": "one lease for the whole team",
         "oracle": "schedule-informed leases (reference)"}


def load() -> dict:
    out = {}
    for j in R.jobs():
        p = R.path(j)
        if p.exists():
            out[j] = json.loads(p.read_text())
    return out


def inst_diffs(eps, a, b, conds, seeds) -> dict:
    """{(world, seed): mean over conds of a minus b}, only instances complete in both arms"""
    out = {}
    for w in R.WORLDS:
        for s in seeds:
            d = []
            for c in conds:
                ka, kb = (w, c, a, s), (w, c, b, s)
                if ka in eps and kb in eps:
                    d.append(eps[ka]["score"] - eps[kb]["score"])
            if len(d) == len(conds):
                out[(w, s)] = float(np.mean(d))
    return out


def test(vals: dict, null: float = 0.0, seed: int = 0) -> dict:
    v = np.array(list(vals.values()))
    if len(v) < 2:
        return {"n": len(v)}
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(v, size=len(v), replace=True).mean() for _ in range(B)])
    p1 = max(float(np.mean(means <= null)), 1 / B)
    p2 = min(1.0, 2 * min(p1, max(float(np.mean(means >= null)), 1 / B)))
    t = stats.ttest_1samp(v, null)
    tp1 = float(t.pvalue / 2 if t.statistic > 0 else 1 - t.pvalue / 2)
    return {"n": len(v), "mean": float(v.mean()), "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)), "p_boot": p1, "p_boot_2s": p2, "p_t": tp1, "p_t_2s": float(t.pvalue),
            "df": len(v) - 1, "above": int((v > null).sum()), "below": int((v < null).sum())}


def holm(ps):
    order = np.argsort(ps)
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def f(r, k=100):
    if not r or r.get("n", 0) < 2:
        return "-"
    return f"{k * r['mean']:+.1f} [{k * r['lo']:+.1f}, {k * r['hi']:+.1f}]"


def main():
    eps = load()
    res = {"episodes": len(eps), "expected": len(R.jobs())}
    H = {"H1": test(inst_diffs(eps, "v2", "coordinator", EVENT_CONDS, R.EVENT_SEEDS)),
         "H2": test(inst_diffs(eps, "v2", "swarm", EVENT_CONDS, R.EVENT_SEEDS)),
         "H3": test(inst_diffs(eps, "v2", "coordinator", ["none"], R.NONE_SEEDS), null=-0.03)}
    hb = holm([H[k].get("p_boot", 1) for k in ("H1", "H2", "H3")])
    ht = holm([H[k].get("p_t", 1) for k in ("H1", "H2", "H3")])
    for i, k in enumerate(("H1", "H2", "H3")):
        H[k]["holm_boot"], H[k]["holm_t"] = hb[i], ht[i]
        null = -0.03 if k == "H3" else 0.0
        H[k]["supported"] = bool(H[k].get("n", 0) >= 2 and H[k]["mean"] > null and hb[i] < 0.05 and ht[i] < 0.05)
    res["registered"] = H
    res["success"] = all(H[k]["supported"] for k in H)
    sec = {"llm_H1": test(inst_diffs(eps, "v2-llm", "coordinator", EVENT_CONDS, R.EVENT_SEEDS)),
           "llm_H2": test(inst_diffs(eps, "v2-llm", "swarm", EVENT_CONDS, R.EVENT_SEEDS)),
           "llm_H3": test(inst_diffs(eps, "v2-llm", "coordinator", ["none"], R.NONE_SEEDS), null=-0.03),
           "district_vs_team_patchy": test(inst_diffs(eps, "v2", "v2-team", [c for c in EVENT_CONDS if c.startswith("patchy")],
                                                      R.EVENT_SEEDS)),
           "oracle_minus_v2": test(inst_diffs(eps, "oracle", "v2", EVENT_CONDS, R.EVENT_SEEDS)),
           "swarm_minus_coordinator_events": test(inst_diffs(eps, "swarm", "coordinator", EVENT_CONDS, R.EVENT_SEEDS)),
           "swarm_minus_coordinator_none": test(inst_diffs(eps, "swarm", "coordinator", ["none"], R.NONE_SEEDS))}
    per = {}
    for c in R.conditions():
        seeds = R.NONE_SEEDS if c == "none" else R.EVENT_SEEDS
        for arm in ("swarm", "v2", "v2-llm", "v2-team", "oracle"):
            per[f"{c}|{arm}"] = test(inst_diffs(eps, arm, "coordinator", [c], seeds))
    means, leases, cost = {}, {}, {}
    for (w, c, arm, s), r in eps.items():
        means.setdefault((c, arm), []).append(r["score"])
        lc = (r.get("adapt_v2") or {}).get("lease_changes")
        if lc is not None:
            leases.setdefault(arm, []).append(lc)
        cost.setdefault(arm, []).append(r.get("api_usd", 0.0))
    res.update({"secondary": sec, "per_condition": per,
                "means": {f"{c}|{a}": [float(np.mean(v)), len(v)] for (c, a), v in means.items()},
                "lease_changes": {a: float(np.mean(v)) for a, v in leases.items()},
                "api_usd_per_episode": {a: float(np.mean(v)) for a, v in cost.items()}, "spend": R.spent()})
    (R.OUT / "summary.json").write_text(json.dumps(res, indent=1))
    L = ["## E3: coordinator leases on missions whose conditions change (registered)", "",
         "Registration: paper_nc/notes/prereg_e3_adaptive.md (committed before any episode). Runner scripts/nc_e3_run.py, "
         "analysis scripts/nc_e3.py, design rescueenv/adapt_v2.py and rescueenv/events.py, episodes experiments/nc/e3. "
         f"Episodes: {len(eps)} of {len(R.jobs())}. Gemini 4 Argon at the base, Gemini 2.5 Flash-Lite drones; span "
         "worlds (simple, complex) with 32 drones; five events in an early (steps 10-25) and a late (25-45) window, and "
         "no event; seeds 730-733 (events) and 730-735 (no event). Differences in points of victims rescued; units "
         "are world instances (each the mean over its conditions); 95% bootstrap intervals over instances. Events: the base "
         "network silent; radio range cut to 3 cells; coordinator replies 4 time steps late; an outage or slow replies in "
         "half of the districts; windows of 15 (steps 10-25) or 20 (steps 25-45) time steps.", "",
         "### Registered tests (Holm over H1-H3 within each method)", "",
         "| test | comparison | instances | estimate [95% CI] | above / below null | bootstrap p (Holm) | t p (Holm), df | verdict |",
         "|---|---|---|---|---|---|---|---|"]
    txt = {"H1": "events: leases minus Argon's coordinator > 0", "H2": "events: leases minus NatureSwarm > 0",
           "H3": "no event: leases minus Argon's coordinator > -3 points (non-inferiority)"}
    for k in ("H1", "H2", "H3"):
        h = H[k]
        if h.get("n", 0) >= 2:
            L.append(f"| {k} | {txt[k]} | {h['n']} | {f(h)} | {h['above']} / {h['below']} | {h['p_boot']:.4f} "
                     f"({h['holm_boot']:.4f}) | {h['p_t']:.4f} ({h['holm_t']:.4f}), {h['df']} | "
                     f"{'supported' if h['supported'] else 'not supported'} |")
    L += ["", f"Success as registered (H1, H2 and H3 all supported): **{'yes' if res['success'] else 'no'}**.", "",
          "### Secondary (registered, no correction)", "", "| comparison | estimate [95% CI] |", "|---|---|"]
    lab = {"llm_H1": "Argon-decided leases minus Argon's coordinator, events",
           "llm_H2": "Argon-decided leases minus NatureSwarm, events",
           "llm_H3": "Argon-decided leases minus Argon's coordinator, no event",
           "district_vs_team_patchy": "district leases minus one team lease, patchy events (two-sided)",
           "oracle_minus_v2": "schedule-informed leases minus rule leases, events",
           "swarm_minus_coordinator_events": "NatureSwarm minus Argon's coordinator, events",
           "swarm_minus_coordinator_none": "NatureSwarm minus Argon's coordinator, no event"}
    for k, v in sec.items():
        L.append(f"| {lab[k]} | {f(v)} |")
    L += ["", "### Design minus Argon's coordinator by condition (points; 95% CI over instances)", "",
          "| condition | " + " | ".join(NAMES[a] for a in ("swarm", "v2", "v2-llm", "v2-team", "oracle")) + " |",
          "|---|" + "---|" * 5]
    for c in R.conditions():
        L.append(f"| {c} | " + " | ".join(f(per[f'{c}|{a}']) for a in ("swarm", "v2", "v2-llm", "v2-team", "oracle")) + " |")
    L += ["", "### Mean fraction rescued (episodes)", "", "| condition | " + " | ".join(NAMES[a] for a in R.ARMS) + " |",
          "|---|" + "---|" * len(R.ARMS)]
    for c in R.conditions():
        L.append(f"| {c} | " + " | ".join(
            (lambda v: f"{v[0]:.3f} ({v[1]})" if v else "-")(res["means"].get(f"{c}|{a}")) for a in R.ARMS) + " |")
    L += ["", "Lease changes per episode: " + "; ".join(f"{NAMES[a]} {v:.1f}" for a, v in res["lease_changes"].items()) + ".",
          "API spend per episode (US$): " + "; ".join(f"{NAMES[a]} {v:.3f}" for a, v in res["api_usd_per_episode"].items())
          + f"; ledger total US${res['spend']:.2f} (cap US$180).", ""]
    (R.OUT / "summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
