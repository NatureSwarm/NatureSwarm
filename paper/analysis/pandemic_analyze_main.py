#!/usr/bin/env python3
"""Analysis of the PandemicEnv main study as registered (registrations/prereg_pandemic_main.md).

Outcome: percentage reduction in variant infections by day 90 against no action on the same seed.
  H1 (primary): coordinator minus NatureSwarm, slope on log2(N) < 0; units: model x seed series of the two Flash-Lite
      models (6 slopes); one-sided bootstrap over units (10,000 resamples) and t test, both at 0.05.
  H2 (descriptive): D(N) = coordinator minus the better decentralized design (NatureSwarm or board for Gemini 2.5
      Flash-Lite; NatureSwarm for Gemini 3.1 Flash-Lite), fitted as D_16 - beta log2(N / 16) on 16 to 64 counties (seed
      means); predictions at 256 and 1,024 against the observed means and their seed intervals.
  H3 (descriptive): Argon's coordinator at 256 and 1,024 against the Flash-Lite designs and the detect program.
  H4: under each P2 disruption, NatureSwarm's reduction exceeds the coordinator's (Holm over three; units model x seed).
  H5: without a disruption (P1, 64 counties) the coordinator falls at most 10 points behind NatureSwarm
      (non-inferiority: coordinator minus NatureSwarm > -10).

  python3 scripts/pandemic_analyze_main.py [--all]   # experiments/pandemic/main_summary_{variant,all}.{json,md}
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = paper_root()
OUT = ROOT / "experiments/pandemic"
FL = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
B = 10000


def load(stage):
    eps = {}
    for p in (OUT / stage).glob("*/*/*/s*.json"):
        r = json.loads(p.read_text())
        eps[(r["model"], r["n"], r["design"], r["seed"])] = r
    return eps


METRIC = "variant_infections"      # amendment M4: "all_infections" as a secondary outcome


def red(eps, base_eps, model, n, d, s):
    b = base_eps.get(("rule", n, "none", s))
    e = eps.get((model, n, d, s))
    if not b or not e or b["result"].get(METRIC) is None or e["result"].get(METRIC) is None:
        return None
    v0 = b["result"][METRIC]
    return 100.0 * (v0 - e["result"][METRIC]) / max(v0, 1.0)


def boot_one_sided(v, null=0.0, greater=True, seed=0):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    m = np.array([rng.choice(v, len(v)).mean() for _ in range(B)])
    p = float(np.mean(m <= null)) if greater else float(np.mean(m >= null))
    return {"mean": float(v.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)),
            "p_boot": max(p, 1 / B), "n": len(v)}


def ttest(v, null=0.0, greater=True):
    t = stats.ttest_1samp(v, null)
    if greater:
        return float(t.pvalue / 2 if t.statistic > 0 else 1 - t.pvalue / 2)
    return float(t.pvalue / 2 if t.statistic < 0 else 1 - t.pvalue / 2)


def holm(ps):
    order = np.argsort(ps)
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def main():
    global METRIC
    import sys as _sys
    METRIC = "all_infections" if "--all" in _sys.argv else "variant_infections"
    tag = "all" if METRIC == "all_infections" else "variant"
    p1 = load("p1")
    seeds = sorted({k[3] for k in p1 if k[0] != "rule"})
    sizes = sorted({k[1] for k in p1})
    res = {"sizes": sizes, "seeds": seeds}
    # reductions table
    designs = ["coordinator", "swarm", "board"]
    tab = {}
    for m in FL + ["gemini-4-argon"]:
        for n in sizes:
            for d in designs:
                v = [red(p1, p1, m, n, d, s) for s in seeds]
                v = [x for x in v if x is not None]
                if v:
                    tab[f"{m}|{n}|{d}"] = v
    for n in sizes:
        for d in ["thresholds", "ears", "detect", "oracle"]:
            v = [red(p1, p1, "rule", n, d, s) for s in sorted({k[3] for k in p1 if k[0] == "rule"})]
            v = [x for x in v if x is not None]
            if v:
                tab[f"rule|{n}|{d}"] = v
    res["reductions"] = tab
    # H1
    slopes = []
    for m in FL:
        for s in seeds:
            xs, ys = [], []
            for n in sizes:
                a, b = red(p1, p1, m, n, "coordinator", s), red(p1, p1, m, n, "swarm", s)
                if a is not None and b is not None:
                    xs.append(np.log2(n))
                    ys.append(a - b)
            if len(xs) >= 3:
                slopes.append(float(np.polyfit(xs, ys, 1)[0]))
    if len(slopes) >= 2:
        h1 = boot_one_sided(slopes, 0.0, greater=False)
        h1["p_t"] = ttest(slopes, 0.0, greater=False)
        h1["supported"] = bool(h1["mean"] < 0 and h1["p_boot"] < 0.05 and h1["p_t"] < 0.05)
        h1["slopes"] = slopes
        res["H1"] = h1
    # H2
    h2 = {}
    for m in FL:
        dec = ["swarm", "board"] if m == FL[0] else ["swarm"]
        D = {}
        for n in sizes:
            c = tab.get(f"{m}|{n}|coordinator")
            best = None
            for d in dec:
                v = tab.get(f"{m}|{n}|{d}")
                if v and (best is None or np.mean(v) > np.mean(best)):
                    best = v
            if c and best:
                D[n] = (float(np.mean(c) - np.mean(best)), c, best)
        fit_n = [n for n in (16, 32, 64) if n in D]
        if len(fit_n) >= 2:
            x = np.log2(np.array(fit_n) / 16.0)
            y = np.array([D[n][0] for n in fit_n])
            slope, icpt = np.polyfit(x, y, 1)
            pred = {n: float(icpt + slope * np.log2(n / 16.0)) for n in (256, 1024)}
            obs = {n: D[n][0] for n in (256, 1024) if n in D}
            h2[m] = {"D16": float(icpt), "beta": float(-slope), "pred": pred, "obs": obs,
                     "D": {n: D[n][0] for n in D}}
    res["H2"] = h2
    # H3
    h3 = {}
    for n in (256, 1024):
        a = tab.get(f"gemini-4-argon|{n}|coordinator")
        if a:
            h3[n] = {"argon_coordinator": float(np.mean(a)), "detect": float(np.mean(tab.get(f"rule|{n}|detect", [np.nan]))),
                     **{f"{m}|{d}": float(np.mean(tab[f"{m}|{n}|{d}"])) for m in FL for d in designs
                        if f"{m}|{n}|{d}" in tab}}
    res["H3"] = h3
    # H4 / H5
    h4 = {}
    for dis in ("backlog", "silent", "weekly"):
        ep = load(f"p2-{dis}")
        diffs = []
        for m in FL:
            for s in seeds:
                a, b = red(ep, ep, m, 64, "swarm", s), red(ep, ep, m, 64, "coordinator", s)
                if a is not None and b is not None:
                    diffs.append(a - b)
        if len(diffs) >= 2:
            r = boot_one_sided(diffs, 0.0, greater=True)
            r["p_t"] = ttest(diffs, 0.0, greater=True)
            r["diffs"] = diffs
            h4[dis] = r
    if h4:
        ks = list(h4)
        hb = holm([h4[k]["p_boot"] for k in ks])
        ht = holm([h4[k]["p_t"] for k in ks])
        for i, k in enumerate(ks):
            h4[k]["holm_boot"], h4[k]["holm_t"] = hb[i], ht[i]
            h4[k]["supported"] = bool(h4[k]["mean"] > 0 and hb[i] < 0.05 and ht[i] < 0.05)
    res["H4"] = h4
    d5 = []
    for m in FL:
        for s in seeds:
            a, b = red(p1, p1, m, 64, "coordinator", s), red(p1, p1, m, 64, "swarm", s)
            if a is not None and b is not None:
                d5.append(a - b)
    if len(d5) >= 2:
        r = boot_one_sided(d5, -10.0, greater=True)
        r["p_t"] = ttest(d5, -10.0, greater=True)
        r["supported"] = bool(r["p_boot"] < 0.05 and r["p_t"] < 0.05)
        r["diffs"] = d5
        res["H5"] = r
    spend = 0.0
    for stage in ["p1", "p2-backlog", "p2-silent", "p2-weekly"]:
        for e in load(stage).values():
            spend += (e.get("llm") or {}).get("api_cost_usd", 0.0)
    res["spend_usd"] = spend
    res["metric"] = METRIC
    (OUT / f"main_summary_{tag}.json").write_text(json.dumps(res, indent=1, default=str))
    head = ("Reduction in variant infections by day 90 against no action on the same seed (%, mean over seeds; the "
            "registered primary outcome):" if tag == "variant" else
            "Reduction in all infections (both strains) by day 90 against no action on the same seed (%, mean over "
            "seeds; secondary outcome added by amendment M4 after the results were seen):")
    L = ["## PandemicEnv main study (registered: paper_nc/notes/prereg_pandemic_main.md)", "", head, "",
         "| design | " + " | ".join(f"{n}" for n in sizes) + " |", "|---|" + "---|" * len(sizes)]
    rows = [("rule", d) for d in ["thresholds", "ears", "detect", "oracle"]] + \
           [(m, d) for m in FL + ["gemini-4-argon"] for d in designs]
    for m, d in rows:
        cells = [tab.get(f"{m}|{n}|{d}") for n in sizes]
        if any(cells):
            L.append(f"| {d} ({m}) | " + " | ".join(f"{np.mean(c):+.0f}" if c else "-" for c in cells) + " |")
    if "H1" in res:
        h = res["H1"]
        L += ["", f"H1: slope of coordinator minus NatureSwarm on log2 N: {h['mean']:+.1f} points per doubling "
              f"[{h['lo']:+.1f}, {h['hi']:+.1f}], bootstrap p {h['p_boot']:.4f}, t p {h['p_t']:.4f}: "
              f"{'supported' if h['supported'] else 'not supported'}."]
    for m, h in h2.items():
        L.append(f"H2 ({m}): D_16 {h['D16']:+.1f}, beta {h['beta']:+.1f} per doubling; predicted "
                 + ", ".join(f"{n}: {v:+.1f}" for n, v in h["pred"].items()) + "; observed "
                 + ", ".join(f"{n}: {v:+.1f}" for n, v in h["obs"].items()) + ".")
    for dis, h in h4.items():
        L.append(f"H4 ({dis}): NatureSwarm minus coordinator {h['mean']:+.1f} [{h['lo']:+.1f}, {h['hi']:+.1f}], "
                 f"Holm bootstrap {h['holm_boot']:.4f}, Holm t {h['holm_t']:.4f}: "
                 f"{'supported' if h['supported'] else 'not supported'}.")
    if "H5" in res:
        h = res["H5"]
        L.append(f"H5: coordinator minus NatureSwarm at 64 counties {h['mean']:+.1f} [{h['lo']:+.1f}, {h['hi']:+.1f}] "
                 f"(margin -10): {'supported' if h['supported'] else 'not supported'}.")
    L += ["", f"Spend: US${spend:.2f}.", ""]
    (OUT / f"main_summary_{tag}.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
