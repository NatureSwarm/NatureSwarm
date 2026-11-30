#!/usr/bin/env python3
"""Analysis of E1 as registered in registrations/prereg_e1_onehop.md (episodes from scripts/nc_e1_onehop_run.py).

Prints the registered tests (H1, H3 with Holm within each method; H2 two-sided) and the secondary intervals, and writes
experiments/nc/e1_onehop/summary.json and summary.md.

  python3 scripts/nc_e1_onehop.py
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
import nc_e1_onehop_run as R  # noqa: E402

B = 10000
FAIL = ["rescue-basefail", "rescue-blackout", "rescue-misinfo"]
NAMES = {"hierarchy": "coordinator", "con-f10": "NatureSwarm, neighbour-only", "mosaic-11101-con-f10":
         "NatureSwarm, neighbour-only", "roost-v1": "NatureSwarm, team-wide"}
LABEL = {"rescue-clustered": "no failure", "rescue-basefail": "base silent", "rescue-blackout": "radio loss",
         "rescue-misinfo": "false reports"}


def load() -> dict:
    """{(part, mission, arm, model, seed): score}"""
    out = {}
    for part in ("A", "B"):
        for j in R.jobs(part):
            p = R.out_path(j, "main")
            if p.exists():
                out[j] = json.loads(p.read_text())
    return out


def cells(eps: dict, part: str, a: str, b: str, missions=None, models=None) -> list:
    """[(seed, a minus b)] over missions x models x seeds where both arms are stored"""
    out = []
    for j, r in eps.items():
        pt, m, arm, md, s = j
        if pt != part or arm != a or (missions and m not in missions) or (models and md not in models):
            continue
        k = (pt, m, b, md, s)
        if k in eps:
            out.append((s, r["score"] - eps[k]["score"]))
    return out


def boot(cs: list, seed: int = 0) -> dict:
    """cluster bootstrap over seeds; one-sided p (H: mean > 0) and two-sided p; t test on per-seed means"""
    if not cs:
        return {"n": 0}
    seeds = sorted({s for s, _ in cs})
    by = {s: np.array([d for t, d in cs if t == s]) for s in seeds}
    rng = np.random.default_rng(seed)
    means = np.empty(B)
    for i in range(B):
        pick = rng.choice(seeds, size=len(seeds), replace=True)
        v = np.concatenate([by[s] for s in pick])
        means[i] = v.mean()
    est = float(np.mean([d for _, d in cs]))
    p1 = max(float(np.mean(means <= 0)), 1 / B)
    p2 = min(1.0, 2 * min(max(float(np.mean(means <= 0)), 1 / B), max(float(np.mean(means >= 0)), 1 / B)))
    sm = np.array([by[s].mean() for s in seeds])
    t = stats.ttest_1samp(sm, 0.0)
    tp1 = float(t.pvalue / 2 if t.statistic > 0 else 1 - t.pvalue / 2)
    return {"n": len(cs), "seeds": len(seeds), "mean": est, "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)), "p_boot_1s": p1, "p_boot_2s": p2, "t": float(t.statistic),
            "df": len(seeds) - 1, "p_t_1s": tp1, "p_t_2s": float(t.pvalue),
            "above": int(sum(d > 0 for _, d in cs)), "below": int(sum(d < 0 for _, d in cs))}


def holm(ps: list) -> list:
    order = np.argsort(ps)
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def fmt(r: dict, pts=True) -> str:
    if not r or r.get("n", 0) == 0:
        return "-"
    k = 100 if pts else 1
    return f"{k * r['mean']:+.1f} [{k * r['lo']:+.1f}, {k * r['hi']:+.1f}]"


def main():
    eps = load()
    nA = sum(1 for j in eps if j[0] == "A")
    nB = sum(1 for j in eps if j[0] == "B")
    res = {"episodes": {"A": nA, "B": nB}}
    h1 = boot(cells(eps, "A", "con-f10", "hierarchy", FAIL))
    h3 = boot(cells(eps, "B", "mosaic-11101-con-f10", "hierarchy"))
    hb = holm([h1.get("p_boot_1s", 1), h3.get("p_boot_1s", 1)])
    ht = holm([h1.get("p_t_1s", 1), h3.get("p_t_1s", 1)])
    for h, i in ((h1, 0), (h3, 1)):
        h["holm_boot"], h["holm_t"] = hb[i], ht[i]
        h["supported"] = bool(h.get("n") and h["mean"] > 0 and hb[i] < 0.05 and ht[i] < 0.05)
    h2a = boot(cells(eps, "A", "con-f10", "roost-v1", FAIL))
    h2b = boot(cells(eps, "B", "mosaic-11101-con-f10", "roost-v1"))
    for h in (h2a, h2b):
        if h.get("n"):
            h["reading"] = ("about equal" if -0.05 <= h["lo"] and h["hi"] <= 0.05 else
                            ("neighbour-only higher" if h["lo"] > 0 else
                             ("team-wide higher" if h["hi"] < 0 else "not resolved")))
    res.update({"H1": h1, "H3": h3, "H2_A": h2a, "H2_B": h2b})
    # secondary
    sec = {}
    for m in ["rescue-clustered"] + FAIL:
        for arm in ("con-f10", "roost-v1"):
            sec[f"A|{m}|{arm}"] = boot(cells(eps, "A", arm, "hierarchy", [m]))
            for md in R.MODELS:
                sec[f"A|{m}|{arm}|{md}"] = boot(cells(eps, "A", arm, "hierarchy", [m], [md]))
    for n in (32, 64):
        ms = [f"rt-{w}-{n}" for w in ("clustered", "wildfire")]
        for arm in ("mosaic-11101-con-f10", "roost-v1"):
            sec[f"B|{n}|{arm}"] = boot(cells(eps, "B", arm, "hierarchy", ms))
    for md in R.MODELS:
        for arm in ("mosaic-11101-con-f10", "roost-v1"):
            sec[f"B|{md}|{arm}"] = boot(cells(eps, "B", arm, "hierarchy", None, [md]))
    # losses (no failure minus failure mission), per arm
    loss = {}
    for arm in R.A_ARMS:
        for m in FAIL:
            cs = []
            for md in R.MODELS:
                for s in R.A_SEEDS:
                    a, b = ("A", "rescue-clustered", arm, md, s), ("A", m, arm, md, s)
                    if a in eps and b in eps:
                        cs.append((s, eps[a]["score"] - eps[b]["score"]))
            loss[f"{arm}|{m}"] = boot(cs)
    # means and the manipulation check
    means = {}
    for j, r in eps.items():
        means.setdefault((j[0], j[1], j[2]), []).append(r["score"])
    waits = {}
    for j, r in eps.items():
        if j[0] == "B":
            w = ((r.get("result") or {}).get("realtime") or {}).get("wait_share")
            if w is not None:
                waits.setdefault(j[2], []).append(w)
    res.update({"secondary": sec, "loss": loss,
                "means": {"|".join(k): [float(np.mean(v)), len(v)] for k, v in means.items()},
                "wait_share": {k: float(np.mean(v)) for k, v in waits.items()}})
    out = R.OUT / "summary.json"
    out.write_text(json.dumps(res, indent=1))

    L = ["## E1: neighbour-only NatureSwarm in the failure missions and in real time (registered)", "",
         "Registration: paper_nc/notes/prereg_e1_onehop.md (committed before any episode). Runner "
         "scripts/nc_e1_onehop_run.py, analysis scripts/nc_e1_onehop.py, episodes experiments/nc/e1_onehop/{A,B}. "
         f"Episodes stored: Part A {nA} of 192, Part B {nB} of 96. Gemini API; Gemini 2.5 Flash-Lite and Gemini 3.1 "
         "Flash-Lite; new seeds (Part A 710-717, Part B 710-713). Differences in percentage points of victims rescued "
         "with 95% cluster-bootstrap intervals over seeds.", "",
         "### Registered tests", "",
         "| test | comparison | cells | estimate [95% CI] | above / below 0 | bootstrap p (Holm) | t p (Holm), df | verdict |",
         "|---|---|---|---|---|---|---|---|"]
    for name, h, txt in (("H1", h1, "Part A, three failure missions: neighbour-only NatureSwarm minus coordinator > 0"),
                         ("H3", h3, "Part B, real time, 32 and 64 drones: neighbour-only NatureSwarm minus coordinator > 0")):
        if h.get("n"):
            L.append(f"| {name} | {txt} | {h['n']} | {fmt(h)} | {h['above']} / {h['below']} | {h['p_boot_1s']:.4f} "
                     f"({h['holm_boot']:.4f}) | {h['p_t_1s']:.4f} ({h['holm_t']:.4f}), {h['df']} | "
                     f"{'supported' if h['supported'] else 'not supported'} |")
    for name, h, txt in (("H2", h2a, "Part A, failure missions: neighbour-only minus team-wide (two-sided)"),
                         ("H2", h2b, "Part B, real time: neighbour-only minus team-wide (two-sided)")):
        if h.get("n"):
            L.append(f"| {name} | {txt} | {h['n']} | {fmt(h)} | {h['above']} / {h['below']} | {h['p_boot_2s']:.4f} "
                     f"(two-sided) | {h['p_t_2s']:.4f}, {h['df']} | {h['reading']} |")
    L += ["", "### Part A: design minus coordinator by mission (both models; then per model)", "",
          "| mission | neighbour-only minus coordinator | team-wide minus coordinator | "
          + " | ".join(f"neighbour-only, {md}" for md in R.MODELS) + " |", "|---|---|---|" + "---|" * len(R.MODELS)]
    for m in ["rescue-clustered"] + FAIL:
        L.append(f"| {LABEL[m]} ({m}) | {fmt(sec[f'A|{m}|con-f10'])} | {fmt(sec[f'A|{m}|roost-v1'])} | "
                 + " | ".join(fmt(sec[f'A|{m}|con-f10|{md}']) for md in R.MODELS) + " |")
    L += ["", "### Part A: mean fraction rescued (episodes)", "", "| mission | " + " | ".join(NAMES[a] for a in R.A_ARMS)
          + " |", "|---|" + "---|" * len(R.A_ARMS)]
    for m in R.A_MISSIONS:
        row = []
        for a in R.A_ARMS:
            v = res["means"].get(f"A|{m}|{a}")
            row.append(f"{v[0]:.3f} ({v[1]})" if v else "-")
        L.append(f"| {m} | " + " | ".join(row) + " |")
    L += ["", "### Part A: loss under each failure (no failure minus failure mission, same model and seed)", "",
          "| arm | " + " | ".join(LABEL[m] for m in FAIL) + " |", "|---|" + "---|" * len(FAIL)]
    for a in R.A_ARMS:
        L.append(f"| {NAMES[a]} | " + " | ".join(fmt(loss[f'{a}|{m}']) for m in FAIL) + " |")
    L += ["", "### Part B: real time, design minus coordinator", "",
          "| cells | neighbour-only minus coordinator | team-wide minus coordinator |", "|---|---|---|"]
    for n in (32, 64):
        L.append(f"| {n} drones | {fmt(sec[f'B|{n}|mosaic-11101-con-f10'])} | {fmt(sec[f'B|{n}|roost-v1'])} |")
    for md in R.MODELS:
        L.append(f"| {md} | {fmt(sec[f'B|{md}|mosaic-11101-con-f10'])} | {fmt(sec[f'B|{md}|roost-v1'])} |")
    L += ["", "### Part B: mean fraction rescued (episodes) and the share of time drones waited", "",
          "| world | " + " | ".join(NAMES[a] for a in R.B_ARMS) + " |", "|---|" + "---|" * len(R.B_ARMS)]
    for m in R.B_MISSIONS:
        row = []
        for a in R.B_ARMS:
            v = res["means"].get(f"B|{m}|{a}")
            row.append(f"{v[0]:.3f} ({v[1]})" if v else "-")
        L.append(f"| {m} | " + " | ".join(row) + " |")
    L.append("")
    L.append("Share of drone time spent waiting (mean over episodes): " + "; ".join(
        f"{NAMES[a]} {res['wait_share'][a]:.3f}" for a in R.B_ARMS if a in res["wait_share"]) + ".")
    spend = R.spent()
    L += ["", f"API spend (ledger, smoke run included): US${spend:.2f} (cap US$25).", ""]
    (R.OUT / "summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
