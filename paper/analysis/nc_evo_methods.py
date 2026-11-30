#!/usr/bin/env python3
"""Analysis of the search-methods study (registrations/evo_dev_protocol.md; registrations/prereg_evo_methods.md).

  python3 scripts/nc_evo_methods.py dev [--boot 10000]       # development summary (exploratory; the protocol's
                                                              # objective, per regime, ablation rows, costs)

The development objective (protocol section 5): J(m) = mean over R0, R1, R2 of J_r(m), J_r(m) = mean over the method's
development lines of its winner's mean fraction rescued on the regime's development evaluation seeds. A version beats
a baseline robustly when J(version) > J(baseline) and J_r(version) > J_r(baseline) in at least two of the three regimes,
both on the same lines.
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from natureswarm.rescueenv import evo_methods as M  # noqa: E402
from natureswarm.rescueenv import evo_regimes as E  # noqa: E402

OUT = ROOT / "experiments/nc/evo_methods"
BASELINES = ["A", "B", "C", "D", "E"]


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


# ----------------------------------------------------------------------------- loading
def lines(phase: str) -> dict:
    out = {}
    root = OUT / phase / "lines"
    for p in sorted(root.glob("*/*/line*.json")) if root.exists() else []:
        h = json.loads(p.read_text())
        out[(h["method"], h["regime"], h["line"])] = h
    return out


def evals(phase: str) -> dict:
    out = {}
    root = OUT / phase / "eval"
    for p in sorted(root.glob("*/*/line*.json")) if root.exists() else []:
        e = json.loads(p.read_text())
        out[(e["method"], e["regime"], e["line"])] = e
    return out


def ops(phase: str) -> dict:
    out = defaultdict(list)
    root = OUT / phase / "ops"
    for p in sorted(root.glob("*/*/line*.jsonl")) if root.exists() else []:
        m, r, ln = p.parts[-3], p.parts[-2], int(p.stem[4:])
        out[(m, r, ln)] = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return out


# ----------------------------------------------------------------------------- statistics
def boot_mean(v: np.ndarray, B: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    return v[idx].mean(axis=1)


def ci(v, B):
    v = np.asarray(v, float)
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    if len(v) == 1:
        return (float(v[0]), np.nan, np.nan)
    bs = boot_mean(v, B)
    return (float(v.mean()),) + tuple(float(x) for x in np.percentile(bs, [2.5, 97.5]))


def seed_means(EV: dict, method: str, regime: str, lines_: list, seeds: list) -> dict:
    """Per evaluation seed: the mean over the method's lines of its winners' scores (seeds every line has)."""
    rows = [EV[(method, regime, ln)]["scores"] for ln in lines_ if (method, regime, ln) in EV]
    if not rows:
        return {}
    return {s: float(np.mean([r[str(s)] for r in rows])) for s in seeds if all(str(s) in r for r in rows)}


def objective(EV: dict, method: str, lines_: list, regimes=None) -> dict:
    regimes = regimes or M.DEV_REGIMES
    out = {}
    for r in regimes:
        sm = seed_means(EV, method, r, lines_, M.DEV_EVAL_SEEDS[r])
        out[r] = float(np.mean(list(sm.values()))) if sm else np.nan
    out["J"] = float(np.mean([out[r] for r in regimes])) if all(np.isfinite(out[r]) for r in regimes) else np.nan
    return out


def pooled_diff(EV: dict, a: str, b: str, lines_: list, B: int, regimes=None) -> tuple:
    """J(a) - J(b) with a cluster bootstrap over evaluation seeds (R0 and R2 seeds resampled together: the same world
    instance; R1 separately): estimate, 95% interval."""
    regimes = regimes or M.DEV_REGIMES
    d = {}
    for r in regimes:
        sa = seed_means(EV, a, r, lines_, M.DEV_EVAL_SEEDS[r])
        sb = seed_means(EV, b, r, lines_, M.DEV_EVAL_SEEDS[r])
        d[r] = {s: sa[s] - sb[s] for s in sa if s in sb}
    if any(not d[r] for r in regimes):
        return (np.nan, np.nan, np.nan)
    est = float(np.mean([np.mean(list(d[r].values())) for r in regimes]))
    rng = np.random.default_rng(3)
    joint = sorted(set(d.get("R0", {})) | set(d.get("R2", {})))
    bs = []
    for _ in range(B):
        draw = rng.choice(joint, size=len(joint)) if joint else []
        vals = []
        for r in regimes:
            if r in ("R0", "R2"):
                vals.append(np.mean([d[r][s] for s in draw if s in d[r]]))
            else:
                ks = list(d[r])
                vals.append(np.mean([d[r][k] for k in rng.choice(ks, size=len(ks))]))
        bs.append(np.mean(vals))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, float(lo), float(hi)


# ----------------------------------------------------------------------------- costs
_COST = {}


def episode_cost(regime: str, key: str, seed) -> float:
    """List-price cost of a stored episode (this study's store, else the evolution study's)."""
    k = (regime, key, str(seed))
    if k not in _COST:
        c = 0.0
        for root in (OUT / "episodes", ROOT / "experiments/nc/evo_regimes/episodes"):
            p = root / "gemini-2.5-flash-lite" / regime / key / f"s{seed}.json"
            if p.exists():
                c = json.loads(p.read_text())["llm"]["cost_usd"]
                break
        _COST[k] = c
    return _COST[k]


def line_cost(h: dict) -> float:
    """List-price cost of the episodes a line used (each distinct design and seed once)."""
    seen = {(e["key"], s) for e in h["evals"] for s in e["scores"]}
    return float(sum(episode_cost(h["regime"], k, s) for k, s in seen))


def ops_cost(rows: list) -> tuple:
    return (float(sum(r.get("list_usd", 0.0) for r in rows)), len(rows),
            float(sum(r.get("api_usd", 0.0) for r in rows)))


# ----------------------------------------------------------------------------- development summary
def dev_summary(B: int = 10000) -> dict:
    H, EV, OP = lines("dev"), evals("dev"), ops("dev")
    methods = sorted({k[0] for k in EV}, key=lambda m: (m not in BASELINES, m))
    common = sorted({k[2] for k in EV})
    res = {"methods": {}, "lines": common}
    for m in methods:
        ls = sorted({k[2] for k in EV if k[0] == m})
        obj = objective(EV, m, ls)
        cost = sum(line_cost(h) for k, h in H.items() if k[0] == m)
        oc = [ops_cost(v) for k, v in OP.items() if k[0] == m]
        win = {f"{r}/{ln}": EV[(m, r, ln)]["key"] for (mm, r, ln) in EV if mm == m}
        res["methods"][m] = {"lines": ls, "objective": obj, "episode_list_usd": cost,
                             "operator_list_usd": sum(x[0] for x in oc), "operator_calls": sum(x[1] for x in oc),
                             "winners": win}
    base = {m: v for m, v in res["methods"].items() if m in BASELINES and np.isfinite(v["objective"]["J"])}
    if base:
        best = max(base, key=lambda m: base[m]["objective"]["J"])
        res["strongest_baseline"] = best
        for m, v in res["methods"].items():
            if m == best:
                continue
            ls = sorted(set(v["lines"]) & set(res["methods"][best]["lines"]))
            oa, ob = objective(EV, m, ls), objective(EV, best, ls)
            wins = sum(oa[r] > ob[r] for r in M.DEV_REGIMES)
            v["vs_strongest"] = {"lines": ls, "J": oa["J"] - ob["J"], "by_regime": {r: oa[r] - ob[r] for r in M.DEV_REGIMES},
                                 "regimes_ahead": int(wins), "robust": bool(oa["J"] > ob["J"] and wins >= 2),
                                 "ci": pooled_diff(EV, m, best, ls, B)}
    return res


def dev_markdown(res: dict) -> str:
    L = ["| method | lines | R0 | R1 | R2 | J | minus strongest baseline (J [95% CI]) | regimes ahead | robust | "
         "episode cost ($) | operator calls (cost $) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, v in res["methods"].items():
        o, vs = v["objective"], v.get("vs_strongest")
        lab = M.BASELINE_LABEL.get(m, m)
        L.append(f"| {m} {lab} | {','.join(map(str, v['lines']))} | {f3(o['R0'])} | {f3(o['R1'])} | {f3(o['R2'])} | "
                 f"{f3(o['J'])} | " + (f"{s3(vs['J'])} [{s3(vs['ci'][1])}, {s3(vs['ci'][2])}]" if vs else "(strongest)")
                 + f" | {vs['regimes_ahead'] if vs else '-'} | {('yes' if vs['robust'] else 'no') if vs else '-'} | "
                 f"{v['episode_list_usd']:.2f} | {v['operator_calls']} ({v['operator_list_usd']:.2f}) |")
    return "\n".join(L)


# ----------------------------------------------------------------------------- confirmation statistics
def stored_heldout(regime: str, key: str) -> dict:
    """Held-out scores of a design in the evolution study's store (R0-R2) or this study's (T and new designs)."""
    out = {}
    for s in M.HELDOUT_SEEDS[regime]:
        for root in (OUT / "episodes", ROOT / "experiments/nc/evo_regimes/episodes"):
            p = root / "gemini-2.5-flash-lite" / regime / key / f"s{s}.json"
            if p.exists():
                out[s] = json.loads(p.read_text())["result"]["score"]
                break
    return out


def heldout_means(EV: dict, method: str, regime: str, lines_: list) -> dict:
    """Per held-out seed, the mean over the method's lines of its winners' scores (seeds every line has)."""
    rows = [EV[(method, regime, ln)]["scores"] for ln in lines_ if (method, regime, ln) in EV]
    if not rows:
        return {}
    return {s: float(np.mean([r[str(s)] for r in rows])) for s in M.HELDOUT_SEEDS[regime]
            if all(str(s) in r for r in rows)}


def one_sided(v, B, margin: float = 0.0) -> dict:
    """Per-seed differences (+ margin): estimate, 95% bootstrap interval, one-sided p (a) bootstrap, (b) t test (> 0),
    as scripts/nc_evo_regimes.py one_sided."""
    from scipy import stats
    v = np.asarray(v, float) + margin
    est, lo, hi = ci(v, B)
    if len(v) < 2:
        return dict(n=len(v), est=est - margin, lo=lo - margin, hi=hi - margin, p_a=np.nan, p_b=np.nan, t=np.nan,
                    df=len(v) - 1, pos=int((v > 1e-9).sum()), neg=int((v < -1e-9).sum()))
    bs = boot_mean(v, B, seed=1)
    p_a = max(float((bs <= 0).mean()), 1.0 / B)
    sd = v.std(ddof=1)
    t = v.mean() / (sd / np.sqrt(len(v))) if sd > 0 else (np.inf if v.mean() > 0 else -np.inf if v.mean() < 0 else 0.0)
    p_b = float(stats.t.sf(t, len(v) - 1)) if sd > 0 else (0.0 if v.mean() > 0 else 1.0)
    return dict(n=len(v), est=est - margin, lo=lo - margin, hi=hi - margin, p_a=p_a, p_b=p_b, t=float(t),
                df=len(v) - 1, pos=int((v > 1e-9).sum()), neg=int((v < -1e-9).sum()))


def pooled_test(d: dict, B: int, margin: float = 0.0) -> dict:
    """Pooled over regimes (equal weights): d = {regime: {seed: per-seed difference}}. (a) cluster bootstrap over
    held-out seeds, R0 and R2 seeds resampled together (the same world instances), R1 separately; one-sided p = share
    of resampled statistics <= 0 (at least 1/B). (b) t test of the stratified mean: (2/3) mean of e_s = (d_R0,s +
    d_R2,s)/2 plus (1/3) mean of d_R1,s, standard error from the two strata, Welch-Satterthwaite degrees of freedom."""
    from scipy import stats
    regs = [r for r in M.DEV_REGIMES if d.get(r)]
    if regs != M.DEV_REGIMES:
        return dict(n=0, est=np.nan, lo=np.nan, hi=np.nan, p_a=np.nan, p_b=np.nan, t=np.nan, df=np.nan)
    joint = [s for s in M.HELDOUT_SEEDS["R0"] if s in d["R0"] and s in d["R2"]]
    r1 = [s for s in M.HELDOUT_SEEDS["R1"] if s in d["R1"]]
    e = np.array([(d["R0"][s] + d["R2"][s]) / 2 for s in joint]) + margin
    f = np.array([d["R1"][s] for s in r1]) + margin
    est = 2 / 3 * e.mean() + 1 / 3 * f.mean()
    rng = np.random.default_rng(5)
    bs = 2 / 3 * e[rng.integers(0, len(e), (B, len(e)))].mean(1) + 1 / 3 * f[rng.integers(0, len(f), (B, len(f)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p_a = max(float((bs <= 0).mean()), 1.0 / B)
    va, vb = (4 / 9) * e.var(ddof=1) / len(e), (1 / 9) * f.var(ddof=1) / len(f)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(e) - 1) + vb ** 2 / (len(f) - 1)) if se > 0 else np.inf
    t = est / se if se > 0 else np.inf * np.sign(est)
    p_b = float(stats.t.sf(t, df)) if se > 0 else (0.0 if est > 0 else 1.0)
    return dict(n=len(e) + len(f), est=float(est - margin), lo=float(lo - margin), hi=float(hi - margin), p_a=p_a,
                p_b=p_b, t=float(t), df=float(df))


def holm(ps: list) -> list:
    ps = [1.0 if (p is None or not np.isfinite(p)) else p for p in ps]
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [1.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def diffs_by_regime(EV: dict, a: str, b: str, lines_: list, regimes) -> dict:
    out = {}
    for r in regimes:
        ma, mb = heldout_means(EV, a, r, lines_), heldout_means(EV, b, r, lines_)
        out[r] = {s: ma[s] - mb[s] for s in ma if s in mb}
    return out


def best_so_far(h: dict) -> list:
    cur, out = -np.inf, []
    for e in h["evals"]:
        cur = max(cur, e["fitness"])
        out.append(cur)
    return out


# ----------------------------------------------------------------------------- confirmation report
RESULTS = ROOT / "experiments/RESULTS_NC.md"
HEAD = ("## Searching the design space of whole teams: a colony evolver against five search methods "
        "(development, then a pre-registered confirmation)")
ANCHOR_KEYS = {"coordinator": E.NAMED_KEY["coordinator"], "hand-made Mosaic": E.NAMED_KEY["mosaic"],
               "threshold drones": E.NAMED_KEY["threshold2"]}


def frozen() -> dict:
    p = OUT / "frozen.json"
    return json.loads(p.read_text()) if p.exists() else {}


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def pfmt(p):
    return "-" if p is None or not np.isfinite(p) else (f"{p:.4f}" if p >= 0.0001 else "<0.0001")


def conf_tests(EV: dict, fz: dict, B: int) -> list:
    ours, best = fz["frozen"], fz["strongest_baseline"]
    lines_ = list(range(fz.get("conf_lines", 4)))
    rows = []
    d1 = diffs_by_regime(EV, ours, best, lines_, M.DEV_REGIMES)
    rows.append(dict(test="P1", pred=f"colony evolver minus {best} ({M.BASELINE_LABEL[best]}), pooled R0-R2, > 0",
                     **pooled_test(d1, B)))
    if best != "A":
        d2 = diffs_by_regime(EV, ours, "A", lines_, M.DEV_REGIMES)
        rows.append(dict(test="P2", pred="colony evolver minus truncation evolution (A), pooled R0-R2, > 0",
                         **pooled_test(d2, B)))
    d3 = diffs_by_regime(EV, ours, best, lines_, ["T"])["T"]
    rows.append(dict(test="P3", pred=f"colony evolver minus {best} in T, > 0",
                     **one_sided([d3[s] for s in sorted(d3)], B)))
    ha, hb = holm([x["p_a"] for x in rows]), holm([x["p_b"] for x in rows])
    for x, a, b in zip(rows, ha, hb):
        x["holm_a"], x["holm_b"] = a, b
        x["verdict"] = ("supported" if a < 0.05 and b < 0.05 and x["est"] > 0 else "bootstrap only" if a < 0.05 else
                        "t test only" if b < 0.05 else "not supported")
    return rows


def conf_markdown(B: int = 10000, phase: str = "conf") -> tuple:
    fz = frozen()
    H, EV, OP = lines(phase), evals(phase), ops(phase)
    methods = [m for m in BASELINES if any(k[0] == m for k in EV)] + [fz["frozen"]]
    lines_ = list(range(fz.get("conf_lines", 4)))
    P = conf_tests(EV, fz, B)
    L = [HEAD, ""]
    L += [("Development protocol paper_nc/notes/evo_dev_protocol.md (committed 03:27 UTC on 2026-11-05, before any "
           "language-model call); confirmation pre-registered in paper_nc/notes/prereg_evo_methods.md (committed before "
           "any confirmation call). Code: rescueenv/evo_methods.py (baselines, the colony-evolver engine and versions, "
           "the transfer regime), scripts/nc_evo_methods_run.py (runner), scripts/nc_evo_methods.py (this analysis), "
           "tests/test_evo_methods.py; development log experiments/nc/evo_methods/dev_log.md; data in "
           "experiments/nc/evo_methods. Teams: Gemini 2.5 Flash-Lite (temperature 0.7); operator model of D, E and the "
           "colony evolver: Gemini 4 Argon. Every method searches the 161-design genome space of the evolution study "
           "with the same budget per line (5 generations of 10 evaluations on the generation's training seeds) from the "
           "same stratified start of each line; line winners are tested on the stored held-out seeds."), ""]
    L += dev_section(B) + [""]
    L += ["### Registered tests (confirmation)", "",
          "Units: held-out seeds; per seed, the mean over a method's line winners minus the same for the comparator. "
          "(a) cluster bootstrap (pooled: R0 and R2 seeds together, R1 separately), one-sided; (b) t test (pooled: "
          "stratified, Welch-Satterthwaite df). Holm within each method. Supported: both Holm-adjusted p < 0.05.", ""]
    L += md_table(["test", "prediction", "estimate [95% CI]", "p(a)", "Holm p(a)", "t", "df", "p(b)", "Holm p(b)",
                   "verdict"],
                  [[x["test"], x["pred"], f"{s3(x['est'])} [{s3(x['lo'])}, {s3(x['hi'])}]", pfmt(x["p_a"]),
                    pfmt(x["holm_a"]), f"{x['t']:.2f}" if np.isfinite(x["t"]) else "-",
                    f"{x['df']:.1f}" if np.isfinite(x["df"]) else "-", pfmt(x["p_b"]), pfmt(x["holm_b"]), x["verdict"]]
                   for x in P]) + [""]
    # held-out means per regime
    rows = []
    for m in methods:
        row = [f"{m} {M.BASELINE_LABEL.get(m, 'colony evolver')}"]
        for r in M.ALL_REGIMES:
            hm = heldout_means(EV, m, r, lines_)
            mm, lo, hi = ci(list(hm.values()), B)
            row.append(f"{f3(mm)} [{f3(lo)}, {f3(hi)}]" if hm else "-")
        rows.append(row)
    for lab, k in ANCHOR_KEYS.items():
        row = [f"anchor: {lab}"]
        for r in M.ALL_REGIMES:
            v = list(stored_heldout(r, k).values())
            mm, lo, hi = ci(v, B)
            row.append(f"{f3(mm)} [{f3(lo)}, {f3(hi)}]" if v else "-")
        rows.append(row)
    L += ["### Held-out fraction rescued by method and regime (mean over the line winners; 95% bootstrap interval over "
          "held-out seeds)", ""] + md_table(["method"] + [M.RLABEL[r] for r in M.ALL_REGIMES], rows) + [""]
    # pairwise (secondary)
    rows = []
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            d = diffs_by_regime(EV, a, b, lines_, M.DEV_REGIMES)
            t = pooled_test(d, B)
            dT = diffs_by_regime(EV, a, b, lines_, ["T"])["T"]
            tT = one_sided([dT[s] for s in sorted(dT)], B) if dT else None
            p2 = 2 * min(t["p_a"], 1 - t["p_a"]) if np.isfinite(t["p_a"]) else np.nan
            rows.append([f"{a} - {b}", f"{s3(t['est'])} [{s3(t['lo'])}, {s3(t['hi'])}]", pfmt(min(1.0, p2)),
                         f"{s3(tT['est'])} [{s3(tT['lo'])}, {s3(tT['hi'])}]" if tT else "-"])
    L += ["### Secondary: every pairwise difference (two-sided 95% intervals, uncorrected bootstrap p)", ""]
    L += md_table(["difference", "pooled R0-R2", "p (two-sided)", "T"], rows) + [""]
    # best-so-far AUC and cost
    rows = []
    for m in methods:
        for r in M.ALL_REGIMES:
            hs = [H[(m, r, ln)] for ln in lines_ if (m, r, ln) in H]
            if not hs:
                continue
            auc = np.mean([np.mean(best_so_far(h)) for h in hs])
            cost = np.mean([line_cost(h) for h in hs])
            oc = [ops_cost(OP.get((m, r, ln), [])) for ln in lines_]
            wins = [h["winner"]["genome"] for h in hs]
            con = sum(E.family(g) == "mosaic" and E.relevant(g)["mos_relay"] == "contact" for g in wins)
            fade = sum(E.family(g) == "mosaic" and E.relevant(g)["mos_fade"] > 0 for g in wins)
            rows.append([m, r, f3(auc), f"{cost:.2f}", f"{np.mean([x[0] for x in oc]):.2f} ({np.mean([x[1] for x in oc]):.0f})",
                         f"{con} / {fade} of {len(wins)}", "; ".join(E.label(g) for g in wins)])
    L += ["### Search: best-so-far area under the curve, cost per line, winners", "",
          "AUC: mean over the 50 evaluations of the best training fitness so far (mean over lines). Cost: list price of "
          "the episodes a line used (each distinct design and seed once) and of its operator-model calls (calls).", ""]
    L += md_table(["method", "regime", "best-so-far AUC", "episodes $ per line", "operator $ per line (calls)",
                   "winners with contact relay / fading", "winners"], rows) + [""]
    # best-so-far curves (table): mean best-so-far training fitness after 10, 20, 30, 40, 50 evaluations
    rows = []
    for m in methods:
        for r in M.ALL_REGIMES:
            hs = [H[(m, r, ln)] for ln in lines_ if (m, r, ln) in H]
            if hs:
                cur = np.mean([best_so_far(h) for h in hs], axis=0)
                rows.append([m, r] + [f3(cur[i - 1]) for i in (10, 20, 30, 40, 50)])
    L += ["Best-so-far training fitness against evaluations (mean over lines):", ""]
    L += md_table(["method", "regime", "10", "20", "30", "40", "50"], rows) + [""]
    # operator validity
    rows = []
    for m in methods:
        ev = [e for (mm, r, ln), h in H.items() if mm == m for e in h["events"] if e.get("kind") in
              ("design", "llm_child", "cultural")]
        if ev:
            rows.append([m, sum(e["attempts"] for e in ev), sum(len(e["duplicates"]) for e in ev),
                         sum(len(e["invalid"]) for e in ev), sum(e["unparsed"] for e in ev), sum(e["filled"] for e in ev)])
    if rows:
        L += ["Operator-model proposals (all confirmation lines): calls, duplicate designs re-asked, invalid genomes, "
              "unparseable replies, slots filled by mutation:", ""]
        L += md_table(["method", "calls", "duplicates", "invalid", "unparsed", "filled"], rows) + [""]
    L += niche_section(H) + [""]
    L += interpretation(P, fz) + [""]
    L += spend_section() + [""]
    return "\n".join(L), P


def dev_section(B: int) -> list:
    """Development results (exploratory): the protocol's objective for every baseline and version."""
    res = dev_summary(B)
    out = ["### Development (exploratory; development seeds only)", "",
           ("Lines 0 and 1 of each method in R0, R1 and R2 (training seeds 10000-19999), winners on the development "
            "evaluation seeds (500-509; R1 500-504). J: mean over the regimes of the winners' mean fraction rescued. "
            "Versions colony-v1 to v8 add nature-inspired mechanisms to the strongest baseline (experiments/nc/evo_methods/"
            "dev_log.md describes each and its ablation rows); 'robust' means ahead of the strongest baseline in J and in "
            "at least two of the three regimes."), ""]
    out += dev_markdown(res).split("\n")
    out += ["", f"Strongest baseline: {res.get('strongest_baseline')}. Frozen: {frozen().get('frozen')} "
            f"({frozen().get('why', '')})."]
    return out


INTERP = [
    ("P1 and P2 hold", "the frozen colony evolver beats both the strongest development baseline (the LLM designer) and "
                       "truncation evolution on held-out seeds of R0-R2: the nature-inspired mechanisms add to an LLM "
                       "designer's search"),
    ("P2 holds, P1 does not", "it beats truncation evolution but not detectably the LLM designer it is built on: its "
                              "gain over standard evolution is not shown to come from the added mechanisms"),
    ("P1 holds, P2 does not", "it beats the LLM designer but not detectably truncation evolution (reported as such; "
                              "the pairwise table shows where the designer and truncation evolution stand)"),
    ("neither holds", "no detectable advantage of the frozen method over the LLM designer or truncation evolution at "
                      "this budget; its development lead (which was not robust) did not replicate"),
]


def interpretation(P: list, fz: dict) -> list:
    held = {x["test"]: x["verdict"] == "supported" for x in P}
    p1, p2, p3 = held.get("P1", False), held.get("P2", held.get("P1", False)), held.get("P3", False)
    case = 0 if (p1 and p2) else 1 if p2 else 2 if p1 else 3
    out = ["### Registered interpretation", "",
           "Rule (pre-registration section 7): " + "; ".join(f"({i + 1}) {a}: {b}" for i, (a, b) in enumerate(INTERP))
           + ". Transfer: P3 holding means the advantage over the LLM designer extends to coupled districts (a regime "
             "never used in development); P3 not holding means no detectable advantage there.", "",
           f"Outcome: case {case + 1} ({INTERP[case][0]}): {INTERP[case][1]}. Transfer (P3): "
           + ("holds." if p3 else "does not hold.")]
    return out


def spend_section() -> list:
    import nc_evo_methods_run as R
    rows = R.ledger_rows()
    by = defaultdict(lambda: [0, 0.0, 0.0])
    for r in rows:
        if r.get("row") in ("episode", "operator", "failed_attempt"):
            k = (r.get("phase"), r["row"])
            by[k][0] += 1
            by[k][1] += float(r.get("api_usd", 0.0))
            by[k][2] += float(r.get("list_usd", 0.0) or 0.0)
    out = ["### Spend", "", "Ledger experiments/nc/evo_methods/spend.jsonl (live API spend; per process the larger of its "
           "rows and its client totals, so processes cut short by restarts are counted):", ""]
    out += md_table(["phase", "rows", "count", "API spend from rows ($)", "list price ($)"],
                    [[k[0], k[1], v[0], f"{v[1]:.2f}", f"{v[2]:.2f}"] for k, v in sorted(by.items())])
    out += ["", f"Total live API spend: development US${R.spent('dev'):.2f}, confirmation US${R.spent('conf'):.2f}, "
                f"study US${R.spent():.2f} (cap US$500)."]
    return out


def niche_section(H: dict) -> list:
    """Every evaluation of the regime (all methods, all lines), by niche: who decides x information reach x
    prompt-token bin; coverage of the reachable niches and the best design per niche (by mean training fitness of the
    design's evaluations in the niche); the organization check against the paper's conditional answer."""
    out = ["Niche map (MAP-Elites descriptors) of all confirmation evaluations, per regime: niches occupied of the 12 "
           "reachable (central designs reach the whole network only), and per organization (who decides x how far "
           "information travels) the design with the highest mean training fitness among designs evaluated at least "
           "three times in that niche (descriptive):", ""]
    rows = []
    for r in M.ALL_REGIMES:
        by = defaultdict(lambda: defaultdict(list))
        for (m, rr, ln), h in H.items():
            if rr != r:
                continue
            for e in h["evals"]:
                if e.get("niche"):
                    by[tuple(e["niche"])][e["key"]].append(e["fitness"])
        if not by:
            continue
        best = {}
        for nk, ks in by.items():                 # a design represents its niche only with at least 3 evaluations
            pool = {k: v for k, v in ks.items() if len(v) >= 3} or ks
            k = max(pool, key=lambda k: (np.mean(pool[k]), len(pool[k])))
            best[nk] = (float(np.mean(pool[k])), k, len(pool[k]))
        org = defaultdict(lambda: (-1.0, "", 0))
        for (who, reach_, _), v in best.items():
            if v[0] > org[(who, reach_)][0]:
                org[(who, reach_)] = v
        cen = max([v for (w, _), v in org.items() if w == "central"], default=(np.nan, "", 0))
        dec = max([v for (w, _), v in org.items() if w == "decentralized"], default=(np.nan, "", 0))
        agree = (cen[0] >= dec[0]) if r == "R0" else (dec[0] > cen[0])
        rows.append([M.RLABEL[r], f"{len(best)} of 12",
                     "; ".join(f"{w}/{rc}: {E.label(v[1])} {v[0]:.3f} (n={v[2]})" for (w, rc), v in sorted(org.items())),
                     f"{cen[0]:.3f} / {dec[0]:.3f}", "yes" if agree else "no"])
    out += md_table(["regime", "niches", "best design per organization (who decides / reach)",
                     "best central / best decentralized", "agrees with the conditional answer"], rows)
    return out


def append(md: str):
    text = RESULTS.read_text()                       # re-read just before appending
    if HEAD + "\n" in text:
        raise SystemExit(f"{HEAD} already in {RESULTS}")
    RESULTS.write_text(text.rstrip("\n") + "\n\n" + md.rstrip("\n") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dev", "conf"])
    ap.add_argument("--append", action="store_true", help="conf: append the section to experiments/RESULTS_NC.md")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    if a.cmd == "conf":
        md, _ = conf_markdown(a.boot)
        print(md)
        if a.append:
            append(md)
        return
    if a.cmd == "dev":
        res = dev_summary(a.boot)
        (OUT / "dev_summary.json").write_text(json.dumps(res, indent=1, default=float))
        print(dev_markdown(res))
        print("strongest baseline:", res.get("strongest_baseline"))


if __name__ == "__main__":
    main()
