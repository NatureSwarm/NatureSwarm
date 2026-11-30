#!/usr/bin/env python3
"""Analysis of round 2 of the search-methods study (registrations/evo_dev_protocol2.md, prereg_evo_methods2.md).

  python3 scripts/nc_evo_methods2.py dev [--boot 10000]          # development summary (exploratory): the objective
  python3 scripts/nc_evo_methods2.py conf [--append]              # confirmation: registered tests, report section

Development objective (protocol section 5): J_r(m) = mean over the method's lines of its winner's mean fraction rescued
on regime r's development evaluation seeds; J(m) = mean of J_H1, J_H2, J_H3. Target: J(version) - J(strongest
baseline) >= 0.02 and J_r(version) > J_r(strongest baseline) in at least 2 of the 3 regimes, on the same lines.

Confirmation statistics: units are held-out seeds; per seed, the mean over a method's line winners minus the same for
the comparator. Pooled over H1-H3 with equal regime weights: seed labels are shared by the regimes (H1 and H3 use
200-204, H2 200-209), so (a) resamples seed labels within the strata of labels present in the same regimes, and (b) is
the stratified t test (per-label contributions summed over the regimes a label appears in, each weighted by 1 / (3 x
seeds of its regime); the strata are independent; Welch-Satterthwaite degrees of freedom). Per regime (X): the
round-1 one-sided tests. Holm within each method over P1-P3.
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_evo_methods as AN  # noqa: E402  (round-1 helpers: ci, one_sided, holm, md_table, best_so_far, ops_cost)
from natureswarm.rescueenv import evo_methods as M  # noqa: E402
from natureswarm.rescueenv import evo_methods2 as M2  # noqa: E402
from natureswarm.rescueenv import evo_regimes as E  # noqa: E402

OUT = ROOT / "experiments/nc/evo_methods2"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
HEAD = ("## Harder regimes for the colony evolver: a metapopulation with niches against the LLM designer and island "
        "evolution (round 2: development, then a pre-registered confirmation)")
BASELINES = ["D", "E", "A"]
LABEL = dict(M.BASELINE_LABEL)
f3, s3, pfmt, md_table, ci, holm = AN.f3, AN.s3, AN.pfmt, AN.md_table, AN.ci, AN.holm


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
        out[(p.parts[-3], p.parts[-2], int(p.stem[4:]))] = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return out


_COST = {}


def episode_cost(regime, key, seed) -> float:
    k = (regime, key, str(seed))
    if k not in _COST:
        p = OUT / "episodes" / "gemini-2.5-flash-lite" / regime / key / f"s{seed}.json"
        _COST[k] = json.loads(p.read_text())["llm"]["cost_usd"] if p.exists() else 0.0
    return _COST[k]


def line_cost(h: dict) -> float:
    seen = {(e["key"], s) for e in h["evals"] for s in e["scores"]}
    return float(sum(episode_cost(h["regime"], k, s) for k, s in seen))


def stored_heldout(regime: str, key: str) -> dict:
    out = {}
    for s in M2.HELDOUT_SEEDS[regime]:
        p = OUT / "episodes" / "gemini-2.5-flash-lite" / regime / key / f"s{s}.json"
        if p.exists():
            out[s] = json.loads(p.read_text())["result"]["score"]
    return out


# ----------------------------------------------------------------------------- objective and tests
def seed_means(EV, method, regime, lines_, seeds) -> dict:
    rows = [EV[(method, regime, ln)]["scores"] for ln in lines_ if (method, regime, ln) in EV]
    if not rows:
        return {}
    return {s: float(np.mean([r[str(s)] for r in rows])) for s in seeds if all(str(s) in r for r in rows)}


def objective(EV, method, lines_, regimes=None, seeds=None) -> dict:
    regimes = regimes or M2.DEV_REGIMES
    seeds = seeds or M2.DEV_EVAL_SEEDS
    out = {}
    for r in regimes:
        sm = seed_means(EV, method, r, lines_, seeds[r])
        out[r] = float(np.mean(list(sm.values()))) if sm else np.nan
    out["J"] = float(np.mean([out[r] for r in regimes])) if all(np.isfinite(out[r]) for r in regimes) else np.nan
    return out


def diffs(EV, a, b, lines_, regimes, seeds) -> dict:
    out = {}
    for r in regimes:
        ma, mb = seed_means(EV, a, r, lines_, seeds[r]), seed_means(EV, b, r, lines_, seeds[r])
        out[r] = {s: ma[s] - mb[s] for s in ma if s in mb}
    return out


def pooled_test(d: dict, B: int, margin: float = 0.0) -> dict:
    """d = {regime: {seed: difference}}; estimate = mean over regimes of the regime means (+ margin). Strata: seed
    labels grouped by the set of regimes they appear in; per-label contribution c_s = sum over those regimes of
    d_r,s / (R n_r). (a) bootstrap resampling labels within strata; (b) stratified t test."""
    regs = [r for r in d if d[r]]
    if not regs:
        return dict(n=0, est=np.nan, lo=np.nan, hi=np.nan, p_a=np.nan, p_b=np.nan, t=np.nan, df=np.nan)
    Rn = len(regs)
    n_r = {r: len(d[r]) for r in regs}
    labels = sorted(set().union(*(set(d[r]) for r in regs)))
    strata = defaultdict(list)
    for s in labels:
        key = tuple(r for r in regs if s in d[r])
        strata[key].append(sum(d[r][s] / (Rn * n_r[r]) for r in key))
    est = sum(sum(v) for v in strata.values()) + margin
    rng = np.random.default_rng(7)
    bs = np.zeros(B)
    for v in strata.values():
        v = np.asarray(v, float)
        bs += len(v) * v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    bs += margin
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p_a = max(float((bs <= 0).mean()), 1.0 / B)
    var = 0.0
    dfn = 0.0
    for v in strata.values():
        v = np.asarray(v, float)
        if len(v) > 1:
            vk = len(v) * v.var(ddof=1)
            var += vk
            dfn += vk ** 2 / (len(v) - 1)
    se = np.sqrt(var)
    df = var ** 2 / dfn if dfn > 0 else np.inf
    t = est / se if se > 0 else (np.inf if est > 0 else -np.inf if est < 0 else 0.0)
    p_b = float(stats.t.sf(t, df)) if se > 0 else (0.0 if est > 0 else 1.0)
    n = sum(len(v) for v in strata.values())
    return dict(n=n, est=float(est - margin), lo=float(lo - margin), hi=float(hi - margin), p_a=p_a, p_b=p_b,
                t=float(t), df=float(df))


def frozen() -> dict:
    p = OUT / "frozen.json"
    return json.loads(p.read_text()) if p.exists() else {}


def conf_tests(EV, fz, B, lines_=None) -> list:
    ours, best = fz["frozen"], fz["strongest_baseline"]
    lines_ = lines_ if lines_ is not None else list(range(fz.get("conf_lines", 3)))
    regimes = fz.get("conf_regimes", M2.DEV_REGIMES)
    rows = []
    rows.append(dict(test="P1", pred=f"colony evolver minus {best} ({LABEL[best]}), pooled {'-'.join(regimes)}, > 0",
                     **pooled_test(diffs(EV, ours, best, lines_, regimes, M2.HELDOUT_SEEDS), B)))
    rows.append(dict(test="P2", pred="colony evolver minus A (truncation evolution), pooled, > 0",
                     **pooled_test(diffs(EV, ours, "A", lines_, regimes, M2.HELDOUT_SEEDS), B)))
    dX = diffs(EV, ours, best, lines_, [M2.TRANSFER], M2.HELDOUT_SEEDS)[M2.TRANSFER]
    rows.append(dict(test="P3", pred=f"colony evolver minus {best} in X (transfer), > 0",
                     **AN.one_sided([dX[s] for s in sorted(dX)], B)))
    ha, hb = holm([x["p_a"] for x in rows]), holm([x["p_b"] for x in rows])
    for x, a, b in zip(rows, ha, hb):
        x["holm_a"], x["holm_b"] = a, b
        x["verdict"] = ("supported" if a < 0.05 and b < 0.05 and x["est"] > 0 else "bootstrap only" if a < 0.05 else
                        "t test only" if b < 0.05 else "not supported")
    return rows


# ----------------------------------------------------------------------------- development summary
def dev_summary(B: int = 10000) -> dict:
    H, EV, OP = lines("dev2"), evals("dev2"), ops("dev2")
    methods = sorted({k[0] for k in EV}, key=lambda m: (m not in M.BASELINES, m))
    res = {"methods": {}}
    for m in methods:
        ls = sorted({k[2] for k in EV if k[0] == m and all((m, r, k[2]) in EV for r in M2.DEV_REGIMES)})
        obj = objective(EV, m, ls)
        res["methods"][m] = {"lines": ls, "objective": obj,
                             "episode_list_usd": sum(line_cost(h) for k, h in H.items() if k[0] == m),
                             "operator_list_usd": sum(AN.ops_cost(v)[0] for k, v in OP.items() if k[0] == m),
                             "operator_calls": sum(AN.ops_cost(v)[1] for k, v in OP.items() if k[0] == m),
                             "winners": {f"{r}/{ln}": EV[(m, r, ln)]["key"] for (mm, r, ln) in EV if mm == m}}
    base = {m: v for m, v in res["methods"].items() if m in M.BASELINES and np.isfinite(v["objective"]["J"])}
    if base:
        best = max(base, key=lambda m: base[m]["objective"]["J"])
        res["strongest_baseline"] = best
        for m, v in res["methods"].items():
            if m == best:
                continue
            ls = sorted(set(v["lines"]) & set(res["methods"][best]["lines"]))
            if not ls:
                continue
            oa, ob = objective(EV, m, ls), objective(EV, best, ls)
            wins = sum(oa[r] > ob[r] for r in M2.DEV_REGIMES)
            pt = pooled_test(diffs(EV, m, best, ls, M2.DEV_REGIMES, M2.DEV_EVAL_SEEDS), B)
            v["vs_strongest"] = {"lines": ls, "J": oa["J"] - ob["J"], "by_regime": {r: oa[r] - ob[r] for r in M2.DEV_REGIMES},
                                 "regimes_ahead": int(wins), "target": bool(oa["J"] - ob["J"] >= 0.02 and wins >= 2),
                                 "ci": (pt["est"], pt["lo"], pt["hi"])}
    return res


def dev_markdown(res: dict) -> str:
    L = ["| method | lines | H1 | H2 | H3 | J | minus strongest baseline (J [95% CI]) | regimes ahead | target met | "
         "episode cost ($) | operator calls (cost $) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, v in res["methods"].items():
        o, vs = v["objective"], v.get("vs_strongest")
        L.append(f"| {m} {LABEL.get(m, 'colony evolver')} | {','.join(map(str, v['lines']))} | {f3(o['H1'])} | "
                 f"{f3(o['H2'])} | {f3(o['H3'])} | {f3(o['J'])} | "
                 + (f"{s3(vs['J'])} [{s3(vs['ci'][1])}, {s3(vs['ci'][2])}]" if vs else
                    ("(strongest)" if m == res.get("strongest_baseline") else "-"))
                 + f" | {vs['regimes_ahead'] if vs else '-'} | {('yes' if vs['target'] else 'no') if vs else '-'} | "
                 f"{v['episode_list_usd']:.2f} | {v['operator_calls']} ({v['operator_list_usd']:.2f}) |")
    return "\n".join(L)


# ----------------------------------------------------------------------------- confirmation report
ANCHOR_KEYS = {"coordinator": E.NAMED_KEY["coordinator"], "hand-made Mosaic": E.NAMED_KEY["mosaic"],
               "threshold drones": E.NAMED_KEY["threshold2"]}
INTERP = [
    ("P1 and P2 hold", "the metapopulation colony evolver beats both the strongest LLM-guided baseline and truncation "
                       "evolution on held-out seeds of the harder regimes: migration between regimes, niches and the "
                       "life cycle add to an LLM designer's search where organization matters"),
    ("P2 holds, P1 does not", "it beats truncation evolution but not detectably the LLM-guided baseline it is built on; "
                              "the gain over standard evolution is not shown to come from the added mechanisms"),
    ("P1 holds, P2 does not", "it beats the LLM-guided baseline but not detectably truncation evolution (reported as such)"),
    ("neither holds", "no detectable advantage of the frozen method at this budget; its development lead did not replicate"),
]


def heldout_means(EV, method, regime, lines_) -> dict:
    return seed_means(EV, method, regime, lines_, M2.HELDOUT_SEEDS[regime])


def conf_markdown(B: int = 10000) -> tuple:
    fz = frozen()
    H, EV, OP = lines("conf2"), evals("conf2"), ops("conf2")
    ours = fz["frozen"]
    methods = [m for m in BASELINES if any(k[0] == m for k in EV)] + [ours]
    lines_ = list(range(fz.get("conf_lines", 3)))
    regimes = fz.get("conf_regimes", M2.DEV_REGIMES) + [M2.TRANSFER]
    P = conf_tests(EV, fz, B)
    L = [HEAD, "",
         ("Development protocol paper_nc/notes/evo_dev_protocol2.md (committed before any language-model call of round "
          "2); confirmation pre-registered in paper_nc/notes/prereg_evo_methods2.md (committed before any confirmation "
          "call). Code: rescueenv/evo_methods2.py (regimes, the metapopulation engine and versions; round 1's "
          "rescueenv/evo_methods.py unchanged for the baselines), scripts/nc_evo_methods2_run.py, scripts/nc_evo_methods2.py "
          "(this analysis), tests/test_evo_methods2.py; development log experiments/nc/evo_methods2/dev_log.md; data in "
          "experiments/nc/evo_methods2. Teams: Gemini 2.5 Flash-Lite; operator model: Gemini 4 Argon; both on Google's "
          "Gemini API. Regimes: " + "; ".join(M2.RLABEL[r] for r in M2.ALL_REGIMES) + ". Every method searches the "
          "161-design genome space with 5 generations of 10 evaluations per line and regime (deme) from the same "
          "stratified start of each line; winners are tested on held-out seeds (H1, H3: 200-204; H2, X: 200-209). Changes "
          "and deviations: section 10 of the pre-registration. Two container restarts (about 00:30 and 01:03 UTC) stopped "
          "the confirmation; it was resumed twice from the stored episodes and the cached calls, with no stored "
          "episode run again. In 5 of the 48 resumed operator logs one or more calls did not replay exactly (copies of "
          "one prompt sent at once had got different replies, and the cache keeps one): four lines of E and the frozen "
          "method's line 0 in H1 from generation 2, which from there took another path than before the stop."), ""]
    L += dev_section(B) + [""]
    L += ["### Registered tests (confirmation)", "",
          ("Units: held-out seeds; per seed, the mean over a method's line winners minus the same for the comparator. "
           "Pooled tests weight the regimes equally; (a) cluster bootstrap over seed labels within strata (labels shared "
           "by the regimes), one-sided; (b) stratified t test (Welch-Satterthwaite df); X: the round-1 per-regime tests. "
           "Holm within each method over P1-P3. Supported: both Holm-adjusted p < 0.05 and the estimate above 0."), ""]
    L += md_table(["test", "prediction", "seeds", "estimate [95% CI]", "p(a)", "Holm p(a)", "t", "df", "p(b)", "Holm p(b)",
                   "verdict"],
                  [[x["test"], x["pred"], x["n"], f"{s3(x['est'])} [{s3(x['lo'])}, {s3(x['hi'])}]", pfmt(x["p_a"]),
                    pfmt(x["holm_a"]), f"{x['t']:.2f}" if np.isfinite(x["t"]) else "-",
                    f"{x['df']:.1f}" if np.isfinite(x["df"]) else "-", pfmt(x["p_b"]), pfmt(x["holm_b"]), x["verdict"]]
                   for x in P]) + [""]
    rows = []
    for m in methods:
        row = [f"{m} {LABEL.get(m, 'colony evolver (metapopulation)')}"]
        for r in M2.ALL_REGIMES:
            hm = heldout_means(EV, m, r, lines_)
            mm, lo, hi = ci(list(hm.values()), B)
            row.append(f"{f3(mm)} [{f3(lo)}, {f3(hi)}]" if hm else "-")
        rows.append(row)
    for lab, k in ANCHOR_KEYS.items():
        row = [f"anchor: {lab}"]
        for r in M2.ALL_REGIMES:
            v = list(stored_heldout(r, k).values())
            mm, lo, hi = ci(v, B)
            row.append(f"{f3(mm)} [{f3(lo)}, {f3(hi)}]" if v else "-")
        rows.append(row)
    L += ["### Held-out fraction rescued by method and regime (mean over the line winners; 95% bootstrap interval over "
          "held-out seeds)", ""] + md_table(["method"] + [M2.RLABEL[r] for r in M2.ALL_REGIMES], rows) + [""]
    rows = []
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            t = pooled_test(diffs(EV, a, b, lines_, fz.get("conf_regimes", M2.DEV_REGIMES), M2.HELDOUT_SEEDS), B)
            dX = diffs(EV, a, b, lines_, [M2.TRANSFER], M2.HELDOUT_SEEDS)[M2.TRANSFER]
            tX = AN.one_sided([dX[s] for s in sorted(dX)], B) if dX else None
            p2 = min(1.0, 2 * min(t["p_a"], 1 - t["p_a"])) if np.isfinite(t["p_a"]) else np.nan
            rows.append([f"{a} - {b}", f"{s3(t['est'])} [{s3(t['lo'])}, {s3(t['hi'])}]", pfmt(p2),
                         f"{s3(tX['est'])} [{s3(tX['lo'])}, {s3(tX['hi'])}]" if tX else "-"])
    L += ["### Secondary: every pairwise difference (two-sided 95% intervals, uncorrected bootstrap p)", ""]
    L += md_table(["difference", "pooled development regimes", "p (two-sided)", "X"], rows) + [""]
    rows = []
    for m in methods:
        for r in M2.ALL_REGIMES:
            hs = [H[(m, r, ln)] for ln in lines_ if (m, r, ln) in H]
            if not hs:
                continue
            auc = np.mean([np.mean(AN.best_so_far(h)) for h in hs])
            cost = np.mean([line_cost(h) for h in hs])
            oc = [AN.ops_cost(OP.get((m, r, ln), [])) for ln in lines_]
            wins = [h["winner"]["genome"] for h in hs]
            con = sum(E.family(g) == "mosaic" and E.relevant(g)["mos_relay"] == "contact" for g in wins)
            fade = sum(E.family(g) == "mosaic" and E.relevant(g)["mos_fade"] > 0 for g in wins)
            mig = sum(1 for h in hs for ev in h["events"] if ev.get("kind") == "migrate")
            rows.append([m, r, f3(auc), f"{cost:.2f}", f"{np.mean([x[0] for x in oc]):.2f} ({np.mean([x[1] for x in oc]):.0f})",
                         f"{con} / {fade} of {len(wins)}", mig if mig else "-", "; ".join(E.label(g) for g in wins)])
    L += ["### Search: best-so-far area under the curve, cost per line, winners", "",
          "AUC: mean over the 50 evaluations of the best training fitness so far (mean over lines). Cost: list price of "
          "the episodes a line used (each distinct design and seed once) and of its operator-model calls (calls). "
          "Migrants: genomes received from another regime's deme (the metapopulation only).", ""]
    L += md_table(["method", "regime", "best-so-far AUC", "episodes $ per line", "operator $ per line (calls)",
                   "winners with contact relay / fading", "migrants", "winners"], rows) + [""]
    rows = []
    for m in methods:
        for r in M2.ALL_REGIMES:
            hs = [H[(m, r, ln)] for ln in lines_ if (m, r, ln) in H]
            if hs:
                cur = np.mean([AN.best_so_far(h) for h in hs], axis=0)
                rows.append([m, r] + [f3(cur[i - 1]) for i in (10, 20, 30, 40, 50)])
    L += ["Best-so-far training fitness against evaluations (mean over lines):", ""]
    L += md_table(["method", "regime", "10", "20", "30", "40", "50"], rows) + [""]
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
    L += interpretation(P) + [""]
    L += spend_section() + [""]
    return "\n".join(L), P


def dev_section(B: int) -> list:
    res = dev_summary(B)
    out = ["### Development (exploratory; development seeds only)", "",
           ("Lines 0 and 1 of the baselines D and E in H1, H2 and H3 (training seeds 40000-49999), winners on the "
            "development evaluation seeds (H1, H3: 500-504; H2: 500-509); versions colony2-v1 onwards are metapopulations "
            "over the three regimes (experiments/nc/evo_methods2/dev_log.md describes each and its ablation rows). J: "
            "mean over the regimes of the winners' mean fraction rescued. Target: J at least 0.02 above the strongest "
            "baseline and ahead in at least two of the three regimes, on the same lines."), ""]
    out += dev_markdown(res).split("\n")
    fz = frozen()
    out += ["", f"Strongest baseline: {res.get('strongest_baseline')}. Frozen: {fz.get('frozen')} ({fz.get('why', '')})."]
    return out


def niche_section(H: dict) -> list:
    out = ["Niche map (MAP-Elites descriptors) of all confirmation evaluations, per regime: niches occupied of the 12 "
           "reachable, and per organization the design with the highest mean training fitness among designs evaluated "
           "at least three times in it (descriptive):", ""]
    rows = []
    for r in M2.ALL_REGIMES:
        by = defaultdict(lambda: defaultdict(list))
        for (m, rr, ln), h in H.items():
            if rr == r:
                for e in h["evals"]:
                    if e.get("niche"):
                        by[tuple(e["niche"])][e["key"]].append(e["fitness"])
        if not by:
            continue
        org = {}
        for nk, ks in by.items():
            pool = {k: v for k, v in ks.items() if len(v) >= 3} or ks
            k = max(pool, key=lambda k: (np.mean(pool[k]), len(pool[k])))
            v = (float(np.mean(pool[k])), k, len(pool[k]))
            o = (nk[0], nk[1])
            if o not in org or v[0] > org[o][0]:
                org[o] = v
        cen = max([v for (w, _), v in org.items() if w == "central"], default=(np.nan, "", 0))
        dec = max([v for (w, _), v in org.items() if w == "decentralized"], default=(np.nan, "", 0))
        rows.append([M2.RLABEL[r], f"{len(by)} of 12",
                     "; ".join(f"{w}/{rc}: {E.label(v[1])} {v[0]:.3f} (n={v[2]})" for (w, rc), v in sorted(org.items())),
                     f"{cen[0]:.3f} / {dec[0]:.3f}", "yes" if dec[0] > cen[0] else "no"])
    out += md_table(["regime", "niches", "best design per organization (who decides / reach)",
                     "best central / best decentralized", "decentralized ahead"], rows)
    return out


def interpretation(P: list) -> list:
    held = {x["test"]: x["verdict"] == "supported" for x in P}
    p1, p2, p3 = held.get("P1", False), held.get("P2", False), held.get("P3", False)
    case = 0 if (p1 and p2) else 1 if p2 else 2 if p1 else 3
    return ["### Registered interpretation", "",
            "Rule (pre-registration section 7): " + "; ".join(f"({i + 1}) {a}: {b}" for i, (a, b) in enumerate(INTERP))
            + ". Transfer: P3 holding means the advantage over the strongest LLM-guided baseline extends to the wildfire "
              "world with the base silent, never used in development; not holding means no detectable advantage there.",
            "", f"Outcome: case {case + 1} ({INTERP[case][0]}): {INTERP[case][1]}. Transfer (P3): "
                + ("holds." if p3 else "does not hold.")]


def spend_section() -> list:
    import nc_evo_methods_run as R
    LED = OUT / "spend.jsonl"
    by = defaultdict(lambda: [0, 0.0, 0.0])
    for r in R.ledger_rows(LED):
        if r.get("row") in ("episode", "operator", "failed_attempt"):
            k = (r.get("phase"), "restart allowance" if "allowance" in str(r.get("proc", "")) else r["row"])
            by[k][0] += 1
            by[k][1] += float(r.get("api_usd", 0.0))
            by[k][2] += float(r.get("list_usd", 0.0) or 0.0)
    out = ["### Spend", "", "Ledger experiments/nc/evo_methods2/spend.jsonl (live API spend of round 2):", ""]
    out += md_table(["phase", "rows", "count", "API spend ($)", "list price ($)"],
                    [[k[0], k[1], v[0], f"{v[1]:.2f}", f"{v[2]:.2f}"] for k, v in sorted(by.items())])
    out += ["", f"Round 2: development US${R.spent('dev2', path=LED):.2f}, confirmation US${R.spent('conf2', path=LED):.2f}, "
                f"total US${R.spent(path=LED):.2f} (round cap US$190). Study total with round 1's US$306.71: "
                f"US${306.71 + R.spent(path=LED):.2f} (cap US$500). The restart allowances are estimates of calls the "
                f"ledger missed when the container stopped (pre-registration C2, C3)."]
    return out


def append(md: str):
    text = RESULTS.read_text()
    if HEAD + "\n" in text:
        raise SystemExit(f"{HEAD} already in {RESULTS}")
    RESULTS.write_text(text.rstrip("\n") + "\n\n" + md.rstrip("\n") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dev", "conf"])
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--append", action="store_true")
    a = ap.parse_args()
    if a.cmd == "dev":
        res = dev_summary(a.boot)
        (OUT / "dev_summary.json").write_text(json.dumps(res, indent=1, default=float))
        print(dev_markdown(res))
        print("strongest baseline:", res.get("strongest_baseline"))
    else:
        md, _ = conf_markdown(a.boot)
        print(md)
        if a.append:
            append(md)


if __name__ == "__main__":
    main()
