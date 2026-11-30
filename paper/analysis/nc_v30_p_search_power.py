#!/usr/bin/env python3
"""Analysis of P-search-power (registrations/prereg_p-search-power.md): truncation evolution (A) against random search
with the same budget (B), more lines per condition, winners on the stored held-out seeds.

Units. Line pair (r, k): line k of A and line k of B in regime r (they share their training seeds). World instance:
a held-out seed; R0 and R2 use the same worlds (seeds 200-209, as in round 1), R1 its own (200-204). The difference
d[r, k, s] = held-out fraction rescued of A's line-k winner minus B's line-k winner on seed s. Estimand:
Delta = (1/3) sum_r mean_{k, s} d[r, k, s] (regimes weighted equally, as in round 1).

(a) Two-way cluster bootstrap over line pairs x world instances (10,000 resamples): line pairs resampled with
    replacement within each regime, world instances resampled with replacement (R0 and R2 with one draw, the same
    worlds; R1 separately), crossed. One-sided p = share of resampled Delta on the wrong side of the margin (at least
    1/B); percentile 95% interval.
(b) Linear mixed model, REML (statsmodels MixedLM): d ~ sum-coded regime (the intercept is Delta) + crossed random
    intercepts for line pair and world instance (all rows in one group, one variance component per factor, as in
    scripts/nc_robust_stats.py), t reference with G - 3 degrees of freedom, G the smaller number of clusters (line
    pairs or world instances), minus the two regime contrasts. Fallback, if no fit converges with a usable standard
    error: the t test of the stratified mean of line-pair means (Welch-Satterthwaite degrees of freedom).
Hypotheses (one-sided, margins in fraction rescued): H1 Delta > 0; H2 Delta < +0.03; H3 Delta > -0.03; H4 Delta < 0.
Holm over H1-H4 within each method. Supported: both Holm-adjusted p < 0.05 (estimate on the predicted side of the
margin); 'bootstrap only' / 'mixed model only' otherwise if one is.

  python3 scripts/nc_v30_p_search_power.py [--boot 10000] [--append]   # registered analysis + descriptive extras
  python3 scripts/nc_v30_p_search_power.py planted [--boot 4000]       # planted data (round-1 lines relabelled)
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from natureswarm.rescueenv import evo_methods as M  # noqa: E402
from natureswarm.rescueenv import evo_regimes as E  # noqa: E402

OUT = ROOT / "experiments/nc/v30/P-search-power"
ROUND1 = ROOT / "experiments/nc/evo_methods"
STORED = ROOT / "experiments/nc/evo_regimes/episodes/gemini-2.5-flash-lite"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
HEAD = "## P-search-power: more lines of truncation evolution and random search at equal budget (pre-registered)"
PHASE = "sp"
METHODS = ("A", "B")
LABEL = {"A": "truncation evolution", "B": "random search"}
REGIMES = list(M.DEV_REGIMES)
MARGIN = 0.03
HYP = [("H1", ">", 0.0, "truncation evolution minus random search > 0 (evolution beats random search)"),
       ("H2", "<", MARGIN, "truncation evolution minus random search < +0.03 (no advantage of 3 points or more)"),
       ("H3", ">", -MARGIN, "truncation evolution minus random search > -0.03 (no deficit of 3 points or more)"),
       ("H4", "<", 0.0, "truncation evolution minus random search < 0 (random search beats evolution)")]
CHECKPOINTS = [10, 20, 30, 40, 50]
ANCHORS = {"coordinator": E.NAMED_KEY["coordinator"], "hand-made Mosaic": E.NAMED_KEY["mosaic"],
           "threshold drones": E.NAMED_KEY["threshold2"]}


# ----------------------------------------------------------------------------- data
def load(root: Path, phase: str) -> tuple:
    H, EV = {}, {}
    for p in sorted((root / phase / "lines").glob("*/*/line*.json")):
        h = json.loads(p.read_text())
        if h["method"] in METHODS and h["regime"] in REGIMES:
            H[(h["method"], h["regime"], int(h["line"]))] = h
    for p in sorted((root / phase / "eval").glob("*/*/line*.json")):
        e = json.loads(p.read_text())
        if e["method"] in METHODS and e["regime"] in REGIMES:
            EV[(e["method"], e["regime"], int(e["line"]))] = e
    return H, EV


def complete_blocks(EV: dict) -> list:
    ks = sorted({k for _, _, k in EV})
    return [k for k in ks if all((m, r, k) in EV for m in METHODS for r in REGIMES)]


def matrices(EV: dict, lines: dict) -> dict:
    """Y[m][r]: array lines x held-out seeds of the winners' scores; lines[r] = the line indices used in regime r."""
    Y = {m: {} for m in METHODS}
    for m in METHODS:
        for r in REGIMES:
            Y[m][r] = np.array([[float(EV[(m, r, k)]["scores"][str(s)]) for s in M.HELDOUT_SEEDS[r]] for k in lines[r]])
    return Y


# ----------------------------------------------------------------------------- (a) two-way cluster bootstrap
def boot_stat(D: dict, B: int, seed: int = 7, chunk: int = 1000, regimes=None) -> np.ndarray:
    """Resampled Delta: line pairs within each regime, world instances crossed (R0 and R2 one draw)."""
    regimes = regimes or REGIMES
    rng = np.random.default_rng(seed)
    out = []
    n_joint = len(M.HELDOUT_SEEDS["R0"])
    for start in range(0, B, chunk):
        b = min(chunk, B - start)
        sj = rng.integers(0, n_joint, (b, n_joint))
        s1 = rng.integers(0, len(M.HELDOUT_SEEDS["R1"]), (b, len(M.HELDOUT_SEEDS["R1"])))
        acc = np.zeros(b)
        for r in regimes:
            d = D[r]
            li = rng.integers(0, d.shape[0], (b, d.shape[0]))
            si = s1 if r == "R1" else sj
            acc += d[li[:, :, None], si[:, None, :]].mean(axis=(1, 2))
        out.append(acc / len(regimes))
    return np.concatenate(out)


def p_boot(bs: np.ndarray, direction: str, margin: float) -> float:
    B = len(bs)
    share = (bs <= margin).mean() if direction == ">" else (bs >= margin).mean()
    return float(max(share, 1.0 / B))


# ----------------------------------------------------------------------------- (b) mixed model
def frame(D: dict, lines: dict, regimes=None):
    import pandas as pd
    rows = []
    for r in regimes or REGIMES:
        for i, k in enumerate(lines[r]):
            for j, s in enumerate(M.HELDOUT_SEEDS[r]):
                rows.append({"regime": r, "pair": f"{r}:{k}", "world": (f"R1:{s}" if r == "R1" else f"J:{s}"),
                             "diff": float(D[r][i, j])})
    return pd.DataFrame(rows)


def mixed(D: dict, lines: dict) -> dict:
    import statsmodels.formula.api as smf
    d = frame(D, lines)
    d["one"] = 1
    G = min(d.pair.nunique(), d.world.nunique())
    df = G - 3
    vc = {"pair": "0 + C(pair)", "world": "0 + C(world)"}
    fit, m = None, None
    if d["diff"].std() > 0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = smf.mixedlm("diff ~ C(regime, Sum)", d, groups="one", vc_formula=vc, re_formula="0")
            fits = []
            for method in ("lbfgs", "powell", "nm", "cg"):
                try:
                    f = m.fit(reml=True, method=method)
                except Exception:  # noqa: BLE001 - try the next optimizer
                    continue
                se = float(f.bse["Intercept"])
                if np.isfinite(se) and np.isfinite(f.llf) and 0 < se < 10 * d["diff"].std() + 1e-9:
                    fits.append(f)
            conv = [f for f in fits if f.converged] or fits
            fit = max(conv, key=lambda f: f.llf) if conv else None
    if fit is not None:
        names = list(m.exog_vc.names) if hasattr(m, "exog_vc") else list(vc)
        return {"model": "mixed", "est": float(fit.fe_params["Intercept"]), "se": float(fit.bse["Intercept"]),
                "df": int(df), "vc": {n: float(v) for n, v in zip(names, fit.vcomp)}, "resid": float(fit.scale),
                "converged": bool(fit.converged), "G": int(G)}
    # registered fallback: t test of the stratified mean of line-pair means
    means = {r: D[r].mean(axis=1) for r in REGIMES}
    est = float(np.mean([means[r].mean() for r in REGIMES]))
    v = [(1 / 9) * means[r].var(ddof=1) / len(means[r]) for r in REGIMES]
    se = float(np.sqrt(sum(v)))
    dfw = float(sum(v) ** 2 / sum(x ** 2 / (len(means[r]) - 1) for x, r in zip(v, REGIMES))) if se > 0 else np.inf
    return {"model": "fallback t test of line-pair means", "est": est, "se": se, "df": dfw, "G": int(G)}


def p_t(est: float, se: float, df: float, direction: str, margin: float) -> float:
    if not (se > 0 and np.isfinite(se)):
        ok = est > margin if direction == ">" else est < margin
        return 0.0 if ok else 1.0
    t = (est - margin) / se
    return float(stats.t.sf(t, df) if direction == ">" else stats.t.cdf(t, df))


def holm(ps: list) -> list:
    ps = [1.0 if (p is None or not np.isfinite(p)) else p for p in ps]
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [1.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def registered_tests(Y: dict, lines: dict, B: int) -> dict:
    D = {r: Y["A"][r] - Y["B"][r] for r in REGIMES}
    est = float(np.mean([D[r].mean() for r in REGIMES]))
    bs = boot_stat(D, B)
    lo, hi = (float(x) for x in np.percentile(bs, [2.5, 97.5]))
    lo90, hi90 = (float(x) for x in np.percentile(bs, [5, 95]))
    mm = mixed(D, lines)
    rows = []
    for name, direction, margin, text in HYP:
        rows.append({"test": name, "prediction": text, "direction": direction, "margin": margin,
                     "p_a": p_boot(bs, direction, margin), "p_b": p_t(mm["est"], mm["se"], mm["df"], direction, margin)})
    for x, a, b in zip(rows, holm([x["p_a"] for x in rows]), holm([x["p_b"] for x in rows])):
        x["holm_a"], x["holm_b"] = a, b
        side = (est > x["margin"]) if x["direction"] == ">" else (est < x["margin"])
        x["verdict"] = ("supported" if a < 0.05 and b < 0.05 and side else "bootstrap only" if a < 0.05 and side else
                        "mixed model only" if b < 0.05 and side else "not supported")
    return {"est": est, "lo": lo, "hi": hi, "lo90": lo90, "hi90": hi90, "boot_se": float(bs.std(ddof=1)),
            "mixed": mm, "tests": rows, "n_pairs": {r: len(lines[r]) for r in REGIMES},
            "n_worlds": len(M.HELDOUT_SEEDS["R0"]) + len(M.HELDOUT_SEEDS["R1"])}


def interpretation(T: dict) -> str:
    v = {x["test"]: x["verdict"] == "supported" for x in T["tests"]}
    if v["H1"]:
        return ("H1 holds: at this budget truncation evolution's line winners rescue more victims on held-out seeds "
                "than random search's; the paper may say evolution beat random search, with the estimate.")
    if v["H4"]:
        return ("H4 holds: random search's line winners rescue more victims on held-out seeds than truncation "
                "evolution's at the same budget; the paper must say random search did better, and that the designs "
                "the evolution lines found are not evidence for the evolutionary search itself.")
    if v["H2"] and v["H3"]:
        return ("H2 and H3 hold (neither H1 nor H4): the two methods are equivalent within 3 points; the paper may "
                "say random search with the same budget did as well as evolution, within 3 points.")
    if v["H2"]:
        return ("Only H2 holds: evolution's advantage over random search, if any, is below 3 points, but a deficit of "
                "3 points or more is not excluded; the paper may say evolution did not beat random search by 3 points "
                "or more, not that the two are equivalent.")
    if v["H3"]:
        return ("Only H3 holds: evolution is not 3 points or more worse than random search, but an advantage of 3 "
                "points or more is not excluded.")
    return "No hypothesis holds: the comparison stays inconclusive at this sample size; report the estimate and interval."


# ----------------------------------------------------------------------------- descriptive extras
def two_way_ci(D: dict, B: int, regimes) -> tuple:
    bs = boot_stat(D, B, seed=11, regimes=regimes)
    est = float(np.mean([D[r].mean() for r in regimes]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, float(lo), float(hi)


def best_so_far(h: dict) -> list:
    cur, out = -np.inf, []
    for e in h["evals"]:
        cur = max(cur, float(e["fitness"]))
        out.append(cur)
    return out


def line_ci(v: np.ndarray, B: int, seed: int = 3) -> tuple:
    v = np.asarray(v, float)
    if len(v) < 2:
        return float(v.mean()), np.nan, np.nan
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def stored_heldout(regime: str, key: str) -> dict:
    out = {}
    for s in M.HELDOUT_SEEDS[regime]:
        for root in (ROUND1 / "episodes/gemini-2.5-flash-lite", STORED):
            p = root / regime / key / f"s{s}.json"
            if p.exists():
                out[s] = json.loads(p.read_text())["result"]["score"]
                break
    return out


def descriptive(H: dict, EV: dict, lines: dict, B: int) -> dict:
    Y = matrices(EV, lines)
    res = {"per_regime": {}, "methods": {}, "curves": {}, "lines": [], "winners": {}, "anchors": {}}
    for r in REGIMES:
        D = {r: Y["A"][r] - Y["B"][r]}
        res["per_regime"][r] = two_way_ci(D, B, [r])
        for m in METHODS:
            res["methods"][(m, r)] = two_way_ci({r: Y[m][r]}, B, [r])
        for name, key in ANCHORS.items():
            sc = stored_heldout(r, key)
            res["anchors"][(name, r)] = float(np.mean(list(sc.values()))) if len(sc) == len(M.HELDOUT_SEEDS[r]) else np.nan
    for m in METHODS:
        res["methods"][(m, "pooled")] = two_way_ci({r: Y[m][r] for r in REGIMES}, B, REGIMES)
    # search curves: best-so-far training fitness after n evaluations, mean over lines with intervals over lines
    for r in REGIMES:
        for m in METHODS:
            C = np.array([best_so_far(H[(m, r, k)]) for k in lines[r]])
            res["curves"][(m, r)] = {n: line_ci(C[:, n - 1], B) for n in CHECKPOINTS}
            res["curves"][(m, r)]["auc"] = line_ci(C.mean(axis=1), B)
            dist = np.array([[len({e["key"] for e in H[(m, r, k)]["evals"][:n]}) for n in CHECKPOINTS] for k in lines[r]])
            res["curves"][(m, r)]["distinct"] = dist.mean(axis=0).tolist()
        CA = np.array([best_so_far(H[("A", r, k)]) for k in lines[r]])
        CB = np.array([best_so_far(H[("B", r, k)]) for k in lines[r]])
        res["curves"][("A-B", r)] = {n: line_ci(CA[:, n - 1] - CB[:, n - 1], B) for n in CHECKPOINTS}
        res["curves"][("A-B", r)]["auc"] = line_ci(CA.mean(1) - CB.mean(1), B)
    # lines and winners
    for r in REGIMES:
        for k in lines[r]:
            for m in METHODS:
                h, ev = H[(m, r, k)], EV[(m, r, k)]
                w = h["winner"]
                we = h["evals"][w["eval"]]
                res["lines"].append({"regime": r, "line": k, "method": m, "winner": w["key"], "rule": w["rule"],
                                     "family": E.family(we["genome"]), "central": bool(E.is_central(we["genome"])),
                                     "train_fitness": float(w["fitness"]),
                                     "heldout": float(np.mean([float(v) for v in ev["scores"].values()])),
                                     "distinct": len({e["key"] for e in h["evals"]}),
                                     "episodes": len({(e["key"], s) for e in h["evals"] for s in e["scores"]})})
    for m in METHODS:
        L = [x for x in res["lines"] if x["method"] == m]
        res["winners"][m] = {"n": len(L), "decentralized": sum(not x["central"] for x in L),
                             "contact_relay": sum("-con-" in x["winner"] for x in L),
                             "fading": sum(bool(re.search(r"-f(10|20)$", x["winner"])) for x in L),
                             "families": {f: sum(x["family"] == f for x in L) for f in sorted({x["family"] for x in L})},
                             "curse": float(np.mean([x["train_fitness"] - x["heldout"] for x in L])),
                             "distinct": float(np.mean([x["distinct"] for x in L]))}
    return res


def round1_style(Y: dict) -> dict:
    """Round 1's pooled test on these lines (descriptive): units are held-out seeds, each the mean over the lines'
    winners (conditional on the lines); R0 and R2 seeds resampled together."""
    d = {r: (Y["A"][r] - Y["B"][r]).mean(axis=0) for r in REGIMES}
    e = (d["R0"] + d["R2"]) / 2
    f = d["R1"]
    est = 2 / 3 * e.mean() + 1 / 3 * f.mean()
    rng = np.random.default_rng(5)
    B = 10000
    bs = 2 / 3 * e[rng.integers(0, len(e), (B, len(e)))].mean(1) + 1 / 3 * f[rng.integers(0, len(f), (B, len(f)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"est": float(est), "lo": float(lo), "hi": float(hi)}


# ----------------------------------------------------------------------------- spend
def spend() -> dict:
    import nc_v30_p_search_power_run as RUN
    import nc_evo_methods_run as R
    rows = R.ledger_rows(RUN.LEDGER)
    total = R.spent(PHASE, None, RUN.LEDGER)
    ep = [r for r in rows if r.get("row") == "episode" and r.get("lane") == RUN.LANE]
    by = {}
    for r in ep:
        parts = r.get("why", "").split("/")
        k = (parts[1], parts[2]) if len(parts) >= 4 else ("-", r.get("regime"))
        by[k] = by.get(k, 0.0) + float(r["api_usd"])
    return {"total": total, "cap": RUN.CAP, "hard": RUN.HARD, "episodes_run": len(ep),
            "calls": int(sum(r.get("calls", 0) for r in ep)), "api_calls": int(sum(r.get("api_calls", 0) for r in ep)),
            "by_block": RUN.block_spend(rows), "by_method_regime": {f"{a}|{b}": v for (a, b), v in by.items()},
            "connect": float(sum(r["api_usd"] for r in rows if r.get("row") == "episode" and r.get("lane") == "connect")),
            "failed_attempts": sum(1 for r in rows if r.get("row") == "failed_attempt"),
            "block_rows": [r for r in rows if r.get("row") in ("block_start", "block_end", "stop")],
            "routes": sorted({r.get("route") for r in rows if r.get("route") and r.get("lane") == RUN.LANE}),
            "heldout_reuse": heldout_reuse()}


def heldout_reuse() -> dict:
    """Winners' held-out (design, seed) entries read from the stored episodes of the evolution study or round 1 (the
    runner reads those before it would run one), and the others, whose episode this study ran."""
    ran = stored = 0
    for f in sorted((OUT / PHASE / "eval").glob("*/*/line*.json")):
        e = json.loads(f.read_text())
        st = stored_heldout(e["regime"], e["key"])
        for s in e["scores"]:
            if int(s) in st:
                stored += 1
            else:
                ran += 1
    return {"run_here": ran, "stored": stored}


# ----------------------------------------------------------------------------- report
def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def pf(p):
    return "-" if p is None or not np.isfinite(p) else (f"{p:.4f}" if p >= 0.0001 else "<0.0001")


def ci3(t):
    return f"{s3(t[0])} [{s3(t[1])}, {s3(t[2])}]"


def cif(t):
    return f"{f3(t[0])} [{f3(t[1])}, {f3(t[2])}]"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def analyse(H: dict, EV: dict, B: int, round1: tuple = None) -> dict:
    ks = complete_blocks(EV)
    lines = {r: ks for r in REGIMES}
    out = {"blocks": ks}
    if len(ks) < 2:
        out["testable"] = False
        return out
    out["testable"] = True
    Y = matrices(EV, lines)
    out["T"] = registered_tests(Y, lines, B)
    out["D"] = descriptive(H, EV, lines, B)
    out["round1_style"] = round1_style(Y)
    if round1 is not None:                          # pooled with round 1's lines 0-3 (already seen; descriptive)
        H1_, EV1 = round1
        k1 = complete_blocks(EV1)
        Yp = {m: {r: np.vstack([matrices(EV1, {q: k1 for q in REGIMES})[m][r], Y[m][r]]) for r in REGIMES}
              for m in METHODS}
        Dp = {r: Yp["A"][r] - Yp["B"][r] for r in REGIMES}
        out["pooled_round1"] = {"lines_per_regime": len(k1) + len(ks), "diff": two_way_ci(Dp, B, REGIMES),
                                "per_regime": {r: two_way_ci({r: Dp[r]}, B, [r]) for r in REGIMES},
                                "A": two_way_ci({r: Yp["A"][r] for r in REGIMES}, B, REGIMES),
                                "B": two_way_ci({r: Yp["B"][r] for r in REGIMES}, B, REGIMES)}
        out["round1_alone"] = two_way_ci({r: matrices(EV1, {q: k1 for q in REGIMES})["A"][r]
                                          - matrices(EV1, {q: k1 for q in REGIMES})["B"][r] for r in REGIMES}, B, REGIMES)
    return out


def markdown(res: dict, B: int, sp: dict = None) -> str:
    L = [HEAD, ""]
    L.append("Pre-registration: paper_nc/notes/prereg_p-search-power.md (committed before any episode). Runner: "
             "scripts/nc_v30_p_search_power_run.py (the round-1 search-methods code, unchanged, in a new phase 'sp' "
             "with fresh line starts and training seeds 120000-129999); analysis: scripts/nc_v30_p_search_power.py; "
             "data: experiments/nc/v30/P-search-power. Teams: Gemini 2.5 Flash-Lite. Each line: 5 generations of 10 "
             "evaluations (R0, R2: 5 training seeds per generation; R1: 1), A truncation evolution (winner: the best "
             "of the last generation), B random search (winner: the best evaluation); every line winner on the stored "
             "held-out seeds (R0, R2: 200-209, the same worlds; R1: 200-204).")
    L.append("")
    if not res.get("testable"):
        L.append(f"Complete blocks: {res['blocks']}. Fewer than two complete blocks: the registered tests are not "
                 "testable and nothing below is confirmatory.")
        return "\n".join(L)
    T, D = res["T"], res["D"]
    n = T["n_pairs"]["R0"]
    L.append(f"**Sample.** {n} complete blocks (lines {', '.join(map(str, res['blocks']))} of A and B in R0, R1 and R2): "
             f"{3 * n} line pairs, {6 * n} lines, {6 * n} winners re-run on {T['n_worlds']} held-out world instances.")
    L.append("")
    L.append("### Registered tests (H1-H4, Holm within each method)")
    L.append("")
    mm = T["mixed"]
    L.append(f"Delta = truncation evolution minus random search, held-out fraction rescued, regimes weighted equally: "
             f"**{s3(T['est'])}** (two-way cluster bootstrap over line pairs x world instances, 95% "
             f"[{s3(T['lo'])}, {s3(T['hi'])}], 90% [{s3(T['lo90'])}, {s3(T['hi90'])}]; {B} resamples). "
             f"{'Mixed model' if mm['model'] == 'mixed' else mm['model'].capitalize()}: {s3(mm['est'])} (SE {mm['se']:.4f}, "
             f"{mm['df']:.0f} df" + (f"; variance components line pair {mm['vc'].get('pair', np.nan):.5f}, world "
                                      f"{mm['vc'].get('world', np.nan):.5f}, residual {mm['resid']:.5f}"
                                      if mm['model'] == 'mixed' else "") + ").")
    L.append("")
    L += table(["test", "prediction", "p(a) bootstrap", "Holm p(a)", "p(b) mixed model", "Holm p(b)", "verdict"],
               [[x["test"], x["prediction"], pf(x["p_a"]), pf(x["holm_a"]), pf(x["p_b"]), pf(x["holm_b"]),
                 x["verdict"]] for x in T["tests"]])
    L.append("")
    L.append(f"**Registered interpretation.** {interpretation(T)}")
    L.append("")
    L.append("### Descriptive extras (not registered tests)")
    L.append("")
    L.append("Held-out fraction rescued by regime (mean over line winners; 95% two-way intervals over lines x world "
             "instances), with the stored anchors of the evolution study on the same seeds:")
    L.append("")
    rows = []
    for r in REGIMES:
        rows.append([M.RLABEL[r], cif(D["methods"][("A", r)]), cif(D["methods"][("B", r)]), ci3(D["per_regime"][r])]
                    + [f3(D["anchors"][(a, r)]) for a in ANCHORS])
    rows.append(["pooled (equal weights)", cif(D["methods"][("A", "pooled")]), cif(D["methods"][("B", "pooled")]),
                 ci3((T["est"], T["lo"], T["hi"]))] + ["-"] * len(ANCHORS))
    L += table(["regime", "A truncation evolution", "B random search", "A - B"] + list(ANCHORS), rows)
    L.append("")
    L.append("Search curves: best-so-far training fitness (mean over lines, 95% bootstrap interval over lines) after n "
             "evaluations, the A - B difference by line pair, and the mean number of distinct designs evaluated. "
             "Training fitness is a single noisy evaluation (5 seeds in R0 and R2, 1 in R1), so best-so-far curves "
             "rise with the number of distinct designs tried, not only with search quality.")
    L.append("")
    rows = []
    for r in REGIMES:
        for m in ("A", "B", "A-B"):
            c = D["curves"][(m, r)]
            fmt = ci3 if m == "A-B" else cif
            rows.append([r, m] + [fmt(c[n]) for n in CHECKPOINTS] + [fmt(c["auc"])]
                        + ([", ".join(f"{x:.1f}" for x in c["distinct"])] if m != "A-B" else ["-"]))
    L += table(["regime", "method"] + [f"n = {n}" for n in CHECKPOINTS] + ["mean over 50", "distinct designs at n"], rows)
    L.append("")
    L.append("Line winners:")
    L.append("")
    rows = []
    for x in D["lines"]:
        rows.append([x["regime"], x["line"], x["method"], x["winner"], x["family"], f3(x["train_fitness"]),
                     f3(x["heldout"]), x["distinct"], x["episodes"]])
    L += table(["regime", "line", "method", "winner", "family", "training fitness", "held-out", "distinct designs",
                "episodes"], rows)
    L.append("")
    W = D["winners"]
    L.append("Winners: " + "; ".join(
        f"{LABEL[m]} {W[m]['decentralized']} of {W[m]['n']} decentralized, {W[m]['contact_relay']} with neighbour-only "
        f"(contact) relay, {W[m]['fading']} with fading, families {W[m]['families']}, training fitness minus held-out "
        f"{s3(W[m]['curse'])} (the winner's optimism), {W[m]['distinct']:.1f} distinct designs per line"
        for m in METHODS) + ".")
    L.append("")
    r1 = res["round1_style"]
    L.append(f"Round 1's analysis on these lines (held-out seeds as units, conditional on the lines): A - B "
             f"{s3(r1['est'])} [{s3(r1['lo'])}, {s3(r1['hi'])}].")
    if "pooled_round1" in res:
        P = res["pooled_round1"]
        L.append(f"Pooled with round 1's lines 0-3 (those lines and their result were seen before this study, so this "
                 f"is descriptive): {P['lines_per_regime']} line pairs per regime, A - B {ci3(P['diff'])} (two-way); "
                 f"by regime " + ", ".join(f"{r} {ci3(P['per_regime'][r])}" for r in REGIMES)
                 + f"; A {cif(P['A'])}, B {cif(P['B'])}. Round 1's lines alone, same two-way method: "
                 f"{ci3(res['round1_alone'])}.")
    L.append("")
    if sp:
        L.append(f"**Spend.** US${sp['total']:.2f} of the US${sp['cap']:.0f} cap (hard limit US${sp['hard']:.2f}): "
                 f"{sp['episodes_run']} episodes finished ({sp['calls']} calls, {sp['api_calls']} paid in them); by block " + ", ".join(f"{k}: US${v:.2f}" for k, v in
                                                                       sorted(sp['by_block'].items()))
                 + f"; connectivity calls US${sp['connect']:.6f}; {sp['failed_attempts']} failed attempts retried; "
                 f"episodes on route {', '.join(sp['routes']) or 'google'}; winners' held-out (design, seed) entries: "
                 f"{sp['heldout_reuse']['run_here']} run here, {sp['heldout_reuse']['stored']} read from stored "
                 f"episodes of the evolution study or round 1.")
        L.append("")
    return "\n".join(L)


def jsonable(x):
    if isinstance(x, dict):
        return {(k if isinstance(k, str) else "|".join(map(str, k)) if isinstance(k, tuple) else str(k)): jsonable(v)
                for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def append_section(md: str):
    text = RESULTS.read_text() if RESULTS.exists() else ""
    if HEAD in text:
        i = text.index(HEAD)
        j = text.find("\n## ", i + len(HEAD))
        text = text[:i] + md.rstrip() + "\n" + (text[j:] if j >= 0 else "")
    else:
        text = text.rstrip() + "\n\n" + md.rstrip() + "\n"
    RESULTS.write_text(text)


# ----------------------------------------------------------------------------- planted data
def planted(B: int) -> dict:
    """Round 1's confirmation lines 0-3 of A and B as if they were this study's blocks 0-3, as stored, with B's
    winners copied to A (Delta = 0 exactly) and with +0.05 or -0.05 added to A's held-out scores."""
    H, EV = load(ROUND1, "conf")
    out = {}
    for name, f in [("as stored", None), ("A = B", "copy"), ("A + 0.05", 0.05), ("A - 0.05", -0.05)]:
        EVp = {}
        for (m, r, k), e in EV.items():
            e = json.loads(json.dumps(e))
            if m == "A" and f == "copy":
                e["scores"] = dict(EV[("B", r, k)]["scores"])
            elif m == "A" and isinstance(f, float):
                e["scores"] = {s: float(v) + f for s, v in e["scores"].items()}
            EVp[(m, r, k)] = e
        res = analyse(H, EVp, B)
        T = res["T"]
        out[name] = {"est": T["est"], "ci": [T["lo"], T["hi"]], "model": T["mixed"]["model"], "se_b": T["mixed"]["se"],
                     "df": T["mixed"]["df"], "boot_se": T["boot_se"],
                     "verdicts": {x["test"]: x["verdict"] for x in T["tests"]},
                     "holm_a": {x["test"]: x["holm_a"] for x in T["tests"]},
                     "holm_b": {x["test"]: x["holm_b"] for x in T["tests"]}}
        print(name, json.dumps(jsonable(out[name])), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="analyse", choices=["analyse", "planted"])
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--append", action="store_true")
    a = ap.parse_args()
    if a.cmd == "planted":
        res = planted(a.boot)
        (OUT / "planted.json").write_text(json.dumps(jsonable(res), indent=1))
        return
    H, EV = load(OUT, PHASE)
    res = analyse(H, EV, a.boot, round1=load(ROUND1, "conf"))
    sp = spend()
    md = markdown(res, a.boot, sp)
    (OUT / "results.json").write_text(json.dumps(jsonable(dict(res, spend=sp)), indent=1, default=str))
    (OUT / "summary.md").write_text("# P-search-power: summary\n\n" + md.split("\n", 1)[1].lstrip() + "\n")
    print(md)
    if a.append:
        append_section(md)


if __name__ == "__main__":
    main()
