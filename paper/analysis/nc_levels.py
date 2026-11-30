#!/usr/bin/env python3
"""Analysis of the levels-of-selection study (registrations/prereg_levels_selection.md).

Reads the premise, evolution and held-out episodes and the spend ledger written by scripts/nc_levels_run.py, computes
the registered premise criteria, the measured social dilemma, phenotypes per gene, the primary tests P1-P4 (Welch and
exact permutation, or one-sample t and bootstrap for P4; Holm within each method), the secondary measures (S1-S12),
appends one section "## Levels of selection: natural, group and kin selection" at the end of experiments/RESULTS_NC.md
(re-read just before; append only) and draws paper_nc/figures/nat_fig_levels.pdf/png in the house style.

  python3 scripts/nc_levels.py --print --no-md --no-fig       # check
  python3 scripts/nc_levels.py                                # append the section and draw the figure
  python3 scripts/nc_levels.py --figure-only
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_levels_run as R  # noqa: E402
from natureswarm.rescueenv import levels as L  # noqa: E402

RESULTS = ROOT / "experiments/RESULTS_NC.md"
HEAD = "## Levels of selection: natural, group and kin selection"
MODEL, SECOND = R.MODEL, R.SECOND
MLABEL = {MODEL: "Gemini 2.5 Flash-Lite", SECOND: "gpt-oss 20B"}
REG = ["I", "G", "K", "R"]
RLAB = {"I": "I (individual)", "G": "G (group, mixed teams)", "K": "K (kin, clonal teams)", "R": "R (random)",
        "G25": "G25 (group, 25% migration)"}
GENE = ["share", "help", "relay"]
B = 10000


# ----------------------------------------------------------------------------- formatting
def f2(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.2f}"


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def pf(p):
    if p is None or not np.isfinite(p):
        return "-"
    return f"{p:.2g}" if p >= 0.001 else (f"{p:.1e}" if p > 0 else "0")


def ci_txt(m, lo, hi, d=3):
    fmt = f"{{:.{d}f}}"
    return f"{fmt.format(m)} [{fmt.format(lo)}, {fmt.format(hi)}]" if np.isfinite(lo) else fmt.format(m)


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |"
                                                                        for r in rows]


# ----------------------------------------------------------------------------- statistics
def boot_ci(v, b=2000, seed=0):
    v = np.asarray(v, float)
    if len(v) < 2:
        return (float(v.mean()) if len(v) else np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), size=(b, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def t_ci(v):
    v = np.asarray(v, float)
    n = len(v)
    if n < 2:
        return (float(v.mean()) if n else np.nan, np.nan, np.nan)
    h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return float(v.mean()), float(v.mean() - h), float(v.mean() + h)


def perm_p(x, y, sign):
    """Exact one-sided permutation p of sign * (mean x - mean y) over all splits of the pooled replicates."""
    pooled = list(x) + list(y)
    obs = sign * (np.mean(x) - np.mean(y))
    hits = tot = 0
    for idx in combinations(range(len(pooled)), len(x)):
        s = set(idx)
        a = [pooled[i] for i in idx]
        b = [pooled[i] for i in range(len(pooled)) if i not in s]
        hits += sign * (np.mean(a) - np.mean(b)) >= obs - 1e-12
        tot += 1
    return hits / tot


def welch(x, y, sign):
    """x - y with a Welch 95% interval; one-sided p for sign * (x - y) > 0; Hedges' g; exact permutation p."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = float(x.mean() - y.mean())
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    if se > 0:
        df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
        t = d / se
        p = float(stats.t.sf(sign * t, df))
        h = stats.t.ppf(0.975, df) * se
    else:
        df, t, h = np.nan, (np.inf if d else 0.0) * (1 if d >= 0 else -1), 0.0
        p = 0.0 if sign * d > 0 else 1.0
    sp = np.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
    g = d / sp * (1 - 3 / (4 * (len(x) + len(y)) - 9)) if sp > 0 else np.nan
    return {"est": d, "lo": d - h, "hi": d + h, "t": float(t), "df": float(df), "p_a": p, "p_b": perm_p(x, y, sign),
            "g": float(g), "n": (len(x), len(y)), "x": x.tolist(), "y": y.tolist()}


def one_sample(v, sign):
    """mean of v; one-sided p for sign * mean > 0: (a) t test, (b) bootstrap over units (share of resampled means at
    or beyond 0 against the prediction, at least 1/B)."""
    v = np.asarray(v, float)
    m, lo, hi = boot_ci(v, B, 3)
    sd = v.std(ddof=1)
    if sd > 0:
        t = v.mean() / (sd / np.sqrt(len(v)))
        p_a = float(stats.t.sf(sign * t, len(v) - 1))
    else:
        t, p_a = np.inf * np.sign(v.mean()), (0.0 if sign * v.mean() > 0 else 1.0)
    rng = np.random.default_rng(1)
    bs = v[rng.integers(0, len(v), size=(B, len(v)))].mean(axis=1)
    p_b = max(float((sign * bs <= 0).mean()), 1.0 / B)
    return {"est": float(m), "lo": lo, "hi": hi, "t": float(t), "df": len(v) - 1, "p_a": p_a, "p_b": p_b,
            "g": np.nan, "n": (len(v),), "x": v.tolist()}


def holm(ps):
    ps = [1.0 if (p is None or not np.isfinite(p)) else p for p in ps]
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [1.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def verdict(est, sign, pa, pb):
    if sign * est <= 0:
        return "not supported"
    if pa < 0.05 and pb < 0.05:
        return "supported"
    if pa < 0.05 or pb < 0.05:
        return "one method only"
    return "direction only"


def ols_cluster(X, y, groups):
    """OLS with CR1 cluster-robust standard errors; 95% t intervals with G - 1 df."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    XtX = np.linalg.pinv(X.T @ X)
    beta = XtX @ X.T @ y
    u = y - X @ beta
    n, k = X.shape
    gs = sorted(set(groups))
    meat = np.zeros((k, k))
    garr = np.asarray(groups)
    for g in gs:
        idx = garr == g
        s = X[idx].T @ u[idx]
        meat += np.outer(s, s)
    G = len(gs)
    V = XtX @ meat @ XtX * (G / (G - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(np.diag(V))
    h = stats.t.ppf(0.975, G - 1) * se
    return beta, se, beta - h, beta + h, G


def ols_hc1(X, y):
    X, y = np.asarray(X, float), np.asarray(y, float)
    XtX = np.linalg.pinv(X.T @ X)
    beta = XtX @ X.T @ y
    u = y - X @ beta
    n, k = X.shape
    V = XtX @ (X.T * u ** 2) @ X @ XtX * n / (n - k)
    se = np.sqrt(np.diag(V))
    h = stats.t.ppf(0.975, n - k) * se
    return beta, se, beta - h, beta + h


# ----------------------------------------------------------------------------- loading
def ep(model, mission, key, seed):
    p = R.ep_path(model, mission, key, seed)
    return json.loads(p.read_text()) if p.exists() else None


def coord_ep(model, mission, seed):
    p = R.coord_path(model, mission, seed)
    return json.loads(p.read_text()) if p.exists() else None


def histories(model, cand):
    out = {}
    for rg in REG + ["G25"]:
        for k in range(10):
            p = R.history_path(model, cand, rg, k)
            if p.exists():
                h = json.loads(p.read_text())
                if len(h["history"]) == L.GENERATIONS:
                    out[(rg, k)] = h
    return out


def drone_rows(rec, regime=None, gen=None):
    """One row per drone of an episode: genes, credit (both rules), per-drone counters, teammates' gene means."""
    lv = rec["result"]["levels"]
    gs = [tuple(g) for g in lv["genomes"]]
    n = len(gs)
    rows = []
    for i, g in enumerate(gs):
        others = [gs[j] for j in range(n) if j != i]
        rows.append({"g": g, "oth": [float(np.mean([o[k] for o in others])) for k in range(3)],
                     "split": lv["credit"]["split"][i], "first": lv["credit"]["first"][i],
                     "roost_credit": lv["credit_by_source"]["roost"][i],
                     **{k: v[i] for k, v in lv["per_drone"].items()}, "mission": rec["mission"],
                     "team": f"{rec['mission']}|{rec['key']}|{rec['seed']}", "score": rec["result"]["score"],
                     "regime": regime, "gen": gen})
    return rows


# ----------------------------------------------------------------------------- premise stage
def premise_block(model=MODEL):
    name, checks = R.chosen_candidate(model)
    out = {"chosen": name, "checks": {}, "first_rule": {}}
    for cn, st in checks.items():
        if st.get("complete"):
            out["checks"][cn] = st
            out["first_rule"][cn] = R.premise_stats(L.CANDIDATES[cn], model, rule="first")
    return out


def contextual(rows, rule="split", genes=(0, 1, 2)):
    """Credit on own genes and teammates' mean genes (mission effect), CR1 by team-episode (free genes only)."""
    X = [[1.0, float(r["mission"] == "rescue-wildfire")] + [float(r["g"][i]) for i in genes]
         + [r["oth"][i] for i in genes] for r in rows]
    y = [r[rule] for r in rows]
    beta, se, lo, hi, G = ols_cluster(X, y, [r["team"] for r in rows])
    names = ["const", "wildfire"] + [f"own {GENE[i]}" for i in genes] + [f"teammates {GENE[i]}" for i in genes]
    return {n: (b, l, h) for n, b, l, h in zip(names, beta, lo, hi)} | {"_clusters": G, "_n": len(rows)}


def team_level(recs):
    X, y = [], []
    for rec in recs:
        gs = rec["result"]["levels"]["genomes"]
        X.append([1.0, float(rec["mission"] == "rescue-wildfire")] + [float(np.mean([g[k] for g in gs])) for k in range(3)])
        y.append(rec["result"]["score"])
    beta, se, lo, hi = ols_hc1(X, y)
    names = ["const", "wildfire"] + [f"team {g}" for g in GENE]
    return {n: (b, l, h) for n, b, l, h in zip(names, beta, lo, hi)} | {"_n": len(y)}


def premise_records(model, cand_names):
    out = []
    for cn in cand_names:
        for lab, m, s, team, rec in R.load_premise(L.CANDIDATES[cn], model):
            if rec is not None:
                out.append((cn, lab, rec))
    return out


def phenotypes(prem):
    """Per gene: drones with the gene on and off (all premise episodes, de-duplicated), and on-drones by the number of
    teammates carrying it."""
    seen, rows = set(), []
    for cn, lab, rec in prem:
        k = (rec["mission"], rec["key"], rec["seed"])
        if k in seen:
            continue
        seen.add(k)
        rows += drone_rows(rec)
    out = {}
    for gi, gname in enumerate(GENE):
        on = [r for r in rows if r["g"][gi]]
        off = [r for r in rows if not r["g"][gi]]
        dose = defaultdict(list)
        for r in on:
            dose[int(round(r["oth"][gi] * 7))].append(r)
        out[gname] = {"on": on, "off": off, "dose": dict(dose)}
    return out, rows


def pheno_value(gname, rs):
    if not rs:
        return np.nan
    if gname == "share":
        return float(np.mean([r["reports"] for r in rs]))
    if gname == "help":
        shown = sum(r["calls_shown"] for r in rs)
        return sum(r["answered"] for r in rs) / shown if shown else np.nan
    return float(np.mean([r["relay_holds"] for r in rs]))


# ----------------------------------------------------------------------------- evolution
def final_coop(h, cand):
    return L.mean_cooperation([[tuple(g) for g in t] for t in h["next_population"]], cand)


def coop_traj(h, cand):
    return [x["mean_cooperation"] for x in h["history"]] + [final_coop(h, cand)]


def gene_traj(h):
    nxt = [[tuple(g) for g in t] for t in h["next_population"]]
    return [x["gene_freq"] for x in h["history"]] + [L.gene_freq(nxt)]


def score_traj(h):
    return [float(np.mean(x["team_score"])) for x in h["history"]]


def evo_episodes(model, h):
    """[(gen, team key, record)] of a run's evaluated generations."""
    out = []
    for x in h["history"]:
        for k in x["teams"]:
            rec = ep(model, x["mission"], k, x["seed"])
            if rec is not None:
                out.append((x["generation"], k, rec))
    return out


def within_slope(rec, cand, rule="split"):
    lv = rec["result"]["levels"]
    z = np.array([L.cooperation(g, cand) for g in lv["genomes"]], float)
    c = np.array(lv["credit"][rule], float)
    if z.var() == 0:
        return None
    return float(((z - z.mean()) * (c - c.mean())).sum() / ((z - z.mean()) ** 2).sum())


def p4_values(model, H, cand, reps, rule="split"):
    """Per replicate: mean within-team slope of credit on cooperation over the team-episodes of I, G and R (shared
    episodes once)."""
    out = {}
    for k in reps:
        seen, sl = set(), []
        for rg in ("I", "G", "R"):
            if (rg, k) not in H:
                continue
            for gen, key, rec in evo_episodes(model, H[(rg, k)]):
                ident = (rec["mission"], key, rec["seed"])
                if ident in seen:
                    continue
                seen.add(ident)
                s = within_slope(rec, cand, rule)
                if s is not None:
                    sl.append(s)
        if sl:
            out[k] = float(np.mean(sl))
    return out


def price_run(h, cand):
    z = lambda g: L.cooperation(g, cand)  # noqa: E731
    hist = h["history"]
    out = []
    for i, x in enumerate(hist):
        teams = [L.team_from_key(k) for k in x["teams"]]
        if i + 1 < len(hist):
            nxt, par = [L.team_from_key(k) for k in hist[i + 1]["teams"]], hist[i + 1]["parents_of_this"]
        else:
            nxt, par = [[tuple(g) for g in t] for t in h["next_population"]], h["next_parents"]
        par = [[tuple(p) for p in row] for row in par]
        out.append(L.price(teams, z, L.offspring_counts(par), nxt))
    return out


def credit_partition(model, h, cand):
    """Covariance of cooperation with credit, between teams (team means) and within teams, per unit of mean credit."""
    out = []
    for x in h["history"]:
        zs, cs = [], []
        for k, cr in zip(x["teams"], x["credit"]):
            zs.append([L.cooperation(g, cand) for g in L.team_from_key(k)])
            cs.append(cr)
        z, c = np.array(zs, float), np.array(cs, float)
        mc = c.mean()
        if mc <= 0:
            continue
        Z, C = z.mean(axis=1), c.mean(axis=1)
        out.append({"between": float(((Z - Z.mean()) * (C - C.mean())).mean() / mc),
                    "within": float((((z - Z[:, None]) * (c - C[:, None])).mean(axis=1)).mean() / mc)})
    return out


def heldout_score(model, cand, rg, k, extended=False, seeds_per_team=2):
    teams = R.final_population(model, cand, rg, k)
    if teams is None:
        return None
    cells = R.heldout_cells(teams, extended, seeds_per_team)
    vals = defaultdict(list)
    for m, s, t in cells:
        rec = ep(model, m, L.team_key(t), s)
        if rec is not None:
            vals[m].append(rec["result"]["score"])
    if sum(len(v) for v in vals.values()) < len(cells):
        return None
    return {m: float(np.mean(v)) for m, v in vals.items()} | {"all": float(np.mean([x for v in vals.values() for x in v]))}


def anchors(model, cand, extended=False, seeds=None):
    out = defaultdict(lambda: defaultdict(list))
    for lab, m, s, t in R.anchor_cells(L.CANDIDATES[cand], extended):
        if seeds is not None and s not in seeds:
            continue
        rec = coord_ep(model, m, s) if t is None else ep(model, m, L.team_key(t), s)
        if rec is not None:
            out[lab][m].append(rec["result"]["score"])
    return out


# ----------------------------------------------------------------------------- the section
def build(model=MODEL):
    ctx = {"model": model}
    md = [HEAD, ""]
    pre = premise_block(model)
    cname = pre["chosen"]
    ctx["premise"] = pre
    md += [("Pre-registered in paper_nc/notes/prereg_levels_selection.md (committed and pushed at 2026-11-03 23:00 UTC, "
            "commit 5c1348a, before any language-model episode); code rescueenv/levels.py, scripts/nc_levels_run.py, "
            "scripts/nc_levels.py; data experiments/nc/levels. Gemini 2.5 Flash-Lite, temperature 0.7, the per-call "
            "seed rule and the call cache. Each drone of a Mosaic team (roost-v1, frozen) carries three cooperative "
            "genes enforced in code: share (its own finds enter the record it passes on), help (it is shown calls for "
            "a second drone at trapped victims) and relay (it is offered relay duty). With every gene on the team is "
            "the hand-made Mosaic (16 stored episodes replay exactly from the cache). Individual credit: 1 per victim "
            "rescued on open ground, 0.5 to each of two rescuers of a trapped victim (robustness rule: 1 to the rescuer "
            "that arrived first). Team fitness: fraction of victims rescued. Regimes: I natural selection on individuals "
            "(binary tournaments among the 64 drones on credit, random team assembly), G group selection on mixed teams "
            "(tournaments among the 8 teams on team score, teams copied with 5% migration), K kin selection (clonal "
            "teams, tournaments on team score), R random (drift); mutation 0.02 per gene; 8 teams of 8 drones, 8 "
            "evaluated generations alternating rescue-clustered and rescue-wildfire, one shared world per generation "
            "and replicate; every gene starts at 0.5."), ""]

    # premise checks
    md += ["### Premise checks (pre-registered order C1, C2, C3; the first that passes is used)", ""]
    rows = []
    for cn, st in pre["checks"].items():
        fr = pre["first_rule"][cn]
        rd, rc = st["rare"].get("rare_defector"), st["rare"].get("rare_cooperator")
        rows.append([cn, L.CANDIDATES[cn].label, ci_txt(st["a"]["mean"], st["a"]["lo"], st["a"]["hi"]), pf(st["a"]["p"]),
                     ci_txt(st["b"]["mean"], st["b"]["lo"], st["b"]["hi"], 2), pf(st["b"]["p"]),
                     f"{fr['b']['mean']:+.2f} (p {pf(fr['b']['p'])})", f2(st["bc"]),
                     f"{rd['mean']:+.2f} [{rd['lo']:+.2f}, {rd['hi']:+.2f}]" if rd else "-",
                     f"{rc['mean']:+.2f} [{rc['lo']:+.2f}, {rc['hi']:+.2f}]" if rc else "-",
                     "passes" if st["passed"] else "fails"])
    md += md_table(["candidate", "free genes", "(a) team benefit, cooperative - selfish score [95% CI]", "(a) p",
                    "(b) individual cost, defector - cooperator credit [95% CI]", "(b) p", "(b), first-arrival rule",
                    "b/c (threshold 2)", "rare defector - its cooperative residents", "rare cooperator - its defecting residents",
                    "check"], rows)
    md += ["", f"Used for evolution: {cname}" + ("" if pre["checks"].get(cname, {}).get("passed") else
                                                    " (no candidate passed; the pre-registered fallback is the last candidate)")
           + ". Cells: both missions x premise seeds 0-11 (24); one-sided t tests over cells.", ""]
    if cname is None:
        return "\n".join(md), ctx
    cand = L.CANDIDATES[cname]
    prem = premise_records(model, list(pre["checks"]))
    # team score by number of cooperators (chosen candidate)
    comp = defaultdict(list)
    for cn, lab, rec in prem:
        if cn == cname:
            comp[lab].append(rec["result"]["score"])
    order = [("selfish", 0), ("rare_cooperator", 1), ("mixedA", 4), ("mixedB", 4), ("rare_defector", 7), ("coop", 8)]
    by_n = defaultdict(list)
    for lab, n in order:
        by_n[n] += comp.get(lab, [])
    ctx["dose_score"] = {n: boot_ci(v) for n, v in by_n.items() if v}
    md += ["Team score by the number of cooperators in the team (" + cname + ", premise cells; mean [95% bootstrap CI]): "
           + "; ".join(f"{n}: {ci_txt(*ctx['dose_score'][n])}" for n in sorted(ctx["dose_score"])) + ".", ""]

    # social dilemma
    rnd = [(cn, lab, rec) for cn, lab, rec in prem if lab.startswith("random")]
    if rnd:
        rows_r = [r for _, _, rec in rnd for r in drone_rows(rec)]
        cx = {rule: contextual(rows_r, rule) for rule in L.CREDIT_RULES}
        tl = team_level([rec for _, _, rec in rnd])
        ctx["contextual"] = cx
        md += ["### Measured social dilemma (contextual analysis, C1 randomized teams)", "",
               (f"OLS of a drone's credit on its own genes and its 7 teammates' mean genes, mission effect, CR1 errors "
                f"by team-episode ({cx['split']['_n']} drone-episodes in {cx['split']['_clusters']} team-episodes). A "
                "dilemma for a gene: own coefficient below 0 (cost to the actor) and teammates' coefficient above 0 "
                "(benefit to teammates). Team level: team score on the team-mean genes (HC1)."), ""]
        rows = []
        for gi, g in enumerate(GENE):
            o, t_ = cx["split"][f"own {g}"], cx["split"][f"teammates {g}"]
            o2, t2 = cx["first"][f"own {g}"], cx["first"][f"teammates {g}"]
            tm = tl[f"team {g}"]
            dil = ("clear" if o[2] < 0 and t_[1] > 0 else "in direction" if o[0] < 0 and t_[0] > 0 else "no")
            rows.append([g, f"{o[0]:+.2f} [{o[1]:+.2f}, {o[2]:+.2f}]", f"{t_[0]:+.2f} [{t_[1]:+.2f}, {t_[2]:+.2f}]",
                         f"{o2[0]:+.2f} / {t2[0]:+.2f}", f"{tm[0]:+.3f} [{tm[1]:+.3f}, {tm[2]:+.3f}]", dil])
        md += md_table(["gene", "own gene (credit) [95% CI]", "teammates' gene (credit) [95% CI]",
                        "own / teammates, first-arrival rule", "team-mean gene (team score) [95% CI]", "dilemma"], rows)
        md += [""]
    # rare mutants of every candidate checked
    md += ["Rare mutants (credit of the mutant minus the mean of its 7 residents; and minus the same slot in the pure "
           "resident team of the cell): " + "; ".join(
               f"{cn} {lab.replace('rare_', '')} {st['rare'][lab]['mean']:+.2f} [{st['rare'][lab]['lo']:+.2f}, "
               f"{st['rare'][lab]['hi']:+.2f}]" for cn, st in pre["checks"].items() for lab in ("rare_defector", "rare_cooperator")
               if lab in st["rare"]) + ".", ""]
    slot = []
    for cn in pre["checks"]:
        cc = L.CANDIDATES[cn]
        for lab, pure in (("rare_defector", "coop"), ("rare_cooperator", "selfish")):
            v = []
            for m in L.MISSIONS:
                for s in L.PREMISE_SEEDS:
                    j = s % 8
                    team = [L.cooperator(cc)] * 8 if pure == "coop" else [L.defector(cc)] * 8
                    mt = list(team)
                    mt[j] = L.defector(cc) if lab == "rare_defector" else L.cooperator(cc)
                    a, b = ep(model, m, L.team_key(mt), s), ep(model, m, L.team_key(team), s)
                    if a and b:
                        v.append(a["result"]["levels"]["credit"]["split"][j] - b["result"]["levels"]["credit"]["split"][j])
            if v:
                slot.append(f"{cn} {lab.replace('rare_', '')} vs the same slot as a resident {ci_txt(*t_ci(v), d=2)}")
    if slot:
        md += ["Counterfactual (same slot, same cell): " + "; ".join(slot) + ".", ""]

    # phenotypes
    ph, prow = phenotypes(prem)
    ctx["pheno"] = {g: {"on": pheno_value(g, d["on"]), "off": pheno_value(g, d["off"]),
                        "dose": {n: (pheno_value(g, rs), len(rs)) for n, rs in sorted(d["dose"].items())}}
                    for g, d in ph.items()}
    md += ["### The genes change behaviour (premise episodes, all candidates checked)", ""]
    rows = []
    unit = {"share": "own site reports entered into the record per drone-episode",
            "help": "calls answered per call shown", "relay": "relay holds per drone-episode"}
    for g in GENE:
        d = ctx["pheno"][g]
        rows.append([g, unit[g], f3(d["on"]), f3(d["off"]) if g != "help" else "not shown",
                     ", ".join(f"{n}: {f3(v)} ({c})" for n, (v, c) in d["dose"].items())])
    md += md_table(["gene", "phenotype", "gene on", "gene off", "gene on, by teammates carrying it (0-7): value (drone-episodes)"], rows)
    wh = [r["withheld"] for r in ph["share"]["off"]]
    hid = [r["hidden_calls"] + r["hidden_sites"] for r in ph["help"]["off"]]
    md += ["", f"Share-off drones kept {np.mean(wh):.2f} own observations per drone-episode out of the record; help-off "
           f"drones had {np.mean(hid):.2f} calls or called sites hidden per drone-episode; site choices taken from the "
           f"record per drone-episode: share on {np.mean([r['site_roost'] for r in ph['share']['on']]):.2f}, share off "
           f"{np.mean([r['site_roost'] for r in ph['share']['off']]):.2f}.", ""]

    # evolution
    H = histories(model, cname)
    reps = [k for k in L.REPLICATES if all((rg, k) in H for rg in REG)]
    ctx.update(H=H, cand=cname, reps=reps)
    if not reps:
        md += ["Evolution: no complete replicate yet.", ""]
        return "\n".join(md), ctx
    fc = {rg: [final_coop(H[(rg, k)], cand) for k in reps] for rg in REG + ["G25"] if all((rg, k) in H for k in reps)}
    hs = {rg: [heldout_score(model, cname, rg, k) for k in reps] for rg in REG + ["G25"]}
    hs = {rg: [x["all"] for x in v] for rg, v in hs.items() if v and all(x is not None for x in v)}
    p4 = p4_values(model, H, cand, reps)
    p4f = p4_values(model, H, cand, reps, "first")
    ctx.update(fc=fc, hs=hs, p4=p4)
    tests = []
    tests.append(("P1", "final mean cooperation, I - G", -1, welch(fc["I"], fc["G"], -1)))
    tests.append(("P2", "final mean cooperation, I - R", -1, welch(fc["I"], fc["R"], -1)))
    if "I" in hs and "G" in hs:
        tests.append(("P3", "held-out team score, I - G", -1, welch(hs["I"], hs["G"], -1)))
    if len(p4) == len(reps):
        tests.append(("P4", "within-team slope of credit on cooperation (I, G, R episodes)", -1,
                      one_sample(list(p4.values()), -1)))
    ha = holm([t[3]["p_a"] for t in tests])
    hb = holm([t[3]["p_b"] for t in tests])
    rows = []
    for (pid, lab, sign, r), a_, b_ in zip(tests, ha, hb):
        r["holm_a"], r["holm_b"], r["verdict"] = a_, b_, verdict(r["est"], sign, a_, b_)
        rows.append([pid, lab, f"{r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]", f2(r["g"]),
                     f"{r['t']:.2f} ({r['df']:.1f})", pf(r["p_a"]), pf(a_), pf(r["p_b"]), pf(b_), r["verdict"]])
    ctx["tests"] = tests
    md += [f"### Primary tests (replicates {reps[0]}-{reps[-1]} as units; one-sided; Holm over P1-P4 within each method)", "",
           ("Method (a): Welch t (P1-P3) or one-sample t (P4); method (b): exact permutation over the 252 splits "
            "(P1-P3) or bootstrap over replicates (P4, 10,000 resamples; liberal with 5 units). Supported = both "
            "Holm-adjusted p < 0.05 with the predicted sign."), ""]
    md += md_table(["prediction", "comparison", "estimate [95% CI]", "Hedges g", "t (df)", "p (a)", "Holm (a)", "p (b)",
                    "Holm (b)", "verdict"], rows)
    md += ["", "Per replicate: " + "; ".join(f"{rg} final cooperation {', '.join(f3(x) for x in fc[rg])}" for rg in fc)
           + ("; held-out score " + "; ".join(f"{rg} {', '.join(f3(x) for x in hs[rg])}" for rg in hs) if hs else "")
           + f"; P4 slopes (credit per unit of cooperation) {', '.join(s3(p4[k]) for k in reps if k in p4)}"
           + (f"; under the first-arrival rule {', '.join(s3(p4f[k]) for k in reps if k in p4f)}"
              f" (mean {np.mean(list(p4f.values())):+.3f})" if p4f else "") + ".", ""]

    # sensitivity (registered in section 8): every replicate run, 0-6
    reps_all = [k for k in range(10) if all((rg, k) in H for rg in REG)]
    if len(reps_all) > len(reps):
        fca = {rg: [final_coop(H[(rg, k)], cand) for k in reps_all] for rg in REG}
        hsa = {rg: [heldout_score(model, cname, rg, k) for k in reps_all] for rg in REG}
        hsa = {rg: [x["all"] for x in v] for rg, v in hsa.items() if all(x is not None for x in v)}
        p4a = p4_values(model, H, cand, reps_all)
        st = [("P1", welch(fca["I"], fca["G"], -1)), ("P2", welch(fca["I"], fca["R"], -1))]
        if "I" in hsa and "G" in hsa:
            st.append(("P3", welch(hsa["I"], hsa["G"], -1)))
        if len(p4a) == len(reps_all):
            st.append(("P4", one_sample(list(p4a.values()), -1)))
        ha2, hb2 = holm([r["p_a"] for _, r in st]), holm([r["p_b"] for _, r in st])
        rows = [[pid, f"{r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]", pf(r["p_a"]), pf(a2), pf(r["p_b"]), pf(b2),
                 verdict(r["est"], -1, a2, b2)] for (pid, r), a2, b2 in zip(st, ha2, hb2)]
        md += [f"Sensitivity (registered): P1-P4 with every replicate run ({reps_all[0]}-{reps_all[-1]}; exact "
               "permutation over all splits; Holm as above):", ""]
        md += md_table(["prediction", "estimate [95% CI]", "p (a)", "Holm (a)", "p (b)", "Holm (b)", "verdict"], rows)
        md += ["", "Replicates 5-6: final cooperation " + "; ".join(f"{rg} {', '.join(f3(x) for x in fca[rg][len(reps):])}"
                                                                  for rg in REG) + ".", ""]
        ctx["sensitivity"] = st

    # trajectories
    md += ["### Trajectories (mean over replicates)", ""]
    gens = list(range(L.GENERATIONS + 1))
    rows = []
    traj = {}
    for rg in REG + ["G25"]:
        ks = [k for k in reps if (rg, k) in H]
        if not ks:
            continue
        ct = np.array([coop_traj(H[(rg, k)], cand) for k in ks])
        st_ = np.array([score_traj(H[(rg, k)]) for k in ks])
        gt = np.array([gene_traj(H[(rg, k)]) for k in ks])
        traj[rg] = {"coop": ct, "score": st_, "genes": gt}
        rows.append([RLAB[rg], "cooperation"] + [f3(x) for x in ct.mean(axis=0)])
        rows.append(["", "team score"] + [f3(x) for x in st_.mean(axis=0)] + ["-"])
        for gi in cand.free:
            rows.append(["", f"{GENE[gi]} frequency"] + [f3(x) for x in gt[:, :, gi].mean(axis=0)])
    ctx["traj"] = traj
    md += md_table(["regime", "measure"] + [f"g{g}" for g in gens], rows)
    md += ["", "Generation 8 is the final population (after the eighth selection step; not evaluated in evolution). "
           "Missions: even generations rescue-clustered, odd rescue-wildfire.", ""]

    # held-out
    md += ["### Held-out team scores (frozen final populations)", ""]
    rows = []
    hdet = {}
    for rg in REG + ["G25"]:
        v = [heldout_score(model, cname, rg, k) for k in reps]
        if not v or any(x is None for x in v):
            continue
        hdet[rg] = v
        allv = [x["all"] for x in v]
        rows.append([RLAB[rg], ci_txt(*t_ci(allv)), ", ".join(f3(x) for x in allv),
                     f3(np.mean([x["rescue-clustered"] for x in v])), f3(np.mean([x["rescue-wildfire"] for x in v]))])
    an = anchors(model, cname)
    ctx["anchors"] = {lab: {m: boot_ci(v) for m, v in d.items()} | {"all": boot_ci([x for v in d.values() for x in v])}
                      for lab, d in an.items()}
    for lab, nm in (("coop", "pure cooperative (= hand-made Mosaic)"), ("selfish", "pure selfish"),
                    ("coordinator", "hand-made coordinator")):
        if lab in an and sum(len(v) for v in an[lab].values()) == 32:
            a = ctx["anchors"][lab]
            rows.append([f"anchor: {nm}", ci_txt(*a["all"]), "(32 cells; bootstrap CI over cells)",
                         f3(a["rescue-clustered"][0]), f3(a["rescue-wildfire"][0])])
    ctx["hdet"] = hdet
    md += md_table(["population", "held-out score, mean [95% CI over replicates]", "per replicate", "rescue-clustered",
                    "rescue-wildfire"], rows)
    md += ["", ("Each replicate: 8 teams, team j on seeds 200+j and 208+j of both missions (32 episodes; the same cells "
                "for every replicate). Anchors on the same 32 cells. The pure cooperative team is the hand-made Mosaic "
                "exactly; on rescue-clustered seeds 200-209 it and the coordinator replay the evolution study's stored "
                "episodes from the cache."), ""]
    # extended
    ext = {}
    for rg in REG + ["G25"]:
        v = [heldout_score(model, cname, rg, k, extended=True) for k in reps]
        if v and all(x is not None for x in v):
            ext[rg] = v
    if ext:
        ea = anchors(model, cname, extended=True)
        rows = []
        for rg, v in ext.items():
            rows.append([RLAB[rg]] + [ci_txt(*t_ci([x[m] for x in v])) for m in L.EXTENDED])
        for lab in ("coop", "selfish", "coordinator"):
            if lab in ea:
                rows.append([f"anchor: {dict(coop='all cooperative (Mosaic)', selfish='all selfish').get(lab, lab)}"] + [ci_txt(*boot_ci(ea[lab][m])) if ea[lab].get(m) else "-" for m in L.EXTENDED])
        md += ["Extended held-out worlds (S4): levels-fire3 (three ignitions, a fire geometry not seen in evolution), "
               "rescue-basefail (base silent ticks 15-44), rescue-scale16 (the population as 4 teams of 16):", ""]
        md += md_table(["population", "levels-fire3", "rescue-basefail", "rescue-scale16 (16 drones)"], rows)
        ig = []
        for m in L.EXTENDED:
            if "I" in ext and "G" in ext:
                w = welch([x[m] for x in ext["I"]], [x[m] for x in ext["G"]], -1)
                ig.append(f"{m} {w['est']:+.3f} [{w['lo']:+.3f}, {w['hi']:+.3f}] (Welch p {pf(w['p_a'])}, permutation "
                          f"p {pf(w['p_b'])})")
        md += ["", "I minus G per extended world (one-sided, unadjusted): " + "; ".join(ig) + ".", ""]
        ctx["ext"] = ext

    # secondary
    md += ["### Secondary measures", ""]
    sec = []
    for lab, a, b, meas, sign, src in (("S1", "K", "G", "final mean cooperation", 0, fc),
                                       ("S1", "K", "G", "held-out team score", 0, hs),
                                       ("S2", "G", "R", "final mean cooperation", 1, fc),
                                       ("S2", "K", "R", "final mean cooperation", 1, fc),
                                       ("S2", "G", "R", "held-out team score", 1, hs),
                                       ("S2", "K", "R", "held-out team score", 1, hs),
                                       ("S12", "G25", "G", "final mean cooperation", 0, fc),
                                       ("S12", "G25", "K", "final mean cooperation", 0, fc)):
        if a in src and b in src:
            if sign == 0:
                w1, w2 = welch(src[a], src[b], 1), welch(src[a], src[b], -1)
                pa, pb = min(1, 2 * min(w1["p_a"], w2["p_a"])), min(1, 2 * min(w1["p_b"], w2["p_b"]))
                w = w1
            else:
                w = welch(src[a], src[b], sign)
                pa, pb = w["p_a"], w["p_b"]
            sec.append([lab, f"{a} - {b}", meas, "two-sided" if sign == 0 else "one-sided, above",
                        f"{w['est']:+.3f} [{w['lo']:+.3f}, {w['hi']:+.3f}]", pf(pa), pf(pb)])
    md += md_table(["", "comparison", "measure", "test", "estimate [95% CI]", "Welch p", "permutation p"], sec)
    md += [""]
    # held-out against anchors
    if hs and "coop" in ctx["anchors"]:
        md += ["Held-out score of every regime minus the anchors (mean over replicates; anchors over the same cells): "
               + "; ".join(f"{rg} {np.mean(hs[rg]) - ctx['anchors']['coop']['all'][0]:+.3f} vs pure cooperative, "
                           f"{np.mean(hs[rg]) - ctx['anchors']['selfish']['all'][0]:+.3f} vs pure selfish"
                           for rg in hs if "selfish" in ctx["anchors"]) + ".", ""]
    # S6 gene order
    if "I" in traj:
        gt = traj["I"]["genes"].mean(axis=0)
        first = {}
        for gi in cand.free:
            below = [g for g in gens if gt[g, gi] < 0.4]
            first[GENE[gi]] = below[0] if below else None
        ctx["gene_first"] = first
        md += ["S6, which gene goes first under I (replicate-mean frequency, generation 0 to 8; first generation below "
               "0.4): " + "; ".join(f"{GENE[gi]} {gt[0, gi]:.3f} to {gt[-1, gi]:.3f} ({first[GENE[gi]] if first[GENE[gi]] is not None else 'never'})"
                                    for gi in cand.free) + ". Other regimes at generation 8: "
               + "; ".join(f"{rg} " + ", ".join(f"{GENE[gi]} {traj[rg]['genes'].mean(axis=0)[-1, gi]:.3f}" for gi in cand.free)
                           for rg in traj if rg != "I") + ".", ""]
    # exploratory (amendment A2): final frequency of each free gene by regime
    gfin = {rg: {GENE[gi]: [L.gene_freq([[tuple(g) for g in t] for t in H[(rg, k)]["next_population"]])[gi]
                            for k in reps] for gi in cand.free}
            for rg in REG + ["G25"] if all((rg, k) in H for k in reps)}
    ctx["gene_final"] = gfin
    ex_rows = []
    for gname in (GENE[gi] for gi in cand.free):
        for a_, b_ in (("I", "G"), ("I", "K"), ("I", "R"), ("K", "G")):
            if a_ in gfin and b_ in gfin:
                w1, w2 = welch(gfin[a_][gname], gfin[b_][gname], 1), welch(gfin[a_][gname], gfin[b_][gname], -1)
                ex_rows.append([gname, f"{a_} - {b_}", f"{w1['est']:+.3f} [{w1['lo']:+.3f}, {w1['hi']:+.3f}]",
                                pf(min(1, 2 * min(w1["p_a"], w2["p_a"]))), pf(min(1, 2 * min(w1["p_b"], w2["p_b"])))])
    md += ["Exploratory (added after the evolution results were seen; not pre-registered; amendment A2): final frequency "
           "of each free gene (generation 8), per replicate: " + "; ".join(
               f"{rg} " + ", ".join(f"{gname} {', '.join(f2(x) for x in v)}" for gname, v in d.items())
               for rg, d in gfin.items()) + ". Differences (two-sided, unadjusted):", ""]
    md += md_table(["gene", "comparison", "difference [95% CI]", "Welch p", "permutation p"], ex_rows)
    md += [""]
    # contextual in evolution episodes
    ev_rows, seen = [], set()
    for rg in ("I", "G", "R"):
        for k in reps:
            for gen, key, rec in evo_episodes(model, H[(rg, k)]):
                ident = (rec["mission"], key, rec["seed"])
                if ident in seen:
                    continue
                seen.add(ident)
                ev_rows += drone_rows(rec, rg, gen)
    if ev_rows:
        ce = contextual(ev_rows, genes=cand.free)
        ctx["contextual_evo"] = ce
        md += ["Contextual analysis in the evolution episodes of I, G and R (secondary; free genes; " + f"{ce['_n']} "
               f"drone-episodes, {ce['_clusters']} team-episodes): " + "; ".join(
                   f"{g} own {ce[f'own {g}'][0]:+.2f} [{ce[f'own {g}'][1]:+.2f}, {ce[f'own {g}'][2]:+.2f}], teammates "
                   f"{ce[f'teammates {g}'][0]:+.2f} [{ce[f'teammates {g}'][1]:+.2f}, {ce[f'teammates {g}'][2]:+.2f}]"
                   for g in (GENE[i] for i in cand.free)) + ".", ""]
    # S7 Price
    rows = []
    price = {}
    for rg in traj:
        ps = [p for k in reps if (rg, k) in H for p in price_run(H[(rg, k)], cand)]
        price[rg] = ps
        rows.append([RLAB[rg], s3(np.mean([p["dz"] for p in ps])), s3(np.mean([p["between"] for p in ps])),
                     s3(np.mean([p["within"] for p in ps])), s3(np.mean([p["transmission"] for p in ps])), len(ps)])
    ctx["price"] = price
    md += ["S7, Price partition of the change in mean cooperation per generation (realized offspring numbers; mean over "
           "generations and replicates):", ""]
    md += md_table(["regime", "change", "between-team selection", "within-team selection", "transmission (mutation, migration)",
                    "generation steps"], rows)
    cp = {rg: [p for k in reps for p in credit_partition(model, H[(rg, k)], cand)] for rg in ("I", "G", "R")}
    md += ["", "Covariance of cooperation with credit per unit of mean credit (the pressure individual selection acts on; "
           "mean over generations): " + "; ".join(
               f"{rg} between teams {np.mean([p['between'] for p in v]):+.4f}, within teams {np.mean([p['within'] for p in v]):+.4f}"
               for rg, v in cp.items() if v) + ".", ""]
    ctx["credit_partition"] = cp
    # S8 relatedness and variance
    rows = []
    for rg in traj:
        rel, vb, vw, sib = [], [], [], []
        for k in reps:
            h = H[(rg, k)]["history"]
            for x in h:
                for gi in cand.free:
                    v = x["variance"][gi]
                    if np.isfinite(v["relatedness"]):
                        rel.append(v["relatedness"])
                    vb.append(v["between"])
                    vw.append(v["within"])
                if x["parents_of_this"]:
                    sib.append(L.sibling_share([[tuple(p) for p in row] for row in x["parents_of_this"]]))
        rel_last = [H[(rg, k)]["history"][-1]["variance"][gi]["relatedness"] for k in reps for gi in cand.free]
        rows.append([RLAB[rg], f3(np.mean(vb)), f3(np.mean(vw)), f3(np.nanmean(rel)), f3(np.nanmean(rel_last)), f3(np.mean(sib))])
    md += ["S8, genetic structure (mean over free genes, generations and replicates):", ""]
    md += md_table(["regime", "between-team variance", "within-team variance", "regression relatedness",
                    "relatedness, generation 7", "pedigree relatedness (teammates from the same parent)"], rows)
    md += [""]
    # S9 Gini, S10 exploitation, S11 information
    gin, rep_, tok = defaultdict(list), defaultdict(list), defaultdict(list)
    expl = defaultdict(list)
    for rg in traj:
        for k in reps:
            for gen, key, rec in evo_episodes(model, H[(rg, k)]):
                lv = rec["result"]["levels"]
                gin[rg].append(L.gini(lv["credit"]["split"]))
                rep_[rg].append(sum(lv["per_drone"]["reports"]))
                tok[rg].append(rec["llm"]["prompt_tokens"] / max(1, rec["llm"]["calls"]))
                if len({tuple(g)[0] for g in lv["genomes"]}) == 2:
                    for i, g in enumerate(lv["genomes"]):
                        expl[g[0]].append((lv["credit_by_source"]["roost"][i], lv["credit"]["split"][i],
                                           lv["per_drone"]["site_roost"][i]))
    md += ["S9 to S11, by regime (team-episodes of evolution): " + "; ".join(
        f"{RLAB[rg]}: Gini of credit {np.mean(gin[rg]):.3f}, reports entered into records {np.mean(rep_[rg]):.1f} per "
        f"team-episode, prompt tokens per drone call {np.mean(tok[rg]):.0f}" for rg in traj) + ".", ""]
    if expl:
        def ex(v):
            a = np.array(v, float)
            return f"credit from record sites {a[:, 0].mean():.2f} of {a[:, 1].mean():.2f}, record-site choices {a[:, 2].mean():.2f}"
        md += [f"S10, exploitation in teams mixed for share (per drone-episode): sharers {ex(expl[1])}; non-sharers {ex(expl[0])}.", ""]
    ctx.update(gini=gin, reports=rep_, tokens=tok)

    # gpt-oss replication
    H2 = histories(SECOND, cname)
    reps2 = [k for k in range(3) if all((rg, k) in H2 for rg in REG)]
    if reps2:
        rows = []
        for rg in REG:
            fc2 = [final_coop(H2[(rg, k)], cand) for k in reps2]
            hv = [heldout_score(SECOND, cname, rg, k, seeds_per_team=1) for k in reps2]
            rows.append([RLAB[rg], ", ".join(f3(x) for x in fc2), f3(np.mean(fc2)),
                         ", ".join(f3(x["all"]) for x in hv) if all(hv) else "-"])
        an2 = anchors(SECOND, cname, seeds=set(L.HELDOUT_SEEDS[:8]))
        for lab, nm in (("coop", "anchor: all cooperative (Mosaic)"), ("selfish", "anchor: all selfish"),
                        ("coordinator", "anchor: coordinator")):
            v = [x for xs in an2.get(lab, {}).values() for x in xs]
            if len(v) == 16:
                rows.append([nm, "-", "-", ci_txt(*boot_ci(v))])
        md += [f"### Descriptive replication with gpt-oss 20B (replicates {reps2[0]}-{reps2[-1]}; no tests)", ""]
        md += md_table(["regime", "final cooperation per replicate", "mean", "held-out score per replicate (16 cells)"], rows)
        md += ["", "Held-out: team j on seed 200+j of both missions (16 cells per replicate); anchors on the same 16 cells "
               "(mean [95% bootstrap CI over cells])."]
        gf2 = {rg: {GENE[gi]: [L.gene_freq([[tuple(g) for g in t] for t in H2[(rg, k)]["next_population"]])[gi]
                               for k in reps2] for gi in cand.free} for rg in REG}
        md += ["Final gene frequencies (gpt-oss 20B): " + "; ".join(
            f"{rg} " + ", ".join(f"{g} {np.mean(v):.2f}" for g, v in d.items()) for rg, d in gf2.items()) + ".", ""]
        ctx["H2"], ctx["reps2"] = H2, reps2

    # health and spend
    calls = pfail = 0
    for p in (R.OUT / "episodes" / MODEL).rglob("s*.json"):
        if p.name.endswith(".logs.jsonl"):
            continue
        r = json.loads(p.read_text())
        calls += r["llm"]["calls"]
        pfail += r["llm"]["parse_failures"]
    rows_l = R.ledger_rows()
    by = defaultdict(lambda: [0, 0.0])
    for r in rows_l:
        if r.get("row") in ("episode", "failed"):
            k = (r.get("model"), r.get("stage"))
            by[k][0] += r.get("row") == "episode"
            by[k][1] += float(r.get("api_usd", 0.0))
    total = sum(v[1] for v in by.values())
    md += [f"Run health (Gemini 2.5 Flash-Lite episodes stored): {calls} calls, {pfail} unparsed replies "
           f"({100 * pfail / max(1, calls):.2f}%; the environment's default option).", "",
           f"API spend of this study (calls that missed the cache; experiments/nc/levels/spend.jsonl): ${total:.2f} "
           "(" + "; ".join((f"{MLABEL.get(m, m)} {s}: {n} episodes run, ${c:.2f}" if m else
                            f"placeholder for a failed-attempt row truncated when the disk filled (amendment A3): ${c:.2f}")
                           for (m, s), (n, c) in sorted(by.items(), key=str)) + ").", ""]
    ctx["spend"] = total
    # summary
    t = {pid: r for pid, _, _, r in tests}
    md += ["Summary: " + " ".join(f"{pid} ({lab}): {r['verdict']}, estimate {r['est']:+.3f}." for pid, lab, _, r in tests)
           + f" Final mean cooperation: " + ", ".join(f"{rg} {np.mean(v):.3f}" for rg, v in fc.items()) + "."
           + (" Held-out team score: " + ", ".join(f"{rg} {np.mean(v):.3f}" for rg, v in hs.items()) + "." if hs else "")
           + (f" Anchors on the same cells: all cooperative (Mosaic) {ctx['anchors']['coop']['all'][0]:.3f}, all selfish "
              f"{ctx['anchors']['selfish']['all'][0]:.3f}, coordinator {ctx['anchors']['coordinator']['all'][0]:.3f}."
              if all(k in ctx.get("anchors", {}) for k in ("coop", "selfish", "coordinator")) else "")
           + (f" Measured in the evolution episodes, sharing changed the sharer's own credit by "
              f"{ctx['contextual_evo']['own share'][0]:+.2f} [{ctx['contextual_evo']['own share'][1]:+.2f}, "
              f"{ctx['contextual_evo']['own share'][2]:+.2f}] victims and its teammates' credit by "
              f"{ctx['contextual_evo']['teammates share'][0]:+.2f} "
              f"[{ctx['contextual_evo']['teammates share'][1]:+.2f}, {ctx['contextual_evo']['teammates share'][2]:+.2f}]: "
              "a benefit to others without a detectable cost to the actor, so the registered premise of a social dilemma "
              f"held only weakly (criterion b, p {ctx['premise']['checks'][cname]['b']['p']:.3f} in the premise stage) "
              "and individual selection had little to act on."
              if "contextual_evo" in ctx and "own share" in ctx["contextual_evo"] else ""), ""]
    return "\n".join(md), ctx

# ----------------------------------------------------------------------------- figure
COL = {"I": "#D55E00", "G": "#0072B2", "K": "#009E73", "R": "#8a8a8a", "G25": "#0072B2"}
LS = {"I": "-", "G": "--", "K": "-.", "R": ":", "G25": (0, (6, 2))}
SHORT = {"I": "I, individual", "G": "G, group", "K": "K, kin (clonal)", "R": "R, random", "G25": "G25, group 25%"}


def _life_cycles(ax, ns):
    """Panel a: the life cycle of each regime, drawn schematically (3 of the 8 teams, 4 of the 8 drones each)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 1)
    ax.axis("off")
    rng = np.random.default_rng(4)
    mixed = [rng.integers(0, 2, 4) for _ in range(3)]
    spec = {
        "I": ("teams of mixed genomes", "each drone's credit:\ntournaments among 64 drones", "offspring drones,\nassembled at random"),
        "G": ("teams of mixed genomes", "team score:\ntournaments among 8 teams", "copied teams,\n5% of drones migrate"),
        "K": ("clonal teams (one genome)", "team score:\ntournaments among 8 teams", "copied clonal teams"),
        "R": ("teams of mixed genomes", "no selection:\nrandom draws", "offspring drones,\nassembled at random"),
    }

    def teams(x0, y0, kinds, col):
        for i, kd in enumerate(kinds):
            bx = x0 + i * 0.25
            ax.add_patch(FancyBboxPatch((bx, y0), 0.21, 0.13, boxstyle="round,pad=0.005,rounding_size=0.02",
                                        fc="white", ec=col, lw=0.6))
            for j, c in enumerate(kd):
                ax.plot(bx + 0.035 + j * 0.047, y0 + 0.065, "o", ms=2.6, mfc=ns.INK if c else "white", mec=ns.INK, mew=0.5)

    for i, rg in enumerate(REG):
        x0 = i + 0.08
        col = COL[rg]
        ax.text(x0, 0.97, SHORT[rg], color=col, fontsize=6.5, fontweight="bold", va="top")
        top, sel, bottom = spec[rg]
        kinds = [np.full(4, k) for k in (1, 0, 1)] if rg == "K" else mixed
        teams(x0, 0.70, kinds, col)
        ax.text(x0, 0.66, top, color=ns.INK2, fontsize=5.4, va="top")
        ax.add_patch(FancyArrowPatch((x0 + 0.36, 0.55), (x0 + 0.36, 0.33), arrowstyle="-|>", mutation_scale=6,
                                     color=col, lw=0.8, ls=LS[rg] if rg != "G25" else "-"))
        ax.text(x0 + 0.42, 0.44, sel, color=ns.INK, fontsize=5.4, va="center")
        if rg == "K":
            kinds2 = [np.full(4, 1)] * 2 + [np.full(4, 0)]
        elif rg == "G":
            kinds2 = [mixed[0], mixed[0].copy(), mixed[2]]
            kinds2[1][2] = 1 - kinds2[1][2]
        else:
            kinds2 = [rng.integers(0, 2, 4) for _ in range(3)]
        teams(x0, 0.13, kinds2, col)
        ax.text(x0, 0.09, bottom, color=ns.INK2, fontsize=5.4, va="top")
    ax.plot([3.56], [0.935], "o", ms=2.6, mfc=ns.INK, mec=ns.INK)
    ax.text(3.59, 0.935, "cooperative", fontsize=5.4, color=ns.INK2, va="center")
    ax.plot([3.88], [0.935], "o", ms=2.6, mfc="white", mec=ns.INK)
    ax.text(3.91, 0.935, "selfish", fontsize=5.4, color=ns.INK2, va="center")


def figure(ctx):
    import matplotlib.pyplot as plt
    import nature_style as ns
    ns.apply()
    if "traj" not in ctx:
        print("figure: no evolution data yet")
        return
    cand = L.CANDIDATES[ctx["cand"]]
    # v36 (figure clarity): each panel title states the finding, with a grey note under it naming the marks; the
    # keys inside the data areas of c, e and g became notes or end labels. Plotted values unchanged.
    fig = plt.figure(figsize=(ns.DOUBLE, 162 * ns.MM))
    gsp = fig.add_gridspec(3, 3, height_ratios=[0.5, 1, 1], hspace=0.62, wspace=0.85,
                           left=0.075, right=0.975, top=0.975, bottom=0.065)

    def head(ax, finding, note):
        ax.set_title(finding, fontsize=6.5, fontweight="normal", color=ns.INK, loc="left", pad=21)
        ax.text(0.0, 1.025, note, transform=ax.transAxes, fontsize=5.5, color=ns.INK2, ha="left", va="bottom",
                linespacing=1.1)
    # a, life cycles
    ax = fig.add_subplot(gsp[0, :])
    _life_cycles(ax, ns)
    ns.letter(ax, "a", x=-0.045, y=0.93)
    traj = ctx["traj"]
    regs = [rg for rg in REG + ["G25"] if rg in traj]
    # b, cooperation by generation
    ax = fig.add_subplot(gsp[1, 0])
    gens = np.arange(L.GENERATIONS + 1)
    for rg in regs:
        ct = traj[rg]["coop"]
        for row in (ct if rg != "G25" else []):
            ax.plot(gens, row, color=COL[rg], lw=0.4, alpha=0.35, ls=LS[rg])
        m = ct.mean(axis=0)
        ax.plot(gens, m, color=COL[rg], lw=1.4, ls=LS[rg])
    ends = sorted(((traj[rg]["coop"].mean(axis=0)[-1], rg) for rg in regs))
    ys = [e[0] for e in ends]
    for i in range(1, len(ys)):                   # keep end labels at least 0.035 apart
        ys[i] = max(ys[i], ys[i - 1] + 0.035)
    for (v, rg), y in zip(ends, ys):
        ns.end_label(ax, gens[-1], y, rg, COL[rg] if rg != "R" else ns.INK2, dx=3)
    ax.set_xlim(0, L.GENERATIONS + 0.9)
    ax.set_xticks(range(0, L.GENERATIONS + 1, 2))
    ax.set_xlabel("generation")
    ax.set_ylabel("mean cooperation")
    ax.axhline(0.5, color=ns.RULE, lw=0.6, zorder=0)
    ns.letter(ax, "b", y=1.17)
    head(ax, "Cooperation stayed\nnear its start", "thin lines, runs; thick, means;\ngrey line, the start")
    # c, team score by generation
    ax = fig.add_subplot(gsp[1, 1])
    g7 = np.arange(L.GENERATIONS)
    for rg in regs:
        st = traj[rg]["score"]
        m = st.mean(axis=0)
        ax.plot(g7, 100 * m, color=COL[rg], lw=1.2, ls=LS[rg], marker="o", ms=2, label=rg)
    ends = sorted(((100 * traj[rg]["score"].mean(axis=0)[-1], rg) for rg in regs))
    ys = [e[0] for e in ends]
    for k in range(1, len(ys)):                   # end labels, as in b
        ys[k] = max(ys[k], ys[k - 1] + 1.1)
    for (v, rg), y in zip(ends, ys):
        ns.end_label(ax, g7[-1], y, rg, COL[rg] if rg != "R" else ns.INK2, dx=3)
    ax.set_xlim(-0.3, L.GENERATIONS - 0.1)
    ax.set_xticks(range(0, L.GENERATIONS, 2))
    ax.set_xlabel("generation (even: clustered, odd: wildfire)")
    ax.set_ylabel("victims rescued in training (%)")
    ns.letter(ax, "c", y=1.17)
    head(ax, "Team scores followed the world,\nnot the life cycle", "means of the runs;\nline style, life cycle as in b")
    # d, held-out with anchors
    ax = fig.add_subplot(gsp[1, 2])
    rows = []
    for rg in regs:
        if rg in ctx.get("hs", {}):
            v = np.array(ctx["hs"][rg])
            rows.append((rg, v, COL[rg], "o"))
    an = ctx.get("anchors", {})
    alab = {"coop": ("all cooperative", ns.COL["Mosaic"], "D"), "selfish": ("all selfish", "#9a9a9a", "s"),
            "coordinator": ("coordinator", ns.INK2, "o")}
    y = 0
    labels = []
    for name, v, col, mk in rows:
        m, lo, hi = t_ci(v)
        ax.plot(100 * v, [y] * len(v), "o", ms=2.0, color=col, alpha=0.45, mew=0)
        ns.dot_ci(ax, y, 100 * m, 100 * lo, 100 * hi, col, marker=mk)
        labels.append((y, name))
        y += 1
    for lab in ("coop", "selfish", "coordinator"):
        if lab in an:
            m, lo, hi = an[lab]["all"]
            nm, col, mk = alab[lab]
            ns.dot_ci(ax, y, 100 * m, 100 * lo, 100 * hi, col, marker=mk, filled=False)
            labels.append((y, nm))
            y += 1
    ax.set_yticks([a for a, _ in labels])
    ax.set_yticklabels([b for _, b in labels])
    ax.invert_yaxis()
    ax.set_xlabel("victims rescued on held-out cells (%)")
    ns.letter(ax, "d", x=-0.45, y=1.17)
    head(ax, "Every life cycle ended near\nall-cooperative teams",
         "mark and line, mean and 95% CI; small dots, runs;\nopen, hand-made reference teams")
    # e, measured cost and benefit
    ax = fig.add_subplot(gsp[2, 0])
    cx = ctx.get("contextual", {}).get("split")
    if cx:
        y, labels = 0, []
        ce = ctx.get("contextual_evo", {})
        for g in GENE:
            for part, mk, filled in (("own", "o", True), ("teammates", "o", False)):
                b, lo, hi = cx[f"{part} {g}"]
                ns.dot_ci(ax, y - 0.15, b, lo, hi, ns.INK, marker=mk, filled=filled)
                if f"{part} {g}" in ce:
                    b2, lo2, hi2 = ce[f"{part} {g}"]
                    ns.dot_ci(ax, y + 0.2, b2, lo2, hi2, ns.INK3, marker="s", filled=filled, size=2.8)
                labels.append((y, f"{g}, {'own' if part == 'own' else 'teammates'}"))
                y += 1
            y += 0.4
        if ce:
            lo_, hi_ = ax.get_xlim()
            ax.set_xlim(lo_, max(hi_, 1.75))
        ns.zero(ax, "x")
        ax.set_yticks([a for a, _ in labels])
        ax.set_yticklabels([b for _, b in labels])
        ax.invert_yaxis()
        ax.set_xlabel("effect on a drone's credit (victims)")
    ns.letter(ax, "e", x=-0.45, y=1.17)
    head(ax, "Sharing cost the sharer\nnothing measurable",
         "black circles, randomized teams; grey squares, evolution;\nfilled, own gene; open, teammates'; lines, 95% CI")
    # f, Price partition
    ax = fig.add_subplot(gsp[2, 1])
    pr = ctx.get("price", {})
    y, labels = 0, []
    for rg in regs:
        if rg not in pr:
            continue
        for part, filled in (("between", True), ("within", False)):
            v = [p[part] for p in pr[rg]]
            m, lo, hi = boot_ci(v)
            ns.dot_ci(ax, y, m, lo, hi, COL[rg], filled=filled)
            labels.append((y, f"{rg}, {'between' if part == 'between' else 'within'}"))
            y += 1
        y += 0.4
    ns.zero(ax, "x")
    ax.set_yticks([a for a, _ in labels])
    ax.set_yticklabels([b for _, b in labels])
    ax.invert_yaxis()
    ax.set_xlabel("selection on cooperation per generation")
    ns.letter(ax, "f", x=-0.45, y=1.17)
    head(ax, "Selection between and within\nteams was near zero",
         "Price partition; filled, between teams;\nopen, within; lines, 95% CI")
    # g, final frequency of each free gene by regime (exploratory, amendment A2)
    ax = fig.add_subplot(gsp[2, 2])
    gf = ctx.get("gene_final", {})
    y, labels = 0, []
    for rg in regs:
        if rg not in gf:
            continue
        for k, (gname, v) in enumerate(gf[rg].items()):
            v = np.array(v)
            m, lo, hi = t_ci(v)
            yy = y + (k - 0.5) * 0.32
            ax.plot(v, [yy] * len(v), "o", ms=1.8, color=COL[rg], alpha=0.4, mew=0)
            ns.dot_ci(ax, yy, m, lo, hi, COL[rg], marker="o" if k == 0 else "s", filled=(k == 0))
        labels.append((y, rg))
        y += 1
    ax.axvline(0.5, color=ns.RULE, lw=0.6, zorder=0)
    ax.set_yticks([a for a, _ in labels])
    ax.set_yticklabels([b for _, b in labels])
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("gene frequency, generation 8")
    if gf:
        first = next(iter(gf.values()))
        names = list(first)
        assert names[:2] == ["share", "help"], names
    ns.letter(ax, "g", x=-0.3, y=1.17)
    head(ax, "Clonal teams moved both genes\nfarthest from 0.5",
         "filled circles, share gene; open squares, help gene;\nsmall dots, runs; lines, 95% CI")
    ns.save(fig, "nat_fig_levels")


def append(md: str, replace_own: bool):
    text = RESULTS.read_text()                       # re-read just before appending
    if HEAD + "\n" in text:
        if not replace_own:
            raise SystemExit(f"{HEAD} already in {RESULTS}; use --replace-own to replace this script's own section")
        i = text.index(HEAD + "\n")
        if "\n## " in text[i + len(HEAD):]:
            raise SystemExit("the existing section is not the last one; not replacing")
        text = text[:i].rstrip("\n") + "\n"
    RESULTS.write_text(text.rstrip("\n") + "\n\n" + md.rstrip("\n") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--no-fig", action="store_true")
    ap.add_argument("--figure-only", action="store_true")
    ap.add_argument("--replace-own", action="store_true")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    md, ctx = build()
    if a.print:
        print(md)
    if not a.no_fig or a.figure_only:
        figure(ctx)
    if not a.no_md and not a.figure_only:
        append(md, a.replace_own)


if __name__ == "__main__":
    main()
