#!/usr/bin/env python3
"""Analysis of the study "levels of selection when cooperation is costly" (registrations/prereg_levels_costly.md).

Reads the premise, evolution and held-out episodes and the spend ledger written by scripts/nc_levels_costly_run.py;
computes the registered premise criteria of every candidate checked, the measured dilemma, the phenotypes, the primary
tests P1-P4 (Welch and exact permutation, or one-sample t and bootstrap for P4; Holm within each method) and the
secondary measures S1-S11; appends one section "## Levels of selection when cooperation is costly" at the end of
experiments/RESULTS_NC.md (re-read just before; append mode; no earlier section is touched); and draws
paper_nc/figures/nat_fig_levels_costly.pdf/png in the house style from values parsed from that section.

  python3 scripts/nc_levels_costly.py --print --no-md --no-fig     # check
  python3 scripts/nc_levels_costly.py                              # append the section, then draw the figure
  python3 scripts/nc_levels_costly.py --figure-only                # the figure from the section already appended
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_levels_costly_run as R  # noqa: E402
from nc_levels import boot_ci, f2, f3, holm, md_table, one_sample, pf, t_ci, verdict, welch  # noqa: E402
from natureswarm.rescueenv import levels_costly as C  # noqa: E402

RESULTS = ROOT / "experiments/RESULTS_NC.md"
HEAD = "## Levels of selection when cooperation is costly"
MODEL = R.MODEL
REG = ["I", "G", "K", "R"]
RLAB = {"I": "I (individual)", "G": "G (group, mixed teams)", "K": "K (kin, clonal teams)", "R": "R (random)"}
GENE = list(C.GENES)
RULES = C.CREDIT_RULES
RULE_LAB = {"split": "split (primary)", "first": "first arrival", "both": "both rescuers"}
# candidate settings as registered (prereg section 2.2); the label string of the help candidate in
# rescueenv/levels_costly.py says "eight" trapped single victims, a stale string: the world has six (tested)
LABEL = {"relay": "relay free (share and help on); radios of 6 cells, relay posts",
         "help": "help free (share and relay on); 6 trapped single victims, 4 ticks of work",
         "share": "share free (help and relay on); scarce finds, 40-tick mission"}


def ci(m, lo, hi, d=3, sign=True):
    fmt = f"{{:{'+' if sign else ''}.{d}f}}"
    return f"{fmt.format(m)} [{fmt.format(lo)}, {fmt.format(hi)}]" if np.isfinite(lo) else fmt.format(m)


# ----------------------------------------------------------------------------- loading
def ep(mission, key, seed):
    p = R.ep_path(MODEL, mission, key, seed)
    return json.loads(p.read_text()) if p.exists() else None


def coord_ep(mission, seed):
    p = R.coord_path(MODEL, mission, seed)
    return json.loads(p.read_text()) if p.exists() else None


def histories(cand):
    out = {}
    for rg in REG:
        for k in range(C.MAX_REPLICATES):
            p = R.history_path(MODEL, cand, rg, k)
            if p.exists():
                h = json.loads(p.read_text())
                if len(h["history"]) == C.GENERATIONS:
                    out[(rg, k)] = h
    return out


def helper_share(lv) -> list:
    """Trapped victims freed as the second drone to arrive (0.5 each on a tie), per drone."""
    out = [0.0] * len(lv["genomes"])
    for _, _, _, trapped, ws, arr, _ in lv["rescue_log"]:
        if trapped and len(ws) == 2:
            last = max(arr)
            win = [w for w, a in zip(ws, arr) if a == last]
            for w in win:
                out[w] += 1.0 / len(win)
    return out


def drone_rows(rec, cand, regime=None, gen=None):
    lv, cl = rec["result"]["levels"], rec["result"]["costly"]
    gs = [tuple(g) for g in lv["genomes"]]
    gi = cand.gene
    hs = helper_share(lv)
    rows = []
    for i, g in enumerate(gs):
        oth = [gs[j][gi] for j in range(len(gs)) if j != i]
        rows.append({"z": int(g[gi]), "oth": float(np.mean(oth)), "n_oth": int(sum(oth)),
                     **{r: lv["credit"][r][i] for r in RULES}, **{k: v[i] for k, v in lv["per_drone"].items()},
                     **{k: cl[k][i] for k in ("post_duties", "post_ticks", "hold_ticks", "relay_ticks", "post_declined",
                                              "trapped_sites_hidden", "lost_to_others", "lost_to_readers", "found_sites")},
                     "helper": hs[i], "team": f"{rec['mission']}|{rec['key']}|{rec['seed']}",
                     "score": rec["result"]["score"], "regime": regime, "gen": gen})
    return rows


# ----------------------------------------------------------------------------- premise
def premise_block():
    name, checks = R.chosen_candidate(MODEL)
    out = {"chosen": name, "checks": {}, "rules": {}}
    for cn, st in checks.items():
        if st.get("complete"):
            out["checks"][cn] = st
            out["rules"][cn] = {r: R.premise_stats(C.CANDIDATES[cn], MODEL, rule=r) for r in RULES}
    return out


def premise_records(cn):
    return [(lab, rec) for lab, m, s, team, rec in R.load_premise(C.CANDIDATES[cn], MODEL) if rec is not None]


PHENO = {
    "relay": [("post duties taken", lambda rs: np.mean([r["post_duties"] for r in rs])),
              ("ticks on post duty", lambda rs: np.mean([r["post_ticks"] for r in rs])),
              ("ticks holding a post", lambda rs: np.mean([r["hold_ticks"] for r in rs])),
              ("generic relay ticks", lambda rs: np.mean([r["relay_ticks"] for r in rs])),
              ("post duties declined", lambda rs: np.mean([r["post_declined"] for r in rs]))],
    "help": [("calls shown", lambda rs: np.mean([r["calls_shown"] for r in rs])),
             ("calls answered per call shown", lambda rs: (sum(r["answered"] for r in rs) / sum(r["calls_shown"] for r in rs))
              if sum(r["calls_shown"] for r in rs) else np.nan),
             ("trapped victims freed as the second drone", lambda rs: np.mean([r["helper"] for r in rs])),
             ("calls and trapped-only sites hidden", lambda rs: np.mean([r["hidden_calls"] + r["hidden_sites"]
                                                                          + r["trapped_sites_hidden"] for r in rs]))],
    "share": [("own site reports entered", lambda rs: np.mean([r["reports"] for r in rs])),
              ("own observations withheld", lambda rs: np.mean([r["withheld"] for r in rs])),
              ("victims at own finds rescued by record readers", lambda rs: np.mean([r["lost_to_readers"] for r in rs])),
              ("victims at own finds rescued by others", lambda rs: np.mean([r["lost_to_others"] for r in rs]))],
}


def phenotypes(cn, recs):
    cand = C.CANDIDATES[cn]
    seen, rows = set(), []
    for lab, rec in recs:
        k = (rec["mission"], rec["key"], rec["seed"])
        if k not in seen:
            seen.add(k)
            rows += drone_rows(rec, cand)
    on, off = [r for r in rows if r["z"]], [r for r in rows if not r["z"]]
    dose = defaultdict(list)
    for r in on:
        dose[r["n_oth"]].append(r)
    gname = GENE[cand.gene]
    return gname, [(lab, fn(on), fn(off) if off else np.nan, {n: (fn(v), len(v)) for n, v in sorted(dose.items())})
                   for lab, fn in PHENO[gname]], len(on), len(off)


# ----------------------------------------------------------------------------- evolution
def final_freq(h, cand):
    return C.mean_cooperation([[tuple(g) for g in t] for t in h["next_population"]], cand)


def coop_traj(h, cand):
    return [x["mean_cooperation"] for x in h["history"]] + [final_freq(h, cand)]


def evo_episodes(h):
    out = []
    for x in h["history"]:
        for k in x["teams"]:
            rec = ep(x["mission"], k, x["seed"])
            if rec is not None:
                out.append((x["generation"], k, rec))
    return out


def price_run(h, cand):
    z = lambda g: C.cooperation(g, cand)  # noqa: E731
    hist = h["history"]
    out = []
    for i, x in enumerate(hist):
        teams = [C.team_from_key(k) for k in x["teams"]]
        if i + 1 < len(hist):
            nxt, par = [C.team_from_key(k) for k in hist[i + 1]["teams"]], hist[i + 1]["parents_of_this"]
        else:
            nxt, par = [[tuple(g) for g in t] for t in h["next_population"]], h["next_parents"]
        par = [[tuple(p) for p in row] for row in par]
        out.append(C.price(teams, z, C.offspring_counts(par), nxt))
    return out


def expected_within(h, cand) -> list:
    """Exploratory (amendment A2): per generation of an I run, the within-team Price term with each drone's expected
    number of offspring under binary tournaments on credit (2 x its share of wins against the other drones, ties
    counted half) in place of the realized number: the selection the tournaments exert, without their sampling noise."""
    out = []
    for x in h["history"]:
        z = np.array([[C.cooperation(g, cand) for g in C.team_from_key(k)] for k in x["teams"]], float)
        f = np.array(x["credit"], float).flatten()
        n = len(f)
        e = np.array([2 * (np.sum(f < f[a]) + 0.5 * (np.sum(f == f[a]) - 1)) / (n - 1) for a in range(n)]).reshape(z.shape)
        w = e / e.mean()
        out.append(float((((w - w.mean(axis=1, keepdims=True)) * (z - z.mean(axis=1, keepdims=True))).mean(axis=1)).mean()))
    return out


def within_slope(rec, cand, rule="split"):
    lv = rec["result"]["levels"]
    z = np.array([C.cooperation(g, cand) for g in lv["genomes"]], float)
    c = np.array(lv["credit"][rule], float)
    if z.var() == 0:
        return None
    return float(((z - z.mean()) * (c - c.mean())).sum() / ((z - z.mean()) ** 2).sum())


def slope_values(H, cand, reps, rule="split"):
    out = {}
    for k in reps:
        seen, sl = set(), []
        for rg in ("I", "G", "R"):
            for gen, key, rec in evo_episodes(H[(rg, k)]):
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


def credit_partition(h, cand, rule="credit"):
    out = []
    for x in h["history"]:
        z = np.array([[C.cooperation(g, cand) for g in C.team_from_key(k)] for k in x["teams"]], float)
        c = np.array(x[rule], float)
        mc = c.mean()
        if mc <= 0:
            continue
        Z, Cm = z.mean(axis=1), c.mean(axis=1)
        out.append({"between": float(((Z - Z.mean()) * (Cm - Cm.mean())).mean() / mc),
                    "within": float((((z - Z[:, None]) * (c - Cm[:, None])).mean(axis=1)).mean() / mc)})
    return out


def heldout(cand, rg, k):
    teams = R.final_population(MODEL, cand.name, rg, k)
    if teams is None:
        return None
    cells = R.heldout_cells(teams, cand)
    vals = defaultdict(list)
    for m, s, t in cells:
        rec = ep(m, C.team_key(t), s)
        if rec is None:
            return None
        vals[m].append(rec["result"]["score"])
    return {m: float(np.mean(v)) for m, v in vals.items()} | {"all": float(np.mean([x for v in vals.values() for x in v]))}


def anchors(cand):
    out = defaultdict(lambda: defaultdict(list))
    for lab, m, s, t in R.anchor_cells(cand):
        rec = coord_ep(m, s) if t is None else ep(m, C.team_key(t), s)
        if rec is not None:
            out[lab][m].append(rec["result"]["score"])
    return out


# ----------------------------------------------------------------------------- the section
def build():
    ctx = {}
    md = [HEAD, ""]
    pre = premise_block()
    cname = pre["chosen"]
    ctx["premise"] = pre
    commit = "6d3b61e"
    md += [("Pre-registered in paper_nc/notes/prereg_levels_costly.md (committed and pushed at 2026-11-04 02:23 UTC, "
            f"commit {commit}, before any language-model episode); code rescueenv/levels_costly.py (worlds and "
            "genes, on the first study's rescueenv/levels.py, unchanged), scripts/nc_levels_costly_run.py, "
            "scripts/nc_levels_costly.py; data experiments/nc/levels_costly. Gemini 2.5 Flash-Lite, temperature 0.7, "
            "the per-call seed rule and the call cache. The first levels-of-selection study found no social dilemma "
            "(sharing raised teammates' credit by 0.34 victims at no detectable cost to the sharer). Here one "
            "cooperative act costs the actor time in which it could rescue, in one of three worlds checked in a "
            "fixed order: relay (radios of 6 cells; the base asks for drones to hold relay posts; a drone with the "
            "gene takes the duty, enforced in code, and cannot rescue for 8 ticks), help (6 single victims trapped "
            "under rubble, each needing two drones for 4 ticks; a drone with the gene is shown calls for a second "
            "drone and others' trapped-only sites) and share (scarce finds: two clusters of 8 victims, 40 ticks). "
            "Each drone of a Mosaic team carries the three genes of the first study; in each candidate one is free "
            "and the other two are on. Individual credit (fixed in advance): 1 per victim rescued on open ground, 0.5 "
            "to each of two rescuers of a trapped victim (robustness: first arrival; both rescuers 1). Team fitness: "
            "fraction of victims rescued. Regimes as in the first study: I natural selection on individuals (binary "
            "tournaments among the 64 drones on credit, teams re-formed at random), G group selection on mixed teams "
            "(tournaments among the 8 teams on team score, 5% migration), K kin selection (clonal teams), R random "
            "(drift); mutation 0.02; 8 teams of 8 drones, 8 evaluated generations on the chosen world, one shared "
            "world per generation and run; the free gene starts at 0.5."), ""]

    # premise checks
    md += ["### Premise checks (pre-registered order relay, help, share; the first that passes is used)", ""]
    rows = []
    for cn, st in pre["checks"].items():
        rd, rc, cx = st["rare"]["rare_defector"], st["rare"]["rare_cooperator"], st["contextual"]
        rows.append([cn, LABEL[cn], ci(st["a"]["mean"], st["a"]["lo"], st["a"]["hi"]), pf(st["a"]["p"]),
                     ci(st["b"]["mean"], st["b"]["lo"], st["b"]["hi"], 2), pf(st["b"]["p"]),
                     f"{cx['own'][0]:+.2f} / {cx['teammates'][0]:+.2f}",
                     f"{rd['mean']:+.2f} [{rd['lo']:+.2f}, {rd['hi']:+.2f}] (p {pf(rd['p'])})",
                     ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in st["criteria"].items()),
                     "passes" if st["passed"] else "fails"])
    md += md_table(["candidate", "setting", "(a) team benefit, cooperative - selfish score [95% CI]", "(a) p",
                    "(b) individual cost, defector - cooperator credit in mixed teams [95% CI]", "(b) p",
                    "(b) contextual own / teammates coefficient", "(c) rare defector - its cooperative residents",
                    "criteria met", "check"], rows)
    md += ["", f"Used for evolution: {cname}" + ("" if pre["checks"].get(cname, {}).get("passed") else
                                                    " (no candidate passed; the pre-registered fallback)")
           + ". Cells: the candidate's world x premise seeds 0-23 (24); one-sided t tests over cells.", ""]
    # robustness rules, mutants, yardstick
    rows = []
    for cn in pre["checks"]:
        for r in RULES:
            st = pre["rules"][cn][r]
            rows.append([cn, RULE_LAB[r], ci(st["b"]["mean"], st["b"]["lo"], st["b"]["hi"], 2), pf(st["b"]["p"]),
                         ci(*[st["rare"]["rare_defector"][x] for x in ("mean", "lo", "hi")], d=2),
                         ci(*[st["rare"]["rare_cooperator"][x] for x in ("mean", "lo", "hi")], d=2),
                         ci(*[st["slot"]["rare_defector"][x] for x in ("mean", "lo", "hi")], d=2),
                         ci(*[st["slot"]["rare_cooperator"][x] for x in ("mean", "lo", "hi")], d=2), f2(st["bc"])])
    md += ["Individual cost under each credit rule, rare mutants and the paired counterfactual (the mutant's credit "
           "minus the same slot in the pure resident team of the same cell), and the Traulsen-Nowak yardstick b/c "
           "(threshold 1 + n/m = 2):", ""]
    md += md_table(["candidate", "credit rule", "(b) defector - cooperator [95% CI]", "(b) p",
                    "rare defector - residents", "rare cooperator - residents", "rare defector - same slot as resident",
                    "rare cooperator - same slot as resident", "b/c"], rows)
    md += [""]
    if cname is None:
        return "\n".join(md), ctx
    cand = C.CANDIDATES[cname]
    gname = GENE[cand.gene]

    # arms: the registered evolution (the chosen candidate) and the exploratory help arm (amendment A1)
    arms = [(cname, "registered")]
    if cname != "help":
        arms.append(("help", "exploratory"))
    arm_data = {}
    for cn, kind in arms:
        H = histories(cn)
        reps = [k for k in range(C.MAX_REPLICATES) if all((rg, k) in H for rg in REG)]
        evo_recs, seen = [], set()
        for rg in ("I", "G", "R"):
            for k in reps:
                for gen, key, rec in evo_episodes(H[(rg, k)]):
                    ident = (rec["mission"], key, rec["seed"])
                    if ident not in seen:
                        seen.add(ident)
                        evo_recs.append((rg, gen, rec))
        arm_data[cn] = {"kind": kind, "H": H, "reps": reps, "evo_recs": evo_recs}

    # measured dilemma (every candidate checked; evolution episodes of every arm run)
    md += ["### Measured dilemma (contextual analysis)", "",
           ("OLS of a drone's credit on its own free gene and on the mean of that gene over its 7 teammates, CR1 "
            "errors by team-episode; randomized teams of the premise stage (48 team-episodes per candidate) and the "
            "evolution episodes of I, G and R of each arm (each episode once). Own coefficient: the cost to the actor "
            "(below 0 for a dilemma); teammates' coefficient: the benefit to a drone when all 7 teammates carry the "
            "gene (above 0)."), ""]
    rows = []
    dil = {}

    def dil_row(cn, src, r, cx):
        o, tm = cx["own"], cx["teammates"]
        return [cn, src, RULE_LAB[r], ci(*o, d=2), ci(*tm, d=2),
                "clear" if o[2] < 0 and tm[1] > 0 else "in direction" if o[0] < 0 and tm[0] > 0 else "no",
                f"{cx['n']} / {cx['clusters']}"]
    for cn in pre["checks"]:
        recs = [rec for lab, rec in premise_records(cn) if lab.startswith("random")]
        for r in RULES:
            cx = R.contextual(recs, C.CANDIDATES[cn], r)
            dil[(cn, "randomized", r)] = cx
            rows.append(dil_row(cn, "randomized premise teams", r, cx))
        if cn in arm_data and arm_data[cn]["evo_recs"]:
            for r in RULES:
                cx = R.contextual([x[2] for x in arm_data[cn]["evo_recs"]], C.CANDIDATES[cn], r)
                dil[(cn, "evolution", r)] = cx
                rows.append(dil_row(cn, "evolution episodes (I, G, R)", r, cx))
    ctx["dilemma"] = dil
    md += md_table(["candidate", "episodes", "credit rule", "own gene (cost to the actor) [95% CI]",
                    "teammates' gene (benefit to teammates) [95% CI]", "dilemma", "drone-episodes / team-episodes"], rows)
    md += [""]
    # team score by number of cooperators (every candidate checked)
    parts = []
    for cn in pre["checks"]:
        comp = defaultdict(list)
        for lab, rec in premise_records(cn):
            comp[lab].append(rec["result"]["score"])
        by_n = defaultdict(list)
        for lab, n in (("selfish", 0), ("rare_cooperator", 1), ("mixedA", 4), ("mixedB", 4), ("rare_defector", 7),
                       ("coop", 8)):
            by_n[n] += comp.get(lab, [])
        parts.append(f"{cn}: " + ", ".join(f"{n} {ci(*boot_ci(v), sign=False)}" for n, v in sorted(by_n.items()) if v))
    md += ["Team score by the number of cooperators in the team (premise cells; mean [95% bootstrap CI]): "
           + "; ".join(parts) + ".", ""]

    # phenotypes (every candidate checked)
    md += ["### The gene changes behaviour (premise episodes of every candidate checked; per drone-episode)", ""]
    rows = []
    for cn in pre["checks"]:
        g, ph, n_on, n_off = phenotypes(cn, premise_records(cn))
        for lab, von, voff, dose in ph:
            rows.append([cn, g, lab, f3(von), f3(voff), ", ".join(f"{n}: {f3(v)} ({c})" for n, (v, c) in dose.items())])
    md += md_table(["candidate", "gene", "phenotype", "gene on", "gene off",
                    "gene on, by teammates carrying it (0-7): value (drone-episodes)"], rows)
    md += [""]

    ctx["arms"] = {}
    for cn, kind in arms:
        amd, actx = evolution_block(C.CANDIDATES[cn], kind, arm_data[cn], dil)
        md += amd
        ctx["arms"][cn] = actx

    # health and spend
    calls = pfail = 0
    for p in (R.OUT / "episodes" / MODEL).rglob("s*.json"):
        r = json.loads(p.read_text())
        calls += r["llm"]["calls"]
        pfail += r["llm"]["parse_failures"]
    by = defaultdict(lambda: [0, 0.0])
    for r in R.ledger_rows():
        if r.get("row") in ("episode", "failed"):
            why = r.get("why", "")
            k = r.get("stage", "?") + (f" {why.split('/')[1]}" if why.count("/") >= 1 else "")
            by[k][0] += r.get("row") == "episode"
            by[k][1] += float(r.get("api_usd", 0.0))
    total = sum(v[1] for v in by.values())
    ctx["spend"] = total
    md += ["### Run health and spend", "",
           f"Episodes stored: {calls} calls, {pfail} unparsed replies ({100 * pfail / max(1, calls):.2f}%; the "
           "environment's default option).", "",
           f"API spend of this study (calls that missed the cache; experiments/nc/levels_costly/spend.jsonl): "
           f"${total:.2f} of the US$60 cap (" + "; ".join(f"{s}: {n} episodes run, ${c:.2f}"
                                                         for s, (n, c) in sorted(by.items())) + ").", ""]
    summ = []
    for cn, kind in arms:
        a = ctx["arms"][cn]
        if not a.get("tests"):
            continue
        summ.append(f"{kind.capitalize()} arm ({cn}): " + " ".join(
            f"{pid}: {r['verdict']}, estimate {r['est']:+.{4 if pid == 'P4' else 3}f}." for pid, lab, _, r in a["tests"])
            + f" Final {GENE[C.CANDIDATES[cn].gene]} frequency " + ", ".join(f"{rg} {np.mean(v):.3f}" for rg, v in a["fc"].items())
            + ("; held-out team score " + ", ".join(f"{rg} {np.mean(v):.3f}" for rg, v in a["hs"].items()) if a["hs"] else "")
            + ".")
    md += ["Summary: " + " ".join(summ), ""]
    return "\n".join(md), ctx


def evolution_block(cand, kind: str, data: dict, dil: dict):
    """Evolution, held-out tests and secondary measures of one arm (registered or exploratory)."""
    cn, gname = cand.name, GENE[cand.gene]
    H, reps = data["H"], data["reps"]
    md, ctx = [], {"kind": kind}
    title = (f"### Evolution, registered arm: {cn} (world {cand.world})" if kind == "registered" else
             f"### Evolution, exploratory arm: {cn} (world {cand.world}; amendment A1, not pre-registered)")
    md += [title, ""]
    if kind == "exploratory":
        md += [("Exploratory (amendment A1 of the pre-registration, written after the premise results and before any "
                "evolution episode): help was the only candidate whose measured dilemma had every registered sign "
                "(team benefit, an own coefficient below 0, a teammates' coefficient above 0, a rare defector earning "
                "more than its residents) and missed only the significance of criterion (b). It ran with the same "
                "design and tests after the registered arm, with the number of runs set by the budget; its tests are "
                "reported without confirmatory claims."), ""]
    if not reps:
        md += ["No complete run.", ""]
        return md, ctx
    N = len(reps)
    fc = {rg: [final_freq(H[(rg, k)], cand) for k in reps] for rg in REG}
    hd = {rg: [heldout(cand, rg, k) for k in reps] for rg in REG}
    hs = {rg: [x["all"] for x in v] for rg, v in hd.items() if all(x is not None for x in v)}
    pr = {rg: [price_run(H[(rg, k)], cand) for k in reps] for rg in REG}
    p4 = [float(np.mean([p["within"] for p in pr["I"][i]])) for i in range(N)]
    ctx.update(fc=fc, hs=hs, p4=p4, reps=reps)
    tests = [("P1", f"final {gname} frequency, I - G", -1, welch(fc["I"], fc["G"], -1)),
             ("P2", f"final {gname} frequency, I - R", -1, welch(fc["I"], fc["R"], -1))]
    if "I" in hs and "G" in hs:
        tests.append(("P3", "held-out team score (24 cells), I - G", -1, welch(hs["I"], hs["G"], -1)))
    tests.append(("P4", "within-team selection on the gene under I (Price, per generation)", -1, one_sample(p4, -1)))
    ha, hb = holm([t[3]["p_a"] for t in tests]), holm([t[3]["p_b"] for t in tests])
    rows = []
    for (pid, lab, sign, r), a_, b_ in zip(tests, ha, hb):
        r["holm_a"], r["holm_b"], r["verdict"] = a_, b_, verdict(r["est"], sign, a_, b_)
        d = 4 if pid == "P4" else 3
        rows.append([pid, lab, ci(r["est"], r["lo"], r["hi"], d), f2(r["g"]), f"{r['t']:.2f} ({r['df']:.1f})",
                     pf(r["p_a"]), pf(a_), pf(r["p_b"]), pf(b_), r["verdict"]])
    ctx["tests"] = tests
    head = ("Primary tests" if kind == "registered" else "Tests P1-P4 applied to the exploratory arm (no confirmatory claim)")
    md += [f"{head} (runs 0-{N - 1} of each regime as units; one-sided; Holm over P1-P4 within each method). Method (a): "
           f"Welch t (P1-P3) or one-sample t (P4); method (b): exact permutation over all splits of the {2 * N} runs "
           "(P1-P3) or bootstrap over runs (P4, 10,000 resamples). Supported = both Holm-adjusted p < 0.05 with the "
           "predicted sign.", ""]
    md += md_table(["prediction", "comparison", "estimate [95% CI]", "Hedges g", "t (df)", "p (a)", "Holm (a)", "p (b)",
                    "Holm (b)", "verdict"], rows)
    md += ["", "Per run: " + "; ".join(f"{rg} final {gname} frequency {', '.join(f3(x) for x in fc[rg])}" for rg in REG)
           + ("; held-out score " + "; ".join(f"{rg} {', '.join(f3(x) for x in hs[rg])}" for rg in hs) if hs else "")
           + f"; P4 within-team Price term under I per run {', '.join(f'{x:+.4f}' for x in p4)}.", ""]
    ew = [float(np.mean(expected_within(H[("I", k)], cand))) for k in reps]
    oe = one_sample(ew, -1)
    ctx["expected_within"] = oe
    md += [("Exploratory (amendment A2, added after the evolution results were seen): the within-team selection that "
            "the tournaments on credit exert under I, with each drone's expected number of offspring (2 x its share of "
            "wins against the other 63 drones, ties half) in place of the realized number: "
            f"{ci(oe['est'], oe['lo'], oe['hi'], 4)} per generation (one-sample t p {pf(oe['p_a'])}, bootstrap p "
            f"{pf(oe['p_b'])}; per run {', '.join(f'{x:+.4f}' for x in ew)}). The registered P4 uses realized offspring, "
            "which add the sampling noise of the tournaments."), ""]

    # trajectories, every run (parsed by the figure)
    rows = []
    for rg in REG:
        ct = np.array([coop_traj(H[(rg, k)], cand) for k in reps])
        sc = np.array([[float(np.mean(x["team_score"])) for x in H[(rg, k)]["history"]] for k in reps])
        for k, row in zip(reps, ct):
            rows.append([cn, rg, f"run {k}"] + [f3(x) for x in row])
        rows.append([cn, rg, "mean"] + [f3(x) for x in ct.mean(axis=0)])
        rows.append([cn, rg, "team score, mean"] + [f3(x) for x in sc.mean(axis=0)] + ["-"])
    md += [f"Trajectories ({gname} frequency by generation, every run; generation 8 is the final population, after the "
           "eighth selection step, not evaluated in evolution):", ""]
    md += md_table(["arm", "regime", "run"] + [f"g{g}" for g in range(C.GENERATIONS + 1)], rows)
    md += [""]

    # held-out
    rows = []
    for rg in REG:
        if rg in hs:
            v = hd[rg]
            rows.append([cn, RLAB[rg], ci(*t_ci(hs[rg]), sign=False), ", ".join(f3(x) for x in hs[rg]),
                         f3(np.mean([x[cand.world] for x in v])), f3(np.mean([x[cand.unseen] for x in v]))])
    an = anchors(cand)
    ctx["anchors"] = {}
    for lab, nm in (("coop", "all cooperative (= hand-made Mosaic)"), ("selfish", "all selfish"),
                    ("coordinator", "hand-made coordinator")):
        allv = [x for xs in an.get(lab, {}).values() for x in xs]
        if len(allv) == 24:
            a = boot_ci(allv)
            ctx["anchors"][lab] = a
            rows.append([cn, f"anchor: {nm}", ci(*a, sign=False), "(24 cells; bootstrap CI over cells)",
                         f3(np.mean(an[lab][cand.world])), f3(np.mean(an[lab][cand.unseen]))])
    md += [f"Held-out team scores of the frozen final populations (team j on seeds 200+j and 208+j of {cand.world} and on "
           f"seed 300+j of {cand.unseen}, the training world with three fire ignitions, not seen in evolution; the same "
           "24 cells for every run and the anchors):", ""]
    md += md_table(["arm", "population", "held-out score, mean [95% CI]", "per run", f"training world (16 cells)",
                    "unseen world (8 cells)"], rows)
    md += [""]

    # secondary
    sec = []
    for lab, a, b, meas, sign, src in (("S1", "K", "G", f"final {gname} frequency", 0, fc),
                                       ("S1", "K", "G", "held-out team score", 0, hs),
                                       ("S2", "G", "R", f"final {gname} frequency", 1, fc),
                                       ("S2", "K", "R", f"final {gname} frequency", 1, fc),
                                       ("S2", "G", "R", "held-out team score", 1, hs),
                                       ("S2", "K", "R", "held-out team score", 1, hs)):
        if a in src and b in src:
            if sign == 0:
                w1, w2 = welch(src[a], src[b], 1), welch(src[a], src[b], -1)
                pa, pb, w = min(1, 2 * min(w1["p_a"], w2["p_a"])), min(1, 2 * min(w1["p_b"], w2["p_b"])), w1
            else:
                w = welch(src[a], src[b], sign)
                pa, pb = w["p_a"], w["p_b"]
            sec.append([lab, f"{a} - {b}", meas, "two-sided" if sign == 0 else "one-sided, above",
                        ci(w["est"], w["lo"], w["hi"]), pf(pa), pf(pb)])
    for wname, wl in ((cand.world, "training world"), (cand.unseen, "unseen world")):
        if "I" in hs and "G" in hs:
            w = welch([x[wname] for x in hd["I"]], [x[wname] for x in hd["G"]], -1)
            sec.append(["S4", "I - G", f"held-out score, {wl}", "one-sided, below", ci(w["est"], w["lo"], w["hi"]),
                        pf(w["p_a"]), pf(w["p_b"])])
    md += [f"Secondary measures ({cn} arm):", ""]
    md += md_table(["", "comparison", "measure", "test", "estimate [95% CI]", "Welch p", "permutation p"], sec)
    md += [""]
    if hs and all(k in ctx["anchors"] for k in ("coop", "selfish")):
        md += ["Held-out score of every regime minus the anchors (mean over runs; anchors on the same cells): "
               + "; ".join(f"{rg} {np.mean(hs[rg]) - ctx['anchors']['coop'][0]:+.3f} vs all cooperative, "
                           f"{np.mean(hs[rg]) - ctx['anchors']['selfish'][0]:+.3f} vs all selfish" for rg in hs) + ".", ""]
    s3 = []
    for r in RULES:
        v = slope_values(H, cand, reps, r)
        if len(v) == N:
            o = one_sample(list(v.values()), -1)
            s3.append(f"{RULE_LAB[r]} {ci(o['est'], o['lo'], o['hi'], 3)} (t p {pf(o['p_a'])}, bootstrap p {pf(o['p_b'])})")
    md += ["S3, within-team slope of credit on the gene in the episodes of I, G and R (per run, then over runs; below 0 "
           "if carriers earn less than their teammates): " + "; ".join(s3) + ".", ""]
    rows = []
    price_tab = {}
    for rg in REG:
        ps = [p for run in pr[rg] for p in run]
        price_tab[rg] = {part: boot_ci([p[part] for p in ps]) for part in ("between", "within", "transmission", "dz")}
        rows.append([cn, RLAB[rg], ci(*price_tab[rg]["dz"], 4), ci(*price_tab[rg]["between"], 4),
                     ci(*price_tab[rg]["within"], 4), ci(*price_tab[rg]["transmission"], 4), len(ps)])
    ctx["price"] = price_tab
    md += [f"S6, Price partition of the change in {gname} frequency per generation (realized offspring; mean and 95% "
           "bootstrap CI over generation steps):", ""]
    md += md_table(["arm", "regime", "change", "between-team selection", "within-team selection",
                    "transmission (mutation, migration)", "generation steps"], rows)
    cp = {rg: [p for k in reps for p in credit_partition(H[(rg, k)], cand)] for rg in ("I", "G", "R")}
    md += ["", "Covariance of the gene with credit per unit of mean credit (mean over generations): " + "; ".join(
        f"{rg} between teams {np.mean([p['between'] for p in v]):+.4f}, within teams {np.mean([p['within'] for p in v]):+.4f}"
        for rg, v in cp.items() if v) + ".", ""]
    gin, cc = defaultdict(list), defaultdict(lambda: defaultdict(list))
    ph_evo = defaultdict(list)
    for rg in REG:
        for k in reps:
            for gen, key, rec in evo_episodes(H[(rg, k)]):
                gin[rg].append(C.gini(rec["result"]["levels"]["credit"]["split"]))
                for r in drone_rows(rec, cand, rg, gen):
                    cc[rg][r["z"]].append(r["split"])
                    ph_evo[(rg, r["z"])].append(r)
    md += ["S7, credit by regime (evolution team-episodes): " + "; ".join(
        f"{RLAB[rg]}: Gini within teams {np.mean(gin[rg]):.3f}, mean credit of carriers "
        f"{np.mean(cc[rg][1]) if cc[rg][1] else float('nan'):.2f} and non-carriers "
        f"{np.mean(cc[rg][0]) if cc[rg][0] else float('nan'):.2f}" for rg in REG) + ".", ""]
    rows = []
    rel_by = {}
    for rg in REG:
        rel, vb, vw, sib = [], [], [], []
        for k in reps:
            for x in H[(rg, k)]["history"]:
                v = x["variance"][cand.gene]
                if np.isfinite(v["relatedness"]):
                    rel.append(v["relatedness"])
                vb.append(v["between"])
                vw.append(v["within"])
                if x["parents_of_this"]:
                    sib.append(C.sibling_share([[tuple(p) for p in row] for row in x["parents_of_this"]]))
        rel_by[rg] = float(np.mean(rel)) if rel else (1.0 if rg == "K" else np.nan)
        rows.append([RLAB[rg], f3(np.mean(vb)), f3(np.mean(vw)), f3(np.nanmean(rel) if rel else np.nan),
                     f3(np.mean(sib) if sib else np.nan)])
    md += ["S8, genetic structure (means over generations and runs):", ""]
    md += md_table(["regime", "between-team variance", "within-team variance", "regression relatedness",
                    "pedigree relatedness (teammates from the same parent)"], rows)
    md += [""]
    rows = []
    for rg in REG:
        for z in (1, 0):
            rs = ph_evo.get((rg, z), [])
            if rs:
                rows.append([RLAB[rg], "on" if z else "off", len(rs)] + [f3(fn(rs)) for _, fn in PHENO[gname]])
    md += ["S9, phenotypes in the evolution episodes (per drone-episode):", ""]
    md += md_table(["regime", gname, "drone-episodes"] + [lab for lab, _ in PHENO[gname]], rows)
    md += [""]
    cx = dil.get((cn, "randomized", "split"))
    if cx:
        c_, b_ = -cx["own"][0], cx["teammates"][0]
        md += [f"S10, Hamilton's rule as a yardstick (descriptive): measured cost c = {c_:+.2f} and benefit b = "
               f"{b_:+.2f} victims (randomized premise teams, split credit); r b - c by regime with its measured "
               "relatedness r, against the mean change of the gene from generation 0 to 8: " + "; ".join(
                   f"{rg} r {rel_by[rg]:+.2f}, r b - c {rel_by[rg] * b_ - c_:+.2f}, change "
                   f"{np.mean(fc[rg]) - 0.5:+.3f}" for rg in REG) + ". In G and K selection acts on team score, so "
               "the rule is only a yardstick there.", ""]
    return md, ctx


# ----------------------------------------------------------------------------- parsing the appended section
_NUM = r"[-+]?\d+\.\d+"


def _ci(cell):
    m = re.match(rf"\s*({_NUM}) \[({_NUM}), ({_NUM})\]", cell)
    return (float(m.group(1)), float(m.group(2)), float(m.group(3))) if m else None


def _tables(sec: str) -> list:
    out, cur = [], []
    for line in sec.split("\n"):
        if line.startswith("|"):
            cur.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return [t for t in out if len(t) > 2]


def parse_section(text: str = None) -> dict:
    """The values the figure draws, read back from this study's section of experiments/RESULTS_NC.md."""
    text = text or RESULTS.read_text()
    i = text.index(HEAD + "\n")
    j = text.find("\n## ", i + len(HEAD))
    sec = text[i: j if j > 0 else None]
    out = {"dilemma": [], "traj": defaultdict(lambda: defaultdict(dict)), "heldout": defaultdict(dict),
           "anchors": defaultdict(dict), "price": defaultdict(dict), "arms": []}
    m = re.search(r"Used for evolution: (\w+)", sec)
    out["chosen"] = m.group(1) if m else None
    for m in re.finditer(r"### Evolution, (registered|exploratory) arm: (\w+)", sec):
        out["arms"].append((m.group(2), m.group(1)))
    for tab in _tables(sec):
        head = tab[0]
        if head[:3] == ["candidate", "episodes", "credit rule"]:
            for row in tab[2:]:
                out["dilemma"].append({"candidate": row[0], "episodes": row[1], "rule": row[2], "own": _ci(row[3]),
                                       "teammates": _ci(row[4])})
        elif head[:3] == ["arm", "regime", "run"]:
            for row in tab[2:]:
                if row[2].startswith("run ") or row[2] == "mean":
                    out["traj"][row[0]][row[1]][row[2]] = [float(x) for x in row[3:]]
        elif head[:2] == ["arm", "population"]:
            for row in tab[2:]:
                if row[1].startswith("anchor: "):
                    out["anchors"][row[0]][row[1][8:]] = _ci(row[2])
                else:
                    out["heldout"][row[0]][row[1]] = {"ci": _ci(row[2]), "runs": [float(x) for x in row[3].split(", ")]}
        elif head[:4] == ["arm", "regime", "change", "between-team selection"]:
            for row in tab[2:]:
                out["price"][row[0]][row[1]] = {"between": _ci(row[3]), "within": _ci(row[4]),
                                                "transmission": _ci(row[5])}
    return out


# ----------------------------------------------------------------------------- figure
COL = {"I": "#D55E00", "G": "#0072B2", "K": "#009E73", "R": "#8a8a8a"}
LS = {"I": "-", "G": "--", "K": "-.", "R": ":"}
ALAB = {"all cooperative (= hand-made Mosaic)": ("all cooperative", "c2185b", "D"),
        "all selfish": ("all selfish", "9a9a9a", "s"), "hand-made coordinator": ("coordinator", "555555", "o")}


def _head(ax, ns, finding, note):
    """v36 (figure clarity): a title that states the finding, with a grey note under it naming the marks"""
    ax.set_title(finding, fontsize=6.5, fontweight="normal", color=ns.INK, loc="left", pad=21)
    ax.text(0.0, 1.025, note, transform=ax.transAxes, fontsize=5.5, color=ns.INK2, ha="left", va="bottom",
            linespacing=1.1)


def _traj_panel(ax, ns, d, gname, title):
    gens = np.arange(C.GENERATIONS + 1)
    for rg in REG:
        for k, row in d.get(rg, {}).items():
            if k.startswith("run "):
                ax.plot(gens, row, color=COL[rg], lw=0.4, alpha=0.35, ls=LS[rg])
        if "mean" in d.get(rg, {}):
            ax.plot(gens, d[rg]["mean"], color=COL[rg], lw=1.4, ls=LS[rg])
    ends = sorted((d[rg]["mean"][-1], rg) for rg in REG if "mean" in d.get(rg, {}))
    ys = [e[0] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + 0.06)
    for (v, rg), yy in zip(ends, ys):
        ns.end_label(ax, gens[-1], yy, rg, COL[rg] if rg != "R" else ns.INK2, dx=3)
    ax.set_xlim(0, C.GENERATIONS + 1.1)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xticks(range(0, C.GENERATIONS + 1, 2))
    ax.set_xlabel("generation")
    ax.set_ylabel(f"{gname} gene frequency")
    ax.axhline(0.5, color=ns.RULE, lw=0.6, zorder=0)
    _head(ax, ns, title, "thin lines, runs; thick, means;\nline style and label, life cycle")


def _heldout_panel(ax, ns, hv, av, title):
    y, labels = 0, []
    for rg in REG:
        d = hv.get(RLAB[rg])
        if d is None:
            continue
        v = np.array(d["runs"])
        ax.plot(100 * v, [y] * len(v), "o", ms=2.0, color=COL[rg], alpha=0.45, mew=0)
        m, lo, hi = d["ci"]
        ns.dot_ci(ax, y, 100 * m, 100 * lo, 100 * hi, COL[rg])
        labels.append((y, rg))
        y += 1
    for k, (nm, col, mk) in ALAB.items():
        if k in av:
            m, lo, hi = av[k]
            ns.dot_ci(ax, y, 100 * m, 100 * lo, 100 * hi, "#" + col, marker=mk, filled=False)
            labels.append((y, nm))
            y += 1
    ax.set_yticks([a for a, _ in labels])
    ax.set_yticklabels([b for _, b in labels])
    ax.invert_yaxis()
    ax.set_xlabel("victims rescued, held out (%)")
    _head(ax, ns, title, "mark and line, mean and 95% CI; small dots,\nruns; open, hand-made reference teams")


def figure(vals: dict):
    import matplotlib.pyplot as plt
    import nature_style as ns
    ns.apply()
    arms = [a for a in vals["arms"] if vals["traj"].get(a[0])]
    if not arms:
        print("figure: no evolution data in the section yet")
        return
    cname = vals["chosen"]
    two = len(arms) > 1
    fig = plt.figure(figsize=(ns.DOUBLE, (128 if two else 116) * ns.MM))
    if two:
        gsp = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.75, left=0.215, right=0.985, top=0.95, bottom=0.085,
                               width_ratios=[1.15, 1, 1])
        slots = {"a": gsp[0, 0], "b": [gsp[0, 1], gsp[0, 2]], "c": [gsp[1, 0], gsp[1, 1]], "d": gsp[1, 2]}
    else:
        gsp = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.62, left=0.17, right=0.975, top=0.95, bottom=0.09)
        slots = {"a": gsp[0, 0], "b": [gsp[0, 1]], "c": [gsp[1, 0]], "d": gsp[1, 1]}
    # a, the measured dilemma (split credit)
    ax = fig.add_subplot(slots["a"])
    y, labels = 0, []
    rows = [d for d in vals["dilemma"] if d["rule"].startswith("split")]
    rows.sort(key=lambda d: (C.CANDIDATE_ORDER.index(d["candidate"]), d["episodes"].startswith("evolution")))
    for d in rows:
        tag = f"{d['candidate']}, {'evolution' if d['episodes'].startswith('evolution') else 'randomized'}"
        for part, filled in (("own", True), ("teammates", False)):
            b, lo, hi = d[part]
            col = ns.INK if d["candidate"] in dict(arms) else ns.INK3
            ns.dot_ci(ax, y, b, lo, hi, col, marker="o" if part == "own" else "s", filled=filled)
            labels.append((y, f"{tag}: {'own' if part == 'own' else 'teammates'}"))
            y += 1
        y += 0.5
    ns.zero(ax, "x")
    ax.set_yticks([a for a, _ in labels])
    ax.set_yticklabels([b for _, b in labels], fontsize=5.5)
    ax.invert_yaxis()
    ax.set_xlabel("effect on a drone's credit (victims)")
    ns.letter(ax, "a", x=-1.05 if two else -0.95, y=1.2)
    _head(ax, ns, "In evolution, each act cost its actor\nand helped its teammates",
          "filled circles, own gene; open squares, teammates';\nblack, the evolved genes; grey, relay; lines, 95% CI")
    for n, (cn, kind) in enumerate(arms):
        gname = GENE[C.CANDIDATES[cn].gene]
        ax = fig.add_subplot(slots["b"][n])
        _traj_panel(ax, ns, vals["traj"][cn], gname, {"share": "Sharing gene: clonal teams raised it",
                                                       "help": "Helping gene: clonal teams raised it,\nindividual selection lowered it"}.get(gname, f"{gname} gene"))
        if n == 0:
            ns.letter(ax, "b", x=-0.3, y=1.2)
        ax = fig.add_subplot(slots["c"][n])
        _heldout_panel(ax, ns, vals["heldout"].get(cn, {}), vals["anchors"].get(cn, {}),
                       f"{gname.capitalize()} gene: held-out scores of the\nfinal populations barely differed")
        if n == 0:
            ns.letter(ax, "c", x=-1.05 if two else -0.95, y=1.2)
    # d, Price partition (every arm)
    ax = fig.add_subplot(slots["d"])
    y, labels = 0, []
    for cn, kind in arms:
        for rg in REG:
            d = vals["price"].get(cn, {}).get(RLAB[rg])
            if d is None:
                continue
            for part, filled in (("between", True), ("within", False)):
                m, lo, hi = d[part]
                ns.dot_ci(ax, y, m, lo, hi, COL[rg], filled=filled, size=2.8)
                labels.append((y, f"{cn} {rg}, {part}"))
                y += 1
        y += 0.6
    ns.zero(ax, "x")
    ax.set_yticks([a for a, _ in labels])
    ax.set_yticklabels([b for _, b in labels], fontsize=5.2)
    ax.invert_yaxis()
    ax.set_xlabel("selection on the gene per generation")
    ns.letter(ax, "d", x=-0.6, y=1.2)
    _head(ax, ns, "Selection acted mainly between\nclonal teams", "Price partition; filled, between teams;\nopen, within; lines, 95% CI")
    ns.save(fig, "nat_fig_levels_costly")


def append(md: str, replace_own: bool):
    text = RESULTS.read_text()                        # re-read just before appending
    if HEAD + "\n" in text:
        if not replace_own:
            raise SystemExit(f"{HEAD} already in {RESULTS}; use --replace-own to replace this script's own section")
        i = text.index(HEAD + "\n")
        if "\n## " in text[i + len(HEAD):]:
            raise SystemExit("the existing section is not the last one; not replacing")
        RESULTS.write_text(text[:i].rstrip("\n") + "\n\n" + md.rstrip("\n") + "\n")
        return
    with open(RESULTS, "a") as fh:                    # append mode: earlier sections are never rewritten
        fh.write(("\n" if not text.endswith("\n") else "") + "\n" + md.rstrip("\n") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--no-fig", action="store_true")
    ap.add_argument("--figure-only", action="store_true")
    ap.add_argument("--replace-own", action="store_true")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    if a.figure_only:
        figure(parse_section())
        return
    md, ctx = build()
    if a.print:
        print(md)
    if not a.no_md:
        append(md, a.replace_own)
    if not a.no_fig:
        figure(parse_section() if not a.no_md else parse_section("\n" + md))


if __name__ == "__main__":
    main()
