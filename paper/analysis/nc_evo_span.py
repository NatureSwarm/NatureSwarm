#!/usr/bin/env python3
"""Analysis of the study of group-level selection with a frontier model (registrations/prereg_evo_span.md, sections
6 and 7).

Reads the line histories (experiments/nc/evo_span/evolve), the held-out episodes (experiments/nc/evo_span/episodes),
the budget plan and the spend ledger, computes the registered predictions (E1-E3), the pattern and its pre-registered
interpretation, and the secondary measures, and appends "## Group-level selection with a frontier model
(pre-registered)" to experiments/RESULTS_NC.md (re-read just before; only appended; with --replace-own a section this
script appended earlier, which must be the last section of the file, is replaced). It draws no figure: the table of
central genomes per generation and line is written so that a figure script can parse it (one row per line, columns
g0-g4, integer counts out of 10).

  python3 scripts/nc_evo_span.py [--boot 10000] [--no-md] [--replace-own] [--print] [--prereg-commit HASH TIME]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from natureswarm.rescueenv import evo_regimes as E  # noqa: E402
from natureswarm.rescueenv import evo_span as ES  # noqa: E402

OUT = ROOT / "experiments/nc/evo_span"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
HEAD = "## Group-level selection with a frontier model (pre-registered)"
REGIME = ES.REGIME
FLASH, ARGON = ES.FLASH, ES.ARGON
TRUNC = ("length", "MAX_TOKENS", "max_tokens")

# The pre-registered interpretation of each pattern (prereg section 6.4; identical text).
INTERPRETATION = {
    "A": ("Group-level selection adapted the team's organization to the model that runs it: with the frontier model "
          "the procedure kept the coordinator, with the inexpensive model it discarded it, at the same team size and "
          "with the same start, seeds and operator. This is what the span-of-control account predicts, and it gives "
          "the practical rule: evolve a team's organization with the model that will be deployed, since a design "
          "selected with an inexpensive model discards a coordinator that a frontier model runs well."),
    "A+": ("E3 supported as well: on held-out seeds the Argon coordinator rescued more than Argon's best decentralized "
           "named design, so selection tracked an advantage that also holds on worlds it never saw."),
    "A-": ("E3 not supported: the retained coordinator is not shown to be better on held-out seeds, so the claim "
           "weakens to 'the selected organization differs by model'; that it tracks the span of control is not shown."),
    "B": ("Both models' lines discarded the coordinator."),
    "B+": ("E3 supported: Argon's coordinator was better on held-out seeds, yet selection discarded it. This procedure "
           "(10 genomes, 5 generations, one training world per genome and generation) did not detect the span-of-"
           "control difference; the earlier loss of central genomes with Gemini 2.5 Flash-Lite cannot be read as more "
           "than the outcome of this procedure, and short group-level evolution is not a reliable way to choose an "
           "organization."),
    "B-": ("E3 not supported: Argon's coordinator was not better than its decentralized teams at 16 drones on held-out "
           "seeds, so discarding it was right for both models; at this team size the span-of-control difference does "
           "not change which organization selection should keep."),
    "C": ("Both models' lines kept the coordinator, so the selected organization did not depend on the model at 16 "
          "drones. If Gemini 2.5 Flash-Lite's coordinator scored below its line winners on held-out seeds, selection "
          "kept it through noise or drift; if not, its span of control covers 16 drones in this world. Either way the "
          "model-dependence claim is not supported by this study."),
    "D": ("The reverse of the prediction: the inexpensive model's lines kept the coordinator and the frontier model's "
          "lines discarded it. The span-of-control account does not explain this outcome."),
    "E": ("A mixed outcome (lines of the same model ended differently, or a line kept two or more central genomes "
          "without a central winner). With this few lines no claim is made that selection depends on the model."),
}


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def pfmt(p):
    return "-" if p is None or not np.isfinite(p) else (f"{p:.4f}" if p >= 0.0001 else "<0.0001")


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def mdir(model):
    return model.replace("/", "_")


# ----------------------------------------------------------------------------- loading
def histories(out: Path = None) -> dict:
    out = out or OUT
    res = {}
    for m in ES.MODELS:
        for ln in ES.LINES:
            p = out / "evolve" / mdir(m) / REGIME / f"line{ln}.json"
            if p.exists():
                res[(m, ln)] = json.loads(p.read_text())
    return res


def finished(H: dict) -> dict:
    return {k: h for k, h in H.items() if len(h) == E.GENERATIONS}


def winners(H: dict) -> dict:
    """(model, line) -> genome of the best genome of the final generation (finished lines only)."""
    return {k: h[-1]["population"][0]["genome"] for k, h in finished(H).items()}


def episode(model, k, seed, out: Path = None):
    p = (out or OUT) / "episodes" / mdir(model) / REGIME / k / f"s{seed}.json"
    return json.loads(p.read_text()) if p.exists() else None


def plan(out: Path = None) -> dict:
    p = (out or OUT) / "plan.json"
    return json.loads(p.read_text()) if p.exists() else {"argon_seeds": ES.ARGON_HELDOUT, "step": None}


def heldout(model, keys, seeds, out: Path = None) -> dict:
    """{key: {seed: record}} on the model's held-out seeds."""
    res = {}
    for k in keys:
        d = {s: rec for s in seeds for rec in [episode(model, k, s, out)] if rec is not None}
        if d:
            res[k] = d
    return res


def scores(T: dict, field="score") -> dict:
    return {k: {s: r["result"][field] for s, r in d.items()} for k, d in T.items()}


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


def one_sided(v, B):
    """Per-seed differences: estimate, 95% bootstrap interval, p (a) bootstrap, p (b) t test (both one-sided > 0)."""
    v = np.asarray(v, float)
    est, lo, hi = ci(v, B)
    if len(v) < 2:
        return dict(n=len(v), est=est, lo=lo, hi=hi, p_a=np.nan, p_b=np.nan, pos=int((v > 1e-9).sum()),
                    neg=int((v < -1e-9).sum()), t=np.nan, df=len(v) - 1)
    bs = boot_mean(v, B, seed=1)
    p_a = max(float((bs <= 0).mean()), 1.0 / B)
    sd = v.std(ddof=1)
    if sd > 0:
        t = v.mean() / (sd / np.sqrt(len(v)))
        p_b = float(stats.t.sf(t, len(v) - 1))
    else:
        t = np.inf if v.mean() > 0 else (-np.inf if v.mean() < 0 else 0.0)
        p_b = 0.0 if v.mean() > 0 else 1.0
    return dict(n=len(v), est=est, lo=lo, hi=hi, p_a=p_a, p_b=p_b, pos=int((v > 1e-9).sum()),
                neg=int((v < -1e-9).sum()), t=float(t), df=len(v) - 1)


def diffs(sc: dict, plus: list, minus: list, seeds: list) -> list:
    """Per seed present for every design involved: mean score of `plus` keys minus mean score of `minus` keys."""
    keys = set(plus) | set(minus)
    ss = [s for s in seeds if all(s in sc.get(k, {}) for k in keys)]
    return [float(np.mean([sc[k][s] for k in plus]) - np.mean([sc[k][s] for k in minus])) for s in ss]


def perm_p(a: list, b: list) -> float:
    """Exact one-sided permutation p of mean(a) - mean(b) over the assignments of the pooled values to groups."""
    pool, na = list(a) + list(b), len(a)
    if not a or not b:
        return np.nan
    obs = np.mean(a) - np.mean(b)
    n = hit = 0
    for idx in itertools.combinations(range(len(pool)), na):
        x = [pool[i] for i in idx]
        y = [pool[i] for i in range(len(pool)) if i not in idx]
        n += 1
        hit += (np.mean(x) - np.mean(y)) >= obs - 1e-12
    return hit / n


# ----------------------------------------------------------------------------- predictions
def central_counts(h: list) -> list:
    return [sum(p["central"] for p in gh["population"]) for gh in h]


def line_outcome(h: list) -> str:
    """keeps: the final best genome is central; drops: it is decentralized and at most 1 of 10 genomes is central;
    mixed: otherwise (prereg section 6.4)."""
    fin = h[-1]["population"]
    if fin[0]["central"]:
        return "keeps"
    return "drops" if sum(p["central"] for p in fin) <= 1 else "mixed"


def model_outcome(H: dict, model) -> str:
    oc = [line_outcome(h) for (m, ln), h in sorted(finished(H).items()) if m == model]
    if not oc:
        return "none"
    return oc[0] if len(set(oc)) == 1 and oc[0] in ("keeps", "drops") else "mixed"


def pattern(H: dict) -> str:
    a, f = model_outcome(H, ARGON), model_outcome(H, FLASH)
    if a == "keeps" and f == "drops":
        return "A"
    if a == "drops" and f == "drops":
        return "B"
    if a == "keeps" and f == "keeps":
        return "C"
    if a == "drops" and f == "keeps":
        return "D"
    return "E"


def e1(H: dict) -> dict:
    F = finished(H)
    a = [central_counts(h)[-1] / 10 for (m, ln), h in sorted(F.items()) if m == ARGON]
    f = [central_counts(h)[-1] / 10 for (m, ln), h in sorted(F.items()) if m == FLASH]
    if not a or not f:
        return dict(a=a, f=f, est=np.nan, verdict="not evaluable", perm=np.nan, fisher=np.nan)
    est = float(np.mean(a) - np.mean(f))
    if min(a) > max(f):
        verdict = "supported"
    elif est > 0:
        verdict = "partly"
    else:
        verdict = "not supported"
    na, nf = round(10 * sum(a)), round(10 * sum(f))
    fisher = float(stats.fisher_exact([[na, 10 * len(a) - na], [nf, 10 * len(f) - nf]], alternative="greater")[1])
    return dict(a=a, f=f, est=est, verdict=verdict, perm=perm_p(a, f), fisher=fisher,
                pooled=(na, 10 * len(a), nf, 10 * len(f)))


def e2(H: dict) -> dict:
    F = finished(H)
    c = [central_counts(h)[-1] for (m, ln), h in sorted(F.items()) if m == FLASH]
    k = sum(x <= 1 for x in c)
    n = len(c)
    v = "supported" if n and k == n else ("partly" if k > 0 else ("not evaluable" if n == 0 else "not supported"))
    return dict(counts=c, k=k, n=n, verdict=v)


def e3(sa: dict, seeds: list, B: int) -> dict:
    """Argon held-out: the coordinator minus Argon's best decentralized named design (highest held-out mean among
    threshold2, Mosaic and neighbour-only Mosaic), per seed."""
    nm = ES.named_genomes()
    cand = [(np.mean(list(sa[E.key(nm[n])].values())), n) for n in ES.DECENTRAL_NAMED if E.key(nm[n]) in sa]
    if "coordinator" not in sa or not cand:
        return dict(best=None, n=0, est=np.nan, lo=np.nan, hi=np.nan, p_a=np.nan, p_b=np.nan, pos=0, neg=0, t=np.nan,
                    df=-1, verdict="not evaluable")
    best = max(cand)[1]
    v = diffs(sa, ["coordinator"], [E.key(nm[best])], seeds)
    r = one_sided(v, B)
    r["best"] = best
    r["verdict"] = ("supported" if r["p_a"] < 0.05 and r["p_b"] < 0.05 else "bootstrap only" if r["p_a"] < 0.05 else
                    "t test only" if r["p_b"] < 0.05 else "not supported")
    return r


# ----------------------------------------------------------------------------- spend
def ledger(out: Path = None) -> list:
    p = (out or OUT) / "spend.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def spend(out: Path = None) -> dict:
    rows = ledger(out)
    by = defaultdict(lambda: [0, 0.0, 0.0])
    procs, closed = [], set()
    for r in rows:
        if r["row"] in ("episode", "check"):
            why = r.get("why") or r.get("row")
            part = why.split("/g")[0] if why.startswith(REGIME + "/line") else why
            k = (r.get("stage", "check"), r.get("model", ""), part)
            by[k][0] += 1 if r["row"] == "episode" else 0
            by[k][1] += float(r.get("api_usd", 0.0))
            by[k][2] += float(r.get("list_usd", 0.0) or 0.0)
        elif r["row"] == "process":
            procs.append(r)
            closed.add(r.get("proc"))
    failed = sum(max(0.0, float(p.get("client_api_usd", 0.0)) - float(p.get("api_usd_episodes", 0.0))) for p in procs)
    for f in ((out or OUT) / "procs").glob("*.json") if ((out or OUT) / "procs").exists() else []:
        p = json.loads(f.read_text())                 # a process that ended without its process row (crash)
        if p.get("proc") not in closed:
            failed += max(0.0, float(p.get("client_api_usd", 0.0)) - float(p.get("api_usd_episodes", 0.0)))
    total = sum(v[1] for v in by.values()) + failed
    return {"by": dict(by), "procs": procs, "failed": failed, "total": total,
            "notes": [r for r in rows if r["row"] == "note"], "fails": [r for r in rows if r["row"] == "failed"]}


# ----------------------------------------------------------------------------- text helpers
def mech_text(g) -> str:
    m = E.mechanisms(g)
    f = m["family"]
    if f == "mosaic":
        on = [n for n in ("coverage", "status", "verify", "majority", "pairing") if m[n]]
        return (f"Mosaic with {m['relay']} relay, " + (f"fade {m['fade']} ticks" if m["fade"] else "no fade")
                + (", " + ", ".join(on) if on else ", no other component"))
    if f == "threshold":
        on = [n for n in ("local", "areas", "adaptive") if m[n]]
        return "threshold with " + (", ".join(on) if on else "no fix")
    return ES.label(g)


def mean_of(d: dict) -> float:
    return float(np.mean(list(d.values()))) if d else np.nan


# ----------------------------------------------------------------------------- build
def build(B: int, out: Path = None, prereg: tuple = None) -> tuple:
    out = out or OUT
    ES.register()
    H = histories(out)
    F = finished(H)
    W = winners(H)
    P = plan(out)
    k_ar = int(P.get("argon_seeds") or ES.ARGON_HELDOUT)
    seeds = {FLASH: ES.heldout_seeds(FLASH), ARGON: ES.heldout_seeds(ARGON, k_ar)}
    nm = ES.named_genomes()
    wk = {k: E.key(g) for k, g in W.items()}
    keys = {}
    for m in ES.MODELS:
        ks = [E.key(nm[n]) for n in ES.heldout_named(m)]
        src = ES.MODELS if m == FLASH else ES.MODELS        # Argon: transfer designs (Flash-Lite winners) if run
        ks += [wk[(mm, ln)] for mm in src for ln in ES.LINES if (mm, ln) in wk]
        keys[m] = list(dict.fromkeys(ks))
    T = {m: heldout(m, keys[m], seeds[m], out) for m in ES.MODELS}
    SC = {m: scores(T[m]) for m in ES.MODELS}
    EF = {m: scores(T[m], "auc") for m in ES.MODELS}
    R1, R2, R3_ = e1(H), e2(H), e3(SC[ARGON], seeds[ARGON], B)
    pat = pattern(H)
    S = spend(out)
    L = [HEAD, ""]
    n_ep = len([p for p in (out / "episodes").rglob("s*.json")]) if (out / "episodes").exists() else 0
    reg = (f"commit {prereg[0]}, {prereg[1]}" if prereg else "commit and time in the pre-registration's header")
    L += [("Pre-registered in paper_nc/notes/prereg_evo_span.md (" + reg + ", before any language-model episode of "
           "this study; amendments in its section 11). Code: rescueenv/evo_span.py (regime R3, held-out designs and "
           "seeds), scripts/nc_evo_span_run.py (runner; the evolution runner's code path), scripts/nc_evo_span.py (this "
           "analysis), tests/test_evo_span.py; episodes in experiments/nc/evo_span. Genome, mutation, stratified start, "
           "selection and the building of every design are those of the evolution-across-regimes study "
           "(rescueenv/evo_regimes.py, unchanged). Stored episodes (training and held-out; pilot not counted): "
           f"{n_ep}."), "",
          ("Regime R3: the span-of-control world (simple type) with 16 drones in two districts (each a standard world of "
           "rescue-clustered with its own base and 8 drones), the drones' standard radio and, as in the span study, the "
           "base station network reaching every drone. Models: Gemini 2.5 Flash-Lite (temperature 0.7, 700-token "
           "replies, no thinking) and Gemini 4 Argon (OpenRouter google/gemini-4-argon, its default reasoning, "
           "temperature 0.7, 2,000-token drone replies; coordinators 2,000 + 40 tokens per idle drone for both models). "
           "Evolution per line: 10 genomes (5 central, 5 self-deciding, one per channel), 5 generations, one fresh "
           "training world per generation shared by all genomes of the generation, fitness = fraction rescued, the best "
           "half survives, mutants of binary-tournament parents fill the rest. Line k of both models has the same start "
           "and training seeds. Central = coordinator or two-level coordinator; decentralized = every drone decides for "
           "itself. Held-out seeds 400-409 (Gemini 2.5 Flash-Lite) and " + f"400-{399 + k_ar}" + " (Gemini 4 Argon; "
           f"budget-rule step {P.get('step')}). The roost is called Mosaic."), ""]
    # ---- summary
    cc = {k: central_counts(h) for k, h in sorted(H.items())}
    oc = {k: line_outcome(h) for k, h in sorted(F.items())}
    txt = ("Central genomes (of 10) by generation: " + "; ".join(
        f"{ES.MSHORT[m]} line {ln} " + ", ".join(map(str, c)) for (m, ln), c in cc.items()) + ". ")
    txt += ("Line winners: " + "; ".join(f"{ES.MSHORT[m]} line {ln}: {mech_text(g)}" for (m, ln), g in sorted(W.items()))
            + ". ")
    txt += (f"E1 (final central share higher with Argon): Argon {', '.join(f'{x:.1f}' for x in R1['a'])}, Flash-Lite "
            f"{', '.join(f'{x:.1f}' for x in R1['f'])}; difference {s3(R1['est'])}; {R1['verdict']} (exact permutation "
            f"p over lines {pfmt(R1['perm'])}). ")
    txt += (f"E2 (Flash-Lite lines end with at most 1 central genome): {R2['k']} of {R2['n']} ({', '.join(map(str, R2['counts']))}"
            f"), {R2['verdict']}. ")
    if R3_["best"]:
        txt += (f"E3 (held-out, Argon coordinator minus Argon's best decentralized named design, "
                f"{ES.NAMED_LABEL[R3_['best']]}): {s3(R3_['est'])} [{s3(R3_['lo'])}, {s3(R3_['hi'])}] over {R3_['n']} "
                f"seeds, {R3_['verdict']} (p(a) {pfmt(R3_['p_a'])}, p(b) {pfmt(R3_['p_b'])}). ")
    else:
        txt += "E3: not evaluable. "
    po = {"keeps": "keeps the coordinator", "drops": "drops the coordinator", "mixed": "mixed", "none": "no finished line"}
    txt += (f"Pattern {pat} (Argon: {po[model_outcome(H, ARGON)]}; Flash-Lite: {po[model_outcome(H, FLASH)]}). "
            f"API spend, pilot and checks included: US${S['total']:.2f} (cap US$90).")
    L += ["### Summary", "", txt, ""]
    # ---- interpretation
    it = INTERPRETATION[pat]
    if pat in ("A", "B") and R3_["best"]:
        it += " " + INTERPRETATION[pat + ("+" if R3_["verdict"] == "supported" else "-")]
    L += ["### Pre-registered interpretation of the observed pattern", "",
          ("Patterns (prereg section 6.4): a line keeps the coordinator if its final best genome is central and drops it "
           "if its final best genome is decentralized and at most 1 of its 10 final genomes is central; a model keeps "
           "(drops) it if all its finished lines do. A: Argon keeps, Flash-Lite drops; B: both drop; C: both keep; D: "
           "Flash-Lite keeps, Argon drops; E: anything else."), "",
          f"Observed: pattern {pat}. " + it, ""]
    # ---- E1-E3 table
    L += ["### Pre-registered primary predictions", ""]
    rows = []
    rows.append(["E1", "final-generation central share higher with Gemini 4 Argon than with Gemini 2.5 Flash-Lite "
                 "(rule: every Argon line above every Flash-Lite line; partly: higher mean only)",
                 f"Argon {', '.join(f'{x:.1f}' for x in R1['a'])}; Flash-Lite {', '.join(f'{x:.1f}' for x in R1['f'])}; "
                 f"mean difference {s3(R1['est'])}; exact permutation p over lines {pfmt(R1['perm'])} (its minimum "
                 f"with {len(R1['a'])} + {len(R1['f'])} lines is "
                 f"{pfmt(1 / max(1, len(list(itertools.combinations(range(len(R1['a']) + len(R1['f'])), len(R1['a']))))))})",
                 R1["verdict"]])
    rows.append(["E2", "Gemini 2.5 Flash-Lite: at most 1 of 10 central genomes in every line's final generation",
                 f"{R2['k']} of {R2['n']} lines (final central genomes {', '.join(map(str, R2['counts']))})", R2["verdict"]])
    if R3_["best"]:
        rows.append(["E3", "held-out, Gemini 4 Argon: coordinator minus Argon's best decentralized named design > 0 "
                     "(per seed; (a) bootstrap, (b) t test, one-sided; supported if both p < 0.05)",
                     f"best decentralized: {ES.NAMED_LABEL[R3_['best']]}; {s3(R3_['est'])} [{s3(R3_['lo'])}, "
                     f"{s3(R3_['hi'])}], seeds {R3_['n']}, for / against {R3_['pos']} / {R3_['neg']}, p(a) "
                     f"{pfmt(R3_['p_a'])}, t {R3_['t']:.2f}, df {R3_['df']}, p(b) {pfmt(R3_['p_b'])}", R3_["verdict"]])
    else:
        rows.append(["E3", "held-out, Gemini 4 Argon: coordinator minus Argon's best decentralized named design > 0",
                     "not evaluable", "not evaluable"])
    L += md_table(["prediction", "rule or test", "outcome", "verdict"], rows) + [""]
    if np.isfinite(R1.get("fisher", np.nan)):
        na, ta, nf, tf = R1["pooled"]
        L += [(f"Pooled across lines (descriptive, not the verdict): {na} of {ta} final Argon genomes and {nf} of {tf} "
               f"final Flash-Lite genomes were central; one-sided Fisher exact p {pfmt(R1['fisher'])}. Genomes of a line "
               "descend from common parents and meet the same training worlds, so this p treats dependent units as "
               "independent and overstates the evidence; the line is the unit of the verdict."), ""]
    # ---- S1: central genomes per generation and line (figure data)
    L += ["### Central genomes per generation and line", "",
          ("Number of central genomes (coordinator or two-level coordinator) of the 10 genomes of each generation; one row "
           "per line, columns g0-g4 (the start is 5). Line k of both models has the same start and training seeds."), ""]
    rows = [[ES.MLABEL[m], ln] + [str(x) for x in c] + [""] * (E.GENERATIONS - len(c)) for (m, ln), c in cc.items()]
    L += md_table(["model", "line"] + [f"g{g}" for g in range(E.GENERATIONS)], rows) + [""]
    L += ["Central share by generation, mean over each model's lines:", ""]
    rows = []
    for m in ES.MODELS:
        cs = [c for (mm, ln), c in cc.items() if mm == m]
        if cs:
            G = min(len(c) for c in cs)
            rows.append([ES.MLABEL[m], len(cs)] + [f"{np.mean([c[g] for c in cs]) / 10:.2f}" for g in range(G)]
                        + [""] * (E.GENERATIONS - G))
    L += md_table(["model", "lines"] + [f"g{g}" for g in range(E.GENERATIONS)], rows) + [""]
    # ---- evolution detail
    L += ["### Evolution: best genome and population by generation", "",
          "Fitness: fraction rescued on the generation's training world. Composition: expressed families of the 10 genomes.", ""]
    rows = []
    for (m, ln), h in sorted(H.items()):
        for gh in h:
            pop = gh["population"]
            fam = Counter(E.FAMILY_LABEL[p["family"]] for p in pop)
            rows.append([ES.MSHORT[m], ln, gh["generation"], ", ".join(map(str, gh["seeds"])), ES.label(pop[0]["key"]),
                         f3(pop[0]["fitness"]), f3(np.mean([p["fitness"] for p in pop])),
                         sum(p["central"] for p in pop), "; ".join(f"{k} {v}" for k, v in fam.most_common())])
    L += md_table(["model", "line", "generation", "training seed", "best genome", "best fitness", "mean fitness",
                   "central genomes", "composition"], rows) + [""]
    # S6 selection differential
    L += [("Selection differential (secondary, descriptive): in each generation that holds both central and decentralized "
           "genomes, the fitness of the best central genome minus that of the best decentralized genome on the same "
           "training world; mean over a model's line-generations with a 95% bootstrap interval (line-generations of a "
           "line share genomes, so the interval is descriptive)."), ""]
    rows = []
    for m in ES.MODELS:
        v, w_ = [], []
        for (mm, ln), h in sorted(H.items()):
            if mm != m:
                continue
            for gh in h:
                c = [p["fitness"] for p in gh["population"] if p["central"]]
                d = [p["fitness"] for p in gh["population"] if not p["central"]]
                if c and d:
                    v.append(max(c) - max(d))
                    w_.append(np.mean(c) - np.mean(d))
        if v:
            a_, lo_, hi_ = ci(v, B)
            b_, blo, bhi = ci(w_, B)
            rows.append([ES.MLABEL[m], len(v), f"{s3(a_)} [{s3(lo_)}, {s3(hi_)}]", f"{s3(b_)} [{s3(blo)}, {s3(bhi)}]",
                         f"{sum(x > 0 for x in v)} / {sum(x < 0 for x in v)}"])
    L += md_table(["model", "line-generations", "best central minus best decentralized", "mean central minus mean "
                   "decentralized", "central ahead / behind"], rows) + [""]
    # S7 training scores by family
    L += ["Training scores by family (secondary): mean fraction rescued over every evaluation of a genome of the family "
          "(all generations and lines of the model), and the number of evaluations.", ""]
    rows = []
    for m in ES.MODELS:
        acc = defaultdict(list)
        for (mm, ln), h in H.items():
            if mm == m:
                for gh in h:
                    for p_ in gh["population"]:
                        acc[p_["family"]] += list(p_["scores"].values())
        if acc:
            rows.append([ES.MLABEL[m]] + [f"{np.mean(acc[f]):.3f} ({len(acc[f])})" if acc[f] else "-" for f in E.FAMILIES])
    L += md_table(["model"] + [E.FAMILY_LABEL[f] for f in E.FAMILIES], rows) + [""]
    # ---- winners and final genomes
    L += ["### Final genomes and winners", ""]
    rows = []
    for (m, ln), g in sorted(W.items()):
        me = E.mechanisms(g)
        parts = [f"{k} {('on' if v else 'off') if isinstance(v, bool) else v}" for k, v in me.items()
                 if k not in ("central", "family")]
        fin = F[(m, ln)][-1]["population"][0]
        rows.append([ES.MLABEL[m], ln, ES.label(g), E.FAMILY_LABEL[me["family"]], "yes" if me["central"] else "no",
                     "; ".join(parts) or "-", f3(fin["fitness"]), oc[(m, ln)]])
    L += md_table(["model", "line", "winner", "family", "central", "mechanisms", "final fitness", "line outcome"], rows) + [""]
    L += ["Final generation of each line (the 10 genomes, best first; fitness on the final training world):", ""]
    rows = []
    for (m, ln), h in sorted(F.items()):
        rows.append([ES.MSHORT[m], ln, "; ".join(f"{ES.label(p['key'])} {p['fitness']:.3f}" for p in h[-1]["population"])])
    L += md_table(["model", "line", "final genomes"], rows) + [""]
    # ---- held-out
    won = defaultdict(list)
    for (m, ln), k in wk.items():
        won[k].append(f"{ES.MSHORT[m]} line {ln}")
    order = list(dict.fromkeys(keys[FLASH] + keys[ARGON]))
    L += ["### Held-out test by model and design", "",
          (f"Fraction rescued, mean over held-out seeds with the 95% bootstrap interval ({B} resamples) and n = seeds; "
           "efficiency (mean fraction rescued over the 60 ticks) and list price per episode (US$) in the last columns. "
           "Winner rows name the lines whose winner the design is. Gemini 2.5 Flash-Lite runs every named design and "
           "every line winner of either model; Gemini 4 Argon the coordinator, threshold2, Mosaic, neighbour-only "
           "Mosaic and its own line winners (and the Flash-Lite winners if the transfer stage ran)."), ""]
    rows = []
    for m in ES.MODELS:
        for k in order:
            if k not in SC[m]:
                continue
            v = list(SC[m][k].values())
            a_, lo_, hi_ = ci(v, B)
            rows.append([ES.MLABEL[m], ES.label(k) + (f" (winner {', '.join(won[k])})" if won[k] else ""),
                         f"{f3(a_)} [{f3(lo_)}, {f3(hi_)}]", len(v), f3(mean_of(EF[m][k])),
                         f"{np.mean([r['llm']['cost_usd'] for r in T[m][k].values()]):.4f}"])
    L += md_table(["model", "design", "fraction rescued [95% CI]", "n", "efficiency", "US$ per episode"], rows) + [""]
    # ---- secondary held-out comparisons
    L += ["### Secondary held-out comparisons (descriptive, no correction)", "",
          "Per seed on the model's held-out seeds; 95% bootstrap intervals (two-sided). A line winner counts once per line.", ""]
    sec = []
    for m in ES.MODELS:
        own = [wk[(m, ln)] for ln in ES.LINES if (m, ln) in wk]
        if own and "coordinator" in SC[m]:
            v = diffs(SC[m], own, ["coordinator"], seeds[m])
            a_, lo_, hi_ = ci(v, B)
            sec.append(["S3", ES.MLABEL[m], "the model's line winners minus its coordinator", len(v),
                        f"{s3(a_)} [{s3(lo_)}, {s3(hi_)}]"])
        named = [(mean_of(SC[m][E.key(nm[n])]), n) for n in ES.heldout_named(m) if E.key(nm[n]) in SC[m]]
        if own and named:
            bn = max(named)[1]
            v = diffs(SC[m], own, [E.key(nm[bn])], seeds[m])
            a_, lo_, hi_ = ci(v, B)
            sec.append(["S4", ES.MLABEL[m], f"the model's line winners minus its best named design ({ES.NAMED_LABEL[bn]})",
                        len(v), f"{s3(a_)} [{s3(lo_)}, {s3(hi_)}]"])
        other = [wk[(o, ln)] for o in ES.MODELS if o != m for ln in ES.LINES if (o, ln) in wk]
        if own and other and all(k in SC[m] for k in other):
            v = diffs(SC[m], own, other, seeds[m])
            a_, lo_, hi_ = ci(v, B)
            sec.append(["S5", ES.MLABEL[m], "transfer: the model's own line winners minus the other model's line winners, "
                        "both run with this model", len(v), f"{s3(a_)} [{s3(lo_)}, {s3(hi_)}]"])
    if "coordinator" in SC[ARGON]:
        for n in ES.DECENTRAL_NAMED:
            k = E.key(nm[n])
            if k in SC[ARGON]:
                v = diffs(SC[ARGON], ["coordinator"], [k], seeds[ARGON])
                a_, lo_, hi_ = ci(v, B)
                sec.append(["S9", ES.MLABEL[ARGON], f"coordinator minus {ES.NAMED_LABEL[n]}", len(v),
                            f"{s3(a_)} [{s3(lo_)}, {s3(hi_)}]"])
        dk = [E.key(nm[n]) for n in ES.DECENTRAL_NAMED if E.key(nm[n]) in SC[ARGON]]
        ss = [s for s in seeds[ARGON] if all(s in SC[ARGON][k] for k in dk + ["coordinator"])]
        if dk and ss:
            v = [SC[ARGON]["coordinator"][s] - max(SC[ARGON][k][s] for k in dk) for s in ss]
            a_, lo_, hi_ = ci(v, B)
            sec.append(["S9", ES.MLABEL[ARGON], "coordinator minus the per-seed best of the three decentralized named "
                        "designs", len(v), f"{s3(a_)} [{s3(lo_)}, {s3(hi_)}]"])
        for (m, ln), k in sorted(wk.items()):
            if m == ARGON and not E.is_central(W[(m, ln)]) and k in SC[ARGON]:
                v = diffs(SC[ARGON], ["coordinator"], [k], seeds[ARGON])
                a_, lo_, hi_ = ci(v, B)
                sec.append(["S9", ES.MLABEL[ARGON], f"coordinator minus the Argon line {ln} winner ({ES.label(k)})", len(v),
                            f"{s3(a_)} [{s3(lo_)}, {s3(hi_)}]"])
    if "coordinator" in SC[FLASH]:
        named = [(mean_of(SC[FLASH][E.key(nm[n])]), n) for n in ES.heldout_named(FLASH)
                 if n not in E.CENTRAL and E.key(nm[n]) in SC[FLASH]]
        if named:
            bn = max(named)[1]
            v = diffs(SC[FLASH], ["coordinator"], [E.key(nm[bn])], seeds[FLASH])
            a_, lo_, hi_ = ci(v, B)
            sec.append(["S9", ES.MLABEL[FLASH], f"coordinator minus Flash-Lite's best decentralized named design "
                        f"({ES.NAMED_LABEL[bn]}; the counterpart of E3)", len(v), f"{s3(a_)} [{s3(lo_)}, {s3(hi_)}]"])
    L += md_table(["measure", "model", "comparison", "seeds", "estimate [95% CI]"], sec) + [""]
    L += exploratory(H, F, T, SC, seeds, keys, won)
    # ---- calls, tokens, cost
    L += ["### Calls, tokens and cost", "",
          ("By model and stage: episodes stored, calls, input and output tokens (output includes reasoning), list price "
           "(cached calls priced as when made), API spend recorded with the episodes (uncached calls), truncated replies "
           "and parse failures per 1000 calls, median wall time per episode."), ""]
    tot = defaultdict(lambda: np.zeros(8))
    walls = defaultdict(list)
    pf = defaultdict(lambda: np.zeros(3))
    if (out / "episodes").exists():
        for p in (out / "episodes").rglob("s*.json"):
            rec = json.loads(p.read_text())
            why = str(rec.get("why", ""))
            st = "evolution" if why.startswith(REGIME + "/line") else why
            ll = rec["llm"]
            tr = sum(1 for c in rec["calls"] if str(c[5]) in TRUNC)
            k = (rec["model"], st)
            tot[k] += [1, ll["calls"], ll["prompt_tokens"], ll["output_tokens"], ll["cost_usd"], rec["api"]["cost_usd"],
                       tr, ll["parse_failures"]]
            walls[k].append(rec.get("wall_s", 0.0))
            pf[(rec["model"], rec["family"])] += [ll["parse_failures"], tr, ll["calls"]]
    L += md_table(["model", "stage", "episodes", "calls", "input tokens", "output tokens", "list price ($)",
                   "API spend ($)", "truncated per 1000", "parse failures per 1000", "median wall (s)"],
                  [[ES.MLABEL.get(k[0], k[0]), k[1], int(v[0]), f"{int(v[1]):,}", f"{int(v[2]):,}", f"{int(v[3]):,}",
                    f"{v[4]:.2f}", f"{v[5]:.2f}", f"{1000 * v[6] / max(1, v[1]):.1f}", f"{1000 * v[7] / max(1, v[1]):.1f}",
                    f"{np.median(walls[k]):.0f}"] for k, v in sorted(tot.items())]) + [""]
    if pf:
        L += ["Parse failures and truncated replies per 1000 calls by model and family: " + "; ".join(
            f"{ES.MSHORT.get(m, m)} {E.FAMILY_LABEL[f]} {1000 * v[0] / max(1, v[2]):.1f} / {1000 * v[1] / max(1, v[2]):.1f}"
            for (m, f), v in sorted(pf.items())) + ".", ""]
    # cost per line
    rows = []
    for (m, ln), h in sorted(H.items()):
        api = sum(v[1] for (st, mm, part), v in S["by"].items() if mm == m and part == f"{REGIME}/line{ln}")
        eps = sum(v[0] for (st, mm, part), v in S["by"].items() if mm == m and part == f"{REGIME}/line{ln}")
        lp = sum(v[2] for (st, mm, part), v in S["by"].items() if mm == m and part == f"{REGIME}/line{ln}")
        evals = sum(len(gh["population"]) for gh in h)
        rows.append([ES.MLABEL[m], ln, len(h), evals, eps, f"{api:.2f}", f"{lp:.2f}"])
    L += ["Cost per line (secondary): generations, genome evaluations, distinct episodes run (genomes with the same "
          "expressed genes share an episode on a world), API spend and list price from the ledger.", ""]
    L += md_table(["model", "line", "generations", "evaluations", "episodes run", "API spend ($)", "list price ($)"], rows) + [""]
    # ---- spend
    L += ["### Spend", "", "API spend of uncached calls from the ledger (experiments/nc/evo_span/spend.jsonl):", ""]
    L += md_table(["stage", "model", "part", "episodes", "API spend ($)", "list price ($)"],
                  [[k[0], ES.MLABEL.get(k[1], k[1]), k[2], v[0], f"{v[1]:.3f}", f"{v[2]:.3f}"] for k, v in sorted(S["by"].items())]
                  + [["failed attempts", "", "", "", f"{S['failed']:.3f}", ""],
                     ["total", "", "", sum(v[0] for v in S["by"].values()), f"{S['total']:.3f}", ""]]) + [""]
    if S["procs"]:
        L += ["Runner processes (client totals): " + "; ".join(
            f"{p['proc']}: {p['episodes_run']} episodes run, US${p['client_api_usd']:.3f}" for p in S["procs"]) + ".", ""]
    if S["notes"]:
        L += ["Ledger notes: " + "; ".join(f"{r['t']} {r['note']}" + (f" (step {r.get('step')}, Argon line 1 "
                                                                       f"{r.get('argon_line1')}, Argon seeds "
                                                                       f"{r.get('argon_seeds')})" if 'step' in r else "")
                                           for r in S["notes"]) + ".", ""]
    if S["fails"]:
        L += [f"Failed attempts rerun from the call cache: {len(S['fails'])}.", ""]
    L += ["### Files", "",
          ("paper_nc/notes/prereg_evo_span.md, rescueenv/evo_span.py, scripts/nc_evo_span_run.py, scripts/nc_evo_span.py, "
           "tests/test_evo_span.py, experiments/nc/evo_span (episodes, line histories, plan.json, spend.jsonl; per-call "
           "logs gzipped and kept out of git)."), ""]
    ctx = dict(H=H, W=W, T=T, SC=SC, E1=R1, E2=R2, E3=R3_, pattern=pat, S=S, plan=P, seeds=seeds)
    return "\n".join(L), ctx


# ----------------------------------------------------------------------------- exploratory (added after the results)
def exploratory(H, F, T, SC, seeds, keys, won) -> list:
    """Exploratory, added after the results were seen (prereg amendment A2; not pre-registered): where the central
    genomes of each final generation came from, the per-seed Argon held-out scores, and Argon's cost per design."""
    L = ["### Exploratory (added after seeing the results; not pre-registered)", "",
         ("Central genomes in each line's final generation: their ranks in the generation (1 = best) and their origin "
          "(a survivor of generation 3, or a new mutant made for generation 4, evaluated once). Positions 0-4 of a "
          "generation are the survivors, 5-9 the mutants."), ""]
    rows, read = [], []
    for (m, ln), h in sorted(F.items()):
        fin = h[-1]["population"]
        cen = [(i + 1, "survivor" if p["position"] < len(fin) // 2 else "new mutant", ES.label(p["key"]))
               for i, p in enumerate(fin) if p["central"]]
        g3 = sum(p["central"] for p in h[-2]["population"]) if len(h) >= 2 else "-"
        rows.append([ES.MSHORT[m], ln, g3, len(cen), "; ".join(f"rank {r} ({o}, {k})" for r, o, k in cen) or "-"])
        if m == FLASH and cen and not fin[0]["central"]:
            org = sorted({o for _, o, _ in cen})
            read.append(f"{len(cen)} central genome{'s' if len(cen) > 1 else ''} in Flash-Lite line {ln}'s final "
                        f"generation (rank{'s' if len(cen) > 1 else ''} " + " and ".join(str(r) for r, _, _ in cen)
                        + f"; {' and '.join(org)}{'s' if len(cen) > 1 and org == ['new mutant'] else ''}), "
                        f"after {g3} in generation 3")
    sa = SC[ARGON]
    ks = [k for k in keys[ARGON] if k in sa]
    txt = "Reading (exploratory): "
    if read:
        txt += ("E2 and the pattern rule register a mixed Flash-Lite line because of " + "; ".join(read)
                + ": central genomes reappeared only as fresh mutants ranked at the bottom. ")
    nm = ES.named_genomes()
    near = [k for k in ["coordinator"] + [E.key(nm[n]) for n in ES.DECENTRAL_NAMED] if k in sa]
    if "coordinator" in sa and len(near) > 1:
        top = [k for k in near if mean_of(sa[k]) >= mean_of(sa["coordinator"]) - 0.03]
        cc = np.mean([r["llm"]["cost_usd"] for r in T[ARGON]["coordinator"].values()])
        if len(top) > 1:
            dec = [k for k in top if k != "coordinator"]
            dc = np.mean([np.mean([r["llm"]["cost_usd"] for r in T[ARGON][k].values()]) for k in dec])
            items = [f"the coordinator ({f3(mean_of(sa['coordinator']))})"] + [f"{ES.label(k)} ({f3(mean_of(sa[k]))})"
                                                                               for k in dec]
            txt += ("With Argon, " + ", ".join(items[:-1]) + " and " + items[-1] + " were within 0.03 of each other on the held-out "
                f"seeds, near the ceiling ({max(sum(1 for v in sa[k].values() if v >= 1 - 1e-9) for k in top)} of "
                f"{len(seeds[ARGON])} seeds at 1.000 for the best of them), so E3 had little room; the coordinator cost "
                f"US${cc:.2f} per episode against US${dc:.2f} for "
                + ("that design" if len(dec) == 1 else "those designs") + f" ({cc / dc:.2f} times).")
    L += [txt, ""]
    L += md_table(["model", "line", "central genomes in g3", "in g4", "the g4 central genomes"], rows) + [""]
    if ks:
        L += [("Gemini 4 Argon, held-out fraction rescued per seed, and list price per episode relative to the Argon "
               "coordinator (mean over the seeds):"), ""]
        c0 = np.mean([r["llm"]["cost_usd"] for r in T[ARGON]["coordinator"].values()]) if "coordinator" in T[ARGON] else np.nan
        rows = []
        for k in ks:
            cost = np.mean([r["llm"]["cost_usd"] for r in T[ARGON][k].values()])
            rows.append([ES.label(k) + (f" (winner {', '.join(won[k])})" if won[k] else "")]
                        + [f3(sa[k].get(s, np.nan)) for s in seeds[ARGON]]
                        + [f3(mean_of(sa[k])), sum(1 for v in sa[k].values() if v >= 1 - 1e-9),
                           f"{cost:.3f}", f"{cost / c0:.1f}" if np.isfinite(c0) else "-"])
        L += md_table(["design"] + [f"s{s}" for s in seeds[ARGON]] + ["mean", "seeds at 1.000", "US$ per episode",
                                                                       "cost / coordinator"], rows) + [""]
    return L


# ----------------------------------------------------------------------------- main
def append(md: str, replace_own: bool, path: Path = None):
    path = path or RESULTS
    text = path.read_text()                          # re-read just before appending
    if HEAD + "\n" in text:
        if not replace_own:
            raise SystemExit(f"{HEAD} already in {path}; use --replace-own to replace this script's own section")
        i = text.index(HEAD + "\n")
        after = text[i + len(HEAD):]
        if "\n## " in after:
            raise SystemExit("the existing section is not the last one; not replacing")
        text = text[:i].rstrip("\n") + "\n"
    path.write_text(text.rstrip("\n") + "\n\n" + md.rstrip("\n") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--replace-own", action="store_true")
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--prereg-commit", nargs=2, metavar=("HASH", "TIME"))
    a = ap.parse_args()
    md, _ = build(a.boot, prereg=tuple(a.prereg_commit) if a.prereg_commit else None)
    if a.print:
        print(md)
    if not a.no_md:
        append(md, a.replace_own)


if __name__ == "__main__":
    main()
