#!/usr/bin/env python3
"""Analysis of the clean replication of the text task (pre-registered in registrations/prereg_text_task_clean.md).

The registered analysis of the original study (scripts/nc_text.py, unchanged) is run on the clean episodes
(experiments/nc/text_task_clean/episodes): the same primary tests T1-T4 (same units, methods, Holm correction and decision
rule), the same secondary tests and tables, with the per-case coordinator ("percase") added to the tables. Added here, as
registered in sections 2, 7 and 8 of the pre-registration: the generator change and the no-model cue checks, the
per-case coordinator's comparisons, the share of wrong answers with the evidence in the prompt, how often answers follow
the unreliable statement, local and far cases by model, Argon's far cases (MC1), the descriptive comparison with the
original run (paired by case), and the spend against the US$40 cap.

Appends (append only; if it is already the file's last section it is replaced, nothing else is touched) the section
"## A text-based team task without generator cues (pre-registered replication)" at the end of experiments/RESULTS_NC.md.

  python3 scripts/nc_text_clean.py [--boot 10000] [--no-md] [--print]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_text as NT  # noqa: E402  (the registered analysis; its module globals are re-pointed in configure())
from natureswarm.textenv import cases as TC  # noqa: E402

OUT = ROOT / "experiments/nc/text_task_clean"
EP = OUT / "episodes"
LEDGER = OUT / "spend.jsonl"
DRY = OUT / "dry_run.json"
CUES = OUT / "cue_check.json"
EP_ORIG = ROOT / "experiments/nc/text_task/episodes"
OUT_MD = ROOT / "experiments/RESULTS_NC.md"
HEAD = "## A text-based team task without generator cues (pre-registered replication)"
PREREG_COMMIT, PREREG_TIME = "3eaeb56", "2026-11-04 07:10:02 UTC"
CAP = 40.0
CHEAP, ARGON, MEAN3 = NT.CHEAP, NT.ARGON, NT.MEAN3
DESIGNS5 = ["coordinator", "board", "neighbour", "threshold", "solitary"]
DESIGNS6 = DESIGNS5 + ["percase"]
SIZES = NT.SIZES
f3, s3, pfmt, md_table = NT.f3, NT.s3, NT.pfmt, NT.md_table


def configure(ledger: Path = LEDGER):
    NT.EP, NT.LEDGER, NT.DRY, NT.HEAD = EP, ledger, DRY, HEAD
    NT.DESIGNS = list(DESIGNS6)
    NT.DLABEL["percase"] = "coordinator, one call per case"
    NT.posthoc_lines = lambda cs: []          # the original's post-hoc cue section; this study's checks are below
    NT.spend_lines = lambda: []               # replaced by spend() below (US$40 cap, own ledger)


def DL(d):
    return NT.DLABEL.get(d, d)


# ----------------------------------------------------------------------------- loading
@lru_cache(maxsize=None)
def _team(n, inst, team, clean):
    return TC.make_team(n, inst, team, clean=clean)


def load_recs(ep: Path) -> list:
    return [json.loads(p.read_text()) for p in sorted(ep.glob("*/*/n*/i*_t*.json"))]


def frames(recs: list, clean: bool) -> tuple:
    """NT.frames plus, per case, the answer, the suspect the statement favours, the accused, and per episode the
    cached calls."""
    ep, cs = NT.frames(recs)
    ans, subj, accd = [], [], []
    for r in recs:
        tm = _team(r["n"], r["inst"], r["team"], clean)
        for c in r["cases"]:
            k = tm.cases[c["case"]]
            ans.append(c.get("answer"))
            subj.append(k.subject)
            accd.append(k.accused)
    if len(cs):
        cs["answer"] = pd.array([np.nan if a is None else a for a in ans], dtype="float")
        cs["subject"] = subj
        cs["accused"] = pd.array([np.nan if a is None else a for a in accd], dtype="float")
        cs["follows"] = (cs.answer == cs.subject).astype(bool)
        cs["names_accused"] = (cs.answer == cs.accused).astype(bool)
    if len(ep):
        ep["cached"] = [int((r.get("api") or {}).get("cached", 0)) for r in recs]
    return ep, cs


# ----------------------------------------------------------------------------- pieces
def split_sections(text: str) -> tuple:
    """(head block, {title: block}) of a section built by NT.build."""
    parts = text.split("\n### ")
    out = {}
    for p in parts[1:]:
        title = p.split("\n", 1)[0].strip()
        out[title] = "### " + p.rstrip("\n") + "\n"
    return parts[0], out


def preamble(acc) -> list:
    bl = NT.best_local(acc)
    return [HEAD, "",
            f"Pre-registered in paper_nc/notes/prereg_text_task_clean.md (written 2026-11-04 07:10 UTC; committed and pushed "
            f"in commit {PREREG_COMMIT} at {PREREG_TIME}, before any language-model episode of this study; amendments in "
            "its section 12). A replication of the pre-registered text-based team task (section \"## A text-based team "
            "task\" above; paper_nc/notes/prereg_text_task.md) on a case generator without the two cues found after that "
            "study's results were seen, with the same designs, prompts, cells, primary tests, Holm correction and decision "
            "rule, plus one secondary arm, the coordinator with one call per case. Code: textenv/cases.py (make_team(..., "
            "clean=True); the default generator is byte-for-byte unchanged), textenv/cues.py (template-aware cue rules), "
            "textenv/team.py (designs; the per-case coordinator added, the five registered designs unchanged), "
            "scripts/nc_text_clean_run.py (wrapper around the registered runner: own ledger, US$40 cap, stages), "
            "scripts/nc_text_clean.py (this analysis, which runs the registered scripts/nc_text.py on the clean "
            "episodes), tests/test_text_clean.py; episodes in experiments/nc/text_task_clean/episodes. Models, sizes "
            "(N = 4 to 64 agents, N cases), the six task instances and the team seeds are the original's; every case has "
            "the same roster, culprit, clue record, alibi records and layout as in the original run, and only the "
            "inventory and the unreliable statement differ (below). Best local design at each size (registered rule): "
            + ", ".join(f"{n} agents {DL(bl.get(n, '-'))}" for n in SIZES) + ".", ""]


def generator_block() -> list:
    cues = json.loads(CUES.read_text())
    dry = json.loads(DRY.read_text())
    import nc_text_clean_run as W
    so, sc = W.summary(cues["old"]["counts"]), W.summary(cues["clean"]["counts"])
    L = ["### The generator change and the no-model checks", "",
         "Two of the six documents of every case changed; nothing else did (same main random stream; tested on all 1,920 "
         "cases). Inventory: the two innocents who are not the decoy now share a second item of the same kind, so the "
         "inventory lists two items, each owned by exactly two suspects (the clue item: culprit and decoy; a distractor: "
         "the other two innocents), in random order. Statement: the same template, about a random suspect (a claim by a "
         "random suspect; an accusation of a random suspect that clears a random other one). The solver still settles "
         "every case from the reliable documents alone, the two minimal sufficient paths are unchanged, and the "
         "information ceilings equal the original's (same layout).", "",
         "Template-aware cue rules (textenv/cues.py; no language model; they read only the documents' text, with knowledge "
         "of the templates, and were written to exploit the two old cues), on every case of the study (1,920; far cases "
         "384), old generator and clean generator:", ""]
    rows = []
    lab = [("subject_is_culprit", "the statement favours the culprit (claimant, or person cleared)", "-"),
           ("accused_is_culprit", "an accusation accuses the culprit", "-"),
           ("clue_item_unique_shared", "the clue item is the only item two suspects share", "-"),
           ("cue_rule_all", "cue rule (statement, else shared item), all six documents of a case", "0.25"),
           ("cue_rule_far_home", "cue rule, far cases, documents within two steps of home", "0.25"),
           ("cue_reader_far_home", "cue-aware reader (solver, then the cues), far cases within two steps of home", "0.50"),
           ("shared_rule_far_home", "shared-item rule, far cases with the inventory within two steps of home", "0.50"),
           ("least_mentioned_case", "least-mentioned suspect, all six documents of a case", "0.25"),
           ("least_mentioned_far_home", "least-mentioned suspect, far cases within two steps of home", "0.50")]
    for k, txt, ch in lab:
        a, b = so[k], sc[k]
        rows.append([txt, f"{f3(a[0])} ({a[1]} of {a[2]})", f"{f3(b[0])} ({b[1]} of {b[2]})", ch])
    L += md_table(["quantity", "old generator", "clean generator", "chance"], rows) + [""]
    L += ["The least-mentioned suspect of a case is now often the culprit because the culprit is the one suspect without an "
          "alibi record (the elimination path, read crudely; it needs the alibis the solver uses); on far cases near home it "
          "is at chance. Over every document of the team (dry run) the least-mentioned suspect is the culprit in "
          + ", ".join(f"{f3(dry['heuristic'][str(n)]['least'])}" for n in SIZES)
          + " of cases (N = 4 to 64) and the most-mentioned in "
          + ", ".join(f"{f3(dry['heuristic'][str(n)]['most'])}" for n in SIZES) + ".", "",
          "Information ceilings by design (oracle policy: answers from the reliable documents the design's calls read) and "
          "cue-aware ceilings (the same policy answering with the cue-aware reader), old / clean generator:", ""]
    rows = []
    for d in DESIGNS6:
        for kind, name in (("oracle", "solver ceiling"), ("cue", "cue-aware ceiling")):
            vals = []
            for n in SIZES:
                o = cues["old"]["ceilings"][f"{d}|{n}"][kind]
                c = cues["clean"]["ceilings"][f"{d}|{n}"][kind]
                vals.append(f"{f3(o)} / {f3(c)}")
            rows.append([DL(d), name] + vals)
    L += md_table(["design", "reference", "4 agents (old / clean)", "8 agents", "16 agents", "32 agents", "64 agents"],
                  rows) + [""]
    return L


def percase_block(acc, B) -> list:
    L = ["### The coordinator with one call per case (secondary arm)", "",
         "A central agent calls the model once per case, with that case's six documents (about 570 prompt tokens at every "
         "size; information ceiling 1.0). Accuracy (mean of six instances; 95% cluster-bootstrap interval over instances) "
         "by model and size; then, per size, per-case coordinator minus the one-call coordinator and minus the best local "
         "design (registered choice), over the 18 cells (model, instance), with two-sided p values of both methods "
         "(no correction).", ""]
    rows = []
    for m in [MEAN3] + CHEAP:
        ms = CHEAP if m == MEAN3 else [m]
        vals = []
        for n in SIZES:
            a = acc[(acc.design == "percase") & acc.model.isin(ms) & (acc.n == n)]
            if not len(a):
                vals.append("-")
                continue
            u = a.groupby("inst").acc.mean().reset_index().rename(columns={"acc": "value"})
            u["model"] = "m"
            e, lo, hi = NT.mean_ci(u, B)
            vals.append(f"{f3(e)} [{f3(lo)}, {f3(hi)}]")
        sl = NT.series_slopes(acc, "percase", models=ms)
        e, lo, hi = NT.mean_ci(sl, B) if len(sl) else (np.nan, np.nan, np.nan)
        rows.append([m if m == MEAN3 else NT.MLABEL[m]] + vals + [f"{s3(e)} [{s3(lo)}, {s3(hi)}]"])
    L += md_table(["model", "4 agents", "8 agents", "16 agents", "32 agents", "64 agents", "slope per doubling [95% CI]"],
                  rows) + [""]
    rows = []
    for n in SIZES:
        for ref, lab in (("coordinator", "per-case minus one-call coordinator"),
                         ("best", "per-case coordinator minus best local design")):
            u = NT.cell_diff(acc, "percase", ref, n)
            if not len(u):
                continue
            r = NT.two_sided(u, B)
            rows.append([n, lab + (f" ({DL(NT.best_local(acc).get(n))})" if ref == "best" else ""), len(u),
                         f"{s3(r['est'])} [{s3(r['lo'])}, {s3(r['hi'])}]", f"{r['pos']} + / {r['neg']} -",
                         pfmt(r["p_a"]), pfmt(r["p_b"])])
    sl = NT.series_slopes(acc, "percase")
    if len(sl):
        r = NT.two_sided(sl, B)
        rows.append(["all", "slope per doubling of the per-case coordinator", len(sl),
                     f"{s3(r['est'])} [{s3(r['lo'])}, {s3(r['hi'])}]", f"{r['pos']} + / {r['neg']} -", pfmt(r["p_a"]),
                     pfmt(r["p_b"])])
    L += md_table(["agents", "comparison", "units", "estimate [95% CI]", "for / against", "p(a), two-sided",
                   "p(b), two-sided"], rows) + [""]
    return L


def far_local_block(cs) -> list:
    L = ["### Local and far cases with 64 agents, by model", "",
         "Accuracy on local cases and on far cases (two documents 31 steps from home; 96 far cases per model and design).",
         ""]
    rows = []
    for m in CHEAP + [ARGON]:
        for d in DESIGNS6:
            x = cs[(cs.design == d) & (cs.model == m) & (cs.n == 64)]
            if not len(x):
                continue
            rows.append([NT.MLABEL[m], DL(d), f3(x[~x.far].correct.mean()), f3(x[x.far].correct.mean()),
                         int(x.far.sum())])
    L += md_table(["model", "design", "local cases", "far cases", "far cases (n)"], rows) + [""]
    x = cs[(cs.design == "neighbour") & (cs.model == ARGON) & (cs.n == 64) & cs.far]
    if len(x):
        k, n = int(x.correct.sum()), len(x)
        lo, hi = _wilson(k, n)
        L += [f"MC1 (registered, descriptive): Argon neighbour exchange with 64 agents answered {k} of {n} far cases "
              f"correctly ({f3(k / n)}; Wilson 95% interval [{f3(lo)}, {f3(hi)}]); chance between the two suspects the "
              "reliable records leave is 0.5 (original run: 91 of 96, 0.948).", ""]
    return L


def _wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def wrong_with_evidence_block(cs) -> list:
    L = ["### Wrong answers with the evidence in the prompt", "",
         "Share of wrong answers (including missing, invalid and cross-case) whose answering call held documents that "
         "settle the case, by design and size; mean of the three cheap models, and Gemini 4 Argon. For the coordinator, "
         "the board and the per-case coordinator every prompt settles its cases.", ""]
    rows = []
    for m in [MEAN3, ARGON]:
        ms = CHEAP if m == MEAN3 else [m]
        for d in DESIGNS6:
            x = cs[(cs.design == d) & cs.model.isin(ms) & ~cs.correct]
            if not len(x) and not len(cs[(cs.design == d) & cs.model.isin(ms)]):
                continue
            vals = []
            for n in SIZES:
                y = x[x.n == n]
                tot = cs[(cs.design == d) & cs.model.isin(ms) & (cs.n == n)]
                if not len(tot):
                    vals.append("-")
                    continue
                v = y.groupby("model").sufficient.mean().mean() if len(y) else np.nan
                vals.append(f"{f3(v)} ({len(y)})")
            rows.append([DL(d), m if m == MEAN3 else NT.MLABEL[m]] + vals)
    L += md_table(["design", "model", "4 agents (share; wrong answers)", "8 agents", "16 agents", "32 agents",
                   "64 agents"], rows) + [""]
    return L


def statement_block(cs, cs0) -> list:
    L = ["### Answers that follow the unreliable statement", "",
         "Share of all answers that name the suspect the statement favours (the claimant, or the person an accusation "
         "clears), and, in accusation cases, the share that name the accused; mean of the three cheap models (Argon "
         "separately), clean run / original run. In the original generator the favoured suspect is always the culprit, so "
         "there the first share equals accuracy and the second is the share of accusation cases answered with the "
         "accused innocent. On the clean generator the favoured suspect is the culprit in 0.244 of cases.", ""]
    rows = []
    for m in [MEAN3, ARGON]:
        ms = CHEAP if m == MEAN3 else [m]
        for d in DESIGNS6:
            for n in (4, 16, 64):
                x = cs[(cs.design == d) & cs.model.isin(ms) & (cs.n == n)]
                if not len(x):
                    continue
                x0 = cs0[(cs0.design == d) & cs0.model.isin(ms) & (cs0.n == n)] if len(cs0) else x.iloc[0:0]
                f = x.groupby("model").follows.mean().mean()
                a = x[x.mislead == "accusation"].groupby("model").names_accused.mean().mean()
                f0 = x0.groupby("model").follows.mean().mean() if len(x0) else np.nan
                a0 = x0[x0.mislead == "accusation"].groupby("model").names_accused.mean().mean() if len(x0) else np.nan
                rows.append([DL(d), m if m == MEAN3 else NT.MLABEL[m], n, f"{f3(f)} / {f3(f0)}", f"{f3(a)} / {f3(a0)}"])
    L += md_table(["design", "model", "agents", "names the favoured suspect (clean / original)",
                   "accusation cases: names the accused (clean / original)"], rows) + [""]
    return L


def _prim_vals(acc, tok, B):
    P = NT.primary(acc, tok, B)
    ha = NT.NS.holm([r[3]["p_a"] if r[3] else np.nan for r in P])
    hb = NT.NS.holm([r[3]["p_b"] if r[3] else np.nan for r in P])
    alts = {"T1": "less", "T2": "greater", "T3": "less", "T4": "greater"}
    return {r[0]: (r[3], ha[i], hb[i], NT.verdict(r[3], ha[i], hb[i], alts[r[0]], r[4])) for i, r in enumerate(P)}


def comparison_block(acc, tok, cs, ep0, cs0, B) -> list:
    L = ["### Comparison with the original run (descriptive)", "",
         "The same cases (rosters, culprits, clue and alibi records, layout); only the inventory and the statement differ. "
         "The original run's values are recomputed here with the same code from experiments/nc/text_task/episodes.", ""]
    if not len(cs0):
        return L + ["(original episodes not found)", ""]
    acc0, tok0 = NT.cell_acc(cs0), NT.cell_prompt(ep0)
    P1, P0 = _prim_vals(acc, tok, B), _prim_vals(acc0, tok0, B)
    rows = []
    for t in ("T1", "T2", "T3", "T4"):
        r1, a1, b1, v1 = P1[t]
        r0, a0, b0, v0 = P0[t]
        rows.append([t, f"{s3(r0['est'])} [{s3(r0['lo'])}, {s3(r0['hi'])}]", v0,
                     f"{s3(r1['est'])} [{s3(r1['lo'])}, {s3(r1['hi'])}]", v1])
    L += md_table(["test", "original run: estimate [95% CI]", "original verdict", "clean run: estimate [95% CI]",
                   "clean verdict"], rows) + [""]
    L += ["Accuracy by design and size, mean of the three cheap models: original / clean, and clean minus original (mean "
          "over the 18 cells paired by model and instance, 95% cluster-bootstrap interval over instances).", ""]
    rows = []
    for d in DESIGNS6:
        for m in [MEAN3, ARGON]:
            ms = CHEAP if m == MEAN3 else [m]
            if not len(acc[(acc.design == d) & acc.model.isin(ms)]):
                continue
            vals = []
            for n in SIZES:
                a1 = acc[(acc.design == d) & acc.model.isin(ms) & (acc.n == n)]
                a0 = acc0[(acc0.design == d) & acc0.model.isin(ms) & (acc0.n == n)]
                if not len(a1):
                    vals.append("-")
                    continue
                m1 = a1.groupby("model").acc.mean().mean()
                if not len(a0):
                    vals.append(f"- / {f3(m1)}")
                    continue
                m0 = a0.groupby("model").acc.mean().mean()
                u = a1.merge(a0, on=["design", "model", "n", "inst"], suffixes=("", "0"))
                u = pd.DataFrame({"model": u.model, "inst": u.inst, "value": u.acc - u.acc0})
                e, lo, hi = NT.mean_ci(u, B)
                vals.append(f"{f3(m0)} / {f3(m1)}; {s3(e)} [{s3(lo)}, {s3(hi)}]")
            rows.append([DL(d), m if m == MEAN3 else NT.MLABEL[m]] + vals)
    L += md_table(["design", "model", "4 agents (original / clean; difference [95% CI])", "8 agents", "16 agents",
                   "32 agents", "64 agents"], rows) + [""]
    L += ["Far cases from 8 agents (accuracy, mean of the three cheap models; Argon separately), original / clean:", ""]
    rows = []
    for m in [MEAN3, ARGON]:
        ms = CHEAP if m == MEAN3 else [m]
        for d in DESIGNS6:
            vals = []
            for n in SIZES[1:]:
                x1 = cs[(cs.design == d) & cs.model.isin(ms) & (cs.n == n) & cs.far]
                x0 = cs0[(cs0.design == d) & cs0.model.isin(ms) & (cs0.n == n) & cs0.far]
                if not len(x1):
                    vals.append("-")
                    continue
                v1 = x1.groupby("model").correct.mean().mean()
                v0 = x0.groupby("model").correct.mean().mean() if len(x0) else np.nan
                vals.append(f"{f3(v0)} / {f3(v1)}")
            if any(v != "-" for v in vals):
                rows.append([DL(d), m if m == MEAN3 else NT.MLABEL[m]] + vals)
    L += md_table(["design", "model", "8 agents (original / clean)", "16 agents", "32 agents", "64 agents"], rows) + [""]
    L += ["Error types with 64 agents (share of all cases, mean of the three cheap models), original / clean:", ""]
    rows = []
    for d in DESIGNS6:
        x1 = cs[(cs.design == d) & cs.model.isin(CHEAP) & (cs.n == 64)]
        x0 = cs0[(cs0.design == d) & cs0.model.isin(CHEAP) & (cs0.n == 64)]
        if not len(x1):
            continue
        sh1 = x1.groupby("model").error.value_counts(normalize=True).unstack(fill_value=0.0).mean()
        sh0 = (x0.groupby("model").error.value_counts(normalize=True).unstack(fill_value=0.0).mean() if len(x0)
               else pd.Series(dtype=float))
        rows.append([DL(d)] + [f"{f3(sh0.get(k, 0.0) if len(x0) else np.nan)} / {f3(sh1.get(k, 0.0))}"
                               for k in ("correct", "decoy", "accused", "other", "cross", "missing")])
    L += md_table(["design", "correct", "decoy", "accused", "other", "cross", "missing"], rows) + [""]
    return L


def _far_range(c):
    if not len(c):
        return (np.nan, np.nan)
    x = c[c.design.isin(["neighbour", "threshold"]) & c.model.isin(CHEAP) & (c.n >= 8) & c.far]
    v = x.groupby(["design", "n", "model"]).correct.mean().groupby(level=[0, 1]).mean()
    return (float(v.min()), float(v.max())) if len(v) else (np.nan, np.nan)


def interpretation_block(acc, cs, P1, B, cs0=None) -> list:
    """Added after the results were seen (amendment A2): the interpretation fixed in section 11 of the pre-registration,
    applied to the computed values (conditional text; no new test)."""
    V = {t: P1[t][3] for t in P1}
    r = {t: P1[t][0] for t in P1}
    L = ["### Reading against the registered interpretation (added after the results were seen; applies section 11)", ""]
    if V["T1"] == "supported" and V["T2"] == "supported":
        L.append("T1 and T2" + (" (and T3)" if V["T3"] == "supported" else "") + " are supported on the clean task: by "
                 "section 11, the original text-task result (an inexpensive coordinator that answers every case in one "
                 "call declined as the team grew, and with 64 agents a local design beat it) does not depend on the "
                 "generator's cues, and the clean run is the text-task evidence for it.")
    else:
        L.append(f"T1 {V['T1']}, T2 {V['T2']}, T3 {V['T3']}: section 11 applies as registered for these outcomes.")
    if V["T4"] != "supported":
        L.append(f"T4 is not supported (coordinator minus best local design with 4 agents {s3(r['T4']['est'])} "
                 f"[{s3(r['T4']['lo'])}, {s3(r['T4']['hi'])}] against the -0.05 margin): on text the one-call coordinator "
                 "did not match the best local design even in small teams.")
    else:
        L.append("T4 is supported: with 4 agents the one-call coordinator was within 5 points of the best local design.")
    sl = NT.series_slopes(acc, "percase")
    if len(sl):
        e, lo, hi = NT.mean_ci(sl, B)
        u = NT.cell_diff(acc, "percase", "best", 64)
        d64 = NT.mean_ci(u, B) if len(u) else (np.nan, np.nan, np.nan)
        a64 = acc[(acc.design == "percase") & acc.model.isin(CHEAP) & (acc.n == 64)].groupby("model").acc.mean().mean()
        holds = lo >= -0.02 and hi <= 0.02 and d64[0] >= 0
        L.append(f"The per-case coordinator's slope per doubling was {s3(e)} [{s3(lo)}, {s3(hi)}] and with 64 agents its "
                 f"accuracy was {f3(a64)}, {s3(d64[0])} [{s3(d64[1])}, {s3(d64[2])}] relative to the best local design. "
                 + ("By section 11, the one-call coordinator's decline is a property of answering every case in one call "
                    "(the load of one call), not of central decision as such: a centre that routes each case's documents "
                    "to a separate call did not decline and was not beaten by the local designs on text. (Here code "
                    "routes the documents by case, so the per-case coordinator is told which documents belong together.)"
                    if holds else "The registered condition (slope interval within +/-0.02 per doubling and at least "
                    "the best local design with 64 agents) is not met; it is reported as such."))
    x = cs[(cs.design == "neighbour") & (cs.model == ARGON) & (cs.n == 64) & cs.far]
    if len(x):
        k, n = int(x.correct.sum()), len(x)
        lo, hi = _wilson(k, n)
        L.append(f"Argon neighbour exchange with 64 agents answered {k} of {n} far cases ({f3(k / n)} [{f3(lo)}, {f3(hi)}])"
                 + (", near the 0.5 of a choice between the two suspects the reliable records leave, against 91 of 96 in "
                    "the original run: by section 11, its far-case accuracy in the original run came from the cues."
                    if k / n <= 0.75 else ", above 0.75: by section 11 the clean generator would leave information the "
                    "solver does not use; to be examined (exploratory)."))
    L.append("Descriptive, not a test: accuracy on the clean task was higher than in the original run for every design "
             "that reads more than its own documents (table of the comparison with the original run), and the cheap "
             "models' far-case accuracy with neighbour exchange and threshold (8 to 64 agents) went from "
             f"{f3(_far_range(cs0)[0])}-{f3(_far_range(cs0)[1])} to {f3(_far_range(cs)[0])}-{f3(_far_range(cs)[1])}; this fits "
             "the original statements, which always favoured the culprit, having misled the cheap models rather than "
             "helped them. The paired primary comparisons were again computed on identical documents for every design.")
    return L[:2] + ["- " + x for x in L[2:]] + [""]


def spend(ep) -> list:
    if not NT.LEDGER.exists():
        return ["### Spend", "", "(no ledger)", ""]
    R = [json.loads(x) for x in NT.LEDGER.read_text().splitlines() if x.strip()]
    E = [r for r in R if r.get("row") == "episode"]
    F = [r for r in R if r.get("row") == "failed_attempt"]
    tot = sum(r["api_usd"] for r in E) + sum(r.get("api_usd", 0.0) for r in F)
    keyf = lambda r: (r["model"], r["design"], r["n"], r["inst"], r["team"])
    dup = [k for k, v in Counter(keyf(r) for r in E).items() if v > 1]
    calls = int(ep.calls.sum()) if len(ep) else 0
    cached = int(ep.cached.sum()) if len(ep) else 0
    trunc = Counter()
    for _, r in ep.iterrows():
        trunc["argon" if r.model == ARGON else "cheap"] += int(r.truncated)
    ncalls = Counter()
    for _, r in ep.iterrows():
        ncalls["argon" if r.model == ARGON else "cheap"] += int(r.calls)
    L = ["### Spend", "",
         f"Live API spend in the ledger (experiments/nc/text_task_clean/spend.jsonl): US${tot:.3f} of the US${CAP:.0f} cap "
         f"({len(E)} episode rows for {len({keyf(r) for r in E})} episodes; {len(F)} failed attempts costing "
         f"US${sum(r.get('api_usd', 0.0) for r in F):.3f}; episodes that ran twice: {len(dup)}). Calls: {calls} "
         f"({cached} answered from the call cache, at no spend; registered: identical solitary and threshold round-0 "
         f"prompts of the original run). Replies cut off by the reply budget: {trunc['cheap']} of {ncalls['cheap']} calls "
         f"of the cheap models, {trunc['argon']} of {ncalls['argon']} of Argon. List price counts cached calls as made.",
         ""]
    by, lst, cnt = Counter(), Counter(), Counter()
    for r in E:
        k = (r.get("stage", ""), NT.MLABEL.get(r["model"], r["model"]))
        by[k] += r["api_usd"]
        lst[k] += r["list_usd"]
        cnt[k] += 1
    L += md_table(["stage", "model", "episodes", "API spend (US$)", "list price (US$)"],
                  [[k[0], k[1], cnt[k], f"{by[k]:.3f}", f"{lst[k]:.3f}"] for k in sorted(by)]) + [""]
    return L


# ----------------------------------------------------------------------------- the section
def build(recs: list, recs0: list, B: int) -> str:
    ep, cs = frames(recs, clean=True)
    ep0, cs0 = frames(recs0, clean=False) if recs0 else (pd.DataFrame(), pd.DataFrame())
    acc, tok = NT.cell_acc(cs), NT.cell_prompt(ep)
    head, S = split_sections(NT.build(ep, cs, B))
    P1 = _prim_vals(acc, tok, B)
    L = preamble(acc)
    summ = S.get("Summary", "### Summary\n").rstrip("\n").split("\n")
    m3 = acc[acc.model.isin(CHEAP)].groupby(["design", "n"]).acc.mean()
    extra = ["Per-case coordinator (secondary arm), mean of the three cheap models: "
             + ", ".join(f"{n} agents {f3(m3.get(('percase', n), np.nan))}" for n in SIZES) + "."]
    an = cs[(cs.design == "neighbour") & (cs.model == ARGON) & (cs.n == 64)]
    if len(an):
        extra.append(f"Gemini 4 Argon neighbour exchange with 64 agents: {f3(an.correct.mean())} (far cases "
                     f"{int(an[an.far].correct.sum())} of {int(an.far.sum())}).")
    L += summ + extra + [""]
    L += generator_block()
    for t in ("Pre-registered primary tests", "Secondary tests (no correction)"):
        if t in S:
            L += [S[t]]
    L += percase_block(acc, B)
    for t in ("Accuracy by design and team size", "Far and local cases"):
        if t in S:
            L += [S[t]]
    L += far_local_block(cs)
    for t in ("Coordinator accuracy and prompt length", "Gemini 4 Argon (descriptive)", "Reading failures"):
        if t in S:
            L += [S[t]]
    L += wrong_with_evidence_block(cs)
    L += statement_block(cs, cs0)
    for t in ("Error types", "Tokens and cost", "No-model references (dry run)",
              "Exploratory (added before the results were seen; not pre-registered tests)"):
        if t in S:
            L += [S[t]]
    L += comparison_block(acc, tok, cs, ep0, cs0, B)
    L += interpretation_block(acc, cs, P1, B, cs0)
    L += spend(ep)
    txt = "\n".join(L).rstrip("\n") + "\n"
    while "\n\n\n" in txt:
        txt = txt.replace("\n\n\n", "\n\n")
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    configure()
    text = build(load_recs(EP), load_recs(EP_ORIG), a.boot)
    if a.print:
        print(text)
    if not a.no_md:
        print(NT.append_section(text, OUT_MD), "section", HEAD, "in", OUT_MD)


if __name__ == "__main__":
    main()
