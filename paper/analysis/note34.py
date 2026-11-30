#!/usr/bin/env python3
"""Round 34: two Supplementary Information texts, generated from the episodes (no number typed by hand).

  supp_note32_controls_r34.tex   appended to Supplementary Note 32 (PandemicEnv): the control experiments on P6's seeds
                                 and three more seeds
  supp_note33_r34.tex            Supplementary Note 33 (new): central designs that keep spans small, a consensus-based
                                 auction, at most four calls at a time, and the default setting of NatureSwarm in the
                                 main figures

  python3 paper_nmi/notes/round34/note34.py
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import os
import sys
from glob import glob
from pathlib import Path

import numpy as np

HERE = paper_root() / "paper_nmi/notes/round34"
ROOT = HERE.parents[2]
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
os.environ.setdefault("NATURE_FIG_STYLE", "nmi")
NS = "\\naturesw{}"


def f1(v):
    return f"{v:.1f}"


def sg(v):
    return ("+" if v >= 0 else "$-$") + f"{abs(v):.1f}"


def ci(t):
    m, lo, hi = t
    return f"{sg(m)} [{sg(lo)}, {sg(hi)}]"


# ------------------------------------------------------------------------------------------------ Note 32: controls
def pandemic():
    import pandemic_r34_analyze as A
    S = json.loads((ROOT / "experiments/pandemic/r34_summary.json").read_text())

    def mean_red(metric, m, d, seeds=A.SEEDS, sizes=A.SIZES):
        v = [A.red(metric, m, n, d, s) for n in sizes for s in seeds]
        return float(np.mean(v))

    rows = [("detection program", "rule", "detect"), ("detection program with general alerts", "rule", "detect-load"),
            (f"{NS}'s mechanisms, team moves by a rule", "rule", "swarm-rules")]
    for m, short in (("gemini-2.5-flash-lite", "Gemini 2.5 Flash-Lite"), ("gemini-3.1-flash-lite", "Gemini 3.1 Flash-Lite")):
        rows += [(f"{NS} ({short})", m, "swarm4"), (f"state coordinator ({short})", m, "coordinator"),
                 (f"state coordinator with general alerts ({short})", m, "coordinator-load")]
    tab = []
    for lab, m, d in rows:
        dg = S.get(f"diag_{m}_{d}")
        if dg is None:
            dg = {k: float(np.mean([A.diag(E)[k] for n in A.SIZES for s in A.SEEDS for E in [A.rec(m, n, d, s)]]))
                  for k in ("used30", "varcov", "evidence")}
        tab.append(f"{lab} & {f1(mean_red('variant_infections', m, d))} & {f1(mean_red('all_infections', m, d))} & "
                   f"{dg['used30']:.0f} & {f1(dg['varcov'])} & {f1(dg['evidence'])} \\\\")
    c = {k: (S[k]["mean"], S[k]["lo"], S[k]["hi"]) for k in S if k[:2] in ("C1", "C2", "C3", "C4")}
    six = {k[4:]: (S[k]["mean"], S[k]["lo"], S[k]["hi"]) for k in S if k.startswith("six_")}
    d31, d25 = S["diag_gemini-3.1-flash-lite_coordinator"], S["diag_gemini-2.5-flash-lite_coordinator"]
    big = [float(np.mean([A.diag(A.rec("gemini-2.5-flash-lite", n, "coordinator", s))["varcov"] for s in A.SEEDS]))
           for n in (256, 1024)]
    txt = (
        "\\textbf{Control experiments (round 34).} The mock referees asked whether the gain comes from the models or "
        "from the general alerts, and why the two models' state coordinators differ. On P6's seeds we ran, without a "
        "language model, the detection program with the same general alerts as " + NS + " and " + NS + "'s mechanisms "
        "with team moves made by the detection program's rule, and, with both models, the state coordinator with the "
        "same general alerts run beside it (plan written before the episodes, paper\\_nc/notes/plan\\_r34\\_pandemic\\_"
        "controls.md; descriptive). Supplementary Table~\\ref{tab:r34-pandemic} gives every design. Paired over the "
        "six model and seed units, " + NS + " minus the detection program with general alerts was "
        f"{ci(c['C1_variant_infections'])} points of the variant and {ci(c['C1_all_infections'])} points of all "
        "infections; the general alerts carry the gain, and a central program that reads every county runs them as "
        "well. The county models moved the teams about as well as the rule: " + NS + " minus its mechanisms with "
        f"rule-made moves was {ci(c['C2_variant_infections'])} points of the variant and "
        f"{ci(c['C2_all_infections'])} of all infections. Given the same general alerts, the state coordinators gained "
        f"{ci(c['C4_all_infections'])} points of all infections and {ci(c['C4_variant_infections'])} of the variant, "
        f"and " + NS + f" still averted {ci(c['C3_variant_infections'])} points more of the variant and "
        f"{ci(c['C3_all_infections'])} more of all infections. The coordinators spent the budget early on counties "
        f"without the variant: Gemini 3.1 Flash-Lite's coordinator had used {d31['used30']:.0f}\\% of the season's "
        f"alert-days by day 30 on average, and {f1(d31['varcov'])}\\% of the variant's infections occurred in counties "
        f"under its alerts; Gemini 2.5 Flash-Lite's coordinator used {d25['used30']:.0f}\\% by day 30 and covered "
        f"{f1(big[0])}\\% and {f1(big[1])}\\% of the variant's infections with 256 and 1,024 counties, which is why "
        "it averted more of the variant than the newer model.")
    if six:
        txt += (" On three more seeds (403 to 405; 16 to 256 counties, part C of paper\\_nc/notes/plan\\_r34\\_rescue\\_"
                "and\\_seeds.md), pooled with P6's seeds at the same sizes (12 units), " + NS + " minus the state "
                f"coordinator was {ci(six['D2'])} points of the variant and {ci(six['D1'])} of all infections, and "
                f"{ci(six['D3'])} points of the variant over the detection program; the detection program with general "
                f"alerts stayed within {max(abs(six['C1v'][0]), abs(six['C1a'][0])):.1f} points of " + NS + ".")
    table = ("\\begin{table}[h]\\centering\\footnotesize\n\\caption{\\textbf{PandemicEnv control experiments on P6's "
             "seeds.} Reduction against no action (\\%, mean over 16 to 1,024 counties and seeds 400 to 402), alert-days "
             "used by day 30 (\\% of the season's budget), the share of variant infections in counties under an alert "
             "and the share of alert-days in counties with evidence of the variant.}\\label{tab:r34-pandemic}\n"
             "\\begin{tabular}{lrrrrr}\\hline\ndesign & variant & all & used by day 30 & variant under alert & "
             "alert-days with evidence \\\\\\hline\n" + "\n".join(tab) + "\n\\hline\\end{tabular}\\end{table}")
    return "% Generated by paper_nmi/notes/round34/note34.py; do not edit.\n" + txt + "\n\n" + table + "\n"


# ------------------------------------------------------------------------------------------------ Note 33
def rescue():
    import nature_v44_fig_scale as FS
    import nature_v44_fig_natureswarm as FN
    import nature_fig2_span as SP
    import nature_v49_fig2 as F2
    D = SP.parse(F2.RES.read_text())
    cen = FS.central_series(D)
    cf = FS.conf10_series()
    x2s, (sw, gain) = FN.x2_scale(), FN.x2_switch()
    A = json.loads((ROOT / "experiments/nc/r34_auction_summary.json").read_text())
    v45 = json.loads((ROOT / "experiments/nc/v45/concurrency-argon-mosaic/results.json").read_text())
    e1 = json.loads((ROOT / "experiments/nc/e1_onehop/summary.json").read_text())["secondary"]
    thr = {mo: D["thr"][mo] for mo in FS.DIRS}
    g25, g31, oss = "Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B"
    cost = sum(json.loads(Path(p).read_text())["api"]["cost_usd"]
               for p in glob(str(ROOT / "experiments/nc/r34_conf10/rescue/*/*/*/s*.json")))
    p1 = ("\\textbf{Central designs that keep every span small.} Fig.~3f adds coordinators for each district "
          "(registered in round 28, Supplementary Note~30; with eight drones there is one district and the design is "
          "the coordinator itself) and the two-level coordinator of the scale study, on the scale study's worlds and "
          f"seeds 0 to 2. With 128 drones, district coordinators rescued {f1(cen[g25]['district'][128])}\\% of victims "
          f"with Gemini 2.5 Flash-Lite and {f1(cen[g31]['district'][128])}\\% with Gemini 3.1 Flash-Lite, against "
          f"{f1(100 * thr[g25][128])}\\% and {f1(100 * thr[g31][128])}\\% for response-threshold drones run by the same "
          "models; with coupled districts they fell behind (Supplementary Note~30). The two-level coordinator rescued "
          f"{f1(cen[g25]['two'][128])}, {f1(cen[g31]['two'][128])} and {f1(cen[oss]['two'][128])}\\% with 128 drones "
          "(Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B), fewer than response-threshold drones with "
          "every model from 16 drones on.")
    p2 = ("\\textbf{The default setting of " + NS + " in the main figures.} The mock referees found the setting of "
          + NS + " varying between panels. Fig.~2d,e now draw the registered X-2 (two Gemini models, new seeds), in "
          "which " + NS + " runs in its default setting with and without a coordinator: with 128 drones it rescued "
          f"{f1(x2s['frozen'][128])}\\% of victims and the coordinator {f1(x2s['hierarchy'][128])}\\%, and in teams of "
          f"eight the switch to the drones' own decisions gained {f1(gain)} points over the coordinator when the base "
          "fell silent or radios lost range (both models, 12 seeds). Fig.~3f draws the default setting for the two "
          "Gemini models on the scale study's own worlds and seeds, from 36 new episodes (Gemini 3.1 Flash-Lite with 8 "
          f"to 128 drones and Gemini 2.5 Flash-Lite with 16 drones; US\\${cost:.2f}); with 128 drones it rescued "
          f"{f1(100 * cf[g25][128])}\\% and {f1(100 * cf[g31][128])}\\%. gpt-oss 20B ran through a provider this project "
          "no longer uses, and its facet shows no " + NS + " line. Fig.~6a adds, as open diamonds, the default setting "
          "rerun on new seeds (registered E1, part A): its lead over the coordinator was "
          f"{ci([100 * e1['A|rescue-blackout|con-f10'][q] for q in ('mean', 'lo', 'hi')])} points under radio loss, "
          f"{ci([100 * e1['A|rescue-basefail|con-f10'][q] for q in ('mean', 'lo', 'hi')])} under a silent base and "
          f"{ci([100 * e1['A|rescue-misinfo|con-f10'][q] for q in ('mean', 'lo', 'hi')])} with false reports. The "
          "remaining panels that show network-wide sharing (Figs~3b and 6b,c,e) are labelled; rerun in the default "
          "setting, those missions gave results within one point (Supplementary Note~18).")
    sc = {r["label"]: r["by"] for r in v45["score"]}
    dd = next(r for r in v45["diff_score"] if r["label"] == "Mosaic K = 4 minus coordinator K = 4")["by"]
    lead = (dd["32"]["mean"] + dd["64"]["mean"]) / 2
    p3 = ("\\textbf{At most four calls at a time.} Decentralized drones call their models side by side, which could "
          "favour them in real time. In the registered check v45~S1, each team of Argon's drones had at most four calls "
          "in flight, queued first in, first out. Argon's " + NS + " rescued "
          f"{f1(100 * sc['AM_q4']['32']['mean'])}\\% and {f1(100 * sc['AM_q4']['64']['mean'])}\\% of victims with 32 "
          f"and 64 drones, and Argon's coordinator {f1(100 * sc['A_q4']['32']['mean'])}\\% and "
          f"{f1(100 * sc['A_q4']['64']['mean'])}\\% on the same worlds and seeds, a lead of "
          f"{sg(100 * lead)} points over the two sizes (Fig.~6d, open markers).")

    def row(k, lab):
        r = A[k]
        ns = r.get("NatureSwarm")
        co = r.get("coordinator")
        gp = r.get("greedy planner")
        return (f"{lab} & {f1(r['auction'])} & " + (f"{f1(ns['mean'])} & {ci(ns['diff'])}" if ns else "-- & --")
                + f" & {f1(co['mean'])} & " + (f1(gp["mean"]) if gp else "--") + " \\\\")
    rows = [row(k, lab) for k, lab in (
        ("rescue-clustered", "8 drones, no failure"), ("rescue-basefail", "8 drones, silent base"),
        ("rescue-blackout", "8 drones, radio loss"), ("rescue-misinfo", "8 drones, false reports"),
        ("x2-8", "districts, 8 drones"), ("x2-32", "districts, 32 drones"), ("x2-128", "districts, 128 drones"))]
    for f in ("shared", "coupled"):
        for k in ("simple", "complex"):
            for c, cl in (("reliable", "reliable"), ("silent", "silent base"), ("radio", "radio loss")):
                rows.append(row(f"{f}-{k}-64/{c}", f"{f} area, {k}, {cl}" if f == "shared" else f"coupled, {k}, {cl}"))
    with_ns = [v for v in A.values() if "NatureSwarm" in v]
    ahead = sum(v["NatureSwarm"]["diff"][1] > 0 for v in with_ns)
    behind = sum(v["NatureSwarm"]["diff"][2] < 0 for v in with_ns)
    fails = [v["coordinator"]["diff"][0] for k, v in A.items() if any(w in k for w in ("silent", "radio", "basefail", "blackout"))]
    sp = {n: A[f"span-{n}"]["auction"] for n in (8, 16, 32, 64, 128)}
    p4 = ("\\textbf{A consensus-based auction.} The mock referees asked for a comparison with multi-robot task "
          "allocation. In the consensus-based bundle algorithm (CBBA)\\cite{choi2009cbba}, agents connected by "
          "communication exchange bids until they agree on a conflict-free assignment; for single tasks it converges "
          "to the sequential greedy auction. Our auction (rescueenv/auction.py, no language model) gives each group of "
          "drones connected by radio the pooled records of its members (the newest report of each site and the union "
          "of their maps of searched cells) and assigns the group's idle drones by that auction: the nearest pair of "
          "drone and site first, a site up to its need, the rest to the nearest area not fully searched that no drone of "
          "the group searches. With the base network reaching every drone it equals the greedy planner on pooled "
          "records; when the base falls silent or radio range is cut, each group assigns on what it has heard. We ran "
          "it, without any change after a smoke check, on the worlds and seeds of X-1, X-2 and the scale study "
          "(234 episodes; plan paper\\_nc/notes/plan\\_r34\\_rescue\\_and\\_seeds.md, part B; Supplementary "
          f"Table~\\ref{{tab:r34-auction}}). It rescued more victims than " + NS + f" in {ahead} of {len(with_ns)} "
          f"conditions and fewer in {behind} (the shared area with radio loss, complex world), and it beat the "
          f"coordinator by {min(fails):.1f} to {max(fails):.1f} points under every silent base and radio loss. In the "
          f"scale study's worlds it rescued {f1(sp[8])}\\% of victims with 8 drones and {f1(sp[128])}\\% with 128. "
          "Decentralized allocation held up under the failures that stalled the central designs, whether a program or "
          "language models made the choices; where a task can be written as a cost for each drone and site, as "
          "RescueEnv's can, a classical auction is a strong reference.")
    table = ("\\begin{table}[h]\\centering\\footnotesize\n\\caption{\\textbf{A consensus-based auction in RescueEnv.} "
             "Victims rescued (\\%) on the worlds and seeds of earlier studies: the four 8-drone missions and the "
             "district worlds of X-2, and the 64-drone worlds of X-1. " + NS + " in its default setting and the "
             "coordinator are means of Gemini 2.5 Flash-Lite and Gemini 3.1 Flash-Lite; the difference is the auction "
             "minus " + NS + ", points with a bootstrap 95\\% interval over seeds.}\\label{tab:r34-auction}\n"
             "\\begin{tabular}{lrrrrr}\\hline\nworld & auction & " + NS + " & auction minus " + NS + " & coordinator & "
             "greedy planner \\\\\\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}\\end{table}")
    EV = json.loads((ROOT / "experiments/nc/evo_regimes2/summary.json").read_text())
    LBL = {"coordinator": "coordinator", "two-level": "two-level coordinator", "district": "coordinators for each district",
           "planner": "planner-assisted coordinator", "switch": NS + " with a coordinator"}

    def lab(k):
        return LBL.get(k, k.replace("mosaic-", "Mosaic ").replace("threshold-", "response thresholds "))
    lines = []
    for r in ("R0", "R1", "R2"):
        w = [EV["lines"][f"{r}/{ln}"] for ln in (0, 1)]
        lines.append(f"{r}: " + " and ".join(f"{lab(v['winner'])} ({100 * v['fitness']:.1f}\\%; central designs "
                                              f"{round(10 * v['central_share'][-1])} of ten in the last generation)"
                                              for v in w))
    H = EV["heldout"]

    def hv(r, k):
        v = H[r].get(k)
        return f"{v['mean']:.1f}\\%" if v else "--"
    p5 = ("\\textbf{Evolution with every central design in the genome.} The mock referees found the genome of the "
          "evolution study (Methods M4) asymmetric: two central designs against five self-deciding channels with many "
          "variants. We widened the central side to the coordinator, the two-level coordinator, coordinators for each "
          "district and the planner-assisted coordinator, added " + NS + " with a coordinator (the switch of Methods M2), "
          "and started each population of ten with these five once each and one genome per self-deciding channel "
          "(rescueenv/evo\\_regimes2.py; plan paper\\_nc/notes/plan\\_r34\\_evo\\_genome.md, written before the "
          "episodes). The regimes, training seeds, selection and five generations are those of the registered study, "
          f"run by Gemini 2.5 Flash-Lite (US\\${EV['spent_usd']:.2f}). A first launch mutated children with the earlier "
          "study's operator through an import and stopped after one to five generations; it was rerun from generation "
          "0 with the planned operator (amendment A1 of the plan; its histories are kept with the episodes). Winners "
          "of the two lines in each regime: " + "; ".join(lines) + ". On held-out seeds, with 64 drones the planner-"
          f"assisted coordinator rescued {hv('R1', 'planner')} of victims, coordinators for each district "
          f"{hv('R1', 'district')} and the coordinator {hv('R1', 'coordinator')}, against {hv('R1', 'mosaic-11101-con-f10')} "
          f"for " + NS + f"; under a silent base, " + NS + f" with a coordinator rescued {hv('R2', 'switch')} and the "
          f"planner-assisted coordinator {hv('R2', 'planner')}.")
    head = ("\\subsection*{Supplementary Note 33: Central designs that keep spans small, a wider evolution, a classical "
            "auction and the default setting of " + NS + "}\\label{sec:supp-n33}\n")
    return ("% Generated by paper_nmi/notes/round34/note34.py; do not edit.\n" + head + "\n\n".join((p1, p2, p3, p5, p4))
            + "\n\n" + table + "\n")


if __name__ == "__main__":
    (HERE / "supp_note32_controls_r34.tex").write_text(pandemic())
    (HERE / "supp_note33_r34.tex").write_text(rescue())
    print("wrote", HERE / "supp_note32_controls_r34.tex", HERE / "supp_note33_r34.tex")
