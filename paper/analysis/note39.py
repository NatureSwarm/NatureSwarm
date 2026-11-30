#!/usr/bin/env python3
"""Supplementary Note 34 (round 39): the message board without a central organizer, from
experiments/nc/r39_board/summary.json (scripts/r39_board_analyze.py).

  python3 paper_nmi/notes/round39/note39.py [OUT.tex]       (default: paper_nmi/notes/round39/supp_note34_board_r39.tex)
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import sys
from pathlib import Path

import numpy as np

HERE = paper_root() / "paper_nmi/notes/round39"
ROOT = HERE.parents[2]
S = json.loads((ROOT / "experiments/nc/r39_board/summary.json").read_text())
R, T, PD, PT, D = S["rescue"], S["tests"], S["pandemic"], S["pandemic_tests"], S["disrupt"]
G25, G31 = "gemini-2.5-flash-lite", "gemini-3.1-flash-lite"
SHORT = {G25: "Gemini 2.5 Flash-Lite", G31: "Gemini 3.1 Flash-Lite"}
NS = "\\naturesw{}"
NAME = {"board": "Message board", "nsw": NS, "coordinator": "Central coordinator", "threshold": "Response-threshold drones",
        "network-wide": NS + ", network-wide sharing", "board-recent30": "Message board, 30 newest posts"}


def m(cell, key="score"):
    v = [x[key] for x in cell.values()]
    return float(np.mean(v)) if v else None


def argon_par():
    """amendment A3: the board run by Gemini 4 Argon, 32 to 128 drones, against Argon's NatureSwarm and coordinator"""
    import glob
    A = S["argon"]
    T6, T7 = A["tests"]["B6_nsw_minus_board"], A["tests"]["B7_coordinator_minus_board"]
    dirs = {"board": ["experiments/nc/r39_board/argon/span/rescue/gemini-4-argon"],
            "nsw": ["experiments/nc/v30/P-frontier-own/span/rescue/gemini-4-argon",
                    "experiments/nc/v30/P-frontier-own/span/rescue/or_google_gemini-4-argon"],
            "coordinator": ["experiments/nc/strong_checks/span/rescue/or_google_gemini-4-argon"]}
    des = {"board": "board", "nsw": "mosaic-11101-con-f10", "coordinator": "hierarchy"}

    def post(d):
        """mean over the two worlds and three sizes of the per-cell means: share of site choices into other districts
        and the share of the area searched by the end (analysis made after the runs)"""
        cov, cross = [], []
        for w in ("simple", "complex"):
            for n in (32, 64, 128):
                cv, cr, seen = [], [], set()
                for base in dirs[d]:
                    for f in sorted(glob.glob(str(ROOT / base / f"{w}-{n}" / des[d] / "s*.json"))):
                        s = Path(f).name
                        if s in seen:
                            continue
                        seen.add(s)
                        x = json.loads(Path(f).read_text())
                        a_ = [r for r in ((x["result"].get("span") or {}).get("assign") or []) if r[3] == "site"]
                        cv.append(100 * x["result"]["coverage"])
                        cr.append(100 * sum(1 for r in a_ if r[8] >= 0 and r[7] != r[8]) / max(len(a_), 1))
                cov.append(np.mean(cv))
                cross.append(np.mean(cr))
        return float(np.mean(cov)), float(np.mean(cross))
    pb, pn, pc = post("board"), post("nsw"), post("coordinator")
    rows = []
    for d, name in (("board", "Message board"), ("nsw", NS), ("coordinator", "Central coordinator")):
        for w in ("simple", "complex"):
            cells = []
            for n in (32, 64, 128):
                c = A["cells"][f"{d}|{w}|{n}"]
                cells.append(f"{np.mean([v['score'] for v in c.values()]):.1f} ({np.mean([v['usd'] for v in c.values()]):.2f})")
            rows.append(f"{name} & {w} & " + " & ".join(cells) + " \\\\")
    return ("\\textbf{Gemini 4 Argon.} The board was also run by Gemini 4 Argon, whose central "
            "coordinator led its own \\naturesw{} in turn-based time (Supplementary Note~28), with the settings of that "
            "comparison (default reasoning, temperature 0.7, reply budget 32,768 tokens) in the span worlds with 32, 64 and "
            "128 drones and seeds 0 to 2 (amendment A3 of the plan, written before these episodes). Averaged over 32 to 128 "
            f"drones within each world instance, Argon's \\naturesw{{}} rescued {T6['mean']:.1f} points more than its board "
            f"(interval {T6['lo']:.1f} to {T6['hi']:.1f}, two-sided Holm ${pv(T6['p_holm'])}$; B6) and its central "
            f"coordinator {T7['mean']:.1f} points more (interval {T7['lo']:.1f} to {T7['hi']:.1f}, ${pv(T7['p_holm'])}$; "
            f"B7). In an analysis made after the runs, Argon's board drones rarely chose sites in other districts "
            f"({pb[1]:.0f}\\% of site choices, against {pn[1]:.0f}\\% for \\naturesw{{}} and {pc[1]:.0f}\\% of the "
            f"central coordinator's orders) and searched {pb[0]:.0f}\\% of the area by the end, against {pn[0]:.0f}\\% "
            f"and {pc[0]:.0f}\\%. Victims rescued (\\%) with the list price of an episode (US\\$) in brackets; "
            "\\naturesw{} in the simple world with 128 drones has two seeds:\n"
            "\\begin{center}\\small\\begin{tabular}{llrrr}\\hline\n"
            "Design & World & 32 & 64 & 128 \\\\ \\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}\\end{center}\n")


def pandemic_alerts():
    """analysis made after the runs: where the alerts went with 256 counties (both models, seeds 400 to 402)"""
    import glob
    out = {}
    for d, stage in (("board-all", "r39"), ("swarm4", "p6"), ("coordinator", "p6")):
        rs = [json.loads(Path(f).read_text())["result"] for m in (G25, G31)
              for f in sorted(glob.glob(str(ROOT / f"experiments/pandemic/{stage}/{m}/dallas-256/{d}/s40[0-2].json")))]
        assert len(rs) == 6, (d, len(rs))
        out[d] = (100 * np.mean([r["false_alerts"] / r["alerts"] for r in rs]),
                  float(np.mean([r["first_detection_day"] for r in rs])))
    b, n, c = out["board-all"], out["swarm4"], out["coordinator"]
    return (f"In an analysis made after the runs, with 256 counties {b[0]:.0f}\\% of the board's alerts went to "
            f"counties without the variant, against {n[0]:.0f}\\% under \\naturesw{{}} and {c[0]:.0f}\\% under state "
            f"coordinators, and the board's counties first found the variant on day {b[1]:.1f} on average, against day "
            f"{n[1]:.1f} under \\naturesw{{}}.")


WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def pv(p):
    """a P value as printed: below 0.001 as an inequality (bootstrap P values of 0 mean none of the resamples)"""
    return "P<0.001" if p < 0.001 else f"P={p:.3f}"


def f1(x):
    return "--" if x is None else f"{x:.1f}"


def scale_table():
    rows = []
    for mod in (G25, G31):
        for d in ("board", "nsw", "network-wide", "threshold", "coordinator"):
            cells = [f1(m(R["scale"][f"{mod}|{n}|{d}"])) for n in (8, 16, 32, 64, 128)]
            rows.append(f"{SHORT[mod]} & {NAME[d]} & " + " & ".join(cells) + " \\\\")
    return ("\\begin{center}\\small\\begin{tabular}{llrrrrr}\\hline\nModel & Design & 8 & 16 & 32 & 64 & 128 \\\\ \\hline\n"
            + "\n".join(rows) + "\n\\hline\\end{tabular}\\end{center}\n")


def large_table():
    rows = []
    for d in ("board", "board-recent30", "nsw", "threshold"):
        cells = []
        for n in (128, 256, 512, 1024):
            c = R["large"].get(f"{G25}|{n}|{d}") or {}
            if not c and n == 128 and d in ("board", "nsw", "threshold"):
                c = R["scale"].get(f"{G25}|128|{d}") or {}
            cells.append("--" if not c else f"{m(c):.1f} ({m(c, 'tok'):,.0f}; {m(c, 'usd'):.2f})")
        rows.append(f"{NAME[d]} & " + " & ".join(cells) + " \\\\")
    return ("\\begin{center}\\small\\begin{tabular}{lllll}\\hline\nDesign & 128 & 256 & 512 & 1,024 \\\\ \\hline\n"
            + "\n".join(rows) + "\n\\hline\\end{tabular}\\end{center}\n")


def pandemic_table():
    rows = []
    for mod in (G25, G31, "rule"):
        for d, lab in (("board-all", "Message board"), ("swarm4", NS), ("coordinator", "State coordinator"),
                       ("detect", "Detection program, no model")):
            cells = []
            for n in (16, 32, 64, 256, 1024):
                v = [PD[k]["variant"] for k in PD if k.startswith(f"{mod}|{n}|{d}|")]
                cells.append(f"{np.mean(v):.1f}" if v else "--")
            if any(c != "--" for c in cells):
                rows.append(f"{SHORT.get(mod, 'no model')} & {lab} & " + " & ".join(cells) + " \\\\")
    return ("\\begin{center}\\small\\begin{tabular}{llrrrrr}\\hline\nModel & Design & 16 & 32 & 64 & 256 & 1,024 \\\\ \\hline\n"
            + "\n".join(rows) + "\n\\hline\\end{tabular}\\end{center}\n")


def disrupt_table():
    rows = []
    names = {"rescue-clustered": "No failure", "rescue-basefail": "Base silent", "rescue-blackout": "Radio loss",
             "rescue-misinfo": "False reports"}
    for mission, lab in names.items():
        cells = []
        for d in ("board", "hierarchy", "con-f10"):
            v = [D[k] for k in D if k.split("|")[1] == mission and k.split("|")[2] == d]
            cells.append(f"{np.mean(v):.1f}" if v else "--")
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    return ("\\begin{center}\\small\\begin{tabular}{lrrr}\\hline\nMission & Message board & Central coordinator & " + NS
            + " \\\\ \\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}\\end{center}\n")


def gptoss_par():
    """\\naturesw{} in its default setting run by gpt-oss 20B (scripts/r39_gptoss_nsw_run.py), for Fig. 3f"""
    from glob import glob
    rows = []
    for d, root, lab in (("mosaic-11101-con-f10", "r34_conf10/rescue", NS), ("hierarchy", "span/rescue", "Central coordinator"),
                         ("threshold2-v2", "span/rescue", "Response-threshold drones")):
        cells = []
        for n in (8, 16, 32, 64, 128):
            v = [100 * json.loads(Path(q).read_text())["result"]["score"] for q in
                 glob(str(ROOT / "experiments/nc" / root / "or_openai_gpt-oss-20b" / f"*-{n}" / d / "s[012].json"))]
            cells.append(f"{np.mean(v):.1f}" if len(v) == 6 else "--")
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    return ("\\textbf{\\naturesw{} run by gpt-oss 20B.} Fig.~3f shows \\naturesw{} for gpt-oss 20B as well, run in "
            "the scale study's worlds and seeds through the same "
            "OpenRouter service that ran that model's other designs (victims rescued, \\%, means over two worlds and "
            "seeds 0 to 2):\n\\begin{center}\\small\\begin{tabular}{lrrrrr}\\hline\nDesign & 8 & 16 & 32 & 64 & 128 \\\\ "
            "\\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}\\end{center}\n")


def build():
    b1 = T["B1_board_slope_per_doubling"]
    b2 = T.get("B2_nsw_minus_board_128", {})
    dup = T["B4_dup_share_128"]
    tok = T["B3_tokens"]
    p5 = {k: v for k, v in PT.items()}
    gb = tok[G25 + "|board"]["128"] / tok[G25 + "|board"]["8"]
    gn = tok[G25 + "|nsw"]["128"] / tok[G25 + "|nsw"]["8"]
    hi = [SHORT[m] for m in (G25, G31) if dup[m + "|board"] > dup[m + "|nsw"]]
    b4 = ("higher for the board with both models" if len(hi) == 2 else "higher for the board with " + hi[0] + " only"
          if hi else "not higher for the board")

    def ph(d, key):
        return float(np.mean([T["posthoc_128"][f"{m}|{d}"][key] for m in (G25, G31)]))
    txt = [
        "% Generated by paper_nmi/notes/round39/note39.py; do not edit.",
        "\\subsection*{Supplementary Note 34: A message board without a central organizer}\\label{sec:supp-n34}",
        "This note compares \\naturesw{} with a message board through which every agent communicates with no central "
        "organizer, the way many LLM multi-agent systems share information, across the scenarios of the paper. The design, the comparisons and the predictions were written "
        "down before the test episodes (paper\\_nc/notes/plan\\_r39\\_message\\_board.md). In RescueEnv, after each "
        "decision a drone posts its new task, the victim site it sees itself nearest to it with the victims waiting "
        "there and a one-sentence message written by its model; every drone connected to the poster by radio receives "
        "the post (in the district worlds the base network reaches every drone), and a deciding drone reads the newest "
        "post of every other drone from the last 10 time steps and may choose any posted site. There is no coordinator, "
        "no fading other than the 10-step window, no observer counts and no map of searched cells. In PandemicEnv each "
        "county that decides reads yesterday's report and message of every county that decided. Models, temperature, "
        "reply budgets, worlds and seeds are those of the comparisons below.",
        "",
        f"\\textbf{{Team size.}} Victims rescued (\\%) in the district worlds of the scale study, means over two worlds "
        f"and seeds 0 to 2. The board's rescues fell by {-b1['slope']:.1f} points per doubling of the team (95\\% "
        f"interval {-b1['hi']:.1f} to {-b1['lo']:.1f}; prediction B1, one-sided ${pv(b1['p_ge0'])}$). With 128 "
        f"drones \\naturesw{{}} rescued {b2.get('mean', float('nan')):.1f} points more than the board, paired by model, "
        f"world and seed (interval {b2.get('lo', float('nan')):.1f} to {b2.get('hi', float('nan')):.1f}; B2, "
        f"${pv(b2['p_le0'])}$).",
        scale_table(),
        f"\\textbf{{Reading and herding.}} A board drone's prompt grew {gb:.1f}-fold, from {tok[G25 + '|board']['8']:,.0f} "
        f"tokens with eight drones to {tok[G25 + '|board']['128']:,.0f} with 128 (Gemini 2.5 Flash-Lite), "
        f"{'short of' if gb < 8 else 'beyond'} the eightfold growth predicted, and \\naturesw{{}}'s grew {gn:.1f}-fold, from "
        f"{tok[G25 + '|nsw']['8']:,.0f} to {tok[G25 + '|nsw']['128']:,.0f}, {'as predicted' if gn < 1.5 else 'more than predicted'} "
        f"(B3). With 128 drones, "
        f"{dup[G25 + '|board'] or float('nan'):.0f}\\% and {dup[G31 + '|board'] or float('nan'):.0f}\\% of the board's "
        f"site choices (the two models) went to sites whose victims already had enough drones on the way, against "
        f"{dup[G25 + '|nsw']:.0f}\\% and {dup[G31 + '|nsw']:.0f}\\% for \\naturesw{{}} and {dup[G25 + '|coordinator']:.0f}\\% "
        f"and {dup[G31 + '|coordinator']:.0f}\\% of the central coordinators' orders (B4: {b4})."
        f" In an analysis made after the runs, {ph('board', 'cross_district'):.0f}\\% of the board's site choices went "
        f"to sites in other districts, against {ph('nsw', 'cross_district'):.0f}\\% for \\naturesw{{}}, and by the end "
        f"the board's drones had searched {ph('board', 'coverage'):.0f}\\% of the area, against "
        f"{ph('nsw', 'coverage'):.0f}\\% (means of the two models).",
        "",
        "\\textbf{128 to 1,024 drones.} Gemini 2.5 Flash-Lite, the worlds and seeds of the frontier study (complex world "
        "seeds 0 to 2; simple world seeds 0 to 2, seed 0 with 1,024 drones). Victims rescued (\\%), with prompt tokens "
        "per call and the list price of an episode (US\\$) in brackets.",
        large_table(),
        "\\textbf{PandemicEnv.} Infections with the variant averted against no action (\\%), Dallas, seeds 400 to 402. "
        + " ".join(f"With {int(k.split('_')[1]):,} counties \\naturesw{{}} averted {v['mean']:.1f} points more than the "
                   f"board (paired by model and seed, {WORD.get(v['n'], v['n'])} pairs; interval {v['lo']:.1f} to {v['hi']:.1f}, Holm "
                   f"${pv(v.get('p_holm', v['p_le0']))}$)." for k, v in sorted(p5.items(), key=lambda kv: int(kv[0].split('_')[1])))
        + (" Prediction B5 held at both sizes." if all(v["mean"] > 0 and v.get("p_holm", 1) < 0.05 for v in p5.values())
           else " Prediction B5 did not hold at every size."),
        pandemic_alerts(),
        pandemic_table(),
        "\\textbf{Eight drones with one disruption.} Victims rescued (\\%), missions of Fig.~6a, seeds 710 to 717, means "
        "of Gemini 2.5 and 3.1 Flash-Lite.",
        disrupt_table(),
        argon_par(),
        gptoss_par(),
    ]
    return "\n".join(txt) + "\n"


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "supp_note34_board_r39.tex"
    out.write_text(build())
    print("wrote", out)
