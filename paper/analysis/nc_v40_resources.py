#!/usr/bin/env python3
"""v40: language-model calls and tokens per episode for each design in the main comparisons (stored episodes only; no
model call, no new experiment).

Designs in a comparison were not given equal calls or tokens: these follow from who calls the model and how often.
This script reports, from the stored episode records, the mean calls, prompt (input) tokens and output tokens per
episode of each design that enters a main-text comparison (Table 1), so the reader can see the resources behind
each result:

  A. Growing drone teams, 8 and 128 drones (experiments/nc/span and the stored centre, planner-tool and P-cadence
     arms; both worlds, the three smaller models, seeds 0-2): the coordinator, the matched control (district options,
     one-tick cadence), the coordinator with a planner tool, the state-table, per-district (sharded) and two-level
     coordinators, response-threshold drones, neighbour-only and whole-network Mosaic, bee colonies.
  B. Frontier model, turn-based time, 32 to 128 drones (Table 1 row 7): Argon's coordinator (check A,
     experiments/nc/strong_checks) and Argon's neighbour-only Mosaic (experiments/nc/v30/P-frontier-own), the cells
     of the registered test (5 world instances).
  C. Frontier model, simulated real time, 32 and 64 drones (Table 1 row 8): Argon's coordinator (arm A) and Argon's
     neighbour-only Mosaic (arm AM), realistic condition, seeds 0-2 (experiments/nc/realtime_crossing/main).
  D. Text task, 64 agents (Table 1 row 9; experiments/nc/text_task_clean): the one-reply coordinator, the coordinator
     called once per case and neighbour exchange, three smaller models, six task instances.

NatureEnv small teams (Table 1 rows 1 and 2) are already tabulated per design in RESULTS_NC.md ("Resources per
episode by design"); they are quoted, not recomputed.

Writes (replacing an earlier version of the same section only) the section HEAD of experiments/RESULTS_NC.md and
experiments/nc/v40/resources.csv.

  python3 scripts/nc_v40_resources.py [--no-write]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

import nc_centre as NCA  # noqa: E402
import nc_planner_tool as P  # noqa: E402
import nc_realtime_crossing as RC  # noqa: E402
import nc_v30_p_cadence_run as R  # noqa: E402
import nc_v30_p_frontier_own as FO  # noqa: E402

HEAD = "## v40: calls and tokens per episode by design in the main comparisons (stored data)"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
OUT = ROOT / "experiments/nc/v40"
TEXT = ROOT / "experiments/nc/text_task_clean/episodes"

SPAN_DESIGNS = [  # (stored design id, label)
    (NCA.RAW, "coordinator"),
    (R.DESIGN, "matched control (district options, one-tick cadence)"),
    (P.TOOL, "coordinator with a planner tool"),
    (NCA.TAB, "state-table coordinator"),
    (NCA.SHD, "per-district coordinators"),
    (NCA.H2, "two-level coordinator"),
    (NCA.THR, "response-threshold drones"),
    (NCA.CON, "neighbour-only Mosaic"),
    (NCA.MOS, "whole-network Mosaic"),
    (NCA.BEE, "bee colonies"),
]


def rec(study, design, size, df, calls="calls", inp="in_tok", out="out_tok", units=""):
    return {"study": study, "design": design, "size": size, "episodes": int(len(df)),
            "calls": float(df[calls].mean()), "prompt_tokens": float(df[inp].mean()),
            "output_tokens": float(df[out].mean()),
            "rescued": float(df.groupby("world").score.mean().mean() * 100) if "world" in df and "score" in df else np.nan,
            "units": units}


def span_rows() -> list:
    al, _ = NCA.load(P.SOURCES + (("cadence", R.SPAN_OUT),))
    al = al[(al.design != "best") & al.model.isin(NCA.CHEAP) & al.seed.isin([0, 1, 2])]
    rows = []
    for n in (8, 128):
        for d, lab in SPAN_DESIGNS:
            x = al[(al.design == d) & (al.n == n)]
            if len(x):
                rows.append(rec("growing teams", lab, n, x, units="3 models x 2 worlds x 3 seeds"))
    return rows


def _llm(p: Path):
    r = json.loads(p.read_text())
    return {"calls": r["llm"]["calls"], "in_tok": r["llm"]["prompt_tokens"], "out_tok": r["llm"]["output_tokens"]}


def frontier_rows() -> list:
    co, mo = [], []
    for w in FO.WORLDS:
        for n in FO.SIZES:
            for s in FO.SEEDS:
                pm = FO.NEW / f"{w}-{n}" / FO.MCF / f"s{s}.json"
                if not pm.exists():
                    pm = FO.NEW_OR / f"{w}-{n}" / FO.MCF / f"s{s}.json"
                pc = FO.STRONG / f"{w}-{n}" / FO.RAW / f"s{s}.json"
                if pm.exists() and pc.exists():           # the cells of the registered test
                    mo.append(_llm(pm))
                    co.append(_llm(pc))
    u = "1 model; cells of the registered test"
    return [rec("frontier, turn-based", "Argon's coordinator", "32-128", pd.DataFrame(co), units=u),
            rec("frontier, turn-based", "Argon's neighbour-only Mosaic", "32-128", pd.DataFrame(mo), units=u)]


def realtime_rows() -> list:
    df = RC.load("main")
    df = df[(df.cond == "realistic") & df.n.isin([32, 64]) & df.seed.isin([0, 1, 2])]
    rows = []
    for arm, lab in (("A", "Argon's coordinator"), ("AM", "Argon's neighbour-only Mosaic")):
        x = df[df.arm == arm]
        rows.append(rec("frontier, real time", lab, "32 and 64", x, inp="prompt", out="out",
                        units="1 model; 2 worlds x 3 seeds"))
    return rows


def text_rows() -> list:
    rows = []
    for d, lab in (("coordinator", "one-reply coordinator"), ("percase", "coordinator called once per case"),
                   ("neighbour", "neighbour exchange")):
        E = []
        for p in sorted(TEXT.glob(f"*/{d}/n64/i*_t*.json")):
            r = json.loads(p.read_text())
            if r["model"] not in NCA.CHEAP:
                continue
            C = r["calls"]
            E.append({"calls": len(C), "in_tok": sum(c[2] for c in C), "out_tok": sum(c[3] for c in C)})
        rows.append(rec("text task", lab, 64, pd.DataFrame(E), units="3 models x 6 task instances"))
    return rows


def fmt_int(x):
    return f"{x:,.0f}"


def section(T: pd.DataFrame) -> list:
    L = [HEAD, "",
         "Stored episodes only (no model call, no API cost). Code: scripts/nc_v40_resources.py (loaders of "
         "scripts/nc_centre.py, scripts/nc_planner_tool.py, scripts/nc_v30_p_cadence_run.py, "
         "scripts/nc_v30_p_frontier_own.py and scripts/nc_realtime_crossing.py); table in "
         "experiments/nc/v40/resources.csv. Descriptive. Mean per episode over the units named in each row; prompt "
         "tokens are the input tokens of every call of the episode, output tokens as recorded by the client "
         "(reasoning tokens included where the provider reports them). Calls and tokens were not equalized between "
         "designs: they follow from who calls the model and how often. Victims rescued (growing teams only): mean of the "
         "two worlds' means over models and seeds, the convention of Fig. 2c.", "",
         "| study | design | agents | episodes | calls per episode | prompt tokens per episode | "
         "output tokens per episode | victims rescued (%) | units |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in T.itertuples():
        L.append(f"| {r.study} | {r.design} | {r.size} | {r.episodes} | {r.calls:.1f} | {fmt_int(r.prompt_tokens)} | "
                 f"{fmt_int(r.output_tokens)} | {'-' if not np.isfinite(r.rescued) else f'{r.rescued:.1f}'} | {r.units} |")
    L += ["", "The same rows in thousands of tokens per episode, as printed in the Supplementary Information table "
          "(paper_nature/tables/supp_calls_tokens.tex):", "",
          "| study | design | agents | calls | prompt (thousands) | output (thousands) |", "|---|---|---|---|---|---|"]
    for r in T.itertuples():
        L.append(f"| {r.study} | {r.design} | {r.size} | {r.calls:,.1f} | {r.prompt_tokens / 1000:,.1f} | "
                 f"{r.output_tokens / 1000:,.1f} |")
    g = T.set_index(["study", "design", "size"])

    def v(study, design, size, col):
        return g.loc[(study, design, size), col]
    c128, t128 = v("growing teams", "coordinator", 128, "calls"), v("growing teams", "response-threshold drones", 128,
                                                                    "calls")
    pc, pt = (v("growing teams", "coordinator", 128, "prompt_tokens"),
              v("growing teams", "response-threshold drones", 128, "prompt_tokens"))
    ac = v("frontier, real time", "Argon's coordinator", "32 and 64", "calls")
    am = v("frontier, real time", "Argon's neighbour-only Mosaic", "32 and 64", "calls")
    apc = v("frontier, real time", "Argon's coordinator", "32 and 64", "prompt_tokens")
    apm = v("frontier, real time", "Argon's neighbour-only Mosaic", "32 and 64", "prompt_tokens")
    L += ["",
          f"Ratios (derived from the rows above): with 128 drones, response-threshold drones made {t128 / c128:.0f} "
          f"times as many calls as the coordinator and read {pt / pc:.1f} times as many prompt tokens; in real time "
          f"with 32 and 64 drones, Argon's neighbour-only Mosaic made {am / ac:.0f} times as many calls as Argon's "
          f"coordinator and read {apm / apc:.1f} times as many prompt tokens.", "",
          "NatureEnv small teams (main grid, eight models; quoted from \"Resources per episode by design\" above): "
          "coordinator 19.7 calls and 10663 input tokens per episode, bee 64.9 and 25697.", ""]
    return L


TEX = ROOT / "paper_nature/tables/supp_calls_tokens.tex"
STUDY_TEX = {"growing teams": "Growing teams, time paused (three smaller models)",
             "frontier, turn-based": "Gemini 4 Argon, time paused",
             "frontier, real time": "Gemini 4 Argon, simulated real time",
             "text task": "Text task (three smaller models)"}


def tex_table(T: pd.DataFrame) -> str:
    """Supplementary Table: calls, prompt and output tokens per episode by design (thousands of tokens)"""
    L = [r"%% v40: generated by scripts/nc_v40_resources.py from stored episodes (RESULTS_NC.md, section v40). Do not edit.",
         r"\begingroup\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\begin{longtable}{@{}>{\raggedright}p{0.40\textwidth}rrrrr@{}}",
         r"\caption{\textbf{Model calls and tokens per episode for each design in the main comparisons.} Means per "
         r"episode from the stored episode records. Calls and tokens were not equalized between designs: they follow "
         r"from who calls the model and how often, so a coordinator makes few long calls and decentralized drones many "
         r"short ones. Prompt and output tokens in thousands per episode (output includes reasoning tokens where the "
         r"provider reports them). Rescued, victims rescued (\%), mean of the two worlds; growing teams only. Rows: "
         r"growing teams, three smaller models, both worlds, seeds 0 to 2 (18 episodes per row); Argon with time "
         r"paused, the 17 cells of its comparison with its own neighbour-only Mosaic, 32 to 128 drones; Argon in "
         r"simulated real time, 32 and 64 drones, seeds 0 to 2, in which every call could run at once (Methods M1); "
         r"text task, 64 agents, six task instances. NatureEnv's designs: Supplementary Data~1, sheet resources.}"
         r"\label{tab:supp-calls}\\",
         r"\toprule",
         r"Design & Agents & Calls & Prompt (k) & Output (k) & Rescued \\",
         r"\midrule\endfirsthead",
         r"\toprule Design & Agents & Calls & Prompt (k) & Output (k) & Rescued \\ \midrule\endhead",
         r"\bottomrule\endlastfoot"]
    for study, g in T.groupby("study", sort=False):
        L.append(r"\multicolumn{6}{@{}l}{\textit{" + STUDY_TEX[study] + r"}} \\")
        for r in g.itertuples():
            size = str(r.size).replace("-", " to ")
            resc = "" if not np.isfinite(r.rescued) else f"{r.rescued:.1f}"
            name = r.design[0].upper() + r.design[1:]
            L.append(f"{name} & {size} & {r.calls:.1f} & {r.prompt_tokens / 1000:.1f} & "      # no thousands commas
                     f"{r.output_tokens / 1000:.1f} & {resc} \\\\")
    L += [r"\end{longtable}", r"\endgroup", ""]
    return "\n".join(L)


def write_section(L: list) -> None:
    text = RESULTS.read_text()
    block = "\n".join(L).rstrip() + "\n"
    if HEAD in text:
        a = text.index(HEAD)
        b = text.find("\n## ", a + len(HEAD))
        text = text[:a] + block + ("" if b < 0 else text[b + 1:])
    else:
        text = text.rstrip() + "\n\n" + block
    RESULTS.write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    T = pd.DataFrame(span_rows() + frontier_rows() + realtime_rows() + text_rows())
    L = section(T)
    print("\n".join(L))
    if not a.no_write:
        OUT.mkdir(parents=True, exist_ok=True)
        T.to_csv(OUT / "resources.csv", index=False)
        write_section(L)
        TEX.write_text(tex_table(T))


if __name__ == "__main__":
    main()
