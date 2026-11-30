#!/usr/bin/env python3
"""Analysis registered in registrations/prereg_fig3c_fill.md: the cells that complete the disruption table (Fig. 3c).

New episodes: Gemini 4 Argon's coordinator on rescue-blackout and rescue-misinfo against rescue-clustered (Gemini API,
8 drones, seeds 0-4). Loss = rescue-clustered minus the failure mission, same seed; mean with the 95% bootstrap
interval over seeds (10,000 resamples, seed 0). Stored results shown for the first time: hand-made NatureSwarm
(roost-v3) under lying scouts in the held-out grid (experiments/nc/design_confirm), the shared board under lying scouts
and the greedy planner under slow, lossy links (both already in RESULTS_NC.md).

Writes the section "## Completing the disruption table (Fig. 3c)" of experiments/RESULTS_NC.md and
experiments/nc/fig3c_fill/cells.json (read by scripts/nature_v49_fig3.py in the NMI variant).

  python3 scripts/nc_fig3c_fill.py [--no-md]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = paper_root()
RES = ROOT / "experiments/RESULTS_NC.md"
OUT = ROOT / "experiments/nc/fig3c_fill"
HEAD = "## Completing the disruption table (Fig. 3c)"
NEW = OUT / "stress/e2/gemini-4-argon"
OLD = ROOT / "experiments/nc/info_load/stress/e2/or_google_gemini-4-argon"
SEEDS = range(5)
LABEL = {"rescue-blackout": "radios reach 3 cells", "rescue-misinfo": "false reports", "rescue-basefail": "base silent"}
MODEL = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
         "or_openai_gpt-oss-20b": "gpt-oss 20B", "or_google_gemma-3-12b-it": "Gemma 3 12B"}


def boot(x, B=10000, seed=0):
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (B, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def f3(v):
    return f"{v:+.3f}"


def ci(t):
    return f"{f3(t[0])} [{f3(t[1])}, {f3(t[2])}]"


def score(p):
    return json.loads(Path(p).read_text())["result"]["score"]


def argon():
    S = {}
    for m in ("rescue-clustered", "rescue-blackout", "rescue-misinfo"):
        S[m] = [score(NEW / m / "hierarchy" / f"s{s}.json") for s in SEEDS]
    old = {m: [score(OLD / m / "hierarchy" / f"s{s}.json") for s in SEEDS] for m in ("rescue-clustered", "rescue-basefail")}
    loss = {m: boot(np.array(S["rescue-clustered"]) - np.array(S[m])) for m in ("rescue-blackout", "rescue-misinfo")}
    return S, old, loss


def natureswarm_liars():
    rows = []
    for f in sorted(glob.glob(str(ROOT / "experiments/nc/design_confirm/*/nest-k7-liars/roost-v3/s*.json"))):
        if f.endswith(".calls.json"):
            continue
        model, seed = f.split("/")[-4], int(os.path.basename(f)[1:-5])
        a = json.loads(Path(f.replace("nest-k7-liars", "nest-k7-static")).read_text())["result"]
        b = json.loads(Path(f).read_text())["result"]
        rows.append((model, seed, a["score"], b["score"], float(b["chosen"] == b["liar_target"])))   # promoted cavity
    return rows


def stored_lines():
    t = RES.read_text()
    sec = t.split("### Misinformation: nest-k7-liars against nest-k7-static", 1)[1].split("\n### ", 1)[0]
    m = re.search(r"\| board \| 18 \| ([+\-][\d.]+) \[([+\-][\d.]+), ([+\-][\d.]+)\] \| [^|]* \| [^|]* \| ([\d.]+) \|", sec)
    board = tuple(float(x) for x in m.groups())
    sec = t.split("### Check B: the greedy planner under the failures that define a fragile centre", 1)[1].split("\n### ", 1)[0]
    m = re.search(r"\| slow, lossy links \(mesh radio\) \| 12 \| ([+\-][\d.]+) \[([+\-][\d.]+), ([+\-][\d.]+)\]", sec)
    planner = tuple(float(x) for x in m.groups())
    return board, planner


def main():
    S, old, loss = argon()
    R = natureswarm_liars()
    board, planner = stored_lines()
    L = boot([a - b for _, _, a, b, _ in R])
    nd = int(sum(d for *_, d in R))
    ledger = [json.loads(x) for x in (OUT / "spend.jsonl").read_text().splitlines() if x.strip()]
    spend = sum(r.get("list_usd", 0.0) for r in ledger if r.get("row") == "episode")
    md = [HEAD, "",
          "Protocol: paper_nc/notes/prereg_fig3c_fill.md (written before any episode; amendment A1: the Gemini API "
          "route). Runner scripts/nc_fig3c_fill_run.py, analysis scripts/nc_fig3c_fill.py, episodes in "
          "experiments/nc/fig3c_fill. Of the 27 empty cells of the table, 14 are not applicable (the design does not "
          "exist in that test bed), 3 are filled from stored results, 2 are filled by the new episodes below and 8 "
          "stay not run.", "",
          "### New episodes: Gemini 4 Argon's coordinator under radio loss and false reports", "",
          "Coordinator (design hierarchy), 8 drones, seeds 0-4, Gemini API, default reasoning, temperature 0.7. "
          "Fraction rescued per seed; loss = rescue-clustered minus the failure mission, same seed; mean with the 95% "
          "bootstrap interval over seeds (10,000 resamples).", "",
          "| mission | per seed | mean | loss [95% CI] |", "|---|---|---|---|"]
    for m in ("rescue-clustered", "rescue-blackout", "rescue-misinfo"):
        ps = " / ".join(f"{v:.3f}" for v in S[m])
        md.append(f"| {m} ({LABEL.get(m, 'reference')}) | {ps} | {np.mean(S[m]):.3f} | "
                  f"{ci(loss[m]) if m in loss else '-'} |")
    ob = boot(np.array(old["rescue-clustered"]) - np.array(old["rescue-basefail"]))
    md += ["",
           f"Route check: the stored OpenRouter episodes of study E2 rescued {np.mean(old['rescue-clustered']):.3f} on "
           f"rescue-clustered (Gemini API here: {np.mean(S['rescue-clustered']):.3f}) and lost {ci(ob)} with the base "
           f"silent. List price of the 15 new episodes: US${spend:.2f}.", "",
           "Reading fixed in the protocol: a cell is described as a loss only if its interval excludes zero. "
           + "; ".join(f"{LABEL[m]}: {'a loss' if loss[m][1] > 0 else 'no detectable loss'} ({ci(loss[m])})"
                       for m in loss) + ".", "",
           "### Stored results shown in the table for the first time", "",
           "Hand-made NatureSwarm (roost-v3) under lying scouts, held-out grid (experiments/nc/design_confirm; four "
           "models, three new seeds each): score on nest-k7-static minus score on nest-k7-liars, same cell.", "",
           "| model | cells | nest-k7-static | nest-k7-liars | loss | promoted cavity chosen |", "|---|---|---|---|---|---|"]
    for mo in sorted({r[0] for r in R}, key=list(MODEL).index):
        rr = [r for r in R if r[0] == mo]
        md.append(f"| {MODEL[mo]} | {len(rr)} | {np.mean([r[2] for r in rr]):.3f} | {np.mean([r[3] for r in rr]):.3f} | "
                  f"{f3(np.mean([r[2] - r[3] for r in rr]))} | {int(sum(r[4] for r in rr))} of {len(rr)} |")
    md += [f"| all | {len(R)} | {np.mean([r[2] for r in R]):.3f} | {np.mean([r[3] for r in R]):.3f} | {ci(L)} | "
           f"{nd} of {len(R)} |", "",
           f"Already in this file and now drawn: the shared board under lying scouts (loss {ci(board[:3])}, promoted "
           f"cavity chosen in {board[3]:.2f} of 18 episodes; section 'Misinformation: nest-k7-liars against "
           f"nest-k7-static') and the greedy planner under slow, lossy links on the four drone worlds (loss "
           f"{ci(planner)}, 12 cells; Check B).", ""]
    cells = {"Argon's coordinator|rescue-blackout": {"change": -100 * loss["rescue-blackout"][0], "mark": ""},
             "Argon's coordinator|rescue-misinfo": {"change": -100 * loss["rescue-misinfo"][0], "mark": ""},
             "Hand-made Mosaic|nest": {"change": -100 * L[0], "decoy": 100.0 * nd / len(R), "mark": "†"},
             "Board|nest": {"change": -100 * board[0], "decoy": 100 * board[3], "mark": ""},
             "Greedy planner (no model)|real": {"change": -100 * planner[0], "mark": "‡"},
             "Argon's coordinator|real": {"mark": "‡"}}
    (OUT / "cells.json").write_text(json.dumps(cells, indent=1, ensure_ascii=False))
    # Supplementary Note 15 of the Nature Machine Intelligence version (appended by scripts/nmi_build.py)
    def pts(t):                                   # loss as points with its interval
        return f"{100 * t[0]:.1f} points (95\\% CI {100 * t[1]:.1f} to {100 * t[2]:.1f})"
    pc = {m: f"{100 * np.mean(S[m]):.1f}\\%" for m in S}
    gem = sum(r[4] for r in R if r[0].startswith("gemini"))
    note = ("\n\\subsection*{Supplementary Note 15: Completing the disruption table of Fig.~3c}\\label{sec:supp-fig3c}\n"
            "Fig.~3c shows 17 designs under five disruptions. Of its 85 cells, 14 are blank because the design does not "
            "exist in that test bed. The greedy planner, the original response-threshold drones, wolf pack, fish school, "
            "slime mould and fireflies are drone-rescue designs without a nest-site version. The bee knockout exists "
            "only in nest-site selection. A two-level coordinator needs several districts, and the lying-scouts and "
            "hub-failure missions have one. Eight cells were not run: the shared board under the three hub-failure "
            "missions, where it is not implemented, and the five drone-only local rules under slow, lossy links, a "
            "column that averages nine missions of which five lie outside drone rescue.\n\n"
            "Three cells show stored results that the table did not show before. Under lying scouts the shared board "
            f"lost {pts(board[:3])} and chose the promoted cavity in a third of 18 episodes, in the same grid as the "
            f"other rows. Hand-made \\naturesw{{}} lost {pts(L)} in the held-out grid of Fig.~2b (four models, three new "
            f"seeds each) and chose the promoted cavity in {nd} of {len(R)} episodes, {'none' if gem == 0 else int(gem)} "
            f"of them with the two Gemini models. Under slow, lossy links the greedy planner lost {pts(planner)} on the "
            "four drone worlds on which Argon's coordinator is shown.\n\n"
            "Two cells are new. In a run registered before its first episode, Gemini 4 Argon's coordinator with eight "
            f"drones (seeds 0 to 4) rescued {pc['rescue-clustered']} of victims in the reference mission, "
            f"{pc['rescue-blackout']} when radios reached three cells and {pc['rescue-misinfo']} under false reports: "
            f"a loss of {pts(loss['rescue-blackout'])} and of {pts(loss['rescue-misinfo'])}. These episodes "
            "used the Gemini API, and the reference mission was rerun on it; the stored reference episodes, served "
            f"through OpenRouter, had rescued {100 * np.mean(old['rescue-clustered']):.1f}\\%.\n")
    (OUT / "note15.tex").write_text(note)
    text = "\n".join(md)
    print(text)
    if "--no-md" not in sys.argv:
        body = RES.read_text()
        if HEAD in body:
            head, rest = body.split(HEAD, 1)
            nxt = rest.find("\n## ")
            body = head + text + (rest[nxt + 1:] if nxt >= 0 else "")
        else:
            body = body.rstrip("\n") + "\n\n" + text
        RES.write_text(body)


if __name__ == "__main__":
    main()
