#!/usr/bin/env python3
"""Round 14, analysis A5: would coordinators have dwindled without selection?

Plan: paper_nmi/notes/round14/analysis_plan_r14.md (A5), committed before this script was written.
No model call, no network: the evolution study's own operators (rescueenv/evo_regimes.py: initial_population,
next_generation, mutate) are run with the kept organizations chosen at random.

The study's procedure (scripts/nc_evo_regimes_run.py evolve_line): a population of ten genomes starts with five
genomes with a coordinator (one or two levels) and five without (one per kind of sharing); in each of five generations
every genome is scored, and after generations 0 to 3 the five best are kept and five mutants of them (parents picked by
binary tournament on rank among the five) replace the others. The population of generation 4 is the final population,
and the share of coordinator genomes 'at the end' is the share of central genomes in it (the 'central share' column of
the stored histories).

Neutral run: the same start, the same replacement and mutation code, the same number of generations, with the ranking
of each generation replaced by a random permutation, so that the five kept genomes are a random five and the
tournament's ranks carry no information. 10,000 runs, fixed seeds.

Checks made before the neutral runs: (1) the gene space expresses 161 designs, 2 of them with a coordinator; (2) the
stored histories are reproduced by these operators: every stored line's first population equals
initial_population(line_rng), and every later population equals next_generation applied to the stored ranking, so the
operators used here are the ones that produced the stored runs.

  python3 experiments/review_r14/a5_neutral.py
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
OUT = paper_root() / "experiments/review_r14"

import natureswarm.rescueenv.evo_regimes as E  # noqa: E402  (pure Python operators; no model client is created)

RUNS, SEED0 = 10000, 20261121
NC = ROOT / "experiments/nc"
# the stored lines: (label, group, model, setting, path)
LINES = [
    ("Gemini 2.5 Flash-Lite, 8 drones, population 1", "seven", "R0", 0, NC / "evo_regimes/evolve/gemini-2.5-flash-lite/R0/line0.json"),
    ("Gemini 2.5 Flash-Lite, 8 drones, population 2", "seven", "R0", 1, NC / "evo_regimes/evolve/gemini-2.5-flash-lite/R0/line1.json"),
    ("Gemini 2.5 Flash-Lite, 64 drones, population 1", "seven", "R1", 0, NC / "evo_regimes/evolve/gemini-2.5-flash-lite/R1/line0.json"),
    ("Gemini 2.5 Flash-Lite, 64 drones, population 2", "seven", "R1", 1, NC / "evo_regimes/evolve/gemini-2.5-flash-lite/R1/line1.json"),
    ("Gemini 2.5 Flash-Lite, 8 drones with a silent base, population 1", "seven", "R2", 0, NC / "evo_regimes/evolve/gemini-2.5-flash-lite/R2/line0.json"),
    ("Gemini 2.5 Flash-Lite, 8 drones with a silent base, population 2", "seven", "R2", 1, NC / "evo_regimes/evolve/gemini-2.5-flash-lite/R2/line1.json"),
    ("Gemini 3.1 Flash-Lite, 64 drones", "seven", "R1", 2, NC / "strong_checks/evo/evolve/gemini-3.1-flash-lite/R1/line2.json"),
    ("Gemini 2.5 Flash-Lite, 16 drones, population 1", "16 drones, Gemini 2.5 Flash-Lite", "R3", 0, NC / "evo_span/evolve/gemini-2.5-flash-lite/R3/line0.json"),
    ("Gemini 2.5 Flash-Lite, 16 drones, population 2", "16 drones, Gemini 2.5 Flash-Lite", "R3", 1, NC / "evo_span/evolve/gemini-2.5-flash-lite/R3/line1.json"),
    ("Gemini 4 Argon, 16 drones, population 1", "16 drones, Gemini 4 Argon", "R3", 0, NC / "evo_span/evolve/or_google_gemini-4-argon/R3/line0.json"),
    ("Gemini 4 Argon, 16 drones, population 2", "16 drones, Gemini 4 Argon", "R3", 1, NC / "evo_span/evolve/or_google_gemini-4-argon/R3/line1.json"),
]


# ----------------------------------------------------------------------------- checks
def design_space() -> dict:
    keys = set()
    for control, levels, ch, bee, relay, fade in itertools.product(E.CONTROLS, (1, 2), E.CHANNELS, E.BEE_VARIANTS,
                                                                   E.RELAYS, E.FADES):
        for bits in itertools.product([False, True], repeat=len(E.BOOL_GENES)):
            g = {"control": control, "levels": levels, "channel": ch, "bee": bee, "mos_relay": relay, "mos_fade": fade}
            g.update(dict(zip(E.BOOL_GENES, bits)))
            keys.add((E.is_central(g), E.key(g)))
    return {"designs": len(keys), "with_coordinator": sum(1 for c, _ in keys if c)}


def observed() -> list:
    """The stored lines, with a replay of the operators on the stored rankings."""
    out = []
    for label, group, regime, line, path in LINES:
        h = json.loads(path.read_text())
        assert len(h) == E.GENERATIONS and all(len(g["population"]) == E.POP for g in h)
        rng = E.line_rng(regime, line)
        pop = E.initial_population(rng, E.POP)
        ok = True
        for gi, gen in enumerate(h):
            by_pos = {p["position"]: p for p in gen["population"]}
            stored = [by_pos[i]["genome"] for i in range(E.POP)]
            ok = ok and stored == pop
            if gi < len(h) - 1:
                order = [p["position"] for p in gen["population"]]          # the stored ranking (best first)
                pop = E.next_generation(pop, order, rng)
        counts = [sum(bool(p["central"]) for p in gen["population"]) for gen in h]
        assert all(bool(p["central"]) == E.is_central(p["genome"]) for gen in h for p in gen["population"])
        win = h[-1]["population"][0]
        out.append({"label": label, "group": group, "central_by_generation": counts, "final_central": counts[-1],
                    "final_share": counts[-1] / E.POP, "winner": win["key"], "winner_central": bool(win["central"]),
                    "reproduced_by_operators": bool(ok)})
    return out


# ----------------------------------------------------------------------------- the neutral runs
def neutral() -> pd.DataFrame:
    rows = []
    for r in range(RUNS):
        rng = random.Random(SEED0 + r)                  # the operators' stream: the start, parents and mutations
        sel = random.Random(10 ** 9 + SEED0 + r)        # which genomes are kept: a random ranking
        pop = E.initial_population(rng, E.POP)
        counts = [sum(E.is_central(g) for g in pop)]
        for _ in range(E.GENERATIONS - 1):
            order = list(range(len(pop)))
            sel.shuffle(order)
            pop = E.next_generation(pop, order, rng)
            counts.append(sum(E.is_central(g) for g in pop))
        fam = [E.family(g) for g in pop]
        rows.append({"run": r, **{f"central_g{i}": c for i, c in enumerate(counts)},
                     **{f"final_{f}": fam.count(f) for f in E.FAMILIES},
                     "final_distinct_designs": len({E.key(g) for g in pop})})
    return pd.DataFrame(rows)


def tails(pmf: np.ndarray, k: int) -> tuple:
    return float(pmf[: k + 1].sum()), float(pmf[k:].sum())


def conv(pmf: np.ndarray, m: int) -> np.ndarray:
    out = np.array([1.0])
    for _ in range(m):
        out = np.convolve(out, pmf)
    return out


def analyse(N: pd.DataFrame, O: list, space: dict) -> dict:
    last = f"central_g{E.GENERATIONS - 1}"
    pmf = np.bincount(N[last], minlength=E.POP + 1) / len(N)
    cdf = np.cumsum(pmf)
    q05 = int(np.searchsorted(cdf, 0.05 - 1e-12))
    q95 = int(np.searchsorted(cdf, 0.95 - 1e-12))
    res = {"runs": len(N), "design_space": space, "final_pmf": [float(x) for x in pmf],
           "final_mean_share": float(N[last].mean() / E.POP), "final_sd_share": float(N[last].std(ddof=1) / E.POP),
           "central_90": [q05 / E.POP, q95 / E.POP],
           "by_generation": [{"generation": i, "mean_share": float(N[f"central_g{i}"].mean() / E.POP),
                              "q05": float(np.percentile(N[f"central_g{i}"], 5) / E.POP),
                              "q95": float(np.percentile(N[f"central_g{i}"], 95) / E.POP)}
                             for i in range(E.GENERATIONS)],
           "final_family_share": {f: float(N[f"final_{f}"].mean() / E.POP) for f in E.FAMILIES},
           "final_distinct_designs_mean": float(N.final_distinct_designs.mean()),
           "share_of_runs_without_any_coordinator": float(pmf[0]), "populations": [], "groups": {}}
    # with no selection there is no winner; a member drawn at random from a final population is decentralized with
    # probability 1 - mean share, and independently so in each population
    res["p_random_member_decentralized"] = 1.0 - res["final_mean_share"]
    for o in O:
        lo, hi = tails(pmf, o["final_central"])
        inside = (lo >= 0.05) and (hi >= 0.05)
        res["populations"].append({**o, "neutral_p_at_or_below": lo, "neutral_p_at_or_above": hi,
                                   "inside_central_90": bool(inside)})
    for grp in dict.fromkeys(o["group"] for o in O):
        g = [o for o in O if o["group"] == grp]
        tot = sum(o["final_central"] for o in g)
        dist = conv(pmf, len(g))                       # the sum of independent neutral populations
        cd = np.cumsum(dist)
        res["groups"][grp] = {"populations": len(g), "central_genomes": tot, "genomes": E.POP * len(g),
                              "mean_share": tot / (E.POP * len(g)),
                              "neutral_p_sum_at_or_below": float(dist[: tot + 1].sum()),
                              "neutral_p_sum_at_or_above": float(dist[tot:].sum()),
                              "neutral_central_90_of_mean_share": [int(np.searchsorted(cd, 0.05 - 1e-12)) / (E.POP * len(g)),
                                                                   int(np.searchsorted(cd, 0.95 - 1e-12)) / (E.POP * len(g))],
                              "max_final_share": max(o["final_share"] for o in g),
                              "neutral_p_all_at_or_below_max": float(tails(pmf, max(o["final_central"] for o in g))[0] ** len(g)),
                              "min_final_share": min(o["final_share"] for o in g),
                              "neutral_p_all_at_or_above_min": float(tails(pmf, min(o["final_central"] for o in g))[1] ** len(g))}
    return res


# ----------------------------------------------------------------------------- output
def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def pf(p):
    return f"{p:.4f}" if p >= 0.0001 else f"{p:.1e}"


def summary(R: dict) -> str:
    seven = [p for p in R["populations"] if p["group"] == "seven"]
    inside7 = sum(p["inside_central_90"] for p in seven)
    g7 = R["groups"]["seven"]
    gf, ga = R["groups"]["16 drones, Gemini 2.5 Flash-Lite"], R["groups"]["16 drones, Gemini 4 Argon"]
    pmf = R["final_pmf"]
    L = ["# A5. Would coordinators have dwindled without selection?", "",
         "Script: `experiments/review_r14/a5_neutral.py` (no model call; rerun from the repository root). "
         "Machine-readable: `a5_results.json`, `a5_neutral_runs.csv` (one row per run), `a5_distribution.csv`.", "",
         "## What was run", "",
         f"{R['runs']:,} neutral runs of the evolution study's own code (rescueenv/evo_regimes.py): the stratified start "
         "of five genomes with a coordinator and five without, five generations, and after each of the first four the "
         "study's replacement (five genomes kept, five mutants of them made by the study's tournament and mutation "
         "code), with the ranking by rescues replaced by a random ranking, so that the kept five are a random five. "
         f"Seeds {SEED0} to {SEED0 + R['runs'] - 1}.", "",
         "Two checks first. The gene space expresses "
         f"{R['design_space']['designs']} designs, {R['design_space']['with_coordinator']} of them with a coordinator, as "
         "the manuscript says. And the operators used here are the ones behind the stored runs: replaying them on the "
         "stored rankings reproduces every genome of every generation in "
         f"{sum(p['reproduced_by_operators'] for p in R['populations'])} of {len(R['populations'])} stored populations.", "",
         "## The neutral distribution", "",
         f"Final share of coordinator genomes (one or two levels) in the population of generation 4: mean "
         f"{pct(R['final_mean_share'])}%, standard deviation {pct(R['final_sd_share'])} points; central 90% "
         f"{pct(R['central_90'][0], 0)}% to {pct(R['central_90'][1], 0)}%. A population ended without any coordinator "
         f"genome in {pct(R['share_of_runs_without_any_coordinator'], 2)}% of the runs.", "",
         "| coordinator genomes in the final ten | " + " | ".join(str(k) for k in range(E.POP + 1)) + " |",
         "|---|" + "---|" * (E.POP + 1),
         "| share of neutral runs (%) | " + " | ".join(pct(x, 2) for x in pmf) + " |",
         "| cumulative (%) | " + " | ".join(pct(x, 2) for x in np.cumsum(pmf)) + " |", "",
         "By generation (share of coordinator genomes, %): "
         + "; ".join(f"generation {g['generation']}: mean {pct(g['mean_share'])}, 5th to 95th percentile "
                     f"{pct(g['q05'], 0)} to {pct(g['q95'], 0)}" for g in R["by_generation"]) + ".", "",
         "Why the neutral mean stays at one half although only 2 of 161 designs have a coordinator: 'who decides' is one "
         "gene with two values, and the study's mutation flips it with probability 0.2 in either direction, whatever "
         "the other genes are. A kept genome is copied unchanged, so the expected share p of a generation becomes "
         "0.5 p + 0.5 (0.8 p + 0.2 (1 - p)) = 0.8 p + 0.1, whose fixed point is 0.5, the starting share. Mutation moves "
         "a population among the 159 decentralized designs but not away from coordinators. The neutral final "
         "populations by kind of design (%): "
         + ", ".join(f"{E.FAMILY_LABEL[f]} {pct(v)}" for f, v in R["final_family_share"].items()) + ".", "",
         "## Where the observed populations fall", "",
         "| population | coordinator genomes by generation (of 10) | final share % | neutral runs at or below it % | "
         "neutral runs at or above it % | inside the neutral central 90% | winner |", "|---|---|---|---|---|---|---|"]
    for p in R["populations"]:
        L.append(f"| {p['label']} | {', '.join(str(c) for c in p['central_by_generation'])} | {pct(p['final_share'], 0)} | "
                 f"{pct(p['neutral_p_at_or_below'], 2)} | {pct(p['neutral_p_at_or_above'], 2)} | "
                 f"{'yes' if p['inside_central_90'] else 'no'} | {E.label(p['winner'])} |")
    L += ["",
          "A final share counts as inside the central 90% when at least 5% of the neutral runs lie at or below it and "
          "at least 5% at or above it.", "",
          "Taken together (independent populations under no selection; sums by convolution of the neutral "
          "distribution):", "",
          "| populations | coordinator genomes in the final populations | neutral probability of a sum this low | of a sum "
          "this high | neutral central 90% of the mean share % |", "|---|---|---|---|---|"]
    names = {"seven": "the seven populations of the main result (Gemini 2.5 and 3.1 Flash-Lite)",
             "16 drones, Gemini 2.5 Flash-Lite": "16 drones, Gemini 2.5 Flash-Lite (two populations)",
             "16 drones, Gemini 4 Argon": "16 drones, Gemini 4 Argon (two populations)"}
    for k, g in R["groups"].items():
        c = g["neutral_central_90_of_mean_share"]
        L.append(f"| {names[k]} | {g['central_genomes']} of {g['genomes']} ({pct(g['mean_share'])}%) | "
                 f"{pf(g['neutral_p_sum_at_or_below'])} | {pf(g['neutral_p_sum_at_or_above'])} | {pct(c[0], 0)} to "
                 f"{pct(c[1], 0)} |")
    stands = inside7 < len(seven) and g7["neutral_p_sum_at_or_below"] < 0.05
    L += ["", "## Verdict against the plan's criterion", "",
          f"- Observed final shares of the seven populations: {', '.join(pct(p['final_share'], 0) + '%' for p in seven)}. "
          f"Inside the neutral central 90% ({pct(R['central_90'][0], 0)}% to {pct(R['central_90'][1], 0)}%): "
          f"**{inside7} of {len(seven)}**.",
          f"- All seven at or below {pct(g7['max_final_share'], 0)}%: neutral probability "
          f"{pf(g7['neutral_p_all_at_or_below_max'])}. Four coordinator genomes or fewer among the 70 final genomes: "
          f"neutral probability {pf(g7['neutral_p_sum_at_or_below'])} (expected under no selection: 35).", ""]
    ins = [p for p in seven if p["inside_central_90"]]
    nw = sum(not p["winner_central"] for p in seven)
    pw = R["p_random_member_decentralized"] ** len(seven)
    L.insert(-1, f"- Winners: {nw} of {len(seven)} populations ended with a decentralized winner. With no selection a "
                 f"member drawn at random from a final population is decentralized with probability "
                 f"{pct(R['p_random_member_decentralized'])}%, so all seven would be with probability {pf(pw)}.")
    if stands:
        L.append("**The wording stands for the seven populations together: the fall of coordinator genomes is not a "
                 "result of the search space.** Without selection the study's operators keep coordinator genomes at "
                 "about half of a population on average, and seven populations all ending at a fifth or less is not "
                 "what they produce.")
        if ins:
            L += ["",
                  f"**One qualification is needed, because the criterion is met by {len(ins)} of the seven populations "
                  "taken singly.** A population of ten drifts widely in four rounds of replacement (the neutral "
                  f"standard deviation is {pct(R['final_sd_share'])} points), so a single population ending at 10% or "
                  f"20% is not unusual without selection: "
                  + "; ".join(f"{p['label']} ended at {pct(p['final_share'], 0)}%, which "
                              f"{pct(p['neutral_p_at_or_below'], 1)}% of neutral runs reach or fall below" for p in ins)
                  + f". The other {len(seven) - len(ins)} ended with no coordinator genome, which "
                  f"{pct(R['share_of_runs_without_any_coordinator'], 1)}% of neutral runs do. The sentence should "
                  "therefore rest on the seven populations together (and on their winners), not on any one of them, "
                  "and the neutral distribution should be reported beside it."]
    else:
        L.append("**The wording must change:** the observed shares are inside what the operators produce without "
                 "selection, so the sentence that evolution dropped the coordinator has to be rewritten as a result of "
                 "the search space.")
    L += ["", "## Notes for the manuscript", "",
          "- The referees' premise (2 designs with a coordinator against 159 without, so mutation alone moves "
          "populations away from coordinators) does not hold for these operators, for the reason given above. The "
          "longer source of the Supplementary Notes (paper_nmi/sections/supp_notes.tex, 'A random draw of designs') "
          "says that a random draw gives each of the two coordinator designs a probability of 0.25; the same balance "
          "holds for mutation, and a sentence saying so in the Methods would answer the point.",
          f"- The 16-drone populations: Gemini 2.5 Flash-Lite's two ended with {gf['central_genomes']} coordinator genomes "
          f"of 20 (neutral probability of a sum this low {pf(gf['neutral_p_sum_at_or_below'])}); Gemini 4 Argon's two "
          f"with {ga['central_genomes']} of 20 (neutral probability of a sum this high "
          f"{pf(ga['neutral_p_sum_at_or_above'])}). Both departures from one half are in the direction the main text "
          "reports. Singly: "
          + "; ".join(f"{p['label']} {pct(p['final_share'], 0)}%, {'inside' if p['inside_central_90'] else 'outside'} "
                      "the neutral central 90%" for p in R["populations"] if p["group"] != "seven")
          + ". With two populations per model this contrast is thinner than the seven-population result.",
          "- The main text's 'Organizations with a coordinator fell from half of each population to at most a fifth' "
          "agrees with the stored histories (final shares above). While this analysis ran, the section heading was "
          "changed from 'Evolution drops smaller models' coordinators' to 'Selection among designs drops smaller "
          "models' coordinators'; the verdict applies to either wording.",
          "", "## What could not be computed", "",
          "- Nothing the plan asks for is missing. The neutral run removes selection among genomes; it keeps the "
          "study's elitism (the five kept genomes are copied unchanged), as the plan specifies. The seven populations "
          "were treated as independent under no selection; in the stored study each has its own random stream, and the "
          "16-drone populations of the two models share their start and random stream by design (the same line index), "
          "so the two models' 16-drone populations are not independent of each other and were not pooled."]
    return "\n".join(L) + "\n"


def main():
    space = design_space()
    assert space == {"designs": 161, "with_coordinator": 2}, space
    O = observed()
    N = neutral()
    R = analyse(N, O, space)
    N.to_csv(OUT / "a5_neutral_runs.csv", index=False)
    pd.DataFrame({"coordinator_genomes_final": range(E.POP + 1), "share_of_neutral_runs": R["final_pmf"],
                  "cumulative": np.cumsum(R["final_pmf"])}).to_csv(OUT / "a5_distribution.csv", index=False)
    (OUT / "a5_results.json").write_text(json.dumps(R, indent=1, default=float))
    md = summary(R)
    (OUT / "a5_summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
