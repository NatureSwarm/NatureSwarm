"""Search methods over the genome of the evolution-across-regimes study (rescueenv/evo_regimes.py).

Protocol: registrations/evo_dev_protocol.md (development, then a frozen method), registrations/prereg_evo_methods.md
(the confirmation, written after the freeze). Runner: scripts/nc_evo_methods_run.py; analysis: scripts/nc_evo_methods.py;
tests: tests/test_evo_methods.py.

Every method searches the same space (E.GENES; 161 expressed designs) with the same budget per line: 5 generations
(batches) of 10 genome evaluations, each evaluation the mean fraction rescued over that generation's training seeds
(R0, R2: 5 seeds; R1 and the transfer regime T: 1 seed of 64 drones). Line k of every method starts from the same
stratified population (E.initial_population; methods that use a start) and sees the same training seeds, so methods
differ only in how they propose genomes and pick their winner. This module holds no I/O: a line program receives a
context (ctx) that evaluates genomes, asks the operator language model and hands out random streams
(scripts/nc_evo_methods_run.py; tests use a synthetic evaluator and a scripted model).

Baselines (fixed before development; their behaviour is fingerprinted, tests/test_evo_methods.py):
  A  truncation evolution: E.initial_population, E.rank, E.next_generation (the stored study's code path)
  B  random search: every genome drawn independently with E.random_genome (the marginal of the stratified start)
  C  TPE: a univariate tree-structured Parzen estimator over the conditional genome (optuna's defaults; optuna is
     not installed here, so a small implementation follows its rules: gamma(n) = min(ceil(0.1 n), 25), prior weight
     1, 24 candidates, the default observation weights); batch 0 is the stratified start
  D  LLM designer (ADAS-style meta-agent search): Gemini 4 Argon reads the genome space, the task and the archive of
     every evaluated genome with its training fitness and proposes the five new genomes of each generation; the best
     five survive and are re-evaluated (A's bookkeeping)
  E  LLM-guided island evolution (FunSearch / AlphaEvolve / OpenEvolve style): two islands of five; each child is
     written by Argon from one or two parents sampled from its island's archive (softmax over fitness, temperature
     0.05); the weaker island is reseeded from the best of the other after generation 2
The colony evolver (our method; versions in VERSIONS, added during development) is the configurable engine run_colony;
D and E are configurations of the same engine.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from types import SimpleNamespace

import numpy as np

from natureswarm.natureenv.common import stable_seed

from . import evo_regimes as E

# ----------------------------------------------------------------------------- regimes and seeds
TRANSFER = "T"
T_SPEC = SimpleNamespace(world="simple", n=64, c=0.5)          # coupled districts (rescueenv/coupled.py)
DEV_REGIMES = list(E.REGIME_ORDER)                              # R0, R1, R2
ALL_REGIMES = DEV_REGIMES + [TRANSFER]
SEEDS_PER_GEN = {"R0": 5, "R1": 1, "R2": 5, "T": 1}
POP, GENERATIONS = 10, 5
EVALS_PER_LINE = POP * GENERATIONS
RLABEL = {"R0": "R0 small, benign (8 drones)", "R1": "R1 large (64 drones)", "R2": "R2 base failure (8 drones)",
          "T": "T coupled districts (64 drones, c = 0.5)"}

# development evaluation seeds: disjoint from the stored held-out seeds (200-209) and from every stored RescueEnv
# episode (checked before the protocol); held-out seeds of the confirmation: the stored ones, and 200-207 in T
DEV_EVAL_SEEDS = {"R0": list(range(500, 510)), "R1": list(range(500, 505)), "R2": list(range(500, 510))}
HELDOUT_SEEDS = dict(E.HELDOUT_SEEDS, T=list(range(200, 208)))
TRAIN_RANGE = {"dev": (10000, 20000), "conf": (20000, 30000), "fp": (30000, 40000)}


def regime_config(regime: str):
    if regime != TRANSFER:
        return E.regime_config(regime)
    from . import coupled as CPL
    return CPL.coupled_config(T_SPEC.world, T_SPEC.n, T_SPEC.c)


def make(regime: str, g: dict, engine, seed: int):
    """The mission of a regime run by a genome's design. R0-R2: rescueenv/evo_regimes.py make (unchanged). T: the
    span-world class of the genome (as E.make builds it at 64 drones) wrapped by rescueenv/coupled.py coupled_class,
    which moves the victim sites after the world is built (the coupled study's code path for its designs)."""
    if regime != TRANSFER:
        return E.make(regime, g, engine, seed)
    from . import coupled as CPL
    cfg = regime_config(regime)
    f, org, spec = E.org_and_spec(g)
    plain_roost = not (isinstance(spec, E.MosaicSpec) and (spec.relay != "network" or spec.fade))
    S = E.span_classes(cfg.districts)
    if f == "two-level":
        return CPL.coupled_class(S.C.Real)(cfg, org, engine, seed)
    if f == "threshold":
        return CPL.coupled_class(S.C.Fix)(cfg, org, engine, seed, spec)
    if f == "mosaic":
        if plain_roost:
            return CPL.coupled_class(S.C.Roost)(cfg, org, engine, seed, E._plain(spec))
        return CPL.coupled_class(S.Mosaic)(cfg, org, engine, seed, spec)
    if f == "wolf":
        return CPL.coupled_class(S.Wolf)(cfg, org, engine, seed)
    return CPL.coupled_class(S.C.Rescue)(cfg, org, engine, seed)


def train_seeds(phase: str, regime: str, line: int, gen: int) -> list:
    """Fresh training seeds of a generation (batch) of line k: drawn per phase, regime, line and generation from the
    phase's range (development 10000-19999, confirmation 20000-29999), so phases never share a training world."""
    lo, hi = TRAIN_RANGE[phase]
    out, i = [], 0
    while len(out) < SEEDS_PER_GEN[regime]:
        s = lo + stable_seed("evo-methods-seed", phase, regime, line, gen, i) % (hi - lo)
        if s not in out:
            out.append(s)
        i += 1
    return out


def initial(phase: str, regime: str, line: int) -> list:
    """The stratified start of line k (E.initial_population), shared by every method that uses a start."""
    return E.initial_population(random.Random(stable_seed("evo-methods-init", phase, regime, line)), POP)


def method_rng(phase: str, method: str, regime: str, line: int) -> random.Random:
    return random.Random(stable_seed("evo-methods-rng", phase, method, regime, line))


# ----------------------------------------------------------------------------- genome values and validation
GENE_VALUES = {"control": list(E.CONTROLS), "levels": [1, 2], "channel": list(E.CHANNELS), "bee": list(E.BEE_VARIANTS),
               **{k: [False, True] for k in E.BOOL_GENES}, "mos_relay": list(E.RELAYS), "mos_fade": list(E.FADES)}
EXTRA_KEYS = {"name", "note", "rationale", "idea", "why"}       # tolerated (dropped) keys in a proposed genome
assert list(GENE_VALUES) == E.GENES


def validate(obj) -> tuple:
    """(genome, []) for a valid proposal, else (None, [reasons]). Every gene must be present with an allowed JSON value
    of the right type (booleans as true/false, levels and fade as integers); unknown keys other than a short note are
    an error."""
    if not isinstance(obj, dict):
        return None, ["not a JSON object"]
    errs = []
    for k in obj:
        if k not in GENE_VALUES and k not in EXTRA_KEYS:
            errs.append(f"unknown gene '{k}'")
    g = {}
    for k, vals in GENE_VALUES.items():
        if k not in obj:
            errs.append(f"missing gene '{k}'")
            continue
        v = obj[k]
        ok = any(v == a and type(v) is type(a) for a in vals)
        if not ok:
            errs.append(f"gene '{k}' has value {json.dumps(v)}; allowed: {', '.join(json.dumps(a) for a in vals)}")
        else:
            g[k] = v
    return (g, []) if not errs else (None, errs)


def parse_genomes(text: str) -> tuple:
    """The list under "genomes" of the last JSON object in a reply that has that key, or (None, reason)."""
    text = text or ""
    dec = json.JSONDecoder()
    for i in [j for j, ch in enumerate(text) if ch == "{"][::-1]:
        try:
            obj, _ = dec.raw_decode(text[i:])
        except ValueError:
            continue
        if isinstance(obj, dict) and "genomes" in obj:
            if isinstance(obj["genomes"], list):
                return obj["genomes"], ""
            return None, '"genomes" is not a list'
    return None, 'no JSON object with a "genomes" list found'


def compact(g: dict) -> str:
    """The expressed genes of a genome as compact JSON (what the operator model reads for evaluated designs)."""
    return json.dumps(E.relevant(g), separators=(", ", ": "))


def full(g: dict) -> str:
    return json.dumps({k: g[k] for k in E.GENES}, separators=(", ", ": "))


# ----------------------------------------------------------------------------- prompts (version "p1")
GENOME_TEXT = """TEAM DESIGN SPACE
A team design (a genome) has 15 genes. Every genome must give all 15 genes; genes that a design does not use are ignored, and two genomes with the same used genes are the same design (161 distinct designs in all). Every agent of a team (each drone, or each coordinator) is the same language model, Gemini 2.5 Flash-Lite, at temperature 0.7 with replies of at most 700 tokens. A design fixes who decides, what information each agent receives and the instruction that describes it.

- control: "central" or "self".
  "central": no drone decides for itself; coordinators at the base station read the reports of the drones they hear and assign each idle drone one option (search an area, go to a victim site, hold position as a radio relay, return to recharge).
  "self": there is no coordinator; each drone is its own agent and chooses its next option itself, with the information channel set by `channel`.
- levels: 1 or 2. Used only when control is "central". 1: one coordinator orders every idle drone. 2: group coordinators each order the idle drones of one group (about ten drones; in a 64-drone world one group per district), and a top coordinator reads the groups' recommendations and asks each group to give priority to one victim site.
- channel: "none", "bee", "threshold", "wolf" or "mosaic". Used only when control is "self".
  "none": solitary drones; no drone shares information with another.
  "bee": drones back at a base advertise victim sites they found; an advertisement's strength shows how strongly its sender recommends the site, repeated advertisements fade, and a recruit learns only the place and must look for itself (variants: gene bee).
  "threshold": the base posts how strongly each task (search, rescue, relay) needs more drones; each drone has a personal threshold for each task and takes on a task when its stimulus clearly exceeds its threshold (genes thr_local, thr_areas, thr_adaptive).
  "wolf": drones work in fixed pairs; a drone's pack-mate's position and finds are shared with it while the two are in radio range of each other (gene wolf_roles).
  "mosaic": each drone carries its own record of the team's reports (the victim sites drones saw, with how many victims, when and by how many drones, and the sites found empty) and passes it on by radio; there is no coordinator (genes mos_*).
- bee: "standard", "noquorum", "nostop" or "verify". Used only with channel "bee". "standard": a site is no longer advertised once enough drones have left for it (a quorum), and drones that found an advertised site empty or next to the flames send stop signals that weaken its advertisements. "noquorum": as standard without the quorum. "nostop": as standard without stop signals. "verify": as standard, but a single stop signal cancels a site's advertisements, and advertisements show how many drones advertised the site after seeing victims there themselves.
- thr_local: true or false. Used only with channel "threshold". true: a drone that sees victims waiting near it senses a rescue stimulus of 10 there, whatever the base posts.
- thr_areas: true or false. Used only with channel "threshold". true: the base posts how much of every search area it has seen (a search stimulus per area) instead of naming one least-searched area.
- thr_adaptive: true or false. Used only with channel "threshold". true: doing a task lowers a drone's threshold for it and raises its other thresholds, so drones specialise; false: thresholds stay fixed.
- wolf_roles: true or false. Used only with channel "wolf". true: in each pair a lead chooses where the pair searches, and a flank searches next to the lead and joins it when a victim needs two drones; false: the two pack-mates are equal.
- mos_coverage: true or false. Used only with channel "mosaic". true: records carry the cells each drone has searched, so a drone can sweep cells no team-mate has seen.
- mos_status: true or false. Used only with channel "mosaic". true: records carry what each drone is doing (heading to a site, searching an area), so drones see how many others already head to a site.
- mos_verify: true or false. Used only with channel "mosaic". true: a site report carries its evidence (how many drones saw victims there, how many found it empty, and when), and a site reported by others is offered only while its newest report shows victims, so one drone that finds it empty stops others from being sent there.
- mos_majority: true or false. Used only with channel "mosaic" and mos_verify true. true: a site reported by others is offered only while more drones saw victims there than found it empty.
- mos_pairing: true or false. Used only with channel "mosaic". true: a drone waiting alone at a victim trapped under rubble calls for a second drone, and the call is passed on with the records.
- mos_relay: "network" or "contact". Used only with channel "mosaic". "network": records pass to every drone connected by radio, directly or through other drones and the base radio. "contact": each tick a drone exchanges records only with the drones within its own radio range, so news travels one hop per tick.
- mos_fade: 0, 10 or 20. Used only with channel "mosaic". 0: reports passed on by others do not fade. 10 or 20: a site reported by other drones is no longer offered once its newest report is more than that many ticks old (a drone's own observations do not fade)."""

MISSION_TEXT = ("THE TASK\nA team of search-and-rescue drones works after an earthquake for 60 ticks. Drones fly up to 3 "
                "cells per tick and spot victims within 2 cells. Most victims are rescued when one drone hovers over "
                "them for two ticks; victims trapped under rubble (about a quarter) need two drones there at the same "
                "time. A fire spreads from one ignition; it kills the victims it reaches and destroys drones caught in "
                "it, and flying next to the flames risks heat damage. Batteries last 30 ticks of flight; drones recharge "
                "at a base, and their autopilot flies them home when the battery runs low. Radios reach 12 cells, and "
                "drones relay for each other. In each 35-by-35-cell district, 18 victims lie in three clusters of four "
                "and six single sites.")
REGIME_TEXT = {
    "R0": "This world: 8 drones and one base station in the middle of a 35-by-35-cell area; radio messages are "
          "instantaneous and lossless.",
    "R1": "This world: 64 drones in an area of 140 by 70 cells divided into 8 districts of 35 by 35 cells, each like the "
          "8-drone world with its own base station and 8 drones at the start (144 victims in all). The base station "
          "network reaches every drone, so coordinators hear and can order every drone; a coordinator reads the "
          "reports of every drone it orders.",
    "R2": "This world: 8 drones and one base station in the middle of a 35-by-35-cell area. The base station fails from "
          "tick 15 to tick 44: during that time it relays, stores and posts nothing (drones can still recharge there).",
    "T": "This world: 64 drones in an area of 140 by 70 cells divided into 8 districts of 35 by 35 cells, each with its "
         "own base station and 8 drones at the start (144 victims in all), but the victims are unevenly spread: two "
         "hotspot districts each receive half of the victims of their neighbouring districts, so drones must leave "
         "their own district to help. The base station network reaches every drone, so coordinators hear and can order "
         "every drone.",
}


def fitness_text(regime: str, winner_rule: str) -> str:
    k = SEEDS_PER_GEN[regime]
    worlds = "one fresh training world" if k == 1 else f"{k} fresh training worlds"
    end = {"final": "the best design of the last generation",
           "lifetime": "the design with the highest mean training fitness over its evaluations (at least two)"}.get(
        winner_rule, "the design with the best training fitness of the whole search")
    return (f"HOW DESIGNS ARE SCORED\nThe training fitness of a design is the fraction of victims rescued by tick 60, "
            f"averaged over {worlds} of its generation; each generation uses new worlds, so scores are noisy. The search "
            f"runs 5 generations of 10 evaluations (50 in all); its result is {end}, which is then tested on new worlds.")


def task_block(regime: str, winner_rule: str) -> str:
    return "\n\n".join([MISSION_TEXT + " " + REGIME_TEXT[regime], GENOME_TEXT, fitness_text(regime, winner_rule)])


SYSTEM_TEXT = ("You design teams of language-model agents. You work in a fixed design space and learn from the scores of "
               "the designs already tested. Reply with your reasoning, if any, and end with the requested JSON object.")

FORMAT_TEXT = ('End your reply with one JSON object of the form {{"genomes": [{{"control": ..., "levels": ..., "channel": '
               '..., "bee": ..., "thr_local": ..., "thr_areas": ..., "thr_adaptive": ..., "wolf_roles": ..., '
               '"mos_coverage": ..., "mos_status": ..., "mos_verify": ..., "mos_majority": ..., "mos_pairing": ..., '
               '"mos_relay": ..., "mos_fade": ...}}]}} with exactly {n} genome(s), each giving all 15 genes as JSON '
               'values (strings, the integers 1, 2, 0, 10, 20, or true/false, as listed above).')


def archive_table(hist: dict) -> str:
    rows = ["generation | design (used genes) | training fitness | efficiency"]
    for e in hist["evals"]:
        rows.append(f"{e['gen']} | {compact(e['genome'])} | {e['fitness']:.3f} | {e['eff']:.3f}")
    return "\n".join(rows)


def diag_line(diag: dict) -> str:
    """One line of a design's episode diagnostics (prompt version p2)."""
    if not diag:
        return ""
    parts = []
    for key, _ in DIAG_LABELS:
        v = diag.get(key)
        if v is None or not np.isfinite(v) or key == "rescued":
            continue
        lab = DIAG_SHORT[key]
        parts.append(f"{lab} {v:.1f}" if key in ("lost", "tok_call", "calls") else f"{lab} {v:.2f}")
    return "; ".join(parts)


DIAG_SHORT = {"dead": "killed by fire", "rescued_t30": "rescued by tick 30", "trapped": "trapped victims freed",
              "lost": "drones lost", "coverage": "area searched", "t_search": "decisions to search",
              "t_site": "decisions to go to a site", "t_wait": "decisions to wait at a trapped victim",
              "t_return": "decisions to return", "t_relay": "decisions to relay", "dup": "duplicate share",
              "stale": "stale share", "far": "cross-district share", "idle": "idle share",
              "tok_call": "prompt tokens per call", "calls": "calls per episode", "parse_fail": "unparsed replies"}


def design_prompt(hist: dict, regime: str, gen: int, survivors: list, n: int, winner_rule: str, pv: str = "p1",
                  diags: dict = None) -> str:
    assert pv in ("p1", "p2")
    if pv == "p2":
        surv = "\n".join(f"- {compact(e['genome'])} (fitness {e['fitness']:.3f} in generation {e['gen']})\n  what "
                         f"happened in its episodes: {diag_line((diags or {}).get(e['i']))}" for e in survivors)
    else:
        surv = "\n".join(f"- {compact(e['genome'])} (fitness {e['fitness']:.3f} in generation {e['gen']})" for e in survivors)
    return "\n\n".join([
        task_block(regime, winner_rule),
        f"THE SEARCH SO FAR (generation {gen} of 4 is next; generation 0 was a fixed starting population)\nEvery design "
        f"evaluated so far in this search, with its generation, training fitness (mean fraction rescued over that "
        f"generation's worlds) and efficiency (mean fraction rescued over the 60 ticks); a design evaluated in several "
        f"generations is listed once per evaluation:\n{archive_table(hist)}",
        f"The best designs of generation {gen - 1} survive and are evaluated again in generation {gen}:\n{surv}",
        f"YOUR JOB\nPropose {n} new design(s) for the other place(s) of generation {gen}, aiming to find a design that "
        f"rescues as many victims as possible on new worlds. Each must be a design not listed above, and they must "
        f"differ from each other. You may think first. " + FORMAT_TEXT.format(n=n)])


def child_prompt(parents: list, regime: str, winner_rule: str, pv: str = "p1", diags: dict = None) -> str:
    assert pv in ("p1", "p2")
    ps = sorted(parents, key=lambda e: (e["fitness"], e["eff"]))
    lines = "\n".join(f"Design {chr(65 + i)} (generation {e['gen']}): {full(e['genome'])}\n  training fitness "
                      f"{e['fitness']:.3f}, efficiency {e['eff']:.3f}"
                      + (f"\n  what happened in its episodes: {diag_line((diags or {}).get(e['i']))}" if pv == "p2" else "")
                      for i, e in enumerate(ps))
    return "\n\n".join([
        task_block(regime, winner_rule),
        f"DESIGNS FROM YOUR PART OF THE SEARCH (lower fitness first)\n{lines}",
        "YOUR JOB\nWrite one new design that you expect to rescue more victims on new worlds than these. It must be a "
        "design that has not been evaluated in this search (it must differ from the design(s) above in at least one "
        "used gene). You may think first. " + FORMAT_TEXT.format(n=1)])


DIAG_LABELS = [
    ("rescued", "fraction of victims rescued"), ("dead", "fraction of victims killed by the fire"),
    ("rescued_t30", "fraction rescued by tick 30"), ("trapped", "fraction of trapped victims freed"),
    ("lost", "drones lost"), ("coverage", "fraction of the area searched"),
    ("t_search", "share of drone decisions: search an area"), ("t_site", "share of drone decisions: go to a victim site"),
    ("t_wait", "share of drone decisions: wait at a trapped victim for a second drone"),
    ("t_return", "share of drone decisions: return to recharge"), ("t_relay", "share of drone decisions: hold as a relay"),
    ("dup", "duplicate share: site choices that send a drone where enough drones already head"),
    ("stale", "stale share: site choices to sites with no victim waiting"),
    ("far", "cross-district share: choices that send a drone to another district"),
    ("idle", "share of drone-ticks idle"), ("tok_call", "prompt tokens per model call"),
    ("calls", "model calls per episode"), ("parse_fail", "share of replies that could not be parsed")]


def cultural_prompt(parent: dict, diag: dict, regime: str, winner_rule: str, pv: str = "p1") -> str:
    assert pv in ("p1", "p2")
    k = SEEDS_PER_GEN[regime]
    d = "\n".join(f"- {lab}: {diag[key]:.3f}" if key not in ("lost", "tok_call", "calls") else f"- {lab}: {diag[key]:.1f}"
                  for key, lab in DIAG_LABELS if key in diag and diag[key] is not None and np.isfinite(diag[key]))
    return "\n\n".join([
        task_block(regime, winner_rule),
        f"A DESIGN AND WHAT HAPPENED IN ITS EPISODES\nDesign (generation {parent['gen']}): {full(parent['genome'])}\n"
        f"training fitness {parent['fitness']:.3f} over {k} world(s). Means over those episodes:\n{d}",
        "YOUR JOB\nPropose one directed change: a new design that differs from this one in one or a few genes and "
        "addresses what these numbers show. It must be a design that has not been evaluated in this search. You may "
        "think first. " + FORMAT_TEXT.format(n=1)])


def reask_text(accepted: list, problems: list, n: int, taken: list) -> str:
    acc = "\n".join(f"- {compact(g)}" for g in accepted) or "- none"
    pro = "\n".join(f"- {p}" for p in problems) or "- none"
    tk = "\n".join(f"- {k}" for k in taken)
    return (f"\n\nCORRECTION\nYour previous reply could not be used in full. Accepted so far:\n{acc}\nProblems:\n{pro}\n"
            f"Designs already taken in this search (by their short names):\n{tk}\n"
            f"Give {n} more design(s), each new and valid. " + FORMAT_TEXT.format(n=n))


# ----------------------------------------------------------------------------- episode diagnostics
def diagnostics(recs: list) -> dict:
    """Means over a genome's episodes on one generation's seeds of what the episode logs record: outcome, task shares,
    tokens and parse failures; in the 64-drone worlds also the duplicate, stale and cross-district shares of site and
    search choices (as scripts/nc_span.py measures them) and the idle share. The 8-drone missions do not log
    assignments, so their duplicate, stale and cross-district shares are absent."""
    rows = []
    for r in recs:
        res, ll = r["result"], r["llm"]
        t = res.get("tasks", {})
        tot = max(1, sum(t.values()))
        d = {"rescued": res["score"], "dead": res.get("dead", 0) / max(1, res.get("victims", 1)),
             "rescued_t30": res["curve"][min(30, len(res["curve"]) - 1)] if res.get("curve") else np.nan,
             "trapped": res.get("trapped_rescued", 0) / max(1, res.get("trapped_total", 1)),
             "lost": float(res.get("lost", 0)), "coverage": res.get("coverage", np.nan),
             "t_search": t.get("search", 0) / tot, "t_site": t.get("site", 0) / tot, "t_wait": t.get("wait", 0) / tot,
             "t_return": t.get("return", 0) / tot, "t_relay": t.get("relay", 0) / tot,
             "tok_call": ll["prompt_tokens"] / max(1, ll["calls"]), "calls": float(ll["calls"]),
             "parse_fail": ll.get("parse_failures", 0) / max(1, ll["calls"])}
        sp = res.get("span")
        if sp:
            A = sp.get("assign", [])
            sites = [a for a in A if a[3] == "site"]
            go = [a for a in A if len(a) > 8 and a[3] in ("site", "search")]
            d["dup"] = float(np.mean([a[5] >= a[6] > 0 for a in sites])) if sites else np.nan
            d["stale"] = float(np.mean([a[6] == 0 for a in sites])) if sites else np.nan
            d["far"] = float(np.mean([a[8] != a[7] for a in go])) if go else np.nan
            d["idle"] = sp.get("idle_ticks", 0) / max(1, sp.get("alive_ticks", 1))
        rows.append(d)
    keys = sorted({k for d in rows for k in d})
    out = {}
    for k in keys:
        v = [d[k] for d in rows if k in d and d[k] is not None and np.isfinite(d[k])]
        out[k] = float(np.mean(v)) if v else np.nan
    return out


# ----------------------------------------------------------------------------- niches (MAP-Elites descriptors)
REACH = ["local", "neighbour", "network"]


def reach(g: dict) -> str:
    """How far information travels: none or local (solitary drones; wolf pack-mates in radio range), neighbour relay
    (Mosaic with contact relay), whole network (coordinators, bee advertisements and threshold stimuli posted by the
    base station, Mosaic with network relay)."""
    f = E.family(g)
    if f in ("solitary", "wolf"):
        return "local"
    if f == "mosaic" and E.relevant(g)["mos_relay"] == "contact":
        return "neighbour"
    return "network"


# tertiles of the mean prompt tokens per call of the stored evolution study's training episodes (Gemini 2.5
# Flash-Lite; scripts/nc_evo_methods_run.py token_edges, computed before the protocol); T uses R1's edges
TOKEN_EDGES = {"R0": (818.2, 938.9), "R1": (999.5, 1192.7), "R2": (848.8, 1027.9)}


def token_bin(regime: str, tok: float) -> int:
    lo, hi = TOKEN_EDGES["R1" if regime == TRANSFER else regime]
    return 0 if tok < lo else (1 if tok < hi else 2)


def niche(regime: str, g: dict, tok: float) -> tuple:
    return ("central" if E.is_central(g) else "decentralized", reach(g), token_bin(regime, tok))


# ----------------------------------------------------------------------------- recombination of gene modules
MODULES = [("who decides", ["control", "levels"]),
           ("channel and relay", ["channel", "bee", "thr_local", "thr_areas", "thr_adaptive", "wolf_roles", "mos_relay"]),
           ("coverage", ["mos_coverage"]), ("status", ["mos_status"]), ("verify", ["mos_verify", "mos_majority"]),
           ("pairing", ["mos_pairing"]), ("fade", ["mos_fade"])]
assert sorted(k for _, ks in MODULES for k in ks) == sorted(E.GENES)


def recombine(a: dict, b: dict, rng: random.Random) -> tuple:
    """Uniform crossover of gene modules: each module comes whole from parent a or b (probability 1/2 each)."""
    child, took = {}, []
    for name, ks in MODULES:
        src = b if rng.random() < 0.5 else a
        if src is b:
            took.append(name)
        for k in ks:
            child[k] = src[k]
    return {k: child[k] for k in E.GENES}, took


# ----------------------------------------------------------------------------- TPE (univariate, optuna's defaults)
def tpe_params(g: dict) -> dict:
    """The active parameters of a genome in the tree-structured space (define-by-run order)."""
    r = E.relevant(g)
    p = {"control": r["control"]}
    if r["control"] == "central":
        p["levels"] = r["levels"]
        return p
    p["channel"] = r["channel"]
    for k in ("bee", "thr_local", "thr_areas", "thr_adaptive", "wolf_roles", "mos_coverage", "mos_status", "mos_verify",
              "mos_majority", "mos_pairing", "mos_relay", "mos_fade"):
        if k in r and not (k == "mos_majority" and not r["mos_verify"]):
            p[k] = r[k]
    return p


def _tpe_weights(n: int) -> np.ndarray:
    """optuna default_weights: ones below 25 observations, else a ramp for the older ones and ones for the last 25."""
    if n == 0:
        return np.zeros(0)
    if n < 25:
        return np.ones(n)
    return np.concatenate([np.linspace(1.0 / n, 1.0, num=n - 25), np.ones(25)])


class TPE:
    """Univariate TPE over the conditional genome (Bergstra et al. 2011; optuna's TPESampler defaults). Observations
    are split by value into the best gamma(n) = min(ceil(0.1 n), 25) and the rest; for each active parameter, l(x) and
    g(x) are mixtures of categorical kernels (an observation's kernel puts 1 + prior/K on its category and prior/K on
    every category, normalized; a uniform prior component of weight 1); 24 candidates are drawn from l and the one
    with the largest log l - log g is kept. Before 10 observations parameters are drawn uniformly."""

    N_STARTUP, N_CAND, PRIOR = 10, 24, 1.0

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.obs = []                            # (params, (fitness, eff, -order))

    def tell(self, g: dict, fitness: float, eff: float):
        self.obs.append((tpe_params(g), (round(fitness, 9), round(eff, 9), -len(self.obs))))

    def _split(self):
        order = sorted(range(len(self.obs)), key=lambda i: self.obs[i][1], reverse=True)
        n_below = min(math.ceil(0.1 * len(self.obs)), 25)
        below = sorted(order[:n_below])
        above = sorted(order[n_below:])
        return below, above

    def _density(self, idx: list, name: str, choices: list) -> np.ndarray:
        K = len(choices)
        obs = [self.obs[i][0][name] for i in idx if name in self.obs[i][0]]
        w = _tpe_weights(len(obs))
        dens = np.full(K, self.PRIOR * (1.0 / K))           # prior component, weight PRIOR
        for wi, x in zip(w, obs):
            kern = np.full(K, self.PRIOR / K)
            kern[choices.index(x)] += 1.0
            dens += wi * kern / kern.sum()
        return dens / (w.sum() + self.PRIOR)

    def _suggest(self, name: str, choices: list):
        if len(self.obs) < self.N_STARTUP:
            return self.rng.choice(choices)
        below, above = self._split()
        l = self._density(below, name, choices)
        gq = self._density(above, name, choices)
        cands = [choices[self._draw(l)] for _ in range(self.N_CAND)]
        score = [math.log(l[choices.index(c)]) - math.log(gq[choices.index(c)]) for c in cands]
        return cands[int(np.argmax(score))]

    def _draw(self, p: np.ndarray) -> int:
        u, acc = self.rng.random(), 0.0
        for i, x in enumerate(p):
            acc += x
            if u < acc:
                return i
        return len(p) - 1

    def ask(self) -> dict:
        g = E.random_genome(self.rng)                       # unused genes stay random (neutral)
        g["control"] = self._suggest("control", GENE_VALUES["control"])
        if g["control"] == "central":
            g["levels"] = self._suggest("levels", GENE_VALUES["levels"])
            return g
        g["channel"] = self._suggest("channel", GENE_VALUES["channel"])
        ch = g["channel"]
        names = {"bee": ["bee"], "threshold": ["thr_local", "thr_areas", "thr_adaptive"], "wolf": ["wolf_roles"],
                 "mosaic": ["mos_coverage", "mos_status", "mos_verify", "mos_majority", "mos_pairing", "mos_relay",
                            "mos_fade"]}.get(ch, [])
        for k in names:
            if k == "mos_majority" and not g["mos_verify"]:
                continue
            g[k] = self._suggest(k, GENE_VALUES[k])
        return g


# ----------------------------------------------------------------------------- adaptive operator selection
class ProbMatch:
    """Probability matching (Goldberg 1990; Thierens 2005): quality q_a <- q_a + alpha (mean credit_a - q_a) for the
    operators used in a generation; p_a = p_min + (1 - K p_min) q_a / sum q. Credits are 1 (offspring fitter than its
    first parent), 0.5 (equal) or 0."""

    def __init__(self, init: dict, alpha: float = 0.3, p_min: float = 0.1):
        self.arms = [a for a, p in init.items() if p > 0]
        tot = sum(init[a] for a in self.arms)
        self.q = {a: init[a] / tot for a in self.arms}
        self.alpha, self.p_min = alpha, p_min

    def probs(self) -> dict:
        K, s = len(self.arms), sum(self.q.values())
        return {a: self.p_min + (1 - K * self.p_min) * (self.q[a] / s if s > 0 else 1.0 / K) for a in self.arms}

    def update(self, credits: dict):
        for a, cs in credits.items():
            if a in self.q and cs:
                self.q[a] += self.alpha * (float(np.mean(cs)) - self.q[a])


# ----------------------------------------------------------------------------- line bookkeeping
def new_history(method: str, regime: str, line: int, phase: str, config: dict = None) -> dict:
    return {"method": method, "regime": regime, "line": line, "phase": phase, "config": config or {}, "evals": [],
            "gens": [], "events": [], "winner": None}


def evaluate(ctx, hist: dict, members: list, gen: int) -> list:
    """Evaluate a generation's members (dicts with genome, deme, origin) on the generation's seeds; append the
    evaluations to the history in slot order and return them."""
    res = ctx.evaluate([m["genome"] for m in members], gen)
    out = []
    for slot, (m, r) in enumerate(zip(members, res)):
        g = m["genome"]
        e = {"i": len(hist["evals"]), "gen": gen, "slot": slot, "deme": m.get("deme", 0), "genome": g,
             "key": E.key(g), "family": E.family(g), "central": E.is_central(g), "fitness": float(r["fitness"]),
             "eff": float(r["eff"]), "scores": r.get("scores", {}), "tok": float(r.get("tok", np.nan)),
             "list_usd": float(r.get("list_usd", 0.0)), "origin": m.get("origin", {})}
        e["niche"] = list(niche(hist["regime"], g, e["tok"])) if np.isfinite(e["tok"]) else None
        hist["evals"].append(e)
        out.append(e)
    ctx.diag_cache.update({(gen, e["i"]): r.get("diag") for e, r in zip(out, res)})
    hist["gens"].append({"gen": gen, "seeds": ctx.seeds(gen), "members": [e["i"] for e in out]})
    return out


def rank_evals(evs: list) -> list:
    """Evaluations ordered by fitness, then efficiency, then slot (survivors first), as E.rank."""
    return sorted(evs, key=lambda e: (-round(e["fitness"], 9), -round(e["eff"], 9), e["slot"]))


def best_ever(hist: dict) -> dict:
    return sorted(hist["evals"], key=lambda e: (-round(e["fitness"], 9), -round(e["eff"], 9), e["i"]))[0]


def lifetime(hist: dict, min_evals: int = 2) -> dict:
    """The design with the highest mean training fitness over all its evaluations in the line, among designs evaluated
    at least min_evals times (ties: more evaluations, then efficiency, then the earliest); else the best evaluation."""
    by = {}
    for e in hist["evals"]:
        by.setdefault(e["key"], []).append(e)
    ok = {k: v for k, v in by.items() if len(v) >= min_evals}
    if not ok:
        return best_ever(hist)
    k = sorted(ok, key=lambda k: (-round(float(np.mean([e["fitness"] for e in ok[k]])), 9), -len(ok[k]),
                                  -round(float(np.mean([e["eff"] for e in ok[k]])), 9), ok[k][0]["i"]))[0]
    return ok[k][-1]


def finish(hist: dict, rule: str) -> dict:
    if rule == "final":
        last = [hist["evals"][i] for i in hist["gens"][-1]["members"]]
        w = rank_evals(last)[0]
    elif rule == "lifetime":
        w = lifetime(hist)
    else:
        w = best_ever(hist)
    hist["winner"] = {"genome": w["genome"], "key": w["key"], "eval": w["i"], "fitness": w["fitness"], "rule": rule}
    return hist


# ----------------------------------------------------------------------------- baselines A, B, C
def run_A(ctx, hist: dict, init: list = None, rng: random.Random = None) -> dict:
    """Truncation evolution exactly as scripts/nc_evo_regimes_run.py evolve_line (E.rank, E.next_generation)."""
    rng = rng or ctx.rng("A")
    pop = list(init if init is not None else ctx.initial())
    for gen in range(GENERATIONS):
        origin = [{"op": "init"}] * len(pop) if gen == 0 else [{"op": "survivor"}] * (POP // 2) + [{"op": "mutate"}] * (POP - POP // 2)
        evs = evaluate(ctx, hist, [{"genome": g, "origin": o} for g, o in zip(pop, origin)], gen)
        order = E.rank(pop, [e["fitness"] for e in evs], [e["eff"] for e in evs])
        hist["gens"][-1]["order"] = order
        if gen < GENERATIONS - 1:
            pop = E.next_generation(pop, order, rng)
    return finish(hist, "final")


def run_B(ctx, hist: dict) -> dict:
    """Random search: 5 batches of 10 genomes, each drawn independently with E.random_genome (the marginal law of a
    member of the stratified start: control, levels, channel and every other gene uniform)."""
    rng = ctx.rng("B")
    for gen in range(GENERATIONS):
        evaluate(ctx, hist, [{"genome": E.random_genome(rng), "origin": {"op": "random"}} for _ in range(POP)], gen)
    return finish(hist, "best")


def run_C(ctx, hist: dict) -> dict:
    """TPE: batch 0 is the stratified start (enqueued); batches 1-4 hold 10 TPE suggestions each, made from the
    evaluations of the earlier batches."""
    tpe = TPE(ctx.rng("C"))
    pop = ctx.initial()
    for gen in range(GENERATIONS):
        if gen:
            pop = [tpe.ask() for _ in range(POP)]
        evs = evaluate(ctx, hist, [{"genome": g, "origin": {"op": "init" if gen == 0 else "tpe"}} for g in pop], gen)
        for e in evs:
            tpe.tell(e["genome"], e["fitness"], e["eff"])
    return finish(hist, "best")


# ----------------------------------------------------------------------------- the configurable engine (D, E, ours)
BASE_CONFIG = {
    "demes": 1,                 # 1 or 2 sub-populations (islands / demes) of POP / demes
    "survival": "half",         # half (best half survives, re-evaluated) | none (all slots new) | lifecycle (budding)
    "b": 2,                     # lifecycle: colonies that bud per deme (the rest of the top survive; the others die)
    "parents": "tournament",    # tournament (binary, on rank among survivors) | softmax (deme archive) | budders | niche
    "tau": 0.05,                # softmax temperature on training fitness
    "two_parent_p": 0.5,        # llm_child: probability of showing two parents instead of one
    "ops": {"mutate": 1.0},     # offspring operators: mutate | recombine | llm_child | cultural | design
    "aos": None,                # {"alpha": 0.3, "p_min": 0.1}: probability matching on the operator mix (per line)
    "migration": 0,             # migrants per generation between the two demes
    "cull_after": [],           # generations after which the weaker island is reseeded (archive demes)
    "winner": "final",          # final (best of the last generation) | best (best evaluation of the line) | lifetime
                                # (highest mean fitness over a design's evaluations, at least two)
    "reask": 2,                 # re-asks of the operator model for invalid or duplicate proposals
    "prompts": "p1",
    "last_gen": "offspring",    # offspring (as every other generation) | elite_reeval (the last generation re-evaluates
                                # the line's best distinct designs; use with the lifetime winner rule)
}
D_CONFIG = dict(BASE_CONFIG, ops={"design": 1.0})
E_CONFIG = dict(BASE_CONFIG, demes=2, survival="none", parents="softmax", ops={"llm_child": 1.0}, cull_after=[2],
                winner="best")
VERSIONS = {}                   # colony evolver versions (development; old versions are never changed)

# round 1 (2026-11-05): the strongest baseline of phase 1 is D (the LLM designer); each version adds one family of
# nature-inspired mechanisms to D's configuration
VERSIONS["colony-v1"] = dict(D_CONFIG, survival="lifecycle", b=5, parents="budders",
                             ops={"design": 0.6, "mutate": 0.4}, winner="lifetime")
#   colony life cycle: the colonies above the median bud one daughter each (a designer proposal, or a mutated copy of
#   the budding colony); the colonies below go extinct; survivors are re-evaluated, and the winner is the colony with
#   the best lifetime fitness (mean over its evaluations, at least two)
VERSIONS["colony-v2"] = dict(D_CONFIG, ops={"design": 0.6, "cultural": 0.4}, prompts="p2")
#   cultural inheritance: the designer also reads each survivor's episode diagnostics, and some daughters are directed
#   mutations Argon writes from a survivor's diagnostics
VERSIONS["colony-v3"] = dict(D_CONFIG, demes=2, ops={"design": 0.7, "recombine": 0.3}, migration=1)
#   demes with migration and recombination: two sub-populations of five (two survivors, three daughters each, one
#   designer call per deme), one migrant swapped per generation, daughters by module crossover of two survivors
VERSIONS["colony-v4"] = dict(D_CONFIG, parents="niche", ops={"design": 0.4, "cultural": 0.2, "recombine": 0.2,
                                                             "mutate": 0.2}, aos={"alpha": 0.3, "p_min": 0.1},
                             prompts="p2")
#   niches and a meta-evolver: parents of the non-designer daughters drawn uniformly from the line's MAP-Elites elites
#   (who decides x information reach x prompt-token bin); the operator mix adapts by probability matching

# round 2 (2026-11-05): the life cycle helped in R2 and cultural inheritance in R1; combine them, and test re-evaluating
# the line's best designs in the last generation (more evaluations of the candidates the winner is chosen from)
VERSIONS["colony-v5"] = dict(VERSIONS["colony-v1"], ops={"design": 0.45, "cultural": 0.3, "mutate": 0.25}, prompts="p2")
#   life cycle (v1) + cultural inheritance (v2): budding daughters are designer proposals that read the survivors'
#   diagnostics, directed mutations of the budding colony written from its diagnostics, or mutated copies
VERSIONS["colony-v6"] = dict(VERSIONS["colony-v5"], last_gen="elite_reeval")
#   v5, and the last generation re-evaluates the ten best distinct designs of the line (lifetime winner)
VERSIONS["colony-v7"] = dict(VERSIONS["colony-v2"], last_gen="elite_reeval", winner="lifetime")
#   cultural inheritance (v2, D's truncation bookkeeping) with the elite re-evaluation and the lifetime winner

# round 3 (2026-11-05): the last version allowed by the protocol
VERSIONS["colony-v8"] = dict(VERSIONS["colony-v5"], ops={"design": 0.6, "cultural": 0.25, "mutate": 0.15})
#   v5 with more of the budding daughters written by the designer (0.6; directed cultural mutations 0.25, mutated
#   copies 0.15): v5's life cycle carried its R2 gain, while D's designer proposals did best in R0 and R1


def _softmax_pick(evs: list, k: int, tau: float, rng: random.Random) -> list:
    pool = list(evs)
    out = []
    for _ in range(min(k, len(pool))):
        f = np.array([e["fitness"] for e in pool])
        w = np.exp((f - f.max()) / tau)
        u, acc, j = rng.random() * w.sum(), 0.0, len(pool) - 1
        for i, x in enumerate(w):
            acc += x
            if u < acc:
                j = i
                break
        out.append(pool.pop(j))
    return out


def _choose(p: dict, rng: random.Random) -> str:
    keys = sorted(p)
    u, acc = rng.random() * sum(p.values()), 0.0
    for k in keys:
        acc += p[k]
        if u < acc:
            return k
    return keys[-1]


def run_colony(ctx, hist: dict, cfg: dict) -> dict:
    """The configurable engine. Each generation: evaluate the 10 members; per deme, rank them (fitness, efficiency,
    slot) and form the deme's next members: survivors (re-evaluated) and offspring slots. Survival: 'half' keeps the
    best half; 'none' keeps no one (archive-based islands); 'lifecycle' (colony life cycle) lets the best b colonies
    bud one daughter each and keeps the best POP/demes - b (the lowest go extinct). Each offspring slot draws an
    operator from the mix (or the adaptive mix) and its parent(s) by the parent rule; operator-model proposals that are
    invalid or already evaluated in the line are re-asked up to `reask` times and then replaced by a plain mutation of
    the slot's first parent (logged). Migration: population demes swap `migration` random members; archive demes copy
    their best `migration` evaluations into the other's archive. Culling (archive demes): after the listed generations
    the island with the lower best fitness is reseeded with the other island's best evaluation."""
    cfg = dict(BASE_CONFIG, **cfg)
    hist["config"] = cfg
    rng = ctx.rng(hist["method"])
    D = cfg["demes"]
    size = POP // D
    members = [{"genome": g, "deme": (i // size), "origin": {"op": "init"}} for i, g in enumerate(ctx.initial())]
    archives = [[] for _ in range(D)]
    elites = {}
    aos = ProbMatch(cfg["ops"], **cfg["aos"]) if cfg.get("aos") else None
    for gen in range(GENERATIONS):
        evs = evaluate(ctx, hist, members, gen)
        for e in evs:
            archives[e["deme"]].append(e)
            if e["niche"] is not None:
                nk = tuple(e["niche"])
                if nk not in elites or e["fitness"] > elites[nk]["fitness"]:
                    elites[nk] = e
        if aos is not None and gen > 0:
            cr = _credits(hist, evs)
            aos.update(cr)
            hist["events"].append({"kind": "aos", "gen": gen, "credits": cr, "probs": aos.probs()})
        if gen == GENERATIONS - 1:
            break
        if gen in cfg["cull_after"] and D == 2 and cfg["survival"] == "none":
            best = [max(a, key=lambda e: (e["fitness"], e["eff"], -e["i"])) for a in archives]
            weak = 0 if (best[0]["fitness"], best[0]["eff"]) < (best[1]["fitness"], best[1]["eff"]) else 1
            archives[weak] = [best[1 - weak]]
            hist["events"].append({"kind": "cull", "gen": gen, "island": weak, "reseeded_with": best[1 - weak]["i"]})
        if cfg["migration"] and D == 2 and cfg["survival"] == "none":
            tops = [rank_evals(a)[: cfg["migration"]] for a in archives]
            for d in (0, 1):
                archives[1 - d] = archives[1 - d] + [e for e in tops[d] if e not in archives[1 - d]]
            hist["events"].append({"kind": "migrate", "gen": gen, "copied": [[e["i"] for e in t] for t in tops]})
        mix = aos.probs() if aos is not None else {k: v for k, v in cfg["ops"].items() if v > 0}
        if cfg.get("last_gen") == "elite_reeval" and gen == GENERATIONS - 2:
            members = _elite_reeval(hist, D)
            hist["events"].append({"kind": "elite_reeval", "gen": gen + 1, "keys": [E.key(m["genome"]) for m in members]})
            continue
        members = _next_members(ctx, hist, cfg, gen, evs, archives, elites, mix, rng)
        if cfg["migration"] and D == 2 and cfg["survival"] != "none":
            for _ in range(cfg["migration"]):
                a = rng.choice([i for i, m in enumerate(members) if m["deme"] == 0])
                b = rng.choice([i for i, m in enumerate(members) if m["deme"] == 1])
                members[a]["deme"], members[b]["deme"] = 1, 0
                hist["events"].append({"kind": "migrate", "gen": gen + 1, "swap": [a, b]})
            members = [m for d in range(D) for m in members if m["deme"] == d]
    return finish(hist, cfg["winner"])


def _elite_reeval(hist: dict, D: int) -> list:
    """The last generation re-evaluates the line's best distinct designs by mean training fitness over their
    evaluations so far (ties: more evaluations, efficiency, the earliest), POP of them (fewer distinct designs: the best
    repeat in order)."""
    by = {}
    for e in hist["evals"]:
        by.setdefault(e["key"], []).append(e)
    ks = sorted(by, key=lambda k: (-round(float(np.mean([e["fitness"] for e in by[k]])), 9), -len(by[k]),
                                   -round(float(np.mean([e["eff"] for e in by[k]])), 9), by[k][0]["i"]))
    picks = [ks[i % len(ks)] for i in range(POP)]
    size = POP // D
    return [{"genome": by[k][-1]["genome"], "deme": i // size, "origin": {"op": "reeval", "of": by[k][-1]["i"]}}
            for i, k in enumerate(picks)]


def _credits(hist: dict, evs: list) -> dict:
    """Offspring credits of a generation: 1, 0.5 or 0 by the offspring's fitness against its first parent's most recent
    fitness (the same generation's re-evaluation when the parent survived, else its own evaluation)."""
    now = {e["key"]: e for e in evs if e["origin"].get("op") == "survivor"}
    out = {}
    for e in evs:
        o = e["origin"]
        if o.get("op") in (None, "init", "survivor") or not o.get("parents"):
            continue
        p = hist["evals"][o["parents"][0]]
        pf = now[p["key"]]["fitness"] if p["key"] in now else p["fitness"]
        c = 1.0 if e["fitness"] > pf + 1e-9 else (0.5 if abs(e["fitness"] - pf) <= 1e-9 else 0.0)
        out.setdefault(o.get("planned", o["op"]), []).append(c)
    return out


def _next_members(ctx, hist, cfg, gen, evs, archives, elites, mix, rng) -> list:
    D = cfg["demes"]
    size = POP // D
    plan = []                           # (deme, operator, [parent evals])
    survivors = {}
    for d in range(D):
        ranked = rank_evals([e for e in evs if e["deme"] == d])
        if cfg["survival"] == "half":
            surv, n_off = ranked[: size // 2], size - size // 2
        elif cfg["survival"] == "lifecycle":
            surv, n_off = ranked[: size - cfg["b"]], cfg["b"]
        else:
            surv, n_off = [], size
        survivors[d] = surv
        budders = ranked[: cfg["b"]]
        for j in range(n_off):
            op = _choose(mix, rng)
            two = op == "recombine" or (op == "llm_child" and rng.random() < cfg["two_parent_p"])
            k = 2 if two else 1
            if cfg["parents"] == "tournament":
                pool = surv or ranked
                ps = []
                for _ in range(k):
                    rest = [e for e in pool if e not in ps] if ps else pool     # a second parent differs from the first
                    if len(rest) == 1:
                        ps.append(rest[0])
                        continue
                    a, b = rng.sample(range(len(rest)), 2)
                    ps.append(rest[min(a, b)])
            elif cfg["parents"] == "softmax":
                ps = _softmax_pick(archives[d], k, cfg["tau"], rng)
            elif cfg["parents"] == "budders":
                ps = [budders[j % len(budders)]]
                if k == 2:
                    ps.append(budders[(j + 1) % len(budders)] if len(budders) > 1 else ranked[1])
            else:                                       # niche: uniform over the line's elites
                pool = [elites[n] for n in sorted(elites)]
                ps = [pool[rng.randrange(len(pool))] for _ in range(k)]
            if op == "recombine" and len(ps) < 2:        # a one-genome archive: no second parent
                op = "mutate"
            plan.append((d, op, ps))
    taken = {e["key"] for e in hist["evals"]}
    children = _resolve(ctx, hist, cfg, gen + 1, plan, survivors, taken, rng)
    out = []
    for d in range(D):
        out += [{"genome": e["genome"], "deme": d, "origin": {"op": "survivor", "of": e["i"]}} for e in survivors[d]]
        out += [c for c in children if c["deme"] == d]
    return out


def _resolve(ctx, hist, cfg, gen, plan, survivors, taken, rng) -> list:
    """Children of the plan in slot order. Operator-model calls are made in parallel (first attempts), then checked in
    slot order; re-asks follow one slot at a time."""
    rule, regime, pv = cfg["winner"], hist["regime"], cfg["prompts"]
    jobs = {}
    design_slots = {}
    diags = {i: dg for (g_, i), dg in ctx.diag_cache.items()} if pv == "p2" else None
    for idx, (d, op, ps) in enumerate(plan):
        if op == "llm_child":
            jobs[idx] = ("child", child_prompt(ps, regime, rule, pv, diags), 1)
        elif op == "cultural":
            diag = ctx.diag_cache.get((ps[0]["gen"], ps[0]["i"])) or {}
            jobs[idx] = ("cultural", cultural_prompt(ps[0], diag, regime, rule, pv), 1)
        elif op == "design":
            design_slots.setdefault(d, []).append(idx)
    for d, idxs in design_slots.items():
        jobs[("design", d)] = ("design", design_prompt(hist, regime, gen, survivors[d] or rank_evals(
            [hist["evals"][i] for i in hist["gens"][-1]["members"]])[:POP // 2], len(idxs), rule, pv, diags), len(idxs))
    first = ctx.ask_many({j: (kind, prompt) for j, (kind, prompt, _) in jobs.items()}, gen, attempt=0) if jobs else {}
    out = [None] * len(plan)
    now = set()
    for idx, (d, op, ps) in enumerate(plan):
        o = {"op": op, "planned": op, "parents": [p["i"] for p in ps]}
        if op == "mutate":
            out[idx] = {"genome": E.mutate(ps[0]["genome"], rng), "deme": d, "origin": o}
        elif op == "recombine":
            child, took = recombine(ps[0]["genome"], ps[1]["genome"], rng)
            o["modules_from_second"] = took
            out[idx] = {"genome": child, "deme": d, "origin": o}
    for idx, (d, op, ps) in enumerate(plan):
        if op in ("llm_child", "cultural"):
            g, log = _ask_until(ctx, jobs[idx], first[idx], 1, gen, cfg["reask"], taken | now)
            o = {"op": op, "planned": op, "parents": [p["i"] for p in ps], "calls": log["calls"]}
            if g:
                child = g[0]
            else:
                child = E.mutate(ps[0]["genome"], rng)
                o["op"], o["fallback"] = "mutate", True
            hist["events"].append(dict(log, kind=op, gen=gen, slot=idx, filled=0 if g else 1))
            now.add(E.key(child))
            out[idx] = {"genome": child, "deme": d, "origin": o}
        elif op != "design" and out[idx] is not None:
            now.add(E.key(out[idx]["genome"]))
    for d, idxs in design_slots.items():
        job = jobs[("design", d)]
        gs, log = _ask_until(ctx, job, first[("design", d)], len(idxs), gen, cfg["reask"], taken | now)
        hist["events"].append(dict(log, kind="design", gen=gen, deme=d, slots=idxs, filled=len(idxs) - len(gs)))
        for n, idx in enumerate(idxs):
            _, _, ps = plan[idx]
            o = {"op": "design", "planned": "design", "parents": [p["i"] for p in ps], "calls": log["calls"]}
            if n < len(gs):
                child = gs[n]
            else:                                         # A's operator: binary tournament on rank, then mutation
                pool = survivors[d] or ps
                a, b = rng.sample(range(len(pool)), 2) if len(pool) > 1 else (0, 0)
                child = E.mutate(pool[min(a, b)]["genome"], rng)
                o["op"], o["fallback"] = "mutate", True
            now.add(E.key(child))
            out[idx] = {"genome": child, "deme": d, "origin": o}
    return out


def _ask_until(ctx, job, first_text, n, gen, reask, taken) -> tuple:
    """Up to 1 + reask calls for n valid genomes whose designs are new to the line (and to each other)."""
    kind, prompt, _ = job
    got, log = [], {"calls": [], "invalid": [], "duplicates": [], "unparsed": 0, "attempts": 0}
    text = first_text
    problems: list = []                       # what was wrong with the previous reply (filled by each attempt)
    for attempt in range(reask + 1):
        if attempt:
            text = ctx.ask(kind, prompt + reask_text(got, problems, n - len(got), sorted(taken | {E.key(g) for g in got})),
                           gen, attempt)
        log["attempts"] += 1
        log["calls"].append(getattr(text, "call_id", None))
        problems = []
        items, why = parse_genomes(str(text))
        if items is None:
            log["unparsed"] += 1
            problems.append(why)
            items = []
        for j, obj in enumerate(items):
            if len(got) >= n:
                break
            g, errs = validate(obj)
            if g is None:
                log["invalid"].append(errs)
                problems.append(f"genome {j + 1}: " + "; ".join(errs))
                continue
            k = E.key(g)
            if k in taken or k in {E.key(x) for x in got}:
                log["duplicates"].append(k)
                problems.append(f"genome {j + 1}: design {k} has already been evaluated or proposed")
                continue
            got.append(g)
        if len(got) >= n:
            break
    return got, log


def run_D(ctx, hist: dict) -> dict:
    return run_colony(ctx, hist, D_CONFIG)


def run_E(ctx, hist: dict) -> dict:
    return run_colony(ctx, hist, E_CONFIG)


BASELINES = {"A": run_A, "B": run_B, "C": run_C, "D": run_D, "E": run_E}
BASELINE_LABEL = {"A": "truncation evolution", "B": "random search", "C": "TPE", "D": "LLM designer (ADAS-style)",
                  "E": "LLM island evolution (FunSearch-style)"}
LLM_METHODS = {"D", "E"}


def run_method(name: str, ctx, hist: dict) -> dict:
    if name in BASELINES:
        return BASELINES[name](ctx, hist)
    return run_colony(ctx, hist, VERSIONS[name])


def uses_llm(name: str) -> bool:
    if name in BASELINES:
        return name in LLM_METHODS
    ops = VERSIONS[name]["ops"]
    return any(ops.get(k, 0) > 0 for k in ("llm_child", "cultural", "design"))


# ----------------------------------------------------------------------------- synthetic world and scripted model
def synthetic_score(regime: str, key: str, seed: int) -> tuple:
    """A deterministic stand-in for an episode (tests and behaviour fingerprints): a design quality from the key plus
    seed noise; (score, efficiency, prompt tokens per call)."""
    q = (stable_seed("synthetic-quality", regime, key) % 1000) / 1000.0
    noise = ((stable_seed("synthetic-noise", regime, key, seed) % 1000) / 1000.0 - 0.5) * 0.2
    s = min(1.0, max(0.0, 0.5 + 0.4 * q + noise))
    return s, 0.6 * s, 800.0 + (stable_seed("synthetic-tok", key) % 1000)


class ScriptedModel:
    """A scripted operator model (no call): its reply is derived from the prompt's hash. Mostly valid new genomes;
    every seventh reply is malformed and every fifth genome has a wrong value, so re-asks and fills are exercised."""

    def __init__(self, tag: str = "scripted"):
        self.tag, self.prompts = tag, []

    def __call__(self, kind: str, prompt: str) -> str:
        self.prompts.append(hashlib.sha256(prompt.encode()).hexdigest())
        h = stable_seed(self.tag, prompt)
        if h % 7 == 0:
            return "I could not decide."
        import re
        m = re.search(r"exactly (\d+) genome", prompt[-1500:])
        n = int(m.group(1)) if m else 1
        rng = random.Random(h)
        gs = []
        for i in range(n):
            g = E.random_genome(rng, control="self" if rng.random() < 0.7 else None)
            if (h + i) % 5 == 0:
                g["mos_fade"] = 15
            gs.append(g)
        return "Reasoning.\n" + json.dumps({"genomes": gs})


def fingerprint_ctx(regime: str, line: int, model: ScriptedModel, method: str):
    """A context with the synthetic evaluator and the scripted model (phase 'fp')."""
    class Ctx:
        def __init__(self):
            self.diag_cache = {}
            self.regime, self.line, self.phase = regime, line, "fp"

        def seeds(self, gen):
            return train_seeds("fp", regime, line, gen)

        def initial(self):
            return initial("fp", regime, line)

        def rng(self, name):
            return method_rng("fp", name, regime, line)

        def evaluate(self, genomes, gen):
            out = []
            for g in genomes:
                v = [synthetic_score(regime, E.key(g), s) for s in self.seeds(gen)]
                out.append({"fitness": float(np.mean([x[0] for x in v])), "eff": float(np.mean([x[1] for x in v])),
                            "tok": float(np.mean([x[2] for x in v])), "scores": {}, "diag": {"rescued": v[0][0]}})
            return out

        def ask(self, kind, prompt, gen, attempt):
            return model(kind, prompt)

        def ask_many(self, jobs, gen, attempt=0):
            return {j: model(kind, prompt) for j, (kind, prompt) in jobs.items()}
    return Ctx()


def fingerprint(method: str, regimes=("R0", "R1", "R2", "T"), lines=(0, 1)) -> str:
    """Behaviour fingerprint of a method: SHA-256 of every line's evaluated genomes and origins and of the prompts it
    sends, with the synthetic evaluator and the scripted model."""
    rows = []
    for r in regimes:
        for ln in lines:
            model = ScriptedModel()
            ctx = fingerprint_ctx(r, ln, model, method)
            h = run_method(method, ctx, new_history(method, r, ln, "fp"))
            rows.append([r, ln, [[e["gen"], e["slot"], e["key"], e["origin"].get("op")] for e in h["evals"]],
                         h["winner"]["key"], model.prompts])
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
