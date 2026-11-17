"""Round 3 of the search-methods study: a fine-grained, heterogeneous team genome (castes) and a colony evolver that
combines the operator language model with selection and heredity mechanisms.

Protocol: registrations/evo_dev_protocol3.md (development, then a frozen method); confirmation pre-registration
registrations/prereg_evo_methods3.md (written after the freeze). Runner: scripts/nc_evo_methods3_run.py; analysis:
scripts/nc_evo_methods3.py; tests: tests/test_evo_methods3.py. Rounds 1 and 2 (rescueenv/evo_methods.py,
rescueenv/evo_methods2.py) are not changed; this module imports their genome code (rescueenv/evo_regimes.py).

GENOME v3. The genes of rescueenv/evo_regimes.py that choose who decides and the channel (control, levels, channel,
bee, thr_local, thr_areas, thr_adaptive, wolf_roles) plus, for the Mosaic channel, a list of 1-3 castes. A caste has a
share of the team in eighths (the shares sum to 8) and its own channel genes: coverage, status, verify, majority,
pairing (as the round-1 genes), hops (how far records travel each tick: 1, 2, 3 or 5 drone-to-drone hops, or "all":
every drone connected by radio, through drones and the base radio, as the roost), fade (0-30 ticks; 0 = never),
status_ticks (2-20: how long another drone's status is shown), crowd (0-10: a site is not offered once that many other
drones head or work there; 0 = no limit), radius (0 or 5-35: sites reported by other drones farther than this are not
offered; 0 = no limit), call_range (0 or 3-35: calls for a second drone from sites farther than this are not shown;
0 = no limit) and note (a role text of at most 40 words added to the caste's instructions). The 161 designs of rounds
1-2 are the subspace with one caste, hops 1 or "all", fade 0, 10 or 20, status_ticks 10 and no crowd, radius, call
range or note; such genomes are built with exactly the round-2 code path (old_genome; tests/test_evo_methods3.py).
A caste may also carry "_sigma", the step size of the self-adaptive point mutation (not expressed).

METHODS (the same budget of 96 episodes per line: an evaluation of a genome on one training world is one episode,
whether or not the episode was already stored; every line k of every method starts from the same stratified
population and draws its worlds from the same per-line sequence):
  A  truncation evolution: 8 genomes per generation, 6 generations, 2 worlds per generation; the best half survives
     (re-evaluated), the rest are mutants (mutate3) of tournament-picked survivors; winner: best of the last generation
  D  LLM designer (ADAS-style meta-agent search; round 1's D on genome v3): each generation the best 4 survive and
     the designer proposes 4 new genomes from the archive of every evaluation; winner: best of the last generation
  E  LLM island evolution (FunSearch / AlphaEvolve style; round 1's E on genome v3): two islands of 4; each child is
     written from 1-2 parents sampled from its island's archive (softmax, temperature 0.05); the weaker island is
     reseeded from the best of the other after generation 2; winner: best evaluation
  G  GEPA-style reflective evolution (Agrawal et al. 2025): candidates are scored on 3 Pareto worlds; a parent is
     drawn from the Pareto front (candidates best on at least one Pareto world, with probability proportional to the
     number of worlds they lead); it runs on a minibatch of 2 fresh worlds; the operator model reads the per-world
     outcomes and per-caste traces and writes one improved genome, which runs on the same minibatch and joins the
     candidates (evaluated on the Pareto worlds) only if it beats its parent there; winner: best mean on the Pareto
     worlds
  colony  the colony evolver (ours; versions in VERSIONS3): run_colony3 with superfecundity and staged selection,
     common-garden comparison, two-scale heredity, caste recombination, per-caste credit and a final re-evaluation.
This module holds no I/O: a line receives a context (ctx) that runs episodes, asks the operator model and hands out
random streams (scripts/nc_evo_methods3_run.py; tests use a synthetic context and a scripted model).
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
import random
import re
from dataclasses import dataclass

import numpy as np

from natureswarm.natureenv.common import stable_seed

from . import evo_methods as M
from . import evo_regimes as E
from .mission import RescueConfig, RescueMission
from .orgs import RescueOrg
from .roost import RoostRescue, RescueSpec
from .world import cheb, eucl

# ----------------------------------------------------------------------------- regimes
REGIMES3 = {
    "K1": RescueConfig("k3-crowded-hard-16", "hard", n_drones=16, clusters=(6, 6, 6, 6), singles=8, trapped_share=0.5,
                       fire_ignitions=2, fire_p=0.07, late_group=6, late_tick=25),
    "K2": RescueConfig("k3-failures-8", "robust", world="rescue-clustered", n_drones=8, base_down=(15, 45), comms=3.0,
                       faulty=1, phantoms=4, trapped_share=0.4),
    "K3": RescueConfig("k3-sparse-fire-8", "hard", n_drones=8, clusters=(3, 3), singles=12, fire_ignitions=2,
                       fire_p=0.06, comms=6.0, base_down=(20, 50)),
    "Z": RescueConfig("k3-late-faulty-16", "robust", n_drones=16, clusters=(5, 5, 5), singles=6, late_group=8,
                      late_tick=20, trapped_share=0.35, comms=6.0, faulty=2, phantoms=5),
}
# harder variants, used in place of a regime if the pilot finds no headroom there (protocol section 3)
FALLBACK3 = {
    "K1": dataclasses.replace(REGIMES3["K1"], name="k3-crowded-harder-16", fire_p=0.09, trapped_share=0.6),
    "K2": dataclasses.replace(REGIMES3["K2"], name="k3-failures-harder-8", comms=2.0, faulty=2, phantoms=6),
    "K3": dataclasses.replace(REGIMES3["K3"], name="k3-sparse-fire-harder-8", comms=4.0, fire_p=0.08),
}
ACTIVE = dict(REGIMES3)         # the runner replaces an entry by its fallback when the protocol's pilot rule says so
DEV_REGIMES3 = ["K1", "K2", "K3"]
TRANSFER3 = "Z"
ALL_REGIMES3 = DEV_REGIMES3 + [TRANSFER3]
RLABEL3 = {"K1": "K1 crowded hard world (16 drones; half trapped, two fast fires, late group)",
           "K2": "K2 failures (8 drones; base silent, 3-cell radios, a faulty drone, phantoms)",
           "K3": "K3 sparse victims and fire (8 drones; 6-cell radios, base silent)",
           "Z": "Z late victims and faulty drones (16 drones; transfer)"}
REGIME_TEXT3 = {
    "K1": "This world: 16 drones and one base station in the middle of a 35-by-35-cell area; 38 victims (four clusters "
          "of six, eight single sites, and a group of six that appears unannounced at tick 25); half of the victims "
          "are trapped under rubble and need two drones at once; two fires start and spread fast.",
    "K2": "This world: 8 drones and one base station in the middle of a 35-by-35-cell area, with failures: radios "
          "reach only 3 cells (drones relay for each other hop by hop); the base station fails from tick 15 to tick "
          "44 (it relays, stores and posts nothing; drones can still recharge there); and one drone has a faulty "
          "sensor that reports trapped victims at 4 phantom sites where there is nobody. 40% of the victims are "
          "trapped.",
    "K3": "This world: 8 drones and one base station in the middle of a 35-by-35-cell area; few clusters and many "
          "single victims spread over the area (two clusters of three, twelve single sites); two fires spread; radios "
          "reach 6 cells; the base station fails from tick 20 to tick 49.",
    "Z": "This world: 16 drones and one base station in the middle of a 35-by-35-cell area; three clusters of five "
         "and six single sites, and a group of eight victims that appears unannounced at tick 20; radios reach 6 "
         "cells; two drones have faulty sensors that report trapped victims at 5 phantom sites.",
}
FALLBACK_TEXT3 = {
    "K1": REGIME_TEXT3["K1"].replace("two fires start and spread fast", "two fires start and spread very fast")
                            .replace("half of the victims are trapped", "60% of the victims are trapped"),
    "K2": REGIME_TEXT3["K2"].replace("radios reach only 3 cells", "radios reach only 2 cells")
                            .replace("one drone has a faulty sensor that reports trapped victims at 4 phantom sites",
                                     "two drones have faulty sensors that report trapped victims at 6 phantom sites"),
    "K3": REGIME_TEXT3["K3"].replace("two fires spread; radios reach 6 cells", "two fires spread fast; radios reach 4 cells"),
}
TRAIN_RANGE3 = {"dev3": (70000, 80000), "conf3": (80000, 90000), "fp3": (90000, 100000), "pilot3": (100000, 110000)}
DEV_EVAL_SEEDS3 = {r: list(range(500, 510)) for r in DEV_REGIMES3}
HELDOUT_SEEDS3 = {r: list(range(200, 212)) for r in ALL_REGIMES3}
PILOT_SEEDS3 = list(range(600, 610))
BUDGET3 = 96                    # episodes per line (genome x training world)


def regime_config(regime: str):
    return ACTIVE[regime]


def pool_seed(phase: str, regime: str, line: int, j: int) -> int:
    """Training world j of a line (shared by the methods; disjoint ranges per phase)."""
    lo, hi = TRAIN_RANGE3[phase]
    return lo + stable_seed("evo3-seed", phase, regime, line, j) % (hi - lo)


def method_rng(phase: str, method: str, regime: str, line: int) -> random.Random:
    return random.Random(stable_seed("evo3-method", phase, method, regime, line))


# ----------------------------------------------------------------------------- genome v3
BASE_GENES = ["control", "levels", "channel", "bee", "thr_local", "thr_areas", "thr_adaptive", "wolf_roles"]
CASTE_BOOLS = ["coverage", "status", "verify", "majority", "pairing"]
HOPS = [1, 2, 3, 5, "all"]
CASTE_DEFAULT = {"share": 8, "coverage": True, "status": True, "verify": True, "majority": False, "pairing": True,
                 "hops": "all", "fade": 0, "status_ticks": 10, "crowd": 0, "radius": 0, "call_range": 0, "note": ""}
CASTE_GENES = list(CASTE_DEFAULT)
NOTE_WORDS = 40
MAX_CASTES = 3


def _int(v, lo, hi, zero_ok=False, lo_nonzero=None):
    v = int(round(float(v)))
    if zero_ok and v <= 0:
        return 0
    if lo_nonzero is not None:
        return min(hi, max(lo_nonzero, v))
    return min(hi, max(lo, v))


def norm_caste(c: dict) -> dict:
    """A caste with every gene (defaults for missing ones), values clipped to their ranges, the note cut to 40 words."""
    out = dict(CASTE_DEFAULT)
    for k in CASTE_GENES:
        if k in c and c[k] is not None:
            out[k] = c[k]
    for k in CASTE_BOOLS:
        out[k] = bool(out[k])
    h = out["hops"]
    out["hops"] = "all" if str(h).lower() in ("all", "network", "unlimited", "inf") else min(HOPS[:-1], key=lambda x: abs(x - int(h)))
    out["share"] = _int(out["share"], 1, 8)
    out["fade"] = _int(out["fade"], 0, 30)
    out["status_ticks"] = _int(out["status_ticks"], 2, 20)
    out["crowd"] = _int(out["crowd"], 0, 10)
    out["radius"] = _int(out["radius"], 0, 35, zero_ok=True, lo_nonzero=5)
    out["call_range"] = _int(out["call_range"], 0, 35, zero_ok=True, lo_nonzero=3)
    words = str(out["note"] or "").replace("\n", " ").split()
    out["note"] = " ".join(words[:NOTE_WORDS])
    if "_sigma" in c:
        out["_sigma"] = float(min(3.0, max(0.2, float(c["_sigma"]))))
    return out


def expressed_caste(c: dict) -> dict:
    """The genes of a caste that change behaviour (majority acts only with verify; crowd and status_ticks only with
    status; call_range only with pairing)."""
    x = {k: c[k] for k in CASTE_GENES if k != "share"}
    x["majority"] = bool(c["verify"] and c["majority"])
    if not c["status"]:
        x["crowd"], x["status_ticks"] = 0, 10
    if not c["pairing"]:
        x["call_range"] = 0
    return x


def _shares(castes: list) -> list:
    """Shares in eighths summing to 8 (largest remainder; at least 1 each)."""
    s = [max(1, int(c["share"])) for c in castes]
    tot = sum(s)
    if tot == 8:
        return s
    raw = [x * 8.0 / tot for x in s]
    out = [max(1, int(math.floor(r))) for r in raw]
    while sum(out) > 8:
        i = max(range(len(out)), key=lambda i: (out[i] - raw[i], out[i]))
        out[i] -= 1
    while sum(out) < 8:
        i = max(range(len(out)), key=lambda i: (raw[i] - out[i], -i))
        out[i] += 1
    return out


def canonical(g: dict) -> dict:
    """A complete v3 genome: the base genes and 1-3 normalized castes (identical expressed castes merged, castes in a
    fixed order, shares summing to 8)."""
    base = dict(E._named_genomes()["mosaic"])
    out = {k: g.get(k, base[k]) for k in BASE_GENES}
    out["levels"] = 2 if int(out["levels"]) == 2 else 1
    for k in ("thr_local", "thr_areas", "thr_adaptive", "wolf_roles"):
        out[k] = bool(out[k])
    castes = [norm_caste(c) for c in (g.get("castes") or [{}])][:MAX_CASTES] or [dict(CASTE_DEFAULT)]
    for c, s in zip(castes, _shares(castes)):
        c["share"] = s
    merged = {}
    for c in castes:
        k = json.dumps(expressed_caste(c), sort_keys=True)
        if k in merged:
            merged[k]["share"] += c["share"]
        else:
            merged[k] = dict(c)
    out["castes"] = [merged[k] for k in sorted(merged)]
    return out


def from_old(old: dict) -> dict:
    """The v3 genome of a round-1/2 genome (its Mosaic genes become one caste)."""
    c = dict(CASTE_DEFAULT, coverage=old["mos_coverage"], status=old["mos_status"], verify=old["mos_verify"],
             majority=old["mos_majority"], pairing=old["mos_pairing"],
             hops=1 if old["mos_relay"] == "contact" else "all", fade=old["mos_fade"])
    return canonical(dict({k: old[k] for k in BASE_GENES}, castes=[c]))


def family(g: dict) -> str:
    if g["control"] == "central":
        return "coordinator" if int(g["levels"]) == 1 else "two-level"
    return {"none": "solitary"}.get(g["channel"], g["channel"])


def in_old_space(g: dict) -> bool:
    if family(g) != "mosaic":
        return True
    if len(g["castes"]) != 1:
        return False
    x = expressed_caste(g["castes"][0])
    return (x["hops"] in (1, "all") and x["fade"] in (0, 10, 20) and x["status_ticks"] == 10 and x["crowd"] == 0
            and x["radius"] == 0 and x["call_range"] == 0 and not x["note"])


def old_genome(g: dict) -> dict:
    """The round-1/2 genome with the same behaviour (only for genomes in the old subspace; Mosaic genes from the
    single caste)."""
    c = g["castes"][0]
    out = {k: g[k] for k in BASE_GENES}
    out.update(mos_coverage=c["coverage"], mos_status=c["status"], mos_verify=c["verify"], mos_majority=c["majority"],
               mos_pairing=c["pairing"], mos_relay="contact" if c["hops"] == 1 else "network",
               mos_fade=c["fade"] if c["fade"] in (0, 10, 20) else 0)
    return out


def expressed(g: dict) -> dict:
    if family(g) != "mosaic":
        return E.relevant(old_genome(g))
    return {"control": "self", "channel": "mosaic",
            "castes": [dict(expressed_caste(c), share=c["share"]) for c in g["castes"]]}


def key3(g: dict) -> str:
    """Short name of the expressed design: the round-1/2 key in the old subspace, else m3-<hash>."""
    if in_old_space(g):
        return E.key(old_genome(g))
    return "m3-" + hashlib.sha256(json.dumps(expressed(g), sort_keys=True).encode()).hexdigest()[:10]


def n_castes(g: dict) -> int:
    return len(g["castes"]) if family(g) == "mosaic" else 1


def _caste_text(c: dict, full_note: bool = True) -> str:
    x = expressed_caste(c)
    on = [k for k in CASTE_BOOLS if x[k]]
    parts = [f"{c['share']}/8", "+".join(on) or "no-sharing-genes", f"hops={x['hops']}", f"fade={x['fade']}"]
    if x["status"]:
        parts += [f"status_ticks={x['status_ticks']}", f"crowd={x['crowd']}"]
    parts.append(f"radius={x['radius']}")
    if x["pairing"]:
        parts.append(f"call_range={x['call_range']}")
    if x["note"]:
        note = x["note"] if full_note else " ".join(x["note"].split()[:12]) + ("..." if len(x["note"].split()) > 12 else "")
        parts.append(f'note="{note}"')
    return " ".join(parts)


def compact3(g: dict) -> str:
    """The expressed design in one line (archive tables)."""
    f = family(g)
    if f != "mosaic":
        return f"{E.label(old_genome(g))} [{E.key(old_genome(g))}]"
    return "mosaic[" + " | ".join(_caste_text(c, full_note=False) for c in g["castes"]) + "]"


def full3(g: dict) -> str:
    """Every gene as JSON (the format the operator model writes)."""
    out = {k: g[k] for k in BASE_GENES}
    out["castes"] = [{k: c[k] for k in CASTE_GENES} for c in g["castes"]]
    return json.dumps(out)


def random_caste(rng: random.Random, share: int = 8) -> dict:
    return norm_caste({"share": share, **{k: rng.random() < 0.5 for k in CASTE_BOOLS}, "hops": rng.choice(HOPS),
                       "fade": rng.choice([0, 0, 5, 10, 15, 20, 30]), "status_ticks": rng.choice([5, 10, 15]),
                       "crowd": rng.choice([0, 0, 1, 2, 3]), "radius": rng.choice([0, 0, 10, 20]),
                       "call_range": rng.choice([0, 0, 10, 20]), "note": ""})


def random3(rng: random.Random, channel: str = None, castes: int = 1) -> dict:
    old = E.random_genome(rng, control="self" if channel else None, channel=channel)
    g = from_old(old)
    if family(g) == "mosaic" and castes > 1:
        sh = [4, 4] if castes == 2 else [3, 3, 2]
        g = canonical(dict(g, castes=[random_caste(rng, s) for s in sh[:castes]]))
    return g


def start3(phase: str, regime: str, line: int, size: int = 8) -> list:
    """Stratified start of a line (shared by the methods): the coordinator and the two-level coordinator, one genome
    per self channel (solitary, bee, threshold, wolf, Mosaic with one caste), and a Mosaic genome with two castes;
    every other gene drawn at random."""
    rng = random.Random(stable_seed("evo3-start", phase, regime, line))
    pop = [from_old(E.random_genome(rng, control="central", levels=1)),
           from_old(E.random_genome(rng, control="central", levels=2))]
    pop += [from_old(E.random_genome(rng, control="self", channel=c)) for c in E.CHANNELS]
    pop.append(random3(rng, channel="mosaic", castes=2))
    rng.shuffle(pop)
    return pop[:size]


def _step(v, delta, lo, hi, zero_ok=False, lo_nonzero=None):
    return _int(v + delta, lo, hi, zero_ok=zero_ok, lo_nonzero=lo_nonzero)


def mutate3(g: dict, rng: random.Random) -> dict:
    """A's operator on genome v3: the round-1 operator on the base genes (E.mutate), and per caste: booleans flip
    with probability 0.2, hops moves one level with 0.3, fade moves by up to 10 with 0.3, status_ticks by up to 5
    with 0.2, crowd by 1-2 with 0.2, radius by up to 10 (or switches on/off) with 0.2, call_range likewise with 0.15;
    with probability 0.3 one eighth moves between two castes; a caste is split in two (the copy mutated) with 0.1
    (at most 3) or two castes merge with 0.1. Notes are inherited unchanged."""
    old = E.mutate(dict(old_genome(g), mos_relay="network", mos_fade=0), rng)
    out = {k: old[k] for k in BASE_GENES}
    castes = [dict(c) for c in g["castes"]]
    if family(dict(out, castes=castes)) != "mosaic":
        return canonical(dict(out, castes=castes))
    for c in castes:
        for k in CASTE_BOOLS:
            if rng.random() < 0.2:
                c[k] = not c[k]
        if rng.random() < 0.3:
            i = HOPS.index(c["hops"]) + rng.choice((-1, 1))
            c["hops"] = HOPS[min(len(HOPS) - 1, max(0, i))]
        if rng.random() < 0.3:
            c["fade"] = _step(c["fade"], rng.choice((-10, -5, 5, 10)), 0, 30)
        if rng.random() < 0.2:
            c["status_ticks"] = _step(c["status_ticks"], rng.choice((-5, -2, 2, 5)), 2, 20)
        if rng.random() < 0.2:
            c["crowd"] = _step(c["crowd"], rng.choice((-2, -1, 1, 2)), 0, 10)
        if rng.random() < 0.2:
            c["radius"] = 0 if (c["radius"] and rng.random() < 0.3) else _step(c["radius"] or 20, rng.choice((-10, -5, 5, 10)), 0, 35, lo_nonzero=5)
        if rng.random() < 0.15:
            c["call_range"] = 0 if (c["call_range"] and rng.random() < 0.3) else _step(c["call_range"] or 15, rng.choice((-10, -5, 5, 10)), 0, 35, lo_nonzero=3)
    if len(castes) > 1 and rng.random() < 0.3:
        a, b = rng.sample(range(len(castes)), 2)
        if castes[a]["share"] > 1:
            castes[a]["share"] -= 1
            castes[b]["share"] += 1
    if len(castes) < MAX_CASTES and rng.random() < 0.1:
        i = max(range(len(castes)), key=lambda i: castes[i]["share"])
        if castes[i]["share"] >= 2:
            new = mutate3(canonical(dict(out, castes=[dict(castes[i], share=8)])), rng)["castes"][0]
            half = castes[i]["share"] // 2
            castes[i]["share"] -= half
            castes.append(dict(new, share=half, note=castes[i]["note"]))
    elif len(castes) > 1 and rng.random() < 0.1:
        a, b = rng.sample(range(len(castes)), 2)
        castes[a]["share"] += castes[b]["share"]
        castes.pop(b)
    return canonical(dict(out, castes=castes))


def point3(g: dict, rng: random.Random) -> dict:
    """Two-scale heredity, the small scale: point mutations of the numeric genes of the Mosaic castes with
    self-adaptive step sizes (each caste carries _sigma; sigma' = sigma exp(0.5 N(0,1)) in [0.2, 3]; each numeric gene
    changes with probability 0.5 by a rounded normal step scaled by sigma: fade 4, status_ticks 3, crowd 1.5, radius
    5, call_range 5; hops moves one level with probability 0.3 sigma; one eighth moves between castes with 0.2).
    Other families fall back to mutate3."""
    if family(g) != "mosaic":
        return mutate3(g, rng)
    castes = [dict(c) for c in g["castes"]]
    for c in castes:
        s = float(min(3.0, max(0.2, c.get("_sigma", 1.0) * math.exp(0.5 * rng.gauss(0, 1)))))
        c["_sigma"] = s
        if rng.random() < 0.5:
            c["fade"] = _step(c["fade"], round(rng.gauss(0, 4 * s)), 0, 30)
        if rng.random() < 0.5 and c["status"]:
            c["status_ticks"] = _step(c["status_ticks"], round(rng.gauss(0, 3 * s)), 2, 20)
        if rng.random() < 0.5 and c["status"]:
            c["crowd"] = _step(c["crowd"], round(rng.gauss(0, 1.5 * s)), 0, 10)
        if rng.random() < 0.5:
            r = c["radius"] or 25
            nr = r + round(rng.gauss(0, 5 * s))
            c["radius"] = 0 if nr > 35 else _int(nr, 0, 35, lo_nonzero=5)
        if rng.random() < 0.5 and c["pairing"]:
            r = c["call_range"] or 25
            nr = r + round(rng.gauss(0, 5 * s))
            c["call_range"] = 0 if nr > 35 else _int(nr, 0, 35, lo_nonzero=3)
        if rng.random() < 0.3 * s:
            i = HOPS.index(c["hops"]) + rng.choice((-1, 1))
            c["hops"] = HOPS[min(len(HOPS) - 1, max(0, i))]
    if len(castes) > 1 and rng.random() < 0.2:
        a, b = rng.sample(range(len(castes)), 2)
        if castes[a]["share"] > 1:
            castes[a]["share"] -= 1
            castes[b]["share"] += 1
    child = canonical(dict({k: g[k] for k in BASE_GENES}, castes=castes))
    return child if key3(child) != key3(g) else mutate3(g, rng)


def recombine3(a: dict, b: dict, rng: random.Random) -> dict:
    """Caste-level recombination of two Mosaic genomes: the child takes the castes of a, with one of them replaced by
    a caste of b (or, when a has fewer than 3 castes, b's caste added) and shares rebalanced to 8. Non-Mosaic pairs:
    the round-1 module crossover on the base genes."""
    if family(a) != "mosaic" or family(b) != "mosaic":
        oa, ob = old_genome(a), old_genome(b)
        child, _ = M.recombine(oa, ob, rng)
        return from_old(child)
    ca, cb = [dict(c) for c in a["castes"]], [dict(c) for c in b["castes"]]
    donor = dict(rng.choice(cb))
    if len(ca) < MAX_CASTES and rng.random() < 0.5:
        i = max(range(len(ca)), key=lambda i: ca[i]["share"])
        give = max(1, min(ca[i]["share"] - 1, donor["share"])) if ca[i]["share"] > 1 else 0
        if give:
            ca[i]["share"] -= give
            ca.append(dict(donor, share=give))
        else:
            ca[rng.randrange(len(ca))] = donor
    else:
        j = rng.randrange(len(ca))
        ca[j] = dict(donor, share=ca[j]["share"])
    return canonical(dict({k: a[k] for k in BASE_GENES}, castes=ca))


# ----------------------------------------------------------------------------- the caste mission
@dataclass(frozen=True)
class CasteSpec(RescueSpec):
    hops: object = "all"
    fade: int = 0
    crowd: int = 0
    radius: int = 0
    call_range: int = 0
    note: str = ""


def caste_spec(c: dict) -> CasteSpec:
    x = expressed_caste(c)
    return CasteSpec(coverage=x["coverage"], status=x["status"], verify=x["verify"], pairing=x["pairing"],
                     majority=x["majority"], status_ticks=x["status_ticks"], hops=x["hops"], fade=x["fade"],
                     crowd=x["crowd"], radius=x["radius"], call_range=x["call_range"], note=x["note"])


def assign_castes(n: int, shares: list) -> list:
    """Caste of each drone id: position i of the team takes slot floor(8 i / n); slots go to the castes in order of
    their shares."""
    slots = []
    for ci, s in enumerate(shares):
        slots += [ci] * s
    return [slots[min(7, (8 * i) // n)] for i in range(n)]


def hops_text(h: int) -> str:
    return (f"Each tick, drones pass their records to the drones within radio range of them and on through other "
            f"drones, up to {h} hops, but not through the base station, so news travels up to {h} hops per tick and "
            f"does not depend on the base station.")


class CasteRescue(RoostRescue):
    """The Mosaic (roost) with castes: every drone follows its caste's channel genes and role note; records travel by
    each receiving drone's hop limit. With one caste and old gene values it behaves as the round-2 Mosaic classes
    (tests/test_evo_methods3.py)."""

    def __init__(self, cfg, org, engine, seed, castes: list):
        self.cspecs = [caste_spec(c) for c in castes]
        self.caste_of = assign_castes(cfg.n_drones, [c["share"] for c in castes])
        super().__init__(cfg, org, engine, seed, self.cspecs[0])
        self.counts["mosaic_faded"] = 0
        self.counts["caste_filtered"] = 0

    def spec_of(self, d):
        return self.cspecs[self.caste_of[d.aid]]

    @contextlib.contextmanager
    def _as(self, d):
        keep = self.spec
        self.spec = self.spec_of(d)
        try:
            yield self.spec
        finally:
            self.spec = keep

    def system(self, d) -> str:
        with self._as(d) as sp:
            s = RoostRescue.system(self, d)
            if sp.hops != "all":
                if E.NETWORK_TEXT not in s:
                    raise AssertionError("roost text not found")
                s = s.replace(E.NETWORK_TEXT, E.CONTACT_TEXT if sp.hops == 1 else hops_text(sp.hops))
            if sp.fade:
                s += E.fade_text(sp.fade)
            if sp.crowd:
                s += (f" A site is not offered to you once {sp.crowd} or more other drones head there or work there "
                      "(from the statuses in your record).")
            if sp.radius:
                s += f" Sites reported by other drones more than {sp.radius} cells from you are not offered to you."
            if sp.call_range and sp.pairing:
                s += f" Calls for a second drone from sites more than {sp.call_range} cells from you are not shown to you."
            if len(self.cspecs) > 1:
                n = sum(1 for c in self.caste_of if c == self.caste_of[d.aid])
                s += (f" The team has {len(self.cspecs)} castes of drones with different instructions; you are one of "
                      f"the {n} drones of caste {self.caste_of[d.aid] + 1}.")
            if sp.note:
                s += f" Your role: {sp.note}"
        return s

    def channels(self, t: int):
        RescueMission.channels(self, t)
        alive = [d for d in self.drones if d.alive]
        for d in alive:
            sp = self.spec_of(d)
            for sid, k in d.known.items():
                if k.src == "self":
                    cur = self.store[d.aid].setdefault(sid, {}).get(d.aid)
                    if cur is None or k.tick >= cur[2]:
                        self.store[d.aid][sid][d.aid] = (k.normal, k.trapped, k.tick)
            task_sid = d.task.get("sid") if d.task and d.task["kind"] in ("site", "stage") else None
            self.heard[d.aid][d.aid] = (t, self.status(d), task_sid, self.calling(d) if sp.pairing else False)
        snap = {d.aid: (self.store[d.aid], self.heard[d.aid], d.seen.copy()) for d in alive}
        r = self.cfg.comms
        nbr = {d.aid: [o for o in alive if o is not d and eucl(d.pos, o.pos) <= r] for d in alive}
        for d in alive:
            sp = self.spec_of(d)
            if sp.hops == "all":
                src = [o for o in alive if self.comp.get(o.aid) == self.comp.get(d.aid)]
                if len(src) < 2:
                    continue
                st, hd = {}, {}
            else:
                seen, frontier = {d.aid}, [d]
                for _ in range(int(sp.hops)):
                    nxt = []
                    for x in frontier:
                        for o in nbr[x.aid]:
                            if o.aid not in seen:
                                seen.add(o.aid)
                                nxt.append(o)
                    frontier = nxt
                src = [o for o in alive if o.aid in seen and o is not d]
                if not src:
                    continue
                st = {sid: dict(obs) for sid, obs in snap[d.aid][0].items()}
                hd = dict(snap[d.aid][1])
            self.counts["roost_merges"] += 1
            for o in src:
                for sid, obs in snap[o.aid][0].items():
                    m = st.setdefault(sid, {})
                    for oa, v in obs.items():
                        if oa not in m or v[2] > m[oa][2]:
                            m[oa] = v
                for oa, v in snap[o.aid][1].items():
                    if oa not in hd or v[0] > hd[oa][0]:
                        hd[oa] = v
                if sp.coverage:
                    np.maximum(d.seen, snap[o.aid][2], out=d.seen)
            self.store[d.aid] = st
            self.heard[d.aid] = hd

    def options(self, d, t: int):
        with self._as(d) as sp:
            keep = self.heard[d.aid]
            if sp.call_range and sp.pairing:
                h = {}
                for oa, v in keep.items():
                    far = v[3] and v[2] is not None and cheb(d.pos, self.sites[v[2]].pos) > sp.call_range
                    h[oa] = (v[0], v[1], v[2], False) if far else v
                self.heard[d.aid] = h
            try:
                opts, text = RoostRescue.options(self, d, t)
            finally:
                self.heard[d.aid] = keep
            out = []
            for o in opts:
                if o[0] == "site":
                    sid, pos, src = o[1]
                    if sp.fade and src == "roost":
                        new, _, _ = self.site_state(d, sid)
                        if new is not None and t - new[2] > sp.fade:
                            self.counts["mosaic_faded"] += 1
                            continue
                    if sp.radius and src == "roost" and cheb(d.pos, pos) > sp.radius:
                        self.counts["caste_filtered"] += 1
                        continue
                    if sp.crowd and sp.status and self.heading(d, sid, t) >= sp.crowd:
                        self.counts["caste_filtered"] += 1
                        continue
                out.append(o)
        return out, text


def make3(regime: str, g: dict, engine, seed: int):
    """The mission of a regime run by a v3 genome. Genomes in the old subspace are built exactly as round 2 builds
    a standard-world design (rescueenv/evo_methods2.py make, standard branch); other Mosaic genomes run CasteRescue."""
    from . import realtime as _realtime
    from .fixes import FixRescue
    cfg = regime_config(regime)
    if in_old_space(g):
        f, org, spec = E.org_and_spec(old_genome(g))
        plain = not (isinstance(spec, E.MosaicSpec) and (spec.relay != "network" or spec.fade))
        if f == "two-level":
            return _realtime.RealRescue(cfg, org, engine, seed)
        if f == "threshold":
            return FixRescue(cfg, org, engine, seed, spec)
        if f == "mosaic":
            return RoostRescue(cfg, org, engine, seed, E._plain(spec)) if plain else E.MosaicRescue(cfg, org, engine, seed, spec)
        return RescueMission(cfg, org, engine, seed)
    return CasteRescue(cfg, RescueOrg(key3(g), "roost"), engine, seed, g["castes"])


WASTED = ("empty", "cleared", "crowded")
ALONE = ("alone", "stage")


def caste_stats(mission, g: dict) -> list:
    """Per caste: drones, victims rescued, drones lost, decisions, tasks begun by kind, decisions after a wasted trip
    (the site was empty, cleared or crowded) and after waiting alone at a trapped victim."""
    of = getattr(mission, "caste_of", None) or [0] * len(mission.drones)
    k = max(of) + 1
    rows = [{"drones": 0, "rescued": 0, "lost": 0, "decisions": 0, "search": 0, "site": 0, "relay": 0, "return": 0,
             "wait": 0, "wasted": 0, "alone": 0} for _ in range(k)]
    for d in mission.drones:
        r = rows[of[d.aid]]
        r["drones"] += 1
        r["rescued"] += d.rescued
        r["lost"] += int(not d.alive)
        r["decisions"] += d.decisions
        for kind in ("search", "site", "relay", "return", "wait"):
            r[kind] += d.tasks_done.get(kind, 0)
    for c in mission.choices:
        r = rows[of[c[1]]] if c[1] < len(of) else None
        if r is not None:
            r["wasted"] += int(c[2] in WASTED)
            r["alone"] += int(c[2] in ALONE)
    return rows


def diag3(recs: list) -> dict:
    """Means over a genome's episodes: the round-1 diagnostics (M.diagnostics) and, per caste, rescues per drone,
    wasted trips and waits alone per drone, the share of drones lost and the shares of decisions by task."""
    out = M.diagnostics(recs)
    per = [r["result"].get("castes") for r in recs if r["result"].get("castes")]
    if per:
        k = min(len(p) for p in per)
        cs = []
        for i in range(k):
            rows = [p[i] for p in per]
            n = max(1, rows[0]["drones"])
            dec = [max(1, x["search"] + x["site"] + x["relay"] + x["return"] + x["wait"]) for x in rows]
            cs.append({"drones": rows[0]["drones"],
                       "rescued_per_drone": float(np.mean([x["rescued"] for x in rows])) / n,
                       "wasted_per_drone": float(np.mean([x["wasted"] for x in rows])) / n,
                       "alone_per_drone": float(np.mean([x["alone"] for x in rows])) / n,
                       "lost_share": float(np.mean([x["lost"] for x in rows])) / n,
                       **{f"t_{kd}": float(np.mean([x[kd] / dd for x, dd in zip(rows, dec)]))
                          for kd in ("search", "site", "relay", "return", "wait")}})
        out["castes"] = cs
    return out


# ----------------------------------------------------------------------------- prompts
MISSION_TEXT3 = ("THE TASK\nA team of search-and-rescue drones works after an earthquake for 60 ticks. Drones fly up to "
                 "3 cells per tick and spot victims within 2 cells. Most victims are rescued when one drone hovers over "
                 "them for two ticks; victims trapped under rubble need two drones there at the same time. Fires kill "
                 "the victims they reach and destroy drones caught in them, and flying next to the flames risks heat "
                 "damage. Batteries last 30 ticks of flight; drones recharge at the base, and their autopilot flies "
                 "them home when the battery runs low. Drones relay radio messages for each other.")

GENOME_TEXT3 = """TEAM DESIGN SPACE
A team design (a genome) is a JSON object. Every agent of a team (each drone, or each coordinator) is the same language model, Gemini 2.5 Flash-Lite, at temperature 0.7 with replies of at most 700 tokens. A design fixes who decides, what information each agent receives and the instruction that describes it.

Who decides and the channel (genes as in earlier rounds):
- control: "central" or "self". "central": coordinators at the base station read the drones' reports and assign each idle drone one option (search an area, go to a victim site, hold position as a radio relay, return to recharge). "self": each drone chooses its next option itself, with the channel set by `channel`.
- levels: 1 or 2 (central only). 1: one coordinator. 2: group coordinators and a top coordinator that asks each group to give priority to one site.
- channel: "none", "bee", "threshold", "wolf" or "mosaic" (self only). "none": solitary drones. "bee": drones at the base advertise sites they found (variants: gene bee). "threshold": the base posts how strongly each task needs more drones and each drone has personal response thresholds (genes thr_local, thr_areas, thr_adaptive). "wolf": fixed pairs that share positions and finds (gene wolf_roles). "mosaic": each drone carries its own record of the team's reports and passes it on by radio; there is no coordinator; the team is made of castes (gene castes).
- bee: "standard", "noquorum", "nostop" or "verify" (bee only). thr_local, thr_areas, thr_adaptive: true/false (threshold only). wolf_roles: true/false (wolf only).

castes (mosaic only): a list of 1 to 3 castes. Each caste is a part of the team with its own genes; drones of different castes follow different rules and instructions, but all pass records to each other. Genes of a caste:
- share: 1-8, the caste's part of the team in eighths (the shares of all castes sum to 8; with 16 drones one eighth is 2 drones).
- coverage (true/false): records carry the cells each drone has searched, so the caste's drones sweep cells no team-mate has seen.
- status (true/false): records carry what each drone is doing, so the caste's drones see how many others head to a site.
- verify (true/false): a site report carries its evidence (how many drones saw victims there, how many found it empty); a site reported by others is offered only while its newest report shows victims.
- majority (true/false; with verify): a site reported by others is offered only while more drones saw victims there than found it empty.
- pairing (true/false): a drone of the caste waiting alone at a trapped victim calls for a second drone, and it sees such calls.
- hops: 1, 2, 3, 5 or "all": how far records reach a drone of this caste each tick. "all": from every drone connected by radio, directly, through other drones or through the base radio. 1, 2, 3, 5: only from drones within that many drone-to-drone radio hops (not through the base), so news spreads gradually.
- fade: 0-30. 0: reports passed on by others never fade; else a site reported by others is no longer offered once its newest report is more than that many ticks old.
- status_ticks: 2-20 (with status): how many ticks another drone's status stays in view.
- crowd: 0-10 (with status): a site is not offered to a drone of this caste once that many other drones head there or work there (0: no limit).
- radius: 0 or 5-35: sites reported by other drones farther than this many cells are not offered to the caste (0: no limit). A small radius makes a caste of local responders that keeps searching.
- call_range: 0 or 3-35 (with pairing): calls for a second drone from sites farther than this are not shown (0: no limit).
- note: a role instruction of at most 40 words added to the caste's drones' instructions (for example what to give priority to); "" for none.
The designs of earlier rounds are the one-caste designs with share 8, hops 1 or "all", fade 0, 10 or 20, status_ticks 10, crowd 0, radius 0, call_range 0 and no note."""

SYSTEM_TEXT3 = ("You design teams of language-model agents. You work in a fixed design space and learn from the scores "
                "of the designs already tested. Reply with your reasoning, if any, and end with the requested JSON "
                "object.")

FORMAT_TEXT3 = ('End your reply with one JSON object of the form {{"genomes": [{{"control": ..., "levels": ..., "channel": '
                '..., "bee": ..., "thr_local": ..., "thr_areas": ..., "thr_adaptive": ..., "wolf_roles": ..., '
                '"castes": [{{"share": ..., "coverage": ..., "status": ..., "verify": ..., "majority": ..., "pairing": '
                '..., "hops": ..., "fade": ..., "status_ticks": ..., "crowd": ..., "radius": ..., "call_range": ..., '
                '"note": ...}}]}}]}} with exactly {n} genome(s). Give every gene; genes a design does not use are '
                'ignored.')


def fitness_text3(method: str) -> str:
    rule = {"A": "the best design of the last generation", "D": "the best design of the last generation",
            "E": "the design with the best training fitness of the whole search",
            "G": "the candidate with the best mean on the 3 Pareto worlds"}.get(
        method, "the design with the best mean over all the worlds it was evaluated on, after a final re-evaluation")
    return ("HOW DESIGNS ARE SCORED\nThe training fitness of a design is the fraction of victims rescued by tick 60, "
            "averaged over the training worlds it was evaluated on; worlds differ in where victims, rubble and fires "
            f"are, so scores are noisy. The search may run {BUDGET3} episodes (one design on one world); its result is "
            f"{rule}, which is then tested on new worlds.")


def regime_text3(regime: str) -> str:
    """The description of the regime in force (a fallback variant has its own text)."""
    if regime in FALLBACK3 and ACTIVE[regime] is FALLBACK3[regime]:
        return FALLBACK_TEXT3[regime]
    return REGIME_TEXT3[regime]


def task_block3(regime: str, method: str) -> str:
    return "\n\n".join([MISSION_TEXT3 + " " + regime_text3(regime), GENOME_TEXT3, fitness_text3(method)])


def archive_table3(evs: list) -> str:
    rows = ["evaluation | design | worlds | training fitness"]
    for e in evs:
        rows.append(f"{e['i']} | {compact3(e['genome'])} | {len(e['scores'])} | {e['fitness']:.3f}")
    return "\n".join(rows)


def diag_text3(diag: dict) -> str:
    if not diag:
        return "no diagnostics"
    s = M.diag_line(diag)
    cs = diag.get("castes") or []
    if cs:
        s += "\n  per caste: " + "; ".join(
            f"caste {i + 1} ({c['drones']} drones): rescues taken part in per drone {c['rescued_per_drone']:.2f}, wasted trips per "
            f"drone {c['wasted_per_drone']:.2f}, waits alone per drone {c['alone_per_drone']:.2f}, drones lost "
            f"{c['lost_share']:.2f}, decisions search {c['t_search']:.2f} / site {c['t_site']:.2f} / relay "
            f"{c['t_relay']:.2f} / return {c['t_return']:.2f}" for i, c in enumerate(cs))
    return s


def design_prompt3(evs: list, regime: str, method: str, survivors: list, n: int, gen: int, gens: int,
                   diags: dict = None) -> str:
    surv = "\n".join(f"- {compact3(e['genome'])} (fitness {e['fitness']:.3f})"
                     + (f"\n  what happened in its episodes: {diag_text3((diags or {}).get(e['i']))}" if diags else "")
                     for e in survivors)
    return "\n\n".join([
        task_block3(regime, method),
        f"THE SEARCH SO FAR (generation {gen} of {gens - 1} is next; generation 0 was a fixed starting population)\n"
        f"Every evaluation so far, with the number of worlds and the training fitness:\n{archive_table3(evs)}",
        f"The best designs so far, which are evaluated again in generation {gen}:\n{surv}",
        f"YOUR JOB\nPropose {n} new design(s) for the other places of generation {gen}, aiming to find a design that "
        "rescues as many victims as possible on new worlds. Each must be a design not listed above, and they must "
        "differ from each other. You may think first. " + FORMAT_TEXT3.format(n=n)])


def child_prompt3(parents: list, regime: str, method: str) -> str:
    ps = sorted(parents, key=lambda e: (e["fitness"], e["eff"]))
    lines = "\n".join(f"Design {chr(65 + i)}: {full3(e['genome'])}\n  training fitness {e['fitness']:.3f} over "
                      f"{len(e['scores'])} world(s)" for i, e in enumerate(ps))
    return "\n\n".join([
        task_block3(regime, method),
        f"DESIGNS FROM YOUR PART OF THE SEARCH (lower fitness first)\n{lines}",
        "YOUR JOB\nWrite one new design that you expect to rescue more victims on new worlds than these. It must differ "
        "from the design(s) above in at least one used gene. You may think first. " + FORMAT_TEXT3.format(n=1)])


def reflect_prompt3(parent: dict, mb: dict, regime: str, method: str) -> str:
    """G: the parent, its outcome on each minibatch world with that episode's traces."""
    rows = "\n".join(f"- world {i + 1}: fraction rescued {s:.3f}\n  {diag_text3(d)}" for i, (s, d) in enumerate(mb))
    return "\n\n".join([
        task_block3(regime, method),
        f"THE CURRENT DESIGN\n{full3(parent['genome'])}\nMean on the Pareto worlds: {parent['fitness']:.3f}",
        f"WHAT HAPPENED IN ITS EPISODES ON {len(mb)} NEW WORLDS (traces summarized)\n{rows}",
        "YOUR JOB\nReflect on what went wrong and what worked in these episodes, then write one improved design that "
        "fixes the main failure. You may change the channel, the castes, their genes and their notes. It must differ "
        "from the current design. You may think first. " + FORMAT_TEXT3.format(n=1)])


def macro_prompt3(parent: dict, diag: dict, regime: str, method: str, k: int, credit: bool, taken: list) -> str:
    """The colony evolver's directed macro-variation: k children of one parent, given its per-caste diagnostics; with
    credit, the weakest caste (fewest rescues per drone) is named."""
    weak = ""
    cs = (diag or {}).get("castes") or []
    if credit and len(cs) > 1:
        i = min(range(len(cs)), key=lambda i: cs[i]["rescued_per_drone"])
        weak = (f"\nThe weakest caste is caste {i + 1} (fewest rescues per drone). Change it first: its genes, its "
                "note, its share, or replace it.")
    elif credit and family(parent["genome"]) == "mosaic":
        weak = ("\nThe team has one caste. Consider splitting it into castes with different roles (for example "
                "searchers and rescuers, or relays), each with its own genes and note.")
    tk = ", ".join(taken[-30:])
    return "\n\n".join([
        task_block3(regime, method),
        f"A DESIGN AND WHAT HAPPENED IN ITS EPISODES\n{full3(parent['genome'])}\ntraining fitness "
        f"{parent['fitness']:.3f} over {len(parent['scores'])} world(s)\nmeans over those episodes: "
        f"{diag_text3(diag)}{weak}",
        f"YOUR JOB\nWrite {k} different directed variants of this design, each addressing what the numbers show: "
        "change its structure (castes and shares), its notes, or a few genes; leave fine numeric tuning to the "
        f"search. Each must differ from the design above and from these designs already taken: {tk or 'none'}. You "
        "may think first. " + FORMAT_TEXT3.format(n=k)])


def reask_text3(problems: list, n: int, taken: list) -> str:
    pro = "\n".join(f"- {p}" for p in problems) or "- none"
    return (f"\n\nCORRECTION\nYour previous reply could not be used in full. Problems:\n{pro}\nDesigns already taken "
            f"(short names): {', '.join(taken[-40:])}\nGive {n} more design(s), each new and valid. "
            + FORMAT_TEXT3.format(n=n))


def validate3(obj) -> tuple:
    """(canonical genome, None) or (None, problem)."""
    if not isinstance(obj, dict):
        return None, "a genome must be a JSON object"
    if "mos_coverage" in obj and "castes" not in obj:
        try:
            base = dict(E._named_genomes()["mosaic"])
            base.update({k: v for k, v in obj.items() if k in E.GENES})
            return from_old(base), None
        except Exception as e:  # noqa: BLE001
            return None, f"invalid old-style genome ({e})"
    if obj.get("control") not in E.CONTROLS:
        return None, "control must be central or self"
    if obj.get("control") == "self" and obj.get("channel") not in E.CHANNELS:
        return None, "channel must be none, bee, threshold, wolf or mosaic"
    if obj.get("bee") is not None and obj.get("bee") not in E.BEE_VARIANTS:
        return None, "bee must be standard, noquorum, nostop or verify"
    cs = obj.get("castes")
    if obj.get("channel") == "mosaic" and obj.get("control") == "self":
        if not isinstance(cs, list) or not cs:
            return None, "a mosaic design needs a list of 1-3 castes"
        if len(cs) > MAX_CASTES:
            return None, "at most 3 castes"
        if not all(isinstance(c, dict) for c in cs):
            return None, "each caste must be a JSON object"
        for c in cs:
            if c.get("hops") is not None and str(c.get("hops")).lower() not in ("all",) and not str(c.get("hops")).isdigit():
                return None, "hops must be 1, 2, 3, 5 or \"all\""
    try:
        g = canonical(dict(obj, castes=cs if isinstance(cs, list) and cs else [{}]))
    except Exception as e:  # noqa: BLE001
        return None, f"invalid values ({e})"
    return g, None


def parse_genomes3(text: str) -> tuple:
    """Genomes of the last JSON object with a "genomes" list in a reply, and the problems found."""
    objs = []
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text or ""):
        try:
            o, _ = dec.raw_decode(text[m.start():])
        except ValueError:
            continue
        if isinstance(o, dict) and isinstance(o.get("genomes"), list):
            objs.append(o)
    if not objs:
        return [], ["no JSON object with a \"genomes\" list"]
    out, probs = [], []
    for x in objs[-1]["genomes"]:
        g, p = validate3(x)
        if g is None:
            probs.append(p)
        else:
            out.append(g)
    return out, probs


# ----------------------------------------------------------------------------- line bookkeeping
def new_history3(method: str, regime: str, line: int, phase: str, config: dict = None) -> dict:
    return {"method": method, "regime": regime, "line": line, "phase": phase, "config": config or {}, "evals": [],
            "gens": [], "events": [], "winner": None, "used": 0}


class Line:
    """Budgeted evaluations of a line: every (genome, world) pair counts one episode of BUDGET3."""

    def __init__(self, ctx, hist: dict, budget: int = BUDGET3):
        self.ctx, self.hist, self.budget = ctx, hist, budget
        self.j = 0                       # next fresh world index of this method's line

    def fresh(self, k: int) -> list:
        out = list(range(self.j, self.j + k))
        self.j += k
        return out

    def left(self) -> int:
        return self.budget - self.hist["used"]

    def run(self, items: list, stage: str, gen: int) -> list:
        """items: (genome, world indices, origin). Returns one evaluation per item (fitness = mean over those worlds)."""
        n = sum(len(js) for _, js, _ in items)
        if n > self.left():
            raise RuntimeError(f"budget exceeded: {n} > {self.left()}")
        self.hist["used"] += n
        res = self.ctx.run([(g, [self.ctx.seed(j) for j in js]) for g, js, _ in items], gen)
        out = []
        for (g, js, origin), r in zip(items, res):
            e = {"i": len(self.hist["evals"]), "gen": gen, "stage": stage, "genome": g, "key": key3(g),
                 "family": family(g), "castes": n_castes(g), "worlds": js,
                 "scores": {str(self.ctx.seed(j)): float(s) for j, s in zip(js, r["scores"])},
                 "effs": [float(x) for x in r["effs"]], "origin": origin}
            e["fitness"] = float(np.mean(r["scores"]))
            e["eff"] = float(np.mean(r["effs"]))
            self.hist["evals"].append(e)
            self.ctx.diag[e["i"]] = r.get("diag")
            out.append(e)
        return out


def lifetime3(hist: dict, keys=None) -> dict:
    """Per design key: every world score it got in the line (mean of repeats on the same world)."""
    by = {}
    for e in hist["evals"]:
        if keys is not None and e["key"] not in keys:
            continue
        d = by.setdefault(e["key"], {"genome": e["genome"], "scores": {}, "last": e["i"]})
        for s, v in e["scores"].items():
            d["scores"].setdefault(s, []).append(v)
        d["last"] = e["i"]
    for d in by.values():
        d["mean"] = float(np.mean([np.mean(v) for v in d["scores"].values()]))
        d["n"] = len(d["scores"])
    return by


def set_winner(hist: dict, e_or_key, rule: str, value: float = None):
    if isinstance(e_or_key, dict) and "i" in e_or_key:
        g, k, v = e_or_key["genome"], e_or_key["key"], e_or_key["fitness"]
    else:
        g, k, v = e_or_key["genome"], key3(e_or_key["genome"]), value
    hist["winner"] = {"genome": g, "key": k, "fitness": v, "rule": rule}


def rank3(evs: list) -> list:
    return sorted(evs, key=lambda e: (-round(e["fitness"], 9), -round(e["eff"], 9), e["i"]))


def ask_genomes(ctx, kind: str, prompt: str, n: int, gen: int, taken: set, fallback, rng, hist, reask: int = 2,
                first: str = None) -> list:
    """Ask the operator model for n new valid genomes (not in taken), re-asking up to `reask` times; slots still
    empty are filled by fallback(rng) (counted)."""
    got, probs, text, calls = [], [], prompt, 0
    for attempt in range(reask + 1):
        if attempt == 0 and first is not None:
            reply = first
        else:
            reply = ctx.ask(kind, text, gen, attempt)
            calls += 1
        gs, pr = parse_genomes3(reply)
        probs = list(pr)
        for g in gs:
            k = key3(g)
            if k in taken:
                probs.append(f"{k} was already taken")
                continue
            taken.add(k)
            got.append(g)
            if len(got) >= n:
                break
        if len(got) >= n:
            break
        text = prompt + reask_text3(probs, n - len(got), sorted(taken))
    filled = 0
    while len(got) < n:
        g = fallback(rng)
        if key3(g) in taken:
            continue
        taken.add(key3(g))
        got.append(g)
        filled += 1
    hist["events"].append({"kind": kind, "gen": gen, "calls": calls, "filled": filled, "problems": probs[:5]})
    return got


# ----------------------------------------------------------------------------- baselines
def run_A3(ctx, hist: dict) -> dict:
    L, rng = Line(ctx, hist), ctx.rng("A")
    pop = start3(hist["phase"], hist["regime"], hist["line"])
    gens = BUDGET3 // (8 * 2)
    for gen in range(gens):
        js = L.fresh(2)
        evs = L.run([(g, js, {"op": "start" if gen == 0 else "next"}) for g in pop], "gen", gen)
        hist["gens"].append({"gen": gen, "members": [e["i"] for e in evs]})
        order = rank3(evs)
        if gen == gens - 1:
            set_winner(hist, order[0], "final")
            break
        parents = [e["genome"] for e in order[:4]]
        kids = []
        while len(kids) < 4:
            a, b = rng.sample(range(4), 2)
            kids.append(mutate3(parents[min(a, b)], rng))
        pop = parents + kids
    return hist


def run_D3(ctx, hist: dict) -> dict:
    L, rng = Line(ctx, hist), ctx.rng("D")
    pop = start3(hist["phase"], hist["regime"], hist["line"])
    gens = BUDGET3 // (8 * 2)
    taken = {key3(g) for g in pop}
    surv = []
    for gen in range(gens):
        js = L.fresh(2)
        if gen > 0:
            new = ask_genomes(ctx, "design", design_prompt3(hist["evals"], hist["regime"], "D", surv, 4, gen, gens),
                              4, gen, taken, lambda r: mutate3(r.choice([e["genome"] for e in surv]), r), rng, hist)
            pop = [e["genome"] for e in surv] + new
        evs = L.run([(g, js, {"op": "start" if gen == 0 else ("survivor" if i < 4 else "design")})
                     for i, g in enumerate(pop)], "gen", gen)
        hist["gens"].append({"gen": gen, "members": [e["i"] for e in evs]})
        order = rank3(evs)
        surv = order[:4]
    set_winner(hist, rank3([hist["evals"][i] for i in hist["gens"][-1]["members"]])[0], "final")
    return hist


def _softmax_pick3(evs: list, k: int, tau: float, rng: random.Random) -> list:
    f = np.array([e["fitness"] for e in evs])
    w = np.exp((f - f.max()) / tau)
    w = w / w.sum()
    idx = list(range(len(evs)))
    out = []
    for _ in range(min(k, len(evs))):
        i = rng.choices(idx, weights=[w[j] for j in idx])[0]
        out.append(evs[i])
        idx.remove(i)
    return out


def run_E3(ctx, hist: dict) -> dict:
    L, rng = Line(ctx, hist), ctx.rng("E")
    pop = start3(hist["phase"], hist["regime"], hist["line"])
    gens = BUDGET3 // (8 * 2)
    taken = {key3(g) for g in pop}
    js = L.fresh(2)
    evs = L.run([(g, js, {"op": "start", "island": i // 4}) for i, g in enumerate(pop)], "gen", 0)
    hist["gens"].append({"gen": 0, "members": [e["i"] for e in evs]})
    islands = [[e for e in evs if e["origin"]["island"] == k] for k in (0, 1)]
    for gen in range(1, gens):
        js = L.fresh(2)
        jobs, meta = {}, []
        for k in (0, 1):
            for s in range(4):
                ps = _softmax_pick3(islands[k], 2 if rng.random() < 0.5 else 1, 0.05, rng)
                jobs[(k, s)] = ("llm_child", child_prompt3(ps, hist["regime"], "E"))
                meta.append((k, s, ps))
        replies = ctx.ask_many(jobs, gen, 0)
        kids = []
        for k, s, ps in meta:
            g = ask_genomes(ctx, "llm_child", jobs[(k, s)][1], 1, gen, taken,
                            lambda r, _ps=ps: mutate3(_ps[0]["genome"], r), rng, hist, reask=1,
                            first=replies[(k, s)])[0]
            kids.append((g, js, {"op": "llm_child", "island": k, "parents": [p["i"] for p in ps]}))
        evs = L.run(kids, "gen", gen)
        hist["gens"].append({"gen": gen, "members": [e["i"] for e in evs]})
        for e in evs:
            islands[e["origin"]["island"]].append(e)
        if gen == 2:
            best = [max(isl, key=lambda e: e["fitness"]) for isl in islands]
            weak = 0 if best[0]["fitness"] < best[1]["fitness"] else 1
            islands[weak] = list(rank3(islands[1 - weak])[:2])
            hist["events"].append({"kind": "cull", "gen": gen, "island": weak})
    set_winner(hist, rank3(hist["evals"])[0], "best")
    return hist


def run_G3(ctx, hist: dict) -> dict:
    """GEPA-style: Pareto-front parent selection over 3 Pareto worlds; reflective mutation on 2-world minibatches;
    a child joins the candidates only if it beats its parent on the minibatch."""
    L, rng = Line(ctx, hist), ctx.rng("G")
    pop = start3(hist["phase"], hist["regime"], hist["line"])
    P = L.fresh(3)
    cands = L.run([(g, P, {"op": "start"}) for g in pop], "pareto", 0)
    taken = {key3(g) for g in pop}
    it = 0
    while L.left() >= 4:
        it += 1
        seeds = sorted(cands[0]["scores"])
        best = {s: max(e["scores"][s] for e in cands) for s in seeds}
        lead = {}
        for e in cands:
            for s in seeds:
                if e["scores"][s] >= best[s] - 1e-12:
                    lead[e["i"]] = lead.get(e["i"], 0) + 1
        front = [e for e in cands if e["i"] in lead]
        parent = rng.choices(front, weights=[lead[e["i"]] for e in front])[0]
        mbj = L.fresh(2)
        pm = L.run([(parent["genome"], mbj, {"op": "minibatch", "parent": parent["i"]})], "minibatch", it)[0]
        mb = list(zip([pm["scores"][str(ctx.seed(j))] for j in mbj], ctx.diag_per_world(pm["i"])))
        child = ask_genomes(ctx, "reflect", reflect_prompt3(parent, mb, hist["regime"], "G"), 1, it, taken,
                            lambda r: mutate3(parent["genome"], r), rng, hist)[0]
        cm = L.run([(child, mbj, {"op": "reflect", "parent": parent["i"]})], "minibatch", it)[0]
        ok = cm["fitness"] > pm["fitness"] and L.left() >= len(P)
        hist["events"].append({"kind": "accept" if ok else "reject", "gen": it, "parent": parent["i"], "child": cm["i"],
                               "diff": cm["fitness"] - pm["fitness"]})
        if ok:
            cands += L.run([(child, P, {"op": "pareto", "parent": parent["i"], "minibatch": cm["i"]})], "pareto", it)
    w = rank3(cands)[0]
    set_winner(hist, w, "pareto_mean")
    return hist


# ----------------------------------------------------------------------------- the colony evolver (ours)
COLONY_BASE = {
    "mu": 4,                    # parents kept (survivors)
    "lam": 8,                   # offspring per generation (superfecundity: juveniles screened on 1 world)
    "screen": 1,                # worlds per juvenile
    "promote": 3,               # juveniles promoted to the adult stage
    "adult": 2,                 # worlds of the adult stage (fresh; shared by adults and, with garden, parents)
    "garden": True,             # common garden: parents are evaluated on the adult worlds too
    "juvenile_garden": False,   # parents are also evaluated on the juvenile world (paired screening)
    "selection": "plus",        # plus: survivors = best mu of parents + adults on the generation's common worlds
                                # lineage: a child replaces its parent if the paired difference is > 0
    "ops": {"macro": 0.5, "point": 0.3, "recombine": 0.2},
    "macro_batch": 4,           # children per macro call
    "credit": True,             # per-caste credit in the macro prompt
    "aos": None,                # {"alpha": 0.3, "p_min": 0.1}: probability matching on the operator mix
    "final_top": 2,             # final re-evaluation: the best distinct designs by lifetime mean ...
    "final_min": 4,             # ... re-evaluated on fresh worlds until the budget is spent (at least this many)
    "start_worlds": 2,
}
VERSIONS3 = {
    "colony3-v1": dict(COLONY_BASE),
    # wave 1 (development; each adds one family to v1, so v1 is the ablation row of each)
    "colony3-v2": dict(COLONY_BASE, ops={"macro": 0.25, "design": 0.25, "point": 0.3, "recombine": 0.2}),
    "colony3-v3": dict(COLONY_BASE, ops={"macro": 0.75, "point": 0.15, "recombine": 0.1}),
    "colony3-v4": dict(COLONY_BASE, lessons=True),
    "colony3-v5": dict(COLONY_BASE, selection="lineage", juvenile_garden=True),
    "colony3-v6": dict(COLONY_BASE, garden=False, promote=5),
    # wave 2: the three families that helped in wave 1 combined (v7), then one family each against v7
    "colony3-v7": dict(COLONY_BASE, ops={"macro": 0.25, "design": 0.25, "point": 0.3, "recombine": 0.2}, lessons=True,
                       garden=False, promote=5),
    "colony3-v8": dict(COLONY_BASE, ops={"macro": 0.25, "design": 0.45, "point": 0.2, "recombine": 0.1}, lessons=True,
                       garden=False, promote=5),
    "colony3-v9": dict(COLONY_BASE, ops={"macro": 0.25, "design": 0.25, "point": 0.3, "recombine": 0.2}, lessons=True,
                       garden=False, promote=5, final_top=3, final_min=3),
    "colony3-v10": dict(COLONY_BASE, ops={"macro": 0.25, "design": 0.25, "point": 0.3, "recombine": 0.2}, lessons=True,
                        garden=False, promote=5, aos={"alpha": 0.3, "p_min": 0.1}),
    # wave 3: the two best single families of wave 1 together, and less noisy juvenile screening
    "colony3-v11": dict(COLONY_BASE, ops={"macro": 0.25, "design": 0.25, "point": 0.3, "recombine": 0.2}, garden=False,
                        promote=5),
    "colony3-v12": dict(COLONY_BASE, garden=False, promote=5, lam=6, screen=2),
}
# leave-one-out ablations of the best line-0 version (v6); rows, not versions
_V6 = VERSIONS3["colony3-v6"]
VERSIONS3.update({
    "v6-no-staged": dict(_V6, screen=0, lam=5),                                  # B1: every offspring an adult
    "v6-no-macro": dict(_V6, ops={"point": 0.6, "recombine": 0.4}),              # B3 large scale: no operator model
    "v6-no-point": dict(_V6, ops={"macro": 0.8, "recombine": 0.2}),              # B3 small scale
    "v6-no-recombine": dict(_V6, ops={"macro": 0.5, "point": 0.5}),              # B4
    "v6-no-credit": dict(_V6, credit=False),                                     # B5
    "v6-no-final-choice": dict(_V6, winner_rule="best_adult"),                   # the winner by re-evaluation
})
# the confirmation's ablation arm: v6 without heredity (no point mutation B3, no caste recombination B4, no per-caste
# credit B5); Argon's macro-variation makes every offspring, slots it leaves empty are filled with random designs
# (not with mutants), and selection and the re-evaluated winner choice are v6's
VERSIONS3["colony3-v6-noheredity"] = dict(_V6, ops={"macro": 1.0}, credit=False, fill="random")


def _choose_op(p: dict, rng: random.Random) -> str:
    r, acc = rng.random(), 0.0
    for k, v in p.items():
        acc += v
        if r < acc:
            return k
    return list(p)[-1]


def _changes(a: dict, b: dict) -> str:
    """The genes in which design b differs from design a (castes compared in order)."""
    out = [f"{k} {a[k]} -> {b[k]}" for k in BASE_GENES if a[k] != b[k] and k in ("control", "levels", "channel")]
    ca, cb = a["castes"], b["castes"]
    if family(b) == "mosaic":
        if len(ca) != len(cb):
            out.append(f"castes {len(ca)} -> {len(cb)}")
        for i, (x, y) in enumerate(zip(ca, cb)):
            d = [f"{k} {x[k]} -> {y[k]}" if k != "note" else "note rewritten" for k in CASTE_GENES if x[k] != y[k]]
            if d:
                out.append(f"caste {i + 1}: " + ", ".join(d))
    return "; ".join(out) or "no expressed change"


def lessons3(hist: dict, p: dict, k: int = 8) -> str:
    """Cultural inheritance along a lineage: the changes tried on this lineage's parents and their paired effect on
    the common-garden worlds (child adult fitness minus the parent's on the same worlds)."""
    evs = hist["evals"]
    par = {}
    for e in evs:
        if e["stage"] == "adult" and e["origin"].get("op") == "parent":
            par[(e["gen"], e["origin"]["pid"])] = e
    rows = []
    for e in evs:
        o = e["origin"]
        if e["stage"] == "adult" and o.get("op") != "parent" and o.get("lineage") == p["lineage"]:
            pe = par.get((e["gen"], o.get("pid")))
            src = evs[o["parents"][0]] if o.get("parents") else None
            if pe is not None and src is not None:
                rows.append(f"- {_changes(src['genome'], e['genome'])}: {e['fitness'] - pe['fitness']:+.3f}")
    if not rows:
        return ""
    return ("\n\nLESSONS OF THIS LINEAGE (changes tried on its designs and their effect against the parent on the same "
            "worlds)\n" + "\n".join(rows[-k:]))


def _credit(credits: dict, op: str):
    cs = credits.setdefault(op, [])
    for i, v in enumerate(cs):
        if v == 0.0:
            cs[i] = 1.0
            return
    cs.append(1.0)


def run_colony3(ctx, hist: dict, cfg: dict) -> dict:
    """The colony evolver: generations of superfecundity (lam offspring screened on `screen` fresh worlds), staged
    selection (the best `promote` juveniles become adults, evaluated on `adult` fresh worlds), the common garden (the
    parents run on the same adult worlds), survival by the common-worlds mean (plus) or by the paired difference
    against the own parent (lineage), offspring from directed macro-variation of the operator model with per-caste
    credit, self-adaptive point mutation and caste recombination between lineages; the last episodes re-evaluate
    the best distinct designs by lifetime mean, and the winner is the design with the best lifetime mean among them."""
    L, rng = Line(ctx, hist), ctx.rng("colony")
    hist["config"] = cfg
    pop = start3(hist["phase"], hist["regime"], hist["line"])
    taken = {key3(g) for g in pop}
    js = L.fresh(cfg["start_worlds"])
    evs = L.run([(g, js, {"op": "start", "lineage": i}) for i, g in enumerate(pop)], "start", 0)
    hist["gens"].append({"gen": 0, "members": [e["i"] for e in evs]})
    nid = [0]

    def parent(e, lineage):
        nid[0] += 1
        return {"pid": nid[0], "genome": e["genome"], "key": e["key"], "lineage": lineage, "last": e}
    parents = [parent(e, e["origin"]["lineage"]) for e in rank3(evs)[: cfg["mu"]]]
    aos = M.ProbMatch(cfg["ops"], **cfg["aos"]) if cfg.get("aos") else None
    per_gen = (cfg["lam"] + (cfg["mu"] if cfg["juvenile_garden"] else 0)) * cfg["screen"] \
        + (cfg["promote"] + (cfg["mu"] if cfg["garden"] else 0)) * cfg["adult"]
    reserve = cfg["final_top"] * cfg["final_min"]
    gen = 0
    while L.left() - per_gen >= reserve:
        gen += 1
        probs = aos.probs() if aos else cfg["ops"]
        plan = [_choose_op(probs, rng) for _ in range(cfg["lam"])]
        kids = []
        nmacro, ndesign = plan.count("macro"), plan.count("design")
        if nmacro or ndesign:
            jobs, k0 = {}, 0
            for c in range(math.ceil(nmacro / cfg["macro_batch"])):
                p = parents[c % len(parents)]
                k = min(cfg["macro_batch"], nmacro - k0)
                k0 += k
                les = lessons3(hist, p) if cfg.get("lessons") else ""
                jobs[c] = ("macro", macro_prompt3(p["last"], ctx.diag.get(p["last"]["i"]), hist["regime"], "colony",
                                                  k, cfg["credit"], sorted(taken)) + les, p, k)
            k0 = 0
            for c in range(math.ceil(ndesign / cfg["macro_batch"])):
                k = min(cfg["macro_batch"], ndesign - k0)
                k0 += k
                pr = design_prompt3(hist["evals"], hist["regime"], "colony", [q["last"] for q in parents], k, gen, gen + 2,
                                    diags={q["last"]["i"]: ctx.diag.get(q["last"]["i"]) for q in parents})
                jobs[("d", c)] = ("design", pr, parents[0], k)
            replies = ctx.ask_many({c: (v[0], v[1]) for c, v in jobs.items()}, gen, 0)
            for c, (kind, prompt, p, k) in jobs.items():
                if cfg.get("fill") == "random":
                    fill = lambda r: random3(r, channel="mosaic" if r.random() < 0.5 else None, castes=r.choice([1, 2]))  # noqa: E731
                else:
                    fill = lambda r, _p=p: point3(_p["genome"], r)  # noqa: E731
                gs = ask_genomes(ctx, kind, prompt, k, gen, taken, fill, rng, hist, reask=1, first=replies[c])
                for g in gs:
                    kids.append((g, {"op": kind, "pid": p["pid"], "parents": [p["last"]["i"]], "lineage": p["lineage"]}))
        for op in plan:
            if op in ("macro", "design"):
                continue
            for _ in range(20):
                if op == "recombine" and len(parents) > 1:
                    a, b = rng.sample(parents, 2)
                    if a["lineage"] == b["lineage"] and len({q["lineage"] for q in parents}) > 1:
                        continue
                    g = recombine3(a["genome"], b["genome"], rng)
                    meta = {"op": "recombine", "pid": a["pid"], "parents": [a["last"]["i"], b["last"]["i"]],
                            "lineage": a["lineage"]}
                else:
                    a = parents[rng.randrange(len(parents))]
                    g = point3(a["genome"], rng)
                    meta = {"op": "point", "pid": a["pid"], "parents": [a["last"]["i"]], "lineage": a["lineage"]}
                if key3(g) not in taken:
                    taken.add(key3(g))
                    kids.append((g, meta))
                    break
        if cfg["screen"] == 0:                        # no juvenile stage (the B1 ablation): every offspring is an adult
            juv, jk = [], []
            prom = [{"genome": g, "origin": m, "i": None} for g, m in kids][: cfg["promote"]]
        else:
            sj = L.fresh(cfg["screen"])
            items = [(g, sj, dict(m, stage="juvenile")) for g, m in kids]
            if cfg["juvenile_garden"]:
                items += [(q["genome"], sj, {"op": "parent", "pid": q["pid"], "lineage": q["lineage"]}) for q in parents]
            juv = L.run(items, "juvenile", gen)
            jk = [e for e in juv if e["origin"]["op"] != "parent"]
            pj = {e["origin"]["pid"]: e["fitness"] for e in juv if e["origin"]["op"] == "parent"}

            def jscore(e):
                return e["fitness"] - pj.get(e["origin"]["pid"], 0.0)
            prom = sorted(jk, key=lambda e: (-jscore(e), e["i"]))[: cfg["promote"]]
        aj = L.fresh(cfg["adult"])
        items = [(e["genome"], aj, dict(e["origin"], stage="adult", juvenile=e["i"])) for e in prom]
        if cfg["garden"]:
            items += [(q["genome"], aj, {"op": "parent", "pid": q["pid"], "lineage": q["lineage"]}) for q in parents]
        adults = L.run(items, "adult", gen)
        hist["gens"].append({"gen": gen, "members": [e["i"] for e in juv + adults], "plan": plan})
        ad_k = [e for e in adults if e["origin"]["op"] != "parent"]
        ad_p = {e["origin"]["pid"]: e for e in adults if e["origin"]["op"] == "parent"}
        credits = {}
        for e in (jk or ad_k):
            credits.setdefault(e["origin"]["op"], []).append(0.0)
        if cfg["selection"] == "lineage" and cfg["garden"]:
            newp = []
            for q in parents:
                me = ad_p.get(q["pid"], q["last"])
                best = max([e for e in ad_k if e["origin"]["pid"] == q["pid"]], key=lambda e: (e["fitness"], -e["i"]),
                           default=None)
                if best is not None and best["fitness"] - me["fitness"] > 0:
                    newp.append(parent(best, q["lineage"]))
                    _credit(credits, best["origin"]["op"])
                else:
                    newp.append(dict(q, last=me))
        else:
            pool = [(e, e["origin"]["lineage"], True) for e in ad_k]
            pool += [(ad_p.get(q["pid"], q["last"]), q["lineage"], False) for q in parents]
            newp = []
            for e, lin, is_kid in sorted(pool, key=lambda x: (-x[0]["fitness"], x[0]["i"]))[: cfg["mu"]]:
                newp.append(parent(e, lin))
                if is_kid:
                    _credit(credits, e["origin"]["op"])
        if aos:
            aos.update(credits)
            hist["events"].append({"kind": "aos", "gen": gen, "probs": aos.probs()})
        hist["events"].append({"kind": "survivors", "gen": gen, "keys": [q["key"] for q in newp],
                               "lineages": [q["lineage"] for q in newp]})
        parents = newp
    # final re-evaluation within the budget: the best distinct designs by lifetime mean, on fresh worlds
    life = lifetime3(hist)
    top = sorted(life.items(), key=lambda kv: (-kv[1]["mean"], -kv[1]["n"], kv[1]["last"]))[: cfg["final_top"]]
    per = L.left() // max(1, len(top))
    if per >= 1:
        fj = L.fresh(per)
        L.run([(v["genome"], fj, {"op": "final"}) for _, v in top], "final", gen + 1)
    if cfg.get("winner_rule") == "best_adult":      # ablation: the final worlds are run but not used for the choice
        best = rank3([e for e in hist["evals"] if e["stage"] == "adult"] or hist["evals"])[0]
        set_winner(hist, best, "best_adult")
        return hist
    life = lifetime3(hist, keys={k for k, _ in top})
    k, v = sorted(life.items(), key=lambda kv: (-kv[1]["mean"], -kv[1]["n"], kv[1]["last"]))[0]
    set_winner(hist, {"genome": v["genome"]}, "final_reeval", v["mean"])
    return hist


BASELINES3 = {"A": run_A3, "D": run_D3, "E": run_E3, "G": run_G3}
BASELINE_LABEL3 = {"A": "truncation evolution", "D": "LLM designer (ADAS-style)",
                   "E": "LLM island evolution (FunSearch/AlphaEvolve-style)", "G": "reflective evolution (GEPA-style)"}


def run_method3(name: str, ctx, hist: dict) -> dict:
    if name in BASELINES3:
        return BASELINES3[name](ctx, hist)
    return run_colony3(ctx, hist, VERSIONS3[name])


def uses_llm3(name: str) -> bool:
    if name == "A":
        return False
    if name in BASELINES3:
        return True
    cfg = VERSIONS3[name]
    return bool(cfg["ops"].get("macro") or cfg["ops"].get("design"))


# ----------------------------------------------------------------------------- synthetic context, scripted model
def synthetic3(regime: str, g: dict, seed: int) -> tuple:
    """A deterministic stand-in score (tests and fingerprints): a design-dependent base plus world noise."""
    k = key3(g)
    base = 0.3 + 0.5 * (stable_seed("syn3", regime, k) % 1000) / 1000.0
    if family(g) == "mosaic":
        base += 0.05 * (len(g["castes"]) - 1) + 0.002 * sum(c["fade"] for c in g["castes"]) / len(g["castes"])
    noise = ((stable_seed("syn3w", regime, k, seed) % 1000) / 1000.0 - 0.5) * 0.2
    s = float(min(1.0, max(0.0, base + noise)))
    return s, s * 0.6


class ScriptedModel3:
    """Scripted operator model (no call): its reply is derived from the prompt's hash; every seventh reply is
    malformed, every fifth genome has an out-of-range value (clipped), so re-asks and fills are exercised."""

    def __init__(self, tag: str = "scripted3"):
        self.tag, self.prompts = tag, []

    def __call__(self, kind: str, prompt: str) -> str:
        self.prompts.append(hashlib.sha256(prompt.encode()).hexdigest())
        h = stable_seed(self.tag, prompt)
        if h % 7 == 0:
            return "I could not decide."
        m = re.search(r"exactly (\d+) genome", prompt[-2500:])
        n = int(m.group(1)) if m else 1
        rng = random.Random(h)
        gs = []
        for i in range(n):
            g = random3(rng, channel="mosaic" if rng.random() < 0.7 else None, castes=rng.choice([1, 2, 3]))
            x = json.loads(full3(g))
            if (h + i) % 5 == 0 and x["castes"]:
                x["castes"][0]["fade"] = 99
            if family(g) == "mosaic" and rng.random() < 0.4:
                x["castes"][0]["note"] = "Search the least seen areas first and leave reported sites to others."
            gs.append(x)
        return "Reasoning.\n" + json.dumps({"genomes": gs})


class SynthCtx:
    """A line context with the synthetic score and the scripted model (tests, fingerprints, dry budgets)."""

    def __init__(self, phase, method, regime, line, model=None):
        self.phase, self.method, self.regime, self.line = phase, method, regime, line
        self.model = model or ScriptedModel3()
        self.diag, self.calls = {}, []
        self._rng = {}

    def seed(self, j):
        return pool_seed(self.phase, self.regime, self.line, j)

    def rng(self, name):
        return self._rng.setdefault(name, method_rng(self.phase, f"{self.method}/{name}", self.regime, self.line))

    def run(self, items, gen):
        out = []
        for g, seeds in items:
            sc = [synthetic3(self.regime, g, s) for s in seeds]
            out.append({"scores": [x[0] for x in sc], "effs": [x[1] for x in sc],
                        "diag": {"rescued": float(np.mean([x[0] for x in sc])), "per_world": [{} for _ in seeds]}})
        return out

    def diag_per_world(self, i):
        d = self.diag.get(i) or {}
        return d.get("per_world") or [{}]

    def ask(self, kind, prompt, gen, attempt):
        self.calls.append((kind, gen, attempt, hashlib.sha256(prompt.encode()).hexdigest()))
        return self.model(kind, prompt)

    def ask_many(self, jobs, gen, attempt=0):
        return {k: self.ask(kind, p, gen, attempt) for k, (kind, p) in sorted(jobs.items(), key=lambda kv: str(kv[0]))}


def fingerprint3(method: str, regimes=("K1", "K2", "K3", "Z"), lines=(0, 1)) -> str:
    """Hash of every evaluation (key, worlds, fitness), every operator prompt and the winner of the method's lines on
    the synthetic context with the scripted model."""
    h = hashlib.sha256()
    for r in regimes:
        for ln in lines:
            ctx = SynthCtx("fp3", method, r, ln)
            hist = run_method3(method, ctx, new_history3(method, r, ln, "fp3"))
            for e in hist["evals"]:
                h.update(f"{e['key']}|{sorted(e['scores'].items())}|{e['fitness']:.6f}".encode())
            for c in sorted(ctx.calls):
                h.update(str(c).encode())
            h.update(json.dumps(hist["winner"], sort_keys=True, default=str).encode())
            h.update(str(hist["used"]).encode())
    return h.hexdigest()[:16]
