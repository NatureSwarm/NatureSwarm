"""Evolution across regimes with every central design of the paper in the genome (round 34).

The mock referees of v78 found the genome of rescueenv/evo_regimes.py asymmetric: its central branch held only the
coordinator and the two-level coordinator, while the self-deciding branch held five channels with many variants. This
module keeps that study's regimes, seeds, selection and self-deciding branch, and gives the central side the designs the
paper tests elsewhere:

  control  central | self | switch
  levels   (central) 1 the coordinator, 2 the two-level coordinator, 3 coordinators for each district
           (rescueenv/district_coord.py; with one district, in R0 and R2, it is the coordinator itself), 4 the
           coordinator with the greedy planner as a tool (rescueenv/centre_plus.py centre-tool)
  switch   NatureSwarm with a coordinator (rescueenv/r14_x2.py natureswarm-frozen-coord): the team starts under the
           coordinator and its drones decide for themselves, as the default NatureSwarm, once nine idle drones await
           orders, half of a reply's orders cannot be used or the base is silent for six time steps

The initial population of ten holds the four central designs and the switch once each and one genome per self-deciding
channel, so that both sides start with five. Mutation: control changes with probability 0.2 (to one of the other two),
levels with probability 0.2 (to one of the other three); every other gene as in rescueenv/evo_regimes.py.

How each design is built in each regime:
  R1 (64 drones, eight districts)  district: district_coord.make_cfg; planner: centre_plus.make_tool_cfg; switch:
                                   r14_x2.make_coord_span; the others through evo_regimes.make
  R0 (rescue-clustered, 8 drones)  district: the coordinator; planner: centre_plus.tool_class(1) on the scale study's
                                   simple world with eight drones, the standard radio and reply budget (span_config(
                                   "simple", 8, base_reach=False, coord_floor=0), the configuration under which the
                                   greedy planner reproduces the standard mission exactly, tests/test_reviewer_checks.py);
                                   switch: r14_x2.make_coord
  R2 (rescue-basefail, 8 drones)   as R0; the planner's world has the base silent from time step 15 to 44 through
                                   rescueenv/events.py (event base-outage), as in X-1, since the district worlds take no
                                   base_down setting
"""
from __future__ import annotations

import dataclasses
import random

from natureswarm.natureenv.common import stable_seed

from . import evo_regimes as E
from .evo_regimes import (BEE_VARIANTS, BOOL_GENES, CHANNELS, FADES, GENERATIONS, HELDOUT_SEEDS, LINES, POP,  # noqa: F401
                          REGIME_ORDER, REGIMES, RELAYS, TRAIN_SEEDS_PER_GEN, rank, regime_config, train_seeds)

CONTROLS = ["central", "self", "switch"]
LEVELS = [1, 2, 3, 4]
LEVEL_FAMILY = {1: "coordinator", 2: "two-level", 3: "district", 4: "planner"}
CENTRAL = ("coordinator", "two-level", "district", "planner")
FAMILIES = list(CENTRAL) + ["switch", "solitary", "bee", "threshold", "wolf", "mosaic"]
FAMILY_LABEL = dict(E.FAMILY_LABEL, district="coordinators for each district", planner="planner-assisted coordinator",
                    switch="NatureSwarm with a coordinator")
GENES = E.GENES


def random_genome(rng: random.Random, control: str = None, levels: int = None, channel: str = None) -> dict:
    g = {"control": control or rng.choice(CONTROLS), "levels": levels or rng.choice(LEVELS),
         "channel": channel or rng.choice(CHANNELS), "bee": rng.choice(BEE_VARIANTS)}
    for k in BOOL_GENES:
        g[k] = rng.random() < 0.5
    g["mos_relay"] = rng.choice(RELAYS)
    g["mos_fade"] = rng.choice(FADES)
    return g


def family(g: dict) -> str:
    if g["control"] == "central":
        return LEVEL_FAMILY[g["levels"]]
    if g["control"] == "switch":
        return "switch"
    return E.family(g)


def is_central(g: dict) -> bool:
    return family(g) in CENTRAL


def uses_coordinator(g: dict) -> bool:
    return family(g) in CENTRAL or family(g) == "switch"


def relevant(g: dict) -> dict:
    f = family(g)
    if f in CENTRAL:
        return {"control": "central", "levels": g["levels"]}
    if f == "switch":
        return {"control": "switch"}
    return E.relevant(g)


def key(g: dict) -> str:
    f = family(g)
    if f in CENTRAL or f == "switch":
        return f
    return E.key(g)


def label(g_or_key) -> str:
    k = g_or_key if isinstance(g_or_key, str) else key(g_or_key)
    return FAMILY_LABEL.get(k) or E.label(k)


def mutate(g: dict, rng: random.Random) -> dict:
    g = dict(g)
    if rng.random() < 0.2:
        g["control"] = rng.choice([c for c in CONTROLS if c != g["control"]])
    if rng.random() < 0.2:
        g["levels"] = rng.choice([v for v in LEVELS if v != g["levels"]])
    if rng.random() < 0.2:
        g["channel"] = rng.choice([c for c in CHANNELS if c != g["channel"]])
    if rng.random() < 0.25:
        g["bee"] = rng.choice([b for b in BEE_VARIANTS if b != g["bee"]])
    for k in BOOL_GENES:
        if rng.random() < 0.25:
            g[k] = not g[k]
    if rng.random() < 0.25:
        g["mos_relay"] = "contact" if g["mos_relay"] == "network" else "network"
    if rng.random() < 0.35:
        i = FADES.index(g["mos_fade"]) + rng.choice((-1, 1))
        g["mos_fade"] = FADES[min(len(FADES) - 1, max(0, i))]
    return g


def next_generation(pop: list, order: list, rng: random.Random) -> list:
    """evo_regimes.next_generation with this module's mutation operator (the best half survives; the other half are
    mutants of parents picked by binary tournament on rank). Amendment: the first launch imported evo_regimes'
    next_generation, which mutates with that module's operator; see registrations/plan_r34_evo_genome.md."""
    size = len(pop)
    parents = [pop[i] for i in order[: size // 2]]
    children = []
    while len(children) < size - len(parents):
        a, b = rng.sample(range(len(parents)), 2)
        children.append(mutate(parents[min(a, b)], rng))
    return parents + children


def initial_population(rng: random.Random, size: int = 10) -> list:
    """Ten genomes: the four central designs and the switch once each, and one genome per self-deciding channel."""
    assert size == 10
    pop = [random_genome(rng, control="central", levels=lv) for lv in LEVELS]
    pop.append(random_genome(rng, control="switch"))
    pop += [random_genome(rng, control="self", channel=c) for c in CHANNELS]
    rng.shuffle(pop)
    return pop


def line_rng(regime: str, line: int) -> random.Random:
    return random.Random(stable_seed("evo-regimes2", regime, line))


def mechanisms(g: dict) -> dict:
    f = family(g)
    if f in CENTRAL or f == "switch":
        return {"central": f in CENTRAL, "family": f}
    return E.mechanisms(g)


def _silent_r2(cls):
    from . import events as EV
    return EV.with_events(cls), dataclasses.replace(EV.EVENTS["base-outage"], start=15, end=45)


def make(regime: str, g: dict, engine, seed: int):
    from . import centre_plus as CP
    from . import district_coord as DC
    from . import r14_x2 as X2
    from . import span as RS
    f = family(g)
    R = REGIMES[regime]
    if f in ("coordinator", "two-level") or f not in CENTRAL + ("switch",):
        return E.make(regime, g, engine, seed)
    if f == "district":
        if R.kind == "span":
            return DC.make_cfg(regime_config(regime), engine, seed)
        return E.make(regime, dict(g, levels=1), engine, seed)       # one district: the coordinator itself
    if f == "planner":
        if R.kind == "span":
            return CP.make_tool_cfg(regime_config(regime), engine, seed)
        cfg = RS.span_config("simple", 8, base_reach=False, coord_floor=0)
        if R.mission == "rescue-basefail":
            cls, ev = _silent_r2(CP.tool_class(1))
            return cls(cfg, CP.TOOL_ORG, engine, seed, event=ev)
        assert R.mission == "rescue-clustered", R.mission
        return CP.tool_class(1)(cfg, CP.TOOL_ORG, engine, seed)
    if R.kind == "span":                                              # switch
        return X2.make_coord_span(R.world, R.n, engine, seed)
    return X2.make_coord(R.mission, engine, seed)
