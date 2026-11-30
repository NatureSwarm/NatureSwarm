"""The designs of the paper under the paper's names, and one builder per test bed.

The environments keep the code names of the research repository (``hierarchy`` for the coordinator, ``roost`` and
``mosaic`` for NatureSwarm, ``threshold2-v2`` for the corrected response-threshold drones, ...), because the prompts,
the random streams and the stored results depend on that code and it must not change. This module is the only place
that translates: ``DESIGNS`` lists every design under its paper name with the code that runs it, and the three
builders return a mission object whose ``run()`` plays one episode::

    from natureswarm import designs, make_engine
    engine = make_engine("classic", seed=0, env="rescueenv")
    mission = designs.make_rescue("natureswarm", engine, seed=0, mission="rescue-basefail")
    result = mission.run()            # {"score": fraction of victims rescued, ...}

A builder calls the constructor that the corresponding study of the paper called, so an episode built here is the
episode of the paper for the same model, seed and settings (``tests/test_designs.py`` checks this against the
studies' own builders). A name that is not in ``DESIGNS`` is passed through as a code name, so every variant of the
research code stays reachable.
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass

from .natureenv import common as _ncommon
from .natureenv import fixes as _nfixes
from .natureenv import missions as _nmissions
from .natureenv import realtime as _nrt
from .natureenv import roost as _nroost
from .natureenv import router as _nrouter
from .rescueenv import centre_batched as _batched
from .rescueenv import centre_cadence as _cadence
from .rescueenv import centre_plus as _centre
from .rescueenv import coupled as _coupled
from .rescueenv import evo_regimes as _evo
from .rescueenv import fixes as _rfixes
from .rescueenv import frontier_span as _frontier
from .rescueenv import missions as _rmissions
from .rescueenv import mosaic_adapt as _adapt
from .rescueenv import orgs as _rorgs
from .rescueenv import planner_std as _planner
from .rescueenv import realtime as _rrt
from .rescueenv import realtime_crossing as _crossing
from .rescueenv import roost as _rroost
from .rescueenv import router as _rrouter
from .rescueenv import span as _span
from .rescueenv import v50_coupled_mosaic as _coupled_ns
from .textenv import team as _team

TEAM_WIDE = "natureswarm"
NEIGHBOUR = "natureswarm-neighbour"
NEIGHBOUR_FADE = "natureswarm-neighbour-fade10"
ADAPTIVE = "natureswarm-adaptive"


@dataclass(frozen=True)
class Design:
    name: str            # the name used on the command line and in result files
    label: str           # the name used in the paper
    source: str          # the natural collective or the engineering idea behind it
    summary: str         # whom an agent hears from and who decides
    natureenv: str = ""  # code name in NatureEnv ("" = the design does not exist there)
    mission: str = ""    # code name in the single-base RescueEnv missions (8 drones)
    districts: str = ""  # code name in the district worlds of RescueEnv (8 to 1,024 drones)
    text: str = ""       # code name in the text task


DESIGNS = {d.name: d for d in [
    Design("coordinator", "coordinator", "central control",
           "one agent reads every report and gives every order; the baseline of every comparison",
           natureenv="hierarchy", mission="hierarchy", districts="hierarchy", text="coordinator"),
    Design("solitary", "solitary agents", "no coordination",
           "every agent works from what it sees itself",
           natureenv="solitary", mission="solitary", districts="solitary", text="solitary"),
    Design("broadcast", "broadcast", "open channel",
           "every agent can post a short message that all agents connected to it read",
           natureenv="broadcast", mission="broadcast", districts="broadcast"),
    Design("bee", "bee", "honeybee swarms (waggle dance, quorum, stop signal)",
           "agents advertise finds at the nest or base, graded by quality; recruits inspect for themselves",
           natureenv="bee", mission="bee", districts="bee"),
    Design("ant", "ant", "ant colonies (pheromone trails)",
           "agents leave marks in the environment that are reinforced by use and evaporate",
           natureenv="ant", mission="ant"),
    Design("flock", "flock", "bird flocks (alignment with nearest neighbours)",
           "an agent sees only what its nearest neighbours are doing",
           natureenv="flock", mission="flock", districts="flock"),
    Design("response-threshold", "response-threshold drones", "division of labour in social insects",
           "a drone takes a task when the posted need for it passes the drone's own threshold (corrected form, used "
           "from the span-of-control study on)", mission="threshold2-v2", districts="threshold2-v2"),
    Design("response-threshold-original", "response-threshold drones (original)", "division of labour in social insects",
           "the first build, used in the first RescueEnv grid and the robustness missions", mission="threshold"),
    Design("wolf", "wolf", "wolf packs (roles in cooperative hunting)",
           "drones hunt in pairs that share positions and finds; the lead chooses, the flank joins at trapped victims",
           mission="wolf", districts="wolf"),
    Design("school", "school", "fish schools (quorum response)",
           "a drone joins a move once two neighbours make it and never enters the danger zone alone", mission="school"),
    Design("slime", "slime", "slime moulds (adaptive transport network)",
           "links to victim sites thicken with the flow of drones and wither without it", mission="slime"),
    Design("firefly", "firefly", "fireflies (synchronized flashing)",
           "radios wake at the same moment every few time steps; each drone may send a few reports", mission="firefly"),
    Design("shared-board", "message board", "pooling without central decisions",
           "every agent reads every report and decides for itself", natureenv="board", text="board"),
    Design(TEAM_WIDE, "NatureSwarm, network-wide sharing", "bird roosts, honeybees, ant trails, wolf pairs (combined)",
           "every agent carries a record of the team's reports and merges it with every agent it can reach by radio, "
           "directly or through others; each agent decides for itself",
           natureenv="roost-v3", mission="roost-v1", districts="roost-v1"),
    Design(NEIGHBOUR, "NatureSwarm, neighbour sharing", "as NatureSwarm; local signalling",
           "records pass only between drones in radio range, one hop per time step",
           mission="mosaic-11101-con-f0", districts="mosaic-11101-con-f0"),
    Design(NEIGHBOUR_FADE, "NatureSwarm, neighbour sharing, reports fade after 10 time steps",
           "as NatureSwarm; local signalling and evaporation",
           "neighbour sharing; a site reported by others is dropped once its newest report is 10 time steps old",
           mission="mosaic-11101-con-f10", districts="mosaic-11101-con-f10"),
    Design(ADAPTIVE, "NatureSwarm with a coordinator (earlier setting)", "hand-over from central to local control",
           "starts under the coordinator and hands over when 9 or more idle drones await orders, when half the "
           "orders cannot be read, or, drone by drone, after 6 time steps without a message from the base",
           mission="mosaic-adapt-v1", districts="mosaic-adapt-v1"),
    Design("two-level-coordinator", "two-level coordinator", "hierarchy",
           "group coordinators under a top coordinator", mission="hierarchy2", districts="hierarchy2"),
    Design("three-level-coordinator", "three-level coordinator", "hierarchy",
           "district coordinators, cluster coordinators of eight districts and a top coordinator",
           districts="hierarchy3"),
    Design("matched-coordinator", "coordinator with district options and one-step decisions", "central control",
           "the coordinator given the drones' district option lists and a decision at every time step",
           districts="centre-local1"),
    Design("state-table-coordinator", "state-table coordinator", "central control with bookkeeping",
           "the coordinator reads a table of victim sites, search areas and idle drones instead of raw reports",
           districts="centre-table"),
    Design("per-district-coordinator", "per-district coordinator", "central control, one call per district",
           "one coordinator call per district reads that district's table and a summary of the others",
           districts="centre-shard"),
    Design("planner-tool-coordinator", "coordinator with the planner tool", "central control with a tool",
           "the state-table coordinator also receives a greedy planner's assignments to keep or change",
           districts="centre-tool"),
    Design("batched-coordinator", "batched coordinator", "central control, batches of eight",
           "the coordinator is called once per batch of at most eight idle drones", districts="centre-batched"),
    Design("greedy-planner", "greedy planner", "a fixed rule, no language model",
           "the nearest idle drone goes to each site that still needs drones; the rest search",
           mission="centre-greedy", districts="centre-greedy"),
    Design("district-planner", "district-bound planner", "a fixed rule, no language model",
           "the greedy planner restricted to each drone's own district", districts="centre-greedy-district"),
    Design("neighbour-exchange", "neighbour exchange", "local exchange",
           "documents pass two steps along the ring before each agent answers its own case", text="neighbour"),
    Design("evidence-threshold", "evidence-threshold agents", "response thresholds",
           "an agent answers when its own reliable evidence settles the case and otherwise reads farther",
           text="threshold"),
    Design("per-case-coordinator", "coordinator called once per case", "central control",
           "one call per case reads the six documents of that case", text="percase"),
]}
ALIASES = {"natureswarm-team-wide": TEAM_WIDE, "team-wide": TEAM_WIDE, "neighbour-only": NEIGHBOUR,
           "adaptive": ADAPTIVE, "threshold": "response-threshold", "board": "shared-board",
           "planner": "greedy-planner", "planner-tool": "planner-tool-coordinator"}


def resolve(name: str) -> str:
    """The canonical paper name of a design, or the name itself if it is a code name."""
    return ALIASES.get(name, name)


def label(name: str) -> str:
    d = DESIGNS.get(resolve(name))
    if d:
        return d.label
    return describe_variant(name) if _VARIANT.match(name) else name


def available(test_bed: str) -> list:
    """Paper names of the designs that run in a test bed: natureenv, mission, districts or text."""
    return [d.name for d in DESIGNS.values() if getattr(d, test_bed)]


def _code(name: str, test_bed: str) -> str:
    name = resolve(name)
    if name in DESIGNS:
        code = getattr(DESIGNS[name], test_bed)
        if not code:
            raise ValueError(f"the design '{name}' does not run in this test bed ({test_bed}); "
                             f"designs that do: {', '.join(available(test_bed))}")
        return code
    return name


# ----------------------------------------------------------------------------- NatureSwarm with modules removed
# The modules that the paper's module-removal study switched off one at a time (Supplementary Note 8). In the code a
# NatureSwarm variant is named mosaic-<searched><status><empty><majority><second>-<relay>-f<fade>: five module bits,
# "net" (relay across the whole radio network) or "con" (relay between radio neighbours only), and the number of time
# steps after which another drone's report stops being offered (0: never).
@dataclass(frozen=True)
class Module:
    name: str            # the name used on the command line (natureswarm run rescue --without NAME)
    label: str           # what the paper calls the module
    source: str          # what the module borrows from nature
    summary: str         # what a drone loses when the module is off


MODULES = {m.name: m for m in [
    Module("searched-cells", "the record of searched cells", "part of the record that every drone carries (communal "
           "roosts as information centres)",
           "records no longer carry the cells each drone has searched, so drones cannot tell which cells are unseen"),
    Module("status", "what other drones are doing", "part of the record that every drone carries (communal roosts as "
           "information centres)",
           "records no longer carry what each drone is doing, so a drone cannot see how many others head to a site"),
    Module("empty-sites", "sites found empty", "stop signals of honeybees and evaporating trails: a newer report "
           "replaces an older one",
           "a drone that finds a site empty no longer stops the recruitment of others to it"),
    Module("second-drone", "calls for a second drone", "wolves need several hunters for large prey",
           "a drone waiting at a trapped victim no longer calls a second drone"),
    Module("neighbour-relay", "neighbour sharing", "each starling tracks its six or seven nearest neighbours",
           "records merge across the whole radio network again (the network-wide sharing)"),
    Module("fading", "fading", "the trail pheromones of ants evaporate",
           "another drone's report is offered for as long as the mission lasts"),
]}
_BIT = {"searched-cells": 0, "status": 1, "empty-sites": 2, "second-drone": 4}
_GENES = ("mos_coverage", "mos_status", "mos_verify", "mos_majority", "mos_pairing")
_VARIANT = re.compile(r"^mosaic-[01]{5}-(con|net)-f\d+$")
_BASES = {TEAM_WIDE: ("11101", "net", 0), NEIGHBOUR: ("11101", "con", 0), NEIGHBOUR_FADE: ("11101", "con", 10)}


def without(design: str, modules) -> str:
    """The code name of a NatureSwarm design with modules switched off, for ``run_rescue`` and ``make_rescue``.

    ``design`` is NatureSwarm with network-wide sharing, with neighbour sharing, or with neighbour sharing and fading;
    ``modules`` are names of ``MODULES``. ``without("natureswarm-neighbour-fade10", ["searched-cells"])`` is the first
    arm of the paper's study with 128 drones, ``mosaic-01101-con-f10``.
    """
    name = resolve(design)
    if name not in _BASES:
        raise ValueError(f"modules can be removed from {', '.join(_BASES)}, not from '{design}'")
    bits, relay, fade = _BASES[name]
    bits = list(bits)
    for m in modules:
        if m not in MODULES:
            raise ValueError(f"unknown module '{m}'; modules: {', '.join(MODULES)}")
        if m == "neighbour-relay":
            if relay != "con":
                raise ValueError("NatureSwarm, network-wide sharing has no neighbour sharing to remove")
            relay = "net"
        elif m == "fading":
            if not fade:
                raise ValueError(f"'{name}' has no fading to remove; use {NEIGHBOUR_FADE}")
            fade = 0
        else:
            bits[_BIT[m]] = "0"
    return f"mosaic-{''.join(bits)}-{relay}-f{fade}"


def describe_variant(code: str) -> str:
    """A NatureSwarm variant's code name in the paper's words."""
    _, bits, relay, fade = code.split("-")
    off = [MODULES[m].label for m, i in _BIT.items() if bits[i] == "0"]
    base = "NatureSwarm, network-wide sharing" if relay == "net" else "NatureSwarm, neighbour sharing"
    if int(fade[1:]):
        base += f", reports fade after {int(fade[1:])} time steps"
    return base + (", without " + " and ".join(off) if off else "")


def _variant(code: str, cfg, engine, seed: int):
    """A NatureSwarm variant by its module switches, built as the module-removal study built its arms."""
    _, bits, relay, fade = code.split("-")
    g = dict(_evo.NAMED["mosaic"])
    g.update({k: b == "1" for k, b in zip(_GENES, bits)})
    g["mos_relay"] = {"con": "contact", "net": "network"}[relay]
    g["mos_fade"] = int(fade[1:])
    _, org, spec = _evo.org_and_spec(g)
    plain = not (isinstance(spec, _evo.MosaicSpec) and (spec.relay != "network" or spec.fade))
    if getattr(cfg, "districts", 0):
        S = _evo.span_classes(cfg.districts)
        return S.C.Roost(cfg, org, engine, seed, _evo._plain(spec)) if plain else S.Mosaic(cfg, org, engine, seed, spec)
    if plain:
        return _evo.RoostRescue(cfg, org, engine, seed, _evo._plain(spec))
    return _evo.MosaicRescue(cfg, org, engine, seed, spec)


# ----------------------------------------------------------------------------- NatureEnv
NATUREENV_MISSIONS = list(_nmissions.MISSIONS) + list(_nmissions.TARGETED)


def make_natureenv(mission: str, design: str, engine, seed: int, n_agents: int = 0, opp_engine=None):
    """One NatureEnv episode: one of the 24 missions, a targeted mission or one of the eight harder held-out
    missions (Supplementary Note 17), run by a design."""
    code = _code(design, "natureenv")
    if mission in _nmissions.HARD:
        if code in _nroost.VERSIONS:              # NatureSwarm, network-wide sharing keeps its own mission classes
            return _nmissions.make_hard(mission, code, engine, seed, opp_engine=opp_engine, n_agents=n_agents)
        if code not in _ncommon.ORGS:
            raise ValueError(f"the harder missions ran with the six first designs and NatureSwarm with network-wide sharing, not '{design}'")
        return _nmissions.make_hard(mission, _ncommon.ORGS[code], engine, seed, opp_engine=opp_engine, n_agents=n_agents)
    if code in _nroost.VERSIONS:
        return _nroost.make(mission, code, engine, seed, opp_engine=opp_engine, n_agents=n_agents)
    if code in _nfixes.VERSIONS:
        return _nfixes.make(mission, code, engine, seed, opp_engine=opp_engine, n_agents=n_agents)
    if code in _nrouter.VERSIONS:
        return _nrouter.make(mission, code, engine, seed, opp_engine=opp_engine, n_agents=n_agents)
    if code not in _ncommon.ORGS:
        raise ValueError(f"unknown NatureEnv design '{design}'")
    return _nmissions.make(mission, _ncommon.ORGS[code], engine, seed, opp_engine=opp_engine, n_agents=n_agents)


def natureenv_family(mission: str) -> str:
    return _nmissions.spec(mission)[0]


# ----------------------------------------------------------------------------- RescueEnv
RESCUE_MISSIONS = list(_rmissions.ALL_MISSIONS)
WORLDS = list(_span.WORLDS)                    # simple (clustered victims), complex (wildfire, trapped, late victims)
DISTRICT_SIZES = [8, 16, 32, 64, 128, 256, 512, 1024]
_DISTRICT_KINDS = ("solitary", "bee", "hierarchy", "flock", "broadcast")   # kinds the district worlds' base class runs


def _neighbour(cfg, engine, seed: int, fade: bool):
    """NatureSwarm with neighbour sharing, through the code path of the study that ran it."""
    if fade:
        return _adapt.make_con_f10(cfg, engine, seed)
    org = _rorgs.RescueOrg(_coupled.MCON, "roost")
    if getattr(cfg, "districts", 0):
        return _evo.span_classes(cfg.districts).Mosaic(cfg, org, engine, seed, _coupled.contact_spec())
    return _evo.MosaicRescue(cfg, org, engine, seed, _coupled.contact_spec())


def _make_mission(code: str, mission: str, engine, seed: int, n_drones: int):
    cfg = _rmissions.ALL_MISSIONS[mission]
    if n_drones:
        cfg = dataclasses.replace(cfg, n_drones=n_drones)
    if code in _rroost.VERSIONS:
        return _rroost.RoostRescue(cfg, _rroost.ORGS[code], engine, seed, _rroost.VERSIONS[code])
    if code in _rfixes.VERSIONS:
        return _rfixes.FixRescue(cfg, _rfixes.ORGS[code], engine, seed, _rfixes.VERSIONS[code])
    if code in (_coupled.MCON, _adapt.CON_F10):
        return _neighbour(cfg, engine, seed, fade=code == _adapt.CON_F10)
    if code in _adapt.VERSIONS:
        return _adapt.AdaptRescue(cfg, engine, seed, _adapt.get_spec(code))
    if code == "hierarchy2":
        return _rrt.RealRescue(cfg, _rrt.ORGS["hierarchy2"], engine, seed)
    if code == "centre-greedy":
        return _planner.StdPlanner(cfg, _planner.ORG, engine, seed)
    if code.startswith("router"):
        return _rrouter.RouterRescue(cfg, engine, seed, _rrouter.get_spec(code))
    if _VARIANT.match(code):
        return _variant(code, cfg, engine, seed)
    if code not in _rorgs.ORGS:
        raise ValueError(f"unknown RescueEnv design '{code}' for a single-base mission")
    return _rmissions.RescueMission(cfg, _rorgs.ORGS[code], engine, seed)


def _make_districts(code: str, world: str, n: int, engine, seed: int, coupling: float):
    if world not in _span.WORLDS:
        raise ValueError(f"world must be one of {WORLDS}")
    if n % _span.PER_DISTRICT or n // _span.PER_DISTRICT not in _span.LAYOUT:
        raise ValueError(f"district worlds have {DISTRICT_SIZES} drones (districts of eight)")
    if coupling:
        if n not in _coupled.SIZES:
            raise ValueError(f"coupled districts were built for {_coupled.SIZES} drones")
        code = {"mosaic-adapt-v1": _coupled_ns.ADAPT}.get(code, code)
        return _coupled_ns.make(world, n, code, engine, seed, coupling)
    cfg = _span.span_config(world, n)
    if code in (_coupled.MCON, _adapt.CON_F10):
        return _neighbour(cfg, engine, seed, fade=code == _adapt.CON_F10)
    if code in _adapt.VERSIONS:
        return _adapt.make_span_cfg(cfg, code, engine, seed)
    if code in _centre.DESIGNS:
        return _centre.make_cfg(cfg, code, engine, seed)
    if code == _centre.TOOL_DESIGN:
        return _centre.make_tool_cfg(cfg, engine, seed)
    if code == _coupled.DPLAN:
        return _coupled.district_greedy_class(cfg.districts)(cfg, _centre.ORGS[_coupled.PLAN], engine, seed)
    if code == _cadence.DESIGN:
        return _cadence.make(world, n, engine, seed)
    if code == "centre-batched":
        return _batched.make(world, n, engine, seed)
    if code == _frontier.THREE:
        return _frontier.make_h3(world, n, engine, seed)
    if code == "wolf":
        return _evo.span_classes(cfg.districts).Wolf(cfg, _rorgs.ORGS["wolf"], engine, seed)
    if _VARIANT.match(code):
        return _variant(code, cfg, engine, seed)
    org = _rorgs.ORGS.get(code)
    if org is not None and code not in _DISTRICT_KINDS and org.kind in _DISTRICT_KINDS:
        return _span.classes(cfg.districts).Rescue(cfg, org, engine, seed)      # a registered variant of such a kind
    return _span.make_cfg(cfg, code, engine, seed)


def make_rescue(design: str, engine, seed: int, mission: str = "", world: str = "", n_drones: int = 0,
                coupling: float = 0.0):
    """One RescueEnv episode.

    Give ``mission`` for a single-base mission of eight drones (``RESCUE_MISSIONS``, for example ``rescue-basefail``,
    the silent base), or ``world`` ("simple" or "complex") and ``n_drones`` (8 to 1,024, districts of eight) for a
    district world. ``coupling`` (0.25, 0.5 or 0.75; 32 or 64 drones) moves that share of each district's victims into
    a hotspot district, so that work crosses districts.
    """
    if bool(mission) == bool(world):
        raise ValueError("give either mission=... (single base, 8 drones) or world=... and n_drones=... (districts)")
    if mission:
        if coupling:
            raise ValueError("coupling applies to district worlds")
        return _make_mission(_code(design, "mission"), mission, engine, seed, n_drones)
    return _make_districts(_code(design, "districts"), world, n_drones or 8, engine, seed, coupling)


# ----------------------------------------------------------------------------- RescueEnv in simulated time
REALTIME_DESIGNS = {"coordinator": _crossing.FLAT, "two-level-coordinator": _crossing.SCALED,
                    NEIGHBOUR_FADE: _crossing.MOSAIC_CF, "response-threshold": _crossing.THRESHOLD2}
REALTIME_WORLDS = list(_crossing.WORLDS)       # clustered, wildfire (one area, one base, 18 victims)
REALTIME_SIZES = list(_crossing.SIZES)
LINK_DESIGNS = {"solitary": "solitary", "bee": "bee", "ant": "ant", "flock": "flock", "coordinator": "hierarchy",
                "two-level-coordinator": "hierarchy2", "shared-board": "board", TEAM_WIDE: "roost-v1",
                "broadcast": "broadcast", "greedy-planner": "centre-greedy"}
CONDITIONS = dict(_nrt.CONDITIONS)             # ideal (turn-based), realistic (call time and mesh radio), latency, edge


def make_rescue_realtime(design: str, engine, seed: int, world: str, n_drones: int, constraints=None):
    """One episode of the real-time study: a world of one area and one base with 16 to 256 drones, in which every
    model call occupies simulated time (``constraints``; the engine must be a ``TimedEngine`` with the same
    constraints, see ``natureswarm.make_engine``)."""
    constraints = constraints or _nrt.REALISTIC
    name = resolve(design)
    if name not in REALTIME_DESIGNS:
        raise ValueError(f"the real-time study ran {', '.join(REALTIME_DESIGNS)}")
    return _crossing.make(_crossing.mission_name(world, n_drones), REALTIME_DESIGNS[name], engine, seed, constraints)


def make_rescue_links(design: str, engine, seed: int, mission: str, constraints=None):
    """One episode over slow, lossy links (the realistic-constraint study): ``mission`` is a single-base mission or
    one of rt-clustered-32, rt-clustered-64, rt-wildfire-32, rt-wildfire-64."""
    constraints = constraints or _nrt.REALISTIC
    name = resolve(design)
    if name not in LINK_DESIGNS:
        raise ValueError(f"the realistic-constraint study ran {', '.join(LINK_DESIGNS)}")
    if name == "greedy-planner":
        return _planner.make(mission, engine, seed, constraints)
    return _rrt.make(mission, LINK_DESIGNS[name], engine, seed, constraints)


# ----------------------------------------------------------------------------- text task
TEXT_DESIGNS = {d.name: d.text for d in DESIGNS.values() if d.text}
TEXT_SIZES = [4, 8, 16, 32, 64]


def text_code(design: str) -> str:
    return _code(design, "text")


def run_text(design: str, n_agents: int, instance: int, team: int, model: str, caller, clean: bool = False) -> dict:
    """One team episode of the text task (``caller``: ``natureswarm.textenv.team.Caller``)."""
    from .textenv import cases
    return _team.run_episode(cases.make_team(n_agents, instance, team, clean=clean), text_code(design), model, caller)
