"""Round 14, experiment X-2 (registrations/prereg_r14_x2.md): one frozen NatureSwarm for RescueEnv, and the variants
of its sensitivity sweep. A new module; no existing design, world or script is changed.

The frozen configuration (Methods M2 of the manuscript: relay between neighbours, another drone's report fades after 10
time steps, the call for a second drone; where a coordinator is available, the switch with its three thresholds):

  frozen        NatureSwarm without a coordinator: the existing design mosaic-11101-con-f10 (the map of searched cells,
                the status of other drones, reports of empty sites and the call for a second drone on; records pass to
                radio neighbours only; other drones' reports are no longer offered once they are more than 10 time
                steps old), built through the evolution study's own code path (rescueenv/mosaic_adapt.py make_con_f10).
                It is the same design at every team size.
  frozen-coord  NatureSwarm with a coordinator: the team starts under the coordinator; the base tells every drone it
                reaches to decide for itself once 9 or more idle drones await orders or half of the orders of its last
                reply cannot be used; a drone that hears nothing from the base for 6 time steps switches on its own;
                no drone switches back (the rules of mosaic-adapt-v1, rescueenv/mosaic_adapt.py, used unchanged). After
                the switch a drone runs `frozen` at every team size. mosaic-adapt-v1 itself used whole-network relay
                without fading in teams of 8 or fewer, which is why the frozen configuration needs this class.

Why a class and not AdaptSpec(small_relay="contact", small_fade=10): with relay between neighbours, mosaic_adapt's
classes merge the map of searched cells of radio neighbours into every drone, also into drones that still follow the
coordinator (its docstring says so; it never mattered in the registered conditions of that study, where teams with
neighbour relay switched as a whole at time step 0). With 8 drones under the coordinator this would change the
coordinator's stage. _CoordOnly keeps the maps of drones in coordinator mode untouched, as rescueenv/adapt_v2.py does,
so that a team in which no drone has switched makes exactly the coordinator's calls, and a team in which every drone
switched at time step 0 makes exactly the calls of `frozen` (tests/test_r14_x2.py).

Sensitivity variants (one parameter moved, everything else as frozen):
  fading           5, 10 (frozen), 20 time steps, and never (mosaic-11101-con-f0, the setting of the earlier scale study)
  idle threshold   5, 9 (frozen), 17 idle drones awaiting orders
  silence          3, 6 (frozen), 12 time steps without a message from the base
"""
from __future__ import annotations

import dataclasses
import functools
from types import SimpleNamespace

from . import evo_regimes as E
from . import mosaic_adapt as MA
from . import roost as RR
from . import router_obs as RO
from . import span as SP
from .missions import ALL_MISSIONS

RELAY, FADE = "contact", 10                    # relay between neighbours; fading after 10 time steps
SCALE_ORDERS, SILENCE, FAIL_SHARE = 9, 6, 0.5  # the switch thresholds of Methods M2
FROZEN = "mosaic-11101-con-f10"                # the frozen NatureSwarm without a coordinator (existing design key)
FROZEN_COORD = "natureswarm-frozen-coord"
FADES = (5, 10, 20)
IDLE = (5, 9, 17)
SILENT = (3, 6, 12)


# ----------------------------------------------------------------------------- NatureSwarm without a coordinator
def genome(fade: int = FADE) -> dict:
    """The genome of NatureSwarm with relay between neighbours and the given fading (0 = reports never fade)."""
    return dict(E.NAMED["mosaic"], mos_relay=RELAY, mos_fade=fade)


def key(fade: int = FADE) -> str:
    return E.key(genome(fade))


def make_swarm_cfg(cfg, engine, seed: int, fade: int = FADE):
    """NatureSwarm without a coordinator on a standard mission config or a district-world config. With fade = 10 this
    is rescueenv/mosaic_adapt.py make_con_f10, with fade = 0 the earlier scale study's mosaic-11101-con-f0; both through
    the evolution study's code path (rescueenv/evo_regimes.py org_and_spec and its classes)."""
    _, org, spec = E.org_and_spec(genome(fade))
    if getattr(cfg, "districts", 0):
        return E.span_classes(cfg.districts).Mosaic(cfg, org, engine, seed, spec)
    return E.MosaicRescue(cfg, org, engine, seed, spec)


def make_swarm(mission: str, engine, seed: int, fade: int = FADE):
    return make_swarm_cfg(ALL_MISSIONS[mission], engine, seed, fade)


def make_swarm_span(world: str, n: int, engine, seed: int, fade: int = FADE):
    return make_swarm_cfg(SP.span_config(world, n), engine, seed, fade)


# ----------------------------------------------------------------------------- NatureSwarm with a coordinator
def coord_spec(scale_orders: int = SCALE_ORDERS, silence: int = SILENCE, fade: int = FADE,
               fail_share: float = FAIL_SHARE) -> MA.AdaptSpec:
    """The switch of mosaic-adapt-v1 with the frozen relay and fading at every team size (large_team = 0, so
    mosaic_adapt.modules returns the same pair for every team)."""
    return MA.AdaptSpec(silence=silence, fail_share=fail_share, scale_orders=scale_orders, large_team=0,
                        large_relay=RELAY, large_fade=fade, small_relay=RELAY, small_fade=fade, base="roost-v1")


SPEC = coord_spec()


class _CoordOnly:
    """On top of mosaic_adapt._Adapt: a drone that still follows the coordinator does not take its radio neighbours'
    map of searched cells (the three lines of rescueenv/adapt_v2.py). Drones that decide for themselves take the maps
    of all radio neighbours, whatever those neighbours' mode."""

    def channels(self, t: int):
        if self.spec.relay != "contact":
            return super().channels(t)
        keep = {d.aid: d.seen.copy() for d in self.drones if d.alive and self.dmode.get(d.aid) == "central"}
        super().channels(t)
        for aid, seen in keep.items():
            if self.dmode.get(aid) == "central":
                self.drones[aid].seen[...] = seen


class FrozenCoordRescue(_CoordOnly, MA._Adapt, E._Mosaic, RO.ObsRouterRescue):
    """natureswarm-frozen-coord on the standard missions."""


@functools.lru_cache(maxsize=None)
def span_class(D: int):
    """natureswarm-frozen-coord in the D-district world: the observable router cloned onto the district classes exactly
    as rescueenv/mosaic_adapt.py span_class does, then the same mixins with _CoordOnly on top."""
    C = SP.classes(D)
    P = C.geo.patch()
    M, Base, Rescue, Roost0, RoostB, Roost, Fix0, Fix, Real0, RealB, Real, Router0, Router = C.all
    RRns = SimpleNamespace(RoostRescue=RoostB, ORGS=RR.ORGS, VERSIONS=RR.VERSIONS)
    RTns = SimpleNamespace(RouterRescue=Router0)
    Obs0 = SP.clone_class(RO.ObsRouterRescue, (Router0,), SP._glob(RO, dict(P, RR=RRns, RT=RTns, RescueMission=Base)))
    Obs = SP.clone_class(SP._SpanText, (Obs0,), SP._glob(SP, P), "SpanObsRouter")
    return type("SpanFrozenCoord", (_CoordOnly, MA._Adapt, E._Mosaic, Obs), {})


def make_coord(mission: str, engine, seed: int, spec: MA.AdaptSpec = SPEC) -> FrozenCoordRescue:
    return FrozenCoordRescue(ALL_MISSIONS[mission], engine, seed, spec)


def make_coord_span(world: str, n: int, engine, seed: int, spec: MA.AdaptSpec = SPEC):
    cfg = SP.span_config(world, n)
    return span_class(cfg.districts)(cfg, engine, seed, spec)


# ----------------------------------------------------------------------------- what a variant reduces to
def reduces_to(n_drones: int, scale_orders: int) -> str:
    """What natureswarm-frozen-coord does at the first time step in a world where every drone starts idle and in
    contact with its base (every registered condition): 'swarm' if the base announces the switch at once (the idle
    drones awaiting orders reach the threshold), else 'coordinator' (the team stays under the coordinator until another
    signal fires). With 'swarm' the episode makes exactly the calls of `frozen`, whatever the silence threshold."""
    return "swarm" if n_drones >= scale_orders else "coordinator"
