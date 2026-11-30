"""[In the paper: NatureSwarm with a coordinator, an earlier setting (mosaic-adapt-v1). Names: docs/name_mapping.md]

Adaptive Mosaic for RescueEnv (P-adaptive-mosaic; pre-registered in registrations/prereg_adaptive_mosaic.md).

One frozen design, 'mosaic-adapt-v1', that chooses between the coordinator and Mosaic, and between Mosaic's relay and
fading modules, from signals the drones or the base can observe. It is assembled from existing code, used unchanged:

  rescueenv/router_obs.py  (round-3 control C1, 'router-obs') supplies the switching: the coordinator at base by default;
                           a drone that has heard nothing from the base for `silence` ticks switches to Mosaic on its
                           own; the base announces a switch to every drone it reaches when half of its last call's
                           orders could not be read ('centre') or when it must order `scale_orders` or more idle drones
                           at once ('scale'). No drone switches back.
  rescueenv/evo_regimes.py (the evolution study's _Mosaic mixin) supplies the relay and fade modules.

Rules of mosaic-adapt-v1 (all set before any held-out episode):
  scale      9 or more idle drones connected to the base and awaiting orders at one tick (router-v2 and router-obs use 64;
             9 is the span law's breakpoint for the smaller models: Gemini 2.5 Flash-Lite's coordinator already
             trailed with 8 drones and Gemini 3.1 Flash-Lite's at about 9)
  silence    6 ticks without a message from the base, per drone (router-obs)
  centre     half of the last call's orders unreadable (router-v2, router-obs)
  modules    the team size each drone is told at the start (cfg.n_drones): with more than 8 drones, Mosaic passes records
             only to radio neighbours (relay 'contact', one hop per tick) and lets other drones' reports fade after 10
             ticks, the genes of the evolution study's 64-drone winner (mosaic-11101-con-f10); with 8 or fewer, it relays
             through the whole radio network with no expiry, as hand-made Mosaic (roost-v1). The other modules are those
             of roost-v1 (coverage, status, verify and pairing on; majority off).
  no return  hold 0, as both routers. The contradicted-site switch of router-v1 is not used (it lowered the rescued
             fraction in development).

What it reduces to: with 8 or fewer drones it is router-obs with a scale threshold no 8-drone team can reach (so it makes
router-obs's calls exactly); with more drones and every drone connected to the base (the span worlds), the base
announces the switch at tick 0 and the episode makes exactly the calls of mosaic-11101-con-f10
(tests/test_mosaic_adapt.py). With contact relay, drones that are still in central mode also take the coverage of their
radio neighbours (the _Mosaic mixin merges coverage for every drone); this never happens in the registered conditions,
where a team of more than 8 drones switches as a whole at tick 0.
"""
from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass
from types import SimpleNamespace

from . import evo_regimes as E
from . import roost as RR
from . import router_obs as RO
from . import span as SP
from .missions import ALL_MISSIONS
from .orgs import RescueOrg


@dataclass(frozen=True)
class AdaptSpec:
    silence: int = 6              # ticks without a message from the base after which a drone switches (router-obs)
    fail_share: float = 0.5       # base: share of its last call's orders that could not be read
    scale_orders: int = 9         # base: idle connected drones it must order at one tick
    large_team: int = 8           # teams of more than this many drones use the large-team modules
    large_relay: str = "contact"  # relay of a large team in Mosaic mode (radio neighbours only)
    large_fade: int = 10          # others' reports older than this many ticks are not offered (large teams)
    small_relay: str = "network"  # relay of a small team (the whole radio network, as roost-v1)
    small_fade: int = 0           # no fading (small teams)
    base: str = "roost-v1"        # the Mosaic version whose other modules are used


VERSIONS = {"mosaic-adapt-v1": AdaptSpec()}
ORGS = {name: RescueOrg(name, "router") for name in VERSIONS}
NAME = "mosaic-adapt-v1"


def get_spec(name_or_spec) -> AdaptSpec:
    return name_or_spec if isinstance(name_or_spec, AdaptSpec) else VERSIONS[name_or_spec]


def modules(spec: AdaptSpec, n_drones: int) -> tuple:
    """(relay, fade) of Mosaic mode for a team of n_drones."""
    if n_drones > spec.large_team:
        return spec.large_relay, spec.large_fade
    return spec.small_relay, spec.small_fade


class _Adapt:
    """On top of _Mosaic and an observable router class: Mosaic's relay and fade act only on drones in Mosaic mode."""

    def __init__(self, cfg, engine, seed, aspec: AdaptSpec):
        super().__init__(cfg, engine, seed, aspec)
        relay, fade = modules(aspec, cfg.n_drones)
        base = RR.VERSIONS[aspec.base]
        self.aspec = aspec
        self.spec = E.MosaicSpec(**dataclasses.asdict(base), relay=relay, fade=fade)

    def system(self, d) -> str:
        if self.dmode.get(d.aid) == "roost":
            return super().system(d)                       # _Mosaic: contact text and fade note
        return super(E._Mosaic, self).system(d)            # the coordinator's drone prompt, unchanged

    def options(self, d, t: int):
        if self.dmode.get(d.aid) == "roost":
            return super().options(d, t)                   # _Mosaic: faded reports are not offered
        return super(E._Mosaic, self).options(d, t)

    def run(self) -> dict:
        res = super().run()
        res["router"]["adapt"] = {"spec": dataclasses.asdict(self.aspec), "relay": self.spec.relay,
                                  "fade": self.spec.fade}
        return res


class AdaptRescue(_Adapt, E._Mosaic, RO.ObsRouterRescue):
    """mosaic-adapt-v1 on the standard missions."""


@functools.lru_cache(maxsize=None)
def span_class(D: int):
    """mosaic-adapt-v1 in the D-district span world: router-obs cloned onto the span classes as rescueenv/span.py
    clones router-v2, then the _Mosaic and _Adapt mixins."""
    C = SP.classes(D)
    P = C.geo.patch()
    M, Base, Rescue, Roost0, RoostB, Roost, Fix0, Fix, Real0, RealB, Real, Router0, Router = C.all
    RRns = SimpleNamespace(RoostRescue=RoostB, ORGS=RR.ORGS, VERSIONS=RR.VERSIONS)
    RTns = SimpleNamespace(RouterRescue=Router0)
    Obs0 = SP.clone_class(RO.ObsRouterRescue, (Router0,), SP._glob(RO, dict(P, RR=RRns, RT=RTns, RescueMission=Base)))
    Obs = SP.clone_class(SP._SpanText, (Obs0,), SP._glob(SP, P), "SpanObsRouter")
    return type("SpanAdapt", (_Adapt, E._Mosaic, Obs), {})


def make(mission: str, spec, engine, seed: int, n_drones: int = 0) -> AdaptRescue:
    cfg = ALL_MISSIONS[mission]
    if n_drones:
        cfg = dataclasses.replace(cfg, n_drones=n_drones)
    return AdaptRescue(cfg, engine, seed, get_spec(spec))


def make_span_cfg(cfg, spec, engine, seed: int):
    return span_class(cfg.districts)(cfg, engine, seed, get_spec(spec))


def make_span(world: str, n: int, spec, engine, seed: int, base_reach: bool = True, coord_floor: int = 2000):
    return make_span_cfg(SP.span_config(world, n, base_reach, coord_floor), spec, engine, seed)


# ----------------------------------------------------------------------------- the comparators of the study
CON_F10 = "mosaic-11101-con-f10"      # the evolution study's 64-drone winner: neighbour-only relay, 10-tick fading


def con_f10_genome() -> dict:
    g = dict(E.NAMED["mosaic"], mos_relay="contact", mos_fade=10)
    assert E.key(g) == CON_F10
    return g


def make_con_f10(cfg, engine, seed: int):
    """mosaic-11101-con-f10 through the evolution study's own code path (evo_regimes.org_and_spec and its classes)."""
    _, org, spec = E.org_and_spec(con_f10_genome())
    if getattr(cfg, "districts", 0):
        return E.span_classes(cfg.districts).Mosaic(cfg, org, engine, seed, spec)
    return E.MosaicRescue(cfg, org, engine, seed, spec)
