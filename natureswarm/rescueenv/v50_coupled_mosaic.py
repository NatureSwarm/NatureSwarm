"""v50 S6 'mosaic-coupled-districts' (registrations/prereg_v50_mosaic-coupled-districts.md).

Builds, in the coupled-districts worlds of rescueenv/coupled.py, the two Mosaic variants the coupled study did not run:

  adaptive               the adaptive Mosaic (rescueenv/mosaic_adapt.py, 'mosaic-adapt-v1', the Mosaic of this study's
                         primary tests), inside the coupled-world mixin of rescueenv/coupled.py
  mosaic-11101-con-f10   neighbour-only Mosaic with 10-tick fading through the evolution study's own code path
                         (rescueenv/mosaic_adapt.py make_con_f10), inside the same mixin; used for the identity test
                         only (with 32 or 64 drones and every drone connected to the base, 'adaptive' hands the team to
                         Mosaic at tick 0 and makes exactly this design's calls)
  centre-tool            the coordinator with the planner tool (rescueenv/centre_plus.py tool_class), inside the mixin,
                         exactly as scripts/nc_coupled_tool_run.py make_tool()

Every other design is rescueenv/coupled.py make() unchanged. Nothing here edits an existing file or changes a world, a
prompt or a design; the module only composes classes that exist.
"""
from __future__ import annotations

from . import centre_plus as CP
from . import coupled as CW
from . import evo_regimes as E
from . import mosaic_adapt as MA

ADAPT = "adaptive"
CON_F10 = MA.CON_F10                  # 'mosaic-11101-con-f10'
TOOL = CP.TOOL_DESIGN                 # 'centre-tool'
DESIGNS = [CW.RAW, TOOL, CW.THR, CW.MCON, ADAPT]          # the five arms with a language model
PLANNERS = [CW.PLAN, CW.DPLAN]                            # no model
SEEDS = [5010, 5011, 5012, 5013, 5014]                    # held out
DEV_SEEDS = [5095, 5096]                                  # development only (pilot)


class _CoupledAdapt(CW._Coupled):
    """The coupled-world mixin for a class whose constructor is (cfg, engine, seed, aspec) (mosaic_adapt.span_class)."""

    def __init__(self, cfg, engine, seed, aspec):
        super(CW._Coupled, self).__init__(cfg, engine, seed, aspec)
        self.couple_log = CW.couple(self)
        self.credits = {}


_CLASSES = {}


def adapt_class(D: int):
    if D not in _CLASSES:
        _CLASSES[D] = type("CoupledSpanAdapt", (_CoupledAdapt, MA.span_class(D)), {})
    return _CLASSES[D]


def make_adaptive(kind: str, n: int, engine, seed: int, c: float):
    cfg = CW.coupled_config(kind, n, c)
    return adapt_class(cfg.districts)(cfg, engine, seed, MA.get_spec(MA.NAME))


def make_con_f10(kind: str, n: int, engine, seed: int, c: float):
    cfg = CW.coupled_config(kind, n, c)
    _, org, spec = E.org_and_spec(MA.con_f10_genome())
    return CW.coupled_class(E.span_classes(cfg.districts).Mosaic)(cfg, org, engine, seed, spec)


def make_tool(kind: str, n: int, engine, seed: int, c: float):
    cfg = CW.coupled_config(kind, n, c)
    return CW.coupled_class(CP.tool_class(cfg.districts))(cfg, CP.TOOL_ORG, engine, seed)


def make(kind: str, n: int, design: str, engine, seed: int, c: float):
    if design == ADAPT:
        return make_adaptive(kind, n, engine, seed, c)
    if design == CON_F10:
        return make_con_f10(kind, n, engine, seed, c)
    if design == TOOL:
        return make_tool(kind, n, engine, seed, c)
    return CW.make(kind, n, design, engine, seed, c)
