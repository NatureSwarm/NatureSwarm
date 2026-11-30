"""The registry of designs (natureswarm/designs.py): every paper name runs where it says it runs, and a builder
returns exactly the episode of the study's own constructor."""
import json

import pytest

from natureswarm import designs as D
from natureswarm.natureenv import missions as NM
from natureswarm.natureenv import roost as NR
from natureswarm.natureenv.common import ORGS as NORGS
from natureswarm.natureenv.common import DecisionEngine
from natureswarm.policies import OfflinePolicy, random_orders_policy
from natureswarm.rescueenv import centre_plus as CP
from natureswarm.rescueenv import coupled as CW
from natureswarm.rescueenv import evo_regimes as E
from natureswarm.rescueenv import fixes as FX
from natureswarm.rescueenv import frontier_span as FS
from natureswarm.rescueenv import missions as RM
from natureswarm.rescueenv import mosaic_adapt as MA
from natureswarm.rescueenv import orgs as RO
from natureswarm.rescueenv import planner_std as PS
from natureswarm.rescueenv import realtime as RT
from natureswarm.rescueenv import roost as RR
from natureswarm.rescueenv import span as RS
from natureswarm.rescueenv import v50_coupled_mosaic as V50
from natureswarm.textenv import team as TT


def eng(seed=0, policy=None):
    return DecisionEngine(None, "classic", policy=policy or random_orders_policy, base_seed=seed, max_output_tokens=700)


def same(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


# ----------------------------------------------------------------------------- the registry
def test_every_design_has_a_test_bed_and_a_paper_label():
    assert len(D.DESIGNS) >= 25
    for name, d in D.DESIGNS.items():
        assert d.name == name and d.label and d.source and d.summary
        assert d.natureenv or d.mission or d.districts or d.text, name
    assert all(v in D.DESIGNS for v in D.ALIASES.values())


def test_paper_names_map_to_the_code_names_of_the_studies():
    d = D.DESIGNS
    assert d["coordinator"].mission == d["coordinator"].districts == d["coordinator"].natureenv == "hierarchy"
    assert d["natureswarm"].mission == d["natureswarm"].districts == "roost-v1" and d["natureswarm"].natureenv == "roost-v3"
    assert d["natureswarm-neighbour"].districts == CW.MCON == "mosaic-11101-con-f0"
    assert d["natureswarm-neighbour-fade10"].districts == MA.CON_F10 == FS.MOSAIC_CF == "mosaic-11101-con-f10"
    assert d["natureswarm-adaptive"].districts == MA.NAME
    assert d["response-threshold"].districts == "threshold2-v2" and d["response-threshold-original"].mission == "threshold"
    assert d["planner-tool-coordinator"].districts == CP.TOOL_DESIGN and d["greedy-planner"].districts == "centre-greedy"
    assert d["shared-board"].natureenv == "board"
    assert D.resolve("team-wide") == "natureswarm" and D.label("adaptive") == "NatureSwarm with a coordinator (earlier setting)"
    assert D.label("roost-v2") == "roost-v2"          # a code name passes through


def test_a_design_outside_its_test_bed_is_refused_with_the_alternatives():
    with pytest.raises(ValueError, match="does not run in this test bed"):
        D.make_natureenv("nest-k4-static", "response-threshold", eng(), 0)
    with pytest.raises(ValueError, match="does not run"):
        D.make_rescue("shared-board", eng(), 0, mission="rescue-clustered")
    with pytest.raises(ValueError, match="either mission"):
        D.make_rescue("coordinator", eng(), 0)
    with pytest.raises(ValueError, match="districts of eight"):
        D.make_rescue("coordinator", eng(), 0, world="simple", n_drones=12)


# ----------------------------------------------------------------------------- every design runs where it is listed
@pytest.mark.parametrize("design", D.available("natureenv"))
def test_every_natureenv_design_runs(design):
    for mission in ("nest-k4-static", "migrate-f30"):
        r = D.make_natureenv(mission, design, eng(1, OfflinePolicy()), 1).run()
        assert 0.0 <= r["score"] <= 1.0


@pytest.mark.parametrize("design", D.available("mission"))
def test_every_single_base_design_runs(design):
    r = D.make_rescue(design, eng(2, OfflinePolicy()), 2, mission="rescue-clustered").run()
    assert 0.0 <= r["score"] <= 1.0 and r["audit"]["violations"] == 0


@pytest.mark.parametrize("design", D.available("districts"))
def test_every_district_design_runs_with_two_districts(design):
    r = D.make_rescue(design, eng(3, OfflinePolicy()), 3, world="simple", n_drones=16).run()
    assert 0.0 <= r["score"] <= 1.0 and r["audit"]["violations"] == 0


@pytest.mark.parametrize("design", list(D.TEXT_DESIGNS))
def test_every_text_design_runs(design):
    r = D.run_text(design, 4, 0, 0, "oracle", TT.Caller(None, "oracle", policy=TT.oracle_policy(0)))
    assert 0.0 <= r["accuracy"] <= 1.0 and len(r["cases"]) == 4


# ----------------------------------------------------------------------------- builders are the studies' constructors
MISSION_REFERENCE = {
    "coordinator": lambda e, s: RM.make("rescue-basefail", RO.ORGS["hierarchy"], e, s),
    "bee": lambda e, s: RM.make("rescue-basefail", RO.ORGS["bee"], e, s),
    "natureswarm": lambda e, s: RR.make("rescue-basefail", "roost-v1", e, s),
    "response-threshold": lambda e, s: FX.make("rescue-basefail", "threshold2-v2", e, s),
    "response-threshold-original": lambda e, s: RM.make("rescue-basefail", RO.ORGS["threshold"], e, s),
    "natureswarm-adaptive": lambda e, s: MA.make("rescue-basefail", MA.NAME, e, s),
    "natureswarm-neighbour-fade10": lambda e, s: MA.make_con_f10(RM.ALL_MISSIONS["rescue-basefail"], e, s),
    "two-level-coordinator": lambda e, s: RT.make("rescue-basefail", "hierarchy2", e, s),
    "greedy-planner": lambda e, s: PS.make("rescue-basefail", e, s),
}


@pytest.mark.parametrize("design", list(MISSION_REFERENCE))
def test_single_base_builder_is_the_study_constructor(design):
    a = D.make_rescue(design, eng(5), 5, mission="rescue-basefail").run()
    b = MISSION_REFERENCE[design](eng(5), 5).run()
    assert same(a, b)


DISTRICT_REFERENCE = {
    "coordinator": lambda e, s: RS.make("complex", 16, "hierarchy", e, s),
    "natureswarm": lambda e, s: RS.make("complex", 16, "roost-v1", e, s),
    "response-threshold": lambda e, s: RS.make("complex", 16, "threshold2-v2", e, s),
    "two-level-coordinator": lambda e, s: RS.make("complex", 16, "hierarchy2", e, s),
    "natureswarm-adaptive": lambda e, s: MA.make_span("complex", 16, MA.NAME, e, s),
    "natureswarm-neighbour-fade10": lambda e, s: FS.make_mosaic_cf("complex", 16, e, s),
    "natureswarm-neighbour": lambda e, s: CW.make("complex", 32, CW.MCON, e, s, c=0.25),
    "state-table-coordinator": lambda e, s: CP.make("complex", 16, "centre-table", e, s),
    "per-district-coordinator": lambda e, s: CP.make("complex", 16, "centre-shard", e, s),
    "greedy-planner": lambda e, s: CP.make("complex", 16, "centre-greedy", e, s),
    "planner-tool-coordinator": lambda e, s: CP.make_tool("complex", 16, e, s),
    "three-level-coordinator": lambda e, s: FS.make_h3("complex", 16, e, s),
    "wolf": lambda e, s: E.make("R1", E.NAMED["wolf"], e, s),
}


@pytest.mark.parametrize("design", list(DISTRICT_REFERENCE))
def test_district_builder_is_the_study_constructor(design):
    if design == "natureswarm-neighbour":
        a = D.make_rescue(design, eng(6), 6, world="complex", n_drones=32, coupling=0.25).run()
    elif design == "wolf":
        a = D.make_rescue(design, eng(6), 6, world="simple", n_drones=64).run()
    else:
        a = D.make_rescue(design, eng(6), 6, world="complex", n_drones=16).run()
    assert same(a, DISTRICT_REFERENCE[design](eng(6), 6).run())


def test_neighbour_only_natureswarm_without_fading_is_the_evolution_study_genome():
    g = dict(E.NAMED["mosaic"], mos_relay="contact")
    assert E.key(g) == D.DESIGNS["natureswarm-neighbour"].districts
    a = D.make_rescue("natureswarm-neighbour", eng(7), 7, mission="rescue-clustered").run()
    assert same(a, E.make("R0", g, eng(7), 7).run())


@pytest.mark.parametrize("design,code", [("natureswarm-adaptive", V50.ADAPT), ("planner-tool-coordinator", V50.TOOL),
                                         ("district-planner", CW.DPLAN), ("coordinator", CW.RAW)])
def test_coupled_builder_is_the_coupled_study_constructor(design, code):
    a = D.make_rescue(design, eng(8), 8, world="simple", n_drones=32, coupling=0.5).run()
    assert same(a, V50.make("simple", 32, code, eng(8), 8, 0.5).run())
    assert a["span"]["coupled"]["c"] == 0.5 if "coupled" in a.get("span", {}) else True


def test_natureenv_builders_are_the_study_constructors():
    a = D.make_natureenv("nest-k7-liars", "natureswarm", eng(9), 9).run()
    assert same(a, NR.make("nest-k7-liars", "roost-v3", eng(9), 9).run())
    for design, code in (("coordinator", "hierarchy"), ("shared-board", "board"), ("flock", "flock")):
        a = D.make_natureenv("migrate-f30-hawks", design, eng(9), 9).run()
        assert same(a, NM.make("migrate-f30-hawks", NORGS[code], eng(9), 9).run())


def test_team_sizes_up_to_1024_are_laid_out():
    for n in D.DISTRICT_SIZES:
        cfg = RS.span_config("simple", n)
        assert cfg.districts == n // 8 and cfg.districts in RS.LAYOUT
