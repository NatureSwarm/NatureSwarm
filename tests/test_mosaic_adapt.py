"""P-adaptive-mosaic (registrations/prereg_adaptive_mosaic.md): the adaptive Mosaic (rescueenv/mosaic_adapt.py,
'mosaic-adapt-v1') reproduces the designs it is built from, with no language model:

  - on the standard 8-drone missions it makes exactly the calls of router-obs (its scale threshold of 9 idle drones
    cannot fire with 8 drones, and an 8-drone team uses Mosaic's whole-network relay with no fading);
  - in the span worlds with 8 drones and readable orders it makes exactly the coordinator's calls;
  - in the span worlds with 16 or more drones every drone switches at tick 0 and the episode makes exactly the calls of
    the evolution study's 64-drone winner mosaic-11101-con-f10 (neighbour-only relay, 10-tick fading)."""
import importlib
import json
import re

import pytest

from natureswarm.natureenv.common import DecisionEngine
from natureswarm.rescueenv import evo_regimes as E
from natureswarm.rescueenv import mosaic_adapt as MA
from natureswarm.rescueenv import orgs as rorgs
from natureswarm.rescueenv import roost as RR
from natureswarm.rescueenv import router as RT
from natureswarm.rescueenv import router_obs as RO
from natureswarm.rescueenv import span as SP
from natureswarm.rescueenv.missions import ALL_MISSIONS, make as rescue_make
from natureswarm.rescueenv.run import random_policy

RESCUE = ["rescue-clustered", "rescue-misinfo", "rescue-basefail", "rescue-blackout"]


@pytest.fixture(autouse=True)
def _on_current_classes():
    """Other tests reload the roost and router modules; rebuild the classes on the current ones."""
    if not issubclass(RT.RouterRescue, RR.RoostRescue):
        importlib.reload(RT)
    if not issubclass(RO.ObsRouterRescue, RT.RouterRescue):
        importlib.reload(RO)
    if not issubclass(E.MosaicRescue, RR.RoostRescue):
        importlib.reload(E)
    if not (issubclass(MA.AdaptRescue, RO.ObsRouterRescue) and issubclass(MA.AdaptRescue, E._Mosaic)):
        importlib.reload(MA)
    yield


def orders_policy(rows=None):
    """Random drone decisions and a readable random order for every drone a coordinator prompt asks about."""
    def pol(d, rng):
        out = random_policy(d, rng)
        for i in re.findall(r"^DRONE (\d+): <option number>", d.prompt, flags=re.M):
            out[f"drone{i}"] = rng.randint(1, d.n_options)
        if rows is not None:
            rows.append((d.agent, d.tick, d.system, d.prompt))
        return out
    return pol


def eng(seed, rows=None, policy=None):
    return DecisionEngine(None, "x", policy=policy or orders_policy(rows), base_seed=seed)


def strip(r: dict) -> str:
    r = dict(r)
    for k in ("router", "span"):
        r.pop(k, None)
    r["counts"] = {k: v for k, v in r["counts"].items() if k not in ("roost_merges", "roost_offers", "mosaic_faded")}
    return json.dumps(r, sort_keys=True, default=str)


def test_version_is_the_registered_rule_set():
    s = MA.VERSIONS["mosaic-adapt-v1"]
    assert (s.silence, s.fail_share, s.scale_orders, s.large_team) == (6, 0.5, 9, 8)
    assert (s.large_relay, s.large_fade, s.small_relay, s.small_fade, s.base) == ("contact", 10, "network", 0, "roost-v1")
    assert MA.modules(s, 8) == ("network", 0) and MA.modules(s, 9) == ("contact", 10) and MA.modules(s, 128) == ("contact", 10)
    assert E.key(MA.con_f10_genome()) == MA.CON_F10 == "mosaic-11101-con-f10"


@pytest.mark.parametrize("mission", RESCUE)
def test_standard_missions_make_router_obs_calls(mission):
    for seed in (0, 1):
        a, b = [], []
        ra = RO.make(mission, "router-obs", eng(seed, a), seed).run()
        m = MA.make(mission, MA.NAME, eng(seed, b), seed)
        rb = m.run()
        assert sorted(a) == sorted(b)
        assert strip(ra) == strip(rb)
        assert ra["router"]["per_drone"] == rb["router"]["per_drone"]
        assert rb["router"]["adapt"]["relay"] == "network" and rb["router"]["adapt"]["fade"] == 0
        assert rb["audit"]["violations"] == 0


def test_base_failure_switches_drones_on_silence_and_uses_the_whole_network():
    m = MA.make("rescue-basefail", MA.NAME, eng(0), 0)
    r = m.run()
    per = r["router"]["per_drone"]
    assert per and all("silence" in v[1] for v in per.values())
    assert min(v[0] for v in per.values()) >= 15 + 6 - 1          # base silent from tick 15; six missed ticks
    assert "scale" not in r["router"]["alarm"]


@pytest.mark.parametrize("world", ["simple", "complex"])
def test_span_8_drones_with_readable_orders_is_the_coordinator(world):
    for seed in (0, 1):
        a, b = [], []
        ra = SP.make(world, 8, "hierarchy", eng(seed, a), seed).run()
        rb = MA.make_span(world, 8, MA.NAME, eng(seed, b), seed).run()
        assert sorted(a) == sorted(b)
        assert strip(ra) == strip(rb)
        assert rb["router"]["per_drone"] == {} and rb["router"]["central_share"] == 1.0


@pytest.mark.parametrize("world,n", [("simple", 16), ("complex", 16), ("simple", 32), ("simple", 64)])
def test_span_large_teams_switch_at_tick_0_and_make_con_f10_calls(world, n):
    seed = 2
    a, b = [], []
    cfg = SP.span_config(world, n)
    ra = MA.make_con_f10(cfg, eng(seed, a), seed).run()
    rb = MA.make_span(world, n, MA.NAME, eng(seed, b), seed).run()
    assert len(a) == len(b) and sorted(a) == sorted(b)
    assert strip(ra) == strip(rb)
    per = rb["router"]["per_drone"]
    assert len(per) == n and all(v[0] == 0 and "scale" in v[1] for v in per.values())
    assert rb["router"]["adapt"]["relay"] == "contact" and rb["router"]["adapt"]["fade"] == 10
    assert all(E.CONTACT_TEXT in s and E.fade_text(10) in s for ag, _, s, _ in b if ag >= 0)
    assert rb["audit"]["violations"] == 0


def test_con_f10_comparator_is_the_evolution_study_design_in_r1():
    seed = 1
    a = MA.make_con_f10(E.regime_config("R1"), eng(seed), seed).run()
    b = E.make("R1", MA.con_f10_genome(), eng(seed), seed).run()
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def test_unreadable_orders_switch_an_8_drone_span_team_to_whole_network_mosaic():
    """With orders the base cannot read (a policy that answers no DRONE line), the centre rule switches the team."""
    m = MA.make_span("simple", 8, MA.NAME, eng(0, policy=random_policy), 0)
    r = m.run()
    assert "centre" in r["router"]["alarm"] and r["router"]["per_drone"]
    assert r["router"]["adapt"]["relay"] == "network"


def test_standard_mission_con_f10_builds_and_runs():
    cfg = ALL_MISSIONS["rescue-blackout"]
    r = MA.make_con_f10(cfg, eng(0), 0).run()
    assert r["audit"]["violations"] == 0 and r["counts"]["decisions"] > 0
    ref = rescue_make("rescue-blackout", rorgs.ORGS["hierarchy"], eng(0), 0).run()
    assert ref["victims"] == r["victims"]


