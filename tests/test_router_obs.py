"""Round-3 controls (exploratory): the observable RescueEnv router (rescueenv/router_obs.py), the NatureEnv veto-only
control (natureenv/router_veto.py) and the RescueEnv board without constraints (rescueenv/realtime.py).

They reproduce the existing designs where they should: the observable router makes the coordinator's calls while no
drone has switched and the roost's once every drone has (also through its per-drone code path); veto-only makes the
coordinator's calls until its first veto and router-v2's until router-v2 first switches."""
import importlib
import re

import pytest

from natureswarm.natureenv import common, roost
from natureswarm.natureenv import router as NR
from natureswarm.natureenv import router_veto as NV
from natureswarm.natureenv.common import DecisionEngine
from natureswarm.natureenv.missions import make
from natureswarm.natureenv.run import random_policy
from natureswarm.rescueenv import orgs as rorgs
from natureswarm.rescueenv import realtime as rrt
from natureswarm.rescueenv import roost as rroost
from natureswarm.rescueenv import router as RT
from natureswarm.rescueenv import router_obs as RO
from natureswarm.rescueenv.missions import make as rescue_make
from natureswarm.rescueenv.run import random_policy as rescue_random

RESCUE = ["rescue-clustered", "rescue-misinfo", "rescue-basefail", "rescue-blackout"]
NEST = ["nest-k4-static", "nest-k4-loss", "nest-k4-late", "nest-k7-static", "nest-k7-loss", "nest-k7-late", "nest-k7-liars"]


@pytest.fixture(autouse=True)
def _on_current_classes():
    """Other tests reload the roost modules; rebuild the router classes on the current ones."""
    if not issubclass(NR.RouterNest, roost.RoostNest) or not issubclass(RT.RouterRescue, rroost.RoostRescue):
        importlib.reload(NR)
        importlib.reload(RT)
    if not isinstance(NV.VETO_ONLY, NR.RouterSpec):
        importlib.reload(NV)
    if not issubclass(RO.ObsRouterRescue, RT.RouterRescue):
        importlib.reload(RO)


def eng(seed=0, policy=random_policy, rows=None):
    def pol(d, rng):
        out = policy(d, rng)
        if rows is not None:
            rows.append((d.agent, d.tick, d.system, d.prompt))
        return out
    return DecisionEngine(None, "fake", policy=pol, base_seed=seed)


# ----------------------------------------------------------------------------- observable router (C1)
def run_obs(mission, spec, seed=0, policy=rescue_random, mixed=False):
    rows = []
    m = RO.make(mission, spec, eng(seed, policy, rows), seed)
    m.force_mixed = mixed
    return m, m.run(), rows


def _strip(r: dict) -> dict:
    r = dict(r)
    r.pop("router", None)
    r["counts"] = {k: v for k, v in r["counts"].items() if k not in ("roost_merges", "roost_offers")}
    return r


@pytest.mark.parametrize("mission", RESCUE)
@pytest.mark.parametrize("mixed", [False, True])
def test_observable_router_reproduces_coordinator_and_roost(mission, mixed):
    for seed in (0, 1):
        a = []
        ra = rescue_make(mission, rorgs.ORGS["hierarchy"], eng(seed, rescue_random, a), seed).run()
        _, rb, b = run_obs(mission, RO.NO_SWITCH, seed, mixed=mixed)
        assert sorted(a) == sorted(b)
        assert _strip(ra) == _strip(rb)
        assert rb["router"]["switches"] == [] and rb["router"]["central_share"] == 1.0
        c = []
        rc = rroost.make(mission, "roost-v1", eng(seed, rescue_random, c), seed).run()
        _, rd, d = run_obs(mission, RO.ALWAYS_ROOST, seed, mixed=mixed)
        assert sorted(c) == sorted(d)
        rd.pop("router")
        assert rc == rd


def _orders_policy(d, rng):
    out = rescue_random(d, rng)
    if d.agent == -1:
        for i, aid in enumerate(re.findall(r"^DRONE (\d+):", d.prompt, flags=re.M)):
            out[f"drone{aid}"] = 1 + (i % 16)
    return out


def _stepped(mission, seed=0, spec="router-obs"):
    """Run tick by tick, recording each drone's link to the base network and its mode."""
    m = RO.make(mission, spec, eng(seed, _orders_policy), seed)
    link, mode = [], []
    for t in range(m.cfg.ticks):
        m._t = t
        m._bfs = {}
        m.set_fire(t)
        m.hazard(t)
        m.radio()
        link.append({d.aid: bool(m.connected.get(d.aid)) for d in m.drones})
        m.channels(t)
        mode.append(dict(m.dmode))
        m.decide(t)
        m.move(t)
        m.work(t)
        m.batteries(t)
    return m, link, mode


@pytest.mark.parametrize("mission", RESCUE)
def test_each_drone_switches_on_its_own_silence(mission):
    k = RO.VERSIONS["router-obs"].silence
    for seed in (0, 1):
        m, link, mode = _stepped(mission, seed)
        for aid, (t, rs) in m.dswitch.items():
            assert rs == ["silence"]
            heard = [u for u in range(t + 1) if u % m.cfg.coord_every == 0 and link[u][aid]]
            last = max(heard) if heard else 0
            assert t - last >= k                              # k ticks without a message from the base
            for u in range(t):                                # and not before
                hu = [v for v in range(u + 1) if v % m.cfg.coord_every == 0 and link[v][aid]]
                assert u - (max(hu) if hu else 0) < k
            assert mode[t - 1][aid] == "central" and mode[t][aid] == "roost"
        for d in m.drones:                                    # a drone that heard the base within k ticks stays
            if d.aid not in m.dswitch:
                assert all(v == "central" for v in (x[d.aid] for x in mode))


def test_base_failure_is_inferred_from_silence_not_the_schedule():
    m, link, mode = _stepped("rescue-basefail", 0)
    k = RO.VERSIONS["router-obs"].silence
    b0 = m.cfg.base_down[0]
    assert m.dswitch and all(t <= b0 + k for t, _ in m.dswitch.values())
    assert all(v == "roost" for aid, v in mode[b0 + k].items() if m.drones[aid].alive)
    # the router never consults the failure schedule: reading it while the router observes is an error
    m2 = RO.make("rescue-basefail", "router-obs", eng(0, _orders_policy), 0)
    orig = m2.observe_base

    def guarded(t):
        real = m2.down
        m2.down = lambda u: (_ for _ in ()).throw(AssertionError("the router read the failure schedule"))
        try:
            orig(t)
        finally:
            m2.down = real
    m2.observe_base = guarded
    r2 = m2.run()
    assert {int(a): v for a, v in r2["router"]["per_drone"].items()} == m.dswitch


def test_blackout_switches_drones_one_by_one_and_switched_drones_never_reconnect():
    m, link, mode = _stepped("rescue-blackout", 0)
    ticks = sorted(t for t, _ in m.dswitch.values())
    assert ticks and len(set(ticks)) > 1                       # not every drone at once
    first = ticks[0]
    assert any(v == "central" for v in mode[first].values())
    for t in range(len(mode)):
        for d in m.drones:
            if mode[t][d.aid] == "roost":
                assert d.aid in m.dswitch
    for d in m.drones:
        if d.aid in m.dswitch and d.alive:
            assert not (d.task and d.task["kind"] == "reconnect")


def test_observable_router_has_no_provenance_violations_and_logs_every_tick():
    for mission in RESCUE:
        _, r, _ = run_obs(mission, "router-obs", 0, policy=_orders_policy)
        assert r["audit"]["violations"] == 0
        assert len(r["router"]["log"]) == 60
        assert all(sw[3] for sw in r["router"]["switches"])


# ----------------------------------------------------------------------------- veto-only (C2)
def run_nature(mission, spec, seed=0, policy=random_policy):
    rows = []
    m = NR.make(mission, spec, eng(seed, policy, rows), seed)
    return m, m.run(), rows


def test_veto_only_is_router_v2_without_switches():
    v, r2 = NV.VETO_ONLY, NR.VERSIONS["router-v2"]
    assert v.verify == r2.verify == 3
    for f in ("scale_orders", "fail_share", "contra", "contested", "slow"):
        assert getattr(v, f) == NR.OFF
    assert NR.reasons_for(v, {"orders": 100, "unread": 1.0, "contra": 50, "contested": 50, "slow": 100.0,
                              "informed": 0.0}) == []


@pytest.mark.parametrize("mission", NEST)
def test_veto_only_never_switches_and_matches_the_coordinator_until_its_first_veto(mission):
    for seed in (0, 1, 2):
        _, r, rows = run_nature(mission, NV.VETO_ONLY, seed)
        rt = r["router"]
        assert not rt["switches"] and all(e[1] == "central" for e in rt["log"])
        for rnd, sid, agree, against, stands in rt["commits"]:
            assert stands == (agree >= 3 and agree > against)
        a = []
        ra = make(mission, common.ORGS["hierarchy"], eng(seed, rows=a), seed).run()
        if not rt["vetoes"]:
            assert sorted(a) == sorted(rows)
            assert ra["score"] == r["score"]
        else:
            first = rt["vetoes"][0][0]                     # round after the vetoed call
            cut = 2 * (first - 1)                          # the vetoed call's tick
            assert sorted(x for x in a if x[1] <= cut) == sorted(x for x in rows if x[1] <= cut)


@pytest.mark.parametrize("mission", NEST)
def test_veto_only_matches_router_v2_until_router_v2_switches(mission):
    for seed in (0, 1, 2):
        _, r2, rows2 = run_nature(mission, "router-v2", seed)
        _, rv, rowsv = run_nature(mission, NV.VETO_ONLY, seed)
        sw = r2["router"]["switches"]
        if not sw:
            assert sorted(rows2) == sorted(rowsv) and r2["score"] == rv["score"]
            assert r2["router"]["vetoes"] == rv["router"]["vetoes"]
        else:
            cut = 2 * sw[0][0]                             # decisions of the rounds before the switch
            assert sorted(x for x in rows2 if x[1] < cut) == sorted(x for x in rowsv if x[1] < cut)


# ----------------------------------------------------------------------------- board without constraints (C4)
@pytest.mark.parametrize("mission", RESCUE)
def test_board_runs_on_the_roost_confirmation_missions_without_violations(mission):
    rows = []
    m = rrt.make(mission, "board", eng(0, rescue_random, rows), 0, rrt.IDEAL)
    assert m.ideal and m.mesh is None and m.cfg == rescue_make(mission, rorgs.ORGS["solitary"], eng(0), 0).cfg
    r = m.run()
    assert r["audit"]["violations"] == 0 and 0.0 <= r["score"] <= 1.0
    assert rows and all("shared board" in s for a, t, s, p in rows)
    if mission == "rescue-basefail":
        b0, b1 = m.cfg.base_down
        down = [p for a, t, s, p in rows if b0 <= t < b1]
        assert down and all("cannot read the board" in p for p in down)
