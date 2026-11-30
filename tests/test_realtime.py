"""Realistic-constraint layer (natureenv/realtime.py, rescueenv/realtime.py; registrations/prereg_realistic.md):
the mesh radio does what its definition says, latency rounding is unbiased, the constraint-free versions reproduce the
standard missions exactly, and every design runs under the constraints without information it should not have."""
import json

import numpy as np
import pytest

from natureswarm.natureenv import common, roost, scaling
from natureswarm.natureenv.common import DecisionEngine
from natureswarm.natureenv.realtime import (CONDITIONS, IDEAL, NE_DESIGNS, REALISTIC, Constraints, Mesh, Msg,
                                TimedEngine, call_seconds, make_migrate, to_ticks)
from natureswarm.natureenv.run import random_policy
from natureswarm.rescueenv import orgs as rorgs
from natureswarm.rescueenv import realtime as rrt
from natureswarm.rescueenv.classic import classic_policy
from natureswarm.rescueenv.mission import RescueMission
from natureswarm.rescueenv.roost import ORGS as RO, VERSIONS as RV, RoostRescue
from natureswarm.rescueenv.run import random_policy as rescue_random


def strip(r):
    r = dict(r)
    r.pop("realtime", None)
    return json.dumps(r, sort_keys=True, default=str)


# ----------------------------------------------------------------------------- the mesh radio
def chain(n, gap=1.0):
    return {i: (i * gap, 0.0) for i in range(n)}


def test_unicast_travels_one_hop_per_tick():
    c = Constraints("t", loss=0.0)
    m = Mesh(c, 0, "t", radio=1.5)
    got = []
    m.post(4, Msg(("r", 4), 0, "up", "x", origin=4, dest=0), 0)
    for t in range(1, 8):
        m.step(t, chain(5), lambda n, msg, t=t: got.append((n, t, msg.hops)))
    assert got == [(0, 4, 4)]                      # four hops, one per tick


def test_receiver_takes_at_most_k_messages_per_tick():
    c = Constraints("t", loss=0.0, k=2)
    m = Mesh(c, 0, "t", radio=5.0)
    pos = {i: (0.0, float(i) * 0.1) for i in range(6)}
    for i in range(1, 6):
        m.post(i, Msg(("b", i), 0, "local", i, origin=i), 0)
    got = []
    m.step(1, pos, lambda n, msg: got.append((n, msg.payload)))
    per = {}
    for n, p in got:
        per[n] = per.get(n, 0) + 1
    assert per[0] == 2 and all(v <= 2 for v in per.values())
    assert m.stats["rx_dropped"] > 0


def test_sender_transmits_at_most_k_per_tick_and_newest_first():
    c = Constraints("t", loss=0.0, k=2)
    m = Mesh(c, 0, "t", radio=5.0)
    for v in range(5):
        m.post(1, Msg(("f", v), v, "flood", v, origin=1), 0)
    got = []
    m.step(1, {0: (0, 0), 1: (1, 0)}, lambda n, msg: got.append(msg.payload))
    assert sorted(got) == [3, 4]


def test_unicast_hops_are_retried_after_losses():
    c = Constraints("t", loss=0.5, retries=50, ttl=200)
    m = Mesh(c, 3, "t", radio=1.5)
    got = []
    m.post(9, Msg(("r", 9), 0, "up", "x", origin=9, dest=0), 0)
    for t in range(1, 80):
        m.step(t, chain(10), lambda n, msg: got.append(n))
    assert got == [0] and m.stats["lost"] > 0


def test_floods_reach_everyone_once_and_newer_versions_replace_older():
    c = Constraints("t", loss=0.0, k=8)
    m = Mesh(c, 0, "t", radio=1.5)
    seen = {}
    m.post(0, Msg(("s",), 1, "flood", "old", origin=0), 0)
    m.post(0, Msg(("s",), 2, "flood", "new", origin=0), 0)
    for t in range(1, 10):
        m.step(t, chain(6), lambda n, msg: seen.setdefault(n, []).append(msg.payload))
    assert set(seen) == {1, 2, 3, 4, 5} and all(v == ["new"] for v in seen.values())


def test_contact_exchanges_everything_at_a_docking_point():
    c = Constraints("t", loss=0.0, k=1)
    m = Mesh(c, 0, "t", radio=0.1)
    m.post(1, Msg(("r", 1), 0, "up", "rep", origin=1, dest=-1), 0)
    m.post(2, Msg(("f", 2), 0, "flood", "msg", origin=2), 0)
    got = []
    m.contact([1, 2, -1], lambda n, msg: got.append((n, msg.payload)), 0)
    assert (-1, "rep") in got and (1, "msg") in got and (-1, "msg") in got


def test_messages_expire_in_queues():
    c = Constraints("t", loss=0.0, ttl=3)
    m = Mesh(c, 0, "t", radio=1.0)
    m.post(1, Msg(("r", 1), 0, "up", "x", origin=1, dest=0), 0)
    for t in range(1, 6):
        m.step(t, {0: (0, 0), 1: (10, 0)}, lambda n, msg: None)      # no route
    assert not m.queue[1] and m.stats["expired"] == 1


# ----------------------------------------------------------------------------- latency
def test_latency_formula_and_unbiased_rounding():
    s = call_seconds(REALISTIC, "gemini-2.5-flash-lite", 18300, 324)
    assert s == pytest.approx(0.47 + 1 + 1)
    xs = [to_ticks(4.0, REALISTIC, "k", i) for i in range(4000)]
    assert set(xs) == {0, 1} and np.mean(xs) == pytest.approx(0.4, abs=0.03)
    assert to_ticks(25.0, REALISTIC, "k", 1) in (2, 3)


def test_timed_engine_makes_the_same_calls_as_the_standard_engine():
    rows = []

    class Client:
        def generate(self, model, user, system=None, **kw):
            rows.append((model, user, system, tuple(sorted(kw.items()))))

            class R:
                text, prompt_tokens, output_tokens, thought_tokens, cost_usd = "DECISION: 1", 100, 20, 0, 0.0
            return R()
    d1 = common.Decision(3, 5, "sys", "prompt", 4)
    d2 = common.Decision(3, 5, "sys", "prompt", 4)
    DecisionEngine(Client(), "gemini-2.5-flash-lite", base_seed=7).run([d1])
    TimedEngine(Client(), "gemini-2.5-flash-lite", base_seed=7).run([d2])
    assert rows[0] == rows[1] and d2.tokens == (100, 20) and d2.seconds > 0


# ----------------------------------------------------------------------------- constraint-free versions are the standard missions
@pytest.mark.parametrize("org", ["solitary", "bee", "ant", "flock", "hierarchy", "broadcast", "roost-v1"])
@pytest.mark.parametrize("policy", [classic_policy, rescue_random])
def test_ideal_rescue_equals_the_standard_mission(org, policy):
    cfg = rrt.MISSIONS["rt-wildfire-32"]
    e1 = DecisionEngine(None, "x", policy=policy, base_seed=1)
    m1 = RoostRescue(cfg, RO[org], e1, 1, RV[org]) if org in RV else RescueMission(cfg, rorgs.ORGS[org], e1, 1)
    e2 = TimedEngine(None, "x", policy=policy, base_seed=1, constraints=IDEAL)
    assert strip(m1.run()) == strip(rrt.make("rt-wildfire-32", org, e2, 1, IDEAL).run())


def test_realistic_rescue_missions_share_the_standard_worlds():
    from natureswarm.rescueenv.missions import ALL_MISSIONS
    a, b = rrt.MISSIONS["rt-clustered-32"], ALL_MISSIONS["rescue-scale32"]
    import dataclasses
    assert dataclasses.replace(a, name="x", family="x") == dataclasses.replace(b, name="x", family="x")


@pytest.mark.parametrize("org", NE_DESIGNS)
def test_ideal_migration_equals_the_standard_mission(org):
    e1 = DecisionEngine(None, "x", policy=random_policy, base_seed=2)
    m1 = (roost.make("migrate-f10-hawks", org, e1, 2, n_agents=50) if org in roost.VERSIONS
          else scaling.make("migrate-f10-hawks", scaling.SCALING_ORGS[org], e1, 2, 50))
    e2 = TimedEngine(None, "x", policy=random_policy, base_seed=2, constraints=IDEAL)
    assert strip(m1.run()) == strip(make_migrate("rt-migrate-f10-50", org, e2, 2, IDEAL).run())


def test_registries_of_the_standard_designs_are_unchanged():
    # the real-time study's base-station board is its own design; the message board of round 39 in the standard
    # registry carries the same name and must not replace it here
    assert rrt.ORGS["board"] is rrt.NEW_ORGS["board"] and "hierarchy2" not in rorgs.ORGS
    assert set(rrt.DESIGNS) <= set(rrt.ORGS)
    assert "hierarchy2" not in common.ORGS


# ----------------------------------------------------------------------------- every design under the constraints
@pytest.mark.parametrize("cond", ["latency", "realistic"])
@pytest.mark.parametrize("org", rrt.DESIGNS)
def test_every_rescue_design_runs_under_the_constraints(org, cond):
    e = TimedEngine(None, "gemini-2.5-flash-lite", policy=rescue_random, base_seed=0, constraints=CONDITIONS[cond])
    m = rrt.make("rt-clustered-32", org, e, 0, CONDITIONS[cond])
    r = m.run()
    assert r["audit"]["violations"] == 0 and 0 <= r["score"] <= 1
    rt = r["realtime"]
    assert 0 <= rt["wait_share"] <= 1 and rt["constraints"] == cond
    if org in ("hierarchy", "hierarchy2"):
        assert rt["coord_cycles"] > 0


@pytest.mark.parametrize("cond", ["latency", "realistic"])
@pytest.mark.parametrize("org", NE_DESIGNS)
def test_every_migration_design_runs_under_the_constraints(org, cond):
    e = TimedEngine(None, "gemini-2.5-flash-lite", policy=random_policy, base_seed=0, constraints=CONDITIONS[cond])
    r = make_migrate("rt-migrate-f10-50", org, e, 0, CONDITIONS[cond]).run()
    assert 0 <= r["score"] <= 1 and r["realtime"]["constraints"] == cond


def test_the_coordinator_knows_only_reports_that_reached_it():
    e = TimedEngine(None, "x", policy=rrt.classic_adapter(classic_policy), base_seed=0, constraints=REALISTIC)
    m = rrt.make("rt-clustered-64", "hierarchy", e, 0, REALISTIC)
    seen = []
    orig = m.coord_call

    def spy(view, ready, t, x):
        for aid, v in view.items():
            seen.append((t, v["t"]))
        return orig(view, ready, t, x)
    m.coord_call = spy
    r = m.run()
    assert seen and all(rt_ <= t for t, rt_ in seen)
    assert max(t - rt_ for t, rt_ in seen) >= 2            # some reports are old
    assert r["realtime"]["orders_applied"] > 0


def test_constraints_make_the_coordinators_drones_wait_longer():
    out = {}
    for cond in ("ideal", "realistic"):
        e = TimedEngine(None, "x", policy=rrt.classic_adapter(classic_policy), base_seed=0, constraints=CONDITIONS[cond])
        out[cond] = rrt.make("rt-clustered-64", "hierarchy", e, 0, CONDITIONS[cond]).run()["realtime"]["wait_share"]
    assert out["realistic"] > out["ideal"]


def test_flock_neighbours_come_only_from_received_beacons():
    e = TimedEngine(None, "x", policy=rescue_random, base_seed=0, constraints=REALISTIC)
    m = rrt.make("rt-clustered-32", "flock", e, 0, REALISTIC)
    m.step(0)
    d = m.drones[0]
    near = m.neighbours(d)
    assert all(o.aid in d.nview for o in near) and len(near) <= m.org.neighbours


def test_board_drones_read_only_their_own_copy():
    e = TimedEngine(None, "x", policy=rescue_random, base_seed=0, constraints=REALISTIC)
    m = rrt.make("rt-clustered-32", "board", e, 0, REALISTIC)
    for t in range(30):
        m.step(t)
    for d in m.drones:
        opts, _ = m.board_options(d, 30)
        for kind, payload, _ in opts:
            if kind == "site" and payload[2] == "base":
                assert payload[0] in d.lboard
    assert m.audit["violations"] == 0


def test_latency_delays_decisions_by_whole_ticks():
    slow = Constraints("slow", network=False, speed=(5.0, 1000.0, 10.0))
    e = TimedEngine(None, "x", policy=rescue_random, base_seed=0, constraints=slow)
    m = rrt.make("rt-clustered-32", "solitary", e, 0, slow)
    m.step(0)
    assert all(d.task and d.task["kind"] == "think" and d.task["until"] >= 1 for d in m.drones)
    r = m.run()
    assert r["realtime"]["decisions_delayed"] > 0 and r["realtime"]["first_action"] >= 1


def test_migration_coordinator_heading_arrives_over_the_radio():
    e = TimedEngine(None, "x", policy=random_policy, base_seed=0, constraints=REALISTIC)
    m = make_migrate("rt-migrate-f10-50", "hierarchy-wide", e, 0, REALISTIC)
    r = m.run()
    assert r["realtime"]["lead_received"] > 0 and r["realtime"]["reports_at_coord"] > 0
    assert r["realtime"]["reports_at_coord"] <= 4 * 48              # the coordinator receives at most K per tick
