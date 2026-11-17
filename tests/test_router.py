"""Behaviour router (natureenv/router.py, rescueenv/router.py): it runs on every mission it is developed or confirmed
on; while it stays in one mode it makes exactly the calls of that design (so stored episodes replay from the call
cache); it reads only observable signals; each rule switches when and only when its signal is on, and every switch
is logged; no existing mission or organization changes."""
import dataclasses
import importlib
import re

import pytest

from natureswarm.natureenv import common, roost
from natureswarm.natureenv import router as NR
from natureswarm.natureenv.common import DecisionEngine
from natureswarm.natureenv.missions import MISSIONS, make
from natureswarm.natureenv.run import random_policy
from natureswarm.rescueenv import orgs as rorgs
from natureswarm.rescueenv import roost as rroost
from natureswarm.rescueenv import router as RT
from natureswarm.rescueenv.missions import make as rescue_make
from natureswarm.rescueenv.run import random_policy as rescue_random

DEV = list(MISSIONS) + ["nest-k7-liars", "trail-block-early"]
RESCUE = ["rescue-clustered", "rescue-misinfo", "rescue-basefail", "rescue-blackout"]


@pytest.fixture(autouse=True)
def _router_on_current_roost():
    """tests/test_roost.py reloads natureenv.roost; rebuild the router classes on the current roost classes."""
    if not issubclass(NR.RouterNest, roost.RoostNest) or not issubclass(RT.RouterRescue, rroost.RoostRescue):
        importlib.reload(NR)
        importlib.reload(RT)


def eng(seed=0, policy=random_policy, rows=None):
    def pol(d, rng):
        out = policy(d, rng)
        if rows is not None:
            rows.append((d.agent, d.tick, d.system, d.prompt))
        return out
    return DecisionEngine(None, "fake", policy=pol, base_seed=seed)


def run_nature(mission, spec, seed=0, policy=random_policy, n=0):
    rows = []
    m = NR.make(mission, spec, eng(seed, policy, rows), seed, opp_engine=eng(seed + 7919), n_agents=n)
    return m, m.run(), rows


def _strip(r: dict) -> dict:
    r = dict(r)
    for k in ("router", "roost"):
        r.pop(k, None)
    return r


def test_router_names_are_separate_from_the_standard_designs():
    assert not set(NR.VERSIONS) & set(common.ORGS) and not set(NR.VERSIONS) & set(roost.ORGS)
    assert not set(RT.VERSIONS) & set(rorgs.ORGS) and not set(RT.VERSIONS) & set(rroost.ORGS)
    assert all(isinstance(v, NR.RouterSpec) for v in NR.VERSIONS.values())
    assert all(isinstance(v, RT.RescueRouterSpec) for v in RT.VERSIONS.values())


@pytest.mark.parametrize("mission", DEV)
@pytest.mark.parametrize("version", list(NR.VERSIONS))
def test_every_development_mission_runs_and_logs_every_epoch(mission, version):
    m, r, rows = run_nature(mission, version)
    rt = r["router"]
    assert r["score"] is not None and rt["log"]
    assert [e[0] for e in rt["log"]] == sorted(e[0] for e in rt["log"])            # one entry per epoch, in order
    modes = [e[1] for e in rt["log"]]
    changes = sum(1 for a, b in zip(modes, modes[1:]) if a != b) + int(modes[0] != "central")
    assert changes == len(rt["switches"])                                           # every switch is logged
    for e in rt["log"]:
        assert e[1] in ("central", "roost") and set(e[3]) <= {"scale", "centre", "misinfo", "change", "uninformed"}


@pytest.mark.parametrize("mission", DEV)
def test_router_that_never_switches_makes_the_coordinators_calls(mission):
    for seed in (0, 1):
        a, b = [], []
        ra = make(mission, common.ORGS["hierarchy"], eng(seed, rows=a), seed, opp_engine=eng(seed + 7919)).run()
        _, rb, b = run_nature(mission, NR.NO_SWITCH, seed)
        assert sorted(a) == sorted(b)
        assert _strip(ra) == _strip(rb)


@pytest.mark.parametrize("mission", DEV)
def test_router_in_roost_mode_from_the_start_makes_the_roosts_calls(mission):
    for seed in (0, 1):
        a = []
        ra = roost.make(mission, "roost-v3", eng(seed, rows=a), seed, opp_engine=eng(seed + 7919)).run()
        _, rb, b = run_nature(mission, NR.ALWAYS_ROOST, seed)
        assert sorted(a) == sorted(b)
        assert _strip(ra) == _strip(rb)


def test_router_does_not_read_the_mission_name_or_the_unreliable_scouts():
    """Renaming the mission or relabelling who is unreliable (with the same scripted reports) changes nothing the
    router logs: it sees only the reports."""
    def sig(m):
        return [(e[1], e[3], e[4]) for e in m.rstate.log]
    m1 = NR.make("nest-k7-liars", "router-v1", eng(3), 3)
    m1.run()
    m2 = NR.make("nest-k7-liars", "router-v1", eng(3), 3)
    m2.cfg = dataclasses.replace(m2.cfg, name="renamed")
    m2.run()
    assert sig(m1) == sig(m2)
    # the support of a commitment counts the unreliable scouts' claims like any other report
    m = NR.make("nest-k7-liars", "router-v1", eng(0), 0)
    for x in m.scouts:
        if x.aid in m.liars:
            x.memory[m.liar_target] = (10.0, 1)
    assert m.support(m.liar_target)[0] == len(m.liars)


def _coord_policy(commit_to_first: bool):
    """Coordinator: every scout explores; commit to the first reported cavity as soon as it may. Scouts rate 9."""
    def pol(d, rng):
        out = random_policy(d, rng)
        if d.agent == -1 and "SCOUT" in d.prompt:
            menu = re.findall(r"^(\d+)\. (.*)$", d.prompt.split("Options for every scout")[1], flags=re.M)
            explore = [int(k) for k, lab in menu if lab.startswith("Explore")]
            cav = [int(k) for k, lab in menu if lab.startswith("Inspect the cavity")]
            for aid in re.findall(r"^SCOUT (\d+):", d.prompt, flags=re.M):
                out[f"scout{aid}"] = explore[int(aid) % len(explore)]
            out["commit"] = cav[0] if (cav and commit_to_first and "COMMIT:" in d.prompt) else 0
        if "RATING" in d.fields:
            out["rating"] = 9.0
        return out
    return pol


def test_central_commitment_needs_agreeing_reports_and_the_coordinator_is_told():
    m, r, rows = run_nature("nest-k7-static", "router-v1", seed=0, policy=_coord_policy(True))
    rt = r["router"]
    assert rt["commits"], "the coordinator committed"
    for rnd, sid, agree, against, stands in rt["commits"]:
        assert stands == (agree >= 3 and agree > against)
    if rt["vetoes"]:
        first = rt["vetoes"][0][0]
        later = [p for a, t, s, p in rows if a == -1 and t >= 2 * first]
        assert later and all("did not meet this" in p for p in later)
        earlier = [p for a, t, s, p in rows if a == -1 and t < 2 * first]
        assert all("did not meet this" not in p for p in earlier)
    # scouts never see the rule text
    assert all("did not meet this" not in p and "did not meet this" not in s for a, t, s, p in rows if a != -1)
    # with the gate off the same coordinator's first commitment stands
    off = dataclasses.replace(NR.VERSIONS["router-v1"], verify=0)
    _, r2, _ = run_nature("nest-k7-static", off, seed=0, policy=_coord_policy(True))
    assert r2["router"]["commits"] and r2["router"]["commits"][0][4] and r2["how"] == "coordinator"


def _shortest_path_policy(d, rng):
    """Everyone takes the path that was fastest; the coordinator sends every idle forager there."""
    out = random_policy(d, rng)
    text = d.prompt
    if d.agent < 0 and "AGENT" in text:
        menu = re.findall(r"^(\d+)\. (.*)$", text.split("Options for every idle agent")[1], flags=re.M)
        k = [int(i) for i, lab in menu if "dry creek" in lab or "fallen log" in lab or "bramble" in lab][:1] or [1]
        for aid in re.findall(r"^AGENT (\d+):", text, flags=re.M):
            out[f"agent{aid}"] = k[0]
    elif "Options:" in text:
        menu = re.findall(r"^(\d+)\. (.*)$", text.split("Options:")[1], flags=re.M)
        k = [int(i) for i, lab in menu if lab.startswith(("Take", "Go to"))][:1]
        out["decision"] = k[0] if k else 1
    return out


def test_slowed_route_switches_to_the_roost_with_reason_change():
    m, r, rows = run_nature("trail-block-early", "router-v1", seed=0, policy=_shortest_path_policy)
    sw = r["router"]["switches"]
    slow = [e for e in r["router"]["log"] if e[4]["slow"] >= 2.0]
    if slow:                        # the first slowed trip came back: the router switched at that tick
        assert sw and sw[0][0] == slow[0][0] and "change" in sw[0][3]
        assert all(e[1] == "roost" for e in r["router"]["log"] if e[0] >= sw[0][0])
        assert all(e[4]["slow"] < 2.0 for e in r["router"]["log"] if e[0] < sw[0][0])
    # trail-static never slows
    _, r2, _ = run_nature("trail-static", "router-v1", seed=0, policy=_shortest_path_policy)
    assert all(e[4]["slow"] < 2.0 for e in r2["router"]["log"])


def test_fading_at_the_centre_keeps_the_coordinator_and_shows_newest_reports():
    fade = dataclasses.replace(NR.VERSIONS["router-v1"], on_change="fade", fail_share=NR.OFF)
    m, r, rows = run_nature("trail-block-early", fade, seed=1, policy=_shortest_path_policy)
    assert all(e[1] == "central" for e in r["router"]["log"])
    if m.fade_on:
        col = m.colonies[0]
        lines = m.report_lines(col, col.agents)
        per = {}
        for ln in lines:
            for p in m.patches:
                if p.route and p.route in ln:
                    per[p.pid] = per.get(p.pid, 0) + 1
        assert all(v <= fade.central_keep for v in per.values())


def test_scale_rule_uses_the_roost_where_the_centre_writes_every_order():
    m, r, _ = run_nature("nest-k7-static", "router-v1", n=100)
    assert r["router"]["switches"][0][:3] == [0, "central", "roost"] and "scale" in r["router"]["switches"][0][3]
    m, r, _ = run_nature("forage-dense", "router-v1", n=100)
    assert r["router"]["switches"][0][0] == 0
    m, r, _ = run_nature("migrate-f10-hawks", "router-v1", n=100)    # one heading per call: no scale signal
    assert all(e[4]["orders"] == 1 for e in r["router"]["log"])
    assert not any("scale" in s[3] for s in r["router"]["switches"])


def test_unread_orders_are_averaged_over_the_last_calls():
    m = NR.make("forage-patchy", "router-v1", eng(0), 0)
    assert m.unread_last is None
    m.unread_hist = [1.0, 0.0, 0.0, 0.0, 0.0]
    assert m.unread_last == 0.0
    m.unread_hist = [0.0, 1.0, 1.0, 0.0, 0.0]
    assert m.unread_last == 0.5
    assert "centre" in NR.reasons_for(NR.VERSIONS["router-v1"], {"unread": m.unread_last})


def test_feature_toggles_remove_roost_features_until_their_signal():
    spec = dataclasses.replace(NR.VERSIONS["router-v1"], quorum="signal", fade="signal", cohesion="signal")
    st = NR.RouterState()
    rs = NR.roost_spec_for(spec, st, {"slow": 1.0, "predation": 0})
    assert not rs.quorum and rs.keep == 0 and not rs.cohesion
    st.fired["misinfo"] = 3
    rs = NR.roost_spec_for(spec, st, {"slow": 2.5, "predation": 2})
    assert rs.quorum and rs.keep == roost.VERSIONS["roost-v3"].keep and rs.cohesion


def test_hold_returns_to_the_coordinator_after_quiet_epochs():
    spec = dataclasses.replace(NR.VERSIONS["router-v1"], hold=0.25)
    st = NR.RouterState()
    NR.step_rule(spec, st, 0, {"unread": 1.0}, horizon=8)
    assert st.mode == "roost"
    NR.step_rule(spec, st, 1, {"unread": 0.0}, horizon=8)
    assert st.mode == "roost"
    NR.step_rule(spec, st, 2, {"unread": 0.0}, horizon=8)
    assert st.mode == "central" and len(st.switches) == 2
    latched = NR.RouterState()
    for e in range(8):
        NR.step_rule(NR.VERSIONS["router-v1"], latched, e, {"unread": 1.0 if e == 0 else 0.0}, horizon=8)
    assert latched.mode == "roost" and len(latched.switches) == 1


def test_standard_designs_are_unchanged_by_the_router_module():
    a = make("nest-k7-static", common.ORGS["hierarchy"], eng(0), 0).run()
    b = roost.make("trail-block", "roost-v3", eng(0), 0).run()
    importlib.reload(NR)
    assert a == make("nest-k7-static", common.ORGS["hierarchy"], eng(0), 0).run()
    assert b == roost.make("trail-block", "roost-v3", eng(0), 0).run()


# ----------------------------------------------------------------------------- RescueEnv
def run_rescue(mission, spec, seed=0, policy=rescue_random):
    rows = []
    m = RT.make(mission, spec, eng(seed, policy, rows), seed)
    return m, m.run(), rows


@pytest.mark.parametrize("mission", RESCUE)
def test_rescue_router_identities_and_no_leaks(mission):
    for seed in (0, 1):
        a, c = [], []
        ra = rescue_make(mission, rorgs.ORGS["hierarchy"], eng(seed, rescue_random, a), seed).run()
        _, rb, b = run_rescue(mission, RT.NO_SWITCH, seed)
        assert sorted(a) == sorted(b)
        rb = dict(rb)
        rb.pop("router")
        for k in ("roost_merges", "roost_offers"):
            rb["counts"].pop(k)
        assert ra == rb
        rc = rroost.make(mission, "roost-v1", eng(seed, rescue_random, c), seed).run()
        _, rd, d = run_rescue(mission, RT.ALWAYS_ROOST, seed)
        assert sorted(c) == sorted(d)
        rd.pop("router")
        assert rc == rd
        _, rv, _ = run_rescue(mission, "router-v1", seed)
        assert rv["audit"]["violations"] == 0


def _orders_policy(d, rng):
    """The coordinator gives every idle drone a readable order (search areas in turn)."""
    out = rescue_random(d, rng)
    if d.agent == -1:
        for i, aid in enumerate(re.findall(r"^DRONE (\d+):", d.prompt, flags=re.M)):
            out[f"drone{aid}"] = 1 + (i % 16)
    return out


def test_base_failure_and_radio_loss_switch_with_their_reasons():
    m, r, _ = run_rescue("rescue-basefail", "router-v1", seed=0, policy=_orders_policy)
    sw = r["router"]["switches"]
    assert sw and sw[0][0] == 15 and "centre" in sw[0][3]
    assert all(e[1] == "central" for e in r["router"]["log"] if e[0] < 15)
    m, r, _ = run_rescue("rescue-blackout", "router-v1", seed=0, policy=_orders_policy)
    sw = r["router"]["switches"]
    assert sw and "radio" in sw[0][3] and sw[0][0] < 15
    m, r, _ = run_rescue("rescue-clustered", RT.NO_SWITCH, seed=0, policy=_orders_policy)
    assert not r["router"]["switches"] and r["router"]["central_share"] == 1.0


def test_rescue_contradiction_ignores_rescued_and_burnt_sites():
    from natureswarm.rescueenv.world import ix
    m = RT.make("rescue-misinfo", RT.NO_SWITCH, eng(0, _orders_policy), 0)
    for t in range(60):
        m.step(t)
    count = 0
    for sid, neg in m.neg_obs.items():
        s = m.sites[sid]
        if any(m.victims[v].state == "rescued" for v in s.victims) or m.ign[ix(s.pos)] <= 59:
            continue
        pos = m.pos_obs.get(sid, {})
        count += any(b != a and tn > tp for a, tp in pos.items() for b, tn in neg.items())
    assert m.contradicted(59) == count
    # a real site emptied by a rescue never counts, a phantom site can
    for sid in m.neg_obs:
        if any(m.victims[v].state == "rescued" for v in m.sites[sid].victims):
            assert not (m.pos_obs.get(sid) and sid in m.phantom_sids)
    assert all(not any(m.victims[v].state == "rescued" for v in m.sites[sid].victims) for sid in m.phantom_sids)


def test_reconnecting_drones_decide_for_themselves_after_the_switch():
    m = RT.make("rescue-blackout", "router-v1", eng(0, _orders_policy), 0)
    switched = None
    for t in range(30):
        m.step(t)
        if switched is None and m.mode == "roost":
            switched = t
            assert not any(d.task and d.task["kind"] == "reconnect" for d in m.drones if d.alive)
    assert switched is not None
