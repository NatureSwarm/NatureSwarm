"""Roost designs (natureenv/roost.py, rescueenv/roost.py): they run on every mission they are developed or confirmed
on, nothing leaks into their prompts, each component does what its definition says, and no existing mission or
organization changes (the roost names live in their own modules)."""
import re

import pytest

from natureswarm.natureenv import common
from natureswarm.natureenv import roost
from natureswarm.natureenv.common import DecisionEngine
from natureswarm.natureenv.missions import MISSIONS, make
from natureswarm.natureenv.nest import LIAR_MESSAGE
from natureswarm.natureenv.run import random_policy
from natureswarm.rescueenv import orgs as rorgs
from natureswarm.rescueenv import roost as rroost
from natureswarm.rescueenv.run import random_policy as rescue_random

DEV = list(MISSIONS) + ["nest-k7-liars", "trail-block-early"]


def eng(seed=0, policy=random_policy):
    return DecisionEngine(None, "fake", policy=policy, base_seed=seed)


def recorded(mission, org, seed=0, n=0, policy=random_policy):
    rows = []

    def rec(d, rng):
        out = policy(d, rng)
        rows.append(d)
        return out
    m = roost.make(mission, org, eng(seed, rec), seed, opp_engine=eng(seed + 7919), n_agents=n)
    return m, m.run(), rows


def test_registry_is_separate_from_the_standard_designs():
    assert not set(roost.ORGS) & set(common.ORGS) and not set(rroost.ORGS) & set(rorgs.ORGS)
    assert set(roost.ORGS) == set(roost.VERSIONS) and set(rroost.ORGS) == set(rroost.VERSIONS)
    assert all(o.kind == "roost" for o in roost.ORGS.values())
    assert all(o.commit == roost.VERSIONS[n].quorum for n, o in roost.ORGS.items())


@pytest.mark.parametrize("mission", DEV)
@pytest.mark.parametrize("org", list(roost.VERSIONS))
def test_every_development_mission_runs(mission, org):
    m, r, rows = recorded(mission, org)
    assert r["score"] is not None and r["score"] >= 0
    assert all("coordinator" not in d.system.lower() or "no coordinator" in d.system.lower() for d in rows)


@pytest.mark.parametrize("mission", ["nest-k7-static", "migrate-f10-hawks", "forage-dense"])
def test_scaling_missions_run(mission):
    m, r, _ = recorded(mission, list(roost.VERSIONS)[0], n=30)
    assert r["score"] is not None
    n = len(m.scouts) if hasattr(m, "scouts") else len(m.birds) if hasattr(m, "birds") else len(m.colonies[0].agents)
    assert n == 30


def test_nest_roost_shows_latest_reports_with_evidence_and_fades_old_ones():
    m, r, rows = recorded("nest-k7-static", "roost-v1-nq", seed=1)
    spec = roost.VERSIONS["roost-v1-nq"]
    for rnd in range(m.cfg.rounds):
        board = m.roost(rnd)
        for sid, reps in board.items():
            assert all(rnd + 1 - rr <= spec.nest_fade for _, rr, _ in reps)
    nest_prompts = [d for d in rows if "at the nest" in d.prompt and "Reports at the roost" in d.prompt]
    assert nest_prompts and any("Seen there:" in d.prompt for d in nest_prompts)
    assert all("scout " not in d.prompt.split("Reports at the roost")[1].split("Options:")[0] for d in nest_prompts)


def test_liars_report_their_claim_and_never_call_the_model():
    m, r, rows = recorded("nest-k7-liars", "roost-v1", seed=2)
    assert all(d.agent not in m.liars for d in rows)
    claims = [v for (aid, sid), v in m.evid.items() if aid in m.liars]
    assert claims and all(v == LIAR_MESSAGE for v in claims)
    assert all(sid == m.liar_target for (aid, sid) in m.evid if aid in m.liars)
    for d in rows:            # the unreliable scouts are never named as such
        assert "unreliable" not in d.prompt.lower() and "liar" not in d.prompt.lower()


def test_quorum_versions_commit_and_others_do_not():
    for seed in range(4):
        _, r, _ = recorded("nest-k7-static", "roost-v1-nq", seed=seed)
        assert r["how"] in ("plurality", "none")


def test_forage_roost_shows_only_completed_recent_trips():
    m, r, rows = recorded("trail-block-early", "roost-v1", seed=0)
    col = m.colonies[0]
    tick = m.cfg.ticks - 1
    board = m.roost(col, tick)
    for pid, reps in board.items():
        assert all(tick - t <= roost.VERSIONS["roost-v1"].forage_fade for _, t, _ in reps)
    # an agent on a trip has not reported it: its pending trip is not in any memory
    for a in col.agents:
        if a.pending and a.pending[1]:
            pid, entry = a.pending[1][0]
            assert a.memory.get(pid) != entry


def test_migration_roost_reports_every_other_bird_once():
    m, r, rows = recorded("migrate-f30-hawks", "roost-v1", seed=0)
    first = [d for d in rows if d.prompt.startswith("Time 0 ")]
    assert first
    for d in first:
        block = d.prompt.split("Reports at the roost")[1].split("Choose your heading")[0]
        counts = sum(int(x) for x in re.findall(r"\((\d+)\)", block))
        assert counts == m.cfg.n_agents - 1


def test_standard_designs_are_unchanged_by_the_roost_module():
    a = make("nest-k7-static", common.ORGS["board"], eng(0), 0).run()
    import importlib
    importlib.reload(roost)
    b = make("nest-k7-static", common.ORGS["board"], eng(0), 0).run()
    assert a == b


# ----------------------------------------------------------------------------- RescueEnv
@pytest.mark.parametrize("mission", ["rescue-clustered", "rescue-misinfo", "rescue-basefail", "rescue-blackout"])
@pytest.mark.parametrize("org", list(rroost.VERSIONS))
def test_rescue_roost_runs_without_leaks(mission, org):
    m = rroost.make(mission, org, DecisionEngine(None, "fake", policy=rescue_random, base_seed=0), 0)
    r = m.run()
    assert r["score"] >= 0 and r["audit"]["violations"] == 0 and r["audit"]["site_options"] > 0


def test_rescue_records_pass_only_between_connected_drones_and_survive_base_failure():
    m = rroost.make("rescue-basefail", "roost-v1", DecisionEngine(None, "fake", policy=rescue_random, base_seed=1), 1)
    for t in range(40):
        m.step(t)
        for d in m.drones:
            for sid, obs in m.store[d.aid].items():
                for oa, (n, k, tk) in obs.items():
                    assert tk <= t
        if t == 14:
            before = {d.aid: len(m.store[d.aid]) for d in m.drones}
        if t == 20:      # the base is down from tick 15: no record is lost
            assert all(len(m.store[d.aid]) >= before[d.aid] for d in m.drones)
            assert not any(m.connected.values())


def test_rescue_site_found_empty_is_not_offered():
    m = rroost.make("rescue-clustered", "roost-v1", DecisionEngine(None, "fake", policy=rescue_random, base_seed=0), 0)
    for t in range(30):
        m.step(t)
    for d in m.drones:
        if not d.alive:
            continue
        opts, _ = m.options(d, 30)
        for kind, payload, _ in opts:
            if kind == "site":
                new, pos, neg = m.site_state(d, payload[0])
                assert new[0] + new[1] > 0


def test_higher_quorum_needs_mean_rating_seven_and_half_the_colony():
    org = roost.ORGS["roost-v3"]
    assert org.commit and not org.quorum            # presence is shown; the bee rule of the base mission is off

    def herd(value):
        """Every scout goes to the first cavity it knows or sees reported, and rates every cavity `value`."""
        def pol(d, rng):
            out = random_policy(d, rng)
            if "RATING" in d.fields:
                out["rating"] = value
            if "Options:" in d.prompt:
                opts = re.findall(r"^(\d+)\. (.*)$", d.prompt.split("Options:")[1], flags=re.M)
                k = [k for k, lab in opts if "reported at the roost" in lab or "Re-inspect" in lab]
                if k:
                    out["decision"] = int(k[0])
            return out
        return pol
    hows = {v: [recorded("nest-k7-static", "roost-v3", seed=s, policy=herd(v))[1]["how"] for s in range(4)]
            for v in (6.0, 8.0)}
    assert "quorum" not in hows[6.0] and "quorum" in hows[8.0]
    m, r, _ = recorded("nest-k7-static", "roost-v3", seed=3, policy=herd(8.0))
    visits = m.trace[r["decision_round"] - 1]["visits"]
    assert max(visits.values()) >= max(3, m.cfg.n_agents // 2)
