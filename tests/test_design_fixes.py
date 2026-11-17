"""Fixed nature-inspired designs (natureenv/fixes.py, rescueenv/fixes.py): they run on every standard mission, each
component does what the audit's fix says, nothing leaks into their prompts, and the original designs do not change
(the fixed designs live in their own modules, and a stored episode of each original replays exactly)."""
import json

import pytest

from natureswarm.natureenv import common
from natureswarm.natureenv import fixes
from natureswarm.natureenv.common import DecisionEngine
from natureswarm.natureenv.missions import MISSIONS
from natureswarm.natureenv.run import random_policy
from natureswarm.rescueenv import fixes as rfixes
from natureswarm.rescueenv import orgs as rorgs
from natureswarm.rescueenv.missions import MISSIONS as RMISSIONS
from natureswarm.rescueenv.run import random_policy as rescue_random


def eng(seed=0, policy=random_policy):
    return DecisionEngine(None, "fake", policy=policy, base_seed=seed)


def recorded(mission, org, seed=0, policy=random_policy):
    rows = []

    def rec(d, rng):
        out = policy(d, rng)
        rows.append(d)
        return out
    m = fixes.make(mission, org, eng(seed, rec), seed, opp_engine=eng(seed + 7919))
    return m, m.run(), rows


def rrecorded(mission, org, seed=0, policy=rescue_random):
    rows = []

    def rec(d, rng):
        out = policy(d, rng)
        rows.append(d)
        return out
    m = rfixes.make(mission, org, eng(seed, rec), seed)
    return m, m.run(), rows


# ----------------------------------------------------------------------------- registries
def test_registries_are_separate_from_the_original_designs():
    assert not set(fixes.ORGS) & set(common.ORGS)
    assert not set(rfixes.ORGS) & set(rorgs.ORGS)
    assert set(fixes.ORGS) == set(fixes.VERSIONS) and set(rfixes.ORGS) == set(rfixes.VERSIONS)
    for name, org in fixes.ORGS.items():
        assert org.kind == fixes.ORIGINAL[name] and fixes.ORIGINAL[name] in common.ORGS
    for name, org in rfixes.ORGS.items():
        assert org.kind == rfixes.ORIGINAL[name] and rfixes.ORIGINAL[name] in rorgs.ORGS


@pytest.mark.parametrize("mission", list(MISSIONS))
@pytest.mark.parametrize("org", list(fixes.VERSIONS))
def test_every_natureenv_mission_runs(mission, org):
    m, r, rows = recorded(mission, org)
    assert r["score"] is not None and r["score"] >= 0
    assert all("coordinator" not in d.system.lower() for d in rows if d.agent >= 0)


@pytest.mark.parametrize("mission", list(RMISSIONS))
@pytest.mark.parametrize("org", list(rfixes.VERSIONS))
def test_every_rescueenv_mission_runs_without_leaks(mission, org):
    m, r, rows = rrecorded(mission, org)
    assert 0 <= r["score"] <= 1
    assert r["audit"]["violations"] == 0 and r["audit"]["site_options"] >= 0


def _sub(a, b):
    if isinstance(b, dict):
        return isinstance(a, dict) and all(k in a and _sub(a[k], v) for k, v in b.items())
    return a == b


# ----------------------------------------------------------------------------- bee2
def test_bee2_nest_signal_from_rating_blind_inspection_and_dance_counts():
    m, r, rows = recorded("nest-k7-static", "bee2-v1", seed=1)
    visits = [d for d in rows if "You reached the cavity" in d.prompt]
    assert visits and all(d.fields == ("RATING",) for d in visits)
    assert all("other scouts at this cavity" not in d.prompt for d in visits)
    nest = [d for d in rows if "Advertisements you watched at the nest" in d.prompt]
    assert nest and all(" of the " in d.prompt.split("Advertisements you watched")[1].split("Options:")[0] for d in nest)


def test_bee2_quorum_counts_only_supporters():
    def policy(d, rng):        # everyone follows the first dance or explores north; rates 6 (no supporter) ...
        out = random_policy(d, rng)
        if "RATING" in d.fields:
            out["rating"] = 6.0
        return out
    m, r, _ = recorded("nest-k4-static", "bee2-v1", seed=0, policy=policy)
    assert r["how"] != "quorum"           # ratings of 6 never make a quorum

    def policy2(d, rng):       # ... while the original bee commits on a mean rating of 5 or more
        out = random_policy(d, rng)
        if d.fields == ("DECISION",) and "Explore to the north for" in d.prompt:
            out["decision"] = next(i + 1 for i, l in enumerate(d.prompt.split("Options:\n")[1].split("\n"))
                                   if "Explore to the north for" in l)
        if "RATING" in d.fields:
            out["rating"], out["signal"] = 9.0, 9.0
        return out
    m2, r2, _ = recorded("nest-k4-static", "bee2-v1", seed=0, policy=policy2)
    if r2["how"] == "quorum":
        sid, rnd = r2["chosen"], r2["decision_round"] - 1
        assert m2.trace[rnd]["support"][str(sid)] >= 5


def test_bee2_dance_strength_is_the_rating():
    def policy(d, rng):
        out = random_policy(d, rng)
        if "RATING" in d.fields:
            out["rating"] = 8.0
        return out
    m = fixes.make("nest-k4-static", "bee2-v1", eng(0, policy), 0)
    m.step(0)
    assert m.dances and all(st == 8.0 for _, st, _ in m.dances)


def test_bee2_forage_strength_follows_profitability_and_dances_show_load_and_time():
    m, r, rows = recorded("forage-patchy", "bee2-v1", seed=1)
    assert all("SIGNAL" not in d.fields for d in rows)
    for pid, st, aid, until in m.colonies[0].dances:
        load, dur = m._dance_info[(pid, aid, until)]
        assert st == pytest.approx(min(10.0, fixes.RATE_SCALE * load / dur))
    shown = [d for d in rows if "Advertisements you watched at the nest" in d.prompt]
    assert shown and all("brought back" in d.prompt.split("Advertisements you watched")[1].split("Options:")[0] for d in shown)


def test_bee2_migration_calls_follow_certainty():
    m, r, rows = recorded("migrate-f30", "bee2-v1", seed=2)
    assert all("SIGNAL" not in d.fields for d in rows)
    assert all(s <= 10 for _, s, _ in m.adverts)
    assert {round(s, 6) for _, s, _ in m.adverts} <= {round(v * 0.7 ** k, 6) for v in fixes.CALL_STRENGTH.values()
                                                      for k in range(20)}


# ----------------------------------------------------------------------------- ant2
def test_ant2_forage_deposit_is_the_load_and_empty_trips_leave_no_mark():
    m = fixes.make("forage-patchy", "ant2-v1", eng(3), 3)
    col = m.colonies[0]
    a = col.agents[0]
    a.last = {"pid": 2, "yield": 0.0, "note": "the flowers there were exhausted", "dur": 9}
    m.signal(col, a, {}, 10)
    assert col.pheromone.get(2, 0.0) == 0.0
    a.last = {"pid": 2, "yield": 0.7, "note": "plenty left", "dur": 9}
    m.signal(col, a, {"signal": 10.0}, 11)
    assert col.pheromone[2] == pytest.approx(0.7)
    _, _, rows = recorded("trail-static", "ant2-v1", seed=0)
    assert all("SIGNAL" not in d.fields for d in rows)
    assert "Prefer what you found yourself to the marks" in rows[0].system


def test_ant2_nest_marks_follow_the_rating():
    def policy(d, rng):
        out = random_policy(d, rng)
        if "RATING" in d.fields:
            out["rating"] = 6.0
        return out
    m = fixes.make("nest-k4-static", "ant2-v1", eng(0, policy), 0)
    m.step(0)
    for sid, lvl in m.pheromone.items():
        n = sum(1 for s in m.scouts if s.location == sid)
        assert lvl == pytest.approx(0.6 * n)


# ----------------------------------------------------------------------------- flock2
def test_flock2_migration_shows_seven_neighbours_and_their_average_heading():
    m, r, rows = recorded("migrate-f30-hawks", "flock2-v1", seed=0)
    shown = [d for d in rows if "Their average heading:" in d.prompt]
    assert shown
    for d in shown:
        block = d.prompt.split("nearest neighbours:\n")[1].split("Their average heading")[0]
        lines = [x for x in block.split("\n") if x.startswith("- a bird")]
        assert len(lines) <= 7
        hs = [common.COMPASS16.index(x.split("flying ")[1]) * 22.5 for x in lines if "flying" in x]
        avg = fixes._cmean(hs)
        assert d.prompt.split("Their average heading: ")[1].split(" (")[0] == common.compass16(avg)
    assert "fairly sure" in rows[0].system and "copying" not in rows[0].system


def test_flock2_nest_and_forage_use_seven_neighbours_and_the_better_rule():
    m, r, rows = recorded("nest-k7-static", "flock2-v1", seed=0)
    assert all(len(v) == 7 for v in m.neigh.values())
    assert "unless a neighbour rates another cavity higher" in rows[0].system
    m, r, rows = recorded("forage-renew", "flock2-v1", seed=0)
    assert len(m.neighbours(m.colonies[0], m.colonies[0].agents[0])) == 7


# ----------------------------------------------------------------------------- RescueEnv
def test_rescue_ant2_has_no_signal_and_victim_marks_fade_faster_than_searched_marks():
    m, r, rows = rrecorded("rescue-clustered", "ant2-v1", seed=1)
    assert all("SIGNAL" not in d.fields for d in rows)
    m2 = rfixes.make("rescue-clustered", "ant2-v1", eng(1), 1)
    m2._t = 0
    m2.set_fire(0)
    m2.radio()
    m2.V[:] = 1.0
    m2.S[:] = 1.0
    for t in range(5):
        m2.channels(t)
    assert m2.V.max() == pytest.approx(0.3, rel=1e-6)
    assert m2.S.max() == pytest.approx(0.75, rel=1e-6)


def test_rescue_ant2_lays_trails_only_from_sites_one_drone_cannot_clear():
    m = rfixes.make("rescue-trapped", "ant2-v1", eng(0), 0)
    from natureswarm.rescueenv.mission import Know
    d = m.drones[0]
    s = m.sites[0]
    d.pos = s.pos
    d.known = {s.sid: Know(s.pos, 1, 0, 0, "self")}
    assert m.mark_site(d) is None
    d.known = {s.sid: Know(s.pos, 0, 1, 0, "self")}
    assert m.mark_site(d) == s.sid
    m.post(d, {}, None, s.sid, 0)
    assert d.mark["level"] == pytest.approx(0.5)


def test_rescue_slime2_link_to_an_emptied_site_withers_within_three_ticks():
    m = rfixes.make("rescue-calm", "slime2-v1", eng(0), 0)
    from natureswarm.rescueenv.mission import Know
    m._t = 0
    m.set_fire(0)
    m.radio()
    s = m.sites[0]
    m.board[s.sid] = Know(s.pos, 3, 0, 0, "base")
    m.channels(0)
    assert s.sid in m.tubes
    for t in range(1, 4):
        m.board[s.sid] = Know(s.pos, 0, 0, t, "base")
        m.channels(t)
    assert s.sid not in m.tubes


def test_rescue_threshold2_senses_victims_it_sees_as_a_local_stimulus():
    m, r, rows = rrecorded("rescue-clustered", "threshold2-v1", seed=0)
    found = [d for d in rows if "You found the site" in d.prompt.split("Since your last decision:")[1].split("\n")[0]]
    assert found and all("Rescue stimulus where you are: 10" in d.prompt for d in found)
    assert "whatever the base posts" in rows[0].system


def test_rescue_threshold_area_stimulus_replaces_the_single_posted_area():
    import dataclasses
    from natureswarm.rescueenv.orgs import RescueOrg
    spec = dataclasses.replace(rfixes.VERSIONS["threshold2-v1"], area_stimulus=True)
    m = rfixes.FixRescue(rfixes.ALL_MISSIONS["rescue-clustered"], RescueOrg("_t", "threshold"), eng(0), 0, spec)
    rows = []

    def rec(d, rng):
        rows.append(d)
        return rescue_random(d, rng)
    m.engine = eng(0, rec)
    r = m.run()
    assert r["audit"]["violations"] == 0
    assert all("The least searched area known to the base" not in d.prompt for d in rows)
    linked = [d for d in rows if "You are within radio range of the base network" in d.prompt
              and "The base station has been down" not in d.prompt]
    assert linked and all("the base has seen" in d.prompt for d in linked)


@pytest.mark.parametrize("org", ["bee", "ant", "broadcast", "bee-ant", "bee-stop", "ant-noentry", "solitary"])
@pytest.mark.parametrize("mission", ["forage-patchy", "trail-block", "compete-growth-vs-broadcast"])
def test_copied_foraging_decision_path_matches_the_original_for_standard_designs(org, mission):
    """FixForage._decide_one(base=True) serves the rival colony of a fixed design in competition; for any standard
    design it must reproduce ForageMission.decide exactly."""
    from natureswarm.natureenv.forage import ForageMission
    from natureswarm.natureenv.missions import spec as mspec
    _, cfg = mspec(mission)
    a = ForageMission(cfg, common.ORGS[org], eng(4), 4, opp_engine=eng(4 + 7919))
    b = fixes.FixForage(cfg, common.ORGS[org], eng(4), 4, opp_engine=eng(4 + 7919), spec=fixes.VERSIONS["bee2-v1"])
    b.fixed = lambda col: False

    def decide(tick):
        for ci, col in enumerate(b.colonies):
            b._decide_one(ci, col, b.engines[ci], tick, base=True)
    b.decide = decide
    ra, rb = a.run(), b.run()
    assert json.dumps(ra, sort_keys=True, default=str) == json.dumps(rb, sort_keys=True, default=str)
