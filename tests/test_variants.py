"""Design variants (hierarchy-limited, bee-stop, bee-ant, flock-conditional): they run, the rule-based agents parse
their prompts, each mechanism does what its definition says, nothing leaks, and the older organizations are
unchanged (stored rule-based episodes replay exactly)."""
import dataclasses
import functools
import random
import re

import pytest

from natureswarm.natureenv.classic import classic_policy, org_named, org_of
from natureswarm.natureenv.common import (KNOCKOUTS, MAIN_ORGS, ORGS, VARIANT_PARENTS, VARIANTS, Decision, DecisionEngine,
                              org_guide, parse_decision)
from natureswarm.natureenv.missions import MISSIONS, make
from natureswarm.natureenv.nest import NestMission
from natureswarm.natureenv.run import random_policy

FAMILY_MISSIONS = ["nest-k7-loss", "nest-k4-late", "forage-renew", "trail-shortcut", "trail-block",
                   "compete-growth-vs-hierarchy", "migrate-f30-hawks", "migrate-f10"]


def eng(seed=0, policy=random_policy):
    return DecisionEngine(None, "fake", policy=policy, base_seed=seed)


@functools.lru_cache(maxsize=None)
def run(mission, org, seed=0, policy=None):
    rows = []
    pol = policy or classic_policy

    def recorder(d, rng):
        out = pol(d, rng)
        rows.append((d, dict(out)))
        return out

    e = DecisionEngine(None, "classic", policy=recorder, base_seed=seed)
    opp = DecisionEngine(None, "classic", policy=classic_policy, base_seed=seed + 7919)
    m = make(mission, ORGS[org], e, seed, opp_engine=opp)
    res = m.run()
    return rows, res, e, m


# ----------------------------------------------------------------------------- registry and guides
def test_variants_are_registered_with_their_parents():
    assert set(VARIANTS) == set(VARIANT_PARENTS) and all(v in ORGS for v in VARIANTS)
    assert all(p in MAIN_ORGS for ps in VARIANT_PARENTS.values() for p in ps)
    assert ORGS["hierarchy-limited"].kind == "hierarchy" and ORGS["hierarchy-limited"].bandwidth == 3
    assert ORGS["bee-stop"].kind == "bee" and ORGS["bee-stop"].stop > 0
    assert ORGS["bee-ant"].bee_channel and ORGS["bee-ant"].ant_channel
    assert ORGS["flock-conditional"].kind == "flock" and ORGS["flock-conditional"].conditional


def test_old_organizations_keep_their_defaults_and_guides():
    for name in MAIN_ORGS + KNOCKOUTS:
        o = ORGS[name]
        assert o.bandwidth == 0 and o.stop == 0 and not o.conditional
        assert o.bee_channel == (o.kind == "bee") and o.ant_channel == (o.kind == "ant")
    assert org_guide(ORGS["bee"]) == ("Returning agents advertise options at the nest. An advertisement's strength "
                                      "reflects how strongly its sender recommends it, and advertisements fade as they "
                                      "are repeated.")
    assert org_guide(ORGS["hierarchy"]) == "A coordinator collects every agent's reports and assigns work. Follow its orders."


def test_every_variant_has_its_own_guide_and_is_recognised():
    guides = {org_guide(ORGS[v]) for v in VARIANTS} | {org_guide(ORGS[o]) for o in MAIN_ORGS + KNOCKOUTS}
    assert len(guides) == len({org_guide(ORGS[o]) for o in MAIN_ORGS + KNOCKOUTS}) + len(VARIANTS)
    for v in VARIANTS:
        system = "You are one scout of a colony. " + org_guide(ORGS[v]) + " Scouting a cavity takes one round."
        assert org_named(system) is ORGS[v]
    for o in MAIN_ORGS:
        assert org_named("x " + org_guide(ORGS[o]) + " y") is ORGS[o]
    assert org_of("x " + org_guide(ORGS["bee"]) + " y") == ("bee", True)


def test_parser_reads_new_fields_and_never_takes_them_for_the_decision():
    d = Decision(0, 0, "", "", 17, ("SIGNAL", "MARK", "STOP", "DECISION"))
    out = parse_decision("ok\nSIGNAL: 12\nMARK: 4\nSTOP: 1\nDECISION: 3", d, random.Random(0))
    assert out["signal"] == 10.0 and out["mark"] == 4.0 and out["stop"] == 1.0 and out["decision"] == 3
    out = parse_decision("Go south, option 9.\nMARK: 4\nSTOP: 11", d, random.Random(0))
    assert out["decision"] == 9 and out["mark"] == 4.0 and out["stop"] == 11.0
    d = Decision(0, 0, "", "", 17, ("CONFIDENCE", "DECISION"))
    assert parse_decision("CONFIDENCE: 14\nDECISION: 2", d, random.Random(0))["confidence"] == 10.0


# ----------------------------------------------------------------------------- running and parsing
@pytest.mark.parametrize("mission", list(MISSIONS))
@pytest.mark.parametrize("org", VARIANTS)
def test_every_mission_runs_with_every_variant(mission, org):
    r = make(mission, ORGS[org], eng(), 0, opp_engine=eng(1)).run()
    assert r["score"] is not None and r["score"] >= 0


@pytest.mark.parametrize("mission", FAMILY_MISSIONS)
@pytest.mark.parametrize("org", VARIANTS)
def test_rule_based_agents_parse_every_variant_prompt(mission, org):
    rows, res, e, _ = run(mission, org)
    assert rows and e.parse_failures == 0 and e.cost == 0
    for d, out in rows:
        assert out["parsed"], f"{out.get('error')}\n{d.prompt}"
        for f in d.fields:
            assert out[f.lower()] is not None


def test_variant_rules_are_exercised():
    rules, fields = set(), set()
    for mission in FAMILY_MISSIONS:
        for org in VARIANTS:
            for d, out in run(mission, org)[0]:
                rules.add(out["rule"].split(":")[0].split("(")[0])
                fields |= set(d.fields)
    assert {"follow-signals", "follow-better-report", "signal-weighted"} <= rules, sorted(rules)
    assert {"STOP", "MARK", "CONFIDENCE"} <= fields


# ----------------------------------------------------------------------------- hierarchy-limited
def test_limited_coordinator_reads_three_random_scouts_and_only_their_cavities():
    rows, res, _, m = run("nest-k7-static", "hierarchy-limited", 1)
    coord = [d for d, _ in rows if d.agent == -1]
    assert len(coord) >= 2
    samples = []
    for d in coord:
        ids = [int(x) for x in re.findall(r"scout (\d+)", d.prompt.split("picked at random:", 1)[1].split("\n", 1)[0])]
        assert len(ids) == 3
        samples.append(tuple(ids))
        reports = re.findall(r"^scout (\d+) rated the cavity (.+?) \d+/10 in round", d.prompt, re.M)
        assert {int(a) for a, _ in reports} <= set(ids)
        menu = re.findall(r"^\d+\. Inspect the cavity (.+)$", d.prompt, re.M)
        assert sorted(set(menu)) == sorted({w for _, w in reports})       # no cavity it was not told about
        assert len(re.findall(r"^SCOUT \d+: <option number>$", d.prompt, re.M)) == 10   # still assigns everyone
    assert len(set(samples)) > 1                                              # a fresh sample each round
    full = [d for d, _ in run("nest-k7-static", "hierarchy", 1)[0] if d.agent == -1]
    assert all("picked at random" not in d.prompt for d in full)


def test_limited_forage_coordinator_and_leader():
    rows, *_ = run("forage-patchy", "hierarchy-limited", 0)
    for d, _ in rows:
        ids = [int(x) for x in re.findall(r"agent (\d+)", d.prompt.split("picked at random:", 1)[1].split("\n", 1)[0])]
        assert len(ids) == 3
        assert {int(a) for a in re.findall(r"^agent (\d+) at tick", d.prompt, re.M)} <= set(ids)
    rows, *_ = run("migrate-f30-hawks", "hierarchy-limited", 0)
    for d, _ in rows:
        assert "You can hear only 3 birds this time" in d.prompt
        assert len(re.findall(r"^- bird \d+:", d.prompt, re.M)) == 3


# ----------------------------------------------------------------------------- bee-stop
def _stop_policy(d, rng):
    out = classic_policy(d, rng)
    if "STOP" in d.fields:
        out["stop"] = 1.0
        if "Calls you hear" in d.prompt:          # migration: stop the first heading heard
            h = re.search(r"- a bird urges flying ([a-z-]+)", d.prompt).group(1)
            from natureswarm.natureenv.common import COMPASS16
            out["stop"] = float(COMPASS16.index(h) + 1)
    return out


def test_stop_is_asked_only_about_an_advertised_option_just_inspected():
    rows, res, _, m = run("nest-k7-static", "bee-stop", 1)
    asked = [d for d, _ in rows if "STOP" in d.fields]
    assert asked
    for d in asked:
        assert "At the nest you watched an advertisement for this cavity" in d.prompt
    for d, _ in rows:
        if "RATING" in d.fields and "STOP" not in d.fields:
            assert "At the nest you watched an advertisement" not in d.prompt
    rows, *_ = run("forage-renew", "bee-stop", 0)
    for d, _ in rows:
        if "STOP" in d.fields:
            where = re.search(r"advertising (.+?) because", d.prompt).group(1)
            assert f"Your last trip: {where}." in d.prompt and f"- an advertisement for {where}:" in d.prompt


def test_stop_signals_weaken_advertisements_by_the_stop_fraction():
    # nest: every scout signals 8 and stops whatever it was asked about
    cfg = dataclasses.replace(MISSIONS["nest-k7-static"][1], rounds=3)       # never mutate the shared configs
    m = NestMission(cfg, ORGS["bee-stop"], eng(0, _stop_policy), 3)
    seen = []
    orig = m.step

    def step(rnd):
        orig(rnd)
        seen.append((list(m.dances), [s for s in m.stops if s[0] == rnd + 1]))
    m.step = step
    m.run()
    checked = 0
    for dances, stops in seen:
        for sid, st, aid in dances:
            n = sum(1 for _, x, a in stops if x == sid and a != aid)
            if n:
                checked += 1
                assert st < 10 * 0.5 ** n + 1e-9
    assert m.stops and checked
    # forage: stops are applied to the live dances of others, never to the signaller's own
    f = make("forage-patchy", ORGS["bee-stop"], eng(0), 0)
    col = f.colonies[0]
    col.dances = [(2, 8.0, 0, 10), (2, 6.0, 1, 10), (2, 3.0, 3, 10), (3, 8.0, 2, 10)]
    f.apply_stops(col, [(2, 1), (2, 5)], 5)
    # two stops halve twice; agent 1's own stop does not count against its dance; 3 x 0.25 falls below 1 and ends
    assert col.dances == [(2, 2.0, 0, 10), (2, 3.0, 1, 10), (3, 8.0, 2, 10)]
    # migration: a stop counts only against a heading the bird heard
    rows, res, *_ = run("migrate-f30-hawks", "bee-stop", 0, _stop_policy)
    assert res["stop_signals"]


def test_bee_stop_without_stops_replays_bee_dynamics():
    def no_stop(d, rng):
        out = classic_policy(d, rng)
        if "STOP" in d.fields:
            out["stop"] = 0.0
        return out
    for mission in ("nest-k7-static", "forage-patchy", "migrate-f30-hawks"):
        a = make(mission, ORGS["bee-stop"], eng(0, no_stop), 0).run()
        b = make(mission, ORGS["bee"], eng(0, classic_policy), 0).run()
        a.pop("stop_signals", None)
        for t in a.get("trace", []):
            t.pop("stops", None)
        assert a == b, mission


# ----------------------------------------------------------------------------- bee-ant
def test_combined_design_uses_both_channels():
    def pol(d, rng):
        out = classic_policy(d, rng)
        if "MARK" in d.fields:
            out["signal"], out["mark"] = 9.0, 3.0
        return out
    m = NestMission(dataclasses.replace(MISSIONS["nest-k4-static"][1], rounds=1), ORGS["bee-ant"], eng(0, pol), 0)
    m.run()
    assert m.dances and all(st == 9.0 for _, st, _ in m.dances)
    assert m.pheromone and all(abs(v - 0.3 * round(v / 0.3)) < 1e-9 for v in m.pheromone.values())
    rows, *_ = run("nest-k4-late", "bee-ant", 0)
    both = [d.prompt for d, _ in rows if "DECISION" in d.fields and "Advertisements you watched" in d.prompt
            and "Marks you can sense" in d.prompt]
    assert both
    first = {p.index("Advertisements you watched") < p.index("Marks you can sense") for p in both}
    assert first == {True, False}                     # neither channel always comes first


# ----------------------------------------------------------------------------- flock-conditional
def test_conditional_flock_reports_only_completed_trips():
    rows, res, _, m = run("forage-patchy", "flock-conditional", 0)
    for d, _ in rows:
        for w, y in re.findall(r"heading for (.+?); it brought back ([\d.]+) from there", d.prompt):
            assert float(y) >= 0
    # a neighbour on its first trip to a place has nothing to report about it
    f = make("forage-patchy", ORGS["flock-conditional"], eng(0), 0)
    col = f.colonies[0]
    o = col.agents[1]
    o.target, o.pending = 3, ({"pid": 3, "yield": 0.9}, [(3, (0.9, 0, "plenty left"))])
    assert f.report(col, o, 3) == "it has not been there before"
    o.memory[3] = (0.5, 2, "plenty left")
    assert f.report(col, o, 3) == "it brought back 0.50 from there at tick 2"


def test_conditional_flock_shows_reported_confidence():
    rows, res, _, m = run("migrate-f30-hawks", "flock-conditional", 0)
    conf = [d for d, _ in rows if "CONFIDENCE" in d.fields]
    assert conf and all("CONFIDENCE" in d.fields for d, _ in rows)
    later = [d.prompt for d in conf if d.tick > 0]
    assert any("and it reports confidence" in p for p in later)
    nest = [d for d, _ in run("nest-k7-loss", "flock-conditional", 0)[0] if "DECISION" in d.fields]
    assert nest and all("What your neighbours currently prefer:" in d.prompt for d in nest)


