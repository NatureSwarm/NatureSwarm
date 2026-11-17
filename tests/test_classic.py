"""Classic rule-based agents (natureenv/classic.py): every prompt type parses and every answer is in range.

The prompts come from running episodes with the classic policy itself (no LLM, client=None), one mission per
family plus the variants whose prompts differ (cavity loss and late cavity, trails with a shortcut, a rival colony
with a coordinator, predators), under every organization including the knockouts.
"""
import functools
import random
import re

import pytest

from natureswarm.natureenv.classic import (ATTR_VALUES, PRIOR_SCORE, circmean, classic_policy, heading_option, org_of,
                               parse_attributes, rate_cavity, signal_block)
from natureswarm.natureenv.common import (COMPASS16, KNOCKOUTS, MAIN_ORGS, ORG_GUIDE, ORGS, Decision, DecisionEngine,
                              org_guide)
from natureswarm.natureenv.missions import MISSIONS, make
from natureswarm.natureenv.nest import WEIGHTS, describe, quality

FAMILY_MISSIONS = ["nest-k7-loss", "nest-k4-late", "forage-renew", "trail-shortcut", "compete-growth-vs-hierarchy",
                   "migrate-f30-hawks"]
ALL_ORGS = MAIN_ORGS + KNOCKOUTS


@functools.lru_cache(maxsize=None)
def run(mission, org, seed=0):
    rows = []

    def recorder(d, rng):
        out = classic_policy(d, rng)
        rows.append((d, dict(out)))
        return out

    eng = DecisionEngine(None, "classic", policy=recorder, base_seed=seed)
    opp = DecisionEngine(None, "classic", policy=recorder, base_seed=seed + 7919)
    res = make(mission, ORGS[org], eng, seed, opp_engine=opp).run()
    return rows, res, eng, opp


def coordinator_lists(prompt, who):
    return {int(m.group(1)): len(m.group(2).split(" | "))
            for m in re.finditer(rf"^{who} (\d+) options: (.*)$", prompt, re.M)}


def check(d, out):
    assert out["parsed"], f"{out.get('error')}\n--- prompt ---\n{d.prompt}"
    assert 1 <= out["decision"] <= max(1, d.n_options)
    for f in d.fields:
        v = out[f.lower()]
        assert v is not None
        if f in ("RATING", "SIGNAL"):
            assert 0.0 <= v <= 10.0
    if d.want_message:
        assert isinstance(out["message"], str) and out["message"]
    for who, key in (("Scout", "scout"), ("Agent", "agent")):
        lists = coordinator_lists(d.prompt, who)
        for aid, n in lists.items():
            assert 1 <= out[f"{key}{aid}"] <= n, (who, aid, out)
        if who == "Scout" and lists:
            assert 0 <= out["commit"] <= next(iter(lists.values()))


@pytest.mark.parametrize("mission", FAMILY_MISSIONS)
@pytest.mark.parametrize("org", ALL_ORGS)
def test_policy_parses_every_prompt(mission, org):
    rows, res, eng, opp = run(mission, org)
    assert rows, "no decisions were made"
    for d, out in rows:
        check(d, out)
    assert eng.parse_failures == 0 and opp.parse_failures == 0
    assert eng.cost == 0 and eng.prompt_tokens == 0 and not eng.log      # no LLM was called
    assert res["score"] is not None


def test_every_rule_and_prompt_variant_is_exercised():
    rules = set()
    for mission in FAMILY_MISSIONS:
        for org in ALL_ORGS:
            rules |= {out["rule"].split(":")[0].split("(")[0] for _, out in run(mission, org)[0]}
    rules = {r if not r.startswith("assess") else "assess" for r in rules}
    for r in ["preference-function", "occupied", "advertised-strength", "follow-advert", "follow-mark",
              "follow-neighbour", "follow-discussed", "re-inspect-best", "explore", "assess", "best-rate",
              "shortest-trip", "align", "goal-in-sight", "pool", "signal-weighted", "copy-neighbours", "copy"]:
        assert r in rules, (r, sorted(rules))


def test_followed_advertisement_is_rated_at_its_strength():
    rows = [(d, o) for d, o in run("nest-k7-loss", "bee-noassess")[0] if o["rule"] == "advertised-strength"]
    assert rows
    for d, o in rows:
        st = float(re.search(r"advertisement of strength (\d+) of 10", d.prompt).group(1))
        assert o["rating"] == st and o["signal"] == (st if st >= 6 else 0.0)


def test_attribute_parser_reads_every_phrasing():
    for name, values in ATTR_VALUES.items():
        for v in values:
            for s in range(40):                      # enough draws to hit every phrasing of describe()
                text = describe(name, v, random.Random(s))
                assert parse_attributes(text) == ({name: v}, []), text
    # the bucket phrasing mentions '10 litres' for every volume, and 'at the bottom' appears in the wet phrasing
    assert parse_attributes("Filling the inside would take about 4 buckets of water (a bucket holds 10 litres).")[0] == {"volume": 40}
    assert parse_attributes("Water has pooled at the bottom; the walls are wet.")[0] == {"dryness": "wet"}
    attrs, unknown = parse_attributes("The entrance hole is about 12 square centimetres. Lichen covers the outer bark.")
    assert attrs == {"entrance": 12} and unknown == []


def test_rating_is_the_colony_preference_function():
    full = {"volume": 40, "entrance": 60, "position": "middle", "height": 2.5, "dryness": "wet", "draught": "sealed"}
    assert rate_cavity(full) == pytest.approx(10 * quality(full))
    assert rate_cavity({}) == pytest.approx(10 * sum(w * PRIOR_SCORE[k] for k, w in WEIGHTS.items()))
    assert rate_cavity({"volume": 40}) > rate_cavity({}) > rate_cavity({"dryness": "wet"})


def test_migration_alignment_weights():
    assert heading_option(0) == 1 and heading_option(90) == 5 and heading_option(359) == 1
    assert circmean([(0, 2.0), (90, 1.0)]) == pytest.approx(26.565, abs=1e-3)
    system = "You are one of 10 migrating birds flying to wintering grounds you cannot yet see. " + ORG_GUIDE["flock"]
    prompt = ("Time 8 of 48. You have flown 6 units toward the north of the start.\n"
              "Your sense of direction says the wintering grounds lie toward the north; you are fairly sure of it.\n"
              "The birds nearest to you:\n- a bird beside you, flying east\n- a bird 2 units to your west, holding position\n"
              "Choose your heading for the next stretch.\nOptions:\n"
              + "\n".join(f"{i + 1}. Fly {h}" for i, h in enumerate(COMPASS16)) + "\n17. Hold position\n\nDECISION: <option number>")
    out = classic_policy(Decision(0, 8, system, prompt, 17, ("DECISION",), default=17), random.Random(0))
    assert out["parsed"] and out["decision"] == 2             # 26.6 degrees -> north-north-east
    seen = prompt.replace("Your sense of direction says the wintering grounds lie toward the north; you are fairly sure of it.",
                          "You can now see the wintering grounds to the south-west, about 20 units away.")
    out = classic_policy(Decision(0, 8, system, seen, 17, ("DECISION",), default=17), random.Random(0))
    assert out["parsed"] and out["decision"] == 11            # straight for the goal


def test_coordinator_commits_through_the_policy_path():
    hows = [run("nest-k4-static", "hierarchy", s)[1]["how"] for s in range(3)]
    assert "coordinator" in hows


def test_unknown_prompt_is_reported_as_a_parse_failure():
    out = classic_policy(Decision(0, 0, "something else", "no options here", 3, ("DECISION",), default=3), random.Random(0))
    assert out == {"decision": 3, "parsed": False, "error": out["error"]}
    assert set(MISSIONS) >= set(FAMILY_MISSIONS)


def test_organization_is_read_from_the_guide_text():
    for name, org in ORGS.items():
        system = "You are one scout of a colony. " + org_guide(org) + " Scouting a cavity takes one round."
        assert org_of(system) == (org.kind, org.separation if org.kind == "flock" else True), name
    assert org_of("no guide here") is None


def test_flock_without_separation_copies_instead_of_comparing():
    for mission in ("nest-k7-loss", "forage-renew", "migrate-f30-hawks"):
        sep = {o["rule"] for _, o in run(mission, "flock")[0]}
        nosep = {o["rule"] for _, o in run(mission, "flock-nosep")[0]}
        assert not any(r.startswith("copy") for r in sep), (mission, sep)
        assert any(r.startswith("copy") for r in nosep), (mission, nosep)


def test_signal_blocks_cover_known_destinations_and_both_formats():
    nest = ("Advertisements you watched at the nest:\n"
            "- an advertisement for the cavity to the east, about 23 units from the nest: strength 7 of 10\nOptions:")
    assert signal_block(nest, "bee", r"to the [a-z-]+, about \d+ units from the nest", "the cavity ") == {
        "to the east, about 23 units from the nest": 7.0}
    trail = ("Marks you can sense from the nest:\n- marks toward the path under the bramble hedge: mark strength 1.5\n"
             "- marks toward the patch to the north, about 12 units from the nest: mark strength 0.4\nOptions:")
    assert signal_block(trail, "ant", r"(?:the patch to the [a-z-]+, about \d+ units from the nest|the path [a-z ]+?)") == {
        "the path under the bramble hedge": 1.5, "the patch to the north, about 12 units from the nest": 0.4}
    assert signal_block("You sense no marks.\nOptions:", "ant", "x") == {}
    with pytest.raises(ValueError):
        signal_block("Options:", "bee", "x")                 # a bee or ant prompt must show the block
    # signals on routes the agent already knows reach the choice: bee and ant agents choose among the routes
    # in proportion to their signals, so they no longer behave like solitary agents on trails
    rows = [o for _, o in run("trail-shortcut", "ant")[0] if o["rule"] == "signal-weighted"]
    assert rows
    for org in ("bee", "ant"):
        assert run("trail-shortcut", org)[1]["food"] != run("trail-shortcut", "solitary")[1]["food"]


def test_trail_signal_is_graded_by_trip_time():
    sigs = {}
    for d, o in run("trail-shortcut", "ant")[0]:
        m = re.search(r"You brought back ([\d.]+) units; the round trip took (\d+) ticks", d.prompt)
        if m and "signal" in o:
            sigs.setdefault(int(m.group(2)), []).append(o["signal"])
            assert o["signal"] == pytest.approx(min(10.0, 100 * float(m.group(1)) / int(m.group(2))), abs=0.01)
    assert len(sigs) >= 2 and max(sigs) > min(sigs)
    assert sum(sigs[max(sigs)]) / len(sigs[max(sigs)]) < sum(sigs[min(sigs)]) / len(sigs[min(sigs)])
