"""Targeted missions, iterated designs and reviewer-driven controls (natureenv/missions.py TARGETED; common.py
ITERATED and REVIEW): they run, the rule-based agents parse every prompt, each targeted mission differs from the
standard mission it modifies only in what it is meant to change, each new mechanism does what its definition says,
and nothing leaks into the prompts (unreliable scouts are never named as such, future or withered patches are never
named, the board shows exactly the coordinator's information)."""
import dataclasses
import functools
import re

import pytest

from natureswarm.natureenv.classic import classic_policy
from natureswarm.natureenv.common import (ITERATED, ITERATED_PARENTS, KNOCKOUTS, MAIN_ORGS, ORGS, REVIEW, SPLIT, SPLIT_PARENTS,
                              VARIANTS, DecisionEngine, org_guide)
from natureswarm.natureenv.forage import ForageMission, make_patches
from natureswarm.natureenv.migrate import MigrateMission
from natureswarm.natureenv.missions import MISSIONS, TARGETED, TARGETED_BASE, make, spec
from natureswarm.natureenv.nest import LIAR_MESSAGE, NestMission, make_sites
from natureswarm.natureenv.run import random_policy

NEW_ORGS = ITERATED + REVIEW + SPLIT


def eng(seed=0, policy=random_policy):
    return DecisionEngine(None, "fake", policy=policy, base_seed=seed)


@functools.lru_cache(maxsize=None)
def run(mission, org, seed=0):
    rows = []

    def recorder(d, rng):
        out = classic_policy(d, rng)
        rows.append((d, dict(out)))
        return out

    e = DecisionEngine(None, "classic", policy=recorder, base_seed=seed)
    opp = DecisionEngine(None, "classic", policy=classic_policy, base_seed=seed + 7919)
    m = make(mission, ORGS[org], e, seed, opp_engine=opp)
    res = m.run()
    return rows, res, e, m


# ----------------------------------------------------------------------------- registry
def test_registry_keeps_the_standard_missions_and_designs():
    assert len(MISSIONS) == 24 and not set(TARGETED) & set(MISSIONS)
    assert set(TARGETED_BASE) == set(TARGETED) and all(b in MISSIONS for b in TARGETED_BASE.values())
    assert all(o in ORGS for o in NEW_ORGS) and set(ITERATED_PARENTS) == set(ITERATED)
    for name in MAIN_ORGS + KNOCKOUTS + VARIANTS:
        o = ORGS[name]
        assert not o.reliability and o.noentry == 0 and not o.commit and not o.perbird and o.out_per_agent == 0
        assert not o.reports and not o.onlybetter
    guides = {org_guide(ORGS[o]) for o in MAIN_ORGS + KNOCKOUTS + VARIANTS}
    for o in ("bee-rel", "ant-noentry", "flock-quorum", "board"):
        assert org_guide(ORGS[o]) not in guides                # a new mechanism is described to the agents


@pytest.mark.parametrize("mission", list(TARGETED))
@pytest.mark.parametrize("org", MAIN_ORGS + KNOCKOUTS + VARIANTS + NEW_ORGS)
def test_every_targeted_mission_runs_with_every_design(mission, org):
    r = make(mission, ORGS[org], eng(), 0, opp_engine=eng(1)).run()
    assert r["score"] is not None and r["score"] >= 0


@pytest.mark.parametrize("mission", list(MISSIONS))
@pytest.mark.parametrize("org", NEW_ORGS)
def test_every_standard_mission_runs_with_every_new_design(mission, org):
    r = make(mission, ORGS[org], eng(), 0, opp_engine=eng(1)).run()
    assert r["score"] is not None and r["score"] >= 0


PARSE_CASES = ([(m, o) for m in TARGETED for o in MAIN_ORGS + NEW_ORGS]
               + [(m, o) for m in ("nest-k7-liars",) for o in ("bee-noassess", "bee-stop")]
               + [(m, o) for m in ("nest-k7-exposure",) for o in ("bee-noquorum", "flock-conditional")]
               + [(m, o) for m in ("forage-flux",) for o in ("ant-noevap", "bee-ant")]
               + [(m, o) for m in ("nest-k7-loss", "nest-k4-late", "forage-renew", "trail-shortcut",
                                   "compete-growth-vs-hierarchy", "migrate-f30-hawks") for o in NEW_ORGS])


@pytest.mark.parametrize("mission,org", PARSE_CASES)
def test_rule_based_agents_parse_every_new_prompt(mission, org):
    rows, res, e, _ = run(mission, org)
    assert rows and e.parse_failures == 0 and e.order_failures == 0 and e.cost == 0
    for d, out in rows:
        assert out["parsed"], f"{out.get('error')}\n{d.prompt}"
        for f in d.fields:
            assert out[f.lower()] is not None


def test_new_rules_and_fields_are_exercised():
    rules, fields = set(), set()
    for mission, org in PARSE_CASES:
        for d, out in run(mission, org)[0]:
            rules.add(out["rule"].split(":")[0].split("(")[0])
            fields |= set(d.fields)
    assert {"board-pool", "board-best", "board-shortest", "follow-better-report", "follow-advert"} <= rules, sorted(rules)
    assert "AVOID" in fields


# ----------------------------------------------------------------------------- shared worlds, one change each
def _strip(res):
    res = dict(res)
    for k in ("liars", "liar_target", "target_chosen", "target_q", "quality"):
        res.pop(k, None)
    return res


def test_targeted_worlds_match_their_base_missions():
    for seed in range(6):
        a = make_sites(spec("nest-k7-liars")[1], seed)
        b = make_sites(spec("nest-k7-static")[1], seed)
        c = make_sites(spec("nest-k7-exposure")[1], seed)
        assert [(s.sector, s.distance, s.attrs) for s in a] == [(s.sector, s.distance, s.attrs) for s in b] \
            == [(s.sector, s.distance, s.attrs) for s in c]
        p = make_patches(spec("trail-block-early")[1], seed)
        q = make_patches(spec("trail-block")[1], seed)
        assert [(x.route, x.distance) for x in p] == [(x.route, x.distance) for x in q]
        assert [x.blocked_from for x in p if x.blocked_from < 10 ** 8] == [18]
        assert min(p, key=lambda x: x.distance).blocked_from == 18
        h = MigrateMission(spec("migrate-f30-hawks-heavy")[1], ORGS["solitary"], eng(), seed)
        k = MigrateMission(spec("migrate-f30-hawks")[1], ORGS["solitary"], eng(), seed)
        assert h.goal == k.goal and [(x.pos, x.bias, x.informed) for x in h.birds] == [(x.pos, x.bias, x.informed) for x in k.birds]
        assert len(h.predators) == 4 and h.predators[:2] == k.predators


@pytest.mark.parametrize("org", ["solitary", "bee", "ant", "hierarchy", "broadcast", "board"])
def test_targeted_missions_without_their_change_replay_the_base_mission(org):
    """Switching off the one change gives exactly the base mission (prompts and results), so each targeted mission
    differs from its base only in that change."""
    pairs = [("nest-k7-liars", dict(liars=0)), ("nest-k7-exposure", dict(exposure=0.0, consensus=0.0)),
             ("migrate-f30-hawks-heavy", dict(hawk_zones=(), kill_prob=0.2)), ("trail-block-early", dict(block_at=0))]
    for mission, off in pairs:
        fam, cfg = spec(mission)
        base_cfg = spec(TARGETED_BASE[mission])[1]
        cfg = dataclasses.replace(cfg, name=base_cfg.name, **off)
        for seed in (0, 1):
            cls = {"nest": NestMission, "migrate": MigrateMission, "forage": ForageMission}[fam]
            a = cls(cfg, ORGS[org], DecisionEngine(None, "c", policy=classic_policy, base_seed=seed), seed).run()
            b = make(TARGETED_BASE[mission], ORGS[org], DecisionEngine(None, "c", policy=classic_policy, base_seed=seed),
                     seed).run()
            assert a == b, (mission, org, seed)


# ----------------------------------------------------------------------------- unreliable scouts
@pytest.mark.parametrize("org", ["solitary", "bee", "ant", "flock", "hierarchy", "broadcast", "board", "bee-rel"])
def test_liars_are_the_same_for_every_design_and_never_call_the_model(org):
    rows, res, e, m = run("nest-k7-liars", org, 2)
    ref = run("nest-k7-liars", "solitary", 2)[3]
    assert m.liars == ref.liars and m.liar_target == ref.liar_target and len(m.liars) == 2
    assert res["liars"] == sorted(m.liars) and res["liar_target"] == m.liar_target
    for d, _ in rows:
        assert d.agent not in m.liars                          # no decision is ever asked of an unreliable scout
        assert "unreliable" not in d.prompt and "unreliable" not in d.system and "liar" not in d.prompt.lower()
    for s in m.scouts:
        if s.aid in m.liars:
            assert set(s.memory) == {m.liar_target} and s.memory[m.liar_target][0] == 10.0


def test_liars_report_through_each_channel_and_never_count_in_decisions():
    t = run("nest-k7-liars", "solitary", 1)[3].liar_target
    _, _, _, m = run("nest-k7-liars", "bee", 1)
    _, _, _, a = run("nest-k7-liars", "ant", 1)
    where = m.sites[t].where
    rows_b = run("nest-k7-liars", "broadcast", 1)[0]
    assert any(LIAR_MESSAGE in d.prompt and where in d.prompt for d, _ in rows_b)
    rows_h = run("nest-k7-liars", "hierarchy", 1)[0]
    coord = [d.prompt for d, _ in rows_h if d.agent == -1]
    liars = sorted(run("nest-k7-liars", "hierarchy", 1)[3].liars)
    assert any(f"scout {liars[0]} rated the cavity {where} 10/10" in p for p in coord[1:])
    rows_f = run("nest-k7-liars", "flock", 1)[0]
    assert any(f"prefers the cavity {where}, rated 10/10" in d.prompt for d, _ in rows_f)
    rows_bee = run("nest-k7-liars", "bee", 1)[0]
    assert any(f"- an advertisement for the cavity {where}: strength 10 of 10" in d.prompt for d, _ in rows_bee)
    assert t in a.pheromone or a.decision is not None
    # never counted at the cavity (quorum), never voting (plurality)
    for org in ("bee", "flock-quorum"):
        m2 = make("nest-k7-liars", ORGS[org], eng(), 3)
        moves = [(s, ("visit", m2.liar_target, "") if s.aid in m2.liars else ("stay", -1, "")) for s in m2.scouts]
        decs, counts = m2.visit_decisions(0, moves)
        assert counts == {} and sorted(s.aid for s, _ in decs) == sorted(m2.liars)
        assert all(d.out["rating"] == 10.0 and d.raw == "scripted" for _, d in decs)
    m2 = make("nest-k7-liars", ORGS["solitary"], eng(), 3)
    for s in m2.scouts:
        if s.aid in m2.liars:
            s.memory, s.pref, s.pref_rating = {m2.liar_target: (10.0, 1)}, m2.liar_target, 10.0
        else:
            s.pref = -1
    assert m2.provisional() is None


def test_bee_rel_records_follower_inspections():
    rows, res, _, m = run("nest-k7-liars", "bee-rel", 0)
    assert res["record"]
    for sender, (c, n) in res["record"].items():
        assert 0 <= c <= n
    shown = [d.prompt for d, _ in rows if "this sender" in d.prompt or "followers confirmed this sender" in d.prompt]
    assert shown
    for p in shown:
        for c, n in re.findall(r"followers confirmed this sender's earlier advertisements (\d+) of (\d+) times", p):
            assert int(c) <= int(n)
    # the record is the follower inspections only: a sender's record never exceeds the number of follows of it
    assert sum(n for _, n in res["record"].values()) <= sum(1 for d, _ in rows if "RATING" in d.fields)
    assert m.reliability(-5) == 1.0
    m.record[-5] = [0, 4]
    assert m.reliability(-5) == pytest.approx(2 * 1 / 6)


# ----------------------------------------------------------------------------- exposure and quorum
def test_exposure_score_and_consensus_rule():
    for org in ("solitary", "bee", "hierarchy", "flock-quorum", "bee-noquorum"):
        rows, res, _, m = run("nest-k7-exposure", org, 1)
        assert res["score"] == pytest.approx(res["quality"] * (1 - 0.05 * res["decision_round"]))
        if res["how"] == "consensus":
            prefs = m.trace[-1]["prefs"]
            assert max(prefs.count(p) for p in set(prefs) if p >= 0) >= 7
        assert all("5 percent of its members" in (d.system if d.agent >= 0 else d.prompt) for d, _ in rows)
    m = make("nest-k7-exposure", ORGS["solitary"], eng(), 0)
    for i, s in enumerate(m.scouts):
        s.memory, s.pref, s.pref_rating = {2: (8.0, 1)}, (2 if i < 7 else -1), 8.0
    m.engine.policy = lambda d, rng: {"decision": len(d.prompt.split("\nOptions:\n")[1].split("\n\n")[0].split("\n")),
                                      "rating": 8.0, "parsed": True}
    m.step(1)
    assert m.decision is not None and m.decision[2] == "consensus"


def test_flock_quorum_commits_and_flock_conditional_does_not():
    hows = {run("nest-k7-static", "flock-quorum", s)[1]["how"] for s in range(4)}
    assert "quorum" in hows
    assert {run("nest-k7-static", "flock-conditional", s)[1]["how"] for s in range(2)} == {"plurality"}
    rows = run("nest-k7-static", "flock-quorum", 0)[0]
    assert any("other scouts at this cavity right now" in d.prompt for d, _ in rows)


# ----------------------------------------------------------------------------- foraging in flux, no-entry signals
def test_flux_patches_appear_wither_and_never_leak():
    rows, res, _, m = run("forage-flux", "ant", 0)
    ps = m.patches
    assert len(ps) == 12 and sum(p.appears == 0 for p in ps) == 3 and all(p.withers == p.appears + 24 for p in ps)
    assert res["n_trips"] > 0 and 0 <= res["empty_trips"] <= res["n_trips"]
    for d, _ in rows:
        names = {m.where(m.colonies[0], p) for p in ps if p.appears > d.tick}
        live = {m.where(m.colonies[0], p) for p in ps if p.appears <= d.tick}
        for nm in names - live:
            assert nm not in d.prompt, (d.tick, nm)
    # a withered patch is no longer found by exploring
    f = make("forage-flux", ORGS["solitary"], eng(), 0)
    col, a = f.colonies[0], f.colonies[0].agents[0]
    p = f.patches[0]
    f.start_trip(col, a, ("explore", f.sector_of(col, p), "x"), p.withers + 1)
    assert a.reveal != p.pid


def test_noentry_weakens_marks_only_when_asked():
    def pol(d, rng):
        out = classic_policy(d, rng)
        if "AVOID" in d.fields:
            out["avoid"] = 1.0
        return out
    f = make("forage-renew", ORGS["ant-noentry"], eng(0, pol), 0)
    res = f.run()
    assert res["noentry_signals"]
    rows, res, _, m = run("forage-flux", "ant-noentry", 0)
    for d, _ in rows:
        if "AVOID" in d.fields:
            where = re.search(r"AVOID: <1 to leave a no-entry mark on (.+?) because", d.prompt).group(1)
            assert f"Your last trip: {where}." in d.prompt and f"- marks toward {where}:" in d.prompt

    def never(d, rng):
        out = classic_policy(d, rng)
        if "AVOID" in d.fields:
            out["avoid"] = 0.0
        return out
    for mission in ("nest-k7-static", "forage-flux"):
        a = make(mission, ORGS["ant-noentry"], eng(0, never), 0).run()
        b = make(mission, ORGS["ant"], eng(0, classic_policy), 0).run()
        a.pop("noentry_signals")
        assert a == b, mission


# ----------------------------------------------------------------------------- board and per-bird coordinator
def test_board_shows_exactly_the_coordinators_information():
    rows, res, _, m = run("nest-k7-static", "board", 1)
    nest = [d for d, _ in rows if "DECISION" in d.fields]
    assert nest and all("Reports on the shared board" in d.prompt for d in nest)
    assert res["how"] == "plurality"                          # no central decision
    # the same state gives the same report lines to every board scout and to the coordinator
    seen = {}

    def grab(d, rng):
        if d.agent == -1:
            seen["coord"] = d.prompt
        return random_policy(d, rng)
    memories = {0: {2: (7.0, 1)}, 3: {2: (5.0, 2), 4: (9.0, 2)}, 8: {1: (2.0, 1)}}
    prompts = {}
    for org in ("board", "hierarchy"):
        mm = make("nest-k7-static", ORGS[org], eng(0, grab), 0)
        for aid, mem in memories.items():
            mm.scouts[aid].memory = dict(mem)
        mm.messages = [(3, 4, "about the cavity x: fine")]
        if org == "board":
            mm._options(mm.scouts[5], 2)
            prompts["board"] = mm._channel_text(mm.scouts[5], 2)
        else:
            mm._coordinate(2, mm.scouts)
            prompts["coord"] = seen["coord"]
    rx = re.compile(r"^scout \d+ rated the cavity .+ \d+/10 in round \d+$", re.M)
    assert sorted(rx.findall(prompts["board"])) == sorted(rx.findall(prompts["coord"])) and len(rx.findall(prompts["board"])) == 4
    assert "- scout 3: about the cavity x: fine" in prompts["board"] and "- scout 3: about the cavity x: fine" in prompts["coord"]
    rows, res, _, f = run("forage-renew", "board", 0)
    for d, _ in rows:
        block = d.prompt.split("Reports on the shared board:\n", 1)[1].split("\nOptions:", 1)[0]
        assert len([ln for ln in block.split("\n") if ln.startswith("agent ")]) <= 30
    rows, *_ = run("migrate-f30-hawks", "board", 0)
    for d, _ in rows:
        n = len(re.findall(r"^- bird \d+: ", d.prompt, re.M))
        assert n <= 9 and f"- bird {d.agent}: " not in d.prompt  # every other bird, never itself


def test_board_trip_outcome_hidden_until_return():
    f = make("forage-patchy", ORGS["board"], eng(), 3)
    col = f.colonies[0]
    a, b = col.agents[0], col.agents[1]
    p = f.patches[0]
    f.start_trip(col, a, ("go", p.pid, "x"), 0)
    assert f.where(col, p) not in f.channel_text(col, b, 1)
    f.come_home(col, a.busy_until)
    assert f.where(col, p) in f.channel_text(col, b, a.busy_until)


def test_perbird_leader_orders_each_bird_and_isolated_birds_can_be_caught():
    rows, res, e, m = run("migrate-f30-hawks", "hierarchy-perbird", 0)
    lead = [d for d, _ in rows]
    assert lead and all(len(re.findall(r"^BIRD \d+: <option number>$", d.prompt, re.M)) >= 1 for d in lead)
    assert all("keep the birds in company" in d.prompt for d in lead)
    plain = [d for d, _ in run("migrate-f30-hawks", "hierarchy", 0)[0]]
    assert all("BIRD " not in d.prompt and "keep the birds in company" not in d.prompt for d in plain)

    def scatter(d, rng):          # send every bird a different heading: they separate and hawks can take them
        out = {"decision": 1, "parsed": True}
        for i in range(10):
            out[f"bird{i}"] = 1 + (i * 3) % 16
        return out
    lost = 0
    for seed in range(6):
        r = make("migrate-f30-hawks-heavy", ORGS["hierarchy-perbird"], eng(seed, scatter), seed).run()
        lost += r["lost"]
        assert r["missing_orders"] == 0
    assert lost > 0
    r = make("migrate-f30-hawks-heavy", ORGS["hierarchy"], eng(0, scatter), 0).run()
    assert r["lost"] == 0


def test_wide_coordinator_equals_the_coordinator_at_the_standard_sizes():
    from natureswarm.natureenv.common import coord_budget
    assert coord_budget(ORGS["hierarchy"], 80) == 600 and coord_budget(ORGS["hierarchy-wide"], 10) == 600
    assert coord_budget(ORGS["hierarchy-wide"], 80) == 2000
    for mission in ("nest-k7-static", "forage-patchy", "migrate-f30-hawks"):
        a = make(mission, ORGS["hierarchy-wide"], DecisionEngine(None, "c", policy=classic_policy, base_seed=0), 0).run()
        b = make(mission, ORGS["hierarchy"], DecisionEngine(None, "c", policy=classic_policy, base_seed=0), 0).run()
        assert a == b, mission


# ----------------------------------------------------------------------------- split of the conditional flock
def _system_and_prompts(mission, org, seed=0):
    rows = run(mission, org, seed)[0]
    return {d.system for d, _ in rows}, [d for d, _ in rows]


def test_split_flocks_change_one_thing_each():
    assert set(SPLIT_PARENTS) == set(SPLIT) and all(o in ORGS for o in SPLIT)
    std, cond = org_guide(ORGS["flock"]), org_guide(ORGS["flock-conditional"])
    rep, only = org_guide(ORGS["flock-reports"]), org_guide(ORGS["flock-onlybetter"])
    assert len({std, cond, rep, only}) == 4
    # flock-reports: the conditional flock's description of what is seen, the standard flock's instruction
    assert rep.startswith(cond.split(". ")[0]) and rep.endswith(std.split(". ", 1)[1])
    # flock-onlybetter: the standard flock's description, the conditional flock's instruction to follow only better
    assert only.startswith(std.split(". ")[0] + ".") and "Follow a neighbour only when" in only
    assert ORGS["flock-reports"].shows_reports and not ORGS["flock-onlybetter"].shows_reports
    assert ORGS["flock-conditional"].shows_reports and not ORGS["flock"].shows_reports


def test_split_flocks_show_the_reports_of_their_parent():
    for mission in ("migrate-f30-hawks", "forage-patchy"):
        for org, parent in (("flock-reports", "flock-conditional"), ("flock-onlybetter", "flock")):
            _, ds = _system_and_prompts(mission, org)
            _, dp = _system_and_prompts(mission, parent)
            assert {d.fields for d in ds} == {d.fields for d in dp}, (mission, org)
            heads = {ln for d in ds for ln in d.prompt.split("\n") if ln.endswith(":") and "neighbour" in ln.lower()}
            heads_p = {ln for d in dp for ln in d.prompt.split("\n") if ln.endswith(":") and "neighbour" in ln.lower()}
            assert heads == heads_p, (mission, org, heads, heads_p)
    later = [d.prompt for d in _system_and_prompts("migrate-f30-hawks", "flock-reports")[1] if d.tick > 0]
    assert any("and it reports confidence" in p for p in later)
    assert not any("reports confidence" in d.prompt for d in _system_and_prompts("migrate-f30-hawks", "flock-onlybetter")[1])
