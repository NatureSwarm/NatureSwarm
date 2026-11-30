"""The eight harder held-out missions of NatureEnv (natureswarm/natureenv/hard.py; paper Supplementary Note 17).

No model is called: episodes run with the rule-based policy (hard_policy) or, for NatureSwarm, network-wide sharing (code name
roost), a policy that draws a valid option at random. The first test replays 144 rule-based episodes whose results were
pinned with the code that produced the paper's results (tests/golden/natureenv_hard.json), to show that the missions
here are that code; tests/test_golden.py does the same for the standard and targeted missions, which this module
leaves unchanged.
"""
import json
import sys
import math
from pathlib import Path

import pytest

from natureswarm.natureenv.classic import classic_policy
from natureswarm.natureenv.common import MAIN_ORGS, ORGS, DecisionEngine
from natureswarm.natureenv.hard import (HARD, HARD_BASE, HardMigrate, PASS_NAMES, RISK_NOTE, hard_policy, make_hard,
                            make_sites_hard, maze_routes, risk_patches)
from natureswarm.natureenv.missions import MISSIONS, TARGETED, make, spec
from natureswarm.natureenv.run import random_policy

ROOT = Path(__file__).resolve().parents[1]


def run(mission, design, seed=0, policy=hard_policy):
    rows = []

    def recorder(d, rng):
        out = policy(d, rng)
        rows.append((d, dict(out)))
        return out

    eng = DecisionEngine(None, "rule", policy=recorder, base_seed=seed)
    opp = DecisionEngine(None, "rule", policy=hard_policy, base_seed=seed + 7919)
    org = design if design.startswith("roost") else ORGS[design]
    m = make_hard(mission, org, eng, seed, opp_engine=opp if HARD[mission][0] == "compete" else None)
    return m, m.run(), eng, rows


EXACT = pytest.mark.skipif(sys.version_info < (3, 12), reason="float sums differ before Python 3.12 (see tests/test_golden.py)")
PINS = json.loads((ROOT / "tests" / "golden" / "natureenv_hard.json").read_text())["episodes"]


@EXACT
@pytest.mark.parametrize("mission", sorted({p["mission"] for p in PINS}))
def test_rule_based_episodes_equal_the_pinned_ones(mission):
    from natureswarm import run_natureenv
    for p in [p for p in PINS if p["mission"] == mission]:
        rec = run_natureenv(p["mission"], p["design"], seed=p["seed"])
        res = rec["result"]
        for key in ("score", "food", "share"):
            if p[key] is not None:
                assert res[key] == pytest.approx(p[key], abs=1e-12), (p["mission"], p["design"], p["seed"], key)
        assert rec["llm"]["calls"] == p["calls"] and not rec["policy"]["random_fallbacks"]


def test_the_stored_summary_of_the_papers_run_is_consistent(capsys):
    from natureswarm.experiments import natureenv_hard as X
    S = X.paper_summary()
    assert S["episodes"] == 672 == len(S["missions"]) * len(S["designs"]) * len(S["models"]) * len(S["seeds"])
    assert S["missions"] == list(HARD) and sorted(S["designs"]) == sorted(X.DESIGNS)
    for d in S["designs"]:                                        # the pooled score is the mean of the eight missions
        assert S["score_all"][d] == pytest.approx(sum(S["score_by_mission"][m][d] for m in S["missions"]) / 8, abs=1e-4)
    assert max(S["score_all"], key=S["score_all"].get) == "coordinator"
    assert not any(r["ci95"][0] > 0 for r in S["minus_coordinator"])          # no design above it with an interval that excludes zero
    assert X.main(["--paper"]) == 0
    out = capsys.readouterr().out
    assert "672 episodes" in out and "NatureSwarm, network-wide sharing" in out and "nothing is run" in out


def test_registry():
    assert len(HARD) == 8 and not set(HARD) & (set(MISSIONS) | set(TARGETED))
    assert len(MISSIONS) == 24                                   # 'all' still means the 24 standard missions
    fams = [fam for fam, _ in HARD.values()]
    assert all(fams.count(f) == 2 for f in ("nest", "forage", "compete", "migrate"))
    for name, base in HARD_BASE.items():
        assert spec(base)[0] == HARD[name][0]                    # each is derived from a mission of its family
        assert spec(name) == HARD[name]


def test_hard_policy_is_the_classic_policy_elsewhere():
    for mission in ("nest-k7-static", "trail-block", "migrate-f30-hawks"):
        for org in ("flock", "hierarchy"):
            a = make(mission, ORGS[org], DecisionEngine(None, "r", policy=classic_policy, base_seed=1), 1).run()
            b = make(mission, ORGS[org], DecisionEngine(None, "r", policy=hard_policy, base_seed=1), 1).run()
            assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


@pytest.mark.parametrize("mission", list(HARD))
def test_every_organization_runs_and_every_prompt_parses(mission):
    for org in MAIN_ORGS:
        m, res, eng, rows = run(mission, org)
        assert eng.calls > 0 and eng.parse_failures == 0, (mission, org)
        assert all(out.get("parsed", True) for _, out in rows)
        score = res["share"] if HARD[mission][0] == "compete" else res["score"]
        assert score >= 0 and (HARD[mission][0] == "forage" or score <= 1.0 + 1e-9)
        again = run(mission, org)[1]
        assert json.dumps(res, sort_keys=True, default=str) == json.dumps(again, sort_keys=True, default=str)


@pytest.mark.parametrize("mission", list(HARD))
def test_natureswarm_runs_through_its_own_channel(mission):
    m, res, eng, rows = run(mission, "roost-v3", policy=random_policy)
    assert type(m).__mro__[1].__name__.startswith("_Hard") and "Roost" in type(m).__mro__[2].__name__
    assert eng.calls > 0 and "roost" in rows[0][0].system
    assert res["score"] >= 0


def test_rival_cavities():
    _, cfg = HARD["nest-k12-rival"]
    for seed in range(12):
        sites = make_sites_hard(cfg, seed)
        assert len(sites) == 12 and len({(s.sector, round(s.distance)) for s in sites}) == 12
        rest = sorted(sites[:-1], key=lambda s: -s.q)
        best, twin = rest[0], rest[1]
        assert abs(best.q - twin.q) < 1e-9 and best.attrs != twin.attrs
        assert (best.sector - twin.sector) % 8 == 4                       # opposite directions
        assert all(s.q <= best.q - 0.08 + 1e-9 for s in rest[2:]) and sites[-1].attrs["dryness"] == "wet"
    _, glimpse = HARD["nest-k12-glimpse"]
    g = sorted(make_sites_hard(glimpse, 0)[:-1], key=lambda s: -s.q)
    assert g[0].q - g[1].q >= 0.08 - 1e-9 and glimpse.attrs_per_visit == 1 and glimpse.rounds == 6


def test_split_swarm_counts_only_the_scouts_behind_the_choice():
    for seed in range(4):
        m, res, _, _ = run("nest-k12-rival", "solitary", seed)
        if res["how"] == "plurality":
            assert math.isclose(res["score"], res["unsplit_score"] * res["support"])
        else:
            assert "unsplit_score" not in res
    assert any(run("nest-k12-rival", "solitary", s)[1]["how"] == "plurality" for s in range(4))


def test_maze_routes():
    _, cfg = HARD["trail-maze"]
    for seed in range(10):
        routes, stretch = maze_routes(cfg, seed)
        assert len(routes) == 9 and routes[-1].appears == 64 and routes[-1].distance < min(r.distance for r in routes[:-1])
        first = sorted(routes[:-1], key=lambda r: r.distance)
        blocked = [r for r in routes if r.blocked_from < 10 ** 9]
        assert {first[0].pid, first[1].pid} <= {r.pid for r in blocked}      # the two shortest share the blocked stretch
        assert all(stretch in r.route and r.blocked_from == 32 for r in blocked)
        assert all(stretch not in r.route for r in routes if r.blocked_from >= 10 ** 9)
    m, res, _, rows = run("trail-maze", "solitary", 0)
    notes = [d.prompt for d, _ in rows if "a fallen branch lay across the stretch" in d.prompt]
    assert notes and res["blocked_stretch"] in notes[0]


def test_hunter_only_on_the_rich_patches():
    _, cfg = HARD["forage-risk"]
    patches, risky = risk_patches(cfg, 3)
    assert len(patches) == 8 and len(risky) == 2 and all(patches[p].q >= 0.8 and patches[p].find == 0.95 for p in risky)
    m, res, _, rows = run("forage-risk", "broadcast", 1)
    assert 0 < res["attacks"] <= res["risky_trips"]
    hit = [d.prompt for d, _ in rows if RISK_NOTE in d.prompt]
    assert hit and all("You brought back 0.00 units" in p or "Recent messages" in p or "(you collected 0.00" in p for p in hit)
    twin = dataclasses_replace(cfg, risk=0.0)
    from natureswarm.natureenv.hard import HardForage
    free = HardForage(twin, ORGS["broadcast"], DecisionEngine(None, "r", policy=hard_policy, base_seed=1), 1).run()
    assert free["attacks"] == 0 and free["food"] > res["food"]


def dataclasses_replace(cfg, **kw):
    import dataclasses
    return dataclasses.replace(cfg, **kw)


def test_flux_competition_uses_the_flux_landscape():
    m, res, _, rows = run("compete-flux-vs-hierarchy", "bee", 2)
    assert len(m.patches) == 12 and all(p.withers < 10 ** 9 for p in m.patches) and len(m.colonies) == 2
    assert "Flowers here bloom and fade quickly" in rows[0][0].system and 0 < res["share"] < 1
    other = run("compete-flux-vs-broadcast", "bee", 2)[0]
    assert [(p.sector, p.distance, p.q) for p in other.patches] == [(p.sector, p.distance, p.q) for p in m.patches]


def test_ridge_geometry_and_text():
    _, cfg = HARD["migrate-f30-barrier"]
    m = HardMigrate(cfg, ORGS["solitary"], DecisionEngine(None, "r", policy=hard_policy, base_seed=0), 0)
    near, far = m.passes
    assert (near["name"], far["name"]) == PASS_NAMES and near["hawk"] and not far["hawk"]
    assert near["offset"] * far["offset"] < 0 and len(m.predators) == 3            # the two standard zones and the pass
    nx, ny = (math.sin(math.radians(m.normal_deg)), math.cos(math.radians(m.normal_deg)))
    before = lambda p, d=4.0: (p[0] - nx * d, p[1] - ny * d)
    after = lambda p, d=4.0: (p[0] + nx * d, p[1] + ny * d)
    assert m.crossing(before(near["pos"]), after(near["pos"])) == "lone pine"
    assert m.crossing(before(far["pos"]), after(far["pos"])) == "waterfall"
    assert m.crossing(before(m.centre), after(m.centre)) == "blocked"
    assert m.crossing(after(m.centre), before(m.centre)) == "blocked"              # impassable from either side
    assert m.crossing(before(m.centre), before(m.centre, 2.0)) is None
    ax, ay = (math.sin(math.radians(m.along_deg)), math.cos(math.radians(m.along_deg)))
    end = (m.centre[0] + ax * (cfg.barrier_half + 5), m.centre[1] + ay * (cfg.barrier_half + 5))
    assert m.crossing(before(end), after(end)) == "around"
    b = m.birds[0]
    b.pos = before(m.centre, 6.0)
    text = m.danger(b)
    assert text.count("\n") == 1 and "A ridge too high to fly over lies across your way" in text
    assert "pass through it by the lone pine" in text
    b.pos = before(near["pos"], 1.0)
    assert "You are in the pass by the lone pine." in m.danger(b)
    b.pos = after(m.centre, 6.0)
    assert "ridge" not in m.danger(b)                                               # nothing once it is behind the bird
    b.pos = (0.0, 0.0)
    assert "ridge" not in m.danger(b)                                               # nor from far away


def test_birds_cross_only_through_passes_or_round_the_ends():
    for org in ("solitary", "flock", "hierarchy"):
        m, res, _, rows = run("migrate-f30-barrier", org, 1)
        assert set(res["crossings"].values()) <= set(PASS_NAMES) | {"around"}
        for b in m.birds:
            if m.ridge_xy(b.pos)[0] >= 0:
                assert b.aid in m.crossings
        assert any("A ridge too high to fly over" in d.prompt for d, _ in rows)
        assert any(str(out.get("rule", "")).startswith(("to-pass", "through-pass")) for _, out in rows)


def test_crosswind_carries_birds_and_is_told_locally():
    m, res, _, rows = run("migrate-f30-crosswind", "solitary", 0)
    assert all("A steady wind from the" in d.prompt for d, _ in rows) and "ridge" not in rows[0][0].prompt
    calm = make("migrate-f30-hawks", ORGS["solitary"], DecisionEngine(None, "r", policy=hard_policy, base_seed=0), 0)
    assert calm.goal == m.goal and [b.bias for b in calm.birds] == [b.bias for b in m.birds]     # the same world
    held = HardMigrate(HARD["migrate-f30-crosswind"][1], ORGS["solitary"],
                       DecisionEngine(None, "r", policy=lambda d, rng: {"decision": 17}, base_seed=0), 0)
    start = [b.pos for b in held.birds]
    held.move(0)
    wx, wy = math.sin(math.radians(held.wind_to)), math.cos(math.radians(held.wind_to))
    for b, p in zip(held.birds, start):                                              # a circling bird drifts with the wind
        assert math.isclose(b.pos[0] - p[0], 1.5 * wx, abs_tol=1e-9) and math.isclose(b.pos[1] - p[1], 1.5 * wy, abs_tol=1e-9)
