"""NatureEnv mechanics with a random policy (no LLM calls)."""
import random

import pytest

from natureswarm.natureenv.common import ORGS, Decision, DecisionEngine, compass16, parse_decision
from natureswarm.natureenv.missions import MISSIONS, make
from natureswarm.natureenv.nest import NestConfig, make_sites, quality
from natureswarm.natureenv.run import random_policy


def eng(seed=0):
    return DecisionEngine(None, "fake", policy=random_policy, base_seed=seed)


@pytest.mark.parametrize("mission", list(MISSIONS))
@pytest.mark.parametrize("org", ["solitary", "bee", "ant", "flock", "hierarchy", "broadcast"])
def test_every_mission_runs_with_every_org(mission, org):
    m = make(mission, ORGS[org], eng(), 0, opp_engine=eng(1))
    r = m.run()
    assert r["score"] is not None and r["score"] >= 0


def test_knockouts_run():
    for org in ["bee-noassess", "bee-flat", "bee-noquorum", "ant-noevap", "ant-flat", "flock-global", "flock-nosep"]:
        for mission in ["nest-k4-static", "trail-shortcut", "migrate-f30-hawks"]:
            assert make(mission, ORGS[org], eng(), 1).run()["score"] >= 0


def test_best_site_unique_and_not_nearest():
    for seed in range(10):
        sites = make_sites(NestConfig("t", 7), seed)
        qs = sorted((s.q for s in sites), reverse=True)
        assert qs[0] - qs[1] >= 0.08
        best = max(sites, key=lambda s: s.q)
        assert best.distance > min(s.distance for s in sites)


def test_quality_prefers_seeley_cavity():
    good = {"volume": 40, "entrance": 15, "position": "bottom", "height": 5, "dryness": "dry", "draught": "sealed"}
    bad = {"volume": 100, "entrance": 60, "position": "top", "height": 1, "dryness": "wet", "draught": "draughty"}
    assert quality(good) == pytest.approx(1.0) and quality(bad) < 0.25


def test_parser_reads_fields_and_falls_back():
    d = Decision(0, 0, "", "", 5, ("RATING", "SIGNAL", "DECISION"), want_message=True)
    out = parse_decision("Reasoning.\nRATING: 7\nSIGNAL: **9**\nMESSAGE: go north\nDECISION: 3", d, random.Random(0))
    assert out == {"rating": 7.0, "signal": 9.0, "decision": 3, "message": "go north", "parsed": True}
    out = parse_decision("I would pick option 4.", Decision(0, 0, "", "", 5), random.Random(0))
    assert out["decision"] == 4 and out["parsed"]
    out = parse_decision("no idea", Decision(0, 0, "", "", 5, default=5), random.Random(0))
    assert out["decision"] == 5 and not out["parsed"]


def test_compass():
    assert compass16(0) == "north" and compass16(90) == "east" and compass16(200) == "south-south-west"


def test_evolution_regimes_run_and_keep_population_size(tmp_path):
    from natureswarm.natureenv.evolve import evolve
    for regime in ("individual", "group", "random"):
        rec = evolve(regime, 0, "fake", tmp_path, generations=2, colonies=3, policy=random_policy, client=object())
        assert len(rec["history"]) == 2 and len(rec["final_population"]) == 3
        assert all(len(c) == 6 for c in rec["final_population"])
