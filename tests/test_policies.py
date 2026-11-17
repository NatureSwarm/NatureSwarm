"""Model-free policies (natureswarm/policies.py): each prompt goes to the rule written for it, the rules read every
prompt of the designs they were written for, and what no rule reads is answered with a valid option."""
import pytest

from natureswarm import designs as D
from natureswarm import policies as P
from natureswarm.api import run_natureenv, run_rescue, run_rescue_realtime
from natureswarm.engine import make_engine
from natureswarm.natureenv.common import Decision

FIRST_DESIGNS = ["coordinator", "solitary", "broadcast", "bee", "ant", "flock", "response-threshold-original", "wolf",
                 "school", "slime", "firefly"]


class Spy(P.OfflinePolicy):
    def __init__(self):
        super().__init__()
        self.seen = []

    def __call__(self, d, rng):
        out = super().__call__(d, rng)
        self.seen.append((d, out))
        return out


@pytest.mark.parametrize("design", FIRST_DESIGNS)
def test_the_first_designs_are_read_by_their_rules_in_a_single_base_mission(design):
    rec = run_rescue(design, mission="rescue-clustered", seed=1)
    assert rec["policy"]["random_fallbacks"] == 0 and rec["llm"]["parse_failures"] == 0
    assert set(rec["policy"]["used"]) <= {"classic", "classic-coordinator"}


@pytest.mark.parametrize("design,rule", [("response-threshold", "threshold-rule"), ("natureswarm", "natureswarm-rule"),
                                         ("natureswarm-neighbour", "natureswarm-rule"),
                                         ("natureswarm-neighbour-fade10", "natureswarm-rule")])
@pytest.mark.parametrize("where", [{"mission": "rescue-basefail"}, {"world": "complex", "n_drones": 16}])
def test_threshold_and_natureswarm_drones_are_read_in_every_world(design, rule, where):
    rec = run_rescue(design, seed=2, **where)
    assert rec["policy"] == {"used": {rule: rec["llm"]["calls"]}, "random_fallbacks": 0}


def test_the_adaptive_design_uses_the_coordinator_rule_then_the_natureswarm_rule():
    rec = run_rescue("natureswarm-adaptive", mission="rescue-basefail", seed=2)
    assert set(rec["policy"]["used"]) == {"classic-coordinator", "natureswarm-rule"} and rec["policy"]["random_fallbacks"] == 0
    assert len(rec["result"]["router"]["per_drone"]) == 8            # the base falls silent: every drone switches


@pytest.mark.parametrize("mission", ["nest-k7-static", "forage-renew", "trail-shortcut", "compete-growth-vs-hierarchy",
                                     "migrate-f10-hawks"])
@pytest.mark.parametrize("design", ["coordinator", "solitary", "bee", "ant", "flock", "broadcast", "shared-board"])
def test_natureenv_designs_are_read_by_the_classic_rules(mission, design):
    rec = run_natureenv(mission, design, seed=1)
    assert rec["policy"]["random_fallbacks"] == 0 and rec["llm"]["parse_failures"] == 0


@pytest.mark.parametrize("design", ["coordinator", "response-threshold", "natureswarm-neighbour-fade10"])
def test_simulated_time_prompts_are_read_after_the_wording_adapter(design):
    rec = run_rescue_realtime(design, world="wildfire", n_drones=16, condition="realistic", seed=1)
    assert rec["policy"]["random_fallbacks"] == 0
    assert 0.0 <= rec["result"]["realtime"]["wait_share"] <= 1.0


def test_turn_based_restores_the_three_phrases_and_copies_the_decision():
    p = ("- drone 0: at base, battery 30 ticks, idle, awaiting orders (report from tick -1)\n"
         "Task stimuli posted by the base at tick 12 (0-10): search 3, rescue 9, relay 0.\n"
         "No post of the base has reached you yet, so you see no task stimuli. Your thresholds: x")
    d = Decision(0, 3, "sys", p, 4)
    t = P.turn_based(d)
    assert t is not d and d.prompt == p
    assert "(report from tick" not in t.prompt and "posted by the base (0-10): search 3" in t.prompt
    assert "You are out of radio range of the base and see no task stimuli." in t.prompt
    plain = Decision(0, 3, "sys", "nothing special", 4)
    assert P.turn_based(plain) is plain


def test_what_no_rule_reads_gets_valid_random_orders_and_is_counted():
    spy = Spy()
    eng = make_engine("classic", 4, policy=spy)
    D.make_rescue("coordinator", eng, 4, world="simple", n_drones=16).run()
    assert spy.fallbacks > 0 and spy.used.get("random") == spy.fallbacks
    for d, out in spy.seen:
        assert out["parsed"] is True and 1 <= out["decision"] <= d.n_options
        for k, v in out.items():
            if k.startswith("drone"):
                assert 1 <= v <= d.n_options


def test_the_planner_tool_coordinator_that_accepts_every_proposal_is_the_greedy_planner():
    a = run_rescue("planner-tool-coordinator", world="complex", n_drones=16, seed=5)
    b = run_rescue("greedy-planner", world="complex", n_drones=16, seed=5)
    assert a["policy"]["used"] == {"accept-planner": a["llm"]["calls"]} and b["llm"]["calls"] == 0
    for k in ("score", "rescued", "curve", "rescue_ticks", "coverage"):
        assert a["result"][k] == b["result"][k]


def test_route_names():
    d = Decision(-1, 0, "You coordinate a team of 8 search-and-rescue drones", "x\n" + P.RESCUE_COORDINATOR + "\n", 3)
    assert P.describe(d) == "classic-coordinator"
    d = Decision(2, 0, "You are drone 2 of 8 search-and-rescue drones. " + P.NATURESWARM_MARK, "p", 3)
    assert P.describe(d) == "natureswarm-rule"
    d = Decision(2, 0, "You are drone 2 of 8 search-and-rescue drones. " + P.THRESHOLD2_MARK, "p", 3)
    assert P.describe(d) == "threshold-rule"
    d = Decision(-2, 0, "You coordinate one group of search-and-rescue drones", "GROUP 1: <option number>", 3)
    assert P.describe(d) == "random"
    assert P.describe(Decision(1, 0, "You are a forager", "p", 3)) == "classic"


def test_the_stateless_policy_and_the_random_policy_return_valid_fields():
    import random
    d = Decision(0, 0, "unknown system", "unknown prompt\nDRONE 3: <option number>\nRECOMMEND: x\nFOCUS: y", 5,
                 fields=("RATING", "SIGNAL", "DECISION"), want_message=True)
    for pol in (P.offline_policy, P.random_orders_policy):
        out = pol(d, random.Random(0))
        assert 1 <= out["decision"] <= 5 and 0 <= out["rating"] <= 10 and 0 <= out["signal"] <= 10
        assert isinstance(out["message"], str)
    out = P.random_orders_policy(d, random.Random(0))
    assert 1 <= out["drone3"] <= 5 and 0 <= out["recommend"] <= 5 and 1 <= out["focus"] <= 5
