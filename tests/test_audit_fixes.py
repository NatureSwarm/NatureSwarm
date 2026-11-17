"""Regression tests for the validity issues found in the second NatureEnv audit."""
import random

from natureswarm.natureenv.common import ORGS, Decision, DecisionEngine, parse_decision, parse_orders
from natureswarm.natureenv.forage import ForageConfig, ForageMission, make_patches
from natureswarm.natureenv.missions import MISSIONS, make
from natureswarm.natureenv.run import random_policy


def eng(policy=random_policy, seed=0):
    return DecisionEngine(None, "fake", policy=policy, base_seed=seed)


# ---------------------------------------------------------------- parsing
def test_orders_survive_markup_and_option_words():
    text = "**SCOUT 0:** 2\nSCOUT 1: option 3\nScout 2 - 4 (closest)\nSCOUT 10: 5\nSCOUT 1: 6"
    assert parse_orders(text, "SCOUT", [0, 1, 2, 3, 10]) == {0: 2, 1: 6, 2: 4, 10: 5}


def test_unlabelled_decision_ignores_signal_value():
    d = Decision(0, 0, "", "", 5, ("SIGNAL", "DECISION"), default=5)
    out = parse_decision("Good find.\nSIGNAL: 4", d, random.Random(0))
    assert not out["parsed"] and out["decision"] == 5
    out = parse_decision("Good find.\nSIGNAL: 4\nI go with 2.", d, random.Random(0))
    assert out["parsed"] and out["fallback"] and out["decision"] == 2


def test_coordinator_reads_full_reply():
    """A long reply whose first orders lie beyond the last 600 characters still yields every order."""
    class Client:
        def generate(self, model, prompt, system, **kw):
            from natureswarm.llm import LLMResponse
            if "You coordinate" in system:
                txt = "Reasoning about the reports. " * 40 + "\n" + "\n".join(
                    f"**SCOUT {i}:** 1  (keep exploring this way because it is promising)" for i in range(10)) + "\nCOMMIT: 0"
            else:
                txt = "RATING: 5\nMESSAGE: fine"
            return LLMResponse(text=txt, model=model, prompt_tokens=1, output_tokens=1)
    e = DecisionEngine(Client(), "fake", base_seed=0)
    m = make("nest-k4-static", ORGS["hierarchy"], e, 0)
    r = m.run()
    assert r["missing_orders"] == 0 and e.order_failures == 0


# ---------------------------------------------------------------- foraging
def _first_go(d, rng):
    """Take the first 'go' style option if any, else explore; coordinators send everyone to their option 1."""
    out = {"decision": 1, "parsed": True}
    for f in d.fields:
        if f != "DECISION":
            out[f.lower()] = 8.0
    if d.want_message:
        out["message"] = "here"
    for i in range(30):
        out[f"agent{i}"] = 1
    return out


def test_trip_outcome_hidden_until_return():
    m = ForageMission(ForageConfig("t", "patchy"), ORGS["hierarchy"], eng(), 3)
    col = m.colonies[0]
    a = col.agents[0]
    p = m.patches[0]
    m.start_trip(col, a, ("go", p.pid, "x"), 0)
    assert a.busy_until > 1 and p.pid not in a.memory and a.last is None
    m.come_home(col, a.busy_until - 1)
    assert p.pid not in a.memory
    m.come_home(col, a.busy_until)
    assert p.pid in a.memory and col.food == a.last["yield"]


def test_hierarchy_can_send_agents_to_reported_destinations():
    seen = {}

    def pol(d, rng):
        if "Options for every idle agent" in d.prompt:
            seen["menu"] = d.prompt.split("Options for every idle agent (the same numbers for all agents):\n", 1)[1].split("\n\n", 1)[0]
        return {"decision": 1, "parsed": True}
    m = ForageMission(ForageConfig("t", "patchy"), ORGS["hierarchy"], eng(pol), 1)
    col = m.colonies[0]
    col.agents[1].memory[4] = (0.9, 3, "plenty left")
    m.coordinate(col, [col.agents[0]], 4, m.engines[0])
    assert f"Go to {m.where(col, m.patches[4])}" in seen["menu"]


def test_trail_lengths_not_tied_to_position_and_block_hits_shortest():
    firsts = set()
    for seed in range(12):
        ps = make_patches(ForageConfig("trail-block", "block", ticks=72), seed)
        firsts.add(ps[0].distance)
        shortest = min(ps, key=lambda p: p.distance)
        assert shortest.blocked_from == 36 and all(p.blocked_from > 10 ** 8 for p in ps if p is not shortest)
    assert len(firsts) > 1


def test_trail_option_order_varies_between_agents():
    m = ForageMission(ForageConfig("trail-static", "trail", ticks=72), ORGS["solitary"], eng(), 0)
    col = m.colonies[0]
    orders = {tuple(o[1] for o in m.options(col, a, 0)[:3]) for a in col.agents}
    assert len(orders) > 1


def test_always_first_option_no_longer_finds_the_short_path():
    """With paths in random order, a policy that always takes option 1 uses the shortest path about a third of
    the time instead of always."""
    foods = []
    for seed in range(6):
        e = eng(lambda d, rng: {"decision": 1, "parsed": True, "signal": 5.0, "message": ""})
        foods.append(make("trail-static", ORGS["solitary"], e, seed).run()["food"])
    assert sum(foods) / len(foods) < 50


def test_compete_reports_rival_missing_orders_separately():
    e, o = eng(_first_go), eng(lambda d, rng: {"decision": 1, "parsed": True})
    r = make("compete-patchy-vs-hierarchy", ORGS["solitary"], e, 0, opp_engine=o).run()
    assert r["missing_orders"] == 0 and r["rival_missing_orders"] > 0


# ---------------------------------------------------------------- nest-site selection
def test_loss_always_happens_and_no_commitment_before_it():
    for org in ("bee", "hierarchy", "solitary"):
        for seed in range(4):
            m = make("nest-k4-loss", ORGS[org], eng(seed=seed), seed)
            r = m.run()
            assert r["lost"] is not None
            assert r["decision_round"] >= MISSIONS["nest-k4-loss"][1].rounds // 2 + 1


def test_commit_list_holds_every_reported_cavity():
    seen = {}

    def pol(d, rng):
        if "Options for every scout" in d.prompt:
            seen["menu"] = d.prompt.split("Options for every scout (the same numbers for all scouts):\n", 1)[1].split("\n\n", 1)[0]
            first_cavity = next(int(l.split(".")[0]) for l in seen["menu"].split("\n") if "Inspect the cavity" in l)
            return {"decision": 1, "parsed": True, "commit": first_cavity}
        return random_policy(d, rng)
    m = make("nest-k7-static", ORGS["hierarchy"], eng(pol), 2)
    for s in m.scouts[3:6]:
        s.memory[s.aid % 4] = (8.0, 1)
    m.step(1)
    assert seen["menu"].count("Inspect the cavity") == 3 and m.decision is not None


def test_ant_without_grades_does_not_mark_poor_cavities():
    def pol(d, rng):
        out = {"decision": 1, "parsed": True, "rating": 2.0, "signal": 9.0}
        return out
    m = make("nest-k4-static", ORGS["ant-flat"], eng(pol), 0)
    m.run()
    assert all(v == 0 for v in m.pheromone.values())


def test_nest_efficiency_uses_round_availability():
    m = make("nest-k4-loss", ORGS["solitary"], eng(seed=3), 3)
    r = m.run()
    for t in r["trace"]:
        assert 0 <= t["prov_q"] <= t["best_q"] + 1e-9


# ---------------------------------------------------------------- migration and evolution
def test_cue_cleared_when_goal_visible():
    m = make("migrate-f30", ORGS["solitary"], eng(), 0)
    b = m.birds[0]
    b.pos = (m.goal[0] - 5, m.goal[1])
    m.cue(b, 3)
    assert b.last_cue is None


def test_evolution_regimes_share_habitats():
    import inspect
    from natureswarm.natureenv import evolve
    src = inspect.getsource(evolve.run_generation)
    assert 'stable_seed("evo", rep, gen, ci)' in src


def test_nest_hierarchy_scouts_can_be_sent_to_reported_cavities():
    def pol(d, rng):
        if "Options for every scout" in d.prompt:
            menu = d.prompt.split("Options for every scout (the same numbers for all scouts):\n", 1)[1].split("\n\n", 1)[0]
            k = next(int(l.split(".")[0]) for l in menu.split("\n") if "Inspect the cavity" in l)
            return {"decision": 1, "parsed": True, **{f"scout{i}": k for i in range(10)}, "commit": 0}
        return random_policy(d, rng)
    m = make("nest-k7-static", ORGS["hierarchy"], eng(pol), 0)
    m.scouts[1].memory[2] = (7.0, 1)
    moves = m.nest_decisions(1)
    assert all(mv[1] == 2 for _, mv in moves)
    assert dict((s.aid, mv[0]) for s, mv in moves)[0] == "follow" and dict((s.aid, mv[0]) for s, mv in moves)[1] == "visit"


def test_flock_neighbours_do_not_see_where_an_explorer_is_going():
    m = ForageMission(ForageConfig("t", "patchy"), ORGS["flock"], eng(), 0)
    col = m.colonies[0]
    a = col.agents[0]
    sector = m.patches[0].sector
    for seed_tick in range(40):                      # find a tick at which exploring that sector succeeds
        a.busy_until, a.target, a.memory, a.pending = 0, -1, {}, None
        m.start_trip(col, a, ("explore", sector, "x"), seed_tick)
        if a.reveal >= 0:
            break
    assert a.target == -1 and a.exploring and a.reveal >= 0
    viewers = [b for b in col.agents if 0 in m.neighbours(col, b)]
    for b in viewers:
        assert all(pid != a.reveal for pid, _ in m.channel(col, b, seed_tick))
        assert "exploring to the" in m.channel_text(col, b, seed_tick)
    m.come_home(col, a.busy_until)
    assert a.target == a.reveal or a.target >= 0
