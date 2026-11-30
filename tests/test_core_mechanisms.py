"""The mechanisms of the paper's other single-mechanism designs in the general layer (natureswarm.core.mechanisms):
each changes what an agent is offered or told as its design did, configurations that switch them on round-trip, and
every earlier configuration keeps its behaviour.

Everything here runs without a language model: agents follow the model-free policy, or a small function that answers
for them.
"""
import json
import random
import re

import pytest

from natureswarm.core import (Broadcast, Fact, FunctionModel, NatureSwarm, NearestNeighbours, Option, PartnerCalls,
                              QuorumMove, Recruitment, StepResult, SwarmConfig, SyncedMessaging, Task,
                              TrailReinforcement, TransportNetwork, run_episode, search, toy)
from natureswarm.core import adapt
from natureswarm.core import mechanisms as M
from natureswarm.core.config import GENES, PAPER_DESIGNS, SEARCHED


class Seen(NatureSwarm):
    """NatureSwarm that keeps what each agent read at each time step: its options with their marks and the lines
    the mechanisms added to its prompt (``seen``), and the targets its record held then (``held``)."""

    def reset(self, task, seed=0):
        super().reset(task, seed)
        self.seen, self.held = {}, {}

    def shaped(self, agent, t):
        opts = super().shaped(agent, t)
        self.seen[(agent, t)] = ({o.id: n for o, n in opts}, "\n".join(x for m in self.mechanisms
                                                                         for x in m.notes(self, agent, t)))
        self.held[(agent, t)] = set(self.records[agent].entries)
        return opts


def step(org, task, t):
    """One time step: the organization decides, the task acts, the organization learns."""
    task.t = t
    choices = org.decide(task, t)
    org.learn(task, task.step(choices), t)
    return choices


def scripted(plan, prompts=None, **extra):
    """A stand-in model: ``plan`` maps (agent, time step), or a time step, to the option id the agent answers
    ("first": the first option listed); anything else waits. Extra fields go into every answer."""
    def answer(system, user):
        agent = re.search(r"You are agent (\S+)\.", system).group(1)
        t = int(re.match(r"Time step (\d+)\.", user).group(1))
        if prompts is not None:
            prompts[(agent, t)] = (system, user)
        want = plan.get((agent, t), plan.get(t, "wait"))
        ids = re.findall(r"^\[([^\]]+)\]", user, re.M)
        return json.dumps({"option": ids[0] if want == "first" else want,
                           **{k: (v.format(agent=agent) if isinstance(v, str) else v) for k, v in extra.items()}})
    return FunctionModel(answer)


class Ridge(Task):
    """Agents work on a row of four cells; every agent can see that cell 3 lies on a crumbling ridge."""
    horizon = 10

    def __init__(self, seed=0, n=4):
        super().__init__(seed)
        self.n, self.entered = n, []

    def agents(self):
        return [f"a{i}" for i in range(self.n)]

    def describe(self):
        return "Work on the cells of the row. The ridge cell is dangerous."

    def observe(self, agent):
        return "You see the row of cells."

    def options(self, agent, known=()):
        return [Option(f"c{i}", f"work on cell {i}", target=f"cell:{i}", demand=0.5) for i in range(4)] + \
               [Option("wait", "wait where you are", wait=True)]

    def step(self, choices):
        facts = {a: [Fact("cell:3", "danger", "cell 3 is on a crumbling ridge")] for a in self.agents()}
        for a, oid in choices.items():
            if oid == "c3":
                self.entered.append((self.t, a))
        return StepResult(facts)

    def score(self):
        return 0.0


# ---------------------------------------------------------------------------------------------- broadcast (open channel)
def test_broadcast_offers_targets_that_connected_agents_wrote_about():
    task = toy.GridRescue(0)
    org = Seen([Broadcast()])
    org.reset(task, 0)
    for t in range(3):
        step(org, task, t)
    opts, notes = org.seen[("a0", 2)]
    assert "a4 at time step 1 (about site:S0)" in notes          # a4 found S0 at time step 0 and posted at 1
    assert "[a4 wrote about it]" in opts["rescue-S0"]
    assert "site:S0" not in org.held[("a0", 2)]                   # a message is not a record

    cut = toy.GridRescue(0, radio=-1)                             # nobody hears anybody
    org = Seen([Broadcast()])
    org.reset(cut, 0)
    for t in range(3):
        step(org, cut, t)
    opts, notes = org.seen[("a0", 2)]
    assert "You received no messages" in notes and "rescue-S0" not in opts


def test_broadcast_carries_the_message_the_model_writes():
    prompts = {}
    task = toy.GridRescue(0, n_agents=4, side=4, n_sites=4, horizon=4)
    org = Seen([Broadcast()], scripted({0: "first"}, prompts, message="hello from {agent}"), workers=1)
    org.reset(task, 0)
    for t in range(2):
        step(org, task, t)
    system, user = prompts[("a0", 1)]
    assert "Every agent can post a short message that all agents connected to it read." in system
    assert '"message": "<one short sentence for the agents connected to you>"' in system
    assert "a1 at time step 0" in user and "hello from a1" in user and "hello from a0" not in user


# ---------------------------------------------------------------------------------------------- recruitment (bee)
def test_recruitment_offers_advertised_finds_that_recruits_inspect_themselves():
    task = toy.GridRescue(0, base_radio=4)                        # a5, at (5, 0), is out of contact
    m = Recruitment()
    org = Seen([m])
    org.reset(task, 0)
    for t in range(2):
        step(org, task, t)
    ads = {ad["target"]: ad for ad in m._adverts}
    assert ads["site:S0"]["agent"] == "a4" and ads["site:S0"]["strength"] == pytest.approx(10.0)   # graded by demand
    m.exchange(org, 2)
    watched = m._watched["a0"]
    assert "site:S0" in watched and "site:S0" in org.known("a0") and "site:S0" not in org.records["a0"].entries
    assert "a5" not in m._watched
    step(org, task, 2)
    opts, notes = org.seen[("a0", 2)]
    assert "[advertised by others: strength 10 of 10]" in opts["rescue-S0"]
    assert "Advertisements you watched:" in notes
    assert "out of contact with the others" in org.seen[("a5", 2)][1]
    assert m._followers["site:S0"] >= 2 and "site:S0" not in {ad["target"] for ad in m._adverts}   # the quorum


def test_recruitment_repeats_weaken_and_stop_signals_halve_an_advert():
    task = toy.GridRescue(0)
    m = Recruitment(quorum=0)
    org = NatureSwarm([m])
    org.reset(task, 0)
    org.learn(task, StepResult({"a4": [Fact("site:S0", "found", "site S0: 2 people")]}), 0)
    wait = Option("wait", "stay where you are", wait=True)
    for t in (1, 2):
        m.exchange(org, t)
        m.chosen(org, "a4", wait, t)
    assert [round(ad["strength"], 6) for ad in m._adverts] == [10.0, 7.0]       # attrition 0.3 on the repeat
    org.records["a1"].observe([Fact("site:S0", "done", "site S0 cleared")], 2)
    m.exchange(org, 3)
    assert [round(ad["strength"], 6) for ad in m._adverts] == [5.0, 3.5]         # one stop signal halves both


def test_recruitment_reads_the_signal_the_model_gives():
    task = toy.GridRescue(0)
    m = Recruitment(quorum=0)
    org = NatureSwarm([m], scripted({0: "first", 1: "first"}, signal=3), workers=1)
    org.reset(task, 0)
    for t in range(2):
        step(org, task, t)
    assert {ad["target"]: ad["strength"] for ad in m._adverts}["site:S0"] == pytest.approx(3.0)
    assert '"signal": "<0 to 10' in org.prompt("a0", 2, org.shaped("a0", 2))[0]


# ---------------------------------------------------------------------------------------------- trails (ant)
def test_trail_marks_offer_and_rank_found_work_reinforce_and_evaporate():
    task = toy.GridRescue(0)
    m = TrailReinforcement()
    org = Seen([m])
    org.reset(task, 0)
    step(org, task, 0)                                            # a2 finds S5, a4 finds S0
    assert m.strength("site:S0") == pytest.approx(1.0) and m.strength("site:S5") == pytest.approx(1.0)
    assert set(org.known("a0")) >= {"site:S0", "site:S5"}
    step(org, task, 1)
    opts, notes = org.seen[("a0", 1)]
    assert "[trail mark 1.0]" in opts["rescue-S0"] and "Trail marks you sense" in notes
    assert "site:S0" not in org.held[("a0", 1)]
    org.learn(task, StepResult({"a0": [Fact("site:S1", "found")], "a1": [Fact("site:S1", "found")]}), 2)
    assert m.strength("site:S1") == pytest.approx(2.0)                                 # every agent adds to it
    for t in range(3, 13):
        org.learn(task, StepResult({}), t)
    assert m.strength("site:S1") == 0.0 and not m.known(org, "a3")                    # evaporated

    options = [(Option("x", "x", target="t:x"), ""), (Option("y", "y", target="t:y"), ""),
               (Option("w", "wait", wait=True), "")]
    m._marks = {"t:y": 2.0, "t:x": 0.5}
    assert [o.id for o, _ in m.shape(org, "a0", options, 9)] == ["y", "x", "w"]        # ranked, strongest first


def test_no_entry_marks_erase_a_trail():
    task = toy.GridRescue(0)
    m = TrailReinforcement(noentry=True)
    org = NatureSwarm([m])
    org.reset(task, 0)
    org.learn(task, StepResult({"a0": [Fact("site:S1", "found")]}), 0)
    org.learn(task, StepResult({"a1": [Fact("site:S1", "done")]}), 1)
    assert m.strength("site:S1") == 0.0


# ---------------------------------------------------------------------------------------------- transport network (slime)
def test_transport_network_links_thicken_with_work_and_wither_without_it():
    task = toy.GridRescue(0, base_radio=4)                        # a5 is out of contact with the hub
    m = TransportNetwork()
    org = Seen([m])
    org.reset(task, 0)
    step(org, task, 0)
    assert m.thickness("site:S0") == pytest.approx(1.1)
    step(org, task, 1)
    opts, notes = org.seen[("a0", 1)]
    assert "[network link, thickness 1.1]" in opts["rescue-S0"] and "Network links from the hub" in notes
    assert "out of contact with the hub" in org.seen[("a5", 1)][1] and "rescue-S0" not in org.seen[("a5", 1)][0]
    thick = []
    for t in range(2, 12):
        org.learn(task, StepResult({"a4": [Fact("site:S1", "found")], "a2": [Fact("site:S7", "found", value=3)]}), t)
        thick.append(m.thickness("site:S1"))
    assert thick == sorted(thick) and 1.5 < thick[-1] < 2.0                    # toward 2 for one unit of work
    assert m.thickness("site:S7") > thick[-1]                                  # more work, a thicker link
    for t in range(12, 40):
        org.learn(task, StepResult({"a4": [Fact("site:S1", "done")]}), t)
    assert m.thickness("site:S1") == 0.0 and "site:S1" not in org.known("a0")  # withered and cut


# ---------------------------------------------------------------------------------------------- nearest neighbours (flock)
def test_nearest_neighbours_see_what_the_k_nearest_are_doing():
    task = toy.GridRescue(0)
    m = NearestNeighbours(k=2)
    org = Seen([m])
    org.reset(task, 0)
    for t in range(3):
        step(org, task, t)
    assert m._near["a0"] == ["a6", "a1"]                          # by position: a6 shares its area, a1 before a7
    assert m._near["a3"] == ["a2", "a4"]
    opts, notes = org.seen[("a3", 2)]
    assert "- a4: rescue at site S0" in notes
    assert "[neighbour a4 on it]" in opts["rescue-S0"] and "site:S0" not in org.held[("a3", 2)]
    assert "You can see only what your nearest neighbours are doing" in org.prompt("a3", 2, [])[0]

    m = NearestNeighbours(k=2, verified=True)
    org = NatureSwarm([m])
    org.reset(task, 0)
    m._doing["a4"] = ("site:S0", "rescue at site S0")
    m._near["a3"] = ["a2", "a4"]
    assert "site:S0" not in org.known("a3")                       # a4 is on its way, not yet working there
    m._at["a4"] = frozenset({"site:S0"})
    assert "site:S0" in org.known("a3")


def test_nearest_neighbours_without_positions_use_a_ring_of_the_agents():
    task = toy.TicketTriage(0)                                    # neighbours are the agent's team; no positions
    m = NearestNeighbours(k=2)
    org = NatureSwarm([m])
    org.reset(task, 0)
    m.exchange(org, 0)
    for a in task.agents():
        assert len(m._near[a]) == 2 and set(m._near[a]) <= set(task.neighbours(a))
    ridge = Ridge(n=8)                                            # no neighbours, no positions: a ring of everyone
    org = NatureSwarm([NearestNeighbours(k=3)])
    org.reset(ridge, 5)
    org.mechanisms[0].exchange(org, 0)
    again = NatureSwarm([NearestNeighbours(k=3)])
    again.reset(ridge, 5)
    again.mechanisms[0].exchange(again, 0)
    assert org.mechanisms[0]._near == again.mechanisms[0]._near and len(org.mechanisms[0]._near["a0"]) == 3


# ---------------------------------------------------------------------------------------------- partner calls (wolf)
def test_partners_share_finds_and_call_each_other():
    task = toy.GridRescue(0)
    m = PartnerCalls()
    org = Seen([m], scripted({0: "first", ("a4", 1): "first"}), workers=1)
    org.reset(task, 0)
    for t in range(3):
        step(org, task, t)
    assert org.records["a5"].entries["site:S0"].observers == {"a4"}            # the partner's find, merged
    assert "site:S0" not in org.records["a3"].entries                          # a3 is a2's partner, not a4's
    assert org.records["a3"].entries["site:S5"].observers == {"a2"}
    opts, notes = org.seen[("a5", 2)]
    assert "Your partner a4 (your lead): rescue at site S0" in notes
    assert "It is calling you to site:S0: site S0 in area (4, 0): 1 person(s) left" in notes
    assert "[your partner a4 calls you here]" in opts["rescue-S0"]
    assert "It is calling you" not in org.seen[("a3", 2)][1]
    assert "and lead it" in org.prompt("a4", 2, [])[0] and "a4, your lead" in org.prompt("a5", 2, [])[0]


# ---------------------------------------------------------------------------------------------- quorum moves (school)
def test_a_school_never_enters_a_risky_target_alone():
    task = Ridge()
    m = QuorumMove()
    org = Seen([m], scripted({("a0", 1): "c3", ("a0", 2): "c3", ("a1", 2): "c3"}), workers=1)
    org.reset(task, 0)
    step(org, task, 0)                                            # every agent sees the ridge
    choices = step(org, task, 1)
    assert choices["a0"] == "wait" and m._staged["a0"] == ("cell:3", 1) and task.entered == []
    choices = step(org, task, 2)
    opts, notes = org.seen[("a1", 2)]
    assert "a0: waiting for company at the edge of cell:3" in notes
    assert "[risky: 1 other agent(s) on it or waiting at its edge; never enter alone]" in opts["c3"]
    assert "You are waiting at the edge of cell:3" in org.seen[("a0", 2)][1]
    assert choices["a0"] == choices["a1"] == "c3" and task.entered == [(2, "a0"), (2, "a1")]   # together

    task = Ridge()
    m = QuorumMove(stage=2)
    org = Seen([m], scripted({("a0", 1): "c3", ("a0", 2): "c3"}), workers=1)
    org.reset(task, 0)
    for t in range(4):
        step(org, task, t)
    assert task.entered == [] and "No other agent joined you at the edge of cell:3" in org.seen[("a0", 3)][1]


@pytest.mark.parametrize("strict,on,offered", [(True, ["a4"], False), (True, ["a4", "a5"], True),
                                               (False, ["a4"], True)])
def test_a_neighbours_move_is_offered_once_a_quorum_makes_it(strict, on, offered):
    task = toy.GridRescue(0)
    m = QuorumMove(strict=strict)
    org = NatureSwarm([m])
    org.reset(task, 0)
    for a in on:
        m.chosen(org, a, Option("rescue-S0", "rescue at site S0", target="site:S0"), 0)
    m.exchange(org, 1)
    assert m._near["a3"] == ["a2", "a4", "a1", "a5"]
    assert ("site:S0" in org.known("a3")) is offered
    if offered:
        notes = dict((o.id, n) for o, n in org.shaped("a3", 1))
        assert f"[{len(on)} of your nearest neighbours moved here]" in notes["rescue-S0"]


# ---------------------------------------------------------------------------------------------- synced messaging (firefly)
def test_firefly_reports_go_out_only_at_flash_moments_and_within_the_budget():
    task = toy.GridRescue(0)
    m = SyncedMessaging(period=3, budget=1)
    org = Seen([m])
    org.reset(task, 0)
    for t in range(4):
        step(org, task, t)
    assert "You received no reports" in org.seen[("a0", 2)][1]                # time step 2 is no flash
    notes = org.seen[("a0", 3)][1]
    assert "Reports you received at flash moments" in notes and "a4 at time step 3 (about site:S0)" in notes
    assert m._left["a4"] == 0 and "You have 0 of 1 reports left." in m.notes(org, "a4", 3)
    assert "goes out at your next flash, in 1 time step." in org.seen[("a0", 2)][1]
    assert sum(1 for a in task.agents() if m._left[a] == 0) == 2                # only a2 and a4 had news to send

    first = SyncedMessaging(sync=False)
    org = NatureSwarm([first])
    org.reset(task, 0)
    second = SyncedMessaging(sync=False)
    NatureSwarm([second]).reset(task, 0)
    assert first._phase == second._phase and len(set(first._phase.values())) > 1


# ---------------------------------------------------------------------------------------------- configurations
def test_new_genes_are_off_and_earlier_configurations_are_unchanged():
    assert list(GENES)[:len(SEARCHED)] == list(SEARCHED)
    for c in (SwarmConfig.natureswarm(), SwarmConfig.central(), SwarmConfig.board(), SwarmConfig.solitary()):
        assert all(c.genes()[g] == "off" for g in GENES if g not in SEARCHED)
        old = {k: v for k, v in c.genes().items() if k in SEARCHED}          # saved before these genes existed
        assert SwarmConfig.from_dict(old) == c and SwarmConfig.from_dict(old).key() == c.key()
    assert SwarmConfig.natureswarm().key() == (
        'natureswarm[{"type": "NeighbourSharing"};{"fade": 10, "hide_done": true, "type": "Stigmergy"};'
        '{"avoid": false, "capacity": 1, "type": "ClaimMarks"};{"quorum": 2, "type": "FirstHandReports"}]')
    assert SwarmConfig.natureswarm().label() == ("NatureSwarm: neighbour sharing, stigmergy (fade 10), claims (mark), "
                                                 "first-hand reports (quorum 2)")
    org = SwarmConfig.natureswarm().build(None)
    org.reset(toy.GridRescue(0), 0)
    assert org.prompt("a0", 0, [])[0].endswith('nobody gives you orders. Answer with JSON only: {"option": '
                                               '"<id of one option>"}.')


def test_configurations_with_the_new_mechanisms_round_trip(tmp_path):
    cfg = SwarmConfig.natureswarm(messages="firefly", recruit="on", trails="slime", nearest="7", partners="on",
                                  moves="3")
    cfg.save(tmp_path / "cfg.json")
    back = SwarmConfig.load(tmp_path / "cfg.json")
    assert back == cfg and back.key() == cfg.key() and back.label() == cfg.label()
    assert [type(m).__name__ for m in back.build(None).mechanisms] == [
        "NeighbourSharing", "Stigmergy", "ClaimMarks", "FirstHandReports", "SyncedMessaging", "Recruitment",
        "TransportNetwork", "NearestNeighbours", "PartnerCalls", "QuorumMove"]
    labels = {}
    for name in PAPER_DESIGNS:
        c = SwarmConfig.paper_design(name)
        assert SwarmConfig.from_dict(json.loads(c.to_json())) == c and len(c.mechanisms()) == 1
        labels[name] = c.label()
    assert labels["bee"] == "NatureSwarm: recruitment" and labels["school"] == "NatureSwarm: quorum moves (quorum 2)"
    with pytest.raises(ValueError):
        SwarmConfig.paper_design("octopus")


def test_mechanisms_round_trip_through_their_dicts_and_keep_no_episode_state():
    ms = [Broadcast(keep=5, show=3, relay=False), SyncedMessaging(period=4, budget=2, sync=False),
          Recruitment(watch=2, quorum=0, stop=1.0), TrailReinforcement(evaporation=0.5, noentry=True),
          TransportNetwork(rate=0.7), NearestNeighbours(k=7, verified=True), PartnerCalls(roles=False),
          QuorumMove(quorum=3, strict=False)]
    for m in ms:
        fresh = m.to_dict()
        back = M.from_dict(json.loads(json.dumps(fresh)))
        assert back == m and back.to_dict() == fresh
    fresh = [m.to_dict() for m in ms]
    task = toy.GridRescue(0)
    org = NatureSwarm(ms)
    org.reset(task, 0)
    for t in range(3):
        step(org, task, t)
    assert [m.to_dict() for m in ms] == fresh and all(not any(k.startswith("_") for k in d) for d in fresh)
    assert M.describe(ms[:3]) == "broadcast + synchronized messages + recruitment"


@pytest.mark.parametrize("name", ["grid-rescue", "ticket-triage"])
def test_every_paper_design_plays_both_toy_tasks(name):
    for design in PAPER_DESIGNS:
        r = run_episode(toy.make(name, horizon=8)(1), SwarmConfig.paper_design(design).build(None))
        assert r.steps == 8 and 0.0 <= r.score <= 1.0


def test_the_search_varies_the_new_genes_only_when_asked():
    rng = random.Random(0)
    base = SwarmConfig.natureswarm()
    kids = [adapt.mutate(base, rng, ["natureswarm"], True) for _ in range(300)]
    assert all(k.genes()[g] == "off" for k in kids for g in GENES if g not in SEARCHED)
    kids = [adapt.mutate(base, rng, ["natureswarm"], True, list(GENES)) for _ in range(300)]
    assert {g for k in kids for g in GENES if g not in SEARCHED and k.genes()[g] != "off"} == set(GENES) - set(SEARCHED)
    mk = toy.make("grid-rescue", n_agents=4, side=3, n_sites=3, horizon=6)
    r = search(mk, dev_seeds=[0], generations=1, population=8, keep=3, seed=2, genes=GENES, log=lambda s: None)
    assert any(c.config.genes()[g] != "off" for c in r.ranking for g in GENES if g not in SEARCHED)


def test_proposals_may_set_the_new_genes_when_the_search_varies_them():
    asked = []
    reply = json.dumps({"proposals": [{"sharing": "none", "trails": "ant", "partners": "on", "why": "test"}]})
    model = FunctionModel(lambda s, u: (asked.append(u), reply)[1])
    task = toy.GridRescue(0)
    plain = adapt.propose_configs(model, task, k=1)
    more = adapt.propose_configs(model, task, k=1, genes_searched=list(GENES))
    assert plain[0].trails == "off" and "- trails:" not in asked[0]
    assert more[0].trails == "ant" and more[0].partners == "on" and "- trails: off | ant" in asked[1]
    assert '"switch": ..., "messages": ..., ' in asked[1]


def test_compare_takes_paper_designs_and_adapt_searches_every_gene(tmp_path, capsys):
    from natureswarm.cli import main
    args = ["--task-args", '{"n_agents": 4, "side": 3, "n_sites": 3, "horizon": 6}']
    assert main(["compare", "grid-rescue", *args, "--seeds", "0", "--config", "bee", "--config", "slime"]) == 0
    out = capsys.readouterr().out
    assert "NatureSwarm: recruitment" in out and "NatureSwarm: transport network" in out
    assert main(["adapt", "grid-rescue", *args, "--dev-seeds", "0", "--test-seeds", "5", "--generations", "1",
                 "--population", "6", "--all-genes", "--out", str(tmp_path / "c.json")]) == 0
    assert SwarmConfig.load(tmp_path / "c.json").label()
