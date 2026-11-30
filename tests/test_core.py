"""The general layer (natureswarm.core): tasks, records, mechanisms, organizations, configurations and the search.

Everything here runs without a key: organizations without a model use the model-free rules, and model calls are
replaced by small functions.
"""
import json

import pytest

from natureswarm.core import (CentralCoordinator, ClaimMarks, Fact, FirstHandReports, FunctionModel, MessageBoard,
                              Mechanism, NatureSwarm, NeighbourSharing, NetworkSharing, Option, Record,
                              ResponseThreshold, Stigmergy, StepResult, SwarmConfig, Task, compare, confirm,
                              run_episode, search)
from natureswarm.core import toy
from natureswarm.core.task import option_by_id


# ---------------------------------------------------------------------------------------------- records
def test_record_merge_keeps_newest_and_pools_observers():
    a, b = Record("a"), Record("b")
    a.observe([Fact("site:1", "found", "2 people")], t=1)
    b.observe([Fact("site:1", "found", "1 person")], t=3)
    a.merge(b)
    e = a.entries["site:1"]
    assert e.t == 3 and e.text == "1 person" and e.observers == {"a", "b"}
    assert b.entries["site:1"].observers == {"b"}          # merging never changes the other record


def test_finished_work_and_reopened_work():
    a, b = Record("a"), Record("b")
    a.observe([Fact("area:1", "done")], t=3)
    b.observe([Fact("area:1", "found")], t=1)
    a.merge(b)
    assert a.is_done("area:1")                 # an older report does not reopen finished work
    b.observe([Fact("area:1", "found")], t=5)
    a.merge(b)
    assert not a.is_done("area:1")             # a newer one does (the shelf emptied again)


def test_fading_spares_own_reports():
    r = Record("a")
    r.observe([Fact("x", "found")], t=0)
    other = Record("b")
    other.observe([Fact("y", "found")], t=0)
    r.merge(other)
    r.forget(now=20, horizon=10)
    assert "x" in r.entries and "y" not in r.entries


def test_option_parsing():
    opts = [Option("A", "a"), Option("search-1-2", "b"), Option("wait", "w", wait=True)]
    assert option_by_id(opts, "A").id == "A"
    assert option_by_id(opts, '{"option": "search-1-2"}').id == "search-1-2"
    assert option_by_id(opts, "I choose [search-1-2] because").id == "search-1-2"
    assert option_by_id(opts, "nothing useful") is None


# ---------------------------------------------------------------------------------------------- a tiny task
class Line(Task):
    """Agents on a line of cells; each cell holds one job; a job done twice wastes a step."""
    horizon = 12

    def __init__(self, seed=0, n=4, cells=8, cut=False):
        super().__init__(seed)
        self.n, self.cells, self.cut = n, cells, cut
        self.done_cells, self.wasted = set(), 0

    def agents(self):
        return [f"a{i}" for i in range(self.n)]

    def describe(self):
        return "Do the job in every cell once."

    def observe(self, agent):
        return f"{len(self.done_cells)} cells done"

    def options(self, agent, known=()):
        return [Option(f"c{i}", f"do cell {i}", target=f"cell:{i}", demand=0.5) for i in range(self.cells)] + \
               [Option("wait", "wait", wait=True)]

    def neighbours(self, agent):
        return [] if self.cut else None

    def step(self, choices):
        facts = {}
        for a, oid in choices.items():
            if oid == "wait":
                continue
            if oid in self.done_cells:
                self.wasted += 1
            self.done_cells.add(oid)
            facts[a] = [Fact(f"cell:{oid[1:]}", "done", f"cell {oid[1:]} done")]
        return StepResult(facts)

    def score(self):
        return len(self.done_cells) / self.cells

    def done(self):
        return len(self.done_cells) == self.cells

    def summary(self):
        return {"wasted": self.wasted}


def test_stigmergy_and_sharing_avoid_repeated_work():
    shared = run_episode(Line(0), NatureSwarm([NeighbourSharing(), Stigmergy(fade=0)]))
    alone = run_episode(Line(0, cut=True), NatureSwarm([NeighbourSharing(), Stigmergy(fade=0)]))
    assert shared.score == 1.0
    assert shared.summary["wasted"] <= alone.summary["wasted"]


def test_network_sharing_reaches_everyone():
    org = NatureSwarm([NetworkSharing(), Stigmergy(fade=0)])
    task = Line(0)
    org.reset(task, 0)
    org.records["a0"].observe([Fact("cell:3", "done")], 0)
    org.decide(task, 1)
    assert all(org.records[a].is_done("cell:3") for a in task.agents())


def test_claim_marks_and_first_hand_marks():
    org = NatureSwarm([ClaimMarks(), FirstHandReports(quorum=2)])
    task = Line(0)
    org.reset(task, 0)
    org.records["a0"].claim("a1", "cell:2", 0)
    org.records["a0"].entries["cell:4"] = org.records["a0"].entries.get("cell:4") or None or \
        __import__("natureswarm.core.record", fromlist=["Entry"]).Entry("cell:4", "found", "job", 0, frozenset({"a3"}))
    notes = dict((o.id, n) for o, n in org.shaped("a0", 1))
    assert "already on it" in notes["c2"]
    assert "unconfirmed" in notes["c4"]


def test_response_thresholds_follow_the_budget():
    m = ResponseThreshold(low=0.1, high=0.9, budget=0.25, rate=0.5)
    org = NatureSwarm([m])
    task = Line(0, n=8)
    org.reset(task, 0)
    before = sum(m._theta.values())
    for t in range(5):
        org.decide(task, t)
        org.learn(task, StepResult({}), t)
    assert sum(m._theta.values()) > before        # more than a quarter responded, so thresholds rose


# ---------------------------------------------------------------------------------------------- organizations with a model
def first_option(system, user):
    """A stand-in model: picks the first option listed, posts a fixed message, or orders every agent."""
    import re
    if "coordinator of the whole team" in system:
        orders = {}
        for block in user.split("\n\n"):
            lines = block.strip().split("\n")
            if len(lines) > 1 and lines[0].endswith(":") and lines[1].startswith("["):
                orders[lines[0][:-1]] = re.match(r"\[([^\]]+)\]", lines[1]).group(1)
        return json.dumps({"orders": orders})
    m = re.search(r"\n\[([^\]]+)\]", user)
    return json.dumps({"option": m.group(1), "post": "on it"})


@pytest.mark.parametrize("org", [lambda m: NatureSwarm([NeighbourSharing(), Stigmergy()], m),
                                 lambda m: CentralCoordinator(m), lambda m: MessageBoard(m)])
def test_organizations_call_the_model(org):
    model = FunctionModel(first_option)
    r = run_episode(toy.GridRescue(0, n_agents=4, side=3, n_sites=3, horizon=6), org(model))
    assert r.calls == model.calls > 0
    assert 0.0 <= r.score <= 1.0


def test_coordinator_switch_when_the_base_is_silent():
    class Silent(toy.GridRescue):
        def coordinator_reachable(self, agent):
            return self.t < 3
    cfg = SwarmConfig.natureswarm(switch="on")
    org = cfg.build(None)
    r = run_episode(Silent(0, n_agents=4, side=3, n_sites=3, horizon=15), org)
    assert org.switched_at is not None and org.switched_at >= 3
    assert r.score > 0


def test_custom_mechanism_hook():
    class Prefer(Mechanism):
        name = "prefer even cells"

        def shape(self, swarm, agent, options, t):
            return [(o, n + (" [even]" if o.id[1:].isdigit() and int(o.id[1:]) % 2 == 0 else "")) for o, n in options]
    org = NatureSwarm([Prefer()])
    org.reset(Line(0), 0)
    assert any("[even]" in n for _, n in org.shaped("a0", 0))


# ---------------------------------------------------------------------------------------------- configurations and search
def test_config_round_trip(tmp_path):
    cfg = SwarmConfig.natureswarm(sharing="network", fade=5, quorum=3, threshold="0.5")
    p = tmp_path / "cfg.json"
    cfg.save(p)
    back = SwarmConfig.load(p)
    assert back == cfg and back.key() == cfg.key()
    org = back.build(None)
    assert [type(m).__name__ for m in org.mechanisms] == ["NetworkSharing", "Stigmergy", "ClaimMarks",
                                                          "FirstHandReports", "ResponseThreshold"]


@pytest.mark.parametrize("name", ["grid-rescue", "ticket-triage"])
def test_toy_tasks_run_under_every_organization(name):
    mk = toy.make(name)
    table = compare(mk, {c.label(): (lambda c=c: c.build(None)) for c in
                         [SwarmConfig.natureswarm(), SwarmConfig.central(), SwarmConfig.board(),
                          SwarmConfig.solitary()]}, seeds=[0, 1], print_table=False)
    assert all(0.0 <= v["mean"] <= 1.0 for v in table.values())


def test_records_help_in_grid_rescue():
    mk = toy.make("grid-rescue")
    table = compare(mk, {"ns": lambda: SwarmConfig.natureswarm().build(None),
                         "solo": lambda: SwarmConfig.solitary().build(None)}, seeds=range(4), print_table=False)
    assert table["ns"]["mean"] > table["solo"]["mean"]


def test_search_and_confirm_are_reproducible():
    mk = toy.make("grid-rescue", n_agents=6, side=4, n_sites=6, horizon=20)
    a = search(mk, dev_seeds=[0, 1], generations=1, population=6, keep=3, seed=4, log=lambda s: None)
    b = search(mk, dev_seeds=[0, 1], generations=1, population=6, keep=3, seed=4, log=lambda s: None)
    assert a.best == b.best and a.episodes == b.episodes
    assert a.ranking[0].mean >= a.ranking[-1].mean
    table = confirm(mk, a.best, test_seeds=[10, 11], print_table=False)
    assert a.best.label() in table


def test_search_respects_the_episode_budget():
    mk = toy.make("ticket-triage", horizon=10)
    r = search(mk, dev_seeds=[0, 1, 2], generations=3, population=10, max_episodes=12, log=lambda s: None)
    assert r.episodes <= 12


def test_model_proposals_enter_the_search():
    proposal = json.dumps({"proposals": [{"sharing": "network", "stigmergy": "mark", "fade": 20, "claims": "avoid",
                                          "quorum": 1, "threshold": "off", "switch": "off", "why": "test"}]})
    mk = toy.make("grid-rescue", n_agents=4, side=3, n_sites=3, horizon=10)
    r = search(mk, dev_seeds=[0], generations=0, population=5, propose=FunctionModel(lambda s, u: proposal),
               log=lambda s: None)
    assert any(c.origin == "proposed" for c in r.ranking)


# ---------------------------------------------------------------------------------------------- command line
def test_compare_and_adapt_commands(tmp_path, capsys):
    from natureswarm.cli import main
    assert main(["compare", "ticket-triage", "--task-args", '{"horizon": 8}', "--seeds", "0-1",
                 "--json", str(tmp_path / "t.json")]) == 0
    assert "central coordinator" in capsys.readouterr().out
    out = tmp_path / "chosen.json"
    assert main(["adapt", "grid-rescue", "--task-args", '{"n_agents": 4, "side": 3, "n_sites": 3, "horizon": 8}',
                 "--dev-seeds", "0", "--test-seeds", "5", "--generations", "1", "--population", "5",
                 "--out", str(out)]) == 0
    assert SwarmConfig.load(out).label()
    assert main(["compare", "grid-rescue", "--task-args", '{"n_agents": 4, "side": 3, "n_sites": 3, "horizon": 8}',
                 "--seeds", "0", "--config", str(out)]) == 0


def test_custom_task_from_a_module(tmp_path, monkeypatch):
    from natureswarm.core.cli import task_factory
    (tmp_path / "mytask.py").write_text("from natureswarm.core.toy import GridRescue as MyTask\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    mk = task_factory("mytask:MyTask", '{"n_agents": 3}')
    assert len(mk(0).agents()) == 3
