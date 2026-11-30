"""``natureswarm prompts`` (natureswarm/prompts.py): for every test bed it prints the system text and the prompt that
the run code sends to a model, built by that code, without calling a model. Each test plays the same episode with a
stand-in model that records what it receives, and checks that the command printed exactly those texts."""
import re
from pathlib import Path

import pytest

from natureswarm import cli, designs, prompts
from natureswarm.core import FunctionModel, SwarmConfig, run_episode, toy
from natureswarm.engine import make_engine
from natureswarm.llm import FakeLLM


@pytest.fixture(autouse=True)
def cache(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("NATURESWARM_DATA_CACHE", str(tmp_path_factory.getbasetemp() / "data-cache"))


ROOT = Path(__file__).resolve().parents[1]


class Stop(Exception):
    pass


def recorder(calls, stop=None, reply="DECISION: 1"):
    """A stand-in client that records each (system, prompt) it receives; ``stop(user)`` ends the episode early."""
    def answer(model, system, user):
        if stop is not None and stop(user):
            raise Stop
        calls.append((system, user))
        return reply
    return FakeLLM(answer)


def shown(capsys, *argv):
    code = cli.main(["prompts", *argv])
    return code, capsys.readouterr().out


def check(out, capture, sent):
    """The first prompt of each role is printed, and each is one the run sent to its model."""
    assert capture.prompts
    for p in capture.first():
        assert (p.system, p.user) in sent
        assert f"=== system text ({p.who}) ===\n{p.system}\n" in out
        assert f"=== prompt ({p.who}, time step {p.tick}) ===\n{p.user}" in out


def test_rescue_prints_what_the_drones_and_the_coordinator_receive(capsys):
    for design in ("natureswarm", "coordinator"):
        code, out = shown(capsys, "--env", "rescue", "--design", design, "--drones", "8", "--seed", "0")
        assert code == 0 and "RescueEnv | rescue-clustered, 8 drones" in out
        sent = []
        engine = make_engine("stand-in", 0, "rescueenv", client=recorder(sent, stop=lambda u: not u.startswith("Tick 0 ")))
        mission = designs.make_rescue(design, engine, 0, mission="rescue-clustered", n_drones=8)
        with pytest.raises(Stop):
            mission.run()
        check(out, prompts.capture("rescue", design, 0, 8), sent)
    assert "Built in natureswarm/rescueenv/mission.py: RescueMission.coordinate" in out


def test_natureenv_prints_what_the_scouts_receive(capsys):
    code, out = shown(capsys, "--env", "nature")
    assert code == 0 and "NatureEnv | nest-k7-static" in out and "roost-v3" in out
    sent = []
    designs.make_natureenv("nest-k7-static", "natureswarm", make_engine("stand-in", 0, "natureenv",
                                                                        client=recorder(sent)), 0).run()
    check(out, prompts.capture("nature"), sent)


def test_pandemic_prints_what_the_counties_receive(capsys):
    from natureswarm.pandemicenv import run as P
    code, out = shown(capsys, "--env", "pandemic")
    assert code == 0 and "PandemicEnv | dallas, 16 counties | design swarm4 | seed 400" in out
    sent = []
    with pytest.raises(Stop):
        P.episode(16, "swarm4", model="stand-in", seed=400,
                  client=recorder(sent, stop=lambda u: u.startswith("Day 1 of"), reply=""))
    check(out, prompts.capture("pandemic"), sent)
    code, out = shown(capsys, "--env", "pandemic", "--design", "detect")
    assert code == 2 and "program without a model" in out


def test_text_task_prints_what_the_investigators_receive(capsys):
    from natureswarm.textenv import team as T
    code, out = shown(capsys, "--env", "text")
    assert code == 0 and "neighbour exchange (code name neighbour)" in out
    sent = []
    designs.run_text("neighbour-exchange", 8, 0, 0, "stand-in", T.Caller(recorder(sent, reply="CASE 1: nobody"),
                                                                         "stand-in"))
    check(out, prompts.capture("text"), sent)


@pytest.mark.parametrize("env,task,design", [("core-grid", toy.GridRescue, "natureswarm"),
                                             ("core-tickets", toy.TicketTriage, "natureswarm"),
                                             ("core-grid", toy.GridRescue, "central"),
                                             ("core-tickets", toy.TicketTriage, "bee")])
def test_general_layer_prints_what_its_agents_receive(capsys, env, task, design):
    code, out = shown(capsys, "--env", env, "--design", design)
    assert code == 0 and f"general layer | {task.__name__}" in out
    sent = []
    model = FunctionModel(lambda s, u: (sent.append((s, u)), "{}")[1])
    cfg = SwarmConfig.paper_design(design) if design == "bee" else getattr(SwarmConfig, design)()
    run_episode(task(0), cfg.build(model, workers=1))
    check(out, prompts.capture(env, design), sent)


def test_a_later_time_step_and_every_prompt(capsys):
    code, out = shown(capsys, "--env", "core-grid", "--design", "wolf", "--tick", "3", "--all")
    assert code == 0 and "Time step 3: 8 agent prompts." in out
    assert len(re.findall(r"^=== prompt \(a\d, time step 3\) ===$", out, re.M)) == 8
    assert "Your partner a1 (your flank)" in out
    code, out = shown(capsys, "--env", "text", "--design", "evidence-threshold", "--tick", "1")
    assert code == 0 and "Time step 1:" in out and "investigators up to 1 place away" in out


def test_every_design_that_calls_a_model_has_prompts():
    for design in designs.available("mission"):
        if design not in prompts.NO_PROMPTS:
            assert prompts.capture("rescue", design).prompts, design
    for design in designs.available("natureenv"):
        assert prompts.capture("nature", design, mission="forage-patchy").prompts, design
    for design in designs.available("text"):
        assert prompts.capture("text", design).prompts, design
    with pytest.raises(ValueError, match="no model call"):
        prompts.capture("rescue", "greedy-planner")


def test_listing_and_refusals(capsys):
    code, out = shown(capsys, "--list")
    assert code == 0 and all(f"\n{env}\n" in out for env in prompts.ENVS)
    assert "school" in out and "evidence-threshold" in out and "swarm4" in out
    for argv, text in [(["--env", "core-grid", "--design", "octopus"], "unknown design 'octopus'"),
                       (["--env", "nature", "--mission", "nope"], "unknown NatureEnv mission"),
                       (["--design", "shared-board"], "does not run in this test bed")]:
        code, out = shown(capsys, *argv)
        assert code == 2 and text in out
    assert cli.main([]) == 0 and "natureswarm prompts --env rescue" in capsys.readouterr().out    # the help text


def test_the_example_in_the_docs_is_the_commands_output(capsys):
    blocks = re.findall(r"```text\n(.*?)```", (ROOT / "docs" / "prompts.md").read_text(), re.S)
    assert len(blocks) == 2
    for design, block in zip(("coordinator", "natureswarm"), blocks):
        code, out = shown(capsys, "--env", "rescue", "--design", design, "--drones", "8", "--seed", "0")
        assert code == 0 and out == block
