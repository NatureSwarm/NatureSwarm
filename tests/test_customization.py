"""The recipes of docs/customization.md: a new design, a new mission and a new model back end, each in a few lines."""
import pytest

from natureswarm import designs, run_natureenv, run_rescue
from natureswarm.llm import FakeLLM
from natureswarm.natureenv import missions as nature_missions
from natureswarm.natureenv.common import ORGS as NATURE_ORGS, Org
from natureswarm.natureenv.nest import NestConfig
from natureswarm.rescueenv import missions as rescue_missions
from natureswarm.rescueenv.mission import RescueConfig
from natureswarm.rescueenv.orgs import ORGS as RESCUE_ORGS, RescueOrg


@pytest.fixture
def registries():
    """Hand out the registries and take the test's entries out again."""
    regs = (NATURE_ORGS, RESCUE_ORGS, designs.DESIGNS, rescue_missions.ALL_MISSIONS, nature_missions.MISSIONS)
    before = [dict(r) for r in regs]
    yield
    for r, b in zip(regs, before):
        r.clear()
        r.update(b)


def test_a_new_design_is_two_registrations(registries):
    NATURE_ORGS["flock-5"] = Org("flock-5", "flock", neighbours=5)
    RESCUE_ORGS["flock-5"] = RescueOrg("flock-5", "flock", neighbours=5)
    designs.DESIGNS["flock-5"] = designs.Design(
        "flock-5", "flock, five neighbours", "bird flocks", "each agent sees its five nearest neighbours",
        natureenv="flock-5", mission="flock-5", districts="flock-5")
    rec = run_natureenv("migrate-f30-hawks", "flock-5", seed=2, n_agents=24)
    assert rec["label"] == "flock, five neighbours" and 0 <= rec["score"] <= 1
    assert rec["score"] != run_natureenv("migrate-f30-hawks", "flock", seed=2, n_agents=24)["score"]
    assert 0 <= run_rescue("flock-5", mission="rescue-clustered", seed=1)["score"] <= 1
    assert run_rescue("flock-5", world="simple", n_drones=16, seed=1)["n_drones"] == 16


def test_a_new_mission_is_one_configuration(registries):
    rescue_missions.ALL_MISSIONS["rescue-basefail-long"] = RescueConfig(
        "rescue-basefail-long", "robust", world="rescue-clustered", base_down=(10, 55))
    long_ = run_rescue("coordinator", mission="rescue-basefail-long", seed=3)["score"]
    assert long_ < run_rescue("coordinator", mission="rescue-basefail", seed=3)["score"]     # a longer silence costs more
    nature_missions.MISSIONS["nest-k6-static"] = ("nest", NestConfig("nest-k6-static", k_sites=6, drift="static"))
    assert 0 <= run_natureenv("nest-k6-static", "bee", seed=0)["score"] <= 1


def test_a_model_back_end_is_a_client_with_generate():
    """Any object with the client's ``generate`` serves as a back end; here the fake one of the test suite."""
    seen = []

    def reply(model, system, user):
        seen.append(model)
        return "I take the first option.\nDECISION: 1"
    rec = run_natureenv("nest-k4-static", "solitary", "my-model", 0, client=FakeLLM(reply))
    assert seen and set(seen) == {"my-model"} and rec["llm"]["calls"] == len(seen)
