"""PandemicEnv in the package: the paper's stored P6 episodes of the programs replay exactly, and the designs run by
a model play a whole episode with a stand-in model."""
import json
from pathlib import Path

import pytest

from natureswarm.llm import FakeLLM
from natureswarm.pandemicenv import run as P

GOLDEN = json.loads((Path(__file__).parent / "golden" / "pandemic_p6_rules.json").read_text())


@pytest.fixture(autouse=True)
def cache(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("NATURESWARM_DATA_CACHE", str(tmp_path_factory.getbasetemp() / "data-cache"))


@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_stored_p6_episodes_replay(key):
    n, design = key.split("/")
    got = P.episode(int(n), design, seed=400)["result"]
    for k, v in GOLDEN[key].items():
        assert got[k] == pytest.approx(v, rel=1e-12, abs=1e-9), k


@pytest.mark.parametrize("design", ["swarm4", "coordinator", "board-all"])
def test_model_designs_run_with_a_stand_in_model(design):
    client = FakeLLM(lambda model, system, user: "{}")
    rec = P.episode(16, design, model="fake-model", seed=400, client=client)
    assert rec["result"]["variant_infections"] > 0
    assert len(client.calls) > 0


def test_designs_listed():
    assert {"none", "detect", "oracle", "eva"} <= set(P.RULES)
    assert {"swarm4", "coordinator", "board-all"} <= set(P.MODEL_DESIGNS)
