"""The settings files of the experiments (``configs/<experiment>.json``).

Each file is the one place where the grid of an experiment is written down. These tests check that every experiment
has one, that it names its paper items, and that the values it repeats from the environments (team sizes, worlds,
registered seeds of the evolution study, ...) are the environments' own.
"""
import json
from pathlib import Path

import pytest

from natureswarm import designs, law
from natureswarm.experiments import EXPERIMENTS, common as C
from natureswarm.natureenv.missions import HARD
from natureswarm.rescueenv import evo_regimes as EV
from natureswarm.rescueenv import read_padding as RP
from natureswarm.textenv import cases as TC

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", list(EXPERIMENTS))
def test_every_experiment_has_a_settings_file_that_names_what_it_reproduces(name):
    cfg = C.config(name)
    module, letter, title = EXPERIMENTS[name]
    assert cfg == json.loads((ROOT / "configs" / f"{name}.json").read_text())
    assert (cfg["experiment"], cfg["letter"], cfg["title"]) == (name, letter, title)
    assert cfg["reproduces"] and cfg["test_bed"] and cfg["paper_run"]
    assert (ROOT / cfg["script"]).is_file() and cfg["script"] == f"scripts/{letter}_{module}.py"


def test_no_settings_file_is_left_without_an_experiment():
    assert sorted(p.stem for p in (ROOT / "configs").glob("*.json")) == sorted(EXPERIMENTS)


def _names(cfg) -> set:
    """Every design name of a settings file."""
    out = set()

    def walk(x, key=""):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list) and key in ("designs", "clean_extra_designs", "comparators"):
            out.update(x)
    walk(cfg)
    return out


@pytest.mark.parametrize("name", list(EXPERIMENTS))
def test_designs_of_the_settings_are_designs_of_the_package(name):
    assert _names(C.config(name)) <= set(designs.DESIGNS)


def test_values_repeated_from_the_environments_are_the_environments_own():
    assert C.config("rescue-scaling")["worlds"] == list(designs.WORLDS)
    small, large = (C.config("rescue-scaling")["ranges"][k]["sizes"] for k in ("small", "large"))
    assert set(small + large) == set(designs.DISTRICT_SIZES)
    rt = C.config("realtime")["studies"]["crossing"]
    assert (rt["sizes"], rt["worlds"]) == (list(designs.REALTIME_SIZES), list(designs.REALTIME_WORLDS))
    assert C.config("natureenv-hard")["missions"] == list(HARD)
    assert C.config("padding-planner")["padding"]["levels"] == list(RP.LEVELS)
    tt = C.config("text-task")
    assert (tt["sizes"], tt["instances"]) == (list(designs.TEXT_SIZES), list(TC.INSTANCES))
    assert C.config("span-law")["calibration_sizes"] == list(law.CAL_SIZES)
    ev = C.config("team-evolution")
    assert (ev["regimes"], ev["lines"], ev["population"], ev["generations"]) == (
        list(EV.REGIME_ORDER), list(EV.LINES), EV.POP, EV.GENERATIONS)
    assert ev["train_seeds_per_generation"] == dict(EV.TRAIN_SEEDS_PER_GEN)
    assert ev["heldout_seeds"] == {k: list(v) for k, v in EV.HELDOUT_SEEDS.items()}
    assert C.config("hub-failures")["natureenv_seeds_by_model"] == \
        C.config("natureenv-grid")["sets"]["confirmation"]["seeds_by_model"]


def test_the_paper_grids_have_the_sizes_the_reproduction_guide_states():
    from natureswarm.experiments import natureenv_grid, natureenv_hard, rescue_scaling
    ns = lambda **kw: __import__("argparse").Namespace(**{"smoke": False, "models": "", "seeds": "", "designs": "", "missions": "",
                                                          "sizes": "", "worlds": "", "assign": "", **kw})
    assert len(natureenv_grid.jobs(ns(set="main"))) == 3456
    assert len(natureenv_hard.jobs(ns())) == 672
    assert len(rescue_scaling.jobs(ns(range="small"))) == 720


@pytest.mark.parametrize("name", list(EXPERIMENTS))
def test_the_launcher_states_the_settings_of_its_experiment(name):
    """The header of scripts/<letter>_<module>.py repeats the paper items, designs, models, sizes, seeds and episode
    count of the settings file, so that a reader of the script sees the grid without opening another file."""
    cfg = C.config(name)
    header = " ".join((ROOT / cfg["script"]).read_text().split('"""')[1].split())
    for item in cfg["reproduces"] + [cfg["test_bed"], cfg["paper_run"], f"configs/{name}.json"]:
        assert " ".join(item.split()) in header, item
    for key in ("designs", "models", "sizes_and_worlds", "seeds"):
        assert " ".join(cfg["summary"][key].split()) in header, key
    if cfg["summary"]["episodes"] != "0":
        assert cfg["summary"]["episodes"] in header
