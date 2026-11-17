"""Test configuration.

The suite runs offline: no test makes a network call or needs a key (agents are played by model-free policies, and
the language-model client is exercised with a fake transport).

Tests that replay many episodes or teams of 64 drones carry the marker ``slow`` and are left out of the default run
(``python -m pytest -q``; see ``addopts`` in pyproject.toml). Run everything with ``python -m pytest -q -m "slow or not slow"``.
"""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))              # helper modules of the tests (golden_cases)
sys.path.insert(0, str(HERE.parent))       # the package, when the tests run from a clone without installation

# test functions whose parametrized grids take more than about ten seconds in total
SLOW = {
    "test_rescueenv.py": {"test_robust_missions_run_and_classic_parses_every_prompt", "test_every_mission_runs_with_every_org",
                          "test_classic_parses_every_prompt"},
    "test_evo_regimes.py": {"test_named_genome_reproduces_the_design_under_a_rule_based_policy",
                            "test_random_genomes_run_without_leaks_in_every_regime"},
    "test_span.py": {"test_one_district_with_standard_radio_is_the_standard_mission"},
    "test_text_clean.py": {"test_cue_rules_settle_the_old_generator_and_are_at_chance_on_the_clean_one"},
    "test_realtime.py": {"test_ideal_rescue_equals_the_standard_mission", "test_every_rescue_design_runs_under_the_constraints"},
    "test_router_obs.py": {"test_observable_router_reproduces_coordinator_and_roost"},
    "test_roost.py": {"test_every_development_mission_runs"},
    "test_design_fixes.py": {"test_every_rescueenv_mission_runs_without_leaks"},
    "test_router.py": {"test_rescue_router_identities_and_no_leaks"},
    "test_levels.py": {"test_help_off_drones_never_see_calls_or_called_sites_and_help_on_drones_do"},
    "test_mosaic_adapt.py": {"test_span_large_teams_switch_at_tick_0_and_make_con_f10_calls",
                             "test_standard_missions_make_router_obs_calls",
                             "test_con_f10_comparator_is_the_evolution_study_design_in_r1"},
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        name = getattr(item, "originalname", None) or item.name.split("[")[0]
        if name in SLOW.get(Path(str(item.fspath)).name, ()):
            item.add_marker(pytest.mark.slow)
