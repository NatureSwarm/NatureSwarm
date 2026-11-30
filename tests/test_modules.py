"""NatureSwarm with single modules switched off (``natureswarm.designs.without``; paper Supplementary Note 8).

The pinned episodes were compared with the constructors of the original module-removal study when they were pinned:
both gave the same episodes for every arm (rule-based agents, 16 drones in both district worlds and the eight-drone
missions with radio loss and a silent base).
"""
import json
import sys
from pathlib import Path

import pytest

from natureswarm import designs, run_rescue

PINS = json.loads((Path(__file__).parent / "golden" / "natureswarm_modules.json").read_text())
EXACT = pytest.mark.skipif(sys.version_info < (3, 12), reason="float sums differ before Python 3.12")


def test_the_arms_of_the_papers_study_have_the_studys_code_names():
    fade, team = designs.NEIGHBOUR_FADE, designs.TEAM_WIDE
    assert designs.without(fade, []) == "mosaic-11101-con-f10"
    assert designs.without(fade, ["searched-cells"]) == "mosaic-01101-con-f10"
    assert designs.without(fade, ["status"]) == "mosaic-10101-con-f10"
    assert designs.without(fade, ["empty-sites"]) == "mosaic-11001-con-f10"
    assert designs.without(fade, ["second-drone"]) == "mosaic-11100-con-f10"
    assert designs.without(fade, ["neighbour-relay"]) == "mosaic-11101-net-f10"
    assert designs.without(fade, ["fading"]) == "mosaic-11101-con-f0" == designs.DESIGNS[designs.NEIGHBOUR].districts
    assert designs.without(team, ["searched-cells"]) == "mosaic-01101-net-f0"
    assert designs.without("natureswarm", ["second-drone", "status"]) == "mosaic-10100-net-f0"


def test_modules_that_a_design_does_not_have_cannot_be_removed():
    for design, module in ((designs.TEAM_WIDE, "neighbour-relay"), (designs.NEIGHBOUR, "fading"),
                           ("coordinator", "status"), (designs.NEIGHBOUR, "no-such-module")):
        with pytest.raises(ValueError):
            designs.without(design, [module])


def test_a_variant_is_labelled_in_the_papers_words():
    assert designs.label("mosaic-01101-con-f10") == ("NatureSwarm, neighbour sharing, reports fade after 10 time steps, "
                                                     "without the record of searched cells")
    assert designs.label("mosaic-11100-net-f0") == "NatureSwarm, network-wide sharing, without calls for a second drone"
    assert all(m.label and m.source and m.summary for m in designs.MODULES.values())


@EXACT
@pytest.mark.parametrize("case", sorted(PINS))
def test_variant_episodes_equal_the_pinned_ones(case):
    code, where, n, seed = case.split("|")
    kw = {"mission": where} if where.startswith("rescue-") else {"world": where, "n_drones": int(n)}
    rec = run_rescue(code, seed=int(seed), **kw)
    assert [rec["score"], rec["llm"]["calls"]] == PINS[case]
