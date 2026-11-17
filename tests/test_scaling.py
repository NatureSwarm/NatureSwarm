"""Agent-number scaling experiment (natureenv/scaling.py): the two-level hierarchy runs in every mission, its
coordinators see only what their level should see, forage-dense scales the food of every patch with the colony, and
every other design is the standard mission unchanged."""
import re

import pytest

from natureswarm.natureenv.common import ORGS, DecisionEngine
from natureswarm.natureenv.forage import make_patches
from natureswarm.natureenv.missions import make as std_make
from natureswarm.natureenv.missions import spec
from natureswarm.natureenv.run import random_policy
from natureswarm.natureenv.scaling import (DESIGNS, GROUP, H2, SCALING_MISSIONS, SCALING_ORGS, group_of, make, n_groups)


def h2_policy(rows):
    """Random orders for every agent a coordinator prompt names; random recommendation, focus and commitment."""

    def pol(d, rng):
        out = random_policy(d, rng)
        for lab in ("SCOUT", "AGENT"):
            for i in re.findall(rf"^{lab} (\d+): <option number>", d.prompt, flags=re.M):
                out[f"{lab.lower()}{i}"] = rng.randint(1, d.n_options)
        if "RECOMMEND:" in d.prompt:
            out["recommend"] = rng.randint(0, d.n_options)
        if "FOCUS:" in d.prompt:
            out["focus"] = rng.randint(1, d.n_options)
        if "COMMIT:" in d.prompt:
            out["commit"] = rng.choice([0, 0, 0, rng.randint(1, d.n_options)])
        rows.append((d, dict(out)))
        return out
    return pol


def test_registry():
    assert "hierarchy2" not in ORGS and SCALING_ORGS["hierarchy2"] is H2 and H2.kind == "hierarchy"
    assert all(SCALING_ORGS[o] is ORGS[o] for o in DESIGNS if o != "hierarchy2")
    assert n_groups(10) == 1 and n_groups(30) == 3 and n_groups(200) == 20
    sizes = [sum(1 for a in range(n) if group_of(a, n) == g) for n in (30, 55, 200) for g in range(n_groups(n))]
    assert min(sizes) >= GROUP - 1 and max(sizes) <= GROUP


@pytest.mark.parametrize("mission", list(SCALING_MISSIONS))
@pytest.mark.parametrize("n", [10, 30])
def test_hierarchy2_runs_and_levels_see_their_own_information(mission, n):
    rows = []
    e = DecisionEngine(None, "fake", policy=h2_policy(rows), base_seed=0)
    m = make(mission, H2, e, 0, n)
    res = m.run()
    assert 0 <= res["score"] and "h2_log" in res
    G = n_groups(n)
    leaders = [d for d, _ in rows if d.agent <= -2]
    tops = [d for d, _ in rows if d.agent == -1]
    assert leaders and tops
    for d in leaders:
        g = -2 - d.agent
        assert f"group {g + 1} of {G}" in d.prompt
        ids = [int(i) for i in re.findall(r"^(?:SCOUT|AGENT) (\d+): <option number>", d.prompt, flags=re.M)]
        assert all(group_of(i, n) == g for i in ids)          # a group coordinator orders only its own group
        named = {int(i) for i in re.findall(r"(?:scout|bird|agent) (\d+)\b", d.prompt)}
        assert all(group_of(i, n) == g for i in named)        # ... and reads only its own group's reports
    for d in tops:
        assert not re.search(r"(?:scout|bird|agent) \d+\b", d.prompt)   # the top reads only the group coordinators


def test_hierarchy2_guide_for_scouts():
    rows = []
    e = DecisionEngine(None, "fake", policy=h2_policy(rows), base_seed=1)
    make("nest-k7-static", H2, e, 1, 30).run()
    visits = [d for d, _ in rows if d.agent >= 0]
    assert visits and all("Group coordinators each collect" in d.system for d in visits)


@pytest.mark.parametrize("n", [10, 50, 200])
def test_forage_dense_scales_food_with_the_colony(n):
    e = DecisionEngine(None, "fake", policy=random_policy, base_seed=0)
    m = make("forage-dense", ORGS["bee"], e, 0, n)
    base = make_patches(spec("forage-patchy")[1], 0)
    assert [p.volume for p in m.patches] == pytest.approx([p.volume * n / 8 for p in base])
    assert [p.q for p in m.patches] == [p.q for p in base] and len(m.colonies[0].agents) == n


@pytest.mark.parametrize("org", ["solitary", "bee", "board", "hierarchy-wide"])
@pytest.mark.parametrize("mission", ["nest-k7-static", "migrate-f10-hawks"])
def test_other_designs_are_the_standard_missions(org, mission):
    e1 = DecisionEngine(None, "fake", policy=random_policy, base_seed=2)
    e2 = DecisionEngine(None, "fake", policy=random_policy, base_seed=2)
    r1 = make(mission, ORGS[org], e1, 2, 30).run()
    r2 = std_make(mission, ORGS[org], e2, 2, n_agents=30).run()
    assert r1["score"] == r2["score"] and e1.calls == e2.calls
