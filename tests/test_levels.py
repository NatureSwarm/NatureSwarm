"""Levels of selection (rescueenv/levels.py; registrations/prereg_levels_selection.md).

With every gene on, a team of per-drone genomes is the hand-made Mosaic (roost-v1): the same episode under rule-based
policies (results and prompts). Each gene does what it says when off. Credit, the selection operators (on toy fitness values, no model
call), the initial populations, seeds and the Price partition behave as registered."""
import importlib
import json
import random
from collections import Counter

import numpy as np
import pytest

from natureswarm.natureenv.common import DecisionEngine
from natureswarm.rescueenv import levels as L
from natureswarm.rescueenv import roost as RR
from natureswarm.rescueenv.missions import ALL_MISSIONS
from natureswarm.rescueenv.run import random_policy


@pytest.fixture(autouse=True)
def _on_current_classes():
    """tests/test_roost.py reloads the roost modules; rebuild this module's classes on the current ones."""
    if not issubclass(L.LevelsRescue, RR.RoostRescue):
        importlib.reload(L)
    yield


def eng(seed, rows=None, pol=random_policy):
    def p(d, rng):
        if rows is not None:
            rows.append(d)
        return pol(d, rng)
    return DecisionEngine(None, "x", policy=p, base_seed=seed)


def dump(r):
    r = dict(r)
    r.pop("levels", None)
    return json.dumps(r, sort_keys=True, default=str)


def calls(rows):
    return sorted((d.tick, d.agent, d.system, d.prompt) for d in rows)


# ----------------------------------------------------------------------------- all genes on = hand-made Mosaic
@pytest.mark.parametrize("mission", list(L.MISSIONS) + ["rescue-basefail"])
@pytest.mark.parametrize("seed", [0, 5])
def test_all_on_team_is_the_roost_under_a_rule_based_policy(mission, seed):
    ra, rb = [], []
    a = L.make(mission, [L.ALL_ON] * 8, eng(seed, ra), seed).run()
    b = RR.RoostRescue(ALL_MISSIONS[mission], RR.ORGS["roost-v1"], eng(seed, rb), seed, RR.VERSIONS["roost-v1"]).run()
    assert dump(a) == dump(b)
    assert calls(ra) == calls(rb)
    assert a["audit"]["violations"] == 0


def test_sixteen_drone_all_on_team_is_the_roost():
    ra, rb = [], []
    a = L.make("rescue-scale16", [L.ALL_ON] * 16, eng(3, ra), 3).run()
    b = RR.RoostRescue(ALL_MISSIONS["rescue-scale16"], RR.ORGS["roost-v1"], eng(3, rb), 3, RR.VERSIONS["roost-v1"]).run()
    assert dump(a) == dump(b) and calls(ra) == calls(rb)


def _sub(a, b):
    if isinstance(b, dict):
        return isinstance(a, dict) and all(k in a and _sub(a[k], v) for k, v in b.items())
    return a == b


STORED = ([f"design_dev/rescue/gemini-2.5-flash-lite/rescue-clustered/roost-v1/s{s}.json" for s in (0, 1, 2)]
          + [f"design_confirm/rescue/gemini-2.5-flash-lite/rescue-clustered/roost-v1/s{s}.json" for s in (3, 4, 5)]
          + [f"evo_regimes/episodes/gemini-2.5-flash-lite/R0/mosaic-11101-net-f0/s{s}.json" for s in range(200, 210)])


# ----------------------------------------------------------------------------- the genes
def _run(mission, team, seed, rows=None):
    m = L.make(mission, team, eng(seed, rows), seed)
    res = m.run()
    return m, res


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_share_off_keeps_own_finds_and_searched_cells_out_of_every_record(seed):
    S = L.mixed_slots(seed)
    team = [L.ALL_ON if i in S else L.ALL_OFF for i in range(8)]
    m, res = _run("rescue-clustered", team, seed)
    off = {i for i in range(8) if i not in S}
    for d in m.drones:
        for sid, obs in m.store[d.aid].items():
            assert not (set(obs) & off), "a non-sharer's observation entered a record"
        for oa, v in m.heard[d.aid].items():
            if oa in off:
                assert " of base" not in v[1]          # a non-sharer's status names no site position
    for aid in off:
        coop_seen = np.max(np.stack([m.drones[i].seen for i in S]), axis=0)
        assert (m.pub_seen[aid] <= coop_seen).all()  # it passes on only cells others shared
    assert all(res["levels"]["per_drone"]["reports"][i] == 0 for i in off)
    assert any(res["levels"]["per_drone"]["withheld"][i] > 0 for i in off)
    assert res["audit"]["violations"] == 0


def test_all_off_team_has_empty_records_and_reads_only_own_finds():
    rows = []
    m, res = _run("rescue-wildfire", [L.ALL_OFF] * 8, 4, rows)
    assert all(not any(obs for obs in m.store[d.aid].values()) for d in m.drones)
    assert all((m.pub_seen[d.aid] < 0).all() for d in m.drones)
    assert not any("reported by drone" in d.prompt for d in rows)
    assert not any("Hold position here as a radio relay" in d.prompt for d in rows)
    assert not any("Calls for help" in d.prompt for d in rows)


def test_help_off_drones_never_see_calls_or_called_sites_and_help_on_drones_do():
    seen_on = hidden = 0
    for seed in range(12):
        for mission in L.MISSIONS:
            team = [(1, int(i % 2 == 0), 1) for i in range(8)]       # help on in even slots
            m = L.make(mission, team, eng(seed), seed)
            orig = m.options
            log = []

            def opts(d, t, orig=orig, m=m, log=log):
                o, text = orig(d, t)
                log.append((d.aid, t, o, text, m.active_calls(d, t)))
                return o, text
            m.options = opts
            res = m.run()
            for aid, t, o, text, active in log:
                if aid % 2 == 1:
                    assert "Calls for help" not in text
                    assert not any(x[0] == "site" and x[1][2] == "roost" and x[1][0] in active for x in o)
                else:
                    seen_on += int("Calls for help" in text)
            hidden += sum(res["levels"]["per_drone"]["hidden_calls"]) + sum(res["levels"]["per_drone"]["hidden_sites"])
    assert seen_on > 0 and hidden > 0


def test_relay_off_drones_are_never_offered_relay_duty():
    rows = []
    team = [(1, 1, int(i < 4)) for i in range(8)]
    _run("rescue-clustered", team, 2, rows)
    for d in rows:
        if d.agent >= 4:
            assert "Hold position here as a radio relay" not in d.prompt
    assert any("Hold position here as a radio relay" in d.prompt for d in rows if d.agent < 4)


def test_system_prompt_is_the_same_for_every_genome_and_never_mentions_credit():
    rows = []
    _run("rescue-clustered", [L.from_digit(i) for i in range(8)], 1, rows)
    rows_on = []
    _run("rescue-clustered", [L.ALL_ON] * 8, 1, rows_on)
    sys_by_agent = {d.agent: d.system for d in rows}
    assert sys_by_agent == {d.agent: d.system for d in rows_on}
    for s in sys_by_agent.values():
        assert "credit" not in s.lower() and "gene" not in s.lower() and "fitness" not in s.lower()


# ----------------------------------------------------------------------------- credit
def test_credit_rules_on_a_toy_log():
    log = [[5, 0, 0, 0, [2], [3], ["self"]], [7, 1, 1, 1, [0, 3], [4, 6], ["self", "roost"]],
           [9, 2, 1, 1, [1, 3], [8, 8], ["roost", "roost"]]]
    assert L.credit(log, 4, "split") == [0.5, 0.5, 1.0, 1.0]
    assert L.credit(log, 4, "first") == [1.0, 0.5, 1.0, 0.5]
    src = L.credit_by_source(log, 4)
    assert src["self"] == [0.5, 0.0, 1.0, 0.0] and src["roost"] == [0.0, 0.5, 0.0, 1.0]


@pytest.mark.parametrize("seed", [0, 3, 6])
def test_credit_adds_up_to_the_victims_rescued(seed):
    _, res = _run("rescue-clustered", L.random_team(seed, 0, L.CANDIDATES["C1"]), seed)
    lv = res["levels"]
    for rule in L.CREDIT_RULES:
        assert abs(sum(lv["credit"][rule]) - res["rescued"]) < 1e-9
    trapped = [r for r in lv["rescue_log"] if r[3]]
    assert len(trapped) == res["trapped_rescued"]
    assert all(len(r[4]) == 2 for r in trapped)
    assert sum(lv["rescued_count"]) == res["rescued"] + res["trapped_rescued"]


# ----------------------------------------------------------------------------- operators on toy fitness values
def test_tournament_offspring_are_linear_in_rank_and_ties_are_fair():
    rng = random.Random(0)
    fit = list(range(8))
    cnt = Counter()
    reps = 20000
    for _ in range(reps):
        cnt.update(L.tournament(fit, rng, 8))
    for r in range(8):                      # unit with fitness r has rank 8 - r; expected 2 r / 7 offspring
        assert abs(cnt[r] / reps - 2 * r / 7) < 0.03
    cnt = Counter()
    for _ in range(5000):
        cnt.update(L.tournament([1.0] * 8, rng, 8))
    assert max(cnt.values()) / min(cnt.values()) < 1.1


def _toy(free=(0, 1, 2)):
    teams = L.initial_population(0, L.CANDIDATES["C1"])
    coop = [[L.cooperation(g, L.CANDIDATES["C1"]) for g in t] for t in teams]
    return teams, coop


def test_individual_selection_on_toy_credit_raises_the_better_paid_type():
    teams, coop = _toy()
    ind = [[2.0 - c for c in row] for row in coop]           # defectors earn more
    team_fit = [0.5] * 8
    before = L.mean_cooperation(teams, L.CANDIDATES["C1"])
    after_i, after_r = [], []
    for k in range(200):
        new, _ = L.next_generation("I", teams, team_fit, ind, random.Random(k), (0, 1, 2), mu=0.0)
        after_i.append(L.mean_cooperation(new, L.CANDIDATES["C1"]))
        new, _ = L.next_generation("R", teams, team_fit, ind, random.Random(k), (0, 1, 2), mu=0.0)
        after_r.append(L.mean_cooperation(new, L.CANDIDATES["C1"]))
    assert np.mean(after_i) < before - 0.05
    assert abs(np.mean(after_r) - before) < 0.02


def test_group_and_kin_selection_on_toy_team_scores():
    cand = L.CANDIDATES["C1"]
    teams, coop = _toy()
    team_fit = [float(np.mean(row)) for row in coop]          # teams with more cooperators score higher
    ind = [[2.0 - c for c in row] for row in coop]            # ... although their defectors earn more
    before = L.mean_cooperation(teams, cand)
    g = [L.mean_cooperation(L.next_generation("G", teams, team_fit, ind, random.Random(k), cand.free, 0.0)[0], cand)
         for k in range(300)]
    assert np.mean(g) > before + 0.01
    kin = L.initial_kin(0, cand)
    kfit = [L.cooperation(t[0], cand) for t in kin]
    for k in range(50):
        new, par = L.next_generation("K", kin, kfit, [[0.0] * 8] * 8, random.Random(k), cand.free, 0.05)
        assert all(len(set(t)) == 1 for t in new)
        assert all(p == (row[0][0], -1) for row in par for p in row)


def test_group_offspring_copy_parent_teams_and_migration_rates():
    cand = L.CANDIDATES["C1"]
    teams = [[L.from_digit((k + j) % 8) for j in range(8)] for k in range(8)]
    for regime, m in (("G", 0.05), ("G25", 0.25)):
        for k in range(50):
            new, par = L.next_generation(regime, teams, list(range(8)), [[0.0] * 8] * 8, random.Random(k), cand.free, 0.0)
            assert all(new[i][j] == teams[par[i][j][0]][par[i][j][1]] for i in range(8) for j in range(8))
        share, n = 0, 0
        for k in range(2000):
            out, moved = L.migrate(teams, random.Random(k), m)
            assert sorted(g for t in out for g in t) == sorted(g for t in teams for g in t)
            share += len(moved)
            n += 64
        assert abs(share / n - m) < 0.01


def test_mutation_flips_only_free_genes_at_the_registered_rate():
    rng = random.Random(1)
    flips = Counter()
    for _ in range(20000):
        g = L.mutate((1, 1, 1), rng, 0.02, (0,))
        for i in range(3):
            flips[i] += int(g[i] == 0)
    assert flips[1] == flips[2] == 0 and abs(flips[0] / 20000 - 0.02) < 0.005


def test_initial_populations_start_every_free_gene_at_one_half():
    for name, cand in L.CANDIDATES.items():
        for rep in L.REPLICATES:
            pop = L.initial_population(rep, cand)
            kin = L.initial_kin(rep, cand)
            assert len(pop) == 8 and all(len(t) == 8 for t in pop) and all(len(set(t)) == 1 for t in kin)
            for i in range(3):
                want = 0.5 if i in cand.free else 1.0
                assert L.gene_freq(pop)[i] == want and L.gene_freq(kin)[i] == want
            assert pop == L.initial("I", rep, cand) == L.initial("G", rep, cand) == L.initial("R", rep, cand)


def test_seeds_are_disjoint_and_regimes_share_worlds():
    train = {L.train_seed(r, g) for r in range(7) for g in range(L.GENERATIONS)}
    assert all(1000 <= s < 10000 for s in train)
    assert not train & set(L.PREMISE_SEEDS) and not train & set(L.HELDOUT_SEEDS) and not train & set(L.EXT_SEEDS)
    assert not set(L.PREMISE_SEEDS) & set(L.HELDOUT_SEEDS) and not set(L.HELDOUT_SEEDS) & set(L.EXT_SEEDS)
    assert [L.train_mission(g) for g in range(4)] == ["rescue-clustered", "rescue-wildfire"] * 2


def test_premise_jobs_cover_the_registered_compositions():
    for name, cand in L.CANDIDATES.items():
        jobs = L.premise_jobs(cand, contextual=(name == "C1"))
        labs = Counter(j[0] for j in jobs)
        per = 2 * len(L.PREMISE_SEEDS)
        assert labs["coop"] == labs["selfish"] == labs["mixedA"] == labs["mixedB"] == per
        assert labs["rare_defector"] == labs["rare_cooperator"] == per
        assert (labs["random0"] == per) == (name == "C1")
        for lab, m, s, team in jobs:
            if lab in ("mixedA", "mixedB"):
                assert sum(1 for g in team if g == L.cooperator(cand)) == 4
            if lab.startswith("rare"):
                odd = [i for i, g in enumerate(team) if g != team[(s % 8 + 1) % 8]]
                assert odd == [s % 8]


def test_price_partition_adds_up_and_group_selection_has_no_within_part():
    cand = L.CANDIDATES["C1"]
    teams, coop = _toy()
    team_fit = [float(np.mean(row)) for row in coop]
    ind = [[2.0 - c for c in row] for row in coop]
    z = lambda g: L.cooperation(g, cand)  # noqa: E731
    for regime in ("I", "G", "K", "R"):
        start = L.initial_kin(0, cand) if regime == "K" else teams
        new, par = L.next_generation(regime, start, team_fit, ind, random.Random(3), cand.free)
        p = L.price(start, z, L.offspring_counts(par), new)
        assert abs(p["between"] + p["within"] + p["transmission"] - p["dz"]) < 1e-12
        if regime in ("G", "K"):
            assert abs(p["within"]) < 1e-12
    v = L.variance_parts(L.initial_kin(0, cand), 0)
    assert abs(v["total"] - v["between"] - v["within"]) < 1e-12 and v["within"] == 0 and abs(v["relatedness"] - 1) < 1e-9


def test_gini_and_sibling_share():
    assert L.gini([1, 1, 1, 1]) == 0.0 and abs(L.gini([0, 0, 0, 4]) - 0.75) < 1e-12
    assert L.sibling_share([[(0, -1)] * 8]) == 1.0
    assert L.sibling_share([[(0, j) for j in range(8)]]) == 0.0


