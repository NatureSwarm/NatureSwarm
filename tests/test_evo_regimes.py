"""Evolution of whole teams (rescueenv/evo_regimes.py; registrations/prereg_evo_regimes.md).

A genome equal to a named design is that design (same code path, same episode under a rule-based policy); the new Mosaic genes
reduce to the roost when off and do what they say when on; the wolf runs in the 64-drone world; the genome, mutation,
stratified start and selection behave as registered; training and held-out seeds never overlap."""
import importlib
import json
import random
import re

import pytest

from natureswarm.natureenv.common import DecisionEngine
from natureswarm.rescueenv import evo_regimes as E
from natureswarm.rescueenv import fixes as FX
from natureswarm.rescueenv import mission as M
from natureswarm.rescueenv import roost as RR
from natureswarm.rescueenv import span as RS
from natureswarm.rescueenv.orgs import ORGS
from natureswarm.rescueenv.run import random_policy


@pytest.fixture(autouse=True)
def _on_current_classes():
    """tests/test_roost.py reloads the roost modules; rebuild this module's classes on the current ones."""
    if not issubclass(E.MosaicRescue, RR.RoostRescue):
        importlib.reload(E)
    yield


def orders_policy(rows=None, base=random_policy):
    """A rule-based drone policy plus random orders for every drone, group and recommendation a prompt asks for."""
    def pol(d, rng):
        out = base(d, rng)
        for i in re.findall(r"^DRONE (\d+): <option number>", d.prompt, flags=re.M):
            out[f"drone{i}"] = rng.randint(1, d.n_options)
        if "RECOMMEND:" in d.prompt:
            out["recommend"] = rng.randint(0, d.n_options)
        for g in re.findall(r"^GROUP (\d+): <option number", d.prompt, flags=re.M):
            out[f"group{g}"] = rng.randint(0, d.n_options)
        if rows is not None:
            rows.append(d)
        return out
    return pol


def eng(seed, rows=None):
    return DecisionEngine(None, "x", policy=orders_policy(rows), base_seed=seed)


def strip(r):
    r = dict(r)
    r.pop("span", None)
    r.pop("realtime", None)
    return json.dumps(r, sort_keys=True, default=str)


# ----------------------------------------------------------------------------- genome
def test_named_genomes_are_the_seven_designs_and_distinct():
    keys = {n: E.key(g) for n, g in E.NAMED.items()}
    assert keys == {"coordinator": "coordinator", "two-level": "two-level", "solitary": "solitary", "bee": "bee",
                    "threshold2": "threshold-l1a1d1", "wolf": "wolf", "mosaic": "mosaic-11101-net-f0"}
    assert [E.family(g) for g in E.NAMED.values()] == E.FAMILIES
    assert [n for n, g in E.NAMED.items() if E.is_central(g)] == ["coordinator", "two-level"]
    assert E.label(E.NAMED["mosaic"]) == "Mosaic"


def test_neutral_genes_do_not_change_the_design():
    rng = random.Random(1)
    for _ in range(300):
        g = E.random_genome(rng)
        h = E.random_genome(rng)
        for k in E.GENES:                       # copy every expressed gene of g into h
            if k in E.relevant(g):
                h[k] = g[k]
        h["control"], h["levels"], h["channel"] = g["control"], g["levels"], g["channel"]
        if E.family(g) == "mosaic":
            h["mos_majority"] = g["mos_majority"] if g["mos_verify"] else h["mos_majority"]
        assert E.key(h) == E.key(g) and E.relevant(h) == E.relevant(g)


def test_majority_acts_only_with_verify_and_keys_cover_the_space():
    g = dict(E.NAMED["mosaic"], mos_verify=False, mos_majority=True)
    assert E.relevant(g)["mos_majority"] is False
    rng = random.Random(2)
    keys = {E.key(E.random_genome(rng)) for _ in range(20000)}
    # 1 + 1 + 1 + 4 bee + 8 threshold + 2 wolf + (8 + 16) x 2 relays x 3 fades Mosaic
    assert len(keys) == 3 + 4 + 8 + 2 + 24 * 2 * 3


def test_mutation_rates_and_range():
    rng = random.Random(3)
    g = E.NAMED["coordinator"]
    kids = [E.mutate(g, rng) for _ in range(20000)]
    ctrl = sum(k["control"] != g["control"] for k in kids) / len(kids)
    assert abs(ctrl - 0.2) < 0.015
    assert abs(sum(E.key(k) == "coordinator" for k in kids) / len(kids) - 0.64) < 0.02
    for k in kids[:2000]:
        assert set(k) == set(g) and k["mos_fade"] in E.FADES and k["bee"] in E.BEE_VARIANTS


def test_initial_population_is_stratified():
    for regime in E.REGIME_ORDER:
        for line in E.LINES:
            pop = E.initial_population(E.line_rng(regime, line), E.POP)
            fams = [E.family(g) for g in pop]
            assert sum(E.is_central(g) for g in pop) == 5
            assert {"coordinator", "two-level"} <= set(fams)
            assert sorted(f for f in fams if f not in E.CENTRAL) == sorted(["solitary", "bee", "threshold", "wolf", "mosaic"])
    a = E.initial_population(E.line_rng("R0", 0), E.POP)
    b = E.initial_population(E.line_rng("R0", 1), E.POP)
    assert a != b and a == E.initial_population(E.line_rng("R0", 0), E.POP)


def test_selection_keeps_the_best_half_and_breaks_ties_by_efficiency_then_position():
    pop = [dict(E.NAMED["solitary"], levels=i % 2 + 1) for i in range(6)]
    order = E.rank(pop, [0.5, 0.9, 0.9, 0.1, 0.7, 0.9], [0.3, 0.2, 0.4, 0.1, 0.5, 0.2])
    assert order == [2, 1, 5, 4, 0, 3]
    nxt = E.next_generation(pop, order, random.Random(0))
    assert nxt[:3] == [pop[2], pop[1], pop[5]] and len(nxt) == 6


def test_training_and_heldout_seeds_never_overlap():
    held = set().union(*map(set, E.HELDOUT_SEEDS.values()))
    used = set()
    for r in E.REGIME_ORDER:
        for ln in E.LINES:
            for gen in range(E.GENERATIONS):
                s = E.train_seeds(r, ln, gen)
                assert len(s) == E.TRAIN_SEEDS_PER_GEN[r] == len(set(s))
                assert all(1000 <= x < 10000 for x in s) and not set(s) & held
                used |= set(s)
    assert len(used) > 100 and not used & set(range(0, 10)) and not held & set(range(0, 10))


# ----------------------------------------------------------------------------- named designs are reproduced exactly
@pytest.mark.parametrize("regime", ["R0", "R2", "R1"])
@pytest.mark.parametrize("name", list(E.NAMED))
def test_named_genome_reproduces_the_design_under_a_rule_based_policy(regime, name):
    seed = 2
    a = E.make(regime, E.NAMED[name], eng(seed), seed).run()
    b = E.make_named(regime, name, eng(seed), seed).run()
    assert strip(a) == strip(b)
    assert a["audit"]["violations"] == 0


def test_named_genomes_use_the_existing_classes_and_objects():
    cases = {"coordinator": (M.RescueMission, ORGS["hierarchy"]), "solitary": (M.RescueMission, ORGS["solitary"]),
             "bee": (M.RescueMission, ORGS["bee"]), "wolf": (M.RescueMission, ORGS["wolf"]),
             "threshold2": (FX.FixRescue, FX.ORGS["threshold2-v2"]), "mosaic": (RR.RoostRescue, RR.ORGS["roost-v1"])}
    for name, (cls, org) in cases.items():
        for regime in ("R0", "R2"):
            m = E.make(regime, E.NAMED[name], eng(0), 0)
            assert type(m) is cls and m.org is org
    assert E.make("R0", E.NAMED["mosaic"], eng(0), 0).spec is RR.VERSIONS["roost-v1"]
    assert E.make("R0", E.NAMED["threshold2"], eng(0), 0).spec is FX.VERSIONS["threshold2-v2"]
    assert type(E.make("R0", E.NAMED["two-level"], eng(0), 0)).__name__ == "RealRescue"
    assert E.make("R2", E.NAMED["coordinator"], eng(0), 0).cfg.base_down == (15, 45)
    assert E.make("R1", E.NAMED["coordinator"], eng(0), 0).cfg.n_drones == 64


# stored Gemini 2.5 Flash-Lite episodes of earlier studies, replayed through the genome path from the call cache
CACHED = [("R0", "coordinator", "rescue_robust/gemini-2.5-flash-lite/rescue-clustered/hierarchy/s0.json"),
          ("R0", "bee", "rescue_robust/gemini-2.5-flash-lite/rescue-clustered/bee/s1.json"),
          ("R0", "wolf", "rescue_robust/gemini-2.5-flash-lite/rescue-clustered/wolf/s0.json"),
          ("R0", "mosaic", "design_dev/rescue/gemini-2.5-flash-lite/rescue-clustered/roost-v1/s0.json"),
          ("R0", "threshold2", "design_fixes/dev_rescue/gemini-2.5-flash-lite/rescue-clustered/threshold2-v2/s0.json"),
          ("R2", "coordinator", "rescue_robust/gemini-2.5-flash-lite/rescue-basefail/hierarchy/s2.json"),
          ("R2", "solitary", "rescue_robust/gemini-2.5-flash-lite/rescue-basefail/solitary/s0.json"),
          ("R2", "mosaic", "design_dev/rescue/gemini-2.5-flash-lite/rescue-basefail/roost-v1/s1.json"),
          ("R1", "coordinator", "span/rescue/gemini-2.5-flash-lite/simple-64/hierarchy/s0.json")]


def _sub(a, b):
    if isinstance(b, dict):
        return isinstance(a, dict) and all(k in a and _sub(a[k], v) for k, v in b.items())
    return a == b


# ----------------------------------------------------------------------------- variants
def test_threshold_without_its_fixes_is_the_original_threshold_design():
    g = dict(E.NAMED["threshold2"], thr_local=False, thr_areas=False, thr_adaptive=True)
    for regime, mission in (("R0", "rescue-clustered"), ("R2", "rescue-basefail")):
        a = E.make(regime, g, eng(3), 3).run()
        b = M.RescueMission(RR.ALL_MISSIONS[mission], ORGS["threshold"], eng(3), 3).run()
        assert strip(a) == strip(b)


def test_bee_and_wolf_variants_are_the_existing_designs():
    for v, org in E.BEE_ORG.items():
        assert E.make("R0", dict(E.NAMED["bee"], bee=v), eng(0), 0).org is ORGS[org]
    assert E.make("R0", dict(E.NAMED["wolf"], wolf_roles=False), eng(0), 0).org is ORGS["wolf-noroles"]


@pytest.mark.parametrize("regime", ["R0", "R2", "R1"])
def test_mosaic_class_with_the_new_genes_off_is_the_roost(regime):
    """MosaicRescue (and its span clone) with relay = network and fade = 0 reproduces the roost exactly, prompts too."""
    spec = E.MosaicSpec(coverage=True, status=True, verify=True, pairing=True)
    cfg = E.regime_config(regime)
    ra, rb = [], []
    if regime == "R1":
        S = E.span_classes(cfg.districts)
        a = S.Mosaic(cfg, RR.ORGS["roost-v1"], eng(4, ra), 4, spec).run()
    else:
        a = E.MosaicRescue(cfg, RR.ORGS["roost-v1"], eng(4, ra), 4, spec).run()
    b = E.make(regime, E.NAMED["mosaic"], eng(4, rb), 4).run()
    assert strip(a) == strip(b)
    def calls(rows):                      # decisions of one batch run in parallel: compare them in a fixed order
        return sorted((d.tick, d.agent, d.system, d.prompt) for d in rows)
    assert calls(ra) == calls(rb)


def test_contact_relay_passes_records_one_hop_per_tick_between_drones_in_radio_range():
    g = dict(E.NAMED["mosaic"], mos_relay="contact")
    m = E.make("R0", g, eng(5), 5)
    assert "one hop per tick" in m.system(m.drones[0]) and E.NETWORK_TEXT not in m.system(m.drones[0])
    for t in range(14):
        m.step(t)
    alive = [d for d in m.drones if d.alive]
    # a fresh observation of drone a reaches only drones in direct radio range of a at the next exchange
    a = alive[0]
    m.store[a.aid][999] = {a.aid: (1, 0, 99)}
    before = {d.aid: dict(m.store[d.aid]) for d in alive}
    m._t = 14
    m.radio()
    m.channels(14)
    for d in alive:
        near = d is a or any(M.eucl(d.pos, o.pos) <= m.cfg.comms for o in [a] if o is not d)
        assert (999 in m.store[d.aid]) == near, (d.aid, near)
    # network relay: the same record reaches every drone of a's radio component at once
    gn = E.NAMED["mosaic"]
    n = E.make("R0", gn, eng(5), 5)
    for t in range(14):
        n.step(t)
    b = [d for d in n.drones if d.alive][0]
    n.store[b.aid][999] = {b.aid: (1, 0, 99)}
    n._t = 14
    n.radio()
    n.channels(14)
    comp = n.comp[b.aid]
    for d in n.drones:
        if d.alive:
            assert (999 in n.store[d.aid]) == (n.comp.get(d.aid) == comp)
    assert before                                       # (the snapshot exists)


def test_contact_relay_still_works_when_the_base_fails_and_on_the_base_pad():
    g = dict(E.NAMED["mosaic"], mos_relay="contact")
    r = E.make("R2", g, eng(6), 6).run()
    assert r["counts"]["roost_merges"] > 0 and r["audit"]["violations"] == 0


def test_fade_drops_old_reports_of_others_but_not_own_observations():
    g = dict(E.NAMED["mosaic"], mos_fade=10)
    m = E.make("R0", g, eng(7), 7)
    assert E.fade_text(10).strip() in m.system(m.drones[0])
    for t in range(3):
        m.step(t)
    d, o = m.drones[0], m.drones[1]
    s_old, s_new, s_own = m.sites[0], m.sites[1], m.sites[2]
    t = 30
    m._t = t
    m.store[d.aid] = {s_old.sid: {o.aid: (2, 0, t - 11)}, s_new.sid: {o.aid: (2, 0, t - 10)}}
    m.detected = {s.sid: 0 for s in m.sites}
    d.known[s_own.sid] = M.Know(s_own.pos, 1, 0, t - 25, "self")
    opts, _ = m.options(d, t)
    sids = {p[1][0]: p[1][2] for p in opts if p[0] == "site"}
    assert s_old.sid not in sids and sids.get(s_new.sid) == "roost" and sids.get(s_own.sid) == "self"
    m2 = E.make("R0", E.NAMED["mosaic"], eng(7), 7)
    m2._t = t
    m2.set_fire(t)
    m2.radio()
    m2.store[d.aid] = {s_old.sid: {o.aid: (2, 0, t - 11)}}
    m2.detected = {s.sid: 0 for s in m2.sites}
    assert any(p[0] == "site" and p[1][0] == s_old.sid for p in m2.options(m2.drones[0], t)[0])


def test_wolf_runs_in_the_64_drone_world_with_mates_and_district_notes():
    rows = []
    m = E.make("R1", E.NAMED["wolf"], eng(8, rows), 8)
    assert type(m).__name__ == "SpanWolf" and m.org.kind == "wolf" and m.geo.D == 8
    r = m.run()
    assert r["audit"]["violations"] == 0
    sys0 = [d.system for d in rows if d.agent >= 0]
    assert any("You are the lead of your pair" in s for s in sys0) and all("64 search-and-rescue drones" in s for s in sys0)
    assert any("pack-mate" in d.prompt for d in rows)
    for d in rows:                       # every search option names an area of the drone's own district
        dist = re.search(r"^You are (?:at base|[^\n]*? of base) ([A-D][12])[ .]", d.prompt, flags=re.M)
        names = set(re.findall(r"Search the ([A-D][12]) ", d.prompt))
        if dist and names:
            assert names == {dist.group(1)}
    notes = [ln for d in rows for ln in d.prompt.split("\n") if "your pack-mate is searching it" in ln]
    assert notes                          # the note is shown on the district's areas


def test_new_mixins_read_no_map_geometry_name():
    for cls in (E._Mosaic, E._SpanWolf):
        for name, fn in vars(cls).items():
            if callable(fn) and hasattr(fn, "__code__"):
                assert not set(fn.__code__.co_names) & set(RS.GEOMETRY_NAMES), (cls.__name__, name)


@pytest.mark.parametrize("regime", ["R0", "R2", "R1"])
def test_random_genomes_run_without_leaks_in_every_regime(regime):
    rng = random.Random(11)
    fams = set()
    for i in range(10 if regime != "R1" else 4):
        g = E.random_genome(rng, control="self", channel=["mosaic", "threshold", "bee", "wolf"][i % 4])
        fams.add(E.family(g))
        r = E.make(regime, g, eng(i), i).run()
        assert 0 <= r["score"] <= 1 and r["audit"]["violations"] == 0
