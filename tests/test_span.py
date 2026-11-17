"""Span-of-control study (rescueenv/span.py, natureenv/span.py; registrations/prereg_span.md): with standard factors
every new world reproduces the standard missions exactly, the D-district world is D standard districts, every design
reads what its definition says (local search options, one dance floor per base, district stimuli, district groups,
the coordinator's whole map), no cloned method reads an unpatched geometry name, and the mechanism log is complete."""
import json
import re
import types

import numpy as np
import pytest

from natureswarm.natureenv import roost as NR
from natureswarm.natureenv import scaling as NSC
from natureswarm.natureenv import span as NS
from natureswarm.natureenv.classic import classic_policy as nature_classic
from natureswarm.natureenv.common import DecisionEngine
from natureswarm.natureenv.missions import make as nature_make
from natureswarm.natureenv.missions import spec as nature_spec
from natureswarm.natureenv.run import random_policy as nature_random
from natureswarm.rescueenv import fixes as FX
from natureswarm.rescueenv import realtime as rrt
from natureswarm.rescueenv import roost as RR
from natureswarm.rescueenv import router as RT
from natureswarm.rescueenv import span as RS
from natureswarm.rescueenv import world as W
from natureswarm.rescueenv.classic import classic_policy
from natureswarm.rescueenv.missions import make as std_make
from natureswarm.rescueenv.orgs import ORGS
from natureswarm.rescueenv.run import random_policy


def strip(r):
    r = dict(r)
    r.pop("span", None)
    r.pop("realtime", None)
    return json.dumps(r, sort_keys=True, default=str)


def orders_policy(rows=None):
    """Random drone decisions and random orders for every drone, group and recommendation a prompt asks for."""
    def pol(d, rng):
        out = random_policy(d, rng)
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


def std_rescue(mission, design, eng, seed):
    if design in ("solitary", "bee", "hierarchy"):
        return std_make(mission, ORGS[design], eng, seed)
    if design == "roost-v1":
        return RR.make(mission, design, eng, seed)
    if design == "threshold2-v2":
        return FX.make(mission, design, eng, seed)
    if design == "hierarchy2":
        return rrt.make(mission, design, eng, seed)
    return RT.make(mission, design, eng, seed)


# the standard missions each factor reproduces at its standard value (radio as standard, one district)
REPRO = [("simple", "rescue-clustered", {}),
         ("complex", "rescue-wildfire", dict(trapped_share=0.25, late_group=0)),
         ("complex", "rescue-trapped", dict(world="rescue-trapped", fire_ignitions=1, fire_p=0.045, late_group=0)),
         ("complex", "rescue-late", dict(world="rescue-late", fire_ignitions=1, fire_p=0.045, trapped_share=0.25))]


# ----------------------------------------------------------------------------- reproduction of the standard missions
@pytest.mark.parametrize("kind,mission,over", REPRO)
@pytest.mark.parametrize("design", RS.DESIGNS)
def test_one_district_with_standard_radio_is_the_standard_mission(kind, mission, over, design):
    pol = rrt.classic_adapter(classic_policy) if design == "hierarchy2" else classic_policy
    for p in (pol, orders_policy()):
        a = std_rescue(mission, design, DecisionEngine(None, "x", policy=p, base_seed=1), 1).run()
        cfg = RS.span_config(kind, 8, base_reach=False, coord_floor=0, **over)
        b = RS.make_cfg(cfg, design, DecisionEngine(None, "x", policy=p, base_seed=1), 1).run()
        assert strip(a) == strip(b)


def test_the_complex_world_combines_fire_trapped_victims_and_late_victims():
    c = RS.span_config("complex", 8)
    w = RR.ALL_MISSIONS["rescue-wildfire"]
    assert (c.fire_ignitions, c.fire_p, c.trapped_share, c.late_group, c.late_tick) == (w.fire_ignitions, w.fire_p, 0.5, 6, 25)
    s = RS.span_config("simple", 8)
    assert (s.fire_ignitions, s.trapped_share, s.late_group, s.world) == (1, 0.25, 0, "rescue-clustered")
    assert s.base_reach and c.base_reach and s.districts == 1 and RS.span_config("simple", 128).districts == 16


@pytest.mark.parametrize("design", NS.DESIGNS)
@pytest.mark.parametrize("n", [10, 30])
def test_nest_k7_is_nest_k7_static(design, n):
    for p in (nature_classic, nature_random):
        def pol(d, rng, p=p):
            out = p(d, rng)
            for lab in ("SCOUT", "AGENT"):
                for i in re.findall(rf"^{lab} (\d+): <option number>", d.prompt, flags=re.M):
                    out[f"{lab.lower()}{i}"] = rng.randint(1, d.n_options)
            if "RECOMMEND:" in d.prompt:
                out["recommend"] = rng.randint(0, d.n_options)
            if "FOCUS:" in d.prompt:
                out["focus"] = rng.randint(1, d.n_options)
            return out
        e1 = DecisionEngine(None, "x", policy=pol, base_seed=2)
        a = (NR.make("nest-k7-static", design, e1, 2, n_agents=n) if design.startswith("roost")
             else NSC.make("nest-k7-static", NSC.SCALING_ORGS[design], e1, 2, n)).run()
        b = NS.make("nest-k7", design, DecisionEngine(None, "x", policy=pol, base_seed=2), 2, n).run()
        assert strip(a) == strip(b)


@pytest.mark.parametrize("design", NS.DESIGNS)
def test_forage_wide_with_eight_foragers_is_forage_patchy(design):
    for seed in (0, 1):
        e1 = DecisionEngine(None, "x", policy=nature_random, base_seed=seed)
        if design.startswith("roost"):
            a = NR.make("forage-patchy", design, e1, seed).run()
        elif design == "hierarchy2":
            a = NSC.ForageH2(nature_spec("forage-patchy")[1], NSC.SCALING_ORGS[design], e1, seed).run()
        else:
            a = nature_make("forage-patchy", NSC.SCALING_ORGS[design], e1, seed).run()
        b = NS.make("forage-wide", design, DecisionEngine(None, "x", policy=nature_random, base_seed=seed), seed, 8).run()
        assert strip(a) == strip(b)


# ----------------------------------------------------------------------------- geometry and world
def test_one_district_geometry_is_the_standard_map():
    g = RS.geometry(1)
    assert g.shape == (W.SIZE, W.SIZE) and g.AREAS == W.AREAS and g.N_SEARCH == W.N_SEARCH
    assert np.array_equal(g.AREA_MASK, W.AREA_MASK) and np.array_equal(g.X, W.X) and np.array_equal(g.Y, W.Y)
    for p in W.CELLS:
        assert g.area_of(p) == W.area_of(p) and g.place(p) == W.place(p) and g.on_base(p) == W.on_base(p)
        assert g.inside(p)
    assert not g.inside((18, 0)) and not g.inside((0, -18))


@pytest.mark.parametrize("D", [2, 4, 8, 16])
def test_districts_tile_the_map_and_name_their_cells(D):
    g = RS.geometry(D)
    assert g.W * g.H == D * 35 * 35 and len(g.bases) == D and len(set(g.names)) == D
    assert (g.AREA_MASK.sum(axis=0) <= 1).all() and g.N_SEARCH == D * W.N_SEARCH
    assert g.names[0] == "A1" and g.bases[0] == (0, 0)
    rng = np.random.default_rng(0)
    for _ in range(400):
        p = (int(rng.integers(-17, g.W - 17)), int(rng.integers(-17, g.H - 17)))
        k = g.district_of(p)
        bx, by = g.bases[k]
        assert max(abs(p[0] - bx), abs(p[1] - by)) <= 17                 # every cell belongs to its nearest base
        assert g.home(p) == (bx, by)
        a = g.area_of(p)
        assert a == -1 or (a // 16 == k and g.AREA_MASK[a][p[0] + 17, p[1] + 17])
        assert g.place(p).endswith(f"of base {g.names[k]}")
        assert g.on_base(p) == (max(abs(p[0] - bx), abs(p[1] - by)) <= 1)
    for k, (bx, by) in enumerate(g.bases):
        assert g.on_base((bx, by)) and g.area_of((bx, by)) == -1 and g.name_of((bx, by)) == g.names[k]


@pytest.mark.parametrize("kind", ["simple", "complex"])
def test_every_district_is_a_standard_world_and_density_is_constant(kind):
    D = 4
    cfg = RS.span_config(kind, 8 * D)
    g = RS.geometry(D)
    rub, ign, sites, victims = RS.build_world(cfg, 3, g)
    per = []
    for k, (bx, by) in enumerate(g.bases):
        ck = RS.span_config(kind, 8, world=RS.district_world(cfg, k))
        r2, i2, s2, v2 = RS.build_world(ck, 3, RS.geometry(1))
        assert np.array_equal(rub[bx:bx + 35, by:by + 35], r2) and np.array_equal(ign[bx:bx + 35, by:by + 35], i2)
        mine = [s for s in sites if g.district_of(s.pos) == k]
        assert [(s.pos[0] - bx, s.pos[1] - by, s.group, s.appears, s.rubble) for s in mine] == \
               [(s.pos[0], s.pos[1], s.group, s.appears, s.rubble) for s in s2]
        assert [(victims[v].trapped, victims[v].appears) for s in mine for v in s.victims] == \
               [(v2[v].trapped, v2[v].appears) for s in s2 for v in s.victims]
        per.append(sum(len(s.victims) for s in mine))
    assert per == [18 if kind == "simple" else 24] * D
    assert all(victims[v].sid == s.sid for s in sites for v in s.victims) and [v.vid for v in victims] == list(range(len(victims)))
    if kind == "complex":
        assert sum(v.trapped for v in victims) == D * 12 and sum(v.appears == 25 for v in victims) == D * 6
    assert RS.district_world(cfg, 0) == RS.WORLDS[kind]


def test_drones_start_at_their_district_base():
    m = RS.make("simple", 32, "solitary", DecisionEngine(None, "x", policy=random_policy), 0)
    assert [d.pos for d in m.drones] == [m.geo.bases[i // 8] for i in range(32)]


# ----------------------------------------------------------------------------- the cloned classes
def _names(code) -> set:
    out = set(code.co_names)
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            out |= _names(c)
    return out


# methods allowed to read SIZE (the standard 35 x 35): RescueMission.__init__ (its arrays are replaced by the span
# __init__), RescueMission.sense (overridden, never called) and prompt text that the span text replaces
SIZE_OK = {"__init__", "sense", "system", "coord_system"}


def test_no_cloned_method_reads_an_unpatched_geometry_name():
    for D in (2, 16):
        C = RS.classes(D)
        P = C.geo.patch()
        for cls in C.all:
            for name, v in cls.__dict__.items():
                fs = [v] if isinstance(v, types.FunctionType) else (
                    [v.__func__] if isinstance(v, (staticmethod, classmethod)) else
                    [x for x in (v.fget, v.fset, v.fdel) if x] if isinstance(v, property) else [])
                for f in fs:
                    used = _names(f.__code__)
                    for g in RS.GEOMETRY_NAMES:
                        if g in used:
                            assert f.__globals__[g] is P[g], (cls.__name__, name, g)
                    for g in RS.UNPATCHED:
                        if g in used:
                            assert g == "SIZE" and name in SIZE_OK, (cls.__name__, name, g)
                    assert "import" not in name
        assert C.Base.sense is not C.M.sense and "super" not in _names(C.Base.sense.__code__)


def test_cloned_classes_leave_the_standard_classes_unchanged():
    C = RS.classes(4)
    import natureswarm.rescueenv.mission as M
    assert M.AREAS is W.AREAS and M.RescueMission.options.__globals__["AREAS"] is W.AREAS
    assert C.M.options.__globals__["AREAS"] is C.geo.AREAS and C.M is not M.RescueMission
    assert issubclass(C.Router, C.Roost.__mro__[2]) and RS.classes(4) is C


# ----------------------------------------------------------------------------- what each design reads, D > 1
def run_rows(kind, n, design, seed=0):
    rows = []
    m = RS.make(kind, n, design, DecisionEngine(None, "x", policy=orders_policy(rows), base_seed=seed), seed)
    res = m.run()
    rows.sort(key=lambda d: (d.tick, d.agent))          # policies run in parallel threads: order the calls
    return m, res, rows


@pytest.mark.parametrize("design", ["solitary", "bee", "roost-v1", "threshold2-v2"])
def test_drones_are_offered_the_areas_of_their_district_only(design):
    m, res, rows = run_rows("complex", 32, design)
    assert res["audit"]["violations"] == 0 and rows
    for d in rows:
        names = re.findall(r"^\d+\. Search the (\w\d) (?:inner|outer) [a-z-]+ area", d.prompt, flags=re.M)
        assert len(names) == 16 and len(set(names)) == 1
        where = re.search(r"You are (?:at base (\w\d)|.*? of base (\w\d) )", d.prompt)
        assert where and names[0] in where.groups()
        assert "35 by 35 cells with the base in the middle" not in d.system
        assert "working from 4 base stations" in d.system and "reaches every drone" in d.system
        fire = re.search(r"^Fire: (.*)$", d.prompt, flags=re.M)
        if fire and "burning in the" in fire.group(1):
            assert set(re.findall(r"(\w\d) (?:inner|outer)", fire.group(1))) <= {names[0]}


def test_coordinator_reads_every_drone_site_and_area_and_orders_every_idle_drone():
    m, res, rows = run_rows("simple", 32, "hierarchy")
    assert rows and all(d.agent == -1 for d in rows)
    for d in rows:
        assert len(re.findall(r"^- drone \d+:", d.prompt, flags=re.M)) == 32
        assert len(re.findall(r"^\d+\. Search the \w\d (?:inner|outer)", d.prompt, flags=re.M)) == 64
        assert "out of radio range" not in d.prompt
        lost = re.findall(r"^- drone (\d+): lost contact at tick", d.prompt, flags=re.M)
        assert all(not m.drones[int(i)].alive for i in lost)
        assert "every drone" in d.system and "network of 4 base stations" in d.system
    calls = res["span"]["calls"]
    assert len(calls) == len(rows) == res["counts"]["coord_calls"]
    assert sum(c[2] for c in calls) == sum(1 for a in res["span"]["assign"] if a[2] >= 0)
    assert all(a[2] >= 0 for a in res["span"]["assign"])                  # every assignment is an order


def test_two_level_groups_are_districts():
    m, res, rows = run_rows("complex", 32, "hierarchy2")
    groups = [d for d in rows if d.agent <= -2]
    tops = [d for d in rows if d.agent == -1]
    assert groups and tops
    for d in groups:
        g = -2 - d.agent
        nm = m.geo.names[g]
        ids = [int(i) for i in re.findall(r"^DRONE (\d+): <option number>", d.prompt, flags=re.M)]
        assert ids and all(i // 8 == g for i in ids)
        assert set(int(i) for i in re.findall(r"^- drone (\d+):", d.prompt, flags=re.M)) == set(range(8 * g, 8 * g + 8))
        assert set(re.findall(r"^\d+\. Search the (\w\d) ", d.prompt, flags=re.M)) == {nm}
        assert f"group {g + 1} of 4" in d.prompt and "eight drones" in d.system
    for d in tops:
        assert "in 4 groups of about 8" in d.prompt
    assert {c[1] for c in res["span"]["calls"]} >= {-1, -2}


def test_bee_adverts_are_shown_only_at_their_base():
    rows = []
    m = RS.make("simple", 16, "bee", DecisionEngine(None, "x", policy=orders_policy(rows), base_seed=0), 0)
    for t in range(60):
        m.step(t)
        for a in m.adverts:
            assert a["base"] in (0, 1)
    got = []
    for d in m.drones:
        if d.alive:
            d.pos = m.geo.bases[1]
    m.adverts = [{"sid": 0, "pos": m.sites[0].pos, "strength": 9.0, "aid": 99, "until": 999, "obs": 0, "stopped": set(),
                  "base": 0}]
    txt = m.bee_text(m.drones[0], 60, got, set(), None)
    assert "watched no advertisements" in txt and not got
    for d in m.drones:
        d.pos = m.geo.bases[0]
    txt = m.bee_text(m.drones[0], 60, got, set(), None)
    assert "strength" in txt and got


def test_threshold_stimuli_and_sites_are_posted_per_district():
    m, res, rows = run_rows("complex", 32, "threshold2-v2", seed=2)
    assert set(m.stimuli_d) == set(range(4))
    for d in rows:
        st = re.search(r"Task stimuli posted by base (\w\d) for its district", d.prompt)
        assert st
        for nm in re.findall(r"Go to the site .*? of base (\w\d) that the base reports", d.prompt):
            assert nm == st.group(1)
        assert "least searched area" not in d.prompt


def test_roost_records_reach_every_drone_through_the_base_network():
    m, res, rows = run_rows("simple", 32, "roost-v1", seed=0)
    last = [d for d in rows if d.tick >= 20]
    assert last
    assert max(len(re.findall(r"^- drone \d+ \(tick", d.prompt, flags=re.M)) for d in last) == 31


def test_router_uses_the_roost_from_the_start_at_64_drones_and_makes_its_calls():
    _, a, ra = run_rows("simple", 64, "router-v2", seed=0)
    _, b, rb = run_rows("simple", 64, "roost-v1", seed=0)
    assert a["router"]["switches"][0][0] == 0 and a["router"]["central_share"] == 0
    assert [(d.agent, d.tick, d.system, d.prompt) for d in ra] == [(d.agent, d.tick, d.system, d.prompt) for d in rb]


def test_router_below_64_drones_is_the_coordinator_until_a_signal_fires():
    _, a, ra = run_rows("simple", 16, "router-v2", seed=0)
    _, b, rb = run_rows("simple", 16, "hierarchy", seed=0)
    k = len(ra) if not a["router"]["switches"] else min(i for i, d in enumerate(ra) if d.tick >= a["router"]["switches"][0][0])
    assert [(d.prompt, d.system) for d in ra[:k]] == [(d.prompt, d.system) for d in rb[:k]]


def test_base_network_reaches_every_drone_at_one_district():
    m = RS.make("complex", 8, "hierarchy", DecisionEngine(None, "x", policy=orders_policy()), 0)
    for t in range(60):
        m.step(t)
        assert all(m.connected[d.aid] == d.alive for d in m.drones)
    assert "you hear every drone" in m.coord_system()


def test_paths_on_the_large_map_equal_the_standard_dijkstra():
    m = RS.make("complex", 32, "solitary", DecisionEngine(None, "x", policy=random_policy), 0)
    C = RS.classes(4)
    for t in range(40):
        m.step(t)
    assert m.burn.any()
    for target in [(0, 0), (35, 35), m.sites[3].pos]:
        fast = m.path_dist(target, 40)
        m._bfs = {}
        slow = C.M.path_dist(m, target, 40)                       # the standard algorithm on the patched map
        assert all(p in fast and fast[p] == v for p, v in slow.items())
        assert sum(1 for x in range(-17, 53) for y in range(-17, 53) if (x, y) in fast) == len(slow)


def test_mechanism_log_counts_duplicates_and_idle_ticks():
    m, res, rows = run_rows("complex", 16, "hierarchy", seed=1)
    sp = res["span"]
    assert sp["alive_ticks"] > 0 and 0 < sp["idle_ticks"] < sp["alive_ticks"]
    for t, aid, call, kind, sid, already, need, here, target in sp["assign"]:
        assert kind in ("search", "site", "relay", "return") and (sid >= 0) == (kind == "site")
        assert already >= 0 and need >= 0 and 0 <= here < 2
        assert (target == -1) == (kind in ("relay", "return"))
        if kind == "site":
            assert target == m.geo.district_of(m.sites[sid].pos)
    for t, agent, ready, menu, sites, missing, chars in sp["calls"]:
        assert agent == -1 and 0 <= missing <= ready and menu == 32 + sites + 2 and chars > 0


# ----------------------------------------------------------------------------- NatureEnv: 28 cavities
@pytest.mark.parametrize("seed", range(6))
def test_28_cavities_have_one_clear_best_and_distinct_names(seed):
    _, cfg = NS.mission_cfg("nest-k28", 30)
    sites = NS.make_sites_k(cfg, seed)
    assert len(sites) == 28 and sorted({s.sector for s in sites}) == list(range(8))
    per = [sum(1 for s in sites if s.sector == k) for k in range(8)]
    assert min(per) == 3 and max(per) == 4
    assert len({s.where for s in sites}) == 28
    q = sorted((s.q for s in sites), reverse=True)
    best = max(sites, key=lambda s: s.q)
    assert q[0] - q[1] >= 0.08 - 1e-9 and q[0] >= 0.6 and best.sid != 27
    assert sites[27].attrs == NS.DECOY and best.distance != min(s.distance for s in sites)


def test_exploring_a_sector_finds_each_of_its_cavities():
    rows = []

    def pol(d, rng):
        out = nature_random(d, rng)
        rows.append(d)
        return out
    m = NS.make("nest-k28", "solitary", DecisionEngine(None, "x", policy=pol, base_seed=0), 0, 100)
    m.run()
    found = {sid for s in m.scouts for sid in s.memory}
    assert len(found) >= 20
    assert any("about" in d.prompt and "Explore" in d.prompt for d in rows)


@pytest.mark.parametrize("design", NS.DESIGNS)
def test_every_design_runs_with_28_cavities_and_patches_for_100(design):
    rows = []

    def pol(d, rng):
        out = nature_random(d, rng)
        for lab in ("SCOUT", "AGENT"):
            for i in re.findall(rf"^{lab} (\d+): <option number>", d.prompt, flags=re.M):
                out[f"{lab.lower()}{i}"] = rng.randint(1, d.n_options)
        if "FOCUS:" in d.prompt:
            out["focus"] = rng.randint(1, d.n_options)
        rows.append(d)
        return out
    r = NS.make("nest-k28", design, DecisionEngine(None, "x", policy=pol, base_seed=1), 1, 30).run()
    assert 0 <= r["score"] <= 1
    f = NS.make("forage-wide", design, DecisionEngine(None, "x", policy=pol, base_seed=1), 1, 100)
    assert len(f.patches) == 88
    assert f.run()["score"] >= 0




class BudgetClient:
    """Fake client: records the reply budget of every call and answers with option 1 (no coordinator orders)."""

    def __init__(self):
        from natureswarm.llm import Stats
        self.stats, self.calls = Stats(), []

    def generate(self, model, user, system=None, **kw):
        from natureswarm.llm import LLMResponse
        self.calls.append((system or "", user, kw["max_output_tokens"]))
        return LLMResponse(text="DECISION: 1", model=model, prompt_tokens=10, output_tokens=3, finish_reason="STOP")


@pytest.mark.parametrize("design", ["hierarchy", "hierarchy2", "router-v2"])
@pytest.mark.parametrize("n", [8, 32])
def test_coordinator_budget_floor_amendment(design, n):
    for floor in (0, 2000):
        c = BudgetClient()
        RS.make("complex", n, design, DecisionEngine(c, "gemini-2.5-flash-lite", max_output_tokens=700), 0,
                coord_floor=floor).run()
        co = [(u, b) for s, u, b in c.calls if s.startswith(("You coordinate", "You are the top coordinator"))]
        assert co
        for u, b in co:
            k = len(re.findall(r"^DRONE \d+: <option number>", u, flags=re.M))
            if floor:
                assert b >= floor + 40 * k
            else:
                assert b == max(700, 600, 40 * k) or (k == 0 and b == 700)
        assert all(b == 700 for s, u, b in c.calls if s.startswith("You are drone"))
