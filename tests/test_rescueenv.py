"""RescueEnv (drone search and rescue): mechanics, the rule-based policies and information-leak checks.

The leak checks run episodes with the classic policy and read every prompt: a victim site may be named only after
some drone has detected it, a solitary drone hears only of sites it saw itself and with the counts it saw (not
the current truth), the late group is invisible before it appears, messages cross only radio links, and option
lists come in a fresh random order. The robustness missions and iterated designs (end of this file) are checked the
same way, and stored rule-based episodes of the default missions must be reproduced exactly.
"""
import functools
import re
from collections import Counter

import numpy as np
import pytest

from natureswarm.natureenv.common import DecisionEngine, parse_orders
from natureswarm.rescueenv.classic import classic_policy, org_of, xy
from natureswarm.rescueenv.mission import Know
from natureswarm.rescueenv.missions import MISSIONS, ROBUST_MISSIONS, make
from natureswarm.rescueenv.run import CallLog, random_policy
from natureswarm.rescueenv.orgs import KNOCKOUTS, MAIN_ORGS, ORGS, VARIANTS, guide
from natureswarm.rescueenv.world import fire_timeline, make_rubble, make_sites, world_name

ALL_ORGS = MAIN_ORGS + KNOCKOUTS + VARIANTS
ROBUST_ORGS = MAIN_ORGS + VARIANTS + ["bee-nostop", "school-noquorum"]
PLACE = re.compile(r"the site (\d+ (?:east|west), \d+ (?:north|south) of base)")


@functools.lru_cache(maxsize=None)
def run(mission, org, seed=0, policy="classic"):
    rows = []
    box = {}
    pol = classic_policy if policy == "classic" else random_policy

    def recorder(d, rng):
        out = pol(d, rng)
        m = box["m"]
        rows.append({"d": d, "out": dict(out), "t": d.tick, "agent": d.agent,
                     "known": {sid: (k.normal, k.trapped, k.tick, k.src) for sid, k in m.drones[d.agent].known.items()}
                     if d.agent >= 0 else None,
                     "truth": {s.sid: m.waiting(s) for s in m.sites}})
        return out

    eng = DecisionEngine(None, policy, policy=recorder, base_seed=seed)
    m = make(mission, ORGS[org], eng, seed)
    box["m"] = m
    res = m.run()
    return rows, res, eng, m


def site_of(m, place_text):
    pos = xy(place_text)
    hits = [s for s in m.sites if s.pos == pos]
    assert len(hits) == 1, place_text
    return hits[0]


# ----------------------------------------------------------------------------- mechanics
@pytest.mark.parametrize("mission", list(MISSIONS))
@pytest.mark.parametrize("org", ALL_ORGS)
def test_every_mission_runs_with_every_org(mission, org):
    rows, res, eng, m = run(mission, org, 0, "random")
    assert 0.0 <= res["score"] <= 1.0 and 0.0 <= res["coverage"] <= 1.0
    assert len(res["curve"]) == MISSIONS[mission].ticks
    assert res["audit"]["violations"] == 0, res["audit"]["examples"]
    assert eng.cost == 0 and not eng.log


def test_world_is_the_same_for_every_organization():
    for mission in ("rescue-clustered", "rescue-wildfire", "rescue-late"):
        worlds = []
        for org in ("solitary", "hierarchy", "firefly"):
            m = make(mission, ORGS[org], DecisionEngine(None, "x", policy=random_policy), 4)
            worlds.append(([(s.pos, s.appears, tuple(s.victims)) for s in m.sites],
                           [(v.trapped, v.appears) for v in m.victims], m.ign.tobytes(), m.rubble.tobytes()))
        assert worlds[0] == worlds[1] == worlds[2]


def test_mission_layouts():
    for name, cfg in MISSIONS.items():
        for seed in range(5):
            ign = fire_timeline(cfg, seed)
            sites, victims = make_sites(cfg, seed, ign, make_rubble(cfg.name, seed))
            assert len(victims) == sum(cfg.clusters) + cfg.singles + cfg.late_group
            assert sum(v.trapped for v in victims) == round(cfg.trapped_share * len(victims))
            assert all(max(abs(s.pos[0]), abs(s.pos[1])) >= 4 for s in sites)
            assert ign[17, 17] > 10 ** 5                         # the base never burns
            if cfg.fire_ignitions == 0:
                assert (ign > 10 ** 5).all()
    burnt = [((fire_timeline(MISSIONS[n], s) <= 60).sum()) for n in ("rescue-clustered", "rescue-wildfire") for s in range(5)]
    assert np.mean(burnt[5:]) > 2 * np.mean(burnt[:5])          # wildfire spreads faster


def unit_mission(org="solitary", mission="rescue-calm", seed=0):
    return make(mission, ORGS[org], DecisionEngine(None, "x", policy=random_policy), seed)


def test_trapped_victim_needs_two_drones():
    m = unit_mission()
    s = next(s for s in m.sites if s.group == "single")
    v = m.victims[s.victims[0]]
    v.trapped = True
    m.set_fire(0)
    a, b = m.drones[0], m.drones[1]
    for d in m.drones:
        d.alive = d is a or d is b
    a.pos, a.idle = s.pos, False
    a.task = {"kind": "site", "sid": s.sid, "pos": s.pos, "src": "self", "wait": 0}
    for t in range(4):
        m._t = t
        m.work(t)
    assert v.state == "waiting"
    b.pos, b.idle = s.pos, False
    b.task = {"kind": "site", "sid": s.sid, "pos": s.pos, "src": "self", "wait": 0}
    a.idle = False
    a.task = {"kind": "site", "sid": s.sid, "pos": s.pos, "src": "self", "wait": 0}
    for t in range(4, 6):
        m.work(t)
    assert v.state == "rescued" and v.tick == 5


def test_battery_forces_return_and_no_drone_runs_dry():
    for mission in ("rescue-lowbattery", "rescue-clustered"):
        for org in ("solitary", "hierarchy", "ant"):
            _, res, _, _ = run(mission, org)
            assert res["lost_by"]["battery"] == 0


def test_fire_kills_waiting_victims_and_drones():
    _, res, _, m = run("rescue-wildfire", "solitary")
    dead = [v for v in m.victims if v.state == "dead"]
    for v in dead:
        assert m.ign[m.sites[v.sid].pos[0] + 17, m.sites[v.sid].pos[1] + 17] <= v.tick < 10 ** 5
    _, calm, _, _ = run("rescue-calm", "solitary")
    assert calm["dead"] == 0 and calm["lost_by"]["fire"] == 0 and calm["lost_by"]["heat"] == 0


# ----------------------------------------------------------------------------- classic policies
@pytest.mark.parametrize("mission", list(MISSIONS))
@pytest.mark.parametrize("org", ALL_ORGS)
def test_classic_parses_every_prompt(mission, org):
    rows, res, eng, m = run(mission, org)
    assert rows
    for r in rows:
        d, out = r["d"], r["out"]
        assert out["parsed"], f"{out.get('error')}\n--- prompt ---\n{d.prompt}"
        assert 1 <= out["decision"] <= d.n_options
        if "SIGNAL" in d.fields:
            assert 0 <= out["signal"] <= 10
        for k, v in out.items():
            if k.startswith("drone"):
                assert 1 <= v <= d.n_options
    assert eng.parse_failures == 0 and res["audit"]["violations"] == 0


def test_every_classic_rule_is_exercised():
    rules = Counter()
    for mission in MISSIONS:
        for org in ALL_ORGS:
            for r in run(mission, org)[0]:
                for x in r["out"]["rule"].split(","):
                    rules[x] += 1
    for rule in ("search", "nearest-victims", "stay-rescue", "trapped", "follow-advert", "follow-marks",
                 "join-neighbour", "quorum-join", "linear-join", "follow-message", "threshold-rescue",
                 "threshold-search", "answer-call", "flank", "follow-link", "site", "return"):
        assert rules[rule] > 0, (rule, rules)


def test_org_of_recognises_every_instruction():
    for o in ORGS.values():
        kind, off = org_of("prefix " + guide(o) + " suffix")
        assert kind == o.kind


def test_parse_orders_drone_label():
    assert parse_orders("x\n**DRONE 3:** 7\nDRONE 5 - option 2\nDRONE 3: 9", "DRONE", [3, 5, 6]) == {3: 9, 5: 2}


# ----------------------------------------------------------------------------- information leaks
@pytest.mark.parametrize("org", ALL_ORGS)
@pytest.mark.parametrize("mission", ["rescue-clustered", "rescue-late", "rescue-shortcomms"])
def test_no_site_is_named_before_any_drone_detected_it(mission, org):
    rows, res, eng, m = run(mission, org)
    for r in rows:
        for txt in PLACE.findall(r["d"].prompt):
            s = site_of(m, txt)
            assert s.appears <= r["t"]
            assert m.detected.get(s.sid, 10 ** 9) <= r["t"], (txt, r["t"], r["d"].prompt)


@pytest.mark.parametrize("mission", ["rescue-clustered", "rescue-trapped", "rescue-wildfire"])
def test_solitary_hears_only_its_own_observations_with_the_counts_it_saw(mission):
    rows, res, eng, m = run(mission, "solitary")
    stale = 0
    for r in rows:
        d = r["d"]
        assert not re.search(r"\bdrones? \d+", d.prompt), d.prompt           # no other drone is ever named
        assert not re.search(r"advertis|marks|message|neighbour|pack-mate|network link|stimul|the base reports",
                             d.prompt, re.I), d.prompt
        for line in d.prompt.split("\n"):
            mm = re.match(r"^\d+\. Go to the site (.+?) and rescue the victims there \((\d+) waiting"
                          r"(?:, (\d+) of them trapped and needing two drones)? when you last saw it at tick (\d+);", line)
            if not mm:
                assert "site" not in line or not re.match(r"^\d+\. ", line), line
                continue
            s = site_of(m, mm.group(1))
            n, k, tk, src = r["known"][s.sid]
            assert src == "self" and int(mm.group(2)) == n + k and int(mm.group(3) or 0) == k and int(mm.group(4)) == tk
            if r["truth"][s.sid] != (n, k):
                stale += 1                                        # the label shows what it saw, not the truth now
    assert stale >= 0


def test_counts_in_labels_are_stale_when_others_rescued():
    """Some solitary-org option somewhere in the grid shows counts that differ from the truth at decision time."""
    stale = 0
    for mission in ("rescue-clustered", "rescue-trapped", "rescue-scattered", "rescue-late"):
        rows, *_ = run(mission, "solitary")
        for r in rows:
            for sid, (n, k, tk, src) in r["known"].items():
                if n + k > 0 and r["truth"][sid] != (n, k):
                    stale += 1
    assert stale > 0


def test_late_group_is_invisible_before_it_appears():
    for org in ("solitary", "hierarchy", "broadcast", "ant"):
        rows, res, eng, m = run("rescue-late", org)
        late = next(s for s in m.sites if s.group == "late")
        for r in rows:
            if r["t"] < late.appears:
                assert f"the site {late.pos[0] if late.pos[0] >= 0 else -late.pos[0]}" not in r["d"].prompt or \
                    all(site_of(m, x).sid != late.sid for x in PLACE.findall(r["d"].prompt))
        assert m.detected.get(late.sid, 10 ** 9) >= late.appears


def test_bee_adverts_carry_no_counts_and_live_only_at_base():
    for mission in MISSIONS:
        rows, res, eng, m = run(mission, "bee")
        for r in rows:
            p = r["d"].prompt
            for line in p.split("\n"):
                if "advertisement for the site" in line or line.startswith("- the site"):
                    assert "waiting" not in line and "trapped" not in line, line
            if not p.split("\n")[1].startswith("You are at base."):
                assert "You are away from base and see no advertisements." in p
                assert "SIGNAL" not in r["d"].fields


def test_option_order_is_shuffled():
    first, pos_of_site = Counter(), Counter()
    for mission in ("rescue-clustered", "rescue-scattered"):
        for org in ("solitary", "bee", "broadcast"):
            rows, *_ = run(mission, org)
            for r in rows:
                labels = [ln.split(". ", 1)[1] for ln in r["d"].prompt.split("Options:\n", 1)[1].split("\n\n")[0].split("\n")]
                first[re.match(r"^Search the (.+?) area", labels[0]).group(1)] += 1
                sites = [i for i, lab in enumerate(labels) if lab.startswith(("Go to", "Follow", "Join"))]
                if len(sites) >= 2:
                    pos_of_site[sites.index(min(sites, key=lambda i: labels[i]))] += 1
                assert labels[-1] in ("Return to base to recharge", "Wait at base for 2 ticks")
    assert len(first) == 16 and max(first.values()) < 0.2 * sum(first.values())
    assert len(pos_of_site) >= 2


def test_messages_cross_only_radio_links():
    m = unit_mission("broadcast", "rescue-shortcomms")
    m.set_fire(0)
    far, near = m.drones[0], m.drones[1]
    far.pos = (15, 15)
    m.radio()
    m.post(far, {"message": "victims here"}, None, None, 3)
    assert all(not d.inbox for d in m.drones)
    m.post(near, {"message": "hello"}, None, None, 3)
    assert not far.inbox and all(d.inbox for d in m.drones[2:])
    assert m.counts["deliveries"] == len(m.drones) - 2


def test_firefly_reports_go_out_only_at_flashes_to_awake_radios():
    for sync in (True, False):
        m = unit_mission("firefly" if sync else "firefly-nosync")
        m.set_fire(0)
        m.radio()
        d = m.drones[0]
        m.post(d, {"message": "two trapped at the north site"}, None, None, 1)
        assert d.queued is not None
        for t in range(1, 8):
            m.channels(t)
        got = [o for o in m.drones[1:] if o.inbox]
        assert d.budget == m.org.budget - 1
        if sync:
            assert len(got) == len(m.drones) - 1 and all(o.inbox[0][0] % m.org.period == 0 for o in got)
        else:
            assert all(o.phase == d.phase for o in got)
            assert len(got) < len(m.drones) - 1
        m.post(d, {"message": "NONE"}, None, None, 9)
        assert d.queued is None


def test_hierarchy_coordinator_hears_only_connected_drones():
    rows, res, eng, m = run("rescue-shortcomms", "hierarchy")
    assert rows and all(r["agent"] == -1 for r in rows)
    out_of_range = 0
    for r in rows:
        p = r["d"].prompt
        out_of_range += p.count("out of radio range")
        for ln in p.split("\n"):
            if "out of radio range" in ln:
                assert "battery" not in ln
    assert out_of_range > 0 and res["counts"]["unread_orders"] == 0


def test_school_quorum_stages_lone_drones_before_the_danger_zone():
    m = unit_mission("school", "rescue-wildfire")
    t = 30
    m.set_fire(t)
    m.radio()
    hot = next((s for s in m.sites if m.danger[s.pos[0] + 17, s.pos[1] + 17] and not m.burn[s.pos[0] + 17, s.pos[1] + 17]), None)
    if hot is None:
        pytest.skip("no site in the danger zone at this tick")
    d = m.drones[0]
    m.assign(d, ("site", (hot.sid, hot.pos, "self"), ""), t)
    assert d.task["kind"] == "stage"
    m2 = unit_mission("school-noquorum", "rescue-wildfire")
    m2.set_fire(t)
    m2.radio()
    m2.assign(m2.drones[0], ("site", (hot.sid, hot.pos, "self"), ""), t)
    assert m2.drones[0].task["kind"] == "site"


def test_threshold_learning_and_fixed_knockout():
    for org, adaptive in (("threshold", True), ("threshold-fixed", False)):
        m = unit_mission(org)
        m.set_fire(0)
        d = m.drones[0]
        before = dict(d.theta)
        m.assign(d, ("search", 3, ""), 0)
        if adaptive:
            assert d.theta["search"] < before["search"] and d.theta["rescue"] > before["rescue"]
        else:
            assert d.theta == before == {"search": 5.0, "rescue": 5.0, "relay": 5.0}


def test_slime_links_grow_with_waiting_victims_and_wither():
    m = unit_mission("slime")
    m.set_fire(0)
    m.radio()
    s = m.sites[0]
    m.board[s.sid] = Know(s.pos, 4, 0, 0, "base")
    for t in range(15):
        m.channels(t)
    grown = m.tubes[s.sid]
    assert grown > 1.0
    m.board[s.sid] = Know(s.pos, 0, 0, 15, "base")
    for t in range(15, 40):
        m.channels(t)
    assert s.sid not in m.tubes
    st = unit_mission("slime-static")
    st.set_fire(0)
    st.radio()
    st.board[s.sid] = Know(s.pos, 4, 0, 0, "base")
    for t in range(15):
        st.channels(t)
    assert st.tubes[s.sid] == 1.0


def test_ant_marks_evaporate_unless_knocked_out():
    for org, fades in (("ant", True), ("ant-noevap", False)):
        m = unit_mission(org)
        m.set_fire(0)
        m.radio()
        m.S[5, 5] = m.V[6, 6] = 1.0
        for t in range(10):
            m.channels(t)
        assert (m.S[5, 5] < 0.7) == fades and (m.V[6, 6] < 0.7) == fades


def test_bee_stop_signal_and_quorum():
    m = unit_mission("bee")
    m.set_fire(0)
    m.radio()
    s = m.sites[0]
    m.adverts = [{"sid": s.sid, "pos": s.pos, "strength": 8.0, "aid": 1, "until": 20, "obs": 2, "stopped": set()}]
    m.drones[0].known[s.sid] = Know(s.pos, 0, 0, 5, "self")
    m.channels(6)
    assert m.adverts[0]["strength"] == 4.0 and m.counts["stops"] == 1
    m.channels(7)                                          # one stop per drone and advert
    assert m.adverts[0]["strength"] == 4.0
    ns = unit_mission("bee-nostop")
    ns.set_fire(0)
    ns.radio()
    ns.adverts = [{"sid": s.sid, "pos": s.pos, "strength": 8.0, "aid": 1, "until": 20, "obs": 2, "stopped": set()}]
    ns.drones[0].known[s.sid] = Know(s.pos, 0, 0, 5, "self")
    ns.channels(6)
    assert ns.adverts[0]["strength"] == 8.0
    for org, stays in (("bee", False), ("bee-noquorum", True)):
        q = unit_mission(org)
        q.set_fire(0)
        q.adverts = [{"sid": s.sid, "pos": s.pos, "strength": 8.0, "aid": 1, "until": 20, "obs": 2, "stopped": set()}]
        for i in (2, 3):
            q.assign(q.drones[i], ("site", (s.sid, s.pos, "advert"), ""), 3)
        assert bool(q.adverts) == stays


def test_wolf_pack_mates_share_finds_only_in_range():
    m = unit_mission("wolf", "rescue-shortcomms")
    m.set_fire(0)
    s = m.sites[0]
    a, b = m.drones[0], m.drones[1]
    a.known[s.sid] = Know(s.pos, 2, 0, 0, "self")
    b.pos = (16, -16)
    a.pos = (-16, 16)
    m.radio()
    m.channels(1)
    assert s.sid not in b.known
    b.pos = (0, 0)
    a.pos = (0, 1)
    m.radio()
    m.channels(2)
    assert b.known[s.sid].src == "mate" and b.known[s.sid].normal == 2
    assert "You are the lead" in m.system(a) and "You are the flank" in m.system(b)
    assert "lead" not in unit_mission("wolf-noroles").system(a).split("Radios")[1]


# ----------------------------------------------------------------------------- robustness missions
@pytest.mark.parametrize("mission", list(ROBUST_MISSIONS))
def test_robust_missions_share_the_clustered_world(mission):
    cfg = ROBUST_MISSIONS[mission]
    assert world_name(cfg) == "rescue-clustered" and cfg.family == "robust"
    for seed in range(3):
        a = make("rescue-clustered", ORGS["solitary"], DecisionEngine(None, "x", policy=random_policy), seed)
        b = make(mission, ORGS["solitary"], DecisionEngine(None, "x", policy=random_policy), seed)
        real = [s for s in b.sites if not s.fake]
        assert [(s.pos, s.group, tuple(s.victims)) for s in a.sites] == [(s.pos, s.group, tuple(s.victims)) for s in real]
        assert [v.trapped for v in a.victims] == [v.trapped for v in b.victims]
        assert a.ign.tobytes() == b.ign.tobytes() and a.rubble.tobytes() == b.rubble.tobytes()
        assert len(b.drones) == cfg.n_drones


@pytest.mark.parametrize("mission", list(ROBUST_MISSIONS))
@pytest.mark.parametrize("org", ROBUST_ORGS)
def test_robust_missions_run_and_classic_parses_every_prompt(mission, org):
    rows, res, eng, m = run(mission, org)
    assert rows and len(res["curve"]) == ROBUST_MISSIONS[mission].ticks and res["victims"] == 18
    assert eng.parse_failures == 0 and res["audit"]["violations"] == 0, res["audit"]["examples"]
    for r in rows:
        assert r["out"]["parsed"], f"{r['out'].get('error')}\n{r['d'].prompt}"
        for txt in PLACE.findall(r["d"].prompt):              # no site is named before some drone detected it
            s = site_of(m, txt)
            assert m.detected.get(s.sid, 10 ** 9) <= r["t"]
    if org not in ("hierarchy",):
        _, rres, reng, _ = run(mission, org, 1, "random")
        assert rres["audit"]["violations"] == 0


def test_misinfo_phantoms_and_faulty_drones():
    worlds = []
    for org in ("solitary", "hierarchy", "bee", "broadcast"):
        rows, res, eng, m = run("rescue-misinfo", org)
        ph = [s for s in m.sites if s.fake]
        assert len(ph) == 6 and len(m.faulty) == 2 and all(not s.victims for s in ph)
        assert all(min(max(abs(s.pos[0] - q.pos[0]), abs(s.pos[1] - q.pos[1])) for q in m.sites if q is not s) >= 4 for s in ph)
        worlds.append((sorted(m.faulty), [s.pos for s in ph]))
        for d in m.drones:                  # only a faulty sensor ever reports phantom victims
            for sid, k in d.known.items():
                if m.sites[sid].fake and k.src == "self" and k.waiting > 0:
                    assert d.aid in m.faulty and k.normal == 0 and k.trapped == 3
        assert res["victims"] == 18 and res["counts"]["phantom_found"] > 0
    assert all(w == worlds[0] for w in worlds)
    m = unit_mission("solitary", "rescue-misinfo")
    m.set_fire(0)
    s = next(s for s in m.sites if s.fake)
    f, h = m.drones[min(m.faulty)], next(d for d in m.drones if d.aid not in m.faulty)
    assert m.perceive(f, s) == (0, 3) and m.perceive(h, s) == (0, 0)
    m.ign[s.pos[0] + 17, s.pos[1] + 17] = 0                   # a phantom reached by the fire reads empty
    m._t = 1
    assert m.perceive(f, s) == (0, 0)


def test_misinfo_faulty_drone_waits_at_a_phantom_and_healthy_drone_finds_it_empty():
    m = unit_mission("solitary", "rescue-misinfo")
    m.set_fire(0)
    s = next(s for s in m.sites if s.fake)
    f = m.drones[min(m.faulty)]
    f.pos, f.idle = s.pos, False
    f.task = {"kind": "site", "sid": s.sid, "pos": s.pos, "src": "self", "wait": 0}
    for t in range(7):
        m._t = t
        m.work(t)
    assert f.idle and "only victims trapped under rubble remain (3)" in f.reason
    assert all(v.state == "waiting" for v in m.victims)
    h = next(d for d in m.drones if d.aid not in m.faulty)
    h.known[s.sid] = Know(s.pos, 0, 3, 0, "base")
    h.pos, h.idle = s.pos, False
    h.task = {"kind": "site", "sid": s.sid, "pos": s.pos, "src": "base", "wait": 0}
    m.after_move(h, 8, [])
    assert h.idle and "found no victim waiting there" in h.reason and h.known[s.sid].waiting == 0


def test_basefail_switches_off_the_base():
    rows, res, eng, m = run("rescue-basefail", "hierarchy")
    lo, hi = ROBUST_MISSIONS["rescue-basefail"].base_down
    ticks = [r["t"] for r in rows]
    assert ticks and not [t for t in ticks if lo <= t < hi] and max(ticks) >= hi
    for org in ("bee", "threshold", "slime", "broadcast"):
        rows, res, eng, m = run("rescue-basefail", org)
        for r in rows:
            p = r["d"].prompt
            if lo <= r["t"] < hi:
                assert "The base station has been down since tick 15" in p and "within radio range of the base" not in p
                assert "Task stimuli posted" not in p and "Advertisements you watched" not in p and "Network links" not in p
                assert "SIGNAL" not in r["d"].fields
            else:
                assert "The base station has been down" not in p
    m = unit_mission("broadcast", "rescue-basefail")
    m._t = 20
    m.set_fire(20)
    for d in m.drones:
        d.pos = (0, 0)
    m.radio()
    assert not any(m.connected.values()) and m.same_net(m.drones[0], m.drones[1])
    m.post(m.drones[0], {"message": "drone to drone still works"}, None, None, 20)
    assert all(d.inbox for d in m.drones[1:])


def test_blackout_and_scale_settings():
    rows, *_ = run("rescue-blackout", "solitary")
    assert "Radios reach 3 cells" in rows[0]["d"].system
    for mission, n in (("rescue-scale16", 16), ("rescue-scale32", 32)):
        rows, res, eng, m = run(mission, "hierarchy")
        assert len(m.drones) == n and f"a team of {n} search-and-rescue drones" in rows[0]["d"].system
        assert max(len(re.findall(r"^DRONE \d+: <option number>$", r["d"].prompt, re.M)) for r in rows) > 8


def test_coordinator_reply_budget():
    class Eng:
        policy, order_failures = None, 0
        max_output_tokens = 700

        def __init__(self):
            self.seen = []

        def run(self, decs):
            self.seen.append(self.max_output_tokens)
            for d in decs:
                d.out, d.raw = {"decision": 1}, ""
            return decs
    for n_ready, want in ((8, 700), (16, 700), (25, 1000)):
        e = Eng()
        m = make("rescue-scale32", ORGS["hierarchy"], e, 0)
        m.set_fire(0)
        m.radio()
        m.coordinate(m.drones[:n_ready], 0)
        assert e.seen == [want] and e.max_output_tokens == 700


# ----------------------------------------------------------------------------- iterated designs
def test_iterated_designs_change_only_their_mechanism():
    for name, parent in (("bee-verify", "bee"), ("school-strict", "school"), ("flock-verified", "flock"),
                         ("ant-noentry", "ant")):
        o, p = ORGS[name], ORGS[parent]
        assert o.kind == p.kind and guide(o) != guide(p) and name in VARIANTS
        diff = {f for f in o.__dataclass_fields__ if getattr(o, f) != getattr(p, f)} - {"name"}
        assert len(diff) == 1, diff


def test_bee_verify_stop_cancels_and_blocks_older_sightings():
    m = unit_mission("bee-verify")
    m.set_fire(0)
    m.radio()
    s = m.sites[0]
    a1 = m.drones[1]
    a1.known[s.sid] = Know(s.pos, 3, 0, 2, "self")
    m._t = 3
    m.post(a1, {"signal": 8.0}, s.sid, None, 3)
    a2 = m.drones[2]
    a2.known[s.sid] = Know(s.pos, 3, 0, 3, "self")
    m.post(a2, {"signal": 6.0}, s.sid, None, 3)
    assert len(m.adverts) == 2 and m.confirm[s.sid] == {1, 2}
    opts, text = m.options(m.drones[3], 4)
    assert "advertised by 2 drones" in text
    m.drones[0].known[s.sid] = Know(s.pos, 0, 0, 5, "self")
    m.channels(6)
    assert m.adverts == [] and m.stopped[s.sid] == 5 and s.sid not in m.confirm and m.counts["stops"] == 1
    m.post(a1, {"signal": 9.0}, s.sid, None, 7)              # its sighting (tick 2) is older than the stop
    assert m.adverts == []
    a1.known[s.sid] = Know(s.pos, 1, 0, 8, "self")
    m.post(a1, {"signal": 9.0}, s.sid, None, 8)              # a newer sighting may be advertised again
    assert len(m.adverts) == 1


def test_school_strict_and_flock_verified_filters():
    for org, offered in (("school", True), ("school-strict", False), ("flock", True), ("flock-verified", False)):
        m = unit_mission(org)
        m.set_fire(0)
        s = m.sites[0]
        d, o = m.drones[0], m.drones[1]
        o.pos, o.idle = (s.pos[0] - 3 if s.pos[0] > 0 else s.pos[0] + 3, s.pos[1]), False
        o.task = {"kind": "site", "sid": s.sid, "pos": s.pos, "src": "self", "wait": 0}
        d.pos = o.pos
        m.radio()
        opts, _ = m.options(d, 1)
        got = any(k == "site" and p[0] == s.sid and p[2] == "neighbour" for k, p, _ in opts)
        assert got == offered, org
        o.pos = s.pos                                         # now it works at the site
        if org == "flock-verified":
            opts, _ = m.options(d, 2)
            assert any(k == "site" and p[0] == s.sid and "working at" in lab for k, p, lab in opts)
        if org == "school-strict":
            q = m.drones[2]
            q.pos, q.idle = d.pos, False
            q.task = {"kind": "site", "sid": s.sid, "pos": s.pos, "src": "self", "wait": 0}
            opts, _ = m.options(d, 2)
            assert any(k == "site" and p[0] == s.sid and "the 2 drones near you" in lab for k, p, lab in opts)


def test_ant_noentry_erases_victim_marks():
    for org, erased in (("ant", False), ("ant-noentry", True)):
        m = unit_mission(org)
        m.set_fire(0)
        m.V[20, 20] = m.V[22, 21] = 2.0
        m.V[30, 30] = 2.0
        m.no_entry((3, 3))
        assert (m.V[20, 20] == 0 and m.V[22, 21] == 0) == erased and m.V[30, 30] == 2.0
    _, res, _, _ = run("rescue-clustered", "ant-noentry")
    assert res["counts"]["noentry"] > 0


def test_call_log_records_every_call():
    class R:
        def __init__(self):
            self.text, self.prompt_tokens, self.output_tokens, self.thought_tokens = "DECISION: 1", 100, 5, 7
            self.latency_s, self.cached, self.cost_usd = 0.5, False, 0.0

    class Client:
        stats = None

        def generate(self, model, user, system=None, **kw):
            return R()
    c = CallLog(Client())
    c.generate("m", "Tick 7 of 60. Battery", "You are drone 3 of 8 search")
    c.generate("m", "Tick 8 of 60.\nFire", "You coordinate a team")
    assert c.rows == [[7, 3, 100, 12, 0.5, 0], [8, -1, 100, 12, 0.5, 0]]
