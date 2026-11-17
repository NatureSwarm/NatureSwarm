"""Multilevel selection experiments: alarm-call mission, sharing landscape and selection regimes (rule-based agents,
no LLM calls)."""
import random
from collections import Counter

from natureswarm.natureenv.alarm import ALARM_ASK, ALARM_TRAITS, AlarmConfig, AlarmMission
from natureswarm.natureenv.common import ORGS, DecisionEngine
from natureswarm.natureenv import evolve_multilevel as M


def test_alarm_prompt_and_calls():
    seen = []

    def pol(d, rng):
        out = M.rule_policy(d, rng)
        seen.append((d.fields, d.system, d.prompt, out.get("alarm")))
        return out

    r = M.run_alarm([3] * 8, 2001, "rules", None, pol, "H1")
    asked = [s for s in seen if "ALARM" in s[0]]
    assert asked, "no bird spotted a hawk"
    f, system, prompt, alarm = asked[0]
    assert ALARM_TRAITS[3] in system and "alarm call" in system
    assert prompt.index(ALARM_ASK) < prompt.rindex("DECISION: <option number>")
    assert "You spot a hawk" in prompt
    assert all(a == 1.0 for *_, a in asked)                 # temperament 3 always calls under the rules
    assert sum(r["acts"]) == sum(r["spots"]) == len(asked)
    assert all(v in (0, 1) for v in r["ind_fit"]) and r["col_fit"] == sum(r["ind_fit"])
    assert not any("ALARM" in s[0] for s in seen if "You spot a hawk" not in s[2])


def test_alarm_silent_flock_never_calls():
    r = M.run_alarm([0] * 8, 2001, "rules", None, M.rule_policy, "H1")
    assert sum(r["acts"]) == 0 and sum(r["spots"]) > 0
    assert all(st != "caller" for _, _, st in r["kills"])


def test_alarm_hawks_on_route():
    eng = DecisionEngine(None, "rules", policy=M.rule_policy)
    m = AlarmMission(AlarmConfig("alarm"), ORGS["flock"], eng, 5, traits=[ALARM_TRAITS[0]] * 8)
    assert len(m.hawks) == 3 and m.predators == []
    for (x, y), r in m.hawks:
        assert r == 12.0 and 20 < (x * x + y * y) ** 0.5 < 70


def test_share_landscape():
    cfg = M.LANDSCAPES["L1"]
    ps = M.share_patches(cfg, 3)
    assert len(ps) == 4 and ps[0].q == 1.0 and ps[0].volume == 400 and ps[0].find == 0.25
    assert all(p.q == 0.15 and p.volume == 4 for p in ps[1:])
    assert len(M.share_patches(M.LANDSCAPES["L2"], 3)) == 1
    r = M.run_share([0, 1, 2, 3, 3, 0], 7, "rules", None, M.rule_policy, "L1")
    assert len(r["ind_fit"]) == 6 and abs(sum(r["ind_fit"]) - r["col_fit"]) < 1e-3
    assert r["acts"][0] == 0 and r["acts"][5] == 0          # temperament 0 never advertises


def test_selection_regimes():
    rng = random.Random(0)
    res = [{"traits": [ci % 4] * 6, "col_fit": float(ci + 1), "ind_fit": [1.0] * 6} for ci in range(16)]
    g = M.next_generation(res, "group", random.Random(1), 0.0, 4, 0.0)
    assert all(len(set(c)) == 1 for c in g)                 # no migration, no mutation: colonies stay pure copies
    pop = [[rng.randrange(4) for _ in range(6)] for _ in range(16)]
    mig = M.migrate(pop, random.Random(2), 0.5)
    assert Counter(t for c in mig for t in c) == Counter(t for c in pop for t in c)
    ind = M.next_generation(res, "individual", random.Random(3), 0.1, 4, 0.0)
    assert len(ind) == 16 and all(len(c) == 6 for c in ind)
    dead = [{"traits": [0, 0, 3, 3], "col_fit": 2, "ind_fit": [1, 1, 0, 0]}] * 4
    ind = M.next_generation(dead, "individual", random.Random(4), 0.0, 4, 0.0)
    assert all(t == 0 for c in ind for t in c)              # only survivors reproduce under individual selection
