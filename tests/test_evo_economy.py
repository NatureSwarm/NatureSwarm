"""Tests of the colony economy (natureenv/economy.py) and its search methods (natureenv/evo_economy.py)."""
import random

import numpy as np
import pytest

from natureswarm.natureenv import economy as EC  # noqa: E402
from natureswarm.natureenv import evo_economy as EV  # noqa: E402
from natureswarm.natureenv.common import DecisionEngine  # noqa: E402


def _rand(d, rng):
    return {"decision": rng.randint(1, d.n_options)}


def _run(g, seed, cfg="economy-a", pol=_rand):
    return EC.Economy(EC.CONFIGS[cfg], g, DecisionEngine(None, "x", policy=pol, base_seed=seed), seed).run()


def test_canonical_and_starts():
    for g in EC.STARTS.values():
        c = EC.canonical(g)
        assert sum(x["share"] for x in c["castes"]) == 8 and EC.canonical(c) == c
    rng = random.Random(0)
    for _ in range(200):
        g = EC.random_genome(rng)
        assert EC.canonical(g) == g and 0.05 <= g["quota"] <= 1


def test_episode_runs_and_is_deterministic():
    a, b = _run(EC.STARTS["honeybee"], 3), _run(EC.STARTS["honeybee"], 3)
    assert a["short"] == b["short"] and a["long"] == b["long"]
    assert 0 <= a["short"] <= 1 and 0 <= a["long"] <= 1 and len(a["log"]) == 80


def test_horizon_reversal_with_rule_based_agents():
    """Greedy rules win spring and lose the year (random agents, 6 worlds)."""
    g = [(_run(EC.STARTS["greedy"], s), _run(EC.STARTS["honeybee"], s)) for s in range(6)]
    assert np.mean([x["short"] for x, _ in g]) > np.mean([y["short"] for _, y in g])
    assert np.mean([x["long"] for x, _ in g]) < np.mean([y["long"] for _, y in g]) - 0.1
    assert np.mean([x["patches_dead"] for x, _ in g]) > np.mean([y["patches_dead"] for _, y in g])


def test_roles_and_options():
    m = EC.Economy(EC.CONFIGS["economy-a"], EC.STARTS["honeybee"], DecisionEngine(None, "x", policy=_rand), 1)
    kinds = {s.role: [o[0][0] for o in m.options(s, 0)] for s in m.squads}
    assert "scout" in kinds["scout"] and "nurse" in kinds["nurse"] and "store" in kinds["storer"]
    assert "Your caste's instruction" in m.system(m.squads[0])


@pytest.mark.parametrize("method", ["A", "D", "DBIO", "GATED"])
def test_methods_budget(method):
    for hz in ("short", "long"):
        ctx = EV.SynthCtx("fp4", method, "economy-a", hz, 0)
        h = EV.run_method(method, ctx, EV.new_history(method, "economy-a", hz, 0, "fp4"))
        assert h["used"] == EV.BUDGET and h["winner"] is not None
        if method in ("DBIO", "GATED"):
            assert {e["origin"]["op"] for e in h["evals"]} & {"point", "recombine"}


def test_parse_and_gate():
    txt = 'x {"genomes": [{"castes": [{"role": "nurse", "share": 9}], "quota": 2, "predicted": 0.7, "confidence": 1.4}]}'
    (g, p, c), = EV.parse(txt)
    assert g["quota"] == 1.0 and p == 0.7 and c == 1.0
    cfg = EV.CONFIGS["GATED"]
    assert EV.gate_share(cfg, 0.1, 0.0) > EV.gate_share(cfg, 0.9, 1.0)


def test_fingerprints_stable():
    for m in ("A", "D", "DBIO", "GATED"):
        assert EV.fingerprint(m, lines=(0,)) == EV.fingerprint(m, lines=(0,))


