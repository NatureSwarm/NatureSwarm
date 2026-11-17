"""The span-of-control law (natureswarm/law.py) against the numbers of the paper's results ledger."""
import math

import numpy as np
import pytest

from natureswarm import law

PTS, ROLE = law.paper_points(roles=True)
# D_8, beta and N* fitted on 8 to 32 drones, as printed in the ledger (the shipped points are rounded to 3 decimals)
LEDGER = {
    "Gemini 2.5 Flash-Lite": (-0.027, 0.086, "8 or fewer"),
    "Gemini 3.1 Flash-Lite": (0.014, 0.059, 9.5),
    "gpt-oss 20B": (-0.127, 0.070, "8 or fewer"),
    "Gemini 4 Argon": (0.083, 0.008, "beyond 128"),
    "Gemini 3.6 Flash": (0.077, 0.017, 183.0),
    "Gemini 2.5 Flash": (0.054, 0.034, 24.3),
    "Llama 4 Maverick": (0.023, 0.055, 10.6),
}


def test_the_shipped_points_are_the_seven_models():
    assert set(PTS) == set(LEDGER) and len(PTS) == 7
    assert sorted(PTS["Gemini 4 Argon"]) == [8, 32, 64, 128]
    assert all(sorted(v) == [8, 16, 32, 64, 128] for m, v in PTS.items() if m != "Gemini 4 Argon")
    assert [m for m, r in ROLE.items() if r == "stored"] == list(law.STORED)


@pytest.mark.parametrize("model", list(LEDGER))
def test_fit_on_small_teams_reproduces_the_ledger(model):
    ns = sorted(PTS[model])
    f = law.fit(ns, [PTS[model][n] for n in ns])
    D8, beta, nstar = LEDGER[model]
    assert f.D8 == pytest.approx(D8, abs=0.0015) and f.beta == pytest.approx(beta, abs=0.0015)
    if nstar == "8 or fewer":
        assert f.n_star_kind == "below" and f.n_star == 8.0
    elif nstar == "beyond 128":
        assert f.n_star > 128
    else:
        assert f.n_star == pytest.approx(nstar, rel=0.03)


def test_registered_constants_follow_from_the_points():
    assert law.tau_of(PTS, law.STORED) == pytest.approx(law.TAU_FOUR_STORED, abs=0.001)
    held = [m for m in law.STORED if m != "gpt-oss 20B"]
    assert law.tau_of(PTS, held) == pytest.approx(law.TAU_SHARP, abs=0.0005)


def test_backtest_has_the_two_misses_of_the_model_whose_decline_accelerates():
    rows = {r["model"]: r for r in law.backtest()}
    out = [(m, t["n"]) for m, r in rows.items() for t in r["tests"] if not t["inside"]]
    assert out == [("gpt-oss 20B", 64), ("gpt-oss 20B", 128)]
    assert sum(len(r["tests"]) for r in rows.values()) == 14
    assert rows["Gemini 2.5 Flash"]["n_star_observed"] == "24.8" and rows["Gemini 4 Argon"]["n_star"] == "beyond 128"
    assert rows["Llama 4 Maverick"]["tests"][1]["predicted"] == pytest.approx(-0.197, abs=0.002)


def test_law_algebra():
    f = law.fit([8, 16, 32], [0.10, 0.05, 0.00])
    assert f.D8 == pytest.approx(0.10) and f.beta == pytest.approx(0.05)
    assert f.n_star == pytest.approx(32.0) and f.predict(128) == pytest.approx(-0.10)
    assert law.law_nstar(0.1, -0.01) == (math.inf, "never") and law.law_nstar(-0.1, 0.05) == (8.0, "below")
    assert math.isnan(law.law_fit([8], [0.1])[0])
    lo, hi = f.interval(128, tau=0.05)
    assert lo == pytest.approx(-0.10 - law.Z95 * 0.05 * 2) and hi == pytest.approx(-0.10 + law.Z95 * 0.05 * 2)
    assert f.interval(32, tau=0.05) == pytest.approx([0.0, 0.0])            # no slope uncertainty at 32 drones


def test_observed_breakpoint_is_interpolated_on_log2_n():
    x, kind = law.crossing([8, 16, 32, 64], [0.2, 0.1, -0.1, -0.2])
    assert kind == "in" and x == pytest.approx(4.5) and 2 ** x == pytest.approx(22.63, abs=0.01)
    assert law.crossing([8, 16], [0.2, 0.1]) == (math.inf, "beyond")
    assert law.crossing([8, 16], [-0.2, -0.1]) == (3.0, "below")
    assert law.describe_nstar(8.0, "below") == "8 or fewer" and law.describe_nstar(500.0, "in", 128) == "beyond 128"


def test_d_by_size_and_the_bootstrap_use_world_instances():
    cur = {}
    for w, shift in (("simple", 0.0), ("complex", 0.1)):
        for n, d in ((8, 0.10), (16, 0.05), (32, 0.00), (64, -0.05)):
            for s in (0, 1, 2):
                cur[(w, n, s)] = (0.5 + d + shift + 0.01 * s, 0.5)
    ns, D = law.d_by_size(cur)
    assert ns == [8, 16, 32, 64] and D == pytest.approx([0.16, 0.11, 0.06, 0.01])
    del cur[("complex", 64, 2)]                                     # an incomplete size is left out
    assert law.d_by_size(cur)[0] == [8, 16, 32]
    fits = law.boot_fits(cur, B=200, seed=1)
    assert fits.shape == (200, 2) and np.allclose(fits[:, 1], 0.05)   # every resample has the same slope here
    p = law.predictive(0.16, 0.05, 128, tau=0.0, fits=fits)
    assert p["point"] == pytest.approx(-0.04) and p["pi"][0] < p["point"] < p["pi"][1]
