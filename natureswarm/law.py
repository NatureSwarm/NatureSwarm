"""The span-of-control law: fit on small teams, predict larger ones.

With D(N) the coordinator's score minus that of the best decentralized design at team size N (both fractions of
victims rescued),

    D(N) = D_8 - beta * log2(N / 8),        N* = 8 * 2 ** (D_8 / beta),

where D_8 is the coordinator's advantage with 8 drones, beta the advantage lost per doubling of the team and N* the
team size from which the coordinator stays behind (equation (1) of the paper). The law is fitted by least squares on
teams of 8, 16 and 32 drones and predicts teams of 64 drones and more.

    from natureswarm import law
    fit = law.fit([8, 16, 32], [0.005, -0.025, -0.113])
    fit.predict(128), fit.n_star

The functions are those of the registered out-of-sample tests of the paper (fit, prediction, the prediction interval
``point +/- 1.96 * sqrt(se_fit^2 + tau^2 (x - 2)^2)`` with x = log2(N / 8), and the breakpoint read from observed
D(N) by interpolation on log2 N). ``paper_points()`` returns the D(N) of the seven models of the paper's Supplementary Note 11s
printed in the results ledger of the research repository (file ``natureswarm/data/span_law_points.csv``).
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CAL_SIZES = (8, 16, 32)
TEST_SIZES = (64, 128)
Z95 = 1.959963984540054
# Registered constants of the two out-of-sample tests (results ledger and docs/methods/laws.md of the research
# repository); tau_of() below recomputes the first two from the shipped points.
TAU_FOUR_STORED = 0.0663     # error per doubling beyond 32 drones on the four stored models (first test's interval)
TAU_SHARP = 0.0164           # the same on the three stored models for which the law held (second test, H2)
BETA_POOLED = 0.0542         # mean beta of the five stored models, each fitted on every size run (the pooled-slope
                             # alternative of the second test)
TAU_LAW_COMPARISON = 0.0487  # leave-one-model-out error per doubling in the comparison of candidate laws: with it, 15
                             # of the 17 held-out points of nine models (64 to 1,024 drones) lie inside the interval
STORED = ("Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B", "Gemini 4 Argon")
POINTS_FILE = Path(__file__).resolve().parent / "data" / "span_law_points.csv"


def x_of(n) -> float:
    """Doublings of the team beyond 8 drones."""
    return math.log2(float(n) / 8.0)


def law_fit(ns, D, cal=CAL_SIZES) -> tuple:
    """(D_8, beta): least squares of D on log2(N / 8) over the calibration sizes present (beta = minus the slope)."""
    pts = [(x_of(n), d) for n, d in zip(ns, D) if n in cal and np.isfinite(d)]
    if len(pts) < 2:
        return float("nan"), float("nan")
    x, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    b1, b0 = np.polyfit(x, y, 1)
    return float(b0), float(-b1)


def law_pred(D8: float, beta: float, n) -> float:
    return D8 - beta * x_of(n)


def law_nstar(D8: float, beta: float) -> tuple:
    """(N*, kind): 'in' (N* = 8 * 2^(D_8/beta) > 8), 'below' (D_8 <= 0: behind from 8 drones on) or 'never'
    (D_8 > 0 and beta <= 0: the law never puts the coordinator behind)."""
    if not (np.isfinite(D8) and np.isfinite(beta)):
        return float("nan"), "na"
    if D8 <= 0:
        return 8.0, "below"
    if beta <= 0:
        return float("inf"), "never"
    return 8.0 * 2 ** (D8 / beta), "in"


def crossing(ns, D) -> tuple:
    """Observed breakpoint (log2 N*, kind): the size from which D stays below 0, interpolated linearly on log2 N.
    kind 'in', 'beyond' (D at the largest size is not below 0) or 'below' (D < 0 at every size)."""
    ns, D = list(ns), list(D)
    if not ns or not np.all(np.isfinite(D)):
        return float("nan"), "na"
    if D[-1] >= 0:
        return float("inf"), "beyond"
    ok = [i for i in range(len(ns)) if D[i] >= 0]
    if not ok:
        return math.log2(ns[0]), "below"
    i = max(ok)
    x0, x1, y0, y1 = math.log2(ns[i]), math.log2(ns[i + 1]), D[i], D[i + 1]
    return x0 + (x1 - x0) * y0 / (y0 - y1), "in"


def d_by_size(cur: dict, seeds_by_world: dict = None) -> tuple:
    """(sizes, D) from episode scores. cur: {(world, N, seed): (coordinator score, comparator score)}. D(N) is the mean
    over worlds of the mean over seeds of coordinator minus comparator; a size counts when every world has every
    seed. seeds_by_world gives the seeds to use (with multiplicity, for the bootstrap)."""
    worlds = sorted({w for w, _, _ in cur})
    seeds = seeds_by_world or {w: sorted({s for ww, _, s in cur if ww == w}) for w in worlds}
    out_n, out_d = [], []
    for n in sorted({n for _, n, _ in cur}):
        per_w = []
        for w, ss in seeds.items():
            v = [cur[(w, n, s)][0] - cur[(w, n, s)][1] for s in ss if (w, n, s) in cur]
            if len(v) != len(ss) or not v:
                per_w = None
                break
            per_w.append(np.mean(v))
        if per_w:
            out_n.append(n)
            out_d.append(float(np.mean(per_w)))
    return out_n, out_d


def boot_fits(cur: dict, B: int = 2000, seed: int = 0, cal=CAL_SIZES) -> np.ndarray:
    """Cluster bootstrap of the calibration fit: seeds resampled within each world, D(N) recomputed and the law
    refitted; rows (D_8, beta)."""
    worlds = sorted({w for w, _, _ in cur})
    seeds = {w: sorted({s for ww, _, s in cur if ww == w}) for w in worlds}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        draw = {w: list(rng.choice(seeds[w], len(seeds[w]))) for w in worlds}
        ns, D = d_by_size(cur, draw)
        out.append(law_fit(ns, D, cal))
    return np.array(out, float)


def predictive(D8: float, beta: float, n, tau: float = TAU_FOUR_STORED, fits: np.ndarray = None) -> dict:
    """Prediction of D(n) for n beyond 32 drones with its 95% interval: point +/- 1.96 sqrt(se_fit^2 + (tau (x - 2))^2).
    fits: bootstrap draws of the calibration fit (``boot_fits``); without them se_fit is 0 and the interval holds the
    slope uncertainty tau only."""
    x = x_of(n)
    pt = law_pred(D8, beta, n)
    se_fit = 0.0
    if fits is not None and len(fits):
        samp = fits[:, 0] - fits[:, 1] * x
        samp = samp[np.isfinite(samp)]
        se_fit = float(np.std(samp, ddof=1)) if len(samp) > 1 else 0.0
    half = Z95 * math.sqrt(se_fit ** 2 + (tau * (x - 2.0)) ** 2)
    return {"n": n, "point": pt, "se_fit": se_fit, "tau_term": tau * (x - 2.0), "pi": [pt - half, pt + half]}


@dataclass(frozen=True)
class Fit:
    D8: float
    beta: float
    sizes: tuple
    D: tuple

    def predict(self, n) -> float:
        return law_pred(self.D8, self.beta, n)

    @property
    def n_star(self) -> float:
        return law_nstar(self.D8, self.beta)[0]

    @property
    def n_star_kind(self) -> str:
        return law_nstar(self.D8, self.beta)[1]

    def interval(self, n, tau: float = TAU_FOUR_STORED, fits: np.ndarray = None) -> list:
        return predictive(self.D8, self.beta, n, tau, fits)["pi"]


def fit(ns, D, cal=CAL_SIZES) -> Fit:
    """The law fitted on the calibration sizes among ``ns`` (8, 16 and 32 drones by default)."""
    D8, beta = law_fit(ns, D, cal)
    return Fit(D8, beta, tuple(ns), tuple(D))


def describe_nstar(value: float, kind: str, largest: int = 128) -> str:
    """N* in words: '8 or fewer', a number of drones, or 'beyond <largest size run>'."""
    if kind == "below":
        return "8 or fewer"
    if kind == "na" or (isinstance(value, float) and math.isnan(value)):
        return "-"
    if kind in ("never", "beyond") or math.isinf(value) or value > largest:
        return f"beyond {largest:,}"
    return f"{value:.1f}"


def paper_points(path=None, roles: bool = False):
    """{model: {N: D(N)}} for the seven models of the paper's Supplementary Note 11 (both worlds pooled; see the file's header).
    roles=True also returns {model: role} (stored, test-1 or test-2)."""
    out, role = {}, {}
    with open(path or POINTS_FILE, newline="") as fh:
        for row in csv.DictReader(line for line in fh if not line.startswith("#")):
            out.setdefault(row["model"], {})[int(row["n_drones"])] = float(row["D"])
            role[row["model"]] = row["role"]
    return (out, role) if roles else out


def tau_of(points: dict, models, cal=CAL_SIZES) -> float:
    """The law's error per doubling beyond the largest calibration size on the given models:
    sqrt(mean((observed - predicted)^2 / (log2(N / 32))^2)) over their larger teams."""
    z = []
    top = x_of(max(cal))
    for m in models:
        ns = sorted(points[m])
        D8, beta = law_fit(ns, [points[m][n] for n in ns], cal)
        z += [(points[m][n] - law_pred(D8, beta, n)) / (x_of(n) - top) for n in ns if n > max(cal)]
    return float(math.sqrt(np.mean(np.square(z)))) if z else float("nan")


def backtest(points: dict = None, cal=CAL_SIZES, stored=STORED) -> list:
    """The law fitted on each model's calibration sizes and tested on its larger teams. A stored model's interval uses
    the tau of the other stored models (leave one model out); any other model's uses the tau of all stored models.
    Rows: model, D_8, beta, tau, N* (law), observed N*, and per larger size the prediction, its 95% interval (slope
    uncertainty only: mean points carry no seeds), the observation and whether it lies inside."""
    points = points or paper_points()
    stored = [m for m in stored if m in points]
    rows = []
    for model, pts in points.items():
        ns = sorted(pts)
        D = [pts[n] for n in ns]
        f = fit(ns, D, cal)
        xc, kind = crossing(ns, D)
        others = [m for m in stored if m != model]
        tau = tau_of(points, others, cal) if others else float("nan")
        tests = []
        for n in ns:
            if n <= max(cal):
                continue
            p = predictive(f.D8, f.beta, n, tau)
            tests.append({"n": n, "predicted": p["point"], "interval": p["pi"], "observed": pts[n],
                          "error": pts[n] - p["point"], "inside": p["pi"][0] <= pts[n] <= p["pi"][1]})
        rows.append({"model": model, "D8": f.D8, "beta": f.beta, "tau": tau,
                     "n_star": describe_nstar(f.n_star, f.n_star_kind, max(ns)),
                     "n_star_observed": describe_nstar(2 ** xc if kind == "in" else float("inf"), kind, max(ns)),
                     "calibration": [n for n in ns if n in cal], "tests": tests})
    return rows
