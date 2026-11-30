"""PandemicEnv transmission engine: the county metapopulation model of Pei, Kandula and Shaman (2020, Science Advances
6:eabd6370, Supplementary Eqs S1-S10), built on Li et al. (2020, Science 368:489), reimplemented (the authors' code has
no licence), with a second strain and two couplings of ours (registration: registrations/prereg_pandemic_pilot.md).

State. Each commuter subpopulation p = (work county i <- home county j), with N_p = C[i, j] people, holds S_p, R_p and,
for each strain s (0 resident, 1 variant), E, Ir (documented by routine testing), Iu (undocumented) and It (found by a
mobile testing team; ours). Documented infections (Ir, It) do not move: by day they stay in their home county.

One day = a daytime half-step (dt_d = 1/3 day) in the work county, then a nighttime half-step (2/3 day) in the home
county (Eqs S1-S10). Infection of S_p in location l (work county by day, home county by night):
    beta_s * S_p * (phi_r(l) * Ir_l + mu * phi_t(l) * It_l + mu * Iu_l) / N_l * dt
where Ir_l and It_l count documented infections whose home is l, Iu_l the undocumented present in l, N_l the
population present (Eq. S5 by day; residents by night, Eq. S10). Random visitors (theta * dt * Nbar_lk people between
l and k, Nbar = (C + C^T) / 2) move S, E and Iu between subpopulations present in each county, as in Eqs S1, S2, S4.
E leaves at rate 1/Z; a share alpha becomes Ir, the rest Iu; I leaves at rate 1/D. Transitions are Poisson draws,
capped by the stock (Pei et al.).

Our couplings (stated as ours in Methods). (1) A mobile team's test finds an undocumented infectious person with
probability `sens`; the person moves from Iu to It. (2) Kretzschmar et al. (2020, Lancet Public Health, Table 2): onward
transmission of a detected case falls by f = 0.21 with three-day testing and tracing delays (baseline) and by 0.799 with
none (a county under alert). Routinely documented cases keep Pei's rate at baseline (the fit absorbs f), so their
factor is phi_r = (1 - f) / (1 - 0.21); cases found by a team are undocumented-type cases (mu) whose transmission falls
by f: phi_t = 1 - f.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def pois_inv(U, lam):
    """Poisson quantile at U (vectorized): exact inversion for means up to 30, normal approximation above. Draws made
    from the same U are monotone in the mean, which couples designs that share a seed (amendment A2)."""
    from scipy.special import ndtri
    shape = np.shape(lam)
    lam = np.maximum(np.nan_to_num(np.asarray(lam, float)), 0.0).ravel()
    U = (np.asarray(U, float) * np.ones(shape)).ravel()
    out = np.zeros(lam.shape)
    big = lam > 30
    if big.any():
        z = ndtri(np.clip(U[big], 1e-12, 1 - 1e-12))
        out[big] = np.maximum(0.0, np.floor(lam[big] + np.sqrt(lam[big]) * z + 0.5))
    idx = np.nonzero(~big & (lam > 0))[0]
    if len(idx):
        l, u = lam[idx], U[idx]
        pk = np.exp(-l)
        F = pk.copy()
        res = np.zeros(len(idx))
        und = u > F
        k = 0
        while und.any() and k < 400:
            k += 1
            pk = pk * l / k
            F = F + pk
            hit = und & (u <= F)
            res[hit] = k
            und &= ~hit
        res[und] = k
        out[idx] = res
    return out.reshape(shape)


def binom_inv(U, n, p):
    """Binomial quantile at U (vectorized): exact inversion when the variance is at most 25, normal approximation
    above; monotone in p for a fixed U (amendment A2)."""
    from scipy.special import ndtri
    shape = np.shape(n)
    n = np.maximum(np.floor(np.asarray(n, float) + 1e-9), 0.0).ravel()
    p = np.clip(np.nan_to_num((np.asarray(p, float) * np.ones(shape)).ravel()), 0.0, 1.0)
    U = (np.asarray(U, float) * np.ones(shape)).ravel()
    out = np.zeros(n.shape)
    flip = p > 0.5                                   # invert on failures for large p
    pp = np.where(flip, 1.0 - p, p)
    uu = np.where(flip, 1.0 - U, U)
    var = n * pp * (1.0 - pp)
    big = var > 25
    if big.any():
        z = ndtri(np.clip(uu[big], 1e-12, 1 - 1e-12))
        out[big] = np.clip(np.floor(n[big] * pp[big] + np.sqrt(var[big]) * z + 0.5), 0, n[big])
    idx = np.nonzero(~big & (n > 0) & (pp > 0))[0]
    if len(idx):
        nn, q, u = n[idx], pp[idx], uu[idx]
        r = q / (1.0 - q)
        pk = np.exp(nn * np.log1p(-q))
        F = pk.copy()
        res = np.zeros(len(idx))
        und = u > F
        k = 0
        while und.any() and k < 2000:
            pk = pk * (nn - k) / (k + 1) * r
            k += 1
            F = F + pk
            hit = und & ((u <= F) | (k >= nn))
            res[hit] = np.minimum(k, nn[hit])
            und &= ~hit
        res[und] = nn[und]
        out[idx] = res
    return np.where(flip, n - out, out).reshape(shape)


@dataclass
class Params:
    Z: float = 3.59          # latency, days (Pei et al. 2020)
    D: float = 3.56          # infectious period, days (Pei et al. 2020)
    mu: float = 0.64         # relative transmissibility of undocumented infections (Pei et al. 2020)
    theta: float = 0.15      # random movement factor (Pei et al. 2020)
    alpha: float = 0.20      # documented share (Pei et al. 2021, US counties 2020: 0.11 to 0.25)
    beta0: float = 0.95      # transmission rate per day (Pei et al. 2020 prior; refitted by calibration)
    rho: float = 1.5         # variant transmission ratio (Volz et al. 2021)
    f_base: float = 0.21     # transmission prevented per detected case, 3-day delays (Kretzschmar et al. 2020)
    f_alert: float = 0.799   # the same with no delays (county under alert)
    sens: float = 0.77       # PCR sensitivity near its peak (Hellewell et al. 2021)
    dt_day: float = 1.0 / 3.0


class Engine:
    """Two-strain county metapopulation (Pei et al. 2020) on a region (pandemicenv.data.Region-like object with
    pop (n,), C (n x n; C[i, j] = people living in j and working in i, column sums = pop))."""

    def __init__(self, region, params: Params | None = None, seed: int = 0, beta: np.ndarray | None = None):
        self.p = params or Params()
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self._hk = 0                                         # half-step counter and draw key (amendment A2)
        self._key = 0
        self.rng_test = np.random.default_rng([seed, 21])   # tests draw from their own stream, so that designs that
        #                                                     test differently share the transmission noise
        C = np.asarray(region.C, float)
        n = C.shape[0]
        self.n = n
        wi, hj = np.nonzero(C > 0)
        self.w, self.h = wi.astype(np.int64), hj.astype(np.int64)          # work county, home county of each pair
        self.Np = C[wi, hj].copy()
        self.P = len(self.Np)
        nbar = (C + C.T) / 2.0
        np.fill_diagonal(nbar, 0.0)
        self.nbar = nbar
        self.nbar_out = nbar.sum(1)                                          # sum_k Nbar_lk (symmetric)
        self.resident = np.bincount(self.h, weights=self.Np, minlength=n)    # Eq. S10
        self.beta = np.full(n, self.p.beta0) if beta is None else np.asarray(beta, float)
        z = lambda: np.zeros((2, self.P))                                    # noqa: E731
        self.S = self.Np.copy()
        self.R = np.zeros(self.P)
        self.E, self.Ir, self.Iu, self.It = z(), z(), z(), z()
        self.alert = np.zeros(n, bool)
        # closure of schools and workplaces (the closure task; Karatayev et al. 2020, PNAS 117:24575): off unless a
        # county is marked closed. In a closed county transmission is multiplied by 1 - close_w * close_eps (the
        # share of contacts at school and work, and the share of those a closure prevents), and a share close_eps
        # of the commuters into it stay in their home county by day. With no county closed, nothing below changes.
        self.closed = np.zeros(n, bool)
        self.close_w, self.close_eps = 0.45, 0.64
        self.t = 0
        self.new_inf_import = 0
        # per-day records (filled by day()): new infections, new documented by routine testing, by home county
        self.new_inf = np.zeros((2, n))
        self.new_doc = np.zeros((2, n))

    # ------------------------------------------------------------------------------------------------ set-up
    def seed_state(self, infectious: np.ndarray, exposed: np.ndarray, recovered: np.ndarray, strain: int = 0):
        """county totals (n,) of infectious, exposed and recovered people, spread over each county's subpopulations by
        size; infectious split documented / undocumented by alpha"""
        share = self.Np / self.resident[self.h]
        for arr, tot in ((self.E[strain], exposed), (None, infectious), (self.R, recovered)):
            x = np.asarray(tot, float)[self.h] * share
            if arr is None:
                self.Ir[strain] += np.round(self.p.alpha * x)
                self.Iu[strain] += np.round((1 - self.p.alpha) * x)
            else:
                arr += np.round(x)
        self._clip_s()

    def import_exposed(self, county: int, k: int, strain: int = 1):
        """k exposed people of a strain arrive in a county (its stay-at-home subpopulation, or its largest)"""
        idx = np.nonzero((self.h == county) & (self.w == county))[0]
        if len(idx) == 0:
            idx = np.nonzero(self.h == county)[0]
            idx = idx[[np.argmax(self.Np[idx])]]
        q = idx[0]
        k = int(min(k, self.S[q]))
        self.S[q] -= k
        self.E[strain, q] += k
        self.new_inf_import += k

    def _clip_s(self):
        used = self.E.sum(0) + self.Ir.sum(0) + self.Iu.sum(0) + self.It.sum(0) + self.R
        self.S = np.maximum(self.Np - used, 0.0)

    # ------------------------------------------------------------------------------------------------ helpers
    def _u(self, shape):
        """uniforms keyed by (seed, half-step, draw), the same in every design (amendment A2)"""
        self._key += 1
        return np.random.default_rng([self.seed, 31, self._hk, self._key]).random(shape)

    def _pois(self, lam, cap):
        lam = np.maximum(np.nan_to_num(lam), 0.0)
        return np.minimum(pois_inv(self._u(np.shape(lam)), lam), cap)

    def _binom(self, n, p):
        return binom_inv(self._u(np.shape(n)), n, p)

    def _phi(self, f):
        return (1.0 - f) / (1.0 - self.p.f_base), 1.0 - f

    def documented(self):
        return self.Ir.sum(0) + self.It.sum(0)

    def infectious_by_home(self):
        """(2, n) infectious people (all three kinds) by home county"""
        tot = self.Ir + self.Iu + self.It
        return np.stack([np.bincount(self.h, weights=tot[s], minlength=self.n) for s in (0, 1)])

    # ------------------------------------------------------------------------------------------------ dynamics
    def _half(self, dt: float, day: bool):
        p, n = self.p, self.n
        self._hk += 1
        self._key = 0
        loc = self.w if day else self.h                                     # where each subpopulation is
        doc = self.documented()
        # population present (Eq. S5 by day: documented people stay home; Eq. S10 by night)
        if day:
            present = np.bincount(self.w, weights=self.Np - doc, minlength=n) + np.bincount(self.h, weights=doc,
                                                                                            minlength=n)
            mobile = np.bincount(self.w, weights=self.Np - doc, minlength=n)
        else:
            present = self.resident
            mobile = self.resident - np.bincount(self.h, weights=doc, minlength=n)
        stay = None                                                         # closure task only
        if self.closed.any():
            if day:
                stay = np.where(self.closed[self.w] & (self.w != self.h), self.close_eps, 0.0)
                mob = self.Np - doc
                present = (np.bincount(self.w, weights=mob * (1 - stay), minlength=n)
                           + np.bincount(self.h, weights=mob * stay + doc, minlength=n))
            cut = np.where(self.closed, 1.0 - self.close_w * self.close_eps, 1.0)
        present = np.maximum(present, 1.0)
        mobile = np.maximum(mobile, 1.0)
        f = np.where(self.alert, p.f_alert, p.f_base)
        phi_r, phi_t = self._phi(f)
        lam = np.zeros((2, self.P))
        for s in (0, 1):
            ir_home = np.bincount(self.h, weights=self.Ir[s], minlength=n)
            it_home = np.bincount(self.h, weights=self.It[s], minlength=n)
            if stay is None:
                iu_here = np.bincount(loc, weights=self.Iu[s], minlength=n)
            else:
                iu_here = (np.bincount(self.w, weights=self.Iu[s] * (1 - stay), minlength=n)
                           + np.bincount(self.h, weights=self.Iu[s] * stay, minlength=n))
            force = self.beta * (p.rho if s == 1 else 1.0) * (phi_r * ir_home + p.mu * phi_t * it_home
                                                             + p.mu * iu_here) / present
            if self.closed.any():
                force = force * cut
            if stay is None:
                lam[s] = force[loc] * self.S * dt
            else:
                lam[s] = ((1 - stay) * force[self.w] + stay * force[self.h]) * self.S * dt
        # new infections, the two strains competing for the same susceptibles
        tot = lam.sum(0)
        k = self._pois(tot, self.S)
        share1 = np.divide(lam[1], tot, out=np.zeros_like(tot), where=tot > 0)
        k1 = self._binom(k, np.clip(share1, 0, 1))
        newinf = np.stack([k - k1, k1]).astype(float)
        # progression
        out_e = np.stack([self._pois(self.E[s] * dt / p.Z, self.E[s]) for s in (0, 1)])
        to_r = self._binom(out_e, p.alpha)
        rec_r = np.stack([self._pois(self.Ir[s] * dt / p.D, self.Ir[s]) for s in (0, 1)])
        rec_u = np.stack([self._pois(self.Iu[s] * dt / p.D, self.Iu[s]) for s in (0, 1)])
        rec_t = np.stack([self._pois(self.It[s] * dt / p.D, self.It[s]) for s in (0, 1)])
        self.S -= newinf.sum(0)
        self.E += newinf - out_e
        self.Ir += to_r - rec_r
        self.Iu += (out_e - to_r) - rec_u
        self.It -= rec_t
        self.R += (rec_r + rec_u + rec_t).sum(0)
        for s in (0, 1):
            self.new_inf[s] += np.bincount(self.h, weights=newinf[s], minlength=n)
            self.new_doc[s] += np.bincount(self.h, weights=to_r[s], minlength=n)
        # random visitors (Eqs S1, S2, S4): S, E and Iu of each strain move between the subpopulations present
        frac_in = (self.Np - doc) / present[loc]                            # share of arrivals into each subpopulation
        for arr in [self.S] + [self.E[s] for s in (0, 1)] + [self.Iu[s] for s in (0, 1)]:
            here = np.bincount(loc, weights=arr, minlength=n) / mobile      # composition of the mobile population
            inflow = self.nbar @ here                                       # sum_k Nbar_lk X_k / mobile_k
            enter = p.theta * dt * frac_in * inflow[loc]
            leave = p.theta * dt * arr / mobile[loc] * self.nbar_out[loc]
            arr += self._pois(enter, np.inf) - self._pois(leave, arr)
        np.maximum(self.S, 0, out=self.S)

    def day(self):
        """one day; returns (new infections (2, n), new routine documented cases (2, n)) by home county"""
        self.new_inf[:] = 0
        self.new_doc[:] = 0
        self._half(self.p.dt_day, True)
        self._half(1.0 - self.p.dt_day, False)
        self.t += 1
        return self.new_inf.copy(), self.new_doc.copy()

    # ------------------------------------------------------------------------------------------------ testing
    def test(self, county: int, n_tests: int, enrich: float = 1.0):
        """a mobile team tests n_tests residents of a county; returns (positives, variant positives); found undocumented
        infections become It (our coupling). enrich > 1: the people who come to a testing site are more likely to be
        infected than a random resident (test positivity above prevalence); 1 = random residents (the pilot)"""
        idx = np.nonzero(self.h == county)[0]
        if len(idx) == 0 or n_tests <= 0:
            return 0, 0
        pop = max(self.resident[county], 1.0)
        found = [0, 0]
        for s in (0, 1):
            iu = np.floor(np.maximum(self.Iu[s, idx], 0)).astype(np.int64)
            prev = iu.sum() / pop
            rt = np.random.default_rng([self.seed, 21, self.t, county, s])
            k = int(binom_inv(rt.random(1), np.array([n_tests]), min(0.5, enrich * prev) * self.p.sens)[0])
            k = int(min(k, iu.sum()))
            if k <= 0:
                continue
            take = rt.multivariate_hypergeometric(iu, k)
            self.Iu[s, idx] -= take
            self.It[s, idx] += take
            found[s] = k
        # positives among already documented people are not counted: they isolate and are not retested
        return found[0] + found[1], found[1]

    # ------------------------------------------------------------------------------------------------ summaries
    def totals(self) -> dict:
        return {"S": float(self.S.sum()), "E": self.E.sum(1).tolist(), "Ir": self.Ir.sum(1).tolist(),
                "Iu": self.Iu.sum(1).tolist(), "It": self.It.sum(1).tolist(), "R": float(self.R.sum()),
                "N": float(self.Np.sum())}
