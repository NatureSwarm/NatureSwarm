"""PandemicEnv outbreak-testing task (registration: registrations/prereg_pandemic_pilot.md).

Each episode starts on 15 February 2021 from county states set by reported cases, runs the resident strain with the
calibrated transmission rate to 14 May 2021 (burn-in, no decisions), and then runs 60 decision days from 15 May 2021
(day 0), during which a new variant is introduced through airport counties. Every day of the decision phase:
  1. the design decides from what each county could know at the end of the previous day: moves of mobile testing teams
     (stay, or move to one of the county's six largest commuting partners, arriving the next day) and alerts
     (raise for 14 days if the region's alert budget allows; lift);
  2. teams that did not move test 200 residents of their county (results the next day, typed for the variant);
  3. variant importations (days 0 to 13), then one day of transmission (pandemicenv.model.Engine);
  4. documented cases enter the reporting pipeline (gamma delay, weekday publication, hold-and-release backlogs);
     wastewater is sampled on Mondays and Thursdays in counties with an NWSS site; 0.5% of routinely documented variant
     cases are sequenced and confirmed 14 days later.
Outcome: infections with the variant caused in the region during the 60 days (importations excluded).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from .model import Engine, Params

START = date(2021, 2, 15)          # calibration start (registration)
FIT_END = date(2021, 4, 15)
CHECK_END = date(2021, 5, 14)
DAY0 = date(2021, 5, 15)
CHANGE = date(2021, 3, 10)        # amendment A1: Texas Executive Order GA-34 lifts the statewide mask order and capacity
#                                   limits; the calibration fits one transmission level before and one from this date
DAYS = 60
TESTS_PER_TEAM = 200
ALERT_LEN = 14
SEQ_SHARE, SEQ_DELAY = 0.005, 14
IMPORT_MEAN, IMPORT_DAYS = 2.0, 14
WW_DAYS = (0, 3)                   # Monday, Thursday
SHED_MEAN, SHED_SD = 6.7, 7.0      # Huisman et al. 2022


def gamma_pmf(mean: float, shape: float, maxd: int) -> np.ndarray:
    from scipy.stats import gamma
    scale = mean / shape
    edges = np.arange(maxd + 2) - 0.5
    edges[0] = 0.0
    pmf = np.diff(gamma.cdf(edges, shape, scale=scale))
    return pmf / pmf.sum()


def carry_shares(factors) -> np.ndarray:
    """publication shares s_w (Monday = 0) such that, with a constant flow of due reports, the published counts on
    weekday w are factors[w] times the flow (cyclic steady state of P_{w+1} = (1 - s_w) P_w + q)"""
    f = np.asarray(factors, float)
    f = f * 7.0 / f.sum()
    cum = np.concatenate([[0.0], np.cumsum(1.0 - f)[:-1]])
    p0 = max(np.max(f - cum), 1e-6) + 1e-6
    pend = p0 + cum
    return np.clip(f / pend, 0.0, 1.0)


@dataclass
class Reporting:
    delay_mean: float = 6.0
    delay_shape: float = 2.0
    weekday: tuple = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)     # Monday first
    backlog_week_p: float = 0.0
    backlog_len: tuple = (3, 4, 5, 6, 7)
    backlog_len_p: tuple = (0.2, 0.2, 0.2, 0.2, 0.2)
    ww_log_sd: float = 0.5

    @classmethod
    def from_params(cls, d: dict):
        r = cls()
        dl = d.get("delay", {})
        r.delay_mean = float(dl.get("mean", r.delay_mean))
        r.delay_shape = float(dl.get("shape", r.delay_shape))
        wk = d.get("weekday_factors")
        if isinstance(wk, dict):
            names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            wk = [float(wk.get(n, wk.get(n.lower(), 1.0))) for n in names]
        if wk:
            r.weekday = tuple(float(x) for x in wk)
        bk = d.get("backlog", {})
        r.backlog_week_p = float(bk.get("weekly_probability", r.backlog_week_p))
        if bk.get("hold_lengths"):
            hl = bk["hold_lengths"]
            ks = sorted(int(k) for k in hl)
            tot = sum(float(hl[str(k)] if str(k) in hl else hl[k]) for k in ks)
            if tot > 0:
                r.backlog_len = tuple(ks)
                r.backlog_len_p = tuple(float(hl[str(k)] if str(k) in hl else hl[k]) / tot for k in ks)
        ww = d.get("wastewater_log_sd")
        if isinstance(ww, dict):
            ww = ww.get("value", ww.get("median"))
        if ww:
            r.ww_log_sd = float(ww)
        return r


class Reporter:
    """documented cases -> published daily counts per county"""

    def __init__(self, n: int, rep: Reporting, rng: np.random.Generator, start: date):
        self.n, self.rep, self.rng, self.start = n, rep, rng, start
        self.pmf = gamma_pmf(rep.delay_mean, rep.delay_shape, 60)      # delays over 60 days were dropped in the fit
        self.due = np.zeros((len(self.pmf) + 400, n))     # reports falling due on each future day (day index from start)
        self.pending = np.zeros(n)                          # due but not yet published
        self.hold_until = np.full(n, -1)
        self.shares = carry_shares(rep.weekday)
        self.published: list = []
        self.backlog_events: list = []
        self.forced: list = []                              # (county, start day index, length): holds set by a disruption

    def add(self, k: int, counts: np.ndarray):
        """documented cases on day k (array n) -> due days by the delay distribution (multinomial per county)"""
        counts = np.asarray(counts)
        for c in np.nonzero(counts > 0)[0]:
            spread = self.rng.multinomial(int(counts[c]), self.pmf)
            self.due[k:k + len(self.pmf), c] += spread

    def add_expected(self, k: int, counts: np.ndarray):
        """deterministic spread (used for the pre-history at the start)"""
        self.due[k:k + len(self.pmf)] += np.outer(self.pmf, counts)

    def publish(self, k: int) -> np.ndarray:
        d = self.start + timedelta(days=k)
        wd = d.weekday()
        self.pending += self.due[k]
        out = np.zeros(self.n)
        if self.rep.backlog_week_p > 0:
            start_hold = (self.hold_until < k - 1) & (self.rng.random(self.n) < self.rep.backlog_week_p / 7.0)
            for c in np.nonzero(start_hold)[0]:
                L = int(self.rng.choice(self.rep.backlog_len, p=self.rep.backlog_len_p))
                self.hold_until[c] = k + L - 1
                self.backlog_events.append((int(c), k, L))
        for c, k0, L in self.forced:
            if k == k0:
                self.hold_until[c] = max(self.hold_until[c], k + L - 1)
                self.backlog_events.append((int(c), k, L))
        holding = self.hold_until >= k
        released = self.hold_until == k - 1                 # the day after a hold: everything comes out
        pub = np.where(released, self.pending, self.rng.binomial(self.pending.astype(np.int64), self.shares[wd]))
        pub = np.where(holding, 0, pub)
        self.pending -= pub
        out[:] = pub
        self.published.append(out)
        return out


class OutbreakTask:
    def __init__(self, region, seed: int, beta0: float, rep: Reporting, params: Params | None = None,
                 n_teams: int | None = None, alert_budget: float | None = None, variant: bool = True,
                 burn_seed: int | None = None, beta1: float | None = None, schedule: list | None = None,
                 enrich: float = 1.0, seq_share: float = SEQ_SHARE, seq_delay: int = SEQ_DELAY,
                 import_airport_share: float = 1.0, airports_public: bool = False, days: int = DAYS,
                 import_hub_ratio: float | None = None, disruption: str = "none", swarm_gate: bool = False):
        self.region, self.seed = region, seed
        self.p = params or Params()
        self.p.beta0 = beta0
        self.beta1 = beta0 if beta1 is None else beta1    # from CHANGE on
        # detection and importation settings (defaults = the registered pilot)
        self.enrich, self.seq_share, self.seq_delay = enrich, seq_share, seq_delay
        self.import_airport_share, self.airports_public = import_airport_share, airports_public
        if import_hub_ratio is not None:
            # airport counties receive import_hub_ratio times their population share of importations (Tsui et al.
            # 2023: hub regions 1.3 to 1.75 times); the rest go to counties by population, airports included
            pa = float(np.asarray(region.pop, float)[np.asarray(region.airport, bool)].sum() / np.sum(region.pop))
            self.import_airport_share = float(np.clip((import_hub_ratio - 1.0) * pa / max(1.0 - pa, 1e-9), 0.0, 1.0))
        self.days = int(days)
        # main study P2 (prereg_pandemic_main.md): 'backlog' (a quarter of the counties hold their reports for 7 days
        # twice and release them at once), 'silent' (the coordinator gives no orders on days 20 to 33), 'weekly'
        # (the coordinator decides on days 0, 7, 14, ...); 'none'
        assert disruption in ("none", "backlog", "silent", "weekly"), disruption
        self.disruption = disruption
        self.swarm_gate = swarm_gate      # NatureSwarm's first-hand and quorum rule for alerts (read by designs.Swarm)
        # amendment A1: a piecewise-constant transmission level [(date, beta), ...]; the last level holds afterwards
        self.schedule = sorted((date.fromisoformat(d) if isinstance(d, str) else d, float(b)) for d, b in schedule) \
            if schedule else None
        self.n = n = len(region.pop)
        self.rng = np.random.default_rng([seed, 11])          # sequencing
        self.rng_import = np.random.default_rng([seed, 14])   # variant importations: the same in every design
        self.eng = Engine(region, self.p, seed=seed)
        self.rep = rep
        self.reporter = Reporter(n, rep, np.random.default_rng([seed, 12]), START)
        self.variant = variant
        self.n_teams = n_teams if n_teams is not None else math.ceil(n / 4)
        self.budget = alert_budget if alert_budget is not None else 0.1 * n * days
        self.budget_used = 0.0
        self.alert_left = np.zeros(n, int)
        self.k = 0                                            # day index from START
        self.inf_hist: list = []                              # (n,) all new infections per day, for wastewater
        self.ww: dict = {c: [] for c in np.nonzero(np.asarray(region.nwss))[0]}   # county -> [(day, level)]
        self.seq_queue: list = []                             # (confirm_day, county, k_sampled)
        self.seq_confirmed = np.zeros(n, int)
        self.seq_events: list = []
        self.team_loc = np.zeros(self.n_teams, int)
        self.team_transit = np.full(self.n_teams, -1)
        self.results: list = []                               # per decision day: list of (team, county, tests, pos, var)
        self.var_inf = np.zeros(n)
        self.res_inf = np.zeros(n)
        self.var_hist: list = []
        self.alerts_raised: list = []
        self.first_detect = None
        self.false_alerts = 0
        self._init_state()
        if disruption == "backlog":
            rb = np.random.default_rng([seed, 41])
            k0 = (DAY0 - START).days
            for c in rb.choice(self.n, size=max(1, self.n // 4), replace=False):
                for t0 in sorted(rb.choice(np.arange(5, self.days - 10), size=2, replace=False)):
                    self.reporter.forced.append((int(c), k0 + int(t0), 7))

    # ------------------------------------------------------------------------------------------------ start
    def _init_state(self):
        r, p = self.region, self.p
        dates = list(r.dates)
        cum = np.asarray(r.cases_cum, float)
        i0 = dates.index(START)
        # documented incidence around the start: mean daily reports over the three weeks from the start (a window long
        # enough to straddle reporting gaps such as the Texas winter storm of 14 to 20 February 2021)
        doc_rate = np.maximum(cum[i0 + 21] - cum[i0], 0) / 21.0
        inc = doc_rate / p.alpha
        infectious = inc * p.D
        exposed = inc * p.Z
        recovered = np.minimum(cum[i0] / p.alpha, 0.85 * np.asarray(r.pop, float))
        self.eng.seed_state(infectious, exposed, recovered, strain=0)
        # pre-history: cases documented at a flat rate before the start fall due from day 0 on (P(delay > d))
        tail = np.cumsum(self.reporter.pmf[::-1])[::-1]       # P(delay >= d)
        for d in range(len(self.reporter.pmf) - 1):
            self.reporter.due[d] += doc_rate * tail[d + 1]
        rng = np.random.default_rng([self.seed, 13])
        self.team_loc = rng.choice(self.n, size=self.n_teams, replace=self.n_teams > self.n)

    # ------------------------------------------------------------------------------------------------ steps
    def _transmit(self, decision_day: int | None):
        today = START + timedelta(days=self.k)
        if self.schedule:
            lvl = [b for d, b in self.schedule if d <= today]
            self.eng.beta[:] = lvl[-1] if lvl else self.schedule[0][1]
        elif today >= CHANGE:
            self.eng.beta[:] = self.beta1
        new_inf, new_doc = self.eng.day()
        self.inf_hist.append(new_inf.sum(0))
        doc = new_doc.sum(0)
        self.reporter.add(self.k, np.round(doc).astype(np.int64))
        if decision_day is not None and self.variant:
            v = new_doc[1]
            for c in np.nonzero(v > 0)[0]:
                m = int(self.rng.binomial(int(v[c]), self.seq_share))
                if m:
                    self.seq_queue.append((decision_day + self.seq_delay, int(c), m))
            self.var_inf += new_inf[1]
            self.res_inf += new_inf[0]          # amendment M4 (secondary outcome): resident-strain infections
        self.reporter.publish(self.k)
        d = START + timedelta(days=self.k)
        if d.weekday() in WW_DAYS:
            self._sample_ww()
        self.k += 1
        return new_inf

    def _sample_ww(self):
        if not self.ww:
            return
        from scipy.stats import gamma
        L = len(self.inf_hist)
        shape = (SHED_MEAN / SHED_SD) ** 2
        scale = SHED_SD ** 2 / SHED_MEAN
        lags = np.arange(min(L, 60))
        w = gamma.pdf(lags + 0.5, shape, scale=scale)
        w /= w.sum()
        hist = np.array(self.inf_hist[-len(lags):][::-1])                 # most recent first
        load = (w[:, None] * hist).sum(0)
        pop = np.asarray(self.region.pop, float)
        for c in self.ww:
            level = 1e5 * load[c] / pop[c] * math.exp(self.rng.normal(0.0, self.rep.ww_log_sd))
            self.ww[c].append((self.k, level))

    def burn_in(self, until: date = CHECK_END):
        """run the resident strain with no decisions up to and including `until`"""
        while START + timedelta(days=self.k) <= until:
            self._transmit(None)

    def published(self) -> np.ndarray:
        return np.array(self.reporter.published)

    # ------------------------------------------------------------------------------------------------ decisions
    def day_index(self) -> int:
        return (START + timedelta(days=self.k) - DAY0).days

    def run(self, design, log=None) -> dict:
        self.burn_in(CHECK_END)
        imp_counties = np.nonzero(np.asarray(self.region.airport))[0]
        if len(imp_counties) == 0:
            imp_counties = np.array([0])
        for t in range(self.days):
            assert self.day_index() == t
            # teams that moved yesterday arrive; then the design decides; then moves (no test on a moving day), tests
            arrived = self.team_transit >= 0
            self.team_loc[arrived] = self.team_transit[arrived]
            self.team_transit[:] = -1
            if getattr(design, "name", "") == "coordinator" and (
                    (self.disruption == "silent" and 20 <= t <= 33) or (self.disruption == "weekly" and t % 7)):
                moves, raise_, lift = {}, [], []                  # no orders today
            else:
                moves, raise_, lift = design.decide(self, t)
            self._apply_alerts(t, raise_, lift)
            res = []
            for m, dest in (moves or {}).items():
                m = int(m)
                if 0 <= m < self.n_teams and dest is not None and int(dest) != self.team_loc[m]:
                    if int(dest) in set(self.region.partners[self.team_loc[m]].tolist()):
                        self.team_transit[m] = int(dest)
            for m in range(self.n_teams):
                if self.team_transit[m] < 0:
                    c = int(self.team_loc[m])
                    pos, var = self.eng.test(c, TESTS_PER_TEAM, self.enrich)
                    res.append((m, c, TESTS_PER_TEAM, pos, var))
                    if var and self.first_detect is None:
                        self.first_detect = t + 1                 # result known the next day
            self.results.append(res)
            # sequencing confirmations due today become known tomorrow
            if self.variant and t < IMPORT_DAYS:
                k = self.rng_import.poisson(IMPORT_MEAN)
                if self.import_airport_share >= 1.0:              # the registered pilot: airport counties only
                    for c in self.rng_import.choice(imp_counties, size=k):
                        self.eng.import_exposed(int(c), 1, strain=1)
                else:
                    popw = np.asarray(self.region.pop, float)
                    popw = popw / popw.sum()
                    for _ in range(k):
                        if self.rng_import.random() < self.import_airport_share:
                            c = self.rng_import.choice(imp_counties)
                        else:                                     # domestic travel: counties by population
                            c = self.rng_import.choice(self.n, p=popw)
                        self.eng.import_exposed(int(c), 1, strain=1)
            self.eng.alert = self.alert_left > 0
            self.budget_used += float((self.alert_left > 0).sum())
            self._transmit(t)
            self.alert_left = np.maximum(self.alert_left - 1, 0)
            self.var_hist.append(float(self.var_inf.sum()))
            for item in [q for q in self.seq_queue if q[0] == t]:
                self.seq_confirmed[item[1]] += item[2]
                self.seq_events.append(item)
                if self.first_detect is None:
                    self.first_detect = t + 1
            if log is not None:
                log(self, t)
        return self.result()

    def _apply_alerts(self, t, raise_, lift):
        true_var = self.eng.infectious_by_home()[1] + np.bincount(self.eng.h, weights=self.eng.E[1], minlength=self.n)
        for c in sorted(set(int(x) for x in (lift or []))):
            if 0 <= c < self.n:
                self.alert_left[c] = 0
        for c in sorted(set(int(x) for x in (raise_ or []))):
            if not 0 <= c < self.n:
                continue
            committed = float(self.alert_left.sum())
            if self.budget - self.budget_used - committed >= ALERT_LEN - self.alert_left[c]:
                self.alert_left[c] = ALERT_LEN
                self.alerts_raised.append((t, c))
                if true_var[c] < 1:
                    self.false_alerts += 1

    def budget_left(self) -> float:
        return max(0.0, self.budget - self.budget_used - float(self.alert_left.sum()))

    def result(self) -> dict:
        return {"variant_infections": float(self.var_inf.sum()), "variant_by_day": self.var_hist,
                "resident_infections": float(self.res_inf.sum()),
                "all_infections": float(self.var_inf.sum() + self.res_inf.sum()),
                "first_detection_day": self.first_detect, "alerts": len(self.alerts_raised),
                "alert_days_used": self.budget_used, "alert_budget": self.budget, "false_alerts": self.false_alerts,
                "tests": int(sum(r[2] for day in self.results for r in day)),
                "positives": int(sum(r[3] for day in self.results for r in day)),
                "variant_positives": int(sum(r[4] for day in self.results for r in day)),
                "sequenced_confirmed": int(self.seq_confirmed.sum()),
                "imported": int(self.eng.new_inf_import),
                "backlog_events": len(self.reporter.backlog_events)}

    # ------------------------------------------------------------------------------------------------ views
    def county_view(self, c: int) -> dict:
        """what county c knows at the start of the current day (end of the previous day)"""
        pub = self.published()
        pop = float(self.region.pop[c])
        w7 = pub[-7:, c].sum() if len(pub) >= 7 else pub[:, c].sum()
        w7p = pub[-14:-7, c].sum() if len(pub) >= 14 else 0.0
        tests7 = pos7 = var7 = 0
        last = None
        for day in self.results[-7:]:
            for (m, cc, n_, pos, var) in day:
                if cc == c:
                    tests7 += n_
                    pos7 += pos
                    var7 += var
        if self.results:
            last = [(m, n_, pos, var) for (m, cc, n_, pos, var) in self.results[-1] if cc == c]
        ww = None
        if c in self.ww and len(self.ww[c]) >= 4:
            s = self.ww[c]
            recent = (s[-1][1] + s[-2][1]) / 2
            before = (s[-3][1] + s[-4][1]) / 2
            ww = {"change_pct": int(round(100 * (recent - before) / max(before, 1e-9))), "level": recent}
        return {"county": c, "pop": pop, "rep7_per100k": 1e5 * w7 / pop, "rep7_prev_per100k": 1e5 * w7p / pop,
                "tests7": tests7, "pos7": pos7, "var7": var7, "last_results": last, "wastewater": ww,
                "seq_confirmed": int(self.seq_confirmed[c]), "alert_days_left": int(self.alert_left[c]),
                "teams_here": [int(m) for m in range(self.n_teams) if self.team_loc[m] == c],
                "partners": [int(x) for x in self.region.partners[c]]}
