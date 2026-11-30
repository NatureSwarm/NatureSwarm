"""Designs for PandemicEnv outbreak testing (registration: registrations/prereg_pandemic_pilot.md).

Rules (no language model): none; thresholds (CDC community transmission level "high": 100 or more reported cases per
100,000 a week or 10% positivity; teams move greedily to the partner county with the highest positivity, else
incidence); ears (CDC EARS C2 on each county's daily reports, Hutwagner et al. 2003; same greedy team rule); oracle
(sees true variant infections; a reference, not a bound).

Language-model designs (anonymised prompts: counties C1..CN, "a respiratory virus"):
  coordinator  the state health department reads every county's view and orders every team move and alert (one call a
               day; reply budget 700 + 40 tokens per county, at most 8,000)
  board        each active county decides from a shared board of its six commuting partners' views of yesterday
  swarm        NatureSwarm: each active county decides from dated records, each naming the county that reported it,
               relayed each evening by its six commuting partners (records older than 4 days fade), and from a shared
               map of where teams tested in the last 7 days and what they found (stigmergy)
A county is active (calls the model) when it holds a team or a team result, its wastewater rose by 25% or more, its
reported cases reached the thresholds rule's level, or it has seen a new-variant result; otherwise it keeps its teams
and its alert status.
"""
from __future__ import annotations

import re

import numpy as np

HIGH_INC, HIGH_POS = 100.0, 0.10
MOVE_GAIN = 1.2            # greedy rules move a team only to a county scoring at least 1.2 times its own
WW_RISE = 25
FADE = 4
SHOW = 15


# ------------------------------------------------------------------------------------------------ helpers
def _score_inc(v):
    if v["tests7"] > 0:
        return v["pos7"] / v["tests7"] + 1e-6 * v["rep7_per100k"]
    return 1e-3 * v["rep7_per100k"]


def _greedy_teams(task, views, score):
    """each team: the best of its county and its partners by score (ties: stay), at most one team per county"""
    moves, taken = {}, set()
    order = sorted(range(task.n_teams), key=lambda m: -score(views[int(task.team_loc[m])]))
    for m in order:
        here = int(task.team_loc[m])
        cands = [here] + [int(x) for x in task.region.partners[here]]
        cands = [c for c in cands if c not in taken] or [here]
        best = max(cands, key=lambda c: (score(views[c]), c == here))
        if best != here and score(views[best]) < MOVE_GAIN * score(views[here]) + 1e-12:
            best = here
        taken.add(best)
        if best != here:
            moves[m] = best
    return moves


def _views(task):
    return [task.county_view(c) for c in range(task.n)]


class NoAction:
    name = "none"

    def decide(self, task, t):
        return {}, [], []


class Thresholds:
    name = "thresholds"

    def decide(self, task, t):
        v = _views(task)
        high = [c for c in range(task.n) if v[c]["rep7_per100k"] >= HIGH_INC
                or (v[c]["tests7"] >= 50 and v[c]["pos7"] / v[c]["tests7"] >= HIGH_POS)]
        high = [c for c in sorted(high, key=lambda c: -v[c]["rep7_per100k"]) if task.alert_left[c] == 0]
        return _greedy_teams(task, v, _score_inc), high, []


class Ears:
    name = "ears"

    def __init__(self):
        self.c2 = None

    def _c2(self, task):
        pub = task.published()
        if len(pub) < 10:
            return np.zeros(task.n)
        x = pub[-1]
        base = pub[-9:-2]                       # days t-9 .. t-3 relative to the last published day (lag 2)
        mu, sd = base.mean(0), base.std(0, ddof=1)
        z = (x - mu) / np.maximum(sd, 0.5)
        return np.where(x >= 3, z, 0.0)

    def decide(self, task, t):
        z = self._c2(task)
        v = _views(task)
        for c in range(task.n):
            v[c]["_c2"] = z[c]
        alarm = [c for c in np.argsort(-z) if z[c] > 3 and task.alert_left[c] == 0]
        return _greedy_teams(task, v, lambda x: x["_c2"] + 1e-3 * _score_inc(x)), [int(c) for c in alarm], []


class Oracle:
    name = "oracle"

    def decide(self, task, t):
        e = task.eng
        var = e.infectious_by_home()[1] + np.bincount(e.h, weights=e.E[1], minlength=task.n)
        prev = var / np.maximum(np.asarray(task.region.pop, float), 1)
        v = [{"_p": prev[c]} for c in range(task.n)]
        moves = _greedy_teams(task, v, lambda x: x["_p"])
        # the budget is paced: at most K counties under alert at once (K = budget / 60 days), always the K with most
        # variant infections; alerts elsewhere are lifted so that their days return to the budget
        K = max(1, int(task.budget // task.days))
        top = [int(c) for c in np.argsort(-var)[:K] if var[c] >= 1]
        raise_ = [c for c in top if task.alert_left[c] <= 1]
        lift = [int(c) for c in range(task.n) if task.alert_left[c] > 0 and c not in top]
        return moves, raise_, lift


class Detect:
    """A competent program that uses only what counties observe: teams move towards partner counties with variant
    findings, rising wastewater or high positivity; alerts go to counties with variant evidence (team positives in the
    last 7 days or sequencing confirmations), then to their largest commuting partners, paced like the oracle
    (at most budget / 60 counties at once). Added after the pilot as a strong baseline for the main study."""
    name = "detect"

    def decide(self, task, t):
        v = _views(task)

        def score(x):
            ww = (x["wastewater"] or {}).get("change_pct", 0)
            return 10.0 * x["var7"] + 2.0 * (x["seq_confirmed"] > 0) + 0.01 * max(ww, 0) + _score_inc(x)
        moves = _greedy_teams(task, v, score)
        K = max(1, int(task.budget // task.days))
        ev = [c for c in range(task.n) if v[c]["var7"] or v[c]["seq_confirmed"]]
        ev.sort(key=lambda c: -(v[c]["var7"] + v[c]["seq_confirmed"]))
        targets = list(ev)
        for c in ev:
            for q in v[c]["partners"][:2]:
                if q not in targets:
                    targets.append(int(q))
        top = targets[:K]
        raise_ = [c for c in top if task.alert_left[c] <= 1]
        lift = [int(c) for c in range(task.n) if task.alert_left[c] > 0 and c not in top]
        return moves, raise_, lift


class Eva:
    """A central allocator after Eva, the system that targeted scarce COVID-19 tests at the Greek border (Bastani et
    al. 2021, Nature 599:108): empirical-Bayes estimates of each type's prevalence from the last 14 days of test
    results (a Beta prior fitted by the method of moments over the types, then the posterior), prior widening, and an
    optimistic Gittins index for each type; tests go to the types with the highest index. Here a type is a county, a
    batch of tests is one team-day (200 tests), and the estimated quantity is the share of a team's tests that are
    positive for the variant. Eva's limits (arrivals of a type, port budgets) become the task's: one team per county,
    as for the other programs, and a team works in its county or moves to a commuting partner (it does not test on
    the day it moves). Results arrive the next day, so no test is pending when a decision is made and Eva's
    pseudo-updates for pending tests have nothing to act on. Eva's grey-listing (stricter measures for origins whose
    estimated prevalence passed a cutoff) becomes the alert: counties with tests of their own whose estimate is at or
    above the cutoff, highest first, paced like the oracle. It uses team test results only, as Eva used only its own
    tests. Registration: registrations/prereg_pandemic_P4.md."""
    name = "eva"
    WINDOW = 14            # days of test results used (Eva: the past 14 days)

    def __init__(self, widen=0.25, gamma=0.9, cutoff=0.0001):     # set on the development region (dev4)
        self.widen, self.gamma, self.cutoff = widen, gamma, cutoff

    def posterior(self, task):
        """Eva, Subroutine 1: Beta prior by the method of moments over the counties tested, then the posterior"""
        P, N = np.zeros(task.n), np.zeros(task.n)
        for day in task.results[-self.WINDOW:]:
            for (_m, c, n_, _pos, var) in day:
                N[c] += n_
                P[c] += var
        ok = N >= 2
        a0 = b0 = None
        if ok.any():
            m1 = float(np.mean(P[ok] / N[ok]))
            m2 = float(np.mean(P[ok] * (P[ok] - 1) / (N[ok] * (N[ok] - 1))))
            if m1 > 0 and m2 > m1 * m1 and m1 > m2:
                a0 = m1 * (m1 - m2) / (m2 - m1 * m1)
                b0 = a0 * (1 - m1) / m1
        if a0 is None:
            # no positives yet, or too few to fit the two moments (a case Eva did not meet): a prior worth one
            # team-day of tests, centred on the pooled rate (with half a pseudo-positive)
            p0 = (P.sum() + 0.5) / (N.sum() + 1.0)
            a0, b0 = 200.0 * p0, 200.0 * (1 - p0)
        return a0 + P, b0 + (N - P), N

    def index(self, a, b):
        """optimistic Gittins index with a one-step lookahead (Eva, equation 6; Gutin and Farias 2016)"""
        from scipy.special import betainc
        a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
        mu, lo, hi = a / (a + b), np.zeros_like(a), np.ones_like(a)
        for _ in range(48):
            x = (lo + hi) / 2
            g = mu * (1 - self.gamma * betainc(a + 1, b, x)) + self.gamma * x * (1 - betainc(a, b, x)) - x
            lo, hi = np.where(g > 0, x, lo), np.where(g > 0, hi, x)
        return (lo + hi) / 2

    def decide(self, task, t):
        a, b, N = self.posterior(task)
        mean = a / (a + b)
        idx = self.index(self.widen * a, self.widen * b)             # prior widening, then the index
        moves = _greedy_teams(task, [{"_i": float(idx[c])} for c in range(task.n)], lambda x: x["_i"])
        K = max(1, int(task.budget // task.days))
        cand = [int(c) for c in np.argsort(-mean) if N[c] > 0 and mean[c] >= self.cutoff][:K]
        raise_ = [c for c in cand if task.alert_left[c] <= 1]
        lift = [int(c) for c in range(task.n) if task.alert_left[c] > 0 and c not in cand]
        return moves, raise_, lift


RULES = {"none": NoAction, "thresholds": Thresholds, "ears": Ears, "oracle": Oracle}
RULES_MAIN = dict(RULES, detect=Detect, eva=Eva)  # the main study adds the detection program; P4 adds the Eva-style allocator

# ------------------------------------------------------------------------------------------------ language models
FORMAT = ("Think briefly (at most four short sentences). Then write the requested lines, each on its own line, "
          "exactly in the form shown.")


def _cname(c):
    return f"C{c + 1}"


def _fmt_view(v, own=False):
    s = (f"cases {v['rep7_per100k']:.0f} per 100,000 in the last 7 days "
         f"({_change(v['rep7_per100k'], v['rep7_prev_per100k'])} on the week before)")
    if v["tests7"]:
        s += f"; team tests in the last 7 days {v['tests7']:,}, positive {v['pos7']}, new variant {v['var7']}"
    if v["wastewater"] is not None:
        s += f"; wastewater {v['wastewater']['change_pct']:+d}% on the week before"
    if v["seq_confirmed"]:
        s += f"; new variant confirmed by sequencing: {v['seq_confirmed']} cases so far"
    if v["alert_days_left"]:
        s += f"; alert on, {v['alert_days_left']} days left"
    return s


def _change(a, b):
    if b <= 0:
        return "new" if a > 0 else "no change"
    return f"{100 * (a - b) / b:+.0f}%"


SYSTEM_COUNTY = (
    "You are the public-health officer of county {me} in a region of {n} counties linked by daily commuting. A "
    "respiratory virus circulates. A new variant that spreads about one and a half times as fast may be arriving through "
    "counties with large airports. Routine case reports cannot tell the variant apart; your mobile testing teams can "
    "(each tests 200 residents a day; positives are typed for the variant; results arrive the next day), and sequencing "
    "confirms a few variant cases about two weeks after they are reported. Each day you decide, for each testing team "
    "in your county, where it works tomorrow (stay, or move to one of your commuting partners; a team that moves does "
    "not test that day), and whether to raise a local alert (14 days of faster testing and contact tracing, which cuts "
    "the onward spread of detected cases) or lift one. Alert days come from one budget shared by the whole region. "
    "The goal: as few infections with the new variant in the region by day {days} as possible.")

SYSTEM_STATE = (
    "You are the state health department of a region of {n} counties linked by daily commuting. A respiratory virus "
    "circulates. A new variant that spreads about one and a half times as fast may be arriving through counties with "
    "large airports. Routine case reports cannot tell the variant apart; the region's mobile testing teams can (each "
    "tests 200 residents a day where it is; positives are typed for the variant; results arrive the next day), and "
    "sequencing confirms a few variant cases about two weeks after they are reported. Each day you decide, for every "
    "team, where it works tomorrow (stay, or move to one of its county's commuting partners; a team that moves does not "
    "test that day), and in which counties to raise a local alert (14 days of faster testing and contact tracing, which "
    "cuts the onward spread of detected cases) or lift one. Alert days come from a limited budget. The goal: as few "
    "infections with the new variant in the region by day {days} as possible.")


def _parse_county(text, teams, partners):
    moves = {}
    for m in re.finditer(r"TEAM\s+T(\d+)\s+(STAY|TO\s+C(\d+))", text, flags=re.I):
        k = int(m.group(1)) - 1
        if k in teams and m.group(3):
            dest = int(m.group(3)) - 1
            if dest in partners:
                moves[k] = dest
    a = re.findall(r"ALERT\s+(RAISE|LIFT|KEEP)", text, flags=re.I)
    act = a[-1].upper() if a else "KEEP"
    return moves, act


def _parse_state(text, n, n_teams):
    moves, raise_, lift = {}, [], []
    for m in re.finditer(r"TEAM\s+T(\d+)\s+(STAY|TO\s+C(\d+))", text, flags=re.I):
        k = int(m.group(1)) - 1
        if 0 <= k < n_teams and m.group(3):
            moves[k] = int(m.group(3)) - 1
    for m in re.finditer(r"ALERT\s+C(\d+)\s+(RAISE|LIFT)", text, flags=re.I):
        c = int(m.group(1)) - 1
        if 0 <= c < n:
            (raise_ if m.group(2).upper() == "RAISE" else lift).append(c)
    return moves, raise_, lift


class _County:
    """shared machinery of the decentralized designs"""

    def __init__(self, calls):
        self.calls = calls
        self.seen_variant = set()

    def active(self, task, v, c, extra_variant=False):
        return bool(v["teams_here"] or v["last_results"] or (v["wastewater"] and v["wastewater"]["change_pct"] >= WW_RISE)
                    or v["rep7_per100k"] >= HIGH_INC or v["var7"] or v["seq_confirmed"] or extra_variant)

    def own_block(self, task, v, t):
        c = v["county"]
        lines = [f"Day {t} of {task.days}. Your county {_cname(c)} (population {v['pop']:,.0f}): {_fmt_view(v, True)}."]
        if v["teams_here"]:
            for m in v["teams_here"]:
                r = [x for x in (v["last_results"] or []) if x[0] == m]
                res = (f"yesterday {r[0][1]} tests, {r[0][2]} positive, {r[0][3]} new variant" if r
                       else "arrived today, no results yet")
                lines.append(f"Team T{m + 1} is in your county ({res}).")
        else:
            lines.append("No testing team is in your county.")
        lines.append(f"Region alert budget left: {task.budget_left():.0f} county-days.")
        if getattr(task, "airports_public", False):
            lines.append("Counties with a large airport: " + ", ".join(
                _cname(int(c)) for c in np.nonzero(np.asarray(task.region.airport))[0]) + ".")
        part = ", ".join(f"{_cname(p)} ({task.region.pop[p]:,.0f} people)" for p in v["partners"])
        lines.append(f"Your commuting partners: {part}.")
        return lines

    def ask(self, task, t, jobs_info):
        """jobs_info: [(county, prompt)] -> decisions"""
        jobs = [(t, c, SYSTEM_COUNTY.format(me=_cname(c), n=task.n, days=task.days), u, 300) for c, u in jobs_info]
        replies = self.calls.run(jobs)
        moves, raise_, lift = {}, [], []
        for (c, _), text in zip(jobs_info, replies):
            v_teams = [m for m in range(task.n_teams) if task.team_loc[m] == c]
            mv, act = _parse_county(text, set(v_teams), set(int(x) for x in task.region.partners[c]))
            moves.update(mv)
            if act == "RAISE":
                raise_.append(c)
            elif act == "LIFT":
                lift.append(c)
        return moves, raise_, lift

    @staticmethod
    def instructions(v):
        lines = []
        for m in v["teams_here"]:
            lines.append(f"TEAM T{m + 1} STAY   or   TEAM T{m + 1} TO C<partner number>")
        lines.append("ALERT RAISE   or   ALERT LIFT   or   ALERT KEEP")
        return "Reply with these lines:\n" + "\n".join(lines) + "\n" + FORMAT


class Board(_County):
    name = "board"

    def decide(self, task, t):
        views = _views(task)
        jobs = []
        for c in range(task.n):
            v = views[c]
            near_var = any(views[p]["var7"] or views[p]["seq_confirmed"] for p in v["partners"])
            if not self.active(task, v, c, near_var):
                continue
            lines = self.own_block(task, v, t)
            lines.append("Shared board (yesterday's reports of your commuting partners):")
            for p in v["partners"]:
                lines.append(f"- {_cname(p)}: {_fmt_view(views[p])}.")
            jobs.append((c, "\n".join(lines) + "\n\n" + self.instructions(v)))
        return self.ask(task, t, jobs)


class Swarm(_County):
    """NatureSwarm in PandemicEnv. With task.swarm_gate (development round 2; amendment to the main registration), an
    alert takes effect only on first-hand evidence, as honeybee scouts recruit only to sites they have inspected: the
    county's own team found the variant in the last 7 days or sequencing confirmed it there; or on a quorum, at least two
    commuting partners whose own first-hand findings reached the county as records."""
    name = "swarm"
    QUORUM = 2

    def _evidence(self, task, views, c):
        own = views[c]["var7"] > 0 or views[c]["seq_confirmed"] > 0
        rec = self.records[c] if self.records else {}
        partners = set(int(p) for p in task.region.partners[c])
        quorum = sum(1 for s, r in rec.items() if s in partners and r[2] > 0)
        return own, quorum

    def __init__(self, calls):
        super().__init__(calls)
        self.records: list = []          # per county: {source: (day, text, variant_count)}

    def _relay(self, task, views, t):
        if not self.records:
            self.records = [dict() for _ in range(task.n)]
        own = {c: (t - 1, _fmt_view(views[c]), views[c]["var7"] + views[c]["seq_confirmed"]) for c in range(task.n)}
        new = []
        for c in range(task.n):
            rec = dict(self.records[c])
            rec[c] = own[c]
            for p in task.region.partners[c]:
                for src, r in self.records[int(p)].items():
                    if src not in rec or rec[src][0] < r[0]:
                        rec[src] = r
                p = int(p)
                if p not in rec or rec[p][0] < own[p][0]:
                    rec[p] = own[p]
            new.append({s: r for s, r in rec.items() if t - 1 - r[0] <= FADE})
        self.records = new

    def _testing_map(self, task):
        agg = {}
        for day in task.results[-7:]:
            for (m, c, n_, pos, var) in day:
                a = agg.setdefault(c, [0, 0, 0])
                a[0] += n_
                a[1] += pos
                a[2] += var
        return agg

    def decide(self, task, t):
        views = _views(task)
        self._relay(task, views, t)
        tmap = self._testing_map(task)
        jobs = []
        for c in range(task.n):
            v = views[c]
            rec = {s: r for s, r in self.records[c].items() if s != c}
            heard_var = any(r[2] > 0 for r in rec.values())
            if not self.active(task, v, c, heard_var):
                continue
            lines = self.own_block(task, v, t)
            show = sorted(rec.items(), key=lambda kv: (-(kv[1][2] > 0), -kv[1][0], kv[0]))[:SHOW]
            if show:
                lines.append("Records relayed by your commuting partners (each names the county that reported it and "
                             "the day):")
                for s, (d, txt, _) in show:
                    lines.append(f"- {_cname(s)}, day {max(d, 0)}: {txt}.")
            if tmap:
                lines.append("Shared testing map (where teams tested in the last 7 days and what they found): "
                             + "; ".join(f"{_cname(k)} {a[0]:,} tests, {a[1]} positive, {a[2]} new variant"
                                         for k, a in sorted(tmap.items(), key=lambda kv: (-kv[1][2], -kv[1][1]))[:SHOW])
                             + ".")
            if getattr(task, "swarm_gate", False):
                own, quorum = self._evidence(task, views, c)
                lines.append("Alert rule: your alert takes effect only if your own teams or sequencing found the new "
                             "variant in your county, or if at least two of your commuting partners have reported finding "
                             f"it themselves (now: own evidence {'yes' if own else 'no'}; partners reporting it {quorum}).")
            jobs.append((c, "\n".join(lines) + "\n\n" + self.instructions(v)))
        moves, raise_, lift = self.ask(task, t, jobs)
        if getattr(task, "swarm_gate", False):
            ok = []
            for c in raise_:
                own, quorum = self._evidence(task, views, c)
                if own or quorum >= self.QUORUM:
                    ok.append(c)
            raise_ = ok
        return moves, raise_, lift


class Swarm2(Swarm):
    """NatureSwarm in PandemicEnv, second version (developed on the development region only; registration to follow).
    The parts are those of NatureSwarm elsewhere in the paper:
    - records: each county keeps its own record and merges it with its commuting partners' each day; a report fades
      after FADE days (as in the first version);
    - first-hand reports: an alert takes effect only where the county's own teams or sequencing found the variant;
    - recruitment: a county with a first-hand finding names its `recruit` strongest commuting partners, and those
      counties may alert on that report (a scout that has inspected a site recruits nest-mates to it); `quorum` > 0
      also admits a county when that many partners have first-hand findings (the first version: 2);
    - stigmergy: the shared testing map removes options. A team is not offered a partner county that already holds a
      team or has one on its way, nor one tested in the last 7 days without a variant finding; a partner with a
      first-hand finding may take a second team (`second`). Two teams sent to one county on the same day: the first
      goes, the other stays."""
    name = "swarm2"

    def __init__(self, calls, recruit=2, quorum=0, stigmergy=True, second=True, sweep=0, hop=False, auto=False):
        super().__init__(calls)
        self.recruit, self.quorum, self.stigmergy, self.second = recruit, quorum, stigmergy, second
        # hop (development round 3): a called county passes the call on to its strongest commuting partner, which may
        # then alert as well (a recruit that has been called recruits in turn); the caller's report must have reached
        # that partner's record, which takes two days of relay
        self.hop = hop
        # auto (development round 4): the evidence mechanism itself raises the alert of every county it admits (own
        # finding or a call), as a quorum commits a swarm without any member deliberating; the model then decides
        # only where a county's teams go, so only counties that hold a team call the model
        self.auto = auto
        # sweep (development switch): a team that has tested its county for `sweep` team-days in the last 7 without a
        # variant finding moves on to one of the offered counties (a searched cell is not searched again); the model
        # chooses which, and if it names none the team goes to the offered county with the fewest tests on the map
        self.sweep = sweep

    def _evidence2(self, task, views, c):
        own = views[c]["var7"] > 0 or views[c]["seq_confirmed"] > 0
        rec = self.records[c] if self.records else {}
        callers = sorted(s for s, r in rec.items() if s != c and r[2] > 0
                         and c in [int(x) for x in task.region.partners[s][:self.recruit]])
        if self.hop and not callers:
            callers = sorted(s for s, r in rec.items() if s != c and r[2] > 0 and any(
                int(q) != c and len(task.region.partners[int(q)]) and int(task.region.partners[int(q)][0]) == c
                for q in task.region.partners[s][:self.recruit]))
        partners = set(int(p) for p in task.region.partners[c])
        quorum = sum(1 for s, r in rec.items() if s in partners and r[2] > 0)
        return own, callers, quorum

    def _eligible(self, own, callers, quorum):
        return bool(own or callers or (self.quorum and quorum >= self.quorum))

    def decide(self, task, t):
        views = _views(task)
        self._relay(task, views, t)
        tmap = self._testing_map(task)
        at = {}
        for m in range(task.n_teams):
            at[int(task.team_loc[m])] = at.get(int(task.team_loc[m]), 0) + 1
        jobs, offered, leave, fewest = [], {}, {}, {}
        for c in range(task.n):
            v = views[c]
            rec = {s: r for s, r in self.records[c].items() if s != c}
            own, callers, quorum = self._evidence2(task, views, c)
            heard_var = any(r[2] > 0 for r in rec.values())
            if not (self.active(task, v, c, heard_var) or callers):
                continue
            if self.auto and not v["teams_here"]:
                continue
            lines = self.own_block(task, v, t)
            show = sorted(rec.items(), key=lambda kv: (-(kv[1][2] > 0), -kv[1][0], kv[0]))[:SHOW]
            if show:
                lines.append("Records relayed by your commuting partners (each names the county that reported it and "
                             "the day):")
                for s_, (d, txt, _) in show:
                    lines.append(f"- {_cname(s_)}, day {max(d, 0)}: {txt}.")
            if tmap:
                lines.append("Shared testing map (where teams tested in the last 7 days and what they found): "
                             + "; ".join(f"{_cname(k)} {a[0]:,} tests, {a[1]} positive, {a[2]} new variant"
                                         for k, a in sorted(tmap.items(), key=lambda kv: (-kv[1][2], -kv[1][1]))[:SHOW])
                             + ".")
            # stigmergy: the options the record gives a team
            dest = [int(q) for q in v["partners"]]
            if self.stigmergy:
                ok = []
                for q in dest:
                    found = bool(rec.get(q, (0, "", 0))[2] > 0 or tmap.get(q, [0, 0, 0])[2] > 0)
                    if at.get(q, 0) == 0 and not (tmap.get(q, [0, 0, 0])[0] >= 200 and not found):
                        ok.append(q)
                    elif self.second and found and at.get(q, 0) < 2:
                        ok.append(q)
                dest = ok
            offered[c] = set(dest)
            leave[c] = bool(self.sweep and dest and v["teams_here"] and not own
                            and tmap.get(c, [0, 0, 0])[0] >= 200 * self.sweep and tmap.get(c, [0, 0, 0])[2] == 0)
            fewest[c] = min(dest, key=lambda q: (tmap.get(q, [0, 0, 0])[0], q)) if dest else None
            who = "; called by " + ", ".join(_cname(x) for x in callers) if callers else ""
            rule = ("Alert rule: your alert takes effect only if your own teams or sequencing found the new variant in "
                    "your county, or if a county that found it itself calls you as one of its "
                    f"{'two' if self.recruit == 2 else self.recruit} strongest commuting partners")
            if self.hop:
                rule += ", or if a county called in that way passes the call on to you as its strongest commuting partner"
            if self.quorum:
                rule += f", or if at least {self.quorum} of your commuting partners have found it themselves"
            lines.append(rule + f" (now: own finding {'yes' if own else 'no'}{who}"
                         + (f"; partners with findings {quorum}" if self.quorum else "") + ").")
            if self.auto:
                lines.append("Alerts are raised by this rule itself as soon as it is met; you decide only where your "
                             "teams go.")
            if v["teams_here"]:
                lines.append("A team may move only to: " + (", ".join(_cname(q) for q in dest) if dest else "nowhere today")
                             + " (partners that hold no team and were not tested in the last 7 days without a finding, "
                             "or a partner with a finding that needs a second team)." if self.stigmergy else
                             "A team may move to any of your commuting partners.")
                if leave[c]:
                    lines.append("Your teams have tested this county for several days without finding the variant: each "
                                 "team now moves on to one of the counties above.")
            jobs.append((c, "\n".join(lines) + "\n\n" + self.instructions(v)))
        # ask, with each county's moves limited to the options its record gave it
        reqs = [(t, c, SYSTEM_COUNTY.format(me=_cname(c), n=task.n, days=task.days), u, 300) for c, u in jobs]
        replies = self.calls.run(reqs)
        moves, raise_, lift, incoming = {}, [], [], {}
        for (c, _), text in zip(jobs, replies):
            teams = set(m for m in range(task.n_teams) if task.team_loc[m] == c)
            mv, act = _parse_county(text, teams, offered[c])
            if leave.get(c):
                for m in teams:
                    mv.setdefault(m, fewest[c])
            for m, q in sorted(mv.items()):
                cap = 2 if (self.second and (tmap.get(q, [0, 0, 0])[2] > 0)) else 1
                if not self.stigmergy or at.get(q, 0) + incoming.get(q, 0) < cap:
                    moves[m] = q
                    incoming[q] = incoming.get(q, 0) + 1
            if self.auto:
                continue
            if act == "RAISE":
                own, callers, quorum = self._evidence2(task, views, c)
                if self._eligible(own, callers, quorum):
                    raise_.append(c)
            elif act == "LIFT":
                lift.append(c)
        if self.auto:
            for c in range(task.n):
                if task.alert_left[c] == 0 and self._eligible(*self._evidence2(task, views, c)):
                    raise_.append(c)
        return moves, raise_, lift


class Coordinator:
    name = "coordinator"

    def __init__(self, calls):
        self.calls = calls

    def decide(self, task, t):
        views = _views(task)
        lines = [f"Day {t} of {task.days}. Alert budget left: {task.budget_left():.0f} county-days."]
        if getattr(task, "airports_public", False):
            lines.append("Counties with a large airport: " + ", ".join(
                _cname(int(c)) for c in np.nonzero(np.asarray(task.region.airport))[0]) + ".")
        lines.append("Counties (population; commuting partners; yesterday's view):")
        for c in range(task.n):
            v = views[c]
            part = ",".join(_cname(p) for p in v["partners"])
            lines.append(f"- {_cname(c)} ({v['pop']:,.0f}; partners {part}): {_fmt_view(v)}.")
        lines.append("Teams:")
        for m in range(task.n_teams):
            c = int(task.team_loc[m])
            r = [x for x in (task.results[-1] if task.results else []) if x[0] == m]
            res = f"yesterday {r[0][2]} tests, {r[0][3]} positive, {r[0][4]} new variant" if r else "no results yet"
            lines.append(f"- T{m + 1} in {_cname(c)} ({res})")
        lines += self.rule_lines(task, views)
        instr = ("Reply with one line per team, TEAM T<k> STAY or TEAM T<k> TO C<partner of its county>, and one line "
                 "per county whose alert you change, ALERT C<j> RAISE or ALERT C<j> LIFT.\n" + FORMAT)
        mx = min(8000, 700 + 40 * task.n)
        text = self.calls.run([(t, -1, SYSTEM_STATE.format(n=task.n, days=task.days), "\n".join(lines) + "\n\n" + instr,
                                mx)])[0]
        return self.gate(task, views, *_parse_state(text, task.n, task.n_teams))

    def rule_lines(self, task, views):
        return []

    def gate(self, task, views, moves, raise_, lift):
        return moves, raise_, lift


class GatedCoordinator(Coordinator):
    """P3 (registrations/prereg_pandemic_P3.md): the state coordinator with NatureSwarm's evidence rule. An alert takes
    effect only where the county's own teams found the variant in the last 7 days or sequencing confirmed it there, or
    where at least two of its commuting partners have such a finding; alerts that fail the rule are dropped. The
    coordinator sees every county's findings on the day they are known (no relay)."""
    name = "coordinator_gate"
    QUORUM = Swarm.QUORUM

    def eligible(self, task, views):
        first_hand = [v["var7"] > 0 or v["seq_confirmed"] > 0 for v in views]
        return [c for c in range(task.n) if first_hand[c]
                or sum(1 for p in task.region.partners[c] if first_hand[int(p)]) >= self.QUORUM]

    def rule_lines(self, task, views):
        ok = self.eligible(task, views)
        return ["Alert rule: an alert takes effect only in a county whose own teams or sequencing found the new variant, "
                "or in a county where at least two of its commuting partners found it themselves. Counties where an "
                "alert would take effect now: " + (", ".join(_cname(c) for c in ok) if ok else "none yet") + "."]

    def gate(self, task, views, moves, raise_, lift):
        ok = set(self.eligible(task, views))
        return moves, [c for c in raise_ if c in ok], lift


LLM = {"coordinator": Coordinator, "board": Board, "swarm": Swarm, "coordinator_gate": GatedCoordinator,
       "swarm2": Swarm2}


def make(name, calls=None):
    if name in RULES_MAIN:
        return RULES_MAIN[name]()
    return LLM[name](calls)
