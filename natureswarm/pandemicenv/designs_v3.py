"""NatureSwarm in PandemicEnv, third version (development on the Houston region only; round 29).

Why: in the registered confirmation (P5, Dallas) the second version averted more of the variant than state coordinators
but less of all infections, and with 256 and 1,024 counties it used only 35% to 59% of the shared alert budget. The
rules-only sweeps of round 26 (scripts/pandemic_dev_sweep9.py) showed that general alerts raised by response thresholds
can spend the unused budget, but a fixed threshold either fires on noise or costs the variant. The author asked for a
design in which the county's model has to judge (round 26, P-0): the threshold only decides when a county is asked.

Swarm3 = the confirmed second version (Swarm2 with recruit=2, auto=True, hop=True: the evidence mechanism raises the
variant alerts and the model moves the teams), plus a division of labour for general alerts:
- each county draws a response threshold once per episode, theta_c = level x exp(spread x z), in reported cases per
  100,000 over the last 7 days (as workers differ in their thresholds);
- variant alerts keep priority: general alerts are considered only while the budget left exceeds a reserve that falls
  with the days left (reserve x budget x days left / days);
- a county above its threshold, not under an alert, is a candidate. judge=True: the county's model reads its daily
  reports of the last 14 days (oldest first) with its own reporting notes (days whose reports were held and released at
  once), its teams' positive share, its wastewater trend and the budget, and answers GENERAL RAISE or GENERAL KEEP.
  judge=False (the ablation): every candidate raises, the strongest first, within the spare budget.
Nothing else changes; the registered designs in pandemicenv/designs.py are not edited.
"""
from __future__ import annotations

import re

import numpy as np

from . import designs as G
from .task import ALERT_LEN

SYSTEM_GENERAL = (
    "You are the public-health officer of county {me} in a region of {n} counties linked by daily commuting. A "
    "respiratory virus circulates, and a new variant that spreads faster may arrive. The region shares one budget of "
    "alert-days, and alerts against the new variant come first. You now decide whether to spend 14 alert-days on a "
    "general alert in your county: 14 days of faster testing and contact tracing for every reported case, which cuts the "
    "onward spread of detected cases of any strain. Spend them only where an outbreak is really growing. Reported "
    "numbers are noisy: counties publish fewer reports at weekends, and a backlog of held reports, released at once, "
    "makes cases jump without any change in the epidemic. The goal: as few infections in the region by day {days} as "
    "possible, with the new variant's alerts protected.")

FORMAT_G = ("Think briefly (at most four short sentences). Then write one line, exactly GENERAL RAISE or GENERAL KEEP.")
PAT = re.compile(r"GENERAL\s+(RAISE|KEEP)", re.I)


class Swarm3(G.Swarm2):
    name = "swarm3"

    def __init__(self, calls, level=25.0, spread=0.5, reserve=0.5, judge=True):
        super().__init__(calls, recruit=2, auto=True, hop=True)
        self.level, self.spread, self.reserve, self.judge = level, spread, reserve, judge
        self.theta = None
        self.general_log = []            # (day, county, rep7 per 100k, theta, decision) for the analysis

    def _notes(self, task, c, t):
        """the county's own reporting notes: hold-and-release backlogs released in the last 14 days"""
        out = []
        P = len(task.reporter.published)                 # index P is today (day t); P - 1 was published yesterday
        day = lambda i: t - P + i                        # noqa: E731  (reporter index -> task day)
        for (cc, k, L) in getattr(task.reporter, "backlog_events", []):
            if cc == c and P - 14 <= k + L <= P - 1:
                out.append(f"reports were held from day {day(k)} to day {day(k + L - 1)} and published together on "
                           f"day {day(k + L)}")
        return out

    def _prompt(self, task, v, c, t, spare):
        pub = np.asarray(task.published())
        daily = [int(round(x)) for x in pub[-14:, c]] if len(pub) else []
        lines = [f"Day {t} of {task.days}. Your county {G._cname(c)} (population {v['pop']:,.0f}).",
                 "Reported cases per day over the last 14 days (oldest first): "
                 + (", ".join(str(x) for x in daily) if daily else "none yet") + ".",
                 f"Reported cases per 100,000 in the last 7 days: {v['rep7_per100k']:.0f} "
                 f"(the 7 days before: {v['rep7_prev_per100k']:.0f})."]
        notes = self._notes(task, c, t)
        lines.append("Reporting notes: " + ("; ".join(notes) if notes else "no held reports were released in these "
                                                                          "14 days") + ".")
        if v["tests7"]:
            lines.append(f"Testing teams in your county in the last 7 days: {v['tests7']:,} tests, {v['pos7']} positive.")
        if v["wastewater"]:
            lines.append(f"Wastewater: {v['wastewater']['change_pct']:+d}% against the samples before.")
        near = sum(1 for p in v["partners"] if task.alert_left[int(p)] > 0)
        lines.append(f"Commuting partners under an alert now: {near} of {len(v['partners'])}.")
        lines.append(f"Region alert budget left: {task.budget_left():.0f} county-days, of which about {spare:.0f} are "
                     f"not kept for the new variant; {task.days - t} days left.")
        return "\n".join(lines) + "\n\n" + FORMAT_G

    def decide(self, task, t):
        moves, raise_, lift = super().decide(task, t)
        if self.theta is None:
            rng = np.random.default_rng(task.n * 7919 + 17)
            self.theta = self.level * np.exp(self.spread * rng.standard_normal(task.n))
        left = task.budget_left()
        reserve = self.reserve * task.budget * max(task.days - t, 0) / task.days
        spare = left - reserve - ALERT_LEN * len(raise_)
        if spare < ALERT_LEN:
            return moves, raise_, lift
        views = G._views(task)
        taken = set(raise_)
        cand = [c for c in range(task.n) if c not in taken and task.alert_left[c] == 0
                and views[c]["rep7_per100k"] >= self.theta[c]]
        cand.sort(key=lambda c: -views[c]["rep7_per100k"] / self.theta[c])
        cand = cand[:int(spare // ALERT_LEN)]
        if not cand:
            return moves, raise_, lift
        if self.judge:
            jobs = [(t, task.n + c, SYSTEM_GENERAL.format(me=G._cname(c), n=task.n, days=task.days),
                     self._prompt(task, views[c], c, t, spare), 300) for c in cand]
            replies = self.calls.run(jobs)
            for c, text in zip(cand, replies):
                m = PAT.findall(text or "")
                yes = bool(m) and m[-1].upper() == "RAISE"
                self.general_log.append((t, c, round(views[c]["rep7_per100k"], 1), round(float(self.theta[c]), 1),
                                         int(yes)))
                if yes:
                    raise_.append(c)
        else:
            for c in cand:
                self.general_log.append((t, c, round(views[c]["rep7_per100k"], 1), round(float(self.theta[c]), 1), 1))
                raise_.append(c)
        return moves, raise_, lift


class Swarm3Rules(Swarm3):
    """the ablation: the same candidates raise without asking the model"""
    name = "swarm3-rules"

    def __init__(self, calls, **kw):
        super().__init__(calls, judge=False, **kw)
