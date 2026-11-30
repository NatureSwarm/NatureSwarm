"""NatureSwarm in PandemicEnv, development round 13 (Houston region, development seeds only; not a registered test).

Why (gap analysis of round 12 and of the registered confirmation P5, experiments/pandemic/dev13_gap.md): with 256 and
1,024 counties the second version (Swarm2 with recruit=2, auto=True, hop=True) averts as much of the variant as the
detection program and spends only about a third of the shared alert budget, while state coordinators spend all of it
on counties with many cases and avert more of all infections. An alert cuts the onward spread of the documented cases
of its county, so what it buys grows with the county's absolute number of cases; the round-12 thresholds were in cases
per 100,000 and sent general alerts to small counties.

This module tests alert mechanisms without a language model first (team moves by the detection program's greedy rule,
the stand-in for the county models), so that variants cost nothing; the chosen mechanism is then run with the county
models moving the teams (class Swarm4, the same mechanism on top of Swarm2's model calls).

Mechanisms (each a switch; every variant tried is listed in scripts/pandemic_dev13_run.py and reported):
- variant alerts (kept from the second version): own finding, a call from a county with a finding (its `recruit`
  strongest commuting partners) and one hop;
- general alerts by load (`load`): a county without an alert raises a general alert when its reported cases of the last
  7 days, as a count, reach its response threshold theta x exp(spread x z_c) (z_c drawn once per episode, as workers
  differ in their thresholds);
- pacing (`pace`): theta is one number every county reads from the shared budget ledger, as honeybee foragers read
  the colony's nectar intake from the time they wait to unload. Each day, if fewer counties are under a general alert
  than the spare budget can keep (spare / days left), theta falls by the factor `step`; if more, it rises. The spare
  budget is what is left after a reserve for the variant (`reserve` x budget x days left / days);
- variant priority: variant alerts are raised first and may use the reserve; general alerts never do.
"""
from __future__ import annotations

import numpy as np

from . import designs as G
from .task import ALERT_LEN


def _detect_score(x):
    ww = (x["wastewater"] or {}).get("change_pct", 0)
    return 10.0 * x["var7"] + 2.0 * (x["seq_confirmed"] > 0) + 0.01 * max(ww, 0) + G._score_inc(x)


class _Alerts:
    """the alert mechanisms shared by the rules proxy and the model design"""

    def _init_alerts(self, load=False, theta0=300.0, spread=0.5, pace=True, step=0.85, reserve=0.5, lift_general=True,
                     stimulus="count"):
        # stimulus (round 32, the automated search over mechanisms): "count", a county's reported cases of the last 7
        # days as a count (the design of P6); "rate", the same per 100,000 residents (the stimulus of round 12)
        assert stimulus in ("count", "rate"), stimulus
        self.stimulus = stimulus
        self.load, self.theta0, self.spread, self.pace, self.step = load, theta0, spread, pace, step
        self.reserve, self.lift_general = reserve, lift_general
        self.theta = None
        self.z = None
        self.general = set()                     # counties whose current alert is a general one
        self.general_log = []                    # (day, county, cases7, theta)

    def _general(self, task, t, views, raise_):
        if not self.load:
            return []
        if self.z is None:
            rng = np.random.default_rng(task.n * 7919 + 23)
            self.z = rng.standard_normal(task.n)
            self.theta = self.theta0
        self.general = {c for c in self.general if task.alert_left[c] > 0}
        days_left = max(task.days - t, 1)
        reserve = self.reserve * task.budget * days_left / task.days
        spare = task.budget_left() - reserve - ALERT_LEN * len(raise_)
        keep = max(spare, 0.0) / days_left                       # general alerts the spare budget can hold each day
        if self.pace:
            under = len(self.general)
            self.theta *= self.step if under < keep else (1.0 / self.step if under > keep + 1 else 1.0)
            self.theta = float(np.clip(self.theta, 5.0, 1e6))
        if spare < ALERT_LEN:
            return []
        taken = set(raise_)
        out = []
        for c in range(task.n):
            if c in taken or task.alert_left[c] > 0:
                continue
            cases7 = views[c]["rep7_per100k"] * (views[c]["pop"] / 1e5 if self.stimulus == "count" else 1.0)
            if cases7 >= self.theta * np.exp(self.spread * self.z[c]):
                out.append((cases7 / np.exp(self.spread * self.z[c]), c, cases7))
        out.sort(reverse=True)                                    # only to keep within the spare budget on one day
        out = out[:int(spare // ALERT_LEN)]
        for _, c, cases7 in out:
            self.general.add(c)
            self.general_log.append((t, c, round(cases7), round(self.theta, 1)))
        return [c for _, c, _ in out]


class SwarmRules(G.Swarm2, _Alerts):
    """the rules proxy: Swarm2's records, calls and hop for variant alerts, the detection program's greedy team moves
    (no model), and the general-alert mechanisms above"""
    name = "swarm-rules"

    def __init__(self, calls=None, recruit=2, hop=True, **kw):
        G.Swarm2.__init__(self, calls, recruit=recruit, auto=True, hop=hop)
        self._init_alerts(**kw)

    def decide(self, task, t):
        views = G._views(task)
        self._relay(task, views, t)
        moves = G._greedy_teams(task, views, _detect_score)
        raise_ = [c for c in range(task.n) if task.alert_left[c] == 0 and self._eligible(*self._evidence2(task, views, c))]
        raise_ += self._general(task, t, views, raise_)
        return moves, raise_, []


class Swarm4(G.Swarm2, _Alerts):
    """the second version (county models move the teams; variant alerts by the evidence mechanism) with the general
    alerts above"""
    name = "swarm4"

    def __init__(self, calls, **kw):
        G.Swarm2.__init__(self, calls, recruit=2, auto=True, hop=True)
        self._init_alerts(**kw)

    def decide(self, task, t):
        moves, raise_, lift = super().decide(task, t)
        raise_ = list(raise_) + self._general(task, t, G._views(task), raise_)
        return moves, raise_, lift


class DetectLoad(_Alerts):
    """Round 34 (the mock referees asked whether NatureSwarm's gain in PandemicEnv comes from its model or from the
    general-alert rule): the detection program (pandemicenv/designs.py Detect, a central program that reads every
    county's view) with the same general alerts by case load as Swarm4. Variant alerts and team moves are Detect's;
    Detect lifts its own variant alerts when a county leaves its target list and never lifts a general alert."""
    name = "detect-load"

    def __init__(self, calls=None, **kw):
        self._init_alerts(**dict(dict(load=True, reserve=0.5), **kw))

    def decide(self, task, t):
        moves, raise_, lift = G.Detect().decide(task, t)
        self.general = {c for c in self.general if task.alert_left[c] > 0}
        lift = [c for c in lift if c not in self.general]
        raise_ = list(raise_) + self._general(task, t, G._views(task), raise_)
        return moves, raise_, lift


class CoordinatorLoad(G.Coordinator, _Alerts):
    """Round 34: the state coordinator (one model call a day; team moves and variant alerts as in P5 and P6) with the
    same general alerts by case load as Swarm4, run by the mechanism beside it. The coordinator's lifts do not apply to
    general alerts."""
    name = "coordinator-load"

    def __init__(self, calls, **kw):
        G.Coordinator.__init__(self, calls)
        self._init_alerts(**dict(dict(load=True, reserve=0.5), **kw))

    def decide(self, task, t):
        moves, raise_, lift = G.Coordinator.decide(self, task, t)
        self.general = {c for c in self.general if task.alert_left[c] > 0}
        lift = [c for c in lift if c not in self.general]
        raise_ = list(raise_) + self._general(task, t, G._views(task), raise_)
        return moves, raise_, lift
