"""PandemicEnv, closure task (design note: registrations/pandemic_closure_task_design.md).

The decision and its effect follow Karatayev, Anand and Bauch 2020 (PNAS 117:24575; values from the paper and the
authors' code, github.com/VadimKar/COVID-19-Hierarchy-model): a county closes its schools and workplaces, which hold a
share w = 0.45 of contacts; a closure prevents a share eps = 0.64 of those contacts, so transmission in a closed county
is multiplied by 1 - w * eps, and travel into a closed county falls by eps (here: that share of its in-commuters stay in
their home county by day). A closure runs for a fixed number of days and is then reviewed. The world is the outbreak
task's (same engine, counties, reporting, variant importations and coupled sampler), without testing teams or alerts.

Published strategies (no language model):
  LocalTrigger   each county closes when its own reported cases of the last 7 days per 100,000 reach the trigger
  GlobalTrigger  every county closes when the region-wide figure reaches the trigger
Karatayev et al. trigger on active confirmed cases per person; reported cases of the last 7 days stand in for them.

Score: infections (either strain) by the last day, and person-days of closure (closed county-days weighted by
population), the two axes of the published comparison.
"""
from __future__ import annotations

import numpy as np

from .task import OutbreakTask

CLOSE_W, CLOSE_EPS = 0.45, 0.64          # Karatayev et al.: share of contacts at school and work; share prevented


class _Adapter:
    """lets OutbreakTask.run drive a closure design: the design names the counties to close at each review"""
    name = "closure"

    def __init__(self, design):
        self.design = design

    def decide(self, task, t):
        task.step_closures(t, self.design)
        return {}, [], []


class ClosureTask(OutbreakTask):
    def __init__(self, region, seed, beta0, rep, close_days: int = 50, review_every: int = 1,
                 budget_share: float | None = None, **kw):
        kw.setdefault("n_teams", 0)
        kw.setdefault("alert_budget", 0.0)
        super().__init__(region, seed, beta0, rep, **kw)
        self.close_days = int(close_days)
        self.review_every = int(review_every)             # counties are reviewed on days 0, review_every, ...
        # budget of closure person-days (share of population x days); None = no budget (the replication check)
        self.budget_pd = None if budget_share is None else budget_share * float(np.sum(region.pop)) * self.days
        self.committed = 0.0
        self.eng.close_w, self.eng.close_eps = CLOSE_W, CLOSE_EPS
        self.close_left = np.zeros(self.n, int)           # days of the current closure left, per county
        self.person_days = 0.0
        self.county_days = 0
        self.closures: list = []                          # (day, county)
        self.closed_hist: list = []

    def incidence7(self) -> np.ndarray:
        """reported cases of the last 7 published days per 100,000, per county (what a county knows today)"""
        pub = self.published()
        w7 = pub[-7:].sum(0) if len(pub) else np.zeros(self.n)
        return 1e5 * w7 / np.maximum(np.asarray(self.region.pop, float), 1.0)

    def closure_budget_left(self) -> float:
        return float("inf") if self.budget_pd is None else max(0.0, self.budget_pd - self.committed)

    def closure_view(self, c: int) -> dict:
        """what county c knows at the start of the day, with its closure state"""
        v = self.county_view(c)
        v["closed_left"] = int(self.close_left[c])
        return v

    def step_closures(self, t, design):
        """on a review day, every open county is reviewed: the design names the counties that close now, in its order
        of priority; a closure runs for close_days and is charged to the budget when it starts"""
        if hasattr(design, "tick"):
            design.tick(self, t)                              # daily bookkeeping of a design (relayed records)
        if t % self.review_every == 0:
            review = np.nonzero(self.close_left == 0)[0]
            open_now = set(int(c) for c in review)
            pop = np.asarray(self.region.pop, float)
            for c in design.decide(self, t, review):
                c = int(c)
                if c not in open_now or self.close_left[c] > 0:
                    continue
                cost = float(pop[c]) * min(self.close_days, self.days - t)
                if self.budget_pd is not None and self.committed + cost > self.budget_pd + 1e-6:
                    continue
                self.committed += cost
                self.close_left[c] = self.close_days
                self.closures.append((t, c))
        closed = self.close_left > 0
        self.eng.closed = closed
        self.person_days += float(np.asarray(self.region.pop, float)[closed].sum())
        self.county_days += int(closed.sum())
        self.closed_hist.append(np.nonzero(closed)[0].tolist())
        self.close_left = np.maximum(self.close_left - 1, 0)

    def run(self, design, log=None) -> dict:
        return super().run(_Adapter(design), log)

    def result(self) -> dict:
        r = super().result()
        r.update(closure_person_days=self.person_days, closure_county_days=self.county_days,
                 closures=len(self.closures),
                 closure_share=self.person_days / (float(np.sum(self.region.pop)) * self.days))
        return r


# ------------------------------------------------------------------------------------------------ published strategies
class NeverClose:
    name = "open"

    def decide(self, task, t, review):
        return []


class LocalTrigger:
    """Karatayev et al., local strategy: a county closes when its own figure reaches the trigger"""
    name = "local"

    def __init__(self, trigger: float):
        self.trigger = float(trigger)

    def decide(self, task, t, review):
        inc = task.incidence7()
        # under a budget the counties with the most cases are served first (Karatayev et al. have no budget)
        return sorted((int(c) for c in review if inc[c] >= self.trigger), key=lambda c: (-inc[c], c))


class GlobalTrigger:
    """Karatayev et al., global strategy: every county closes when the region-wide figure reaches the trigger"""
    name = "global"

    def __init__(self, trigger: float):
        self.trigger = float(trigger)

    def decide(self, task, t, review):
        pub = task.published()
        w7 = pub[-7:].sum() if len(pub) else 0.0
        region = 1e5 * w7 / float(np.sum(task.region.pop))
        inc = task.incidence7()
        return sorted((int(c) for c in review), key=lambda c: (-inc[c], c)) if region >= self.trigger else []


class OracleClose:
    """a reference that sees true infections: at each review it closes the open counties with the most residents
    currently infectious per 100,000, at or above a level, the highest first"""
    name = "oracle"

    def __init__(self, level: float):
        self.level = float(level)

    def decide(self, task, t, review):
        prev = 1e5 * task.eng.infectious_by_home().sum(0) / np.maximum(np.asarray(task.region.pop, float), 1.0)
        return sorted((int(c) for c in review if prev[c] >= self.level), key=lambda c: (-prev[c], c))


# ------------------------------------------------------------------------------------------------ language models
# Drafts for the lead author (registrations/pandemic_closure_task_design.md): no model has been called with them.
import re  # noqa: E402

from .designs import FADE, FORMAT, SHOW, WW_RISE, _change, _cname  # noqa: E402

_ABOUT = ("A respiratory virus is spreading and a faster variant has begun to arrive. While a county's schools and "
          "workplaces are closed, transmission in it falls by about 30% and most commuters stay away from it; every "
          "resident loses those days of school and work. Closures are paid from one budget for the whole region, counted "
          "in person-days (a county's population times its days closed). The goal: as few infections in the region by day "
          "{days} as possible within the budget.")
SYSTEM_CLOSE_STATE = ("You are the state health department of a region of {n} counties linked by daily commuting. "
                      + _ABOUT + " Every {every} days you decide which open counties close for the next {close} days.")
SYSTEM_CLOSE_COUNTY = ("You are the public-health officer of county {me} in a region of {n} counties linked by daily "
                       "commuting. " + _ABOUT + " Every {every} days, while your county is open, you decide whether it "
                       "closes for the next {close} days.")


def _fmt_close(v) -> str:
    s = (f"cases {v['rep7_per100k']:.0f} per 100,000 in the last 7 days "
         f"({_change(v['rep7_per100k'], v['rep7_prev_per100k'])} on the week before)")
    if v["wastewater"] is not None:
        s += f"; wastewater {v['wastewater']['change_pct']:+d}% on the week before"
    s += f"; closed, {v['closed_left']} days left" if v["closed_left"] else "; open"
    return s


def _budget_line(task) -> str:
    left, pop = task.closure_budget_left(), float(np.sum(task.region.pop))
    if left == float("inf"):
        return "No closure budget applies."
    return (f"Closure budget left: {left / 1e6:,.1f} million person-days (the whole region closed for "
            f"{left / pop:.1f} days).")


def first_hand(v) -> bool:
    """a county's own evidence that its outbreak is growing: more reported cases than the week before, or wastewater
    up by a quarter or more"""
    ww = v["wastewater"]
    return bool((v["rep7_per100k"] > v["rep7_prev_per100k"] and v["rep7_per100k"] > 0)
                or (ww is not None and ww["change_pct"] >= WW_RISE))


class ClosureCoordinator:
    """the state health department: one call at each review reads every county and names the counties to close"""
    name = "coordinator"

    def __init__(self, calls):
        self.calls = calls

    def decide(self, task, t, review):
        views = [task.closure_view(c) for c in range(task.n)]
        lines = [f"Day {t} of {task.days}. " + _budget_line(task), "Counties (population; commuting partners; what "
                 "each reports):"]
        for c in range(task.n):
            v = views[c]
            lines.append(f"- {_cname(c)} ({v['pop']:,.0f}; partners {','.join(_cname(p) for p in v['partners'])}): "
                         f"{_fmt_close(v)}.")
        instr = ("Reply with one line for each open county that closes now, CLOSE C<j>, the most urgent first, or the "
                 "single line NONE.\n" + FORMAT)
        text = self.calls.run([(t, -1, SYSTEM_CLOSE_STATE.format(n=task.n, days=task.days, every=task.review_every,
                                                                close=task.close_days),
                                "\n".join(lines) + "\n\n" + instr, min(8000, 500 + 12 * task.n))])[0]
        out = []
        for m in re.finditer(r"CLOSE\s+C(\d+)", text, flags=re.I):
            c = int(m.group(1)) - 1
            if 0 <= c < task.n and c not in out:
                out.append(c)
        return out


class ClosureSwarm:
    """NatureSwarm in the closure task (a first proposal). Each county decides for itself. Counties relay records of
    what they report to their commuting partners, one hop a day, and a record fades after FADE days. The evidence rule:
    a county's closure takes effect only on first-hand evidence (its own reported cases above the week before, or its
    own wastewater up by a quarter or more) or on a quorum (at least two commuting partners that are closed or whose
    own first-hand evidence reached it as a record). Only counties that pass the rule call the model."""
    name = "swarm"
    QUORUM = 2

    def __init__(self, calls, recruit=0, quorum=2, own=True, evidence="rise", level=20.0):
        # development switches: recruit = how many of its strongest partners a county with first-hand evidence calls
        # (they may close on that report); quorum = partners with evidence needed otherwise (0 = off); own = a county's
        # own first-hand evidence lets it close; evidence = what counts as first-hand evidence:
        #   "rise"   reported cases above the week before, or wastewater up by a quarter or more
        #   "level"  a response threshold: reported cases of the last 7 days at or above `level` per 100,000
        #   "peak"   cross-inhibition: the county's reported cases are above zero and at least as high as those of every
        #            commuting partner whose record it holds (the stronger site inhibits the weaker ones)
        self.calls, self.recruit, self.quorum, self.own = calls, recruit, quorum, own
        self.kind, self.level = evidence, float(level)
        self.records: list = []          # per county: {source: (day, text, first-hand evidence or closed)}

    def tick(self, task, t):
        views = [task.closure_view(c) for c in range(task.n)]
        if not self.records:
            self.records = [dict() for _ in range(task.n)]
        self.inc = {c: views[c]["rep7_per100k"] for c in range(task.n)}
        own = {c: (t - 1, _fmt_close(views[c]), self._first(task, views[c], c) or views[c]["closed_left"] > 0,
                   views[c]["rep7_per100k"]) for c in range(task.n)}
        new = []
        for c in range(task.n):
            rec = dict(self.records[c])
            rec[c] = own[c]
            for p in task.region.partners[c]:
                p = int(p)
                for src, r in self.records[p].items():
                    if src not in rec or rec[src][0] < r[0]:
                        rec[src] = r
                if p not in rec or rec[p][0] < own[p][0]:
                    rec[p] = own[p]
            new.append({s: r for s, r in rec.items() if t - 1 - r[0] <= FADE})
        self.records = new

    def _first(self, task, v, c) -> bool:
        if self.kind == "level":
            return v["rep7_per100k"] >= self.level
        if self.kind == "peak":
            rec = self.records[c] if self.records else {}
            partners = set(int(p) for p in task.region.partners[c])
            others = [r[3] for s_, r in rec.items() if s_ in partners]
            return v["rep7_per100k"] > 0 and all(v["rep7_per100k"] >= x for x in others)
        return first_hand(v)

    def evidence(self, task, v, c):
        rec = self.records[c] if self.records else {}
        partners = set(int(p) for p in task.region.partners[c])
        quorum = sum(1 for s, r in rec.items() if s in partners and r[2])
        self.callers = sorted(s for s, r in rec.items() if s != c and r[2] and self.recruit
                              and c in [int(x) for x in task.region.partners[s][:self.recruit]])
        return self._first(task, v, c), quorum

    def decide(self, task, t, review):
        jobs, order = [], []
        for c in review:
            c = int(c)
            v = task.closure_view(c)
            own, quorum = self.evidence(task, v, c)
            callers = self.callers
            if not ((own and self.own) or callers or (self.quorum and quorum >= self.quorum)):
                continue
            lines = [f"Day {t} of {task.days}. Your county {_cname(c)} (population {v['pop']:,.0f}): {_fmt_close(v)}.",
                     _budget_line(task),
                     "Your commuting partners: " + ", ".join(f"{_cname(p)} ({task.region.pop[p]:,.0f} people)"
                                                             for p in v["partners"]) + "."]
            rec = {s: r for s, r in self.records[c].items() if s != c}
            show = sorted(rec.items(), key=lambda kv: (-bool(kv[1][2]), -kv[1][0], kv[0]))[:SHOW]
            if show:
                lines.append("Records relayed by your commuting partners (each names the county that reported it and "
                             "the day):")
                lines += [f"- {_cname(s)}, day {max(d, 0)}: {r[1]}." for s, r in show for d in [r[0]]]
            rule = "Evidence rule: your closure takes effect only if " + {
                "rise": "your own cases or wastewater are rising",
                "level": f"your own cases have reached {self.level:.0f} per 100,000 in the last 7 days",
                "peak": "your own cases are at least as high as those of each of your commuting partners"}[self.kind]
            if self.recruit:
                rule += (", or if a county whose own cases are rising calls you as one of its "
                         f"{'two' if self.recruit == 2 else self.recruit} strongest commuting partners")
            if self.quorum:
                rule += (f", or if at least {self.quorum} of your commuting partners are closed or report a rise of "
                         "their own")
            lines.append(rule + f" (now: own evidence {'yes' if own else 'no'}"
                         + ("; called by " + ", ".join(_cname(x) for x in callers) if callers else "")
                         + (f"; partners {quorum}" if self.quorum else "") + ").")
            jobs.append((t, c, SYSTEM_CLOSE_COUNTY.format(me=_cname(c), n=task.n, days=task.days,
                                                          every=task.review_every, close=task.close_days),
                         "\n".join(lines) + "\n\nReply with one line: CLOSE or OPEN.\n" + FORMAT, 200))
            order.append((c, v["rep7_per100k"]))
        if not jobs:
            return []
        replies = self.calls.run(jobs)
        want = []
        for (c, inc), text in zip(order, replies):
            a = re.findall(r"\b(CLOSE|OPEN)\b", text, flags=re.I)
            if a and a[-1].upper() == "CLOSE":
                want.append((inc, c))
        return [c for _, c in sorted(want, key=lambda x: (-x[0], x[1]))]   # the shared budget serves the highest first
