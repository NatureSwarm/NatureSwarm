"""Schedules of events and a service meter for the round-14 study X-3 (registration registrations/prereg_r14_x3.md).

New file; rescueenv/events.py is used unchanged. Two additions:

Schedule     an Event (rescueenv/events.py) whose kind may be switched on in several windows of one episode, so that
             the base can fall silent and recover more than once. Every other field and every effect is that of
             events.py: a window of kind base-outage, radio-cut or slow-orders acts exactly as the single window of
             that kind does there, and `reinforce` (districts joining and leaving the field) is unchanged.
Meter        a mixin that observes an episode and changes nothing about it: for every drone, the number of time steps
             without work between becoming idle and being at work again (searching inside the area it was sent to, or
             working on a victim at the site it was sent to), with the district, who decided (the coordinator or the
             drone) and the number of decisions taken in between; and, per time step, how many drones follow the
             coordinator. The same clock (WorkClock) is the service signal of rescueenv/adapt_v3.py.

Conditions of the study (CONDITIONS): no event; reinforce (district 1 in the field at the start, the other districts
join at a set step); outage2 (the base network silent in two windows, working before, between and after); patchy-slow
(coordinator replies to the second half of the districts arrive late in one window).
"""
from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass

from . import events as EV

PER_DISTRICT = 8


@dataclass(frozen=True)
class Schedule(EV.Event):
    windows: tuple = ()           # ((first step, first step after), ...) of the event's kind; () = (start, end)

    def spans(self) -> tuple:
        return tuple(self.windows) or ((self.start, self.end),)


class ScheduleMixin(EV.EventMixin):
    """EventMixin whose window test accepts several windows (a Schedule); with a plain Event it is the EventMixin."""

    def _in_window(self, t: int, kind: str) -> bool:
        ev = self._ev
        if ev.base_kind != kind:
            return False
        spans = ev.spans() if isinstance(ev, Schedule) else ((ev.start, ev.end),)
        return any(a <= t < b for a, b in spans)


def reinforce(deploy_at: int = 15, recall_at: int = 0, keep: int = 2, D: int = 8) -> Schedule:
    """District 1 in the field at the start; the other districts join at deploy_at; if recall_at, all but the first
    `keep` districts are recalled then."""
    return Schedule("reinforce", initial=(0,), deploy=tuple(range(1, D)), deploy_at=deploy_at,
                    recall=tuple(range(keep, D)) if recall_at else (), recall_at=recall_at or 10 ** 6)


def outage(windows: tuple) -> Schedule:
    return Schedule("base-outage", windows=tuple(windows))


def patchy_slow(windows: tuple, delay: int = 4) -> Schedule:
    return Schedule("patchy", patch="slow-orders", windows=tuple(windows), delay=delay)


def slow(windows: tuple, delay: int = 4) -> Schedule:
    return Schedule("slow-orders", windows=tuple(windows), delay=delay)


# ----------------------------------------------------------------------------- the service meter
class WorkClock:
    """Per drone: the time steps without work since it became idle. `tick(drones, t, parked)` is called once at the
    end of every time step and returns the samples completed in it: (drone, start step, steps without work).

    A drone is at work when it is searching inside the area it was sent to (its task has counted a step in the area)
    or is at its site and working on a victim. The clock starts at the end of the step in which the drone became idle
    and stops at the end of the step in which it is at work again; the sample is the number of whole steps in between
    on which it did no work (0 when it worked in consecutive steps). Waiting for an order, flying to the place, an
    order that sends it home, and arriving where there is nothing to do all keep the clock running. A return forced by
    the battery and the recharge that follows it are not service: they drop the clock without a sample.
    """

    def __init__(self):
        self.start = {}            # aid -> step at whose end the drone was idle
        self.forced = set()        # drones on a battery-forced return or the recharge after it

    @staticmethod
    def at_work(d) -> bool:
        if d.idle or not d.task:
            return False
        k = d.task["kind"]
        if k == "search":
            return d.task.get("in", 0) >= 1
        if k == "site":
            return d.pos == d.task["pos"] and d.task.get("wait", 0) == 0
        return False

    def waiting(self, aid: int, t: int):
        """Steps without work so far of a drone whose clock runs (None if it does not)."""
        s = self.start.get(aid)
        return None if s is None else t - s

    def drop(self, aid: int):
        self.start.pop(aid, None)
        self.forced.discard(aid)

    def tick(self, drones, t: int, parked=()) -> list:
        done = []
        for d in drones:
            if not d.alive or d.aid in parked:
                self.drop(d.aid)
                continue
            k = d.task["kind"] if d.task else None
            if k == "return" and d.notes and "battery ran low" in d.notes[0]:
                self.forced.add(d.aid)
                self.start.pop(d.aid, None)
                continue
            if d.aid in self.forced:
                if k in ("return", "recharge") and not d.idle:
                    continue
                self.forced.discard(d.aid)
            if self.at_work(d):
                s = self.start.pop(d.aid, None)
                if s is not None:
                    done.append((d.aid, s, t - s - 1))
            elif d.aid not in self.start:
                self.start[d.aid] = t
        return done


class Meter:
    """Put in front of any mission class (after the event mixin or before it): records and changes nothing."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self._m_clock = WorkClock()
        for d in self.drones:                       # every drone starts idle at its base
            if d.alive:
                self._m_clock.start[d.aid] = -1
        self._m_who = {}                            # aid -> who decided at the clock's start ("C" or "S")
        self._m_ndec = {}
        self._m_samples = []                        # [step at work, drone, district, who decided at the start of the
        #                                             wait, steps without work, decisions, who decided at its end]
        self._m_modes = []                          # [step, drones following the coordinator, drones deciding for themselves]
        self._m_nchoices = 0

    def _m_mode(self, aid: int) -> str:
        dm = getattr(self, "dmode", None)
        if dm is not None:
            return "C" if dm.get(aid) == "central" else "S"
        return "C" if self.org.kind == "hierarchy" else "S"

    def step(self, t: int):
        before = set(getattr(self, "_parked", ()))
        out = super().step(t)
        parked = getattr(self, "_parked", ())
        for aid in before - set(parked):            # deployed in this step: idle since the step before
            self._m_clock.start.setdefault(aid, t - 1)
            self._m_who[aid] = self._m_mode(aid)
        for row in self.choices[self._m_nchoices:]:
            self._m_ndec[row[1]] = self._m_ndec.get(row[1], 0) + 1
        self._m_nchoices = len(self.choices)
        for d in self.drones:
            if d.alive and d.aid not in parked and d.aid not in self._m_who:
                self._m_who[d.aid] = self._m_mode(d.aid)
        for aid, s, w in self._m_clock.tick(self.drones, t, parked):
            self._m_samples.append([t, aid, aid // PER_DISTRICT, self._m_who.pop(aid, "?"), w, self._m_ndec.pop(aid, 0),
                                    self._m_mode(aid)])
        for d in self.drones:                       # clocks that (re)started in this step: who decides for the drone now
            if d.aid in self._m_clock.start and self._m_clock.start[d.aid] == t:
                self._m_who[d.aid] = self._m_mode(d.aid)
                self._m_ndec[d.aid] = 0
        live = [d for d in self.drones if d.alive and d.aid not in parked]
        c = sum(1 for d in live if self._m_mode(d.aid) == "C")
        self._m_modes.append([t, c, len(live) - c])
        return out

    def run(self) -> dict:
        res = super().run()
        open_ = [[aid, aid // PER_DISTRICT, self._m_who.get(aid, "?"), self.cfg.ticks - 1 - s]
                 for aid, s in self._m_clock.start.items()]
        res["meter"] = {"samples": self._m_samples, "modes": self._m_modes, "open": open_}
        return res


# ----------------------------------------------------------------------------- building an episode
FIXED = ("hierarchy", "con-f10", "roost-v1", "mosaic-adapt-v1", "adapt-v2", "adapt-v2-team")


@functools.lru_cache(maxsize=None)
def wrap(cls, meter: bool = True):
    """cls with the schedule mixin (and the meter) in front; one class per design class."""
    bases = ((Meter,) if meter else ()) + (ScheduleMixin, cls)
    return type(f"R14{cls.__name__}", bases, {})


def make(world: str, n: int, design: str, event, engine, seed: int, spec=None, c_star: int = 0, meter: bool = True,
         base_reach: bool = True, coord_floor: int = 2000):
    """One episode in the span world (simple or complex) with n drones: a design, an event (a name of events.EVENTS, an
    Event or a Schedule) and the meter. Designs: the fixed designs of rescueenv/events.py (FIXED; adapt-v2 takes spec
    and c_star as there) and the designs of rescueenv/adapt_v3.py (spec: a V3Spec or a version name)."""
    from . import adapt_v2 as A2
    from . import adapt_v3 as A3
    from . import span as SP
    cfg = SP.span_config(world, n, base_reach, coord_floor)
    if design in A3.VERSIONS or design == "adapt-v3":
        cls, pre, post = A3.span_class(cfg.districts), (), (A3.get_spec(spec if spec is not None else design),)
    else:
        cls, pre, post = EV.design_class(cfg, design)
        if spec is not None or c_star:
            if design not in A2.VERSIONS:
                raise ValueError("spec and c_star apply to the adaptive designs only")
            s = spec if spec is not None else A2.get_spec(design)
            post = (dataclasses.replace(s, c_star=c_star) if c_star else s,)
    return wrap(cls, meter)(cfg, *pre, engine, seed, *post, event=event)
