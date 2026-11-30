"""Non-stationary missions for RescueEnv (E2 design, registrations/e2_adapt_v2_design.md section 5).

One event changes the world during a window of time steps and then (except reinforce) restores it. Events act on the
simulator only: the radio graph, the radio range, when coordinator replies reach the drones, and which drones are in
the field. No design rule reads the schedule; the Event object is held by the mixin under a private name and every
design sees only its consequences (who is connected, which orders arrive, which drones exist).

Kinds (defaults as in the design note; onset and duration are parameters):
  none         no event (the stationary control); every method falls through to the design's own
  reinforce    districts `initial` are in the field at the start; districts `deploy` join at `deploy_at`; districts
               `recall` are recalled at `recall_at`. Drones not in the field are parked at their base: they make no
               calls, are not on the radio, appear in no coordinator prompt and are not counted as lost.
  base-outage  from `start` to `end` (exclusive) the base network relays, stores and posts nothing for the drones
               located in `districts` (all districts if None); drones can still relay to each other by radio and
               reach the network through a drone in an unaffected district.
  radio-cut    from `start` to `end` the radio range is `cut_comms` cells for base and drone links (with the
               idealized base network of the span worlds, the base then reaches only drones within that range).
  slow-orders  from `start` to `end` every coordinator reply to drones based in `districts` (all if None) reaches
               them `delay` time steps after the call. Drones waiting for a reply stay idle and are not ordered
               again; a reply is executed only if the drone is still idle, connected and under the coordinator (and
               the design accepts an order of that age), otherwise it is dropped.
  patchy       the same as base-outage or slow-orders (field `patch`) in the second half of the districts.

Hooks a design may define (used by rescueenv/adapt_v2.py; absent hooks are skipped):
  on_order(aid, t, outcome)  outcome in {"ok", "dropped", "expired"} for a delayed reply at delivery
  accept_order(drone, age)   False: an order of this age is not executed ("expired")
  on_deploy(aid, t)          a parked drone entered the field
Design classes record immediate replies themselves; during a deferred call `self._deferred_now` holds the drones
whose reply was held back.
"""
from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .world import eucl

PER_DISTRICT = 8


@dataclass(frozen=True)
class Event:
    kind: str = "none"
    start: int = 15
    end: int = 35
    districts: Optional[tuple] = None        # affected districts (None = all)
    cut_comms: float = 3.0
    delay: int = 4
    initial: tuple = (0,)                    # reinforce: districts in the field at the start
    deploy: tuple = (1, 2, 3, 4, 5, 6, 7)    # reinforce: districts that join at deploy_at
    deploy_at: int = 15
    recall: tuple = (2, 3, 4, 5, 6, 7)       # reinforce: districts recalled at recall_at
    recall_at: int = 40
    patch: str = ""                          # patchy: "base-outage" or "slow-orders"

    @property
    def base_kind(self) -> str:
        return self.patch if self.kind == "patchy" else self.kind


EVENTS = {
    "none": Event("none"),
    "reinforce": Event("reinforce"),
    "base-outage": Event("base-outage"),
    "radio-cut": Event("radio-cut"),
    "slow-orders": Event("slow-orders"),
    "patchy-outage": Event("patchy", patch="base-outage"),
    "patchy-slow": Event("patchy", patch="slow-orders"),
}


def resolve(event, D: int) -> Event:
    """An Event with its affected districts made explicit for a world of D districts (patchy: the second half)."""
    ev = EVENTS[event] if isinstance(event, str) else event
    if ev.kind == "patchy":
        if D < 2:
            raise ValueError("a patchy event needs at least two districts")
        ev = dataclasses.replace(ev, districts=tuple(range(D // 2, D)))
    if ev.kind == "reinforce":
        ks = set(ev.initial) | set(ev.deploy) | set(ev.recall)
        if max(ks) >= D:
            raise ValueError(f"reinforce names district {max(ks)} in a world of {D} districts")
    return ev


class EventMixin:
    """Put first in the bases of any RescueEnv mission class (standard or span): the event acts through radio(),
    channels(), decide(), coordinate() and step(); outside the event's window each falls through unchanged."""

    def __init__(self, *args, event=None, **kw):
        super().__init__(*args, **kw)
        geo = getattr(self, "geo", None)
        self._ev = resolve(event or "none", geo.D if geo is not None else 1)
        self._parked = set()
        self._await = {}                     # aid -> [call tick, deliver tick, choice, board_seen, known entry]
        self._deferred_now = set()
        self._elog = []                      # [tick, what, detail]
        self._orders = {"delayed": 0, "ok": 0, "dropped": 0, "expired": 0}
        if self._ev.kind == "reinforce":
            for d in self.drones:
                if self._home(d.aid) not in self._ev.initial:
                    self._park(d, 0, "undeployed")

    # ---------------------------------------------------------------- helpers
    def _home(self, aid: int) -> int:
        geo = getattr(self, "geo", None)
        return aid // PER_DISTRICT if geo is not None and geo.D > 1 else 0

    def _home_base(self, aid: int) -> tuple:
        geo = getattr(self, "geo", None)
        return geo.bases[self._home(aid)] if geo is not None else (0, 0)

    def _district_at(self, p) -> int:
        geo = getattr(self, "geo", None)
        return geo.district_of(p) if geo is not None else 0

    def _in_window(self, t: int, kind: str) -> bool:
        ev = self._ev
        return ev.base_kind == kind and ev.start <= t < ev.end

    def _affected(self, k: int) -> bool:
        return self._ev.districts is None or k in self._ev.districts

    def _park(self, d, t: int, why: str):
        d.alive, d.lost = False, ""
        d.pos = self._home_base(d.aid)
        d.idle, d.task, d.notes = True, None, []
        d.battery = float(self.cfg.battery)
        self._parked.add(d.aid)
        self._await.pop(d.aid, None)
        self._elog.append([t, why, d.aid])

    def _deploy(self, d, t: int):
        d.alive, d.lost = True, ""
        d.pos = self._home_base(d.aid)
        d.idle, d.task, d.notes = True, None, []
        d.battery = float(self.cfg.battery)
        d.reason = "You have just been deployed; you are at your base with a full battery."
        self._parked.discard(d.aid)
        self._elog.append([t, "deployed", d.aid])
        if hasattr(self, "last_heard"):
            self.last_heard[d.aid] = t       # a drone starts listening for the base when it is deployed
        if hasattr(self, "on_deploy"):
            self.on_deploy(d.aid, t)

    # ---------------------------------------------------------------- episode
    def step(self, t: int):
        ev = self._ev
        if ev.kind == "reinforce":
            if t == ev.deploy_at:
                for d in self.drones:
                    if d.aid in self._parked and self._home(d.aid) in ev.deploy:
                        self._deploy(d, t)
            if t == ev.recall_at:
                for d in self.drones:
                    if d.alive and self._home(d.aid) in ev.recall:
                        self._park(d, t, "recalled")
        return super().step(t)

    def run(self) -> dict:
        res = super().run()
        lost = [d for d in self.drones if not d.alive and d.aid not in self._parked]
        res["lost"] = len(lost)
        res["events"] = {"event": dataclasses.asdict(self._ev), "log": self._elog, "orders": dict(self._orders),
                         "parked_at_end": len(self._parked)}
        return res

    # ---------------------------------------------------------------- radio
    def radio(self):
        t = self._t
        outage = self._in_window(t, "base-outage")
        cut = self._in_window(t, "radio-cut")
        if not (outage or cut):
            return super().radio()
        comms = self._ev.cut_comms if cut else self.cfg.comms
        geo = getattr(self, "geo", None)
        bases = geo.bases if geo is not None else [(0, 0)]
        reach_all = bool(getattr(self.cfg, "base_reach", False)) and not cut
        up = [k for k in range(len(bases)) if not (outage and self._affected(k))]
        alive = [d for d in self.drones if d.alive]
        parent = {i: i for i in [-1 - k for k in up] + [d.aid for d in alive]}

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for k in up[1:]:                                  # the working bases are wired together
            parent[find(-1 - k)] = find(-1 - up[0])
        for d in alive:
            for k in up:
                if (reach_all and self._district_at(d.pos) == k) or (not reach_all and eucl(d.pos, bases[k]) <= comms):
                    parent[find(d.aid)] = find(-1 - k)
                    break
        for i in range(len(alive)):
            for j in range(i + 1, len(alive)):
                if eucl(alive[i].pos, alive[j].pos) <= comms:
                    parent[find(alive[i].aid)] = find(alive[j].aid)
        comp = {i: find(i) for i in parent}
        root = find(-1 - up[0]) if up else "off"
        comp[-1] = root
        self.comp = comp
        self.connected = {d.aid: d.alive and comp.get(d.aid) == root for d in self.drones}

    def channels(self, t: int):
        if not self._in_window(t, "radio-cut"):
            return super().channels(t)
        cfg = self.cfg
        self.cfg = dataclasses.replace(cfg, comms=self._ev.cut_comms)    # relay by contact reads the radio range
        try:
            return super().channels(t)
        finally:
            self.cfg = cfg

    # ---------------------------------------------------------------- coordinator replies
    def decide(self, t: int):
        if self._await:
            self._deliver(t)
        return super().decide(t)

    def _deliver(self, t: int):
        modes = getattr(self, "dmode", None)
        for aid in sorted(self._await):
            call_t, due, choice, seen, known = self._await[aid]
            if due > t:
                continue
            del self._await[aid]
            d = self.drones[aid]
            ok = d.alive and d.idle and self.connected.get(aid) and (modes is None or modes.get(aid) == "central")
            outcome = "ok" if ok else "dropped"
            if ok and hasattr(self, "accept_order") and not self.accept_order(d, t - call_t):
                outcome = "expired"
            if outcome == "ok":
                np.maximum(d.seen, seen, out=d.seen)
                if known is not None:
                    d.known[known[0]] = known[1]
                self.assign(d, choice, t)
            self._orders[outcome] += 1
            if hasattr(self, "on_order"):
                self.on_order(aid, t, outcome)

    def coordinate(self, ready: list, t: int):
        ready = [o for o in ready if o.aid not in self._await and o.aid not in self._parked]
        if not ready:
            return None
        slow = self._in_window(t, "slow-orders")
        held = {o.aid for o in ready if slow and self._affected(self._home(o.aid))}
        parked = [d for d in self.drones if d.aid in self._parked]
        everyone = self.drones
        if parked:                                        # parked drones are not part of the team in the field
            self.drones = [d for d in everyone if d.aid not in self._parked]
        if not held:
            try:
                return super().coordinate(ready, t)
            finally:
                self.drones = everyone
        snap = {o.aid: (o.seen.copy(), dict(o.known)) for o in ready if o.aid in held}
        board_seen = self.board_seen.copy()
        caught = {}
        real = self.assign

        def hold(d, choice, tt, src_override=None):
            if d.aid in held:
                caught[d.aid] = choice
                return None
            return real(d, choice, tt, src_override) if src_override is not None else real(d, choice, tt)
        self.assign = hold
        self._deferred_now = set(held)
        try:
            out = super().coordinate(ready, t)
        finally:
            self.__dict__.pop("assign", None)             # the class method again
            self.drones = everyone
        for aid, choice in caught.items():
            d = self.drones[aid]
            seen0, known0 = snap[aid]
            known = None
            if choice[0] == "site":
                sid = choice[1][0]
                known = (sid, d.known.get(sid))
            d.seen[...] = seen0
            d.known.clear()
            d.known.update(known0)
            self._await[aid] = [t, t + self._ev.delay, choice, board_seen, known]
            self._orders["delayed"] += 1
        self._deferred_now = set()
        return out


@functools.lru_cache(maxsize=None)
def with_events(cls):
    """cls with the EventMixin in front (one class per design class)."""
    return type(f"Ev{cls.__name__}", (EventMixin, cls), {})


DESIGNS = ["hierarchy", "con-f10", "roost-v1", "mosaic-adapt-v1", "adapt-v2", "adapt-v2-team", "adapt-v2-llm"]


def design_class(cfg, design: str):
    """(mission class, constructor arguments after (cfg) and before (engine, seed), trailing arguments) of a design in
    the span world of cfg."""
    from . import adapt_v2 as A2
    from . import evo_regimes as E
    from . import mosaic_adapt as MA
    from . import roost as RR
    from . import span as SP
    from .orgs import ORGS
    D = cfg.districts
    if design == "hierarchy":
        return SP.classes(D).Rescue, (ORGS["hierarchy"],), ()
    if design == "roost-v1":
        return SP.classes(D).Roost, (RR.ORGS["roost-v1"],), (RR.VERSIONS["roost-v1"],)
    if design == "con-f10":
        _, org, spec = E.org_and_spec(MA.con_f10_genome())
        return E.span_classes(D).Mosaic, (org,), (spec,)
    if design == "mosaic-adapt-v1":
        return MA.span_class(D), (), (MA.get_spec(MA.NAME),)
    if design in A2.VERSIONS:
        return A2.span_class(D), (), (A2.get_spec(design),)
    raise ValueError(f"design {design} has no event version")


def make_event(world: str, n: int, design: str, event, engine, seed: int, base_reach: bool = True,
               coord_floor: int = 2000, c_star: int = 0, spec=None):
    """One episode: the span world (simple or complex) with n drones, a design and an event (a name in EVENTS or an
    Event). spec overrides the design's spec (adapt-v2 variants only); c_star overrides C_STAR."""
    from . import adapt_v2 as A2
    from . import span as SP
    cfg = SP.span_config(world, n, base_reach, coord_floor)
    cls, pre, post = design_class(cfg, design)
    if spec is not None or c_star:
        if design not in A2.VERSIONS:
            raise ValueError("spec and c_star apply to the adapt-v2 variants only")
        s = spec if spec is not None else A2.get_spec(design)
        post = (dataclasses.replace(s, c_star=c_star) if c_star else s,)
    return with_events(cls)(cfg, *pre, engine, seed, *post, event=event)
