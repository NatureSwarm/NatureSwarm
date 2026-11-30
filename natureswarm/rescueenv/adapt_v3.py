"""adapt-v3 for RescueEnv: a reversible switch between following the coordinator and deciding as in NatureSwarm, on
the measured share of the coordinator's orders that the drones can use (round-14 experiment X-3; registration
registrations/prereg_r14_x3.md). New module: mosaic-adapt-v1 (rescueenv/mosaic_adapt.py) and adapt-v2
(rescueenv/adapt_v2.py) are used or left unchanged.

The design in three sentences. (1) The base scores every order it writes against its own records: an order can be
used if it reaches the drone within one coordination round, names an option on the list, keeps the drone in the
district it is in, and does not send more drones to a site than the site's reported need. (2) A drone carries out an
order that can be used and otherwise decides for itself that time, as in NatureSwarm (relay between neighbours, 10-step
fading); so does a drone that is out of contact with the base or has waited a full round without an order. (3) A
district stops following altogether when fewer than THETA_OUT of the orders of the last WINDOW rounds could be used,
among its own orders or among the whole team's; the coordinator keeps writing orders for it, which are scored but not
carried out, and the district follows again when at least THETA_IN of them could be used.

What the rule reads (all of it observable at the base or by the drone; nothing reads the mission, the event schedule,
the team size, the model or hidden state):
  an order's target and the district the drone is in        (the base's map)
  the site's reported need, normal + 2 x trapped victims    (the base's board, as its prompt shows it)
  drones already heading to the site                        (the drones' reports, and the earlier orders of the reply)
  whether the reply could be read and named an option       (the parser)
  whether the reply reached the drone in time               (the drone: PATIENCE rounds after it became idle)
  contact with the base network                             (the drone)
No constant comes from a model or a team size: THETA_OUT and THETA_IN are shares of orders, WINDOW and PATIENCE are
counted in the coordinator's own rounds, and MIN_ORDERS is a count of orders.

Parts reused unchanged: mosaic-adapt-v1's classes (the coordinator's code for drones that follow, the _Mosaic relay
and fade modules for drones that decide for themselves, relay copies of the records while the coordinator runs,
router-obs's per-drone modes). The self-deciding mode uses the default NatureSwarm setting at every team size
(mosaic-11101-con-f10), where v1 and v2 used whole-network relay for teams of eight. With the veto off, an episode in
which every drone follows makes exactly the coordinator's calls; a team fixed in self-deciding mode makes exactly
NatureSwarm's drone calls, with or without the scored orders (tests/test_adapt_v3.py).

The defaults of V3Spec are the values frozen in development (registration, section 10); the development variants are
the rows of scripts/r14_x3_dev.py VARIANTS, each with every parameter spelled out.
"""
from __future__ import annotations

import dataclasses
import functools
from collections import deque
from dataclasses import dataclass

from natureswarm.natureenv.router import OFF

from . import mosaic_adapt as MA

PER_DISTRICT = 8


@dataclass(frozen=True)
class V3Spec:
    theta_out: float = 0.75       # a district stops following when less than this share of the recent orders could be used
    theta_in: float = 0.9         # ... and follows again when at least this share of its recent scored orders could be
    window: int = 3               # the recent orders: those of the last `window` coordination rounds (0: the last m orders)
    m: int = 16                   # orders in a district's record when window is 0 (development variants only)
    pool: bool = True             # a district also stops following when the whole team's orders of the same window fall
                                  # below theta_out, and follows again only while they are at or above it
    min_orders: int = 8           # orders needed in a record before it may change a mode (a district's record
                                  # restarts at every change of its mode, so this is also the shortest stay)
    patience: int = 1             # coordination rounds an idle drone in contact waits for an order before it decides
                                  # for itself that time; an order older than this is not carried out
    count_district: bool = True   # usable: the order keeps the drone in the district it is in
    count_surplus: bool = True    # usable: the order does not send more drones to a site than its reported need
    count_nowork: bool = False    # development variants only: relay and return orders count as unusable
    veto: bool = True             # an order scored unusable is not carried out: the drone decides for itself that time
    shadow: bool = True           # the coordinator keeps writing orders for the districts that left (scored only)
    scope: str = "district"       # "district": one record and one mode per district; "team": one for the team
    fixed: str = ""               # tests: "follow" or "self" fixes every district's mode (orders are still scored)
    base: str = "roost-v1"        # the NatureSwarm version whose other modules are used (as v1)
    relay: str = "contact"        # self-deciding mode: relay between radio neighbours
    fade: int = 10                # ... and other drones' reports are not offered once this many steps old


VERSIONS = {"adapt-v3": V3Spec()}          # the frozen design of the registration
NAME = "adapt-v3"
WHY = ("ok", "district", "surplus", "nowork", "unreadable", "late")


def get_spec(name_or_spec) -> V3Spec:
    return name_or_spec if isinstance(name_or_spec, V3Spec) else VERSIONS[name_or_spec]


class _V3:
    """On top of mosaic-adapt-v1's span class: scored orders, district modes, and the way back."""

    def __init__(self, cfg, engine, seed, vspec: V3Spec):
        aspec = MA.AdaptSpec(silence=OFF, fail_share=OFF, scale_orders=OFF, large_team=0, large_relay=vspec.relay,
                             large_fade=vspec.fade, base=vspec.base)
        super().__init__(cfg, engine, seed, aspec)
        self.vspec = vspec
        D = self.geo.D
        G = 1 if vspec.scope == "team" else D
        self.group_of = {d.aid: (0 if G == 1 else d.aid // PER_DISTRICT) for d in self.drones}
        init = "self" if vspec.fixed == "self" else "follow"
        self.gmode = [init] * G
        self.record = [deque(maxlen=(None if vspec.window else vspec.m)) for _ in range(G)]      # (step, usable)
        self.team_record = deque()           # (step, usable) of every scored order (pool)
        self.window_steps = vspec.window * cfg.coord_every
        self.idle_since = {}
        self.timed_out = set()
        self.pending = {}                    # aid -> (usable apart from lateness, why) of a reply still on its way
        self.vetoed = set()                  # drones whose order of this step was not carried out (veto)
        self.changes = []                    # [step, group, from, to, usable share, orders in the record, which record]
        self.count_log = []                  # [step, drones following, drones deciding for themselves]
        self.share_log = []                  # [step, group, mode, usable share or None, orders in the record]
        self.order_log = {w: 0 for w in WHY}
        self.order_log["shadow"] = 0
        self.patience_steps = max(1, vspec.patience * cfg.coord_every)
        if init == "self":
            for d in self.drones:
                self.dmode[d.aid] = "roost"

    # ---------------------------------------------------------------- scoring an order (the base's own records)
    def score(self, d, choice: tuple, t: int, extra: dict) -> tuple:
        s = self.vspec
        kind, payload, _ = choice
        here = self.geo.district_of(d.pos)
        if kind == "search":
            if s.count_district and payload // 16 != here:
                return False, "district"
            return True, "ok"
        if kind == "site":
            sid = payload[0]
            if s.count_district and self.geo.district_of(self.sites[sid].pos) != here:
                return False, "district"
            if s.count_surplus:
                k = self.board.get(sid)
                need = (k.normal + 2 * k.trapped) if k is not None else 0
                heard = [o for o in self.drones if o.alive and o is not d and self.connected.get(o.aid)]
                if self.heading_to(sid, heard) + extra.get(sid, 0) >= need:
                    return False, "surplus"
            return True, "ok"
        return (not s.count_nowork), ("ok" if not s.count_nowork else "nowork")

    def record_order(self, aid: int, t: int, ok: bool, why: str):
        self.record[self.group_of[aid]].append((t, bool(ok)))
        self.team_record.append((t, bool(ok)))
        self.order_log[why] = self.order_log.get(why, 0) + 1

    def _recent(self, rec, t: int) -> list:
        if self.window_steps:
            while rec and rec[0][0] <= t - self.window_steps:
                rec.popleft()
        return rec

    def share_of(self, k: int, t: int = None) -> tuple:
        """(usable share, orders) of group k's record (None if empty); k = -1: the whole team's."""
        rec = self.team_record if k < 0 else self.record[k]
        if t is not None:
            rec = self._recent(rec, t)
        n = len(rec)
        return ((sum(1 for _, ok in rec if ok) / n) if n else None), n

    # ---------------------------------------------------------------- hooks used by rescueenv/events.py
    def on_order(self, aid: int, t: int, outcome: str):
        ok, why = self.pending.pop(aid, (False, "late"))
        if outcome != "ok":
            ok, why = False, "late"
        self.record_order(aid, t, ok, why)

    def accept_order(self, d, age: int) -> bool:
        return age <= self.patience_steps

    def on_deploy(self, aid: int, t: int):
        self.idle_since.pop(aid, None)
        self.timed_out.discard(aid)
        self.pending.pop(aid, None)
        self.dmode[aid] = "central" if self.gmode[self.group_of[aid]] == "follow" else "roost"

    # ---------------------------------------------------------------- district modes
    def change(self, k: int, to: str, t: int, share: float, n: int, on: str = "own"):
        self.changes.append([t, k, self.gmode[k], to, round(share, 3), n, on])
        self.gmode[k] = to
        self.record[k].clear()

    def update_modes(self, t: int):
        s = self.vspec
        team, tn = self.share_of(-1, t) if s.pool else (None, 0)
        team_low = s.pool and tn >= s.min_orders and team < s.theta_out
        for k in range(len(self.gmode)):
            share, n = self.share_of(k, t)
            if self.gmode[k] == "follow":
                if n >= s.min_orders and share < s.theta_out:
                    self.change(k, "self", t, share, n)
                elif team_low:
                    self.change(k, "self", t, team, tn, "team")
            elif n >= s.min_orders and share >= s.theta_in and not team_low:
                self.change(k, "follow", t, share, n)

    # ---------------------------------------------------------------- every time step (called from channels)
    def observe_base(self, t: int):
        s = self.vspec
        alive = [d for d in self.drones if d.alive]
        if not s.fixed:
            self.update_modes(t)
        if t % self.cfg.coord_every == 0:
            for k in range(len(self.gmode)):
                sh, n = self.share_of(k, t)
                self.share_log.append([t, k, self.gmode[k], None if sh is None else round(sh, 3), n])
        for d in alive:
            aid = d.aid
            contact = bool(self.connected.get(aid))
            if d.idle:
                self.idle_since.setdefault(aid, t)
            else:
                self.idle_since.pop(aid, None)
                self.timed_out.discard(aid)
            follow = self.gmode[self.group_of[aid]] == "follow"
            if d.idle and follow and contact and t - self.idle_since[aid] >= self.patience_steps:
                self.timed_out.add(aid)      # a full round without an order: it decides for itself this time
            want = "central" if (follow and contact and aid not in self.timed_out) else "roost"
            if want != self.dmode[aid]:
                self.dmode[aid] = want
                if want == "roost" and d.task and d.task["kind"] == "reconnect":
                    d.idle, d.task = True, None
        cen = sum(1 for d in alive if self.dmode[d.aid] == "central")
        self.count_log.append([t, cen, len(alive) - cen])
        self.olog.append([t, cen, len(alive) - cen, None])
        for d in alive:
            self.mode_ticks[self.dmode[d.aid]] += 1

    # ---------------------------------------------------------------- channels (as adapt-v2)
    def channels(self, t: int):
        if self.spec.relay != "contact":
            return super().channels(t)
        keep = {d.aid: d.seen.copy() for d in self.drones if d.alive and self.dmode.get(d.aid) == "central"}
        super().channels(t)
        for aid, seen in keep.items():                    # drones that follow do not take their neighbours' coverage
            if self.dmode.get(aid) == "central":
                self.drones[aid].seen[...] = seen

    # ---------------------------------------------------------------- decisions
    def decide(self, t: int):
        alive = [d for d in self.drones if d.alive]
        roost = [d for d in alive if self.dmode[d.aid] == "roost"]
        if not roost and not self.vspec.veto:             # every drone follows: the coordinator's path, call for call
            self.org = self.central_org
            return self._Base.decide(self, t)
        self.org = self.central_org
        ready = [d for d in alive if self.dmode[d.aid] == "central" and d.idle]
        if self.vspec.shadow:                             # orders for drones that decide for themselves: scored only
            ready += [d for d in roost if d.idle and self.connected.get(d.aid)]
            ready.sort(key=lambda d: d.aid)
        self.vetoed = set()
        if ready and t % self.cfg.coord_every == 0:
            self.coordinate(ready, t)
        for aid in self.vetoed:                           # an unusable order: the drone decides for itself this time
            self.dmode[aid] = "roost"
        own = [d for d in alive if self.dmode[d.aid] == "roost" and d.idle]
        if own:
            self.org = self.roost_org
            self.decide_self(own, t)

    def assign(self, d, choice: tuple, t: int, src_override=None):
        self.idle_since.pop(d.aid, None)                  # an order or an own decision: the wait for an order restarts
        self.timed_out.discard(d.aid)
        return super().assign(d, choice, t, src_override) if src_override is not None else super().assign(d, choice, t)

    def coordinate(self, ready: list, t: int):
        shadow = {o.aid for o in ready if self.dmode.get(o.aid) != "central"}
        held = set(getattr(self, "_deferred_now", ()))    # replies the event layer delays (scored at delivery)
        veto = self.vspec.veto
        snap = {o.aid: (o.seen.copy(), dict(o.known)) for o in ready if (o.aid in shadow or veto) and o.aid not in held}
        n0 = len(self.choices)
        had, prev = "assign" in self.__dict__, self.assign
        extra, scored, off_now = {}, {}, set(shadow - held)

        def hook(d, choice, tt, src_override=None):
            scored[d.aid] = self.score(d, choice, tt, extra)
            if veto and not scored[d.aid][0] and d.aid not in held and d.aid not in shadow:
                self.vetoed.add(d.aid)                    # not carried out; the drone decides for itself this time
                off_now.add(d.aid)
            off = d.aid in off_now
            if choice[0] == "site" and (d.aid in shadow or d.aid in held) and scored[d.aid][0]:
                extra[choice[1][0]] = extra.get(choice[1][0], 0) + 1
            if off:
                return None                               # scored, not carried out
            return prev(d, choice, tt, src_override) if src_override is not None else prev(d, choice, tt)

        self.assign = hook
        try:
            out = super().coordinate(ready, t)
        finally:
            if had:
                self.assign = prev
            else:
                self.__dict__.pop("assign", None)
        rows, keep = self.choices[n0:], []
        for row in rows:
            aid = row[1]
            if aid in scored and not row[5]:
                scored[aid] = (False, "unreadable")
            if aid not in off_now:
                keep.append(row)                          # an order that is not carried out is not a decision of the drone
        self.choices[n0:] = keep
        self.counts["decisions"] -= len(rows) - len(keep)
        for aid, (seen, known) in snap.items():           # ... and leaves its map and its record as they were
            if aid not in off_now:
                continue
            d = self.drones[aid]
            d.seen[...] = seen
            d.known.clear()
            d.known.update(known)
        for o in ready:
            ok, why = scored.get(o.aid, (False, "unreadable"))
            if o.aid in held:
                self.pending[o.aid] = (ok, why)
            else:
                self.record_order(o.aid, t, ok, why)
            if o.aid in shadow:
                self.order_log["shadow"] += 1
            elif o.aid in self.vetoed:
                self.order_log["vetoed"] = self.order_log.get("vetoed", 0) + 1
        return out

    def run(self) -> dict:
        res = super().run()
        tot = sum(self.mode_ticks.values())
        res["adapt_v3"] = {"spec": dataclasses.asdict(self.vspec), "groups": len(self.gmode), "changes": self.changes,
                           "n_changes": len(self.changes),
                           "left": sum(1 for c in self.changes if c[3] == "self"),
                           "returned": sum(1 for c in self.changes if c[3] == "follow"),
                           "final": list(self.gmode), "counts": self.count_log, "shares": self.share_log,
                           "orders": dict(self.order_log),
                           "follow_share": (self.mode_ticks["central"] / tot) if tot else None}
        return res


@functools.lru_cache(maxsize=None)
def span_class(D: int):
    from . import span as SP
    return type("SpanAdaptV3", (_V3, MA.span_class(D)), {"_Base": SP.classes(D).Base})


def make_span_cfg(cfg, spec, engine, seed: int):
    return span_class(cfg.districts)(cfg, engine, seed, get_spec(spec))


def make_span(world: str, n: int, spec, engine, seed: int, base_reach: bool = True, coord_floor: int = 2000):
    from . import span as SP
    return make_span_cfg(SP.span_config(world, n, base_reach, coord_floor), spec, engine, seed)
