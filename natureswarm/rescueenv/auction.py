"""A classical decentralized task-allocation baseline for RescueEnv: consensus-based auctions (round 34).

The mock referees of v78 asked for a comparison with multi-robot task allocation from robotics, such as the
consensus-based bundle algorithm (CBBA; Choi, Brunet and How, IEEE Transactions on Robotics 25, 912-926, 2009) and
market-based auctions. Design `auction` (no language model):

  information  drones connected by radio (directly, through other drones, or through a base station that is up) pool
               their records each time step: the newest report of every victim site any of them knows (newest
               observation wins, so a report that a site is empty replaces an older one with victims waiting) and the
               union of their maps of searched cells. Every member keeps the pooled records when the group later
               splits. This is the communication CBBA assumes: agents exchange information and bids with the agents
               they are connected to until they agree.
  assignment   the idle drones of each connected group agree on one conflict-free assignment by a sequential greedy
               auction, the assignment to which CBBA converges for single tasks (Choi et al., 2009): the pair of idle
               drone and site with the smallest distance wins first, a site takes drones up to its need (victims
               waiting plus one more for each trapped victim, minus the drones of the group already working at it or
               flying to it), a drone with a low battery recharges, and every other idle drone takes the nearest area
               not fully searched that no drone of its group is searching. These are the rules of the greedy planner
               (rescueenv/centre_plus.py greedy_plan), run by each connected group on its own records.

With the base network reaching every drone (the district worlds' default) all drones form one group and the auction
equals the greedy planner on the pooled records. When the base falls silent or radio range is cut, groups split and
each assigns on what it has heard, as decentralized auctions do. Drones decide when idle, at every time step.

The mixin goes before a RescueMission class (the standard 8-drone missions) or a district-world class of
rescueenv/span.py classes(D); org kind "solitary" (no channel), so only decide() changes.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from . import centre_plus as CP
from . import span as RS
from .mission import Know, RescueMission, reason_code
from .orgs import RescueOrg
from .world import area_of

DESIGN = "auction"
ORG = RescueOrg(DESIGN, "solitary")


class _Auction:
    """decide() of the consensus-based auction (see the module docstring)."""

    def _geo(self):
        g = getattr(self, "geo", None)
        return g if g is not None else RS.geometry(1)

    def _groups(self) -> dict:
        out = defaultdict(list)
        for d in self.drones:
            if d.alive:
                out[self.comp.get(d.aid, ("alone", d.aid))].append(d)
        return out

    def _pool(self, members: list, t: int):
        """Every member takes the newest report of each site any member holds and the union of their searched maps."""
        best = {}
        for d in members:
            for sid, k in d.known.items():
                if sid not in best or k.tick > best[sid][1].tick:
                    best[sid] = (d.aid, k)
        seen = members[0].seen.copy()
        for d in members[1:]:
            np.maximum(seen, d.seen, out=seen)
        for d in members:
            for sid, (aid, k) in best.items():
                own = d.known.get(sid)
                if own is None or own.tick < k.tick:
                    d.known[sid] = k if aid == d.aid else Know(k.pos, k.normal, k.trapped, k.tick, "peer")
            d.seen[...] = seen
        self.counts["auction_pools"] = self.counts.get("auction_pools", 0) + int(len(members) > 1)
        return seen

    def _view(self, members: list, ready: list, seen) -> dict:
        G = self._geo()
        busy = [o for o in members if not o.idle and o.task]
        on_site = Counter(o.task["sid"] for o in busy if o.task.get("kind") in ("site", "stage"))
        searching = Counter(o.task["area"] for o in busy if o.task.get("kind") == "search")
        known = {}
        for d in members:                                     # identical after pooling; read from the first
            known = d.known
            break
        sites = []
        for sid, k in sorted(known.items(), key=lambda kv: (G.district_of(kv[1].pos), kv[1].pos, kv[0])):
            if k.waiting <= 0:
                continue
            need = k.normal + 2 * k.trapped
            f = self.fire_dist(k.pos)
            sites.append({"sid": sid, "pos": k.pos, "district": G.district_of(k.pos), "normal": k.normal,
                          "trapped": k.trapped, "tick": k.tick, "on": on_site.get(sid, 0),
                          "needed": max(0, need - on_site.get(sid, 0)), "fire": f if f is not None and f <= 4 else None})
        idle = [{"aid": o.aid, "pos": o.pos, "district": G.district_of(o.pos), "battery": int(o.battery),
                 "at_base": bool(G.on_base(o.pos))} for o in ready]
        cov = {a: self.seen_pct(seen, a) for a in G.all_areas()}
        fire = list(self.burning_areas()) if (self.cfg.fire_ignitions > 0 and self.burn.any()) else []
        return {"sites": sites, "idle": idle, "coverage": cov, "searching": dict(searching), "fire": fire,
                "fire_set": set(fire)}

    def decide(self, t: int):
        if not any(d.alive and d.idle for d in self.drones):
            return
        for _, members in sorted(self._groups().items(), key=lambda kv: min(d.aid for d in kv[1])):
            ready = [d for d in members if d.idle]
            if not ready:
                continue
            seen = self._pool(members, t)
            view = self._view(members, ready, seen)
            plan = CP.greedy_plan(_GeoView(self, self._geo()), view, ready)
            for d in ready:
                choice = plan[d.aid]
                if choice[0] == "site":
                    sid = choice[1][0]
                    k = d.known[sid]
                    choice = ("site", (sid, k.pos, "self" if k.src == "self" else "peer"), choice[2])
                self.counts["decisions"] += 1
                d.decisions += 1
                self.choices.append((t, d.aid, reason_code(d.reason), choice[0],
                                     choice[1][2] if choice[0] == "site" else "", 1))
                self.assign(d, choice, t)


class _GeoView:
    """The mission seen through a given geometry (greedy_plan reads m.geo and m.cfg)."""

    def __init__(self, m, geo):
        self._m, self.geo = m, geo

    def __getattr__(self, k):
        return getattr(self._m, k)


class StdAuction(_Auction, RescueMission):
    """The auction on a standard 8-drone RescueEnv mission."""

    def burning_areas(self) -> list:                        # as rescueenv/planner_std.py (the district worlds have it)
        return sorted({area_of((int(x), int(y))) for x, y in zip(*self._fire_xy)} - {-1})


_SPAN = {}


def span_class(D: int):
    """The auction in the D-district world (a plain subclass of rescueenv/span.py classes(D).Rescue)."""
    if D not in _SPAN:
        _SPAN[D] = type("SpanAuction", (_Auction, RS.classes(D).Rescue), {})
    return _SPAN[D]


def make_cfg(cfg, engine, seed: int):
    if getattr(cfg, "districts", 0):
        return span_class(cfg.districts)(cfg, ORG, engine, seed)
    return StdAuction(cfg, ORG, engine, seed)
