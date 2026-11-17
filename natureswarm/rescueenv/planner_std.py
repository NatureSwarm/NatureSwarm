"""[In the paper: the greedy planner in the single-base missions and over slow links. Names: docs/name_mapping.md]

The greedy planner as the centre of the standard drone missions (pre-registered in
registrations/prereg_reviewer_checks.md, check B).

The greedy planner of the competent-centre study (rescueenv/centre_plus.py, design centre-greedy: greedy_plan() on the
state table that base_view() computes from what reached the base; no language model) was defined for the span worlds,
whose classes refuse phantom sites, faulty sensors and base failures. This module runs the same planner as the
coordinator of the standard RescueEnv missions (rescueenv/mission.py RescueMission: rescue-clustered and the
robustness missions rescue-basefail, rescue-blackout, rescue-misinfo) and of the realistic-constraint layer
(rescueenv/realtime.py RealRescue: rt-clustered-32/64, rt-wildfire-32/64). Only the coordinator's decision changes:

  standard missions and the idealized layer  RescueMission.decide() calls coordinate() every coord_every ticks with the
      idle drones connected to the base (none while the base is down); coordinate() builds the state table with
      centre_plus.base_view() (connected drones only, as the raw coordinator), plans with centre_plus.greedy_plan() and
      applies each order as RescueMission.coordinate() does (the base's map and the site's report come with it).
  realistic layer (mesh radio)  RealRescue.decide_coord() calls coord_call() with the coordinator's view (the latest
      report of each drone that reached the base over the mesh); coord_call() builds the same table from those reports
      (mesh_view(): sites from the base board, drones on a site or searching an area from the reports, idle drones at
      their reported position and battery) and queues the orders as RealRescue.queue_orders() does. The planner makes
      no model call, so the layer charges it no call time (its orders leave at once and travel over the mesh).

With one district, the standard radio and the standard reply budget the span class of centre-greedy is the standard
mission, and this class reproduces it exactly (tests/test_reviewer_checks.py). No existing module changes.
"""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np

from . import centre_plus as CP
from . import realtime as RT
from . import span as RS
from .mission import Know, RescueMission, reason_code
from .missions import ALL_MISSIONS
from .world import AREAS, area_of

DESIGN = "centre-greedy"
ORG = CP.ORGS[DESIGN]                                   # RescueOrg("centre-greedy", "hierarchy")
SEARCH_STATUS = {f"searching the {AREAS[a]} area": a for a in range(16)}   # RescueMission.status() of a search


def mesh_view(m, view: dict, ready: list) -> dict:
    """The state table of centre_plus.base_view() from the coordinator's view of the realistic layer (aid -> latest
    report at base) instead of the live state of connected drones. ready: the aids the planner orders."""
    G = m.geo
    rs = set(ready)
    on_site = Counter(v["sid"] for a, v in view.items() if a not in rs and v.get("sid") is not None)
    searching = Counter(SEARCH_STATUS[v["status"]] for a, v in view.items()
                        if a not in rs and v.get("status") in SEARCH_STATUS)
    sites = []
    for sid, k in sorted(m.board.items(), key=lambda kv: (G.district_of(kv[1].pos), kv[1].pos, kv[0])):
        if k.waiting <= 0:
            continue
        need = k.normal + 2 * k.trapped
        f = m.fire_dist(k.pos)
        sites.append({"sid": sid, "pos": k.pos, "district": G.district_of(k.pos), "normal": k.normal,
                      "trapped": k.trapped, "tick": k.tick, "on": on_site.get(sid, 0),
                      "needed": max(0, need - on_site.get(sid, 0)), "fire": f if f is not None and f <= 4 else None})
    idle = [{"aid": a, "pos": tuple(view[a]["pos"]), "district": G.district_of(view[a]["pos"]),
             "battery": int(view[a]["battery"]), "at_base": bool(G.on_base(view[a]["pos"]))} for a in ready]
    cov = {a: m.seen_pct(m.board_seen, a) for a in G.all_areas()}
    fire = list(m.burning_areas()) if (m.cfg.fire_ignitions > 0 and m.burn.any()) else []
    return {"sites": sites, "idle": idle, "coverage": cov, "searching": dict(searching), "fire": fire,
            "fire_set": set(fire)}


class _Planner:
    """The greedy planner in place of the coordinator's model call (mixin before RescueMission or RealRescue)."""

    geo = RS.geometry(1)                                # the standard map as the span geometry with one district

    def burning_areas(self) -> list:
        return sorted({area_of((int(x), int(y))) for x, y in zip(*self._fire_xy)} - {-1})

    def coordinate(self, ready: list, t: int):
        view = CP.base_view(self, ready)
        plan = CP.greedy_plan(self, view, ready)
        self.counts["coord_calls"] += 1
        for o in ready:                                 # as RescueMission.coordinate() applies an order
            choice = plan[o.aid]
            np.maximum(o.seen, self.board_seen, out=o.seen)
            if choice[0] == "site":
                sid = choice[1][0]
                o.known[sid] = Know(self.board[sid].pos, self.board[sid].normal, self.board[sid].trapped,
                                    self.board[sid].tick, "base")
            self.counts["decisions"] += 1
            self.choices.append((t, o.aid, reason_code(o.reason), choice[0], "base" if choice[0] == "site" else "", 1))
            self.assign(o, choice, t)

    def coord_call(self, view: dict, ready: list, t: int, _):
        """The realistic layer's coordinator call: the plan on the reported state; orders queued as
        RealRescue.queue_orders() does, leaving at once (no model call, no call time)."""
        tv = mesh_view(self, view, ready)
        plan = CP.greedy_plan(self, tv, [SimpleNamespace(aid=a) for a in ready])
        self.counts["coord_calls"] += 1
        orders = []
        for a in ready:
            choice = plan[a]
            k = None
            if choice[0] == "site":
                b = self.board[choice[1][0]]
                k = (b.pos, b.normal, b.trapped, b.tick)
            based = view[a]["tt"] if self.mesh is not None else t
            orders.append({"aid": a, "choice": choice, "know": k, "based_on": based, "t": t, "ok": 1})
            self.ordered[a] = based
        self.outbox.append((t, orders, self.board_seen.copy()))
        return 0


class StdPlanner(_Planner, RescueMission):
    """The greedy planner as the centre of a standard RescueEnv mission."""


class RealPlanner(_Planner, RT.RealRescue):
    """The greedy planner as the centre of a realistic-constraint mission."""


def make(mission: str, engine, seed: int, constraints=None):
    """A standard mission (constraints None) or a realistic-constraint mission (rescueenv/realtime.py MISSIONS or any
    standard mission, under the given Constraints) with the greedy planner as its centre."""
    cfg = RT.MISSIONS[mission] if mission in RT.MISSIONS else ALL_MISSIONS[mission]
    if constraints is None:
        return StdPlanner(cfg, ORG, engine, seed)
    return RealPlanner(cfg, ORG, engine, seed, constraints)


def no_call(d, rng):
    raise AssertionError("the greedy planner makes no model call")

