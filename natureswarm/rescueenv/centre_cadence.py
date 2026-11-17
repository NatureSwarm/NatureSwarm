"""[In the paper: the matched control: the coordinator with district options and a decision at every time step. Names: docs/name_mapping.md]

A coordinator with the drones' district menus and a one-tick cadence (P-cadence; pre-registered in
registrations/prereg_p-cadence.md).

In the span worlds (rescueenv/span.py) the raw-report coordinator (design hierarchy) differs from a decentralized drone
in two ways besides who decides: it chooses for every idle drone from one menu holding every district's 16 areas and
every reported site, and it decides only every coord_every = 2 ticks, while a drone chooses among its own district's
options whenever it is idle. This module adds one design that removes both asymmetries and changes nothing else:

  centre-local1  the raw-report coordinator (the same system prompt, the same drone list, site list and coverage line,
                 one call for all idle drones, the same order format 'DRONE id: option'), with
                 (i) district menus: each idle drone's options are the 16 areas of the district it is in (in the
                     standard coordinator's shuffle of that district), the reported sites with victims waiting in that
                     district (in the standard coordinator's shuffle of the sites), holding as a relay and returning
                     to base; the prompt lists one numbered menu per district that has idle drones, naming its drones;
                 (ii) a one-tick cadence: coord_every = 1, so the coordinator may decide on every tick with idle drones.

With one district (8 drones) the district menu is the standard menu and the prompt is the standard coordinator's prompt
byte for byte, so with coord_every = 2 the design reproduces the stored 8-drone coordinator episodes exactly (tested
from the call cache); with 8 drones the arm differs from the stored coordinator in cadence only.

Everything else is the span coordinator's: the reply budget rule of amendment A1 (the larger of the engine budget, 600,
40 per idle drone ordered and coord_floor + 40 per idle drone ordered), the parser, the default for a missing or
out-of-range order (return to base: the last option of the drone's menu), the knowledge that comes with an order (the
base's coverage map and the ordered site's report) and the mechanism log (one row per call, with the length of the
longest district menu as the menu size, and one row per assignment). The class is a plain subclass of
rescueenv/span.py classes(D).Rescue; the reports and the menu come from rescueenv/centre_batched.py reports(), which
rebuilds the standard coordinator's prompt exactly. Mechanism log addition: result["span"]["local"], one row per call
(LOCAL_ROW).
"""
from __future__ import annotations

import numpy as np

from natureswarm.natureenv.common import FORMAT_RULES, Decision, parse_orders

from . import centre_batched as CB
from . import span as RS
from .mission import Know, reason_code
from .orgs import RescueOrg

DESIGN = "centre-local1"
LABEL = "coordinator with district menus and a one-tick cadence"
ORG = RescueOrg(DESIGN, "hierarchy")          # kind hierarchy: the coordinator's decision epochs
COORD_EVERY = 1
RULES = FORMAT_RULES.replace("each on its own line", "one per drone")
LOCAL_ROW = ["t", "call", "districts", "ordered", "menu_max", "menu_full", "prompt_chars"]


def district_menus(m, menu: list, ready: list) -> dict:
    """{district: its menu} for the districts with idle drones: from the full menu (areas district by district in the
    standard shuffle, then the shuffled sites, relay, return) the district's areas and sites, in that order, then relay
    and return."""
    G = m.geo
    out = {}
    for k in sorted({G.district_of(o.pos) for o in ready}):
        loc = [x for x in menu if x[0] == "search" and x[1] // 16 == k]
        loc += [x for x in menu if x[0] == "site" and G.district_of(x[1][1]) == k]
        loc += [x for x in menu if x[0] in ("relay", "return")]
        out[k] = loc
    return out


def body(m, head: str, menu: list, menus: dict, ready: list) -> str:
    asks = "\n".join(f"DRONE {o.aid}: <option number>" for o in ready)
    ids = ", ".join(str(o.aid) for o in ready)
    if m.geo.D == 1:                                  # the standard coordinator's prompt, byte for byte
        return (head + "\nIdle drones awaiting orders: " + ids + ".\n"
                + "Options for every idle drone (the same numbers for all drones):\n"
                + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(menu))
                + "\n\nAssign every idle drone one option.\n" + RULES + "\n" + asks)
    G = m.geo
    parts = []
    for k, loc in menus.items():
        mine = [o for o in ready if G.district_of(o.pos) == k]
        who = ", ".join(str(o.aid) for o in mine)
        parts.append(f"Options for the idle drones in district {G.names[k]} (drone{'s' if len(mine) != 1 else ''} "
                     f"{who}):\n" + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(loc)))
    return (head + "\nIdle drones awaiting orders: " + ids + ".\n"
            + "Each idle drone chooses among the options of the district it is in; the numbers refer to the list of "
              "that drone's district.\n"
            + "\n\n".join(parts)
            + "\n\nAssign every idle drone one option from the list of its district.\n" + RULES + "\n" + asks)


class _Local:
    """centre-local1: the raw-report coordinator with district menus (the cadence is the config's coord_every)."""

    def coordinate(self, ready: list, t: int):
        head, menu, sites = CB.reports(self, ready, t)
        menus = district_menus(self, menu, ready)
        own = {o.aid: menus[self.geo.district_of(o.pos)] for o in ready}
        text = body(self, head, menu, menus, ready)
        system = self.coord_system()
        width = max(len(v) for v in menus.values())
        dec = Decision(-1, t, system, text, width, (), default=1)
        keep = self.engine.max_output_tokens
        self.engine.max_output_tokens = max(keep, 600, 40 * len(ready))
        if self.cfg.coord_floor:                                          # amendment A1
            self.engine.max_output_tokens = max(self.engine.max_output_tokens, self.cfg.coord_floor + 40 * len(ready))
        try:
            self.engine.run([dec])
        finally:
            self.engine.max_output_tokens = keep
        self.counts["coord_calls"] += 1
        if self.engine.policy is not None:
            got = {o.aid: dec.out[f"drone{o.aid}"] for o in ready if dec.out.get(f"drone{o.aid}") is not None}
        else:
            got = parse_orders(dec.raw, "DRONE", [o.aid for o in ready])
        miss = sum(1 for o in ready if not 1 <= got.get(o.aid, 0) <= len(own[o.aid]))
        self.counts["unread_orders"] += miss
        self.engine.order_failures += miss
        self._cur_call = self.log_call(-1, t, len(ready), width, len(sites), miss, len(text) + len(system))
        self.__dict__.setdefault("_local_rows", []).append(
            [t, self._cur_call, len(menus), len(ready), width, len(menu), len(text)])
        for o in ready:                               # as rescueenv/span.py: knowledge, counts, choices, assignment
            loc = own[o.aid]
            n = got.get(o.aid, len(loc))
            ok = 1 <= n <= len(loc)
            choice = loc[n - 1] if ok else loc[-1]
            np.maximum(o.seen, self.board_seen, out=o.seen)        # the order comes with the base's map
            if choice[0] == "site":
                sid = choice[1][0]
                o.known[sid] = Know(self.board[sid].pos, self.board[sid].normal, self.board[sid].trapped,
                                    self.board[sid].tick, "base")
            self.counts["decisions"] += 1
            self.choices.append((t, o.aid, reason_code(o.reason), choice[0], "base" if choice[0] == "site" else "",
                                 int(ok)))
            self.assign(o, choice, t)
        self._cur_call = -1

    def run(self) -> dict:
        res = super().run()
        res["span"]["local"] = self.__dict__.get("_local_rows", [])
        res["span"]["local_cols"] = LOCAL_ROW
        return res


_CLASSES = {}


def local_class(D: int):
    """The centre-local1 class of the D-district world: a plain subclass of rescueenv/span.py classes(D).Rescue."""
    if D not in _CLASSES:
        _CLASSES[D] = type("CentreLocal1", (_Local, RS.classes(D).Rescue), {})
    return _CLASSES[D]


def make_cfg(cfg, engine, seed: int):
    return local_class(cfg.districts)(cfg, ORG, engine, seed)


def make(world: str, n: int, engine, seed: int, base_reach: bool = True, coord_floor: int = 2000,
         coord_every: int = COORD_EVERY):
    return make_cfg(RS.span_config(world, n, base_reach, coord_floor, coord_every=coord_every), engine, seed)
