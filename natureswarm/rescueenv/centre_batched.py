"""[In the paper: the batched coordinator. Names: docs/name_mapping.md]

A batched coordinator in the span-of-control worlds (pre-registered in registrations/prereg_batched_centre.md).

The span study's coordinator (rescueenv/span.py, design hierarchy) reads every report and writes the orders of every
idle drone in one reply per decision tick: with 128 drones a reply carries about 37 orders on average (128 at tick 0).
This module adds one design that keeps that coordinator and changes only how many orders one reply carries:

  centre-batched  the same raw-report coordinator, called once per batch of at most BATCH = 8 idle drones at each
                  decision tick (idle drones sorted by drone id and cut into consecutive groups of 8; the calls of a
                  tick are made one after another). Every call reads the single-call coordinator's prompt (the same
                  drone list, site list, coverage line and menu of options, built from the state at the start of the
                  tick), with its list of drones to order restricted to its batch, plus, from the second call on, a
                  short section listing the orders already given at this tick in the earlier calls (drone: option and
                  the option's label; an unreadable order is listed as the return to base it became). With one batch
                  (at most 8 idle drones; every tick with 8 drones) the prompt, the system prompt, the call's agent
                  id (-1) and its seed are those of the single-call coordinator, byte for byte (tested).

Everything else is the span coordinator's: the system prompt (unchanged), the decision epochs (every coord_every = 2
ticks when drones are idle), the menu and its shuffles, the reply budget rule of amendment A1 applied to the call (the
larger of the engine budget, 600, 40 per drone ordered in the call and coord_floor + 40 per drone ordered in the call),
the parser (natureenv.common.parse_orders: 'DRONE id: option'), the default for a missing or out-of-range order (return
to base), the knowledge that comes with an order (the base's coverage map and the ordered site's report) and the
mechanism log (one row per call and per assignment). Call k of a tick (0-based) has agent id -1 - k. The span worlds
have no latency model, so more calls change the simulated time of nothing; batching costs only tokens.

How: reports() rebuilds the single-call coordinator's prompt up to its coverage line and its menu exactly as
rescueenv/span.py _SpanMission.coordinate does (the same lines in the same order, read through self.geo), body() adds
the orders section; the class is a plain subclass of rescueenv/span.py classes(D).Rescue. Mechanism log addition:
result["span"]["batched"], one row per call (BATCH_ROW).
"""
from __future__ import annotations

import random

import numpy as np

from natureswarm.natureenv.common import FORMAT_RULES, Decision, parse_orders, stable_seed

from . import span as RS
from .mission import Know, reason_code
from .orgs import RescueOrg

DESIGN = "centre-batched"
LABEL = "batched coordinator"
ORG = RescueOrg(DESIGN, "hierarchy")          # kind hierarchy: the coordinator's decision epochs
BATCH = 8                                     # idle drones ordered per call at most (an 8-drone team's coordinator)
GIVEN_HEAD = "Orders already given at this tick in the earlier calls (drone: option):"
BATCH_ROW = ["t", "call", "batch", "batches", "ordered", "given", "given_chars", "prompt_chars"]
RULES = FORMAT_RULES.replace("each on its own line", "one per drone")


def split(ready: list, size: int = BATCH) -> list:
    """The calls of one decision tick: the idle drones sorted by drone id, in consecutive batches of at most `size`."""
    order = sorted(ready, key=lambda o: o.aid)
    return [order[i:i + size] for i in range(0, len(order), size)]


def reports(m, ready: list, t: int) -> tuple:
    """(head, menu, sites) of the single-call coordinator at tick t: its prompt up to and including the coverage line,
    its menu of options and the reported sites it lists, as rescueenv/span.py _SpanMission.coordinate builds them (the
    same text, the same order, the same shuffles), read through m.geo."""
    G = m.geo
    rng = random.Random(stable_seed(m.seed, t, "coord-order"))
    lines = []
    for o in m.drones:
        if o.alive and m.connected[o.aid]:
            lines.append(f"- drone {o.aid}: {G.here(o.pos)}, battery {int(o.battery)} "
                         f"ticks, {'idle, awaiting orders' if o in ready else m.status(o)}")
        elif o.aid in m.last_report:
            tk, pos, st, b = m.last_report[o.aid]
            if m.cfg.base_reach:
                lines.append(f"- drone {o.aid}: lost contact at tick {tk} (last report: {G.here(pos)}, {st})")
            else:
                lines.append(f"- drone {o.aid}: out of radio range since tick {tk} (last report: "
                             f"{G.here(pos)}, {st})")
        else:
            lines.append(f"- drone {o.aid}: out of radio range, no report yet")
    conn = [o for o in m.drones if o.alive and m.connected[o.aid]]
    sites = sorted((sid for sid, k in m.board.items() if k.waiting > 0), key=lambda s: (m.board[s].tick, s))
    slines = []
    for sid in sites:
        k = m.board[sid]
        h = m.heading_to(sid, conn)
        slines.append(f"- the site {G.place(k.pos)}: {m.counts_text(k.normal, k.trapped)} (reported at tick {k.tick}); "
                      f"{h} drone{'s' if h != 1 else ''} heading there or working there{m.fire_note(k.pos)}")
    cov = ", ".join(f"{G.AREAS[a]} {m.seen_pct(m.board_seen, a)}%" for a in G.all_areas())
    areas = []
    for g in range(G.D):                               # the standard shuffle of 16 areas, district by district
        loc = G.district_areas(g)
        rng.shuffle(loc)
        areas += loc
    menu = [("search", a, f"Search the {G.AREAS[a]} area") for a in areas]
    places = [("site", (sid, m.board[sid].pos, "base"),
               f"Go to the site {G.place(m.board[sid].pos)} and rescue the victims there") for sid in sites]
    rng.shuffle(places)
    menu += places
    menu.append(("relay", None, f"Hold position as a radio relay for {m.cfg.relay_ticks} ticks"))
    menu.append(("return", None, "Return to base to recharge (at base: wait 2 ticks)"))
    fire = ""
    if m.cfg.fire_ignitions > 0:
        areas_on_fire = m.burning_areas()
        fire = ("Fire: burning in the " + ", ".join(G.AREAS[a] for a in areas_on_fire) + " area"
                + ("s" if len(areas_on_fire) > 1 else "") + ".\n") if areas_on_fire else "Fire: nothing is burning now.\n"
    head = (f"Tick {t} of {m.cfg.ticks}.\n{fire}Drones:\n" + "\n".join(lines)
            + "\nVictim sites reported to base:\n" + ("\n".join(slines) if slines else "none")
            + f"\nArea coverage known to base: {cov}.\n")
    return head, menu, sites


def given_section(menu: list, given: list) -> str:
    """The orders already given at this tick: one line per drone of the earlier calls, 'drone id: option. label'."""
    if not given:
        return ""
    return "\n" + GIVEN_HEAD + "\n" + "\n".join(f"- drone {aid}: {n}. {menu[n - 1][2]}" for aid, n in given)


def body(head: str, menu: list, batch: list, k: int, calls: int, given: list) -> str:
    """The prompt of call k (0-based) of `calls` at one tick. With one call: the single-call coordinator's prompt."""
    ids = ", ".join(str(o.aid) for o in batch)
    opts = "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(menu))
    asks = "\n".join(f"DRONE {o.aid}: <option number>" for o in batch)
    if calls == 1:
        return (head + "\nIdle drones awaiting orders: " + ids + ".\n"
                + "Options for every idle drone (the same numbers for all drones):\n" + opts
                + "\n\nAssign every idle drone one option.\n" + RULES + "\n" + asks)
    return (head + f"\nIdle drones awaiting orders in this call: {ids} (call {k + 1} of {calls} at this tick, in order "
                   "of drone id; the other idle drones are ordered in the other calls).\n"
            + "Options for every idle drone (the same numbers for all drones):\n" + opts + given_section(menu, given)
            + "\n\nAssign every idle drone of this call one option.\n" + RULES + "\n" + asks)


class _Batched:
    """centre-batched: the raw-report coordinator, one call per batch of at most BATCH idle drones."""

    def budget(self, idle: int) -> int:
        b = max(self.engine.max_output_tokens, 600, 40 * idle)
        if self.cfg.coord_floor:                       # amendment A1, applied to the drones ordered in the call
            b = max(b, self.cfg.coord_floor + 40 * idle)
        return b

    def read(self, dec, batch: list) -> dict:
        if self.engine.policy is not None:
            return {o.aid: dec.out[f"drone{o.aid}"] for o in batch if dec.out.get(f"drone{o.aid}") is not None}
        return parse_orders(dec.raw, "DRONE", [o.aid for o in batch])

    def coordinate(self, ready: list, t: int):
        head, menu, sites = reports(self, ready, t)
        system = self.coord_system()
        groups = split(ready, getattr(self, "batch_size", BATCH))
        given = []
        rows = self.__dict__.setdefault("_batch_rows", [])
        for k, batch in enumerate(groups):
            text = body(head, menu, batch, k, len(groups), given)
            dec = Decision(-1 - k, t, system, text, len(menu), (), default=1)
            keep = self.engine.max_output_tokens
            self.engine.max_output_tokens = self.budget(len(batch))
            try:
                self.engine.run([dec])
            finally:
                self.engine.max_output_tokens = keep
            self.counts["coord_calls"] += 1
            got = self.read(dec, batch)
            miss = sum(1 for o in batch if not 1 <= got.get(o.aid, 0) <= len(menu))
            self.counts["unread_orders"] += miss
            self.engine.order_failures += miss
            cid = self.log_call(-1 - k, t, len(batch), len(menu), len(sites), miss, len(text) + len(system))
            rows.append([t, cid, k, len(groups), len(batch), len(given), len(given_section(menu, given)), len(text)])
            self._cur_call = cid
            for o in batch:                            # as rescueenv/span.py: knowledge, counts, choices, assignment
                n = got.get(o.aid, len(menu))
                ok = 1 <= n <= len(menu)
                choice = menu[n - 1] if ok else menu[-1]
                np.maximum(o.seen, self.board_seen, out=o.seen)        # the order comes with the base's map
                if choice[0] == "site":
                    sid = choice[1][0]
                    o.known[sid] = Know(self.board[sid].pos, self.board[sid].normal, self.board[sid].trapped,
                                        self.board[sid].tick, "base")
                self.counts["decisions"] += 1
                self.choices.append((t, o.aid, reason_code(o.reason), choice[0], "base" if choice[0] == "site" else "",
                                     int(ok)))
                self.assign(o, choice, t)
                given.append((o.aid, n if ok else len(menu)))
            self._cur_call = -1

    def run(self) -> dict:
        res = super().run()
        res["span"]["batched"] = self.__dict__.get("_batch_rows", [])
        res["span"]["batched_cols"] = BATCH_ROW
        return res


# ----------------------------------------------------------------------------- classes and construction
_CLASSES = {}


def batched_class(D: int):
    """The centre-batched class of the D-district world: a plain subclass of rescueenv/span.py classes(D).Rescue."""
    if D not in _CLASSES:
        _CLASSES[D] = type("CentreBatched", (_Batched, RS.classes(D).Rescue), {})
    return _CLASSES[D]


def make_cfg(cfg, engine, seed: int, batch: int = BATCH):
    """batch (optional, v45 S3 'budget-matched'): the number of idle drones ordered per call at most; the default
    (BATCH = 8) leaves the design exactly as registered (no attribute is set, so every stored episode replays)."""
    m = batched_class(cfg.districts)(cfg, ORG, engine, seed)
    if batch != BATCH:
        if int(batch) < 1:
            raise ValueError("batch must be at least 1")
        m.batch_size = int(batch)
    return m


def make(world: str, n: int, engine, seed: int, base_reach: bool = True, coord_floor: int = 2000,
         batch: int = BATCH, **over):
    """over: further span_config fields (v45 S3 uses coord_every=1 with batch=1: one call per idle drone per tick)."""
    return make_cfg(RS.span_config(world, n, base_reach, coord_floor, **over), engine, seed, batch)
