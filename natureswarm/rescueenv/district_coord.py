"""Coordinators for each district (round 28; registered in registrations/prereg_r28_district_coord.md).

The mock referees of round 27 asked for a sharded coordinator that keeps the standard coordinator's prompt: the
per-district coordinators of rescueenv/centre_plus.py (centre-shard) read a compact state table, which already cost a
single coordinator about 11 points with eight drones. Design `district-coord`: at every decision epoch of the standard
coordinator (every coord_every = 2 ticks, from the base, over the base station network that reaches every drone), one
coordinator call per district with idle drones, all calls of an epoch in parallel. The call of district k is the
standard coordinator call (rescueenv/span.py _SpanMission.coordinate) restricted to district k: the drones in it (by
their reported position), the victim sites reported in it, the coverage of its 16 areas, the fire in it, and a menu of
its 16 areas (the standard shuffle), its sites, relay and return; it orders only the idle drones in district k. The
system prompt is the standard coordinator's with two changes when D > 1: it names the district and says that every
district has its own coordinator. Nothing else changes: the parser, the reply budget rule, the default for a missing
order (the last option, return to base), the knowledge that comes with an order and the mechanism log (one row per
call; the agent id of district k's call is -1 - k, so with one district the call is the standard coordinator's call,
with the same per-call sampling seed; tests/test_district_coord.py checks that with D = 1 the prompts are identical).

The class is cloned with rescueenv/span.py clone_class onto classes(D).Rescue with this module's globals patched for the
D-district map (GEO, AREAS, place, ...), as span.py does for its own classes.
"""
from __future__ import annotations

import functools
import random
import sys

import numpy as np

from natureswarm.natureenv.common import FORMAT_RULES, Decision, parse_orders, stable_seed

from . import span as RS
from .mission import Know, reason_code
from .world import AREAS, place  # noqa: F401  (patched per map)

GEO = None                 # patched per map
DESIGN = "district-coord"


class _District:
    def coord_system_k(self, k: int) -> str:
        s = self.coord_system()
        if GEO.D == 1:
            return s
        name = GEO.names[k]
        for old, new in (("You coordinate a team of",
                          f"You coordinate the drones in district {name}, part of a team of"),
                         ("so you hear every drone and can order every drone.",
                          "so you hear every drone in your district and can order it."),
                         ("You read the drones' reports and assign each idle drone one option.",
                          "Every district has its own coordinator. You read the reports of the drones in your district "
                          "and assign each idle drone there one option among your district's areas and sites.")):
            assert old in s, old
            s = s.replace(old, new)
        return s

    def coordinate(self, ready: list, t: int):
        by = {}
        for o in ready:
            by.setdefault(GEO.district_of(o.pos), []).append(o)
        conn = [o for o in self.drones if o.alive and self.connected[o.aid]]
        all_sites = sorted((sid for sid, k in self.board.items() if k.waiting > 0),
                           key=lambda s: (self.board[s].tick, s))
        burning = self.burning_areas() if self.cfg.fire_ignitions > 0 else []
        decs, metas = [], []
        for k in sorted(by):
            rdy = by[k]
            rng = random.Random(stable_seed(self.seed, t, "coord-order"))
            lines = []
            for o in self.drones:
                if o.alive and self.connected[o.aid]:
                    if GEO.district_of(o.pos) != k:
                        continue
                    lines.append(f"- drone {o.aid}: {GEO.here(o.pos)}, battery {int(o.battery)} "
                                 f"ticks, {'idle, awaiting orders' if o in rdy else self.status(o)}")
                elif o.aid in self.last_report:
                    tk, pos, st, b = self.last_report[o.aid]
                    if GEO.district_of(pos) != k:
                        continue
                    if self.cfg.base_reach:
                        lines.append(f"- drone {o.aid}: lost contact at tick {tk} (last report: {GEO.here(pos)}, {st})")
                    else:
                        lines.append(f"- drone {o.aid}: out of radio range since tick {tk} (last report: "
                                     f"{GEO.here(pos)}, {st})")
                elif GEO.district_of(o.pos) == k:
                    lines.append(f"- drone {o.aid}: out of radio range, no report yet")
            sites = [s for s in all_sites if GEO.district_of(self.board[s].pos) == k]
            slines = []
            for sid in sites:
                kn = self.board[sid]
                h = self.heading_to(sid, conn)
                slines.append(f"- the site {place(kn.pos)}: {self.counts_text(kn.normal, kn.trapped)} (reported at tick "
                              f"{kn.tick}); {h} drone{'s' if h != 1 else ''} heading there or working there"
                              f"{self.fire_note(kn.pos)}")
            mine = GEO.district_areas(k)
            cov = ", ".join(f"{AREAS[a]} {self.seen_pct(self.board_seen, a)}%" for a in mine)
            loc = list(mine)
            rng.shuffle(loc)
            menu = [("search", a, f"Search the {AREAS[a]} area") for a in loc]
            places = [("site", (sid, self.board[sid].pos, "base"),
                       f"Go to the site {place(self.board[sid].pos)} and rescue the victims there") for sid in sites]
            rng.shuffle(places)
            menu += places
            menu.append(("relay", None, f"Hold position as a radio relay for {self.cfg.relay_ticks} ticks"))
            menu.append(("return", None, "Return to base to recharge (at base: wait 2 ticks)"))
            fire = ""
            if self.cfg.fire_ignitions > 0:
                on = [a for a in burning if a in mine]
                fire = ("Fire: burning in the " + ", ".join(AREAS[a] for a in on) + " area"
                        + ("s" if len(on) > 1 else "") + ".\n") if on else "Fire: nothing is burning now.\n"
            body = (f"Tick {t} of {self.cfg.ticks}.\n{fire}Drones:\n" + "\n".join(lines)
                    + "\nVictim sites reported to base:\n" + ("\n".join(slines) if slines else "none")
                    + f"\nArea coverage known to base: {cov}.\n"
                    + "\nIdle drones awaiting orders: " + ", ".join(str(o.aid) for o in rdy) + ".\n"
                    + "Options for every idle drone (the same numbers for all drones):\n"
                    + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(menu))
                    + "\n\nAssign every idle drone one option.\n"
                    + FORMAT_RULES.replace("each on its own line", "one per drone")
                    + "\n" + "\n".join(f"DRONE {o.aid}: <option number>" for o in rdy))
            decs.append(Decision(-1 - k, t, self.coord_system_k(k), body, len(menu), (), default=1))
            metas.append((k, rdy, menu, sites, body))
        keep = self.engine.max_output_tokens
        most = max(len(m[1]) for m in metas)
        self.engine.max_output_tokens = max(keep, 600, 40 * most)
        if self.cfg.coord_floor:
            self.engine.max_output_tokens = max(self.engine.max_output_tokens, self.cfg.coord_floor + 40 * most)
        self.engine.run(decs)
        self.engine.max_output_tokens = keep
        self.counts["coord_calls"] += len(decs)
        for (k, rdy, menu, sites, body), dec in zip(metas, decs):
            if self.engine.policy is not None:
                got = {o.aid: dec.out[f"drone{o.aid}"] for o in rdy if dec.out.get(f"drone{o.aid}") is not None}
            else:
                got = parse_orders(dec.raw, "DRONE", [o.aid for o in rdy])
            miss = sum(1 for o in rdy if not 1 <= got.get(o.aid, 0) <= len(menu))
            self.counts["unread_orders"] += miss
            self.engine.order_failures += miss
            self._cur_call = self.log_call(-1 - k, t, len(rdy), len(menu), len(sites), miss, len(body) + len(dec.system))
            for o in rdy:
                n = got.get(o.aid, len(menu))
                choice = menu[n - 1] if 1 <= n <= len(menu) else menu[-1]
                np.maximum(o.seen, self.board_seen, out=o.seen)
                if choice[0] == "site":
                    sid = choice[1][0]
                    o.known[sid] = Know(self.board[sid].pos, self.board[sid].normal, self.board[sid].trapped,
                                        self.board[sid].tick, "base")
                self.counts["decisions"] += 1
                self.choices.append((t, o.aid, reason_code(o.reason), choice[0], "base" if choice[0] == "site" else "",
                                     int(1 <= n <= len(menu))))
                self.assign(o, choice, t)
        self._cur_call = -1


@functools.lru_cache(maxsize=None)
def district_class(D: int):
    C = RS.classes(D)
    gs = RS._glob(sys.modules[__name__], C.geo.patch())
    return RS.clone_class(_District, (C.Rescue,), gs, "SpanDistrict")


def make_cfg(cfg, engine, seed: int, coupled: bool = False):
    from .orgs import ORGS
    cls = district_class(cfg.districts)
    if coupled:
        from . import coupled as CW
        cls = CW.coupled_class(cls)
    return cls(cfg, ORGS["hierarchy"], engine, seed)
