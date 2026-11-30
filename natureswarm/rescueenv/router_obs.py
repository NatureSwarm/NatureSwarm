"""[In the paper: the switching design with signals each drone can observe, on which NatureSwarm with a coordinator is built. Names: docs/name_mapping.md]

Observable behaviour router for RescueEnv: round-3 control C1 (exploratory; written after the router's
confirmation, the round-3 review synthesis action 5d). The frozen router (rescueenv/router.py, never
edited) is left as it is.

The frozen router router-v2 reads the base-failure schedule of the mission (RescueMission.down reads cfg.base_down),
averages the share of disconnected drones over all drones at once, and switches every drone at once, including drones
out of radio range. This variant keeps router-v2's design (the coordinator by default, roost-v1 after a switch, relay
copies of the roost records while the coordinator runs, no return to the coordinator) and changes only what the
switch reads and whom it reaches. Each drone has its own mode and switches on what it has observed itself:

silence   a drone that has heard nothing from the base for `silence` ticks switches to the roost. While it works, the
          base sends a message to every drone connected to the base network once per coordination cycle
          (cfg.coord_every = 2 ticks: orders for idle drones, otherwise its board). k = 3 cycles = 6 ticks, so a drone
          switches after missing three consecutive messages; six ticks are also the time scale of router-v2's radio
          rule (60% of the last ten ticks out of range). A drone cannot tell a failed base from being out of range,
          so this one rule replaces router-v2's base-down and radio signals.
centre    the base sees that half of its last call's orders could not be read (router-v2's threshold); from then on its
          messages tell every drone they reach to work without it.
scale     the base must write 64 or more orders in one call (router-v2's threshold); announced in the same way.

Drones in central mode follow the coordinator exactly as in the coordinator design (an idle drone out of range flies
back toward base for orders). Drones in roost mode decide for themselves with the roost's prompt and options, and
their record also takes the coverage of the drones they are connected to. When every drone is in one mode the episode
makes exactly the calls of that design (tests/test_router_obs.py).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from natureswarm.natureenv.common import FORMAT_RULES, Decision
from natureswarm.natureenv.router import OFF

from . import roost as RR
from . import router as RT
from .mission import RescueMission, reason_code
from .missions import ALL_MISSIONS
from .orgs import RescueOrg


@dataclass(frozen=True)
class ObsRouterSpec:
    silence: int = 6              # ticks without a message from the base after which a drone switches
    fail_share: float = 0.5       # base: share of its last call's orders that could not be read
    scale_orders: int = 64        # base: idle connected drones it must assign in one call
    base: str = "roost-v1"        # the roost version used in roost mode


VERSIONS = {
    # round-3 control C1: router-v2 with observable, per-drone switching
    "router-obs": ObsRouterSpec(silence=6, fail_share=0.5, scale_orders=64),
}
ORGS = {name: RescueOrg(name, "router") for name in VERSIONS}
NO_SWITCH = ObsRouterSpec(silence=OFF, fail_share=OFF, scale_orders=OFF)
ALWAYS_ROOST = ObsRouterSpec(silence=OFF, fail_share=OFF, scale_orders=0)   # the base announces at tick 0
RECONNECT_NOTE = "You were flying back toward base for orders; you now work without a coordinator."


def get_spec(name_or_spec) -> ObsRouterSpec:
    return name_or_spec if isinstance(name_or_spec, ObsRouterSpec) else VERSIONS[name_or_spec]


class ObsRouterRescue(RT.RouterRescue):
    force_mixed = False           # tests: always take the per-drone decision path

    def __init__(self, cfg, engine, seed, ospec: ObsRouterSpec):
        RT.RouterRescue.__init__(self, cfg, engine, seed, ospec)    # uses ospec.base only
        self.ospec = ospec
        self.dmode = {d.aid: "central" for d in self.drones}
        self.last_heard = {d.aid: 0 for d in self.drones}
        self.alarm = set()                     # what the base itself has seen (latched): centre, scale
        self.dswitch = {}                      # aid -> [tick, reasons]
        self.dswitches = []                    # [tick, "central", "roost", reasons, aid]
        self.olog = []                         # [tick, central drones, roost drones, largest silence of a central drone]
        self.mode_ticks = {"central": 0, "roost": 0}

    # ---------------------------------------------------------------- what each drone observes
    def observe_base(self, t: int):
        alive = [d for d in self.drones if d.alive]
        if self.unread_last is not None and self.unread_last >= self.ospec.fail_share:
            self.alarm.add("centre")
        if sum(1 for d in alive if d.idle and self.connected.get(d.aid) and self.dmode[d.aid] == "central") \
                >= self.ospec.scale_orders:
            self.alarm.add("scale")
        beacon = t % self.cfg.coord_every == 0
        for d in alive:
            hears = beacon and bool(self.connected.get(d.aid))
            if hears:
                self.last_heard[d.aid] = t
            if self.dmode[d.aid] != "central":
                continue
            rs = sorted(self.alarm) if hears else []
            if t - self.last_heard[d.aid] >= self.ospec.silence:
                rs.append("silence")
            if rs:
                self.switch(d, t, rs)
        cen = [d for d in alive if self.dmode[d.aid] == "central"]
        self.olog.append([t, len(cen), len(alive) - len(cen), max((t - self.last_heard[d.aid] for d in cen), default=None)])
        for d in alive:
            self.mode_ticks[self.dmode[d.aid]] += 1

    def switch(self, d, t: int, rs: list):
        self.dmode[d.aid] = "roost"
        self.dswitch[d.aid] = [t, rs]
        self.dswitches.append([t, "central", "roost", rs, d.aid])
        if d.task and d.task["kind"] == "reconnect":     # it no longer needs orders
            d.idle, d.task = True, None
            d.reason = RECONNECT_NOTE

    def roost_drones(self) -> list:
        return [d for d in self.drones if d.alive and self.dmode[d.aid] == "roost"]

    # ---------------------------------------------------------------- channels
    def channels(self, t: int):
        self.observe_base(t)
        spec = self.spec
        self.org, self.spec = self.central_org, dataclasses.replace(spec, coverage=False)
        RR.RoostRescue.channels(self, t)       # the base board and relay copies of the records (no coverage)
        self.org, self.spec = self.roost_org, spec
        if not spec.coverage:
            return
        groups = {}
        for d in self.drones:
            if d.alive:
                groups.setdefault(self.comp.get(d.aid), []).append(d)
        for members in groups.values():        # roost drones take the coverage of every drone they are connected to
            if len(members) < 2 or not any(self.dmode[d.aid] == "roost" for d in members):
                continue
            seen = members[0].seen.copy()
            for d in members[1:]:
                np.maximum(seen, d.seen, out=seen)
            for d in members:
                if self.dmode[d.aid] == "roost":
                    np.maximum(d.seen, seen, out=d.seen)

    def system(self, d) -> str:
        return RR.RoostRescue.system(self, d) if self.dmode.get(d.aid) == "roost" else RescueMission.system(self, d)

    # ---------------------------------------------------------------- decisions
    def decide(self, t: int):
        roost = self.roost_drones()
        central = [d for d in self.drones if d.alive and self.dmode[d.aid] == "central"]
        if not self.force_mixed and not roost:
            self.org = self.central_org
            return RescueMission.decide(self, t)          # the coordinator's path
        if not self.force_mixed and not central:
            self.org = self.roost_org
            return RescueMission.decide(self, t)          # the roost's path
        self.org = self.central_org                       # RescueMission.decide (hierarchy) for the central drones
        idle = [d for d in central if d.idle]
        for d in central:
            if d.task and d.task["kind"] == "reconnect" and self.connected[d.aid]:
                d.idle, d.task = True, None
        for d in idle:
            if not self.connected[d.aid]:
                d.idle, d.task = False, {"kind": "reconnect"}
                d.notes.append("You were out of radio range and flew back toward base for orders.")
        ready = [d for d in central if d.idle and self.connected[d.aid]]
        if ready and t % self.cfg.coord_every == 0:
            self.coordinate(ready, t)
        self.org = self.roost_org
        self.decide_self([d for d in roost if d.idle], t)

    def decide_self(self, idle: list, t: int):
        """RescueMission.decide for drones that decide for themselves (the roost: no advert, mark or message)."""
        if not idle:
            return
        batch = []
        for d in idle:
            opts, text = self.options(d, t)
            body = (f"Tick {t} of {self.cfg.ticks}. Battery: {int(d.battery)} ticks of flight left.\n"
                    f"{self.where_line(d)}\nYou have rescued {d.rescued} victim{'s' if d.rescued != 1 else ''} so far.\n"
                    f"{self.fire_line(d)}Since your last decision: {' '.join(d.notes + [d.reason])}\n{text}Options:\n"
                    + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(opts))
                    + f"\n\n{FORMAT_RULES}\nDECISION: <option number>")
            dec = Decision(d.aid, t, self.system(d), body, len(opts), ("DECISION",), want_message=False,
                           default=len(opts))
            batch.append((d, opts, dec))
        self.engine.run([b[2] for b in batch])
        for d, opts, dec in batch:
            self.counts["decisions"] += 1
            d.decisions += 1
            out = dec.out
            choice = opts[out["decision"] - 1]
            self.choices.append((t, d.aid, reason_code(d.reason), choice[0],
                                 choice[1][2] if choice[0] == "site" else "", int(out.get("parsed", True))))
            self.post(d, out, None, None, t)
            self.assign(d, choice, t)

    # ---------------------------------------------------------------- result
    def run(self) -> dict:
        res = RR.RoostRescue.run(self)
        tot = sum(self.mode_ticks.values())
        first = min((v[0] for v in self.dswitch.values()), default=None)
        everyone = None
        for t, nc, nr, _ in self.olog:
            if nc == 0 and nr > 0:
                everyone = t
                break
        res["router"] = {"spec": dataclasses.asdict(self.ospec), "per_drone": {str(k): v for k, v in self.dswitch.items()},
                         "switches": sorted(self.dswitches), "log": self.olog, "fired": sorted({r for v in self.dswitch.values() for r in v[1]}),
                         "central_share": self.mode_ticks["central"] / tot if tot else None,
                         "first_switch": first, "all_switched": everyone, "alarm": sorted(self.alarm)}
        return res


def make(mission: str, spec, engine, seed: int, n_drones: int = 0) -> ObsRouterRescue:
    cfg = ALL_MISSIONS[mission]
    if n_drones:
        cfg = dataclasses.replace(cfg, n_drones=n_drones)
    return ObsRouterRescue(cfg, engine, seed, get_spec(spec))

