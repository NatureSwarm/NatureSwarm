"""[In the paper: the earlier switching design of Supplementary Note 8 (router), in RescueEnv. Names: docs/name_mapping.md]

Behaviour router for RescueEnv (registrations/router_protocol.md): the coordinator at base by default, and the
roost (rescueenv/roost.py: records relayed drone to drone, with evidence, coverage, status and calls for a second
drone) when signals the drones can observe say that central pooling is fragile:

centre    the base station is down (every drone is told so), or the share of the last coordinator call's orders
          that could not be read
radio     the share of drones out of radio range of the base network, averaged over the last ten ticks
misinfo   sites one drone saw victims at and a later drone found empty although nobody rescued anyone there and the
          fire has not reached them
scale     the number of idle drones the coordinator must assign in one call

While the coordinator runs, every drone keeps and relays its own record as in the roost (relay copies), without
using it, so the roost can take over with what the team knows; the coverage maps are merged only in roost mode.
While the router stays in one mode its calls are those of that design (tests/test_router.py). Versions are new names
in VERSIONS and never change.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

from natureswarm.natureenv.router import OFF, RouterState

from . import roost as RR
from .mission import RescueMission
from .missions import ALL_MISSIONS
from .orgs import ORGS as STD_ORGS
from .world import ix


@dataclass(frozen=True)
class RescueRouterSpec:
    base_down: bool = True        # switch when the base station is down
    fail_share: float = 0.5       # share of the last coordinator call's orders that could not be read
    disconnected: float = 0.6     # share of drones out of radio range of the base network (mean of the last ticks)
    window: int = 10              # ticks over which that share is averaged
    contra: int = 1               # contradicted sites (misinformation risk)
    scale_orders: int = 64        # idle drones the coordinator must assign in one call
    hold: float = 0.0             # share of the episode with quiet signals after which the coordinator returns
    base: str = "roost-v1"        # the roost version used in roost mode


VERSIONS = {
    # version 1 (development round 1): the roost when the base is down, when half of the last call's orders could
    # not be read, when 60% of the drones were out of radio range of the base over the last ten ticks, or when one
    # site was contradicted
    "router-v1": RescueRouterSpec(base_down=True, fail_share=0.5, disconnected=0.6, window=10, contra=1,
                                  scale_orders=64),
    # version 2 (round 2): contradicted sites no longer switch to the roost (in development the roost did not resist
    # the phantom sites, and the switch lowered the rescued fraction)
    "router-v2": RescueRouterSpec(base_down=True, fail_share=0.5, disconnected=0.6, window=10, contra=OFF,
                                  scale_orders=64),
    # the evolved router (genome evo-34efe9729a): its RescueEnv genes are those of router-v2
    "router-evo": RescueRouterSpec(base_down=True, fail_share=0.5, disconnected=0.6, window=10, contra=OFF,
                                   scale_orders=64),
}
NO_SWITCH = RescueRouterSpec(base_down=False, fail_share=OFF, disconnected=OFF, contra=OFF, scale_orders=OFF)
ALWAYS_ROOST = RescueRouterSpec(scale_orders=0)


def get_spec(name_or_spec) -> RescueRouterSpec:
    return name_or_spec if isinstance(name_or_spec, RescueRouterSpec) else VERSIONS[name_or_spec]


def reasons_for(spec: RescueRouterSpec, sig: dict) -> list:
    out = []
    if spec.base_down and sig.get("down"):
        out.append("centre")
    elif sig.get("unread") is not None and sig["unread"] >= spec.fail_share:
        out.append("centre")
    if sig.get("disc") is not None and sig["disc"] >= spec.disconnected:
        out.append("radio")
    if sig.get("contra", 0) >= spec.contra:
        out.append("misinfo")
    if sig.get("orders", 0) >= spec.scale_orders:
        out.append("scale")
    return out


class RouterRescue(RR.RoostRescue):
    def __init__(self, cfg, engine, seed, rspec: RescueRouterSpec):
        self.central_org = STD_ORGS["hierarchy"]
        self.roost_org = RR.ORGS[rspec.base]
        RR.RoostRescue.__init__(self, cfg, self.central_org, engine, seed, RR.VERSIONS[rspec.base])
        self.rspec = rspec
        self.rstate = RouterState()
        self.mode = "central"
        self.disc_hist = []
        self.unread_last = None
        self.pos_obs, self.neg_obs = {}, {}        # sid -> {drone: tick} of own sightings with victims / found empty

    # ---------------------------------------------------------------- signals
    def tally(self, t: int):
        for d in self.drones:
            for sid, k in d.known.items():
                if k.src != "self":
                    continue
                book = self.pos_obs if k.waiting > 0 else self.neg_obs
                cur = book.setdefault(sid, {})
                if d.aid not in cur or k.tick > cur[d.aid]:
                    cur[d.aid] = k.tick

    def contradicted(self, t: int) -> int:
        n = 0
        for sid, neg in self.neg_obs.items():
            pos = self.pos_obs.get(sid, {})
            s = self.sites[sid]
            if any(self.victims[v].state == "rescued" for v in s.victims):
                continue                     # emptied by a rescue, which the rescuers saw
            if self.ign[ix(s.pos)] <= t:
                continue                     # reached by the fire, which every drone can see
            if any(b != a and tn > tp for a, tp in pos.items() for b, tn in neg.items()):
                n += 1
        return n

    def signals(self, t: int) -> dict:
        alive = [d for d in self.drones if d.alive]
        self.disc_hist.append(sum(1 for d in alive if not self.connected.get(d.aid)) / max(1, len(alive)))
        self.tally(t)
        idle = sum(1 for d in alive if d.idle)
        w = self.disc_hist[-self.rspec.window:]
        return {"down": self.down(t), "unread": self.unread_last, "disc": sum(w) / len(w), "disc_now": self.disc_hist[-1],
                "contra": self.contradicted(t), "orders": idle}

    # ---------------------------------------------------------------- routing
    def route(self, t: int):
        sig = self.signals(t)
        st, spec = self.rstate, self.rspec
        rs = reasons_for(spec, sig)
        for r in rs:
            st.fired.setdefault(r, t)
        new = st.mode
        if rs:
            st.last_fire, new = t, "roost"
        elif st.mode == "roost" and spec.hold > 0 and t - st.last_fire >= max(1, math.ceil(spec.hold * self.cfg.ticks)):
            new = "central"
        if new != st.mode:
            st.switches.append([t, st.mode, new, rs])
            st.mode, st.since = new, t
            if new == "roost":
                for d in self.drones:          # drones flying back to base for orders now decide for themselves
                    if d.alive and d.task and d.task["kind"] == "reconnect":
                        d.idle, d.task = True, None
                        d.reason = "You were flying back toward base for orders; the team now works without a coordinator."
        self.mode = st.mode
        self.org = self.roost_org if self.mode == "roost" else self.central_org
        feats = ["coordinator", "relay copies"] if self.mode == "central" else ["roost", "relay", "inspection", "pairing"]
        st.log.append([t, self.mode, feats, rs, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sig.items()}])

    def channels(self, t: int):
        self.route(t)
        mode_org, spec = self.org, self.spec
        self.org = self.central_org                # the base board (the coordinator's information) in both modes
        if self.mode != "roost":
            self.spec = dataclasses.replace(spec, coverage=False)   # relay copies kept, coverage not merged
        RR.RoostRescue.channels(self, t)
        self.org, self.spec = mode_org, spec

    def system(self, d) -> str:
        return RR.RoostRescue.system(self, d) if self.mode == "roost" else RescueMission.system(self, d)

    def coordinate(self, ready, t):
        u0 = self.counts["unread_orders"]
        RR.RoostRescue.coordinate(self, ready, t)
        self.unread_last = (self.counts["unread_orders"] - u0) / max(1, len(ready))

    def run(self) -> dict:
        res = RR.RoostRescue.run(self)
        modes = [r[1] for r in self.rstate.log]
        res["router"] = {"spec": dataclasses.asdict(self.rspec), "log": self.rstate.log, "switches": self.rstate.switches,
                         "fired": self.rstate.fired,
                         "central_share": (modes.count("central") / len(modes)) if modes else None}
        return res


def make(mission: str, spec, engine, seed: int, n_drones: int = 0) -> RouterRescue:
    cfg = ALL_MISSIONS[mission]
    if n_drones:
        cfg = dataclasses.replace(cfg, n_drones=n_drones)
    return RouterRescue(cfg, engine, seed, get_spec(spec))
