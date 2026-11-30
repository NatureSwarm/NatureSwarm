"""[In the paper: NatureSwarm with network-wide sharing in RescueEnv (version roost-v1). Names: docs/name_mapping.md]

Roost for RescueEnv: a decentralized information centre that does not depend on the base station, developed under
registrations/design_dev_protocol.md.

Communal roosts act as information centres (Ward and Zahavi 1973): individuals meet, learn where others found food and
decide for themselves. Here every drone carries its own record of the team's reports, and drones pass their records
to every drone they are connected to by radio (directly or through other drones, and through the base radio while it
works), as the broadcast design relays messages. The record survives the loss of the base station, and drones meet at
the base pad to recharge, so records also spread when radios reach only a few cells. Components (RescueSpec):

coverage   records carry the cells each drone has searched, so a drone sweeps cells no team-mate has seen
           (the coordinator's orders carry the base's map in the same way)
status     records carry what each drone is doing (heading to a site, searching an area), so drones see how many
           others already head to a site
verify     a site report carries its evidence: how many drones saw victims there, how many found it empty and when;
           a site is offered only while the newest report of it shows victims, so one drone that finds it empty stops
           recruitment to it (verified recruitment and stop signals of honeybees; Nieh 1993; Seeley et al. 2012)
pairing    a drone waiting alone at a victim trapped under rubble calls for a second drone, and the call is passed on
           with the records (cooperative hunters pair up at large prey; wolf pairs, Muro et al. 2011)

Every version is a new name in VERSIONS; old versions are never changed. The mission is the standard RescueMission
with the roost channel added in a subclass: no existing mission or organization changes (tests/test_roost.py).
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from natureswarm.natureenv.common import stable_seed

from .mission import RescueMission
from .missions import ALL_MISSIONS
from .orgs import RescueOrg
from .world import AREAS, cheb, on_base, place


@dataclass(frozen=True)
class RescueSpec:
    coverage: bool = True
    status: bool = True
    verify: bool = True
    pairing: bool = True
    status_ticks: int = 10        # statuses older than this are not shown
    majority: bool = False        # added in round 2: a site reported by others is offered only while more drones'
                                  # latest reports saw victims there than found it empty (and the newest shows victims)


VERSIONS = {
    # round 1 (2026-11-03): every component
    "roost-v1": RescueSpec(coverage=True, status=True, verify=True, pairing=True),
    # round 2: verified recruitment by the majority of the drones that checked a site
    "roost-v2": RescueSpec(coverage=True, status=True, verify=True, pairing=True, majority=True),
}
ORGS = {name: RescueOrg(name, "roost") for name in VERSIONS}


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def guide(spec: RescueSpec) -> str:
    text = ("Each drone carries its own record of the team's reports: the victim sites drones saw, with how many "
            "victims, when and by how many drones" + (", which sites drones found empty" if spec.verify else "")
            + (", where each drone has searched" if spec.coverage else "")
            + (" and what each drone is doing" if spec.status else "") + ". Drones pass their records to every drone "
            "connected to them by radio, directly or through other drones, so the records do not depend on the base "
            "station. There is no coordinator: each drone decides for itself.")
    if spec.verify and spec.majority:
        text += (" A site reported by others is offered only while its newest report shows victims and more drones saw "
                 "victims there than found it empty: drones that find a site empty stop others from being sent there. "
                 "Go to a site reported by others only when its report is better than what you know yourself, and "
                 "trust what you see yourself.")
    elif spec.verify:
        text += (" A reported site is offered only while the newest report of it shows victims: a drone that finds a "
                 "site empty stops others from being sent there. Go to a site reported by others only when its report "
                 "is better than what you know yourself, and trust what you see yourself.")
    if spec.pairing:
        text += (" A drone waiting alone at a victim trapped under rubble calls for a second drone, and the call is "
                 "passed on with the records.")
    return text


class RoostRescue(RescueMission):
    def __init__(self, cfg, org, engine, seed, spec: RescueSpec):
        self.spec = spec
        super().__init__(cfg, org, engine, seed)
        # per drone: sid -> {observer: (normal, trapped, tick)}; observer -> (tick, status text, site or None, calling)
        self.store = {d.aid: {} for d in self.drones}
        self.heard = {d.aid: {} for d in self.drones}
        self.counts["roost_merges"] = 0
        self.counts["roost_offers"] = 0

    # ---------------------------------------------------------------- prompt text
    def system(self, d) -> str:
        c = self.cfg
        fire = ("A fire is spreading: it kills the victims it reaches and destroys drones caught in it, and flying "
                "next to the flames risks heat damage. " if c.fire_ignitions > 0 else "There is no fire in this mission. ")
        return (f"You are drone {d.aid} of {c.n_drones} search-and-rescue drones working from one base station after "
                f"an earthquake. The area is 35 by 35 cells with the base in the middle. You fly up to {c.speed} "
                f"cells per tick and spot victims within {c.sense} cells. Most victims are rescued when one drone hovers "
                "over them for two ticks; victims trapped under rubble need two drones there at once. " + fire +
                f"Your battery lasts {c.battery} ticks of flight; you recharge at base, and the autopilot flies you "
                f"home when it runs low. Radios reach {c.comms:.0f} cells, and drones relay for each other. The team's "
                "goal is to rescue as many victims as possible, as early as possible. " + guide(self.spec))

    # ---------------------------------------------------------------- the records and their exchange
    def calling(self, o) -> bool:
        """A drone waiting alone at a site where only trapped victims remain (it needs a second drone)."""
        if not (o.alive and o.task and o.task["kind"] == "site" and o.pos == o.task["pos"] and o.task.get("wait", 0) > 0):
            return False
        k = o.known.get(o.task["sid"])
        if k is None or k.trapped == 0 or k.normal > 0:
            return False
        return not any(x is not o and x.alive and x.task and x.task["kind"] == "site" and x.task.get("sid") == o.task["sid"]
                       and x.pos == o.pos for x in self.drones)

    def channels(self, t: int):
        super().channels(t)
        alive = [d for d in self.drones if d.alive]
        for d in alive:                         # own observations and own status enter the drone's own record
            for sid, k in d.known.items():
                if k.src == "self":
                    cur = self.store[d.aid].setdefault(sid, {}).get(d.aid)
                    if cur is None or k.tick >= cur[2]:
                        self.store[d.aid][sid][d.aid] = (k.normal, k.trapped, k.tick)
            task_sid = d.task.get("sid") if d.task and d.task["kind"] in ("site", "stage") else None
            self.heard[d.aid][d.aid] = (t, self.status(d), task_sid, self.calling(d) if self.spec.pairing else False)
        groups = {}
        for d in alive:
            groups.setdefault(self.comp.get(d.aid), []).append(d)
        for members in groups.values():
            if len(members) < 2:
                continue
            self.counts["roost_merges"] += 1
            merged, heard = {}, {}
            for d in members:
                for sid, obs in self.store[d.aid].items():
                    m = merged.setdefault(sid, {})
                    for oa, v in obs.items():
                        if oa not in m or v[2] > m[oa][2]:
                            m[oa] = v
                for oa, v in self.heard[d.aid].items():
                    if oa not in heard or v[0] > heard[oa][0]:
                        heard[oa] = v
            seen = None
            if self.spec.coverage:
                seen = members[0].seen.copy()
                for d in members[1:]:
                    np.maximum(seen, d.seen, out=seen)
            for d in members:
                self.store[d.aid] = {sid: dict(obs) for sid, obs in merged.items()}
                self.heard[d.aid] = dict(heard)
                if seen is not None:
                    np.maximum(d.seen, seen, out=d.seen)

    def site_state(self, d, sid: int):
        """(newest observation (normal, trapped, tick, observer), drones whose latest report saw victims, drones whose
        latest report found nobody) of a site in this drone's record (its own observation included)."""
        obs = dict(self.store[d.aid].get(sid, {}))
        k = d.known.get(sid)
        if k is not None and k.src == "self" and (d.aid not in obs or k.tick >= obs[d.aid][2]):
            obs[d.aid] = (k.normal, k.trapped, k.tick)
        if not obs:
            return None, [], []
        newest = max(((v[2], -oa, oa) for oa, v in obs.items()))
        oa = newest[2]
        pos = [a for a, v in obs.items() if v[0] + v[1] > 0]
        neg = [a for a, v in obs.items() if v[0] + v[1] == 0]
        return obs[oa] + (oa,), pos, neg

    def heading(self, d, sid: int, t: int) -> int:
        if not self.spec.status:
            return 0
        return sum(1 for oa, v in self.heard[d.aid].items()
                   if oa != d.aid and v[2] == sid and t - v[0] <= self.spec.status_ticks)

    # ---------------------------------------------------------------- options
    def options(self, d, t: int):
        rng = random.Random(stable_seed(self.seed, d.aid, t, "order"))
        areas = list(range(16))
        rng.shuffle(areas)
        opts = []
        who = "you and the drones you heard from have" if self.spec.coverage else "you have"
        for a in areas:
            opts.append(("search", a, f"Search the {AREAS[a]} area ({who} seen {self.seen_pct(d.seen, a)}% of its cells)"))
        places, calls = [], []
        sids = sorted(set(self.store[d.aid]) | {sid for sid, k in d.known.items() if k.src == "self"})
        for sid in sids:
            new, pos, neg = self.site_state(d, sid)
            if new is None or new[0] + new[1] == 0:
                continue                               # the newest report found nobody waiting: not offered
            n, k, tk, oa = new
            s = self.sites[sid]
            dist = "you are there" if d.pos == s.pos else f"{cheb(d.pos, s.pos)} cells from you"
            h = self.heading(d, sid, t)
            busy = f"; {_plural(h, 'other drone')} heading there or working there" if self.spec.status else ""
            if self.spec.majority and oa != d.aid and len(pos) <= len(neg):
                continue                               # more drones found it empty than saw victims: not offered
            if oa == d.aid:
                label = (f"Go to the site {place(s.pos)} and rescue the victims there ({self.counts_text(n, k)} when you "
                         f"last saw it at tick {tk}; {dist}{busy}{self.fire_note(s.pos)})")
                places.append(("site", (sid, s.pos, "self"), label))
            else:
                ev = ""
                if self.spec.verify:
                    ev = f"; victims seen there by {_plural(len(pos), 'drone')}"
                    if neg:
                        ev += f", found empty by {_plural(len(neg), 'drone')}"
                label = (f"Go to the site {place(s.pos)} reported by drone {oa} ({self.counts_text(n, k)} when it saw "
                         f"the site at tick {tk}{ev}; {dist}{busy}{self.fire_note(s.pos)})")
                places.append(("site", (sid, s.pos, "roost"), label))
                self.counts["roost_offers"] += 1
            if self.spec.pairing:
                for ob, v in self.heard[d.aid].items():
                    if ob != d.aid and v[3] and v[2] == sid and t - v[0] <= 2:
                        calls.append(f"- drone {ob} is waiting alone at the site {place(s.pos)} (reported at tick {v[0]}) "
                                     "and calls for a second drone to free a trapped victim")
        rng.shuffle(places)
        opts += places
        if not on_base(d.pos):
            opts.append(("relay", None, f"Hold position here as a radio relay for {self.cfg.relay_ticks} ticks"))
        opts.append(("return", None, "Wait at base for 2 ticks" if on_base(d.pos) else "Return to base to recharge"))
        self.check_provenance(d, opts, t)
        lines = []
        if self.spec.status:
            for ob, v in sorted(self.heard[d.aid].items()):
                if ob != d.aid and t - v[0] <= self.spec.status_ticks:
                    lines.append(f"- drone {ob} (tick {v[0]}): {v[1]}")
        text = ""
        if lines:
            text += "What the other drones are doing, from your record:\n" + "\n".join(lines) + "\n"
        elif self.spec.status:
            text += f"Your record has no news from other drones in the last {self.spec.status_ticks} ticks.\n"
        if calls:
            text += "Calls for help in your record:\n" + "\n".join(calls) + "\n"
        return opts, text

    def check_provenance(self, d, opts: list, t: int):
        """Audit as in RescueMission: every site an option names was detected before and reaches the drone through its
        own observation or its record (reports relayed by drones it was connected to)."""
        for kind, payload, label in opts:
            if kind != "site":
                continue
            sid, pos, src = payload
            self.audit["site_options"] += 1
            s = self.sites[sid]
            bad = src not in ("self", "roost") or s.appears > t or self.detected.get(sid, 10 ** 9) > t
            if src == "self" and (sid not in d.known or d.known[sid].src != "self"):
                bad = True
            if src == "roost" and not any(oa != d.aid for oa in self.store[d.aid].get(sid, {})):
                bad = True
            if bad:
                self.audit["violations"] += 1
                if len(self.audit["examples"]) < 5:
                    self.audit["examples"].append((t, d.aid, sid, src, label))


def make(mission: str, org, engine, seed: int, n_drones: int = 0) -> RoostRescue:
    import dataclasses
    cfg = ALL_MISSIONS[mission]
    if n_drones:
        cfg = dataclasses.replace(cfg, n_drones=n_drones)
    name = org if isinstance(org, str) else org.name
    return RoostRescue(cfg, ORGS[name], engine, seed, VERSIONS[name])
