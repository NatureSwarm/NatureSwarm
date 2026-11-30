"""Drone search and rescue: simulation, information channels, prompts and the coordinator.

Each tick runs, in order: the fire (victims and drones it reaches are lost; drones next to flames risk heat
damage), late victims appearing, radio connectivity, the organizations' channels (evaporation, base board,
link thickness, task stimuli, flash reports), decisions of drones at decision points, movement and sensing,
rescue work at sites, and batteries (with forced returns). Language-model calls happen only for drones at a
decision point; the coordinator of the hierarchy decides for all idle drones in one call every two ticks.

What a drone knows of a victim site comes only from its own observation or from its organization's channel; the
provenance of every site in every option list is audited (self.audit) so that tests can check that no
organization receives information it should not. The fire map is public (smoke is visible from everywhere) and
the same for every organization.
"""
from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from natureswarm.natureenv.common import FORMAT_RULES, Decision, DecisionEngine, parse_orders, stable_seed

from .orgs import RescueOrg, guide
from .world import (AREA_MASK, AREAS, BURN, N_SEARCH, SEARCH_MASK, SIZE, R, X, Y, area_of, cheb, dilate, eucl,
                    faulty_drones, fire_timeline, inside, ix, make_phantoms, make_rubble, make_sites, on_base, place,
                    rel, world_name)

BEE_QUORUM = 2          # bee: recruits that must leave for a site before its advertisements stop
STOP_FACTOR = 0.5       # bee: each stop signal halves an advertisement's strength (removed below 1)
SCHOOL_QUORUM = 2       # school: drones (including itself) heading for a site before one enters the danger zone
STAGE_TICKS = 6         # school: ticks a drone waits at the edge of the danger zone for the quorum
MARK_SEARCH = 0.3       # ant: searched mark added per tick to each cell in a drone's footprint (cap 3)
MARK_SKIP = 0.6         # ant: sensed cells with at least this searched mark are not swept again
TRAIL_LEN = 12          # ant: cells of victim trail laid after leaving a site
NOENTRY_R = 3           # ant-noentry: victim marks within this distance are erased by a no-entry mark
THETA_DOWN, THETA_UP = 1.0, 0.5   # threshold: learning and forgetting per decision (Theraulaz et al. 1998)
SLIME_DT, SLIME_GAIN, SLIME_PRUNE = 0.2, 3.0, 0.15
HEAT_COST = 6           # path planning: a step into a cell next to the flames counts as this many steps
TASKS = ("search", "rescue", "relay")
SITE_SRC = {"self", "mate", "base"}
CHANNEL_SRC = {"bee": {"advert"}, "flock": {"neighbour"}, "school": {"neighbour"}, "broadcast": {"message"},
               "board": {"message"},
               "firefly": {"message"}, "threshold": {"base"}, "slime": {"link"}, "ant": set(), "wolf": set(),
               "solitary": set(), "hierarchy": {"base"}}


REASONS = [("start", "The mission starts"), ("recharged", "at base with a full battery"), ("found", "You found the site"),
           ("cleared", "No victim is waiting at the site"), ("empty", "found no victim waiting there"),
           ("alone", "only victims trapped under rubble remain"), ("crowded", "Other drones are rescuing"),
           ("searched", "You finished searching"), ("searched", "You have searched the"), ("marks", "end of the victim marks"),
           ("relay", "Your relay hold ended"), ("waited", "You waited at base"), ("stage", "No other drone joined you"),
           ("blocked", "The fire blocks your way")]


def reason_code(text: str) -> str:
    for code, key in REASONS:
        if key in text:
            return code
    return "other"


@dataclass
class RescueConfig:
    name: str
    family: str = "victims"
    ticks: int = 60
    n_drones: int = 8
    speed: int = 3              # cells per tick (8-connected steps)
    sense: int = 2              # footprint: cells within this Chebyshev distance are seen
    battery: int = 30           # ticks of flight on a full battery
    recharge: int = 3           # ticks at base from empty to full
    comms: float = 12.0         # radio range in cells (base and drones; multi-hop through drones)
    clusters: tuple = (4, 4, 4)
    singles: int = 6
    trapped_share: float = 0.25
    fire_ignitions: int = 1
    fire_p: float = 0.045
    fire_start: int = 0
    late_group: int = 0
    late_tick: int = 25
    p_open: float = 0.9         # chance per tick of spotting a site in the footprint on open ground
    p_rubble: float = 0.5       # ... under rubble
    heat_risk: float = 0.03     # chance per tick that a drone next to flames is destroyed
    wait_max: int = 5           # ticks a drone waits at a site with nothing it can do before it decides again
    search_ticks: int = 12      # ticks of searching inside an area before it decides again
    relay_ticks: int = 8
    coord_every: int = 2
    mark_range: float = 8.0     # ant: radius within which marks are sensed
    advert_ticks: int = 10      # bee: lifetime of an advertisement
    inbox_ticks: int = 10       # broadcast/firefly: messages older than this are dropped
    stale: int = 20             # cells seen longer ago than this are swept again once an area is fully seen
    # robustness missions (rescueenv/missions.py ROBUST_MISSIONS); the defaults leave every other mission unchanged
    world: str = ""             # name whose seeds build the world (rubble, fire, sites); "" = this mission's name
    faulty: int = 0             # drones whose sensors report phantom sites
    phantoms: int = 0           # phantom sites (no victims; faulty sensors report phantom_count trapped victims)
    phantom_count: int = 3
    base_down: tuple = ()       # (first tick, first tick back up): the base station relays, stores and posts nothing


@dataclass
class Know:
    pos: tuple
    normal: int
    trapped: int
    tick: int
    src: str                    # self | mate | base
    hot: bool = False           # the site was within one cell of flames when observed

    @property
    def waiting(self) -> int:
        return self.normal + self.trapped


@dataclass
class Drone:
    aid: int
    battery: float
    seen: np.ndarray
    pos: tuple = (0, 0)
    alive: bool = True
    lost: str = ""
    task: Optional[dict] = None
    idle: bool = True
    reason: str = "The mission starts; you are at base with a full battery."
    notes: list = field(default_factory=list)
    known: dict = field(default_factory=dict)
    rescued: int = 0
    mark: Optional[dict] = None
    theta: dict = field(default_factory=dict)
    budget: int = 0
    phase: int = 0
    inbox: list = field(default_factory=list)
    queued: Optional[tuple] = None
    repeats: dict = field(default_factory=dict)
    decisions: int = 0
    tasks_done: dict = field(default_factory=dict)


class RescueMission:
    family = "rescue"

    def __init__(self, cfg: RescueConfig, org: RescueOrg, engine: DecisionEngine, seed: int):
        self.cfg, self.org, self.engine, self.seed = cfg, org, engine, seed
        self.rubble = make_rubble(world_name(cfg), seed)
        self.ign = fire_timeline(cfg, seed)
        self.sites, self.victims = make_sites(cfg, seed, self.ign, self.rubble)
        self.sites += make_phantoms(cfg, seed, self.ign, self.rubble, self.sites)
        self.phantom_sids = {s.sid for s in self.sites if s.fake}
        self.faulty = faulty_drones(cfg, seed)
        self.stopped: dict = {}                # bee-verify: sid -> tick of the sighting behind its last stop signal
        self.confirm: dict = {}                # bee-verify: sid -> drones that advertised it since its last stop
        self.drones = [Drone(i, float(cfg.battery), np.full((SIZE, SIZE), -1, np.int32)) for i in range(cfg.n_drones)]
        self.ever = np.zeros((SIZE, SIZE), bool)
        self.detected: dict = {}               # sid -> first tick any drone detected it (audit only)
        # channels
        self.adverts: list = []                # bee: dict(sid, pos, strength, aid, until)
        self.followers: dict = {}              # bee: sid -> recruits that left for it
        self.S = np.zeros((SIZE, SIZE))        # ant: searched marks
        self.V = np.zeros((SIZE, SIZE))        # ant: victim marks
        self.board: dict = {}                  # base board: sid -> Know (reports of connected drones)
        self.board_seen = np.full((SIZE, SIZE), -1, np.int32)
        self.last_report: dict = {}            # hierarchy: aid -> (tick, pos, status, battery)
        self.tubes: dict = {}                  # slime: sid -> thickness
        self.stimuli = {k: 0.0 for k in TASKS}
        if org.kind == "threshold":
            for d in self.drones:
                rng = random.Random(stable_seed(seed, d.aid, "theta"))
                d.theta = {k: (round(rng.uniform(2.0, 8.0), 1) if org.adaptive else 5.0) for k in TASKS}
        if org.kind == "firefly":
            for d in self.drones:
                d.budget = org.budget
                d.phase = 0 if org.sync else random.Random(stable_seed(seed, d.aid, "phase")).randrange(org.period)
        self.comp: dict = {}
        self.connected: dict = {}
        self.curve: list = []
        self.cov_curve: list = []
        self.first_rescue = None
        self.counts = {"decisions": 0, "coord_calls": 0, "unread_orders": 0, "adverts": 0, "messages": 0,
                       "deliveries": 0, "staged": 0, "trails": 0, "found": 0, "stops": 0, "noentry": 0,
                       "phantom_found": 0, "phantom_assign": 0, "phantom_assign_healthy": 0, "phantom_ticks": 0,
                       "link_ticks": 0, "alive_ticks": 0}
        self.audit = {"site_options": 0, "violations": 0, "examples": []}
        self.choices: list = []                # (tick, drone, why it decided, kind of option chosen, its source)
        self.trace: list = []
        self._bfs: dict = {}
        self._t = 0

    # ================================================================ geometry and fire
    def burning(self, t: int) -> np.ndarray:
        return (self.ign <= t) & (self.ign + BURN > t)

    def set_fire(self, t: int):
        self.burn = self.burning(t)
        self.heat = dilate(self.burn, 1)
        self.danger = dilate(self.burn, 2)
        bx, by = np.nonzero(self.burn)
        self._fire_xy = (bx - R, by - R)

    def fire_dist(self, p) -> Optional[int]:
        fx, fy = self._fire_xy
        if len(fx) == 0:
            return None
        return int(np.max(np.stack([np.abs(fx - p[0]), np.abs(fy - p[1])]), axis=0).min())

    def nearest_fire(self, p):
        fx, fy = self._fire_xy
        if len(fx) == 0:
            return None
        d = np.maximum(np.abs(fx - p[0]), np.abs(fy - p[1]))
        i = int(np.argmin(d))
        return int(fx[i]), int(fy[i])

    def path_dist(self, target, t) -> dict:
        """Shortest fire-free path length to the target (Dijkstra; a cell next to the flames costs HEAT_COST steps,
        a burning cell is impassable), cached per target and tick."""
        dist = self._bfs.get((target, t))
        if dist is None:
            dist = {target: 0}
            pq = [(0, target)]
            while pq:
                dc, c = heapq.heappop(pq)
                if dc > dist.get(c, 10 ** 9):
                    continue
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        q = (c[0] + dx, c[1] + dy)
                        if (dx or dy) and inside(q) and not self.burn[ix(q)]:
                            nd = dc + (HEAT_COST if self.heat[ix(q)] else 1)
                            if nd < dist.get(q, 10 ** 9):
                                dist[q] = nd
                                heapq.heappush(pq, (nd, q))
            self._bfs[(target, t)] = dist
        return dist

    def next_step(self, p, target, t, plan: bool = False):
        """One 8-connected step toward the target that avoids burning cells and, unless the target or the drone
        itself is there, the cells next to the flames: greedy, or along the shortest fire-free path when plan is set
        or the greedy step makes no progress. Returns (step, planned)."""
        if not plan:
            best, bkey = p, (cheb(p, target), eucl(p, target))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    q = (p[0] + dx, p[1] + dy)
                    if (dx or dy) and inside(q) and not self.burn[ix(q)] and (
                            not self.heat[ix(q)] or q == target or self.heat[ix(p)]):
                        key = (cheb(q, target), eucl(q, target))
                        if key < bkey:
                            best, bkey = q, key
            if best != p and cheb(best, target) < cheb(p, target):
                return best, False
        dist = self.path_dist(target, t)
        cands = [(dist[q], eucl(q, target), q) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                 for q in [(p[0] + dx, p[1] + dy)] if (dx or dy) and q in dist]
        if not cands:
            return p, True
        here = dist.get(p, 10 ** 9)
        return (min(cands)[2] if min(cands)[0] < here else p), True

    # ================================================================ truth helpers
    def live_sites(self, t: int) -> list:
        return [s for s in self.sites if s.appears <= t]

    def waiting(self, s) -> tuple:
        vs = [self.victims[v] for v in s.victims if self.victims[v].state == "waiting" and self.victims[v].appears <= self._t]
        return sum(1 for v in vs if not v.trapped), sum(1 for v in vs if v.trapped)

    def perceive(self, d: Drone, s) -> tuple:
        """(normal, trapped) victims the drone's sensor shows at a site: the truth, except that a faulty sensor shows
        trapped victims at a phantom site (until the fire reaches it), where every other sensor shows none."""
        if s.fake:
            return (0, s.fake) if d.aid in self.faulty and self.ign[ix(s.pos)] > self._t else (0, 0)
        return self.waiting(s)

    def observe(self, d: Drone, s, t: int):
        n, k = self.perceive(d, s)
        d.known[s.sid] = Know(s.pos, n, k, t, "self", bool(self.heat[ix(s.pos)]))

    def down(self, t: int) -> bool:
        """The base station is down (rescue-basefail): it relays, stores and posts nothing."""
        b = self.cfg.base_down
        return bool(b) and b[0] <= t < b[1]

    # ================================================================ radio
    def radio(self):
        down = self.down(self._t)
        nodes = ([] if down else [(-1, (0, 0))]) + [(d.aid, d.pos) for d in self.drones if d.alive]
        parent = {i: i for i, _ in nodes}

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a in range(len(nodes)):
            for b in range(a + 1, len(nodes)):
                if eucl(nodes[a][1], nodes[b][1]) <= self.cfg.comms:
                    parent[find(nodes[a][0])] = find(nodes[b][0])
        self.comp = {i: find(i) for i, _ in nodes}
        if down:
            self.comp[-1] = -1                     # the base is off the network: no drone is linked to it
        self.connected = {d.aid: d.alive and self.comp.get(d.aid) == self.comp[-1] for d in self.drones}

    def same_net(self, a: Drone, b: Drone) -> bool:
        return a.alive and b.alive and self.comp.get(a.aid) == self.comp.get(b.aid)

    def in_range(self, a: Drone, b: Drone) -> bool:
        return a.alive and b.alive and eucl(a.pos, b.pos) <= self.cfg.comms

    # ================================================================ channels updated every tick
    def channels(self, t: int):
        kind = self.org.kind
        down = self.down(t)
        if kind in ("hierarchy", "threshold", "slime"):
            for d in self.drones:
                if self.connected.get(d.aid):
                    for sid, k in d.known.items():
                        if k.src == "self" and (sid not in self.board or k.tick >= self.board[sid].tick):
                            self.board[sid] = Know(k.pos, k.normal, k.trapped, k.tick, "base")
                    np.maximum(self.board_seen, d.seen, out=self.board_seen)
                    self.last_report[d.aid] = (t, d.pos, self.status(d), int(d.battery))
        if kind == "ant":
            f = (1.0 - self.org.evaporation) ** 0.2
            self.S *= f
            self.V *= f
        if kind == "bee":
            self.adverts = [a for a in self.adverts if a["until"] >= t and not down]   # the base holds the adverts
            if self.org.stop and not down:   # stop signals at the dance floor: newer own observation, empty or by the flames
                for d in self.drones:
                    if not (d.alive and on_base(d.pos)):
                        continue
                    for a in self.adverts:
                        k = d.known.get(a["sid"])
                        if (a["aid"] != d.aid and d.aid not in a["stopped"] and k is not None and k.src == "self"
                                and k.tick > a["obs"] and (k.waiting == 0 or k.hot)
                                and (a["strength"] > 0 or not self.org.verify)):
                            a["strength"] *= STOP_FACTOR
                            a["stopped"].add(d.aid)
                            self.counts["stops"] += 1
                            if self.org.verify:  # one stop cancels every advert of the site and blocks older sightings
                                for b in self.adverts:
                                    if b["sid"] == a["sid"]:
                                        b["strength"] = 0.0
                                self.stopped[a["sid"]] = max(self.stopped.get(a["sid"], -1), k.tick)
                                self.confirm.pop(a["sid"], None)
                self.adverts = [a for a in self.adverts if a["strength"] >= 1]
        if kind == "wolf":
            for d in self.drones:
                m = self.drones[d.aid ^ 1] if (d.aid ^ 1) < len(self.drones) else None
                if m is not None and self.same_net(d, m):
                    for sid, k in m.known.items():
                        if k.src == "self" and (sid not in d.known or k.tick > d.known[sid].tick):
                            d.known[sid] = Know(k.pos, k.normal, k.trapped, k.tick, "mate")
        if kind == "threshold" and not down:
            waiting = sum(k.waiting for k in self.board.values())
            cov = float(((self.board_seen >= 0) & SEARCH_MASK).sum()) / N_SEARCH
            out = sum(1 for d in self.drones if not self.connected[d.aid])     # the base cannot tell lost from unheard
            self.stimuli = {"rescue": float(min(10, 2 * waiting)), "search": float(round(10 * (1 - cov))),
                            "relay": float(min(10, 3 * out))}
        if kind == "slime" and not down:
            for sid, k in self.board.items():
                if k.waiting > 0 and sid not in self.tubes:
                    self.tubes[sid] = 1.0
            for sid in list(self.tubes):
                p = self.board[sid].waiting
                if self.org.reinforce:
                    q = self.tubes[sid] * p / (max(1, cheb(self.sites[sid].pos, (0, 0))) / 10.0)
                    self.tubes[sid] += SLIME_DT * (SLIME_GAIN * q / (1.0 + q) - self.tubes[sid])
                    if self.tubes[sid] < SLIME_PRUNE:
                        del self.tubes[sid]
                elif p == 0:
                    del self.tubes[sid]
        if kind in ("broadcast", "firefly", "board"):
            for d in self.drones:
                d.inbox = [m for m in d.inbox if t - m[0] <= self.cfg.inbox_ticks]
        if kind == "firefly":
            for d in self.drones:
                if d.alive and d.queued is not None and (t + d.phase) % self.org.period == 0 and d.budget > 0:
                    sid, text = d.queued
                    d.queued = None
                    d.budget -= 1
                    self.counts["messages"] += 1
                    for o in self.drones:
                        if o is not d and self.same_net(d, o) and (t + o.phase) % self.org.period == 0:
                            o.inbox.append((t, d.aid, sid, text))
                            self.counts["deliveries"] += 1

    # ================================================================ text helpers
    def status(self, o: Drone) -> str:
        if not o.alive:
            return "lost"
        if o.idle or o.task is None:
            return "deciding what to do next"
        k = o.task["kind"]
        if k == "search":
            return f"searching the {AREAS[o.task['area']]} area"
        if k == "site":
            return ("working at" if o.pos == o.task["pos"] else "heading to") + f" the site {place(o.task['pos'])}"
        if k == "stage":
            return f"waiting at the edge of the danger zone before the site {place(o.task['pos'])}"
        return {"follow": "following victim marks", "relay": "holding position as a radio relay",
                "return": "returning to base", "recharge": "recharging at base", "wait": "waiting at base",
                "reconnect": "flying back into radio range"}[k]

    def counts_text(self, n: int, k: int) -> str:
        return f"{n + k} waiting" + (f", {k} of them trapped and needing two drones" if k else "")

    def fire_note(self, p) -> str:
        f = self.fire_dist(p)
        return f"; fire {f} cells from it" if f is not None and f <= 4 else ""

    def fire_line(self, d: Drone) -> str:
        if self.cfg.fire_ignitions <= 0:
            return ""
        if not self.burn.any():
            return "Fire: nothing is burning now.\n"
        areas = sorted({area_of((int(x), int(y))) for x, y in zip(*self._fire_xy)} - {-1})
        near = self.nearest_fire(d.pos)
        return (f"Fire: burning in the {', '.join(AREAS[a] for a in areas)} area{'s' if len(areas) > 1 else ''}; "
                f"the nearest flames are {rel(d.pos, near)}.\n")

    def where_line(self, d: Drone) -> str:
        if on_base(d.pos):
            w = "You are at base."
        else:
            b = cheb(d.pos, (0, 0))
            w = (f"You are {place(d.pos)} ({AREAS[area_of(d.pos)]} area), {b} cells from base "
                 f"({math.ceil(b / self.cfg.speed)} ticks of flight).")
        if self.down(self._t):
            return w + (f" The base station has been down since tick {self.cfg.base_down[0]}: it relays, stores and posts "
                        "nothing, but drones can still land and recharge there.")
        return w + (" You are within radio range of the base network." if self.connected.get(d.aid)
                    else " You are out of radio range of the base network.")

    def seen_pct(self, seen: np.ndarray, a: int) -> int:
        return int(round(100 * float((seen[AREA_MASK[a]] >= 0).mean())))

    # ================================================================ options
    def site_option(self, d: Drone, sid: int, k: Know, t: int) -> tuple:
        s = self.sites[sid]
        who = {"self": "you", "mate": "your pack-mate", "base": "the base"}[k.src]
        dist = "you are there" if d.pos == s.pos else f"{cheb(d.pos, s.pos)} cells from you"
        label = (f"Go to the site {place(s.pos)} and rescue the victims there ({self.counts_text(k.normal, k.trapped)} "
                 f"when {who} last saw it at tick {k.tick}; {dist}{self.fire_note(s.pos)})")
        return ("site", (sid, s.pos, k.src), label)

    def goto_label(self, d: Drone, sid: int, src: str, extra: str) -> str:
        s = self.sites[sid]
        dist = "you are there" if d.pos == s.pos else f"{cheb(d.pos, s.pos)} cells from you"
        fire = self.fire_note(s.pos)
        if src == "advert":
            return f"Follow the advertisement for the site {place(s.pos)} ({extra}; {dist}{fire})"
        if src == "neighbour":
            return f"Join {extra} the site {place(s.pos)} ({dist}{fire})"
        if src == "message":
            return f"Go to the site {place(s.pos)} that {extra} wrote about ({dist}{fire})"
        if src == "link":
            return f"Follow the network link to the site {place(s.pos)} ({extra}; {dist}{fire})"
        if src == "base":
            return f"Go to the site {place(s.pos)} that the base reports ({extra}; {dist}{fire})"
        raise ValueError(src)

    def neighbours(self, d: Drone) -> list:
        others = [o for o in self.drones if o is not d and self.in_range(d, o)]
        others.sort(key=lambda o: (eucl(o.pos, d.pos), o.aid))
        return others[: self.org.neighbours]

    def heading_to(self, sid: int, near: list) -> int:
        return sum(1 for o in near if o.task and o.task["kind"] in ("site", "stage") and o.task.get("sid") == sid)

    def ant_sense(self, d: Drone):
        """Victim-mark peaks (up to two, at least 4 cells apart) and the mean searched mark per area, within
        mark_range of the drone."""
        near = (X - d.pos[0]) ** 2 + (Y - d.pos[1]) ** 2 <= self.cfg.mark_range ** 2
        peaks = []
        v = np.where(near, self.V, 0.0)
        for _ in range(2):
            i = np.unravel_index(int(np.argmax(v)), v.shape)
            if v[i] < 0.2:
                break
            c = (int(i[0]) - R, int(i[1]) - R)
            peaks.append((c, float(v[i])))
            v = np.where(np.maximum(np.abs(X - c[0]), np.abs(Y - c[1])) < 4, 0.0, v)
        marks = {}
        for a in range(16):
            m = near & AREA_MASK[a]
            if m.sum() >= 5:
                marks[a] = float(self.S[m].mean())
        return peaks, marks, near

    def options(self, d: Drone, t: int):
        """(options, channel text) for a drone at a decision point. Options: the 16 areas in a fresh random order,
        then the victim sites it knows of and the places its channel names (shuffled together), then holding as a
        relay and returning to base (or waiting at base)."""
        kind = self.org.kind
        rng = random.Random(stable_seed(self.seed, d.aid, t, "order"))
        areas = list(range(16))
        rng.shuffle(areas)
        mate = self.drones[d.aid ^ 1] if kind == "wolf" and (d.aid ^ 1) < len(self.drones) else None
        mate_near = mate is not None and self.same_net(d, mate)
        peaks, marks = [], {}
        if kind == "ant":
            peaks, marks, _ = self.ant_sense(d)
        opts = []
        for a in areas:
            lab = f"Search the {AREAS[a]} area (you have seen {self.seen_pct(d.seen, a)}% of its cells"
            if a in marks:
                lab += f"; searched marks {marks[a]:.1f}"
            if mate_near and mate.task and mate.task["kind"] == "search" and mate.task["area"] == a:
                lab += "; your pack-mate is searching it"
            opts.append(("search", a, lab + ")"))
        places, offered = [], set()
        for sid, k in d.known.items():
            if k.waiting > 0:
                places.append(self.site_option(d, sid, k, t))
                offered.add(sid)
            elif k.src == "self":
                offered.add(sid)          # it saw nobody waiting there itself: no channel offer (victims never return)
        text = ""
        if kind == "bee":
            text = self.bee_text(d, t, places, offered, rng)
        elif kind == "ant":
            lines = [f"- victim marks strongest {rel(d.pos, c)} (level {lv:.1f})" for c, lv in peaks]
            for c, lv in peaks:
                if cheb(d.pos, c) > self.cfg.sense:        # marks inside its own footprint lead nowhere new
                    places.append(("follow", c, f"Follow the victim marks {rel(d.pos, c)} (level {lv:.1f})"))
            if marks:
                lines.append("- searched marks: " + ", ".join(f"{AREAS[a]} {v:.1f}" for a, v in sorted(marks.items())))
            text = (f"Marks you sense within {self.cfg.mark_range:.0f} cells:\n" + "\n".join(lines) + "\n") if lines \
                else f"You sense no marks within {self.cfg.mark_range:.0f} cells.\n"
        elif kind in ("flock", "school"):
            near = self.neighbours(d)
            lines = [f"- drone {o.aid}, {rel(d.pos, o.pos)}: {self.status(o)}" for o in near]
            text = ("Drones within radio range nearest to you:\n" + "\n".join(lines) + "\n") if lines \
                else "No other drone is within radio range of you.\n"
            for o in near:
                if o.task and o.task["kind"] in ("site", "stage") and o.task["sid"] not in offered:
                    sid = o.task["sid"]
                    if self.org.verified and not (o.task["kind"] == "site" and o.pos == o.task["pos"]):
                        continue            # flock-verified: only a neighbour already working at the site
                    if self.org.strict and self.heading_to(sid, near) < SCHOOL_QUORUM:
                        continue            # school-strict: only a move that a quorum of neighbours makes
                    offered.add(sid)
                    if kind == "flock":
                        extra = f"drone {o.aid} working at" if self.org.verified else f"drone {o.aid} at"
                    else:
                        c = self.heading_to(sid, near)
                        extra = f"the {c} drone{'s' if c > 1 else ''} near you heading to"
                    places.append(("site", (sid, self.sites[sid].pos, "neighbour"), self.goto_label(d, sid, "neighbour", extra)))
        elif kind in ("broadcast", "firefly"):
            msgs = [m for m in d.inbox if t - m[0] <= self.cfg.inbox_ticks][-8:]
            lines = [f"- drone {a} at tick {tk}" + (f" (about the site {place(self.sites[sid].pos)})" if sid is not None else "")
                     + f": {tx}" for tk, a, sid, tx in msgs]
            head = "Messages you received" if kind == "broadcast" else "Reports you received at flash moments"
            text = (f"{head} (last {self.cfg.inbox_ticks} ticks):\n" + "\n".join(lines) + "\n") if lines \
                else f"You received no {'messages' if kind == 'broadcast' else 'reports'} in the last {self.cfg.inbox_ticks} ticks.\n"
            if kind == "firefly":
                nxt = (-(t + d.phase)) % self.org.period
                text += (f"You have {d.budget} of {self.org.budget} reports left; a report you write goes out at your "
                         f"next flash, {'this tick' if nxt == 0 else f'in {nxt} tick' + ('s' if nxt > 1 else '')}.\n")
            for tk, a, sid, tx in reversed(msgs):
                if sid is not None and sid not in offered:
                    offered.add(sid)
                    places.append(("site", (sid, self.sites[sid].pos, "message"), self.goto_label(d, sid, "message", f"drone {a}")))
        elif kind == "board":
            text = self.board_text(d, t, places, offered)
        elif kind == "threshold":
            text = self.threshold_text(d, t, places, offered)
        elif kind == "wolf":
            text = self.wolf_text(d, mate, mate_near)
        elif kind == "slime":
            if self.down(t):
                text = "The base station is down, so you cannot sense the network.\n"
            elif self.connected.get(d.aid):
                links = sorted(self.tubes.items(), key=lambda kv: (-kv[1], kv[0]))
                lines = [f"- to the site {place(self.sites[sid].pos)}: thickness {th:.1f}" for sid, th in links]
                text = ("Network links from base to reported victim sites:\n" + "\n".join(lines) + "\n") if lines \
                    else "The network has no links to victim sites.\n"
                for sid, th in links:
                    if sid not in offered:
                        offered.add(sid)
                        places.append(("site", (sid, self.sites[sid].pos, "link"), self.goto_label(d, sid, "link", f"thickness {th:.1f}")))
            else:
                text = "You are out of radio range and cannot sense the network.\n"
        rng.shuffle(places)
        opts += places
        if not on_base(d.pos):
            opts.append(("relay", None, f"Hold position here as a radio relay for {self.cfg.relay_ticks} ticks"))
        opts.append(("return", None, "Wait at base for 2 ticks" if on_base(d.pos) else "Return to base to recharge"))
        self.check_provenance(d, opts, t)
        return opts, text

    def bee_text(self, d, t, places, offered, rng) -> str:
        if not on_base(d.pos):
            return "You are away from base and see no advertisements.\n"
        if self.down(t):
            return "The base station is down, so no advertisements are shown at base.\n"
        live = [a for a in self.adverts if a["until"] >= t and a["aid"] != d.aid]
        seen = {}
        if live:
            r2 = random.Random(stable_seed(self.seed, d.aid, t, "dance"))
            for _ in range(min(3, len(live))):
                a = r2.choices(live, weights=[max(0.1, x["strength"]) for x in live])[0]
                seen[a["sid"]] = max(seen.get(a["sid"], 0.0), a["strength"])
        def by(sid):                        # bee-verify: drones that advertised the site since its last stop
            n = max(1, len(self.confirm.get(sid, ())))
            return f", advertised by {n} drone{'s' if n > 1 else ''}" if self.org.verify else ""
        lines = [f"- the site {place(self.sites[sid].pos)}: {st:.0f} of 10 strength{by(sid)}" for sid, st in
                 sorted(seen.items(), key=lambda kv: (-kv[1], kv[0]))]
        for sid, st in seen.items():
            if sid not in offered:
                offered.add(sid)
                places.append(("site", (sid, self.sites[sid].pos, "advert"),
                               self.goto_label(d, sid, "advert", f"{st:.0f} of 10 strength{by(sid).replace(',', ';')}")))
        text = ("Advertisements you watched at base:\n" + "\n".join(lines) + "\n") if lines else "You watched no advertisements at base.\n"
        ad = self.advert_site(d)
        if ad is not None:
            k = d.known[ad]
            text += (f"Your own advertisement will be for the site {place(k.pos)}, where you saw "
                     f"{self.counts_text(k.normal, k.trapped)} at tick {k.tick}.\n")
        return text

    def advert_site(self, d: Drone):
        if self.org.kind != "bee" or not on_base(d.pos) or self.down(self._t):
            return None
        own = [(k.tick, k.waiting, -sid, sid) for sid, k in d.known.items() if k.src == "self" and k.waiting > 0]
        return max(own)[3] if own else None

    def mark_site(self, d: Drone):
        if self.org.kind != "ant":
            return None
        own = [(cheb(d.pos, k.pos), sid) for sid, k in d.known.items()
               if k.src == "self" and k.waiting > 0 and cheb(d.pos, k.pos) <= self.cfg.sense]
        return min(own)[1] if own else None

    def threshold_text(self, d, t, places, offered) -> str:
        th = ", ".join(f"{k} {d.theta[k]:.1f}" for k in TASKS)
        if self.down(t):
            return f"The base station is down and posts no task stimuli. Your thresholds: {th}.\n"
        if not self.connected.get(d.aid):
            return f"You are out of radio range of the base and see no task stimuli. Your thresholds: {th}.\n"
        st = ", ".join(f"{k} {self.stimuli[k]:.0f}" for k in TASKS)
        text = f"Task stimuli posted by the base (0-10): {st}.\nYour thresholds: {th}.\n"
        top = sorted(((k.waiting, -sid, sid) for sid, k in self.board.items() if k.waiting > 0), reverse=True)[:2]
        for _, _, sid in top:
            if sid not in offered:
                k = self.board[sid]
                offered.add(sid)
                places.append(("site", (sid, k.pos, "base"),
                               self.goto_label(d, sid, "base", f"{self.counts_text(k.normal, k.trapped)} at tick {k.tick}")))
        cov = {a: self.seen_pct(self.board_seen, a) for a in range(16)}
        low = min(range(16), key=lambda a: (cov[a], a))
        text += f"The least searched area known to the base: the {AREAS[low]} area ({cov[low]}% searched).\n"
        return text

    def wolf_text(self, d, mate, mate_near) -> str:
        if mate is None:
            return "You have no pack-mate.\n"
        role = ""
        if self.org.roles:
            role = " (your lead)" if d.aid % 2 else " (your flank)"
        if not mate_near:
            return f"Your pack-mate drone {mate.aid}{role} is out of radio range.\n"
        text = (f"Your pack-mate drone {mate.aid}{role}: {rel(d.pos, mate.pos)}, {self.status(mate)}, "
                f"battery {int(mate.battery)} ticks.\n")
        if mate.task and mate.task["kind"] == "site" and mate.pos == mate.task["pos"] and mate.task.get("wait", 0) > 0:
            mk = mate.known.get(mate.task["sid"])
            if mk is not None and mk.trapped > 0 and mk.normal == 0:
                text += f"It is calling you: a victim at the site {place(mate.pos)} needs a second drone.\n"
        return text

    def check_provenance(self, d: Drone, opts: list, t: int):
        """Audit: every site an option names must have appeared and been detected by some drone before, and
        reach this drone through its own observation, its pack-mate (wolf) or its organization's channel."""
        allowed = {"self"} | ({"mate"} if self.org.kind == "wolf" else set()) | CHANNEL_SRC[self.org.kind]
        for kind, payload, label in opts:
            if kind != "site":
                continue
            sid, pos, src = payload
            self.audit["site_options"] += 1
            s = self.sites[sid]
            bad = src not in allowed or s.appears > t or self.detected.get(sid, 10 ** 9) > t
            if src in ("self", "mate") and (sid not in d.known or d.known[sid].src != src):
                bad = True
            if src == "base" and (sid not in self.board or not self.connected.get(d.aid)):
                bad = True
            if bad:
                self.audit["violations"] += 1
                if len(self.audit["examples"]) < 5:
                    self.audit["examples"].append((t, d.aid, sid, src, label))

    # ================================================================ decisions
    def system(self, d: Drone) -> str:
        c = self.cfg
        fire = ("A fire is spreading: it kills the victims it reaches and destroys drones caught in it, and flying "
                "next to the flames risks heat damage. " if c.fire_ignitions > 0 else "There is no fire in this mission. ")
        role = ""
        if self.org.kind == "wolf":
            m = d.aid ^ 1
            role = (f" You are the lead of your pair; drone {m} is your flank." if self.org.roles and d.aid % 2 == 0 else
                    f" You are the flank of your pair; drone {m} is your lead." if self.org.roles else
                    f" Your pack-mate is drone {m}.")
        return (f"You are drone {d.aid} of {c.n_drones} search-and-rescue drones working from one base station after "
                f"an earthquake. The area is {SIZE} by {SIZE} cells with the base in the middle. You fly up to {c.speed} "
                f"cells per tick and spot victims within {c.sense} cells. Most victims are rescued when one drone hovers "
                "over them for two ticks; victims trapped under rubble need two drones there at once. " + fire +
                f"Your battery lasts {c.battery} ticks of flight; you recharge at base, and the autopilot flies you "
                f"home when it runs low. Radios reach {c.comms:.0f} cells, and drones relay for each other. The team's "
                "goal is to rescue as many victims as possible, as early as possible. " + guide(self.org) + role)

    def decide(self, t: int):
        idle = [d for d in self.drones if d.alive and d.idle]
        if self.org.kind == "hierarchy":
            for d in self.drones:
                if d.alive and d.task and d.task["kind"] == "reconnect" and self.connected[d.aid]:
                    d.idle, d.task = True, None
            for d in idle:
                if not self.connected[d.aid]:
                    d.idle, d.task = False, {"kind": "reconnect"}
                    d.notes.append("You were out of radio range and flew back toward base for orders.")
            ready = [d for d in self.drones if d.alive and d.idle and self.connected[d.aid]]
            if ready and t % self.cfg.coord_every == 0:
                self.coordinate(ready, t)
            return
        if not idle:
            return
        batch = []
        for d in idle:
            opts, text = self.options(d, t)
            fields, ask, want = ["DECISION"], "", False
            ad = self.advert_site(d)
            mk = self.mark_site(d)
            if ad is not None and self.org.graded:
                fields.insert(0, "SIGNAL")
                ask = f"SIGNAL: <0-10, how strongly you advertise the site {place(d.known[ad].pos)} at base>\n"
            if mk is not None:
                k = d.known[mk]
                text += (f"Before you leave, you can lay a trail of victim marks from the site {place(k.pos)}, where you "
                         f"see {self.counts_text(k.normal, k.trapped)}.\n")
                if self.org.graded:
                    fields.insert(0, "SIGNAL")
                    ask = f"SIGNAL: <0-10, how strongly you mark the trail to the site {place(k.pos)}>\n"
            if self.org.kind == "broadcast":
                want, ask = True, ask + "MESSAGE: <one short sentence for the drones connected to you>\n"
            if self.org.kind == "board":
                want, ask = True, ask + "MESSAGE: <one short sentence for the message board, which every drone reads>\n"
            if self.org.kind == "firefly" and d.budget > 0:
                want, ask = True, ask + "MESSAGE: <one short report for the team, or NONE to stay silent>\n"
            body = (f"Tick {t} of {self.cfg.ticks}. Battery: {int(d.battery)} ticks of flight left.\n"
                    f"{self.where_line(d)}\nYou have rescued {d.rescued} victim{'s' if d.rescued != 1 else ''} so far.\n"
                    f"{self.fire_line(d)}Since your last decision: {' '.join(d.notes + [d.reason])}\n{text}Options:\n"
                    + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(opts))
                    + f"\n\n{FORMAT_RULES}\n{ask}DECISION: <option number>")
            dec = Decision(d.aid, t, self.system(d), body, len(opts), tuple(fields), want_message=want, default=len(opts))
            batch.append((d, opts, dec, ad, mk))
        self.engine.run([b[2] for b in batch])
        for d, opts, dec, ad, mk in batch:
            self.counts["decisions"] += 1
            d.decisions += 1
            out = dec.out
            choice = opts[out["decision"] - 1]
            self.choices.append((t, d.aid, reason_code(d.reason), choice[0],
                                 choice[1][2] if choice[0] == "site" else "", int(out.get("parsed", True))))
            self.post(d, out, ad, mk, t)
            self.assign(d, choice, t)
            if self.org.kind == "board":
                self.board_post(d, out, t)

    # ================================================================ message board (round 39)
    def board_post(self, d: Drone, out: dict, t: int):
        """Message board (round 39, rescueenv/orgs.py "board"): after its decision a drone posts on the board its new
        task, the victim site it sees itself nearest to it (if any) and the short message its model wrote. The board
        is the shared store of the radio network: every drone connected to the poster receives the post (in the
        district worlds the base network reaches every drone). Posts older than inbox_ticks leave the board."""
        msg = (out.get("message") or "").strip() or "(no text)"
        focus = [(cheb(d.pos, k.pos), sid) for sid, k in d.known.items() if k.src == "self" and k.waiting > 0]
        sid = min(focus)[1] if focus else None
        about = ""
        if sid is not None:
            k = d.known[sid]
            about = f"; at the site {place(k.pos)} it sees {self.counts_text(k.normal, k.trapped)}"
        post = (t, d.aid, sid, f"{self.status(d)}{about}", msg[:160])
        self.counts["messages"] += 1
        for o in self.drones:
            if self.same_net(d, o):
                o.inbox.append(post)
                self.counts["deliveries"] += 1

    def board_text(self, d: Drone, t: int, places: list, offered: set) -> str:
        """Every post on the board that this drone can read: the latest post of each drone in the last inbox_ticks
        ticks, newest first (org.show > 0 keeps only that many, the capped board). Each posted site is an option."""
        latest = {}
        for m in d.inbox:
            if t - m[0] <= self.cfg.inbox_ticks and m[1] != d.aid and (m[1] not in latest or m[0] >= latest[m[1]][0]):
                latest[m[1]] = m
        posts = sorted(latest.values(), key=lambda m: (-m[0], m[1]))
        if self.org.show:
            posts = posts[:self.org.show]
        if not posts:
            return f"The message board has no posts from the last {self.cfg.inbox_ticks} ticks.\n"
        lines = [f"- drone {a} at tick {tk}, {status}: {msg}" for tk, a, sid, status, msg in posts]
        for tk, a, sid, status, msg in posts:
            if sid is not None and sid not in offered:
                offered.add(sid)
                places.append(("site", (sid, self.sites[sid].pos, "message"), self.goto_label(d, sid, "message", f"drone {a}")))
        shown = "" if not self.org.show else f", the {len(posts)} newest"
        return f"Message board ({len(posts)} posts from the last {self.cfg.inbox_ticks} ticks{shown}):\n" + "\n".join(lines) + "\n"

    def post(self, d: Drone, out: dict, ad, mk, t: int):
        """What a drone's decision puts into its channel: an advertisement, a trail, a message or a report."""
        kind = self.org.kind
        if ad is not None:
            s = out.get("signal") if self.org.graded else 5.0
            s = 0.0 if s is None else float(s)
            rep = d.repeats.get(ad, 0)
            s *= (1 - self.org.attrition) ** rep
            d.repeats[ad] = rep + 1
            if self.org.verify and d.known[ad].tick <= self.stopped.get(ad, -1):
                s = 0.0                     # bee-verify: its sighting is older than the stop signal
            if s >= 1 and not (self.org.quorum and self.followers.get(ad, 0) >= BEE_QUORUM):
                if self.org.verify:
                    self.confirm.setdefault(ad, set()).add(d.aid)
                self.adverts.append({"sid": ad, "pos": d.known[ad].pos, "strength": s, "aid": d.aid,
                                     "until": t + self.cfg.advert_ticks, "obs": d.known[ad].tick, "stopped": set()})
                self.counts["adverts"] += 1
        if mk is not None:
            s = out.get("signal") if self.org.graded else 5.0
            s = 0.0 if s is None else float(s)
            if s >= 1:
                lvl = s / 10.0
                self.V[ix(self.sites[mk].pos)] += 1.5 * lvl
                d.mark = {"sid": mk, "level": lvl, "left": TRAIL_LEN}
                self.counts["trails"] += 1
        if kind in ("broadcast", "firefly"):
            msg = (out.get("message") or "").strip()
            focus = [(cheb(d.pos, k.pos), sid) for sid, k in d.known.items() if k.src == "self" and k.waiting > 0]
            sid = min(focus)[1] if focus else None
            if kind == "broadcast":
                text = msg or "(no text)"
                self.counts["messages"] += 1
                for o in self.drones:
                    if o is not d and self.same_net(d, o):
                        o.inbox.append((t, d.aid, sid, text[:160]))
                        self.counts["deliveries"] += 1
            elif d.budget > 0 and msg and msg.strip(" .\"'").upper() not in ("NONE", "NO", "SILENT", "-"):
                d.queued = (sid, msg[:160])

    def assign(self, d: Drone, choice: tuple, t: int, src_override: Optional[str] = None):
        kind, payload, _ = choice
        d.idle, d.notes = False, []
        if self.org.kind == "threshold":
            task = {"search": "search", "site": "rescue", "relay": "relay"}.get(kind)
            if self.org.adaptive and task:
                for k in TASKS:
                    d.theta[k] = round(min(10.0, max(1.0, d.theta[k] + (-THETA_DOWN if k == task else THETA_UP))), 2)
        if kind == "search":
            d.task = {"kind": "search", "area": payload, "in": 0}
        elif kind == "site":
            sid, pos, src = payload
            if sid in self.phantom_sids:
                self.counts["phantom_assign"] += 1
                self.counts["phantom_assign_healthy"] += int(d.aid not in self.faulty)
            if src == "advert":
                self.followers[sid] = self.followers.get(sid, 0) + 1
                if self.org.quorum and self.followers[sid] >= BEE_QUORUM:
                    self.adverts = [a for a in self.adverts if a["sid"] != sid]
            if (self.org.kind == "school" and self.org.quorum and self.danger[ix(pos)]
                    and self.heading_to(sid, [o for o in self.drones if o is not d and self.in_range(d, o)]) < SCHOOL_QUORUM - 1):
                d.task = {"kind": "stage", "sid": sid, "pos": pos, "src": src, "since": t}
                self.counts["staged"] += 1
            else:
                d.task = {"kind": "site", "sid": sid, "pos": pos, "src": src, "wait": 0}
        elif kind == "follow":
            d.task = {"kind": "follow", "target": payload, "hops": 0}
        elif kind == "relay":
            d.task = {"kind": "relay", "until": t + self.cfg.relay_ticks}
        else:
            d.task = {"kind": "wait", "until": t + 2} if on_base(d.pos) else {"kind": "return"}
        d.tasks_done[d.task["kind"]] = d.tasks_done.get(d.task["kind"], 0) + 1

    # ================================================================ hierarchy coordinator
    def coord_system(self) -> str:
        c = self.cfg
        fire = ("A fire is spreading; it kills victims it reaches and destroys drones caught in it, and flying right "
                "next to the flames risks heat damage. " if c.fire_ignitions > 0 else "There is no fire in this mission. ")
        return (f"You coordinate a team of {c.n_drones} search-and-rescue drones from the base station after an earthquake, "
                f"in a disaster area of {SIZE} by {SIZE} cells with the base in the middle. Drones fly up to {c.speed} "
                f"cells per tick and spot victims within {c.sense} cells. Most victims are rescued when one drone hovers "
                "over them for two ticks; victims trapped under rubble need two drones there at the same time. " + fire +
                f"Batteries last {c.battery} ticks of flight; drones recharge at base, and their autopilot flies them home "
                f"when the battery runs low. Radios reach {c.comms:.0f} cells, and drones relay for each other; you hear "
                "only drones connected to the base network. The goal is to rescue as many victims as possible, as early "
                "as possible. You read the drones' reports and assign each idle drone one option.")

    def coordinate(self, ready: list, t: int):
        rng = random.Random(stable_seed(self.seed, t, "coord-order"))
        lines = []
        for o in self.drones:
            if o.alive and self.connected[o.aid]:
                lines.append(f"- drone {o.aid}: {'at base' if on_base(o.pos) else place(o.pos)}, battery {int(o.battery)} "
                             f"ticks, {'idle, awaiting orders' if o in ready else self.status(o)}")
            elif o.aid in self.last_report:
                tk, pos, st, b = self.last_report[o.aid]
                lines.append(f"- drone {o.aid}: out of radio range since tick {tk} (last report: "
                             f"{'at base' if on_base(pos) else place(pos)}, {st})")
            else:
                lines.append(f"- drone {o.aid}: out of radio range, no report yet")
        conn = [o for o in self.drones if o.alive and self.connected[o.aid]]
        sites = sorted((sid for sid, k in self.board.items() if k.waiting > 0), key=lambda s: (self.board[s].tick, s))
        slines = []
        for sid in sites:
            k = self.board[sid]
            h = self.heading_to(sid, conn)
            slines.append(f"- the site {place(k.pos)}: {self.counts_text(k.normal, k.trapped)} (reported at tick {k.tick}); "
                          f"{h} drone{'s' if h != 1 else ''} heading there or working there{self.fire_note(k.pos)}")
        cov = ", ".join(f"{AREAS[a]} {self.seen_pct(self.board_seen, a)}%" for a in range(16))
        areas = list(range(16))
        rng.shuffle(areas)
        menu = [("search", a, f"Search the {AREAS[a]} area") for a in areas]
        places = [("site", (sid, self.board[sid].pos, "base"), f"Go to the site {place(self.board[sid].pos)} and rescue the victims there")
                  for sid in sites]
        rng.shuffle(places)
        menu += places
        menu.append(("relay", None, f"Hold position as a radio relay for {self.cfg.relay_ticks} ticks"))
        menu.append(("return", None, "Return to base to recharge (at base: wait 2 ticks)"))
        fire = ""
        if self.cfg.fire_ignitions > 0:
            areas_on_fire = sorted({area_of((int(x), int(y))) for x, y in zip(*self._fire_xy)} - {-1})
            fire = ("Fire: burning in the " + ", ".join(AREAS[a] for a in areas_on_fire) + " area"
                    + ("s" if len(areas_on_fire) > 1 else "") + ".\n") if areas_on_fire else "Fire: nothing is burning now.\n"
        body = (f"Tick {t} of {self.cfg.ticks}.\n{fire}Drones:\n" + "\n".join(lines)
                + "\nVictim sites reported to base:\n" + ("\n".join(slines) if slines else "none")
                + f"\nArea coverage known to base: {cov}.\n"
                + "\nIdle drones awaiting orders: " + ", ".join(str(o.aid) for o in ready) + ".\n"
                + "Options for every idle drone (the same numbers for all drones):\n"
                + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(menu))
                + "\n\nAssign every idle drone one option.\n" + FORMAT_RULES.replace("each on its own line", "one per drone")
                + "\n" + "\n".join(f"DRONE {o.aid}: <option number>" for o in ready))
        dec = Decision(-1, t, self.coord_system(), body, len(menu), (), default=1)
        keep = self.engine.max_output_tokens
        self.engine.max_output_tokens = max(keep, 600, 40 * len(ready))   # one order per drone fits (> 600 only for 16+ idle)
        self.engine.run([dec])
        self.engine.max_output_tokens = keep
        self.counts["coord_calls"] += 1
        if self.engine.policy is not None:
            got = {o.aid: dec.out[f"drone{o.aid}"] for o in ready if dec.out.get(f"drone{o.aid}") is not None}
        else:
            got = parse_orders(dec.raw, "DRONE", [o.aid for o in ready])
        miss = sum(1 for o in ready if not 1 <= got.get(o.aid, 0) <= len(menu))
        self.counts["unread_orders"] += miss
        self.engine.order_failures += miss
        for o in ready:
            n = got.get(o.aid, len(menu))
            choice = menu[n - 1] if 1 <= n <= len(menu) else menu[-1]
            np.maximum(o.seen, self.board_seen, out=o.seen)        # the order comes with the base's map
            if choice[0] == "site":
                sid = choice[1][0]
                o.known[sid] = Know(self.board[sid].pos, self.board[sid].normal, self.board[sid].trapped,
                                    self.board[sid].tick, "base")
            self.counts["decisions"] += 1
            self.choices.append((t, o.aid, reason_code(o.reason), choice[0], "base" if choice[0] == "site" else "",
                                 int(1 <= n <= len(menu))))
            self.assign(o, choice, t)

    # ================================================================ movement and sensing
    def search_target(self, d: Drone, a: int, t: int):
        cand = AREA_MASK[a] & (d.seen < 0) & ~self.heat
        if self.org.kind == "ant":
            near = (X - d.pos[0]) ** 2 + (Y - d.pos[1]) ** 2 <= self.cfg.mark_range ** 2
            cand &= ~(near & (self.S >= MARK_SKIP))
        if not cand.any():
            cand = AREA_MASK[a] & (d.seen >= 0) & (d.seen < t - self.cfg.stale) & ~self.heat
        if not cand.any():
            return None
        dd = np.maximum(np.abs(X - d.pos[0]), np.abs(Y - d.pos[1])) + 0.01 * np.hypot(X - d.pos[0], Y - d.pos[1])
        i = np.unravel_index(int(np.argmin(np.where(cand, dd, 1e9))), dd.shape)
        return int(i[0]) - R, int(i[1]) - R

    def waypoint(self, d: Drone, t: int):
        k = d.task["kind"]
        if k == "search":                           # keep the sweep goal until it has been seen (stable detours)
            g = d.task.get("goal")
            if g is not None and not self.heat[ix(g)] and (d.seen[ix(g)] < 0 or d.seen[ix(g)] < t - self.cfg.stale):
                return g
            g = self.search_target(d, d.task["area"], t)
            d.task["goal"] = g
            return g
        if k in ("site", "stage"):
            if k == "stage" and self.danger[ix(d.pos)]:
                return (0, 0)                       # already inside the danger zone: back out toward base
            return d.task["pos"]
        if k == "follow":
            return d.task["target"]
        if k in ("return", "reconnect"):
            return (0, 0)
        return None

    def move(self, t: int):
        found_any = {}
        for d in self.drones:
            if not d.alive or d.task is None or d.idle:
                if d.alive:
                    self.sense(d, [d.pos], t, found_any)
                continue
            centres = [d.pos]
            start = d.pos
            for _ in range(self.cfg.speed):
                tgt = self.waypoint(d, t)
                if tgt is None or tgt == d.pos:
                    break
                plan = (d.task["kind"] in ("return", "reconnect") and bool(self.burn.any())) or d.task.get("detour", -1) >= t
                nxt, planned = self.next_step(d.pos, tgt, t, plan)
                if planned and not plan:
                    d.task["detour"] = t + 6          # keep to the planned path for a while (no oscillation)
                if nxt == d.pos:
                    break
                if d.task["kind"] == "stage" and self.danger[ix(nxt)] and not self.danger[ix(d.pos)]:
                    break                           # wait at the edge of the danger zone
                if on_base(d.pos) and d.task["kind"] == "return":
                    break
                d.pos = nxt
                centres.append(nxt)
                i0, j0 = ix(nxt)
                sr = self.cfg.sense
                d.seen[max(0, i0 - sr):i0 + sr + 1, max(0, j0 - sr):j0 + sr + 1] = t
                self.lay_trail(d)
                if d.task["kind"] == "return" and on_base(d.pos):
                    break
            self.sense(d, centres, t, found_any)
            moving = d.task["kind"] in ("search", "site", "follow", "return", "reconnect")
            tgt = self.waypoint(d, t) if moving else None
            d.task["stuck"] = d.task.get("stuck", 0) + 1 if (moving and d.pos == start and tgt not in (None, d.pos)) else 0
            self.after_move(d, t, found_any.get(d.aid, []))
            if d.alive and not d.idle and d.task.get("stuck", 0) >= 3 and d.task["kind"] not in ("return", "reconnect"):
                self.idle(d, "The fire blocks your way; you could not get through for three ticks.")

    def lay_trail(self, d: Drone):
        m = d.mark
        if not m:
            return
        k = d.known.get(m["sid"])
        if k is None or k.waiting == 0 or m["left"] <= 0:
            d.mark = None
            return
        if d.pos == self.sites[m["sid"]].pos:
            return
        self.V[ix(d.pos)] += m["level"] * m["left"] / TRAIL_LEN
        m["left"] -= 1

    def sense(self, d: Drone, centres: list, t: int, found_any: dict):
        s = self.cfg.sense
        mask = np.zeros((SIZE, SIZE), bool)
        for c in centres:
            i, j = ix(c)
            mask[max(0, i - s):i + s + 1, max(0, j - s):j + s + 1] = True
        d.seen[mask] = t
        self.ever |= mask
        if self.org.kind == "ant":
            self.S[mask] = np.minimum(3.0, self.S[mask] + MARK_SEARCH)
        tgt = d.task["sid"] if d.task and d.task["kind"] == "site" else None
        for site in self.live_sites(t):
            if not mask[ix(site.pos)]:
                continue
            k = d.known.get(site.sid)
            n, tr = self.perceive(d, site)
            if k is not None and k.src == "self":
                self.observe(d, site, t)
            elif site.sid == tgt and d.pos == site.pos:
                self.observe(d, site, t)            # it came here on purpose and looks closely
            elif n + tr > 0:
                p = self.cfg.p_rubble if site.rubble else self.cfg.p_open
                if random.Random(stable_seed(self.seed, site.sid, d.aid, t, "detect")).random() < p:
                    self.observe(d, site, t)
                    self.detected.setdefault(site.sid, t)
                    if k is None:                   # new to this drone (not only heard of)
                        self.counts["phantom_found" if site.fake else "found"] += 1
                        found_any.setdefault(d.aid, []).append(site.sid)
            elif k is not None:
                self.observe(d, site, t)            # a site it knew of has no victim waiting any more

    def after_move(self, d: Drone, t: int, found: list):
        k = d.task["kind"]
        if found and k in ("search", "follow", "relay", "stage", "site", "reconnect") and not (
                k == "site" and d.task["sid"] in found and len(found) == 1):
            new = [f"You found the site {place(self.sites[s].pos)}: {self.counts_text(d.known[s].normal, d.known[s].trapped)}." for s in found]
            if k == "reconnect":
                d.notes += new
            else:
                self.idle(d, " ".join(new))
                return
        if k == "search":
            if area_of(d.pos) == d.task["area"]:
                d.task["in"] += 1
            if self.search_target(d, d.task["area"], t) is None:
                self.idle(d, f"You finished searching the {AREAS[d.task['area']]} area.")
            elif d.task["in"] >= self.cfg.search_ticks:
                self.idle(d, f"You have searched the {AREAS[d.task['area']]} area for {self.cfg.search_ticks} ticks and "
                             f"have now seen {self.seen_pct(d.seen, d.task['area'])}% of it.")
        elif k == "site" and d.pos == d.task["pos"]:
            site = self.sites[d.task["sid"]]
            self.observe(d, site, t)
            if d.known[site.sid].waiting == 0:
                self.idle(d, f"You reached the site {place(site.pos)} and found no victim waiting there.")
                self.no_entry(site.pos)
        elif k == "follow" and d.pos == d.task["target"]:
            peaks, _, _ = self.ant_sense(d)
            here = self.V[ix(d.pos)]
            higher = [(lv, c) for c, lv in peaks if lv > here + 0.05 and c != d.pos]
            if higher and d.task["hops"] < 4:
                d.task["target"], d.task["hops"] = max(higher)[1], d.task["hops"] + 1
            else:
                self.idle(d, "You reached the end of the victim marks and found no new victims.")
                self.no_entry(d.pos)
        elif k == "return" and on_base(d.pos):
            d.task = {"kind": "recharge"}
        elif k == "relay" and t + 1 >= d.task["until"]:
            self.idle(d, "Your relay hold ended.")
        elif k == "wait" and t + 1 >= d.task["until"]:
            self.idle(d, "You waited at base.")
        elif k == "stage":
            sid = d.task["sid"]
            near = [o for o in self.drones if o is not d and self.in_range(d, o)]
            if not self.danger[ix(d.task["pos"])] or self.heading_to(sid, near) >= SCHOOL_QUORUM - 1:
                d.task = {"kind": "site", "sid": sid, "pos": d.task["pos"], "src": d.task["src"], "wait": 0}
            elif t - d.task["since"] >= STAGE_TICKS:
                self.idle(d, f"No other drone joined you at the edge of the danger zone before the site {place(d.task['pos'])}.")

    def idle(self, d: Drone, reason: str):
        d.idle, d.reason = True, reason

    def no_entry(self, p):
        """ant-noentry: a drone that finds no victim where marks lead, or at a site, erases the victim marks nearby."""
        if self.org.kind == "ant" and self.org.noentry:
            self.V[np.maximum(np.abs(X - p[0]), np.abs(Y - p[1])) <= NOENTRY_R] = 0.0
            self.counts["noentry"] += 1

    # ================================================================ rescue work
    def work(self, t: int):
        for s in self.live_sites(t):
            present = [d for d in self.drones if d.alive and not d.idle and d.task and d.task["kind"] == "site"
                       and d.task["sid"] == s.sid and d.pos == s.pos]
            if not present:
                continue
            if s.fake:                              # a phantom site: only a faulty sensor shows (trapped) victims
                for d in present:
                    self.observe(d, s, t)
                    k = d.known[s.sid].trapped
                    if k == 0:
                        self.idle(d, f"No victim is waiting at the site {place(s.pos)} any more.")
                        continue
                    d.task["wait"] += 1
                    if d.task["wait"] > self.cfg.wait_max:
                        self.idle(d, f"At the site {place(s.pos)} only victims trapped under rubble remain ({k}), and no "
                                     "second drone has come to help you." if len(present) == 1 else
                                  f"Other drones are rescuing the remaining victims at the site {place(s.pos)}; there is "
                                  "nothing for you to do there.")
                continue
            wait = [self.victims[v] for v in s.victims if self.victims[v].state == "waiting"]
            trapped = sorted([v for v in wait if v.trapped], key=lambda v: (-v.progress, v.vid))
            normal = sorted([v for v in wait if not v.trapped], key=lambda v: (-v.progress, v.vid))
            free = list(present)
            jobs = []
            for v in trapped:
                if len(free) >= 2:
                    jobs.append((v, [free.pop(0), free.pop(0)]))
            for v in normal:
                if free:
                    jobs.append((v, [free.pop(0)]))
            busy = set()
            for v, ws in jobs:
                v.progress += 1
                busy |= {w.aid for w in ws}
                if v.progress >= 2:
                    v.state, v.tick = "rescued", t
                    if self.first_rescue is None:
                        self.first_rescue = t
                    for w in ws:
                        w.rescued += 1
            n, k = self.waiting(s)
            for d in present:
                self.observe(d, s, t)
                if n + k == 0:
                    self.idle(d, f"No victim is waiting at the site {place(s.pos)} any more.")
                    self.no_entry(s.pos)
                elif d.aid in busy:
                    d.task["wait"] = 0
                else:
                    d.task["wait"] += 1
                    if d.task["wait"] > self.cfg.wait_max:
                        if n == 0 and len(present) == 1:
                            self.idle(d, f"At the site {place(s.pos)} only victims trapped under rubble remain "
                                         f"({k}), and no second drone has come to help you.")
                        else:
                            self.idle(d, f"Other drones are rescuing the remaining victims at the site {place(s.pos)}; "
                                         "there is nothing for you to do there.")

    # ================================================================ batteries and hazards
    def batteries(self, t: int):
        c = self.cfg
        for d in self.drones:
            if not d.alive:
                continue
            k = d.task["kind"] if d.task else None
            if on_base(d.pos) and (k in ("recharge", "wait", None) or d.idle or (k == "reconnect" and self.down(t))):
                d.battery = min(float(c.battery), d.battery + c.battery / c.recharge)
                if k == "recharge" and d.battery >= c.battery:
                    self.idle(d, "You are at base with a full battery.")
                continue
            if not on_base(d.pos):
                d.battery -= 1
            if d.battery <= 0 and not on_base(d.pos):
                d.alive, d.lost = False, "battery"
                continue
            home = self.path_dist((0, 0), t).get(d.pos, cheb(d.pos, (0, 0))) if self.burn.any() else cheb(d.pos, (0, 0))
            need = math.ceil(home / c.speed) + 2
            if k != "return" and not on_base(d.pos) and d.battery <= need:
                d.idle, d.task = False, {"kind": "return"}
                d.notes = ["Your battery ran low and the autopilot flew you back to base."]

    def hazard(self, t: int):
        for s in self.live_sites(t):
            if self.burn[ix(s.pos)]:
                for v in s.victims:
                    vv = self.victims[v]
                    if vv.state == "waiting":
                        vv.state, vv.tick = "dead", t
        for d in self.drones:
            if not d.alive:
                continue
            if self.burn[ix(d.pos)]:
                d.alive, d.lost = False, "fire"
            elif self.heat[ix(d.pos)] and random.Random(stable_seed(self.seed, d.aid, t, "heat")).random() < self.cfg.heat_risk:
                d.alive, d.lost = False, "heat"

    # ================================================================ episode
    def step(self, t: int):
        self._t = t
        self._bfs = {}
        self.set_fire(t)
        self.hazard(t)
        self.radio()
        self.channels(t)
        self.decide(t)
        self.move(t)
        self.work(t)
        self.batteries(t)
        for d in self.drones:
            if d.alive:
                self.counts["alive_ticks"] += 1
                self.counts["link_ticks"] += int(bool(self.connected.get(d.aid)))
                if self.phantom_sids and d.task and d.task["kind"] in ("site", "stage") and d.task["sid"] in self.phantom_sids:
                    self.counts["phantom_ticks"] += 1
        total = len(self.victims)
        self.curve.append(round(sum(1 for v in self.victims if v.state == "rescued") / total, 4))
        if t % 5 == 4:
            self.cov_curve.append(round(float(self.ever[SEARCH_MASK].mean()), 4))
        if t % 2 == 0:
            self.trace.append([(d.pos[0], d.pos[1], int(d.alive)) for d in self.drones])

    def run(self) -> dict:
        for t in range(self.cfg.ticks):
            self.step(t)
        vs = self.victims
        rescued = [v for v in vs if v.state == "rescued"]
        trapped = [v for v in vs if v.trapped]
        late = [v for v in vs if self.sites[v.sid].group == "late"]
        lost = [d for d in self.drones if not d.alive]
        return {
            "score": len(rescued) / len(vs), "rescued": len(rescued), "victims": len(vs),
            "dead": sum(1 for v in vs if v.state == "dead"), "first_rescue": self.first_rescue,
            "auc": sum(self.curve) / len(self.curve), "curve": self.curve,
            "coverage": float(self.ever[SEARCH_MASK].mean()), "coverage_curve": self.cov_curve,
            "lost": len(lost), "lost_by": {k: sum(1 for d in lost if d.lost == k) for k in ("fire", "heat", "battery")},
            "trapped_rescued": sum(1 for v in trapped if v.state == "rescued"), "trapped_total": len(trapped),
            "late_rescued": sum(1 for v in late if v.state == "rescued"), "late_total": len(late),
            "rescue_ticks": sorted(v.tick for v in rescued), "counts": dict(self.counts),
            "tasks": {k: sum(d.tasks_done.get(k, 0) for d in self.drones) for k in
                      ("search", "site", "stage", "follow", "relay", "return", "wait")},
            "choices": self.choices,
            "audit": {"site_options": self.audit["site_options"], "violations": self.audit["violations"],
                      "examples": self.audit["examples"]},
            "fire_cells": int(((self.ign <= self.cfg.ticks) & SEARCH_MASK).sum()),
            "trace": self.trace,
        }
