"""Central-place foraging: exploration, recruitment and adaptation in a landscape that changes.

Agents leave the nest, travel to a food patch, collect a load whose size depends on the patch's quality, and
return; every return is one LLM decision about where to go next and how strongly to recommend the patch just
used. Patches deplete and new ones appear; in the trail variants every patch is a route to one inexhaustible
source and only the route length differs (a double-bridge design), with a shortcut that opens late or the best
route blocked mid-episode (Goss et al. 1989). Colonies can grow with the food they bring in, and two colonies
with different organizations can compete for the same patches.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional

from .common import (parse_orders, COMPASS8, FORMAT_RULES, Decision, DecisionEngine, Org, coord_budget, org_guide, stable_seed)

FLOWERS = {  # quality band -> descriptions seen on a visit
    "high": ["a linden tree in full bloom, loud with insects", "a field of phacelia in fresh flower",
             "a large stand of flowering raspberry"],
    "mid": ["a clover meadow with many flowers half open", "a hedge of hawthorn past its best bloom",
            "a patch of thistles, some in flower"],
    "low": ["dandelions, most of them gone to seed", "a few scattered buttercups", "a mown verge with sparse daisies"],
}


@dataclass
class Patch:
    pid: int
    sector: int
    distance: float
    q: float                 # nectar per load (0-1)
    volume: float            # loads left (inf for a trail source)
    appears: int = 0
    blocked_from: int = 10 ** 9
    route: str = ""          # trail variants: name of the route
    find: float = 0.8        # probability that exploring its direction finds it
    text: str = ""
    withers: int = 10 ** 9   # flux: tick from which the patch has stopped flowering (empty, no longer found)

    @property
    def where(self) -> str:
        if self.route:
            return f"the {self.route}"
        return f"the patch to the {COMPASS8[self.sector]}, about {self.distance:.0f} units from the nest"

    def travel(self, tick: int) -> float:
        return self.distance * (3.0 if tick >= self.blocked_from else 1.0)


@dataclass
class Forager:
    aid: int
    colony: int
    busy_until: int = 0
    target: int = -1
    last: Optional[dict] = None           # result of the last trip
    memory: dict = field(default_factory=dict)  # pid -> (yield, tick, note)
    repeats: dict = field(default_factory=dict)
    trait: str = ""              # heritable temperament (evolution experiment)
    delivered: float = 0.0       # food this agent brought home
    delay: int = 0               # ticks spent advertising before the next trip
    signals: int = 0
    pending: Optional[tuple] = None   # (last, [(pid, memory entry)]) of the trip under way, known on return
    exploring: str = ""          # direction of an exploration under way (its destination is unknown until return)
    reveal: int = -1             # destination an exploration found, shown as the agent's target once it is back


@dataclass
class ForageConfig:
    name: str
    variant: str = "patchy"       # patchy | renew | growth | trail | shortcut | block | compete
    ticks: int = 80
    n0: int = 8
    n_max: int = 8
    grow_every: float = 3.0       # food units per new agent when growing
    speed: float = 4.0
    coord_every: int = 2          # hierarchy: coordinator acts every this many ticks
    opponent: str = "solitary"    # compete: organization of the rival colony
    dance_cost: float = 0.0       # ticks spent at the nest per 10 units of advertisement strength
    block_at: int = 0             # block: tick at which the shortest path is blocked (0 = half the episode)
    world_key: str = ""           # name the landscape is drawn from ("" = this mission's name)


FLUX_N, FLUX_START, FLUX_EVERY, FLUX_LIFE = 12, 3, 6, 24     # forage-flux: patches, at start, interval, lifetime


def make_patches(cfg: ForageConfig, seed: int) -> list:
    rng = random.Random(stable_seed("forage", cfg.world_key or cfg.name, seed))
    out = []
    if cfg.variant in ("trail", "shortcut", "block"):
        names = ["path along the dry creek bed", "path over the fallen log", "path under the bramble hedge"]
        lens = [18.0, 30.0, 40.0]
        rng.shuffle(names)
        rng.shuffle(lens)                  # which path is shortest is not tied to its position or name
        for i, (nm, ln) in enumerate(zip(names, lens)):
            out.append(Patch(i, i, ln, 1.0, float("inf"), route=nm, text="a large, inexhaustible food source"))
        if cfg.variant == "shortcut":
            out.append(Patch(3, 3, 9.0, 1.0, float("inf"), appears=cfg.ticks // 3, route="new gap through the stone wall",
                             text="a large, inexhaustible food source"))
        if cfg.variant == "block":
            min(out, key=lambda p: p.distance).blocked_from = cfg.block_at or cfg.ticks // 2   # the shortest path is blocked
        return out
    if cfg.variant == "flux":            # fast change: short-lived, small patches, a new one every FLUX_EVERY ticks
        out = []
        for i in range(FLUX_N):
            q = rng.choice([0.25, 0.45, 0.65, 0.9])
            band = "high" if q >= 0.8 else "mid" if q >= 0.4 else "low"
            appears = 0 if i < FLUX_START else FLUX_EVERY * (i - FLUX_START + 1)
            out.append(Patch(i, rng.randrange(8), rng.uniform(10, 36), q, float(rng.randint(4, 8)), appears=appears,
                             text=rng.choice(FLOWERS[band]), withers=appears + FLUX_LIFE))
        rich = max(out, key=lambda p: (p.q, -p.appears))
        rich.distance = max(rich.distance, 28.0)
        return out
    if cfg.variant == "sparse":          # one rich, distant patch among poor nearby ones: finding it pays only if shared
        secs = rng.sample(range(8), 6)
        out = [Patch(0, secs[0], rng.uniform(22, 26), 0.95, 80.0, text=rng.choice(FLOWERS["high"]), find=0.25)]
        for i, sec in enumerate(secs[1:], 1):
            out.append(Patch(i, sec, rng.uniform(8, 14), 0.15, 12.0, text=rng.choice(FLOWERS["low"])))
        return out
    n = 7
    sectors = [rng.randrange(8) for _ in range(n)]
    for i in range(n):
        q = rng.choice([0.25, 0.45, 0.65, 0.9])
        band = "high" if q >= 0.8 else "mid" if q >= 0.4 else "low"
        appears = 0
        if cfg.variant == "renew" and i >= 4:
            appears = (cfg.ticks // 4) * (i - 3)
        out.append(Patch(i, sectors[i], rng.uniform(10, 36), q, float(rng.randint(8, 18)), appears=appears,
                         text=rng.choice(FLOWERS[band])))
    # make the richest patch far from the nest so that information about it is worth sharing
    rich = max(out, key=lambda p: (p.q, -p.appears))
    rich.distance = max(rich.distance, 28.0)
    return out


FLUX_TEXT = (" Flowers here bloom and fade quickly: patches are small, new ones open often, and each stops flowering "
             "a short while after it opens.")


class Colony:
    def __init__(self, cid: int, org: Org, nest: tuple, n0: int, n_max: int):
        self.cid, self.org, self.nest, self.n_max = cid, org, nest, n_max
        self.agents = [Forager(i, cid) for i in range(n0)]
        self.food = 0.0
        self.curve: list = []
        self.dances: list = []        # (pid, strength, aid, until_tick)
        self.pheromone: dict = {}
        self.messages: list = []      # (tick, aid, text)
        self.orders: dict = {}
        self.discovered: set = set()
        self.trips: list = []         # (tick, pid) of every trip to a destination
        self.empty_trips = 0          # trips to a destination that was exhausted (or had stopped flowering)
        self.noentry: list = []       # ant-noentry: (tick, pid, aid) of every no-entry signal
        self.stops: list = []         # bee-stop: (tick, pid, aid) of every stop signal


class ForageMission:
    family = "forage"

    def __init__(self, cfg: ForageConfig, org: Org, engine: DecisionEngine, seed: int,
                 opp_engine: Optional[DecisionEngine] = None):
        from .common import ORGS
        self.cfg, self.org, self.engine, self.seed = cfg, org, engine, seed
        self.patches = make_patches(cfg, seed)
        if cfg.variant == "compete":
            self.colonies = [Colony(0, org, (-12.0, 0.0), cfg.n0, cfg.n_max),
                             Colony(1, ORGS[cfg.opponent], (12.0, 0.0), cfg.n0, cfg.n_max)]
            self.engines = [engine, opp_engine or engine]
        else:
            self.colonies = [Colony(0, org, (0.0, 0.0), cfg.n0, cfg.n_max)]
            self.engines = [engine]
        self.neigh = {}
        self.missing_orders = [0] * len(self.colonies)      # coordinator orders that could not be read, per colony
        self._seen = {}
        self._watched = {}       # bee-stop: (colony, agent) -> {pid: strength} of the advertisements it watches now

    # ---------------------------------------------------------------- geometry
    def dist(self, col: Colony, p: Patch, tick: int) -> float:
        if col.nest == (0.0, 0.0) or p.route:
            return p.travel(tick)
        ang = math.radians(p.sector * 45)
        px, py = p.distance * math.sin(ang), p.distance * math.cos(ang)
        d = math.hypot(px - col.nest[0], py - col.nest[1])
        return d * (3.0 if tick >= p.blocked_from else 1.0)

    def xy(self, p: Patch) -> tuple:
        ang = math.radians(p.sector * 45)
        return p.distance * math.sin(ang), p.distance * math.cos(ang)

    def sector_of(self, col: Colony, p: Patch) -> int:
        """Compass sector of a patch as seen from this colony's nest."""
        if col.nest == (0.0, 0.0) or p.route:
            return p.sector
        x, y = self.xy(p)
        b = (math.degrees(math.atan2(x - col.nest[0], y - col.nest[1])) + 360) % 360
        return int(((b + 22.5) // 45) % 8)

    def where(self, col: Colony, p: Patch) -> str:
        if p.route:
            return f"the {p.route}"
        d = p.distance if col.nest == (0.0, 0.0) else math.hypot(self.xy(p)[0] - col.nest[0], self.xy(p)[1] - col.nest[1])
        return f"the patch to the {COMPASS8[self.sector_of(col, p)]}, about {d:.0f} units from the nest"

    def live(self, tick: int) -> list:
        return [p for p in self.patches if p.appears <= tick]

    def system(self, col: Colony) -> str:
        goal = ("Your colony collects food. Each trip, you choose where to go; the amount you bring back depends on "
                "how rich the place is, and long trips take more time, so food per unit of time is what counts.")
        if self.cfg.variant in ("trail", "shortcut", "block"):
            goal = ("Your colony carries food from one large source back to the nest. Several paths lead there; they "
                    "differ only in length, and you do not know the lengths until you walk them. The colony gains "
                    "most when its members use the fastest path.")
        if self.cfg.variant == "compete":
            goal += " Another colony forages in the same landscape and empties the same patches."
        goal += FLUX_TEXT if self.cfg.variant == "flux" else ""
        return f"You are a forager in a colony of up to {col.n_max} agents. {goal} {org_guide(col.org)}"

    def coord_system(self, col: Colony) -> str:
        goal = ("Each trip, a forager goes where you send it; the amount it brings back depends on how rich the place "
                "is, and long trips take more time, so food per unit of time is what counts.")
        if self.cfg.variant in ("trail", "shortcut", "block"):
            goal = ("The colony carries food from one large source back to the nest. Several paths lead there; they "
                    "differ only in length, which foragers learn only by walking them. The colony gains most when its "
                    "foragers use the fastest path.")
        if self.cfg.variant == "compete":
            goal += " Another colony forages in the same landscape and empties the same patches."
        goal += FLUX_TEXT if self.cfg.variant == "flux" else ""
        if col.org.bandwidth:
            return (f"You coordinate the foragers of a colony of up to {col.n_max} agents. {goal} You can read the "
                    f"reports of only {col.org.bandwidth} foragers per decision, picked at random each time, and you "
                    "assign each idle forager one of its options.")
        return (f"You coordinate the foragers of a colony of up to {col.n_max} agents. {goal} You read every "
                "forager's reports and assign each idle forager one of its options.")

    # ---------------------------------------------------------------- options and channels
    def options(self, col: Colony, a: Forager, tick: int) -> list:
        trail = self.cfg.variant in ("trail", "shortcut", "block")
        opts = []
        if trail:
            known = [p for p in self.live(tick) if p.appears == 0 or p.pid in a.memory]
            for p in known:
                m = a.memory.get(p.pid)
                note = (" (you found it while searching and have not walked it yet)" if m and m[2] is None
                        else f" (your last trip there took {m[2]} ticks)" if m else "")
                opts.append(("go", p.pid, f"Take {self.where(col, p)}{note}"))
        else:
            secs = list(range(8))
            random.Random(stable_seed(self.seed, col.cid, a.aid, tick, "order")).shuffle(secs)
            for sec in secs:
                opts.append(("explore", sec, f"Explore to the {COMPASS8[sec]}"))
            for pid, (y, t, note) in sorted(a.memory.items(), key=lambda kv: -kv[1][0]):
                opts.append(("go", pid, f"Return to {self.where(col, self.patches[pid])} (you collected {y:.2f} at tick {t}; {note})"))
        seen = {o[1] for o in opts if o[0] == "go"}
        info = self.channel(col, a, tick)
        self._seen[(col.cid, a.aid)] = info
        for pid, label in info:
            if pid not in seen and self.patches[pid].appears <= tick:
                opts.append(("go", pid, label))
                seen.add(pid)
        if trail:      # paths in a fresh random order for every agent and tick: no position bias
            random.Random(stable_seed(self.seed, col.cid, a.aid, tick, "order")).shuffle(opts)
            opts.append(("explore", -1, "Search for another way to the food (takes time; may find nothing)"))
        opts.append(("rest", -1, "Rest at the nest for a short while"))
        return opts

    def bee_info(self, col: Colony, a: Forager, tick: int) -> list:
        """Advertisements this forager watches: three draws from the live dances of others, by strength."""
        out = []
        live = [d for d in col.dances if d[3] >= tick and d[2] != a.aid]
        seen = {}
        if live:
            rng = random.Random(stable_seed(self.seed, col.cid, a.aid, tick, "dance"))
            for _ in range(min(3, len(live))):
                pid, st, _, _ = rng.choices(live, weights=[max(0.1, d[1]) for d in live])[0]
                seen[pid] = max(seen.get(pid, 0), st)
            for pid, st in sorted(seen.items(), key=lambda kv: -kv[1]):
                out.append((pid, f"Follow an advertisement for {self.where(col, self.patches[pid])} ({st:.0f} of 10 strength)"))
        if col.org.stop > 0:
            self._watched[(col.cid, a.aid)] = {pid: st for pid, st in seen.items() if self.patches[pid].appears <= tick}
        return out

    def ant_info(self, col: Colony, a: Forager, tick: int) -> list:
        out = []
        for pid, lvl in sorted(col.pheromone.items(), key=lambda kv: -kv[1]):
            if lvl >= 0.3:
                out.append((pid, f"Follow the marks to {self.where(col, self.patches[pid])} (mark strength {lvl:.1f})"))
        return out

    def bee_first(self, col: Colony, a: Forager, tick: int) -> bool:
        """Combined design: which channel's options and text come first, drawn per agent and tick (no bias)."""
        return random.Random(stable_seed(self.seed, col.cid, a.aid, tick, "channels")).random() < 0.5

    def report(self, col: Colony, o: Forager, pid: int) -> str:
        """Conditional flock: what a neighbour itself reports about the destination it is heading for (only trips it
        has completed, so nothing about the trip under way)."""
        m = o.memory.get(pid)
        if m is None:
            return "it has not been there before"
        if self.patches[pid].route:
            return ("it found it while searching and has not walked it yet" if m[2] is None
                    else f"its last trip there took {m[2]} ticks")
        return f"it brought back {m[0]:.2f} from there at tick {m[1]}"

    def channel(self, col: Colony, a: Forager, tick: int) -> list:
        kind, out = col.org.kind, []
        if kind == "beeant":
            bee, ant = self.bee_info(col, a, tick), self.ant_info(col, a, tick)
            out = bee + ant if self.bee_first(col, a, tick) else ant + bee
        elif kind == "bee":
            out = self.bee_info(col, a, tick)
        elif kind == "ant":
            out = self.ant_info(col, a, tick)
        elif kind == "flock" and col.org.shows_reports:
            for j in self.neighbours(col, a):
                o = col.agents[j]
                if o.target >= 0:
                    out.append((o.target, f"Go with neighbour {j} to {self.where(col, self.patches[o.target])} "
                                          f"({self.report(col, o, o.target)})"))
        elif kind == "flock":
            for j in self.neighbours(col, a):
                o = col.agents[j]
                if o.target >= 0:
                    y = o.last["yield"] if o.last and o.last.get("pid") == o.target else None
                    out.append((o.target, f"Go with neighbour {j} to {self.where(col, self.patches[o.target])}"
                                          + (f" (they last brought back {y:.2f})" if y is not None else "")))
        elif kind == "board":
            for pid in sorted({pid for o in col.agents for pid in o.memory if self.patches[pid].appears <= tick}):
                out.append((pid, f"Go to {self.where(col, self.patches[pid])} (reported on the board)"))
        elif kind == "broadcast":
            for t, aid, pid, text in col.messages:
                if pid >= 0 and aid != a.aid and tick - t <= 8:
                    out.append((pid, f"Go to {self.where(col, self.patches[pid])}, as discussed in the messages"))
        return out

    def neighbours(self, col: Colony, a: Forager) -> list:
        n, k = len(col.agents), min(col.org.neighbours, len(col.agents) - 1)
        rng = random.Random(stable_seed(self.seed, col.cid, "net", n))
        order = list(range(n))
        rng.shuffle(order)
        pos = order.index(a.aid)
        if k >= n - 1:
            return [j for j in range(n) if j != a.aid]
        nb, step = [], 1
        while len(nb) < k:
            for j in (pos - step, pos + step):
                if len(nb) < k:
                    nb.append(order[j % n])
            step += 1
        return nb

    def channel_text(self, col: Colony, a: Forager, tick: int) -> str:
        if col.org.kind == "beeant":
            info = [(pid, lbl) for pid, lbl in self._seen.get((col.cid, a.aid), []) if self.patches[pid].appears <= tick]
            ads = [f"- an advertisement for {self.where(col, self.patches[pid])}: " + lbl.split("(")[-1].rstrip(")")
                   for pid, lbl in info if lbl.startswith("Follow an advertisement")]
            marks = [f"- marks toward {self.where(col, self.patches[pid])}: " + lbl.split("(")[-1].rstrip(")")
                     for pid, lbl in info if lbl.startswith("Follow the marks")]
            bee = ("Advertisements you watched at the nest:\n" + "\n".join(ads) + "\n") if ads else "You watched no advertisements.\n"
            ant = ("Marks you can sense from the nest:\n" + "\n".join(marks) + "\n") if marks else "You sense no marks.\n"
            return bee + ant if self.bee_first(col, a, tick) else ant + bee
        if col.org.kind == "flock" and col.org.shows_reports:
            lines = []
            for j in self.neighbours(col, a):
                o = col.agents[j]
                lines.append(f"- neighbour {j}: " + (f"heading for {self.where(col, self.patches[o.target])}; "
                                                     f"{self.report(col, o, o.target)}" if o.target >= 0
                                                     else f"exploring to the {o.exploring}; nothing to report yet" if o.exploring
                                                     else "at the nest"))
            return "Your neighbours and what each reports about where it is going:\n" + "\n".join(lines) + "\n"
        if col.org.kind in ("bee", "ant"):
            info = [(pid, lbl) for pid, lbl in self._seen.get((col.cid, a.aid), []) if self.patches[pid].appears <= tick]
            if col.org.kind == "bee":
                lines = [f"- an advertisement for {self.where(col, self.patches[pid])}: " + lbl.split("(")[-1].rstrip(")") for pid, lbl in info]
                return ("Advertisements you watched at the nest:\n" + "\n".join(lines) + "\n") if lines else "You watched no advertisements.\n"
            lines = [f"- marks toward {self.where(col, self.patches[pid])}: " + lbl.split("(")[-1].rstrip(")") for pid, lbl in info]
            return ("Marks you can sense from the nest:\n" + "\n".join(lines) + "\n") if lines else "You sense no marks.\n"
        if col.org.kind == "board":
            lines = self.report_lines(col, col.agents)
            return "Reports on the shared board:\n" + ("\n".join(lines) if lines else "none") + "\n"
        if col.org.kind == "broadcast":
            lines = [f"- agent {aid} (tick {t}): {text}" for t, aid, pid, text in col.messages if aid != a.aid and tick - t <= 8][-10:]
            return ("Recent messages:\n" + "\n".join(lines) + "\n") if lines else "No recent messages.\n"
        if col.org.kind == "flock":
            lines = []
            for j in self.neighbours(col, a):
                o = col.agents[j]
                lines.append(f"- neighbour {j}: " + (f"heading for {self.where(col, self.patches[o.target])}" if o.target >= 0
                                                     else f"exploring to the {o.exploring}" if o.exploring else "at the nest")
                             + (f", last load {o.last['yield']:.2f}" if o.last else ""))
            return "Your neighbours:\n" + "\n".join(lines) + "\n"
        return ""

    # ---------------------------------------------------------------- trips
    def start_trip(self, col: Colony, a: Forager, opt: tuple, tick: int):
        kind, target, _ = opt
        if a.delay:
            tick, a.delay = tick + a.delay, 0      # advertising first, then the trip
        rng = random.Random(stable_seed(self.seed, col.cid, a.aid, tick, "trip"))
        trail = self.cfg.variant in ("trail", "shortcut", "block")
        a.exploring, a.reveal = "", -1
        if kind == "rest":
            a.busy_until, a.target, a.pending = tick + 3, -1, (None, [])
            return
        if kind == "explore":
            if trail:
                hidden = [p for p in self.live(tick) if p.appears > 0 and p.pid not in a.memory]
                dur = 14
                if hidden and rng.random() < 0.6:
                    p = hidden[0]
                    col.discovered.add(p.pid)
                    a.busy_until, a.target = tick + dur, -1
                    a.pending = ({"pid": p.pid, "yield": 0.0, "note": f"you found {self.where(col, p)}", "found": True},
                                 [(p.pid, (0.0, tick, None))])
                    return
                a.busy_until, a.target = tick + dur, -1
                a.pending = ({"pid": -1, "yield": 0.0, "note": "you found no other way"}, [])
                return
            cand = [p for p in self.live(tick) if self.sector_of(col, p) == target and p.pid not in a.memory
                    and tick < p.withers]
            a.exploring = COMPASS8[target]
            if not cand or rng.random() > min(cand, key=lambda p: self.dist(col, p, tick)).find:
                a.busy_until, a.target = tick + int(2 * 30 / self.cfg.speed), -1
                a.pending = ({"pid": -1, "yield": 0.0, "note": f"nothing found to the {COMPASS8[target]}"}, [])
                return
            target = min(cand, key=lambda p: self.dist(col, p, tick)).pid
        p = self.patches[target]
        d = self.dist(col, p, tick)
        dur = max(2, int(round(2 * d / self.cfg.speed)) + 1)
        a.target, a.busy_until = target, tick + dur
        if a.exploring:                 # neighbours see only the direction until the explorer is back
            a.target, a.reveal = -1, target
        col.discovered.add(target)
        col.trips.append((tick, target))
        if p.volume <= 0:
            y, note = 0.0, "the flowers there were exhausted"
            col.empty_trips += 1
        else:
            y = p.q * rng.uniform(0.85, 1.15)
            p.volume -= 1
            left = p.volume
            note = ("plenty left" if left > 6 else "getting sparse" if left > 0 else "now exhausted")
        if p.route:
            note = f"the round trip took {dur} ticks" + (" because a fallen branch forced a long detour" if tick >= p.blocked_from else "")
        # what the trip brings is known to the colony only when the forager is back at the nest
        a.pending = ({"pid": target, "yield": y, "note": note, "dur": dur, "text": p.text},
                     [(target, (y, tick, dur) if p.route else (y, tick, note))])

    def come_home(self, col: Colony, tick: int):
        """Foragers whose trip has ended report its outcome and deliver their load."""
        for a in col.agents:
            if a.busy_until <= tick and a.pending is not None:
                a.last, mem = a.pending
                a.pending = None
                if a.reveal >= 0:
                    a.target = a.reveal
                a.exploring, a.reveal = "", -1
                for pid, entry in mem:
                    a.memory[pid] = entry
                if a.last is not None:
                    col.food += a.last.get("yield", 0.0)
                    a.delivered += a.last.get("yield", 0.0)

    # ---------------------------------------------------------------- one tick
    def decide(self, tick: int):
        for ci, col in enumerate(self.colonies):
            eng = self.engines[ci]
            self.come_home(col, tick)
            idle = [a for a in col.agents if a.busy_until <= tick]
            if not idle:
                continue
            if col.org.kind == "hierarchy":
                if tick % self.cfg.coord_every == 0:
                    self.coordinate(col, idle, tick, eng)
                continue
            decs, meta = [], []
            for a in idle:
                opts = self.options(col, a, tick)
                last = ""
                if a.last:
                    pid = a.last.get("pid", -1)
                    if pid >= 0 and not a.last.get("found"):
                        p = self.patches[pid]
                        last = (f"Your last trip: {self.where(col, p)}. "
                                + (f"You saw {p.text}. " if not p.route else "")
                                + f"You brought back {a.last['yield']:.2f} units; {a.last['note']}.\n")
                    else:
                        last = f"Your last trip: {a.last['note']}.\n"
                fields, ask = ["DECISION"], ""
                if col.org.kind in ("bee", "ant") and col.org.graded and a.last and a.last.get("pid", -1) >= 0:
                    fields.insert(0, "SIGNAL")
                    ask = ("SIGNAL: <0-10, how strongly you advertise your last destination at the nest>\n" if col.org.kind == "bee"
                           else "SIGNAL: <0-10, how strongly you mark your last destination>\n")
                elif col.org.kind == "beeant" and col.org.graded and a.last and a.last.get("pid", -1) >= 0:
                    fields = ["SIGNAL", "MARK", "DECISION"]
                    ask = ("SIGNAL: <0-10, how strongly you advertise your last destination at the nest>\n"
                           "MARK: <0-10, how strongly you mark your last destination>\n")
                if self.noentry_asked(col, a):
                    fields.insert(len(fields) - 1, "AVOID")
                    ask += (f"AVOID: <1 to leave a no-entry mark on {self.where(col, self.patches[a.last['pid']])} because "
                            "it was poor or exhausted, which weakens the marks toward it; 0 otherwise>\n")
                if self.stop_asked(col, a):
                    # stop signal: only against a destination this forager has just used and sees advertised by others
                    fields.insert(len(fields) - 1, "STOP")
                    ask += (f"STOP: <1 to give stop signals to the foragers advertising {self.where(col, self.patches[a.last['pid']])}"
                            " because it is poor, exhausted or worse than your own best option; 0 otherwise>\n")
                want_msg = col.org.kind == "broadcast"
                if want_msg:
                    ask += "MESSAGE: <one short sentence for the colony>\n"
                body = (f"Tick {tick} of {self.cfg.ticks}. The colony has collected {col.food:.1f} units so far and has "
                        f"{len(col.agents)} members.\n{last}{self.channel_text(col, a, tick)}Options:\n"
                        + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(opts))
                        + f"\n\n{FORMAT_RULES}\n{ask}DECISION: <option number>")
                sysmsg = self.system(col) + (f" {a.trait}" if a.trait else "")
                if self.cfg.dance_cost > 0 and col.org.bee_channel:
                    sysmsg += (" Advertising takes time at the nest that you could spend collecting: every 10 points of "
                               "advertisement strength cost you about " f"{self.cfg.dance_cost:g} ticks.")
                d = Decision(a.aid + 1000 * col.cid, tick, sysmsg, body, len(opts), tuple(fields),
                             want_message=want_msg, default=len(opts))
                decs.append(d)
                meta.append((a, opts, d))
            eng.run(decs)
            stops, avoids = [], []
            for a, opts, d in meta:
                if "STOP" in d.fields and (d.out.get("stop") or 0) >= 0.5:
                    stops.append((a.last["pid"], a.aid))
                if "AVOID" in d.fields and (d.out.get("avoid") or 0) >= 0.5:
                    avoids.append((a.last["pid"], a.aid))
                self.signal(col, a, d.out, tick)
                self.start_trip(col, a, opts[d.out["decision"] - 1], tick)
            if stops:
                self.apply_stops(col, stops, tick)
            if avoids:
                for pid, aid in avoids:          # each no-entry signal weakens the marks by the no-entry fraction
                    if pid in col.pheromone:
                        col.pheromone[pid] *= (1 - col.org.noentry)
                col.noentry += [(tick, pid, aid) for pid, aid in avoids]

    def noentry_asked(self, col: Colony, a: Forager) -> bool:
        """ant-noentry: asked about the destination of the last trip when the colony can sense marks toward it."""
        if col.org.noentry <= 0 or not a.last or a.last.get("pid", -1) < 0 or a.last.get("found"):
            return False
        return col.pheromone.get(a.last["pid"], 0.0) >= 0.3

    def stop_asked(self, col: Colony, a: Forager) -> bool:
        if col.org.stop <= 0 or not a.last or a.last.get("pid", -1) < 0 or a.last.get("found"):
            return False
        return a.last["pid"] in self._watched.get((col.cid, a.aid), {})

    def apply_stops(self, col: Colony, stops: list, tick: int):
        """Every stop signal against a destination weakens each other forager's live advertisement for it by the stop
        fraction; an advertisement that falls below strength 1 ends."""
        out = []
        for pid, st, aid, until in col.dances:
            n = sum(1 for x, s in stops if x == pid and s != aid)
            st *= (1 - col.org.stop) ** n
            if st >= 1:
                out.append((pid, st, aid, until))
        col.dances = out
        col.stops += [(tick, pid, aid) for pid, aid in stops]

    def signal(self, col: Colony, a: Forager, out: dict, tick: int):
        if not a.last or a.last.get("pid", -1) < 0:
            return
        pid = a.last["pid"]
        if col.org.bee_channel:
            s = out.get("signal")
            if not col.org.graded:
                s = 5.0 if a.last.get("yield", 0) > 0 else 0.0
            s = 0.0 if s is None else s
            s_eff = s          # no attrition in foraging: foragers dance on every return by profitability
            if s_eff >= 1:
                col.dances.append((pid, s_eff, a.aid, tick + 4))
            if s >= 1 and self.cfg.dance_cost > 0:
                a.delay = int(round(self.cfg.dance_cost * s / 10.0))
                a.signals += 1
        if col.org.ant_channel:
            s = out.get("signal" if col.org.kind == "ant" else "mark")
            s = (5.0 if a.last.get("yield", 0) > 0 else 0.0) if (s is None or not col.org.graded) else s
            col.pheromone[pid] = col.pheromone.get(pid, 0.0) + s / 10.0
        elif col.org.kind == "broadcast":
            col.messages.append((tick, a.aid, pid, f"{self.where(col, self.patches[pid])}: " + (out.get("message") or f"brought back {a.last['yield']:.2f}")))

    def coordinate(self, col: Colony, idle: list, tick: int, eng: DecisionEngine):
        """One coordinator call assigns every idle forager from one shared, numbered menu: on trails every known path
        and a search, elsewhere the eight directions and every destination any forager has reported; and resting."""
        trail = self.cfg.variant in ("trail", "shortcut", "block")
        heard = col.agents
        if col.org.bandwidth and col.org.bandwidth < len(col.agents):
            # hierarchy-limited: the reports of a fresh random sample of foragers (any member, idle or not)
            hrng = random.Random(stable_seed(self.seed, col.cid, tick, "coord-heard"))
            heard = sorted(hrng.sample(col.agents, col.org.bandwidth), key=lambda o: o.aid)
        reports = self.report_lines(col, heard)
        known = sorted({pid for o in heard for pid in o.memory if self.patches[pid].appears <= tick})
        rng = random.Random(stable_seed(self.seed, col.cid, tick, "coord-order"))
        if trail:
            known = sorted(set(known) | {p.pid for p in self.live(tick) if p.appears == 0})
            paths = [("go", pid, f"Take {self.where(col, self.patches[pid])}") for pid in known]
            rng.shuffle(paths)                                                  # no position bias
            menu = paths + [("explore", -1, "Search for another way to the food (takes time; may find nothing)")]
        else:
            secs = list(range(8))
            rng.shuffle(secs)
            menu = ([("explore", sec, f"Explore to the {COMPASS8[sec]}") for sec in secs]
                    + [("go", pid, f"Go to {self.where(col, self.patches[pid])}") for pid in known])
        menu.append(("rest", -1, "Rest at the nest for a short while"))
        limit = ""
        if heard is not col.agents:
            ids = [f"agent {o.aid}" for o in heard]
            limit = (f"This time you can read the reports of only {len(heard)} foragers, picked at random: "
                     + (ids[0] if len(ids) == 1 else ", ".join(ids[:-1]) + " and " + ids[-1]) + ".\n")
        body = (f"Tick {tick} of {self.cfg.ticks}. You coordinate {len(col.agents)} foragers; collected so far "
                f"{col.food:.1f}.\n{limit}Reports:\n" + ("\n".join(reports) if reports else "none") + "\n\n"
                + f"Idle agents: {', '.join(str(a.aid) for a in idle)}.\n"
                + "Options for every idle agent (the same numbers for all agents):\n"
                + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(menu))
                + "\n\nAssign every idle agent one option.\n" + FORMAT_RULES.replace("each on its own line", "one per agent")
                + "\n" + "\n".join(f"AGENT {a.aid}: <option number>" for a in idle))
        d = Decision(-1 - 1000 * col.cid, tick, self.coord_system(col), body, len(menu), (), default=1)
        keep = eng.max_output_tokens
        eng.max_output_tokens = max(keep, coord_budget(col.org, len(col.agents)))
        eng.run([d])
        eng.max_output_tokens = keep
        if eng.policy is not None:
            got = {a.aid: d.out[f"agent{a.aid}"] for a in idle if d.out.get(f"agent{a.aid}") is not None}
        else:
            got = parse_orders(d.raw, "AGENT", [a.aid for a in idle])
        miss = sum(1 for a in idle if not 1 <= got.get(a.aid, 0) <= len(menu))
        self.missing_orders[col.cid] += miss
        eng.order_failures += miss
        for a in idle:
            k = got.get(a.aid, len(menu))
            self.start_trip(col, a, menu[k - 1] if 1 <= k <= len(menu) else menu[-1], tick)

    def report_lines(self, col: Colony, heard: list) -> list:
        """The coordinator's information: the 30 most recent trip reports of the foragers heard. The board design
        shows the same block to every forager."""
        reports = []
        for a in heard:
            for pid, (y, t, note) in a.memory.items():
                p = self.patches[pid]
                if p.route:        # trails: what matters is the trip time, or that a path was found but not yet walked
                    txt = (f"agent {a.aid} at tick {t}: found {self.where(col, p)} while searching, not yet walked"
                           if note is None else f"agent {a.aid} at tick {t}: {self.where(col, p)}, round trip took {note} ticks")
                else:
                    txt = f"agent {a.aid} at tick {t}: {self.where(col, p)} -> {y:.2f}" + (f" ({note})" if note else "")
                reports.append((t, txt))
        return [r for _, r in sorted(reports, key=lambda x: x[0])[-30:]]      # the 30 most recent reports

    def run(self) -> dict:
        for tick in range(self.cfg.ticks):
            for p in self.patches:
                if tick >= p.withers:        # flux: the patch has stopped flowering
                    p.volume = 0.0
            for col in self.colonies:
                if col.org.ant_channel:
                    for pid in list(col.pheromone):
                        col.pheromone[pid] *= (1 - col.org.evaporation) ** 0.25
                col.dances = [d for d in col.dances if d[3] >= tick]
                col.messages = [m for m in col.messages if tick - m[0] <= 8]
                target = min(col.n_max, len([1]) * 0 + self.cfg.n0 + int(col.food // self.cfg.grow_every)) if self.cfg.variant in ("growth", "compete") else len(col.agents)
                while len(col.agents) < target:
                    col.agents.append(Forager(len(col.agents), col.cid, busy_until=tick))
            self.decide(tick)
            for col in self.colonies:
                col.curve.append(round(col.food, 3))
        c0 = self.colonies[0]
        out = {"score": c0.food, "food": c0.food, "curve": c0.curve, "size": len(c0.agents), "missing_orders": self.missing_orders[0],
               "explored": len(c0.discovered) / max(1, len([p for p in self.patches if p.appears < self.cfg.ticks])),
               "auc": sum(c0.curve) / (len(c0.curve) * max(c0.food, 1e-9))}
        if self.cfg.variant in ("trail", "shortcut", "block"):
            out["route_use"] = self.route_use()
            out["routes"] = {p.pid: {"name": p.route, "length": p.distance, "appears": p.appears,
                                     "blocked_from": p.blocked_from if p.blocked_from < 10 ** 9 else None} for p in self.patches}
        out["trips"] = c0.trips
        if c0.org.stop > 0:
            out["stop_signals"] = [list(x) for x in c0.stops]
        if c0.org.noentry > 0:
            out["noentry_signals"] = [list(x) for x in c0.noentry]
        if self.cfg.variant == "flux":
            out["empty_trips"] = c0.empty_trips
            out["n_trips"] = len(c0.trips)
        if self.cfg.variant == "compete":
            c1 = self.colonies[1]
            out["rival_food"] = c1.food
            out["share"] = c0.food / max(1e-9, c0.food + c1.food)
            out["rival_size"] = len(c1.agents)
            out["rival_missing_orders"] = self.missing_orders[1]
        return out

    def route_use(self) -> dict:
        use = {}
        for col in self.colonies:
            for a in col.agents:
                for pid in a.memory:
                    use[pid] = use.get(pid, 0) + 1
        return {self.patches[k].route: v for k, v in use.items()}
