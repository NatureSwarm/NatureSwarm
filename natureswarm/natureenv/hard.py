"""[In the paper: the eight harder held-out missions of NatureEnv, Supplementary Note 17; hierarchy is the coordinator,
roost-v3 NatureSwarm with network-wide sharing. Names: docs/name_mapping.md]

A harder, held-out tier of NatureEnv missions (two per family), kept apart from the 24 standard missions.

The standard and the targeted missions are not changed by this module: every hard mission is a subclass of a standard
mission class that replaces the world it is played in, or adds an obstacle to it, and leaves every organization's
channel, prompt format and decision loop as they are. Obstacles reach an agent only as text about what it meets
itself (a ridge ahead, a pass in sight, a hunter on the flowers, a detour on a path).

  nest      nest-k12-rival       12 cavities, two equally good best ones in opposite directions and the decoy; waiting
                                 costs the colony members every round, and a swarm that has not agreed by the last
                                 round splits (its score counts only the share of scouts behind the chosen cavity)
            nest-k12-glimpse     12 cavities, one attribute seen per inspection (two in the standard missions) and six
                                 rounds (eight): little evidence per visit under a short deadline
  forage    trail-maze           eight routes through a branching path network; the two shortest share their first
                                 stretch, which a fallen branch blocks at one third of the episode, and a new gap
                                 opens at two thirds (three routes, one change in the standard missions)
            forage-risk          the two rich, conspicuous patches carry a hunter: a trip there fails with a fixed
                                 probability and costs time; the safe patches of middle quality are easy to miss;
                                 what a forager learns spreads only through its channel
  compete   compete-flux-vs-hierarchy, compete-flux-vs-broadcast
                                 two colonies on the fast-changing landscape of forage-flux (short-lived, small
                                 patches), against a colony run by a coordinator or by broadcast
  migrate   migrate-f30-barrier  migrate-f30-hawks with a ridge too high to cross across the last third of the route:
                                 a near pass that a hawk watches and a far pass that is safe; birds perceive the ridge
                                 and its passes only when close
            migrate-f30-crosswind  a steady crosswind carries every bird sideways, toward one of the two hawk zones

Design, sources and the pre-registered plan: registrations/prereg_natureenv_hard.md. Rule-based agents:
`hard_policy` (the classic policy of each organization plus the rules for a ridge). Author: Kunlun Zhu.
"""
from __future__ import annotations

import dataclasses
import math
import random
import re
from dataclasses import dataclass

from .common import COMPASS16, angle_diff, bearing, compass16, dist, stable_seed, unit
from .forage import FLOWERS, FLUX_TEXT, ForageConfig, ForageMission, Patch, make_patches
from .migrate import MigrateConfig, MigrateMission
from .nest import DRAUGHT, DRYNESS, ENTRANCES, HEIGHTS, POSITIONS, VOLUMES, NestConfig, NestMission, Site, quality


# ============================================================================= nest-site selection
@dataclass
class HardNestConfig(NestConfig):
    rival: bool = False          # two equally good best cavities in opposite directions
    base: str = ""               # the standard or targeted mission this one is derived from


DECOY = {"volume": 40, "entrance": 15, "position": "bottom", "height": 8, "dryness": "wet", "draught": "draughty"}
GAP = 0.08                       # every other cavity is at least this much poorer than the best (as in the standard set)
EQUAL_SWAPS = {"volume": [40, 60], "entrance": [12, 15, 25], "height": [5, 8]}     # values that score the same


def _attrs(rng) -> dict:
    return {"volume": rng.choice(VOLUMES), "entrance": rng.choice(ENTRANCES), "position": rng.choice(POSITIONS),
            "height": rng.choice(HEIGHTS), "dryness": rng.choice(DRYNESS), "draught": rng.choice(DRAUGHT)}


def make_sites_hard(cfg: HardNestConfig, seed: int) -> list:
    """cfg.k_sites cavities spread over the eight directions (cavities in one direction differ in distance by at least
    3 units); the last one is the decoy. With cfg.rival the best cavity has a twin of equal quality in the opposite
    direction that differs from it in what a scout sees (volume, entrance or height)."""
    k = cfg.k_sites
    rng = random.Random(stable_seed("nest-sites-hard", cfg.site_key or cfg.name, k, seed))
    for _ in range(4000):
        order = rng.sample(range(8), 8)
        sectors = []
        for i, sec in enumerate(order):
            sectors += [sec] * (k // 8 + (1 if i < k % 8 else 0))
        rng.shuffle(sectors)
        used, sites = {}, []
        for i, sec in enumerate(sectors):
            for _ in range(200):
                d = rng.uniform(12, 40)
                if all(abs(d - x) >= 3 for x in used.get(sec, [])):
                    break
            else:
                break
            used.setdefault(sec, []).append(d)
            a = _attrs(rng)
            sites.append(Site(i, sec, d, a, quality(a)))
        if len(sites) < k:
            continue
        dec = sites[k - 1]
        dec.attrs, dec.q = dict(DECOY), quality(DECOY)
        rest = sites[:k - 1]
        best = max(rest, key=lambda s: (s.q, -s.sid))
        if best.q < max(0.7, dec.q + GAP):
            continue
        twin = None
        if cfg.rival:
            opp = [s for s in rest if (s.sector - best.sector) % 8 == 4]
            if not opp:
                continue
            twin = opp[0]
            for _ in range(200):
                a = dict(best.attrs)
                for name, vals in EQUAL_SWAPS.items():
                    if a[name] in vals:
                        a[name] = rng.choice(vals)
                if a != best.attrs and abs(quality(a) - best.q) < 1e-9:
                    break
            else:
                continue
            twin.attrs, twin.q = a, quality(a)
        ok = True
        for s in rest:
            if s is best or s is twin:
                continue
            for _ in range(500):
                if s.q <= best.q - GAP:
                    break
                s.attrs = _attrs(rng)
                s.q = quality(s.attrs)
            else:
                ok = False
        nearest = min(s.distance for s in sites)
        if not ok or best.distance == nearest or (twin is not None and twin.distance == nearest):
            continue
        return sites
    raise RuntimeError("could not generate cavities")


class _HardNest:
    """Nest-site selection with more cavities than directions (mixin for NestMission and RoostNest)."""

    def __init__(self, cfg, *a, **kw):
        super().__init__(dataclasses.replace(cfg, k_sites=7), *a, **kw)      # standard set-up; the cavities are replaced
        self.cfg = cfg
        self.sites = make_sites_hard(cfg, self.seed)

    def visit_decisions(self, rnd, moves):
        live = {x.sid for x in self.live_sites(rnd)}
        out = []
        for s, (kind, target, label) in moves:
            if kind == "explore":          # one of the direction's cavities, with the standard chance of finding it
                cand = [x for x in self.sites if x.sector == target and x.sid in live]
                rng = random.Random(stable_seed(self.seed, s.aid, rnd, "find"))
                if not cand or rng.random() > self.cfg.find_prob:
                    out.append((s, ("stay", -1, label)))
                else:
                    out.append((s, ("found", cand[rng.randrange(len(cand))].sid, label)))
            else:
                out.append((s, (kind, target, label)))
        return super().visit_decisions(rnd, out)

    def run(self):
        res = super().run()
        best = max(s.q for s in self.sites if s.available)
        chosen = res.get("chosen")
        if chosen is not None:             # either of two equally good cavities counts as the best one
            res["best_chosen"] = float(self.sites[chosen].available and self.sites[chosen].q >= best - 1e-9)
        res["split"] = len({s.pref for s in self.scouts if s.pref >= 0 and self.sites[s.pref].q >= best - 1e-9})
        if self.cfg.rival and res.get("how") == "plurality":
            # a swarm that has not agreed by the last round splits: only the scouts that prefer the chosen cavity
            # (and the bees they lead) move into it, so the score counts their share of the colony
            res["unsplit_score"] = res["score"]
            res["score"] = res["score"] * res["support"]
        return res


class HardNest(_HardNest, NestMission):
    pass


# ============================================================================= foraging, trails and competition
@dataclass
class HardForageConfig(ForageConfig):
    hard: str = ""               # maze | risk | flux
    risk: float = 0.0            # risk: probability that a trip to a rich patch meets the hunter
    risk_delay: int = 16         # risk: ticks lost when it does
    base: str = ""               # the standard or targeted mission this one is derived from


MAZE_FIRST = ["along the dry creek bed", "over the fallen log", "under the bramble hedge"]
MAZE_SECOND = [["then across the stepping stones", "then through the reeds", "then past the anthill"],
               ["then over the mossy bank", "then between the oak roots", "then down the gully"],
               ["then through the nettles", "then along the stone wall"]]
MAZE_SHORT = [18.0, 22.0, 36.0]                  # the branch that will be blocked holds the two shortest routes
MAZE_OTHER = [34.0, 42.0, 50.0, 58.0, 66.0, 74.0]
MAZE_GAP = 12.0                                  # the gap that opens late is shorter than every other route
RISK_NOTE = "a crab spider was hunting on the flowers and you fled without a load"
RISK_FIND = {"high": 0.95, "mid": 0.25, "low": 0.6}     # chance that exploring its direction finds a patch


def maze_routes(cfg: HardForageConfig, seed: int) -> tuple:
    """Eight routes to one food source, named by their two stretches. Returns (patches, blocked first stretch)."""
    rng = random.Random(stable_seed("forage-maze", cfg.world_key or cfg.name, seed))
    firsts = list(range(3))
    rng.shuffle(firsts)
    blocked = firsts[0]                           # the first stretch that the branch will block
    other = MAZE_OTHER[:]
    rng.shuffle(other)
    routes = []
    for f in range(3):
        seconds = MAZE_SECOND[f][:]
        rng.shuffle(seconds)
        if f == blocked:
            lens = MAZE_SHORT[:len(seconds)]
        else:
            lens = [other.pop() for _ in seconds]
        for nm, ln in zip(seconds, lens):
            routes.append((f, f"path {MAZE_FIRST[f]} {nm}", ln))
    rng.shuffle(routes)                           # the order of the routes says nothing about their length
    out = []
    for i, (f, name, ln) in enumerate(routes):
        p = Patch(i, i, ln, 1.0, float("inf"), route=name, text="a large, inexhaustible food source")
        if f == blocked:
            p.blocked_from = cfg.block_at or cfg.ticks // 3
        out.append(p)
    out.append(Patch(len(out), len(out), MAZE_GAP, 1.0, float("inf"), appears=2 * cfg.ticks // 3,
                     route="new gap through the stone wall", text="a large, inexhaustible food source"))
    return out, MAZE_FIRST[blocked]


def risk_patches(cfg: HardForageConfig, seed: int) -> tuple:
    """Eight patches: two rich ones that a hunter watches (one near, one far; rich flowers are conspicuous, so an
    explorer nearly always finds them), four safe ones of middle quality (two good, two fair) that are easy to miss,
    and two poor ones. Returns (patches, {patch id: probability that a trip there fails})."""
    rng = random.Random(stable_seed("forage-risk", cfg.world_key or cfg.name, seed))
    sectors = rng.sample(range(8), 8)
    spec = [(0.9, rng.uniform(12, 16)), (0.9, rng.uniform(28, 34)), (0.65, rng.uniform(18, 24)),
            (0.65, rng.uniform(22, 30)), (0.45, rng.uniform(10, 20)), (0.45, rng.uniform(16, 30)),
            (0.25, rng.uniform(10, 16)), (0.25, rng.uniform(14, 30))]
    order = list(range(8))
    rng.shuffle(order)
    out, risky = [], {}
    for pid, j in enumerate(order):
        q, d = spec[j]
        band = "high" if q >= 0.8 else "mid" if q >= 0.4 else "low"
        out.append(Patch(pid, sectors[pid], d, q, float(rng.randint(12, 20)), text=rng.choice(FLOWERS[band]),
                         find=RISK_FIND[band]))
        if q >= 0.8:
            risky[pid] = cfg.risk
    return out, risky


class _HardForage:
    """Foraging in a replaced landscape (mixin for ForageMission and RoostForage)."""

    def __init__(self, cfg, *a, **kw):
        super().__init__(cfg, *a, **kw)
        self.risky, self.blocked_stretch = {}, ""
        self.attacks = [0] * len(self.colonies)
        self.risky_trips = [0] * len(self.colonies)
        if cfg.hard == "maze":
            self.patches, self.blocked_stretch = maze_routes(cfg, self.seed)
        elif cfg.hard == "risk":
            self.patches, self.risky = risk_patches(cfg, self.seed)
        elif cfg.hard == "flux":
            self.patches = make_patches(ForageConfig(cfg.name, "flux", ticks=cfg.ticks, world_key=cfg.world_key), self.seed)

    def system(self, col):
        s = super().system(col)
        return s + FLUX_TEXT if self.cfg.hard == "flux" else s

    def coord_system(self, col):
        s = super().coord_system(col)
        return s + FLUX_TEXT if self.cfg.hard == "flux" else s

    def start_trip(self, col, a, opt, tick):
        super().start_trip(col, a, opt, tick)
        last = a.pending[0] if a.pending else None
        if not last or last.get("pid", -1) < 0 or last.get("found"):
            return
        pid = last["pid"]
        if self.cfg.hard == "maze" and "a fallen branch forced a long detour" in last["note"]:
            # the note names the stretch, so a forager can tell which other routes the branch also blocks
            last["note"] = last["note"].replace("a fallen branch forced a long detour",
                                                f"a fallen branch lay across the stretch {self.blocked_stretch} and forced "
                                                "a long detour")
        if self.cfg.hard == "risk" and pid in self.risky and last["yield"] > 0:
            self.risky_trips[col.cid] += 1
            if random.Random(stable_seed(self.seed, col.cid, a.aid, a.busy_until, "risk")).random() < self.risky[pid]:
                self.attacks[col.cid] += 1
                self.patches[pid].volume += 1          # nothing was collected
                start = a.pending[1][0][1][1]
                a.busy_until += self.cfg.risk_delay
                a.pending = (dict(last, **{"yield": 0.0, "note": RISK_NOTE}), [(pid, (0.0, start, RISK_NOTE))])

    def run(self):
        res = super().run()
        if self.cfg.hard == "risk":
            res["risky_trips"], res["attacks"] = self.risky_trips[0], self.attacks[0]
            res["risky_patches"] = sorted(self.risky)
        if self.cfg.hard == "maze":
            res["blocked_stretch"] = self.blocked_stretch
            c0 = self.colonies[0]
            late = [pid for t, pid in c0.trips if t >= (self.cfg.block_at or self.cfg.ticks // 3)]
            res["blocked_share_after"] = (sum(1 for pid in late if self.patches[pid].blocked_from < 10 ** 9) / len(late)
                                          if late else None)
        return res


class HardForage(_HardForage, ForageMission):
    pass


# ============================================================================= migration
@dataclass
class HardMigrateConfig(MigrateConfig):
    barrier: float = 0.0         # fraction of the route at which a ridge crosses it (0 = no ridge)
    barrier_half: float = 46.0   # half-length of the ridge
    barrier_tilt: float = 25.0   # the ridge is turned by up to this many degrees from square to the route
    near_pass: float = 10.0      # distance of the near pass from the route along the ridge (hawks watch it)
    far_pass: float = 30.0       # distance of the far pass, on the other side of the route (safe)
    pass_half: float = 5.0       # half-width of a pass
    hawk_radius: float = 12.0    # radius of the hawk zone around the near pass
    ridge_sight: float = 20.0    # a bird perceives the ridge from this distance
    pass_sight: float = 30.0     # ... and a pass through it from this distance
    wind: float = 0.0            # crosswind: distance per tick every bird is carried sideways (0 = none)
    base: str = ""               # the standard mission this one is derived from


PASS_NAMES = ("lone pine", "waterfall")       # near pass, far pass


class _HardMigrate:
    """Migration past a ridge or in a crosswind (mixin for MigrateMission and RoostMigrate)."""

    def __init__(self, cfg, *a, **kw):
        super().__init__(cfg, *a, **kw)
        rng = random.Random(stable_seed("migrate-hard", cfg.world_key or cfg.name, self.seed))
        side = rng.choice((-1.0, 1.0))                      # on which side of the route the near pass (the wind) lies
        tilt = rng.uniform(-cfg.barrier_tilt, cfg.barrier_tilt)
        self._stopped = set()                               # birds the ridge stopped since their last decision
        self.crossings = {}                                 # bird -> pass it went through ("around" = round an end)
        self.passes = []
        self.wind_to = (self.goal_bearing + 90.0 * side) % 360
        if cfg.barrier:
            gx, gy = unit(self.goal_bearing)
            self.centre = (gx * cfg.goal_distance * cfg.barrier, gy * cfg.goal_distance * cfg.barrier)
            self.normal_deg = (self.goal_bearing + tilt) % 360              # across the ridge, toward the far side
            self.along_deg = (self.normal_deg + 90.0) % 360                 # along the ridge
            for name, off, hawk in ((PASS_NAMES[0], side * cfg.near_pass, True), (PASS_NAMES[1], -side * cfg.far_pass, False)):
                ax, ay = unit(self.along_deg)
                pos = (self.centre[0] + ax * off, self.centre[1] + ay * off)
                self.passes.append({"name": name, "offset": off, "pos": pos, "hawk": hawk})
                if hawk:
                    self.predators.append((pos, cfg.hawk_radius))

    # ---------------------------------------------------------------- geometry of the ridge
    def ridge_xy(self, p: tuple) -> tuple:
        """(distance across the ridge, negative before it; distance along it from its middle)."""
        nx, ny = unit(self.normal_deg)
        ax, ay = unit(self.along_deg)
        dx, dy = p[0] - self.centre[0], p[1] - self.centre[1]
        return dx * nx + dy * ny, dx * ax + dy * ay

    def crossing(self, p0: tuple, p1: tuple):
        """None when the step does not meet the ridge; else the name of the pass it goes through, 'around' when it
        passes an end of the ridge, or 'blocked'."""
        n0, a0 = self.ridge_xy(p0)
        n1, a1 = self.ridge_xy(p1)
        if (n0 < 0) == (n1 < 0) or n0 == n1:
            return None
        t = -n0 / (n1 - n0)
        at = a0 + t * (a1 - a0)
        if abs(at) > self.cfg.barrier_half:
            return "around"
        for ps in self.passes:
            if abs(at - ps["offset"]) <= self.cfg.pass_half:
                return ps["name"]
        return "blocked"

    # ---------------------------------------------------------------- what a bird perceives itself
    def obstacle_text(self, b) -> str:
        out = []
        if self.cfg.wind:
            out.append(f"A steady wind from the {compass16(self.wind_to + 180)} carries you sideways toward the "
                       f"{compass16(self.wind_to)} as you fly.")
        if self.cfg.barrier:
            n, at = self.ridge_xy(b.pos)
            if n < 0 and -n <= self.cfg.ridge_sight and abs(at) <= self.cfg.barrier_half + self.cfg.ridge_sight:
                if b.aid in self._stopped:
                    out.append("The ridge stopped you on the last stretch.")
                out.append("A ridge too high to fly over lies across your way, running from the "
                           f"{compass16(self.along_deg + 180)} to the {compass16(self.along_deg)}.")
                seen = 0
                for ps in self.passes:
                    d = dist(b.pos, ps["pos"])
                    if d <= 3.0:
                        out.append(f"You are in the pass by the {ps['name']}.")
                        seen += 1
                    elif d <= self.cfg.pass_sight:
                        out.append(f"You can see a pass through it by the {ps['name']} to your "
                                   f"{compass16(bearing(ps['pos'][0] - b.pos[0], ps['pos'][1] - b.pos[1]))}, about "
                                   f"{d:.0f} units away.")
                        seen += 1
                if not seen:
                    out.append("You can see no pass from here.")
        return " ".join(out)

    def danger(self, b) -> str:
        text = " ".join(x for x in (super().danger(b).strip(), self.obstacle_text(b)) if x)
        return text + "\n" if text else ""

    def decide(self, epoch, tick):
        super().decide(epoch, tick)
        self._stopped = set()

    # ---------------------------------------------------------------- movement
    def move(self, tick):
        cfg = self.cfg
        rng = random.Random(stable_seed(self.seed, tick, "hawk"))
        wx, wy = unit(self.wind_to)
        for b in self.active():
            dx, dy = wx * cfg.wind, wy * cfg.wind             # the wind carries flying and circling birds alike
            if b.heading >= 0:
                ux, uy = unit(b.heading)
                dx, dy = dx + ux * cfg.speed, dy + uy * cfg.speed
            new = (b.pos[0] + dx, b.pos[1] + dy)
            if cfg.barrier and (dx or dy):
                how = self.crossing(b.pos, new)
                if how == "blocked":
                    self._stopped.add(b.aid)
                    new = b.pos
                elif how is not None:
                    self.crossings[b.aid] = how
            b.pos = new
            if dist(b.pos, self.goal) <= cfg.goal_radius:
                b.arrived = tick
        for b in self.active():
            for c, r in self.predators:
                if dist(b.pos, c) <= r:
                    company = sum(1 for o in self.birds if o is not b and o.alive and dist(o.pos, b.pos) <= 8)
                    if company < 2 and rng.random() < cfg.kill_prob:
                        b.alive = False
                    break

    def run(self):
        res = super().run()
        if self.cfg.barrier:
            res["crossings"] = {str(k): v for k, v in sorted(self.crossings.items())}
            res["passes"] = [{"name": p["name"], "offset": round(p["offset"], 1), "hawk": p["hawk"],
                              "pos": [round(p["pos"][0], 1), round(p["pos"][1], 1)]} for p in self.passes]
            res["ridge"] = {"centre": [round(self.centre[0], 1), round(self.centre[1], 1)],
                            "along": round(self.along_deg, 1), "half": self.cfg.barrier_half}
            crossed = sum(1 for b in self.birds if self.ridge_xy(b.pos)[0] >= 0 or b.arrived >= 0)
            res["crossed"] = crossed / len(self.birds)
        if self.cfg.wind:
            res["wind_to"] = round(self.wind_to, 1)
        return res


class HardMigrate(_HardMigrate, MigrateMission):
    pass


# ============================================================================= the missions
HARD = {
    "nest-k12-rival": ("nest", HardNestConfig("nest-k12-rival", k_sites=12, drift="static", rival=True, exposure=0.05,
                                              consensus=0.7, base="nest-k7-exposure")),
    "nest-k12-glimpse": ("nest", HardNestConfig("nest-k12-glimpse", k_sites=12, drift="static", attrs_per_visit=1,
                                                rounds=6, base="nest-k7-static")),
    "trail-maze": ("forage", HardForageConfig("trail-maze", "block", ticks=96, hard="maze", base="trail-block")),
    "forage-risk": ("forage", HardForageConfig("forage-risk", "patchy", hard="risk", risk=0.4, base="forage-patchy")),
    "compete-flux-vs-hierarchy": ("compete", HardForageConfig("compete-flux-vs-hierarchy", "compete", n0=6, n_max=6,
                                                              grow_every=1e9, opponent="hierarchy", hard="flux",
                                                              world_key="compete-flux", base="compete-patchy-vs-hierarchy")),
    "compete-flux-vs-broadcast": ("compete", HardForageConfig("compete-flux-vs-broadcast", "compete", n0=6, n_max=6,
                                                              grow_every=1e9, opponent="broadcast", hard="flux",
                                                              world_key="compete-flux", base="compete-patchy-vs-broadcast")),
    "migrate-f30-barrier": ("migrate", HardMigrateConfig("migrate-f30-barrier", informed=0.3, predators=True,
                                                         barrier=0.7, world_key="migrate-f30-hawks",
                                                         base="migrate-f30-hawks")),
    "migrate-f30-crosswind": ("migrate", HardMigrateConfig("migrate-f30-crosswind", informed=0.3, predators=True,
                                                           wind=1.5, world_key="migrate-f30-hawks",
                                                           base="migrate-f30-hawks")),
}
HARD_BASE = {name: cfg.base for name, (_, cfg) in HARD.items()}
HARD_FAMILIES = ["nest", "forage", "compete", "migrate"]


def make_hard(mission: str, org, engine, seed: int, opp_engine=None, n_agents: int = 0):
    """A hard mission under an organization (an Org of natureenv.common) or under a roost version given by name."""
    fam, cfg = HARD[mission]
    if n_agents:
        if fam in ("nest", "migrate"):
            cfg = dataclasses.replace(cfg, n_agents=n_agents)
        else:
            cfg = dataclasses.replace(cfg, n0=n_agents, n_max=max(n_agents, cfg.n_max if cfg.n_max > cfg.n0 else n_agents))
    if isinstance(org, str):
        from . import roost                      # the roost classes are needed only for the roost designs
        from .common import ORGS
        if org not in roost.VERSIONS:
            org = ORGS[org]
        else:
            spec, rorg = roost.VERSIONS[org], roost.ORGS[org]
            if fam == "nest":
                return type("HardRoostNest", (_HardNest, roost.RoostNest), {})(cfg, rorg, engine, seed, spec)
            if fam == "migrate":
                return type("HardRoostMigrate", (_HardMigrate, roost.RoostMigrate), {})(cfg, rorg, engine, seed, spec)
            return type("HardRoostForage", (_HardForage, roost.RoostForage), {})(cfg, rorg, engine, seed,
                                                                                 opp_engine=opp_engine, spec=spec)
    if fam == "nest":
        return HardNest(cfg, org, engine, seed)
    if fam == "migrate":
        return HardMigrate(cfg, org, engine, seed)
    return HardForage(cfg, org, engine, seed, opp_engine=opp_engine)


# ============================================================================= rule-based agents
_RIDGE = re.compile(r"A ridge too high to fly over lies across your way, running from the ([a-z-]+) to the ([a-z-]+)\.")
_PASS = re.compile(r"You can see a pass through it by the ([a-z ]+) to your ([a-z-]+), about (\d+) units away\.")
_IN_PASS = re.compile(r"You are in the pass by the ([a-z ]+)\.")


def _deg(name: str) -> float:
    return COMPASS16.index(name) * 22.5


def _option(deg: float) -> int:
    return int(round((deg % 360) / 22.5)) % 16 + 1


def _across(text: str, toward) -> float:
    """The direction square to the ridge that is nearer to the heading `toward` (either one if there is none)."""
    m = _RIDGE.search(text)
    along = _deg(m.group(2))
    cands = [(along + 90) % 360, (along - 90) % 360]
    return cands[0] if toward is None else min(cands, key=lambda c: angle_diff(c, toward))


def _ridge_bird(d, out: dict) -> dict:
    """A bird at a ridge: through a pass it stands in; else toward the pass in sight that lies nearest to the heading
    it would have flown (the classic rule's heading); with no pass in sight, along the ridge on that side."""
    p = d.prompt
    k = int(out["decision"])
    own = None if k == 17 else (k - 1) * 22.5
    if _IN_PASS.search(p):
        out["decision"], out["rule"] = _option(_across(p, own)), "through-pass"
        return out
    seen = [(name, _deg(c), float(n)) for name, c, n in _PASS.findall(p)]
    if seen:
        name, deg, _ = min(seen, key=lambda s: (angle_diff(s[1], own) if own is not None else 0.0, s[2]))
        out["decision"], out["rule"] = _option(deg), f"to-pass({name})"
        return out
    m = _RIDGE.search(p)
    ends = [_deg(m.group(1)), _deg(m.group(2))]
    out["decision"] = _option(ends[1] if own is None else min(ends, key=lambda c: (angle_diff(c, own), c)))
    out["rule"] = "along-ridge"
    return out


def _ridge_leader(d, out: dict) -> dict:
    """The leader of a flock at a ridge: through the pass once at least half of the birds that report the ridge stand
    in one; else toward the pass most birds can see (the nearer one on a tie), by the mean of the reported bearings."""
    lines = [ln for ln in d.prompt.split("\n") if ln.startswith("- bird ") and _RIDGE.search(ln)]
    if not lines:
        return out
    k = int(out["decision"])
    own = None if k == 17 else (k - 1) * 22.5
    inside = [ln for ln in lines if _IN_PASS.search(ln)]
    if 2 * len(inside) >= len(lines):
        h = _across(inside[0], own)
        rule = "through-pass"
    else:
        seen = {}
        for ln in lines:
            for name, c, n in _PASS.findall(ln):
                seen.setdefault(name, []).append((_deg(c), float(n)))
        if not seen:
            return out
        name = max(sorted(seen), key=lambda nm: (len(seen[nm]), -sum(n for _, n in seen[nm]) / len(seen[nm])))
        x = sum(math.sin(math.radians(h)) for h, _ in seen[name])
        y = sum(math.cos(math.radians(h)) for h, _ in seen[name])
        h = seen[name][0][0] if math.hypot(x, y) < 1e-9 else (math.degrees(math.atan2(x, y)) + 360.0) % 360.0
        rule = f"to-pass({name})"
    out["decision"], out["rule"] = _option(h), rule
    for key in list(out):
        if re.fullmatch(r"bird\d+", key):
            out[key] = out["decision"]
    return out


def hard_policy(d, rng) -> dict:
    """Rule-based agents for the hard missions: the classic policy of the organization (natureenv/classic.py), which
    reads every hard mission's prompts as they are, plus the rules above for a bird or a leader that meets a ridge.
    On the standard and targeted missions it is the classic policy."""
    from .classic import classic_policy
    out = classic_policy(d, rng)
    if not out.get("parsed", True) or "A ridge too high to fly over" not in d.prompt:
        return out
    if "You lead the flock" in d.prompt:
        return _ridge_leader(d, out)
    if "migrating birds" in d.system:
        return _ridge_bird(d, out)
    return out
