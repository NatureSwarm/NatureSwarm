"""[In the paper: district worlds for growing teams (8 to 128 drones); hierarchy is the coordinator. Names: docs/name_mapping.md]

Span-of-control worlds for RescueEnv (pre-registered in registrations/prereg_span.md).

The team and the disaster area grow together. A world with N drones has D = N / 8 districts. Each district is a copy of
the standard 35 x 35 world (its own rubble, fire timeline, victim sites and trapped victims, drawn from the standard
generators of rescueenv/world.py with a district-specific world name) with its own base station in its middle, and 8
drones start at each base. Drone density, victim density, fire per district and the time scale (speed, battery, 60
ticks) are those of the standard mission at every N; only the size of the team and of the area grow. District 0 is the
standard world itself, so with D = 1 the world is the standard mission.

Why districts and not one larger map with one base: with a 30-tick battery and 3 cells per tick a drone reaches about 42
cells from its base and back, so a single base could not serve a map of 99 or 139 cells. Scaling the battery and the
episode length with the side instead would multiply the decisions per drone (the cost) and change the timing of the
fire and of late victims. Neighbouring bases are 35 cells apart; a drone recharges at any base. Fires of different
districts are drawn independently (firebreaks between districts), so fire density is that of the standard world.

Layout (districts, columns x rows): 1 = 1 x 1, 2 = 2 x 1, 4 = 2 x 2, 8 = 4 x 2, 16 = 4 x 4. District names: a letter for
the column (A in the west) and a number for the row (1 in the south); with D = 1 every text is the standard text.

Communication (factor `base_reach`): the base station network reaches every drone, so the coordinator hears every
drone and can order every drone. This isolates the coordinator's span of control from radio reach (the realistic-
constraint study covered radio limits). Drone-to-drone range (flock neighbours) is unchanged.

What each design reads when D > 1 (bounded or growing with N):
  solitary    its own observations; search options are the 16 areas of the district it is in
  bee         advertisements at the base where it is (each base has its own dance floor)
  threshold2  stimuli and the two most-waiting reported sites of the district it is in, posted by that district's base
  roost       the records of every drone it is connected to (with the base network: every drone), as defined
  coordinator every drone, every reported site, the coverage of every area; one order per idle drone; its menu has the
              16 D areas and every reported site
  hierarchy2  one group coordinator per district (the 8 drones based there; its district's areas and reported sites,
              and the top coordinator's priority site), and a top coordinator that reads the D recommendations and
              gives every group one site to prioritize
  router      router-v2 (coordinator by default, roost from 64 idle drones in one call; unchanged)

Implementation. The standard classes (rescueenv/mission.py, roost.py, fixes.py, realtime.py, router.py) read the map
geometry from module-level names (AREAS, AREA_MASK, area_of, place, on_base, ...). classes(D) clones each class with
its methods bound to a copy of its module's globals in which those names describe the D-district map, and adds the
few overrides the geometry needs (below, in the _Span* classes). The code of every standard method is therefore
unchanged; tests/test_span.py checks that with D = 1 and the standard radio every design reproduces the standard
missions exactly, and that no cloned method reads an unpatched geometry name.

Mechanism log (result["span"]): one row per coordinator call [tick, agent, idle drones ordered, menu options, sites
listed, orders not readable, prompt characters], one row per assignment [tick, drone, call, kind, site, drones already
tasked to the site, drones the site can use (normal + 2 x trapped victims waiting, in truth), district of the drone,
district of the target (site or search area; -1 for relay and return)], and idle drone-ticks.

Amendment A1 (after the pilot, registrations/prereg_span.md section 9): the coordinators' reply budget is the larger of
the standard budget and coord_floor + 40 tokens per idle drone ordered (coord_floor = 2000 in the study; 0 gives the
standard budget), because gpt-oss's reasoning tokens count against the budget and cut replies off.
"""
from __future__ import annotations

import dataclasses
import functools
import math
import random
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from natureswarm.natureenv.common import FORMAT_RULES, Decision, parse_orders, stable_seed

from . import fixes as _fixes
from . import mission as _mission
from . import realtime as _realtime
from . import roost as _roost
from . import router as _router
from . import world as _world
from .mission import HEAT_COST, STOP_FACTOR, TASKS, Know, RescueConfig, reason_code
from .missions import ALL_MISSIONS
from .world import (AREA_MASK, AREAS, N_SEARCH, NEVER, SEARCH_MASK, R, X, Y, Site, Victim, area_of, cheb,  # noqa: F401
                    eucl, fire_timeline, inside, ix, make_rubble, make_sites, on_base, place, rel)

DISTRICT = 35                 # side of a district (the standard map)
PER_DISTRICT = 8              # drones per district (the standard team)
LAYOUT = {1: (1, 1), 2: (2, 1), 4: (2, 2), 8: (4, 2), 16: (4, 4)}
SIZES = [8, 16, 32, 64, 128]
# names of rescueenv/world.py that describe the map; a cloned method must read the patched value of every one it uses
GEOMETRY_NAMES = ("AREA_MASK", "AREAS", "N_SEARCH", "SEARCH_MASK", "X", "Y", "area_of", "inside", "on_base", "place")
UNPATCHED = ("CELLS", "AREA_SIZE", "AREA_CENTRE", "INNER", "SIZE", "neighbour_count")   # allowed only where checked


@dataclass
class SpanConfig(RescueConfig):
    districts: int = 1            # D: districts of 35 x 35 cells, each with a base and 8 drones
    base_reach: bool = False      # the base station network reaches every drone (idealized communication)
    coord_floor: int = 0          # coordinators' reply budget: the larger of the engine's budget and coord_floor + 40
                                  # tokens per idle drone ordered (0 = the standard budget; amendment A1 after the pilot)


# ----------------------------------------------------------------------------- geometry
class Geometry:
    """The map of D districts. Cells are (x east, y north) relative to the base of district A1; numpy index
    (x + R, y + R) as in rescueenv/world.py (R = 17)."""

    def __init__(self, D: int):
        cols, rows = LAYOUT[D]
        self.D, self.cols, self.rows = D, cols, rows
        self.W, self.H = DISTRICT * cols, DISTRICT * rows
        self.shape = (self.W, self.H)
        self.bases = [(DISTRICT * c, DISTRICT * r) for r in range(rows) for c in range(cols)]
        self.names = ["" if D == 1 else f"{chr(65 + c)}{r + 1}" for r in range(rows) for c in range(cols)]
        xs, ys = np.arange(-R, self.W - R), np.arange(-R, self.H - R)
        self.X, self.Y = np.meshgrid(xs, ys, indexing="ij")
        self.AREA_MASK = np.zeros((16 * D, self.W, self.H), bool)
        for k, (bx, by) in enumerate(self.bases):
            self.AREA_MASK[16 * k:16 * k + 16, bx:bx + DISTRICT, by:by + DISTRICT] = _world.AREA_MASK
        self.SEARCH_MASK = self.AREA_MASK.any(axis=0)
        self.N_SEARCH = int(self.SEARCH_MASK.sum())
        self.AREAS = list(_world.AREAS) if D == 1 else [f"{nm} {a}" for nm in self.names for a in _world.AREAS]
        self.district_search = [self.AREA_MASK[16 * k:16 * k + 16].any(axis=0) for k in range(D)]

    # -- cells
    def district_of(self, p) -> int:
        c = min(self.cols - 1, max(0, (p[0] + R) // DISTRICT))
        r = min(self.rows - 1, max(0, (p[1] + R) // DISTRICT))
        return int(r * self.cols + c)

    def home(self, p) -> tuple:
        """Base of the district the cell lies in (the nearest base by Chebyshev distance)."""
        return self.bases[self.district_of(p)]

    def name_of(self, p) -> str:
        return self.names[self.district_of(p)]

    def inside(self, p) -> bool:
        return -R <= p[0] < self.W - R and -R <= p[1] < self.H - R

    def on_base(self, p) -> bool:
        return cheb(p, self.home(p)) <= 1

    def area_of(self, p) -> int:
        k = self.district_of(p)
        bx, by = self.bases[k]
        a = _world.area_of((p[0] - bx, p[1] - by))
        return -1 if a < 0 else 16 * k + a

    def place(self, p) -> str:
        if self.D == 1:
            return _world.place(p)
        k = self.district_of(p)
        dx, dy = p[0] - self.bases[k][0], p[1] - self.bases[k][1]
        return (f"{abs(dx)} {'east' if dx >= 0 else 'west'}, {abs(dy)} {'north' if dy >= 0 else 'south'} of base "
                f"{self.names[k]}")

    def here(self, p) -> str:
        """'at base' (base B2) or the place name, for the coordinators' drone lists."""
        if self.on_base(p):
            return "at base" if self.D == 1 else f"at base {self.name_of(p)}"
        return self.place(p)

    # -- areas
    def district_areas(self, k: int) -> list:
        return list(range(16 * k, 16 * k + 16))

    def local_areas(self, p) -> list:
        return self.district_areas(self.district_of(p))

    def all_areas(self) -> list:
        return list(range(16 * self.D))

    def patch(self) -> dict:
        """The module-level names of rescueenv/world.py that describe the map, for this map (the same objects on every
        call)."""
        if not hasattr(self, "_patch"):
            self._patch = {"AREA_MASK": self.AREA_MASK, "AREAS": self.AREAS, "N_SEARCH": self.N_SEARCH,
                           "SEARCH_MASK": self.SEARCH_MASK, "X": self.X, "Y": self.Y, "area_of": self.area_of,
                           "inside": self.inside, "on_base": self.on_base, "place": self.place, "GEO": self}
        return self._patch


@functools.lru_cache(maxsize=None)
def geometry(D: int) -> Geometry:
    return Geometry(D)


def district_world(cfg, k: int) -> str:
    base = cfg.world or cfg.name
    return base if k == 0 else f"{base}@d{k}"


def build_world(cfg, seed: int, geo: Geometry):
    """Rubble, fire timeline, victim sites and victims of every district from the standard generators (each district
    with its own world name; district 0 with the mission's world), placed on the D-district map."""
    rubble = np.zeros(geo.shape, bool)
    ign = np.full(geo.shape, NEVER, np.int64)
    sites, victims = [], []
    for k, (bx, by) in enumerate(geo.bases):
        ck = dataclasses.replace(cfg, world=district_world(cfg, k))
        rub = make_rubble(ck.world, seed)
        ig = fire_timeline(ck, seed)
        ss, vv = make_sites(ck, seed, ig, rub)
        rubble[bx:bx + DISTRICT, by:by + DISTRICT] = rub
        ign[bx:bx + DISTRICT, by:by + DISTRICT] = ig
        vmap = {}
        for v in vv:
            vmap[v.vid] = len(victims) + len(vmap)
        for s in ss:
            sid = len(sites)
            ns = Site(sid, (s.pos[0] + bx, s.pos[1] + by), s.group, s.appears, s.rubble, [vmap[v] for v in s.victims])
            sites.append(ns)
        sidmap = {s.sid: len(sites) - len(ss) + i for i, s in enumerate(ss)}
        for v in vv:
            victims.append(Victim(vmap[v.vid], sidmap[v.sid], v.trapped, v.appears))
    return rubble, ign, sites, victims


class _GridDist:
    """Fire-free path lengths to one target on the D-district map (scipy Dijkstra on the grid; the costs of
    RescueMission.path_dist: a step into a cell next to the flames costs HEAT_COST, burning cells are impassable),
    with the dict interface RescueMission.next_step and batteries use."""

    def __init__(self, dist: np.ndarray, geo: Geometry):
        self.d, self.geo = dist, geo

    def _v(self, q):
        if not self.geo.inside(q):
            return math.inf
        return self.d[q[0] + R, q[1] + R]

    def __contains__(self, q) -> bool:
        return math.isfinite(self._v(q))

    def __getitem__(self, q):
        v = self._v(q)
        if not math.isfinite(v):
            raise KeyError(q)
        return int(v)

    def get(self, q, default=None):
        v = self._v(q)
        return int(v) if math.isfinite(v) else default


def grid_graph(burn: np.ndarray, heat: np.ndarray):
    """Directed 8-neighbour grid graph: an edge into every cell that is not burning, of weight HEAT_COST next to the
    flames and 1 elsewhere."""
    from scipy.sparse import csr_matrix
    W, H = burn.shape
    idx = np.arange(W * H).reshape(W, H)
    cost = np.where(heat, float(HEAT_COST), 1.0)
    rows, cols, vals = [], [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if not (dx or dy):
                continue
            xs = slice(max(0, -dx), W - max(0, dx))
            ys = slice(max(0, -dy), H - max(0, dy))
            xd = slice(max(0, dx), W - max(0, -dx))
            yd = slice(max(0, dy), H - max(0, -dy))
            ok = ~burn[xd, yd]
            rows.append(idx[xs, ys][ok])
            cols.append(idx[xd, yd][ok])
            vals.append(cost[xd, yd][ok])
    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(W * H, W * H))


# ----------------------------------------------------------------------------- overrides (cloned per geometry)
class _SpanMission:
    """Overrides of RescueMission for the D-district map, the idealized base network and the mechanism log. Every
    override reduces to the standard method when D = 1 and base_reach is off."""

    def __init__(self, cfg, org, engine, seed):
        super().__init__(cfg, org, engine, seed)
        G = GEO
        if G.D * PER_DISTRICT != cfg.n_drones:
            raise ValueError(f"{cfg.n_drones} drones for {G.D} districts")
        if cfg.phantoms or cfg.faulty or cfg.base_down:
            raise ValueError("the span worlds have no phantom sites, faulty sensors or base failures")
        if G.D > 1 and org.kind in ("ant", "wolf", "slime", "school", "firefly"):
            raise ValueError(f"design kind {org.kind} is not part of the span study")
        self.geo = G
        self.rubble, self.ign, self.sites, self.victims = build_world(cfg, seed, G)
        self.phantom_sids = set()
        for d in self.drones:
            d.seen = np.full(G.shape, -1, np.int32)
            d.pos = G.bases[d.aid // PER_DISTRICT]
        self.ever = np.zeros(G.shape, bool)
        self.S = np.zeros(G.shape)
        self.V = np.zeros(G.shape)
        self.board_seen = np.full(G.shape, -1, np.int32)
        self.stimuli_d = {}
        self.span = {"calls": [], "assign": [], "idle_ticks": 0, "alive_ticks": 0}
        self._cur_call = -1
        self._graph = None
        self._fire_areas = None

    # ---- radio: the base station network reaches every drone
    def radio(self):
        if not self.cfg.base_reach and GEO.D == 1:
            return super().radio()
        if self.cfg.base_reach:
            self.comp = {d.aid: -1 for d in self.drones if d.alive}
            self.comp[-1] = -1
            self.connected = {d.aid: d.alive for d in self.drones}
            return
        nodes = [(-1 - k, b) for k, b in enumerate(GEO.bases)] + [(d.aid, d.pos) for d in self.drones if d.alive]
        parent = {i: i for i, _ in nodes}

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for k in range(1, GEO.D):                         # the bases are wired together
            parent[find(-1 - k)] = find(-1)
        for a in range(len(nodes)):
            for b in range(a + 1, len(nodes)):
                if nodes[a][0] >= 0 or nodes[b][0] >= 0:
                    if eucl(nodes[a][1], nodes[b][1]) <= self.cfg.comms:
                        parent[find(nodes[a][0])] = find(nodes[b][0])
        self.comp = {i: find(i) for i, _ in nodes}
        self.comp[-1] = find(-1)
        self.connected = {d.aid: d.alive and self.comp.get(d.aid) == self.comp[-1] for d in self.drones}

    # ---- fire and paths on the larger map
    def set_fire(self, t: int):
        super().set_fire(t)
        self._graph = None
        self._fire_areas = None

    def path_dist(self, target, t) -> dict:
        if GEO.D == 1:
            return super().path_dist(target, t)
        dist = self._bfs.get((target, t))
        if dist is None:
            from scipy.sparse.csgraph import dijkstra
            if self._graph is None:
                self._graph = grid_graph(self.burn, self.heat)
            i = (target[0] + R) * GEO.H + (target[1] + R)
            dist = _GridDist(dijkstra(self._graph, directed=True, indices=i).reshape(GEO.shape), GEO)
            self._bfs[(target, t)] = dist
        return dist

    def burning_areas(self) -> list:
        if self._fire_areas is None:
            self._fire_areas = sorted({area_of((int(x), int(y))) for x, y in zip(*self._fire_xy)} - {-1})
        return self._fire_areas

    # ---- channels: one dance floor per base; threshold stimuli per district
    def channels(self, t: int):
        if self.org.kind != "bee" or GEO.D == 1:
            super().channels(t)
        else:
            down = self.down(t)
            self.adverts = [a for a in self.adverts if a["until"] >= t and not down]
            if self.org.stop and not down:      # stop signals at the dance floor of the base where the drone is
                for d in self.drones:
                    if not (d.alive and on_base(d.pos)):
                        continue
                    here = GEO.district_of(d.pos)
                    for a in self.adverts:
                        if a.get("base", 0) != here:
                            continue
                        k = d.known.get(a["sid"])
                        if (a["aid"] != d.aid and d.aid not in a["stopped"] and k is not None and k.src == "self"
                                and k.tick > a["obs"] and (k.waiting == 0 or k.hot)
                                and (a["strength"] > 0 or not self.org.verify)):
                            a["strength"] *= STOP_FACTOR
                            a["stopped"].add(d.aid)
                            self.counts["stops"] += 1
                            if self.org.verify:
                                for b in self.adverts:
                                    if b["sid"] == a["sid"] and b.get("base", 0) == here:
                                        b["strength"] = 0.0
                                self.stopped[a["sid"]] = max(self.stopped.get(a["sid"], -1), k.tick)
                                self.confirm.pop(a["sid"], None)
                self.adverts = [a for a in self.adverts if a["strength"] >= 1]
        if self.org.kind == "threshold" and GEO.D > 1 and not self.down(t):
            out = {}
            for k in range(GEO.D):
                waiting = sum(kn.waiting for kn in self.board.values() if GEO.district_of(kn.pos) == k)
                m = GEO.district_search[k]
                cov = float(((self.board_seen >= 0) & m).sum()) / float(m.sum())
                gone = sum(1 for d in self.drones if not self.connected[d.aid] and GEO.district_of(d.pos) == k)
                out[k] = {"rescue": float(min(10, 2 * waiting)), "search": float(round(10 * (1 - cov))),
                          "relay": float(min(10, 3 * gone))}
            self.stimuli_d = out

    def post(self, d, out: dict, ad, mk, t: int):
        n0 = len(self.adverts)
        super().post(d, out, ad, mk, t)
        for a in self.adverts[n0:]:
            a["base"] = GEO.district_of(d.pos)

    def bee_text(self, d, t, places, offered, rng) -> str:
        if GEO.D == 1:
            return super().bee_text(d, t, places, offered, rng)
        ads, k = self.adverts, GEO.district_of(d.pos)
        self.adverts = [a for a in ads if a.get("base", 0) == k]
        try:
            return super().bee_text(d, t, places, offered, rng)
        finally:
            self.adverts = ads

    # ---- text that names the base
    def fire_line(self, d) -> str:
        if GEO.D == 1 or self.cfg.fire_ignitions <= 0 or not self.burn.any():
            return super().fire_line(d)
        k = GEO.district_of(d.pos)
        local = [a for a in self.burning_areas() if a // 16 == k]
        near = self.nearest_fire(d.pos)
        head = (f"Fire: burning in the {', '.join(AREAS[a] for a in local)} area{'s' if len(local) > 1 else ''}"
                if local else f"Fire: nothing is burning in district {GEO.names[k]}")
        return head + f"; the nearest flames are {rel(d.pos, near)}.\n"

    def where_line(self, d) -> str:
        if GEO.D == 1:
            return super().where_line(d)
        nm = GEO.name_of(d.pos)
        if on_base(d.pos):
            w = f"You are at base {nm}."
        else:
            b = cheb(d.pos, GEO.home(d.pos))
            w = (f"You are {place(d.pos)} ({AREAS[area_of(d.pos)]} area), {b} cells from base {nm} "
                 f"({math.ceil(b / self.cfg.speed)} ticks of flight).")
        return w + (" You are within radio range of the base network." if self.connected.get(d.aid)
                    else " You are out of radio range of the base network.")

    # ---- options: the 16 areas of the district the drone is in
    def options(self, d, t: int):
        opts, text = super().options(d, t)
        if GEO.D == 1:
            return opts, text
        return self.local_search(d, opts, "you have"), text

    def local_search(self, d, opts: list, who: str) -> list:
        """Search options of the standard order (a shuffle of 16 areas) mapped to the areas of the district the drone
        is in, with the same shuffle."""
        k = GEO.district_of(d.pos)
        out = []
        for kind, payload, label in opts:
            if kind == "search":
                a = 16 * k + payload
                label = f"Search the {AREAS[a]} area ({who} seen {self.seen_pct(d.seen, a)}% of its cells)"
                payload = a
            out.append((kind, payload, label))
        return out

    def threshold_text(self, d, t, places, offered) -> str:
        if GEO.D == 1:
            return super().threshold_text(d, t, places, offered)
        th = ", ".join(f"{k} {d.theta[k]:.1f}" for k in TASKS)
        if not self.connected.get(d.aid):
            return f"You are out of radio range of the base and see no task stimuli. Your thresholds: {th}.\n"
        k = GEO.district_of(d.pos)
        nm = GEO.names[k]
        stim = self.stimuli_d.get(k, {x: 0.0 for x in TASKS})
        st = ", ".join(f"{x} {stim[x]:.0f}" for x in TASKS)
        text = f"Task stimuli posted by base {nm} for its district (0-10): {st}.\nYour thresholds: {th}.\n"
        top = sorted(((kn.waiting, -sid, sid) for sid, kn in self.board.items()
                      if kn.waiting > 0 and GEO.district_of(kn.pos) == k), reverse=True)[:2]
        for _, _, sid in top:
            if sid not in offered:
                kn = self.board[sid]
                offered.add(sid)
                places.append(("site", (sid, kn.pos, "base"),
                               self.goto_label(d, sid, "base", f"{self.counts_text(kn.normal, kn.trapped)} at tick {kn.tick}")))
        cov = {a: self.seen_pct(self.board_seen, a) for a in GEO.district_areas(k)}
        low = min(cov, key=lambda a: (cov[a], a))
        text += f"The least searched area known to the base: the {AREAS[low]} area ({cov[low]}% searched).\n"
        return text

    # ---- the coordinator: every drone, every reported site, every area
    def coordinate(self, ready: list, t: int):
        rng = random.Random(stable_seed(self.seed, t, "coord-order"))
        lines = []
        for o in self.drones:
            if o.alive and self.connected[o.aid]:
                lines.append(f"- drone {o.aid}: {GEO.here(o.pos)}, battery {int(o.battery)} "
                             f"ticks, {'idle, awaiting orders' if o in ready else self.status(o)}")
            elif o.aid in self.last_report:
                tk, pos, st, b = self.last_report[o.aid]
                if self.cfg.base_reach:                  # the network reaches every drone: silence means a lost drone
                    lines.append(f"- drone {o.aid}: lost contact at tick {tk} (last report: {GEO.here(pos)}, {st})")
                else:
                    lines.append(f"- drone {o.aid}: out of radio range since tick {tk} (last report: "
                                 f"{GEO.here(pos)}, {st})")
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
        cov = ", ".join(f"{AREAS[a]} {self.seen_pct(self.board_seen, a)}%" for a in GEO.all_areas())
        areas = []
        for g in range(GEO.D):                         # the standard shuffle of 16 areas, district by district
            loc = GEO.district_areas(g)
            rng.shuffle(loc)
            areas += loc
        menu = [("search", a, f"Search the {AREAS[a]} area") for a in areas]
        places = [("site", (sid, self.board[sid].pos, "base"), f"Go to the site {place(self.board[sid].pos)} and rescue the victims there")
                  for sid in sites]
        rng.shuffle(places)
        menu += places
        menu.append(("relay", None, f"Hold position as a radio relay for {self.cfg.relay_ticks} ticks"))
        menu.append(("return", None, "Return to base to recharge (at base: wait 2 ticks)"))
        fire = ""
        if self.cfg.fire_ignitions > 0:
            areas_on_fire = self.burning_areas()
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
        if self.cfg.coord_floor:                                          # amendment A1: room for reasoning tokens
            self.engine.max_output_tokens = max(self.engine.max_output_tokens, self.cfg.coord_floor + 40 * len(ready))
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
        self._cur_call = self.log_call(-1, t, len(ready), len(menu), len(sites), miss, len(body) + len(dec.system))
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
        self._cur_call = -1

    # ---- mechanism log
    def log_call(self, agent: int, t: int, ready: int, menu: int, sites: int, missing: int, chars: int) -> int:
        self.span["calls"].append([t, agent, ready, menu, sites, missing, chars])
        return len(self.span["calls"]) - 1

    def assign(self, d, choice: tuple, t: int, src_override=None):
        kind, payload, _ = choice
        sid, already, need, target = -1, 0, 0, -1
        if kind == "site":
            sid = payload[0]
            n, k = self.waiting(self.sites[sid])
            need = n + 2 * k
            already = sum(1 for o in self.drones if o is not d and o.alive and o.task and o.task.get("kind") in ("site", "stage")
                          and o.task.get("sid") == sid)
            target = GEO.district_of(self.sites[sid].pos)
        elif kind == "search":
            target = payload // 16
        elif kind == "follow":
            target = GEO.district_of(payload)
        self.span["assign"].append([t, d.aid, self._cur_call, kind, sid, already, need, GEO.district_of(d.pos), target])
        return super().assign(d, choice, t, src_override)

    # ---- movement, batteries and sensing on the larger map
    def waypoint(self, d, t: int):
        if GEO.D > 1:
            k = d.task["kind"]
            if k in ("return", "reconnect") or (k == "stage" and self.danger[ix(d.pos)]):
                return GEO.home(d.pos)
        return super().waypoint(d, t)

    def move(self, t: int):
        alive = [d for d in self.drones if d.alive]
        self.span["alive_ticks"] += len(alive)
        self.span["idle_ticks"] += sum(1 for d in alive if d.idle)
        return super().move(t)

    def sense(self, d, centres: list, t: int, found_any: dict):
        s = self.cfg.sense
        mask = np.zeros(GEO.shape, bool)
        for c in centres:
            i, j = ix(c)
            mask[max(0, i - s):i + s + 1, max(0, j - s):j + s + 1] = True
        d.seen[mask] = t
        self.ever |= mask
        if self.org.kind == "ant":
            self.S[mask] = np.minimum(3.0, self.S[mask] + _mission.MARK_SEARCH)
        tgt = d.task["sid"] if d.task and d.task["kind"] == "site" else None
        for site in self.live_sites(t):
            if not mask[ix(site.pos)]:
                continue
            k = d.known.get(site.sid)
            n, tr = self.perceive(d, site)
            if k is not None and k.src == "self":
                self.observe(d, site, t)
            elif site.sid == tgt and d.pos == site.pos:
                self.observe(d, site, t)
            elif n + tr > 0:
                p = self.cfg.p_rubble if site.rubble else self.cfg.p_open
                if random.Random(stable_seed(self.seed, site.sid, d.aid, t, "detect")).random() < p:
                    self.observe(d, site, t)
                    self.detected.setdefault(site.sid, t)
                    if k is None:
                        self.counts["phantom_found" if site.fake else "found"] += 1
                        found_any.setdefault(d.aid, []).append(site.sid)
            elif k is not None:
                self.observe(d, site, t)

    def batteries(self, t: int):
        if GEO.D == 1:
            return super().batteries(t)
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
            hb = GEO.home(d.pos)
            home = self.path_dist(hb, t).get(d.pos, cheb(d.pos, hb)) if self.burn.any() else cheb(d.pos, hb)
            need = math.ceil(home / c.speed) + 2
            if k != "return" and not on_base(d.pos) and d.battery <= need:
                d.idle, d.task = False, {"kind": "return"}
                d.notes = ["Your battery ran low and the autopilot flew you back to base."]

    def run(self) -> dict:
        res = super().run()
        res["span"] = {"districts": GEO.D, "base_reach": bool(self.cfg.base_reach), "calls": self.span["calls"],
                       "assign": self.span["assign"], "idle_ticks": self.span["idle_ticks"],
                       "alive_ticks": self.span["alive_ticks"]}
        return res


class _SpanRoost:
    """roost: the search options of the district the drone is in."""

    def options(self, d, t: int):
        opts, text = super().options(d, t)
        if GEO.D == 1:
            return opts, text
        who = "you and the drones you heard from have" if self.spec.coverage else "you have"
        return self.local_search(d, opts, who), text


class _SpanReal:
    """hierarchy2 (rescueenv/realtime.py without constraints) on the D-district map: one group per district."""

    def __init__(self, cfg, org, engine, seed):
        super().__init__(cfg, org, engine, seed)
        self._rt_init(_realtime.IDEAL)
        if org.kind != "hierarchy2":
            raise ValueError("the span study runs only hierarchy2 through the realtime classes")

    @staticmethod
    def search_mask():
        return SEARCH_MASK

    def drone_lines(self, view: dict, ready: list, members, t: int) -> list:
        if GEO.D == 1 and not self.cfg.base_reach:
            return super().drone_lines(view, ready, members, t)
        lines = []
        for o in members:
            v = view.get(o.aid)
            if v is None:
                lines.append(f"- drone {o.aid}: out of radio range, no report yet")
            elif v["live"]:
                lines.append(f"- drone {o.aid}: {GEO.here(v['pos'])}, battery {v['battery']} "
                             f"ticks, {'idle, awaiting orders' if o.aid in ready else v['status']}")
            elif self.cfg.base_reach:
                lines.append(f"- drone {o.aid}: lost contact at tick {v['t']} (last report: {GEO.here(v['pos'])}, "
                             f"{v['status']})")
            else:
                lines.append(f"- drone {o.aid}: out of radio range since tick {v['t']} (last report: "
                             f"{GEO.here(v['pos'])}, {v['status']})")
        return lines

    def queue_orders(self, dec, menu, ready, view, t, D):
        u0 = self.counts["unread_orders"]
        super().queue_orders(dec, menu, ready, view, t, D)
        sites = sum(1 for o in menu if o[0] == "site")
        cid = self.log_call(dec.agent, t, len(ready), len(menu), sites, self.counts["unread_orders"] - u0,
                            len(dec.prompt) + len(dec.system))
        for o in self.outbox[-1][1]:
            o["call"] = cid

    def apply_order(self, d, o: dict, t: int):
        self._cur_call = o.get("call", -1)
        try:
            return super().apply_order(d, o, t)
        finally:
            self._cur_call = -1

    def district_fire(self, g: int) -> str:
        if self.cfg.fire_ignitions <= 0:
            return ""
        loc = [a for a in self.burning_areas() if a // 16 == g]
        return ("Fire: burning in the " + ", ".join(AREAS[a] for a in loc) + " area" + ("s" if len(loc) > 1 else "")
                + ".\n") if loc else f"Fire: nothing is burning in district {GEO.names[g]} now.\n"

    def coord_h2(self, view: dict, ready: list, t: int) -> int:
        if not self.cfg.coord_floor:
            return self._coord_h2(view, ready, t)
        keep = self.engine.max_output_tokens                  # amendment A1: group and top coordinators
        per = max([sum(1 for a in ready if a // PER_DISTRICT == g) for g in range(GEO.D)] if GEO.D > 1 else [len(ready)])
        self.engine.max_output_tokens = max(keep, self.cfg.coord_floor + 40 * per)
        try:
            return self._coord_h2(view, ready, t)
        finally:
            self.engine.max_output_tokens = keep

    def _coord_h2(self, view: dict, ready: list, t: int) -> int:
        if GEO.D == 1:
            return super().coord_h2(view, ready, t)
        n, G = self.cfg.n_drones, GEO.D
        sites, slines = self.site_lines(view, t)
        line_of = dict(zip(sites, slines))
        decs, metas = [], []
        for g in range(G):
            members = [o for o in self.drones if o.aid // PER_DISTRICT == g]
            rg = [a for a in ready if a // PER_DISTRICT == g]
            if not rg:
                continue
            loc = [sid for sid in sites if GEO.district_of(self.board[sid].pos) == g]
            focus = ""
            fs = self.focus.get(g)
            if fs is not None and fs in self.board and self.board[fs].waiting > 0:
                focus = f"The top coordinator asks your group to give priority to the site {place(self.board[fs].pos)}.\n"
                if fs not in loc:
                    loc = loc + [fs]
            areas = GEO.district_areas(g)
            rng = random.Random(stable_seed(self.seed, t, g, "coord-order"))
            rng.shuffle(areas)
            menu = [("search", a, f"Search the {AREAS[a]} area") for a in areas]
            places = [("site", (sid, self.board[sid].pos, "base"),
                       f"Go to the site {place(self.board[sid].pos)} and rescue the victims there") for sid in loc]
            rng.shuffle(places)
            menu += places
            menu.append(("relay", None, f"Hold position as a radio relay for {self.cfg.relay_ticks} ticks"))
            menu.append(("return", None, "Return to base to recharge (at base: wait 2 ticks)"))
            cov = ", ".join(f"{AREAS[a]} {self.seen_pct(self.board_seen, a)}%" for a in GEO.district_areas(g))
            sl = [line_of[s] for s in sorted(loc, key=lambda s: (self.board[s].tick, s))]
            body = (f"Tick {t} of {self.cfg.ticks}. You coordinate group {g + 1} of {G}: the {len(members)} drones based in "
                    f"district {GEO.names[g]}, of the team's {n} drones.\n{self.district_fire(g)}Drones of your group:\n"
                    + "\n".join(self.drone_lines(view, rg, members, t))
                    + f"\nVictim sites reported to base in district {GEO.names[g]}"
                    + (" and the top coordinator's priority site" if focus and GEO.district_of(self.board[fs].pos) != g
                       else "") + ":\n"
                    + ("\n".join(sl) if sl else "none")
                    + f"\nArea coverage known to base in district {GEO.names[g]}: {cov}.\n" + focus
                    + "\nIdle drones of your group awaiting orders: " + ", ".join(str(a) for a in rg) + ".\n"
                    + "Options for every idle drone (the same numbers for all drones):\n"
                    + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(menu))
                    + "\n\nAssign every idle drone of your group one option. Then recommend to the top coordinator the "
                      "victim site that most needs more drones, by its option number (0 if there is none).\n"
                    + FORMAT_RULES.replace("each on its own line", "one per drone") + "\n"
                    + "\n".join(f"DRONE {a}: <option number>" for a in rg) + "\nRECOMMEND: <option number of a site, or 0>")
            decs.append(Decision(-2 - g, t, self.h2_system(), body, len(menu), (), default=1))
            metas.append((g, members, rg, menu))
        keep = self.engine.max_output_tokens
        self.engine.max_output_tokens = max(keep, 600, 40 * max(len(m[2]) for m in metas))
        self.engine.run(decs)
        self.engine.max_output_tokens = keep
        self.counts["coord_calls"] += len(decs)
        recs = []
        for (g, members, rg, menu), dec in zip(metas, decs):
            self.queue_orders(dec, menu, rg, view, t, 0)
            r = dec.out.get("recommend") if self.engine.policy is not None else _realtime._num("RECOMMEND", dec.raw)
            r = int(r or 0)
            recs.append((g, members, menu[r - 1][1][0] if 1 <= r <= len(menu) and menu[r - 1][0] == "site" else None))
        self.top_call(recs, sites, view, t, G) if sites else 0
        return 0

    def top_call(self, recs, sites, view, t, G):
        k0 = len(self.h2_log)
        out = super().top_call(recs, sites, view, t, G)
        if len(self.h2_log) > k0:
            self.log_call(-1, t, 0, len(sites), len(sites), 0, 0)
        return out


class _SpanText:
    """System prompts of the D-district world and of the idealized base network (the standard text otherwise)."""

    def system(self, d) -> str:
        return span_text(super().system(d), self.cfg, GEO, coordinator=False)

    def coord_system(self) -> str:
        return span_text(super().coord_system(), self.cfg, GEO, coordinator=True)

    def h2_system(self) -> str:
        s = super().h2_system()
        if GEO.D > 1:
            s = _sub(s, "one group of about ten drones", "one group of eight drones (the drones based in one district)")
        return s


def _sub(s: str, old: str, new: str) -> str:
    if old not in s:
        raise AssertionError(f"standard prompt text not found: {old!r}")
    return s.replace(old, new)


def span_text(s: str, cfg, geo: Geometry, coordinator: bool) -> str:
    D, W, H = geo.D, geo.W, geo.H
    districts = (f"divided into {D} districts of 35 by 35 cells, each with a base station in its middle; neighbouring "
                 "bases are 35 cells apart, and district A1 is in the south-west corner (letters run from west to east, "
                 "numbers from south to north)")
    if coordinator:
        if D > 1:
            s = _sub(s, "drones from the base station after an earthquake, in a disaster area of 35 by 35 cells with the "
                        "base in the middle.",
                     f"drones from a network of {D} base stations after an earthquake, in a disaster area of {W} by {H} "
                     f"cells {districts}.")
            s = _sub(s, "drones recharge at base, and their autopilot flies them home when the battery runs low.",
                     "drones recharge at any base, and their autopilot flies them to the nearest base when the battery "
                     "runs low.")
        if cfg.base_reach:
            s = _sub(s, "you hear only drones connected to the base network.",
                     "the base station network reaches every drone, so you hear every drone and can order every drone.")
        return s
    if D > 1:
        s = _sub(s, "working from one base station after an earthquake.",
                 f"working from {D} base stations after an earthquake.")
        s = _sub(s, "The area is 35 by 35 cells with the base in the middle.", f"The area is {W} by {H} cells, {districts}.")
        s = _sub(s, "you recharge at base, and the autopilot flies you home when it runs low.",
                 "you recharge at any base, and the autopilot flies you to the nearest base when it runs low.")
    if cfg.base_reach:
        s = _sub(s, "and drones relay for each other.",
                 "and drones relay for each other; the base station network reaches every drone, wherever it is.")
    return s


# ----------------------------------------------------------------------------- class cloning
def _clone_fn(f, g: dict, cells: list):
    closure = None
    if f.__closure__:
        closure = []
        for name, c in zip(f.__code__.co_freevars, f.__closure__):
            if name == "__class__":
                c = types.CellType()
                cells.append(c)
            closure.append(c)
        closure = tuple(closure)
    nf = types.FunctionType(f.__code__, g, f.__name__, f.__defaults__, closure)
    nf.__kwdefaults__ = f.__kwdefaults__
    nf.__qualname__ = f.__qualname__
    nf.__doc__ = f.__doc__
    nf.__module__ = f.__module__
    nf.__wrapped_original__ = f
    return nf


def clone_class(cls, bases: tuple, g: dict, name: str = None):
    """cls with every method bound to the globals g (zero-argument super() refers to the new class) and new bases."""
    ns, cells = {}, []
    for k, v in cls.__dict__.items():
        if k in ("__dict__", "__weakref__"):
            continue
        if isinstance(v, types.FunctionType):
            ns[k] = _clone_fn(v, g, cells)
        elif isinstance(v, staticmethod):
            ns[k] = staticmethod(_clone_fn(v.__func__, g, cells))
        elif isinstance(v, classmethod):
            ns[k] = classmethod(_clone_fn(v.__func__, g, cells))
        elif isinstance(v, property):
            ns[k] = property(*(None if x is None else _clone_fn(x, g, cells) for x in (v.fget, v.fset, v.fdel)))
        else:
            ns[k] = v
    new = type(name or cls.__name__, bases, ns)
    for c in cells:
        c.cell_contents = new
    return new


def _glob(module, patch: dict) -> dict:
    g = dict(module.__dict__)
    g.update(patch)
    return g


@functools.lru_cache(maxsize=None)
def classes(D: int) -> SimpleNamespace:
    """The mission classes of the D-district world: SpanRescue (solitary, bee, hierarchy), SpanRoost (roost-v1),
    SpanFix (threshold2-v2), SpanReal (hierarchy2), SpanRouter (router-v2)."""
    geo = geometry(D)
    P = geo.patch()
    me = sys.modules[__name__]
    gs = _glob(me, P)
    M = clone_class(_mission.RescueMission, (object,), _glob(_mission, P))
    Base = clone_class(_SpanMission, (M,), gs, "SpanBase")
    Rescue = clone_class(_SpanText, (Base,), gs, "SpanRescue")
    Roost0 = clone_class(_roost.RoostRescue, (Base,), _glob(_roost, P))
    RoostB = clone_class(_SpanRoost, (Roost0,), gs, "SpanRoostBase")
    Roost = clone_class(_SpanText, (RoostB,), gs, "SpanRoost")
    Fix0 = clone_class(_fixes.FixRescue, (Base,), _glob(_fixes, P))
    Fix = clone_class(_SpanText, (Fix0,), gs, "SpanFix")
    rp = dict(P, RescueMission=Base)
    if D > 1:
        rp["GROUP"] = PER_DISTRICT
    Real0 = clone_class(_realtime._Real, (Base,), _glob(_realtime, rp))
    RealB = clone_class(_SpanReal, (Real0,), gs, "SpanRealBase")
    Real = clone_class(_SpanText, (RealB,), gs, "SpanReal")
    RR = SimpleNamespace(RoostRescue=RoostB, ORGS=_roost.ORGS, VERSIONS=_roost.VERSIONS)
    Router0 = clone_class(_router.RouterRescue, (RoostB,), _glob(_router, dict(P, RR=RR, RescueMission=Base)))
    Router = clone_class(_SpanText, (Router0,), gs, "SpanRouter")
    return SimpleNamespace(geo=geo, M=M, Base=Base, Rescue=Rescue, Roost=Roost, Fix=Fix, Real=Real, Router=Router,
                           all=[M, Base, Rescue, Roost0, RoostB, Roost, Fix0, Fix, Real0, RealB, Real, Router0, Router])


# ----------------------------------------------------------------------------- missions and designs
WORLDS = {"simple": "rescue-clustered", "complex": "rescue-wildfire"}
DESIGNS = ["solitary", "hierarchy", "hierarchy2", "bee", "roost-v1", "threshold2-v2", "router-v2"]
DLABEL = {"solitary": "solitary", "hierarchy": "coordinator", "hierarchy2": "two-level coordinator", "bee": "bee",
          "roost-v1": "roost", "threshold2-v2": "threshold2", "router-v2": "router"}


def span_config(kind: str, n: int, base_reach: bool = True, coord_floor: int = 2000, **over) -> SpanConfig:
    """simple: the world of rescue-clustered (3 clusters of 4 and 6 single victims per district, a quarter trapped, one
    slow fire). complex: the world of rescue-wildfire (two ignitions, fast spread) with half of the victims trapped and a
    group of 6 victims appearing unannounced at tick 25 in an inner area of every district."""
    base = ALL_MISSIONS[WORLDS[kind]]
    extra = {} if kind == "simple" else {"trapped_share": 0.5, "late_group": 6}
    fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(RescueConfig)}
    fields.update(name=f"span-{kind}-{n}", family="span", world=WORLDS[kind], n_drones=n, **extra)
    fields.update(over)
    return SpanConfig(**fields, districts=n // PER_DISTRICT, base_reach=base_reach, coord_floor=coord_floor)


def make_cfg(cfg: SpanConfig, design: str, engine, seed: int):
    from .fixes import ORGS as FIX_ORGS, VERSIONS as FIX_VERSIONS
    from .orgs import ORGS
    from .roost import ORGS as ROOST_ORGS, VERSIONS as ROOST_VERSIONS
    from .router import get_spec
    C = classes(cfg.districts)
    if design in ("solitary", "bee", "hierarchy", "flock", "broadcast", "board", "board-recent30"):   # board: round 39
        return C.Rescue(cfg, ORGS[design], engine, seed)
    if design in ROOST_VERSIONS:
        return C.Roost(cfg, ROOST_ORGS[design], engine, seed, ROOST_VERSIONS[design])
    if design in FIX_VERSIONS:
        return C.Fix(cfg, FIX_ORGS[design], engine, seed, FIX_VERSIONS[design])
    if design == "hierarchy2":
        return C.Real(cfg, _realtime.ORGS["hierarchy2"], engine, seed)
    if design.startswith("router"):
        return C.Router(cfg, engine, seed, get_spec(design))
    raise ValueError(design)


def make(world: str, n: int, design: str, engine, seed: int, base_reach: bool = True, coord_floor: int = 2000):
    return make_cfg(span_config(world, n, base_reach, coord_floor), design, engine, seed)
