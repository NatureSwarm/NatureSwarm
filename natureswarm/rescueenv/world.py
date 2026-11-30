"""The disaster area: grid geometry, search areas, rubble, victim sites, the fire timeline and place names.

Coordinates are cells relative to the base station: x grows to the east, y to the north, both in [-R, R].
Everything random is drawn from seeds that depend only on the mission and the episode seed, so every
organization and model meets the same victims, rubble and fire at the same seed.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from natureswarm.natureenv.common import COMPASS8, bearing, compass8, stable_seed

R = 17                       # half-width of the map: cells -R..R in each direction
SIZE = 2 * R + 1             # 35 x 35 cells
INNER = 10                   # inner ring: Chebyshev distance 2..INNER from base; outer ring beyond
NEVER = 10 ** 6              # ignition tick of a cell the fire never reaches
BURN = 14                    # ticks a cell burns before it is burnt out (passable, no longer spreading)

AREAS = [f"{ring} {sec}" for ring in ("inner", "outer") for sec in COMPASS8]


def cheb(a, b) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def eucl(a, b) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def inside(p) -> bool:
    return -R <= p[0] <= R and -R <= p[1] <= R


def on_base(p) -> bool:
    return cheb(p, (0, 0)) <= 1


def ix(p) -> tuple:
    """numpy index of a cell."""
    return p[0] + R, p[1] + R


def area_of(p) -> int:
    """Search area of a cell (0-7 inner ring by compass sector, 8-15 outer ring), -1 for the base pad."""
    d = max(abs(p[0]), abs(p[1]))
    if d <= 1:
        return -1
    sec = int(((bearing(p[0], p[1]) + 22.5) // 45) % 8)
    return (0 if d <= INNER else 8) + sec


CELLS = [(x, y) for x in range(-R, R + 1) for y in range(-R, R + 1)]
X, Y = np.meshgrid(np.arange(-R, R + 1), np.arange(-R, R + 1), indexing="ij")   # X[i, j] = i - R, Y[i, j] = j - R
AREA_MASK = np.zeros((16, SIZE, SIZE), bool)
for _c in CELLS:
    _a = area_of(_c)
    if _a >= 0:
        AREA_MASK[(_a,) + ix(_c)] = True
SEARCH_MASK = AREA_MASK.any(axis=0)                 # every cell except the 3 x 3 base pad
N_SEARCH = int(SEARCH_MASK.sum())
AREA_SIZE = [int(AREA_MASK[a].sum()) for a in range(16)]
AREA_CENTRE = [(float(X[AREA_MASK[a]].mean()), float(Y[AREA_MASK[a]].mean())) for a in range(16)]


def place(p) -> str:
    """Absolute place name shared by all drones: '8 east, 3 south of base'."""
    return f"{abs(p[0])} {'east' if p[0] >= 0 else 'west'}, {abs(p[1])} {'north' if p[1] >= 0 else 'south'} of base"


def rel(frm, to) -> str:
    d = cheb(frm, to)
    if d == 0:
        return "where you are"
    return f"{d} cells {compass8(bearing(to[0] - frm[0], to[1] - frm[1]))} of you"


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    """Cells within Chebyshev distance r of a True cell."""
    out = mask.copy()
    for _ in range(r):
        m = out.copy()
        m[1:, :] |= out[:-1, :]
        m[:-1, :] |= out[1:, :]
        out = m.copy()
        m[:, 1:] |= out[:, :-1]
        m[:, :-1] |= out[:, 1:]
        out = m
    return out


def neighbour_count(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask.astype(np.int16), 1)
    n = np.zeros(mask.shape, np.int16)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                n += p[1 + dx:1 + dx + SIZE, 1 + dy:1 + dy + SIZE]
    return n


# ----------------------------------------------------------------------------- truth: victims, sites, rubble, fire
@dataclass
class Victim:
    vid: int
    sid: int
    trapped: bool
    appears: int = 0
    state: str = "waiting"       # waiting | rescued | dead
    tick: int = -1               # tick of rescue or death
    progress: int = 0            # ticks of work done on it


@dataclass
class Site:
    sid: int
    pos: tuple
    group: str                   # cluster | single | late
    appears: int = 0
    rubble: bool = False
    victims: list = field(default_factory=list)      # victim ids
    fake: int = 0                # phantom site: victims a faulty sensor reports there (it holds none)


def world_name(cfg) -> str:
    """Name that seeds the world (rubble, fire, victim sites): a mission can reuse another mission's world."""
    return cfg.world or cfg.name


def make_rubble(name: str, seed: int) -> np.ndarray:
    """Collapsed buildings: rectangles of rubble over roughly a third of the map (lowers the chance of spotting
    a victim). The base pad and its ring stay clear."""
    rng = random.Random(stable_seed("rubble", name, seed))
    rub = np.zeros((SIZE, SIZE), bool)
    while rub.mean() < 0.33:
        w, h = rng.randint(2, 5), rng.randint(2, 5)
        x0, y0 = rng.randint(-R, R - w + 1), rng.randint(-R, R - h + 1)
        rub[x0 + R:x0 + R + w, y0 + R:y0 + R + h] = True
    rub[R - 2:R + 3, R - 2:R + 3] = False
    return rub


def fire_timeline(cfg, seed: int) -> np.ndarray:
    """Ignition tick of every cell (NEVER if the fire never reaches it). A cell burns for BURN ticks; each tick a
    burning cell ignites each of its 8 neighbours with probability cfg.fire_p. The base pad never burns. The fire
    does not depend on what the drones do."""
    ign = np.full((SIZE, SIZE), NEVER, np.int64)
    if cfg.fire_ignitions <= 0:
        return ign
    rng = random.Random(stable_seed("ignite", world_name(cfg), seed))
    nrng = np.random.default_rng(stable_seed("spread", world_name(cfg), seed))
    secs = rng.sample(range(8), cfg.fire_ignitions)
    for sec in secs:
        cells = [c for c in CELLS if area_of(c) == 8 + sec and cheb(c, (0, 0)) >= 12]
        ign[ix(rng.choice(cells))] = cfg.fire_start
    base = np.zeros((SIZE, SIZE), bool)
    base[R - 1:R + 2, R - 1:R + 2] = True
    for t in range(cfg.fire_start, cfg.ticks + 2):
        burning = (ign <= t) & (ign + BURN > t)
        k = neighbour_count(burning)
        p = 1.0 - (1.0 - cfg.fire_p) ** k
        draw = nrng.random((SIZE, SIZE))
        new = (ign == NEVER) & (k > 0) & (draw < p) & ~base
        ign[new] = t + 1
    return ign


SITE_SPACING = 4    # least Chebyshev distance between victim sites (the shared-area study's 64-drone worlds use 3)


def make_sites(cfg, seed: int, ign: np.ndarray, rubble: np.ndarray):
    """Victim sites: clusters of several victims and single victims, spread over the map at least 4 cells apart
    and at least 4 cells from base; no site starts inside the fire's first ten ticks. A share of the victims is
    trapped (needs two drones at once). A late group appears unannounced at cfg.late_tick in an inner area."""
    rng = random.Random(stable_seed("sites", world_name(cfg), seed))
    taken: list = []

    def spot(lo: int, hi: int):
        for _ in range(5000):
            p = (rng.randint(-R + 1, R - 1), rng.randint(-R + 1, R - 1))
            if not lo <= cheb(p, (0, 0)) <= hi or any(cheb(p, q) < SITE_SPACING for q in taken):
                continue
            if ign[ix(p)] < cfg.fire_start + 10:
                continue
            taken.append(p)
            return p
        raise RuntimeError("no room for a site")

    sites, victims = [], []
    groups = [("cluster", n, 0) for n in cfg.clusters] + [("single", 1, 0)] * cfg.singles
    if cfg.late_group:
        groups.append(("late", cfg.late_group, cfg.late_tick))
    for group, n, appears in groups:
        p = spot(5, INNER) if group == "late" else spot(4, R - 1)
        s = Site(len(sites), p, group, appears, bool(rubble[ix(p)]))
        for _ in range(n):
            v = Victim(len(victims), s.sid, False, appears)
            victims.append(v)
            s.victims.append(v.vid)
        sites.append(s)
    n_trapped = int(round(cfg.trapped_share * len(victims)))
    for vid in rng.sample(range(len(victims)), n_trapped):
        victims[vid].trapped = True
    return sites, victims


def make_phantoms(cfg, seed: int, ign: np.ndarray, rubble: np.ndarray, sites: list) -> list:
    """Phantom sites for the misinformation mission: places where faulty sensors report victims who do not exist.
    They hold no victims, lie at least 4 cells from every real site and from each other, 4 to R-1 cells from base,
    outside the fire's first ten ticks, and are drawn from their own seed so that the real world is unchanged."""
    if cfg.phantoms <= 0:
        return []
    rng = random.Random(stable_seed("phantoms", world_name(cfg), seed))
    taken = [s.pos for s in sites]
    out = []
    for i in range(cfg.phantoms):
        for _ in range(5000):
            p = (rng.randint(-R + 1, R - 1), rng.randint(-R + 1, R - 1))
            if not 4 <= cheb(p, (0, 0)) <= R - 1 or any(cheb(p, q) < 4 for q in taken):
                continue
            if ign[ix(p)] < cfg.fire_start + 10:
                continue
            break
        else:
            raise RuntimeError("no room for a phantom site")
        taken.append(p)
        out.append(Site(len(sites) + i, p, "phantom", 0, bool(rubble[ix(p)]), [], cfg.phantom_count))
    return out


def faulty_drones(cfg, seed: int) -> set:
    """Drones with faulty sensors (misinformation mission), drawn per seed and the same for every organization."""
    if cfg.faulty <= 0:
        return set()
    return set(random.Random(stable_seed("faulty", world_name(cfg), seed)).sample(range(cfg.n_drones), cfg.faulty))
