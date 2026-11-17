"""[In the paper: coupled districts. Names: docs/name_mapping.md]

Coupled districts: worlds where local rules should lose (pre-registered in registrations/prereg_coupled_worlds.md).

The span-of-control worlds (rescueenv/span.py) tile independent copies of one district: one base and eight drones per
district, and each district's victims are its own. The work is separable, which favours local rules by construction.
This module adds one coupling parameter c in [0, 1) that makes districts depend on each other while the map, the
drones, their bases, the fire, the rubble, the number of victims, their sites, their sizes, their trapped flags and
their appearance ticks stay those of the span world:

  uneven demand  one district in four is a hotspot (32 drones, 2 x 2 districts: B1; 64 drones, 4 x 2 districts: B1 and
                 C2, so that every district touches a hotspot). Every other district (a donor) hands a fraction c of
                 its victims to its receiving hotspot: whole victim sites, chosen in a fixed random order of the
                 donor's sites, are moved to new positions inside the hotspot. Hotspots keep all their own sites. With
                 c = 0.75 a hotspot holds 3.25 times the victims of an untouched district and each donor a quarter, so
                 the eight drones of a hotspot cannot rescue its victims in time and drones must leave their own
                 district to help. c = 0 is the span world itself (no site moves; tests replay stored span episodes
                 exactly from the call cache).

Details (fixed in the pre-registration):
- Receiving hotspot of a donor: the hotspot nearest on the district grid (Chebyshev), ties to the hotspot in the same
  column, then to the lower index. 64 drones: A1, A2, B2 -> B1; C1, D1, D2 -> C2. 32 drones: A1, A2, B2 -> B1.
- Victims moved from donor k: T(c) = floor(c x V_k + 1/2) of its V_k victims (simple world V_k = 18: 5, 9, 14 at c =
  0.25, 0.5, 0.75; complex world V_k = 24 with the late group: 6, 12, 18). The moved sites are nested in c: the sites
  moved at c = 0.25 are also moved at c = 0.5 and 0.75 (with the same new positions). For each level of the ladder
  0.25, 0.5, 0.75 up to c, the donor's sites are scanned in the fixed order (a shuffle seeded by the donor's world name
  and the seed) and a site not yet moved is added when its victims fit into T(level) minus the victims already moved;
  every donor of the study's worlds reaches T exactly (tested).
- New positions: the standard rule of rescueenv/world.py make_sites inside the hotspot (cells relative to the hotspot's
  base, 4 to R - 1 cells from it; the late group 5 to INNER cells; at least 4 cells from every site already in the
  hotspot; not inside the hotspot's fire within its first ten ticks), drawn from one random stream per hotspot (seeded
  by its world name and the seed) in a fixed order (level, then donor index, then selection order). If 5,000 draws
  find no room, the spacing is relaxed to 3, then 2 cells (counted in the log; never needed in the study's cells,
  tested). A moved site keeps its id, group, victims, trapped flags and appearance tick; its rubble flag is read from
  the rubble map at the new position (rubble belongs to the place).

Nothing an agent reads changes with c except through the world itself: prompts, menus, radio, batteries and designs
are those of the span world (rescueenv/span.py classes(D), rescueenv/centre_plus.py, and the information-load study's
neighbour-only Mosaic, rescueenv/evo_regimes.py span_classes(D).Mosaic with relay = contact).

Log (result["coupled"]): c, the hotspots, every moved site [sid, donor, hotspot, victims, group, old position, new
position], victims / rescued / dead per district, rescue credits by (home district of the drone, district of the
site) (a drone's credit counts every victim it helped free, so a trapped victim gives two credits), and the share of
alive drone-ticks spent outside the drone's home district (from the trace, every second tick).
"""
from __future__ import annotations

import dataclasses
import math
import random
from dataclasses import dataclass

from natureswarm.natureenv.common import stable_seed

from . import span as RS
from .world import INNER, R, cheb

LEVELS = (0.25, 0.5, 0.75)
SIZES = [32, 64]
# hotspot district indices per number of districts (index = row x columns + column; rescueenv/span.py Geometry)
HOTSPOTS = {4: (1,), 8: (1, 6)}
SPACING = (4, 3, 2)                          # site spacing of make_sites, then the relaxed fallbacks
TRIES = 5000


@dataclass
class CoupledConfig(RS.SpanConfig):
    coupling: float = 0.0                    # c: fraction of each donor district's victims moved into its hotspot


def coupled_config(kind: str, n: int, c: float, base_reach: bool = True, coord_floor: int = 2000) -> CoupledConfig:
    """The span world (rescueenv/span.py span_config) with coupling c."""
    base = RS.span_config(kind, n, base_reach, coord_floor)
    fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(RS.SpanConfig)}
    return CoupledConfig(**fields, coupling=float(c))


# ----------------------------------------------------------------------------- the coupling
def hotspots(geo) -> tuple:
    if geo.D not in HOTSPOTS:
        raise ValueError(f"no hotspots defined for {geo.D} districts")
    return HOTSPOTS[geo.D]


def grid_pos(geo, k: int) -> tuple:
    return (k % geo.cols, k // geo.cols)


def receiver(geo, k: int) -> int:
    """The hotspot that receives donor k's victims (nearest on the district grid; ties: same column, lower index)."""
    hs = hotspots(geo)
    if k in hs:
        return k
    ck, rk = grid_pos(geo, k)

    def key(h):
        ch, rh = grid_pos(geo, h)
        return (max(abs(ch - ck), abs(rh - rk)), 0 if ch == ck else 1, h)
    return min(hs, key=key)


def target(c: float, v: int) -> int:
    return int(math.floor(c * v + 0.5))


def ladder(c: float) -> list:
    """The levels whose moves a world with coupling c contains, in order (c itself last)."""
    if c <= 0:
        return []
    return [x for x in LEVELS if x < c - 1e-12] + [float(c)]


def district_sites(m, k: int) -> list:
    return [s for s in m.sites if not s.fake and m.geo.district_of(s.pos) == k]


def _subsets(sizes: list, free: list, need: int):
    """Subsets of the positions `free` (ascending) whose sizes sum to `need`, in lexicographic order of their sorted
    position lists (depth first, including a position before leaving it out)."""
    def rec(i, left, cur):
        if left == 0:
            yield list(cur)
            return
        if i == len(free) or left < 0:
            return
        p = free[i]
        if sizes[p] <= left:
            cur.append(p)
            yield from rec(i + 1, left - sizes[p], cur)
            cur.pop()
        yield from rec(i + 1, left, cur)
    yield from rec(0, need, [])


def nested_plan(sizes: list, targets: list):
    """The first chain S1 c S2 c ... (positions in the fixed order) with sum(S_i) = targets[i] exactly: S1 first in
    lexicographic order among those that can be extended to every later target, then S2, and so on. Returns the
    additions per level, or None if no exact chain exists."""
    def rec(level, used, base):
        if level == len(targets):
            return []
        free = [p for p in range(len(sizes)) if p not in used]
        for add in _subsets(sizes, free, targets[level] - base):
            rest = rec(level + 1, used | set(add), targets[level])
            if rest is not None:
                return [add] + rest
        return None
    return rec(0, set(), 0)


def site_order(m, k: int) -> list:
    """Donor k's sites in their fixed random order (seeded by the donor's world name and the seed)."""
    order = list(district_sites(m, k))
    random.Random(stable_seed("couple-order", RS.district_world(m.cfg, k), m.seed)).shuffle(order)
    return order


def select(m, k: int, c: float) -> list:
    """[(level index, site)] of the sites donor k hands over at coupling c, in selection order. The plan is made for
    the whole registered ladder LEVELS (so the moves are nested in c and do not depend on the c at hand) and c takes
    its prefix; a c off the ladder is planned as LEVELS below it plus c."""
    order = site_order(m, k)
    sizes = [len(s.victims) for s in order]
    V = sum(sizes)
    levels = list(LEVELS) if any(abs(c - x) < 1e-12 for x in LEVELS) else ladder(c)
    plan = nested_plan(sizes, [target(x, V) for x in levels])
    if plan is None:                         # never in the study's cells (tested): skip-greedy, below the target
        plan, used, moved = [], set(), 0
        for x in levels:
            add = []
            for p, sz in enumerate(sizes):
                if p not in used and sz <= target(x, V) - moved:
                    add.append(p)
                    used.add(p)
                    moved += sz
            plan.append(add)
    out = []
    for li in range(len(ladder(c))):
        out += [(li, order[p]) for p in plan[li]]
    return out


def place_in(m, h: int, group: str, taken: list, rng: random.Random, log: dict) -> tuple:
    """A new position (relative to the base of hotspot h) by the rule of rescueenv/world.py make_sites."""
    bx, by = m.geo.bases[h]
    lo, hi = (5, INNER) if group == "late" else (4, R - 1)
    start = m.cfg.fire_start + 10
    for gap in SPACING:
        for _ in range(TRIES):
            p = (rng.randint(-R + 1, R - 1), rng.randint(-R + 1, R - 1))
            if not lo <= cheb(p, (0, 0)) <= hi or any(cheb(p, q) < gap for q in taken):
                continue
            if m.ign[bx + p[0] + R, by + p[1] + R] < start:
                continue
            if gap != SPACING[0]:
                log["relaxed"] += 1
            taken.append(p)
            return p
    raise RuntimeError(f"no room for a moved site in hotspot {h}")


def couple(m) -> dict:
    """Move the donors' sites into their hotspots (in place on m.sites); returns the log."""
    c, G = float(m.cfg.coupling), m.geo
    hs = hotspots(G) if c > 0 else ()
    log = {"c": c, "hotspots": list(hs), "moved": [], "relaxed": 0, "shortfall": 0}
    if c <= 0:
        return log
    if not c < 1:
        raise ValueError("coupling must lie in [0, 1)")
    picks = {k: select(m, k, c) for k in range(G.D) if k not in hs}
    for k, pk in picks.items():               # victims short of the target T(c) (0 in the study's cells; tested)
        V = sum(len(s.victims) for s in district_sites(m, k))
        log["shortfall"] += target(c, V) - sum(len(s.victims) for _, s in pk)
    for h in hs:
        bx, by = G.bases[h]
        taken = [(s.pos[0] - bx, s.pos[1] - by) for s in district_sites(m, h)]
        rng = random.Random(stable_seed("couple-place", RS.district_world(m.cfg, h), m.seed))
        donors = [k for k in range(G.D) if k not in hs and receiver(G, k) == h]
        for li in range(len(ladder(c))):
            for k in donors:
                for lj, s in picks[k]:
                    if lj != li:
                        continue
                    p = place_in(m, h, s.group, taken, rng, log)
                    old = s.pos
                    s.pos = (bx + p[0], by + p[1])
                    s.rubble = bool(m.rubble[s.pos[0] + R, s.pos[1] + R])
                    log["moved"].append([s.sid, k, h, len(s.victims), s.group, list(old), list(s.pos)])
    return log


class _Coupled:
    """Outermost mixin: moves the sites after the span world is built (nothing in any constructor reads site
    positions), logs rescue credits by district and adds result['coupled']. With c = 0 it changes nothing."""

    def __init__(self, cfg, org, engine, seed, *args):
        super().__init__(cfg, org, engine, seed, *args)
        self.couple_log = couple(self)
        self.credits = {}

    def work(self, t: int):
        before = [d.rescued for d in self.drones]
        super().work(t)
        P = RS.PER_DISTRICT
        for d, b in zip(self.drones, before):
            if d.rescued > b:
                key = (d.aid // P, self.geo.district_of(d.pos))
                self.credits[key] = self.credits.get(key, 0) + (d.rescued - b)

    def run(self) -> dict:
        res = super().run()
        G, P = self.geo, RS.PER_DISTRICT
        dist = []
        for k in range(G.D):
            vs = [self.victims[v] for s in self.sites if not s.fake and G.district_of(s.pos) == k for v in s.victims]
            dist.append([k, len(vs), sum(v.state == "rescued" for v in vs), sum(v.state == "dead" for v in vs)])
        away = alive = 0
        for frame in res.get("trace", []):
            for aid, (x, y, a) in enumerate(frame):
                if a:
                    alive += 1
                    away += int(G.district_of((x, y)) != aid // P)
        res["coupled"] = dict(self.couple_log, districts=dist,
                              credits=[[a, b, n] for (a, b), n in sorted(self.credits.items())],
                              away_share=(away / alive) if alive else 0.0)
        return res


# ----------------------------------------------------------------------------- the district-bound planner
def district_plan(m, view: dict, ready: list) -> dict:
    """centre-greedy-district (descriptive arm, no model): rescueenv/centre_plus.py greedy_plan with every pair and
    every search area restricted to the district the idle drone is in (the planner's analogue of a district-bound
    local rule). Deterministic."""
    from . import centre_plus as CP
    plan = {}
    for g in sorted({d["district"] for d in view["idle"]}):
        sub = dict(view, sites=[s for s in view["sites"] if s["district"] == g],
                   idle=[d for d in view["idle"] if d["district"] == g])
        rg = [o for o in ready if m.geo.district_of(o.pos) == g]
        geo = m.geo

        class _G:                                # the district's search areas only
            def __getattr__(self, k):
                return getattr(geo, k)

            @staticmethod
            def all_areas():
                return geo.district_areas(g)
        mm = _View(m, _G())
        plan.update(CP.greedy_plan(mm, sub, rg))
    return plan


class _View:
    def __init__(self, m, geo):
        self._m, self.geo = m, geo

    def __getattr__(self, k):
        return getattr(self._m, k)


class _DistrictGreedy:
    """centre-greedy-district: the greedy planner bound to each drone's district."""

    def coordinate(self, ready: list, t: int):
        from . import centre_plus as CP
        view = CP.base_view(self, ready)
        plan = district_plan(self, view, ready)
        menu, got = [], {}
        for o in ready:
            menu.append(plan[o.aid])
            got[o.aid] = len(menu)
        self.counts["coord_calls"] += 1
        cid = self.log_call(-1, t, len(ready), len(menu), len(view["sites"]), 0, 0)
        self.apply_orders(ready, menu, got, cid, t)


# ----------------------------------------------------------------------------- designs
RAW, TABLE, PLAN, DPLAN = "hierarchy", "centre-table", "centre-greedy", "centre-greedy-district"
THR, MNET = "threshold2-v2", "roost-v1"
DESIGNS_LLM = [RAW, TABLE, THR, "mosaic-11101-con-f0", MNET]
_CLASSES = {}


def contact_genome() -> dict:
    from . import evo_regimes as E
    return dict(E.NAMED["mosaic"], mos_relay="contact")


def contact_key() -> str:
    from . import evo_regimes as E
    return E.key(contact_genome())


MCON = "mosaic-11101-con-f0"                 # = contact_key() (tested)


def contact_spec():
    """The MosaicSpec of the information-load study's neighbour-only Mosaic (scripts/nc_info_load_run.py
    mosaic_spec('contact'))."""
    from . import evo_regimes as E
    r = E.relevant(contact_genome())
    return E.MosaicSpec(coverage=r["mos_coverage"], status=r["mos_status"], verify=r["mos_verify"],
                        pairing=r["mos_pairing"], majority=r["mos_majority"], relay=r["mos_relay"], fade=r["mos_fade"])


def district_greedy_class(D: int):
    from . import centre_plus as CP
    key = ("district-greedy", D)
    if key not in _CLASSES:
        _CLASSES[key] = type("CentreGreedyDistrict", (_DistrictGreedy, CP.classes(D)[PLAN]), {})
    return _CLASSES[key]


def coupled_class(base):
    if base not in _CLASSES:
        _CLASSES[base] = type("Coupled" + base.__name__, (_Coupled, base), {})
    return _CLASSES[base]


def make_cfg(cfg: CoupledConfig, design: str, engine, seed: int):
    """An episode of `design` in the coupled world cfg, through the class of the study that ran it at c = 0."""
    from . import centre_plus as CP
    from . import evo_regimes as E
    from .fixes import ORGS as FIX_ORGS, VERSIONS as FIX_VERSIONS
    from .orgs import ORGS, RescueOrg
    from .roost import ORGS as ROOST_ORGS, VERSIONS as ROOST_VERSIONS
    D = cfg.districts
    C = RS.classes(D)
    if design in ("hierarchy", "solitary", "bee"):
        return coupled_class(C.Rescue)(cfg, ORGS[design], engine, seed)
    if design in ROOST_VERSIONS:
        return coupled_class(C.Roost)(cfg, ROOST_ORGS[design], engine, seed, ROOST_VERSIONS[design])
    if design in FIX_VERSIONS:
        return coupled_class(C.Fix)(cfg, FIX_ORGS[design], engine, seed, FIX_VERSIONS[design])
    if design in CP.DESIGNS:
        return coupled_class(CP.classes(D)[design])(cfg, CP.ORGS[design], engine, seed)
    if design == DPLAN:
        return coupled_class(district_greedy_class(D))(cfg, CP.ORGS[PLAN], engine, seed)
    if design == MCON:
        S = E.span_classes(D)
        return coupled_class(S.Mosaic)(cfg, RescueOrg(MCON, "roost"), engine, seed, contact_spec())
    raise ValueError(design)


def make(world: str, n: int, design: str, engine, seed: int, c: float = 0.0, base_reach: bool = True,
         coord_floor: int = 2000):
    return make_cfg(coupled_config(world, n, c, base_reach, coord_floor), design, engine, seed)


# ----------------------------------------------------------------------------- world names of the runner
def world_name(kind: str, c: float) -> str:
    """'simple-c25' for (simple, 0.25): the world field of the runner's jobs (the cell directory 'simple-c25-64')."""
    return f"{kind}-c{int(round(100 * c))}"


def parse_world(w: str) -> tuple:
    kind, cc = w.rsplit("-c", 1)
    if kind not in RS.WORLDS:
        raise ValueError(w)
    return kind, int(cc) / 100.0
