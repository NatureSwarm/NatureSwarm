"""[In the paper: district worlds with 256 to 1,024 drones and the three-level coordinator. Names: docs/name_mapping.md]

Larger span worlds and real-time span classes for the frontier-span study (registrations/prereg_frontier_span.md).

1. Larger span worlds. rescueenv/span.py defines the district layouts for 1 to 16 districts (8 to 128 drones). This
   module adds the layouts of 32, 64 and 128 districts (256, 512 and 1,024 drones), continuing the doubling pattern of
   span.py (columns x rows: 32 = 8 x 4, 64 = 8 x 8, 128 = 16 x 8), to span.LAYOUT. Nothing else of span.py changes: each
   district is a copy of the standard 35 x 35 world with its own base and eight drones, district names run A-P (west to
   east) and 1-8 (south to north), and every design, prompt, menu and reply-budget rule is span.py's. The layouts of 1 to
   16 districts are untouched, so the stored span episodes are unaffected (tests replay them).

2. Real-time span classes (latency only). rescueenv/realtime.py makes every language-model call occupy simulated time
   (natureenv/realtime.py call_seconds and to_ticks; ticks of 10 s). span.py runs only the two-level coordinator through
   those classes, and only without constraints. rt_classes(D) builds, for the D-district world:
     Coord  the raw-report coordinator (design hierarchy): one process, one call at a time; idle drones hover until its
            orders arrive (the coordinator's prompt is span.py's coordinate() text, byte for byte; the call's simulated
            latency decides when the orders leave the base);
     Fix    threshold2 (threshold2-v2): each drone's decision takes its own simulated time (rescueenv/realtime.py
            decide_inner; the drone hovers while it thinks).
   With latency off (Constraints IDEAL), or with a latency of zero ticks, both reproduce span.py's turn-based episodes
   exactly (tests/test_frontier_span.py). The mesh radio is not used: the span worlds' base station network reaches
   every drone (base_reach), so the real-time arm isolates the time a centre needs to read and write from radio limits.
"""
from __future__ import annotations

import functools
import random
import sys
from types import SimpleNamespace

from natureswarm.natureenv.common import FORMAT_RULES, Decision, parse_orders, stable_seed  # noqa: F401
from natureswarm.natureenv.realtime import IDEAL, Constraints, to_ticks  # noqa: F401

from . import realtime as _realtime
from . import span as RS
from .mission import Know, reason_code  # noqa: F401
from .world import AREAS, SEARCH_MASK, area_of, on_base, place  # noqa: F401  (patched per geometry when cloned)

LARGE_LAYOUT = {32: (8, 4), 64: (8, 8), 128: (16, 8)}
NEW_SIZES = [256, 512, 1024]
RT_DESIGNS = ("hierarchy", "threshold2-v2")


def install() -> None:
    """Add the 32-, 64- and 128-district layouts to rescueenv/span.py LAYOUT (idempotent; existing keys untouched)."""
    for k, v in LARGE_LAYOUT.items():
        if RS.LAYOUT.setdefault(k, v) != v:
            raise AssertionError(f"span.LAYOUT[{k}] is already {RS.LAYOUT[k]}, not {v}")


install()


# ----------------------------------------------------------------------------- real-time mixin (cloned per geometry)
class _SpanRT:
    """The realistic-constraint layer (rescueenv/realtime.py _Real) on the D-district map with the base network reaching
    every drone. Only latency is used (Constraints with network = False)."""

    def __init__(self, cfg, org, engine, seed, *args, constraints=IDEAL):
        super().__init__(cfg, org, engine, seed, *args)
        if constraints.network:
            raise ValueError("the frontier-span real-time arm uses latency only (the base network reaches every drone)")
        self._rt_init(constraints)
        if org.kind not in ("hierarchy", "threshold"):
            raise ValueError(f"design {org.name} is not part of the real-time arm")

    search_mask = RS._SpanReal.__dict__["search_mask"]
    drone_lines = RS._SpanReal.drone_lines
    queue_orders = RS._SpanReal.queue_orders
    apply_order = RS._SpanReal.apply_order

    def coord_call(self, view: dict, ready: list, t: int, _):
        """span.py's coordinator call (rescueenv/span.py _SpanMission.coordinate: the same prompt, menu, order rules and
        reply budget) on the live state, whose orders leave the base after the call's simulated latency."""
        G = GEO
        ready_d = [self.drones[a] for a in ready]
        rng = random.Random(stable_seed(self.seed, t, "coord-order"))
        lines = []
        for o in self.drones:
            if o.alive and self.connected[o.aid]:
                lines.append(f"- drone {o.aid}: {G.here(o.pos)}, battery {int(o.battery)} "
                             f"ticks, {'idle, awaiting orders' if o in ready_d else self.status(o)}")
            elif o.aid in self.last_report:
                tk, pos, st, b = self.last_report[o.aid]
                if self.cfg.base_reach:
                    lines.append(f"- drone {o.aid}: lost contact at tick {tk} (last report: {G.here(pos)}, {st})")
                else:
                    lines.append(f"- drone {o.aid}: out of radio range since tick {tk} (last report: "
                                 f"{G.here(pos)}, {st})")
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
        cov = ", ".join(f"{AREAS[a]} {self.seen_pct(self.board_seen, a)}%" for a in G.all_areas())
        areas = []
        for g in range(G.D):
            loc = G.district_areas(g)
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
                + "\nIdle drones awaiting orders: " + ", ".join(str(o.aid) for o in ready_d) + ".\n"
                + "Options for every idle drone (the same numbers for all drones):\n"
                + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(menu))
                + "\n\nAssign every idle drone one option.\n" + FORMAT_RULES.replace("each on its own line", "one per drone")
                + "\n" + "\n".join(f"DRONE {o.aid}: <option number>" for o in ready_d))
        dec = Decision(-1, t, self.coord_system(), body, len(menu), (), default=1)
        keep = self.engine.max_output_tokens
        self.engine.max_output_tokens = max(keep, 600, 40 * len(ready_d))
        if self.cfg.coord_floor:
            self.engine.max_output_tokens = max(self.engine.max_output_tokens, self.cfg.coord_floor + 40 * len(ready_d))
        self.engine.run([dec])
        self.engine.max_output_tokens = keep
        self.counts["coord_calls"] += 1
        D = to_ticks(getattr(dec, "seconds", 0.0), self.c, self.seed, self.cfg.name, self.org.name, -1, t) \
            if self.c.latency else 0
        self.queue_orders(dec, menu, ready, view, t, D)
        return D


@functools.lru_cache(maxsize=None)
def rt_classes(D: int) -> SimpleNamespace:
    """Coord (raw-report coordinator) and Fix (threshold2) of the D-district world with the real-time layer."""
    C = RS.classes(D)
    P = C.geo.patch()
    me = sys.modules[__name__]
    gs = RS._glob(me, P)
    rp = dict(P, RescueMission=C.Base)
    if D > 1:
        rp["GROUP"] = RS.PER_DISTRICT
    Real0 = RS.clone_class(_realtime._Real, (C.Base,), RS._glob(_realtime, rp))
    CoordB = RS.clone_class(_SpanRT, (Real0,), gs, "SpanRTCoordBase")
    Coord = RS.clone_class(RS._SpanText, (CoordB,), RS._glob(RS, P), "SpanRTCoord")
    Fix0 = next(c for c in C.all if c.__name__ == "FixRescue")
    RealF = RS.clone_class(_realtime._Real, (Fix0,), RS._glob(_realtime, rp))
    FixB = RS.clone_class(_SpanRT, (RealF,), gs, "SpanRTFixBase")
    Fix = RS.clone_class(RS._SpanText, (FixB,), RS._glob(RS, P), "SpanRTFix")
    return SimpleNamespace(geo=C.geo, Coord=Coord, Fix=Fix, all=[Real0, CoordB, Coord, RealF, FixB, Fix])


def make_rt(world: str, n: int, design: str, engine, seed: int, constraints: Constraints = IDEAL,
            base_reach: bool = True, coord_floor: int = 2000):
    """A span world (rescueenv/span.py span_config) with the real-time layer: design hierarchy or threshold2-v2."""
    from .fixes import ORGS as FIX_ORGS, VERSIONS as FIX_VERSIONS
    from .orgs import ORGS
    cfg = RS.span_config(world, n, base_reach, coord_floor)
    C = rt_classes(cfg.districts)
    if design == "hierarchy":
        return C.Coord(cfg, ORGS["hierarchy"], engine, seed, constraints=constraints)
    if design == "threshold2-v2":
        return C.Fix(cfg, FIX_ORGS[design], engine, seed, FIX_VERSIONS[design], constraints=constraints)
    raise ValueError(f"design {design} is not part of the real-time arm")


# ----------------------------------------------------------------------------- the scaled hierarchy: three levels
THREE = "hierarchy3"
CLUSTER_COLS, CLUSTER_ROWS = 4, 2      # a cluster is a block of 4 x 2 districts (8 districts, 64 drones)


def cluster_of(k: int, geo) -> int:
    """Cluster of district k: blocks of 4 columns x 2 rows of districts, numbered row by row from the south-west."""
    c, r = k % geo.cols, k // geo.cols
    per_row = -(-geo.cols // CLUSTER_COLS)
    return (r // CLUSTER_ROWS) * per_row + c // CLUSTER_COLS


def clusters(geo) -> list:
    """[[districts of cluster 0], [districts of cluster 1], ...]."""
    out = {}
    for k in range(geo.D):
        out.setdefault(cluster_of(k, geo), []).append(k)
    return [out[c] for c in sorted(out)]


class _Span3:
    """The three-level coordinator, built on span.py's two-level code path (_SpanReal on rescueenv/realtime.py _Real):
    group coordinators per district (span.py's group prompt and orders, reporting to their cluster coordinator), a
    cluster coordinator per block of 4 x 2 districts that reads its groups' recommendations and gives each group one site
    to prioritize, and a top coordinator that reads the clusters' recommendations and gives each cluster one site to
    prioritize. Every coordinator has at most 8 drones, 8 groups or N / 64 clusters as direct reports. One cycle (every
    coord_every ticks): the group calls (in parallel), then the cluster calls (in parallel), then the top call; the
    priorities reach the next cycle's prompts."""

    def h2_system(self) -> str:
        s = super().h2_system()
        return RS._sub(s, "; a top coordinator reads the groups' recommendations and asks each group to give priority to "
                          "one victim site.",
                       "; a cluster coordinator reads the recommendations of the groups of its cluster of eight districts "
                       "and asks each group to give priority to one victim site, and a top coordinator does the same for "
                       "the clusters.")

    def _coord_h2(self, view: dict, ready: list, t: int) -> int:
        G, n = GEO, self.cfg.n_drones
        cl = clusters(G)
        C = len(cl)
        if not hasattr(self, "cfocus"):
            self.cfocus, self.h3_log = {}, []
        sites, slines = self.site_lines(view, t)
        line_of = dict(zip(sites, slines))
        decs, metas = [], []
        for g in range(G.D):
            members = [o for o in self.drones if o.aid // RS.PER_DISTRICT == g]
            rg = [a for a in ready if a // RS.PER_DISTRICT == g]
            if not rg:
                continue
            loc = [sid for sid in sites if G.district_of(self.board[sid].pos) == g]
            focus = ""
            fs = self.focus.get(g)
            if fs is not None and fs in self.board and self.board[fs].waiting > 0:
                focus = f"Your cluster coordinator asks your group to give priority to the site {place(self.board[fs].pos)}.\n"
                if fs not in loc:
                    loc = loc + [fs]
            areas = G.district_areas(g)
            rng = random.Random(stable_seed(self.seed, t, g, "coord-order"))
            rng.shuffle(areas)
            menu = [("search", a, f"Search the {AREAS[a]} area") for a in areas]
            places = [("site", (sid, self.board[sid].pos, "base"),
                       f"Go to the site {place(self.board[sid].pos)} and rescue the victims there") for sid in loc]
            rng.shuffle(places)
            menu += places
            menu.append(("relay", None, f"Hold position as a radio relay for {self.cfg.relay_ticks} ticks"))
            menu.append(("return", None, "Return to base to recharge (at base: wait 2 ticks)"))
            cov = ", ".join(f"{AREAS[a]} {self.seen_pct(self.board_seen, a)}%" for a in G.district_areas(g))
            sl = [line_of[x] for x in sorted(loc, key=lambda x: (self.board[x].tick, x))]
            body = (f"Tick {t} of {self.cfg.ticks}. You coordinate group {g + 1} of {G.D}: the {len(members)} drones based "
                    f"in district {G.names[g]}, of the team's {n} drones; your group belongs to cluster "
                    f"{cluster_of(g, G) + 1} of {C}.\n{self.district_fire(g)}Drones of your group:\n"
                    + "\n".join(self.drone_lines(view, rg, members, t))
                    + f"\nVictim sites reported to base in district {G.names[g]}"
                    + (" and your cluster coordinator's priority site" if focus and G.district_of(self.board[fs].pos) != g
                       else "") + ":\n"
                    + ("\n".join(sl) if sl else "none")
                    + f"\nArea coverage known to base in district {G.names[g]}: {cov}.\n" + focus
                    + "\nIdle drones of your group awaiting orders: " + ", ".join(str(a) for a in rg) + ".\n"
                    + "Options for every idle drone (the same numbers for all drones):\n"
                    + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(menu))
                    + "\n\nAssign every idle drone of your group one option. Then recommend to your cluster coordinator "
                      "the victim site that most needs more drones, by its option number (0 if there is none).\n"
                    + FORMAT_RULES.replace("each on its own line", "one per drone") + "\n"
                    + "\n".join(f"DRONE {a}: <option number>" for a in rg) + "\nRECOMMEND: <option number of a site, or 0>")
            decs.append(Decision(-2 - g, t, self.h2_system(), body, len(menu), (), default=1))
            metas.append((g, members, rg, menu))
        recs = {}
        if decs:
            keep = self.engine.max_output_tokens
            self.engine.max_output_tokens = max(keep, 600, 40 * max(len(m[2]) for m in metas))
            self.engine.run(decs)
            self.engine.max_output_tokens = keep
            self.counts["coord_calls"] += len(decs)
            for (g, members, rg, menu), dec in zip(metas, decs):
                self.queue_orders(dec, menu, rg, view, t, 0)
                r = dec.out.get("recommend") if self.engine.policy is not None else _realtime._num("RECOMMEND", dec.raw)
                r = int(r or 0)
                recs[g] = menu[r - 1][1][0] if 1 <= r <= len(menu) and menu[r - 1][0] == "site" else None
        crec = self.cluster_calls(cl, recs, view, t, n)
        self.top3_call(cl, crec, view, t, n)
        self.h3_log.append([t, {g: (-1 if x is None else x) for g, x in recs.items()},
                            {g: x for g, x in self.focus.items()},
                            {c: (-1 if x is None else x) for c, x in crec.items()}, dict(self.cfocus)])
        return 0

    def _site_menu_lines(self, menu: list, view: dict) -> list:
        out = []
        for i, sid in enumerate(menu):
            k = self.board[sid]
            h = sum(1 for v in view.values() if v.get("sid") == sid and v["live"])
            out.append(f"{i + 1}. The site {place(k.pos)}: {self.counts_text(k.normal, k.trapped)} (reported at tick "
                       f"{k.tick}); {h} drone{'s' if h != 1 else ''} heading there or working there{self.fire_note(k.pos)}")
        return out

    def cluster_fire(self, ds: list) -> str:
        if self.cfg.fire_ignitions <= 0:
            return ""
        loc = [a for a in self.burning_areas() if a // 16 in ds]
        return ("Fire: burning in the " + ", ".join(AREAS[a] for a in loc) + " area" + ("s" if len(loc) > 1 else "")
                + ".\n") if loc else "Fire: nothing is burning in your cluster's districts now.\n"

    def cluster_name(self, ds: list) -> str:
        return f"districts {GEO.names[min(ds)]}-{GEO.names[max(ds)]}"

    def cluster_calls(self, cl: list, recs: dict, view: dict, t: int, n: int) -> dict:
        """One call per cluster whose groups called this cycle and that has a site to prioritize: GROUP priorities and a
        RECOMMEND for the top coordinator."""
        C = len(cl)
        decs, metas = [], []
        for c, ds in enumerate(cl):
            gs = [g for g in ds if g in recs]
            if not gs:
                continue
            menu = sorted((sid for sid, k in self.board.items() if k.waiting > 0 and GEO.district_of(k.pos) in ds),
                          key=lambda x: (self.board[x].tick, x))
            fs = self.cfocus.get(c)
            focus = ""
            if fs is not None and fs in self.board and self.board[fs].waiting > 0:
                focus = f"The top coordinator asks your cluster to give priority to the site {place(self.board[fs].pos)}.\n"
                if fs not in menu:
                    menu = menu + [fs]
            if not menu:
                continue
            lines = [f"- group {g + 1} (district {GEO.names[g]}, {RS.PER_DISTRICT} drones): its coordinator recommends "
                     + (f"the site {place(self.board[recs[g]].pos)}" if recs[g] is not None else "no site") for g in gs]
            body = (f"Tick {t} of {self.cfg.ticks}. You are the coordinator of cluster {c + 1} of {C}: the {len(ds)} groups "
                    f"of drones based in {self.cluster_name(ds)}, {RS.PER_DISTRICT * len(ds)} of the team's {n} drones; "
                    f"each group has its own coordinator at base, and a top coordinator coordinates the {C} clusters.\n"
                    + self.cluster_fire(ds) + "Recommendations of your group coordinators that assigned drones now:\n"
                    + "\n".join(lines) + "\n" + focus
                    + "\nVictim sites reported to base in your cluster's districts"
                    + (" and the top coordinator's priority site" if focus and GEO.district_of(self.board[fs].pos) not in ds
                       else "") + ":\n" + "\n".join(self._site_menu_lines(menu, view))
                    + "\n\nGive every group of your cluster one victim site to prioritize (0 for none). Then recommend to "
                      "the top coordinator the victim site of your cluster that most needs more drones (0 if there is "
                      "none).\n" + FORMAT_RULES.replace("each on its own line", "one per group") + "\n"
                    + "\n".join(f"GROUP {g + 1}: <option number, or 0>" for g in ds)
                    + "\nRECOMMEND: <option number of a site, or 0>")
            decs.append(Decision(-1000 - c, t, CLUSTER_SYSTEM, body, len(menu), (), default=0))
            metas.append((c, ds, menu, len(body)))
        out = {}
        if not decs:
            return out
        keep = self.engine.max_output_tokens
        self.engine.max_output_tokens = max(keep, 600)
        self.engine.run(decs)
        self.engine.max_output_tokens = keep
        self.counts["coord_calls"] += len(decs)
        for (c, ds, menu, chars), dec in zip(metas, decs):
            if self.engine.policy is not None:
                got = {g + 1: dec.out.get(f"group{g + 1}") for g in ds}
                r = dec.out.get("recommend")
            else:
                got = parse_orders(dec.raw, "GROUP", [g + 1 for g in ds])
                r = _realtime._num("RECOMMEND", dec.raw)
            for g in ds:
                k = got.get(g + 1) or 0
                if 1 <= k <= len(menu):
                    self.focus[g] = menu[k - 1]
                else:
                    self.focus.pop(g, None)
            r = int(r or 0)
            out[c] = menu[r - 1] if 1 <= r <= len(menu) else None
            self.log_call(dec.agent, t, 0, len(menu), len(menu), 0, chars + len(dec.system))
        return out

    def top3_call(self, cl: list, crec: dict, view: dict, t: int, n: int):
        """The top coordinator: reads the clusters' recommendations and gives every cluster one site to prioritize."""
        C = len(cl)
        menu = []
        for c in sorted(crec):
            if crec[c] is not None and crec[c] not in menu and self.board[crec[c]].waiting > 0:
                menu.append(crec[c])
        if not menu:
            return
        lines = [f"- cluster {c + 1} ({self.cluster_name(cl[c])}, {RS.PER_DISTRICT * len(cl[c])} drones): its coordinator "
                 "recommends " + (f"the site {place(self.board[crec[c]].pos)}" if crec[c] is not None else "no site")
                 for c in sorted(crec)]
        body = (f"Tick {t} of {self.cfg.ticks}. You are the top coordinator of {n} search-and-rescue drones in {C} clusters "
                f"of about {RS.PER_DISTRICT * CLUSTER_COLS * CLUSTER_ROWS} drones (eight districts each), each cluster with "
                "its own coordinator at base.\nRecommendations of the cluster coordinators that gave priorities now:\n"
                + "\n".join(lines) + "\n\nVictim sites recommended by the cluster coordinators:\n"
                + "\n".join(self._site_menu_lines(menu, view))
                + "\n\nGive every cluster one victim site to prioritize (0 for none).\n"
                + FORMAT_RULES.replace("each on its own line", "one per cluster") + "\n"
                + "\n".join(f"CLUSTER {c + 1}: <option number, or 0>" for c in range(C)))
        dec = Decision(-1, t, TOP_SYSTEM, body, len(menu), (), default=0)
        keep = self.engine.max_output_tokens
        self.engine.max_output_tokens = max(keep, 600)
        self.engine.run([dec])
        self.engine.max_output_tokens = keep
        self.counts["coord_calls"] += 1
        if self.engine.policy is not None:
            got = {c + 1: dec.out.get(f"cluster{c + 1}") for c in range(C)}
        else:
            got = parse_orders(dec.raw, "CLUSTER", list(range(1, C + 1)))
        for c in range(C):
            k = got.get(c + 1) or 0
            if 1 <= k <= len(menu):
                self.cfocus[c] = menu[k - 1]
            else:
                self.cfocus.pop(c, None)
        self.log_call(-1, t, 0, len(menu), len(menu), 0, len(body) + len(dec.system))

    def run(self) -> dict:
        res = super().run()
        res["h3_log"] = getattr(self, "h3_log", [])
        res["clusters"] = clusters(GEO)
        return res


CLUSTER_SYSTEM = ("You are a cluster coordinator of a team of search-and-rescue drones after an earthquake. The goal is to "
                  "rescue as many victims as possible, as early as possible.")
TOP_SYSTEM = ("You are the top coordinator of a team of search-and-rescue drones after an earthquake. The goal is to rescue "
              "as many victims as possible, as early as possible.")


@functools.lru_cache(maxsize=None)
def h3_classes(D: int) -> SimpleNamespace:
    """The three-level coordinator of the D-district world: span.py's two-level classes with the _Span3 mixin."""
    C = RS.classes(D)
    P = C.geo.patch()
    me = sys.modules[__name__]
    RealB = next(c for c in C.all if c.__name__ == "SpanRealBase")
    H3B = RS.clone_class(_Span3, (RealB,), RS._glob(me, P), "SpanH3Base")
    H3 = RS.clone_class(RS._SpanText, (H3B,), RS._glob(RS, P), "SpanH3")
    return SimpleNamespace(geo=C.geo, H3=H3, all=[H3B, H3])


def make_h3(world: str, n: int, engine, seed: int, base_reach: bool = True, coord_floor: int = 2000):
    from .orgs import RescueOrg
    cfg = RS.span_config(world, n, base_reach, coord_floor)
    return h3_classes(cfg.districts).H3(cfg, RescueOrg(THREE, "hierarchy2"), engine, seed)


# ----------------------------------------------------------------------------- Mosaic with contact relay and fading
MOSAIC_CF = "mosaic-11101-con-f10"     # the Gemini 2.5 Flash-Lite R1 line-0 winner (evolution across regimes)


def mosaic_cf_spec():
    from .evo_regimes import MosaicSpec
    return MosaicSpec(coverage=True, status=True, verify=True, pairing=True, majority=False, relay="contact", fade=10)


def make_mosaic_cf(world: str, n: int, engine, seed: int):
    """Mosaic with contact relay and fade 10 in a span world (the information-load study's construction: the evolution
    study's span Mosaic class, rescueenv/evo_regimes.py span_classes(D).Mosaic, in the span study's configuration)."""
    from . import evo_regimes as E
    from .orgs import RescueOrg
    cfg = RS.span_config(world, n)
    return E.span_classes(cfg.districts).Mosaic(cfg, RescueOrg(MOSAIC_CF, "roost"), engine, seed, mosaic_cf_spec())


def make(world: str, n: int, design: str, engine, seed: int, base_reach: bool = True, coord_floor: int = 2000):
    """rescueenv/span.py make() with this study's two designs added (the three-level coordinator and Mosaic with
    contact relay and fade 10); every other design is span.py's."""
    if design == THREE:
        return make_h3(world, n, engine, seed, base_reach, coord_floor)
    if design == MOSAIC_CF:
        if not base_reach or coord_floor != 2000:
            raise ValueError("this study's Mosaic runs only in the span study's configuration")
        return make_mosaic_cf(world, n, engine, seed)
    return RS.make(world, n, design, engine, seed, base_reach, coord_floor)


class FrontierWorlds:
    """Stands in for rescueenv.span inside scripts/nc_span_run.py episode() (bound by the runner's bind(), never at
    import): make() adds this study's designs; every other name is rescueenv.span's."""

    def __getattr__(self, name):
        return getattr(RS, name)

    make = staticmethod(make)


# the geometry global of the cloned methods (replaced by each geometry's patch)
GEO = None
