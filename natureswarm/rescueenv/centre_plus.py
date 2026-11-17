"""[In the paper: state-table coordinator (centre-table), per-district coordinator (centre-shard), greedy planner (centre-greedy) and the coordinator with the planner tool (centre-tool). Names: docs/name_mapping.md]

Competent centres in the span-of-control worlds (pre-registered in registrations/prereg_competent_centre.md).

The span study's coordinator (rescueenv/span.py, design hierarchy) reads raw text: one line per drone, one line per
reported site, the coverage of every area and a menu of 16 D areas, and it writes one order per idle drone in one call.
Reviewers asked whether a competent centre would scale. This module adds three centres that keep the coordinator's
role (one order per idle drone every coord_every = 2 ticks, from the base, over the base station network that reaches
every drone) and change what it reads or who reads it:

  centre-table   (arm A) the same coordinator, reading a compact state table instead of the raw reports: every site
                 with victims reported waiting (district, position, victims waiting and trapped, drones working at or
                 flying to it, drones it still needs, nearby fire), the search areas of the districts that have idle
                 drones (coverage known to base, drones searching each), and only the idle drones (district,
                 position, battery). One call orders every idle drone.
  centre-shard   (arm B) one coordinator call per district per decision epoch, in parallel: each reads the state table
                 of its district only (as centre-table, restricted to the district) and a one-line summary of the
                 other districts (sites still needing drones and idle drones per district), and orders only the idle
                 drones that are in its district.
  centre-greedy  (arm C) no language model: a greedy assignment on the same state table (the nearest pair of idle
                 drone and site that still needs drones first; a trapped victim counts for two drones; a drone with a
                 low battery recharges; every other idle drone searches the nearest area that the base does not know
                 to be fully searched and that no other drone is searching). Deterministic.

What the table may use: only what reached the base over the radio, as for the raw coordinator. The state table is built
by base_view() from the base board (self.board: sites reported by connected drones, with the counts and tick of the
latest report), the coverage map merged at base (self.board_seen), the reported state of every connected drone
(position, battery, task, idle; with the base network reaching every drone, every live drone is connected; the raw
coordinator lists the same states as text) and the public fire map (smoke is visible from everywhere; the raw
coordinator shows the burning areas too). It never reads the victims, the sites' true state or a site no drone has
reported (tests/test_centre.py changes the hidden state and checks that the table does not change).

Everything else is the span study's: the worlds, the drones, the decision epochs, the reply budget rule of amendment
A1 (the larger of the engine budget, 600, 40 per idle drone ordered and coord_floor + 40 per idle drone ordered; for
centre-shard the largest of the batch), the parser (natureenv.common.parse_orders: 'DRONE id: option'), the default
for a missing order (return to base), the knowledge that comes with an order (the base's coverage map and the ordered
site's report) and the mechanism log of rescueenv/span.py (one row per call and per assignment; centre-greedy logs its
epochs as calls with no prompt). The classes are plain subclasses of rescueenv/span.py classes(D).Rescue; this module
reads the map geometry only through self.geo.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from natureswarm.natureenv.common import FORMAT_RULES, Decision, parse_orders

from . import span as RS
from .mission import Know, reason_code
from .orgs import RescueOrg
from .world import AREA_CENTRE, cheb

DESIGNS = ["centre-table", "centre-shard", "centre-greedy"]
DLABEL = {"centre-table": "state-table coordinator", "centre-shard": "sharded coordinator",
          "centre-greedy": "greedy planner"}
ORGS = {d: RescueOrg(d, "hierarchy") for d in DESIGNS}       # kind hierarchy: the coordinator's decision epochs
NO_MODEL = "planner"                                          # the model name of centre-greedy's episodes (no calls)
LOW_BATTERY_BASE = 15                                         # greedy: at base below this, wait and recharge first
RESERVE_TICKS = 3                                             # greedy: spare ticks when checking a site's reach

RAW_LAST = "You read the drones' reports and assign each idle drone one option."
TABLE_LAST = ("You read a state table that the base computes from the drones' reports and assign each idle drone one "
              "option.")
TABLE_KEY = (" In the table, a position is given as (x, y): cells east (+) or west (-) and north (+) or south (-) of "
             "the base{of}; 'on it' counts the drones working at or flying to a site, and 'needed' is how many more "
             "drones its waiting victims can use (one per victim, two at once per trapped victim).")


# ----------------------------------------------------------------------------- the base's view
def base_view(m, ready: list) -> dict:
    """The state table's content, from base-known information only (see the module docstring). ready: the idle
    connected drones awaiting orders."""
    G = m.geo
    conn = [o for o in m.drones if o.alive and m.connected.get(o.aid)]
    busy = [o for o in conn if not o.idle and o.task]
    on_site = Counter(o.task["sid"] for o in busy if o.task.get("kind") in ("site", "stage"))
    searching = Counter(o.task["area"] for o in busy if o.task.get("kind") == "search")
    sites = []
    for sid, k in sorted(m.board.items(), key=lambda kv: (G.district_of(kv[1].pos), kv[1].pos, kv[0])):
        if k.waiting <= 0:
            continue
        need = k.normal + 2 * k.trapped
        f = m.fire_dist(k.pos)
        sites.append({"sid": sid, "pos": k.pos, "district": G.district_of(k.pos), "normal": k.normal,
                      "trapped": k.trapped, "tick": k.tick, "on": on_site.get(sid, 0),
                      "needed": max(0, need - on_site.get(sid, 0)), "fire": f if f is not None and f <= 4 else None})
    idle = [{"aid": o.aid, "pos": o.pos, "district": G.district_of(o.pos), "battery": int(o.battery),
             "at_base": bool(G.on_base(o.pos))} for o in ready]
    cov = {a: m.seen_pct(m.board_seen, a) for a in G.all_areas()}
    fire = list(m.burning_areas()) if (m.cfg.fire_ignitions > 0 and m.burn.any()) else []
    return {"sites": sites, "idle": idle, "coverage": cov, "searching": dict(searching), "fire": fire,
            "fire_set": set(fire)}


def _pos(G, p, district: int) -> str:
    b = G.bases[district]
    nm = G.names[district]
    if G.on_base(p) and G.district_of(p) == district:
        return f"{nm} base".strip() if nm else "base"
    xy = f"({p[0] - b[0]:+d},{p[1] - b[1]:+d})"
    return f"{nm} {xy}" if nm else xy


def site_rows(G, sites: list, first: int) -> tuple:
    """Numbered site rows (the site options) starting at option number `first`."""
    rows, menu = [], []
    for i, s in enumerate(sites):
        tr = f", {s['trapped']} trapped" if s["trapped"] else ""
        need = f"{s['needed']} needed" if s["needed"] else "full"
        fire = (f"; fire {s['fire']} cell{'s' if s['fire'] != 1 else ''} away" if s["fire"] is not None else "")
        rows.append(f"{first + i}. {_pos(G, s['pos'], s['district'])}: {s['normal'] + s['trapped']} waiting{tr}; "
                    f"{s['on']} on it; {need}{fire}")
        menu.append(("site", (s["sid"], s["pos"], "base"), f"site {_pos(G, s['pos'], s['district'])}"))
    return rows, menu


def area_rows(G, view: dict, districts: list, first: int) -> tuple:
    """One row per district: its 16 search areas as numbered options with the coverage known to base."""
    rows, menu, n = [], [], first
    for g in districts:
        parts = []
        for a in G.district_areas(g):
            name = G.AREAS[a][len(G.names[g]) + 1:] if G.names[g] else G.AREAS[a]
            k = view["searching"].get(a, 0)
            note = [f"{k} searching"] if k else []
            if a in view["fire_set"]:
                note.append("on fire")
            parts.append(f"{n}. {name} {view['coverage'][a]}%" + (f" ({', '.join(note)})" if note else ""))
            menu.append(("search", a, f"Search the {G.AREAS[a]} area"))
            n += 1
        rows.append((f"{G.names[g]}: " if G.names[g] else "") + "; ".join(parts))
    return rows, menu


def table_body(m, view: dict, ready: list, t: int, district=None, summary: str = "") -> tuple:
    """The state-table prompt (body, menu) for every district (district None) or for one district."""
    G = m.geo
    sites = [s for s in view["sites"] if district is None or s["district"] == district]
    idle = [d for d in view["idle"] if district is None or d["district"] == district]
    if district is None:
        dists = sorted({d["district"] for d in idle})
    else:
        dists = [district]
    srows, smenu = site_rows(G, sites, 1)
    arows, amenu = area_rows(G, view, dists, 1 + len(smenu))
    menu = smenu + amenu
    menu.append(("relay", None, f"Hold position as a radio relay for {m.cfg.relay_ticks} ticks"))
    menu.append(("return", None, "Return to base to recharge (at base: wait 2 ticks)"))
    where = "" if (district is None or not G.names[district]) else f" in district {G.names[district]}"
    head = f"Tick {t} of {m.cfg.ticks}.\n"
    if district is not None and G.D > 1:
        head += (f"You coordinate district {G.names[district]}, one of {G.D} districts (the team has "
                 f"{m.cfg.n_drones} drones).\n" + summary)
    areas_head = ("Search areas of the districts with idle drones" if district is None else f"Search areas{where}")
    areas_head += " (option. area and the share of it the base knows to be searched; areas burning now are marked)"
    body = (head
            + f"Victim sites known to base{where} (option. position: victims waiting; drones on it; drones still needed):\n"
            + ("\n".join(srows) if srows else "none")
            + f"\n{areas_head}:\n"
            + "\n".join(arows)
            + f"\n{len(menu) - 1}. Hold position as a radio relay for {m.cfg.relay_ticks} ticks"
            + f"\n{len(menu)}. Return to base to recharge (at base: wait 2 ticks)"
            + f"\nIdle drones{where} awaiting orders (drone: position, battery in ticks of flight):\n"
            + "\n".join(f"{d['aid']}: {_pos(G, d['pos'], d['district'])}, {d['battery']}" for d in idle)
            + "\n\nAssign every idle drone one option (the same numbers for all drones).\n"
            + FORMAT_RULES.replace("each on its own line", "one per drone") + "\n"
            + "\n".join(f"DRONE {o.aid}: <option number>" for o in ready))
    return body, menu


def other_districts(G, view: dict, district: int) -> str:
    """The sharded coordinator's one-line summary of the other districts."""
    if G.D == 1:
        return ""
    need = Counter(s["district"] for s in view["sites"] if s["needed"] > 0)
    idle = Counter(d["district"] for d in view["idle"])
    parts = [f"{G.names[g]} {need.get(g, 0)}/{idle.get(g, 0)}" for g in range(G.D) if g != district]
    return "Other districts (sites still needing drones / idle drones): " + ", ".join(parts) + ".\n"


# ----------------------------------------------------------------------------- the centres
class _Orders:
    """Applying orders exactly as rescueenv/span.py's coordinator does (knowledge that comes with an order, counts,
    choices, the mechanism log)."""

    def apply_orders(self, ready: list, menu: list, got: dict, call_id: int, t: int):
        self._cur_call = call_id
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

    def budget(self, idle: int) -> int:
        b = max(self.engine.max_output_tokens, 600, 40 * idle)
        if self.cfg.coord_floor:
            b = max(b, self.cfg.coord_floor + 40 * idle)
        return b

    def read(self, dec, ready: list) -> dict:
        if self.engine.policy is not None:
            return {o.aid: dec.out[f"drone{o.aid}"] for o in ready if dec.out.get(f"drone{o.aid}") is not None}
        return parse_orders(dec.raw, "DRONE", [o.aid for o in ready])


class _Table(_Orders):
    """centre-table: one call orders every idle drone from the state table."""

    def coord_system(self) -> str:
        s = super().coord_system()
        if RAW_LAST not in s:
            raise AssertionError("coordinator system prompt changed")
        of = "" if self.geo.D == 1 else " of the district named"
        return s.replace(RAW_LAST, TABLE_LAST) + TABLE_KEY.format(of=of)

    def coordinate(self, ready: list, t: int):
        view = base_view(self, ready)
        body, menu = table_body(self, view, ready, t)
        dec = Decision(-1, t, self.coord_system(), body, len(menu), (), default=1)
        keep = self.engine.max_output_tokens
        self.engine.max_output_tokens = self.budget(len(ready))
        try:
            self.engine.run([dec])
        finally:
            self.engine.max_output_tokens = keep
        self.counts["coord_calls"] += 1
        got = self.read(dec, ready)
        miss = sum(1 for o in ready if not 1 <= got.get(o.aid, 0) <= len(menu))
        self.counts["unread_orders"] += miss
        self.engine.order_failures += miss
        cid = self.log_call(-1, t, len(ready), len(menu), len(view["sites"]), miss, len(body) + len(dec.system))
        self.apply_orders(ready, menu, got, cid, t)


SHARD_LAST = ("You coordinate one district of the team: each time, you read the state table of your district, which "
              "the base computes from the drones' reports, and a one-line summary of the other districts, and assign "
              "each idle drone in your district one option.")


class _Shard(_Orders):
    """centre-shard: one call per district with idle drones, in parallel; each orders the idle drones in its district."""

    def coord_system(self) -> str:
        s = super().coord_system()
        if RAW_LAST not in s:
            raise AssertionError("coordinator system prompt changed")
        of = "" if self.geo.D == 1 else " of the district named"
        return s.replace(RAW_LAST, SHARD_LAST if self.geo.D > 1 else TABLE_LAST) + TABLE_KEY.format(of=of)

    def coordinate(self, ready: list, t: int):
        G = self.geo
        view = base_view(self, ready)
        system = self.coord_system()
        jobs = []
        for g in range(G.D):
            rg = [o for o in ready if G.district_of(o.pos) == g]
            if not rg:
                continue
            body, menu = table_body(self, view, rg, t, district=g, summary=other_districts(G, view, g))
            jobs.append((g, rg, menu, Decision(-2 - g, t, system, body, len(menu), (), default=1), body))
        keep = self.engine.max_output_tokens
        self.engine.max_output_tokens = self.budget(max(len(j[1]) for j in jobs))
        try:
            self.engine.run([j[3] for j in jobs])
        finally:
            self.engine.max_output_tokens = keep
        self.counts["coord_calls"] += len(jobs)
        for g, rg, menu, dec, body in jobs:
            got = self.read(dec, rg)
            miss = sum(1 for o in rg if not 1 <= got.get(o.aid, 0) <= len(menu))
            self.counts["unread_orders"] += miss
            self.engine.order_failures += miss
            nsites = sum(1 for o in menu if o[0] == "site")
            cid = self.log_call(dec.agent, t, len(rg), len(menu), nsites, miss, len(body) + len(system))
            self.apply_orders(rg, menu, got, cid, t)


def area_centre(G, a: int) -> tuple:
    b = G.bases[a // 16]
    cx, cy = AREA_CENTRE[a % 16]
    return (b[0] + cx, b[1] + cy)


def greedy_plan(m, view: dict, ready: list) -> dict:
    """centre-greedy: {aid: choice tuple} from the state table (deterministic; ties by distance, then ids)."""
    G, c = m.geo, m.cfg
    by_id = {o.aid: o for o in ready}
    plan = {}
    for d in view["idle"]:                                   # low battery at base: wait and recharge first
        if d["at_base"] and d["battery"] < LOW_BATTERY_BASE:
            plan[d["aid"]] = ("return", None, "Return to base to recharge (at base: wait 2 ticks)")
        elif not d["at_base"]:
            home = cheb(d["pos"], G.home(d["pos"]))
            if d["battery"] <= math.ceil(home / c.speed) + RESERVE_TICKS + 2:
                plan[d["aid"]] = ("return", None, "Return to base to recharge (at base: wait 2 ticks)")
    left = {s["sid"]: s["needed"] for s in view["sites"] if s["needed"] > 0}
    site = {s["sid"]: s for s in view["sites"]}
    pairs = []
    for d in view["idle"]:
        if d["aid"] in plan:
            continue
        for sid in left:
            p = site[sid]["pos"]
            dist = cheb(d["pos"], p)
            reach = math.ceil(dist / c.speed) + math.ceil(cheb(p, G.home(p)) / c.speed) + RESERVE_TICKS
            if reach <= d["battery"]:
                pairs.append((dist, d["aid"], sid))
    for dist, aid, sid in sorted(pairs):                     # nearest pair first
        if aid in plan or left[sid] <= 0:
            continue
        plan[aid] = ("site", (sid, site[sid]["pos"], "base"), "site")
        left[sid] -= 1
    taken = Counter(view["searching"])
    for d in view["idle"]:                                   # the rest search the nearest unsearched free area
        if d["aid"] in plan:
            continue
        p = d["pos"]
        areas = G.all_areas()
        free = [a for a in areas if view["coverage"][a] < 100 and taken.get(a, 0) == 0]
        cand = free or [a for a in areas if view["coverage"][a] < 100] or [a for a in areas if taken.get(a, 0) == 0] \
            or areas
        a = min(cand, key=lambda a: (cheb(p, area_centre(G, a)), view["coverage"][a], a))
        taken[a] += 1
        plan[d["aid"]] = ("search", a, f"Search the {G.AREAS[a]} area")
    assert set(plan) == set(by_id)
    return plan


class _Greedy(_Orders):
    """centre-greedy: no language model; every epoch is logged as a call with no prompt (zero characters)."""

    def coordinate(self, ready: list, t: int):
        view = base_view(self, ready)
        plan = greedy_plan(self, view, ready)
        menu, got = [], {}
        for o in ready:
            menu.append(plan[o.aid])
            got[o.aid] = len(menu)
        self.counts["coord_calls"] += 1
        cid = self.log_call(-1, t, len(ready), len(menu), len(view["sites"]), 0, 0)
        self.apply_orders(ready, menu, got, cid, t)


# ----------------------------------------------------------------------------- classes and construction
_CLASSES = {}


def classes(D: int):
    """{design: class} for the D-district world: plain subclasses of rescueenv/span.py classes(D).Rescue."""
    if D not in _CLASSES:
        base = RS.classes(D).Rescue
        _CLASSES[D] = {"centre-table": type("CentreTable", (_Table, base), {}),
                       "centre-shard": type("CentreShard", (_Shard, base), {}),
                       "centre-greedy": type("CentreGreedy", (_Greedy, base), {})}
    return _CLASSES[D]


def make_cfg(cfg, design: str, engine, seed: int):
    if design not in DESIGNS:
        raise ValueError(design)
    return classes(cfg.districts)[design](cfg, ORGS[design], engine, seed)


def make(world: str, n: int, design: str, engine, seed: int, base_reach: bool = True, coord_floor: int = 2000):
    return make_cfg(RS.span_config(world, n, base_reach, coord_floor), design, engine, seed)


# ----------------------------------------------------------------------------- a coordinator with the planner as a tool
# Pre-registered in registrations/prereg_planner_tool.md (arm E). Added after the competent-centre study; the code
# above is unchanged (its classes, functions and the DESIGNS list are as registered there).
#
#   centre-tool  the state-table coordinator (centre-table) that also reads the greedy planner's proposed assignment,
#                computed by greedy_plan() on the same table (the proposal of centre-greedy), and may accept it or
#                change any order. One call orders every idle drone; a drone without a valid order follows the
#                proposal. Each order is logged next to the proposal (changed or not, and what the proposal would
#                have been worth by the same order-quality rule) in result["span"]["tool"].
TOOL_DESIGN = "centre-tool"
TOOL_LABEL = "tool-using coordinator"
TOOL_ORG = RescueOrg(TOOL_DESIGN, "hierarchy")
TOOL_LAST = ("You read a state table that the base computes from the drones' reports and a planner's proposed "
             "assignment computed from the same table, and assign each idle drone one option.")
TOOL_KEY = (" The planner is a fixed rule, not a language model: it sends the nearest idle drone that can reach a site "
            "and fly on to a base to each site that still needs drones (two for a trapped victim), sends drones with "
            "a low battery to recharge, and sends every other idle drone to search the nearest area that the base "
            "does not know to be fully searched and that no drone is searching. You may accept its proposal or change "
            "any order.")
PROPOSAL_HEAD = "The planner's proposal (drone: proposed option):"
TOOL_ROW = ["t", "call", "aid", "proposed", "order", "changed", "p_kind", "p_target", "p_already", "p_need",
            "o_kind", "o_target", "o_already", "o_need"]


def plan_label(G, choice: tuple) -> str:
    kind, payload, _ = choice
    if kind == "site":
        return f"site {_pos(G, payload[1], G.district_of(payload[1]))}"
    if kind == "search":
        return f"search {G.AREAS[payload]}"
    return "relay" if kind == "relay" else "return to base"


def same_choice(a: tuple, b: tuple) -> bool:
    """Two choices with the same effect (kind and target; labels may differ)."""
    if a[0] != b[0]:
        return False
    if a[0] == "site":
        return a[1][0] == b[1][0]
    if a[0] == "search":
        return a[1] == b[1]
    return True


def option_of(menu: list, choice: tuple) -> int:
    """1-based option number of a planner choice in a state-table menu."""
    for i, o in enumerate(menu):
        if same_choice(o, choice):
            return i + 1
    raise KeyError(f"planner choice not in the menu: {choice}")


def tool_body(m, view: dict, ready: list, t: int, plan: dict) -> tuple:
    """The tool-using coordinator's prompt: (body, menu, proposal {aid: option}). The state table of table_body() for
    every district (the same rows and wording), whose search areas also cover every district where the planner
    proposes a search (so that every proposal is an option), then the proposal, one line per idle drone."""
    G = m.geo
    sites, idle = view["sites"], view["idle"]
    own = {d["district"] for d in idle}
    extra = {plan[o.aid][1] // 16 for o in ready if plan[o.aid][0] == "search"} - own
    dists = sorted(own | extra)
    srows, smenu = site_rows(G, sites, 1)
    arows, amenu = area_rows(G, view, dists, 1 + len(smenu))
    menu = smenu + amenu
    menu.append(("relay", None, f"Hold position as a radio relay for {m.cfg.relay_ticks} ticks"))
    menu.append(("return", None, "Return to base to recharge (at base: wait 2 ticks)"))
    prop = {o.aid: option_of(menu, plan[o.aid]) for o in ready}
    areas_head = ("Search areas of the districts with idle drones" if not extra else
                  "Search areas of the districts with idle drones or a proposed search")
    areas_head += " (option. area and the share of it the base knows to be searched; areas burning now are marked)"
    body = (f"Tick {t} of {m.cfg.ticks}.\n"
            + "Victim sites known to base (option. position: victims waiting; drones on it; drones still needed):\n"
            + ("\n".join(srows) if srows else "none")
            + f"\n{areas_head}:\n"
            + "\n".join(arows)
            + f"\n{len(menu) - 1}. Hold position as a radio relay for {m.cfg.relay_ticks} ticks"
            + f"\n{len(menu)}. Return to base to recharge (at base: wait 2 ticks)"
            + "\nIdle drones awaiting orders (drone: position, battery in ticks of flight):\n"
            + "\n".join(f"{d['aid']}: {_pos(G, d['pos'], d['district'])}, {d['battery']}" for d in idle)
            + f"\n{PROPOSAL_HEAD}\n"
            + "\n".join(f"{o.aid}: {prop[o.aid]} ({plan_label(G, plan[o.aid])})" for o in ready)
            + "\n\nAssign every idle drone one option (the same numbers for all drones): give the proposed option to "
              "accept the proposal, or another option to change it. A drone without a valid order follows the "
              "proposal.\n"
            + FORMAT_RULES.replace("each on its own line", "one per drone") + "\n"
            + "\n".join(f"DRONE {o.aid}: <option number>" for o in ready))
    return body, menu, prop


def parse_proposal(prompt: str) -> dict:
    """{aid: proposed option} from a tool-using coordinator's prompt (tests and rule-based policies)."""
    import re
    part = prompt.split(PROPOSAL_HEAD + "\n", 1)[1].split("\n\n", 1)[0]
    return {int(a): int(b) for a, b in re.findall(r"^(\d+): (\d+) \(", part, flags=re.M)}


class _Tool(_Orders):
    """centre-tool: the state-table coordinator with the greedy planner's proposal in its prompt."""

    def coord_system(self) -> str:
        s = super().coord_system()
        if RAW_LAST not in s:
            raise AssertionError("coordinator system prompt changed")
        of = "" if self.geo.D == 1 else " of the district named"
        return s.replace(RAW_LAST, TOOL_LAST) + TABLE_KEY.format(of=of) + TOOL_KEY

    def coordinate(self, ready: list, t: int):
        view = base_view(self, ready)
        plan = greedy_plan(self, view, ready)
        body, menu, prop = tool_body(self, view, ready, t, plan)
        dec = Decision(-1, t, self.coord_system(), body, len(menu), (), default=1)
        keep = self.engine.max_output_tokens
        self.engine.max_output_tokens = self.budget(len(ready))
        try:
            self.engine.run([dec])
        finally:
            self.engine.max_output_tokens = keep
        self.counts["coord_calls"] += 1
        got = self.read(dec, ready)
        valid = {o.aid: got[o.aid] for o in ready if 1 <= got.get(o.aid, 0) <= len(menu)}
        miss = len(ready) - len(valid)
        self.counts["unread_orders"] += miss
        self.engine.order_failures += miss
        cid = self.log_call(-1, t, len(ready), len(menu), len(view["sites"]), miss, len(body) + len(dec.system))
        final = {o.aid: valid.get(o.aid, prop[o.aid]) for o in ready}
        self._tool_ctx = (cid, menu, prop, valid, final)
        try:
            self.apply_orders(ready, menu, final, cid, t)
        finally:
            self._tool_ctx = None

    def _load(self, d, sid: int) -> tuple:
        """(drones other than d on the site, drones its waiting victims can use), as rescueenv/span.py's assign log."""
        n, k = self.waiting(self.sites[sid])
        already = sum(1 for o in self.drones if o is not d and o.alive and o.task and o.task.get("kind") in ("site", "stage")
                      and o.task.get("sid") == sid)
        return already, n + 2 * k

    def assign(self, d, choice: tuple, t: int, src_override=None):
        ctx = getattr(self, "_tool_ctx", None)
        if ctx is not None:
            cid, menu, prop, valid, final = ctx
            p = menu[prop[d.aid] - 1]
            row = [t, cid, d.aid, prop[d.aid], valid.get(d.aid, 0), int(d.aid in valid and not same_choice(choice, p))]
            for c in (p, choice):
                tgt = c[1][0] if c[0] == "site" else (c[1] if c[0] == "search" else -1)
                ld = self._load(d, c[1][0]) if c[0] == "site" else (0, 0)
                row += [c[0], tgt, ld[0], ld[1]]
            self.__dict__.setdefault("_tool_rows", []).append(row)
        return super().assign(d, choice, t, src_override)

    def run(self) -> dict:
        res = super().run()
        res["span"]["tool"] = self.__dict__.get("_tool_rows", [])
        res["span"]["tool_cols"] = TOOL_ROW
        return res


_TOOL_CLASSES = {}


def tool_class(D: int):
    """The centre-tool class of the D-district world: a plain subclass of rescueenv/span.py classes(D).Rescue."""
    if D not in _TOOL_CLASSES:
        _TOOL_CLASSES[D] = type("CentreTool", (_Tool, RS.classes(D).Rescue), {})
    return _TOOL_CLASSES[D]


def make_tool_cfg(cfg, engine, seed: int):
    return tool_class(cfg.districts)(cfg, TOOL_ORG, engine, seed)


def make_tool(world: str, n: int, engine, seed: int, base_reach: bool = True, coord_floor: int = 2000):
    return make_tool_cfg(RS.span_config(world, n, base_reach, coord_floor), engine, seed)
