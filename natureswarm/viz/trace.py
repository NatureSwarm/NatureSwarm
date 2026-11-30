"""Record an episode as a trace that the viewer plays (``viewer/index.html``).

By default no language model is called. Every agent is played by the model-free policy of its design
(``natureswarm.natureenv.classic``): the policy reads the same prompt an agent of a language model reads and returns
the same fields, so the world, the information each agent sees and the rules of the mission are those of the paper.
A trace made this way says ``"policy": "classic"``. With ``--model NAME`` the bee, ant and bird recorders run the
episode with that language model, and the trace says ``"policy": "llm:NAME"``.

Trace format (schema ``natureswarm.trace/1``; ``docs/trace_schema.md`` lists every field). Positions are in world
units with y pointing north. Frames are key frames; the player interpolates agent positions between two consecutive
frames by agent id.

    natureswarm record bees  --seed 0 --agents 24 -o viewer/traces/bees.json      # nest-k7-static
    natureswarm record ants  --seed 0 --agents 24 -o viewer/traces/ants.json      # trail-static
    natureswarm record birds --seed 0 --agents 24 -o viewer/traces/birds.json     # migrate-f30-hawks

Two more recorders are functions only (no scene of the command line): ``record_flock`` plays the corrected flock
design, and ``record_flock_demo`` draws the textbook flocking rule in the migration mission's world as an illustration
(it is not a design of the paper; its trace says so in ``meta.design``). Both mark their traces ``"policy": "rule"``.

Drone rescue (scene ``rescue``): ``record_rescue`` runs one episode of a district world offline and records it
exactly; ``record_rescue_stored`` turns a stored episode (for example one run by a language model) into a trace.

    natureswarm record rescue --design natureswarm-neighbour-fade10 --world simple --drones 32 -o rescue.json
    natureswarm record rescue --stored episode.json -o rescue.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

SCHEMA = "natureswarm.trace/1"


def r2(v, nd=2):
    return round(float(v), nd)


def sector_xy(sector: int, distance: float) -> tuple:
    """Compass sector 0..7 (0 = north, clockwise) and distance from the nest -> (x east, y north)."""
    a = math.radians(45.0 * sector)
    return distance * math.sin(a), distance * math.cos(a)


def jitter(rng, r):
    a, d = rng.uniform(0, 2 * math.pi), r * math.sqrt(rng.random())
    return d * math.cos(a), d * math.sin(a)


def nature_engine(seed: int, model: str = "classic"):
    """The decision engine of a recording: the model-free policy, or a language model with the paper's settings."""
    if model != "classic":
        from ..engine import make_engine
        return make_engine(model, seed, "natureenv")
    from ..natureenv.classic import classic_policy
    from ..natureenv.common import DecisionEngine
    return DecisionEngine(None, "classic", temperature=0.7, policy=classic_policy, base_seed=seed)


_NATURE_LABEL = {"hierarchy": "coordinator"}        # code name -> paper name, where they differ


def _policy(model: str) -> str:
    return "classic" if model == "classic" else f"llm:{model}"


def _org(design: str) -> str:
    """The code name of a first design of NatureEnv, from its paper name or its code name."""
    from .. import designs
    from ..natureenv.common import ORGS
    code = designs.DESIGNS[designs.resolve(design)].natureenv if designs.resolve(design) in designs.DESIGNS else design
    if code not in ORGS:
        raise NotImplementedError(f"the NatureEnv recorders draw the first designs ({', '.join(ORGS)}), not '{design}'")
    return code


def bounds(points, pad):
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return {"xmin": r2(min(xs) - pad), "xmax": r2(max(xs) + pad), "ymin": r2(min(ys) - pad), "ymax": r2(max(ys) + pad)}


# ============================================================================= honeybees: choosing a nest site
def record_bees(mission="nest-k7-static", seed=6, n_agents=0, org="bee", model="classic") -> dict:
    """One nest-site episode of the bee design. Each round becomes four key frames: scouts on the swarm cluster (the
    dances of the previous round are showing), scouts at the cavities, inspection done, scouts back on the cluster."""
    from ..natureenv.common import ORGS
    from ..natureenv.missions import make
    m = make(mission, ORGS[org], nature_engine(seed, model), seed, n_agents=n_agents) if n_agents else \
        make(mission, ORGS[org], nature_engine(seed, model), seed)
    rng = random.Random(seed * 7919 + 11)
    n = len(m.scouts)
    site_xy = {s.sid: sector_xy(s.sector, s.distance) for s in m.sites}
    home = {s.aid: jitter(rng, 2.6) for s in m.scouts}
    frames, found, quorum = [], set(), max(3, math.ceil(0.5 * n))

    def sites_now(rnd, visitors=None, ratings=None):
        out = []
        for s in m.sites:
            if s.appears > rnd:
                continue
            x, y = site_xy[s.sid]
            out.append({"id": s.sid, "x": r2(x), "y": r2(y), "kind": "cavity", "waiting": (visitors or {}).get(s.sid, 0),
                        "trapped": 0, "found": s.sid in found, "value": r2(s.q, 3),
                        "rating": None if not ratings or s.sid not in ratings else r2(ratings[s.sid], 1),
                        "available": bool(s.available)})
        return out

    def dances_now(dances):
        out = []
        for sid, strength, aid in dances:
            hx, hy = home[aid]
            tx, ty = site_xy[sid]
            out.append({"x": r2(hx), "y": r2(hy), "level": r2(strength, 1), "kind": "dance", "agent": aid, "site": sid,
                        "to": [r2(tx), r2(ty)]})
        return out

    def frame(t, pos, state, sites, marks, events=(), done=None):
        frames.append({"t": r2(t, 3),
                       "agents": [{"id": a, "x": r2(pos[a][0]), "y": r2(pos[a][1]), "state": state[a], "target": None}
                                  for a in sorted(pos)],
                       "sites": sites, "fire": [], "marks": marks, "links": [], "orders": [],
                       "score": {"done": done if done is not None else 0, "total": quorum, "label": "scouts at the leading cavity"},
                       "events": list(events)})

    at_home = {a: home[a] for a in home}
    rnd = 0
    for rnd in range(m.cfg.rounds):
        dances_before = list(m.dances)
        m.step(rnd)
        if m.decision is not None and not m.trace or (m.decision is not None and m.decision[1] < rnd):
            break
        loc = {s.aid: s.location for s in m.scouts}
        recruited = {s.aid: (len(s.recruited_by) >= 1 and s.recruited_by[0] == s.location) for s in m.scouts}
        visitors = {}
        for a, sid in loc.items():
            if sid >= 0:
                visitors[sid] = visitors.get(sid, 0) + 1
        ratings = {}
        for s in m.scouts:
            if s.location >= 0 and s.location in s.memory:
                ratings.setdefault(s.location, []).append(s.memory[s.location][0])
        ratings = {k: sum(v) / len(v) for k, v in ratings.items()}
        out_pos, state = {}, {}
        for a, sid in loc.items():
            if sid >= 0:
                jx, jy = jitter(rng, 1.6)
                out_pos[a] = (site_xy[sid][0] + jx, site_xy[sid][1] + jy)
                state[a] = "recruit" if recruited[a] else "scout"
            else:                                   # explored a direction and found no cavity
                ang, d = rng.uniform(0, 2 * math.pi), rng.uniform(9, 15)
                out_pos[a] = (d * math.cos(ang), d * math.sin(ang))
                state[a] = "search"
        # 1 on the cluster, last round's dances showing
        frame(rnd, at_home, {a: ("dance" if any(d[2] == a for d in dances_before) else "rest") for a in loc},
              sites_now(rnd), dances_now(dances_before),
              events=[f"Round {rnd + 1}: scouts watch the dances and choose where to fly"])
        # 2 at the cavities
        frame(rnd + 0.42, out_pos, state, sites_now(rnd, visitors), [],
              events=["Every scout inspects the cavity itself, also one it was recruited to"], done=max(visitors.values(), default=0))
        found.update(k for k in visitors)
        frame(rnd + 0.62, out_pos, state, sites_now(rnd, visitors, ratings), [], done=max(visitors.values(), default=0))
        # 3 back on the cluster, new dances
        new_d = list(m.dances)
        ev = ["Back on the swarm: better cavities get longer dances"]
        if m.decision is not None and m.decision[2] == "quorum":
            ev = [f"Quorum: {quorum} or more scouts met at one cavity"]
        frame(rnd + 0.97, at_home, {a: ("dance" if any(d[2] == a for d in new_d) else "rest") for a in loc},
              sites_now(rnd, None, ratings), dances_now(new_d), events=ev, done=max(visitors.values(), default=0))
        if m.decision is not None:
            break
    if m.decision is None:
        p = m.provisional()
        m.decision = (p, m.cfg.rounds - 1, "plurality") if p is not None else (None, m.cfg.rounds - 1, "none")
    sid, when, how = m.decision
    t_end = frames[-1]["t"]
    if sid is not None:
        tx, ty = site_xy[sid]
        dest = {a: (tx + jitter(rng, 2.2)[0], ty + jitter(rng, 2.2)[1]) for a in home}
        frame(t_end + 0.35, at_home, {a: "liftoff" for a in home}, sites_now(rnd), [],
              events=["The swarm warms up and lifts off"], done=quorum)
        frame(t_end + 1.25, dest, {a: "moved" for a in home}, sites_now(rnd), [],
              events=["The whole swarm moves into the chosen cavity"], done=quorum)
        frame(t_end + 1.8, dest, {a: "moved" for a in home}, sites_now(rnd), [], events=["New home"], done=quorum)
    best = max((s for s in m.sites if s.available), key=lambda s: s.q).sid
    pts = list(site_xy.values()) + [(0, 0)]
    return {"schema": SCHEMA,
            "meta": {"env": "natureenv", "mission": mission, "design": _NATURE_LABEL.get(org, org), "policy": _policy(model), "seed": seed,
                     "n_agents": n, "ticks": len(frames), "world": bounds(pts, 7.0), "scene": "bees",
                     "static": {"bases": [{"id": "swarm", "x": 0, "y": 0, "label": "swarm cluster"}], "districts": []},
                     "outcome": {"chosen": sid, "best": best, "how": how, "round": when + 1, "quorum": quorum,
                                 "chose_best": bool(sid == best)}},
            "frames": frames}


# ============================================================================= ants: trails that form and fade
def record_ants(mission="trail-block", seed=0, n_agents=24, org="ant", model="classic") -> dict:
    """One trail episode of the ant design: three paths of different length lead from the nest to one food source.
    Every time step is a frame. An ant's place on its path follows from the start and the length of its trip."""
    from ..natureenv.common import ORGS
    from ..natureenv.missions import make
    m = make(mission, ORGS[org], nature_engine(seed, model), seed, n_agents=n_agents) if n_agents else \
        make(mission, ORGS[org], nature_engine(seed, model), seed)
    col = m.colonies[0]
    trips = {}                                   # aid -> (pid, start tick, end tick)
    orig_start = m.start_trip

    def start_trip(c, a, opt, tick):
        out = orig_start(c, a, opt, tick)
        if c is col and a.target >= 0:
            trips[a.aid] = (a.target, tick, a.busy_until)
        return out
    m.start_trip = start_trip
    frames = []
    T = m.cfg.ticks
    for tick in range(T):
        # one step of ForageMission.run (the loop body is copied so that the state can be read after every step)
        for p in m.patches:
            if tick >= p.withers:
                p.volume = 0.0
        for c in m.colonies:
            if c.org.ant_channel:
                for pid in list(c.pheromone):
                    c.pheromone[pid] *= (1 - c.org.evaporation) ** 0.25
            c.dances = [d for d in c.dances if d[3] >= tick]
            c.messages = [x for x in c.messages if tick - x[0] <= 8]
        m.decide(tick)
        for c in m.colonies:
            c.curve.append(round(c.food, 3))
        agents = []
        for a in col.agents:
            tr = trips.get(a.aid)
            if tr and tr[1] <= tick < tr[2]:
                pid, t0, t1 = tr
                f = (tick + 1 - t0) / max(1e-9, (t1 - t0))
                out_leg = f < 0.5
                s = (f * 2) if out_leg else (2 - f * 2)          # 0 at the nest, 1 at the food
                agents.append({"id": a.aid, "x": r2(s, 3), "y": pid, "state": "out" if out_leg else "back",
                               "target": None, "route": pid, "s": r2(s, 3)})
            else:
                agents.append({"id": a.aid, "x": 0.0, "y": -1, "state": "nest", "target": None, "route": -1, "s": 0.0})
        marks = [{"x": 0, "y": pid, "level": r2(lvl, 3), "kind": "trail", "route": pid} for pid, lvl in sorted(col.pheromone.items())]
        ev = []
        for p in m.patches:
            if p.blocked_from == tick:
                ev.append("The shortest path is blocked: a trip on it now takes three times as long")
            if p.appears == tick and tick > 0:
                ev.append("A new, shorter path opens")
        frames.append({"t": tick, "agents": agents,
                       "sites": [{"id": p.pid, "x": 1.0, "y": p.pid, "kind": "route", "waiting": 0, "trapped": 0,
                                  "found": p.pid in col.discovered, "value": p.distance,
                                  "blocked": bool(tick >= p.blocked_from), "open": bool(p.appears <= tick), "name": p.route}
                                 for p in m.patches],
                       "fire": [], "marks": marks, "links": [], "orders": [],
                       "score": {"done": r2(col.food, 1), "total": None, "label": "food brought home"}, "events": ev})
    res_trips = [(t, pid) for (t, pid) in col.trips]
    return {"schema": SCHEMA,
            "meta": {"env": "natureenv", "mission": mission, "design": _NATURE_LABEL.get(org, org), "policy": _policy(model), "seed": seed,
                     "n_agents": len(col.agents), "ticks": T, "world": {"xmin": 0, "xmax": 1, "ymin": 0, "ymax": 1},
                     "scene": "ants",
                     "static": {"bases": [{"id": "nest", "x": 0, "y": 0, "label": "nest"}], "districts": [],
                                "routes": [{"id": p.pid, "name": p.route, "length": p.distance, "appears": p.appears,
                                            "blocked_from": None if p.blocked_from >= 10 ** 9 else p.blocked_from}
                                           for p in m.patches]},
                     "outcome": {"food": r2(col.food, 1), "trips": res_trips}},
            "frames": frames}


# ============================================================================= birds: a flock on migration
def record_birds(mission="migrate-f30-hawks", seed=0, n_agents=24, org="flock", model="classic") -> dict:
    """One migration episode of an original design (flock, solitary, ...). Every time step is a frame."""
    from ..natureenv.common import ORGS
    from ..natureenv.missions import make
    m = make(mission, ORGS[org], nature_engine(seed, model), seed, n_agents=n_agents) if n_agents else \
        make(mission, ORGS[org], nature_engine(seed, model), seed)
    return _birds_trace(m, mission, _NATURE_LABEL.get(org, org), seed, _policy(model))


def _bird_snapper(m, frames, pts, k):
    from ..natureenv.common import dist

    def snap(t, events=()):
        alive = [b for b in m.birds if b.alive]
        links = []
        if k:
            for b in alive:
                if b.arrived >= 0:
                    continue
                near = sorted((o for o in alive if o is not b and o.arrived < 0), key=lambda o: dist(o.pos, b.pos))[:k]
                links += [[b.aid, o.aid] for o in near if b.aid < o.aid or all(x is not b for x in
                          sorted((q for q in alive if q is not o and q.arrived < 0), key=lambda q: dist(q.pos, o.pos))[:k])]
        agents = []
        for b in m.birds:
            st = "lost" if not b.alive else ("arrived" if b.arrived >= 0 else ("informed" if b.informed else "naive"))
            agents.append({"id": b.aid, "x": r2(b.pos[0]), "y": r2(b.pos[1]), "state": st, "target": None,
                           "heading": None if b.heading < 0 else r2(b.heading, 1), "informed": bool(b.informed)})
            pts.append(b.pos)
        frames.append({"t": t, "agents": agents,
                       "sites": [{"id": "goal", "x": r2(m.goal[0]), "y": r2(m.goal[1]), "kind": "goal", "waiting": 0,
                                  "trapped": 0, "found": True, "value": m.cfg.goal_radius}]
                       + [{"id": f"hawk{i}", "x": r2(c[0]), "y": r2(c[1]), "kind": "hawk", "waiting": 0, "trapped": 0,
                           "found": True, "value": r2(rad)} for i, (c, rad) in enumerate(m.predators)],
                       "fire": [], "marks": [], "links": links, "orders": [],
                       "score": {"done": sum(1 for b in m.birds if b.arrived >= 0), "total": len(m.birds),
                                 "label": "birds at the wintering ground"},
                       "events": list(events)})
    return snap


def _birds_meta(m, mission, design, seed, policy, frames, pts, k) -> dict:
    return {"schema": SCHEMA,
            "meta": {"env": "natureenv", "mission": mission, "design": design, "policy": policy, "seed": seed,
                     "n_agents": len(m.birds), "ticks": len(frames), "world": bounds(pts, 14.0), "scene": "birds",
                     "static": {"bases": [{"id": "start", "x": 0, "y": 0, "label": "start"}], "districts": []},
                     "outcome": {"arrived": sum(1 for b in m.birds if b.arrived >= 0),
                                 "lost": sum(1 for b in m.birds if not b.alive), "neighbours": k}},
            "frames": frames}


def _birds_trace(m, mission, org, seed, policy) -> dict:
    k = m.org.neighbours if m.org.kind == "flock" else 0
    frames, pts = [], [(0.0, 0.0), tuple(m.goal)]
    snap = _bird_snapper(m, frames, pts, k)
    snap(0, ["A few birds know the way; the others see only their nearest neighbours"])
    lost_before = 0
    for tick in range(m.cfg.ticks):
        if tick % m.cfg.epoch == 0:
            m.decide(tick // m.cfg.epoch, tick)
        m.move(tick)
        lost = sum(1 for b in m.birds if not b.alive)
        ev = ["A hawk takes a bird that strayed from the flock"] if lost > lost_before else []
        lost_before = lost
        snap(tick + 1, ev)
        if not m.active():
            break
    return _birds_meta(m, mission, org, seed, policy, frames, pts, k or m.org.neighbours)


# ============================================================================= birds: the corrected flock design
def flock2_policy(d, rng) -> dict:
    """The rule the corrected flock design states to its agents (natureenv/fixes.py, flock2), applied literally: a bird
    that sees the wintering grounds or is fairly sure of its own sense of direction flies its own heading; an unsure
    bird flies its neighbours' average heading, or one compass point from it toward its own sense."""
    import re
    from ..natureenv.common import COMPASS16
    p = d.prompt
    sees = re.search(r"You can now see the wintering grounds to the ([a-z-]+),", p)
    own = re.search(r"lie toward the ([a-z-]+); you are (fairly sure|unsure) of it", p)
    avg = re.search(r"Their average heading: ([a-z-]+) \(", p)
    if sees:
        k = COMPASS16.index(sees.group(1))
    elif own and (own.group(2) == "fairly sure" or not avg):
        k = COMPASS16.index(own.group(1))
    elif avg:
        k = COMPASS16.index(avg.group(1))
        if own:
            diff = (COMPASS16.index(own.group(1)) - k + 8) % 16 - 8
            if diff and rng.random() < 0.5:
                k = (k + (1 if diff > 0 else -1)) % 16
    else:
        return {"decision": d.default, "parsed": False}
    return {"decision": k + 1, "parsed": True}


def record_flock(mission="migrate-f30-hawks", seed=0, n_agents=24, org="flock2-v1") -> dict:
    """A migration episode of the corrected flock design (seven nearest neighbours), every bird played by flock2_policy."""
    from ..natureenv import fixes as F
    from ..natureenv.common import DecisionEngine
    eng = DecisionEngine(None, "rule", temperature=0.7, policy=flock2_policy, base_seed=seed)
    m = F.make(mission, org, eng, seed, n_agents=n_agents)
    return _birds_trace(m, mission, org, seed, "rule")


# ============================================================================= birds: the textbook flocking rule
def record_flock_demo(mission="migrate-f30-hawks", seed=0, n_agents=24, social=True) -> dict:
    """Illustration of the natural behaviour the migration mission is built around, in that mission's own world (same
    goal, same private senses of direction, same hawks, same speed; natureenv/migrate.py). It is not a design of the
    paper: the paper's flock agents choose one of sixteen compass headings every four time steps and see only their
    neighbours' headings. Here every bird steers at every time step by the standard model of collective motion with an
    informed minority (Couzin et al., Nature 433, 513; 2005), with the seven nearest neighbours that starlings track
    (Ballerini et al., PNAS 105, 1232; 2008): move away from a neighbour that is too close, otherwise align with the
    neighbours and stay with them, and add one's own sense of direction (strong in the birds that know the way, weak
    in the others). social=False gives the same birds without neighbours: each follows its own sense of direction."""
    from ..natureenv.common import ORGS, bearing, dist, stable_seed, unit
    from ..natureenv.missions import make
    m = make(mission, ORGS["solitary"], nature_engine(seed), seed, n_agents=n_agents)
    K, R_SEP, TURN, SEE = 7, 3.6, 30.0, 30.0
    frames, pts = [], [(0.0, 0.0), tuple(m.goal)]
    snap = _bird_snapper(m, frames, pts, K if social else 0)
    snap(0, ["A few birds know the way; the others have only a vague sense of it"])
    lost_before = 0
    for tick in range(m.cfg.ticks):
        act = m.active()
        cue = {}
        for b in act:                               # every bird's own sense of direction, as in the mission
            true = bearing(m.goal[0] - b.pos[0], m.goal[1] - b.pos[1])
            if dist(b.pos, m.goal) <= m.cfg.see_range:
                cue[b.aid] = (true, 3.0)
            else:
                noise = random.Random(stable_seed(seed, b.aid, tick // m.cfg.epoch, "cue")).gauss(0, 8)
                cue[b.aid] = (true + b.bias + noise, 1.0 if b.informed else 0.2)
        want = {}
        for b in act:
            own, w = cue[b.aid]
            vx, vy = unit(own)
            vx, vy = vx * w, vy * w
            if social:
                others = sorted((o for o in act if o is not b), key=lambda o: dist(o.pos, b.pos))
                near = others[:K]
                if near:
                    sx = sy = 0.0                   # separation: away from neighbours that are too close
                    for o in near:
                        d = dist(o.pos, b.pos)
                        if d < R_SEP:
                            sx += (b.pos[0] - o.pos[0]) / max(0.2, d)
                            sy += (b.pos[1] - o.pos[1]) / max(0.2, d)
                    sn = math.hypot(sx, sy)
                    if sn > 1e-6:
                        vx, vy = vx + 0.9 * sx / sn, vy + 0.9 * sy / sn
                    # alignment with the seven nearest neighbours (before take-off: with where they mean to go)
                    hs = [o.heading if o.heading >= 0 else cue[o.aid][0] for o in near]
                    ax = sum(unit(h)[0] for h in hs) / len(hs)
                    ay = sum(unit(h)[1] for h in hs) / len(hs)
                    vx, vy = vx + 1.3 * ax, vy + 1.3 * ay
                    # cohesion: toward the middle of the birds in sight
                    seen = [o for o in others if dist(o.pos, b.pos) <= SEE] or near
                    cx = sum(o.pos[0] for o in seen) / len(seen) - b.pos[0]
                    cy = sum(o.pos[1] for o in seen) / len(seen) - b.pos[1]
                    dc = math.hypot(cx, cy)
                    if dc > 1e-6:
                        pull = min(2.5, dc / 7.0)
                        vx, vy = vx + pull * cx / dc, vy + pull * cy / dc
            h = bearing(vx, vy)
            if b.heading >= 0:                      # a bird cannot turn on the spot
                turn = (h - b.heading + 540) % 360 - 180
                h = (b.heading + max(-TURN, min(TURN, turn))) % 360
            want[b.aid] = h
        for b in act:
            b.heading = want[b.aid]
        m.move(tick)
        lost = sum(1 for b in m.birds if not b.alive)
        snap(tick + 1, ["A hawk takes a bird that flew alone"] if lost > lost_before else [])
        lost_before = lost
        if not m.active():
            break
    return _birds_meta(m, mission, "flock (three-rule model)" if social else "each bird alone", seed, "rule", frames, pts, K)


# ============================================================================= drones: search and rescue
CODE_NAMES = {"hierarchy": "coordinator", "threshold2-v2": "response-threshold drones", "roost-v1": "NatureSwarm, network-wide sharing",
              "con-f10": "NatureSwarm, neighbour sharing", "mosaic-11101-con-f0": "NatureSwarm, neighbour sharing", "bee": "bee design"}


def _rescue_static(geo, rubble, ign, burn_ticks):
    import numpy as np
    from ..rescueenv.world import R
    from ..rescueenv.span import DISTRICT
    never = ign >= 10 ** 6
    shown = np.where(never, -1, ign + 1)             # +1: a frame at time t shows the world after step t - 1
    return {"bases": [{"id": i, "x": int(b[0]), "y": int(b[1]), "label": geo.names[i]} for i, b in enumerate(geo.bases)],
            "districts": [{"x0": int(b[0]) - R, "y0": int(b[1]) - R, "x1": int(b[0]) - R + DISTRICT - 1,
                           "y1": int(b[1]) - R + DISTRICT - 1, "label": geo.names[i]} for i, b in enumerate(geo.bases)],
            "rubble": [[int(c[0]) - R, int(c[1]) - R] for c in np.argwhere(rubble)],
            "fire": {"x0": -R, "y0": -R, "w": int(geo.W), "h": int(geo.H), "burn": int(burn_ticks),
                     "ign": [int(v) for v in shown.reshape(-1)]}}, \
        {"xmin": -R, "xmax": int(geo.W) - R - 1, "ymin": -R, "ymax": int(geo.H) - R - 1}


def _order_class(already: int, need: int) -> str:
    """The rule of the span study: stale = nobody is waiting at the site any more; duplicate = as many drones as the
    site can use are already on their way or at work there."""
    return "stale" if need == 0 else ("duplicate" if already >= need else "useful")


def record_rescue(design="natureswarm-neighbour-fade10", world="simple", drones=32, seed=600, **options) -> dict:
    """One drone-rescue episode of a district world (scene "rescue" of the player), every second time step a frame,
    with the exact state of every victim site. ``design`` is any design that runs in district worlds
    (``natureswarm designs``). Agents are played by the offline policy; where a design has no model-free policy in
    district worlds (the coordinator among them) its options are drawn at random, and the trace says so in
    ``meta.note``: such a trace shows the world and the drawing, not a result."""
    from .. import designs
    from ..engine import make_engine
    from ..rescueenv import mission as RM
    from ..rescueenv.world import cheb
    eng = make_engine("classic", seed, "rescueenv")
    m = designs.make_rescue(design, eng, seed, world=world, n_drones=drones)
    static, wb = _rescue_static(m.geo, m.rubble, m.ign, RM.BURN)
    total = len(m.victims)
    central = "coordinator" in designs.resolve(design) or "planner" in designs.resolve(design)

    def snap(t_shown, t, n_assign0):
        sites = []
        for s in m.sites:
            if s.appears > t:
                continue
            vs = [m.victims[v] for v in s.victims]
            wait = sum(1 for v in vs if v.state == "waiting")
            state = "waiting" if wait else ("dead" if not any(v.state == "rescued" for v in vs) else "cleared")
            sites.append({"id": s.sid, "x": int(s.pos[0]), "y": int(s.pos[1]), "kind": "victims", "waiting": wait,
                          "trapped": sum(1 for v in vs if v.state == "waiting" and v.trapped),
                          "found": bool(m.detected.get(s.sid, 10 ** 9) <= t), "state": state, "value": len(vs)})
        alive = [d for d in m.drones if d.alive]
        links = [] if central else \
            [[a.aid, b.aid] for i, a in enumerate(alive) for b in alive[i + 1:] if cheb(a.pos, b.pos) <= m.cfg.comms]
        log = m.span["assign"]
        orders = [{"agent": a[1], "to": [int(m.sites[a[4]].pos[0]), int(m.sites[a[4]].pos[1])], "class": _order_class(a[5], a[6])}
                  for a in log[n_assign0:] if a[3] == "site"]
        return {"t": t_shown, "agents": [{"id": d.aid, "x": int(d.pos[0]), "y": int(d.pos[1]), "state": "ok" if d.alive else "lost",
                                          "target": None} for d in m.drones],
                "sites": sites, "fire": [], "marks": [], "links": links, "orders": orders,
                "score": {"done": sum(1 for v in m.victims if v.state == "rescued"), "total": total, "label": "victims rescued"},
                "events": []}

    m.set_fire(0)
    frames = [snap(0, -1, 0)]
    orig, mark = m.step, {"n": 0}

    def step(t):
        if t % 2 == 0:
            mark["n"] = len(m.span["assign"])
        orig(t)
        if t % 2 == 1 or t == m.cfg.ticks - 1:
            frames.append(snap(t + 1, t, mark["n"]))
    m.step = step
    res = m.run()
    pol = getattr(eng, "policy", None)
    fallbacks = int(getattr(pol, "fallbacks", 0) or 0)
    meta = {"env": "rescueenv", "mission": f"{world}-{drones}", "design": designs.label(design), "policy": "classic",
            "seed": seed, "n_agents": drones, "ticks": m.cfg.ticks, "world": wb, "scene": "rescue", "static": static,
            "outcome": {"rescued": res["rescued"], "victims": res["victims"], "score": r2(res["score"], 4),
                        "drones_lost": res["lost"]}}
    if fallbacks:
        meta["note"] = (f"{fallbacks} decisions had no model-free policy and were drawn at random among the valid options; "
                        "this trace shows the world and the drawing, not a result")
    return {"schema": SCHEMA, "meta": meta, "frames": frames}


def record_rescue_stored(path) -> dict:
    """A trace of a stored episode of a district world, for example one run by a language model: the record that
    ``run_rescue(..., keep_trace=True)`` returns, or its JSON file. Read from the file: every drone's position and whether it is alive after every second time step,
    every assignment (drone, site, the number of drones already there and the number the site could use) and the
    fraction of victims rescued after every time step. Rebuilt from the seed, exactly as the episode had it: the map,
    the fire, the victim sites. Reconstructed: how many victims wait at each site, by applying the rule of the mission
    (``rescueenv/mission.py``, ``work()`` and ``hazard()``) to the stored positions and assignments; the reconstruction is checked
    against the stored rescue curve and the largest difference is written to meta.reconstruction."""
    from ..rescueenv import mission as RM
    from ..rescueenv import span as RS
    from ..rescueenv.world import R, cheb
    d = json.loads(Path(path).read_text()) if not isinstance(path, dict) else path
    res = d["result"]
    world, n, seed = d.get("world"), d.get("n") or d.get("n_drones"), d["seed"]
    if not world or "trace" not in res or "span" not in res:
        raise ValueError("record_rescue_stored needs an episode of a district world that kept its trace "
                         "(run_rescue(..., world=..., keep_trace=True))")
    cfg = RS.span_config(world, n)
    geo = RS.geometry(cfg.districts)
    rubble, ign, sites, victims = RS.build_world(cfg, seed, geo)
    if len(victims) != res["victims"]:
        raise ValueError(f"world rebuilt from the seed has {len(victims)} victims, the episode has {res['victims']}")
    static, wb = _rescue_static(geo, rubble, ign, RM.BURN)
    ticks, total = cfg.ticks, len(victims)
    burning = lambda t: (ign <= t) & (ign + RM.BURN > t)
    tr = res["trace"]                                # tr[k]: positions after step 2k
    ndr = len(tr[0])
    pos_even = {2 * k: [(p[0], p[1]) for p in row] for k, row in enumerate(tr)}
    alive_even = {2 * k: [bool(p[2]) for p in row] for k, row in enumerate(tr)}
    assign = res["span"]["assign"]                   # [tick, drone, call, kind, sid, already, need, district, target]
    # Which victims are rescued when: the number rescued by every time step is the stored curve (exact). Which site
    # each rescue belongs to is not stored; it is attributed to the sites where drones stood, by the mission's rule
    # (one drone-step of work per step for a victim, two drones for a trapped one, two steps per rescue).
    def present(t, sp):
        if t in pos_even:
            return sum(1 for i in range(ndr) if alive_even[t][i] and pos_even[t][i] == sp)
        prv, nxt = t - 1, t + 1
        if nxt not in pos_even:
            return sum(1 for i in range(ndr) if alive_even[prv][i] and pos_even[prv][i] == sp)
        return sum(1 for i in range(ndr) if (alive_even[prv][i] and pos_even[prv][i] == sp)      # still finishing its work
                   or (alive_even[nxt][i] and pos_even[nxt][i] == sp and cheb(pos_even[prv][i], sp) <= cfg.speed))

    def nearest(t, sp):
        te = t if t in pos_even else (t - 1 if t - 1 in pos_even else t + 1)
        return min((cheb(pos_even[te][i], sp) for i in range(ndr) if alive_even[te][i]), default=10 ** 6)

    state = ["waiting"] * total
    credit = {s.sid: 0.0 for s in sites}
    found, per_frame, unexplained = {}, {}, 0
    for a in assign:
        if a[3] == "site":
            found.setdefault(a[4], a[0])
    done = 0
    for t in range(ticks):
        fire = burning(t)
        for s in sites:
            if s.appears <= t and fire[s.pos[0] + R, s.pos[1] + R]:
                for v in s.victims:
                    if state[v] == "waiting":
                        state[v] = "dead"
        live = [s for s in sites if s.appears <= t and any(state[v] == "waiting" for v in s.victims)]
        for s in live:
            n_here = present(t, tuple(s.pos))
            credit[s.sid] += n_here
            if n_here and s.sid not in found:
                found[s.sid] = t
            if t in pos_even and s.sid not in found and nearest(t, tuple(s.pos)) <= cfg.sense:
                found[s.sid] = t
        want = round(res["curve"][t] * total) - done
        while want > 0:
            cands = []
            for s in live:
                wait = [v for v in s.victims if state[v] == "waiting"]
                if not wait:
                    continue
                normal = [v for v in wait if not victims[v].trapped]
                v = normal[0] if normal else wait[0]
                cost = 4.0 if victims[v].trapped else 2.0
                cands.append((credit[s.sid] >= cost, credit[s.sid] / cost, -nearest(t, tuple(s.pos)), s.sid, v, cost))
            if not cands:
                break
            ok, ratio, _, sid, v, cost = max(cands)
            if not ok:
                unexplained += 1
            state[v] = "rescued"
            credit[sid] = max(0.0, credit[sid] - cost)
            found.setdefault(sid, t)
            done += 1
            want -= 1
        if t % 2 == 1 or t == ticks - 1:
            per_frame[t + 1] = (list(state), dict(found))
    dead_rec = sum(1 for x in state if x == "dead")

    def site_rows(states, fnd, t):
        out = []
        for s in sites:
            if s.appears > t:
                continue
            w = sum(1 for v in s.victims if states[v] == "waiting")
            stt = "waiting" if w else ("dead" if not any(states[v] == "rescued" for v in s.victims) else "cleared")
            out.append({"id": s.sid, "x": int(s.pos[0]), "y": int(s.pos[1]), "kind": "victims", "waiting": w,
                        "trapped": sum(1 for v in s.victims if states[v] == "waiting" and victims[v].trapped),
                        "found": s.sid in fnd and fnd[s.sid] <= t, "state": stt, "value": len(s.victims)})
        return out

    from .. import designs
    name = designs.resolve(d["design"])
    decentral = not (name.startswith("hierarchy") or "coordinator" in name or "planner" in name)
    frames = []
    base_pos = [geo.bases[i // RS.PER_DISTRICT] for i in range(ndr)]
    frames.append({"t": 0, "agents": [{"id": i, "x": int(base_pos[i][0]), "y": int(base_pos[i][1]), "state": "ok", "target": None}
                                      for i in range(ndr)],
                   "sites": site_rows(["waiting"] * total, {}, 0), "fire": [], "marks": [], "links": [], "orders": [],
                   "score": {"done": 0, "total": total, "label": "victims rescued", "wasted": 0}, "events": []})
    for t_shown in sorted(per_frame):
        t = t_shown - 1                              # the last step this frame shows
        te = t if t in pos_even else t - 1           # the stored positions it uses
        states, fnd = per_frame[t_shown]
        alive = [i for i in range(ndr) if alive_even[te][i]]
        links = []
        if decentral:
            links = [[a, b] for k, a in enumerate(alive) for b in alive[k + 1:] if cheb(pos_even[te][a], pos_even[te][b]) <= cfg.comms]
        orders = [{"agent": a[1], "to": [int(sites[a[4]].pos[0]), int(sites[a[4]].pos[1])], "class": _order_class(a[5], a[6])}
                  for a in assign if a[3] == "site" and t - 1 <= a[0] <= t]
        so = [a for a in assign if a[3] == "site" and a[0] <= t]
        wasted = sum(1 for a in so if _order_class(a[5], a[6]) != "useful")
        frames.append({"t": t_shown,
                       "agents": [{"id": i, "x": int(pos_even[te][i][0]), "y": int(pos_even[te][i][1]),
                                   "state": "ok" if alive_even[te][i] else "lost", "target": None} for i in range(ndr)],
                       "sites": site_rows(states, fnd, t), "fire": [], "marks": [], "links": links, "orders": orders,
                       "score": {"done": round(res["curve"][t] * total), "total": total, "label": "victims rescued",
                                 "wasted": round(100 * wasted / len(so)) if so else 0}, "events": []})
    model = d.get("model", "classic")
    return {"schema": SCHEMA,
            "meta": {"env": "rescueenv", "mission": f"{world}-{n}", "design": CODE_NAMES.get(d["design"]) or designs.label(d["design"]),
                     "policy": "classic" if model in ("code", "classic") else f"llm:{model}", "seed": seed, "n_agents": n, "ticks": ticks,
                     "world": wb, "scene": "rescue", "static": static, "source": "stored episode",
                     "outcome": {"rescued": res["rescued"], "victims": res["victims"], "score": r2(res["score"], 4),
                                 "drones_lost": res["lost"]},
                     "reconstruction": {"what": "which site each rescue belongs to (totals per time step are the stored ones)",
                                        "rescues_without_a_drone_seen_at_the_site": unexplained,
                                        "victims_dead_reconstructed": dead_rec, "victims_dead_stored": res["dead"]}},
            "frames": frames}


RECORDERS = {"bees": record_bees, "ants": record_ants, "birds": record_birds, "rescue": record_rescue}
DEFAULTS = {"bees": ("nest-k7-static", 0, 24), "ants": ("trail-static", 0, 24), "birds": ("migrate-f30-hawks", 0, 24)}


SCENE_OF_FAMILY = {"nest": "bees", "migrate": "birds"}      # trail missions (forage family, "trail-...") are "ants"


def scene_of(mission: str) -> str:
    """The scene that draws a NatureEnv mission, or "" if no recorder draws it."""
    from ..natureenv.missions import HARD, spec
    if mission in HARD:
        return ""
    if mission.startswith("trail-"):
        return "ants"
    return SCENE_OF_FAMILY.get(spec(mission)[0], "")


def record(scene: str, mission: str = "", seed=None, agents: int = 0, design: str = "", model: str = "classic",
           **rescue) -> dict:
    """The trace of one episode of a scene: bees, ants, birds or rescue (see the module docstring)."""
    if scene == "rescue":
        return record_rescue(**({} if seed is None else {"seed": seed}), **({"design": design} if design else {}),
                             **rescue)
    m, s, n = DEFAULTS[scene]
    kw = {"org": _org(design)} if design else {}
    return RECORDERS[scene](mission or m, s if seed is None else seed, agents or n, model=model, **kw)


def write(trace: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace, separators=(",", ":")))
    return path


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("scene", choices=list(RECORDERS))
    ap.add_argument("--mission", default="", help="mission name (default: the scene's mission)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--agents", type=int, default=0, help="number of agents (default 24)")
    ap.add_argument("--design", default="", help="rescue: a design of the district worlds (default "
                                                 "natureswarm-neighbour-fade10); bees, ants, birds: one of the first "
                                                 "designs (default bee, ant, flock)")
    ap.add_argument("--model", default="classic", help="bees, ants, birds: 'classic' (model-free, default) or a model "
                                                       "name; for rescue with a model see --stored")
    ap.add_argument("--stored", default="", help="rescue only: a stored episode (JSON) to turn into a trace")
    ap.add_argument("--world", default="simple", help="rescue only: simple or complex")
    ap.add_argument("--drones", type=int, default=32, help="rescue only: team size")
    ap.add_argument("-o", "--out", required=True, help="where to write the trace (JSON)")


def run(a) -> int:
    try:
        if a.scene == "rescue":
            if a.model != "classic" and not a.stored:
                raise NotImplementedError("a rescue episode run by a language model is recorded from its stored "
                                          "record: natureswarm run rescue --world ... --model ... --trace FILE")
            tr = record_rescue_stored(a.stored) if a.stored else record_rescue(
                a.design or "natureswarm-neighbour-fade10", a.world, a.drones, 600 if a.seed is None else a.seed)
        else:
            tr = record(a.scene, a.mission, a.seed, a.agents, design=a.design, model=a.model)
    except (NotImplementedError, ValueError) as e:
        print(f"natureswarm record: {e}")
        return 2
    write(tr, a.out)
    outcome = {k: v for k, v in (tr["meta"].get("outcome") or {}).items() if not isinstance(v, (list, dict))}
    print(f"wrote {a.out}: {tr['meta']['mission']}, design {tr['meta']['design']}, {tr['meta']['n_agents']} agents, "
          f"{len(tr['frames'])} frames; outcome {outcome}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="natureswarm record", description="Record an episode as a trace for the viewer.")
    add_arguments(ap)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
