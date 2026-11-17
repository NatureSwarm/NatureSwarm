"""[In the paper: the real-time study (16 to 256 drones). Names: docs/name_mapping.md]

Realistic-constraint worlds from 16 to 256 drones and the designs of the real-time crossing study
(pre-registered in registrations/prereg_realtime_crossing.md).

Worlds. rescueenv/realtime.py builds the realistic-constraint missions rt-clustered-N and rt-wildfire-N for N = 32 and 64
by one rule: the standard world of rescue-clustered or rescue-wildfire (one 35 x 35 map with one base, 18 victims; the
world's rubble, victims and fire depend only on the world's name and the seed) with n_drones = N. The stored rt worlds
have no districts. MISSIONS adds 16, 128 and 256 drones by the same rule (the 32- and 64-drone entries equal
realtime.MISSIONS; tested), so one seed is the same disaster at every N and only the team grows.

Designs (each runs without constraints, Constraints IDEAL, and under the realistic layer, natureenv/realtime.py
REALISTIC: decision latency from the call's token counts and the mesh radio):
  hierarchy        the flat raw-report coordinator: rescueenv/realtime.py RealRescue, unchanged (the E3 code path)
  hierarchy2       the scaled hierarchy: rescueenv/realtime.py RealRescue's two-level coordinator, unchanged: group
                   coordinators of about ten drones each (ceil(N / 10) groups of contiguous drone ids; 2, 4, 7, 13 and 26
                   groups at 16-256 drones) and a top coordinator that reads the groups' recommendations and gives each
                   group one site to prioritize; two levels at every size, as the frontier-span study's scaled hierarchy
                   up to 256 drones (fixed group size, two levels). Timing (the realistic layer's rule): the group calls
                   of a cycle run in parallel and last as long as the longest of them (natureenv/realtime.py
                   batch_seconds); their orders leave the base then; the top call follows, and the cycle ends when it
                   returns (D1 + D2 ticks; the next cycle starts at the next even tick after that).
  mosaic-11101-con-f10  Mosaic with contact relay and fade 10 (the frontier-span study's comparator,
                   rescueenv/frontier_span.py mosaic_cf_spec; rescueenv/evo_regimes.py _Mosaic on roost-v1). IDEAL:
                   exactly evo_regimes' MosaicRescue on the rt world (records pass between drones within radio range,
                   one hop per tick). REALISTIC: realtime.py's RealRoostRescue (each drone floods its own observations,
                   its status and, every 5 ticks, its coverage over the mesh radio; every node relays newer records; one
                   hop per tick, K messages per node and tick, losses; drones on the base pad exchange records by
                   contact) with the base station removed from the mesh: records pass only from drone to drone, never
                   through the base radio, which is what contact relay means once every message travels hop by hop.
  threshold2-v2    response thresholds (rescueenv/fixes.py threshold2-v2). IDEAL: exactly fixes.FixRescue on the rt
                   world. REALISTIC (added here; realtime.py did not include threshold designs): each drone sends its
                   reports to the base over the mesh as the coordinator's drones do (realtime.py publish: status,
                   own observations and coverage, at every change and at least every 5 ticks, every 3 when idle); the
                   base computes the stimuli from what has reached it (rescue: 2 x victims waiting on its board, capped
                   at 10; search: 10 x the unsearched share of its coverage; relay: 3 x the drones it has not heard from
                   for more than UNHEARD ticks, capped at 10, since the base cannot tell lost from unheard) and floods
                   one post per tick (the three stimuli, its two sites with most victims waiting and its coverage of the
                   16 areas). A drone reads the newest post that has reached it (the tick of the post is shown); its own
                   local stimulus (victims it sees) is threshold2's, unchanged.
Argon-run Mosaic (the optional arm) is the contact-Mosaic class with Gemini 4 Argon as the drones' model.

No line of rescueenv/realtime.py, natureenv/realtime.py, rescueenv/fixes.py, rescueenv/roost.py or rescueenv/evo_regimes.py
is edited (tests/test_realtime_crossing.py checks their hashes).
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from natureswarm.natureenv.realtime import IDEAL, Constraints, Msg

from . import realtime as RT
from .evo_regimes import _Mosaic
from .fixes import ORGS as FIX_ORGS, VERSIONS as FIX_VERSIONS, FixRescue
from .mission import N_SEARCH, SEARCH_MASK, TASKS
from .missions import ALL_MISSIONS
from .orgs import ORGS as BASE_ORGS, RescueOrg

SIZES = (16, 32, 64, 128, 256)
WORLDS = ("clustered", "wildfire")
MISSIONS = {}
for _w in WORLDS:
    for _n in SIZES:
        _base = ALL_MISSIONS[f"rescue-{_w}"]
        MISSIONS[f"rt-{_w}-{_n}"] = dataclasses.replace(_base, name=f"rt-{_w}-{_n}", family="realistic",
                                                        world=f"rescue-{_w}", n_drones=_n)

FLAT = "hierarchy"
SCALED = "hierarchy2"
MOSAIC_CF = "mosaic-11101-con-f10"
THRESHOLD2 = "threshold2-v2"
DESIGNS = (FLAT, SCALED, MOSAIC_CF, THRESHOLD2)
UNHEARD = 10          # threshold2 under the mesh: ticks without a report after which the base counts a drone as out of contact


def mission_name(world: str, n: int) -> str:
    return f"rt-{world}-{n}"


# ----------------------------------------------------------------------------- the scaled hierarchy
def h2_groups(n: int) -> int:
    """realtime.py hierarchy2: ceil(N / 10) groups of about ten drones (contiguous drone ids)."""
    return max(1, math.ceil(n / RT.GROUP))


# ----------------------------------------------------------------------------- Mosaic with contact relay
class ContactMosaicRescue(_Mosaic, RT.RealRoostRescue):
    """IDEAL: evo_regimes MosaicRescue on the rt world (contact merges between drones in radio range, one hop per tick).
    REALISTIC: RealRoostRescue's records over the mesh radio with the base station removed from the mesh."""

    def channels(self, t: int):
        if self.mesh is None:
            return _Mosaic.channels(self, t)
        return RT.RealRoostRescue.channels(self, t)

    def _contact(self) -> bool:
        return self.spec.relay == "contact" and self.mesh is not None

    def node_pos(self) -> dict:
        pos = super().node_pos()
        if self._contact():
            pos.pop(-1, None)
        return pos

    def docked(self) -> list:
        g = super().docked()
        return [x for x in g if x != -1] if self._contact() else g


# ----------------------------------------------------------------------------- threshold2 over the mesh radio
class _ThrRT:
    """threshold2 with its reports, the base's stimuli and the base's posts carried by the mesh radio (module
    docstring). Without the radio constraint the class is fixes.FixRescue."""

    def _thr_init(self):
        for d in self.drones:
            d.lstim = None              # (tick of the post, payload) of the newest base post this drone received
        self.thr = {"posts": 0, "posts_read": 0, "reads_without_post": 0, "post_age": 0}

    # -- base side
    def channels(self, t: int):
        if self.mesh is None:
            return super().channels(t)
        if self.org.kind != "threshold" or self.down(t):
            return
        waiting = sum(k.waiting for k in self.board.values())
        cov = float(((self.board_seen >= 0) & SEARCH_MASK).sum()) / N_SEARCH
        out = sum(1 for d in self.drones if t - self.bview.get(d.aid, {"t": -10 ** 6})["t"] > UNHEARD)
        self.stimuli = {"rescue": float(min(10, 2 * waiting)), "search": float(round(10 * (1 - cov))),
                        "relay": float(min(10, 3 * out))}

    def publish(self, t: int):
        if self.mesh is None or self.org.kind != "threshold":
            return super().publish(t)
        for d in self.drones:              # reports to the base: realtime.py publish() for the report designs
            if not d.alive:
                continue
            task = d.task or {}
            sig = (d.idle, task.get("kind"), task.get("sid"), task.get("area"),
                   tuple(sorted((sid, k.normal, k.trapped) for sid, k in d.known.items() if k.src == "self")))
            every = RT.IDLE_EVERY if d.idle else RT.REPORT_EVERY
            if sig != d.pub_sig or t - d.last_pub >= every:
                d.pub_sig, d.last_pub = sig, t
                st = "idle, awaiting orders" if d.idle else self.status(d)
                rep = {"aid": d.aid, "t": t, "tt": t + 0.9, "pos": d.pos, "status": st, "battery": int(d.battery),
                       "idle": d.idle, "sid": task.get("sid") if task.get("kind") in ("site", "stage") else None,
                       "obs": {sid: (k.normal, k.trapped, k.tick, k.hot) for sid, k in d.known.items() if k.src == "self"},
                       "seen": d.seen.copy()}
                self.mesh.post(d.aid, Msg(("report", d.aid), t, "up", rep, origin=d.aid, dest=-1), t)
        if t >= 0 and not self.down(t):    # the base's post of this tick (it leaves with the next tick's radio step)
            top = sorted(((k.waiting, -sid, sid) for sid, k in self.board.items() if k.waiting > 0), reverse=True)[:2]
            payload = {"stimuli": dict(self.stimuli), "top": {sid: self.board[sid] for _, _, sid in top},
                       "seen": self.board_seen.copy()}
            self.mesh.post(-1, Msg(("stim",), t, "flood", payload, origin=-1), t)
            self.thr["posts"] += 1

    def on_recv(self, node: int, m: Msg):
        if m.key[0] == "stim":
            if node == -1:
                return
            d = self.drones[node]
            if d.alive and (d.lstim is None or m.ver > d.lstim[0]):
                d.lstim = (m.ver, m.payload)
            return
        return super().on_recv(node, m)

    # -- drone side: the drone's newest post stands in for the base's live state while its options are built
    def options(self, d, t: int):
        if self.mesh is None or self.org.kind != "threshold":
            return super().options(d, t)
        live = (self.board, self.stimuli, self.board_seen, self.connected)
        post = d.lstim
        conn = dict(self.connected)
        if post is None:
            self.board, self.board_seen = {}, np.full_like(self.board_seen, -1)
            conn[d.aid] = False
            self.thr["reads_without_post"] += 1
        else:
            self.board, self.stimuli, self.board_seen = dict(post[1]["top"]), post[1]["stimuli"], post[1]["seen"]
            conn[d.aid] = True
            self.thr["posts_read"] += 1
            self.thr["post_age"] += t - post[0]
        self.connected = conn
        try:
            return super().options(d, t)
        finally:
            self.board, self.stimuli, self.board_seen, self.connected = live

    def threshold_text(self, d, t, places, offered) -> str:
        text = super().threshold_text(d, t, places, offered)
        if self.mesh is None:
            return text
        if d.lstim is None:
            return text.replace("You are out of radio range of the base and see no task stimuli.",
                                "No post of the base has reached you yet, so you see no task stimuli.")
        return text.replace("Task stimuli posted by the base (0-10):",
                            f"Task stimuli posted by the base at tick {d.lstim[0]} (0-10):")

    def run(self) -> dict:
        res = super().run()
        if self.mesh is not None:
            res["thr"] = dict(self.thr)
        return res


class Threshold2Rescue(_ThrRT, RT._Real, FixRescue):
    def __init__(self, cfg, org, engine, seed, spec, constraints: Constraints = IDEAL):
        FixRescue.__init__(self, cfg, org, engine, seed, spec)
        self._rt_init(constraints)
        self._thr_init()


# ----------------------------------------------------------------------------- make
MOSAIC_ORG = RescueOrg(MOSAIC_CF, "roost")


def mosaic_cf_spec():
    from .frontier_span import mosaic_cf_spec as spec
    return spec()


def make(mission: str, design: str, engine, seed: int, constraints: Constraints = IDEAL):
    """One episode's mission object: a MISSIONS world (or any realtime.py / RescueEnv mission) with one of DESIGNS."""
    cfg = MISSIONS[mission] if mission in MISSIONS else (RT.MISSIONS.get(mission) or ALL_MISSIONS[mission])
    if design == FLAT:
        return RT.RealRescue(cfg, BASE_ORGS["hierarchy"], engine, seed, constraints)
    if design == SCALED:
        return RT.RealRescue(cfg, RT.ORGS["hierarchy2"], engine, seed, constraints)
    if design == MOSAIC_CF:
        return ContactMosaicRescue(cfg, MOSAIC_ORG, engine, seed, mosaic_cf_spec(), constraints)
    if design == THRESHOLD2:
        return Threshold2Rescue(cfg, FIX_ORGS[THRESHOLD2], engine, seed, FIX_VERSIONS[THRESHOLD2], constraints)
    raise ValueError(f"design {design} is not part of the real-time crossing study")


def direct_reports(design: str, n: int) -> int:
    """The largest number of direct reports of any one agent (the span): the flat coordinator reads every drone; the
    scaled hierarchy's group coordinators read their group and the top coordinator reads every group."""
    if design == FLAT:
        return n
    if design == SCALED:
        G = h2_groups(n)
        return max(G, -(-n // G))
    return 0


__all__ = ["SIZES", "WORLDS", "MISSIONS", "DESIGNS", "FLAT", "SCALED", "MOSAIC_CF", "THRESHOLD2", "make", "mission_name",
           "h2_groups", "direct_reports", "TASKS"]
