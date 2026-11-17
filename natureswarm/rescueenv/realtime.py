"""[In the paper: RescueEnv under the realistic constraints (slow, lossy links). Names: docs/name_mapping.md]

Realistic-constraint RescueEnv (pre-registered in registrations/prereg_realistic.md).

RealRescue and RealRoostRescue add the constraint layer of natureenv/realtime.py to the standard drone mission:

latency   a drone's call occupies simulated time (natureenv.realtime.call_seconds): until its decision is ready the
          drone hovers ('think'), its battery drains and the fire and the victims go on. The coordinator is one
          process: one call at a time, and idle drones hover until its orders reach them.
radio     reports, orders, board entries, broadcast messages, roost records and neighbour beacons travel over the mesh
          radio (natureenv.realtime.Mesh) with the mission's radio range, one hop per tick, K messages per node and
          tick, and losses. The base station is one node of the mesh. Drones on the base pad (and the base) exchange
          everything by contact. Bee advertisements are shown at the base pad and ant marks are sensed on the ground,
          as in the standard mission: neither uses the radio.

Two designs are added for the comparison with the other world (both also run without constraints, Constraints IDEAL):
board       every drone's reports reach a shared board at the base; drones read it and decide for themselves
hierarchy2  group coordinators at the base, each for about ten drones (run in parallel), and a top coordinator that
            reads the groups' recommendations and asks each group to give priority to one victim site

With Constraints IDEAL the existing designs follow exactly the code paths of RescueMission and RoostRescue (tested in
tests/test_realtime.py); no existing mission or design changes.
"""
from __future__ import annotations

import dataclasses
import math
import random
import re
from types import SimpleNamespace

import numpy as np

from natureswarm.natureenv.common import FORMAT_RULES, Decision, parse_orders, stable_seed
from natureswarm.natureenv.realtime import IDEAL, ORDERS_PER_MSG, Constraints, Mesh, Msg, batch_seconds, to_ticks

from .mission import TASKS, Know, RescueConfig, RescueMission, reason_code  # noqa: F401
from .missions import ALL_MISSIONS
from .orgs import ORGS as BASE_ORGS, RescueOrg
from .roost import ORGS as ROOST_ORGS, VERSIONS as ROOST_VERSIONS, RoostRescue
from .world import AREAS, area_of, on_base, place

GROUP = 10            # drones per group coordinator (hierarchy2)
REPORT_EVERY = 5      # heartbeat of a drone's report (ticks); idle drones report every IDLE_EVERY ticks
IDLE_EVERY = 3
COVER_EVERY = 5       # the board's coverage map and the roost's coverage records are sent every this many ticks
BEACON_AGE = 2        # flock: a neighbour's beacon is used for this many ticks

NEW_ORGS = {"board": RescueOrg("board", "board"), "hierarchy2": RescueOrg("hierarchy2", "hierarchy2")}
NEW_GUIDE = {
    "board": ("Every drone's reports reach a shared board at the base station: the victim sites drones saw and the "
              "cells they searched. Drones connected to the base network read the board. There is no coordinator: "
              "each drone decides for itself."),
    "hierarchy2": ("Group coordinators at base each collect the reports of about ten drones and assign their work; a "
                   "top coordinator reads the group coordinators' recommendations and asks each group to give "
                   "priority to one victim site. Follow your group coordinator's orders."),
}
DESIGNS = ["solitary", "bee", "ant", "flock", "hierarchy", "hierarchy2", "board", "roost-v1", "broadcast"]
ORGS = {**{k: BASE_ORGS[k] for k in DESIGNS if k in BASE_ORGS}, **NEW_ORGS, "roost-v1": ROOST_ORGS["roost-v1"]}
COORD_KINDS = ("hierarchy", "hierarchy2")
REPORT_KINDS = ("hierarchy", "hierarchy2", "board")

# realistic missions: the worlds of rescue-clustered and rescue-wildfire with 32 and 64 drones
MISSIONS = {}
for _w in ("clustered", "wildfire"):
    for _n in (32, 64):
        _base = ALL_MISSIONS[f"rescue-{_w}"]
        MISSIONS[f"rt-{_w}-{_n}"] = dataclasses.replace(_base, name=f"rt-{_w}-{_n}", family="realistic",
                                                        world=f"rescue-{_w}", n_drones=_n)


def _group_of(aid: int, n: int) -> int:
    g = max(1, math.ceil(n / GROUP))
    return aid * g // n


def _num(label: str, text: str):
    m = re.findall(rf"{label}\s*[:=\-]\s*(?:option\s*)?#?\(?(\d+)", re.sub(r"[*_`]", "", text or ""), flags=re.I)
    return int(m[-1]) if m else None


class _Real:
    """The constraint layer for RescueMission and its subclasses (mixin; see the module docstring)."""

    def _rt_init(self, c: Constraints):
        self.c = c
        self.mesh = Mesh(c, self.seed, self.cfg.name + "/" + self.org.name, c.radio or self.cfg.comms) if c.network else None
        self.rt = {"wait_ticks": 0, "alive_ticks": 0, "think_ticks": 0, "decisions_delayed": 0, "orders_applied": 0,
                   "orders_stale": 0, "coord_cycles": 0, "coord_ticks": 0, "reports_at_base": 0, "report_age": 0}
        self.first_action = {}
        self.bview = {}                 # coordinator's view: aid -> latest report received at base
        self.ordered = {}               # aid -> report tick the last order was based on
        self.outbox = []                # (emission tick, [order dicts]) of coordinator orders not yet sent
        self.coord_free = 0             # first tick at which the coordinator can start its next call
        self.focus = {}                 # hierarchy2: group -> site id the top coordinator asked it to prioritize
        self.h2_log = []
        self._omsg = 0
        for d in self.drones:
            d.pending_order = None
            d.idle_since = -1.0         # when the drone last became idle (events during movement count as t + 0.5)
            d.last_pub = -10 ** 6
            d.pub_sig = None
            d.lboard = {}               # board: this drone's copy of the shared board
            d.lcov = None
            d.lcov_tick = -1
            d.nview = {}                # flock: aid -> (tick received, beacon)
            d.pub_obs = {}              # roost: sid -> tick of the own observation last sent

    @property
    def ideal(self) -> bool:
        return not self.c.latency and not self.c.network

    # ================================================================ prompt helpers for the new designs
    def system(self, d):
        if self.org.kind not in NEW_GUIDE:
            return super().system(d)
        c = self.cfg                                     # RescueMission.system with the new design's instruction
        fire = ("A fire is spreading: it kills the victims it reaches and destroys drones caught in it, and flying "
                "next to the flames risks heat damage. " if c.fire_ignitions > 0 else "There is no fire in this mission. ")
        return (f"You are drone {d.aid} of {c.n_drones} search-and-rescue drones working from one base station after "
                f"an earthquake. The area is 35 by 35 cells with the base in the middle. You fly up to {c.speed} "
                f"cells per tick and spot victims within {c.sense} cells. Most victims are rescued when one drone hovers "
                "over them for two ticks; victims trapped under rubble need two drones there at once. " + fire +
                f"Your battery lasts {c.battery} ticks of flight; you recharge at base, and the autopilot flies you "
                f"home when it runs low. Radios reach {c.comms:.0f} cells, and drones relay for each other. The team's "
                "goal is to rescue as many victims as possible, as early as possible. " + NEW_GUIDE[self.org.kind])

    def idle(self, d, reason: str):
        super().idle(d, reason)
        d.idle_since = self._t + 0.5

    def status(self, o) -> str:
        if o.alive and o.task and o.task.get("kind") == "think":
            return "deciding what to do next"
        return super().status(o)

    # ================================================================ one tick
    def step(self, t: int):
        if self.ideal and self.org.kind not in NEW_ORGS:
            return super().step(t)
        self._t = t
        self._bfs = {}
        self.set_fire(t)
        self.hazard(t)
        self.radio()
        if self.mesh is not None:
            if t == 0:
                self.publish(-1)                 # what every drone announces before the mission starts
            self.mesh.step(t, self.node_pos(), self.on_recv)
            self.mesh.contact(self.docked(), self.on_recv, t)
        self.channels(t)
        self.decide(t)
        self.move(t)
        self.work(t)
        self.batteries(t)
        for d in self.drones:          # a drone that thinks on the base pad keeps charging
            if d.alive and d.task and d.task.get("kind") == "think" and on_base(d.pos):
                d.battery = min(float(self.cfg.battery), d.battery + self.cfg.battery / self.cfg.recharge)
        for d in self.drones:
            if d.alive:
                self.counts["alive_ticks"] += 1
                self.counts["link_ticks"] += int(bool(self.connected.get(d.aid)))
        total = len(self.victims)
        self.curve.append(round(sum(1 for v in self.victims if v.state == "rescued") / total, 4))
        if t % 5 == 4:
            self.cov_curve.append(round(float(self.ever[self.search_mask()].mean()), 4))
        if t % 2 == 0:
            self.trace.append([(d.pos[0], d.pos[1], int(d.alive)) for d in self.drones])
        if self.mesh is not None:
            self.publish(t)

    @staticmethod
    def search_mask():
        from .world import SEARCH_MASK
        return SEARCH_MASK

    def _observe(self, t: int):
        """Waiting measure, after the decisions of the tick: alive drones that neither move nor work because they wait
        for their own decision or for orders (idle or thinking)."""
        for d in self.drones:
            if d.alive:
                self.rt["alive_ticks"] += 1
                if d.idle or (d.task and d.task.get("kind") == "think"):
                    self.rt["wait_ticks"] += 1

    def assign(self, d, choice, t, src_override=None):
        self.first_action.setdefault(d.aid, t)
        return super().assign(d, choice, t, src_override)

    # ================================================================ radio plumbing
    def node_pos(self) -> dict:
        pos = {d.aid: d.pos for d in self.drones if d.alive}
        if not self.down(self._t):
            pos[-1] = (0, 0)
        return pos

    def docked(self) -> list:
        g = [d.aid for d in self.drones if d.alive and on_base(d.pos)]
        return g + ([-1] if g and not self.down(self._t) else [])

    def on_recv(self, node: int, m: Msg):
        kind = m.key[0]
        if node == -1:
            if kind == "report":
                self.base_report(m.payload)
            return
        d = self.drones[node]
        if not d.alive:
            return
        if kind == "orders":
            orders, seen = m.payload
            for o in orders:
                if o["aid"] == node and (d.pending_order is None or o["based_on"] > d.pending_order["based_on"]):
                    d.pending_order = dict(o, seen=seen)
        elif kind == "board":
            sid, k = m.payload
            cur = d.lboard.get(sid)
            if cur is None or k.tick >= cur.tick:
                d.lboard[sid] = k
        elif kind == "cov":
            if m.ver > d.lcov_tick:
                d.lcov, d.lcov_tick = m.payload, m.ver
        elif kind == "msg":
            d.inbox.append(m.payload)
            self.counts["deliveries"] += 1
        elif kind == "beacon":
            d.nview[m.payload.aid] = (self._t, m.payload)
        else:
            self.roost_recv(d, m)

    def roost_recv(self, d, m):
        pass

    def base_report(self, r: dict):
        """A drone's report reaches the base: the coordinator's view, the board and the coverage map are updated."""
        cur = self.bview.get(r["aid"])
        self.rt["reports_at_base"] += 1
        self.rt["report_age"] += self._t - r["t"]
        if cur is not None and cur["t"] >= r["t"]:
            return
        self.bview[r["aid"]] = r
        self.last_report[r["aid"]] = (r["t"], r["pos"], r["status"], r["battery"])
        for sid, (n, k, tk, hot) in r["obs"].items():
            if sid not in self.board or tk >= self.board[sid].tick:
                self.board[sid] = Know(self.sites[sid].pos, n, k, tk, "base", hot)
                if self.org.kind == "board" and self.mesh is not None:
                    self.mesh.post(-1, Msg(("board", sid), tk, "flood", (sid, self.board[sid]), origin=-1), self._t)
        np.maximum(self.board_seen, r["seen"], out=self.board_seen)

    def publish(self, t: int):
        """What each drone sends at the end of the tick (it leaves with the next tick's radio step)."""
        kind = self.org.kind
        for d in self.drones:
            if not d.alive:
                continue
            if kind in REPORT_KINDS:
                task = d.task or {}
                sig = (d.idle, task.get("kind"), task.get("sid"), task.get("area"),
                       tuple(sorted((sid, k.normal, k.trapped) for sid, k in d.known.items() if k.src == "self")))
                every = IDLE_EVERY if d.idle else REPORT_EVERY
                if sig != d.pub_sig or t - d.last_pub >= every:
                    d.pub_sig, d.last_pub = sig, t
                    st = "idle, awaiting orders" if d.idle else self.status(d)
                    rep = {"aid": d.aid, "t": t, "tt": t + 0.9, "pos": d.pos, "status": st, "battery": int(d.battery), "idle": d.idle,
                           "sid": task.get("sid") if task.get("kind") in ("site", "stage") else None,
                           "obs": {sid: (k.normal, k.trapped, k.tick, k.hot) for sid, k in d.known.items() if k.src == "self"},
                           "seen": d.seen.copy()}
                    self.mesh.post(d.aid, Msg(("report", d.aid), t, "up", rep, origin=d.aid, dest=-1), t)
            elif kind == "flock":
                b = SimpleNamespace(aid=d.aid, pos=d.pos, alive=True, idle=d.idle,
                                    task=None if d.task is None else dict(d.task))
                self.mesh.post(d.aid, Msg(("beacon", d.aid), t, "local", b, origin=d.aid), t)
        if kind == "board" and t % COVER_EVERY == 0 and not self.down(t):
            self.mesh.post(-1, Msg(("cov",), t, "flood", self.board_seen.copy(), origin=-1), t)
        self.roost_publish(t)

    def roost_publish(self, t: int):
        pass

    # ================================================================ channels
    def channels(self, t: int):
        kind = self.org.kind
        if kind in NEW_ORGS and self.mesh is None:
            if not self.down(t):
                self.ideal_board(t)
            return
        if kind in REPORT_KINDS and self.mesh is not None:
            return                               # the base learns only what the reports that reach it carry
        super().channels(t)

    def ideal_board(self, t: int):
        """Idealized channels of the report designs: every connected drone's observations reach the base at once (the
        code of RescueMission.channels for the hierarchy)."""
        for d in self.drones:
            if self.connected.get(d.aid):
                for sid, k in d.known.items():
                    if k.src == "self" and (sid not in self.board or k.tick >= self.board[sid].tick):
                        self.board[sid] = Know(k.pos, k.normal, k.trapped, k.tick, "base")
                np.maximum(self.board_seen, d.seen, out=self.board_seen)
                self.last_report[d.aid] = (t, d.pos, self.status(d), int(d.battery))

    # ================================================================ decisions of the drones
    def decide(self, t: int):
        if self.org.kind in COORD_KINDS:
            if self.ideal and self.org.kind == "hierarchy":
                super().decide(t)
            else:
                self.decide_coord(t)
            return self._observe(t)
        if self.ideal and self.org.kind != "board":
            super().decide(t)
            return self._observe(t)
        self.decide_inner(t)
        self._observe(t)

    def decide_inner(self, t: int):
        for d in self.drones:
            if d.alive and d.task and d.task.get("kind") == "think" and d.task["until"] <= t:
                pend = d.task["pending"]
                d.task, d.idle = None, False
                self.apply(d, pend, t)
        idle = [d for d in self.drones if d.alive and d.idle]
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
            body = (f"Tick {t} of {self.cfg.ticks}. Battery: {int(d.battery)} ticks of flight left.\n"
                    f"{self.where_line(d)}\nYou have rescued {d.rescued} victim{'s' if d.rescued != 1 else ''} so far.\n"
                    f"{self.fire_line(d)}Since your last decision: {' '.join(d.notes + [d.reason])}\n{text}Options:\n"
                    + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(opts))
                    + f"\n\n{FORMAT_RULES}\n{ask}DECISION: <option number>")
            dec = Decision(d.aid, t, self.system(d), body, len(opts), tuple(fields), want_message=want, default=len(opts))
            batch.append((d, opts, dec, ad, mk))
        self.engine.run([b[2] for b in batch])
        for d, opts, dec, ad, mk in batch:
            D = to_ticks(getattr(dec, "seconds", 0.0), self.c, self.seed, self.cfg.name, self.org.name, d.aid, t) \
                if self.c.latency else 0
            if D <= 0:
                self.apply(d, (opts, dec, ad, mk, t), t)
            else:
                d.idle = False
                d.task = {"kind": "think", "until": t + D, "pending": (opts, dec, ad, mk, t)}
                self.rt["think_ticks"] += D
                self.rt["decisions_delayed"] += 1

    def apply(self, d, pend, t: int):
        """A drone's decision takes effect (RescueMission.decide, after the call)."""
        opts, dec, ad, mk, t0 = pend
        self.counts["decisions"] += 1
        d.decisions += 1
        out = dec.out
        choice = opts[out["decision"] - 1]
        self.choices.append((t0, d.aid, reason_code(d.reason), choice[0],
                             choice[1][2] if choice[0] == "site" else "", int(out.get("parsed", True))))
        self.post(d, out, ad, mk, t)
        self.assign(d, choice, t)

    def post(self, d, out: dict, ad, mk, t: int):
        if self.org.kind == "broadcast" and self.mesh is not None:
            msg = (out.get("message") or "").strip()
            focus = [(max(abs(d.pos[0] - k.pos[0]), abs(d.pos[1] - k.pos[1])), sid) for sid, k in d.known.items()
                     if k.src == "self" and k.waiting > 0]
            sid = min(focus)[1] if focus else None
            self.counts["messages"] += 1
            self.mesh.post(d.aid, Msg(("msg", d.aid, t), t, "flood", (t, d.aid, sid, (msg or "(no text)")[:160]),
                                      origin=d.aid), t)
            if on_base(d.pos):
                self.mesh.contact(self.docked(), self.on_recv, t)
            return
        return super().post(d, out, ad, mk, t)

    # ================================================================ options
    def neighbours(self, d):
        if self.mesh is None or self.org.kind != "flock":
            return super().neighbours(d)
        cand = [b for tr, b in d.nview.values() if self._t - tr <= BEACON_AGE and b.aid != d.aid]
        cand.sort(key=lambda o: (((o.pos[0] - d.pos[0]) ** 2 + (o.pos[1] - d.pos[1]) ** 2), o.aid))
        return cand[: self.org.neighbours]

    def options(self, d, t: int):
        if self.org.kind != "board":
            return super().options(d, t)
        return self.board_options(d, t)

    def board_view(self, d, t: int):
        """(sites {sid: Know}, coverage map or None, tick of the copy) of the board as this drone can read it."""
        if self.mesh is None:
            if self.down(t) or not self.connected.get(d.aid):
                return None, None, None
            return self.board, self.board_seen, t
        return d.lboard, d.lcov, d.lcov_tick

    def board_options(self, d, t: int):
        rng = random.Random(stable_seed(self.seed, d.aid, t, "order"))
        areas = list(range(16))
        rng.shuffle(areas)
        board, cov, tick = self.board_view(d, t)
        if cov is not None:
            np.maximum(d.seen, cov, out=d.seen)          # reading the board, the drone learns where others searched
        opts = [("search", a, f"Search the {AREAS[a]} area (you and the board have seen {self.seen_pct(d.seen, a)}% of "
                               "its cells)") for a in areas]
        places, offered = [], set()
        for sid, k in d.known.items():
            if k.waiting > 0:
                places.append(self.site_option(d, sid, k, t))
                offered.add(sid)
            elif k.src == "self":
                offered.add(sid)
        lines = []
        if board is not None:
            for sid in sorted(board, key=lambda s: (board[s].tick, s)):
                k = board[sid]
                if k.waiting <= 0:
                    continue
                lines.append(f"- the site {place(k.pos)}: {self.counts_text(k.normal, k.trapped)} (reported at tick {k.tick})"
                             + self.fire_note(k.pos))
                if sid not in offered:
                    offered.add(sid)
                    places.append(("site", (sid, k.pos, "base"),
                                   self.goto_label(d, sid, "base", f"{self.counts_text(k.normal, k.trapped)} at tick {k.tick}")))
        if board is None:
            text = ("The base station is down, so you cannot read the board.\n" if self.down(t)
                    else "You are out of radio range of the base network and cannot read the board.\n")
        elif self.mesh is not None:
            text = ("Victim sites on your copy of the shared board" + (f" (coverage updated at tick {tick})" if tick >= 0 else "")
                    + ":\n" + ("\n".join(lines) if lines else "none") + "\n")
        else:
            text = "Victim sites on the shared board:\n" + ("\n".join(lines) if lines else "none") + "\n"
        rng.shuffle(places)
        opts += places
        if not on_base(d.pos):
            opts.append(("relay", None, f"Hold position here as a radio relay for {self.cfg.relay_ticks} ticks"))
        opts.append(("return", None, "Wait at base for 2 ticks" if on_base(d.pos) else "Return to base to recharge"))
        self.check_provenance(d, opts, t)
        return opts, text

    def check_provenance(self, d, opts: list, t: int):
        if self.org.kind not in NEW_ORGS:
            return super().check_provenance(d, opts, t)
        for kind, payload, label in opts:
            if kind != "site":
                continue
            sid, pos, src = payload
            self.audit["site_options"] += 1
            s = self.sites[sid]
            bad = src not in ("self", "base") or s.appears > t or self.detected.get(sid, 10 ** 9) > t
            if src == "self" and (sid not in d.known or d.known[sid].src != "self"):
                bad = True
            if src == "base":
                board, _, _ = self.board_view(d, t)
                if (board is None or sid not in board) and not (sid in d.known and d.known[sid].src == "base"):
                    bad = True
            if bad:
                self.audit["violations"] += 1
                if len(self.audit["examples"]) < 5:
                    self.audit["examples"].append((t, d.aid, sid, src, label))

    # ================================================================ coordinators
    def decide_coord(self, t: int):
        for d in self.drones:
            if d.alive and d.task and d.task["kind"] == "reconnect" and self.connected[d.aid]:
                d.idle, d.task = True, None
                d.idle_since = t - 0.5
        for d in [x for x in self.drones if x.alive and x.idle]:
            if not self.connected[d.aid]:
                d.idle, d.task = False, {"kind": "reconnect"}
                d.notes.append("You were out of radio range and flew back toward base for orders.")
        if self.mesh is not None:                         # orders that reached a drone are carried out
            for d in self.drones:
                o, d.pending_order = d.pending_order, None
                if o is None or not d.alive:
                    continue
                if d.idle and o["based_on"] >= d.idle_since:
                    self.apply_order(d, o, t)
                else:
                    self.rt["orders_stale"] += 1
        if t >= self.coord_free and t % self.cfg.coord_every == 0:
            view, ready = self.coord_view(t)
            if ready:
                if self.org.kind == "hierarchy":
                    D = self.coord_call(view, ready, t, None)
                else:
                    D = self.coord_h2(view, ready, t)
                self.coord_free = t + max(1, D)
                self.rt["coord_cycles"] += 1
                self.rt["coord_ticks"] += D
        self.emit(t)

    def coord_view(self, t: int):
        """(view, ready): per drone (report tick, position, status text, battery, heading-to site) as the coordinator
        knows it, and the drones it can order now (idle and not yet ordered since their latest report)."""
        view = {}
        if self.mesh is None:
            for o in self.drones:
                if o.alive and self.connected[o.aid]:
                    sid = o.task.get("sid") if o.task and o.task["kind"] in ("site", "stage") else None
                    view[o.aid] = {"t": t, "pos": o.pos, "status": self.status(o), "battery": int(o.battery),
                                   "idle": o.idle, "sid": sid, "live": True}
                elif o.aid in self.last_report:
                    tk, pos, st, b = self.last_report[o.aid]
                    view[o.aid] = {"t": tk, "pos": pos, "status": st, "battery": b, "idle": False, "sid": None,
                                   "live": False}
            ready = [o.aid for o in self.drones if o.alive and o.idle and self.connected[o.aid]
                     and self.ordered.get(o.aid, -10) < o.idle_since]
            return view, ready
        for aid, r in self.bview.items():
            view[aid] = dict(r, live=False)
        ready = [aid for aid, r in sorted(self.bview.items()) if r["idle"] and self.ordered.get(aid, -10) < r["tt"]]
        return view, ready

    def drone_lines(self, view: dict, ready: list, members, t: int) -> list:
        lines = []
        for o in members:
            v = view.get(o.aid)
            if v is None:
                lines.append(f"- drone {o.aid}: " + ("out of radio range of the base, no report received yet" if self.mesh is not None
                                                     else "out of radio range, no report yet"))
            elif v["live"]:
                lines.append(f"- drone {o.aid}: {'at base' if on_base(v['pos']) else place(v['pos'])}, battery {v['battery']} "
                             f"ticks, {'idle, awaiting orders' if o.aid in ready else v['status']}")
            elif self.mesh is None:
                lines.append(f"- drone {o.aid}: out of radio range since tick {v['t']} (last report: "
                             f"{'at base' if on_base(v['pos']) else place(v['pos'])}, {v['status']})")
            else:
                lines.append(f"- drone {o.aid}: {'at base' if on_base(v['pos']) else place(v['pos'])}, battery {v['battery']} "
                             f"ticks, {'idle, awaiting orders' if o.aid in ready else v['status']} (report from tick {v['t']})")
        return lines

    def site_lines(self, view: dict, t: int):
        sites = sorted((sid for sid, k in self.board.items() if k.waiting > 0), key=lambda s: (self.board[s].tick, s))
        out = []
        for sid in sites:
            k = self.board[sid]
            h = sum(1 for v in view.values() if v.get("sid") == sid and (v["live"] or self.mesh is not None))
            out.append(f"- the site {place(k.pos)}: {self.counts_text(k.normal, k.trapped)} (reported at tick {k.tick}); "
                       f"{h} drone{'s' if h != 1 else ''} heading there or working there{self.fire_note(k.pos)}")
        return sites, out

    def fire_text(self) -> str:
        if self.cfg.fire_ignitions <= 0:
            return ""
        areas_on_fire = sorted({area_of((int(x), int(y))) for x, y in zip(*self._fire_xy)} - {-1})
        return ("Fire: burning in the " + ", ".join(AREAS[a] for a in areas_on_fire) + " area"
                + ("s" if len(areas_on_fire) > 1 else "") + ".\n") if areas_on_fire else "Fire: nothing is burning now.\n"

    def menu(self, sites: list, t: int, g=None):
        rng = random.Random(stable_seed(self.seed, t, "coord-order") if g is None else stable_seed(self.seed, t, g, "coord-order"))
        areas = list(range(16))
        rng.shuffle(areas)
        menu = [("search", a, f"Search the {AREAS[a]} area") for a in areas]
        places = [("site", (sid, self.board[sid].pos, "base"), f"Go to the site {place(self.board[sid].pos)} and rescue the victims there")
                  for sid in sites]
        rng.shuffle(places)
        menu += places
        menu.append(("relay", None, f"Hold position as a radio relay for {self.cfg.relay_ticks} ticks"))
        menu.append(("return", None, "Return to base to recharge (at base: wait 2 ticks)"))
        return menu

    def coord_call(self, view: dict, ready: list, t: int, _):
        """The coordinator's call (RescueMission.coordinate) on what it knows; its orders leave after its latency."""
        sites, slines = self.site_lines(view, t)
        lines = self.drone_lines(view, ready, self.drones, t)
        cov = ", ".join(f"{AREAS[a]} {self.seen_pct(self.board_seen, a)}%" for a in range(16))
        menu = self.menu(sites, t)
        body = (f"Tick {t} of {self.cfg.ticks}.\n{self.fire_text()}Drones:\n" + "\n".join(lines)
                + "\nVictim sites reported to base:\n" + ("\n".join(slines) if slines else "none")
                + f"\nArea coverage known to base: {cov}.\n"
                + "\nIdle drones awaiting orders: " + ", ".join(str(a) for a in ready) + ".\n"
                + "Options for every idle drone (the same numbers for all drones):\n"
                + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(menu))
                + "\n\nAssign every idle drone one option.\n" + FORMAT_RULES.replace("each on its own line", "one per drone")
                + "\n" + "\n".join(f"DRONE {a}: <option number>" for a in ready))
        dec = Decision(-1, t, self.coord_system(), body, len(menu), (), default=1)
        keep = self.engine.max_output_tokens
        self.engine.max_output_tokens = max(keep, 600, 40 * len(ready))
        self.engine.run([dec])
        self.engine.max_output_tokens = keep
        self.counts["coord_calls"] += 1
        D = to_ticks(getattr(dec, "seconds", 0.0), self.c, self.seed, self.cfg.name, self.org.name, -1, t) if self.c.latency else 0
        self.queue_orders(dec, menu, ready, view, t, D)
        return D

    def queue_orders(self, dec, menu, ready, view, t, D):
        if self.engine.policy is not None:
            got = {a: dec.out[f"drone{a}"] for a in ready if dec.out.get(f"drone{a}") is not None}
        else:
            got = parse_orders(dec.raw, "DRONE", list(ready))
        miss = sum(1 for a in ready if not 1 <= got.get(a, 0) <= len(menu))
        self.counts["unread_orders"] += miss
        self.engine.order_failures += miss
        orders = []
        for a in ready:
            n = got.get(a, len(menu))
            choice = menu[n - 1] if 1 <= n <= len(menu) else menu[-1]
            k = None
            if choice[0] == "site":
                b = self.board[choice[1][0]]
                k = (b.pos, b.normal, b.trapped, b.tick)
            based = view[a]["tt"] if self.mesh is not None else t
            orders.append({"aid": a, "choice": choice, "know": k, "based_on": based, "t": t, "ok": int(1 <= n <= len(menu))})
            self.ordered[a] = based
        self.outbox.append((t + D, orders, self.board_seen.copy()))

    def emit(self, t: int):
        """Orders whose call has finished leave the base: carried out at once without the radio constraint, or sent
        over the mesh in messages of ORDERS_PER_MSG orders (and handed over by contact on the base pad)."""
        due = [x for x in self.outbox if x[0] <= t]
        self.outbox = [x for x in self.outbox if x[0] > t]
        for _, orders, seen in due:
            if self.mesh is None:
                for o in orders:
                    d = self.drones[o["aid"]]
                    if d.alive and d.idle and self.connected.get(d.aid) and o["based_on"] >= d.idle_since:
                        self.apply_order(d, dict(o, seen=seen), t)
                    else:
                        self.rt["orders_stale"] += 1
                continue
            if self.down(t):
                continue
            for i in range(0, len(orders), ORDERS_PER_MSG):
                self._omsg += 1
                self.mesh.post(-1, Msg(("orders", self._omsg), t, "flood",
                                       (orders[i:i + ORDERS_PER_MSG], seen), origin=-1), t)
            self.mesh.contact(self.docked(), self.on_recv, t)
            for d in self.drones:                         # drones on the pad carry out their orders at once
                o = d.pending_order
                if o is not None and on_base(d.pos) and d.alive:
                    d.pending_order = None
                    if d.idle and o["based_on"] >= d.idle_since:
                        self.apply_order(d, o, t)
                    else:
                        self.rt["orders_stale"] += 1

    def apply_order(self, d, o: dict, t: int):
        choice = o["choice"]
        np.maximum(d.seen, o["seen"], out=d.seen)             # the order comes with the base's map
        if choice[0] == "site":
            sid = choice[1][0]
            pos, n, k, tk = o["know"]
            d.known[sid] = Know(pos, n, k, tk, "base")
        self.counts["decisions"] += 1
        self.rt["orders_applied"] += 1
        self.choices.append((o["t"], d.aid, reason_code(d.reason), choice[0], "base" if choice[0] == "site" else "", o["ok"]))
        self.assign(d, choice, t)

    # ---------------------------------------------------------------- hierarchy2
    def h2_system(self) -> str:
        return self.coord_system().replace(
            "You coordinate a team of", "You coordinate one group of about ten drones in a team of").replace(
            "You read the drones' reports and assign each idle drone one option.",
            "You read your group's reports and assign each idle drone of your group one option; a top coordinator reads "
            "the groups' recommendations and asks each group to give priority to one victim site.")

    def coord_h2(self, view: dict, ready: list, t: int) -> int:
        n = self.cfg.n_drones
        G = max(1, math.ceil(n / GROUP))
        sites, slines = self.site_lines(view, t)
        cov = ", ".join(f"{AREAS[a]} {self.seen_pct(self.board_seen, a)}%" for a in range(16))
        decs, metas = [], []
        for g in range(G):
            members = [o for o in self.drones if _group_of(o.aid, n) == g]
            rg = [a for a in ready if _group_of(a, n) == g]
            if not rg:
                continue
            menu = self.menu(sites, t, g)
            focus = ""
            fs = self.focus.get(g)
            if fs is not None and fs in self.board and self.board[fs].waiting > 0:
                focus = f"The top coordinator asks your group to give priority to the site {place(self.board[fs].pos)}.\n"
            body = (f"Tick {t} of {self.cfg.ticks}. You coordinate group {g + 1} of {G}: {len(members)} of the team's {n} "
                    f"drones.\n{self.fire_text()}Drones of your group:\n" + "\n".join(self.drone_lines(view, rg, members, t))
                    + "\nVictim sites reported to base:\n" + ("\n".join(slines) if slines else "none")
                    + f"\nArea coverage known to base: {cov}.\n" + focus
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
        D1 = to_ticks(batch_seconds(decs), self.c, self.seed, self.cfg.name, self.org.name, -2, t) if self.c.latency else 0
        recs = []
        for (g, members, rg, menu), dec in zip(metas, decs):
            self.queue_orders(dec, menu, rg, view, t, D1)
            r = dec.out.get("recommend") if self.engine.policy is not None else _num("RECOMMEND", dec.raw)
            r = int(r or 0)
            recs.append((g, members, menu[r - 1][1][0] if 1 <= r <= len(menu) and menu[r - 1][0] == "site" else None))
        D2 = self.top_call(recs, sites, view, t, G) if sites else 0
        return D1 + D2

    def top_call(self, recs: list, sites: list, view: dict, t: int, G: int) -> int:
        lines = []
        for g, members, sid in recs:
            lines.append(f"- group {g + 1} ({len(members)} drones): its coordinator recommends "
                         + (f"the site {place(self.board[sid].pos)}" if sid is not None else "no site"))
        menu = list(sites)
        heads = {sid: sum(1 for v in view.values() if v.get("sid") == sid) for sid in menu}
        body = (f"Tick {t} of {self.cfg.ticks}. You are the top coordinator of {self.cfg.n_drones} search-and-rescue drones "
                f"in {G} groups of about {GROUP}, each with its own coordinator at base.\n{self.fire_text()}"
                "Recommendations of the group coordinators that assigned drones now:\n" + "\n".join(lines)
                + "\n\nVictim sites reported to base:\n"
                + "\n".join(f"{i + 1}. The site {place(self.board[s].pos)}: {self.counts_text(self.board[s].normal, self.board[s].trapped)} "
                            f"(reported at tick {self.board[s].tick}); {heads[s]} drone{'s' if heads[s] != 1 else ''} heading "
                            f"there or working there" for i, s in enumerate(menu))
                + "\n\nGive every group one victim site to prioritize (0 for none).\n"
                + FORMAT_RULES.replace("each on its own line", "one per group") + "\n"
                + "\n".join(f"GROUP {g + 1}: <option number, or 0>" for g in range(G)))
        dec = Decision(-1, t, "You are the top coordinator of a team of search-and-rescue drones after an earthquake. The "
                       "goal is to rescue as many victims as possible, as early as possible.", body, len(menu), (), default=0)
        keep = self.engine.max_output_tokens
        self.engine.max_output_tokens = max(keep, 600)
        self.engine.run([dec])
        self.engine.max_output_tokens = keep
        self.counts["coord_calls"] += 1
        if self.engine.policy is not None:
            got = {g + 1: dec.out.get(f"group{g + 1}") for g in range(G)}
        else:
            got = parse_orders(dec.raw, "GROUP", list(range(1, G + 1)))
        for g in range(G):
            k = got.get(g + 1) or 0
            if 1 <= k <= len(menu):
                self.focus[g] = menu[k - 1]
            else:
                self.focus.pop(g, None)
        self.h2_log.append([t, [-1 if s is None else s for _, _, s in recs], [self.focus.get(g, -1) for g in range(G)]])
        return to_ticks(getattr(dec, "seconds", 0.0), self.c, self.seed, self.cfg.name, self.org.name, -1, t) if self.c.latency else 0

    # ================================================================ results
    def run(self) -> dict:
        res = super().run()
        n = self.cfg.n_drones
        fa = [self.first_action.get(d.aid, self.cfg.ticks) for d in self.drones]
        res["realtime"] = {"constraints": self.c.name, "first_action": sum(fa) / n, "first_action_max": max(fa),
                           "wait_share": self.rt["wait_ticks"] / max(1, self.rt["alive_ticks"]), **self.rt,
                           "mesh": dict(self.mesh.stats) if self.mesh is not None else None}
        if self.org.kind == "hierarchy2":
            res["h2_log"] = self.h2_log
        return res


class RealRescue(_Real, RescueMission):
    def __init__(self, cfg, org, engine, seed, constraints: Constraints = IDEAL):
        RescueMission.__init__(self, cfg, org, engine, seed)
        self._rt_init(constraints)
        if org.kind not in ("solitary", "bee", "ant", "flock", "hierarchy", "broadcast", "board", "hierarchy2"):
            raise ValueError(f"design {org.name} is not part of the realistic-constraint study")


class RealRoostRescue(_Real, RoostRescue):
    """roost-v1 with its records carried by the mesh radio: each drone floods its own observations, its status and
    (every COVER_EVERY ticks) its coverage map; every node relays newer records; drones on the base pad exchange their
    records by contact. Without the radio constraint it is RoostRescue."""

    def __init__(self, cfg, org, engine, seed, spec, constraints: Constraints = IDEAL):
        RoostRescue.__init__(self, cfg, org, engine, seed, spec)
        self._rt_init(constraints)
        for d in self.drones:
            d.pub_status = None

    def channels(self, t: int):
        if self.mesh is None:
            return RoostRescue.channels(self, t)
        RescueMission.channels(self, t)
        for d in self.drones:
            if not d.alive:
                continue
            for sid, k in d.known.items():
                if k.src == "self":
                    cur = self.store[d.aid].setdefault(sid, {}).get(d.aid)
                    if cur is None or k.tick >= cur[2]:
                        self.store[d.aid][sid][d.aid] = (k.normal, k.trapped, k.tick)
            task_sid = d.task.get("sid") if d.task and d.task["kind"] in ("site", "stage") else None
            self.heard[d.aid][d.aid] = (t, self.status(d), task_sid, self.calling(d) if self.spec.pairing else False)

    def roost_publish(self, t: int):
        for d in self.drones:
            if not d.alive:
                continue
            for sid, k in d.known.items():
                if k.src == "self" and d.pub_obs.get(sid, -1) < k.tick:
                    d.pub_obs[sid] = k.tick
                    self.mesh.post(d.aid, Msg(("obs", sid, d.aid), k.tick, "flood", (sid, d.aid, k.normal, k.trapped, k.tick),
                                              origin=d.aid), t)
            if self.spec.status:
                h = self.heard[d.aid].get(d.aid)
                if h is not None:
                    sig = h[1:]
                    if sig != d.pub_status or t - d.last_pub >= REPORT_EVERY:
                        d.pub_status, d.last_pub = sig, t
                        self.mesh.post(d.aid, Msg(("status", d.aid), t, "flood", (d.aid,) + tuple(h), origin=d.aid), t)
            if self.spec.coverage and t % COVER_EVERY == 0:
                self.mesh.post(d.aid, Msg(("seen", d.aid), t, "flood", d.seen.copy(), origin=d.aid), t)

    def roost_recv(self, d, m):
        kind = m.key[0]
        if kind == "obs":
            sid, oa, n, k, tk = m.payload
            cur = self.store[d.aid].setdefault(sid, {}).get(oa)
            if cur is None or tk > cur[2]:
                self.store[d.aid][sid][oa] = (n, k, tk)
                self.counts["roost_merges"] += 1
        elif kind == "status":
            oa, tk, st, sid, call = m.payload
            cur = self.heard[d.aid].get(oa)
            if cur is None or tk > cur[0]:
                self.heard[d.aid][oa] = (tk, st, sid, call)
        elif kind == "seen" and self.spec.coverage:
            np.maximum(d.seen, m.payload, out=d.seen)


def make(mission: str, org_name: str, engine, seed: int, constraints: Constraints = IDEAL):
    """A realistic-constraint mission (MISSIONS, or any RescueEnv mission) with one of DESIGNS."""
    cfg = MISSIONS[mission] if mission in MISSIONS else ALL_MISSIONS[mission]
    if org_name in ROOST_VERSIONS:
        return RealRoostRescue(cfg, ROOST_ORGS[org_name], engine, seed, ROOST_VERSIONS[org_name], constraints)
    return RealRescue(cfg, ORGS[org_name], engine, seed, constraints)


def classic_adapter(policy):
    """The rule-based policies of rescueenv/classic.py on realistic prompts: the report ticks the coordinator sees
    (' (report from tick n)') are removed before the rule-based coordinator parses its prompt (used for checks only)."""
    def pol(d, rng):
        if " (report from tick " in d.prompt:
            d2 = dataclasses.replace(d, prompt=re.sub(r" \(report from tick -?\d+\)", "", d.prompt))
            out = policy(d2, rng)
            return out
        return policy(d, rng)
    return pol
