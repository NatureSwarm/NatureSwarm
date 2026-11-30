"""A pipelined coordinator for the realistic-constraint worlds (round 14, experiment X-5; registered in
registrations/prereg_r14_x5.md).

The raw-report coordinator of rescueenv/realtime.py (design `hierarchy`, RealRescue) answers one call at a time: one
call orders every idle drone, and the next call starts only when the previous one has returned (coord_free), at most
every cfg.coord_every ticks. The referees of round 14 ask whether NatureSwarm's lead in real time is a property of that
service discipline. PipelinedRescue is the same coordinator (same system prompt, reports, site list, coverage line,
menu, order format, parser, default for an unreadable order and radio path of the orders) with another discipline:

batches     the drones it can order are cut into batches of at most BATCH (8), longest-waiting first; one call per
            batch. The rt worlds have no districts (one area, one base), so a batch of eight stands in for a district
            (the eight drones of one district in the scale study, the batch of rescueenv/centre_batched.py).
pipeline    calls run side by side under the team's cap on calls in flight (QConstraints.inflight; four in the study).
            At every tick the coordinator starts as many batch calls as call slots are free at that tick or become free
            before the next tick, each on the reports as they stand at that tick; natureenv/realtime_queue.py
            (unchanged) times every call. It never waits for one call to return before it starts another.
as ready    a batch's orders leave the base when that batch's own call has returned, not when the slowest call has.
no doubles  a drone is in one call at a time, and it is ordered again only on an idle report made at or after the
            tick at which its previous order left the base (REGRACE = 0 further ticks; the serial coordinator orders a
            drone again on every idle report newer than the one its last order was based on). A longer grace period
            was tried on development seeds with a rule-based policy and made idle drones wait longer for orders
            (registrations/prereg_r14_x5.md, section 4), so none is used.
context     because no single reply writes the whole team's orders any more, a call is told which drones the calls
            still running are ordering, and which orders have been sent that the reports do not show yet.
Decisions stay central: every call reads the whole team's reports and every reported site, as the serial coordinator
does, and drones wait for its orders.

With serial=True, an unlimited batch, cadence cfg.coord_every and regrace 0 the class is the serial coordinator, call
for call (tests/test_r14_x5.py). No existing file is edited; rescueenv/realtime.py supplies every helper used here.
"""
from __future__ import annotations

from natureswarm.natureenv.common import FORMAT_RULES, Decision
from natureswarm.natureenv.realtime import IDEAL, Constraints, to_ticks

from . import realtime as RT
from .orgs import ORGS as BASE_ORGS
from .world import AREAS

BATCH = 8             # drones ordered by one call
REGRACE = 0           # further ticks after an order left the base before a new idle report counts as a request for orders
NAME = "hierarchy-pipelined"


def split(ids: list, size: int) -> list:
    """Consecutive batches of at most `size` (the rule of rescueenv/centre_batched.py split())."""
    size = max(1, int(size))
    return [list(ids[i:i + size]) for i in range(0, len(ids), size)]


class PipelinedRescue(RT.RealRescue):
    """The raw-report coordinator with pipelined batch calls (module docstring)."""

    def __init__(self, cfg, org, engine, seed, constraints: Constraints = IDEAL, batch: int = BATCH, cadence: int = 1,
                 regrace: int = REGRACE, serial: bool = False, keep_idle: bool = False):
        if org.kind != "hierarchy":
            raise ValueError("the pipelined coordinator is the raw-report coordinator (design hierarchy)")
        self.p_keep_idle = bool(keep_idle)
        super().__init__(cfg, org, engine, seed, constraints)
        self.p_batch, self.p_cadence, self.p_regrace, self.p_serial = int(batch), max(1, int(cadence)), int(regrace), bool(serial)
        self.due = {}            # drone -> tick at which the orders of the call that holds it leave the base
        self.sent = {}           # drone -> (tick at which its last order leaves the base, the order's label)
        self.first_ready = {}    # drone -> tick at which the coordinator could first have ordered it (reset when ordered)
        self._busy = []          # times (s) at which the calls in service return (one call slot each)
        self.pipe = {"calls": 0, "launch_ticks": 0, "drones_ordered": 0, "held_drone_ticks": 0, "call_ticks": 0,
                     "regrace_blocks": 0}
        self.pipe_rows = []      # [tick, call of the tick, calls of the tick, drones in the call, D, seconds, drones held]

    # ---------------------------------------------------------------- the idle clock (keep_idle)
    def idle(self, d, reason: str):
        """rescueenv/realtime.py sets d.idle_since at every call of idle(), and RescueMission.batteries() calls idle() at
        every tick for a drone that waits on the base pad with a full battery (its 'recharge' task is never cleared). The
        drone's idle clock therefore restarts at every tick, and an order is accepted (based_on >= idle_since) only if
        it is based on the previous tick's report and its call returned within the tick it started; any other order to
        a drone waiting at base is discarded as stale. With keep_idle a drone that was already idle keeps the time at
        which it became idle, which is what idle_since is documented to hold ('when the drone last became idle')."""
        was, since = d.idle, getattr(d, "idle_since", None)
        super().idle(d, reason)
        if self.p_keep_idle and was and since is not None:
            d.idle_since = since

    # ---------------------------------------------------------------- which drones a call may order, and how many calls
    def orderable(self, view: dict, ready: list, t: int) -> list:
        if self.p_serial:
            return list(ready)
        out = []
        for a in ready:
            if self.due.get(a, -10 ** 9) > t:
                continue                                   # a call still running holds this drone
            s = self.sent.get(a)
            if self.mesh is not None and s is not None and view[a]["t"] < s[0] + self.p_regrace:
                self.pipe["regrace_blocks"] += 1
                continue                                   # its last order may still be on its way
            out.append(a)
        return out

    def free_slots(self, t: int) -> int:
        """Call slots free at tick t or before tick t + 1 (serial: one call at a time, the serial coordinator's rule)."""
        if self.p_serial:
            return 1 if t >= self.coord_free else 0
        k = int(getattr(self.c, "inflight", 0) or 0)
        if k <= 0 or not self.c.latency:
            return 10 ** 9
        now, horizon = t * self.c.tick_s, (t + 1) * self.c.tick_s
        self._busy = [x for x in self._busy if x > now]
        return max(0, k - sum(1 for x in self._busy if x >= horizon))

    # ---------------------------------------------------------------- one tick of the coordinator
    def decide_coord(self, t: int):
        for d in self.drones:                              # as RealRescue.decide_coord: reconnection and arrived orders
            if d.alive and d.task and d.task["kind"] == "reconnect" and self.connected[d.aid]:
                d.idle, d.task = True, None
                d.idle_since = t - 0.5
        for d in [x for x in self.drones if x.alive and x.idle]:
            if not self.connected[d.aid]:
                d.idle, d.task = False, {"kind": "reconnect"}
                d.notes.append("You were out of radio range and flew back toward base for orders.")
        if self.mesh is not None:
            for d in self.drones:
                o, d.pending_order = d.pending_order, None
                if o is None or not d.alive:
                    continue
                if d.idle and o["based_on"] >= d.idle_since:
                    self.apply_order(d, o, t)
                else:
                    self.rt["orders_stale"] += 1
        if t % self.p_cadence == 0:
            view, ready = self.coord_view(t)
            can = self.orderable(view, ready, t)
            if self.p_serial:
                batches = [can] if can else []
            else:
                self.first_ready = {a: self.first_ready.get(a, t) for a in can}
                fifo = sorted(can, key=lambda a: (self.first_ready[a], a))
                batches = [sorted(b) for b in split(fifo, self.p_batch)]
            n = min(len(batches), self.free_slots(t)) if batches else 0
            self.pipe["held_drone_ticks"] += sum(len(b) for b in batches[n:])
            if n > 0:
                self.launch(view, ready, can, batches[:n], sum(len(b) for b in batches[n:]), t)
        self.emit(t)

    def launch(self, view: dict, ready: list, can: list, batches: list, held: int, t: int):
        sites, slines = self.site_lines(view, t)
        lines = self.drone_lines(view, ready, self.drones, t)
        cov = ", ".join(f"{AREAS[a]} {self.seen_pct(self.board_seen, a)}%" for a in range(16))
        running = sorted(a for a, due in self.due.items() if due > t)
        unseen = []
        if not self.p_serial:
            for a in sorted(self.sent):
                te, label = self.sent[a]
                v = view.get(a)
                if te <= t and v is not None and v["t"] < te + (self.p_regrace if self.mesh is not None else 0):
                    unseen.append((a, label))
        decs, metas = [], []
        for k, batch in enumerate(batches):
            menu = self.menu(sites, t) if k == 0 else self.menu(sites, t, k)
            busy = sorted(set(running) | {a for j, b in enumerate(batches) if j != k for a in b})
            plain = self.p_serial or (len(batches) == 1 and not busy and not unseen and not held
                                      and list(batch) == list(ready))
            head = (f"Tick {t} of {self.cfg.ticks}.\n{self.fire_text()}Drones:\n" + "\n".join(lines)
                    + "\nVictim sites reported to base:\n" + ("\n".join(slines) if slines else "none")
                    + f"\nArea coverage known to base: {cov}.\n")
            if plain:
                mid = ("\nIdle drones awaiting orders: " + ", ".join(str(a) for a in batch) + ".\n"
                       + "Options for every idle drone (the same numbers for all drones):\n")
                ask = "\n\nAssign every idle drone one option.\n"
            else:
                mid = "\n"
                if unseen:
                    mid += ("Orders you have already sent that the reports above do not show yet (drone: order):\n"
                            + "\n".join(f"- drone {a}: {label}" for a, label in unseen) + "\n")
                if busy:
                    mid += (f"Other calls of yours are running now and are ordering drone{'s' if len(busy) != 1 else ''} "
                            + ", ".join(str(a) for a in busy) + "; their orders are not known yet.\n")
                mid += ("Idle drones awaiting orders in this call: " + ", ".join(str(a) for a in batch)
                        + " (the other idle drones are ordered in other calls).\n"
                        + "Options for every idle drone of this call (the same numbers for all drones):\n")
                ask = "\n\nAssign every idle drone of this call one option.\n"
            body = (head + mid + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(menu)) + ask
                    + FORMAT_RULES.replace("each on its own line", "one per drone")
                    + "\n" + "\n".join(f"DRONE {a}: <option number>" for a in batch))
            decs.append(Decision(-1 - k, t, self.coord_system(), body, len(menu), (), default=1))
            metas.append((batch, menu))
        keep = self.engine.max_output_tokens
        self.engine.max_output_tokens = max(keep, 600, 40 * max(len(b) for b in batches))
        self.engine.run(decs)
        self.engine.max_output_tokens = keep
        self.counts["coord_calls"] += len(decs)
        dmax = 0
        for k, ((batch, menu), dec) in enumerate(zip(metas, decs)):
            secs = float(getattr(dec, "seconds", 0.0))
            D = to_ticks(secs, self.c, self.seed, self.cfg.name, self.org.name, -1 - k, t) if self.c.latency else 0
            n0 = len(self.outbox)
            self.queue_orders(dec, menu, batch, view, t, D)
            for o in self.outbox[n0][1]:
                self.due[o["aid"]] = t + D
                self.sent[o["aid"]] = (t + D, o["choice"][2])
                self.first_ready.pop(o["aid"], None)
            if self.c.latency:
                self._busy.append(t * self.c.tick_s + secs)
            dmax = max(dmax, D)
            self.pipe["calls"] += 1
            self.pipe["drones_ordered"] += len(batch)
            self.pipe["call_ticks"] += D
            self.pipe_rows.append([t, k, len(batches), len(batch), D, round(secs, 3), held])
        if self.p_serial:
            self.coord_free = t + max(1, dmax)
        self.pipe["launch_ticks"] += 1
        self.rt["coord_cycles"] += 1
        self.rt["coord_ticks"] += dmax

    def run(self) -> dict:
        res = super().run()
        res["pipeline"] = dict(self.pipe, batch=self.p_batch, cadence=self.p_cadence, regrace=self.p_regrace,
                               serial=self.p_serial, keep_idle=self.p_keep_idle, rows=self.pipe_rows)
        return res


def make(cfg, engine, seed: int, constraints: Constraints = IDEAL, **kw) -> PipelinedRescue:
    """The pipelined coordinator on a mission config (the organization is the raw-report coordinator's, unchanged, so
    the radio's random draws and the latency rounding use the serial coordinator's keys)."""
    return PipelinedRescue(cfg, BASE_ORGS["hierarchy"], engine, seed, constraints, **kw)


__all__ = ["BATCH", "REGRACE", "NAME", "PipelinedRescue", "make", "split"]
