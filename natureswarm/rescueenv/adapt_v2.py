"""NatureSwarm with a coordinator, second version, for RescueEnv: district leases on a service-delay cue (E2; design note
registrations/e2_adapt_v2_design.md, sections 2 to 4).

Built on mosaic-adapt-v1 (rescueenv/mosaic_adapt.py), used unchanged: the coordinator's code for drones under a central
lease, NatureSwarm's code (the _Mosaic relay and fade modules on roost-v1) for drones in swarm mode, relay copies of the
records kept while the coordinator runs, and router-obs's per-drone modes. What v2 changes is who is handed over (a
district, or the whole team in adapt-v2-team), on which signal (the service the base actually gives), and that the way
back exists.

What each rule reads (all observable; nothing reads the mission name, the event schedule or hidden state):
  wait_k     the base: for drones of group k under the coordinator, the time steps from becoming idle (and connected)
             to receiving a readable order that was executed, over the last W steps; drones still waiting count with
             their wait so far. The clock runs while the drone is idle (a delayed reply leaves it idle) and stops
             without a sample when the drone becomes busy otherwise (an unreadable order sends it home; the usable
             share counts that order).
  usable_k   the base: share of the orders for group k resolved in the last W steps that were readable and executed.
  idle       the base: idle drones it hears in each group at each coordination cycle (its load per call).
  heard_k    the base: drones of group k it heard (connected) in the last W steps.
  silence    each drone: time steps since it last heard the base's message (sent every coordination cycle).
Leases (one per district, or one for the team):
  release    at a coordination cycle, a central group with wait_k >= TAU_OUT or usable_k < U_OUT is released; if the
             idle drones of central groups exceed C_STAR the base releases groups, longest wait first (then the
             highest index), until they do not.
  readmit    at most one group every READMIT_EVERY steps: the swarm group the base heard most drones from, if it heard
             at least half of them, its idle rate plus the central load is at most H * C_STAR, the central groups'
             service is good (mean wait <= TAU_IN and usable share >= U_IN) or no group is central and the quiet time
             since the last release is at least the group's back-off, and the group has been in swarm mode for at
             least its back-off (MIN_DWELL, doubled after a readmission that ends in a release within 2W steps, reset
             after one that lasts 4W steps). Released and readmitted groups lose their old service records.
  drones     a drone learns its group's lease from the base's message; a drone that has not heard the base for SILENCE
             steps works in swarm mode on its own and returns to its lease after hearing the base in REJOIN
             consecutive coordination cycles.
  expiry     a coordinator order older than EXPIRY steps when it reaches the drone is not executed (with delayed
             replies, rescueenv/events.py slow-orders).
adapt-v2-llm: the base's model sets the leases every LLM_EVERY coordination cycles from a table of the same
observations; a district whose line cannot be read keeps its lease. Silence fallback and expiry as in adapt-v2.

Swarm-mode modules (as v1): teams of more than 8 drones relay to radio neighbours only with 10-step fading
(mosaic-11101-con-f10); teams of 8 or fewer relay through the whole network with no fading (roost-v1). Drones under a
central lease never take their neighbours' coverage (with contact relay v1 merged it for every drone).
"""
from __future__ import annotations

import dataclasses
import functools
import re
from dataclasses import dataclass

from natureswarm.natureenv.common import Decision
from natureswarm.natureenv.router import OFF

from . import mosaic_adapt as MA
from .missions import ALL_MISSIONS

PER_DISTRICT = 8


@dataclass(frozen=True)
class AdaptV2Spec:
    tau_out: float = 4.0          # release: mean wait (steps) for a usable order at or above this
    tau_in: float = 1.0           # readmission: central groups' mean wait at or below this
    u_out: float = 0.5            # release: usable share of orders below this
    u_in: float = 0.8             # readmission: central groups' usable share at least this
    c_star: int = 9               # idle drones the coordinator orders well in one call (span law; smaller models)
    h: float = 0.75               # readmission: central load plus the group's idle rate at most h * c_star
    cap_unit: str = "idle"        # "idle": capacity in idle drones per call (above); "group": at most
                                  # max(1, c_star // 8) groups hold a central lease (release above it, readmit below it)
    readmit_every: int = 4        # steps between readmissions
    min_dwell: int = 6            # steps a released group stays in swarm mode before readmission (first back-off)
    w: int = 6                    # window (steps) of the service records
    silence: int = 6              # steps without the base's message after which a drone works on its own
    rejoin: int = 2               # consecutive coordination cycles heard before a drone returns to its lease
    expiry: int = 4               # an order older than this many steps when it arrives is not executed
    scope: str = "district"       # "district": one lease per district; "team": one lease for the whole team
    delegator: str = "rule"       # "rule", "llm" or "oracle" (E3's schedule-informed reference: reads the event)
    llm_every: int = 2            # adapt-v2-llm: coordination cycles between the delegator's calls
    fixed: str = ""               # tests only: "central" or "swarm" fixes every lease (no lease rule runs)
    base: str = "roost-v1"


VERSIONS = {
    "adapt-v2": AdaptV2Spec(),
    "adapt-v2-team": AdaptV2Spec(scope="team"),
    "adapt-v2-llm": AdaptV2Spec(delegator="llm"),
    # E3 (v36): a privileged reference, not a design. It reads the event's schedule (EventMixin._ev), which no other rule
    # reads: a district affected by an outage, a radio cut or slow orders is in swarm mode while the event lasts and
    # central otherwise. Everything else (relay copies, silence fallback, order expiry) as adapt-v2.
    "adapt-v2-oracle": AdaptV2Spec(delegator="oracle"),
}
# C_STAR by the coordinator's model: the smaller models' span-law breakpoint (v1's scale threshold). Gemini 4 Argon's
# value is computed in development from the stored span runs (design note section 6) and added here before E3.
C_STAR_BY_MODEL = {"gemini-2.5-flash-lite": 9, "gemini-3.1-flash-lite": 9}

DELEGATOR_SYSTEM = (
    "You are the dispatcher at the base station of a team of search-and-rescue drones working after an earthquake. A "
    "coordinator at the base reads the drones' reports and gives every idle drone of a district under its orders one "
    "order per call. A district can instead work without the coordinator: its drones share their records with radio "
    "neighbours and each decides for itself. You decide, district by district, which way each district works. Long "
    "waits for orders or orders that cannot be used mean the coordinator is not keeping up; a district the base cannot "
    "hear cannot take orders.")


def get_spec(name_or_spec) -> AdaptV2Spec:
    return name_or_spec if isinstance(name_or_spec, AdaptV2Spec) else VERSIONS[name_or_spec]


def _mean(v):
    return sum(v) / len(v) if v else None


class _V2:
    """On top of mosaic-adapt-v1's classes (standard or span): leases, cues and the way back."""

    def __init__(self, cfg, engine, seed, vspec: AdaptV2Spec):
        aspec = MA.AdaptSpec(silence=vspec.silence, fail_share=OFF, scale_orders=OFF, base=vspec.base)
        super().__init__(cfg, engine, seed, aspec)
        self.vspec = vspec
        geo = getattr(self, "geo", None)
        D = geo.D if geo is not None else 1
        G = 1 if vspec.scope == "team" else D
        self.group_of = {d.aid: (0 if G == 1 else d.aid // PER_DISTRICT) for d in self.drones}
        self.members = [[d.aid for d in self.drones if self.group_of[d.aid] == k] for k in range(G)]
        init = "swarm" if vspec.fixed == "swarm" else "central"
        self.lease = [init] * G
        self.known_lease = {d.aid: init for d in self.drones}
        self.fallback = {d.aid: False for d in self.drones}
        self.consec = {d.aid: 0 for d in self.drones}
        self.heard_at = {d.aid: None for d in self.drones}
        self.wait_start = {}
        self.wait_samples = [[] for _ in range(G)]      # (tick, wait)
        self.outcomes = [[] for _ in range(G)]          # (tick, usable)
        self.idle_hist = [[] for _ in range(G)]         # (tick, idle drones heard)
        self.swarm_since = [0 if init == "swarm" else None for _ in range(G)]
        self.admitted_at = [None] * G
        self.dwell = [vspec.min_dwell] * G
        self.last_readmit = -10 ** 9
        self.last_release = -10 ** 9
        self.lease_log = []                             # [tick, group, from, to, reasons, wait, usable]
        self.count_log = []                             # [tick, central drones, swarm drones]
        self.order_log = {"ok": 0, "unread": 0, "dropped": 0, "expired": 0}
        self.llm = {"calls": 0, "unread_lines": 0}
        if init == "swarm":
            for d in self.drones:
                self.dmode[d.aid] = "roost"

    # ---------------------------------------------------------------- service records (what the base sees)
    def _window(self, rows, t):
        return [x for x in rows if x[0] > t - self.vspec.w]

    def wait_of(self, k: int, t: int):
        v = [w for _, w in self._window(self.wait_samples[k], t)]
        v += [t - s for aid, s in self.wait_start.items() if self.group_of[aid] == k]
        return _mean(v)

    def usable_of(self, k: int, t: int):
        v = [ok for _, ok in self._window(self.outcomes[k], t)]
        return (sum(v) / len(v)) if v else None

    def heard_of(self, k: int, t: int) -> int:
        return sum(1 for aid in self.members[k] if self.heard_at[aid] is not None and self.heard_at[aid] > t - self.vspec.w)

    def size_of(self, k: int) -> int:
        parked = getattr(self, "_parked", ())
        return sum(1 for aid in self.members[k] if aid not in parked)

    def idle_now(self, k: int) -> int:
        return sum(1 for aid in self.members[k] if self.drones[aid].alive and self.drones[aid].idle
                   and self.connected.get(aid))

    def idle_central(self) -> int:
        return sum(1 for aid, m in self.dmode.items() if m == "central" and self.drones[aid].alive
                   and self.drones[aid].idle and self.connected.get(aid))

    def idle_rate(self, k: int, t: int):
        return _mean([n for _, n in self._window(self.idle_hist[k], t)])

    # ---------------------------------------------------------------- hooks used by rescueenv/events.py
    def on_order(self, aid: int, t: int, outcome: str):
        k = self.group_of[aid]
        self.order_log[outcome] = self.order_log.get(outcome, 0) + 1
        self.outcomes[k].append((t, outcome == "ok"))
        if outcome == "ok":
            self.wait_samples[k].append((t, t - self.wait_start.pop(aid, t)))

    def accept_order(self, d, age: int) -> bool:
        return age <= self.vspec.expiry

    def on_deploy(self, aid: int, t: int):
        k = self.group_of[aid]
        self.consec[aid], self.fallback[aid] = 0, False
        self.known_lease[aid] = self.lease[k]
        self.dmode[aid] = "roost" if self.lease[k] == "swarm" else "central"
        self.wait_start.pop(aid, None)

    # ---------------------------------------------------------------- leases
    def _log(self, t, k, a, b, rs):
        w, u = self.wait_of(k, t), self.usable_of(k, t)
        self.lease_log.append([t, k, a, b, rs, None if w is None else round(w, 2), None if u is None else round(u, 2)])

    def release(self, k: int, t: int, rs: list):
        self._log(t, k, "central", "swarm", rs)
        if self.admitted_at[k] is not None and t - self.admitted_at[k] < 2 * self.vspec.w:
            self.dwell[k] *= 2                            # the readmission failed: wait longer next time
        self.lease[k] = "swarm"
        self.swarm_since[k], self.admitted_at[k], self.last_release = t, None, t
        self.wait_samples[k], self.outcomes[k] = [], []
        for aid in self.members[k]:
            self.wait_start.pop(aid, None)

    def readmit(self, k: int, t: int, rs: list):
        self._log(t, k, "swarm", "central", rs)
        self.lease[k] = "central"
        self.admitted_at[k], self.swarm_since[k], self.last_readmit = t, None, t
        self.wait_samples[k], self.outcomes[k] = [], []

    def rule_leases(self, t: int):
        s = self.vspec
        G = len(self.lease)
        for k in range(G):                                # back-off reset after a lasting readmission
            if self.lease[k] == "central" and self.admitted_at[k] is not None and t - self.admitted_at[k] >= 4 * s.w:
                self.dwell[k], self.admitted_at[k] = s.min_dwell, None
        for k in range(G):
            if self.lease[k] != "central":
                continue
            w, u = self.wait_of(k, t), self.usable_of(k, t)
            rs = (["wait"] if w is not None and w >= s.tau_out else []) + (["usable"] if u is not None and u < s.u_out else [])
            if rs:
                self.release(k, t, rs)
        load = self.idle_central()
        if s.cap_unit == "group":
            k_star = max(1, s.c_star // PER_DISTRICT)
            cen = [k for k in range(G) if self.lease[k] == "central"]
            for k in sorted(cen, key=lambda j: (-(self.wait_of(j, t) or 0.0), -j))[:max(0, len(cen) - k_star)]:
                self.release(k, t, ["capacity"])
            load = 0
        while s.cap_unit == "idle" and load > s.c_star:
            cen = [k for k in range(G) if self.lease[k] == "central"]
            if not cen:
                break
            k = max(cen, key=lambda j: ((self.wait_of(j, t) or 0.0), j))
            drop = sum(1 for aid in self.members[k] if self.dmode.get(aid) == "central" and self.drones[aid].alive
                       and self.drones[aid].idle and self.connected.get(aid))
            self.release(k, t, ["capacity"])
            load -= drop
        if t - self.last_readmit < s.readmit_every:
            return
        cand = [k for k in range(G) if self.lease[k] == "swarm" and self.size_of(k) > 0
                and 2 * self.heard_of(k, t) >= self.size_of(k)
                and self.swarm_since[k] is not None and t - self.swarm_since[k] >= self.dwell[k]]
        if not cand:
            return
        k = max(cand, key=lambda j: (self.heard_of(j, t), -j))
        cen = [j for j in range(G) if self.lease[j] == "central"]
        if cen:
            ws = [w for w in (self.wait_of(j, t) for j in cen) if w is not None]
            us = [u for u in (self.usable_of(j, t) for j in cen) if u is not None]
            good = (not ws or _mean(ws) <= s.tau_in) and (not us or _mean(us) >= s.u_in)
        else:
            good = t - self.last_release >= self.dwell[k]
        rate = self.idle_rate(k, t) or 0.0
        if s.cap_unit == "group":
            fits = len(cen) < max(1, s.c_star // PER_DISTRICT)
        else:
            fits = load + rate <= s.h * s.c_star
        if good and fits:
            self.readmit(k, t, ["service" if cen else "quiet"])

    def llm_leases(self, t: int):
        s = self.vspec
        if not any(self.connected.get(d.aid) for d in self.drones if d.alive):
            return                                        # the base hears nobody and can tell nobody
        G = len(self.lease)
        rows = []
        for k in range(G):
            w, u, r = self.wait_of(k, t), self.usable_of(k, t), self.idle_rate(k, t)
            rows.append(f"DISTRICT {k + 1}: {self.size_of(k)} drones, heard from {self.heard_of(k, t)} in the last "
                        f"{s.w} steps; now {'CENTRAL' if self.lease[k] == 'central' else 'SWARM'}; mean wait for a "
                        f"usable order {'no data' if w is None else f'{w:.1f} steps'}; usable orders "
                        f"{'no data' if u is None else f'{round(100 * u)}%'}; idle drones per cycle "
                        f"{'no data' if r is None else f'{r:.1f}'}")
        body = (f"Tick {t} of {self.cfg.ticks}. The coordinator gives good orders to about {s.c_star} idle drones per "
                f"call; it now has {self.idle_central()} idle drones to order.\nDistricts:\n" + "\n".join(rows)
                + "\n\nFor every district, choose CENTRAL (its drones take the coordinator's orders) or SWARM (its drones "
                "work without the coordinator). Think briefly (at most four short sentences). Then end your reply with "
                "one line per district, exactly in this form:\n"
                + "\n".join(f"DISTRICT {k + 1}: <CENTRAL or SWARM>" for k in range(G)))
        dec = Decision(-2, t, DELEGATOR_SYSTEM, body, 2, (), default=1)
        keep = self.engine.max_output_tokens
        self.engine.max_output_tokens = max(keep, 600 + 20 * G)
        self.engine.run([dec])
        self.engine.max_output_tokens = keep
        self.llm["calls"] += 1
        got = {}
        if self.engine.policy is not None:
            got = {int(k): v for k, v in (dec.out.get("leases") or {}).items()}
        else:
            for k, v in re.findall(r"DISTRICT\s*#?\s*(\d+)\s*[:=\-]\s*\**\s*(CENTRAL|SWARM)", dec.raw.replace("*", ""), flags=re.I):
                got[int(k) - 1] = v.lower()
        for k in range(G):
            want = {"central": "central", "swarm": "swarm"}.get(str(got.get(k, "")).lower())
            if want is None:
                self.llm["unread_lines"] += 1
                continue
            if want != self.lease[k]:
                (self.release if want == "swarm" else self.readmit)(k, t, ["llm"])

    def oracle_leases(self, t: int):
        """E3's schedule-informed reference: reads the event (the only rule that may)."""
        ev = getattr(self, "_ev", None)
        for k in range(len(self.lease)):
            on = (ev is not None and ev.base_kind in ("base-outage", "radio-cut", "slow-orders") and ev.start <= t < ev.end
                  and (ev.districts is None or k in ev.districts))
            want = "swarm" if on else "central"
            if want != self.lease[k]:
                (self.release if want == "swarm" else self.readmit)(k, t, ["schedule"])

    # ---------------------------------------------------------------- every time step (called from channels)
    def observe_base(self, t: int):
        s = self.vspec
        alive = [d for d in self.drones if d.alive]
        beacon = t % self.cfg.coord_every == 0
        for d in alive:
            if self.connected.get(d.aid):
                self.heard_at[d.aid] = t
        for d in alive:                                   # wait clocks of drones under the coordinator
            if self.dmode[d.aid] != "central" or not d.idle:
                self.wait_start.pop(d.aid, None)          # busy (or ordered by other means): not waiting
            elif self.connected.get(d.aid) and d.aid not in self.wait_start:
                self.wait_start[d.aid] = t
        if beacon:
            for k in range(len(self.lease)):
                self.idle_hist[k].append((t, self.idle_now(k)))
            if not s.fixed:
                if s.delegator == "llm":
                    if t % (s.llm_every * self.cfg.coord_every) == 0:
                        self.llm_leases(t)
                elif s.delegator == "oracle":
                    self.oracle_leases(t)
                else:
                    self.rule_leases(t)
        for d in alive:
            k = self.group_of[d.aid]
            hears = beacon and bool(self.connected.get(d.aid))
            if hears:
                self.last_heard[d.aid] = t
                self.known_lease[d.aid] = self.lease[k]
                self.consec[d.aid] += 1
            elif beacon:
                self.consec[d.aid] = 0
            if t - self.last_heard[d.aid] >= s.silence:
                self.fallback[d.aid] = True
            elif self.fallback[d.aid] and self.consec[d.aid] >= s.rejoin:
                self.fallback[d.aid] = False
            want = "roost" if (self.known_lease[d.aid] == "swarm" or self.fallback[d.aid]) else "central"
            if want != self.dmode[d.aid]:
                why = ["silence"] if self.fallback[d.aid] else ["lease"]
                if want == "roost":
                    self.switch(d, t, why)
                    self.wait_start.pop(d.aid, None)
                else:
                    self.dmode[d.aid] = "central"
                    self.dswitches.append([t, "roost", "central", ["rejoin" if self.known_lease[d.aid] == "central"
                                                                    else "lease"], d.aid])
        cen = [d for d in alive if self.dmode[d.aid] == "central"]
        self.olog.append([t, len(cen), len(alive) - len(cen), max((t - self.last_heard[d.aid] for d in cen), default=None)])
        self.count_log.append([t, len(cen), len(alive) - len(cen)])
        for d in alive:
            self.mode_ticks[self.dmode[d.aid]] += 1

    # ---------------------------------------------------------------- channels and orders
    def channels(self, t: int):
        if self.spec.relay != "contact":
            return super().channels(t)
        keep = {d.aid: d.seen.copy() for d in self.drones if d.alive and self.dmode.get(d.aid) == "central"}
        super().channels(t)
        for aid, seen in keep.items():                    # central drones do not take neighbours' coverage
            if self.dmode.get(aid) == "central":
                self.drones[aid].seen[...] = seen

    def coordinate(self, ready: list, t: int):
        aids = {o.aid for o in ready}
        n0 = len(self.choices)
        out = super().coordinate(ready, t)
        held = getattr(self, "_deferred_now", set())
        for row in self.choices[n0:]:
            aid, readable = row[1], row[5]
            if aid not in aids:
                continue
            if not readable:
                self.on_order(aid, t, "unread")
            elif aid not in held:
                self.on_order(aid, t, "ok")
        return out

    def run(self) -> dict:
        res = super().run()
        res["adapt_v2"] = {"spec": dataclasses.asdict(self.vspec), "groups": len(self.lease), "leases": self.lease_log,
                           "lease_changes": len(self.lease_log), "counts": self.count_log, "orders": dict(self.order_log),
                           "final": list(self.lease), "dwell": list(self.dwell), "llm": dict(self.llm)}
        return res


class AdaptV2Rescue(_V2, MA.AdaptRescue):
    """adapt-v2 on the standard missions (one district)."""


@functools.lru_cache(maxsize=None)
def span_class(D: int):
    return type("SpanAdaptV2", (_V2, MA.span_class(D)), {})


def make(mission: str, spec, engine, seed: int, n_drones: int = 0, c_star: int = 0) -> AdaptV2Rescue:
    cfg = ALL_MISSIONS[mission]
    if n_drones:
        cfg = dataclasses.replace(cfg, n_drones=n_drones)
    s = get_spec(spec)
    return AdaptV2Rescue(cfg, engine, seed, dataclasses.replace(s, c_star=c_star) if c_star else s)


def make_span_cfg(cfg, spec, engine, seed: int, c_star: int = 0):
    s = get_spec(spec)
    return span_class(cfg.districts)(cfg, engine, seed, dataclasses.replace(s, c_star=c_star) if c_star else s)


def make_span(world: str, n: int, spec, engine, seed: int, base_reach: bool = True, coord_floor: int = 2000,
              c_star: int = 0):
    from . import span as SP
    return make_span_cfg(SP.span_config(world, n, base_reach, coord_floor), spec, engine, seed, c_star)
