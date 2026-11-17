"""A provider limit on concurrent calls for the realistic-constraint layer (P-concurrency; pre-registered in
registrations/prereg_p-concurrency.md).

natureenv/realtime.py (unchanged) lets the calls of different agents overlap without limit: every drone that becomes
idle at tick t sends its call at once, and its decision is ready after its own latency (call_seconds). A real provider
caps the number of requests in flight per account. QueuedEngine adds that cap: at most `inflight` calls are in service
at any moment of simulated time, and the others wait in one first-in, first-out queue (an M/G/K queue with K =
`inflight` servers whose service times are the calls' own latencies).

Rule. A call requested at tick t enters the queue at t x tick_s seconds; the calls requested at the same tick enter in
a random order drawn from (episode seed, tick) only. A call starts when a server is free (never before it was
requested), occupies that server for its own latency, and its decision is ready at start + latency. The decision's
delay is therefore queue wait + latency, and natureenv/realtime.py's to_ticks converts it to ticks exactly as before
(same stochastic rounding and keys), so with `inflight` = 0 (no cap), or with a cap that never binds, every decision
keeps the stored delay. The prompt is the one built when the call was requested (a queued request is sent as written).
Server time is continuous and carries across ticks; a call whose drone is lost while it waits still occupies its
server (the request was sent).

QConstraints is Constraints with the cap as one more field (0 = no cap); QueuedEngine reads it from its constraints.
"""
from __future__ import annotations

import heapq
import random
from dataclasses import dataclass

from .common import stable_seed
from .realtime import REALISTIC, Constraints, TimedEngine


@dataclass(frozen=True)
class QConstraints(Constraints):
    inflight: int = 0              # calls in service at once per episode (one provider account); 0 = no cap


def capped(k: int, base: Constraints = REALISTIC) -> QConstraints:
    """The realistic layer with at most k calls in flight (name 'realistic-q<k>')."""
    fields = {f: getattr(base, f) for f in base.__dataclass_fields__}
    fields["name"] = f"{base.name}-q{k}"
    return QConstraints(**fields, inflight=int(k))


class QueuedEngine(TimedEngine):
    """TimedEngine whose decisions' simulated delays include the wait for a free call slot (module docstring).
    The calls themselves, their token counts and TimedEngine.timing (the service latency) are unchanged."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.inflight = int(getattr(self.c, "inflight", 0) or 0)
        self._free = [0.0] * self.inflight          # min-heap of the times (s) at which each server is next free
        self.queue_rows: list = []                  # [tick, agent, wait s, service s]

    def run(self, decisions: list) -> list:
        out = super().run(decisions)
        if self.inflight <= 0 or not self.c.latency or not out:
            return out
        by_tick = {}
        for d in out:
            by_tick.setdefault(d.tick, []).append(d)
        for t in sorted(by_tick):
            order = sorted(by_tick[t], key=lambda d: str(d.agent))
            random.Random(stable_seed("queue", self.base_seed, t)).shuffle(order)
            r = t * self.c.tick_s
            for d in order:
                free = heapq.heappop(self._free)
                start = max(r, free)
                s = float(getattr(d, "seconds", 0.0))
                heapq.heappush(self._free, start + s)
                d.seconds = (start - r) + s
                self.queue_rows.append([t, d.agent, round(start - r, 3), round(s, 3)])
        return out

    def stats(self) -> dict:
        st = super().stats()
        w = [row[2] for row in self.queue_rows]
        tick = self.c.tick_s
        st["queue"] = {"inflight": self.inflight, "calls": len(w),
                       "mean_wait_s": round(sum(w) / len(w), 3) if w else 0.0,
                       "max_wait_s": round(max(w), 3) if w else 0.0,
                       "share_wait_over_tick": round(sum(1 for x in w if x > tick) / len(w), 4) if w else 0.0,
                       "rows": self.queue_rows}
        return st


__all__ = ["QConstraints", "QueuedEngine", "capped"]
