"""Two small tasks written against the ``Task`` interface, as templates for your own.

``GridRescue``    spatial: agents search the areas of a map, find sites with people to rescue and rescue them before
                  a deadline; radio range limits who hears whom. Duplicated searches and crowded sites waste work.
``TicketTriage``  not spatial: on-call engineers in teams pick up incident tickets of different severity; each
                  engineer watches a few services and sees their tickets first; a ticket needs a few units of work
                  and breaches its deadline if left alone. Engineers hear their own team.

Both run in milliseconds with model-free agents and in a few cents per episode with a small model, so they are
convenient for trying mechanisms (``examples/adapt_new_task.py``) before writing a task of your own.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List

from .task import Fact, Option, StepResult, Task


@dataclass
class _Site:
    sid: str
    area: tuple
    need: int
    deadline: int
    rescued: int = 0


class GridRescue(Task):
    """Agents search a grid of areas for sites with people, then rescue them (one person per visit)."""

    def __init__(self, seed: int = 0, n_agents: int = 8, side: int = 6, n_sites: int = 12, radio: int = 2,
                 horizon: int = 30, base_radio=None):
        super().__init__(seed)
        rng = random.Random(seed)
        self.n, self.side, self.radio, self.horizon = n_agents, side, radio, horizon
        self.base_radio = base_radio          # None: the base reaches every area; a number limits its reach
        self.areas = [(x, y) for x in range(side) for y in range(side)]
        cells = rng.sample(self.areas, min(n_sites, len(self.areas)))
        self.sites = {f"S{i}": _Site(f"S{i}", a, rng.randint(1, 4), rng.randint(horizon // 3, horizon))
                      for i, a in enumerate(cells)}
        self._agents = [f"a{i}" for i in range(n_agents)]
        # drones are launched along the edge of the map, one area apart where there is room
        self.pos = {a: (i % side, 0) for i, a in enumerate(self._agents)}
        self.eta: Dict[str, int] = {a: 0 for a in self._agents}     # time steps of travel left
        self.plan: Dict[str, Option] = {}
        self.searched_by: Dict[tuple, int] = {}
        self.seen: Dict[str, set] = {a: set() for a in self._agents}
        self.wasted = 0

    # ---- the interface ----------------------------------------------------------------------------------------
    def agents(self):
        return self._agents

    def describe(self):
        return (f"A team of {self.n} drones searches a {self.side} by {self.side} grid of areas for sites with "
                "trapped people and rescues them. Searching an area reveals its sites. Each visit to a site rescues "
                "one person; people at a site are lost after its deadline. Travel takes one time step per area of "
                "distance. The team is scored by the share of people rescued, so avoid searching areas twice and "
                "avoid sending more drones to a site than it has people.")

    def observe(self, agent):
        x, y = self.pos[agent]
        known = sorted(self.seen[agent])
        here = [s for s in self.sites.values() if s.area == (x, y) and s.area in self.searched_by
                and s.rescued < s.need]
        txt = f"You are in area ({x}, {y}). Time step {self.t} of {self.horizon}."
        if here:
            txt += " Here: " + "; ".join(self._site_text(s) for s in here) + "."
        if known:
            txt += f" Sites you found yourself: {', '.join(known)}."
        return txt

    def options(self, agent, known=()):
        x, y = self.pos[agent]
        opts = []
        for (ax, ay) in self.areas:
            d = abs(ax - x) + abs(ay - y)
            opts.append(Option(f"search-{ax}-{ay}", f"search area ({ax}, {ay}), {d} step(s) away",
                               target=f"area:{ax},{ay}", demand=0.3 / (1 + d)))
        for sid in sorted(set(known) | {f"site:{s}" for s in self.seen[agent]}):
            s = self.sites.get(sid.split(":", 1)[1]) if sid.startswith("site:") else None
            if s is None or s.rescued >= s.need or self.t > s.deadline:
                continue
            d = abs(s.area[0] - x) + abs(s.area[1] - y)
            opts.append(Option(f"rescue-{s.sid}", f"rescue at site {s.sid} in area {s.area}, {d} step(s) away",
                               target=f"site:{s.sid}", demand=min(1.0, (s.need - s.rescued) / 3 + 0.5 / (1 + d))))
        opts.append(Option("wait", "stay where you are", wait=True))
        return opts

    def busy(self, agent):
        return self.eta[agent] > 0

    def neighbours(self, agent):
        x, y = self.pos[agent]
        return [b for b in self._agents if b != agent
                and abs(self.pos[b][0] - x) + abs(self.pos[b][1] - y) <= self.radio]

    def position(self, agent):
        return self.pos[agent]

    def coordinator_reachable(self, agent):
        x, y = self.pos[agent]
        return self.base_radio is None or x + y <= self.base_radio

    def step(self, choices):
        facts: Dict[str, List[Fact]] = {a: [] for a in self._agents}
        for a, oid in choices.items():
            opts = {o.id: o for o in self.options(a, [f"site:{s}" for s in self.sites])}
            o = opts.get(oid)
            if o is None or o.wait:
                continue
            dest = self._dest(o)
            self.eta[a] = abs(dest[0] - self.pos[a][0]) + abs(dest[1] - self.pos[a][1])
            self.plan[a] = o
        arrived = []
        for a in self._agents:
            if a in self.plan:
                if self.eta[a] > 0:
                    self.eta[a] -= 1
                if self.eta[a] == 0:
                    arrived.append(a)
        for a in sorted(arrived):
            o = self.plan.pop(a)
            self.pos[a] = self._dest(o)
            if o.target.startswith("area:"):
                if self.pos[a] in self.searched_by:
                    self.wasted += 1
                self.searched_by[self.pos[a]] = self.searched_by.get(self.pos[a], 0) + 1
                facts[a].append(Fact(o.target, "done", f"area {self.pos[a]} searched"))
                for s in self.sites.values():
                    if s.area == self.pos[a] and s.rescued < s.need and self.t <= s.deadline:
                        self.seen[a].add(s.sid)
                        facts[a].append(Fact(f"site:{s.sid}", "found", self._site_text(s)))
            else:
                s = self.sites[o.target.split(":", 1)[1]]
                if s.rescued < s.need and self.t <= s.deadline:
                    s.rescued += 1
                else:
                    self.wasted += 1
                if s.rescued >= s.need:
                    facts[a].append(Fact(o.target, "done", f"site {s.sid} cleared"))
                else:
                    facts[a].append(Fact(o.target, "found", self._site_text(s)))
        return StepResult(facts, {"wasted": self.wasted})

    def score(self):
        total = sum(s.need for s in self.sites.values())
        return sum(s.rescued for s in self.sites.values()) / total if total else 0.0

    def summary(self):
        return {"areas_searched": len(self.searched_by), "areas": len(self.areas), "wasted_trips": self.wasted}

    # ---- helpers ----------------------------------------------------------------------------------------------
    def _dest(self, o: Option) -> tuple:
        if o.target.startswith("area:"):
            return tuple(int(v) for v in o.target.split(":", 1)[1].split(","))
        return self.sites[o.target.split(":", 1)[1]].area

    def _site_text(self, s: _Site) -> str:
        return (f"site {s.sid} in area {s.area}: {s.need - s.rescued} person(s) left, lost after time step "
                f"{s.deadline}")


@dataclass
class _Ticket:
    tid: str
    service: int
    severity: int          # 1 (low) to 3 (critical)
    work: int              # units of work needed
    opened: int
    deadline: int
    done_work: int = 0
    closed_at: int = -1


class TicketTriage(Task):
    """On-call engineers in teams resolve incident tickets; severity sets the weight and the deadline."""

    def __init__(self, seed: int = 0, n_agents: int = 12, team_size: int = 4, n_services: int = 12,
                 rate: float = 3.0, horizon: int = 30):
        super().__init__(seed)
        self.rng = random.Random(seed)
        self.n, self.horizon, self.n_services = n_agents, horizon, n_services
        self._agents = [f"e{i}" for i in range(n_agents)]
        self.team = {a: i // team_size for i, a in enumerate(self._agents)}
        self.watch = {a: {(i * 3 + k) % n_services for k in range(3)} for i, a in enumerate(self._agents)}
        self.tickets: Dict[str, _Ticket] = {}
        self.working: Dict[str, str] = {}
        self.wasted = 0
        arrivals = []
        for t in range(horizon):
            for _ in range(self._poisson(rate)):
                arrivals.append(t)
        for i, t in enumerate(arrivals):
            sev = self.rng.choices([1, 2, 3], [0.5, 0.35, 0.15])[0]
            self.tickets[f"T{i}"] = _Ticket(f"T{i}", self.rng.randrange(n_services), sev, self.rng.randint(1, 4), t,
                                            t + {1: 12, 2: 8, 3: 5}[sev])

    def _poisson(self, lam: float) -> int:
        k, p, L = 0, 1.0, pow(2.718281828, -lam)
        while True:
            p *= self.rng.random()
            if p <= L:
                return k
            k += 1

    def agents(self):
        return self._agents

    def describe(self):
        return (f"A team of {self.n} on-call engineers resolves incident tickets. Each ticket needs a few units of "
                "work (one unit per engineer per time step) and has a deadline set by its severity (critical tickets "
                "have the shortest). Work beyond what a ticket needs is wasted. The team is scored by the "
                "severity-weighted share of tickets closed before their deadline.")

    def _open(self):
        return [k for k, v in self.tickets.items() if v.opened <= self.t and v.closed_at < 0 and self.t <= v.deadline]

    def observe(self, agent):
        mine = [self.tickets[k] for k in self._open() if self.tickets[k].service in self.watch[agent]]
        txt = f"Time step {self.t} of {self.horizon}. You watch services {sorted(self.watch[agent])}."
        if self.working.get(agent):
            txt += f" You worked on {self.working[agent]} last time step."
        if mine:
            txt += " New or open tickets on your services: " + "; ".join(self._text(x) for x in mine) + "."
        return txt

    def options(self, agent, known=()):
        ids = {k for k in self._open() if self.tickets[k].service in self.watch[agent]}
        ids |= {k.split(":", 1)[1] for k in known if k.startswith("ticket:")} & set(self._open())
        opts = []
        for k in sorted(ids, key=lambda k: (-self.tickets[k].severity, self.tickets[k].deadline, k)):
            x = self.tickets[k]
            opts.append(Option(k, "work on " + self._text(x), target=f"ticket:{k}",
                               demand=x.severity / 3 * (1 if x.deadline - self.t > 2 else 1.3)))
        opts.append(Option("idle", "stay available", wait=True))
        return opts

    def neighbours(self, agent):
        return [b for b in self._agents if b != agent and self.team[b] == self.team[agent]]

    def step(self, choices):
        facts: Dict[str, List[Fact]] = {a: [] for a in self._agents}
        load: Dict[str, int] = {}
        self.working = {}
        for a, oid in choices.items():
            if oid in self.tickets and oid in self._open():
                load[oid] = load.get(oid, 0) + 1
                self.working[a] = oid
        for k, n in load.items():
            x = self.tickets[k]
            need = x.work - x.done_work
            self.wasted += max(0, n - need)
            x.done_work += min(n, need)
            if x.done_work >= x.work:
                x.closed_at = self.t
        for a in self._agents:
            for k in self._open() + list(load):
                x = self.tickets[k]
                if x.service in self.watch[a] or self.working.get(a) == k:
                    kind = "done" if x.closed_at >= 0 else "found"
                    facts[a].append(Fact(f"ticket:{k}", kind, self._text(x)))
        return StepResult(facts, {"wasted": self.wasted})

    def score(self):
        w = sum(x.severity for x in self.tickets.values() if x.opened < self.horizon)
        ok = sum(x.severity for x in self.tickets.values() if 0 <= x.closed_at <= x.deadline)
        return ok / w if w else 0.0

    def summary(self):
        return {"tickets": len(self.tickets), "closed": sum(x.closed_at >= 0 for x in self.tickets.values()),
                "wasted_work": self.wasted}

    def _text(self, x: _Ticket) -> str:
        sev = {1: "low", 2: "high", 3: "critical"}[x.severity]
        return (f"ticket {x.tid} ({sev}, service {x.service}, {x.work - x.done_work} unit(s) of work left, due at "
                f"time step {x.deadline})")


TASKS = {"grid-rescue": GridRescue, "ticket-triage": TicketTriage}


def make(name: str, **kw):
    """``make("grid-rescue", n_agents=16)`` returns a factory ``seed -> task``."""
    cls = TASKS[name]
    return lambda seed: cls(seed=seed, **kw)
