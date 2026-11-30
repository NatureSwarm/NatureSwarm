"""Mechanisms of natural collectives as components that any task can use.

A mechanism changes what an agent knows, what it is offered or how its options read; it never decides for the agent.
Each one corresponds to a mechanism the paper took from a natural collective:

=====================  ================================  ====================================================
mechanism              natural source                    what it does here
=====================  ================================  ====================================================
``Stigmergy``          traces of finished work that      finished targets leave the option list (a map of
                       guide ant and termite colonies    where others have already worked); other agents'
                                                         reports fade after ``fade`` time steps
``NeighbourSharing``   birds in a flock attend to a few  records are merged only between neighbours, so news
                       neighbours                        travels one hop per time step
``NetworkSharing``     (engineering counterpart)         records are merged across every connected group of
                                                         agents, as through a relay network
``ClaimMarks``         ants' and bees' signals of a      each agent's current target is passed on; options
                       task being worked on              others already work on are marked (or hidden)
``FirstHandReports``   honeybee scouts recruit only to   a report counts once enough agents saw it first hand
                       sites they inspected themselves   (a quorum); its observers and age are shown
``ResponseThreshold``  workers of social insects take    an agent is offered a task only once its demand
                       up tasks by response thresholds   passes the agent's own threshold; thresholds follow a
                                                         shared budget of how many agents should respond
=====================  ================================  ====================================================

The follow-the-coordinator-while-it-serves-promptly feedback, which needs a coordinator, is part of
``organizations.NatureSwarm`` (``switch=``).

To write a new mechanism, subclass ``Mechanism`` and override any of its hooks; ``tests/test_core.py`` has a
small example. Every mechanism is a dataclass, so a configuration can be saved and loaded as JSON
(``config.py``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from .task import Fact, Option


class Mechanism:
    """Hooks, called by ``organizations.NatureSwarm`` in this order each time step:

    ``exchange``  pass records between agents (before decisions)
    ``shape``     filter or annotate an agent's options
    ``notes``     add lines to an agent's prompt
    ``chosen``    react to the option an agent chose
    ``learn``     update after the task's step, with the facts each agent learnt
    """
    name = "mechanism"
    source = ""

    def reset(self, swarm) -> None:
        pass

    def exchange(self, swarm, t: int) -> None:
        pass

    def shape(self, swarm, agent: str, options: List[Tuple[Option, str]], t: int) -> List[Tuple[Option, str]]:
        return options

    def notes(self, swarm, agent: str, t: int) -> List[str]:
        return []

    def chosen(self, swarm, agent: str, option: Option, t: int) -> None:
        pass

    def learn(self, swarm, facts: Dict[str, List[Fact]], t: int) -> None:
        pass

    def to_dict(self) -> dict:
        from dataclasses import asdict, is_dataclass
        d = asdict(self) if is_dataclass(self) else {}
        return {"type": type(self).__name__, **{k: v for k, v in d.items() if not k.startswith("_")}}


def _keep_some(kept: List[Tuple[Option, str]], all_: List[Tuple[Option, str]]) -> List[Tuple[Option, str]]:
    """A filter never leaves an agent without a real option: if it removed every one, the list is kept whole."""
    return kept if any(not o.wait for o, _ in kept) or not any(not o.wait for o, _ in all_) else all_


@dataclass
class Stigmergy(Mechanism):
    """Finished work is recorded and taken off the option list; others' reports fade after ``fade`` time steps."""
    fade: int = 10              # 0: reports never fade
    hide_done: bool = True      # False: keep finished targets but mark them "finished"
    name = "stigmergy"
    source = "traces of finished work in ant and termite colonies"

    def learn(self, swarm, facts, t):
        for rec in swarm.records.values():
            rec.forget(t, self.fade)

    def shape(self, swarm, agent, options, t):
        rec = swarm.records[agent]
        if not self.hide_done:
            return [(o, n + (" [finished]" if rec.is_done(o.target) else "")) for o, n in options]
        kept = [(o, n) for o, n in options if not rec.is_done(o.target)]
        return _keep_some(kept, options)


@dataclass
class Fading(Mechanism):
    """Other agents' reports and claims fade once they are older than ``after`` time steps (fading trails)."""
    after: int = 10
    name = "fading reports"
    source = "pheromone trails evaporate"

    def learn(self, swarm, facts, t):
        for rec in swarm.records.values():
            rec.forget(t, self.after)


@dataclass
class NeighbourSharing(Mechanism):
    """Records are merged between neighbours once per time step (news travels one hop per time step)."""
    name = "neighbour sharing"
    source = "birds in a flock attend to a few neighbours"

    def exchange(self, swarm, t):
        snap = {a: swarm.records[a] for a in swarm.agents}
        merged = {}
        for a in swarm.agents:
            nbrs = swarm.task.neighbours(a)
            nbrs = [b for b in swarm.agents if b != a] if nbrs is None else [b for b in nbrs if b in snap and b != a]
            merged[a] = nbrs
        # everyone hears the records as they were before this exchange (entries are replaced, never mutated, so a
        # shallow copy is a snapshot)
        frozen = {a: type(r)(r.owner, dict(r.entries), dict(r.claims)) for a, r in snap.items()}
        for a, nbrs in merged.items():
            for b in nbrs:
                swarm.records[a].merge(frozen[b])


@dataclass
class NetworkSharing(Mechanism):
    """Records are merged within each connected group of agents, as through a relay network."""
    name = "network sharing"
    source = "relay through the whole radio network (engineering counterpart)"

    def exchange(self, swarm, t):
        agents = list(swarm.agents)
        adj = {}
        for a in agents:
            n = swarm.task.neighbours(a)
            adj[a] = set(agents) - {a} if n is None else set(b for b in n if b in swarm.records)
        seen = set()
        for a in agents:
            if a in seen:
                continue
            group, todo = [], [a]
            seen.add(a)
            while todo:
                x = todo.pop()
                group.append(x)
                for y in adj[x] | {z for z in agents if x in adj.get(z, ())}:
                    if y not in seen:
                        seen.add(y)
                        todo.append(y)
            if len(group) < 2:
                continue
            pool = swarm.records[group[0]].__class__(owner="_pool")
            for x in group:
                pool.merge(swarm.records[x])
                own = swarm.records[x].claims.get(x)
                if own is not None:
                    pool.claims[x] = own
            for x in group:
                swarm.records[x].merge(pool)


@dataclass
class ClaimMarks(Mechanism):
    """Each agent's chosen target is recorded as a claim and travels with its record; options others work on are
    marked with how many agents are on them, or hidden when ``avoid`` is set."""
    avoid: bool = False
    capacity: int = 1           # number of agents a target can usefully take
    name = "claim marks"
    source = "signals that a task is being worked on (ants, bees)"

    def chosen(self, swarm, agent, option, t):
        swarm.records[agent].claim(agent, None if option.wait else option.target, t, option.text)

    def shape(self, swarm, agent, options, t):
        rec = swarm.records[agent]
        out = []
        for o, n in options:
            k = len(rec.claimants(o.target))
            if k and self.avoid and k >= self.capacity:
                continue
            out.append((o, n + (f" [{k} other agent(s) already on it]" if k else "")))
        return _keep_some(out, options)


@dataclass
class FirstHandReports(Mechanism):
    """A second-hand report counts only once ``quorum`` agents saw it first hand; its observers and age are shown."""
    quorum: int = 2
    name = "first-hand reports"
    source = "honeybee scouts recruit only to nest sites they have inspected"

    def shape(self, swarm, agent, options, t):
        rec = swarm.records[agent]
        out = []
        for o, n in options:
            e = rec.entries.get(o.target) if o.target else None
            if e is not None and e.kind == "found":
                if agent not in e.observers and len(e.observers) < self.quorum:
                    out.append((o, n + " [unconfirmed report]"))
                    continue
                out.append((o, n + f" [seen by {len(e.observers)} agent(s), {e.age(t)} step(s) ago]"))
            else:
                out.append((o, n))
        return out


@dataclass
class ResponseThreshold(Mechanism):
    """Each agent takes up a task only once its demand passes the agent's own threshold. Thresholds start spread
    between ``low`` and ``high`` and move so that the share of agents responding stays near ``budget``."""
    low: float = 0.2
    high: float = 0.8
    budget: float = 0.5         # target share of agents with a task above threshold; None: thresholds stay fixed
    rate: float = 0.2
    name = "response threshold"
    source = "workers of social insects take up tasks by response thresholds"
    _theta: Dict[str, float] = field(default_factory=dict, repr=False)
    _responding: Dict[str, bool] = field(default_factory=dict, repr=False)

    def reset(self, swarm):
        n = max(1, len(swarm.agents) - 1)
        order = list(swarm.agents)
        swarm.rng.shuffle(order)
        self._theta = {a: self.low + (self.high - self.low) * i / n for i, a in enumerate(order)}
        self._responding = {}

    def shape(self, swarm, agent, options, t):
        th = self._theta.get(agent, self.low)
        above = [(o, n) for o, n in options if o.demand is not None and o.demand >= th]
        self._responding[agent] = bool(above)
        if not any(o.demand is not None for o, _ in options):
            return options
        rest = [(o, n) for o, n in options if o.demand is None]
        return _keep_some([(o, n + " [above your threshold]") for o, n in above] + rest, options)

    def learn(self, swarm, facts, t):
        if self.budget is None or not self._responding:
            return
        share = sum(self._responding.values()) / len(self._responding)
        step = math.exp(self.rate * (share - self.budget))      # too many respond: raise thresholds
        for a in self._theta:
            self._theta[a] = min(10.0, max(1e-3, self._theta[a] * step))
        self._responding = {}


MECHANISMS = {c.__name__: c for c in (Stigmergy, Fading, NeighbourSharing, NetworkSharing, ClaimMarks, FirstHandReports,
                                      ResponseThreshold)}


def from_dict(d: dict) -> Mechanism:
    d = dict(d)
    cls = MECHANISMS[d.pop("type")]
    return cls(**d)


def describe(mechanisms: Sequence[Mechanism]) -> str:
    return " + ".join(m.name for m in mechanisms) or "no mechanism"
