"""Mechanisms of natural collectives as components that any task can use.

A mechanism changes what an agent knows, what it is offered or how its options read; it never decides for the agent.
(The one that comes closest is the fish school's quorum, which holds an agent back from entering a risky target alone,
as the paper's simulator held its drones at the edge of the danger zone.) Each one corresponds to a mechanism the
paper took from a natural collective:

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

The mechanisms of the paper's other single-mechanism designs are here too, so that any task can use them
(``SwarmConfig.paper_design`` builds each design; ``natureswarm designs`` lists the paper's versions):

======================  ================================  ====================================================
mechanism               natural source (design)           what it does here
======================  ================================  ====================================================
``Broadcast``           an open channel (broadcast)       every agent posts a short message that every agent
                                                          connected to it reads; targets the messages name
                                                          are offered
``Recruitment``         the waggle dance, quorum and      agents in contact with the others advertise their
                        stop signal of honeybees (bee)    finds, graded by quality; recruits are offered a few
                                                          advertised targets and look for themselves
``TrailReinforcement``  ant trail pheromones (ant)        finds leave anonymous marks on targets, reinforced
                                                          by use and evaporating; marked targets are offered,
                                                          ranked and labelled by strength
``TransportNetwork``    the transport network of the      a hub keeps links to reported targets that thicken
                        slime mould Physarum (slime)      with the flow the work there draws and wither
                                                          without it
``NearestNeighbours``   bird flocks (flock)               an agent sees only what its k nearest neighbours
                                                          are doing; their targets are offered
``PartnerCalls``        wolf packs (wolf)                 agents work in pairs that share finds; an agent
                                                          whose target needs more work calls its partner
``QuorumMove``          quorum responses of fish          a neighbours' move is offered once a quorum makes
                        schools (school)                  it; nobody enters a risky target alone
``SyncedMessaging``     synchronized flashing of          messages go out only at shared flash moments every
                        fireflies (firefly)               few time steps, a few per agent
======================  ================================  ====================================================

Ant trails and the slime mould's network are two classes: ant marks are laid by the agents themselves and evaporate
at a fixed rate, while the slime mould's links are kept by a hub, reachable only by agents in contact with it, and
follow a saturating feedback between a link's thickness and the work at its end.

To write a new mechanism, subclass ``Mechanism`` and override any of its hooks; ``tests/test_core.py`` has a
small example. Every mechanism is a dataclass, so a configuration can be saved and loaded as JSON
(``config.py``). State that a mechanism keeps during an episode lives in fields whose names start with ``_``; it is
reset with the episode and never saved. A mechanism never hands one agent's record to another: records are merged,
which copies the entries.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from .offline import board_post
from .record import Entry, Record
from .task import Fact, Option


class Mechanism:
    """Hooks, called by ``organizations.NatureSwarm`` in this order each time step:

    ``exchange``  pass records between agents (before decisions)
    ``shape``     filter or annotate an agent's options
    ``notes``     add lines to an agent's prompt
    ``answered``  read the fields of an agent's answer that ``fields`` asked for (a message, a signal)
    ``hold``      turn chosen options into waiting before the task acts (the quorum of fish schools)
    ``chosen``    react to the option an agent chose
    ``learn``     update after the task's step, with the facts each agent learnt

    and, whenever the organization builds an agent's options or prompt:

    ``known``     targets the mechanism has told the agent about; ``Task.options`` is asked to offer them
    ``guide``     a sentence or two of instruction for the agent's system prompt
    ``fields``    fields the agent's answer should carry besides the option, {name: what to write}

    ``shape``, ``notes``, ``known`` and ``guide`` may run in parallel for different agents, so they only read the
    mechanism's state; the other hooks run one at a time.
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

    def answered(self, swarm, agent: str, answer: dict, t: int) -> None:
        pass

    def hold(self, swarm, choices: Dict[str, str], t: int) -> None:
        pass

    def chosen(self, swarm, agent: str, option: Option, t: int) -> None:
        pass

    def learn(self, swarm, facts: Dict[str, List[Fact]], t: int) -> None:
        pass

    def known(self, swarm, agent: str) -> List[str]:
        return []

    def guide(self, swarm, agent: str) -> str:
        return ""

    def fields(self) -> Dict[str, str]:
        return {}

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


# ================================================================================================================
# The mechanisms of the paper's other single-mechanism designs
# ================================================================================================================
def _groups(swarm) -> Dict[str, FrozenSet[str]]:
    """Every agent's connected group through ``Task.neighbours`` (a link counts both ways; None: everyone)."""
    agents = list(swarm.agents)
    adj: Dict[str, Set[str]] = {a: set() for a in agents}
    for a in agents:
        n = swarm.task.neighbours(a)
        for b in (agents if n is None else n):
            if b != a and b in adj:
                adj[a].add(b)
                adj[b].add(a)
    out: Dict[str, FrozenSet[str]] = {}
    for a in agents:
        if a in out:
            continue
        group, todo = {a}, [a]
        while todo:
            for y in adj[todo.pop()]:
                if y not in group:
                    group.add(y)
                    todo.append(y)
        g = frozenset(group)
        for x in group:
            out[x] = g
    return out


def _hears(swarm, a: str, b: str) -> bool:
    """True when ``a`` and ``b`` can exchange messages directly (either one names the other as a neighbour)."""
    na, nb = swarm.task.neighbours(a), swarm.task.neighbours(b)
    return na is None or nb is None or b in na or a in nb


def _own_find(record: Record, agent: str) -> Optional[Entry]:
    """The agent's newest find that it saw itself (a ``found`` entry it observed first hand)."""
    return next((e for e in record.found() if agent in e.observers), None)


def _ranked(options: List[Tuple[Option, str]], strength: Dict[str, float]) -> List[Tuple[Option, str]]:
    """Options on targets with a strength first, strongest first; the others keep their order after them."""
    top = sorted((i for i, (o, _) in enumerate(options) if not o.wait and o.target in strength),
                 key=lambda i: (-strength[options[i][0].target], i))
    first = set(top)
    return [options[i] for i in top + [i for i in range(len(options)) if i not in first]]


def _strongest(strength: Dict[str, float], k: int) -> List[str]:
    return [x for x, _ in sorted(strength.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def _number(fact: Fact) -> float:
    """The amount of work a ``found`` fact reports: its numeric ``value`` if it has one, else 1."""
    v = fact.value
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else 1.0


def _nearest(swarm, agent: str, k: int, ring: Dict[str, int]) -> List[str]:
    """The ``k`` agents nearest to ``agent`` among those it can hear: by ``Task.position`` when the task gives
    positions, else by distance on ``ring`` (the agents in an order drawn once per episode); ties by agent order."""
    if k <= 0:
        return []
    task = swarm.task
    n = task.neighbours(agent)
    pool = [b for b in swarm.agents if b != agent] if n is None else [b for b in n if b != agent and b in ring]
    position = getattr(task, "position", None)
    here = position(agent) if position else None
    where = {b: position(b) for b in pool} if here is not None else {}
    order = {a: i for i, a in enumerate(swarm.agents)}
    if here is not None and all(p is not None for p in where.values()):
        def key(b):
            return math.dist(here, where[b]), order[b]
    else:
        m = max(1, len(ring))

        def key(b):
            d = abs(ring[b] - ring[agent])
            return min(d, m - d), order[b]
    return sorted(pool, key=key)[:k]


@dataclass
class _Channel(Mechanism):
    """Messages between agents: an inbox per agent, what each agent wrote, and the targets messages are about. A
    message is about the newest target its sender found itself; without a model, its text says what the sender is
    doing and what it saw (as a model-free post on a message board)."""
    keep: int = 10              # time steps a message stays in an inbox
    show: int = 8               # newest messages an agent reads
    relay: bool = True          # True: messages reach every agent connected through others; False: neighbours only
    _inbox: Dict[str, List[Tuple[int, str, Optional[str], str]]] = field(default_factory=dict, init=False, repr=False,
                                                                       compare=False)
    _said: Dict[str, str] = field(default_factory=dict, init=False, repr=False, compare=False)
    _saw: Dict[str, List[Fact]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _groups: Dict[str, FrozenSet[str]] = field(default_factory=dict, init=False, repr=False, compare=False)
    heard = "wrote about it"

    def reset(self, swarm):
        self._inbox = {a: [] for a in swarm.agents}
        self._said, self._saw, self._groups = {}, {}, {}

    def _recipients(self, swarm, sender: str) -> List[str]:
        if self.relay:
            group = self._groups.get(sender, frozenset())
        else:
            n = swarm.task.neighbours(sender)
            group = frozenset(swarm.agents if n is None else n)
        return [b for b in swarm.agents if b != sender and b in group]

    def _deliver(self, swarm, t: int, sender: str, about: Optional[str], text: str, to: Sequence[str]) -> None:
        for b in to:
            self._inbox.setdefault(b, []).append((t, sender, about, text[:160]))

    def _expire(self, t: int) -> None:
        self._inbox = {a: [m for m in ms if t - m[0] <= self.keep] for a, ms in self._inbox.items()}

    def _read(self, agent: str) -> List[Tuple[int, str, Optional[str], str]]:
        return self._inbox.get(agent, [])[-self.show:]

    def _text(self, swarm, agent: str, option: Option) -> str:
        said = self._said.pop(agent, "")
        if said:
            return said
        text = board_post(agent, option, [f.text or f.target for f in self._saw.get(agent, [])])
        return text[len(agent) + 2:] if text.startswith(agent + ": ") else text

    def answered(self, swarm, agent, answer, t):
        msg = str(answer.get("message") or "").strip()
        if msg:
            self._said[agent] = msg

    def learn(self, swarm, facts, t):
        self._saw = {a: list(fs) for a, fs in facts.items()}

    def known(self, swarm, agent):
        out: List[str] = []
        for _, _, about, _ in reversed(self._read(agent)):
            if about is not None and about not in out:
                out.append(about)
        return out

    def shape(self, swarm, agent, options, t):
        by: Dict[str, str] = {}
        for _, sender, about, _ in reversed(self._read(agent)):
            if about is not None:
                by.setdefault(about, sender)
        return [(o, n + (f" [{by[o.target]} {self.heard}]" if not o.wait and o.target in by else "")) for o, n in options]

    def _lines(self, agent: str, head: str, none: str) -> List[str]:
        msgs = self._read(agent)
        if not msgs:
            return [none]
        return [head] + [f"- {s} at time step {tk}" + (f" (about {about})" if about else "") + f": {text}"
                         for tk, s, about, text in msgs]


@dataclass
class Broadcast(_Channel):
    """An open channel: after each decision an agent posts a short message (written by its model, or saying what it
    does and sees), which every agent connected to it reads at its next decision; messages stay ``keep`` time steps
    and an agent reads the newest ``show``. A target a message is about is offered to its readers."""
    name = "broadcast"
    source = "an open channel that every connected agent reads"
    _pending: List[tuple] = field(default_factory=list, init=False, repr=False, compare=False)

    def guide(self, swarm, agent):
        return "Every agent can post a short message that all agents connected to it read."

    def fields(self):
        return {"message": "<one short sentence for the agents connected to you>"}

    def exchange(self, swarm, t):
        self._expire(t)
        self._groups = _groups(swarm)

    def notes(self, swarm, agent, t):
        return self._lines(agent, f"Messages you received (last {self.keep} time steps):",
                           f"You received no messages in the last {self.keep} time steps.")

    def reset(self, swarm):
        super().reset(swarm)
        self._pending = []

    def chosen(self, swarm, agent, option, t):
        e = _own_find(swarm.records[agent], agent)
        self._pending.append((t, agent, e.target if e else None, self._text(swarm, agent, option),
                              self._recipients(swarm, agent)))

    def learn(self, swarm, facts, t):
        super().learn(swarm, facts, t)
        for tk, sender, about, text, to in self._pending:      # read from the next decision on
            self._deliver(swarm, tk, sender, about, text, to)
        self._pending = []


@dataclass
class SyncedMessaging(_Channel):
    """Messages only at flash moments: an agent's radio wakes every ``period`` time steps (all at the same moment, or
    each at its own phase when ``sync`` is off); a report an agent writes waits for its next flash and then reaches the
    agents connected to it whose radios are awake. Each agent may send ``budget`` reports per episode; without a model
    it reports only after a step in which it found work itself."""
    period: int = 6
    budget: int = 5
    sync: bool = True
    name = "synchronized messages"
    source = "fireflies flash in synchrony (pulse-coupled oscillators; duty-cycled radios)"
    heard = "reported it at a flash"
    _phase: Dict[str, int] = field(default_factory=dict, init=False, repr=False, compare=False)
    _left: Dict[str, int] = field(default_factory=dict, init=False, repr=False, compare=False)
    _queued: Dict[str, Tuple[Optional[str], str]] = field(default_factory=dict, init=False, repr=False, compare=False)

    def reset(self, swarm):
        super().reset(swarm)
        self._phase = {a: 0 if self.sync else random.Random(f"{swarm.seed}|{a}|phase").randrange(self.period)
                       for a in swarm.agents}
        self._left = {a: self.budget for a in swarm.agents}
        self._queued = {}

    def awake(self, agent: str, t: int) -> bool:
        return (t + self._phase.get(agent, 0)) % self.period == 0

    def guide(self, swarm, agent):
        when = "all at the same moment" if self.sync else "each agent at its own moment"
        return (f"Radios wake only at flash moments every {self.period} time steps, {when}, and each agent may send "
                f"only {self.budget} short reports during the episode. Save them for news that others can use.")

    def fields(self):
        return {"message": "<one short report for the team, or NONE to stay silent>"}

    def exchange(self, swarm, t):
        self._expire(t)
        self._groups = _groups(swarm)
        for a in swarm.agents:
            if a in self._queued and self._left.get(a, 0) > 0 and self.awake(a, t):
                about, text = self._queued.pop(a)
                self._left[a] -= 1
                self._deliver(swarm, t, a, about, text, [b for b in self._recipients(swarm, a) if self.awake(b, t)])

    def notes(self, swarm, agent, t):
        lines = self._lines(agent, f"Reports you received at flash moments (last {self.keep} time steps):",
                            f"You received no reports in the last {self.keep} time steps.")
        left = self._left.get(agent, 0)
        nxt = (-(t + 1 + self._phase.get(agent, 0))) % self.period + 1
        lines.append(f"You have {left} of {self.budget} reports left" + (
            f"; a report you write now goes out at your next flash, in {nxt} time step{'s' if nxt > 1 else ''}."
            if left else "."))
        return lines

    def chosen(self, swarm, agent, option, t):
        said = self._said.get(agent, "")
        if self._left.get(agent, 0) <= 0 or said.strip(" .\"'").upper() in ("NONE", "NO", "SILENT", "-"):
            self._said.pop(agent, None)
            return
        if not said and not any(f.kind == "found" for f in self._saw.get(agent, [])):
            return                                      # without a model: report only news
        e = _own_find(swarm.records[agent], agent)
        self._queued[agent] = (e.target if e else None, self._text(swarm, agent, option))


@dataclass
class Recruitment(Mechanism):
    """Agents in contact with the others (``Task.coordinator_reachable``, the nest or base) advertise the newest find
    they saw themselves, with a strength of 0 to 10: the signal their model gives, or ten times the demand of their
    option on it. Every agent there watches ``watch`` adverts, drawn in proportion to strength, and is offered their
    targets; a recruit learns only the target and must look for itself (the advert does not enter its record). A
    repeated advert of the same find weakens by ``attrition``; adverts of a target stop once ``quorum`` recruits have
    left for it; an agent that has since found an advertised target finished gives a stop signal, which multiplies
    the target's adverts by ``stop``. Adverts last ``last`` time steps and vanish below strength 1."""
    watch: int = 3
    last: int = 10
    quorum: int = 2             # 0: adverts never stop for recruits
    attrition: float = 0.3
    stop: float = 0.5           # 1: no stop signals
    name = "recruitment"
    source = "honeybee foragers and scouts recruit by graded dances; a quorum and stop signals end recruitment"
    _adverts: List[dict] = field(default_factory=list, init=False, repr=False, compare=False)
    _followers: Dict[str, int] = field(default_factory=dict, init=False, repr=False, compare=False)
    _repeats: Dict[Tuple[str, str], int] = field(default_factory=dict, init=False, repr=False, compare=False)
    _watched: Dict[str, Dict[str, float]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _signal: Dict[str, float] = field(default_factory=dict, init=False, repr=False, compare=False)
    _floor: Dict[str, bool] = field(default_factory=dict, init=False, repr=False, compare=False)

    def reset(self, swarm):
        self._adverts, self._followers, self._repeats, self._watched, self._signal = [], {}, {}, {}, {}
        self._floor = {}

    def guide(self, swarm, agent):
        return ("Agents in contact with the others advertise targets they found themselves. An advertisement's "
                "strength shows how strongly its sender recommends the target, repeated advertisements fade, and a "
                "target is no longer advertised once enough agents have left for it. Agents that found an advertised "
                "target finished send stop signals that weaken its advertisements. A recruit learns only the target "
                "and must look for itself.")

    def fields(self):
        return {"signal": "<0 to 10: how strongly you advertise your newest find to the others>"}

    def exchange(self, swarm, t):
        self._adverts = [ad for ad in self._adverts if ad["until"] >= t]
        self._floor = {a: bool(swarm.task.coordinator_reachable(a)) for a in swarm.agents}
        if self.stop < 1:
            for a in swarm.agents:
                if not self._floor[a]:
                    continue
                rec = swarm.records[a]
                for ad in self._adverts:
                    e = rec.entries.get(ad["target"])
                    if (ad["agent"] != a and a not in ad["stopped"] and e is not None and e.kind == "done"
                            and a in e.observers and e.t > ad["obs"]):
                        ad["strength"] *= self.stop
                        ad["stopped"].add(a)
            self._adverts = [ad for ad in self._adverts if ad["strength"] >= 1]
        self._watched = {}
        for a in swarm.agents:
            if not self._floor[a]:
                continue
            pool = [ad for ad in self._adverts if ad["agent"] != a]
            seen: Dict[str, float] = {}
            if pool:
                rng = random.Random(f"{swarm.seed}|{a}|{t}|dance")
                weights = [max(0.1, ad["strength"]) for ad in pool]
                for _ in range(min(self.watch, len(pool))):
                    ad = rng.choices(pool, weights=weights)[0]
                    seen[ad["target"]] = max(seen.get(ad["target"], 0.0), ad["strength"])
            self._watched[a] = seen

    def known(self, swarm, agent):
        return _strongest(self._watched.get(agent, {}), self.watch)

    def shape(self, swarm, agent, options, t):
        seen = self._watched.get(agent, {})
        return [(o, n + (f" [advertised by others: strength {seen[o.target]:.0f} of 10]"
                         if not o.wait and o.target in seen else "")) for o, n in options]

    def notes(self, swarm, agent, t):
        if not self._floor.get(agent):
            return ["You are out of contact with the others and watch no advertisements."]
        seen = self._watched.get(agent, {})
        lines = (["Advertisements you watched:"] + [f"- {x}: strength {seen[x]:.0f} of 10" for x in _strongest(seen, 99)]
                 if seen else ["You watched no advertisements."])
        e = _own_find(swarm.records[agent], agent)
        if e is not None:
            lines.append(f"Your own advertisement will be for {e.target} ({e.text}, which you saw at time step {e.t}).")
        return lines

    def answered(self, swarm, agent, answer, t):
        try:
            self._signal[agent] = max(0.0, min(10.0, float(answer["signal"])))
        except (KeyError, TypeError, ValueError):
            self._signal.pop(agent, None)

    def chosen(self, swarm, agent, option, t):
        signal = self._signal.pop(agent, None)
        rec = swarm.records[agent]
        target = None if option.wait else option.target
        if target in self._watched.get(agent, {}) and not (target in rec.entries and agent in rec.entries[target].observers):
            self._followers[target] = self._followers.get(target, 0) + 1          # a recruit leaves for it
            if self.quorum and self._followers[target] >= self.quorum:
                self._adverts = [ad for ad in self._adverts if ad["target"] != target]
        e = _own_find(rec, agent)
        if not self._floor.get(agent) or e is None:
            return
        if signal is None:
            d = next((o.demand for o in swarm.options(agent) if o.target == e.target and o.demand is not None), None)
            signal = 5.0 if d is None else max(0.0, min(10.0, 10.0 * d))
        rep = self._repeats.get((agent, e.target), 0)
        self._repeats[(agent, e.target)] = rep + 1
        strength = signal * (1 - self.attrition) ** rep
        if strength >= 1 and not (self.quorum and self._followers.get(e.target, 0) >= self.quorum):
            self._adverts.append({"target": e.target, "strength": strength, "agent": agent, "until": t + self.last,
                                  "obs": e.t, "stopped": set()})


@dataclass
class TrailReinforcement(Mechanism):
    """An agent that learns first hand that a target needs work (a ``found`` fact) adds ``deposit`` to an anonymous
    mark on it, so marks grow with every agent that finds work there; every mark loses ``evaporation`` of its strength
    each time step and vanishes below ``least``. Every agent senses the marks: it is offered the ``show`` most
    strongly marked targets, its options read the strength of their marks, and with ``rank`` marked options come first,
    strongest first. With ``noentry``, an agent that finds a target finished erases its mark (the no-entry signal of
    pharaoh's ants). The marks of finished work that keep ants from searching a place twice are ``Stigmergy``."""
    deposit: float = 1.0
    evaporation: float = 0.25
    least: float = 0.2
    show: int = 3
    rank: bool = True
    noentry: bool = False
    name = "trail reinforcement"
    source = "ant trail pheromones, reinforced by every ant that adds to them, evaporate"
    _marks: Dict[str, float] = field(default_factory=dict, init=False, repr=False, compare=False)

    def reset(self, swarm):
        self._marks = {}

    def guide(self, swarm, agent):
        return ("Agents leave marks on targets where they found work. Marks are reinforced by every agent that adds to "
                "them and fade over time; you cannot see who left them.")

    def learn(self, swarm, facts, t):
        marks = {k: v * (1.0 - self.evaporation) for k, v in self._marks.items()}
        for a in swarm.agents:                          # in agent order, so that sums do not depend on dict order
            for f in facts.get(a, ()):
                if f.kind == "found":
                    marks[f.target] = marks.get(f.target, 0.0) + self.deposit
                elif f.kind == "done" and self.noentry:
                    marks.pop(f.target, None)
        self._marks = {k: v for k, v in marks.items() if v >= self.least}

    def strength(self, target: str) -> float:
        return self._marks.get(target, 0.0)

    def known(self, swarm, agent):
        return _strongest(self._marks, self.show)

    def shape(self, swarm, agent, options, t):
        out = [(o, n + (f" [trail mark {self._marks[o.target]:.1f}]" if not o.wait and o.target in self._marks else ""))
               for o, n in options]
        return _ranked(out, self._marks) if self.rank else out

    def notes(self, swarm, agent, t):
        top = _strongest(self._marks, self.show)
        if not top:
            return ["You sense no trail marks."]
        return ["Trail marks you sense (strongest first): " + "; ".join(f"{x} {self._marks[x]:.1f}" for x in top) + "."]


@dataclass
class TransportNetwork(Mechanism):
    """A hub keeps links to the targets that agents in contact with it (``Task.coordinator_reachable``) report as
    needing work. A new link has thickness 1. Each time step a link's flow is its thickness times the work last reported
    at its end (a ``found`` fact's numeric ``value``, else 1; 0 once the target is reported finished), and the
    thickness moves toward ``gain`` x flow / (1 + flow) at rate ``rate`` (Tero et al. 2010): links to targets with
    much work thicken, links whose work is finished wither, and a link thinner than ``prune`` is cut. Agents in contact
    with the hub are offered the targets of the ``show`` thickest links, and their options read the thickness,
    thickest first. The paper's corrected slime design adapted at rate 0.7, so that links to cleared sites wither in
    two or three time steps."""
    rate: float = 0.2
    gain: float = 3.0
    prune: float = 0.15
    show: int = 5
    rank: bool = True
    name = "transport network"
    source = "the adaptive transport network of the slime mould Physarum polycephalum"
    _need: Dict[str, Tuple[int, float]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _links: Dict[str, float] = field(default_factory=dict, init=False, repr=False, compare=False)
    _reach: Dict[str, bool] = field(default_factory=dict, init=False, repr=False, compare=False)

    def reset(self, swarm):
        self._need, self._links, self._reach = {}, {}, {}

    def guide(self, swarm, agent):
        return ("A hub keeps a network of links to targets that agents have reported as needing work. A link thickens "
                "while it carries flow to a target with much work and withers when that flow stops; thick links are "
                "worth following.")

    def exchange(self, swarm, t):
        self._reach = {a: bool(swarm.task.coordinator_reachable(a)) for a in swarm.agents}

    def learn(self, swarm, facts, t):
        for a in swarm.agents:
            if not swarm.task.coordinator_reachable(a):
                continue
            for f in facts.get(a, ()):
                if f.kind not in ("found", "done"):
                    continue
                p = _number(f) if f.kind == "found" else 0.0
                old = self._need.get(f.target)
                if old is None or t > old[0] or (t == old[0] and p == 0.0):    # newest wins; finished work at a tie
                    self._need[f.target] = (t, p)
        links = dict(self._links)
        for k in sorted(self._need):
            if self._need[k][1] > 0 and k not in links:
                links[k] = 1.0
        out = {}
        for k in sorted(links):
            d = links[k]
            q = d * self._need.get(k, (t, 0.0))[1]
            d += self.rate * (self.gain * q / (1.0 + q) - d)
            if d >= self.prune:
                out[k] = d
        self._links = out

    def thickness(self, target: str) -> float:
        return self._links.get(target, 0.0)

    def _sensed(self, agent: str) -> Dict[str, float]:
        return self._links if self._reach.get(agent) else {}

    def known(self, swarm, agent):
        return _strongest(self._sensed(agent), self.show)

    def shape(self, swarm, agent, options, t):
        links = self._sensed(agent)
        out = [(o, n + (f" [network link, thickness {links[o.target]:.1f}]" if not o.wait and o.target in links else ""))
               for o, n in options]
        return _ranked(out, links) if self.rank else out

    def notes(self, swarm, agent, t):
        if not self._reach.get(agent):
            return ["You are out of contact with the hub and cannot sense the network."]
        top = _strongest(self._links, self.show)
        if not top:
            return ["The network has no links yet."]
        return ["Network links from the hub to reported targets (thickest first): "
                + "; ".join(f"{x} thickness {self._links[x]:.1f}" for x in top) + "."]


@dataclass
class _Watching(Mechanism):
    """What every agent is doing as the others see it: the option it chose last (seen from the next time step on, so
    that nothing an agent sees changes while the others decide), the targets it learnt about in its last time step,
    and, for mechanisms with a ``k``, who is nearest to whom."""
    _doing: Dict[str, Tuple[Optional[str], str]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _next: Dict[str, Tuple[Optional[str], str]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _at: Dict[str, FrozenSet[str]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _ring: Dict[str, int] = field(default_factory=dict, init=False, repr=False, compare=False)
    _near: Dict[str, List[str]] = field(default_factory=dict, init=False, repr=False, compare=False)

    def reset(self, swarm):
        order = list(swarm.agents)
        random.Random(f"{swarm.seed}|ring").shuffle(order)
        self._ring = {a: i for i, a in enumerate(order)}
        self._doing, self._next, self._at, self._near = {}, {}, {}, {}

    def exchange(self, swarm, t):
        self._doing.update(self._next)
        self._next = {}
        self._near = {a: _nearest(swarm, a, getattr(self, "k", 0), self._ring) for a in swarm.agents}

    def chosen(self, swarm, agent, option, t):
        self._next[agent] = (None if option.wait else option.target, option.text)

    def learn(self, swarm, facts, t):
        self._at = {a: frozenset(f.target for f in fs) for a, fs in facts.items()}

    def target_of(self, agent: str) -> Optional[str]:
        """The target of the agent's latest choice (this time step's, once it has chosen)."""
        return self._next.get(agent, self._doing.get(agent, (None, "")))[0]

    def _status(self, agent: str) -> str:
        target, text = self._doing.get(agent, (None, ""))
        return text or "has not chosen yet"


@dataclass
class NearestNeighbours(_Watching):
    """An agent sees what its ``k`` nearest neighbours are doing (the option each chose last) and is offered their
    targets. Nearest by ``Task.position`` among the agents ``Task.neighbours`` names; for a task without positions,
    the nearest on a ring of the agents in an order drawn once per episode (the topological neighbourhood of the
    paper's flock in NatureEnv). With ``verified``, a neighbour's target is offered only once the neighbour works there
    (it learnt something about the target in its last time step)."""
    k: int = 3
    verified: bool = False
    name = "nearest neighbours"
    source = "birds in a flock align with a few nearest neighbours"

    def guide(self, swarm, agent):
        return ("You can see only what your nearest neighbours are doing. Move with them when their choice seems sound, "
                "and keep your own judgement rather than copying.")

    def _targets(self, agent: str) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for b in self._near.get(agent, []):
            target = self._doing.get(b, (None, ""))[0]
            if target and (not self.verified or target in self._at.get(b, ())):
                out.setdefault(target, []).append(b)
        return out

    def known(self, swarm, agent):
        return list(self._targets(agent))

    def shape(self, swarm, agent, options, t):
        on = self._targets(agent)
        return [(o, n + (f" [neighbour {', '.join(on[o.target])} on it]" if not o.wait and o.target in on else ""))
                for o, n in options]

    def notes(self, swarm, agent, t):
        near = self._near.get(agent, [])
        if not near:
            return ["No other agent is near you."]
        return ["What the agents nearest to you are doing:"] + [f"- {b}: {self._status(b)}" for b in near]


@dataclass
class QuorumMove(_Watching):
    """An agent sees what its ``k`` nearest neighbours are doing (as with ``NearestNeighbours``). A target it hears of
    only through their moves is offered once ``quorum`` of them are on it (with ``strict`` off, once one is, with the
    count shown). A target that the agent or one of those neighbours learnt in the last ``memory`` time steps to be
    risky (a fact of kind ``danger``) is entered only in company: an agent that chooses it while fewer than ``quorum``
    agents in all choose it or are already on it is held at its edge (its choice becomes the waiting option) and the
    agents near it see that it waits for company; it is told when ``stage`` time steps pass without company."""
    quorum: int = 2
    k: int = 4
    strict: bool = True
    memory: int = 10
    stage: int = 6
    name = "quorum moves"
    source = "fish schools join a move once a quorum makes it"
    _danger: Dict[str, Dict[str, int]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _risky: Dict[str, FrozenSet[str]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _staged: Dict[str, Tuple[str, int]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _alone: Dict[str, str] = field(default_factory=dict, init=False, repr=False, compare=False)

    def reset(self, swarm):
        super().reset(swarm)
        self._danger, self._risky, self._staged, self._alone = {}, {}, {}, {}

    def guide(self, swarm, agent):
        return (f"You see what the agents nearest to you are doing. Join a move once a quorum of them (at least "
                f"{self.quorum}) make it, and never enter a risky target alone: you wait at its edge until another "
                "agent heads for the same place.")

    def exchange(self, swarm, t):
        super().exchange(swarm, t)
        self._alone = {a: x for a, (x, since) in self._staged.items() if t - since >= self.stage}
        self._staged = {a: s for a, s in self._staged.items() if a not in self._alone}
        self._risky = {}
        for a in swarm.agents:
            seen = {}
            for b in [a] + self._near.get(a, []):
                for x, tk in self._danger.get(b, {}).items():
                    if t - tk <= self.memory:
                        seen[x] = tk
            self._risky[a] = frozenset(seen)

    def learn(self, swarm, facts, t):
        super().learn(swarm, facts, t)
        for a in swarm.agents:
            for f in facts.get(a, ()):
                if f.kind == "danger":
                    self._danger.setdefault(a, {})[f.target] = t

    def _moves(self, agent: str) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for b in self._near.get(agent, []):
            target = self._doing.get(b, (None, ""))[0]
            if target:
                out[target] = out.get(target, 0) + 1
        return out

    def _company(self, agent: str, target: str) -> int:
        on = {b for b, (x, _) in self._doing.items() if x == target}
        on |= {b for b, (x, _) in self._staged.items() if x == target}
        return len(on - {agent})

    def known(self, swarm, agent):
        need = self.quorum if self.strict else 1
        return [x for x, c in sorted(self._moves(agent).items(), key=lambda kv: (-kv[1], kv[0])) if c >= need]

    def shape(self, swarm, agent, options, t):
        moves, risky, out = self._moves(agent), self._risky.get(agent, frozenset()), []
        for o, n in options:
            if not o.wait and o.target in moves:
                n += f" [{moves[o.target]} of your nearest neighbours moved here]"
            if not o.wait and o.target in risky:
                n += (f" [risky: {self._company(agent, o.target)} other agent(s) on it or waiting at its edge; never "
                      "enter alone]")
            out.append((o, n))
        return out

    def notes(self, swarm, agent, t):
        near = self._near.get(agent, [])
        lines = (["What the agents nearest to you are doing:"] +
                 [f"- {b}: " + (f"waiting for company at the edge of {self._staged[b][0]}" if b in self._staged
                                else self._status(b)) for b in near]) if near else ["No other agent is near you."]
        if agent in self._staged:
            x, since = self._staged[agent]
            lines.append(f"You are waiting at the edge of {x} for company (since time step {since}); choose it again "
                         "to enter once another agent heads there.")
        if agent in self._alone:
            lines.append(f"No other agent joined you at the edge of {self._alone[agent]}.")
        return lines

    def hold(self, swarm, choices, t):
        if not any(self._risky.values()):
            return
        offered = {a: {o.id: o for o in swarm.options(a)} for a in choices}
        target = {a: (None if offered[a].get(oid) is None or offered[a][oid].wait else offered[a][oid].target)
                  for a, oid in choices.items()}
        count: Dict[str, int] = {}
        for a, x in target.items():
            if x:
                count[x] = count.get(x, 0) + 1
        for b, (x, _) in self._doing.items():
            if b not in choices and x:                  # still on it, busy with earlier work
                count[x] = count.get(x, 0) + 1
        for a in [a for a in swarm.agents if a in choices]:
            x = target[a]
            if x and x in self._risky.get(a, ()) and count.get(x, 0) < self.quorum:
                wait = next((o for o in offered[a].values() if o.wait), None)
                if wait is not None:
                    choices[a] = wait.id
                    if self._staged.get(a, (None, 0))[0] != x:
                        self._staged[a] = (x, t)
            elif a in self._staged:
                del self._staged[a]                     # it entered in company, or chose something else


@dataclass
class PartnerCalls(_Watching):
    """Agents work in fixed pairs (the first and second agent, the third and fourth, and so on). While partners can
    hear each other (``Task.neighbours``), each takes into its record the finds its partner saw first hand and sees
    what its partner is doing. An agent whose target still needs work after its own time step there (it learnt a
    ``found`` fact on the target it worked on) calls its partner: the partner is offered the target, marked as a call.
    With ``roles``, the first agent of a pair leads (it chooses where the pair works) and the second flanks it."""
    roles: bool = True
    name = "partner calls"
    source = "wolves hunt in packs; large prey needs more than one hunter"
    _calls: Dict[str, Tuple[str, str, int]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _pending: Dict[str, Tuple[str, str, int]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _hear: Dict[str, bool] = field(default_factory=dict, init=False, repr=False, compare=False)

    def reset(self, swarm):
        super().reset(swarm)
        self._calls, self._pending, self._hear = {}, {}, {}

    @staticmethod
    def partner(swarm, agent: str) -> Optional[str]:
        agents = list(swarm.agents)
        j = agents.index(agent) ^ 1
        return agents[j] if j < len(agents) else None

    def _lead(self, swarm, agent: str) -> bool:
        return list(swarm.agents).index(agent) % 2 == 0

    def guide(self, swarm, agent):
        p = self.partner(swarm, agent)
        if p is None:
            return "You have no partner: you work alone."
        share = "While you can hear each other, your partner's finds reach you"
        if not self.roles:
            return (f"You work in a pair with {p}. {share}, and an agent at a target that needs more than one agent "
                    "calls its partner there.")
        if self._lead(swarm, agent):
            return (f"You work in a pair with {p} and lead it: you choose where the pair works, and you call your "
                    f"partner when a target needs more than one agent. {share}.")
        return (f"You work in a pair with {p}, your lead: it chooses where the pair works; you work next to it and "
                f"join it when it calls you to a target that needs more than one agent. {share}.")

    def exchange(self, swarm, t):
        super().exchange(swarm, t)
        self._hear = {}
        for a in swarm.agents:
            p = self.partner(swarm, a)
            self._hear[a] = p is not None and _hears(swarm, a, p)
        snap = {}
        for a in swarm.agents:                          # what each partner saw itself, before anything is merged
            p = self.partner(swarm, a)
            if self._hear[a]:
                r = swarm.records[p]
                snap[a] = Record(p, {k: e for k, e in r.entries.items() if p in e.observers})
        for a, r in snap.items():
            swarm.records[a].merge(r)
        self._calls = {a: c for a, c in self._pending.items() if self._hear.get(a)}

    def learn(self, swarm, facts, t):
        super().learn(swarm, facts, t)
        self._pending = {}
        for a in swarm.agents:
            p, x = self.partner(swarm, a), self.target_of(a)
            f = next((f for f in facts.get(a, ()) if x and f.target == x and f.kind == "found"), None)
            if p is not None and f is not None:
                self._pending[p] = (x, f.text or x, t)

    def known(self, swarm, agent):
        return [self._calls[agent][0]] if agent in self._calls else []

    def shape(self, swarm, agent, options, t):
        p = self.partner(swarm, agent)
        if p is None or not self._hear.get(agent):
            return options
        call = self._calls.get(agent, (None, "", 0))[0]
        on = self._doing.get(p, (None, ""))[0]
        out = []
        for o, n in options:
            if not o.wait and o.target == call:
                n += f" [your partner {p} calls you here]"
            elif not o.wait and o.target == on:
                n += f" [your partner {p} is on it]"
            out.append((o, n))
        return out

    def notes(self, swarm, agent, t):
        p = self.partner(swarm, agent)
        if p is None:
            return []
        role = (" (your flank)" if self._lead(swarm, agent) else " (your lead)") if self.roles else ""
        if not self._hear.get(agent):
            return [f"Your partner {p}{role} is out of reach."]
        lines = [f"Your partner {p}{role}: {self._status(p)}."]
        if agent in self._calls:
            x, why, tk = self._calls[agent]
            lines.append(f"It is calling you to {x}: {why}. It needs more than one agent there.")
        return lines


MECHANISMS = {c.__name__: c for c in (Stigmergy, Fading, NeighbourSharing, NetworkSharing, ClaimMarks, FirstHandReports,
                                      ResponseThreshold, Broadcast, SyncedMessaging, Recruitment, TrailReinforcement,
                                      TransportNetwork, NearestNeighbours, QuorumMove, PartnerCalls)}


def from_dict(d: dict) -> Mechanism:
    d = dict(d)
    cls = MECHANISMS[d.pop("type")]
    return cls(**d)


def describe(mechanisms: Sequence[Mechanism]) -> str:
    return " + ".join(m.name for m in mechanisms) or "no mechanism"
