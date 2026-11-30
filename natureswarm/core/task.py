"""The interface between NatureSwarm and an environment.

An environment is anything in which several agents repeatedly choose among options: drones choosing sites to search,
county health departments choosing where to test, on-call engineers choosing tickets, robots choosing shelves. To put
NatureSwarm (or a central coordinator, or a message board) on it, write one class with six methods::

    class MyTask(Task):
        def agents(self):            return ["a0", "a1", ...]
        def describe(self):          return "You are one of 12 robots restocking a warehouse ..."
        def observe(self, agent):    return "You are at aisle 4, carrying nothing. Shelf 4B is empty."
        def options(self, agent, known=()):
                                     return [Option("4B", "restock shelf 4B", target="shelf:4B"), ...]
        def step(self, choices):     ...  # apply {agent: option id}; return the facts each agent learnt
        def score(self):             return fraction_of_shelves_stocked

and, if the agents have a notion of who can hear whom, ``neighbours(agent)`` (and of where they are, ``position(agent)``,
which the flock's nearest-neighbour mechanism uses). ``known`` lists the targets the agent
has heard about from others; offering options on them is how shared information becomes a choice. Everything else (the record each agent
keeps, what it passes to whom, how options are marked or filtered, who decides) belongs to the organization and its
mechanisms, which never look inside the task: they see only agents, options, targets and facts.

The vocabulary is deliberately small:

``Option``  something an agent can do now. Its ``target`` names the piece of the world the option acts on (a cell, a
            site, a county, a ticket), so that mechanisms can tell when two agents go for the same thing, or when an
            option leads to work that is already finished. ``demand`` is an optional number saying how urgent the
            target looks to this agent (used by response thresholds).
``Fact``    something an agent learnt in a time step: ``kind`` is ``done`` (work on the target is finished: an area
            searched, a ticket closed), ``found`` (the target needs work: victims seen, an outbreak detected),
            ``danger`` (entering the target is risky: a fire front; read by the fish school's quorum moves) or
            ``note`` (anything else worth passing on). Facts are what records are made of; a record keeps the newest
            fact per target, so report a target's danger and the work it needs in different time steps, or the
            danger under a target of its own (``"edge:4,7"``).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class Option:
    """One thing an agent can do in this time step."""
    id: str                         # short identifier the agent answers with ("A", "move-3-4", "ticket-17")
    text: str                       # what the option does, in words the model reads
    target: Optional[str] = None    # the piece of the world it acts on, shared across agents ("cell:3,4")
    demand: Optional[float] = None  # how strongly the target calls for work, as this agent sees it (0 = none)
    wait: bool = False              # the option that does nothing; offered when nothing else is


@dataclass(frozen=True)
class Fact:
    """Something an agent learnt in a time step."""
    target: str
    kind: str = "note"              # "done", "found", "danger" or "note"
    text: str = ""                  # how the fact reads in a record ("3 victims seen at (4, 7)")
    value: Any = None               # optional payload for programmatic use (a count, a level)


@dataclass
class StepResult:
    """What ``Task.step`` returns: the facts each agent learnt, and anything to log."""
    facts: Dict[str, List[Fact]] = field(default_factory=dict)
    info: Dict[str, Any] = field(default_factory=dict)


class Task(ABC):
    """One episode of an environment. Subclass it; see the module docstring."""

    #: maximum number of time steps; ``done()`` may end the episode earlier
    horizon: int = 50

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.t = 0

    # ---- required -------------------------------------------------------------------------------------------
    @abstractmethod
    def agents(self) -> Sequence[str]:
        """Identifiers of the agents, in a fixed order."""

    @abstractmethod
    def describe(self) -> str:
        """The task as one agent should understand it: goal, what options do, how the team is scored."""

    @abstractmethod
    def observe(self, agent: str) -> str:
        """What this agent perceives now, in words (its own state and surroundings, not the team's)."""

    @abstractmethod
    def options(self, agent: str, known: Sequence[str] = ()) -> List[Option]:
        """What this agent can do now. Return at least one option (a waiting option is fine).

        ``known`` lists targets the agent has learnt about from others (through its record, a coordinator or a
        board): a task may offer options on them (go to a site another agent reported) that the agent's own
        observation would not give. It is how information passed between agents turns into choices.
        """

    @abstractmethod
    def step(self, choices: Dict[str, str]) -> StepResult:
        """Apply one option id per agent (agents missing from ``choices`` wait) and advance one time step."""

    @abstractmethod
    def score(self) -> float:
        """The team's score so far, higher is better (a fraction in [0, 1] reads best in reports)."""

    # ---- optional -------------------------------------------------------------------------------------------
    def neighbours(self, agent: str) -> Optional[List[str]]:
        """Agents this agent can exchange information with now (radio range, team, graph edge).

        ``None`` means the task has no such notion; neighbour-based mechanisms then treat every agent as a
        neighbour. Return an empty list for an agent that is cut off.
        """
        return None

    def position(self, agent: str) -> Optional[Sequence[float]]:
        """Where the agent is now, as coordinates (``(x, y)``), if the task has positions; ``None`` otherwise. Only
        the nearest-neighbour mechanisms read it; without positions they fall back on a ring of the agents."""
        return None

    def coordinator_reachable(self, agent: str) -> bool:
        """False while this agent cannot exchange messages with a coordinator (radio loss, a silent base)."""
        return True

    def busy(self, agent: str) -> bool:
        """True while the agent is committed to earlier work and does not need a decision this time step."""
        return False

    def done(self) -> bool:
        """True when the episode has ended before the horizon."""
        return False

    def summary(self) -> Dict[str, Any]:
        """Task-specific measures to store with the episode result (coverage, duplicates, ...)."""
        return {}


def option_by_id(options: Sequence[Option], answer: str) -> Optional[Option]:
    """The option an answer names: an exact id, a bracketed id, or an id at the start of the answer."""
    if not options:
        return None
    a = (answer or "").strip().strip("`").strip()
    ids = {o.id: o for o in options}
    if a in ids:
        return ids[a]
    import re
    for pat in (r"\"option\"\s*:\s*\"([^\"]+)\"", r"\[([^\]]+)\]", r"^([\w\-:.,]+)"):
        m = re.search(pat, a)
        if m and m.group(1).strip() in ids:
            return ids[m.group(1).strip()]
    low = a.lower()
    for o in options:                                    # the id appears as a word in the answer
        if re.search(r"(?<![\w-])" + re.escape(o.id.lower()) + r"(?![\w-])", low):
            return o
    return None


def waiting_option(options: Sequence[Option]) -> Option:
    """The option to fall back on: the waiting option if there is one, else the first."""
    for o in options:
        if o.wait:
            return o
    return options[0]
