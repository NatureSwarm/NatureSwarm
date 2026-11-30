"""Organizations: who reads what, and who decides.

``NatureSwarm(mechanisms, model)``  every agent decides only for itself, from what it sees and from a record that
                                    the task's mechanisms build; with ``coordinator=`` and ``switch=`` the agents follow
                                    a coordinator only while it serves them promptly
``CentralCoordinator(model)``       one agent reads every agent's report and, in one reply, gives every agent its
                                    option (the paper's central coordinator)
``MessageBoard(model)``             every agent posts a short message on what it is doing and what it sees, reads
                                    every post and decides only for itself (shared message pools)
``Solitary(model)``                 every agent decides from what it sees alone (NatureSwarm with no mechanism)

All four run on any ``Task`` and with any ``Model`` (or none: see ``offline.py``). Their prompts are written for a
general task; the paper's test beds keep their own prompts in ``natureswarm.rescueenv``, ``natureenv`` and
``pandemicenv``. ``natureswarm prompts`` prints the prompts of either layer without calling a model
(docs/prompts.md).
"""
from __future__ import annotations

import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from . import offline
from .mechanisms import Mechanism, describe
from .models import Completion, Model, as_model
from .record import Record
from .task import Fact, Option, StepResult, Task, option_by_id, waiting_option

ANSWER_OWN = ('Answer with JSON only: {"option": "<id of one option>"}.')
ANSWER_BOARD = ('Answer with JSON only: {"option": "<id of one option>", "post": "<one short sentence for the board '
                'on what you are doing and what you see>"}.')


def answer_format(fields: Dict[str, str]) -> str:
    """The answer an agent is asked for: the option, and any fields its mechanisms read (a message, a signal)."""
    if not fields:
        return ANSWER_OWN
    return ('Answer with JSON only: {"option": "<id of one option>"' + "".join(f', "{k}": "{v}"' for k, v in fields.items())
            + "}.")


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    failures: int = 0

    def add(self, c: Optional[Completion]) -> None:
        if c is None:
            self.failures += 1
            return
        self.calls += 1
        self.prompt_tokens += c.prompt_tokens
        self.output_tokens += c.output_tokens
        self.cost_usd += c.cost_usd


class Organization:
    """Base class. Subclasses implement ``decide``; ``learn`` sees the facts of each step."""
    label = "organization"

    def __init__(self, model=None, *, workers: int = 16, max_options: int = 30):
        self.model: Optional[Model] = as_model(model)
        self.workers, self.max_options = workers, max_options
        self.usage = Usage()
        self._lock = threading.Lock()

    def reset(self, task: Task, seed: int = 0) -> None:
        self.task, self.seed = task, seed
        self.agents = list(task.agents())
        self.rng = random.Random(seed * 7919 + 17)
        self.usage = Usage()

    def decide(self, task: Task, t: int) -> Dict[str, str]:  # pragma: no cover - interface
        raise NotImplementedError

    def learn(self, task: Task, result: StepResult, t: int) -> None:
        pass

    def total_usage(self) -> Usage:
        """Model calls, tokens and cost of the episode so far, coordinator included."""
        return self.usage

    def known(self, agent: str) -> List[str]:
        """Targets the agent has heard about from others, passed to ``Task.options``."""
        return []

    def options(self, agent: str) -> List[Option]:
        return self.task.options(agent, self.known(agent))

    # ---- helpers --------------------------------------------------------------------------------------------
    def _ask(self, system: str, user: str, seed: int) -> Optional[Completion]:
        try:
            c = self.model.complete(system, user, seed=seed)
        except Exception:  # noqa: BLE001 - a failed call is a lost decision, as in the paper's runs
            c = None
        with self._lock:
            self.usage.add(c)
        return c

    def _pending(self, task: Task) -> List[str]:
        return [a for a in self.agents if not task.busy(a)]

    def _parallel(self, fn, items):
        if self.model is None or self.workers <= 1 or len(items) <= 1:
            return [fn(x) for x in items]
        with ThreadPoolExecutor(max_workers=min(self.workers, len(items))) as ex:
            return list(ex.map(fn, items))

    def _trim(self, options: List[Tuple[Option, str]]) -> List[Tuple[Option, str]]:
        if len(options) <= self.max_options:
            return options
        waits = [x for x in options if x[0].wait]
        real = sorted((x for x in options if not x[0].wait), key=lambda x: -(x[0].demand or 0.0))
        return real[: self.max_options - len(waits)] + waits


def option_lines(options: Sequence[Tuple[Option, str]]) -> str:
    return "\n".join(f"[{o.id}] {o.text}{n}" for o, n in options)


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            v = json.loads(m.group(0))
            return v if isinstance(v, dict) else {}
        except json.JSONDecodeError:
            pass
    return {}


def _agent_seed(seed: int, t: int, agent: str) -> int:
    return (seed * 1_000_003 + t * 10_007 + sum(map(ord, agent)) * 131) % (2 ** 31)


# ================================================================================================================
@dataclass
class Switch:
    """When a team under a coordinator stops following it (the honeybee forager that waits too long to unload)."""
    max_unusable: float = 0.5   # share of a reply's orders that could not be used
    max_silent: int = 6         # time steps without a usable reply
    max_wait_s: Optional[float] = None   # wall-clock seconds a reply may take; None: no limit

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class NatureSwarm(Organization):
    """Each agent decides only for itself, from its observation and its record, shaped by the mechanisms."""
    label = "NatureSwarm"

    def __init__(self, mechanisms: Sequence[Mechanism] = (), model=None, *, coordinator: "CentralCoordinator" = None,
                 switch: Optional[Switch] = None, record_lines: int = 12, **kw):
        super().__init__(model, **kw)
        self.mechanisms = list(mechanisms)
        self.coordinator = coordinator
        self.switch = switch or (Switch() if coordinator is not None else None)
        self.record_lines = record_lines

    @property
    def name(self) -> str:
        s = "NatureSwarm (" + describe(self.mechanisms) + ")"
        return s + " with a coordinator" if self.coordinator is not None else s

    def reset(self, task, seed=0):
        super().reset(task, seed)
        self.records: Dict[str, Record] = {a: Record(a) for a in self.agents}
        for m in self.mechanisms:
            m.reset(self)
        self.following = self.coordinator is not None
        self.silent = 0
        self.switched_at: Optional[int] = None
        if self.coordinator is not None:
            self.coordinator.reset(task, seed)

    def known(self, agent):
        out = [e.target for e in self.records[agent].found()]
        seen = set(out)
        for m in self.mechanisms:                   # targets a mechanism told the agent about (an advert, a call)
            for x in m.known(self, agent):
                if x not in seen:
                    seen.add(x)
                    out.append(x)
        return out

    # The record, the mechanisms and the prompt of one agent
    def shaped(self, agent: str, t: int) -> List[Tuple[Option, str]]:
        opts = [(o, "") for o in self.options(agent)]
        for m in self.mechanisms:
            opts = m.shape(self, agent, opts, t)
        return self._trim(opts)

    def fields(self) -> Dict[str, str]:
        """Fields the agents' answers carry besides the option, as the mechanisms ask for them."""
        out: Dict[str, str] = {}
        for m in self.mechanisms:
            out.update(m.fields())
        return out

    def prompt(self, agent: str, t: int, options) -> Tuple[str, str]:
        guides = "".join(g.strip() + " " for m in self.mechanisms for g in [m.guide(self, agent)] if g)
        system = (self.task.describe().strip() + "\n\nYou are agent " + agent + ". You decide only for yourself; "
                  "nobody gives you orders. " + guides + answer_format(self.fields()))
        rec = self.records[agent].lines(t, max_found=self.record_lines)
        notes = [line for m in self.mechanisms for line in m.notes(self, agent, t)]
        parts = [f"Time step {t}.", "What you see:\n" + self.task.observe(agent).strip()]
        if rec:
            head = "Your record of the team's reports:" if self.mechanisms else "What you have learnt so far:"
            parts.append(head + "\n" + "\n".join(rec))
        if notes:
            parts.append("\n".join(notes))
        parts.append("Your options:\n" + option_lines(options))
        return system, "\n\n".join(parts)

    def _own(self, agent: str, t: int) -> Tuple[str, Option, dict]:
        options = self.shaped(agent, t)
        if self.model is None:
            return agent, offline.choose_own(options, self.rng), {}
        system, user = self.prompt(agent, t, options)
        c = self._ask(system, user, _agent_seed(self.seed, t, agent))
        answer = parse_json(c.text) if c else {}
        ans = answer.get("option", c.text) if c else ""
        o = option_by_id([o for o, _ in options], str(ans))
        return agent, o or waiting_option([o for o, _ in options]), answer

    def decide(self, task, t):
        for m in self.mechanisms:
            m.exchange(self, t)
        pending = self._pending(task)
        orders: Dict[str, str] = {}
        if self.following:
            t0 = time.monotonic()
            orders, usable = self.coordinator.orders(task, t, pending)
            slow = self.switch.max_wait_s is not None and time.monotonic() - t0 > self.switch.max_wait_s
            asked = max(1, len([a for a in pending if task.coordinator_reachable(a)]))
            unusable = 1 - usable / asked
            self.silent = self.silent + 1 if usable == 0 else 0
            if slow or unusable > self.switch.max_unusable or self.silent >= self.switch.max_silent:
                self.following, self.switched_at, orders = False, t, {}
        own = [a for a in pending if a not in orders]
        choices = dict(orders)
        answers = {}
        for agent, o, answer in self._parallel(lambda a: self._own(a, t), own):
            choices[agent] = o.id
            answers[agent] = answer
        for a in own:                                           # the fields mechanisms asked for (a message, a signal)
            for m in self.mechanisms:
                m.answered(self, a, answers[a], t)
        for m in self.mechanisms:                               # a quorum may hold an agent back
            m.hold(self, choices, t)
        for a in pending:                                       # mechanisms see every agent's choice
            opts = {o.id: o for o in self.options(a)}
            if choices.get(a) in opts:
                for m in self.mechanisms:
                    m.chosen(self, a, opts[choices[a]], t)
        return choices

    def learn(self, task, result, t):
        for a, facts in result.facts.items():
            if a in self.records:
                self.records[a].observe(facts, t)
        for m in self.mechanisms:
            m.learn(self, result.facts, t)
        if self.coordinator is not None:
            self.coordinator.learn(task, result, t)

    def total_usage(self) -> Usage:
        u = Usage(**self.usage.__dict__)
        if self.coordinator is not None:
            c = self.coordinator.usage
            u.calls, u.prompt_tokens = u.calls + c.calls, u.prompt_tokens + c.prompt_tokens
            u.output_tokens, u.cost_usd, u.failures = (u.output_tokens + c.output_tokens, u.cost_usd + c.cost_usd,
                                                       u.failures + c.failures)
        return u


# ================================================================================================================
class CentralCoordinator(Organization):
    """One agent reads every agent's report and, in one reply, gives each agent waiting for a decision its option.

    ``every``: call the coordinator every so many time steps; in between, agents keep their last order while it is
    still offered, and wait otherwise.
    """
    label = "central coordinator"

    def __init__(self, model=None, *, every: int = 1, max_report_chars: int = 600, **kw):
        super().__init__(model, **kw)
        self.every, self.max_report_chars = every, max_report_chars

    name = property(lambda self: "central coordinator")

    def reset(self, task, seed=0):
        super().reset(task, seed)
        self.last: Dict[str, str] = {}
        self.record = Record("coordinator")         # every fact the reachable agents reported

    def known(self, agent):
        return [e.target for e in self.record.found()]

    def learn(self, task, result, t):
        for a, facts in result.facts.items():
            if task.coordinator_reachable(a):
                self.record.observe(facts, t)

    def prompt(self, task: Task, t: int, options: Dict[str, List[Option]]) -> Tuple[str, str]:
        system = (task.describe().strip() + "\n\nYou are the coordinator of the whole team. You read every agent's "
                  "report and give every agent listed under 'Agents waiting for an order' exactly one of its own "
                  'options. Answer with JSON only: {"orders": {"<agent>": "<option id>", ...}}.')
        reports = []
        for a in self.agents:
            if not task.coordinator_reachable(a):
                continue
            r = task.observe(a).strip().replace("\n", " ")
            reports.append(f"{a}: {r[: self.max_report_chars]}")
        known = self.record.lines(t, max_found=40, max_claims=0)
        if known:
            reports.append("Reported so far:\n" + "\n".join(known))
        waiting = [f"{a}:\n" + option_lines([(o, "") for o in opts]) for a, opts in options.items()]
        user = (f"Time step {t}.\n\nReports from the team:\n" + "\n".join(reports) +
                "\n\nAgents waiting for an order, with their options:\n\n" + "\n\n".join(waiting))
        return system, user

    def orders(self, task: Task, t: int, pending: Sequence[str]) -> Tuple[Dict[str, str], int]:
        """Orders for the pending agents the coordinator can reach, and how many of them were usable."""
        reach = [a for a in pending if task.coordinator_reachable(a)]
        if not reach:
            return {}, 0
        opts = {a: [o for o, _ in self._trim([(o, "") for o in self.options(a)])] for a in reach}
        if self.model is None:
            got = offline.assign_all(opts, self.rng, done=self.record.done_targets())
            return {a: o.id for a, o in got.items()}, len(got)
        system, user = self.prompt(task, t, opts)
        c = self._ask(system, user, _agent_seed(self.seed, t, "coordinator"))
        raw = parse_json(c.text).get("orders", {}) if c else {}
        out = {}
        if isinstance(raw, dict):
            for a, oid in raw.items():
                if a in opts:
                    o = option_by_id(opts[a], str(oid))
                    if o is not None:
                        out[a] = o.id
        return out, len(out)

    def decide(self, task, t):
        pending = self._pending(task)
        if t % self.every == 0:
            orders, _ = self.orders(task, t, pending)
            self.last.update(orders)
        choices = {}
        for a in pending:
            offered = {o.id for o in self.options(a)}
            if self.last.get(a) in offered:
                choices[a] = self.last[a]
        return choices


# ================================================================================================================
class MessageBoard(Organization):
    """Every agent posts a short message, reads every post and decides only for itself."""
    label = "message board"
    name = property(lambda self: "message board")

    def __init__(self, model=None, *, max_posts: Optional[int] = None, **kw):
        super().__init__(model, **kw)
        self.max_posts = max_posts

    def reset(self, task, seed=0):
        super().reset(task, seed)
        self.posts: Dict[str, Tuple[int, str]] = {}
        self.doing: Dict[str, Option] = {}
        self.seen: Dict[str, List[str]] = {}
        self.record = Record("board")               # what the posts reported (agents post what they see)

    def known(self, agent):
        return [e.target for e in self.record.found()]

    def prompt(self, agent: str, t: int, options) -> Tuple[str, str]:
        system = (self.task.describe().strip() + "\n\nYou are agent " + agent + ". The team shares a message board: "
                  "every agent posts what it is doing and what it sees, and everyone reads every post. You decide "
                  "only for yourself. " + ANSWER_BOARD)
        posts = sorted(self.posts.items(), key=lambda kv: -kv[1][0])
        if self.max_posts:
            posts = posts[: self.max_posts]
        board = "\n".join(f"(step {pt}) {txt}" for _, (pt, txt) in posts) or "(no posts yet)"
        user = (f"Time step {t}.\n\nWhat you see:\n{self.task.observe(agent).strip()}\n\nThe message board:\n{board}"
                f"\n\nYour options:\n{option_lines(options)}")
        return system, user

    def _one(self, agent: str, t: int):
        options = self._trim([(o, "") for o in self.options(agent)])
        if self.model is None:
            others = {o.target for a, o in self.doing.items() if a != agent and o.target}
            o = offline.choose_own(options, self.rng, avoid=others | set(self.record.done_targets()))
            return agent, o, offline.board_post(agent, o, self.seen.get(agent, []))
        system, user = self.prompt(agent, t, options)
        c = self._ask(system, user, _agent_seed(self.seed, t, agent))
        d = parse_json(c.text) if c else {}
        o = option_by_id([o for o, _ in options], str(d.get("option", c.text if c else "")))
        o = o or waiting_option([o for o, _ in options])
        post = str(d.get("post") or offline.board_post(agent, o, self.seen.get(agent, [])))[:300]
        return agent, o, f"{agent}: {post}" if not post.startswith(agent) else post

    def decide(self, task, t):
        out = {}
        for agent, o, post in self._parallel(lambda a: self._one(a, t), self._pending(task)):
            out[agent] = o.id
            self.doing[agent] = o
            self.posts[agent] = (t, post)
        return out

    def learn(self, task, result, t):
        self.seen = {a: [f.text or f.target for f in fs] for a, fs in result.facts.items()}
        for a, facts in result.facts.items():
            self.record.observe(facts, t)


class Solitary(NatureSwarm):
    """Each agent decides from what it sees and what it has learnt itself: NatureSwarm without mechanisms, so no
    record passes between agents."""
    label = "solitary"
    name = property(lambda self: "solitary agents")

    def __init__(self, model=None, **kw):
        super().__init__((), model, **kw)


__all__ = ["Organization", "NatureSwarm", "CentralCoordinator", "MessageBoard", "Solitary", "Switch", "Usage",
           "Fact"]
