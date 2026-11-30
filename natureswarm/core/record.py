"""The record each NatureSwarm agent keeps: what is known about each target, who saw it, and when.

A record maps a target to an ``Entry``. Entries come from the agent's own facts (first hand), from other agents'
records when the organization lets records pass (second hand), and from claims (which agent has taken which target).
Merging keeps, for each target, the newest entry (at equal times, finished work wins) and the set of agents that
observed it first hand, so a record can say "victims at (4, 7), seen by 3 drones, newest report 2 time steps ago" without any agent being in charge of it.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, FrozenSet, Iterable, List, Optional

from .task import Fact


@dataclass
class Entry:
    target: str
    kind: str                         # "done", "found", "note" or "claim"
    text: str
    t: int                            # time step of the newest observation
    observers: FrozenSet[str] = frozenset()   # agents that saw it first hand
    claimant: Optional[str] = None    # for claims: the agent that took the target

    def age(self, now: int) -> int:
        return now - self.t


@dataclass
class Record:
    owner: str
    entries: Dict[str, Entry] = field(default_factory=dict)       # facts by target
    claims: Dict[str, Entry] = field(default_factory=dict)        # claims by agent

    # ---- writing ----------------------------------------------------------------------------------------------
    def observe(self, facts: Iterable[Fact], t: int) -> None:
        """Add the owner's own facts (first hand). A newer observation replaces an older one of any kind, so work
        can reopen (a shelf empties again); within one time step, finished work wins."""
        for f in facts:
            old = self.entries.get(f.target)
            if old is not None and old.kind == "done" and f.kind != "done" and old.t >= t:
                continue
            obs = (old.observers if old and old.kind == f.kind else frozenset()) | {self.owner}
            self.entries[f.target] = Entry(f.target, f.kind, f.text or f.target, t, frozenset(obs))

    def claim(self, agent: str, target: Optional[str], t: int, text: str = "") -> None:
        if target is None:
            self.claims.pop(agent, None)
        else:
            self.claims[agent] = Entry(target, "claim", text or target, t, frozenset({agent}), claimant=agent)

    def merge(self, other: "Record") -> None:
        """Take in another agent's record: newer entries win, observers of the same report are pooled."""
        for k, e in other.entries.items():
            mine = self.entries.get(k)
            if mine is None:
                self.entries[k] = replace(e)                        # entries are never shared between records
            elif mine.kind != e.kind:
                # the newer report wins; at equal times finished work wins over a report that work is needed
                if e.t > mine.t or (e.t == mine.t and e.kind == "done"):
                    self.entries[k] = replace(e)
            elif e.t > mine.t:
                self.entries[k] = replace(e, observers=frozenset(mine.observers | e.observers))
            elif not e.observers <= mine.observers:
                self.entries[k] = replace(mine, observers=mine.observers | e.observers)
        for a, c in other.claims.items():
            if a == self.owner:
                continue
            mine = self.claims.get(a)
            if mine is None or c.t > mine.t:
                self.claims[a] = replace(c)

    def forget(self, now: int, horizon: int, kinds=("found", "note", "claim")) -> None:
        """Let other agents' reports of the given kinds fade once they are older than ``horizon`` time steps."""
        if horizon <= 0:
            return
        self.entries = {k: e for k, e in self.entries.items()
                        if e.kind not in kinds or self.owner in e.observers or e.age(now) <= horizon}
        if "claim" in kinds:
            self.claims = {a: c for a, c in self.claims.items() if a == self.owner or c.age(now) <= horizon}

    # ---- reading ----------------------------------------------------------------------------------------------
    def is_done(self, target: Optional[str]) -> bool:
        e = self.entries.get(target) if target else None
        return e is not None and e.kind == "done"

    def claimants(self, target: Optional[str]) -> List[str]:
        if not target:
            return []
        return sorted(a for a, c in self.claims.items() if c.target == target and a != self.owner)

    def found(self) -> List[Entry]:
        return sorted((e for e in self.entries.values() if e.kind == "found"), key=lambda e: (-e.t, e.target))

    def done_targets(self) -> List[str]:
        return sorted(k for k, e in self.entries.items() if e.kind == "done")

    def lines(self, now: int, max_found: int = 12, max_claims: int = 12, first_hand_only: bool = False,
              quorum: int = 0) -> List[str]:
        """The record in words, newest first, for the agent's prompt."""
        out = []
        done = self.done_targets()
        if done:
            shown = ", ".join(done[:30]) + (f" and {len(done) - 30} more" if len(done) > 30 else "")
            out.append(f"Finished work ({len(done)}): {shown}.")
        found = [e for e in self.found()
                 if (not first_hand_only or self.owner in e.observers)
                 and (quorum <= 1 or self.owner in e.observers or len(e.observers) >= quorum)]
        for e in found[:max_found]:
            who = "you" if self.owner in e.observers else f"{len(e.observers)} agent(s)"
            out.append(f"- {e.text} (seen by {who}, newest report {e.age(now)} time step(s) ago)")
        if len(found) > max_found:
            out.append(f"- and {len(found) - max_found} older reports")
        claims = sorted(self.claims.values(), key=lambda c: (-c.t, c.claimant or ""))
        claims = [c for c in claims if c.claimant != self.owner][:max_claims]
        if claims:
            out.append("What others are doing: " + "; ".join(f"{c.claimant} on {c.text}" for c in claims) + ".")
        return out
