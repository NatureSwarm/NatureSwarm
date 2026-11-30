"""An organization as data: save the configuration that a search chose, load it in another project.

    cfg = SwarmConfig.natureswarm(sharing="neighbour", fade=10, claims="mark", quorum=2)
    cfg.save("my_task.natureswarm.json")
    org = SwarmConfig.load("my_task.natureswarm.json").build(model="gemini-2.5-flash-lite")

A configuration is also a genome: ``adapt.search`` mutates its genes and keeps those that score best on development
worlds. The genes are the choices the paper fixed for each task before testing.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Optional

from . import mechanisms as M
from .organizations import CentralCoordinator, MessageBoard, NatureSwarm, Organization, Solitary, Switch

GENES = {
    "kind": ["natureswarm", "central", "board", "solitary"],
    "sharing": ["none", "neighbour", "network"],     # whom an agent's record reaches
    "fade": [0, 5, 10, 20],                          # time steps after which others' reports fade (0: never)
    "stigmergy": ["off", "hide", "mark"],            # finished work: left in the options, hidden or marked
    "claims": ["off", "mark", "avoid"],              # what others are on: not shown, marked or avoided
    "quorum": [0, 1, 2, 3],                          # first-hand reports: off, or observers needed
    "threshold": ["off", "0.3", "0.5", "0.7"],       # response thresholds: off, or the budget
    "switch": ["off", "on"],                         # follow a coordinator while it serves promptly
}


@dataclass(frozen=True)
class SwarmConfig:
    kind: str = "natureswarm"
    sharing: str = "neighbour"
    fade: int = 10
    stigmergy: str = "hide"
    claims: str = "mark"
    quorum: int = 2
    threshold: str = "off"
    switch: str = "off"
    extra: dict = field(default_factory=dict, compare=False, hash=False)  # options passed to the organization

    # ---- named starting points --------------------------------------------------------------------------------
    @classmethod
    def natureswarm(cls, **genes) -> "SwarmConfig":
        """NatureSwarm's default setting in the paper's drone rescue: a record passed only to neighbours, finished
        areas off the options, others' reports fading after 10 time steps, claims and first-hand counts shown."""
        return cls(**genes)

    @classmethod
    def central(cls) -> "SwarmConfig":
        return cls(kind="central", sharing="none", stigmergy="off", claims="off", quorum=0)

    @classmethod
    def board(cls) -> "SwarmConfig":
        return cls(kind="board", sharing="none", stigmergy="off", claims="off", quorum=0)

    @classmethod
    def solitary(cls) -> "SwarmConfig":
        return cls(kind="solitary", sharing="none", stigmergy="off", claims="off", quorum=0)

    # ---- as data ----------------------------------------------------------------------------------------------
    def genes(self) -> dict:
        d = asdict(self)
        d.pop("extra")
        return d

    def key(self) -> str:
        """A canonical name built from the mechanisms the configuration switches on, so that configurations that
        differ only in genes with no effect share a key."""
        if self.kind != "natureswarm":
            return self.kind
        ms = [json.dumps(m.to_dict(), sort_keys=True) for m in self.mechanisms()]
        return "natureswarm[" + ";".join(ms) + (";switch" if self.switch == "on" else "") + "]"

    def label(self) -> str:
        if self.kind != "natureswarm":
            return {"central": "central coordinator", "board": "message board", "solitary": "solitary agents"}[self.kind]
        bits = []
        if self.sharing != "none":
            bits.append(f"{self.sharing} sharing")
        if self.stigmergy != "off":
            bits.append("stigmergy" + (f" (fade {self.fade})" if self.fade else ""))
        elif self.fade and (self.sharing != "none" or self.claims != "off"):
            bits.append(f"fading reports ({self.fade})")
        if self.claims != "off":
            bits.append(f"claims ({self.claims})")
        if self.quorum:
            bits.append(f"first-hand reports (quorum {self.quorum})")
        if self.threshold != "off":
            bits.append(f"response thresholds (budget {self.threshold})")
        if self.switch == "on":
            bits.append("coordinator switch")
        return "NatureSwarm: " + (", ".join(bits) or "no mechanism")

    def to_json(self) -> str:
        return json.dumps({"natureswarm_config": 1, **asdict(self)}, indent=2)

    def save(self, path) -> None:
        Path(path).write_text(self.to_json() + "\n")

    @classmethod
    def from_dict(cls, d: dict) -> "SwarmConfig":
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**d)

    @classmethod
    def load(cls, path) -> "SwarmConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def with_genes(self, **genes) -> "SwarmConfig":
        return replace(self, **genes)

    # ---- building ---------------------------------------------------------------------------------------------
    def mechanisms(self) -> list:
        ms = []
        if self.sharing == "neighbour":
            ms.append(M.NeighbourSharing())
        elif self.sharing == "network":
            ms.append(M.NetworkSharing())
        if self.stigmergy != "off":
            ms.append(M.Stigmergy(fade=self.fade, hide_done=self.stigmergy == "hide"))
        elif self.fade and (self.sharing != "none" or self.claims != "off"):
            ms.append(M.Fading(after=self.fade))
        if self.claims != "off":
            ms.append(M.ClaimMarks(avoid=self.claims == "avoid"))
        if self.quorum:
            ms.append(M.FirstHandReports(quorum=int(self.quorum)))
        if self.threshold != "off":
            ms.append(M.ResponseThreshold(budget=float(self.threshold)))
        return ms

    def build(self, model=None, coordinator_model=None, **kw) -> Organization:
        """The organization, run by ``model`` (a name, a ``Model``, a function or None for model-free agents)."""
        kw = {**self.extra, **kw}
        if self.kind == "central":
            return CentralCoordinator(model, **kw)
        if self.kind == "board":
            return MessageBoard(model, **kw)
        if self.kind == "solitary":
            return Solitary(model, **kw)
        coord: Optional[CentralCoordinator] = None
        if self.switch == "on":
            coord = CentralCoordinator(coordinator_model if coordinator_model is not None else model)
        return NatureSwarm(self.mechanisms(), model, coordinator=coord, switch=Switch() if coord else None, **kw)
