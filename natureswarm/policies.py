"""Model-free policies: run every design without a language model.

A policy reads the prompt an agent of a language model would read (``Decision.system`` and ``Decision.prompt``) and
returns the fields its reply would carry, so an episode runs through exactly the code path of a model episode with
no network call. Plug one in with::

    from natureswarm.natureenv.common import DecisionEngine
    from natureswarm.policies import offline_policy
    engine = DecisionEngine(None, "classic", policy=offline_policy, base_seed=0)

``offline_policy`` sends each prompt to the rule-based policy written for it:

=============================================  ==================================================================
Prompt                                         Policy
=============================================  ==================================================================
NatureEnv agents and coordinators              ``natureenv.classic.classic_policy`` (textbook rule of each design)
birds and flock leaders that meet a ridge      ``natureenv.hard.hard_policy`` (the rule above plus a rule for the passes)
RescueEnv drones of the eleven first designs   ``rescueenv.classic.classic_policy``
RescueEnv coordinator, single-base missions    ``rescueenv.classic.classic_policy`` (its coordinator rule)
response-threshold drones (corrected form)     ``rescueenv.code_threshold.code_threshold_policy``
NatureSwarm drones (every relay setting)       ``rescueenv.heuristic_drone.heuristic_policy``
coordinator with the planner tool              accepts the planner's proposal (reproduces the greedy planner)
anything else                                  ``random_orders_policy`` (a valid option drawn at random)
=============================================  ==================================================================

Prompts of the simulated-time layer differ from the turn-based ones in three phrases (the time step of each report
the coordinator reads, that of the base's last post and the note that no post has arrived yet). ``turn_based`` undoes
them before a rule reads the prompt, as ``rescueenv.realtime.classic_adapter`` does for the coordinator.

The last row matters: no rule-based coordinator was written for the district worlds (teams of 16 drones or more), and
the first designs' rule-based drones do not read the district worlds' place names. There the fallback gives every
agent a valid option drawn at random, as the dry runs of the studies did. Such episodes exercise the code but their
scores mean nothing; ``describe(d)`` tells which policy answers a prompt, and the experiment scripts print it.

None of these policies is a model of a language model. They exist for tests, examples and smoke runs.
"""
from __future__ import annotations

import dataclasses
import re

from .natureenv import hard as _nhard
from .rescueenv import centre_plus as _centre_plus
from .rescueenv import classic as _rclassic
from .rescueenv import code_threshold as _code_threshold
from .rescueenv import heuristic_drone as _heuristic

NATURESWARM_MARK = "Each drone carries its own record of the team's reports"
THRESHOLD2_MARK = "Victims you see yourself are a strong rescue stimulus"
RESCUE_COORDINATOR = "Options for every idle drone (the same numbers for all drones):"
_ORDER_LABELS = ("DRONE", "SCOUT", "AGENT", "GROUP", "CLUSTER")


_REALTIME = (
    (re.compile(r" \(report from tick -?\d+\)"), ""),
    (re.compile(r"Task stimuli posted by the base at tick -?\d+ \(0-10\):"), "Task stimuli posted by the base (0-10):"),
    (re.compile(r"No post of the base has reached you yet, so you see no task stimuli\."),
     "You are out of radio range of the base and see no task stimuli."),
)


def turn_based(d):
    """The decision with the simulated-time layer's phrases put back into their turn-based wording (a copy; the
    decision itself is not changed)."""
    p = d.prompt or ""
    if " (report from tick " not in p and "posted by the base at tick" not in p and "No post of the base" not in p:
        return d
    for rx, text in _REALTIME:
        p = rx.sub(text, p)
    return dataclasses.replace(d, prompt=p)


def random_policy(d, rng) -> dict:
    """A valid option and valid fields drawn at random."""
    out = {"decision": rng.randint(1, d.n_options), "parsed": True}
    for f in d.fields:
        if f != "DECISION":
            out[f.lower()] = float(rng.randint(0, 10))
    if d.want_message:
        out["message"] = "random agent"
    return out


def random_orders_policy(d, rng) -> dict:
    """``random_policy`` plus a valid order, drawn at random, for every agent a coordinator's prompt asks about."""
    out = random_policy(d, rng)
    for lab in _ORDER_LABELS:
        for i in re.findall(rf"^{lab} (\d+): <option number", d.prompt, flags=re.M):
            out[f"{lab.lower()}{i}"] = rng.randint(0 if lab in ("GROUP", "CLUSTER") else 1, d.n_options)
    if "RECOMMEND:" in d.prompt:
        out["recommend"] = rng.randint(0, d.n_options)
    if "FOCUS:" in d.prompt:
        out["focus"] = rng.randint(1, d.n_options)
    return out


def accept_proposal_policy(d, rng) -> dict:
    """The coordinator with the planner tool keeps every assignment the planner proposes."""
    prop = _centre_plus.parse_proposal(d.prompt)
    out = {"decision": 1, "parsed": True}
    out.update({f"drone{aid}": opt for aid, opt in prop.items()})
    return out


def _is_rescue(d) -> bool:
    s = d.system or ""
    return ("search-and-rescue drones" in s) or s.startswith("You are drone ")


def route(d) -> tuple:
    """(name, policy) of the rule-based policy written for this prompt, or ("random", random_orders_policy)."""
    s, p = d.system or "", d.prompt or ""
    if _is_rescue(d):
        if d.agent < 0:
            if _centre_plus.PROPOSAL_HEAD in p:
                return "accept-planner", accept_proposal_policy
            if RESCUE_COORDINATOR in p:
                return "classic-coordinator", _rclassic.classic_policy
            return "random", random_orders_policy
        if NATURESWARM_MARK in s:
            return "natureswarm-rule", _heuristic.heuristic_policy
        if THRESHOLD2_MARK in s:
            return "threshold-rule", _code_threshold.code_threshold_policy
        return "classic", _rclassic.classic_policy
    return "classic", _nhard.hard_policy


def describe(d) -> str:
    """The name of the policy that answers this prompt (before any fallback)."""
    return route(d)[0]


class OfflinePolicy:
    """Callable policy with a count of the prompts each rule answered. ``fallbacks`` counts the prompts that no
    rule-based policy could read and that were answered at random."""

    def __init__(self):
        self.used: dict = {}
        self.fallbacks = 0

    def __call__(self, d, rng) -> dict:
        name, pol = route(d)
        out = None
        if pol is not random_orders_policy:
            try:
                out = pol(turn_based(d), rng)
            except (IndexError, KeyError, ValueError):       # a prompt the rule cannot read
                out = None
            if out is not None and out.get("parsed") is False:
                out = None
        if out is None:
            name = "random"
            out = random_orders_policy(d, rng)
            self.fallbacks += 1
        out.setdefault("parsed", True)
        self.used[name] = self.used.get(name, 0) + 1
        return out


def offline_policy(d, rng) -> dict:
    """Stateless form of ``OfflinePolicy`` (no counts)."""
    return OfflinePolicy()(d, rng)
