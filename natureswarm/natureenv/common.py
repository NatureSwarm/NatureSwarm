"""[In the paper: shared pieces of the environments; hierarchy is the coordinator, board the shared board. Names: docs/name_mapping.md]

Shared pieces: geometry, compass text, organization flags, the LLM decision engine and its parser."""
from __future__ import annotations

import hashlib
import math
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Optional

COMPASS16 = ["north", "north-north-east", "north-east", "east-north-east", "east", "east-south-east", "south-east",
             "south-south-east", "south", "south-south-west", "south-west", "west-south-west", "west",
             "west-north-west", "north-west", "north-north-west"]
COMPASS8 = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]


def bearing(dx: float, dy: float) -> float:
    """Compass bearing in degrees (0 = north, 90 = east) of the vector (dx east, dy north)."""
    return (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0


def compass16(deg: float) -> str:
    return COMPASS16[int(((deg % 360) + 11.25) // 22.5) % 16]


def compass8(deg: float) -> str:
    return COMPASS8[int(((deg % 360) + 22.5) // 45) % 8]


def unit(deg: float) -> tuple:
    r = math.radians(deg)
    return math.sin(r), math.cos(r)


def dist(a: tuple, b: tuple) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def angle_diff(a: float, b: float) -> float:
    d = abs((a - b) % 360)
    return min(d, 360 - d)


def stable_seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


# ----------------------------------------------------------------------------- organizations
@dataclass(frozen=True)
class Org:
    """Which information channels a collective has. Knockouts switch off one mechanism of a design."""
    name: str
    kind: str                      # solitary | bee | ant | flock | hierarchy | broadcast | beeant | board
    assess: bool = True            # bee: recruits inspect the advertised option themselves
    graded: bool = True            # bee/ant: signal strength follows the signaller's assessment
    evaporation: float = 0.25      # ant: fraction of pheromone lost per decision epoch
    quorum: bool = True            # bee: commitment when enough agents are at one option
    neighbours: int = 3            # flock: number of nearest neighbours seen (topological)
    separation: bool = True        # flock: told to keep its own judgement when neighbours all agree
    attrition: float = 0.3         # bee: fraction by which a repeated dance weakens
    # design variants (the defaults leave every organization above unchanged)
    bandwidth: int = 0             # hierarchy: agents whose reports the coordinator reads per decision (0 = all)
    stop: float = 0.0              # bee: fraction by which each stop signal weakens an advertisement (0 = none)
    conditional: bool = False      # flock: neighbours' own reports shown; follow only a better report
    # iterated designs for the targeted missions (the defaults leave every organization above unchanged)
    reliability: bool = False      # bee, nest-site selection: advertisements carry their sender's record (how often
                                   # followers confirmed its earlier advertisements) and are watched in proportion
                                   # to strength x record
    noentry: float = 0.0           # ant: fraction by which each no-entry signal weakens the marks toward an option
    commit: bool = False           # flock, nest-site selection: quorum commitment as in the bee design
    # reviewer-driven controls
    perbird: bool = False          # hierarchy, migration: the leader gives every bird its own heading
    out_per_agent: int = 0         # hierarchy: coordinator output budget of 400 + this many tokens per agent when that
                                   # exceeds the standard 600 (0 = the standard budget)
    # reviewer-driven split of the conditional flock (exploratory; the defaults leave every organization above unchanged)
    reports: bool = False          # flock: neighbours' own reports shown as in flock-conditional, standard instruction
    onlybetter: bool = False       # flock: the follow-only-a-better-choice instruction, standard flock channel

    @property
    def bee_channel(self) -> bool:
        """Advertisements at the nest (the bee design and the combined bee-ant design)."""
        return self.kind in ("bee", "beeant")

    @property
    def ant_channel(self) -> bool:
        """Evaporating marks in the environment (the ant design and the combined bee-ant design)."""
        return self.kind in ("ant", "beeant")

    @property
    def shows_reports(self) -> bool:
        """Flock: neighbours' own reports are shown (flock-conditional, flock-quorum and flock-reports)."""
        return self.kind == "flock" and (self.conditional or self.reports)


ORGS = {
    "solitary": Org("solitary", "solitary"),
    "bee": Org("bee", "bee"),
    "ant": Org("ant", "ant"),
    "flock": Org("flock", "flock"),
    "hierarchy": Org("hierarchy", "hierarchy"),
    "broadcast": Org("broadcast", "broadcast"),
    # mechanism knockouts
    "bee-noassess": Org("bee-noassess", "bee", assess=False),
    "bee-flat": Org("bee-flat", "bee", graded=False),
    "bee-noquorum": Org("bee-noquorum", "bee", quorum=False),
    "ant-noevap": Org("ant-noevap", "ant", evaporation=0.0),
    "ant-flat": Org("ant-flat", "ant", graded=False),
    "flock-global": Org("flock-global", "flock", neighbours=10_000),
    "flock-nosep": Org("flock-nosep", "flock", separation=False),
    # design variants that test the explanations of the main results
    "hierarchy-limited": Org("hierarchy-limited", "hierarchy", bandwidth=3),
    "bee-stop": Org("bee-stop", "bee", stop=0.5),
    "bee-ant": Org("bee-ant", "beeant"),
    "flock-conditional": Org("flock-conditional", "flock", conditional=True),
    # iterated designs (targeted missions; prereg in registrations/prereg_natureenv_targeted.md)
    "bee-rel": Org("bee-rel", "bee", reliability=True),
    "ant-noentry": Org("ant-noentry", "ant", noentry=0.5),
    "flock-quorum": Org("flock-quorum", "flock", conditional=True, commit=True),
    "bee-ant-fast": Org("bee-ant-fast", "beeant", evaporation=0.5),
    # reviewer-driven controls: pooling without central decisions, and a coordinator that can lose isolated birds
    "board": Org("board", "board"),
    "hierarchy-perbird": Org("hierarchy-perbird", "hierarchy", perbird=True),
    # exploratory control for large colonies: the coordinator's reply budget grows with the colony
    "hierarchy-wide": Org("hierarchy-wide", "hierarchy", out_per_agent=20),
    # reviewer-driven split of flock-conditional (exploratory, round 2): its information without its instruction, and
    # its instruction without its information
    "flock-reports": Org("flock-reports", "flock", reports=True),
    "flock-onlybetter": Org("flock-onlybetter", "flock", onlybetter=True),
}
MAIN_ORGS = ["solitary", "bee", "ant", "flock", "hierarchy", "broadcast"]
KNOCKOUTS = ["bee-noassess", "bee-flat", "bee-noquorum", "ant-noevap", "ant-flat", "flock-global", "flock-nosep"]
VARIANTS = ["hierarchy-limited", "bee-stop", "bee-ant", "flock-conditional"]
VARIANT_PARENTS = {"hierarchy-limited": ["hierarchy"], "bee-stop": ["bee"], "bee-ant": ["bee", "ant"],
                   "flock-conditional": ["flock"]}
ITERATED = ["bee-rel", "ant-noentry", "flock-quorum", "bee-ant-fast"]
REVIEW = ["board", "hierarchy-perbird"]
EXPLORATORY = ["hierarchy-wide"]
SPLIT = ["flock-reports", "flock-onlybetter"]
SPLIT_PARENTS = {"flock-reports": ["flock", "flock-conditional"], "flock-onlybetter": ["flock", "flock-conditional"]}


def coord_budget(org: Org, n_agents: int) -> int:
    """Output tokens a coordinator call may use: 600, or more for hierarchy-wide in large colonies."""
    return max(600, 400 + org.out_per_agent * n_agents) if org.out_per_agent else 600
ITERATED_PARENTS = {"bee-rel": ["bee"], "ant-noentry": ["ant"], "flock-quorum": ["flock-conditional"],
                    "bee-ant-fast": ["bee-ant"]}

ORG_GUIDE = {
    "solitary": "You work alone: no other agent shares information with you.",
    "bee": ("Returning agents advertise options at the nest. An advertisement's strength reflects how strongly "
            "its sender recommends it, and advertisements fade as they are repeated."),
    "ant": ("Agents leave marks in the environment on the options they used. Marks are reinforced by every "
            "agent that adds to them and fade over time; you cannot see who left them."),
    "flock": ("You can see only what your nearest neighbours are doing. Move with them when their choice seems "
              "sound, stay close enough not to be isolated, and keep your own judgement rather than copying."),
    "hierarchy": "A coordinator collects every agent's reports and assigns work. Follow its orders.",
    "broadcast": "Every agent can post a short message that all other agents read.",
    "board": ("Every agent's reports are posted on a shared board that every agent reads. There is no coordinator: "
              "each agent decides for itself."),
}


ORG_GUIDE["beeant"] = ORG_GUIDE["bee"] + " " + ORG_GUIDE["ant"]     # both channels, each described as alone
_NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def org_guide(org: Org) -> str:
    """The instruction an agent receives about its organization. The flock without separation loses the
    instruction to keep its own judgement; the design variants extend or replace their parent's text."""
    if org.kind == "flock" and not org.separation:
        return ("You can see only what your nearest neighbours are doing. Move with them and stay close enough "
                "not to be isolated.")
    if org.kind == "flock" and org.conditional and org.commit:
        return (org_guide(Org("_", "flock", conditional=True)) + " When enough agents gather at one option at the same "
                "time, the group commits to it.")
    if org.kind == "flock" and org.conditional:
        return ("You can see only what your nearest neighbours are doing and how good each of them reports its own "
                "choice to be. Follow a neighbour only when it reports something better than your own option, and "
                "otherwise keep to your own option. Stay close enough not to be isolated.")
    if org.kind == "flock" and org.reports:
        # the conditional flock's description of what is shown, with the standard flock instruction
        return ("You can see only what your nearest neighbours are doing and how good each of them reports its own "
                "choice to be. Move with them when their choice seems sound, stay close enough not to be isolated, "
                "and keep your own judgement rather than copying.")
    if org.kind == "flock" and org.onlybetter:
        # the standard flock's description of what is shown, with the conditional flock's instruction
        return ("You can see only what your nearest neighbours are doing. Follow a neighbour only when its choice "
                "seems better than your own option, and otherwise keep to your own option. Stay close enough not to "
                "be isolated.")
    if org.kind == "hierarchy" and org.bandwidth:
        k = _NUMBER_WORDS.get(org.bandwidth, str(org.bandwidth))
        return (f"A coordinator assigns work but can read the reports of only {k} agents per decision, picked at "
                "random each time. Follow its orders.")
    if org.kind == "bee" and org.stop > 0:
        return (ORG_GUIDE["bee"] + " An agent that inspects an advertised option and finds it poor, unusable or worse "
                "than its own best option can give stop signals, which weaken the advertisements for that option.")
    if org.kind == "bee" and org.reliability:
        return (ORG_GUIDE["bee"] + " Each advertisement also shows its sender's record: how often the agents that "
                "followed the sender's earlier advertisements confirmed them on their own inspection. Advertisements "
                "from senders with a poor record are watched less often.")
    if org.kind == "ant" and org.noentry > 0:
        return (ORG_GUIDE["ant"] + " An agent that finds a marked option poor, exhausted or unusable can leave a "
                "no-entry mark there, which weakens the marks toward that option.")
    return ORG_GUIDE[org.kind]


# ----------------------------------------------------------------------------- decisions
@dataclass
class Decision:
    """One LLM call made by one agent at one tick."""
    agent: int
    tick: int
    system: str
    prompt: str
    n_options: int
    fields: tuple = ("DECISION",)          # numeric fields to parse, e.g. ("RATING", "SIGNAL", "DECISION")
    want_message: bool = False             # parse a MESSAGE: line
    default: Optional[int] = None          # option used when parsing fails (None = random)
    out: dict = field(default_factory=dict)
    raw: str = ""                          # the full reply (coordinators parse their orders from it)


_NUM = r"[-+]?\d+(?:\.\d+)?"


def parse_decision(text: str, d: Decision, rng: random.Random) -> dict:
    """Read 'FIELD: number' lines (last occurrence wins); fall back to the last integer for DECISION."""
    out, ok = {}, True
    t = text.replace("**", "")
    for f in d.fields:
        ms = re.findall(rf"{f}\s*[:=]\s*(?:option\s*)?\(?({_NUM})", t, flags=re.I)
        if ms:
            out[f.lower()] = float(ms[-1])
        elif f == "DECISION":
            # unlabelled reply: the last in-range number of the final 200 characters, after removing the values of
            # the other labelled fields (a SIGNAL or RATING value is never read as the decision)
            labels = "|".join(["RATING", "SIGNAL"] + [x for x in d.fields if x not in ("DECISION", "RATING", "SIGNAL")])
            tail = re.sub(rf"({labels})\s*[:=]\s*{_NUM}", " ", t, flags=re.I)
            tail = re.sub(r"MESSAGE\s*[:=][^\n]*", " ", tail, flags=re.I)[-200:]
            nums = [int(x) for x in re.findall(r"\b(\d{1,2})\b", tail)]
            nums = [x for x in nums if 1 <= x <= d.n_options]
            out["decision"] = float(nums[-1]) if nums else None
            out["fallback"] = bool(nums)
            ok = bool(nums)
        else:
            out[f.lower()] = None
    if "DECISION" in d.fields:
        dec = out.get("decision")
        if dec is None or not (1 <= int(dec) <= d.n_options):
            ok = False
            out["decision"] = d.default if d.default is not None else rng.randint(1, d.n_options)
        out["decision"] = int(out["decision"])
    else:
        ok = all(out.get(f.lower()) is not None for f in d.fields)
        out["decision"] = d.default if d.default is not None else 1
    for f in ("rating", "signal", "mark", "confidence"):
        if f in out and out[f] is not None:
            out[f] = max(0.0, min(10.0, out[f]))
    if d.want_message:
        m = re.findall(r"MESSAGE\s*[:=]\s*(.+)", t, flags=re.I)
        out["message"] = m[-1].strip()[:200] if m else ""
    out["parsed"] = ok
    return out


def parse_orders(text: str, label: str, ids: list) -> dict:
    """Coordinator orders 'LABEL id: n' (also '**LABEL id:** n', 'LABEL id - option n'); the last one per id wins.
    Returns {id: n} for the ids that received an order."""
    t = re.sub(r"[*_`]", "", text)
    out = {}
    for i in ids:
        m = re.findall(rf"{label}\s*#?\s*{i}\b\s*[:=\-\u2013\u2014]\s*(?:option\s*)?#?\(?(\d+)", t, flags=re.I)
        if m:
            out[i] = int(m[-1])
    return out


class DecisionEngine:
    """Runs a batch of decisions concurrently through an LLM client (or a policy function for tests and
    rule-based baselines) and records calls, tokens and cost."""

    def __init__(self, client, model: str, temperature: float = 0.7, max_output_tokens: int = 350,
                 workers: int = 16, policy: Optional[Callable] = None, thinking=None, base_seed: int = 0):
        self.client, self.model, self.temperature = client, model, temperature
        self.max_output_tokens, self.workers, self.policy = max_output_tokens, workers, policy
        self.thinking, self.base_seed = thinking, base_seed
        self.calls = 0
        self.parse_failures = 0
        self.fallback_parses = 0       # decisions read from an unlabelled number
        self.order_failures = 0        # coordinator orders that could not be read (the agent then stays or rests)
        self.prompt_tokens = self.output_tokens = 0
        self.cost = 0.0
        self.log: list = []
        self._lock = threading.Lock()

    def run(self, decisions: list) -> list:
        if not decisions:
            return []

        def one(d: Decision):
            rng = random.Random(stable_seed(self.base_seed, d.agent, d.tick, "parse"))
            if self.policy is not None:
                out = self.policy(d, rng)
                out.setdefault("parsed", True)
                d.out = out
                return d, None
            seed = stable_seed(self.base_seed, d.agent, d.tick) % (2 ** 31)
            model = self.model_for(d.agent)
            r = self.client.generate(model, d.prompt, d.system, temperature=self.temperature, seed=seed,
                                     max_output_tokens=self.max_output_tokens,
                                     thinking=("low" if "gpt-oss" in model else self.thinking), tag="agent")
            d.out = parse_decision(r.text, d, rng)
            d.raw = r.text
            return d, r

        with ThreadPoolExecutor(max_workers=min(self.workers, len(decisions))) as ex:
            results = list(ex.map(one, decisions))
        with self._lock:
            for d, r in results:
                self.calls += 1
                if not d.out.get("parsed", True):
                    self.parse_failures += 1
                if d.out.get("fallback"):
                    self.fallback_parses += 1
                if r is not None:
                    self.prompt_tokens += r.prompt_tokens
                    self.output_tokens += r.output_tokens + r.thought_tokens
                    self.cost += r.cost_usd
                    self.log.append({"agent": d.agent, "tick": d.tick, "out": {k: v for k, v in d.out.items()},
                                     "text": r.text[-600:]})
        return [d for d, _ in results]

    def model_for(self, agent: int) -> str:
        """'mix:a,b,c' gives agents models in turn (agent id modulo the list); coordinators use the first model."""
        if not self.model.startswith("mix:"):
            return self.model
        models = self.model[4:].split(",")
        return models[0] if agent < 0 else models[(agent % 1000) % len(models)]

    def stats(self) -> dict:
        return {"calls": self.calls, "parse_failures": self.parse_failures, "fallback_parses": self.fallback_parses,
                "order_failures": self.order_failures, "prompt_tokens": self.prompt_tokens,
                "output_tokens": self.output_tokens, "cost_usd": round(self.cost, 6)}


FORMAT_RULES = ("Think briefly (at most four short sentences). Then end your reply with the requested lines, each "
                "on its own line, exactly in the form shown, with a single number after each label.")
