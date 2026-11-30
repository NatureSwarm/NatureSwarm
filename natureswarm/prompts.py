"""``natureswarm prompts``: the exact text an agent receives, printed from the code that builds it.

Every prompt of the package is built in code, by the test bed or the organization that runs the agent; there are no
prompt files (docs/prompts.md lists where each test bed and family of designs builds its prompts). This module plays
an episode through the same builders as ``natureswarm run`` and ``natureswarm compare``, lets the policy without a
model decide up to the chosen time step, and then keeps the prompts of the first decisions taken at that time step
instead of sending them to a model. No model is called and no key is needed.

    natureswarm prompts --list
    natureswarm prompts --env rescue --design coordinator --drones 8 --seed 0
    natureswarm prompts --env nature --design bee --mission nest-k7-static --tick 4
    natureswarm prompts --env core-grid --design bee --tick 3

In Python, ``capture(env, design, ...)`` returns the prompts as data.
"""
from __future__ import annotations

import re
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

PACKAGE = Path(__file__).resolve().parent
ENVS = ["rescue", "nature", "pandemic", "text", "core-grid", "core-tickets"]
ALIASES = {"natureenv": "nature", "rescueenv": "rescue", "pandemicenv": "pandemic", "textenv": "text"}
DEFAULT_DESIGN = {"rescue": "natureswarm", "nature": "natureswarm", "pandemic": "natureswarm",
                  "text": "neighbour-exchange", "core-grid": "natureswarm", "core-tickets": "natureswarm"}
PANDEMIC_NAMES = {"natureswarm": "swarm4", "board": "board-all"}     # as in natureswarm run pandemic
CORE_ORGS = ("natureswarm", "central", "board", "solitary")
NO_PROMPTS = ("greedy-planner", "district-planner")                 # programs without a model: no prompt at all
# where a prompt is passed on rather than built: skipped when naming the code that built it
_RUNNERS = {"DecisionEngine.run", "TimedEngine.run", "Calls.run", "Calls.run.<locals>.one", "Caller.run",
            "Caller.run.<locals>.one"}
_NOT_BUILDERS = {"prompts.py", "engine.py", "llm.py", "policies.py"}


@dataclass
class Prompt:
    """One prompt: who receives it and the two texts a model would read."""
    role: str               # "agent" or "coordinator"
    who: str                # "drone 0", "agent 3", "county C4", "investigator 2", "a0", "the coordinator"
    tick: int               # the time step (rounds in the text task, days in PandemicEnv)
    system: str
    user: str


@dataclass
class Capture:
    """The prompts of the first decisions taken at or after the requested time step of one episode."""
    title: str              # the test bed, the world or mission, the design and the seed
    where: str              # the code that built the prompts
    prompts: List[Prompt] = field(default_factory=list)
    note: str = ""
    parts: str = ""         # the methods of the mission class that write pieces of the text

    def first(self) -> List[Prompt]:
        """The first prompt of each role (an agent's, a coordinator's)."""
        out, seen = [], set()
        for p in self.prompts:
            if p.role not in seen:
                seen.add(p.role)
                out.append(p)
        return out


class _Done(Exception):
    """Raised to end an episode once the prompts of the chosen time step are kept."""


def _rel(path) -> str:
    try:
        return Path(path).resolve().relative_to(PACKAGE.parent).as_posix()
    except ValueError:
        return str(path)


def _where(frame) -> str:
    """The innermost function of the package that built a prompt, and the function that called it, from a stack."""
    found = []
    while frame is not None and len(found) < 2:
        f = Path(frame.f_code.co_filename).resolve()
        name = getattr(frame.f_code, "co_qualname", frame.f_code.co_name)
        if PACKAGE in f.parents and f.name not in _NOT_BUILDERS and name not in _RUNNERS:
            found.append((_rel(f), name))
        frame = frame.f_back
    if not found:
        return ""
    (f1, n1), rest = found[0], found[1:]
    if not rest:
        return f"{f1}: {n1}"
    f2, n2 = rest[0]
    return f"{f1}: {n1} (called from {n2 if f2 == f1 else f'{f2}: {n2}'})"


def _main_stack():
    """The current frame of the main thread (model calls run in worker threads; the prompts are built in the main
    one)."""
    return sys._current_frames().get(threading.main_thread().ident)


#: methods of the paper's mission classes that write pieces of an agent's or a coordinator's prompt
PIECES = {"agent": ("system", "options", "_options", "_channel_text"), "coordinator": ("coord_system", "group_system")}


def _pieces(mission, kept: List[Prompt]) -> str:
    """Where the mission class of an episode defines the methods that write pieces of the prompts kept."""
    names = [x for role in ("agent", "coordinator") if any(p.role == role for p in kept) for x in PIECES[role]]
    return "; ".join(_defined(type(mission), x) for x in names if callable(getattr(type(mission), x, None)))


def _defined(cls, method: str) -> str:
    """'natureswarm/core/organizations.py: NatureSwarm.prompt' for the class of ``cls``'s MRO that defines ``method``."""
    owner = next((c for c in cls.__mro__ if method in c.__dict__), cls)
    return f"{_rel(sys.modules[owner.__module__].__file__)}: {owner.__qualname__}.{method}"


# ----------------------------------------------------------------------------- the paper's test beds
def _engine_episode(env: str, seed: int, tick: int, make: Callable, who: Callable) -> tuple:
    """Play the episode that ``make(engine)`` builds with the model-free policy and keep the decisions of the first
    time step at or after ``tick`` at which an agent decides. Returns (mission, prompts, where)."""
    from .engine import CLASSIC, make_engine
    engine = make_engine(CLASSIC, seed, env)
    kept: List[Prompt] = []
    where: List[str] = []
    play = engine.run

    def run(decisions):
        live = [d for d in decisions if d.prompt]
        if live and live[0].tick >= tick:
            if kept and live[0].tick != kept[0].tick:
                raise _Done
            kept.extend(Prompt("coordinator" if d.agent < 0 else "agent", who(d.agent), d.tick, d.system, d.prompt)
                        for d in live)
            where.append(_where(sys._getframe(1)))
        return play(decisions)

    engine.run = run                                # this engine only; the episode itself is not changed
    mission = make(engine)
    try:
        mission.run()
    except _Done:
        pass
    return mission, kept, "; ".join(dict.fromkeys(w for w in where if w))


def _rescue(design: str, seed: int, n: int, mission: str, world: str, tick: int) -> Capture:
    from . import designs as D
    if not mission and not world:
        mission = "rescue-clustered"
    if mission and mission not in D.RESCUE_MISSIONS:
        raise ValueError(f"unknown RescueEnv mission '{mission}'; natureswarm missions lists them")
    code = D._code(design, "mission" if mission else "districts")

    def who(a):
        return f"drone {a}" if a >= 0 else ("the coordinator" if a == -1 else f"group coordinator {-a - 2}")
    m, kept, where = _engine_episode("rescueenv", seed, tick, lambda e: D.make_rescue(
        design, e, seed, mission=mission, world=world, n_drones=n), who)
    place = mission if mission else f"{world} world"
    return Capture(f"RescueEnv | {place}, {m.cfg.n_drones} drones | {D.label(design)} (code name {code}) | seed {seed}",
                   where, kept, parts=_pieces(m, kept))


def _nature(design: str, seed: int, n: int, mission: str, tick: int) -> Capture:
    from . import designs as D
    from .api import COMPETE_SEED_OFFSET
    from .engine import CLASSIC, make_engine
    mission = mission or "nest-k7-static"
    if mission not in D.NATUREENV_MISSIONS and mission not in D._nmissions.HARD:
        raise ValueError(f"unknown NatureEnv mission '{mission}'; natureswarm missions lists them")
    code = D._code(design, "natureenv")
    rival = (make_engine(CLASSIC, seed + COMPETE_SEED_OFFSET, "natureenv")
             if D.natureenv_family(mission) == "compete" else None)

    def who(a):
        return f"agent {a % 1000}" if a >= 0 else "the coordinator"
    m, kept, where = _engine_episode("natureenv", seed, tick, lambda e: D.make_natureenv(
        mission, design, e, seed, n_agents=n, opp_engine=rival), who)
    size = getattr(getattr(m, "cfg", None), "n_agents", None) or n
    return Capture(f"NatureEnv | {mission}" + (f", {size} agents" if size else "") +
                   f" | {D.label(design)} (code name {code}) | seed {seed}", where, kept, parts=_pieces(m, kept))


class _Recorder:
    """A stand-in client for PandemicEnv: it keeps each prompt and replies with nothing, which keeps every team where
    it is and every alert as it is (what a design decides without its model, such as alerts by case load, still
    acts)."""

    def __init__(self, tick: int):
        self.tick, self.kept, self.where = tick, [], ""
        self._lock = threading.Lock()

    def generate(self, model, user, system=None, **kw):
        from .llm import LLMResponse
        m = re.match(r"Day (\d+) of", user or "")
        day = int(m.group(1)) if m else 0
        with self._lock:
            if day >= self.tick:
                if self.kept and day != self.kept[0].tick:
                    raise _Done
                c = re.search(r"officer of county (C\d+)", system or "")
                self.kept.append(Prompt("agent" if c else "coordinator", f"county {c.group(1)}" if c else
                                        "the state health department", day, system or "", user))
                self.where = self.where or _where(_main_stack())
        return LLMResponse(text="", model=model)


def _pandemic(design: str, seed: int, n: int, tick: int) -> Capture:
    from .pandemicenv import run as P
    code = PANDEMIC_NAMES.get(design, design)
    if code in P.RULES:
        raise ValueError(f"the design '{code}' is a program without a model, so it has no prompts; designs run by a "
                         f"model: {', '.join(sorted(set(P.MODEL_DESIGNS) | set(PANDEMIC_NAMES)))}")
    if code not in P.MODEL_DESIGNS:
        raise ValueError(f"unknown PandemicEnv design '{design}'; designs run by a model: "
                         f"{', '.join(sorted(set(P.MODEL_DESIGNS) | set(PANDEMIC_NAMES)))}")
    client = _Recorder(tick)
    seed = seed or P.P6_SEEDS[0]
    try:
        P.episode(n or 16, code, model="prompt-recorder", seed=seed, client=client)
    except _Done:
        pass
    def county(p):                                  # calls run in parallel: show them in the counties' order
        c = re.search(r"C(\d+)$", p.who)
        return p.role != "coordinator", int(c.group(1)) if c else 0
    order = sorted(client.kept, key=county)
    return Capture(f"PandemicEnv | dallas, {n or 16} counties | design {code} | seed {seed}", client.where, order,
                   "Days before the one shown were played by a stand-in model that leaves every team and alert as "
                   "it is.")


def _text(design: str, n: int, instance: int, tick: int) -> Capture:
    from . import designs as D
    from .engine import CLASSIC
    from .textenv import team as T
    code = D.text_code(design)
    caller = T.Caller(None, CLASSIC, policy=T.oracle_policy(0))
    kept: List[Prompt] = []
    play = caller.run

    def run(team, calls):
        live = [c for c in calls if c["round"] >= tick]
        if live:
            if kept and live[0]["round"] != kept[0].tick:
                raise _Done
            kept.extend(Prompt("coordinator" if c["agent"] < 0 else "agent",
                               "the coordinator" if c["agent"] < 0 else f"investigator {c['agent'] + 1}", c["round"],
                               c["system"], c["user"]) for c in live)
        return play(team, calls)

    caller.run = run
    try:
        D.run_text(design, n or 8, instance, 0, CLASSIC, caller)
    except _Done:
        pass
    where = f"{_rel(T.__file__)}: build_call (called from run_episode)"
    return Capture(f"text task | {n or 8} agents, instance {instance}, team 0 | {D.label(design)} (code name {code})",
                   where, kept, "In the text task a time step is a round of reading (the evidence-threshold agents "
                                "read up to three rounds).")


# ----------------------------------------------------------------------------- the general layer
def core_config(design: str):
    """A configuration of the general layer by name: an organization, one of the paper's single-mechanism designs,
    or a saved configuration (JSON file)."""
    from .core.config import PAPER_DESIGNS, SwarmConfig
    if design in CORE_ORGS:
        return getattr(SwarmConfig, design)()
    if design in PAPER_DESIGNS:
        return SwarmConfig.paper_design(design)
    if Path(design).is_file():
        return SwarmConfig.load(design)
    raise ValueError(f"unknown design '{design}' for the general layer; give one of {', '.join(CORE_ORGS)}, one of "
                     f"the paper's single-mechanism designs ({', '.join(PAPER_DESIGNS)}) or a saved configuration")


def _core(env: str, design: str, seed: int, n: int, tick: int) -> Capture:
    from .core import toy
    from .core.models import FunctionModel
    cfg = core_config(design)
    task = toy.GridRescue(seed, n_agents=n or 8) if env == "core-grid" else toy.TicketTriage(seed, n_agents=n or 12)
    org = cfg.build(None)
    org.reset(task, seed)
    for t in range(min(tick, task.horizon - 1)):        # the model-free agents play the time steps before
        task.t = t
        org.learn(task, task.step(org.decide(task, t)), t)
    t = min(tick, task.horizon - 1)
    kept: List[Prompt] = []

    def recorder(role):
        def answer(system, user):
            who = re.search(r"You are agent (\S+)\.", system)
            kept.append(Prompt(role, who.group(1) if who else "the coordinator", t, system, user))
            return "{}"
        return FunctionModel(answer, name="prompt-recorder")

    org.model, org.workers = recorder("agent"), 1     # one agent after the other, in the agents' order
    coordinator = getattr(org, "coordinator", None)
    if coordinator is not None:
        coordinator.model = recorder("coordinator")
    if org.label == "central coordinator":
        org.model = recorder("coordinator")
    task.t = t
    org.decide(task, t)
    builders = [_defined(type(org), "prompt")] + ([_defined(type(coordinator), "prompt")] if coordinator else [])
    builders.append(f"{_rel(toy.__file__)}: {type(task).__name__} (describe, observe, options)")
    return Capture(f"general layer | {type(task).__name__}, {len(task.agents())} agents | {cfg.label()} | seed {seed}",
                   "; ".join(builders), kept)


# ----------------------------------------------------------------------------- entry points
def capture(env: str, design: str = "", seed: int = 0, n: int = 0, mission: str = "", world: str = "",
            tick: int = 0, instance: int = 0) -> Capture:
    """The prompts of the first decisions at or after time step ``tick`` of one episode of ``design`` in ``env``
    (``ENVS``); ``n`` is the number of agents (drones, scouts, counties, investigators; 0: the test bed's default)."""
    env = ALIASES.get(env, env)
    if env not in ENVS:
        raise ValueError(f"unknown test bed '{env}'; one of {', '.join(ENVS)}")
    design = design or DEFAULT_DESIGN[env]
    if env == "rescue":
        c = _rescue(design, seed, n, mission, world, tick)
    elif env == "nature":
        c = _nature(design, seed, n, mission, tick)
    elif env == "pandemic":
        c = _pandemic(design, seed, n, tick)
    elif env == "text":
        c = _text(design, n, instance, tick)
    else:
        c = _core(env, design, seed, n, tick)
    if not c.prompts:
        raise ValueError(f"no prompt at or after time step {tick}: the design makes no model call there (the planners "
                         "are programs without a model), or the episode ended before; give an earlier --tick")
    return c


def listing() -> str:
    """What ``natureswarm prompts --list`` prints: the test beds, their designs and their options."""
    from . import designs as D
    from .core.config import PAPER_DESIGNS
    from .pandemicenv import run as P
    pandemic = sorted(set(P.MODEL_DESIGNS) - set(PANDEMIC_NAMES)) + list(PANDEMIC_NAMES)

    def rescue(bed):
        return ", ".join(d for d in D.available(bed) if d not in NO_PROMPTS)
    rows = [
        ("rescue", "RescueEnv. --mission (default rescue-clustered; 8 drones) or --world simple|complex with "
                   "--drones (8 to 1,024)",
         f"single-base missions: {rescue('mission')}\n"
         f"district worlds: {rescue('districts')}\n"
         f"(the greedy and district-bound planners make no model call)\n"
         f"missions: {', '.join(D.RESCUE_MISSIONS)}"),
        ("nature", "NatureEnv. --mission (default nest-k7-static), --agents",
         f"{', '.join(D.available('natureenv'))}\nmissions: {', '.join(D.NATUREENV_MISSIONS)}"),
        ("pandemic", "PandemicEnv. --agents is the number of counties (default 16), --seed (0 means 400, the first "
                     "seed of the study); --tick is a day", ", ".join(pandemic) + " (natureswarm is swarm4 and board "
                                                                         "is board-all, as in natureswarm run pandemic; "
                                                                         "the programs without a model have no "
                                                                         "prompts)"),
        ("text", "the text task. --agents (default 8), --instance; --tick is a round of reading",
         ", ".join(D.available("text"))),
        ("core-grid", "the general layer on GridRescue (natureswarm.core.toy). --agents (default 8), --seed",
         f"{', '.join(CORE_ORGS)}; the paper's single-mechanism designs {', '.join(PAPER_DESIGNS)}; or a saved "
         "configuration (JSON file)"),
        ("core-tickets", "the general layer on TicketTriage. --agents (default 12), --seed", "as core-grid"),
    ]
    out = ["Test beds and designs of natureswarm prompts (--env, --design)\n"]
    for env, what, designs in rows:
        out.append(f"{env}\n    {what}.\n    default design: {DEFAULT_DESIGN[env]}\n    designs: " +
                   designs.replace("\n", "\n    "))
    out.append("\n--tick T shows the first decisions at or after time step T (default 0), after the policy without a "
               "model has played the time steps before; --all prints every prompt of that time step.")
    return "\n".join(out)


def add_arguments(p) -> None:
    p.add_argument("--env", default="rescue", choices=ENVS + sorted(ALIASES),
                   help="test bed: rescue, nature, pandemic, text, or the general layer's core-grid or core-tickets")
    p.add_argument("--design", default="", help="design by its paper name (default: natureswarm; text task: "
                                                "neighbour-exchange); natureswarm prompts --list shows them")
    p.add_argument("--drones", "--agents", dest="agents", type=int, default=0,
                   help="number of agents: drones, scouts, counties, investigators (default: the test bed's)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mission", default="", help="rescue: a single-base mission; nature: a mission")
    p.add_argument("--world", default="", help="rescue: simple or complex (district worlds; with --drones)")
    p.add_argument("--instance", type=int, default=0, help="text: the task instance")
    p.add_argument("--tick", type=int, default=0, help="show the first decisions at or after this time step")
    p.add_argument("--all", action="store_true", help="print every prompt of that time step, not one per role")
    p.add_argument("--list", action="store_true", help="list the test beds and their designs")


def show(c: Capture, every: bool = False) -> str:
    """The capture as text: a header, then the system text and the prompt of each agent shown."""
    shown = c.prompts if every else c.first()
    roles = {}
    for p in c.prompts:
        roles[p.role] = roles.get(p.role, 0) + 1
    count = ", ".join(f"{k} {r} prompt{'s' if k > 1 else ''}"
                      for r, k in sorted(roles.items(), key=lambda kv: kv[0] != "agent"))
    lines = [c.title, f"Time step {c.prompts[0].tick}: {count}. Built in {c.where or 'the code of the test bed'}."]
    if c.parts:
        lines.append(f"Pieces of the text: {c.parts}.")
    lines.append("No model was called. docs/prompts.md lists where each test bed builds its prompts.")
    if c.note:
        lines.append(c.note)
    for p in shown:
        lines += ["", f"=== system text ({p.who}) ===", p.system, "", f"=== prompt ({p.who}, time step {p.tick}) ===",
                  p.user]
    return "\n".join(lines)


def run(a) -> int:
    if a.list:
        print(listing())
        return 0
    try:
        c = capture(a.env, a.design, a.seed, a.agents, a.mission, a.world, a.tick, a.instance)
    except (ValueError, FileNotFoundError) as e:
        print(f"natureswarm prompts: {e}")
        return 2
    print(show(c, a.all))
    return 0


def main(argv: Optional[list] = None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="natureswarm prompts", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(p)
    return run(p.parse_args(argv))
