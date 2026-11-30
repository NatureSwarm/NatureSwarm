"""Command-line entry points of the general layer: ``natureswarm compare`` and ``natureswarm adapt``.

    natureswarm compare grid-rescue --seeds 0-9                      # model-free agents, no key
    natureswarm compare grid-rescue --config bee --config ant        # also two of the paper's single-mechanism designs
    natureswarm compare my_pkg.my_task:MyTask --task-args '{"n_agents": 32}' --model gemini-2.5-flash-lite --seeds 0-4
    natureswarm adapt grid-rescue --dev-seeds 0-7 --test-seeds 100-107 --out grid.natureswarm.json
    natureswarm adapt my_pkg.my_task:MyTask --model gemini-2.5-flash-lite --propose-with gemini-2.5-flash \\
        --dev-seeds 0-3 --test-seeds 100-103 --max-episodes 80 --out my_task.natureswarm.json

A task is a name from ``natureswarm.core.toy.TASKS`` or ``module:Class`` (any importable ``Task`` subclass whose
constructor takes ``seed`` and the keyword arguments of ``--task-args``).
"""
from __future__ import annotations

import importlib
import json
import sys


def seeds(spec: str):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def task_factory(spec: str, args_json: str = ""):
    from . import toy
    kw = json.loads(args_json) if args_json else {}
    if spec in toy.TASKS:
        return toy.make(spec, **kw)
    if ":" not in spec:
        raise SystemExit(f"unknown task {spec!r}: give one of {sorted(toy.TASKS)} or module:Class")
    mod, cls = spec.split(":", 1)
    sys.path.insert(0, ".")
    C = getattr(importlib.import_module(mod), cls)
    return lambda seed: C(seed=seed, **kw)


def add_arguments(sub) -> None:
    p = sub.add_parser("compare", help="compare NatureSwarm, a central coordinator, a message board and solitary "
                                       "agents on any task (natureswarm.core)")
    p.add_argument("task", help="toy task name or module:Class")
    p.add_argument("--task-args", default="", help="JSON keyword arguments of the task")
    p.add_argument("--model", default="", help="model name (default: model-free agents)")
    p.add_argument("--seeds", default="0-4")
    p.add_argument("--config", action="append", default=[], help="also compare a saved configuration (JSON file) or "
                                                                 "one of the paper's single-mechanism designs (bee, "
                                                                 "ant, slime, flock, wolf, school, firefly, broadcast, "
                                                                 "response-threshold)")
    p.add_argument("--json", default="", help="write the table to this file")
    p = sub.add_parser("adapt", help="choose NatureSwarm's mechanisms for a task on development seeds, then test "
                                     "the choice on new seeds (natureswarm.core.adapt)")
    p.add_argument("task", help="toy task name or module:Class")
    p.add_argument("--task-args", default="")
    p.add_argument("--model", default="", help="model that runs the agents (default: model-free agents)")
    p.add_argument("--propose-with", default="", help="model that reads the task and proposes configurations")
    p.add_argument("--dev-seeds", default="0-3")
    p.add_argument("--test-seeds", default="100-103")
    p.add_argument("--generations", type=int, default=4)
    p.add_argument("--population", type=int, default=8)
    p.add_argument("--keep", type=int, default=4)
    p.add_argument("--max-episodes", type=int, default=None, help="stop the search after this many episodes")
    p.add_argument("--no-central", action="store_true", help="search only decentralized organizations")
    p.add_argument("--all-genes", action="store_true", help="also search the mechanisms of the paper's other "
                                                            "single-mechanism designs (messages, recruit, trails, "
                                                            "nearest, partners, moves)")
    p.add_argument("--seed", type=int, default=0, help="random seed of the search")
    p.add_argument("--out", default="", help="save the chosen configuration (JSON)")
    p.add_argument("--report", default="", help="save the full search (JSON)")


def cmd_compare(a) -> int:
    from .config import PAPER_DESIGNS, SwarmConfig
    from .runner import compare
    mk = task_factory(a.task, a.task_args)
    model = a.model or None
    cfgs = [SwarmConfig.natureswarm(), SwarmConfig.central(), SwarmConfig.board(), SwarmConfig.solitary()]
    cfgs += [SwarmConfig.paper_design(p) if p in PAPER_DESIGNS else SwarmConfig.load(p) for p in a.config]
    table = compare(mk, {c.label(): (lambda c=c: c.build(model)) for c in cfgs}, seeds(a.seeds))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({k: {kk: vv for kk, vv in v.items()} for k, v in table.items()}, f, indent=2)
    return 0


def cmd_adapt(a) -> int:
    from .adapt import confirm, search
    from .config import GENES, SEARCHED
    mk = task_factory(a.task, a.task_args)
    kinds = ("natureswarm", "board", "solitary") if a.no_central else ("natureswarm", "central", "board", "solitary")
    r = search(mk, dev_seeds=seeds(a.dev_seeds), model=a.model or None, generations=a.generations,
               population=a.population, keep=a.keep, kinds=kinds, allow_switch=not a.no_central,
               propose=a.propose_with or None, max_episodes=a.max_episodes, seed=a.seed,
               genes=GENES if a.all_genes else SEARCHED)
    print("\nDevelopment seeds:\n" + r.table())
    if a.report:
        r.save(a.report)
    if a.out:
        r.best.save(a.out)
        print(f"\nchosen configuration written to {a.out}")
    if a.test_seeds:
        print("\nNew seeds:")
        confirm(mk, r.best, test_seeds=seeds(a.test_seeds), model=a.model or None,
                baselines=("board",) if a.no_central else ("central", "board"))
    return 0


COMMANDS = {"compare": cmd_compare, "adapt": cmd_adapt}
