"""The experiments of the paper, one module per main result.

Each module has ``main(argv)`` and runs in two ways: ``--smoke`` (a small grid played by model-free policies, no key)
and with language models (``--models``). ``REPRODUCE.md`` maps every figure of the paper to a command.
"""
from __future__ import annotations

import importlib

# name -> (module, letter, what the paper shows with it)
EXPERIMENTS = {
    "natureenv-grid": ("natureenv_grid", "a", "NatureEnv: designs by mission family and model (Fig. 2a-c)"),
    "rescue-scaling": ("rescue_scaling", "b", "RescueEnv: teams of 8 to 128 and up to 1,024 drones (Fig. 2d, 2f, 2g)"),
    "hub-failures": ("hub_failures", "c", "Silent base, radio loss, false reports, lying scouts, blocked trail (Fig. 3a-c)"),
    "realtime": ("realtime", "d", "Simulated real time and slow, lossy links (Fig. 3d, 3e)"),
    "adaptive": ("adaptive", "e", "Adaptive NatureSwarm (Fig. 2e, 3f)"),
    "span-law": ("span_law", "f", "Span-of-control law: fit on small teams, predict larger ones (Fig. 4a-c)"),
    "padding-planner": ("padding_planner", "g", "Prompt padding and stronger central designs (Fig. 4d, 4e)"),
    "coupled-districts": ("coupled_districts", "h", "Coupled districts (Fig. 4f)"),
    "text-task": ("text_task", "i", "Text task on a ring of agents (Fig. 5e)"),
    "team-evolution": ("team_evolution", "j", "Whole-team evolution (Extended Data Fig. 1)"),
    "natureenv-hard": ("natureenv_hard", "k", "NatureEnv: eight harder held-out missions (Supplementary Note 18)"),
}
LETTERS = {v[1]: k for k, v in EXPERIMENTS.items()}


def resolve(name: str) -> str:
    """An experiment's name from its name, its letter (a to k) or its module name."""
    name = name.strip().lower()
    if name in EXPERIMENTS:
        return name
    if name in LETTERS:
        return LETTERS[name]
    for k, v in EXPERIMENTS.items():
        if name.replace("-", "_") == v[0]:
            return k
    raise KeyError(f"unknown experiment '{name}'; choose one of {', '.join(EXPERIMENTS)} (or a letter a-k)")


def main_of(name: str):
    return importlib.import_module(f"{__name__}.{EXPERIMENTS[resolve(name)][0]}").main
