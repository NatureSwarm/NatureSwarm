"""The experiments of the paper, one module per main result.

Each module has ``main(argv)`` and runs in two ways: ``--smoke`` (a small grid played by model-free policies, no key)
and with language models (``--models``). ``REPRODUCE.md`` maps every figure of the paper to a command.
"""
from __future__ import annotations

import importlib

# name -> (module, letter, what the paper shows with it)
EXPERIMENTS = {
    "natureenv-grid": ("natureenv_grid", "a", "NatureEnv: designs by mission family and model (Fig. 3a-c)"),
    "rescue-scaling": ("rescue_scaling", "b", "RescueEnv: teams of 8 to 128 and up to 1,024 drones (Fig. 2f; Fig. 3d, 3e)"),
    "hub-failures": ("hub_failures", "c", "Silent base, radio loss, false reports, lying scouts, blocked trail (Fig. 6a, 6b)"),
    "realtime": ("realtime", "d", "Simulated real time and slow, lossy links (Fig. 6c, 6d)"),
    "adaptive": ("adaptive", "e", "NatureSwarm with a coordinator (earlier setting) (Supplementary Note 16)"),
    "span-law": ("span_law", "f", "Span-of-control law: fit on small teams, predict larger ones (Supplementary Note 11)"),
    "padding-planner": ("padding_planner", "g", "Prompt padding and stronger central designs (Fig. 4b, 4c)"),
    "coupled-districts": ("coupled_districts", "h", "Coupled districts (Supplementary Note 6)"),
    "text-task": ("text_task", "i", "Text task on a ring of agents (Supplementary Note 6)"),
    "team-evolution": ("team_evolution", "j", "Whole-team evolution (Fig. 5c,d)"),
    "natureenv-hard": ("natureenv_hard", "k", "NatureEnv: eight harder held-out missions (Supplementary Note 17)"),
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
