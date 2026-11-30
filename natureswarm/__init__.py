"""NatureSwarm: nature-inspired coordination for multi-agent systems of language models.

Two layers:

``natureswarm.core``   NatureSwarm for any task: write a ``Task``, compare organizations, let ``search`` choose the
                       mechanisms for it (see docs/use_in_your_project.md)::

                           from natureswarm.core import SwarmConfig, compare, search, toy
                           compare(toy.make("grid-rescue"), {"NatureSwarm": lambda: SwarmConfig.natureswarm().build()},
                                   seeds=range(5))

the rest               the paper's test beds, designs and experiments, as the studies ran them (REPRODUCE.md).

Code of the paper "Nature-inspired coordination helps multi-agent language-model systems where central control
reaches its limits": the three test beds (NatureEnv, RescueEnv and the text task), every design under
the paper's names, a language-model client, model-free policies for offline runs, the span-of-control law, the
whole-team evolution search, the experiment scripts and a recorder of episode traces for the viewer.

    from natureswarm import run_rescue
    rec = run_rescue("natureswarm", mission="rescue-basefail", seed=3)      # model-free, no key needed
    print(rec["label"], rec["score"])

Sub-packages ``natureenv``, ``rescueenv`` and ``textenv`` are the environments as the studies ran them (their code
names differ from the paper's; ``natureswarm.designs`` and the README give the mapping).
"""

__version__ = "2.0.0"

from . import designs, law  # noqa: E402,F401
from .api import run_natureenv, run_rescue, run_rescue_realtime, run_text  # noqa: E402,F401
from .engine import make_client, make_engine  # noqa: E402,F401
from .policies import OfflinePolicy, offline_policy  # noqa: E402,F401

__all__ = ["__version__", "designs", "law", "run_natureenv", "run_rescue", "run_rescue_realtime", "run_text",
           "make_client", "make_engine", "OfflinePolicy", "offline_policy"]
