"""NatureSwarm for any task: the general layer of the library.

    from natureswarm.core import Task, Option, Fact, StepResult, SwarmConfig, run_episode, compare, search

1. Describe your environment as a ``Task`` (``task.py``; two complete examples in ``toy.py``).
2. Build an organization: ``SwarmConfig.natureswarm().build(model)``, or ``CentralCoordinator(model)``,
   ``MessageBoard(model)``, or ``NatureSwarm([...mechanisms...], model)`` by hand; ``SwarmConfig.paper_design("bee")``
   builds one of the paper's single-mechanism designs.
3. Play episodes (``run_episode``, ``compare``), or let ``search`` choose the mechanisms on development worlds and
   ``confirm`` the choice on new ones (``adapt.py``).

The paper's own test beds (``natureswarm.rescueenv``, ``natureenv``, ``pandemicenv``) keep the exact code that
produced its results; this layer re-expresses the same mechanisms for tasks the paper did not study.
"""
from .adapt import SearchResult, confirm, propose_configs, search
from .config import GENES, PAPER_DESIGNS, SwarmConfig
from .mechanisms import (Broadcast, ClaimMarks, Fading, FirstHandReports, Mechanism, NearestNeighbours,
                         NeighbourSharing, NetworkSharing, PartnerCalls, QuorumMove, Recruitment, ResponseThreshold,
                         Stigmergy, SyncedMessaging, TrailReinforcement, TransportNetwork)
from .models import LLM, Completion, FunctionModel, Model
from .organizations import CentralCoordinator, MessageBoard, NatureSwarm, Organization, Solitary, Switch
from .record import Entry, Record
from .runner import EpisodeResult, compare, evaluate, mean_ci, run_episode
from .task import Fact, Option, StepResult, Task

__all__ = ["Task", "Option", "Fact", "StepResult", "Record", "Entry", "Mechanism", "Stigmergy", "Fading",
           "NeighbourSharing", "NetworkSharing", "ClaimMarks", "FirstHandReports", "ResponseThreshold", "Broadcast",
           "SyncedMessaging", "Recruitment", "TrailReinforcement", "TransportNetwork", "NearestNeighbours",
           "PartnerCalls", "QuorumMove", "Organization", "NatureSwarm", "CentralCoordinator", "MessageBoard",
           "Solitary", "Switch", "Model", "LLM", "FunctionModel", "Completion", "SwarmConfig", "GENES",
           "PAPER_DESIGNS", "run_episode", "evaluate", "compare", "mean_ci", "EpisodeResult", "search", "confirm",
           "propose_configs", "SearchResult"]
