"""One PandemicEnv episode with the settings of the paper's registered study P6 (Fig. 2g,h; Supplementary Note 20).

A variant 1.8 times as transmissible as the resident strain spreads along commuting links around Dallas
(16 to 1,024 counties, 90 days from 15 May 2021). Each county health department places its testing teams and raises
local alerts; under the central design the state health department decides for every county.

    from natureswarm.pandemicenv.run import episode
    rec = episode(64, "detect", seed=400)                                    # a program, no model
    rec = episode(64, "swarm4", model="gemini-2.5-flash-lite", seed=400)      # NatureSwarm, run by a model

Designs: programs without a model ``none``, ``thresholds``, ``ears``, ``detect``, ``oracle``, ``eva``; designs run
by a model ``swarm4`` (NatureSwarm with general alerts by case load: the paper's design), ``swarm2`` (its second
version), ``coordinator`` (the state coordinator), ``board-all`` (a message board every county reads) and
``coordinator-load`` (the round-34 control). The settings below are copied from the research runner
(``scripts/pandemic_run.py``, stages P5 and P6, and ``scripts/pandemic_p6_run.py``); the calibration of the
transmission rate is the stored one (``data/pandemic/calibration``), with the 64-county schedule for every size
(amendment M2 of the registration).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from . import data as D
from . import designs as G
from . import designs_board as GB
from . import designs_v4 as G4
from . import task as T
from .model import Params

WORLDS = {"dallas": "48113", "houston": "48201"}     # Dallas: the test region; Houston: development
CALIBRATION = Path(__file__).resolve().parents[1] / "data" / "pandemic" / "calibration"
MAIN_TASK = {"enrich": 55.0, "seq_share": 0.025, "seq_delay": 15, "import_hub_ratio": 1.3, "airports_public": True,
             "days": 90, "swarm_gate": True}
PARAMS = {"rho": 1.8}
P6_SEEDS = [400, 401, 402]
SIZES = [16, 32, 64, 256, 1024]
ALIAS = {"swarm2": ("swarm2", dict(recruit=2, auto=True, hop=True)),
         "swarm4": ("swarm4", dict(load=True, reserve=0.5))}
G.LLM.setdefault("swarm4", G4.Swarm4)
G.LLM.setdefault("board-all", GB.GlobalBoard)
G.LLM.setdefault("coordinator-load", G4.CoordinatorLoad)
RULES = sorted(G.RULES_MAIN)
MODEL_DESIGNS = sorted(G.LLM)


def region(world: str, n: int):
    """The counties nearest the world's centre; counties count as monitored by wastewater if they ever had a site
    in the archived list (amendment A1)."""
    reg = D.load_region(WORLDS[world], n)
    reg.nwss = np.asarray(reg.nwss_ever, bool)
    return reg


def reporting() -> T.Reporting:
    """Reporting delays, weekday factors and backlogs estimated from case records (amendment A1)."""
    prm = D.reporting_params()
    rep = T.Reporting.from_params(prm)
    alt = prm["delay"]["proposed_alternative_not_applied"]
    rep.delay_mean, rep.delay_shape = float(alt["mean"]), float(alt["shape"])
    rep.backlog_week_p = float(prm["backlog"]["weekly_probability_runs_starting_mon_to_fri"])
    return rep


def calibration(world: str, n: int = 64) -> dict:
    return json.loads((CALIBRATION / f"{world}-{n}.json").read_text())


def episode(n: int, design: str, *, model: Optional[str] = None, seed: int = 400, world: str = "dallas",
            client=None, task_options: Optional[dict] = None, frames: bool = False) -> dict:
    """Play one episode and return its record (``result`` holds infections averted, tests and alerts)."""
    reg = region(world, n)
    cal = calibration(world, 64)
    opts = dict(MAIN_TASK, **(task_options or {}))
    task = T.OutbreakTask(reg, seed=seed, beta0=cal["beta0"], rep=reporting(), params=Params(**PARAMS),
                          beta1=cal.get("beta1"), schedule=cal.get("schedule"), **opts)
    calls = None
    if design in G.RULES_MAIN:
        des = G.make(design)
    else:
        if model is None:
            raise ValueError(f"{design} is run by a language model: give model=")
        from ..engine import make_client
        from ..surgeenv.designs import Calls
        calls = Calls(client or make_client([model]), model, seed)
        base, kw = ALIAS.get(design, (design, {}))
        des = G.LLM[base](calls, **kw) if kw else G.make(design, calls) if design in G.LLM else None
        if des is None:
            raise ValueError(f"unknown design {design}; programs: {RULES}; with a model: {MODEL_DESIGNS}")
    log = []
    t0 = time.time()
    res = task.run(des, log=(lambda tk, t: log.append(t)) if frames else None)
    rec = {"study": "pandemic", "world": world, "n": n, "design": design, "model": model or "rule", "seed": seed,
           "beta0": cal["beta0"], "task_options": opts, "params": PARAMS, "result": res,
           "wall_s": round(time.time() - t0, 1)}
    if calls is not None:
        rec["llm"] = calls.stats()
    return rec
