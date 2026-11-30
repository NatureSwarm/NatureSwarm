"""Round 14, experiment X-2 (registrations/prereg_r14_x2.md): NatureEnv's NatureSwarm without its two additions.
A new module; natureenv/roost.py and every existing version stay as they are.

NatureEnv's NatureSwarm is the design roost-v3 (natureenv/roost.py; frozen in registrations/prereg_confirm_nature.md).
Two of its parts were added in the second development round for single mission families:

  recheck   nest-site selection: a scout whose preferred cavity has newer reports at least three points lower is shown
            them and asked to inspect the cavity again (the recheck before the quorum)
  pooled    migration: the record also shows the pooled direction of all birds' reports and of the birds that are fairly
            sure or see the goal, and birds are told to fly the pooled direction with the flock (pooled headings)

`roost-v3-plain` is roost-v3 with both switched off and nothing else changed: dataclasses.replace of its RoostSpec.
RoostForage reads neither field, so in the twelve foraging and competition missions roost-v3-plain makes exactly the
calls of roost-v3 (tests/test_r14_x2.py); the two versions can differ only in the six nest-site and the six migration
missions.

This is not RescueEnv's frozen configuration (rescueenv/r14_x2.py). That configuration cannot run in NatureEnv: the
registration, section 3, says why.
"""
from __future__ import annotations

import dataclasses

from . import roost as NR
from .missions import MISSIONS, TARGETED, spec as mission_spec

BASE = "roost-v3"
NAME = "roost-v3-plain"
SPEC = dataclasses.replace(NR.VERSIONS[BASE], recheck=False, pooled=False)
ORG = dataclasses.replace(NR.ORGS[BASE], name=NAME)       # kind 'roost'; the quorum settings of roost-v3
AFFECTED = ("nest", "migrate")                            # the families in which the two versions can differ


def make(mission: str, engine, seed: int, opp_engine=None):
    """A standard or targeted mission run by roost-v3-plain (the construction of natureenv/roost.py make)."""
    if mission not in MISSIONS and mission not in TARGETED:
        raise ValueError(mission)
    fam, cfg = mission_spec(mission)
    if fam == "nest":
        return NR.RoostNest(cfg, ORG, engine, seed, SPEC)
    if fam == "migrate":
        return NR.RoostMigrate(cfg, ORG, engine, seed, SPEC)
    return NR.RoostForage(cfg, ORG, engine, seed, opp_engine=opp_engine, spec=SPEC)
