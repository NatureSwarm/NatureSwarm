"""Veto-only control for the NatureEnv behaviour router: round-3 control C2 (exploratory; written after the router's
confirmation, the round-3 review synthesis action 5c). natureenv/router.py is frozen and is not edited.

The hand-set router router-v2 adds a quorum veto to the coordinator in nest-site selection: a central commitment
stands only when at least three scouts' latest inspections rate the cavity 7 or more and more of them rate it 7 or
more than 4 or less (after a veto the coordinator is told the rule). VETO_ONLY is router-v2 with every switching rule
off, so it is the coordinator with this veto and nothing else. Its central calls equal router-v2's until router-v2
first switches, and the coordinator's until the first veto (tests/test_router_obs.py).
"""
from __future__ import annotations

import dataclasses

from .router import OFF, VERSIONS as ROUTER_VERSIONS

VETO_ONLY = dataclasses.replace(ROUTER_VERSIONS["router-v2"], scale_orders=OFF, fail_share=OFF, contra=OFF,
                                contested=OFF, slow=OFF, uninformed=-1.0, hold=0.0)
VERSIONS = {"veto-only": VETO_ONLY}
