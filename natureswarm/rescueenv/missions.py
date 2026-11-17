"""The eight RescueEnv missions in four families.

victims    clustered (3 clusters of 4 and 6 single victims), scattered (18 single victims), trapped (half of the
           victims need two drones)
hazard     calm (no fire), wildfire (two ignitions, fast spread)
limits     lowbattery (18 ticks of flight instead of 30), shortcomms (radio range 6 cells instead of 12)
change     late (a group of 6 victims appears unannounced at tick 25 in an inner area)

All missions run 60 ticks with 8 drones; every mission except calm has a slow fire from one ignition point.

Robustness missions (ROBUST_MISSIONS, family "robust"; registrations/prereg_rescue_robustness.md) reuse the world of
rescue-clustered for each seed (same rubble, victims and fire) and change one factor:

misinfo    two of the eight drones have faulty sensors that report six phantom sites (three trapped victims each)
blackout   radio range 3 cells instead of 12
basefail   the base station relays, stores and posts nothing from tick 15 to tick 44
scale16    16 drones;  scale32: 32 drones
"""
from __future__ import annotations

import dataclasses

from .mission import RescueConfig, RescueMission

MISSIONS = {
    "rescue-clustered": RescueConfig("rescue-clustered", "victims"),
    "rescue-scattered": RescueConfig("rescue-scattered", "victims", clusters=(), singles=18),
    "rescue-trapped": RescueConfig("rescue-trapped", "victims", trapped_share=0.5),
    "rescue-calm": RescueConfig("rescue-calm", "hazard", fire_ignitions=0),
    "rescue-wildfire": RescueConfig("rescue-wildfire", "hazard", fire_ignitions=2, fire_p=0.065),
    "rescue-lowbattery": RescueConfig("rescue-lowbattery", "limits", battery=18),
    "rescue-shortcomms": RescueConfig("rescue-shortcomms", "limits", comms=6.0),
    "rescue-late": RescueConfig("rescue-late", "change", late_group=6),
}
FAMILIES = ["victims", "hazard", "limits", "change"]

ROBUST_MISSIONS = {
    "rescue-misinfo": RescueConfig("rescue-misinfo", "robust", world="rescue-clustered", faulty=2, phantoms=6),
    "rescue-blackout": RescueConfig("rescue-blackout", "robust", world="rescue-clustered", comms=3.0),
    "rescue-basefail": RescueConfig("rescue-basefail", "robust", world="rescue-clustered", base_down=(15, 45)),
    "rescue-scale16": RescueConfig("rescue-scale16", "robust", world="rescue-clustered", n_drones=16),
    "rescue-scale32": RescueConfig("rescue-scale32", "robust", world="rescue-clustered", n_drones=32),
}
ALL_MISSIONS = {**MISSIONS, **ROBUST_MISSIONS}


def make(mission: str, org, engine, seed: int, n_drones: int = 0) -> RescueMission:
    cfg = ALL_MISSIONS[mission]
    if n_drones:
        cfg = dataclasses.replace(cfg, n_drones=n_drones)
    return RescueMission(cfg, org, engine, seed)
