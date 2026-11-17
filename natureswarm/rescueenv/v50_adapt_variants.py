"""v50 S7 (registrations/prereg_v50_adaptive-threshold-sensitivity.md): the adaptive Mosaic with one switching
threshold moved at a time. Built from the frozen rescueenv/mosaic_adapt.py by AdaptSpec(scale_orders=..., silence=...);
nothing in that module is edited."""
from __future__ import annotations

import dataclasses

from . import mosaic_adapt as MA

DEFAULT = MA.VERSIONS[MA.NAME]
# arm -> (idle-drone threshold, silent ticks); D is the frozen default
VARIANTS = {"D": (9, 6), "I5": (5, 6), "I17": (17, 6), "S3": (9, 3), "S12": (9, 12)}
ARM_OF = {"D": "adaptive", "I5": "adapt-I5", "I17": "adapt-I17", "S3": "adapt-S3", "S12": "adapt-S12"}
VARIANT_ARMS = [ARM_OF[k] for k in ("I5", "I17", "S3", "S12")]


def spec(variant: str) -> MA.AdaptSpec:
    scale, silence = VARIANTS[variant]
    return dataclasses.replace(DEFAULT, scale_orders=scale, silence=silence)


def variant_of_arm(arm: str) -> str:
    return {v: k for k, v in ARM_OF.items()}[arm]


def make_span(world: str, n: int, variant: str, engine, seed: int):
    return MA.make_span(world, n, spec(variant), engine, seed)


def make_mission(mission: str, variant: str, engine, seed: int):
    return MA.make(mission, spec(variant), engine, seed)
