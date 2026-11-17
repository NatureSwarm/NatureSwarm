"""The 24 NatureEnv missions (four families of six) and the targeted missions that each modify one of them."""
from __future__ import annotations

from .forage import ForageConfig, ForageMission
from .migrate import MigrateConfig, MigrateMission
from .nest import NestConfig, NestMission

MISSIONS = {}
for k in (4, 7):
    for drift in ("static", "loss", "late"):
        MISSIONS[f"nest-k{k}-{drift}"] = ("nest", NestConfig(f"nest-k{k}-{drift}", k_sites=k, drift=drift))
MISSIONS["forage-patchy"] = ("forage", ForageConfig("forage-patchy", "patchy"))
MISSIONS["forage-renew"] = ("forage", ForageConfig("forage-renew", "renew"))
MISSIONS["forage-growth"] = ("forage", ForageConfig("forage-growth", "growth", n0=4, n_max=16, grow_every=2.5))
MISSIONS["trail-static"] = ("forage", ForageConfig("trail-static", "trail", ticks=72))
MISSIONS["trail-shortcut"] = ("forage", ForageConfig("trail-shortcut", "shortcut", ticks=72))
MISSIONS["trail-block"] = ("forage", ForageConfig("trail-block", "block", ticks=72))
for land in ("patchy", "growth"):
    for opp in ("solitary", "broadcast", "hierarchy"):
        if land == "growth":
            cfg = ForageConfig(f"compete-{land}-vs-{opp}", "compete", n0=4, n_max=12, grow_every=2.5, opponent=opp)
        else:
            cfg = ForageConfig(f"compete-{land}-vs-{opp}", "compete", n0=6, n_max=6, grow_every=1e9, opponent=opp)
        MISSIONS[cfg.name] = ("compete", cfg)
for inf, hawks in ((0.3, False), (0.1, False), (0.3, True), (0.1, True), (0.5, True), (0.0, True)):
    nm = f"migrate-f{int(inf * 100)}" + ("-hawks" if hawks else "")
    MISSIONS[nm] = ("migrate", MigrateConfig(nm, informed=inf, predators=hawks))

FAMILIES = ["nest", "forage", "compete", "migrate"]

# Targeted missions (pre-registered in registrations/prereg_natureenv_targeted.md). Each modifies one standard
# mission; the nest and migration ones share its world seed by seed (site_key / world_key). They are kept out of
# MISSIONS so that 'all' and the family names still select the 24 standard missions.
TARGETED = {
    "nest-k7-liars": ("nest", NestConfig("nest-k7-liars", k_sites=7, drift="static", liars=2,
                                         site_key="nest-k7-static")),
    "nest-k7-exposure": ("nest", NestConfig("nest-k7-exposure", k_sites=7, drift="static", exposure=0.05,
                                            consensus=0.7, site_key="nest-k7-static")),
    "forage-flux": ("forage", ForageConfig("forage-flux", "flux")),
    "migrate-f30-hawks-heavy": ("migrate", MigrateConfig("migrate-f30-hawks-heavy", informed=0.3, predators=True,
                                                         world_key="migrate-f30-hawks",
                                                         hawk_zones=((-22, 0.5, 16.0), (24, 0.5, 16.0),
                                                                     (4, 0.28, 14.0), (-6, 0.72, 14.0)),
                                                         kill_prob=0.35)),
    # reviewer-driven: the shortest path is blocked at a quarter of the episode, so news of the block can reach the
    # nest in time to act on it (in trail-block the first forager to meet the block returns near tick 64 of 72)
    "trail-block-early": ("forage", ForageConfig("trail-block-early", "block", ticks=72, block_at=18,
                                                 world_key="trail-block")),
}
# the standard mission each targeted mission modifies
TARGETED_BASE = {"nest-k7-liars": "nest-k7-static", "nest-k7-exposure": "nest-k7-static",
                 "forage-flux": "forage-renew", "migrate-f30-hawks-heavy": "migrate-f30-hawks",
                 "trail-block-early": "trail-block"}


# Harder held-out tier (natureenv/hard.py; plan in registrations/prereg_natureenv_hard.md): eight missions, two per
# family, each derived from the standard or targeted mission named in HARD_BASE. Kept out of MISSIONS and TARGETED, so
# 'all', 'targeted' and the family names select what they always did.
from .hard import HARD, HARD_BASE, make_hard  # noqa: E402, F401  (HARD_BASE is re-exported)


def spec(mission: str) -> tuple:
    """(family, config) of a standard, targeted or hard mission."""
    if mission in HARD:
        return HARD[mission]
    return MISSIONS[mission] if mission in MISSIONS else TARGETED[mission]


def make(mission: str, org, engine, seed: int, opp_engine=None, n_agents: int = 0):
    if mission in HARD:
        return make_hard(mission, org, engine, seed, opp_engine=opp_engine, n_agents=n_agents)
    fam, cfg = spec(mission)
    if n_agents:
        import dataclasses
        if fam in ("nest", "migrate"):
            cfg = dataclasses.replace(cfg, n_agents=n_agents)
        else:
            cfg = dataclasses.replace(cfg, n0=n_agents, n_max=max(n_agents, cfg.n_max if cfg.n_max > cfg.n0 else n_agents))
    if fam == "nest":
        return NestMission(cfg, org, engine, seed)
    if fam == "migrate":
        return MigrateMission(cfg, org, engine, seed)
    return ForageMission(cfg, org, engine, seed, opp_engine=opp_engine)
