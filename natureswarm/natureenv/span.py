"""Span-of-control arm in NatureEnv (pre-registered in registrations/prereg_span.md).

Two missions whose information grows through the environment rather than the team:

nest-k{k}     nest-site selection with k cavities (nest-k7-static has 7). For k <= 8 every cavity lies in its own compass
              sector and the mission is nest-k7-static's (same cavities seed by seed, tested). For k > 8 the 8 sectors
              hold k // 8 or k // 8 + 1 cavities each, at distances at least 3 units apart within a sector, drawn with
              the attribute distribution and the decoy of the standard generator. As in the standard mission one
              cavity is clearly best (every other cavity is redrawn until it rates at least 0.08 below it, the decoy
              included), the best rates at least 0.6 and is never the nearest. Exploring a sector finds one of its
              cavities at random (with the standard finding probability).
forage-wide   forage-patchy whose number of patches grows with the colony: round(7 N / 8) patches drawn with the
              standard generator (7 patches for the standard 8 foragers, the same landscape seed by seed), each with
              the standard food, so the food per forager stays that of the standard mission while the number of
              destinations grows. Score: food per agent.

Designs: solitary, bee, hierarchy-wide (the coordinator whose reply budget grows with the colony), hierarchy2 (the
two-level coordinator of natureenv/scaling.py) and roost-v3 (natureenv/roost.py). Every class is a subclass of the
standard one under the same design; with standard factors the episodes are those of the standard missions
(tests/test_span.py).
"""
from __future__ import annotations

import dataclasses
import random

from .common import stable_seed
from .forage import FLOWERS, ForageMission, Patch
from .missions import spec
from .nest import DRAUGHT, DRYNESS, ENTRANCES, HEIGHTS, POSITIONS, VOLUMES, NestMission, Site, quality
from .roost import ORGS as ROOST_ORGS, VERSIONS as ROOST_VERSIONS, RoostForage, RoostNest
from .scaling import SCALING_ORGS, ForageH2, NestH2

DESIGNS = ["solitary", "hierarchy-wide", "hierarchy2", "bee", "roost-v3"]
DLABEL = {"solitary": "solitary", "hierarchy-wide": "coordinator", "hierarchy2": "two-level coordinator", "bee": "bee",
          "roost-v3": "roost"}
NEST_K = {"nest-k7": 7, "nest-k28": 28}
SIZES = [10, 30, 100]
DECOY = {"volume": 40, "entrance": 15, "position": "bottom", "height": 8, "dryness": "wet", "draught": "draughty"}
GAP = 0.08


def _attrs(rng) -> dict:
    return {"volume": rng.choice(VOLUMES), "entrance": rng.choice(ENTRANCES), "position": rng.choice(POSITIONS),
            "height": rng.choice(HEIGHTS), "dryness": rng.choice(DRYNESS), "draught": rng.choice(DRAUGHT)}


def make_sites_k(cfg, seed: int) -> list:
    """k > 8 cavities (see the module docstring); deterministic in (site key, k, seed)."""
    k = cfg.k_sites
    rng = random.Random(stable_seed("nest-sites-k", cfg.site_key or cfg.name, k, seed))
    for _ in range(1000):
        order = rng.sample(range(8), 8)
        sectors = []
        for i, sec in enumerate(order):
            sectors += [sec] * (k // 8 + (1 if i < k % 8 else 0))
        dist = {}
        sites = []
        for i, sec in enumerate(sectors):
            for _ in range(200):
                d = rng.uniform(12, 40)
                if all(abs(d - x) >= 3 for x in dist.get(sec, [])):
                    break
            else:
                break
            dist.setdefault(sec, []).append(d)
            a = _attrs(rng)
            sites.append(Site(i, sec, d, a, quality(a)))
        if len(sites) < k:
            continue
        dec = sites[k - 1]
        dec.attrs, dec.q = dict(DECOY), quality(DECOY)
        best = max(sites[:k - 1], key=lambda s: (s.q, -s.sid))
        if best.q < max(0.6, dec.q + GAP):
            continue
        ok = True
        for s in sites[:k - 1]:
            if s is best:
                continue
            for _ in range(500):
                if s.q <= best.q - GAP:
                    break
                s.attrs = _attrs(rng)
                s.q = quality(s.attrs)
            else:
                ok = False
        if not ok or best.distance == min(s.distance for s in sites):
            continue
        return sites
    raise RuntimeError("could not generate cavities")


class _KNest:
    """Nest-site selection with cfg.k_sites cavities; the standard mission for k <= 8."""

    def __init__(self, cfg, *a, **kw):
        if cfg.k_sites <= 8:
            super().__init__(cfg, *a, **kw)
            return
        super().__init__(dataclasses.replace(cfg, k_sites=7), *a, **kw)     # standard set-up (cavities replaced)
        self.cfg = cfg
        self.sites = make_sites_k(cfg, self.seed)

    def visit_decisions(self, rnd, moves):
        if self.cfg.k_sites <= 8:
            return super().visit_decisions(rnd, moves)
        live = {x.sid for x in self.live_sites(rnd)}
        out = []
        for s, (kind, target, label) in moves:
            if kind == "explore":                 # one of the sector's cavities, with the standard finding chance
                cand = [x for x in self.sites if x.sector == target and x.sid in live]
                rng = random.Random(stable_seed(self.seed, s.aid, rnd, "find"))
                if not cand or rng.random() > self.cfg.find_prob:
                    out.append((s, ("stay", -1, label)))
                else:
                    out.append((s, ("found", cand[rng.randrange(len(cand))].sid, label)))
            else:
                out.append((s, (kind, target, label)))
        return super().visit_decisions(rnd, out)


class SpanNest(_KNest, NestMission):
    pass


class SpanNestH2(_KNest, NestH2):
    pass


class SpanRoostNest(_KNest, RoostNest):
    pass


def make_patches_n(cfg, seed: int, n_patches: int) -> list:
    """forage-patchy's generator with n_patches patches (identical to it for 7)."""
    rng = random.Random(stable_seed("forage", cfg.world_key or cfg.name, seed))
    out = []
    sectors = [rng.randrange(8) for _ in range(n_patches)]
    for i in range(n_patches):
        q = rng.choice([0.25, 0.45, 0.65, 0.9])
        band = "high" if q >= 0.8 else "mid" if q >= 0.4 else "low"
        out.append(Patch(i, sectors[i], rng.uniform(10, 36), q, float(rng.randint(8, 18)), appears=0,
                         text=rng.choice(FLOWERS[band])))
    rich = max(out, key=lambda p: (p.q, -p.appears))
    rich.distance = max(rich.distance, 28.0)
    return out


def n_patches(n_agents: int) -> int:
    return max(1, round(7 * n_agents / 8))


class _Wide:
    def __init__(self, cfg, *a, **kw):
        super().__init__(cfg, *a, **kw)
        self.patches = make_patches_n(cfg, self.seed, n_patches(cfg.n0))


class SpanForage(_Wide, ForageMission):
    pass


class SpanForageH2(_Wide, ForageH2):
    pass


class SpanRoostForage(_Wide, RoostForage):
    pass


def mission_cfg(mission: str, n_agents: int):
    if mission in NEST_K:
        _, cfg = spec("nest-k7-static")
        return "nest", dataclasses.replace(cfg, k_sites=NEST_K[mission], n_agents=n_agents)
    if mission == "forage-wide":
        _, cfg = spec("forage-patchy")
        return "forage", dataclasses.replace(cfg, n0=n_agents, n_max=n_agents)
    raise ValueError(mission)


def make(mission: str, design: str, engine, seed: int, n_agents: int):
    fam, cfg = mission_cfg(mission, n_agents)
    if design in ROOST_VERSIONS:
        org, sp = ROOST_ORGS[design], ROOST_VERSIONS[design]
        if fam == "nest":
            return SpanRoostNest(cfg, org, engine, seed, sp)
        return SpanRoostForage(cfg, org, engine, seed, spec=sp)
    org = SCALING_ORGS[design]
    if fam == "nest":
        return (SpanNestH2 if design == "hierarchy2" else SpanNest)(cfg, org, engine, seed)
    return (SpanForageH2 if design == "hierarchy2" else SpanForage)(cfg, org, engine, seed)
