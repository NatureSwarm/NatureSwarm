"""[In the paper: whole-team evolution; Mosaic is NatureSwarm, and relay 'contact' is neighbour-only relay. Names: docs/name_mapping.md]

Evolution across regimes (pre-registered in registrations/prereg_evo_regimes.md).

Does selection on whole language-model colonies favour central control in small, benign conditions and decentralized,
animal-like mechanisms when the team is large or communication fails? Each regime has its own evolutionary lines; a
genome fixes a whole RescueEnv design. Regimes (all with the episode, battery, speed and sensing of the standard
mission):

R0  small and benign   rescue-clustered: 8 drones, the standard world, the standard (instantaneous, lossless) radio
R1  large              the span-of-control world (rescueenv/span.py) of rescue-clustered with 64 drones in 8 districts,
                       the base station network reaching every drone (as in the span study: idealized radio, which, if
                       anything, favours the coordinator, since it hears and orders every drone)
R2  unreliable         rescue-basefail: 8 drones, the world of rescue-clustered, the base station down (relays, stores
                       and posts nothing) from tick 15 to tick 44

Genome (dict; GENES). `control` central or self. Central genomes have `levels` 1 (the coordinator: one language model at
the base reads every report and orders every idle drone) or 2 (the two-level coordinator of rescueenv/realtime.py:
group coordinators and a top coordinator). Self genomes (each drone decides for itself) have a `channel`:
none (solitary drones), bee (advertisements at the base; variant standard, noquorum, nostop or verify, the existing
RescueEnv bee designs), threshold (response thresholds, rescueenv/fixes.py: genes local, areas and adaptive; all three
on is threshold2-v2), wolf (pairs; gene roles) or mosaic (the roost of rescueenv/roost.py, called Mosaic in the paper:
each drone carries a record of the team's reports and passes it on by radio; genes coverage, status, verify, majority,
pairing as in RescueSpec, and two new ones, relay and fade). Genes that a genome does not express drift (neutral), as
in natureenv/evodesign.py.

New mechanisms (MosaicSpec; with relay = network and fade = 0 the design is exactly the roost):
relay  network: records pass to every drone connected by radio, directly or through other drones and the base radio
       (the roost); contact: each tick a drone exchanges records only with the drones within radio range of it, so news
       travels one hop per tick (local signalling, as animals pass information by contact)
fade   0: reports are offered while their newest observation shows victims (the roost); 10 or 20: a site reported by
       other drones is no longer offered once its newest report is more than that many ticks old (fading trails)

A genome whose expressed genes equal a named design is built with exactly that design's code path (NAMED; tested in
tests/test_evo_regimes.py): coordinator (hierarchy), two-level coordinator (hierarchy2), solitary, bee, threshold2
(threshold2-v2), wolf and Mosaic (roost-v1). Wolf pairs and Mosaic variants also run in the 64-drone world: the span
module excludes the wolf at more than one district only because it was not part of that study; _SpanWolf adds it with
the pack-mate note on the district's search options (the only geometry-dependent text of the wolf).
"""
from __future__ import annotations

import dataclasses
import functools
import random
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from natureswarm.natureenv.common import stable_seed

from . import realtime as _realtime
from . import span as _span
from .fixes import ORGS as FIX_ORGS, VERSIONS as FIX_VERSIONS, FixRescue, RescueFixSpec
from .mission import RescueMission
from .missions import ALL_MISSIONS
from .orgs import ORGS, RescueOrg
from .roost import ORGS as ROOST_ORGS, VERSIONS as ROOST_VERSIONS, RescueSpec, RoostRescue
from .world import eucl

# ----------------------------------------------------------------------------- regimes
REGIMES = {
    "R0": SimpleNamespace(name="R0", kind="std", mission="rescue-clustered", n=8, label="small, benign (8 drones)"),
    "R1": SimpleNamespace(name="R1", kind="span", world="simple", n=64, label="large (64 drones)"),
    "R2": SimpleNamespace(name="R2", kind="std", mission="rescue-basefail", n=8, label="base failure (8 drones)"),
}
REGIME_ORDER = ["R0", "R1", "R2"]


def regime_config(regime: str):
    R = REGIMES[regime]
    if R.kind == "std":
        return ALL_MISSIONS[R.mission]
    return _span.span_config(R.world, R.n)          # base_reach=True, coord_floor=2000 (the span study's settings)


# ----------------------------------------------------------------------------- genome
CONTROLS = ["central", "self"]
CHANNELS = ["none", "bee", "threshold", "wolf", "mosaic"]
BEE_VARIANTS = ["standard", "noquorum", "nostop", "verify"]
BEE_ORG = {"standard": "bee", "noquorum": "bee-noquorum", "nostop": "bee-nostop", "verify": "bee-verify"}
RELAYS = ["network", "contact"]
FADES = [0, 10, 20]
BOOL_GENES = ["thr_local", "thr_areas", "thr_adaptive", "wolf_roles", "mos_coverage", "mos_status", "mos_verify",
              "mos_majority", "mos_pairing"]
GENES = ["control", "levels", "channel", "bee"] + BOOL_GENES + ["mos_relay", "mos_fade"]
FAMILIES = ["coordinator", "two-level", "solitary", "bee", "threshold", "wolf", "mosaic"]
CENTRAL = ("coordinator", "two-level")
FAMILY_LABEL = {"coordinator": "coordinator", "two-level": "two-level coordinator", "solitary": "solitary",
                "bee": "bee", "threshold": "threshold", "wolf": "wolf", "mosaic": "Mosaic"}


def random_genome(rng: random.Random, control: str = None, levels: int = None, channel: str = None) -> dict:
    g = {"control": control or rng.choice(CONTROLS), "levels": levels or rng.choice((1, 2)),
         "channel": channel or rng.choice(CHANNELS), "bee": rng.choice(BEE_VARIANTS)}
    for k in BOOL_GENES:
        g[k] = rng.random() < 0.5
    g["mos_relay"] = rng.choice(RELAYS)
    g["mos_fade"] = rng.choice(FADES)
    return g


def family(g: dict) -> str:
    if g["control"] == "central":
        return "coordinator" if g["levels"] == 1 else "two-level"
    return {"none": "solitary"}.get(g["channel"], g["channel"])


def is_central(g: dict) -> bool:
    return family(g) in CENTRAL


def relevant(g: dict) -> dict:
    """The genes that change behaviour; the others are neutral and drift."""
    f = family(g)
    if f in CENTRAL:
        return {"control": "central", "levels": g["levels"]}
    out = {"control": "self", "channel": g["channel"]}
    if f == "bee":
        out["bee"] = g["bee"]
    elif f == "threshold":
        out.update({k: g[k] for k in ("thr_local", "thr_areas", "thr_adaptive")})
    elif f == "wolf":
        out["wolf_roles"] = g["wolf_roles"]
    elif f == "mosaic":
        out.update({k: g[k] for k in ("mos_coverage", "mos_status", "mos_verify", "mos_pairing", "mos_relay", "mos_fade")})
        out["mos_majority"] = bool(g["mos_verify"] and g["mos_majority"])      # majority acts only with verify
    return out


def key(g: dict) -> str:
    """Short name of the expressed design (identical keys = identical behaviour = identical episodes)."""
    r, f = relevant(g), family(g)
    if f in ("coordinator", "two-level", "solitary"):
        return f
    if f == "bee":
        return "bee" if r["bee"] == "standard" else f"bee-{r['bee']}"
    if f == "threshold":
        return f"threshold-l{int(r['thr_local'])}a{int(r['thr_areas'])}d{int(r['thr_adaptive'])}"
    if f == "wolf":
        return "wolf" if r["wolf_roles"] else "wolf-noroles"
    bits = "".join(str(int(r[k])) for k in ("mos_coverage", "mos_status", "mos_verify", "mos_majority", "mos_pairing"))
    return f"mosaic-{bits}-{r['mos_relay'][:3]}-f{r['mos_fade']}"


def _named_genomes() -> dict:
    base = random_genome(random.Random(0))
    for k in BOOL_GENES:
        base[k] = True
    base.update(mos_majority=False, mos_relay="network", mos_fade=0, bee="standard")
    return {
        "coordinator": dict(base, control="central", levels=1),
        "two-level": dict(base, control="central", levels=2),
        "solitary": dict(base, control="self", channel="none"),
        "bee": dict(base, control="self", channel="bee"),
        "threshold2": dict(base, control="self", channel="threshold"),
        "wolf": dict(base, control="self", channel="wolf"),
        "mosaic": dict(base, control="self", channel="mosaic"),
    }


NAMED = _named_genomes()
NAMED_KEY = {name: key(g) for name, g in NAMED.items()}
KEY_NAMED = {v: k for k, v in NAMED_KEY.items()}
NAMED_LABEL = {"coordinator": "coordinator", "two-level": "two-level coordinator", "solitary": "solitary",
               "bee": "bee", "threshold2": "threshold2", "wolf": "wolf", "mosaic": "Mosaic"}
NAMED_DESIGN = {"coordinator": "hierarchy", "two-level": "hierarchy2", "solitary": "solitary", "bee": "bee",
                "threshold2": "threshold2-v2", "wolf": "wolf", "mosaic": "roost-v1"}   # names in the existing code


def label(g_or_key) -> str:
    """Readable name: the named design's label, or the key."""
    k = g_or_key if isinstance(g_or_key, str) else key(g_or_key)
    return NAMED_LABEL[KEY_NAMED[k]] if k in KEY_NAMED else k


def mutate(g: dict, rng: random.Random) -> dict:
    """natureenv/evodesign.py's operator on this genome: categorical genes change with probability 0.2 (control,
    levels, channel) or 0.25 (bee variant), booleans and the relay flip with probability 0.25, the fade moves one level
    with probability 0.35. Every gene mutates, expressed or not."""
    g = dict(g)
    if rng.random() < 0.2:
        g["control"] = "self" if g["control"] == "central" else "central"
    if rng.random() < 0.2:
        g["levels"] = 3 - g["levels"]
    if rng.random() < 0.2:
        g["channel"] = rng.choice([c for c in CHANNELS if c != g["channel"]])
    if rng.random() < 0.25:
        g["bee"] = rng.choice([b for b in BEE_VARIANTS if b != g["bee"]])
    for k in BOOL_GENES:
        if rng.random() < 0.25:
            g[k] = not g[k]
    if rng.random() < 0.25:
        g["mos_relay"] = "contact" if g["mos_relay"] == "network" else "network"
    if rng.random() < 0.35:
        i = FADES.index(g["mos_fade"]) + rng.choice((-1, 1))
        g["mos_fade"] = FADES[min(len(FADES) - 1, max(0, i))]
    return g


def initial_population(rng: random.Random, size: int = 10) -> list:
    """Stratified start: half central genomes (the coordinator and the two-level coordinator at least once each, the
    rest drawn 50/50) and half self-deciding genomes (one per channel, the rest drawn at random); every other gene is
    random. With size 10: five central and five self genomes, one per channel."""
    half = size // 2
    levels = [1, 2] + [rng.choice((1, 2)) for _ in range(half - 2)]
    chans = list(CHANNELS) + [rng.choice(CHANNELS) for _ in range(size - half - len(CHANNELS))]
    pop = [random_genome(rng, control="central", levels=lv) for lv in levels]
    pop += [random_genome(rng, control="self", channel=c) for c in chans[: size - half]]
    rng.shuffle(pop)
    return pop


def mechanisms(g: dict) -> dict:
    """The mechanisms a genome expresses (for the analysis): central control, its levels, the channel and its parts."""
    r, f = relevant(g), family(g)
    out = {"central": f in CENTRAL, "family": f}
    if f == "bee":
        out.update(quorum=r["bee"] != "noquorum", stop=r["bee"] != "nostop", verify=r["bee"] == "verify")
    elif f == "threshold":
        out.update(local=r["thr_local"], areas=r["thr_areas"], adaptive=r["thr_adaptive"])
    elif f == "wolf":
        out.update(roles=r["wolf_roles"])
    elif f == "mosaic":
        out.update(coverage=r["mos_coverage"], status=r["mos_status"], verify=r["mos_verify"],
                   majority=r["mos_majority"], pairing=r["mos_pairing"], relay=r["mos_relay"], fade=r["mos_fade"])
    return out


# ----------------------------------------------------------------------------- Mosaic with the new genes
@dataclass(frozen=True)
class MosaicSpec(RescueSpec):
    relay: str = "network"        # network (the roost) | contact (one hop per tick, direct radio range only)
    fade: int = 0                 # 0 = never; else others' site reports older than this many ticks are not offered


NETWORK_TEXT = ("Drones pass their records to every drone connected to them by radio, directly or through other drones, "
                "so the records do not depend on the base station.")
CONTACT_TEXT = ("Each tick, drones pass their records only to the drones within radio range of them, not through other "
                "drones or the base station, so news travels from drone to drone, one hop per tick, and does not "
                "depend on the base station.")


def fade_text(f: int) -> str:
    return (f" Reports passed on by other drones fade: a site reported by others is no longer offered once its newest "
            f"report is more than {f} ticks old.")


class _Mosaic:
    """Mixin for RoostRescue (and its span clone): contact relay and fading reports. It reads no map geometry."""

    def system(self, d) -> str:
        s = super().system(d)
        if self.spec.relay == "contact":
            if NETWORK_TEXT not in s:
                raise AssertionError("roost text not found")
            s = s.replace(NETWORK_TEXT, CONTACT_TEXT)
        if self.spec.fade:
            s += fade_text(self.spec.fade)
        return s

    def channels(self, t: int):
        if self.spec.relay != "contact":
            return super().channels(t)
        comp = self.comp
        self.comp = {k: ("solo", k) for k in comp}           # RoostRescue.channels then merges no group
        try:
            super().channels(t)
        finally:
            self.comp = comp
        alive = [d for d in self.drones if d.alive]
        snap = {d.aid: (self.store[d.aid], self.heard[d.aid], d.seen.copy() if self.spec.coverage else None)
                for d in alive}
        r = self.cfg.comms
        for d in alive:
            nb = [o for o in alive if o is not d and eucl(d.pos, o.pos) <= r]
            if not nb:
                continue
            self.counts["roost_merges"] += 1
            st = {sid: dict(obs) for sid, obs in snap[d.aid][0].items()}
            hd = dict(snap[d.aid][1])
            for o in nb:
                for sid, obs in snap[o.aid][0].items():
                    m = st.setdefault(sid, {})
                    for oa, v in obs.items():
                        if oa not in m or v[2] > m[oa][2]:
                            m[oa] = v
                for oa, v in snap[o.aid][1].items():
                    if oa not in hd or v[0] > hd[oa][0]:
                        hd[oa] = v
                if snap[o.aid][2] is not None:
                    np.maximum(d.seen, snap[o.aid][2], out=d.seen)
            self.store[d.aid] = st
            self.heard[d.aid] = hd

    def options(self, d, t: int):
        opts, text = super().options(d, t)
        if not self.spec.fade:
            return opts, text
        out = []
        for o in opts:
            if o[0] == "site" and o[1][2] == "roost":
                new, _, _ = self.site_state(d, o[1][0])
                if new is not None and t - new[2] > self.spec.fade:
                    self.counts["mosaic_faded"] = self.counts.get("mosaic_faded", 0) + 1
                    continue
            out.append(o)
        return out, text


class MosaicRescue(_Mosaic, RoostRescue):
    pass


# ----------------------------------------------------------------------------- the wolf in the D-district world
class _SpanWolf:
    """Wolf pairs on the span world. rescueenv/span.py refuses the wolf at more than one district only because it was
    not part of that study; nothing in its channel depends on the map. The standard options mark the search area the
    pack-mate is searching before the span world maps the 16 areas to the drone's district (which rewrites the label),
    so the note is added again for the district's areas."""

    def __init__(self, cfg, org, engine, seed):
        super().__init__(cfg, dataclasses.replace(org, kind="solitary"), engine, seed)
        self.org = org

    def options(self, d, t: int):
        opts, text = super().options(d, t)
        if self.geo.D == 1:
            return opts, text
        m = self.drones[d.aid ^ 1] if (d.aid ^ 1) < len(self.drones) else None
        if m is None or not self.same_net(d, m) or not (m.task and m.task["kind"] == "search"):
            return opts, text
        out = []
        for kind, payload, lab in opts:
            if kind == "search" and payload == m.task["area"]:
                lab = lab[:-1] + "; your pack-mate is searching it)"
            out.append((kind, payload, lab))
        return out, text


@functools.lru_cache(maxsize=None)
def span_classes(D: int) -> SimpleNamespace:
    C = _span.classes(D)
    return SimpleNamespace(C=C, Wolf=type("SpanWolf", (_SpanWolf, C.Rescue), {}),
                           Mosaic=type("SpanMosaic", (_Mosaic, C.Roost), {}))


# ----------------------------------------------------------------------------- building an episode
def org_and_spec(g: dict):
    """(class family, org, spec) of a genome; named designs use the existing objects."""
    f, r = family(g), relevant(g)
    if f == "coordinator":
        return f, ORGS["hierarchy"], None
    if f == "two-level":
        return f, _realtime.ORGS["hierarchy2"], None
    if f == "solitary":
        return f, ORGS["solitary"], None
    if f == "bee":
        return f, ORGS[BEE_ORG[r["bee"]]], None
    if f == "wolf":
        return f, ORGS["wolf" if r["wolf_roles"] else "wolf-noroles"], None
    if f == "threshold":
        if r["thr_local"] and r["thr_areas"] and r["thr_adaptive"]:
            return f, FIX_ORGS["threshold2-v2"], FIX_VERSIONS["threshold2-v2"]
        spec = RescueFixSpec("threshold", local=r["thr_local"], area_stimulus=r["thr_areas"])
        return f, RescueOrg(key(g), "threshold", adaptive=r["thr_adaptive"]), spec
    spec = MosaicSpec(coverage=r["mos_coverage"], status=r["mos_status"], verify=r["mos_verify"],
                      pairing=r["mos_pairing"], majority=r["mos_majority"], relay=r["mos_relay"], fade=r["mos_fade"])
    if key(g) == NAMED_KEY["mosaic"]:
        return f, ROOST_ORGS["roost-v1"], ROOST_VERSIONS["roost-v1"]
    return f, RescueOrg(key(g), "roost"), spec


def make(regime: str, g: dict, engine, seed: int):
    """The mission of a regime run by a genome's design."""
    cfg = regime_config(regime)
    f, org, spec = org_and_spec(g)
    plain_roost = not (isinstance(spec, MosaicSpec) and (spec.relay != "network" or spec.fade))
    if REGIMES[regime].kind == "std":
        if f == "two-level":
            return _realtime.RealRescue(cfg, org, engine, seed)
        if f == "threshold":
            return FixRescue(cfg, org, engine, seed, spec)
        if f == "mosaic":
            if plain_roost:
                return RoostRescue(cfg, org, engine, seed, _plain(spec))
            return MosaicRescue(cfg, org, engine, seed, spec)
        return RescueMission(cfg, org, engine, seed)
    S = span_classes(cfg.districts)
    if f == "two-level":
        return S.C.Real(cfg, org, engine, seed)
    if f == "threshold":
        return S.C.Fix(cfg, org, engine, seed, spec)
    if f == "mosaic":
        if plain_roost:
            return S.C.Roost(cfg, org, engine, seed, _plain(spec))
        return S.Mosaic(cfg, org, engine, seed, spec)
    if f == "wolf":
        return S.Wolf(cfg, org, engine, seed)
    return S.C.Rescue(cfg, org, engine, seed)


def _plain(spec):
    """A Mosaic spec without the new genes as the roost's own RescueSpec (identical behaviour and text)."""
    if not isinstance(spec, MosaicSpec):
        return spec
    return RescueSpec(coverage=spec.coverage, status=spec.status, verify=spec.verify, pairing=spec.pairing,
                      status_ticks=spec.status_ticks, majority=spec.majority)


def make_named(regime: str, name: str, engine, seed: int):
    """A named design built through the existing code path of its study (the reference for tests/test_evo_regimes.py)."""
    from .fixes import make as fix_make
    from .missions import make as std_make
    from .roost import make as roost_make
    design = NAMED_DESIGN[name]
    R = REGIMES[regime]
    if R.kind == "span":
        return _span.make(R.world, R.n, design, engine, seed) if name != "wolf" else make(regime, NAMED[name], engine, seed)
    if design in ("hierarchy", "solitary", "bee", "wolf"):
        return std_make(R.mission, ORGS[design], engine, seed)
    if design == "hierarchy2":
        return _realtime.make(R.mission, design, engine, seed)
    if design == "threshold2-v2":
        return fix_make(R.mission, design, engine, seed)
    return roost_make(R.mission, design, engine, seed)


# ----------------------------------------------------------------------------- seeds, selection
HELDOUT_SEEDS = {"R0": list(range(200, 210)), "R1": list(range(200, 205)), "R2": list(range(200, 210))}
TRAIN_SEEDS_PER_GEN = {"R0": 5, "R1": 1, "R2": 5}       # R1: one 64-drone world is eight district worlds
POP, GENERATIONS, LINES = 10, 5, (0, 1)


def train_seeds(regime: str, line: int, gen: int, k: int = None) -> list:
    """Fresh training seeds for each generation of each line (1000-9999; never a held-out seed)."""
    k = TRAIN_SEEDS_PER_GEN[regime] if k is None else k
    out, i = [], 0
    while len(out) < k:
        s = 1000 + stable_seed("evo-regimes-seed", regime, line, gen, i) % 9000
        if s not in out:
            out.append(s)
        i += 1
    return out


def rank(pop: list, scores: list, effs: list) -> list:
    """Indices by mean fraction rescued over the generation's seeds; ties by efficiency (mean fraction rescued over the
    60 ticks), then by position (survivors first)."""
    return sorted(range(len(pop)), key=lambda i: (-round(scores[i], 9), -round(effs[i], 9), i))


def next_generation(pop: list, order: list, rng: random.Random) -> list:
    """natureenv/evodesign.py: the best half survives; the other half are mutants of parents picked by binary
    tournament on rank."""
    size = len(pop)
    parents = [pop[i] for i in order[: size // 2]]
    children = []
    while len(children) < size - len(parents):
        a, b = rng.sample(range(len(parents)), 2)
        children.append(mutate(parents[min(a, b)], rng))
    return parents + children


def line_rng(regime: str, line: int) -> random.Random:
    return random.Random(stable_seed("evo-regimes", regime, line))
