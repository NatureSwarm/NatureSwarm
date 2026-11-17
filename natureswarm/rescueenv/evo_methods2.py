"""Round 2 of the search-methods study: harder regimes and a metapopulation colony evolver.

Protocol: registrations/evo_dev_protocol2.md (development, then a frozen method); confirmation pre-registration
registrations/prereg_evo_methods2.md. Runner: scripts/nc_evo_methods2_run.py; analysis: scripts/nc_evo_methods2.py;
tests: tests/test_evo_methods2.py. Round 1 (rescueenv/evo_methods.py) is used unchanged: this module adds its regimes
to that module's dictionaries at import (new keys only, as rescueenv/evo_span.py did for the evolution module), runs
the round-1 baselines D and E through their own, fingerprinted code, and adds a second engine.

Regimes (the genome of rescueenv/evo_regimes.py, Gemini 2.5 Flash-Lite teams):
  H1  coupled districts, simple world, 32 drones in 4 districts, c = 0.75 (rescueenv/coupled.py; one hotspot district
      receives three quarters of each donor district's victims)
  H2  16 drones in the standard world with combined failures: the base station silent from tick 15 to 44, radios
      reaching 3 cells, 2 drones with faulty sensors and 6 phantom sites (rescueenv/mission.py RescueConfig)
  H3  coupled districts, complex world (two ignitions, fast fire, half of the victims trapped, a late group), 32
      drones, c = 0.75
  X   transfer (confirmation only): 8 drones in the rescue-wildfire world (two ignitions, fast fire) with the base
      station silent from tick 15 to 44
Fitness as round 1: the mean fraction rescued over a generation's training seeds (H1, H3: 1 seed; H2: 3; X: 5), ties
by efficiency, then slot; 5 generations of 10 evaluations per line (deme).

The metapopulation colony evolver (run_meta): the regimes of a phase are demes evolving in parallel with the same
budget each; every generation each deme receives migrants, the best genomes of the next deme in a fixed ring (H1 ->
H2 -> H3 (-> X) -> H1), in offspring slots. Operators of the offspring slots: design (the round-1 designer prompt,
with the survivors' episode diagnostics), design_niche (the designer also reads the deme's map of niches, who decides x
how far information travels x prompt size, and must fill empty or weak organizations), cultural (a directed mutation
written from a parent's diagnostics), recombine (module crossover), mutate, migrant. Adaptive operator selection
(ProbMatch of round 1) with survival credit: an offspring earns 1 when it ranks in the surviving half of its deme's next
generation, else 0; credits are pooled over the demes of a line. Survival: half (the best half) or lifecycle (the best
b bud and survive, the lowest go extinct; winner by lifetime fitness).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor


from natureswarm.natureenv.common import stable_seed

from . import evo_methods as M
from . import evo_regimes as E
from .mission import RescueConfig, RescueMission
from .missions import ALL_MISSIONS

# ----------------------------------------------------------------------------- regimes
DEV_REGIMES = ["H1", "H2", "H3"]
TRANSFER = "X"
ALL_REGIMES = DEV_REGIMES + [TRANSFER]
RING = {"dev2": DEV_REGIMES, "conf2": ALL_REGIMES, "fp2": ALL_REGIMES}
SEEDS_PER_GEN = {"H1": 1, "H2": 3, "H3": 1, "X": 5}
DEV_EVAL_SEEDS = {"H1": list(range(500, 505)), "H2": list(range(500, 510)), "H3": list(range(500, 505))}
HELDOUT_SEEDS = {"H1": list(range(200, 205)), "H2": list(range(200, 210)), "H3": list(range(200, 205)),
                 "X": list(range(200, 210))}
TRAIN_RANGE = {"dev2": (40000, 50000), "conf2": (50000, 60000), "fp2": (60000, 70000)}
RLABEL = {"H1": "H1 coupled districts, simple world (32 drones, c = 0.75)",
          "H2": "H2 combined failures (16 drones; base silent, 3-cell radios, phantoms)",
          "H3": "H3 coupled districts, complex world (32 drones, c = 0.75)",
          "X": "X wildfire with the base silent (8 drones; transfer)"}
COUPLED = {"H1": ("simple", 32, 0.75), "H3": ("complex", 32, 0.75)}
STD = {
    "H2": RescueConfig("h2-combined-16", "robust", world="rescue-clustered", n_drones=16, base_down=(15, 45), comms=3.0,
                       faulty=2, phantoms=6),
    "X": dataclasses.replace(ALL_MISSIONS["rescue-wildfire"], name="x-wildfire-basefail-8", family="robust",
                             world="rescue-wildfire", base_down=(15, 45)),
}
REGIME_TEXT = {
    "H1": "This world: 32 drones in an area of 70 by 70 cells divided into 4 districts of 35 by 35 cells, each with its "
          "own base station and 8 drones at the start, but the victims are unevenly spread: one hotspot district "
          "receives three quarters of the victims of each of the other three districts (72 victims in all), so most "
          "drones must leave their own district to help. The base station network reaches every drone, so "
          "coordinators hear and can order every drone.",
    "H2": "This world: 16 drones and one base station in the middle of a 35-by-35-cell area, with three failures at "
          "once: radios reach only 3 cells (drones relay for each other, but a drone hears only what is within 3 "
          "cells of it or relayed hop by hop through drones that close); the base station fails from tick 15 to "
          "tick 44 (it relays, stores and posts nothing; drones can still recharge there); and 2 of the 16 drones "
          "have faulty sensors that report trapped victims at 6 phantom sites where there is nobody, which every "
          "other drone's sensor shows as empty.",
    "H3": "This world: 32 drones in an area of 70 by 70 cells divided into 4 districts of 35 by 35 cells, each with its "
          "own base station and 8 drones at the start. It is a harder world: two fires start and spread fast, half "
          "of the victims are trapped under rubble, and a group of 6 victims appears unannounced at tick 25 in an "
          "inner area of every district (96 victims in all); and the victims are unevenly spread: one hotspot "
          "district receives three quarters of the victims of each of the other three districts, so most drones must "
          "leave their own district to help. The base station network reaches every drone, so coordinators hear and "
          "can order every drone.",
    "X": "This world: 8 drones and one base station in the middle of a 35-by-35-cell area; two fires start and spread "
         "fast, so victims must be reached early; and the base station fails from tick 15 to tick 44 (it relays, "
         "stores and posts nothing; drones can still recharge there).",
}
TOKEN_EDGES = {"H1": M.TOKEN_EDGES["R1"], "H3": M.TOKEN_EDGES["R1"], "H2": M.TOKEN_EDGES["R2"], "X": M.TOKEN_EDGES["R0"]}

# the round-1 module's dictionaries gain these keys (no existing key changes; its fingerprints stay as registered)
for _d, _src in ((M.REGIME_TEXT, REGIME_TEXT), (M.SEEDS_PER_GEN, SEEDS_PER_GEN), (M.TOKEN_EDGES, TOKEN_EDGES),
                 (M.RLABEL, RLABEL), (M.HELDOUT_SEEDS, HELDOUT_SEEDS), (M.DEV_EVAL_SEEDS, DEV_EVAL_SEEDS),
                 (M.TRAIN_RANGE, TRAIN_RANGE)):
    for _k, _v in _src.items():
        _d.setdefault(_k, _v)


def regime_config(regime: str):
    if regime in COUPLED:
        from . import coupled as CPL
        return CPL.coupled_config(*COUPLED[regime])
    return STD[regime]


def make(regime: str, g: dict, engine, seed: int):
    """The mission of a regime run by a genome's design: H1 and H3 through the coupled study's classes (as the
    round-1 transfer regime, at 4 districts); H2 and X through the standard classes of rescueenv/evo_regimes.py make
    with the regime's RescueConfig."""
    cfg = regime_config(regime)
    f, org, spec = E.org_and_spec(g)
    plain_roost = not (isinstance(spec, E.MosaicSpec) and (spec.relay != "network" or spec.fade))
    if regime in COUPLED:
        from . import coupled as CPL
        S = E.span_classes(cfg.districts)
        if f == "two-level":
            return CPL.coupled_class(S.C.Real)(cfg, org, engine, seed)
        if f == "threshold":
            return CPL.coupled_class(S.C.Fix)(cfg, org, engine, seed, spec)
        if f == "mosaic":
            if plain_roost:
                return CPL.coupled_class(S.C.Roost)(cfg, org, engine, seed, E._plain(spec))
            return CPL.coupled_class(S.Mosaic)(cfg, org, engine, seed, spec)
        if f == "wolf":
            return CPL.coupled_class(S.Wolf)(cfg, org, engine, seed)
        return CPL.coupled_class(S.C.Rescue)(cfg, org, engine, seed)
    from . import realtime as _realtime
    from .fixes import FixRescue
    from .roost import RoostRescue
    if f == "two-level":
        return _realtime.RealRescue(cfg, org, engine, seed)
    if f == "threshold":
        return FixRescue(cfg, org, engine, seed, spec)
    if f == "mosaic":
        if plain_roost:
            return RoostRescue(cfg, org, engine, seed, E._plain(spec))
        return E.MosaicRescue(cfg, org, engine, seed, spec)
    return RescueMission(cfg, org, engine, seed)


def train_seeds(phase: str, regime: str, line: int, gen: int) -> list:
    """Fresh training seeds per phase, regime, line and generation (development 40000-49999, confirmation
    50000-59999; the fingerprints' synthetic world 60000-69999)."""
    lo, hi = TRAIN_RANGE[phase]
    out, i = [], 0
    while len(out) < SEEDS_PER_GEN[regime]:
        s = lo + stable_seed("evo-methods2-seed", phase, regime, line, gen, i) % (hi - lo)
        if s not in out:
            out.append(s)
        i += 1
    return out


def initial(phase: str, regime: str, line: int) -> list:
    return E.initial_population(random.Random(stable_seed("evo-methods2-init", phase, regime, line)), M.POP)


def method_rng(phase: str, method: str, regime: str, line: int) -> random.Random:
    return random.Random(stable_seed("evo-methods2-rng", phase, method, regime, line))


# ----------------------------------------------------------------------------- the niche-filling designer prompt
ORG_LABEL = {("central", "network"): "a coordinator decides; the base network carries every report",
             ("decentralized", "local"): "every drone decides; information stays local (solitary drones, wolf pairs)",
             ("decentralized", "neighbour"): "every drone decides; records pass only between drones in radio range "
                                             "(Mosaic with contact relay)",
             ("decentralized", "network"): "every drone decides; information travels over the whole radio network "
                                           "(bee advertisements, threshold stimuli, Mosaic with network relay)"}
ORG_ORDER = list(ORG_LABEL)
WEAK_GAP = 0.05


def niche_table(hist: dict) -> dict:
    """Best evaluation per organization (who decides, reach) of the line's evaluations; None when empty."""
    best = {o: None for o in ORG_ORDER}
    for e in hist["evals"]:
        g = e["genome"]
        o = ("central" if E.is_central(g) else "decentralized", M.reach(g))
        if best[o] is None or (e["fitness"], e["eff"]) > (best[o]["fitness"], best[o]["eff"]):
            best[o] = e
    return best


def niche_block(hist: dict, n: int) -> tuple:
    """The niche section of the designer prompt and the number of designs it asks for in empty or weak organizations."""
    best = niche_table(hist)
    top = max((v["fitness"] for v in best.values() if v is not None), default=0.0)
    rows, targets = [], []
    for o in ORG_ORDER:
        v = best[o]
        if v is None:
            rows.append(f"- {ORG_LABEL[o]}: EMPTY (no design of this kind tested yet)")
            targets.append(o)
        elif v["fitness"] < top - WEAK_GAP:
            rows.append(f"- {ORG_LABEL[o]}: WEAK (best so far {compact_(v)} at {v['fitness']:.3f})")
            targets.append(o)
        else:
            rows.append(f"- {ORG_LABEL[o]}: best so far {compact_(v)} at {v['fitness']:.3f}")
    k = min(n, len(targets))
    text = ("NICHES\nThe search keeps a map of the designs tested so far by organization: who decides and how far "
            "information travels. Best training fitness so far in this world:\n" + "\n".join(rows))
    if k:
        text += (f"\nAt least {k} of your {n} design(s) must belong to the organization(s) marked EMPTY or WEAK, so "
                 f"that every kind of organization is tested on this world; make them as strong as you can.")
    return text, k


def compact_(e: dict) -> str:
    return M.compact(e["genome"])


def design_prompt2(hist, regime, gen, survivors, n, rule, pv, diags, niche: bool) -> tuple:
    p = M.design_prompt(hist, regime, gen, survivors, n, rule, pv, diags)
    if not niche:
        return p, 0
    block, k = niche_block(hist, n)
    assert "\n\nYOUR JOB\n" in p
    return p.replace("\n\nYOUR JOB\n", "\n\n" + block + "\n\nYOUR JOB\n"), k


# ----------------------------------------------------------------------------- the metapopulation engine
BASE2 = {
    "survival": "half",         # half | lifecycle | none (archive islands, E's bookkeeping)
    "b": 5,                     # lifecycle: colonies that bud (and survive) per generation
    "parents": "tournament",    # tournament | budders | softmax (archive) | niche
    "tau": 0.05,
    "two_parent_p": 0.5,
    "ops": {"design": 1.0},     # design | design_niche | llm_child | cultural | recombine | mutate | migrant
    "aos": None,                # {"alpha": .., "p_min": ..}: probability matching with survival credit, pooled per line
    "migration": 1,             # migrant slots per deme per generation (fixed; 0 = none); with AOS the migrant
                                # operator's share is adaptive and this is its minimum
    "winner": "final",          # final | lifetime | best
    "reask": 2,
    "prompts": "p2",
}
VERSIONS2 = {}                  # colony2 versions (development; old versions are never changed)

# round 1 (2026-11-05, after phase 1): the strongest baseline is D, the LLM designer (J 0.785 against E's 0.778).
# Each version adds one family of mechanisms to the previous one, on D's bookkeeping (the best half survives and is
# re-evaluated; the designer reads the survivors' episode diagnostics, prompt version p2).
VERSIONS2["colony2-v1"] = dict(survival="half", parents="tournament", ops={"design": 1.0}, migration=1, winner="final")
#   the metapopulation: one of the five offspring slots of each deme takes a migrant, the best genome of the next
#   deme in the ring that is new to the receiver; the other four are designer proposals
VERSIONS2["colony2-v2"] = dict(VERSIONS2["colony2-v1"], ops={"design_niche": 1.0})
#   v1 with the niche-filling designer: it reads the deme's niche map and must fill empty or weak organizations
VERSIONS2["colony2-v3"] = dict(VERSIONS2["colony2-v2"],
                              ops={"design_niche": 0.5, "cultural": 0.2, "recombine": 0.15, "mutate": 0.05, "migrant": 0.1},
                              aos={"alpha": 0.3, "p_min": 0.05})
#   v2 with the adaptive operator mix (probability matching with survival credit, pooled over the demes) over the
#   niche designer, cultural directed mutations, module recombination, mutation and extra migrants
VERSIONS2["colony2-v4"] = dict(VERSIONS2["colony2-v3"], survival="lifecycle", b=5, parents="budders", winner="lifetime")
#   v3 with the colony life cycle: the five colonies above the median bud one daughter each and survive, the five
#   below go extinct; the winner is the colony with the best lifetime fitness

# round 2 of versions (2026-11-05, 23:47 UTC): v3 was best (the adaptive mix moved weight from the niche designer to
# migrants and directed mutations); forced niche filling cost H3 in v2, and the life cycle's lifetime winner hurt in v4
VERSIONS2["colony2-v5"] = dict(VERSIONS2["colony2-v3"],
                              ops={"design": 0.5, "cultural": 0.2, "recombine": 0.15, "mutate": 0.05, "migrant": 0.1})
#   v3 with the plain designer (it reads the survivors' diagnostics but is not asked to fill niches)

# round 3 of versions (2026-11-05, 23:57 UTC): the last version allowed (limit 6)
VERSIONS2["colony2-v6"] = dict(VERSIONS2["colony2-v5"], migration=2)
#   v5 with two guaranteed migrant slots per deme and generation (the adaptive mix again raised the migrants' share,
#   and migrants from H1 won H3 in v1, v3 and v5)


class Deme:
    def __init__(self, regime, ctx, hist, cfg, rng):
        self.regime, self.ctx, self.hist, self.cfg, self.rng = regime, ctx, hist, cfg, rng
        self.members = [{"genome": g, "deme": 0, "origin": {"op": "init"}} for g in ctx.initial()]
        self.archive, self.elites, self.evs, self.ranked, self.survivors = [], {}, [], [], []

    def evaluate(self, gen):
        self.evs = M.evaluate(self.ctx, self.hist, self.members, gen)
        self.archive += self.evs
        for e in self.evs:
            if e["niche"] is not None:
                nk = tuple(e["niche"])
                if nk not in self.elites or e["fitness"] > self.elites[nk]["fitness"]:
                    self.elites[nk] = e
        self.ranked = M.rank_evals(self.evs)
        size = len(self.evs)
        n_surv = {"half": size // 2, "lifecycle": size - self.cfg["b"], "none": 0}[self.cfg["survival"]]
        self.survivors = self.ranked[:n_surv]
        return self.evs

    def credits(self) -> dict:
        """Survival credit of this generation's offspring: 1 in the surviving half (by rank), else 0."""
        top = {e["i"] for e in self.ranked[: len(self.evs) // 2]}
        out = {}
        for e in self.evs:
            op = e["origin"].get("planned", e["origin"].get("op"))
            if op in (None, "init", "survivor", "reeval"):
                continue
            out.setdefault(op, []).append(1.0 if e["i"] in top else 0.0)
        return out

    def pick_parents(self, k: int, op: str) -> list:
        cfg, rng = self.cfg, self.rng
        pool = self.survivors or self.ranked
        if cfg["parents"] == "softmax" or cfg["survival"] == "none":
            return M._softmax_pick(self.archive, k, cfg["tau"], rng)
        if cfg["parents"] == "budders":
            bud = self.ranked[: cfg["b"]]
            return [bud[j % len(bud)] for j in range(k)]
        if cfg["parents"] == "niche" and self.elites:
            el = [self.elites[n] for n in sorted(self.elites)]
            return [el[rng.randrange(len(el))] for _ in range(k)]
        ps = []
        for _ in range(k):
            rest = [e for e in pool if e not in ps] or pool
            if len(rest) == 1:
                ps.append(rest[0])
                continue
            a, b = rng.sample(range(len(rest)), 2)
            ps.append(rest[min(a, b)])
        return ps


def run_meta(ctxs: dict, hists: dict, cfg: dict, ring: list = None) -> dict:
    """The metapopulation: one deme per regime of `ctxs` (in ring order), each with the budget of a line. Every
    generation: evaluate every deme (in parallel); credit the operators (AOS); plan each deme's offspring slots
    (survivors by the survival rule; migrant slots first, then operators drawn from the mix); migrants come from the
    next deme in the ring (its best genomes of this generation that are new to the receiver); designer and cultural
    calls run in parallel over the demes; invalid or duplicate proposals are re-asked, then filled by mutation."""
    cfg = dict(BASE2, **cfg)
    ring = ring or [r for r in ALL_REGIMES if r in ctxs]
    demes = {}
    for r in ring:
        hists[r]["config"] = cfg
        demes[r] = Deme(r, ctxs[r], hists[r], cfg, ctxs[r].rng(hists[r]["method"]))
    aos = M.ProbMatch(cfg["ops"], **cfg["aos"]) if cfg.get("aos") else None
    G = M.GENERATIONS
    for gen in range(G):
        with ThreadPoolExecutor(max_workers=len(ring)) as ex:
            list(ex.map(lambda r: demes[r].evaluate(gen), ring))
        if aos is not None and gen > 0:
            cr = {}
            for r in ring:
                for op, cs in demes[r].credits().items():
                    cr.setdefault(op, []).extend(cs)
            aos.update(cr)
            for r in ring:
                hists[r]["events"].append({"kind": "aos", "gen": gen, "credits": cr, "probs": aos.probs()})
        if gen == G - 1:
            break
        mix = aos.probs() if aos is not None else {k: v for k, v in cfg["ops"].items() if v > 0}
        plans = {r: _plan(demes[r], mix, cfg) for r in ring}
        # migrants: the next deme in the ring supplies its best genomes of this generation that are new to the receiver
        for i, r in enumerate(ring):
            src = demes[ring[(i + 1) % len(ring)]] if len(ring) > 1 else None
            taken = {e["key"] for e in demes[r].survivors} | {e["key"] for e in demes[r].hist["evals"]}
            cands = [e for e in (src.ranked if src else []) if e["key"] not in taken]
            for slot in plans[r]:
                if slot["op"] != "migrant":
                    continue
                if cands:
                    e = cands.pop(0)
                    slot["genome"] = e["genome"]
                    slot["origin"] = {"op": "migrant", "planned": "migrant", "from": src.regime, "parents": [e["i"]]}
                    hists[r]["events"].append({"kind": "migrate", "gen": gen + 1, "from": src.regime, "eval": e["i"],
                                               "key": e["key"]})
                else:                                                    # nothing new to take: a plain mutation
                    ps = demes[r].pick_parents(1, "mutate")
                    slot.update(op="mutate", parents=ps)
                    slot["origin"] = {"op": "mutate", "planned": "migrant", "parents": [p["i"] for p in ps],
                                      "fallback": True}
                    slot["genome"] = E.mutate(ps[0]["genome"], demes[r].rng)
        with ThreadPoolExecutor(max_workers=len(ring)) as ex:
            children = dict(zip(ring, ex.map(lambda r: _resolve(demes[r], plans[r], gen + 1, cfg), ring)))
        for r in ring:
            d = demes[r]
            d.members = ([{"genome": e["genome"], "deme": 0, "origin": {"op": "survivor", "of": e["i"]}} for e in d.survivors]
                         + children[r])
    for r in ring:
        M.finish(hists[r], cfg["winner"])
    return hists


def _plan(d: Deme, mix: dict, cfg: dict) -> list:
    size = len(d.evs)
    n_off = size - len(d.survivors)
    slots = []
    forced = min(cfg["migration"], n_off) if len(d.ctx.ring) > 1 else 0
    for j in range(n_off):
        if j < forced:
            slots.append({"op": "migrant", "parents": []})
            continue
        op = M._choose(mix, d.rng)
        if op == "migrant" and len(d.ctx.ring) <= 1:
            op = "mutate"
        two = op == "recombine" or (op == "llm_child" and d.rng.random() < cfg["two_parent_p"])
        ps = d.pick_parents(2 if two else 1, op) if op != "migrant" else []
        if op == "recombine" and len(ps) < 2:
            op = "mutate"
        slots.append({"op": op, "parents": ps})
    return slots


def _resolve(d: Deme, plan: list, gen: int, cfg: dict) -> list:
    ctx, hist, regime, rule, pv, rng = d.ctx, d.hist, d.regime, cfg["winner"], cfg["prompts"], d.rng
    diags = {i: dg for (g_, i), dg in ctx.diag_cache.items()}
    jobs = {}
    design_idx = [i for i, s in enumerate(plan) if s["op"] in ("design", "design_niche")]
    if design_idx:
        niche = any(plan[i]["op"] == "design_niche" for i in design_idx)
        surv = d.survivors or d.ranked[: M.POP // 2]
        prompt, k = design_prompt2(hist, regime, gen, surv, len(design_idx), rule, pv, diags, niche)
        jobs["design"] = ("design", prompt)
        hist["events"].append({"kind": "niche_request", "gen": gen, "asked": len(design_idx), "niche_slots": k})
    for i, s in enumerate(plan):
        if s["op"] == "llm_child":
            jobs[i] = ("child", M.child_prompt(s["parents"], regime, rule, pv, diags))
        elif s["op"] == "cultural":
            p = s["parents"][0]
            jobs[i] = ("cultural", M.cultural_prompt(p, ctx.diag_cache.get((p["gen"], p["i"])) or {}, regime, rule, pv))
    first = ctx.ask_many(jobs, gen, attempt=0) if jobs else {}
    taken = {e["key"] for e in hist["evals"]}
    now = set()
    out = [None] * len(plan)
    for i, s in enumerate(plan):
        if s["op"] == "migrant" or "genome" in s:
            out[i] = {"genome": s["genome"], "deme": 0, "origin": s["origin"]}
            now.add(E.key(s["genome"]))
        elif s["op"] == "mutate":
            g = E.mutate(s["parents"][0]["genome"], rng)
            out[i] = {"genome": g, "deme": 0, "origin": {"op": "mutate", "planned": "mutate", "parents": [p["i"] for p in s["parents"]]}}
            now.add(E.key(g))
        elif s["op"] == "recombine":
            g, took = M.recombine(s["parents"][0]["genome"], s["parents"][1]["genome"], rng)
            out[i] = {"genome": g, "deme": 0, "origin": {"op": "recombine", "planned": "recombine",
                                                         "parents": [p["i"] for p in s["parents"]], "modules_from_second": took}}
            now.add(E.key(g))
    for i, s in enumerate(plan):
        if s["op"] in ("llm_child", "cultural"):
            gs, log = M._ask_until(ctx, (jobs[i][0], jobs[i][1], 1), first[i], 1, gen, cfg["reask"], taken | now)
            o = {"op": s["op"], "planned": s["op"], "parents": [p["i"] for p in s["parents"]], "calls": log["calls"]}
            if gs:
                g = gs[0]
            else:
                g = E.mutate(s["parents"][0]["genome"], rng)
                o["op"], o["fallback"] = "mutate", True
            hist["events"].append(dict(log, kind=s["op"], gen=gen, slot=i, filled=0 if gs else 1))
            now.add(E.key(g))
            out[i] = {"genome": g, "deme": 0, "origin": o}
    if design_idx:
        gs, log = M._ask_until(ctx, ("design", jobs["design"][1], len(design_idx)), first["design"], len(design_idx),
                               gen, cfg["reask"], taken | now)
        hist["events"].append(dict(log, kind="design", gen=gen, slots=design_idx, filled=len(design_idx) - len(gs)))
        for n, i in enumerate(design_idx):
            op = plan[i]["op"]
            o = {"op": op, "planned": op, "parents": [p["i"] for p in plan[i]["parents"]], "calls": log["calls"]}
            if n < len(gs):
                g = gs[n]
            else:
                ps = d.pick_parents(1, "mutate")
                g = E.mutate(ps[0]["genome"], rng)
                o["op"], o["fallback"], o["parents"] = "mutate", True, [p["i"] for p in ps]
            now.add(E.key(g))
            out[i] = {"genome": g, "deme": 0, "origin": o}
    return out


def run_method2(name: str, ctxs: dict, hists: dict) -> dict:
    """A round-2 method on the regimes of `ctxs`: a round-1 baseline (A, B, C, D, E; one regime at a time, their own
    code) or a colony2 version (the metapopulation over all of them)."""
    if name in M.BASELINES:
        for r, ctx in ctxs.items():
            M.run_method(name, ctx, hists[r])
        return hists
    return run_meta(ctxs, hists, VERSIONS2[name])


def uses_llm2(name: str) -> bool:
    if name in M.BASELINES:
        return M.uses_llm(name)
    ops = dict(BASE2, **VERSIONS2[name])["ops"]
    return any(ops.get(k, 0) > 0 for k in ("design", "design_niche", "llm_child", "cultural"))


# ----------------------------------------------------------------------------- fingerprints (synthetic world)
def fp_ctxs(regimes, line, model, method):
    out = {}
    for r in regimes:
        ctx = M.fingerprint_ctx(r, line, model, method)
        ctx.phase = "fp2"
        ctx.seeds = (lambda gen, _r=r, _l=line: train_seeds("fp2", _r, _l, gen))
        ctx.initial = (lambda _r=r, _l=line: initial("fp2", _r, _l))
        ctx.rng = (lambda name, _r=r, _l=line: method_rng("fp2", name, _r, _l))
        ctx.ring = list(regimes)
        out[r] = ctx
    return out


def fingerprint2(method: str, lines=(0, 1)) -> str:
    rows = []
    for regimes in (DEV_REGIMES, ALL_REGIMES):
        for ln in lines:
            model = M.ScriptedModel()
            ctxs = fp_ctxs(regimes, ln, model, method)
            hists = {r: M.new_history(method, r, ln, "fp2") for r in regimes}
            run_method2(method, ctxs, hists)
            for r in regimes:
                h = hists[r]
                rows.append([r, ln, [[e["gen"], e["slot"], e["key"], e["origin"].get("op")] for e in h["evals"]],
                             h["winner"]["key"]])
            rows.append(sorted(model.prompts))          # demes ask the operator in parallel: order-free
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
