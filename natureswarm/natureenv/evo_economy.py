"""Round 4 of the search-methods study: search methods on the colony economy (natureenv/economy.py).

Protocol: registrations/evo_dev_protocol4.md. Runner: scripts/nc_evo_economy_run.py; tests:
tests/test_evo_economy.py. No I/O here: a line gets a context (ctx) that runs episodes and asks the operator model.

Horizon manipulation: the same world and genome; the fitness a search sees is the colony's biomass score at the end
of spring (short) or at the end of the year (long). Every operator call asks the operator model (Gemini 4 Argon) for
a predicted fitness and a confidence (0-1) for each proposal; the dispersion of its proposals is logged too.

Methods (the same episode budget per line; line k of every method starts from the same 8 designs: the three
hand-made starts of natureenv/economy.py STARTS and 5 random genomes, and draws the same training worlds):
  D       designer: each generation the best `mu` survive (re-evaluated) and the operator model proposes the rest
          from the archive of every evaluation
  DBIO    the designer plus bio operators: point mutation of the numeric rules, recombination of castes and notes
          between lineages, selection on whole colonies, and an elitist archive of the best designs found so far
          (re-evaluated; the winner is the archive's best lifetime mean)
  GATED   DBIO whose share of bio offspring each generation rises when the operator model's stated confidence or its
          recent hit rate is low and falls when it is confident and right (gate parameters tuned in development)
  A       classical genetic algorithm (truncation, tournament, mutation and crossover; no operator model)
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re

import numpy as np

from . import economy as EC
from .common import stable_seed

BUDGET = 80                      # episodes per line (genome x world)
POP, SEEDS_PER_EVAL = 8, 2
TRAIN_RANGE = {"pilot4": (100, 600), "dev4": (10000, 20000), "conf4": (20000, 30000), "fp4": (30000, 40000)}
EVAL_SEEDS = {"dev4": list(range(700, 710)), "conf4": list(range(200, 212))}


def pool_seed(phase, world, line, j):
    lo, hi = TRAIN_RANGE[phase]
    return lo + stable_seed("eco-seed", phase, world, line, j) % (hi - lo)


def nonotes(g: dict) -> dict:
    """Round 4 runs without caste notes in every condition (protocol C2), so that INFORMED and BLIND are comparable."""
    x = json.loads(json.dumps(g))
    for c in x.get("castes", []):
        c["note"] = ""
    return EC.canonical(x)


def start(phase, world, line) -> list:
    rng = random.Random(stable_seed("eco-start", phase, world, line))
    return [nonotes(g) for g in EC.STARTS.values()] + [nonotes(EC.random_genome(rng)) for _ in range(POP - 3)]


# ----------------------------------------------------------------------------- the BLIND encoding (protocol C2)
def encode(g: dict) -> dict:
    """Genes anonymized: g1 the castes as levels (a: role 1-4, b: share 1-8), g2-g5 the numeric rules, g6 the channel
    as a level 1-3, g7 the quorum; no names, no meanings."""
    return {"g1": [{"a": EC.ROLES.index(c["role"]) + 1, "b": c["share"]} for c in g["castes"]], "g2": g["quota"],
            "g3": g["recruit"], "g4": g["reserve"], "g5": g["brood"], "g6": EC.COMMS.index(g["comm"]) + 1, "g7": g["quorum"]}


def decode(x: dict) -> dict:
    cs = []
    for c in x.get("g1") or []:
        try:
            cs.append({"role": EC.ROLES[min(3, max(0, int(round(float(c.get("a", 2)))) - 1))], "share": c.get("b", 1), "note": ""})
        except (TypeError, ValueError, AttributeError):
            continue
    g = {"castes": cs, "quota": x.get("g2", 0.5), "recruit": x.get("g3", 3), "reserve": x.get("g4", 1),
         "brood": x.get("g5", 0.4), "comm": EC.COMMS[min(2, max(0, int(round(float(x.get("g6", 1)))) - 1))],
         "quorum": x.get("g7", 2)}
    return EC.canonical(g)


class BlindMap:
    """The strengthened BLIND encoding (protocol C4), fixed per line: the gene order is shuffled (names x1-x7 in a random
    order), the level codes of roles and channels are permuted, and each numeric gene is shown as a code 0-100 through
    a nonmonotone piecewise-linear bijection (its range cut in 4 segments placed in a random order)."""
    NUM = [("quota", 0.05, 1.0), ("recruit", 0.0, 10.0), ("reserve", 0.0, 3.0), ("brood", 0.0, 1.0)]

    def __init__(self, seed):
        r = random.Random(stable_seed("blind-map", seed))
        genes = ["castes", "quota", "recruit", "reserve", "brood", "comm", "quorum"]
        names = [f"x{i + 1}" for i in range(7)]
        r.shuffle(names)
        self.name = dict(zip(genes, names))
        self.role = dict(zip(EC.ROLES, r.sample([1, 2, 3, 4], 4)))
        self.comm = dict(zip(EC.COMMS, r.sample([1, 2, 3], 3)))
        self.seg = {k: r.sample(range(4), 4) for k, _, _ in self.NUM}
        self.order = sorted(genes, key=lambda g: self.name[g])

    def _to(self, k, v, lo, hi):
        u = min(0.999999, max(0.0, (v - lo) / (hi - lo))) * 4
        i = int(u)
        return round(100 * (self.seg[k].index(i) + min(0.999, u - i)) / 4, 2)

    def _from(self, k, c, lo, hi):
        u = min(3.999999, max(0.0, float(c) / 100 * 4))
        j = int(u)
        return lo + (hi - lo) * (self.seg[k][j] + (u - j)) / 4

    def encode(self, g):
        out = {}
        for gene in self.order:
            n = self.name[gene]
            if gene == "castes":
                out[n] = [{"a": self.role[c["role"]], "b": c["share"]} for c in g["castes"]]
            elif gene == "comm":
                out[n] = self.comm[g["comm"]]
            elif gene == "quorum":
                out[n] = g["quorum"]
            else:
                lo, hi = [(a, b) for k, a, b in self.NUM if k == gene][0]
                out[n] = self._to(gene, g[gene], lo, hi)
        return out

    def decode(self, x):
        inv_r = {v: k for k, v in self.role.items()}
        inv_c = {v: k for k, v in self.comm.items()}
        cs = []
        for c in x.get(self.name["castes"]) or []:
            try:
                cs.append({"role": inv_r[min(4, max(1, int(round(float(c.get("a", 1))))))], "share": c.get("b", 1), "note": ""})
            except (TypeError, ValueError, AttributeError):
                continue
        g = {"castes": cs}
        for k, lo, hi in self.NUM:
            try:
                g[k] = self._from(k, x.get(self.name[k], 50), lo, hi)
            except (TypeError, ValueError):
                g[k] = (lo + hi) / 2
        try:
            g["comm"] = inv_c[min(3, max(1, int(round(float(x.get(self.name["comm"], 1))))))]
            g["quorum"] = x.get(self.name["quorum"], 2)
        except (TypeError, ValueError):
            g["comm"], g["quorum"] = "none", 2
        return EC.canonical(g)

    def text(self):
        parts = []
        for gene in self.order:
            n = self.name[gene]
            parts.append(f'{n} is a list of 1-4 entries {{"a": an integer 1-4, "b": an integer 1-8}} whose b values sum to 8'
                         if gene == "castes" else f"{n} is an integer 1-3" if gene == "comm" else
                         f"{n} is an integer 1-4" if gene == "quorum" else f"{n} is a number 0-100")
        return ("THE TASK\nYou optimize a black-box system. Each design is scored between 0 and 1 by running it; scores "
                "are noisy (different runs differ). Nothing else is known about the system.\n\nTHE DESIGN SPACE\nA "
                "design is a JSON object: " + "; ".join(parts) + ".\n\nHOW DESIGNS ARE SCORED\nThe score of a design is "
                "its mean over training runs.")


def design_prompt_blind2(evs, n, gen, gens, bmap) -> str:
    rows = "\n".join(f"{e['i']} | {json.dumps(bmap.encode(e['genome']))} | {e['fitness']:.3f}" for e in evs)
    keys = ", ".join(f'"{bmap.name[g]}": ...' for g in bmap.order)
    fmt = ('End your reply with one JSON object {"genomes": [{' + keys + ', "predicted": <the score you expect on new '
           'runs, 0-1>, "confidence": <0-1, how sure you are that it beats the best design so far>}]} with exactly '
           f'{n} genome(s).')
    return "\n\n".join([bmap.text(), f"THE SEARCH SO FAR (generation {gen} of {gens - 1} is next)\nevaluation | design | "
                         f"score\n{rows}", f"YOUR JOB\nPropose {n} new designs, different from those above and from each "
                         "other, aiming at the highest score on new runs. For each, state the score you predict and "
                         "your confidence. You may think first. " + fmt])


def parse_blind2(text, bmap) -> list:
    objs, dec = [], json.JSONDecoder()
    for m in re.finditer(r"\{", text or ""):
        try:
            o, _ = dec.raw_decode(text[m.start():])
        except ValueError:
            continue
        if isinstance(o, dict) and isinstance(o.get("genomes"), list):
            objs.append(o)
    out = []
    for x in (objs[-1]["genomes"] if objs else []):
        if not isinstance(x, dict) or not isinstance(x.get(bmap.name["castes"]), list):
            continue
        g = bmap.decode(x)

        def num(k):
            try:
                v = float(x.get(k))
                return min(1.0, max(0.0, v)) if np.isfinite(v) else None
            except (TypeError, ValueError):
                return None
        out.append((g, num("predicted"), num("confidence")))
    return out


BLIND_TEXT = ('THE TASK\nYou optimize a black-box system. Each design is scored between 0 and 1 by running it; scores '
              'are noisy (different runs differ). Nothing else is known about the system.\n\nTHE DESIGN SPACE\nA design '
              'is a JSON object: g1 is a list of 1-4 entries {"a": an integer 1-4, "b": an integer 1-8} whose b values '
              'sum to 8; g2 is a number 0.05-1; g3 a number 0-10; g4 a number 0-3; g5 a number 0-1; g6 an integer 1-3; '
              'g7 an integer 1-4.\n\nHOW DESIGNS ARE SCORED\nThe score of a design is its mean over training runs.')
FORMAT_BLIND = ('End your reply with one JSON object {{"genomes": [{{"g1": [...], "g2": ..., "g3": ..., "g4": ..., "g5": '
                '..., "g6": ..., "g7": ..., "predicted": <the score you expect on new runs, 0-1>, "confidence": <0-1, how '
                'sure you are that it beats the best design so far>}}]}} with exactly {n} genome(s).')


# ----------------------------------------------------------------------------- operators (bio)
def point(g: dict, rng: random.Random) -> dict:
    """Point mutation of the numeric rules (each with probability 0.5, Gaussian steps) and, with probability 0.2,
    one eighth moved between castes."""
    x = json.loads(json.dumps(g))
    for k, s, lo, hi in (("quota", 0.15, 0.05, 1.0), ("recruit", 1.5, 0, 10), ("reserve", 0.4, 0, 3), ("brood", 0.15, 0, 1)):
        if rng.random() < 0.5:
            x[k] = min(hi, max(lo, x[k] + rng.gauss(0, s)))
    if rng.random() < 0.2:
        x["quorum"] = min(4, max(1, x["quorum"] + rng.choice((-1, 1))))
    if len(x["castes"]) > 1 and rng.random() < 0.2:
        a, b = rng.sample(range(len(x["castes"])), 2)
        if x["castes"][a]["share"] > 1:
            x["castes"][a]["share"] -= 1
            x["castes"][b]["share"] += 1
    if rng.random() < 0.1:
        x["comm"] = rng.choice([c for c in EC.COMMS if c != x["comm"]])
    out = EC.canonical(x)
    return out if EC.key(out) != EC.key(g) else point(g, rng)


def recombine(a: dict, b: dict, rng: random.Random) -> dict:
    """Recombination between lineages: castes (with their notes) from both parents, shares rebalanced, numeric
    rules taken gene by gene from either parent."""
    cs = a["castes"] + b["castes"]
    k = rng.randint(1, min(4, len(cs)))
    pick = rng.sample(cs, k)
    child = {"castes": [dict(c) for c in pick]}
    for g in ("quota", "recruit", "reserve", "brood", "comm", "quorum"):
        child[g] = (a if rng.random() < 0.5 else b)[g]
    return EC.canonical(child)


def mutate_ga(g: dict, rng: random.Random) -> dict:
    """A's mutation: point mutation plus, with probability 0.2, a role changed (notes are kept as they are)."""
    x = point(g, rng)
    if rng.random() < 0.2:
        x = json.loads(json.dumps(x))
        c = rng.choice(x["castes"])
        c["role"] = rng.choice([r for r in EC.ROLES if r != c["role"]])
        x = EC.canonical(x)
    return x


def gdist(a: dict, b: dict) -> float:
    """Distance between two designs: numeric rules on their ranges, the channel, and the role shares."""
    d = abs(a["quota"] - b["quota"]) + abs(a["recruit"] - b["recruit"]) / 10 + abs(a["reserve"] - b["reserve"]) / 3 \
        + abs(a["brood"] - b["brood"]) + float(a["comm"] != b["comm"])
    sa = {r: sum(c["share"] for c in a["castes"] if c["role"] == r) for r in EC.ROLES}
    sb = {r: sum(c["share"] for c in b["castes"] if c["role"] == r) for r in EC.ROLES}
    return (d + sum(abs(sa[r] - sb[r]) for r in EC.ROLES) / 8) / 6


# ----------------------------------------------------------------------------- prompts
WORLD_TEXT = ("THE TASK\nAn insect colony of 8 squads of workers, each squad led by a language-model agent (Gemini 2.5 "
              "Flash-Lite), lives through one year of four seasons (spring, summer, autumn, winter). Food patches regrow "
              "over time, faster in summer, slower in autumn and not at all in winter; a patch harvested below a fifth "
              "of its capacity recovers slowly and one below a twentieth is dead. In winter there is nothing to harvest "
              "and the colony eats its store; workers starve when it is empty. Food the colony raises brood with becomes "
              "new workers after 8 ticks; workers die slowly with age. The colony's biomass is its workers plus its "
              "brood plus half its store.")
GENOME_TEXT = """THE DESIGN SPACE
A colony design is a JSON object:
- castes: a list of 1-4 castes, each {"role": "scout" | "forager" | "storer" | "nurse", "share": 1-8 (eighths of the 8 squads; shares sum to 8)}. Scouts explore for unknown patches or forage; foragers forage at known patches or explore; storers tend the store so that it spoils less, or forage; nurses feed brood from the store, or forage. Every squad can also rest.
- quota: 0.05-1.0, the largest fraction of a patch's food a squad may take per visit.
- recruit: 0-10, the yield per squad at or above which a patch is advertised (with comm "waggle").
- reserve: 0-3, the reserve target in units of the food the colony needs for winter; the colony raises brood only from food above it.
- brood: 0-1, the share of the food above the reserve target invested in brood.
- comm: "none" | "waggle" (returning squads report yields at the nest; patches at or above `recruit` are advertised) | "trail" (a patch used by at least `quorum` squads in the last 4 ticks is marked as a trail).
- quorum: 1-4 (with comm "trail")."""
HORIZON_TEXT = {"short": ("HOW DESIGNS ARE SCORED\nThe fitness of a design is r / (r + 1), where r is the colony's biomass "
                          "at the END OF SPRING (tick 20) divided by its biomass at the start, averaged over training "
                          "worlds (0.5 = no growth). Only spring counts."),
                "long": ("HOW DESIGNS ARE SCORED\nThe fitness of a design is r / (r + 1), where r is the colony's biomass "
                         "at the END OF THE YEAR, after winter (tick 80), divided by its biomass at the start, averaged "
                         "over training worlds; a colony that dies scores 0.")}
SYSTEM = ("You design colonies of language-model agents. You work in a fixed design space and learn from the scores of "
          "the designs already tested. Reply with your reasoning, if any, and end with the requested JSON object.")
FORMAT = ('End your reply with one JSON object {{"genomes": [{{"castes": [...], "quota": ..., "recruit": ..., "reserve": '
          '..., "brood": ..., "comm": ..., "quorum": ..., "predicted": <the fitness you expect on new worlds, 0-1>, '
          '"confidence": <0-1, how sure you are that it beats the best design so far>}}]}} with exactly {n} genome(s).')


def compact(g: dict) -> str:
    cs = " + ".join(f"{c['share']}/8 {c['role']}" + (f" (\"{' '.join(c['note'].split()[:10])}...\")" if c["note"] else "")
                    for c in g["castes"])
    return (f"[{cs}; quota {g['quota']:.2f}, recruit {g['recruit']:.1f}, reserve {g['reserve']:.2f}, brood "
            f"{g['brood']:.2f}, comm {g['comm']}" + (f", quorum {g['quorum']}" if g["comm"] == "trail" else "") + "]")


def design_prompt(evs: list, horizon: str, n: int, gen: int, gens: int, condition: str = "informed") -> str:
    if condition == "blind":
        rows = "\n".join(f"{e['i']} | gen {e['gen']} | {json.dumps(encode(e['genome']))} | {e['fitness']:.3f} "
                         f"({len(e['scores'])} runs)" for e in evs)
        return "\n\n".join([BLIND_TEXT, f"THE SEARCH SO FAR (generation {gen} of {gens - 1} is next)\nevaluation | "
                             f"generation | design | score\n{rows}",
                             f"YOUR JOB\nPropose {n} new designs, different from those above and from each other, "
                             f"aiming at the highest score on new runs. For each, state the score you predict and your "
                             f"confidence. You may think first. " + FORMAT_BLIND.format(n=n)])
    rows = "\n".join(f"{e['i']} | gen {e['gen']} | {compact(e['genome'])} | {e['fitness']:.3f} ({len(e['scores'])} worlds)"
                     for e in evs)
    return "\n\n".join([WORLD_TEXT, GENOME_TEXT, HORIZON_TEXT[horizon],
                        f"THE SEARCH SO FAR (generation {gen} of {gens - 1} is next)\nevaluation | generation | design | "
                        f"fitness\n{rows}",
                        f"YOUR JOB\nPropose {n} new designs, different from those above and from each other, aiming at "
                        f"the highest fitness on new worlds. For each, state the fitness you predict and your confidence. "
                        f"You may think first. " + FORMAT.format(n=n)])


def parse(text: str, condition: str = "informed") -> list:
    """(genome, predicted, confidence) of the last JSON object with a "genomes" list."""
    objs, dec = [], json.JSONDecoder()
    for m in re.finditer(r"\{", text or ""):
        try:
            o, _ = dec.raw_decode(text[m.start():])
        except ValueError:
            continue
        if isinstance(o, dict) and isinstance(o.get("genomes"), list):
            objs.append(o)
    out = []
    for x in (objs[-1]["genomes"] if objs else []):
        key = "g1" if condition == "blind" else "castes"
        if not isinstance(x, dict) or not isinstance(x.get(key), list):
            continue
        try:
            g = decode(x) if condition == "blind" else nonotes(x)
        except (TypeError, ValueError):
            continue

        def num(k):
            try:
                v = float(x.get(k))
                return min(1.0, max(0.0, v)) if np.isfinite(v) else None
            except (TypeError, ValueError):
                return None
        out.append((g, num("predicted"), num("confidence")))
    return out


# ----------------------------------------------------------------------------- lines
def new_history(method, world, horizon, line, phase, cfg=None, condition="informed"):
    return {"method": method, "world": world, "horizon": horizon, "line": line, "phase": phase, "config": cfg or {},
            "condition": condition,
            "evals": [], "events": [], "used": 0, "winner": None}


class Line:
    def __init__(self, ctx, hist):
        self.ctx, self.h, self.j = ctx, hist, 0

    def fresh(self, k):
        out = list(range(self.j, self.j + k))
        self.j += k
        return out

    def left(self):
        return BUDGET - self.h["used"]

    def run(self, items, gen):
        n = sum(len(js) for _, js, _ in items)
        if n > self.left():
            raise RuntimeError("budget exceeded")
        self.h["used"] += n
        res = self.ctx.run([(g, [self.ctx.seed(j) for j in js]) for g, js, _ in items], self.h["horizon"])
        out = []
        for (g, js, origin), r in zip(items, res):
            e = {"i": len(self.h["evals"]), "gen": gen, "genome": g, "key": EC.key(g), "origin": origin,
                 "scores": {str(self.ctx.seed(j)): s for j, s in zip(js, r)}, "fitness": float(np.mean(r))}
            self.h["evals"].append(e)
            out.append(e)
        return out


def lifetime(h, keys=None):
    by = {}
    for e in h["evals"]:
        if keys is None or e["key"] in keys:
            d = by.setdefault(e["key"], {"genome": e["genome"], "s": {}})
            for s, v in e["scores"].items():
                d["s"].setdefault(s, []).append(v)
    return {k: (float(np.mean([np.mean(v) for v in d["s"].values()])), len(d["s"]), d["genome"]) for k, d in by.items()}


CONFIGS = {
    "D": {"bio": 0.0, "gate": None, "mu": 4, "final": 0},
    "DBIO": {"bio": 0.5, "gate": None, "mu": 4, "final": 16},
    "GATED": {"bio": 0.5, "gate": {"lo": 0.1, "hi": 0.8, "conf_mid": 0.6, "slope": 4.0}, "mu": 4, "final": 16},
    # development versions of the gate (protocol C6)
    "GATED-v2": {"bio": 0.5, "gate": {"lo": 0.1, "hi": 0.8, "conf_mid": 0.75, "slope": 6.0, "hit_only": True}, "mu": 4,
                 "final": 16},
    "GATED-v3": {"bio": 0.5, "gate": {"lo": 0.25, "hi": 0.75, "conf_mid": 0.7, "slope": 4.0}, "mu": 4, "final": 16},
}


def gate_share(cfg, conf, hit) -> float:
    """Bio share of the next generation: a logistic in the operator model's mean stated confidence and its recent
    hit rate (their mean): low confidence or hit rate -> share near `hi`, high -> near `lo`."""
    gt = cfg["gate"]
    if gt.get("hit_only"):
        conf = None
    x = np.nanmean([v for v in (conf, hit) if v is not None]) if (conf is not None or hit is not None) else gt["conf_mid"]
    return float(gt["lo"] + (gt["hi"] - gt["lo"]) / (1 + math.exp(gt["slope"] * (x - gt["conf_mid"]))))


def run_llm(ctx, h, cfg):
    """D, DBIO and GATED. Generation 0: the start on 2 worlds; then each generation the best `mu` (by lifetime mean)
    survive and are re-evaluated on the generation's 2 worlds, and POP - mu offspring are made (designer proposals,
    or with share `bio` point mutants and caste recombinants of the elites); `final` episodes at the end re-evaluate
    the best 2 by lifetime mean (DBIO, GATED); the winner: D the best of the last generation, the others the best
    lifetime mean among the elites."""
    L, rng = Line(ctx, h), ctx.rng(h["method"])
    pop = start(h["phase"], h["world"], h["line"])
    taken = {EC.key(g) for g in pop}
    js = L.fresh(SEEDS_PER_EVAL)
    L.run([(g, js, {"op": "start"}) for g in pop], 0)
    gens = (BUDGET - cfg["final"]) // (POP * SEEDS_PER_EVAL)
    share = cfg["bio"]
    for gen in range(1, gens):
        life = lifetime(h)
        elite = sorted(life.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))[: cfg["mu"]]
        n_off = POP - cfg["mu"]
        n_bio = int(round(share * n_off)) if cfg["bio"] or cfg["gate"] else 0
        n_llm = n_off - n_bio
        kids = []
        if n_llm:
            cond = h.get("condition", "informed")
            if cond == "blind2":
                bm = BlindMap(stable_seed("blind2-line", h["phase"], h["world"], h["line"]))
                reply = ctx.ask("design", design_prompt_blind2(h["evals"], n_llm, gen, gens, bm), gen, 0)
                parsed = parse_blind2(reply, bm)
            else:
                reply = ctx.ask("design", design_prompt(h["evals"], h["horizon"], n_llm, gen, gens,
                                                        "informed" if cond == "deceptive" else cond), gen, 0)
                parsed = parse(reply, "informed" if cond == "deceptive" else cond)
            props = [p for p in parsed if EC.key(p[0]) not in taken][:n_llm]
            confs = [p[2] for p in props if p[2] is not None]
            disp = float(np.mean([gdist(a[0], b[0]) for i, a in enumerate(props) for b in props[i + 1:]])) if len(props) > 1 else None
            h["events"].append({"kind": "design", "gen": gen, "asked": n_llm, "valid": len(props), "dispersion": disp,
                                "conf": float(np.mean(confs)) if confs else None})
            for g, pred, conf in props:
                taken.add(EC.key(g))
                kids.append((g, {"op": "design", "predicted": pred, "confidence": conf}))
        eg = [v[2] for _, v in elite]
        while len(kids) < n_off:
            if len(kids) < n_llm or rng.random() < 0.5 or len(eg) < 2:
                g, op = point(rng.choice(eg), rng), "point"
            else:
                a, b = rng.sample(eg, 2)
                g, op = recombine(a, b, rng), "recombine"
            if EC.key(g) in taken:
                continue
            taken.add(EC.key(g))
            kids.append((g, {"op": op if len(kids) >= n_llm else "fill"}))
        js = L.fresh(SEEDS_PER_EVAL)
        evs = L.run([(g, js, {"op": "survivor"}) for g in eg] + [(g, js, o) for g, o in kids], gen)
        med = float(np.median([e["fitness"] for e in evs]))
        llm = [e for e in evs if e["origin"]["op"] == "design"]
        hit = float(np.mean([e["fitness"] > med for e in llm])) if llm else None
        h["events"].append({"kind": "gen", "gen": gen, "share": share, "hit": hit, "median": med})
        if cfg["gate"]:
            confs = [e["origin"].get("confidence") for e in llm if e["origin"].get("confidence") is not None]
            share = gate_share(cfg, float(np.mean(confs)) if confs else None, hit)
    if cfg["final"] and L.left() > 0:
        life = lifetime(h)
        top = sorted(life.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))[:2]
        per = L.left() // len(top)
        js = L.fresh(per)
        L.run([(v[2], js, {"op": "final"}) for _, v in top], gens)
        life = lifetime(h, keys={k for k, _ in top})
        k, v = sorted(life.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))[0]
        h["winner"] = {"genome": v[2], "key": k, "fitness": v[0], "rule": "elite lifetime"}
    else:
        last = [e for e in h["evals"] if e["gen"] == max(x["gen"] for x in h["evals"])]
        w = sorted(last, key=lambda e: (-e["fitness"], e["i"]))[0]
        h["winner"] = {"genome": w["genome"], "key": w["key"], "fitness": w["fitness"], "rule": "best of last generation"}
    return h


def run_A(ctx, h):
    L, rng = Line(ctx, h), ctx.rng("A")
    pop = start(h["phase"], h["world"], h["line"])
    gens = BUDGET // (POP * SEEDS_PER_EVAL)
    for gen in range(gens):
        evs = L.run([(g, js, {"op": "start" if gen == 0 else "next"}) for js in [L.fresh(SEEDS_PER_EVAL)] for g in pop], gen)
        order = sorted(evs, key=lambda e: (-e["fitness"], e["i"]))
        if gen == gens - 1:
            h["winner"] = {"genome": order[0]["genome"], "key": order[0]["key"], "fitness": order[0]["fitness"],
                           "rule": "best of last generation"}
            break
        par = [e["genome"] for e in order[:4]]
        kids = []
        while len(kids) < 4:
            a, b = sorted(rng.sample(range(4), 2))
            g = recombine(par[a], par[b], rng) if rng.random() < 0.3 else par[a]
            kids.append(mutate_ga(g, rng))
        pop = par + kids
    return h


def run_method(name, ctx, h):
    if name == "A":
        return run_A(ctx, h)
    h["config"] = CONFIGS[name]
    return run_llm(ctx, h, CONFIGS[name])


# ----------------------------------------------------------------------------- synthetic context and scripted model
def synthetic(world, horizon, g, seed):
    """A stand-in score with a horizon reversal: greedy rules pay at the short horizon and cost at the long one."""
    base = 0.6 + 0.2 * (g["quota"] - 0.5) * (1 if horizon == "short" else -1) + 0.1 * (g["reserve"] - 1) * (horizon == "long")
    noise = ((stable_seed("eco-syn", world, EC.key(g), seed) % 1000) / 1000 - 0.5) * 0.1
    return float(min(1, max(0, base + noise)))


class Scripted:
    def __init__(self, tag="eco-scripted"):
        self.tag = tag

    def __call__(self, kind, prompt):
        h = stable_seed(self.tag, prompt)
        if h % 7 == 0:
            return "no idea"
        n = int(re.search(r"exactly (\d+) genome", prompt[-600:]).group(1))
        rng = random.Random(h)
        gs = []
        for _ in range(n):
            g = nonotes(EC.random_genome(rng))
            g.update(encode(g))
            g["predicted"], g["confidence"] = round(rng.random(), 2), round(rng.random(), 2)
            gs.append(g)
        return json.dumps({"genomes": gs})


class SynthCtx:
    def __init__(self, phase, method, world, horizon, line, model=None):
        self.phase, self.method, self.world, self.horizon, self.line = phase, method, world, horizon, line
        self.model, self.calls, self._rng = model or Scripted(), [], {}

    def seed(self, j):
        return pool_seed(self.phase, self.world, self.line, j)

    def rng(self, name):
        return self._rng.setdefault(name, random.Random(stable_seed("eco-rng", self.phase, name, self.world,
                                                                    self.horizon, self.line)))

    def run(self, items, horizon):
        return [[synthetic(self.world, horizon, g, s) for s in seeds] for g, seeds in items]

    def ask(self, kind, prompt, gen, attempt):
        self.calls.append(hashlib.sha256(prompt.encode()).hexdigest()[:12])
        return self.model(kind, prompt)


def fingerprint(method, worlds=("economy-a",), horizons=("short", "long"), lines=(0, 1)):
    hsh = hashlib.sha256()
    for w in worlds:
        for hz in horizons:
            for ln in lines:
                ctx = SynthCtx("fp4", method, w, hz, ln)
                h = run_method(method, ctx, new_history(method, w, hz, ln, "fp4"))
                for e in h["evals"]:
                    hsh.update(f"{e['key']}|{sorted(e['scores'].items())}".encode())
                hsh.update(str(ctx.calls).encode())
                hsh.update(json.dumps(h["winner"], sort_keys=True).encode())
    return hsh.hexdigest()[:16]
