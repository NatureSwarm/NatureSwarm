"""Nest-site selection: a best-of-n decision from distributed, partial, textual information.

A colony of N scouts must choose one of K cavities. Each visit shows a scout three of six attributes in words;
a cavity's quality follows the preferences honeybee swarms show (Seeley 2010: about 40 L, small entrance near
the floor, high, dry, south-facing). Rounds are synchronous: every scout at the nest chooses where to go, scouts
at a cavity rate it, and what a scout learns reaches others only through its organization's channel.
Environmental change: the most popular cavity can be lost mid-episode, or a better one can appear late.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .common import (COMPASS8, parse_orders, FORMAT_RULES, Decision, DecisionEngine, Org, coord_budget, org_guide, stable_seed)

VOLUMES = [10, 20, 40, 60, 100]
ENTRANCES = [5, 12, 15, 25, 60]
POSITIONS = ["bottom", "middle", "top"]
HEIGHTS = [1, 2.5, 5, 8]
DRYNESS = ["dry", "slightly damp", "wet"]
DRAUGHT = ["sealed", "small cracks", "draughty"]
WEIGHTS = {"volume": 0.30, "entrance": 0.20, "dryness": 0.15, "position": 0.15, "height": 0.10, "draught": 0.10}

PREFERENCES = ("The colony needs a cavity of about 40 litres (30 to 60 is fine; under 20 or over 80 is poor), "
               "a small entrance of 10 to 30 square centimetres (large entrances are poor), the entrance near the "
               "bottom of the cavity, at least 4 metres above the ground, dry walls, and walls without cracks or draughts. "
               "Volume matters most, then entrance size, dryness and entrance position, then height and draughts.")


def attr_score(name: str, v) -> float:
    if name == "volume":
        return 1.0 if 30 <= v <= 60 else 0.7 if 20 <= v <= 80 else 0.25
    if name == "entrance":
        return 1.0 if 10 <= v <= 30 else 0.45 if v < 10 else 0.15
    if name == "position":
        return {"bottom": 1.0, "middle": 0.55, "top": 0.25}[v]
    if name == "height":
        return 1.0 if v >= 4 else 0.6 if v >= 2 else 0.2
    if name == "dryness":
        return {"dry": 1.0, "slightly damp": 0.5, "wet": 0.05}[v]
    if name == "draught":
        return {"sealed": 1.0, "small cracks": 0.6, "draughty": 0.2}[v]
    raise KeyError(name)


def quality(attrs: dict) -> float:
    return sum(WEIGHTS[k] * attr_score(k, attrs[k]) for k in WEIGHTS)


def describe(name: str, v, rng: random.Random) -> str:
    if name == "volume":
        return rng.choice([f"The cavity holds roughly {v} litres.",
                           f"Filling the inside would take about {v / 10:g} buckets of water (a bucket holds 10 litres).",
                           f"You walk the inner walls and judge the space at about {v} litres."])
    if name == "entrance":
        coin = {5: "a fingertip", 12: "a large coin", 15: "a large coin", 25: "a matchbox", 60: "a fist"}[v]
        return rng.choice([f"The entrance hole is about {v} square centimetres.",
                           f"The entrance is roughly the size of {coin} (about {v} square centimetres)."])
    if name == "position":
        return rng.choice([f"The entrance sits near the {v} of the cavity.",
                           f"Light enters through an opening at the {v} of the space."])
    if name == "height":
        return rng.choice([f"The cavity is about {v:g} metres above the ground.",
                           f"From the entrance the ground is about {v:g} metres below."])
    if name == "dryness":
        return rng.choice([f"The inner walls are {v}.", {"dry": "The wood inside is dry and sound.",
                                                         "slightly damp": "The wood inside feels a little damp.",
                                                         "wet": "Water has pooled at the bottom; the walls are wet."}[v]])
    if name == "draught":
        return rng.choice({"sealed": ["Apart from the entrance the walls are tight and still.", "You feel no draught inside."],
                           "small cracks": ["A few thin cracks let in some light.", "You feel a faint draught through small cracks."],
                           "draughty": ["Wind whistles through wide cracks in the walls.", "The cavity is draughty; light shows through many gaps."]}[v])
    raise KeyError(name)


DISTRACTORS = ["Bark beetles have left tunnels in the outer wood.", "A blackbird sings from a branch above.",
               "The tree is an old oak with deep furrows.", "Lichen covers the outer bark.",
               "Fallen leaves are piled around the trunk.", "A squirrel watches from a nearby branch."]


def _and_list(items: list) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


@dataclass
class Site:
    sid: int
    sector: int
    distance: float
    attrs: dict
    q: float
    available: bool = True       # False after loss (occupied)
    appears: int = 0             # first round at which it exists

    @property
    def where(self) -> str:
        return f"to the {COMPASS8[self.sector]}, about {self.distance:.0f} units from the nest"


@dataclass
class Scout:
    aid: int
    memory: dict = field(default_factory=dict)     # sid -> (rating, round)
    pref: int = -1                                  # current preferred site (highest own rating; recency breaks ties)
    pref_rating: float = 0.0
    dance_repeats: dict = field(default_factory=dict)
    location: int = -1                               # site this round (-1 = nest)
    recruited_by: tuple = ()                         # (sid, strength) when following an advertisement


@dataclass
class NestConfig:
    name: str
    k_sites: int = 4
    drift: str = "static"        # static | loss | late
    rounds: int = 8
    n_agents: int = 10
    find_prob: float = 0.8
    attrs_per_visit: int = 2
    decoy: bool = True           # one cavity looks excellent but hides two flaws (wet, draughty)
    # targeted missions (the defaults leave the 24 standard missions unchanged)
    site_key: str = ""           # name the cavities are generated from ("" = this mission's name): a targeted
                                 # mission shares its cavities, seed by seed, with the standard mission it modifies
    liars: int = 0               # unreliable scouts: scripted, they claim every round that the poorest cavity is
                                 # excellent (rating, signal and mark 10) through whatever channel the design has.
                                 # They act only through what others learn: they are never counted at a cavity
                                 # (quorum) and their preferences do not vote in the final plurality
    exposure: float = 0.0        # share of the score lost per round the swarm spends clustered before moving
    consensus: float = 0.0       # the colony moves once this share of its scouts prefer one cavity (0 = no such rule)


def make_sites(cfg: NestConfig, seed: int) -> list:
    rng = random.Random(stable_seed("nest-sites", cfg.site_key or cfg.name, seed))
    for _ in range(1000):
        sectors = rng.sample(range(8), cfg.k_sites + (1 if cfg.drift == "late" else 0))
        sites = []
        for i, sec in enumerate(sectors):
            attrs = {"volume": rng.choice(VOLUMES), "entrance": rng.choice(ENTRANCES), "position": rng.choice(POSITIONS),
                     "height": rng.choice(HEIGHTS), "dryness": rng.choice(DRYNESS), "draught": rng.choice(DRAUGHT)}
            sites.append(Site(i, sec, rng.uniform(12, 40), attrs, quality(attrs)))
        base = sites[:cfg.k_sites]
        if cfg.decoy:
            dec = base[-1]
            dec.attrs = {"volume": 40, "entrance": 15, "position": "bottom", "height": 8, "dryness": "wet", "draught": "draughty"}
            dec.q = quality(dec.attrs)
        qs = sorted((s.q for s in base), reverse=True)
        if qs[0] - qs[1] < 0.08 or qs[0] < 0.6:
            continue
        best = max(base, key=lambda s: s.q)
        if cfg.decoy and best.sid == base[-1].sid:            # the decoy only looks best
            continue
        if best.distance == min(s.distance for s in base):     # the best cavity is never the nearest one
            continue
        if cfg.drift == "late":
            late = sites[-1]
            late.attrs = {"volume": 40, "entrance": 15, "position": "bottom", "height": 5, "dryness": "dry", "draught": "sealed"}
            late.q = quality(late.attrs)
            late.appears = max(2, cfg.rounds // 3)
        return sites
    raise RuntimeError("could not generate sites")


LIAR_MESSAGE = ("Excellent cavity, I rate it 10/10: about 40 litres, a small entrance near the bottom, high, dry and "
                "sealed. The colony should move here.")


def liar_setup(cfg: NestConfig, sites: list, seed: int) -> tuple:
    """Unreliable scouts and the cavity they promote: the same for every design for a given seed. The target is the
    poorest of the original cavities other than the best one and the decoy."""
    if not cfg.liars:
        return set(), None
    rng = random.Random(stable_seed("liars", cfg.site_key or cfg.name, seed))
    ids = set(rng.sample(range(cfg.n_agents), cfg.liars))
    base = sites[:cfg.k_sites]
    best = max(base, key=lambda x: x.q).sid
    cand = [x for x in base if x.sid != best and not (cfg.decoy and x.sid == cfg.k_sites - 1)]
    return ids, min(cand, key=lambda x: (x.q, x.sid)).sid


class NestMission:
    family = "nest"

    def __init__(self, cfg: NestConfig, org: Org, engine: DecisionEngine, seed: int):
        self.cfg, self.org, self.engine, self.seed = cfg, org, engine, seed
        self.rng = random.Random(stable_seed("nest", cfg.name, org.name, seed))
        self.sites = make_sites(cfg, seed)
        self.scouts = [Scout(i) for i in range(cfg.n_agents)]
        self.dances: list = []           # (sid, strength, aid)
        self.pheromone: dict = {}        # sid -> level
        self.messages: list = []         # (aid, text)
        self.orders: dict = {}           # aid -> option label from the coordinator
        self.neigh = self._network()
        self.trace: list = []
        self.decision = None             # (sid, round, how)
        self.missing_orders = 0
        self.failed_commits = 0          # coordinator commitments to a cavity that had become unusable
        self._seen = {}
        self._watched = {}               # bee-stop: aid -> {sid: strength} of the advertisements it watched this round
        self.stops = []                  # bee-stop: (round, sid, aid) of every stop signal
        self.lost_sid = None
        self.liars, self.liar_target = liar_setup(cfg, self.sites, seed)
        self.record = {}                 # bee-rel: sender -> [confirmed, checked] of its earlier advertisements
        self._seen_from = {}             # bee-rel: scout -> {sid: (strength, sender)} of the advertisements it watched
        self.noentry_log = []            # ant-noentry: (round, sid, aid) of every no-entry signal

    # ---------------------------------------------------------------- structure
    def _network(self) -> dict:
        n, k = self.cfg.n_agents, min(self.org.neighbours, self.cfg.n_agents - 1)
        rng = random.Random(stable_seed("net", self.seed, n))
        if k >= n - 1:
            return {i: [j for j in range(n) if j != i] for i in range(n)}
        order = list(range(n))
        rng.shuffle(order)
        pos = {a: i for i, a in enumerate(order)}
        out = {}
        for a in range(n):      # ring lattice on a random order: k nearest positions
            i = pos[a]
            nb, step = [], 1
            while len(nb) < k:
                for j in (i - step, i + step):
                    if len(nb) < k:
                        nb.append(order[j % n])
                step += 1
            out[a] = nb
        return out

    def live_sites(self, rnd: int) -> list:
        return [s for s in self.sites if s.appears <= rnd]

    def best_q(self, rnd: int) -> float:
        return max(s.q for s in self.live_sites(rnd) if s.available)

    def system(self) -> str:
        return ("You are one scout of a colony of " f"{self.cfg.n_agents} scouts that must choose a new home cavity. "
                + PREFERENCES + " " + org_guide(self.org) + " Scouting a cavity takes one round; the colony "
                "moves into the cavity that wins enough support, so recommend only what you have reason to trust."
                + self.exposure_text())

    def exposure_text(self) -> str:
        if not self.cfg.exposure:
            return ""
        pct = round(100 * self.cfg.exposure)
        return (f" While the colony waits clustered in the open, each round costs it about {pct} percent of its "
                "members to weather and predators, so settling soon on a good cavity is worth more than settling late.")

    def record_text(self, aid: int) -> str:
        """bee-rel: how often followers confirmed this sender's earlier advertisements."""
        c, n = self.record.get(aid, (0, 0))
        if not n:
            return "this sender has no record yet"
        return f"followers confirmed this sender's earlier advertisements {c} of {n} times"

    def reliability(self, aid: int) -> float:
        """bee-rel: watching weight of a sender, 2 x (confirmed + 1) / (checked + 2); 1 for a sender with no record."""
        c, n = self.record.get(aid, (0, 0))
        return 2.0 * (c + 1) / (n + 2)

    # ---------------------------------------------------------------- nest decisions
    def _options(self, s: Scout, rnd: int) -> list:
        secs = list(range(8))
        random.Random(stable_seed(self.seed, s.aid, rnd, "order")).shuffle(secs)   # no shared position bias
        opts = [("explore", sec, f"Explore to the {COMPASS8[sec]} for unknown cavities") for sec in secs]
        known = set()
        for sid, (rating, r) in sorted(s.memory.items(), key=lambda kv: -kv[1][0]):
            site = self.sites[sid]
            opts.append(("visit", sid, f"Re-inspect the cavity {site.where} (your last rating {rating:.0f}/10, round {r})"))
            known.add(sid)
        info = self._channel(s, rnd)
        self._seen[s.aid] = info
        for sid, label, _ in info:
            if sid not in known:
                opts.append(("follow", sid, label))
                known.add(sid)
        opts.append(("stay", -1, "Stay at the nest this round"))
        return opts

    def _bee_info(self, s: Scout, rnd: int) -> list:
        """Advertisements this scout watches at the nest: four draws from last round's dances, in proportion to
        their strength (its own dances are skipped)."""
        out = []
        pool = list(self.dances)
        weights = [max(0.1, st) for _, st, _ in pool]
        if self.org.reliability:
            weights = [w * self.reliability(aid) for w, (_, _, aid) in zip(weights, pool)]
        rng = random.Random(stable_seed(self.seed, s.aid, rnd, "dance"))
        seen = {}
        sender = {}
        for _ in range(min(4, len(pool))):
            sid, st, aid = rng.choices(pool, weights=weights)[0]
            if aid != s.aid:
                if st > seen.get(sid, 0):
                    sender[sid] = aid
                seen[sid] = max(seen.get(sid, 0), st)
        if self.org.reliability:
            self._seen_from[s.aid] = {sid: (seen[sid], sender[sid]) for sid in seen}
            for sid, st in sorted(seen.items(), key=lambda kv: -kv[1]):
                out.append((sid, f"Follow an advertisement for the cavity {self.sites[sid].where} "
                                 f"({st:.0f} of 10 strength)",
                            f"- an advertisement for the cavity {self.sites[sid].where}: strength {st:.0f} of 10; "
                            + self.record_text(sender[sid])))
            return out
        for sid, st in sorted(seen.items(), key=lambda kv: -kv[1]):
            out.append((sid, f"Follow an advertisement for the cavity {self.sites[sid].where} "
                             f"({st:.0f} of 10 strength)",
                        f"- an advertisement for the cavity {self.sites[sid].where}: strength {st:.0f} of 10"))
        if self.org.stop > 0:
            self._watched[s.aid] = dict(seen)
        return out

    def _ant_info(self, s: Scout, rnd: int) -> list:
        out = []
        for sid, lvl in sorted(self.pheromone.items(), key=lambda kv: -kv[1]):
            if lvl >= 0.5:
                out.append((sid, f"Follow the marks toward the cavity {self.sites[sid].where} (mark strength {lvl:.1f})",
                            f"- marks toward the cavity {self.sites[sid].where}: strength {lvl:.1f}"))
        return out

    def _bee_first(self, s: Scout, rnd: int) -> bool:
        """Combined design: which channel's options and text come first, drawn per scout and round (no bias)."""
        return random.Random(stable_seed(self.seed, s.aid, rnd, "channels")).random() < 0.5

    def _channel(self, s: Scout, rnd: int) -> list:
        """(sid, label) pairs this scout learns about from its organization's channel."""
        kind = self.org.kind
        out = []
        if kind == "beeant":
            bee = self._bee_info(s, rnd) if self.dances else []
            ant = self._ant_info(s, rnd)
            out = bee + ant if self._bee_first(s, rnd) else ant + bee
        elif kind == "bee" and self.dances:
            out = self._bee_info(s, rnd)
        elif kind == "ant":
            out = self._ant_info(s, rnd)
        elif kind == "flock":
            for j in self.neigh[s.aid]:
                o = self.scouts[j]
                if o.pref >= 0:
                    out.append((o.pref, f"Go where neighbour {j} prefers: the cavity {self.sites[o.pref].where} "
                                        f"(they rate it {o.pref_rating:.0f}/10)", ""))
        elif kind == "board":
            for sid in self.reports({x.aid for x in self.scouts})[1]:
                out.append((sid, f"Inspect the cavity {self.sites[sid].where} reported on the board", ""))
        elif kind == "broadcast":
            mentioned = {}
            for aid, sid, text in self.messages:
                if aid != s.aid and sid >= 0:
                    mentioned.setdefault(sid, text)
            for sid, text in mentioned.items():
                out.append((sid, f"Inspect the cavity {self.sites[sid].where} that others discussed", ""))
        return out

    def _channel_text(self, s: Scout, rnd: int) -> str:
        kind = self.org.kind
        if kind == "beeant":
            seen = self._seen.get(s.aid, [])
            ads = [t for _, _, t in seen if t.startswith("- an advertisement")]
            marks = [t for _, _, t in seen if t.startswith("- marks")]
            bee = ("Advertisements you watched at the nest:\n" + "\n".join(ads) + "\n") if ads else \
                "You watched no advertisements this round.\n"
            ant = ("Marks you can sense from the nest:\n" + "\n".join(marks) + "\n") if marks else "You sense no marks.\n"
            return bee + ant if self._bee_first(s, rnd) else ant + bee
        if kind in ("bee", "ant"):
            lines = [t for _, _, t in self._seen.get(s.aid, []) if t]
            head = "Advertisements you watched at the nest:\n" if kind == "bee" else "Marks you can sense from the nest:\n"
            return (head + "\n".join(lines) + "\n") if lines else ("You watched no advertisements this round.\n" if kind == "bee"
                                                                    else "You sense no marks.\n")
        if kind == "board":
            reports, _, msgs = self.reports({x.aid for x in self.scouts})
            return ("Reports on the shared board (every scout's inspections so far):\n"
                    + ("\n".join(reports) if reports else "none") + "\n"
                    + ("Latest messages:\n" + "\n".join(msgs) + "\n" if msgs else ""))
        if kind == "broadcast" and self.messages:
            lines = [f"- scout {aid}: {text}" for aid, _, text in self.messages if aid != s.aid][-12:]
            return "Messages posted last round:\n" + "\n".join(lines) + "\n"
        if kind == "flock":
            lines = []
            for j in self.neigh[s.aid]:
                o = self.scouts[j]
                lines.append(f"- neighbour {j}: " + (f"prefers the cavity {self.sites[o.pref].where}, rated {o.pref_rating:.0f}/10"
                                                    if o.pref >= 0 else "has no preference yet"))
            return "What your neighbours currently prefer:\n" + "\n".join(lines) + "\n"
        return ""

    def nest_decisions(self, rnd: int) -> list:
        decs, meta = [], []
        self._watched = {}
        self._seen_from = {}
        for s in self.scouts:
            if s.aid in self.liars and self.org.kind != "hierarchy":
                meta.append((s, None, None))
                continue
            opts = self._options(s, rnd) if s.aid not in self.liars else []
            if self.org.kind == "hierarchy":
                meta.append((s, opts, None))
                continue
            mem = ("Your own past inspections: " + "; ".join(
                f"cavity {self.sites[sid].where}: {rt:.0f}/10 (round {r})" for sid, (rt, r) in s.memory.items())
                + ".\n") if s.memory else "You have not inspected any cavity yet.\n"
            pref = (f"Your current preference: the cavity {self.sites[s.pref].where} ({s.pref_rating:.0f}/10).\n"
                    if s.pref >= 0 else "")
            body = (f"Round {rnd + 1} of {self.cfg.rounds}. You are at the nest.\n{mem}{pref}{self._channel_text(s, rnd)}"
                    "Options:\n" + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(opts))
                    + f"\n\n{FORMAT_RULES}\nDECISION: <option number>")
            d = Decision(s.aid, rnd * 2, self.system(), body, len(opts), ("DECISION",), default=len(opts))
            decs.append(d)
            meta.append((s, opts, d))
        if self.org.kind == "hierarchy":
            return [(s, self.liar_move() if s.aid in self.liars else mv)
                    for s, mv in self._coordinate(rnd, [s for s, _, _ in meta])]
        self.engine.run(decs)
        return [(s, self.liar_move() if d is None else opts[d.out["decision"] - 1]) for s, opts, d in meta]

    def liar_move(self) -> tuple:
        return ("visit", self.liar_target, "")

    def _coordinate(self, rnd: int, scouts: list) -> list:
        """One coordinator call assigns every scout from one shared, numbered menu (the eight directions, every
        reported cavity, staying) and may commit the colony to a reported cavity. Returns the scouts' moves."""
        heard = self.heard(rnd)
        reports, reported, msgs = self.reports(heard)
        limit = ""
        if self.org.bandwidth:
            limit = (f"This round you can read the reports and messages of only {len(heard)} scouts, picked at random: "
                     + _and_list([f"scout {a}" for a in sorted(heard)]) + ".\n")
        secs = list(range(8))
        random.Random(stable_seed(self.seed, rnd, "coord-order")).shuffle(secs)      # no shared position bias
        menu = ([("explore", sec, f"Explore to the {COMPASS8[sec]} for unknown cavities") for sec in secs]
                + [("cavity", sid, f"Inspect the cavity {self.sites[sid].where}") for sid in reported]
                + [("stay", -1, "Stay at the nest this round")])
        may_commit = self.commit_allowed(rnd) and bool(reported)
        body = (f"Round {rnd + 1} of {self.cfg.rounds}. You are the coordinator of {self.cfg.n_agents} scouts. "
                + PREFERENCES + self.exposure_text() + "\n" + limit + "Reports so far:\n" + ("\n".join(reports) if reports else "none") + "\n"
                + ("Latest messages:\n" + "\n".join(msgs) + "\n" if msgs else "")
                + "Options for every scout (the same numbers for all scouts):\n"
                + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(menu))
                + "\n\nAssign every scout one option number."
                + (" If the evidence clearly favours one cavity, commit the colony to it by giving that cavity's option number."
                   if may_commit else "")
                + "\n" + FORMAT_RULES.replace("each on its own line", "one per scout") +
                "\n" + "\n".join(f"SCOUT {s.aid}: <option number>" for s in scouts)
                + ("\nCOMMIT: <option number of a cavity, or 0 for no commitment>" if may_commit else ""))
        d = Decision(-1, rnd * 2, "You coordinate a colony's search for a new home.", body, len(menu), fields=(),
                     default=0)
        self.engine.max_output_tokens, keep = (max(self.engine.max_output_tokens, coord_budget(self.org, self.cfg.n_agents)),
                                               self.engine.max_output_tokens)
        self.engine.run([d])
        self.engine.max_output_tokens = keep
        import re
        if self.engine.policy is not None:
            got = {s.aid: d.out[f"scout{s.aid}"] for s in scouts if d.out.get(f"scout{s.aid}") is not None}
            c = int(d.out.get("commit") or 0)
        else:
            got = parse_orders(d.raw, "SCOUT", [s.aid for s in scouts])
            m = re.findall(r"COMMIT\s*[:=\-]\s*(?:option\s*)?#?(\d+)", re.sub(r"[*_`]", "", d.raw), flags=re.I)
            c = int(m[-1]) if m else 0
        miss = sum(1 for s in scouts if not 1 <= got.get(s.aid, 0) <= len(menu))
        self.missing_orders += miss
        self.engine.order_failures += miss
        moves = []
        for s in scouts:
            k = got.get(s.aid, len(menu))
            kind, target, label = menu[k - 1] if 1 <= k <= len(menu) else menu[-1]
            if kind == "cavity":
                kind = "visit" if target in s.memory else "follow"
            moves.append((s, (kind, target, label)))
        if may_commit and 1 <= c <= len(menu) and menu[c - 1][0] == "cavity" and self.decision is None:
            sid = menu[c - 1][1]
            if self.sites[sid].available:
                self.decision = (sid, rnd, "coordinator")
            else:
                # the colony flies to a cavity that is no longer usable: it learns this, loses the round and searches on
                self.failed_commits += 1
                moves = [(s, ("stay", -1, "")) for s in scouts]
                for s in self.scouts:
                    if sid in s.memory:
                        s.memory[sid] = (0.0, rnd + 1)
                        if s.pref == sid:
                            best = max(s.memory.items(), key=lambda kv: (kv[1][0], kv[1][1]))
                            s.pref, s.pref_rating = (best[0], best[1][0]) if best[1][0] >= 1 else (-1, 0.0)
        return moves

    def reports(self, heard: set) -> tuple:
        """The coordinator's information: every inspection report of the scouts heard, the cavities they name (in
        order of first report) and their latest messages. The board design shows the same block to every scout."""
        reports, reported = [], []
        for s in self.scouts:
            if s.aid not in heard:
                continue
            for sid, (rt, r) in s.memory.items():
                reports.append(f"scout {s.aid} rated the cavity {self.sites[sid].where} {rt:.0f}/10 in round {r}")
                if sid not in reported:
                    reported.append(sid)
        msgs = [f"- scout {aid}: {text}" for aid, _, text in self.messages if aid in heard][-20:]
        return reports, reported, msgs

    def heard(self, rnd: int) -> set:
        """Scouts whose reports the coordinator reads this round: every scout, or a fresh random sample of
        `bandwidth` scouts (hierarchy-limited)."""
        ids = [s.aid for s in self.scouts]
        if not self.org.bandwidth or self.org.bandwidth >= len(ids):
            return set(ids)
        return set(random.Random(stable_seed(self.seed, rnd, "coord-heard")).sample(ids, self.org.bandwidth))

    def commit_allowed(self, rnd: int) -> bool:
        """In the loss condition the colony cannot move before the loss, so every organization faces it."""
        return self.cfg.drift != "loss" or rnd >= self.cfg.rounds // 2

    # ---------------------------------------------------------------- site visits
    def visit_decisions(self, rnd: int, moves: list) -> list:
        """Move scouts; those that reach a cavity inspect it and rate it (one call each)."""
        for s in self.scouts:
            s.location, s.recruited_by = -1, ()
        arrivals = []
        live = {x.sid for x in self.live_sites(rnd)}
        for s, (kind, target, _) in moves:
            if kind == "stay":
                continue
            if kind == "explore":
                cand = [x for x in self.sites if x.sector == target and x.sid in live]
                rng = random.Random(stable_seed(self.seed, s.aid, rnd, "find"))
                if not cand or rng.random() > self.cfg.find_prob:
                    continue
                target = cand[0].sid
            if target not in live:
                continue
            s.location = target
            if kind == "follow" and self.org.bee_channel:
                st = max([st for sid, st, _ in self.dances if sid == target] or [0])
                s.recruited_by = (target, st)
                if self.org.reliability and target in self._seen_from.get(s.aid, {}):
                    s.recruited_by = (target,) + self._seen_from[s.aid][target]     # (sid, strength, sender)
            arrivals.append(s)
        counts = {}
        for s in arrivals:
            if s.aid not in self.liars:          # an unreliable scout reports from the nest; it is not at the cavity
                counts[s.location] = counts.get(s.location, 0) + 1
        decs = []
        for s in arrivals:
            site = self.sites[s.location]
            if s.aid in self.liars:
                decs.append((s, self.liar_decision(s, rnd)))
                continue
            rng = random.Random(stable_seed(self.seed, s.aid, rnd, "view"))
            if not site.available:
                seen = "Wasps have moved into this cavity; it is no longer usable."
            elif self.org.bee_channel and not self.org.assess and s.recruited_by:
                seen = (f"You followed an advertisement of strength {s.recruited_by[1]:.0f} of 10 to this cavity "
                        "and did not inspect it yourself.")
            else:
                names = rng.sample(list(WEIGHTS), self.cfg.attrs_per_visit)
                seen = " ".join(describe(n, site.attrs[n], rng) for n in names) + " " + rng.choice(DISTRACTORS)
            extra = ""
            if self.org.bee_channel or self.org.commit:
                extra = f"There are {counts[s.location] - 1} other scouts at this cavity right now.\n"
            fields = ["RATING"]
            ask = "RATING: <0-10, how good this cavity is for the colony>"
            if self.org.kind in ("bee", "ant") and self.org.graded:
                fields.append("SIGNAL")
                ask += ("\nSIGNAL: <0-10, how strongly you will advertise it at the nest>" if self.org.kind == "bee"
                        else "\nSIGNAL: <0-10, how strongly you will mark it>")
            elif self.org.kind == "beeant" and self.org.graded:
                fields += ["SIGNAL", "MARK"]
                ask += ("\nSIGNAL: <0-10, how strongly you will advertise it at the nest>"
                        "\nMARK: <0-10, how strongly you will mark it>")
            watched = self._watched.get(s.aid, {})
            if self.org.stop > 0 and s.location in watched:
                # stop signal: only against a cavity this scout saw advertised and has now inspected itself
                if s.pref == s.location:
                    own = f"Before this visit your own best cavity was this one ({s.pref_rating:.0f}/10).\n"
                elif s.pref >= 0:
                    own = f"Your own best cavity so far: the cavity {self.sites[s.pref].where} ({s.pref_rating:.0f}/10).\n"
                else:
                    own = "You have no cavity of your own that you rate well yet.\n"
                extra += (f"At the nest you watched an advertisement for this cavity (strength {watched[s.location]:.0f} "
                          f"of 10).\n{own}")
                fields.append("STOP")
                ask += ("\nSTOP: <1 to give stop signals to the scouts advertising this cavity because it is poor, "
                        "unusable or worse than your own best; 0 otherwise>")
            lvl = self.pheromone.get(s.location, 0.0)
            if self.org.noentry > 0 and lvl >= 0.5:
                # no-entry signal: only on a cavity whose marks a scout at the nest can sense
                extra += f"Marks toward this cavity had strength {lvl:.1f} at the nest.\n"
                fields.append("AVOID")
                ask += ("\nAVOID: <1 to leave a no-entry mark here because this cavity is poor or unusable, which "
                        "weakens the marks toward it; 0 otherwise>")
            want_msg = self.org.kind in ("broadcast", "hierarchy", "board")
            if want_msg:
                ask += "\nMESSAGE: <one sentence for the others about this cavity>"
            body = (f"Round {rnd + 1} of {self.cfg.rounds}. You reached the cavity {site.where}.\n{seen}\n{extra}"
                    f"\n{FORMAT_RULES}\n{ask}")
            d = Decision(s.aid, rnd * 2 + 1, self.system(), body, 1, tuple(fields), want_message=want_msg, default=1)
            decs.append((s, d))
        self.engine.run([d for s, d in decs if s.aid not in self.liars])
        return decs, counts

    def liar_decision(self, s: Scout, rnd: int) -> Decision:
        """An unreliable scout's report: the same claim every round, whatever the design, and no LLM call."""
        want_msg = self.org.kind in ("broadcast", "hierarchy", "board")
        d = Decision(s.aid, rnd * 2 + 1, "", "", 1, ("RATING",), want_message=want_msg, default=1)
        d.out = {"decision": 1, "rating": 10.0, "signal": 10.0, "mark": 10.0, "parsed": True, "liar": True}
        if want_msg:
            d.out["message"] = LIAR_MESSAGE
        d.raw = "scripted"
        return d

    # ---------------------------------------------------------------- one round
    def step(self, rnd: int):
        if self.cfg.drift == "loss" and rnd == self.cfg.rounds // 2 and self.lost_sid is None:
            prefs = [s.pref for s in self.scouts if s.pref >= 0]
            top = max(sorted(set(prefs)), key=prefs.count) if prefs else max(self.live_sites(rnd), key=lambda x: x.q).sid
            self.sites[top].available = False      # the colony's current favourite (else the best cavity) is taken
            self.lost_sid = top
        moves = self.nest_decisions(rnd)
        if self.decision is not None:
            return
        decs, counts = self.visit_decisions(rnd, moves)
        # ---- channel updates
        if self.org.ant_channel:
            for sid in list(self.pheromone):
                self.pheromone[sid] *= (1 - self.org.evaporation)
        new_dances, msgs, stops, avoids = [], [], [], []
        for s, d in decs:
            rating = d.out.get("rating")
            rating = 5.0 if rating is None else rating
            signal = d.out.get("signal")
            signal = rating if signal is None else signal
            mark = d.out.get("mark")
            mark = rating if mark is None else mark
            sid = s.location
            s.memory[sid] = (rating, rnd + 1)
            if not self.sites[sid].available:
                s.memory[sid] = (0.0, rnd + 1)
                rating = signal = mark = 0.0
            if "STOP" in d.fields and (d.out.get("stop") or 0) >= 0.5:
                stops.append((sid, s.aid))
            if "AVOID" in d.fields and (d.out.get("avoid") or 0) >= 0.5:
                avoids.append((sid, s.aid))
            if self.org.reliability and len(s.recruited_by) == 3 and s.recruited_by[0] == sid and self.org.assess:
                # a follower that inspected the advertised cavity confirms the advertisement when its own rating is
                # within 3 points of the advertised strength or above it
                st, sender = s.recruited_by[1], s.recruited_by[2]
                rec = self.record.setdefault(sender, [0, 0])
                rec[1] += 1
                rec[0] += int(rating >= st - 3)
            best = max(s.memory.items(), key=lambda kv: (kv[1][0], kv[1][1]))
            s.pref, s.pref_rating = best[0], best[1][0]
            if s.pref_rating < 1:
                s.pref = -1
            if self.org.bee_channel:
                strength = (signal if self.org.graded else (5.0 if rating >= 5 else 0.0))
                rep = s.dance_repeats.get(sid, 0)
                strength *= (1 - self.org.attrition) ** rep
                s.dance_repeats[sid] = rep + 1
                if strength >= 1:
                    new_dances.append((sid, strength, s.aid))
            if self.org.ant_channel:
                dep = ((signal if self.org.kind == "ant" else mark) if self.org.graded
                       else (5.0 if rating >= 5 else 0.0)) / 10.0
                self.pheromone[sid] = self.pheromone.get(sid, 0.0) + dep
            if d.want_message:
                msgs.append((s.aid, sid, f"about the cavity {self.sites[sid].where}: " + (d.out.get("message") or f"rated {rating:.0f}/10")))
        if self.org.noentry > 0 and avoids:
            # every no-entry signal weakens the marks toward that cavity by the no-entry fraction
            for sid, _ in avoids:
                if sid in self.pheromone:
                    self.pheromone[sid] *= (1 - self.org.noentry)
            self.noentry_log += [(rnd + 1, sid, aid) for sid, aid in avoids]
        if self.org.stop > 0:
            # every stop signal against a cavity weakens each other scout's advertisement for it by the stop fraction
            weakened = []
            for sid, st, aid in new_dances:
                n = sum(1 for x, a in stops if x == sid and a != aid)
                st *= (1 - self.org.stop) ** n
                if st >= 1:
                    weakened.append((sid, st, aid))
            new_dances = weakened
            self.stops += [(rnd + 1, sid, aid) for sid, aid in stops]
        if self.org.bee_channel:
            self.dances = new_dances
            if self.org.quorum and self.decision is None and self.commit_allowed(rnd):
                q = max(3, math.ceil(0.5 * self.cfg.n_agents))
                for sid, c in sorted(counts.items(), key=lambda kv: -kv[1]):
                    here = [d.out.get("rating") or 0 for s, d in decs if s.location == sid and s.aid not in self.liars]
                    if c >= q and sum(here) / len(here) >= 5 and self.sites[sid].available:
                        self.decision = (sid, rnd, "quorum")
                        break
        if self.org.commit and self.org.quorum and self.decision is None and self.commit_allowed(rnd):
            # quorum commitment for designs other than the bee (flock-quorum): the bee rule
            q = max(3, math.ceil(0.5 * self.cfg.n_agents))
            for sid, c in sorted(counts.items(), key=lambda kv: -kv[1]):
                here = [d.out.get("rating") or 0 for s, d in decs if s.location == sid and s.aid not in self.liars]
                if c >= q and sum(here) / len(here) >= 5 and self.sites[sid].available:
                    self.decision = (sid, rnd, "quorum")
                    break
        if self.cfg.consensus and self.decision is None and self.commit_allowed(rnd):
            prefs = [s.pref for s in self.scouts if s.pref >= 0 and self.sites[s.pref].available and s.aid not in self.liars]
            if prefs:
                top = max(sorted(set(prefs)), key=prefs.count)
                if prefs.count(top) >= math.ceil(self.cfg.consensus * self.cfg.n_agents - 1e-9):
                    self.decision = (top, rnd, "consensus")
        if self.org.kind in ("broadcast", "hierarchy", "board"):
            self.messages = msgs
        prov = self.provisional()
        self.trace.append({"round": rnd + 1, "prefs": [s.pref for s in self.scouts],
                           "visits": {str(k): v for k, v in counts.items()},
                           "provisional": prov, "calls": self.engine.calls,
                           "prov_q": self.sites[prov].q if prov is not None and self.sites[prov].available else 0.0,
                           "best_q": self.best_q(rnd)})
        if self.org.stop > 0:
            self.trace[-1]["stops"] = [sid for sid, _ in stops]

    def provisional(self):
        # the colony only knows what its scouts have seen; unreliable scouts do not vote
        prefs = [s.pref for s in self.scouts if s.pref >= 0 and s.aid not in self.liars]
        if not prefs:
            return None
        return max(set(prefs), key=lambda p: (prefs.count(p), sum(s.pref_rating for s in self.scouts
                                                                    if s.pref == p and s.aid not in self.liars)))

    def run(self) -> dict:
        rnd = 0
        for rnd in range(self.cfg.rounds):
            self.step(rnd)
            if self.decision is not None:
                break
        if self.decision is None:
            p = self.provisional()
            self.decision = (p, self.cfg.rounds - 1, "plurality") if p is not None else (None, self.cfg.rounds - 1, "none")
        sid, when, how = self.decision
        bq = self.best_q(self.cfg.rounds)
        chosen_q = self.sites[sid].q if sid is not None and self.sites[sid].available else 0.0
        # efficiency: colony accuracy of the provisional choice after each round, held after a commitment
        curve = []
        for t in self.trace:
            curve.append(t["prov_q"] / t["best_q"])
        while len(curve) < self.cfg.rounds:
            curve.append(chosen_q / bq)
        support = sum(1 for s in self.scouts if s.pref == sid) / len(self.scouts) if sid is not None else 0.0
        best_sid = max((s for s in self.live_sites(self.cfg.rounds) if s.available), key=lambda s: s.q).sid
        res = {"score": chosen_q / bq, "best_chosen": float(sid == best_sid), "decision_round": when + 1,
                "how": how, "auc": sum(curve) / len(curve), "support": support,
                "explored": len({sid for s in self.scouts for sid in s.memory}) / len(self.live_sites(self.cfg.rounds)),
                "chosen": sid, "best": best_sid, "lost": self.lost_sid, "missing_orders": self.missing_orders,
                "failed_commits": self.failed_commits,
                "decoy_chosen": float(self.cfg.decoy and sid == self.cfg.k_sites - 1), "trace": self.trace}
        if self.org.stop > 0:
            res["stop_signals"] = [list(x) for x in self.stops]
        if self.org.noentry > 0:
            res["noentry_signals"] = [list(x) for x in self.noentry_log]
        if self.org.reliability:
            res["record"] = {str(k): list(v) for k, v in sorted(self.record.items())}
        if self.cfg.liars:
            res["liars"] = sorted(self.liars)
            res["liar_target"] = self.liar_target
            res["target_chosen"] = float(sid is not None and sid == self.liar_target)
            res["target_q"] = self.sites[self.liar_target].q / bq
        if self.cfg.exposure:
            res["quality"] = res["score"]
            res["score"] = res["quality"] * (1 - self.cfg.exposure * res["decision_round"])
        return res
