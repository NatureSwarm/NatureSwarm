"""Levels of selection when cooperation is costly (pre-registered in registrations/prereg_levels_costly.md).

The first levels-of-selection study (rescueenv/levels.py, registrations/prereg_levels_selection.md) found no effect
of the level of selection and measured why: sharing a find raised teammates' credit at no detectable cost to the
sharer, and relay duty was almost never chosen, so individual selection had no social dilemma to exploit. This module
keeps that study's team (Mosaic, roost-v1), genes, credit, operators and statistics (it imports them from
rescueenv/levels.py and changes none of them) and adds worlds in which one cooperative act costs the actor time that
it could spend rescuing, while it helps the others. Three candidates are checked in a fixed order; in each one gene
is free to evolve and the other two are on in every drone:

relay   world costly-relay: radios reach 6 cells (base and drones) and batteries last the whole mission, so reports
        and calls for a second drone reach the base and the team in the field only through drones that hold relay
        posts or meet by chance. Four posts lie 6 cells north, east, south and west of base; a post is requested by
        the base when drones beyond it, in its direction, are out of range of the base network (one post at a time). relay on: when a post is requested, the
        idle drone with the gene nearest to it takes the duty, enforced in code (no model call): it flies to the post
        and holds it for 8 ticks, and cannot rescue meanwhile. relay off: it never takes the duty (nor the generic
        relay option of Mosaic).
help    world costly-help: three clusters of six victims on open ground and six single victims trapped under rubble,
        each needing two drones working together for 4 ticks. help on: the drone is shown calls for a second drone and is offered sites
        reported by others where only trapped victims wait. help off: it is shown no call and is offered no site
        reported by others where only trapped victims wait (its own finds and its own calls are unchanged).
share   world costly-share: finds are scarce (two clusters of eight victims, no single victims, a 40-tick mission),
        so a site entered into the record is often reached by its readers before the finder has rescued everyone.
        share on/off as in rescueenv/levels.py.

Credit (individual fitness) is the levels rule ("split": 1 per victim rescued on open ground, 0.5 to each of two
rescuers of a trapped victim) and is never retuned; robustness rules "first" (the rescuer that arrived first takes
the trapped victim) and "both" (each rescuer of a trapped victim takes 1). Relaying earns nothing by itself.

In the unchanged worlds (rescue-clustered and the other standard missions) a team with every gene on is the
hand-made Mosaic exactly (tests/test_levels_costly.py replays stored Mosaic episodes from the call cache).
"""
from __future__ import annotations

import dataclasses
import math
import random
from dataclasses import dataclass
from types import SimpleNamespace


from natureswarm.natureenv.common import bearing, stable_seed

from . import levels as L
from .mission import RescueConfig, RescueMission
from .orgs import ORGS as BASE_ORGS
from .roost import ORGS as ROOST_ORGS, VERSIONS as ROOST_VERSIONS
from .world import cheb, on_base, place

GENES = L.GENES                     # ("share", "help", "relay")
ALL_ON = L.ALL_ON
N_DRONES, N_TEAMS, POP = L.N_DRONES, L.N_TEAMS, L.POP
CREDIT_RULES = ("split", "first", "both")


# ----------------------------------------------------------------------------- worlds
@dataclass(frozen=True)
class Extra:
    """World rules added by this study (the defaults change nothing)."""
    trapped: str = "random"         # "random": the standard draw; "singles": exactly the single victims are trapped
    posts: tuple = ()               # relay posts (cells); the base requests them when the network is broken
    post_hold: int = 8              # ticks a post is held once reached
    max_posts: int = 1              # posts held (or flown to) at once
    help_strict: bool = False       # help off also hides sites reported by others where only trapped victims wait
    trapped_work: int = 2           # ticks two drones must work together to free a trapped victim (standard: 2)


POSTS4 = ((0, 6), (6, 0), (0, -6), (-6, 0))          # north, east, south, west of base

WORLDS = {
    # candidate relay: short radios (base and drones, 6 cells) and batteries that last the mission (drones need not
    # meet at base), the clustered victims of the standard world, one slow fire
    "costly-relay": RescueConfig("costly-relay", "costly", comms=6.0, battery=60),
    "costly-relay-fire3": RescueConfig("costly-relay-fire3", "costly", comms=6.0, battery=60, fire_ignitions=3,
                                       fire_p=0.055),
    # candidate help: three open-ground clusters of six, six single victims trapped under rubble (4 ticks of work)
    "costly-help": RescueConfig("costly-help", "costly", clusters=(6, 6, 6), singles=6),
    "costly-help-fire3": RescueConfig("costly-help-fire3", "costly", clusters=(6, 6, 6), singles=6, fire_ignitions=3,
                                      fire_p=0.055),
    # candidate share: scarce finds (two clusters of eight, no single victims, none trapped) in a 40-tick mission
    "costly-share": RescueConfig("costly-share", "costly", ticks=40, clusters=(8, 8), singles=0, trapped_share=0.0),
    "costly-share-fire3": RescueConfig("costly-share-fire3", "costly", ticks=40, clusters=(8, 8), singles=0,
                                       trapped_share=0.0, fire_ignitions=3, fire_p=0.055),
}
EXTRA = {
    "costly-relay": Extra(posts=POSTS4, max_posts=1), "costly-relay-fire3": Extra(posts=POSTS4, max_posts=1),
    "costly-help": Extra(trapped="singles", help_strict=True, trapped_work=4),
    "costly-help-fire3": Extra(trapped="singles", help_strict=True, trapped_work=4),
}
UNSEEN = {"costly-relay": "costly-relay-fire3", "costly-help": "costly-help-fire3", "costly-share": "costly-share-fire3"}


def mission_config(mission: str) -> RescueConfig:
    return WORLDS[mission] if mission in WORLDS else L.mission_config(mission)


def extra_of(mission: str) -> Extra:
    return EXTRA.get(mission, Extra())


def apply_world(m: RescueMission, extra: Extra):
    """World rules that act on the truth (the same for every team, including the coordinator anchor)."""
    if extra.trapped == "singles":
        for s in m.sites:
            for v in s.victims:
                m.victims[v].trapped = s.group == "single"


# ----------------------------------------------------------------------------- candidates
CANDIDATES = {
    "relay": SimpleNamespace(name="relay", free=(2,), gene=2, world="costly-relay", unseen="costly-relay-fire3",
                             label="relay free (share and help on); short radios and relay posts"),
    "help": SimpleNamespace(name="help", free=(1,), gene=1, world="costly-help", unseen="costly-help-fire3",
                            label="help free (share and relay on); eight trapped single victims"),
    "share": SimpleNamespace(name="share", free=(0,), gene=0, world="costly-share", unseen="costly-share-fire3",
                             label="share free (help and relay on); scarce finds, 40-tick mission"),
}
CANDIDATE_ORDER = ["relay", "help", "share"]


def cooperator(cand) -> tuple:
    return ALL_ON


def defector(cand) -> tuple:
    return tuple(0 if i in cand.free else 1 for i in range(3))


def cooperation(g, cand) -> float:
    return L.cooperation(g, cand)


# ----------------------------------------------------------------------------- the mission
class CostlyRescue(L.LevelsRescue):
    """LevelsRescue (roost-v1 with per-drone genes) with this study's world rules. Every addition is a world rule
    switched on by the world's Extra (absent in the standard worlds), a gene's effect (absent when the gene is on) or
    a log that changes no behaviour."""

    def __init__(self, cfg, org, engine, seed, spec, genomes, extra: Extra = Extra()):
        self.extra = extra
        super().__init__(cfg, org, engine, seed, spec, genomes)
        apply_world(self, extra)
        if extra.trapped_work != 2 and cfg.phantoms:
            raise ValueError("trapped_work is not defined for phantom sites")
        n = cfg.n_drones
        self.finder = {}                           # sid -> first drone that saw victims there itself (log)
        self.cl = {k: [0] * n for k in ("post_duties", "post_ticks", "hold_ticks", "relay_ticks", "post_declined",
                                        "trapped_sites_hidden")}
        self.post_requests = 0
        self.post_log = []                         # [tick, post, aid] of every duty taken

    # ---------------------------------------------------------------- prompt text (the same for every genome)
    def system(self, d) -> str:
        text = super().system(d)
        if self.extra.trapped_work != 2:
            text += (" Freeing a victim trapped under rubble takes two drones working there together for "
                     f"{self.extra.trapped_work} ticks.")
        if self.extra.posts:
            text += (" Relay posts lie 6 cells north, east, south and west of base. When drones beyond a post are out "
                     "of range of the base network, the base asks for a drone to hold that post; a drone that takes "
                     f"the duty flies there and holds it for {self.extra.post_hold} ticks.")
        return text

    def status(self, o) -> str:
        if o.alive and not o.idle and o.task is not None and o.task["kind"] == "post":
            return ("holding" if o.pos == o.task["pos"] else "flying to") + f" the relay post {place(o.task['pos'])}"
        return super().status(o)

    # ---------------------------------------------------------------- logs
    def observe(self, d, s, t: int):
        super().observe(d, s, t)
        k = d.known[s.sid]
        if s.sid not in self.finder and k.waiting > 0 and not s.fake:
            self.finder[s.sid] = d.aid

    def channels(self, t: int):
        super().channels(t)
        for d in self.drones:
            if d.alive and d.task is not None and not d.idle:
                if d.task["kind"] == "post":
                    self.cl["post_ticks"][d.aid] += 1
                    self.cl["hold_ticks"][d.aid] += int(d.pos == d.task["pos"])
                elif d.task["kind"] == "relay":
                    self.cl["relay_ticks"][d.aid] += 1

    # ---------------------------------------------------------------- the help gene, strict form (help_strict)
    def options(self, d, t: int):
        opts, text = super().options(d, t)
        if self.extra.help_strict and not self.help(d):
            keep = []
            for o in opts:
                if o[0] == "site" and o[1][2] == "roost":
                    new, _, _ = self.site_state(d, o[1][0])
                    if new is not None and new[0] == 0 and new[1] > 0:
                        self.cl["trapped_sites_hidden"][d.aid] += 1
                        self.counts["roost_offers"] -= 1
                        self.audit["site_options"] -= 1
                        continue
                keep.append(o)
            opts = keep
        return opts, text

    # ---------------------------------------------------------------- relay posts (the relay gene, enforced in code)
    def requested_posts(self, t: int, held: set) -> list:
        """Posts the base asks for: not held, and some living drone beyond the post in its direction (within 45
        degrees of its bearing, farther from base than the post) is out of range of the base network. Ordered by the
        number of such drones, then by post."""
        if self.down(t):
            return []
        out = []
        for pi, p in enumerate(self.extra.posts):
            if pi in held:
                continue
            pb = bearing(p[0], p[1])
            n = 0
            for d in self.drones:
                if not d.alive or on_base(d.pos) or self.connected.get(d.aid):
                    continue
                if cheb(d.pos, (0, 0)) <= cheb(p, (0, 0)):
                    continue
                db = bearing(d.pos[0], d.pos[1])
                if min(abs(db - pb), 360 - abs(db - pb)) <= 45:
                    n += 1
            if n:
                out.append((-n, pi))
        return [pi for _, pi in sorted(out)]

    def assign_posts(self, t: int):
        if not self.extra.posts:
            return
        held = {d.task["post"] for d in self.drones if d.alive and d.task is not None and d.task["kind"] == "post"}
        for pi in self.requested_posts(t, held):
            if len(held) >= self.extra.max_posts:
                break
            self.post_requests += 1
            p = self.extra.posts[pi]
            cands = sorted((d for d in self.drones if d.alive and d.idle), key=lambda d: (cheb(d.pos, p), d.aid))
            for d in cands:
                need = (math.ceil(cheb(d.pos, p) / self.cfg.speed) + self.extra.post_hold
                        + math.ceil(cheb(p, (0, 0)) / self.cfg.speed) + 2)
                if d.battery < need:
                    continue
                if not self.relay(d):
                    self.cl["post_declined"][d.aid] += 1
                    continue
                d.idle, d.notes = False, [f"The base asked you to hold the relay post {place(p)}, and you held it."]
                d.task = {"kind": "post", "post": pi, "pos": p, "until": None}
                d.tasks_done["post"] = d.tasks_done.get("post", 0) + 1
                self.cl["post_duties"][d.aid] += 1
                self.post_log.append([t, pi, d.aid])
                held.add(pi)
                break

    def decide(self, t: int):
        self.assign_posts(t)
        super().decide(t)

    def waypoint(self, d, t: int):
        if d.task["kind"] == "post":
            return None if d.pos == d.task["pos"] else d.task["pos"]
        return super().waypoint(d, t)

    def after_move(self, d, t: int, found: list):
        if d.task["kind"] != "post":
            return super().after_move(d, t, found)
        if found:
            d.notes += [f"You found the site {place(self.sites[s].pos)}: "
                        f"{self.counts_text(d.known[s].normal, d.known[s].trapped)}." for s in found]
        if d.pos == d.task["pos"] and d.task["until"] is None:
            d.task["until"] = t + self.extra.post_hold
        if d.task["until"] is not None and t + 1 >= d.task["until"]:
            self.idle(d, f"Your relay hold at the post {place(d.task['pos'])} ended.")
        elif d.task["until"] is None and d.task.get("pstuck", 0) >= 3:
            self.idle(d, "The fire blocks your way to the relay post; you could not get through for three ticks.")

    def move(self, t: int):
        for d in self.drones:                         # blocked counter for drones flying to a post
            if d.alive and d.task is not None and d.task["kind"] == "post":
                d.task["_from"] = d.pos
        super().move(t)
        for d in self.drones:
            if d.alive and d.task is not None and d.task["kind"] == "post" and "_from" in d.task:
                moved = d.pos != d.task.pop("_from")
                d.task["pstuck"] = 0 if (moved or d.pos == d.task["pos"]) else d.task.get("pstuck", 0) + 1

    # ---------------------------------------------------------------- rescue work (LevelsRescue.work; trapped_work)
    def work(self, t: int):
        if self.extra.trapped_work == 2:
            return super().work(t)
        for s in self.live_sites(t):
            present = [d for d in self.drones if d.alive and not d.idle and d.task and d.task["kind"] == "site"
                       and d.task["sid"] == s.sid and d.pos == s.pos]
            if not present:
                continue
            for d in present:
                a = self.arrived.get(d.aid)
                if a is None or a[0] is not d.task:
                    self.arrived[d.aid] = (d.task, t)
                    self.arrivals.append([t, d.aid, s.sid, d.task.get("src", "")])
            wait = [self.victims[v] for v in s.victims if self.victims[v].state == "waiting"]
            trapped = sorted([v for v in wait if v.trapped], key=lambda v: (-v.progress, v.vid))
            normal = sorted([v for v in wait if not v.trapped], key=lambda v: (-v.progress, v.vid))
            free = list(present)
            jobs = []
            for v in trapped:
                if len(free) >= 2:
                    jobs.append((v, [free.pop(0), free.pop(0)]))
            for v in normal:
                if free:
                    jobs.append((v, [free.pop(0)]))
            busy = set()
            for v, ws in jobs:
                v.progress += 1
                busy |= {w.aid for w in ws}
                if v.progress >= (self.extra.trapped_work if v.trapped else 2):
                    v.state, v.tick = "rescued", t
                    if self.first_rescue is None:
                        self.first_rescue = t
                    for w in ws:
                        w.rescued += 1
                    self.rescue_log.append([t, v.vid, s.sid, int(v.trapped), [w.aid for w in ws],
                                            [self.arrived[w.aid][1] for w in ws], [w.task.get("src", "") for w in ws]])
            n, k = self.waiting(s)
            for d in present:
                self.observe(d, s, t)
                if n + k == 0:
                    self.idle(d, f"No victim is waiting at the site {place(s.pos)} any more.")
                    self.no_entry(s.pos)
                elif d.aid in busy:
                    d.task["wait"] = 0
                else:
                    d.task["wait"] += 1
                    if d.task["wait"] > self.cfg.wait_max:
                        if n == 0 and len(present) == 1:
                            self.idle(d, f"At the site {place(s.pos)} only victims trapped under rubble remain "
                                         f"({k}), and no second drone has come to help you.")
                        else:
                            self.idle(d, f"Other drones are rescuing the remaining victims at the site {place(s.pos)}; "
                                         "there is nothing for you to do there.")

    # ---------------------------------------------------------------- results
    def run(self) -> dict:
        res = super().run()
        lv = res["levels"]
        n = self.cfg.n_drones
        lv["credit"]["both"] = credit(self.rescue_log, n, "both")
        lost_others, lost_readers = [0.0] * n, [0.0] * n
        for _, _, sid, trapped, ws, _, srcs in self.rescue_log:
            f = self.finder.get(sid)
            if f is None:
                continue
            share = 0.5 if trapped and len(ws) == 2 else 1.0 / len(ws)
            for w, src in zip(ws, srcs):
                if w != f:
                    lost_others[f] += share
                    if src == "roost":
                        lost_readers[f] += share
        res["costly"] = dict(self.cl, finder={str(k): v for k, v in self.finder.items()},
                             lost_to_others=lost_others, lost_to_readers=lost_readers,
                             found_sites=[sum(1 for v in self.finder.values() if v == i) for i in range(n)],
                             post_requests=self.post_requests, post_log=self.post_log)
        return res


class CostlyCoordinator(RescueMission):
    """The hand-made coordinator (rescueenv hierarchy, standard path) in this study's worlds: the same truth (world
    rules that act on victims); relay posts are a drone-team rule and do not apply to it (it has its own relay order)."""

    def __init__(self, cfg, org, engine, seed, extra: Extra = Extra()):
        super().__init__(cfg, org, engine, seed)
        apply_world(self, extra)


def credit(rescue_log: list, n: int, rule: str = "split") -> list:
    """Individual credit: the levels rules "split" and "first" (rescueenv/levels.py), and "both" (each of two
    rescuers of a trapped victim takes 1)."""
    if rule in ("split", "first"):
        return L.credit(rescue_log, n, rule)
    if rule != "both":
        raise ValueError(rule)
    out = [0.0] * n
    for _, _, _, trapped, ws, _, _ in rescue_log:
        for w in ws:
            out[w] += 1.0 if (trapped and len(ws) == 2) else 1.0 / len(ws)
    return out


def make(mission: str, genomes, engine, seed: int) -> CostlyRescue:
    """A Mosaic (roost-v1) team with one genome per drone in one of this study's worlds or a standard mission."""
    cfg = mission_config(mission)
    if len(genomes) != cfg.n_drones:
        cfg = dataclasses.replace(cfg, n_drones=len(genomes))
    return CostlyRescue(cfg, ROOST_ORGS["roost-v1"], engine, seed, ROOST_VERSIONS["roost-v1"], genomes,
                        extra_of(mission))


def make_coordinator(mission: str, engine, seed: int) -> CostlyCoordinator:
    return CostlyCoordinator(mission_config(mission), BASE_ORGS["hierarchy"], engine, seed, extra_of(mission))


# ----------------------------------------------------------------------------- seeds and populations
PREMISE_SEEDS = list(range(24))                 # premise checks, contextual analysis, rare mutants (one world)
HELDOUT_SEEDS = list(range(200, 216))           # training world: team j on seeds 200+j and 208+j
UNSEEN_SEEDS = list(range(300, 308))            # the world not seen in evolution: team j on seed 300+j
GENERATIONS = 8                                 # evaluated generations 0-7; the final population is generation 8
MAX_REPLICATES = 8
MU = L.MU
MIGRATION = {"G": 0.05}
REGIMES = ("I", "G", "K", "R")
REGIME_LABEL = {"I": "individual selection", "G": "group selection, mixed teams", "K": "kin (clonal) selection",
                "R": "random (drift)"}


def train_seed(rep: int, gen: int) -> int:
    """The world (and call) seed of every team of a replicate's generation, shared by all regimes (1000-9999)."""
    return 1000 + stable_seed("levels-costly-train", rep, gen) % 9000


def mixed_slots(seed: int) -> list:
    return sorted(random.Random(stable_seed("levels-costly-mix", seed)).sample(range(N_DRONES), N_DRONES // 2))


def random_team(seed: int, k: int, cand) -> list:
    rng = random.Random(stable_seed("levels-costly-random-team", cand.name, seed, k))
    return [tuple(int(rng.random() < 0.5) if i in cand.free else 1 for i in range(3)) for _ in range(N_DRONES)]


def premise_jobs(cand) -> list:
    """(label, mission, seed, team): pure cooperative and pure selfish teams, two mirrored mixed teams (4 + 4), one
    defector among cooperators and one cooperator among defectors (the mutant in slot seed % 8) and two randomized
    teams, on the candidate's world and the 24 premise seeds."""
    c, x = cooperator(cand), defector(cand)
    jobs = []
    for s in PREMISE_SEEDS:
        S = mixed_slots(s)
        j = s % N_DRONES
        jobs += [("coop", cand.world, s, [c] * N_DRONES), ("selfish", cand.world, s, [x] * N_DRONES),
                 ("mixedA", cand.world, s, [c if i in S else x for i in range(N_DRONES)]),
                 ("mixedB", cand.world, s, [x if i in S else c for i in range(N_DRONES)]),
                 ("rare_defector", cand.world, s, [x if i == j else c for i in range(N_DRONES)]),
                 ("rare_cooperator", cand.world, s, [c if i == j else x for i in range(N_DRONES)])]
        for k in (0, 1):
            jobs.append((f"random{k}", cand.world, s, random_team(s, k, cand)))
    return jobs


def initial_population(rep: int, cand) -> list:
    """Generation 0 of I, G and R (the same for all): 64 drones, the free gene on in exactly 32 of them."""
    rng = random.Random(stable_seed("levels-costly-init", cand.name, rep))
    col = [1] * (POP // 2) + [0] * (POP // 2)
    rng.shuffle(col)
    flat = [tuple(col[j] if i in cand.free else 1 for i in range(3)) for j in range(POP)]
    return [flat[k * N_DRONES:(k + 1) * N_DRONES] for k in range(N_TEAMS)]


def initial_kin(rep: int, cand) -> list:
    """Generation 0 of K: 8 clonal team genomes, the free gene on in exactly 4 of them."""
    rng = random.Random(stable_seed("levels-costly-init-kin", cand.name, rep))
    col = [1] * (N_TEAMS // 2) + [0] * (N_TEAMS // 2)
    rng.shuffle(col)
    return [[tuple(col[k] if i in cand.free else 1 for i in range(3))] * N_DRONES for k in range(N_TEAMS)]


def initial(regime: str, rep: int, cand) -> list:
    return initial_kin(rep, cand) if regime == "K" else initial_population(rep, cand)


def selection_rng(regime: str, rep: int, gen: int) -> random.Random:
    return random.Random(stable_seed("levels-costly-select", regime, rep, gen))


next_generation = L.next_generation             # the operators of the first study, unchanged
tournament, migrate, mutate = L.tournament, L.migrate, L.mutate
price, offspring_counts, sibling_share, gini = L.price, L.offspring_counts, L.sibling_share, L.gini
variance_parts, gene_freq, team_key, team_from_key = L.variance_parts, L.gene_freq, L.team_key, L.team_from_key


def mean_cooperation(teams: list, cand) -> float:
    return L.mean_cooperation(teams, cand)
