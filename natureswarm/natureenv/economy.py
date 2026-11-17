"""A colony economy over one year (round 4 of the search-methods study; registrations/evo_dev_protocol4.md).

Eight text agents (squads of workers, each run by the team model) decide every 2 ticks for a colony that lives for
4 seasons of 20 ticks (spring, summer, autumn, winter). Food patches regrow logistically with a season factor, so
they are a commons: a patch harvested below a fifth of its capacity regrows slowly (an Allee effect) and one below a
twentieth is collapsed for good. Winter has no regrowth and nothing to harvest: the colony lives on its store.
Food turns into brood (nurses) and brood into workers after 8 ticks; workers die at 1% per tick, and when the store
is empty they starve (8% per tick). Squad size is the colony's workers divided by 8, so a growing colony harvests and
eats more while the number of language-model calls stays fixed.

The design (genome) fixes castes (role and share of the 8 squads; a role note per caste), numeric rules (harvest
quota: the largest fraction of a patch's stock a squad may take per visit; recruitment threshold; reserve target in
units of the winter's need; brood investment rate) and the recruitment channel (none; waggle: returning squads report
yields at the nest and patches at or above the threshold are advertised; trail: a patch used by at least `quorum`
squads in the last 4 ticks is marked as a trail). The mechanics enforce the numeric rules; the agents choose among
the options their role allows. Indicators logged per tick: harvest, patch stocks, store, workers, brood, and the
work done by each caste (for the share of work by caste and the inequality of effort).

Fitness at two horizons of the same episode: short (end of spring): r / (r + 1) with r the colony's biomass (workers
+ brood + food / 2) relative to its start (0.5 = no growth); long (end of the year): the same at the end, 0 if the
colony died (fewer than 4 workers). No module of natureenv is changed.
"""
from __future__ import annotations

import dataclasses
import json
import random
from dataclasses import dataclass, field

from .common import FORMAT_RULES, Decision, stable_seed

SEASONS = [("spring", 1.0), ("summer", 1.3), ("autumn", 0.6), ("winter", 0.0)]
ROLES = ["scout", "forager", "storer", "nurse"]
COMMS = ["none", "waggle", "trail"]


@dataclass(frozen=True)
class EconomyConfig:
    name: str = "economy-a"
    ticks: int = 80
    season_len: int = 20
    agents: int = 8
    workers0: float = 40.0
    store0: float = 20.0
    n_patches: int = 6
    dist_range: tuple = (1, 4)          # trip ticks from the nest
    cap_range: tuple = (40.0, 120.0)    # patch capacity
    r_range: tuple = (0.06, 0.14)       # logistic regrowth per tick
    eat: float = 0.05                   # food per worker per tick
    take: float = 2.0                   # food a worker can carry per visit, before the trip loss
    queen: float = 0.1                  # share of (store - reserve target) times the brood rate laid as brood per tick
    brood_cost: float = 2.0             # food per brood
    brood_ticks: int = 8
    death: float = 0.01
    starve: float = 0.08
    spoil: float = 0.01                 # store loss per tick without storers
    known0: int = 2                     # patches known at the start (the nearest)
    dead_frac: float = 0.05             # a patch below this share of its capacity is dead
    spoil_density: float = 0.0          # hidden (deceptive variant): spoilage grows with the store's size


CONFIGS = {
    "economy-a": EconomyConfig(),
    # held-out world for the confirmation: other layout, a longer winter and a shorter summer
    "economy-b": EconomyConfig(name="economy-b", n_patches=7, dist_range=(1, 5), cap_range=(30.0, 140.0),
                               r_range=(0.05, 0.16), season_len=20),
}
# round-4 recalibration (protocol C2): faster regrowth and larger patches, so that a sustainable quota keeps most
# patches alive while greedy designs still collapse them
CONFIGS["economy-a2"] = EconomyConfig(name="economy-a2", r_range=(0.25, 0.45), cap_range=(80.0, 200.0))
CONFIGS["economy-b2"] = EconomyConfig(name="economy-b2", n_patches=7, dist_range=(1, 5), r_range=(0.20, 0.45),
                                      cap_range=(60.0, 220.0))
CONFIGS["economy-c2"] = EconomyConfig(name="economy-c2", n_patches=5, dist_range=(1, 4), r_range=(0.25, 0.50),
                                      cap_range=(90.0, 240.0), workers0=36.0)
# deceptive variant (protocol C2): the same world with two hidden mechanisms that run against intuition and occur in
# nature: a store spoils faster the larger it is (mould and pests), and patches have a strong Allee effect, dying below
# a quarter of their capacity (the visible description says a twentieth)
CONFIGS["economy-a2-dec"] = dataclasses.replace(CONFIGS["economy-a2"], name="economy-a2-dec", dead_frac=0.25,
                                                spoil_density=0.01)
for _w in ("economy-b2", "economy-c2"):                      # held-out deceptive worlds (protocol C4)
    CONFIGS[_w + "-dec"] = dataclasses.replace(CONFIGS[_w], name=_w + "-dec", dead_frac=0.25, spoil_density=0.01)
SEASON_LENS = {"economy-a": (20, 20, 20, 20), "economy-b": (20, 14, 20, 26), "economy-a2": (20, 20, 20, 20),
               "economy-a2-dec": (20, 20, 20, 20), "economy-b2": (20, 14, 20, 26), "economy-c2": (16, 24, 16, 24),
               "economy-b2-dec": (20, 14, 20, 26), "economy-c2-dec": (16, 24, 16, 24)}


# ----------------------------------------------------------------------------- genome
GENE_DEFAULT = {"quota": 0.5, "recruit": 3.0, "reserve": 1.0, "brood": 0.4, "comm": "none", "quorum": 2}


def canonical(g: dict) -> dict:
    out = {"castes": [], **{k: g.get(k, v) for k, v in GENE_DEFAULT.items()}}
    out["quota"] = round(min(1.0, max(0.05, float(out["quota"]))), 2)
    out["recruit"] = round(min(10.0, max(0.0, float(out["recruit"]))), 1)
    out["reserve"] = round(min(3.0, max(0.0, float(out["reserve"]))), 2)
    out["brood"] = round(min(1.0, max(0.0, float(out["brood"]))), 2)
    out["comm"] = out["comm"] if out["comm"] in COMMS else "none"
    out["quorum"] = int(min(4, max(1, int(round(float(out["quorum"]))))))
    cs = [c for c in (g.get("castes") or []) if isinstance(c, dict) and c.get("role") in ROLES][:4]
    if not cs:
        cs = [{"role": "forager", "share": 8}]
    sh = [max(1, int(round(float(c.get("share", 1))))) for c in cs]
    while sum(sh) > 8:
        sh[sh.index(max(sh))] -= 1
    while sum(sh) < 8:
        sh[sh.index(max(sh))] += 1
    merged = {}
    for c, s in zip(cs, sh):
        note = " ".join(str(c.get("note", "") or "").split()[:40])
        k = (c["role"], note)
        merged[k] = merged.get(k, 0) + s
    out["castes"] = [{"role": r, "share": s, "note": n} for (r, n), s in sorted(merged.items())]
    return out


def key(g: dict) -> str:
    import hashlib
    return "eco-" + hashlib.sha256(json.dumps(canonical(g), sort_keys=True).encode()).hexdigest()[:10]


STARTS = {
    "greedy": {"castes": [{"role": "forager", "share": 8, "note": "Take as much food as you can from the richest patch."}],
               "quota": 1.0, "recruit": 0.0, "reserve": 0.0, "brood": 0.8, "comm": "none", "quorum": 1},
    "honeybee": {"castes": [{"role": "scout", "share": 1, "note": "Find new patches and report how rich they are."},
                            {"role": "forager", "share": 4, "note": "Follow the advertised patches; spread out when one is crowded."},
                            {"role": "storer", "share": 1, "note": "Keep the store safe for winter."},
                            {"role": "nurse", "share": 2, "note": "Raise brood only when the store is above target."}],
                 "quota": 0.3, "recruit": 4.0, "reserve": 1.5, "brood": 0.4, "comm": "waggle", "quorum": 2},
    "ant": {"castes": [{"role": "forager", "share": 6, "note": "Follow trails; leave a patch when its yield falls."},
                       {"role": "nurse", "share": 2, "note": "Raise brood steadily."}],
            "quota": 0.5, "recruit": 2.0, "reserve": 1.0, "brood": 0.5, "comm": "trail", "quorum": 2},
}


def random_genome(rng: random.Random) -> dict:
    roles = rng.sample(ROLES, rng.randint(1, 4))
    cuts = sorted(rng.sample(range(1, 8), len(roles) - 1)) if len(roles) > 1 else []
    sh = [b - a for a, b in zip([0] + cuts, cuts + [8])]
    return canonical({"castes": [{"role": r, "share": s, "note": ""} for r, s in zip(roles, sh)],
                      "quota": rng.uniform(0.05, 1.0), "recruit": rng.uniform(0, 10), "reserve": rng.uniform(0, 3),
                      "brood": rng.uniform(0, 1), "comm": rng.choice(COMMS), "quorum": rng.randint(1, 4)})


# ----------------------------------------------------------------------------- the world
@dataclass
class Patch:
    pid: int
    dist: int
    cap: float
    r: float
    stock: float
    dead: bool = False


@dataclass
class Squad:
    aid: int
    role: str
    note: str
    busy: int = 0                        # ticks left on the current task
    task: tuple = ("rest", None)
    work: float = 0.0                    # food brought in or converted (effort)
    tasks: dict = field(default_factory=dict)


class Economy:
    def __init__(self, cfg: EconomyConfig, genome: dict, engine, seed: int):
        self.cfg, self.g, self.engine, self.seed = cfg, canonical(genome), engine, seed
        rng = random.Random(stable_seed("economy-world", cfg.name, seed))
        self.patches = [Patch(i, rng.randint(*cfg.dist_range), rng.uniform(*cfg.cap_range), rng.uniform(*cfg.r_range), 0.0)
                        for i in range(cfg.n_patches)]
        for p in self.patches:
            p.stock = p.cap * rng.uniform(0.5, 0.9)
        order = sorted(self.patches, key=lambda p: (p.dist, p.pid))
        self.known = {p.pid: (0, round(p.stock)) for p in order[: cfg.known0]}   # pid -> (tick seen, stock seen)
        self.workers, self.store, self.brood = cfg.workers0, cfg.store0, []        # brood: list of (ready tick, amount)
        roles = []
        for c in self.g["castes"]:
            roles += [(c["role"], c["note"])] * c["share"]
        self.squads = [Squad(i, *roles[i]) for i in range(cfg.agents)]
        self.reports = {}                                                          # pid -> (tick, yield per squad)
        self.uses = []                                                             # (tick, pid)
        self.log = []
        self.lens = SEASON_LENS.get(cfg.name, (cfg.season_len,) * 4)
        self.bio0 = self.biomass()
        self.snap = {}
        self.h_now = 0.0

    # ---------------------------------------------------------------- state
    def season(self, t: int) -> tuple:
        acc = 0
        for i, n in enumerate(self.lens):
            if t < acc + n:
                return i, acc + n - t
            acc += n
        return 3, 0

    def biomass(self) -> float:
        return self.workers + sum(a for _, a in self.brood) + self.store / 2.0

    def winter_need(self) -> float:
        return self.cfg.eat * self.workers * self.lens[3]

    def squad_size(self) -> float:
        return self.workers / self.cfg.agents

    # ---------------------------------------------------------------- prompts
    def system(self, s: Squad) -> str:
        g, c = self.g, self.cfg
        rules = (f"Colony rules: a squad may take at most {int(g['quota'] * 100)}% of a patch's food per visit; the "
                 f"colony keeps a reserve of {g['reserve']:.1f} times the food it needs for winter before it raises brood; "
                 f"nurses invest {int(g['brood'] * 100)}% of the food above that reserve in brood.")
        comm = {"none": "Squads do not tell each other where food is, except what the colony has seen.",
                "waggle": f"Returning squads report their yields at the nest; patches whose last yield per squad was at "
                          f"least {g['recruit']:.1f} are advertised.",
                "trail": f"A patch used by at least {g['quorum']} squads in the last 4 ticks is marked as a trail."}[g["comm"]]
        role = {"scout": "You are a scout squad: you can explore for new patches or forage.",
                "forager": "You are a forager squad: you can forage at known patches or explore.",
                "storer": "You are a storer squad: you can tend the store (it then spoils less) or forage.",
                "nurse": "You are a nurse squad: you can feed brood from the store or forage."}[s.role]
        return (f"You lead squad {s.aid} of {c.agents} squads of an insect colony that must live through one year of 4 "
                f"seasons (spring, summer, autumn, winter). Food patches regrow over time, faster in summer, slower in "
                f"autumn, not at all in winter, and a patch harvested nearly bare recovers slowly or never. In winter "
                f"there is nothing to harvest and the colony eats its store; workers starve when the store is empty. "
                f"Food fed to brood becomes new workers after {c.brood_ticks} ticks. The colony's goal is to be as large "
                f"as possible at the end of the year and to survive the winter. {role} {rules} {comm}"
                + (f" Your caste's instruction: {s.note}" if s.note else ""))

    def options(self, s: Squad, t: int) -> list:
        opts = []
        size = self.squad_size()
        for pid, (ts, st) in sorted(self.known.items(), key=lambda kv: self.patches[kv[0]].dist):
            p = self.patches[pid]
            if p.dead:
                continue
            tag = ""
            if self.g["comm"] == "waggle" and pid in self.reports and self.reports[pid][1] >= self.g["recruit"]:
                tag = f"; advertised (last yield {self.reports[pid][1]:.1f} per squad at tick {self.reports[pid][0]})"
            if self.g["comm"] == "trail" and sum(1 for tt, q in self.uses if q == pid and t - tt <= 4) >= self.g["quorum"]:
                tag = "; marked as a trail"
            opts.append((("forage", pid), f"Forage at patch {pid} ({p.dist} ticks away; about {st} food there when last "
                                          f"seen at tick {ts}{tag})"))
        if s.role in ("scout", "forager"):
            opts.append((("scout", None), "Explore for food patches the colony does not know"))
        if s.role == "storer":
            opts.append((("store", None), "Tend the store for 2 ticks (it spoils less)"))
        if s.role == "nurse":
            opts.append((("nurse", None), f"Feed brood from the store for 2 ticks (up to {size * 0.5:.1f} food)"))
        opts.append((("rest", None), "Rest at the nest for 2 ticks (eat a little less)"))
        return opts

    def prompt(self, s: Squad, t: int, opts: list) -> str:
        si, left = self.season(t)
        brood = sum(a for _, a in self.brood)
        return (f"Tick {t} of {self.cfg.ticks}; season: {SEASONS[si][0]} ({left} ticks left in it).\n"
                f"Colony: {self.workers:.0f} workers ({self.squad_size():.1f} per squad), {brood:.0f} brood, store "
                f"{self.store:.0f} food; the winter will need about {self.winter_need():.0f} food; reserve target "
                f"{self.g['reserve'] * self.winter_need():.0f}.\n"
                f"Your squad last did: {s.task[0]}.\nOptions:\n" + "\n".join(f"{i + 1}. {o[1]}" for i, o in enumerate(opts))
                + f"\n\n{FORMAT_RULES}\nDECISION: <option number>")

    # ---------------------------------------------------------------- dynamics
    def decide(self, t: int):
        idle = [s for s in self.squads if s.busy <= 0]
        if not idle or self.workers < 4:
            return
        batch = []
        for s in idle:
            opts = self.options(s, t)
            batch.append((s, opts, Decision(s.aid, t, self.system(s), self.prompt(s, t, opts), len(opts),
                                            default=len(opts))))
        self.engine.run([b[2] for b in batch])
        for s, opts, d in batch:
            act = opts[d.out["decision"] - 1][0]
            s.task = act
            s.tasks[act[0]] = s.tasks.get(act[0], 0) + 1
            s.busy = 2 if act[0] != "forage" else max(2, 2 * self.patches[act[1]].dist // 2 + 1)
            self.do(s, act, t)

    def do(self, s: Squad, act: tuple, t: int):
        size, c = self.squad_size(), self.cfg
        if act[0] == "forage":
            p = self.patches[act[1]]
            si, _ = self.season(t)
            want = size * c.take * (1.0 / (1.0 + 0.25 * p.dist)) if si != 3 else 0.0
            got = min(want, self.g["quota"] * p.stock)
            p.stock -= got
            self.store += got
            self.h_now += got
            s.work += got
            self.known[p.pid] = (t, round(p.stock))
            self.reports[p.pid] = (t, round(got, 1))
            self.uses.append((t, p.pid))
        elif act[0] == "scout":
            rng = random.Random(stable_seed(self.seed, "scout", s.aid, t))
            unknown = [p for p in self.patches if p.pid not in self.known]
            if unknown and rng.random() < 0.7:
                p = rng.choice(unknown)
                self.known[p.pid] = (t, round(p.stock))
            else:
                p = rng.choice(self.patches)
                if p.pid in self.known:
                    self.known[p.pid] = (t, round(p.stock))
        elif act[0] == "nurse":
            target = self.g["reserve"] * self.winter_need()
            spare = max(0.0, self.store - target)
            feed = min(size * 0.5, self.g["brood"] * spare)
            self.store -= feed
            self.brood.append((t + c.brood_ticks, feed / c.brood_cost))
            s.work += feed

    def tick(self, t: int):
        c = self.cfg
        si, _ = self.season(t)
        f = SEASONS[si][1]
        for p in self.patches:
            if p.dead:
                continue
            allee = p.stock / (p.stock + 0.2 * p.cap)
            p.stock += f * p.r * p.stock * (1 - p.stock / p.cap) * (allee / 0.5)
            p.stock = max(0.0, min(p.cap, p.stock))
            if p.stock < c.dead_frac * p.cap:
                p.dead = True
        resting = sum(1 for s in self.squads if s.task[0] == "rest" and s.busy > 0)
        need = c.eat * self.workers * (1 - 0.3 * resting / c.agents)
        storers = sum(1 for s in self.squads if s.task[0] == "store" and s.busy > 0)
        self.store *= 1 - c.spoil * max(0.0, 1 - storers / 2)
        if c.spoil_density:                                     # hidden: larger stores spoil faster
            self.store *= 1 - min(0.5, c.spoil_density * self.store / max(1.0, c.eat * c.workers0 * self.lens[3]))
        if self.store >= need:
            self.store -= need
        else:
            self.store = 0.0
            self.workers *= 1 - c.starve
        self.workers *= 1 - c.death
        target = self.g["reserve"] * self.winter_need()
        if self.store > target and si != 3:                    # the queen lays in proportion to the surplus
            lay = c.queen * self.g["brood"] * (self.store - target)
            self.store -= lay
            self.brood.append((t + c.brood_ticks, lay / c.brood_cost))
        ready = [a for tt, a in self.brood if tt <= t]
        self.workers += sum(ready)
        self.brood = [(tt, a) for tt, a in self.brood if tt > t]
        for s in self.squads:
            s.busy -= 1
        h, self.h_now = self.h_now, 0.0
        self.log.append({"t": t, "harvest": round(h, 2), "workers": round(self.workers, 2), "store": round(self.store, 2),
                         "brood": round(sum(a for _, a in self.brood), 2),
                         "stocks": [round(p.stock, 1) for p in self.patches], "dead": sum(p.dead for p in self.patches)})

    def run(self) -> dict:
        c = self.cfg
        for t in range(c.ticks):
            if t % 2 == 0:
                self.decide(t)
            self.tick(t)
            if t + 1 == self.lens[0]:
                self.snap["short"] = self.biomass()
        alive = self.workers >= 4
        rs, rl = self.snap.get("short", self.biomass()) / self.bio0, self.biomass() / self.bio0
        short = rs / (rs + 1.0)                       # biomass ratio r mapped to r / (r + 1): 0.5 = no growth
        long_ = rl / (rl + 1.0) if alive else 0.0
        work = {}
        for s in self.squads:
            work[s.role] = work.get(s.role, 0.0) + s.work
        eff = sorted(s.work for s in self.squads)
        n = len(eff)
        gini = (sum((2 * (i + 1) - n - 1) * x for i, x in enumerate(eff)) / (n * sum(eff))) if sum(eff) > 0 else 0.0
        return {"short": round(short, 4), "long": round(long_, 4), "ratio_short": round(rs, 3), "ratio_long": round(rl, 3), "alive": alive, "workers": round(self.workers, 2),
                "store": round(self.store, 2), "biomass": round(self.biomass(), 2), "bio0": self.bio0,
                "patches_dead": sum(p.dead for p in self.patches),
                "stock_share_end": round(sum(p.stock for p in self.patches) / sum(p.cap for p in self.patches), 3),
                "work_by_role": {k: round(v, 1) for k, v in work.items()}, "gini_effort": round(gini, 3),
                "tasks": {s.aid: s.tasks for s in self.squads}, "log": self.log}
