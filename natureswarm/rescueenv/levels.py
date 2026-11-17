"""Levels of selection on cooperative drones (pre-registered in registrations/prereg_levels_selection.md).

Biology uses several levels of selection as design processes: natural selection on individuals (Muir 1996: individual
selection on laying hens produced aggressive hens and poor groups), group selection on mixed groups (Muir 1996; Wade
1976, 1977), kin (clonal) selection (Hamilton 1964) and multilevel selection (Traulsen and Nowak 2006). Here each drone
of a Mosaic team (rescueenv/roost.py, roost-v1, frozen) carries three cooperative genes, enforced in code (the language
model only chooses among the options its genome allows):

share   on: the drone adds its own finds to the record it passes on: the victim sites it saw, the sites it found empty
        and the cells it searched (the roost). off: its own observations stay in its own memory and options but never
        enter the record it passes on, its searched cells are not passed on, and its status in the record names no
        site position ("heading to a victim site"); it still receives, reads and relays what the others share.
help    on: the drone is shown the calls for a second drone at trapped victims in its record (the roost). off: it is
        not shown them, and a site reported by others is not offered to it while its record holds such a call for that
        site (the roost's two-tick window). Its own calls still go out.
relay   on: the drone is offered "Hold position here as a radio relay" (the roost). off: that option is not offered.

With every gene on, a drone is a roost-v1 drone, and a team of such drones is the hand-made Mosaic exactly (same
prompts, same calls, same results; tests/test_levels.py). The system prompt is the same for every drone and never
mentions genes or credit. Prompts are the same in every regime; mutation and selection happen in code.

Individual credit (logged per drone per episode): a victim on open ground credits 1 to the drone that completes its
rescue; a trapped victim (two drones at once) credits 0.5 to each of its two rescuers (primary rule, "split"). The
robustness rule ("first"): a trapped victim credits 1 to the rescuer that reached the site first (the one that waited
and called) and 0 to the helper, 0.5 each if both arrived in the same tick. Relaying earns no credit by itself. The
rescue log keeps what any rule needs. Team fitness: fraction of victims rescued (the mission score).

Regimes (operators below): I individual selection, G group selection on mixed teams (5% migration), G25 the same with
25% migration (intermediate assortment, optional arm), K kin (clonal) selection, R random (drift).
"""
from __future__ import annotations

import dataclasses
import random
from types import SimpleNamespace

import numpy as np

from natureswarm.natureenv.common import stable_seed

from .mission import RescueConfig, RescueMission
from .missions import ALL_MISSIONS
from .roost import ORGS as ROOST_ORGS, VERSIONS as ROOST_VERSIONS, RoostRescue
from .world import place

GENES = ("share", "help", "relay")
ALL_ON, ALL_OFF = (1, 1, 1), (0, 0, 0)
N_DRONES, N_TEAMS = 8, 8
POP = N_DRONES * N_TEAMS
MISSIONS = ("rescue-clustered", "rescue-wildfire")          # the training and primary held-out worlds
CALL_WINDOW = 2                                             # the roost shows calls reported within the last 2 ticks

# Held-out worlds beyond the training worlds (prereg section 7): a fire geometry not seen in evolution (three ignition
# points, spread between the clustered and wildfire rates, a new world name and so new rubble and victims), the base
# failure mission (rescue-basefail) and 16 drones in the clustered world (rescue-scale16).
EXTRA_MISSIONS = {"levels-fire3": RescueConfig("levels-fire3", "hazard", fire_ignitions=3, fire_p=0.055)}
EXTENDED = ("levels-fire3", "rescue-basefail", "rescue-scale16")


def mission_config(mission: str) -> RescueConfig:
    return EXTRA_MISSIONS[mission] if mission in EXTRA_MISSIONS else ALL_MISSIONS[mission]


# ----------------------------------------------------------------------------- genomes and keys
def digit(g) -> int:
    return 4 * int(g[0]) + 2 * int(g[1]) + int(g[2])


def from_digit(c) -> tuple:
    c = int(c)
    return ((c >> 2) & 1, (c >> 1) & 1, c & 1)


def team_key(team) -> str:
    """One octal digit per drone slot (4 share + 2 help + 1 relay): all on '77777777', all off '00000000'."""
    return "".join(str(digit(g)) for g in team)


def team_from_key(k: str) -> list:
    return [from_digit(c) for c in k]


# ----------------------------------------------------------------------------- candidate settings (premise checks)
# Checked in this order; the first that passes the premise check is used for evolution; if none passes, the last.
# The credit rule is fixed (primary "split", robustness "first") and is not a candidate dimension.
CANDIDATES = {
    "C1": SimpleNamespace(name="C1", free=(0, 1, 2), label="share, help and relay free"),
    "C2": SimpleNamespace(name="C2", free=(0, 1), label="share and help free (relay on in every drone)"),
    "C3": SimpleNamespace(name="C3", free=(0,), label="share free (help and relay on in every drone)"),
}
CANDIDATE_ORDER = ["C1", "C2", "C3"]
CREDIT_RULES = ("split", "first")


def cooperator(cand) -> tuple:
    return ALL_ON


def defector(cand) -> tuple:
    return tuple(0 if i in cand.free else 1 for i in range(3))


def cooperation(g, cand) -> float:
    """A drone's cooperation level: the mean of its free genes (0, 1/3, 2/3 or 1 under C1)."""
    return sum(int(g[i]) for i in cand.free) / len(cand.free)


# ----------------------------------------------------------------------------- the mission
class LevelsRescue(RoostRescue):
    """The roost (roost-v1) with per-drone cooperative genes. Every addition is either a gene's effect (absent when
    the gene is on) or a log that changes no behaviour."""

    def __init__(self, cfg, org, engine, seed, spec, genomes):
        self.genomes = [tuple(int(x) for x in g) for g in genomes]
        if len(self.genomes) != cfg.n_drones:
            raise ValueError(f"{len(self.genomes)} genomes for {cfg.n_drones} drones")
        super().__init__(cfg, org, engine, seed, spec)
        n = cfg.n_drones
        self.pub_seen = {d.aid: np.full_like(d.seen, -1) for d in self.drones if not self.genomes[d.aid][0]}
        self.arrived = {}                          # aid -> (task dict, tick it first stood at the task's site)
        self.arrivals = []                         # [tick, aid, sid, task source]
        self.rescue_log = []                       # [tick, vid, sid, trapped, [rescuers], [their arrival ticks], [sources]]
        self.shown_calls = {}                      # (tick, aid) -> sites whose calls were shown to the drone
        self.lv = {k: [0] * n for k in ("reports", "withheld", "call_ticks", "calls_shown", "answered",
                                        "hidden_calls", "hidden_sites", "relay_offers_removed", "relay_holds")}
        self._own = [set() for _ in range(n)]      # (sid, tick) of own observations entered into the record
        self._kept = [set() for _ in range(n)]     # ... of own observations kept out of the record (share off)

    def share(self, d) -> bool:
        return bool(self.genomes[d.aid][0])

    def help(self, d) -> bool:
        return bool(self.genomes[d.aid][1])

    def relay(self, d) -> bool:
        return bool(self.genomes[d.aid][2])

    def masked_status(self, d) -> str:
        """Status of a drone that does not share: what it does, without the position of the site it works on."""
        if d.alive and not d.idle and d.task is not None and d.task["kind"] == "site":
            return ("working at" if d.pos == d.task["pos"] else "heading to") + " a victim site"
        return self.status(d)

    # ---------------------------------------------------------------- records (RoostRescue.channels with the share gene)
    def channels(self, t: int):
        RescueMission.channels(self, t)
        alive = [d for d in self.drones if d.alive]
        for d in alive:
            sh = self.share(d)
            for sid, k in d.known.items():
                if k.src == "self":
                    if not sh:
                        self._kept[d.aid].add((sid, k.tick))
                        continue
                    cur = self.store[d.aid].setdefault(sid, {}).get(d.aid)
                    if cur is None or k.tick >= cur[2]:
                        self.store[d.aid][sid][d.aid] = (k.normal, k.trapped, k.tick)
                        self._own[d.aid].add((sid, k.tick))
            task_sid = d.task.get("sid") if d.task and d.task["kind"] in ("site", "stage") else None
            calling = self.calling(d) if self.spec.pairing else False
            self.lv["call_ticks"][d.aid] += int(bool(calling))
            self.heard[d.aid][d.aid] = (t, self.status(d) if sh else self.masked_status(d), task_sid, calling)
        groups = {}
        for d in alive:
            groups.setdefault(self.comp.get(d.aid), []).append(d)
        for members in groups.values():
            if len(members) < 2:
                continue
            self.counts["roost_merges"] += 1
            merged, heard = {}, {}
            for d in members:
                for sid, obs in self.store[d.aid].items():
                    m = merged.setdefault(sid, {})
                    for oa, v in obs.items():
                        if oa not in m or v[2] > m[oa][2]:
                            m[oa] = v
                for oa, v in self.heard[d.aid].items():
                    if oa not in heard or v[0] > heard[oa][0]:
                        heard[oa] = v
            seen = None
            if self.spec.coverage:
                seen = self._passed_seen(members[0]).copy()
                for d in members[1:]:
                    np.maximum(seen, self._passed_seen(d), out=seen)
            for d in members:
                self.store[d.aid] = {sid: dict(obs) for sid, obs in merged.items()}
                self.heard[d.aid] = dict(heard)
                if seen is not None:
                    np.maximum(d.seen, seen, out=d.seen)
                    if d.aid in self.pub_seen:
                        np.maximum(self.pub_seen[d.aid], seen, out=self.pub_seen[d.aid])

    def _passed_seen(self, d) -> np.ndarray:
        """The searched cells a drone passes on: all it knows if it shares, else only what others passed to it."""
        return self.pub_seen[d.aid] if d.aid in self.pub_seen else d.seen

    # ---------------------------------------------------------------- options (the help and relay genes)
    def active_calls(self, d, t: int) -> set:
        return {v[2] for ob, v in self.heard[d.aid].items() if ob != d.aid and v[3] and t - v[0] <= CALL_WINDOW}

    def options(self, d, t: int):
        opts, text = super().options(d, t)
        calls = self.active_calls(d, t) if self.spec.pairing else set()
        offered = {o[1][0] for o in opts if o[0] == "site"}
        if self.help(d):
            shown = calls & offered
            if shown:
                self.shown_calls[(t, d.aid)] = shown
                self.lv["calls_shown"][d.aid] += len(shown)
        else:
            if "Calls for help in your record:\n" in text:
                head, _, tail = text.partition("Calls for help in your record:\n")
                self.lv["hidden_calls"][d.aid] += sum(1 for ln in tail.splitlines() if ln.startswith("- drone "))
                text = head
            keep = []
            for o in opts:
                if o[0] == "site" and o[1][2] == "roost" and o[1][0] in calls:
                    self.lv["hidden_sites"][d.aid] += 1
                    self.counts["roost_offers"] -= 1
                    self.audit["site_options"] -= 1
                    continue
                keep.append(o)
            opts = keep
        if not self.relay(d):
            n0 = len(opts)
            opts = [o for o in opts if o[0] != "relay"]
            self.lv["relay_offers_removed"][d.aid] += n0 - len(opts)
        return opts, text

    def assign(self, d, choice, t, src_override=None):
        shown = self.shown_calls.pop((t, d.aid), None)
        if shown and choice[0] == "site" and choice[1][0] in shown:
            self.lv["answered"][d.aid] += 1
        if choice[0] == "relay":
            self.lv["relay_holds"][d.aid] += 1
        return super().assign(d, choice, t, src_override)

    # ---------------------------------------------------------------- rescue work (RescueMission.work with a log)
    def work(self, t: int):
        for s in self.live_sites(t):
            present = [d for d in self.drones if d.alive and not d.idle and d.task and d.task["kind"] == "site"
                       and d.task["sid"] == s.sid and d.pos == s.pos]
            if not present:
                continue
            for d in present:                       # log only: when the drone first stood at its task's site
                a = self.arrived.get(d.aid)
                if a is None or a[0] is not d.task:
                    self.arrived[d.aid] = (d.task, t)
                    self.arrivals.append([t, d.aid, s.sid, d.task.get("src", "")])
            if s.fake:                              # a phantom site: only a faulty sensor shows (trapped) victims
                for d in present:
                    self.observe(d, s, t)
                    k = d.known[s.sid].trapped
                    if k == 0:
                        self.idle(d, f"No victim is waiting at the site {place(s.pos)} any more.")
                        continue
                    d.task["wait"] += 1
                    if d.task["wait"] > self.cfg.wait_max:
                        self.idle(d, f"At the site {place(s.pos)} only victims trapped under rubble remain ({k}), and no "
                                     "second drone has come to help you." if len(present) == 1 else
                                  f"Other drones are rescuing the remaining victims at the site {place(s.pos)}; there is "
                                  "nothing for you to do there.")
                continue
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
                if v.progress >= 2:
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
        n = self.cfg.n_drones
        for d in self.drones:
            self.lv["reports"][d.aid] = len(self._own[d.aid])
            self.lv["withheld"][d.aid] = len(self._kept[d.aid])
        src_choice = {k: [0] * n for k in ("site_self", "site_roost", "search", "relay", "return")}
        for t, aid, _, kind, src, _ in self.choices:
            key = f"site_{src}" if kind == "site" else kind
            if key in src_choice:
                src_choice[key][aid] += 1
        res["levels"] = {
            "genomes": [list(g) for g in self.genomes], "key": team_key(self.genomes),
            "credit": {r: credit(self.rescue_log, n, r) for r in CREDIT_RULES},
            "credit_by_source": credit_by_source(self.rescue_log, n),
            "rescued_count": [d.rescued for d in self.drones], "rescue_log": self.rescue_log, "arrivals": self.arrivals,
            "per_drone": dict(self.lv, **src_choice), "alive": [int(d.alive) for d in self.drones],
        }
        return res


def credit(rescue_log: list, n: int, rule: str = "split") -> list:
    """Individual credit per drone from the rescue log: open-ground victims 1 to the rescuer; trapped victims 0.5 to
    each rescuer ("split") or 1 to the rescuer that reached the site first ("first"; 0.5 each on a tie)."""
    out = [0.0] * n
    for _, _, _, trapped, ws, arr, _ in rescue_log:
        if not trapped or len(ws) == 1:
            for w in ws:
                out[w] += 1.0 / len(ws)
        elif rule == "split":
            for w in ws:
                out[w] += 0.5
        elif rule == "first":
            first = min(arr)
            win = [w for w, a in zip(ws, arr) if a == first]
            for w in win:
                out[w] += 1.0 / len(win)
        else:
            raise ValueError(rule)
    return out


def credit_by_source(rescue_log: list, n: int) -> dict:
    """Split credit per drone by where the rescuer learned of the site: its own observation or the team's record."""
    out = {"self": [0.0] * n, "roost": [0.0] * n}
    for _, _, _, trapped, ws, _, srcs in rescue_log:
        share = 0.5 if trapped and len(ws) == 2 else 1.0 / len(ws)
        for w, s in zip(ws, srcs):
            out["roost" if s == "roost" else "self"][w] += share
    return out


def make(mission: str, genomes, engine, seed: int) -> LevelsRescue:
    """A Mosaic (roost-v1) team on one mission with one genome per drone (the number of genomes sets the team size)."""
    cfg = mission_config(mission)
    if len(genomes) != cfg.n_drones:
        cfg = dataclasses.replace(cfg, n_drones=len(genomes))
    return LevelsRescue(cfg, ROOST_ORGS["roost-v1"], engine, seed, ROOST_VERSIONS["roost-v1"], genomes)


# ----------------------------------------------------------------------------- seeds
PREMISE_SEEDS = list(range(12))                 # premise checks, contextual analysis, rare mutants (both missions)
HELDOUT_SEEDS = list(range(200, 216))           # primary held-out: team j on seeds 200+j and 208+j of both missions
EXT_SEEDS = list(range(300, 308))               # extended held-out worlds: team j on seed 300+j (16 drones: 300+j)
GENERATIONS = 8                                 # evaluated generations 0-7; the final population is generation 8
REPLICATES = (0, 1, 2, 3, 4)
MU = 0.02                                       # per free gene, per offspring (per team genome in K)
MIGRATION = {"G": 0.05, "G25": 0.25}
REGIMES = ("I", "G", "K", "R")                  # primary; G25 is the optional intermediate-assortment arm
REGIME_LABEL = {"I": "individual selection", "G": "group selection, mixed teams", "K": "kin (clonal) selection",
                "R": "random (drift)", "G25": "group selection, 25% migration"}


def train_seed(rep: int, gen: int) -> int:
    """The world (and call) seed of every team of a replicate's generation, shared by all regimes (1000-9999)."""
    return 1000 + stable_seed("levels-train", rep, gen) % 9000


def train_mission(gen: int) -> str:
    return MISSIONS[gen % 2]


def mixed_slots(seed: int) -> list:
    """The four cooperator slots of mixed team A on a premise seed (team B has the other four)."""
    return sorted(random.Random(stable_seed("levels-mix", seed)).sample(range(N_DRONES), N_DRONES // 2))


def random_team(seed: int, k: int, cand) -> list:
    """A randomized team for the contextual analysis: every free gene of every drone on with probability 0.5."""
    rng = random.Random(stable_seed("levels-random-team", seed, k))
    return [tuple(int(rng.random() < 0.5) if i in cand.free else 1 for i in range(3)) for _ in range(N_DRONES)]


def premise_jobs(cand, contextual: bool = True) -> list:
    """(label, mission, seed, team) of a candidate's premise stage: pure cooperative and pure selfish teams, two mirrored
    mixed teams (4 + 4), one defector among cooperators and one cooperator among defectors (the mutant in slot
    seed % 8), and (C1 only) two randomized teams per seed for the contextual analysis."""
    c, x = cooperator(cand), defector(cand)
    jobs = []
    for m in MISSIONS:
        for s in PREMISE_SEEDS:
            S = mixed_slots(s)
            jobs.append(("coop", m, s, [c] * N_DRONES))
            jobs.append(("selfish", m, s, [x] * N_DRONES))
            jobs.append(("mixedA", m, s, [c if i in S else x for i in range(N_DRONES)]))
            jobs.append(("mixedB", m, s, [x if i in S else c for i in range(N_DRONES)]))
            j = s % N_DRONES
            jobs.append(("rare_defector", m, s, [x if i == j else c for i in range(N_DRONES)]))
            jobs.append(("rare_cooperator", m, s, [c if i == j else x for i in range(N_DRONES)]))
            if contextual:
                for k in (0, 1):
                    jobs.append((f"random{k}", m, s, random_team(s, k, CANDIDATES["C1"])))
    return jobs


# ----------------------------------------------------------------------------- populations and operators
def initial_population(rep: int, cand) -> list:
    """Generation 0 of I, G, G25 and R (the same for all): 64 drones, every free gene on in exactly 32 of them
    (independent random permutations per gene), assembled at random into 8 teams of 8."""
    rng = random.Random(stable_seed("levels-init", rep))
    cols = []
    for i in range(3):
        if i in cand.free:
            col = [1] * (POP // 2) + [0] * (POP // 2)
            rng.shuffle(col)
        else:
            col = [1] * POP
        cols.append(col)
    flat = [tuple(cols[i][j] for i in range(3)) for j in range(POP)]
    return [flat[k * N_DRONES:(k + 1) * N_DRONES] for k in range(N_TEAMS)]


def initial_kin(rep: int, cand) -> list:
    """Generation 0 of K: 8 team genomes, every free gene on in exactly 4 of them; each team carries one genome."""
    rng = random.Random(stable_seed("levels-init-kin", rep))
    cols = []
    for i in range(3):
        if i in cand.free:
            col = [1] * (N_TEAMS // 2) + [0] * (N_TEAMS // 2)
            rng.shuffle(col)
        else:
            col = [1] * N_TEAMS
        cols.append(col)
    return [[tuple(cols[i][k] for i in range(3))] * N_DRONES for k in range(N_TEAMS)]


def mutate(g, rng: random.Random, mu: float, free) -> tuple:
    """Each free gene flips with probability mu (one draw per free gene); fixed genes never change."""
    g = list(g)
    for i in range(3):
        if i in free and rng.random() < mu:
            g[i] = 1 - g[i]
    return tuple(g)


def tournament(fit: list, rng: random.Random, k: int) -> list:
    """k binary tournaments: two distinct units drawn at random, the fitter one wins, a tie is decided by a fair coin."""
    out = []
    f = [round(float(x), 9) for x in fit]
    for _ in range(k):
        a, b = rng.sample(range(len(f)), 2)
        if f[a] > f[b]:
            out.append(a)
        elif f[b] > f[a]:
            out.append(b)
        else:
            out.append(a if rng.random() < 0.5 else b)
    return out


def migrate(teams: list, rng: random.Random, m: float):
    """Each drone independently becomes a migrant with probability m; migrants are permuted at random among the
    migrants' places. Returns (teams, {(team, slot) of the new teams: (team, slot) the drone came from})."""
    slots = [(i, j) for i, c in enumerate(teams) for j in range(len(c)) if rng.random() < m]
    order = list(range(len(slots)))
    rng.shuffle(order)
    out = [list(c) for c in teams]
    moved = {}
    for (i, j), o in zip(slots, order):
        si, sj = slots[o]
        out[i][j] = teams[si][sj]
        moved[(i, j)] = (si, sj)
    return out, moved


def next_generation(regime: str, teams: list, team_fit: list, ind_fit: list, rng: random.Random, free,
                    mu: float = MU):
    """One selection step. teams: 8 lists of 8 genomes; team_fit: 8 team scores; ind_fit: 8 lists of 8 credits.
    Returns (new teams, parents): parents[k][j] = (team, slot) of the previous generation that drone (k, j) descends
    from (in K every drone of an offspring team descends from its parent team; slot -1).

    I    64 offspring, each by a binary tournament among all 64 drones on individual credit, mutated, then assembled at
         random into 8 teams
    R    64 offspring drawn uniformly at random with replacement, mutated, assembled at random (drift)
    G    8 offspring teams, each by a binary tournament among the 8 teams on team score; an offspring team copies its
         parent team slot by slot, each drone mutated; then migration (5%; G25: 25%)
    K    8 offspring teams by binary tournament on team score; the offspring genome is the parent team's genome,
         mutated once for the whole team; teams stay clonal"""
    n_t, n_d = len(teams), len(teams[0])
    if regime in ("I", "R"):
        flat = [(k, j) for k in range(n_t) for j in range(n_d)]
        if regime == "I":
            picks = tournament([ind_fit[k][j] for k, j in flat], rng, len(flat))
        else:
            picks = [rng.randrange(len(flat)) for _ in range(len(flat))]
        off = [(mutate(teams[flat[p][0]][flat[p][1]], rng, mu, free), flat[p]) for p in picks]
        rng.shuffle(off)
        new = [[off[k * n_d + j][0] for j in range(n_d)] for k in range(n_t)]
        par = [[off[k * n_d + j][1] for j in range(n_d)] for k in range(n_t)]
        return new, par
    if regime in ("G", "G25"):
        picks = tournament(team_fit, rng, n_t)
        new = [[mutate(g, rng, mu, free) for g in teams[p]] for p in picks]
        par = [[(p, j) for j in range(n_d)] for p in picks]
        new, moved = migrate(new, rng, MIGRATION[regime])
        par2 = [list(r) for r in par]
        for (i, j), (si, sj) in moved.items():
            par2[i][j] = par[si][sj]
        return new, par2
    if regime == "K":
        picks = tournament(team_fit, rng, n_t)
        new = []
        for p in picks:
            g = mutate(teams[p][0], rng, mu, free)
            new.append([g] * n_d)
        return new, [[(p, -1)] * n_d for p in picks]
    raise ValueError(regime)


def selection_rng(regime: str, rep: int, gen: int) -> random.Random:
    return random.Random(stable_seed("levels-select", regime, rep, gen))


def initial(regime: str, rep: int, cand) -> list:
    return initial_kin(rep, cand) if regime == "K" else initial_population(rep, cand)


# ----------------------------------------------------------------------------- population statistics
def mean_cooperation(teams: list, cand) -> float:
    gs = [g for t in teams for g in t]
    return sum(cooperation(g, cand) for g in gs) / len(gs)


def gene_freq(teams: list) -> list:
    gs = [g for t in teams for g in t]
    return [sum(g[i] for g in gs) / len(gs) for i in range(3)]


def variance_parts(teams: list, i: int) -> dict:
    """Total, between-team and within-team variance of gene i (population variances; total = between + within) and
    the regression relatedness of teammates, r = cov(own gene, mean gene of the 7 teammates) / var(own gene)."""
    z = np.array([[g[i] for g in t] for t in teams], float)
    vt = float(z.var())
    vb = float(z.mean(axis=1).var())
    vw = float(z.var(axis=1).mean())
    n = z.shape[1]
    others = (z.sum(axis=1, keepdims=True) - z) / (n - 1)
    zc = z - z.mean()
    r = float((zc * (others - others.mean())).mean() / vt) if vt > 0 else float("nan")
    return {"total": vt, "between": vb, "within": vw, "relatedness": r}


def price(teams: list, z_of, offspring: list, next_teams: list) -> dict:
    """Price partition of the change in mean z over one generation with realized offspring numbers:
    dz = S_between + S_within + T, with w_i the realized number of offspring of drone i (relative to the mean),
    S_between = Cov_teams(W_k, Z_k), S_within = E_k[Cov_i in k(w_i, z_i)] (equal team sizes) and T the
    transmission term (mutation and migration: the rest). offspring[k][j]: offspring of drone (k, j)."""
    z = np.array([[z_of(g) for g in t] for t in teams], float)
    w = np.array(offspring, float)
    w = w / w.mean()
    Z, W = z.mean(axis=1), w.mean(axis=1)
    s_b = float(((W - W.mean()) * (Z - Z.mean())).mean())
    s_w = float((((w - W[:, None]) * (z - Z[:, None])).mean(axis=1)).mean())
    dz = float(np.mean([z_of(g) for t in next_teams for g in t]) - z.mean())
    return {"dz": dz, "between": s_b, "within": s_w, "transmission": dz - s_b - s_w}


def offspring_counts(parents: list, n_t: int = N_TEAMS, n_d: int = N_DRONES) -> list:
    """Realized offspring of every drone of the previous generation from the parents map of next_generation (in K a
    team's offspring are shared equally by its clonal drones)."""
    out = [[0.0] * n_d for _ in range(n_t)]
    for row in parents:
        for k, j in row:
            if j < 0:
                for jj in range(n_d):
                    out[k][jj] += 1.0 / n_d
            else:
                out[k][j] += 1.0
    return out


def sibling_share(parents: list) -> float:
    """Share of teammate pairs that descend from the same drone (I, R, G) or the same clonal team (K) of the
    previous generation: pedigree relatedness over one generation."""
    hits = tot = 0
    for row in parents:
        for a in range(len(row)):
            for b in range(a + 1, len(row)):
                tot += 1
                hits += int(row[a] == row[b])
    return hits / tot if tot else float("nan")


def gini(x) -> float:
    x = np.sort(np.asarray(x, float))
    if x.sum() <= 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))
