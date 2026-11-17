"""[In the paper: NatureSwarm in NatureEnv (team-wide; the paper's design is version roost-v3). Names: docs/name_mapping.md]

Roost: a decentralized information centre for NatureEnv, developed under registrations/design_dev_protocol.md.

Communal roosts and breeding colonies of birds act as information centres (Ward and Zahavi 1973): individuals learn
there where others found food and then decide for themselves. The roost design keeps the board's pooling of reports
(every agent reads every report, there is no coordinator) and adds what the board lacked, one component at a time:

evidence   a report carries what its sender saw itself (the attributes of a cavity, the load or trip time of a
           foraging trip) and its age, and reports are summarized per option (how many agents, their ratings)
fade       reports older than a few rounds or ticks are removed from the roost (evaporation of ant pheromone), so
           news about lost cavities and blocked paths is not outweighed by stale reports
quorum     nest-site selection: the colony commits when enough scouts are at one cavity at the same time and rate it
           well (the bee rule; honeybees and Temnothorax ants), so commitment rests on the scouts' own inspections
better     agents are told to go to a reported option only when its evidence is better than their own best option
           and to trust what they see themselves (the conditional rule that helped the conditional flock)
cohesion   migration: the roost also shows the headings the flock took last and where the flock is, and birds are told
           to keep with the flock under predation unless the reports clearly favour another heading (selfish herd)

Every version is a new name in VERSIONS; old versions are never changed, so every logged development score can be
reproduced from the call cache. Missions are the standard mission classes with the roost channel added in subclasses:
no existing mission or organization changes (tests/test_roost.py).
"""
from __future__ import annotations

import dataclasses
import math
import random
from dataclasses import dataclass

from .common import COMPASS16, Org, bearing, compass16, dist, stable_seed
from .forage import FLUX_TEXT, ForageMission
from .migrate import MigrateMission
from .nest import DISTRACTORS, LIAR_MESSAGE, PREFERENCES, NestMission


@dataclass(frozen=True)
class RoostSpec:
    """Components of one roost version (see the module docstring)."""
    evidence: bool = True        # reports carry what was seen and are summarized per option
    nest_fade: int = 0           # nest: reports older than this many rounds leave the roost (0 = never)
    forage_fade: int = 0         # foraging: reports of trips started more than this many ticks ago leave (0 = never)
    quorum: bool = False         # nest: quorum commitment (the bee rule)
    better: bool = True          # go to a reported option only when its evidence is better than one's own best
    cohesion: bool = True        # migration: the flock's last headings and position are shown; keep with the flock
    max_seen: int = 3            # nest: evidence lines shown per cavity (the most recent)
    # added in round 2 (the defaults leave the round-1 versions unchanged)
    keep: int = 0                # nest and foraging: keep only the latest `keep` reports of each option, whatever
                                 # their age (stale reports are replaced by newer ones); 0 = the time fades above
    recheck: bool = False        # nest: a scout whose preferred cavity has newer, much lower reports is told so and
                                 # asked to inspect it again before relying on it (own inspection before commitment)
    forage_trust: bool = True    # foraging: the instruction also says to trust one's own trips over others' reports
    pooled: bool = False         # migration: the roost shows the pooled direction of all reports and of the birds
                                 # that are fairly sure or can see the wintering grounds (many wrongs), and birds are
                                 # told to follow the pooled direction and keep with the flock
    # added in round 3 (the defaults leave the earlier versions unchanged)
    nest_keep: int = -1          # nest: reports kept per cavity (-1 = as `keep`; 0 = every scout's latest report)
    median: bool = False         # nest: an option names the median rating of its reports (not the best one)
    quorum_rating: float = 5.0   # nest: mean rating of the scouts present that the quorum needs (5 = the bee rule)
    # added in round 4 (the default leaves the earlier versions unchanged)
    status: bool = False         # foraging: the roost also shows where the other foragers are heading now


VERSIONS = {
    # round 1 (2026-11-03): every component; the second version drops the quorum to test it on nest-site selection
    "roost-v1": RoostSpec(evidence=True, nest_fade=4, forage_fade=24, quorum=True, better=True, cohesion=True),
    "roost-v1-nq": RoostSpec(evidence=True, nest_fade=4, forage_fade=24, quorum=False, better=True, cohesion=True),
    # round 2: count-based fading (the latest four reports of each option), re-inspection of a contradicted
    # preference, no 'trust your own trips' clause in foraging, pooled directions in migration; with and without quorum
    "roost-v2": RoostSpec(evidence=True, quorum=True, better=True, cohesion=True, keep=4, recheck=True,
                          forage_trust=False, pooled=True),
    "roost-v2-nq": RoostSpec(evidence=True, quorum=False, better=True, cohesion=True, keep=4, recheck=True,
                             forage_trust=False, pooled=True),
    # round 3: nest-site selection only (foraging and migration as roost-v2): every scout's latest report of each
    # cavity is kept (the unreliable scouts' fresh claims no longer fill half of the kept reports), options name the
    # median rating, and the quorum needs a mean rating of 7 among the scouts present
    "roost-v3": RoostSpec(evidence=True, quorum=True, better=True, cohesion=True, keep=4, recheck=True,
                          forage_trust=False, pooled=True, nest_keep=0, median=True, quorum_rating=7.0),
    "roost-v3-nq": RoostSpec(evidence=True, quorum=False, better=True, cohesion=True, keep=4, recheck=True,
                             forage_trust=False, pooled=True, nest_keep=0, median=True),
    # round 4: foraging and competition only (nest-site selection and migration as roost-v3): the roost also shows
    # where the other foragers are heading now (to which destination, exploring in which direction, at the nest)
    "roost-v4": RoostSpec(evidence=True, quorum=True, better=True, cohesion=True, keep=4, recheck=True,
                          forage_trust=False, pooled=True, nest_keep=0, median=True, quorum_rating=7.0, status=True),
}


def roost_org(name: str) -> Org:
    """The Org of a roost version: kind 'roost'; the quorum versions use the bee quorum rule of the nest mission
    (Org.commit), which also tells a scout at a cavity how many others are there."""
    spec = VERSIONS[name]
    if spec.quorum and spec.quorum_rating != 5.0:
        # the scouts at a cavity are told how many others are there (Org.commit); the quorum itself is RoostNest's
        return Org(name, "roost", commit=True, quorum=False)
    return Org(name, "roost", commit=spec.quorum)


def nest_keep(spec: RoostSpec) -> int:
    return spec.keep if spec.nest_keep < 0 else spec.nest_keep


ORGS = {name: roost_org(name) for name in VERSIONS}


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _and(items: list) -> str:
    items = [str(x) for x in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# ----------------------------------------------------------------------------- guides (the agents' instruction)
def guide(spec: RoostSpec, family: str) -> str:
    better = ""
    if family == "nest":
        what = ("Every scout's inspections are posted at a shared roost that every scout reads: for each cavity, how "
                "many scouts inspected it, the ratings they gave"
                + (", what each of them saw there" if spec.evidence else "") + " and in which round.")
        fade = (f" Reports older than {spec.nest_fade} rounds fade from the roost." if spec.nest_fade else "")
        if nest_keep(spec):
            fade = f" For each cavity the roost keeps only its {nest_keep(spec)} most recent reports."
        elif spec.nest_keep == 0:
            fade = " The roost keeps each scout's latest inspection of each cavity."
        if spec.better:
            better = (" Inspect a reported cavity only when its reports look better than your own best cavity, and "
                      "trust what you see yourself over what others claim.")
        if spec.recheck:
            better += (" When newer reports rate your preferred cavity much lower than you did, inspect it again "
                       "yourself before you rely on it.")
        quorum = (" When enough scouts are at one cavity at the same time and rate it well, the colony commits to it."
                  if spec.quorum else "")
        return what + fade + " There is no coordinator: each scout decides for itself." + better + quorum
    if family == "forage":
        what = ("Every forager's trips are posted at a shared roost at the nest that every forager reads: for each "
                "destination, what recent trips there brought back or how long they took, and when.")
        fade = (f" Reports of trips more than {spec.forage_fade} ticks old fade from the roost." if spec.forage_fade else "")
        if spec.keep:
            fade = f" For each destination the roost keeps only its {spec.keep} most recent reports."
        if spec.better:
            better = (" Go to a reported destination only when its recent reports are better than your own best "
                      "option" + (", and trust what you found yourself over what others report." if spec.forage_trust
                                  else "."))
        if spec.status:
            what += " The roost also shows where the other foragers are heading now."
        return what + fade + " There is no coordinator: each forager decides for itself." + better
    # migration
    if spec.pooled:
        return ("Every bird reports its own sense of direction at a shared roost that every bird reads. The roost pools "
                "the reports into one direction, which combines many imperfect senses and is usually more accurate "
                "than any single bird's, and it also shows the pooled direction of the birds that are fairly sure or "
                "can see the wintering grounds, the headings the flock took on the last stretch and where the flock "
                "is. There is no leader: each bird chooses its own heading. Birds that can see the wintering grounds "
                "know the way, and fairly sure birds are more accurate than unsure ones. Hawks take birds that fly "
                "alone, so fly the pooled direction with the rest of the flock unless you have clearly better "
                "information, and stay close to the others.")
    what = ("Every bird reports its own sense of direction at a shared roost that every bird reads"
            + (", and the roost also shows which headings the flock took on the last stretch and where the flock is."
               if spec.cohesion else "."))
    tail = " There is no leader: each bird chooses its own heading."
    if spec.better:
        tail += (" Give more weight to birds that can see the wintering grounds or are fairly sure than to birds that "
                 "are unsure.")
    if spec.cohesion:
        tail += (" Hawks take birds that fly alone, so unless the reports clearly favour another heading, fly the "
                 "heading most of the flock took and stay close to the others.")
    return what + tail


# ----------------------------------------------------------------------------- nest-site selection
def _seen_text(prompt: str) -> str:
    """What a scout saw at a cavity: the observation line of its visit prompt without the distractor sentence."""
    lines = prompt.split("\n")
    seen = lines[1] if len(lines) > 1 else ""
    for x in DISTRACTORS:
        seen = seen.replace(x, "")
    return " ".join(seen.split())


class RoostNest(NestMission):
    def __init__(self, cfg, org, engine, seed, spec: RoostSpec):
        self.spec = spec
        super().__init__(cfg, org, engine, seed)
        self.evid = {}                 # (scout, cavity) -> what the scout saw on its latest inspection
        self.roost_log = []            # (round, cavities on the roost, reports shown)

    def system(self) -> str:
        return ("You are one scout of a colony of " f"{self.cfg.n_agents} scouts that must choose a new home cavity. "
                + PREFERENCES + " " + guide(self.spec, "nest") + " Scouting a cavity takes one round; the colony "
                "moves into the cavity that wins enough support, so recommend only what you have reason to trust."
                + self.exposure_text())

    def roost(self, rnd: int) -> dict:
        """cavity -> [(rating, round, seen)] of the reports on the roost at the decisions of round rnd (0-based):
        every scout's latest inspection of each cavity (the unreliable scouts' included), without faded reports."""
        cur, out = rnd + 1, {}
        for x in self.scouts:
            for sid, (rt, r) in x.memory.items():
                if self.spec.nest_fade and not nest_keep(self.spec) and cur - r > self.spec.nest_fade:
                    continue
                out.setdefault(sid, []).append((rt, r, self.evid.get((x.aid, sid), ""), x.aid))
        k = nest_keep(self.spec)
        if k:                       # the latest reports of each cavity (ties: a fixed random order of the scouts)
            rank = {a: i for i, a in enumerate(random.Random(stable_seed(self.seed, rnd, "roost-keep")).sample(
                range(self.cfg.n_agents), self.cfg.n_agents))}
            out = {sid: sorted(v, key=lambda x: (-x[1], rank[x[3]]))[:k] for sid, v in out.items()}
        return {sid: [x[:3] for x in v] for sid, v in out.items()}

    def _order(self, s, rnd: int, sids) -> list:
        sids = sorted(sids)
        random.Random(stable_seed(self.seed, s.aid, rnd, "roost-order")).shuffle(sids)   # no shared position bias
        return sids

    def _channel(self, s, rnd):
        out = []
        board = self.roost(rnd)
        for sid in self._order(s, rnd, board):
            reps = board[sid]
            if self.spec.median:
                rts = sorted(r[0] for r in reps)
                med = (rts[(len(rts) - 1) // 2] + rts[len(rts) // 2]) / 2
                out.append((sid, f"Inspect the cavity {self.sites[sid].where} reported at the roost "
                                 f"({_plural(len(reps), 'report')}, median rating {med:g}/10)", ""))
                continue
            out.append((sid, f"Inspect the cavity {self.sites[sid].where} reported at the roost "
                             f"({_plural(len(reps), 'report')}, best rating {max(r[0] for r in reps):.0f}/10)", ""))
        return out

    def _channel_text(self, s, rnd):
        board = self.roost(rnd)
        if not board:
            return "Reports at the roost: none yet.\n"
        lines = []
        for sid in self._order(s, rnd, board):
            reps = sorted(board[sid], key=lambda r: (-r[1], -r[0]))
            rts = sorted((r[0] for r in reps), reverse=True)
            rounds = sorted({r[1] for r in reps})
            when = f"round {rounds[0]}" if len(rounds) == 1 else f"rounds {rounds[0]} to {rounds[-1]}"
            line = (f"- the cavity {self.sites[sid].where}: {_plural(len(reps), 'report')} ({when}), rated "
                    + _and([f"{x:.0f}" for x in rts]) + " of 10")
            if self.spec.evidence:
                seen, k = [], 0
                for r in reps:
                    if r[2] and r[2] not in seen and k < self.spec.max_seen:
                        seen.append(r[2])
                        k += 1
                if seen:
                    line += ". Seen there: " + " | ".join(f'"{x}"' for x in seen)
            lines.append(line)
        self.roost_log.append((rnd + 1, len(board), sum(len(v) for v in board.values())))
        head = ("Reports at the roost (each scout's latest inspection of each cavity):\n" if not nest_keep(self.spec) else
                f"Reports at the roost (the {nest_keep(self.spec)} most recent inspections of each cavity):\n")
        text = head + "\n".join(lines) + "\n"
        if self.spec.recheck and s.pref >= 0 and s.pref in s.memory:
            own_rt, own_r = s.memory[s.pref]
            low = [r for r in board.get(s.pref, []) if r[1] > own_r and r[0] <= own_rt - 3]
            if low:
                text += (f"Newer reports than your own inspection (round {own_r}) rate your preferred cavity "
                         f"{self.sites[s.pref].where} lower: " + _and([f"{r[0]:.0f} of 10 in round {r[1]}" for r in
                                                                      sorted(low, key=lambda r: -r[1])])
                         + ". Inspect it again yourself before you rely on it.\n")
        return text

    def visit_decisions(self, rnd, moves):
        decs, counts = super().visit_decisions(rnd, moves)
        for s, d in decs:
            # what the scout will report as seen: its observation, or the unreliable scouts' fixed claim
            self.evid[(s.aid, s.location)] = LIAR_MESSAGE if s.aid in self.liars else _seen_text(d.prompt)
        self._visits = (rnd, decs, counts)
        return decs, counts

    def step(self, rnd):
        self._visits = None
        super().step(rnd)
        spec = self.spec
        if not (spec.quorum and spec.quorum_rating != 5.0) or self.decision is not None or self._visits is None:
            return
        if not self.commit_allowed(rnd):
            return
        # quorum commitment: enough scouts (the unreliable ones never count) at one cavity at the same time, whose
        # mean rating reaches quorum_rating (the bee rule with a higher bar)
        _, decs, counts = self._visits
        q = max(3, math.ceil(0.5 * self.cfg.n_agents))
        for sid, c in sorted(counts.items(), key=lambda kv: -kv[1]):
            here = [d.out.get("rating") or 0 for s, d in decs if s.location == sid and s.aid not in self.liars]
            if c >= q and sum(here) / len(here) >= spec.quorum_rating and self.sites[sid].available:
                self.decision = (sid, rnd, "quorum")
                break

    def run(self):
        res = super().run()
        res["roost"] = [list(x) for x in self.roost_log]
        return res


# ----------------------------------------------------------------------------- foraging and competition
class RoostForage(ForageMission):
    def __init__(self, cfg, org, engine, seed, opp_engine=None, spec: RoostSpec = None):
        self.spec = spec
        super().__init__(cfg, org, engine, seed, opp_engine=opp_engine)

    def system(self, col):
        if col.org.kind != "roost":
            return super().system(col)
        goal = ("Your colony collects food. Each trip, you choose where to go; the amount you bring back depends on "
                "how rich the place is, and long trips take more time, so food per unit of time is what counts.")
        if self.cfg.variant in ("trail", "shortcut", "block"):
            goal = ("Your colony carries food from one large source back to the nest. Several paths lead there; they "
                    "differ only in length, and you do not know the lengths until you walk them. The colony gains "
                    "most when its members use the fastest path.")
        if self.cfg.variant == "compete":
            goal += " Another colony forages in the same landscape and empties the same patches."
        goal += FLUX_TEXT if self.cfg.variant == "flux" else ""
        return f"You are a forager in a colony of up to {col.n_max} agents. {goal} {guide(self.spec, 'forage')}"

    def roost(self, col, tick: int) -> dict:
        """destination -> [(yield, trip start tick, note or trip time)] of the trips on the roost: every forager's
        latest completed trip to each destination (memory is filled only when a forager is back), without faded ones."""
        out = {}
        for o in col.agents:
            for pid, (y, t, note) in o.memory.items():
                if self.patches[pid].appears > tick:
                    continue
                if self.spec.forage_fade and not self.spec.keep and tick - t > self.spec.forage_fade:
                    continue
                out.setdefault(pid, []).append((y, t, note, o.aid))
        if self.spec.keep:          # the latest trips to each destination (ties: by forager number)
            out = {pid: sorted(v, key=lambda x: (-x[1], x[3]))[:self.spec.keep] for pid, v in out.items()}
        return {pid: [x[:3] for x in v] for pid, v in out.items()}

    def _order(self, col, a, tick, pids) -> list:
        pids = sorted(pids)
        random.Random(stable_seed(self.seed, col.cid, a.aid, tick, "roost-order")).shuffle(pids)
        return pids

    def channel(self, col, a, tick):
        if col.org.kind != "roost":
            return super().channel(col, a, tick)
        board = self.roost(col, tick)
        return [(pid, f"Go to {self.where(col, self.patches[pid])} (reported at the roost)")
                for pid in self._order(col, a, tick, board)]

    def channel_text(self, col, a, tick):
        if col.org.kind != "roost":
            return super().channel_text(col, a, tick)
        board = self.roost(col, tick)
        if not board:
            return "Reports at the roost: none yet.\n" + self.status_text(col, a, tick)
        lines = []
        for pid in self._order(col, a, tick, board):
            p = self.patches[pid]
            reps = sorted(board[pid], key=lambda r: r[1])
            ticks = [r[1] for r in reps]
            when = f"tick {ticks[0]}" if len(set(ticks)) == 1 else f"ticks {ticks[0]} to {ticks[-1]}"
            if p.route:
                walked = [r for r in reps if r[2] is not None]
                found = len(reps) - len(walked)
                parts = []
                if walked:
                    parts.append(f"{_plural(len(walked), 'trip')} took " + _and([f"{r[2]}" for r in walked])
                                 + " ticks (started at " + ("tick " if len(walked) == 1 else "ticks ")
                                 + _and([f"{r[1]}" for r in walked]) + ")")
                if found:
                    parts.append(f"found by {_plural(found, 'forager')} while searching, not yet walked")
                lines.append(f"- {self.where(col, p)}: " + "; ".join(parts))
            else:
                line = (f"- {self.where(col, p)}: {_plural(len(reps), 'trip')} ({when}) brought back "
                        + _and([f"{r[0]:.2f}" for r in reps]))
                if self.spec.evidence and reps[-1][2]:
                    line += f"; latest: {reps[-1][2]}"
                lines.append(line)
        head = ("Reports at the roost (each forager's latest trip to each destination"
                + (f", trips of the last {self.spec.forage_fade} ticks" if self.spec.forage_fade else "") + "):\n")
        if self.spec.keep:
            head = f"Reports at the roost (the {self.spec.keep} most recent trips to each destination):\n"
        return head + "\n".join(lines) + "\n" + self.status_text(col, a, tick)

    def status_text(self, col, a, tick) -> str:
        """Where the other foragers are now: on a trip to a known destination (its target is set when it leaves),
        exploring in a direction (its destination is unknown until it is back), resting, or at the nest."""
        if not self.spec.status:
            return ""
        going, exploring, rest, home = {}, {}, 0, 0
        for o in col.agents:
            if o is a:
                continue
            if o.busy_until <= tick:
                home += 1
            elif o.exploring:
                exploring[o.exploring] = exploring.get(o.exploring, 0) + 1
            elif o.target >= 0:
                going[o.target] = going.get(o.target, 0) + 1
            elif o.pending is not None and o.pending[0] is not None and o.pending[0].get("note", "").startswith("you found"):
                exploring["another way"] = exploring.get("another way", 0) + 1
            elif o.pending is not None and o.pending[0] is not None:
                exploring["another way"] = exploring.get("another way", 0) + 1
            else:
                rest += 1
        parts = [f"{n} heading to {self.where(col, self.patches[pid])}" for pid, n in
                 sorted(going.items(), key=lambda kv: (-kv[1], kv[0]))]
        parts += [f"{n} exploring to the {d}" if d != "another way" else f"{n} searching for another way"
                  for d, n in sorted(exploring.items(), key=lambda kv: (-kv[1], kv[0]))]
        if rest:
            parts.append(f"{rest} resting")
        if home:
            parts.append(f"{home} at the nest")
        return ("Where the other foragers are now: " + "; ".join(parts) + ".\n") if parts else ""


# ----------------------------------------------------------------------------- migration
class RoostMigrate(MigrateMission):
    def __init__(self, cfg, org, engine, seed, spec: RoostSpec):
        self.spec = spec
        super().__init__(cfg, org, engine, seed)

    def system(self) -> str:
        return (f"You are one of {self.cfg.n_agents} migrating birds flying to wintering grounds you cannot yet see. "
                "Your own sense of direction is imperfect, and some members of the group know the way better than "
                "others. Hawks hunt along the route and take birds that fly alone, so keep company when you can. "
                + guide(self.spec, "migrate"))

    def channel_text(self, b, epoch):
        others = [o for o in self.birds if o is not b and o.alive and o.arrived < 0]
        if not others:
            return "No other bird is still flying.\n"
        sight, sure, unsure = {}, {}, {}
        shown = []
        for o in others:
            self.cue(o, epoch)                  # sets o.last_cue (None once the goal is in sight); deterministic
            if o.last_cue is None:
                h = compass16(bearing(self.goal[0] - o.pos[0], self.goal[1] - o.pos[1]))
                sight[h] = sight.get(h, 0) + 1
                shown.append((COMPASS16.index(h) * 22.5, 1.0))
                continue
            h = compass16(o.last_cue)
            (sure if o.informed else unsure)[h] = (sure if o.informed else unsure).get(h, 0) + 1
            shown.append((o.last_cue, 1.0))
        self._shown[b.aid] = shown

        def hist(d):
            return ", ".join(f"toward the {h} ({n})" for h, n in sorted(d.items(), key=lambda kv: (-kv[1], COMPASS16.index(kv[0]))))
        lines = []
        if sight:
            lines.append("- birds that can see the wintering grounds: " + hist(sight))
        if sure:
            lines.append("- birds that are fairly sure: " + hist(sure))
        if unsure:
            lines.append("- birds that are unsure: " + hist(unsure))
        text = (f"Reports at the roost from the other {len(others)} birds still flying (each bird's own sense of where "
                "the wintering grounds lie, and how many birds report it):\n" + "\n".join(lines) + "\n")
        if self.spec.pooled:
            text += self.pooled_text(b, epoch, others)
        if self.spec.cohesion:
            hd = {}
            for o in others:
                k = "holding position" if o.heading < 0 else compass16(o.heading)
                hd[k] = hd.get(k, 0) + 1
            if any(o.heading >= 0 for o in others) or epoch > 0:
                text += ("Headings the flock took on the last stretch: "
                         + ", ".join(f"{k} ({_plural(n, 'bird')})" for k, n in
                                     sorted(hd.items(), key=lambda kv: (-kv[1], kv[0]))) + ".\n")
            cx = sum(o.pos[0] for o in others) / len(others)
            cy = sum(o.pos[1] for o in others) / len(others)
            dd = dist((cx, cy), b.pos)
            near = sum(1 for o in others if dist(o.pos, b.pos) <= 8)
            where = ("around you" if dd < 1.5 else
                     f"{dd:.0f} units to your {compass16(bearing(cx - b.pos[0], cy - b.pos[1]))}")
            text += f"The centre of the flock is {where}; {_plural(near, 'bird')} {'is' if near == 1 else 'are'} within 8 units of you.\n"
        return text


def _cmean(hs: list):
    x = sum(math.sin(math.radians(h)) for h in hs)
    y = sum(math.cos(math.radians(h)) for h in hs)
    return None if abs(x) < 1e-9 and abs(y) < 1e-9 else (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def _pooled_text(self, b, epoch, others) -> str:
    """Pooled directions at the roost: the circular mean of every flying bird's report (its own included, so every
    bird sees the same numbers; a bird that can see the wintering grounds reports their true direction), and the mean
    of the birds that are fairly sure or can see the grounds."""
    flying = [b] + list(others)
    allh, good = [], []
    for o in flying:
        self.cue(o, epoch)
        h = (bearing(self.goal[0] - o.pos[0], self.goal[1] - o.pos[1]) if o.last_cue is None else o.last_cue)
        allh.append(h)
        if o.last_cue is None or o.informed:
            good.append(h)
    self.cue(b, epoch)                          # restore the deciding bird's own cue
    out = ""
    m = _cmean(allh)
    if m is not None:
        out += f"Pooled direction of all {len(allh)} birds' reports (yours included): toward the {compass16(m)}.\n"
    g = _cmean(good)
    if good and g is not None:
        out += (f"Pooled direction of the {_plural(len(good), 'bird')} that {'is' if len(good) == 1 else 'are'} fairly "
                f"sure or can see the wintering grounds: toward the {compass16(g)}.\n")
    return out


RoostMigrate.pooled_text = _pooled_text


# ----------------------------------------------------------------------------- construction
def make(mission: str, org_name: str, engine, seed: int, opp_engine=None, n_agents: int = 0):
    """A standard, targeted or scaling mission with a roost version."""
    from .missions import MISSIONS, TARGETED, spec as mission_spec
    spec, org = VERSIONS[org_name], ORGS[org_name]
    dense = False
    if mission in MISSIONS or mission in TARGETED:
        fam, cfg = mission_spec(mission)
    else:                                   # a mission of the scaling experiment (natureenv/scaling.py)
        from .scaling import SCALING_MISSIONS
        base, dense = SCALING_MISSIONS[mission]
        fam, cfg = mission_spec(base)
    if n_agents:
        if fam in ("nest", "migrate"):
            cfg = dataclasses.replace(cfg, n_agents=n_agents)
        elif dense:
            cfg = dataclasses.replace(cfg, n0=n_agents, n_max=n_agents)
        else:
            cfg = dataclasses.replace(cfg, n0=n_agents, n_max=max(n_agents, cfg.n_max if cfg.n_max > cfg.n0 else n_agents))
    if fam == "nest":
        m = RoostNest(cfg, org, engine, seed, spec)
    elif fam == "migrate":
        m = RoostMigrate(cfg, org, engine, seed, spec)
    else:
        m = RoostForage(cfg, org, engine, seed, opp_engine=opp_engine, spec=spec)
    if dense:
        for p in m.patches:
            if math.isfinite(p.volume):
                p.volume *= n_agents / 8.0
    return m
