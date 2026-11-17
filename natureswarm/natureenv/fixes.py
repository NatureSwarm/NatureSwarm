"""[In the paper: the designs corrected after the audit against their biological sources, in NatureEnv. Names: docs/name_mapping.md]

Fixed nature-inspired designs for NatureEnv (registrations/design_audit.md, registrations/prereg_design_fixes.md).

The audit of the bee, ant and flock designs found places where the implementation departs from the biology or presents
signals in a form a language model cannot use well. Each fixed design keeps its original's channel and changes only
what the audit names, one component at a time (FixSpec). The original designs (natureenv/common.py ORGS) are not
touched: the fixed designs are subclasses of the standard missions and live under their own names here, so every
stored episode of the original designs stays reproducible (tests/test_design_fixes.py).

bee2 (honeybee recruitment; Seeley 2010)
  strength   the dance strength is the dancer's own assessment (nest: its rating; foraging: food per tick of the round
             trip; migration: how sure it is of the way); the agent no longer chooses a separate SIGNAL
  counts     an agent sees how many of the advertisements it watched were for each option (abundance of dancers is
             the bee's cue of support) and, in foraging, what the sender found in the unit of the agent's own memory
             (the load of a patch, the round-trip time of a path)
  quorum     nest: the quorum counts only scouts at the cavity that rate it 7 or more (supporters), not every visitor
  blind      nest: an inspecting scout is not told how many others are at the cavity (independent assessment)
ant2 (stigmergy; Goss et al. 1989; Beckers et al. 1993; Grueter et al. 2011)
  deposit    marks are laid in proportion to what the trip brought (foraging: the load, nothing for an empty trip; nest:
             the rating; migration: how sure the bird is), not by a separate SIGNAL
  private    agents are told that their own recent experience outweighs marks (experienced ants follow route memory
             over conflicting pheromone), and what a unit of mark strength means
flock2 (bird flocks; Ballerini et al. 2008; Couzin et al. 2005)
  topo7      seven nearest neighbours instead of three (starlings interact with six to seven topological neighbours)
  average    migration: the neighbours' average heading is shown (alignment is an average, not a copy)
  weighting  migration: an explicit rule by certainty (an unsure bird aligns with the neighbours' average, a fairly sure
             bird keeps its own heading); nest and foraging: follow a neighbour only when it reports something better
             than one's own option; this replaces the conflicting 'move with them' and 'do not copy'

Every development version is a new name in VERSIONS; old versions are never changed.
"""
from __future__ import annotations

import dataclasses
import math
import random
from dataclasses import dataclass

from .common import (COMPASS16, FORMAT_RULES, Decision, Org, bearing, compass16, dist, stable_seed)
from .forage import FLUX_TEXT, ForageMission
from .migrate import MigrateMission
from .nest import DISTRACTORS, PREFERENCES, WEIGHTS, NestMission, describe


@dataclass(frozen=True)
class FixSpec:
    base: str                    # the original design: bee | ant | flock
    # bee2
    strength: bool = False
    counts: bool = False
    quorum_rating: float = 0.0   # > 0: nest quorum counts only scouts present that rate the cavity at least this
    blind: bool = False
    # ant2
    deposit: bool = False
    private: bool = False
    # flock2
    neighbours: int = 3
    average: bool = False
    weighting: bool = False


VERSIONS = {
    # round 1 (2026-11-03): every component named by the audit
    "bee2-v1": FixSpec("bee", strength=True, counts=True, quorum_rating=7.0, blind=True),
    "ant2-v1": FixSpec("ant", deposit=True, private=True),
    "flock2-v1": FixSpec("flock", neighbours=7, average=True, weighting=True),
}
ORIGINAL = {name: spec.base for name, spec in VERSIONS.items()}

CALL_STRENGTH = {"sees": 10.0, "fairly sure": 7.0, "unsure": 3.0}   # bee2/ant2 migration: the caller's certainty
RATE_SCALE = 60.0           # bee2 foraging: dance strength = min(10, 60 x load per tick of the round trip)


def fix_org(name: str) -> Org:
    """The Org of a fixed version: the original's kind and channel; the quorum of bee2 is the subclass's own rule."""
    spec = VERSIONS[name]
    if spec.base == "bee":
        return Org(name, "bee", quorum=spec.quorum_rating <= 0)
    if spec.base == "ant":
        return Org(name, "ant")
    return Org(name, "flock", neighbours=spec.neighbours)


ORGS = {name: fix_org(name) for name in VERSIONS}


# ----------------------------------------------------------------------------- the agents' instruction
def guide(spec: FixSpec, family: str) -> str:
    """The instruction about the organization. The fixed designs keep the original's wording where nothing changes:
    in the pilot, Gemini 2.5 Flash-Lite spent its reply budget on hidden reasoning more often when the mechanism was
    described in numbers (registrations/design_audit.md)."""
    if spec.base == "bee":
        if family == "nest":
            return ("Returning agents advertise options at the nest. An advertisement's strength is its sender's own "
                    "rating of the option, and advertisements fade as they are repeated. You watch four advertisements "
                    "at random, stronger ones more often, and you see how many of them were for each option.")
        if family == "migrate":
            return ("Birds call the others toward the heading they fly. A call's strength shows how sure its caller is "
                    "of the way, and calls fade as they are repeated.")
        if family == "trail":
            return ("Returning agents advertise options at the nest. An advertisement shows how long its sender's round "
                    "trip took.")
        return "Returning agents advertise options at the nest. An advertisement shows what its sender brought back from there."
    if spec.base == "ant":
        if family == "nest":
            return ("Scouts leave marks on the cavities they inspect, stronger for a cavity they rate well. Marks are "
                    "reinforced by every scout that adds to them and fade over time; you cannot see who left them. "
                    "Your own inspections tell you more than the marks do.")
        if family == "migrate":
            return ("Birds leave marks pointing along the heading they fly: a bird that sees the wintering grounds or "
                    "is fairly sure of its own sense of direction leaves a strong mark, an unsure bird a weak one. Marks "
                    "are reinforced by every bird that adds to them and fade over time; you sense only marks near you "
                    "and cannot see who left them. If you are fairly sure of your own sense of direction, trust it over "
                    "the marks.")
        return ("Agents leave marks in the environment on the options they used. Marks are reinforced by every agent "
                "that adds to them and fade over time; you cannot see who left them. Only agents that came back with "
                "food leave marks. Prefer what you found yourself to the marks.")
    k = {7: "seven", 3: "three"}.get(spec.neighbours, str(spec.neighbours))
    if family == "migrate":
        if spec.weighting:
            return (f"You can see the headings of your {k} nearest neighbours and their average heading. Flocking birds "
                    "align with the average heading of their neighbours and correct it by their own sense of "
                    "direction. If you are unsure of your own sense of direction, fly the neighbours' average heading "
                    "or one compass point from it toward your own sense. If you are fairly sure of it, or can see the "
                    "wintering grounds, fly your own heading, and the others will align with you. Stay close enough "
                    "not to be isolated.")
        return (f"You can see only what your {k} nearest neighbours are doing. Move with them when their choice seems "
                "sound, stay close enough not to be isolated, and keep your own judgement rather than copying.")
    what = (f"which cavity each of your {k} nearest neighbours prefers and how it rates it" if family == "nest"
            else f"where each of your {k} nearest neighbours is heading and how long its last trip there took"
            if family == "trail" else
            f"where each of your {k} nearest neighbours is heading and what it last brought back from there")
    if spec.weighting:
        mine = "your own preferred cavity" if family == "nest" else "your own best option"
        better = ("rates another cavity higher than you rate yours" if family == "nest"
                  else "took a faster path than your own fastest" if family == "trail"
                  else "brought back more from its destination than you got from your own best option")
        return (f"You can see {what}. Keep to {mine} unless a neighbour {better}; then you may go with it and judge "
                "for yourself.")
    return (f"You can see only what your {k} nearest neighbours are doing. Move with them when their choice seems sound, "
            "stay close enough not to be isolated, and keep your own judgement rather than copying.")


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _a(n: int) -> str:
    """'a 9' or 'an 8' (an article before a number of ticks)."""
    return ("an " if str(n).startswith("8") or n in (11, 18) else "a ") + str(n)


def _num(n: int) -> str:
    return {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}.get(n, str(n))


# ----------------------------------------------------------------------------- nest-site selection
class FixNest(NestMission):
    def __init__(self, cfg, org, engine, seed, spec: FixSpec):
        self.spec = spec
        super().__init__(cfg, org, engine, seed)
        self._dance_seen = {}            # bee2: scout -> {sid: number of watched dances for it}

    def system(self) -> str:
        return ("You are one scout of a colony of " f"{self.cfg.n_agents} scouts that must choose a new home cavity. "
                + PREFERENCES + " " + guide(self.spec, "nest") + " Scouting a cavity takes one round; the colony "
                "moves into the cavity that wins enough support, so recommend only what you have reason to trust."
                + self.exposure_text())

    # ---- bee2: dances with counts
    def _bee_info(self, s, rnd: int) -> list:
        if not self.spec.counts:
            return super()._bee_info(s, rnd)
        pool = list(self.dances)
        weights = [max(0.1, st) for _, st, _ in pool]
        rng = random.Random(stable_seed(self.seed, s.aid, rnd, "dance"))
        seen, n = {}, {}
        draws = 0
        for _ in range(min(4, len(pool))):
            sid, st, aid = rng.choices(pool, weights=weights)[0]
            if aid != s.aid:
                draws += 1
                seen[sid] = max(seen.get(sid, 0), st)
                n[sid] = n.get(sid, 0) + 1
        self._dance_seen[s.aid] = (draws, n)
        out = []
        for sid, st in sorted(seen.items(), key=lambda kv: (-n[kv[0]], -kv[1])):
            out.append((sid, f"Follow an advertisement for the cavity {self.sites[sid].where} ({n[sid]} of the {draws} "
                             f"you watched, strength up to {st:.0f} of 10)",
                        f"- the cavity {self.sites[sid].where}: {n[sid]} of the {draws} advertisements you watched, "
                        f"strength up to {st:.0f} of 10"))
        return out

    # ---- flock2: neighbours' preferences summarized per cavity
    def _channel(self, s, rnd: int) -> list:
        if not (self.spec.base == "flock" and self.spec.weighting):
            return super()._channel(s, rnd)
        out = []
        for sid, rs in self._flock_prefs(s).items():
            out.append((sid, f"Go where {_plural(len(rs), 'neighbour')} prefer{'s' if len(rs) == 1 else ''}: the cavity "
                             f"{self.sites[sid].where} (they rate it {', '.join(f'{r:.0f}' for r in rs)}/10)", ""))
        return out

    def _flock_prefs(self, s) -> dict:
        prefs = {}
        for j in self.neigh[s.aid]:
            o = self.scouts[j]
            if o.pref >= 0:
                prefs.setdefault(o.pref, []).append(o.pref_rating)
        return dict(sorted(prefs.items(), key=lambda kv: (-max(kv[1]), -len(kv[1]))))

    def _channel_text(self, s, rnd: int) -> str:
        if self.spec.base == "bee" and self.spec.counts:
            lines = [t for _, _, t in self._seen.get(s.aid, []) if t]
            return ("Advertisements you watched at the nest:\n" + "\n".join(lines) + "\n") if lines else \
                "You watched no advertisements this round.\n"
        if self.spec.base == "flock" and self.spec.weighting:
            prefs = self._flock_prefs(s)
            none = sum(1 for j in self.neigh[s.aid] if self.scouts[j].pref < 0)
            lines = [f"- the cavity {self.sites[sid].where}: preferred by {_plural(len(rs), 'neighbour')}, rated "
                     f"{', '.join(f'{r:.0f}' for r in rs)}/10" for sid, rs in prefs.items()]
            if none:
                lines.append(f"- {_plural(none, 'neighbour')} with no preference yet")
            return (f"What your {_num(len(self.neigh[s.aid]))} nearest neighbours currently prefer:\n" + "\n".join(lines)
                    + "\n")
        return super()._channel_text(s, rnd)

    # ---- inspections: no SIGNAL (bee2, ant2) and no crowd count (bee2)
    def visit_decisions(self, rnd: int, moves: list) -> list:
        sp = self.spec
        if not (sp.strength or sp.deposit or sp.blind):
            return super().visit_decisions(rnd, moves)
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
            arrivals.append(s)
        counts = {}
        for s in arrivals:
            if s.aid not in self.liars:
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
            else:
                names = rng.sample(list(WEIGHTS), self.cfg.attrs_per_visit)
                seen = " ".join(describe(n, site.attrs[n], rng) for n in names) + " " + rng.choice(DISTRACTORS)
            extra = ""
            if (self.org.bee_channel or self.org.commit) and not sp.blind:
                extra = f"There are {counts[s.location] - 1} other scouts at this cavity right now.\n"
            fields = ["RATING"]
            ask = "RATING: <0-10, how good this cavity is for the colony>"
            if self.org.kind in ("bee", "ant") and self.org.graded and not (sp.strength or sp.deposit):
                fields.append("SIGNAL")
                ask += ("\nSIGNAL: <0-10, how strongly you will advertise it at the nest>" if self.org.kind == "bee"
                        else "\nSIGNAL: <0-10, how strongly you will mark it>")
            body = (f"Round {rnd + 1} of {self.cfg.rounds}. You reached the cavity {site.where}.\n{seen}\n{extra}"
                    f"\n{FORMAT_RULES}\n{ask}")
            d = Decision(s.aid, rnd * 2 + 1, self.system(), body, 1, tuple(fields), want_message=False, default=1)
            decs.append((s, d))
        self.engine.run([d for s, d in decs if s.aid not in self.liars])
        self._visits = (decs, counts)
        return decs, counts

    def step(self, rnd: int):
        self._visits = None
        super().step(rnd)
        # bee2: quorum of supporters (scouts at the cavity this round that rate it at least quorum_rating)
        if (self.spec.quorum_rating > 0 and self._visits is not None and self.decision is None
                and self.commit_allowed(rnd)):
            decs, counts = self._visits
            q = max(3, math.ceil(0.5 * self.cfg.n_agents))
            support = {}
            for s, d in decs:
                if s.aid in self.liars or not self.sites[s.location].available:
                    continue
                if (d.out.get("rating") or 0) >= self.spec.quorum_rating:
                    support[s.location] = support.get(s.location, 0) + 1
            for sid, c in sorted(support.items(), key=lambda kv: (-kv[1], kv[0])):
                if c >= q:
                    self.decision = (sid, rnd, "quorum")
                    break
            if self.trace:
                self.trace[-1]["support"] = {str(k): v for k, v in support.items()}


# ----------------------------------------------------------------------------- foraging and competition
class FixForage(ForageMission):
    def __init__(self, cfg, org, engine, seed, opp_engine=None, spec: FixSpec = None):
        self.spec = spec
        super().__init__(cfg, org, engine, seed, opp_engine=opp_engine)
        self._dance_info = {}        # bee2: (destination, agent, until) -> (load, round-trip ticks)
        self._rows = {}              # bee2: the dances watched by the agent deciding now

    def fixed(self, col) -> bool:
        return col.org.name in VERSIONS

    def system(self, col) -> str:
        if not self.fixed(col):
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
        fam = "trail" if self.cfg.variant in ("trail", "shortcut", "block") else "forage"
        return f"You are a forager in a colony of up to {col.n_max} agents. {goal} {guide(self.spec, fam)}"

    def dance_rows(self, col, a, tick: int) -> list:
        """bee2: the dances this forager watches (three draws from the live dances of others, by strength, as in the
        original): per destination, how many of the watched dances were for it and what its strongest dancer brought
        back in how long a round trip."""
        key = (col.cid, a.aid, tick)
        if key in self._rows:
            return self._rows[key]
        live = [d for d in col.dances if d[3] >= tick and d[2] != a.aid]
        best, n, draws = {}, {}, 0
        if live:
            rng = random.Random(stable_seed(self.seed, col.cid, a.aid, tick, "dance"))
            for _ in range(min(3, len(live))):
                pid, st, aid, until = rng.choices(live, weights=[max(0.1, d[1]) for d in live])[0]
                draws += 1
                n[pid] = n.get(pid, 0) + 1
                if pid not in best or st > best[pid][0]:
                    best[pid] = (st, self._dance_info.get((pid, aid, until), (0.0, 0)))
        rows = [(pid, n[pid], draws, best[pid][0], best[pid][1]) for pid in sorted(best, key=lambda p: (-best[p][0], p))]
        self._rows = {key: rows}
        return rows

    def channel(self, col, a, tick: int) -> list:
        if not self.fixed(col):
            return super().channel(col, a, tick)
        sp = self.spec
        if sp.base == "bee" and sp.counts:
            return [(pid, f"Follow an advertisement for {self.where(col, self.patches[pid])} ({self._ad_note(pid, load, dur)})")
                    for pid, cnt, draws, st, (load, dur) in self.dance_rows(col, a, tick)]
        if sp.base == "flock" and sp.weighting:
            out = []
            for j in self.neighbours(col, a):
                o = col.agents[j]
                if o.target >= 0:
                    out.append((o.target, f"Go with neighbour {j} to {self.where(col, self.patches[o.target])}"
                                + self._neigh_note(o, o.target, label=True)))
            return out
        return super().channel(col, a, tick)

    def _ad_note(self, pid: int, load: float, dur: int, best: bool = False) -> str:
        """bee2: what an advertisement shows, in the unit of the agent's own memory of that destination (the load of a
        patch; the round-trip time of a path)."""
        who = "the strongest sender's" if best else "its sender's"
        if self.patches[pid].route:
            return f"{who} round trip took {dur} ticks"
        return f"{who.replace(chr(39) + 's', '')} brought back {load:.2f}"

    def _neigh_note(self, o, pid: int, label: bool = False) -> str:
        """flock2: what a neighbour got from the destination it is heading for (its last load there, or on a path its
        last trip time); nothing when it has not been there."""
        if self.patches[pid].route:
            m = o.memory.get(pid)
            if m is None or m[2] is None:
                return ""
            return f" (its last trip there took {m[2]} ticks)" if label else f"; its last trip there took {m[2]} ticks"
        if o.last and o.last.get("pid") == pid:
            y = o.last["yield"]
            return f" (it brought back {y:.2f} from there last time)" if label else f"; it brought back {y:.2f} from there last time"
        return ""

    def channel_text(self, col, a, tick: int) -> str:
        if not self.fixed(col):
            return super().channel_text(col, a, tick)
        sp = self.spec
        if sp.base == "bee" and sp.counts:
            lines = [f"- {self.where(col, self.patches[pid])}: {cnt} of the {draws} advertisements you watched; "
                     f"{self._ad_note(pid, load, dur, best=True)}"
                     for pid, cnt, draws, st, (load, dur) in self.dance_rows(col, a, tick)
                     if self.patches[pid].appears <= tick]
            return ("Advertisements you watched at the nest:\n" + "\n".join(lines) + "\n") if lines else \
                "You watched no advertisements.\n"
        if sp.base == "flock" and sp.weighting:
            lines = []
            for j in self.neighbours(col, a):
                o = col.agents[j]
                if o.target >= 0:
                    what = f"heading for {self.where(col, self.patches[o.target])}" + self._neigh_note(o, o.target)
                else:
                    what = f"exploring to the {o.exploring}" if o.exploring else "at the nest"
                lines.append(f"- neighbour {j}: {what}")
            return f"Your {_num(len(lines))} nearest neighbours:\n" + "\n".join(lines) + "\n"
        return super().channel_text(col, a, tick)

    def decide(self, tick: int):
        """As ForageMission.decide; a fixed design's agents are not asked for a SIGNAL (bee2, ant2): the signal is
        computed from the trip in signal()."""
        if not any(self.fixed(c) for c in self.colonies) or not (self.spec.strength or self.spec.deposit):
            return super().decide(tick)
        for ci, col in enumerate(self.colonies):
            eng = self.engines[ci]
            if not self.fixed(col):
                self._decide_one(ci, col, eng, tick, base=True)
                continue
            self._decide_one(ci, col, eng, tick, base=False)

    def _decide_one(self, ci, col, eng, tick, base: bool):
        self.come_home(col, tick)
        idle = [a for a in col.agents if a.busy_until <= tick]
        if not idle:
            return
        if col.org.kind == "hierarchy":
            if tick % self.cfg.coord_every == 0:
                self.coordinate(col, idle, tick, eng)
            return
        decs, meta = [], []
        for a in idle:
            opts = self.options(col, a, tick)
            last = ""
            if a.last:
                pid = a.last.get("pid", -1)
                if pid >= 0 and not a.last.get("found"):
                    p = self.patches[pid]
                    last = (f"Your last trip: {self.where(col, p)}. "
                            + (f"You saw {p.text}. " if not p.route else "")
                            + f"You brought back {a.last['yield']:.2f} units; {a.last['note']}.\n")
                else:
                    last = f"Your last trip: {a.last['note']}.\n"
            fields, ask = ["DECISION"], ""
            if base and col.org.kind in ("bee", "ant") and col.org.graded and a.last and a.last.get("pid", -1) >= 0:
                fields.insert(0, "SIGNAL")
                ask = ("SIGNAL: <0-10, how strongly you advertise your last destination at the nest>\n" if col.org.kind == "bee"
                       else "SIGNAL: <0-10, how strongly you mark your last destination>\n")
            elif base and col.org.kind == "beeant" and col.org.graded and a.last and a.last.get("pid", -1) >= 0:
                fields = ["SIGNAL", "MARK", "DECISION"]
                ask = ("SIGNAL: <0-10, how strongly you advertise your last destination at the nest>\n"
                       "MARK: <0-10, how strongly you mark your last destination>\n")
            want_msg = col.org.kind == "broadcast"
            if want_msg:
                ask += "MESSAGE: <one short sentence for the colony>\n"
            body = (f"Tick {tick} of {self.cfg.ticks}. The colony has collected {col.food:.1f} units so far and has "
                    f"{len(col.agents)} members.\n{last}{self.channel_text(col, a, tick)}Options:\n"
                    + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(opts))
                    + f"\n\n{FORMAT_RULES}\n{ask}DECISION: <option number>")
            if base and self.noentry_asked(col, a):
                fields.insert(len(fields) - 1, "AVOID")
                ask += (f"AVOID: <1 to leave a no-entry mark on {self.where(col, self.patches[a.last['pid']])} because "
                        "it was poor or exhausted, which weakens the marks toward it; 0 otherwise>\n")
            if base and self.stop_asked(col, a):
                fields.insert(len(fields) - 1, "STOP")
                ask += (f"STOP: <1 to give stop signals to the foragers advertising {self.where(col, self.patches[a.last['pid']])}"
                        " because it is poor, exhausted or worse than your own best option; 0 otherwise>\n")
            sysmsg = self.system(col) + (f" {a.trait}" if a.trait else "")
            if base and self.cfg.dance_cost > 0 and col.org.bee_channel:
                sysmsg += (" Advertising takes time at the nest that you could spend collecting: every 10 points of "
                           "advertisement strength cost you about " f"{self.cfg.dance_cost:g} ticks.")
            d = Decision(a.aid + 1000 * col.cid, tick, sysmsg, body, len(opts), tuple(fields),
                         want_message=want_msg, default=len(opts))
            decs.append(d)
            meta.append((a, opts, d))
        eng.run(decs)
        stops, avoids = [], []
        for a, opts, d in meta:
            if "STOP" in d.fields and (d.out.get("stop") or 0) >= 0.5:
                stops.append((a.last["pid"], a.aid))
            if "AVOID" in d.fields and (d.out.get("avoid") or 0) >= 0.5:
                avoids.append((a.last["pid"], a.aid))
            self.signal(col, a, d.out, tick)
            self.start_trip(col, a, opts[d.out["decision"] - 1], tick)
        if stops:
            self.apply_stops(col, stops, tick)
        if avoids:
            for pid, aid in avoids:
                if pid in col.pheromone:
                    col.pheromone[pid] *= (1 - col.org.noentry)
            col.noentry += [(tick, pid, aid) for pid, aid in avoids]

    def signal(self, col, a, out: dict, tick: int):
        if not self.fixed(col) or not (self.spec.strength or self.spec.deposit):
            return super().signal(col, a, out, tick)
        if not a.last or a.last.get("pid", -1) < 0:
            return
        pid = a.last["pid"]
        load = float(a.last.get("yield", 0.0))
        dur = a.last.get("dur") or 0
        if self.spec.strength and col.org.bee_channel:
            s = min(10.0, RATE_SCALE * load / dur) if dur else 0.0
            if s >= 1:
                col.dances.append((pid, s, a.aid, tick + 4))
                self._dance_info[(pid, a.aid, tick + 4)] = (load, dur)
        if self.spec.deposit and col.org.ant_channel:
            if load > 0:
                col.pheromone[pid] = col.pheromone.get(pid, 0.0) + load


# ----------------------------------------------------------------------------- migration
def _cmean(hs: list):
    x = sum(math.sin(math.radians(h)) for h in hs)
    y = sum(math.cos(math.radians(h)) for h in hs)
    if abs(x) < 1e-9 and abs(y) < 1e-9:
        return None
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def _adiff(a: float, b: float) -> float:
    d = abs((a - b) % 360)
    return min(d, 360 - d)


class FixMigrate(MigrateMission):
    def __init__(self, cfg, org, engine, seed, spec: FixSpec):
        self.spec = spec
        super().__init__(cfg, org, engine, seed)
        self._certainty = {}         # bird -> sees | fairly sure | unsure at its current decision

    def system(self) -> str:
        return (f"You are one of {self.cfg.n_agents} migrating birds flying to wintering grounds you cannot yet see. "
                "Your own sense of direction is imperfect, and some members of the group know the way better than "
                "others. Hawks hunt along the route and take birds that fly alone, so keep company when you can. "
                + guide(self.spec, "migrate"))

    def cue(self, b, epoch: int) -> str:
        text = super().cue(b, epoch)
        self._certainty[b.aid] = ("sees" if b.last_cue is None else "fairly sure" if b.informed else "unsure")
        return text

    def bee_text(self, b, epoch: int) -> tuple:
        if not self.spec.counts:
            return super().bee_text(b, epoch)
        if not self.adverts:
            return "", []
        rng = random.Random(stable_seed(self.seed, b.aid, epoch, "adv"))
        pool = [a for a in self.adverts if a[2] != b.aid]
        if not pool:
            return "", []
        seen, n = {}, {}
        k = min(4, len(pool))
        for _ in range(k):
            h, s, _ = rng.choices(pool, weights=[max(0.1, a[1]) for a in pool])[0]
            key = compass16(h)
            seen[key] = max(seen.get(key, 0), s)
            n[key] = n.get(key, 0) + 1
        lines = [f"- toward the {h}: {n[h]} of the {k} calls you heard, the strongest {s:.0f} of 10"
                 for h, s in sorted(seen.items(), key=lambda kv: (-n[kv[0]], -kv[1]))]
        return ("Calls you heard from other birds:\n" + "\n".join(lines) + "\n",
                [(COMPASS16.index(h) * 22.5, s) for h, s in seen.items()])

    def channel_text(self, b, epoch: int) -> str:
        if not (self.spec.base == "flock" and self.spec.average):
            return super().channel_text(b, epoch)
        others = [o for o in self.birds if o is not b and o.alive and o.arrived < 0]
        others.sort(key=lambda o: dist(o.pos, b.pos))
        k = min(self.org.neighbours, len(others))
        near = others[:k]
        self._shown[b.aid] = [(o.heading, 1.0) for o in near if o.heading >= 0]
        if not near:
            return "No other bird is near you.\n"
        lines = []
        for o in near:
            dd = dist(o.pos, b.pos)
            where = "beside you" if dd < 1 else f"{dd:.0f} units to your {compass16(bearing(o.pos[0] - b.pos[0], o.pos[1] - b.pos[1]))}"
            lines.append(f"- a bird {where}, " + (f"flying {compass16(o.heading)}" if o.heading >= 0 else "holding position"))
        hs = [o.heading for o in near if o.heading >= 0]
        avg = _cmean(hs) if hs else None
        if avg is None:
            summary = "None of them is flying yet.\n"
        else:
            close = sum(1 for h in hs if _adiff(h, avg) <= 45)
            summary = (f"Their average heading: {compass16(avg)} ({close} of the {len(hs)} flying birds within 45 degrees "
                       "of it).\n")
        return (f"Your {_num(len(near))} nearest neighbours:\n" + "\n".join(lines) + "\n" + summary)

    def decide(self, epoch: int, tick: int):
        """As MigrateMission.decide; bee2 and ant2 birds are not asked for a SIGNAL: a call or mark is as strong as
        the bird is sure of the way (CALL_STRENGTH)."""
        if not (self.spec.strength or self.spec.deposit):
            return super().decide(epoch, tick)
        act = self.active()
        if not act:
            return
        self._shown = {}
        self._heard = {}
        decs = []
        for b in act:
            where, cue, danger = self.where(b), self.cue(b, epoch), self.danger(b)
            chan = self.channel_text(b, epoch)
            body = (f"Time {tick} of {self.cfg.ticks}. {where}\n{cue}\n{danger}"
                    f"{chan}Choose your heading for the next stretch.\nOptions:\n"
                    + "\n".join(f"{i + 1}. Fly {h}" for i, h in enumerate(COMPASS16)) + "\n17. Hold position\n\n"
                    + f"{FORMAT_RULES}\nDECISION: <option number>")
            decs.append(Decision(b.aid, tick, self.system(), body, 17, ("DECISION",), want_message=False, default=17))
        social = {b.aid: self.social_heading(b) for b in act}
        self.engine.run(decs)
        new_adv = []
        for b, d in zip(act, decs):
            k = d.out["decision"]
            true = bearing(self.goal[0] - b.pos[0], self.goal[1] - b.pos[1])
            self.choices.append((epoch, b.aid, round(true, 1), None if b.last_cue is None else round(b.last_cue, 1),
                                 social[b.aid], None if k == 17 else (k - 1) * 22.5, int(b.informed)))
            b.heading = -1.0 if k == 17 else (k - 1) * 22.5
            s = CALL_STRENGTH[self._certainty.get(b.aid, "unsure")]
            if b.heading >= 0 and self.org.bee_channel:
                key = compass16(b.heading)
                rep = b.signal_repeats.get(key, 0)
                s_eff = s * (1 - self.org.attrition) ** rep
                b.signal_repeats[key] = rep + 1
                if s_eff >= 1:
                    new_adv.append((b.heading, s_eff, b.aid))
            if b.heading >= 0 and self.org.ant_channel:
                self.marks.append((b.pos, b.heading, s / 10.0))
        if self.org.bee_channel:
            self.adverts = new_adv


# ----------------------------------------------------------------------------- construction
def make(mission: str, org_name: str, engine, seed: int, opp_engine=None, n_agents: int = 0):
    """A standard or targeted mission with a fixed design."""
    from .missions import spec as mission_spec
    spec, org = VERSIONS[org_name], ORGS[org_name]
    fam, cfg = mission_spec(mission)
    if n_agents:
        if fam in ("nest", "migrate"):
            cfg = dataclasses.replace(cfg, n_agents=n_agents)
        else:
            cfg = dataclasses.replace(cfg, n0=n_agents, n_max=max(n_agents, cfg.n_max if cfg.n_max > cfg.n0 else n_agents))
    if fam == "nest":
        return FixNest(cfg, org, engine, seed, spec)
    if fam == "migrate":
        return FixMigrate(cfg, org, engine, seed, spec)
    return FixForage(cfg, org, engine, seed, opp_engine=opp_engine, spec=spec)
