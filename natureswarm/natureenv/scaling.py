"""Agent-number scaling experiment (pre-registered in registrations/prereg_scaling.md).

Two additions, both behind new names; every existing mission and organization is unchanged:

hierarchy2    a two-level hierarchy, the conventional way to scale a chain of command. The colony is split into
              fixed groups of about GROUP agents (by agent number). Each group has its own coordinator, which reads
              only its group's reports, gives every idle member of its group an order and recommends one option to
              a top coordinator. The top coordinator reads only the group coordinators' recommendations and sets
              the colony's common course: in migration the one heading of the whole flock, in nest-site selection a
              cavity for every group to look at next round and the commitment of the colony, in foraging a
              destination for every group to consider next time. Group coordinators run in parallel, then the top
              coordinator (two sequential stages per decision).
forage-dense  forage-patchy with the food of every patch multiplied by N / 8, so that food per agent stays that of
              the default colony of 8 foragers at every colony size (same landscape, seed by seed).

make() builds every mission of the experiment; organizations other than hierarchy2 use the standard mission classes.
"""
from __future__ import annotations

import dataclasses
import math
import random
import re

from .common import (COMPASS8, COMPASS16, FORMAT_RULES, ORG_GUIDE, ORGS, Decision, Org, bearing, compass16,
                     parse_orders, stable_seed)
from .forage import ForageMission
from .migrate import MigrateMission
from .missions import spec
from .nest import PREFERENCES, NestMission

GROUP = 10                     # agents per group coordinator (about)
H2 = Org("hierarchy2", "hierarchy")
H2_GUIDE = ("Group coordinators each collect the reports of about ten agents and assign their work; a top "
            "coordinator reads the group coordinators' recommendations and sets the colony's common course. "
            "Follow your group coordinator's orders.")
DESIGNS = ["solitary", "bee", "ant", "flock", "hierarchy-wide", "broadcast", "board", "hierarchy2"]
SCALING_ORGS = {**{k: ORGS[k] for k in DESIGNS if k in ORGS}, "hierarchy2": H2}
# mission label -> (standard mission it is built from, food scaled with the colony)
SCALING_MISSIONS = {"nest-k7-static": ("nest-k7-static", False), "migrate-f10-hawks": ("migrate-f10-hawks", False),
                    "forage-dense": ("forage-patchy", True)}


def n_groups(n: int) -> int:
    return max(1, math.ceil(n / GROUP))


def group_of(aid: int, n: int) -> int:
    """Fixed group of an agent: contiguous blocks of agent numbers, sizes differing by at most one."""
    return aid * n_groups(n) // n


def _num(label: str, text: str):
    m = re.findall(rf"{label}\s*[:=\-]\s*(?:option\s*)?#?\(?(\d+)", re.sub(r"[*_`]", "", text or ""), flags=re.I)
    return int(m[-1]) if m else None


def _and_list(items: list) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _budget(engine, size: int):
    """Coordinator reply budget: as for the standard coordinator, 600 tokens or 400 + 20 per agent ordered."""
    keep = engine.max_output_tokens
    engine.max_output_tokens = max(keep, 600, 400 + 20 * size)
    return keep


# ----------------------------------------------------------------------------- nest-site selection
class NestH2(NestMission):
    """hierarchy2 for nest-site selection."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.focus = None              # cavity the top coordinator pointed every group to last round
        self.h2_log = []               # (round, group recommendations, focus, commit)

    def system(self) -> str:
        return super().system().replace(ORG_GUIDE["hierarchy"], H2_GUIDE)

    def _coordinate(self, rnd: int, scouts: list) -> list:
        n, G = self.cfg.n_agents, n_groups(self.cfg.n_agents)
        groups = [[s for s in scouts if group_of(s.aid, n) == g] for g in range(G)]
        decs, menus = [], []
        for g, members in enumerate(groups):
            heard = {s.aid for s in members}
            reports, reported, msgs = self.reports(heard)
            secs = list(range(8))
            random.Random(stable_seed(self.seed, rnd, g, "coord-order")).shuffle(secs)
            menu = ([("explore", sec, f"Explore to the {COMPASS8[sec]} for unknown cavities") for sec in secs]
                    + [("cavity", sid, f"Inspect the cavity {self.sites[sid].where}") for sid in reported])
            top = ""
            if self.focus is not None:
                top = f"The top coordinator asks every group to look at the cavity {self.sites[self.focus].where}.\n"
                if self.focus not in reported:
                    menu.append(("cavity", self.focus, f"Inspect the cavity {self.sites[self.focus].where} "
                                                       "(the top coordinator's choice)"))
            menu.append(("stay", -1, "Stay at the nest this round"))
            body = (f"Round {rnd + 1} of {self.cfg.rounds}. You coordinate group {g + 1} of {G}: {len(members)} of "
                    f"the colony's {n} scouts. " + PREFERENCES + self.exposure_text() + "\n"
                    + "Reports from your group's scouts so far:\n" + ("\n".join(reports) if reports else "none") + "\n"
                    + ("Latest messages from your group:\n" + "\n".join(msgs) + "\n" if msgs else "") + top
                    + "Options for every scout of your group (the same numbers for all scouts):\n"
                    + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(menu))
                    + "\n\nAssign every scout of your group one option number. Then recommend to the top coordinator "
                      "the cavity your group's evidence favours, by its option number (0 if there is none yet).\n"
                    + FORMAT_RULES.replace("each on its own line", "one per scout") + "\n"
                    + "\n".join(f"SCOUT {s.aid}: <option number>" for s in members)
                    + "\nRECOMMEND: <option number of a cavity, or 0>")
            decs.append(Decision(-2 - g, rnd * 2, "You coordinate one group of scouts in a colony's search for a new "
                                 "home.", body, len(menu), fields=(), default=0))
            menus.append(menu)
        keep = _budget(self.engine, max(len(m) for m in groups))
        self.engine.run(decs)
        self.engine.max_output_tokens = keep
        moves, recs = [], []
        for members, menu, d in zip(groups, menus, decs):
            if self.engine.policy is not None:
                got = {s.aid: d.out[f"scout{s.aid}"] for s in members if d.out.get(f"scout{s.aid}") is not None}
                r = d.out.get("recommend")
            else:
                got = parse_orders(d.raw, "SCOUT", [s.aid for s in members])
                r = _num("RECOMMEND", d.raw)
            miss = sum(1 for s in members if not 1 <= got.get(s.aid, 0) <= len(menu))
            self.missing_orders += miss
            self.engine.order_failures += miss
            for s in members:
                k = got.get(s.aid, len(menu))
                kind, target, label = menu[k - 1] if 1 <= k <= len(menu) else menu[-1]
                if kind == "cavity":
                    kind = "visit" if target in s.memory else "follow"
                moves.append((s, (kind, target, label)))
            r = int(r) if r is not None else 0
            recs.append(menu[r - 1][1] if 1 <= r <= len(menu) and menu[r - 1][0] == "cavity" else None)
        return self._top(rnd, groups, recs, moves)

    def _top(self, rnd: int, groups: list, recs: list, moves: list) -> list:
        cand = list(dict.fromkeys(r for r in recs if r is not None))
        if not cand:
            self.h2_log.append((rnd + 1, recs, self.focus, 0))
            return moves
        lines = []
        for g, (members, sid) in enumerate(zip(groups, recs)):
            if sid is None:
                lines.append(f"- group {g + 1} ({len(members)} scouts): no recommendation yet")
                continue
            rts = [f"{s.memory[sid][0]:.0f}" for s in members if sid in s.memory]
            lines.append(f"- group {g + 1} ({len(members)} scouts) recommends the cavity {self.sites[sid].where}"
                         + (f"; its scouts rated it {_and_list(rts)} out of 10" if rts else
                            "; none of its scouts has inspected it yet"))
        menu = [("cavity", sid, f"The cavity {self.sites[sid].where}") for sid in cand]
        may_commit = self.commit_allowed(rnd)
        body = (f"Round {rnd + 1} of {self.cfg.rounds}. You are the top coordinator of a colony of {self.cfg.n_agents} "
                f"scouts in {len(groups)} groups, each with its own coordinator. " + PREFERENCES + self.exposure_text()
                + "\nRecommendations of the group coordinators this round:\n" + "\n".join(lines)
                + "\n\nCavities recommended:\n" + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(menu))
                + "\n\nChoose the cavity every group should look at next round."
                + (" If the evidence clearly favours one cavity, commit the colony to it by giving its option number."
                   if may_commit else "")
                + "\n" + FORMAT_RULES + "\nFOCUS: <option number>"
                + ("\nCOMMIT: <option number of a cavity, or 0 for no commitment>" if may_commit else ""))
        d = Decision(-1, rnd * 2, "You are the top coordinator of a colony's search for a new home.", body, len(menu),
                     fields=(), default=0)
        keep = _budget(self.engine, 0)
        self.engine.run([d])
        self.engine.max_output_tokens = keep
        if self.engine.policy is not None:
            f, c = d.out.get("focus"), d.out.get("commit")
        else:
            f, c = _num("FOCUS", d.raw), _num("COMMIT", d.raw)
        f, c = int(f or 0), int(c or 0) if may_commit else 0
        if 1 <= f <= len(menu):
            self.focus = menu[f - 1][1]
        else:
            self.engine.order_failures += 1
        self.h2_log.append((rnd + 1, recs, self.focus, c))
        if 1 <= c <= len(menu) and self.decision is None:
            sid = menu[c - 1][1]
            if self.sites[sid].available:
                self.decision = (sid, rnd, "coordinator")
            else:
                # as for the standard coordinator: the colony learns the cavity is unusable and loses the round
                self.failed_commits += 1
                moves = [(s, ("stay", -1, "")) for s, _ in moves]
                for s in self.scouts:
                    if sid in s.memory:
                        s.memory[sid] = (0.0, rnd + 1)
                        if s.pref == sid:
                            best = max(s.memory.items(), key=lambda kv: (kv[1][0], kv[1][1]))
                            s.pref, s.pref_rating = (best[0], best[1][0]) if best[1][0] >= 1 else (-1, 0.0)
        return moves

    def run(self) -> dict:
        res = super().run()
        res["h2_log"] = [[r, [x if x is not None else -1 for x in recs], -1 if f is None else f, c]
                         for r, recs, f, c in self.h2_log]
        return res


# ----------------------------------------------------------------------------- migration
class MigrateH2(MigrateMission):
    """hierarchy2 for migration: group coordinators pool their birds' reports and recommend a heading; the top
    coordinator sets one heading for the whole flock from the recommendations."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.top_heading = None
        self.h2_log = []               # (epoch, group recommendations in degrees or -1, top heading or -1)

    def lead(self, act: list, epoch: int, tick: int):
        n, G = self.cfg.n_agents, n_groups(self.cfg.n_agents)
        groups = [(g, [b for b in act if group_of(b.aid, n) == g]) for g in range(G)]
        groups = [(g, m) for g, m in groups if m]
        opts = "\n".join(f"{i + 1}. Fly {h}" for i, h in enumerate(COMPASS16)) + "\n17. Hold position"
        top = ("" if self.top_heading is None else
               f"The top coordinator's last heading for the whole flock: {compass16(self.top_heading)}.\n"
               if self.top_heading >= 0 else "At the last decision the top coordinator held the flock in place.\n")
        decs = []
        for g, members in groups:
            lines = [self.report(b, epoch) for b in members]
            body = (f"Time {tick} of {self.cfg.ticks}. You coordinate group {g + 1} of {G} in the flock: {len(members)} "
                    "birds. Every bird of your group reports its position and its own sense of where the wintering "
                    "grounds lie:\n" + "\n".join(lines) + "\n" + top
                    + "Recommend to the top coordinator the heading your group's reports support.\n\nOptions:\n"
                    + opts + "\n\n" + FORMAT_RULES + "\nDECISION: <option number>")
            decs.append(Decision(-2 - g, tick, "You coordinate one group of a migrating flock flying to wintering "
                                 "grounds none of you can yet see.", body, 17, ("DECISION",), default=17))
        keep = _budget(self.engine, 0)
        self.engine.run(decs)
        recs = [-1.0 if d.out["decision"] == 17 else (d.out["decision"] - 1) * 22.5 for d in decs]
        lines = []
        for (g, members), h in zip(groups, recs):
            cx = sum(b.pos[0] for b in members) / len(members)
            cy = sum(b.pos[1] for b in members) / len(members)
            dd = math.hypot(cx, cy)
            where = ("at the starting point" if dd < 3 else
                     f"{dd:.0f} units toward the {compass16(bearing(cx, cy))} of the start")
            lines.append(f"- group {g + 1} ({len(members)} birds, {where}): its coordinator recommends "
                         + (f"flying {compass16(h)}" if h >= 0 else "holding position"))
        body = (f"Time {tick} of {self.cfg.ticks}. You lead the flock and set one heading for all of it. The flock "
                f"flies in {len(groups)} groups, each with its own coordinator, who has read its birds' reports:\n"
                + "\n".join(lines) + "\n\nOptions:\n" + opts + "\n\n" + FORMAT_RULES + "\nDECISION: <option number>")
        d = Decision(-1, tick, "You lead a migrating flock to wintering grounds none of you can yet see.", body, 17,
                     ("DECISION",), default=17)
        self.engine.run([d])
        self.engine.max_output_tokens = keep
        k = d.out["decision"]
        h = -1.0 if k == 17 else (k - 1) * 22.5
        self.top_heading = h
        self.h2_log.append((epoch, recs, h))
        for b in act:
            b.heading = h

    def run(self) -> dict:
        res = super().run()
        res["h2_log"] = [[e, recs, h] for e, recs, h in self.h2_log]
        return res


# ----------------------------------------------------------------------------- foraging
class ForageH2(ForageMission):
    """hierarchy2 for foraging (one colony)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.focus = {}                # colony -> destination the top coordinator pointed every group to
        self.h2_log = []               # (tick, group recommendations, focus)

    def coordinate(self, col, idle: list, tick: int, eng):
        if col.org.name != "hierarchy2":
            return super().coordinate(col, idle, tick, eng)
        n, G = len(col.agents), n_groups(len(col.agents))
        groups = []
        for g in range(G):
            members = [o for o in col.agents if group_of(o.aid, n) == g]
            ready = [a for a in idle if group_of(a.aid, n) == g]
            if ready:
                groups.append((g, members, ready))
        focus = self.focus.get(col.cid)
        decs, menus = [], []
        for g, members, ready in groups:
            reports = self.report_lines(col, members)
            known = sorted({pid for o in members for pid in o.memory if self.patches[pid].appears <= tick})
            rng = random.Random(stable_seed(self.seed, col.cid, tick, g, "coord-order"))
            secs = list(range(8))
            rng.shuffle(secs)
            menu = ([("explore", sec, f"Explore to the {COMPASS8[sec]}") for sec in secs]
                    + [("go", pid, f"Go to {self.where(col, self.patches[pid])}") for pid in known])
            top = ""
            if focus is not None:
                top = f"The top coordinator points every group to {self.where(col, self.patches[focus])}.\n"
                if focus not in known:
                    menu.append(("go", focus, f"Go to {self.where(col, self.patches[focus])} (the top coordinator's "
                                              "choice)"))
            menu.append(("rest", -1, "Rest at the nest for a short while"))
            body = (f"Tick {tick} of {self.cfg.ticks}. You coordinate group {g + 1} of {G}: {len(members)} of the "
                    f"colony's {n} foragers; the colony has collected {col.food:.1f} so far.\nReports from your "
                    "group:\n" + ("\n".join(reports) if reports else "none") + "\n" + top + "\n"
                    + f"Idle agents of your group: {', '.join(str(a.aid) for a in ready)}.\n"
                    + "Options for every idle agent (the same numbers for all agents):\n"
                    + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(menu))
                    + "\n\nAssign every idle agent of your group one option. Then recommend to the top coordinator the "
                      "destination your group's reports favour, by its option number (0 if there is none yet).\n"
                    + FORMAT_RULES.replace("each on its own line", "one per agent") + "\n"
                    + "\n".join(f"AGENT {a.aid}: <option number>" for a in ready)
                    + "\nRECOMMEND: <option number of a destination, or 0>")
            decs.append(Decision(-2 - g - 1000 * col.cid, tick, self.group_system(col), body, len(menu), (), default=1))
            menus.append(menu)
        keep = _budget(eng, max(len(r) for _, _, r in groups))
        eng.run(decs)
        eng.max_output_tokens = keep
        recs = []
        for (g, members, ready), menu, d in zip(groups, menus, decs):
            if eng.policy is not None:
                got = {a.aid: d.out[f"agent{a.aid}"] for a in ready if d.out.get(f"agent{a.aid}") is not None}
                r = d.out.get("recommend")
            else:
                got = parse_orders(d.raw, "AGENT", [a.aid for a in ready])
                r = _num("RECOMMEND", d.raw)
            miss = sum(1 for a in ready if not 1 <= got.get(a.aid, 0) <= len(menu))
            self.missing_orders[col.cid] += miss
            eng.order_failures += miss
            for a in ready:
                k = got.get(a.aid, len(menu))
                self.start_trip(col, a, menu[k - 1] if 1 <= k <= len(menu) else menu[-1], tick)
            r = int(r) if r is not None else 0
            recs.append((g, members, menu[r - 1][1] if 1 <= r <= len(menu) and menu[r - 1][0] == "go" else None))
        self._top(col, recs, tick, eng)

    def group_system(self, col) -> str:
        return (f"You coordinate one group of about {GROUP} foragers in a colony of up to {col.n_max} agents. Each trip, "
                "a forager goes where you send it; the amount it brings back depends on how rich the place is, and "
                "long trips take more time, so food per unit of time is what counts. You read your group's reports "
                "and assign each idle forager of your group one of its options; a top coordinator reads the groups' "
                "recommendations and points every group to a promising destination.")

    def _top(self, col, recs: list, tick: int, eng):
        cand = list(dict.fromkeys(pid for _, _, pid in recs if pid is not None))
        if not cand:
            self.h2_log.append((tick, [-1 for _ in recs], self.focus.get(col.cid, -1)))
            return
        lines = []
        for g, members, pid in recs:
            if pid is None:
                lines.append(f"- group {g + 1}: no recommendation")
                continue
            loads = [(o.memory[pid][1], o.memory[pid][0]) for o in members if pid in o.memory]
            lines.append(f"- group {g + 1} recommends {self.where(col, self.patches[pid])}"
                         + (f"; its latest load from there: {max(loads)[1]:.2f} at tick {max(loads)[0]}" if loads else ""))
        menu = [("go", pid, f"{self.where(col, self.patches[pid])}".capitalize()) for pid in cand]
        body = (f"Tick {tick} of {self.cfg.ticks}. You are the top coordinator of a colony of {len(col.agents)} "
                f"foragers in groups of about {GROUP}, each with its own coordinator; collected so far {col.food:.1f}. "
                "Recommendations of the group coordinators that assigned foragers now:\n" + "\n".join(lines)
                + "\n\nDestinations recommended:\n" + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(menu))
                + "\n\nChoose the destination every group should consider next time.\n" + FORMAT_RULES
                + "\nFOCUS: <option number>")
        d = Decision(-1 - 1000 * col.cid, tick, "You are the top coordinator of a foraging colony. Food per unit of "
                     "time is what counts.", body, len(menu), (), default=0)
        keep = _budget(eng, 0)
        eng.run([d])
        eng.max_output_tokens = keep
        f = d.out.get("focus") if eng.policy is not None else _num("FOCUS", d.raw)
        f = int(f or 0)
        if 1 <= f <= len(menu):
            self.focus[col.cid] = menu[f - 1][1]
        else:
            eng.order_failures += 1
        self.h2_log.append((tick, [-1 if p is None else p for _, _, p in recs], self.focus.get(col.cid, -1)))

    def run(self) -> dict:
        res = super().run()
        res["h2_log"] = [[t, r, f] for t, r, f in self.h2_log]
        return res


# ----------------------------------------------------------------------------- missions
def make(mission: str, org: Org, engine, seed: int, n_agents: int):
    """A mission of the scaling experiment with n_agents agents (a label of SCALING_MISSIONS)."""
    base, dense = SCALING_MISSIONS[mission]
    fam, cfg = spec(base)
    if fam in ("nest", "migrate"):
        cfg = dataclasses.replace(cfg, n_agents=n_agents)
    else:
        cfg = dataclasses.replace(cfg, n0=n_agents, n_max=n_agents)
    h2 = org.name == "hierarchy2"
    if fam == "nest":
        m = (NestH2 if h2 else NestMission)(cfg, org, engine, seed)
    elif fam == "migrate":
        m = (MigrateH2 if h2 else MigrateMission)(cfg, org, engine, seed)
    else:
        m = (ForageH2 if h2 else ForageMission)(cfg, org, engine, seed)
    if dense:
        for p in m.patches:
            if math.isfinite(p.volume):
                p.volume *= n_agents / 8.0
    return m
