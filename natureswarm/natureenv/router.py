"""[In the paper: the earlier switching design of Supplementary Note 8 (router), in NatureEnv. Names: docs/name_mapping.md]

Behaviour router for NatureEnv: one collective that switches nature-inspired features on and off from signals its
members can observe (registrations/router_protocol.md).

Animal collectives change how they act with context: locusts switch from solitary to gregarious behaviour with
density, ant colonies switch to trail recruitment above a colony size, social insects tune their quorum to the
urgency of a decision, and fish shoals close ranks under predation. The router does the same with the designs of
this study. By default the collective is run by the coordinator ('central'), which is strong and cheap while its
preconditions hold. A rule switches to the roost (natureenv/roost.py: a decentralized information centre with
evidence-carrying reports, re-inspection, quorum, fading and cohesion) when signals say central pooling is fragile,
and it can add roost features to the coordinator itself. The rule reads only what the agents could observe during
the episode, never the mission's name or hidden state:

scale     orders the centre must write in one call (every scout, every idle forager; one heading in migration)
centre    the share of the last central call's orders that could not be read
misinfo   options whose reports contradict each other (two scouts' latest ratings of one cavity far apart, reports of
          an unusable cavity excluded); a central commitment is also checked against the reports that support it
change    a known route whose newest trip took much longer than the best trip on it (a drop in returns)
predation birds that sense a hawk or have been lost (shown in the log; it switches roost cohesion on and off)
uninformed the share of flying birds that are fairly sure of the direction

Every switch is logged per epoch (nest round, foraging tick, migration epoch) with the signals that caused it. The
router never changes the coordinator's or the roost's own prompts: while it stays in one mode, its episode makes the
same calls as that design (tests/test_router.py), so the same requests are served from the call cache.

Every version is a new name in VERSIONS and is never changed afterwards. Evolved genomes (scripts/nc_router_run.py
evolve) are RouterSpec instances under their own names.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

from . import roost as R
from .common import ORGS as STD_ORGS, Org
from .migrate import MigrateMission
from .nest import NestMission

OFF = 10 ** 9                   # a threshold that is never reached
_WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}


@dataclass(frozen=True)
class RouterSpec:
    """Thresholds and feature choices of one router version (OFF disables a rule)."""
    # --- when the roost replaces the coordinator (the switch is kept: hold = 0 never switches back)
    scale_orders: int = 64        # orders the centre must write in one call
    fail_share: float = 0.5       # share of the orders of the last `window` central calls that could not be read
    window: int = 4               # central calls over which that share is taken
    contra: int = OFF             # cavities with contradicting reports (misinformation risk)
    gap: float = 6.0              # two scouts' latest ratings of one cavity this far apart contradict each other
    contested: int = OFF          # nest: cavities the centre tried to commit to whose latest reports now contradict
                                  # them (more scouts rate them 4 or less than 7 or more, at least two) (misinformation)
    slow: float = 2.0             # a route's newest trip at least this many times its best trip (change)
    uninformed: float = -1.0      # migration: share of fairly sure birds below which the roost pools directions
    hold: float = 0.0             # share of the episode with quiet signals after which the coordinator returns
    # --- roost features added to the coordinator
    verify: int = 3               # nest: a central commitment stands only when at least this many scouts' latest
                                  # reports rate the cavity 7 or more and more rate it 7 or more than 4 or less
                                  # (0 = off); after a veto the coordinator is told the rule
    on_change: str = "roost"      # foraging: on a change signal switch to the roost, or keep the coordinator and
                                  # show it only the newest reports of each destination ("fade")
    central_keep: int = 4         # reports per destination the coordinator sees under "fade"
    # --- roost features in roost mode: "always", or only while their signal is on ("signal")
    quorum: str = "always"        # nest quorum commitment and the count of scouts present (signal: misinfo)
    fade: str = "always"          # foraging: keep only the newest reports of each destination (signal: change)
    cohesion: str = "always"      # migration: the flock's headings and centre (signal: predation)
    base: str = "roost-v3"        # the roost version used in roost mode


VERSIONS = {
    # version 1 (development round 1): the coordinator by default; the roost when the centre must write 64 or more
    # orders per call, when half of the orders of its last four calls could not be read, or when a known route's
    # newest trip took twice its best trip; in nest-site selection a central commitment needs three agreeing reports
    # and more agreeing than disagreeing ones (contradicting ratings alone are no signal: they were frequent on the
    # standard missions with Gemini 3.1 Flash-Lite)
    "router-v1": RouterSpec(scale_orders=64, fail_share=0.5, window=4, contra=OFF, slow=2.0, verify=3),
    # version 2 (round 2): as version 1, and the roost replaces the coordinator once a cavity the centre tried to
    # commit to is contradicted by the scouts' own latest reports (more rate it 4 or less than 7 or more, at least two)
    "router-v2": RouterSpec(scale_orders=64, fail_share=0.5, window=4, contra=OFF, slow=2.0, verify=3, contested=1),
    # the evolved router: the fittest genome of the evolutionary search (results/router_evo/evolution.json,
    # genome evo-34efe9729a), which starts from router-v2; it differs only in switching to the roost once two
    # cavities have contradicting reports (two scouts' latest ratings 6 or more points apart)
    "router-evo": RouterSpec(scale_orders=64, fail_share=0.5, window=4, contra=2, gap=6.0, slow=2.0, verify=3,
                             contested=1),
}

NO_SWITCH = RouterSpec(scale_orders=OFF, fail_share=OFF, contra=OFF, slow=OFF, verify=0)   # the coordinator only
ALWAYS_ROOST = RouterSpec(scale_orders=0)                                                  # the roost only


def get_spec(name_or_spec) -> RouterSpec:
    if isinstance(name_or_spec, RouterSpec):
        return name_or_spec
    return VERSIONS[name_or_spec]


# ----------------------------------------------------------------------------- the rule
@dataclass
class RouterState:
    mode: str = "central"
    since: int = 0                # epoch of the last change of mode
    last_fire: int = -1           # last epoch at which a switching signal was on
    fired: dict = field(default_factory=dict)      # reason -> first epoch it was on
    log: list = field(default_factory=list)        # [epoch, mode, features, reasons, signals] at every epoch
    switches: list = field(default_factory=list)   # [epoch, from, to, reasons]


def reasons_for(spec: RouterSpec, sig: dict) -> list:
    """The switching signals that are on (observable values only; see the module docstring)."""
    out = []
    if sig.get("orders", 0) >= spec.scale_orders:
        out.append("scale")
    if sig.get("unread") is not None and sig["unread"] >= spec.fail_share:
        out.append("centre")
    if sig.get("contra", 0) >= spec.contra or sig.get("contested", 0) >= spec.contested:
        out.append("misinfo")
    if sig.get("slow", 0.0) >= spec.slow and spec.on_change == "roost":
        out.append("change")
    if sig.get("informed") is not None and sig["informed"] < spec.uninformed:
        out.append("uninformed")
    return out


def step_rule(spec: RouterSpec, st: RouterState, epoch: int, sig: dict, horizon: int) -> list:
    """Advance the router by one epoch: the mode and the reasons on. The roost replaces the coordinator as soon as a
    switching signal is on; it hands back only when hold > 0 and no signal has been on for hold x horizon epochs."""
    rs = reasons_for(spec, sig)
    for r in rs:
        st.fired.setdefault(r, epoch)
    new = st.mode
    if rs:
        st.last_fire = epoch
        new = "roost"
    elif st.mode == "roost" and spec.hold > 0 and epoch - st.last_fire >= max(1, math.ceil(spec.hold * horizon)):
        new = "central"
    if new != st.mode:
        st.switches.append([epoch, st.mode, new, rs])
        st.mode, st.since = new, epoch
    return rs


def roost_spec_for(spec: RouterSpec, st: RouterState, sig: dict) -> R.RoostSpec:
    """The roost spec used in roost mode: the base version with the features whose signal is off removed."""
    base = R.VERSIONS[spec.base]
    rep = {}
    if spec.quorum == "signal" and "misinfo" not in st.fired:
        rep["quorum"] = False
    if spec.fade == "signal" and not (sig.get("slow", 0.0) >= min(spec.slow, OFF)):
        rep["keep"] = 0
    if spec.cohesion == "signal" and not sig.get("predation"):
        rep["cohesion"] = False
    return dataclasses.replace(base, **rep) if rep else base


def roost_org_for(spec: R.RoostSpec, name: str):
    """The Org of a roost spec (as roost.roost_org; the name is the base version's)."""
    if spec.quorum and spec.quorum_rating != 5.0:
        return Org(name, "roost", commit=True, quorum=False)
    return Org(name, "roost", commit=spec.quorum)


def features(mode: str, rspec: R.RoostSpec, extra: list) -> list:
    """Names of the features on: the information centre and its components, or the coordinator and what was added."""
    if mode == "central":
        return ["coordinator"] + extra
    out = ["roost"]
    if rspec.quorum:
        out.append("quorum")
    if rspec.recheck:
        out.append("inspection")
    if rspec.keep:
        out.append("fading")
    if rspec.cohesion:
        out.append("cohesion")
    return out


class RouterMixin:
    """Mode bookkeeping shared by the three families."""

    def router_init(self, rspec: RouterSpec, central_org, horizon: int):
        self.rspec = rspec
        self.central_org = central_org
        self.rstate = RouterState()
        self.horizon = horizon
        self.mode = "central"
        self.extra = []                 # roost features added to the coordinator at this epoch
        self.vetoes = []                # nest: central commitments not carried out [round, cavity, agree, against]
        self.commits = []               # nest: every central commitment [round, cavity, agree, against, stands]
        self.unread_hist = []           # share of each central call's orders that could not be read
        self.base_name = rspec.base

    @property
    def unread_last(self):
        """Share of the orders of the last `window` central calls that could not be read (None before any call)."""
        w = self.unread_hist[-self.rspec.window:]
        return sum(w) / len(w) if w else None

    def route(self, epoch: int, sig: dict):
        rs = step_rule(self.rspec, self.rstate, epoch, sig, self.horizon)
        self.mode = self.rstate.mode
        rsp = roost_spec_for(self.rspec, self.rstate, sig)
        self.apply_mode(rsp)
        self.rstate.log.append([epoch, self.mode, features(self.mode, rsp, list(self.extra)), rs,
                                {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sig.items()}])

    def router_result(self) -> dict:
        st = self.rstate
        modes = [r[1] for r in st.log]
        return {"spec": dataclasses.asdict(self.rspec), "log": st.log, "switches": st.switches,
                "fired": st.fired, "central_share": (modes.count("central") / len(modes)) if modes else None,
                "vetoes": self.vetoes, "commits": self.commits}


# ----------------------------------------------------------------------------- nest-site selection
class RouterNest(RouterMixin, R.RoostNest):
    def __init__(self, cfg, engine, seed, rspec: RouterSpec, central_org):
        R.RoostNest.__init__(self, cfg, central_org, engine, seed, R.VERSIONS[rspec.base])
        self.router_init(rspec, central_org, cfg.rounds)

    def apply_mode(self, rsp):
        if self.mode == "central":
            self.org = self.central_org
        else:
            self.spec = rsp
            self.org = roost_org_for(rsp, self.base_name)
            self.messages = []          # the roost posts no free-text messages

    # the prompts of the active mode
    def system(self) -> str:
        return R.RoostNest.system(self) if self.mode == "roost" else NestMission.system(self)

    def _channel(self, s, rnd):
        return R.RoostNest._channel(self, s, rnd) if self.mode == "roost" else NestMission._channel(self, s, rnd)

    def _channel_text(self, s, rnd):
        return (R.RoostNest._channel_text(self, s, rnd) if self.mode == "roost"
                else NestMission._channel_text(self, s, rnd))

    # signals
    def latest(self) -> dict:
        """cavity -> [(scout, rating, unusable)] of every scout's latest report (unreliable scouts included)."""
        out = {}
        for x in self.scouts:
            for sid, (rt, r) in x.memory.items():
                unusable = "no longer usable" in self.evid.get((x.aid, sid), "")
                out.setdefault(sid, []).append((x.aid, rt, unusable))
        return out

    def signals(self, rnd: int) -> dict:
        lat = self.latest()
        contra, gaps = 0, []
        for v in lat.values():
            rts = [rt for _, rt, u in v if not u]
            if len(rts) >= 2:
                gaps.append(max(rts) - min(rts))
                contra += int(gaps[-1] >= self.rspec.gap)
        contested = 0
        for sid in sorted({c[1] for c in self.commits}):
            agree, against = self.support(sid)
            contested += int(against > agree and against >= 2)
        return {"orders": len(self.scouts), "unread": self.unread_last, "contra": contra, "contested": contested,
                "gap_max": max(gaps) if gaps else 0.0,
                "unusable": sum(1 for v in lat.values() if any(u for _, _, u in v))}

    def support(self, sid: int) -> tuple:
        v = self.latest().get(sid, [])
        return sum(1 for _, rt, u in v if rt >= 7 and not u), sum(1 for _, rt, u in v if rt <= 4 or u)

    def exposure_text(self) -> str:
        base = NestMission.exposure_text(self)
        if getattr(self, "_in_coord", False) and self.vetoes:
            k = _WORDS.get(self.rspec.verify, str(self.rspec.verify))
            base += (f" The colony moves into a cavity only when at least {k} scouts' latest inspections rate it 7 or "
                     "more and more of them rate it 7 or more than 4 or less; the commitment of round "
                     f"{self.vetoes[-1][0]} did not meet this, so the colony did not move.")
        return base

    def _coordinate(self, rnd, scouts):
        before, miss0 = self.decision, self.missing_orders
        self._in_coord = True
        try:
            moves = NestMission._coordinate(self, rnd, scouts)
        finally:
            self._in_coord = False
        self.unread_hist.append((self.missing_orders - miss0) / max(1, len(scouts)))
        if before is None and self.decision is not None:
            sid = self.decision[0]
            agree, against = self.support(sid)
            stands = not self.rspec.verify or (agree >= self.rspec.verify and agree > against)
            self.commits.append([rnd + 1, sid, agree, against, stands])
            if not stands:
                # quorum principle: the colony moves only when enough scouts' own inspections agree
                self.decision = None
                self.vetoes.append([rnd + 1, sid, agree, against])
        return moves

    def step(self, rnd):
        self.route(rnd, self.signals(rnd))
        if self.mode == "roost":
            R.RoostNest.step(self, rnd)
        else:
            self._visits = None
            NestMission.step(self, rnd)

    def run(self):
        res = R.RoostNest.run(self)
        res["router"] = self.router_result()
        return res


# ----------------------------------------------------------------------------- foraging and competition
class RouterForage(RouterMixin, R.RoostForage):
    def __init__(self, cfg, engine, seed, rspec: RouterSpec, central_org, opp_engine=None):
        R.RoostForage.__init__(self, cfg, central_org, engine, seed, opp_engine=opp_engine, spec=R.VERSIONS[rspec.base])
        self.router_init(rspec, central_org, cfg.ticks)
        self.fade_on = False

    def apply_mode(self, rsp):
        col = self.colonies[0]
        if self.mode == "central":
            col.org = self.central_org
        else:
            self.spec = rsp
            col.org = roost_org_for(rsp, self.base_name)

    def signals(self, tick: int) -> dict:
        col = self.colonies[0]
        slow = 0.0
        for p in self.patches:
            if not p.route:
                continue
            walked = [(o.memory[p.pid][1], o.memory[p.pid][2]) for o in col.agents
                      if p.pid in o.memory and o.memory[p.pid][2] is not None]
            if len(walked) >= 2:
                newest = max(walked)[1]
                best = min(d for _, d in walked)
                slow = max(slow, newest / max(1, best))
        idle = sum(1 for a in col.agents if a.busy_until <= tick)
        return {"orders": idle, "unread": self.unread_last, "slow": slow}

    def decide(self, tick):
        col = self.colonies[0]
        self.come_home(col, tick)          # reports of the foragers back now (idempotent: decide repeats it)
        sig = self.signals(tick)
        if self.rspec.on_change == "fade" and sig["slow"] >= self.rspec.slow:
            self.fade_on = True             # the coordinator sees only the newest reports of each destination
        self.extra = ["fading"] if self.fade_on else []
        self.route(tick, sig)
        R.RoostForage.decide(self, tick)

    def coordinate(self, col, idle, tick, eng):
        miss0 = self.missing_orders[col.cid]
        R.RoostForage.coordinate(self, col, idle, tick, eng)
        if col.cid == 0:
            self.unread_hist.append((self.missing_orders[col.cid] - miss0) / max(1, len(idle)))

    def report_lines(self, col, heard):
        if not (col.cid == 0 and self.fade_on and col.org.kind == "hierarchy"):
            return R.RoostForage.report_lines(self, col, heard)
        # fading at the centre: the newest central_keep trips of each destination (ties: by forager number)
        k, keep = self.rspec.central_keep, {}
        for a in heard:
            for pid, (y, t, note) in a.memory.items():
                keep.setdefault(pid, []).append((t, a.aid, y, note))
        rows = []
        for pid, v in keep.items():
            for t, aid, y, note in sorted(v, key=lambda x: (-x[0], x[1]))[:k]:
                p = self.patches[pid]
                if p.route:
                    txt = (f"agent {aid} at tick {t}: found {self.where(col, p)} while searching, not yet walked"
                           if note is None else f"agent {aid} at tick {t}: {self.where(col, p)}, round trip took {note} ticks")
                else:
                    txt = f"agent {aid} at tick {t}: {self.where(col, p)} -> {y:.2f}" + (f" ({note})" if note else "")
                rows.append((t, txt))
        return [r for _, r in sorted(rows, key=lambda x: x[0])[-30:]]

    def run(self):
        res = R.RoostForage.run(self)
        res["router"] = self.router_result()
        return res


# ----------------------------------------------------------------------------- migration
class RouterMigrate(RouterMixin, R.RoostMigrate):
    def __init__(self, cfg, engine, seed, rspec: RouterSpec, central_org):
        R.RoostMigrate.__init__(self, cfg, central_org, engine, seed, R.VERSIONS[rspec.base])
        self.router_init(rspec, central_org, math.ceil(cfg.ticks / cfg.epoch))

    def apply_mode(self, rsp):
        if self.mode == "central":
            self.org = self.central_org
        else:
            self.spec = rsp
            self.org = roost_org_for(rsp, self.base_name)

    def system(self) -> str:
        return R.RoostMigrate.system(self) if self.mode == "roost" else MigrateMission.system(self)

    def channel_text(self, b, epoch):
        return R.RoostMigrate.channel_text(self, b, epoch) if self.mode == "roost" else MigrateMission.channel_text(self, b, epoch)

    def signals(self, epoch: int) -> dict:
        act = self.active()
        hawk = sum(1 for b in act if self.danger(b))
        lost = sum(1 for b in self.birds if not b.alive)
        inf = (sum(1 for b in act if b.informed) / len(act)) if act else None
        return {"orders": 1, "unread": self.unread_last, "predation": hawk + lost, "informed": inf}

    def decide(self, epoch, tick):
        if not self.active():
            return
        self.route(epoch, self.signals(epoch))
        R.RoostMigrate.decide(self, epoch, tick)

    def lead(self, act, epoch, tick):
        pf0 = self.engine.parse_failures
        R.RoostMigrate.lead(self, act, epoch, tick)
        self.unread_hist.append(float(self.engine.parse_failures > pf0))

    def run(self):
        res = R.RoostMigrate.run(self)
        res["router"] = self.router_result()
        return res


# ----------------------------------------------------------------------------- construction
def central_org_for(n_max: int):
    """The coordinator: the standard one, or the one whose reply budget grows with the colony above 16 agents (as in
    the scaling experiment; up to 16 agents the two are identical in every prompt and budget but forage-growth's)."""
    return STD_ORGS["hierarchy-wide"] if n_max > 16 else STD_ORGS["hierarchy"]


def make(mission: str, spec, engine, seed: int, opp_engine=None, n_agents: int = 0):
    """A standard, targeted or scaling mission run by a router (a VERSIONS name or a RouterSpec)."""
    from .missions import MISSIONS, TARGETED, spec as mission_spec
    rs = get_spec(spec)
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
        m = RouterNest(cfg, engine, seed, rs, central_org_for(cfg.n_agents))
    elif fam == "migrate":
        m = RouterMigrate(cfg, engine, seed, rs, central_org_for(cfg.n_agents))
    else:
        m = RouterForage(cfg, engine, seed, rs, central_org_for(cfg.n_max), opp_engine=opp_engine)
    if dense:
        for p in m.patches:
            if math.isfinite(p.volume):
                p.volume *= n_agents / 8.0
    return m
