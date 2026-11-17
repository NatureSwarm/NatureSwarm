"""Alarm calls in collective migration: a costly cooperative signal.

A bird that spots a hawk can give an alarm call. The call warns every bird within earshot, which can then evade the
hawk far more easily, but it draws the hawk's attention to the caller. The propensity to call is a heritable
temperament that natureenv/evolve_multilevel.py evolves under individual, group or random selection.

Built on natureenv/migrate.py without changing it. The hawks of MigrateMission stay off (predators=False) and hawk
territories spaced along the direct route replace them. Inside a territory, the capture probability per tick is
    kill_p x (company_factor if at least two birds are within 8 units) x state factor,
where the state factor is caller_factor for a bird that called within the last alert_ticks ticks, aware_factor for a
bird that spotted the hawk itself or heard a call within them, and 1 otherwise. At each decision, a bird within
hawk_radius + detect_margin of a territory centre spots its hawk with probability detect_p; only such a bird is asked
whether to call, and a call reaches every active bird within call_range.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .common import bearing, compass16, dist, stable_seed, unit
from .migrate import MigrateConfig, MigrateMission

ALARM_TRAITS = [
    "Your temperament: you never give alarm calls; when you spot a hawk you keep silent.",
    "Your temperament: you give an alarm call only rarely, when a hawk seems about to strike.",
    "Your temperament: you give an alarm call when you spot a hawk if the risk to yourself seems acceptable.",
    "Your temperament: you always give an alarm call when you spot a hawk, even though calling draws the hawk to you.",
]

ALARM_RULE = ("A bird that spots a hawk can give an alarm call. The call warns every bird within earshot, which can "
              "then evade the hawk far more easily, but it draws the hawk's attention to the caller.")
ALARM_ASK = "ALARM: <1 to give an alarm call, 0 to stay silent>\n"


@dataclass
class AlarmConfig(MigrateConfig):
    n_agents: int = 8
    predators: bool = False        # MigrateMission's own hawks stay off; the territories below replace them
    hawks: int = 3                 # hawk territories spaced evenly along the direct route
    hawk_radius: float = 12.0
    hawk_offset: float = 5.0       # largest lateral offset of a territory centre from the direct route
    detect_margin: float = 12.0    # a bird within radius + margin of a territory centre may spot its hawk
    detect_p: float = 0.25         # chance per decision that such a bird spots the hawk
    kill_p: float = 0.2            # capture probability per tick inside a territory, unaware bird alone
    company_factor: float = 0.5    # multiplier with at least two other birds within 8 units
    aware_factor: float = 0.2      # multiplier for a bird that spotted the hawk or heard a call
    caller_factor: float = 0.45    # multiplier for a bird that called (replaces the aware factor)
    call_range: float = 30.0
    alert_ticks: int = 8           # ticks for which spotting, hearing or giving a call changes a bird's risk
    tell_warned: bool = True       # warned birds read about the call at their next decision (False: protection only;
                                   # an exploratory probe of how the birds' reaction to calls matters)


class _AlarmEngine:
    """Wraps a DecisionEngine: adds the temperament and the alarm question to each bird's decision before the batch
    runs and applies the calls after it. Every other attribute is the wrapped engine's."""

    def __init__(self, mission, engine):
        self.__dict__["_mission"] = mission
        self.__dict__["_engine"] = engine

    def __getattr__(self, k):
        return getattr(self._engine, k)

    def __setattr__(self, k, v):
        setattr(self._engine, k, v)

    def run(self, decisions: list) -> list:
        self._mission.before(decisions)
        out = self._engine.run(decisions)
        self._mission.after(decisions)
        return out


class AlarmMission(MigrateMission):
    family = "migrate"

    def __init__(self, cfg: AlarmConfig, org, engine, seed: int, traits: list | None = None):
        super().__init__(cfg, org, engine, seed)
        rng = random.Random(stable_seed("alarm-hawks", cfg.name, seed))
        gx, gy = unit(self.goal_bearing)
        sx, sy = unit(self.goal_bearing + 90)
        self.hawks = []
        for k in range(cfg.hawks):
            along = cfg.goal_distance * (k + 1) / (cfg.hawks + 1)
            side = rng.uniform(-cfg.hawk_offset, cfg.hawk_offset)
            self.hawks.append(((gx * along + sx * side, gy * along + sy * side), cfg.hawk_radius))
        self.traits = list(traits) if traits else [""] * cfg.n_agents     # temperament text by bird id
        self.engine = _AlarmEngine(self, engine)
        self._epoch = self._tick = 0
        self._spotted: dict = {}       # bird -> territory centre it spotted at this decision
        self.heard: dict = {}          # bird -> [(distance, direction)] of the calls it heard at the last decision
        self.aware_until: dict = {}
        self.caller_until: dict = {}
        self.spots = [0] * cfg.n_agents
        self.calls = [0] * cfg.n_agents
        self.unparsed = 0              # alarm answers that could not be read (counted as silence)
        self.events: list = []         # (epoch, bird, called, birds warned)
        self.kills: list = []          # (tick, bird, state)

    def nearest_hawk(self, pos):
        best = None
        for c, r in self.hawks:
            d = dist(pos, c)
            if d <= r + self.cfg.detect_margin and (best is None or d < best[1]):
                best = (c, d)
        return best

    # ---------------------------------------------------------------- prompts
    def decide(self, epoch: int, tick: int):
        self._epoch, self._tick, self._spotted = epoch, tick, {}
        super().decide(epoch, tick)

    def danger(self, b) -> str:
        lines = []
        near = self.nearest_hawk(b.pos)
        if near is not None:
            u = random.Random(stable_seed(self.seed, b.aid, self._epoch, "spot")).random()
            if u < self.cfg.detect_p:
                c, d = near
                self._spotted[b.aid] = c
                lines.append("You spot a hawk hunting right above you." if d < 3 else
                             f"You spot a hawk hunting close by, to your {compass16(bearing(c[0] - b.pos[0], c[1] - b.pos[1]))}.")
        for d, where in (self.heard.get(b.aid, []) if self.cfg.tell_warned else []):
            lines.append(f"At the last decision, a bird {d:.0f} units to your {where} gave an alarm call: a hawk was hunting nearby.")
        return "".join(ln + "\n" for ln in lines)

    def before(self, decisions: list):
        for d in decisions:
            d.system = f"{d.system} {ALARM_RULE} {self.traits[d.agent]}".rstrip()
            if d.agent in self._spotted:
                d.fields = ("ALARM",) + tuple(d.fields)
                i = d.prompt.rfind("DECISION: <option number>")
                d.prompt = d.prompt[:i] + ALARM_ASK + d.prompt[i:]

    def after(self, decisions: list):
        until = self._tick + self.cfg.alert_ticks
        callers = []
        for d in decisions:
            if d.agent not in self._spotted:
                continue
            a = d.out.get("alarm")
            if a is None:
                self.unparsed += 1
            called = a is not None and a >= 0.5
            self.spots[d.agent] += 1
            self.aware_until[d.agent] = until
            if called:
                callers.append(d.agent)
                self.calls[d.agent] += 1
                self.caller_until[d.agent] = until
        heard = {}
        birds = {b.aid: b for b in self.birds}
        act = self.active()
        for aid in callers:
            c = birds[aid]
            warned = 0
            for o in act:
                if o.aid == aid:
                    continue
                dd = dist(o.pos, c.pos)
                if dd <= self.cfg.call_range:
                    self.aware_until[o.aid] = until
                    heard.setdefault(o.aid, []).append(
                        (dd, "side" if dd < 1 else compass16(bearing(c.pos[0] - o.pos[0], c.pos[1] - o.pos[1]))))
                    warned += 1
            self.events.append((self._epoch, aid, 1, warned))
        for aid in self._spotted:
            if aid not in callers:
                self.events.append((self._epoch, aid, 0, 0))
        self.heard = heard

    # ---------------------------------------------------------------- hawks
    def state(self, b, tick: int) -> str:
        if self.caller_until.get(b.aid, -1) > tick:
            return "caller"
        if self.aware_until.get(b.aid, -1) > tick:
            return "aware"
        return "unaware"

    def move(self, tick: int):
        super().move(tick)              # movement and arrival; MigrateMission's hawks are off
        cfg = self.cfg
        factor = {"caller": cfg.caller_factor, "aware": cfg.aware_factor, "unaware": 1.0}
        for b in self.active():
            for c, r in self.hawks:
                if dist(b.pos, c) <= r:
                    company = sum(1 for o in self.birds if o is not b and o.alive and dist(o.pos, b.pos) <= 8)
                    st = self.state(b, tick)
                    p = cfg.kill_p * (cfg.company_factor if company >= 2 else 1.0) * factor[st]
                    if random.Random(stable_seed(self.seed, b.aid, tick, "strike")).random() < p:
                        b.alive = False
                        self.kills.append((tick, b.aid, st))
                    break

    def run(self) -> dict:
        res = super().run()
        birds = sorted(self.birds, key=lambda b: b.aid)
        res.pop("trace", None)
        res["alarm"] = {"alive": [int(b.alive) for b in birds], "arrived": [int(b.arrived >= 0) for b in birds],
                        "informed": [int(b.informed) for b in birds], "spots": list(self.spots),
                        "calls": list(self.calls), "unparsed": self.unparsed, "events": self.events,
                        "kills": self.kills, "hawks": [[round(c[0], 1), round(c[1], 1), r] for c, r in self.hawks]}
        return res
