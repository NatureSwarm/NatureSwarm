"""Collective migration with noisy private information and predators.

Agents start together and must reach wintering grounds they cannot see. Each agent has a private, biased
sense of the direction (a few are well informed, most are not), which pooling can correct: the many-wrongs
principle (Simons 2004) and leadership by an informed minority (Couzin et al. 2005). Predator zones near the
route take agents that are isolated, so cohesion matters as well as direction. Agents choose a heading every
few ticks; what they know of the others comes only through their organization's channel.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .common import (COMPASS16, FORMAT_RULES, Decision, DecisionEngine, Org, angle_diff, bearing, org_guide, compass16,
                     dist, parse_orders, stable_seed, unit)


@dataclass
class MigrateConfig:
    name: str
    n_agents: int = 10
    ticks: int = 48
    epoch: int = 4
    speed: float = 3.0
    goal_distance: float = 90.0
    goal_radius: float = 15.0
    informed: float = 0.3
    sigma_informed: float = 12.0
    sigma_uninformed: float = 55.0
    predators: bool = False
    see_range: float = 35.0
    # targeted missions (the defaults leave the standard missions unchanged)
    world_key: str = ""          # name the goal and the birds' biases are drawn from ("" = this mission's name)
    hawk_zones: tuple = ()       # (bearing offset from the goal, fraction of the route, radius) of each hawk zone;
                                 # () = the two standard zones
    kill_prob: float = 0.2       # chance per tick that a hawk takes a bird in its zone with fewer than two others near


@dataclass
class Bird:
    aid: int
    pos: tuple
    bias: float
    informed: bool
    heading: float = -1.0       # degrees; -1 = holding position
    alive: bool = True
    arrived: int = -1
    signal_repeats: dict = field(default_factory=dict)
    last_cue: float = -1.0
    confidence: float = -1.0    # conditional flock: the confidence the bird reported with its last heading


class MigrateMission:
    family = "migrate"

    def __init__(self, cfg: MigrateConfig, org: Org, engine: DecisionEngine, seed: int):
        self.cfg, self.org, self.engine, self.seed = cfg, org, engine, seed
        rng = random.Random(stable_seed("migrate", cfg.world_key or cfg.name, seed))
        self.goal_bearing = rng.uniform(0, 360)
        gx, gy = unit(self.goal_bearing)
        self.goal = (gx * cfg.goal_distance, gy * cfg.goal_distance)
        n_inf = max(1, round(cfg.informed * cfg.n_agents)) if cfg.informed > 0 else 0
        self.birds = []
        for i in range(cfg.n_agents):
            r, a = rng.uniform(0, 4), rng.uniform(0, 360)
            ux, uy = unit(a)
            inf = i < n_inf
            sig = cfg.sigma_informed if inf else cfg.sigma_uninformed
            self.birds.append(Bird(i, (ux * r, uy * r), rng.gauss(0, sig), inf))
        rng.shuffle(self.birds)
        for i, b in enumerate(self.birds):
            b.aid = i
        self.predators = []
        if cfg.predators:
            for off, frac, rad in (cfg.hawk_zones or ((-22, 0.5, 16.0), (24, 0.5, 16.0))):
                px, py = unit(self.goal_bearing + off)
                self.predators.append(((px * cfg.goal_distance * frac, py * cfg.goal_distance * frac), rad))
        self.adverts: list = []      # (heading, strength, aid)
        self.marks: list = []        # (pos, heading, strength)
        self.messages: list = []     # (aid, text)
        self.leader_heading = None
        self.trace = []
        self.choices = []
        self._heard = {}             # bee-stop: bird -> {compass point: strength} of the calls it heard this epoch
        self.stops = []              # bee-stop: (epoch, compass point, aid) of every stop signal
        self.missing_orders = 0      # hierarchy-perbird: leader orders that could not be read
        self._shown = {}             # bird -> [(heading, weight)] it was shown at the current epoch            # (epoch, bird, true bearing, own cue, social heading or None, chosen heading, informed)

    def active(self) -> list:
        return [b for b in self.birds if b.alive and b.arrived < 0]

    def system(self) -> str:
        return (f"You are one of {self.cfg.n_agents} migrating birds flying to wintering grounds you cannot yet see. "
                "Your own sense of direction is imperfect, and some members of the group know the way better than "
                "others. Hawks hunt along the route and take birds that fly alone, so keep company when you can. "
                + org_guide(self.org))

    # ---------------------------------------------------------------- observations
    def cue(self, b: Bird, epoch: int) -> str:
        rng = random.Random(stable_seed(self.seed, b.aid, epoch, "cue"))
        d = dist(b.pos, self.goal)
        if d <= self.cfg.see_range:
            b.last_cue = None          # no private estimate once the goal is in sight
            return f"You can now see the wintering grounds to the {compass16(bearing(self.goal[0] - b.pos[0], self.goal[1] - b.pos[1]))}, about {d:.0f} units away."
        true = bearing(self.goal[0] - b.pos[0], self.goal[1] - b.pos[1])
        est = true + b.bias + rng.gauss(0, 8)
        b.last_cue = est % 360
        sure = "fairly sure" if b.informed else "unsure"
        return f"Your sense of direction says the wintering grounds lie toward the {compass16(est)}; you are {sure} of it."

    def bee_text(self, b: Bird, epoch: int) -> tuple:
        """Calls this bird hears: four draws from last epoch's calls of others, by strength. Returns the text and
        the (heading, strength) pairs shown."""
        if not self.adverts:
            return "", []
        rng = random.Random(stable_seed(self.seed, b.aid, epoch, "adv"))
        pool = [a for a in self.adverts if a[2] != b.aid]
        if not pool:
            return "", []
        seen = {}
        for _ in range(min(4, len(pool))):
            h, s, _ = rng.choices(pool, weights=[max(0.1, a[1]) for a in pool])[0]
            key = compass16(h)
            seen[key] = max(seen.get(key, 0), s)
        if self.org.stop > 0:
            self._heard[b.aid] = dict(seen)
        return ("Calls you hear from other birds:\n" + "\n".join(
            f"- a bird urges flying {h} (strength {s:.0f} of 10)" for h, s in sorted(seen.items(), key=lambda kv: -kv[1])) + "\n",
            [(COMPASS16.index(h) * 22.5, s) for h, s in seen.items()])

    def ant_text(self, b: Bird) -> tuple:
        near = [(h, s) for p, h, s in self.marks if dist(p, b.pos) <= 20 and s >= 0.1]
        if not near:
            return "You see no marks nearby.\n", None
        agg = {}
        for h, s in near:
            agg[compass16(h)] = agg.get(compass16(h), 0) + s
        top = sorted(agg.items(), key=lambda kv: -kv[1])[:3]
        return ("Marks left nearby by birds that passed here point:\n" + "\n".join(f"- {h} (strength {s:.1f})" for h, s in top) + "\n",
                [(COMPASS16.index(h) * 22.5, s) for h, s in top])

    def channel_text(self, b: Bird, epoch: int) -> str:
        kind = self.org.kind
        if kind == "beeant":
            bee, calls = self.bee_text(b, epoch)
            ant, marks = self.ant_text(b)
            shown = [(h, s / 10.0) for h, s in calls] + (marks or [])
            if shown:
                self._shown[b.aid] = shown
            first = random.Random(stable_seed(self.seed, b.aid, epoch, "channels")).random() < 0.5
            return bee + ant if first else ant + bee
        if kind == "flock":
            others = [o for o in self.birds if o is not b and o.alive and o.arrived < 0]
            others.sort(key=lambda o: dist(o.pos, b.pos))
            k = min(self.org.neighbours, len(others))
            lines = []
            self._shown[b.aid] = [(o.heading, 1.0) for o in others[:k] if o.heading >= 0]
            for o in others[:k]:
                dd = dist(o.pos, b.pos)
                where = "beside you" if dd < 1 else f"{dd:.0f} units to your {compass16(bearing(o.pos[0] - b.pos[0], o.pos[1] - b.pos[1]))}"
                if self.org.shows_reports:
                    lines.append(f"- a bird {where}, " + (f"flying {compass16(o.heading)}, and it reports confidence "
                                                          f"{o.confidence:.0f} of 10 in that heading" if o.heading >= 0
                                                          else "holding position"))
                    continue
                lines.append(f"- a bird {where}, " + (f"flying {compass16(o.heading)}" if o.heading >= 0 else "holding position"))
            return ("The birds nearest to you:\n" + "\n".join(lines) + "\n") if lines else "No other bird is near you.\n"
        if kind == "bee" and self.adverts:
            text, shown = self.bee_text(b, epoch)
            if shown:
                self._shown[b.aid] = shown
            return text
        if kind == "ant":
            text, shown = self.ant_text(b)
            if shown is not None:
                self._shown[b.aid] = shown
            return text
        if kind == "board":
            # the leader's information: every other bird's position, own sense of direction and danger
            others = [o for o in self.birds if o is not b and o.alive and o.arrived < 0]
            lines = [self.report(o, epoch) for o in others]
            self._shown[b.aid] = [(o.last_cue, 1.0) for o in others if o.last_cue is not None]
            return ("Reports from the other birds on the shared board (position and own sense of direction):\n"
                    + "\n".join(lines) + "\n") if lines else "No other bird is still flying.\n"
        if kind == "broadcast" and self.messages:
            self._shown[b.aid] = [(o.heading, 1.0) for o in self.birds if o is not b and o.heading >= 0 and o.alive and o.arrived < 0]
            return "Messages from the group:\n" + "\n".join(f"- bird {aid}: {t}" for aid, t in self.messages if aid != b.aid)[-1800:] + "\n"
        return ""

    def where(self, b: Bird) -> str:
        d = dist(b.pos, (0, 0))
        return ("You are at the starting point." if d < 3 else
                f"You have flown {d:.0f} units toward the {compass16(bearing(b.pos[0], b.pos[1]))} of the start.")

    def danger(self, b: Bird) -> str:
        for c, r in self.predators:
            if dist(b.pos, c) <= r + 6:
                return "A hawk circles close by.\n"
        return ""

    # ---------------------------------------------------------------- decisions
    def decide(self, epoch: int, tick: int):
        act = self.active()
        if not act:
            return
        if self.org.kind == "hierarchy":
            self.lead(act, epoch, tick)
            return
        self._shown = {}
        self._heard = {}
        decs = []
        for b in act:
            where, cue, danger = self.where(b), self.cue(b, epoch), self.danger(b)
            chan = self.channel_text(b, epoch)
            fields, ask = ["DECISION"], ""
            if self.org.kind in ("bee", "ant") and self.org.graded:
                fields.insert(0, "SIGNAL")
                ask = ("SIGNAL: <0-10, how strongly you call the others to your heading>\n" if self.org.kind == "bee"
                       else "SIGNAL: <0-10, how strongly you mark your heading here>\n")
            elif self.org.kind == "beeant" and self.org.graded:
                fields = ["SIGNAL", "MARK", "DECISION"]
                ask = ("SIGNAL: <0-10, how strongly you call the others to your heading>\n"
                       "MARK: <0-10, how strongly you mark your heading here>\n")
            if self.org.stop > 0 and self._heard.get(b.aid):
                # a bird cannot visit a heading: it judges a called heading against its own sense of direction
                fields.insert(len(fields) - 1, "STOP")
                ask += ("STOP: <the option number of one heading called above that you judge wrong, to signal its "
                        "callers to stop; 0 for none>\n")
            if self.org.kind == "flock" and self.org.shows_reports:
                fields.insert(0, "CONFIDENCE")
                ask += "CONFIDENCE: <0-10, how sure you are that your chosen heading leads to the wintering grounds>\n"
            want = self.org.kind == "broadcast"
            if want:
                ask += "MESSAGE: <one short sentence for the group>\n"
            body = (f"Time {tick} of {self.cfg.ticks}. {where}\n{cue}\n{danger}"
                    f"{chan}Choose your heading for the next stretch.\nOptions:\n"
                    + "\n".join(f"{i + 1}. Fly {h}" for i, h in enumerate(COMPASS16)) + "\n17. Hold position\n\n"
                    + f"{FORMAT_RULES}\n{ask}DECISION: <option number>")
            decs.append(Decision(b.aid, tick, self.system(), body, 17, tuple(fields), want_message=want, default=17))
        social = {b.aid: self.social_heading(b) for b in act}
        self.engine.run(decs)
        new_adv, msgs, stops = [], [], []
        for b, d in zip(act, decs):
            k = d.out["decision"]
            true = bearing(self.goal[0] - b.pos[0], self.goal[1] - b.pos[1])
            self.choices.append((epoch, b.aid, round(true, 1), None if b.last_cue is None else round(b.last_cue, 1), social[b.aid],
                                 None if k == 17 else (k - 1) * 22.5, int(b.informed)))
            b.heading = -1.0 if k == 17 else (k - 1) * 22.5
            if "CONFIDENCE" in d.fields:
                c = d.out.get("confidence")
                b.confidence = 5.0 if c is None else c
            if "STOP" in d.fields:
                st = d.out.get("stop")
                key = COMPASS16[int(st) - 1] if st is not None and 1 <= st <= 16 and st == int(st) else None
                if key in self._heard.get(b.aid, {}):            # only a heading this bird heard called counts
                    stops.append((key, b.aid))
            s = d.out.get("signal")
            if b.heading >= 0 and self.org.bee_channel:
                s = 5.0 if (s is None or not self.org.graded) else s
                key = compass16(b.heading)
                rep = b.signal_repeats.get(key, 0)
                s *= (1 - self.org.attrition) ** rep
                b.signal_repeats[key] = rep + 1
                if s >= 1:
                    new_adv.append((b.heading, s, b.aid))
            if b.heading >= 0 and self.org.ant_channel:
                s = d.out.get("signal" if self.org.kind == "ant" else "mark")
                s = 5.0 if (s is None or not self.org.graded) else s
                self.marks.append((b.pos, b.heading, s / 10.0))
            if want := (self.org.kind == "broadcast"):
                msgs.append((b.aid, (d.out.get("message") or "")[:160] + (f" (flying {compass16(b.heading)})" if b.heading >= 0 else "")))
        if self.org.stop > 0:
            # every stop signal against a heading weakens each other bird's new call for it by the stop fraction
            weakened = []
            for h, st, aid in new_adv:
                n = sum(1 for key, a in stops if key == compass16(h) and a != aid)
                st *= (1 - self.org.stop) ** n
                if st >= 1:
                    weakened.append((h, st, aid))
            new_adv = weakened
            self.stops += [(epoch, key, aid) for key, aid in stops]
        if self.org.bee_channel:
            self.adverts = new_adv
        if self.org.kind == "broadcast":
            self.messages = msgs

    def social_heading(self, b: Bird):
        """Weighted circular mean of the headings this bird was shown in its prompt (None if it was shown none)."""
        import math as _m
        hs = self._shown.get(b.aid) or []
        if not hs:
            return None
        x = sum(w * _m.sin(_m.radians(h)) for h, w in hs); y = sum(w * _m.cos(_m.radians(h)) for h, w in hs)
        if abs(x) < 1e-9 and abs(y) < 1e-9:
            return None
        return round((_m.degrees(_m.atan2(x, y)) + 360) % 360, 1)

    def report(self, b: Bird, epoch: int) -> str:
        """What the leader hears from one bird (the board design shows the same lines to every bird)."""
        return f"- bird {b.aid}: {self.where(b)} {self.cue(b, epoch)} {self.danger(b).strip()}"

    def lead(self, act: list, epoch: int, tick: int):
        lines = []
        heard = act
        if self.org.bandwidth and self.org.bandwidth < len(act):
            # hierarchy-limited: the leader hears a fresh random sample of the birds still flying
            rng = random.Random(stable_seed(self.seed, epoch, "lead-heard"))
            heard = sorted(rng.sample(act, self.org.bandwidth), key=lambda b: b.aid)
        for b in heard:
            lines.append(self.report(b, epoch))
        if self.org.perbird:
            return self.lead_each(act, lines, tick)
        who = ("Every bird reports its position and its own sense of where the wintering grounds lie:" if heard is act else
               f"You can hear only {len(heard)} birds this time, picked at random; each reports its position and its "
               "own sense of where the wintering grounds lie:")
        body = (f"Time {tick} of {self.cfg.ticks}. You lead the flock and set one heading for all of it. {who}\n" + "\n".join(lines)
                + "\n\nOptions:\n" + "\n".join(f"{i + 1}. Fly {h}" for i, h in enumerate(COMPASS16))
                + "\n17. Hold position\n\n" + FORMAT_RULES + "\nDECISION: <option number>")
        d = Decision(-1, tick, "You lead a migrating flock to wintering grounds none of you can yet see.", body, 17,
                     ("DECISION",), default=17)
        keep = self.engine.max_output_tokens
        self.engine.max_output_tokens = max(keep, 600)
        self.engine.run([d])
        self.engine.max_output_tokens = keep
        k = d.out["decision"]
        h = -1.0 if k == 17 else (k - 1) * 22.5
        for b in act:
            b.heading = h

    def lead_each(self, act: list, lines: list, tick: int):
        """hierarchy-perbird: the leader gives every bird its own heading; the birds then move under the same rules
        as in every other design, so a bird the leader sends away from the others can be isolated and caught."""
        body = (f"Time {tick} of {self.cfg.ticks}. You lead the flock and give each bird its own heading. Hawks hunt "
                "along the route and take birds that fly alone, so keep the birds in company when you can. Every bird "
                "reports its position and its own sense of where the wintering grounds lie:\n" + "\n".join(lines)
                + "\n\nOptions:\n" + "\n".join(f"{i + 1}. Fly {h}" for i, h in enumerate(COMPASS16))
                + "\n17. Hold position\n\nAssign every bird one option number (the same numbers for all birds).\n"
                + FORMAT_RULES.replace("each on its own line", "one per bird") + "\n"
                + "\n".join(f"BIRD {b.aid}: <option number>" for b in act))
        d = Decision(-1, tick, "You lead a migrating flock to wintering grounds none of you can yet see.", body, 17,
                     (), default=17)
        keep = self.engine.max_output_tokens
        self.engine.max_output_tokens = max(keep, 600)
        self.engine.run([d])
        self.engine.max_output_tokens = keep
        if self.engine.policy is not None:
            got = {b.aid: int(d.out[f"bird{b.aid}"]) for b in act if d.out.get(f"bird{b.aid}") is not None}
        else:
            got = parse_orders(d.raw, "BIRD", [b.aid for b in act])
        miss = sum(1 for b in act if not 1 <= got.get(b.aid, 0) <= 17)
        self.missing_orders += miss
        self.engine.order_failures += miss
        for b in act:                     # an unread order leaves the bird holding its position
            k = got.get(b.aid, 17)
            k = k if 1 <= k <= 17 else 17
            b.heading = -1.0 if k == 17 else (k - 1) * 22.5

    # ---------------------------------------------------------------- movement
    def move(self, tick: int):
        rng = random.Random(stable_seed(self.seed, tick, "hawk"))
        for b in self.active():
            if b.heading >= 0:
                ux, uy = unit(b.heading)
                b.pos = (b.pos[0] + ux * self.cfg.speed, b.pos[1] + uy * self.cfg.speed)
            if dist(b.pos, self.goal) <= self.cfg.goal_radius:
                b.arrived = tick
        for b in self.active():
            for c, r in self.predators:
                if dist(b.pos, c) <= r:
                    company = sum(1 for o in self.birds if o is not b and o.alive and dist(o.pos, b.pos) <= 8)
                    if company < 2 and rng.random() < self.cfg.kill_prob:
                        b.alive = False
                    break

    def run(self) -> dict:
        arrived_curve = []
        nn = []
        for tick in range(self.cfg.ticks):
            if tick % self.cfg.epoch == 0:
                self.decide(tick // self.cfg.epoch, tick)
                if self.org.ant_channel:
                    self.marks = [(p, h, s * (1 - self.org.evaporation)) for p, h, s in self.marks if s * (1 - self.org.evaporation) >= 0.05]
            self.move(tick)
            arrived_curve.append(sum(1 for b in self.birds if b.arrived >= 0) / len(self.birds))
            act = [b for b in self.birds if b.alive and b.arrived < 0]
            if len(act) >= 2:
                nn.append(sum(min(dist(b.pos, o.pos) for o in act if o is not b) for b in act) / len(act))
            self.trace.append({"tick": tick, "pos": [(round(b.pos[0], 1), round(b.pos[1], 1), int(b.alive), int(b.arrived >= 0)) for b in self.birds]})
            if not self.active():
                break
        while len(arrived_curve) < self.cfg.ticks:
            arrived_curve.append(arrived_curve[-1])
        arr = [b for b in self.birds if b.arrived >= 0]
        res = {"score": len(arr) / len(self.birds), "arrived": len(arr), "lost": sum(1 for b in self.birds if not b.alive),
                "mean_arrival": (sum(b.arrived for b in arr) / len(arr)) if arr else None,
                "auc": sum(arrived_curve) / len(arrived_curve), "cohesion": (sum(nn) / len(nn)) if nn else None,
                "heading_error": self.heading_error(), "goal_bearing": self.goal_bearing, "choices": self.choices,
                "trace": self.trace[:: max(1, self.cfg.epoch)]}
        if self.org.stop > 0:
            res["stop_signals"] = [list(x) for x in self.stops]
        if self.org.perbird:
            res["missing_orders"] = self.missing_orders
        return res

    def heading_error(self):
        errs = [angle_diff(b.heading, self.goal_bearing) for b in self.birds if b.heading >= 0]
        return sum(errs) / len(errs) if errs else None
