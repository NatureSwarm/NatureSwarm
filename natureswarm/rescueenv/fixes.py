"""[In the paper: the corrected designs in RescueEnv; threshold2-v2 is the paper's response-threshold drones. Names: docs/name_mapping.md]

Fixed nature-inspired designs for RescueEnv (registrations/design_audit.md, registrations/prereg_design_fixes.md).

The audit found three RescueEnv designs whose signals outlive the situation they describe, or whose instruction tells
a drone to ignore what it sees itself. Each fixed design keeps its original's channel and changes only what the audit
names (RescueFixSpec). The original designs (rescueenv/orgs.py ORGS) are not touched: the fixed designs are subclasses
of RescueMission under their own names, so every stored episode of the original designs stays reproducible
(tests/test_design_fixes.py).

ant2 (stigmergy; recruitment scaled to food size and two pheromones of different lifetimes)
  recruit    a drone lays a trail of victim marks only from a site it cannot clear soon on its own (two or more victims
             waiting, or a victim trapped under rubble), and the trail is stronger the more victims wait (ants recruit
             nestmates to food items too large for one forager; Detrain and Deneubourg 2008); the drone no longer
             chooses a SIGNAL
  fastfade   victim marks lose 70% of their strength every 5 ticks (half-life about 3 ticks, the time a site takes to
             be cleared) while searched marks keep the original 25% (Pharaoh's ants use a short-lived attractive and a
             long-lived trail pheromone; Jeanson et al. 2003; Dussutour et al. 2009)
slime2 (Physarum transport network; Tero et al. 2010)
  adapt      the link adaptation rate is 0.7 per tick instead of 0.2, so a link to a site whose victims have been
             rescued withers within two to three ticks (dD/dt = f(Q) - gamma D with gamma matched to how fast sites
             change)
threshold2 (response thresholds; Bonabeau et al. 1996; Theraulaz et al. 1998)
  local      a drone that sees victims waiting near it senses a rescue stimulus of 10 there, whatever the base posts:
             in response-threshold models individuals respond to the stimulus they encounter
  areas      (round 2) the base posts its coverage of every area (a search stimulus per area) instead of naming one
             least-searched area, which sent most drones to the same place

Every development version is a new name in VERSIONS; old versions are never changed.
"""
from __future__ import annotations

from dataclasses import dataclass

from natureswarm.natureenv.common import FORMAT_RULES, Decision

from .mission import SLIME_GAIN, SLIME_PRUNE, TRAIL_LEN, RescueMission, reason_code
from .missions import ALL_MISSIONS
from .orgs import RescueOrg, guide as base_guide
from .world import cheb, ix, place


@dataclass(frozen=True)
class RescueFixSpec:
    base: str                       # the original design: ant | slime | threshold
    recruit: bool = False           # ant2: trails only from sites one drone cannot clear soon, strength by victims
    victim_evap: float = 0.0        # ant2: fraction of victim marks lost per 5 ticks (0 = as the searched marks)
    slime_dt: float = 0.0           # slime2: link adaptation rate per tick (0 = the original 0.2)
    local: bool = False             # threshold2: victims a drone sees itself are a rescue stimulus of 10
    area_stimulus: bool = False     # threshold2 (round 2): the base posts how much of every area it has seen (a search
                                    # stimulus per area) instead of naming one least-searched area for every drone
    local_range: int = 5            # threshold2: cells within which seen victims count as local (sensing 2 + one
                                    # tick of flight 3: every site found during the last move)


VERSIONS = {
    # round 1 (2026-11-03): every component named by the audit
    "ant2-v1": RescueFixSpec("ant", recruit=True, victim_evap=0.7),
    "slime2-v1": RescueFixSpec("slime", slime_dt=0.7),
    "threshold2-v1": RescueFixSpec("threshold", local=True),
    # round 2: threshold2 only. In round 1 the drones still crowded into the one area the base names as least searched
    # (dev_log.md); the base now posts its coverage of every area in the search options instead
    "threshold2-v2": RescueFixSpec("threshold", local=True, area_stimulus=True),
}
ORIGINAL = {name: spec.base for name, spec in VERSIONS.items()}
ORGS = {name: RescueOrg(name, spec.base, graded=not spec.recruit) for name, spec in VERSIONS.items()}


def guide(spec: RescueFixSpec, org: RescueOrg) -> str:
    if spec.base == "ant" and spec.recruit:
        return ("Drones leave marks on the ground: every drone marks the cells it has searched, and a drone that finds "
                "more victims than it can rescue soon on its own (two or more waiting, or a victim trapped under "
                "rubble) lays a trail of victim marks leading to them, stronger the more victims wait. Victim marks "
                "fade within a few ticks, because victims are rescued quickly, while searched marks last much longer. "
                "Marks are reinforced by every drone that adds to them; you sense marks only near you and cannot see "
                "who left them.")
    if spec.base == "slime" and spec.slime_dt:
        return ("The base keeps a network of links to victim sites that drones have reported. A link thickens while it "
                "carries flow to a site with many waiting victims close to base and withers within two or three ticks "
                "when that flow stops, for example when the victims there have been rescued; thick links are worth "
                "following.")
    if spec.base == "threshold" and spec.local:
        return (base_guide(org) + " Victims you see yourself are a strong rescue stimulus: when you see victims "
                "waiting near you, the rescue stimulus where you are is 10, whatever the base posts.")
    return base_guide(org)


class FixRescue(RescueMission):
    def __init__(self, cfg, org, engine, seed, spec: RescueFixSpec):
        self.spec = spec
        super().__init__(cfg, org, engine, seed)

    def system(self, d) -> str:
        return super().system(d).replace(base_guide(self.org), guide(self.spec, self.org))

    # ---- ant2
    def channels(self, t: int):
        sp = self.spec
        tubes = dict(self.tubes) if sp.slime_dt else None
        super().channels(t)
        if sp.victim_evap and self.org.kind == "ant":
            # victim marks: the remaining loss on top of the searched marks' rate, so that together they lose
            # victim_evap per 5 ticks
            self.V *= ((1.0 - sp.victim_evap) / (1.0 - self.org.evaporation)) ** 0.2
        if sp.slime_dt and self.org.kind == "slime" and not self.down(t):
            self.tubes = tubes                         # the original update is replaced by the faster one
            for sid, k in self.board.items():
                if k.waiting > 0 and sid not in self.tubes:
                    self.tubes[sid] = 1.0
            for sid in list(self.tubes):
                p = self.board[sid].waiting
                q = self.tubes[sid] * p / (max(1, cheb(self.sites[sid].pos, (0, 0))) / 10.0)
                self.tubes[sid] += sp.slime_dt * (SLIME_GAIN * q / (1.0 + q) - self.tubes[sid])
                if self.tubes[sid] < SLIME_PRUNE:
                    del self.tubes[sid]

    def mark_site(self, d):
        sid = super().mark_site(d)
        if sid is None or not self.spec.recruit:
            return sid
        k = d.known[sid]
        return sid if (k.trapped > 0 or k.waiting >= 2) else None

    def post(self, d, out: dict, ad, mk, t: int):
        if mk is not None and self.spec.recruit:
            k = d.known[mk]
            lvl = min(1.0, (k.normal + 2 * k.trapped) / 4.0)
            self.V[ix(self.sites[mk].pos)] += 1.5 * lvl
            d.mark = {"sid": mk, "level": lvl, "left": TRAIL_LEN}
            self.counts["trails"] += 1
            mk = None
        super().post(d, out, ad, mk, t)

    # ---- threshold2
    def options(self, d, t: int):
        opts, text = super().options(d, t)
        if not (self.spec.area_stimulus and self.org.kind == "threshold") or self.down(t) or not self.connected.get(d.aid):
            return opts, text
        out = []
        for kind, payload, label in opts:      # each search option carries the base's coverage of that area
            if kind == "search":
                label = label[:-1] + f"; the base has seen {self.seen_pct(self.board_seen, payload)}% of it)"
            out.append((kind, payload, label))
        return out, text

    def threshold_text(self, d, t, places, offered) -> str:
        text = super().threshold_text(d, t, places, offered)
        if self.spec.area_stimulus:
            text = "\n".join(x for x in text.split("\n") if not x.startswith("The least searched area known to the base"))
        if not self.spec.local:
            return text
        near = sum(k.waiting for k in d.known.values() if k.src == "self" and k.waiting > 0
                   and cheb(d.pos, k.pos) <= self.spec.local_range)
        if near:
            text += (f"Rescue stimulus where you are: 10 (you see {near} victim{'s' if near != 1 else ''} waiting within "
                     f"{self.spec.local_range} cells).\n")
        return text

    # ---- decisions (as RescueMission.decide; ant2 lays its trail without a SIGNAL and is told so)
    def decide(self, t: int):
        if not self.spec.recruit:
            return super().decide(t)
        idle = [d for d in self.drones if d.alive and d.idle]
        if not idle:
            return
        batch = []
        for d in idle:
            opts, text = self.options(d, t)
            fields, ask, want = ["DECISION"], "", False
            mk = self.mark_site(d)
            if mk is not None:
                k = d.known[mk]
                text += (f"When you leave, you lay a trail of victim marks from the site {place(k.pos)}, where you see "
                         f"{self.counts_text(k.normal, k.trapped)}, so that other drones can find them.\n")
            body = (f"Tick {t} of {self.cfg.ticks}. Battery: {int(d.battery)} ticks of flight left.\n"
                    f"{self.where_line(d)}\nYou have rescued {d.rescued} victim{'s' if d.rescued != 1 else ''} so far.\n"
                    f"{self.fire_line(d)}Since your last decision: {' '.join(d.notes + [d.reason])}\n{text}Options:\n"
                    + "\n".join(f"{i + 1}. {o[2]}" for i, o in enumerate(opts))
                    + f"\n\n{FORMAT_RULES}\n{ask}DECISION: <option number>")
            dec = Decision(d.aid, t, self.system(d), body, len(opts), tuple(fields), want_message=want, default=len(opts))
            batch.append((d, opts, dec, None, mk))
        self.engine.run([b[2] for b in batch])
        for d, opts, dec, ad, mk in batch:
            self.counts["decisions"] += 1
            d.decisions += 1
            out = dec.out
            choice = opts[out["decision"] - 1]
            self.choices.append((t, d.aid, reason_code(d.reason), choice[0],
                                 choice[1][2] if choice[0] == "site" else "", int(out.get("parsed", True))))
            self.post(d, out, ad, mk, t)
            self.assign(d, choice, t)


def make(mission: str, org, engine, seed: int, n_drones: int = 0) -> FixRescue:
    import dataclasses
    cfg = ALL_MISSIONS[mission]
    if n_drones:
        cfg = dataclasses.replace(cfg, n_drones=n_drones)
    name = org if isinstance(org, str) else org.name
    return FixRescue(cfg, ORGS[name], engine, seed, VERSIONS[name])
