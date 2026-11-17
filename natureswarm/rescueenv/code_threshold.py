"""[In the paper: code-only response-threshold drones (a model-free policy). Names: docs/name_mapping.md]

Code-only response-threshold drones for the threshold2-v2 prompts (pre-registration
registrations/prereg_v45_code-only-baseline.md, arm CT). No language-model call.

rescueenv/classic.py holds the textbook threshold drone (Bonabeau et al. 1996) for the original `threshold` prompts. It
cannot read the prompts of the fixed design `threshold2-v2` (rescueenv/fixes.py) or of the span worlds (place names
carry a district base, "of base A1"; the base posts stimuli "for its district"; search options carry the base's
coverage of the area; no "least searched area" line). This module reads those prompts and applies classic.py's
threshold drone unchanged, in classic.py's order:

  1. at a site with a victim it can rescue alone: stay;
  3. the nearest known site with a victim one drone can rescue that the battery can reach; a site where only trapped
     victims wait with probability TRAPPED_ALONE = 0.25 (1 if the base reported it), never the one it has just waited
     at alone (classic.py rule 2 is the wolf's, not used here);
  4. the threshold rule: tasks in random order, each taken with probability s^2 / (s^2 + theta^2);
     rescue = the nearest site with waiting victims (own or base-reported) the battery can reach, search = the area
     with the highest posted unseen share (the threshold2-v2 replacement of the "least searched area" line; ties: the
     nearer area centre, then the option order), relay = hold position;
  5. search: the area maximizing unseen share x size / (1 + distance / 6) among reachable areas (own seen share, as
     classic.py), small random tie-break; else return to base / wait.

Stimuli (threshold2-v2's definitions, read from its lines): the posted stimuli when connected ("Task stimuli posted
by the base (0-10)" or "by base A1 for its district"), all 0 when the drone is out of range or the base is down; the
rescue stimulus is 10 when the prompt carries "Rescue stimulus where you are: 10" (threshold2's local rule). classic.py
returns no threshold choice when the drone is out of range; here a disconnected drone has posted stimuli 0, so only
the local rescue stimulus can act (the same rule when it is absent).

Geometry: places are relative to the base named in them ("of base" = the single base or base A1 at (0, 0); "of base
Cr" = base at (35 (C - A), 35 (r - 1))). The battery check is classic.py's, with the trip home measured to the base
of the target's district (in the single-base missions: the base, as classic.py). An unreadable prompt gives the
fallback answer (the last option) with parsed=False; the registered runs require zero.
"""
from __future__ import annotations

import re

from .classic import TRAPPED_ALONE, ParseError, options_block   # constants unchanged
from .world import AREA_CENTRE, AREA_SIZE, AREAS, cheb

DISTRICT = 35
_BASE = r"base(?: ([A-Z])(\d+))?"
_PLACE = rf"(\d+) (east|west), (\d+) (north|south) of {_BASE}"
_PLACE_NC = r"\d+ (?:east|west), \d+ (?:north|south) of base(?: [A-Z]\d+)?"
_DIST = r"(?:you are there|(\d+) cells from you)"
_FIRE = r"(?:; fire \d+ cells from it)?"
_COUNTS = r"(\d+) waiting(?:, (\d+) of them trapped and needing two drones)?"
_AREA = r"((?:[A-Z]\d+ )?(?:inner|outer) [a-z-]+)"


def base_xy(letter, number) -> tuple:
    if letter is None:
        return (0, 0)
    return (DISTRICT * (ord(letter) - 65), DISTRICT * (int(number) - 1))


def xy(text: str) -> tuple:
    """Absolute cell (relative to base A1 / the single base) of a place name."""
    m = re.fullmatch(_PLACE, text)
    if not m:
        raise ParseError(f"place {text!r}")
    bx, by = base_xy(m.group(5), m.group(6))
    x, y = int(m.group(1)), int(m.group(3))
    return (bx + (x if m.group(2) == "east" else -x), by + (y if m.group(4) == "north" else -y))


def home_of(text: str) -> tuple:
    m = re.fullmatch(_PLACE, text)
    if not m:
        raise ParseError(f"place {text!r}")
    return base_xy(m.group(5), m.group(6))


def area(name: str) -> tuple:
    """(area key, centre cell, size, home base) of an area name 'inner north' or 'A1 inner north'."""
    m = re.fullmatch(r"(?:([A-Z])(\d+) )?((?:inner|outer) [a-z-]+)", name)
    if not m or m.group(3) not in AREAS:
        raise ParseError(f"area {name!r}")
    a = AREAS.index(m.group(3))
    b = base_xy(m.group(1), m.group(2))
    c = AREA_CENTRE[a]
    return name, (b[0] + round(c[0]), b[1] + round(c[1])), AREA_SIZE[a], b


class Opt:
    __slots__ = ("n", "kind", "label", "key", "pos", "home", "size", "normal", "trapped", "who", "value", "posted")

    def __init__(self, n, kind, label, **kw):
        self.n, self.kind, self.label = n, kind, label
        for k in self.__slots__[3:]:
            setattr(self, k, kw.get(k))
        self.normal, self.trapped = kw.get("normal", 0) or 0, kw.get("trapped", 0) or 0

    def __repr__(self):
        return f"Opt({self.n}, {self.kind}, {self.label[:50]!r})"


def _counts(m, i) -> tuple:
    total, trapped = int(m.group(i)), int(m.group(i + 1) or 0)
    return total - trapped, trapped


_SEARCH = re.compile(rf"^Search the {_AREA} area \(you have seen (\d+)% of its cells(?:; the base has seen (\d+)% of it)?\)$")
_SITE = re.compile(rf"^Go to the site ({_PLACE_NC}) and rescue the victims there \({_COUNTS} when you last saw it at "
                   rf"tick \d+; {_DIST}{_FIRE}\)$")
_BASESITE = re.compile(rf"^Go to the site ({_PLACE_NC}) that the base reports \({_COUNTS} at tick \d+; {_DIST}{_FIRE}\)$")
_RELAY = re.compile(r"^Hold position here as a radio relay for \d+ ticks$")
_RETURN = re.compile(r"^(?:Return to base to recharge|Wait at base for 2 ticks)$")


def classify(n: int, lab: str) -> Opt:
    m = _SEARCH.match(lab)
    if m:
        key, cen, size, home = area(m.group(1))
        return Opt(n, "search", lab, key=key, pos=cen, size=size, home=home, value=int(m.group(2)) / 100.0,
                   posted=None if m.group(3) is None else int(m.group(3)) / 100.0)
    m = _SITE.match(lab)
    if m:
        nn, k = _counts(m, 2)
        return Opt(n, "site", lab, pos=xy(m.group(1)), home=home_of(m.group(1)), normal=nn, trapped=k, who="self")
    m = _BASESITE.match(lab)
    if m:
        nn, k = _counts(m, 2)
        return Opt(n, "base", lab, pos=xy(m.group(1)), home=home_of(m.group(1)), normal=nn, trapped=k, who="base")
    if _RELAY.match(lab):
        return Opt(n, "relay", lab)
    if _RETURN.match(lab):
        return Opt(n, "return", lab)
    raise ParseError(f"unknown option {lab!r}")


THRESHOLD_INSTRUCTION = "You have a personal threshold for each task: take on a task when its stimulus clearly exceeds"


class State:
    def __init__(self, d):
        p, s = d.prompt, d.system
        if THRESHOLD_INSTRUCTION not in s:
            raise ParseError("not a threshold prompt")
        m = re.search(r"^Tick (\d+) of (\d+)\. Battery: (-?\d+) ticks of flight left\.$", p, re.M)
        if not m:
            raise ParseError("header")
        self.tick, self.battery = int(m.group(1)), int(m.group(3))
        sp = re.search(r"You fly up to (\d+) cells per tick", s)
        if not sp:
            raise ParseError("speed")
        self.speed = int(sp.group(1))
        m = re.search(r"^You are at base(?: ([A-Z])(\d+))?\. ", p, re.M)
        if m:
            self.pos = base_xy(m.group(1), m.group(2))
        else:
            m = re.search(rf"^You are ({_PLACE_NC}) \({_AREA} area\), \d+ cells from base(?: [A-Z]\d+)? \(\d+ ticks? of "
                          r"flight\)\. ", p, re.M)
            if not m:
                raise ParseError("position")
            self.pos = xy(m.group(1))
        self.connected = "You are within radio range of the base network." in p
        m = re.search(r"^Since your last decision: (.*)$", p, re.M)
        if not m:
            raise ParseError("reason")
        self.reason = m.group(1)
        self.opts = [classify(n, lab) for n, lab in options_block(p)]
        if len(self.opts) != d.n_options:
            raise ParseError(f"{len(self.opts)} options parsed, {d.n_options} offered")
        if self.opts[-1].kind != "return":
            raise ParseError("last option is not return/wait")
        # ---- stimuli (threshold2-v2 lines)
        t = re.search(r"Your thresholds: search (\d+\.\d), rescue (\d+\.\d), relay (\d+\.\d)\.$", p, re.M)
        if not t:
            raise ParseError("thresholds line")
        self.theta = {"search": float(t.group(1)), "rescue": float(t.group(2)), "relay": float(t.group(3))}
        m = re.search(r"^Task stimuli posted by (?:the base|base [A-Z]\d+ for its district) \(0-10\): search (\d+), "
                      r"rescue (\d+), relay (\d+)\.$", p, re.M)
        if m:
            self.stim = {"search": float(m.group(1)), "rescue": float(m.group(2)), "relay": float(m.group(3))}
        elif re.search(r"^(?:You are out of radio range of the base and see no task stimuli|The base station is down "
                       r"and posts no task stimuli)\. Your thresholds", p, re.M):
            self.stim = {"search": 0.0, "rescue": 0.0, "relay": 0.0}
        else:
            raise ParseError("stimuli line")
        if re.search(r"^Rescue stimulus where you are: 10 \(you see \d+ victims? waiting within \d+ cells\)\.$", p, re.M):
            self.stim["rescue"] = 10.0

    def reach(self, target, home) -> bool:
        """classic.py's battery check: to the target and from there to base, two ticks to spare."""
        return (cheb(self.pos, target) + cheb(target, home)) / self.speed + 2 <= self.battery

    def of(self, kind: str) -> list:
        return [o for o in self.opts if o.kind == kind]


def nearest(st: State, opts: list):
    opts = [o for o in opts if st.reach(o.pos, o.home)]
    return min(opts, key=lambda o: (cheb(st.pos, o.pos), o.n)) if opts else None


def search_choice(st: State, rng):
    """classic.py search_choice with the drone's own seen share (no marks)."""
    best, bkey = None, None
    for o in st.of("search"):
        if not st.reach(o.pos, o.home):
            continue
        seen = o.value
        unseen = 1.0 - seen
        score = (unseen if unseen > 0.02 else 0.1 * (1.0 - seen + 0.2)) * o.size / (1.0 + cheb(st.pos, o.pos) / 6.0)
        key = score * (1.0 + 0.05 * rng.random())
        if bkey is None or key > bkey:
            best, bkey = o, key
    return best


def threshold_rule(st: State, rng):
    order = ["search", "rescue", "relay"]
    rng.shuffle(order)
    for task in order:
        s, th = st.stim[task], st.theta[task]
        if s <= 0 or rng.random() >= s * s / (s * s + th * th):
            continue
        if task == "rescue":
            o = nearest(st, [o for o in st.opts if o.kind in ("base", "site") and o.normal + o.trapped > 0])
            if o:
                return o, "threshold-rescue"
        elif task == "search":
            cands = [o for o in st.of("search") if o.posted is not None]
            if not cands:
                continue
            o = min(cands, key=lambda o: (o.posted, cheb(st.pos, o.pos), o.n))
            if st.reach(o.pos, o.home):
                return o, "threshold-search"
        elif st.of("relay"):
            return st.of("relay")[0], "threshold-relay"
    return None, ""


def drone(d, rng) -> dict:
    st = State(d)
    blocked = None
    m = re.search(rf"At the site ({_PLACE_NC}) only victims trapped under rubble remain", st.reason)
    if m:
        blocked = xy(m.group(1))
    crowded = re.search(rf"Other drones are rescuing the remaining victims at the site ({_PLACE_NC})", st.reason)
    if crowded:
        blocked = xy(crowded.group(1))
    sites = [o for o in st.of("site") if o.pos != blocked]
    choice, rule = None, ""
    here = [o for o in sites if o.pos == st.pos and o.normal > 0]
    if here:
        choice, rule = here[0], "stay-rescue"
    if choice is None:
        o = nearest(st, [o for o in sites if o.normal > 0])
        if o is not None:
            choice, rule = o, "nearest-victims"
    if choice is None:
        tr = [o for o in sites if o.trapped > 0 and o.normal == 0 and st.reach(o.pos, o.home)]
        tr = [o for o in tr if o.who in ("mate", "base") or rng.random() < TRAPPED_ALONE]
        if tr:
            choice, rule = min(tr, key=lambda o: (cheb(st.pos, o.pos), o.n)), "trapped"
    if choice is None:
        choice, rule = threshold_rule(st, rng)
    if choice is None:
        choice, rule = search_choice(st, rng), "search"
    if choice is None:
        choice, rule = st.opts[-1], "return"
    return {"decision": choice.n, "rule": rule}


def code_threshold_policy(d, rng) -> dict:
    """DecisionEngine policy for threshold2-v2 drones. An unreadable prompt gives the fallback (last option)."""
    try:
        out = drone(d, rng)
        out["parsed"] = 1 <= out["decision"] <= d.n_options
        return out
    except ParseError as e:
        return {"decision": d.default if d.default is not None else d.n_options, "parsed": False, "error": str(e)}
