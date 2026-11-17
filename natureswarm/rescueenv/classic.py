"""Classic rule-based drones for RescueEnv: textbook swarm rules behind each organization, no LLM calls.

The policy reads exactly the text a language-model drone reads (the Decision's system message and prompt), parses
it, and returns the fields a reply would carry. Plug it in with DecisionEngine(None, "classic", policy=classic_policy).
A prompt it cannot parse raises ParseError and is counted as a parse failure (tests require none).

Every drone (shared rules, in order)
    1. At a site with a victim it can rescue alone: stay. 2. Wolf: answer the pack-mate's call. 3. The nearest
    known site with a victim one drone can rescue that the battery can reach; a site where only trapped victims
    wait with probability 0.25 (1 if the pack-mate reported it), never the one it has just waited at alone.
    4. The organization's social rule (below). 5. Search: the area maximizing unseen share x size /
    (1 + distance / 6) among areas the battery can reach (ant: divided by 1 + 2 x searched marks), with a small
    random tie-break; return to base if none can be reached.
Social rules
    bee        follow an advertisement with probability strength / 10 (recruitment by the waggle dance);
               SIGNAL = 10 x min(1, (alone-rescuable + 2 x trapped) / 4) for its own site.
    ant        follow victim marks with probability min(1, level) (random-proportional rule); SIGNAL as bee.
    flock      join a neighbour working at or heading to a site with probability 0.7; without separation, copy
               the target (site or search area) most neighbours hold, with probability 0.7.
    school     join the drones heading to a site with the quorum response P = c^3 / (c^3 + 1.5^3) for c drones
               (Sumpter et al. 2008); without the quorum, the linear response P = min(1, 0.35 c).
    broadcast  go to the nearest reachable site a message reports with waiting victims; MESSAGE reports its own
               nearest site with victims waiting ("Site ...: n waiting, k trapped."), else its search.
    firefly    as broadcast; a report is sent only right after finding a site with two or more waiting victims
               or a trapped one, else NONE.
    threshold  tasks in random order, each taken with probability s^2 / (s^2 + theta^2) (fixed-threshold model,
               Bonabeau et al. 1996): rescue = nearest site the base reports or knows, search = the least-searched
               area the base reports, relay = hold position (not at base).
    wolf       answer calls; the flank searches the least-seen area next to the lead's area.
    slime      follow a link chosen in proportion to thickness D, with probability D_max / (D_max + 1).
Iterated designs (bee-verify, school-strict, flock-verified, ant-noentry) use their parent's rules; their filters
act on the options offered.
Coordinator (hierarchy)
    Sends drones to reported sites up to their need (min(alone-rescuable, 2) + 2 if any trapped, minus drones
    already there or heading there), nearest drones first; drones with a low battery return; the rest search
    distinct areas by the score above using the base's coverage, skipping areas other drones are searching.
"""
from __future__ import annotations

import re


from .orgs import GUIDE, KNOCKOUT_GUIDE, VARIANT_GUIDE
from .world import AREA_CENTRE, AREA_SIZE, AREAS, cheb


class ParseError(ValueError):
    pass


def options_block(prompt: str) -> list:
    """(number, label) pairs of the numbered 'Options:' list (as natureenv/classic.py)."""
    if "\nOptions:\n" not in prompt:
        raise ParseError("no options block")
    block = prompt.split("\nOptions:\n", 1)[1].split("\n\n", 1)[0]
    out = []
    for line in block.split("\n"):
        m = re.match(r"^(\d+)\. (.+)$", line)
        if not m:
            raise ParseError(f"option line {line!r}")
        out.append((int(m.group(1)), m.group(2)))
    if [n for n, _ in out] != list(range(1, len(out) + 1)):
        raise ParseError("options not numbered 1..n")
    return out


def pick_proportional(cands, scale: float, rng):
    """Pick item i with probability w_i / max(scale, sum w): proportional to strength, None for the rest."""
    cands = [(o, w) for o, w in cands if w > 0]
    total = sum(w for _, w in cands)
    if not cands:
        return None
    u = rng.random() * max(scale, total)
    for o, w in cands:
        if u < w:
            return o
        u -= w
    return None


def weighted_choice(cands, rng):
    """Pick one item in proportion to its weight (always picks one if any weight is positive)."""
    cands = [(o, w) for o, w in cands if w > 0]
    return pick_proportional(cands, 0.0, rng) if cands else None

FLOCK_COPY = 0.7
TRAPPED_ALONE = 0.25
SCHOOL_T = 1.5
SIGNAL_FULL = 4.0

_PLACE = r"(\d+) (east|west), (\d+) (north|south) of base"
_PLACE_NC = r"\d+ (?:east|west), \d+ (?:north|south) of base"
_DIST = r"(?:you are there|(\d+) cells from you)"
_FIRE = r"(?:; fire \d+ cells from it)?"
_COUNTS = r"(\d+) waiting(?:, (\d+) of them trapped and needing two drones)?"
_AREA = r"((?:inner|outer) [a-z-]+)"


def xy(text: str) -> tuple:
    m = re.fullmatch(_PLACE, text)
    if not m:
        raise ParseError(f"place {text!r}")
    x, y = int(m.group(1)), int(m.group(3))
    return (x if m.group(2) == "east" else -x, y if m.group(4) == "north" else -y)


class Opt:
    __slots__ = ("n", "kind", "area", "pos", "normal", "trapped", "who", "value", "src", "label", "aux")

    def __init__(self, n, kind, label, **kw):
        self.n, self.kind, self.label = n, kind, label
        self.area = kw.get("area")
        self.pos = kw.get("pos")
        self.normal, self.trapped = kw.get("normal", 0), kw.get("trapped", 0)
        self.who, self.value, self.src, self.aux = kw.get("who"), kw.get("value"), kw.get("src"), kw.get("aux")

    def __repr__(self):
        return f"Opt({self.n}, {self.kind}, {self.label[:50]!r})"


def _area(name: str) -> int:
    if name not in AREAS:
        raise ParseError(f"area {name!r}")
    return AREAS.index(name)


def _counts(m, i) -> tuple:
    total, trapped = int(m.group(i)), int(m.group(i + 1) or 0)
    return total - trapped, trapped


RULES = [
    ("search", re.compile(rf"^Search the {_AREA} area \(you have seen (\d+)% of its cells(?:; searched marks (\d+\.\d))?"
                          r"(; your pack-mate is searching it)?\)$"),
     lambda n, m, lab: Opt(n, "search", lab, area=_area(m.group(1)), value=int(m.group(2)) / 100.0,
                           aux=float(m.group(3)) if m.group(3) else None, who="mate" if m.group(4) else None)),
    ("site", re.compile(rf"^Go to the site ({_PLACE_NC}) and rescue the victims there \({_COUNTS} when "
                        rf"(you|your pack-mate|the base) last saw it at tick (\d+); {_DIST}{_FIRE}\)$"),
     lambda n, m, lab: Opt(n, "site", lab, pos=xy(m.group(1)), normal=_counts(m, 2)[0], trapped=_counts(m, 2)[1],
                           who={"you": "self", "your pack-mate": "mate", "the base": "base"}[m.group(4)])),
    ("advert", re.compile(rf"^Follow the advertisement for the site ({_PLACE_NC}) \((\d+) of 10 strength"
                          rf"(?:; advertised by \d+ drones?)?; {_DIST}{_FIRE}\)$"),
     lambda n, m, lab: Opt(n, "advert", lab, pos=xy(m.group(1)), value=float(m.group(2)))),
    ("neighbour", re.compile(rf"^Join drone (\d+) (?:working )?at the site ({_PLACE_NC}) \({_DIST}{_FIRE}\)$"),
     lambda n, m, lab: Opt(n, "neighbour", lab, pos=xy(m.group(2)), value=1.0)),
    ("school", re.compile(rf"^Join the (\d+) drones? near you heading to the site ({_PLACE_NC}) \({_DIST}{_FIRE}\)$"),
     lambda n, m, lab: Opt(n, "neighbour", lab, pos=xy(m.group(2)), value=float(m.group(1)))),
    ("message", re.compile(rf"^Go to the site ({_PLACE_NC}) that drone (\d+) wrote about \({_DIST}{_FIRE}\)$"),
     lambda n, m, lab: Opt(n, "message", lab, pos=xy(m.group(1)), aux=int(m.group(2)))),
    ("link", re.compile(rf"^Follow the network link to the site ({_PLACE_NC}) \(thickness (\d+\.\d); {_DIST}{_FIRE}\)$"),
     lambda n, m, lab: Opt(n, "link", lab, pos=xy(m.group(1)), value=float(m.group(2)))),
    ("base", re.compile(rf"^Go to the site ({_PLACE_NC}) that the base reports \({_COUNTS} at tick \d+; {_DIST}{_FIRE}\)$"),
     lambda n, m, lab: Opt(n, "base", lab, pos=xy(m.group(1)), normal=_counts(m, 2)[0], trapped=_counts(m, 2)[1])),
    ("follow", re.compile(r"^Follow the victim marks (?:where you are|\d+ cells [a-z-]+ of you) \(level (\d+\.\d)\)$"),
     lambda n, m, lab: Opt(n, "follow", lab, value=float(m.group(1)))),
    ("relay", re.compile(r"^Hold position here as a radio relay for \d+ ticks$"), lambda n, m, lab: Opt(n, "relay", lab)),
    ("return", re.compile(r"^(?:Return to base to recharge|Wait at base for 2 ticks)$"), lambda n, m, lab: Opt(n, "return", lab)),
]

COORD_RULES = [
    ("search", re.compile(rf"^Search the {_AREA} area$"), lambda n, m, lab: Opt(n, "search", lab, area=_area(m.group(1)))),
    ("site", re.compile(rf"^Go to the site ({_PLACE_NC}) and rescue the victims there$"),
     lambda n, m, lab: Opt(n, "site", lab, pos=xy(m.group(1)))),
    ("relay", re.compile(r"^Hold position as a radio relay for \d+ ticks$"), lambda n, m, lab: Opt(n, "relay", lab)),
    ("return", re.compile(r"^Return to base to recharge \(at base: wait 2 ticks\)$"), lambda n, m, lab: Opt(n, "return", lab)),
]


def classify(n: int, label: str, rules) -> Opt:
    for _, rx, conv in rules:
        m = rx.match(label)
        if m:
            return conv(n, m, label)
    raise ParseError(f"unknown option {label!r}")


def section(prompt: str, header: str) -> list:
    if header not in prompt:
        return []
    out = []
    for line in prompt.split(header, 1)[1].split("\n")[1:]:
        if not line.startswith("- "):
            break
        out.append(line)
    return out


_ORGS = {}
for _k, _t in GUIDE.items():
    _ORGS[_t] = (_k, None)
for (_k, _flag), _t in KNOCKOUT_GUIDE.items():
    _ORGS[_t] = (_k, _flag)
for (_k, _flag), _t in VARIANT_GUIDE.items():
    _ORGS[_t] = (_k, None)              # iterated designs: the parent's rules read their prompts


def org_of(system: str) -> tuple:
    """(kind, switched-off mechanism or None) of the organization whose instruction is in the system message."""
    hits = sorted(((len(t), v) for t, v in _ORGS.items() if t in system), reverse=True)
    if not hits:
        raise ParseError("organization not recognised")
    return hits[0][1]


STATUS = re.compile(rf"^(?:searching the {_AREA} area|(?:working at|heading to) the site ({_PLACE_NC})|waiting at the edge of "
                    rf"the danger zone before the site ({_PLACE_NC})|following victim marks|holding position as a radio "
                    r"relay|returning to base|recharging at base|waiting at base|flying back into radio range|"
                    r"deciding what to do next|lost)$")


def status_target(st: str):
    """('area', index) or ('site', pos) or None for a status phrase."""
    m = STATUS.match(st)
    if not m:
        raise ParseError(f"status {st!r}")
    if m.group(1):
        return ("area", _area(m.group(1)))
    if m.group(2) or m.group(3):
        return ("site", xy(m.group(2) or m.group(3)))
    return None


class State:
    """Everything the classic drone reads from its prompt."""

    def __init__(self, d):
        p, s = d.prompt, d.system
        m = re.search(r"^Tick (\d+) of (\d+)\. Battery: (-?\d+) ticks of flight left\.$", p, re.M)
        if not m:
            raise ParseError("header")
        self.tick, self.ticks, self.battery = int(m.group(1)), int(m.group(2)), int(m.group(3))
        sp = re.search(r"You fly up to (\d+) cells per tick", s)
        if not sp:
            raise ParseError("speed")
        self.speed = int(sp.group(1))
        if re.search(r"^You are at base\. ", p, re.M):
            self.pos = (0, 0)
        else:
            m = re.search(rf"^You are ({_PLACE_NC}) \({_AREA} area\), \d+ cells from base \(\d+ ticks of flight\)\. ", p, re.M)
            if not m:
                raise ParseError("position")
            self.pos = xy(m.group(1))
        self.connected = "You are within radio range of the base network." in p
        m = re.search(r"^Since your last decision: (.*)$", p, re.M)
        if not m:
            raise ParseError("reason")
        self.reason = m.group(1)
        self.opts = [classify(n, lab, RULES) for n, lab in options_block(p)]
        if len(self.opts) != d.n_options:
            raise ParseError(f"{len(self.opts)} options parsed, {d.n_options} offered")
        if self.opts[-1].kind != "return":
            raise ParseError("last option is not return/wait")
        self.kind, self.off = org_of(s)
        self.prompt, self.system = p, s

    def reach(self, target) -> bool:
        """The battery covers flying to the target and from there to base, with two ticks to spare."""
        return (cheb(self.pos, target) + cheb(target, (0, 0))) / self.speed + 2 <= self.battery

    def of(self, kind: str) -> list:
        return [o for o in self.opts if o.kind == kind]


def nearest(st: State, opts: list):
    opts = [o for o in opts if st.reach(o.pos)]
    return min(opts, key=lambda o: (cheb(st.pos, o.pos), o.n)) if opts else None


def search_choice(st: State, rng, coverage=None, skip=(), marks=None):
    best, bkey = None, None
    for o in st.of("search"):
        if o.area in skip:
            continue
        c = AREA_CENTRE[o.area]
        cen = (round(c[0]), round(c[1]))
        if not st.reach(cen):
            continue
        seen = coverage[o.area] if coverage is not None else o.value
        unseen = 1.0 - seen
        score = (unseen if unseen > 0.02 else 0.1 * (1.0 - seen + 0.2)) * AREA_SIZE[o.area] / (1.0 + cheb(st.pos, cen) / 6.0)
        mk = o.aux if marks is None else marks.get(o.area)
        if mk is not None:
            score /= 1.0 + 2.0 * mk
        key = score * (1.0 + 0.05 * rng.random())
        if bkey is None or key > bkey:
            best, bkey = o, key
    return best


def site_signal(normal: int, trapped: int) -> float:
    return round(10.0 * min(1.0, (normal + 2 * trapped) / SIGNAL_FULL), 2)


def drone(d, rng) -> dict:
    st = State(d)
    p = st.prompt
    out = {}
    blocked = None
    m = re.search(rf"At the site ({_PLACE_NC}) only victims trapped under rubble remain", st.reason)
    if m:
        blocked = xy(m.group(1))
    crowded = re.search(rf"Other drones are rescuing the remaining victims at the site ({_PLACE_NC})", st.reason)
    if crowded:
        blocked = xy(crowded.group(1))
    sites = [o for o in st.of("site") if o.pos != blocked]

    # ---- fields
    if "SIGNAL" in d.fields:
        if st.kind == "bee":
            m = re.search(rf"^Your own advertisement will be for the site ({_PLACE_NC}), where you saw {_COUNTS} at tick \d+\.$", p, re.M)
        else:
            m = re.search(rf"^Before you leave, you can lay a trail of victim marks from the site ({_PLACE_NC}), where you see {_COUNTS}\.$", p, re.M)
        if not m:
            raise ParseError("signal site line")
        out["signal"] = site_signal(*_counts(m, 2))
    own_site = min((o for o in st.of("site") if o.who == "self" and o.normal + o.trapped > 0),
                   key=lambda o: (cheb(st.pos, o.pos), o.n), default=None)
    if d.want_message:
        if st.kind == "broadcast":
            if own_site:
                out["message"] = f"Site {place_text(own_site.pos)}: {own_site.normal + own_site.trapped} waiting, {own_site.trapped} trapped."
            else:
                out["message"] = "No victims found here; still searching."
        else:
            found = re.search(rf"You found the site ({_PLACE_NC}): {_COUNTS}\.", st.reason)
            if found:
                n, k = _counts(found, 2)
                out["message"] = (f"Site {found.group(1)}: {n + k} waiting, {k} trapped."
                                  if (n + k >= 2 or k > 0) else "NONE")
            else:
                out["message"] = "NONE"

    choice, rule = None, ""
    # 1. keep rescuing where it is
    here = [o for o in sites if o.pos == st.pos and o.normal > 0]
    if here:
        choice, rule = here[0], "stay-rescue"
    # 2. wolf: answer the pack-mate's call
    if choice is None and st.kind == "wolf":
        m = re.search(rf"^It is calling you: a victim at the site ({_PLACE_NC}) needs a second drone\.$", p, re.M)
        if m:
            pos = xy(m.group(1))
            choice = next((o for o in st.of("site") if o.pos == pos), None)
            if choice is None and "found no victim waiting there" not in st.reason and not any(
                    o.pos == pos for o in st.opts):
                # the drone saw the site empty itself (only possible with phantom sites): it ignores the call
                pass
            rule = "answer-call" if choice is not None else ""
    # 3. nearest known site with work for one drone; trapped-only sites sometimes
    if choice is None:
        o = nearest(st, [o for o in sites if o.normal > 0])
        if o is not None:
            choice, rule = o, "nearest-victims"
    if choice is None:
        tr = [o for o in sites if o.trapped > 0 and o.normal == 0 and st.reach(o.pos)]
        tr = [o for o in tr if o.who in ("mate", "base") or rng.random() < TRAPPED_ALONE]
        if tr:
            choice, rule = min(tr, key=lambda o: (cheb(st.pos, o.pos), o.n)), "trapped"
    # 4. social rule
    if choice is None:
        choice, rule = social(st, rng, p)
    # 5. search
    if choice is None:
        choice = search_choice(st, rng)
        rule = "search"
    if choice is None:
        choice, rule = st.opts[-1], "return"
    out["decision"] = choice.n
    out["rule"] = rule
    return out


def place_text(pos) -> str:
    return f"{abs(pos[0])} {'east' if pos[0] >= 0 else 'west'}, {abs(pos[1])} {'north' if pos[1] >= 0 else 'south'} of base"


def social(st: State, rng, p: str):
    k = st.kind
    if k == "bee":
        sig = {}
        for ln in section(p, "Advertisements you watched at base:"):
            m = re.match(rf"^- the site ({_PLACE_NC}): (\d+) of 10 strength(?:, advertised by \d+ drones?)?$", ln)
            if not m:
                raise ParseError(f"advert line {ln!r}")
            sig[xy(m.group(1))] = float(m.group(2))
        cands = []
        for pos, v in sig.items():
            o = next((o for o in st.opts if o.pos == pos and o.kind in ("advert", "site")), None)
            if o is None:
                continue              # it saw this site empty itself, so the advert has no option
            if o.kind == "advert" and abs(o.value - v) > 1e-9:
                raise ParseError("advert option disagrees with the advert block")
            if st.reach(pos) and (o.kind == "advert" or o.normal + o.trapped > 0):
                cands.append((o, v))
        o = pick_proportional(cands, 10.0, rng)
        return (o, "follow-advert") if o else (None, "")
    if k == "ant":
        o = pick_proportional([(o, o.value) for o in st.of("follow")], 1.0, rng)
        return (o, "follow-marks") if o else (None, "")
    if k in ("flock", "school"):
        lines = section(p, "Drones within radio range nearest to you:")
        targets = []
        for ln in lines:
            m = re.match(r"^- drone (\d+), (?:where you are|\d+ cells [a-z-]+ of you): (.*)$", ln)
            if not m:
                raise ParseError(f"neighbour line {ln!r}")
            targets.append(status_target(m.group(2)))
        if k == "flock" and st.off == "separation":            # no separation: copy the most common target
            tg = [t for t in targets if t is not None]
            if tg and rng.random() < FLOCK_COPY:
                top = max(tg, key=lambda t: (tg.count(t), str(t)))
                if top[0] == "site":
                    o = next((o for o in st.opts if o.pos == top[1] and o.kind in ("neighbour", "site")), None)
                else:
                    o = next((o for o in st.of("search") if o.area == top[1]), None)
                if o is None:
                    raise ParseError(f"no option for the neighbours' target {top}")
                return o, "copy-neighbours"
            return None, ""
        joins = [o for o in st.of("neighbour") if st.reach(o.pos)]
        if not joins:
            return None, ""
        if k == "flock":
            return (min(joins, key=lambda o: (cheb(st.pos, o.pos), o.n)), "join-neighbour") if rng.random() < FLOCK_COPY else (None, "")
        for o in sorted(joins, key=lambda o: (-o.value, cheb(st.pos, o.pos), o.n)):
            c = o.value
            pr = c ** 3 / (c ** 3 + SCHOOL_T ** 3) if st.off != "quorum" else min(1.0, 0.35 * c)
            if rng.random() < pr:
                return o, "quorum-join" if st.off != "quorum" else "linear-join"
        return None, ""
    if k in ("broadcast", "firefly"):
        head = "Messages you received (last" if k == "broadcast" else "Reports you received at flash moments (last"
        info = {}
        if head in p:
            body = p.split(head, 1)[1].split("\n", 1)[1]
            for ln in body.split("\n"):
                if not ln.startswith("- drone "):
                    break
                m = re.match(rf"^- drone (\d+) at tick (\d+)(?: \(about the site ({_PLACE_NC})\))?: (.*)$", ln)
                if not m:
                    raise ParseError(f"message line {ln!r}")
                if m.group(3):
                    c = re.search(r"(\d+) waiting", m.group(4))
                    info[xy(m.group(3))] = int(c.group(1)) if c else 1
        cands = [o for o in st.of("message") if info.get(o.pos, 1) > 0]
        o = nearest(st, cands)
        return (o, "follow-message") if o else (None, "")
    if k == "threshold":
        if not st.connected:
            return None, ""
        m = re.search(r"^Task stimuli posted by the base \(0-10\): search (\d+), rescue (\d+), relay (\d+)\.$", p, re.M)
        t = re.search(r"^Your thresholds: search (\d+\.\d), rescue (\d+\.\d), relay (\d+\.\d)\.$", p, re.M)
        low = re.search(rf"^The least searched area known to the base: the {_AREA} area \((\d+)% searched\)\.$", p, re.M)
        if not (m and t and low):
            raise ParseError("threshold block")
        stim = {"search": float(m.group(1)), "rescue": float(m.group(2)), "relay": float(m.group(3))}
        theta = {"search": float(t.group(1)), "rescue": float(t.group(2)), "relay": float(t.group(3))}
        order = ["search", "rescue", "relay"]
        rng.shuffle(order)
        for task in order:
            s, th = stim[task], theta[task]
            if s <= 0 or rng.random() >= s * s / (s * s + th * th):
                continue
            if task == "rescue":
                o = nearest(st, [o for o in st.opts if o.kind in ("base", "site") and o.normal + o.trapped > 0])
                if o:
                    return o, "threshold-rescue"
            elif task == "search":
                a = _area(low.group(1))
                o = next((o for o in st.of("search") if o.area == a), None)
                if o is None:
                    raise ParseError("least searched area has no option")
                if st.reach((round(AREA_CENTRE[a][0]), round(AREA_CENTRE[a][1]))):
                    return o, "threshold-search"
            elif st.of("relay"):
                return st.of("relay")[0], "threshold-relay"
        return None, ""
    if k == "wolf":
        if "You are the flank of your pair" in st.system:
            m = re.search(r"^Your pack-mate drone \d+ \(your lead\): (?:where you are|\d+ cells [a-z-]+ of you), (.*), battery \d+ ticks\.$", p, re.M)
            if m:
                tg = status_target(m.group(1))
                if tg and tg[0] == "area":
                    a = tg[1]
                    adj = {(a // 8) * 8 + (a % 8 + 1) % 8, (a // 8) * 8 + (a % 8 - 1) % 8, (1 - a // 8) * 8 + a % 8}
                    o = search_choice(st, rng, skip=set(range(16)) - adj)
                    if o:
                        return o, "flank"
        return None, ""
    if k == "slime":
        links = [o for o in st.of("link") if st.reach(o.pos)]
        if links:
            dmax = max(o.value for o in links)
            if rng.random() < dmax / (dmax + 1.0):
                return weighted_choice([(o, o.value) for o in links], rng), "follow-link"
        return None, ""
    return None, ""


def coordinator(d, rng) -> dict:
    p = d.prompt
    head = "Options for every idle drone (the same numbers for all drones):\n"
    if head not in p:
        raise ParseError("no shared menu")
    menu = []
    for i, line in enumerate(p.split(head, 1)[1].split("\n\n", 1)[0].split("\n"), 1):
        m = re.match(r"^(\d+)\. (.+)$", line)
        if not m or int(m.group(1)) != i:
            raise ParseError(f"menu line {line!r}")
        menu.append(classify(i, m.group(2), COORD_RULES))
    if len(menu) != d.n_options:
        raise ParseError("menu size")
    ids = [int(x) for x in re.findall(r"^DRONE (\d+): <option number>$", p, re.M)]
    if not ids:
        raise ParseError("no DRONE lines")
    sp = re.search(r"Drones fly up to (\d+) cells per tick", d.system)
    if not sp:
        raise ParseError("speed")
    speed = int(sp.group(1))
    drones, busy_areas = {}, set()
    for ln in section(p, "Drones:"):
        m = re.match(rf"^- drone (\d+): (at base|{_PLACE_NC}), battery (-?\d+) ticks, (.*)$", ln)
        if m:
            pos = (0, 0) if m.group(2) == "at base" else xy(m.group(2))
            drones[int(m.group(1))] = (pos, int(m.group(3)))
            if m.group(4) != "idle, awaiting orders":
                tg = status_target(m.group(4))
                if tg and tg[0] == "area":
                    busy_areas.add(tg[1])
        elif not re.match(r"^- drone \d+: out of radio range", ln):
            raise ParseError(f"drone line {ln!r}")
    sites = {}
    for ln in section(p, "Victim sites reported to base:"):
        m = re.match(rf"^- the site ({_PLACE_NC}): {_COUNTS} \(reported at tick \d+\); (\d+) drones? heading there or "
                     rf"working there{_FIRE}$", ln)
        if not m:
            raise ParseError(f"site line {ln!r}")
        n, k = _counts(m, 2)
        sites[xy(m.group(1))] = max(0, min(n, 2) + (2 if k else 0) - int(m.group(4)))
    m = re.search(r"^Area coverage known to base: (.*)\.$", p, re.M)
    if not m:
        raise ParseError("coverage line")
    cov = {}
    for part in m.group(1).split(", "):
        mm = re.fullmatch(rf"{_AREA} (\d+)%", part)
        if not mm:
            raise ParseError(f"coverage {part!r}")
        cov[_area(mm.group(1))] = int(mm.group(2)) / 100.0
    if any(i not in drones for i in ids):
        raise ParseError("idle drone without a report")
    out, rules, todo = {"decision": 1}, [], list(ids)

    def reach(i, target):
        pos, b = drones[i]
        return (cheb(pos, target) + cheb(target, (0, 0))) / speed + 2 <= b

    for i in list(todo):                                  # low battery: home
        pos, b = drones[i]
        if b <= cheb(pos, (0, 0)) / speed + 6 and pos != (0, 0):
            out[f"drone{i}"] = menu[-1].n
            rules.append("return")
            todo.remove(i)
    pairs = sorted((cheb(drones[i][0], s), i, s) for i in todo for s in sites if sites[s] > 0 and reach(i, s))
    for _, i, s in pairs:
        if i in todo and sites[s] > 0:
            o = next((o for o in menu if o.kind == "site" and o.pos == s), None)
            if o is None:
                raise ParseError(f"reported site {s} not on the menu")
            out[f"drone{i}"] = o.n
            sites[s] -= 1
            todo.remove(i)
            rules.append("site")
    taken = set(busy_areas)
    for i in todo:
        pos, b = drones[i]

        class _S:                                         # reuse the search score from the drone's position
            pass
        s = _S()
        s.pos, s.speed, s.battery = pos, speed, b
        s.reach = lambda target, s=s: (cheb(s.pos, target) + cheb(target, (0, 0))) / s.speed + 2 <= s.battery
        s.of = lambda kind: [o for o in menu if o.kind == kind]
        o = search_choice(s, rng, coverage=cov, skip=taken, marks={}) or search_choice(s, rng, coverage=cov, marks={})
        if o is None:
            o = menu[-1]
            rules.append("return")
        else:
            taken.add(o.area)
            rules.append("search")
        out[f"drone{i}"] = o.n
    out["rule"] = ",".join(sorted(set(rules)))
    return out


def _valid(out: dict, d) -> bool:
    if not (1 <= int(out.get("decision", 0)) <= max(1, d.n_options)):
        return False
    for f in d.fields:
        v = out.get(f.lower())
        if v is None or (f == "SIGNAL" and not 0 <= v <= 10):
            return False
    return not d.want_message or isinstance(out.get("message"), str)


def classic_policy(d, rng) -> dict:
    """DecisionEngine policy for RescueEnv drones and the coordinator. A prompt the parser does not understand gives
    the fallback answer (the last option) and parsed=False."""
    try:
        if "Options for every idle drone (the same numbers for all drones):" in d.prompt:
            out = coordinator(d, rng)
        else:
            out = drone(d, rng)
        out["parsed"] = _valid(out, d)
        return out
    except ParseError as e:
        out = {"decision": d.default if d.default is not None else d.n_options, "parsed": False, "error": str(e)}
        for f in d.fields:
            if f != "DECISION":
                out[f.lower()] = 0.0
        if d.want_message:
            out["message"] = ""
        return out
