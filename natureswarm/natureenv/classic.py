"""Classic rule-based swarm agents for NatureEnv: the textbook algorithms behind each organization, no LLM calls.

The policy reads exactly the text an LLM agent would read (the Decision's system message and prompt), parses it,
and returns the fields an LLM reply would carry. Plug it in with

    DecisionEngine(None, "classic", policy=classic_policy)

Nest-site selection (Seeley-style scouts)
    RATING   expected cavity quality under the colony preference function (nest.attr_score, nest.WEIGHTS): seen
             attributes at their score, unseen ones at their prior mean score, times 10. A scout that followed an
             advertisement without inspecting rates the cavity at the advertised strength; an occupied cavity is 0.
    SIGNAL   the rating if it is at least 6, else 0 (dance threshold).
    At the nest: follow an advertisement / a mark with probability proportional to its strength / level (bee, ant;
    every signalled cavity counts, a known one is re-inspected), a neighbour's preferred cavity with probability 0.7
    when its rating beats the scout's own preference (flock; without separation the flock copies the preference
    most neighbours hold, with no comparison), the best discussed cavity recommended in the messages (broadcast);
    otherwise re-inspect the best-known cavity if rated 6 or more, else explore a random direction (preferring
    directions with no known cavity).
    Coordinator: splits the scouts between unexplored directions and the best-rated cavities in proportion, and
    commits when the top cavity's mean rating is at least 7 over at least two reports.
Foraging and trails (epsilon-greedy central-place foragers)
    SIGNAL   10 x last load on patches; on trails, where every load is the same, Q x load / trip ticks (capped at
    10), the deposit of Ant System and the profitability grading of the waggle dance. Destination: explore with probability 0.1. Bee and ant choose among the known and the
    signalled destinations with the random-proportional rule of recruitment / ant-colony optimization,
    P(i) ~ (signal_i + K) x (own estimate_i / own best)^beta, where the estimate is the trip time on trails and
    load / round-trip distance on patches (1 when the agent has none). Flock goes with a neighbour whose rate beats
    its own best with probability 0.7 (without separation: where most neighbours head, no comparison). Otherwise
    the best expected rate (last load / round-trip distance; for trails the shortest known trip time). Broadcast
    pools the loads and trip times in the messages. Coordinator: the same rule for every idle agent over the
    pooled reports.
Migration (Vicsek / boids alignment)
    Heading = circular mean of the private cue (weight 2 if "fairly sure", else 1) and the visible social headings
    (flock neighbours 1 each, bee calls strength/10, ant marks their strength, broadcast headings 1 each); straight
    to the goal when it is visible. A flock without separation copies its neighbours' mean heading. Leader: circular mean of all reported cues (2 if fairly sure, else 1), or of
    the directions reported by birds that can see the goal. SIGNAL = 8 if fairly sure, else 3 (10 if visible).
Design variants
    hierarchy-limited: the same coordinator rules over the reports it is shown (three agents per decision).
    bee-stop: STOP = 1 when the inspected cavity is rated below the dance threshold, is occupied, or is rated below
    the scout's own best cavity; when the last trip brought nothing, or its rate (trip time) is worse than STOP_RATIO
    of the forager's own best; in migration, the called heading farthest from the bird's own estimate if that is more
    than STOP_ANGLE away and the bird is fairly sure or sees the goal.
    bee-ant: advertisement and mark strengths are both set by the rules above (SIGNAL and MARK); choices weigh each
    destination by advertisement strength / 10 plus mark level.
    flock-conditional: follow a neighbour (probability FLOCK_COPY) only when its own report beats the agent's own
    best (nest: rating; foraging: rate or trip time; migration: neighbours whose reported confidence exceeds the
    bird's own, CONFIDENCE = 10 if the goal is visible, 8 if fairly sure, else 3).
Iterated designs (targeted missions)
    bee-rel: as the bee, with each advertised strength weighted by its sender's record, 2 x (confirmed + 1) /
    (checked + 2), when choosing what to follow.
    ant-noentry: AVOID = 1 under the bee-stop rule (nest: rated below the dance threshold or occupied; foraging:
    nothing brought back, or a rate worse than STOP_RATIO of the own best).
    flock-quorum: as flock-conditional (the quorum is applied by the environment).
    flock-reports, flock-onlybetter (exploratory split of flock-conditional): rules cannot read an instruction, so
    these agents act on what they are shown: flock-reports as flock-conditional, flock-onlybetter as flock.
    bee-ant-fast: as bee-ant (only the evaporation rate differs).
Reviewer-driven controls
    board: each agent applies the coordinator's rule to the shared board for itself. Nest: explore an unexplored
    direction with probability (unexplored directions / 8), otherwise inspect a cavity whose mean reported rating is
    at least the dance threshold, chosen in proportion to that mean. Foraging: epsilon exploration, else the best
    pooled rate (trails: the shortest pooled trip time; an untimed path with probability BOARD_TRY). Migration: the
    leader's pooling of the reported cues together with the bird's own cue.
    hierarchy-perbird: the leader's pooled heading for every bird.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .common import COMPASS8, COMPASS16, ORGS, org_guide
from .nest import DISTRACTORS, DRAUGHT, DRYNESS, ENTRANCES, HEIGHTS, POSITIONS, VOLUMES, WEIGHTS, attr_score

DANCE_THRESHOLD = 6.0      # nest: advertise, recommend and re-inspect only cavities rated at least this
COMMIT_RATING = 7.0        # nest coordinator: commit when the top cavity's mean rating reaches this ...
COMMIT_REPORTS = 2         # ... over at least this many reports
FLOCK_COPY = 0.7           # flock: probability of moving to a better neighbour choice
SIGNAL_K = 0.2             # forage bee/ant: attractiveness of an unsignalled destination (signal units: 1 = one
                           # full-strength advertisement / mark)
TIME_BETA = 2.0            # forage bee/ant: weight of the agent's own estimate in the choice
EPSILON = 0.1              # forage: exploration probability
LOAD_SCALE = 10.0          # forage: signal = 10 x last load on patches ...
TRAIL_Q = 100.0            # ... and Q x load / trip ticks on trails (ant-system deposit Q/L, profitability dance)
SIGNAL_SURE, SIGNAL_UNSURE, SIGNAL_SEEN = 8.0, 3.0, 10.0
STOP_RATIO = 0.75          # bee-stop, foraging: stop-signal a destination worse than this share of the own best
STOP_ANGLE = 90.0          # bee-stop, migration: stop-signal a called heading this far from the own estimate
BOARD_TRY = 0.2            # board, trails: probability of walking a path nobody has timed yet

ATTR_VALUES = {"volume": VOLUMES, "entrance": ENTRANCES, "position": POSITIONS, "height": HEIGHTS,
               "dryness": DRYNESS, "draught": DRAUGHT}
PRIOR_SCORE = {k: sum(attr_score(k, v) for v in vs) / len(vs) for k, vs in ATTR_VALUES.items()}


class ParseError(ValueError):
    pass


# ----------------------------------------------------------------------------- shared helpers
_GUIDES = {}
for _o in ORGS.values():
    _GUIDES.setdefault(org_guide(_o), (_o.kind, _o.separation if _o.kind == "flock" else True))


_ORG_BY_GUIDE = {}
for _o in ORGS.values():
    _ORG_BY_GUIDE.setdefault(org_guide(_o), _o)


def org_of(system: str):
    """(kind, separation) of the organization whose guide text is in the system message, or None."""
    hits = sorted(((len(t), v) for t, v in _GUIDES.items() if t in system), reverse=True)
    return hits[0][1] if hits else None


def org_named(system: str):
    """The organization (Org) whose guide text is the longest one contained in the system message, or None. Designs
    that share a guide (an intact design and its knockouts) give the first one registered."""
    hits = sorted(((len(t), t) for t in _ORG_BY_GUIDE if t in system), reverse=True)
    return _ORG_BY_GUIDE[hits[0][1]] if hits else None


def deg16(name: str) -> float:
    return COMPASS16.index(name) * 22.5


def heading_option(deg: float) -> int:
    """Option number (1-16) of the compass point nearest to a heading."""
    return int(round((deg % 360) / 22.5)) % 16 + 1


def circmean(pairs) -> float | None:
    """Weighted circular mean in compass degrees of (heading, weight) pairs; None when they cancel out."""
    x = sum(w * math.sin(math.radians(h)) for h, w in pairs)
    y = sum(w * math.cos(math.radians(h)) for h, w in pairs)
    if math.hypot(x, y) < 1e-9:
        return None
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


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


def largest_remainder(n: int, weights: list) -> list:
    tot = sum(weights)
    quotas = [n * w / tot for w in weights]
    counts = [int(q) for q in quotas]
    order = sorted(range(len(weights)), key=lambda i: (-(quotas[i] - counts[i]), i))
    for i in order[: n - sum(counts)]:
        counts[i] += 1
    return counts


class Opt:
    """One parsed option: number, kind, the place it names (where), a number it carries (value) and a direction."""
    __slots__ = ("n", "kind", "where", "value", "dir", "label")

    def __init__(self, n, kind, where=None, value=None, dir=None, label=""):
        self.n, self.kind, self.where, self.value, self.dir, self.label = n, kind, where, value, dir, label

    def __repr__(self):
        return f"Opt({self.n}, {self.kind}, {self.where!r}, {self.value})"


def options_block(prompt: str) -> list:
    """(number, label) pairs of the numbered 'Options:' list."""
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


def classify(n: int, label: str, table: list) -> Opt:
    for kind, rx, conv in table:
        m = rx.match(label)
        if m:
            return conv(n, kind, m, label)
    raise ParseError(f"unknown option {label!r}")


def check_n(opts: list, d):
    if len(opts) != d.n_options:
        raise ParseError(f"{len(opts)} options parsed, {d.n_options} offered")


def section(prompt: str, header: str) -> list:
    """Lines starting with '- ' that directly follow a header line."""
    if header not in prompt:
        return []
    out = []
    for line in prompt.split(header, 1)[1].split("\n")[1:]:
        if not line.startswith("- "):
            break
        out.append(line)
    return out


SIGNAL_BLOCKS = {"bee": ("Advertisements you watched at the nest:", "You watched no advertisements", "- an advertisement for "),
                 "ant": ("Marks you can sense from the nest:", "You sense no marks.", "- marks toward ")}


def signal_block(prompt: str, kind: str, where_rx: str, prefix: str = "") -> dict:
    """{place: strength} of the colony signals shown before the options (bee: advertisement strength 0-10; ant: mark
    level). Accepts both 'strength 7 of 10' (nest) and '7 of 10 strength' / 'mark strength 1.5' (forage)."""
    head, empty, lead = SIGNAL_BLOCKS[kind]
    if head not in prompt:
        if empty not in prompt:
            raise ParseError(f"no {kind} signal block")
        return {}
    lines = section(prompt, head)
    if not lines:
        raise ParseError("empty signal block")
    rx = re.compile(rf"^{re.escape(lead + prefix)}({where_rx}): "
                    rf"(?:(?:mark )?strength ({_NUM})(?: of 10)?|({_NUM}) of 10 strength)(?:{RECORD_RX})?$")
    out = {}
    for ln in lines:
        m = rx.match(ln)
        if not m:
            raise ParseError(f"signal line {ln!r}")
        out[m.group(1)] = max(out.get(m.group(1), 0.0), float(m.group(2) or m.group(3)))
    return out


RECORD_RX = (r"; (?:followers confirmed this sender's earlier advertisements (\d+) of (\d+) times|"
             r"this sender has no record yet)")


def signal_records(prompt: str) -> dict:
    """bee-rel: {place: sender weight 2 x (confirmed + 1) / (checked + 2)} of the advertisements shown."""
    out = {}
    for ln in section(prompt, SIGNAL_BLOCKS["bee"][0]):
        m = re.match(rf"^- an advertisement for the cavity ({_W}): strength {_NUM} of 10{RECORD_RX}$", ln)
        if not m:
            raise ParseError(f"advertisement without a record {ln!r}")
        c, n = (int(m.group(2)), int(m.group(3))) if m.group(2) else (0, 0)
        out[m.group(1)] = 2.0 * (c + 1) / (n + 2)
    return out


def combined_signals(prompt: str, opts: list, where_rx: str, prefix: str = "") -> dict:
    """Bee-ant: {place: advertisement strength / 10 + mark level}, both blocks checked against the follow options."""
    bee, ant = signal_block(prompt, "bee", where_rx, prefix), signal_block(prompt, "ant", where_rx, prefix)
    check_follow(opts, bee, "bee")
    check_follow(opts, ant, "ant")
    return {w: bee.get(w, 0.0) / 10.0 + ant.get(w, 0.0) for w in sorted(set(bee) | set(ant))}


def check_follow(opts: list, sig: dict, kind: str):
    """Every follow option must repeat a line of the signal block (same place, same strength)."""
    k = "advert" if kind == "bee" else "mark"
    for o in opts:
        if o.kind == k and (o.where not in sig or abs(sig[o.where] - o.value) > 1e-9):
            raise ParseError(f"follow option {o.label!r} disagrees with the signal block {sig}")


# ----------------------------------------------------------------------------- nest-site selection
_W = r"to the [a-z-]+, about \d+ units from the nest"         # Site.where
_NUM = r"\d+(?:\.\d+)?"


def _dir8(where: str) -> str:
    m = re.match(r"(?:the patch )?to the ([a-z-]+),", where)
    if not m or m.group(1) not in COMPASS8:
        raise ParseError(f"direction in {where!r}")
    return m.group(1)


def _site(n, kind, m, label):
    return Opt(n, kind, m.group(1), float(m.group(2)) if m.lastindex and m.lastindex >= 2 else None,
               _dir8(m.group(1)), label)


def _explore8(n, kind, m, label):
    if m.group(1) not in COMPASS8:
        raise ParseError(f"direction {m.group(1)!r}")
    return Opt(n, kind, dir=m.group(1), label=label)


NEST_OPTIONS = [
    ("explore", re.compile(r"^Explore to the ([a-z-]+) for unknown cavities$"), _explore8),
    ("visit", re.compile(rf"^Re-inspect the cavity ({_W}) \(your last rating (\d+)/10, round \d+\)$"), _site),
    ("advert", re.compile(rf"^Follow an advertisement for the cavity ({_W}) \((\d+) of 10 strength\)$"), _site),
    ("mark", re.compile(rf"^Follow the marks toward the cavity ({_W}) \(mark strength (\d+(?:\.\d+)?)\)$"), _site),
    ("neighbour", re.compile(rf"^Go where neighbour \d+ prefers: the cavity ({_W}) \(they rate it (\d+)/10\)$"), _site),
    ("discussed", re.compile(rf"^Inspect the cavity ({_W}) that others discussed$"), _site),
    ("board", re.compile(rf"^Inspect the cavity ({_W}) reported on the board$"), _site),
    ("cavity", re.compile(rf"^Inspect the cavity ({_W})$"), _site),
    ("stay", re.compile(r"^Stay at the nest this round$"), lambda n, k, m, lab: Opt(n, k, label=lab)),
]

# One rule per phrasing in nest.describe(); a sentence yields at most one attribute. The bucket phrasing must come
# before any '<n> litres' rule because it ends in '(a bucket holds 10 litres)'.
ATTR_RULES = [
    ("volume", r"about (\d+(?:\.\d+)?) buckets of water", lambda s: int(round(float(s) * 10))),
    ("volume", r"(?:holds roughly|space at about) (\d+) litres", int),
    ("entrance", r"about (\d+) square centimetres", int),
    ("position", r"(?:entrance sits near|light enters through an opening at) the (bottom|middle|top) of the", str),
    ("height", r"(?:about (\d+(?:\.\d+)?) metres above the ground|ground is about (\d+(?:\.\d+)?) metres below)", float),
    ("dryness", r"the inner walls are (slightly damp|dry|wet)\.", str),
    ("dryness", r"the wood inside is dry and sound", "dry"),
    ("dryness", r"the wood inside feels a little damp", "slightly damp"),
    ("dryness", r"water has pooled at the bottom; the walls are wet", "wet"),
    ("draught", r"walls are tight and still|you feel no draught inside", "sealed"),
    ("draught", r"a few thin cracks let in some light|faint draught through small cracks", "small cracks"),
    ("draught", r"wind whistles through wide cracks|the cavity is draughty", "draughty"),
]
_ATTR_RX = [(a, re.compile(rx, re.I), conv) for a, rx, conv in ATTR_RULES]
_DISTRACTORS = {s.lower() for s in DISTRACTORS}


def parse_attributes(text: str):
    """Attributes named in a visit description, and the sentences that were neither attributes nor distractors."""
    attrs, unknown = {}, []
    for sent in re.split(r"(?<=\.)\s+(?=[A-Z])", text.strip()):
        if not sent:
            continue
        if sent.lower() in _DISTRACTORS:
            continue
        for name, rx, conv in _ATTR_RX:
            m = rx.search(sent)
            if m:
                val = conv(next(g for g in m.groups() if g is not None)) if callable(conv) else conv
                if name in attrs or val not in ATTR_VALUES[name]:
                    unknown.append(sent)
                else:
                    attrs[name] = val
                break
        else:
            unknown.append(sent)
    return attrs, unknown


def rate_cavity(attrs: dict) -> float:
    """0-10 expected quality: seen attributes at their score, unseen ones at the prior mean score."""
    return 10.0 * sum(w * (attr_score(k, attrs[k]) if k in attrs else PRIOR_SCORE[k]) for k, w in WEIGHTS.items())


def nest_visit(d, rng, kind):
    p = d.prompt
    lines = p.split("\n")
    idx = next((i for i, ln in enumerate(lines) if re.search(rf"You reached the cavity {_W}\.$", ln)), None)
    if idx is None or idx + 1 >= len(lines):
        raise ParseError("visit header")
    seen = lines[idx + 1]
    m = re.match(r"^You followed an advertisement of strength (\d+(?:\.\d+)?) of 10 to this cavity", seen)
    if seen.startswith("Wasps have moved into this cavity"):
        rating, rule = 0.0, "occupied"
    elif m:
        rating, rule = float(m.group(1)), "advertised-strength"
    else:
        attrs, unknown = parse_attributes(seen)
        if not attrs or unknown:
            raise ParseError(f"visit description {seen!r} (unparsed: {unknown})")
        rating, rule = rate_cavity(attrs), "preference-function:" + ",".join(sorted(attrs))
    rating = round(max(0.0, min(10.0, rating)), 2)
    out = {"decision": 1, "rating": rating, "rule": rule}
    if "SIGNAL" in d.fields:
        out["signal"] = rating if rating >= DANCE_THRESHOLD else 0.0
    if "MARK" in d.fields:
        out["mark"] = rating if rating >= DANCE_THRESHOLD else 0.0
    if "STOP" in d.fields:
        out["stop"] = nest_stop(p, rating, rule == "occupied")
    if "AVOID" in d.fields:
        if not re.search(r"^Marks toward this cavity had strength \d+(?:\.\d+)? at the nest\.$", p, re.M):
            raise ParseError("no-entry asked without the marks line")
        out["avoid"] = 1.0 if (rule == "occupied" or rating < DANCE_THRESHOLD) else 0.0
    if d.want_message:
        out["message"] = (f"I rate it {rating:.1f}/10; " + ("worth inspecting." if rating >= DANCE_THRESHOLD
                                                             else "not recommended."))
    return out


def nest_stop(prompt: str, rating: float, occupied: bool) -> float:
    """Stop signal against an advertised cavity just inspected: poor, occupied, or below the scout's own best."""
    if not re.search(r"^At the nest you watched an advertisement for this cavity \(strength \d+ of 10\)\.$", prompt, re.M):
        raise ParseError("stop asked without the advertisement line")
    other = re.search(rf"^Your own best cavity so far: the cavity {_W} \((\d+)/10\)\.$", prompt, re.M)
    if not other and not re.search(r"^(?:Before this visit your own best cavity was this one \(\d+/10\)|"
                                   r"You have no cavity of your own that you rate well yet)\.$", prompt, re.M):
        raise ParseError("stop asked without the own-best line")
    worse = other is not None and rating < float(other.group(1))
    return 1.0 if (occupied or rating < DANCE_THRESHOLD or worse) else 0.0


def nest_choice(d, rng, kind, sep=True):
    opts = [classify(n, lab, NEST_OPTIONS) for n, lab in options_block(d.prompt)]
    check_n(opts, d)
    m = re.search(rf"^Your current preference: the cavity ({_W}) \((\d+)/10\)\.$", d.prompt, re.M)
    own = float(m.group(2)) if m else 0.0
    choice, rule = None, ""
    if kind in ("bee", "ant"):
        sig = signal_block(d.prompt, kind, _W, "the cavity ")
        check_follow(opts, sig, kind)
        if kind == "bee" and "this sender" in d.prompt:      # bee-rel: weight each advertisement by its sender
            rec = signal_records(d.prompt)
            sig = {w: v * rec[w] for w, v in sig.items()}
        cands = []
        for where, v in sig.items():                     # unknown cavity: follow option; known one: re-inspect
            o = next((o for o in opts if o.where == where and o.kind in ("advert", "mark", "visit")), None)
            if o is None:
                raise ParseError(f"signalled cavity {where!r} has no option")
            cands.append((o, v))
        choice = pick_proportional(cands, 10.0 if kind == "bee" else 1.0, rng)
        rule = "follow-advert" if kind == "bee" else "follow-mark"
    elif kind == "beeant":
        sig = combined_signals(d.prompt, opts, _W, "the cavity ")
        cands = []
        for where, v in sig.items():
            o = next((o for o in opts if o.where == where and o.kind in ("advert", "mark", "visit")), None)
            if o is None:
                raise ParseError(f"signalled cavity {where!r} has no option")
            cands.append((o, v))
        choice, rule = pick_proportional(cands, 1.0, rng), "follow-signals"
    elif kind == "flock":
        lines = section(d.prompt, "What your neighbours currently prefer:")
        prefs = []
        for ln in lines:
            mm = re.match(rf"^- neighbour \d+: prefers the cavity ({_W}), rated (\d+)/10$", ln)
            if mm:
                prefs.append((mm.group(1), float(mm.group(2))))
            elif not re.match(r"^- neighbour \d+: has no preference yet$", ln):
                raise ParseError(f"neighbour line {ln!r}")
        if sep:                     # keep own judgement: only a neighbour that rates its cavity above our own
            better = [x for x in prefs if x[1] > own]
            target = max(better, key=lambda x: x[1])[0] if better else None
        else:                       # no separation: the preference most neighbours hold, ties by rating
            counts = Counter(w for w, _ in prefs)
            target = max(prefs, key=lambda x: (counts[x[0]], x[1]))[0] if prefs else None
        if target is not None and rng.random() < FLOCK_COPY:
            choice = next((o for o in opts if o.where == target and o.kind in ("neighbour", "visit")), None)
            if choice is None:
                raise ParseError(f"no option for neighbour cavity {target!r}")
        rule = "follow-neighbour" if sep else "copy-neighbours"
    elif kind == "board":
        stats = nest_board(d.prompt)
        lost = {w for w, st in stats.items() if st["last_min"] < 1}
        good = [(sum(st["ratings"]) / len(st["ratings"]), w) for w, st in stats.items() if w not in lost]
        good = [(m, w) for m, w in good if m >= DANCE_THRESHOLD]
        unexplored = [x for x in COMPASS8 if x not in {_dir8(w) for w in stats}]
        if good and rng.random() >= len(unexplored) / len(COMPASS8):
            target = weighted_choice([(w, m) for m, w in sorted(good, key=lambda x: (-x[0], x[1]))], rng)
            choice = next((o for o in opts if o.where == target and o.kind in ("board", "visit")), None)
            if choice is None:
                raise ParseError(f"no option for the board cavity {target!r}")
        rule = "board-pool"
    elif kind == "broadcast":
        reported = {}
        for ln in section(d.prompt, "Messages posted last round:"):
            mm = re.match(rf"^- scout \d+: about the cavity ({_W}): (.*)$", ln)
            if not mm:
                raise ParseError(f"message line {ln!r}")
            r = re.search(r"(\d+(?:\.\d+)?)\s*/\s*10", mm.group(2))
            if r:
                reported.setdefault(mm.group(1), []).append(float(r.group(1)))
        cands = []
        for o in opts:
            if o.kind == "discussed":
                rs = reported.get(o.where)
                score = sum(rs) / len(rs) if rs else DANCE_THRESHOLD     # discussed without a rating: worth a look
                if score >= DANCE_THRESHOLD:
                    cands.append((score, -o.n, o))
        if cands:
            choice = max(cands)[2]
        rule = "follow-discussed"
    if choice is None:
        visits = [o for o in opts if o.kind == "visit"]
        best = max(visits, key=lambda o: (o.value, -o.n)) if visits else None
        if best is not None and best.value >= DANCE_THRESHOLD:
            choice, rule = best, "re-inspect-best"
    if choice is None:
        explore = [o for o in opts if o.kind == "explore"]
        known = {o.dir for o in opts if o.where}
        fresh = [o for o in explore if o.dir not in known] or explore
        if not fresh:
            raise ParseError("no explore option")
        choice, rule = rng.choice(fresh), "explore"
    return {"decision": choice.n, "rule": rule}


def nest_board(prompt: str) -> dict:
    """{cavity: {"ratings": [...], "last": round, "last_min": lowest rating in that round}} from the board block."""
    head = "Reports on the shared board (every scout's inspections so far):\n"
    if head not in prompt:
        raise ParseError("no board block")
    block = prompt.split(head, 1)[1]
    lines = [ln for ln in block.split("\n") if ln.startswith("scout ")]
    if not lines and not block.startswith("none\n"):
        raise ParseError("board block")
    stats = {}
    for ln in lines:
        m = re.match(rf"^scout \d+ rated the cavity ({_W}) (\d+)/10 in round (\d+)$", ln)
        if not m:
            raise ParseError(f"board report {ln!r}")
        where, r, rnd = m.group(1), float(m.group(2)), int(m.group(3))
        st = stats.setdefault(where, {"ratings": [], "last": -1, "last_min": 10.0})
        st["ratings"].append(r)
        if rnd > st["last"]:
            st["last"], st["last_min"] = rnd, r
        elif rnd == st["last"]:
            st["last_min"] = min(st["last_min"], r)
    return stats


def nest_coordinator(d, rng):
    p = d.prompt
    head = "Options for every scout (the same numbers for all scouts):\n"
    if head not in p:
        raise ParseError("no shared option menu")
    menu = []
    for i, line in enumerate(p.split(head, 1)[1].split("\n\n", 1)[0].split("\n"), 1):
        m = re.match(r"^(\d+)\. (.+)$", line)
        if not m or int(m.group(1)) != i:
            raise ParseError(f"menu line {line!r}")
        menu.append(classify(i, m.group(2), NEST_OPTIONS))
    ids = [int(x) for x in re.findall(r"^SCOUT (\d+): <option number>$", p, re.M)]
    if not ids:
        raise ParseError("no SCOUT lines")
    scouts = {aid: menu for aid in ids}
    if "Reports so far:\n" not in p:
        raise ParseError("no reports block")
    block = p.split("Reports so far:\n", 1)[1]
    rep_lines = [ln for ln in block.split("\n") if ln.startswith("scout ")]
    reports = []
    for ln in rep_lines:
        m = re.match(rf"^scout (\d+) rated the cavity ({_W}) (\d+)/10 in round (\d+)$", ln)
        if not m:
            raise ParseError(f"report {ln!r}")
        reports.append((int(m.group(1)), m.group(2), float(m.group(3)), int(m.group(4))))
    if not reports and not block.startswith("none\n"):
        raise ParseError("reports block")
    stats = {}
    for _, where, r, rnd in reports:
        st = stats.setdefault(where, {"ratings": [], "last": -1, "last_min": 10.0})
        st["ratings"].append(r)
        if rnd > st["last"]:
            st["last"], st["last_min"] = rnd, r
        elif rnd == st["last"]:
            st["last_min"] = min(st["last_min"], r)
    lost = {w for w, st in stats.items() if st["last_min"] < 1}          # latest inspection found it occupied
    good = sorted(((sum(st["ratings"]) / len(st["ratings"]), w) for w, st in stats.items() if w not in lost),
                  key=lambda x: (-x[0], x[1]))
    good = [(m, w) for m, w in good if m >= DANCE_THRESHOLD]
    known_dirs = {_dir8(w) for w in stats}
    unexplored = [x for x in COMPASS8 if x not in known_dirs]
    ids = list(scouts)                 # prompt order; the first line is the list COMMIT refers to
    n = len(ids)
    slots = []
    if good:
        n_explore = min(n - 1, round(n * len(unexplored) / len(COMPASS8)))
        counts = largest_remainder(n - n_explore, [m for m, _ in good])
        slots = [w for (_, w), c in zip(good, counts) for _ in range(c)]       # best cavity first
    dirs = list(unexplored or COMPASS8)
    rng.shuffle(dirs)
    out = {"decision": 1, "rule": f"assess {len(slots)}, explore {n - len(slots)}"}
    for i, aid in enumerate(ids):
        opts = scouts[aid]
        if i < len(slots):
            where = slots[i]
            o = next((o for o in opts if o.kind == "cavity" and o.where == where), None)
            o = o or next((o for o in opts if o.kind == "explore" and o.dir == _dir8(where)), None)
        else:
            o = next((o for o in opts if o.kind == "explore" and o.dir == dirs[(i - len(slots)) % len(dirs)]), None)
        if o is None:
            raise ParseError(f"no option to carry out the assignment of scout {aid}")
        out[f"scout{aid}"] = o.n
    commit = 0
    if good and re.search(r"^COMMIT: <option number of a cavity", p, re.M):
        mtop, wtop = good[0]
        if mtop >= COMMIT_RATING and len(stats[wtop]["ratings"]) >= COMMIT_REPORTS:
            o = next((o for o in menu if o.kind == "cavity" and o.where == wtop), None)
            commit = o.n if o is not None else 0
    out["commit"] = commit
    return out


# ----------------------------------------------------------------------------- foraging and trails
_PW = r"the patch to the [a-z-]+, about \d+ units from the nest"
_RW = r"the (?:path|new gap) [a-z ]+?"
_FW = rf"(?:{_PW}|{_RW})"
def _fdist(where: str):
    m = re.search(r"about (\d+) units from the nest", where)
    return float(m.group(1)) if m else None


def _f(n, kind, m, label, value=None):
    where = m.group(1) if m.lastindex else None
    o = Opt(n, kind, where, value, label=label)
    if where and where.startswith("the patch"):
        o.dir = _dir8(where)
    return o


def _fknown(n, kind, m, label):
    o = _f(n, kind, m, label, float(m.group(2)))      # value = last load
    o.label = m.group(4)                              # the note: plenty left / getting sparse / exhausted
    if "exhausted" in o.label:
        o.value = 0.0
    return o


def _froute(n, kind, m, label):
    t = m.group(2)
    return _f(n, kind, m, label, float(t) if t and t.isdigit() else None)   # value = trip time (None = untried)


FORAGE_OPTIONS = [
    ("explore", re.compile(r"^Explore to the ([a-z-]+)$"), _explore8),
    ("known", re.compile(rf"^Return to ({_PW}) \(you collected ({_NUM}) at tick (\d+); (.*)\)$"), _fknown),
    ("route", re.compile(rf"^Take ({_RW})(?: \((?:your last trip there took (.+) ticks|you found it while searching "
                         r"and have not walked it yet)\))?$"), _froute),
    ("search", re.compile(r"^Search for another way to the food \(takes time; may find nothing\)$"), _f),
    ("advert", re.compile(rf"^Follow an advertisement for ({_FW}) \((\d+) of 10 strength\)$"),
     lambda n, k, m, lab: _f(n, k, m, lab, float(m.group(2)))),
    ("mark", re.compile(rf"^Follow the marks to ({_FW}) \(mark strength ({_NUM})\)$"),
     lambda n, k, m, lab: _f(n, k, m, lab, float(m.group(2)))),
    ("neighbour", re.compile(rf"^Go with neighbour \d+ to ({_FW})(?: \(they last brought back ({_NUM})\))?$"),
     lambda n, k, m, lab: _f(n, k, m, lab, float(m.group(2)) if m.group(2) else None)),
    ("nreport", re.compile(rf"^Go with neighbour \d+ to ({_FW}) \(((?:it brought back {_NUM} from there at tick \d+)|"
                           r"(?:its last trip there took \d+ ticks)|(?:it has not been there before)|"
                           r"(?:it found it while searching and has not walked it yet))\)$"), _f),
    ("discussed", re.compile(rf"^Go to ({_FW}), as discussed in the messages$"), _f),
    ("board", re.compile(rf"^Go to ({_FW}) \(reported on the board\)$"), _f),
    ("goto", re.compile(rf"^Go to ({_FW})$"), _f),
    ("rest", re.compile(r"^Rest at the nest for a short while$"), _f),
]


def _rate(load: float, where: str) -> float:
    """Expected food per unit time: load over the round-trip distance (time is proportional to distance)."""
    dd = _fdist(where)
    return load / (2.0 * max(1.0, dd)) if dd is not None else 0.0


def signal_weighted(opts: list, sig: dict, kind: str, trail: bool, rng):
    """Recruitment / ant-colony-optimization choice over the known and the signalled destinations:
    P(i) ~ (signal_i / scale + K) x eta_i^beta, eta_i = own estimate relative to the agent's best (trail: best trip
    time / trip time; patch: rate / best rate), 1 when the agent has no estimate of its own."""
    scale = 10.0 if kind == "bee" else 1.0          # bee-ant: the combined signals are already in these units
    follow = {"bee": ("advert",), "ant": ("mark",), "beeant": ("advert", "mark")}[kind]
    cands = []
    if trail:
        times = [o.value for o in opts if o.kind == "route" and o.value]
        best = min(times) if times else None
        for o in opts:
            if o.kind == "route" or o.kind in follow:
                t = o.value if o.kind == "route" else None
                eta = (best / t) ** TIME_BETA if (t and best) else 1.0
                cands.append((o, (sig.get(o.where, 0.0) / scale + SIGNAL_K) * eta))
    else:
        rates = {o.n: _rate(o.value, o.where) for o in opts if o.kind == "known"}
        best = max(rates.values(), default=0.0)
        for o in opts:
            if o.kind == "known":
                eta = (rates[o.n] / best) ** TIME_BETA if best > 0 else 0.0
            elif o.kind in follow:
                eta = 1.0
            else:
                continue
            cands.append((o, (sig.get(o.where, 0.0) / scale + SIGNAL_K) * eta))
    return weighted_choice(cands, rng)


def forage_neighbours(prompt: str) -> list:
    """Places the flock neighbours are heading for ('Your neighbours:' block; None = at the nest)."""
    out = []
    for ln in section(prompt, "Your neighbours:"):
        m = re.match(rf"^- neighbour \d+: (?:heading for ({_FW})|exploring to the [a-z-]+|at the nest)(?:, last load {_NUM})?$", ln)
        if not m:
            raise ParseError(f"neighbour line {ln!r}")
        out.append(m.group(1))
    return out


NREPORT_RX = re.compile(rf"^- neighbour \d+: (?:heading for ({_FW}); (?:it brought back ({_NUM}) from there at tick \d+|"
                        r"its last trip there took (\d+) ticks|it has not been there before|"
                        r"it found it while searching and has not walked it yet)|exploring to the [a-z-]+; nothing to "
                        r"report yet|at the nest)$")


def forage_reports(prompt: str) -> list:
    """Conditional flock: (place, load or None, trip ticks or None) that each neighbour reports about its destination."""
    head = "Your neighbours and what each reports about where it is going:"
    if head not in prompt:
        raise ParseError("no neighbour reports block")
    out = []
    for ln in section(prompt, head):
        m = NREPORT_RX.match(ln)
        if not m:
            raise ParseError(f"neighbour report {ln!r}")
        if m.group(1):
            out.append((m.group(1), float(m.group(2)) if m.group(2) else None, float(m.group(3)) if m.group(3) else None))
    return out


def forage_stop(last: str, opts: list, trail: bool) -> float:
    """Stop signal against the advertised destination of the last trip: nothing brought back, or worse than
    STOP_RATIO of the forager's own best (rate on patches, trip time on trails)."""
    m = re.match(rf"^({_FW})\. (?:You saw .*?\. )?You brought back ({_NUM}) units; (.*)\.$", last)
    if not m:
        raise ParseError(f"stop asked after the trip {last!r}")
    where, load, note = m.group(1), float(m.group(2)), m.group(3)
    if load <= 0 or "exhausted" in note:
        return 1.0
    if trail:
        tm = re.search(r"the round trip took (\d+) ticks", note)
        times = [o.value for o in opts if o.kind == "route" and o.value]
        return 1.0 if tm and times and float(tm.group(1)) * STOP_RATIO > min(times) else 0.0
    rates = [_rate(o.value, o.where) for o in opts if o.kind == "known"]
    return 1.0 if rates and _rate(load, where) < STOP_RATIO * max(rates) else 0.0


def _forage_explore(opts, rng, trail: bool):
    """The epsilon move: a random direction, or on trails a uniformly random action (any route or a search)."""
    if trail:
        pool = [o for o in opts if o.kind in ("route", "search")]
    else:
        pool = [o for o in opts if o.kind == "explore"]
    if not pool:
        raise ParseError("no exploration option")
    return rng.choice(pool)


def forage_messages(prompt: str) -> dict:
    """{where: (tick, load or None, trip time or None, exhausted)} from the broadcast messages (latest per place)."""
    out = {}
    for ln in section(prompt, "Recent messages:"):
        m = re.match(rf"^- agent \d+ \(tick (\d+)\): ({_FW}): (.*)$", ln)
        if not m:
            raise ParseError(f"message line {ln!r}")
        t, where, text = int(m.group(1)), m.group(2), m.group(3)
        load = re.search(rf"brought back ({_NUM})", text)
        dur = re.search(r"took (\d+) ticks", text)
        rec = (t, float(load.group(1)) if load else None, float(dur.group(1)) if dur else None, "exhausted" in text)
        if where not in out or t >= out[where][0]:
            out[where] = rec
    return out


def forage_agent(d, rng, kind, sep=True, cond=False):
    p = d.prompt
    opts = [classify(n, lab, FORAGE_OPTIONS) for n, lab in options_block(p)]
    check_n(opts, d)
    trail = any(o.kind in ("route", "search") for o in opts)
    m = re.search(r"^Your last trip: (.*)$", p, re.M)
    last = m.group(1) if m else ""
    lm = re.search(rf"You brought back ({_NUM}) units; (.*)\.$", last)
    load = float(lm.group(1)) if lm else None
    out = {}
    if "SIGNAL" in d.fields:
        tm = re.search(r"the round trip took (\d+) ticks", last)
        if load is None:
            out["signal"] = 0.0
        elif trail and tm:
            out["signal"] = round(min(10.0, TRAIL_Q * load / float(tm.group(1))), 2)
        else:
            out["signal"] = round(min(10.0, LOAD_SCALE * load), 2)
    if "MARK" in d.fields:
        out["mark"] = out["signal"]
    if "STOP" in d.fields:
        out["stop"] = forage_stop(last, opts, trail)
    if "AVOID" in d.fields:
        out["avoid"] = forage_stop(last, opts, trail)
    if d.want_message:
        out["message"] = f"brought back {load:.2f} units; {lm.group(2)}" if lm else "nothing to report"
    msgs = forage_messages(p) if kind == "broadcast" else {}
    if kind == "board":
        return {**out, **forage_board_choice(p, opts, trail, rng)}
    sig = signal_block(p, kind, _FW) if kind in ("bee", "ant") else {}
    if sig:
        check_follow(opts, sig, kind)
    if kind == "beeant":
        sig = combined_signals(p, opts, _FW)

    choice, rule = None, ""
    found = re.match(rf"^you found ({_RW})\.$", last)
    if trail and found:                                  # walk the route just found while searching
        choice = next((o for o in opts if o.kind == "route" and o.where == found.group(1)), None)
        rule = "walk-found-route"
    if choice is None and rng.random() < EPSILON:
        choice, rule = _forage_explore(opts, rng, trail), "explore"
    if choice is None and kind in ("bee", "ant", "beeant"):
        choice, rule = signal_weighted(opts, sig, kind, trail, rng), "signal-weighted"
    if choice is None and kind == "flock" and cond:          # conditional: a neighbour's own report beats our best
        reps = forage_reports(p)
        if trail:
            own = [o.value for o in opts if o.kind == "route" and o.value]
            better = [(t, w) for w, _, t in reps if t is not None and (not own or t < min(own))]
            target = min(better)[1] if better else None
        else:
            own = max([_rate(o.value, o.where) for o in opts if o.kind == "known"] or [0.0])
            better = [(_rate(y, w), w) for w, y, _ in reps if y is not None and _rate(y, w) > own]
            target = max(better, key=lambda x: (x[0], x[1]))[1] if better else None
        if target is not None and rng.random() < FLOCK_COPY:
            choice = next((o for o in opts if o.where == target and o.kind in ("route", "known", "nreport")), None)
            if choice is None:
                raise ParseError(f"no option for the reported destination {target!r}")
            rule = "follow-better-report"
    if choice is None and kind == "flock" and not sep:       # no separation: go where most neighbours head
        heading = [w for w in forage_neighbours(p) if w]
        if heading and rng.random() < FLOCK_COPY:
            counts = Counter(heading)
            target = max(heading, key=lambda w: counts[w])
            choice = next((o for o in opts if o.where == target and o.kind in ("route", "known", "neighbour")), None)
            if choice is None:
                raise ParseError(f"no option for the neighbours' destination {target!r}")
            rule = "copy-neighbours"
    if trail:
        if choice is None and kind == "flock" and sep:
            nb = [o for o in opts if o.kind == "neighbour"]       # a neighbour on a route this agent does not know
            if nb and rng.random() < FLOCK_COPY:
                choice, rule = rng.choice(nb), "follow-neighbour"
        if choice is None:
            mine = re.match(rf"^({_RW})\. You brought back", last)
            times = []
            for o in opts:
                t = o.value if o.kind == "route" else None
                # broadcast: a trip time in the (at most 8 ticks old) messages is newer than the agent's own,
                # except on the route it has just walked
                if o.kind in ("route", "discussed") and o.where in msgs and msgs[o.where][2] is not None \
                        and not (mine and mine.group(1) == o.where):
                    t = msgs[o.where][2]
                if t is not None:
                    times.append((t, o.n, o))
            if times:
                choice, rule = min(times)[2], "shortest-trip"
            else:
                untried = [o for o in opts if o.kind == "route" and o.value is None]
                choice, rule = (rng.choice(untried), "try-route") if untried else (_forage_explore(opts, rng, True), "explore")
    else:
        own = [(_rate(o.value, o.where), o) for o in opts if o.kind == "known"]
        own_best = max([r for r, _ in own] or [0.0])
        if choice is None and kind == "flock" and sep:
            nb = [(_rate(o.value, o.where), o) for o in opts if o.kind == "neighbour" and o.value is not None]
            nb = [x for x in nb if x[0] > own_best]
            if nb and rng.random() < FLOCK_COPY:
                choice, rule = max(nb, key=lambda x: (x[0], -x[1].n))[1], "follow-neighbour"
        if choice is None:
            cands = []
            for r, o in own:                                      # the agent's own last loads ...
                if o.where in msgs and msgs[o.where][0] > _known_tick(o) and msgs[o.where][1] is not None:
                    tk, ld, _, ex = msgs[o.where]                 # ... unless a newer message reports on the place
                    r = 0.0 if ex else _rate(ld, o.where)
                cands.append((r, o))
            for o in opts:                                        # broadcast: loads reported in the messages
                if o.kind == "discussed" and o.where in msgs and msgs[o.where][1] is not None:
                    tk, ld, _, ex = msgs[o.where]
                    cands.append((0.0 if ex else _rate(ld, o.where), o))
            cands = [x for x in cands if x[0] > 0]
            if cands:
                choice, rule = max(cands, key=lambda x: (x[0], -x[1].n))[1], "best-rate"
            else:
                choice, rule = _forage_explore(opts, rng, False), "explore"
    out["decision"] = choice.n
    out["rule"] = rule
    return out


def forage_board(prompt: str, trail: bool) -> dict:
    """{where: (tick, value)} pooled from the board, as the coordinator pools its reports (value: food per distance
    on patches, 0 when exhausted; trip ticks on trails)."""
    head = "Reports on the shared board:\n"
    if head not in prompt:
        raise ParseError("no board block")
    block = prompt.split(head, 1)[1].split("\nOptions:\n", 1)[0]
    pooled = {}
    for ln in block.split("\n"):
        if not ln.startswith("agent "):
            continue
        if trail:
            if re.match(rf"^agent \d+ at tick \d+: found ({_RW}) while searching, not yet walked$", ln):
                continue
            m = re.match(rf"^agent \d+ at tick (\d+): ({_RW}), round trip took (\d+) ticks$", ln)
            if not m:
                raise ParseError(f"board report {ln!r}")
            t, where, val = int(m.group(1)), m.group(2), float(m.group(3))
        else:
            m = re.match(rf"^agent \d+ at tick (\d+): ({_PW}) -> ({_NUM}) \((.*)\)$", ln)
            if not m:
                raise ParseError(f"board report {ln!r}")
            t, where, load, note = int(m.group(1)), m.group(2), float(m.group(3)), m.group(4)
            val = 0.0 if "exhausted" in note else _rate(load, where)
        if where not in pooled or t >= pooled[where][0]:
            pooled[where] = (t, val)
    return pooled


def forage_board_choice(prompt: str, opts: list, trail: bool, rng) -> dict:
    pooled = forage_board(prompt, trail)
    if rng.random() < EPSILON:
        return {"decision": _forage_explore(opts, rng, trail).n, "rule": "explore"}
    if trail:
        timed = [(pooled[o.where][1], o.n, o) for o in opts if o.kind in ("route", "board") and o.where in pooled]
        untimed = [o for o in opts if o.kind in ("route", "board") and o.where not in pooled]
        if untimed and (not timed or rng.random() < BOARD_TRY):
            return {"decision": rng.choice(untimed).n, "rule": "board-try"}
        if timed:
            return {"decision": min(timed)[2].n, "rule": "board-shortest"}
        return {"decision": _forage_explore(opts, rng, True).n, "rule": "explore"}
    best = sorted(((v, w) for w, (_, v) in pooled.items() if v > 0), key=lambda x: (-x[0], x[1]))
    if best:
        where = best[0][1]
        o = next((o for o in opts if o.where == where and o.kind in ("known", "board")), None)
        if o is not None:
            return {"decision": o.n, "rule": "board-best"}
    return {"decision": _forage_explore(opts, rng, False).n, "rule": "explore"}


def _known_tick(o: Opt) -> int:
    m = re.search(r"at tick (\d+);", o.label) if o.label else None
    return int(m.group(1)) if m else -1


def forage_coordinator(d, rng):
    p = d.prompt
    head = "Options for every idle agent (the same numbers for all agents):\n"
    if head not in p:
        raise ParseError("no shared option menu")
    menu = []
    for i, line in enumerate(p.split(head, 1)[1].split("\n\n", 1)[0].split("\n"), 1):
        m = re.match(r"^(\d+)\. (.+)$", line)
        if not m or int(m.group(1)) != i:
            raise ParseError(f"menu line {line!r}")
        menu.append(classify(i, m.group(2), FORAGE_OPTIONS))
    ids = [int(x) for x in re.findall(r"^AGENT (\d+): <option number>$", p, re.M)]
    if not ids:
        raise ParseError("no AGENT lines")
    agents = {aid: menu for aid in ids}
    rep_lines = [ln for ln in p.split("Reports:\n", 1)[-1].split("\n\n", 1)[0].split("\n") if ln.startswith("agent ")]
    pooled = {}                                               # where -> (tick, value)
    trail = any(o.kind in ("route", "search") for opts in agents.values() for o in opts)
    for ln in rep_lines:
        if trail:
            if re.match(rf"^agent \d+ at tick \d+: found ({_RW}) while searching, not yet walked$", ln):
                continue                                      # no trip time yet
            m = re.match(rf"^agent \d+ at tick (\d+): ({_RW}), round trip took (\d+) ticks$", ln)
            if not m:
                raise ParseError(f"report {ln!r}")
            t, where, val = int(m.group(1)), m.group(2), float(m.group(3))
        else:
            m = re.match(rf"^agent \d+ at tick (\d+): ({_PW}) -> ({_NUM}) \((.*)\)$", ln)
            if not m:
                raise ParseError(f"report {ln!r}")
            t, where, load, note = int(m.group(1)), m.group(2), float(m.group(3)), m.group(4)
            val = 0.0 if "exhausted" in note else _rate(load, where)
        if where not in pooled or t >= pooled[where][0]:
            pooled[where] = (t, val)
    out = {"decision": 1}
    rules = []
    tried_new = False
    for aid, opts in agents.items():
        if rng.random() < EPSILON:
            o, rule = _forage_explore(opts, rng, trail), "explore"
        elif trail:
            timed = [(pooled[o.where][1], o.n, o) for o in opts if o.kind == "route" and o.where in pooled]
            untimed = [o for o in opts if o.kind == "route" and o.where not in pooled]
            if timed and untimed and not tried_new:
                o, rule = untimed[0], "try-new-route"         # one agent walks a path nobody has timed yet
                tried_new = True
            elif timed:
                o, rule = min(timed)[2], "shortest-trip"
            else:
                untried = [o for o in opts if o.kind == "route"]
                o, rule = (rng.choice(untried), "try-route") if untried else (_forage_explore(opts, rng, True), "explore")
        else:
            best = sorted(((v, w) for w, (_, v) in pooled.items() if v > 0), key=lambda x: (-x[0], x[1]))
            o, rule = None, "best-rate"
            if best:
                where = best[0][1]
                o = next((o for o in opts if o.kind == "goto" and o.where == where), None)
                o = o or next((o for o in opts if o.kind == "explore" and o.dir == _dir8(where)), None)
            if o is None:
                o, rule = _forage_explore(opts, rng, False), "explore"
        out[f"agent{aid}"] = o.n
        rules.append(rule)
    out["rule"] = ",".join(sorted(set(rules)))
    return out


# ----------------------------------------------------------------------------- migration
_CUE = re.compile(r"Your sense of direction says the wintering grounds lie toward the ([a-z-]+); "
                  r"you are (fairly sure|unsure) of it\.")
_SEE = re.compile(r"You can now see the wintering grounds to the ([a-z-]+), about \d+ units away\.")


def _compass(name: str) -> float:
    if name not in COMPASS16:
        raise ParseError(f"compass point {name!r}")
    return deg16(name)


def _social_headings(prompt: str, kind: str) -> list:
    """(heading, weight) pairs of what this bird sees through its organization."""
    hs = []
    if kind == "flock":
        for ln in section(prompt, "The birds nearest to you:"):
            m = re.match(r"^- a bird (?:beside you|\d+ units to your [a-z-]+), (?:flying ([a-z-]+)|holding position)$", ln)
            if not m:
                raise ParseError(f"neighbour line {ln!r}")
            if m.group(1):
                hs.append((_compass(m.group(1)), 1.0))
    elif kind == "bee":
        for ln in section(prompt, "Calls you hear from other birds:"):
            m = re.match(r"^- a bird urges flying ([a-z-]+) \(strength (\d+) of 10\)$", ln)
            if not m:
                raise ParseError(f"call line {ln!r}")
            hs.append((_compass(m.group(1)), float(m.group(2)) / 10.0))
    elif kind == "ant":
        for ln in section(prompt, "Marks left nearby by birds that passed here point:"):
            m = re.match(rf"^- ([a-z-]+) \(strength ({_NUM})\)$", ln)
            if not m:
                raise ParseError(f"mark line {ln!r}")
            hs.append((_compass(m.group(1)), float(m.group(2))))
    elif kind == "broadcast" and "Messages from the group:\n" in prompt:
        body = prompt.split("Messages from the group:\n", 1)[1].split("\nChoose your heading", 1)[0]
        for ln in body.split("\n"):
            if not ln.startswith("- bird "):
                continue                                  # the env keeps only the last 1800 characters
            if not re.match(r"^- bird \d+: ", ln):
                raise ParseError(f"message line {ln!r}")
            m = re.search(r"\(flying ([a-z-]+)\)$", ln)
            if m:
                hs.append((_compass(m.group(1)), 1.0))
    return hs


HEADING_OPTIONS = [f"Fly {h}" for h in COMPASS16] + ["Hold position"]


def check_headings(d):
    if [lab for _, lab in options_block(d.prompt)] != HEADING_OPTIONS or d.n_options != len(HEADING_OPTIONS):
        raise ParseError("migration options are not the 16 compass headings and hold")


_CONF_LINE = re.compile(r"^- a bird (?:beside you|\d+ units to your [a-z-]+), (?:flying ([a-z-]+), and it reports "
                        r"confidence (\d+) of 10 in that heading|holding position)$")


def _confident_neighbours(prompt: str) -> list:
    """Conditional flock: (heading, reported confidence) of the neighbours that fly."""
    out = []
    for ln in section(prompt, "The birds nearest to you:"):
        m = _CONF_LINE.match(ln)
        if not m:
            raise ParseError(f"neighbour line {ln!r}")
        if m.group(1):
            out.append((_compass(m.group(1)), float(m.group(2))))
    return out


def migrate_stop(prompt: str, own: float, trusted: bool) -> float:
    """Bee-stop: the option number of the heard heading farthest from the bird's own estimate, when more than
    STOP_ANGLE away and the bird trusts its estimate; 0 otherwise."""
    calls = [h for h, _ in _social_headings(prompt, "bee")]
    if not calls:
        raise ParseError("stop asked without calls")
    if not trusted:
        return 0.0
    far = max(calls, key=lambda h: (min(abs(h - own) % 360, 360 - abs(h - own) % 360), -h))
    dev = min(abs(far - own) % 360, 360 - abs(far - own) % 360)
    return float(heading_option(far)) if dev > STOP_ANGLE else 0.0


def migrate_bird(d, rng, kind, sep=True, cond=False):
    p = d.prompt
    check_headings(d)
    see, cue = _SEE.search(p), _CUE.search(p)
    if see:
        h, rule, signal = _compass(see.group(1)), "goal-in-sight", SIGNAL_SEEN
        msg = f"I can see the wintering grounds to the {see.group(1)}."
        if cond:
            _confident_neighbours(p)                        # the block must still parse
    elif cue:
        sure = cue.group(2) == "fairly sure"
        own = (_compass(cue.group(1)), 2.0 if sure else 1.0)
        if kind == "board":                                 # the leader's pooling, own cue included
            cues, seen = board_cues(p)
            if seen:
                h = circmean(seen)
                out = {"decision": heading_option(h), "rule": "board-goal-in-sight"}
                return out
            social = cues
        elif kind == "beeant":
            social = _social_headings(p, "bee") + _social_headings(p, "ant")
        elif kind == "flock" and cond:                      # only neighbours more confident than this bird
            mine = SIGNAL_SURE if sure else SIGNAL_UNSURE
            social = [(hh, 1.0) for hh, c in _confident_neighbours(p) if c > mine]
        else:
            social = _social_headings(p, kind)
        if kind == "flock" and not sep and social:          # no separation: copy the neighbours' mean heading
            h, rule = circmean(social), f"copy({len(social)})"
        else:
            h, rule = circmean([own] + social), f"align(cue+{len(social)})"
        h = own[0] if h is None else h
        signal = SIGNAL_SURE if sure else SIGNAL_UNSURE
        msg = f"My sense of direction says {cue.group(1)}; I am {cue.group(2)}."
    else:
        raise ParseError("no direction cue")
    out = {"decision": heading_option(h), "rule": rule}
    if "SIGNAL" in d.fields:
        out["signal"] = signal
    if "MARK" in d.fields:
        out["mark"] = signal
    if "CONFIDENCE" in d.fields:
        out["confidence"] = signal
    if "STOP" in d.fields:
        out["stop"] = migrate_stop(p, _compass(see.group(1)) if see else own[0], bool(see) or sure)
    if d.want_message:
        out["message"] = msg
    return out


def bird_reports(lines: list) -> tuple:
    """(cues, seen): (heading, weight) of the reported cues (2 if fairly sure, else 1) and of the reported sightings."""
    cues, seen = [], []
    for ln in lines:
        s, c = _SEE.search(ln), _CUE.search(ln)
        if s:
            seen.append((_compass(s.group(1)), 1.0))
        elif c:
            cues.append((_compass(c.group(1)), 2.0 if c.group(2) == "fairly sure" else 1.0))
        else:
            raise ParseError(f"bird report {ln!r}")
    return cues, seen


def board_cues(prompt: str) -> tuple:
    head = "Reports from the other birds on the shared board (position and own sense of direction):"
    if head not in prompt:
        if "No other bird is still flying." in prompt:
            return [], []
        raise ParseError("no board block")
    return bird_reports(section(prompt, head))


def migrate_leader(d, rng):
    check_headings(d)
    lines = [ln for ln in d.prompt.split("\n") if ln.startswith("- bird ")]
    if not lines:
        raise ParseError("no bird reports")
    cues, seen = bird_reports(lines)
    h = circmean(seen) if seen else circmean(cues)
    if h is None:
        h = (seen or cues)[0][0]
    out = {"decision": heading_option(h), "rule": "goal-in-sight" if seen else f"pool({len(cues)})"}
    ids = [int(x) for x in re.findall(r"^BIRD (\d+): <option number>$", d.prompt, re.M)]
    for aid in ids:                                 # hierarchy-perbird: the pooled heading for every bird
        out[f"bird{aid}"] = out["decision"]
    return out


# ----------------------------------------------------------------------------- entry point
def _dispatch(d, rng):
    p, s = d.prompt, d.system
    if "Options for every scout (the same numbers for all scouts):" in p:
        return nest_coordinator(d, rng)
    if "Options for every idle agent (the same numbers for all agents):" in p:
        return forage_coordinator(d, rng)
    if "You lead the flock" in p:
        return migrate_leader(d, rng)
    org = org_named(s)
    if org is None:
        raise ParseError("organization not recognised in the system message")
    kind, sep, cond = org.kind, (org.separation if org.kind == "flock" else True), org.shows_reports
    if "new home cavity" in s:
        return nest_visit(d, rng, kind) if "RATING" in d.fields else nest_choice(d, rng, kind, sep)
    if "You are a forager" in s:
        return forage_agent(d, rng, kind, sep, cond)
    if "migrating birds" in s:
        return migrate_bird(d, rng, kind, sep, cond)
    raise ParseError("mission not recognised")


def _valid(out: dict, d) -> bool:
    if not (1 <= int(out.get("decision", 0)) <= max(1, d.n_options)):
        return False
    for f in d.fields:
        v = out.get(f.lower())
        if v is None or (f in ("RATING", "SIGNAL") and not 0 <= v <= 10):
            return False
    return not d.want_message or isinstance(out.get("message"), str)


def classic_policy(d, rng) -> dict:
    """DecisionEngine policy: parse the prompt and answer with the classic rule. A prompt the parser does not
    understand gives the engine's fallback answer and parsed=False (counted as a parse failure)."""
    try:
        out = _dispatch(d, rng)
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
