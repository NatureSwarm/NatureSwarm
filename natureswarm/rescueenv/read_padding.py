"""[In the paper: the coordinator with a padded prompt. Names: docs/name_mapping.md]

Reading without more to do: the span study's raw-report coordinator with a padded prompt (pre-registered in
registrations/prereg_read_padding.md).

The span-of-control study (rescueenv/span.py) grew the team from 8 to 128 drones; the raw-report coordinator's prompt
grew from about 1,000 to about 14,000 tokens per call, and with it the number of orders to write and the coordination
problem. This module holds the team at 8 drones (one district: the span world with N = 8, the standard world of the
seed, the base station network reaching every drone, the reply budget rule of the span study's amendment A1) and makes
the coordinator read more: a padding block is inserted into its prompt. Everything else is the span coordinator's,
unchanged: the drones, the world, the decision epochs, the drone list, the site list, the coverage line, the menu of
options, the order lines, the reply budget, the parser, the default for a missing order and the mechanism log.

How (class PaddedRescue): a plain subclass of rescueenv/span.py classes(1).Rescue whose coordinate() runs the span
coordinator's coordinate() unchanged, with the engine's run() wrapped for the duration of that one call so that the
decision's prompt gets the padding block inserted at one fixed place just before it is sent: after the coverage line
(the end of the reports) and before 'Idle drones awaiting orders' (the start of the orders section), which is where a
larger team's extra reports end in the real prompt. Removing the block gives back the unpadded prompt exactly (tested).
With no padder the class is the span coordinator (tested; the stored 8-drone span episodes replay exactly from the
call cache).

Two padding types, both marked by a header line and a footer line inside the block:
  foreign  reports of other teams: per district, its burning areas, the drones located there, the victim sites
           reported to its base and the coverage of its 16 areas, in the span coordinator's own wording. They are the
           lines of the real coordinator prompts of the same model's stored 128-drone span episodes (captured by replaying
           them from the call cache; scripts/nc_read_padding_run.py replay) at the same tick: first the 15 other
           districts of the episode of the same world and seed (district A1, the coordinator's own district, every
           line that mentions A1 and the lines of drones 0-7, A1's team, are left out), then the 16 districts of the episodes of the other seeds and of the other
           world, renamed (columns E-H, I-L, ...; drone ids + 128, + 256, ...) so that names and ids never repeat. The
           header says that these teams are not under this coordinator's command and that their sites are beyond its
           drones' reach.
  neutral  a fixed background document (the opening chapters of Pride and Prejudice, Project Gutenberg eBook 1342,
           cleaned) labelled as background that is not about the mission.
The block is cut at a line (foreign) or word (neutral) boundary so that its length in characters is the largest that does
not exceed the target (header and footer included). Targets: prompt tokens per call matched to the same model's mean
raw-report coordinator prompt at 32, 64 and 128 drones (scripts/nc_read_padding_run.py targets and calibrate).

Mechanism log: result["span"]["padding"] = {"kind", "level", "target_chars", "rows"}, one row per coordinator call
[tick, block characters, foreign districts in the block, orders in the reply addressed to drones that are not idle
drones of this coordinator, own idle drones with an order line in the reply].
"""
from __future__ import annotations

import re
from pathlib import Path

from natureswarm.natureenv.common import parse_orders

from . import span as RS
from .orgs import ORGS

INPUTS = Path(__file__).resolve().parents[1] / "data" / "read_padding"   # shipped with the package
BACKGROUND = INPUTS / "background.txt"

KINDS = ("foreign", "neutral")
LEVELS = (32, 64, 128)
ANCHOR = "\n\nIdle drones awaiting orders: "          # the start of the orders section of the span coordinator's prompt

FOREIGN_HEAD = ("Reports from other teams (for information only). The disaster region is larger than your area: other "
                "teams of drones work in other districts, each from its own base station (bases named B1, C1 and so on) "
                "under its own coordinator. You do not command these drones and cannot give them orders, and their "
                "victim sites are beyond the reach of your drones. Your drones, your victim sites and your options are "
                "only those listed outside this section.")
FOREIGN_FOOT = "End of the reports from other teams."
NEUTRAL_HEAD = ("Background document (for information only). It is not about the mission and says nothing about your "
                "drones, the victims or the disaster area: the opening chapters of the novel Pride and Prejudice by "
                "Jane Austen (1813).")
NEUTRAL_FOOT = "End of the background document."

# districts of the 128-drone world in the order the span layouts add them (16, 32, 64, 128 drones)
GROWTH = ["A1", "B1", "A2", "B2", "C1", "D1", "C2", "D2", "A3", "B3", "C3", "D3", "A4", "B4", "C4", "D4"]
_DIST = re.compile(r"\b([A-D])([1-4])\b")
_BASE = re.compile(r"base ([A-Z][1-4])\b")
_DRONE = re.compile(r"^- drone (\d+):")
_ORDER = re.compile(r"DRONE\s*#?\s*(\d+)\b\s*[:=\-–—]", re.I)


# ----------------------------------------------------------------------------- snapshots of the real 128-drone prompts
def parse_prompt(prompt: str) -> dict:
    """The report lines of a real span coordinator prompt (D > 1): burning areas, drone lines, site lines and the
    coverage items, in the prompt's order."""
    L = prompt.split("\n")
    fire, drones, sites, cov = [], [], [], []
    sec = None
    for ln in L:
        if ln.startswith("Fire: burning in the "):
            body = ln[len("Fire: burning in the "):]
            body = re.sub(r" areas?\.$", "", body)
            fire = [a.strip() for a in body.split(", ") if a.strip()]
        elif ln == "Drones:":
            sec = "drones"
        elif ln == "Victim sites reported to base:":
            sec = "sites"
        elif ln.startswith("Area coverage known to base: "):
            body = ln[len("Area coverage known to base: "):].rstrip(".")
            cov = [c.strip() for c in body.split(", ") if c.strip()]
            sec = None
        elif sec == "drones" and ln.startswith("- drone "):
            drones.append(ln)
        elif sec == "sites" and ln.startswith("- the site "):
            sites.append(ln)
    return {"fire": fire, "drones": drones, "sites": sites, "coverage": cov}


def where(line: str):
    """The district of a drone or site line (the first base it names: where the drone is or was last reported, or
    where the site is)."""
    m = _BASE.search(line)
    return m.group(1) if m else None


def rename(s: str, j: int) -> str:
    """District names of world j (columns shifted by 4 j letters) and drone ids (+ 128 j)."""
    if j == 0:
        return s
    s = _DIST.sub(lambda m: f"{chr(ord(m.group(1)) + 4 * j)}{m.group(2)}", s)
    return _DRONE.sub(lambda m: f"- drone {int(m.group(1)) + 128 * j}:", s)


def district_blocks(snap: dict, j: int) -> list:
    """[(name, [lines])] for the districts of one world snapshot, in GROWTH order; world 0 leaves out district A1 and
    every line that names A1."""
    out = []
    for nm in GROWTH:
        if j == 0 and nm == "A1":
            continue
        own = nm if j == 0 else rename(nm, j)

        def keep(x):
            return not (j == 0 and re.search(r"\bA1\b", x))

        def foreign_id(x):                  # world 0: drones 0-7 are the A1 team (this coordinator's ids)
            return j > 0 or int(_DRONE.match(x).group(1)) >= 8
        fire = [rename(a, j) for a in snap["fire"] if a.split(" ")[0] == nm and keep(a)]
        drones = [rename(x, j) for x in snap["drones"] if where(x) == nm and keep(x) and foreign_id(x)]
        sites = [rename(x, j) for x in snap["sites"] if where(x) == nm and keep(x)]
        cov = [rename(c, j) for c in snap["coverage"] if c.split(" ")[0] == nm]
        lines = [f"District {own}, base {own}:",
                 ("Fire: burning in the " + ", ".join(fire) + " area" + ("s" if len(fire) > 1 else "") + ".") if fire
                 else f"Fire: nothing is burning in district {own} now.",
                 f"Drones in district {own}:"] + (drones or ["none"]) + [f"Victim sites reported to base {own}:"] \
            + (sites or ["none"]) + [f"Area coverage known to base {own}: " + ", ".join(cov) + "."]
        out.append((own, lines))
    return out


def snapshot_at(series: dict, t: int) -> dict:
    """The snapshot of the latest captured tick <= t (the earliest if none); series: {tick: snapshot}."""
    ticks = sorted(int(k) for k in series)
    best = [k for k in ticks if k <= t]
    k = best[-1] if best else ticks[0]
    return series[str(k)] if str(k) in series else series[k]


# ----------------------------------------------------------------------------- padders
class Padder:
    """The padding block of one cell (type, level, target length in characters) at each tick."""

    def __init__(self, kind: str, level: int, target_chars: int, worlds: list = None, text: str = None):
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind, self.level, self.target = kind, int(level), int(target_chars)
        self.worlds = worlds or []                  # foreign: [{tick: snapshot}] in source order (world 0 first)
        self.text = text                            # neutral: the background document
        if kind == "foreign" and not self.worlds:
            raise ValueError("foreign padding needs snapshots")
        if kind == "neutral" and not text:
            raise ValueError("neutral padding needs the background text")
        self._cache = {}

    def block(self, t: int) -> tuple:
        """(block text, foreign districts used)."""
        if self.kind == "neutral":
            if "n" not in self._cache:
                self._cache["n"] = (neutral_block(self.text, self.target), 0)
            return self._cache["n"]
        if t not in self._cache:
            self._cache[t] = foreign_block([snapshot_at(w, t) for w in self.worlds], self.target)
        return self._cache[t]


def foreign_block(snaps: list, target: int) -> tuple:
    head, foot = FOREIGN_HEAD, FOREIGN_FOOT
    room = target - len(head) - len(foot) - 2               # two newlines join head, body and foot
    body, used, size = [], 0, -1
    for j, s in enumerate(snaps):
        for _, lines in district_blocks(s, j):
            took = False
            for ln in lines:
                if size + 1 + len(ln) > room:
                    return _join(head, body, foot), used + int(took)
                body.append(ln)
                size += 1 + len(ln)
                took = True
            used += 1
    raise ValueError(f"not enough foreign reports for {target} characters")


def neutral_block(text: str, target: int) -> str:
    room = target - len(NEUTRAL_HEAD) - len(NEUTRAL_FOOT) - 2
    if room > len(text):
        raise ValueError(f"background text shorter than {room} characters")
    cut = text[:room]
    if room < len(text) and not text[room].isspace():
        cut = cut[:max(cut.rfind(" "), cut.rfind("\n"))]
    return NEUTRAL_HEAD + "\n" + cut.rstrip() + "\n" + NEUTRAL_FOOT


def _join(head, body, foot) -> str:
    return head + "\n" + "\n".join(body) + "\n" + foot


def insert(prompt: str, block: str) -> str:
    """The prompt with the block between the reports and the orders section."""
    if prompt.count(ANCHOR) != 1:
        raise AssertionError("coordinator prompt changed: anchor not found exactly once")
    return prompt.replace(ANCHOR, "\n\n" + block + ANCHOR, 1)


def remove(prompt: str, block: str) -> str:
    """Inverse of insert() (tests)."""
    s = "\n\n" + block + ANCHOR
    if prompt.count(s) != 1:
        raise AssertionError("block not found exactly once")
    return prompt.replace(s, ANCHOR, 1)


# ----------------------------------------------------------------------------- the padded coordinator
class _Padded:
    """The span coordinator (design hierarchy) with a padding block in its prompt (self.padder; None = no padding)."""

    padder = None

    def coordinate(self, ready: list, t: int):
        pad = self.padder
        if pad is None:
            return super().coordinate(ready, t)
        eng = self.engine
        orig = eng.run
        ids = [o.aid for o in ready]
        rows = self.__dict__.setdefault("_pad_rows", [])

        def run(decisions):
            if len(decisions) != 1 or decisions[0].agent != -1:
                raise AssertionError("the padded coordinator makes one call per epoch")
            d = decisions[0]
            block, used = pad.block(t)
            d.prompt = insert(d.prompt, block)
            out = orig(decisions)
            raw = d.raw if getattr(d, "raw", None) else ""
            named = [int(x) for x in _ORDER.findall(re.sub(r"[*_`]", "", raw))]
            own = parse_orders(raw, "DRONE", ids) if raw else {}
            rows.append([t, len(block), used, sum(1 for x in named if x not in ids), len(own)])
            return out
        eng.run = run
        try:
            return super().coordinate(ready, t)
        finally:
            eng.__dict__.pop("run", None)

    def run(self) -> dict:
        res = super().run()
        if self.padder is not None:
            res["span"]["padding"] = {"kind": self.padder.kind, "level": self.padder.level,
                                      "target_chars": self.padder.target,
                                      "rows": self.__dict__.get("_pad_rows", [])}
        return res


_CLASS = {}


def padded_class():
    """The padded coordinator class: a plain subclass of rescueenv/span.py classes(1).Rescue (one district)."""
    if "c" not in _CLASS:
        _CLASS["c"] = type("PaddedRescue", (_Padded, RS.classes(1).Rescue), {})
    return _CLASS["c"]


def design(kind: str, level: int) -> str:
    return f"pad-{kind}-{level}"


def parse_design(d: str) -> tuple:
    """('foreign', 128) from 'pad-foreign-128'."""
    _, kind, level = d.split("-")
    if kind not in KINDS or int(level) not in LEVELS:
        raise ValueError(d)
    return kind, int(level)


def make(world: str, engine, seed: int, padder: Padder = None, base_reach: bool = True, coord_floor: int = 2000):
    """The 8-drone span world (rescueenv/span.py span_config(world, 8)) with the padded coordinator."""
    cfg = RS.span_config(world, 8, base_reach, coord_floor)
    m = padded_class()(cfg, ORGS["hierarchy"], engine, seed)
    m.padder = padder
    return m
