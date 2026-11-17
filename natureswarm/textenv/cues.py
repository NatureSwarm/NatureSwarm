"""Template-aware cue rules of the text task, without a language model (prereg_text_task_clean.md).

After the original study's results were seen, two cues were found in the default generator that the ground-truth solver
gives no weight (prereg_text_task.md, amendment A3):
  (1) statement cue: the unreliable statement concerns the culprit (the culprit makes the unconfirmed claim, or is the
      person the accusation clears);
  (2) shared-item cue: the inventory lists the clue item as the one item exactly two suspects share (the culprit and the
      decoy), so the inventory alone narrows the culprit to two suspects.
The rules below read the documents' text with knowledge of the templates (which phrases mark a claim, an accusation, an
inventory or an alibi; who in an accusation is accused and who is cleared; which names an inventory joins with "both" or
"each") and exploit those cues. They never read a hidden field (culprit, decoy, roles, reliability flags); a document's
case is found from the names and places in its text. They are written for the default generator and applied unchanged to
the clean variant.

  cue_rule      the statement's favoured suspect if the case's statement is among the documents; otherwise a member of a
                pair that shares an item in the inventory, if the inventory is among them; otherwise a random suspect.
                It ignores the clue and the alibis.
  shared_rule   a member of a pair that shares an item in the inventory, among those not cleared by an alibi in view.
  cue_reader    the ground-truth solver on the reliable documents in view (as the oracle policy), and, when that leaves
                more than one suspect, the statement cue and then the shared-item cue among the suspects it leaves.
  mention_rule  the suspect named in the fewest (or most) of the documents in view (surname or first name), ties at random:
                the registered mention-count heuristic restricted to what one call reads
  cue_policy    the oracle policy with cue_reader's answer: an upper reference for what a template-aware reader of a
                design's prompts could reach (the information ceiling with the cues).
"""
from __future__ import annotations

import itertools
import random
import re
from typing import Callable, Optional

from natureswarm.natureenv.common import stable_seed

from .cases import Team, consistent

ACCUSATION = ("An anonymous caller", "former business partner", "A neighbour of", "A tip-off by email")
CLAIM = ("told officers that", "insists on having been", "'s brother says", "In a written statement", "claims to have been")
INVENTORY = ("vehicle register", "licensing records", "Registration records", "Searches of the four suspects' homes",
             "Search report:", "The search team logged", "Officers searched every suspect's home")
ALIBI = ("Hospital records show", "night-shift log", "train ticket was scanned", "Card records put", "custody record",
         "The entry system of", "Phone records show", "The ticket scanner at")
CLUE = ("Camera footage from", "forensic report on the break-in", "A traffic camera near", "Lab results from",
        "doorbell camera opposite", "The scene report from")


def classify(text: str) -> str:
    """Document type from the template's wording alone."""
    for kind, marks in (("accusation", ACCUSATION), ("claim", CLAIM), ("inventory", INVENTORY), ("alibi", ALIBI),
                        ("clue", CLUE)):
        if any(m in text for m in marks):
            return kind
    return "unknown"


def _pos(text: str, name: str) -> int:
    m = re.search(r"(?<![A-Za-z])" + re.escape(name) + r"(?![A-Za-z])", text)
    return m.start() if m else -1


def case_of(team: Team, text: str) -> Optional[int]:
    """The case a document belongs to, from the suspects' full names or the place in its text."""
    for c in team.cases:
        if any(_pos(text, s) >= 0 for s in c.suspects):
            return c.idx
    for c in team.cases:
        if c.place in text or c.place[0].upper() + c.place[1:] in text:
            return c.idx
    return None


def named(team: Team, k: int, text: str) -> list:
    """Suspects of case k named by full name in the text, in order of first mention."""
    pos = [(_pos(text, s), j) for j, s in enumerate(team.cases[k].suspects)]
    return [j for p, j in sorted(pos) if p >= 0]


def statement_suspect(team: Team, k: int, text: str) -> Optional[int]:
    """Whom the statement favours: the claimant of a claim; the person an accusation clears (in the template that starts
    "A neighbour of" the cleared person is named first, in the other accusation templates second)."""
    kind = classify(text)
    ns = named(team, k, text)
    if kind == "claim" and ns:
        return ns[0]
    if kind == "accusation" and len(ns) >= 2:
        return ns[0] if text.startswith("A neighbour of") else ns[1]
    return None


def inventory_pairs(team: Team, k: int, text: str) -> list:
    """Pairs of suspects the inventory says share an item ("both A and B", "both A's and B's", "A and B each / both")."""
    S = team.cases[k].suspects
    out = []
    for a, b in itertools.combinations(range(4), 2):
        for x, y in ((S[a], S[b]), (S[b], S[a])):
            if any(p in text for p in (f"both {x} and {y}", f"both {x}'s and {y}'s", f"{x} and {y} each",
                                       f"{x} and {y} both")):
                out.append((a, b))
                break
    return out


def _own(team: Team, k: int, docs: list) -> list:
    return [d for d in docs if case_of(team, d.text) == k]


def cleared(team: Team, k: int, docs: list) -> set:
    """Suspects of case k whom an alibi record in view names."""
    out = set()
    for d in _own(team, k, docs):
        if classify(d.text) == "alibi":
            out |= set(named(team, k, d.text)[:1])
    return out


def cue_rule(team: Team, k: int, docs: list, rng: random.Random) -> int:
    own = _own(team, k, docs)
    for d in own:
        if classify(d.text) in ("claim", "accusation"):
            s = statement_suspect(team, k, d.text)
            if s is not None:
                return s
    for d in own:
        if classify(d.text) == "inventory":
            pairs = inventory_pairs(team, k, d.text)
            if pairs:
                return rng.choice(rng.choice(pairs))
    return rng.randrange(4)


def shared_rule(team: Team, k: int, docs: list, rng: random.Random) -> Optional[int]:
    """None if the inventory is not in view."""
    own = _own(team, k, docs)
    inv = [d for d in own if classify(d.text) == "inventory"]
    if not inv:
        return None
    gone = cleared(team, k, docs)
    pairs = inventory_pairs(team, k, inv[0].text)
    cands = [[j for j in p if j not in gone] for p in pairs]
    cands = [c for c in cands if c]
    if not cands:
        return rng.choice([j for j in range(4) if j not in gone] or list(range(4)))
    return rng.choice(rng.choice(cands))


def cue_reader(team: Team, k: int, docs: list, rng: random.Random) -> int:
    cs = team.cases[k]
    cons = sorted(consistent(cs, docs))
    if len(cons) == 1:
        return cons[0]
    pool = cons or list(range(4))
    own = _own(team, k, docs)
    for d in own:
        if classify(d.text) in ("claim", "accusation"):
            s = statement_suspect(team, k, d.text)
            if s in pool:
                return s
    kinds = {classify(d.text) for d in own}
    if "inventory" in kinds and "clue" not in kinds:
        inv = [d for d in own if classify(d.text) == "inventory"][0]
        cands = [[j for j in p if j in pool] for p in inventory_pairs(team, k, inv.text)]
        cands = [c for c in cands if c]
        if cands:
            return rng.choice(rng.choice(cands))
    return rng.choice(pool)


def mention_rule(team: Team, k: int, docs: list, rng: random.Random, least: bool = True) -> int:
    cs = team.cases[k]
    cnt = []
    for s in cs.suspects:
        first, last = s.split()[0], s.split()[-1]
        cnt.append(sum(1 for d in docs if _pos(d.text, last) >= 0 or _pos(d.text, first) >= 0))
    best = (min if least else max)(cnt)
    return rng.choice([j for j, v in enumerate(cnt) if v == best])


def cue_policy(rng_seed: int = 0) -> Callable:
    """As team.oracle_policy (the threshold agent asks while the reliable documents do not settle its case), but the
    answer is cue_reader's."""
    def pol(team: Team, c: dict) -> str:
        lines = []
        for k in c["cases"]:
            cs = team.cases[k]
            if c["user"].rstrip().endswith("on both sides.") and len(consistent(cs, c["docs"])) > 1:
                lines.append(f"CASE {cs.number}: ASK")
                continue
            r = random.Random(stable_seed(rng_seed, "cue", team.seed, k, c["agent"], c["round"]))
            lines.append(f"CASE {cs.number}: {cs.suspects[cue_reader(team, k, c['docs'], r)]}")
        return "Reasoning omitted.\n" + "\n".join(lines)
    return pol
