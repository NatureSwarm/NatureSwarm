"""Model-free decisions, used when an organization has no model (``model=None``).

They make every organization runnable without a key: for tests, for debugging a new task, and for a first, cheap
screening of mechanisms before a search with a language model. They read only what the model would read (the
options and the marks that mechanisms put on them), so a mechanism that helps a model agent usually helps here too;
the scores are not those of a language model and should not be reported as such.
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

from .task import Option

_BAD_MARKS = ("already on it", "[unconfirmed", "[finished]")


def choose_own(options: Sequence[Tuple[Option, str]], rng: random.Random, avoid: Sequence[str] = ()) -> Option:
    """One agent's choice: an unmarked option with the highest demand, avoiding targets in ``avoid``."""
    real = [(o, n) for o, n in options if not o.wait]
    if not real:
        return options[0][0]
    clean = [(o, n) for o, n in real if not any(b in n for b in _BAD_MARKS) and o.target not in avoid]
    pool = clean or [(o, n) for o, n in real if o.target not in avoid] or real
    best = max((o.demand or 0.0) for o, _ in pool)
    top = [o for o, _ in pool if (o.demand or 0.0) >= 0.8 * best - 1e-9]     # near-best options, chosen at random
    return rng.choice(top)


def assign_all(options: Dict[str, List[Option]], rng: random.Random, done: Sequence[str] = ()) -> Dict[str, Option]:
    """A coordinator's orders: agents in turn take the highest-demand target nobody has been given yet, skipping
    targets the coordinator knows to be finished."""
    taken, out = set(done), {}
    agents = list(options)
    rng.shuffle(agents)
    for a in agents:
        opts = options[a]
        free = [o for o in opts if not o.wait and o.target not in taken]
        if not free:
            out[a] = next((o for o in opts if o.wait), opts[0])
            continue
        best = max((o.demand or 0.0) for o in free)
        pick = rng.choice([o for o in free if (o.demand or 0.0) >= best - 1e-9])
        if pick.target:
            taken.add(pick.target)
        out[a] = pick
    return out


def board_post(agent: str, doing: Optional[Option], facts_text: Sequence[str]) -> str:
    """The post an agent writes on a message board without a model."""
    parts = [f"{agent}: " + (f"doing {doing.text}" if doing is not None and not doing.wait else "waiting")]
    if facts_text:
        parts.append("saw " + "; ".join(facts_text[:3]))
    return ", ".join(parts)
