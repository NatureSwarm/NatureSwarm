"""Adapt NatureSwarm to a new task: search the mechanisms on development worlds, then test on new ones.

This is the procedure of the paper made general. In each test bed the paper chose NatureSwarm's mechanisms on
development worlds and fixed them before testing; in the drone rescue an evolution of whole organizations, and in
the epidemic a search over mechanisms, did the choosing. ``search`` does the same for any ``Task``:

1. it starts from named organizations (NatureSwarm's default setting, a central coordinator, a message board,
   solitary agents), from configurations a language model proposes after reading the task (``propose=``), and from
   random variants;
2. it plays every candidate on the same development seeds and keeps the best, preferring, at equal score, the
   cheaper and the simpler (fewer mechanisms);
3. it mutates the kept configurations one gene at a time and repeats, until the generations or the episode budget
   run out.

``confirm`` then plays the chosen configuration and the baselines on seeds the search never saw. A search that finds
a central coordinator best is a valid answer: in small teams with reliable links the paper's coordinators led too.

Cost: a search plays (candidates x development seeds) episodes. Screen with ``model=None`` (model-free agents) or a
cheap model first, then run ``search`` with the model you will deploy on the few configurations that survive
(``start=``).
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from .config import GENES, SEARCHED, SwarmConfig
from .models import as_model
from .runner import EpisodeResult, compare, evaluate, mean_ci

TaskFactory = Callable[[int], object]


@dataclass
class Candidate:
    config: SwarmConfig
    scores: List[float]
    cost_usd: float
    calls: float
    origin: str

    @property
    def mean(self) -> float:
        return sum(self.scores) / len(self.scores) if self.scores else float("-inf")

    @property
    def size(self) -> int:
        return len(self.config.mechanisms()) if self.config.kind == "natureswarm" else 0

    def row(self) -> dict:
        m, lo, hi = mean_ci(self.scores)
        return {"key": self.config.key(), "label": self.config.label(), "mean": m, "lo": lo, "hi": hi,
                "cost_usd": self.cost_usd, "calls": self.calls, "origin": self.origin,
                "config": self.config.genes()}


@dataclass
class SearchResult:
    best: SwarmConfig
    ranking: List[Candidate]
    history: List[dict] = field(default_factory=list)
    episodes: int = 0

    def table(self, n: int = 10) -> str:
        lines = [f"{'rank':>4}  {'score':>7}  {'calls':>7}  {'US$':>8}  configuration"]
        for i, c in enumerate(self.ranking[:n], 1):
            lines.append(f"{i:>4}  {c.mean:7.3f}  {c.calls:7.0f}  {c.cost_usd:8.4f}  {c.config.label()}")
        return "\n".join(lines)

    def save(self, path) -> None:
        Path(path).write_text(json.dumps({"best": self.best.genes(), "episodes": self.episodes,
                                          "ranking": [c.row() for c in self.ranking], "history": self.history},
                                         indent=2) + "\n")


def mutate(cfg: SwarmConfig, rng: random.Random, kinds: Sequence[str], allow_switch: bool,
           genes_searched: Sequence[str] = SEARCHED) -> SwarmConfig:
    """Change one of ``genes_searched`` (two with probability 0.3) to another allowed value."""
    genes = cfg.genes()
    names = [g for g in genes_searched if g != "kind" or len(kinds) > 1]
    if not allow_switch:
        names = [g for g in names if g != "switch"]
    for _ in range(2 if rng.random() < 0.3 else 1):
        g = rng.choice(names)
        values = [v for v in (kinds if g == "kind" else GENES[g]) if v != genes[g]]
        if values:
            genes[g] = rng.choice(values)
    if genes["kind"] != "natureswarm" and cfg.kind == "natureswarm" and rng.random() < 0.7:
        genes["kind"] = "natureswarm"                    # mostly explore within NatureSwarm
    return SwarmConfig.from_dict(genes)


PROPOSE = """You design how a team of language-model agents coordinates. Read the task, then choose settings of \
NatureSwarm, an organization in which every agent decides only for itself from a record that mechanisms of animal \
collectives build. Genes and their values:
- sharing: none | neighbour (records pass only between neighbours, as birds in a flock attend to a few neighbours) | \
network (records pass through every connected agent)
- stigmergy: off | hide | mark (finished work is taken off the options, or marked, as traces of finished work guide \
ants and termites)
- fade: 0 | 5 | 10 | 20 (time steps after which other agents' reports fade; 0: never)
- claims: off | mark | avoid (what other agents are working on is shown, or avoided)
- quorum: 0 | 1 | 2 | 3 (a second-hand report counts once this many agents saw it first hand, as honeybee scouts \
recruit only to sites they inspected; 0: off)
- threshold: off | 0.3 | 0.5 | 0.7 (agents take up a task only once its demand passes their own threshold, as \
workers of social insects do; the value is the share of agents meant to respond)
- switch: off | on (the team follows a central coordinator only while it serves the agents promptly)

Task:
{task}

Number of agents: {n}. Propose {k} different settings likely to score well, each with one sentence of reasoning. \
Answer with JSON only: {{"proposals": [{{"sharing": ..., "stigmergy": ..., "fade": ..., "claims": ..., \
"quorum": ..., "threshold": ..., "switch": ..., "why": "..."}}]}}"""

#: how the proposing model reads the genes of the paper's other designs, when a search varies them
MORE_GENES = {
    "messages": "off | broadcast (every agent posts a short message that all agents connected to it read) | firefly "
                "(reports go out only at shared flash moments every few time steps, a few per agent)",
    "recruit": "off | on (agents advertise their finds graded by quality; recruits look for themselves; adverts stop "
               "once enough recruits left and weaken with stop signals, as honeybees recruit)",
    "trails": "off | ant (finds leave marks that every agent senses, reinforced by use and evaporating) | slime (a hub "
              "keeps links to reported work that thicken with flow and wither without it, as in a slime mould)",
    "nearest": "off | 3 | 7 (an agent sees what its 3 or 7 nearest neighbours are doing, as birds in a flock)",
    "partners": "off | on (agents work in pairs that share finds and call each other to work that needs more than "
                "one agent, as wolves hunt)",
    "moves": "off | 2 | 3 (a neighbours' move is joined once this many make it, and nobody enters a risky target "
             "alone, as fish schools move)",
}


def propose_configs(model, task, k: int = 4, genes_searched: Sequence[str] = SEARCHED) -> List[SwarmConfig]:
    """Configurations a language model proposes after reading the task's description."""
    from .organizations import parse_json
    m = as_model(model)
    if m is None:
        return []
    prompt = PROPOSE.format(task=task.describe(), n=len(list(task.agents())), k=k)
    more = [g for g in genes_searched if g in MORE_GENES]
    if more:
        prompt = prompt.replace("\n\nTask:\n", "".join(f"\n- {g}: {MORE_GENES[g]}" for g in more) + "\n\nTask:\n", 1)
        prompt = prompt.replace('"switch": ..., "why"', '"switch": ..., ' + "".join(f'"{g}": ..., ' for g in more)
                                + '"why"', 1)
    c = m.complete("You are an expert in collective behaviour and multi-agent systems.", prompt)
    out = []
    for p in parse_json(c.text).get("proposals", []) if c else []:
        if not isinstance(p, dict):
            continue
        g = {}
        for name in genes_searched:
            values = GENES[name]
            if name in p and name != "kind":
                v = p[name]
                v = int(v) if name in ("fade", "quorum") and str(v).isdigit() else str(v)
                if v in values:
                    g[name] = v
        out.append(SwarmConfig.natureswarm(**g))
    return out


def search(make_task: TaskFactory, *, dev_seeds: Sequence[int], model=None, generations: int = 4,
           population: int = 8, keep: int = 4, kinds: Sequence[str] = ("natureswarm", "central", "board", "solitary"),
           allow_switch: bool = True, propose=None, start: Iterable[SwarmConfig] = (), max_episodes: Optional[int] = None,
           seed: int = 0, log: Callable[[str], None] = print, build_kw: Optional[dict] = None,
           genes: Sequence[str] = SEARCHED) -> SearchResult:
    """Search organizations for ``make_task`` on ``dev_seeds``; see the module docstring. ``genes`` are the genes the
    search varies: by default those of NatureSwarm's mechanisms in the paper (``config.SEARCHED``); ``genes=GENES``
    adds the mechanisms of the paper's other single-mechanism designs."""
    genes = [g for g in GENES if g in set(genes)]
    rng = random.Random(seed)
    start = list(start)
    build_kw = build_kw or {}
    seen: Dict[str, Candidate] = {}
    history: List[dict] = []
    episodes = 0
    budget = max_episodes if max_episodes is not None else 10 ** 9

    def play(cfg: SwarmConfig, origin: str) -> Optional[Candidate]:
        nonlocal episodes
        k = cfg.key()
        if k in seen:
            return seen[k]
        if episodes + len(dev_seeds) > budget:
            return None
        res: List[EpisodeResult] = evaluate(make_task, lambda: cfg.build(model, **build_kw), dev_seeds)
        episodes += len(res)
        cand = Candidate(cfg, [r.score for r in res], sum(r.cost_usd for r in res) / len(res),
                         sum(r.calls for r in res) / len(res), origin)
        seen[k] = cand
        log(f"  {cand.mean:6.3f}  {cfg.label()}  ({origin})")
        return cand

    def ranked() -> List[Candidate]:
        return sorted(seen.values(), key=lambda c: (-round(c.mean, 4), c.cost_usd, c.size, c.config.key()))

    named = [SwarmConfig.natureswarm()] + [getattr(SwarmConfig, k)() for k in kinds if k != "natureswarm"]
    first = list(start) + named
    if propose is not None:
        proposed = propose_configs(propose, make_task(dev_seeds[0]), genes_searched=genes)
        log(f"proposed by the model: {len(proposed)}")
        first += proposed
    log(f"generation 0: {len(first)} named or proposed organizations, {len(dev_seeds)} development seeds each")
    for cfg in first:
        play(cfg, "start" if cfg in start else ("proposed" if cfg not in named else "named"))
    base = ranked()
    while len(seen) < population and episodes + len(dev_seeds) <= budget:
        parent = rng.choice([c.config for c in base if c.config.kind == "natureswarm"] or [SwarmConfig.natureswarm()])
        if play(mutate(parent, rng, ["natureswarm"], allow_switch, genes), "random variant") is None:
            break
    history.append({"generation": 0, "best": ranked()[0].row(), "episodes": episodes})
    for gen in range(1, generations + 1):
        parents = [c.config for c in ranked()[:keep]]
        log(f"generation {gen}: parents " + "; ".join(p.label() for p in parents))
        made = 0
        tries = 0
        while made < population - keep and tries < 20 * population:
            tries += 1
            child = mutate(rng.choice(parents), rng, list(kinds), allow_switch, genes)
            if child.key() in seen:
                continue
            if play(child, f"mutant, generation {gen}") is None:
                break
            made += 1
        history.append({"generation": gen, "best": ranked()[0].row(), "episodes": episodes})
        if made == 0:
            break
    order = ranked()
    log(f"best after {episodes} episodes: {order[0].config.label()} ({order[0].mean:.3f})")
    return SearchResult(order[0].config, order, history, episodes)


def confirm(make_task: TaskFactory, config: SwarmConfig, *, test_seeds: Sequence[int], model=None,
            baselines: Sequence[str] = ("central", "board"), print_table: bool = True, build_kw=None) -> Dict[str, dict]:
    """The chosen configuration and the baselines on seeds the search did not use."""
    build_kw = build_kw or {}
    orgs = {config.label(): (lambda: config.build(model, **build_kw))}
    for b in baselines:
        cfg = getattr(SwarmConfig, b)()
        orgs[cfg.label()] = (lambda c=cfg: c.build(model, **build_kw))
    return compare(make_task, orgs, test_seeds, print_table=print_table)
