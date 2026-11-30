"""Play episodes and compare organizations on a task."""
from __future__ import annotations

import math
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Union

from .organizations import Organization
from .task import Task


@dataclass
class EpisodeResult:
    organization: str
    seed: int
    score: float
    steps: int
    calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    failed_calls: int = 0
    seconds: float = 0.0
    summary: Dict = field(default_factory=dict)
    trace: List[Dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def run_episode(task: Task, organization: Organization, *, seed: Optional[int] = None, trace: bool = False,
                on_step: Optional[Callable] = None) -> EpisodeResult:
    """Play one episode of ``task`` under ``organization``; ``trace=True`` keeps every choice and the score."""
    seed = task.seed if seed is None else seed
    organization.reset(task, seed)
    t0 = time.monotonic()
    rows = []
    t = 0
    while t < task.horizon and not task.done():
        task.t = t                                  # the runner keeps the clock; tasks read it and never advance it
        choices = organization.decide(task, t)
        result = task.step(choices)
        organization.learn(task, result, t)
        t += 1
        if trace:
            rows.append({"t": t, "choices": dict(choices), "score": task.score(), **result.info})
        if on_step:
            on_step(t, task, organization, choices, result)
    u = organization.total_usage()
    name = getattr(organization, "name", organization.label)
    return EpisodeResult(str(name), seed, float(task.score()), t, u.calls, u.prompt_tokens, u.output_tokens,
                         round(u.cost_usd, 6), u.failures, round(time.monotonic() - t0, 3), task.summary(), rows)


TaskFactory = Callable[[int], Task]
OrgFactory = Union[Callable[[], Organization], Organization]


def evaluate(make_task: TaskFactory, organization: OrgFactory, seeds: Sequence[int], **kw) -> List[EpisodeResult]:
    """Episodes of one organization on the given seeds. ``organization`` may be a factory (a fresh object per
    episode) or an object (reset before each episode)."""
    out = []
    for s in seeds:
        org = organization() if callable(organization) and not isinstance(organization, Organization) else organization
        out.append(run_episode(make_task(s), org, seed=s, **kw))
    return out


def mean_ci(xs: Sequence[float], z: float = 1.96):
    """Mean and a normal-approximation 95% interval (a t interval is better for few seeds; see ``compare``)."""
    xs = list(xs)
    if not xs:
        return float("nan"), float("nan"), float("nan")
    m = statistics.fmean(xs)
    if len(xs) < 2:
        return m, m, m
    try:
        from scipy import stats
        half = stats.t.ppf(0.975, len(xs) - 1) * statistics.stdev(xs) / math.sqrt(len(xs))
    except Exception:  # noqa: BLE001
        half = z * statistics.stdev(xs) / math.sqrt(len(xs))
    return m, m - half, m + half


def compare(make_task: TaskFactory, organizations: Dict[str, OrgFactory], seeds: Sequence[int],
            print_table: bool = True) -> Dict[str, dict]:
    """Every organization on the same seeds; returns {name: {mean, lo, hi, cost, calls, episodes}}."""
    table = {}
    for name, org in organizations.items():
        res = evaluate(make_task, org, seeds)
        m, lo, hi = mean_ci([r.score for r in res])
        table[name] = {"mean": m, "lo": lo, "hi": hi, "cost_usd": sum(r.cost_usd for r in res) / len(res),
                       "calls": sum(r.calls for r in res) / len(res), "episodes": [r.to_dict() for r in res]}
    if print_table:
        w = max(len(n) for n in table) + 2
        print(f"{'organization':<{w}} {'score':>7}  {'95% interval':>17}  {'calls':>7}  {'US$/episode':>11}")
        for n, v in sorted(table.items(), key=lambda kv: -kv[1]["mean"]):
            print(f"{n:<{w}} {v['mean']:7.3f}  [{v['lo']:6.3f}, {v['hi']:6.3f}]  {v['calls']:7.0f}  {v['cost_usd']:11.4f}")
    return table
