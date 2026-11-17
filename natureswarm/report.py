"""Read a results directory: scores by design, what the runs cost, and a paired comparison of two designs.

    natureswarm report results/rescue-scaling
    natureswarm report results/rescue-scaling --compare natureswarm-neighbour coordinator
    natureswarm report results/natureenv-hard --json report.json

The directory is the output of an experiment (``natureswarm experiment <name> --out DIR``) or any folder of episode
records written by ``natureswarm run ... --json FILE``: every ``*.json`` file below it that holds one episode is read.

What is printed (``docs/reading_scores.md`` explains every number):

* **Score (0 to 100)** by model, cell and design, the mean over seeds. In RescueEnv the score is the percentage of
  victims rescued; in the text task the percentage of cases answered correctly; in NatureEnv the mission's score
  (nest-site selection and migration), the colony's share of the food (competition) or, for foraging and trails, the
  food collected divided by the most that any design of the directory collected on the same mission and seed.
* **Coordinator advantage**: the coordinator's score minus that of the best other design in the same row, in points
  (the D(N) of the span-of-control law when the other designs are decentralized).
* **By design**: episodes, decisions (calls) per episode, prompt and output tokens per call, list-price cost per
  episode and, where the mission records them, orders per call and the share of drone time steps spent idle.
* **--compare A B**: A minus B in points, paired over model, cell and seed, with a 95% interval from 10,000 bootstrap
  resamples of the seeds.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import designs
from .experiments.common import MODEL_LABEL

RESAMPLES = 10_000


# ----------------------------------------------------------------------------- reading
def cell_of(r: dict) -> str:
    """The cell of an episode: the experiment's own name for it, or mission, world and team size."""
    if r.get("cell") is not None:
        return str(r["cell"])
    if r.get("mission"):
        return str(r["mission"])
    if r.get("world"):
        return f"{r['world']}-{r.get('n_drones')}" + (f"-c{r['coupling']}" if r.get("coupling") else "")
    return f"text-{r.get('n_agents')}"


def load(directory) -> list:
    """Every episode record below ``directory`` (files that are not episode records are skipped)."""
    recs = []
    for p in sorted(Path(directory).rglob("*.json")):
        try:
            r = json.loads(p.read_text())
        except (ValueError, OSError):
            continue
        if isinstance(r, dict) and "design" in r and "score" in r and "env" in r:
            r["cell"] = cell_of(r)
            r["design"] = designs.resolve(r["design"])
            recs.append(r)
    return normalize(recs)


def normalize(recs: list) -> list:
    """Add ``value`` (0 to 1) to every record: the score, or for foraging and trail missions the food collected
    divided by the most any design of the directory collected on the same mission and seed."""
    best = defaultdict(float)
    for r in recs:
        if r.get("family") == "forage":
            best[(r.get("mission"), r.get("seed"))] = max(best[(r.get("mission"), r.get("seed"))], r["score"] or 0.0)
    for r in recs:
        if r.get("family") == "forage":
            top = best[(r.get("mission"), r.get("seed"))]
            r["value"] = (r["score"] or 0.0) / top if top else float("nan")
        else:
            r["value"] = r["score"]
    return recs


def _mean(xs) -> float:
    xs = [x for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else float("nan")


# ----------------------------------------------------------------------------- tables
def score_table(recs: list) -> dict:
    """{(model, cell): {design: (mean value, episodes)}}."""
    groups = defaultdict(list)
    for r in recs:
        groups[(str(r.get("model")), r["cell"], r["design"])].append(r["value"])
    table = defaultdict(dict)
    for (m, c, d), vs in groups.items():
        table[(m, c)][d] = (_mean(vs), len(vs))
    return dict(table)


def advantage(row: dict) -> float:
    """The coordinator's mean minus the best other design's mean in one row of the score table (nan if absent)."""
    if "coordinator" not in row or len(row) < 2:
        return float("nan")
    return row["coordinator"][0] - max(v for d, (v, _) in row.items() if d != "coordinator")


def design_table(recs: list) -> list:
    """One line per design: episodes, score, calls, tokens per call, cost, orders per call, idle share."""
    out = []
    for d in _order({r["design"] for r in recs}):
        rs = [r for r in recs if r["design"] == d]
        calls = sum((r.get("llm") or {}).get("calls") or 0 for r in rs)
        ptok = sum((r.get("llm") or {}).get("prompt_tokens") or 0 for r in rs)
        otok = sum((r.get("llm") or {}).get("output_tokens") or 0 for r in rs)
        spans = [r["result"]["span"] for r in rs if isinstance(r.get("result"), dict) and r["result"].get("span")]
        n_calls = sum(len(s.get("calls") or []) for s in spans)
        alive = sum(s.get("alive_ticks") or 0 for s in spans)
        out.append({
            "design": d, "episodes": len(rs), "score": _mean([r["value"] for r in rs]),
            "calls_per_episode": calls / len(rs),
            "prompt_tokens_per_call": ptok / calls if calls and ptok else float("nan"),
            "output_tokens_per_call": otok / calls if calls and otok else float("nan"),
            "cost_usd_per_episode": _mean([(r.get("llm") or {}).get("cost_usd") or 0.0 for r in rs]),
            "orders_per_call": sum(len(s.get("assign") or []) for s in spans) / n_calls if n_calls else float("nan"),
            "idle_share": sum(s.get("idle_ticks") or 0 for s in spans) / alive if alive else float("nan"),
        })
    return out


def compare(recs: list, a: str, b: str, resamples: int = RESAMPLES, rng_seed: int = 0) -> dict:
    """Design ``a`` minus design ``b``, paired over model, cell and seed; 95% interval from resampling the seeds."""
    a, b = designs.resolve(a), designs.resolve(b)
    by = defaultdict(dict)
    for r in recs:
        if r["design"] in (a, b) and r["value"] == r["value"]:
            by[(str(r.get("model")), r["cell"], r.get("seed"))][r["design"]] = r["value"]
    pairs = {k: v[a] - v[b] for k, v in by.items() if a in v and b in v}
    if not pairs:
        raise ValueError(f"no episode of '{a}' has a partner of '{b}' with the same model, cell and seed")
    seeds = sorted({k[2] for k in pairs}, key=str)
    per_seed = [[d for k, d in pairs.items() if k[2] == s] for s in seeds]
    diffs = list(pairs.values())
    out = {"a": a, "b": b, "difference": _mean(diffs), "pairs": len(diffs), "seeds": len(seeds),
           "cells": len({k[:2] for k in pairs}), "a_higher": sum(d > 0 for d in diffs),
           "b_higher": sum(d < 0 for d in diffs), "equal": sum(d == 0 for d in diffs), "ci95": None}
    if len(seeds) >= 2:
        rng = np.random.default_rng(rng_seed)
        sums = np.array([sum(x) for x in per_seed])
        counts = np.array([len(x) for x in per_seed])
        idx = rng.integers(0, len(seeds), size=(resamples, len(seeds)))
        boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
        out["ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    return out


# ----------------------------------------------------------------------------- printing
def _order(names) -> list:
    return sorted(names, key=lambda d: (d != "coordinator", str(d)))


def _fmt(x, nd=1, scale=1.0) -> str:
    return "-" if x is None or x != x else f"{scale * x:.{nd}f}"


def _print_rows(head: list, lines: list) -> None:
    widths = [max(len(str(r[i])) for r in [head] + lines) for i in range(len(head))]
    for r in [head] + lines:
        print("  ".join(str(x).ljust(w) if i == 0 else str(x).rjust(w) for i, (x, w) in enumerate(zip(r, widths))))


def print_report(recs: list, directory) -> None:
    table = score_table(recs)
    cols = _order({d for row in table.values() for d in row})
    envs = sorted({r["env"] for r in recs})
    models = sorted({str(r.get("model")) for r in recs})
    print(f"{directory}: {len(recs)} episodes, {len(cols)} designs, {len(table)} cells, "
          f"seeds {', '.join(str(s) for s in sorted({r.get('seed') for r in recs}, key=str))}; "
          f"test bed {', '.join(envs)}; model {', '.join(MODEL_LABEL.get(m, m) for m in models)}")
    if models == ["classic"]:
        print("Agents were played by model-free policies: these scores check the code and are not results of the paper.")
    at_random = {r["design"] for r in recs if ((r.get("policy") or {}).get("used") or {}).get("random")}
    with_adv = "coordinator" in cols and len(cols) > 1
    print("\nScore (0 to 100), mean over seeds" + ("; last column: coordinator minus the best other design, in points"
                                                    if with_adv else ""))
    lines = []
    for (m, c) in sorted(table, key=lambda k: (k[0], _cell_key(k[1]))):
        row = table[(m, c)]
        line = [f"{MODEL_LABEL.get(m, m)} / {c}"] + [_fmt(row[d][0], 1, 100) if d in row else "-" for d in cols]
        lines.append(line + ([_signed(advantage(row), 100)] if with_adv else []))
    _print_rows(["model / cell"] + [c + ("*" if c in at_random else "") for c in cols] +
                (["coordinator advantage"] if with_adv else []), lines)
    if at_random:
        print("* no model-free policy reads some or all prompts of this design; they were answered with a valid option "
              "drawn at random")
    print("\nBy design (all cells and seeds)")
    rows = design_table(recs)
    spans = any(r["orders_per_call"] == r["orders_per_call"] for r in rows)
    head = ["design", "episodes", "score", "calls/episode", "prompt tokens/call", "output tokens/call", "US$/episode"]
    lines = [[r["design"], r["episodes"], _fmt(r["score"], 1, 100), _fmt(r["calls_per_episode"], 0),
              _fmt(r["prompt_tokens_per_call"], 0), _fmt(r["output_tokens_per_call"], 0),
              _fmt(r["cost_usd_per_episode"], 4)] +
             ([_fmt(r["orders_per_call"], 2), _fmt(r["idle_share"], 1, 100)] if spans else []) for r in rows]
    _print_rows(head + (["orders/call", "idle %"] if spans else []), lines)
    if any(r.get("family") == "forage" for r in recs):
        print("\nForaging and trail missions: food collected divided by the most any design here collected on the "
              "same mission and seed.")


def _cell_key(c: str):
    """Sort cells such as simple-8, simple-16, simple-128 by their number."""
    head, _, tail = c.rpartition("-")
    return (head, int(tail)) if tail.isdigit() else (c, 0)


def _signed(x, scale=1.0) -> str:
    return "-" if x != x else f"{scale * x:+.1f}"


def print_compare(c: dict) -> None:
    la, lb = designs.label(c["a"]), designs.label(c["b"])
    ci = (f" [{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}] (95% interval, {RESAMPLES:,} resamples of the "
          f"{c['seeds']} seeds)" if c["ci95"] else " (one seed: no interval)")
    print(f"\n{la} minus {lb}: {100 * c['difference']:+.1f} points{ci}")
    print(f"  {c['pairs']} episode pair(s) with the same model, cell and seed, in {c['cells']} cell(s): "
          f"{la} higher in {c['a_higher']}, lower in {c['b_higher']}, equal in {c['equal']}")


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("directory", help="a results directory (of an experiment, or any folder of episode records)")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), action="append", default=[],
                    help="design A minus design B, paired over model, cell and seed (can be given several times)")
    ap.add_argument("--json", default="", help="also write the tables and comparisons to this file")


def run(a) -> int:
    recs = load(a.directory)
    if not recs:
        print(f"natureswarm report: no episode records below {a.directory}")
        return 2
    print_report(recs, a.directory)
    comps = []
    for x, y in a.compare:
        try:
            comps.append(compare(recs, x, y))
        except ValueError as e:
            print(f"natureswarm report: {e}")
            return 2
        print_compare(comps[-1])
    if a.json:
        table = score_table(recs)
        out = {"episodes": len(recs),
               "scores": [{"model": m, "cell": c, "design": d, "score": v, "episodes": n}
                          for (m, c), row in table.items() for d, (v, n) in row.items()],
               "coordinator_advantage": [{"model": m, "cell": c, "points": 100 * advantage(row)}
                                         for (m, c), row in table.items() if advantage(row) == advantage(row)],
               "designs": design_table(recs), "comparisons": comps}
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1))
        print(f"\n(written to {a.json})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="natureswarm report", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(ap)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
