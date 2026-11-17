"""Shared machinery of the experiment scripts: command line, grids, resume, spend cap and summaries.

Every experiment is a list of jobs (one episode each) and a function that runs one job. ``run`` executes the jobs,
writes one JSON file per episode under ``<out>/<model>/<cell>/<design>/s<seed>.json`` (an existing file is loaded and
never rerun, so an interrupted run resumes) and returns the records; ``summary`` prints the mean score of every cell
and design and writes ``summary.csv``.

Two ways to run every script:

* ``--smoke``: a small grid played by the model-free policies (``natureswarm.policies``). No key, no network, a few
  seconds. It checks that the code runs; its scores are not results of the paper.
* ``--models gemini-2.5-flash-lite,...``: language models. Keys are read from the environment (``GEMINI_API_KEY``,
  ``OPENROUTER_API_KEY``); every call is cached on disk, and ``--max-spend`` stops the run at a spending cap.
"""
from __future__ import annotations

import argparse
import csv
import json
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ..engine import CLASSIC, is_offline, make_client

SMALLER_MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b"]
ARGON = "or/google/gemini-4-argon"          # Gemini 4 Argon; "gemini-4-argon" reaches it through the Gemini API
MODEL_LABEL = {
    "gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
    "or/openai/gpt-oss-20b": "gpt-oss 20B", "or/google/gemma-3-12b-it": "Gemma 3 12B",
    "or/google/gemini-4-argon": "Gemini 4 Argon", "gemini-4-argon": "Gemini 4 Argon",
    "or/google/gemini-3.6-flash": "Gemini 3.6 Flash", "or/google/gemini-2.5-flash": "Gemini 2.5 Flash",
    "or/meta-llama/llama-4-maverick": "Llama 4 Maverick", "vllm/qwen3-8b": "Qwen3 8B",
    "vllm/llama3.1-8b": "Llama 3.1 8B Instruct", "vllm/olmo2-7b": "OLMo 2 7B Instruct",
    "vllm/mistral-7b": "Mistral 7B Instruct v0.3", CLASSIC: "model-free policies",
}
SMOKE_BANNER = ("Smoke run: every agent is played by a model-free policy (no language model, no key, no network).\n"
                "It checks that the experiment runs end to end. The scores below are NOT results of the paper.")


def config(name: str) -> dict:
    """The settings of an experiment, read from ``configs/<name>.json``: the paper items it reproduces, its test bed,
    designs, models, team sizes, worlds and seeds, and the grid of its smoke run. The file is the one place where an
    experiment's grid is written down; command-line options (--models, --seeds, --designs, ...) cut or replace it."""
    here = Path(__file__).resolve()
    for d in (here.parents[2] / "configs", here.parents[1] / "configs"):       # a clone; an installed wheel
        p = d / f"{name}.json"
        if p.is_file():
            return json.loads(p.read_text())
    raise FileNotFoundError(f"configs/{name}.json was not found next to the package")


def seeds_arg(s: str) -> list:
    """'0-2' -> [0, 1, 2]; '0,3,5' -> [0, 3, 5]."""
    out = []
    for part in str(s).split(","):
        if "-" in part.strip("-"):
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def ints_arg(s: str) -> list:
    return [int(x) for x in str(s).split(",") if x != ""]


def strs_arg(s: str) -> list:
    return [x for x in str(s).split(",") if x != ""]


def parser(name: str, description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=f"natureswarm experiment {name}", description=description,
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=f"The grid of the paper's run and of the smoke run: configs/{name}.json")
    ap.add_argument("--smoke", action="store_true", help="small offline run with the model-free policies (no key needed)")
    ap.add_argument("--models", default="", help="comma-separated model names (default: the experiment's models; "
                                                 "'classic' = model-free policies)")
    ap.add_argument("--seeds", default="", help="seeds, e.g. 0-2 or 0,1,2 (default: the experiment's seeds)")
    ap.add_argument("--out", default="", help=f"output directory (default: results/{name})")
    ap.add_argument("--parallel", type=int, default=0, help="episodes run at the same time (default: 1 offline, 8 with a model)")
    ap.add_argument("--concurrency", type=int, default=48, help="model calls in flight at the same time")
    ap.add_argument("--max-spend", type=float, default=0.0, help="stop starting episodes once this run's API spend on "
                                                                "uncached calls passes this many US$ (0 = no cap)")
    ap.add_argument("--max-output-tokens", type=int, default=0, help="reply budget per call (default: the paper's)")
    ap.add_argument("--plan", action="store_true", help="print the episodes this command would run and stop")
    ap.add_argument("--quiet", action="store_true", help="no line per episode")
    return ap


def models_of(args, default: list) -> list:
    if args.smoke and not args.models:
        return [CLASSIC]
    return strs_arg(args.models) if args.models else list(default)


def seeds_of(args, default: list, smoke: list = (0,)) -> list:
    if args.seeds:
        return seeds_arg(args.seeds)
    return list(smoke) if args.smoke else list(default)


def out_dir(args, name: str) -> Path:
    return Path(args.out) if args.out else Path("results") / (name + ("-smoke" if args.smoke else ""))


def episode_path(out: Path, job: dict) -> Path:
    return (Path(out) / job["model"].replace("/", "_") / str(job["cell"]) / str(job["design"]) / f"s{job['seed']}.json")


def engine_kw(args) -> dict:
    return {"max_output_tokens": args.max_output_tokens} if args.max_output_tokens else {}


def run(jobs: list, fn, args, out: Path, name: str) -> list:
    """Run every job (or load its stored record). fn(job, client) -> record (a dict with at least 'score')."""
    models = sorted({j["model"] for j in jobs})
    offline = all(is_offline(m) for m in models)
    if args.plan:
        todo = [j for j in jobs if not episode_path(out, j).exists()]
        print(f"{name}: {len(jobs)} episodes planned, {len(jobs) - len(todo)} stored in {out}, {len(todo)} to run")
        cells = defaultdict(int)
        for j in todo:
            cells[(j["model"], j["cell"])] += 1
        for (m, c), n in sorted(cells.items()):
            print(f"  {MODEL_LABEL.get(m, m):28s} {c:28s} {n} episodes")
        return []
    if offline:
        print(SMOKE_BANNER if args.smoke else "Model-free run (no language model). The scores are not results of the paper.")
    client = make_client(models, concurrency=args.concurrency)
    parallel = args.parallel or (1 if offline else 8)
    lock, stop = threading.Lock(), threading.Event()
    spent0 = _api_spend(client)
    recs, failed, t0 = [], 0, time.time()

    def one(job):
        p = episode_path(out, job)
        if p.exists():
            return json.loads(p.read_text())
        if stop.is_set():
            return None
        rec = fn(job, client)
        rec.update({k: v for k, v in job.items() if k not in rec})
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, default=str))
        tmp.rename(p)
        if args.max_spend and _api_spend(client) - spent0 >= args.max_spend:
            stop.set()
        return rec

    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {ex.submit(one, j): j for j in jobs}
        for k, f in enumerate(as_completed(futs), 1):
            j = futs[f]
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001 - report the episode and go on with the others
                failed += 1
                print(f"FAILED {j['model']} {j['cell']} {j['design']} s{j['seed']}: {type(e).__name__}: {str(e)[:300]}", flush=True)
                continue
            if r is None:
                continue
            with lock:
                recs.append(r)
            if not args.quiet:
                sc = r.get("score")
                print(f"[{k}/{len(jobs)}] {j['model']} {j['cell']} {j['design']} s{j['seed']}: "
                      f"score {'-' if sc is None else format(sc, '.3f')}, {r.get('llm', {}).get('calls', 0)} calls", flush=True)
    spent = _api_spend(client) - spent0
    tail = "" if offline else f"; API spend on uncached calls US${spent:.2f}"
    if stop.is_set():
        tail += f" (stopped by --max-spend {args.max_spend}: {len(jobs) - len(recs) - failed} episodes not run)"
    print(f"{name}: {len(recs)} episodes in {out} ({failed} failed), {time.time() - t0:.0f} s{tail}")
    episodes_csv(recs, out)
    if failed and not recs:
        raise SystemExit(1)
    return recs


def episodes_csv(recs: list, out: Path) -> None:
    """<out>/episodes.csv: one line per episode (model, cell, design, seed, score, calls, tokens, list-price cost)."""
    if not recs:
        return
    Path(out).mkdir(parents=True, exist_ok=True)
    fields = ["model", "cell", "design", "seed", "score", "calls", "prompt_tokens", "output_tokens", "cost_usd"]
    with open(Path(out) / "episodes.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        for r in sorted(recs, key=lambda r: (str(r.get("model")), str(r.get("cell")), str(r.get("design")), r.get("seed", 0))):
            llm = r.get("llm") or {}
            w.writerow([r.get("model"), r.get("cell"), r.get("design"), r.get("seed"), r.get("score"), llm.get("calls"),
                        llm.get("prompt_tokens"), llm.get("output_tokens"), llm.get("cost_usd")])


def _api_spend(client) -> float:
    if client is None:
        return 0.0
    return float(client.stats.snapshot()["total"].get("api_cost_usd", 0.0))


def mean(xs):
    xs = [x for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def summary(recs: list, out: Path, rows=("model", "cell"), col: str = "design", value: str = "score",
            title: str = "Mean score", scale: float = 100.0, extra: tuple = ()) -> list:
    """Print the mean of `value` (times `scale`) by rows and designs, and write <out>/summary.csv with one line per
    row, design and the number of episodes."""
    if not recs:
        return []
    groups = defaultdict(list)
    for r in recs:
        groups[tuple(r.get(k) for k in rows) + (r.get(col),)].append(r)
    cols = sorted({k[-1] for k in groups}, key=lambda d: (not str(d).startswith("coordinator"), str(d)))
    at_random = {r.get(col) for r in recs if ((r.get("policy") or {}).get("used") or {}).get("random")}
    table = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        rs = groups[key]
        row = {**dict(zip(rows, key[:-1])), col: key[-1], "episodes": len(rs), value: mean([r.get(value) for r in rs])}
        for e in extra:
            row[e] = mean([r.get(e) for r in rs])
        table.append(row)
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    by = {tuple(t[k] for k in rows): {} for t in table}
    for t in table:
        by[tuple(t[k] for k in rows)][t[col]] = t[value]
    head = [" / ".join(rows)] + [str(c) + ("*" if c in at_random else "") for c in cols]
    lines = [[" / ".join(MODEL_LABEL.get(str(x), str(x)) for x in key)] +
             [("-" if c not in vals or vals[c] != vals[c] else f"{scale * vals[c]:.1f}") for c in cols]
             for key, vals in by.items()]
    widths = [max(len(str(r[i])) for r in [head] + lines) for i in range(len(head))]
    unit = " (0 to 100)" if scale == 100.0 else ""
    print(f"\n{title}{unit}; rows: {', '.join(rows)}; columns: {col}")
    for r in [head] + lines:
        print("  ".join(str(x).ljust(w) if i == 0 else str(x).rjust(w) for i, (x, w) in enumerate(zip(r, widths))))
    if at_random:
        print("* no rule-based policy reads some or all prompts of this design; they were answered with a valid option "
              "drawn at random")
    print(f"(table written to {Path(out) / 'summary.csv'})")
    return table


def policy_note(recs: list) -> None:
    """For model-free runs: say how many prompts no rule could read (answered at random)."""
    used, fb = defaultdict(int), 0
    for r in recs:
        p = r.get("policy") or {}
        fb += p.get("random_fallbacks", 0)
        for k, v in (p.get("used") or {}).items():
            used[k] += v
    if used:
        total = sum(used.values())
        parts = ", ".join(f"{k} {v}" for k, v in sorted(used.items()))
        print(f"Prompts answered by each model-free policy: {parts}" +
              (f" ({100.0 * used.get('random', 0) / total:.0f}% drawn at random: see natureswarm/policies.py)"
               if used.get("random") else ""))
