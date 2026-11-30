"""(f) The span-of-control law: fit on 8 to 32 drones, predict larger teams (paper Fig. 4c; Supplementary Note 11quation (1)).

D(N) is the coordinator's fraction of victims rescued minus that of the best decentralized design in the same cell
(per world, team size and seed the best of the bee design, NatureSwarm with network-wide sharing and response-threshold drones). The
law D(N) = D_8 - beta log2(N / 8) is fitted by least squares on 8, 16 and 32 drones; N* = 8 * 2^(D_8 / beta) is the
team size from which the coordinator stays behind.

Without --runs the script fits the law to the D(N) of the paper's seven models (natureswarm/data/span_law_points.csv,
copied from the results ledger) and prints, for each model, D_8, beta, the predicted and the observed N*, and the
prediction for every larger team with its 95% interval. This needs no model and no key.

With --runs DIR it reads the episodes written by "natureswarm experiment rescue-scaling --out DIR", computes D(N)
for every coordinator model, fits the law with a bootstrap over seeds and compares its predictions with the larger
teams found in DIR. --comparator-models names the models whose decentralized designs are the comparator of a
coordinator model that has none of its own (the paper compares Gemini 4 Argon's coordinator with the three smaller
models' drones).

    natureswarm experiment span-law                       # the paper's points
    natureswarm experiment span-law --smoke               # the same, then a mechanical check on model-free episodes
    natureswarm experiment span-law --runs results/rescue-scaling
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import law
from . import common as C

NAME = "span-law"
CFG = C.config(NAME)                                       # configs/span-law.json
COMPARATORS = tuple(CFG["comparators"])


def load(runs: Path) -> list:
    recs = []
    for p in sorted(Path(runs).rglob("s*.json")):
        try:
            r = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if r.get("env") == "rescueenv" and r.get("world") and not r.get("coupling"):
            recs.append(r)
    return recs


def curves(recs: list, model: str, comparator_models: list = None, coordinator: str = "coordinator") -> dict:
    """{(world, N, seed): (coordinator score, comparator score)} for one coordinator model."""
    co = {(r["world"], r["n_drones"], r["seed"]): r["score"] for r in recs
          if r["design"] == coordinator and r["model"] == model}
    models = comparator_models or [model]
    per = {}
    for d in COMPARATORS:
        cells = {}
        for r in recs:
            if r["design"] == d and r["model"] in models:
                cells.setdefault((r["world"], r["n_drones"], r["seed"]), []).append(r["score"])
        per[d] = {k: float(np.mean(v)) for k, v in cells.items()}
    have = [d for d in COMPARATORS if per[d]]
    if not have:
        return {}
    keys = set.intersection(*[set(per[d]) for d in have])
    return {k: (co[k], max(per[d][k] for d in have)) for k in co if k in keys}


def report_paper() -> list:
    rows = law.backtest()
    print("Span-of-control law fitted on 8 to 32 drones (the paper's seven models; D in fractions of victims rescued)\n")
    print(f"{'model':24s} {'D_8':>7s} {'beta':>7s} {'N* law':>12s} {'N* observed':>12s}   larger teams: predicted [95% interval] observed")
    inside = total = 0
    for r in rows:
        tests = "; ".join(f"{t['n']}: {t['predicted']:+.3f} [{t['interval'][0]:+.3f}, {t['interval'][1]:+.3f}] "
                          f"{t['observed']:+.3f}{'' if t['inside'] else ' (outside)'}" for t in r["tests"])
        print(f"{r['model']:24s} {r['D8']:+7.3f} {r['beta']:+7.3f} {r['n_star']:>12s} {r['n_star_observed']:>12s}   {tests}")
        inside += sum(t["inside"] for t in r["tests"])
        total += len(r["tests"])
    print(f"\n{inside} of {total} larger teams inside the interval. The intervals here hold the slope uncertainty only "
          "(mean points carry no seeds),\nwith tau from the other stored models. The paper's count, 15 of 17, is over nine "
          "models and teams of up to 1,024 drones,\nwith tau = 0.0487 per doubling beyond 32 drones "
          "(natureswarm.law.TAU_LAW_COMPARISON).")
    return rows


def report_runs(recs: list, comparator_models: list, B: int, out: Path) -> list:
    models = sorted({r["model"] for r in recs if r["design"] == "coordinator"})
    rows = []
    for m in models:
        own = any(r["model"] == m and r["design"] in COMPARATORS for r in recs)
        cur = curves(recs, m, None if own else comparator_models)
        if not cur:
            print(f"{m}: no cell with both the coordinator and a decentralized design")
            continue
        ns, D = law.d_by_size(cur)
        f = law.fit(ns, D)
        fits = law.boot_fits({k: v for k, v in cur.items() if k[1] in law.CAL_SIZES}, B)
        xc, kind = law.crossing(ns, D)
        row = {"model": m, "sizes": ns, "D": D, "D8": f.D8, "beta": f.beta,
               "n_star": law.describe_nstar(f.n_star, f.n_star_kind, max(ns)),
               "n_star_observed": law.describe_nstar(2 ** xc if kind == "in" else float("inf"), kind, max(ns)), "tests": []}
        for n in ns:
            if n > max(law.CAL_SIZES):
                p = law.predictive(f.D8, f.beta, n, law.TAU_FOUR_STORED, fits)
                row["tests"].append({"n": n, "predicted": p["point"], "interval": p["pi"], "observed": D[ns.index(n)],
                                     "inside": p["pi"][0] <= D[ns.index(n)] <= p["pi"][1]})
        rows.append(row)
        print(f"{C.MODEL_LABEL.get(m, m)}: D(N) " + ", ".join(f"{n}: {d:+.3f}" for n, d in zip(ns, D)))
        print(f"  D_8 {f.D8:+.3f}, beta {f.beta:+.3f} per doubling, N* (law) {row['n_star']}, N* (observed) {row['n_star_observed']}")
        for t in row["tests"]:
            print(f"  {t['n']} drones: predicted {t['predicted']:+.3f} [{t['interval'][0]:+.3f}, {t['interval'][1]:+.3f}], "
                  f"observed {t['observed']:+.3f}{'' if t['inside'] else ' (outside)'}")
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "span_law.json").write_text(json.dumps(rows, indent=1))
    print(f"(fits written to {Path(out) / 'span_law.json'})")
    return rows


def main(argv=None) -> int:
    ap = C.parser(NAME, __doc__)
    ap.add_argument("--runs", default="", help="directory of rescue-scaling episodes (default: the paper's points)")
    ap.add_argument("--comparator-models", default=",".join(CFG["comparator_models"]),
                    help="models whose decentralized designs are the comparator for coordinator models without their own")
    ap.add_argument("--boot", type=int, default=CFG["bootstrap_resamples"], help="bootstrap resamples of the calibration fit")
    args = ap.parse_args(argv)
    out = C.out_dir(args, NAME)
    if args.plan:
        print(f"{NAME}: no model call. " + (f"Fits the law to the episodes under {args.runs}." if args.runs else
              "Fits the law to the paper's points" + (" and to a small model-free scaling run." if args.smoke else ".")))
        return 0
    if args.runs:
        recs = load(Path(args.runs))
        if not recs:
            raise SystemExit(f"no rescue-scaling episodes under {args.runs}")
        report_runs(recs, C.strs_arg(args.comparator_models), args.boot, out)
        return 0
    rows = report_paper()
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "span_law_paper_points.json").write_text(json.dumps(rows, indent=1))
    if args.smoke:
        from . import rescue_scaling
        runs = out / "episodes"
        print("\nMechanical check of the episode path (model-free policies; the fit below means nothing):")
        rescue_scaling.main(["--smoke", "--sizes", "8,16,32,64", "--seeds", "0", "--quiet", "--out", str(runs),
                             "--designs", "coordinator,response-threshold,natureswarm,bee"])
        report_runs(load(runs), [], 200, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
