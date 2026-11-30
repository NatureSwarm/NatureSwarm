#!/usr/bin/env python3
"""Round 18, analysis B2 (after the re-review by Gemini 4 Carbon and Gemini 4 Hydrogen): two checks the referees asked
for, on stored data only (no model call).

Part 1. The comparison of the law with the 15 other forms (scripts/nc_laws.py candidates and validate, unchanged) on
the coordinator's own score: the same stored points (experiments/nc/laws/span_points.csv, the 'raw' set of
scripts/nc_laws.py span_sets), with D replaced by S_c and the comparator set to zero. The stored comparison on D is
recomputed beside it as a check (its mean errors must equal experiments/nc/laws/span_validation_summary.csv).

Part 2. The law in the shared-area world (experiments/nc/shared_area: one area and one base for every drone, so no
order can send a drone into another district): the coordinator's score at 8 to 64 drones, Gemini 2.5 Flash-Lite and
Gemini 3.1 Flash-Lite, both world types, seeds 0-2; the law fitted on 8 to 32 drones and its prediction for 64; the
same model's response-threshold drones; the share of site orders to sites that already had enough drones.

  python3 experiments/law_r18/b2_forms_and_shared.py
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import nc_laws as NL  # noqa: E402

OUT = paper_root() / "experiments/law_r18"


def forms():
    P = NL.add_price(pd.read_csv(ROOT / "experiments/nc/laws/span_points.csv"))
    raw = NL.span_sets(P)["raw"]
    NL.NREF[0] = 8.0
    res = {}
    for label, S in (("D (stored form)", raw), ("S (own score)", raw.assign(D=raw.S_c, S_b=0.0))):
        rows = []
        for pr, nf in (("lomo", 32), ("extrap", 32)):
            e = NL.validate(S, NL.candidates(), pr, nf)
            e["protocol_fit"] = f"{pr}-{nf}"
            rows.append(e)
        E = pd.concat(rows, ignore_index=True)
        res[label] = E
    return res


def shared():
    out = []
    for m in ("gemini-2.5-flash-lite", "gemini-3.1-flash-lite"):
        rec = {"model": m}
        for d in ("hierarchy", "threshold2-v2"):
            S, dup = {}, {}
            for n in (8, 16, 32, 64):
                per, dp = [], []
                for w in ("simple", "complex"):
                    v, q = [], []
                    for f in sorted(glob.glob(str(ROOT / f"experiments/nc/shared_area/{m}/{w}-{n}/{d}/s*.json"))):
                        r = json.loads(Path(f).read_text())
                        v.append(float(r["result"]["score"]))
                        if d == "hierarchy":
                            sites = [a for a in r["result"]["span"]["assign"] if a[3] == "site"]
                            q.append(float(np.mean([a[5] >= a[6] > 0 for a in sites])) if sites else 0.0)
                    assert len(v) == 3, (m, w, n, d, len(v))
                    per.append(np.mean(v))
                    if q:
                        dp.append(np.mean(q))
                S[n] = float(np.mean(per))
                if dp:
                    dup[n] = float(np.mean(dp))
            rec[d] = S
            if d == "hierarchy":
                rec["dup"] = dup
                xs = [math.log2(n / 8) for n in (8, 16, 32)]
                b1, b0 = np.polyfit(xs, [S[n] for n in (8, 16, 32)], 1)
                rec["beta"] = -float(b1)
                rec["pred64"] = float(b0 + 3 * b1)
                rec["err64"] = S[64] - rec["pred64"]
        out.append(rec)
    return out


def main():
    F = forms()
    summ = {}
    for label, E in F.items():
        g = E.groupby(["protocol_fit", "candidate"]).err.apply(lambda s: float(np.mean(np.abs(s)))).unstack(0)
        summ[label] = g
        print(f"\n== mean absolute error on the larger teams, {label} (points)")
        print((g * 100).round(2).sort_values(g.columns[0]).to_string())
    S = shared()
    for r in S:
        print(f"\n{r['model']} shared area: coordinator " + ", ".join(f"{n}: {v * 100:.1f}" for n, v in r["hierarchy"].items())
              + f"; threshold drones " + ", ".join(f"{n}: {v * 100:.1f}" for n, v in r["threshold2-v2"].items())
              + f"; law fitted on 8-32: beta {r['beta'] * 100:.1f}, predicted 64 {r['pred64'] * 100:.1f}, error "
              f"{r['err64'] * 100:+.1f}; orders to sites with enough drones " +
              ", ".join(f"{n}: {v * 100:.0f}%" for n, v in r["dup"].items()))
    (OUT / "b2_results.json").write_text(json.dumps(
        {"forms": {k: {c: {p: float(v) for p, v in row.items()} for c, row in g.iterrows()} for k, g in summ.items()},
         "shared_area": S}, indent=1))
    for k, E in F.items():
        E.to_csv(OUT / f"b2_forms_{'D' if k.startswith('D') else 'S'}.csv", index=False)


if __name__ == "__main__":
    main()
