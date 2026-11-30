#!/usr/bin/env python3
"""Analysis of the registered real-time study in worlds whose victims grow with the team
(registrations/prereg_r29_rt_shared.md). H1: Argon's NatureSwarm minus Argon's coordinator, 32 and 64 drones (16
cells) > 0. H2: Flash-Lite response-threshold drones minus Argon's coordinator, 16 to 64 drones (24 cells) > 0. H3:
solitary drones' mean with 32 and 64 drones (16 episodes) < 0.90. Bootstrap over cells (episodes for H3), 10,000
resamples, one-sided p, Holm over H1 to H3. Writes experiments/nc/r29_rt_shared/results.json and results.md.
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import random
import statistics as st
from pathlib import Path

ROOT = paper_root()
EP = ROOT / "experiments/nc/r29_rt_shared/episodes"
ARGON, CHEAP = "gemini-4-argon", "gemini-2.5-flash-lite"
WORLDS, SEEDS, B = ("clustered", "wildfire"), (0, 1, 2, 3), 10000
ARMS = {"A": (ARGON, "hierarchy"), "AM": (ARGON, "mosaic-11101-con-f10"), "T": (CHEAP, "threshold2-v2"),
        "M": (CHEAP, "mosaic-11101-con-f10"), "L": (CHEAP, "solitary")}
LABEL = {"A": "Argon's coordinator", "AM": "NatureSwarm, Argon", "T": "response-threshold drones, Flash-Lite",
         "M": "NatureSwarm, Flash-Lite", "L": "solitary drones, Flash-Lite"}


def rec(arm, w, n, s):
    m, d = ARMS[arm]
    p = EP / m / f"rt-shared-{w}-{n}" / d / f"s{s}.json"
    return json.loads(p.read_text()) if p.exists() else None


def score(arm, w, n, s):
    r = rec(arm, w, n, s)
    return None if r is None else r["result"]["score"]


def boot(vals, rng):
    reps = sorted(st.mean(rng.choice(vals) for _ in vals) for _ in range(B))
    return st.mean(vals), reps[int(0.025 * B)], reps[int(0.975 * B) - 1], reps


def main():
    rng = random.Random(2911)
    cells = lambda sizes: [(w, n, s) for n in sizes for w in WORLDS for s in SEEDS]  # noqa: E731
    out, tests = {}, {}
    d1 = [score("AM", *c) - score("A", *c) for c in cells((32, 64)) if score("AM", *c) is not None and score("A", *c) is not None]
    o, lo, hi, reps = boot(d1, rng)
    tests["H1"] = dict(est=o, lo=lo, hi=hi, n=len(d1), p=sum(r <= 0 for r in reps) / B, dir=sum(x > 0 for x in d1))
    d2 = [score("T", *c) - score("A", *c) for c in cells((16, 32, 64)) if score("T", *c) is not None and score("A", *c) is not None]
    o, lo, hi, reps = boot(d2, rng)
    tests["H2"] = dict(est=o, lo=lo, hi=hi, n=len(d2), p=sum(r <= 0 for r in reps) / B, dir=sum(x > 0 for x in d2))
    s3 = [score("L", *c) for c in cells((32, 64)) if score("L", *c) is not None]
    o, lo, hi, reps = boot(s3, rng)
    tests["H3"] = dict(est=o, lo=lo, hi=hi, n=len(s3), p=sum(r >= 0.90 for r in reps) / B, dir=sum(x < 0.9 for x in s3))
    ps = sorted(tests.items(), key=lambda kv: kv[1]["p"])
    for i, (k, v) in enumerate(ps):
        v["holm"] = min(1.0, max(v2["p"] * (3 - j) for j, (_, v2) in enumerate(ps[:i + 1])))
        v["supported"] = v["holm"] < 0.05
    out["tests"] = tests
    tab, wait, half, usd = {}, {}, {}, 0.0
    for a in ARMS:
        for n in (16, 32, 64):
            rs = [rec(a, w, n, s) for w in WORLDS for s in SEEDS]
            rs = [r for r in rs if r]
            if not rs:
                continue
            tab[f"{a}|{n}"] = round(100 * st.mean(r["result"]["score"] for r in rs), 1)
            wait[f"{a}|{n}"] = round(100 * st.mean(r["result"].get("realtime", {}).get("wait_share", 0) for r in rs), 1)
            usd += sum((r.get("api") or {}).get("cost_usd", 0) for r in rs)
    out.update(by_size=tab, wait_share=wait, api_usd=round(usd, 2))
    (ROOT / "experiments/nc/r29_rt_shared/results.json").write_text(json.dumps(out, indent=1))
    L = ["# Real time in one area whose victims grow with the team (registered)", "",
         "Registration: paper_nc/notes/prereg_r29_rt_shared.md. Analysis: scripts/r29_rt_shared.py.", "",
         "| test | estimate [95% CI] | units in the predicted direction | p (one-sided) | Holm | supported |",
         "|---|---|---|---|---|---|"]
    for k in ("H1", "H2", "H3"):
        v = tests[k]
        L.append(f"| {k} | {v['est']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] | {v['dir']} / {v['n']} | {v['p']:.4f} | "
                 f"{v['holm']:.4f} | {'yes' if v['supported'] else 'no'} |")
    L += ["", "Victims rescued (%), mean of both worlds and seeds 0 to 3 (time waiting for orders, % of drone time):", "",
          "| arm | 16 | 32 | 64 |", "|---|---|---|---|"]
    for a in ARMS:
        L.append(f"| {LABEL[a]} | " + " | ".join(
            (f"{tab[f'{a}|{n}']:.1f} ({wait[f'{a}|{n}']:.0f})" if f"{a}|{n}" in tab else "-") for n in (16, 32, 64)) + " |")
    L += ["", f"API spend of the stored episodes US${out['api_usd']:.2f}."]
    (ROOT / "experiments/nc/r29_rt_shared/results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
