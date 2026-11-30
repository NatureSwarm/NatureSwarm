#!/usr/bin/env python3
"""Analysis of round 39, the message board without a central organizer (registrations/plan_r39_message_board.md).

  python3 scripts/r39_board_analyze.py          (writes experiments/nc/r39_board/summary.json and summary.md)
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import math
from glob import glob
from pathlib import Path

import numpy as np

ROOT = paper_root()
NC = ROOT / "experiments/nc"
OUT = NC / "r39_board"
G25, G31 = "gemini-2.5-flash-lite", "gemini-3.1-flash-lite"
MODELS = [G25, G31]
PRICE = {G25: (0.10, 0.40), G31: (0.25, 1.50)}           # US$ per million input and output tokens (list prices)
NSW = "mosaic-11101-con-f10"


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return None


def files(design, m, w, n):
    if design in ("board", "board-recent30"):
        return glob(str(OUT / "rescue" / m / f"{w}-{n}" / design / "s*.json"))
    if design == "nsw":
        return (glob(str(NC / "frontier_span/span/rescue" / m / f"{w}-{n}" / NSW / "s*.json"))
                or glob(str(NC / "r34_conf10/rescue" / m / f"{w}-{n}" / NSW / "s*.json")))
    if design == "threshold" and n > 128:
        return glob(str(NC / "frontier_span/span/rescue" / m / f"{w}-{n}" / "threshold2-v2" / "s*.json"))
    d = {"coordinator": "hierarchy", "threshold": "threshold2-v2", "network-wide": "roost-v1"}[design]
    return glob(str(NC / "span/rescue" / m / f"{w}-{n}" / d / "s*.json"))


def episodes(design, m, w, n):
    out = {}
    for p in files(design, m, w, n):
        x = load(p)
        if x is None:
            continue
        s = int(Path(p).stem[1:])
        calls = x.get("calls") or []
        rows = [c for c in calls if isinstance(c, list) and len(c) > 4]
        pin = sum(c[3] for c in rows)
        pout = sum(c[4] for c in rows)
        assign = ((x["result"].get("span") or {}).get("assign")) or []
        site = [a for a in assign if a[3] == "site"]
        dup = sum(1 for a in site if a[6] > 0 and a[5] >= a[6])
        a_, b_ = PRICE[m]
        cross = sum(1 for a in site if a[8] >= 0 and a[7] != a[8])
        out[s] = dict(score=100 * x["result"]["score"], calls=len(rows), tok=pin / max(len(rows), 1),
                      usd=(pin * a_ + pout * b_) / 1e6, site=len(site), dup=dup, assign=len(assign), cross=cross,
                      coverage=100 * float(x["result"].get("coverage") or 0.0))
    return out


def boot_mean(v, B=10000, seed=0):
    v = np.asarray(v, float)
    b = np.random.default_rng(seed).choice(v, size=(B, len(v)), replace=True).mean(axis=1)
    return dict(mean=float(v.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)),
                p_le0=float((b <= 0).mean()), n=len(v))


def rescue():
    R = {"scale": {}, "large": {}, "capped": {}}
    designs = ["board", "nsw", "coordinator", "threshold", "network-wide"]
    for m in MODELS:
        for n in (8, 16, 32, 64, 128):
            for d in designs:
                e = {(w, s): v for w in ("simple", "complex") for s, v in episodes(d, m, w, n).items()}
                R["scale"][f"{m}|{n}|{d}"] = {f"{w}-{s}": v for (w, s), v in e.items()}
    for n in (128, 256, 512, 1024):
        for d in ("board", "nsw", "threshold", "board-recent30"):
            e = {(w, s): v for w in ("simple", "complex") for s, v in episodes(d, G25, w, n).items()}
            R["large"][f"{G25}|{n}|{d}"] = {f"{w}-{s}": v for (w, s), v in e.items()}
    return R


def mean_of(cell, key="score"):
    v = [x[key] for x in cell.values()]
    return (float(np.mean(v)), len(v)) if v else (None, 0)


def tests(R):
    T = {}
    # B1: slope of the board on log2 team size, bootstrap over (model, world, seed) clusters
    clusters = {}
    for m in MODELS:
        for n in (8, 16, 32, 64, 128):
            for k, v in R["scale"][f"{m}|{n}|board"].items():
                clusters.setdefault((m, k), []).append((math.log2(n), v["score"]))
    keys = sorted(clusters)
    if keys:
        def slope(ks):
            xy = [p for k in ks for p in clusters[k]]
            x, y = np.array([a for a, _ in xy]), np.array([b for _, b in xy])
            return float(np.polyfit(x, y, 1)[0])
        rng = np.random.default_rng(1)
        bs = [slope([keys[i] for i in rng.integers(0, len(keys), len(keys))]) for _ in range(4000)]
        T["B1_board_slope_per_doubling"] = dict(slope=slope(keys), lo=float(np.percentile(bs, 2.5)),
                                                hi=float(np.percentile(bs, 97.5)), p_ge0=float(np.mean(np.array(bs) >= 0)),
                                                clusters=len(keys))
    # for comparison (descriptive): the same slope for the other designs of the scale study, both Gemini models
    T["slopes"] = {}
    for d in ("board", "nsw", "coordinator", "threshold", "network-wide"):
        xy = [(math.log2(n), v["score"]) for m in MODELS for n in (8, 16, 32, 64, 128)
              for v in R["scale"][f"{m}|{n}|{d}"].values()]
        if len(xy) > 10:
            T["slopes"][d] = float(np.polyfit([a for a, _ in xy], [b for _, b in xy], 1)[0])
    # B2: NatureSwarm minus board at 128, paired by model, world, seed
    pairs = []
    for m in MODELS:
        b, s = R["scale"][f"{m}|128|board"], R["scale"][f"{m}|128|nsw"]
        pairs += [s[k]["score"] - b[k]["score"] for k in b if k in s]
    if pairs:
        T["B2_nsw_minus_board_128"] = boot_mean(pairs)
    # B3: prompt tokens per call by size
    T["B3_tokens"] = {f"{m}|{d}": {n: mean_of(R["scale"][f"{m}|{n}|{d}"], "tok")[0] for n in (8, 16, 32, 64, 128)}
                      for m in MODELS for d in ("board", "nsw", "coordinator")}
    # B4: share of site assignments to sites already covered, 128 drones
    T["B4_dup_share_128"] = {}
    for m in MODELS:
        for d in ("board", "nsw", "coordinator", "network-wide"):
            c = R["scale"][f"{m}|128|{d}"]
            site, dup = sum(v["site"] for v in c.values()), sum(v["dup"] for v in c.values())
            T["B4_dup_share_128"][f"{m}|{d}"] = (100 * dup / site) if site else None
    # post hoc (found after the runs; not a registered prediction): where board drones went, 128 drones
    T["posthoc_128"] = {}
    for m in MODELS:
        for d in ("board", "nsw", "coordinator", "network-wide", "threshold"):
            c = R["scale"][f"{m}|128|{d}"]
            asg, site, cross = (sum(v[k] for v in c.values()) for k in ("assign", "site", "cross"))
            T["posthoc_128"][f"{m}|{d}"] = dict(site_share=100 * site / max(asg, 1), cross_district=100 * cross / max(site, 1),
                                                coverage=float(np.mean([v["coverage"] for v in c.values()])))
    return T


def pandemic():
    P = ROOT / "experiments/pandemic"
    out = {}

    def rec(stage, m, n, d, s):
        return load(P / stage / m / f"dallas-{n}" / d / f"s{s}.json")
    for n in (16, 32, 64, 256, 1024):
        for s in (400, 401, 402):
            base = rec("p6", "rule", n, "none", s)
            if base is None:
                continue
            bv, ba = base["result"]["variant_infections"], base["result"]["all_infections"]
            for m in MODELS + ["rule"]:
                for d, st in (("board-all", "r39"), ("swarm4", "p6"), ("coordinator", "p6"), ("detect", "p6")):
                    if (m == "rule") != (d == "detect"):
                        continue
                    r = rec(st, m, n, d, s)
                    if r is None:
                        continue
                    out[f"{m}|{n}|{d}|{s}"] = dict(variant=100 * (1 - r["result"]["variant_infections"] / bv),
                                                   all=100 * (1 - r["result"]["all_infections"] / ba),
                                                   tok=((r.get("llm") or {}).get("prompt_tokens", 0)
                                                        / max((r.get("llm") or {}).get("calls", 1), 1)),
                                                   usd=(r.get("llm") or {}).get("api_cost_usd", 0.0))
    T = {}
    ps = []
    for n in (256, 1024):
        pairs = [out[f"{m}|{n}|swarm4|{s}"]["variant"] - out[f"{m}|{n}|board-all|{s}"]["variant"]
                 for m in MODELS for s in (400, 401, 402)
                 if f"{m}|{n}|swarm4|{s}" in out and f"{m}|{n}|board-all|{s}" in out]
        if pairs:
            T[f"B5_{n}"] = boot_mean(pairs)
            ps.append((T[f"B5_{n}"]["p_le0"], f"B5_{n}"))
    ps.sort()
    for i, (p, k) in enumerate(ps):                       # Holm over the two sizes
        T[k]["p_holm"] = min(1.0, max(p * (len(ps) - j) for j, (p, _) in enumerate(ps[: i + 1])))
    return out, T


def disrupt():
    out = {}
    for m in MODELS:
        for mission in ("rescue-clustered", "rescue-basefail", "rescue-blackout", "rescue-misinfo"):
            for d, root in (("board", OUT / "disrupt"), ("hierarchy", NC / "e1_onehop/A"), ("con-f10", NC / "e1_onehop/A")):
                for p in glob(str(root / m / mission / d / "s*.json")):
                    x = load(p)
                    if x:
                        sc = x["result"]["score"] if "result" in x else x["score"]      # E1 records keep the score on top
                        out[f"{m}|{mission}|{d}|{Path(p).stem}"] = 100 * sc
    return out


ARGON_DIRS = {"board": [OUT / "argon/span/rescue/gemini-4-argon"],
              "nsw": [NC / "v30/P-frontier-own/span/rescue/gemini-4-argon",
                      NC / "v30/P-frontier-own/span/rescue/or_google_gemini-4-argon"],
              "coordinator": [NC / "strong_checks/span/rescue/or_google_gemini-4-argon"]}
ARGON_DESIGN = {"board": "board", "nsw": NSW, "coordinator": "hierarchy"}


def argon():
    """amendment A3: Gemini 4 Argon's board against its stored NatureSwarm (P-frontier-own) and coordinator (check A),
    span worlds, 32 to 128 drones, seeds 0 to 2. Cells: {design|world|n: {seed: dict(score, tok, usd)}}; tests B6
    (NatureSwarm minus board) and B7 (coordinator minus board), mean over 32 to 128 drones within each world instance,
    cluster bootstrap over instances, two-sided, Holm over the two."""
    cells = {}
    for d, dirs in ARGON_DIRS.items():
        for w in ("simple", "complex"):
            for n in (32, 64, 128):
                c = {}
                for base in dirs:
                    for f in sorted(glob(str(base / f"{w}-{n}" / ARGON_DESIGN[d] / "s*.json"))):
                        x = load(f)
                        if x is None or int(Path(f).stem[1:]) in c:
                            continue
                        rows = [r for r in x.get("calls") or [] if isinstance(r, list) and len(r) > 4]
                        c[int(Path(f).stem[1:])] = dict(score=100 * x["result"]["score"],
                                                        tok=sum(r[3] for r in rows) / max(len(rows), 1),
                                                        usd=(x.get("api") or {}).get("cost_usd", float("nan")),
                                                        calls=len(rows))
                cells[f"{d}|{w}|{n}"] = c
    tests = {}
    for key, comp in (("B6_nsw_minus_board", "nsw"), ("B7_coordinator_minus_board", "coordinator")):
        inst = []
        for w in ("simple", "complex"):
            for s in (0, 1, 2):
                diffs = [cells[f"{comp}|{w}|{n}"][s]["score"] - cells[f"board|{w}|{n}"][s]["score"] for n in (32, 64, 128)
                         if s in cells[f"{comp}|{w}|{n}"] and s in cells[f"board|{w}|{n}"]]
                if diffs:
                    inst.append(float(np.mean(diffs)))
        if len(inst) >= 2:
            b = boot_mean(inst)
            b["p_two"] = float(min(1.0, 2 * min(b["p_le0"], 1 - b["p_le0"])))
            tests[key] = b
    if len(tests) == 2:                       # Holm over B6 and B7
        ks = sorted(tests, key=lambda k: tests[k]["p_two"])
        prev = 0.0
        for i, k in enumerate(ks):
            prev = max(prev, min(1.0, (2 - i) * tests[k]["p_two"]))
            tests[k]["p_holm"] = prev
    return dict(cells=cells, tests=tests)


def main():
    R = rescue()
    T = tests(R)
    PD, PT = pandemic()
    D = disrupt()
    A = argon()
    summ = {"rescue": R, "tests": T, "pandemic": PD, "pandemic_tests": PT, "disrupt": D, "argon": A}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    L = ["# Round 39: message board without a central organizer (plan paper_nc/notes/plan_r39_message_board.md)\n",
         "## RescueEnv, district worlds (victims rescued, %, mean over worlds and seeds; n episodes)\n",
         "| model | design | 8 | 16 | 32 | 64 | 128 |", "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for d in ("board", "nsw", "coordinator", "threshold", "network-wide"):
            cells = []
            for n in (8, 16, 32, 64, 128):
                v, k = mean_of(R["scale"][f"{m}|{n}|{d}"])
                cells.append("-" if v is None else f"{v:.1f} ({k})")
            L.append(f"| {m} | {d} | " + " | ".join(cells) + " |")
    L += ["", "## 128 to 1,024 drones, Gemini 2.5 Flash-Lite (rescued %, prompt tokens per call, US$ per episode)\n",
          "| design | 128 | 256 | 512 | 1024 |", "|---|---|---|---|---|"]
    for d in ("board", "board-recent30", "nsw", "threshold"):
        cells = []
        for n in (128, 256, 512, 1024):
            c = R["large"][f"{G25}|{n}|{d}"]
            v, k = mean_of(c)
            cells.append("-" if v is None else f"{v:.1f} ({k}); {mean_of(c, 'tok')[0]:,.0f} tok; ${mean_of(c, 'usd')[0]:.2f}")
        L.append(f"| {d} | " + " | ".join(cells) + " |")
    L += ["", "## Tests", "```", json.dumps(T, indent=1, default=str), "```", "", "## PandemicEnv (variant averted %, mean over seeds)\n",
          "| model | design | 16 | 32 | 64 | 256 | 1024 |", "|---|---|---|---|---|---|---|"]
    for m in MODELS + ["rule"]:
        for d in ("board-all", "swarm4", "coordinator", "detect"):
            cells = []
            for n in (16, 32, 64, 256, 1024):
                v = [PD[k]["variant"] for k in PD if k.startswith(f"{m}|{n}|{d}|")]
                cells.append(f"{np.mean(v):.1f} ({len(v)})" if v else "-")
            if any(c != "-" for c in cells):
                L.append(f"| {m} | {d} | " + " | ".join(cells) + " |")
    L += ["", "```", json.dumps(PT, indent=1), "```", "", "## 8-drone disruptions (rescued %, mean over seeds)\n",
          "| model | mission | board | coordinator | NatureSwarm |", "|---|---|---|---|---|"]
    for m in MODELS:
        for mission in ("rescue-clustered", "rescue-basefail", "rescue-blackout", "rescue-misinfo"):
            row = []
            for d in ("board", "hierarchy", "con-f10"):
                v = [D[k] for k in D if k.startswith(f"{m}|{mission}|{d}|")]
                row.append(f"{np.mean(v):.1f} ({len(v)})" if v else "-")
            L.append(f"| {m} | {mission} | " + " | ".join(row) + " |")
    L += ["", "## Gemini 4 Argon, span worlds (amendment A3; rescued %, prompt tokens per call, US$ per episode; n)\n",
          "| design | world | 32 | 64 | 128 |", "|---|---|---|---|---|"]
    for d in ("board", "nsw", "coordinator"):
        for w in ("simple", "complex"):
            row = []
            for n in (32, 64, 128):
                c = A["cells"][f"{d}|{w}|{n}"]
                row.append("-" if not c else f"{np.mean([v['score'] for v in c.values()]):.1f}; "
                           f"{np.mean([v['tok'] for v in c.values()]):,.0f} tok; "
                           f"${np.mean([v['usd'] for v in c.values()]):.2f} ({len(c)})")
            L.append(f"| {d} | {w} | " + " | ".join(row) + " |")
    L += ["", "```", json.dumps(A["tests"], indent=1), "```"]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
