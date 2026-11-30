#!/usr/bin/env python3
"""Analysis of the harder held-out tier of NatureEnv, as fixed in paper_nmi/notes/prereg_natureenv_hard.md.

  python3 scripts/nc_hard_analyse.py [--boot 10000] [--root experiments/nc/hard/main]

Reads experiments/nc/hard/main/<model>/<mission>/<design>/s<seed>.json and writes
experiments/nc/hard/RESULTS_HARD.md and experiments/nc/hard/results_hard.json.

Primary outcome: the normalized score of an episode. Nest-site selection and migration: the mission's score.
Competition: the colony's share of the food. trail-maze and forage-risk: food divided by the most food any of the seven
designs collected with any of the four models on that mission and seed.
Primary comparisons: each of the six other designs minus the coordinator, and minus solitary; paired over the cells of
mission, model and seed; 95% two-way cluster bootstrap (missions and models resampled, seeds within; the function of
scripts/nc_robust_stats.py) and a Holm correction over each family of six.
Secondary measures are descriptive. Engineering episodes are stored elsewhere and never read here.
Author: Kunlun Zhu.
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import nc_robust_stats as RS  # noqa: E402

DESIGNS = ["solitary", "bee", "ant", "flock", "hierarchy", "broadcast", "roost-v3"]
NAME = {"solitary": "solitary", "bee": "bee", "ant": "ant", "flock": "flock", "hierarchy": "coordinator",
        "broadcast": "broadcast", "roost-v3": "team-wide NatureSwarm"}
MODELS = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
          "or/openai/gpt-oss-20b": "gpt-oss 20B", "or/google/gemma-3-12b-it": "Gemma 3 12B"}
MISSIONS = ["nest-k12-rival", "nest-k12-glimpse", "trail-maze", "forage-risk", "compete-flux-vs-hierarchy",
            "compete-flux-vs-broadcast", "migrate-f30-barrier", "migrate-f30-crosswind"]
BASE = {"nest-k12-rival": "nest-k7-exposure", "nest-k12-glimpse": "nest-k7-static", "trail-maze": "trail-block",
        "forage-risk": "forage-patchy", "compete-flux-vs-hierarchy": "compete-patchy-vs-hierarchy",
        "compete-flux-vs-broadcast": "compete-patchy-vs-broadcast", "migrate-f30-barrier": "migrate-f30-hawks",
        "migrate-f30-crosswind": "migrate-f30-hawks"}
SEEDS = [20, 21, 22]
MINUS = "−"


def f3(v, signed=False):
    if v is None or not np.isfinite(v):
        return ""
    s = f"{abs(v):.3f}"
    return (MINUS if v < 0 else ("+" if signed else "")) + s


def load(root: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(root.glob("*/*/*/s*.json")):
        d = json.loads(f.read_text())
        if d.get("engineering"):
            raise SystemExit(f"an engineering episode is stored in the main directory: {f}")
        r = d["result"]
        row = {"model": d["model"], "mission": d["mission"], "family": d["family"], "org": d["org"], "seed": d["seed"],
               "score": r.get("score"), "food": r.get("food"), "share": r.get("share"), "result": r,
               "calls": (d.get("llm") or {}).get("calls"), "cost": (d.get("llm") or {}).get("cost_usd"),
               "parse_failures": (d.get("llm") or {}).get("parse_failures", r.get("parse_failures"))}
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"no episode under {root}")
    # the pre-registered normalization
    top = df[df.mission.isin(["trail-maze", "forage-risk"])].groupby(["mission", "seed"]).food.max()
    norm = []
    for r in df.itertuples():
        if r.family in ("nest", "migrate"):
            norm.append(r.score)
        elif r.family == "compete" or r.mission.startswith("compete"):
            norm.append(r.share if r.share is not None and np.isfinite(r.share) else r.score)
        else:
            t = top.get((r.mission, r.seed), np.nan)
            norm.append(r.food / t if t and np.isfinite(t) and t > 0 else np.nan)
    df["norm"] = norm
    return df


def completeness(df: pd.DataFrame) -> list:
    have = set(zip(df.model, df.mission, df.org, df.seed))
    return [(mo, mi, o, s) for mo in MODELS for mi in MISSIONS for o in DESIGNS for s in SEEDS if (mo, mi, o, s) not in have]


def paired(df: pd.DataFrame, ref: str) -> pd.DataFrame:
    piv = df.pivot_table(index=["model", "mission", "seed"], columns="org", values="norm")
    rows = []
    for o in DESIGNS:
        if o == ref or o not in piv or ref not in piv:
            continue
        d = (piv[o] - piv[ref]).dropna().rename("diff").reset_index()
        d["org"] = o
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def family(df: pd.DataFrame, ref: str, B: int) -> list:
    P = paired(df, ref)
    out = []
    for o in [x for x in DESIGNS if x != ref]:
        d = P[P.org == o]
        if d.empty:
            continue
        b = RS.cluster_boot(d, B, seed=0)
        out.append({"design": o, "ref": ref, "cells": int(len(d)), "wins": int((d["diff"] > 1e-9).sum()),
                    "losses": int((d["diff"] < -1e-9).sum()), **{k: b[k] for k in ("est", "lo", "hi", "p")}})
    for row, ph in zip(out, RS.holm([r["p"] for r in out])):
        row["p_holm"] = ph
    return out


def per_mission(df: pd.DataFrame, ref: str) -> pd.DataFrame:
    P = paired(df, ref)
    return P.groupby(["mission", "org"])["diff"].mean().unstack("org").reindex(MISSIONS)[[o for o in DESIGNS if o != ref]]


def readings(df: pd.DataFrame, fam_c: list) -> list:
    """The three readings of the note, evaluated mechanically."""
    means = df.groupby("org").norm.mean().reindex(DESIGNS)
    best = means.idxmax()
    pos = [r for r in fam_c if r["lo"] > 0]
    swarm = next((r for r in fam_c if r["design"] == "roost-v3"), None)
    single = [r for r in fam_c if r["design"] in ("bee", "ant", "flock") and r["lo"] > 0]
    lead = (best == "hierarchy" or next((r for r in fam_c if r["design"] == best), {"lo": 1})["lo"] <= 0) and not pos
    favour = bool((swarm and swarm["lo"] > 0) or len(single) >= 2)
    out = [f"- Highest mean score over the eight missions: {NAME[best]} ({means[best]:.3f}); the coordinator's mean is {means['hierarchy']:.3f}.",
           f"- Designs whose difference from the coordinator is positive with an interval that excludes zero: {', '.join(NAME[r['design']] for r in pos) or 'none'}."]
    if lead:
        out.append("- Reading supported: in small teams with reliable links the coordinator leads, also when the tasks are harder "
                   "(its mean is the highest or within the interval of the highest design, and no design is ahead of it with an interval that excludes zero).")
    elif favour:
        out.append("- Reading supported: harder tasks favour nature-inspired designs (team-wide NatureSwarm, or at least two "
                   "single-mechanism designs, are ahead of the coordinator with intervals that exclude zero).")
    else:
        out.append("- Reading supported: the designs differ by mission; the pooled difference is inconclusive and the per-mission table is the result.")
    return out


def secondary(df: pd.DataFrame) -> list:
    L = []

    def tab(mission, cols, title):
        d = df[df.mission == mission]
        if d.empty:
            return
        L.extend(["", f"**{mission}** ({title}; mean over models and seeds)", "", "| design | " + " | ".join(c[0] for c in cols) + " |",
                  "|---|" + "---|" * len(cols)])
        for o in DESIGNS:
            g = d[d.org == o]
            if g.empty:
                continue
            vals = []
            for _, fn in cols:
                x = [fn(r) for r in g.result]
                x = [v for v in x if v is not None and np.isfinite(v)]
                vals.append(f"{np.mean(x):.2f}" if x else "")
            L.append(f"| {NAME[o]} | " + " | ".join(vals) + " |")

    g = lambda k, d=None: (lambda r: (float(r[k]) if r.get(k) is not None else d))          # noqa: E731

    def via(kind):
        """Birds that crossed the ridge through the pass a hawk watches (near), the safe pass (far) or round an end."""
        def fn(r):
            hawk = {p_["name"]: bool(p_.get("hawk")) for p_ in r.get("passes", [])}
            c = list((r.get("crossings") or {}).values())
            if kind == "near":
                return float(sum(1 for x in c if hawk.get(x) is True))
            if kind == "far":
                return float(sum(1 for x in c if hawk.get(x) is False))
            return float(sum(1 for x in c if x not in hawk))
        return fn

    def gap_trips(r):
        late = [v["name"] for v in (r.get("routes") or {}).values() if v.get("appears")]
        return float(sum((r.get("route_use") or {}).get(n, 0) for n in late))

    tab("nest-k12-rival", [("decision round", g("decision_round")), ("no agreement by the last round (the swarm split)", lambda r: float(r.get("how") == "plurality")),
                           ("best or its twin chosen", g("best_chosen")), ("support of the chosen cavity", g("support")),
                           ("score without the split rule", lambda r: float(r.get("unsplit_score", r["score"])))],
        "how the decision was reached")
    tab("nest-k12-glimpse", [("best cavity chosen", g("best_chosen")), ("decoy chosen", g("decoy_chosen")), ("decision round", g("decision_round"))],
        "accuracy under a short deadline")
    tab("trail-maze", [("share of trips from time step 32 on through the blocked stretch", g("blocked_share_after")), ("trips through the new gap", gap_trips),
                       ("food", g("food"))], "after the block")
    tab("forage-risk", [("failed trips per trip to a rich patch", lambda r: (r["attacks"] / r["risky_trips"]) if r.get("risky_trips") else None),
                        ("share of trips that go to a rich patch", lambda r: (r["risky_trips"] / len(r["trips"])) if r.get("trips") else None),
                        ("food", g("food"))], "risk taken")
    for m in ("compete-flux-vs-hierarchy", "compete-flux-vs-broadcast"):
        tab(m, [("food per forager, own colony", lambda r: r["food"] / r["size"] if r.get("size") else None),
                ("food per forager, rival", lambda r: r["rival_food"] / r["rival_size"] if r.get("rival_size") else None), ("share", g("share"))],
            "food per forager")
    tab("migrate-f30-barrier", [("arrived (share)", g("score")), ("birds through the near pass", via("near")), ("birds through the far pass", via("far")),
                                ("birds round an end", via("end")), ("birds lost", g("lost"))], "route past the ridge, of 10 birds")
    tab("migrate-f30-crosswind", [("arrived (share)", g("score")), ("birds lost", g("lost")), ("mean heading error (degrees)", g("heading_error"))],
        "drift")
    return L


def base_scores(models: list) -> pd.DataFrame | None:
    """Mean normalized score of the six organizations on the base missions in the stored main grid (other seeds)."""
    try:
        d = RS.natureenv(models)
    except Exception:
        return None
    col = "norm" if "norm" in d else ("score" if "score" in d else None)
    if col is None:
        return None
    return d[d.mission.isin(set(BASE.values()))].groupby(["mission", "org"])[col].mean().unstack("org")


def secondary_numbers(df: pd.DataFrame) -> dict:
    """The secondary measures that the Supplementary Note quotes, by design (means over models and seeds)."""
    def by(mission, fn):
        d = df[df.mission == mission]
        out = {}
        for o in DESIGNS:
            x = [fn(r) for r in d[d.org == o].result]
            x = [v for v in x if v is not None and np.isfinite(v)]
            out[o] = round(float(np.mean(x)), 4) if x else None
        return out
    d = df[df.mission == "nest-k12-rival"]
    split = {o: [int(sum(1 for r in d[d.org == o].result if r.get("how") == "plurality")), int((d.org == o).sum())] for o in DESIGNS}
    w = df[df.mission == "migrate-f30-crosswind"].groupby(["model", "org"]).norm.mean()
    return {"rival_split": split,
            "maze_blocked_share": by("trail-maze", lambda r: r.get("blocked_share_after")),
            "risk_share_of_trips": by("forage-risk", lambda r: (r["risky_trips"] / len(r["trips"])) if r.get("trips") else None),
            "risk_failed_per_trip": by("forage-risk", lambda r: (r["attacks"] / r["risky_trips"]) if r.get("risky_trips") else None),
            "barrier_lost": by("migrate-f30-barrier", lambda r: r.get("lost")),
            "crosswind_by_model": {m: {o: round(float(w[(m, o)]), 4) for o in DESIGNS if (m, o) in w.index} for m in MODELS}}


def results_nc(L: list, js: dict) -> None:
    """Put the tables into experiments/RESULTS_NC.md (the file the manuscript's numbers are traced to), with the
    scores also on the manuscript's 0 to 100 scale."""
    head = "## NatureEnv: harder held-out missions (pre-registered)"
    body = [head, "", "Source: `scripts/nc_hard_analyse.py`; plan: `paper_nmi/notes/prereg_natureenv_hard.md`; episodes: `experiments/nc/hard/main/`.", ""]
    for line in L[2:]:
        body.append(("#" + line) if line.startswith("## ") else line)
    pts = {o: 100 * js["all"][o] for o in js["designs"]}
    others = [pts[o] for o in js["designs"] if o not in ("hierarchy", "roost-v3")]
    sw = next(r for r in js["vs_coordinator"] if r["design"] == "roost-v3")
    body += ["", "### Score points (0 to 100) over the eight missions", "",
             "| design | score points | rounded |", "|---|---|---|"]
    body += [f"| {js['names'][o]} | {pts[o]:.1f} | {pts[o]:.0f} |" for o in js["designs"]]
    body += ["", f"The other five designs: {min(others):.1f} to {max(others):.1f} (rounded {min(others):.0f} to {max(others):.0f}). Team-wide NatureSwarm minus the "
             f"coordinator: {100 * sw['est']:+.1f} points [{100 * sw['lo']:+.1f}, {100 * sw['hi']:+.1f}]. Episodes: {js['episodes']}; missions: {len(js['missions'])}; "
             f"designs: {len(js['designs'])}; models: 4; seeds: 3.", ""]
    f = ROOT / "experiments/RESULTS_NC.md"
    s = f.read_text()
    if head in s:
        i = s.index(head)
        j = s.find("\n## ", i + len(head))
        s = s[:i].rstrip("\n") + "\n\n" + "\n".join(body) + ("\n" + s[j:] if j >= 0 else "\n")
    else:
        s = s.rstrip("\n") + "\n\n" + "\n".join(body) + "\n"
    f.write_text(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--root", default=str(ROOT / "experiments/nc/hard/main"))
    a = ap.parse_args()
    df = load(Path(a.root))
    missing = completeness(df)
    fam_c, fam_s = family(df, "hierarchy", a.boot), family(df, "solitary", a.boot)
    L = ["# Harder held-out tier of NatureEnv: results", "",
         "Plan: `paper_nmi/notes/prereg_natureenv_hard.md` (committed before the first episode). Written by `scripts/nc_hard_analyse.py`.", "",
         f"Episodes: {len(df)} of 672 ({len(missing)} missing); models: {', '.join(MODELS[m] for m in MODELS if m in set(df.model))}; "
         f"seeds: {sorted(int(s) for s in df.seed.unique())}; parse failures per episode: {df.parse_failures.dropna().mean() if df.parse_failures.notna().any() else float('nan'):.2f}; "
         f"list-price cost recorded: US${df.cost.dropna().sum():.2f}.", ""]
    if missing:
        L += ["Missing cells (model, mission, design, seed): " + "; ".join(", ".join(map(str, m)) for m in missing[:12]) + (" ..." if len(missing) > 12 else ""), ""]
    L += ["## Normalized score by mission and design (mean over four models and three seeds)", "",
          "| mission | " + " | ".join(NAME[o] for o in DESIGNS) + " |", "|---|" + "---|" * len(DESIGNS)]
    T = df.groupby(["mission", "org"]).norm.mean().unstack("org").reindex(MISSIONS)
    for m in MISSIONS:
        if m in T.index:
            L.append(f"| {m} | " + " | ".join(f3(T.loc[m].get(o, np.nan)) for o in DESIGNS) + " |")
    allm = df.groupby("org").norm.mean()
    L.append("| all eight | " + " | ".join(f3(allm.get(o, np.nan)) for o in DESIGNS) + " |")
    L += ["", "## Normalized score by model (mean over missions and seeds)", "", "| model | " + " | ".join(NAME[o] for o in DESIGNS) + " |",
          "|---|" + "---|" * len(DESIGNS)]
    M = df.groupby(["model", "org"]).norm.mean().unstack("org")
    for mo in MODELS:
        if mo in M.index:
            L.append(f"| {MODELS[mo]} | " + " | ".join(f3(M.loc[mo].get(o, np.nan)) for o in DESIGNS) + " |")
    for title, fam, ref in (("Primary comparison 1: each design minus the coordinator", fam_c, "hierarchy"),
                            ("Primary comparison 2: each design minus solitary", fam_s, "solitary")):
        L += ["", f"## {title}", "", "Paired over cells of mission, model and seed; two-way cluster bootstrap; Holm over the six comparisons.", "",
              "| design | cells | difference [95% CI] | higher / lower | p | Holm p |", "|---|---|---|---|---|---|"]
        for r in fam:
            L.append(f"| {NAME[r['design']]} | {r['cells']} | {f3(r['est'], True)} [{f3(r['lo'], True)}, {f3(r['hi'], True)}] | {r['wins']} / {r['losses']} | "
                     f"{r['p']:.4f} | {r['p_holm']:.4f} |")
        pm = per_mission(df, ref)
        L += ["", f"Mean paired difference from {NAME[ref]} by mission:", "", "| mission | " + " | ".join(NAME[o] for o in pm.columns) + " |",
              "|---|" + "---|" * len(pm.columns)]
        for m in MISSIONS:
            if m in pm.index:
                L.append(f"| {m} | " + " | ".join(f3(pm.loc[m, o], True) for o in pm.columns) + " |")
    L += ["", "## Which reading the pre-registered criteria support", ""] + readings(df, fam_c)
    L += ["", "## Secondary measures (descriptive, no test)"] + secondary(df)
    B = base_scores(list(MODELS))
    if B is not None and not B.empty:
        orgs = [o for o in DESIGNS if o in B.columns]
        L += ["", "## The base missions in the stored grids (same four models, other seeds; a description, not a paired test)", "",
              "| base mission | " + " | ".join(NAME[o] for o in orgs) + " |", "|---|" + "---|" * len(orgs)]
        for m in sorted(B.index):
            L.append(f"| {m} | " + " | ".join(f3(B.loc[m].get(o, np.nan)) for o in orgs) + " |")
    out = ROOT / "experiments/nc/hard"
    (out / "RESULTS_HARD.md").write_text("\n".join(L) + "\n")
    js = {"episodes": int(len(df)), "missing": len(missing), "designs": DESIGNS, "names": NAME, "missions": MISSIONS,
          "by_mission": {m: {o: (None if not np.isfinite(T.loc[m].get(o, np.nan)) else round(float(T.loc[m][o]), 4)) for o in DESIGNS} for m in MISSIONS if m in T.index},
          "all": {o: round(float(allm[o]), 4) for o in DESIGNS if o in allm}, "vs_coordinator": fam_c, "vs_solitary": fam_s,
          "cells": df.drop(columns=["result"]).to_dict(orient="records")}
    js["secondary"] = secondary_numbers(df)
    (out / "results_hard.json").write_text(json.dumps(js, indent=1, default=float) + "\n")
    results_nc(L, js)
    print("\n".join(L[:60]))
    print("\nwrote", out / "RESULTS_HARD.md")


if __name__ == "__main__":
    main()
