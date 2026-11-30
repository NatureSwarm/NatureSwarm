#!/usr/bin/env python3
"""Analysis of the pre-registered NatureEnv targeted missions, iterated designs and reviewer-driven controls
(registrations/prereg_natureenv_targeted.md). Per mission: scores, paired differences from solitary, from the
coordinator and from the same design on the base mission, with bootstrap intervals, exact sign tests and Holm
correction for the planned comparisons; decision time, calls, tokens, cost and losses. Writes the section
"## NatureEnv targeted missions and iterated designs" of experiments/RESULTS_NC.md and
paper_nc/figures/fig_targeted.pdf/png.

  python3 scripts/nc_targeted.py
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import math
import sys
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
from natureswarm.natureenv.missions import MISSIONS, TARGETED_BASE, spec  # noqa: E402

MAIN = ROOT / "experiments/nc/main"
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from nc_analysis import REPLICATION_DIRS as _REPLICATION_DIRS  # noqa: E402
TGT = ROOT / "experiments/nc/targeted"
CHANGE = ROOT / "experiments/nc/change"
OUT_MD = ROOT / "experiments/RESULTS_NC.md"
FIG = fig_out()
MARKER = "## NatureEnv targeted missions and iterated designs"
SIX = ["solitary", "bee", "ant", "flock", "hierarchy", "broadcast"]
MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b"]
MODEL_LABEL = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
               "or/openai/gpt-oss-20b": "gpt-oss 20B"}
PAL = {"solitary": "#8a8a8a", "bee": "#e0a100", "ant": "#b5452f", "flock": "#2a78d6", "hierarchy": "#6b4fb5",
       "broadcast": "#1baf7a"}
PARENT = {"bee-noassess": "bee", "bee-stop": "bee", "bee-rel": "bee", "bee-noquorum": "bee", "ant-noevap": "ant",
          "ant-noentry": "ant", "flock-conditional": "flock", "flock-quorum": "flock", "bee-ant": "bee",
          "bee-ant-fast": "bee", "board": "broadcast", "hierarchy-perbird": "hierarchy"}
NATURE = ["bee", "ant", "flock", "bee-noassess", "bee-stop", "bee-rel", "bee-noquorum", "ant-noevap", "ant-noentry",
          "flock-conditional", "flock-quorum", "bee-ant", "bee-ant-fast"]
B_BOOT = 5000


# ----------------------------------------------------------------------------- loading
def _row(d: dict) -> dict:
    r, st = d["result"], d["llm"]
    rival = st.get("rival", {})
    row = {"model": d["model"], "mission": d["mission"], "family": d["family"], "org": d["org"], "seed": d["seed"],
           "score": r.get("score"), "quality": r.get("quality", r.get("score") if d["family"] == "nest" else None),
           "share": r.get("share"), "food": r.get("food"), "decision_round": r.get("decision_round"),
           "how": r.get("how"), "arrived": r.get("arrived"), "lost": r.get("lost"),
           "target_chosen": r.get("target_chosen"), "empty_trips": r.get("empty_trips"), "n_trips": r.get("n_trips"),
           "calls": st["calls"] + rival.get("calls", 0), "prompt_tokens": st["prompt_tokens"] + rival.get("prompt_tokens", 0),
           "output_tokens": st["output_tokens"] + rival.get("output_tokens", 0),
           "cost": st["cost_usd"] + rival.get("cost_usd", 0.0), "agent_calls": st["calls"],
           "parse_failures": st["parse_failures"], "order_failures": st.get("order_failures", 0),
           "missing_orders": r.get("missing_orders", 0), "wall_s": d.get("wall_s")}
    if r.get("routes"):
        row["routes"] = r["routes"]
        row["trips"] = r.get("trips")
    return row


def load(root: Path, missions=None, orgs=None, models=None) -> pd.DataFrame:
    rows = []
    for f in glob(str(root / "*" / "*" / "*" / "s*.json")):
        p = Path(f)
        if p.parts[-4] in _REPLICATION_DIRS:      # replication model: not part of the pooled analyses
            continue
        if missions is not None and p.parts[-3] not in missions:
            continue
        if orgs is not None and p.parts[-2] not in orgs:
            continue
        d = json.loads(p.read_text())
        if models is not None and d["model"] not in models:
            continue
        if d.get("n_agents"):            # colony-size runs are analysed separately (size_report)
            continue
        row = _row(d)
        row["source"] = root.name
        rows.append(row)
    return pd.DataFrame(rows)


def dataset() -> tuple:
    """(family-A frame over the three models and seeds 0-5, reviewer frame, main-grid frame for normalization)."""
    tgt = load(TGT)
    base_missions = set(TARGETED_BASE.values()) | set(MISSIONS)
    orgs = set(tgt.org) if not tgt.empty else set()
    main = load(MAIN, missions=base_missions, orgs=orgs | set(SIX))
    df = pd.concat([main, tgt], ignore_index=True)
    df = df.drop_duplicates(subset=["model", "mission", "org", "seed"], keep="first")
    return df, main


def add_norm(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Normalized score: nest and migration score, competition share, foraging food over the most food any of the
    six main designs collected in the same mission and seed in `ref`."""
    df = df.copy()
    base = ref[ref.family.isin(["forage", "compete"]) & ref.org.isin(SIX)]
    mf = base.groupby(["mission", "seed"]).food.max().to_dict()

    def norm(r):
        if r.family in ("nest", "migrate"):
            return r.score
        if r.family == "compete":
            return r.share
        m = mf.get((r.mission, r.seed))
        return r.food / m if m else np.nan
    df["norm"] = df.apply(norm, axis=1)
    return df


# ----------------------------------------------------------------------------- statistics
def boot_ci(x, seed=0):
    x = np.asarray([v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))], float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = rng.choice(x, size=(B_BOOT, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def test(d: pd.Series, direction: int = 0) -> dict:
    """Mean paired difference, bootstrap interval and exact sign test. direction +1 / -1: one-sided in that
    direction (wins = cells in the predicted direction); 0: two-sided (wins = positive cells)."""
    d = d.dropna()
    m, lo, hi = boot_ci(d.values)
    pos, neg = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    if direction == 0:
        p = binomtest(pos, pos + neg).pvalue if pos + neg else 1.0
        w, l = pos, neg
    else:
        w, l = (pos, neg) if direction > 0 else (neg, pos)
        p = binomtest(w, w + l, 0.5, alternative="greater").pvalue if w + l else 1.0
    return {"n": len(d), "diff": m, "lo": lo, "hi": hi, "wins": w, "losses": l, "p": p}


def holm(ps: list) -> list:
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def cells(df: pd.DataFrame, mission: str, value: str = "norm", keys=("model", "seed")) -> pd.DataFrame:
    g = df[df.mission == mission]
    return g.pivot_table(index=list(keys), columns="org", values=value, aggfunc="first")


def fmt(t: dict, pred: bool = True) -> str:
    return (f"{t['diff']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] | {t['wins']}/{t['losses']} | "
            f"{t['p']:.2g}")


# ----------------------------------------------------------------------------- planned comparisons
def family_a(df: pd.DataFrame) -> list:
    """Family A: (id, description, paired-difference series, predicted direction)."""
    A = df[df.model.isin(MODELS) & df.seed.isin(range(6))]
    out = []
    liars, static = cells(A, "nest-k7-liars"), cells(A, "nest-k7-static")
    loss = (static - liars)
    for hid, o in (("H1a", "hierarchy"), ("H1b", "broadcast"), ("H1c", "flock"), ("H1d", "ant"), ("H1e", "bee-noassess")):
        out.append((hid, f"liars: loss({o}) - loss(bee)", loss[o] - loss["bee"], +1))
    exp = cells(A, "nest-k7-exposure")
    rnd = cells(A, "nest-k7-exposure", "decision_round")
    out.append(("H2a", "exposure: bee - solitary (time-weighted score)", exp["bee"] - exp["solitary"], +1))
    out.append(("H2b", "exposure: bee - bee-noquorum (time-weighted score)", exp["bee"] - exp["bee-noquorum"], +1))
    out.append(("H2c", "exposure: decision round bee-noquorum - bee", rnd["bee-noquorum"] - rnd["bee"], +1))
    flux, renew = cells(A, "forage-flux"), cells(A, "forage-renew")
    out.append(("H3a", "flux: ant - ant-noevap", flux["ant"] - flux["ant-noevap"], +1))
    out.append(("H3b", "(ant - ant-noevap) flux - renew",
                (flux["ant"] - flux["ant-noevap"]) - (renew["ant"] - renew["ant-noevap"]), +1))
    out.append(("H3c", "(hierarchy - solitary) flux - renew",
                (flux["hierarchy"] - flux["solitary"]) - (renew["hierarchy"] - renew["solitary"]), -1))
    heavy, hawks = cells(A, "migrate-f30-hawks-heavy"), cells(A, "migrate-f30-hawks")
    for hid, o in (("H4a", "bee"), ("H4b", "ant"), ("H4c", "flock")):
        out.append((hid, f"gain over solitary of {o}: heavy - hawks",
                    (heavy[o] - heavy["solitary"]) - (hawks[o] - hawks["solitary"]), +1))
    out.append(("H5a", "liars: loss(bee) - loss(bee-rel)", loss["bee"] - loss["bee-rel"], +1))
    out.append(("H5b", "flux: ant-noentry - ant", flux["ant-noentry"] - flux["ant"], +1))
    out.append(("H5c", "exposure: flock-quorum - flock-conditional", exp["flock-quorum"] - exp["flock-conditional"], +1))
    out.append(("H5d", "flux: bee-ant-fast - bee-ant", flux["bee-ant-fast"] - flux["bee-ant"], +1))
    return out


def blocked_shares(row, before: int, after: int) -> tuple:
    """Share of trips on the blocked path among trips started before `before` and at or after `after`."""
    routes, trips = row["routes"], row["trips"]
    blocked = [int(k) for k, v in routes.items() if v.get("blocked_from") is not None]
    if not blocked or not trips:
        return np.nan, np.nan
    b = blocked[0]
    pre = [p for t, p in trips if t < before]
    post = [p for t, p in trips if t >= after]
    f = lambda xs: (sum(1 for p in xs if p == b) / len(xs)) if xs else np.nan
    return f(pre), f(post)


def family_b(df: pd.DataFrame, main_norm: pd.DataFrame) -> list:
    out = []
    G = main_norm[main_norm.model.isin(MODELS[:2]) & main_norm.seed.isin(range(3)) & main_norm.mission.isin(MISSIONS)]
    piv = G.pivot_table(index=["model", "mission", "seed"], columns="org", values="norm", aggfunc="first")
    mig = [m for m, (f, _) in MISSIONS.items() if f == "migrate"]
    hawk = [m for m in mig if "hawks" in m]
    pm = piv[piv.index.get_level_values("mission").isin(hawk)]
    out.append(("R1a", "hierarchy-perbird - hierarchy, four hawk missions", pm["hierarchy-perbird"] - pm["hierarchy"], -1))
    pm = piv[piv.index.get_level_values("mission").isin(mig)]
    out.append(("R1b", "hierarchy-perbird - solitary, six migration missions", pm["hierarchy-perbird"] - pm["solitary"], +1))
    out.append(("R2a", "board - solitary, 24 missions", piv["board"] - piv["solitary"], +1))
    out.append(("R2b", "board - hierarchy, 24 missions", piv["board"] - piv["hierarchy"], -1))
    out.append(("R2c", "board - broadcast, 24 missions", piv["board"] - piv["broadcast"], +1))
    tb = df[(df.mission == "trail-block-early") & (df.model == MODELS[0])].copy()
    tb["after"] = [blocked_shares(r, 18, 46)[1] for _, r in tb.iterrows()]
    sh = tb.pivot_table(index="seed", columns="org", values="after", aggfunc="first")
    out.append(("R3a", "trail-block-early: blocked-path share after tick 46, ant-noevap - ant",
                sh["ant-noevap"] - sh["ant"] if {"ant", "ant-noevap"} <= set(sh) else pd.Series(dtype=float), +1))
    return out


def run_family(items: list) -> list:
    res = []
    for hid, desc, d, direction in items:
        t = test(d, direction)
        res.append({"id": hid, "desc": desc, "dir": direction, **t})
    adj = holm([r["p"] for r in res])
    for r, a in zip(res, adj):
        r["p_holm"] = a
        r["held"] = a < 0.05
    return res


# ----------------------------------------------------------------------------- tables
def mean_table(df: pd.DataFrame, mission: str, orgs: list, value: str = "norm") -> list:
    g = df[df.mission == mission]
    lines = ["| design | " + " | ".join(MODEL_LABEL[m] for m in MODELS) + " | all [95% CI] | episodes |",
             "|---|" + "---|" * (len(MODELS) + 2)]
    for o in orgs:
        x = g[g.org == o]
        if x.empty:
            continue
        m, lo, hi = boot_ci(x[value])
        per = [f"{x[x.model == md][value].mean():.3f}" if (x.model == md).any() else "-" for md in MODELS]
        lines.append(f"| {o} | " + " | ".join(per) + f" | {m:.3f} [{lo:.3f}, {hi:.3f}] | {len(x)} |")
    return lines


def paired_table(df: pd.DataFrame, mission: str, orgs: list, value: str = "norm") -> list:
    """Every design minus solitary, minus the coordinator, and minus the same design on the base mission."""
    piv = cells(df, mission, value)
    base = TARGETED_BASE.get(mission)
    bpiv = cells(df, base, value if base and spec(base)[0] == spec(mission)[0] else value) if base else None
    lines = [f"| design | minus solitary | W/L, p | minus hierarchy | W/L, p | minus same design on {base} | W/L, p |",
             "|---|---|---|---|---|---|---|"]
    for o in orgs:
        if o not in piv:
            continue
        parts = []
        for ref in ("solitary", "hierarchy"):
            if o == ref or ref not in piv:
                parts.append("- | -")
                continue
            t = test(piv[o] - piv[ref])
            parts.append(f"{t['diff']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] | {t['wins']}/{t['losses']}, {t['p']:.2g}")
        if bpiv is not None and o in bpiv:
            t = test(piv[o] - bpiv[o])
            parts.append(f"{t['diff']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] | {t['wins']}/{t['losses']}, {t['p']:.2g}")
        else:
            parts.append("- | -")
        lines.append(f"| {o} | " + " | ".join(parts) + " |")
    return lines


def cost_table(df: pd.DataFrame, mission: str, orgs: list, extra: list = ()) -> list:
    g = df[df.mission == mission]
    head = ["decision round", "calls", "input tokens", "output tokens", "$/episode", "parse failures", "unread orders"]
    head += [e[0] for e in extra]
    lines = ["| design | " + " | ".join(head) + " |", "|---|" + "---|" * len(head)]
    for o in orgs:
        x = g[g.org == o]
        if x.empty:
            continue
        vals = [f"{x.decision_round.mean():.2f}" if x.decision_round.notna().any() else "-",
                f"{x.calls.mean():.1f}", f"{x.prompt_tokens.mean():.0f}", f"{x.output_tokens.mean():.0f}",
                f"{x.cost.mean():.4f}", f"{x.parse_failures.sum() / max(1, x.agent_calls.sum()):.3f}",
                f"{x.order_failures.mean():.2f}"]
        for _, fn in extra:
            vals.append(fn(x))
        lines.append(f"| {o} | " + " | ".join(vals) + " |")
    return lines


def family_lines(res: list) -> list:
    lines = ["| id | comparison | predicted | cells | diff [95% CI] | in/against prediction | one-sided p | Holm p | held |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        pred = "> 0" if r["dir"] > 0 else "< 0"
        lines.append(f"| {r['id']} | {r['desc']} | {pred} | {r['n']} | {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | "
                     f"{r['wins']}/{r['losses']} | {r['p']:.2g} | {r['p_holm']:.2g} | {'yes' if r['held'] else 'no'} |")
    return lines


# ----------------------------------------------------------------------------- report
LIARS = ["solitary", "bee", "ant", "flock", "hierarchy", "broadcast", "bee-noassess", "bee-stop", "bee-rel",
         "ant-noentry", "board"]
EXPOSURE = ["solitary", "bee", "ant", "flock", "hierarchy", "broadcast", "bee-noquorum", "flock-conditional",
            "flock-quorum"]
FLUX = ["solitary", "bee", "ant", "flock", "hierarchy", "broadcast", "ant-noevap", "ant-noentry", "bee-ant",
        "bee-ant-fast"]
MIG = ["solitary", "bee", "ant", "flock", "hierarchy", "broadcast", "flock-conditional", "bee-ant", "hierarchy-perbird"]


def report(df: pd.DataFrame, main_norm: pd.DataFrame, resA: list, resB: list) -> str:
    A = df[df.model.isin(MODELS) & df.seed.isin(range(6))]
    new = df[df.source == "targeted"]
    L = [MARKER, ""]
    L.append("Pre-registration: paper_nc/notes/prereg_natureenv_targeted.md (written before any language-model episode; "
             "the reviewer-driven runs are its section 4). Code: natureenv/missions.py (TARGETED), natureenv/common.py "
             "(ITERATED, REVIEW); runner scripts/nc_targeted_run.py; this analysis scripts/nc_targeted.py. New episodes "
             "are in experiments/nc/targeted; base-mission episodes with seeds 0-2 are reused from experiments/nc/main.")
    L.append("")
    L.append(f"Episodes analysed: {len(df)} ({len(new)} new). Family A uses {', '.join(MODEL_LABEL[m] for m in MODELS)} "
             "with seeds 0-5, so a paired comparison has up to 18 cells (model x seed). Intervals are 95% bootstrap "
             "intervals over cells; p values are exact sign tests on the cells that differ, one-sided in the "
             "predicted direction for the planned comparisons and two-sided elsewhere. Holm correction is applied "
             "within each planned family at 0.05.")
    L.append("")
    L += summary(A, main_norm, resA, resB)
    L.append("### Planned comparisons, family A (targeted missions and iterated designs)")
    L.append("")
    L += family_lines(resA)
    L.append("")
    L.append("### Planned comparisons, family B (reviewer-driven controls)")
    L.append("")
    L += family_lines(resB)
    L.append("")
    # ------------------------------------------------------------------ M1
    L.append("### Misinformation: nest-k7-liars against nest-k7-static")
    L.append("")
    L.append("Two scripted scouts claim every round that the poorest cavity is excellent; they act only through the "
             "channel and are not counted in the quorum or the final plurality. Score: chosen quality over best "
             "quality.")
    L.append("")
    L.append("Score on nest-k7-liars:")
    L.append("")
    L += mean_table(A, "nest-k7-liars", LIARS)
    L.append("")
    liars, static = cells(A, "nest-k7-liars"), cells(A, "nest-k7-static")
    tc = cells(A, "nest-k7-liars", "target_chosen")
    L.append("Misinformation loss (score on nest-k7-static minus score on nest-k7-liars, same design and cell) and "
             "share of episodes that chose the promoted cavity:")
    L.append("")
    L.append("| design | cells | loss [95% CI] | worse/better with liars | two-sided p | promoted cavity chosen |")
    L.append("|---|---|---|---|---|---|")
    for o in LIARS:
        if o in liars and o in static:
            t = test(static[o] - liars[o])
            L.append(f"| {o} | {t['n']} | {t['diff']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] | {t['wins']}/{t['losses']} | "
                     f"{t['p']:.2g} | {tc[o].mean():.2f} |")
    L.append("")
    L.append("Paired differences on nest-k7-liars:")
    L.append("")
    L += paired_table(A, "nest-k7-liars", LIARS)
    L.append("")
    L += cost_table(A, "nest-k7-liars", LIARS)
    L.append("")
    # ------------------------------------------------------------------ M2
    L.append("### Time cost of deliberation: nest-k7-exposure")
    L.append("")
    L.append("Score = quality ratio x (1 - 0.05 x decision round); every design can also stop when seven of ten "
             "scouts prefer one cavity. 'Minus same design on nest-k7-static' compares with the time-weighted score "
             "computed after the fact on the base mission, where no cost was announced and no consensus rule applied.")
    L.append("")
    L += mean_table(A, "nest-k7-exposure", EXPOSURE)
    L.append("")
    A2 = A.copy()
    m = A2.mission == "nest-k7-static"
    A2.loc[m, "norm"] = A2.loc[m, "score"] * (1 - 0.05 * A2.loc[m, "decision_round"])
    L += paired_table(A2, "nest-k7-exposure", EXPOSURE)
    L.append("")
    ex = A[A.mission == "nest-k7-exposure"]
    L.append("Quality ratio, decision round and how the colony decided:")
    L.append("")
    L.append("| design | quality [95% CI] | decision round | quorum | consensus | coordinator | plurality |")
    L.append("|---|---|---|---|---|---|---|")
    for o in EXPOSURE:
        x = ex[ex.org == o]
        if x.empty:
            continue
        q = boot_ci(x.quality)
        hw = x.how.value_counts(normalize=True)
        L.append(f"| {o} | {q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}] | {x.decision_round.mean():.2f} | "
                 + " | ".join(f"{hw.get(k, 0):.2f}" for k in ("quorum", "consensus", "coordinator", "plurality")) + " |")
    L.append("")
    L += cost_table(A, "nest-k7-exposure", EXPOSURE)
    L.append("")
    # ------------------------------------------------------------------ M3
    L.append("### Fast-changing foraging: forage-flux against forage-renew")
    L.append("")
    L.append("Normalized food: food over the most food any of the six main designs collected in the same mission and "
             "seed, over the three models of this study (a different reference from the main grid, which uses eight "
             "models).")
    L.append("")
    L.append("forage-flux:")
    L.append("")
    L += mean_table(A, "forage-flux", FLUX)
    L.append("")
    L.append("forage-renew (same normalization):")
    L.append("")
    L += mean_table(A, "forage-renew", FLUX)
    L.append("")
    L += paired_table(A, "forage-flux", FLUX)
    L.append("")
    L += cost_table(A, "forage-flux", FLUX, [("trips to an exhausted or withered patch",
                                              lambda x: f"{(x.empty_trips / x.n_trips).mean():.3f}")])
    L.append("")
    # ------------------------------------------------------------------ M4
    L.append("### Heavier predation: migrate-f30-hawks-heavy against migrate-f30-hawks and migrate-f30")
    L.append("")
    L.append("Fraction of birds arrived; gain = design minus solitary in the same cell.")
    L.append("")
    L.append("| design | f30 | f30-hawks | f30-hawks-heavy | gain f30 | gain hawks | gain heavy | heavy - hawks gain [95% CI] | W/L, p | birds lost (hawks, heavy) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    piv = {mi: cells(A, mi) for mi in ("migrate-f30", "migrate-f30-hawks", "migrate-f30-hawks-heavy")}
    lost = {mi: cells(A, mi, "lost") for mi in piv}
    for o in MIG:
        if not all(o in p for p in piv.values()):
            continue
        g = {mi: (p[o] - p["solitary"]) for mi, p in piv.items()}
        t = test(g["migrate-f30-hawks-heavy"] - g["migrate-f30-hawks"])
        L.append(f"| {o} | " + " | ".join(f"{piv[mi][o].mean():.3f}" for mi in piv) + " | "
                 + " | ".join(f"{g[mi].mean():+.3f}" for mi in piv)
                 + (f" | {t['diff']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] | {t['wins']}/{t['losses']}, {t['p']:.2g}" if o != "solitary" else " | - | -")
                 + f" | {lost['migrate-f30-hawks'][o].mean():.2f}, {lost['migrate-f30-hawks-heavy'][o].mean():.2f} |")
    L.append("")
    L += paired_table(A, "migrate-f30-hawks-heavy", MIG)
    L.append("")
    L += cost_table(A, "migrate-f30-hawks-heavy", MIG)
    L.append("")
    # ------------------------------------------------------------------ best nature design
    L.append("### How close the best nature-inspired design comes to the coordinator (exploratory)")
    L.append("")
    L.append("The best design is picked after seeing the data, so its difference from the coordinator is biased in its "
             "favour. Nature-inspired designs: bee, ant and flock, their knockouts and variants, and the iterated designs.")
    L.append("")
    L.append("| mission | best nature-inspired design | its score | hierarchy | difference [95% CI] | W/L, p | best main nature design | difference from hierarchy [95% CI] |")
    L.append("|---|---|---|---|---|---|---|---|")
    for mi in ("nest-k7-liars", "nest-k7-exposure", "forage-flux", "migrate-f30-hawks-heavy"):
        p = cells(A, mi)
        cand = [o for o in NATURE if o in p]
        if not cand or "hierarchy" not in p:
            continue
        best = max(cand, key=lambda o: p[o].mean())
        bm = max([o for o in ("bee", "ant", "flock") if o in p], key=lambda o: p[o].mean())
        t, t2 = test(p[best] - p["hierarchy"]), test(p[bm] - p["hierarchy"])
        L.append(f"| {mi} | {best} | {p[best].mean():.3f} | {p['hierarchy'].mean():.3f} | {t['diff']:+.3f} [{t['lo']:+.3f}, "
                 f"{t['hi']:+.3f}] | {t['wins']}/{t['losses']}, {t['p']:.2g} | {bm} | {t2['diff']:+.3f} [{t2['lo']:+.3f}, {t2['hi']:+.3f}] |")
    L.append("")
    # ------------------------------------------------------------------ reviewer runs
    L += reviewer_report(df, main_norm)
    L += size_report(df)
    # ------------------------------------------------------------------ cost
    L.append("### Cost of these runs")
    L.append("")
    L.append("List prices recorded with each call (cached calls are priced as if made). Rival colonies are included.")
    L.append("")
    L.append("| model | new episodes | calls | input tokens | output tokens | list-price cost (US$) |")
    L.append("|---|---|---|---|---|---|")
    for md in MODELS:
        x = new[new.model == md]
        if not x.empty:
            L.append(f"| {md} | {len(x)} | {int(x.calls.sum())} | {int(x.prompt_tokens.sum())} | {int(x.output_tokens.sum())} | {x.cost.sum():.2f} |")
    sz = pd.DataFrame([_row(json.loads(Path(f).read_text())) for f in size_files()])
    if not sz.empty:
        L.append(f"| colony-size runs (Gemini 2.5 Flash-Lite) | {len(sz)} | {int(sz.calls.sum())} | {int(sz.prompt_tokens.sum())} | "
                 f"{int(sz.output_tokens.sum())} | {sz.cost.sum():.2f} |")
    tot = pd.concat([new, sz], ignore_index=True)
    L.append(f"| all | {len(tot)} | {int(tot.calls.sum())} | {int(tot.prompt_tokens.sum())} | {int(tot.output_tokens.sum())} | {tot.cost.sum():.2f} |")
    L.append("")
    live = 0.0
    for f in glob(str(ROOT / "experiments/nc/targeted_*.log")):
        for line in Path(f).read_text().splitlines():
            if line.startswith("done ") and "llm " in line:
                live += json.loads(line.split("llm ", 1)[1]).get("api_cost_usd", 0.0)
    L.append(f"Live API spend logged by the runners (calls not served from the cache, pilot and one rerun included): "
             f"US${live:.2f}. The pilot (seed 0, Gemini 2.5 Flash-Lite) needed no code change, so its episodes are "
             "part of the grid. One colony-size episode failed on an API quota error and was rerun with the same seed.")
    L.append("")
    return "\n".join(L) + "\n"


def summary(A: pd.DataFrame, main_norm: pd.DataFrame, resA: list, resB: list) -> list:
    """Short summary; every number is taken from the results computed here."""
    r = {x["id"]: x for x in resA + resB}
    held = [x["id"] for x in resA if x["held"]]
    heldB = [x["id"] for x in resB if x["held"]]
    liars, static = cells(A, "nest-k7-liars"), cells(A, "nest-k7-static")
    loss = {o: (static[o] - liars[o]).mean() for o in LIARS if o in liars and o in static}
    tc = cells(A, "nest-k7-liars", "target_chosen").mean()
    rnd = A[A.mission == "nest-k7-exposure"].groupby("org").decision_round.mean()
    fl = A[A.mission == "forage-flux"]
    empty = (fl.empty_trips / fl.n_trips).groupby(fl.org).mean()
    G = main_norm[main_norm.model.isin(MODELS[:2]) & main_norm.seed.isin(range(3)) & main_norm.mission.isin(MISSIONS)]
    piv = G.pivot_table(index=["model", "mission", "seed"], columns="org", values="norm", aggfunc="first")
    fam_of = {m: f for m, (f, _) in MISSIONS.items()}
    fam = pd.Series([fam_of[i[1]] for i in piv.index], index=piv.index)
    bh = {f: (piv["board"] - piv["hierarchy"])[fam == f].mean() for f in ("nest", "forage", "compete", "migrate")}
    f = lambda v: f"{v:+.3f}"
    L = ["### Summary", ""]
    L.append(f"Of the 18 planned comparisons of family A, {len(held)} held after Holm correction "
             f"({', '.join(held) if held else 'none'}). Of the 6 of family B, {len(heldB)} held "
             f"({', '.join(heldB) if heldB else 'none'}).")
    L.append("")
    L.append(f"Misinformation. Two unreliable scouts cost the coordinator {loss['hierarchy']:.3f} of the score and the "
             f"bee {loss['bee']:.3f} (H1a, {r['H1a']['wins']} of 18 cells in the predicted direction). The coordinator "
             f"chose the promoted cavity in {tc['hierarchy']:.0%} of episodes and the bee in {tc['bee']:.0%}. Against "
             f"the broadcast and the ant, the bee's smaller loss pointed the predicted way ({f(r['H1b']['diff'])} and "
             f"{f(r['H1d']['diff'])}) but did not survive correction. Against the flock the difference was "
             f"{f(r['H1c']['diff'])}. Without own inspection the bee lost {loss['bee-noassess']:.3f} and chose the promoted "
             f"cavity in {tc['bee-noassess']:.0%} of episodes (H1e, Holm p = {r['H1e']['p_holm']:.2g}). The "
             f"reliability-weighted bee did not lose less than the bee (H5a, {f(r['H5a']['diff'])}).")
    L.append("")
    L.append(f"Time cost. With a cost per round and a consensus rule open to every design, the bee beat solitary "
             f"agents on the time-weighted score by {r['H2a']['diff']:.3f} (H2a). The quorum itself added little: "
             f"bee and bee-noquorum decided in {rnd['bee']:.2f} and {rnd['bee-noquorum']:.2f} rounds, because "
             f"consensus came almost as fast (H2b, {f(r['H2b']['diff'])}). The flock with a quorum did not beat the "
             f"conditional flock (H5c, {f(r['H5c']['diff'])}).")
    L.append("")
    L.append(f"Short-lived food. Evaporation helped the ant on forage-flux by {r['H3a']['diff']:.3f} in normalized "
             f"food, and ants with evaporation made fewer trips to exhausted or withered patches "
             f"({empty['ant']:.2f} of trips against {empty['ant-noevap']:.2f}). Neither this nor its interaction with "
             f"the slower landscape survived correction. The coordinator's lead over solitary agents was "
             f"{abs(r['H3c']['diff']):.3f} smaller on forage-flux than on forage-renew (H3c, Holm p = "
             f"{r['H3c']['p_holm']:.2g}), and {empty['hierarchy']:.2f} of its trips went to empty patches.")
    L.append("")
    L.append(f"Heavier predation. The bee's gain over solitary agents grew by {r['H4a']['diff']:.3f} from standard to "
             f"heavy predation (H4a, one-sided p = {r['H4a']['p']:.2g}, Holm p = {r['H4a']['p_holm']:.2g}). The gains "
             f"of the ant and the flock changed by {f(r['H4b']['diff'])} and {f(r['H4c']['diff'])}.")
    L.append("")
    L.append(f"Reviewer-driven controls. A coordinator that gives each bird its own heading mostly kept its birds "
             f"together. On the four standard hawk missions it scored {abs(r['R1a']['diff']):.3f} below the standard "
             f"coordinator (R1a, {r['R1a']['wins']} of {r['R1a']['n']} cells lower) and {r['R1b']['diff']:.3f} above "
             f"solitary agents over the six migration missions (R1b). Its migration lead therefore does not rest on the "
             f"shared movement rule alone. The board, where every agent reads "
             f"the coordinator's information and decides for itself, beat solitary agents by {r['R2a']['diff']:.3f} "
             f"(R2a). It trailed the coordinator by {abs(r['R2b']['diff']):.3f} overall, mostly in migration "
             f"({f(bh['migrate'])}), while in nest-site selection and foraging the gaps were {f(bh['nest'])} and "
             f"{f(bh['forage'])}.")
    L.append("")
    return L


def reviewer_report(df: pd.DataFrame, main_norm: pd.DataFrame) -> list:
    L = []
    G = main_norm[main_norm.model.isin(MODELS[:2]) & main_norm.seed.isin(range(3)) & main_norm.mission.isin(MISSIONS)]
    L.append("### Reviewer-driven: pooling without central decisions (board) on the 24 standard missions")
    L.append("")
    L.append("Gemini 2.5 and 3.1 Flash-Lite, seeds 0-2; normalized score of the main grid (foraging food over the most "
             "food of the six main designs of the eight main-grid models in that mission and seed).")
    L.append("")
    fams = ["nest", "forage", "compete", "migrate"]
    orgs = ["solitary", "broadcast", "board", "hierarchy"]
    L.append("| family | " + " | ".join(orgs) + " | board - solitary | board - broadcast | board - hierarchy |")
    L.append("|---|" + "---|" * (len(orgs) + 3))
    piv = G.pivot_table(index=["model", "mission", "seed"], columns="org", values="norm", aggfunc="first")
    fam_of = {m: f for m, (f, _) in MISSIONS.items()}
    piv["family"] = [fam_of[i[1]] for i in piv.index]
    for f in fams + ["all"]:
        x = piv if f == "all" else piv[piv.family == f]
        if "board" not in x or x["board"].dropna().empty:
            continue
        ts = [test(x["board"] - x[r]) for r in ("solitary", "broadcast", "hierarchy")]
        L.append(f"| {f} | " + " | ".join(f"{x[o].mean():.3f}" for o in orgs) + " | "
                 + " | ".join(f"{t['diff']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] ({t['wins']}/{t['losses']}, p = {t['p']:.2g})" for t in ts) + " |")
    L.append("")
    b = G[G.org == "board"]
    h = G[G.org == "hierarchy"]
    if not b.empty:
        L.append(f"Board cost per episode: {b.calls.mean():.1f} calls, {b.prompt_tokens.mean():.0f} input tokens, "
                 f"US${b.cost.mean():.4f}; coordinator in the same cells: {h.calls.mean():.1f} calls, "
                 f"{h.prompt_tokens.mean():.0f} input tokens, US${h.cost.mean():.4f}. Nest decision round: board "
                 f"{b[b.family == 'nest'].decision_round.mean():.2f}, coordinator {h[h.family == 'nest'].decision_round.mean():.2f}.")
        L.append("")
    L.append("### Reviewer-driven: a coordinator that gives each bird its own heading (hierarchy-perbird)")
    L.append("")
    L.append("Gemini 2.5 and 3.1 Flash-Lite, seeds 0-2, the six standard migration missions. Fraction arrived, birds "
             "lost to hawks and mean nearest-neighbour distance.")
    L.append("")
    mig = [m for m, (f, _) in MISSIONS.items() if f == "migrate"]
    L.append("| mission | solitary | hierarchy | hierarchy-perbird | perbird - hierarchy [95% CI] | W/L, p | perbird - solitary [95% CI] | W/L, p | lost: hierarchy, perbird | unread orders (perbird) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    Gm = G[G.mission.isin(mig)]
    for mi in mig + ["all"]:
        x = Gm if mi == "all" else Gm[Gm.mission == mi]
        p = x.pivot_table(index=["model", "mission", "seed"], columns="org", values="norm", aggfunc="first")
        lp = x.pivot_table(index=["model", "mission", "seed"], columns="org", values="lost", aggfunc="first")
        if "hierarchy-perbird" not in p:
            continue
        t1, t2 = test(p["hierarchy-perbird"] - p["hierarchy"]), test(p["hierarchy-perbird"] - p["solitary"])
        uo = x[x.org == "hierarchy-perbird"].order_failures.mean()
        L.append(f"| {mi} | {p['solitary'].mean():.3f} | {p['hierarchy'].mean():.3f} | {p['hierarchy-perbird'].mean():.3f} | "
                 f"{t1['diff']:+.3f} [{t1['lo']:+.3f}, {t1['hi']:+.3f}] | {t1['wins']}/{t1['losses']}, {t1['p']:.2g} | "
                 f"{t2['diff']:+.3f} [{t2['lo']:+.3f}, {t2['hi']:+.3f}] | {t2['wins']}/{t2['losses']}, {t2['p']:.2g} | "
                 f"{lp['hierarchy'].mean():.2f}, {lp['hierarchy-perbird'].mean():.2f} | {uo:.2f} |")
    L.append("")
    L.append("### Reviewer-driven: trail-block-early (block at tick 18 instead of 36)")
    L.append("")
    L.append("Gemini 2.5 Flash-Lite, seeds 0-5. Share of trips on the blocked path among trips started before the block "
             "and among trips started once news of the block could have reached the nest (block tick + 28). The "
             "trail-block rows are the original change experiment (experiments/nc/change), same paths for each seed.")
    L.append("")
    L.append("| design | early: share before 18 | early: share from 46 [95% CI] | early: food | original: share before 36 | original: share from 64 | original: food |")
    L.append("|---|---|---|---|---|---|---|")
    tb = df[(df.mission == "trail-block-early") & (df.model == MODELS[0])]
    ch = load(CHANGE, missions={"trail-block"}, models={MODELS[0]})
    for o in ["solitary", "bee", "ant", "flock", "hierarchy", "broadcast", "ant-noevap"]:
        x = tb[tb.org == o]
        if x.empty:
            continue
        sh = np.array([blocked_shares(r, 18, 46) for _, r in x.iterrows()])
        ci_after = boot_ci(sh[:, 1])
        y = ch[ch.org == o] if not ch.empty else pd.DataFrame()
        if not y.empty:
            so = np.array([blocked_shares(r, 36, 64) for _, r in y.iterrows()])
            orig = f"{np.nanmean(so[:, 0]):.3f} | {np.nanmean(so[:, 1]):.3f} | {y.food.mean():.1f}"
        else:
            orig = "- | - | -"
        L.append(f"| {o} | {np.nanmean(sh[:, 0]):.3f} | {ci_after[0]:.3f} [{ci_after[1]:.3f}, {ci_after[2]:.3f}] | "
                 f"{x.food.mean():.1f} | {orig} |")
    L.append("")
    return L


def size_files() -> list:
    """Episode files of the colony-size runs (design directories tagged -n<agents>)."""
    import re
    return [f for f in glob(str(TGT / "*" / "*" / "*" / "s*.json")) if re.search(r"-n\d+$", Path(f).parent.name)]


def size_report(df: pd.DataFrame) -> list:
    """Exploratory colony-size runs (40 and 80 agents) against the default size from the main grid."""
    rows = []
    for f in size_files():
        d = json.loads(Path(f).read_text())
        r = _row(d)
        r["n"] = d.get("n_agents")
        rows.append(r)
    if not rows:
        return []
    sz = pd.DataFrame(rows)
    base = df[(df.model == MODELS[0]) & df.seed.isin(range(3)) & df.org.isin(SIX)
              & df.mission.isin(["forage-patchy", "nest-k7-static"])].copy()
    base["n"] = base.mission.map({"forage-patchy": 8, "nest-k7-static": 10})
    sz = pd.concat([base, sz], ignore_index=True)
    sz = sz[sz.seed.isin(range(3))]
    L = ["### Colony size: 40 and 80 agents (exploratory)", "",
         "Gemini 2.5 Flash-Lite, seeds 0-2. The default sizes (8 foragers, 10 scouts) are the main-grid episodes. "
         "Nest: score; foraging: food per agent. The coordinator's reply is capped at 600 output tokens, and its "
         "reply must hold one order per agent. At 80 agents the cap cut the order list short (the standard "
         "coordinator's lists stopped near scout 60), so hierarchy-wide (an exploratory control added after seeing "
         "this) gets 400 + 20 tokens per agent. Unread orders also count orders left out of the reply that commits "
         "the colony, which have no effect. Latency proxy: the decision round on the nest mission (each round is "
         "two sequential batches of model calls in every design).", ""]
    L.append("| mission | design | agents | score or food per agent | decision round | calls | input tokens | "
             "unread orders | $/episode |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    orgs = SIX + ["hierarchy-wide"]
    for mi in ("nest-k7-static", "forage-patchy"):
        for o in orgs:
            for n in sorted(sz[(sz.mission == mi)].n.dropna().unique()):
                x = sz[(sz.mission == mi) & (sz.org == o) & (sz.n == n)]
                if x.empty:
                    continue
                v = x.score.mean() if mi.startswith("nest") else (x.food / n).mean()
                L.append(f"| {mi} | {o} | {int(n)} | {v:.3f} | "
                         + (f"{x.decision_round.mean():.2f}" if mi.startswith("nest") else "-")
                         + f" | {x.calls.mean():.0f} | {x.prompt_tokens.mean():.0f} | "
                         f"{x.order_failures.mean():.1f} | {x.cost.mean():.4f} |")
    same = []
    for mi in ("nest-k7-static", "forage-patchy"):
        for n in (40, 80):
            a = sz[(sz.mission == mi) & (sz.n == n) & (sz.org == "hierarchy")].set_index("seed")
            b = sz[(sz.mission == mi) & (sz.n == n) & (sz.org == "hierarchy-wide")].set_index("seed")
            k = [sd for sd in a.index if sd in b.index and a.loc[sd, "score"] == b.loc[sd, "score"]
                 and a.loc[sd, "calls"] == b.loc[sd, "calls"] and a.loc[sd, "prompt_tokens"] == b.loc[sd, "prompt_tokens"]]
            same.append(f"{mi} at {n} agents {len(k)} of {len(a)}")
    L.append("")
    L.append("Episodes in which hierarchy-wide gave exactly the standard coordinator's result (same score, calls and "
             "input tokens, so the cap never bound): " + "; ".join(same) + ".")
    L.append("")
    L.append("Coordinator minus bee by colony size (mean over three seeds; nest score, foraging food per agent; at the "
             "default size hierarchy-wide is identical to hierarchy):")
    L.append("")
    L.append("| mission | coordinator | default agents | 40 agents | 80 agents |")
    L.append("|---|---|---|---|---|")
    for mi in ("nest-k7-static", "forage-patchy"):
        for co in ("hierarchy", "hierarchy-wide"):
            vals = []
            for n in ({"nest-k7-static": 10, "forage-patchy": 8}[mi], 40, 80):
                x = sz[(sz.mission == mi) & (sz.n == n)]
                per = (lambda g: g.score.mean()) if mi.startswith("nest") else (lambda g: (g.food / n).mean())
                h = x[x.org == ("hierarchy" if n < 40 else co)]
                b = x[x.org == "bee"]
                vals.append(f"{per(h) - per(b):+.3f}" if not h.empty and not b.empty else "-")
            L.append(f"| {mi} | {co} | " + " | ".join(vals) + " |")
    L.append("")
    return L


def write_md(text: str, marker: str = MARKER):
    body = OUT_MD.read_text() if OUT_MD.exists() else "# NatureEnv results (Nature Communications version)\n\n"
    if marker in body:
        head, rest = body.split(marker, 1)
        nxt = rest.find("\n## ")
        body = head + text + (rest[nxt + 1:] if nxt >= 0 else "")
    else:
        body += "\n" + text
    OUT_MD.write_text(body)


# ----------------------------------------------------------------------------- figure
def color(o: str) -> str:
    return PAL.get(o) or PAL[PARENT[o]]


def forest(ax, rows: list, title: str, xlabel: str):
    """rows: (label, design, test dict, filled). Dot and 95% interval per row, labelled on the axis."""
    ys = list(range(len(rows)))[::-1]
    for y, (lab, o, t, filled) in zip(ys, rows):
        ax.plot([t["lo"], t["hi"]], [y, y], color="#555555", lw=0.9, solid_capstyle="round", zorder=1)
        ax.scatter([t["diff"]], [y], s=22, zorder=2, color=color(o) if filled else "white", edgecolor=color(o), lw=1.1)
    ax.axvline(0, color="#999999", lw=0.6, zorder=0)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="x", color="#eeeeee", lw=0.5)
    ax.tick_params(axis="y", length=0)


def figure(df: pd.DataFrame, resA: list, resB: list):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 6.5, "axes.titlesize": 7.5, "axes.labelsize": 6.5, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "pdf.fonttype": 42})
    A = df[df.model.isin(MODELS) & df.seed.isin(range(6))]
    fig = plt.figure(figsize=(180 / 25.4, 5.8))
    outer = fig.add_gridspec(2, 1, hspace=0.42)
    top = outer[0].subgridspec(1, 3, wspace=1.05)
    bot = outer[1].subgridspec(1, 3, wspace=1.75, width_ratios=[1, 0.9, 0.9])
    gs = {(0, 0): top[0, 0], (0, 1): top[0, 1], (0, 2): top[0, 2], (1, 0): bot[0, 0], (1, 1): bot[0, 1], (1, 2): bot[0, 2]}
    main = set(SIX)
    # a: misinformation loss
    liars, static = cells(A, "nest-k7-liars"), cells(A, "nest-k7-static")
    rows = [(o, o, test(static[o] - liars[o]), o in main) for o in LIARS if o in liars and o in static]
    forest(fig.add_subplot(gs[(0, 0)]), rows, "a  Misinformation", "Score lost to two unreliable scouts")
    # b: time cost
    ex = cells(A, "nest-k7-exposure")
    rnd = A[A.mission == "nest-k7-exposure"].groupby("org").decision_round.mean()
    sol = ex["solitary"] if "solitary" in ex else None
    rows = [(f"{o} ({rnd[o]:.1f})", o, test(ex[o] - sol), o in main) for o in EXPOSURE if o in ex and o != "solitary"]
    forest(fig.add_subplot(gs[(0, 1)]), rows, "b  Time cost of deliberation",
           "Time-weighted score minus solitary\n(mean decision round in brackets)")
    # c: fast change
    fl, rn = cells(A, "forage-flux"), cells(A, "forage-renew")
    rows = [(o, o, test(fl[o] - fl["solitary"]), o in main) for o in FLUX if o in fl and o != "solitary"]
    forest(fig.add_subplot(gs[(0, 2)]), rows, "c  Short-lived food (forage-flux)", "Normalized food minus solitary")
    # d: predation dose
    hv, hk = cells(A, "migrate-f30-hawks-heavy"), cells(A, "migrate-f30-hawks")
    rows = [(o, o, test((hv[o] - hv["solitary"]) - (hk[o] - hk["solitary"])), o in main)
            for o in MIG if o in hv and o in hk and o != "solitary"]
    forest(fig.add_subplot(gs[(1, 0)]), rows, "d  Heavier predation",
           "Change in gain over solitary,\nheavy minus standard hawks")
    # e: iterated designs against their parents
    ids = {r["id"]: r for r in resA}
    lab = {"H1e": ("loss: noassess \u2212 bee", "bee-noassess"), "H2b": ("exposure: bee \u2212 noquorum", "bee"),
           "H3a": ("flux: ant \u2212 noevap", "ant"), "H5a": ("loss: bee \u2212 bee-rel", "bee-rel"),
           "H5b": ("flux: noentry \u2212 ant", "ant-noentry"), "H5c": ("exposure: fl.-quorum \u2212 fl.-cond.", "flock-quorum"),
           "H5d": ("flux: bee-ant-fast \u2212 bee-ant", "bee-ant-fast")}
    rows = [(lab[k][0] + (" *" if ids[k]["held"] else ""), lab[k][1], ids[k], ids[k]["held"]) for k in lab if k in ids]
    forest(fig.add_subplot(gs[(1, 1)]), rows, "e  Mechanisms, iterated designs",
           "Paired difference, predicted > 0\n(* held after Holm correction)")
    # f: reviewer-driven controls
    idb = {r["id"]: r for r in resB}
    lab = {"R1a": ("per-bird \u2212 hierarchy, hawks (<0)", "hierarchy-perbird"),
           "R1b": ("per-bird \u2212 solitary", "hierarchy-perbird"),
           "R2a": ("board \u2212 solitary", "board"), "R2b": ("board \u2212 hierarchy (<0)", "board"),
           "R2c": ("board \u2212 broadcast", "board"), "R3a": ("early block: noevap \u2212 ant", "ant-noevap")}
    rows = [(lab[k][0] + (" *" if idb[k]["held"] else ""), lab[k][1], idb[k], idb[k]["held"]) for k in lab
            if k in idb and not math.isnan(idb[k]["diff"])]
    forest(fig.add_subplot(gs[(1, 2)]), rows, "f  Reviewer-driven controls",
           "Paired difference, predicted > 0 unless\nmarked (<0) (* held after Holm correction)")
    fig.savefig(FIG / "fig_targeted.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_targeted.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    df, main = dataset()
    ref = add_norm(df, df[df.model.isin(MODELS) & df.seed.isin(range(6))])   # family A: three models of this study
    full_main = pd.read_pickle(MAIN / "episodes.pkl")
    main_norm = add_norm(pd.concat([df[df.mission.isin(MISSIONS)]], ignore_index=True), full_main)  # family B
    resA = run_family(family_a(ref))
    resB = run_family(family_b(ref, main_norm))
    txt = report(ref, main_norm, resA, resB)
    if "--dry" not in sys.argv:
        write_md(txt)
        figure(ref, resA, resB)
    print(txt)
