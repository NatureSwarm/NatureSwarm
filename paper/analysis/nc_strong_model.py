#!/usr/bin/env python3
"""Replication of both main grids with one stronger model: does the ranking of designs hold, and do the
social-information results of migration hold? Writes the section "## Stronger model replication" of
experiments/RESULTS_NC.md.

Reads the NatureEnv main grid (experiments/nc/main, six main organizations) and the RescueEnv main grid
(experiments/nc/rescue_main, eleven organizations), and compares the stronger model (STRONG) with the other models.
NatureEnv scores are normalized as in scripts/nc_analysis.py, over every model in the grid (the stronger model
included). Intervals for the stronger model alone come from a cluster bootstrap over missions (seeds resampled within
missions); for the pooled other models from the two-way cluster bootstrap of scripts/nc_robust_stats.py. Holm
adjustment within each world's family of designs against solitary agents.

  python3 scripts/nc_strong_model.py [--model or/xiaomi/mimo-v2.6-pro] [--boot 4000] [--no-md]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import math
import os
import sys
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = paper_root()
os.chdir(ROOT_DIR)
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_argv, sys.argv = sys.argv, sys.argv[:1]
from nc_analysis import ORGS as NE_ORGS, load as ne_load, normalize, write_md  # noqa: E402
from nc_robust_stats import NE_BASE, RE_BASE, cluster_boot, holm, paired  # noqa: E402
from rescue_analysis import load as re_load  # noqa: E402
sys.argv = _argv
from natureswarm.rescueenv.orgs import MAIN_ORGS as RE_ORGS  # noqa: E402

HEAD = "## Stronger model replication"
STRONG = "or/xiaomi/mimo-v2.6-pro"
LABEL = {"or/xiaomi/mimo-v2.6-pro": "MiMo-V2.6-Pro"}
SETTINGS = {"thinking": "low", "max_output_tokens": 4000}


def ang(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def fp(p):
    return f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}"


def gains(P: pd.DataFrame, B: int) -> pd.DataFrame:
    rows = []
    for o in P.org.unique():
        d = P[P.org == o]
        bt = cluster_boot(d, B)
        w, l = int((d["diff"] > 1e-9).sum()), int((d["diff"] < -1e-9).sum())
        rows.append({"org": o, "cells": len(d), "gain": bt["est"], "lo": bt["lo"], "hi": bt["hi"], "p": bt["p"],
                     "wins": w, "losses": l})
    T = pd.DataFrame(rows)
    T["holm"] = holm(T.p.tolist())
    return T


def run_stats(df: pd.DataFrame, models: list) -> dict:
    """Calls, tokens, cost, parse failures and wall time of the episodes of the given models."""
    g = df[df.model.isin(models)]
    return {"episodes": len(g), "calls": int(g.calls_all.sum()), "cost": float(g.cost_all.sum()),
            "parse": float(g.parse_failures.sum() / max(1, g.calls.sum())),
            "fallback": float(g.fallback_parses.sum() / max(1, g.calls.sum())) if "fallback_parses" in g else float("nan"),
            "in_tok": float(g.prompt_tokens.mean()), "out_tok": float(g.output_tokens.mean())}


def ne_records(root="experiments/nc/main") -> pd.DataFrame:
    """Extra per-episode fields that nc_analysis.load does not keep: rival calls and cost, and the engine settings."""
    rows = []
    for f in glob(f"{root}/*/*/*/s*.json"):
        d = json.loads(Path(f).read_text())
        if d["org"] not in NE_ORGS:
            continue
        st, rv = d["llm"], d["llm"].get("rival", {})
        rows.append({"model": d["model"], "mission": d["mission"], "org": d["org"], "seed": d["seed"],
                     "calls_all": st["calls"] + rv.get("calls", 0), "cost_all": st["cost_usd"] + rv.get("cost_usd", 0),
                     "wall_s": d.get("wall_s"), "engine": json.dumps(d.get("engine")) if d.get("engine") else ""})
    return pd.DataFrame(rows)


def migration_choices(root="experiments/nc/main") -> pd.DataFrame:
    rows = []
    for f in glob(f"{root}/*/migrate-*/*/s*.json"):
        e = json.loads(Path(f).read_text())
        if e["org"] not in NE_ORGS:
            continue
        for ep, bird, true, cue, social, chosen, informed in e["result"].get("choices", []):
            if chosen is None or cue is None:
                continue
            r = {"model": e["model"], "mission": e["mission"], "org": e["org"], "seed": e["seed"],
                 "err_cue": ang(cue, true), "err_choice": ang(chosen, true), "has_social": social is not None}
            if social is not None:
                dc, ds = ang(chosen, cue), ang(chosen, social)
                r.update(err_social=ang(social, true), social_weight=dc / (dc + ds) if dc + ds > 0 else 0.5,
                         follow_social=float(ds < dc), social_better=float(ang(social, true) < ang(cue, true)))
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=STRONG)
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--no-md", action="store_true")
    a = ap.parse_args()
    S = a.model
    name = LABEL.get(S, S)
    md = [HEAD + "\n"]

    # ------------------------------------------------------------------ NatureEnv
    raw = ne_load(Path("experiments/nc/main"), replication=True)
    raw = raw[raw.org.isin(NE_ORGS)]
    if S not in set(raw.model):
        sys.exit(f"{S} is not in experiments/nc/main")
    ne = normalize(raw)
    ex = ne_records()
    ne = ne.merge(ex, on=["model", "mission", "org", "seed"], how="left")
    others = [m for m in NE_BASE if m in set(ne.model)]
    eng = ex[ex.model == S].engine.unique().tolist()
    st_ne = run_stats(ne, [S])
    wall = ex[ex.model == S].wall_s.median()
    # the scale of foraging: habitats in which the stronger model collected the most food of any main design and model
    base = raw[raw.family.isin(["forage", "compete"])]
    top = base.loc[base.groupby(["mission", "seed"]).food.idxmax()]
    n_hab = len(top)
    n_top = int((top.model == S).sum())
    ne8 = normalize(raw[raw.model.isin(others)])
    shift = (ne[ne.model.isin(others)].groupby("org").norm.mean() - ne8.groupby("org").norm.mean()).abs().max()

    md.append(f"{name} (OpenRouter `{S}`) ran both main grids: the 24 NatureEnv missions with the six main designs and the 8 "
              f"RescueEnv missions with the eleven designs, seeds 0-2, temperature 0.7, as for the other models. It is a "
              f"reasoning model. It ran with reasoning effort `{SETTINGS['thinking']}` and a reply budget of "
              f"{SETTINGS['max_output_tokens']} tokens per call, thinking included (`--thinking low --max-output-tokens 4000` "
              f"in natureenv/run.py and rescueenv/run.py). The other models ran with 350 tokens in NatureEnv and 700 in RescueEnv, "
              f"and only gpt-oss 20B reasoned (effort low). The stronger model therefore had a larger output budget than every "
              f"other model. Engine settings stored with its NatureEnv episodes: {', '.join(eng) or 'none'}.\n")
    md.append(f"NatureEnv: {st_ne['episodes']} episodes, {st_ne['calls']} calls (rival colonies included), provider-reported cost "
              f"US${st_ne['cost']:.2f}, {st_ne['in_tok']:.0f} input and {st_ne['out_tok']:.0f} output tokens per episode "
              f"(thinking included), parse failures {st_ne['parse']:.3f} and fallback reads {st_ne['fallback']:.3f} of calls, "
              f"median wall time {wall:.0f} s per episode.\n")
    md.append(f"Normalization: foraging and trail scores are food relative to the most food any main design of any model "
              f"collected in the same habitat. {name} set this maximum in {n_top} of {n_hab} foraging and competition habitats, "
              f"so adding it changes the normalized scores of the other models: the largest change of a design's pooled "
              f"eight-model mean is {shift:.3f}. Tables in this section normalize over all models, as scripts/nc_analysis.py "
              f"does; the eight-model results of the section \"Cluster-robust inference\" normalize over the eight models.\n")

    # design means by model group
    md.append("### NatureEnv: designs with the stronger model\n")
    md.append(f"Normalized score by design: {name} alone, and the eight other models pooled. Gain: paired difference from the "
              f"solitary colony with a cluster-bootstrap 95% interval ({name}: missions resampled, seeds within missions; "
              f"pool: missions and models resampled) and Holm-adjusted bootstrap p values over the five designs.\n")
    PS = paired(ne[ne.model == S], "norm", NE_ORGS)
    PO = paired(ne[ne.model.isin(others)], "norm", NE_ORGS)
    TS, TO = gains(PS, a.boot), gains(PO, a.boot)
    md.append(f"| design | {name} score | {name} gain [95% CI] | wins/losses | Holm p | eight models score | eight models gain [95% CI] | Holm p |")
    md.append("|---|---|---|---|---|---|---|---|")
    for o in NE_ORGS:
        s_sc = ne[(ne.model == S) & (ne.org == o)].norm.mean()
        o_sc = ne[ne.model.isin(others) & (ne.org == o)].norm.mean()
        if o == "solitary":
            md.append(f"| {o} | {s_sc:.3f} | - | - | - | {o_sc:.3f} | - | - |")
            continue
        r, q = TS.set_index("org").loc[o], TO.set_index("org").loc[o]
        md.append(f"| {o} | {s_sc:.3f} | {r.gain:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | {int(r.wins)}/{int(r.losses)} | {fp(r.holm)} | "
                  f"{o_sc:.3f} | {q.gain:+.3f} [{q.lo:+.3f}, {q.hi:+.3f}] | {fp(q.holm)} |")
    rho = stats.spearmanr(TS.set_index("org").gain.reindex(NE_ORGS[1:]), TO.set_index("org").gain.reindex(NE_ORGS[1:]))
    rank_s = TS.sort_values("gain", ascending=False).org.tolist()
    rank_o = TO.sort_values("gain", ascending=False).org.tolist()
    md.append(f"\nRanking of the five designs by gain: {name} {' > '.join(rank_s)}; eight models {' > '.join(rank_o)} "
              f"(Spearman rho {rho.correlation:+.2f} over the five designs).\n")
    # by model: solitary score and the best design
    md.append("Solitary score, hierarchy gain and the design with the largest gain, by model:\n")
    md.append("| model | solitary score | hierarchy gain | best design (gain) | worst design (gain) |")
    md.append("|---|---|---|---|---|")
    for m in others + [S]:
        P = paired(ne[ne.model == m], "norm", NE_ORGS)
        g = P.groupby("org")["diff"].mean()
        md.append(f"| {LABEL.get(m, m)} | {ne[(ne.model == m) & (ne.org == 'solitary')].norm.mean():.3f} | "
                  f"{g['hierarchy']:+.3f} | {g.idxmax()} ({g.max():+.3f}) | {g.idxmin()} ({g.min():+.3f}) |")
    # by family
    md.append(f"\n{name}: gain over solitary by mission family, and without the four hawk missions:\n")
    md.append("| design | " + " | ".join(["nest", "forage", "compete", "migrate"]) + " | without hawk missions |")
    md.append("|---|---|---|---|---|---|")
    for o in NE_ORGS[1:]:
        d = PS[PS.org == o]
        cells = [f"{d[d.family == f]['diff'].mean():+.3f}" for f in ["nest", "forage", "compete", "migrate"]]
        md.append(f"| {o} | " + " | ".join(cells) + f" | {d[~d.hawks]['diff'].mean():+.3f} |")

    # migration: social information
    ch = migration_choices()
    md.append("\n### NatureEnv migration: own cue against social information\n")
    md.append("Heading decisions in the six migration missions of the main grid (three seeds), measured as in the section "
              "\"Migration: own cue versus social information\" (which used Gemini 2.5 Flash-Lite with four seeds in a separate "
              "run). Social weight: 0 for a choice on the bird's own cue, 1 for a choice on the social heading. Follow: share of "
              "choices closer to the social heading than to the own cue, when the social heading was worse or better than the "
              "own cue. Pooling gain: own-cue error minus choice error over all decisions (degrees).\n")
    md.append("| design | models | decisions | own-cue error | social error | choice error | social weight | follow when worse | "
              "follow when better | pooling gain |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for o in ["solitary", "bee", "ant", "flock", "broadcast"]:
        for grp, ms in ((name, [S]), ("eight others", others)):
            g = ch[(ch.org == o) & ch.model.isin(ms)]
            if g.empty:
                continue
            gs = g[g.has_social] if "has_social" in g else g.iloc[:0]
            def m(x, nd=2):
                return f"{x.mean():.{nd}f}" if len(x) and not x.isna().all() else "-"
            md.append(f"| {o} | {grp} | {len(g)} | {g.err_cue.mean():.1f} | {m(gs.err_social, 1) if len(gs) else '-'} | "
                      f"{g.err_choice.mean():.1f} | {m(gs.social_weight) if len(gs) else '-'} | "
                      f"{m(gs[gs.social_better == 0].follow_social) if len(gs) else '-'} | "
                      f"{m(gs[gs.social_better == 1].follow_social) if len(gs) else '-'} | {(g.err_cue - g.err_choice).mean():+.1f} |")
    mig = ne[(ne.family == "migrate")]
    md.append(f"\nBirds lost to hawks per migration episode, {name}: " + ", ".join(
        f"{o} {mig[(mig.model == S) & (mig.org == o)].lost.mean():.2f}" for o in NE_ORGS) + "; eight others: " + ", ".join(
        f"{o} {mig[mig.model.isin(others) & (mig.org == o)].lost.mean():.2f}" for o in NE_ORGS) + ".\n")

    # ------------------------------------------------------------------ RescueEnv
    re = re_load("experiments/nc/rescue_main", "main", replication=True)
    re = re[re.org.isin(RE_ORGS)]
    if S in set(re.model):
        ro = [m for m in RE_BASE if m in set(re.model)]
        g = re[re.model == S]
        md.append("### RescueEnv: designs with the stronger model\n")
        md.append(f"{name}: {len(g)} episodes, {int(g.calls.sum())} calls, provider-reported cost US${g.cost_rec.sum():.2f}, "
                  f"{g.in_tok.mean():.0f} input and {g.out_tok.mean():.0f} output tokens per episode (thinking included), parse "
                  f"failures {g.parse_failures.sum() / max(1, g.calls.sum()):.3f} of calls.\n")
        PS = paired(re[re.model == S], "score", RE_ORGS)
        PO = paired(re[re.model.isin(ro)], "score", RE_ORGS)
        TS, TO = gains(PS, a.boot), gains(PO, a.boot)
        md.append(f"Rescued fraction and paired gain over the solitary team ({name}: missions resampled; the four other "
                  f"models: missions and models resampled), Holm-adjusted bootstrap p over the ten designs. Social choices: "
                  f"share of decisions that sent a drone to a site it knew of only through its organization.\n")
        md.append(f"| design | {name} rescued | {name} gain [95% CI] | wins/losses | Holm p | social choices | four models rescued | "
                  f"four models gain [95% CI] | Holm p | social choices |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")

        def social(gg):
            chs = [c for cs in gg.choices for c in cs]
            return sum(1 for c in chs if c[3] == "site" and c[4] not in ("self", "")) / max(1, len(chs))
        for o in RE_ORGS:
            gs_, go_ = re[(re.model == S) & (re.org == o)], re[re.model.isin(ro) & (re.org == o)]
            if o == "solitary":
                md.append(f"| {o} | {gs_.score.mean():.3f} | - | - | - | {social(gs_):.3f} | {go_.score.mean():.3f} | - | - | {social(go_):.3f} |")
                continue
            r, q = TS.set_index("org").loc[o], TO.set_index("org").loc[o]
            md.append(f"| {o} | {gs_.score.mean():.3f} | {r.gain:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | {int(r.wins)}/{int(r.losses)} | "
                      f"{fp(r.holm)} | {social(gs_):.3f} | {go_.score.mean():.3f} | {q.gain:+.3f} [{q.lo:+.3f}, {q.hi:+.3f}] | "
                      f"{fp(q.holm)} | {social(go_):.3f} |")
        rho = stats.spearmanr(TS.set_index("org").gain.reindex(RE_ORGS[1:]), TO.set_index("org").gain.reindex(RE_ORGS[1:]))
        md.append(f"\nRanking of the ten designs by gain: {name} {' > '.join(TS.sort_values('gain', ascending=False).org)}; "
                  f"four models {' > '.join(TO.sort_values('gain', ascending=False).org)} (Spearman rho {rho.correlation:+.2f}).\n")
    text = "\n".join(md) + "\n"
    if not a.no_md:
        write_md(text, HEAD)
    print(text)


if __name__ == "__main__":
    main()
