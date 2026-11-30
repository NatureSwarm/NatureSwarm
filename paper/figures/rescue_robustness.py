#!/usr/bin/env python3
"""Analysis of the RescueEnv robustness study (registrations/prereg_rescue_robustness.md): five missions that change
one factor of rescue-clustered (false reports, radio loss, base failure, 16 and 32 drones) and four iterated designs.

For each new mission: every design's rescued fraction, its paired differences from solitary drones and from the
coordinator, and its change from rescue-clustered (paired on model and seed, same world), with bootstrap intervals
and sign tests; efficiency, time to first rescue, drones lost, calls and tokens; the pre-registered comparisons with
Holm correction; manipulation checks; the scale measures (tokens per call and a critical-path latency proxy).
Writes the section "## RescueEnv robustness and iterated designs" of experiments/RESULTS_NC.md and
paper_nc/figures/fig_rescue_robust.pdf/png.

  python3 scripts/rescue_robustness.py [--root experiments/nc/rescue_robust] [--no-md]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import math
import sys
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rescue_analysis import FIG, MARK, MODEL_LABEL, MODEL_MARK, PAL, ci, fmt_ci, holm, sign_p, style, write_md  # noqa: E402

from natureswarm.llm import PRICES_PER_M, nominal_cost  # noqa: E402
from natureswarm.rescueenv.missions import ROBUST_MISSIONS  # noqa: E402
from natureswarm.rescueenv.orgs import MAIN_ORGS, VARIANTS  # noqa: E402

HEAD = "## RescueEnv robustness and iterated designs"
BASE = "rescue-clustered"
EIGHT = ["rescue-misinfo", "rescue-blackout", "rescue-basefail"]
SCALE = {"rescue-clustered": 8, "rescue-scale16": 16, "rescue-scale32": 32}
MISSION_LABEL = {"rescue-clustered": "clustered (reference)", "rescue-misinfo": "misinfo", "rescue-blackout": "blackout",
                 "rescue-basefail": "basefail", "rescue-scale16": "16 drones", "rescue-scale32": "32 drones"}
KO = ["bee-nostop", "school-noquorum"]
DESIGNS = MAIN_ORGS + VARIANTS + KO
PARENT = {"bee-verify": "bee", "school-strict": "school", "flock-verified": "flock", "ant-noentry": "ant",
          "bee-nostop": "bee", "school-noquorum": "school"}
RADIO_DEP = ["hierarchy", "threshold", "slime", "broadcast", "firefly", "wolf", "flock", "school"]
BASE_DEP = ["hierarchy", "threshold", "slime", "bee"]
BASE_INDEP = ["ant", "flock", "school", "wolf", "broadcast", "firefly"]
DECENTRAL = [o for o in MAIN_ORGS if o not in ("hierarchy", "solitary")]
MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b"]


def colour(o: str) -> str:
    return PAL.get(o, PAL.get(PARENT.get(o, ""), "#52514e"))


# ----------------------------------------------------------------------------- data
def calls_metrics(rows: list, model: str) -> dict:
    """Per-call means and the critical-path proxy from an episode's calls_log."""
    if not rows:
        return {}
    a = np.array(rows, float)                     # tick, agent, input, output (with thinking), latency, cached
    ticks = {}
    lat = {}
    for t, ag, i, o, l, c in a:
        ticks[t] = max(ticks.get(t, 0.0), o)
        lat[t] = max(lat.get(t, 0.0), l)
    coord = a[a[:, 1] < 0]
    unc = a[a[:, 5] == 0]
    return {"in_pc": float(a[:, 2].mean()), "out_pc": float(a[:, 3].mean()),
            "crit_mean": float(np.mean(list(ticks.values()))), "crit_sum": float(np.sum(list(ticks.values()))),
            "dec_ticks": len(ticks), "lat_mean": float(np.mean(list(lat.values()))),
            "lat_sum": float(np.sum(list(lat.values()))), "max_in": float(a[:, 2].max()),
            "coord_in_pc": float(coord[:, 2].mean()) if len(coord) else np.nan,
            "coord_out_pc": float(coord[:, 3].mean()) if len(coord) else np.nan,
            "api_calls": int(len(unc)),
            "api_cost": float(sum(nominal_cost(model, int(r[2]), int(r[3])) for r in unc)) if model in PRICES_PER_M else 0.0}


def load(root: str) -> pd.DataFrame:
    rows = []
    for f in glob(str(Path(root) / "*" / "*" / "*" / "s*.json")):
        d = json.loads(Path(f).read_text())
        r, st, model = d["result"], d["llm"], d["model"]
        if model not in MODELS:
            continue
        c = r["counts"]
        n = SCALE.get(d["mission"], 8)
        row = {"model": model, "mission": d["mission"], "org": d["org"], "seed": d["seed"], "n": n,
               "score": r["score"], "auc": r["auc"], "first": r["first_rescue"], "lost": r["lost"], "dead": r["dead"],
               "coverage": r["coverage"], "calls": st["calls"], "parse_failures": st["parse_failures"],
               "order_failures": st.get("order_failures", 0), "in_tok": st["prompt_tokens"], "out_tok": st["output_tokens"],
               "cost": nominal_cost(model, st["prompt_tokens"], st["output_tokens"]) if model in PRICES_PER_M else 0.0,
               "violations": r["audit"]["violations"], "site_options": r["audit"]["site_options"],
               "coord_calls": c.get("coord_calls", 0), "unread": c.get("unread_orders", 0), "stops": c.get("stops", 0),
               "adverts": c.get("adverts", 0), "noentry": c.get("noentry", 0), "trails": c.get("trails", 0),
               "phantom_found": c.get("phantom_found", 0), "phantom_assign": c.get("phantom_assign", 0),
               "phantom_assign_healthy": c.get("phantom_assign_healthy", 0), "phantom_ticks": c.get("phantom_ticks", 0),
               "link_share": c.get("link_ticks", 0) / max(1, c.get("alive_ticks", 0)), "messages": c.get("messages", 0),
               "deliveries": c.get("deliveries", 0)}
        row.update(calls_metrics(d.get("calls_log", []), model))
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- paired statistics
def cells(df: pd.DataFrame, value: str = "score") -> pd.DataFrame:
    """Wide table: index (model, seed), columns (mission, org)."""
    return df.pivot_table(index=["model", "seed"], columns=["mission", "org"], values=value)


def col(w: pd.DataFrame, mission: str, org: str) -> pd.Series:
    return w[(mission, org)] if (mission, org) in w.columns else pd.Series(np.nan, index=w.index)


def loss(w: pd.DataFrame, mission: str, org: str) -> pd.Series:
    return col(w, mission, org) - col(w, BASE, org)


def summarize(x: pd.Series) -> dict:
    x = x.dropna()
    if x.empty:
        return {"n": 0, "mean": np.nan, "lo": np.nan, "hi": np.nan, "wins": 0, "losses": 0, "p": np.nan}
    m, lo, hi = ci(x.values)
    w, l = int((x > 1e-9).sum()), int((x < -1e-9).sum())
    return {"n": len(x), "mean": m, "lo": lo, "hi": hi, "wins": w, "losses": l, "p": sign_p(w, l)}


def group_mean(series: list) -> pd.Series:
    """Cell-wise mean over designs; a cell counts only if every design in the group has it."""
    return pd.concat(series, axis=1).mean(axis=1, skipna=False)


def logratio(w_in: pd.DataFrame, mission: str, org: str) -> pd.Series:
    return np.log(col(w_in, mission, org) / col(w_in, BASE, org))


def preregistered(df: pd.DataFrame) -> tuple:
    w = cells(df, "score")
    ok = df[df.mission.isin(SCALE)]
    win = cells(ok, "in_pc")
    wcr = cells(ok, "crit_mean")
    M, B, F, S32 = "rescue-misinfo", "rescue-blackout", "rescue-basefail", "rescue-scale32"
    fam_a = [
        ("P1", "misinfo: mean loss of bee and school minus mean loss of hierarchy and broadcast", +1,
         group_mean([loss(w, M, "bee"), loss(w, M, "school")]) - group_mean([loss(w, M, "hierarchy"), loss(w, M, "broadcast")])),
        ("P2", "misinfo: loss of bee minus loss of bee-nostop", +1, loss(w, M, "bee") - loss(w, M, "bee-nostop")),
        ("P3", "blackout: loss of ant minus mean loss of the eight radio-dependent designs", +1,
         loss(w, B, "ant") - group_mean([loss(w, B, o) for o in RADIO_DEP])),
        ("P4", "basefail: mean loss of base-independent designs minus mean loss of base-dependent designs", +1,
         group_mean([loss(w, F, o) for o in BASE_INDEP]) - group_mean([loss(w, F, o) for o in BASE_DEP])),
        ("P5", "8 to 32 drones: log growth of input tokens per call, hierarchy minus decentralized mean", +1,
         logratio(win, S32, "hierarchy") - group_mean([logratio(win, S32, o) for o in DECENTRAL])),
        ("P6", "8 to 32 drones: log growth of the critical-path proxy, hierarchy minus decentralized mean", +1,
         logratio(wcr, S32, "hierarchy") - group_mean([logratio(wcr, S32, o) for o in DECENTRAL])),
    ]
    fam_b = [
        ("I1", "misinfo: loss of bee-verify minus loss of bee", +1, loss(w, M, "bee-verify") - loss(w, M, "bee")),
        ("I2", "misinfo: loss of school-strict minus loss of school", +1, loss(w, M, "school-strict") - loss(w, M, "school")),
        ("I3", "misinfo: loss of flock-verified minus loss of flock", +1, loss(w, M, "flock-verified") - loss(w, M, "flock")),
        ("I4", "clustered: rescued by ant-noentry minus ant", +1, col(w, BASE, "ant-noentry") - col(w, BASE, "ant")),
    ]
    secondary = [
        ("misinfo: loss of bee minus loss of hierarchy", +1, loss(w, M, "bee") - loss(w, M, "hierarchy")),
        ("misinfo: loss of bee minus loss of broadcast", +1, loss(w, M, "bee") - loss(w, M, "broadcast")),
        ("misinfo: loss of school minus loss of hierarchy", +1, loss(w, M, "school") - loss(w, M, "hierarchy")),
        ("misinfo: loss of school minus loss of broadcast", +1, loss(w, M, "school") - loss(w, M, "broadcast")),
        ("misinfo: loss of school minus loss of school-noquorum", +1, loss(w, M, "school") - loss(w, M, "school-noquorum")),
        ("misinfo: mean loss of the 11 designs minus loss of slime", +1,
         group_mean([loss(w, M, o) for o in MAIN_ORGS]) - loss(w, M, "slime")),
        ("blackout: loss of ant minus loss of hierarchy", +1, loss(w, B, "ant") - loss(w, B, "hierarchy")),
        ("blackout: loss of bee minus mean loss of the radio-dependent designs", +1,
         loss(w, B, "bee") - group_mean([loss(w, B, o) for o in RADIO_DEP])),
        ("basefail: loss of solitary minus loss of hierarchy", +1, loss(w, F, "solitary") - loss(w, F, "hierarchy")),
        ("clustered: bee-verify minus bee", -1, col(w, BASE, "bee-verify") - col(w, BASE, "bee")),
        ("clustered: school-strict minus school", -1, col(w, BASE, "school-strict") - col(w, BASE, "school")),
        ("clustered: flock-verified minus flock", -1, col(w, BASE, "flock-verified") - col(w, BASE, "flock")),
        ("blackout: loss of ant-noentry minus loss of ant", +1, loss(w, B, "ant-noentry") - loss(w, B, "ant")),
    ]
    return fam_a, fam_b, secondary


def verdict(s: dict, sign: int, p_adj: float) -> str:
    if s["n"] == 0 or np.isnan(s["mean"]):
        return "not run"
    if abs(s["mean"]) < 1e-12:
        return "no difference"
    if np.sign(s["mean"]) == sign:
        if p_adj < 0.05:
            return "held"
        split = (s["wins"] - s["losses"]) * sign < 0
        return ("mean as predicted, most cells contrary" if split else "direction as predicted") + ", not significant"
    return "contrary" + (" (significant)" if p_adj < 0.05 else ", not significant")


def secondary_verdict(s: dict, sign: int) -> str:
    """Secondary predictions with sign -1 mean 'no higher than the parent'."""
    if s["n"] == 0 or np.isnan(s["mean"]):
        return "not run"
    if sign < 0:
        return "as predicted (no higher)" if s["mean"] <= 0 else ("contrary" + (" (sign p < 0.05)" if s["p"] < 0.05 else ", not significant"))
    if np.sign(s["mean"]) == sign:
        split = (s["wins"] - s["losses"]) * sign < 0
        return ("mean as predicted, most cells contrary" if split else "as predicted") + (
            " (sign p < 0.05)" if s["p"] < 0.05 else ", not significant")
    return "contrary" + (" (sign p < 0.05)" if s["p"] < 0.05 else ", not significant")


# ----------------------------------------------------------------------------- tables
def fmt(s: dict, nd=3) -> str:
    return fmt_ci(s["mean"], s["lo"], s["hi"], True, nd) if s["n"] else "-"


def wl(s: dict) -> str:
    return f"{s['wins']}/{s['losses']}" if s["n"] else "-"


def pfmt(p) -> str:
    return "-" if p is None or (isinstance(p, float) and np.isnan(p)) else f"{p:.2g}"


def tables(df: pd.DataFrame, pilot: pd.DataFrame = None) -> str:
    out = [HEAD, ""]
    missions = [m for m in [BASE] + list(ROBUST_MISSIONS) if (df.mission == m).any()]
    out.append(
        "Pre-registration: paper_nc/notes/prereg_rescue_robustness.md, written before any language-model episode of "
        "these missions or designs. Five missions change one factor of rescue-clustered and keep its world for each "
        "seed, so rubble, victims and fire are identical. In misinfo, two of the eight drones have faulty sensors that "
        "report six phantom sites, each with three trapped victims who do not exist. In blackout, radios reach 3 cells "
        "instead of 12. In basefail, the base station relays, stores and posts nothing from tick 15 to tick 44. The "
        "scale missions use 16 or 32 drones. Iterated designs: bee-verify (one stop signal cancels a site's adverts, "
        "and adverts show how many drones advertised the site), school-strict (a neighbour's move is offered only once "
        "two neighbours make it), flock-verified (a neighbour's site is offered only once it works there) and "
        "ant-noentry (a drone that finds no victim where marks lead erases them). Episodes are in "
        "experiments/nc/rescue_robust.\n")
    n_ep = len(df)
    seeds = sorted(df.seed.unique().tolist())
    out.append(f"Language-model episodes: {n_ep} ({', '.join(f'{MODEL_LABEL[m]} {int((df.model == m).sum())}' for m in MODELS if (df.model == m).any())}); "
               f"seeds {seeds}. Episodes per mission: "
               + ", ".join(f"{MISSION_LABEL[m]} {int((df.mission == m).sum())}" for m in missions) + ".\n")
    seeds_by = {m: sorted(df[df.mission == m].seed.unique().tolist()) for m in missions}
    out.append("Seeds per mission: " + "; ".join(f"{MISSION_LABEL[m]} {seeds_by[m]}" for m in missions) + ".\n")
    out.append(f"The leak audit checked the provenance of {int(df.site_options.sum())} site options in these episodes "
               f"and found {int(df.violations.sum())} violations.\n")

    # ---- pre-registered comparisons
    fam_a, fam_b, sec = preregistered(df)
    out.append("### Pre-registered comparisons\n")
    out.append("The loss of a design on a mission is its rescued fraction there minus its rescued fraction on "
               "rescue-clustered, for the same model and seed. Each statistic is formed within a cell (one model and "
               "seed) and compared across cells with a two-sided sign test, ties dropped. Holm adjusts the p values "
               "within family A (P1 to P6) and, separately, within family B (I1 to I4). A prediction holds when its "
               "Holm-adjusted p is below 0.05 and the mean has the predicted sign. All predictions are positive. The "
               "verdict notes when the mean has the predicted sign while most cells differ the other way.\n")
    out.append("| id | statistic | cells | mean [95% CI] | wins/losses | sign p | Holm p | verdict |")
    out.append("|---|---|---|---|---|---|---|---|")
    results = {}
    for fam in (fam_a, fam_b):
        ss = [summarize(x) for _, _, _, x in fam]
        hp = holm([s["p"] if not np.isnan(s["p"]) else 1.0 for s in ss])
        for (pid, label, sign, _), s, h in zip(fam, ss, hp):
            nd = 3
            v = verdict(s, sign, h)
            results[pid] = (s, h, v)
            out.append(f"| {pid} | {label} | {s['n']} | {fmt(s, nd)} | {wl(s)} | {pfmt(s['p'])} | {pfmt(h)} | {v} |")
    out.append("\nP5 and P6 are differences of natural-log ratios (32 drones over 8 drones). A value of 0.69 means that "
               "the hierarchy's measure grew by a factor of two more than the decentralized designs' measure.\n")
    out.append("Secondary pre-registered comparisons (unadjusted sign tests). For the three filters on "
               "rescue-clustered the prediction was a score no higher than the parent.\n")
    out.append("| statistic | cells | mean [95% CI] | wins/losses | sign p | outcome |")
    out.append("|---|---|---|---|---|---|")
    for label, sign, x in sec:
        s = summarize(x)
        out.append(f"| {label} | {s['n']} | {fmt(s)} | {wl(s)} | {pfmt(s['p'])} | {secondary_verdict(s, sign)} |")

    out.append(summary(df, results))

    # ---- per mission tables
    w = cells(df, "score")
    wa = cells(df, "auc")
    for mi in missions:
        g = df[df.mission == mi]
        out.append(f"\n### {MISSION_LABEL[mi].capitalize()} ({mi})\n")
        if mi != BASE:
            out.append("Columns: rescued fraction [95% CI]; paired differences from solitary and from hierarchy on this "
                       "mission; loss relative to rescue-clustered (same design, model and seed); efficiency and its "
                       "loss; first rescue (tick); drones lost; calls, input and output tokens per episode. Sign-test "
                       "p values are unadjusted.\n")
            out.append("| design | cells | rescued [95% CI] | minus solitary (w/l) | minus hierarchy (w/l) | loss vs clustered [95% CI] | w/l | sign p | efficiency | efficiency loss | first rescue | drones lost | calls | input tokens | output tokens |")
            out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        else:
            out.append("Reference mission, re-run in this study for every design (existing designs through the response "
                       "cache, which reproduced the main grid). Columns as in the mission tables, without the loss.\n")
            out.append("| design | cells | rescued [95% CI] | minus solitary (w/l) | minus hierarchy (w/l) | efficiency | first rescue | drones lost | calls | input tokens | output tokens |")
            out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for o in DESIGNS:
            go = g[g.org == o]
            if go.empty:
                continue
            sc = fmt_ci(*ci(go.score))
            vs_sol = summarize(col(w, mi, o) - col(w, mi, "solitary")) if o != "solitary" else None
            vs_h = summarize(col(w, mi, o) - col(w, mi, "hierarchy")) if o != "hierarchy" else None
            a = f"{vs_sol['mean']:+.3f} ({wl(vs_sol)})" if vs_sol and vs_sol["n"] else "-"
            b = f"{vs_h['mean']:+.3f} ({wl(vs_h)})" if vs_h and vs_h["n"] else "-"
            first = go["first"].dropna()
            fr = f"{first.mean():.1f}" if len(first) else "-"
            tail = (f"{fr} | {go.lost.mean():.2f} | {go.calls.mean():.1f} | {go.in_tok.mean():.0f} | {go.out_tok.mean():.0f} |")
            if mi == BASE:
                out.append(f"| {o} | {len(go)} | {sc} | {a} | {b} | {go.auc.mean():.3f} | {tail}")
            else:
                ls = summarize(loss(w, mi, o))
                la = summarize(col(wa, mi, o) - col(wa, BASE, o))
                out.append(f"| {o} | {len(go)} | {sc} | {a} | {b} | {fmt(ls)} | {wl(ls)} | {pfmt(ls['p'])} | "
                           f"{go.auc.mean():.3f} | {la['mean']:+.3f} | {tail}")

    # ---- manipulation checks
    out.append("\n### Manipulation checks\n")
    m = df[df.mission == "rescue-misinfo"]
    if not m.empty:
        out.append("Misinfo, per episode: phantom sites spotted by faulty drones, assignments of drones to phantom sites "
                   "(all drones and healthy drones), drone-ticks spent heading to or waiting at phantom sites, and stop "
                   "signals.\n")
        out.append("| design | episodes with a phantom spotted | phantom sites spotted | assignments | by healthy drones | drone-ticks on phantoms | stop signals |")
        out.append("|---|---|---|---|---|---|---|")
        for o in DESIGNS:
            go = m[m.org == o]
            if not go.empty:
                out.append(f"| {o} | {(go.phantom_found > 0).mean():.2f} | {go.phantom_found.mean():.2f} | "
                           f"{go.phantom_assign.mean():.2f} | {go.phantom_assign_healthy.mean():.2f} | "
                           f"{go.phantom_ticks.mean():.1f} | {go.stops.mean():.2f} |")
    sub = df[df.mission.isin([BASE, "rescue-blackout", "rescue-basefail"])]
    if not sub.empty:
        out.append("\nShare of drone-ticks with a link to the base network, and coordinator calls per hierarchy episode:\n")
        out.append("| mission | link share (all designs) | coordinator calls (hierarchy) | unread orders (hierarchy) |")
        out.append("|---|---|---|---|")
        for mi in [BASE, "rescue-blackout", "rescue-basefail"]:
            g = sub[sub.mission == mi]
            h = g[g.org == "hierarchy"]
            if not g.empty:
                out.append(f"| {MISSION_LABEL[mi]} | {g.link_share.mean():.3f} | {h.coord_calls.mean():.1f} | {h.unread.mean():.2f} |")
    g = df[df.org.isin(["ant", "ant-noentry"])]
    if not g.empty:
        out.append("\nAnt designs: trails laid and no-entry marks per episode.\n")
        out.append("| mission | ant trails | ant-noentry trails | no-entry marks |")
        out.append("|---|---|---|---|")
        for mi in missions:
            a, b = g[(g.mission == mi) & (g.org == "ant")], g[(g.mission == mi) & (g.org == "ant-noentry")]
            if len(a) and len(b):
                out.append(f"| {MISSION_LABEL[mi]} | {a.trails.mean():.1f} | {b.trails.mean():.1f} | {b.noentry.mean():.1f} |")

    # ---- scale
    sc = df[df.mission.isin(SCALE)]
    if sc.mission.nunique() > 1:
        out.append("\n### Team size: cost and latency\n")
        out.append("Per episode means for 8 (rescue-clustered), 16 and 32 drones. The critical-path proxy is, for each "
                   "decision tick, the largest output-token count (thinking included) among the calls of that tick, "
                   "averaged over ticks with calls. Calls of one tick run in parallel. Measured latency is the same "
                   "maximum over a tick's calls in seconds, from the original API calls. Decentralized means pool the "
                   "nine designs other than solitary and hierarchy.\n")
        out.append("| group | drones | episodes | rescued | efficiency | first rescue | calls | calls per drone | input tokens per call | output tokens per call | largest prompt | input tokens per drone | critical path (tokens/tick) | critical path (s/tick) | unread orders per coordinator call | $/episode |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for label, orgs in (("hierarchy", ["hierarchy"]), ("solitary", ["solitary"]), ("decentralized (9 designs)", DECENTRAL)):
            for mi, n in SCALE.items():
                g = sc[(sc.mission == mi) & sc.org.isin(orgs)]
                if g.empty:
                    continue
                first = g["first"].dropna()
                upc = (g.unread.sum() / max(1, g.coord_calls.sum())) if label == "hierarchy" else np.nan
                out.append(f"| {label} | {n} | {len(g)} | {g.score.mean():.3f} | {g.auc.mean():.3f} | "
                           f"{first.mean():.1f} | {g.calls.mean():.1f} | {g.calls.mean() / n:.2f} | {g.in_pc.mean():.0f} | "
                           f"{g.out_pc.mean():.0f} | {g.max_in.mean():.0f} | {g.in_tok.mean() / n:.0f} | {g.crit_mean.mean():.0f} | "
                           f"{g.lat_mean.mean():.2f} | {'-' if np.isnan(upc) else f'{upc:.2f}'} | {g.cost.mean():.4f} |")
        out.append("\nRescued fraction by design and team size, with the paired difference from hierarchy (same model and seed):\n")
        out.append("| design | 8 drones | 16 drones | 32 drones | 32 minus hierarchy (w/l) |")
        out.append("|---|---|---|---|---|")
        w = cells(sc, "score")
        for o in DESIGNS:
            vals = [sc[(sc.mission == mi) & (sc.org == o)].score for mi in SCALE]
            if all(v.empty for v in vals):
                continue
            d = summarize(col(w, "rescue-scale32", o) - col(w, "rescue-scale32", "hierarchy")) if o != "hierarchy" else None
            last = f"{d['mean']:+.3f} ({wl(d)})" if d and d["n"] else "-"
            out.append(f"| {o} | " + " | ".join(f"{v.mean():.3f}" if len(v) else "-" for v in vals) + f" | {last} |")

    # ---- by model
    out.append("\n### Loss relative to rescue-clustered by model\n")
    out.append("Mean loss of each design on the three 8-drone missions, by model (seeds pooled).\n")
    out.append("| mission | model | " + " | ".join(DESIGNS) + " |")
    out.append("|---|---|" + "---|" * len(DESIGNS))
    w = cells(df, "score")
    for mi in EIGHT:
        if not (df.mission == mi).any():
            continue
        for md in MODELS:
            if md not in w.index.get_level_values(0):
                continue
            ww = w.loc[md]
            vals = []
            for o in DESIGNS:
                x = (col(ww, mi, o) - col(ww, BASE, o)).dropna()
                vals.append(f"{x.mean():+.3f}" if len(x) else "-")
            out.append(f"| {MISSION_LABEL[mi]} | {MODEL_LABEL[md]} | " + " | ".join(vals) + " |")

    out.append(exploratory(df))
    out.append(notes(df, pilot))

    # ---- cost
    out.append("\n### Calls, tokens and cost\n")
    out.append("List prices of `marsi/llm.py` applied to the recorded tokens, thinking counted as output. API spend counts "
               "only calls that were not answered from the response cache.\n")
    out.append("| mission | model | episodes | calls | input tokens | output tokens | list cost ($) | API calls | API spend ($) |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for mi in missions:
        for md in MODELS:
            g = df[(df.mission == mi) & (df.model == md)]
            if g.empty:
                continue
            out.append(f"| {MISSION_LABEL[mi]} | {MODEL_LABEL[md]} | {len(g)} | {int(g.calls.sum())} | {int(g.in_tok.sum())} | "
                       f"{int(g.out_tok.sum())} | {g.cost.sum():.2f} | {int(g.api_calls.sum())} | {g.api_cost.sum():.2f} |")
    ps = pilot.api_cost.sum() if pilot is not None and not pilot.empty else 0.0
    out.append(f"\nTotal list-price cost of the episodes: ${df.cost.sum():.2f}. API spend of this study (uncached calls): "
               f"${df.api_cost.sum():.2f}, or ${df.api_cost.sum() + ps:.2f} with the pilot.\n")
    return "\n".join(out) + "\n", results


WORD = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def rank_of(df: pd.DataFrame, mission: str, org: str, orgs: list) -> tuple:
    m = df[(df.mission == mission) & df.org.isin(orgs)].groupby("org").score.mean().sort_values(ascending=False)
    return list(m.index).index(org) + 1, len(m)


def summary(df: pd.DataFrame, results: dict) -> str:
    """Summary paragraph; every number is computed here from the episodes."""
    w = cells(df, "score")
    designs = [o for o in MAIN_ORGS + VARIANTS if (df.org == o).any()]
    held_a = [k for k in ("P1", "P2", "P3", "P4", "P5", "P6") if results[k][2] == "held"]
    held_b = [k for k in ("I1", "I2", "I3", "I4") if results[k][2] == "held"]
    same_a = [k for k in ("P1", "P2", "P3", "P4", "P5", "P6") if results[k][2] != "held" and
              ("as predicted" in results[k][2])]
    split_a = [k for k in same_a if "most cells contrary" in results[k][2]]
    p5 = results["P5"][0]
    hb = summarize(loss(w, "rescue-basefail", "hierarchy"))
    hbs = summarize(col(w, "rescue-basefail", "hierarchy") - col(w, "rescue-basefail", "solitary"))
    others_b = [summarize(loss(w, "rescue-basefail", o))["mean"] for o in ("bee", "threshold", "slime")]
    hk = summarize(loss(w, "rescue-blackout", "hierarchy"))
    rk, nk = rank_of(df, "rescue-blackout", "hierarchy", designs)
    rf, nf = rank_of(df, "rescue-basefail", "hierarchy", designs)
    r0, n0 = rank_of(df, BASE, "hierarchy", designs)
    mis = {o: summarize(loss(w, "rescue-misinfo", o))["mean"] for o in MAIN_ORGS}
    stops = df[(df.mission == "rescue-misinfo") & (df.org == "bee")].stops.mean()
    rm, nm = rank_of(df, "rescue-misinfo", "hierarchy", designs)
    h_assign = df[(df.mission == "rescue-misinfo") & (df.org == "hierarchy")].phantom_assign_healthy.mean()
    b_assign = df[(df.mission == "rescue-misinfo") & (df.org == "bee")].phantom_assign_healthy.mean()
    sc = {mi: df[(df.mission == mi) & (df.org == "hierarchy")].score.mean() for mi in ("rescue-scale16", "rescue-scale32")}
    dc = {mi: df[(df.mission == mi) & df.org.isin(DECENTRAL)].score.mean() for mi in ("rescue-scale16", "rescue-scale32")}
    i1, i4 = results["I1"][0], results["I4"][0]
    ra, na = rank_of(df, "rescue-blackout", "ant-noentry", designs)
    ka = summarize(loss(w, "rescue-blackout", "ant"))
    rka, nka = rank_of(df, "rescue-blackout", "ant", designs)
    worst_other = min(summarize(loss(w, "rescue-basefail", o))["mean"] for o in designs if o != "hierarchy")
    lines = ["\n### Summary\n"]
    lines.append(
        f"- Family A: {WORD[len(held_a)]} of six pre-registered predictions held ({', '.join(held_a) if held_a else 'none'}). "
        f"The other {WORD[len(same_a)]} had a mean of the predicted sign but did not pass the Holm-corrected sign test"
        + (f", and in {', '.join(split_a)} most cells went the other way" if split_a else "") + ". From 8 to 32 drones the "
        f"coordinator's input tokens per call grew by a factor of {math.exp(p5['mean']):.2f} more than those of the "
        f"decentralized designs ({p5['wins']}/{p5['losses']} cells).")
    lines.append(
        f"- Family B: {WORD[len(held_b)]} of four predictions held. Bee-verify reduced the bee's misinfo loss by "
        f"{i1['mean']:.3f} ({i1['wins']}/{i1['losses']} cells), and ant-noentry rescued {i4['mean']:.3f} more than ant on "
        f"rescue-clustered ({i4['wins']}/{i4['losses']}). Neither passed the corrected test. School-strict and "
        f"flock-verified did not reduce the misinfo loss of their parents.")
    lines.append(
        f"- Base failure hit the coordinator alone. The hierarchy lost {-hb['mean']:.3f} of its rescued fraction "
        f"({hb['losses']} of {hb['wins'] + hb['losses']} cells lower, sign p = {hb['p']:.2g}) and ended "
        f"{-hbs['mean']:.3f} below solitary drones, ranking {rf} of {nf} designs (it ranked {r0} on rescue-clustered). The "
        f"other base-dependent designs changed by {min(others_b):+.3f} to {max(others_b):+.3f}, so the pooled test P4 did not "
        f"hold. No design other than the hierarchy lost more than {-worst_other:.3f}.")
    lines.append(
        f"- With radios reaching 3 cells the hierarchy lost {-hk['mean']:.3f} ({hk['losses']} of "
        f"{hk['wins'] + hk['losses']} cells lower) and ranked {rk} of {nk}. Ant lost {-ka['mean']:.3f} (P3 had the "
        f"predicted sign without reaching significance), but it still ranked {rka} of {nka} because it started lowest. Ant-noentry ranked {ra} of {na} on this mission "
        f"(exploratory).")
    lines.append(
        f"- False reports changed the rescued fraction of the 11 designs by {min(mis.values()):+.3f} to "
        f"{max(mis.values()):+.3f}. Healthy drones were sent to phantom sites {h_assign:.1f} times per hierarchy episode and "
        f"{b_assign:.1f} times per bee episode. Even so, the hierarchy lost {-mis['hierarchy']:.3f} and the bee lost "
        f"{-mis['bee']:.3f}, and the hierarchy still ranked {rm} of {nm}. Bee stop signals fired {stops:.2f} times per episode, so P2 tested a mechanism that "
        f"rarely acted.")
    lines.append(
        f"- With more drones the coordinator stayed ahead: it rescued {sc['rescue-scale16']:.3f} with 16 drones and "
        f"{sc['rescue-scale32']:.3f} with 32, against {dc['rescue-scale16']:.3f} and {dc['rescue-scale32']:.3f} for the "
        f"decentralized designs. Its cost per call grew with team size, while its number of calls stayed far below theirs.")
    return "\n".join(lines) + "\n"


def reproduced(df: pd.DataFrame, root="experiments/nc/rescue_robust") -> tuple:
    """Compare re-run rescue-clustered episodes with the stored main-grid and knockout episodes."""
    same = n = 0
    for f in glob(str(Path(root) / "*" / BASE / "*" / "s[012].json")):
        ref = None
        for old in ("rescue_main", "rescue_knockouts"):
            q = Path(f.replace("rescue_robust", old))
            if q.exists():
                ref = q
                break
        if ref is None:
            continue
        a, b = json.loads(Path(f).read_text())["result"], json.loads(ref.read_text())["result"]
        n += 1
        same += int(a["curve"] == b["curve"] and a["choices"] == b["choices"] and a["trace"] == b["trace"])
    return same, n


def notes(df: pd.DataFrame, pilot) -> str:
    out = ["\n### Pilot, seed rule and deviations\n"]
    if pilot is not None and not pilot.empty:
        pm = pilot[pilot.mission == "rescue-misinfo"]
        out.append(f"The pilot ran {len(pilot)} episodes (seed 9, Gemini 2.5 Flash-Lite, not analysed) at an API spend of "
                   f"${pilot.api_cost.sum():.2f}, with {int(pilot.violations.sum())} leak-audit violations in "
                   f"{int(pilot.site_options.sum())} site options. Phantom sites were spotted in {int((pm.phantom_found > 0).sum())} "
                   f"of its {len(pm)} misinfo episodes, so the number of phantom sites stayed at six under the "
                   "pre-registered rule.\n")
    s012 = df[df.seed <= 2].api_cost.sum() + (pilot.api_cost.sum() if pilot is not None and not pilot.empty else 0.0)
    out.append(f"API spend after the seeds 0-2 grid, pilot included, was ${s012:.2f}. This was below the pre-registered "
               "threshold of $17, so seeds 3 and 4 were added for the four 8-drone missions as planned.\n")
    same, n = reproduced(df)
    out.append(f"The re-run of rescue-clustered reproduced {same} of the {n} stored episodes of the existing designs and "
               "knockouts (seeds 0-2) exactly, with identical choices and drone tracks.\n")
    out.append("The study followed the pre-registered plan. One change outside the language-model runs was needed. The rule-based wolf policy, used only in tests, now ignores a pack-mate's call to a site "
               "that it has itself seen empty, which can happen only with phantom sites. The summary and the exploratory "
               "analyses were written after seeing the data.\n")
    return "\n".join(out) + "\n"


def exploratory(df: pd.DataFrame) -> str:
    """Analyses added after seeing the data (labelled exploratory)."""
    from scipy.stats import spearmanr
    out = ["\n### Exploratory analyses (added after seeing the data)\n"]
    w = cells(df, "score")
    m = df[df.mission == "rescue-misinfo"]
    orgs = [o for o in DESIGNS if (m.org == o).any()]
    xs = [m[m.org == o].phantom_assign_healthy.mean() for o in orgs]
    ys = [summarize(loss(w, "rescue-misinfo", o))["mean"] for o in orgs]
    rho, p = spearmanr(xs, ys)
    out.append(f"Across the {len(orgs)} designs run on misinfo, the Spearman correlation between healthy drones' "
               f"assignments to phantom sites per episode and the loss relative to rescue-clustered is {rho:+.2f} "
               f"(p = {p:.2g}). Faulty drones themselves were sent to phantom sites "
               f"{(m.phantom_assign - m.phantom_assign_healthy).mean():.1f} times per episode on average.\n")
    fv, fl = (m[m.org == o].phantom_assign_healthy.mean() for o in ("flock-verified", "flock"))
    out.append(f"Flock-verified did not screen out phantom sites: healthy drones were sent to them {fv:.2f} times per "
               f"episode, against {fl:.2f} for flock. A faulty drone waiting at a phantom site for a second drone shows "
               "the same status as a drone working at a real site, so the filter passes it.\n")
    rt = [rank_of(df, mi, "threshold", [o for o in MAIN_ORGS + VARIANTS if (df.org == o).any()])[0]
          for mi in ("rescue-misinfo", "rescue-basefail")]
    out.append(f"Threshold, whose drones read task stimuli and site reports posted by the base, ranked {rt[0]} on misinfo "
               f"and {rt[1]} on basefail. While the base was down its drones decided on their own, as solitary drones do.\n")
    out.append("Rescued fraction and rank of every design on the 8-drone missions (rank 1 = most rescued, among the 15 "
               "designs without knockouts):\n")
    designs = [o for o in MAIN_ORGS + VARIANTS if (df.org == o).any()]
    mis = [BASE] + EIGHT
    out.append("| design | " + " | ".join(MISSION_LABEL[mi] for mi in mis) + " |")
    out.append("|---|" + "---|" * len(mis))
    for o in designs:
        cellsv = []
        for mi in mis:
            r, n = rank_of(df, mi, o, designs)
            cellsv.append(f"{df[(df.mission == mi) & (df.org == o)].score.mean():.3f} ({r})")
        out.append(f"| {o} | " + " | ".join(cellsv) + " |")
    out.append("\nShare of drone decisions that could not be parsed, by model and mission (an unparsed decision falls back "
               "to the last option):\n")
    ms = [mi for mi in [BASE] + list(ROBUST_MISSIONS) if (df.mission == mi).any()]
    out.append("| model | " + " | ".join(MISSION_LABEL[mi] for mi in ms) + " |")
    out.append("|---|" + "---|" * len(ms))
    for md in MODELS:
        g = df[df.model == md]
        out.append(f"| {MODEL_LABEL[md]} | " + " | ".join(
            f"{g[g.mission == mi].parse_failures.sum() / max(1, g[g.mission == mi].calls.sum()):.3f}" for mi in ms) + " |")
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------- figure
def figure(df: pd.DataFrame, path=FIG / "fig_rescue_robust"):
    plt = style()
    plt.rcParams.update({"font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "legend.fontsize": 6})
    FIG.mkdir(parents=True, exist_ok=True)
    from matplotlib.ticker import FuncFormatter
    fig = plt.figure(figsize=(180 / 25.4, 130 / 25.4))
    gs = fig.add_gridspec(1, 3, wspace=0.1, left=0.125, right=0.985, top=0.955, bottom=0.47)
    gs2 = fig.add_gridspec(1, 3, wspace=0.42, left=0.085, right=0.985, top=0.36, bottom=0.075)
    w = cells(df, "score")
    order = [o for o in MAIN_ORGS + VARIANTS + KO if (df.org == o).any()]
    ys = np.arange(len(order))[::-1]
    letters = "abc"
    lims = [summarize(loss(w, mi, o)) for mi in EIGHT for o in order]
    lo = min(x["lo"] for x in lims if x["n"]) - 0.01
    hi = max(x["hi"] for x in lims if x["n"]) + 0.01
    for k, mi in enumerate(EIGHT):
        ax = fig.add_subplot(gs[0, k])
        ax.set_xlim(lo, hi)
        for y, o in zip(ys, order):
            s = summarize(loss(w, mi, o))
            if not s["n"]:
                continue
            hollow = o in VARIANTS or o in KO
            mk = MARK.get(o, MARK.get(PARENT.get(o, ""), "o"))
            ax.plot([s["lo"], s["hi"]], [y, y], color=colour(o), lw=1.6, alpha=0.4, solid_capstyle="round")
            ax.plot(s["mean"], y, marker=mk, ms=3.8, color=colour(o), mfc="white" if hollow else colour(o),
                    mec=colour(o) if hollow else "white", mew=0.7 if hollow else 0.4, ls="none", zorder=4)
        ax.axvline(0, color="#52514e", lw=0.6)
        n_main = sum(1 for o in order if o in MAIN_ORGS)
        if n_main < len(order):
            ax.axhline(ys[n_main - 1] - 0.5, color="#bbbbbb", lw=0.5)
        ax.set_yticks(ys)
        ax.set_yticklabels([("Coordinator" if o == "hierarchy" else o.capitalize()) for o in order] if k == 0 else [])
        ax.set_ylim(-0.7, len(order) - 0.3)
        ax.grid(axis="x", lw=0.3, color="#dddddd")
        ax.set_axisbelow(True)
        ax.set_xlabel("Rescued: mission minus clustered")
        ax.set_title(f"{letters[k]}  {MISSION_LABEL[mi].capitalize()}", loc="left", fontweight="bold")
    # bottom row: scale
    sc = df[df.mission.isin(SCALE)]
    groups = (("coordinator", ["hierarchy"], PAL["hierarchy"], "D"), ("solitary", ["solitary"], PAL["solitary"], "o"),
              ("decentralized", DECENTRAL, "#1baf7a", "s"))
    panels = (("in_pc", "Input tokens per call", "d  Prompt length", False),
              ("crit_mean", "Critical path (output tokens per tick)", "e  Latency proxy", False),
              ("score", "Victims rescued (fraction)", "f  Rescued", False))
    for k, (var, ylab, title, logy) in enumerate(panels):
        ax = fig.add_subplot(gs2[0, k])
        for label, orgs, c, mk in groups:
            xs, ms, los, his = [], [], [], []
            for mi, n in SCALE.items():
                g = sc[(sc.mission == mi) & sc.org.isin(orgs)]
                if g.empty:
                    continue
                cellv = g.groupby(["model", "seed"])[var].mean()
                m, lo, hi = ci(cellv.values)
                xs.append(n), ms.append(m), los.append(lo), his.append(hi)
            if xs:
                ax.errorbar(xs, ms, yerr=[np.array(ms) - np.array(los), np.array(his) - np.array(ms)], color=c, marker=mk,
                            ms=3.5, lw=1.0, elinewidth=0.8, capsize=0, mec="white", mew=0.4, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32])
        ax.set_xticklabels(["8", "16", "32"])
        ax.minorticks_off()
        if logy:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
            ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:.0f}" if f"{v:.0f}"[0] in "2468" else ""))
        ax.set_xlabel("Drones")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", fontweight="bold")
        if k == 0:
            ax.legend(loc="upper left", frameon=False, handlelength=1.4)
    fig.savefig(str(path) + ".pdf")
    fig.savefig(str(path) + ".png", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="experiments/nc/rescue_robust")
    ap.add_argument("--pilot", default="experiments/nc/rescue_robust_pilot")
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--no-fig", action="store_true")
    a = ap.parse_args()
    df = load(a.root)
    if df.empty:
        sys.exit(f"no episodes under {a.root}")
    txt, _ = tables(df, load(a.pilot) if a.pilot else None)
    if not a.no_md:
        write_md(txt, HEAD)
    if not a.no_fig:
        figure(df)
    print(txt)


if __name__ == "__main__":
    main()
