#!/usr/bin/env python3
"""Behaviour router: development tables, the evolutionary search's trajectory, and the pre-registered held-out
confirmation (registrations/router_protocol.md, registrations/prereg_router.md).

  python3 scripts/nc_router.py dev --versions router-v1,router-v2       # development tables (stdout)
  python3 scripts/nc_router.py confirm [--boot 10000]                     # confirmation, RESULTS_NC.md, figure
  python3 scripts/nc_router.py confirm --fig-only                         # the figure only (RESULTS_NC.md untouched)

Code: natureenv/router.py, rescueenv/router.py; runner scripts/nc_router_run.py. The normalized score is that of the
roost study (scripts/nc_design_confirm.py): nest-site selection and migration the score, competition the food share,
foraging the food over the largest food of solitary, bee, hierarchy and board in the same mission and seed over the
models of the block; RescueEnv the rescued fraction. The router never sets the scale.
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import hashlib
import json
import os
import sys
import warnings
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = paper_root()
os.chdir(ROOT_DIR)
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_design_confirm as DC  # noqa: E402

NE_ROOTS = DC.NE_ROOTS + ["experiments/nc/router_dev", "experiments/nc/router_confirm"]
RE_ROOTS = DC.RE_ROOTS + ["experiments/nc/router_dev/rescue", "experiments/nc/router_confirm/rescue"]
DEV_MODELS = DC.DEV_MODELS
FAMILIES = DC.FAMILIES
NATURE_STD = DC.NATURE_STD if hasattr(DC, "NATURE_STD") else None
ROOST_N, ROOST_R = "roost-v3", "roost-v1"
REF = ["solitary", "bee", "hierarchy", "board"]
RE_REF = ["solitary", "bee", "broadcast", "hierarchy"]
MODEL_LABEL = DC.MODEL_LABEL

# situation of each mission (analysis only: the router never sees it)
SITUATION = {}
for _m in ["nest-k4-static", "nest-k7-static", "forage-patchy", "forage-growth", "trail-static", "migrate-f30", "migrate-f10",
           "compete-patchy-vs-solitary", "compete-patchy-vs-broadcast", "compete-patchy-vs-hierarchy",
           "compete-growth-vs-solitary", "compete-growth-vs-broadcast", "compete-growth-vs-hierarchy", "rescue-clustered"]:
    SITUATION[_m] = "benign"
for _m in ["nest-k4-loss", "nest-k7-loss", "nest-k4-late", "nest-k7-late", "forage-renew", "trail-shortcut", "trail-block",
           "trail-block-early"]:
    SITUATION[_m] = "change"
for _m in ["migrate-f30-hawks", "migrate-f10-hawks", "migrate-f50-hawks", "migrate-f0-hawks"]:
    SITUATION[_m] = "predation"
for _m in ["nest-k7-liars", "rescue-misinfo"]:
    SITUATION[_m] = "misinformation"
for _m in ["rescue-basefail", "rescue-blackout"]:
    SITUATION[_m] = "centre failure"
SITUATIONS = ["benign", "change", "predation", "misinformation", "centre failure", "scale"]
FRAGILE = ["nest-k7-liars", "trail-block-early", "rescue-misinfo", "rescue-basefail", "rescue-blackout"]
RESCUE_M = ["rescue-clustered", "rescue-misinfo", "rescue-basefail", "rescue-blackout"]


def nature_missions():
    from natureswarm.natureenv.missions import MISSIONS
    return list(MISSIONS), ["nest-k7-liars", "trail-block-early"]


# ----------------------------------------------------------------------------- data
def _cycles(f: str) -> float:
    """Sequential decision cycles: distinct ticks of the decision log (NatureEnv)."""
    p = Path(f).with_suffix(".logs.jsonl")
    if not p.exists():
        return np.nan
    ticks = set()
    for line in p.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if "tick" in row:
            ticks.add(row["tick"])
    return float(len(ticks))


def _router_fields(r: dict) -> dict:
    rt = r.get("router")
    if not rt:
        return {}
    sw = rt.get("switches") or []
    return {"switches": len(sw), "central_share": rt.get("central_share"),
            "first_switch": sw[0][0] if sw else np.nan,
            "first_reason": ("+".join(sw[0][3]) if sw and sw[0][3] else ("-" if not sw else "hold")),
            "vetoes": len(rt.get("vetoes") or []), "epochs": len(rt.get("log") or [])}


def ne_row(f: str) -> dict:
    row = DC._ne_row(f)
    d = json.loads(Path(f).read_text())
    r = d["result"]
    row["auc"] = r.get("auc")
    row["cycles"] = _cycles(f)
    row["n_agents"] = d.get("n_agents")
    row.update(_router_fields(r))
    return row


def load_nature(models, seeds, orgs, missions=None, n=0) -> pd.DataFrame:
    """First root with a cell wins (the same cell in two roots is the same request served from the cache)."""
    seen, rows = set(), []
    suffix = f"-n{n}" if n else ""
    for root in NE_ROOTS:
        for md in models:
            for org in orgs:
                for f in sorted(glob(f"{root}/{md.replace('/', '_')}/*/{org}{suffix}/s*.json")):
                    p = Path(f)
                    seed, mission = int(p.stem[1:]), p.parts[-3]
                    if seed not in seeds or (missions is not None and mission not in missions):
                        continue
                    if (md, mission, org, seed) in seen:
                        continue
                    seen.add((md, mission, org, seed))
                    rows.append(ne_row(f))
    return pd.DataFrame(rows)


def load_rescue(models, seeds, orgs, missions) -> pd.DataFrame:
    seen, rows = set(), []
    for root in RE_ROOTS:
        for md in models:
            for org in orgs:
                for mission in missions:
                    for f in sorted(glob(f"{root}/{md.replace('/', '_')}/{mission}/{org}/s*.json")):
                        seed = int(Path(f).stem[1:])
                        if seed not in seeds or (md, mission, org, seed) in seen:
                            continue
                        seen.add((md, mission, org, seed))
                        d = json.loads(Path(f).read_text())
                        r, st = d["result"], d["llm"]
                        cl = d.get("calls_log") or r.get("calls_log") or []
                        row = {"model": md, "mission": mission, "family": "rescue", "org": org, "seed": seed,
                               "score": r["score"], "norm": r["score"], "auc": r["auc"], "lost": r["lost"],
                               "calls": st["calls"], "parse_failures": st["parse_failures"], "in_tok": st["prompt_tokens"],
                               "out_tok": st["output_tokens"], "cost": st["cost_usd"],
                               "violations": r["audit"]["violations"],
                               "phantom_assign_healthy": r["counts"].get("phantom_assign_healthy", 0),
                               "cycles": float(len({c[0] for c in cl})) if cl else np.nan, "file": f}
                        row.update(_router_fields(r))
                        rows.append(row)
    return pd.DataFrame(rows)


def objective(df: pd.DataFrame, v: str, cen: str = "hierarchy", roo: str = None) -> dict:
    """Mean over missions of router minus the better of the coordinator and the roost (mission means, shared cells)."""
    out = {}
    for m, g in df.groupby("mission"):
        roo_m = roo or (ROOST_R if m.startswith("rescue") else ROOST_N)
        piv = g.pivot_table(index=["model", "seed"], columns="org", values="norm")
        if v not in piv or cen not in piv or roo_m not in piv:
            continue
        piv = piv[[v, cen, roo_m]].dropna()
        if piv.empty:
            continue
        out[m] = {"router": piv[v].mean(), "coordinator": piv[cen].mean(), "roost": piv[roo_m].mean(),
                  "diff": piv[v].mean() - max(piv[cen].mean(), piv[roo_m].mean())}
    return out


def dev_frames(versions):
    std, frag = nature_missions()
    ne = DC.normalize(load_nature(DEV_MODELS, [0, 1, 2], REF + [ROOST_N] + versions, std + frag))
    re_ = load_rescue(DEV_MODELS, [0, 1, 2], RE_REF + [ROOST_R] + versions, RESCUE_M)
    both = pd.concat([ne, re_], ignore_index=True)
    return ne, re_, both


def dev_tables(versions: list) -> str:
    std, frag = nature_missions()
    ne, re_, both = dev_frames(versions)
    vs = [v for v in versions if v in set(both.org)]
    orgs = ["solitary", "bee", "board", "hierarchy", ROOST_N] + vs
    L = ["NatureEnv development set (Gemini 2.5 and 3.1 Flash-Lite, seeds 0-2). Normalized score by family (24 "
         "standard missions) and on the two fragile-pooling missions:\n"]
    L.append("| row | " + " | ".join(orgs) + " |")
    L.append("|---|" + "---|" * len(orgs))
    s24 = ne[ne.mission.isin(std)]
    fam = s24.pivot_table(index="family", columns="org", values="norm")
    for f in FAMILIES:
        L.append(f"| {f} | " + " | ".join(f"{fam.loc[f, o]:.3f}" if o in fam else "-" for o in orgs) + " |")
    g = s24.groupby("org").norm.mean()
    L.append("| 24 standard missions | " + " | ".join(f"{g.get(o, np.nan):.3f}" for o in orgs) + " |")
    for m in frag:
        g = ne[ne.mission == m].groupby("org").norm.mean()
        L.append(f"| {m} | " + " | ".join(f"{g.get(o, np.nan):.3f}" for o in orgs) + " |")
    g = ne[ne.mission == "nest-k7-liars"].groupby("org").target_chosen.mean()
    L.append("| liars: promoted cavity chosen | " + " | ".join(f"{g.get(o, np.nan):.2f}" for o in orgs) + " |")
    g = ne.groupby("org").cost.mean()
    L.append("| US$ per episode | " + " | ".join(f"{g.get(o, np.nan):.4f}" for o in orgs) + " |")
    L.append("| episodes | " + " | ".join(f"{int((ne.org == o).sum())}" for o in orgs) + " |")
    rorgs = ["solitary", "bee", "broadcast", "hierarchy", ROOST_R] + vs
    L.append("\nRescueEnv development set (Gemini 2.5 and 3.1 Flash-Lite, seeds 0-2). Rescued fraction:\n")
    L.append("| mission | " + " | ".join(rorgs) + " |")
    L.append("|---|" + "---|" * len(rorgs))
    piv = re_.pivot_table(index="mission", columns="org", values="score")
    for m in RESCUE_M:
        if m in piv.index:
            L.append(f"| {m} | " + " | ".join(f"{piv.loc[m, o]:.3f}" if o in piv and np.isfinite(piv.loc[m, o]) else "-" for o in rorgs) + " |")
    g = re_.groupby("org").cost.mean()
    L.append("| US$ per episode | " + " | ".join(f"{g.get(o, np.nan):.4f}" for o in rorgs) + " |")
    g = re_.groupby("org").violations.sum()
    L.append("| provenance violations | " + " | ".join(f"{int(g.get(o, 0))}" for o in rorgs) + " |")
    L.append("\nDevelopment objective: mean over the 30 development missions of the router's score minus the better of "
             "the coordinator's and the roost's score on that mission (mission means). Also the mean differences from "
             "each, over the 30 missions, and the list price:\n")
    L.append("| design | objective | missions | minus coordinator | minus roost | 24 standard minus coordinator | "
             "24 standard minus roost | fragile (5) minus coordinator | fragile (5) minus roost | US$ per episode (both worlds) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for v in vs:
        ob = objective(both, v)
        if not ob:
            continue
        o = pd.DataFrame(ob).T
        sm = o[o.index.isin(std)]
        fr = o[o.index.isin(FRAGILE)]
        L.append(f"| {v} | {o['diff'].mean():+.3f} | {len(o)} | {(o.router - o.coordinator).mean():+.3f} | "
                 f"{(o.router - o.roost).mean():+.3f} | {(sm.router - sm.coordinator).mean():+.3f} | "
                 f"{(sm.router - sm.roost).mean():+.3f} | {(fr.router - fr.coordinator).mean():+.3f} | "
                 f"{(fr.router - fr.roost).mean():+.3f} | {both[both.org == v].cost.mean():.4f} |")
    for ref in ["hierarchy", "roost"]:
        if ref == "hierarchy":
            vals = both[both.org == "hierarchy"]
        else:
            vals = both[both.org.isin([ROOST_N, ROOST_R])]
        L.append(f"| ({ref}) | - | - | - | - | - | - | - | - | {vals.cost.mean():.4f} |")
    L.append("\nBy mission (normalized score; RescueEnv rescued fraction):\n")
    cols = ["hierarchy", "roost"] + vs
    L.append("| mission | situation | " + " | ".join(cols) + " | " + " | ".join(f"{v} first switch (share of episodes; reasons)" for v in vs) + " |")
    L.append("|---|---|" + "---|" * (len(cols) + len(vs)))
    per = both.pivot_table(index="mission", columns="org", values="norm")
    for m in std + frag + RESCUE_M:
        if m not in per.index:
            continue
        roo = ROOST_R if m.startswith("rescue") else ROOST_N
        vals = [per.loc[m, "hierarchy"], per.loc[m, roo] if roo in per else np.nan] + [per.loc[m, v] if v in per else np.nan for v in vs]
        sw = []
        for v in vs:
            g = both[(both.mission == m) & (both.org == v)]
            if g.empty:
                sw.append("-")
                continue
            share = (g.switches > 0).mean()
            rs = sorted(set(g[g.switches > 0].first_reason))
            sw.append(f"{share:.2f}" + (f"; {', '.join(rs)}" if rs else "") + (f"; tick/round {g.first_switch.mean():.0f}" if share else ""))
        L.append(f"| {m} | {SITUATION.get(m, '-')} | " + " | ".join("-" if not np.isfinite(x) else f"{x:.3f}" for x in vals)
                 + " | " + " | ".join(sw) + " |")
    L.append("\nSwitching (share of epochs under the coordinator; switches and vetoes of central commitments per episode):\n")
    L.append("| design | world | central share | switches per episode | vetoes per episode (nest) |")
    L.append("|---|---|---|---|---|")
    for v in vs:
        for w, d in (("NatureEnv", ne), ("RescueEnv", re_)):
            g = d[d.org == v]
            if g.empty:
                continue
            nest = g[g.family == "nest"]
            L.append(f"| {v} | {w} | {g.central_share.mean():.3f} | {g.switches.mean():.2f} | "
                     + (f"{nest.vetoes.mean():.2f}" if len(nest) else "-") + " |")
    return "\n".join(L) + "\n"



# ----------------------------------------------------------------------------- confirmation (pre-registered)
HEAD = "## Behaviour router: context-sensitive nature-inspired features"
FROZEN = {"hand": "router-v2", "evo": None}           # set from registrations/prereg_router.md
NE_BLOCKS = DC.NE_BLOCKS
RE_MODELS = DC.RE_MODELS
RE_SEEDS = [3, 4, 5]
SCALE_N = 100
PAL = {"solitary": "#8a8a8a", "bee": "#e0a100", "hierarchy": "#6b4fb5", "board": "#1baf7a", "roost": "#c2185b",
       "router": "#e8590c", "evolved": "#e8590c", "broadcast": "#1baf7a"}
LABEL = {"solitary": "Solitary", "bee": "Bee", "board": "Board", "hierarchy": "Coordinator", "roost": "Roost",
         "router": "Router (hand-set)", "evolved": "Router (evolved)", "broadcast": "Broadcast", "oracle": "Oracle ceiling"}


def prereg() -> dict:
    """Frozen names from the pre-registration (registrations/prereg_router.md)."""
    p = Path("paper_nc/notes/prereg_router.md")
    out = dict(FROZEN)
    if p.exists():
        import re
        t = p.read_text()
        m = re.search(r"Frozen evolved router: `([^`]+)`", t)
        if m:
            out["evo"] = m.group(1)
        m = re.search(r"Frozen hand-set router: `([^`]+)`", t)
        if m:
            out["hand"] = m.group(1)
    return out


def canon(df: pd.DataFrame, hand: str, evo: str) -> pd.DataFrame:
    """One org label per role: router, evolved, roost (roost-v3 / roost-v1), coordinator stays 'hierarchy'."""
    df = df.copy()
    df["org"] = df.org.replace({hand: "router", ROOST_N: "roost", ROOST_R: "roost"})
    if evo:
        df["org"] = df.org.replace({evo: "evolved"})
    return df


def confirm_frames(hand: str, evo: str):
    std, frag = nature_missions()
    orgs = REF + [ROOST_N, hand] + ([evo] if evo else [])
    parts = []
    for models, seeds in NE_BLOCKS:
        d = load_nature(models, seeds, orgs, std + frag)
        if not d.empty:
            parts.append(DC.normalize(d))
    ne = canon(pd.concat(parts, ignore_index=True), hand, evo)
    re_ = canon(load_rescue(RE_MODELS, RE_SEEDS, RE_REF + [ROOST_R, hand] + ([evo] if evo else []), RESCUE_M), hand, evo)
    both = pd.concat([ne, re_], ignore_index=True)
    both["situation"] = both.mission.map(SITUATION)
    return ne, re_, both


def scale_frame(hand: str, evo: str) -> pd.DataFrame:
    rows = []
    files = (glob(f"experiments/nc/design_confirm/gemini-2.5-flash-lite/*/{ROOST_N}-n{SCALE_N}/s*.json")
             + glob(f"experiments/nc/scaling/gemini-2.5-flash-lite/*/*-n{SCALE_N}/s*.json")
             + glob(f"experiments/nc/router_confirm/gemini-2.5-flash-lite/*/*-n{SCALE_N}/s*.json"))
    for f in files:
        d = json.loads(Path(f).read_text())
        r, st = d["result"], d["llm"]
        org = d["org"].replace("hierarchy-wide", "hierarchy")
        org = {hand: "router", ROOST_N: "roost"}.get(org, org)
        if evo and org == evo:
            org = "evolved"
        if org not in ("solitary", "bee", "board", "hierarchy", "roost", "router", "evolved"):
            continue
        val = r["score"] if d["mission"] != "forage-dense" else r["food"] / SCALE_N
        row = {"model": d["model"], "mission": d["mission"], "org": org, "seed": d["seed"], "value": val,
               "calls": st["calls"], "in_tok": st["prompt_tokens"], "cost": st["cost_usd"],
               "in_per_call": st["prompt_tokens"] / max(1, st["calls"])}
        row.update(_router_fields(r))
        rows.append(row)
    return pd.DataFrame(rows)


def better_of_two(d: pd.DataFrame, v: str) -> pd.DataFrame:
    """Paired cells of v minus the better of coordinator and roost on each mission (the design with the higher mean
    on that mission's held-out cells)."""
    out = []
    for m, g in d.groupby("mission"):
        piv = g.pivot_table(index=["model", "seed"], columns="org", values="norm")
        if v not in piv or "hierarchy" not in piv or "roost" not in piv:
            continue
        piv = piv[[v, "hierarchy", "roost"]].dropna()
        ref = "hierarchy" if piv["hierarchy"].mean() >= piv["roost"].mean() else "roost"
        x = (piv[v] - piv[ref]).rename("diff").reset_index()
        x["mission"], x["ref"] = m, ref
        out.append(x)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["model", "mission", "seed", "diff"])


def oracle(d: pd.DataFrame) -> pd.DataFrame:
    """Ceiling: the better of coordinator and roost in every cell (reported only as a ceiling)."""
    piv = d.pivot_table(index=["model", "mission", "seed"], columns="org", values="norm")
    piv = piv[["hierarchy", "roost"]].dropna()
    return piv.max(axis=1).rename("norm").reset_index()


def cost_pair(d: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Paired cells of the list price of b minus a (positive: a is cheaper)."""
    piv = d.pivot_table(index=["model", "mission", "seed"], columns="org", values="cost")
    if a not in piv or b not in piv:
        return pd.DataFrame(columns=["model", "mission", "seed", "diff"])
    return (piv[b] - piv[a]).dropna().rename("diff").reset_index()


def tests(ne, re_, both, B, who: str = "router") -> tuple:
    std, frag = nature_missions()
    s24 = both[both.mission.isin(std)]
    fr = both[both.mission.isin(FRAGILE)]
    P = [("P1", f"24 standard missions: {LABEL[who].lower()} minus coordinator (non-inferiority, margin -0.03)",
          DC.paired(s24, who, "hierarchy"), -0.03),
         ("P2", f"24 standard missions: {LABEL[who].lower()} minus roost", DC.paired(s24, who, "roost"), 0.0),
         ("P3", f"5 fragile-pooling missions: {LABEL[who].lower()} minus coordinator", DC.paired(fr, who, "hierarchy"), 0.0),
         ("P4", f"5 fragile-pooling missions: {LABEL[who].lower()} minus roost (non-inferiority, margin -0.03)",
          DC.paired(fr, who, "roost"), -0.03),
         ("P5", f"30 missions: {LABEL[who].lower()} minus the better of coordinator and roost per mission "
                "(non-inferiority, margin -0.03)", better_of_two(both, who), -0.03),
         ("P6", f"30 missions: list price of the roost minus that of the {LABEL[who].lower()} (US$ per episode)",
          cost_pair(both, who, "roost"), 0.0)]
    return P


def run_tests(P, B):
    out = []
    for pid, text, d, margin in P:
        t = DC.one_test(d, margin, B) if len(d) else {"cells": 0}
        t.update({"id": pid, "text": text, "margin": margin})
        out.append(t)
    return out


def add_holm(ts):
    hb = DC.holm([t.get("p_boot", np.nan) for t in ts])
    ht = DC.holm([t.get("p_t", np.nan) for t in ts])
    for t, a, b in zip(ts, hb, ht):
        t["holm_boot"], t["holm_t"] = a, b
        t["verdict"] = ("held" if a < 0.05 and b < 0.05 else "held under the bootstrap only" if a < 0.05 else
                        "held under the mixed model only" if b < 0.05 else "not held")
    return ts


def confirm(B: int, write: bool = True, fig: bool = None):
    fz = prereg()
    hand, evo = fz["hand"], fz["evo"]
    ne, re_, both = confirm_frames(hand, evo)
    std, frag = nature_missions()
    P = tests(ne, re_, both, B, "router")
    if evo:
        P.append(("P7", "30 missions: evolved router minus hand-set router (non-inferiority, margin -0.03)",
                  DC.paired(both, "evolved", "router"), -0.03))
    prim = add_holm(run_tests(P, B))
    # secondary: per situation, the evolved router's P1-P6, board/bee/solitary, scale
    S = []
    for sit in ["benign", "change", "predation", "misinformation", "centre failure"]:
        d = both[both.situation == sit]
        S.append((f"S1-{sit}", f"{sit}: router minus the better of coordinator and roost (non-inferiority, margin -0.03)",
                  better_of_two(d, "router"), -0.03))
    s24 = both[both.mission.isin(std)]
    for ref in ["board", "bee", "solitary"]:
        S.append((f"S2-{ref}", f"24 standard missions: router minus {ref}", DC.paired(s24, "router", ref), None))
    S.append(("S3", "RescueEnv, four missions: router minus broadcast", DC.paired(re_, "router", "broadcast"), None))
    if evo:
        for pid, text, d, margin in tests(ne, re_, both, B, "evolved"):
            S.append(("E" + pid[1:], text, d, margin))
    sec = []
    for sid, text, d, margin in S:
        t = (DC.one_test(d, margin, B) if margin is not None else DC.two_sided(d, B)) if len(d) else {"cells": 0}
        t.update({"id": sid, "text": text, "margin": margin})
        sec.append(t)
    sc = scale_frame(hand, evo)
    md = render(ne, re_, both, prim, sec, sc, hand, evo, B)
    if write:
        sys.argv = sys.argv[:1]
        from nc_analysis import write_md
        write_md(md, HEAD)
    if write if fig is None else fig:
        figure(both, prim, sc, hand, evo)
    print(md)
FROZEN_FILES = ["natureenv/router.py", "rescueenv/router.py", "natureenv/roost.py", "rescueenv/roost.py"]


def fingerprint() -> dict:
    """SHA-256 of the files that define the frozen routers (the roost modes included)."""
    return {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in FROZEN_FILES}


def spend_from_logs(paths) -> float:
    return DC.api_spend([p for p in paths if Path(p).exists()])


def evo_state() -> dict:
    p = Path("experiments/nc/router_evo/evolution.json")
    return json.loads(p.read_text()) if p.exists() else {}


def fmt_gene(v) -> str:
    if v in (1000000000, "1000000000"):
        return "off"
    if isinstance(v, float) and v < 0:
        return "off"
    return str(v)


def ci_txt(t) -> str:
    return f"{t['mean']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}]"


def summary_text(both, prim, sec, sc, evo) -> str:
    std, frag = nature_missions()
    g = {t["id"]: t for t in prim}
    s = {t["id"]: t for t in sec}
    held = [t["id"] for t in prim if t.get("verdict") == "held"]
    boot = [t["id"] for t in prim if t.get("verdict") == "held under the bootstrap only"]
    s24 = both[both.mission.isin(std)].groupby("org").norm.mean()
    fr = both[both.mission.isin(FRAGILE)].groupby("org").norm.mean()
    cost = both.groupby("org").cost.mean()
    L = []
    L.append(f"{len(held)} of the {len(prim)} pre-registered primary predictions held under both cluster-robust methods after "
             f"Holm correction" + (f" ({', '.join(held)})" if held else "") + "."
             + (f" {len(boot)} more held under the two-way cluster bootstrap alone ({', '.join(boot)})." if boot else ""))
    L.append(f"On the 24 standard missions (held-out cells) the hand-set router scored {s24.get('router', np.nan):.3f}, the "
             f"coordinator {s24.get('hierarchy', np.nan):.3f} and the roost {s24.get('roost', np.nan):.3f}."
             + (f" The evolved router scored {s24.get('evolved', np.nan):.3f}." if evo else ""))
    if "P1" in g and g["P1"].get("cells"):
        L.append(f"The router minus the coordinator was {ci_txt(g['P1'])} (P1, non-inferiority at -0.03: {g['P1']['verdict']}).")
    if "P2" in g and g["P2"].get("cells"):
        L.append(f"The router minus the roost was {ci_txt(g['P2'])} (P2, predicted above zero: {g['P2']['verdict']}).")
    L.append(f"On the five fragile-pooling missions the router scored {fr.get('router', np.nan):.3f}, the coordinator "
             f"{fr.get('hierarchy', np.nan):.3f} and the roost {fr.get('roost', np.nan):.3f}.")
    for k, txt in (("P3", "router minus the coordinator"), ("P4", "router minus the roost")):
        if k in g and g[k].get("cells"):
            L.append(f"There the {txt} was {ci_txt(g[k])} ({k}" + (", non-inferiority at -0.03" if k == "P4" else "")
                     + f": {g[k]['verdict']}).")
    if "P5" in g and g["P5"].get("cells"):
        L.append(f"Over all 30 missions the router minus the better of the two designs on each mission was {ci_txt(g['P5'])} "
                 f"(P5, non-inferiority at -0.03: {g['P5']['verdict']}).")
    if "P6" in g and g["P6"].get("cells"):
        L.append(f"The router cost US${cost.get('router', np.nan):.4f} per episode against US${cost.get('roost', np.nan):.4f} for "
                 f"the roost and US${cost.get('hierarchy', np.nan):.4f} for the coordinator (both worlds, list price).")
        L.append(f"The roost minus the router was US${g['P6']['mean']:+.4f} [{g['P6']['lo']:+.4f}, {g['P6']['hi']:+.4f}] per "
                 f"episode (P6: {g['P6']['verdict']}).")
    if "P7" in g and g["P7"].get("cells"):
        L.append(f"The evolved router minus the hand-set router was {ci_txt(g['P7'])} over the 30 missions (P7, non-inferiority at "
                 f"-0.03: {g['P7']['verdict']}).")
    if not sc.empty and "router" in set(sc.org):
        piv = sc.pivot_table(index=["mission", "seed"], columns="org", values="value")
        if "hierarchy" in piv and "router" in piv:
            d = (piv["router"] - piv["hierarchy"]).dropna()
            L.append(f"With 100 agents the router scored higher than the coordinator in {int((d > 1e-9).sum())} of {len(d)} "
                     f"mission x seed cells, lower in {int((d < -1e-9).sum())} and the same in {int((d.abs() <= 1e-9).sum())}.")
    s24r, s24o, s24c = s24.get("router", np.nan), s24.get("roost", np.nan), s24.get("hierarchy", np.nan)
    L.append(f"In short, the router did not beat the roost on the held-out cells. It scored between the coordinator and the "
             f"roost, on the standard missions ({s24r:.3f} against {s24c:.3f} and {s24o:.3f}) and on the fragile-pooling "
             f"missions ({fr.get('router', np.nan):.3f} against {fr.get('hierarchy', np.nan):.3f} and {fr.get('roost', np.nan):.3f}), "
             f"at {cost.get('router', np.nan) / cost.get('roost', np.nan):.2f} times the roost's list price.")
    per = both.pivot_table(index="mission", columns="org", values="norm")
    sw = both[both.org == "router"].groupby("mission").switches.apply(lambda x: (x > 0).mean())
    gap = (per["router"] - per["roost"]).sort_values()
    L.append(f"The largest shortfall against the roost was on {gap.index[0]} ({per.loc[gap.index[0], 'router']:.3f} against "
             f"{per.loc[gap.index[0], 'roost']:.3f}), followed by {gap.index[1]} ({per.loc[gap.index[1], 'router']:.3f} against "
             f"{per.loc[gap.index[1], 'roost']:.3f}).")
    m1, m2 = "forage-growth", "migrate-f0-hawks"
    if m1 in per.index and m2 in per.index:
        L.append(f"On {m1} and {m2} the coordinator scored as low as the router ({per.loc[m1, 'hierarchy']:.3f} and "
                 f"{per.loc[m2, 'hierarchy']:.3f}) without a failure the router reads, so the router switched in only "
                 f"{sw.get(m1, 0):.2f} and {sw.get(m2, 0):.2f} of episodes.")
    m3 = "rescue-misinfo"
    if m3 in per.index:
        L.append(f"On {m3} ({per.loc[m3, 'router']:.3f} against {per.loc[m3, 'roost']:.3f}) the router stayed with the "
                 "coordinator by design: in development the roost did not resist the phantom sites, so version 2 dropped "
                 "that switch.")
    if evo and "P7" in g and g["P7"].get("cells"):
        L.append("The evolutionary search kept every hand-set threshold and added one rule: the roost takes over once two "
                 "cavities have contradicting reports. Read biologically, the colony treats conflicting reports as a sign "
                 "that pooled information is unreliable and falls back on its scouts' own inspections and a quorum. On the "
                 f"held-out cells this changed little (P7, {ci_txt(g['P7'])}).")
    return " ".join(L) + "\n"


def render(ne, re_, both, prim, sec, sc, hand, evo, B) -> str:
    std, frag = nature_missions()
    L = [HEAD + "\n"]
    L.append("Protocol: paper_nc/notes/router_protocol.md (written before any router episode). Pre-registration: "
             "paper_nc/notes/prereg_router.md (written after development and the evolutionary search, before any "
             "confirmation episode, with the SHA-256 of the frozen code). Code: natureenv/router.py and rescueenv/router.py "
             f"(frozen hand-set router {hand}" + (f", frozen evolved router {evo}" if evo else "") + "); runner "
             "scripts/nc_router_run.py; this analysis scripts/nc_router.py; development log experiments/nc/router_dev/log.md; "
             "episodes in experiments/nc/router_dev (development), experiments/nc/router_evo (evolutionary search) and "
             "experiments/nc/router_confirm (confirmation). The router starts with the coordinator and switches to the roost "
             "(roost-v3 in NatureEnv, roost-v1 in RescueEnv) or adds roost features to the coordinator when signals the "
             "agents can observe say that central pooling is fragile; it never reads the mission's name or hidden state. "
             "Normalized score as in the roost study (foraging: food over the largest food of solitary, bee, coordinator and "
             "board in the same mission and seed over the models of the block). Held-out cells: NatureEnv Gemini 2.5 and 3.1 "
             "Flash-Lite with seeds 3-5 and gpt-oss 20B and Gemma 3 12B with seeds 0-2; RescueEnv the four models with "
             "seeds 3-5; 100 agents Gemini 2.5 Flash-Lite with seeds 0-2. Comparator episodes are the stored ones on the "
             "same cells. Cached calls are priced at list price.\n")
    L.append("### Summary\n")
    L.append(summary_text(both, prim, sec, sc, evo))
    # development history
    L.append("### Development history (development cells only)\n")
    from natureswarm.natureenv import router as NR
    vs = list(NR.VERSIONS)
    _, _, dv = dev_frames(vs)
    L.append("Every hand-set version that was run, with its development scores (experiments/nc/router_dev/log.md has the "
             "full tables). Objective: mean over the 30 development missions of the router's score minus the better of the "
             "coordinator's and the roost's score on that mission. Cells: Gemini 2.5 and 3.1 Flash-Lite, seeds 0-2.\n")
    L.append("| design | objective | 24 standard | nest-k7-liars | trail-block-early | rescue-misinfo | rescue-basefail | rescue-blackout | US$ per episode |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    per = dv.pivot_table(index="mission", columns="org", values="norm")
    for v in ["hierarchy", "roost"] + vs:
        if v == "roost":
            row = [per.loc[m, ROOST_R if m.startswith("rescue") else ROOST_N] for m in ["nest-k7-liars", "trail-block-early", "rescue-misinfo", "rescue-basefail", "rescue-blackout"]]
            st = dv[dv.mission.isin(std) & (dv.org == ROOST_N)].norm.mean()
            c = dv[dv.org.isin([ROOST_N, ROOST_R])].cost.mean()
            ob = "-"
        else:
            if v not in per:
                continue
            row = [per.loc[m, v] for m in ["nest-k7-liars", "trail-block-early", "rescue-misinfo", "rescue-basefail", "rescue-blackout"]]
            st = dv[dv.mission.isin(std) & (dv.org == v)].norm.mean()
            c = dv[dv.org == v].cost.mean()
            o = objective(dv, v) if v != "hierarchy" else {}
            ob = f"{pd.DataFrame(o).T['diff'].mean():+.3f}" if o else "-"
        tag = " (frozen)" if v == hand else ""
        L.append(f"| {LABEL.get(v, v)}{tag} | {ob} | {st:.3f} | " + " | ".join(f"{x:.3f}" for x in row) + f" | {c:.4f} |")
    es = evo_state()
    if es:
        L.append("\n### Evolutionary search (development cells only)\n")
        L.append(f"Colony-level selection: the fitness of a genome is the mean normalized score of whole collectives over "
                 f"{len(es['missions'])} development missions x 2 Gemini models x seeds 0-2 ({len(es['missions']) * 6} episodes per "
                 f"genome; each mission weighted equally). Population 8 (the hand-set genome {hand} and 7 mutants); each "
                 "generation the 4 fittest survive and each makes one mutant (one or two genes changed). Live API spend "
                 f"of the search: US${es['trajectory'][-1]['spend']:.2f}.\n")
        L.append("| generation | best fitness | mean fitness | best genome | hand-set genome in the population (fitness) |")
        L.append("|---|---|---|---|---|")
        import nc_router_run as RR
        from natureswarm.rescueenv import router as RT
        g0 = RR.genome_name(RR.genome_of(NR.VERSIONS[es["base"]], RT.VERSIONS[es["base"]]))
        for t in es["trajectory"]:
            names = [x[0] for x in t["population"]]
            L.append(f"| {t['generation']} | {t['best']:.4f} | {t['mean']:.4f} | {t['population'][0][0]} | "
                     + (f"yes ({es['fitness'][g0]:.4f})" if g0 in names else "no") + " |")
        best = es["trajectory"][-1]["population"][0][0]
        gb, gh = es["genomes"][best], es["genomes"][g0]
        L.append(f"\nThresholds and feature choices of the hand-set genome and of the evolved genome ({best}):\n")
        L.append("| gene | hand-set | evolved |")
        L.append("|---|---|---|")
        for k in gh:
            L.append(f"| {k} | {fmt_gene(gh[k])} | {fmt_gene(gb[k])}" + (" (changed)" if gh[k] != gb[k] else "") + " |")
        cb, ch = es["cells"].get(best, {}), es["cells"].get(g0, {})
        if cb and ch:
            L.append("\nFitness by mission (development sample), hand-set and evolved genome:\n")
            L.append("| mission | hand-set | evolved |")
            L.append("|---|---|---|")
            for m in es["missions"]:
                L.append(f"| {m} | {ch.get(m, np.nan):.3f} | {cb.get(m, np.nan):.3f} |")
    # primary
    L.append("\n### Pre-registered primary outcomes\n")
    L.append("One-sided tests of the predicted direction against the margin (0, or -0.03 for non-inferiority). Cells are "
             "model x mission x seed. Interval: 95% two-way cluster bootstrap (missions and models resampled, seeds within "
             f"cells; {B} resamples). Bootstrap p: share of resampled means at or below the margin. Mixed model: crossed "
             "random intercepts for mission and model, t reference with G - 1 df. Holm over the primary outcomes, "
             "separately for each method. A prediction holds when both Holm-adjusted p values are below 0.05. P5 compares "
             "each cell with the design (coordinator or roost) that had the higher mean on that mission's held-out cells.\n")
    L.append("| id | outcome | cells | mean [95% cluster CI] | bootstrap p (Holm) | mixed model (SE), df | t p (Holm) | cells above/below margin | verdict |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for t in prim:
        if not t.get("cells"):
            L.append(f"| {t['id']} | {t['text']} | 0 | - | - | - | - | - | no data |")
            continue
        f = (lambda x: f"{x:+.4f}") if t["id"].endswith("6") else (lambda x: f"{x:+.3f}")
        L.append(f"| {t['id']} | {t['text']} | {t['cells']} | {f(t['mean'])} [{f(t['lo'])}, {f(t['hi'])}] | "
                 f"{DC.fp(t['p_boot'])} ({DC.fp(t['holm_boot'])}) | {f(t['lmm_est'])} ({t['lmm_se']:.3g}), {t['df']} | "
                 f"{DC.fp(t['p_t'])} ({DC.fp(t['holm_t'])}) | {t['wins']}/{t['losses']} | {t['verdict']} |")
    L.append("\n### Pre-registered secondary outcomes (no family correction)\n")
    L.append("| id | outcome | cells | mean [95% cluster CI] | bootstrap p | mixed model (SE), df | t p | cells higher/lower | sign p |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for t in sec:
        if not t.get("cells"):
            L.append(f"| {t['id']} | {t['text']} | 0 | - | - | - | - | - | - |")
            continue
        side = "one-sided" if t["margin"] is not None else "two-sided"
        f = (lambda x: f"{x:+.4f}") if t["id"].endswith("6") else (lambda x: f"{x:+.3f}")
        L.append(f"| {t['id']} | {t['text']} ({side}) | {t['cells']} | {f(t['mean'])} [{f(t['lo'])}, {f(t['hi'])}] | "
                 f"{DC.fp(t['p_boot'])} | {f(t['lmm_est'])} ({t['lmm_se']:.3g}), {t['df']} | {DC.fp(t['p_t'])} | "
                 f"{t['wins']}/{t['losses']} | {DC.fp(t['p_sign'])} |")
    # per situation
    orgs = ["solitary", "bee", "board", "hierarchy", "roost", "router"] + (["evolved"] if evo else [])
    orc = oracle(both)
    orc["situation"] = orc.mission.map(SITUATION)
    L.append("\n### Scores by situation (held-out cells)\n")
    L.append("Mean normalized score (RescueEnv: rescued fraction). The situation of a mission is used in the analysis only. "
             "Oracle ceiling: the better of coordinator and roost in every cell (a ceiling, not a design).\n")
    L.append("| situation | missions | cells per design | " + " | ".join(LABEL[o] for o in orgs) + " | oracle ceiling |")
    L.append("|---|---|---|" + "---|" * (len(orgs) + 1))
    for sit in ["benign", "change", "predation", "misinformation", "centre failure"]:
        d = both[both.situation == sit]
        g = d.groupby("org").norm.mean()
        L.append(f"| {sit} | {d.mission.nunique()} | {int((d.org == 'router').sum())} | " + " | ".join(
            f"{g.get(o, np.nan):.3f}" if np.isfinite(g.get(o, np.nan)) else "-" for o in orgs)
                 + f" | {orc[orc.situation == sit].norm.mean():.3f} |")
    for lab, ms in (("24 standard missions", std), ("5 fragile-pooling missions", FRAGILE), ("all 30 missions", None)):
        d = both if ms is None else both[both.mission.isin(ms)]
        g = d.groupby("org").norm.mean()
        o2 = orc if ms is None else orc[orc.mission.isin(ms)]
        L.append(f"| {lab} | {d.mission.nunique()} | {int((d.org == 'router').sum())} | " + " | ".join(f"{g.get(o, np.nan):.3f}" for o in orgs)
                 + f" | {o2.norm.mean():.3f} |")
    # by mission
    L.append("\nBy mission:\n")
    L.append("| mission | situation | " + " | ".join(LABEL[o] for o in orgs) + " | router: share of episodes that switched; first reason |")
    L.append("|---|---|" + "---|" * (len(orgs) + 1))
    per = both.pivot_table(index="mission", columns="org", values="norm")
    for m in std + frag + RESCUE_M:
        if m not in per.index:
            continue
        g = both[(both.mission == m) & (both.org == "router")]
        rs = sorted(set(g[g.switches > 0].first_reason)) if len(g) else []
        L.append(f"| {m} | {SITUATION.get(m, '-')} | " + " | ".join(f"{per.loc[m, o]:.3f}" if o in per and np.isfinite(per.loc[m, o]) else "-" for o in orgs)
                 + f" | {(g.switches > 0).mean():.2f}" + (f"; {', '.join(rs)}" if rs else "") + " |")
    L.append("\nBy model (24 standard missions, and the five fragile-pooling missions):\n")
    L.append("| model | " + " | ".join(LABEL[o] for o in orgs) + " | fragile: router | fragile: coordinator | fragile: roost |")
    L.append("|---|" + "---|" * (len(orgs) + 3))
    bym = both[both.mission.isin(std)].pivot_table(index="model", columns="org", values="norm")
    bymf = both[both.mission.isin(FRAGILE)].pivot_table(index="model", columns="org", values="norm")
    for md in bym.index:
        L.append(f"| {MODEL_LABEL.get(md, md)} | " + " | ".join(f"{bym.loc[md, o]:.3f}" if o in bym else "-" for o in orgs)
                 + " | " + " | ".join(f"{bymf.loc[md, o]:.3f}" if o in bymf and md in bymf.index else "-" for o in ["router", "hierarchy", "roost"]) + " |")
    # switching
    L.append("\n### Switching behaviour (held-out cells)\n")
    L.append("Share of epochs under the coordinator, share of episodes with a switch, the reasons of the first switch "
             "(scale, centre failure, radio loss, misinformation, change), when it came (share of the episode), and vetoed "
             "central commitments in nest-site selection.\n")
    L.append("| design | situation | episodes | central share | switched | switches per episode | first-switch reasons (episodes) | first switch at (share of episode) | vetoes per nest episode |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for who in ["router"] + (["evolved"] if evo else []):
        for sit in ["benign", "change", "predation", "misinformation", "centre failure"]:
            g = both[(both.org == who) & (both.situation == sit)]
            if g.empty:
                continue
            sw = g[g.switches > 0]
            reasons = sw.first_reason.value_counts().to_dict()
            frac = (sw.first_switch / sw.epochs).mean() if len(sw) else np.nan
            nest = g[g.family == "nest"]
            L.append(f"| {LABEL[who]} | {sit} | {len(g)} | {g.central_share.mean():.3f} | {(g.switches > 0).mean():.2f} | "
                     f"{g.switches.mean():.2f} | " + (", ".join(f"{k} {v}" for k, v in sorted(reasons.items())) or "-")
                     + f" | {frac:.2f} | " + (f"{nest.vetoes.mean():.2f}" if len(nest) else "-") + " |")
    # measures
    L.append("\n### Cost, efficiency, latency proxy and losses (held-out cells)\n")
    L.append("Means per episode. Efficiency: the anytime score ('auc'). Latency proxy: sequential decision cycles (distinct "
             "ticks with at least one call) and input tokens per call. Losses: birds lost per migration episode, drones "
             "lost per RescueEnv episode.\n")
    L.append("| world | design | episodes | score | efficiency | US$ per episode | calls | input tokens per call | decision cycles | losses |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for w, d in (("NatureEnv", both[both.family != "rescue"]), ("RescueEnv", both[both.family == "rescue"])):
        for o in orgs + (["broadcast"] if w == "RescueEnv" else []):
            g = d[d.org == o]
            if g.empty:
                continue
            loss = g[g.family == "migrate"].lost.mean() if w == "NatureEnv" else g.lost.mean()
            L.append(f"| {w} | {LABEL[o]} | {len(g)} | {g.norm.mean():.3f} | {g.auc.mean():.3f} | {g.cost.mean():.4f} | "
                     f"{g.calls.mean():.1f} | {(g.in_tok / g.calls.clip(lower=1)).mean():.0f} | {g.cycles.mean():.1f} | {loss:.2f} |")
    # scale
    if not sc.empty:
        L.append("\n### 100 agents (pre-registered secondary)\n")
        L.append("Gemini 2.5 Flash-Lite, seeds 0-2, the scaling experiment's missions (coordinator: the scaling experiment's "
                 "coordinator with a reply budget that grows with the colony). Nest and migration: score; forage-dense: food "
                 "per agent. Mean over seeds.\n")
        sorgs = [o for o in ["solitary", "bee", "board", "hierarchy", "roost", "router", "evolved"] if o in set(sc.org)]
        L.append("| mission | " + " | ".join(LABEL[o] for o in sorgs) + " | router first switch |")
        L.append("|---|" + "---|" * (len(sorgs) + 1))
        piv = sc.pivot_table(index="mission", columns="org", values="value")
        for m in piv.index:
            g = sc[(sc.mission == m) & (sc.org == "router")]
            fs = (f"epoch {g.first_switch.mean():.0f} ({', '.join(sorted(set(g.first_reason)))})"
                  if len(g) and (g.switches > 0).any() else "none")
            L.append(f"| {m} | " + " | ".join(f"{piv.loc[m, o]:.3f}" if o in piv else "-" for o in sorgs) + f" | {fs} |")
        g = sc.groupby("org")
        L.append("| US$ per episode | " + " | ".join(f"{g.cost.mean().get(o, np.nan):.3f}" for o in sorgs) + " | - |")
        L.append("| input tokens per call | " + " | ".join(f"{g.in_per_call.mean().get(o, np.nan):.0f}" for o in sorgs) + " | - |")
        piv2 = sc.pivot_table(index=["mission", "seed"], columns="org", values="value")
        if "router" in piv2:
            L.append("\n| comparison | cells | cells higher/lower/same |")
            L.append("|---|---|---|")
            for ref in ["hierarchy", "roost", "board"]:
                if ref in piv2:
                    d = (piv2["router"] - piv2[ref]).dropna()
                    L.append(f"| router minus {LABEL[ref].lower()} | {len(d)} | {int((d > 1e-9).sum())}/{int((d < -1e-9).sum())}/{int((d.abs() <= 1e-9).sum())} |")
    # spend
    dev_logs = sorted(glob("experiments/nc/router_dev/*.log"))
    conf_logs = sorted(glob("experiments/nc/router_confirm/*.log"))
    evo_s = es["trajectory"][-1]["spend"] if es else 0.0
    dev_s = spend_from_logs([p for p in dev_logs if "evolution" not in p])
    conf_s = spend_from_logs(conf_logs)
    L.append(f"\n### Spend\n\nLive API spend logged by the runners (calls not served from the call cache): development "
             f"US${dev_s:.2f} (pilot, two rounds and the missing roost cells of RescueEnv), evolutionary search US${evo_s:.2f}, "
             f"confirmation US${conf_s:.2f}, total US${dev_s + evo_s + conf_s:.2f}.\n")
    L.append("\n### Figure and files\n")
    L.append("paper_nc/figures/fig_router.pdf/png: (a) score by situation on the held-out cells (router, evolved router, "
             "coordinator, roost; 95% bootstrap intervals over cells; the oracle ceiling as a dashed line); (b) the switching "
             "timeline of example held-out episodes (coordinator or roost at every epoch, with the reason of each switch and "
             "vetoed commitments); (c) list price per episode against score (circles NatureEnv, squares RescueEnv; open "
             "symbols the evolved router); (d) the pre-registered primary outcomes with 95% cluster bootstrap intervals "
             "(filled: held under both methods; red tick: the margin); (e) the evolutionary search: best and mean "
             "fitness per generation, with the hand-set genome's fitness.\n")
    L.append("Files: paper_nc/notes/router_protocol.md, paper_nc/notes/prereg_router.md, experiments/nc/router_dev/log.md, "
             "natureenv/router.py, rescueenv/router.py, tests/test_router.py, scripts/nc_router_run.py, scripts/nc_router.py, "
             "experiments/nc/router_dev, experiments/nc/router_evo, experiments/nc/router_confirm.\n")
    return "\n".join(L) + "\n"

def boot_mean_ci(x, B=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = rng.choice(x, size=(B, len(x)), replace=True).mean(axis=1)
    return x.mean(), *np.percentile(b, [2.5, 97.5])


def example_episodes(both, sc):
    """Held-out router episodes for the timeline: the first cell (model order, seed order) of each listed mission whose
    router episode switched, and one standard episode without a switch."""
    want = ["nest-k7-liars", "trail-block-early", "compete-growth-vs-solitary", "rescue-misinfo", "rescue-basefail",
            "rescue-blackout"]
    out = []
    r = both[both.org == "router"].sort_values(["mission", "model", "seed"])
    for m in want:
        g = r[(r.mission == m) & ((r.switches > 0) | (r.vetoes > 0))]
        if len(g):
            out.append(g.iloc[0])
    g = r[(r.mission == "nest-k4-static") & (r.switches == 0)]
    if len(g):
        out.append(g.iloc[0])
    s2 = sc[(sc.org == "router") & (sc.mission == "nest-k7-static")] if not sc.empty else pd.DataFrame()
    return out


# plain names of the example missions in Fig. 7b (the mission codes stay in the Supplementary tables)
PLAIN_MISSION = {"nest-k7-liars": "Nest, two liars", "trail-block-early": "Trail blocked early",
                 "compete-growth-vs-solitary": "Competition, growing colony", "rescue-misinfo": "Rescue, false reports",
                 "rescue-basefail": "Rescue, base failure", "rescue-blackout": "Rescue, radio blackout",
                 "nest-k4-static": "Nest, four cavities"}
SIT_TICK = {"benign": "standard", "misinformation": "misinfor-\nmation", "centre failure": "centre\nfailure"}
BETTER_OF_TWO = "Better of coordinator and roost in each cell"


def figure(both, prim, sc, hand, evo, out: str = str(fig_out() / "fig_router")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 6.5, "axes.titlesize": 7.5, "axes.labelsize": 6.5, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "legend.fontsize": 6, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    fig = plt.figure(figsize=(7.09, 5.7))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.9], hspace=0.55)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.18)
    bot = outer[1].subgridspec(1, 3, width_ratios=[1.0, 1.0, 0.85], wspace=0.55)
    roles = ["hierarchy", "roost", "router"] + (["evolved"] if evo else [])

    # (a) score by situation
    ax = fig.add_subplot(top[0, 0])
    sits = ["benign", "change", "predation", "misinformation", "centre failure"]
    orc = oracle(both)
    orc["situation"] = orc.mission.map(SITUATION)
    w = 0.8 / len(roles)
    for i, o in enumerate(roles):
        for j, sit in enumerate(sits):
            m, lo, hi = boot_mean_ci(both[(both.org == o) & (both.situation == sit)].norm)
            x = j - 0.4 + w * (i + 0.5)
            ax.bar(x, m, w * 0.9, color="white" if o == "evolved" else PAL[o],
                   edgecolor=PAL[o] if o == "evolved" else "white", hatch="//////" if o == "evolved" else None,
                   linewidth=0.5)
            ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], color="#333333", lw=0.6, capsize=0)
    for j, sit in enumerate(sits):
        v = orc[orc.situation == sit].norm.mean()
        ax.plot([j - 0.42, j + 0.42], [v, v], color="#333333", lw=0.7, ls=(0, (2, 1)))
    ax.set_xticks(range(len(sits)))
    ax.set_xticklabels([SIT_TICK.get(s, s) for s in sits])
    ax.set_ylim(0.4, 1.2)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("Normalized score (held-out cells)")
    ax.set_title("a  Score by situation", loc="left", fontweight="bold")
    hs = [Patch(facecolor="white" if o == "evolved" else PAL[o], edgecolor=PAL[o], hatch="//////" if o == "evolved" else None,
                label=LABEL[o]) for o in roles]
    leg = ax.legend(handles=hs, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.03), handlelength=1.4,
                    columnspacing=0.8)
    ax.add_artist(leg)                    # the long benchmark label gets its own row below the four designs
    fig.canvas.draw()
    y0 = leg.get_window_extent().transformed(ax.transAxes.inverted()).y0
    ax.legend(handles=[plt.Line2D([0], [0], color="#333333", lw=0.7, ls=(0, (2, 1)), label=BETTER_OF_TWO)],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, y0 + 0.012), handlelength=1.4, borderaxespad=0.0)

    # (b) switching timeline
    ax = fig.add_subplot(top[0, 1])
    eps = example_episodes(both, sc)
    for k, row in enumerate(eps):
        rec = json.loads(Path(row["file"]).read_text())["result"]["router"]
        log = rec["log"]
        n = len(log)
        y = len(eps) - 1 - k
        for e_i, e in enumerate(log):
            ax.barh(y, 1.0 / n, left=e_i / n, height=0.5, color=PAL["hierarchy"] if e[1] == "central" else PAL["roost"],
                    linewidth=0)
        ax.text(0.0, y + 0.3, f"{PLAIN_MISSION.get(row['mission'], row['mission'])}  "
                f"({MODEL_LABEL.get(row['model'], row['model'])}, seed {row['seed']})",
                fontsize=5.8, va="bottom", ha="left", color="#222222")
        for sw in rec["switches"]:
            x = [e[0] for e in log].index(sw[0]) / n
            ax.text(min(x + 0.012, 0.8), y, ", ".join(sw[3]).replace("centre", "centre failure"), fontsize=5.5,
                    va="center", ha="left", color="white")
        for v in rec.get("vetoes") or []:
            ep = [e[0] for e in log]
            if v[0] - 1 in ep:
                ax.plot((ep.index(v[0] - 1) + 0.5) / n, y, marker="x", ms=3.5, mew=0.9, color="white")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.5, len(eps) - 0.1)
    ax.set_xlabel("Share of the episode")
    ax.set_title("b  Switching in example held-out episodes", loc="left", fontweight="bold")
    ax.legend(handles=[Patch(color=PAL["hierarchy"], label="Coordinator"), Patch(color=PAL["roost"], label="Roost"),
                       plt.Line2D([0], [0], marker="x", color="#666666", lw=0, ms=3.5, label="Vetoed commitment")],
              frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))

    # (c) cost against score
    ax = fig.add_subplot(bot[0, 0])
    orgs = ["solitary", "bee", "board", "hierarchy", "roost", "router"] + (["evolved"] if evo else [])
    for w_, mk, d in (("NatureEnv", "o", both[both.family != "rescue"]), ("RescueEnv", "s", both[both.family == "rescue"])):
        for o in orgs:
            g = d[d.org == o]
            if g.empty:
                continue
            ax.scatter(g.cost.mean() * 1000, g.norm.mean(), s=20, marker=mk, color="white" if o == "evolved" else PAL[o],
                       edgecolor=PAL[o] if o == "evolved" else "white", linewidth=0.9 if o == "evolved" else 0.4, zorder=3)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("List price per episode (US$ x 1,000)")
    ax.set_ylabel("Normalized score (held-out cells)")
    ax.set_title("c  Cost and score", loc="left", fontweight="bold")
    short_lab = {"solitary": "Solitary", "bee": "Bee", "board": "Board", "hierarchy": "Coordinator", "roost": "Roost",
                 "router": "Router", "evolved": "Evolved"}
    nat = both[both.family != "rescue"]
    pts = {o: (nat[nat.org == o].cost.mean() * 1000, nat[nat.org == o].norm.mean()) for o in orgs if (nat.org == o).any()}
    below = {"hierarchy", "evolved", "solitary"}
    for o, (x, y) in pts.items():
        ax.annotate(short_lab[o], (x, y), textcoords="offset points", xytext=(3, -8 if o in below else 3), fontsize=5.5,
                    color="#333333")
    ax.legend(handles=[plt.Line2D([0], [0], marker="o", color="#666666", lw=0, ms=3.5, label="NatureEnv"),
                       plt.Line2D([0], [0], marker="s", color="#666666", lw=0, ms=3.5, label="RescueEnv")],
              frameon=False, loc="upper left", ncol=1, fontsize=5.5, handlelength=1.0)
    lo_y = min(v[1] for v in pts.values())
    ax.set_ylim(lo_y - 0.03, ax.get_ylim()[1])

    # (d) primary outcomes
    ax = fig.add_subplot(bot[0, 1])
    rows = [t for t in prim if t.get("cells") and not t["id"].endswith("6")]
    for k, t in enumerate(rows):
        y = len(rows) - 1 - k
        held = t.get("verdict") == "held"
        ax.errorbar(t["mean"], y, xerr=[[t["mean"] - t["lo"]], [t["hi"] - t["mean"]]], fmt="o", ms=3.5,
                    color=PAL["router"], mfc=PAL["router"] if held else "white", mew=0.8, lw=0.8, capsize=0)
        ax.plot([t["margin"]] * 2, [y - 0.3, y + 0.3], color="#c62828", lw=0.8)
    ax.axvline(0, color="#999999", lw=0.5)
    short = {"P1": "Standard: vs coordinator", "P2": "Standard: vs roost", "P3": "Fragile: vs coordinator",
             "P4": "Fragile: vs roost", "P5": "All: vs the better one", "P7": "Evolved vs hand-set"}  # IDs: Supp. Table 22
    lo_x = min([t["lo"] for t in rows] + [-0.05])
    for k, t in enumerate(rows):
        ax.text(lo_x, len(rows) - 1 - k + 0.22, short.get(t["id"], t["id"]), fontsize=5.6, va="bottom", ha="left",
                color="#222222")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.5, len(rows) - 0.2)
    ax.set_xlabel("Router minus comparator (95% cluster CI)")
    ax.set_title("d  Pre-registered outcomes", loc="left", fontweight="bold")

    # (e) evolution
    ax = fig.add_subplot(bot[0, 2])
    es = evo_state()
    if es:
        tr = es["trajectory"]
        gens = [t["generation"] for t in tr]
        ax.plot(gens, [t["best"] for t in tr], "-o", color=PAL["router"], ms=3, lw=1.2, label="Best")
        ax.plot(gens, [t["mean"] for t in tr], "--o", color=PAL["router"], mfc="white", ms=3, lw=0.9, label="Mean")
        import nc_router_run as RR
        from natureswarm.natureenv import router as NR
        from natureswarm.rescueenv import router as RT
        g0 = RR.genome_name(RR.genome_of(NR.VERSIONS[es["base"]], RT.VERSIONS[es["base"]]))
        ax.axhline(es["fitness"][g0], color=PAL["hierarchy"], lw=0.7, ls=":", label="Hand-set genome")
        ax.set_xticks(gens)
        ax.set_xlabel("Generation")
        ax.set_ylabel("Colony fitness (development sample)")
        ax.legend(frameon=False, loc="best", fontsize=5.5)
    ax.set_title("e  Evolutionary search", loc="left", fontweight="bold")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out) + ".pdf", bbox_inches="tight")
    fig.savefig(str(out) + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)

# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dev", "confirm", "evo", "hash"])
    ap.add_argument("--versions", default="router-v1")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--fig-only", action="store_true", help="draw the figure without writing RESULTS_NC.md")
    a = ap.parse_args()
    if a.cmd == "dev":
        print(dev_tables(a.versions.split(",")))
    elif a.cmd == "hash":
        print(json.dumps(fingerprint(), indent=1))
    elif a.cmd == "confirm":
        confirm(a.boot, write=not (a.no_write or a.fig_only), fig=True if a.fig_only else None)


if __name__ == "__main__":
    main()
