#!/usr/bin/env python3
"""Analysis of round 14, experiment X-1 (registration registrations/prereg_r14_x1.md; runner scripts/r14_x1_run.py).

Reads experiments/r14/x1/episodes (one file per episode) and writes experiments/r14/x1/results.json and summary.md with
every registered test. Nothing here calls a model.

Outcome: fraction of victims rescued by time step 60. A series is one world family (shared, coupled), world kind
(simple, complex), seed and model; designs are compared within a series (paired). A world instance is one family, kind
and seed; both models share it. Only seeds whose registered episodes of the test's designs are all stored enter a test.

Primary family (14 one-sided tests, Holm within each method):
  H1-F       F in shared, coupled; reliable links: NatureSwarm minus the coordinator with the planner tool is above
             -0.03 (non-inferiority, margin 3 percentage points)
  H2-F-X-K   F in shared, coupled; X in silent base, radio loss; K in the coordinator with the planner tool, the
             two-level coordinator, the coordinator with own-district options at every time step: NatureSwarm minus K
             under X is above 0
Method (a): cluster bootstrap over world instances (seeds resampled with replacement within each world kind, models
fixed; 10,000 resamples; scripts/nc_span.py boot), percentile interval, one-sided p = share of resampled means at or
below the threshold (at least 1/10,000). Method (b): the earlier studies' mixed model (random intercept for the world
instance, fixed model effects, sum-coded world kind; estimate = mean of the model effects) in the closed form it
takes for this balanced design (t_instances below; checked against scripts/nc_span.py test() on synthetic data), t
reference with instances minus world kinds degrees of freedom. Supported: both Holm-adjusted p
below 0.05 and the estimate beyond the threshold. Sensitivity (reported, not used for decisions): the exact sign-flip
permutation test on the instance means.

  python3 scripts/r14_x1.py [--boot 10000] [--root DIR] [--no-write]
  python3 scripts/r14_x1.py --selftest        # planted effects in a temporary directory (no stored episode is read)
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import itertools
import json
import math
import shutil
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_span as SP  # noqa: E402  (boot, stat_mean, holm: the earlier studies' statistics)
import r14_x1_run as R  # noqa: E402

MARGIN = 0.03
MIN_SEEDS = 4               # complete seed blocks needed for the tests; with fewer everything is descriptive
NSW, THR, TOOL, H2, LOC, RAW, PLAN = R.NSW, R.THR, R.TOOL, R.H2, R.LOC, R.RAW, R.PLAN
SHORT = {NSW: "NatureSwarm", THR: "threshold drones", TOOL: "planner-tool coordinator", H2: "two-level coordinator",
         LOC: "own-district, every-step coordinator", RAW: "coordinator", PLAN: "greedy planner (no model)"}
CNAME = {"reliable": "reliable links", "silent": "silent base", "radio": "radio loss"}
FNAME = {"shared": "shared area", "coupled": "coupled world"}
MNAME = {R.G25: "Gemini 2.5 Flash-Lite", R.G31: "Gemini 3.1 Flash-Lite"}


# ----------------------------------------------------------------------------- data
COLUMNS = ["family", "kind", "cond", "design", "model", "seed", "score", "auc", "victims", "lost", "link", "idle",
           "calls", "coord_calls", "orders", "unread", "parse_failures", "prompt_tokens", "output_tokens", "truncated",
           "list_usd", "api_usd", "cached", "away", "hotspot_rescued", "wall_s"]
EMPTY = ["family", "kind", "seed", "model", "value", "world"]


def load(root: Path = None) -> pd.DataFrame:
    rows = []
    for j in R.jobs():
        p = R.ep_path(j, root)
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        res, cn = r["result"], r["result"]["counts"]
        sp = res.get("span") or {}
        C = r.get("calls") or []
        coord = [x for x in C if x[2] < 0]
        cp = res.get("coupled") or {}
        hot = None
        if cp.get("districts"):
            hs = set(cp.get("hotspots", []))
            hv = sum(x[1] for x in cp["districts"] if x[0] in hs)
            hot = (sum(x[2] for x in cp["districts"] if x[0] in hs) / hv) if hv else None
        orders = sum(x[2] for x in sp.get("calls", [])) if sp.get("calls") else 0
        rows.append({"family": j[0], "kind": j[1], "cond": j[2], "design": j[3], "model": j[4], "seed": j[5],
                     "score": res["score"], "auc": res["auc"], "victims": res["victims"], "lost": res.get("lost", 0),
                     "link": cn.get("link_ticks", 0) / max(1, cn.get("alive_ticks", 1)),
                     "idle": (sp.get("idle_ticks", 0) / max(1, sp.get("alive_ticks", 1))) if sp else np.nan,
                     "calls": len(C), "coord_calls": len(coord), "orders": orders,
                     "unread": cn.get("unread_orders", 0), "parse_failures": r["llm"].get("parse_failures", 0),
                     "prompt_tokens": sum(x[3] for x in C), "output_tokens": sum(x[4] for x in C),
                     "truncated": r.get("truncated", 0), "list_usd": r.get("list_usd", 0.0),
                     "api_usd": (r.get("api") or {}).get("cost_usd", 0.0), "cached": (r.get("api") or {}).get("cached", 0),
                     "away": cp.get("away_share"), "hotspot_rescued": hot, "wall_s": r.get("wall_s", 0.0)})
    return pd.DataFrame(rows, columns=COLUMNS)


def complete_seeds(df: pd.DataFrame, designs, models, families=None, conds=None) -> list:
    """Seeds whose episodes of these designs and models are stored in every cell (family, kind, condition)."""
    if not len(df):
        return []
    fams, cds = families or R.FAMILIES, conds or R.CONDS
    need = {(f, k, c, d, R.PLANNER if d == PLAN else m) for f in fams for k in R.KINDS for c in cds for d in designs
            for m in (models if d != PLAN else [R.PLANNER])}
    out = []
    for s in R.TEST_SEEDS:
        have = set(map(tuple, df.loc[df.seed == s, ["family", "kind", "cond", "design", "model"]].to_numpy()))
        if need <= have:
            out.append(s)
    return out


def wide(df: pd.DataFrame, value: str = "score") -> pd.DataFrame:
    """One row per series and condition, one column per design (the planner's value copied to both models)."""
    llm = df[df.model != R.PLANNER]
    W = llm.pivot_table(index=["family", "kind", "seed", "model", "cond"], columns="design", values=value, aggfunc="mean")
    pl = df[df.design == PLAN].set_index(["family", "kind", "seed", "cond"])[value]
    if len(pl) and len(W):
        W[PLAN] = [pl.get((f, k, s, c), np.nan) for f, k, s, m, c in W.index]
    return W


def _cond(W: pd.DataFrame, cond: str, designs) -> pd.DataFrame:
    """The rows of a condition, or None if the condition or one of the designs is not stored at all."""
    if not len(W) or cond not in W.index.get_level_values("cond"):
        return None
    D = W.xs(cond, level="cond")
    return D if all(d in D.columns for d in designs) else None


def diff(W: pd.DataFrame, cond: str, a, b, families=None, seeds=None, models=None) -> pd.DataFrame:
    """Paired differences a - b per series in a condition. a, b: a design, or a callable on the row frame. Columns
    world (the kind, or family-kind when both families are pooled), model, seed, value, family, kind."""
    D = _cond(W, cond, [x for x in (a, b) if not callable(x)] + (R.CENTRAL if callable(a) or callable(b) else []))
    if D is None:
        return pd.DataFrame(columns=EMPTY)
    va = a(D) if callable(a) else D[a]
    vb = b(D) if callable(b) else D[b]
    out = (va - vb).dropna().rename("value").reset_index()
    fams = families or R.FAMILIES
    out = out[out.family.isin(fams)]
    if seeds is not None:
        out = out[out.seed.isin(seeds)]
    if models is not None:
        out = out[out.model.isin(models)]
    out["world"] = out.kind if len(fams) == 1 else out.family + "-" + out.kind
    return out.reset_index(drop=True)


def did(W: pd.DataFrame, cond: str, a: str, b: str, families=None, seeds=None, models=None) -> pd.DataFrame:
    """Difference in differences: (a under cond - a reliable) - (b under cond - b reliable), per series."""
    x = diff(W, cond, a, b, families, seeds, models).set_index(["family", "kind", "seed", "model"])
    y = diff(W, "reliable", a, b, families, seeds, models).set_index(["family", "kind", "seed", "model"])
    if not len(x) or not len(y):
        return pd.DataFrame(columns=EMPTY)
    out = x.copy()
    out["value"] = x["value"] - y["value"].reindex(x.index)
    return out.dropna(subset=["value"]).reset_index()


def change(W: pd.DataFrame, cond: str, d: str, families=None, seeds=None, models=None) -> pd.DataFrame:
    """A design's score under a failure minus its score with reliable links, per series."""
    X, Y = _cond(W, cond, [d]), _cond(W, "reliable", [d])
    if X is None or Y is None:
        return pd.DataFrame(columns=EMPTY)
    x, y = X[d], Y[d]
    out = (x - y.reindex(x.index)).dropna().rename("value").reset_index()
    fams = families or R.FAMILIES
    out = out[out.family.isin(fams)]
    if seeds is not None:
        out = out[out.seed.isin(seeds)]
    if models is not None:
        out = out[out.model.isin(models)]
    out["world"] = out.kind if len(fams) == 1 else out.family + "-" + out.kind
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------------- statistics
def instance_means(d: pd.DataFrame) -> pd.DataFrame:
    return d.groupby(["world", "seed"], as_index=False)["value"].mean()


def t_instances(d: pd.DataFrame, thr: float) -> dict:
    """Method (b): the earlier studies' mixed model (REML; random intercept for the world instance, fixed model
    effects, sum-coded world kind; estimate = mean of the model effects) in the closed form it takes when every
    instance holds the same models and every world kind the same number of instances: the estimate is the mean of the
    instance means, its variance the between-instance mean square (within world kind) over the number of series, or,
    when that mean square is below the residual mean square (the instance variance is then estimated as zero), the
    pooled mean square over the number of series. With one model per instance it is the t test on the instance values.
    t reference with instances minus world kinds degrees of freedom."""
    im = instance_means(d)
    g = im.groupby("world")["value"]
    n, W = g.count().to_numpy(float), g.ngroups
    df_i = int(n.sum() - W)
    est = float(g.mean().mean())
    if df_i <= 0:
        return {"est_b": est, "se": np.nan, "df": df_i, "p_b": np.nan}
    per = d.groupby(["world", "seed"])["model"].agg(["size", "nunique"])
    m = int(per["size"].iloc[0])
    balanced = bool((per["size"] == m).all() and (per["nunique"] == m).all() and len(set(n)) == 1)
    ss_i = float(((im["value"] - g.transform("mean")) ** 2).sum())
    if not balanced:                                      # not expected (complete seed blocks): instance means only
        s2 = float((g.var(ddof=1).fillna(0.0).to_numpy() * (n - 1)).sum() / df_i)
        var = s2 * float((1.0 / n).sum()) / W ** 2
    else:
        N_ = len(d)
        ms_i = m * ss_i / df_i
        var = ms_i / N_
        df_r = N_ - len(im) - (m - 1)
        if m > 1 and df_r > 0:
            dd = d.merge(im.rename(columns={"value": "inst"}), on=["world", "seed"])
            mm = dd.groupby("model")["value"].transform("mean") - dd["value"].mean()
            ss_r = float(((dd["value"] - dd["inst"] - mm) ** 2).sum())
            if ms_i < ss_r / df_r:
                var = (ss_i * m + ss_r) / (df_i + df_r) / N_
    se = math.sqrt(max(var, 0.0))
    if se > 0:
        p = float(stats.t.sf((est - thr) / se, df_i))
    else:
        p = 0.0 if est > thr else 1.0
    return {"est_b": est, "se": se, "df": df_i, "p_b": p}


def sign_flip(d: pd.DataFrame, thr: float, draws: int = 200000, seed: int = 0) -> float:
    """Sensitivity: sign-flip permutation p (one-sided) of the instance means against the threshold; exact with at
    most 20 instances."""
    y = instance_means(d)["value"].to_numpy(float) - thr
    n, obs = len(y), float((instance_means(d)["value"].to_numpy(float) - thr).mean())
    if n == 0:
        return np.nan
    if n <= 20:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    else:
        signs = np.random.default_rng(seed).choice((1.0, -1.0), size=(draws, n))
    return float(((signs @ y) / n >= obs - 1e-12).mean())


def test(d: pd.DataFrame, thr: float = 0.0, B: int = 10000, seed: int = 0) -> dict:
    """One-sided test that the mean paired difference exceeds thr, by both methods."""
    if not len(d):
        return {"units": 0, "instances": 0, "est": np.nan, "lo": np.nan, "hi": np.nan, "p_a": np.nan, "p_b": np.nan,
                "p_flip": np.nan, "se": np.nan, "df": 0, "pos": 0, "neg": 0, "est_b": np.nan}
    stat = SP.stat_mean(d)
    est = stat(np.arange(len(d)))
    bs = SP.boot(d, stat, B, seed=seed)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p_a = max(float((bs <= thr).mean()), 1.0 / B)
    out = {"units": int(len(d)), "instances": int(len(instance_means(d))), "est": float(est), "lo": float(lo),
           "hi": float(hi), "p_a": p_a, "pos": int((d.value > thr + 1e-9).sum()), "neg": int((d.value < thr - 1e-9).sum())}
    out.update(t_instances(d, thr))
    out["p_flip"] = sign_flip(d, thr)
    return out


def two_sided(t_hi: dict, t_lo: dict) -> tuple:
    """Two-sided p values of both methods from the two one-sided tests of the same differences."""
    return (min(1.0, 2 * min(t_hi["p_a"], t_lo["p_a"])), min(1.0, 2 * min(t_hi["p_b"], t_lo["p_b"])))


def verdict(est, thr, ha, hb) -> str:
    if not np.isfinite(ha) or not np.isfinite(hb):
        return "not tested"
    a, b = ha < 0.05 and est > thr, hb < 0.05 and est > thr
    return "supported" if a and b else "bootstrap only" if a else "t test only" if b else "not supported"


# ----------------------------------------------------------------------------- the registered tests
def primary_spec() -> list:
    out = []
    for f in R.FAMILIES:
        out.append({"id": f"H1-{f}", "family": f, "cond": "reliable", "a": NSW, "b": TOOL, "thr": -MARGIN,
                    "text": f"{FNAME[f]}, reliable links: NatureSwarm minus the planner-tool coordinator above -0.03"})
    for f in R.FAMILIES:
        for c in ("silent", "radio"):
            for k in R.CENTRAL:
                out.append({"id": f"H2-{f}-{c}-{k}", "family": f, "cond": c, "a": NSW, "b": k, "thr": 0.0,
                            "text": f"{FNAME[f]}, {CNAME[c]}: NatureSwarm minus the {SHORT[k]} above 0"})
    return out


def run_primary(W: pd.DataFrame, seeds: list, B: int, value: str = "score") -> list:
    res = []
    for i, sp in enumerate(primary_spec()):
        d = diff(W, sp["cond"], sp["a"], sp["b"], [sp["family"]], seeds)
        res.append(dict(sp, **test(d, sp["thr"], B, seed=100 + i)))
    ha, hb = SP.holm([r["p_a"] for r in res]), SP.holm([r["p_b"] for r in res])
    for r, a, b in zip(res, ha, hb):
        r["holm_a"], r["holm_b"] = float(a), float(b)
        r["verdict"] = verdict(r["est"], r["thr"], a, b) if len(seeds) >= MIN_SEEDS else "descriptive (too few seeds)"
        r["reversed"] = bool(np.isfinite(r["hi"]) and r["hi"] < 0)                 # the coordinator rescued more
        r["beyond_margin"] = bool(np.isfinite(r["hi"]) and r["hi"] < -MARGIN)
    return res


def secondary(W: pd.DataFrame, df: pd.DataFrame, seeds: list, B: int, WA: pd.DataFrame) -> list:
    rows = []

    def add(sid, text, d, thr=0.0):
        t_hi, t_lo = test(d, thr, B, seed=7), test(d.assign(value=-d.value), -thr, B, seed=7)
        pa, pb = two_sided(t_hi, t_lo)
        rows.append({"id": sid, "text": text, "units": t_hi["units"], "instances": t_hi["instances"], "est": t_hi["est"],
                     "lo": t_hi["lo"], "hi": t_hi["hi"], "p_a": pa, "p_b": pb, "p_a_one": t_hi["p_a"],
                     "p_b_one": t_hi["p_b"], "thr": thr})

    best = lambda D: D[R.CENTRAL].max(axis=1, skipna=False)   # noqa: E731 - per-series best engineered coordinator
    for f in R.FAMILIES:
        add(f"S1-{f}", f"{FNAME[f]}, reliable links: NatureSwarm minus the per-series best of the three engineered "
                       "coordinators (one-sided p against -0.03 in the last columns)",
            diff(W, "reliable", NSW, best, [f], seeds), -MARGIN)
    for f in R.FAMILIES:
        for k in (H2, LOC, RAW):
            add(f"S2-{f}-reliable-{k}", f"{FNAME[f]}, reliable links: NatureSwarm minus the {SHORT[k]}",
                diff(W, "reliable", NSW, k, [f], seeds))
        for c in ("silent", "radio"):
            add(f"S2-{f}-{c}-{RAW}", f"{FNAME[f]}, {CNAME[c]}: NatureSwarm minus the coordinator",
                diff(W, c, NSW, RAW, [f], seeds))
    for f in R.FAMILIES:
        for c in ("silent", "radio"):
            for d_ in (NSW, TOOL, H2, LOC, RAW):
                add(f"S3-{f}-{c}-{d_}", f"{FNAME[f]}: {SHORT[d_]} under {CNAME[c]} minus the same with reliable links",
                    change(W, c, d_, [f], seeds))
            for k in R.CENTRAL:
                add(f"S3-{f}-{c}-did-{k}", f"{FNAME[f]}, {CNAME[c]}: change of NatureSwarm minus change of the {SHORT[k]}",
                    did(W, c, NSW, k, [f], seeds))
    # response-threshold drones in place of NatureSwarm (the models whose threshold episodes are complete)
    tm = [m for m in R.MODELS if set(complete_seeds(df, [THR], [m])) >= set(seeds) and seeds]
    for f in R.FAMILIES:
        for c in R.CONDS:
            for k in R.CENTRAL:
                add(f"S4-{f}-{c}-{k}", f"{FNAME[f]}, {CNAME[c]}: threshold drones minus the {SHORT[k]} "
                                       f"({', '.join(MNAME[m] for m in tm) or 'no complete model'})"
                    + (" (one-sided p against -0.03 in the last columns)" if c == "reliable" and k == TOOL else ""),
                    diff(W, c, THR, k, [f], seeds, tm), -MARGIN if (c == "reliable" and k == TOOL) else 0.0)
            add(f"S4-{f}-{c}-nsw", f"{FNAME[f]}, {CNAME[c]}: NatureSwarm minus threshold drones "
                                   f"({', '.join(MNAME[m] for m in tm) or 'no complete model'})",
                diff(W, c, NSW, THR, [f], seeds, tm))
    for sp in primary_spec():                             # per model and per world kind
        for m in R.MODELS:
            add(f"S5-{sp['id']}-{m}", f"{sp['text']} ({MNAME[m]})",
                diff(W, sp["cond"], sp["a"], sp["b"], [sp["family"]], seeds, [m]), sp["thr"])
        for k in R.KINDS:
            d = diff(W, sp["cond"], sp["a"], sp["b"], [sp["family"]], seeds)
            add(f"S5-{sp['id']}-{k}", f"{sp['text']} ({k} world)", d[d.kind == k].reset_index(drop=True), sp["thr"])
    add("S6-H1", "both families, reliable links: NatureSwarm minus the planner-tool coordinator (one-sided p against "
                 "-0.03 in the last columns)", diff(W, "reliable", NSW, TOOL, None, seeds), -MARGIN)
    for c in ("silent", "radio"):
        for k in R.CENTRAL:
            add(f"S6-H2-{c}-{k}", f"both families, {CNAME[c]}: NatureSwarm minus the {SHORT[k]}",
                diff(W, c, NSW, k, None, seeds))
    for f in R.FAMILIES:
        for c in R.CONDS:
            add(f"S7-{f}-{c}-tool", f"{FNAME[f]}, {CNAME[c]}: planner-tool coordinator minus the greedy planner alone",
                diff(W, c, TOOL, PLAN, [f], seeds))
            add(f"S7-{f}-{c}-nsw", f"{FNAME[f]}, {CNAME[c]}: NatureSwarm minus the greedy planner alone",
                diff(W, c, NSW, PLAN, [f], seeds))
    for sp in primary_spec():
        add(f"S8-{sp['id']}", f"rescue speed (mean rescued fraction over the 60 time steps): {sp['text']}",
            diff(WA, sp["cond"], sp["a"], sp["b"], [sp["family"]], seeds), sp["thr"])
    return rows


# ----------------------------------------------------------------------------- interpretation fixed in the registration
def reading(prim: list) -> list:
    by = {r["id"]: r for r in prim}
    out = []
    for f in R.FAMILIES:
        r = by[f"H1-{f}"]
        if r["verdict"] == "supported":
            out.append(f"H1, {FNAME[f]}: supported. With reliable links NatureSwarm was not inferior, within 3 points, to "
                       f"the coordinator with the planner tool ({pts(r)}).")
        elif r["beyond_margin"]:
            out.append(f"H1, {FNAME[f]}: fails, and the interval lies wholly below -3 points ({pts(r)}): with reliable "
                       "links the coordinator with the planner tool rescued more than NatureSwarm by more than the margin.")
        elif r["reversed"]:
            out.append(f"H1, {FNAME[f]}: fails, and the interval lies wholly below 0 ({pts(r)}): with reliable links the "
                       "coordinator with the planner tool rescued more than NatureSwarm.")
        else:
            out.append(f"H1, {FNAME[f]}: not supported ({pts(r)}; verdict: {r['verdict']}): non-inferiority within 3 "
                       "points is not established, and the coordinator with the planner tool is not shown to be ahead.")
    for c in ("silent", "radio"):
        rs = [by[f"H2-{f}-{c}-{k}"] for f in R.FAMILIES for k in R.CENTRAL]
        ok = [r for r in rs if r["verdict"] == "supported"]
        rev = [r for r in rs if r["reversed"]]
        if len(ok) == len(rs):
            out.append(f"H2, {CNAME[c]}: supported against every engineered coordinator in both world families.")
        else:
            miss = "; ".join(f"{FNAME[r['family']]}, {SHORT[r['b']]} ({pts(r)}; {r['verdict']})" for r in rs if r not in ok)
            out.append(f"H2, {CNAME[c]}: supported in {len(ok)} of {len(rs)} tests. Not supported: {miss}."
                       + (" The coordinator rescued more (interval wholly below 0) in: "
                          + "; ".join(f"{FNAME[r['family']]}, {SHORT[r['b']]}" for r in rev) + "." if rev else ""))
    h1 = all(by[f"H1-{f}"]["verdict"] == "supported" for f in R.FAMILIES)
    h2 = all(r["verdict"] == "supported" for r in prim if r["id"].startswith("H2"))
    if h1 and h2:
        out.append("Joint reading (registration, section 9): the statement that natural mechanisms do better in large "
                   "teams and under failure also holds against the engineered coordinators, in these worlds.")
    elif h2:
        out.append("Joint reading (registration, section 9): engineered central planning is at least as good, or better, "
                   "when links hold in the world families where H1 failed; the case for natural mechanisms against "
                   "engineered coordinators rests on failure (this study) and latency (the real-time studies), and the "
                   "scale result is to be stated as holding against a coordinator that assigns the team in one reply.")
    else:
        out.append("Joint reading (registration, section 9): the advantage of NatureSwarm under failure does not hold "
                   "against every engineered coordinator; the paper must name the conditions and coordinators for which "
                   "it failed and restrict its robustness statement to those for which it held.")
    return out


def pts(r: dict) -> str:
    return f"{100 * r['est']:+.1f} points [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]"


# ----------------------------------------------------------------------------- report
def p4(p) -> str:
    return "-" if p is None or not np.isfinite(p) else ("<0.0001" if p < 0.0001 else f"{p:.4f}")


def means_table(df: pd.DataFrame, seeds: list, value: str = "score", models=None) -> list:
    d = df[df.seed.isin(seeds)]
    if models:
        d = d[d.model.isin(list(models) + [R.PLANNER])]
    lines = ["| design | " + " | ".join(f"{FNAME[f]}, {CNAME[c]}" for f in R.FAMILIES for c in R.CONDS) + " |",
             "|---|" + "---|" * (len(R.FAMILIES) * len(R.CONDS))]
    for dsg in R.DESIGNS:
        cells = []
        for f in R.FAMILIES:
            for c in R.CONDS:
                v = d[(d.design == dsg) & (d.family == f) & (d.cond == c)][value]
                cells.append(f"{v.mean():.3f} ({len(v)})" if len(v) else "-")
        lines.append(f"| {SHORT[dsg]} | " + " | ".join(cells) + " |")
    return lines


def build(df: pd.DataFrame, B: int, root: Path = None) -> tuple:
    seedsA = complete_seeds(df, R.STAGE_A + [PLAN], R.MODELS)
    W, WA = wide(df, "score"), wide(df, "auc")
    prim = run_primary(W, seedsA, B) if seedsA else []
    sec = secondary(W, df, seedsA, B, WA) if seedsA else []
    L = ["# Round 14, experiment X-1: NatureSwarm against the strongest central designs without independent districts", "",
         "Registration: paper_nc/notes/prereg_r14_x1.md. Runner: scripts/r14_x1_run.py. Analysis: scripts/r14_x1.py "
         f"({B} bootstrap resamples). Episodes: experiments/r14/x1/episodes ({len(df)} stored). 64 drones; shared area "
         "(one base) and coupled world (c = 0.75); reliable links, silent base (time steps 15 to 44), radio loss (3 cells).",
         "", f"Complete seed blocks of stage A entering the tests: {seedsA} ({len(seedsA)} of {len(R.TEST_SEEDS)}; the "
         f"tests need at least {MIN_SEEDS}). Seeds with response-threshold drones complete: Gemini 2.5 Flash-Lite "
         f"{complete_seeds(df, [THR], [R.G25])}; Gemini 3.1 Flash-Lite {complete_seeds(df, [THR], [R.G31])}.", ""]
    if prim:
        L += ["## Registered primary tests (one-sided; Holm over the 14 within each method)", "",
              "| test | hypothesis | series (instances) | estimate, points [95% CI] | p (a) bootstrap | p (b) t test | "
              "Holm (a) | Holm (b) | sign-flip p | verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in prim:
            L.append(f"| {r['id']} | {r['text']} | {r['units']} ({r['instances']}) | {pts(r)} | {p4(r['p_a'])} | "
                     f"{p4(r['p_b'])} | {p4(r['holm_a'])} | {p4(r['holm_b'])} | {p4(r['p_flip'])} | {r['verdict']} |")
        L += ["", "## Reading by the decision rule of the registration", ""] + [f"- {x}" for x in reading(prim)]
    L += ["", "## Fraction of victims rescued (mean; number of episodes)", "", "Both models:", ""] + means_table(df, seedsA or R.TEST_SEEDS)
    for m in R.MODELS:
        L += ["", f"{MNAME[m]}:", ""] + means_table(df, seedsA or R.TEST_SEEDS, models=[m])
    if sec:
        L += ["", "## Secondary quantities (no correction; two-sided p unless noted)", "",
              "| id | quantity | series (instances) | estimate, points [95% CI] | p (a) | p (b) | one-sided p (a) / (b) "
              "against the threshold |", "|---|---|---|---|---|---|---|"]
        for r in sec:
            one = f"{p4(r['p_a_one'])} / {p4(r['p_b_one'])}" if r["thr"] != 0 else "-"
            L.append(f"| {r['id']} | {r['text']} | {r['units']} ({r['instances']}) | "
                     + (pts(r) if r["units"] else "-") + f" | {p4(r['p_a'])} | {p4(r['p_b'])} | {one} |")
    if len(df):
        d = df[df.seed.isin(seedsA or R.TEST_SEEDS)]
        L += ["", "## Descriptive: links, waiting, orders and cost per episode (means)", "",
              "| family | condition | design | linked to the base network | idle drone-steps | calls | coordinator calls | "
              "orders not readable | list price US$ |", "|---|---|---|---|---|---|---|---|---|"]
        for f in R.FAMILIES:
            for c in R.CONDS:
                for dsg in R.DESIGNS:
                    x = d[(d.family == f) & (d.cond == c) & (d.design == dsg)]
                    if not len(x):
                        continue
                    unread = (x.unread.sum() / x.orders.sum()) if x.orders.sum() else np.nan
                    L.append(f"| {FNAME[f]} | {CNAME[c]} | {SHORT[dsg]} | {x.link.mean():.2f} | {x.idle.mean():.2f} | "
                             f"{x.calls.mean():.0f} | {x.coord_calls.mean():.0f} | "
                             + (f"{unread:.3f}" if np.isfinite(unread) else "-") + f" | {x.list_usd.mean():.3f} |")
    led = R.ledger_rows(root)
    paid = sum(float(r.get("api_usd", 0)) for r in led if r.get("row") in ("episode", "failed_attempt", "orphan"))
    L += ["", "## Spend", "", f"Ledger: US${paid:.2f} of the US${R.CAP:.0f} cap (smoke test US${R.spent(root, 'smoke'):.2f}; "
          f"failed or orphaned attempts {sum(1 for r in led if r.get('row') in ('failed_attempt', 'orphan'))})."]
    res = {"seeds": seedsA, "episodes": int(len(df)), "boot": B, "primary": prim, "secondary": sec,
           "reading": reading(prim) if prim else [], "spend_usd": round(paid, 4)}
    return "\n".join(L) + "\n", res


# ----------------------------------------------------------------------------- self-test with planted effects
def selftest(B: int = 2000) -> dict:
    """Synthetic episodes with planted effects in a temporary directory: the loader, the complete-block rule, the 14
    tests, the Holm correction, the verdicts and the report."""
    tmp = Path(tempfile.mkdtemp(prefix="r14_x1_self_"))
    rng = np.random.default_rng(1)
    base = {NSW: 0.80, THR: 0.74, TOOL: 0.80, H2: 0.60, LOC: 0.66, RAW: 0.58, PLAN: 0.84}
    try:
        for j in R.jobs():
            f, k, c, d, m, s = j
            if s == R.TEST_SEEDS[-1] and d == H2 and c == "radio":
                continue                                  # an incomplete block: this seed must not enter the tests
            if d == THR and m == R.G31 and s != R.TEST_SEEDS[0]:
                continue                                  # stage B2 not run
            inst = np.random.default_rng(zlib.crc32(f"{f}|{k}|{s}".encode())).normal(0, 0.05)
            v = base[d] + inst + rng.normal(0, 0.03) - (0.06 if k == "complex" else 0.0)
            if d == NSW and f == "coupled" and c == "reliable":
                v -= 0.12                                 # planted: the planner-tool coordinator leads by 12 points
            if d != NSW and d != THR and c == "silent":
                v -= 0.25                                 # planted: central designs lose 25 points with a silent base
            if d in (TOOL, H2, LOC, RAW, PLAN) and c == "radio":
                v -= 0.20 if not (d == LOC and f == "shared") else -0.14   # planted: one central design holds up
            if d == NSW and c == "radio":
                v -= 0.10
            v = float(min(1.0, max(0.0, v)))
            p = R.ep_path(j, tmp)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"result": {"score": v, "auc": 0.6 * v, "victims": 144, "lost": 0,
                                                "counts": {"link_ticks": 10, "alive_ticks": 10, "unread_orders": 0},
                                                "span": {"idle_ticks": 1, "alive_ticks": 10, "calls": [[0, -1, 8, 20, 3, 0, 100]]}},
                                     "llm": {"parse_failures": 0}, "calls": [[0, 0, -1, 100, 10, "STOP", 0, 0.1, 700]],
                                     "list_usd": 0.01, "api": {"cost_usd": 0.01, "cached": 0}, "truncated": 0, "wall_s": 1}))
        df = load(tmp)
        text, res = build(df, B, tmp)
        by = {r["id"]: r for r in res["primary"]}
        assert res["seeds"] == R.TEST_SEEDS[:-1], res["seeds"]
        assert len(res["primary"]) == 14 and by["H1-shared"]["units"] == 2 * 2 * len(res["seeds"])
        assert by["H1-shared"]["instances"] == 2 * len(res["seeds"]) and by["H1-shared"]["df"] == 2 * len(res["seeds"]) - 2
        assert by["H1-shared"]["verdict"] == "supported", by["H1-shared"]
        assert by["H1-coupled"]["verdict"] == "not supported" and by["H1-coupled"]["beyond_margin"], by["H1-coupled"]
        assert all(by[f"H2-{f}-silent-{k}"]["verdict"] == "supported" for f in R.FAMILIES for k in R.CENTRAL)
        assert by[f"H2-shared-radio-{LOC}"]["verdict"] == "not supported" and by[f"H2-shared-radio-{LOC}"]["reversed"]
        assert by[f"H2-coupled-radio-{LOC}"]["verdict"] == "supported"
        ha = SP.holm([r["p_a"] for r in res["primary"]])
        assert all(abs(a - r["holm_a"]) < 1e-12 for a, r in zip(ha, res["primary"]))
        sec = {r["id"]: r for r in res["secondary"]}
        assert sec[f"S4-shared-reliable-{TOOL}"]["units"] == 2 * len(res["seeds"])      # threshold drones: one model
        assert abs(sec["S6-H1"]["est"] - (by["H1-shared"]["est"] + by["H1-coupled"]["est"]) / 2) < 1e-9
        assert sec["S6-H1"]["instances"] == 4 * len(res["seeds"])
        assert "## Registered primary tests" in text and "Joint reading" in text
        # method (b) against a direct computation, and the sign-flip test against scipy's exact permutation test
        d = diff(wide(df), "radio", NSW, TOOL, ["coupled"], res["seeds"])
        im = instance_means(d)
        y = im["value"].to_numpy() - im.groupby("world")["value"].transform("mean").to_numpy()
        se = math.sqrt((y ** 2).sum() / (len(im) - 2) / len(im))             # the t test on the instance means
        tb = t_instances(d, 0.0)
        assert tb["se"] >= se - 1e-12 and tb["se"] <= 1.5 * se and abs(tb["est_b"] - d.value.mean()) < 1e-12, (tb, se)
        one = d[d.model == R.G25]                                            # one model per instance: exactly that test
        y1 = one["value"].to_numpy() - one.groupby("world")["value"].transform("mean").to_numpy()
        assert abs(t_instances(one, 0.0)["se"] - math.sqrt((y1 ** 2).sum() / (len(one) - 2) / len(one))) < 1e-12
        z = im["value"].to_numpy() + 0.02
        ref = stats.permutation_test((z,), lambda x: x.mean(), permutation_type="samples", alternative="greater",
                                     n_resamples=np.inf).pvalue          # one sample: every sign pattern
        assert abs(sign_flip(d, -0.02) - ref) < 1e-9, (sign_flip(d, -0.02), ref)
        return {"seeds": res["seeds"], "verdicts": {r["id"]: r["verdict"] for r in res["primary"]},
                "summary_lines": text.count("\n")}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--root", default="")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        print(json.dumps(selftest(), indent=1))
        return
    root = Path(a.root) if a.root else None
    df = load(root)
    text, res = build(df, a.boot, root)
    if not a.no_write:
        out = root or R.OUT
        (out / "summary.md").write_text(text)
        (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(text)


if __name__ == "__main__":
    main()
