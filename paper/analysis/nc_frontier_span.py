#!/usr/bin/env python3
"""Analysis of the frontier-span study (pre-registered in registrations/prereg_frontier_span.md).

  python3 scripts/nc_frontier_span.py law [--write]     # the span law's projections from the stored 8-128 episodes
  python3 scripts/nc_frontier_span.py cost [--write]    # cost projection from the pilot and the cap rule's step
  python3 scripts/nc_frontier_span.py analyze [--write] # registered tests and tables; --write appends the section

Data. Stored (calibration anchors, never rerun): Gemini 4 Argon's raw-report coordinator with 8, 32, 64 and 128 drones
(check A of the strong checks, experiments/nc/strong_checks/span, OpenRouter) and the span study's threshold2
(threshold2-v2) and Mosaic (roost-v1) with Gemini 2.5 Flash-Lite at 8-128 drones (experiments/nc/span). New:
experiments/nc/frontier_span/span (turn-based) and experiments/nc/frontier_span/realtime (real time); the pilot
(experiments/nc/frontier_span/pilot) is excluded from every test.

Comparator ("the best decentralized design", fixed in the pre-registration): per cell (world, N, seed) the higher of
threshold2 and Mosaic with Gemini 2.5 Flash-Lite where both ran, threshold2 alone where Mosaic did not run (512 and
1,024 drones). D(N) = Argon's raw-report coordinator minus the comparator.

Statistics: scripts/nc_span.py (load, test: cluster bootstrap over world instances and the span study's linear model
with a t reference; holm) and the span law's registered estimator (scripts/nc_span_theory_run.py law_fit, law_pred,
law_nstar; the cluster bootstrap of the calibration fit; prediction intervals point +/- 1.96 sqrt(se_fit^2 +
(tau (x - x_c))^2) with the registered tau_s = 0.0164 and tau_w = 0.0663 per doubling beyond the calibration range).
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_span as NS  # noqa: E402

RUN = None  # scripts/nc_frontier_span_run.py, imported lazily (it imports the span runner)


def _run():
    global RUN
    if RUN is None:
        import nc_frontier_span_run as R
        RUN = R
    return RUN


OUT = ROOT / "experiments/nc/frontier_span"
STORED_STRONG = ROOT / "experiments/nc/strong_checks/span"
STORED_SPAN = ROOT / "experiments/nc/span"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
HEAD = "## Where a frontier centre's span ends (pre-registered)"
PROJECTIONS = OUT / "projections.json"

ARGON, STORED_ARGON, CHEAP = "gemini-4-argon", "or/google/gemini-4-argon", "gemini-2.5-flash-lite"
RAW, TWO, THR, MOS = "hierarchy", "hierarchy2", "threshold2-v2", "roost-v1"
THREE, MCF = "hierarchy3", "mosaic-11101-con-f10"   # amendment A1: the three-level coordinator; Mosaic, contact relay, fade 10
CAL_SIZES = (8, 32, 64, 128)            # Argon's stored sizes (check A)
NEW_SIZES = (256, 512, 1024)
SERIES_SIZES = (128, 256, 512, 1024)
RT_SIZES = (128, 256, 512)
TAU_S, TAU_W = 0.0164, 0.0663          # registered slope errors per doubling (prereg_span_theory2.md, prereg_span_theory.md)
Z95 = 1.959963984540054
BOOT = 10000
WL = {"simple": "simple world", "complex": "complex world"}


def x_of(n) -> float:
    return math.log2(float(n) / 8.0)


# ----------------------------------------------------------------------------- data
def _load(path: Path):
    keep = NS.DATA
    try:
        NS.DATA = path
        return NS.load()
    finally:
        NS.DATA = keep


def load_all(new_tb: Path = None, new_rt: Path = None, stored_span: Path = None, stored_strong: Path = None) -> dict:
    """Episode frames (scripts/nc_span.py load) of the stored anchors and of this study, and its real-time fields."""
    from natureswarm import llm
    llm.PRICES_PER_M.setdefault(ARGON, (2.0, 10.0))
    sp, _ = _load(stored_span or STORED_SPAN)
    sp = sp[(sp.env == "rescue") & (sp.model == CHEAP) & sp.design.isin([THR, MOS])].copy() if len(sp) else sp
    st, stc = _load(stored_strong or STORED_STRONG)
    st = st[(st.env == "rescue") & (st.model == STORED_ARGON) & (st.design == RAW)].copy() if len(st) else st
    tb, tbc = _load(new_tb or OUT / "span")
    rt, rtc = _load(new_rt or OUT / "realtime")
    if len(rt):
        extra = []
        for f in sorted((new_rt or OUT / "realtime").glob("*/*/*/*/s*.json")):
            r = json.loads(f.read_text())
            q = r["result"].get("realtime") or {}
            extra.append({"world": r["world"], "n": int(r["n"]), "design": r["design"], "model": r["model"],
                          "seed": int(r["seed"]), "wait_share": q.get("wait_share", np.nan),
                          "coord_ticks": q.get("coord_ticks", np.nan), "coord_cycles": q.get("coord_cycles", np.nan),
                          "orders_stale": q.get("orders_stale", np.nan), "orders_applied": q.get("orders_applied", np.nan),
                          "think_ticks": q.get("think_ticks", np.nan), "first_action": q.get("first_action", np.nan),
                          "decisions_delayed": q.get("decisions_delayed", np.nan),
                          "timing": r.get("timing") or []})
        rt = rt.merge(pd.DataFrame(extra), on=["world", "n", "design", "model", "seed"], how="left")
    return {"span": sp, "strong": st, "strong_calls": stc, "tb": tb, "tb_calls": tbc, "rt": rt, "rt_calls": rtc}


def score(df, design, model, w, n, s):
    if df is None or not len(df):
        return None
    v = df[(df.design == design) & (df.model == model) & (df.world == w) & (df.n == n) & (df.seed == s)].score
    return float(v.iloc[0]) if len(v) else None


def comparator(data, w, n, s, mode="tb", version: int = 2) -> tuple:
    """(score, which): "the best decentralized design" in the cell, with Gemini 2.5 Flash-Lite. Version 2 (amendment A1,
    primary): the highest of threshold2, Mosaic (network relay) and Mosaic (contact relay, fade 10) among those that ran
    in the cell. Version 1 (the registration): the higher of threshold2 and Mosaic (network) where both ran, threshold2
    alone otherwise. None where threshold2 is missing (or, in version 2, where contact Mosaic is missing). Real time:
    threshold2 in real time."""
    if mode == "rt":
        t = score(data["rt"], THR, CHEAP, w, n, s)
        return (t, "threshold2") if t is not None else (None, None)
    src = data["span"] if n <= 128 else data["tb"]
    t = score(src, THR, CHEAP, w, n, s)
    if t is None:
        return None, None
    cand = {"threshold2": t}
    m = score(src, MOS, CHEAP, w, n, s)
    if m is not None:
        cand["Mosaic (network)"] = m
    if version == 2:
        c = score(data["tb"], MCF, CHEAP, w, n, s)
        if c is None:
            return None, None
        cand["Mosaic (contact, fade 10)"] = c
    best = max(cand, key=lambda k: (cand[k], k == "threshold2"))
    return cand[best], best


def argon(data, w, n, s, design=RAW, anchor="new") -> float:
    """Argon's score: stored check A at 8-128 drones (anchor='stored'), or this study's Gemini API episodes (128 to 1,024
    drones; at 128 the stored episode is used when the Gemini API anchor of that cell did not run)."""
    if design == RAW and n <= 128 and (anchor == "stored" or n < 128):
        return score(data["strong"], RAW, STORED_ARGON, w, n, s)
    v = score(data["tb"], design, ARGON, w, n, s)
    if v is None and design == RAW and n == 128:
        return score(data["strong"], RAW, STORED_ARGON, w, n, s)
    return v


def cur_stored(data, worlds=("simple", "complex"), version: int = 1) -> dict:
    """{(world, N, seed): (Argon, comparator)} over the calibration anchors (stored Argon, 8-128 drones; the comparator of
    the given version: 1 = the registration's, 2 = amendment A1's, which needs the contact-Mosaic anchors)."""
    out = {}
    for w in worlds:
        for n in CAL_SIZES:
            for s in (0, 1, 2):
                a = argon(data, w, n, s, anchor="stored")
                b, _ = comparator(data, w, n, s, version=version)
                if a is not None and b is not None:
                    out[(w, n, s)] = (a, b)
    return out


def cur_cheap_best(worlds=("simple", "complex")) -> dict:
    """Check A's comparator (bee, Mosaic and threshold2, each averaged over the three cheap models, then the highest):
    the appendix's rule for Argon, available only at 8-128 drones (secondary projection)."""
    out = {}
    models = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or_openai_gpt-oss-20b"]
    for w in worlds:
        for n in CAL_SIZES:
            for s in (0, 1, 2):
                a = _sc(STORED_STRONG / f"rescue/or_google_gemini-4-argon/{w}-{n}/hierarchy/s{s}.json")
                vals = []
                for d in ("bee", MOS, THR):
                    xs = [_sc(STORED_SPAN / f"rescue/{m}/{w}-{n}/{d}/s{s}.json") for m in models]
                    vals.append(None if any(x is None for x in xs) else float(np.mean(xs)))
                if a is not None and all(v is not None for v in vals):
                    out[(w, n, s)] = (a, max(vals))
    return out


def _sc(p: Path):
    try:
        return float(json.loads(p.read_text())["result"]["score"])
    except FileNotFoundError:
        return None


# ----------------------------------------------------------------------------- the span law (registered estimator)
def bp_stat(cur: dict, seeds_by_world: dict, sizes=None) -> tuple:
    """(sizes, D): D(N) = mean over worlds of the mean over the given seeds (with multiplicity) of coordinator minus
    comparator (scripts/nc_planner_tool.py bp_stat); sizes where every world has every drawn seed."""
    ns = sorted({n for _, n, _ in cur}) if sizes is None else list(sizes)
    out_n, out_d = [], []
    for n in ns:
        per = []
        for w, ss in seeds_by_world.items():
            v = [cur[(w, n, s)][0] - cur[(w, n, s)][1] for s in ss if (w, n, s) in cur]
            if len(v) != len(ss) or not v:
                per = None
                break
            per.append(np.mean(v))
        if per:
            out_n.append(n)
            out_d.append(float(np.mean(per)))
    return out_n, out_d


def law_fit(ns, D, cal=CAL_SIZES) -> tuple:
    import nc_span_theory_run as TH
    return TH.law_fit(ns, D, cal=cal)


def law_nstar(D8, beta) -> tuple:
    import nc_span_theory_run as TH
    if np.isfinite(D8) and np.isfinite(beta) and D8 > 0 and beta > 0 and D8 / beta > 60:
        return float("inf"), "in"                         # beyond any size (2^60 x 8 drones)
    return TH.law_nstar(D8, beta)


def boot_fits(cur: dict, B: int = BOOT, seed: int = 0, cal=CAL_SIZES) -> np.ndarray:
    worlds = sorted({w for w, _, _ in cur})
    seeds = {w: sorted({s for ww, _, s in cur if ww == w}) for w in worlds}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        draw = {w: list(rng.choice(seeds[w], len(seeds[w]))) for w in worlds}
        ns, D = bp_stat(cur, draw)
        out.append(law_fit(ns, D, cal))
    return np.array(out, float)


def predictive(D8, beta, fits, tau, n, x_c=4.0, seed: int = 1) -> dict:
    """Prediction for n beyond the calibration range (x > x_c = log2(128 / 8)): point D_8 - beta x; registered interval
    point +/- 1.96 sqrt(se_fit^2 + (tau (x - x_c))^2); sampling-only interval; P(D(n) < 0) over draws of the bootstrap fit
    plus a slope error delta ~ N(0, tau^2) beyond x_c."""
    rng = np.random.default_rng(seed)
    x = x_of(n)
    samp = fits[:, 0] - fits[:, 1] * x
    samp = samp[np.isfinite(samp)]
    full = samp + rng.normal(0.0, tau, len(samp)) * (x - x_c)
    pt = D8 - beta * x
    se = float(np.std(samp, ddof=1))
    half = Z95 * math.sqrt(se ** 2 + (tau * (x - x_c)) ** 2)
    return {"n": n, "point": pt, "se_fit": se, "pi": [pt - half, pt + half],
            "pi_sampling": [float(np.percentile(samp, 2.5)), float(np.percentile(samp, 97.5))],
            "p_negative": float(np.mean(full < 0))}


def nstar_draws(fits, tau, x_c=4.0, seed: int = 2) -> np.ndarray:
    """N* of each draw: the fitted line up to x_c, then slope beta + delta (delta ~ N(0, tau^2)); 8 if D_8 <= 0; inf if
    the line never crosses 0."""
    rng = np.random.default_rng(seed)
    out = []
    for (D8, beta), dl in zip(fits, rng.normal(0.0, tau, len(fits))):
        if not (np.isfinite(D8) and np.isfinite(beta)):
            continue
        if D8 <= 0:
            out.append(8.0)
            continue
        dc = D8 - x_c * beta
        if dc <= 0:
            out.append(8.0 * 2 ** (D8 / beta))
            continue
        s = beta + dl
        out.append(float("inf") if (s <= 0 or dc / s > 60) else 8.0 * 2 ** x_c * 2 ** (dc / s))
    return np.array(out, float)


def law(cur: dict, worlds, B: int = BOOT) -> dict:
    sub = {k: v for k, v in cur.items() if k[0] in worlds}
    seeds = {w: sorted({s for ww, _, s in sub if ww == w}) for w in worlds}
    ns, D = bp_stat(sub, seeds)
    D8, beta = law_fit(ns, D)
    fits = boot_fits(sub, B)
    pt, kind = law_nstar(D8, beta)
    res = {"worlds": list(worlds), "sizes": ns, "D": D, "D8": D8, "beta": beta,
           "D8_ci": [float(np.nanpercentile(fits[:, 0], 2.5)), float(np.nanpercentile(fits[:, 0], 97.5))],
           "beta_ci": [float(np.nanpercentile(fits[:, 1], 2.5)), float(np.nanpercentile(fits[:, 1], 97.5))],
           "nstar": {"point": pt, "kind": kind}, "pred": {}}
    for tag, tau in (("sharp", TAU_S), ("wide", TAU_W)):
        res["pred"][tag] = {str(n): predictive(D8, beta, fits, tau, n) for n in NEW_SIZES}
        nd = nstar_draws(fits, tau)
        big = 1e12
        lo, hi = np.percentile(np.where(np.isinf(nd), big, nd), [2.5, 97.5])
        res["nstar"][tag] = {"pi": [float(lo) if lo < big / 2 else float("inf"), float(hi) if hi < big / 2 else float("inf")],
                             "p_le_1024": float(np.mean(nd <= 1024)), "p_beyond_128": float(np.mean(nd > 128))}
    return res


def projections(data=None, B: int = BOOT, version: int = 1) -> dict:
    """The law's projections from the stored anchors: version 1 (registered before any new call) with the study's
    comparator of the registration (primary there) and check A's comparator (secondary); version 2 (amendment A1) with
    the three-design comparator, after the contact-Mosaic anchors at 8-128 drones and before any 256-1,024-drone
    episode."""
    data = data or load_all()
    out = {"made": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "boot": B,
           "tau_sharp": TAU_S, "tau_wide": TAU_W, "calibration_sizes": list(CAL_SIZES), "laws": {}}
    pairs = (("study", cur_stored(data)), ("checkA", cur_cheap_best())) if version == 1 else \
        (("study", cur_stored(data, version=2)),)
    for comp, cur in pairs:
        for worlds in (("complex",), ("simple",), ("simple", "complex")):
            out["laws"][f"{comp}|{'+'.join(worlds)}"] = law(cur, worlds, B)
    # the coordinator's own trend (no comparator): slope of Argon's score on log2(N / 8) over 8-128, per world
    trend = {}
    for w in ("simple", "complex"):
        sl = []
        for s in (0, 1, 2):
            ys = [argon(data, w, n, s, anchor="stored") for n in CAL_SIZES]
            sl.append(float(np.polyfit([x_of(n) for n in CAL_SIZES], ys, 1)[0]))
        trend[w] = {"slope_mean": float(np.mean(sl)), "series": sl}
    out["argon_trend"] = trend
    return out


def fmt_law(p: dict) -> list:
    L = []
    for k, r in p["laws"].items():
        comp, worlds = k.split("|")
        ns = r["nstar"]
        npt = ns["point"]
        nstr = (f"{npt:,.0f}" if ns["kind"] == "in" else ("8 or fewer" if ns["kind"] == "below" else "never"))
        L.append(f"{comp:7s} {worlds:15s} D(8..128) {' '.join(f'{d:+.3f}' for d in r['D'])}  D_8 {r['D8']:+.4f} "
                 f"[{r['D8_ci'][0]:+.3f}, {r['D8_ci'][1]:+.3f}] beta {r['beta']:+.4f} [{r['beta_ci'][0]:+.3f}, "
                 f"{r['beta_ci'][1]:+.3f}] N* {nstr}  sharp N* PI {ns['sharp']['pi']} P(N*<=1024) "
                 f"{ns['sharp']['p_le_1024']:.2f}")
        for n in NEW_SIZES:
            s, w = r["pred"]["sharp"][str(n)], r["pred"]["wide"][str(n)]
            L.append(f"      N={n}: {s['point']:+.3f} sharp [{s['pi'][0]:+.3f}, {s['pi'][1]:+.3f}] wide "
                     f"[{w['pi'][0]:+.3f}, {w['pi'][1]:+.3f}] strict [{s['pi_sampling'][0]:+.3f}, "
                     f"{s['pi_sampling'][1]:+.3f}] P(D<0) sharp {s['p_negative']:.2f} wide {w['p_negative']:.2f}")
    return L


# ----------------------------------------------------------------------------- cost projection and the cap rule
def cost_projection(write: bool = False) -> dict:
    """Projected list price per main episode (prereg section 6.1, as amended in A1): from the pilot (complex world, seed
    7) where the arm and size ran there; otherwise the pilot of the same arm (or, for Mosaic, the stored cost at 128
    drones) with its input cost scaled by the dry runs' prompt characters and its output cost by their calls; Argon's
    flat coordinator at 128 drones at check A's measured cost; the simple world at the stored simple / complex cost ratio
    of the same design at 128 drones; real-time episodes at the turn-based projection of the same cell. Then the plan's
    total at each cut step and the first step that fits the cap with the factor 1.25."""
    R = _run()
    pil = {}
    for r in R.ledger_rows():
        if r.get("row") == "episode" and r.get("stage") == "pilot":
            pin, pout = (R.ARGON_PRICE if r["model"] == R.ARGON else R.list_price(r["model"]))
            pil[(r["arm"], r["n"])] = {"in": r["prompt_tokens"] * pin / 1e6, "out": r["output_tokens"] * pout / 1e6,
                                       "list": float(r["list_usd"])}
    dry = {}
    for f in ("dry_run.json", "dry_run_h3.json", "dry_run_mc.json"):
        if (OUT / f).exists():
            dry.update(json.loads((OUT / f).read_text()))
    stored_dry = json.loads((STORED_SPAN / "dry_run.json").read_text())

    def dl(n, d, key="chars"):
        if n <= 128 and f"rescue|complex|{n}|{d}" in stored_dry:
            return float(stored_dry[f"rescue|complex|{n}|{d}"][key])
        k = f"complex|{n}|{d}"
        return float(dry[k][key]) if k in dry else float("nan")

    def scale(base, n0, d0, n, d):
        """A pilot cost {in, out} at (n0, d0) scaled to (n, d): input by prompt characters, output by calls."""
        return base["in"] * dl(n, d) / dl(n0, d0) + base["out"] * dl(n, d, "calls") / dl(n0, d0, "calls")

    def stored_cost(path_glob):
        fs = [f for f in ROOT.glob(path_glob) if not f.name.endswith(".jsonl")]
        cs = []
        for f in fs:
            r = json.loads(f.read_text())
            C = r.get("calls") or []
            cs.append(R.list_cost(R.ARGON if "gemini-4-argon" in str(f) else r["model"], sum(c[3] for c in C),
                                  sum(c[4] for c in C)))
        return float(np.mean(cs)) if cs else float("nan")

    G = "experiments/nc/span/rescue/gemini-2.5-flash-lite"
    A_ = "experiments/nc/strong_checks/span/rescue/or_google_gemini-4-argon"
    I_ = "experiments/nc/info_load/span/rescue/gemini-2.5-flash-lite"
    ratio_sc = {RAW: stored_cost(f"{A_}/simple-128/hierarchy/s*.json") / stored_cost(f"{A_}/complex-128/hierarchy/s*.json"),
                THR: stored_cost(f"{G}/simple-128/threshold2-v2/s*.json") / stored_cost(f"{G}/complex-128/threshold2-v2/s*.json"),
                MOS: stored_cost(f"{G}/simple-128/roost-v1/s*.json") / stored_cost(f"{G}/complex-128/roost-v1/s*.json"),
                MCF: stored_cost(f"{I_}/simple-128/mosaic-11101-con-f0/s*.json")
                / stored_cost(f"{I_}/complex-128/mosaic-11101-con-f0/s*.json")}
    a128 = {w: stored_cost(f"{A_}/{w}-128/hierarchy/s*.json") for w in ("simple", "complex")}
    per = {}
    for e in R.entries() + R.entries(["SS"], stage="end"):
        arm, w, n = e["arm"], e["world"], e["n"]
        key = f"{arm}|{w}|{n}"
        if key in per:
            continue
        c = float("nan")
        if arm in ("A", "RA"):
            if n == 128:
                c = a128[w]
            elif ("A", n) in pil:
                c = pil[("A", n)]["list"] * (ratio_sc[RAW] if w == "simple" else 1.0)
        elif arm in ("S", "SS") and ("H", 256) in pil:
            d = e["design"]
            c = (pil[("H", 256)]["list"] if (n == 256 and d == TWO) else scale(pil[("H", 256)], 256, TWO, n, d)) \
                * (ratio_sc[RAW] if w == "simple" else 1.0)
        elif arm in ("T", "RT") and ("T", 1024) in pil:
            c = (pil[("T", 1024)]["list"] if n == 1024 else scale(pil[("T", 1024)], 1024, THR, n, THR)) \
                * (ratio_sc[THR] if w == "simple" else 1.0)
        elif arm == "M":
            c = stored_cost(f"{G}/complex-128/roost-v1/s*.json") * dl(256, MOS) / dl(128, MOS) \
                * (ratio_sc[MOS] if w == "simple" else 1.0)
        elif arm == "Mc":
            if n <= 128:
                c = stored_cost(f"{I_}/{w}-{n}/mosaic-11101-con-f0/s*.json")
            else:
                c = stored_cost(f"{I_}/complex-128/mosaic-11101-con-f0/s*.json") * dl(n, MCF) / dl(128, MCF) \
                    * (ratio_sc[MCF] if w == "simple" else 1.0)
        per[key] = c
    spent = R.ledger_total()
    steps = []
    for k in range(len(R.CUTS)):
        es = [e for e in R.step_entries(k) if not R.done(e)]
        tot = float(sum(per[f"{e['arm']}|{e['world']}|{e['n']}"] for e in es))
        steps.append({"step": k, "cut": R.CUTS[k][0], "episodes": len(R.step_entries(k)), "to_run": len(es),
                      "projected": tot, "with_safety": R.SAFETY * tot, "fits": spent + R.SAFETY * tot <= R.HARD_CAP})
    chosen = next((s["step"] for s in steps if s["fits"]), None)
    ss = {sd: float(sum(per[f"SS|simple|{n}"] for n in (128, 256, 512, 1024))) for sd in (0, 1, 2)}
    out = {"made": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "spent": spent, "cap": R.HARD_CAP,
           "pilot": {f"{a}|{n}": v["list"] for (a, n), v in pil.items()}, "ratio_simple_complex": ratio_sc,
           "per_episode": per, "steps": steps, "chosen_step": chosen, "simple_world_hierarchy_per_seed": ss}
    if write:
        pj = json.loads(PROJECTIONS.read_text())
        pj["cost"] = out
        PROJECTIONS.write_text(json.dumps(pj, indent=1, default=float))
    return out


def print_projection(step=None):
    c = cost_projection()
    print(f"spent ${c['spent']:.3f}; pilot {c['pilot']}")
    for k, v in sorted(c["per_episode"].items()):
        print(f"  {k:22s} ${v:.3f}")
    for s in c["steps"]:
        print(f"step {s['step']:2d} {s['cut'][:70]:70s} episodes {s['episodes']:3d} to run {s['to_run']:3d} "
              f"projected ${s['projected']:.2f} x1.25 ${s['with_safety']:.2f} fits {s['fits']}")
    print("first step that fits:", c["chosen_step"])


# ----------------------------------------------------------------------------- registered analysis
def f3(x, sign=True):
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x:+.3f}" if sign else f"{x:.3f}"


def civ(m, lo, hi, sign=True):
    if m is None or not np.isfinite(m):
        return "-"
    return f"{f3(m, sign)} [{f3(lo, sign)}, {f3(hi, sign)}]"


def pf(p):
    if p is None or not np.isfinite(p):
        return "-"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def tb_raw(data, w, n, s):
    """Argon's raw-report coordinator in the tested series: this study's Gemini API episodes at 128-1,024 drones (at 128
    the stored check-A episode when the anchor did not run)."""
    return argon(data, w, n, s)


def d_cell(data, w, n, s, version: int = 2):
    a = tb_raw(data, w, n, s) if n >= 128 else argon(data, w, n, s, anchor="stored")
    b, _ = comparator(data, w, n, s, version=version)
    return None if a is None or b is None else a - b


def series(fn, world, sizes, seeds=(0, 1, 2), min_points=3) -> pd.DataFrame:
    """Per seed of one world: the least-squares slope on x of fn(world, N, seed) over the sizes where it is defined."""
    rows = []
    for s in seeds:
        xs, ys = [], []
        for n in sizes:
            v = fn(world, n, s)
            if v is not None and np.isfinite(v):
                xs.append(x_of(n))
                ys.append(float(v))
        if len(xs) >= min_points:
            rows.append({"world": world, "model": ARGON, "seed": int(s), "value": float(np.polyfit(xs, ys, 1)[0]),
                         "sizes": len(xs)})
    return pd.DataFrame(rows, columns=["world", "model", "seed", "value", "sizes"])


def cells(fn, world, n, seeds=(0, 1, 2)) -> pd.DataFrame:
    rows = []
    for s in seeds:
        v = fn(world, n, s)
        if v is not None and np.isfinite(v):
            rows.append({"world": world, "model": ARGON, "seed": int(s), "value": float(v)})
    return pd.DataFrame(rows, columns=["world", "model", "seed", "value"])


def out_coord(data, w, n, s):
    """log2 of Argon's mean output tokens (visible and reasoning) per coordinator call."""
    if n == 128:
        v = data["tb"]
        v = v[(v.design == RAW) & (v.model == ARGON) & (v.world == w) & (v.n == n) & (v.seed == s)] if len(v) else v
        if not len(v):
            v = data["strong"]
            v = v[(v.world == w) & (v.n == n) & (v.seed == s)]
    else:
        v = data["tb"]
        v = v[(v.design == RAW) & (v.model == ARGON) & (v.world == w) & (v.n == n) & (v.seed == s)] if len(v) else v
    if not len(v) or not np.isfinite(v.out_coord.iloc[0]) or v.out_coord.iloc[0] <= 0:
        return None
    return float(np.log2(v.out_coord.iloc[0]))


def rt_val(data, design, model, w, n, s, col="score"):
    v = data["rt"]
    if not len(v):
        return None
    v = v[(v.design == design) & (v.model == model) & (v.world == w) & (v.n == n) & (v.seed == s)]
    return float(v[col].iloc[0]) if len(v) and np.isfinite(v[col].iloc[0]) else None


def p5b(data, w, n, s):
    ra, rt = rt_val(data, RAW, ARGON, w, n, s), rt_val(data, THR, CHEAP, w, n, s)
    a, t = tb_raw(data, w, n, s), score(data["span"] if n <= 128 else data["tb"], THR, CHEAP, w, n, s)
    if None in (ra, rt, a, t):
        return None
    return (ra - rt) - (a - t)


def scaled_design(n: int) -> str:
    """The scaled hierarchy (amendment A1): two levels at 128 and 256 drones, three levels at 512 and 1,024."""
    return TWO if n <= 256 else THREE


def scaled(data, w, n, s):
    return score(data["tb"], scaled_design(n), ARGON, w, n, s)


def p6_series(data, seeds=(0, 1, 2)) -> pd.DataFrame:
    """Per seed (complex world): the slope on x over 128-1,024 drones of the scaled hierarchy minus the flat one-level
    coordinator (sizes where both ran; at least 3)."""
    rows = []
    for s in seeds:
        ns = [n for n in SERIES_SIZES if scaled(data, "complex", n, s) is not None
              and tb_raw(data, "complex", n, s) is not None]
        if len(ns) < 3:
            continue
        xs = [x_of(n) for n in ns]
        h = np.polyfit(xs, [scaled(data, "complex", n, s) for n in ns], 1)[0]
        a = np.polyfit(xs, [tb_raw(data, "complex", n, s) for n in ns], 1)[0]
        rows.append({"world": "complex", "model": ARGON, "seed": int(s), "value": float(h - a), "sizes": len(ns),
                     "scaled": float(h), "one_level": float(a)})
    return pd.DataFrame(rows, columns=["world", "model", "seed", "value", "sizes", "scaled", "one_level"])


def coord_calls(data) -> pd.DataFrame:
    c = data["tb_calls"]
    if not len(c):
        return c
    return c[(c.design == RAW) & (c.model == ARGON) & (c.agent == -1)].copy()


def registered_tests(data, B: int) -> list:
    T = []

    def add(name, text, unit, d, alt, kind="mean", calls=None):
        r = None
        if kind == "p5" and calls is not None and len(calls) > 10 and calls.inst.nunique() >= 2:
            r = NS.test(None, alt, B, kind="p5", calls=calls)
        elif kind == "mean" and d is not None and len(d) >= 2 and alt == "two-sided":
            lo = NS.test(d[["world", "model", "seed", "value"]], "less", B)
            hi = NS.test(d[["world", "model", "seed", "value"]], "greater", B)
            r = dict(lo, p_a=min(1.0, 2 * min(lo["p_a"], hi["p_a"])), p_b=min(1.0, 2 * min(lo["p_b"], hi["p_b"])))
        elif kind == "mean" and d is not None and len(d) >= 2:
            r = NS.test(d[["world", "model", "seed", "value"]], alt, B)
        single = float(d["value"].iloc[0]) if (r is None and d is not None and len(d) == 1) else None
        T.append({"test": name, "text": text, "unit": unit, "d": d, "r": r, "alt": alt, "single": single})

    add("P1", "complex world: slope per doubling of D(N) over 128-1,024 drones < 0", "series",
        series(lambda w, n, s: d_cell(data, w, n, s), "complex", SERIES_SIZES), "less")
    add("P2", "complex world, 1,024 drones: D < 0 (the crossing)", "cells",
        cells(lambda w, n, s: d_cell(data, w, n, s), "complex", 1024), "less")
    add("P3", "simple world, 1,024 drones: D > 0 (no crossing)", "cells",
        cells(lambda w, n, s: d_cell(data, w, n, s), "simple", 1024), "greater")
    add("P4a", "Argon coordinator calls (128-1,024 drones): slope of order quality on log2 prompt tokens < 0", "calls",
        None, "less", kind="p5", calls=coord_calls(data))
    p4b = pd.concat([series(lambda w, n, s: out_coord(data, w, n, s), w, SERIES_SIZES) for w in ("simple", "complex")],
                    ignore_index=True)
    add("P4b", "slope of log2 output tokens per coordinator call on log2 N (128-1,024 drones) > 0", "series", p4b,
        "greater")
    add("P5a", "real time, simple world: slope per doubling of the coordinator's waiting share (128-512 drones) > 0",
        "series", series(lambda w, n, s: rt_val(data, RAW, ARGON, w, n, s, "wait_share"), "simple", RT_SIZES), "greater")
    add("P5b", "simple world, 512 drones: lead over threshold2 in real time minus in turn-based time < 0", "cells",
        cells(lambda w, n, s: p5b(data, w, n, s), "simple", 512), "less")
    add("P6", "complex world: slope per doubling (128-1,024) of the scaled hierarchy minus the flat coordinator > 0",
        "series", p6_series(data), "greater")
    add("P7", "complex world, 1,024 drones: scaled hierarchy minus the best decentralized design (two-sided)", "cells",
        cells(lambda w, n, s: _diff(scaled(data, w, n, s), comparator(data, w, n, s)[0]), "complex", 1024), "two-sided")
    ha = NS.holm([t["r"]["p_a"] if t["r"] else np.nan for t in T])
    hb = NS.holm([t["r"]["p_b"] if t["r"] else np.nan for t in T])
    for t, a, b in zip(T, ha, hb):
        t["holm_a"], t["holm_b"] = a, b
        if t["r"] is None:
            t["verdict"] = "not testable"
        elif t["alt"] == "two-sided":
            sign = "positive" if t["r"]["est"] > 0 else "negative"
            t["verdict"] = (f"{sign} (both tests)" if (a < 0.05 and b < 0.05) else
                            (f"{sign} (bootstrap only)" if a < 0.05 else "no sign established"))
        else:
            t["verdict"] = "supported" if (a < 0.05 and b < 0.05) else ("bootstrap only" if a < 0.05 else "not supported")
    return T


def tests_md(T) -> list:
    rows = []
    for t in T:
        r = t["r"]
        if r is None:
            one = f"{f3(t['single'])} (one {t['unit'][:-1]})" if t.get("single") is not None else "-"
            rows.append([t["test"], t["text"], "1" if t.get("single") is not None else "-", one, "-", "-", "-", "-", "-",
                         "-", t["verdict"]])
            continue
        n_units = r["units"]
        fa = "-" if r["pos"] is None else (f"{r['pos']} / {r['neg']}" if t["alt"] in ("greater", "two-sided")
                                           else f"{r['neg']} / {r['pos']}")
        rows.append([t["test"], t["text"], f"{n_units} {t['unit']}", civ(r["est"], r["lo"], r["hi"]), fa, pf(r["p_a"]),
                     pf(t["holm_a"]), f"{f3(r['lmm'])} ({r['se']:.3f}), {r['df']}" if np.isfinite(r["se"]) else "-",
                     pf(r["p_b"]), pf(t["holm_b"]), t["verdict"]])
    return md_table(["test", "prediction", "units", "estimate [95% CI]", "for / against", "p(a)", "Holm p(a)",
                     "model estimate (SE), df", "p(b)", "Holm p(b)", "verdict"], rows)


def mean_ci_cells(vals: dict, B: int) -> tuple:
    """Mean and 95% cluster-bootstrap interval over the cells {(world, seed): value} (seeds within worlds)."""
    if not vals:
        return (np.nan, np.nan, np.nan, 0)
    d = pd.DataFrame([{"world": w, "model": "m", "seed": s, "value": v} for (w, s), v in vals.items()])
    m, lo, hi = NS.mean_ci(d, B)
    return (m, lo, hi, len(d))


def score_rows(data, B: int) -> tuple:
    """Fraction rescued by world, design and size: [(world, label, {N: (mean, lo, hi, n)})] and figure-data rows."""
    sizes = [8, 32, 64, 128, 256, 512, 1024]
    out, fig = [], []
    for w in ("simple", "complex"):
        defs = [("Argon coordinator (check A, OpenRouter)", lambda n, s: argon(data, w, n, s, anchor="stored") if n <= 128 else None),
                ("Argon coordinator (this study, Gemini API)", lambda n, s: score(data["tb"], RAW, ARGON, w, n, s)),
                ("threshold2, Gemini 2.5 Flash-Lite", lambda n, s: score(data["span"] if n <= 128 else data["tb"], THR, CHEAP, w, n, s)),
                ("Mosaic (network), Gemini 2.5 Flash-Lite", lambda n, s: score(data["span"] if n <= 128 else data["tb"], MOS, CHEAP, w, n, s)),
                ("Mosaic (contact, fade 10), Gemini 2.5 Flash-Lite", lambda n, s: score(data["tb"], MCF, CHEAP, w, n, s)),
                ("comparator (best decentralized)", lambda n, s: comparator(data, w, n, s)[0]),
                ("D(N) = Argon coordinator minus comparator", lambda n, s: d_cell(data, w, n, s)),
                ("Argon scaled hierarchy (2 levels to 256, 3 from 512)", lambda n, s: scaled(data, w, n, s) if n >= 128 else None),
                ("D(N), scaled hierarchy minus comparator", lambda n, s: _diff(scaled(data, w, n, s), comparator(data, w, n, s)[0]) if n >= 128 else None)]
        if w == "simple":
            defs += [("Argon coordinator, real time", lambda n, s: rt_val(data, RAW, ARGON, w, n, s)),
                     ("threshold2, real time", lambda n, s: rt_val(data, THR, CHEAP, w, n, s))]
        for lab, fn in defs:
            by = {}
            for n in sizes:
                vals = {(w, s): fn(n, s) for s in (0, 1, 2)}
                vals = {k: v for k, v in vals.items() if v is not None}
                if vals:
                    by[n] = mean_ci_cells(vals, B)
                    fig.append([w, lab, n, by[n][0], by[n][1], by[n][2], by[n][3]])
            if by:
                out.append((w, lab, by))
    return out, fig


def law_eval(data, pj: dict, version: int = 2) -> list:
    """Observed D at 256-1,024 drones (per world the mean over the seeds present; both worlds the mean of the two world
    means) against the registered projections of the same comparator version (2: amendment A1's "laws_v2"; 1: the
    registration's "laws")."""
    rows = []
    laws = pj.get("laws_v2") if version == 2 else pj["laws"]
    if not laws:
        return rows
    for worlds in (("complex",), ("simple",), ("simple", "complex")):
        L = laws[f"study|{'+'.join(worlds)}"]
        for n in NEW_SIZES:
            per = []
            for w in worlds:
                v = [d_cell(data, w, n, s, version) for s in (0, 1, 2)]
                v = [x for x in v if x is not None]
                per.append(np.mean(v) if v else np.nan)
            obs = float(np.mean(per)) if per and all(np.isfinite(per)) else np.nan
            sp, wp = L["pred"]["sharp"][str(n)], L["pred"]["wide"][str(n)]
            pers = L["D"][-1]
            rows.append({"version": version, "worlds": "+".join(worlds), "n": n, "pred": sp["point"], "sharp": sp["pi"], "wide": wp["pi"],
                         "strict": sp["pi_sampling"], "obs": obs, "err": obs - sp["point"],
                         "in_sharp": sp["pi"][0] <= obs <= sp["pi"][1] if np.isfinite(obs) else None,
                         "in_wide": wp["pi"][0] <= obs <= wp["pi"][1] if np.isfinite(obs) else None,
                         "pers_err": obs - pers})
    return rows


def crossing(ns, D) -> tuple:
    """The breakpoint table's crossing rule (scripts/nc_planner_tool.py crossing): the size from which D stays below 0,
    interpolated on log2 N; 'beyond' when D(max) >= 0; 'below' when D < 0 at every size."""
    if not ns or not np.all(np.isfinite(D)):
        return np.nan, "na"
    if D[-1] >= 0:
        return float("inf"), "beyond"
    ok = [i for i in range(len(ns)) if D[i] >= 0]
    if not ok:
        return math.log2(ns[0]), "below"
    i = max(ok)
    x0, x1, y0, y1 = math.log2(ns[i]), math.log2(ns[i + 1]), D[i], D[i + 1]
    return x0 + (x1 - x0) * y0 / (y0 - y1), "in"


def observed_nstar(data, worlds, version: int = 2) -> tuple:
    ns, D = [], []
    for n in list(CAL_SIZES) + list(NEW_SIZES):
        per = []
        for w in worlds:
            if n <= 128:
                v = [argon(data, w, n, s, anchor="stored") for s in (0, 1, 2)]
                c = [comparator(data, w, n, s, version=version)[0] for s in (0, 1, 2)]
                v = [a - b for a, b in zip(v, c) if a is not None and b is not None]
            else:
                v = [d_cell(data, w, n, s, version) for s in (0, 1, 2)]
                v = [x for x in v if x is not None]
            per.append(np.mean(v) if v else np.nan)
        if all(np.isfinite(per)):
            ns.append(n)
            D.append(float(np.mean(per)))
    x, kind = crossing(ns, D)
    return ns, D, x, kind


def call_rows_matched(data) -> pd.DataFrame:
    """Argon's call log (reasoning and visible tokens, latency) matched to this study's main turn-based raw-coordinator
    episodes by (call seed, prompt tokens)."""
    from natureswarm.natureenv.common import stable_seed
    log = OUT / "argon_calls.jsonl"
    if not log.exists() or not len(data["tb"]):
        return pd.DataFrame()
    L = pd.DataFrame([json.loads(x) for x in log.read_text().splitlines() if x.strip()])
    L = L[~L.cached] if len(L) else L
    idx = {}
    for f in sorted((OUT / "span").glob(f"rescue/{ARGON}/*/*/s*.json")):
        r = json.loads(f.read_text())
        for c in r.get("calls") or []:
            seed = stable_seed(int(r["seed"]), c[2], c[1]) % (2 ** 31)
            idx[(seed, int(c[3]))] = (r["world"], int(r["n"]), r["design"], int(r["seed"]), c[2])
    keys = [idx.get((int(a), int(b))) for a, b in zip(L["seed"], L["prompt_tokens"])]
    L = L.assign(world=[k[0] if k else None for k in keys], n=[k[1] if k else None for k in keys],
                 design=[k[2] if k else None for k in keys], ep_seed=[k[3] if k else None for k in keys],
                 agent=[k[4] if k else None for k in keys])
    return L[L.world.notna()].copy()


def analyze(B: int = BOOT, write: bool = False, data=None, pj=None, results: Path = None) -> str:
    """The registered tests and tables (written before any main result was examined; prereg section 9, item 4)."""
    data = data or load_all()
    pj = pj or json.loads(PROJECTIONS.read_text())
    T = registered_tests(data, B)
    L = [HEAD, ""]
    L.append("Pre-registered in paper_nc/notes/prereg_frontier_span.md: registered in commit f745535 (2026-11-06, before "
             "any episode), amended by the coordinating session's design in A1 (59575ff, after the pilot and before any main "
             "episode: a US$270 cap, the scaled hierarchy, Mosaic with contact relay and fade 10 in the comparator, the span "
             "measure, P6 replaced and P7 added), with the law's projections for the amended comparator, P2's registered "
             "interval and the cap rule's step in P (cacd34f, before any test episode) and Argon's call speed in S "
             "(2847765, before any real-time episode). Code: rescueenv/frontier_span.py (the 256-, 512- and 1,024-drone "
             "layouts, the real-time span classes, the three-level coordinator, Mosaic with contact relay), "
             "scripts/nc_frontier_span_run.py (runner), scripts/nc_frontier_span.py (the law's projections, the cost "
             "projection and this analysis), tests/test_frontier_span.py; episodes, ledger and call logs in "
             "experiments/nc/frontier_span. Gemini 4 Argon on the Gemini API (gemini-4-argon; US$2 / US$10 per million "
             "input / output tokens; reply budget 32,768 tokens, the model's output limit; default reasoning; temperature "
             "0.7); threshold2 and both Mosaics with Gemini 2.5 Flash-Lite; the span worlds with districts of eight drones "
             "and the base network reaching every drone; seeds 0-2 except where the cap rule's step 5 cut a cell (Mosaic "
             "with network relay at 256 drones, the real-time arm's seed 2, the simple world's 1,024-drone seeds 1 and 2, "
             "the scaled hierarchy's seed 2 at 1,024 drones). D(N): Argon's flat (raw-report) coordinator minus the best "
             "decentralized design in the cell (the highest of threshold2, Mosaic with network relay where it ran and "
             "Mosaic with contact relay and fade 10, all with Gemini 2.5 Flash-Lite). The scaled hierarchy has two levels "
             "at 128 and 256 drones and three at 512 and 1,024 drones (complex world).")
    L.append("")
    body = []
    # registered tests
    body += ["### Pre-registered primary tests", "",
             "One-sided tests. (a) cluster bootstrap over world instances (seeds resampled within world type; "
             f"{B} resamples). (b) the span study's linear model, t reference (degrees of freedom: world instances minus "
             "world types). Holm within each method over P1-P7 (nine tests; P7 two-sided, p = twice the smaller one-sided "
             "p). Supported: both Holm-adjusted p values below 0.05. 'for / against': units in the predicted direction / "
             "against it (P7: positive / negative).", ""]
    body += tests_md(T)
    body += [""]
    # scores
    rows, fig = score_rows(data, min(B, 4000))
    body += ["### Fraction rescued by team size", "",
             "Mean over seeds 0-2 with the 95% cluster-bootstrap interval (n = cells); stored anchors at 8-128 drones "
             "(check A; the span study's Gemini 2.5 Flash-Lite designs).", ""]
    for w in ("simple", "complex"):
        body += [f"**{WL[w].capitalize()}**", ""]
        sizes = [8, 32, 64, 128, 256, 512, 1024]
        tr = []
        for ww, lab, by in rows:
            if ww != w:
                continue
            tr.append([lab] + [(civ(*by[n][:3], sign=lab.startswith("D(")) + (f" (n={by[n][3]})" if by[n][3] < 3 else ""))
                               if n in by else "-" for n in sizes])
        body += md_table(["design", "8", "32", "64", "128", "256", "512", "1,024"], tr) + [""]
    # law
    body += law_md(data, pj)
    # mechanism, cost, real time, limits, spend
    body += mechanism_md(data)
    sp_md, sp_fig = span_md(data)
    body += sp_md
    body += other_md(data, min(B, 4000))
    body += realtime_md(data, min(B, 4000))
    body += cost_md(data)
    body += ["### Figure and figure data", "",
             "paper_nc/figures/fig_frontier_span.pdf/png: fraction rescued against team size (left) and against span "
             "(right; one marker per size, the scaled hierarchy's points labelled with N), complex world (top) and simple "
             "world (bottom), for Argon's flat coordinator (check A at 8-64 drones, this study from 128), the scaled "
             "hierarchy, threshold2 and Mosaic with contact relay (Gemini 2.5 Flash-Lite); 95% cluster-bootstrap "
             "intervals. Threshold2 drones read no single drone's report (span 0) and appear only on the left. Data:", ""]
    if sp_fig:
        body += ["Score against span (the largest number of direct reports any single agent read or ordered; mean over "
                 "seeds):", ""]
        body += md_table(["world", "design", "N", "span", "levels", "fraction rescued", "cells"], sp_fig) + [""]
    body += md_table(["world", "series", "N", "mean", "lower", "upper", "cells"],
                     [[r[0], r[1], r[2], f3(r[3], False) if not r[1].startswith("D(") else f3(r[3]),
                       f3(r[4], not not r[1].startswith("D(")), f3(r[5], not not r[1].startswith("D(")), r[6]]
                      for r in fig]) + [""]
    summ = summary_md(T, data, pj)
    md = "\n".join(L + summ + [""] + body)
    if write:
        append(md, results)
        if results is None:
            figure(data)
    else:
        print(md)
    return md


def law_md(data, pj) -> list:
    E = law_eval(data, pj, 2) + law_eval(data, pj, 1)
    out = ["### The span law out of sample (secondary S1)", "",
           "Registered projections (fitted on Argon's stored 8-128 drones) against the observed D(N). Comparator 2 "
           "(amendment A1, primary): the best of threshold2, Mosaic (network) and Mosaic (contact, fade 10); its "
           "projections were written after the contact-Mosaic anchors at 8-128 drones and before any larger episode "
           "(amendment P). Comparator 1: the registration's (threshold2 and Mosaic (network)). Sharp interval with tau_s = "
           "0.0164, wide with tau_w = 0.0663 per doubling beyond 128 drones; persistence: D(n) = D(128).", ""]
    rows = []
    for e in E:
        rows.append([e["version"], e["worlds"], e["n"], f3(e["pred"]), f"[{f3(e['sharp'][0])}, {f3(e['sharp'][1])}]",
                     f"[{f3(e['wide'][0])}, {f3(e['wide'][1])}]", f3(e["obs"]), f3(e["err"]),
                     {True: "yes", False: "no", None: "-"}[e["in_sharp"]], {True: "yes", False: "no", None: "-"}[e["in_wide"]],
                     f3(e["pers_err"])])
    out += md_table(["comparator", "worlds", "N", "predicted D(N)", "sharp 95% interval", "wide 95% interval", "observed D(N)",
                     "error (observed - predicted)", "inside sharp", "inside wide", "error, persistence"], rows) + [""]
    nrows = []
    for worlds in (("complex",), ("simple",), ("simple", "complex")):
        ns, D, x, kind = observed_nstar(data, worlds, 2 if pj.get("laws_v2") else 1)
        Lw = (pj.get("laws_v2") or pj["laws"])[f"study|{'+'.join(worlds)}"]
        obs = {"in": f"{2 ** x:,.0f}" if np.isfinite(x) else "-", "beyond": "beyond 1,024", "below": "8 or fewer",
               "na": "-"}[kind]
        npt = Lw["nstar"]
        pt = (f"{npt['point']:,.0f}" if npt["kind"] == "in" else ("none (D rises)" if npt["kind"] in ("never", "below")
                                                                    and Lw["beta"] <= 0 else npt["kind"]))
        pi = npt["sharp"]["pi"]
        nrows.append(["+".join(worlds), ", ".join(f"{n}: {d:+.3f}" for n, d in zip(ns, D)), pt,
                      f"[{pi[0]:,.0f}, {'beyond any size' if not np.isfinite(pi[1]) else f'{pi[1]:,.0f}'}]", obs])
    out += ["Breakpoint N* (the breakpoint table's crossing rule over 8-1,024 drones) against the law's N*:", ""]
    out += md_table(["worlds", "D(N) by size", "N* predicted (law, 8-128)", "sharp 95% interval", "N* observed"], nrows)
    return out + [""]


def mechanism_md(data) -> list:
    out = ["### What the coordinator reads and writes (secondary S3)", "",
           "Gemini 4 Argon's raw-report coordinator, per coordinator call (mean over calls, then over seeds), as in the span "
           "study and check A: idle drones ordered, prompt tokens, output tokens (visible and reasoning), the shares of ordered "
           "drones with no valid order, a duplicate or a stale site order, order quality, the share sent to another district, "
           "calls cut off (MAX_TOKENS) or failed at the API's limits, latency; per episode the idle share. 128 drones: the "
           "Gemini API anchors where they ran (else check A).", ""]
    tb = data["tb"]
    st = data["strong"]
    rows = []
    for w in ("simple", "complex"):
        meas = [("idle drones ordered per call", "ready"), ("prompt tokens per call", "prompt"),
                ("output tokens per call (visible and reasoning)", "out"), ("no valid order (share)", "miss"),
                ("duplicate (share)", "dup"), ("stale (share)", "stale"), ("order quality", "quality"),
                ("to another district (share)", "far"), ("cut off or failed at the limit (share of calls)", "trunc"),
                ("latency per call, median (s)", "lat50"), ("latency per call, 90th percentile (s)", "lat90"),
                ("idle share (episode)", "idle")]
        cl = coord_calls(data)
        for lab, key in meas:
            vals = []
            for n in [8, 32, 64, 128, 256, 512, 1024]:
                per = []
                for s in (0, 1, 2):
                    src = "tb" if n >= 128 and len(tb) and len(tb[(tb.design == RAW) & (tb.model == ARGON) & (tb.world == w) & (tb.n == n) & (tb.seed == s)]) else "st"
                    if src == "tb":
                        E = tb[(tb.design == RAW) & (tb.model == ARGON) & (tb.world == w) & (tb.n == n) & (tb.seed == s)]
                        C = cl[(cl.world == w) & (cl.n == n) & (cl.seed == s)] if len(cl) else cl
                        raw = _episode_calls(OUT / "span", ARGON, w, n, s)
                    else:
                        E = st[(st.world == w) & (st.n == n) & (st.seed == s)]
                        C = data["strong_calls"]
                        C = C[(C.world == w) & (C.n == n) & (C.seed == s) & (C.agent == -1)] if len(C) else C
                        raw = _episode_calls(STORED_STRONG, STORED_ARGON, w, n, s)
                    if not len(E):
                        continue
                    per.append(_measure(key, E, C, raw))
                per = [p for p in per if p is not None and np.isfinite(p)]
                vals.append(np.mean(per) if per else np.nan)
            fmt = (lambda v: f"{v:.0f}") if key in ("prompt", "out") else ((lambda v: f"{v:.1f}") if key in ("ready", "lat50", "lat90") else (lambda v: f"{v:.3f}"))
            rows.append([w, lab] + [fmt(v) if np.isfinite(v) else "-" for v in vals])
    out += md_table(["world", "measure", "8", "32", "64", "128", "256", "512", "1,024"], rows) + [""]
    # order quality by prompt length
    cl = coord_calls(data)
    sc = data["strong_calls"]
    sc = sc[sc.agent == -1] if len(sc) else sc
    bins = [0, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 10 ** 9]
    brow = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        a = cl[(cl.prompt >= lo) & (cl.prompt < hi)] if len(cl) else cl
        b = sc[(sc.prompt >= lo) & (sc.prompt < hi)] if len(sc) else sc
        brow.append([f"{lo}-{hi if hi < 10 ** 9 else 'more'}", len(b), f"{b.quality.mean():.3f}" if len(b) else "-",
                     len(a), f"{a.quality.mean():.3f}" if len(a) else "-"])
    out += ["Order quality per call by prompt length:", ""]
    out += md_table(["prompt tokens", "calls, check A (8-128)", "order quality, check A", "calls, this study (128-1,024)",
                     "order quality, this study"], brow) + [""]
    # reasoning tokens from the call log
    M = call_rows_matched(data)
    if len(M):
        rr = []
        for (w, n), g in M[M.design == RAW].groupby(["world", "n"]):
            rr.append([w, int(n), len(g), f"{g.prompt_tokens.mean():.0f}", f"{g.reasoning_tokens.mean():.0f}",
                       f"{g.output_tokens.mean():.0f}", int(g.finish.isin(['MAX_TOKENS']).sum()),
                       int(g.finish.str.startswith('API_').sum()), f"{g.latency_s.median():.1f}",
                       f"{g.latency_s.quantile(0.9):.1f}", f"{g.latency_s.max():.1f}"])
        out += ["Reasoning and visible output tokens per call (call log of the uncached Gemini 4 Argon raw-coordinator calls "
                "of the main stage):", ""]
        out += md_table(["world", "N", "calls", "prompt tokens per call", "reasoning tokens per call",
                         "visible output tokens per call", "cut off", "failed at the limit", "latency median (s)",
                         "latency 90th percentile (s)", "latency max (s)"], rr) + [""]
    # prompt exponent (M1)
    ex = []
    for w in ("simple", "complex"):
        for s in (0, 1, 2):
            pts = [(n, v) for n in SERIES_SIZES for v in [_prompt_mean(data, w, n, s)] if v]
            if len(pts) >= 3:
                ex.append(np.polyfit(np.log2([p[0] for p in pts]), np.log2([p[1] for p in pts]), 1)[0])
    if ex:
        out += [f"M1 (descriptive): exponent in N of Argon's prompt tokens per call over 128-1,024 drones, mean over "
                f"{len(ex)} series: {np.mean(ex):.3f} (predicted at least 0.7: {'held' if np.mean(ex) >= 0.7 else 'did not hold'}).", ""]
    return out


def other_md(data, B) -> list:
    """S2 and S5: the two-level coordinator, Mosaic against threshold2, the 128-drone provider comparison, calls failed at
    the API's limits."""
    out = ["### Further comparisons (secondary S2, S5)", ""]
    rows = []
    for w in ("complex", "simple"):
        for n in SERIES_SIZES:
            vals = {}
            for lab, fn in (("scaled minus flat coordinator", lambda s: _diff(scaled(data, w, n, s), tb_raw(data, w, n, s))),
                            ("scaled minus comparator", lambda s: _diff(scaled(data, w, n, s), comparator(data, w, n, s)[0]))):
                v = {(w, s): fn(s) for s in (0, 1, 2)}
                vals[lab] = mean_ci_cells({k: x for k, x in v.items() if x is not None}, B)
            tb = data["tb"]
            H = tb[(tb.design == scaled_design(n)) & (tb.model == ARGON) & (tb.world == w) & (tb.n == n)] if len(tb) else tb
            if not len(H):
                continue
            rows.append([w, n, scaled_design(n), 2 if n <= 256 else 3, len(H)] + [civ(*vals[k][:3]) for k in vals]
                        + [f"{H.calls.mean():.0f}", f"{H.in_group.mean():.0f}", f"{H.in_coord.mean():.0f}",
                           f"{H.trunc_coord.mean():.3f}"])
    if rows:
        out += ["The scaled hierarchy of Gemini 4 Argon (amendment A1): two levels at 128 and 256 drones (group coordinators "
                "per district and a top coordinator), three levels at 512 and 1,024 (group coordinators, cluster "
                "coordinators per 4 x 2 districts and a top coordinator); 'top' prompt tokens: the top coordinator's "
                "calls (two levels) or the top and cluster calls (three levels):", ""]
        out += md_table(["world", "N", "design", "levels", "episodes", "scaled minus flat coordinator",
                         "scaled minus comparator", "calls per episode", "group prompt tokens per call",
                         "top / cluster prompt tokens per call", "cut off (share)"], rows) + [""]
    rows = []
    for w in ("simple", "complex"):
        for lab, fn in (("Mosaic (network) minus threshold2, 256 drones", lambda s: _diff(score(data["tb"], MOS, CHEAP, w, 256, s),
                                                                                           score(data["tb"], THR, CHEAP, w, 256, s))),
                        ("Mosaic (contact, fade 10) minus threshold2, 256 drones", lambda s: _diff(score(data["tb"], MCF, CHEAP, w, 256, s),
                                                                                                    score(data["tb"], THR, CHEAP, w, 256, s))),
                        ("Mosaic (contact, fade 10) minus threshold2, 1,024 drones", lambda s: _diff(score(data["tb"], MCF, CHEAP, w, 1024, s),
                                                                                                      score(data["tb"], THR, CHEAP, w, 1024, s)))):
            v = {(w, s): fn(s) for s in (0, 1, 2)}
            v = {k: x for k, x in v.items() if x is not None}
            if v:
                m = mean_ci_cells(v, B)
                rows.append([w, lab, civ(*m[:3]), m[3]])
    if rows:
        out += ["The decentralized comparators against each other (Gemini 2.5 Flash-Lite):", ""]
        out += md_table(["world", "comparison", "mean [95% CI]", "cells"], rows) + [""]
    rows = []
    for w in ("simple", "complex"):
        v = {(w, s): _diff(score(data["tb"], RAW, ARGON, w, 128, s), score(data["strong"], RAW, STORED_ARGON, w, 128, s))
             for s in (0, 1, 2)}
        v = {k: x for k, x in v.items() if x is not None}
        if not v:
            continue
        m = mean_ci_cells(v, B)
        tb, st = data["tb"], data["strong"]
        a = tb[(tb.design == RAW) & (tb.model == ARGON) & (tb.world == w) & (tb.n == 128)]
        b = st[(st.world == w) & (st.n == 128)]
        rows.append([w, m[3], civ(*m[:3]), f"{a.in_coord.mean():.0f} / {b.in_coord.mean():.0f}",
                     f"{a.out_coord.mean():.0f} / {b.out_coord.mean():.0f}", f"{a.quality.mean():.3f} / {b.quality.mean():.3f}"])
    if rows:
        out += ["Exploratory provider comparison at 128 drones (the Gemini API anchors of this study against check A's "
                "OpenRouter episodes of the same cells; reply budget 32,768 here, the span rule there):", ""]
        out += md_table(["world", "cells", "Gemini API minus OpenRouter, fraction rescued", "prompt tokens per call",
                         "output tokens per call", "order quality"], rows) + [""]
    best = {}
    for w in ("simple", "complex"):
        for n in (8, 32, 64, 128, 256, 512, 1024):
            for s in (0, 1, 2):
                b = comparator(data, w, n, s)[1]
                if b:
                    best.setdefault((w, n), []).append(b)
    if best:
        out += ["Which design is the comparator (the best decentralized design) per cell, by world and size:", ""]
        out += md_table(["world", "N", "cells: best design"], [[w, n, "; ".join(f"{k} {v.count(k)}" for k in sorted(set(v)))]
                                                              for (w, n), v in sorted(best.items())]) + [""]
    fl = OUT / "argon_failures.jsonl"
    nf = len(fl.read_text().splitlines()) if fl.exists() else 0
    out += [f"Calls failed at the API's limits (section 4.3 of the pre-registration; experiments/nc/frontier_span/"
            f"argon_failures.jsonl, pilot included): {nf}.", ""]
    return out


SPANMETER = "spanmeter"
DLAB = {RAW: "flat coordinator", TWO: "two-level coordinator", THREE: "three-level coordinator", THR: "threshold2",
        MOS: "Mosaic (network)", MCF: "Mosaic (contact, fade 10)"}


def span_rows(data) -> list:
    """Per (mode, world, design, model, N): seeds, levels, and per kind of agent the largest number of direct reports
    read in one prompt and of orders written in one call, the calls and prompt tokens per call (from the span meter's
    sidecars, experiments/nc/frontier_span/spanmeter); span = the largest of these over the kinds."""
    root = OUT / SPANMETER / "main"
    by = {}
    for f in sorted(root.glob("*/*/*/*/s*.json")):
        mode, model, cell, design = f.parts[-5], f.parts[-4], f.parts[-3], f.parts[-2]
        w, n = cell.rsplit("-", 1)
        by.setdefault((mode, w, design, model, int(n)), []).append(json.loads(f.read_text()))
    rows = []
    for (mode, w, design, model, n), recs in sorted(by.items()):
        kinds = sorted({k for r in recs for k in r["by_kind"]})
        per = {}
        for k in kinds:
            bs = [r["by_kind"][k] for r in recs if k in r["by_kind"]]
            per[k] = {"reports": max(b["max_reports"] for b in bs), "orders": max(b["max_orders"] for b in bs),
                      "calls": float(np.mean([b["calls"] for b in bs])),
                      "prompt": float(np.mean([b["prompt_tokens"] / max(1, b["calls"]) for b in bs]))}
        span = max(max(v["reports"], v["orders"]) for v in per.values()) if per else 0
        sc = [score(data["rt" if mode == "rt" else "tb"], design, model, w, n, ss) for ss in (0, 1, 2)]
        sc = [x for x in sc if x is not None]
        rows.append({"mode": mode, "world": w, "design": design, "model": model, "n": n, "seeds": len(recs),
                     "levels": recs[0].get("depth", 0), "per": per, "span": span,
                     "score": float(np.mean(sc)) if sc else np.nan})
    return rows


def span_md(data) -> tuple:
    rows = span_rows(data)
    out = ["### Span: direct reports read and orders written per agent (amendment A1)", "",
           "Per arm and size (mean over seeds of the per-episode values; maxima over the episode's calls): for each kind "
           "of agent the largest number of direct reports read in one prompt (lines for single drones, groups or "
           "clusters) and of orders written in one call; the span is the largest of these over the kinds of agent; "
           "prompt tokens per call by kind. Threshold2 drones read their district base's aggregate stimuli and no single "
           "drone's report. Stored episodes (8-128 drones) have no span-meter record: there the flat coordinator reads "
           "every drone (span N) and Mosaic (network) every other drone (N - 1).", ""]
    tr, fig = [], []
    for r in rows:
        kinds = "; ".join(f"{k}: reads {v['reports']}, orders {v['orders']}, {v['calls']:.0f} calls, "
                          f"{v['prompt']:.0f} prompt tokens per call" for k, v in sorted(r["per"].items()))
        lab = DLAB.get(r["design"], r["design"]) + (" (real time)" if r["mode"] == "rt" else "")
        tr.append([r["world"], lab, r["model"], r["n"], r["seeds"], r["levels"] or "-", r["span"], kinds,
                   f3(r["score"], False)])
        fig.append([r["world"], lab, r["n"], r["span"], r["levels"] or "-", f3(r["score"], False), r["seeds"]])
    if tr:
        out += md_table(["world", "design", "model", "N", "seeds", "levels", "span", "per kind of agent",
                         "fraction rescued"], tr) + [""]
    else:
        out += ["No span-meter record yet.", ""]
    return out, fig


FIG = fig_out() / "fig_frontier_span"
SERIES = [("flat coordinator (Argon)", "#2a78d6", "o"), ("scaled hierarchy (Argon)", "#eb6834", "s"),
          ("threshold2 (Flash-Lite)", "#1baf7a", "^"), ("Mosaic, contact relay (Flash-Lite)", "#eda100", "D")]


def figure(data, path: Path = FIG, B: int = 2000):
    """Fraction rescued against team size (left) and against span (right; the largest number of direct reports any
    single agent read or ordered), complex world (top) and simple world (bottom); 95% cluster-bootstrap intervals.
    Threshold2 drones read no single drone's report (span 0) and appear only on the left.
    v36 (figure clarity): house style (scripts/nature_style.py), panel letters, titles that state the finding, one
    key below the four panels that names each design and the model that ran it, the bars and the right panels'
    marks; the direct labels that repeated the key were removed. Plotted values unchanged."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nature_style as ns
    ns.apply()
    spans = {(r["world"], r["design"], r["n"]): r["span"] for r in span_rows(data) if r["mode"] == "tb"}
    fns = {
        SERIES[0][0]: (lambda w, n, s: argon(data, w, n, s, anchor="stored") if n < 128 else tb_raw(data, w, n, s),
                       lambda w, n: spans.get((w, RAW, n), n)),
        SERIES[1][0]: (lambda w, n, s: scaled(data, w, n, s) if n >= 128 else None,
                       lambda w, n: spans.get((w, scaled_design(n), n))),
        SERIES[2][0]: (lambda w, n, s: score(data["span"] if n <= 128 else data["tb"], THR, CHEAP, w, n, s),
                       lambda w, n: None),
        SERIES[3][0]: (lambda w, n, s: score(data["tb"], MCF, CHEAP, w, n, s), lambda w, n: spans.get((w, MCF, n))),
    }
    dark = ns.MODEL_RAMP["Gemini 4 Argon"]
    STY = {SERIES[0][0]: (dark, "*", 4.6, "Flat coordinator, Gemini 4 Argon"),
           SERIES[1][0]: (ns.COL["two-level coordinator"], "s", 3.0, "Scaled hierarchy, Gemini 4 Argon"),
           SERIES[2][0]: (ns.COL["threshold"], "^", 3.0, "Response threshold, Gemini 2.5 Flash-Lite"),
           SERIES[3][0]: (ns.COL["Mosaic"], "D", 2.7, "Neighbour-only Mosaic, Gemini 2.5 Flash-Lite")}
    W, H = 150.0, 128.0
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))

    def add(x0, y0, w, h):
        return fig.add_axes([x0 / W, y0 / H, w / W, h / H])

    axes = [[add(13.0, 78.0, 60.0, 38.0), add(86.0, 78.0, 60.0, 38.0)],
            [add(13.0, 24.0, 60.0, 38.0), add(86.0, 24.0, 60.0, 38.0)]]
    for i, w in enumerate(("complex", "simple")):
        for lab, _, _ in SERIES:
            col, mk, ms, _ = STY[lab]
            sc_fn, sp_fn = fns[lab]
            pts = []
            for n in (8, 32, 64, 128, 256, 512, 1024):
                v = {(w, s): sc_fn(w, n, s) for s in (0, 1, 2)}
                v = {k: x for k, x in v.items() if x is not None}
                if v:
                    m, lo, hi, k = mean_ci_cells(v, B)
                    pts.append((n, m, lo, hi, sp_fn(w, n)))
            if not pts:
                continue
            for j, xkey in enumerate((0, 4)):
                q = [p for p in pts if p[xkey] is not None and p[xkey] >= 1]
                if not q:
                    continue
                ax = axes[i][j]
                xs = [p[xkey] for p in q]
                for x, p in zip(xs, q):
                    ax.plot([x, x], [100 * p[2], 100 * p[3]], color=col, lw=0.7, solid_capstyle="butt", zorder=2)
                if j == 0:
                    ax.plot(xs, [100 * p[1] for p in q], color=col, lw=0.9, zorder=3)
                ax.plot(xs, [100 * p[1] for p in q], lw=0, marker=mk, ms=ms, color=col, mec="white", mew=0.35,
                        zorder=4)
                if j == 1 and lab == SERIES[1][0]:     # the span axis: the hierarchy's points with their team size
                    for p in q:      # two sizes can share a span: the higher label above, the lower below
                        same = [o for o in q if o[4] == p[4] and o is not p]
                        below = any(o[1] > p[1] for o in same)
                        ax.annotate(f"{p[0]:,}", (p[4], 100 * p[1]), xytext=(3.0, -4.5 if below else 3.5),
                                    textcoords="offset points", fontsize=5.5, color=ns.INK2, va="center")
        for j in range(2):
            ax = axes[i][j]
            ns.log2_axis(ax, [8, 16, 32, 64, 128, 256, 512, 1024], ["8", "16", "32", "64", "128", "256", "512",
                                                                     "1,024"], lim=(6.5, 1300))
            ax.set_xlabel("Team size (drones)" if j == 0 else
                          "Span: most direct reports one agent read or ordered", labelpad=1.5)
            ax.set_ylabel("Victims rescued (%)" if j == 0 else "", labelpad=2)
        lo = min(min(axes[i][0].get_ylim()), min(axes[i][1].get_ylim()))
        hi = max(max(axes[i][0].get_ylim()), max(axes[i][1].get_ylim()))
        for j in range(2):
            axes[i][j].set_ylim(lo, hi)
    titles = [["Complex world: the flat coordinator led local rules at\nevery size, and the scaled hierarchy led it",
               "Complex world: the hierarchy kept every span at 32 or\nfewer and scored above the large flat teams"],
              ["Simple world: from 32 drones on the designs lay close\ntogether, the hierarchy highest where it ran",
               "Simple world: the same spans, scores close together"]]
    for i in range(2):
        for j in range(2):
            ax = axes[i][j]
            ax.text(-0.17 if j == 0 else -0.10, 1.04, "abcd"[2 * i + j], transform=ax.transAxes, fontsize=8,
                    fontweight="bold", va="bottom", ha="left")
            ax.text(-0.07 if j == 0 else 0.0, 1.04, titles[i][j], transform=ax.transAxes, fontsize=6.5, va="bottom",
                    ha="left", linespacing=1.15)
    # one key for all four panels (axes in millimetres, y down)
    kx = add(13.0, 0.5, 133.0, 11.5)
    kx.set_xlim(0, 133.0)
    kx.set_ylim(11.5, 0)
    kx.axis("off")
    dy = 3.0
    for r, lab in enumerate(s[0] for s in SERIES):
        col, mk, ms, name = STY[lab]
        x, y = (0.0, 0.8 + r * dy) if r < 2 else (0.0, 0.8 + r * dy)
        kx.plot([x + 0.4, x + 5.6], [y, y], color=col, lw=0.9)
        kx.plot([x + 3.0, x + 3.0], [y - 1.1, y + 1.1], color=col, lw=0.7)
        kx.plot([x + 3.0], [y], marker=mk, ms=ms, color=col, mec="white", mew=0.35)
        kx.text(x + 7.0, y, name, fontsize=6, va="center")
    xb = 62.0
    # v36 model check: the third line was clipped at the right edge; the fewer-seed cells are named
    notes = ["Marks, means over seeds 0 to 2, fewer in some cells; bars, 95% intervals",
             "a, c: lines join one design's sizes. b, d: one unjoined mark per team size;",
             "flat coordinator: span = team size; numbers beside hierarchy marks, team size;",
             "response-threshold drones read no drone's report (span 0): not drawn in b, d"]
    for r, t in enumerate(notes):
        kx.text(xb, 0.8 + r * dy, t, fontsize=6, va="center")
    ns.lint(fig)
    path.parent.mkdir(parents=True, exist_ok=True)
    ns.save(fig, path.name, outdir=path.parent, tight=False)


def _diff(a, b):
    return None if a is None or b is None else a - b


def _prompt_mean(data, w, n, s):
    tb = data["tb"]
    v = tb[(tb.design == RAW) & (tb.model == ARGON) & (tb.world == w) & (tb.n == n) & (tb.seed == s)] if len(tb) else tb
    if not len(v) and n == 128:
        st = data["strong"]
        v = st[(st.world == w) & (st.n == n) & (st.seed == s)]
    return float(v.in_coord.iloc[0]) if len(v) and np.isfinite(v.in_coord.iloc[0]) else None


def _episode_calls(root: Path, model: str, w, n, s) -> list:
    p = root / "rescue" / model.replace("/", "_") / f"{w}-{n}" / RAW / f"s{s}.json"
    if not p.exists():
        return []
    return [c for c in json.loads(p.read_text()).get("calls") or [] if c[2] == -1]


def _measure(key, E, C, raw):
    e = E.iloc[0]
    if key == "idle":
        return float(e.idle)
    if key == "trunc":
        return float(np.mean([str(c[5]) in ("MAX_TOKENS", "length") or str(c[5]).startswith("API_") for c in raw])) if raw else None
    if key in ("lat50", "lat90"):
        lat = [c[7] for c in raw if not c[6]]
        return float(np.percentile(lat, 50 if key == "lat50" else 90)) if lat else None
    if not len(C):
        return None
    if key == "miss":
        return float((C.missing / C.ready).mean())
    if key in ("dup", "stale", "far"):
        return float((C[key] / C.ready).mean())
    return float(C[key].mean())


def realtime_md(data, B) -> list:
    rt = data["rt"]
    out = ["### Real time (secondary S4)", ""]
    if not len(rt):
        return out + ["No real-time episode ran.", ""]
    sp = json.loads((OUT / "argon_speed.json").read_text()) if (OUT / "argon_speed.json").exists() else None
    if sp:
        out += [f"Argon's call speed (registered rule, {sp['calls']} uncached calls; prompts {sp['prompt_range'][0]:,.0f}-"
                f"{sp['prompt_range'][1]:,.0f} tokens): overhead {sp['overhead']:.2f} s, prefill "
                f"{sp['prefill']:,.0f} tokens/s ({'measured' if sp['prefill_measured'] else 'the common value'}), decode "
                f"{sp['decode']:.1f} tokens/s; Gemini 2.5 Flash-Lite 0.47 s, 18,300 and 324 tokens/s; ticks of 10 s; latency "
                "only (the base network reaches every drone).", ""]
    rows = []
    for n in RT_SIZES:
        def m(fn):
            v = [fn(s) for s in (0, 1, 2)]
            v = [x for x in v if x is not None]
            return (np.mean(v), len(v)) if v else (np.nan, 0)
        ra, k = m(lambda s: rt_val(data, RAW, ARGON, "simple", n, s))
        a, _ = m(lambda s: tb_raw(data, "simple", n, s))
        rtt, _ = m(lambda s: rt_val(data, THR, CHEAP, "simple", n, s))
        t, _ = m(lambda s: score(data["span"] if n <= 128 else data["tb"], THR, CHEAP, "simple", n, s))
        ws, _ = m(lambda s: rt_val(data, RAW, ARGON, "simple", n, s, "wait_share"))
        wt, _ = m(lambda s: rt_val(data, THR, CHEAP, "simple", n, s, "wait_share"))
        idle_tb, _ = m(lambda s: _idle_tb(data, n, s))
        cyc, _ = m(lambda s: rt_val(data, RAW, ARGON, "simple", n, s, "coord_cycles"))
        tks, _ = m(lambda s: rt_val(data, RAW, ARGON, "simple", n, s, "coord_ticks"))
        stale, _ = m(lambda s: rt_val(data, RAW, ARGON, "simple", n, s, "orders_stale"))
        appl, _ = m(lambda s: rt_val(data, RAW, ARGON, "simple", n, s, "orders_applied"))
        fa, _ = m(lambda s: rt_val(data, RAW, ARGON, "simple", n, s, "first_action"))
        rows.append([n, k, f3(ra, False), f3(a, False), f3(rtt, False), f3(t, False), f3(ra - rtt), f3(a - t),
                     f3(ws, False), f3(idle_tb, False), f3(wt, False), f"{cyc:.1f}" if np.isfinite(cyc) else "-",
                     f"{tks / cyc:.2f}" if np.isfinite(tks) and cyc else "-",
                     f"{stale / max(1, stale + appl):.3f}" if np.isfinite(stale) else "-", f"{fa:.2f}" if np.isfinite(fa) else "-"])
    out += ["Simple world, mean over seeds: fraction rescued in real time (RT) and turn-based (TB), the coordinator's lead "
            "over threshold2 in each mode, the waiting share (real time) and the idle share (turn-based), the coordinator's "
            "calls per episode, ticks per call, the share of its orders that arrived stale, and the mean tick of a drone's "
            "first action.", ""]
    out += md_table(["N", "seeds", "Argon RT", "Argon TB", "threshold2 RT", "threshold2 TB", "lead RT", "lead TB",
                     "waiting share, Argon RT", "idle share, Argon TB", "waiting share, threshold2 RT",
                     "coordinator calls (RT)", "ticks per call", "stale orders (share)", "first action (tick)"], rows)
    return out + [""]


def _idle_tb(data, n, s):
    tb = data["tb"]
    v = tb[(tb.design == RAW) & (tb.model == ARGON) & (tb.world == "simple") & (tb.n == n) & (tb.seed == s)] if len(tb) else tb
    if not len(v) and n == 128:
        st = data["strong"]
        v = st[(st.world == "simple") & (st.n == n) & (st.seed == s)]
    return float(v.idle.iloc[0]) if len(v) else None


def cost_md(data) -> list:
    R = _run()
    rows = R.ledger_rows()
    out = ["### Tokens, cost and spend (secondary S5)", ""]
    ep = [r for r in rows if r.get("row") == "episode"]
    by = {}
    for r in ep:
        k = (r["stage"], r["arm"], r["world"], r["n"])
        by.setdefault(k, []).append(r)
    tr = []
    for k in sorted(by, key=lambda k: (k[0] != "main", k[1], k[2], k[3])):
        g = by[k]
        tr.append([k[0], k[1], k[2], k[3], len(g), f"{np.mean([x['calls'] for x in g]):.0f}",
                   f"{np.mean([x['prompt_tokens'] for x in g]):,.0f}", f"{np.mean([x['output_tokens'] for x in g]):,.0f}",
                   f"{np.mean([x['list_usd'] for x in g]):.3f}", f"{np.sum([x['api_usd'] for x in g]):.3f}",
                   f"{np.mean([x['wall_s'] or 0 for x in g]):.0f}", sum(x.get("truncated", 0) for x in g),
                   sum(x.get("api_failures", 0) for x in g)])
    out += ["Per episode (mean over the episodes of the cell; list price at US$2 / US$10 per million for Gemini 4 Argon, "
            "US$0.10 / US$0.40 for Gemini 2.5 Flash-Lite; API spend = uncached calls; pilot episodes are on seed 7 and "
            "excluded from every test):", ""]
    out += md_table(["stage", "arm", "world", "N", "episodes", "calls", "input tokens", "output tokens", "list price (US$)",
                     "API spend, total (US$)", "wall time (s)", "cut off", "failed at the limit"], tr) + [""]
    chk = [r for r in rows if r.get("row") == "check"]
    if chk:
        out += ["Engineering calls (Gemini 4 Argon on the Gemini API, streamed; no cache):", ""]
        out += md_table(["prompt", "N", "tick", "idle", "prompt tokens", "reasoning tokens", "visible output tokens",
                         "finish", "orders read", "time to first chunk (s)", "total (s)", "US$"],
                        [[r.get("source", r.get("what", "")), r.get("n", "-"), r.get("tick", "-"), r.get("idle", "-"),
                          r.get("prompt_tokens"), r.get("reasoning_tokens"), r.get("output_tokens"), r.get("finish"),
                          r.get("orders_read", "-"), r.get("ttft_s", "-"), r.get("latency_s"), f"{r['api_usd']:.4f}"]
                         for r in chk]) + [""]
    tot = R.ledger_total()
    st = {}
    for r in ep:
        st.setdefault((r["stage"], r["arm"]), [0, 0.0, 0.0])
        st[(r["stage"], r["arm"])][0] += 1
        st[(r["stage"], r["arm"])][1] += r["api_usd"]
        st[(r["stage"], r["arm"])][2] += r["list_usd"]
    srows = [["engineering", "-", len(chk), f"{sum(r['api_usd'] for r in chk):.3f}", f"{sum(r['api_usd'] for r in chk):.3f}"]]
    srows += [[k[0], k[1], v[0], f"{v[1]:.3f}", f"{v[2]:.3f}"] for k, v in sorted(st.items())]
    out += ["Spend ledger (experiments/nc/frontier_span/spend.jsonl):", ""]
    out += md_table(["stage", "arm", "rows", "API spend (US$)", "list price (US$)"], srows)
    out += ["", f"Total spend (ledger rule: engineering rows plus each process's latest client total): US${tot:.2f} of the "
            f"US${R.HARD_CAP:.0f} cap.", ""]
    return out


def summary_md(T, data, pj) -> list:
    out = ["### Summary", ""]
    parts = []
    for t in T:
        r = t["r"]
        if r is None:
            parts.append(f"{t['test']} not testable" + (f" (one {t['unit'][:-1]}: {f3(t['single'])})"
                                                        if t.get("single") is not None else ""))
            continue
        parts.append(f"{t['test']} {civ(r['est'], r['lo'], r['hi'])}, {t['verdict']} (Holm p(a) {pf(t['holm_a'])}, "
                     f"p(b) {pf(t['holm_b'])})")
    E = {(e["worlds"], e["n"]): e for e in (law_eval(data, pj, 2) or law_eval(data, pj, 1))}
    e = E.get(("complex", 1024))
    law = ""
    if e and np.isfinite(e["obs"]):
        law = (f" The law projected D(1,024) = {f3(e['pred'])} in the complex world (sharp interval "
               f"[{f3(e['sharp'][0])}, {f3(e['sharp'][1])}]); observed {f3(e['obs'])} "
               f"({'inside' if e['in_sharp'] else 'outside'} the sharp interval).")
    out.append("Registered tests: " + "; ".join(parts) + "." + law)
    out += ["", "Interpretation fixed in advance (pre-registration section 8): " + " ".join(interpret(T, data, pj))]
    return out


def interpret(T, data, pj) -> list:
    v = {t["test"]: t["verdict"] for t in T}
    ok = {k: x == "supported" for k, x in v.items()}
    out = []
    if v.get("P1") == "not testable" or v.get("P2") == "not testable":
        out.append("P1 or P2 could not be tested.")
    elif ok["P1"] and ok["P2"]:
        out.append("In the complex world the frontier centre's lead shrank with the team and it fell behind the best "
                   "decentralized design by 1,024 drones: its span of control ends within this range.")
    elif ok["P1"]:
        out.append("In the complex world the lead shrank with the team, but the centre was not shown to be behind at 1,024 "
                   "drones: its span had not ended at 1,024 drones.")
    else:
        out.append("In the complex world there was no evidence that the lead shrank over 128-1,024 drones: within this "
                   "range the frontier centre showed no end of its span in turn-based time.")
    if v.get("P3") != "not testable":
        out.append("In the simple world the centre stayed ahead at 1,024 drones, as the law predicted." if ok["P3"] else
                   "In the simple world the centre was not shown to stay ahead at 1,024 drones, against the law's "
                   "prediction.")
    if ok.get("P4a") and ok.get("P4b"):
        out.append("The ingredients of the decline (worse orders at longer prompts, more writing per call) persisted in "
                   "the frontier model.")
    else:
        out.append(f"Mechanism: P4a {v.get('P4a')}, P4b {v.get('P4b')}.")
    if ok.get("P5a") and ok.get("P5b"):
        out.append("In real time the centre's drones waited longer as the team grew and its lead eroded: the latency of a "
                   "single centre is a limit that model quality did not remove.")
    elif ok.get("P5a"):
        out.append("In real time waiting grew with the team but did not cost a detectable part of the lead by 512 drones.")
    else:
        out.append(f"Real time: P5a {v.get('P5a')}, P5b {v.get('P5b')}.")
    out.append("The scaled hierarchy, whose depth grows with the team, declined less per doubling than the flat centre: "
               "deepening the hierarchy extends the frontier centre's span (Graicunas's expectation)." if ok.get("P6")
               else f"P6 {v.get('P6')}: no evidence that the scaled hierarchy declines less than the flat centre.")
    p7 = v.get("P7", "not testable")
    out.append({"positive (both tests)": "At 1,024 drones the scaled hierarchy was ahead of the best decentralized design: "
                                          "with bounded spans a frontier hierarchy keeps a central advantage at this size.",
                "negative (both tests)": "At 1,024 drones the scaled hierarchy was behind the best decentralized design: even "
                                          "with every span bounded, central coordination lost at this size, so the limit is "
                                          "not the span of a single coordinator alone.",
                }.get(p7, f"P7 {p7}: under the registered rule (a sign needs both tests after Holm) no sign is "
                          "established for the scaled hierarchy against the best decentralized design at 1,024 drones."))
    lim = 0
    fl = OUT / "argon_failures.jsonl"
    if fl.exists():
        lim = sum(1 for x in fl.read_text().splitlines() if x.strip())
    calls = [c for w in ("simple", "complex") for s in (0, 1, 2) for c in _episode_calls(OUT / "span", ARGON, w, 1024, s)]
    bad = sum(1 for c in calls if str(c[5]) in ("MAX_TOKENS", "length") or str(c[5]).startswith("API_"))
    if calls:
        share = bad / len(calls)
        out.append(f"At 1,024 drones {bad} of {len(calls)} coordinator calls ({share:.1%}) were cut off or failed at the "
                   "API's limits (M2: below 5%" + (", held)." if share < 0.05 else "; not held: the API's limits end the "
                                                   "span there, whatever the scores)."))
    out.append(f"Calls failed at the API's limits, all stages: {lim}.")
    return out


def append(md: str, results: Path = None):
    path = results or RESULTS
    text = path.read_text()                                  # re-read just before appending (append only)
    if HEAD + "\n" in text:
        raise SystemExit(f"{HEAD} is already in {path}")
    path.write_text(text.rstrip("\n") + "\n\n" + md.rstrip("\n") + "\n")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["law", "law2", "cost", "analyze"])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--boot", type=int, default=BOOT)
    a = ap.parse_args()
    if a.cmd == "law":
        p = projections(B=a.boot)
        print("\n".join(fmt_law(p)))
        print("Argon's own slope per doubling (8-128):", {w: round(v["slope_mean"], 4) for w, v in p["argon_trend"].items()})
        if a.write:
            if PROJECTIONS.exists():
                raise SystemExit(f"{PROJECTIONS} exists (the law's projections are written once)")
            PROJECTIONS.parent.mkdir(parents=True, exist_ok=True)
            PROJECTIONS.write_text(json.dumps(p, indent=1, default=float))
        return
    if a.cmd == "law2":
        p = projections(B=a.boot, version=2)
        print("\n".join(fmt_law(p)))
        miss = [k for k, v in cur_stored(load_all(), version=2).items()]
        print(f"calibration cells with the amended comparator: {len(miss)} of 24")
        if a.write:
            pj = json.loads(PROJECTIONS.read_text())
            if "laws_v2" in pj:
                raise SystemExit("laws_v2 already written (once)")
            if len(miss) != 24:
                raise SystemExit("the contact-Mosaic anchors are not complete")
            pj["laws_v2"] = p["laws"]
            pj["laws_v2_made"] = p["made"]
            PROJECTIONS.write_text(json.dumps(pj, indent=1, default=float))
        return
    if a.cmd == "cost":
        c = cost_projection(write=a.write)
        print(json.dumps({k: v for k, v in c.items() if k != "per_episode"}, indent=1, default=float))
        return
    analyze(B=a.boot, write=a.write)


if __name__ == "__main__":
    main()
