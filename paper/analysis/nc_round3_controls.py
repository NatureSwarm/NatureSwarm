#!/usr/bin/env python3
"""Round-3 controls (exploratory, post hoc): four small experiments asked for by the third round of review
(registrations/reviews_round3/synthesis.md, actions 3, 4 and 5). None of them was pre-registered.

C1  observable router in RescueEnv (rescueenv/router_obs.py, 'router-obs'): each drone switches to the roost on its
    own after k = 6 ticks without a message from the base, instead of the frozen router reading the failure schedule
    and switching every drone at once. Router held-out RescueEnv cells: four models, seeds 3-5; rescue-basefail and
    rescue-blackout (the request), and rescue-clustered and rescue-misinfo (added: false switches where the base works).
C2  veto-only control in NatureEnv (natureenv/router_veto.py, 'veto-only'): the coordinator with router-v2's quorum
    veto and no switching, on the seven nest-site missions of the router's held-out cells.
C3  RescueEnv fixed designs (ant2, threshold2, slime2) and their originals with gpt-oss 20B and Gemma 3 12B on seeds
    3-5, which neither the audit nor development saw (stored episodes reused where they exist).
C4  the RescueEnv board (rescueenv/realtime.py with Constraints IDEAL: the standard mission) on the four RescueEnv
    missions and held-out cells of the roost confirmation.

  python3 scripts/nc_round3_controls.py plan
  python3 scripts/nc_round3_controls.py calibrate                    # zero-cost replay of development episodes (C1 k)
  python3 scripts/nc_round3_controls.py run --exp c1 --pilot          # one episode
  python3 scripts/nc_round3_controls.py run --exp c1 [--cap 8.0]
  python3 scripts/nc_round3_controls.py analyze                       # writes experiments/nc/round3_controls/section.md
  python3 scripts/nc_round3_controls.py write                         # appends that section to experiments/RESULTS_NC.md

Episodes: experiments/nc/round3_controls/<c1_obs_router|c2_veto|c3_fixes|c4_board>/<model>/<mission>/<org>/s<seed>.json
(the format of the standard runners; an existing file is never rerun). Runner logs and the spend ledger are in
experiments/nc/round3_controls.
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import os
import random
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from glob import glob
from pathlib import Path

ROOT = paper_root()
os.chdir(ROOT)
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path("experiments/nc/round3_controls")
DIRS = {"c1": OUT / "c1_obs_router", "c2": OUT / "c2_veto", "c3": OUT / "c3_fixes", "c4": OUT / "c4_board"}
LEDGER = OUT / "spend.jsonl"
MD_HEAD = "## Round-3 controls (exploratory)"
B = 10000

GEMINI = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
OR_MODELS = ["or/openai/gpt-oss-20b", "or/google/gemma-3-12b-it"]
FOUR = GEMINI + OR_MODELS
MODEL_LABEL = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
               "or/openai/gpt-oss-20b": "gpt-oss 20B", "or/google/gemma-3-12b-it": "Gemma 3 12B"}
RESCUE4 = ["rescue-clustered", "rescue-misinfo", "rescue-basefail", "rescue-blackout"]
C1_MISSIONS = ["rescue-basefail", "rescue-blackout", "rescue-clustered", "rescue-misinfo"]
NEST = ["nest-k4-static", "nest-k4-loss", "nest-k4-late", "nest-k7-static", "nest-k7-loss", "nest-k7-late",
        "nest-k7-liars"]
RESCUE_STD = ["rescue-clustered", "rescue-scattered", "rescue-trapped", "rescue-calm", "rescue-wildfire",
              "rescue-lowbattery", "rescue-shortcomms", "rescue-late"]
C3_FIXED = {"ant2": "ant2-v1", "threshold2": "threshold2-v2", "slime2": "slime2-v1"}   # frozen (frozen.json)
C3_ORIG = {"ant2-v1": "ant", "threshold2-v2": "threshold", "slime2-v1": "slime"}
C3_REUSE = ["experiments/nc/rescue_robust", "experiments/nc/rescue_main", "experiments/nc/design_fixes/confirm_rescue",
            "experiments/nc/design_fixes/dev_rescue", "experiments/nc/design_confirm/rescue"]


# ----------------------------------------------------------------------------- the grids
def jobs(exp: str) -> list:
    """(exp, env, mission, org, model, seed) of every episode of a control."""
    out = []
    if exp == "c1":
        out = [("c1", "rescue", m, "router-obs", md, s) for md in FOUR for m in C1_MISSIONS for s in (3, 4, 5)]
    elif exp == "c2":
        for models, seeds in ((GEMINI, (3, 4, 5)), (OR_MODELS, (0, 1, 2))):
            out += [("c2", "nature", m, "veto-only", md, s) for md in models for m in NEST for s in seeds]
    elif exp == "c3":
        orgs = list(C3_FIXED.values()) + list(C3_ORIG.values())
        out = [("c3", "rescue", m, o, md, s) for md in OR_MODELS for m in RESCUE_STD for o in orgs for s in (3, 4, 5)]
    elif exp == "c4":
        out = [("c4", "rescue", m, "board", md, s) for md in FOUR for m in RESCUE4 for s in (3, 4, 5)]
    return out


PILOT = {"c1": ("c1", "rescue", "rescue-basefail", "router-obs", "gemini-2.5-flash-lite", 3),
         "c2": ("c2", "nature", "nest-k7-liars", "veto-only", "gemini-2.5-flash-lite", 3),
         "c3": ("c3", "rescue", "rescue-clustered", "ant2-v1", "or/google/gemma-3-12b-it", 5),
         "c4": ("c4", "rescue", "rescue-clustered", "board", "gemini-3.1-flash-lite", 3)}


def ep_path(root, model, mission, org, seed) -> Path:
    return Path(root) / model.replace("/", "_") / mission / org / f"s{seed}.json"


def stored(j) -> Path | None:
    """The episode file of a job: its own directory, or (C3) a stored episode of the same cell."""
    exp, env, m, o, md, s = j
    p = ep_path(DIRS[exp], md, m, o, s)
    if p.exists():
        return p
    if exp == "c3":
        for r in C3_REUSE:
            q = ep_path(r, md, m, o, s)
            if q.exists():
                return q
    return None


# ----------------------------------------------------------------------------- episodes
_REG = threading.Lock()


def register():
    """Let the standard rescue runner build the observable router, the board without constraints and the fixed
    designs (once per process, before any thread starts)."""
    from natureswarm.rescueenv import realtime as rrt
    from natureswarm.rescueenv import router_obs as RO
    from natureswarm.rescueenv import run as rrun
    from natureswarm.rescueenv.orgs import RescueOrg
    import nc_design_fixes
    nc_design_fixes.register_rescue()
    if getattr(rrun, "_round3_registered", False):
        return
    base_make = rrun.make

    def make(mission, org, engine, seed, n_drones=0):
        if org.name in RO.VERSIONS:
            return RO.make(mission, org.name, engine, seed, n_drones=n_drones)
        if org.name == "board":
            if n_drones:
                raise ValueError("board: standard drone count only")
            return rrt.make(mission, "board", engine, seed, rrt.IDEAL)
        return base_make(mission, org, engine, seed, n_drones=n_drones)
    rrun.ORGS = {**rrun.ORGS, **RO.ORGS, "board": RescueOrg("board", "board")}
    rrun.make = make
    rrun._round3_registered = True


def episode(j, client):
    exp, env, m, o, md, s = j
    if env == "rescue":
        from natureswarm.rescueenv import run as rrun
        return rrun.episode(m, o, md, s, str(DIRS[exp]), client)
    import nc_router_run as NRR
    from natureswarm.natureenv import router_veto as NV
    NRR.NATURE_SPECS.update(NV.VERSIONS)
    return NRR.nature_episode(m, o, md, s, str(DIRS[exp]), client)


def spent_before() -> float:
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(x).get("api_cost_usd", 0.0) for x in LEDGER.read_text().splitlines() if x.strip())


def cmd_run(a):
    js = [PILOT[a.exp]] if a.pilot else jobs(a.exp)
    if a.models:
        js = [j for j in js if j[4] in a.models.split(",")]
    left = [j for j in js if stored(j) is None]
    print(f"{a.exp}: {len(js)} episodes planned, {len(js) - len(left)} stored, {len(left)} to run", flush=True)
    if not left:
        return
    register()
    from natureswarm.llm import LLMClient
    client = LLMClient(max_concurrency=a.concurrency, timeout_s=120, max_retries=a.retries)
    before = spent_before()
    random.Random(0).shuffle(left)
    t0, ok, failed, skipped = time.time(), 0, 0, 0
    stop = threading.Event()

    def guarded(j):
        if stop.is_set():
            return None
        if before + client.stats.snapshot()["total"].get("api_cost_usd", 0.0) >= a.cap:
            stop.set()
            return None
        return episode(j, client)
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(guarded, j): j for j in left}
        for f in as_completed(futs):
            try:
                r = f.result()
                if r is None:
                    skipped += 1
                    continue
                ok += 1
                tot = client.stats.snapshot()["total"]
                sw = (r["result"].get("router") or {}).get("switches")
                print(f"[{ok}/{len(left)}] {time.time() - t0:.0f}s {r['mission']}/{r['org']}/{r['model']}/s{r['seed']} "
                      f"score={r['result'].get('score')} calls={r['llm']['calls']} pf={r['llm']['parse_failures']} "
                      f"switches={len(sw) if sw is not None else '-'} spend so far ${tot.get('api_cost_usd', 0):.3f}",
                      flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAILED", futs[f], type(e).__name__, str(e)[:300], flush=True)
                traceback.print_exc()
    tot = client.stats.snapshot()["total"]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as fh:
        fh.write(json.dumps({"exp": a.exp, "pilot": bool(a.pilot), "episodes": ok, "failed": failed, "skipped": skipped,
                             "api_cost_usd": round(tot.get("api_cost_usd", 0.0), 6), "api_calls": tot.get("api_calls", 0),
                             "calls": tot.get("calls", 0), "cache_hits": tot.get("cache_hits", 0),
                             "list_cost_usd": round(tot.get("cost_usd", 0.0), 6), "time": time.strftime("%Y-%m-%d %H:%M")})
                 + "\n")
    print(f"done {ok}, failed {failed}, skipped by the cap {skipped}, {time.time() - t0:.0f}s; llm {json.dumps(tot)}",
          flush=True)


# ----------------------------------------------------------------------------- plan and cost projection
def list_cost(paths) -> list:
    out = []
    for p in paths:
        try:
            out.append(json.loads(Path(p).read_text())["llm"]["cost_usd"])
        except Exception:  # noqa: BLE001
            pass
    return out


def projection(exp: str) -> tuple:
    """(episodes to run, projected US$ at list price): list price per episode of the same design and model on
    stored cells (an upper bound of the live spend: calls served from the cache cost nothing)."""
    js = [j for j in jobs(exp) if stored(j) is None]
    per = {}
    tot = 0.0
    for j in js:
        _, env, m, o, md, s = j
        key = (o, md)
        if key not in per:
            mdir = md.replace("/", "_")
            if exp == "c1":
                pat = [f"experiments/nc/router_confirm/rescue/{mdir}/*/router-v2/s*.json"]
            elif exp == "c2":
                pat = [f"experiments/nc/router_confirm/{mdir}/nest-*/router-v2/s*.json"]
            elif exp == "c3":
                pat = [f"{r}/{mdir}/rescue-*/{o}/s*.json" for r in C3_REUSE]
            else:
                pat = [f"experiments/nc/rescue_robust/{mdir}/rescue-*/roost-v1/s*.json",
                       f"experiments/nc/design_confirm/rescue/{mdir}/rescue-*/roost-v1/s*.json"]
            v = list_cost([f for p in pat for f in glob(p)] + [str(DIRS[exp] / mdir)])
            per[key] = float(np.mean(v)) if v else np.nan
        tot += per[key] if np.isfinite(per[key]) else 0.0
    return len(js), tot, per


def cmd_plan(a):
    grand = 0.0
    for exp in ("c1", "c2", "c3", "c4"):
        js = jobs(exp)
        n, c, per = projection(exp)
        grand += c
        print(f"{exp}: {len(js)} episodes, {len(js) - n} stored, {n} to run; projected list price US${c:.2f}")
        for k, v in sorted(per.items()):
            print(f"    {k[0]:14s} {k[1]:26s} US${v:.4f} per episode")
    print(f"total projected list price US${grand:.2f}; spent so far (ledger) US${spent_before():.3f}")


# ----------------------------------------------------------------------------- C1 calibration (zero cost)
def cmd_calibrate(a):
    """Replay the coordinator's development episodes (Gemini 2.5 and 3.1 Flash-Lite, seeds 0-2) from the call cache
    through the observable router with no switching (its calls are the coordinator's) and record, for every drone,
    the ticks since it last heard the base. Development cells only; no call is made."""
    from natureswarm.natureenv.common import DecisionEngine
    from nc_router_run import CacheMiss, cache_only_client
    from natureswarm.rescueenv import router_obs as RO
    from natureswarm.rescueenv.run import MAX_OUTPUT, thinking_for
    client = cache_only_client()
    rows = []
    for md in GEMINI:
        for m in RESCUE4:
            for s in (0, 1, 2):
                eng = DecisionEngine(client, md, temperature=0.7, base_seed=s, thinking=thinking_for(md),
                                     max_output_tokens=MAX_OUTPUT)
                x = RO.make(m, RO.NO_SWITCH, eng, s)
                sil = []

                def obs(t, x=x, sil=sil, orig=x.observe_base):
                    orig(t)
                    sil.append({d.aid: (t - x.last_heard[d.aid]) if d.alive else None for d in x.drones})
                x.observe_base = obs
                try:
                    r = x.run()
                except CacheMiss as e:
                    rows.append({"model": md, "mission": m, "seed": s, "miss": str(e)})
                    print(md, m, s, "MISS", flush=True)
                    continue
                first = {}
                for k in (2, 4, 6, 8, 10):
                    first[k] = {aid: next((t for t, row in enumerate(sil) if row[aid] is not None and row[aid] >= k), None)
                                for aid in range(len(x.drones))}
                rows.append({"model": md, "mission": m, "seed": s, "score": r["score"], "first": first,
                             "base_down": list(x.cfg.base_down)})
                print(md, m, s, f"score={r['score']:.3f}", {k: sum(v is not None for v in f.values()) for k, f in first.items()},
                      flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration.json").write_text(json.dumps(rows))
    print("wrote", OUT / "calibration.json", json.dumps(client.stats.snapshot()["total"]))


# ----------------------------------------------------------------------------- analysis helpers
def DC():
    import nc_design_confirm
    return nc_design_confirm


def ci_text(r: dict) -> str:
    return f"{r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"


def boot(d: pd.DataFrame) -> dict:
    """Mean paired difference with the 95% two-way cluster bootstrap of the confirmations (missions and models
    resampled, seeds within cells; with one mission, models and seeds), 10000 resamples."""
    if d is None or len(d) == 0:
        return {"cells": 0, "mean": np.nan, "lo": np.nan, "hi": np.nan, "wins": 0, "losses": 0}
    bs = DC().boot_samples(d, B)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"cells": len(d), "mean": float(d["diff"].mean()), "lo": float(lo), "hi": float(hi),
            "wins": int((d["diff"] > 1e-9).sum()), "losses": int((d["diff"] < -1e-9).sum()),
            "p2": float(max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1.0 / B))}


def paired(df, a, b, value="norm") -> pd.DataFrame:
    piv = df.pivot_table(index=["model", "mission", "seed"], columns="org", values=value)
    if a not in piv or b not in piv:
        return pd.DataFrame(columns=["model", "mission", "seed", "diff"])
    return (piv[a] - piv[b]).dropna().rename("diff").reset_index()


def fmt(x, n=3):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"


def fp(p):
    return "-" if p is None or not np.isfinite(p) else (f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}")


def table(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]


def ledger() -> dict:
    out = {}
    if LEDGER.exists():
        for x in LEDGER.read_text().splitlines():
            if x.strip():
                r = json.loads(x)
                k = r["exp"] + (" pilot" if r.get("pilot") else "")
                out[k] = out.get(k, 0.0) + r.get("api_cost_usd", 0.0)
    return out


# ----------------------------------------------------------------------------- C1
def c1_frame():
    import nc_router as NRT
    if str(DIRS["c1"]) not in NRT.RE_ROOTS:
        NRT.RE_ROOTS.append(str(DIRS["c1"]))
    df = NRT.load_rescue(FOUR, [3, 4, 5], ["hierarchy", "roost-v1", "router-v2", "router-obs", "bee", "solitary"],
                         C1_MISSIONS)
    extra = []
    for f in df.file:
        r = json.loads(Path(f).read_text())["result"]
        rt = r.get("router") or {}
        if rt.get("per_drone") is not None:          # observable router
            per = rt["per_drone"]
            n = len(r["trace"][0]) if r.get("trace") else 8
            extra.append({"file": f, "drones_switched": len(per), "first_tick": rt.get("first_switch"),
                          "all_tick": rt.get("all_switched"), "any_switch": float(bool(per)),
                          "share_switched": len(per) / n, "cshare": rt.get("central_share")})
        elif rt:                                     # frozen router
            sw = rt.get("switches") or []
            extra.append({"file": f, "drones_switched": 8 if sw else 0, "first_tick": sw[0][0] if sw else None,
                          "all_tick": sw[0][0] if sw else None, "any_switch": float(bool(sw)),
                          "share_switched": 1.0 if sw else 0.0, "cshare": rt.get("central_share")})
    if extra:
        df = df.merge(pd.DataFrame(extra), on="file", how="left")
    return df


def c1_text(df) -> list:
    L = ["### C1. Observable router in RescueEnv", ""]
    cal = json.loads((OUT / "calibration.json").read_text()) if (OUT / "calibration.json").exists() else []
    L.append("Design (rescueenv/router_obs.py, 'router-obs'; tests/test_router_obs.py). The frozen router (router-v2) "
             "reads the base-failure schedule of the mission (cfg.base_down), averages the disconnected share over all "
             "drones, and switches every drone at once. In router-obs each drone keeps its own mode and switches to the "
             "roost (roost-v1) on what it has observed itself: it has heard nothing from the base for k ticks. While it "
             "works, the base sends every drone connected to the base network one message per coordination cycle "
             "(cfg.coord_every = 2 ticks), so k = 3 cycles = 6 ticks: three missed messages in a row. Six ticks are "
             "also the time scale of router-v2's radio rule (60% of the last ten ticks out of range). A drone cannot "
             "tell a failed base from being out of range, so this one rule replaces router-v2's base-down and radio "
             "signals. The base's own signals (half of its last call's orders unreadable, 64 or more orders) reach "
             "only the drones its messages reach. Drones still in central mode follow the coordinator; switched drones "
             "decide for themselves with the roost's prompt and take the coverage of the drones they are connected to. "
             "A drone never switches back (hold 0, as router-v2). The mission text, which tells every design's drones "
             "that the base is down, is unchanged. Cells: the router's held-out RescueEnv cells (four models, seeds "
             "3-5). The request was rescue-basefail and rescue-blackout; rescue-clustered and rescue-misinfo were "
             "added to count switches where the base works. Comparators are the stored episodes on the same cells.")
    L.append("")
    if cal:
        ok = [c for c in cal if "miss" not in c]
        L.append(f"Choice of k checked on development cells only (zero-cost replay from the call cache of the coordinator's "
                 f"episodes, Gemini 2.5 and 3.1 Flash-Lite, seeds 0-2; {len(ok)} of {len(cal)} episodes replayed). Share of "
                 "drones that would have switched at some tick under each k, and the median tick of the first switch "
                 "on rescue-basefail (base down from tick 15):")
        L.append("")
        rows = []
        for m in RESCUE4:
            sub = [c for c in ok if c["mission"] == m]
            if not sub:
                continue
            row = [m]
            for k in ("2", "4", "6", "8", "10"):
                v = [x for c in sub for x in c["first"][k].values()]
                row.append(f"{np.mean([x is not None for x in v]):.2f}")
            rows.append(row)
        L += table(["mission", "k = 2", "k = 4", "k = 6", "k = 8", "k = 10"], rows)
        bf = [c for c in ok if c["mission"] == "rescue-basefail"]
        if bf:
            med = {k: np.median([min([x for x in c["first"][k].values() if x is not None] or [np.nan]) for c in bf])
                   for k in ("2", "4", "6", "8", "10")}
            L.append("")
            L.append("rescue-basefail, median tick of the first drone's switch: " +
                     ", ".join(f"k = {k}: {med[k]:.0f}" for k in med) + ".")
        L.append("")
    orgs = [("router-obs", "Router (observable)"), ("router-v2", "Router (frozen)"), ("hierarchy", "Coordinator"),
            ("roost-v1", "Roost")]
    rows = []
    for m in C1_MISSIONS:
        g = df[df.mission == m].groupby("org").score.mean()
        n = df[(df.mission == m) & (df.org == "router-obs")].shape[0]
        rows.append([m] + [fmt(g.get(o, np.nan)) for o, _ in orgs] + [str(n)])
    frag = df[df.mission.isin(["rescue-basefail", "rescue-blackout"])]
    g = frag.groupby("org").score.mean()
    rows.append(["basefail + blackout"] + [fmt(g.get(o, np.nan)) for o, _ in orgs]
                + [str(frag[frag.org == "router-obs"].shape[0])])
    L.append("Rescued fraction (mean over cells):")
    L.append("")
    L += table(["mission"] + [lab for _, lab in orgs] + ["router-obs episodes"], rows)
    L.append("")
    comps = [("router-obs", "router-v2", "observable minus frozen router"),
             ("router-obs", "hierarchy", "observable router minus coordinator"),
             ("router-obs", "roost-v1", "observable router minus roost"),
             ("router-v2", "roost-v1", "frozen router minus roost (reference)")]
    rows = []
    res = {}
    for scope, ms in (("rescue-basefail", ["rescue-basefail"]), ("rescue-blackout", ["rescue-blackout"]),
                      ("basefail + blackout", ["rescue-basefail", "rescue-blackout"]),
                      ("rescue-clustered", ["rescue-clustered"]), ("rescue-misinfo", ["rescue-misinfo"])):
        for a, b, lab in comps:
            d = paired(df[df.mission.isin(ms)], a, b, "score")
            r = boot(d)
            res[(scope, a, b)] = r
            rows.append([scope, lab, str(r["cells"]), ci_text(r) if r["cells"] else "-", f"{r['wins']}/{r['losses']}"])
    L.append("Paired differences in rescued fraction (95% cluster bootstrap: with two missions, missions and models "
             "resampled; with one mission, models; seeds within cells; 10000 resamples):")
    L.append("")
    L += table(["missions", "comparison", "cells", "mean [95% CI]", "cells higher/lower"], rows)
    L.append("")
    rows = []
    for m in C1_MISSIONS:
        for o, lab in (("router-obs", "observable"), ("router-v2", "frozen")):
            s = df[(df.mission == m) & (df.org == o)]
            if s.empty:
                continue
            rows.append([m, lab, str(len(s)), fmt(s.any_switch.mean(), 2), fmt(s.share_switched.mean(), 2),
                         fmt(s.first_tick.mean(), 1), fmt(s.all_tick.mean(), 1),
                         f"{int(s.all_tick.notna().sum())}/{len(s)}", fmt(s.cshare.mean(), 2), fmt(s.calls.mean(), 1),
                         fmt(s.cost.mean(), 4)])
    o = df[(df.org == "router-obs") & (df.drones_switched == 0)].set_index(["model", "mission", "seed"]).score
    h = df[df.org == "hierarchy"].set_index(["model", "mission", "seed"]).score
    same = int(((o - h.reindex(o.index)).abs() < 1e-12).sum())
    L.append(f"Reproduction check: in the {len(o)} episodes in which no drone switched, router-obs replayed the "
             f"coordinator's stored episode from the call cache ({same} of {len(o)} with the same rescued fraction).")
    L.append("")
    L.append("Switching (per episode): share of episodes with a switch, share of the eight drones that switched (a drone "
             "lost before it switched is not counted), tick of the first "
             "switch and of the switch that left no drone in central mode (mean over episodes that had one), "
             "episodes in which every drone switched, the share of drone-ticks (observable) or ticks (frozen) under "
             "the coordinator, calls and list price per episode:")
    L.append("")
    L += table(["mission", "router", "episodes", "switched", "drones switched", "first switch (tick)",
                "all switched (tick)", "all switched", "central share", "calls", "US$/episode"], rows)
    L.append("")
    byM = []
    for md in FOUR:
        s = frag[frag.model == md].groupby("org").score.mean()
        byM.append([MODEL_LABEL[md]] + [fmt(s.get(o, np.nan)) for o, _ in orgs])
    L.append("By model (rescue-basefail and rescue-blackout, rescued fraction):")
    L.append("")
    L += table(["model"] + [lab for _, lab in orgs], byM)
    L.append("")
    r1 = res[("basefail + blackout", "router-obs", "router-v2")]
    r2 = res[("basefail + blackout", "router-obs", "hierarchy")]
    r3 = res[("basefail + blackout", "router-obs", "roost-v1")]
    L.append(f"In short (exploratory): on base failure and radio loss the observable router minus the frozen router was "
             f"{ci_text(r1)}, minus the coordinator {ci_text(r2)} and minus the roost {ci_text(r3)} (24 cells each).")
    L.append("")
    return L, res


# ----------------------------------------------------------------------------- C2
def c2_frame():
    import nc_router as NRT
    if str(DIRS["c2"]) not in NRT.NE_ROOTS:
        NRT.NE_ROOTS.append(str(DIRS["c2"]))
    parts = []
    for models, seeds in ((GEMINI, [3, 4, 5]), (OR_MODELS, [0, 1, 2])):
        parts.append(NRT.load_nature(models, seeds, ["hierarchy", "router-v2", "veto-only", "roost-v3", "board"], NEST))
    df = pd.concat(parts, ignore_index=True)
    df["norm"] = df["score"]                              # nest-site selection: the score itself
    return df


def c2_text(df) -> list:
    L = ["### C2. Veto-only control in NatureEnv nest-site selection", ""]
    L.append("Design (natureenv/router_veto.py, 'veto-only'; tests/test_router_obs.py): router-v2 with every switching "
             "rule off, so the coordinator with router-v2's quorum veto and nothing else. A central commitment stands "
             "only when at least three scouts' latest inspections rate the cavity 7 or more and more rate it 7 or more "
             "than 4 or less; after a veto the coordinator is told the rule. Its calls equal the coordinator's until "
             "its first veto and router-v2's until router-v2's first switch (tested). Cells: the router's held-out "
             "NatureEnv cells (Gemini 2.5 and 3.1 Flash-Lite with seeds 3-5, gpt-oss 20B and Gemma 3 12B with seeds 0-2) "
             "on the six standard nest-site missions and nest-k7-liars.")
    L.append("")
    orgs = [("hierarchy", "Coordinator"), ("veto-only", "Veto only"), ("router-v2", "Router (hand-set)"),
            ("roost-v3", "Roost"), ("board", "Board")]
    rows = []
    for m in NEST:
        s = df[df.mission == m]
        g = s.groupby("org").score.mean()
        sw = s[s.org == "router-v2"].switches.gt(0).mean() if "switches" in s else np.nan
        v = s[s.org == "veto-only"]
        rows.append([m] + [fmt(g.get(o, np.nan)) for o, _ in orgs] + [fmt(v.vetoes.mean(), 2), fmt(sw, 2), str(len(v))])
    for lab, ms in (("6 standard nest missions", NEST[:6]), ("all 7 nest missions", NEST)):
        s = df[df.mission.isin(ms)]
        g = s.groupby("org").score.mean()
        v = s[s.org == "veto-only"]
        sw = s[s.org == "router-v2"].switches.gt(0).mean()
        rows.append([lab] + [fmt(g.get(o, np.nan)) for o, _ in orgs] + [fmt(v.vetoes.mean(), 2), fmt(sw, 2), str(len(v))])
    L.append("Score (mean over cells), vetoes per veto-only episode and the share of router-v2 episodes that switched:")
    L.append("")
    L += table(["mission"] + [lab for _, lab in orgs] + ["vetoes per episode", "router-v2 switched", "veto-only episodes"],
               rows)
    L.append("")
    comps = [("veto-only", "hierarchy", "veto only minus coordinator (the veto)"),
             ("router-v2", "veto-only", "router minus veto only (the switch, given the veto)"),
             ("router-v2", "hierarchy", "router minus coordinator (both)")]
    rows, res = [], {}
    for scope, ms in (("6 standard nest missions", NEST[:6]), ("nest-k7-liars", ["nest-k7-liars"]),
                      ("all 7 nest missions", NEST)):
        for a, b, lab in comps:
            r = boot(paired(df[df.mission.isin(ms)], a, b, "score"))
            res[(scope, a, b)] = r
            rows.append([scope, lab, str(r["cells"]), ci_text(r), f"{r['wins']}/{r['losses']}"])
    L.append("Paired differences in score (95% two-way cluster bootstrap, missions and models resampled, seeds within "
             "cells; with one mission, models and seeds; 10000 resamples):")
    L.append("")
    L += table(["missions", "comparison", "cells", "mean [95% CI]", "cells higher/lower"], rows)
    L.append("")
    rows = []
    for o, lab in orgs[:3]:
        s = df[df.org == o]
        liars = s[s.mission == "nest-k7-liars"]
        rows.append([lab, str(len(s)), fmt(s.decision_round.mean(), 2),
                     fmt((s.how == "coordinator").mean(), 2), fmt((s.how == "quorum").mean(), 2),
                     fmt(s.how.isin(["plurality", "none"]).mean(), 2),
                     fmt(liars.target_chosen.mean(), 2), fmt(s.cost.mean(), 4)])
    piv = df.pivot_table(index=["model", "mission", "seed"], columns="org", values="score")
    sw = df[df.org == "router-v2"].set_index(["model", "mission", "seed"]).switches
    nos = sw[sw == 0].index
    dd = (piv.loc[nos, "router-v2"] - piv.loc[nos, "veto-only"]).abs()
    bad = sorted(dd[dd > 1e-12].index)
    L.append(f"Reproduction check: in {int((dd <= 1e-12).sum())} of the {len(nos)} cells in which router-v2 never switched, "
             "veto-only replayed router-v2's stored episode from the call cache (same score).")
    if bad == [("or/google/gemma-3-12b-it", "nest-k4-static", 2), ("or/openai/gpt-oss-20b", "nest-k7-liars", 1)]:
        L[-1] += (" In the other two (gpt-oss 20B on nest-k7-liars seed 1, Gemma 3 12B on nest-k4-static seed 2) the "
                  "first different reply is a scout's rating at tick 7. The router-v2 and router-evo confirmation "
                  "episodes, identical up to then, both made that call before either reply was cached, and the cache "
                  "kept router-evo's reply, which veto-only received (checked in the decision logs). These two differences are sampling, "
                  "not the veto, and the stored router-v2 episodes of these two cells do not replay exactly from the "
                  "cache.")
    elif bad:
        L[-1] += " Cells that differ: " + "; ".join(f"{MODEL_LABEL[a]} {b} seed {c}" for a, b, c in bad) + "."
    L.append("")
    L.append("Decisions (all 7 nest missions): decision round, share of episodes decided by a central commitment that "
             "stood, by the roost's quorum (router after a switch) and by the end-of-episode plurality, the promoted "
             "cavity chosen in nest-k7-liars, list price:")
    L.append("")
    L += table(["design", "episodes", "decision round", "central commitment", "quorum", "plurality at the end",
                "liars: promoted cavity", "US$/episode"], rows)
    L.append("")
    byM = []
    s6 = df[df.mission.isin(NEST)]
    for md in FOUR:
        g = s6[s6.model == md].groupby("org").score.mean()
        byM.append([MODEL_LABEL[md]] + [fmt(g.get(o, np.nan)) for o, _ in orgs[:3]])
    L.append("By model (all 7 nest missions):")
    L.append("")
    L += table(["model"] + [lab for _, lab in orgs[:3]], byM)
    L.append("")
    a, b = res[("6 standard nest missions", "veto-only", "hierarchy")], res[("6 standard nest missions", "router-v2", "veto-only")]
    c, d = res[("nest-k7-liars", "veto-only", "hierarchy")], res[("nest-k7-liars", "router-v2", "veto-only")]
    L.append(f"In short (exploratory): on the six standard nest missions the veto alone changed the coordinator's score by "
             f"{ci_text(a)}, and the switch added {ci_text(b)}. With unreliable scouts (nest-k7-liars) the veto alone "
             f"changed it by {ci_text(c)} and the switch added {ci_text(d)}.")
    L.append("")
    return L, res


# ----------------------------------------------------------------------------- C3
def c3_frame():
    import nc_design_fixes as F
    roots = list(F.RE_ROOTS)
    if str(DIRS["c3"]) not in F.RE_ROOTS:
        F.RE_ROOTS.insert(0, str(DIRS["c3"]))
    orgs = list(C3_FIXED.values()) + list(C3_ORIG.values())
    new = F.load_rescue(OR_MODELS, [3, 4, 5], orgs, RESCUE_STD)
    old = F.load_rescue(OR_MODELS, [0, 1, 2], orgs, RESCUE_STD)
    gem = F.load_rescue(GEMINI, [3, 4, 5], orgs, RESCUE_STD)
    F.RE_ROOTS[:] = roots
    return new, old, gem


def c3_text(new, old, gem) -> list:
    dc = DC()
    L = ["### C3. RescueEnv fixed designs with gpt-oss 20B and Gemma 3 12B on new seeds", ""]
    reused = sum(1 for f in new.file if not f.startswith(str(DIRS["c3"])))
    L.append("The fixed designs frozen for the pre-registered confirmation (ant2 = ant2-v1, threshold2 = threshold2-v2, "
             "slime2 = slime2-v1; rescueenv/fixes.py, unchanged) and their originals, with gpt-oss 20B and Gemma 3 12B "
             "on seeds 3-5 of the eight RescueEnv missions. Neither the audit (main grid, seeds 0-2) nor development "
             "(Gemini, seeds 0-2) saw these seeds, and the confirmation ran these two models on seeds 0-2 only. "
             f"Stored episodes of the same cells were reused ({reused} of {len(new)}; gpt-oss 20B on rescue-clustered "
             "seeds 3 and 4 from the robustness study). The analysis is that of the pre-registered confirmation "
             "(fixed minus original, one-sided against 0; two-way cluster bootstrap over missions and models with "
             "seeds within cells, 10000 resamples; mixed model with crossed random intercepts and a t reference with "
             "G - 1 df; Holm over the three designs), but exploratory. With two models the mixed model has 1 df and the "
             "bootstrap resamples two models, so the intervals are coarse.")
    L.append("")
    blocks = [("new seeds, new models (gpt-oss 20B, Gemma 3 12B; seeds 3-5)", new),
              ("for comparison: the confirmation's block of the same models (seeds 0-2)", old),
              ("all four models on seeds 3-5 (adds the confirmation's Gemini block)", pd.concat([new, gem], ignore_index=True))]
    res = {}
    for lab, df in blocks:
        rows, fam = [], []
        for design, ver in C3_FIXED.items():
            d = paired(df, ver, C3_ORIG[ver], "score")
            r = dc.one_test(d, 0.0, B) if len(d) else None
            fam.append((design, ver, r))
        for key in ("p_boot", "p_t"):
            adj = dc.holm([x[2][key] if x[2] else np.nan for x in fam])
            for x, q in zip(fam, adj):
                if x[2]:
                    x[2][key + "_holm"] = q
        for design, ver, r in fam:
            res[(lab, design)] = r
            if r is None:
                rows.append([f"{design} - {C3_ORIG[ver]}", "0", "-", "-", "-", "-", "-"])
                continue
            rows.append([f"{design} - {C3_ORIG[ver]}", str(r["cells"]), ci_text(r),
                         f"{fp(r['p_boot'])} ({fp(r['p_boot_holm'])})",
                         f"{r['lmm_est']:+.3f} ({r['lmm_se']:.3f}), {r['df']}", f"{fp(r['p_t'])} ({fp(r['p_t_holm'])})",
                         f"{r['wins']}/{r['losses']}, {fp(r['p_sign'])}"])
        L.append(f"{lab}:")
        L.append("")
        L += table(["design", "cells", "mean [95% CI]", "bootstrap p (Holm)", "mixed model (SE), df", "t p (Holm)",
                    "sign test wins/losses, p"], rows)
        L.append("")
    rows = []
    for md in OR_MODELS:
        s = new[new.model == md]
        row = [MODEL_LABEL[md]]
        for design, ver in C3_FIXED.items():
            d = paired(s, ver, C3_ORIG[ver], "score")
            o = paired(old[old.model == md], ver, C3_ORIG[ver], "score")
            row.append(f"{d['diff'].mean():+.3f} ({o['diff'].mean():+.3f})" if len(d) else "-")
        rows.append(row)
    L.append("By model, fixed minus original on seeds 3-5 (in brackets: the confirmation's seeds 0-2):")
    L.append("")
    L += table(["model"] + [f"{d} - {C3_ORIG[v]}" for d, v in C3_FIXED.items()], rows)
    L.append("")
    orgs = ["ant", "ant2-v1", "threshold", "threshold2-v2", "slime", "slime2-v1"]
    rows = []
    for m in ["all"] + RESCUE_STD:
        s = new if m == "all" else new[new.mission == m]
        g = s.groupby("org").score.mean()
        rows.append([m] + [fmt(g.get(o, np.nan)) for o in orgs])
    L.append("Rescued fraction on seeds 3-5 with gpt-oss 20B and Gemma 3 12B (mean over cells):")
    L.append("")
    L += table(["mission"] + orgs, rows)
    L.append("")
    a = res[(blocks[0][0], "ant2")]
    t = res[(blocks[0][0], "threshold2")]
    s = res[(blocks[0][0], "slime2")]
    L.append(f"In short (exploratory): on seeds no earlier step had seen, ant2 minus ant was {ci_text(a)}, threshold2 minus "
             f"threshold {ci_text(t)} and slime2 minus slime {ci_text(s)} (48 cells each).")
    L.append("")
    return L, res


# ----------------------------------------------------------------------------- C4
def c4_frame():
    dc = DC()
    roots = list(dc.RE_ROOTS)
    dc.RE_ROOTS[:] = roots + [str(DIRS["c4"])]
    df = dc.load_rescue(FOUR, [3, 4, 5], ["solitary", "bee", "broadcast", "hierarchy", "roost-v1", "board"], RESCUE4)
    dc.RE_ROOTS[:] = roots
    return df


def c4_text(df) -> list:
    L = ["### C4. The board in the RescueEnv roost confirmation", ""]
    L.append("The RescueEnv board of the realistic-constraint study (rescueenv/realtime.py, unchanged) with Constraints "
             "IDEAL, so the standard mission: every connected drone's reports reach a shared board at the base, "
             "drones connected to the base network read it, and each drone decides for itself (while the base is down "
             "no drone can read it). Cells: the four RescueEnv missions and held-out cells of the roost confirmation "
             "(four models, seeds 3-5). Comparators are the stored confirmation episodes on the same cells.")
    L.append("")
    orgs = ["solitary", "bee", "broadcast", "hierarchy", "board", "roost-v1"]
    rows = []
    for m in RESCUE4:
        g = df[df.mission == m].groupby("org").score.mean()
        rows.append([m] + [fmt(g.get(o, np.nan)) for o in orgs] + [str(int(((df.mission == m) & (df.org == "board")).sum()))])
    g = df.groupby("org").score.mean()
    rows.append(["four missions"] + [fmt(g.get(o, np.nan)) for o in orgs] + [str(int((df.org == "board").sum()))])
    mi = df[df.mission == "rescue-misinfo"].groupby("org").phantom_assign_healthy.mean()
    rows.append(["misinfo: healthy drones sent to phantom sites per episode"] + [fmt(mi.get(o, np.nan), 1) for o in orgs] + ["-"])
    vi = df.groupby("org").violations.sum()
    rows.append(["provenance violations"] + [str(int(vi.get(o, 0))) for o in orgs] + ["-"])
    L.append("Rescued fraction (mean over cells):")
    L.append("")
    L += table(["mission"] + ["coordinator" if o == "hierarchy" else o for o in orgs] + ["board episodes"], rows)
    L.append("")
    comps = [("roost-v1", "board", "roost minus board"), ("board", "hierarchy", "board minus coordinator"),
             ("roost-v1", "hierarchy", "roost minus coordinator (reference)")]
    rows, res = [], {}
    for scope, ms in (("rescue-clustered", ["rescue-clustered"]), ("rescue-misinfo", ["rescue-misinfo"]),
                      ("rescue-basefail", ["rescue-basefail"]), ("rescue-blackout", ["rescue-blackout"]),
                      ("three fragile missions", RESCUE4[1:]), ("four missions", RESCUE4)):
        for a, b, lab in comps:
            r = boot(paired(df[df.mission.isin(ms)], a, b, "score"))
            res[(scope, a, b)] = r
            rows.append([scope, lab, str(r["cells"]), ci_text(r), f"{r['wins']}/{r['losses']}"])
    L.append("Paired differences in rescued fraction (95% cluster bootstrap as in C1, 10000 resamples):")
    L.append("")
    L += table(["missions", "comparison", "cells", "mean [95% CI]", "cells higher/lower"], rows)
    L.append("")
    byM = []
    for md in FOUR:
        g = df[df.model == md].groupby("org").score.mean()
        byM.append([MODEL_LABEL[md]] + [fmt(g.get(o, np.nan)) for o in orgs])
    L.append("By model (mean of the four missions):")
    L.append("")
    L += table(["model"] + ["coordinator" if o == "hierarchy" else o for o in orgs], byM)
    L.append("")
    b = df[df.org == "board"]
    L.append(f"Board: {b.calls.mean():.1f} calls and US${b.cost.mean():.4f} per episode (list price), parse failures "
             f"{(b.parse_failures.sum() / max(1, b.calls.sum())):.3f} of calls.")
    L.append("")
    a = res[("four missions", "roost-v1", "board")]
    f = res[("three fragile missions", "roost-v1", "board")]
    L.append(f"In short (exploratory): over the four missions the roost minus the board was {ci_text(a)}; on the three "
             f"missions where central pooling is fragile it was {ci_text(f)}.")
    L.append("")
    return L, res


# ----------------------------------------------------------------------------- the section
def cmd_analyze(a):
    parts = [MD_HEAD, ""]
    parts.append("Written by scripts/nc_round3_controls.py. Four small controls asked for by the third round of review "
                 "(paper_nc/notes/reviews_round3/synthesis.md, actions 3, 4 and 5). All four are exploratory: they were "
                 "designed after the confirmations had been analysed, none was pre-registered, and no prediction was "
                 "tested. Frozen code was not changed (natureenv/router.py, rescueenv/router.py, the roost and fixed "
                 "designs keep their pre-registered SHA-256; tests/test_router_obs.py checks them). New code: "
                 "rescueenv/router_obs.py, natureenv/router_veto.py; tests/test_router_obs.py. Episodes: "
                 "experiments/nc/round3_controls. Intervals are 95% cluster-bootstrap intervals (10000 resamples).")
    parts.append("")
    summary = []
    texts = []
    if (DIRS["c1"]).exists():
        df1 = c1_frame()
        L, r1 = c1_text(df1)
        texts += L
        x = r1[("basefail + blackout", "router-obs", "router-v2")]
        y = r1[("basefail + blackout", "router-obs", "roost-v1")]
        z = r1[("basefail + blackout", "router-obs", "hierarchy")]
        cl = r1[("rescue-clustered", "router-obs", "router-v2")]
        mi = r1[("rescue-misinfo", "router-obs", "router-v2")]
        frag = df1[df1.mission.isin(["rescue-basefail", "rescue-blackout"])].groupby("org").score.mean()
        sw = df1.groupby(["mission", "org"]).agg(any_switch=("any_switch", "mean"), all_tick=("all_tick", "mean"))
        summary.append(
            f"C1 (action 5d). With the failure schedule replaced by k = 6 ticks of silence from the base and each drone "
            f"switching on its own, the router scored on base failure and radio loss as the frozen router did "
            f"({frag['router-obs']:.3f} against {frag['router-v2']:.3f}; observable minus frozen {ci_text(x)}). It stayed "
            f"above the coordinator ({ci_text(z)}) and level with the roost ({ci_text(y)}). On base failure its last "
            f"drone switched at tick {sw.loc[('rescue-basefail', 'router-obs'), 'all_tick']:.0f} on average (the frozen "
            f"router switched every drone at tick 15); under radio loss the drones switched one by one, the last at tick "
            f"{sw.loc[('rescue-blackout', 'router-obs'), 'all_tick']:.0f} on average. Where the base worked, some drone "
            f"switched in {sw.loc[('rescue-clustered', 'router-obs'), 'any_switch']:.2f} of rescue-clustered and "
            f"{sw.loc[('rescue-misinfo', 'router-obs'), 'any_switch']:.2f} of rescue-misinfo episodes (frozen router "
            f"{sw.loc[('rescue-clustered', 'router-v2'), 'any_switch']:.2f} and "
            f"{sw.loc[('rescue-misinfo', 'router-v2'), 'any_switch']:.2f}), with no loss of rescued fraction against the "
            f"frozen router ({ci_text(cl)} and {ci_text(mi)}).")
    if (DIRS["c2"]).exists():
        df2 = c2_frame()
        L, r2 = c2_text(df2)
        texts += L
        x = r2[("6 standard nest missions", "veto-only", "hierarchy")]
        y = r2[("6 standard nest missions", "router-v2", "hierarchy")]
        z = r2[("nest-k7-liars", "veto-only", "hierarchy")]
        w = r2[("nest-k7-liars", "router-v2", "hierarchy")]
        dr = df2.groupby("org").decision_round.mean()
        k4 = df2[df2.mission == "nest-k4-loss"].groupby("org").score.mean()
        lt = df2[df2.mission == "nest-k7-liars"].groupby("org").target_chosen.mean()
        summary.append(
            f"C2 (action 5c). The quorum veto alone reproduced part of the router's gain in nest-site selection. On the "
            f"six standard nest missions the coordinator with the veto minus the coordinator was {ci_text(x)}, against "
            f"{ci_text(y)} for the router; with unreliable scouts (nest-k7-liars) {ci_text(z)} against {ci_text(w)}, and "
            f"the promoted cavity was chosen in {lt['veto-only']:.2f} of episodes (coordinator {lt['hierarchy']:.2f}, "
            f"router {lt['router-v2']:.2f}). The veto delayed the decision (round {dr['veto-only']:.1f} against "
            f"{dr['hierarchy']:.1f}) and cost score where cavities are lost (nest-k4-loss {k4['veto-only']:.3f} against "
            f"{k4['hierarchy']:.3f}).")
    if (DIRS["c3"]).exists():
        new, old, gem = c3_frame()
        L, r3 = c3_text(new, old, gem)
        texts += L
        k = "new seeds, new models (gpt-oss 20B, Gemma 3 12B; seeds 3-5)"
        ko = "for comparison: the confirmation's block of the same models (seeds 0-2)"
        k4 = "all four models on seeds 3-5 (adds the confirmation's Gemini block)"
        summary.append(
            "C3 (action 3). On seeds 3-5, which neither the audit nor development had seen, gpt-oss 20B and Gemma 3 12B "
            "gave fixed minus original of " + "; ".join(f"{d} {ci_text(r3[(k, d)])}" for d in C3_FIXED)
            + " (48 cells each; on seeds 0-2 in the confirmation: " + "; ".join(f"{d} {r3[(ko, d)]['mean']:+.3f}" for d in C3_FIXED)
            + "). One-sided bootstrap p values (Holm over the three) were " + ", ".join(
                f"{d} {fp(r3[(k, d)]['p_boot_holm'])}" for d in C3_FIXED)
            + "; with two models the mixed model has 1 df, and its Holm-adjusted p values were " + ", ".join(
                f"{d} {fp(r3[(k, d)]['p_t_holm'])}" for d in C3_FIXED)
            + ". Under the confirmation's criterion (both below 0.05) none would hold; these runs are exploratory and "
            "tested nothing. With the confirmation's Gemini block on seeds 3-5 added (four models, 96 cells): "
            + "; ".join(f"{d} {ci_text(r3[(k4, d)])}" for d in C3_FIXED) + ".")
    if (DIRS["c4"]).exists():
        df4 = c4_frame()
        L, r4 = c4_text(df4)
        texts += L
        x = r4[("four missions", "roost-v1", "board")]
        y = r4[("three fragile missions", "roost-v1", "board")]
        c = r4[("rescue-clustered", "roost-v1", "board")]
        g = df4.groupby("org").score.mean()
        ph = df4[df4.mission == "rescue-misinfo"].groupby("org").phantom_assign_healthy.mean()
        summary.append(
            f"C4 (action 4). In drone rescue the board scored {g['board']:.3f} over the four missions, against "
            f"{g['roost-v1']:.3f} for the roost and {g['hierarchy']:.3f} for the coordinator. The roost minus the board "
            f"was {ci_text(x)} over the four missions, {ci_text(y)} on the three where central pooling is fragile, and "
            f"{ci_text(c)} on rescue-clustered. Under false reports the board sent healthy drones to phantom sites "
            f"{ph['board']:.1f} times per episode, the roost {ph['roost-v1']:.1f}.")
    parts.append("### Summary")
    parts.append("")
    for x in summary:
        parts += [x, ""]
    parts += texts
    led = ledger()
    tot = sum(led.values())
    parts.append("### Pilot, cost projection and spend")
    parts.append("")
    parts.append("One pilot episode of each control ran first (rescue-basefail with Gemini 2.5 Flash-Lite, nest-k7-liars "
                 "with Gemini 2.5 Flash-Lite, ant2 on rescue-clustered with Gemma 3 12B, the board on rescue-clustered "
                 "with Gemini 3.1 Flash-Lite). Before the full runs the projected cost at list price (the mean list price "
                 "per episode of the same design and model on stored cells, an upper bound because calls served from "
                 "the cache cost nothing) was US$0.31 (C1), US$0.62 (C2), US$1.20 (C3) and US$0.65 (C4), US$2.78 in "
                 "total (experiments/nc/round3_controls/plan_before_runs.txt). No code changed after the pilots, so the "
                 "pilot episodes are part of the grids. The runner stops starting episodes once the ledger reaches "
                 "US$7.5.")
    parts.append("")
    parts.append("Live API spend of uncached calls (runner ledger experiments/nc/round3_controls/spend.jsonl): "
                 + ", ".join(f"{k} US${v:.3f}" for k, v in sorted(led.items())) + f"; total US${tot:.2f} (budget US$8).")
    parts.append("")
    text = "\n".join(parts).rstrip("\n") + "\n"
    (OUT / "section.md").write_text(text)
    print(text)


def cmd_write(a):
    text = (OUT / "section.md").read_text()
    md = Path("experiments/RESULTS_NC.md")
    body = md.read_text()                         # re-read right before writing; other agents append too
    if MD_HEAD in body:
        print("the section is already in experiments/RESULTS_NC.md; not written again")
        return
    with open(md, "a") as fh:                     # append only
        fh.write(("\n" if not body.endswith("\n\n") else "") + ("\n" if not body.endswith("\n") else "") + text)
    print("appended", len(text), "characters to", md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "calibrate", "analyze", "write"])
    ap.add_argument("--exp", choices=["c1", "c2", "c3", "c4"])
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--models", default="")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--retries", type=int, default=30)
    ap.add_argument("--cap", type=float, default=8.0, help="stop starting episodes once the ledger plus this run reach it")
    a = ap.parse_args()
    {"plan": cmd_plan, "run": cmd_run, "calibrate": cmd_calibrate, "analyze": cmd_analyze, "write": cmd_write}[a.cmd](a)


if __name__ == "__main__":
    main()
