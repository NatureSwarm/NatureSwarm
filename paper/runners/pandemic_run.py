#!/usr/bin/env python3
"""PandemicEnv outbreak-testing runs (registration: registrations/prereg_pandemic_pilot.md).

  python3 scripts/pandemic_run.py calibrate [--sizes 16 64]      # fit beta_0, simulator check (registered thresholds)
  python3 scripts/pandemic_run.py rules [--sizes 16 64]          # rule designs, seeds 0 to 2 (no model calls)
  python3 scripts/pandemic_run.py run --stage pilot [--max-spend 10]

Episodes: experiments/pandemic/<stage>/<model or rule>/<world>-<n>/<design>/s<seed>.json (never rerun if present).
Each episode keeps a compact daily record (frames) for the demo renderer.
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))

from natureswarm.pandemicenv import designs as G  # noqa: E402
from natureswarm.pandemicenv import task as T  # noqa: E402
from natureswarm.pandemicenv.model import Params  # noqa: E402

OUT = ROOT / "experiments/pandemic"
WORLDS = {"dallas": "48113", "houston": "48201"}      # houston: the development region after the pilot
STAGES = {"pilot": {"worlds": ["dallas"], "sizes": [16, 64], "models": ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"],
                    "seeds": [0], "rule_seeds": [0, 1, 2], "designs": ["coordinator", "board", "swarm"]},
          # development round after the pilot (Houston, development seeds; not a registered test)
          "dev": {"worlds": ["houston"], "sizes": [64], "models": ["gemini-2.5-flash-lite"], "seeds": [100],
                  "rule_seeds": [100, 101, 102, 103], "designs": ["coordinator", "board", "swarm"],
                  "rules": ["none", "thresholds", "ears", "detect", "oracle"],
                  "task": {"enrich": 10.0, "seq_share": 0.02, "seq_delay": 10, "import_airport_share": 0.5,
                           "airports_public": True, "days": 90},
                  "params": {"rho": 1.8}},
          # development round 2: detection settings from data (paper_nmi/notes/round7/pandemic_detection_sources.md)
          "dev3": {"worlds": ["houston"], "sizes": [64], "models": ["gemini-2.5-flash-lite"], "seeds": [100],
                   "rule_seeds": [100], "designs": ["swarm"], "rules": ["none"],
                   "task": {"enrich": 55.0, "seq_share": 0.025, "seq_delay": 15, "import_hub_ratio": 1.3,
                            "airports_public": True, "days": 90, "swarm_gate": True},
                   "params": {"rho": 1.8}},
          "dev2": {"worlds": ["houston"], "sizes": [64], "models": ["gemini-2.5-flash-lite"], "seeds": [100],
                   "rule_seeds": [100, 101, 102, 103], "designs": ["coordinator", "board", "swarm"],
                   "rules": ["none", "thresholds", "ears", "detect", "oracle"],
                   "task": {"enrich": 55.0, "seq_share": 0.025, "seq_delay": 15, "import_hub_ratio": 1.3,
                            "airports_public": True, "days": 90},
                   "params": {"rho": 1.8}}}
# main study (registrations/prereg_pandemic_main.md): P1 scale, P2 disruptions at 64 counties
MAIN_TASK = {"enrich": 55.0, "seq_share": 0.025, "seq_delay": 15, "import_hub_ratio": 1.3, "airports_public": True,
             "days": 90, "swarm_gate": True}       # swarm_gate: amendment M1
MAIN_RULES = ["none", "thresholds", "ears", "detect", "oracle"]
STAGES["p1"] = {"worlds": ["dallas"], "sizes": [16, 32, 64, 256, 1024],
                "models": ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"], "seeds": [200, 201, 202],
                "rule_seeds": [200, 201, 202, 203, 204, 205], "designs": ["coordinator", "swarm", "board"],
                "skip": {("gemini-3.1-flash-lite", "board")}, "rules": MAIN_RULES, "task": dict(MAIN_TASK),
                "params": {"rho": 1.8}, "cal_n": 64,
                "argon": {"worlds": ["dallas"], "sizes": [256, 1024], "designs": ["coordinator"]}}
for _dis in ("backlog", "silent", "weekly"):
    STAGES[f"p2-{_dis}"] = {"worlds": ["dallas"], "sizes": [64],
                            "models": ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"], "seeds": [200, 201, 202],
                            "rule_seeds": [200, 201, 202, 203, 204, 205], "designs": ["coordinator", "swarm"],
                            "rules": ["none", "detect"], "task": dict(MAIN_TASK, disruption=_dis), "params": {"rho": 1.8},
                            "cal_n": 64}
# P3 (registrations/prereg_pandemic_P3.md, exploratory): the state coordinator with NatureSwarm's evidence rule
STAGES["p3"] = {"worlds": ["dallas"], "sizes": [16, 32, 64, 256, 1024],
                "models": ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"], "seeds": [200, 201, 202],
                "rule_seeds": [200, 201, 202], "designs": ["coordinator_gate"], "rules": ["none"],
                "task": dict(MAIN_TASK), "params": {"rho": 1.8}, "cal_n": 64}
# P4 (registrations/prereg_pandemic_P4.md, descriptive): the Eva-style allocator, a reference design without a model;
# the no-action episodes are P1's
STAGES["p4"] = {"worlds": ["dallas"], "sizes": [16, 32, 64, 256, 1024], "models": [], "seeds": [],
                "rule_seeds": [200, 201, 202, 203, 204, 205], "designs": [], "rules": ["eva"],
                "task": dict(MAIN_TASK), "params": {"rho": 1.8}, "cal_n": 64}
# P5 (registrations/prereg_pandemic_P5.md, registered): NatureSwarm's second version on the test region with new seeds
STAGES["p5"] = {"worlds": ["dallas"], "sizes": [16, 32, 64, 256, 1024],
                "models": ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"], "seeds": [300, 301, 302],
                "rule_seeds": [300, 301, 302], "designs": ["swarm2", "coordinator"],
                "alias": {"swarm2": ("swarm2", dict(recruit=2, auto=True, hop=True))},
                "rules": ["none", "detect", "oracle", "eva"], "task": dict(MAIN_TASK), "params": {"rho": 1.8}, "cal_n": 64}
# development of NatureSwarm's second version for PandemicEnv (Houston, development seeds; not a registered test).
# Every variant tried is listed here and reported (experiments/pandemic/dev6/).
STAGES["dev6"] = {"worlds": ["houston"], "sizes": [64], "models": ["gemini-2.5-flash-lite"], "seeds": [100, 101, 102],
                  "rule_seeds": [100, 101, 102, 103], "rules": ["none", "detect", "oracle", "eva"],
                  "designs": ["swarm", "swarm2", "swarm2-nostig", "swarm2-r1", "swarm2-q2", "coordinator",
                              "coordinator_gate", "swarm2-sweep3", "swarm2-sweep5"],
                  "alias": {"swarm2": ("swarm2", dict(recruit=2)),
                            "swarm2-nostig": ("swarm2", dict(recruit=2, stigmergy=False)),
                            "swarm2-r1": ("swarm2", dict(recruit=1)),
                            "swarm2-q2": ("swarm2", dict(recruit=2, quorum=2)),
                            # round 2: teams move on after 3 or 5 team-days without a finding
                            "swarm2-sweep3": ("swarm2", dict(recruit=2, sweep=3)),
                            "swarm2-sweep5": ("swarm2", dict(recruit=2, sweep=5))},
                  "task": dict(MAIN_TASK), "params": {"rho": 1.8}, "cal_n": 64}
# round 2 checks of the round-1 choice (swarm2): the second Flash-Lite model at 64 counties, and 256 counties
STAGES["dev6b"] = dict(STAGES["dev6"], models=["gemini-3.1-flash-lite"], designs=["swarm", "swarm2", "coordinator"])
STAGES["dev6c"] = dict(STAGES["dev6"], sizes=[256], designs=["swarm", "swarm2", "coordinator"])
# round 3 (after the rule-level sweeps 7 and 8, experiments/pandemic/dev7): the second hop of calls, with 64 and 256
# counties; compared with swarm2, swarm, the coordinator and the rules of dev6 and dev6c on the same seeds
STAGES["dev8"] = dict(STAGES["dev6"], sizes=[64, 256], designs=["swarm2-hop"],
                      alias={"swarm2-hop": ("swarm2", dict(recruit=2, hop=True))})
# round 4: the evidence mechanism raises the alerts itself; the model decides where teams go (with and without the hop)
STAGES["dev9"] = dict(STAGES["dev6"], sizes=[64, 256], designs=["swarm2-auto", "swarm2-auto-hop"],
                      alias={"swarm2-auto": ("swarm2", dict(recruit=2, auto=True)),
                             "swarm2-auto-hop": ("swarm2", dict(recruit=2, auto=True, hop=True))})
# round 5: the round-4 choice with the second Flash-Lite model (64 and 256 counties) and with 1,024 counties
STAGES["dev10"] = dict(STAGES["dev9"], models=["gemini-3.1-flash-lite"], designs=["swarm2-auto-hop"])
STAGES["dev10b"] = dict(STAGES["dev9"], sizes=[1024], designs=["swarm2-auto-hop"])
CAL_SEEDS = [0, 1, 2]


def region(world: str, n: int):
    """amendment A1: counties with an NWSS site at any time in the archived site list (no Texas or Oklahoma county had a
    public site in 2021; the registration names the archived list without a date window)"""
    from natureswarm.pandemicenv import data as D
    reg = D.load_region(WORLDS[world], n)
    reg.nwss = np.asarray(reg.nwss_ever, bool)
    return reg


def reporting() -> T.Reporting:
    """amendment A1: the delay from records with an onset or specimen date (the report date of records without one
    equals their earliest date by construction); backlogs from runs that start Monday to Friday (weekend runs are the
    weekly reporting cycle, which the weekday factors already carry)"""
    from natureswarm.pandemicenv import data as D
    prm = D.reporting_params()
    rep = T.Reporting.from_params(prm)
    alt = prm["delay"]["proposed_alternative_not_applied"]
    rep.delay_mean, rep.delay_shape = float(alt["mean"]), float(alt["shape"])
    rep.backlog_week_p = float(prm["backlog"]["weekly_probability_runs_starting_mon_to_fri"])
    return rep


def calibration(world: str, n: int) -> dict:
    p = OUT / "calibration" / f"{world}-{n}.json"
    if not p.exists():
        raise SystemExit(f"run `calibrate` first ({p} missing)")
    return json.loads(p.read_text())


# ------------------------------------------------------------------------------------------------ calibration
def _weeks(d0, d1):
    """Monday-start full weeks [start, end) within [d0, d1]"""
    out, d = [], d0
    while d + timedelta(days=6) <= d1:
        out.append((d, d + timedelta(days=7)))
        d += timedelta(days=7)
    return out


def _sim_reports(reg, rep, beta0, seed, until, beta1=None, schedule=None):
    task = T.OutbreakTask(reg, seed=seed, beta0=beta0, rep=rep, variant=False, beta1=beta1, schedule=schedule)
    task.burn_in(until)
    return task.published()                                   # (days from START, n)


def _obs_reports(reg):
    dates = list(reg.dates)
    cum = np.asarray(reg.cases_cum, float)
    new = np.maximum(np.diff(cum, axis=0), 0)                 # new[i] = reports on dates[i + 1]
    return {dates[i + 1]: new[i] for i in range(len(new))}


def _weekly(series_by_day, weeks, start):
    out = []
    for a, b in weeks:
        out.append(sum(series_by_day[(a - start).days + k] for k in range((b - a).days)))
    return np.array(out)


def cmd_check_shared(a):
    """amendment M2: the registered simulator check of the 64-county schedule on other sizes, without refitting"""
    from scipy.stats import spearmanr
    rep = reporting()
    cal = calibration("dallas", 64)
    out = {}
    for n in a.sizes:
        reg = region("dallas", n)
        obs = _obs_reports(reg)
        chk_w = _weeks(T.FIT_END + timedelta(days=1), T.CHECK_END)
        obs_chk = np.array([sum(obs[w0 + timedelta(days=k)].sum() for k in range(7)) for w0, _ in chk_w])
        obs_c = sum(obs[w0 + timedelta(days=k)] for w0, _ in chk_w for k in range(7))
        sims = [_sim_reports(reg, rep, cal["beta0"], s, T.CHECK_END, None, cal["schedule"]) for s in CAL_SEEDS]
        sim_chk = np.mean([[sm[(w0 - T.START).days:(w1 - T.START).days].sum() for w0, w1 in chk_w] for sm in sims], 0)
        sim_c = np.mean([sum(sm[(w0 - T.START).days:(w1 - T.START).days].sum(0) for w0, w1 in chk_w) for sm in sims], 0)
        mape = float(np.mean(np.abs(sim_chk - obs_chk) / np.maximum(obs_chk, 1)))
        rho = float(spearmanr(sim_c, obs_c).correlation)
        out[n] = {"obs_check": obs_chk.tolist(), "sim_check": sim_chk.tolist(), "mape": mape, "spearman": rho,
                  "passed": bool(mape <= 0.25 and rho >= 0.7)}
        print(f"dallas-{n} with the 64-county schedule: obs {obs_chk.astype(int).tolist()} sim "
              f"{sim_chk.astype(int).tolist()}; MAPE {100 * mape:.1f}%, Spearman {rho:.2f}: "
              f"{'passed' if out[n]['passed'] else 'FAILED'}", flush=True)
        p = OUT / "calibration" / "shared_schedule_checks.json"
        prev = json.loads(p.read_text()) if p.exists() else {}
        prev[str(n)] = out[n]
        p.write_text(json.dumps(prev, indent=1))


def cmd_calibrate(a):
    rep = reporting()
    world = a.world
    for n in a.sizes:
        reg = region(world, n)
        obs = _obs_reports(reg)
        fit_w = _weeks(T.START, T.FIT_END)
        chk_w = _weeks(T.FIT_END + timedelta(days=1), T.CHECK_END)
        obs_fit = np.array([sum(obs[a_ + timedelta(days=k)].sum() for k in range(7)) for a_, _ in fit_w])
        obs_chk = np.array([sum(obs[a_ + timedelta(days=k)].sum() for k in range(7)) for a_, _ in chk_w])
        obs_chk_c = sum(obs[a_ + timedelta(days=k)] for a_, _ in chk_w for k in range(7))

        def loss(b, b1=None):
            sims = [_sim_reports(reg, rep, b, s, T.FIT_END, b1) for s in CAL_SEEDS]
            wk = np.mean([[sm[(w0 - T.START).days:(w1 - T.START).days].sum() for w0, w1 in fit_w] for sm in sims], 0)
            return float(np.sum((np.log(wk + 1) - np.log(obs_fit + 1)) ** 2))
        grid = np.round(np.arange(0.30, 1.30, 0.05), 3)
        ls = [loss(b) for b in grid]
        b0 = grid[int(np.argmin(ls))]
        fine = np.round(np.arange(b0 - 0.05, b0 + 0.051, 0.01), 3)
        lf = [loss(b) for b in fine]
        beta0 = float(fine[int(np.argmin(lf))])
        beta1 = None
        schedule = None
        if a.biweekly:
            # amendment A1 (third calibration): a transmission level every 14 days from the start, the last one (from 29
            # March 2021) held through the check window, in the spirit of Pei et al.'s filter, which lets transmission
            # drift and forecasts with the latest estimate; coordinate search on the registered loss
            knots = [T.START + timedelta(days=14 * k) for k in range(4)]
            lv = [beta0] * len(knots)

            def lossk(levels):
                sch = list(zip(knots, levels))
                sims = [_sim_reports(reg, rep, levels[0], s, T.FIT_END, None, sch) for s in CAL_SEEDS]
                wk = np.mean([[sm[(w0 - T.START).days:(w1 - T.START).days].sum() for w0, w1 in fit_w] for sm in sims], 0)
                return float(np.sum((np.log(wk + 1) - np.log(obs_fit + 1)) ** 2))
            for _ in range(3):
                for k in range(len(knots)):
                    g = np.round(np.arange(max(0.2, lv[k] - 0.15), lv[k] + 0.151, 0.01), 3)
                    vals = [lossk(lv[:k] + [x] + lv[k + 1:]) for x in g]
                    lv[k] = float(g[int(np.argmin(vals))])
            schedule = [(str(d), b) for d, b in zip(knots, lv)]
            beta0 = lv[0]
            ls = {"biweekly_loss": lossk(lv)}
        if a.two_level:
            # amendment A1: one level before CHANGE and one from it; coordinate search on the registered loss
            b_pre, b_post = beta0, beta0
            for _ in range(3):
                g = np.round(np.arange(max(0.2, b_post - 0.25), b_post + 0.251, 0.01), 3)
                b_post = float(g[int(np.argmin([loss(b_pre, x) for x in g]))])
                g = np.round(np.arange(max(0.2, b_pre - 0.25), b_pre + 0.251, 0.01), 3)
                b_pre = float(g[int(np.argmin([loss(x, b_post) for x in g]))])
            beta0, beta1 = b_pre, b_post
            ls = {"two_level_loss": loss(beta0, beta1)}
        sims = [_sim_reports(reg, rep, beta0, s, T.CHECK_END, beta1, schedule) for s in CAL_SEEDS]
        sim_fit = np.mean([[sm[(w0 - T.START).days:(w1 - T.START).days].sum() for w0, w1 in fit_w] for sm in sims], 0)
        sim_chk = np.mean([[sm[(w0 - T.START).days:(w1 - T.START).days].sum() for w0, w1 in chk_w] for sm in sims], 0)
        sim_chk_c = np.mean([sum(sm[(w0 - T.START).days:(w1 - T.START).days].sum(0) for w0, w1 in chk_w)
                             for sm in sims], 0)
        mape = float(np.mean(np.abs(sim_chk - obs_chk) / np.maximum(obs_chk, 1)))
        from scipy.stats import spearmanr
        rho = float(spearmanr(sim_chk_c, obs_chk_c).correlation)
        rec = {"world": world, "n": n, "beta0": beta0, "beta1": beta1, "change": str(T.CHANGE) if beta1 else None,
               "schedule": schedule,
               "loss_grid": dict(zip(map(float, grid), ls)) if isinstance(ls, list) else ls,
               "fit_weeks": [str(w[0]) for w in fit_w], "obs_fit": obs_fit.tolist(), "sim_fit": sim_fit.tolist(),
               "check_weeks": [str(w[0]) for w in chk_w], "obs_check": obs_chk.tolist(), "sim_check": sim_chk.tolist(),
               "check_mape": mape, "check_spearman": rho,
               "passed": bool(mape <= 0.25 and rho >= 0.7), "thresholds": {"mape": 0.25, "spearman": 0.7},
               "reporting": rep.__dict__, "seeds": CAL_SEEDS}
        p = OUT / "calibration" / (f"{world}-{n}.json" if a.biweekly else
                                   f"{world}-{n}_two_level.json" if a.two_level else f"{world}-{n}_one_level.json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=1, default=str))
        print(f"{world}-{n}: beta0 {beta0:.2f}, beta1 {beta1}, schedule {schedule}; fit weeks obs {obs_fit.astype(int).tolist()} sim "
              f"{sim_fit.astype(int).tolist()}; check weeks obs {obs_chk.astype(int).tolist()} sim "
              f"{sim_chk.astype(int).tolist()}; MAPE {100 * mape:.1f}% (<= 25%), Spearman {rho:.2f} (>= 0.7): "
              f"{'PASSED' if rec['passed'] else 'FAILED'}", flush=True)


# ------------------------------------------------------------------------------------------------ episodes
def path(stage, model, w, n, d, s) -> Path:
    return OUT / stage / model.replace("/", "_") / f"{w}-{n}" / d / f"s{s}.json"


def _frame(task, t):
    e = task.eng
    var = e.infectious_by_home()[1]
    allinf = e.infectious_by_home().sum(0)
    return {"t": t, "var_inf": np.round(var).astype(int).tolist(), "all_inf": np.round(allinf).astype(int).tolist(),
            "teams": [int(x) for x in task.team_loc], "transit": [int(x) for x in task.team_transit],
            "alerts": [int(c) for c in np.nonzero(task.alert_left > 0)[0]],
            "found": [[int(r[1]), int(r[3]), int(r[4])] for r in (task.results[-1] if task.results else [])],
            "seq": [int(x) for x in np.nonzero(task.seq_confirmed)[0]],
            "variant_total": float(task.var_inf.sum())}


def episode(stage, model, w, n, d, s, client=None) -> dict:
    p = path(stage, model, w, n, d, s)
    if p.exists():
        return json.loads(p.read_text())
    reg = region(w, n)
    # amendment M2 to the main registration: every size of the main study uses the 64-county transmission schedule
    cal = calibration(w, STAGES.get(stage, {}).get("cal_n", n))
    rep = reporting()
    opts = STAGES.get(stage, {}).get("task", {})
    prm = STAGES.get(stage, {}).get("params", {})
    task = T.OutbreakTask(reg, seed=s, beta0=cal["beta0"], rep=rep, params=Params(**prm), beta1=cal.get("beta1"),
                          schedule=cal.get("schedule"), **opts)
    calls = None
    if d in G.RULES_MAIN:
        des = G.make(d)
    else:
        from natureswarm.surgeenv.designs import Calls
        calls = Calls(client, model, s)
        base, kw = STAGES.get(stage, {}).get("alias", {}).get(d, (d, {}))    # development variants of a design
        des = G.make(d, calls) if not kw and base == d else G.LLM[base](calls, **kw)
    frames = []
    t0 = time.time()
    res = task.run(des, log=lambda tk, t: frames.append(_frame(tk, t)))
    rec = {"study": "pandemic", "stage": stage, "world": w, "n": n, "design": d, "model": model, "seed": s,
           "beta0": cal["beta0"], "task_options": opts, "params": prm, "result": res, "wall_s": round(time.time() - t0, 1), "frames": frames,
           "fips": list(reg.fips), "xy_km": np.asarray(reg.xy_km).round(1).tolist(),
           "pop": np.asarray(reg.pop).tolist(), "nwss": np.asarray(reg.nwss).astype(int).tolist(),
           "airport": np.asarray(reg.airport).astype(int).tolist(), "partners": np.asarray(reg.partners).tolist()}
    if calls is not None:
        rec["llm"] = calls.stats()
        rec["calls"] = calls.rows
        rec["samples"] = calls.samples
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.rename(p)
    return rec


def cmd_rules(a):
    st = STAGES[a.stage]
    for w in st["worlds"]:
        for n in a.sizes or st["sizes"]:
            for d in st.get("rules", list(G.RULES)):
                vals = []
                for s in st["rule_seeds"]:
                    r = episode(a.stage, "rule", w, n, d, s)["result"]
                    vals.append(r["variant_infections"])
                print(f"{w}-{n} {d:10s} variant infections by the last day: " + ", ".join(f"{v:,.0f}" for v in vals)
                      + f" (mean {np.mean(vals):,.0f})", flush=True)


def cmd_run(a):
    from natureswarm.llm import LLMClient
    st = STAGES[a.stage]
    cmd_rules(a)
    client = LLMClient(max_concurrency=a.concurrency, max_retries=a.max_retries)
    skip = st.get("skip", set())
    jobs = [(m, w, n, d, s) for m in (a.models or st["models"]) for w in st["worlds"]  # noqa: E501
            for n in sorted(a.sizes or st["sizes"]) for d in (a.designs or st["designs"])
            for s in st["seeds"] if (m, d) not in skip and not path(a.stage, m, w, n, d, s).exists()]
    if "argon" in st and not a.models:
        g = st["argon"]
        jobs += [("gemini-4-argon", w, n, d, s) for w in g["worlds"] for n in sorted(g["sizes"])
                 if not a.sizes or n in a.sizes for d in g["designs"] for s in st["seeds"]
                 if not path(a.stage, "gemini-4-argon", w, n, d, s).exists()]
    print(f"{len(jobs)} model episodes to run", flush=True)
    spent = [0.0]

    def one(j):
        m, w, n, d, s = j
        if spent[0] >= a.max_spend:
            return
        try:
            rec = episode(a.stage, m, w, n, d, s, client)
        except Exception as e:                                    # noqa: BLE001
            print(f"FAILED {j}: {e!r}", flush=True)
            return
        spent[0] += rec["llm"]["api_cost_usd"]
        r = rec["result"]
        print(f"{m} {w}-{n} {d} s{s}: variant infections {r['variant_infections']:,.0f}, alerts {r['alerts']}, "
              f"variant positives {r['variant_positives']}, "
              f"first detection day {r['first_detection_day']}, calls {rec['llm']['calls']}, "
              f"US${rec['llm']['api_cost_usd']:.3f} (total US${spent[0]:.2f}), {rec['wall_s']} s", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--sizes", nargs="*", type=int, default=[16, 64])
    c.add_argument("--world", default="dallas")
    c.add_argument("--two-level", action="store_true", help="amendment A1: one level before 10 March 2021, one after")
    c.add_argument("--biweekly", action="store_true", help="amendment A1: a level every 14 days, the last one held")
    r = sub.add_parser("rules")
    r.add_argument("--stage", default="pilot")
    r.add_argument("--sizes", nargs="*", type=int)
    q = sub.add_parser("run")
    q.add_argument("--stage", default="pilot")
    q.add_argument("--sizes", nargs="*", type=int)
    q.add_argument("--models", nargs="*")
    q.add_argument("--designs", nargs="*")
    q.add_argument("--workers", type=int, default=4)
    q.add_argument("--concurrency", type=int, default=32)
    q.add_argument("--max-retries", type=int, default=7)      # more for an overloaded model (HTTP 503)
    q.add_argument("--max-spend", type=float, default=10.0)
    k = sub.add_parser("check-shared")
    k.add_argument("--sizes", nargs="*", type=int, default=[16, 32, 64, 256, 1024])
    a = ap.parse_args()
    {"calibrate": cmd_calibrate, "rules": cmd_rules, "run": cmd_run, "check-shared": cmd_check_shared}[a.cmd](a)


if __name__ == "__main__":
    os.environ.setdefault("GEMINI_API_KEY", "placeholder")
    main()
