#!/usr/bin/env python3
"""Analysis of round-14 experiment X-2 exactly as registered in registrations/prereg_r14_x2.md (episodes from
scripts/r14_x2_run.py). Prints the registered tests (question 1: H1-H6; question 2: S1-S7; NatureEnv: N1) with Holm's
correction within each family and method, the secondary tables, and writes summary.json and summary.md.

Statistics (those of the registered study E1, scripts/nc_e1_onehop.py): the unit is a cell, the paired difference of
two arms on the same world or mission, team size, model and seed. (a) Cluster bootstrap over seeds: the cells of one
seed are resampled together, 10,000 resamples, percentile intervals. (b) One-sample t test on the per-seed means of
the cell differences (df = seeds - 1). A lead (H1-H3) is tested one-sided against 0. 'Within 3 points' (H4-H6, S1-S7,
N1) is tested as two one-sided tests against -3 and +3 points; its p value is the larger of the two. A test is
supported only if both methods' Holm-adjusted p values are below 0.05.

Arms that equal another arm by construction (registration, section 5; tests/test_r14_x2.py) are not run; the analysis
takes the other arm's episode (ALIAS below) and reports such cells as identical, not as evidence.

  python3 scripts/r14_x2.py [--episodes DIR] [--out DIR]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import r14_x2_run as R  # noqa: E402

B = 10000
MARGIN = 0.03                         # 3 points of victims rescued; 3 score points on NatureEnv's 0 to 100 scale
FAIL2 = ["rescue-basefail", "rescue-blackout"]
FAIL3 = FAIL2 + ["rescue-misinfo"]
LABEL = {"rescue-clustered": "no failure", "rescue-basefail": "silent base", "rescue-blackout": "radio loss",
         "rescue-misinfo": "false reports"}
NAMES = {"hierarchy": "coordinator", "threshold2-v2": "response-threshold drones", "frozen": "frozen NatureSwarm",
         "con-f0": "earlier setting (neighbour relay, no fading)", "roost-v1": "earlier setting (whole-network relay)",
         "frozen-coord": "frozen NatureSwarm with a coordinator", "adapt-v1": "earlier NatureSwarm with a coordinator",
         "frozen-f5": "fading after 5", "frozen-f20": "fading after 20", "frozen-coord-s3": "silence 3",
         "frozen-coord-s12": "silence 12", "frozen-coord-i5": "idle threshold 5", "frozen-coord-i17": "idle threshold 17",
         "roost-v3": "NatureEnv version with the two additions", "roost-v3-plain": "NatureEnv version without them"}
# earlier estimates (points; the two Gemini models), from the stored episodes named in the registration, section 2
EARLIER = {"scale-8": -8.4, "scale-32": 13.2, "scale-128": 26.2, "rescue-basefail": 13.0, "rescue-blackout": 20.4,
           "rescue-misinfo": 3.7, "rescue-basefail-e1": 15.3, "rescue-blackout-e1": 11.8, "rescue-misinfo-e1": 1.4,
           "coord-fail2": 15.3, "coord-rescue-clustered": 1.4, "coord-rescue-misinfo": 3.2}


# ----------------------------------------------------------------------------- data
def alias(job):
    """The arm whose episode a not-run arm equals by construction (None if the arm is run itself)."""
    part, cell, arm, md, s = job
    if part == "span":
        n = cell[1]
        if arm.startswith("frozen-coord"):
            so = {"frozen-coord-i5": 5, "frozen-coord-i17": 17}.get(arm, 9)
            if n >= so:
                return "frozen"                      # the team switches at time step 0
            if arm in ("frozen-coord-i17", "frozen-coord-s3", "frozen-coord-s12") and n == 8:
                return "frozen-coord" if arm == "frozen-coord-i17" else None
        return None
    if part == "std":
        return {"frozen-coord-i5": "frozen", "frozen-coord-i17": "frozen-coord"}.get(arm)
    if part == "nature" and arm == "roost-v3-plain" and R.nature_missions().get(cell) in ("forage", "compete"):
        return "roost-v3"
    return None


def load(root: Path) -> dict:
    """{(part, cell, arm, model, seed): record without the bulky fields}"""
    out = {}
    for j in R.jobs():
        p = R.out_path(j, root)
        if p.exists():
            r = json.loads(p.read_text())
            for k in ("call_rows",):
                r.pop(k, None)
            res = r.get("result") or {}
            if j[0] == "nature":
                r["result"] = {k: res.get(k) for k in ("score", "share", "food", "decision_round", "lost", "how")}
            else:
                r.pop("result", None)
            out[j] = r
    return out


def get(eps: dict, job):
    a = alias(job)
    if a is not None:
        job = (job[0], job[1], a, job[3], job[4])
    return eps.get(job)


def nature_norm(eps: dict) -> dict:
    """Normalized NatureEnv score of every nature episode (scripts/nc_design_confirm.py normalize): nest-site selection
    and migration the score, competition the food share, foraging the food divided by the largest food that any of
    solitary, bee, hierarchy and board collected in the same mission and seed."""
    fams = R.nature_missions()
    mx = {}
    for j, r in eps.items():
        if j[0] == "nature" and fams[j[1]] == "forage" and j[2] in ["hierarchy"] + R.NATURE_REF:
            f = r["result"].get("food")
            if f is not None:
                mx[(j[1], j[4])] = max(mx.get((j[1], j[4]), 0.0), f)
    out = {}
    for j, r in eps.items():
        if j[0] != "nature":
            continue
        fam, res = fams[j[1]], r["result"]
        if fam in ("nest", "migrate"):
            out[j] = res.get("score")
        elif fam == "compete":
            out[j] = res.get("share")
        else:
            m = mx.get((j[1], j[4]))
            out[j] = (res.get("food") / m) if m and len([1 for a in ["hierarchy"] + R.NATURE_REF
                                                         if ("nature", j[1], a, j[3], j[4]) in eps]) == 4 else None
    return out


def value(eps: dict, norm: dict, job):
    r = get(eps, job)
    if r is None:
        return None
    if job[0] == "nature":
        a = alias(job)
        return norm.get((job[0], job[1], a or job[2], job[3], job[4]))
    return r.get("score")


def cells(eps, norm, part, a, b, sel) -> list:
    """[(seed, a minus b)] over the cells of `part` that `sel(cell)` keeps and where both arms are available."""
    out = []
    keys = sorted({(j[1], j[3], j[4]) for j in eps if j[0] == part}, key=str)
    for cell, md, s in keys:
        if not sel(cell):
            continue
        va, vb = value(eps, norm, (part, cell, a, md, s)), value(eps, norm, (part, cell, b, md, s))
        if va is not None and vb is not None:
            out.append((s, va - vb))
    return out


# ----------------------------------------------------------------------------- statistics
def boot(cs: list, margin: float = MARGIN, seed: int = 0) -> dict:
    """Cluster bootstrap over seeds and the t test on per-seed means: tests against 0 and against +-margin."""
    if not cs:
        return {"n": 0}
    seeds = sorted({s for s, _ in cs})
    by = {s: np.array([d for t, d in cs if t == s]) for s in seeds}
    rng = np.random.default_rng(seed)
    means = np.empty(B)
    for i in range(B):
        pick = rng.choice(seeds, size=len(seeds), replace=True)
        means[i] = np.concatenate([by[s] for s in pick]).mean()
    est = float(np.mean([d for _, d in cs]))
    fl = 1 / B
    out = {"n": len(cs), "seeds": len(seeds), "mean": est, "lo": float(np.percentile(means, 2.5)),
           "hi": float(np.percentile(means, 97.5)), "lo90": float(np.percentile(means, 5)),
           "hi90": float(np.percentile(means, 95)),
           "above": int(sum(d > 0 for _, d in cs)), "below": int(sum(d < 0 for _, d in cs)),
           "zero": int(sum(d == 0 for _, d in cs)),
           "p_boot_sup": max(float(np.mean(means <= 0)), fl),
           "p_boot_eq": max(float(np.mean(means <= -margin)), float(np.mean(means >= margin)), fl)}
    sm = np.array([by[s].mean() for s in seeds])
    out["df"] = len(seeds) - 1
    if len(seeds) >= 2 and sm.std(ddof=1) > 0:
        se = sm.std(ddof=1) / np.sqrt(len(seeds))
        T = stats.t(len(seeds) - 1)
        out.update({"se_t": float(se), "p_t_sup": float(1 - T.cdf(sm.mean() / se)),
                    "p_t_eq": float(max(1 - T.cdf((sm.mean() + margin) / se), T.cdf((sm.mean() - margin) / se)))})
    else:                                                # no variation between seeds (all cells identical) or 1 seed
        m = float(sm.mean())
        out.update({"se_t": 0.0, "p_t_sup": 0.0 if (m > 0 and len(seeds) >= 2) else 1.0,
                    "p_t_eq": 0.0 if (abs(m) < margin and len(seeds) >= 2) else 1.0})
    return out


def holm(ps: list) -> list:
    order = np.argsort(ps)
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def family(tests: list):
    """Holm within the family and each method; verdicts as registered."""
    live = [t for t in tests if t["stat"].get("n")]
    for meth in ("boot", "t"):
        key = lambda t: t["stat"][f"p_{meth}_{'sup' if t['kind'] == 'lead' else 'eq'}"]  # noqa: E731
        adj = holm([key(t) for t in live])
        for t, p in zip(live, adj):
            t[f"p_{meth}"], t[f"holm_{meth}"] = key(t), p
    for t in tests:
        st = t["stat"]
        if not st.get("n"):
            t["verdict"] = "no data"
            continue
        ok = t["holm_boot"] < 0.05 and t["holm_t"] < 0.05
        if t["kind"] == "lead":
            t["supported"] = bool(ok and st["mean"] > 0)
            t["verdict"] = "lead kept" if t["supported"] else ("lead not shown" if st["hi"] > 0 else "lead lost")
        else:
            t["supported"] = bool(ok)
            if ok:
                t["verdict"] = "within 3 points"
            elif st["hi"] < -MARGIN or st["lo"] > MARGIN:
                t["verdict"] = "differs by more than 3 points (" + ("lower" if st["mean"] < 0 else "higher") + ")"
            elif st["hi"] < 0 or st["lo"] > 0:
                t["verdict"] = ("lower" if st["mean"] < 0 else "higher") + ", not shown to be within 3 points"
            else:
                t["verdict"] = "not resolved"


def fmt(st: dict) -> str:
    if not st or not st.get("n"):
        return "-"
    return f"{100 * st['mean']:+.1f} [{100 * st['lo']:+.1f}, {100 * st['hi']:+.1f}]"


def fp(p) -> str:
    return "-" if p is None else (f"{p:.4f}" if p >= 0.0001 else "<0.0001")


# ----------------------------------------------------------------------------- the registered tests
def registered(eps, norm) -> dict:
    sp = lambda sizes: (lambda c: c[1] in sizes)                 # noqa: E731
    ms = lambda names: (lambda c: c in names)                    # noqa: E731
    C = lambda part, a, b, sel: boot(cells(eps, norm, part, a, b, sel))   # noqa: E731
    q1 = [
        {"id": "H1", "kind": "lead", "text": "district worlds, 32 and 128 drones: frozen minus coordinator > 0",
         "stat": C("span", "frozen", "hierarchy", sp((32, 128)))},
        {"id": "H2", "kind": "lead", "text": "silent base and radio loss: frozen minus coordinator > 0",
         "stat": C("std", "frozen", "hierarchy", ms(FAIL2))},
        {"id": "H3", "kind": "lead", "text": "silent base and radio loss: frozen with a coordinator minus coordinator > 0",
         "stat": C("std", "frozen-coord", "hierarchy", ms(FAIL2))},
        {"id": "H4", "kind": "eq", "text": "district worlds, 8, 32 and 128 drones: frozen minus earlier setting (no fading)",
         "stat": C("span", "frozen", "con-f0", sp((8, 32, 128)))},
        {"id": "H5", "kind": "eq", "text": "silent base, radio loss, false reports: frozen minus earlier setting "
                                             "(whole-network relay)",
         "stat": C("std", "frozen", "roost-v1", ms(FAIL3))},
        {"id": "H6", "kind": "eq", "text": "four 8-drone missions: frozen with a coordinator minus the earlier "
                                             "NatureSwarm with a coordinator",
         "stat": C("std", "frozen-coord", "adapt-v1", ms(R.MISSIONS))},
    ]
    s6 = cells(eps, norm, "span", "frozen-coord-i5", "frozen-coord", sp((8,))) \
        + cells(eps, norm, "std", "frozen-coord-i5", "frozen-coord", ms(R.MISSIONS))
    q2 = [
        {"id": "S1", "kind": "eq", "text": "fading after 5 minus 10 time steps, 32 and 128 drones",
         "stat": C("span", "frozen-f5", "frozen", sp((32, 128)))},
        {"id": "S2", "kind": "eq", "text": "fading after 20 minus 10 time steps, 32 and 128 drones",
         "stat": C("span", "frozen-f20", "frozen", sp((32, 128)))},
        {"id": "S3", "kind": "eq", "text": "no fading minus fading after 10 time steps, 32 and 128 drones",
         "stat": C("span", "con-f0", "frozen", sp((32, 128)))},
        {"id": "S4", "kind": "eq", "text": "silence 3 minus 6 time steps, four 8-drone missions",
         "stat": C("std", "frozen-coord-s3", "frozen-coord", ms(R.MISSIONS))},
        {"id": "S5", "kind": "eq", "text": "silence 12 minus 6 time steps, four 8-drone missions",
         "stat": C("std", "frozen-coord-s12", "frozen-coord", ms(R.MISSIONS))},
        {"id": "S6", "kind": "eq", "text": "idle threshold 5 minus 9, teams of 8 (district worlds and four missions)",
         "stat": boot(s6)},
        {"id": "S7", "kind": "eq", "text": "idle threshold 17 minus 9, 16 drones (district worlds)",
         "stat": C("span", "frozen-coord-i17", "frozen-coord", sp((16,)))},
    ]
    nat = [{"id": "N1", "kind": "eq", "text": "NatureEnv, 24 missions: version without the two additions minus roost-v3",
            "stat": C("nature", "roost-v3-plain", "roost-v3", lambda c: True)}]
    for fam in (q1, q2, nat):
        family(fam)
    return {"Q1": q1, "Q2": q2, "N": nat}


# ----------------------------------------------------------------------------- secondary tables
def mean_table(eps, norm, part, cells_, arms, models=None) -> dict:
    out = {}
    for c in cells_:
        for a in arms:
            v = [value(eps, norm, (part, c, a, md, s)) for md in (models or R.MODELS)
                 for s in sorted({j[4] for j in eps if j[0] == part})]
            v = [x for x in v if x is not None]
            if v:
                out[f"{c}|{a}"] = [float(np.mean(v)), len(v)]
    return out


def slopes(eps, norm, a, b) -> dict:
    """Change per doubling of (a minus b) over 8, 32, 128 drones: least-squares slope on log2(N / 8) of each world,
    model and seed, then the cluster bootstrap over seeds."""
    cs = []
    x = np.array([0.0, 2.0, 4.0])
    for md in R.MODELS:
        for w in R.WORLDS:
            for s in R.SCALE_SEEDS:
                d = []
                for n in R.SCALE_SIZES:
                    va, vb = value(eps, norm, ("span", (w, n), a, md, s)), value(eps, norm, ("span", (w, n), b, md, s))
                    d.append(None if va is None or vb is None else va - vb)
                if None not in d:
                    cs.append((s, float(np.polyfit(x, np.array(d), 1)[0])))
    return boot(cs)


def switching(eps, part, cells_, arms) -> dict:
    out = {}
    for c in cells_:
        for a in arms:
            rs = [r for j, r in eps.items() if j[0] == part and j[1] == c and j[2] == a and r.get("router")]
            if not rs:
                continue
            n = rs[0].get("n") or 8
            first = [r["router"].get("first_switch") for r in rs if r["router"].get("first_switch") is not None]
            cn = f"{c[0]}-{c[1]}" if isinstance(c, tuple) else c
            out[f"{cn}|{a}"] = {"episodes": len(rs), "with_switch": len(first),
                               "first_switch_median": float(np.median(first)) if first else None,
                               "share_switched": float(np.mean([(r["router"].get("drones_switched") or 0) / n for r in rs])),
                               "central_share": float(np.mean([r["router"].get("central_share") or 0 for r in rs])),
                               "reasons": sorted({x for r in rs for x in (r["router"].get("reasons") or [])})}
    return out


def identical(eps, part, cells_, a, b) -> list:
    """[episodes of a, of which with the same rescues as b on the same cell, model and seed, and no drone switched]"""
    n = same = 0
    for j, r in eps.items():
        if j[0] == part and j[1] in cells_ and j[2] == a:
            o = eps.get((j[0], j[1], b, j[3], j[4]))
            if o is None:
                continue
            n += 1
            same += int(r.get("rescued") == o.get("rescued") and r.get("score") == o.get("score")
                        and not (r.get("router") or {}).get("drones_switched"))
    return [n, same]


def quality(eps) -> dict:
    out = {}
    for j, r in eps.items():
        k = f"{j[0]}|{j[2]}|{j[3]}"
        e = out.setdefault(k, {"episodes": 0, "calls": 0, "parse_failures": 0, "order_failures": 0, "unread_orders": 0,
                               "decisions": 0, "prompt_tokens": 0, "list_usd": 0.0, "api_usd": 0.0})
        llm = r.get("llm") or {}
        e["episodes"] += 1
        e["calls"] += llm.get("calls", 0)
        e["parse_failures"] += llm.get("parse_failures", 0)
        e["order_failures"] += llm.get("order_failures", 0)
        e["prompt_tokens"] += llm.get("prompt_tokens", 0)
        e["list_usd"] += llm.get("cost_usd", 0.0)
        e["api_usd"] += (r.get("api") or {}).get("cost_usd", 0.0)
        cnt = r.get("counts") or {}
        e["unread_orders"] += cnt.get("unread_orders", 0)
        e["decisions"] += cnt.get("decisions", 0)
    return out


def secondary(eps, norm) -> dict:
    sec = {}
    D = lambda part, a, b, sel: boot(cells(eps, norm, part, a, b, sel))   # noqa: E731
    for n in (8, 16, 32, 128):
        one = lambda c, n=n: c[1] == n                                     # noqa: E731
        for a, b in (("frozen", "hierarchy"), ("con-f0", "hierarchy"), ("frozen", "con-f0"), ("frozen", "threshold2-v2"),
                     ("threshold2-v2", "hierarchy"), ("frozen-coord", "hierarchy"), ("frozen-f5", "frozen"),
                     ("frozen-f20", "frozen"), ("frozen-coord-i5", "frozen-coord"), ("frozen-coord-i17", "frozen-coord")):
            sec[f"span|{n}|{a}|{b}"] = D("span", a, b, one)
            for md in R.MODELS:
                sec[f"span|{n}|{a}|{b}|{md}"] = boot(
                    [x for x in cells({k: v for k, v in eps.items() if k[3] == md}, norm, "span", a, b, one)])
            for w in R.WORLDS:
                sec[f"span|{n}|{a}|{b}|{w}"] = D("span", a, b, lambda c, n=n, w=w: c == (w, n))
    for m in R.MISSIONS:
        one = lambda c, m=m: c == m                                        # noqa: E731
        for a, b in (("frozen", "hierarchy"), ("roost-v1", "hierarchy"), ("frozen", "roost-v1"),
                     ("frozen-coord", "hierarchy"), ("adapt-v1", "hierarchy"), ("frozen-coord", "adapt-v1"),
                     ("frozen-coord-s3", "frozen-coord"), ("frozen-coord-s12", "frozen-coord"),
                     ("frozen-coord-i5", "frozen-coord")):
            sec[f"std|{m}|{a}|{b}"] = D("std", a, b, one)
            for md in R.MODELS:
                sec[f"std|{m}|{a}|{b}|{md}"] = boot(
                    cells({k: v for k, v in eps.items() if k[3] == md}, norm, "std", a, b, one))
    for a in ("hierarchy", "frozen", "roost-v1", "frozen-coord", "adapt-v1"):            # loss under each disruption
        for m in FAIL3:
            cs = []
            for md in R.MODELS:
                for s in R.STD_SEEDS:
                    x, y = (value(eps, norm, ("std", "rescue-clustered", a, md, s)), value(eps, norm, ("std", m, a, md, s)))
                    if x is not None and y is not None:
                        cs.append((s, x - y))
            sec[f"loss|{m}|{a}"] = boot(cs)
    fams = R.nature_missions()
    for grp, sel in (("24 missions", lambda c: True), ("nest", lambda c: fams[c] == "nest"),
                     ("migrate", lambda c: fams[c] == "migrate"), ("forage", lambda c: fams[c] == "forage"),
                     ("compete", lambda c: fams[c] == "compete"),
                     ("nest and migrate", lambda c: fams[c] in ("nest", "migrate"))):
        for a, b in (("roost-v3-plain", "roost-v3"), ("roost-v3-plain", "hierarchy"), ("roost-v3", "hierarchy")):
            sec[f"nature|{grp}|{a}|{b}"] = D("nature", a, b, sel)
    for m in fams:
        if fams[m] in ("nest", "migrate"):
            sec[f"nature|{m}|roost-v3-plain|roost-v3"] = D("nature", "roost-v3-plain", "roost-v3", lambda c, m=m: c == m)
    return sec


# ----------------------------------------------------------------------------- report
def render(eps, norm, reg, sec, extra, spend) -> str:
    n_by = {}
    for j in eps:
        n_by[j[0]] = n_by.get(j[0], 0) + 1
    tot = {}
    for j in R.jobs():
        tot[j[0]] = tot.get(j[0], 0) + 1
    L = ["# Round 14, experiment X-2: one frozen NatureSwarm and its sensitivity (registered)", "",
         "Registration: paper_nc/notes/prereg_r14_x2.md. Runner scripts/r14_x2_run.py, analysis scripts/r14_x2.py, "
         "episodes experiments/r14/x2/episodes. Episodes stored: "
         + ", ".join(f"{k} {n_by.get(k, 0)} of {tot[k]}" for k in sorted(tot)) + ". Gemini 2.5 Flash-Lite and Gemini 3.1 "
         "Flash-Lite (NatureEnv: Gemini 2.5 Flash-Lite); seeds 142010-142019 (district worlds), 142110-142121 (8-drone "
         "missions), 142210-142217 (NatureEnv). Differences in percentage points of victims rescued (NatureEnv: score "
         "points) with 95% cluster-bootstrap intervals over seeds. A test is supported only if both Holm-adjusted p "
         "values (bootstrap and t test on per-seed means) are below 0.05.", ""]
    for title, key in (("Question 1: does the frozen configuration keep the lead, and stay within 3 points of the "
                        "earlier setting?", "Q1"),
                       ("Question 2: do the varied settings stay within 3 points of the default?", "Q2"),
                       ("NatureEnv: the version without the two additions", "N")):
        L += [f"## {title}", "",
              "| test | comparison | cells (seeds) | estimate [95% CI] | above / below / equal | bootstrap p (Holm) | "
              "t p (Holm), df | verdict |", "|---|---|---|---|---|---|---|---|"]
        for t in reg[key]:
            st = t["stat"]
            if not st.get("n"):
                L.append(f"| {t['id']} | {t['text']} | 0 | - | - | - | - | no data |")
                continue
            L.append(f"| {t['id']} | {t['text']} | {st['n']} ({st['seeds']}) | {fmt(st)} | {st['above']} / {st['below']} / "
                     f"{st['zero']} | {fp(t['p_boot'])} ({fp(t['holm_boot'])}) | {fp(t['p_t'])} ({fp(t['holm_t'])}), "
                     f"{st['df']} | {t['verdict']} |")
        L.append("")
    L += ["Stated in the registration, not tested: with 32 and 128 drones the three idle thresholds and the three "
          "silence values give the episode of the frozen NatureSwarm without a coordinator (every drone switches at "
          "time step 0); those differences are zero by construction.", ""]
    # same sign as the earlier estimates
    L += ["## Same sign as the earlier estimates (design minus coordinator, points)", "",
          "| comparison | earlier setting, earlier study | earlier setting, these seeds | frozen, these seeds | same sign |",
          "|---|---|---|---|---|"]
    rows = [(f"district worlds, {n} drones", EARLIER[f"scale-{n}"], sec.get(f"span|{n}|con-f0|hierarchy"),
             sec.get(f"span|{n}|frozen|hierarchy")) for n in (8, 32, 128)]
    rows += [(f"{LABEL[m]} ({m})", EARLIER[m], sec.get(f"std|{m}|roost-v1|hierarchy"), sec.get(f"std|{m}|frozen|hierarchy"))
             for m in FAIL3]
    for name, old, e, f in rows:
        same = "-" if not f or not f.get("n") else ("yes" if (f["mean"] > 0) == (old > 0) else "no")
        L.append(f"| {name} | {old:+.1f} | {fmt(e)} | {fmt(f)} | {same} |")
    L.append("")
    # scale tables
    L += ["## District worlds: victims rescued (mean of both worlds and models; episodes)", "",
          "| drones | " + " | ".join(NAMES[a] for a in R.SCALE_ARMS) + " |", "|---|" + "---|" * len(R.SCALE_ARMS)]
    for n in R.SCALE_SIZES:
        row = []
        for a in R.SCALE_ARMS:
            v = [value(eps, norm, ("span", (w, n), a, md, s)) for w in R.WORLDS for md in R.MODELS for s in R.SCALE_SEEDS]
            v = [x for x in v if x is not None]
            row.append(f"{np.mean(v):.3f} ({len(v)})" if v else "-")
        L.append(f"| {n} | " + " | ".join(row) + " |")
    L += ["", "| drones | frozen minus coordinator | earlier setting minus coordinator | frozen minus earlier setting | "
          "frozen minus response-threshold drones | " + " | ".join(f"frozen minus coordinator, {md}" for md in R.MODELS)
          + " |", "|---|---|---|---|---|" + "---|" * len(R.MODELS)]
    for n in R.SCALE_SIZES:
        L.append(f"| {n} | {fmt(sec[f'span|{n}|frozen|hierarchy'])} | {fmt(sec[f'span|{n}|con-f0|hierarchy'])} | "
                 f"{fmt(sec[f'span|{n}|frozen|con-f0'])} | {fmt(sec[f'span|{n}|frozen|threshold2-v2'])} | "
                 + " | ".join(fmt(sec[f'span|{n}|frozen|hierarchy|{md}']) for md in R.MODELS) + " |")
    L += ["", f"Change per doubling of team size (8, 32, 128 drones), frozen minus coordinator: {fmt(extra['slope_frozen'])}; "
          f"earlier setting minus coordinator: {fmt(extra['slope_earlier'])}; response-threshold drones minus "
          f"coordinator: {fmt(extra['slope_threshold'])}.", ""]
    L += ["## Fading (32 and 128 drones; difference from fading after 10 time steps)", "",
          "| drones | fading after 5 | fading after 20 | no fading |", "|---|---|---|---|"]
    for n in R.FADE_SIZES:
        nf = sec[f"span|{n}|frozen|con-f0"]
        neg = dict(nf, mean=-nf["mean"], lo=-nf["hi"], hi=-nf["lo"]) if nf.get("n") else nf
        L.append(f"| {n} | {fmt(sec[f'span|{n}|frozen-f5|frozen'])} | {fmt(sec[f'span|{n}|frozen-f20|frozen'])} | {fmt(neg)} |")
    L += ["", "## Idle threshold (difference from the default of 9)", "",
          "| cells | idle threshold 5 | idle threshold 17 |", "|---|---|---|",
          f"| district worlds, 8 drones | {fmt(sec['span|8|frozen-coord-i5|frozen-coord'])} | identical by construction |",
          f"| district worlds, 16 drones | identical by construction | {fmt(sec['span|16|frozen-coord-i17|frozen-coord'])} |",
          "| district worlds, 32 and 128 drones | identical by construction | identical by construction |"]
    for m in R.MISSIONS:
        L.append(f"| {LABEL[m]} ({m}) | {fmt(sec[f'std|{m}|frozen-coord-i5|frozen-coord'])} | identical by construction |")
    L += ["", "## 8-drone missions: victims rescued (both models; episodes)", "",
          "| mission | " + " | ".join(NAMES[a] for a in R.STD_ARMS) + " |", "|---|" + "---|" * len(R.STD_ARMS)]
    for m in R.MISSIONS:
        row = []
        for a in R.STD_ARMS:
            v = extra["std_means"].get(f"{m}|{a}")
            row.append(f"{v[0]:.3f} ({v[1]})" if v else "-")
        L.append(f"| {LABEL[m]} | " + " | ".join(row) + " |")
    L += ["", "| mission | frozen minus coordinator | earlier setting minus coordinator | frozen minus earlier setting | "
          "frozen with a coordinator minus coordinator | earlier with a coordinator minus coordinator | silence 3 minus 6 | "
          "silence 12 minus 6 |", "|---|---|---|---|---|---|---|---|"]
    for m in R.MISSIONS:
        L.append(f"| {LABEL[m]} | {fmt(sec[f'std|{m}|frozen|hierarchy'])} | {fmt(sec[f'std|{m}|roost-v1|hierarchy'])} | "
                 f"{fmt(sec[f'std|{m}|frozen|roost-v1'])} | {fmt(sec[f'std|{m}|frozen-coord|hierarchy'])} | "
                 f"{fmt(sec[f'std|{m}|adapt-v1|hierarchy'])} | {fmt(sec[f'std|{m}|frozen-coord-s3|frozen-coord'])} | "
                 f"{fmt(sec[f'std|{m}|frozen-coord-s12|frozen-coord'])} |")
    L += ["", "Loss under each disruption (no failure minus the mission, same model and seed):", "",
          "| arm | " + " | ".join(LABEL[m] for m in FAIL3) + " |", "|---|" + "---|" * len(FAIL3)]
    for a in ("hierarchy", "frozen", "roost-v1", "frozen-coord", "adapt-v1"):
        L.append(f"| {NAMES[a]} | " + " | ".join(fmt(sec[f'loss|{m}|{a}']) for m in FAIL3) + " |")
    L += ["", "Switching (episodes; episodes with a switch; median time step of the first switch; mean share of drones "
          "switched; signals):", "", "| cell | arm | episodes | with a switch | first switch | share switched | signals |",
          "|---|---|---|---|---|---|---|"]
    for k, v in extra["switching"].items():
        c, a = k.split("|")
        L.append(f"| {c} | {NAMES.get(a, a)} | {v['episodes']} | {v['with_switch']} | {v['first_switch_median']} | "
                 f"{v['share_switched']:.2f} | {', '.join(v['reasons']) or '-'} |")
    L += ["", "Episodes equal to the coordinator's on the same seed with no drone switched (calls replayed from the "
          "cache; reported as identical, not as evidence): "
          + "; ".join(f"{k}: {v[1]} of {v[0]}" for k, v in extra["identical"].items()) + ".", ""]
    L += ["## NatureEnv (Gemini 2.5 Flash-Lite; normalized score, points)", "",
          "| missions | without the additions minus roost-v3 | without the additions minus coordinator | roost-v3 minus "
          "coordinator |", "|---|---|---|---|"]
    for grp in ("24 missions", "nest and migrate", "nest", "migrate", "forage", "compete"):
        L.append(f"| {grp} | {fmt(sec[f'nature|{grp}|roost-v3-plain|roost-v3'])} | "
                 f"{fmt(sec[f'nature|{grp}|roost-v3-plain|hierarchy'])} | {fmt(sec[f'nature|{grp}|roost-v3|hierarchy'])} |")
    L += ["", "By mission (without the additions minus roost-v3): "
          + "; ".join(f"{k.split('|')[1]} {fmt(v)}" for k, v in sec.items()
                      if k.startswith("nature|") and k.endswith("|roost-v3-plain|roost-v3")
                      and k.split("|")[1] in R.nature_missions()) + ".", ""]
    L += ["## Replies that could not be read, calls and price by arm", "",
          "| part | arm | model | episodes | calls per episode | unparsed replies per call | unusable orders per order | "
          "list price per episode (US$) |", "|---|---|---|---|---|---|---|---|"]
    for k, v in sorted(extra["quality"].items()):
        part, arm, md = k.split("|")
        orders = v["decisions"] if arm == "hierarchy" else 0
        L.append(f"| {part} | {arm} | {md} | {v['episodes']} | {v['calls'] / v['episodes']:.0f} | "
                 f"{v['parse_failures'] / max(1, v['calls']):.3f} | "
                 + (f"{v['unread_orders'] / orders:.3f}" if orders else "-") + f" | {v['list_usd'] / v['episodes']:.4f} |")
    L += ["", f"API spend (ledger, smoke test included): US${spend:.2f} (cap US$150).", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default=str(R.OUT / "episodes"))
    ap.add_argument("--out", default=str(R.OUT))
    a = ap.parse_args()
    eps = load(Path(a.episodes))
    norm = nature_norm(eps)
    reg = registered(eps, norm)
    sec = secondary(eps, norm)
    extra = {"slope_frozen": slopes(eps, norm, "frozen", "hierarchy"),
             "slope_earlier": slopes(eps, norm, "con-f0", "hierarchy"),
             "slope_threshold": slopes(eps, norm, "threshold2-v2", "hierarchy"),
             "std_means": mean_table(eps, norm, "std", R.MISSIONS, R.STD_ARMS),
             "switching": {**switching(eps, "std", R.MISSIONS, ["frozen-coord", "adapt-v1", "frozen-coord-s3",
                                                               "frozen-coord-s12"]),
                           **switching(eps, "span", [(w, 8) for w in R.WORLDS], ["frozen-coord"]),
                           **switching(eps, "span", [(w, 16) for w in R.WORLDS], ["frozen-coord-i17"])},
             "identical": {"frozen-coord, 8 district drones": identical(eps, "span", [(w, 8) for w in R.WORLDS],
                                                                        "frozen-coord", "hierarchy"),
                           "idle threshold 17, 16 district drones": identical(eps, "span", [(w, 16) for w in R.WORLDS],
                                                                              "frozen-coord-i17", "hierarchy"),
                           "frozen-coord, 8-drone missions": identical(eps, "std", R.MISSIONS, "frozen-coord", "hierarchy")},
             "quality": quality(eps)}
    spend = R.spent() if Path(a.episodes) == R.OUT / "episodes" else 0.0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"episodes": len(eps), "registered": reg, "secondary": sec,
                                                   "extra": extra, "spend": spend}, indent=1, default=str))
    text = render(eps, norm, reg, sec, extra, spend)
    (out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
