"""Analysis of round 3 of the search-methods study (rescueenv/evo_methods3.py; protocol
registrations/evo_dev_protocol3.md).

  python3 scripts/nc_evo_methods3.py pilot     the pilot table and its two rules (headroom, heterogeneity)
  python3 scripts/nc_evo_methods3.py dev       the development table: per method or version and line, the winners'
                                               mean fraction rescued on the development evaluation worlds per regime,
                                               J (mean over regimes), the difference to the strongest baseline with a
                                               bootstrap interval, regimes ahead, the target, training fitness of the
                                               winner (winner's curse), cost and operator calls
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from natureswarm.rescueenv import evo_methods3 as M3  # noqa: E402

OUT = ROOT / "experiments/nc/evo_methods3"
BASELINES = ["A", "D", "E", "G"]
TARGET = 0.03


def evals(phase: str) -> dict:
    out = {}
    for p in (OUT / phase / "eval").glob("*/*/line*.json"):
        e = json.loads(p.read_text())
        out[(e["method"], e["regime"], int(e["line"]))] = e
    return out


def lines(phase: str) -> dict:
    out = {}
    for p in (OUT / phase / "lines").glob("*/*/line*.json"):
        h = json.loads(p.read_text())
        out[(h["method"], h["regime"], int(h["line"]))] = h
    return out


def ops_rows(phase: str) -> dict:
    out = defaultdict(list)
    for p in (OUT / phase / "ops").glob("*/*/line*.jsonl"):
        m, r = p.parent.parent.name, p.parent.name
        ln = int(p.name[4:].split(".")[0])
        out[(m, r, ln)] = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return out


def per_seed(EV, m, lns, r) -> dict:
    """Per evaluation world: the mean over the method's line winners (lines in lns that exist)."""
    es = [EV[(m, r, ln)] for ln in lns if (m, r, ln) in EV]
    if not es:
        return {}
    seeds = sorted(set.intersection(*[set(e["scores"]) for e in es]))
    return {s: float(np.mean([e["scores"][s] for e in es])) for s in seeds}


def J(EV, m, lns, regimes=M3.DEV_REGIMES3):
    ms = [per_seed(EV, m, lns, r) for r in regimes]
    if any(not x for x in ms):
        return np.nan, {}
    by = {r: float(np.mean(list(x.values()))) for r, x in zip(regimes, ms)}
    return float(np.mean(list(by.values()))), by


def boot_diff(EV, a, b, lns, B=5000, seed=0):
    """J(a) - J(b) with a bootstrap over evaluation worlds within each regime (paired by world)."""
    rng = np.random.default_rng(seed)
    ds = []
    for r in M3.DEV_REGIMES3:
        pa, pb = per_seed(EV, a, lns, r), per_seed(EV, b, lns, r)
        s = sorted(set(pa) & set(pb))
        ds.append(np.array([pa[x] - pb[x] for x in s]))
    if any(len(d) == 0 for d in ds):
        return np.nan, np.nan, np.nan
    est = float(np.mean([d.mean() for d in ds]))
    bs = [np.mean([d[rng.integers(0, len(d), len(d))].mean() for d in ds]) for _ in range(B)]
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def strongest(EV) -> tuple:
    js = {m: J(EV, m, (0, 1))[0] for m in BASELINES}
    js = {m: v for m, v in js.items() if np.isfinite(v)}
    return (max(js, key=js.get), js) if js else (None, js)


def dev_rows(phase="dev3"):
    EV, H, OP = evals(phase), lines(phase), ops_rows(phase)
    sb, js = strongest(EV)
    methods = sorted({k[0] for k in EV}, key=lambda m: (m not in BASELINES, BASELINES.index(m) if m in BASELINES else 0, m))
    rows = []
    for m in methods:
        for lns, lab in (((0,), "0"), ((1,), "1"), ((0, 1), "0,1")):
            if not all((m, r, ln) in EV for r in M3.DEV_REGIMES3 for ln in lns):
                continue
            j, by = J(EV, m, lns)
            row = {"method": m, "lines": lab, "J": j, "by": by}
            if sb and m != sb and all((sb, r, ln) in EV for r in M3.DEV_REGIMES3 for ln in lns):
                jb, byb = J(EV, sb, lns)
                est, lo, hi = boot_diff(EV, m, sb, lns)
                ahead = sum(by[r] > byb[r] for r in M3.DEV_REGIMES3)
                row.update(diff=est, lo=lo, hi=hi, ahead=ahead, target=bool(est >= TARGET and ahead >= 2))
            hs = [H[(m, r, ln)] for r in M3.DEV_REGIMES3 for ln in lns if (m, r, ln) in H]
            row["train_winner"] = float(np.mean([h["winner"]["fitness"] for h in hs])) if hs else np.nan
            row["castes"] = float(np.mean([M3.n_castes(h["winner"]["genome"]) for h in hs])) if hs else np.nan
            ops = [o for r in M3.DEV_REGIMES3 for ln in lns for o in OP.get((m, r, ln), [])]
            row["ops_calls"] = len(ops) / max(1, len(lns))
            row["ops_usd"] = sum(o.get("api_usd", 0.0) for o in ops) / max(1, len(lns))
            rows.append(row)
    return rows, sb, js


def dev_markdown(phase="dev3") -> str:
    rows, sb, js = dev_rows(phase)
    out = [f"Strongest baseline (two-line J): {sb} " + ", ".join(f"{m} {v:.3f}" for m, v in sorted(js.items())), "",
           "| method | lines | " + " | ".join(M3.DEV_REGIMES3) + " | J | minus strongest [95% CI] | regimes ahead | "
           "target | winner training fitness | winner castes | operator calls per line-triple | operator $ |",
           "|---" * (10 + len(M3.DEV_REGIMES3)) + "|"]
    for x in rows:
        d = (f"{x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]" if "diff" in x else "-")
        out.append(f"| {x['method']} | {x['lines']} | " + " | ".join(f"{x['by'][r]:.3f}" for r in M3.DEV_REGIMES3)
                   + f" | {x['J']:.3f} | {d} | {x.get('ahead', '-')} | {'yes' if x.get('target') else ('no' if 'target' in x else '-')}"
                   f" | {x['train_winner']:.3f} | {x['castes']:.2f} | {x['ops_calls']:.0f} | {x['ops_usd']:.2f} |")
    return "\n".join(out)


def pilot_markdown() -> str:
    P = json.loads((OUT / "pilot.json").read_text())
    out = ["| regime | design | worlds | mean fraction rescued |", "|---|---|---|---|"]
    rules = []
    for reg, ds in sorted(P.items()):
        means = {n: float(np.mean(list(v.values()))) for n, v in ds.items()}
        for n, v in ds.items():
            out.append(f"| {reg} | {n} | {len(v)} | {means[n]:.3f} |")
        one = max(means[n] for n in means if n in ("roost-v1", "mosaic-fade10", "one-caste-crowd2-fade15"))
        multi = max(means[n] for n in means if n not in ("roost-v1", "mosaic-fade10", "one-caste-crowd2-fade15"))
        rules.append(f"{reg}: best design {max(means.values()):.3f} (headroom rule: {'replace' if max(means.values()) >= 0.85 else 'keep'}); "
                     f"best caste design {multi:.3f} vs best one-caste design {one:.3f} ({'castes ahead' if multi > one else 'not ahead'})")
    return "\n".join(out + [""] + rules)


# ----------------------------------------------------------------------------- confirmation (prereg_evo_methods3.md)
RESULTS = ROOT / "experiments/RESULTS_NC.md"
HEAD = ("## Round 3: a caste genome and a colony evolver that joins the operator model with selection and heredity "
        "(development, then a pre-registered confirmation)")
OURS, NOHER = "colony3-v6", "colony3-v6-noheredity"
LABEL = {OURS: "colony evolver v6 (ours)", NOHER: "v6 without heredity (ablation arm)", "E": "E islands (FunSearch/AlphaEvolve-style)",
         "G": "G reflective (GEPA-style)", "A": "A truncation evolution", "D": "D designer (ADAS-style)"}
PRED = [("P1", OURS, "E", M3.DEV_REGIMES3), ("P2", OURS, "G", M3.DEV_REGIMES3), ("P3", OURS, NOHER, M3.DEV_REGIMES3),
        ("P4", OURS, "E", [M3.TRANSFER3])]


RLABEL_IN_FORCE = {"K1": M3.RLABEL3["K1"],
                   "K2": "K2 failures, harder variant (8 drones; base silent, 2-cell radios, two faulty drones, 6 phantoms)",
                   "K3": "K3 sparse victims and fire, harder variant (8 drones; 4-cell radios, fire p 0.08, base silent)",
                   "Z": M3.RLABEL3["Z"]}


def conf_plan() -> dict:
    return json.loads((OUT / "conf_plan.json").read_text())


def heldout(EV, m, r, lns) -> dict:
    return per_seed(EV, m, lns, r)


def diff_units(EV, a, b, la, lb, regimes) -> dict:
    """Per held-out world label: the mean over the regimes of (a's mean over its line winners - b's)."""
    per = []
    for r in regimes:
        pa, pb = heldout(EV, a, r, la), heldout(EV, b, r, lb)
        per.append({s: pa[s] - pb[s] for s in set(pa) & set(pb)})
    labels = sorted(set.intersection(*[set(x) for x in per])) if per and all(per) else []
    return {s: float(np.mean([x[s] for x in per])) for s in labels}


def one_sided(vals: list, B: int = 10000, seed: int = 0) -> dict:
    """(a) bootstrap over world labels: p = max(share of resampled means <= 0, 1/B); (b) one-sample t test."""
    from scipy import stats
    v = np.asarray(vals, float)
    n = len(v)
    if n < 2:
        return {"n": n, "est": float(v.mean()) if n else np.nan, "lo": np.nan, "hi": np.nan, "p_a": np.nan,
                "t": np.nan, "df": np.nan, "p_b": np.nan, "p2": np.nan}
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, n, (B, n))].mean(1)
    sd = v.std(ddof=1)
    t = v.mean() / (sd / np.sqrt(n)) if sd > 0 else (np.inf if v.mean() > 0 else -np.inf)
    return {"n": n, "est": float(v.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
            "p_a": float(max((bs <= 0).mean(), 1.0 / B)), "t": float(t), "df": n - 1,
            "p_b": float(stats.t.sf(t, n - 1)) if np.isfinite(t) else (0.0 if t > 0 else 1.0),
            "p2": float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))}


def holm(ps: list) -> list:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [np.nan] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = run
    return out


def conf_tests(EV, plan, B=10000) -> list:
    L = {m: list(range(n)) for m, n in plan["lines"].items()}
    rows = []
    for name, a, b, regs in PRED:
        d = diff_units(EV, a, b, L[a], L[b], regs)
        x = one_sided(list(d.values()), B)
        x.update(test=name, a=a, b=b, regimes="+".join(regs))
        rows.append(x)
    for key in ("p_a", "p_b"):
        hs = holm([r[key] for r in rows])
        for r, h in zip(rows, hs):
            r["holm_" + key[-1]] = h
    for r in rows:
        ok_a, ok_b = r["holm_a"] < 0.05, r["holm_b"] < 0.05
        r["verdict"] = ("supported" if ok_a and ok_b and r["est"] > 0 else
                        "bootstrap only" if ok_a and r["est"] > 0 else "not supported")
    return rows


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def pf(p):
    return "-" if not np.isfinite(p) else ("<0.0001" if p < 1e-4 else f"{p:.4f}")


def conf_markdown(B=10000) -> tuple:
    plan = conf_plan()
    EV, H, OP = evals("conf3"), lines("conf3"), ops_rows("conf3")
    L = {m: list(range(n)) for m, n in plan["lines"].items()}
    P = conf_tests(EV, plan, B)
    out = [HEAD, "",
           ("Protocols: paper_nc/notes/evo_dev_protocol3.md (development; committed before any round-3 model call) and "
            "paper_nc/notes/prereg_evo_methods3.md (confirmation; committed before any confirmation call). Code: "
            "rescueenv/evo_methods3.py, scripts/nc_evo_methods3_run.py, scripts/nc_evo_methods3.py, "
            "tests/test_evo_methods3.py; data experiments/nc/evo_methods3; development log dev_log.md there. Teams: Gemini "
            "2.5 Flash-Lite; operator model Gemini 4 Argon (Google's Gemini API). Genome v3: the round-1/2 genes plus "
            "1-3 castes for the Mosaic channel with numeric genes and a role note (the 161 old designs an exact "
            "subspace). Budget 96 episodes per line for every method. Regimes in force: "
            + "; ".join(RLABEL_IN_FORCE[r] for r in M3.ALL_REGIMES3)
            + " (K2 and K3 are the harder variants that the pilot's headroom rule put in place of the first ones). "
              "Changes and deviations: section 10 of each protocol."), ""]
    out += ["### Development (exploratory; development evaluation worlds 500-509)", "",
            "Pilot, baselines, the 12 versions and the ablations of the frozen version (J: mean over K1-K3 of the line "
            "winners' mean fraction rescued; the target was J at least 0.03 above the strongest baseline, E, and ahead "
            "in 2 of 3 regimes; no version met it, and colony3-v6, the best of 12 on line 0, was frozen by the rule, "
            "so its development lead is optimistic):", ""]
    out += [x for x in dev_markdown().split("\n")] + [""]
    out += ["### Registered tests (confirmation; held-out worlds 200-211)", "",
            ("Units: held-out worlds; per world, a method's mean over its line winners minus the comparator's; pooled "
             "tests average K1-K3 per world (the regimes share the world labels). (a) bootstrap over the 12 world "
             "labels (10,000 resamples), one-sided; (b) one-sample t test. Holm over P1-P4 within each test. "
             "Supported: both Holm-adjusted p below 0.05 and the estimate above 0."), ""]
    out += ["| test | prediction | worlds | estimate [95% CI] | p(a) | Holm p(a) | t | df | p(b) | Holm p(b) | verdict |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in P:
        out.append(f"| {x['test']} | {LABEL[x['a']]} minus {LABEL[x['b']]}, {x['regimes']}, > 0 | {x['n']} | "
                   f"{s3(x['est'])} [{s3(x['lo'])}, {s3(x['hi'])}] | {pf(x['p_a'])} | {pf(x['holm_a'])} | "
                   f"{x['t']:.2f} | {x['df']} | {pf(x['p_b'])} | {pf(x['holm_b'])} | {x['verdict']} |")
    out += ["", "### Held-out fraction rescued (mean over the line winners; 95% bootstrap interval over worlds)", "",
            "| method | lines | " + " | ".join(M3.ALL_REGIMES3) + " | mean K1-K3 | winners' training fitness |",
            "|---|---|" + "---|" * len(M3.ALL_REGIMES3) + "---|---|"]
    rng = np.random.default_rng(1)
    for m in plan["lines"]:
        cells, pooled = [], []
        for r in M3.ALL_REGIMES3:
            v = np.array(list(heldout(EV, m, r, L[m]).values()))
            if len(v):
                bs = v[rng.integers(0, len(v), (5000, len(v)))].mean(1)
                cells.append(f"{v.mean():.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
                if r != M3.TRANSFER3:
                    pooled.append(v.mean())
            else:
                cells.append("-")
        tw = [H[(m, r, ln)]["winner"]["fitness"] for r in M3.ALL_REGIMES3 for ln in L[m] if (m, r, ln) in H]
        out.append(f"| {LABEL[m]} | {len(L[m])} | " + " | ".join(cells) + f" | {f3(np.mean(pooled) if pooled else np.nan)} | "
                   f"{f3(np.mean(tw) if tw else np.nan)} |")
    out += ["", "### Secondary (uncorrected): every pairwise difference, pooled K1-K3 and in Z (two-sided)", "",
            "| difference | pooled K1-K3 [95% CI] | p (two-sided) | Z [95% CI] | p (two-sided) |", "|---|---|---|---|---|"]
    ms = list(plan["lines"])
    for i, a in enumerate(ms):
        for b in ms[i + 1:]:
            xp = one_sided(list(diff_units(EV, a, b, L[a], L[b], M3.DEV_REGIMES3).values()), B)
            xz = one_sided(list(diff_units(EV, a, b, L[a], L[b], [M3.TRANSFER3]).values()), B)
            out.append(f"| {a} - {b} | {s3(xp['est'])} [{s3(xp['lo'])}, {s3(xp['hi'])}] | {pf(xp['p2'])} | "
                       f"{s3(xz['est'])} [{s3(xz['lo'])}, {s3(xz['hi'])}] | {pf(xz['p2'])} |")
    out += ["", "### Search cost and winners", "", "| method | regime | operator calls per line | operator $ per line | "
            "winners' castes | winners |", "|---|---|---|---|---|---|"]
    for m in ms:
        for r in M3.ALL_REGIMES3:
            hs = [H[(m, r, ln)] for ln in L[m] if (m, r, ln) in H]
            if not hs:
                continue
            op = [OP.get((m, r, ln), []) for ln in L[m]]
            out.append(f"| {m} | {r} | {np.mean([len(o) for o in op]):.0f} | "
                       f"{np.mean([sum(x.get('api_usd', 0.0) for x in o) for o in op]):.2f} | "
                       f"{', '.join(str(M3.n_castes(h['winner']['genome'])) for h in hs)} | "
                       f"{'; '.join(h['winner']['key'] for h in hs)} |")
    out += ["", interpretation(P), "", spend_markdown()]
    return "\n".join(out), P


INTERP = {
    (True, True): "the colony evolver beats the strongest LLM-guided baseline, and its inherited, nature-inspired "
                  "mechanisms add value beyond the operator model inside the same engine",
    (True, False): "the colony evolver beats the strongest LLM-guided baseline, but the advantage is not shown to come "
                   "from heredity: the engine with the operator model alone is not detectably worse, so the gain is "
                   "attributed to the engine's selection and re-evaluated winner choice with the operator model",
    (False, True): "heredity adds value inside the engine, but the full method does not detectably beat the strongest "
                   "LLM-guided baseline",
    (False, False): "no detectable advantage over the strongest LLM-guided baseline and no detectable contribution of "
                    "heredity at this budget; the development lead (the best of 12 versions) did not replicate",
}


def interpretation(P) -> str:
    v = {x["test"]: x["verdict"] == "supported" for x in P}
    key = (v.get("P1", False), v.get("P3", False))
    txt = (f"### Registered interpretation\n\nOutcome: P1 {'holds' if key[0] else 'does not hold'}, P3 "
           f"{'holds' if key[1] else 'does not hold'}: {INTERP[key]}. P2 (against G) "
           f"{'holds' if v.get('P2') else 'does not hold'}; transfer P4 (against E in Z) "
           f"{'holds' if v.get('P4') else 'does not hold'}.")
    return txt


def spend_markdown() -> str:
    import nc_evo_methods_run as R
    LED = OUT / "spend.jsonl"
    pl, dv, cf = (R.spent(ph, path=LED) for ph in ("pilot3", "dev3", "conf3"))
    return (f"### Spend\n\nRound 3 (ledger experiments/nc/evo_methods3/spend.jsonl): pilot US${pl:.2f}, development "
            f"US${dv:.2f}, confirmation US${cf:.2f}, total US${pl + dv + cf:.2f} (round cap US$300). Study total with "
            f"rounds 1-2 (US$306.71 + US$124.03): US${306.71 + 124.03 + pl + dv + cf:.2f}.")


def append(md: str):
    text = RESULTS.read_text()
    if HEAD + "\n" in text:
        raise SystemExit(f"{HEAD} already in {RESULTS}")
    RESULTS.write_text(text.rstrip("\n") + "\n\n" + md.rstrip("\n") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "dev", "conf"])
    ap.add_argument("--append", action="store_true")
    a = ap.parse_args()
    if a.cmd == "conf":
        md, _ = conf_markdown()
        print(md)
        if a.append:
            append(md)
        return
    print(pilot_markdown() if a.cmd == "pilot" else dev_markdown())


if __name__ == "__main__":
    main()
