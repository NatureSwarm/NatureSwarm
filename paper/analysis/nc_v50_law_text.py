#!/usr/bin/env python
"""v50 S10: the span-of-control law in the text task, an analysis of STORED episodes (no model call).
Pre-registration: registrations/prereg_v50_law_text-task.md  (registrations/prereg_v50_law-text-task.md).
Subcommands: predict (loads only N <= 16, writes predictions.json), evaluate (loads N = 32, 64), append (RESULTS_NC.md)."""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse, glob, hashlib, json, math, sys
from pathlib import Path
import numpy as np

ROOT = paper_root()
OUTDIR = ROOT / "experiments/nc/v50/law-text-task"
SETS = {"clean": ROOT / "experiments/nc/text_task_clean/episodes", "original": ROOT / "experiments/nc/text_task/episodes"}
MODELS = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
          "or_openai_gpt-oss-20b": "gpt-oss 20B"}
ARGON = "or_google_gemini-4-argon"
CAL, TEST = (4, 8, 16), (32, 64)
TAU, TAU_SHARP, Z95, B = 0.0663, 0.0164, 1.959963984540054, 10000
N0 = 4


def x_of(n):
    return math.log2(float(n) / N0)


def load(ep: Path, model: str, design: str, sizes) -> dict:
    """{N: {inst: mean over team seeds of accuracy}}; reads only the n<N> directories of the requested sizes."""
    out = {}
    for n in sizes:
        per = {}
        for f in sorted(glob.glob(str(ep / model / design / f"n{n}" / "*.json"))):
            r = json.load(open(f))
            assert r["n"] == n
            per.setdefault(r["inst"], []).append(r["accuracy"])
        if per:
            out[n] = {i: float(np.mean(v)) for i, v in per.items()}
    return out


def inst_matrix(cur: dict, sizes) -> tuple:
    insts = sorted(set.intersection(*[set(cur[n]) for n in sizes]))
    return insts, np.array([[cur[n][i] for i in insts] for n in sizes], float)   # sizes x instances


def law_fit(ns, D) -> tuple:
    x = np.array([x_of(n) for n in ns]); y = np.array(D, float)
    b1, b0 = np.polyfit(x, y, 1)
    return float(b0), float(-b1)


def law_nstar(D4, beta) -> tuple:
    if D4 <= 0:
        return float(N0), "below"
    if beta <= 0:
        return float("inf"), "never"
    return N0 * 2 ** (D4 / beta), "in"


def boot_fits(M: np.ndarray, ns, B=B, seed=0) -> np.ndarray:
    """Instance-cluster bootstrap: the same instance draw at every size, law refitted."""
    rng = np.random.default_rng(seed)
    k = M.shape[1]
    out = []
    for _ in range(B):
        idx = rng.integers(0, k, k)
        out.append(law_fit(ns, M[:, idx].mean(axis=1)))
    return np.array(out, float)


def predictive(D4, beta, fits, tau, n, seed=1) -> dict:
    rng = np.random.default_rng(seed)
    x = x_of(n)
    samp = fits[:, 0] - fits[:, 1] * x
    full = samp + rng.normal(0.0, tau, len(samp)) * (x - 2.0)
    pt = D4 - beta * x
    se = float(np.std(samp, ddof=1))
    half = Z95 * math.sqrt(se ** 2 + (tau * (x - 2.0)) ** 2)
    return {"n": n, "point": pt, "se_fit": se, "pi": [pt - half, pt + half],
            "pi_sampling": [float(np.percentile(samp, 2.5)), float(np.percentile(samp, 97.5))],
            "p_negative": float(np.mean(full < 0))}


def category_draws(fits, tau, seed=2) -> dict:
    """Category of N* in each predictive draw (piecewise line, slope error beyond 16 agents)."""
    rng = np.random.default_rng(seed)
    cnt = {"below": 0, "in": 0, "never": 0}
    for (D4, beta), dl in zip(fits, rng.normal(0.0, tau, len(fits))):
        if D4 <= 0:
            cnt["below"] += 1; continue
        d2 = D4 - 2 * beta
        if d2 <= 0:
            cnt["in"] += 1; continue
        cnt["never" if beta + dl <= 0 else "in"] += 1
    t = sum(cnt.values())
    return {k: v / t for k, v in cnt.items()}


def lin_n_pred(ns, D, n):
    b1, b0 = np.polyfit(np.array(ns, float), np.array(D, float), 1)
    return float(b0 + b1 * n)


def calib(ep: Path, model: str, ds: str) -> dict:
    """Everything computed from N <= 16 only."""
    co, nb = load(ep, model, "coordinator", CAL), load(ep, model, "neighbour", CAL)
    ic, Mc = inst_matrix(co, CAL); inn, Mn = inst_matrix(nb, CAL)
    assert ic == inn
    M = Mc - Mn
    D = M.mean(axis=1)
    D4, beta = law_fit(CAL, D)
    fits = boot_fits(M, CAL)
    fa, fb = law_fit(CAL, Mc.mean(axis=1))
    cfits = boot_fits(Mc, CAL)
    cat_pt = law_nstar(D4, beta)
    d = {"model": model, "dataset": ds, "instances": ic, "cal_D": {str(n): float(v) for n, v in zip(CAL, D)},
         "cal_coord": {str(n): float(v) for n, v in zip(CAL, Mc.mean(axis=1))},
         "cal_nbr": {str(n): float(v) for n, v in zip(CAL, Mn.mean(axis=1))},
         "D4": D4, "beta": beta, "D4_ci": [float(np.percentile(fits[:, 0], q)) for q in (2.5, 97.5)],
         "beta_ci": [float(np.percentile(fits[:, 1], q)) for q in (2.5, 97.5)],
         "coord_A4": fa, "coord_b": fb, "coord_b_ci": [float(np.percentile(cfits[:, 1], q)) for q in (2.5, 97.5)],
         "nstar": [cat_pt[0] if math.isfinite(cat_pt[0]) else "inf", cat_pt[1]],
         "category_probs": category_draws(fits, TAU), "pred": {}, "_fits": fits}
    for n in TEST:
        pr = predictive(D4, beta, fits, TAU, n)
        pr["pi_sharp"] = [pr["point"] - Z95 * math.sqrt(predictive(D4, beta, fits, TAU_SHARP, n)["se_fit"] ** 2 + (TAU_SHARP * (x_of(n) - 2)) ** 2),
                          pr["point"] + Z95 * math.sqrt(predictive(D4, beta, fits, TAU_SHARP, n)["se_fit"] ** 2 + (TAU_SHARP * (x_of(n) - 2)) ** 2)]
        pr["persistence"] = float(D[-1])
        pr["linear_n"] = lin_n_pred(CAL, D, n)
        pr["coord_point"] = fa - fb * x_of(n)
        d["pred"][str(n)] = pr
    sol = load(ep, model, "solitary", CAL)
    d["solitary_cal"] = float(np.mean([np.mean(list(sol[n].values())) for n in CAL])) if sol else None
    return d


def predict_all() -> dict:
    res = {}
    for ds, ep in SETS.items():
        res[ds] = {m: calib(ep, m, ds) for m in MODELS}
        for m in MODELS:                                  # common slope: the mean beta of the other two models
            others = [res[ds][o]["beta"] for o in MODELS if o != m]
            cb = float(np.mean(others))
            for n in TEST:
                res[ds][m]["pred"][str(n)]["common_slope"] = res[ds][m]["D4"] - cb * x_of(n)
            res[ds][m]["common_beta"] = cb
    return res


def strip(res):
    return {ds: {m: {k: v for k, v in d.items() if k != "_fits"} for m, d in r.items()} for ds, r in res.items()}


def cmd_predict(args):
    res = strip(predict_all())
    out = {"written_by": "scripts/nc_v50_law_text.py predict", "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "tau": TAU, "tau_sharp": TAU_SHARP, "boot": B, "sizes_loaded": list(CAL), "predictions": res}
    p = OUTDIR / "predictions.json"
    if args.write:
        OUTDIR.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1))
        print("wrote", p)
    for ds in res:
        for m, d in res[ds].items():
            print(ds, m, "D4 %.3f beta %.3f" % (d["D4"], d["beta"]), {n: round(d["pred"][n]["point"], 3) for n in d["pred"]})


def cat_observed(Dobs: dict) -> str:
    for n in (4, 8, 16, 32, 64):
        if Dobs[n] < 0:
            return "below" if n == 4 else "in"
    return "never"


def cmd_evaluate(args):
    P = json.loads((OUTDIR / "predictions.json").read_text())
    pred = P["predictions"]
    assert P["sizes_loaded"] == list(CAL)
    R = {"dataset": {}}
    for ds, ep in SETS.items():
        R["dataset"][ds] = {}
        for m in MODELS:
            d = pred[ds][m]
            co, nb = load(ep, m, "coordinator", TEST), load(ep, m, "neighbour", TEST)
            obs = {}
            for n in TEST:
                insts = sorted(set(co[n]) & set(nb[n]))
                assert insts == d["instances"]
                obs[n] = float(np.mean([co[n][i] - nb[n][i] for i in insts]))
            row = {"obs_D": {str(n): obs[n] for n in TEST}, "pred": {}}
            for n in TEST:
                p = d["pred"][str(n)]
                o = obs[n]
                row["pred"][str(n)] = {**p, "obs": o, "resid": o - p["point"], "in_pi": p["pi"][0] <= o <= p["pi"][1],
                                       "in_sharp": p["pi_sharp"][0] <= o <= p["pi_sharp"][1],
                                       "in_sampling": p["pi_sampling"][0] <= o <= p["pi_sampling"][1],
                                       "err_law": abs(o - p["point"]), "err_persist": abs(o - p["persistence"]),
                                       "err_common": abs(o - p["common_slope"]), "err_linear": abs(o - p["linear_n"])}
            allD = {int(k): v for k, v in d["cal_D"].items()}; allD.update(obs)
            row["observed_category"] = cat_observed(allD)
            row["pred_category"] = d["nstar"][1]
            row["pred_category_prob"] = d["category_probs"][d["nstar"][1]]
            row["L3_ok"] = bool(row["observed_category"] == row["pred_category"] and row["pred_category_prob"] > 0.5)
            # descriptive: coordinator-only line, neighbour persistence, floor variant (exploratory)
            nb_obs = {n: float(np.mean(list(nb[n].values()))) for n in TEST}
            co_obs = {n: float(np.mean(list(co[n].values()))) for n in TEST}
            row["coord_obs"], row["nbr_obs"] = co_obs, nb_obs
            row["coord_pred"] = {str(n): d["coord_A4"] - d["coord_b"] * x_of(n) for n in TEST}
            fl = d["solitary_cal"]
            row["floor"] = {}
            for n in TEST:
                nb16 = d["cal_nbr"]["16"]
                fp = max(d["pred"][str(n)]["point"], (fl - nb16) if fl is not None else d["pred"][str(n)]["point"])
                row["floor"][str(n)] = {"pred": fp, "err": abs(obs[n] - fp), "in_pi": bool(abs(obs[n] - fp) <= (d["pred"][str(n)]["pi"][1] - d["pred"][str(n)]["pi"][0]) / 2)}
            if ds == "clean":
                pc = load(ep, m, "percase", CAL + TEST)
                insts, Mp = inst_matrix(pc, CAL + TEST)
                ns5 = CAL + TEST
                a, b = law_fit(ns5[:3], Mp[:3].mean(axis=1))
                row["percase"] = {"acc": {str(n): float(v) for n, v in zip(ns5, Mp.mean(axis=1))},
                                  "slope_b_cal": b, "slope_b_all": law_fit(ns5, Mp.mean(axis=1))[1]}
            R["dataset"][ds][m] = row
    # summaries
    for ds in R["dataset"]:
        rows = [(m, n, R["dataset"][ds][m]["pred"][str(n)]) for m in MODELS for n in TEST]
        s = {"n_in_pi": sum(r["in_pi"] for _, _, r in rows), "n_in_sharp": sum(r["in_sharp"] for _, _, r in rows),
             "n_in_sampling": sum(r["in_sampling"] for _, _, r in rows),
             "mae_law": float(np.mean([r["err_law"] for _, _, r in rows])),
             "mae_persist": float(np.mean([r["err_persist"] for _, _, r in rows])),
             "mae_common": float(np.mean([r["err_common"] for _, _, r in rows])),
             "mae_linear": float(np.mean([r["err_linear"] for _, _, r in rows])),
             "law_nearer_than_persist": sum(r["err_law"] < r["err_persist"] for _, _, r in rows),
             "law_nearer_than_common": sum(r["err_law"] < r["err_common"] for _, _, r in rows)}
        s["L1"] = s["n_in_pi"] >= 5
        s["L2"] = bool(s["mae_law"] < s["mae_persist"] and s["mae_law"] < s["mae_common"])
        s["L3"] = all(R["dataset"][ds][m]["L3_ok"] for m in MODELS)
        R["dataset"][ds]["summary"] = s
    # Argon descriptive
    ar = {}
    for ds, ep in SETS.items():
        co = load(ep, ARGON, "coordinator", CAL + TEST); nb = load(ep, ARGON, "neighbour", CAL + TEST)
        ar[ds] = {"coord": {str(n): float(np.mean(list(co[n].values()))) for n in co},
                  "nbr": {str(n): float(np.mean(list(nb[n].values()))) for n in nb}}
    R["argon"] = ar
    R["predictions_sha256"] = hashlib.sha256((OUTDIR / "predictions.json").read_bytes()).hexdigest()
    (OUTDIR / "results.json").write_text(json.dumps(R, indent=1))
    for ds in R["dataset"]:
        print(ds, R["dataset"][ds]["summary"])


def f3(x): return f"{x:.3f}"
def s3(x): return f"{x:+.3f}"


def section(R, P) -> str:
    pred = P["predictions"]
    L = ["## v50 S10: the span law in the text task (analysis of stored episodes)", "",
         "Pre-registered in paper_nc/notes/prereg_v50_law-text-task.md (committed before the predictions were computed). **This is an "
         "analysis of stored data, not a new experiment**: all episodes were generated on 2026-11-04 and earlier; the per-size mean "
         "accuracies at 32 and 64 agents had been seen before registration, so the test is not an independent confirmation (prereg "
         "section 0). Law D(N) = D_4 - beta log2(N/4) fitted on teams of 4, 8, 16 per model (instance means, six task instances), "
         "predicting 32 and 64; registered interval = +/-1.96 sqrt(se_fit^2 + (0.0663 (x-2))^2); cluster bootstrap over instances "
         "(10,000 resamples). Script scripts/nc_v50_law_text.py; results experiments/nc/v50/law-text-task/results.json. No model call, "
         "spend US$0.", ""]
    for ds in ("clean", "original"):
        s = R["dataset"][ds]["summary"]
        L += [f"### {ds} generator" + (" (primary)" if ds == "clean" else " (replication, secondary)"), "",
              "| model | D_4 | beta [95% CI] | N | predicted D | registered 95% interval | observed D | inside | persistence | common slope |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for m, lab in MODELS.items():
            d = pred[ds][m]; r = R["dataset"][ds][m]
            for n in TEST:
                p = r["pred"][str(n)]
                L.append(f"| {lab} | {s3(d['D4'])} | {f3(d['beta'])} [{f3(d['beta_ci'][0])}, {f3(d['beta_ci'][1])}] | {n} | {s3(p['point'])} | "
                         f"[{s3(p['pi'][0])}, {s3(p['pi'][1])}] | {s3(p['obs'])} | {'yes' if p['in_pi'] else 'no'} | {s3(p['persistence'])} | {s3(p['common_slope'])} |")
        L += ["", f"Inside the registered interval: {s['n_in_pi']} of 6 (strict sampling-only interval: {s['n_in_sampling']} of 6; sharper-tau interval: {s['n_in_sharp']} of 6). "
              f"Mean absolute error: law {f3(s['mae_law'])}, persistence {f3(s['mae_persist'])}, common slope {f3(s['mae_common'])}, linear in N {f3(s['mae_linear'])}; the law is nearer than "
              f"persistence in {s['law_nearer_than_persist']} of 6 and than the common slope in {s['law_nearer_than_common']} of 6. "
              f"L1 (at least 5 of 6 inside): {'holds' if s['L1'] else 'does not hold'}; L2 (smaller error than persistence and common slope): {'holds' if s['L2'] else 'does not hold'}; "
              f"L3 (category of the crossover; uninformative because the coordinator trails neighbour exchange at every size): {'consistent' if s['L3'] else 'not consistent'}.", ""]
    L += ["Gemini 4 Argon (descriptive, not fitted), coordinator accuracy by size (clean): " +
          ", ".join(f"{n}: {f3(v)}" for n, v in R["argon"]["clean"]["coord"].items()) + ".", ""]
    return "\n".join(L)


def cmd_append(args):
    R = json.loads((OUTDIR / "results.json").read_text()); P = json.loads((OUTDIR / "predictions.json").read_text())
    sec = section(R, P)
    f = ROOT / "experiments/RESULTS_NC.md"
    t = f.read_text()
    head = sec.split("\n")[0]
    if head in t:
        print("already appended"); return
    f.write_text(t.rstrip("\n") + "\n\n" + sec + "\n")
    print("appended")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("predict"); a.add_argument("--write", action="store_true"); a.set_defaults(f=cmd_predict)
    sp.add_parser("evaluate").set_defaults(f=cmd_evaluate)
    sp.add_parser("append").set_defaults(f=cmd_append)
    args = ap.parse_args(); args.f(args)
