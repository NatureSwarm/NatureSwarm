#!/usr/bin/env python3
"""v50 S9 'search-space-baseline' (registrations/prereg_v50_search-space-baseline.md): what does a random draw of
designs look like against the evolved winners?

Stage 1 (stored evaluations only, no model call): probability-weighted distribution of design scores per setting, the
winners' percentile with a bracket for the unevaluated mass. Stage 2 (common new seeds 5040-5042): the same on new data
with the registered tests G1-G4. Design masses are exact (enumeration of the genome space under random_genome()).

  python3 scripts/nc_v50_search_space.py stage1            # writes experiments/nc/v50/search-space-baseline/stage1.json
  python3 scripts/nc_v50_search_space.py stage2 [--md]     # analysis of the stage-2 episodes; --md appends RESULTS_NC.md
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import itertools
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from natureswarm.rescueenv import evo_regimes as E  # noqa: E402

MODEL = "gemini-2.5-flash-lite"
OUT = ROOT / "experiments/nc/v50/search-space-baseline"
STORED = ROOT / "experiments/nc/evo_regimes"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
HEAD = "## v50 S9: what a random draw of designs looks like (stored evaluations, then new common seeds)"
NEW_SEEDS = [5040, 5041, 5042]
DEV_SEED = 5090
SAMPLE_SEED = 20260512
N_MOSAIC_SAMPLE = 24
BOOT = 10000
REGIMES = E.REGIME_ORDER
RL = {"R0": "R0 (8 drones)", "R1": "R1 (64 drones)", "R2": "R2 (8 drones, base failure)"}


# ----------------------------------------------------------------------------- the genome space
@lru_cache(maxsize=1)
def _enumerate():
    """(masses {key: probability}, representative genome per key, family per key) from the genome sampler's exact law:
    control 2 x levels 2 x channel 5 x bee 4 x 2^9 booleans x relay 2 x fade 3, uniform."""
    cnt, rep, n = Counter(), {}, 0
    for c, l, ch, b in itertools.product(E.CONTROLS, (1, 2), E.CHANNELS, E.BEE_VARIANTS):
        for bits in itertools.product((False, True), repeat=len(E.BOOL_GENES)):
            for r, f in itertools.product(E.RELAYS, E.FADES):
                g = {"control": c, "levels": l, "channel": ch, "bee": b, "mos_relay": r, "mos_fade": f,
                     **dict(zip(E.BOOL_GENES, bits))}
                k = E.key(g)
                cnt[k] += 1
                rep.setdefault(k, g)
                n += 1
    return {k: v / n for k, v in cnt.items()}, rep, {k: E.family(g) for k, g in rep.items()}, n


def design_masses() -> dict:
    return _enumerate()[0]


def design_genomes() -> dict:
    return _enumerate()[1]


def design_family() -> dict:
    return _enumerate()[2]


def mosaic_keys() -> list:
    return sorted(k for k, f in design_family().items() if f == "mosaic")


def mosaic_sample() -> list:
    ks = mosaic_keys()
    rng = np.random.default_rng(SAMPLE_SEED)
    return [ks[i] for i in rng.choice(len(ks), size=N_MOSAIC_SAMPLE, replace=False)]


# ----------------------------------------------------------------------------- stored data
def stored_histories(model=MODEL) -> dict:
    out = {}
    for r in REGIMES:
        for ln in E.LINES:
            p = STORED / "evolve" / model / r / f"line{ln}.json"
            if p.exists():
                out[(r, ln)] = json.loads(p.read_text())
    return out


def winners(model=MODEL) -> dict:
    """{(regime, line): genome} the best genome of each line's final generation (as scripts/nc_evo_regimes.py)."""
    return {k: h[-1]["population"][0]["genome"] for k, h in stored_histories(model).items()}


def named_keys() -> dict:
    return dict(E.NAMED_KEY)       # name -> key


def stored_scores(regime: str, model=MODEL, root: Path = None) -> dict:
    """{key: {seed: score}} of every stored episode of a regime."""
    root = (root or STORED) / "episodes" / model / regime
    out = {}
    if root.exists():
        for kd in sorted(root.iterdir()):
            d = {}
            for p in kd.glob("s*.json"):
                rec = json.loads(p.read_text())
                d[int(rec["seed"])] = float(rec["result"]["score"])
            if d:
                out[kd.name] = d
    return out


def n_genomes_evaluated(model=MODEL) -> dict:
    """Genomes evaluated per evolutionary line (population x generations, read from the logs)."""
    return {f"{r}/line{ln}": sum(len(g["population"]) for g in h) for (r, ln), h in stored_histories(model).items()}


# ----------------------------------------------------------------------------- distribution helpers
def percentile(s: float, scores: np.ndarray, w: np.ndarray) -> float:
    """P(S < s) + 0.5 P(S = s) under weights w (normalised)."""
    w = w / w.sum()
    r = np.round(scores, 9)
    s = round(float(s), 9)
    return float(w[r < s].sum() + 0.5 * w[r == s].sum())


def expected_best(scores: np.ndarray, w: np.ndarray, k: int) -> float:
    """Expected maximum of k independent draws from the weighted distribution (exact)."""
    w = w / w.sum()
    o = np.argsort(scores)
    sc, ww = np.round(scores[o], 9), w[o]
    cdf = np.cumsum(ww)
    prev = np.concatenate([[0.0], cdf[:-1]])
    # tied scores: aggregate by value
    tot, i = 0.0, 0
    while i < len(sc):
        j = i
        while j + 1 < len(sc) and sc[j + 1] == sc[i]:
            j += 1
        tot += sc[i] * (cdf[j] ** k - prev[i] ** k)
        i = j + 1
    return float(tot)


def weighted_quantile(scores, w, q):
    o = np.argsort(scores)
    cw = np.cumsum(w[o] / w.sum())
    return float(np.round(scores[o], 9)[np.searchsorted(cw, q - 1e-12)])


def sign_p(k: int, n: int) -> float:
    return float(stats.binom.sf(k - 1, n, 0.5))


# ----------------------------------------------------------------------------- stage 1
def stage1(model=MODEL) -> dict:
    masses, genomes, fam = design_masses(), design_genomes(), design_family()
    W = stored_histories(model)
    wins = winners(model)
    res = {"model": model, "n_designs": len(masses),
           "family_mass": {f: sum(m for k, m in masses.items() if fam[k] == f) for f in E.FAMILIES},
           "decentralized_mass": sum(m for k, m in masses.items() if fam[k] not in E.CENTRAL),
           "evaluated_per_line": n_genomes_evaluated(model), "regimes": {}}
    for r in REGIMES:
        sc = stored_scores(r, model)
        heldout = set(E.HELDOUT_SEEDS[r])
        block = {"designs_with_scores": len(sc), "episodes": sum(len(v) for v in sc.values())}
        for variant, keep in (("all", lambda s: True), ("no_heldout", lambda s: s not in heldout)):
            ds = {k: float(np.mean([v for s, v in d.items() if keep(s)])) for k, d in sc.items()
                  if any(keep(s) for s in d)}
            keys = sorted(ds)
            x = np.array([ds[k] for k in keys])
            w = np.array([masses[k] for k in keys])
            u = 1.0 - w.sum()
            out = {"n_designs": len(keys), "covered_mass": float(w.sum()), "unevaluated_mass": float(u),
                   "mean": float((x * w).sum() / w.sum()), "median": weighted_quantile(x, w, 0.5),
                   "q10": weighted_quantile(x, w, 0.1), "q90": weighted_quantile(x, w, 0.9),
                   "best_of_10": expected_best(x, w, 10), "best_of_50": expected_best(x, w, 50),
                   "decentralized_share_evaluated": float(w[[fam[k] not in E.CENTRAL for k in keys]].sum() / w.sum()),
                   "winners": {}}
            ww = w.copy()
            for (rg, ln), g in wins.items():
                if rg != r:
                    continue
                k = E.key(g)
                if k not in ds:
                    out["winners"][f"line{ln}"] = {"key": k, "score": None}
                    continue
                p_eval = percentile(ds[k], x, ww)           # conditional on the evaluated designs
                m_below = float(ww[np.round(x, 9) < round(ds[k], 9)].sum() + 0.5 * ww[np.round(x, 9) == round(ds[k], 9)].sum())
                out["winners"][f"line{ln}"] = {
                    "key": k, "family": fam[k], "decentralized": fam[k] not in E.CENTRAL, "score": ds[k],
                    "percentile_evaluated": p_eval, "p_low": m_below, "p_high": m_below + float(u),
                    "above_median_evaluated": bool(p_eval > 0.5)}
            out["coordinator_score"] = ds.get("coordinator")
            out["share_beating_coordinator"] = (float(w[x > ds["coordinator"] + 1e-9].sum() / w.sum())
                                                if "coordinator" in ds else None)
            block[variant] = out
        res["regimes"][r] = block
    return res


# ----------------------------------------------------------------------------- stage 2 design
def stage2_designs(regime: str) -> dict:
    """{key: why} the designs evaluated in a regime in stage 2, in running order (R1: non-Mosaic and winners/named
    first, then the sampled Mosaic designs)."""
    fam, genomes = design_family(), design_genomes()
    wins = {E.key(g): g for (r, ln), g in winners().items()}      # all six winners (R1: at most 9 extra designs)
    named = set(named_keys().values())
    if regime != "R1":
        return {k: ("winner" if k in wins else "named" if k in named else "design") for k in sorted(genomes)}
    out = {}
    for k in sorted(genomes):
        if fam[k] != "mosaic":
            out[k] = "winner" if k in wins else "named" if k in named else "design"
    for k in sorted(set(wins) | named):
        out.setdefault(k, "winner" if k in wins else "named")
    for k in mosaic_sample():
        out.setdefault(k, "sample")
    return out


def stage2_genome(k: str, extra: dict = None) -> dict:
    wg = {E.key(g): g for g in winners().values()}
    return wg.get(k) or design_genomes()[k]


def load_stage2(regime: str, root: Path = None, model=MODEL) -> dict:
    return stored_scores(regime, model, root or OUT)


def boot_idx(n_seeds: int, B: int = BOOT, seed: int = 7):
    return np.random.default_rng(seed).integers(0, n_seeds, size=(B, n_seeds))


def analyse_regime(regime: str, S: dict, B: int = BOOT) -> dict:
    """S: {key: {seed: score}} stage-2 scores in one regime (seeds NEW_SEEDS). Returns the placement of the winners and
    the descriptive quantities. The random-draw distribution is the evaluated designs weighted by their exact mass; in
    R1 the Mosaic designs of the sample each carry 1/n of the Mosaic mass."""
    masses, fam = design_masses(), design_family()
    seeds = [s for s in NEW_SEEDS if all(s in d for d in S.values())]
    keys_all = sorted(k for k in S if all(s in S[k] for s in seeds))
    sample = [k for k in mosaic_sample() if k in keys_all] if regime == "R1" else None
    if regime == "R1":
        dist = [k for k in keys_all if fam[k] != "mosaic"] + sample
        mm = sum(m for k, m in masses.items() if fam[k] == "mosaic")
        wt = {k: (masses[k] if fam[k] != "mosaic" else mm / max(len(sample), 1)) for k in dist}
    else:
        dist = keys_all
        wt = {k: masses[k] for k in dist}
    M = np.array([[S[k][s] for s in seeds] for k in keys_all])          # designs x seeds
    ix = {k: i for i, k in enumerate(keys_all)}
    dix = np.array([ix[k] for k in dist])
    w = np.array([wt[k] for k in dist])
    idx = boot_idx(len(seeds), B)
    mean = M.mean(axis=1)
    bm = M[:, idx].mean(axis=2)                                         # designs x B
    wins = {(r, ln): E.key(g) for (r, ln), g in winners().items() if r == regime}
    out = {"seeds": seeds, "n_designs_distribution": len(dist), "n_designs_evaluated": len(keys_all),
           "mass_represented": float(w.sum()), "winners": {}, "descriptive": {}}

    def stat_at(col):                                                    # column of scores -> placement quantities
        x = col[dix]
        return x

    x = mean[dix]
    out["descriptive"] = {
        "mean": float((x * w).sum() / w.sum()), "median": weighted_quantile(x, w, 0.5),
        "q10": weighted_quantile(x, w, 0.1), "q90": weighted_quantile(x, w, 0.9),
        "best_of_10": expected_best(x, w, 10), "best_of_50": expected_best(x, w, 50),
        "decentralized_share": float(w[[fam[k] not in E.CENTRAL for k in dist]].sum() / w.sum()),
        "top_decile_decentralized": None}
    top = x >= weighted_quantile(x, w, 0.9)
    if (w[top]).sum() > 0:
        out["descriptive"]["top_decile_decentralized"] = float(
            w[top & np.array([fam[k] not in E.CENTRAL for k in dist])].sum() / w[top].sum())
    if "coordinator" in ix:
        c = mean[ix["coordinator"]]
        out["descriptive"]["coordinator"] = float(c)
        out["descriptive"]["share_beating_coordinator"] = float(w[x > c + 1e-9].sum() / w.sum())
        out["descriptive"]["n_beating_coordinator"] = int((x > c + 1e-9).sum())
    nk = [k for k in named_keys().values() if k in ix]
    if nk:
        bn = max(nk, key=lambda k: mean[ix[k]])
        out["descriptive"]["best_named"] = {"key": bn, "score": float(mean[ix[bn]])}
        out["descriptive"]["share_beating_best_named"] = float(w[x > mean[ix[bn]] + 1e-9].sum() / w.sum())
        out["descriptive"]["n_beating_best_named"] = int((x > mean[ix[bn]] + 1e-9).sum())
    bd = max(dist, key=lambda k: mean[ix[k]])
    out["descriptive"]["best_in_distribution"] = {"key": bd, "score": float(mean[ix[bd]])}
    for (rg, ln), k in sorted(wins.items()):
        if k not in ix:
            out["winners"][f"line{ln}"] = {"key": k, "missing": True}
            continue
        pw = percentile(mean[ix[k]], x, w)
        bp = np.array([percentile(bm[ix[k], b], bm[dix, b], w) for b in range(B)])
        eb50 = np.array([expected_best(bm[dix, b], w, 50) for b in range(0, B, 10)])
        d50 = mean[ix[k]] - expected_best(x, w, 50)
        bd50 = bm[ix[k], ::10] - eb50
        out["winners"][f"line{ln}"] = {
            "key": k, "family": fam[k], "decentralized": fam[k] not in E.CENTRAL, "score": float(mean[ix[k]]),
            "percentile": pw, "percentile_lo": float(np.percentile(bp, 2.5)), "percentile_hi": float(np.percentile(bp, 97.5)),
            "above_median": bool(pw > 0.5 and np.percentile(bp, 2.5) > 0.5),
            "minus_best_of_50": float(d50), "minus_best_of_50_boot": [float(v) for v in bd50]}
    return out


def g_tests(res: dict) -> dict:
    """G1 (sign test), G2 (per setting, two winners averaged), G3 (binomial) from analyse_regime outputs {regime: out}."""
    ws = [(r, ln, v) for r, o in res.items() for ln, v in sorted(o["winners"].items()) if not v.get("missing")]
    n = len(ws)
    k = sum(1 for _, _, v in ws if v["above_median"])
    g1 = {"n_winners": n, "n_above_median": k, "p_exact_one_sided": sign_p(k, n) if n else None,
          "supported": bool(n == 6 and k == 6)}
    g2 = {}
    for r, o in res.items():
        vs = [v for v in o["winners"].values() if not v.get("missing")]
        if vs:
            est = float(np.mean([v["minus_best_of_50"] for v in vs]))
            bs = np.mean([v["minus_best_of_50_boot"] for v in vs], axis=0)
            g2[r] = {"est": est, "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}
    dec = sum(1 for _, _, v in ws if v["decentralized"])
    g3 = {"n_winners": n, "n_decentralized": dec,
          "p_two_sided": float(stats.binomtest(dec, n, 0.5).pvalue) if n else None,
          "per_setting": {r: [v["decentralized"] for v in o["winners"].values() if not v.get("missing")]
                          for r, o in res.items()}}
    return {"G1": g1, "G2": g2, "G3": g3}


# ----------------------------------------------------------------------------- report
def f3(x):
    return "-" if x is None else f"{x:.3f}"


def spend_total(root: Path = None) -> float:
    p = (root or OUT) / "spend.jsonl"
    tot = 0.0
    if p.exists():
        for ln in p.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                tot += float(r.get("api_usd", 0.0)) if r.get("row") in ("episode", "check") else 0.0
    return tot


def stage2(B: int = BOOT, root: Path = None) -> dict:
    res = {r: analyse_regime(r, load_stage2(r, root), B) for r in REGIMES if load_stage2(r, root)}
    out = {"model": MODEL, "regimes": res, "tests": g_tests(res), "spend_usd": spend_total(root),
           "family_mass": stage1()["family_mass"]}
    return out


def render(s1: dict, s2: dict, dev: str = "") -> str:
    L = [HEAD, "", "Pre-registration: paper_nc/notes/prereg_v50_search-space-baseline.md (amendments in section 10). Model "
         "Gemini 2.5 Flash-Lite. Summary: experiments/nc/v50/search-space-baseline/summary.md.", ""]
    fm = s1["family_mass"]
    L += ["Random-draw prior (exact, from the genome sampler): " + ", ".join(f"{f} {fm[f]:.3f}" for f in E.FAMILIES)
          + f"; {s1['n_designs']} distinct designs; decentralized share {s1['decentralized_mass']:.3f}.", ""]
    L += ["### Stage 1 (stored evaluations, probability-weighted, selection-biased)", "",
          "| setting | designs scored | covered mass | median | mean | q10-q90 | best of 50 | winners: key (score, percentile within evaluated; bracket) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in REGIMES:
        b = s1["regimes"][r]["all"]
        wtxt = "; ".join(f"{v['key']} ({f3(v.get('score'))}, {f3(v.get('percentile_evaluated'))}; "
                         f"{f3(v.get('p_low'))}-{f3(v.get('p_high'))})" for v in b["winners"].values())
        L.append(f"| {RL[r]} | {b['n_designs']} | {b['covered_mass']:.3f} | {f3(b['median'])} | {f3(b['mean'])} | "
                 f"{f3(b['q10'])}-{f3(b['q90'])} | {f3(b['best_of_50'])} | {wtxt} |")
    L += ["", "### Stage 2 (common new seeds 5040-5042; primary)", ""]
    t = s2["tests"]
    g1, g2, g3 = t["G1"], t["G2"], t["G3"]
    L += [f"**G1** (winners above the random-draw median; exact one-sided sign test): {g1['n_above_median']} of {g1['n_winners']} "
          f"winners above the median (percentile > 0.5 with 95% bootstrap interval above 0.5); p = {f3(g1['p_exact_one_sided'])}; "
          f"{'supported' if g1['supported'] else 'not supported'}.", "",
          "| setting | winner | family | score | percentile (95% interval) | above median | score minus expected best of 50 |",
          "|---|---|---|---|---|---|---|"]
    for r, o in s2["regimes"].items():
        for ln, v in sorted(o["winners"].items()):
            if v.get("missing"):
                L.append(f"| {RL[r]} | {ln} {v['key']} | | not evaluated | | | |")
                continue
            L.append(f"| {RL[r]} | {ln} {v['key']} | {v['family']} | {f3(v['score'])} | {f3(v['percentile'])} "
                     f"({f3(v['percentile_lo'])}-{f3(v['percentile_hi'])}) | {'yes' if v['above_median'] else 'no'} | "
                     f"{v['minus_best_of_50']:+.3f} |")
    L += ["", "**G2** (two-sided; mean winner score minus expected best of 50 random draws; bootstrap over the 3 seeds): "
          + "; ".join(f"{r} {v['est']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for r, v in g2.items()) + ".", "",
          f"**G3** (two-sided exact binomial): {g3['n_decentralized']} of {g3['n_winners']} winners decentralized against 0.50 in a "
          f"random draw; p = {f3(g3['p_two_sided'])}.", "",
          "| setting | designs in distribution | represented mass | random-draw median | mean | q10-q90 | best of 10 | best of 50 | decentralized share (random / top decile) | coordinator | share beating coordinator | best named | share beating best named | best design in sample |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r, o in s2["regimes"].items():
        d = o["descriptive"]
        bn, bi = d.get("best_named"), d["best_in_distribution"]
        L.append(f"| {RL[r]} | {o['n_designs_distribution']} | {o['mass_represented']:.3f} | {f3(d['median'])} | {f3(d['mean'])} | "
                 f"{f3(d['q10'])}-{f3(d['q90'])} | {f3(d['best_of_10'])} | {f3(d['best_of_50'])} | "
                 f"{f3(d['decentralized_share'])} / {f3(d['top_decile_decentralized'])} | {f3(d.get('coordinator'))} | "
                 f"{f3(d.get('share_beating_coordinator'))} | {bn['key'] + ' ' + f3(bn['score']) if bn else '-'} | "
                 f"{f3(d.get('share_beating_best_named'))} | {bi['key']} {f3(bi['score'])} |")
    L += ["", f"Spend of stage 2: US${s2['spend_usd']:.2f} (cap US$30)." + (" " + dev if dev else "")]
    return "\n".join(L)


def append_results(md: str):
    text = RESULTS.read_text()
    if HEAD + "\n" in text:
        raise SystemExit("section already in RESULTS_NC.md (append only)")
    RESULTS.write_text(text.rstrip("\n") + "\n\n" + md.rstrip("\n") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stage1", "stage2"])
    ap.add_argument("--md", action="store_true")
    ap.add_argument("--boot", type=int, default=BOOT)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "stage1":
        r = stage1()
        (OUT / "stage1.json").write_text(json.dumps(r, indent=1))
        print(json.dumps({k: v for k, v in r.items() if k != "regimes"}, indent=1))
        for rg, b in r["regimes"].items():
            x = b["all"]
            print(rg, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items() if k != "winners"})
            print("  winners", x["winners"])
    else:
        r = stage2(a.boot)
        (OUT / "stage2.json").write_text(json.dumps(r, indent=1))
        s1 = json.loads((OUT / "stage1.json").read_text())
        md = render(s1, r)
        print(md)
        if a.md:
            append_results(md)


if __name__ == "__main__":
    main()
