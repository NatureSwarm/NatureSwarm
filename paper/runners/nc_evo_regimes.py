#!/usr/bin/env python3
"""Analysis of the evolution-across-regimes study (registrations/prereg_evo_regimes.md, section 7).

Reads the line histories (experiments/nc/evo_regimes/evolve), the held-out episodes (experiments/nc/evo_regimes/episodes)
and the spend ledger, computes the registered predictions and tests, appends "## Evolution across regimes" to
experiments/RESULTS_NC.md (re-read just before; only appended; with --replace-own a section this script appended
earlier, which must be the last section of the file, is replaced) and draws paper_nc/figures/fig_evo_regimes.pdf/png.

  python3 scripts/nc_evo_regimes.py [--boot 10000] [--no-md] [--no-fig] [--replace-own] [--print]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import nsw_display  # noqa: F401  (figure text shows NatureSwarm)
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from natureswarm.rescueenv import evo_regimes as E  # noqa: E402

OUT = ROOT / "experiments/nc/evo_regimes"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
FIG = fig_out() / "fig_evo_regimes"
HEAD = "## Evolution across regimes"
MODEL, SECOND = "gemini-2.5-flash-lite", "gemini-3.1-flash-lite"
MLABEL = {MODEL: "Gemini 2.5 Flash-Lite", SECOND: "Gemini 3.1 Flash-Lite"}
RLABEL = {"R0": "R0 small, benign", "R1": "R1 64 drones", "R2": "R2 base failure"}
FAMCOL = {"coordinator": "#6b4fb5", "two-level": "#a08fd6", "solitary": "#8a8a8a", "bee": "#e0a100",
          "threshold": "#2a78d6", "wolf": "#1baf7a", "mosaic": "#c2185b"}      # the design colours of the other figures


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def pfmt(p):
    return "-" if p is None or not np.isfinite(p) else (f"{p:.4f}" if p >= 0.0001 else "<0.0001")


# ----------------------------------------------------------------------------- loading
def histories(model=MODEL) -> dict:
    out = {}
    for r in E.REGIME_ORDER:
        for ln in E.LINES:
            p = OUT / "evolve" / model / r / f"line{ln}.json"
            if p.exists():
                out[(r, ln)] = json.loads(p.read_text())
    return out


def episode(model, regime, k, seed):
    p = OUT / "episodes" / model / regime / k / f"s{seed}.json"
    return json.loads(p.read_text()) if p.exists() else None


def winners(H: dict) -> dict:
    """(regime, line) -> genome of the best genome of the final generation (a line cut by the budget rule ends earlier;
    its last generation is its final one)."""
    return {k: h[-1]["population"][0]["genome"] for k, h in H.items()}


def heldout_table(model, designs: dict) -> dict:
    """{(regime, key): {seed: score}} and the same for efficiency, on the held-out seeds."""
    sc, ef, cost = {}, {}, {}
    for r in E.REGIME_ORDER:
        for k in designs:
            d1, d2, d3 = {}, {}, {}
            for s in E.HELDOUT_SEEDS[r]:
                rec = episode(model, r, k, s)
                if rec is not None:
                    d1[s], d2[s], d3[s] = rec["result"]["score"], rec["result"]["auc"], rec["llm"]["cost_usd"]
            if d1:
                sc[(r, k)], ef[(r, k)], cost[(r, k)] = d1, d2, d3
    return {"score": sc, "eff": ef, "cost": cost}


# ----------------------------------------------------------------------------- statistics
def boot_mean(v: np.ndarray, B: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    return v[idx].mean(axis=1)


def ci(v, B):
    v = np.asarray(v, float)
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    if len(v) == 1:
        return (float(v[0]), np.nan, np.nan)
    bs = boot_mean(v, B)
    return (float(v.mean()),) + tuple(float(x) for x in np.percentile(bs, [2.5, 97.5]))


def one_sided(v, B):
    """Per-seed differences: estimate, 95% bootstrap interval, p (a) bootstrap, p (b) t test (both one-sided > 0)."""
    v = np.asarray(v, float)
    est, lo, hi = ci(v, B)
    if len(v) < 2:
        return dict(n=len(v), est=est, lo=lo, hi=hi, p_a=np.nan, p_b=np.nan, pos=int((v > 1e-9).sum()),
                    neg=int((v < -1e-9).sum()), t=np.nan, df=len(v) - 1)
    bs = boot_mean(v, B, seed=1)
    p_a = max(float((bs <= 0).mean()), 1.0 / B)
    sd = v.std(ddof=1)
    if sd > 0:
        t = v.mean() / (sd / np.sqrt(len(v)))
        p_b = float(stats.t.sf(t, len(v) - 1))
    else:
        t = np.inf if v.mean() > 0 else (-np.inf if v.mean() < 0 else 0.0)
        p_b = 0.0 if v.mean() > 0 else 1.0
    return dict(n=len(v), est=est, lo=lo, hi=hi, p_a=p_a, p_b=p_b, pos=int((v > 1e-9).sum()),
                neg=int((v < -1e-9).sum()), t=float(t), df=len(v) - 1)


def holm(ps: list) -> list:
    ps = [1.0 if (p is None or not np.isfinite(p)) else p for p in ps]
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [1.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def diffs(sc: dict, regime: str, plus: list, minus: list) -> list:
    """Per held-out seed (present for every design involved): mean score of `plus` keys minus mean of `minus` keys."""
    keys = set(plus) | set(minus)
    seeds = [s for s in E.HELDOUT_SEEDS[regime] if all(s in sc.get((regime, k), {}) for k in keys)]
    return [float(np.mean([sc[(regime, k)][s] for k in plus]) - np.mean([sc[(regime, k)][s] for k in minus]))
            for s in seeds]


def primary_tests(sc: dict, W: dict, B: int) -> list:
    wk = {k: E.key(g) for k, g in W.items()}
    rows = []
    for r in E.REGIME_ORDER:
        own = [wk[(r, ln)] for ln in E.LINES if (r, ln) in wk]
        other = [wk[(q, ln)] for q in E.REGIME_ORDER if q != r for ln in E.LINES if (q, ln) in wk]
        v = diffs(sc, r, own, other) if own and other else []
        rows.append(dict(test=f"P3-{r}", pred=f"{r}: {r} winners minus the other regimes' winners > 0", **one_sided(v, B)))
    for r in ("R1", "R2"):
        own = [wk[(r, ln)] for ln in E.LINES if (r, ln) in wk]
        v = diffs(sc, r, own, ["coordinator"]) if own else []
        rows.append(dict(test=f"P4-{r}", pred=f"{r}: {r} winners minus the coordinator > 0", **one_sided(v, B)))
    ha, hb = holm([x["p_a"] for x in rows]), holm([x["p_b"] for x in rows])
    for x, a, b in zip(rows, ha, hb):
        x["holm_a"], x["holm_b"] = a, b
        x["verdict"] = ("supported" if a < 0.05 and b < 0.05 else "bootstrap only" if a < 0.05 else
                        "t test only" if b < 0.05 else "not supported")
    return rows


# ----------------------------------------------------------------------------- descriptive predictions
def verdict(k, n):
    return "supported" if k == n and n > 0 else ("partly" if k > 0 else "not supported")


def share_central(h_gen: dict) -> float:
    pop = h_gen["population"]
    return sum(p["central"] for p in pop) / len(pop)


def descriptive(H: dict, W: dict) -> dict:
    out = {}
    r0 = [E.is_central(W[(("R0"), ln)]) for ln in E.LINES if ("R0", ln) in W]
    out["P1"] = (sum(r0), len(r0), verdict(sum(r0), len(r0)))
    per = {}
    for r in ("R1", "R2"):
        x = [not E.is_central(W[(r, ln)]) for ln in E.LINES if (r, ln) in W]
        per[r] = (sum(x), len(x), verdict(sum(x), len(x)))
    tot = sum(v[0] for v in per.values()), sum(v[1] for v in per.values())
    out["P2"] = per, (tot[0], tot[1], verdict(*tot))
    fin = {r: np.mean([share_central(H[(r, ln)][-1]) for ln in E.LINES if (r, ln) in H]) for r in E.REGIME_ORDER
           if any((r, ln) in H for ln in E.LINES)}
    ok = [fin.get("R0", np.nan) > fin.get(r, np.nan) for r in ("R1", "R2")]
    out["P5"] = (fin, "supported" if all(ok) else ("partly" if any(ok) else "not supported"))
    return out


# ----------------------------------------------------------------------------- spend
def spend() -> dict:
    rows = [json.loads(x) for x in (OUT / "spend.jsonl").read_text().splitlines()] if (OUT / "spend.jsonl").exists() else []
    by = defaultdict(lambda: [0, 0.0, 0.0])
    procs = []
    for r in rows:
        if r["row"] in ("episode", "check"):
            k = (r.get("stage", ""), r.get("model", ""), (r.get("why") or r.get("stage", "")).split("/")[0])
            by[k][0] += 1 if r["row"] == "episode" else 0
            by[k][1] += float(r.get("api_usd", 0.0))
            by[k][2] += float(r.get("list_usd", 0.0) or 0.0)
        elif r["row"] == "process":
            procs.append(r)
    total = sum(v[1] for v in by.values())
    return {"by": dict(by), "procs": procs, "total": total}


# ----------------------------------------------------------------------------- markdown
def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def build(B: int) -> tuple:
    H = histories()
    W = winners(H)
    designs = {E.key(g): g for g in E.NAMED.values()}
    for g in W.values():
        designs.setdefault(E.key(g), g)
    T = heldout_table(MODEL, designs)
    T2 = heldout_table(SECOND, designs)
    sc = T["score"]
    P = primary_tests(sc, W, B)
    D = descriptive(H, W)
    S = spend()
    wk = {k: E.key(g) for k, g in W.items()}
    order = list(dict.fromkeys([E.key(g) for g in E.NAMED.values()] + [wk[k] for k in sorted(wk)]))
    L = [HEAD, ""]
    n_ep = len(list((OUT / "episodes").rglob("s*.json")))
    L += [("Pre-registered in paper_nc/notes/prereg_evo_regimes.md (written 2026-11-03 17:25 UTC, before any language-model "
           "episode; amendments in its section 11). Code: rescueenv/evo_regimes.py (genome, regimes, the Mosaic relay and fade "
           "genes, the wolf in the 64-drone world), scripts/nc_evo_regimes_run.py (runner), scripts/nc_evo_regimes.py (this "
           "analysis), tests/test_evo_regimes.py; episodes in experiments/nc/evo_regimes. Model: Gemini 2.5 Flash-Lite, "
           "temperature 0.7 (Gemini 3.1 Flash-Lite on the R0 and R2 held-out cells as a descriptive replication, if run). "
           f"Stored episodes (training and held-out): {n_ep}."), "",
          ("Regimes. R0, small and benign: rescue-clustered with 8 drones and the standard radio. R1, large: the span-of-"
           "control world (simple type) with 64 drones in 8 districts and the base station network reaching every drone "
           "(this idealized network favours the coordinator). R2, unreliable: rescue-basefail with 8 drones (the base "
           "station relays, stores and posts nothing from tick 15 to tick 44). Genome: control (central with 1 or 2 levels, "
           "or each drone deciding for itself) and, for self-deciding drones, a channel (none = solitary, bee with 4 "
           "variants, threshold with 3 genes, wolf with roles on or off, Mosaic with coverage, status, verify, majority, "
           "pairing and two new genes: relay network or contact, fade 0, 10 or 20 ticks); 161 distinct designs. Evolution "
           "per line: 10 genomes, 5 generations, a stratified start (5 central, 5 self-deciding, one per channel), fresh "
           "training seeds every generation (R0 and R2: 5, R1: 1), fitness = mean fraction rescued, the best half survives, "
           "mutants of binary-tournament parents fill the rest; two lines per regime. Held-out: the seven named designs and "
           "every line's winner in every regime, seeds 200-209 (R0, R2) and 200-204 (R1). Central = coordinator or two-level "
           "coordinator; decentralized = every drone decides for itself. The roost is called Mosaic."), ""]
    # ---- summary
    L += ["### Summary", ""]

    def mech_text(g):
        m = E.mechanisms(g)
        f = m["family"]
        if f == "mosaic":
            on = [n for n in ("coverage", "status", "verify", "majority", "pairing") if m[n]]
            return (f"Mosaic with {m['relay']} relay, " + (f"fade {m['fade']} ticks" if m["fade"] else "no fade")
                    + (", " + ", ".join(on) if on else ", no other component"))
        if f == "threshold":
            on = [n for n in ("local", "areas", "adaptive") if m[n]]
            return "threshold with " + (", ".join(on) if on else "no fix")
        return E.label(g)
    summ = [f"{r} line {ln}: {mech_text(g)}" for (r, ln), g in sorted(W.items())]
    p1, p2, p5 = D["P1"], D["P2"], D["P5"]
    cen = {r: [np.mean([share_central(H[(r, ln)][g]) for ln in E.LINES if (r, ln) in H]) for g in range(len(H[(r, 0)]))]
           for r in E.REGIME_ORDER if (r, 0) in H}
    nfam = Counter(E.FAMILY_LABEL[E.family(g)] for g in W.values())
    ndec = sum(not E.is_central(g) for g in W.values())
    nnamed = sum(E.key(g) in E.KEY_NAMED for g in W.values())
    txt = ("Final best genomes (line winners): " + "; ".join(summ) + f". {ndec} of the {len(W)} lines ended with a "
           "decentralized winner; winners by family: " + ", ".join(f"{k} {v}" for k, v in nfam.most_common())
           + f"; {nnamed} of them equal a named design. "
           "Share of central genomes by generation (mean of the two lines, start 0.5): "
           + "; ".join(f"{r} " + ", ".join(f"{v:.2f}" for v in cs) for r, cs in cen.items()) + ". "
           f"P1 (both R0 lines end central): {p1[0]} of {p1[1]}, {p1[2]}. "
           f"P2 (R1 and R2 lines end decentralized): {p2[1][0]} of {p2[1][1]}, {p2[1][2]}. P5 (final central share higher "
           "in R0 than in R1 and R2): " + ", ".join(f"{r} {v:.2f}" for r, v in p5[0].items())
           + f"; {p5[1]} by its rule" + (", but central genomes had nearly vanished in every regime. "
                                         if max(p5[0].values()) <= 0.1 else ". "))
    for x in P:
        txt += f"{x['test']}: {s3(x['est'])} [{s3(x['lo'])}, {s3(x['hi'])}], {x['verdict']}. "
    for r in E.REGIME_ORDER:
        ms = sorted(((np.mean(list(sc[(r, k)].values())), k) for k in order if (r, k) in sc), reverse=True)
        if ms:
            c = np.mean(list(sc[(r, "coordinator")].values())) if (r, "coordinator") in sc else np.nan
            txt += (f"Held-out in {r}: best {E.label(ms[0][1])} {ms[0][0]:.3f}, coordinator {c:.3f} (rank "
                    f"{[k for _, k in ms].index('coordinator') + 1} of {len(ms)}). ")
    if ("R0", "coordinator") in sc:
        c0 = np.mean(list(sc[("R0", "coordinator")].values()))
        above = [E.label(k) for k in order if ("R0", k) in sc and k in E.KEY_NAMED
                 and np.mean(list(sc[("R0", k)].values())) > c0]
        if above:
            txt += ("In R0, with this model, the coordinator was not the best named design on held-out seeds ("
                    + ", ".join(above) + " rescued more), so the premise behind P1 did not hold here. ")
    if ("R1", 0) in W and E.family(W[("R1", 0)]) == "mosaic":
        con = [k for k in order if k.startswith("mosaic-") and "-con-" in k]
        net = [k for k in order if k.startswith("mosaic-") and "-net-" in k]
        if con and net:
            v = diffs(sc, "R1", con, net)
            m_, lo_, hi_ = ci(v, B)
            txt += (f"Exploratory (added after seeing the results): in R1 the held-out Mosaic designs with contact relay "
                    f"rescued {s3(m_)} [{s3(lo_)}, {s3(hi_)}] more than those with network relay (in R0 and R2 the "
                    "difference was near zero; see the exploratory section). ")
    txt += f"API spend, pilot included: US${S['total']:.2f} (cap US$40)."
    L += [txt, ""]
    # ---- evolution
    L += ["### Evolution: best genome and population by generation", "",
          "Fitness: mean fraction rescued on the generation's training seeds. Central share: genomes of the generation "
          "that are central (the start is 0.5). Composition: expressed families of the 10 genomes.", ""]
    rows = []
    for (r, ln), h in sorted(H.items()):
        for gh in h:
            pop = gh["population"]
            fam = Counter(E.FAMILY_LABEL[p["family"]] for p in pop)
            rows.append([r, ln, gh["generation"], ", ".join(map(str, gh["seeds"])), E.label(pop[0]["key"]),
                         f3(pop[0]["fitness"]), f3(np.mean([p["fitness"] for p in pop])), f"{share_central(gh):.1f}",
                         "; ".join(f"{k} {v}" for k, v in fam.most_common())])
    L += md_table(["regime", "line", "generation", "training seeds", "best genome", "best fitness", "mean fitness",
                   "central share", "composition"], rows) + [""]
    # composition summary by regime
    rows = []
    for r in E.REGIME_ORDER:
        hs = [H[(r, ln)] for ln in E.LINES if (r, ln) in H]
        if not hs:
            continue
        G = min(len(h) for h in hs)
        rows.append([RLABEL[r]] + [f"{np.mean([share_central(h[g]) for h in hs]):.2f}" for g in range(G)]
                    + [str(len({p['key'] for h in hs for gh in h for p in gh['population']}))])
    L += ["Central share by generation (mean of the two lines) and distinct designs evaluated per regime:", ""]
    L += md_table(["regime"] + [f"g{g}" for g in range(E.GENERATIONS)] + ["distinct designs"], rows) + [""]
    # ---- added after the analysis was registered (descriptive; written before any main-run result was examined)
    L += ["Training scores by family (descriptive; added to the analysis after its registration, before the results were "
          "examined): mean fraction rescued over every evaluation of a genome of the family (all generations, both lines; "
          "a genome evaluated on several seeds counts once per seed), and the number of evaluations.", ""]
    rows = []
    for r in E.REGIME_ORDER:
        acc = defaultdict(list)
        for ln in E.LINES:
            for gh in H.get((r, ln), []):
                for p_ in gh["population"]:
                    acc[p_["family"]] += list(p_["scores"].values())
        if acc:
            rows.append([RLABEL[r]] + [f"{np.mean(acc[f]):.3f} ({len(acc[f])})" if acc[f] else "-" for f in E.FAMILIES])
    L += md_table(["regime"] + [E.FAMILY_LABEL[f] for f in E.FAMILIES], rows) + [""]
    L += ["Mechanisms in the final generations (descriptive; added as above): both lines pooled (20 genomes); for the "
          "Mosaic and threshold genomes, the number that carry each gene.", ""]
    rows = []
    for r in E.REGIME_ORDER:
        fin = [p_ for ln in E.LINES if (r, ln) in H for p_ in H[(r, ln)][-1]["population"]]
        if not fin:
            continue
        fam = Counter(p_["family"] for p_ in fin)
        mos = [E.mechanisms(p_["genome"]) for p_ in fin if p_["family"] == "mosaic"]
        thr = [E.mechanisms(p_["genome"]) for p_ in fin if p_["family"] == "threshold"]
        ms = (f"{len(mos)}: contact {sum(m['relay'] == 'contact' for m in mos)}, fade {sum(bool(m['fade']) for m in mos)}, "
              f"verify {sum(m['verify'] for m in mos)}, status {sum(m['status'] for m in mos)}, coverage "
              f"{sum(m['coverage'] for m in mos)}, pairing {sum(m['pairing'] for m in mos)}") if mos else "0"
        ts = (f"{len(thr)}: local {sum(m['local'] for m in thr)}, areas {sum(m['areas'] for m in thr)}, adaptive "
              f"{sum(m['adaptive'] for m in thr)}") if thr else "0"
        rows.append([RLABEL[r], "; ".join(f"{E.FAMILY_LABEL[f]} {fam[f]}" for f in E.FAMILIES if fam[f]), ms, ts])
    L += md_table(["regime", "families", "Mosaic genomes", "threshold genomes"], rows) + [""]
    # ---- winners' mechanisms
    L += ["### The winners and their mechanisms", ""]
    rows = []
    for (r, ln), g in sorted(W.items()):
        m = E.mechanisms(g)
        parts = [f"{k} {('on' if v else 'off') if isinstance(v, bool) else v}" for k, v in m.items() if k not in ("central", "family")]
        fin = H[(r, ln)][-1]["population"][0]
        rows.append([r, ln, E.label(g), E.FAMILY_LABEL[m["family"]], "yes" if m["central"] else "no",
                     "; ".join(parts) or "-", f3(fin["fitness"]), "yes" if E.key(g) in E.KEY_NAMED else "no"])
    L += md_table(["regime", "line", "winner", "family", "central", "mechanisms", "final fitness", "a named design"], rows) + [""]
    # ---- held-out matrix
    L += ["### Held-out test: fraction rescued by regime and design", "",
          f"{MLABEL[MODEL]}; mean over held-out seeds with the 95% cluster-bootstrap interval ({B} resamples); n = seeds. "
          "Winner rows name the lines whose winner the design is.", ""]
    won = defaultdict(list)
    for (r, ln), k in wk.items():
        won[k].append(f"{r}/{ln}")
    rows = []
    for k in order:
        row = [E.label(k) + (f" (winner {', '.join(won[k])})" if won[k] else "")]
        for r in E.REGIME_ORDER:
            v = list(sc.get((r, k), {}).values())
            m, lo, hi = ci(v, B)
            row.append(f"{f3(m)} [{f3(lo)}, {f3(hi)}] (n={len(v)})" if v else "-")
        rows.append(row)
    L += md_table(["design"] + [RLABEL[r] for r in E.REGIME_ORDER], rows) + [""]
    # ranks (S2)
    L += ["Rank of each design in each regime (1 = most rescued, by held-out mean):", ""]
    ranks = {}
    for r in E.REGIME_ORDER:
        ms = sorted(((np.mean(list(sc[(r, k)].values())), k) for k in order if (r, k) in sc), reverse=True)
        ranks[r] = {k: i + 1 for i, (_, k) in enumerate(ms)}
    L += md_table(["design"] + E.REGIME_ORDER, [[E.label(k)] + [ranks[r].get(k, "-") for r in E.REGIME_ORDER] for k in order]) + [""]
    # efficiency
    L += ["Efficiency (mean fraction rescued over the 60 ticks), held-out mean:", ""]
    L += md_table(["design"] + E.REGIME_ORDER, [[E.label(k)] + [f3(np.mean(list(T['eff'][(r, k)].values()))) if (r, k) in T["eff"]
                                                              else "-" for r in E.REGIME_ORDER] for k in order]) + [""]
    # ---- tests
    L += ["### Pre-registered primary tests", "",
          ("Units: held-out seeds; per seed, the mean score of the regime's two line winners minus the mean score of the "
           "other four line winners (P3) or minus the coordinator (P4). (a) cluster bootstrap over seeds, one-sided, "
           f"{B} resamples; (b) one-sample t test, one-sided, df = seeds - 1. Holm within each method over the five "
           "tests. Supported: both Holm-adjusted p values below 0.05."), ""]
    rows = [[x["test"], x["pred"], x["n"], f"{s3(x['est'])} [{s3(x['lo'])}, {s3(x['hi'])}]", f"{x['pos']} / {x['neg']}",
             pfmt(x["p_a"]), pfmt(x["holm_a"]), f"{x['t']:.2f}" if np.isfinite(x["t"]) else str(x["t"]), x["df"],
             pfmt(x["p_b"]), pfmt(x["holm_b"]), x["verdict"]] for x in P]
    L += md_table(["test", "prediction", "seeds", "estimate [95% CI]", "seeds for / against", "p(a)", "Holm p(a)", "t",
                   "df", "p(b)", "Holm p(b)", "verdict"], rows) + [""]
    L += ["### Descriptive predictions", ""]
    rows = [["P1", "both R0 lines end with a central best genome", f"{p1[0]} of {p1[1]}", p1[2]],
            ["P2-R1", "both R1 lines end with a decentralized best genome", f"{p2[0]['R1'][0]} of {p2[0]['R1'][1]}", p2[0]['R1'][2]],
            ["P2-R2", "both R2 lines end with a decentralized best genome", f"{p2[0]['R2'][0]} of {p2[0]['R2'][1]}", p2[0]['R2'][2]],
            ["P2", "all four R1 and R2 lines", f"{p2[1][0]} of {p2[1][1]}", p2[1][2]],
            ["P5", "final central share higher in R0 than in R1 and in R2",
             ", ".join(f"{r} {v:.2f}" for r, v in p5[0].items()), p5[1]]]
    L += md_table(["prediction", "rule", "outcome", "verdict"], rows) + [""]
    # ---- secondary
    L += ["### Secondary measures (descriptive, no correction)", ""]
    sec = []
    own = [wk[("R0", ln)] for ln in E.LINES if ("R0", ln) in wk]
    if own:
        v = diffs(sc, "R0", own, ["coordinator"])
        m, lo, hi = ci(v, B)
        sec.append(["S1", "R0: R0 winners minus the coordinator (two-sided interval)", len(v), f"{s3(m)} [{s3(lo)}, {s3(hi)}]"])
    for r in E.REGIME_ORDER:
        best_named = max((np.mean(list(sc[(r, E.key(g))].values())), n) for n, g in E.NAMED.items() if (r, E.key(g)) in sc) \
            if any((r, E.key(g)) in sc for g in E.NAMED.values()) else None
        ownr = [wk[(r, ln)] for ln in E.LINES if (r, ln) in wk]
        if best_named and ownr:
            v = diffs(sc, r, ownr, [E.NAMED_KEY[best_named[1]]])
            m, lo, hi = ci(v, B)
            sec.append([f"S2-{r}", f"{r}: {r} winners minus the best named design there ({E.NAMED_LABEL[best_named[1]]})",
                        len(v), f"{s3(m)} [{s3(lo)}, {s3(hi)}]"])
    for r in E.REGIME_ORDER:
        ms = [(np.mean(list(sc[(r, k)].values())), k) for k in order if (r, k) in sc]
        if ms:
            top = max(ms)
            sec.append([f"S2-top-{r}", f"{r}: highest held-out mean", "-", f"{E.label(top[1])} {f3(top[0])}"])
    L += md_table(["measure", "comparison", "seeds", "estimate [95% CI]"], sec) + [""]
    # second model
    if T2["score"]:
        L += [f"S6. {MLABEL[SECOND]} on the held-out cells it ran (descriptive):", ""]
        rows = []
        for k in order:
            row = [E.label(k)]
            for r in E.REGIME_ORDER:
                v = list(T2["score"].get((r, k), {}).values())
                m, lo, hi = ci(v, B)
                row.append(f"{f3(m)} [{f3(lo)}, {f3(hi)}] (n={len(v)})" if v else "-")
            rows.append(row)
        L += md_table(["design"] + [RLABEL[r] for r in E.REGIME_ORDER], rows) + [""]
        P2nd = primary_tests(T2["score"], W, B)
        rows = [[x["test"], x["n"], f"{s3(x['est'])} [{s3(x['lo'])}, {s3(x['hi'])}]", f"{x['pos']} / {x['neg']}"]
                for x in P2nd if x["n"] > 0]
        if rows:
            L += md_table(["difference (as the primary test)", "seeds", "estimate [95% CI]", "seeds for / against"], rows) + [""]
    # ---- exploratory (added after seeing the results)
    L += ["### Exploratory: the relay gene of Mosaic (added after seeing the results)", "",
          ("Not pre-registered. Every Mosaic design in the held-out test (the named Mosaic and the five Mosaic line winners), "
           f"{MLABEL[MODEL]}: per regime, the mean held-out score of the designs with contact relay minus that of the designs "
           "with network relay (per seed, means over the designs of each kind; 95% cluster-bootstrap interval over seeds), and "
           "the mean input tokens per call and list-price cost per episode of each kind."), ""]
    mos = [k for k in order if k.startswith("mosaic-")]
    con = [k for k in mos if "-con-" in k]
    net = [k for k in mos if "-net-" in k]
    rows = []
    for r in E.REGIME_ORDER:
        if not con or not net:
            continue
        v = diffs(sc, r, con, net)
        m, lo_, hi_ = ci(v, B)

        def tok(keys):
            a_, n_ = 0.0, 0
            for k in keys:
                for s_ in E.HELDOUT_SEEDS[r]:
                    rec = episode(MODEL, r, k, s_)
                    if rec is not None:
                        a_ += rec["llm"]["prompt_tokens"] / max(1, rec["llm"]["calls"])
                        n_ += 1
            return a_ / max(1, n_)
        cc = np.mean([np.mean(list(T["cost"][(r, k)].values())) for k in con if (r, k) in T["cost"]])
        cn = np.mean([np.mean(list(T["cost"][(r, k)].values())) for k in net if (r, k) in T["cost"]])
        rows.append([RLABEL[r], f"{len(con)} / {len(net)}",
                     f3(np.mean([np.mean(list(sc[(r, k)].values())) for k in con if (r, k) in sc])),
                     f3(np.mean([np.mean(list(sc[(r, k)].values())) for k in net if (r, k) in sc])),
                     f"{s3(m)} [{s3(lo_)}, {s3(hi_)}]", f"{tok(con):.0f} / {tok(net):.0f}", f"{cc:.4f} / {cn:.4f}"])
    L += md_table(["regime", "designs (contact / network)", "contact mean", "network mean", "contact minus network [95% CI]",
                   "input tokens per call (contact / network)", "US$ per episode (contact / network)"], rows) + [""]
    if ("R1", 0) in W:
        w = W[("R1", 0)]
        variants = [("R1 line 0 winner", w), ("relay switched to network", dict(w, mos_relay="network")),
                    ("fade switched off", dict(w, mos_fade=0)), ("both (the named Mosaic)" if E.key(dict(
                        w, mos_relay="network", mos_fade=0)) == E.NAMED_KEY["mosaic"] else "both",
                        dict(w, mos_relay="network", mos_fade=0))]
        if E.family(w) == "mosaic":
            L += [("Matched decomposition in R1 (exploratory; added after seeing the results; scripts/nc_evo_regimes_run.py "
                   "explore): the R1 line 0 winner with one new Mosaic gene switched back to the roost's value, on the "
                   "R1 held-out seeds. Differences are paired by seed; 95% cluster-bootstrap intervals."), ""]
            rows = []
            k0 = E.key(w)
            for lab, g in variants:
                k = E.key(g)
                v = [rec["result"]["score"] for s_ in E.HELDOUT_SEEDS["R1"] for rec in [episode(MODEL, "R1", k, s_)] if rec]
                tk = [rec["llm"]["prompt_tokens"] / max(1, rec["llm"]["calls"]) for s_ in E.HELDOUT_SEEDS["R1"]
                      for rec in [episode(MODEL, "R1", k, s_)] if rec]
                m, lo_, hi_ = ci(v, B)
                if k != k0 and v:
                    d = [episode(MODEL, "R1", k0, s_)["result"]["score"] - episode(MODEL, "R1", k, s_)["result"]["score"]
                         for s_ in E.HELDOUT_SEEDS["R1"] if episode(MODEL, "R1", k, s_) and episode(MODEL, "R1", k0, s_)]
                    dm, dlo, dhi = ci(d, B)
                    dd = f"{s3(dm)} [{s3(dlo)}, {s3(dhi)}]"
                else:
                    dd = "-"
                rows.append([lab, k, len(v), f"{f3(m)} [{f3(lo_)}, {f3(hi_)}]" if v else "-", dd,
                             f"{np.mean(tk):.0f}" if tk else "-"])
            L += md_table(["design", "key", "seeds", "fraction rescued [95% CI]", "winner minus this design [95% CI]",
                           "input tokens per call"], rows) + [""]
    # ---- cost
    L += ["### Calls, tokens and cost", "",
          "S7. List-price cost per episode (cached calls priced as if made) on the held-out cells, by design and regime:", ""]
    L += md_table(["design"] + E.REGIME_ORDER, [[E.label(k)] + [f"{np.mean(list(T['cost'][(r, k)].values())):.4f}"
                                                              if (r, k) in T["cost"] else "-" for r in E.REGIME_ORDER]
                                                for k in order]) + [""]
    tot = defaultdict(lambda: np.zeros(6))
    pf = defaultdict(lambda: np.zeros(2))
    for p in (OUT / "episodes").rglob("s*.json"):
        rec = json.loads(p.read_text())
        st = ("exploratory" if rec.get("why") == "explore" else
              "held-out" if rec["seed"] in E.HELDOUT_SEEDS[rec["regime"]] else "evolution")
        k = (st, rec["model"], rec["regime"])
        ll = rec["llm"]
        tot[k] += [1, ll["calls"], ll["prompt_tokens"], ll["output_tokens"], ll["cost_usd"], rec["api"]["cost_usd"]]
        pf[(rec["model"], rec["family"])] += [ll["parse_failures"], ll["calls"]]
    L += md_table(["stage", "model", "regime", "episodes", "calls", "input tokens", "output tokens", "list-price cost ($)",
                   "API spend recorded with the episodes ($)"],
                  [[k[0], MLABEL.get(k[1], k[1]), k[2], int(v[0]), f"{int(v[1]):,}", f"{int(v[2]):,}", f"{int(v[3]):,}",
                    f"{v[4]:.2f}", f"{v[5]:.2f}"] for k, v in sorted(tot.items())]) + [""]
    L += ["Parse failures per 1000 calls by family: " + "; ".join(
        f"{MLABEL.get(m, m)} {E.FAMILY_LABEL[f]} {1000 * v[0] / max(1, v[1]):.1f}" for (m, f), v in sorted(pf.items())) + ".", ""]
    # ---- spend
    L += ["### Spend", "", "API spend of uncached calls from the ledger (experiments/nc/evo_regimes/spend.jsonl):", ""]
    L += md_table(["stage", "model", "part", "episodes", "API spend ($)", "list-price cost ($)"],
                  [[k[0], MLABEL.get(k[1], k[1]), k[2], v[0], f"{v[1]:.3f}", f"{v[2]:.3f}"] for k, v in sorted(S["by"].items())]
                  + [["total", "", "", sum(v[0] for v in S["by"].values()), f"{S['total']:.3f}", ""]]) + [""]
    if S["procs"]:
        L += ["Runner processes (client totals): " + "; ".join(
            f"{p['proc'].rsplit('-', 1)[0]}: {p['episodes_run']} episodes run, US${p['client_api_usd']:.3f}" for p in S["procs"]) + ".", ""]
    L += ["### Figure and files", "",
          ("paper_nc/figures/fig_evo_regimes.pdf/png: (a) composition of the populations by generation in each regime "
           "(both lines pooled, 20 genomes per generation; black lines: share of central genomes in each line; dotted: the "
           "start, 0.5); (b) the mechanisms of the six line winners; (c) held-out fraction rescued (Gemini 2.5 Flash-Lite) "
           "by regime and design, with a box around each line winner in its own regime and the best design of each regime "
           "in bold. The roost is labelled Mosaic. Files: paper_nc/notes/prereg_evo_regimes.md, rescueenv/evo_regimes.py, "
           "scripts/nc_evo_regimes_run.py, scripts/nc_evo_regimes.py, tests/test_evo_regimes.py, experiments/nc/evo_regimes."), ""]
    return "\n".join(L), dict(H=H, W=W, T=T, P=P, D=D, order=order, wk=wk, ranks=ranks)


# ----------------------------------------------------------------------------- figure
def _mech_cells(g) -> list:
    """Short text per column of panel b: family, variant or relay, verify, status, coverage, pairing, fade."""
    m = E.mechanisms(g)
    f = m["family"]
    lab = {"coordinator": "coordinator", "two-level": "two-level"}.get(f, E.FAMILY_LABEL[f])
    if m["central"]:
        return [lab, "central", "", "", "", "", ""]
    var = ""
    if f == "bee":
        var = "verify" if m["verify"] else ("no quorum" if not m["quorum"] else ("no stop" if not m["stop"] else "standard"))
    elif f == "threshold":
        on = [n for n in ("local", "areas", "adaptive") if m[n]]
        var = "all three" if len(on) == 3 else ("+".join(on) or "original")
    elif f == "wolf":
        var = "roles" if m["roles"] else "no roles"
    elif f == "mosaic":
        oo = lambda b: "on" if b else "off"  # noqa: E731
        return [lab, m["relay"], oo(m["verify"]) + ("+maj." if m["majority"] else ""), oo(m["status"]), oo(m["coverage"]),
                oo(m["pairing"]), f"{m['fade']}" if m["fade"] else "none"]
    return [lab, var, "", "", "", "", ""]


def figure(ctx: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.fontsize": 6.5})
    H, W, T, order, wk = ctx["H"], ctx["W"], ctx["T"], ctx["order"], ctx["wk"]
    designs_of = {E.key(g): g for g in W.values()}
    fig = plt.figure(figsize=(180 / 25.4, 6.4))
    fams = E.FAMILIES
    # (a) composition by generation, one panel per regime
    for j, r in enumerate(E.REGIME_ORDER):
        ax = fig.add_axes([0.06 + j * 0.225, 0.66, 0.18, 0.25])
        hs = [H[(r, ln)] for ln in E.LINES if (r, ln) in H]
        if hs:
            G = min(len(h) for h in hs)
            bottom = np.zeros(G)
            n = sum(len(h[0]["population"]) for h in hs)
            for f in fams:
                v = np.array([sum(p["family"] == f for h in hs for p in h[g]["population"]) for g in range(G)], float) / n
                ax.bar(range(G), v, bottom=bottom, color=FAMCOL[f], width=0.8, edgecolor="white", linewidth=0.5)
                bottom += v
            for ln, h in enumerate(hs):
                cs = [share_central(h[g]) for g in range(G)]
                ax.plot(range(G), cs, color="#0b0b0b", lw=0.9, marker="o" if ln == 0 else "s", ms=2.6,
                        ls="-" if ln == 0 else "--", zorder=4)
            ax.set_xticks(range(G))
        ax.axhline(0.5, color="#555555", lw=0.5, ls=":")
        ax.set_ylim(0, 1)
        ax.set_xlabel("generation")
        if j == 0:
            ax.set_ylabel("share of population")
        ax.set_title(RLABEL[r], fontsize=7, loc="left", pad=3)
        if j == 0:
            ax.text(-0.25, 1.08, "a", transform=ax.transAxes, fontsize=9, fontweight="bold")
    handles = [Patch(color=FAMCOL[f], label=E.FAMILY_LABEL[f]) for f in fams]
    handles += [plt.Line2D([0], [0], color="#0b0b0b", marker="o", ms=2.6, lw=0.9, label="central share, line 0"),
                plt.Line2D([0], [0], color="#0b0b0b", marker="s", ms=2.6, lw=0.9, ls="--", label="line 1")]
    fig.legend(handles=handles, loc="upper center", ncol=9, frameon=False, bbox_to_anchor=(0.5, 0.995), handlelength=1.1,
               columnspacing=0.8, handletextpad=0.4, fontsize=6)
    # (d) exploratory: the R1 line 0 winner with one new Mosaic gene reverted, on the R1 held-out seeds
    if ("R1", 0) in W and E.family(W[("R1", 0)]) == "mosaic":
        w = W[("R1", 0)]
        variants = [("evolved winner", w), ("relay: network", dict(w, mos_relay="network")),
                    ("no fade", dict(w, mos_fade=0)), ("both genes", dict(w, mos_relay="network", mos_fade=0))]
        ax = fig.add_axes([0.80, 0.66, 0.155, 0.25])
        for i, (lab, g) in enumerate(variants):
            k = E.key(g)
            recs = [episode(MODEL, "R1", k, s_) for s_ in E.HELDOUT_SEEDS["R1"]]
            v = [r_["result"]["score"] for r_ in recs if r_]
            tk = [r_["llm"]["prompt_tokens"] / max(1, r_["llm"]["calls"]) for r_ in recs if r_]
            if not v:
                continue
            m, lo_, hi_ = ci(v, 10000)
            y = len(variants) - 1 - i
            ax.barh(y, m, color=FAMCOL["mosaic"] if i == 0 else "#e7b3c8", height=0.62)
            ax.plot([lo_, hi_], [y, y], color="#0b0b0b", lw=0.8)
            ax.text(0.03, y, f"{np.mean(tk):,.0f} tokens", va="center", ha="left", fontsize=5.6,
                    color="white" if i == 0 else "#0b0b0b")
        ax.set_yticks(range(len(variants)))
        ax.set_yticklabels([lab for lab, _ in variants][::-1], fontsize=6)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xlabel("fraction rescued, R1")
        ax.set_title("R1 winner with one gene\nreverted (exploratory)", fontsize=6.5, loc="left", pad=3)
        ax.text(-0.62, 1.08, "d", transform=ax.transAxes, fontsize=9, fontweight="bold")
    # (b) winners' mechanisms as a compact grid
    ax = fig.add_axes([0.03, 0.05, 0.43, 0.43])
    cols = ["family", "variant / relay", "verify", "status", "coverage", "pairing", "fade"]
    xs = [1.1, 2.7, 3.95, 4.8, 5.7, 6.6, 7.4]
    keys = sorted(W)
    for i, k in enumerate(keys):
        y = len(keys) - 1 - i
        cells = _mech_cells(W[k])
        fam = E.family(W[k])
        ax.add_patch(plt.Rectangle((-0.05, y - 0.3), 0.14, 0.6, color=FAMCOL[fam], lw=0))
        ax.text(-0.2, y, f"{k[0]} line {k[1]}", ha="right", va="center", fontsize=6.3)
        for x, c in zip(xs, cells):
            ax.text(x, y, c, ha="center", va="center", fontsize=6,
                    color="#0b0b0b" if c not in ("off", "none", "-", "") else "#8a8a8a")
        if i:
            ax.plot([-1.4, 7.9], [y + 0.5, y + 0.5], color="#e2e1dc", lw=0.5)
    for x, c in zip(xs, cols):
        ax.text(x, len(keys) - 0.5, c, ha="left", va="bottom", fontsize=6, color="#52514e", rotation=30,
                rotation_mode="anchor")
    ax.set_xlim(-1.45, 7.95)
    ax.set_ylim(-0.6, len(keys) + 0.1)
    ax.axis("off")
    fig.text(0.012, 0.535, "b", fontsize=9, fontweight="bold")
    fig.text(0.035, 0.535, "line winners and their mechanisms", fontsize=7)
    # (c) held-out matrix: designs as rows, regimes as columns
    ax = fig.add_axes([0.715, 0.05, 0.2, 0.43])
    sc = T["score"]
    mat = np.full((len(order), 3), np.nan)
    for i, k in enumerate(order):
        for j, r in enumerate(E.REGIME_ORDER):
            if (r, k) in sc:
                mat[i, j] = np.mean(list(sc[(r, k)].values()))
    cmap = LinearSegmentedColormap.from_list("seqblue", ["#f2f6fc", "#9fc2ee", "#2a78d6", "#0d3c78"])
    ok = np.isfinite(mat).any()
    lo, hi = (np.nanmin(mat), np.nanmax(mat)) if ok else (0, 1)
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=lo - 0.02, vmax=hi)
    won = defaultdict(list)
    for (r, ln), k in wk.items():
        won[k].append(r)
    for i, k in enumerate(order):
        for j, r in enumerate(E.REGIME_ORDER):
            if np.isfinite(mat[i, j]):
                best = np.nanmax(mat[:, j]) == mat[i, j]
                lum = (mat[i, j] - lo) / max(1e-9, hi - lo)
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=5.8,
                        color="white" if lum > 0.55 else "#0b0b0b", fontweight="bold" if best else "normal")
                if r in won[k]:
                    ax.add_patch(plt.Rectangle((j - 0.47, i - 0.45), 0.94, 0.9, fill=False, ec="#0b0b0b", lw=0.9))
    lines_of = defaultdict(list)
    for (r, ln), k in sorted(wk.items()):
        lines_of[k].append(f"{r} line {ln}")
    labs = []
    for k in order:
        if k in E.KEY_NAMED:
            lab = E.label(k) + (" (also winner of " + ", ".join(lines_of[k]) + ")" if lines_of[k] else "")
        else:
            lab = " = ".join(lines_of[k]) + f" winner ({E.FAMILY_LABEL[E.family(designs_of[k])]})"
        labs.append(lab)
    n_named = sum(1 for k in order if k in E.KEY_NAMED)
    ax.axhline(n_named - 0.5, color="white", lw=2.5)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labs, fontsize=5.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(E.REGIME_ORDER, fontsize=6.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.08, pad=0.03)
    cb.ax.tick_params(labelsize=5.5, length=2)
    cb.outline.set_visible(False)
    cb.set_label("held-out fraction rescued", fontsize=6)
    fig.text(0.50, 0.535, "c", fontsize=9, fontweight="bold")
    fig.text(0.523, 0.535, "held-out fraction rescued by regime", fontsize=7)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(FIG) + ".pdf")
    fig.savefig(str(FIG) + ".png", dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def append(md: str, replace_own: bool):
    text = RESULTS.read_text()                       # re-read just before appending
    if HEAD + "\n" in text:
        if not replace_own:
            raise SystemExit(f"{HEAD} already in {RESULTS}; use --replace-own to replace this script's own section")
        i = text.index(HEAD + "\n")
        after = text[i + len(HEAD):]
        if "\n## " in after:
            raise SystemExit("the existing section is not the last one; not replacing")
        text = text[:i].rstrip("\n") + "\n"
    RESULTS.write_text(text.rstrip("\n") + "\n\n" + md.rstrip("\n") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--no-fig", action="store_true")
    ap.add_argument("--replace-own", action="store_true")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    md, ctx = build(a.boot)
    if a.print:
        print(md)
    if not a.no_fig:
        figure(ctx)
    if not a.no_md:
        append(md, a.replace_own)


if __name__ == "__main__":
    main()
