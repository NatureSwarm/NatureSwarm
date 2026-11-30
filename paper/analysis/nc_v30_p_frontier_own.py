#!/usr/bin/env python3
"""Analysis of P-frontier-own (pre-registered in registrations/prereg_p-frontier-own.md).

  python3 scripts/nc_v30_p_frontier_own.py [--write]   # registered tests H1-H4, sensitivity and descriptive tables;
                                                        # --write updates summary.md and the RESULTS_NC.md section

Unit: world instance (world, seed). D = Argon raw-report coordinator (check A, OpenRouter) minus Argon neighbour-only
Mosaic (this study, Gemini API), same cell. Tests: scripts/nc_span.py test (cluster bootstrap over world instances,
seeds within world type, 10,000 resamples; linear model with world effect and a t reference, df = instances - worlds),
Holm over H1-H4 per method.
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_span as NS  # noqa: E402

OUT = ROOT / "experiments/nc/v30/P-frontier-own"
NEW = OUT / "span/rescue/gemini-4-argon"
NEW_OR = OUT / "span/rescue/or_google_gemini-4-argon"   # amendment A3: the cell re-run through OpenRouter
STRONG = ROOT / "experiments/nc/strong_checks/span/rescue/or_google_gemini-4-argon"
FSPAN = ROOT / "experiments/nc/frontier_span/span/rescue"
COMP = ROOT / "experiments/nc/competent_centre/span/rescue/or_google_gemini-4-argon"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
HEAD = "## P-frontier-own: Gemini 4 Argon's coordinator against its own neighbour-only Mosaic (pre-registered)"
MCF, RAW = "mosaic-11101-con-f10", "hierarchy"
WORLDS, SIZES, SEEDS = ("simple", "complex"), (32, 64, 128), (0, 1, 2)
B = 10000


def _rec(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def score(root: Path, w, n, design, s):
    r = _rec(root / f"{w}-{n}" / design / f"s{s}.json")
    return None if r is None else float(r["result"]["score"])


def coord(w, n, s, anchor=False):
    if anchor and n == 128:
        return score(FSPAN / "gemini-4-argon", w, n, RAW, s)
    return score(STRONG, w, n, RAW, s)


ONE_PROVIDER = False   # descriptive check of A3: Gemini API cells only


def own(w, n, s):
    v = score(NEW, w, n, MCF, s)
    if v is None and not ONE_PROVIDER:
        v = score(NEW_OR, w, n, MCF, s)
    return v


def flash(w, n, s):
    return score(FSPAN / "gemini-2.5-flash-lite", w, n, MCF, s)


def thr_argon(w, n, s):
    d = COMP / f"{w}-{n}"
    if not d.exists():
        return None
    for sub in sorted(d.iterdir()):
        if sub.is_dir() and "threshold" in sub.name:
            return score(COMP, w, n, sub.name, s)
    return None


def D(w, n, s, anchor=False):
    a, b = coord(w, n, s, anchor), own(w, n, s)
    return None if a is None or b is None else a - b


def frame(fn) -> pd.DataFrame:
    rows = []
    for w in WORLDS:
        for s in SEEDS:
            v = fn(w, s)
            if v is not None and np.isfinite(v):
                rows.append({"world": w, "model": "gemini-4-argon", "seed": s, "value": float(v)})
    return pd.DataFrame(rows, columns=["world", "model", "seed", "value"])


def mean_sizes(f):
    def g(w, s):
        v = [f(w, n, s) for n in SIZES]
        return None if any(x is None for x in v) else float(np.mean(v))
    return g


def slope(f):
    def g(w, s):
        v = [f(w, n, s) for n in SIZES]
        if any(x is None for x in v):
            return None
        return float(np.polyfit([np.log2(n / 8) for n in SIZES], v, 1)[0])
    return g


def run_test(d: pd.DataFrame, alt: str) -> dict:
    if len(d) < 2:
        return None
    if alt == "two-sided":
        lo, hi = NS.test(d, "less", B), NS.test(d, "greater", B)
        return dict(lo, p_a=min(1.0, 2 * min(lo["p_a"], hi["p_a"])), p_b=min(1.0, 2 * min(lo["p_b"], hi["p_b"])))
    return NS.test(d, alt, B)


def tests(anchor=False) -> list:
    T = [("H1", "mean over 32-128 drones of D > 0", frame(mean_sizes(lambda w, n, s: D(w, n, s, anchor))), "greater"),
         ("H2", "slope per doubling of D (32-128) < 0", frame(slope(lambda w, n, s: D(w, n, s, anchor))), "less"),
         ("H3", "Argon Mosaic minus Flash-Lite Mosaic, mean over 32-128 (two-sided)",
          frame(mean_sizes(lambda w, n, s: None if own(w, n, s) is None or flash(w, n, s) is None
                           else own(w, n, s) - flash(w, n, s))), "two-sided"),
         ("H4", "D at 128 drones > 0", frame(lambda w, s: D(w, 128, s, anchor)), "greater")]
    out = [{"id": i, "text": t, "d": d, "alt": a, "r": run_test(d, a)} for i, t, d, a in T]
    ha = NS.holm([o["r"]["p_a"] if o["r"] else np.nan for o in out])
    hb = NS.holm([o["r"]["p_b"] if o["r"] else np.nan for o in out])
    for o, a, b in zip(out, ha, hb):
        o["holm_a"], o["holm_b"] = a, b
        if o["r"] is None:
            o["verdict"] = "not testable"
        elif o["alt"] == "two-sided":
            sg = "positive" if o["r"]["est"] > 0 else "negative"
            o["verdict"] = (f"{sg} (both tests)" if a < .05 and b < .05 else
                            f"{sg} (bootstrap only)" if a < .05 else "no sign established")
        else:
            o["verdict"] = "supported" if a < .05 and b < .05 else ("bootstrap only" if a < .05 else "not supported")
    return out


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def pf(p):
    return "-" if p is None or not np.isfinite(p) else ("<0.0001" if p < 1e-4 else f"{p:.4f}")


def tests_md(T) -> list:
    L = ["| test | prediction | instances | estimate [95% CI] | for / against | p(a) | Holm p(a) | model est. (SE), df "
         "| p(b) | Holm p(b) | verdict |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for o in T:
        r = o["r"]
        if r is None:
            L.append(f"| {o['id']} | {o['text']} | {len(o['d'])} | - | - | - | - | - | - | - | {o['verdict']} |")
            continue
        fa = f"{r['neg']} / {r['pos']}" if o["alt"] == "less" else f"{r['pos']} / {r['neg']}"
        L.append(f"| {o['id']} | {o['text']} | {r['units']} | {f3(r['est'])} [{f3(r['lo'])}, {f3(r['hi'])}] | {fa} | "
                 f"{pf(r['p_a'])} | {pf(o['holm_a'])} | {f3(r['lmm'])} ({r['se']:.3f}), {r['df']} | {pf(r['p_b'])} | "
                 f"{pf(o['holm_b'])} | {o['verdict']} |")
    return L


def cell_ci(fn, w, n):
    d = pd.DataFrame([{"world": w, "model": "m", "seed": s, "value": v} for s in SEEDS
                      if (v := fn(w, n, s)) is not None])
    if not len(d):
        return "-"
    m, lo, hi = NS.mean_ci(d, B)
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}] ({len(d)})"


def ledger() -> dict:
    rows = [json.loads(x) for x in (OUT / "spend.jsonl").read_text().splitlines() if x.strip()]
    eng = sum(r.get("api_usd", 0) for r in rows if r.get("row") == "check")
    eps = [r for r in rows if r.get("row") == "episode"]
    client, epsum = {}, {}
    for r in rows:
        if r.get("row") in ("checkpoint", "process"):
            client[r["proc"]] = max(client.get(r["proc"], 0.0), float(r.get("client_api_usd", 0)))
        elif r.get("row") == "episode":
            epsum[r["proc"]] = epsum.get(r["proc"], 0.0) + float(r.get("api_usd", 0))
    tot = eng + sum(max(client.get(p, 0), epsum.get(p, 0)) for p in set(client) | set(epsum))
    return {"engineering": eng, "episodes": eps, "total": tot,
            "episode_sum": sum(float(r["list_usd"]) for r in eps)}


def descriptive_md() -> list:
    L = ["Mean over seeds 0-2 with 95% bootstrap interval over seeds (number of seeds); turn-based.", "",
         "| world | drones | Argon coordinator (check A) | Argon coordinator (Gemini API) | Argon neighbour-only Mosaic "
         "(new) | Flash-Lite neighbour-only Mosaic | Argon threshold drones | D = coordinator minus Argon Mosaic |",
         "|---|---|---|---|---|---|---|---|"]
    for w in WORLDS:
        for n in SIZES:
            L.append(f"| {w} | {n} | {cell_ci(coord, w, n)} | "
                     f"{cell_ci(lambda w_, n_, s: coord(w_, n_, s, True), w, n) if n == 128 else '-'} | "
                     f"{cell_ci(own, w, n)} | {cell_ci(flash, w, n)} | {cell_ci(thr_argon, w, n)} | "
                     f"{cell_ci(D, w, n)} |")
    led = ledger()
    L += ["", "Per episode (new arm): calls, prompt and output tokens (output includes reasoning), truncated replies, "
          "API-limit failures, list price.", "",
          "| world | drones | seed | route | score | calls | prompt tokens | output tokens | truncated | API failures | US$ |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(led["episodes"], key=lambda r: (r["seed"], r["world"], r["n"])):
        route = "OpenRouter" if r["model"].startswith("or/") else "Gemini API"
        L.append(f"| {r['world']} | {r['n']} | {r['seed']} | {route} | {r['score']:.3f} | {r['calls']} | {r['prompt_tokens']:,} | "
                 f"{r['output_tokens']:,} | {r['truncated']} | {r['api_failures']} | {r['list_usd']:.3f} |")
    unread = []
    for w in WORLDS:
        for n in SIZES:
            for s in SEEDS:
                rec = _rec(NEW / f"{w}-{n}" / MCF / f"s{s}.json") or _rec(NEW_OR / f"{w}-{n}" / MCF / f"s{s}.json")
                if rec:
                    unread.append((rec["llm"].get("parse_failures", 0), rec["llm"]["calls"]))
    if unread:
        L += ["", f"Unreadable replies (parse failures): {sum(a for a, _ in unread)} of {sum(b for _, b in unread):,} "
              "drone calls."]
    L += ["", f"Spend (list price of uncached calls, ledger rule of the frontier-span runner): US${led['total']:.2f} of the "
          f"US$80 cap (episodes US${led['episode_sum']:.2f}, engineering calls US${led['engineering']:.4f}); "
          f"{len(led['episodes'])} episodes."]
    return L


def one_provider_md() -> list:
    """Amendment A3's descriptive check: the registered statistics on the Gemini API cells only (the OpenRouter re-run
    cell left out)."""
    global ONE_PROVIDER
    ONE_PROVIDER = True
    try:
        T = tests()
    finally:
        ONE_PROVIDER = False
    return ["", "### Descriptive check of amendment A3: Gemini API cells only (no Holm; not a registered test)", ""] + \
        tests_md([o for o in T if o["id"] in ("H1", "H4")])


def report() -> str:
    T, S = tests(), tests(anchor=True)
    L = [HEAD, "",
         "Pre-registered in paper_nc/notes/prereg_p-frontier-own.md (committed and pushed before any episode). Runner "
         "scripts/nc_v30_p_frontier_own_run.py (the frontier-span study's turn-based code path, unchanged); analysis "
         "scripts/nc_v30_p_frontier_own.py; episodes experiments/nc/v30/P-frontier-own/span. New arm: neighbour-only "
         "Mosaic (contact relay, fade 10) run by Gemini 4 Argon (Gemini API, default reasoning, temperature 0.7, reply "
         "budget 32,768), turn-based, simple and complex span worlds, 32, 64, 128 drones, seeds 0-2. Comparator: the "
         "stored Argon raw-report coordinator of check A in the same cells. D = coordinator minus Argon Mosaic. Unit: "
         "world instance; (a) cluster bootstrap over instances (seeds within world type, 10,000 resamples); (b) linear "
         "model with world effect, t reference; Holm over H1-H4 per method. Amendment A3: the Gemini API stalled during "
         "seed 2; the complex-world 128-drone cell of seed 2 was re-run through OpenRouter (same model) and the "
         "simple-world 128-drone cell of seed 2 is missing (cap), so the tests have 5 instances.", "",
         "### Registered tests", ""] + tests_md(T) + [
         "", "### Registered sensitivity (outside the family): 128-drone coordinator cells from the Gemini API anchors", ""] + \
        tests_md([o for o in S if o["id"] in ("H1", "H4")]) + one_provider_md() + \
        ["", "### Descriptive (not tested)", ""] + descriptive_md()
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    md = report()
    print(md)
    if a.write:
        txt = RESULTS.read_text()
        if HEAD in txt:
            pre, rest = txt.split(HEAD, 1)
            nxt = rest.find("\n## ")
            txt = pre + md.rstrip("\n") + ("\n" + rest[nxt:] if nxt >= 0 else "\n")
        else:
            txt = txt.rstrip("\n") + "\n\n" + md
        RESULTS.write_text(txt)


if __name__ == "__main__":
    main()
