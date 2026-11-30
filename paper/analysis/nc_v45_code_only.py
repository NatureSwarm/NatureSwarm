#!/usr/bin/env python3
"""Analysis of v45 S5 'code-only-baseline' (registrations/prereg_v45_code-only-baseline.md), as registered.

Code-only arms (scripts/nc_v45_code_only_run.py; experiments/nc/v45/code-only-baseline/episodes/code): CT (code-only
response-threshold drones on threshold2-v2 prompts), CM (code-only Mosaic: heuristic_drone.py on roost-v1 prompts with
8 drones, mosaic-11101-con-f10 from 16), CC (classic.py coordinator; 8-drone missions; descriptive).
Language-model comparators: the adaptive-Mosaic study's stored held-out episodes (experiments/nc/v41/adaptive_mosaic/
episodes; span seeds 600-602, missions 600-605), Gemini 2.5 Flash-Lite for the tests.

  K1 (primary) span, 64 and 128 drones: LM coordinator minus CT < 0
  K2 span, 8-128: LM threshold drones minus CT, two-sided
  K3 span, 16-128: LM neighbour-only Mosaic (con-f10) minus CM, two-sided
  K4 rescue-misinfo, rescue-blackout, rescue-basefail: LM roost-v1 minus CM, two-sided
  K5 the same missions: CM minus the LM coordinator > 0
Statistics: scripts/nc_span.py test (cluster bootstrap of seeds within world type or mission, 10,000 resamples; REML
mixed model with a random intercept for the world instance; span t with 4 df, missions 15 df) and holm (over K1-K5
within each method); two-sided p = 2 x the smaller one-sided p (as scripts/nc_v41_adaptive.py two_sided). Supported =
both Holm-adjusted p < 0.05 with the predicted sign (two-sided: sign established).

  python3 scripts/nc_v45_code_only.py [--B 10000] [--no-write]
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
import nc_v45_code_only_run as R  # noqa: E402

HEAD = "## v45 S5: code-only decentralized baseline (pre-registered)"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
V41 = ROOT / "experiments/nc/v41/adaptive_mosaic/episodes"
V45 = ROOT / "experiments/nc/v45"
SPAN = ROOT / "experiments/nc/span/rescue"
G25, G31, OSS = "gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b"
MDIR = {G25: "gemini-2.5-flash-lite", G31: "gemini-3.1-flash-lite", OSS: "or_openai_gpt-oss-20b"}
MLAB = {G25: "Gemini 2.5 Flash-Lite", G31: "Gemini 3.1 Flash-Lite", OSS: "gpt-oss 20B"}
HUB = ["rescue-misinfo", "rescue-blackout", "rescue-basefail"]
ALAB = {"CT": "code-only threshold drones", "CM": "code-only Mosaic", "CC": "code-only coordinator",
        "hierarchy": "LM coordinator", "threshold2-v2": "LM threshold drones", "roost-v1": "LM hand-made Mosaic",
        "con-f10": "LM neighbour-only Mosaic", "mosaic": "LM Mosaic (roost-v1 at 8, con-f10 from 16)"}


# ----------------------------------------------------------------------------- data
def load_code() -> pd.DataFrame:
    rows = []
    for p in sorted((R.COMPACT / R.MODEL).glob("*/*/s*.json")):
        r = json.loads(p.read_text())
        rows.append({"kind": r["kind"], "world": r["world"], "n": int(r["n"]), "arm": r["arm"], "seed": int(r["seed"]),
                     "score": r["score"], "pf": r["code"]["parse_failures"], "dec": r["code"]["decisions"]})
    return pd.DataFrame(rows)


def load_v41(model=G25) -> pd.DataFrame:
    rows = []
    for p in sorted((V41 / MDIR[model]).glob("*/*/s*.json")):
        r = json.loads(p.read_text())
        rows.append({"kind": r["kind"], "world": r["world"], "n": int(r["n"]), "arm": r["arm"], "seed": int(r["seed"]),
                     "score": r["score"]})
    return pd.DataFrame(rows)


def pair(lm: pd.DataFrame, code: pd.DataFrame, lm_arm, code_arm, kind, sizes=None, worlds=None, sign=1,
         model=G25) -> pd.DataFrame:
    """Paired cells (world, n, seed): sign x (LM arm - code arm). lm_arm may be 'mosaic' (roost-v1 at 8, con-f10
    from 16, the designs whose prompts CM reads)."""
    L = lm[lm.kind == kind].copy()
    if lm_arm == "mosaic":
        L = L[((L.n == 8) & (L.arm == "roost-v1")) | ((L.n > 8) & (L.arm == "con-f10"))]
    else:
        L = L[L.arm == lm_arm]
    C = code[(code.kind == kind) & (code.arm == code_arm)]
    m = L.merge(C, on=["world", "n", "seed"], suffixes=("_l", "_c"))
    if sizes is not None:
        m = m[m.n.isin(sizes)]
    if worlds is not None:
        m = m[m.world.isin(worlds)]
    out = pd.DataFrame({"world": m.world, "n": m.n, "model": model, "seed": m.seed,
                        "value": sign * (m.score_l - m.score_c)})
    return out.reset_index(drop=True)


def one(d, alt, B, std):
    dd = d.drop(columns=["n"]) if std else d
    return NS.test(dd, alt, B)


def two_sided(d, B, std):
    g, lo = one(d, "greater", B, std), one(d, "less", B, std)
    g["p_a"] = min(1.0, 2 * min(g["p_a"], lo["p_a"]))
    g["p_b"] = min(1.0, 2 * min(g["p_b"], lo["p_b"])) if np.isfinite(g["p_b"]) and np.isfinite(lo["p_b"]) else np.nan
    return g


def hypotheses(lm, code, B):
    big, all_, mos = [64, 128], [8, 16, 32, 64, 128], [16, 32, 64, 128]
    H = [("K1", "span, 64 and 128 drones: LM coordinator minus CT < 0", "less",
          pair(lm, code, "hierarchy", "CT", "span", big), False),
         ("K2", "span, 8-128 drones: LM threshold drones minus CT (two-sided)", "two",
          pair(lm, code, "threshold2-v2", "CT", "span", all_), False),
         ("K3", "span, 16-128 drones: LM neighbour-only Mosaic minus CM (two-sided)", "two",
          pair(lm, code, "con-f10", "CM", "span", mos), False),
         ("K4", "hub-failure missions: LM hand-made Mosaic (roost-v1) minus CM (two-sided)", "two",
          pair(lm, code, "roost-v1", "CM", "std", worlds=HUB), True),
         ("K5", "hub-failure missions: CM minus the LM coordinator > 0", "greater",
          pair(lm, code, "hierarchy", "CM", "std", worlds=HUB, sign=-1), True)]
    out = []
    for hid, txt, alt, d, std in H:
        r = two_sided(d, B, std) if alt == "two" else one(d, alt, B, std)
        out.append({"id": hid, "text": txt, "alt": alt, "r": r, "units": len(d),
                    "instances": int(d.assign(i=d.world.astype(str) + "|" + d.seed.astype(str)).i.nunique())})
    ha = NS.holm([o["r"]["p_a"] for o in out])
    hb = NS.holm([o["r"]["p_b"] for o in out])
    for o, a, b in zip(out, ha, hb):
        o["holm_a"], o["holm_b"] = a, b
        est = o["r"]["est"]
        if o["alt"] == "two":
            ok = a < 0.05 and b < 0.05 and np.sign(est) == np.sign(o["r"]["lmm"]) and est != 0
            o["verdict"] = (("holds: sign established, " + ("LM ahead" if est > 0 else "code ahead")) if ok else
                            ("bootstrap only" if a < 0.05 else ("mixed model only" if b < 0.05 else
                                                                 "sign not established")))
        else:
            right = (est < 0) if o["alt"] == "less" else (est > 0)
            o["verdict"] = ("holds" if (a < 0.05 and b < 0.05 and right) else
                            ("bootstrap only" if a < 0.05 else ("mixed model only" if b < 0.05 else "does not hold")))
    return out


# ----------------------------------------------------------------------------- descriptive
def ci_mean(v, B, rng):
    v = np.asarray(v, float)
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    bs = [rng.choice(v, len(v)).mean() for _ in range(B)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def slope_per_doubling(d: pd.DataFrame, B: int, rng):
    """Per world instance: OLS slope of the paired difference on log2 n; mean over instances with a bootstrap CI."""
    sl = []
    for (w, s), g in d.groupby(["world", "seed"]):
        if g.n.nunique() >= 3:
            sl.append(np.polyfit(np.log2(g.n.to_numpy(float)), g.value.to_numpy(float), 1)[0])
    return ci_mean(sl, B, rng) + (len(sl),)


def load_other(model) -> pd.DataFrame:
    """Stored LM episodes on the v45 seeds (S2 cells: hierarchy, threshold2-v2 at 8-128; S3: con-f10 at 128; S4:
    roost-v1 missions) and the span study's seeds 1-2 (hierarchy, threshold2-v2, roost-v1)."""
    rows = []
    md = MDIR[model]
    for p in (V45 / "options-x-cadence/episodes" / md).glob("*-*/*/s*.json"):
        arm = p.parent.name
        if arm in ("hierarchy", "threshold2-v2"):
            r = json.loads(p.read_text())
            rows.append({"src": "S2", "kind": "span", "world": r["world"], "n": int(r["n"]), "arm": arm,
                         "seed": int(r["seed"]), "score": r["score"]})
    for p in (V45 / "budget-matched/episodes" / md).glob("*-128/mosaic-11101-con-f10/s*.json"):
        r = json.loads(p.read_text())
        rows.append({"src": "S3", "kind": "span", "world": p.parent.parent.name.split("-")[0], "n": 128,
                     "arm": "con-f10", "seed": int(r["seed"]), "score": r["score"]})
    for p in (V45 / "mosaic-loo/episodes" / md).glob("rescue-*/roost-v1/s*.json"):
        r = json.loads(p.read_text())
        rows.append({"src": "S4", "kind": "std", "world": p.parent.parent.name, "n": 8, "arm": "roost-v1",
                     "seed": int(r["seed"]), "score": r["score"]})
    for p in (SPAN / md).glob("*-*/*/s[12].json"):
        arm = p.parent.name
        if arm in ("hierarchy", "threshold2-v2", "roost-v1"):
            r = json.loads(p.read_text())
            w, n = p.parent.parent.name.split("-")
            rows.append({"src": "span", "kind": "span", "world": w, "n": int(n), "arm": arm, "seed": int(r["seed"]),
                         "score": r["result"]["score"]})
    return pd.DataFrame(rows, columns=["src", "kind", "world", "n", "arm", "seed", "score"])


def descriptive(lm, code, lm_oss, B):
    rng = np.random.default_rng(7)
    D = {}
    test_code = code[((code.kind == "span") & code.seed.isin(R.TEST_SPAN)) | ((code.kind == "std") & code.seed.isin(R.TEST_STD))]
    extra = code[code.seed.isin(R.EXTRA)]
    # means by arm and size / mission (test seeds; 20 extra seeds for the code-only arms)
    means = []
    for kind, conds in (("span", [(w, n) for w in R.WORLDS for n in R.SIZES]), ("std", [(m, 8) for m in R.MISSIONS])):
        for w, n in conds:
            row = {"kind": kind, "world": w, "n": n}
            for arm in (["CT", "CM"] if kind == "span" else ["CT", "CM", "CC"]):
                v = test_code[(test_code.kind == kind) & (test_code.world == w) & (test_code.n == n) & (test_code.arm == arm)].score
                row[arm] = ci_mean(v, B, rng) + (len(v),)
                v = extra[(extra.kind == kind) & (extra.world == w) & (extra.n == n) & (extra.arm == arm)].score
                row[arm + "_extra"] = ci_mean(v, B, rng) + (len(v),)
            for arm in ["hierarchy", "threshold2-v2", "roost-v1", "con-f10"]:
                v = lm[(lm.kind == kind) & (lm.world == w) & (lm.n == n) & (lm.arm == arm)].score
                row[arm] = ci_mean(v, B, rng) + (len(v),)
            means.append(row)
    D["means"] = means
    # slopes per doubling of each LM design minus CT and CM (span, test seeds)
    sl = {}
    for lm_arm in ("hierarchy", "threshold2-v2", "mosaic"):
        for c in ("CT", "CM"):
            d = pair(lm, test_code, lm_arm, c, "span")
            sl[f"{lm_arm} - {c}"] = slope_per_doubling(d, B, rng)
    D["slopes_G25"] = sl
    # CC against the LM coordinator, and CT against LM threshold, on the missions
    mis = {}
    for c, a in (("CC", "hierarchy"), ("CT", "threshold2-v2"), ("CM", "roost-v1"), ("CM", "hierarchy")):
        for m in R.MISSIONS:
            d = pair(lm, test_code, a, c, "std", worlds=[m])
            mis[f"{a} - {c} | {m}"] = ci_mean(d.value, B, rng) + (len(d),)
        d = pair(lm, test_code, a, c, "std", worlds=HUB)
        mis[f"{a} - {c} | hub-failure"] = ci_mean(d.value, B, rng) + (len(d),)
    D["missions_G25"] = mis
    # gpt-oss 20B (span; descriptive analogues of K1-K3)
    oss = {}
    for key, a, c, sizes in (("coordinator - CT, 64-128", "hierarchy", "CT", [64, 128]),
                             ("threshold - CT, 8-128", "threshold2-v2", "CT", None),
                             ("con-f10 - CM, 16-128", "con-f10", "CM", [16, 32, 64, 128])):
        d = pair(lm_oss, test_code, a, c, "span", sizes, model=OSS)
        inst = d.groupby(["world", "seed"]).value.mean()
        oss[key] = ci_mean(inst, B, rng) + (len(inst),)
        for n in (sizes or R.SIZES):
            dn = d[d.n == n]
            oss[f"{key} | n={n}"] = ci_mean(dn.value, B, rng) + (len(dn),)
    D["oss"] = oss
    # other seeds: v45 cells (4500-4503 / 4500-4509) and the span study's seeds 1-2 with three models
    oth = {}
    for model in (G25, G31, OSS):
        O = load_other(model)
        if not len(O):
            continue
        for src in ("S2", "S3", "S4", "span"):
            S = O[O.src == src]
            if not len(S):
                continue
            combos = {"S2": [("hierarchy", "CT"), ("threshold2-v2", "CT")], "S3": [("con-f10", "CM")],
                      "S4": [("roost-v1", "CM")],
                      "span": [("hierarchy", "CT"), ("threshold2-v2", "CT"), ("roost-v1", "CM")]}[src]
            for a, c in combos:
                kind = "std" if src == "S4" else "span"
                d = pair(S, code, a, c, kind, sizes=[8] if (src == "span" and a == "roost-v1") else None, model=model)
                for n, g in d.groupby("n"):
                    oth[f"{MLAB[model]} | {src} | {a} - {c} | n={n}"] = ci_mean(g.value, B, rng) + (len(g),)
    D["other_seeds"] = oth
    D["parse_failures"] = int(code.pf.sum())
    D["decisions"] = int(code.dec.sum())
    return D


# ----------------------------------------------------------------------------- report
def s3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def pf(p):
    return "-" if p is None or not np.isfinite(p) else (f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}")


def cis(t):
    return f"{s3(t[0])} [{s3(t[1])}, {s3(t[2])}] (n={t[3]})"


def mci(t):
    return "-" if not t[3] else f"{f3(t[0])} [{f3(t[1])}, {f3(t[2])}]"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def markdown(H, D, n_code, B) -> str:
    L = [HEAD, ""]
    L.append("Pre-registration: paper_nc/notes/prereg_v45_code-only-baseline.md (committed and pushed before any "
             "episode; amendment Z0 with the frozen file hashes committed and pushed before the first test-seed "
             "episode). Runner scripts/nc_v45_code_only_run.py, new policy rescueenv/code_threshold.py "
             "(tests/test_code_threshold.py), analysis scripts/nc_v45_code_only.py. Compact records: "
             f"experiments/nc/v45/code-only-baseline/episodes ({n_code} code-only episodes). No model call; spend US$0.00 "
             "(cap US$0). Comparators: the adaptive-Mosaic study's stored held-out Gemini 2.5 Flash-Lite episodes "
             "(span seeds 600-602, 6 world instances; missions 600-605, 18 hub-failure mission-seed instances). "
             f"Fallback answers of the code-only rules: {D['parse_failures']} of {D['decisions']} decisions.")
    L.append("")
    L.append(f"Registered tests (fraction rescued; bootstrap {B} resamples of seeds within world type or mission; mixed "
             "model with a random intercept for the world instance, t with 4 df (span) or 15 df (missions); Holm over "
             "K1-K5 within each method; two-sided p = 2 x the smaller one-sided p).")
    L.append("")
    rows = []
    for o in H:
        r = o["r"]
        rows.append([o["id"], o["text"], f"{o['units']} cells / {o['instances']} inst.",
                     f"{s3(r['est'])} [{s3(r['lo'])}, {s3(r['hi'])}]", s3(r["lmm"]), f"{r['pos']}/{r['neg']}",
                     pf(r["p_a"]), pf(o["holm_a"]), pf(r["p_b"]), pf(o["holm_b"]), o["verdict"]])
    L += table(["", "hypothesis", "units", "estimate [95% bootstrap CI]", "mixed-model estimate", "cells +/-",
                "p boot", "Holm", "p mixed", "Holm", "verdict"], rows)
    L.append("")
    L.append("Means of fraction rescued (test seeds; Gemini 2.5 Flash-Lite LM arms; 95% bootstrap CI over seeds; "
             "code-only arms also on 20 extra seeds 4500-4519, descriptive):")
    L.append("")
    rows = []
    for m in D["means"]:
        c = f"{m['world']} {m['n']}" if m["kind"] == "span" else m["world"]
        rows.append([c, mci(m["CT"]), mci(m["CT_extra"]), mci(m["CM"]), mci(m["CM_extra"]),
                     mci(m["CC"]) if "CC" in m else "-", mci(m["hierarchy"]), mci(m["threshold2-v2"]),
                     mci(m["roost-v1"]), mci(m["con-f10"])])
    L += table(["condition", "CT", "CT (20 seeds)", "CM", "CM (20 seeds)", "CC", "LM coordinator", "LM threshold",
                "LM roost-v1", "LM con-f10"], rows)
    L.append("")
    L.append("Slopes per doubling of team size (span, 8-128 drones; LM Gemini 2.5 Flash-Lite minus code-only; mean over "
             "the 6 world instances, bootstrap CI; 'mosaic' = roost-v1 at 8 and con-f10 from 16): "
             + "; ".join(f"{k} {cis(v)}" for k, v in D["slopes_G25"].items()) + ".")
    L.append("")
    L.append("Missions (8 drones; LM Gemini 2.5 Flash-Lite minus code-only, per mission and pooled over the three "
             "hub-failure missions; 6 seeds each): " + "; ".join(f"{k} {cis(v)}" for k, v in D["missions_G25"].items()) + ".")
    L.append("")
    L.append("gpt-oss 20B (span, test seeds; descriptive; pooled values are means over world instances): "
             + "; ".join(f"{k} {cis(v)}" for k, v in D["oss"].items()) + ".")
    L.append("")
    L.append("Other seeds (descriptive; LM minus code-only per cell): v45 seeds 4500-4503 (S2 cells; S3 128-drone "
             "neighbour-only Mosaic) and 4500-4509 (S4 roost-v1 missions), and the span study's seeds 1-2: "
             + "; ".join(f"{k} {cis(v)}" for k, v in D["other_seeds"].items()) + ".")
    L.append("")
    return "\n".join(L) + "\n"


def write_results(md: str):
    text = RESULTS.read_text()
    if HEAD in text:
        a = text.index(HEAD)
        b = text.find("\n## ", a + len(HEAD))
        text = text[:a] + md.rstrip("\n") + ("\n" + text[b:] if b >= 0 else "\n")
    else:
        text = text.rstrip("\n") + "\n\n" + md
    RESULTS.write_text(text)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    code = load_code()
    lm, lm_oss = load_v41(G25), load_v41(OSS)
    H = hypotheses(lm, code, a.B)
    D = descriptive(lm, code, lm_oss, a.B)
    md = markdown(H, D, len(code), a.B)
    print(md)
    res = {"hypotheses": [{k: v for k, v in o.items()} for o in H], "descriptive": D, "episodes": len(code),
           "spend_usd": 0.0}
    if not a.no_write:
        (R.OUT / "results.json").write_text(json.dumps(jsonable(res), indent=1))
        write_results(md)


if __name__ == "__main__":
    main()
