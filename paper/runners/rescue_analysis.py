#!/usr/bin/env python3
"""Analysis of RescueEnv (drone search and rescue): per-organization means with bootstrap intervals, paired
differences from the solitary team with sign tests, mission families, models, knockouts, rule-based against
language-model teams, cost, and the leak audit. Appends (or replaces) the section
"## RescueEnv (drone search and rescue)" of experiments/RESULTS_NC.md and writes paper_nc/figures/fig_rescue_main.*
and fig_rescue_extra.*.

  python3 scripts/rescue_analysis.py [--main experiments/nc/rescue_main] [--knockouts experiments/nc/rescue_knockouts]
      [--classic experiments/nc/rescue_classic] [--pilots experiments/nc/rescue_pilot,experiments/nc/rescue_pilot2]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import math
import os
import sys
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = paper_root()
os.chdir(ROOT_DIR)
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_argv, sys.argv = sys.argv, sys.argv[:1]          # nc_analysis reads sys.argv[1] at import
from nc_analysis import REPLICATION_DIRS, ci, write_md  # noqa: E402
sys.argv = _argv

from natureswarm.llm import PRICES_PER_M, nominal_cost  # noqa: E402
from natureswarm.rescueenv.missions import FAMILIES, MISSIONS  # noqa: E402
from natureswarm.rescueenv.orgs import KNOCKOUTS, MAIN_ORGS, NEW_ORGS, ORGS, SHARED_ORGS  # noqa: E402

HEAD = "## RescueEnv (drone search and rescue)"
FIG = fig_out()
PAL = {"solitary": "#8a8a8a", "bee": "#e0a100", "ant": "#b5452f", "flock": "#2a78d6", "hierarchy": "#6b4fb5",
       "broadcast": "#1baf7a", "threshold": "#c2185b", "wolf": "#4d9221", "school": "#f28e2b", "slime": "#1c5cab",
       "firefly": "#9c6ade"}
MARK = {"solitary": "o", "bee": "^", "ant": "v", "flock": "s", "hierarchy": "D", "broadcast": "P",
        "threshold": "X", "wolf": "<", "school": ">", "slime": "h", "firefly": "*"}
LABEL = {"solitary": "Solitary", "bee": "Bee (recruitment, quorum, stop)", "ant": "Ant (marks, evaporation)",
         "flock": "Flock (local alignment)", "hierarchy": "Coordinator", "broadcast": "Broadcast (all-to-all)",
         "threshold": "Threshold (division of labour)", "wolf": "Wolf (pack roles)", "school": "School (quorum near danger)",
         "slime": "Slime mould (adaptive links)", "firefly": "Firefly (synchronized reports)"}
MODEL_LABEL = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
               "or/openai/gpt-oss-20b": "gpt-oss 20B", "or/google/gemma-3-12b-it": "Gemma 3 12B",
               "or/xiaomi/mimo-v2.6-pro": "MiMo-V2.6-Pro", "classic": "Rule-based"}
MODEL_MARK = {"gemini-2.5-flash-lite": "o", "gemini-3.1-flash-lite": "s", "or/openai/gpt-oss-20b": "^",
              "or/google/gemma-3-12b-it": "D", "or/xiaomi/mimo-v2.6-pro": "v"}
KO_PARENT = {k: ORGS[k].kind for k in KNOCKOUTS}


def short(o: str) -> str:
    """Short design name in figures; the hierarchy design is called the coordinator throughout the paper."""
    return "Coordinator" if o == "hierarchy" else o.capitalize()
KO_LABEL = {"bee-noquorum": "Bee, no quorum", "bee-nostop": "Bee, no stop signals", "ant-noevap": "Ant, no evaporation",
            "threshold-fixed": "Threshold, fixed", "wolf-noroles": "Wolf, no roles", "school-noquorum": "School, no quorum",
            "slime-static": "Slime mould, static links", "firefly-nosync": "Firefly, unsynchronized"}


# ----------------------------------------------------------------------------- data
def load(root: str, tag: str, replication: bool = False) -> pd.DataFrame:
    """Episodes under root; models run only as the stronger-model replication are left out unless replication=True."""
    rows = []
    for f in glob(str(Path(root) / "*" / "*" / "*" / "s*.json")):
        if not replication and Path(f).relative_to(root).parts[0] in REPLICATION_DIRS:
            continue
        d = json.loads(Path(f).read_text())
        r, st = d["result"], d["llm"]
        model = d["model"]
        rows.append({
            "set": tag, "model": model, "mission": d["mission"], "family": d["family"], "org": d["org"],
            "seed": d["seed"], "score": r["score"], "auc": r["auc"], "first": r["first_rescue"],
            "coverage": r["coverage"], "lost": r["lost"], "dead": r["dead"], "victims": r["victims"],
            "trapped_share": r["trapped_rescued"] / r["trapped_total"] if r["trapped_total"] else np.nan,
            "late_share": r["late_rescued"] / r["late_total"] if r["late_total"] else np.nan,
            "curve": r["curve"], "counts": r["counts"], "violations": r["audit"]["violations"],
            "site_options": r["audit"]["site_options"], "calls": st["calls"], "parse_failures": st["parse_failures"],
            "fallback": st.get("fallback_parses", 0), "order_failures": st.get("order_failures", 0),
            "in_tok": st["prompt_tokens"], "out_tok": st["output_tokens"], "cost_rec": st["cost_usd"],
            "cost": nominal_cost(model, st["prompt_tokens"], st["output_tokens"]) if model in PRICES_PER_M else 0.0,
            "choices": r.get("choices", []),
        })
    return pd.DataFrame(rows)


def sign_p(w: int, l: int) -> float:
    from scipy.stats import binomtest
    return binomtest(w, w + l).pvalue if w + l else 1.0


def holm(ps: list) -> list:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [1.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def paired(df: pd.DataFrame, a: str, b: str, value: str, keys=("model", "mission", "seed")) -> dict:
    piv = df.pivot_table(index=list(keys), columns="org", values=value)
    if a not in piv or b not in piv:
        return {}
    d = (piv[a] - piv[b]).dropna()
    if d.empty:
        return {}
    m, lo, hi = ci(d.values)
    w, l = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    return {"n": len(d), "diff": m, "lo": lo, "hi": hi, "wins": w, "losses": l, "p": sign_p(w, l)}


def fmt_ci(m, lo, hi, sign=False, nd=3):
    f = f"{{:{'+' if sign else ''}.{nd}f}}"
    return f"{f.format(m)} [{f.format(lo)}, {f.format(hi)}]"


def mean_first(g: pd.DataFrame) -> str:
    x = g["first"].dropna()
    return f"{x.mean():.1f}" if len(x) else "-"


# ----------------------------------------------------------------------------- tables
def tables(llm: pd.DataFrame, ko: pd.DataFrame, cl: pd.DataFrame, pilots: pd.DataFrame) -> str:
    out = [HEAD, ""]
    models = [m for m in MODEL_LABEL if m in set(llm.model)]
    out.append(
        "The drone search-and-rescue scenario lives in the package `rescueenv/` and uses eight drones working from one "
        "base station. They search a 35 x 35-cell disaster area for 18 victims placed in clusters and alone, or 24 in "
        "the late-group mission. Some victims are trapped under rubble and can be rescued only by two drones at the same "
        "time. A fire spreads from the edge of the area in seven of the eight missions and kills the victims it reaches. "
        "Batteries force drones back to base, and radios reach 12 cells, or 6 cells in the short-range mission. "
        "Language-model calls happen only at decision points, such as after a search or on finding victims. The score "
        "is the fraction of victims rescued by tick 60, and efficiency is the mean rescued fraction over the 60 ticks.\n")
    out.append(f"Language-model episodes: {len(llm)} ({', '.join(f'{MODEL_LABEL[m]} {int((llm.model == m).sum())}' for m in models)}); "
               f"missions {llm.mission.nunique()}; seeds {sorted(llm.seed.unique().tolist())}. Knockout episodes: {len(ko)}. "
               f"Rule-based episodes: {len(cl)} (seeds {cl.seed.min() if len(cl) else '-'}-{cl.seed.max() if len(cl) else '-'}).\n")

    # ---- leak audit
    allx = pd.concat([x for x in (llm, ko, cl, pilots) if not x.empty], ignore_index=True)
    out.append(f"The leak audit checked the provenance of {int(allx.site_options.sum())} site options in all {len(allx)} "
               f"episodes, pilots included, and found {int(allx.violations.sum())} violations. The rule-based policy failed "
               f"to parse {int(cl.parse_failures.sum()) if len(cl) else 0} of its "
               f"{int(cl.calls.sum()) if len(cl) else 0} prompts.\n")

    # ---- per organization (LLM pooled)
    out.append("### Organizations (language-model teams, pooled over models, missions and seeds)\n")
    out.append("| organization | rescued [95% CI] | efficiency | first rescue (tick) | coverage | drones lost | "
               "victims lost to fire | trapped rescued | calls/episode | input tokens | output tokens | $/episode | parse failures |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for o in MAIN_ORGS:
        g = llm[llm.org == o]
        if g.empty:
            continue
        out.append(f"| {o} | {fmt_ci(*ci(g.score))} | {g.auc.mean():.3f} | {mean_first(g)} | {g.coverage.mean():.3f} | "
                   f"{g.lost.mean():.2f} | {g.dead.mean():.2f} | {g.trapped_share.mean():.3f} | {g.calls.mean():.1f} | "
                   f"{g.in_tok.mean():.0f} | {g.out_tok.mean():.0f} | {g.cost.mean():.4f} | "
                   f"{g.parse_failures.sum() / max(1, g.calls.sum()):.3f} |")

    # ---- mechanism use
    out.append("\nMechanism use per episode (language-model teams). Social choices are decisions that sent a drone to a site "
               "it knew of only through its organization (an advert, a neighbour, a message, a link, the base or its pack-mate).\n")
    out.append("| organization | decisions | adverts | stop signals | trails | reports sent | reports delivered | staged at danger edge | "
               "social choices | marks followed | relay choices | return choices |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for o in MAIN_ORGS:
        g = llm[llm.org == o]
        if g.empty:
            continue
        cnt = lambda k: np.mean([c.get(k, 0) for c in g.counts])
        ch = [c for cs in g.choices for c in cs]
        nd = max(1, len(ch))
        social = sum(1 for c in ch if c[3] == "site" and c[4] not in ("self", ""))
        out.append(f"| {o} | {len(ch) / len(g):.1f} | {cnt('adverts'):.1f} | {cnt('stops'):.1f} | {cnt('trails'):.1f} | "
                   f"{cnt('messages'):.1f} | {cnt('deliveries'):.1f} | {cnt('staged'):.1f} | {social / nd:.3f} | "
                   f"{sum(1 for c in ch if c[3] == 'follow') / nd:.3f} | {sum(1 for c in ch if c[3] == 'relay') / nd:.3f} | "
                   f"{sum(1 for c in ch if c[3] == 'return') / nd:.3f} |")

    # ---- paired vs solitary
    out.append("\n### Paired differences from the solitary team (same model, mission and seed)\n")
    out.append("Sign tests count the cells where an organization rescued more victims (wins) or fewer (losses) than the "
               "solitary team, and ties are dropped. The Holm column adjusts the sign-test p values for the ten "
               "comparisons with the solitary team.\n")
    out.append("| organization | cells | rescued diff [95% CI] | wins/losses | sign p | Holm p | efficiency diff [95% CI] | wins/losses | sign p |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    rows = []
    for o in MAIN_ORGS[1:]:
        a, b = paired(llm, o, "solitary", "score"), paired(llm, o, "solitary", "auc")
        if a:
            rows.append((o, a, b))
    hp = holm([a["p"] for _, a, _ in rows])
    for (o, a, b), h in zip(rows, hp):
        out.append(f"| {o} | {a['n']} | {fmt_ci(a['diff'], a['lo'], a['hi'], True)} | {a['wins']}/{a['losses']} | {a['p']:.2g} | "
                   f"{h:.2g} | {fmt_ci(b['diff'], b['lo'], b['hi'], True)} | {b['wins']}/{b['losses']} | {b['p']:.2g} |")

    # ---- families and missions
    out.append("\n### Rescued fraction by mission family (language-model teams)\n")
    out.append("| family | " + " | ".join(MAIN_ORGS) + " |")
    out.append("|---|" + "---|" * len(MAIN_ORGS))
    for f in FAMILIES:
        g = llm[llm.family == f]
        if not g.empty:
            out.append(f"| {f} | " + " | ".join(f"{g[g.org == o].score.mean():.3f}" if (g.org == o).any() else "-" for o in MAIN_ORGS) + " |")
    out.append("\nRescued fraction by mission:\n")
    out.append("| mission | " + " | ".join(MAIN_ORGS) + " |")
    out.append("|---|" + "---|" * len(MAIN_ORGS))
    for mi in MISSIONS:
        g = llm[llm.mission == mi]
        if not g.empty:
            out.append(f"| {mi} | " + " | ".join(f"{g[g.org == o].score.mean():.3f}" if (g.org == o).any() else "-" for o in MAIN_ORGS) + " |")
    late = llm[llm.mission == "rescue-late"]
    if not late.empty:
        out.append("\nThe late group of six victims appears unannounced at tick 25, and the table gives the fraction of "
                   "them rescued.\n")
        out.append("| " + " | ".join(MAIN_ORGS) + " |")
        out.append("|" + "---|" * len(MAIN_ORGS))
        out.append("| " + " | ".join(f"{late[late.org == o].late_share.mean():.3f}" for o in MAIN_ORGS) + " |")

    # ---- models
    out.append("\n### Rescued fraction by model\n")
    out.append("| model | episodes | " + " | ".join(MAIN_ORGS) + " |")
    out.append("|---|---|" + "---|" * len(MAIN_ORGS))
    for md in models:
        g = llm[llm.model == md]
        out.append(f"| {MODEL_LABEL[md]} | {len(g)} | " + " | ".join(f"{g[g.org == o].score.mean():.3f}" if (g.org == o).any() else "-" for o in MAIN_ORGS) + " |")
    out.append("\nPaired difference from solitary by model (rescued fraction; mean over missions and seeds, wins/losses):\n")
    out.append("| model | " + " | ".join(MAIN_ORGS[1:]) + " |")
    out.append("|---|" + "---|" * (len(MAIN_ORGS) - 1))
    for md in models:
        g = llm[llm.model == md]
        cells = []
        for o in MAIN_ORGS[1:]:
            a = paired(g, o, "solitary", "score")
            cells.append(f"{a['diff']:+.3f} ({a['wins']}/{a['losses']})" if a else "-")
        out.append(f"| {MODEL_LABEL[md]} | " + " | ".join(cells) + " |")
    out.append("\nParsing by model (share of calls; unread coordinator orders per hierarchy episode):\n")
    out.append("| model | parse failures | fallback parses | unread orders |")
    out.append("|---|---|---|---|")
    for md in models:
        g = llm[llm.model == md]
        h = g[g.org == "hierarchy"]
        out.append(f"| {MODEL_LABEL[md]} | {g.parse_failures.sum() / max(1, g.calls.sum()):.3f} | "
                   f"{g.fallback.sum() / max(1, g.calls.sum()):.3f} | {h.order_failures.mean() if not h.empty else float('nan'):.2f} |")

    out.append("\nShare of drone decisions that could not be parsed, by model and organization. An unparsed decision falls "
               "back to the last option (return to base, or wait at base). Gemini 2.5 Flash-Lite sometimes returned a reply "
               "with hidden thinking and no text, more often for some organizations than for others.\n")
    out.append("| model | " + " | ".join(MAIN_ORGS) + " |")
    out.append("|---|" + "---|" * len(MAIN_ORGS))
    for md in models:
        g = llm[llm.model == md]
        out.append(f"| {MODEL_LABEL[md]} | " + " | ".join(
            f"{g[g.org == o].parse_failures.sum() / max(1, g[g.org == o].calls.sum()):.3f}" for o in MAIN_ORGS) + " |")
    clean = llm[llm.model != "gemini-2.5-flash-lite"]
    if clean.model.nunique() >= 2 and clean.model.nunique() < llm.model.nunique():
        out.append("\nRobustness check without Gemini 2.5 Flash-Lite (its parse failures differ between organizations). "
                   "Paired differences from the solitary team pooled over the other models:\n")
        out.append("| organization | cells | rescued diff [95% CI] | wins/losses | sign p | efficiency diff [95% CI] |")
        out.append("|---|---|---|---|---|---|")
        for o in MAIN_ORGS[1:]:
            a2, b2 = paired(clean, o, "solitary", "score"), paired(clean, o, "solitary", "auc")
            if a2:
                out.append(f"| {o} | {a2['n']} | {fmt_ci(a2['diff'], a2['lo'], a2['hi'], True)} | {a2['wins']}/{a2['losses']} | "
                           f"{a2['p']:.2g} | {fmt_ci(b2['diff'], b2['lo'], b2['hi'], True)} |")

    # ---- knockouts
    if not ko.empty:
        base = llm[(llm.model == "gemini-2.5-flash-lite")]
        out.append("\n### Mechanism knockouts (Gemini 2.5 Flash-Lite; paired with the intact design by mission and seed)\n")
        out.append("| knockout | cells | rescued: knockout minus intact [95% CI] | wins/losses | sign p | efficiency diff [95% CI] | mechanism use (intact -> knockout) |")
        out.append("|---|---|---|---|---|---|---|")
        for k in KNOCKOUTS:
            g = ko[ko.org == k]
            if g.empty:
                continue
            parent = KO_PARENT[k]
            both = pd.concat([g, base[base.org == parent]])
            a = paired(both, k, parent, "score", ("mission", "seed"))
            b = paired(both, k, parent, "auc", ("mission", "seed"))
            if not a:
                continue
            use = mech_use(base[base.org == parent], g, k)
            pi = base[base.org == parent]
            use += (f"; parse failures {pi.parse_failures.sum() / max(1, pi.calls.sum()):.3f} -> "
                    f"{g.parse_failures.sum() / max(1, g.calls.sum()):.3f}")
            out.append(f"| {k} | {a['n']} | {fmt_ci(a['diff'], a['lo'], a['hi'], True)} | {a['wins']}/{a['losses']} | "
                       f"{a['p']:.2g} | {fmt_ci(b['diff'], b['lo'], b['hi'], True)} | {use} |")

    # ---- rule-based vs LLM
    if not cl.empty:
        out.append("\n### Rule-based teams and language-model teams\n")
        out.append("Rule-based drones (`rescueenv/classic.py`) read the same prompts as language-model drones and apply "
                   "textbook rules. Gains are paired differences from the solitary team of the same kind, matched on mission "
                   "and seed, and also on model for language-model teams. The last column compares, on seeds 0-2, the "
                   "language-model mean with the rule-based mean of the same organization.\n")
        out.append("| organization | rule-based rescued [95% CI] | rule-based gain over solitary [95% CI] | LLM rescued | LLM gain over solitary | LLM minus rule-based (seeds 0-2) |")
        out.append("|---|---|---|---|---|---|")
        gains = []
        for o in MAIN_ORGS:
            c = cl[cl.org == o]
            if c.empty:
                continue
            g = llm[llm.org == o]
            cg = paired(cl, o, "solitary", "score", ("mission", "seed")) if o != "solitary" else {}
            lg = paired(llm, o, "solitary", "score") if o != "solitary" else {}
            c3 = c[c.seed.isin(sorted(llm.seed.unique()))]
            diff = g.groupby(["mission", "seed"]).score.mean() - c3.set_index(["mission", "seed"]).score
            diff = diff.dropna()
            dm = ci(diff.values) if len(diff) else (np.nan,) * 3
            out.append(f"| {o} | {fmt_ci(*ci(c.score))} | {fmt_ci(cg['diff'], cg['lo'], cg['hi'], True) if cg else '-'} | "
                       f"{g.score.mean():.3f} | {fmt_ci(lg['diff'], lg['lo'], lg['hi'], True) if lg else '-'} | "
                       f"{fmt_ci(*dm, sign=True)} |")
            if cg and lg:
                gains.append((o, cg["diff"], lg["diff"]))
        if len(gains) >= 4:
            from scipy.stats import spearmanr
            rho, p = spearmanr([x[1] for x in gains], [x[2] for x in gains])
            out.append(f"\nAcross the ten organizations, the Spearman rank correlation between the rule-based gain and "
                       f"the language-model gain over solitary is {rho:+.2f} (p = {p:.2g}).")
        kc = cl[cl.org.isin(KNOCKOUTS)]
        if not kc.empty:
            out.append("\nRule-based knockouts (knockout minus intact, same mission and seed):\n")
            out.append("| knockout | cells | diff [95% CI] | wins/losses | sign p |")
            out.append("|---|---|---|---|---|")
            for k in KNOCKOUTS:
                a = paired(cl[cl.org.isin([k, KO_PARENT[k]])], k, KO_PARENT[k], "score", ("mission", "seed"))
                if a:
                    out.append(f"| {k} | {a['n']} | {fmt_ci(a['diff'], a['lo'], a['hi'], True)} | {a['wins']}/{a['losses']} | {a['p']:.2g} |")

    # ---- cost
    out.append("\n### Calls, tokens and cost\n")
    out.append("Costs apply the list prices in `marsi/llm.py` to the recorded tokens, counting thinking tokens as output.\n")
    out.append("| set | model | episodes | calls | calls/episode | input tokens | output tokens | list cost ($) | $/episode |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    total = 0.0
    for tag, frame in (("main", llm), ("knockouts", ko), ("pilots", pilots)):
        if frame.empty:
            continue
        for md in sorted(set(frame.model)):
            g = frame[frame.model == md]
            total += g.cost.sum()
            out.append(f"| {tag} | {MODEL_LABEL.get(md, md)} | {len(g)} | {int(g.calls.sum())} | {g.calls.mean():.1f} | "
                       f"{int(g.in_tok.sum())} | {int(g.out_tok.sum())} | {g.cost.sum():.2f} | {g.cost.mean():.4f} |")
    out.append(f"\nTotal list-price cost of the RescueEnv language-model runs: ${total:.2f}.\n")
    return "\n".join(out) + "\n"


def mech_use(intact: pd.DataFrame, ko: pd.DataFrame, k: str) -> str:
    key = {"bee-noquorum": "adverts", "bee-nostop": "stops", "ant-noevap": "trails", "school-noquorum": "staged",
           "firefly-nosync": "deliveries"}.get(k)
    if key:
        a = np.mean([c.get(key, 0) for c in intact.counts]) if len(intact) else np.nan
        b = np.mean([c.get(key, 0) for c in ko.counts]) if len(ko) else np.nan
        return f"{key} {a:.1f} -> {b:.1f}"
    if k in ("threshold-fixed", "wolf-noroles", "slime-static"):
        src = {"threshold-fixed": "base", "wolf-noroles": "mate", "slime-static": "link"}[k]

        def share(fr):
            ch = [c for cs in fr.choices for c in cs]
            return sum(1 for c in ch if c[3] == "site" and c[4] == src) / max(1, len(ch))
        name = {"base": "base-reported site", "mate": "pack-mate site", "link": "link"}[src]
        return f"share of {name} choices {share(intact):.3f} -> {share(ko):.3f}"
    return "-"


def place_labels(ax, pts, fontsize=5.4):
    """Annotate points (x, y, text) to their right and nudge labels apart vertically until none overlap."""
    fig = ax.figure
    texts = [ax.annotate(t, (x, y), fontsize=fontsize, xytext=(3.5, 0), textcoords="offset points", va="center",
                         color="#52514e") for x, y, t in pts]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    right = ax.get_window_extent(r).x1
    for t in texts:                       # a label that would run past the right edge goes to the left of its point
        if t.get_window_extent(r).x1 > right:
            t.set_position((-3.5, 0))
            t.set_ha("right")
    fig.canvas.draw()
    for _ in range(60):
        moved = False
        boxes = [t.get_window_extent(r) for t in texts]
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if boxes[i].overlaps(boxes[j]):
                    a, b = (i, j) if boxes[i].y0 <= boxes[j].y0 else (j, i)
                    for k, d in ((a, -1.2), (b, 1.2)):
                        x0, y0 = texts[k].xyann
                        texts[k].xyann = (x0, y0 + d)
                    moved = True
        if not moved:
            break
        fig.canvas.draw()
    return texts


# ----------------------------------------------------------------------------- figures
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    return plt


def schematic(ax, trace_ep: dict | None, mission="rescue-clustered", seed=0, tick=30):
    """The disaster area at one tick: rubble, fire, victim sites, base and radio range, and drone tracks."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Circle, Rectangle

    from natureswarm.rescueenv.world import BURN, R, SIZE, fire_timeline, make_rubble, make_sites
    cfg = MISSIONS[mission]
    rub = make_rubble(cfg.name, seed)
    ign = fire_timeline(cfg, seed)
    sites, victims = make_sites(cfg, seed, ign, rub)
    img = np.zeros((SIZE, SIZE))
    img[rub] = 1
    img[(ign <= tick) & (ign + BURN <= tick)] = 2
    img[(ign <= tick) & (ign + BURN > tick)] = 3
    cmap = ListedColormap(["#f4f3ef", "#cfcdc6", "#7a6f66", "#e4572e"])
    ax.imshow(img.T, origin="lower", extent=(-R - 0.5, R + 0.5, -R - 0.5, R + 0.5), cmap=cmap, vmin=0, vmax=3,
              interpolation="nearest")
    if trace_ep is not None:
        tr = trace_ep["result"]["trace"]
        for a in range(len(tr[0])):
            xs = [f[a][0] for f in tr[: tick // 2 + 1]]
            ys = [f[a][1] for f in tr[: tick // 2 + 1]]
            ax.plot(xs, ys, color="#2a78d6", lw=0.5, alpha=0.55)
            ax.plot(xs[-1], ys[-1], marker="o", ms=2.6, color="#2a78d6", mec="white", mew=0.4)
    for s in sites:
        n = len(s.victims)
        trapped = any(victims[v].trapped for v in s.victims)
        ax.scatter([s.pos[0]], [s.pos[1]], s=6 + 7 * n, marker="o", facecolor="#111111" if not trapped else "white",
                   edgecolor="#111111", linewidth=0.7, zorder=4)
    ax.add_patch(Rectangle((-1.5, -1.5), 3, 3, facecolor="#6b4fb5", edgecolor="white", lw=0.6, zorder=5))
    ax.add_patch(Circle((0, 0), cfg.comms, fill=False, ls="--", lw=0.6, color="#52514e", zorder=3))
    ax.set_xlim(-R - 0.5, R + 0.5)
    ax.set_ylim(-R - 0.5, R + 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.5)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hs = [Patch(facecolor="#cfcdc6", label="rubble"), Patch(facecolor="#e4572e", label="fire"),
          Patch(facecolor="#7a6f66", label="burnt out"),
          Line2D([], [], ls="none", marker="o", mfc="#111111", mec="#111111", ms=3.5, label="victims"),
          Line2D([], [], ls="none", marker="o", mfc="white", mec="#111111", ms=3.5, label="with trapped"),
          Patch(facecolor="#6b4fb5", label="base"), Line2D([], [], ls="--", color="#52514e", lw=0.6, label="radio range"),
          Line2D([], [], color="#2a78d6", lw=0.8, marker="o", ms=2.5, label="drone tracks")]
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.03), frameon=False, handlelength=1.1,
              borderaxespad=0, labelspacing=0.3, ncol=2, columnspacing=0.8, fontsize=5.6)


def figures(llm: pd.DataFrame, ko: pd.DataFrame, cl: pd.DataFrame, trace_ep):
    plt = style()
    FIG.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.2, 6.0))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.0], height_ratios=[1, 0.9], hspace=0.62, wspace=0.55,
                          left=0.065, right=0.985, top=0.955, bottom=0.075)
    ax = fig.add_subplot(gs[0, 0])
    schematic(ax, trace_ep)
    ax.set_title("a  Disaster area at tick 30", loc="left", fontweight="bold")
    # b: rescued fraction by organization, LLM pooled and rule-based
    axb = fig.add_subplot(gs[0, 2])
    order = sorted(MAIN_ORGS, key=lambda o: llm[llm.org == o].score.mean() if (llm.org == o).any() else -1)
    ys = np.arange(len(order))
    for y, o in zip(ys, order):
        m, lo, hi = ci(llm[llm.org == o].score)
        axb.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt=MARK[o], color=PAL[o], ms=4.2, elinewidth=0.9, capsize=0,
                     mec="white", mew=0.4)
        if (cl.org == o).any():
            axb.plot(cl[cl.org == o].score.mean(), y, marker="|", color="#0b0b0b", ms=6, mew=0.9)
    axb.set_yticks(ys)
    axb.set_yticklabels([short(o) for o in order])
    axb.set_xlabel("Victims rescued (fraction)")
    axb.grid(axis="x", lw=0.3, color="#dddddd")
    axb.set_axisbelow(True)
    axb.plot([], [], marker="|", ls="none", color="#0b0b0b", ms=6, mew=0.9, label="rule-based")
    axb.plot([], [], marker="o", ls="none", color="#8a8a8a", ms=4, label="language models, 95% CI")
    axb.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), frameon=False, handletextpad=0.3, ncol=1)
    axb.set_title("c  Rescued by design", loc="left", fontweight="bold")
    # c: paired difference vs solitary per model
    axc = fig.add_subplot(gs[0, 1])
    others = [o for o in order if o != "solitary"]
    models = [m for m in MODEL_LABEL if m in set(llm.model) and m != "classic"]
    for y, o in enumerate(others):
        a = paired(llm, o, "solitary", "score")
        if a:
            axc.plot([a["lo"], a["hi"]], [y, y], color=PAL[o], lw=2.2, solid_capstyle="round", alpha=0.45)
            axc.plot(a["diff"], y, marker=MARK[o], color=PAL[o], ms=4.2, mec="white", mew=0.4, zorder=4)
        for j, md in enumerate(models):
            b = paired(llm[llm.model == md], o, "solitary", "score")
            if b:
                axc.plot(b["diff"], y + 0.28, marker=MODEL_MARK[md], ms=2.4, color="#52514e", mfc="none", mew=0.5, ls="none")
    axc.axvline(0, color="#52514e", lw=0.6)
    axc.set_yticks(range(len(others)))
    axc.set_yticklabels([short(o) for o in others])
    axc.set_xlabel("Rescued minus solitary (paired)")
    for md in models:
        axc.plot([], [], marker=MODEL_MARK[md], ms=2.6, color="#52514e", mfc="none", mew=0.5, ls="none", label=MODEL_LABEL[md])
    axc.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), frameon=False, handletextpad=0.2, fontsize=5.6,
               ncol=2, columnspacing=0.8)
    axc.set_title("b  Gain over solitary drones", loc="left", fontweight="bold")
    # d, e: efficiency curves, shared and new designs
    for col, (group, title) in enumerate(((SHARED_ORGS, "d  Rescue curves, NatureEnv designs"),
                                          (["solitary"] + NEW_ORGS, "e  Rescue curves, new designs"))):
        axd = fig.add_subplot(gs[1, col])
        for i, o in enumerate(group):
            g = llm[llm.org == o]
            if g.empty:
                continue
            c = np.mean(np.stack(g.curve.values), axis=0)
            t = np.arange(len(c))
            axd.plot(t, c, color=PAL[o], lw=1.1, ls="-" if o != "solitary" else (0, (2.5, 1.5)))
            axd.plot(t[9::10], c[9::10], ls="none", marker=MARK[o], ms=3.0, color=PAL[o], mec="white", mew=0.3)
            axd.plot([], [], color=PAL[o], marker=MARK[o], ms=3, lw=1.1, label=short(o),
                     ls="-" if o != "solitary" else (0, (2.5, 1.5)))
        axd.set_xlabel("Tick")
        axd.set_ylabel("Victims rescued (fraction)")
        axd.set_xlim(0, 60)
        axd.legend(loc="upper left", frameon=False, handlelength=1.6, labelspacing=0.3)
        axd.set_title(title, loc="left", fontweight="bold")
    # f: mission family x organization heatmap
    axf = fig.add_subplot(gs[1, 2])
    mat = np.array([[llm[(llm.family == f) & (llm.org == o)].score.mean() for o in MAIN_ORGS] for f in FAMILIES])
    im = axf.imshow(mat.T, cmap="Blues", aspect="auto", vmin=np.nanmin(mat), vmax=np.nanmax(mat))
    axf.set_xticks(range(len(FAMILIES)))
    axf.set_xticklabels([f.capitalize() for f in FAMILIES], rotation=30, ha="right")
    axf.set_yticks(range(len(MAIN_ORGS)))
    axf.set_yticklabels([short(o) for o in MAIN_ORGS])
    mid = np.nanmean(mat)
    for i in range(len(FAMILIES)):
        for j in range(len(MAIN_ORGS)):
            if not np.isnan(mat[i, j]):
                axf.text(i, j, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=5.4,
                         color="white" if mat[i, j] > mid else "#0b0b0b")
    axf.set_title("f  Rescued by mission family", loc="left", fontweight="bold")
    for sp in axf.spines.values():
        sp.set_visible(False)
    fig.savefig(FIG / "fig_rescue_main.pdf")
    fig.savefig(FIG / "fig_rescue_main.png", dpi=220)
    plt.close(fig)

    # ---- extra: knockouts, cost against performance, rule-based against LLM gain
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.15, 1, 1], "wspace": 0.62},
                            constrained_layout=False)
    fig.subplots_adjust(left=0.185, right=0.975, bottom=0.18, top=0.9)
    ax = axs[0]
    if not ko.empty:
        base = llm[llm.model == "gemini-2.5-flash-lite"]
        ks = [k for k in KNOCKOUTS if (ko.org == k).any()]
        for y, k in enumerate(ks):
            parent = KO_PARENT[k]
            a = paired(pd.concat([ko[ko.org == k], base[base.org == parent]]), k, parent, "score", ("mission", "seed"))
            if a:
                ax.plot([a["lo"], a["hi"]], [y, y], color=PAL[parent], lw=2.2, alpha=0.45, solid_capstyle="round")
                ax.plot(a["diff"], y, marker=MARK[parent], color=PAL[parent], ms=4.2, mec="white", mew=0.4)
        ax.axvline(0, color="#52514e", lw=0.6)
        ax.set_yticks(range(len(ks)))
        ax.set_yticklabels([KO_LABEL[k] for k in ks])
        ax.set_xlabel("Rescued: knockout minus intact")
    ax.set_title("a  Mechanism knockouts", loc="left", fontweight="bold")
    ax = axs[1]
    pts = []
    for o in MAIN_ORGS:
        g = llm[llm.org == o]
        if g.empty:
            continue
        ax.plot(g.cost.mean() * 1000, g.score.mean(), marker=MARK[o], color=PAL[o], ms=5, mec="white", mew=0.4, ls="none")
        pts.append((g.cost.mean() * 1000, g.score.mean(), short(o)))
    ax.margins(x=0.22, y=0.1)
    place_labels(ax, pts)
    ax.set_xlabel("List cost per episode (US$ x 1000)")
    ax.set_ylabel("Victims rescued (fraction)")
    ax.set_title("b  Cost and performance", loc="left", fontweight="bold")
    ax = axs[2]
    if not cl.empty:
        pts = []
        for o in MAIN_ORGS[1:]:
            cg = paired(cl, o, "solitary", "score", ("mission", "seed"))
            lg = paired(llm, o, "solitary", "score")
            if cg and lg:
                ax.plot(cg["diff"], lg["diff"], marker=MARK[o], color=PAL[o], ms=5, mec="white", mew=0.4, ls="none")
                pts.append((cg["diff"], lg["diff"], short(o)))
        ax.margins(x=0.3, y=0.12)
        place_labels(ax, pts)
        ax.axhline(0, color="#52514e", lw=0.5)
        ax.axvline(0, color="#52514e", lw=0.5)
        ax.set_xlabel("Rule-based gain over solitary")
        ax.set_ylabel("Language-model gain over solitary")
    ax.set_title("c  Gains: rules and LLMs", loc="left", fontweight="bold")
    axs[0].set_title("a  Mechanism knockouts", loc="left", fontweight="bold", x=-0.05)
    fig.savefig(FIG / "fig_rescue_extra.pdf")
    fig.savefig(FIG / "fig_rescue_extra.png", dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="experiments/nc/rescue_main")
    ap.add_argument("--knockouts", default="experiments/nc/rescue_knockouts")
    ap.add_argument("--classic", default="experiments/nc/rescue_classic")
    ap.add_argument("--pilots", default="experiments/nc/rescue_pilot,experiments/nc/rescue_pilot2")
    ap.add_argument("--no-md", action="store_true", help="print the section without writing RESULTS_NC.md")
    a = ap.parse_args()
    llm = load(a.main, "main")
    if llm.empty:
        sys.exit(f"no episodes under {a.main}")
    llm = llm[llm.org.isin(MAIN_ORGS)]
    ko = load(a.knockouts, "knockouts")
    cl = load(a.classic, "classic")
    pilots = pd.concat([load(p, "pilot") for p in a.pilots.split(",") if p], ignore_index=True)
    txt = tables(llm, ko, cl, pilots)
    if not a.no_md:
        write_md(txt, HEAD)
    tr = None
    p = Path(a.main) / "gemini-2.5-flash-lite" / "rescue-clustered" / "hierarchy" / "s0.json"
    if p.exists():
        tr = json.loads(p.read_text())
    figures(llm, ko, cl[cl.org.isin(MAIN_ORGS)] if not cl.empty else cl, tr)
    print(txt)


if __name__ == "__main__":
    main()
