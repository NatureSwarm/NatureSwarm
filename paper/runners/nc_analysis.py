#!/usr/bin/env python3
"""Analysis of the NatureEnv grid: normalized scores, efficiency, exploration, cost, rank-1 shares, Type-II ANOVA,
paired gains over solitary agents, and the main figures. Writes experiments/RESULTS_NC.md (section "Main grid")
and paper_nc/figures/fig2_main.*, fig3_models.*.

  python3 scripts/nc_analysis.py [experiments/nc/main] [--no-md]

--no-md redraws the figures only: RESULTS_NC.md and episodes.pkl are left untouched. Fig. 2a shows two-way
cluster-bootstrap intervals (missions and models resampled, seeds within cells; cluster_ci below); the numbers are
written to RESULTS_NC.md by scripts/nc_round3.py (section "Round-3 revision analyses").
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import math
import sys
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

_POS = [a for a in sys.argv[1:] if not a.startswith("--")]
ROOT = Path(_POS[0] if _POS else "experiments/nc/main")
OUT_MD = Path("experiments/RESULTS_NC.md")
FIG = fig_out()
FIG.mkdir(parents=True, exist_ok=True)
ORGS = ["solitary", "bee", "ant", "flock", "hierarchy", "broadcast"]
ORG_LABEL = {"solitary": "Solitary", "bee": "Bee (recruitment, quorum)", "ant": "Ant (trail marks)",
             "flock": "Flock (local alignment)", "hierarchy": "Coordinator", "broadcast": "Broadcast (all-to-all)"}
# short display names in figures: the hierarchy design is called the coordinator throughout the paper
SHORT_LABEL = {"hierarchy": "Coordinator"}


def short(o: str) -> str:
    return SHORT_LABEL.get(o, o.capitalize())
MODEL_LABEL = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
               "vllm/qwen3-8b": "Qwen3 8B", "vllm/llama3.1-8b": "Llama 3.1 8B", "vllm/olmo2-7b": "OLMo 2 7B",
               "vllm/mistral-7b": "Mistral 7B", "or/google/gemma-3-12b-it": "Gemma 3 12B", "or/openai/gpt-oss-20b": "gpt-oss 20B",
               "or/xiaomi/mimo-v2.6-pro": "MiMo-V2.6-Pro"}
# Models run only as a separate replication with a stronger model. Every pooled table and figure keeps the pre-specified
# models (eight in NatureEnv, four in RescueEnv), so load() leaves these out unless replication=True
# (scripts/nc_strong_model.py and scripts/nc_robust_stats.py read them that way).
REPLICATION_MODELS = ("or/xiaomi/mimo-v2.6-pro",)
REPLICATION_DIRS = {m.replace("/", "_") for m in REPLICATION_MODELS}
FAMILIES = ["nest", "forage", "compete", "migrate"]
FAM_LABEL = {"nest": "Nest-site selection", "forage": "Foraging and trails", "compete": "Competition", "migrate": "Migration"}


def load(root: Path, replication: bool = False) -> pd.DataFrame:
    rows = []
    for f in glob(str(root / "*" / "*" / "*" / "s*.json")):
        if not replication and Path(f).relative_to(root).parts[0] in REPLICATION_DIRS:
            continue
        d = json.loads(Path(f).read_text())
        r, st = d["result"], d["llm"]
        rival = st.get("rival", {})
        rows.append({"model": d["model"], "mission": d["mission"], "family": d["family"], "org": d["org"], "seed": d["seed"],
                     "score": r.get("score"), "share": r.get("share"), "food": r.get("food"), "auc": r.get("auc"),
                     "curve": r.get("curve"), "explored": r.get("explored"), "best_chosen": r.get("best_chosen"),
                     "decoy_chosen": r.get("decoy_chosen"), "decision_round": r.get("decision_round"),
                     "arrived": r.get("arrived"), "lost": r.get("lost"), "cohesion": r.get("cohesion"),
                     "calls": st["calls"], "parse_failures": st["parse_failures"], "prompt_tokens": st["prompt_tokens"],
                     "fallback_parses": st.get("fallback_parses", 0), "order_failures": st.get("order_failures", 0),
                     "output_tokens": st["output_tokens"], "cost": st["cost_usd"], "rival_calls": rival.get("calls", 0),
                     "missing_orders": r.get("missing_orders", 0)})
    return pd.DataFrame(rows)


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # foraging: food relative to the most food any main organization (any model) collected in the same habitat,
    # i.e. the same mission and seed; knockouts and other experiments never set the scale
    base = df[df.family.isin(["forage", "compete"]) & df.org.isin(ORGS)]
    maxfood = base.groupby(["mission", "seed"]).food.max().to_dict()
    def norm(row):
        if row.family in ("nest", "migrate"):
            return row.score
        if row.family == "compete":
            return row.share
        mf = maxfood.get((row.mission, row.seed))
        return row.food / mf if mf else np.nan
    def eff(row):
        if row.family in ("nest", "migrate"):
            return row.auc
        c = row.curve or [0]
        mf = maxfood.get((row.mission, row.seed))
        return float(np.mean(c)) / mf if mf else np.nan
    df["norm"] = df.apply(norm, axis=1)
    df["eff"] = df.apply(eff, axis=1)
    return df


def ci(x, n_boot=2000, seed=0):
    x = np.asarray([v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))], float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    b = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return (float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


def cluster_ci(df: pd.DataFrame, orgs=None, B: int = 10000, seed: int = 0) -> dict:
    """Mean normalized score of each design with a 95% two-way cluster-bootstrap interval: missions and models resampled
    independently with replacement, seeds resampled within every drawn (mission, model) cell. This is the bootstrap of
    scripts/nc_robust_stats.py (cluster_boot), applied to the score of each design instead of its paired gain."""
    from nc_robust_stats import cluster_boot
    out = {}
    for o in orgs or ORGS:
        g = df[df.org == o].dropna(subset=["norm"])
        if g.empty:
            continue
        bt = cluster_boot(g[["mission", "model", "seed", "norm"]].rename(columns={"norm": "diff"}), B, seed)
        out[o] = (bt["est"], bt["lo"], bt["hi"])
    return out


def rank1(df: pd.DataFrame) -> pd.Series:
    wins = {o: 0.0 for o in ORGS}
    cells = 0
    for _, g in df.groupby(["model", "mission", "seed"]):
        if set(ORGS) - set(g.org):
            continue
        cells += 1
        best = g.norm.max()
        top = g[np.isclose(g.norm, best)].org.tolist()
        for o in top:
            wins[o] += 1.0 / len(top)
    return pd.Series({o: 100 * w / cells for o, w in wins.items()}) if cells else pd.Series(dtype=float), cells


def paired_vs_solitary(df: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import binomtest
    piv = df.pivot_table(index=["model", "mission", "seed"], columns="org", values="norm")
    rows = []
    for o in ORGS[1:]:
        if o not in piv or "solitary" not in piv:
            continue
        d = (piv[o] - piv["solitary"]).dropna()
        m, lo, hi = ci(d.values)
        w, l = int((d > 1e-9).sum()), int((d < -1e-9).sum())
        p = binomtest(w, w + l).pvalue if w + l else 1.0
        rows.append({"org": o, "n": len(d), "diff": m, "lo": lo, "hi": hi, "wins": w, "losses": l, "p_sign": p})
    return pd.DataFrame(rows)


def anova(df: pd.DataFrame) -> str:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    d = df.dropna(subset=["norm"])
    if d.org.nunique() < 2 or d.model.nunique() < 1:
        return "insufficient data"
    form = "norm ~ C(org) + C(family) + C(org):C(family)" + (" + C(model)" if d.model.nunique() > 1 else "")
    fit = smf.ols(form, data=d).fit()
    tab = sm.stats.anova_lm(fit, typ=2)
    lines = ["| factor | F | df | p |", "|---|---|---|---|"]
    for k, r in tab.iterrows():
        if k == "Residual":
            continue
        lines.append(f"| {k} | {r['F']:.2f} | {int(r['df'])}, {int(tab.loc['Residual', 'df'])} | {r['PR(>F)']:.2g} |")
    return "\n".join(lines)


def tables(df: pd.DataFrame) -> str:
    out = [f"## Main grid ({ROOT})\n", f"Episodes: {len(df)}; models: {', '.join(sorted(df.model.unique()))}; "
           f"missions: {df.mission.nunique()}; seeds: {sorted(df.seed.unique().tolist())}.\n"]
    out.append("| organization | normalized score [95% CI] | efficiency | exploration | calls/episode | input tokens | output tokens | $/episode | parse failures | fallback parses | unread orders/episode |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for o in ORGS:
        g = df[df.org == o]
        if g.empty:
            continue
        m, lo, hi = ci(g.norm)
        out.append(f"| {o} | {m:.3f} [{lo:.3f}, {hi:.3f}] | {g.eff.mean():.3f} | {g.explored.mean():.3f} | {g.calls.mean():.1f} | "
                   f"{g.prompt_tokens.mean():.0f} | {g.output_tokens.mean():.0f} | {g.cost.mean():.4f} | {g.parse_failures.sum() / max(1, g.calls.sum()):.3f} | "
                   f"{g.fallback_parses.sum() / max(1, g.calls.sum()):.3f} | {g.order_failures.mean():.2f} |")
    out.append("\nNormalized score by mission family (mean over models, missions and seeds):\n")
    out.append("| family | " + " | ".join(ORGS) + " |")
    out.append("|---|" + "---|" * len(ORGS))
    for f in FAMILIES:
        g = df[df.family == f]
        if g.empty:
            continue
        out.append(f"| {f} | " + " | ".join(f"{g[g.org == o].norm.mean():.3f}" if (g.org == o).any() else "-" for o in ORGS) + " |")
    out.append("\nNormalized score by mission:\n")
    out.append("| mission | " + " | ".join(ORGS) + " |")
    out.append("|---|" + "---|" * len(ORGS))
    for mi in sorted(df.mission.unique()):
        g = df[df.mission == mi]
        out.append(f"| {mi} | " + " | ".join(f"{g[g.org == o].norm.mean():.3f}" if (g.org == o).any() else "-" for o in ORGS) + " |")
    out.append("\nNormalized score by model:\n")
    out.append("| model | episodes | " + " | ".join(ORGS) + " |")
    out.append("|---|---|" + "---|" * len(ORGS))
    for md in sorted(df.model.unique()):
        g = df[df.model == md]
        out.append(f"| {md} | {len(g)} | " + " | ".join(f"{g[g.org == o].norm.mean():.3f}" if (g.org == o).any() else "-" for o in ORGS) + " |")
    out.append("\nParsing by model (share of calls; unread coordinator orders per hierarchy episode):\n")
    out.append("| model | parse failures | fallback parses | unread orders |")
    out.append("|---|---|---|---|")
    for md in sorted(df.model.unique()):
        g = df[df.model == md]
        h = g[g.org == "hierarchy"]
        out.append(f"| {md} | {g.parse_failures.sum() / max(1, g.calls.sum()):.3f} | {g.fallback_parses.sum() / max(1, g.calls.sum()):.3f} | "
                   f"{h.order_failures.mean() if not h.empty else float('nan'):.2f} |")
    r, cells = rank1(df)
    if cells:
        out.append(f"\nRank-1 share over {cells} model x mission x seed cells (ties split): "
                   + ", ".join(f"{o} {r[o]:.1f}%" for o in ORGS))
    pv = paired_vs_solitary(df)
    if not pv.empty:
        out.append("\nPaired difference from the solitary colony (same model, mission and seed):\n")
        out.append("| organization | cells | diff [95% CI] | wins/losses | sign-test p |")
        out.append("|---|---|---|---|---|")
        for _, x in pv.iterrows():
            out.append(f"| {x.org} | {x.n} | {x['diff']:+.3f} [{x.lo:+.3f}, {x.hi:+.3f}] | {x.wins}/{x.losses} | {x.p_sign:.2g} |")
    out.append("\nType-II ANOVA on the normalized score:\n")
    out.append(anova(df))
    nest = df[df.family == "nest"]
    if not nest.empty:
        out.append("\nNest-site selection details (best chosen, decoy chosen, decision round):\n")
        out.append("| org | best chosen | decoy chosen | decision round | calls |")
        out.append("|---|---|---|---|---|")
        for o in ORGS:
            g = nest[nest.org == o]
            if not g.empty:
                out.append(f"| {o} | {g.best_chosen.mean():.3f} | {g.decoy_chosen.mean():.3f} | {g.decision_round.mean():.2f} | {g.calls.mean():.1f} |")
    mig = df[df.family == "migrate"]
    if not mig.empty:
        out.append("\nMigration details (fraction arrived, agents lost to predators, cohesion):\n")
        out.append("| org | arrived | lost | cohesion (mean nearest-neighbour distance) |")
        out.append("|---|---|---|---|")
        for o in ORGS:
            g = mig[mig.org == o]
            if not g.empty:
                out.append(f"| {o} | {g.score.mean():.3f} | {g.lost.mean():.2f} | {g.cohesion.mean():.2f} |")
    out.append(f"\nList-price cost of these episodes: ${df.cost.sum():.2f} (agent calls {int(df.calls.sum())}).\n")
    return "\n".join(out) + "\n"


def write_md(text: str, marker: str = "## Main grid"):
    body = OUT_MD.read_text() if OUT_MD.exists() else "# NatureEnv results (Nature Communications version)\n\n"
    if marker in body:
        head, rest = body.split(marker, 1)
        nxt = rest.find("\n## ")
        body = head + text + (rest[nxt + 1:] if nxt >= 0 else "")
    else:
        body += "\n" + text
    OUT_MD.write_text(body)


def figures(df: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    pal = {"solitary": "#8a8a8a", "bee": "#e0a100", "ant": "#b5452f", "flock": "#2a78d6", "hierarchy": "#6b4fb5", "broadcast": "#1baf7a"}
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1.15], hspace=0.6, wspace=0.75)
    # a: aggregated normalized score, 95% two-way cluster-bootstrap intervals (missions and models resampled)
    ax = fig.add_subplot(gs[0, 0])
    cl = cluster_ci(df)
    stats = [cl[o] for o in ORGS]
    ax.barh(range(len(ORGS))[::-1], [s[0] for s in stats], xerr=[[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]],
            color=[pal[o] for o in ORGS], height=0.65, error_kw={"elinewidth": 0.7})
    ax.set_yticks(range(len(ORGS))[::-1]); ax.set_yticklabels([ORG_LABEL[o] for o in ORGS])
    ax.set_xlabel("Normalized score (mean, 95% cluster CI)"); ax.set_title("a  Aggregated performance", loc="left", fontweight="bold")
    # b: profile as a dot plot; each measure is divided by its largest design mean (given in the row label), and
    # the cost measures are plotted as they are, so a smaller dot is cheaper
    axr = fig.add_subplot(gs[0, 1])
    g = df.groupby("org").agg(norm=("norm", "mean"), eff=("eff", "mean"), exp=("explored", "mean"), calls=("calls", "mean"),
                              tok=("prompt_tokens", "mean"))
    rows = [("norm", "Score", "{:.2f}"), ("eff", "Efficiency", "{:.2f}"), ("exp", "Exploration", "{:.2f}"),
            ("calls", "Calls", "{:.0f}"), ("tok", "Input tokens", "{:,.0f}")]
    for i, (col, lab, fmt) in enumerate(rows):
        mx = g[col].max()
        for k, o in enumerate(ORGS):
            if o in g.index and mx:
                axr.scatter(g.loc[o, col] / mx, i + (k - 2.5) * 0.09, color=pal[o], s=9, zorder=3, lw=0)
        axr.axhline(i, color="#e6e6e6", lw=0.5, zorder=1)
    axr.set_yticks(range(len(rows)))
    axr.set_yticklabels([f"{lab}\n(max {fmt.format(g[col].max())})" for col, lab, fmt in rows], fontsize=5.5)
    axr.invert_yaxis(); axr.set_xlim(0, 1.05); axr.set_xticks([0, 0.5, 1])
    axr.set_xlabel("Share of the largest design mean")
    axr.axhline(2.5, color="#999", lw=0.6, ls=":")
    axr.set_title("b  Profile", loc="left", fontweight="bold")
    # c: rank-1 share
    axc = fig.add_subplot(gs[0, 2])
    r, cells = rank1(df)
    if cells:
        axc.bar(range(len(ORGS)), [r[o] for o in ORGS], color=[pal[o] for o in ORGS])
        axc.set_xticks(range(len(ORGS))); axc.set_xticklabels([short(o) for o in ORGS], rotation=45, ha="right")
        axc.set_ylabel("Share of cells where best (%)")
    axc.set_title("c  Best design", loc="left", fontweight="bold")
    # d: family x org heatmap
    axd = fig.add_subplot(gs[1, :2])
    mat = np.array([[df[(df.family == f) & (df.org == o)].norm.mean() for o in ORGS] for f in FAMILIES])
    im = axd.imshow(mat, cmap="Blues", vmin=np.nanmin(mat), vmax=np.nanmax(mat), aspect="auto")
    axd.set_xticks(range(len(ORGS)))
    axd.set_xticklabels([short(o) for o in ORGS], rotation=25, ha="right", rotation_mode="anchor")
    axd.set_yticks(range(len(FAMILIES))); axd.set_yticklabels([FAM_LABEL[f] for f in FAMILIES])
    for i in range(len(FAMILIES)):
        for j in range(len(ORGS)):
            if not np.isnan(mat[i, j]):
                axd.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6,
                         color="white" if mat[i, j] > np.nanmean(mat) else "black")
    axd.set_title("d  Normalized score by mission family", loc="left", fontweight="bold")
    # e: cost vs score
    axe = fig.add_subplot(gs[1, 2])
    for o in ORGS:
        x = df[df.org == o]
        if not x.empty:
            axe.scatter(x.calls.mean(), x.norm.mean(), color=pal[o], s=28)
            off = {"ant": (4, 5), "broadcast": (4, -8), "bee": (-4, 5), "solitary": (4, -2)}.get(o, (3, 2))
            axe.annotate(short(o), (x.calls.mean(), x.norm.mean()), fontsize=6, xytext=off, textcoords="offset points",
                         ha="right" if o == "bee" else "left")
    axe.set_xlabel("LLM calls per episode"); axe.set_ylabel("Normalized score")
    axe.set_title("e  Cost and performance", loc="left", fontweight="bold")
    fig.savefig(FIG / "fig2_main.pdf", bbox_inches="tight"); fig.savefig(FIG / "fig2_main.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    # model x org
    models = [m for m in MODEL_LABEL if m in set(df.model)] + sorted(set(df.model) - set(MODEL_LABEL))
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(models) + 1.2))
    mat = np.array([[df[(df.model == m) & (df.org == o)].norm.mean() for o in ORGS] for m in models])
    im = ax.imshow(mat, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(ORGS))); ax.set_xticklabels([ORG_LABEL[o] for o in ORGS], rotation=20, ha="right")
    ax.set_yticks(range(len(models))); ax.set_yticklabels([MODEL_LABEL.get(m, m) for m in models])
    for i in range(len(models)):
        best = np.nanargmax(mat[i]) if not np.all(np.isnan(mat[i])) else None
        for j in range(len(ORGS)):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6, fontweight="bold" if j == best else "normal",
                        color="white" if mat[i, j] > np.nanmean(mat) else "black")
    fig.colorbar(im, ax=ax, fraction=0.03, label="Normalized score")
    fig.savefig(FIG / "figS_models_heatmap.pdf", bbox_inches="tight"); fig.savefig(FIG / "figS_models_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    df = load(ROOT)
    if df.empty:
        sys.exit(f"no episodes under {ROOT}")
    df = normalize(df)
    main = df[df.org.isin(ORGS)]
    txt = tables(main)
    if "--no-md" not in sys.argv:
        write_md(txt)
    figures(main)
    if "--no-md" not in sys.argv:
        df.to_pickle(ROOT / "episodes.pkl")
    print(txt[:4000])
