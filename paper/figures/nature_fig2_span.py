"""Fig. 2 of the Nature draft (v7 redesign): inexpensive coordinators fell behind decentralized designs as teams grew;
a frontier coordinator did not, up to 128 drones.

Every plotted value is parsed from experiments/RESULTS_NC.md (through the parsers of scripts/nature_fig_scaling.py and
scripts/nature_fig_regime_map.py, so that each number is read in one place) or read from stored episodes; no number is
typed by hand.

  a  setup: the drone world grows by districts of eight drones (8, 32 and 128 drones outlined); the coordinator reads
     every report, a threshold drone reads what it sees. Prompt tokens per call at 8 and 128 drones (mean of the three
     inexpensive models)                                   "## Competent centres", prompt tokens of every arm
  b  NatureEnv, small teams: mean score of the six original designs with its 95% interval and one point per model
     "## Main grid" (pooled score and the "Normalized score by model" table; the title's claim that the coordinator led
     with each model is checked)
  c  per model: victims rescued by the raw-report coordinator and by the best decentralized design in the same cells,
     with the gap shaded (as v4 Fig. 2b); small points, the coordinator's six episodes (two worlds x seeds 0-2) read
     from experiments/nc/span (Gemini 4 Argon: experiments/nc/strong_checks/span); their means are checked against the
     regime map. Headline: each model's breakpoint and its 128-drone difference with the 95% interval
                                                            "## Span-of-control regime map (figure data)"
  d  mechanism: a real excerpt of a coordinator reply with 128 drones (Gemini 2.5 Flash-Lite, simple world, seed 0,
     tick 6; experiments/nc/span/.../simple-128/hierarchy/s0.logs.jsonl), with the facts about each order read from
     the same call's prompt; and, as in v4 Fig. 2c, where site assignments sent drones with 128 drones, district by
     district: matrices recomputed from the stored episodes with scripts/nc_supp_visuals.py (through
     scripts/nature_fig_scaling.py), the within-district shares in their titles parsed from "## Supplementary visual
     results"
  e  local designs as the team grows: threshold drones and Mosaic with whole-network and neighbour-only relay, with
     their prompt tokens per call; the pre-registered D2 (neighbour-only minus whole-network relay, 128 drones)
                                                            "## Competent centres", "## Information load ...", study D
  f  victims rescued against list price per episode with 128 drones (v4 Fig. 2e): span study, check A, study D
Style: scripts/nature_style.py and scripts/nature_picto.py (Fig. 1's icons and palette).

  python3 scripts/nature_fig2_span.py [--results path] [--out name] [--outdir dir]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import glob
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nature_style as ns  # noqa: E402
import nature_picto as P  # noqa: E402
import nature_typeset as nt  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import nature_fig_scaling as SC  # noqa: E402
import nature_fig_regime_map as RM  # noqa: E402

SIZES = [8, 16, 32, 64, 128]
RAW, MEAN = RM.RAW, RM.MEAN
CHEAP = RM.CHEAP
MINUS = "−"
WORDS = {6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
ARGON = "Gemini 4 Argon"
EPDIR = {"Gemini 2.5 Flash-Lite": "experiments/nc/span/rescue/gemini-2.5-flash-lite",
         "Gemini 3.1 Flash-Lite": "experiments/nc/span/rescue/gemini-3.1-flash-lite",
         "gpt-oss 20B": "experiments/nc/span/rescue/or_openai_gpt-oss-20b",
         ARGON: "experiments/nc/strong_checks/span/rescue/or_google_gemini-4-argon"}
TRACE = "experiments/nc/span/rescue/gemini-2.5-flash-lite/simple-128/hierarchy/s0.logs.jsonl"
TRACE_TICK = 6
TRACE_DRONES = (4, 102, 116, 119)
NAT_MODEL = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
             "or/google/gemma-3-12b-it": "Gemma 3 12B", "or/openai/gpt-oss-20b": "gpt-oss 20B",
             "vllm/llama3.1-8b": "Llama 3.1 8B", "vllm/mistral-7b": "Mistral 7B", "vllm/olmo2-7b": "OLMo 2 7B",
             "vllm/qwen3-8b": "Qwen3 8B"}


# line style of Argon's neighbour-only Mosaic in gap_panel (v38 sets it solid, as neighbour-only relay is in Fig. 2d)
ARGON_MOSAIC_LS = (0, (2.5, 1.3))
# v39: draw the matched control (P-cadence arm) in gap_panel; Fig. 2c of v39 sets it, older figures leave it off
MATCHED = False
MATCHED_LS = (0, (2.5, 1.3))
# v40 (review item 4, one comparator in the main text): gap_panel draws response-threshold drones run by the same model
# (for Argon, threshold drones averaged over the three smaller models) instead of the per-condition best of three
COMP_THRESHOLD = False
# v44 (review fix d): line style of the comparator in the Argon facet, where it is the smaller models' threshold
# drones and not Argon's own; Fig. 2 sets it dotted, older figures keep it solid
ARGON_COMP_LS = "-"
# v42 (author request I): draw each smaller model's own neighbour-only Mosaic in gap_panel too (Study D, the design of
# Fig. 2d), not only Argon's; older figures leave it off
MOSAIC_ALL = False
GAP_TEXT = None        # v42: Fig. 2c names the two lines of the gap

CROSSOVER_BASELINE = False      # v50 (round 12, F-3): the facet subtitle names the baseline of the crossover


def m(s):
    return s.replace("-", MINUS)


# ----------------------------------------------------------------------------- parsing
def parse(res):
    D = RM.parse(res)
    S = SC.parse(res)
    for k in ("nat", "score", "D2", "within", "cost"):
        D[k] = S[k]
    D["span_txt"] = S["span"]
    D["led_by_model"], D["nat_by_model"] = by_model(res)
    D["argon_comp"] = argon_comparator(res)
    D["split"] = district_split(res)
    D["argon_own"] = argon_own_mosaic(res)
    D["mosaic_by_model"] = contact_mosaic_by_model(res)
    D["matched"] = matched_control(res)
    D["thr"], D["thr_bp"] = threshold_comparator(res)
    return D


def threshold_comparator(res):
    """v40: response-threshold drones as Fig. 2c's comparator. Series by model from RESULTS_NC.md's v39 tables (the
    matched-control table's threshold column; for Argon the facet table's 'threshold drones, mean of the smaller
    models'), and the crossing size N* against threshold drones from the v28 reanalysis A3 (planner-tool crossing
    rule). ({model: {N: fraction}}, {model: N* text})"""
    sec = RM.section(res, "## v39: headline estimates")
    out = {}
    for r in RM.rows(RM.sub(sec, "### Fig. 2c: matched-control series by model")):
        if len(r) == 8 and r[1].isdigit():
            out.setdefault(r[0], {})[int(r[1])] = float(r[4]) / 100
    for r in RM.rows(RM.sub(sec, "### Fig. 2c, Argon facet")):
        if len(r) == 7 and r[0].isdigit():
            out.setdefault(ARGON, {})[int(r[0])] = float(r[4]) / 100
    v28 = RM.section(res, "## v28 reanalyses of stored runs")
    t = v28[v28.index("### A3. Breakpoint N* against each fixed design"):]
    t = t[:t.index("### A4.")]
    bp = {}
    for r in RM.rows(t):
        if len(r) == 5 and r[0] == "response-threshold drones":
            bp[r[1]] = r[3]
    assert sorted(bp) == sorted(["Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B"]), bp
    return out, bp


def matched_control(res):
    """v39 (recommendation 2): the P-cadence matched control (a coordinator with the drones' district options and
    one-tick decision speed), by model and team size, from RESULTS_NC.md's v39 table "Fig. 2c: matched-control series
    by model" (mean of the two worlds' means over seeds 0-2, the convention of the coordinator line). Gemini 4 Argon
    ran no matched control. {model: {N: (coordinator, matched control, envelope)}} in fractions."""
    sec = RM.section(res, "## v39: headline estimates")
    t = RM.sub(sec, "### Fig. 2c: matched-control series by model")
    out = {}
    for r in RM.rows(t):
        if len(r) == 8 and r[1].isdigit():
            out.setdefault(r[0], {})[int(r[1])] = (float(r[2]) / 100, float(r[3]) / 100, float(r[5]) / 100)
    assert sorted(out) == sorted(["Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B"]), out.keys()
    assert all(sorted(v) == list(SIZES) for v in out.values()), out
    return out


def argon_own_mosaic(res):
    """v30 (P-frontier-own): Gemini 4 Argon's own neighbour-only Mosaic, turn-based, 32 to 128 drones, mean of the two
    worlds' seed means (the simple world's 128-drone cell has two seeds), from the study's descriptive table"""
    sec = RM.section(res, "## P-frontier-own")
    t = sec[sec.index("### Descriptive (not tested)"):]
    out = {}
    for r in RM.rows(t):
        if len(r) == 8 and r[0] in ("simple", "complex"):
            out[(r[0], int(r[1]))] = float(r[4].split()[0])
    return {n: (out[("simple", n)] + out[("complex", n)]) / 2 for n in (32, 64, 128)}


def contact_mosaic_by_model(res):
    """v42 (author request I): neighbour-only ('contact relay') Mosaic by smaller model and team size, from
    RESULTS_NC.md's "Study D: fraction rescued by team size" (per world, means over seeds 0-2), averaged over the two
    worlds as the coordinator line is. The mean over the three models must equal the table's own mean row (Fig. 2d).
    {model: {N: fraction}}"""
    sec = RM.section(res, "## Information load and a capable centre under stress")
    t = RM.sub(sec, "### Study D: fraction rescued by team size")
    per = {}
    for world, part in (("simple", t[t.index("**Simple world**"):t.index("**Complex world**")]),
                        ("complex", t[t.index("**Complex world**"):])):
        for r in RM.rows(part):
            if len(r) >= 7 and r[0] == "Mosaic, contact relay":
                per[(world, r[1])] = [float(x) for x in r[2:7]]
    models = ["Gemini 2.5 Flash-Lite", "Gemini 3.1 Flash-Lite", "gpt-oss 20B"]
    for world in ("simple", "complex"):
        for i in range(5):
            mean = st.mean(per[(world, mo)][i] for mo in models)
            assert abs(mean - per[(world, "mean of the three models")][i]) < 0.0011, (world, i, mean)
    return {mo: {n: (per[("simple", mo)][i] + per[("complex", mo)][i]) / 2 for i, n in enumerate(SIZES)}
            for mo in models}


def by_model(res):
    """{model: True if the coordinator ('hierarchy') had the highest normalized score with that model} and the
    per-model scores, from the main grid's "Normalized score by model" table (panel b pools these models)"""
    i = res.index("## Main grid")
    sec = res[i:res.find("\n## ", i + 5)]
    t = sec[sec.index("Normalized score by model"):]
    rows = []
    for ln in [ln for ln in t.splitlines()[1:] if ln.strip()]:
        if not ln.startswith("|"):
            break
        rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
    head, body = rows[0], [r for r in rows[1:] if not r[0].startswith("---")]
    designs = head[2:]
    led, scores = {}, {}
    for r in body:
        v = dict(zip(designs, (float(x) for x in r[2:])))
        led[r[0]] = max(v, key=v.get) == "hierarchy"
        scores[r[0]] = v
    return led, scores


def argon_comparator(res):
    sec = RM.section(res, "## Span-of-control regime map")
    comps = {r[-1] for r in RM.rows(sec) if len(r) >= 8 and r[0] == RAW and r[1] == ARGON}
    assert len(comps) == 1, comps
    return comps.pop()


def district_split(res):
    """128 drones, both worlds pooled: within / neighbouring / two or more districts away, per design"""
    sv = RM.section(res, "## Supplementary visual results")
    blk = sv[sv.index("With 128 drones, both worlds pooled"):]
    out = {}
    for r in RM.rows(SC.first_table(blk)):
        if len(r) == 5 and r[0] != "design":
            out[r[0]] = tuple(RM.num(x) for x in r[2:5])
    cheap = [out[f"coordinator, {mm}"] for mm in CHEAP]
    out["coordinator, inexpensive"] = tuple(sum(c[k] for c in cheap) / 3 for k in range(3))
    return out


def episodes(model, n):
    """the coordinator's stored fractions rescued at size n: [(world, seed, score)]"""
    out = []
    for w in ("simple", "complex"):
        for f in sorted(glob.glob(str(ns.ROOT / EPDIR[model] / f"{w}-{n}" / "hierarchy" / "s[0-2].json"))):
            out.append((w, f, json.load(open(f))["result"]["score"]))
    return out


def trace_excerpt():
    """the reply of the coordinator call at TRACE_TICK and the facts about the orders, read from its prompt"""
    L = [json.loads(ln) for ln in open(ns.ROOT / TRACE)]
    prompt = next(d["prompt"] for d in L if "prompt" in d and int(d["tick"]) == TRACE_TICK)
    reply = next(d["text"] for d in L if "out" in d and int(d["tick"]) == TRACE_TICK)
    system = next(d["system"] for d in L if "system" in d)
    n_opts = len(re.findall(r"^\d+\. ", prompt, re.M))
    idle = re.search(r"Idle drones awaiting orders: (.*)\.", prompt).group(1).split(",")
    orders = {int(a): int(b) for a, b in re.findall(r"^DRONE (\d+): (\d+)$", reply, re.M)}
    pos = {}
    for k in TRACE_DRONES:
        g = re.search(rf"^- drone {k}: (\d+) (east|west), (\d+) (north|south) of base ([A-D][1-4])", prompt, re.M)
        pos[k] = (int(g.group(1)) * (1 if g.group(2) == "east" else -1),
                  int(g.group(3)) * (1 if g.group(4) == "north" else -1), g.group(5))
    sites = {}
    for o in set(orders[k] for k in TRACE_DRONES):
        g = re.search(rf"^{o}\. Go to the site (\d+) (east|west), (\d+) (north|south) of base ([A-D][1-4])", prompt,
                      re.M)
        dx, dy, b = (int(g.group(1)) * (1 if g.group(2) == "east" else -1),
                     int(g.group(3)) * (1 if g.group(4) == "north" else -1), g.group(5))
        rep = re.search(rf"^- the site {g.group(1)} {g.group(2)}, {g.group(3)} {g.group(4)} of base {b}: (.*)$",
                        prompt, re.M).group(1)
        sites[o] = (dx, dy, b, rep)
    sep = int(re.search(r"neighbouring bases are (\d+) cells apart", system).group(1))
    speed = int(re.search(r"Drones fly up to (\d+) cells per tick", system).group(1))

    def xy(dx, dy, b):            # cells from base A1 (letters west to east, numbers south to north)
        return (ord(b[0]) - 65) * sep + dx, (int(b[1]) - 1) * sep + dy

    dist = {k: math.dist(xy(*pos[k]), xy(*sites[orders[k]][:3])) for k in TRACE_DRONES}
    first = reply.split("\n\n")[0]
    return dict(prompt_chars=len(prompt), n_opts=n_opts, n_idle=len(idle), orders=orders, pos=pos, sites=sites,
                dist=dist, lead=first, speed=speed, sep=sep)


# ----------------------------------------------------------------------------- panels
def panel_setup(L, x, y, w, h, D):
    """a: the world grows by districts; who reads what (Fig. 1 icons), with prompt tokens per call as mini bars"""
    L.bg(x, y, w, h, fill=P.BG_A)
    cv = L.canvas(x, y, w, h)
    S, X0, Y0 = 30.0, 3.0, 3.0
    hl = {(i, j): "#FFFFFF" for i in range(4) for j in range(4)}
    cents, d = P.district_world(cv, X0, Y0, S, highlight=hl, drones_per=2, base_s=2.5, drone_s=1.45)
    pts = [(X0 + S + 0.9 * math.sin(t * 7.0), Y0 + t * S) for t in [k / 40 for k in range(41)]]
    P.poly(cv, pts + [(X0 + S + 3.2, Y0 + S), (X0 + S + 3.2, Y0)], fill=P.FIRE_LIGHT, z=1)
    P.line(cv, pts, P.FIRE, 0.9, z=2)
    for t in (0.2, 0.5, 0.8):
        P.arrow(cv, [(X0 + S + 0.2, Y0 + t * S), (X0 + S - 3.2, Y0 + t * S)], P.FIRE, 0.6, head=2.4)
    P.text(cv, X0 + S + 4.0, Y0 + 1.0, "fire", 5.2, "#A84300", va="top")
    for n, lab in ((1, "8 drones"), (2, "32"), (4, "128")):
        side = n * d
        P.rect(cv, X0, Y0 + S - side, side, side, fill="none", edge=P.INK, lw=0.9 if n < 4 else 1.1, z=8)
        cv.text(X0 + side - 0.5, Y0 + S - side + 0.5, lab, fontsize=5.2, color=P.INK, ha="right", va="top",
                fontweight="bold", zorder=9, bbox=dict(boxstyle="round,pad=0.15,rounding_size=0.2", fc="white",
                                                      ec="none"))
        if n == 2:      # check round 1: the drone under the "32" tag peeked out below it; a taller white tag hides it
            cv.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
                (X0 + side - 2.75, Y0 + S - side + 0.2), 2.55, 4.4, fc="white", ec="none", zorder=8.9))
    P.text(cv, X0, Y0 + S + 1.2, "a base station and eight drones per district;\noutlines: teams of 8, 32 and "
           "128 drones", 5.0, P.MUTED, va="top")
    tok = D["tokens"]
    cr, th = tok[(RAW, MEAN)], tok[("threshold drones", MEAN)]
    bx = X0 + S + 9.0
    bw = w - bx - 2.5
    P.text(cv, bx, 2.4, "Who reads what: prompt tokens per call, 8 and 128 drones", 5.6, P.INK, bold=True,
           va="center")
    full = bw - 12.2 - 4.4 - 17.0          # bar length of the largest value (room for its label)
    top = max(cr[-1], th[-1])

    def card(y0, hh, name, col, what, vals, icon):
        P.box(cv, bx, y0, bw, hh, fill="white", edge=P.RULE, r=1.0, z=1)
        icon(bx + 5.6, y0 + hh / 2)
        tx = bx + 12.2
        P.text(cv, tx, y0 + 2.5, name, 5.8, col, bold=True, va="center")
        P.text(cv, tx, y0 + 4.4, what, 5.1, P.INK, va="top")
        for k, (lab, v) in enumerate((("8", vals[0]), ("128", vals[-1]))):
            yb = y0 + hh - 5.0 + k * 2.6
            P.text(cv, tx + 3.6, yb, lab, 5.0, P.MUTED, ha="right", va="center")
            P.rect(cv, tx + 4.4, yb - 1.0, max(full * v / top, 0.4), 2.0, fill=P.tint(col, 0.55 if k == 0 else 0.0),
                   z=3)
            P.text(cv, tx + 4.4 + full * v / top + 0.8, yb, f"{v:,.0f}" + (f" (×{vals[-1] / vals[0]:.1f})" if k else ""),
                   5.0, P.INK, va="center", bold=bool(k))

    card(4.6, 15.6, "Coordinator", ns.COL["coordinator"], "reads every report, orders every idle drone", cr,
         lambda cx, cy: P.hub(cv, cx, cy, P.COORD, dx=2.2, dy=2.2, s=1.45))

    def thr(cx, cy):
        P.drone(cv, cx, cy, 3.6)
        P.circle(cv, cx, cy, 3.9, fill=None, edge=P.DRONE, lw=0.4, ls=(0, (2, 1.5)), z=4)
    card(21.6, 15.6, "Response threshold", ns.COL["threshold"], "reads what it sees (ring), acts on its own threshold", th, thr)
    P.text(cv, bx + bw, 38.9, "mean of the three smaller models", 5.0, P.MUTED, va="center", ha="right")
    return [cr, th]


def panel_nat(ax, D):
    """b: NatureEnv small teams: mean with 95% interval and one point per model"""
    nat, per = D["nat"], D["nat_by_model"]
    order = sorted(nat, key=lambda k: nat[k][0])
    for i, d in enumerate(order):
        key = "coordinator" if d == "hierarchy" else d
        col = ns.COL[key]
        mm, lo, hi = (100 * v for v in nat[d])
        # v35b: the full-width tint behind the coordinator row removed (its bold label and value mark it)
        vals = [100 * per[mo][d] for mo in per]
        assert abs(sum(vals) / len(vals) - mm) < 0.06, (d, sum(vals) / len(vals), mm)     # pooled = mean of models
        P.bar_points(ax, i, vals, col, width=0.62, mean=mm, lo=lo, hi=hi, horizontal=True, fill=P.tint(col, 0.62),
                     ms=2.0, jitter=0.18, seed=i)
        ax.text(2.0, i, f"{mm:.1f}", fontsize=5.4, va="center", ha="left", color=ns.INK, zorder=8,
                fontweight="bold" if key == "coordinator" else "normal")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(["Coordinator" if d == "hierarchy" else d.capitalize() for d in order])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Score, 24 missions (0 to 100)")


def gap_panel(ax, D, model, first):
    """c: one model's coordinator against the best decentralized design, both levels, gap shaded"""
    import numpy as np
    pts = [D["pts"].get((RAW, model, n)) for n in SIZES]
    xs = [n for n, p in zip(SIZES, pts) if p]
    ce = [100 * p["centre"] for p in pts if p]
    co = [100 * p["comp"] for p in pts if p]
    if COMP_THRESHOLD:                   # v40: response-threshold drones, same worlds and seeds
        th = D["thr"][model]
        assert sorted(th) == xs, (model, sorted(th), xs)
        co = [100 * th[n] for n in xs]
    fx = np.exp(np.linspace(np.log(xs[0]), np.log(xs[-1]), 200))
    fc = np.interp(np.log(fx), np.log(xs), ce)
    fo = np.interp(np.log(fx), np.log(xs), co)
    ax.fill_between(fx, fc, fo, where=fc >= fo, color=ns.TINT["centre"], lw=0, zorder=1, interpolate=True)
    ax.fill_between(fx, fc, fo, where=fc < fo, color=ns.TINT["local"], lw=0, zorder=1, interpolate=True)
    bc = ns.COL["best decentralized design"]
    ax.plot(xs, co, color=bc, lw=1.1, zorder=3, ls=ARGON_COMP_LS if model == ARGON else "-")
    ax.plot(xs, co, lw=0, marker="^", ms=3.0, color=bc, mec="white", mew=0.4, zorder=4)
    c, mk = ns.MODEL_RAMP[model], ns.MODEL_MARK[model]
    # the coordinator's six episodes at each size (two worlds x three seeds)
    for n, mean in zip(xs, ce):
        eps = episodes(model, n)
        assert len(eps) == 6, (model, n, len(eps))
        wmeans = [st.mean(s for w, _, s in eps if w == ww) for ww in ("simple", "complex")]
        assert abs(100 * sum(wmeans) / 2 - mean) < 0.06, (model, n, wmeans, mean)        # = the regime map
        jit = [0.94, 0.97, 1.0, 1.03, 1.06, 1.09]
        ax.plot([n * j / 1.015 for j in jit], [100 * s for *_, s in eps], lw=0, marker="o", ms=1.5, mfc="white",
                mec=c, mew=0.45, zorder=3, alpha=0.9)
    ax.plot(xs, ce, color=c, lw=1.3, zorder=5)
    ax.plot(xs, ce, lw=0, marker=mk, ms=5.0 if mk == "*" else 3.4, color=c, mec="white", mew=0.4, zorder=6)
    if model == ARGON:                   # v30 (P-frontier-own): the same model's neighbour-only Mosaic, 32-128 drones
        own = D["argon_own"]
        nx = sorted(own)
        oy = [100 * own[n] for n in nx]
        for n, y in zip(nx, oy):        # it trailed Argon's coordinator at every size it ran
            assert y < ce[xs.index(n)], (n, y)
        mc = ns.COL["Mosaic, neighbour-only"]
        ax.plot(nx, oy, color=mc, lw=0.9, ls=ARGON_MOSAIC_LS, zorder=5)
        ax.plot(nx, oy, lw=0, marker="D", ms=3.6 if MOSAIC_ALL else 2.6, mfc=mc if MOSAIC_ALL else "white", mec=mc,
                mew=0.8, zorder=6)
    if MOSAIC_ALL and model in D.get("mosaic_by_model", {}):   # v42: the same model's neighbour-only Mosaic, 8-128
        mo_ = D["mosaic_by_model"][model]
        mc = ns.COL["Mosaic, neighbour-only"]
        oy = [100 * mo_[n] for n in xs]
        # under the response-threshold line and its triangles (the two often coincide), so that both stay visible:
        # the filled triangle sits inside the larger open diamond
        ax.plot(xs, oy, color=mc, lw=0.9, ls=ARGON_MOSAIC_LS, zorder=2.5)
        ax.plot(xs, oy, lw=0, marker="D", ms=3.6, mfc=mc, mec=mc, mew=0.8, zorder=3.5)   # filled, as in Fig. 2d
    if MATCHED and model in D.get("matched", {}):   # v39: the matched control, same cells as the coordinator line
        mt = D["matched"][model]
        for n, cen, cmp_ in zip(xs, ce, co):          # its table repeats the coordinator and the comparator drawn here
            ref = D["thr"][model][n] if COMP_THRESHOLD else mt[n][2]
            assert abs(100 * mt[n][0] - cen) < 0.06 and abs(100 * ref - cmp_) < 0.06, (model, n, mt[n], cen, cmp_)
        my = [100 * mt[n][1] for n in xs]
        ax.plot(xs, my, color=c, lw=1.0, ls=MATCHED_LS, zorder=5)
        ax.plot(xs, my, lw=0, marker=mk, ms=3.0, mfc="white", mec=c, mew=0.8, zorder=6)
    ns.log2_axis(ax, SIZES, lim=(6.4, 158))
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    if not first:
        ax.set_yticklabels([])
    d128 = D["pts"][(RAW, model, 128)]["y"]
    bp = D["span_txt"].get(model, "")
    if COMP_THRESHOLD:
        # threshold drones are the per-condition best in all 18 cells with 128 drones, so the gap is unchanged
        assert abs((ce[-1] - co[-1]) - d128[0]) < 0.06, (model, ce[-1] - co[-1], d128)
        if model == ARGON:
            assert all(a > b for a, b in zip(ce, co))
            bp = "beyond"
        else:
            bp = D["thr_bp"][model]
    if bp.startswith("beyond"):
        line2 = "ahead at every size"
    elif "or fewer" in bp:
        line2 = "behind at every size"
    else:                                # v30 (co-author item 3): an interpolated size, not a team size that was run
        line2 = (f"crossover with response-threshold drones: {bp} drones" if CROSSOVER_BASELINE
                 else f"estimated crossover at {bp} drones")
    ax.set_title(f"{model}\n{line2}", fontsize=5.8, color=ns.INK, loc="left", pad=3, fontweight="normal",
                 linespacing=1.15)
    col = ns.INK
    if model == ARGON:                   # its comparator: the inexpensive models' best design (checked in main)
        # v30 fix: the comparator is check A's (RESULTS_NC.md, span-of-control breakpoints: the highest of bee, Mosaic
        # and threshold2, each averaged over the three cheap models), not Gemini 2.5 Flash-Lite's designs
        # check round 1: shorter note (the legend gives the comparator in full)
        # v35b: the triangle and diamond notes moved out of the plotted area into the key row above the facets
        pass
    # v22: one key number (the interval moved to the legend; notes/figure_review_v22/moved_text.md)
    ax.text(0.03, 0.03, m((GAP_TEXT or "gap at 128 drones: {:+.1f}").format(d128[0])), transform=ax.transAxes,     # v36: "gap" named
            fontsize=5.2, ha="left", va="bottom", color=col, zorder=9, linespacing=1.1,
            bbox=dict(boxstyle="round,pad=0.2,rounding_size=0.3", fc="white", ec="none", alpha=0.85))
    return d128


def panel_trace(L, x, y, w, D, T):
    """d (left): a real coordinator reply with 128 drones; orders checked against the same call's prompt"""
    cv = L.canvas(x, y, w, 60)
    o = T["orders"]
    pos, sites, dist = T["pos"], T["sites"], T["dist"]
    a, b, c_, d_ = TRACE_DRONES
    # guards: the excerpt shows what the annotation says
    assert o[a] == o[b] and pos[a][2] == sites[o[a]][2] and pos[b][2] != sites[o[b]][2], (o, pos, sites)
    assert "trapped and needing two drones" in sites[o[a]][3]
    assert o[c_] == o[d_] and sites[o[c_]][3].startswith("1 waiting") and "trapped" not in sites[o[c_]][3]
    far = abs(int(pos[b][2][1]) - int(sites[o[b]][2][1])) + abs(ord(pos[b][2][0]) - ord(sites[o[b]][2][0]))
    words = {1: "one", 2: "two", 3: "three"}
    lead = T["lead"]
    k = lead.find("sites with trapped victims")
    lead = "…" + lead[k:]
    assert lead[1:] in T["lead"]
    RED, ORA, GRN = "#FBD9CF", "#FBE7C4", "#DDEFE2"
    wrapped = ["", ""]
    lines = [
             [(f"DRONE {a}: ", None, False), (f"{o[a]}", "bg:" + GRN, True)],
             [(f"DRONE {b}: ", None, False), (f"{o[b]}", "bg:" + RED, True)],
             "…",
             [(f"DRONE {c_}: ", None, False), (f"{o[c_]}", "bg:" + ORA, True)],
             [(f"DRONE {d_}: ", None, False), (f"{o[d_]}", "bg:" + ORA, True)]]
    head = ("Coordinator reply, 128 drones, tick %d\n" % TRACE_TICK) + "Gemini 2.5 Flash-Lite, simple world, seed 0"
    # v22: one line; the prompt's size (characters, idle drones, options) moved to the legend
    foot = f"Option {o[a]}: 1 trapped victim needing two drones; {o[c_]}: 1 waiting"
    assert T["prompt_chars"] and T["n_idle"] and T["n_opts"]
    # check round 1: no grey header strip and a hairline over our note, as the excerpt cards of Figs 3 to 6
    hh = P.trace(cv, 0.3, 0.5, w - 0.6, head, lines, size=5.3, head_size=5.5, foot=foot, foot_size=5.0, lsp=1.36,
                 head_fill="white")
    fh_ = 5.0 / cv.mm2pt * 1.25 + 1.2 * 0.6
    P.line(cv, [(0.3 + 1.2, 0.5 + hh - fh_ - 0.25), (w - 0.3 - 1.2, 0.5 + hh - fh_ - 0.25)], P.RULE, 0.4, z=10.2)
    # annotations to the right of the reply lines (sans), aligned with the mono lines
    em = 5.3 / cv.mm2pt
    lh = em * 1.36
    hh0 = 5.5 / cv.mm2pt * 1.25 * 2 + 1.2
    def ly(i):
        return 0.5 + hh0 + 1.2 + lh * (i - 3 + 0.5)
    ax0 = 0.3 + 1.2 + em * P.CHAR_W * 15.5
    notes = [(3, f"drone in {pos[a][2]}, site in {sites[o[a]][2]}: {dist[a]:.0f} cells", "#2E7D4F"),
             (4, f"drone in {pos[b][2]}, {words[far]} districts away: {dist[b]:.0f} cells", "#B23A1E"),
             (6, f"{dist[c_]:.0f} cells away", "#9A6200"),
             (7, f"{dist[d_]:.0f} cells away: two drones, one victim", "#9A6200")]
    for i, s, col in notes:
        P.text(cv, ax0, ly(i), s, 5.1, col, va="center", z=12)
    return hh, far


def panel_split(ax, D):
    """d (right): where site assignments sent drones with 128 drones"""
    S = D["split"]
    rows = [("coordinator, inexpensive", "Coordinator,\nsmaller model", ns.MODEL_RAMP["Gemini 2.5 Flash-Lite"]),
            ("coordinator, Gemini 4 Argon", "Coordinator,\nGemini 4 Argon", ns.MODEL_RAMP[ARGON]),
            ("Mosaic", "Mosaic, whole-\nnetwork relay", ns.COL["Mosaic"]),
            ("fixed threshold", "Response\nthreshold", ns.COL["threshold"])]
    shades = ("#3F4E66", "#9AA6B8", "#E1E5EC")
    for i, (key, lab, col) in enumerate(rows):
        v = S[key]
        left = 0
        for k, (f, sh) in enumerate(zip(v, shades)):
            ax.barh(i, 100 * f, left=left, height=0.62, color=sh, lw=0, zorder=2)
            left += 100 * f
        ax.plot([-3.5, -3.5], [i - 0.31, i + 0.31], color=col, lw=2.4, solid_capstyle="butt", clip_on=False, zorder=3)
        ax.text(100 * v[0] - 1.5, i, f"{100 * v[0]:.0f}%" if 100 * v[0] < 99.5 else f"{100 * v[0]:.1f}%",
                fontsize=5.3, ha="right", va="center", color="white", fontweight="bold", zorder=4)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows], fontsize=5.4)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Site assignments, 128 drones (%)")
    ax.spines["left"].set_visible(False)
    for k, (lab, sh) in enumerate(zip(("own district", "neighbouring district", "two or more away"), shades)):
        yk = -0.62 - 0.34 * (2 - k) - 0.1
        ax.add_patch(plt.Rectangle((0, yk - 0.12), 5.0, 0.24, fc=sh, ec="none", clip_on=False,
                                   transform=ax.transData))
        ax.text(7.0, yk, lab, fontsize=5.1, va="center", ha="left", color=ns.INK)
    return S


def panel_heat(L, x, y, size, gap, D):
    """d (right): district-to-district site assignments with 128 drones (v4 Fig. 2c), four designs"""
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.patches import Rectangle
    mats, quad = SC.district_matrices()
    cmap = LinearSegmentedColormap.from_list("ink", ["#eef1f6", "#b4c0d4", "#6c7f9f", "#33466b", "#0f1b33"])
    cmap.set_bad("white")
    norm = LogNorm(vmin=0.0003, vmax=0.08)
    titles = [("coordinator, inexpensive", "Coordinator,\nsmaller model", ns.MODEL_RAMP["Gemini 2.5 Flash-Lite"]),
              ("coordinator, Argon", "Coordinator,\nGemini 4 Argon", ns.MODEL_RAMP[ARGON]),
              ("Mosaic", "Mosaic, whole-\nnetwork relay", ns.COL["Mosaic"]),
              ("fixed threshold", "Response\nthreshold", ns.COL["threshold"])]
    im = None
    for k, (key, lab, col) in enumerate(titles):
        ax = L.ax(x + k * (size + gap), y, size, size)
        M, n = mats[key]
        im = ax.imshow(np.ma.masked_equal(M, 0), cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")
        for b in (3.5, 7.5, 11.5):
            ax.axhline(b, color="#dcdcdc", lw=0.3, zorder=3)
            ax.axvline(b, color="#dcdcdc", lw=0.3, zorder=3)
        for q in range(4):
            ax.add_patch(Rectangle((4 * q - 0.5, 4 * q - 0.5), 4, 4, fill=False, ec=ns.INK3, lw=0.4, zorder=4))
        ax.set_xlim(-0.5, 15.5)
        ax.set_ylim(15.5, -0.5)
        ax.set_xticks([1.5, 5.5, 9.5, 13.5])
        ax.set_yticks([1.5, 5.5, 9.5, 13.5])
        ax.set_xticklabels(quad, fontsize=5.0)
        ax.set_yticklabels(quad if k == 0 else [], fontsize=5.0)
        ax.tick_params(length=0, pad=1.2)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(ns.INK3)                 # check round 1: every heatmap framed alike; the keyline gives
            sp.set_linewidth(0.45)                # the design's colour (Mosaic's was a heavier magenta frame)
        ax.plot([0.0, 0.0], [1.02, 1.30], transform=ax.transAxes, color=col, lw=2.0, solid_capstyle="butt",
                clip_on=False)
        ax.text(0.06, 1.03, lab, transform=ax.transAxes, fontsize=5.3, va="bottom", ha="left", color=ns.INK,
                linespacing=1.05)
        w = 100 * D["within"][key]
        sw = 100 * D["split"]["fixed threshold" if key == "fixed threshold" else (
            "coordinator, Gemini 4 Argon" if key == "coordinator, Argon" else
            "coordinator, inexpensive" if key == "coordinator, inexpensive" else "Mosaic")][0]
        assert abs(w - sw) < 0.06, (key, w, sw)          # the two tables of the section agree
        ax.text(0.5, -0.17, f"own district {w:.1f}%" if 99 < w < 99.95 else f"own district {w:.0f}%",
                transform=ax.transAxes, fontsize=5.3, va="top", ha="center", color=ns.INK, fontweight="bold")
        if k == 0:
            ax.set_ylabel("District of the drone", fontsize=5.4, labelpad=1.0)
    L.text(x + 2 * size + 1.5 * gap, y + size + 5.6, "columns: district of the site (128 drones, 16 districts "
           "in four quadrants);\noutlined blocks, the drone's own quadrant; bar beside a title, the design's colour", size=5.2, ha="center", color=ns.INK2, linespacing=1.15)
    cb = ns.colorbar(L.fig, im, L.rect(x + 4 * size + 3 * gap + 1.3, y + 1.0, 1.4, size - 2.0),
                     label="Share of site\nassignments\n(white, none)", ticks=[0.001, 0.003, 0.01, 0.03],
                     ticklabels=["0.1%", "0.3%", "1%", "3%"], size=5.0)
    return cb


def panel_price(ax, D):
    """f: victims rescued against list price per episode with 128 drones (v4 Fig. 2e)"""
    cost = D["cost"]
    pts = [("Coordinator, smaller model", "raw-report coordinator", MEAN, cost["coordinator"][-1],
            ns.MODEL_RAMP["Gemini 2.5 Flash-Lite"], "o", True, (0.075, 31, "left")),
           ("Coordinator,\nGemini 4 Argon", "raw-report coordinator", ARGON, cost["argon"][-1],
            ns.MODEL_RAMP[ARGON], "*", True, (1.12, 99, "left")),      # check round 2: 4 points higher
           ("Response threshold", "threshold drones", MEAN, cost["threshold2"][-1], ns.COL["threshold"], "^", True,
            (0.16, 79, "right")),   # check round 2: just left of its marker, with a short keyline
           ("Mosaic,\nwhole network", "Mosaic, whole-network relay", MEAN, cost["roost"][-1], ns.COL["Mosaic"], "D",
            False, (1.1, 67, "left")),     # check round 2: 6 points lower, clear of Argon's label
           ("Mosaic, neighbour-only", "Mosaic, neighbour-only relay", MEAN, cost["contact"][-1],
            ns.COL["Mosaic, neighbour-only"], "D", True, (0.27, 49, "left"))]   # check round 1: the two Mosaic
    # labels 24 points apart (were 18: the two-line label hung down to the one-line label)
    for lab, arm, model, c, col, mk, filled, (tx, ty, ha) in pts:
        s_ = D["score"][("simple", arm, model)][-1]
        x_ = D["score"][("complex", arm, model)][-1]
        mm = 100 * (s_ + x_) / 2
        ax.plot([c, c], [100 * x_, 100 * s_], color=col, lw=0.8, zorder=2, solid_capstyle="butt")
        for v in (s_, x_):
            ax.plot([c], [100 * v], lw=0, marker="_", ms=3.0, mew=0.8, color=col, zorder=3)
        ax.plot([c], [mm], lw=0, marker=mk, ms=5.6 if mk == "*" else 3.8, color=col, mfc=col if filled else "white",
                mec=col, mew=0.9, zorder=4)
        t = ns.label(ax, (c, mm), lab, xytext=(tx, ty), size=5.4, ha=ha,
                     weight="bold" if lab.startswith("Mosaic") else "normal")
        t._arrow_relpos = (0.0, 0.5) if ha == "left" else (1.0, 0.5)   # v21: leader from the label's near end
    ax.set_xscale("log")
    ax.set_xlim(0.025, 3.0)
    ax.set_xticks([0.03, 0.1, 0.3, 1])
    ax.set_xticklabels(["0.03", "0.1", "0.3", "1"])
    ax.minorticks_off()
    ax.set_ylim(20, 102)
    ax.set_yticks([20, 40, 60, 80, 100])
    # v30: the note on markers and line ends lives in the legend ("markers, means of both worlds; vertical lines join
    # the two worlds' means")
    ax.set_xlabel("List price per episode, 128 drones (US$)")
    ax.set_ylabel("Victims rescued (%)")
    return cost["argon"][-1] / cost["threshold2"][-1]


def panel_local(ax, D):
    """e: local designs as the team grows (mean of both worlds, the three inexpensive models)
    v21 legibility: threshold drones dotted and drawn on top (its line and markers lay under neighbour-only Mosaic);
    each end label starts with a sample of its line and marker; the box sits in the empty band under the data, with no
    leader across the lines"""
    lines = [("threshold drones", "Response threshold", ns.COL["threshold"], "^", (0, (1.2, 1.1)), True, 1.0, 6),
             ("Mosaic, whole-network relay", "Mosaic, whole-network relay", ns.COL["Mosaic"], "D", (0, (3, 1.6)),
              False, 1.1, 3),
             ("Mosaic, neighbour-only relay", "Mosaic, neighbour-only relay", ns.COL["Mosaic, neighbour-only"], "D", "-",
              True, 1.7, 3)]
    ends = []
    for arm, lab, c, mk, ls, filled, lw, z in lines:
        s_, x_ = D["score"][("simple", arm, MEAN)], D["score"][("complex", arm, MEAN)]
        v = [100 * (a + b) / 2 for a, b in zip(s_, x_)]
        ax.plot(SIZES, v, color=c, lw=lw, ls=ls, zorder=z)
        ms = 3.4 if lw > 1.5 else 3.0
        ax.plot(SIZES, v, lw=0, marker=mk, ms=ms, color=c, mfc=c if filled else "white",
                mec="white" if z > 3 else c, mew=0.4 if z > 3 else 0.7, zorder=z + 1)
        t = D["tokens"][(arm, MEAN)]
        ends.append((v[-1], lab, f"{t[0]:,.0f} to {t[-1]:,.0f} tokens per call", c, lw > 1.5,
                     dict(color=c, lw=lw, ls=ls, marker=mk, ms=ms, mfc=c if filled else "white",
                          mec="white" if z > 3 else c, mew=0.4 if z > 3 else 0.7)))
    ns.log2_axis(ax, SIZES, lim=(6.6, 150))
    ax.set_ylim(52, 92)
    ax.set_yticks([60, 70, 80, 90])
    ys = ns.spread([y for y, *_ in ends], 14.0, lo=56, hi=97)   # v35b: 12 to 14 apart
    for (y, lab, tok, c, hl, sty), yl in zip(ends, ys):
        ax.annotate("", (136, y), (166, yl), annotation_clip=False, zorder=6,
                    arrowprops=dict(arrowstyle="-", color=ns.INK3, lw=0.4, shrinkA=0.5, shrinkB=1.5))
        ax.plot([170, 205], [yl, yl], clip_on=False, zorder=6, **{k: v for k, v in sty.items() if k[0] != "m"})
        ax.plot([186], [yl], clip_on=False, zorder=7, lw=0, **{k: v for k, v in sty.items() if k[0] == "m" or
                                                                k == "color"})
        t = ax.annotate(f"{lab}\n{tok}", (212, yl), fontsize=5.3, ha="left", va="center", color=ns.INK, zorder=6,
                        annotation_clip=False, fontweight="bold" if hl else "normal")
        t.set_linespacing(1.1)
    d2 = D["D2"]
    wn = 100 * (D["score"][("simple", "Mosaic, whole-network relay", MEAN)][-1]
                + D["score"][("complex", "Mosaic, whole-network relay", MEAN)][-1]) / 2
    no = 100 * (D["score"][("simple", "Mosaic, neighbour-only relay", MEAN)][-1]
                + D["score"][("complex", "Mosaic, neighbour-only relay", MEAN)][-1]) / 2
    assert no > wn and d2[1] > 0
    ax.annotate("", (128, no - 0.5), (128, wn + 0.5),
                arrowprops=dict(arrowstyle="-|>", color=ns.COL["Mosaic, neighbour-only"], lw=0.9, mutation_scale=6,
                                shrinkA=0, shrinkB=0), zorder=6)
    # v28: a direct label at the arrow instead of a box at the far left
    ax.text(121, 63.0, m(f"{100 * d2[0]:+.1f} points\nat 128 drones"), fontsize=5.4, ha="right", va="center",
            color=ns.INK, linespacing=1.1, zorder=7)
    ax.annotate("", (127, (no + wn) / 2), (122, 64.5), annotation_clip=False, zorder=6,
                arrowprops=dict(arrowstyle="-", color=ns.INK3, lw=0.4, shrinkA=0.5, shrinkB=1.0))
    ax.set_xlabel("Team size (drones)")
    ax.set_ylabel("Victims rescued (%)")
    return d2


# ----------------------------------------------------------------------------- figure
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ns.ROOT / "experiments/RESULTS_NC.md"))
    ap.add_argument("--out", default="nat_fig2_span")
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    D = parse(Path(a.results).read_text())
    T = trace_excerpt()
    ns.apply()
    W, H = 183.0, 170.0
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))
    L = P.Layout(fig, W, H)
    led = D["led_by_model"]
    assert all(led.values()), led                       # b: "it led with each"
    assert "of the three cheap models" in D["argon_comp"], D["argon_comp"]     # c: Argon's comparator
    # row 1: a (setup) and b (NatureEnv)
    L.head(1.0, 1.0, "a", "**Setup.** Drone teams grow by adding districts of eight drones")
    panel_setup(L, 1.0, 6.0, 103.0, 41.0, D)
    L.head(110.0, 1.0, "b", "**Small teams.** In NatureEnv the coordinator led")
    nb = L.ax(132.0, 11.5, 47.0, 28.5)     # check round 1: top and bottom nearer a's box (was 12.5, 28.0)
    panel_nat(nb, D)
    # v36: what the bars, circles and lines of b are, outside the bars
    L.text(116.0, 6.4, "bar, mean of eight models; circle, one model; line, 95% confidence interval", size=5.4,
           color=ns.INK2)
    # row 2: c, small multiples
    L.head(1.0, 50.0, "c", "**Span of control.** As teams grew, three of four coordinators fell behind the best decentralized design")
    x0, w, gap = 16.0, 37.5, 4.6
    for k, mo in enumerate(ns.MODEL_ORDER):
        ax = L.ax(x0 + k * (w + gap), 63.5, w, 18.5)
        gap_panel(ax, D, mo, k == 0)
        if k == 0:
            ax.set_ylabel("Victims rescued (%)")
    # check round 1: one x-axis title under the four plots instead of four
    L.text(x0 + 2 * w + 1.5 * gap, 63.5 + 18.5 + 4.6, "Team size (drones)", size=6.5, ha="center")
    hs = [plt.Line2D([], [], color=ns.MODEL_RAMP["Gemini 2.5 Flash-Lite"], marker="o", ms=3, lw=1.2),
          plt.Line2D([], [], color=ns.MODEL_RAMP["Gemini 2.5 Flash-Lite"], marker="o", ms=1.8, mfc="white", lw=0,
                     mew=0.5),
          plt.Line2D([], [], color=ns.COL["best decentralized design"], marker="^", ms=3, lw=1.1),
          plt.Line2D([], [], color=ns.COL["Mosaic, neighbour-only"], marker="D", ms=2.6, mfc="white", lw=0.9,
                     ls=(0, (2.5, 1.3)), mew=0.8),
          (plt.Rectangle((0, 0), 1, 1, fc=ns.TINT["centre"], ec="none"),
           plt.Rectangle((0, 0), 1, 1, fc=ns.TINT["local"], ec="none"))]
    # v35b: the Argon facet's in-plot notes (triangles, diamonds) moved into this key row; the two tints share one entry
    from matplotlib.legend_handler import HandlerTuple
    fig.legend(hs, ["Coordinator (marker: model)", "its episodes",
                    "Best decentralized design (Argon: smaller models')", "Argon's neighbour-only Mosaic",
                    "Coordinator / local rules ahead"],
               loc="upper left", bbox_to_anchor=(L.rect(14.0, 54.0, 1, 1)[0], 1 - 54.0 / H), ncol=5, fontsize=5.4,
               handlelength=1.8, columnspacing=1.1, frameon=False,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)})
    # row 3: d (mechanism: trace and district matrices)
    L.head(1.0, 92.5, "d", "**Mechanism.** The coordinator sent drones across districts, and response-threshold drones stayed home")   # v20: whole-network Mosaic kept only 57% home
    _, far = panel_trace(L, 1.0, 98.5, 62.0, D, T)
    S = D["split"]
    assert S["coordinator, inexpensive"][0] < S["coordinator, Gemini 4 Argon"][0] < S["fixed threshold"][0]
    panel_heat(L, 73.5, 104.5, 20.0, 4.6, D)   # check round 1: 2.5 mm left, the colour bar's label clear of the edge
    # row 4: e (local designs), f (price)
    L.head(1.0, 136.0, "e", "**Local records.** Neighbour-only relay kept Mosaic's prompt short")
    e = L.ax(14.0, 145.5, 38.0, 17.0)      # check round 1: 32 to 38 mm wide, less empty space between e and f
    panel_local(e, D)
    # v36: which models ran e and f, and what f's markers and vertical lines are, said once above each panel
    L.text(5.0, 140.4, "mean of the three smaller models, both worlds", size=5.4, color=ns.INK2)
    L.text(114.0, 140.4, "markers, two-world means; lines join the two worlds; smaller model, as in e",
           size=5.4, color=ns.INK2)
    fx = L.ax(122.0, 145.5, 55.0, 17.0)
    ratio = panel_price(fx, D)
    L.head(110.0, 136.0, "f", "**Cost.** Victims rescued against list price per episode, 128 drones")   # v30: letter under b's
    nt.harmonize(fig)
    ns.lint(fig)
    ns.save(fig, a.out, outdir=a.outdir or None, tight=False)


if __name__ == "__main__":
    main()
