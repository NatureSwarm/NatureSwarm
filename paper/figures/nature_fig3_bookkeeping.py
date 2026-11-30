"""Fig. 3 of the Nature draft (v7 redesign): padding a prompt cost little, whereas a planner that kept the books
removed the coordinators' decline.

Every plotted value is parsed from experiments/RESULTS_NC.md or read from stored episodes; no number is typed by hand.
  a  setup: the padding test (an 8-drone coordinator whose prompt is padded to the length of 32, 64 and 128 drones)
     and better books (a state table, one coordinator per district, a greedy planner whose proposal the coordinator
     keeps or changes); Fig. 1's icons
  b  fraction rescued against prompt tokens per call: the real coordinator with 8 to 128 drones and the 8-drone
     coordinator with its prompt padded (foreign reports; unrelated text), means of the three inexpensive models
                                                       "## Reading without more to do" (padded arms, output tokens)
                                                       "## Competent centres ..." (real coordinator, all sizes)
  c  victims rescued by team size: raw-report, state-table and per-district coordinators, the coordinator with a
     planner tool, the greedy planner and the best decentralized design; E1 and E3   "## A coordinator with a planner
                                                                                        tool ..."
  d  mechanism: a real excerpt of the planner's proposal and the coordinator's reply (Gemini 2.5 Flash-Lite, simple
     world, 128 drones, seed 0, tick 2; experiments/nc/planner_tool/.../centre-tool/s0.logs.jsonl.gz); the facts in
     the notes are checked against the same prompt's table
  e  the model's changes to the proposals by team size (three models pooled): share changed, and changes that helped
     and hurt per 100 orders                            "### Changes to the planner's proposals"
  f  Gemini 4 Argon as the coordinator and as threshold drones, with inexpensive threshold drones and neighbour-only
     Mosaic on the same cells                           "## Competent centres ...", same-model (SC4)
Parsers: scripts/nature_fig_centres.py and scripts/nature_fig_regime_map.py. Style: scripts/nature_style.py and
scripts/nature_picto.py.

  python3 scripts/nature_fig3_bookkeeping.py [--results path] [--out name] [--outdir dir]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nature_style as ns  # noqa: E402
import nature_picto as P  # noqa: E402
import nature_typeset as nt  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import nature_fig_centres as FC  # noqa: E402
import nature_fig_regime_map as RM  # noqa: E402

SIZES = [8, 16, 32, 64, 128]
PAD = "## Reading without more to do: padding the coordinator's prompt (pre-registered)"
CC = "## Competent centres and a same-model comparison"
MINUS = "−"
PADC = "#4d4d4d"                      # the padded 8-drone coordinator (dark grey), as in the earlier regime map


def parse(res):
    D = FC.parse(res)
    R = RM.parse(res)
    P = RM.section(res, PAD)
    frac = sub_row(P, "### Fraction rescued and order quality by model", "Fraction rescued", "all three", "both")
    mech = RM.sub(P, "Order-quality components and mechanism")
    tok = out = None
    for r in RM.rows(mech):
        if r[0] == "all three" and r[1] == "prompt tokens per call":
            tok = [RM.num(x) for x in r[2:12]]
        if r[0] == "all three" and r[1] == "output tokens per call":
            out = [RM.num(x) for x in r[2:12]]
    # columns: unpadded (8), foreign 32/64/128, neutral 32/64/128, real team 32/64/128
    D["pad"] = {"foreign": ([tok[0]] + tok[1:4], [frac[0]] + frac[1:4]),
                "neutral": ([tok[0]] + tok[4:7], [frac[0]] + frac[4:7])}
    D["out"] = {"foreign": out[3], "neutral": out[6], "real": out[9]}
    # the real coordinator at every size: competent-centre tables (mean of the two worlds), its own tokens
    C = RM.section(res, CC)
    part = RM.sub(C, "### Fraction rescued by team size and arm")
    lv = {}
    for w, a, b in (("simple", "**Simple world**", "**Complex world**"), ("complex", "**Complex world**", "By model")):
        blk = part[part.index(a):part.index(b)]
        for r in RM.rows(blk):
            if r[0] == "raw-report coordinator" and r[1] == RM.MEAN:
                lv[w] = [RM.num(x) for x in r[2:7]]
    D["real"] = (R["tokens"][(RM.RAW, RM.MEAN)], [(s + c) / 2 for s, c in zip(lv["simple"], lv["complex"])])
    # the padding section reports the same real coordinator (32, 64, 128 drones): the two sources must agree
    for k, n in enumerate((32, 64, 128)):
        assert abs(D["real"][1][SIZES.index(n)] - frac[7 + k]) < 0.0015, (n, D["real"][1], frac)
        assert abs(D["real"][0][SIZES.index(n)] - tok[7 + k]) < 1.5, (n, D["real"][0], tok)
    assert abs(D["real"][1][0] - frac[0]) < 0.0015
    # v30 (P-cadence): the raw-report coordinator with each drone's district menu and a decision every tick, mean of
    # the two worlds' means over models and seeds; its stored raw-report rows must equal panel c's raw-report line
    K = RM.section(res, "## P-cadence")
    K = K[K.index("Fraction rescued, mean over models and seeds"):]
    cad, raw = {}, {}
    for r in RM.rows(K):
        if len(r) == 7 and r[0] in ("simple", "complex"):
            if r[1] == "district-menu, one-tick coordinator":
                cad[r[0]] = [RM.num(x) for x in r[2:7]]
            elif r[1] == "raw-report coordinator":
                raw[r[0]] = [RM.num(x) for x in r[2:7]]
    D["cadence"] = [(a + b) / 2 for a, b in zip(cad["simple"], cad["complex"])]
    rawb = [(a + b) / 2 for a, b in zip(raw["simple"], raw["complex"])]
    assert all(abs(x - y) < 0.0015 for x, y in zip(rawb, D["both"]["raw-report coordinator"])), rawb
    return D


def sub_row(P, head, marker, model, world):
    t = RM.sub(P, head)
    t = t[t.index(marker):]
    for r in RM.rows(t):
        if r[0] == model and r[1] == world:
            return [RM.num(x) for x in r[2:12]]
    raise KeyError((model, world))




# ----------------------------------------------------------------------------- trace (stored episode)
TRACE = "experiments/nc/planner_tool/span/rescue/gemini-2.5-flash-lite/simple-128/centre-tool/s0.logs.jsonl.gz"
TRACE_TICK = 2
TRACE_SITES = (6, 8)                 # B2 (+4,+2) and C2 (+4,+2): the two sites the reply confuses
TRACE_DRONES = (40, 47, 48, 85)


def trace_excerpt():
    import gzip
    import json
    import re
    L = [json.loads(ln) for ln in gzip.open(ns.ROOT / TRACE, "rt")]
    prompt = next(d["prompt"] for d in L if "prompt" in d and int(d["tick"]) == TRACE_TICK)
    reply = next(d["text"] for d in L if "out" in d and int(d["tick"]) == TRACE_TICK)
    table = {int(k): v for k, v in re.findall(r"^(\d+)\. ([A-D][1-4] \([+-]\d+,[+-]\d+\): .*)$", prompt, re.M)}
    prop_blk = prompt[prompt.index("The planner's proposal"):]
    prop = {int(a): (int(b), c) for a, b, c in re.findall(r"^(\d+): (\d+) \((site [^)]*\)|[^)]*)\)", prop_blk, re.M)}
    prop_lines = {int(m.group(1)): m.group(0) for m in re.finditer(r"^(\d+): \d+ \(.*\)$", prop_blk, re.M)}
    orders = {int(a): int(b) for a, b in re.findall(r"^DRONE (\d+): (\d+)$", reply, re.M)}
    k = reply.index("Site C2 (+4,+2) needs")
    sent = reply[k:reply.index("unsearched area.", k) + len("unsearched area.")]
    i96 = prompt.index(f" {orders[85]}. ")
    dline = prompt[prompt.rfind("\n", 0, i96) + 1:prompt.find("\n", i96)]
    opt96 = (dline.split(":")[0] + " " + re.match(r" \d+\. ([^;\n]*)", prompt[i96:]).group(1)).strip()
    changed = [d for d in prop if d in orders and orders[d] != prop[d][0]]
    return dict(table=table, prop=prop, prop_lines=prop_lines, orders=orders, sent=sent, changed=changed,
                n_prop=len(prop), opt=opt96)


# ----------------------------------------------------------------------------- panels
def panel_setup(L, x, y, w, h):
    """a: what the two tests change (Fig. 1 icons)"""
    L.bg(x, y, w, h, fill=P.BG_A)
    cv = L.canvas(x, y, w, h)
    # left: the padding test
    P.text(cv, 3.0, 3.4, "Is it the long prompt?", 5.8, bold=True)
    P.hub(cv, 9.0, 19.5, P.COORD, dx=2.3, dy=2.3, s=1.55)
    px, pw = 17.0, 31.0
    for k, (lab, col, fill) in enumerate((("foreign reports", P.MUTED, "#E3E3E3"),
                                          ("unrelated text", P.MUTED, "#F2F2F2"))):
        yy = 14.5 + k * 8.0
        P.rect(cv, px, yy, 4.2, 4.2, fill=P.tint(P.COORD, 0.55), edge=P.COORD, lw=0.4, z=3)
        P.rect(cv, px + 4.2, yy, pw - 4.2, 4.2, fill=fill, edge=P.FAINT, lw=0.4, z=3)
        for j in range(5):
            P.line(cv, [(px + 6.0 + j * 4.8, yy + 1.4), (px + 8.8 + j * 4.8, yy + 1.4)], P.FAINT, 0.4, z=4)
            P.line(cv, [(px + 6.0 + j * 4.8, yy + 2.8), (px + 7.8 + j * 4.8, yy + 2.8)], P.FAINT, 0.4, z=4)
        P.text(cv, px + 4.2 + (pw - 4.2) / 2, yy + 5.5, lab, 5.1, P.INK, ha="center", va="center")
    P.text(cv, px + 2.1, 12.2, "own", 5.0, P.TXT_COORD if hasattr(P, "TXT_COORD") else "#56409A", ha="center",
           va="bottom")
    P.text(cv, px + 4.2 + (pw - 4.2) / 2, 12.2, "padding", 5.0, P.MUTED, ha="center", va="bottom")
    # v30 ('lighten'): the two subtitles, the note under the padding test and the frame around the planner tool
    # moved to the legend or were dropped
    # right: better books
    X = 54.0
    P.line(cv, [(X - 2.5, 3.0), (X - 2.5, h - 3.0)], P.RULE, 0.5)
    P.text(cv, X, 3.4, "Or the bookkeeping?", 5.8, bold=True)
    ty = 22.0
    P.state_table(cv, X + 4.5, ty, 7.0, 5.0)
    P.text(cv, X + 4.5, ty + 3.4, "state table", 5.0, ha="center", va="top")
    # state-table coordinator (above) and per-district coordinators (below the table)
    P.arrow(cv, [(X + 8.4, ty - 1.6), (X + 14.6, 14.6)], P.MUTED, 0.5, head=2.2)
    P.agent(cv, X + 17.0, 13.6, 2.6, fill=P.tint(P.COORD, 0.75))
    P.text(cv, X + 19.6, 13.6, "state-table\ncoordinator", 5.0, va="center")
    P.arrow(cv, [(X + 8.4, ty + 1.8), (X + 14.0, 31.0)], P.MUTED, 0.5, head=2.2)
    for k, (dx, dy) in enumerate(((0, 0), (3.6, 0), (0, 3.6), (3.6, 3.6))):
        P.rect(cv, X + 14.6 + dx, 29.2 + dy, 3.6, 3.6, fill="white", edge=P.FAINT, lw=0.35, z=2)
        P.agent(cv, X + 16.4 + dx, 31.0 + dy, 1.7, fill=P.tint(P.COORD, 0.75), z=4)
    P.text(cv, X + 18.2, 37.6, "per-district coordinators", 5.0, ha="center", va="top")
    # planner tool: table -> gear -> proposed orders -> coordinator keeps or changes each -> drones
    gx, gy = X + 36.8, 24.0
    # the planner tool's components grouped on a white card (v30: no orange frame)
    P.box(cv, X + 32.0, 10.0, w - X - 33.5, 30.0, fill="white", edge=None, r=1.2, z=0.5)
    P.text(cv, X + 33.3, 12.6, "Coordinator with\na planner tool", 5.3, P.TOOL_TXT, bold=True, va="center",
           ls=1.05)
    P.arrow(cv, [(X + 8.4, ty), (gx - 2.9, gy)], P.MUTED, 0.5, head=2.2)
    P.gear(cv, gx, gy, 1.7)
    P.text(cv, gx, gy + 3.4, "greedy\nplanner", 5.0, ha="center", va="top")
    cx = gx + 11.0
    P.arrow(cv, [(gx + 2.8, gy), (cx - 2.2, gy)], P.TOOL, 0.7, head=2.6)
    P.text(cv, (gx + cx) / 2, gy - 1.0, "proposal", 5.0, P.TOOL_TXT, ha="center", va="bottom")
    P.agent(cv, cx, gy, 2.8, fill=P.tint(P.TOOL, 0.75), edge=P.DRONE)
    P.text(cv, cx, gy + 3.4, "keeps or\nchanges\neach order", 5.0, ha="center", va="top")
    for k, dy in enumerate((-4.2, 0.0, 4.2)):
        P.arrow(cv, [(cx + 2.1, gy + dy * 0.25), (cx + 4.6, gy + dy)], P.COORD, 0.45, head=2.0)
        P.drone(cv, cx + 6.2, gy + dy, 2.4)


def panel_pad(ax, D):
    """b: padding test (as before), values printed at the longest prompt"""
    c = ns.COL["coordinator"]
    xs, ys = D["real"][0], [100 * v for v in D["real"][1]]
    ax.plot(xs, ys, color=c, lw=1.4, zorder=4)
    ax.plot(xs, ys, lw=0, marker="o", ms=3.8, color=c, mec="white", mew=0.4, zorder=5)
    for n, x, y in zip(SIZES, xs, ys):
        if True:                          # v36 model check: 128 is labelled too (was the only point without)
            ax.annotate(f"{n}", (x, y), xytext=(-3.5, -3.5), textcoords="offset points", ha="right", va="top",
                        fontsize=5.3, color=ns.INK2)
    PADC = "#4d4d4d"
    for typ, filled, ls in (("foreign", True, "-"), ("neutral", False, (0, (2.2, 1.3)))):
        px, py = D["pad"][typ]
        ax.plot(px, [100 * v for v in py], color=PADC, lw=1.0, ls=ls, zorder=3)
        for x, y in zip(px[1:], py[1:]):
            ax.plot([x], [100 * y], lw=0, marker="v", ms=3.8, color=PADC, mfc=PADC if filled else "white", mec=PADC,
                    mew=0.8, zorder=4)
    # the gap at the length of 128 drones
    xe = D["real"][0][-1]
    yr, yp = ys[-1], 100 * D["pad"]["foreign"][1][-1]
    assert abs(D["pad"]["foreign"][1][-1] - D["pad"]["neutral"][1][-1]) < 0.0015
    # check round 2: the arrow and its value 0.2 octave further right, clear of the foreign-reports label
    XA, XT = 1.72, 1.83
    ax.annotate("", (xe * XA, yr), (xe * XA, yp),
                arrowprops=dict(arrowstyle="<|-|>", color=ns.INK2, lw=0.6, mutation_scale=5, shrinkA=0, shrinkB=0))
    for yy in (yr, yp):
        ax.plot([xe * 1.08, xe * XA], [yy, yy], color=ns.INK3, lw=0.4, ls=(0, (1.5, 1.2)), zorder=1)
    ax.text(xe * XT, (yr + yp) / 2, f"{yp - yr:.1f}\npoints", fontsize=5.4, va="center", ha="left", color=ns.INK)
    ax.text(xe * 1.0, yp + 2.6, f"{yp:.1f}%", fontsize=5.4, va="bottom", ha="center", color=ns.INK, fontweight="bold")
    ax.text(xe * 1.12, yr - 1.5, f"{yr:.1f}%", fontsize=5.4, va="top", ha="left", color=c, fontweight="bold")
    o = D["out"]
    t = dict(fontsize=5.4, linespacing=1.12, color=ns.INK)
    # v22: the tokens written per call moved to the legend (notes/figure_review_v22/moved_text.md)
    ax.text(1000, 95.5, "8 drones, padded with unrelated text", ha="left", va="top", **t)
    # v21: line broken after "padded" so that the 36.6-point arrow no longer runs through the label
    ax.text(4300, 72.0, "8 drones, padded\nwith foreign reports", ha="left", va="top", **t)
    ax.text(740, 46, "Real teams of\n8 to 128 drones", ha="left", va="top", **t)
    assert all(k in o for k in ("neutral", "foreign", "real"))
    ax.set_xscale("log", base=2)
    t = [1000, 2000, 4000, 8000, 16000]
    ax.set_xticks(t)
    ax.set_xticklabels([ns.kfmt(v) for v in t])
    ax.minorticks_off()
    ax.set_xlim(700, 40000)
    ax.set_ylim(28, 97)
    ax.set_yticks([30, 50, 70, 90])
    ax.set_xlabel("Prompt tokens per call of the coordinator")
    ax.set_ylabel("Victims rescued (%)")
    ax.spines["bottom"].set_bounds(700, 20000)
    return yp, yr


COMP_THRESHOLD = False   # v40 audit: set by nature_v38_figs.py for Fig. 4c


ARROW_X = 128          # v42: Fig. 4c sets 146 (beside the markers); older figures keep the arrow on x = 128


def panel_planner(ax, D):
    """c: centres with better books (as before), with the pre-registered E1 and E3 at 128 drones"""
    ends = []
    arms = FC.ARMS_A
    if COMP_THRESHOLD:    # v40 audit (review item 4): response-threshold drones, the main text's one comparator
        arms = [("threshold drones", "Response-threshold drones", c, mk, ls, filled)
                if key == "best decentralized design" else (key, lab, c, mk, ls, filled)
                for key, lab, c, mk, ls, filled in arms]
        assert abs(D["both"]["threshold drones"][-1] - D["both"]["best decentralized design"][-1]) < 0.0015
    for key, lab, c, mk, ls, filled in arms:
        v = [100 * x for x in D["both"][key]]
        tool = key == "tool-using coordinator"
        ax.plot(SIZES, v, color=c, lw=1.8 if tool else 1.0, ls=ls, zorder=4 if tool else 3)
        ax.plot(SIZES, v, lw=0, marker=mk, ms=4.2 if mk == "P" else 3.1, color=c, mfc=c if filled else "white",
                mec=c, mew=0.7, zorder=5 if tool else 4)
        # v36 model check: the composite comparator is named (per condition, the best of three designs)
        lab = {"Best decentralized design": "Best of bee, Mosaic, threshold drones"}.get(lab, lab)
        ends.append((v[-1], lab, tool))
    # v30 (P-cadence, registered): the raw-report coordinator given each drone's district menu and a decision every
    # tick, the drones' own menu and cadence
    cc = ns.MODEL_RAMP["Gemini 2.5 Flash-Lite"]
    v = [100 * x for x in D["cadence"]]
    ax.plot(SIZES, v, color=cc, lw=1.0, ls=(0, (4, 1.2, 1, 1.2)), zorder=3)
    ax.plot(SIZES, v, lw=0, marker="D", ms=2.7, color=cc, mfc="white", mec=cc, mew=0.7, zorder=4)
    ends.append((v[-1], "Coordinator, district menus, every tick", False))
    ns.log2_axis(ax, SIZES, lim=(6.6, 150))
    ax.set_ylim(28, 97)                   # check round 1: as in b (was 17 to 97; nothing lies below 41)
    ax.set_yticks([30, 50, 70, 90])
    ys = ns.spread([y for y, *_ in ends], 4.6, hi=95)
    for (y, lab, tool), yl in zip(ends, ys):
        bold = tool or lab.startswith("Raw-report")      # v35b: the two lines the text compares in bold
        ns.label(ax, (128 * 1.06, y), lab, xytext=(172, yl), size=5.6, weight="bold" if bold else "normal")
    tu = 100 * D["both"]["tool-using coordinator"][-1]
    st_ = 100 * D["both"]["state-table coordinator"][-1]
    e1, e3 = D["E1"], D["E3"]
    assert e1[1] > 0 and e3[1] > -0.03
    # v21: thinner and dashed, so the comparison arrow is not read as part of the tool-user's line
    # v42 (art review): the arrow stands just right of the 128-drone markers, so that it no longer runs through the
    # matched control's, per-district and response-threshold markers at 128
    XA = ARROW_X
    ax.plot([128 * 1.025, XA], [st_, st_], color=ns.COL["tool-using coordinator"], lw=0.4, zorder=2)
    ax.plot([128 * 1.025, XA], [tu, tu], color=ns.COL["tool-using coordinator"], lw=0.4, zorder=2)
    ax.annotate("", (XA, tu - 1.0), (XA, st_ + 0.4), arrowprops=dict(arrowstyle="-|>", color=ns.COL[
        "tool-using coordinator"], lw=0.6, ls=(0, (2.5, 1.5)), mutation_scale=6, shrinkA=0, shrinkB=0), zorder=2)
    # v28: a direct label beside the arrow instead of a box in the far corner
    ax.text(XA + 4.0 if XA != 128 else 136, (tu + st_) / 2 - 9.0, f"{100 * e1[0]:+.1f} points".replace("-", "−"), fontsize=5.4, ha="left",
            va="center", color=ns.INK, zorder=7, clip_on=False)
    ax.set_xlabel("Team size (drones)")
    ax.set_ylabel("Victims rescued (%)")


def panel_trace(L, x, y, w, D, T):
    """d: the planner's proposal and the coordinator's reply (real excerpt). v30 (co-author item 7): site B2 and
    option 6 are tinted blue, site C2 and option 8 amber, wherever they occur, because both sites read (+4,+2) (the
    same offset from two different bases) and the reply confuses them; the header strip moved to the legend."""
    cv = L.canvas(x, y, w, 62)
    tb, pr, od = T["table"], T["prop"], T["orders"]
    b2, c2 = (tb[k] for k in TRACE_SITES)
    # guards: the notes say what the prompt and the reply say
    assert b2.startswith("B2 (+4,+2)") and c2.startswith("C2 (+4,+2)") and "trapped" in c2 and "2 needed" in c2
    assert pr[40][0] == pr[47][0] == TRACE_SITES[0] and pr[48][0] == pr[85][0] == TRACE_SITES[1]
    assert od[48] == TRACE_SITES[1] and od[85] != TRACE_SITES[1] and T["changed"] == [85], T["changed"]
    assert "both drones 40 and 47 are assigned to it" in T["sent"]
    BLUE, AMBER, RED = "#D8E7F5", "#FBE3B8", "#FBD9CF"
    pl = T["prop_lines"]
    sent = T["sent"]
    k1 = sent.index("Site C2 (+4,+2)")
    k2 = sent.index("drones 40 and 47")
    segs = [("Site C2 (+4,+2)", AMBER, False), (sent[k1 + len("Site C2 (+4,+2)"):k2].strip(), None, False),
            ("drones 40 and 47", BLUE, False), (sent[k2 + len("drones 40 and 47"):].strip(), None, False)]
    assert " ".join(t for t, *_ in segs) == sent[k1:], segs
    size = 5.6
    maxc = int((w - 0.6 - 2 * 1.3) / (size / cv.mm2pt * P.CHAR_W))
    gap = "    "
    lines = [{"label": "Prompt: the base's table and the planner's proposal"},
             [(f"{TRACE_SITES[0]}. {b2}", "bg:" + BLUE, False)],
             [(f"{TRACE_SITES[1]}. {c2}", "bg:" + AMBER, False)],
             [(pl[40], "bg:" + BLUE, False), (gap, None, False), (pl[47], "bg:" + BLUE, False)],
             [(pl[48], "bg:" + AMBER, False), (gap, None, False), (pl[85], "bg:" + AMBER, False)],
             {"label": "Reply"}]
    lines += nt.flow([("[...]", None, False)] + segs, maxc)
    lines += [[("DRONE 48: ", None, False), (f"{od[48]}", "bg:" + AMBER, True), ("   kept", P.MUTED, False)],
              [("DRONE 85: ", None, False), (f"{od[85]}", "bg:" + RED, True),
               (f"   changed: search {T['opt'].rsplit(' ', 1)[0]}", P.MUTED, False)]]
    assert T["opt"].rsplit(" ", 1)[1].endswith("%")
    # check round 2 (lighter): one note line; the trapped victim left with one drone is in the legend
    # v36 model check: the pink tint is named
    foot = (f"B2 and C2: the same offset from two bases; pink, the one changed order "
            f"(1 of {T['n_prop']} proposals)")
    return nt.excerpt_card(cv, 0.3, 0.5, w - 0.6, lines, size=size, foot=foot)


def panel_edits(ax, D):
    """e: changes to the proposals by team size (three models pooled): help and hurt per 100 orders"""
    import numpy as np
    xs = np.arange(len(SIZES))
    ch = [D["changes"][("all three models", n)] for n in SIZES]
    help_ = [100 * c["help"] / c["orders"] for c in ch]
    hurt = [100 * c["hurt"] / c["orders"] for c in ch]
    for k, c in enumerate(ch):                     # net per 100 orders must match the table
        assert abs((help_[k] - hurt[k]) - c["net"]) < 0.02, (SIZES[k], help_[k] - hurt[k], c["net"])
    HELP, HURT = "#2E8B7A", "#B5652A"
    ax.bar(xs - 0.19, help_, width=0.36, color=P.tint(HELP, 0.35), edgecolor=HELP, lw=0.6, zorder=3)
    ax.bar(xs + 0.19, hurt, width=0.36, color=P.tint(HURT, 0.35), edgecolor=HURT, lw=0.6, zorder=3)
    top = max(hurt)
    for k, c in enumerate(ch):
        ax.text(xs[k], max(help_[k], hurt[k]) + 0.12, f"{100 * c['changed']:.0f}%" + (" of orders\nchanged" if k == 0 else ""),
                fontsize=5.2, ha="center", va="bottom", color=ns.INK)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(n) for n in SIZES])
    ax.set_xlim(-0.6, len(SIZES) - 0.4)
    ax.set_ylim(0, top * 1.45)
    ax.set_xlabel("Team size (drones)")
    ax.set_ylabel("Changed orders per\n100 orders", linespacing=1.1)
    hs = [plt.Rectangle((0, 0), 1, 1, fc=P.tint(HELP, 0.35), ec=HELP, lw=0.6),
          plt.Rectangle((0, 0), 1, 1, fc=P.tint(HURT, 0.35), ec=HURT, lw=0.6)]
    ax.legend(hs, ["helped (proposal bad, order good)", "hurt (proposal good, order bad)"], loc="lower left",
              bbox_to_anchor=(0.0, 1.0), fontsize=5.6, handlelength=1.1, handleheight=0.9, frameon=False, ncol=1,
              labelspacing=0.3, borderaxespad=0.2)
    return all(h > p for h, p in zip(hurt, help_))


def panel_argon(ax, D):
    """f: the same frontier model as the centre and as drones, with inexpensive local designs on the same cells.
    v30 ('lighten'): one key above the bars instead of four labels repeated under each group, and the group sizes as
    the tick labels; the note on bars and circles moved to the legend"""
    arms = [("Argon coordinator (check A)", "Argon,\ncentre", ns.MODEL_RAMP["Gemini 4 Argon"], None),
            ("Argon threshold drones", "Argon,\nresponse\nthreshold", ns.COL["threshold"], "white"),
            ("cheap threshold drones", "Smaller,\nresponse\nthreshold", ns.COL["threshold"], None),
            ("cheap neighbour-only Mosaic", "Smaller,\nMosaic*", ns.COL["Mosaic, neighbour-only"], None)]
    xs = []
    for g, n in enumerate((32, 128)):
        # check round 2: the title says Argon's coordinator scored highest of the four bars at both sizes
        means = [D["argon"][(n, "simple", key)] + D["argon"][(n, "complex", key)] for key, *_ in arms]
        assert means[0] == max(means) and means.count(means[0]) == 1, (n, means)
        for k, (key, lab, col, fill) in enumerate(arms):
            xx = g * 5.0 + k
            xs.append((xx, lab))
            s_, c_ = D["argon"][(n, "simple", key)], D["argon"][(n, "complex", key)]
            m = 100 * (s_ + c_) / 2
            if key.endswith("Mosaic"):
                ax.axvspan(xx - 0.5, xx + 0.5, ymin=0, ymax=1, color=P.MOSAIC_BAND, lw=0, zorder=0)
            # v36 model check: the two worlds take different markers (circle, simple; square, complex)
            P.bar_points(ax, xx, [], col, width=0.7, mean=m, fill=P.tint(col, 0.5) if fill is None else "white")
            for v_, mk_ in ((s_, "o"), (c_, "s")):
                ax.plot([xx], [100 * v_], lw=0, marker=mk_, ms=2.2, mfc="white", mec=col, mew=0.55, zorder=5,
                        alpha=0.9)
            ax.text(xx, 4.0, f"{m:.0f}", fontsize=5.2, ha="center", va="bottom", color=ns.INK, zorder=9,
                    fontweight="bold")
    c128 = D["SC4-coord-128"]
    ax.set_xticks([1.5, 6.5])
    ax.set_xticklabels(["32 drones", "128 drones"])
    ax.tick_params(axis="x", length=0, pad=2.5)
    hs, labs = [], []
    for key, lab, col, fill in arms:
        hs.append(plt.Rectangle((0, 0), 1, 1, fc=P.tint(col, 0.5) if fill is None else "white", ec=col, lw=0.6))
        labs.append(lab.replace("\n", " ").replace("Smaller,", "Smaller models,").replace("centre", "raw-report coordinator")
                    .replace("Mosaic*", "neighbour-only Mosaic"))
    ax.legend(hs, labs, loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=2, fontsize=5.6, handlelength=1.1,
              handleheight=0.9, columnspacing=1.4, labelspacing=0.35, frameon=False, borderaxespad=0)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(-0.7, 8.7)
    ax.set_ylabel("Victims rescued (%)")
    return c128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ns.ROOT / "experiments/RESULTS_NC.md"))
    ap.add_argument("--out", default="nat_fig3_bookkeeping")
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    D = parse(Path(a.results).read_text())
    T = trace_excerpt()
    ns.apply()
    W, H = 183.0, 162.0              # check round 1: 2 mm more at the bottom (e's axis title sat at the edge)
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))
    L = P.Layout(fig, W, H)
    L.head(1.0, 1.0, "a", "**Setup.** Two ways to separate reading from bookkeeping")
    panel_setup(L, 1.0, 6.5, 113.0, 44.0)
    yp, yr = None, None
    L.head(118.0, 1.0, "b", "**Padding.** A long prompt alone cost little")
    b = L.ax(128.0, 14.5, 44.0, 33.0)
    yp, yr = panel_pad(b, D)
    # v36: which models ran b, c and e, said where they are drawn (the legend said it once for b, c, e)
    # v36 model check: the three smaller models are named once, here
    L.text(122.0, 5.4, "mean of the three smaller models (Gemini 2.5 and 3.1 Flash-Lite,\ngpt-oss 20B), both "
           "worlds; small numbers, team size of each\nreal team; triangles, 8 drones with padded prompts", size=5.4,
           color=ns.INK2, linespacing=1.12)
    # v20: the registered result is no detectable decline (v16: "removed the decline")
    L.head(1.0, 56.0, "c", "**Planner tool.** With a planner tool, rescues stayed level as teams grew")
    c = L.ax(12.0, 63.5, 38.0, 41.0)
    panel_planner(c, D)
    L.text(5.0, 60.6, "mean of the three smaller models, both worlds; dashed arrow, the planner tool's gain",
           size=5.4, color=ns.INK2)      # v36
    L.head(92.0, 56.0, "d", "**Mechanism.** The model's own edits were few and more often wrong")
    panel_trace(L, 92.0, 62.5, 90.0, D, T)
    L.head(1.0, 116.0, "e", "**Edits.** Across team sizes, edits hurt more often than they helped")
    e = L.ax(14.0, 131.0, 62.0, 22.5)    # check round 1: top and baseline aligned with f's (were 2.5 and 3 mm off)
    assert panel_edits(e, D)
    L.text(5.0, 120.6, "three smaller models pooled; percentages, share of orders changed", size=5.4,
           color=ns.INK2)                # v36
    c128 = D["SC4-coord-128"]
    # v20: the panel compares Argon's threshold drones only (v16: "than as drones")
    # check round 2 (lighter): a shorter title with the panel's message; the key names the four bars
    L.head(92.0, 116.0, "f", "**Capability.** Argon's coordinator scored highest at both team sizes")
    assert c128[2] < 0                    # v22: the 128-drone difference and its interval moved to the legend
    f = L.ax(104.0, 131.0, 76.0, 22.5)
    panel_argon(f, D)
    L.text(96.0, 119.6, "bars, two-world means (number at the base); circle, simple world; square, complex world;\nshaded, Mosaic",
           size=5.4, color=ns.INK2)      # v36
    nt.harmonize(fig)
    ns.lint(fig)
    ns.save(fig, a.out, outdir=a.outdir or None, tight=False)


if __name__ == "__main__":
    main()
