"""Fig. 5 of the Nature draft (v7 redesign): a single centre is slow and fragile.

Values are parsed from experiments/RESULTS_NC.md through scripts/nature_figs_centre_mosaic.py summaries(), which
reads the targeted-missions, RescueEnv-robustness, realistic-constraint and information-load sections and cross-checks
them against each other; the study E rows, the pooled E3 rows (waiting share, late orders, idealized and realistic
scores) and check B of the reviewer checks are parsed here. The trace in d is read from a stored episode. No model is
called. Style: scripts/nature_style.py and scripts/nature_picto.py.

  a  setup: the five disruptions, drawn with Fig. 1's icons
  b  design by disruption: change in score (lying scouts in nest-site selection; points) or in victims rescued (base
     silent, short radios, false reports; percentage points), and realistic minus idealized score under slow, lossy
     links; the coordinator's row outlined, Mosaic's row flagged, the Gemini 4 Argon coordinator added as a row from
     the frontier check (study E: E1, E2, E3 cells); the coordinator's rank among the 15 drone designs below
  c  realistic constraints: share of agent-ticks spent waiting against the change in score, one point per design
     (27 cells), with the frontier check's drone worlds (12 cells) marked separately
  d  mechanism: a real excerpt of the coordinator under lying scouts (Gemini 2.5 Flash-Lite, nest-k7-liars, seed 0;
     experiments/nc/targeted/.../hierarchy/s0.logs.jsonl and s0.json)
  e  slow, lossy links on the frontier check's four drone worlds (study E3, 'all' rows): idealized and realistic
     victims rescued per design, with the share of agent-ticks waiting                "### Study E3"
  f  Mosaic against the coordinator where a hub is fragile: the five pre-registered outcomes H3 to H7 (Mosaic minus
     coordinator, 95% cluster intervals, verdicts)   "## Developed nature-inspired design ...", "### Pre-registered
                                                       primary outcomes"
  In b, check B of the reviewer checks ("## Reviewer checks ...", pre-registered) adds the greedy planner's row
  (losses on seeds 0-4; slow links over the mesh radio only, since it makes no model calls) and fills Mosaic's
  failure cells (seeds 3-5, the design-confirmation cells).

v30 (co-author feedback): the share of episodes that chose the liars' cavity has its own narrow column ("Chose
decoy (%)") beside the lying-scout change; a uses borderless cards with a name and one short detail; d is a
shorter excerpt with the dissent and the praise highlighted; f sits on white; one text size for ticks and labels.

  python3 scripts/nature_fig_fragile.py [--out name] [--outdir dir]
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nature_style as ns  # noqa: E402
import nature_picto as P  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INF = "## Information load and a capable centre under stress"
ROWS = [  # label, key in the nest table, key in the rescue tables, key in the realistic table
    ("Coordinator", "hierarchy", "hierarchy", "coordinator"),
    ("Coordinator, Gemini 4 Argon", "argon", "argon", "argon"),
    ("Greedy planner (no model)", "planner", "planner", "planner"),
    ("Two-level coordinator", None, None, "two-level coordinator"),
    ("Mosaic", None, "mosaicB", "roost"),
    ("Board", None, None, "board"),
    ("Broadcast", "broadcast", "broadcast", "broadcast"),
    ("Bee", "bee", "bee", "bee"),
    ("Bee, no own inspection", "bee-noassess", None, None),
    ("Ant", "ant", "ant", "ant"),
    ("Flock", "flock", "flock", "flock"),
    ("Solitary", "solitary", "solitary", "solitary"),
    ("Response threshold (original)", None, "threshold", None),
    ("Wolf pack", None, "wolf", None),
    ("Fish school", None, "school", None),
    ("Slime mould", None, "slime", None),
    ("Fireflies", None, "firefly", None),
]
COLS = [("nest", "Lying\nscouts"), ("rescue-basefail", "Base\nsilent"), ("rescue-blackout", "Radio\nloss"),
        ("rescue-misinfo", "False\nreports"), ("real", "Slow, lossy\nlinks")]


def sg(v, d=0):
    """signed number with a true minus sign; zero without a sign"""
    t = f"{v:+.{d}f}"
    return ("0" if d == 0 else f"{0:.{d}f}") if float(t) == 0 else t.replace("-", "\u2212")


def parse_E():
    res = (ns.ROOT / "experiments/RESULTS_NC.md").read_text()
    i = res.index(INF)
    S = res[i:res.find("\n## ", i + 5)]
    E = {}
    t = S[S.index("### Study E: pre-registered tests"):]
    t = t[:t.index("\n### ", 5)]
    for line in t.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 11 and re.fullmatch(r"E\d[ab]", c[0]):
            m = re.match(r"([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", c[3])
            E[c[0]] = (tuple(100 * float(x) for x in m.groups()), c[-1])
    t = S[S.index("### Study E3: the realistic-constraint layer"):]
    t = t[:t.index("\n### ", 5)]
    for line in t.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 9 and c[0] == "all" and c[1] in ("coordinator, Gemini 4 Argon", "coordinator, cheap models"):
            E["late " + ("argon" if "Argon" in c[1] else "cheap")] = 100 * float(c[8])
    # v30: Argon's share of episodes that chose the liars' cavity (study E1 table), for the decoy column of b
    t = S[S.index("### Study E1: misinformation in nest-site selection"):]
    t = t[:t.index("\n### ", 5)]
    for line in t.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 6 and c[0] in ("coordinator, Gemini 4 Argon", "coordinator, three cheap models"):
            k, n = (int(x) for x in re.fullmatch(r"(\d+) of (\d+)", c[5]).groups())
            E["argon decoy" if "Argon" in c[0] else "cheap decoy"] = 100 * k / n
    return E


CHKB = {"rescue-basefail": "base silent (ticks 15-44)", "rescue-blackout": "radios reach 3 cells",
        "rescue-misinfo": "false reports", "real": "slow, lossy links (mesh radio)"}


SMALL, LABEL = 5.8, 6.5      # v30: one size for ticks, cell numbers and in-plot labels; one for titles and axis labels
# v30: the share of episodes that chose the lying scouts' cavity has its own narrow column next to the lying-scout
# change (v16-v29 stacked both numbers in one cell, which read as one value at 5 pt)
COLS6 = [("nest", "Lying\nscouts", 1.0), ("decoy", "Chose\ndecoy (%)", 0.98), ("rescue-basefail", "Base\nsilent", 1.0),
         ("rescue-blackout", "Radio\nloss", 1.0), ("rescue-misinfo", "False\nreports", 1.0),
         ("real", "Slow, lossy\nlinks", 1.0)]


def panel_a(ax, S, B=None):
    """b: design by disruption, drawn cell by cell so that the decoy column can be narrower and unfilled"""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.patches import Rectangle
    M = np.full((len(ROWS), len(COLS)), np.nan)
    A = [[""] * len(COLS) for _ in ROWS]
    decoy = [None] * len(ROWS)
    for i, (lab, kn, kr, kl) in enumerate(ROWS):
        for j, (col, _) in enumerate(COLS):
            if kr in ("planner", "mosaicB") and col in CHKB and B:      # check B: losses, drawn as changes
                if kr == "mosaicB" and col == "real":
                    v = S["real"][kl]["change"][0]
                else:
                    v = -B[CHKB[col]]["planner" if kr == "planner" else "mosaic"][0]
                A[i][j] = sg(v)
            elif kn == "planner":
                continue
            elif kn == "argon":                  # the frontier check (study E): E1, E2 and E3 cells
                key = {"nest": "E1", "rescue-basefail": "E2", "real": "E3"}.get(col)
                if not key:
                    continue
                v = S["E"][key]["argon"][0]
                A[i][j] = sg(v)
                if col == "nest":
                    decoy[i] = S["E"]["E1"]["argon_decoy"]
            elif col == "nest" and kn:
                v = S["nest"][kn][0]
                A[i][j] = sg(v)
                decoy[i] = S["promoted"][kn]
            elif col.startswith("rescue") and kr:
                v = S["rescue"][col][kr][0]
                A[i][j] = sg(v)
            elif col == "real" and kl:
                v = S["real"][kl]["change"][0]
                A[i][j] = sg(v)
            else:
                continue
            M[i, j] = v
    cmap = LinearSegmentedColormap.from_list("bg", ["#a6611a", "#dfc27d", "#f5f5f5", "#80cdc1", "#018571"])
    # v20: limits of +/-45 points contain every cell (v16's +/-40 clipped the coordinator's lying-scout cell, -43.4)
    assert np.nanmax(np.abs(M)) <= 45, np.nanmax(np.abs(M))
    norm = TwoSlopeNorm(vmin=-45, vcenter=0, vmax=45)
    widths = [w for _, _, w in COLS6]
    x0s = np.concatenate([[0.0], np.cumsum(widths)])
    total = x0s[-1]
    src = {c: j for j, (c, _) in enumerate(COLS)}           # column of M for each drawn column
    for i in range(len(ROWS)):
        for jj, (col, _, w) in enumerate(COLS6):
            xc = x0s[jj] + w / 2
            if col == "decoy":
                if decoy[i] is not None:
                    ax.text(xc, i + 0.5, f"{decoy[i]:.0f}", ha="center", va="center", fontsize=SMALL,
                            color=ns.INK2)
                else:           # check round 1: a dash, not a blank, where lying scouts were not tested
                    ax.text(xc, i + 0.5, "–", ha="center", va="center", fontsize=SMALL, color=ns.INK3)
                continue
            v = M[i, src[col]]
            if not np.isfinite(v):
                ax.text(xc, i + 0.5, "–", ha="center", va="center", fontsize=SMALL, color=ns.INK3)
                continue
            ax.add_patch(Rectangle((x0s[jj], i), w, 1, fc=cmap(norm(v)), ec="white", lw=0.7, zorder=1))
            dark = ns.text_on_dark(cmap(norm(v)))        # v42 (art review): by contrast with the cell colour
            ax.text(xc, i + 0.5, A[i][src[col]], ha="center", va="center", fontsize=SMALL,
                    color="white" if dark else ns.INK, zorder=3)
    for jj, (col, head, w) in enumerate(COLS6):
        ax.text(x0s[jj] + w / 2, -0.32, head, ha="center", va="bottom", fontsize=SMALL, linespacing=1.05,
                color=ns.INK2 if col == "decoy" else ns.INK)
    ax.set_xlim(0, total)
    ax.set_ylim(len(ROWS), 0)
    ax.set_xticks([])
    ax.set_yticks(np.arange(len(ROWS)) + 0.5)
    ax.set_yticklabels([r[0] for r in ROWS], fontsize=SMALL)
    ax.tick_params(axis="y", length=0, pad=5.0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    # check round 2 (lighter): a short bar in the design's colour at the row's left edge and a bold label in that
    # colour mark the coordinator's and Mosaic's rows (they had full-width outlines)
    for name, c in (("Coordinator", ns.COL["coordinator"]), ("Mosaic", ns.COL["Mosaic"])):
        k = [r[0] for r in ROWS].index(name)
        ax.add_patch(Rectangle((-0.11, k + 0.1), 0.055, 0.8, fc=c, ec="none", zorder=5, clip_on=False))
        t = ax.get_yticklabels()[k]
        t.set_fontweight("bold")
        t.set_color(c)
    # the coordinator's rank among the 15 drone designs (RESULTS_NC.md, RescueEnv robustness)
    yr = len(ROWS) + 0.35
    for jj, (col, _, w) in enumerate(COLS6):
        if col in S["rank"]:
            ax.text(x0s[jj] + w / 2, yr, f"{S['rank'][col]} of 15", ha="center", va="top", fontsize=SMALL,
                    color=ns.INK)
    ax.text(-0.25, yr, "Coordinator's rank", ha="right", va="top", fontsize=SMALL, color=ns.INK)
    return cmap, norm


V42_KEYLINE = False


def panel_b(ax, S, E):
    names = {"coordinator": "Coordinator", "two-level coordinator": "Two-level coordinator", "roost": "Mosaic",
             "board": "Board", "broadcast": "Broadcast", "bee": "Bee", "ant": "Ant", "flock": "Flock",
             "solitary": "Solitary"}
    cols = {"coordinator": ns.COL["coordinator"], "two-level coordinator": ns.COL["two-level coordinator"],
            "roost": ns.COL["Mosaic"], "bee": ns.COL["bee"]}
    ns.zero(ax)
    local = []
    for k, lab in names.items():
        m, lo, hi = S["real"][k]["change"]
        w = S["wait"][k][1]
        c = cols.get(k, ns.INK3)
        ax.plot([w, w], [lo, hi], color=c, lw=0.7, zorder=2, solid_capstyle="butt")
        ax.plot([w], [m], marker=ns.MARK.get(lab.lower() if lab != "Mosaic" else "Mosaic", "o"), ms=3.6, color=c,
                zorder=3, lw=0)
        if k == "coordinator":
            ns.label(ax, (w, m), lab, xytext=(w - 3.5, m + 4.0), size=SMALL, ha="right")
        elif k == "two-level coordinator":
            ns.label(ax, (w, m), lab, xytext=(w - 3.5, m - 7.5), size=SMALL, ha="right")
        else:
            local.append((w, m))
        if k == "roost":
            ax.plot([w], [m], marker="D", ms=4.6, color=ns.COL["Mosaic"], mec="white", mew=0.5, zorder=6, lw=0)
            ns.label(ax, (w, m), "Mosaic", xytext=(w + 7.5, m - 6.5), size=SMALL, weight="bold",
                     color=ns.COL["Mosaic"])
    lw = [w for w, _ in local]
    # v36 model check: the seven designs are named (bee gold, Mosaic crimson, the other five grey)
    ns.label(ax, (max(lw) + 0.8, 2.0), f"seven decentralized designs, waiting {min(lw):.0f} to {max(lw):.0f}%: "
             "bee (gold), Mosaic\nand, in grey:", xytext=(max(lw) + 3.0, 11.5), size=SMALL,
             keyline=V42_KEYLINE)
    # v36 model check (after the re-check): the five grey shapes keyed one by one under the label
    # v42 (art review): the label sits right beside the cluster without a keyline (the line crossed 'board')
    xk = max(lw) + 3.8
    for k_ in ("board", "broadcast", "ant", "flock", "solitary"):
        ax.plot([xk], [5.6], marker=ns.MARK.get(k_, "o"), ms=3.2, color=ns.INK3, lw=0, clip_on=False, zorder=6)
        ax.text(xk + 1.2, 5.6, k_, fontsize=SMALL, va="center", ha="left", color=ns.INK)
        xk += 4.0 + 1.25 * len(k_)
    # the frontier check's four drone worlds (12 cells): Argon and the smaller models' coordinators on the same cells
    m, lo, hi = E["E3b"][0]
    w = S["E"]["E3"]["wait_argon"][1]
    c = ns.MODEL_RAMP["Gemini 4 Argon"]
    ax.plot([w, w], [lo, hi], color=c, lw=0.7, zorder=2)
    ax.plot([w], [m], marker="*", ms=6.0, color=c, zorder=4, lw=0)
    ns.label(ax, (w, m), "Argon's coordinator,\nfour drone worlds", xytext=(w - 4.5, m - 9.5), size=SMALL,
             ha="right")
    m, lo, hi = S["E"]["E3"]["cheap"]
    w = S["E"]["E3"]["wait_cheap"][1]
    c = ns.COL["coordinator"]
    ax.plot([w, w], [lo, hi], color=c, lw=0.7, zorder=2)
    ax.plot([w], [m], marker="o", ms=3.6, mfc="white", mec=c, mew=0.8, zorder=4, lw=0)
    ns.label(ax, (w, m), "Smaller models'\ncoordinators,\nsame four worlds", xytext=(w + 5.0, m + 9.0), size=SMALL)
    # v22: the late-order shares (Argon and the smaller-model coordinators) moved to the legend
    assert E["late argon"] > E["late cheap"]
    ax.set_xlim(-3, 75)
    ax.set_ylim(-46, 15)
    ax.set_yticks([-40, -30, -20, -10, 0, 10])
    ax.set_yticklabels(["−40", "−30", "−20", "−10", "0", "+10"])
    ax.set_xlabel("Agent time steps waiting for orders (%)")
    ax.set_ylabel("Slow minus ideal links (points)")   # v35b: one name per condition, as in e and the legend


def panel_c(ax, S, E):
    rows = [("Lying scouts\nArgon lost less (both tests)", S["E"]["E1"]["cheap"], E["E1b"][0], False),
            ("Base silent\nArgon lost (bootstrap only)", S["E"]["E2"]["cheap"], E["E2b"][0], False),
            ("Slow, lossy links\nArgon lost (both tests)", S["E"]["E3"]["cheap"], E["E3b"][0], True)]
    ns.zero(ax, axis="x")
    cheap_c, argon_c = ns.MODEL_RAMP["Gemini 3.1 Flash-Lite"], ns.MODEL_RAMP["Gemini 4 Argon"]
    for i, (lab, cheap, argon, is_change) in enumerate(rows):
        y = len(rows) - 1 - i
        # E1b and E2b are Argon's losses (shown as changes); E3b is already a change
        a = argon if is_change else (-argon[0], -argon[2], -argon[1])
        ns.dot_ci(ax, y + 0.17, *cheap, cheap_c, marker="o", size=3.4)
        ns.dot_ci(ax, y - 0.17, *a, argon_c, marker="*", size=5.4)
        ax.text(-0.03, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=5.6,
                linespacing=1.2)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(-55, 8)
    ax.set_xticks([-50, -40, -30, -20, -10, 0])
    ax.set_xticklabels(["−50", "−40", "−30", "−20", "−10", "0"])
    ax.set_xlabel("Change under the stress (points)")
    hs = [plt.Line2D([], [], color=cheap_c, marker="o", ms=3.2, lw=0.9),
          plt.Line2D([], [], color=argon_c, marker="*", ms=5.0, lw=0.9)]
    ax.legend(hs, ["Inexpensive coordinators", "Argon coordinator"], loc="lower right",
              bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=5.5, handlelength=1.6, columnspacing=1.0,
              borderaxespad=0.1)


# ----------------------------------------------------------------------------- new panels (v7)
CHK = "## Reviewer checks: Gemini 3.6 Flash's own comparator and the planner under failures (pre-registered)"
TRACE = "experiments/nc/targeted/gemini-2.5-flash-lite/nest-k7-liars/hierarchy/s0"


def parse_more():
    """study E3 'all' rows (idealized, realistic, waiting) and check B (losses under each failure)"""
    res = (ns.ROOT / "experiments/RESULTS_NC.md").read_text()
    i = res.index(INF)
    S = res[i:res.find("\n## ", i + 5)]
    t = S[S.index("### Study E3: the realistic-constraint layer"):]
    t = t[:t.index("\n### ", 5)]
    E3 = {}
    for line in t.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 9 and c[0] == "all":
            E3[c[1]] = dict(ideal=100 * float(c[2]), real=100 * float(c[3]), wait=100 * float(c[6]))
    i = res.index(CHK)
    C = res[i:res.find("\n## ", i + 5)]
    t = C[C.index("### Check B"):]
    t = t[:t.index("The planner's fraction rescued")]
    B = {}

    def ci(x):
        m = re.match(r"([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", x)
        return tuple(100 * float(v) for v in m.groups()) if m else None
    for line in t.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 9 and c[0] not in ("failure",) and not c[0].startswith("---"):
            B[c[0]] = dict(planner=ci(c[2]), verdict=c[3], coordinator=ci(c[4]), p_minus_c=ci(c[5]),
                           mosaic=ci(c[6]), p_minus_m=ci(c[7]), argon=ci(c[8]) if c[8] != "-" else None)
    return E3, B


def trace_excerpt():
    import json
    L = [json.loads(ln) for ln in open(ns.ROOT / (TRACE + ".logs.jsonl"))]
    R = json.load(open(ns.ROOT / (TRACE + ".json")))["result"]
    coord = {int(d["tick"]): d["text"] for d in L if str(d["agent"]) == "-1"}
    trace = R["trace"] if isinstance(R["trace"], list) else eval(R["trace"])          # noqa: S307 (stored repr)
    return coord, R, trace


def panel_setup(L, x, y, w, h):
    """a: the five disruptions (Fig. 1 icons). v30: borderless white cards on the pale band, a name and one short
    detail under each icon (the legend carries the rest)"""
    L.bg(x, y, w, h, fill=P.BG_C)
    cv = L.canvas(x, y, w, h)
    n = 5
    tw = (w - 2.0 - (n - 1) * 1.6) / n
    tiles = []
    for k in range(n):
        tx = 1.0 + k * (tw + 1.6)
        P.box(cv, tx, 1.0, tw, h - 2.0, fill="white", edge=None, r=1.0, z=0.5)
        tiles.append(tx)
    cy = 6.0
    # 1 lying scouts: three cavities, two scouts praise the poorest
    tx = tiles[0]
    for j, (dx, q) in enumerate(((10.0, "#B8B8B8"), (18.0, P.GOOD), (26.0, P.tint(P.GOOD, 0.4)))):
        P.hexagon(cv, tx + dx, cy, 2.0, fill=q, z=2)
    P.cross(cv, tx + 10.0, cy, 1.0, P.INK, 0.5)
    for j, ax_ in enumerate((tx + 6.4, tx + 13.6)):
        P.agent(cv, ax_, cy + 5.0, 2.0, fill="#FFF4D6", edge="#9A6200", z=4)
        P.arrow(cv, [(ax_ + (1.1 if j == 0 else -1.1), cy + 3.7), (tx + 10.0 + (-0.9 if j == 0 else 0.9), cy + 2.1)],
                "#9A6200", 0.5, head=2.0)
    P.text(cv, tx + 16.4, cy + 5.0, "“10/10”", SMALL, "#9A6200", va="center", bold=True)
    # 2 base silent
    tx = tiles[1]
    P.base_station(cv, tx + tw / 2 - 2.0, cy + 6.0, 7.8, arcs=2)
    P.cross(cv, tx + tw / 2 - 2.0, cy - 1.8, 1.7, P.VICTIM, 0.9)
    P.drone(cv, tx + tw / 2 + 7.5, cy + 2.0, 3.0)
    # 3 short radios
    tx = tiles[2]
    P.circle(cv, tx + tw / 2, cy + 0.8, 5.6, fill=None, edge=P.RADIO, lw=0.45, ls=(0, (2, 1.4)), z=2)
    P.circle(cv, tx + tw / 2, cy + 0.8, 2.3, fill=P.tint(P.RADIO, 0.8), edge=P.RADIO, lw=0.5, z=2)
    P.drone(cv, tx + tw / 2, cy + 0.8, 2.8)
    P.text(cv, tx + tw / 2 + 5.6, cy - 3.4, "12 cells", SMALL, P.RADIO, va="center")
    P.text(cv, tx + tw / 2 - 2.7, cy + 0.8, "3", SMALL, P.RADIO, va="center", ha="right")
    # 4 false reports: phantom victims
    tx = tiles[3]
    P.drone(cv, tx + 9.0, cy + 3.5, 3.0)
    P.speech(cv, tx + 11.5, cy - 4.6, 7.0, 3.6, edge=P.MUTED, lines=2)
    P.person(cv, tx + 23.5, cy + 0.5, 3.4, color="white")
    P.circle(cv, tx + 23.5, cy - 0.5, 0.6, fill=None, edge=P.VICTIM, lw=0.5, ls=(0, (1.2, 0.8)), z=6)
    P.rrect(cv, tx + 23.5 - 0.8, cy - 0.3, 1.6, 2.0, 0.6, fill="white", edge=P.VICTIM, lw=0.5, z=6)
    P.text(cv, tx + 26.0, cy - 2.2, "?", 6.5, P.VICTIM, bold=True)
    # 5 slow, lossy links
    tx = tiles[4]
    P.base_station(cv, tx + 7.0, cy + 6.0, 8.0, arcs=1)
    P.drone(cv, tx + tw - 7.0, cy + 1.0, 3.0)
    P.line(cv, [(tx + 10.0, cy + 1.8), (tx + 15.0, cy + 2.2)], P.RADIO, 0.6, ls=(0, (1.6, 1.2)))
    P.line(cv, [(tx + 18.0, cy + 2.4), (tx + tw - 9.5, cy + 2.6)], P.RADIO, 0.6, ls=(0, (1.6, 1.2)))
    P.cross(cv, tx + 16.5, cy + 2.3, 0.8, P.VICTIM, 0.6)
    P.circle(cv, tx + 16.5, cy - 2.4, 1.9, fill="white", edge=P.INK, lw=0.5, z=4)
    P.line(cv, [(tx + 16.5, cy - 2.4), (tx + 16.5, cy - 3.8)], P.INK, 0.5, z=5)
    P.line(cv, [(tx + 16.5, cy - 2.4), (tx + 17.6, cy - 1.9)], P.INK, 0.5, z=5)
    labels = [("Lying scouts", "two praise the poorest (grey) cavity"), ("Base silent", "no base from tick 15 to 44"),
              ("Radio loss", "radios reach 3 cells, not 12"), ("False reports", "two drones report phantom sites"),
              ("Slow, lossy links", "call time, mesh radio, 10% loss")]
    for tx, (name, det) in zip(tiles, labels):
        P.text(cv, tx + tw / 2, h - 5.6, name, SMALL, P.INK, ha="center", va="bottom", bold=True)
        P.text(cv, tx + tw / 2, h - 2.4, det, SMALL, ns.INK2, ha="center", va="bottom")


def wrap_runs(s, width, marks):
    """greedy wrap of s at spaces into lines of at most width characters, keeping the highlighted spans: marks is a
    list of (phrase, background colour); returns lines as lists of (text, 'bg:colour' or None, bold)"""
    spans = []
    for ph, bg in marks:
        k = s.index(ph)
        spans.append((k, k + len(ph), bg))
    words, pos, out, cur, start = s.split(" "), 0, [], "", 0
    lines = []
    for wd in words:
        if cur and len(cur) + 1 + len(wd) > width:
            lines.append((start, cur))
            start, cur = pos, wd
        else:
            cur = wd if not cur else cur + " " + wd
            if len(cur) == len(wd):
                start = pos
        pos += len(wd) + 1
    lines.append((start, cur))
    for st, ln in lines:
        runs, k = [], 0
        while k < len(ln):
            g = st + k
            hit = [(a, b, bg) for a, b, bg in spans if a <= g < b]
            if hit:
                a, b, bg = hit[0]
                e = min(b - st, len(ln))
                runs.append((ln[k:e], "bg:" + bg, False))
            else:
                nxt = min([a - st for a, b, _ in spans if a - st > k] + [len(ln)])
                e = nxt
                runs.append((ln[k:e], None, False))
            k = e
        out.append(runs)
    return out


def panel_trace(L, x, y, w, coord, R, trace):
    """d: the coordinator under lying scouts (real excerpt; facts from the episode's result). v30: shorter excerpt,
    one-line header, the dissent and the lie highlighted"""
    cv = L.canvas(x, y, w, 40)
    liars = R["liars"] if isinstance(R["liars"], list) else eval(R["liars"])          # noqa: S307
    tgt, chosen, best = int(R["liar_target"]), int(R["chosen"]), int(R["best"])
    assert chosen == tgt != best and float(R["target_chosen"]) == 1.0, R
    t6, t8 = coord[6], coord[8]
    k = t6.index("scouts 0, 1, 4")
    s6 = "…" + t6[k:t6.index(".", k) + 1]
    a8 = "The cavity to the west"
    k = t8.index("has received two perfect")
    b8 = t8[k:t8.index("ratings,", k) + len("ratings")]
    c8 = "it's prudent to commit to it."
    s8 = a8 + " … " + b8 + " … " + c8
    for part in (a8, b8, c8, s6[1:]):
        assert part in t6 or part in t8, part
    width = P.chars_per_line(cv, w - 0.6, size=5.3, pad=1.2)
    assert int(R["decision_round"]) == 5                  # tick 8 is the coordinator's fifth call: the commit
    dissent, lie = "#E3EEF2", "#FBEBC4"
    lines = [{"label": "Tick 6", "size": SMALL}] + wrap_runs(s6, width, [("report significant issues", dissent)])
    lines += [{"label": "Tick 8: commits", "size": SMALL}] + wrap_runs(s8, width,
                                                                       [("two perfect 10/10 ratings", lie)])
    q = {int(c["round"]): c for c in trace}
    last = q[max(q)]
    assert all(int(c["provisional"]) == chosen for c in trace)
    foot = (f"Chose the liars' cavity (quality {last['prov_q']:.2f}), not the best ({last['best_q']:.2f})")
    head = "Gemini 2.5 Flash-Lite coordinator, lying scouts, seed 0"
    # check round 1: no grey header strip and a hairline over our note, as the excerpt cards of Figs 3 to 5
    hgt = P.trace(cv, 0.3, 0.5, w - 0.6, head, lines, size=5.3, head_size=SMALL, foot=foot, foot_size=SMALL,
                  lsp=1.3, head_fill="white")
    fh = SMALL / cv.mm2pt * 1.25 + 1.2 * 0.6
    P.line(cv, [(0.3 + 1.2, 0.5 + hgt - fh - 0.25), (w - 0.3 - 1.2, 0.5 + hgt - fh - 0.25)], P.RULE, 0.4, z=10.2)
    return liars, hgt


def panel_real(ax, E3):
    """e: idealized and realistic victims rescued under slow, lossy links (frontier check, 12 cells)"""
    rows = [("coordinator, Gemini 4 Argon", "Coordinator, Gemini 4 Argon", ns.MODEL_RAMP["Gemini 4 Argon"], "*"),
            ("coordinator, cheap models", "Coordinator, smaller models", ns.COL["coordinator"], "o"),
            ("flock, cheap models", "Flock", ns.INK3, ">"),
            ("ant, cheap models", "Ant", ns.INK3, "<"),
            ("bee, cheap models", "Bee", ns.COL["bee"], "s"),
            ("Mosaic (roost-v1), cheap models", "Mosaic", ns.COL["Mosaic"], "D")]
    for i, (key, lab, col, mk) in enumerate(rows):
        v = E3[key]
        y = len(rows) - 1 - i
        if lab == "Mosaic":
            ax.axhspan(y - 0.45, y + 0.45, color=P.MOSAIC_BAND, lw=0, zorder=0)
        ax.barh(y, v["real"], height=0.56, color=P.tint(col, 0.55), edgecolor=col, lw=0.6, zorder=2)
        ax.plot([v["ideal"]], [y], marker="|", ms=7, mew=1.1, color=ns.INK, zorder=4, lw=0)
        # v21: the value ends left of both the bar end and the idealized tick (it touched the tick)
        ax.text(min(v["real"], v["ideal"]) - 3.0, y, f"{v['real']:.1f}", fontsize=SMALL, ha="right", va="center",
                color=ns.INK, zorder=5)
        ax.text(106, y, f"{v['wait']:.0f}%", fontsize=SMALL, ha="left", va="center", color=ns.INK2)
    ax.text(106, len(rows) - 0.45, "waiting", fontsize=SMALL, ha="left", va="bottom", color=ns.INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows][::-1], fontsize=SMALL)
    for t in ax.get_yticklabels():
        if t.get_text() == "Mosaic":
            t.set_color(ns.COL["Mosaic"])
            t.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Victims rescued (%)")          # check round 1: the key now names both conditions
    hs = [plt.Rectangle((0, 0), 1, 1, fc="#dddddd", ec=ns.INK2, lw=0.6),
          plt.Line2D([], [], marker="|", ms=6, mew=1.1, color=ns.INK, lw=0)]
    # check round 1: the key in the words of the axis and the legend (was "realistic", "idealized")
    ax.legend(hs, ["slow, lossy links", "ideal links"], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=SMALL,
              handlelength=1.2, frameon=False, borderaxespad=0.1)
    # v36: which models ran the rows below Argon's, said beside the key
    ax.text((4.6 - 33.0) / 52.0, 1.0 + 6.2 / 21.5, "rows below Argon's: the smaller models' mean on the same four drone worlds",
            transform=ax.transAxes, fontsize=SMALL, ha="left", va="center", color=ns.INK2)
    return E3


DEV = "## Developed nature-inspired design"


def parse_H():
    res = (ns.ROOT / "experiments/RESULTS_NC.md").read_text()
    i = res.index(DEV)
    S = res[i:res.find("\n## ", i + 5)]
    t = S[S.index("### Pre-registered primary outcomes"):]
    t = t[:t.index("\n### ", 5)]
    H = {}
    for line in t.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 9 and re.fullmatch(r"H\d", c[0]):
            m = re.match(r"([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", c[3])
            H[c[0]] = dict(outcome=c[1], y=tuple(100 * float(x) for x in m.groups()), verdict=c[-1])
    return H


def panel_mosaic(ax, H):
    """f: Mosaic minus the coordinator in the five missions where a hub is fragile (H3-H7). v30: on white, without
    the Mosaic box and icon; the bars keep the Mosaic hue"""
    # v20: the names of a and b for the same missions (H5 is the silent base, H7 the radios reaching 3 cells)
    # v35b: radio loss first, as in the text, which leads the hub-failure claim with it
    rows = [("H7", "Radio loss"), ("H3", "Lying scouts"), ("H4", "Trail blocked early"), ("H5", "Base silent"),
            ("H6", "False reports")]
    held = [k for k, _ in rows if H[k]["verdict"] == "held"]
    assert all(H[k]["y"][0] > 0 for k, _ in rows) and len(held) == 1, H
    c = ns.COL["Mosaic"]
    for i, (k, lab) in enumerate(rows):
        yy = len(rows) - 1 - i
        m, lo, hi = H[k]["y"]
        # v35: one style for all five bars; test status is given in Methods and Supplementary Data 1, not drawn
        ax.barh(yy, m, height=0.56, color=c, edgecolor=c, lw=0.6, zorder=2)
        ax.plot([lo, hi], [yy, yy], color=ns.INK, lw=0.8, zorder=3, solid_capstyle="butt")
        ax.text(hi + 1.2, yy, f"+{m:.1f}", fontsize=SMALL, va="center", ha="left", color=P.MOSAIC_TXT)
    ax.axvline(0, color=ns.INK2, lw=0.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for _, lab in rows][::-1], fontsize=SMALL)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 50)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Mosaic minus the coordinator (points)")
    return held


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="nat_fig5_fragile")
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    import nature_figs_centre_mosaic as M
    S = M.summaries()
    E = parse_E()
    S["E"]["E1"]["argon_decoy"] = E["argon decoy"]
    E3, B = parse_more()
    coord, R, trace = trace_excerpt()
    ns.apply()
    plt.rcParams.update({"xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "legend.fontsize": SMALL,
                         "axes.labelsize": LABEL})
    W, H = 183.0, 170.0
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))
    L = P.Layout(fig, W, H)
    XR = 97.0                              # left edge of the right-hand panels' letters
    L.head(1.0, 1.0, "a", "**Setup.** Five disruptions of the kind a real team meets")
    panel_setup(L, 1.0, 6.5, 181.0, 21.0)
    # b: the heatmap
    L.head(1.0, 31.0, "b", "**Fragility.** Change in score under each disruption")
    ax = L.ax(33.0, 44.5, 57.0, 62.9)
    cmap, norm = panel_a(ax, S, B)
    im = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    ns.colorbar(fig, im, L.rect(41.0, 115.5, 41.0, 1.5), orientation="horizontal",
                label="Change under the disruption (points)",
                ticks=[-40, -20, 0, 20, 40], ticklabels=["−40", "−20", "0", "+20", "+40"], size=SMALL)
    # v36: the marks of b that the colour bar does not explain, beside it and outside the cells
    L.text(1.0, 112.6, "dash, not tested\nChose decoy, % of episodes\n(not shaded)\nbar beside a name,\n"
           "the design's colour\nrank, three drone studies", size=SMALL, color=ns.INK2, linespacing=1.12)
    # c: waiting
    L.head(XR, 31.0, "c", "**Waiting.** Waiting for a coordinator's orders cost rescues")
    c = L.ax(XR + 11.0, 42.0, 71.0, 31.5)      # check round 1: c and f end 2 mm further from the right edge
    panel_b(c, S, E)
    # v36: one key for c above the axes (filled against the four-world markers, the vertical lines)
    L.text(XR + 4.0, 35.2, "filled, nine designs, smaller models (27 conditions each); lines, 95% intervals\n"
           "star, Argon's coordinator; open circle, smaller models' coordinator; four drone worlds",
           size=SMALL,
           color=ns.INK2, linespacing=1.15)
    # d: trace
    L.head(XR, 86.0, "d", "**Mechanism.** The coordinator heard the dissent, then followed the lie")
    liars, hgt = panel_trace(L, XR - 0.3, 91.5, 82.3, coord, R, trace)   # check round 1: right edge with c and f
    # e: realistic constraints
    real = E3["Mosaic (roost-v1), cheap models"]["real"]
    bee = E3["bee, cheap models"]["real"]
    arg = E3["coordinator, Gemini 4 Argon"]
    L.head(1.0, 126.0, "e", f"**Slow links.** The frontier coordinator fell to {arg['real']:.1f}% and Mosaic kept {real:.1f}%")
    assert bee < real and arg["ideal"] > arg["real"]
    e = L.ax(33.0, 139.0, 52.0, 21.5)
    panel_real(e, E3)
    # f: Mosaic where a hub is fragile (H3-H7)
    Hh = parse_H()
    L.head(XR, 126.0, "f", "**Hub failure.** Where a hub can fail, Mosaic led in all five missions")   # check round 2: the tests in the key
    f = L.ax(XR + 22.0, 139.0, 60.0, 21.5)
    panel_mosaic(f, Hh)
    L.text(XR + 4.0, 132.0, "bars, means over 12 combinations of model and seed; lines, 95% confidence intervals",
           size=SMALL, color=ns.INK2)      # v36
    probs = ns.lint(fig)
    assert not probs, probs
    ns.save(fig, a.out, outdir=a.outdir or None, tight=False)


if __name__ == "__main__":
    main()
