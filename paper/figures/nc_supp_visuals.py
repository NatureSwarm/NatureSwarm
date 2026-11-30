#!/usr/bin/env python3
"""Supplementary visual results (paper_nature/sections/supp_visuals.tex).

Six figures drawn from stored episodes only; the map snapshots replay stored episodes from the call cache with a client
that refuses any request, and check that every replay reproduces its stored result exactly. No stored episode is
changed and no model is called.

  districts  district-to-district site assignments with 128 drones (span study; check A for Gemini 4 Argon)
  snapshot   the map of one 128-drone episode after 30 ticks, four designs on the same world and seed (replayed)
  genes      evolution: share of central genomes, of Mosaic genomes with contact relay and with fading reports
  basefail   rescues over time on the base-failure mission and its reference (evolution study, held-out seeds)
  reading    input tokens per call and per episode against team size (span study and check A)
  liars      NatureEnv nest-site selection with two lying scouts: preferences by round (targeted missions)

Figures go to paper_nc/figures/supp_vis_<name>.pdf and .png (300 dpi). The numbers quoted in the captions are printed
as a Markdown section; --write-results appends it to experiments/RESULTS_NC.md (or replaces this script's own section
there, and nothing else, if it is already present).

  python3 scripts/nc_supp_visuals.py                    # all figures
  python3 scripts/nc_supp_visuals.py --only districts,reading
  python3 scripts/nc_supp_visuals.py --write-results
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import nsw_display  # noqa: F401  (figure text shows NatureSwarm)
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
os.chdir(ROOT)

SPAN = ROOT / "experiments/nc/span/rescue"
STRONG_SPAN = ROOT / "experiments/nc/strong_checks/span/rescue"
EVO = ROOT / "experiments/nc/evo_regimes"
EVO_B = ROOT / "experiments/nc/strong_checks/evo"
TARGETED = ROOT / "experiments/nc/targeted"
FIG = fig_out()
RESULTS = ROOT / "experiments/RESULTS_NC.md"
HEAD = "## Supplementary visual results"

CHEAP = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b"]
STRONG = "or/google/gemini-4-argon"
MLABEL = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
          "or/openai/gpt-oss-20b": "gpt-oss 20B", STRONG: "Gemini 4 Argon"}
SIZES = [8, 16, 32, 64, 128]
SEEDS = [0, 1, 2]
WORLDS = ["simple", "complex"]

W = 180 / 25.4                                      # full width, 180 mm
PAL = {"coordinator": "#6b4fb5", "two-level": "#a08fd6", "solitary": "#8a8a8a", "bee": "#e0a100",
       "threshold": "#2a78d6", "wolf": "#1baf7a", "mosaic": "#c2185b", "frontier": "#3d2a85", "router": "#1baf7a"}
INK, MUTED, FAINT, GRID = "#222222", "#6b6b6b", "#bdbdbd", "#ececec"
DESIGN = {"hierarchy": "coordinator", "hierarchy2": "two-level coordinator", "solitary": "solitary", "bee": "bee",
          "threshold2-v2": "fixed threshold", "roost-v1": "Mosaic", "router-v2": "behaviour router"}
DCOL = {"hierarchy": PAL["coordinator"], "hierarchy2": PAL["two-level"], "solitary": PAL["solitary"],
        "bee": PAL["bee"], "threshold2-v2": PAL["threshold"], "roost-v1": PAL["mosaic"], "router-v2": PAL["router"]}

NOTES: list = []


def note(line: str = ""):
    NOTES.append(line)
    print(line)


# ----------------------------------------------------------------------------- style
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7,
                         "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "lines.linewidth": 1.1,
                         "legend.frameon": False, "axes.titlelocation": "left", "axes.titleweight": "bold",
                         "axes.titlepad": 4, "axes.edgecolor": "#444444", "xtick.color": "#444444",
                         "ytick.color": "#444444", "axes.labelcolor": INK, "text.color": INK})
    return plt


def save(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"supp_vis_{name}.pdf")
    fig.savefig(FIG / f"supp_vis_{name}.png", dpi=300)
    print("wrote", FIG / f"supp_vis_{name}.pdf")


def letter(ax, s: str, title: str = "", x: float = 0.0, y: float = 1.0, **kw):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left", **kw)
    if title:
        ax.text(x, y, "     " + title, transform=ax.transAxes, fontsize=7.5, va="bottom", ha="left",
                fontweight="bold", **kw)


def tint(hex_: str, f: float) -> tuple:
    """Mix a colour with white (f = 1: the colour, f = 0: white)."""
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(hex_)
    return (1 - f + f * r, 1 - f + f * g, 1 - f + f * b)


def pct(x: float, d: int = 0) -> str:
    return f"{100 * x:.{d}f}%"


def boot_ci(x, B: int = 4000, seed: int = 0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ----------------------------------------------------------------------------- stored span episodes
def span_file(model: str, world: str, n: int, design: str, seed: int) -> Path:
    base = STRONG_SPAN if model == STRONG else SPAN
    return base / model.replace("/", "_") / f"{world}-{n}" / design / f"s{seed}.json"


_CACHE: dict = {}


def span_ep(model, world, n, design, seed):
    k = (model, world, n, design, seed)
    if k not in _CACHE:
        f = span_file(*k)
        _CACHE[k] = json.loads(f.read_text()) if f.exists() else None
    return _CACHE[k]


def span_eps(models, worlds, n, design, seeds=SEEDS):
    out = []
    for m in models:
        for w in worlds:
            for s in seeds:
                r = span_ep(m, w, n, design, s)
                if r is not None:
                    out.append(r)
    return out


# ============================================================================= 1. district-to-district assignments
def hilbert(n: int = 4) -> list:
    """(column, row) of the cells of an n x n grid in Hilbert-curve order (consecutive cells are neighbours, and every
    run of four that starts at a multiple of four is a 2 x 2 block)."""
    out = []
    for d in range(n * n):
        x = y = 0
        s, t = 1, d
        while s < n:
            rx = 1 & (t // 2)
            ry = 1 & (t ^ rx)
            if ry == 0:
                if rx == 1:
                    x, y = s - 1 - x, s - 1 - y
                x, y = y, x
            x, y = x + s * rx, y + s * ry
            t //= 4
            s *= 2
        out.append((x, y))
    return out


HCELLS = hilbert(4)
HORDER = [r * 4 + c for c, r in HCELLS]             # district index (row-major, rescueenv/span.py) in Hilbert order
DNAME = [f"{chr(65 + k % 4)}{k // 4 + 1}" for k in range(16)]


def cheb_d(i: int, j: int, cols: int = 4) -> int:
    return max(abs(i % cols - j % cols), abs(i // cols - j // cols))


def site_matrix(rec: dict, D: int = 16) -> np.ndarray:
    """Share of the episode's site assignments (own choices and orders) from district i (drone) to district j (site)."""
    M = np.zeros((D, D))
    for a in rec["result"]["span"]["assign"]:
        if a[3] == "site" and len(a) > 8 and a[8] >= 0:
            M[a[7], a[8]] += 1
    return M / max(1.0, M.sum())


def local_share(rec: dict) -> float:
    A = [a for a in rec["result"]["span"]["assign"] if a[3] == "site" and len(a) > 8]
    return float(np.mean([a[7] == a[8] for a in A])) if A else np.nan


def dist_shares(rec: dict, cols: int) -> np.ndarray:
    """Share of site assignments by Chebyshev distance between the districts of drone and site: 0, 1, 2 or more."""
    v = np.zeros(3)
    for a in rec["result"]["span"]["assign"]:
        if a[3] == "site" and len(a) > 8:
            v[min(2, cheb_d(a[7], a[8], cols))] += 1
    return v / max(1.0, v.sum())


def fig_districts():
    plt = style()
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.patches import Patch, Rectangle
    cmap = LinearSegmentedColormap.from_list("slate", ["#e6ebf2", "#aebdd2", "#6a83a8", "#344b72", "#111c30"])
    cmap.set_bad("white")
    norm = LogNorm(vmin=0.0003, vmax=0.08)
    cols4 = [("hierarchy", CHEAP, "coordinator", "three smaller models", PAL["coordinator"]),
             ("hierarchy", [STRONG], "coordinator", "Gemini 4 Argon", PAL["frontier"]),
             ("threshold2-v2", CHEAP, "fixed threshold", "three smaller models", PAL["threshold"]),
             ("roost-v1", CHEAP, "Mosaic, network relay", "three smaller models", PAL["mosaic"])]
    note("### District-to-district site assignments with 128 drones (supp_vis_districts)")
    note("")
    note("Span-of-control episodes with 128 drones in 16 districts (experiments/nc/span; Gemini 4 Argon: "
         "experiments/nc/strong_checks/span), seeds 0-2. A site assignment is an order of a coordinator or a drone's own "
         "choice that sends a drone to a reported victim site (result['span']['assign'], kind 'site'). Within district: "
         "the site lies in the district where the drone is when it is assigned. Shares are means over episodes of the "
         "per-episode share; the three inexpensive models are Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite and gpt-oss "
         "20B.")
    note("")
    note("| world | design | models | episodes | site assignments per episode | within district | neighbouring district "
         "| two or more districts away |")
    note("|---|---|---|---|---|---|---|---|")
    fig = plt.figure(figsize=(W, 5.45))
    gs = fig.add_gridspec(2, 4, left=0.085, right=0.9, top=0.905, bottom=0.39, wspace=0.13, hspace=0.24)
    im = None
    for r, w in enumerate(WORLDS):
        for c, (d, models, lab, sub, col) in enumerate(cols4):
            eps = span_eps(models, [w], 128, d)
            M = np.mean([site_matrix(e) for e in eps], axis=0)
            Mh = M[np.ix_(HORDER, HORDER)]
            loc = float(np.mean([local_share(e) for e in eps]))
            ds = np.mean([dist_shares(e, 4) for e in eps], axis=0)
            nper = np.mean([sum(1 for a in e["result"]["span"]["assign"] if a[3] == "site") for e in eps])
            note(f"| {w} | {DESIGN[d] if d != 'roost-v1' else 'Mosaic (network relay)'} | "
                 f"{', '.join(MLABEL[m] for m in models)} | {len(eps)} | {nper:.0f} | {loc:.3f} | {ds[1]:.3f} | "
                 f"{ds[2]:.3f} |")
            ax = fig.add_subplot(gs[r, c])
            im = ax.imshow(np.ma.masked_equal(Mh, 0), cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")
            for b in (3.5, 7.5, 11.5):
                ax.axhline(b, color="#dcdcdc", lw=0.45, zorder=3)
                ax.axvline(b, color="#dcdcdc", lw=0.45, zorder=3)
            for q in range(4):
                ax.add_patch(Rectangle((4 * q - 0.5, 4 * q - 0.5), 4, 4, fill=False, ec="#8a8a8a", lw=0.55, zorder=4))
            ax.set_xlim(-0.5, 15.5)
            ax.set_ylim(15.5, -0.5)
            ax.set_xticks([1.5, 5.5, 9.5, 13.5])
            ax.set_yticks([1.5, 5.5, 9.5, 13.5])
            ax.set_xticklabels(QUAD if r == 1 else [])
            ax.set_yticklabels(QUAD if c == 0 else [])
            ax.tick_params(length=0, pad=2)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#9a9a9a")
                sp.set_linewidth(0.5)
            ax.text(0.715, 1.015, "within district", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
                    color=MUTED)
            ax.text(1.0, 1.015, pct(loc), transform=ax.transAxes, ha="right", va="bottom", fontsize=7.2,
                    fontweight="bold", color=INK)
            ax.text(-0.01, 1.015, "abcdefgh"[r * 4 + c], transform=ax.transAxes, ha="left", va="bottom", fontsize=8,
                    fontweight="bold")
            if r == 0:
                ax.text(0.0, 1.2, lab, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.4,
                        fontweight="bold")
                ax.text(0.0, 1.115, sub, transform=ax.transAxes, ha="left", va="bottom", fontsize=6.6, color=MUTED)
                ax.plot([0.0, 1.0], [1.335, 1.335], transform=ax.transAxes, color=col, lw=1.8,
                        solid_capstyle="butt", clip_on=False)
            if c == 0:
                ax.set_ylabel("district of the drone", fontsize=6.8, labelpad=1)
                ax.text(-0.36, 0.5, f"{w} world", transform=ax.transAxes, rotation=90, ha="center", va="center",
                        fontsize=7.5, fontweight="bold")
            if r == 1:
                ax.set_xlabel("district of the site", fontsize=6.8, labelpad=1)
    cax = fig.add_axes([0.925, 0.5, 0.012, 0.3])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0.001, 0.003, 0.01, 0.03])
    cb.set_ticklabels(["0.1%", "0.3%", "1%", "3%"])
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.outline.set_linewidth(0.4)
    cb.set_label("share of all site assignments (log scale)", fontsize=6.5, labelpad=3)

    # i: within-district share by team size
    axi = fig.add_axes([0.085, 0.085, 0.225, 0.19])
    series = [("hierarchy", CHEAP, "coordinator, small models", PAL["coordinator"], "o"),
              ("hierarchy", [STRONG], "coordinator, Argon", PAL["frontier"], "o"),
              ("hierarchy2", CHEAP, "two-level coordinator", PAL["two-level"], "s"),
              ("roost-v1", CHEAP, "Mosaic (d)", PAL["mosaic"], "D"),
              ("bee", CHEAP, "bee", PAL["bee"], "^"),
              ("threshold2-v2", CHEAP, "fixed threshold", PAL["threshold"], "s")]
    note("")
    note("Within-district share of site assignments by team size (both worlds, seeds 0-2; inexpensive models pooled; "
         "with 8 drones there is one district):")
    note("")
    note("| design | " + " | ".join(f"{n} drones" for n in SIZES[1:]) + " |")
    note("|---|" + "---|" * len(SIZES[1:]))
    xs = {n: np.log2(n) for n in SIZES}
    for d, models, lab, col, mk in series:
        v = []
        for n in SIZES[1:]:
            eps = span_eps(models, WORLDS, n, d)
            v.append(float(np.mean([local_share(e) for e in eps])) if eps else np.nan)
        note(f"| {lab} | " + " | ".join("-" if not np.isfinite(x) else f"{x:.3f}" for x in v) + " |")
        X = np.array([xs[n] for n in SIZES[1:]])
        ok = np.isfinite(v)
        axi.plot(X[ok], np.array(v)[ok], color=col, marker=mk, ms=3.0, lw=1.5 if "Argon" in lab else 1.1,
                 mec="white", mew=0.4, label=lab)
    axi.set_xticks([xs[n] for n in SIZES[1:]])
    axi.set_xticklabels([str(n) for n in SIZES[1:]])
    axi.set_ylim(0.0, 1.04)
    axi.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axi.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    axi.grid(axis="y", color=GRID, lw=0.5)
    axi.set_xlabel("drones (one district per eight)")
    axi.set_ylabel("within the district")
    letter(axi, "i", "Staying local", y=1.16)
    axi.legend(loc="lower left", fontsize=5.8, handlelength=1.0, labelspacing=0.12, borderaxespad=0.1, ncol=2,
               columnspacing=0.5, handletextpad=0.4, bbox_to_anchor=(0.0, 0.0))

    # j: distance of site assignments with 128 drones (both worlds)
    axj = fig.add_axes([0.575, 0.085, 0.22, 0.19])
    rows = [("hierarchy", ["gemini-2.5-flash-lite"], "coordinator, Gemini 2.5 Flash-Lite", PAL["coordinator"]),
            ("hierarchy", ["gemini-3.1-flash-lite"], "coordinator, Gemini 3.1 Flash-Lite", PAL["coordinator"]),
            ("hierarchy", ["or/openai/gpt-oss-20b"], "coordinator, gpt-oss 20B", PAL["coordinator"]),
            ("hierarchy", [STRONG], "coordinator, Gemini 4 Argon", PAL["frontier"]),
            ("hierarchy2", CHEAP, "two-level coordinator", PAL["two-level"]),
            ("roost-v1", CHEAP, "Mosaic, network relay", PAL["mosaic"]),
            ("bee", CHEAP, "bee", PAL["bee"]),
            ("threshold2-v2", CHEAP, "fixed threshold", PAL["threshold"])]
    note("")
    note("With 128 drones, both worlds pooled: share of site assignments in the drone's district, in a neighbouring "
         "district (sharing a side or a corner) and two or more districts away:")
    note("")
    note("| design | episodes | within | neighbouring | two or more away |")
    note("|---|---|---|---|---|")
    for i, (d, models, lab, col) in enumerate(rows):
        eps = span_eps(models, WORLDS, 128, d)
        ds = np.mean([dist_shares(e, 4) for e in eps], axis=0)
        note(f"| {lab} | {len(eps)} | {ds[0]:.3f} | {ds[1]:.3f} | {ds[2]:.3f} |")
        left = 0.0
        for k, f in enumerate((1.0, 0.5, 0.22)):
            axj.barh(i, ds[k], left=left, height=0.72, color=tint(col, f), edgecolor="white", lw=0.6)
            left += ds[k]
        axj.text(1.02, i, pct(ds[0]), va="center", ha="left", fontsize=6.5, color=INK)
    axj.set_yticks(range(len(rows)))
    axj.set_yticklabels([r[2] for r in rows], fontsize=6.5)
    axj.invert_yaxis()
    axj.set_xlim(0, 1)
    axj.set_xticks([0, 0.5, 1])
    axj.set_xticklabels(["0", "50%", "100%"])
    axj.tick_params(axis="y", length=0, pad=2)
    axj.spines["left"].set_visible(False)
    axj.set_xlabel("site assignments, 128 drones")
    axj.text(-0.88, 1.16, "j", transform=axj.transAxes, fontsize=8, fontweight="bold", va="bottom")
    axj.text(-0.88, 1.16, "     How far drones are sent", transform=axj.transAxes, fontsize=7.5, fontweight="bold",
             va="bottom")
    axj.legend(handles=[Patch(fc=tint("#555555", f), ec="white", label=l)
                        for f, l in ((1.0, "same district"), (0.5, "neighbouring"), (0.22, "farther"))],
               loc="lower right", bbox_to_anchor=(1.0, 0.99), ncol=3, fontsize=6.5, handlelength=0.9,
               columnspacing=0.6, handletextpad=0.35, borderaxespad=0.15)

    # k: key to the district order
    axk = fig.add_axes([0.85, 0.085, 0.135, 0.18])
    qcol = ["#e9edf3", "#dde3ec", "#e9edf3", "#dde3ec"]
    for q in range(4):
        for c, r in HCELLS[4 * q:4 * q + 4]:
            axk.add_patch(Rectangle((c, r), 1, 1, fc=qcol[q], ec="white", lw=1.0))
    for c, r in HCELLS:
        axk.text(c + 0.06, r + 0.94, DNAME[r * 4 + c], ha="left", va="top", fontsize=6.5, color=MUTED)
    P = np.array(HCELLS) + np.array([0.78, 0.27])
    axk.plot(P[:, 0], P[:, 1], color=INK, lw=0.8, zorder=3)
    axk.plot(P[:, 0], P[:, 1], "o", color=INK, ms=1.6, zorder=4)
    axk.plot(P[0, 0], P[0, 1], "o", color=INK, ms=3.2, zorder=5)
    for (x, y, lab, ha, va) in ((1, -0.12, "SW", "center", "top"), (3, -0.12, "SE", "center", "top"),
                                (1, 4.12, "NW", "center", "bottom"), (3, 4.12, "NE", "center", "bottom")):
        axk.text(x, y, lab, ha=ha, va=va, fontsize=6.5, fontweight="bold", color=INK)
    axk.set_xlim(0, 4)
    axk.set_ylim(0, 4)
    axk.set_aspect("equal")
    axk.axis("off")
    axk.text(-0.05, 1.29, "k", transform=axk.transAxes, fontsize=8, fontweight="bold", va="bottom")
    axk.text(-0.05, 1.29, "     District order", transform=axk.transAxes, fontsize=7.5, fontweight="bold",
             va="bottom")
    save(fig, "districts")
    plt.close(fig)


QUAD = ["SW", "NW", "NE", "SE"]


# ============================================================================= 2. map snapshots (replayed)
SNAP_WORLD = "simple"
SNAP_TICK = 18                                      # state after 18 ticks: the first sortie (drones recharge ~21-29)
SNAP_MODEL = "gemini-2.5-flash-lite"
SNAP_DESIGNS = [("hierarchy", SNAP_MODEL, "coordinator", "Gemini 2.5 Flash-Lite", PAL["coordinator"]),
                ("hierarchy", STRONG, "coordinator", "Gemini 4 Argon", PAL["frontier"]),
                ("threshold2-v2", SNAP_MODEL, "fixed threshold", "Gemini 2.5 Flash-Lite", PAL["threshold"]),
                ("roost-v1", SNAP_MODEL, "Mosaic, network relay", "Gemini 2.5 Flash-Lite", PAL["mosaic"])]
ZOOM = (1, 1)                                       # lower-left (column, row) of the 2 x 2 block of inner districts
HOME_KINDS = ("return", "recharge", "wait", "reconnect", "idle")


def cache_client():
    from natureswarm.llm import LLMClient

    class CacheOnly(LLMClient):
        """Answers only from the call cache; a miss raises before any request could be built."""

        def __init__(self):
            super().__init__(api_key="cache-only", max_concurrency=32, cache_dir=str(ROOT / ".cache/llm"))

        def _read_cache(self, key):
            r = super()._read_cache(key)
            if r is None:
                raise LookupError("reply not in the call cache; this script makes no API calls")
            return r

        def _request(self, *a, **k):
            raise LookupError("request blocked")
    return CacheOnly()


def drone_state(m, d) -> dict:
    k = d.task["kind"] if d.task else None
    kind = "idle" if (d.idle or k is None) else k
    sid = d.task.get("sid") if (d.task and kind in ("site", "stage")) else None
    return {"pos": tuple(d.pos), "alive": d.alive, "kind": kind, "sid": sid, "dist": m.geo.district_of(d.pos)}


def replay_snapshot(world, n, design, model, seed, tick):
    """Replay a stored span episode from the cache (the span runner's engine and settings) and record the map after
    `tick` ticks and drone counts after every tick. Raises if the replay differs from the stored episode in any
    recorded field or makes an uncached call."""
    import nc_span_run as SR
    from natureswarm.rescueenv import span as RS
    from natureswarm.rescueenv.world import BURN, R
    stored = span_ep(model, world, n, design, seed)
    st = SR.engine_settings("rescue", model)
    eng = SR.SpanEngine(cache_client(), model, temperature=0.7, base_seed=seed, policy=None, **st)
    m = RS.make(world, n, design, eng, seed)
    snap = {"series": []}
    orig = m.step

    def step(t):
        orig(t)
        G = m.geo
        ds = [drone_state(m, d) for d in m.drones]
        live = [x for x in ds if x["alive"]]
        to_site = [x for x in live if x["sid"] is not None]
        far = sum(1 for x in to_site if G.district_of(m.sites[x["sid"]].pos) != x["dist"])
        snap["series"].append({"local": len(to_site) - far, "far": far,
                               "search": sum(1 for x in live if x["kind"] == "search"),
                               "home": sum(1 for x in live if x["kind"] in HOME_KINDS)})
        if t == tick - 1:
            sites = []
            for s in m.sites:
                nw, kt = m.waiting(s)
                sites.append({"pos": tuple(s.pos), "appears": s.appears,
                              "states": [m.victims[v].state for v in s.victims], "need": nw + 2 * kt,
                              "dist": G.district_of(s.pos)})
            ign = m.ign
            snap.update({"t": t, "drones": ds, "sites": sites, "rubble": m.rubble.copy(),
                         "burning": (ign <= t) & (ign + BURN > t), "burnt": ign + BURN <= t, "R": R,
                         "bases": list(G.bases), "W": G.W, "H": G.H, "cols": G.cols, "rows": G.rows,
                         "rescued": sum(1 for v in m.victims if v.state == "rescued"),
                         "dead": sum(1 for v in m.victims if v.state == "dead"), "victims": len(m.victims)})
    m.step = step
    res = json.loads(json.dumps(m.run(), default=str))
    for k in ("score", "curve", "rescue_ticks", "trace", "choices", "span"):
        if res[k] != stored["result"][k]:
            raise RuntimeError(f"replay of {span_file(model, world, n, design, seed)} differs in {k}")
    if len(eng.rec.rows) != len(stored["calls"]) or eng.rec.api_calls:
        raise RuntimeError("replay made a different number of calls or an uncached call")
    snap["score"] = res["score"]
    snap["calls"] = len(eng.rec.rows)
    return snap


def pick_seed(scores: dict) -> tuple:
    """The seed whose scores lie closest to each design's mean over seeds (smallest summed absolute deviation), the rule
    of the case studies (scripts/nc_case_studies.py)."""
    seeds = sorted(set.intersection(*[set(v) for v in scores.values()]))
    means = {o: np.mean([v[s] for s in seeds]) for o, v in scores.items()}
    dev = {s: sum(abs(scores[o][s] - means[o]) for o in scores) for s in seeds}
    return min(seeds, key=lambda s: (round(dev[s], 9), s)), means, dev


MAPC = {"ground": "#f8f7f3", "rubble": "#ebe8e1", "burnt": "#a39a92", "fire": "#e4572e", "grid": "#aaa69d",
        "search": "#8f99a3", "cleared": "#8fcf98"}


def draw_map(ax, S, col, lim=None, big=False):
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap
    R, t = S["R"], S["t"]
    img = np.zeros((S["W"], S["H"]))
    img[S["rubble"]] = 1
    img[S["burnt"]] = 2
    img[S["burning"]] = 3
    cmap = ListedColormap([MAPC["ground"], MAPC["rubble"], MAPC["burnt"], MAPC["fire"]])
    ext = (-R - 0.5, S["W"] - R - 0.5, -R - 0.5, S["H"] - R - 0.5)
    ax.imshow(img.T, origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=3, interpolation="nearest", zorder=0)
    for c in range(1, S["cols"]):
        ax.axvline(35 * c - R - 0.5, color=MAPC["grid"], lw=0.6 if big else 0.45, zorder=1)
    for r in range(1, S["rows"]):
        ax.axhline(35 * r - R - 0.5, color=MAPC["grid"], lw=0.6 if big else 0.45, zorder=1)
    for bx, by in S["bases"]:
        ax.plot(bx, by, marker="s", ms=3.6 if big else 2.2, color=INK, mec="white", mew=0.35, zorder=8)
    sites, drones = S["sites"], S["drones"]
    loc, far = [], []
    for d in drones:
        if d["alive"] and d["sid"] is not None:
            s = sites[d["sid"]]
            (far if s["dist"] != d["dist"] else loc).append([d["pos"], s["pos"]])
    ax.add_collection(LineCollection(loc, colors=[tint(col, 0.8)], linewidths=0.9 if big else 0.55, zorder=3))
    ax.add_collection(LineCollection(far, colors=[INK], linewidths=0.8 if big else 0.5, zorder=4, alpha=0.85))
    ms = 1.0 if not big else 1.9
    for s in sites:
        if s["appears"] > t:
            continue
        nw = s["states"].count("waiting")
        if nw:
            ax.plot(*s["pos"], marker="o", ms=ms * (1.4 + 0.55 * nw), mfc="white", mec=INK, mew=0.45 if big else 0.35,
                    zorder=6)
        elif s["states"].count("rescued"):
            ax.plot(*s["pos"], marker="o", ms=ms * 1.3, mfc=MAPC["cleared"], mec="none", zorder=5)
        elif s["states"].count("dead"):
            ax.plot(*s["pos"], marker="x", ms=ms * 1.9, mec=INK, mew=0.55 if big else 0.4, zorder=6)
    for d in drones:
        if not d["alive"]:
            continue
        if d["sid"] is not None:
            fc, ec, z, sz = col, "white", 7, (3.0 if big else 1.9)
        elif d["kind"] in HOME_KINDS:
            fc, ec, z, sz = "white", "#6b6b6b", 7, (2.6 if big else 1.6)
        else:
            fc, ec, z, sz = MAPC["search"], "white", 7, (2.6 if big else 1.6)
        ax.plot(*d["pos"], marker="o", ms=sz, mfc=fc, mec=ec, mew=0.35 if big else 0.25, zorder=z)
    if lim:
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[2], lim[3])
    else:
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.5)
        sp.set_color("#9a9a9a")


def snap_stats(S) -> dict:
    drones, sites, t = S["drones"], S["sites"], S["t"]
    to_site = [d for d in drones if d["alive"] and d["sid"] is not None]
    far = [d for d in to_site if sites[d["sid"]]["dist"] != d["dist"]]
    by = {}
    for d in to_site:
        by[d["sid"]] = by.get(d["sid"], 0) + 1
    return {"alive": sum(d["alive"] for d in drones), "to_site": len(to_site), "far": len(far),
            "excess": sum(max(0, k - sites[sid]["need"]) for sid, k in by.items()),
            "search": sum(1 for d in drones if d["alive"] and d["kind"] == "search"),
            "home": sum(1 for d in drones if d["alive"] and d["kind"] in HOME_KINDS),
            "sites_waiting": sum(1 for s in sites if s["appears"] <= t and "waiting" in s["states"]),
            "sites_waiting_untasked": sum(1 for i, s in enumerate(sites) if s["appears"] <= t
                                          and "waiting" in s["states"] and i not in by)}


def fig_snapshot():
    plt = style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    world, n = SNAP_WORLD, 128
    labs = [f"{lab}, {sub}" for _, _, lab, sub, _ in SNAP_DESIGNS]
    scores = {lb: {s: span_ep(m, world, n, d, s)["result"]["score"] for s in SEEDS}
              for (d, m, _, _, _), lb in zip(SNAP_DESIGNS, labs)}
    seed, means, dev = pick_seed(scores)
    note("")
    note("### Map snapshots of one 128-drone episode (supp_vis_snapshot)")
    note("")
    note(f"The {world} world with 128 drones in 16 districts; the coordinator and the decentralized designs with "
         f"{MLABEL[SNAP_MODEL]}, and the coordinator with Gemini 4 Argon. Seed rule (as in the case studies): the seed "
         "whose fractions rescued lie closest to each design's mean over seeds 0-2 (smallest summed absolute deviation). "
         "Scores per seed: " + "; ".join(f"{o} " + ", ".join(f"s{s} {v:.3f}" for s, v in sorted(sc.items()))
                                          + f" (mean {means[o]:.3f})" for o, sc in scores.items())
         + ". Summed deviation: " + ", ".join(f"s{s} {v:.3f}" for s, v in sorted(dev.items())) + f". Chosen seed: {seed}.")
    snaps = {lb: replay_snapshot(world, n, d, m, seed, SNAP_TICK) for (d, m, _, _, _), lb in zip(SNAP_DESIGNS, labs)}
    note("")
    note("Each episode was replayed from the call cache (no request was made) and reproduced its stored score, rescue "
         "curve, drone trace, choices and mechanism log exactly. The snapshot shows the state after "
         f"{SNAP_TICK} ticks, during the first sortie: with a 30-tick battery most drones fly back to recharge from "
         "about tick 21, and after 30 ticks most of them are at the bases. Drones at a site: flying to or working at "
         "a victim site; in another district: the site lies in another district than the one the drone is in at that "
         "moment; beyond what their site can use: drones at a site in excess of its normal victims waiting plus two "
         "per trapped victim waiting.")
    note("")
    note(f"| design | fraction rescued at the end | calls | rescued after {SNAP_TICK} ticks | lost to fire | drones at a "
         "site | of them in another district | beyond what their site can use | searching | returning, recharging or "
         "idle | sites with victims waiting | of them with no drone |")
    note("|---|---|---|---|---|---|---|---|---|---|---|---|")
    fig = plt.figure(figsize=(W, 6.75))
    gs = fig.add_gridspec(2, 4, left=0.01, right=0.99, top=0.905, bottom=0.42, wspace=0.05, hspace=0.3)
    zx, zy = 35 * ZOOM[0] - 17 - 0.5, 35 * ZOOM[1] - 17 - 0.5
    zlim = (zx, zx + 70, zy, zy + 70)
    for c, ((d, m, lab, sub, col), lb) in enumerate(zip(SNAP_DESIGNS, labs)):
        S = snaps[lb]
        st = snap_stats(S)
        note(f"| {lb} | {S['score']:.3f} | {S['calls']} | {S['rescued']} of {S['victims']} | {S['dead']} | "
             f"{st['to_site']} | {st['far']} | {st['excess']} | {st['search']} | {st['home']} | {st['sites_waiting']} "
             f"| {st['sites_waiting_untasked']} |")
        ax = fig.add_subplot(gs[0, c])
        draw_map(ax, S, col)
        ax.add_patch(Rectangle((zlim[0], zlim[2]), 70, 70, fill=False, ec=INK, lw=0.7, ls=(0, (2.5, 1.5)), zorder=9))
        ax.text(0.0, 1.13, lab, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.4, fontweight="bold")
        ax.text(0.0, 1.03, sub, transform=ax.transAxes, ha="left", va="bottom", fontsize=6.6, color=MUTED)
        ax.plot([0.0, 1.0], [1.25, 1.25], transform=ax.transAxes, color=col, lw=1.8, solid_capstyle="butt",
                clip_on=False)
        ax.text(1.0, 1.03, "abcd"[c], transform=ax.transAxes, ha="right", va="bottom", fontsize=8, fontweight="bold")
        ax.text(0.5, -0.02, f"{S['rescued']} of {S['victims']} victims rescued so far", transform=ax.transAxes,
                ha="center", va="top", fontsize=6.5)
        az = fig.add_subplot(gs[1, c])
        draw_map(az, S, col, lim=zlim, big=True)
        az.text(0.0, 1.02, "four inner districts", transform=az.transAxes, fontsize=6.5, va="bottom", color=MUTED)
        az.text(1.0, 1.02, "efgh"[c], transform=az.transAxes, ha="right", va="bottom", fontsize=8, fontweight="bold")
        az.text(0.5, -0.025, f"{st['to_site']} drones at sites\n{st['far']} of them in another district\n"
                             f"{st['excess']} beyond what their sites can use",
                transform=az.transAxes, ha="center", va="top", fontsize=6.5, linespacing=1.25)
    hs = [Patch(fc=MAPC["rubble"], label="rubble"), Patch(fc=MAPC["fire"], label="fire"),
          Patch(fc=MAPC["burnt"], label="burnt out"),
          Line2D([], [], ls="none", marker="s", ms=3.6, color=INK, mec="white", label="base"),
          Line2D([], [], ls="none", marker="o", ms=4.6, mfc="white", mec=INK, mew=0.5,
                 label="victims waiting (size: number)"),
          Line2D([], [], ls="none", marker="o", ms=3.0, mfc=MAPC["cleared"], mec="none", label="site cleared"),
          Line2D([], [], ls="none", marker="x", ms=3.6, mec=INK, mew=0.6, label="victims lost to fire"),
          Line2D([], [], ls="none", marker="o", ms=3.8, mfc="#777777", mec="white", mew=0.4,
                 label="drone flying to or at a site (design colour)"),
          Line2D([], [], ls="none", marker="o", ms=3.4, mfc=MAPC["search"], mec="white", mew=0.4,
                 label="drone searching"),
          Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec="#6b6b6b", mew=0.5,
                 label="drone returning or recharging"),
          Line2D([], [], color=tint("#777777", 0.8), lw=1.1, label="line to its site, same district (design colour)"),
          Line2D([], [], color=INK, lw=1.1, label="line to its site, another district")]
    fig.legend(handles=hs, loc="center", bbox_to_anchor=(0.5, 0.297), ncol=4, fontsize=6.5, handlelength=1.5,
               columnspacing=1.3, labelspacing=0.35)
    # i, j: drones at sites over the episode
    axi = fig.add_axes([0.075, 0.055, 0.39, 0.125])
    axj = fig.add_axes([0.595, 0.055, 0.39, 0.125])
    T = np.arange(1, 61)
    note("")
    note("Drones at a site after each tick (same episodes): in the drone's own district / in another district, mean over "
         "ticks 1-60 and the largest count: " + "; ".join(
             f"{lb} {np.mean([x['local'] for x in snaps[lb]['series']]):.1f} / "
             f"{np.mean([x['far'] for x in snaps[lb]['series']]):.1f} (largest {max(x['far'] for x in snaps[lb]['series'])} "
             f"in another district, after tick {1 + int(np.argmax([x['far'] for x in snaps[lb]['series']]))})"
             for lb in labs) + ".")
    note("")
    note("Ticks after which more than half of the 128 drones were returning, recharging or idle: " + "; ".join(
        f"{lb} " + ", ".join(str(i + 1) for i, x in enumerate(snaps[lb]["series"]) if x["home"] > 64) for lb in labs)
        + ".")
    for (d, m, lab, sub, col), lb in zip(SNAP_DESIGNS, labs):
        ser = snaps[lb]["series"]
        lw = 1.5 if "Argon" in sub else 1.2
        axi.plot(T, [x["local"] for x in ser], color=col, lw=lw,
                 label=lb if lab == "coordinator" else lab.replace(", network relay", ""))
        axj.plot(T, [x["far"] for x in ser], color=col, lw=lw)
    for ax, lt, tt in ((axi, "i", "Drones at a site in their own district"),
                       (axj, "j", "Drones at a site in another district")):
        ax.axvline(SNAP_TICK, color=MUTED, lw=0.7, ls=(0, (2.5, 1.5)), zorder=0)
        ax.text(SNAP_TICK + 0.6, 1.0, "snapshot", transform=ax.get_xaxis_transform(), fontsize=6.5, color=MUTED,
                va="top")
        ax.set_xlim(1, 60)
        ax.set_ylim(0, 100)
        ax.set_xticks([1, 10, 20, 30, 40, 50, 60])
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_xlabel("tick")
        ax.set_ylabel("drones of 128")
        letter(ax, lt, tt, y=1.07)
    h, l_ = axi.get_legend_handles_labels()
    fig.legend(h, l_, loc="center", bbox_to_anchor=(0.5, 0.228), ncol=4, fontsize=6.5, handlelength=1.8,
               columnspacing=1.6)
    save(fig, "snapshot")
    plt.close(fig)
    return seed


# ============================================================================= 3. evolution: gene trajectories
def line_history(path: Path) -> list:
    return json.loads(path.read_text())


def gene_shares(gen: dict) -> dict:
    pop = gen["population"]
    n = len(pop)
    mos = [p for p in pop if p["family"] == "mosaic"]
    return {"central": sum(bool(p["central"]) for p in pop) / n, "mosaic": len(mos) / n,
            "contact": sum(p["genome"]["mos_relay"] == "contact" for p in mos) / n,
            "fade": sum(p["genome"]["mos_fade"] > 0 for p in mos) / n,
            "n_central": sum(bool(p["central"]) for p in pop), "n_coord": sum(p["family"] == "coordinator" for p in pop),
            "n_two": sum(p["family"] == "two-level" for p in pop),
            "n_mosaic": len(mos), "n_contact": sum(p["genome"]["mos_relay"] == "contact" for p in mos),
            "n_fade": sum(p["genome"]["mos_fade"] > 0 for p in mos), "n": n}


def fig_genes():
    plt = style()
    from matplotlib.patches import Patch
    conds = [("R0", "gemini-2.5-flash-lite", [0, 1], "8 drones, benign", "Gemini 2.5 Flash-Lite"),
             ("R1", "gemini-2.5-flash-lite", [0, 1], "64 drones", "Gemini 2.5 Flash-Lite"),
             ("R1", "gemini-3.1-flash-lite", [2], "64 drones", "Gemini 3.1 Flash-Lite"),
             ("R2", "gemini-2.5-flash-lite", [0, 1], "8 drones, base failure", "Gemini 2.5 Flash-Lite")]
    hist = {}
    for R, m, lines, _, _ in conds:
        for ln in lines:
            p = (EVO_B if m == "gemini-3.1-flash-lite" else EVO) / "evolve" / m / R / f"line{ln}.json"
            hist[(R, m, ln)] = [gene_shares(g) for g in line_history(p)]
    note("")
    note("### Evolution: gene trajectories (supp_vis_genes)")
    note("")
    note("Population histories of the evolution study (experiments/nc/evo_regimes/evolve, Gemini 2.5 Flash-Lite, lines 0 "
         "and 1 in each regime) and of check B (experiments/nc/strong_checks/evo/evolve, Gemini 3.1 Flash-Lite, line 2 "
         "in R1). Ten genomes per generation. Contact relay and fading reports (fade 10 or 20 ticks) are genes of the "
         "Mosaic family. Counts per generation 0-4 (central / Mosaic / Mosaic with contact relay / Mosaic with fading "
         "reports):")
    note("")
    note("| regime | model | line | g0 | g1 | g2 | g3 | g4 |")
    note("|---|---|---|---|---|---|---|---|")
    for (R, m, ln), H in hist.items():
        note(f"| {R} | {MLABEL[m]} | {ln} | " + " | ".join(
            f"{h['n_central']} / {h['n_mosaic']} / {h['n_contact']} / {h['n_fade']}" for h in H) + " |")
    note("")
    note("Final generation, lines pooled: Mosaic genomes that carry contact relay: " + "; ".join(
        f"{R} {MLABEL[m]} {sum(hist[(R, m, ln)][-1]['n_contact'] for ln in lines)} of "
        f"{sum(hist[(R, m, ln)][-1]['n_mosaic'] for ln in lines)}" for R, m, lines, _, _ in conds) + "; that carry "
        "fading reports: " + "; ".join(
        f"{R} {MLABEL[m]} {sum(hist[(R, m, ln)][-1]['n_fade'] for ln in lines)} of "
        f"{sum(hist[(R, m, ln)][-1]['n_mosaic'] for ln in lines)}" for R, m, lines, _, _ in conds) + ".")
    rows = [("central", "central genomes"), ("contact", "Mosaic,\ncontact relay"),
            ("fade", "Mosaic,\nfading reports")]
    fig = plt.figure(figsize=(W, 3.95))
    gs = fig.add_gridspec(3, 4, left=0.1, right=0.985, top=0.805, bottom=0.105, wspace=0.1, hspace=0.36)
    G = np.arange(5)
    light = tint(PAL["mosaic"], 0.3)
    for c, (R, m, lines, lab, mlab) in enumerate(conds):
        for r, (key, ylab) in enumerate(rows):
            ax = fig.add_subplot(gs[r, c])
            wid = 0.36 if len(lines) > 1 else 0.5
            offs = [-0.2, 0.2] if len(lines) > 1 else [0.0]
            for ln, off in zip(lines, offs):
                H = hist[(R, m, ln)]
                if key == "central":
                    a = np.array([h["n_coord"] for h in H])
                    b = np.array([h["n_two"] for h in H])
                    ax.bar(G + off, a, wid, color=PAL["coordinator"], edgecolor="white", lw=0.5)
                    ax.bar(G + off, b, wid, bottom=a, color=PAL["two-level"], edgecolor="white", lw=0.5)
                else:
                    tot = np.array([h["n_mosaic"] for h in H])
                    k = np.array([h[f"n_{key}"] for h in H])
                    ax.bar(G + off, k, wid, color=PAL["mosaic"], edgecolor="white", lw=0.5)
                    ax.bar(G + off, tot - k, wid, bottom=k, color=light, edgecolor="white", lw=0.5)
                if len(lines) > 1 and r == 0 and c == 0:
                    for g in (0,):
                        ax.text(g + off, 5.25, f"{ln}", ha="center", va="bottom", fontsize=6.5, color=MUTED)
            ax.set_ylim(0, 10.5)
            ax.set_xlim(-0.55, 4.55)
            ax.set_xticks(G)
            ax.set_yticks([0, 5, 10])
            ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(axis="x", length=0)
            if c == 0:
                ax.set_ylabel(ylab, fontsize=6.8, labelpad=3)
            else:
                ax.set_yticklabels([])
            if r < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("generation")
            if r == 0:
                ax.set_title(f"{R}: {lab}\n{mlab}", loc="left", fontsize=7.0, fontweight="bold", pad=13,
                             linespacing=1.15)
            letter(ax, "abcdefghijkl"[r * 4 + c], x=-0.02, y=1.02)
            fin = [hist[(R, m, ln)][-1] for ln in lines]
            if key == "central":
                txt = f"final: {sum(f['n_central'] for f in fin)} of {sum(f['n'] for f in fin)}"
            else:
                txt = f"final: {sum(f[f'n_{key}'] for f in fin)} of {sum(f['n_mosaic'] for f in fin)} Mosaic"
            ax.text(1.0, 1.02, txt, transform=ax.transAxes, fontsize=6.5, va="bottom", ha="right", color=MUTED)
    hs = [Patch(fc=PAL["coordinator"], label="coordinator"), Patch(fc=PAL["two-level"], label="two-level coordinator"),
          Patch(fc=PAL["mosaic"], label="Mosaic genome with the gene"), Patch(fc=light, label="Mosaic genome without it")]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.093, 1.005), ncol=4, fontsize=6.5, handlelength=1.2,
               columnspacing=1.4)
    fig.text(0.1, 0.94, "Paired bars: evolutionary line 0 (left) and line 1 (right). With Gemini 3.1 Flash-Lite one line "
             "(line 2) ran in R1.", ha="left", va="top", fontsize=6.5, color=MUTED)
    fig.text(0.012, 0.47, "genomes (of ten per line and generation)", rotation=90, va="center", ha="left", fontsize=7)
    save(fig, "genes")
    plt.close(fig)


# ============================================================================= 4. rescues over time with the base down
BF_DESIGNS = [("coordinator", "coordinator", PAL["coordinator"], "o"), ("mosaic", "Mosaic", PAL["mosaic"], "D"),
              ("threshold2", "fixed threshold", PAL["threshold"], "s"), ("bee", "bee", PAL["bee"], "^")]
SILENT = (15, 44)                                   # rescue-basefail: the base station is down from tick 15 to tick 44


def evo_curve(model, regime, name, seed):
    from natureswarm.rescueenv import evo_regimes as E
    p = EVO / "episodes" / model / regime / E.NAMED_KEY[name] / f"s{seed}.json"
    r = json.loads(p.read_text())["result"]
    return np.array(r["curve"], float), r["victims"]


def fig_basefail():
    plt = style()
    from natureswarm.rescueenv import evo_regimes as E
    models = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
    seeds = E.HELDOUT_SEEDS["R2"]
    assert seeds == E.HELDOUT_SEEDS["R0"]
    C = {}
    for m in models:
        for R in ("R0", "R2"):
            for name, *_ in BF_DESIGNS:
                C[(m, R, name)] = np.array([evo_curve(m, R, name, s)[0] for s in seeds])
    note("")
    note("### Rescues over time when the base fails (supp_vis_basefail)")
    note("")
    note("Held-out episodes of the evolution study (experiments/nc/evo_regimes/episodes): R0 is rescue-clustered and R2 "
         "rescue-basefail (the base station relays, stores and posts nothing from tick 15 to tick 44), both with 8 "
         f"drones on the same world for each seed; seeds {seeds[0]}-{seeds[-1]}; named designs (coordinator, Mosaic = "
         "roost-v1, fixed threshold = threshold2-v2, bee). Fraction of the victims rescued by the end of tick 14 "
         "(before the window), rescued during ticks 15-44 and during ticks 45-59, and at the end; mean over seeds. "
         "Base failure minus reference: paired by seed, 95% bootstrap interval over seeds.")
    same = tot = 0
    for m in models:
        for name, *_ in BF_DESIGNS:
            for sd in seeds:
                ch = []
                for R in ("R0", "R2"):
                    p_ = EVO / "episodes" / m / R / E.NAMED_KEY[name] / f"s{sd}.json"
                    ch.append([c for c in json.loads(p_.read_text())["result"]["choices"] if c[0] < SILENT[0]])
                same += ch[0] == ch[1]
                tot += 1
    note(f"Every decision before tick {SILENT[0]} was the same in the two missions in {same} of {tot} pairs of "
         "episodes (same model, design and seed), so the curves part only when the base falls silent.")
    note("")
    note("| model | design | mission | rescued by tick 14 | rescued in ticks 15-44 | rescued in ticks 45-59 | rescued "
         "at the end |")
    note("|---|---|---|---|---|---|---|")
    stats = {}
    for m in models:
        for name, lab, *_ in BF_DESIGNS:
            for R in ("R0", "R2"):
                X = C[(m, R, name)]
                a, b, e = X[:, SILENT[0] - 1], X[:, SILENT[1]], X[:, -1]
                stats[(m, name, R)] = (a.mean(), (b - a).mean(), (e - b).mean(), e.mean())
                note(f"| {MLABEL[m]} | {lab} | {'reference (R0)' if R == 'R0' else 'base failure (R2)'} | "
                     f"{a.mean():.3f} | {(b - a).mean():.3f} | {(e - b).mean():.3f} | {e.mean():.3f} |")
    note("")
    note("| model | design | base failure minus reference: rescued in ticks 15-44 [95% CI] | at the end [95% CI] |")
    note("|---|---|---|---|")
    for m in models:
        for name, lab, *_ in BF_DESIGNS:
            X0, X2 = C[(m, "R0", name)], C[(m, "R2", name)]
            w0 = X0[:, SILENT[1]] - X0[:, SILENT[0] - 1]
            w2 = X2[:, SILENT[1]] - X2[:, SILENT[0] - 1]
            dw = boot_ci(w2 - w0)
            de = boot_ci(X2[:, -1] - X0[:, -1])
            note(f"| {MLABEL[m]} | {lab} | {dw[0]:+.3f} [{dw[1]:+.3f}, {dw[2]:+.3f}] | "
                 f"{de[0]:+.3f} [{de[1]:+.3f}, {de[2]:+.3f}] |")
    fig = plt.figure(figsize=(W, 3.9))
    gs = fig.add_gridspec(2, 3, left=0.085, right=0.985, top=0.865, bottom=0.11, wspace=0.36, hspace=0.42,
                          width_ratios=[1, 1, 1.0])
    T = np.arange(60)
    for r, m in enumerate(models):
        axs = [fig.add_subplot(gs[r, k]) for k in range(3)]
        for k, ax in enumerate(axs):
            if k >= 1:
                ax.axvspan(SILENT[0] - 0.5, SILENT[1] + 0.5, color="#ebe8e2", lw=0, zorder=0)
            else:
                for x in SILENT:
                    ax.axvline(x + (0.5 if x == SILENT[1] else -0.5), color=FAINT, lw=0.5, ls=":", zorder=0)
            ax.set_xlim(0, 59)
            ax.set_xticks([0, 15, 30, 45, 59])
            ax.grid(axis="y", color=GRID, lw=0.5)
            if r == 1:
                ax.set_xlabel("tick")
        for name, lab, col, mk in BF_DESIGNS:
            for k, R in ((0, "R0"), (1, "R2")):
                X = C[(m, R, name)]
                axs[k].plot(T, X.mean(axis=0), color=col, lw=1.3, label=lab, zorder=3)
            D = C[(m, "R2", name)] - C[(m, "R0", name)]
            lo, hi = [], []
            for t in T:
                _, l_, h_ = boot_ci(D[:, t], B=2000, seed=t)
                lo.append(l_)
                hi.append(h_)
            axs[2].fill_between(T, lo, hi, color=col, alpha=0.10, lw=0, zorder=1)
            axs[2].plot(T, D.mean(axis=0), color=col, lw=1.3, zorder=3)
        for k in (0, 1):
            axs[k].set_ylim(0, 1)
            axs[k].set_yticks([0, 0.25, 0.5, 0.75, 1])
            axs[k].set_yticklabels(["0", "", "0.5", "", "1"])
        axs[0].set_ylabel(f"{MLABEL[m]}\nfraction rescued", fontsize=7)
        axs[2].axhline(0, color=MUTED, lw=0.6, zorder=2)
        axs[2].set_ylim(-0.42, 0.18)
        axs[2].set_ylabel("difference in\nfraction rescued", fontsize=6.8)
        t1 = "Reference mission" if r == 0 else ""
        t2 = "Base station fails" if r == 0 else ""
        t3 = "Change from the reference" if r == 0 else ""
        letter(axs[0], "ad"[r], t1, y=1.04)
        letter(axs[1], "be"[r], t2, y=1.04)
        letter(axs[2], "cf"[r], t3, y=1.04)
        axs[1].text((SILENT[0] + SILENT[1]) / 2, 0.06, "base silent", ha="center", va="bottom", fontsize=6.5,
                    color=MUTED)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=col, lw=1.6, label=lab) for _, lab, col, _ in BF_DESIGNS]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=4, fontsize=6.6, handlelength=2.0,
               columnspacing=1.6)
    # v36 (figure clarity): the marks that only the legend named (shading, dotted lines, bands), named once here
    fig.text(0.53, 0.948, "Lines, means over seeds; shaded, ticks 15 to 44 when the base is silent (dotted lines "
             "mark them in a and d); bands in c and f, 95% CI over seeds",
             ha="center", va="top", fontsize=6.3, color=MUTED)
    save(fig, "basefail")
    plt.close(fig)


# ============================================================================= 5. what each agent reads
def episode_tokens(rec: dict, role: str) -> float:
    C = rec.get("calls") or []
    if role == "drone":
        v = [c[3] for c in C if c[2] >= 0]
    elif role == "coord":
        v = [c[3] for c in C if c[2] == -1]
    elif role == "group":
        v = [c[3] for c in C if c[2] <= -2]
    elif role == "router":
        v = [c[3] for c in C if c[2] >= 0] or [c[3] for c in C if c[2] == -1]
    else:
        raise ValueError(role)
    return float(np.mean(v)) if v else np.nan


def exponent(rows: list) -> tuple:
    """rows: (series, n, value). Mean over series of the least-squares slope of log value on log n, with a 95%
    bootstrap interval over series."""
    ser = {}
    for s, n, v in rows:
        if np.isfinite(v) and v > 0:
            ser.setdefault(s, []).append((n, v))
    b = [np.polyfit(np.log([x[0] for x in pts]), np.log([x[1] for x in pts]), 1)[0]
         for pts in ser.values() if len({x[0] for x in pts}) >= 3]
    return boot_ci(b) + (len(b),)


def fig_reading():
    plt = style()
    specs = [("solitary", CHEAP, "drone", "solitary", PAL["solitary"], "o", "-"),
             ("bee", CHEAP, "drone", "bee", PAL["bee"], "^", "-"),
             ("threshold2-v2", CHEAP, "drone", "fixed threshold", PAL["threshold"], "s", "-"),
             ("hierarchy2", CHEAP, "group", "two-level, group coordinator", PAL["two-level"], "s", "-"),
             ("hierarchy2", CHEAP, "coord", "two-level, top coordinator", PAL["two-level"], "s", (0, (3, 1.5))),
             ("roost-v1", CHEAP, "drone", "Mosaic, network relay", PAL["mosaic"], "D", "-"),
             ("router-v2", CHEAP, "router", "behaviour router", PAL["router"], "v", (0, (3, 1.5))),
             ("hierarchy", CHEAP, "coord", "coordinator, smaller models", PAL["coordinator"], "o", "-"),
             ("hierarchy", [STRONG], "coord", "coordinator, Gemini 4 Argon", PAL["frontier"], "o", "-")]
    note("")
    note("### What each agent reads (supp_vis_reading)")
    note("")
    note("Input tokens per call of the agents that decide (drones; the coordinator; the two-level coordinator's group "
         "coordinators and its top coordinator; the behaviour router's coordinator below 64 drones and its drones from "
         "64) and input tokens per episode (all calls), by team size; span study (both worlds, three inexpensive models, seeds "
         "0-2) and check A (Gemini 4 Argon, both worlds, seeds 0-2, 8, 32, 64 and 128 drones). Exponent: mean over "
         "series (world, model, seed) of the slope of log tokens on log N, 95% bootstrap interval over series.")
    note("")
    note("| agent | " + " | ".join(f"{n}" for n in SIZES) + " | exponent per call [95% CI] | input tokens per episode, "
         "8 / 128 drones | exponent per episode |")
    note("|---|" + "---|" * len(SIZES) + "---|---|---|")
    fig = plt.figure(figsize=(W, 2.85))
    axa = fig.add_axes([0.075, 0.15, 0.3, 0.73])
    axb = fig.add_axes([0.455, 0.15, 0.2, 0.73])
    res = {}
    for d, models, role, lab, col, mk, ls in specs:
        per, tot, rows_c, rows_t = [], [], [], []
        for n in SIZES:
            eps = []
            for mm in models:
                for w in WORLDS:
                    for s in SEEDS:
                        r = span_ep(mm, w, n, d, s)
                        if r is not None:
                            eps.append(((w, mm, s), r))
            vals = [episode_tokens(r, role) for _, r in eps]
            tt = [float(r["llm"]["prompt_tokens"]) for _, r in eps]
            per.append(np.nanmean(vals) if eps else np.nan)
            tot.append(np.mean(tt) if eps else np.nan)
            rows_c += [(k, n, v) for (k, _), v in zip(eps, vals)]
            rows_t += [(k, n, v) for (k, _), v in zip(eps, tt)]
        ec, et = exponent(rows_c), exponent(rows_t)
        res[lab] = (per, tot, ec, et)
        note(f"| {lab} | " + " | ".join("-" if not np.isfinite(v) else f"{v:.0f}" for v in per)
             + f" | {ec[0]:+.3f} [{ec[1]:+.3f}, {ec[2]:+.3f}] | "
             + f"{tot[0]:,.0f} / {tot[-1]:,.0f} | {et[0]:+.3f} |")
        ok = np.isfinite(per)
        X = np.array(SIZES)[ok]
        big = "coordinator" in lab and "two-level" not in lab
        axa.plot(X, np.array(per)[ok], color=col, ls=ls, marker=mk, ms=3.3 if not big else 3.8,
                 lw=1.6 if "Argon" in lab else 1.15, mec="white", mew=0.4, label=f"{lab}  ({ec[0]:.2f})", zorder=3)
        if role != "coord" or d != "hierarchy2":          # the two-level coordinator's episode total is drawn once
            axb.plot(X, np.array(tot)[ok], color=col, ls=ls, marker=mk, ms=3.3 if not big else 3.8,
                     lw=1.6 if "Argon" in lab else 1.15, mec="white", mew=0.4, zorder=3)
    note("")
    note("Per episode, both two-level rows give the input tokens of the whole two-level team (group coordinators and "
         "top coordinator).")
    for ax in (axa, axb):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(SIZES)
        ax.set_xticklabels([str(n) for n in SIZES])
        ax.minorticks_off()
        ax.set_xlim(7, 146)
        ax.grid(color=GRID, lw=0.5, which="major")
        ax.set_xlabel("drones (area grows with the team)")
    axa.set_ylim(250, 22000)
    axa.set_yticks([300, 1000, 3000, 10000])
    axa.set_yticklabels(["300", "1k", "3k", "10k"])
    axa.set_ylabel("input tokens per call")
    letter(axa, "a", "What one agent reads in one call", y=1.04)
    axb.set_ylim(1.5e4, 1.2e7)
    axb.set_yticks([1e5, 1e6, 1e7])
    axb.set_yticklabels(["0.1M", "1M", "10M"])
    axb.set_ylabel("input tokens per episode")
    letter(axb, "b", "What the team reads in one episode", y=1.04)
    h, l_ = axa.get_legend_handles_labels()
    fig.legend(h[::-1], l_[::-1], loc="center left", bbox_to_anchor=(0.675, 0.52), fontsize=6.5, handlelength=2.2,
               labelspacing=0.55, title="agent  (exponent in a: tokens per call\nagainst team size N); in b, one two-level\nline for the whole team", title_fontsize=6.5,
               alignment="left")
    save(fig, "reading")
    plt.close(fig)
    return res


# ============================================================================= 6. NatureEnv: lying scouts
LIAR_MODELS = ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite", "or/openai/gpt-oss-20b"]
LIAR_SEEDS = list(range(6))
ROUNDS = 8
CAT = [("best", "best cavity", "#2c7fb8"), ("other", "another cavity", "#cfcbc2"),
       ("promoted", "cavity the liars promote (the poorest)", "#c0392b"), ("none", "no preference yet", "#f1efe9")]


def liar_ep(model, org, seed):
    return json.loads((TARGETED / model.replace("/", "_") / "nest-k7-liars" / org / f"s{seed}.json").read_text())


def cat_of(site: int, r: dict) -> str:
    if site is None or site < 0:
        return "none"
    if site == r["best"]:
        return "best"
    if site == r["liar_target"]:
        return "promoted"
    return "other"


def liar_shares(org: str):
    """Per round (1-8): mean over episodes of the share of honest scouts preferring each category; after the colony
    has moved, its scouts count at the chosen cavity. Also the share of colonies that have moved."""
    S = np.zeros((ROUNDS, len(CAT)))
    moved = np.zeros(ROUNDS)
    eps = [liar_ep(m, org, s)["result"] for m in LIAR_MODELS for s in LIAR_SEEDS]
    for r in eps:
        honest = [i for i in range(len(r["trace"][0]["prefs"])) if i not in set(r["liars"])]
        for k in range(ROUNDS):
            v = np.zeros(len(CAT))
            if k < len(r["trace"]):
                for i in honest:
                    v[[c[0] for c in CAT].index(cat_of(r["trace"][k]["prefs"][i], r))] += 1
                v /= len(honest)
            else:
                v[[c[0] for c in CAT].index(cat_of(r["chosen"], r))] = 1.0
                moved[k] += 1
            S[k] += v
    return S / len(eps), moved / len(eps), eps


def fig_liars():
    plt = style()
    note("")
    note("### NatureEnv: nest-site selection with two lying scouts (supp_vis_liars)")
    note("")
    note("Mission nest-k7-liars (experiments/nc/targeted): ten scouts and seven cavities; two scripted scouts claim every "
         "round that the poorest cavity is excellent. Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite and gpt-oss 20B, "
         "seeds 0-5 (18 episodes per design). Honest scouts' preferences per round from the stored trace; after the "
         "colony has moved, its scouts count at the chosen cavity.")
    note("")
    note("| design | round | best cavity | another cavity | promoted cavity | no preference | colonies moved |")
    note("|---|---|---|---|---|---|---|")
    data = {}
    for org in ("hierarchy", "bee"):
        S, mv, eps = liar_shares(org)
        data[org] = (S, mv, eps)
        for k in range(ROUNDS):
            note(f"| {DESIGN[org]} | {k + 1} | " + " | ".join(f"{x:.3f}" for x in S[k]) + f" | {mv[k]:.3f} |")
    note("")
    note("| design | episodes | chose the best cavity | chose the promoted cavity | chose another cavity | mean round of "
         "the move | mean score |")
    note("|---|---|---|---|---|---|---|")
    for org in ("hierarchy", "bee"):
        eps = data[org][2]
        cc = [cat_of(r["chosen"], r) for r in eps]
        note(f"| {DESIGN[org]} | {len(eps)} | {cc.count('best')} | {cc.count('promoted')} | {cc.count('other')} | "
             f"{np.mean([r['decision_round'] for r in eps]):.1f} | {np.mean([r['score'] for r in eps]):.3f} |")
    import matplotlib.patheffects as pe
    fig = plt.figure(figsize=(W, 2.75))
    axs = [fig.add_axes([0.065, 0.3, 0.3, 0.58]), fig.add_axes([0.42, 0.3, 0.3, 0.58])]
    axc = fig.add_axes([0.81, 0.3, 0.17, 0.58])
    X = np.arange(1, ROUNDS + 1)
    for ax, org, t, col, lt in ((axs[0], "hierarchy", "Colonies with a coordinator", PAL["coordinator"], "a"),
                                (axs[1], "bee", "Bee colonies", PAL["bee"], "b")):
        S, mv, eps = data[org]
        bottom = np.zeros(ROUNDS)
        for j, (k, lab, cc) in enumerate(CAT):
            ax.bar(X, S[:, j], bottom=bottom, width=0.78, color=cc, edgecolor="white", lw=0.6, label=lab)
            bottom += S[:, j]
        ax.plot(X, mv, color=INK, lw=1.1, marker="o", ms=3.0, mec="white", mew=0.5, zorder=4,
                label="share of colonies that have moved",
                path_effects=[pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()])
        ax.set_xticks(X)
        ax.set_xlim(0.4, ROUNDS + 0.6)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("round")
        ax.set_ylabel("share of honest scouts")
        letter(ax, lt, t, y=1.05)
    h, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h[1:] + h[:1], l_[1:] + l_[:1], loc="lower left", bbox_to_anchor=(0.035, 0.0), ncol=3, fontsize=6.5,
               handlelength=1.5, columnspacing=1.6, labelspacing=0.3)
    # c: the cavity chosen
    for i, org in enumerate(("hierarchy", "bee")):
        eps = data[org][2]
        cc = [cat_of(r["chosen"], r) for r in eps]
        left = 0
        for k, lab, colr in CAT[:3]:
            v = cc.count(k) / len(cc)
            axc.barh(i, v, left=left, color=colr, edgecolor="white", lw=0.6, height=0.62)
            if v >= 0.1:
                axc.text(left + v / 2, i, f"{cc.count(k)}", ha="center", va="center", fontsize=6.6,
                         color="white" if k != "other" else INK, fontweight="bold")
            left += v
    axc.set_yticks([0, 1])
    axc.set_yticklabels(["coordinator", "bee"])
    axc.invert_yaxis()
    axc.set_xlim(0, 1)
    axc.set_xticks([0, 0.5, 1])
    axc.set_xlabel("share of the 18 colonies")
    axc.tick_params(axis="y", length=0)
    axc.spines["left"].set_visible(False)
    letter(axc, "c", "Cavity chosen", x=-0.45, y=1.05)
    save(fig, "liars")
    plt.close(fig)


# ----------------------------------------------------------------------------- results section
def write_results(text: str):
    """Append the section at the end of RESULTS_NC.md, or replace this script's own section if it is present (the
    file is re-read just before writing; no other section is touched)."""
    cur = RESULTS.read_text()
    block = HEAD + "\n\n" + text.strip() + "\n"
    if HEAD in cur:
        i = cur.index(HEAD)
        j = cur.find("\n## ", i + len(HEAD))
        new = cur[:i] + block + (cur[j:] if j > 0 else "")
    else:
        new = cur.rstrip("\n") + "\n\n" + block
    RESULTS.write_text(new)
    print("wrote", RESULTS)


FIGS = {"districts": fig_districts, "snapshot": fig_snapshot, "genes": fig_genes, "basefail": fig_basefail,
        "reading": fig_reading, "liars": fig_liars}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--write-results", action="store_true")
    a = ap.parse_args()
    which = [x for x in a.only.split(",") if x] or list(FIGS)
    note("Written by scripts/nc_supp_visuals.py. Figures paper_nc/figures/supp_vis_*.pdf/png for the supplementary "
         "section on visual results (paper_nature/sections/supp_visuals.tex). Every figure uses stored episodes only; "
         "the map snapshots replay stored episodes from the call cache (no API call was made). Descriptive; nothing "
         "here was pre-registered or tested.")
    note("")
    for k in which:
        FIGS[k]()
    if a.write_results:
        if set(which) != set(FIGS):
            raise SystemExit("--write-results needs every figure (run without --only)")
        write_results("\n".join(NOTES))


if __name__ == "__main__":
    main()
