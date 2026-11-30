#!/usr/bin/env python3
"""Fig. 5a,b of the Nature Machine Intelligence version from v32 on: one coordinator call and one NatureSwarm drone's
call, each with a focused map, verbatim prompt and reply excerpts in chat-style boxes, and one line on what went wrong.

Both come from the stored 32-drone episodes of the span study that Fig. 5 has used since v25 (Gemini 2.5 Flash-Lite,
simple world, seed 2; experiments/nc/span/rescue/.../simple-32/hierarchy/s2.json and the neighour-only NatureSwarm
episode experiments/nc/info_load/span/rescue/.../simple-32/mosaic-11101-con-f0/s2.json). The calls were re-run on 18
November 2026 with the same seeds and settings and reproduced both episodes exactly (scripts/nature_fig9_readwrite.py
replay() checks every stored field and the number of calls), so the replies are in the call cache again.

  --extract   replay both episodes from the call cache (no API call) and write the two time steps used here to
              experiments/nc/fig5_cases/simple-32_s2.json (prompts, replies, the world at that step); prints the
              facts block of experiments/RESULTS_NC.md
  (default)   draw paper_nc/figures/nat_v49_fig5_ab_nmi.pdf and .png from that JSON file (no cache needed)

The time steps were chosen by reading the recorded calls (author request, 18 November 2026, for a clearer example):
the coordinator call at time step 18 states in its reply that a site already has four drones for one trapped victim
and still sends seven more; drone 29 of the NatureSwarm episode at time step 37 goes to a site on a record 14 time
steps old, three steps after the last victim there was rescued.
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import os
import re
import sys
import textwrap
from collections import Counter
from pathlib import Path

os.environ.setdefault("NATURE_FIG_STYLE", "nmi")
ROOT = paper_root()
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
sys.path.insert(0, str(package_root()))
DATA = ROOT / "experiments/nc/fig5_cases/simple-32_s2.json"
SEED, T_COORD, T_DRONE, DRONE = 2, 18, 37, 29


# ============================================================================= extraction (call cache, no API call)
def extract():
    import nature_fig9_readwrite as RW
    assert (RW.WORLD, RW.N) == ("simple", 32)

    def world(cap):
        G, snap = cap["geo"], cap["snap"]
        return {"drones": [{"aid": d["aid"], "pos": list(d["pos"]), "alive": d["alive"], "status": d["status"],
                            "district": G.names[G.district_of(d["pos"])]} for d in snap["drones"]],
                "burn": [list(map(int, xy)) for xy in snap["burn"]],
                "bases": [list(b) for b in G.bases], "names": list(G.names),
                "sites": [{"sid": s["sid"], "pos": list(s["pos"]), "normal": s["normal"], "trapped": s["trapped"],
                           "detected": s["detected"]} for s in snap["sites"]]}

    C = RW.replay("coordinator", SEED, T_COORD)
    dc = [d for d in C["decisions"] if d["agent"] == -1]
    assert len(dc) == 1
    coord = {"tick": T_COORD, "score": C["result"]["score"], "prompt_tokens": C["calls"][0][3],
             "system": dc[0]["system"], "prompt": dc[0]["prompt"], "reply": dc[0]["reply"],
             "orders": [{"aid": aid, "kind": ch[0], "sid": ch[1][0] if ch[0] == "site" else None,
                         "label": ch[2], "row": row} for aid, ch, row in C["assign"]], **world(C)}
    M = RW.replay("Mosaic", SEED, T_DRONE)
    dm = [d for d in M["decisions"] if d["agent"] == DRONE]
    assert len(dm) == 1
    row = next(r for aid, ch, r in M["assign"] if aid == DRONE)
    sid = row[4]
    waiting = {}
    for t in range(T_DRONE - 6, T_DRONE + 1):          # when was the last victim at the site rescued?
        cap = M if t == T_DRONE else RW.replay("Mosaic", SEED, t)
        s = next((s for s in cap["snap"]["sites"] if s["sid"] == sid), None)
        waiting[t] = [s["normal"], s["trapped"]] if s else [0, 0]
    drone = {"tick": T_DRONE, "drone": DRONE, "score": M["result"]["score"],
             "choices": [{"aid": aid, "kind": ch[0], "sid": ch[1][0] if ch[0] == "site" else None, "label": ch[2],
                          "area": int(ch[1]) if ch[0] == "search" else None, "row": r} for aid, ch, r in M["assign"]],
             "links": [list(l) for l in M["links"]], "comms": M["snap"]["comms"],
             "prompt_tokens": next(c[3] for c in M["calls"] if c[2] == DRONE),
             "system": dm[0]["system"], "prompt": dm[0]["prompt"], "reply": dm[0]["reply"], "row": row, "sid": sid,
             "waiting_by_step": waiting, **world(M)}
    out = {"source": "stored episodes, Gemini 2.5 Flash-Lite, simple world, 32 drones, seed 2; replayed from the call "
                     "cache by scripts/nmi_fig5_ab.py --extract (both replays reproduce the stored episodes exactly)",
           "coordinator": coord, "natureswarm": drone}
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(out, indent=1))
    print("wrote", DATA)
    print(facts_block(out))


# ============================================================================= facts (used by the drawing and RESULTS)
def facts(D):
    C, M = D["coordinator"], D["natureswarm"]
    f = {}
    # coordinator: the site S and what the prompt said about it
    sid = Counter(o["sid"] for o in C["orders"] if o["kind"] == "site").most_common(1)[0][0]
    S = next(s for s in C["sites"] if s["sid"] == sid)
    place = re.search(r"Go to the site (.+?) and rescue", next(o["label"] for o in C["orders"] if o["sid"] == sid)).group(1)
    line = next(ln for ln in C["prompt"].splitlines() if ln.startswith(f"- the site {place}:"))
    m = re.search(r": (\d+) waiting(?:, (\d+) of them trapped)?.*?(\d+) drones? heading there", line)
    f["c_site_place"], f["c_site_line"] = place, line
    f["c_waiting"], f["c_trapped"], f["c_heading"] = int(m.group(1)), int(m.group(2) or 0), int(m.group(3))
    f["c_true"] = [S["normal"], S["trapped"]]
    f["c_need"] = (f["c_waiting"] - f["c_trapped"]) + 2 * f["c_trapped"]
    to_s = [o for o in C["orders"] if o["sid"] == sid]
    f["c_sent"] = len(to_s)
    f["c_orders"] = len(C["orders"])
    f["c_search"] = sum(1 for o in C["orders"] if o["kind"] == "search")
    f["c_dup"] = sum(1 for o in to_s if o["row"][5] >= o["row"][6] > 0)
    pos = {d["aid"]: d for d in C["drones"]}
    dist = [((pos[o["aid"]]["pos"][0] - S["pos"][0]) ** 2 + (pos[o["aid"]]["pos"][1] - S["pos"][1]) ** 2) ** 0.5
            for o in to_s]
    dists = Counter(pos[o["aid"]]["district"] for o in to_s)
    f["c_from"] = dists.most_common(1)[0]
    far = [d for o, d in zip(to_s, dist) if pos[o["aid"]]["district"] == f["c_from"][0]]
    f["c_far"] = (round(min(far)), round(max(far)))
    f["c_option"] = Counter(int(n) for n in re.findall(r"DRONE \d+:\s*(\d+)", C["reply"])).most_common(1)[0][0]
    cov = re.search(r"Area coverage known to base: (.+?)\.\n", C["prompt"]).group(1)
    low = [(a, int(p)) for a, p in re.findall(r"(" + f["c_from"][0] + r" [a-z -]+?) (\d+)%", cov) if int(p) < 20]
    f["c_low_areas"] = low
    f["c_score"] = C["score"]
    f["c_tokens"] = C["prompt_tokens"]
    # the NatureSwarm drone
    opt = re.search(r"^(\d+)\. Go to the site (.+?) reported by drone (\d+) \((\d+) waiting(?:, (\d+) of them trapped)?.*?"
                    r"when it saw the site at tick (\d+);.*?(\d+) other drones? heading there", M["prompt"], re.M)
    choice = int(re.search(r"DECISION:\s*(\d+)", M["reply"]).group(1))
    assert int(opt.group(1)) == choice
    f["m_option"], f["m_place"], f["m_reporter"] = choice, opt.group(2), int(opt.group(3))
    f["m_record"] = int(opt.group(4)); f["m_seen"] = int(opt.group(6)); f["m_age"] = M["tick"] - f["m_seen"]
    f["m_listed"] = int(opt.group(7))          # other drones that the drone's record listed as heading there
    w = {int(k): v for k, v in M["waiting_by_step"].items()}
    f["m_last_rescue"] = min(t for t, v in w.items() if sum(v) == 0 and all(sum(w[u]) == 0 for u in w if u >= t))
    assert sum(w[f["m_last_rescue"] - 1]) > 0
    f["m_true_now"] = w[M["tick"]]
    f["m_row"] = M["row"]
    f["m_others"] = sorted(d["aid"] for d in M["drones"] if d["aid"] != M["drone"]
                           and d["status"] == f"heading to the site {f['m_place']}")
    f["m_score"] = M["score"]
    f["m_tokens"] = M["prompt_tokens"]
    return f


def facts_block(D):
    f = facts(D)
    return (f"Fig. 5a,b of the NMI version (v32; scripts/nmi_fig5_ab.py, data experiments/nc/fig5_cases/simple-32_s2.json). "
            f"Coordinator, time step {D['coordinator']['tick']}: prompt {f['c_tokens']:,} tokens; {f['c_orders']} orders, "
            f"{f['c_search']} to search; the prompt listed the site {f['c_site_place']} with {f['c_waiting']} waiting "
            f"({f['c_trapped']} trapped, so {f['c_need']} drones needed) and {f['c_heading']} drones heading there or working "
            f"there (true at that step: {f['c_true'][0]} free and {f['c_true'][1]} trapped waiting); the reply sent "
            f"{f['c_sent']} more there (option {f['c_option']}; all {f['c_dup']} duplicate), "
            f"{f['c_from'][1]} of them from district {f['c_from'][0]}, {f['c_far'][0]} to {f['c_far'][1]} cells away; "
            f"areas of {f['c_from'][0]} below 20% searched in the prompt: "
            + ", ".join(f"{a} {p}%" for a, p in f["c_low_areas"]) + ". "
            f"Neighbour-only NatureSwarm, drone {D['natureswarm']['drone']} at time step {D['natureswarm']['tick']}: prompt "
            f"{f['m_tokens']:,} tokens; chose option {f['m_option']}, the site {f['m_place']} on drone {f['m_reporter']}'s "
            f"record of {f['m_record']} waiting from time step {f['m_seen']} ({f['m_age']} steps old); the last victim there "
            f"was rescued at time step {f['m_last_rescue']}; {len(f['m_others'])} other drones were heading there "
            f"(drones {', '.join(map(str, f['m_others']))}). Whole episodes: coordinator {100 * f['c_score']:.1f}%, "
            f"neighbour-only NatureSwarm {100 * f['m_score']:.1f}% of victims rescued.")


# ============================================================================= drawing
def draw(outdir=None):
    """v32b (author, 18 November 2026: richer than the first v32 drawing): each column has the full map of the call
    (every order or choice of that time step, found and unfound sites, radio links), an infographic beside it (what
    went in and out, the reply's orders by kind and the drones at S, or the timeline of the record), the whole
    episode's rescues, and the prompt and reply in a chat window."""
    import numpy as np
    import nature_v49_fig5 as F5
    from natureswarm.rescueenv import span as RS
    from matplotlib.patches import FancyArrowPatch, Rectangle, Circle, FancyBboxPatch, Polygon
    plt, ns, P = F5.plt, F5.ns, F5.P
    BODY = F5.BODY
    INK, INK2 = ns.INK, ns.INK2
    ERR, OK, OLD, MUTED = "#D55E00", "#2E8B57", "#9a9a9a", "#8a8a8a"
    FIRE, BURNT = "#F4BE98", "#DDD6CF"
    SANS, MONO = "Liberation Sans", "DejaVu Sans Mono"
    R = 17
    LO, HI = -R - 0.5, 70 - R - 0.5
    G = RS.geometry(4)
    D = json.loads(DATA.read_text())
    C, M = D["coordinator"], D["natureswarm"]
    f = facts(D)

    def cls(row):
        if row and row[3] == "site" and row[5] >= row[6] > 0:
            return "dup"
        if row and row[3] == "site" and row[6] == 0:
            return "stale"
        return "ok"

    # ------------------------------------------------------------------ maps
    def base_map(ax, W):
        ax.add_patch(Rectangle((LO, LO), HI - LO, HI - LO, fc="#F6F6F3", ec="#ADADAD", lw=0.5, zorder=0))
        for xy in W["burn"]:
            ax.add_patch(Rectangle((xy[0] - 0.5, xy[1] - 0.5), 1, 1, fc=FIRE, ec="none", zorder=1))
        ax.plot([35 - R - 0.5] * 2, [LO, HI], color="#C4C4C4", lw=0.5, zorder=1)
        ax.plot([LO, HI], [35 - R - 0.5] * 2, color="#C4C4C4", lw=0.5, zorder=1)
        for (bx, by), name in zip(W["bases"], W["names"]):
            ax.plot([bx], [by], marker="s", ms=2.8, color="#4d4d4d", mec="white", mew=0.3, zorder=3, lw=0)
            ax.text(LO + 35 * (bx // 35) + 1.2, LO + 35 * (by // 35) + 1.0, name, fontsize=5.6, color=MUTED,
                    ha="left", va="bottom", zorder=3)
        for s in W["sites"]:
            w = s["normal"] + s["trapped"]
            if w == 0:
                continue
            if s["detected"]:
                ax.plot(*s["pos"], marker="o", ms=1.6 + 0.75 * w, color="#3a3a3a", mec="white", mew=0.3, zorder=4,
                        lw=0)
            else:
                ax.plot(*s["pos"], marker="o", ms=1.4 + 0.6 * w, mfc="none", mec="#9c9c9c", mew=0.45, zorder=4, lw=0)
        for d in W["drones"]:
            if d["alive"]:
                ax.plot(*d["pos"], marker="o", ms=1.9, color="#b9b9b9", mec="white", mew=0.25, zorder=5, lw=0)
        ax.set_xlim(LO - 0.3, HI + 0.3); ax.set_ylim(LO - 0.3, HI + 0.3)
        ax.set_aspect("equal"); ax.axis("off")

    def arrows(ax, pairs, color, lw, z, shrinkB=2.6, label=True):
        for (p, q), k in Counter((tuple(p), tuple(q)) for p, q in pairs).items():
            if max(abs(p[0] - q[0]), abs(p[1] - q[1])) < 2.5:
                ax.add_patch(Circle(q, 2.2, fill=False, ec=color, lw=lw * 0.9, zorder=z))
            else:
                ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6.0, lw=lw, color=color,
                                             shrinkA=1.2, shrinkB=shrinkB, zorder=z, joinstyle="miter",
                                             capstyle="butt"))
            ax.plot(*p, marker="o", ms=2.7, color=color, mec="white", mew=0.35, zorder=z + 1, lw=0)
            if label and k > 1:
                dx = 1.3 if p[0] >= q[0] else -1.3
                ax.text(p[0] + dx, p[1] + 0.8, f"×{k}", fontsize=5.6, color=color, fontweight="bold",
                        ha="left" if dx > 0 else "right", va="bottom", zorder=z + 2)

    def ring_S(ax, S, empty):
        ax.add_patch(Circle(S, 3.0, fill=True, fc="white", ec=INK, lw=0.9, ls=(0, (1.6, 0.9)) if empty else "-",
                            zorder=9))
        ax.text(*S, "S", fontsize=5.8, fontweight="bold", color=INK, ha="center", va="center", zorder=10)

    def target(choice, W):
        if choice["kind"] == "site":
            return tuple(next(s for s in W["sites"] if s["sid"] == choice["sid"])["pos"])
        mask = G.AREA_MASK[choice["area"]]
        return float(G.X[mask].mean()), float(G.Y[mask].mean())

    sidC = Counter(o["sid"] for o in C["orders"] if o["kind"] == "site").most_common(1)[0][0]
    S_c = tuple(next(s for s in C["sites"] if s["sid"] == sidC)["pos"])
    S_m = tuple(next(s for s in M["sites"] if s["sid"] == M["sid"])["pos"])
    n_dup = sum(1 for o in C["orders"] if cls(o["row"]) != "ok")
    n_ok = len(C["orders"]) - n_dup

    def map_coordinator(ax):
        base_map(ax, C)
        pos = {d["aid"]: tuple(d["pos"]) for d in C["drones"]}
        st = f"heading to the site {f['c_site_place']}"
        arrows(ax, [(pos[d["aid"]], S_c) for d in C["drones"] if d["status"] == st], OLD, 0.8, 6, label=False)
        for o in C["orders"]:
            pass
        ok = [(pos[o["aid"]], target(o, C)) for o in C["orders"] if cls(o["row"]) == "ok"]
        bad = [(pos[o["aid"]], target(o, C)) for o in C["orders"] if cls(o["row"]) != "ok"]
        arrows(ax, ok, OK, 1.0, 7)
        arrows(ax, bad, ERR, 1.1, 8)
        ring_S(ax, S_c, False)

    def map_drone(ax):
        base_map(ax, M)
        pos = {d["aid"]: tuple(d["pos"]) for d in M["drones"]}
        for a, b in M["links"]:
            ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color="#8c8c8c", lw=0.4, ls=(0, (1.4, 1.1)),
                    zorder=2)
        st = f"heading to the site {f['m_place']}"
        arrows(ax, [(pos[a], S_m) for a in f["m_others"]], OLD, 0.8, 6, shrinkB=3.2, label=False)
        ok = [(pos[c["aid"]], target(c, M)) for c in M["choices"] if cls(c["row"]) == "ok"]
        bad = [(pos[c["aid"]], target(c, M)) for c in M["choices"] if cls(c["row"]) != "ok"]
        arrows(ax, ok, OK, 1.0, 7)
        arrows(ax, bad, ERR, 1.1, 8, shrinkB=3.2)
        p = pos[M["drone"]]
        ax.text(p[0] + 1.6, p[1] - 0.5, str(M["drone"]), fontsize=5.6, color=ERR, ha="left", va="top",
                fontweight="bold", zorder=11)
        ring_S(ax, S_m, True)

    # ------------------------------------------------------------------ infographics beside the maps
    def io_rows(kv, rows, y):
        for icon, text in rows:
            icon(kv, 2.0, y + 1.5)
            kv.text(5.2, y + 1.55, text, fontsize=BODY, color=INK, va="center", ha="left", linespacing=1.1)
            y += 5.0
        return y

    def doc_icon(kv, x, y):
        P.document(kv, x, y, w=2.4, h=3.0, col="#6d6d6d", lines=3)

    def base_icon(kv, x, y):
        P.base_station(kv, x, y + 1.6, s=3.4, color=F5.VIOLET, arcs=1)

    def drone_icon(kv, x, y):
        P.drone(kv, x, y, s=3.2, color=F5.MOS)

    def big(kv, y, frac, colour, Wd):
        """the whole episode's rescues as a filled bar (text stays within Nature's 5 to 7 pt)"""
        kv.text(0.2, y, "Victims rescued, whole episode", fontsize=BODY, color=INK, va="top", ha="left")
        wb = Wd - 9.0
        P.rrect(kv, 0.2, y + 3.0, wb, 3.0, 0.8, fill="#E9E9E9", z=2)
        P.rrect(kv, 0.2, y + 3.0, wb * frac, 3.0, 0.8, fill=colour, z=3)
        kv.text(wb + 1.2, y + 4.55, f"{100 * frac:.0f}%", fontsize=7.0, color=colour, va="center", ha="left",
                fontweight="bold")

    def info_coordinator(kv, Wd):
        n_sites = len(re.findall(r"^- the site ", C["prompt"].split("Victim sites reported to base:")[1]
                                 .split("Area coverage")[0], re.M))
        y = io_rows(kv, [(doc_icon, f"In: {f['c_tokens']:,} tokens, reports of\n32 drones and {n_sites} sites"),
                         (base_icon, f"Out: {f['c_orders']} orders, one per idle drone")], 0.3)
        # the reply's orders, one cell each
        kv.text(0.2, y + 0.4, "This reply's orders", fontsize=BODY, color=INK, va="top")
        y += 3.4
        cw = (Wd - 1.0) / f["c_orders"]
        for i in range(f["c_orders"]):
            col = ERR if i < n_dup else OK
            P.rrect(kv, 0.2 + i * cw + 0.15, y, cw - 0.3, 2.6, 0.35, fill=col, z=3)
        y += 3.4
        kv.text(0.2, y, f"{n_dup} to sites that already\nhad enough drones", fontsize=BODY - 0.3, color=ERR,
                va="top", linespacing=1.05)
        # v82 (round 39, a colleague: a and b need to be clearer): each count says where the orders went
        ok_txt = f"{n_ok} to a site that\nneeded drones" + (f", {f['c_search']} to search" if f["c_search"] else "")
        kv.text(Wd - 0.6, y, ok_txt, fontsize=BODY - 0.3, color=OK, va="top", ha="right", linespacing=1.05)
        y += 6.4
        # the drones at S
        kv.text(0.2, y, f"At S: 1 trapped victim, who needs {f['c_need']} drones", fontsize=BODY, color=INK, va="top")
        y += 3.6
        n_old, n_new = f["c_heading"], f["c_sent"]
        step = (Wd - 1.0) / (n_old + n_new)
        for i in range(n_old + n_new):
            P.drone(kv, 0.2 + step * (i + 0.5), y + 1.7, s=step * 0.86, color=OLD if i < n_old else ERR)
        yb = y + 3.6
        kv.text(0.2 + step * n_old / 2, yb + 1.1, f"{n_old} already\non the way", fontsize=BODY - 0.4, color=INK2,
                ha="center", va="top", linespacing=1.0)
        kv.text(0.2 + step * (n_old + n_new / 2), yb + 1.1, f"{n_new} more sent\nby this reply", fontsize=BODY - 0.4,
                color=ERR, ha="center", va="top", linespacing=1.0)
        y = yb + 6.4                                   # v82: room for the two-line labels
        big(kv, y, f["c_score"], F5.VIOLET, Wd)

    def info_drone(kv, Wd):
        y = io_rows(kv, [(doc_icon, f"In: {f['m_tokens']:,} tokens, its own record\nand what neighbours relayed"),
                         (drone_icon, "Out: one choice, for itself")], 0.3)
        kv.text(0.2, y + 0.4, "What drone 29 knew about S", fontsize=BODY, color=INK, va="top")
        y += 4.0
        t0, t1 = 20, 40
        X = lambda t: 1.0 + (Wd - 2.4) * (t - t0) / (t1 - t0)
        ya = y + 9.0
        P.line(kv, [(X(t0), ya), (X(t1), ya)], "#7a7a7a", 0.6)
        for t in range(t0, t1 + 1, 5):
            P.line(kv, [(X(t), ya), (X(t), ya + 0.7)], "#7a7a7a", 0.5)
            kv.text(X(t), ya + 1.0, str(t), fontsize=BODY - 0.5, color=INK2, ha="center", va="top")
        kv.text(X(t0) - 0.6, ya + 3.4, "time step", fontsize=BODY - 0.5, color=INK2, ha="left", va="top")
        # record age bracket
        a, b = X(f["m_seen"]), X(M["tick"])
        P.rect(kv, a, ya - 1.2, b - a, 1.2, fill=F5.tint(ERR, 0.22), z=1)
        kv.text((a + b) / 2, ya - 1.6, f"its record of S: {f['m_age']} steps old", fontsize=BODY - 0.3, color=ERR, ha="center",
                va="bottom")
        P.circle(kv, a, ya, 0.75, fill=INK, edge="white", lw=0.3, z=4)
        kv.text(a, ya - 5.6, f"drone {f['m_reporter']} sees\n{f['m_record']} waiting", fontsize=BODY - 0.4, color=INK,
                ha="center", va="bottom", linespacing=1.05)
        c = X(f["m_last_rescue"])
        P.circle(kv, c, ya, 0.75, fill=OK, edge="white", lw=0.3, z=4)
        kv.text(c, ya + 3.4, "last victim\nrescued", fontsize=BODY - 0.4, color=OK, ha="center", va="top",
                linespacing=1.05)
        P.poly(kv, [(b - 0.9, ya + 0.75), (b + 0.9, ya + 0.75), (b, ya - 0.85)], fill=ERR, edge="white", lw=0.3, z=5)
        kv.text(b + 1.2, ya - 5.6, f"drone {M['drone']}\nsets off", fontsize=BODY - 0.4, color=ERR, ha="right",
                va="bottom", linespacing=1.05)
        y = ya + 10.4
        big(kv, y, f["m_score"], F5.MOS, Wd)

    # ------------------------------------------------------------------ chat windows
    def wrap(s, n):
        out = []
        for para in s.split("\n"):
            out += textwrap.wrap(para, n, break_long_words=False) or [""]
        return out

    LH, PAD, HEAD = 2.42, 1.4, 2.9

    def bubble_lines(segs, n_sans=80, n_mono=64):
        return [(ln, st) for txt, st in segs for ln in wrap(txt, n_mono if st.startswith("m") else n_sans)]

    def bubble(ax, x, y, w, head, lines, fill, edge):
        h = PAD * 2 + HEAD + LH * len(lines) - 0.4
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=fill, ec=edge,
                                    lw=0.5, zorder=3))
        ax.text(x + PAD + 0.2, y + PAD, head, fontsize=BODY - 0.4, color=INK2, va="top", ha="left", zorder=4)
        yy = y + PAD + HEAD
        for ln, st in lines:
            ax.text(x + PAD + 0.2, yy, ln, fontsize=5.45 - (0.32 if st.startswith("m") else 0), va="top", ha="left",
                    zorder=4, family=MONO if st.startswith("m") else SANS, color=ERR if st.endswith("k") else INK,
                    fontweight="bold" if st.endswith("k") else "normal")
            yy += LH
        return y + h

    def window(L, x, y, w, title, colour, prompt_head, prompt, reply_head, reply, who_icon, note):
        pl, rl = bubble_lines(prompt), bubble_lines(reply)
        hp = PAD * 2 + HEAD + LH * len(pl) - 0.4
        hr = PAD * 2 + HEAD + LH * len(rl) - 0.4
        TB = 4.4
        h = TB + 1.6 + hp + 1.6 + hr + 1.4 + 3.2
        cv = L.canvas(x, y, w, h)
        cv.add_patch(FancyBboxPatch((0.3, 0.3), w - 0.6, h - 0.6, boxstyle="round,pad=0,rounding_size=1.8",
                                    fc="white", ec="#C3C3C3", lw=0.6, zorder=1))
        cv.add_patch(FancyBboxPatch((0.3, 0.3), w - 0.6, TB, boxstyle="round,pad=0,rounding_size=1.8",
                                    fc=F5.tint(colour, 0.16), ec="none", zorder=1.5))
        cv.add_patch(Rectangle((0.3, 2.2), w - 0.6, TB - 1.9, fc=F5.tint(colour, 0.16), ec="none", zorder=1.6))
        cv.plot([0.3, w - 0.3], [TB + 0.3, TB + 0.3], color="#D2D2D2", lw=0.5, zorder=1.7)
        for k, c in enumerate(("#E3786B", "#E9C063", "#7DBE7A")):
            P.circle(cv, 2.2 + k * 2.0, 0.3 + TB / 2, 0.6, fill=c, z=2)
        cv.text(9.0, 0.3 + TB / 2 + 0.05, title, fontsize=BODY - 0.2, color=INK, va="center", ha="left", zorder=2)
        yy = TB + 1.9
        doc_icon(cv, 3.0, yy + 2.0)
        yb = bubble(cv, 5.6, yy, w - 15.0, prompt_head, pl, "#F1F1F1", "#DADADA")
        yy = yb + 1.6
        who_icon(cv, w - 3.0, yy + 2.0)
        yb = bubble(cv, 9.4, yy, w - 15.0, reply_head, rl, F5.tint(colour, 0.09), F5.tint(colour, 0.35))
        cv.text(9.6, yb + 1.0, note, fontsize=BODY - 0.4, color=INK2, va="top", ha="left")
        return y + h

    def verbatim(text, *parts):
        for p in parts:
            assert p in text, p
        return parts

    # the facts the drawing states
    assert (f["c_waiting"], f["c_trapped"], f["c_heading"], f["c_need"]) == (1, 1, 4, 2)
    assert f["c_true"] == [0, 1] and f["c_sent"] == 7 and f["c_dup"] == 7 and f["c_search"] == 0
    assert f["c_from"] == ("A2", 6) and f["c_far"] == (27, 33) and f["c_orders"] == 13 and (n_dup, n_ok) == (12, 1)
    assert (f["m_record"], f["m_seen"], f["m_age"], f["m_last_rescue"], f["m_reporter"]) == (4, 23, 14, 34, 17)
    assert f["m_true_now"] == [0, 0] and len(f["m_others"]) == 4 and f["m_listed"] == 3      # the note under b says so

    ns.apply()
    W, H = 180.0, 122.0
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))
    L = P.Layout(fig, W, H)
    MAP = 45.0
    heads = (("a", "Central coordinator: one reply orders every idle drone",
              f"32 drones, time step {C['tick']}; orders of this reply on the map"),
             ("b", "NatureSwarm drone: one reply, its own choice",
              f"32 drones, time step {M['tick']}; choices of this step on the map"))
    for k, (letter, head, sub) in enumerate(heads):
        x0 = 90.0 * k
        F5.letter(L, x0 + 1, 1.0, letter)
        F5.title(L, x0 + 5, 1.2, head)
        L.text(x0 + 5, 5.2, sub, size=BODY, color=INK2)
    ax = L.ax(1.5, 10.0, MAP, MAP); map_coordinator(ax)
    ax = L.ax(91.5, 10.0, MAP, MAP); map_drone(ax)
    WI = 90.0 - MAP - 4.5
    info_coordinator(L.canvas(MAP + 3.5, 10.2, WI, MAP), WI)
    info_drone(L.canvas(90.0 + MAP + 3.5, 10.2, WI, MAP), WI)

    cp, cr = C["prompt"], C["reply"]
    idle = re.search(r"Idle drones awaiting orders: [\d, ]+\.", cp).group(0)
    opt_line = re.search(rf"^{f['c_option']}\. Go to the site {re.escape(f['c_site_place'])} and rescue the victims there$",
                         cp, re.M).group(0)
    said = verbatim(cr, f"The site {f['c_site_place']} also has 1 trapped victim and 4 drones already assigned.")[0]
    lines = [ln.strip() for ln in cr.splitlines() if re.fullmatch(rf"DRONE \d+: {f['c_option']}", ln.strip())]
    assert len(lines) == f["c_sent"]
    yw = 10.0 + MAP + 3.0
    ya = window(L, 1.0, yw, 88.0, "Coordinator  ·  Gemini 2.5 Flash-Lite  ·  time step 18", F5.VIOLET,
                f"Prompt ({f['c_tokens']:,} tokens)",
                [("[...] Victim sites reported to base: [...]", "n"), (f["c_site_line"], "k"),
                 (f"[...] {idle} [...]", "n"), (f"{opt_line} [...]", "n")],
                f"Reply ({f['c_orders']} orders)",
                [(f"[...] {said} [...]", "k"),
                 ("   ".join(lines[:4]), "mk"), ("   ".join(lines[4:]) + "   [...]", "mk")],
                base_icon, f"Seven orders to S (option {f['c_option']}); order lines set side by side.")
    mp, mr = M["prompt"], M["reply"]
    tick_line = verbatim(mp, f"Tick {M['tick']} of 60.")[0]
    rec_line = next(ln for ln in mp.splitlines() if ln.startswith(f"{f['m_option']}. Go to the site"))
    who = next(ln for ln in mp.splitlines() if ln.startswith("- drone 30 (") and f["m_place"] in ln)
    reason = verbatim(mr, f"Option {f['m_option']} directs me to a site with trapped victims, which is a high priority.")[0]
    yb = window(L, 91.0, yw, 88.0, f"Drone {M['drone']}  ·  Gemini 2.5 Flash-Lite  ·  time step {M['tick']}", F5.MOS,
                f"Prompt ({f['m_tokens']:,} tokens)",
                [(f"{tick_line} [...] What the other drones are doing, from your record: [...]", "n"),
                 (f"{who} [...]", "n"), (rec_line, "k")],
                "Reply (one choice)",
                [(f"[...] {reason}", "n"), (f"DECISION: {f['m_option']}", "mk")],
                drone_icon, f"Option {f['m_option']} is S. In fact four other drones were heading there; the record listed three.")
    yv = max(ya, yb) + 1.4
    for x, v in ((2.0, "It read the right numbers and wrote orders that ignored them."),
                 (92.0, "It chose consistently with a record that was out of date.")):
        L.text(x, yv, v, size=BODY + 0.4, color=INK)      # v50 (round 12, F-6): regular weight, no sentence in bold
    # shared key
    ky = yv + 5.2
    kv = L.canvas(1.0, ky, 178.0, 4.0)
    items = []
    x = 0.5

    def key(draw, w, text):
        nonlocal x
        draw(x)
        t = kv.text(x + w + 0.8, 2.0, text, fontsize=BODY - 0.2, color=INK, va="center", ha="left")
        x += w + 0.8 + 0.93 * len(text) + 1.5       # v82: one more entry (the counts at arrow tips)
    key(lambda x: kv.plot(x + 0.9, 2.0, marker="o", ms=2.0, color="#b9b9b9", mec="white", mew=0.25, lw=0), 1.8,
        "drone")
    key(lambda x: kv.plot(x + 0.9, 2.0, marker="s", ms=2.8, color="#4d4d4d", mec="white", mew=0.3, lw=0), 1.8,
        "base")
    key(lambda x: kv.plot(x + 0.9, 2.0, marker="o", ms=3.4, color="#3a3a3a", mec="white", mew=0.3, lw=0), 1.8,
        "site found")
    key(lambda x: kv.plot(x + 0.9, 2.0, marker="o", ms=2.6, mfc="none", mec="#9c9c9c", mew=0.45, lw=0), 1.8,
        "not found yet")
    key(lambda x: P.arrow(kv, [(x, 2.0), (x + 4.2, 2.0)], color=OK, lw=1.0, head=5.0), 4.2,
        "helpful order or choice")
    key(lambda x: P.arrow(kv, [(x, 2.0), (x + 4.2, 2.0)], color=ERR, lw=1.1, head=5.0), 4.2,
        "to a covered or empty site")
    key(lambda x: P.arrow(kv, [(x, 2.0), (x + 4.2, 2.0)], color=OLD, lw=0.8, head=5.0), 4.2, "already on the way")
    key(lambda x: P.line(kv, [(x, 2.0), (x + 4.0, 2.0)], "#8c8c8c", 0.5, ls=(0, (1.4, 1.1))), 4.0, "radio link")
    key(lambda x: kv.text(x + 1.3, 2.0, "×2", fontsize=5.6, color=ERR, fontweight="bold", ha="center", va="center"),
        2.6, "orders to one site")                     # v82: the counts at the arrow tips
    key(lambda x: P.rect(kv, x, 1.0, 2.0, 2.0, fill=FIRE), 2.0, "fire")
    used = ky + 4.0
    assert used <= H, used
    ns.polish(fig)
    print("height used (mm):", round(used, 1))
    print(ns.lint(fig, max_h=H * ns.MM + 0.5, max_w=180.5 * ns.MM))
    ns.save(fig, "nat_v49_fig5_ab", outdir=outdir, tight=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--facts", action="store_true", help="print the facts block for RESULTS_NC.md")
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.extract:
        extract()
    elif a.facts:
        print(facts_block(json.loads(DATA.read_text())))
    else:
        draw()
