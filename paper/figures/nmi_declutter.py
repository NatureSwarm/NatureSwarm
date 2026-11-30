"""Round 36 (the author, 28 November 2026: "figures should keep simple and professional"; small explanatory notes in a
panel such as "open: ...", "band: ...", "dotted: ...", grey subtitles that describe the data and long labels belong in
the legend or the main text). nature_style.save calls apply(fig, name) for the NMI figures before saving: texts listed
under the figure's name are removed (REMOVE, regular expressions on the text with line breaks read as spaces) or
replaced (REPLACE). What a removed note said is in the figure's legend (paper_nmi/notes/round36). DECLUTTER_DUMP=1
prints every text of the figure instead (to write the lists)."""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import os
import re

import matplotlib.text as mtext

REMOVE = {
    "nat_v44_fig_natureswarm": [r"Gemini 2\.5 and 3\.1 Flash-Lite, new seeds"],
    "nat_v44_fig_scale": [r"Teams grow by districts of eight drones\..*", r"a response-threshold drone answers for itself\..*",
                          r"mean of the three smaller models", r"dotted: decentralized teams of the three smaller models",
                          r"no run at 16"],
    "nat_v50_fig_why": [r"mean of the three smaller models, new worlds; loss against response-threshold drones",
                        r"own-district options removed 47% of the loss; every step, 9%", r"mean of the three smaller models",
                        r"128 drones, new seeds; mean of the three smaller models", r"numbers in bars: model calls per episode",
                        r"lines: the law fitted on 8 to 32 drones, dashed where it predicts;",
                        r"band: response-threshold drones run by the three smaller models",
                        r"17 teams, not fitted; mean error 3\.2 points", r"for six models at 64 and 128 drones",
                        r"open diamonds: four new models \(error 5\.01\)", r"dashed: predicted = observed",
                        r"seven models \(correlation 0\.83\)", r"and two run to 32 drones",
                        r"dashed: 0\.69 points of rescues per point of such orders", r"open: 8 to 32 drones only"],
    "nat_v49_fig5_bottom": [r"Violet numbers: coordinator genomes, first to last generation"],
    "nat_v44_fig_disrupt": [r"NatureSwarm \(network-wide sharing\) minus the coordinator; circles: .*",
                            r"Open diamonds: the default setting .*", r"band: the prediction's 95% interval",
                            r"dotted: coordinator, working base"],
}
REPLACE = {
    "nat_v44_fig_natureswarm": {"+30.3 points over the coordinator at 128 drones": "+30.3 points",
                                "Coordinator": "Central coordinator"},
    "nat_v44_fig_scale": {"response- threshold drones decide for themselves": "response-\nthreshold\ndrones",
                          "one coordinator orders all 128": "coordinator",
                          "coordinator minus response-threshold drones: −61.7 points at 128 drones":
                              "−61.7 points at 128 drones",
                          # v81 (round 37): plain words for what a reader cannot decode from the figure alone
                          "Held-out: NatureSwarm closed the gap": "NatureSwarm matched the coordinator",
                          # round 39 (a colleague): one-line column names in b; the board's name of Fig. 1b
                          "NatureSwarm, network-wide sharing": "NatureSwarm", "Shared board": "Message board",
                          "the coordinator's call": "prompt tokens, coordinator's call",
                          "one drone's call": "prompt tokens, one drone's call", "Coordinator (shade: model)": "Central coordinator",
                          # round 39 (a colleague): the design is named the central coordinator in every figure
                          "Coordinator": "Central coordinator", "Coordinator episodes": "Central coordinator episodes",
                          "Matched control": "Coordinator, drones' options"},
    "nat_v50_fig_why": {"+33.6 points: planner tool minus state table": "+33.6 points",
                        "State table": "Coordinator with state table", "Planner tool": "Coordinator with planner tool",
                        "Coordinator": "Central coordinator"},
    "nat_v49_fig5_bottom": {"Winner of each population (same colours)": "Winner of each population"},
    "nat_v44_fig_disrupt": {"Decentralized designs (7): 1 to 2% of time steps waiting, −6 to +4 points":
                                "Decentralized designs (7)",
                            "Smaller models' coordinators, same four worlds": "Smaller models' coordinators",
                            "Argon's coordinator, four drone worlds": "Argon's coordinator",
                            "during the silence: −20.0 points (two models, 20 episodes)": "−20.0 points",
                            "Board": "Message board", "Response-threshold (corrected)": "Response threshold",
                            "Coordinator": "Central coordinator",
                            "Slow minus ideal links (points)": "Change with slow, lossy links (points)"},
}


def _norm(s):
    return re.sub(r"\s+", " ", s.replace("\n", " ")).strip()


def _texts(fig):
    out = []
    for t in fig.findobj(mtext.Text):
        if t.get_text().strip():
            out.append(t)
    return out


def apply(fig, name):
    if os.environ.get("DECLUTTER_DUMP"):
        for t in _texts(fig):
            print("TEXT|" + _norm(t.get_text()))
        return
    rem = [re.compile(p) for p in REMOVE.get(name, [])]
    rep = REPLACE.get(name, {})
    hit = {p.pattern: 0 for p in rem}
    hit.update({k: 0 for k in rep})
    for t in _texts(fig):
        s = _norm(t.get_text())
        for p in rem:
            if p.fullmatch(s):
                hit[p.pattern] += 1
                try:
                    t.remove()
                except (ValueError, NotImplementedError):
                    t.set_text("")
                break
        else:
            if s in rep:
                hit[s] += 1
                t.set_text(rep[s])
    # round 39: tick labels set with set_*ticklabels are redrawn from a FixedFormatter at draw time, so a replacement
    # must change the formatter's list (matched after nature_style.RELABEL, which save() applies next)
    import matplotlib.ticker as mticker
    import nature_style as ns
    import nsw_display
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            f = axis.get_major_formatter()
            if isinstance(f, mticker.FuncFormatter):          # nature_style.polish wraps tick labels in a function
                old = f.func

                def conv(s):
                    r = nsw_display.disp(str(s))
                    for a, b in ns.RELABEL:
                        r = r.replace(a, b)
                    return rep.get(_norm(r), s)
                for i, loc in enumerate(axis.get_ticklocs()):
                    try:
                        r = nsw_display.disp(str(old(loc, i)))
                    except Exception:  # noqa: BLE001
                        continue
                    for a, b in ns.RELABEL:
                        r = r.replace(a, b)
                    if _norm(r) in rep:
                        hit[_norm(r)] += 1
                axis.set_major_formatter(mticker.FuncFormatter(lambda x, pos, old=old, conv=conv: conv(old(x, pos))))
                continue
            if isinstance(f, mticker.FixedFormatter):
                seq = []
                for s in f.seq:
                    r = nsw_display.disp(str(s))          # the name the patched Text.set_text will draw
                    for a, b in ns.RELABEL:
                        r = r.replace(a, b)
                    if _norm(r) in rep:
                        hit[_norm(r)] += 1
                        r = rep[_norm(r)]
                    seq.append(r)
                f.seq = seq
    missing = [k for k, v in hit.items() if v == 0]
    assert not missing, (name, missing)
