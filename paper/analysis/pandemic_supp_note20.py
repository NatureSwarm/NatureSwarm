#!/usr/bin/env python3
"""Draft of Supplementary Note 20 (PandemicEnv, every study): the tables are built from the stored summaries, so that
no number is typed by hand, and the prose is checked against the same files. Writes a LaTeX draft and an HTML copy of
the tables for the review page; the manuscript is not touched.

  python3 scripts/pandemic_supp_note20.py OUTDIR      # supp_note20_draft.tex and supp_note20_tables.html in OUTDIR
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import re
import sys
from pathlib import Path

ROOT = paper_root()
E = ROOT / "experiments" / "pandemic"
SIZES = ["16", "32", "64", "256", "1024"]


def md_tables(path):
    """every markdown table of a file as (header, rows)"""
    out, cur = [], None
    for ln in path.read_text().splitlines():
        if ln.startswith("|"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if cur is None:
                cur = [cells, []]
            elif not set("".join(cells)) <= set("-: "):
                cur[1].append(cells)
        elif cur is not None:
            out.append(tuple(cur))
            cur = None
    if cur is not None:
        out.append(tuple(cur))
    return out


def pct(s):
    s = s.strip()
    return "" if s in ("-", "") else s.lstrip("+").replace("-", "$-$") if s.startswith("-") else s.lstrip("+")


def main_rows():
    """design label -> five values (variant, all), main study with P3 and P4 rows"""
    name = {"oracle (rule)": "Oracle (sees true infections)", "detect (rule)": "Detection program",
            "thresholds (rule)": "Threshold program", "ears (rule)": "EARS program",
            "coordinator (gemini-2.5-flash-lite)": "State coordinator, Gemini 2.5 Flash-Lite",
            "swarm (gemini-2.5-flash-lite)": "NatureSwarm, first version, Gemini 2.5 Flash-Lite",
            "board (gemini-2.5-flash-lite)": "Shared board, Gemini 2.5 Flash-Lite",
            "coordinator (gemini-3.1-flash-lite)": "State coordinator, Gemini 3.1 Flash-Lite",
            "swarm (gemini-3.1-flash-lite)": "NatureSwarm, first version, Gemini 3.1 Flash-Lite",
            "coordinator (gemini-4-argon)": "State coordinator, Gemini 4 Argon"}
    rows = {}
    for k, f in (("variant", "main_summary_variant.md"), ("all", "main_summary_all.md")):
        h, r = md_tables(E / f)[0]
        for cells in r:
            rows.setdefault(name[cells[0]], {})[k] = cells[1:6]
    p3 = md_tables(E / "p3_summary.md")
    for k, (h, r) in zip(("variant", "all"), p3[:2]):
        for cells in r:
            if cells[0].startswith("Gated"):
                rows.setdefault("State coordinator with NatureSwarm's evidence rule (P3), Gemini "
                                + ("2.5" if "2.5" in cells[0] else "3.1") + " Flash-Lite", {})[k] = cells[1:6]
    p4 = md_tables(E / "p4_summary.md")
    for k, (h, r) in zip(("variant", "all"), [t for t in p4 if t[0][0] == "design"][:2]):
        for cells in r:
            if cells[0].startswith("Eva"):
                rows.setdefault("Eva-style allocator (P4)", {})[k] = cells[1:6]
    order = ["Oracle (sees true infections)", "Detection program", "Eva-style allocator (P4)", "Threshold program",
             "EARS program", "State coordinator, Gemini 2.5 Flash-Lite", "NatureSwarm, first version, Gemini 2.5 Flash-Lite",
             "State coordinator with NatureSwarm's evidence rule (P3), Gemini 2.5 Flash-Lite", "Shared board, Gemini 2.5 Flash-Lite",
             "State coordinator, Gemini 3.1 Flash-Lite", "NatureSwarm, first version, Gemini 3.1 Flash-Lite",
             "State coordinator with NatureSwarm's evidence rule (P3), Gemini 3.1 Flash-Lite", "State coordinator, Gemini 4 Argon"]
    assert set(order) == set(rows), set(order) ^ set(rows)
    return [(o, rows[o]) for o in order]


def p5_rows():
    name = {"oracle": "Oracle (sees true infections)", "detection program": "Detection program",
            "Eva-style allocator": "Eva-style allocator",
            "swarm2 (gemini-2.5-flash-lite)": "NatureSwarm, second version, Gemini 2.5 Flash-Lite",
            "coordinator (gemini-2.5-flash-lite)": "State coordinator, Gemini 2.5 Flash-Lite",
            "swarm2 (gemini-3.1-flash-lite)": "NatureSwarm, second version, Gemini 3.1 Flash-Lite",
            "coordinator (gemini-3.1-flash-lite)": "State coordinator, Gemini 3.1 Flash-Lite"}
    J = {k: json.loads((E / f"p5_summary_{k}.json").read_text()) for k in ("variant", "all")}
    out = []
    for key in ["oracle", "detection program", "Eva-style allocator", "swarm2 (gemini-2.5-flash-lite)",
                "coordinator (gemini-2.5-flash-lite)", "swarm2 (gemini-3.1-flash-lite)", "coordinator (gemini-3.1-flash-lite)"]:
        out.append((name[key], {k: [f"{sum(J[k]['rows'][key][n]) / len(J[k]['rows'][key][n]):+.0f}" for n in SIZES]
                                for k in J}))
    return out, J


def dev_rows():
    """every design that ran on the development region: (design, model) -> {counties: 'value (seeds)'}"""
    rows, order = {}, []
    for f in ["dev6_summary.md", "dev6b_summary.md", "dev6c_summary.md", "dev8_summary.md", "dev9_summary.md",
              "dev10_summary.md", "dev10b_summary.md"]:
        for h, r in md_tables(E / f):
            if h[:3] != ["counties", "model", "design"]:
                continue
            for c in r:
                key = (c[2], c[1])
                if key not in rows:
                    rows[key] = {}
                    order.append(key)
                rows[key].setdefault(c[0], (c[4].split()[0], len(c[3].split(",")), f[:-11]))
    return [(k, rows[k]) for k in order]


def tex_table(rows, caption, two=True):
    L = ["\\begin{center}\\footnotesize\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{l" + "r" * 5 + ("|" + "r" * 5 if two else "") + "}",
         "\\toprule", " & \\multicolumn{5}{c}{Variant infections averted (\\%)}" + (" & \\multicolumn{5}{c}{All infections averted (\\%)}" if two else "") + " \\\\",
         "Design & " + " & ".join(["16", "32", "64", "256", "1,024"] * (2 if two else 1)) + " \\\\", "\\midrule"]
    for lab, d in rows:
        vals = [pct(x) for x in d["variant"]] + ([pct(x) for x in d.get("all", [""] * 5)] if two else [])
        L.append(lab.replace("NatureSwarm", "\\naturesw{}") + " & " + " & ".join(vals) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}\\end{center}", f"\\noindent\\textit{{{caption}}}"]
    return "\n".join(L)


def html_table(rows, title):
    h = [f"<p><b>{title}</b></p><table class='t'><tr><th>Design</th>" + "".join(f"<th>{n}</th>" for n in ["16", "32", "64", "256", "1,024"] * 2) + "</tr>"]
    for lab, d in rows:
        h.append("<tr><td>" + lab + "</td>" + "".join(f"<td>{x.strip('+') if x.strip() != '-' else ''}</td>" for x in d["variant"] + d.get("all", [""] * 5)) + "</tr>")
    return "".join(h) + "</table>"


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    A, (B, J), D = main_rows(), p5_rows(), dev_rows()
    v, a = J["variant"], J["all"]
    c1, c2, bs = v["tests"]["C1"], v["tests"]["C2"], v["by_size"]
    # the numbers of the prose, checked against the stored analyses
    assert (round(c1["mean"], 1), round(c1["lo"], 1), round(c1["hi"], 1)) == (6.7, 4.6, 9.5) and c1["supported"]
    assert (round(c2["mean"], 1), round(c2["lo"], 1), round(c2["hi"], 1)) == (34.9, 22.4, 50.3) and c2["supported"]
    assert [round(bs[n], 1) for n in SIZES] == [19.3, 15.2, 0.6, 0.1, -1.6]
    assert (round(a["tests"]["C1"]["mean"], 1), round(a["tests"]["C2"]["mean"], 1)) == (3.8, -10.2)
    m = (E / "main_summary_variant.md").read_text()
    for s in ("-3.7 points per doubling [-7.1, +0.3], bootstrap p 0.0385, t p 0.0666: not supported",
              "H4 (silent): NatureSwarm minus coordinator +44.3 [+23.2, +65.4]", "at 64 counties -44.1 [-68.0, -22.3]"):
        assert s in m, s
    p3 = (E / "p3_summary.md").read_text()
    assert "+48.2 points [+25.6, +72.4]" in p3 and "16: -7.2, 32: -9.1, 64: -4.1, 256: +7.9, 1024: +4.1" in p3
    dev_lines = []
    for (design, model), d in D:
        dev_lines.append(f"{design.replace('_', ' ')} & {model} & " + " & ".join(
            (d[n][0].lstrip('+') + f" ({d[n][1]})") if n in d else "" for n in ("64", "256", "1024")) + " \\\\")
    dev_tex = "\n".join(["\\begin{center}\\footnotesize\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{llrrr}", "\\toprule",
                         "Design (code name) & Model & 64 counties & 256 counties & 1,024 counties \\\\", "\\midrule"] + dev_lines +
                        ["\\bottomrule", "\\end{tabular}\\end{center}",
                         "\\noindent\\textit{Development of the second version (Houston): variant infections averted (\\%), mean over the seeds run (their number in brackets); code names as in the repository.}"])
    prose = PROSE
    tex = prose.replace("%%TABLE_MAIN%%", tex_table(A, "Main study, P3 and P4 (Dallas, seeds 200 to 202; programs without a model: seeds 200 to 205 in P4). Means over seeds; blank, not run.")) \
               .replace("%%TABLE_P5%%", tex_table(B, "Registered confirmation P5 (Dallas, seeds 300 to 302). Means over seeds.")) \
               .replace("%%TABLE_DEV%%", dev_tex)
    (out / "supp_note20_draft.tex").write_text(tex)
    if len(sys.argv) > 2:                      # the file that the Supplementary Information reads
        Path(sys.argv[2]).write_text("% Generated by scripts/pandemic_supp_note20.py from the stored summaries; do not edit.\n" + tex)
    hd = "<p><b>Development region: every design that ran</b> (variant infections averted, %; number of seeds in brackets)</p><table class='t'><tr><th>Design (code name)</th><th>Model</th><th>64</th><th>256</th><th>1,024</th></tr>" + "".join(
        "<tr><td>" + design + "</td><td>" + model + "</td>" + "".join(f"<td>{(d[n][0].lstrip('+') + ' (' + str(d[n][1]) + ')') if n in d else ''}</td>" for n in ("64", "256", "1024")) + "</tr>" for (design, model), d in D) + "</table>"
    (out / "supp_note20_tables.html").write_text(
        html_table(A, "Main study, P3 and P4: variant infections averted (left five columns) and all infections averted (right five), %")
        + html_table(B, "Registered confirmation P5: variant infections averted (left) and all infections averted (right), %") + hd)
    print(len(A), "main rows;", len(B), "P5 rows;", len(D), "development designs;", len(tex.split()), "words in the draft")


PROSE = r"""\subsection*{Supplementary Note 20: PandemicEnv, every study}\label{sec:supp-pandemic}
\textbf{Outcome.} The primary outcome is the reduction, against no action on the same seed, in infections with the variant by day 90; the reduction in all infections is secondary (amendment M4). The tables give every design at every size, and Supplementary Fig.~29 shows one recorded day and the confirmation.

\textbf{Main study (registered; Dallas, seeds 200 to 202).} In the first version of \naturesw{} for this task, each county's model decided its alerts, which took effect only on the county's own findings or on a quorum of two commuting partners. The prediction that the state coordinator's advantage falls with the number of counties was not supported (slope $-$3.7 points per doubling, CI $-$7.1 to 0.3). \naturesw{} led the coordinator when the state's reports stopped for part of the episode (44.3 points, CI 23.2 to 65.4; supported); the predictions for a reporting backlog and for weekly reports were not supported. With 64 counties or more, the detection program averted more than every design run by a smaller model, and Argon's state coordinator averted 80\% and 89\% with 256 and 1,024 counties. On all infections the state coordinators averted more than \naturesw{} at every size. Amendments M1 to M4 are dated in the repository.

%%TABLE_MAIN%%

\textbf{The evidence rule given to the coordinator (P3) and a published allocator (P4).} A state coordinator whose alerts had to pass \naturesw{}'s evidence rule averted 48.2 points more than the plain coordinator with 64 counties (CI 25.6 to 72.4), 4 to 9 points more than the first version of \naturesw{} with up to 64 counties and 4 to 8 points less in larger regions. The allocator after Eva\cite{bastani2021efficient} averted less than the detection program at every size.

\textbf{Second version (developed on Houston; confirmed on Dallas, seeds 300 to 302).} In the second version the mechanism raises the alert of every county it admits, a county with a finding calls its two strongest commuting partners, a called county passes the call on once, and the model decides only where teams go. The table lists every design that ran with a model during its development. On the development region the same mechanism without a model, with teams moved by a greedy program, scored as high (74.1\% and 74.9\% with 64 and 256 counties, against 72.5\% and 72.0\%). In the registered confirmation the second version averted 6.7 points more than the detection program (CI 4.6 to 9.5; supported): 19.3, 15.2, 0.6, 0.1 and $-$1.6 points with 16, 32, 64, 256 and 1,024 counties. It averted 34.9 points more than the state coordinator run by the same model (CI 22.4 to 50.3; supported), and on all infections 10.2 points less (CI 7.7 to 13.1). A later version that adds general alerts by case load is described and tested in Supplementary Note~32.

%%TABLE_DEV%%

%%TABLE_P5%%
"""

if __name__ == "__main__":
    main()
