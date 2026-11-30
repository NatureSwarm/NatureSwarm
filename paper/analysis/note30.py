#!/usr/bin/env python3
"""Round 28: Supplementary Note 30 from stored results only (no model call). Writes
paper_nmi/notes/round28/supp_note30_review_r28.tex (install_r28.py copies it to paper_nmi/sections/) and note30.json.

  (a) coordinators split by district and the two-level coordinator in the growing-team worlds
      (experiments/RESULTS_NC.md, 'Competent centres and a same-model comparison', registered test C3);
  (b) the default setting of NatureSwarm (neighbour sharing, fading after 10 time steps) on new seeds, 8 to 128 drones,
      against the coordinator and response-threshold drones (experiments/nc/v41/adaptive_mosaic and
      experiments/nc/adaptive_m2, arms con-f10, hierarchy, threshold2-v2);
  (c) the switches of NatureSwarm with a coordinator in teams of eight without a failure and with false reports
      (router.reasons of the same studies' 'adaptive' episodes);
  (d) corrected response-threshold drones, the coordinator and NatureSwarm under the three RescueEnv disruptions
      (same studies; score on the disruption mission minus score on rescue-clustered, same seed);
  (e) hospital transfers in the second PandemicEnv task (experiments/RESULTS_NC.md, 'SurgeEnv at scale', registered).
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import glob
import json
import re
import statistics as st
from pathlib import Path

HERE = paper_root() / "paper_nmi/notes/round28"
ROOT = HERE.parents[2]
RES = (ROOT / "experiments/RESULTS_NC.md").read_text()
NS = "\\naturesw{}"
STUDIES = {"gemini-2.5-flash-lite": ROOT / "experiments/nc/v41/adaptive_mosaic/episodes/gemini-2.5-flash-lite",
           "gemini-3.1-flash-lite": ROOT / "experiments/nc/adaptive_m2/episodes/gemini-3.1-flash-lite",
           "or_openai_gpt-oss-20b": ROOT / "experiments/nc/v41/adaptive_mosaic/episodes/or_openai_gpt-oss-20b"}
MLAB = {"gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
        "or_openai_gpt-oss-20b": "gpt-oss 20B"}
SIZES = [8, 16, 32, 64, 128]


def section(head):
    i = RES.index(head)
    j = RES.find("\n## ", i + 5)
    return RES[i:j if j > 0 else None]


def mdrows(text):
    for ln in text.splitlines():
        if ln.startswith("|") and not ln.startswith("|---"):
            yield [c.strip() for c in ln.strip("|").split("|")]


# ---------------------------------------------------------------- (a)
def split_coordinators():
    S = section("## Competent centres and a same-model comparison")
    simple = S[S.index("**Simple world**"):S.index("**Complex world**")]
    complex_ = S[S.index("**Complex world**"):S.index("By model")]
    want = {"raw-report coordinator": "Coordinator", "two-level coordinator": "Two-level coordinator",
            "state-table coordinator": "State-table coordinator", "sharded coordinator": "Coordinators for each district",
            "threshold drones": "Response-threshold drones", "best decentralized design": "Best decentralized design"}
    tab = {}
    for name, part in (("simple", simple), ("complex", complex_)):
        for r in mdrows(part):
            if r[0] in want and r[1] == "mean of the three cheap models":
                tab.setdefault(r[0], {})[name] = [float(x) for x in r[2:7]]
    rows = {want[k]: [round(50 * (a + b), 1) for a, b in zip(v["simple"], v["complex"])] for k, v in tab.items()}
    c3 = next(r for r in mdrows(S) if r[0] == "C3")
    est = re.match(r"([-+]\d\.\d+) \[([-+]\d\.\d+), ([-+]\d\.\d+)\]", c3[3]).groups()
    c3v = [round(100 * float(x), 1) for x in est]
    assert rows["Coordinators for each district"][-1] == 65.5 and rows["Two-level coordinator"][-1] == 59.4
    assert rows["Coordinator"][-1] == 41.3 and rows["Response-threshold drones"][-1] == 79.2
    assert c3v == [-13.7, -15.4, -12.1] and c3[5] == "18 / 0", (c3v, c3[5])
    assert 10.5 <= rows["Coordinator"][0] - rows["State-table coordinator"][0] <= 11.5     # 'about 11 points'
    return rows, c3v


# ---------------------------------------------------------------- episodes of the adaptive studies
def scores(model, cond, arm):
    return {int(Path(f).stem[1:]): json.load(open(f)) for f in glob.glob(str(STUDIES[model] / cond / arm / "s*.json"))}


def default_setting():
    out = {}
    for m in STUDIES:
        for arm in ("con-f10", "hierarchy", "threshold2-v2"):
            v = []
            for n in SIZES:
                s = [e["score"] for w in ("simple", "complex") for e in scores(m, f"span-{w}-{n}", arm).values()]
                v.append(round(100 * st.mean(s), 1) if s else None)
                if s:
                    assert len(s) == 6, (m, arm, n, len(s))
            out[(m, arm)] = v
    assert out[("gemini-2.5-flash-lite", "con-f10")] == [81.9, 84.0, 85.8, 79.2, 81.5]
    assert out[("gemini-2.5-flash-lite", "hierarchy")][-1] == 47.1
    return out


def switches():
    reasons, drones, total = {}, 0, 0
    for m in ("gemini-2.5-flash-lite", "gemini-3.1-flash-lite"):
        for cond in ("rescue-clustered", "rescue-misinfo"):
            for e in scores(m, cond, "adaptive").values():
                r = e.get("router") or {}
                for x in r.get("reasons", []):
                    reasons[x] = reasons.get(x, 0) + 1
                drones += r.get("drones_switched", 0)
                total += e["n"]
    assert set(reasons) == {"silence"}, reasons
    return reasons, drones, total


def disruptions():
    out = {}
    for m in ("gemini-2.5-flash-lite", "gemini-3.1-flash-lite"):
        for arm in ("threshold2-v2", "hierarchy", "con-f10"):
            base = {s: e["score"] for s, e in scores(m, "rescue-clustered", arm).items()}
            row = []
            for cond in ("rescue-basefail", "rescue-blackout", "rescue-misinfo"):
                d = [100 * (e["score"] - base[s]) for s, e in scores(m, cond, arm).items() if s in base]
                row.append((round(st.mean(d), 1), len(d)) if d else None)
            out[(m, arm)] = row
    assert [x[0] for x in out[("gemini-2.5-flash-lite", "threshold2-v2")]] == [1.9, -1.9, -3.7]
    return out


# ---------------------------------------------------------------- (e)
def surge():
    S = section("## SurgeEnv at scale: 16 to 1,024 hospitals (registered)")
    rows = [r for r in mdrows(S) if re.match(r"(AZ|CA|TX) \d+", r[0])]
    head = next(r for r in mdrows(S) if r[0] == "region, N")
    h1 = re.search(r"H1 \(primary\): coordinator minus swarm, slope per doubling of N \(16 to 1,024\): "
                   r"([-+]\d\.\d+) \[([-+]\d\.\d+), ([-+]\d\.\d+)\]", S).groups()
    assert h1 == ("+0.187", "+0.084", "+0.298"), h1
    spend = re.search(r"Spend: (\d+) model episodes \((\d+) Argon\), ([\d,]+) calls, US\$([\d.]+)", S).groups()
    return head, rows, h1, spend


# ---------------------------------------------------------------- (f) code-only versions, (g) real-time worlds
def code_only():
    S = section("## v45 S5: code-only decentralized baseline (pre-registered)")
    out = {}
    for r in mdrows(S):
        if r[0] in ("K1", "K2", "K3"):
            m = re.match(r"([-+]\d\.\d+) \[([-+]\d\.\d+), ([-+]\d\.\d+)\]", r[3])
            out[r[0]] = ([round(100 * float(x), 1) for x in m.groups()], r[5], r[1])
    assert out["K3"][0][0] == 13.4 and out["K3"][1] == "24/0" and out["K2"][0][0] == -2.7, out
    return out


def realtime_solitary():
    out = {}
    for f in glob.glob(str(ROOT / "experiments/nc/realistic/**/*.json"), recursive=True):
        try:
            d = json.load(open(f))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(d, dict) or "result" not in d or d.get("model") != "gemini-2.5-flash-lite":
            continue
        if d.get("org") in ("solitary", "hierarchy", "roost-v1") and d.get("condition") == "realistic" \
                and re.match(r"rt-(clustered|wildfire)-(32|64)$", str(d.get("mission"))):
            out.setdefault((d["mission"], d["org"]), []).append(d["result"]["score"])
    res = {k: round(100 * st.mean(v), 1) for k, v in out.items()}
    sol = [v for (m, dsg), v in res.items() if dsg == "solitary"]
    assert len(sol) == 4 and min(sol) == 92.6 and max(sol) == 100.0, res
    return res


def cell(v):
    return "--" if v is None else f"{v:.1f}"


def sgn(v):
    return f"{v:+.1f}".replace("-", "$-$")


def tex():
    rows, c3 = split_coordinators()
    dflt = default_setting()
    reasons, sw, tot = switches()
    dis = disruptions()
    head, srows, h1, spend = surge()
    DR = json.loads((ROOT / "experiments/nc/r28_district/results.json").read_text())
    assert not DR["missing"] and DR["tests"]["H2"]["supported"] and DR["tests"]["H3"]["supported"]
    K = code_only()
    RT = realtime_solitary()
    L = ["% Generated by paper_nmi/notes/round28/note30.py from stored results; do not edit.",
         "\\subsection*{Supplementary Note 30: Split coordinators, the default setting of \\naturesw{} and hospital "
         "transfers}\\label{sec:supp-r28}",
         "This note collects results that answer questions about the comparisons in the main text. All come from "
         "stored episodes, except the coordinators for each district with the standard prompt, which were registered "
         "and run for this revision.",
         "",
         "\\textbf{Coordinators for each district.} Two registered studies split the coordinator by district; in both, "
         "the coordinators of all districts ran side by side at the standard coordinator's decision times and each "
         "ordered only its own district's idle drones. In the first (paper\\_nc/notes/prereg\\_competent\\_centre.md), "
         "each read a compact table of its district and a one-line summary of the others. In the second, run for this "
         "revision (paper\\_nc/notes/prereg\\_r28\\_district\\_coord.md; rescueenv/district\\_coord.py), each read the "
         "standard coordinator prompt restricted to its own district, which with one district is the eight-drone "
         "coordinator's prompt word for word; gpt-oss 20B could not be run (amendment A1), so the second study used the "
         "two Gemini models. A two-level coordinator, with a group coordinator for each district under a top "
         "coordinator, ran in the span-of-control study. Victims rescued (\\%), means of both world types and seeds 0 to "
         "2, first over the three smaller models:",
         "",
         "\\begin{center}\\footnotesize\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{lrrrrr}", "\\toprule", "Design & 8 & 16 & 32 & 64 & 128 \\\\", "\\midrule"]
    for k in ("Coordinator", "State-table coordinator", "Two-level coordinator", "Coordinators for each district",
              "Response-threshold drones", "Best decentralized design"):
        lab = "District coordinators, compact table" if k == "Coordinators for each district" else k
        L.append(lab + " & " + " & ".join(cell(v) for v in rows[k]) + " \\\\")
    L += ["\\midrule", "\\multicolumn{6}{l}{Gemini 2.5 Flash-Lite and Gemini 3.1 Flash-Lite} \\\\"]
    for k, lab in (("coordinator", "Coordinator"), ("district coordinators", "District coordinators, standard prompt"),
                   ("response-threshold drones", "Response-threshold drones")):
        L.append(lab + " & " + " & ".join(cell(DR["by_size"][k][str(n)]) for n in SIZES) + " \\\\")
    T = DR["tests"]
    sec = DR["secondary"]
    L += ["\\bottomrule", "\\end{tabular}\\end{center}",
          f"With 128 drones, the district coordinators reading a compact table rescued {sgn(c3[0])} points (95\\% CI "
          f"{sgn(c3[1])} to {sgn(c3[2])}) against the best decentralized design of each condition, lower in all 18 "
          "combinations of model, world and seed (registered test C3, supported); the compact table cost the single "
          "coordinator about 11 points already with eight drones. With the standard prompt, the district coordinators "
          f"matched response-threshold drones with 128 drones ({sgn(100 * T['H2']['est'])} points, 95\\% CI "
          f"{sgn(100 * T['H2']['lo'])} to {sgn(100 * T['H2']['hi'])}; registered test H2, non-inferiority at 5 points, "
          f"supported) and lost {-sec['slope, district coordinators']:.1f} points per doubling from 8 to 128 drones, against "
          f"{-sec['slope, coordinator']:.1f} for the single coordinator ({sgn(100 * T['H1']['est'])}, 95\\% CI "
          f"{sgn(100 * T['H1']['lo'])} to {sgn(100 * T['H1']['hi'])}; the registered test H1, a loss under 3 points per "
          "doubling, was not supported because the interval reaches beyond it). In the coupled world with 64 drones, "
          "where three quarters of the victims of each donor district lie in a neighbouring hotspot, they rescued "
          f"{DR['coupled_c75_64']['district coordinators']:.1f}\\% against "
          f"{DR['coupled_c75_64']['NatureSwarm, neighbour sharing']:.1f}\\% for {NS} with neighbour sharing "
          f"({sgn(100 * T['H3']['est'])} points, 95\\% CI {sgn(100 * T['H3']['lo'])} to {sgn(100 * T['H3']['hi'])}; "
          f"registered test H3, supported), {DR['coupled_c75_64']['coordinator']:.1f}\\% for the single coordinator and "
          f"{DR['coupled_c75_64']['response-threshold drones']:.1f}\\% for response-threshold drones: no district "
          f"coordinator could send drones into another district. The study cost US\\${DR['api_usd']:.2f}.", "",
          f"\\textbf{{The default setting of {NS} on new seeds.}} Registered studies (paper\\_nc/notes/"
          "prereg\\_adaptive\\_mosaic.md and prereg\\_adaptive\\_second\\_model.md) ran "
          f"{NS} with neighbour sharing and fading after 10 time steps, the coordinator and response-threshold drones on "
          "seeds 600 to 602 in the growing-team worlds. Victims rescued (\\%), means of both world types:", "",
          "\\begin{center}\\footnotesize\\setlength{\\tabcolsep}{4pt}",
          "\\begin{tabular}{llrrrrr}", "\\toprule", "Model & Design & 8 & 16 & 32 & 64 & 128 \\\\", "\\midrule"]
    for m in STUDIES:
        for arm, lab in (("con-f10", NS), ("hierarchy", "Coordinator"), ("threshold2-v2", "Response-threshold drones")):
            v = dflt[(m, arm)]
            if any(x is not None for x in v):
                L.append(f"{MLAB[m] if arm == 'con-f10' else ''} & {lab} & " + " & ".join(cell(x) for x in v) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}\\end{center}", "",
          f"\\textbf{{Switches of {NS} with a coordinator in teams of eight.}} In the same studies, with Gemini 2.5 "
          f"Flash-Lite and Gemini 3.1 Flash-Lite, {sw} of {tot} drones switched without a failure or with false reports "
          "(missions rescue-clustered and rescue-misinfo). Every switch came from a drone that had heard nothing from "
          "the base for six time steps while searching out of its radio range; the base never handed over the whole "
          "team, as nine idle drones cannot queue in a team of eight and no reply had half of its orders unusable.", "",
          "\\textbf{Corrected response-threshold drones under the disruptions.} Score change (points) on the three "
          "RescueEnv disruption missions against rescue-clustered on the same seed (seeds 600 to 605):", "",
          "\\begin{center}\\footnotesize\\setlength{\\tabcolsep}{4pt}",
          "\\begin{tabular}{llrrr}", "\\toprule", "Model & Design & Base silent & Radio loss & False reports \\\\",
          "\\midrule"]
    for m in ("gemini-2.5-flash-lite", "gemini-3.1-flash-lite"):
        first = True
        for arm, lab in (("threshold2-v2", "Response-threshold drones (corrected)"), ("hierarchy", "Coordinator"),
                         ("con-f10", NS)):
            r = dis[(m, arm)]
            if all(x is None for x in r):
                continue
            assert all(x[1] == 6 for x in r), (m, arm, r)          # seeds 600 to 605
            L.append(f"{MLAB[m] if first else ''} & {lab} & "
                     + " & ".join("--" if x is None else sgn(x[0]) for x in r) + " \\\\")
            first = False
    L += ["\\bottomrule", "\\end{tabular}\\end{center}", "",
          "\\textbf{Reading by the same model.} With 128 drones in the growing-team worlds (three smaller models, both "
          "world types, seeds 0 to 2), response-threshold drones read 1.31 million prompt tokens per episode in all and "
          "the coordinator run by the same model 0.40 million; giving the coordinator the drones' token budget or "
          "number of calls did not stop its decline (Fig.~4d), and 0.39\\% of the coordinators' order lines were "
          "unreadable (Supplementary Note~22).", "",
          "\\textbf{Programs on the same options.} A registered study (paper\\_nc/notes/prereg\\_v45\\_code-only-baseline.md; "
          "Gemini 2.5 Flash-Lite; growing-team worlds, test seeds) ran each design's options through a short program "
          "instead of the model. The model's score minus the program's was "
          f"{sgn(K['K2'][0][0])} points (95\\% CI {sgn(K['K2'][0][1])} to {sgn(K['K2'][0][2])}) for response-threshold drones "
          f"over 8 to 128 drones and {sgn(K['K3'][0][0])} points ({sgn(K['K3'][0][1])} to {sgn(K['K3'][0][2])}) for {NS} "
          "with neighbour sharing over 16 to 128 drones, positive in all 24 conditions. With 64 and 128 drones, the "
          "model's coordinator rescued "
          f"{-K['K1'][0][0]:.1f} points fewer ({-K['K1'][0][2]:.1f} to {-K['K1'][0][1]:.1f}) than response-threshold drones run "
          "by a program.", "",
          "\\textbf{The real-time worlds.} The real-time worlds keep one area of 35 by 35 cells with one base and 18 victims "
          "at every team size. With slow, lossy links and Gemini 2.5 Flash-Lite (three seeds), drones that share nothing "
          "rescued " + ", ".join(f"{RT[(m, 'solitary')]:.1f}\\%" for m in ("rt-clustered-32", "rt-clustered-64", "rt-wildfire-32", "rt-wildfire-64"))
          + " of the victims in the clustered world with 32 and 64 drones and the wildfire world with 32 and 64 drones, "
          "against " + ", ".join(f"{RT[(m, 'hierarchy')]:.1f}\\%" for m in ("rt-clustered-32", "rt-clustered-64", "rt-wildfire-32", "rt-wildfire-64"))
          + " for the coordinator, so these worlds measure what waiting costs a coordinator.", "",
          "\\textbf{Hospital transfers.} The second PandemicEnv task (registered, paper\\_nc/notes/"
          "prereg\\_surge\\_span.md) follows hospitals around the largest hospital of Arizona, California and Texas "
          "for 56 days from 1 December 2020 with the weekly hospital capacity reports of the US Department of Health "
          "and Human Services. A transfer centre reads every hospital's report of the day before and the requests of "
          f"hospitals at 95\\% of their beds or more and orders all transfers in one call; in {NS}, each such hospital "
          "decides its own transfers from records that its six nearest hospitals pass on each evening, and records "
          "older than four days fade; on a shared board, it reads the reports of every hospital within range. Overflow, "
          "patient-days above bed capacity per 100 beds per day (lower is better); rules are means of seeds 0 to 2, "
          "designs run by models used seed 0:", "",
          "\\begin{center}\\footnotesize\\setlength{\\tabcolsep}{3pt}",
          "\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
          " & & & Linear & \\multicolumn{3}{c}{Gemini 2.5 Flash-Lite} & \\multicolumn{2}{c}{Gemini 3.1 Flash-Lite} & "
          "Argon \\\\",
          "Region, hospitals & None & Nearest & program & Centre & Board & " + NS + " & Centre & " + NS
          + " & centre \\\\", "\\midrule"]
    assert head[1:] == ["none", "nearest", "daily LP", "2.5 FL coord", "2.5 FL board", "2.5 FL swarm", "3.1 FL coord",
                        "3.1 FL swarm", "Argon coord"], head
    for r in srows:
        reg, n = r[0].split()
        L.append(f"{reg} {int(n):,} & " + " & ".join(x if x != "-" else "--" for x in r[1:]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}\\end{center}",
          f"The registered primary test held: the transfer centre's overflow minus that of {NS} rose by "
          f"{h1[0]} patient-days per 100 beds per day with each doubling of the network (95\\% CI {h1[1]} to {h1[2]}), "
          "positive in all six combinations of region and model. Argon's transfer centre, run with 256 and 1,024 "
          "hospitals in Arizona and California, had as little overflow as the smaller models' designs or less. The "
          f"study ran {spend[0]} episodes with models ({spend[1]} with Argon), {spend[2]} calls, for US\\${spend[3]}."]
    return "\n".join(L) + "\n", dict(split=rows, c3=c3, switches=[reasons, sw, tot], h1=h1)


if __name__ == "__main__":
    t, j = tex()
    (HERE / "supp_note30_review_r28.tex").write_text(t)
    (HERE / "note30.json").write_text(json.dumps({k: v for k, v in j.items()}, indent=1, default=str))
    print(t)
