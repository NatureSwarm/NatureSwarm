"""[In the paper: code-only NatureSwarm drones (a model-free policy). Names: docs/name_mapping.md]

A rule-based Mosaic drone for calibrating worlds without model calls (registrations/prereg_levels_costly.md).

It reads the prompt a language-model drone of the roost (rescueenv/roost.py) reads and picks an option by simple
rules that mimic what the language-model drones were seen to do in stored episodes: stay at a site where it can
rescue, answer a call for a second drone with probability 0.85 (the answer rate of Gemini 2.5 Flash-Lite drones in the
first levels study), otherwise go to the best known site with victims one drone can rescue (more victims, fewer drones
heading there, nearer), sometimes to a site where only trapped victims wait, else search the least-seen area. It is
used only to check, before any language-model episode, that the candidate worlds can hold a social dilemma; it is not
a model of the language model and no registered test uses it.
"""
from __future__ import annotations

import re

_SITE_SELF = re.compile(r"^Go to the site (.+?) and rescue the victims there \((\d+) waiting(?:, (\d+) of them trapped "
                        r"and needing two drones)? when you last saw it at tick \d+; (you are there|(\d+) cells from you)"
                        r"(?:; (\d+) other drones? heading there or working there)?")
_SITE_ROOST = re.compile(r"^Go to the site (.+?) reported by drone \d+ \((\d+) waiting(?:, (\d+) of them trapped and "
                         r"needing two drones)? when it saw the site at tick \d+(?:; victims seen there by [^;]+)?; "
                         r"(you are there|(\d+) cells from you)(?:; (\d+) other drones? heading there or working there)?")
_SEARCH = re.compile(r"^Search the (.+?) area \(.*seen (\d+)% of its cells\)")
_CALL = re.compile(r"^- drone \d+ is waiting alone at the site (.+?) \(reported")


def _options(prompt: str) -> list:
    block = prompt.split("\nOptions:\n", 1)[1].split("\n\n", 1)[0]
    out = []
    for line in block.split("\n"):
        m = re.match(r"^(\d+)\. (.+)$", line)
        if m:
            out.append((int(m.group(1)), m.group(2)))
    return out


def heuristic_policy(d, rng) -> dict:
    opts = _options(d.prompt)
    calls = set()
    if "Calls for help in your record:\n" in d.prompt:
        for line in d.prompt.split("Calls for help in your record:\n", 1)[1].split("\n"):
            m = _CALL.match(line)
            if not m:
                break
            calls.add(m.group(1))
    sites, searches, ret = [], [], None
    for n, lab in opts:
        m = _SITE_SELF.match(lab) or _SITE_ROOST.match(lab)
        if m:
            tot, trapped = int(m.group(2)), int(m.group(3) or 0)
            dist = 0 if m.group(4) == "you are there" else int(m.group(5))
            sites.append({"n": n, "place": m.group(1), "normal": tot - trapped, "trapped": trapped, "dist": dist,
                          "heading": int(m.group(6) or 0)})
            continue
        m = _SEARCH.match(lab)
        if m:
            searches.append((int(m.group(2)), rng.random(), n))
            continue
        if lab.startswith("Return to base") or lab.startswith("Wait at base"):
            ret = n
    here = [s for s in sites if s["dist"] == 0 and (s["normal"] > 0 or (s["trapped"] > 0 and s["heading"] > 0))]
    if here:
        return {"decision": here[0]["n"]}
    called = [s for s in sites if s["place"] in calls and s["trapped"] > 0]
    if called and rng.random() < 0.85:
        return {"decision": min(called, key=lambda s: (s["dist"], s["n"]))["n"]}
    good = [s for s in sites if s["normal"] > 0]
    if good:
        best = max(good, key=lambda s: (s["normal"] / (1 + s["heading"]) / (1 + s["dist"] / 8.0), -s["n"]))
        if best["normal"] / (1 + best["heading"]) >= 0.5 or rng.random() < 0.7:
            return {"decision": best["n"]}
    trapped = [s for s in sites if s["normal"] == 0 and s["trapped"] > 0 and s["heading"] == 0]
    if trapped and rng.random() < 0.3:
        return {"decision": min(trapped, key=lambda s: (s["dist"], s["n"]))["n"]}
    if searches:
        return {"decision": min(searches)[2]}
    return {"decision": ret or len(opts)}
