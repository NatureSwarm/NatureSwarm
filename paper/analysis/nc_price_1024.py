#!/usr/bin/env python3
"""List price of an episode with 128 to 1,024 drones, derived from the stored frontier-span study (no new run): the
frontier model's coordinator against the smaller model's local designs. Reads the table "### Tokens, cost and spend
(secondary S5)" of experiments/RESULTS_NC.md and writes the section "## Price of an episode with 128 to 1,024 drones".

  python3 scripts/nc_price_1024.py
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
from pathlib import Path

ROOT = paper_root()
RES = ROOT / "experiments/RESULTS_NC.md"
HEAD = "## Price of an episode with 128 to 1,024 drones (derived from stored episodes; no new run)"
NAME = {"A": "Gemini 4 Argon's coordinator", "Mc": "neighbour-only NatureSwarm, Gemini 2.5 Flash-Lite",
        "T": "response-threshold drones, Gemini 2.5 Flash-Lite"}


def main():
    body = RES.read_text()
    sec = body.split("## Where a frontier centre's span ends (pre-registered)", 1)[1]
    sec = sec.split("### Tokens, cost and spend (secondary S5)", 1)[1].split("Engineering calls", 1)[0]
    T = {}
    for line in sec.splitlines():
        c = [x.strip() for x in line.strip("|").split("|")]
        if len(c) > 8 and c[0] == "main" and c[1] in NAME and c[3].isdigit() and int(c[3]) >= 128:
            T[(c[1], c[2], int(c[3]))] = (float(c[6].replace(",", "")), float(c[8]))
    md = [HEAD, "",
          "Source: the frontier-span study's table 'Tokens, cost and spend (secondary S5)', main stage. List prices: "
          "US$2 / US$10 per million prompt / output tokens for Gemini 4 Argon, US$0.10 / US$0.40 for Gemini 2.5 "
          "Flash-Lite. Mean per episode of the cell (three seeds; one in the simple world with 1,024 drones). Used by "
          "Fig. 2g of the Nature Machine Intelligence version (mean of the two worlds).", "",
          "| world | drones | coordinator (US$) | NatureSwarm (US$) | threshold (US$) | NatureSwarm / coordinator | "
          "prompt tokens, NatureSwarm / coordinator |", "|---|---|---|---|---|---|---|"]
    for w in ("simple", "complex", "mean of the two worlds"):
        for n in (128, 256, 512, 1024):
            def val(arm, k):
                if w.startswith("mean"):
                    if (arm, "simple", n) not in T:
                        return None
                    return (T[(arm, "simple", n)][k] + T[(arm, "complex", n)][k]) / 2
                return T[(arm, w, n)][k] if (arm, w, n) in T else None
            a, m, t = val("A", 1), val("Mc", 1), val("T", 1)
            md.append(f"| {w} | {n:,} | {a:.2f} | {m:.2f} | {'-' if t is None else f'{t:.2f}'} | {m / a:.2f} | "
                      f"{val('Mc', 0) / val('A', 0):.1f} |")
    md.append("")
    text = "\n".join(md)
    print(text)
    if HEAD in body:
        head, rest = body.split(HEAD, 1)
        nxt = rest.find("\n## ")
        body = head + text + (rest[nxt + 1:] if nxt >= 0 else "")
    else:
        body = body.rstrip("\n") + "\n\n" + text
    RES.write_text(body)


if __name__ == "__main__":
    main()
