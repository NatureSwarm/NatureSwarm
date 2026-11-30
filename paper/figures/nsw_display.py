"""Display name of the method in figure artwork.

The code and the stored data keep the internal name 'Mosaic' (design families, dictionary keys, file names); every text
that a figure draws shows 'NatureSwarm' instead. Importing this module patches matplotlib's Text.set_text, so every
label, title, tick label, legend entry and annotation of every figure script is renamed at draw time, and
`disp(s)` does the same for strings that other renderers (python-pptx) write.

    PYTHONPATH=scripts python3 scripts/nature_v49_fig3.py     # sitecustomize.py in scripts/ imports this module
"""
import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import os

OLD, NEW = "Mosaic", "NatureSwarm"
# Nature Machine Intelligence variants (author, 13 November 2026): the first build is named after its relay setting,
# "team-wide NatureSwarm", in place of "hand-made NatureSwarm"; the Nature Communications figures keep their labels.
NMI = os.environ.get("NATURE_FIG_STYLE", "") == "nmi"


def disp(s):
    if not isinstance(s, str):
        return s
    s = s.replace(OLD, NEW)
    if NMI:
        # v38 (author, round 6): one NatureSwarm. Its default relay is to neighbours, so "neighbour-only NatureSwarm" is
        # NatureSwarm; the first build is a relay setting; the adaptive version of v34 is the earlier one-way handover.
        s = s.replace("Hand-made", "Team-wide").replace("hand-made", "team-wide")
        s = s.replace("Team-wide NatureSwarm\n(whole-network relay)", "NatureSwarm,\nwhole-network relay")
        s = s.replace("Team-wide\nNatureSwarm", "NatureSwarm,\nwhole network")
        s = s.replace("Team-wide NatureSwarm", "NatureSwarm, whole-network relay")
        s = s.replace("team-wide NatureSwarm", "NatureSwarm, whole-network relay")
        s = s.replace("team-wide relay", "whole-network relay").replace("Team-wide relay", "Whole-network relay")
        s = s.replace("Neighbour-only\nNatureSwarm", "NatureSwarm").replace("Neighbour-only NatureSwarm", "NatureSwarm")
        s = s.replace("neighbour-only NatureSwarm", "NatureSwarm").replace("NatureSwarm, neighbour-only relay", "NatureSwarm")
        # v40 (round 7, option A): the switch is NatureSwarm with a coordinator
        s = s.replace("Adaptive NatureSwarm tracked", "NatureSwarm with a coordinator tracked")
        s = s.replace("Adaptive NatureSwarm (outlined)", "NatureSwarm with a coordinator")
        s = s.replace("Adaptive NatureSwarm", "With a coordinator").replace("adaptive NatureSwarm",
                                                                          "NatureSwarm with a coordinator")
        # round 26 (author, 23 November 2026): the settings are network-wide sharing and neighbour sharing; "relay" stays
        # only for radios that pass messages through other drones
        for a, b in (("Whole-network relay", "Network-wide sharing"), ("whole-network relay", "network-wide sharing"),
                     ("Neighbour-only relay", "Neighbour sharing"), ("neighbour-only relay", "neighbour sharing"),
                     ("Neighbour relay", "Neighbour sharing"), ("neighbour relay", "neighbour sharing"),
                     ("whole network", "network-wide sharing")):
            s = s.replace(a, b)
    return s


def install():
    import matplotlib.text as mt
    if getattr(mt.Text, "_nsw_patched", False):
        return
    orig = mt.Text.set_text

    def set_text(self, s):
        return orig(self, disp(s) if isinstance(s, str) else s)
    mt.Text.set_text = set_text
    mt.Text._nsw_patched = True


install()
