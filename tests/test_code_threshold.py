"""Code-only response-threshold drones (rescueenv/code_threshold.py; v45 S5 code-only-baseline, arm CT).

Checks: the parser reads threshold2-v2 prompts of the standard missions and of multi-district span worlds with no
fallback; places are converted to absolute cells by their named base; the stimuli follow threshold2-v2's definitions
(posted, 0 when out of range or the base is down, 10 for local victims); the response rule is classic.py's.
Development seed 4580 only (never a test seed).
"""
import random
from types import SimpleNamespace

import pytest


from natureswarm.rescueenv import code_threshold as CT  # noqa: E402
from natureswarm.rescueenv.classic import TRAPPED_ALONE  # noqa: E402

SYS = ("You fly up to 3 cells per tick and spot victims within 2 cells. You have a personal threshold for each task: "
       "take on a task when its stimulus clearly exceeds your threshold.")


def dec(prompt, n):
    return SimpleNamespace(prompt=prompt, system=SYS, n_options=n, default=n, fields=("DECISION",), want_message=False)


def prompt(head, stim, opts, local=""):
    body = "\n".join(f"{i + 1}. {o}" for i, o in enumerate(opts))
    return (f"Tick 14 of 60. Battery: 16 ticks of flight left.\n{head}\nYou have rescued 0 victims so far.\n"
            f"Fire: nothing is burning now.\nSince your last decision: You arrived.\n{stim}{local}Options:\n{body}\n\n"
            "Think briefly.\nDECISION: <option number>")


SPAN_HEAD = ("You are 1 east, 11 north of base B1 (B1 outer north area), 11 cells from base B1 (4 ticks of flight). "
             "You are within radio range of the base network.")
SPAN_STIM = "Task stimuli posted by base B1 for its district (0-10): search 3, rescue 10, relay 3.\nYour thresholds: search 3.0, rescue 5.8, relay 8.0.\n"


def test_places_and_areas():
    assert CT.xy("6 east, 10 north of base") == (6, 10)
    assert CT.xy("6 east, 10 north of base A1") == (6, 10)
    assert CT.xy("2 west, 3 south of base C2") == (68, 32)
    assert CT.home_of("2 west, 3 south of base C2") == (70, 35)
    k, cen, size, home = CT.area("B1 inner north")
    k0, cen0, size0, home0 = CT.area("inner north")
    assert home == (35, 0) and home0 == (0, 0) and size == size0 and cen == (cen0[0] + 35, cen0[1])
    with pytest.raises(CT.ParseError):
        CT.area("B1 middle north")


def test_span_prompt_parses_and_rescues_nearest():
    opts = ["Search the B1 inner west area (you have seen 2% of its cells; the base has seen 47% of it)",
            "Search the B1 outer east area (you have seen 16% of its cells; the base has seen 9% of it)",
            "Go to the site 6 east, 10 north of base B1 and rescue the victims there (4 waiting, 2 of them trapped and "
            "needing two drones when you last saw it at tick 13; 5 cells from you)",
            "Go to the site 12 east, 2 south of base B1 that the base reports (3 waiting, 3 of them trapped and needing "
            "two drones at tick 13; 13 cells from you; fire 0 cells from it)",
            "Hold position here as a radio relay for 8 ticks", "Return to base to recharge"]
    d = dec(prompt(SPAN_HEAD, SPAN_STIM, opts), len(opts))
    st = CT.State(d)
    assert st.pos == (36, 11) and st.connected
    assert st.stim == {"search": 3.0, "rescue": 10.0, "relay": 3.0}
    assert [o.kind for o in st.opts] == ["search", "search", "site", "base", "relay", "return"]
    assert st.opts[1].posted == 0.09 and st.opts[1].value == 0.16
    out = CT.code_threshold_policy(d, random.Random(1))
    assert out["parsed"] and out["decision"] == 3 and out["rule"] == "nearest-victims"


def test_stimuli_out_of_range_down_and_local():
    opts = ["Search the inner west area (you have seen 2% of its cells)", "Wait at base for 2 ticks"]
    head = "You are at base. You are out of radio range of the base network."
    for line in ("You are out of radio range of the base and see no task stimuli. ",
                 "The base station is down and posts no task stimuli. "):
        st = CT.State(dec(prompt(head, line + "Your thresholds: search 3.2, rescue 9.2, relay 4.3.\n", opts), 2))
        assert st.stim == {"search": 0.0, "rescue": 0.0, "relay": 0.0} and st.pos == (0, 0)
        st = CT.State(dec(prompt(head, line + "Your thresholds: search 3.2, rescue 9.2, relay 4.3.\n", opts,
                                 "Rescue stimulus where you are: 10 (you see 1 victim waiting within 5 cells).\n"), 2))
        assert st.stim["rescue"] == 10.0


def test_threshold_probability_is_classic():
    """With only a trapped-only base site and the rescue stimulus, the rescue task is taken with probability
    s^2 / (s^2 + theta^2) per draw (the other stimuli 0), as classic.py."""
    opts = ["Search the inner west area (you have seen 100% of its cells; the base has seen 100% of it)",
            "Go to the site 3 east, 4 south of base that the base reports (1 waiting, 1 of them trapped and needing "
            "two drones at tick 13; 5 cells from you)", "Return to base to recharge"]
    head = ("You are 1 east, 1 north of base (inner north-east area), 1 cells from base (1 ticks of flight). "
            "You are within radio range of the base network.")
    stim = "Task stimuli posted by the base (0-10): search 0, rescue 5, relay 0.\nYour thresholds: search 3.0, rescue 5.0, relay 8.0.\n"
    d = dec(prompt(head, stim, opts), 3)
    hits = sum(CT.code_threshold_policy(d, random.Random(i))["rule"] == "threshold-rescue" for i in range(4000))
    assert abs(hits / 4000 - 0.5) < 0.03
    assert TRAPPED_ALONE == 0.25


def test_unknown_prompt_falls_back():
    d = dec("Tick 1 of 60. nothing", 4)
    out = CT.code_threshold_policy(d, random.Random(0))
    assert out == {"decision": 4, "parsed": False, "error": out["error"]}


