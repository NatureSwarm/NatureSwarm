"""Text-based team task (textenv/; registrations/prereg_text_task.md).

The generator is deterministic per seed; each case's ground truth is recoverable from the union of its documents and
from no single agent's documents; the layout keeps six documents per agent and puts far pairs where registered; no
agent prompt leaks the answer (a prompt holds exactly the documents its agent reads and nothing of the hidden state);
replies are read and scored exactly."""
import copy
import itertools
from collections import Counter

import pytest


from natureswarm.textenv import cases as C  # noqa: E402
from natureswarm.textenv import team as T  # noqa: E402

SIZES = [4, 8, 16, 32, 64]


def teams(sizes=SIZES, insts=(0, 3), ts=(0, 1)):
    for n in sizes:
        for i in insts:
            for t in ts:
                if t < 64 // n:
                    yield C.make_team(n, i, t)


# ----------------------------------------------------------------------------- generator
def test_generator_is_deterministic_per_seed():
    for n in SIZES:
        a, b = C.make_team(n, 2, 0), C.make_team(n, 2, 0)
        assert [(d.text, d.holder, d.kind) for d in a.docs] == [(d.text, d.holder, d.kind) for d in b.docs]
        assert [c.roster_line() for c in a.cases] == [c.roster_line() for c in b.cases]
        assert [c.culprit for c in a.cases] == [c.culprit for c in b.cases]
        other = C.make_team(n, 3, 0)
        assert [d.text for d in other.docs] != [d.text for d in a.docs]
    assert C.make_team(8, 0, 0).seed != C.make_team(8, 0, 1).seed != C.make_team(16, 0, 0).seed


def test_names_places_and_items_are_unique_within_a_team():
    for tm in teams():
        names = [s for c in tm.cases for s in c.suspects]
        firsts = [s.split()[0] for s in names]
        lasts = [s.split()[-1] for s in names]
        assert len(set(firsts)) == len(firsts) and len(set(lasts)) == len(lasts)
        assert len({c.place for c in tm.cases}) == tm.n
        items = [it for c in tm.cases for j, it in c.items.items() if j not in (c.decoy,)]
        assert len(set(items)) == len(items)                     # the clue item is shared only by culprit and decoy


def test_each_case_has_the_registered_documents():
    for tm in teams():
        for c in tm.cases:
            ds = tm.case_docs(c.idx)
            assert len(ds) == C.DOCS_PER_CASE
            kinds = Counter(d.kind for d in ds)
            assert kinds["clue"] == 1 and kinds["inventory"] == 1 and kinds["alibi"] == 3
            assert kinds["claim"] + kinds["accusation"] == 1
            assert {d.alibi for d in ds if d.kind == "alibi"} == {c.decoy, *c.others}
            assert all(d.reliable == (d.kind in ("clue", "inventory", "alibi")) for d in ds)
            assert c.items[c.culprit] == c.items[c.decoy] == c.item
            assert all(c.items[j] != c.item for j in c.others)
            if c.mislead == "accusation":
                assert c.accused in (c.decoy, *c.others)


# ----------------------------------------------------------------------------- truth
def test_ground_truth_recoverable_from_the_union_and_from_no_single_agent():
    for tm in teams():
        for c in tm.cases:
            assert C.consistent(c, tm.docs) == {c.culprit}
            assert C.consistent(c, tm.case_docs(c.idx)) == {c.culprit}
            for a in range(tm.n):
                assert not C.sufficient(c, tm.held(a))


def test_minimal_sufficient_sets_have_three_documents_and_two_paths():
    tm = C.make_team(8, 1, 0)
    for c in tm.cases:
        ds = tm.case_docs(c.idx)
        assert not any(C.sufficient(c, list(s)) for r in (1, 2) for s in itertools.combinations(ds, r))
        three = [set(d.kind for d in s) | {f"alibi{d.alibi}" for d in s if d.kind == "alibi"}
                 for s in itertools.combinations(ds, 3) if C.sufficient(c, list(s))]
        assert len(three) == 2                                    # join path and elimination path
        assert {"clue", "inventory", "alibi", f"alibi{c.decoy}"} in three
        assert {"alibi", f"alibi{c.decoy}", f"alibi{c.others[0]}", f"alibi{c.others[1]}"} in three


def test_unreliable_documents_carry_no_weight_in_the_solver():
    tm = C.make_team(16, 0, 0)
    for c in tm.cases:
        ds = [d for d in tm.case_docs(c.idx) if d.reliable]
        assert C.consistent(c, ds) == C.consistent(c, tm.case_docs(c.idx))


# ----------------------------------------------------------------------------- layout
def test_layout_six_documents_per_agent_and_far_pairs():
    for tm in teams():
        n = tm.n
        assert all(len(tm.held(a)) == C.DOCS_PER_AGENT for a in range(n))
        far = [c for c in tm.cases if c.far]
        assert len(far) == 2 * C.far_count(n)
        assert C.far_count(4) == 0 and C.far_count(8) == 1 and C.far_count(64) == 8
        for c in tm.cases:
            ds = tm.case_docs(c.idx)
            dist = sorted(C.ring_dist(d.holder, c.idx, n) for d in ds)
            if not c.far:
                assert max(dist) <= 1
                assert C.sufficient(c, C.visible(tm, c.idx, 1))
            else:
                fp = [d for d in ds if d.far]
                assert len(fp) == 2 and {d.kind for d in fp} & {"clue", "inventory"}
                assert any(d.kind == "alibi" and d.alibi in c.others for d in fp)
                assert all(C.ring_dist(d.holder, c.idx, n) == n // 2 - 1 for d in fp)
                # nothing within N/2 - 2 steps settles a far case: two suspects stay consistent
                assert len(C.consistent(c, C.visible(tm, c.idx, n // 2 - 2))) == 2
                assert not C.sufficient(c, C.visible(tm, c.idx, T.RADIUS))


def test_far_share_is_a_quarter_from_eight_agents():
    for n in (8, 16, 32, 64):
        tm = C.make_team(n, 0, 0)
        assert sum(c.far for c in tm.cases) == n // 4


# ----------------------------------------------------------------------------- prompts: no leak
DESIGN_ROUNDS = [("coordinator", 0), ("board", 0), ("neighbour", 0), ("threshold", 0), ("threshold", 1),
                 ("threshold", 2), ("solitary", 0)]


def test_a_prompt_holds_exactly_the_documents_its_agent_reads():
    for tm in teams(sizes=[4, 8, 16]):
        for design, rnd in DESIGN_ROUNDS:
            for a in ([-1] if design == "coordinator" else range(tm.n)):
                c = T.build_call(tm, design, a, rnd, "gemini-2.5-flash-lite")
                radius = {"coordinator": None, "board": None, "neighbour": T.RADIUS, "threshold": rnd,
                          "solitary": 0}[design]
                want = {d.id for d in C.visible(tm, None if a < 0 else a, radius)}
                assert {d.id for d in c["docs"]} == want
                for d in tm.docs:
                    assert (d.text in c["user"]) == (d.id in want)


def test_prompts_do_not_depend_on_the_hidden_state():
    """Changing every hidden field (culprit, decoy, roles, kinds, reliability, far flags) leaves every prompt unchanged:
    a prompt carries only the documents' text, the roster and the instructions."""
    tm = C.make_team(8, 4, 1)
    before = {(d, a, r): T.build_call(tm, d, a, r, "gemini-3.1-flash-lite")["user"]
              for d, r in DESIGN_ROUNDS for a in ([-1] if d == "coordinator" else range(tm.n))}
    tm2 = copy.deepcopy(tm)
    for c in tm2.cases:
        c.culprit, c.decoy = c.decoy, c.culprit
        c.others = c.others[::-1]
        c.mislead, c.accused, c.far = "x", None, not c.far
    for d in tm2.docs:
        d.kind, d.reliable, d.alibi, d.far = "hidden", not d.reliable, None, not d.far
    after = {k: T.build_call(tm2, k[0], k[1], k[2], "gemini-3.1-flash-lite")["user"] for k in before}
    assert before == after


def test_no_prompt_names_roles_and_roster_order_is_shuffled():
    pos = Counter()
    for tm in teams(insts=range(6), ts=range(4)):
        for c in tm.cases:
            pos[c.culprit] += 1
        call = T.build_call(tm, "coordinator", -1, 0, "gemini-2.5-flash-lite")
        low = (call["system"] + call["user"]).lower()
        for w in ("decoy", "far pair", "reliable=", "culprit:", "guilty", "innocent:"):
            assert w not in low
    tot = sum(pos.values())
    assert all(abs(pos[j] / tot - 0.25) < 0.05 for j in range(4))


def test_solitary_and_first_threshold_round_never_suffice():
    for tm in teams():
        for c in tm.cases:
            assert not C.sufficient(c, C.visible(tm, c.idx, 0))


def test_the_prompts_are_parallel_across_designs():
    tm = C.make_team(8, 0, 0)
    sys_ = {d: T.build_call(tm, d, -1 if d == "coordinator" else 0, 0, "gemini-2.5-flash-lite")["system"]
            for d in T.DESIGNS}
    rules = sys_["board"].split("\n\n")[:2]
    assert all(s.split("\n\n")[:2] == rules for s in sys_.values())          # same task and rules of evidence
    assert T.ROLE["coordinator"] in sys_["coordinator"]


# ----------------------------------------------------------------------------- reading and scoring
def _tm():
    return C.make_team(8, 0, 0)


def test_read_name_full_surname_first_and_order():
    tm = _tm()
    c = tm.cases[2]
    s0, s1 = c.suspects[0], c.suspects[1]
    assert T.read_name(tm, 2, s0) == ("name", 0)
    assert T.read_name(tm, 2, s0.split()[-1] + ".") == ("name", 0)
    assert T.read_name(tm, 2, s1.split()[0]) == ("name", 1)
    assert T.read_name(tm, 2, f"{s1}, not {s0}") == ("name", 1)          # the first-mentioned suspect counts
    assert T.read_name(tm, 2, f"the culprit is {s0.upper()}") == ("name", 0)
    assert T.read_name(tm, 2, "ASK") == ("ask", None)
    assert T.read_name(tm, 2, "ask.") == ("ask", None)
    assert T.read_name(tm, 2, tm.cases[3].suspects[0]) == ("cross", None)
    assert T.read_name(tm, 2, "unknown") == ("invalid", None)


def test_parse_reply_last_line_counts_markdown_and_missing():
    tm = _tm()
    c0, c1 = tm.cases[0], tm.cases[1]
    txt = (f"Thinking: CASE 1: {c0.suspects[1]} looks likely.\n**CASE 1:** {c0.suspects[2]}\n"
           f"case 2 - {c1.suspects[3].split()[-1]}\n")
    out = T.parse_reply(tm, txt, [0, 1, 2])
    assert out[0] == ("name", 2) and out[1] == ("name", 3) and out[2] == ("missing", None)
    assert T.parse_reply(tm, "", [0]) == {0: ("missing", None)}
    assert T.parse_reply(tm, "CASE 9: x", [0]) == {0: ("missing", None)}


def test_scoring_is_exact_and_error_types():
    tm = _tm()
    for k, c in enumerate(tm.cases):
        assert T.error_type(tm, k, "name", c.culprit) == "correct"
        assert T.error_type(tm, k, "name", c.decoy) == "decoy"
        for j in c.others:
            want = "accused" if (c.mislead == "accusation" and c.accused == j) else "other"
            assert T.error_type(tm, k, "name", j) == want
        assert T.error_type(tm, k, "missing", None) == "missing"


def _policy_answer(which):
    def pol(team, call):
        out = []
        for k in call["cases"]:
            c = team.cases[k]
            j = {"culprit": c.culprit, "decoy": c.decoy}[which]
            out.append(f"CASE {c.number}: {c.suspects[j]}")
        return "\n".join(out)
    return pol


@pytest.mark.parametrize("design", T.DESIGNS)
def test_episode_scores_exactly(design):
    tm = C.make_team(8, 2, 0)
    for which, acc in (("culprit", 1.0), ("decoy", 0.0)):
        rec = T.run_episode(tm, design, "m", T.Caller(None, "m", policy=_policy_answer(which)))
        assert rec["accuracy"] == acc
        assert len(rec["cases"]) == tm.n
        assert all(r["correct"] == (which == "culprit") for r in rec["cases"])
        assert all(r["error"] == ("correct" if which == "culprit" else "decoy") for r in rec["cases"])
        assert len(rec["calls"]) == (1 if design == "coordinator" else tm.n)


def test_threshold_asks_then_reads_further_and_must_answer():
    tm = C.make_team(16, 0, 0)
    rec = T.run_episode(tm, "threshold", "m", T.Caller(None, "m", policy=T.oracle_policy(0)))
    by = Counter(r["round"] for r in rec["cases"])
    assert by[0] == 0 and by[1] == 12 and by[2] == 4                     # local cases at radius 1, far ones at 2
    assert len(rec["calls"]) == 16 + 16 + 4
    assert all(r["correct"] for r in rec["cases"] if not r["far"])
    always_ask = lambda team, call: "\n".join(f"CASE {team.cases[k].number}: ASK" for k in call["cases"])
    rec = T.run_episode(tm, "threshold", "m", T.Caller(None, "m", policy=always_ask))
    assert len(rec["calls"]) == 3 * 16 and all(r["round"] == 2 and r["error"] == "ask" for r in rec["cases"])
    assert rec["accuracy"] == 0.0


def test_oracle_information_ceiling():
    tm = C.make_team(32, 1, 0)
    for d, want in (("coordinator", 1.0), ("board", 1.0)):
        rec = T.run_episode(tm, d, "m", T.Caller(None, "m", policy=T.oracle_policy(0)))
        assert rec["accuracy"] == want and all(r["sufficient"] for r in rec["cases"])
    rec = T.run_episode(tm, "neighbour", "m", T.Caller(None, "m", policy=T.oracle_policy(0)))
    assert all(r["sufficient"] == (not r["far"]) for r in rec["cases"])
    assert all(r["n_consistent"] == 2 for r in rec["cases"] if r["far"])
    rec = T.run_episode(tm, "solitary", "m", T.Caller(None, "m", policy=T.oracle_policy(0)))
    assert not any(r["sufficient"] for r in rec["cases"])


def test_reply_budget_seeds_and_reasoning_settings():
    tm = C.make_team(16, 0, 0)
    assert T.build_call(tm, "coordinator", -1, 0, "gemini-2.5-flash-lite")["budget"] == 2000 + 150 * 16
    assert T.build_call(tm, "board", 3, 0, "gemini-2.5-flash-lite")["budget"] == 2150
    assert T.build_call(tm, "coordinator", -1, 0, T.ARGON)["budget"] == 8000 + 150 * 16
    seeds = {T.build_call(tm, d, a, r, "m")["seed"] for d, r in DESIGN_ROUNDS for a in range(3)}
    assert len(seeds) == len(DESIGN_ROUNDS) * 3
    assert T.thinking("gemini-2.5-flash-lite") == 0 and T.thinking("or/openai/gpt-oss-20b") == "low"
    assert T.thinking("gemini-3.1-flash-lite") is None and T.thinking(T.ARGON) is None
