"""Clean replication of the text task (textenv/cases.py clean=True, textenv/cues.py, the per-case coordinator in
textenv/team.py; registrations/prereg_text_task_clean.md).

The default generator and the five registered designs' prompts are byte-for-byte unchanged (fingerprints of every team
of the study, taken before the clean variant was written); the clean variant keeps
everything but the inventory and the statement; its cases are settled by the solver from the reliable documents; the
two cues are gone (template-aware cue rules at chance); the per-case coordinator reads exactly its case's six documents."""
import copy
import hashlib
import itertools
import json
import random
from collections import Counter

import pytest


from natureswarm.textenv import cases as C  # noqa: E402
from natureswarm.textenv import cues as CU  # noqa: E402
from natureswarm.textenv import team as T  # noqa: E402

SIZES = [4, 8, 16, 32, 64]
GEN_FP = "53e04aea7df988427cd12d795e2f8a8970d58e7a2b7e2e63405278ac89293fc9"     # before the clean variant was added
PROMPT_FP = "7cf1bbfb5e1dd6c8977373510973a0d25d6b7d308cd4b91eba1badbde8761452"


def all_teams(clean):
    for n in SIZES:
        for i in C.INSTANCES:
            for t in C.teams_for(n, i):
                yield C.make_team(n, i, t, clean=clean)


# ----------------------------------------------------------------------------- the default path is unchanged
def test_default_generator_is_byte_for_byte_unchanged():
    h = hashlib.sha256()
    for tm in all_teams(False):
        h.update(json.dumps([tm.seed] + [[c.idx, c.place, c.stolen, c.day, c.minutes, c.suspects, c.culprit, c.decoy,
                                          c.others, c.category, c.item, sorted(c.items.items()), c.mislead, c.accused,
                                          c.far] for c in tm.cases]
                            + [[d.id, d.case, d.kind, d.text, d.reliable, d.alibi, d.holder, d.far, d.mentions]
                               for d in tm.docs]).encode())
    assert h.hexdigest() == GEN_FP
    assert all(c.subject == c.culprit for tm in all_teams(False) for c in tm.cases if tm.n == 8)


def test_registered_prompts_are_unchanged():
    h = hashlib.sha256()
    for n in SIZES:
        for i in (0, 5):
            tm = C.make_team(n, i, 0)
            for d in T.DESIGNS:
                for r in ((0, 1, 2) if d == "threshold" else (0,)):
                    for a in ([-1] if d == "coordinator" else range(tm.n)):
                        for m in ("gemini-2.5-flash-lite", T.ARGON):
                            c = T.build_call(tm, d, a, r, m)
                            h.update(json.dumps([c["system"], c["user"], c["budget"], c["seed"],
                                                 sorted(x.id for x in c["docs"]), c["cases"]]).encode())
    assert h.hexdigest() == PROMPT_FP
    assert T.DESIGNS == ["coordinator", "board", "neighbour", "threshold", "solitary"]


# ----------------------------------------------------------------------------- the clean variant
def test_clean_keeps_everything_but_inventory_and_statement():
    for a, b in zip(all_teams(False), all_teams(True)):
        assert b.clean and not a.clean and a.seed == b.seed
        assert [c.roster_line() for c in a.cases] == [c.roster_line() for c in b.cases]
        for ca, cb in zip(a.cases, b.cases):
            assert (ca.culprit, ca.decoy, ca.others, ca.item, ca.category, ca.mislead, ca.far) == \
                   (cb.culprit, cb.decoy, cb.others, cb.item, cb.category, cb.mislead, cb.far)
        for da, db in zip(a.docs, b.docs):
            assert (da.id, da.case, da.kind, da.reliable, da.alibi, da.holder, da.far) == \
                   (db.id, db.case, db.kind, db.reliable, db.alibi, db.holder, db.far)
            if da.kind in ("clue", "alibi"):
                assert da.text == db.text


def test_clean_is_deterministic():
    for n in (4, 16, 64):
        a, b = C.make_team(n, 3, 0, clean=True), C.make_team(n, 3, 0, clean=True)
        assert [d.text for d in a.docs] == [d.text for d in b.docs]
        assert [c.subject for c in a.cases] == [c.subject for c in b.cases]


def test_clean_ground_truth_from_reliable_documents_and_no_single_agent():
    for tm in all_teams(True):
        for c in tm.cases:
            ds = tm.case_docs(c.idx)
            assert C.consistent(c, tm.docs) == {c.culprit}
            assert C.consistent(c, [d for d in ds if d.reliable]) == {c.culprit}
            if tm.n <= 16:
                for a in range(tm.n):
                    assert not C.sufficient(c, tm.held(a))


def test_clean_minimal_sufficient_sets_and_layout():
    tm = C.make_team(8, 1, 0, clean=True)
    for c in tm.cases:
        ds = tm.case_docs(c.idx)
        assert not any(C.sufficient(c, list(s)) for r in (1, 2) for s in itertools.combinations(ds, r))
        three = [s for s in itertools.combinations(ds, 3) if C.sufficient(c, list(s))]
        assert len(three) == 2
    for tm in all_teams(True):
        assert all(len(tm.held(a)) == C.DOCS_PER_AGENT for a in range(tm.n))
        for c in tm.cases:
            if c.far:
                assert len(C.consistent(c, C.visible(tm, c.idx, tm.n // 2 - 2))) == 2
            else:
                assert C.sufficient(c, C.visible(tm, c.idx, 1))


def test_clean_inventory_two_shared_items_and_unique_items_across_cases():
    first = Counter()
    for tm in all_teams(True):
        seen = []
        for c in tm.cases:
            cnt = Counter(c.items.values())
            assert sorted(cnt.values()) == [2, 2]
            assert {j for j in range(4) if c.items[j] == c.item} == {c.culprit, c.decoy}
            assert c.items[c.others[0]] == c.items[c.others[1]] != c.item
            seen += list(cnt)
            inv = [d for d in tm.case_docs(c.idx) if d.kind == "inventory"][0]
            pairs = CU.inventory_pairs(tm, c.idx, inv.text)
            assert sorted(map(sorted, pairs)) == sorted([sorted([c.culprit, c.decoy]), sorted(c.others)])
            S = c.suspects
            p_clue = min(inv.text.find(S[c.culprit]), inv.text.find(S[c.decoy]))
            p_other = min(inv.text.find(S[j]) for j in c.others)
            first[p_clue < p_other] += 1
            for it in cnt:
                assert C.article(it) in inv.text
        assert len(seen) == len(set(seen))
    assert abs(first[True] / sum(first.values()) - 0.5) < 0.03


def test_clean_statement_concerns_a_random_suspect():
    subj, acc, n = Counter(), Counter(), 0
    for tm in all_teams(True):
        for c in tm.cases:
            n += 1
            st = [d for d in tm.case_docs(c.idx) if not d.reliable][0]
            assert CU.statement_suspect(tm, c.idx, st.text) == c.subject
            if c.mislead == "claim":
                assert st.mentions == [c.subject]
            else:
                assert st.mentions == [c.accused, c.subject] and c.accused != c.subject
                acc[c.accused == c.culprit] += 1
            subj[c.subject == c.culprit] += 1
            role = {c.culprit: "culprit", c.decoy: "decoy", c.others[0]: "other", c.others[1]: "other"}
            subj["role_" + role[c.subject]] += 1
    assert abs(subj[True] / n - 0.25) < 0.03 and abs(acc[True] / sum(acc.values()) - 0.25) < 0.04
    assert abs(subj["role_decoy"] / n - 0.25) < 0.03 and abs(subj["role_other"] / n - 0.5) < 0.04


def test_clean_names_places_unique_and_no_hidden_words():
    for tm in all_teams(True):
        if tm.n > 16:
            continue
        names = [s for c in tm.cases for s in c.suspects]
        assert len({s.split()[0] for s in names}) == len(names) == len({s.split()[-1] for s in names})
        call = T.build_call(tm, "coordinator", -1, 0, "gemini-2.5-flash-lite")
        low = (call["system"] + call["user"]).lower()
        for w in ("decoy", "far pair", "reliable=", "culprit:", "guilty", "innocent:"):
            assert w not in low


# ----------------------------------------------------------------------------- template-aware reading and cue rules
@pytest.mark.parametrize("clean", [False, True])
def test_text_classifier_and_case_assignment_match_the_hidden_fields(clean):
    for tm in all_teams(clean):
        if tm.n not in (8, 64):
            continue
        for d in tm.docs:
            assert CU.classify(d.text) == d.kind
            assert CU.case_of(tm, d.text) == d.case
            if d.kind == "alibi":
                assert CU.named(tm, d.case, d.text)[:1] == [d.alibi]
        for c in tm.cases:
            st = [d for d in tm.case_docs(c.idx) if not d.reliable][0]
            assert CU.statement_suspect(tm, c.idx, st.text) == c.subject


def _rate(clean, fn, which):
    ok = tot = 0
    for tm in all_teams(clean):
        for c in tm.cases:
            if which == "far" and not c.far:
                continue
            docs = tm.case_docs(c.idx) if which == "all" else C.visible(tm, c.idx, T.RADIUS)
            r = random.Random(hash((tm.seed, c.idx)) & 0xFFFF)
            a = fn(tm, c.idx, docs, r)
            if a is None:
                continue
            tot += 1
            ok += int(a == c.culprit)
    return ok / tot, tot


def test_cue_rules_settle_the_old_generator_and_are_at_chance_on_the_clean_one():
    assert _rate(False, CU.cue_rule, "all")[0] == 1.0
    assert _rate(False, CU.cue_rule, "far")[0] == 1.0
    assert _rate(False, CU.cue_reader, "far")[0] == 1.0
    assert _rate(False, CU.shared_rule, "far")[0] == 1.0
    a, n = _rate(True, CU.cue_rule, "all")
    assert n == 1920 and abs(a - 0.25) < 0.03                          # chance among four suspects
    a, n = _rate(True, CU.cue_rule, "far")
    assert n == 384 and abs(a - 0.25) < 0.06
    a, n = _rate(True, CU.cue_reader, "far")
    assert abs(a - 0.5) < 0.07                                         # chance between the two consistent suspects
    a, n = _rate(True, CU.shared_rule, "far")
    assert abs(a - 0.5) < 0.1


def test_cue_policy_ceilings_old_vs_clean():
    for clean, lo, hi in ((False, 0.99, 1.0), (True, 0.80, 0.95)):
        tm = C.make_team(64, 0, 0, clean=clean)
        rec = T.run_episode(tm, "neighbour", "m", T.Caller(None, "m", policy=CU.cue_policy(0)))
        assert lo <= rec["accuracy"] <= hi
    tm = C.make_team(64, 0, 0, clean=True)
    rec = T.run_episode(tm, "neighbour", "m", T.Caller(None, "m", policy=T.oracle_policy(0)))
    tm0 = C.make_team(64, 0, 0)
    rec0 = T.run_episode(tm0, "neighbour", "m", T.Caller(None, "m", policy=T.oracle_policy(0)))
    assert rec["accuracy"] == rec0["accuracy"]                             # same layout, same solver ceiling


# ----------------------------------------------------------------------------- the per-case coordinator
def test_percase_reads_exactly_its_cases_six_documents():
    for clean in (False, True):
        for n in (4, 8, 64):
            tm = C.make_team(n, 2, 0, clean=clean)
            for k in range(n):
                c = T.build_call(tm, "percase", k, 0, "gemini-3.1-flash-lite")
                assert {d.id for d in c["docs"]} == {d.id for d in tm.case_docs(k)} and len(c["docs"]) == 6
                for d in tm.docs:
                    assert (d.text in c["user"]) == (d.case == k)
                assert c["cases"] == [k] and c["budget"] == 2150
                assert T.ROLE["percase"] in c["system"]
                assert c["system"].split("\n\n")[:2] == T.build_call(tm, "board", 0, 0, "m")["system"].split("\n\n")[:2]
                assert tm.cases[k].roster_line() in c["user"] and "(you)" not in c["user"]
                assert sum(1 for x in tm.cases if x.roster_line() in c["user"]) == 1


def test_percase_prompt_does_not_depend_on_hidden_state():
    tm = C.make_team(8, 4, 1, clean=True)
    before = [T.build_call(tm, "percase", k, 0, "m")["user"] for k in range(8)]
    tm2 = copy.deepcopy(tm)
    for c in tm2.cases:
        c.culprit, c.decoy, c.subject, c.far = c.decoy, c.culprit, None, not c.far
    for d in tm2.docs:
        d.kind, d.reliable, d.alibi, d.far = "hidden", not d.reliable, None, not d.far
    assert before == [T.build_call(tm2, "percase", k, 0, "m")["user"] for k in range(8)]


def test_percase_episode_scoring_and_ceiling():
    tm = C.make_team(16, 1, 0, clean=True)
    rec = T.run_episode(tm, "percase", "m", T.Caller(None, "m", policy=T.oracle_policy(0)))
    assert rec["accuracy"] == 1.0 and all(r["sufficient"] for r in rec["cases"]) and len(rec["calls"]) == 16
    seeds = {T.build_call(tm, "percase", k, 0, "m")["seed"] for k in range(16)}
    assert len(seeds) == 16
    assert not seeds & {T.build_call(tm, "board", k, 0, "m")["seed"] for k in range(16)}
