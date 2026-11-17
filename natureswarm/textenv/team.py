"""[In the paper: the designs of the text task; neighbour is neighbour exchange, threshold the evidence-threshold agents. Names: docs/name_mapping.md]

Organizations, prompts, reply parsing and scoring of the text-based team task (prereg_text_task.md).

All agents of an episode use the same model and the same rules of evidence; the five designs differ only in who reads
which documents and who decides (an agent's "report" is its six documents verbatim, written by code, as the drones'
reports were):

  coordinator  one call reads the documents of every agent and answers every case
  board        every agent reads the documents of every agent (a shared board) and answers its own case
  neighbour    agents on a ring pass every document they hold to their two neighbours for two rounds (code), then each
               reads its own documents and those of the agents up to two steps away and answers its own case
  threshold    each agent reads its own documents and answers its own case only if its reliable evidence rules out the
               other three suspects; otherwise it asks and reads the documents of the agents one step away, then two
               steps away, where it must answer (at most three calls)
  solitary     each agent reads its own documents and answers its own case

A sixth, centralised design was added for the clean replication (prereg_text_task_clean.md; not in DESIGNS, so the
registered runner and analysis are unchanged):

  percase      the coordinator, one call per case: for each case, one call reads the six documents of that case (gathered
               by code from whichever agents hold them, shown in blocks by holding agent) and answers that case

Every call: temperature 0.7, a per-call seed, the span study's reasoning setting per model (rescueenv/run.py
thinking_for: Gemini 2.5 Flash-Lite budget 0, gpt-oss low effort, others their default), reply budget
BUDGET_BASE + BUDGET_PER_CASE x cases answered in the call (Gemini 4 Argon: ARGON_BASE + BUDGET_PER_CASE x cases).
"""
from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

from natureswarm.natureenv.common import stable_seed

from .cases import VERSION, Team, consistent, ring_dist, visible

DESIGNS = ["coordinator", "board", "neighbour", "threshold", "solitary"]
EXTRA_DESIGNS = ["percase"]       # clean replication only (prereg_text_task_clean.md)
LOCAL = ["neighbour", "threshold", "solitary"]
RADIUS = 2                       # neighbour: rounds of exchange; threshold: the largest radius
BUDGET_BASE, BUDGET_PER_CASE, ARGON_BASE = 2000, 150, 8000
TEMPERATURE = 0.7
ARGON = "or/google/gemini-4-argon"

SYSTEM = (
    "You are an investigator in a team of {n} investigators who work through a set of theft cases together. In every "
    "case exactly one of four suspects committed the theft. The evidence about each case is spread over short "
    "documents, and each investigator holds only some of them.\n\n"
    "Rules of evidence:\n"
    "- Records are reliable: camera footage, phone, card and ticket records, logs, registers, and police, hospital, "
    "lab, scene and search reports.\n"
    "- What people say is not reliable: claims, statements, tips, accusations and rumours may be false, however sure "
    "they sound.\n"
    "- A suspect whom a reliable record places somewhere else at the time of the theft is innocent.\n"
    "- The culprit fits every reliable clue from the scene.\n\n"
    "{role}")

ROLE = {
    "coordinator": "You are the team's coordinator. Every investigator has sent you all of its documents, and you decide "
                   "every case for the team.",
    "board": "Every investigator has posted all of its documents on a shared board, and you can read the whole board. "
             "You decide your own case.",
    "neighbour": "The investigators sit in a ring. For two rounds, every investigator passed all the documents it held "
                 "to its two neighbours, so you hold your own documents and those of the investigators up to two places "
                 "away on either side. You decide your own case.",
    "threshold": "The investigators sit in a ring. You start with your own documents and decide your own case once the "
                 "reliable evidence you hold is enough. Until then you can ask for the documents of the investigators "
                 "next to you on the ring, and then for those of the investigators one place further on, after which "
                 "you must answer.",
    "solitary": "You work alone with your own documents and decide your own case.",
    "percase": "You are the team's coordinator. For every case, the investigators who hold its documents send them to you, "
               "and you decide the cases one at a time. This message is about one case.",
}

FORMAT_ONE = ("Think briefly (at most two short sentences). Then end your reply with one line, exactly in the form\n"
              "CASE {num}: <full name of the culprit>\n"
              "If the evidence does not settle the case, name the most likely culprit.")
FORMAT_ALL = ("Think briefly (at most two short sentences per case). Then end your reply with one line for each of the "
              "{k} cases, exactly in the form\n"
              "CASE <number>: <full name of the culprit>\n"
              "If the evidence does not settle a case, name the most likely culprit.")
FORMAT_ASK = ("Think briefly (at most two short sentences). If the reliable evidence you hold rules out the other three "
              "suspects, end your reply with the line\n"
              "CASE {num}: <full name of the culprit>\n"
              "If it does not, end your reply with the line\n"
              "CASE {num}: ASK\n"
              "and you will receive the documents of the next investigators along the ring on both sides.")
FORMAT_LAST = "You will receive no more documents. " + FORMAT_ONE


def budget(model: str, cases: int) -> int:
    return (ARGON_BASE if model == ARGON else BUDGET_BASE) + BUDGET_PER_CASE * cases


def thinking(model: str):
    from natureswarm.rescueenv.run import thinking_for
    return thinking_for(model)


# ----------------------------------------------------------------------------- prompts
def _block(team: Team, agent: int, docs: list, you: Optional[int]) -> str:
    rng_order = sorted(docs, key=lambda d: stable_seed(VERSION, team.seed, "order", d.id))
    head = f"Investigator {agent + 1}" + (" (you)" if agent == you else "") + ":"
    return head + "\n" + "\n".join(f"- {d.text}" for d in rng_order)


def doc_section(team: Team, agent: Optional[int], radius: Optional[int]) -> tuple:
    """(text, docs) of what an agent reads. Blocks by holding agent: every agent in order (radius None), or the agent
    itself first and then the others by distance (left before right)."""
    docs = visible(team, agent, radius)
    if radius is None:
        holders = list(range(team.n))
    else:
        holders = [agent]
        for r in range(1, radius + 1):
            for h in ((agent - r) % team.n, (agent + r) % team.n):
                if h not in holders:
                    holders.append(h)
    blocks = [_block(team, h, [d for d in docs if d.holder == h], agent) for h in holders]
    return "\n\n".join(blocks), docs


def case_section(team: Team, k: int) -> tuple:
    """(text, docs) of the per-case coordinator's call about case k: the case's six documents in blocks by holding agent,
    the home agent first and then the others by ring distance (left before right)."""
    docs = team.case_docs(k)
    n = team.n
    holders = sorted({d.holder for d in docs},
                     key=lambda h: (ring_dist(h, k, n), 0 if (k - h) % n == ring_dist(h, k, n) else 1))
    blocks = [_block(team, h, [d for d in docs if d.holder == h], None) for h in holders]
    return "\n\n".join(blocks), docs


def build_call(team: Team, design: str, agent: int, rnd: int, model: str) -> dict:
    """One call: system and user prompt, the documents it reads and the cases it answers (agent -1 = coordinator)."""
    n = team.n
    system = SYSTEM.format(n=n, role=ROLE[design])
    if design == "coordinator":
        text, docs = doc_section(team, None, None)
        cases = list(range(n))
        user = ("The cases:\n" + "\n".join(c.roster_line() for c in team.cases)
                + "\n\nDocuments from every investigator:\n\n" + text + "\n\n" + FORMAT_ALL.format(k=n))
    else:
        cs = team.cases[agent]
        cases = [agent]
        if design == "board":
            text, docs = doc_section(team, agent, None)
            head = "The board (the documents of every investigator):"
            fmt = FORMAT_ONE
        elif design == "neighbour":
            text, docs = doc_section(team, agent, RADIUS)
            head = "Documents you hold (your own and those passed to you by the investigators up to two places away):"
            fmt = FORMAT_ONE
        elif design == "threshold":
            text, docs = doc_section(team, agent, rnd)
            head = ("Your documents:" if rnd == 0 else
                    f"Documents you hold (your own and those of the investigators up to {rnd} place"
                    f"{'s' if rnd > 1 else ''} away):")
            fmt = FORMAT_ASK if rnd < RADIUS else FORMAT_LAST
        elif design == "solitary":
            text, docs = doc_section(team, agent, 0)
            head = "Your documents:"
            fmt = FORMAT_ONE
        elif design == "percase":
            text, docs = case_section(team, agent)
            head = "The documents of this case, sent by the investigators who hold them:"
            fmt = FORMAT_ONE
        else:
            raise ValueError(design)
        user = "Your case:\n" + cs.roster_line() + "\n\n" + head + "\n\n" + text + "\n\n" + fmt.format(num=cs.number)
    seed = stable_seed(VERSION, team.inst, team.n, team.team, design, agent, rnd) % (2 ** 31)
    return {"agent": agent, "round": rnd, "system": system, "user": user, "docs": docs, "cases": cases,
            "budget": budget(model, len(cases)), "seed": seed}


# ----------------------------------------------------------------------------- parsing and scoring
LINE = re.compile(r"CASE\s*#?\s*(\d+)\s*[:\-–—.]\s*(.+)", re.I)


def _find(text: str, word: str) -> int:
    m = re.search(r"(?<![A-Za-z])" + re.escape(word.lower()) + r"(?![A-Za-z])", text.lower())
    return m.start() if m else -1


def read_name(team: Team, k: int, text: str) -> tuple:
    """(kind, suspect index) for the answer text of case k: ('ask', None), ('name', j), ('cross', None) when it names
    only suspects of other cases, ('invalid', None). The first-mentioned suspect of the case counts (full name, else
    surname, else first name)."""
    t = text.strip().strip(".").strip()
    if re.fullmatch(r"ask", t, re.I):
        return "ask", None
    names = team.cases[k].suspects
    for part in (lambda s: s, lambda s: s.split()[-1], lambda s: s.split()[0]):
        pos = [(_find(t, part(s)), j) for j, s in enumerate(names)]
        pos = [(p, j) for p, j in pos if p >= 0]
        if pos:
            return "name", min(pos)[1]
    for c in team.cases:
        if c.idx != k and any(_find(t, s.split()[-1]) >= 0 for s in c.suspects):
            return "cross", None
    return "invalid", None


def parse_reply(team: Team, text: str, cases: list) -> dict:
    """case index -> (kind, suspect); the last line per case counts; cases without a line are ('missing', None)."""
    clean = re.sub(r"[*_`#]", "", text or "")
    last = {}
    for m in LINE.finditer(clean):
        k = int(m.group(1)) - 1
        if k in cases:
            last[k] = m.group(2).splitlines()[0] if m.group(2) else ""
    return {k: (read_name(team, k, last[k]) if k in last else ("missing", None)) for k in cases}


def error_type(team: Team, k: int, kind: str, j) -> str:
    c = team.cases[k]
    if kind != "name":
        return kind                                    # missing, invalid, cross (and ask, never final)
    if j == c.culprit:
        return "correct"
    if j == c.decoy and c.mislead == "accusation" and j == c.accused:
        return "decoy"                                 # the decoy, also accused: counted as decoy
    if j == c.decoy:
        return "decoy"
    if c.mislead == "accusation" and j == c.accused:
        return "accused"
    return "other"


# ----------------------------------------------------------------------------- an episode
class Caller:
    """Runs batches of calls through a client (or a policy for dry runs) and records one row per call: [agent, round,
    prompt tokens, output tokens with thinking, finish reason, cached, latency s, reply budget, cases]."""

    def __init__(self, client, model: str, workers: int = 16, policy: Optional[Callable] = None):
        self.client, self.model, self.workers, self.policy = client, model, workers, policy
        self.rows, self.log = [], []
        self.api_cost, self.api_calls, self.cached = 0.0, 0, 0
        self._lock = threading.Lock()

    def run(self, team: Team, calls: list) -> list:
        def one(c):
            if self.policy is not None:
                txt = self.policy(team, c)
                return c, txt, None
            r = self.client.generate(self.model, c["user"], c["system"], temperature=TEMPERATURE, seed=c["seed"],
                                     max_output_tokens=c["budget"], thinking=thinking(self.model), tag="agent")
            return c, r.text or "", r

        if not calls:
            return []
        with ThreadPoolExecutor(max_workers=min(self.workers, len(calls))) as ex:
            out = list(ex.map(one, calls))
        with self._lock:
            for c, txt, r in out:
                if r is None:
                    pt, ot, fin, cch, lat = (len(c["system"]) + len(c["user"])) // 4, len(txt) // 4, "POLICY", 0, 0.0
                else:
                    pt, ot, fin = int(r.prompt_tokens), int(r.output_tokens + r.thought_tokens), str(r.finish_reason or "")
                    cch, lat = int(bool(r.cached)), round(float(r.latency_s), 3)
                    if r.cached:
                        self.cached += 1
                    else:
                        self.api_calls += 1
                        self.api_cost += float(r.cost_usd)
                self.rows.append([c["agent"], c["round"], pt, ot, fin, cch, lat, c["budget"], len(c["cases"])])
                self.log.append({"agent": c["agent"], "round": c["round"], "text": txt[-4000:]})
        return [(c, txt) for c, txt, _ in out]


def run_episode(team: Team, design: str, model: str, caller: Caller, samples: int = 2) -> dict:
    """Runs one team episode and scores it. Returns the record (cases, calls) and the first prompts as samples."""
    t0 = time.time()
    final = {}                                     # case -> (kind, suspect, agent, round, docs read)
    prompts = []
    if design == "coordinator":
        c = build_call(team, design, -1, 0, model)
        prompts.append(c)
        for c_, txt in caller.run(team, [c]):
            for k, (kind, j) in parse_reply(team, txt, c_["cases"]).items():
                final[k] = (kind, j, -1, 0, c_["docs"])
    elif design in ("board", "neighbour", "solitary", "percase"):
        calls = [build_call(team, design, a, 0, model) for a in range(team.n)]
        prompts += calls[:samples]
        for c_, txt in caller.run(team, calls):
            k = c_["cases"][0]
            kind, j = parse_reply(team, txt, c_["cases"])[k]
            final[k] = (kind, j, c_["agent"], 0, c_["docs"])
    elif design == "threshold":
        open_ = list(range(team.n))
        for rnd in range(RADIUS + 1):
            calls = [build_call(team, design, a, rnd, model) for a in open_]
            prompts += calls[:1]
            nxt = []
            for c_, txt in caller.run(team, calls):
                k = c_["cases"][0]
                kind, j = parse_reply(team, txt, c_["cases"])[k]
                if rnd < RADIUS and kind != "name":
                    nxt.append(c_["agent"])            # asked (or no readable answer): read further
                else:
                    final[k] = (kind, j, c_["agent"], rnd, c_["docs"])
            open_ = sorted(nxt)
            if not open_:
                break
    else:
        raise ValueError(design)
    rows = []
    for k in range(team.n):
        kind, j, agent, rnd, docs = final.get(k, ("missing", None, -9, -1, []))
        cs = team.cases[k]
        cons = consistent(cs, docs)
        rows.append({"case": k, "far": cs.far, "mislead": cs.mislead, "culprit": cs.culprit, "kind": kind,
                     "answer": j, "correct": bool(kind == "name" and j == cs.culprit), "agent": agent, "round": rnd,
                     "sufficient": cons == {cs.culprit}, "n_consistent": len(cons),
                     "error": error_type(team, k, kind, j)})
    acc = sum(r["correct"] for r in rows) / len(rows)
    return {"design": design, "model": model, "n": team.n, "inst": team.inst, "team": team.team, "seed": team.seed,
            "accuracy": acc, "cases": rows, "calls": caller.rows,
            "api": {"cost_usd": round(caller.api_cost, 6), "calls": caller.api_calls, "cached": caller.cached},
            "wall_s": round(time.time() - t0, 1),
            "samples": [{"agent": p["agent"], "round": p["round"], "system": p["system"], "user": p["user"]}
                        for p in prompts[:samples]]}


# ----------------------------------------------------------------------------- rule-based policies (dry runs, tests)
def oracle_policy(rng_seed: int = 0) -> Callable:
    """Answers from the reliable documents the call reads (the ground-truth solver): the culprit if they settle the
    case, else a seeded draw among the consistent suspects; the threshold agent asks while they do not settle it."""
    import random

    def pol(team: Team, c: dict) -> str:
        lines = []
        for k in c["cases"]:
            cs = team.cases[k]
            cons = sorted(consistent(cs, c["docs"]))
            if c["user"].rstrip().endswith("on both sides.") and len(cons) > 1:
                lines.append(f"CASE {cs.number}: ASK")
                continue
            r = random.Random(stable_seed(rng_seed, team.seed, k, c["agent"], c["round"]))
            lines.append(f"CASE {cs.number}: {cs.suspects[r.choice(cons)]}")
        return "Reasoning omitted.\n" + "\n".join(lines)
    return pol


def random_policy(rng_seed: int = 0) -> Callable:
    import random

    def pol(team: Team, c: dict) -> str:
        r = random.Random(stable_seed(rng_seed, team.seed, c["agent"], c["round"]))
        return "\n".join(f"CASE {team.cases[k].number}: {r.choice(team.cases[k].suspects)}" for k in c["cases"])
    return pol


def mention_heuristic(team: Team, k: int, least: bool, rng_seed: int = 0) -> int:
    """No model: the suspect named in the most (or fewest) documents of the whole team (full name, surname or first
    name), ties drawn at random."""
    import random
    cs = team.cases[k]
    cnt = []
    for s in cs.suspects:
        first, last = s.split()[0], s.split()[-1]
        cnt.append(sum(1 for d in team.docs if _find(d.text, last) >= 0 or _find(d.text, first) >= 0))
    best = (min if least else max)(cnt)
    cands = [j for j, v in enumerate(cnt) if v == best]
    return random.Random(stable_seed(rng_seed, team.seed, k, least)).choice(cands)
