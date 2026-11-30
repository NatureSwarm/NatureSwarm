"""Designs for SurgeEnv.

Rule baselines (no language model):
  none      no transfers
  nearest   every hospital at or above 95% sends its excess to the nearest hospitals with room in yesterday's reports
  oracle    each day, a linear program over today's true state moves as many patients as the day's transports allow,
            hospitals above their beds first, then the shortest distances (full information, but one day at a time: it
            does not look ahead, so it is a reference, not a bound)

Language-model designs (each hospital or the coordinator is one model call per decision):
  coordinator  a transfer centre reads every hospital's report from yesterday and the requests of hospitals at or
               above 95% today, and orders all transfers (one call per day; the prompt grows with the network)
  board        each hospital at or above 95% decides its own transfers from a shared board: yesterday's reports of
               every hospital within range (one call per such hospital)
  swarm        NatureSwarm, neighbour-only: each hospital at or above 95% decides its own transfers from records that
               neighbours relay (the 6 nearest hospitals pass on what they hold each evening); each record says which
               hospital reported its free beds and on which day; records older than 4 days fade
"""
from __future__ import annotations

import re
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .sim import MAX_KM, RESERVE, Sim, Transfer, _seed

NEIGHBOURS = 6
FADE = 4
SHOW = 15              # records or board lines shown to one hospital
FORMAT = ("Think briefly (at most four short sentences). Then write the requested lines, each on its own line, "
          "exactly in the form shown.")


# ------------------------------------------------------------------------------------------------- rule baselines
class NoTransfers:
    name = "none"

    def decide(self, sim: Sim, t: int) -> list:
        return []


class Nearest:
    name = "nearest"

    def decide(self, sim: Sim, t: int) -> list:
        ex = sim.excess()
        _, room = sim.report(1)
        room = room.copy()
        out = []
        left_t = sim.transports()
        for i in np.argsort(-ex):
            need = int(min(ex[i], left_t))
            if need <= 0:
                break
            for j in np.argsort(sim.w.dist[i]):
                if j == i or sim.w.dist[i, j] > MAX_KM:
                    continue
                if room[j] <= 0:
                    continue
                k = int(min(need, room[j]))
                out.append(Transfer(int(i), int(j), k))
                room[j] -= k
                need -= k
                left_t -= k
                if need <= 0:
                    break
        return out


class Oracle:
    name = "oracle"

    def __init__(self, k_nearest: int = 40):
        self.k = k_nearest

    def decide(self, sim: Sim, t: int) -> list:
        from scipy.optimize import linprog
        ex, room = sim.excess(), sim.free_for_transfer()
        have = sim.covid()
        senders = [i for i in range(sim.N) if ex[i] > 0 and have[i] > 0]
        receivers = set(j for j in range(sim.N) if room[j] > 0)
        pairs = []
        for i in senders:
            near = [j for j in np.argsort(sim.w.dist[i]) if j in receivers and sim.w.dist[i, j] <= MAX_KM][:self.k]
            pairs += [(i, int(j)) for j in near]
        if not pairs:
            return []
        d = np.array([sim.w.dist[i, j] for i, j in pairs])
        occ = sim.occupancy()
        over = np.array([max(0.0, occ[i] - sim.cap[i]) > 0 for i, _ in pairs], float)
        c = -1.0 - 0.5 * over + 1e-4 * d / MAX_KM          # as many as possible, hospitals over their beds first
        rows_s = {i: k for k, i in enumerate(senders)}
        recv = sorted({j for _, j in pairs})
        rows_r = {j: k for k, j in enumerate(recv)}
        from scipy.sparse import coo_matrix
        rr, cc = [], []
        for k, (i, j) in enumerate(pairs):
            rr += [rows_s[i], len(senders) + rows_r[j], len(senders) + len(recv)]
            cc += [k, k, k]
        A = coo_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(senders) + len(recv) + 1, len(pairs))).tocsr()
        b = np.zeros(len(senders) + len(recv) + 1)
        b[-1] = sim.transports()
        for i, r in rows_s.items():
            b[r] = min(ex[i], have[i])
        for j, r in rows_r.items():
            b[len(senders) + r] = room[j]
        res = linprog(c, A_ub=A, b_ub=b, bounds=(0, None), method="highs")
        if res.status != 0:
            return []
        return [Transfer(i, j, int(np.floor(x + 1e-6))) for (i, j), x in zip(pairs, res.x) if x >= 1 - 1e-6]


# ------------------------------------------------------------------------------------------------ model calls
LIST_PRICE = {"gemini-4-argon": (2.0, 10.0)}   # US$ per 1M input / output tokens (reasoning billed as output)


class Calls:
    """Runs model calls in parallel and records each call (day, agent, tokens, cost, cached, finish reason)."""

    def __init__(self, client, model: str, seed: int, temperature: float = 0.7, workers: int = 32):
        from natureswarm.rescueenv.run import thinking_for
        self.client, self.model, self.seed, self.temperature = client, model, seed, temperature
        self.thinking = thinking_for(model)
        self.workers = workers
        self.rows: list = []
        self.samples: list = []
        self._lock = threading.Lock()

    def run(self, jobs: list) -> list:
        """jobs: (t, agent, system, user, max_tokens) -> reply texts"""
        def one(j):
            t, agent, system, user, mx = j
            r = self.client.generate(self.model, user, system, temperature=self.temperature,
                                     seed=_seed(self.seed, t, agent) % (2 ** 31), max_output_tokens=mx,
                                     thinking=self.thinking, tag="agent")
            cost = r.cost_usd
            if self.model in LIST_PRICE:
                pi, po = LIST_PRICE[self.model]
                cost = (r.prompt_tokens * pi + (r.output_tokens + r.thought_tokens) * po) / 1e6
            with self._lock:
                self.rows.append([t, agent, r.prompt_tokens, r.output_tokens + r.thought_tokens, r.finish_reason,
                                  bool(r.cached), round(cost, 7), 0.0 if r.cached else round(cost, 7)])
                if len(self.samples) < 6 or (agent == -1 and t % 14 == 0):
                    self.samples.append({"t": t, "agent": agent, "prompt": user[-4000:], "reply": r.text[-1500:]})
            return r.text or ""
        if not jobs:
            return []
        with ThreadPoolExecutor(max_workers=min(self.workers, len(jobs))) as ex:
            return list(ex.map(one, jobs))

    def stats(self) -> dict:
        api = sum(r[7] for r in self.rows)
        return {"calls": len(self.rows), "prompt_tokens": sum(r[2] for r in self.rows),
                "output_tokens": sum(r[3] for r in self.rows), "cost_usd": round(sum(r[6] for r in self.rows), 6),
                "api_cost_usd": round(api, 6), "cached": sum(1 for r in self.rows if r[5]),
                "empty_or_cut": sum(1 for r in self.rows if r[4] not in ("STOP", "stop"))}


H = re.compile(r"H(\d+)")


def _pct(o, c):
    return int(round(100 * o / c))


def _parse_pairs(text: str, n: int) -> list:
    """lines TRANSFER Ha Hb k (coordinator)"""
    out = []
    for m in re.finditer(r"TRANSFER\s+H?(\d+)\s+(?:TO\s+)?H?(\d+)\s+(\d+)", text, flags=re.I):
        a, b, k = int(m.group(1)) - 1, int(m.group(2)) - 1, int(m.group(3))
        if 0 <= a < n and 0 <= b < n and k > 0:
            out.append(Transfer(a, b, k))
    return out


def _parse_own(text: str, i: int, n: int) -> list:
    """lines TRANSFER Hb k (one hospital)"""
    out = []
    for m in re.finditer(r"TRANSFER\s+(?:TO\s+)?H?(\d+)\s+(\d+)", text, flags=re.I):
        b, k = int(m.group(1)) - 1, int(m.group(2))
        if 0 <= b < n and k > 0:
            out.append(Transfer(i, b, k))
    return out[:3]


def _change(sim: Sim, i: int):
    if len(sim.occ_hist) >= 4:
        return int(round(sim.occ_hist[-1][i] - sim.occ_hist[-4][i]))
    return None


def _sign(x):
    return "n/a" if x is None else f"{x:+d}"


# ------------------------------------------------------------------------------------------------ coordinator
class Coordinator:
    name = "coordinator"
    SYSTEM = ("You run the patient transfer centre for a network of {n} hospitals during a surge of a respiratory "
              "illness. Every day you read each hospital's bed report and order transfers of patients from hospitals "
              "that are nearly full to hospitals with free beds, so that as few patients as possible are above any "
              "hospital's beds. A hospital accepts transferred patients only while it stays below 95% of its beds. "
              "Prefer short distances; transfers over 250 km are refused. The network has a fixed number of transports "
              "each day; each patient in an order uses one, even if the receiving hospital turns the patient away. "
              + FORMAT)

    def __init__(self, calls: Calls):
        self.calls = calls
        self.coverage: list = []      # (asking hospitals, asking hospitals given at least one order) per day

    def decide(self, sim: Sim, t: int) -> list:
        occ_now, ex = sim.occupancy(), sim.excess()
        asking = [i for i in range(sim.N) if ex[i] > 0 and sim.covid()[i] > 0]
        if not asking:
            return []
        occ_y, room_y = sim.report(1)
        lines = [f"Day {t + 1} of {sim.T}. Transports available today: {sim.transports()}.", "",
                 "Hospitals asking for transfers today (current occupancy):"]
        for i in asking:
            x, y = sim.w.xy[i]
            lines.append(f"H{i + 1} at ({x:.0f}, {y:.0f}) km: beds {sim.cap[i]:.0f}, occupied {occ_now[i]:.0f} "
                         f"({_pct(occ_now[i], sim.cap[i])}%), needs to send {int(ex[i])} to reach 95%")
        lines += ["", "All hospitals, reports from yesterday (position in km, beds, occupied, free beds for transfers, "
                      "change in occupancy over 3 days):"]
        for i in range(sim.N):
            x, y = sim.w.xy[i]
            lines.append(f"H{i + 1} ({x:.0f}, {y:.0f}): beds {sim.cap[i]:.0f}, occupied {occ_y[i]:.0f} "
                         f"({_pct(occ_y[i], sim.cap[i])}%), free {max(0, int(room_y[i]))}, change {_sign(_change(sim, i))}")
        m = max(3, 3 * len(asking))
        lines += ["", f"Order today's transfers. Write one line per transfer, exactly: TRANSFER <from> <to> <patients>, "
                      f"for example TRANSFER H3 H17 6. Write at most {m} lines. If no transfer helps, write NONE."]
        budget = 32768 if self.calls.model.startswith("gemini-4") else min(24000, 700 + 60 * len(asking))
        text = self.calls.run([(t, -1, self.SYSTEM.format(n=sim.N), "\n".join(lines), budget)])[0]
        orders = _parse_pairs(text, sim.N)[:m]
        given = {o.src for o in orders}
        self.coverage.append((len(asking), sum(1 for i in asking if i in given)))
        return orders


# ------------------------------------------------------------------------------------- decentralized designs
class _Own:
    SYSTEM = ""

    def __init__(self, calls: Calls):
        self.calls = calls

    def known(self, sim: Sim, i: int) -> list:     # (j, free, age_days, reporter)
        raise NotImplementedError

    def decide(self, sim: Sim, t: int) -> list:
        occ_now, ex, have = sim.occupancy(), sim.excess(), sim.covid()
        asking = [i for i in range(sim.N) if ex[i] > 0 and have[i] > 0]
        jobs = []
        for i in asking:
            rows = [r for r in self.known(sim, i) if r[0] != i and sim.w.dist[i, r[0]] <= MAX_KM and r[1] > 0]
            rows.sort(key=lambda r: (sim.w.dist[i, r[0]], r[0]))
            rows = rows[:SHOW]
            lines = [f"Day {t + 1} of {sim.T}. Transports shared by all {sim.N} hospitals today: {sim.transports()}.",
                     f"Your hospital H{i + 1}: beds {sim.cap[i]:.0f}, occupied {occ_now[i]:.0f} "
                     f"({_pct(occ_now[i], sim.cap[i])}%); you need to send {int(ex[i])} patients to get back to 95%. "
                     f"Change in occupancy over the last 3 days: {_sign(_change(sim, i))}.", "",
                     self.HEADER]
            if rows:
                for j, free, age, who in rows:
                    lines.append(f"H{j + 1}: {sim.w.dist[i, j]:.0f} km, free {int(free)}, "
                                 f"{age} day{'s' if age != 1 else ''} old" + (f", seen by H{who + 1}" if who is not None else ""))
            else:
                lines.append("(none with free beds within 250 km)")
            lines += ["", "Decide today's transfers. Write one line per transfer, exactly: TRANSFER <to> <patients>, "
                          "for example TRANSFER H7 5. At most 3 lines. If you transfer no one, write NONE."]
            jobs.append((t, i, self.SYSTEM.format(i=i + 1), "\n".join(lines), 700))
        texts = self.calls.run(jobs)
        out = []
        for i, text in zip(asking, texts):
            out += _parse_own(text, i, sim.N)
        return out


class Board(_Own):
    name = "board"
    HEADER = "Shared board: yesterday's reports of hospitals within 250 km with free beds for transfers (nearest first):"
    SYSTEM = ("You manage beds at hospital H{i}, one of many hospitals during a surge of a respiratory illness. There "
              "is no central transfer centre. When your hospital is nearly full you choose where to transfer "
              "patients, using a shared board on which every hospital posts its free beds each evening. A hospital "
              "accepts transferred patients only while it stays below 95% of its beds, and other hospitals may send "
              "patients to the same place. Transfers over 250 km are refused. All hospitals share a fixed number of transports each day; each patient you order uses one, "
              "even if the receiver turns the patient away, and orders beyond the day's transports are not carried "
              "out. " + FORMAT)

    def known(self, sim: Sim, i: int) -> list:
        _, room = sim.report(1)
        return [(j, room[j], 1, None) for j in range(sim.N)]


class Swarm(_Own):
    """NatureSwarm, neighbour-only relay of dated records that fade"""
    name = "swarm"
    HEADER = ("Records you hold about other hospitals within 250 km with free beds (distance, free beds for "
              "transfers, days since that hospital reported); records older than 4 days have faded:")
    SYSTEM = ("You manage beds at hospital H{i}, one of many hospitals during a surge of a respiratory illness. There "
              "is no central transfer centre. When your hospital is nearly full you choose where to transfer "
              "patients, using records that neighbouring hospitals pass on. Each record says how many free beds a "
              "hospital reported and how many days ago. A hospital accepts transferred patients only while it stays "
              "below 95% of its beds, and other hospitals may send patients to the same place. Transfers over 250 km "
              "are refused. All hospitals share a fixed number of transports each day; each patient you order uses one, "
              "even if the receiver turns the patient away, and orders beyond the day's transports are not carried "
              "out. " + FORMAT)

    def __init__(self, calls: Calls):
        super().__init__(calls)
        self.rec = None          # rec[i]: {j: (free, day reported)}
        self.nb = None

    def known(self, sim: Sim, i: int) -> list:
        t = sim.t
        return [(j, free, t - day, None) for j, (free, day) in self.rec[i].items() if t - day <= FADE]

    def decide(self, sim: Sim, t: int) -> list:
        if self.rec is None:
            self.nb = [list(np.argsort(sim.w.dist[i])[1:NEIGHBOURS + 1]) for i in range(sim.N)]
            self.rec = [dict() for _ in range(sim.N)]
        self._relay(sim, t)
        return super().decide(sim, t)

    def _relay(self, sim: Sim, t: int):
        """each hospital posts its own record (yesterday's free beds, dated yesterday), then takes the freshest
        records its neighbours held (one hop per day); old records fade"""
        _, room = sim.report(1)
        for i in range(sim.N):
            self.rec[i][i] = (float(room[i]), t - 1)
        snap = [dict(r) for r in self.rec]
        for i in range(sim.N):
            for j in self.nb[i]:
                for k, (free, day) in snap[j].items():
                    if k not in self.rec[i] or self.rec[i][k][1] < day:
                        self.rec[i][k] = (free, day)
            self.rec[i] = {k: v for k, v in self.rec[i].items() if t - v[1] <= FADE}


def make(design: str, calls=None):
    if design == "none":
        return NoTransfers()
    if design == "nearest":
        return Nearest()
    if design == "oracle":
        return Oracle()
    if design == "coordinator":
        return Coordinator(calls)
    if design == "board":
        return Board(calls)
    if design == "swarm":
        return Swarm(calls)
    raise ValueError(design)
