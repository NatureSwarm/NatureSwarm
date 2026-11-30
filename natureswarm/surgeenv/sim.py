"""SurgeEnv simulator: a network of real hospitals through a real COVID-19 surge, one day per step.

Each day: patients whose stay ends leave; the day's COVID-19 admissions arrive at each hospital (Poisson around the
real admissions, stays drawn from a geometric distribution with the region's mean length of stay); the design orders
transfers; accepted transfers move patients the same day; occupancy is non-COVID occupancy (real data) plus COVID-19
patients. A receiving hospital accepts transferred patients only while it stays below 95% of its beds (the same rule
in every design). Distance limit for a transfer: MAX_KM. The network shares TRANSPORT x N transports a day; each
patient in an order uses one, whether the receiver takes the patient or turns the patient away (amendment A1).

Outcome: overflow patient-days, the sum over days and hospitals of patients above the hospital's beds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .data import World

MAXL = 90            # longest stay tracked (days)
RESERVE = 0.95       # receivers accept transfers while below this share of their beds; senders ask above it
MAX_KM = 250.0       # longest transfer
TRANSPORT = 1.0      # transports per hospital per day, shared by the whole network (amendment A1)


def _seed(*parts) -> int:
    import hashlib
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


@dataclass
class Transfer:
    src: int
    dst: int
    n: int


@dataclass
class DayLog:
    t: int
    asked: int = 0         # patients in orders
    moved: int = 0         # patients moved
    rejected: int = 0      # patients in orders that could not be placed (receiver full, too far, nothing to move)
    km: float = 0.0        # patient-km moved
    transports: int = 0    # transports used (patients placed or turned away)
    moves: list = field(default_factory=list)   # (src, dst, patients) placed, kept only when the sim traces


class Sim:
    def __init__(self, world: World, seed: int, trace: bool = False):
        self.w, self.seed, self.trace = world, seed, trace
        self.N, self.T = len(world.ids), world.days
        self.cap = world.capacity.astype(float)
        self.p = np.zeros((self.N, MAXL), dtype=np.int64)   # p[h, k]: COVID-19 patients with k + 1 days left
        rng = np.random.default_rng(_seed("init", world.name, seed))
        init = rng.poisson(world.census[0])
        for h in range(self.N):
            self._admit(h, int(init[h]), rng)
        self.t = 0
        self.occ_hist: list = []        # end-of-day occupancy per day (N,)
        self.overflow = np.zeros((self.T, self.N))
        self.logs: list = []
        self.covid_hist: list = []

    # --------------------------------------------------------------------------------------------------- patients
    def _admit(self, h: int, n: int, rng):
        if n <= 0:
            return
        q = 1.0 / max(self.w.los, 1.0)
        stays = np.minimum(rng.geometric(q, size=n), MAXL)
        np.add.at(self.p[h], stays - 1, 1)

    def covid(self) -> np.ndarray:
        return self.p.sum(1)

    def occupancy(self) -> np.ndarray:
        return self.w.other[self.t] + self.covid()

    def transports(self) -> int:
        """transports available today for the whole network"""
        return int(round(TRANSPORT * self.N))

    def free_for_transfer(self, occ=None) -> np.ndarray:
        occ = self.occupancy() if occ is None else occ
        return np.floor(RESERVE * self.cap - occ)

    def excess(self, occ=None) -> np.ndarray:
        occ = self.occupancy() if occ is None else occ
        return np.ceil(occ - RESERVE * self.cap)

    def report(self, lag: int = 1):
        """end-of-day reports `lag` days ago (occupancy, free for transfer); day 0 uses the morning state"""
        k = len(self.occ_hist) - lag
        if k < 0:
            occ = self.occupancy()
        else:
            occ = self.occ_hist[k]
        return occ, np.floor(RESERVE * self.cap - occ)

    # ------------------------------------------------------------------------------------------------ the day
    def morning(self):
        """discharges, then today's admissions"""
        self.p[:, :-1] = self.p[:, 1:]
        self.p[:, -1] = 0
        rng = np.random.default_rng(_seed("adm", self.w.name, self.seed, self.t))
        arrivals = rng.poisson(self.w.admissions[self.t])
        for h in range(self.N):
            self._admit(h, int(arrivals[h]), np.random.default_rng(_seed("los", self.w.name, self.seed, self.t, h)))

    def apply(self, orders: list) -> DayLog:
        """move patients; orders are processed in a seeded random order, each receiver accepting while below 95%"""
        log = DayLog(self.t)
        rng = np.random.default_rng(_seed("order", self.w.name, self.seed, self.t))
        idx = rng.permutation(len(orders)) if orders else []
        occ = self.occupancy().astype(float)
        left_t = self.transports()
        for k in idx:
            o = orders[k]
            log.asked += o.n
            if not (0 <= o.src < self.N and 0 <= o.dst < self.N) or o.src == o.dst or o.n <= 0:
                log.rejected += max(o.n, 0)
                continue
            if self.w.dist[o.src, o.dst] > MAX_KM:
                log.rejected += o.n
                continue
            room = int(math.floor(RESERVE * self.cap[o.dst] - occ[o.dst]))
            have = int(self.p[o.src].sum())
            used = max(0, min(o.n, have, left_t))     # each patient ordered uses a transport, placed or turned away
            left_t -= used
            n = max(0, min(used, room))
            log.rejected += o.n - n
            log.transports += used
            if n == 0:
                continue
            # the newest patients (longest remaining stays) are moved
            left = n
            for j in range(MAXL - 1, -1, -1):
                take = min(left, int(self.p[o.src, j]))
                if take:
                    self.p[o.src, j] -= take
                    self.p[o.dst, j] += take
                    left -= take
                if left == 0:
                    break
            occ[o.src] -= n
            occ[o.dst] += n
            log.moved += n
            if self.trace:
                log.moves.append((o.src, o.dst, n))
            log.km += n * float(self.w.dist[o.src, o.dst])
        return log

    def evening(self, log: DayLog):
        occ = self.occupancy()
        self.overflow[self.t] = np.clip(occ - self.cap, 0, None)
        self.occ_hist.append(occ.copy())
        self.covid_hist.append(self.covid().copy())
        self.logs.append(log)
        self.t += 1

    def run(self, design) -> dict:
        while self.t < self.T:
            self.morning()
            orders = design.decide(self, self.t)
            log = self.apply(orders)
            self.evening(log)
        return self.result()

    def result(self) -> dict:
        ov = self.overflow
        rural = self.w.rural
        moved = sum(l.moved for l in self.logs)
        return {"overflow_patient_days": float(ov.sum()),
                "overflow_per_100_beds_day": float(ov.sum() / self.cap.sum() * 100 / self.T),
                "overflow_rural": float(ov[:, rural].sum()), "overflow_urban": float(ov[:, ~rural].sum()),
                "hospital_days_over": int((ov > 0).sum()),
                "patients_moved": int(moved), "patients_asked": int(sum(l.asked for l in self.logs)),
                "patients_rejected": int(sum(l.rejected for l in self.logs)),
                "transports_used": int(sum(l.transports for l in self.logs)),
                "mean_km": float(sum(l.km for l in self.logs) / moved) if moved else 0.0,
                "daily_overflow": [round(float(x), 2) for x in ov.sum(1)],
                "n": self.N, "days": self.T, "beds": float(self.cap.sum())}
