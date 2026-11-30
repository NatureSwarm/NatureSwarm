"""Real hospital data for SurgeEnv: the HHS facility-level COVID-19 hospital capacity data (healthdata.gov anag-cw7u).

A world instance is one surge window in one region: the N eligible hospitals nearest to a centre hospital, their
adult inpatient beds before the surge (the fixed capacity), their daily non-COVID adult occupancy and daily COVID-19
adult admissions during the window (interpolated from the weekly reports), and the reported COVID-19 adult census
(used only to check the simulator). Hospitals are anonymised (H1..HN, positions in km on a local plane).
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]          # the natureswarm package
RAW = ROOT / "data/surge/raw/hhs_facility.csv"
SUPPRESSED = -999999.0
SUPPRESSED_VALUE = 1.5           # reports below 4 are suppressed; the midpoint of 0..3
KEEP_SUBTYPES = {"Short Term", "Critical Access Hospitals"}

# column -> short name
COLS = {
    "all_adult_hospital_inpatient_beds_7_day_avg": "beds",
    "all_adult_hospital_inpatient_bed_occupied_7_day_avg": "occupied",
    "total_adult_patients_hospitalized_confirmed_and_suspected_covid_7_day_avg": "covid",
    "previous_day_admission_adult_covid_confirmed_7_day_sum": "adm_conf",
    "previous_day_admission_adult_covid_suspected_7_day_sum": "adm_susp",
}


def _num(v: str):
    if v is None or v == "":
        return None
    x = float(v)
    return SUPPRESSED_VALUE if x == SUPPRESSED else x


def _point(s: str):
    # "POINT (-112.07 33.45)"
    if not s or not s.startswith("POINT"):
        return None
    lon, lat = s[s.index("(") + 1:s.index(")")].split()
    return float(lat), float(lon)


@dataclass
class Hospital:
    pk: str
    state: str
    lat: float
    lon: float
    subtype: str
    metro: bool
    weeks: dict = field(default_factory=dict)   # date (week start) -> {short name: value}


@lru_cache(maxsize=4)
def load(states: tuple = ()) -> dict:
    """All eligible hospitals (optionally only some states) with their weekly reports."""
    out: dict = {}
    with open(RAW, newline="") as f:
        for r in csv.DictReader(f):
            if states and r["state"] not in states:
                continue
            if r["hospital_subtype"] not in KEEP_SUBTYPES:
                continue
            pt = _point(r["geocoded_hospital_address"])
            if pt is None:
                continue
            h = out.get(r["hospital_pk"])
            if h is None:
                h = out[r["hospital_pk"]] = Hospital(r["hospital_pk"], r["state"], pt[0], pt[1], r["hospital_subtype"],
                                                     r["is_metro_micro"] == "true")
            wk = date.fromisoformat(r["collection_week"][:10])
            h.weeks[wk] = {short: _num(r[col]) for col, short in COLS.items()}
    return out


def km(a: Hospital, b: Hospital) -> float:
    """great-circle distance in km"""
    p1, p2 = math.radians(a.lat), math.radians(b.lat)
    dp, dl = p2 - p1, math.radians(b.lon - a.lon)
    x = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(x))


def daily(h: Hospital, key: str, start: date, days: int):
    """daily values of a weekly series, linear between week midpoints (week start + 3 days); None if too sparse"""
    pts = sorted((wk + timedelta(days=3), v[key]) for wk, v in h.weeks.items() if v.get(key) is not None)
    if len(pts) < 2:
        return None
    xs = np.array([(d - start).days for d, _ in pts], float)
    ys = np.array([y for _, y in pts], float)
    t = np.arange(days, dtype=float)
    if xs[0] > 3 or xs[-1] < days - 4:          # the window must be covered (a few days of extrapolation allowed)
        return None
    return np.interp(t, xs, ys)


@dataclass
class World:
    name: str
    start: date
    days: int
    ids: list               # hospital_pk, in H1..HN order
    xy: np.ndarray          # (N, 2) km on a local plane
    dist: np.ndarray        # (N, N) km
    rural: np.ndarray       # (N,) bool
    capacity: np.ndarray    # (N,) adult inpatient beds before the surge
    other: np.ndarray       # (days, N) non-COVID adult occupancy
    admissions: np.ndarray  # (days, N) expected COVID-19 adult admissions per day
    census: np.ndarray      # (days, N) reported COVID-19 adult census (for the simulator check)
    los: float              # mean length of stay (days), from census / admissions over the region and window


def make_world(name: str, states: tuple, centre_pk: str, start: str, days: int, n: int,
               base_from: str, base_to: str) -> World:
    """The n eligible hospitals nearest to centre_pk with complete data over the window. Capacity: the median of the
    weekly adult inpatient beds reported in the baseline weeks [base_from, base_to), before the surge."""
    hs = load(tuple(sorted(states)))
    s = date.fromisoformat(start)
    b0, b1 = date.fromisoformat(base_from), date.fromisoformat(base_to)
    baseline_weeks = max(1, (b1 - b0).days // 7)
    centre = hs[centre_pk]
    cand = []
    for h in hs.values():
        series = {k: daily(h, k, s, days) for k in ("beds", "occupied", "covid", "adm_conf")}
        if any(v is None for v in series.values()):
            continue
        base = [v["beds"] for wk, v in h.weeks.items() if b0 <= wk < b1 and v.get("beds")]
        if len(base) < baseline_weeks - 1:
            continue
        cap = float(np.median(base))
        if cap < 10:
            continue
        susp = daily(h, "adm_susp", s, days)
        adm = series["adm_conf"] + (susp if susp is not None else 0.0)
        other = np.clip(series["occupied"] - series["covid"], 0, None)
        cand.append((km(centre, h), h, cap, other, adm / 7.0, series["covid"]))
    cand.sort(key=lambda c: (c[0], c[1].pk))
    if len(cand) < n:
        raise ValueError(f"{name}: only {len(cand)} hospitals with complete data, {n} asked")
    sel = cand[:n]
    lat0, lon0 = centre.lat, centre.lon
    xy = np.array([[(c[1].lon - lon0) * 111.32 * math.cos(math.radians(lat0)), (c[1].lat - lat0) * 110.57]
                   for c in sel])
    dist = np.array([[km(a[1], b[1]) for b in sel] for a in sel])
    adm = np.stack([c[4] for c in sel], 1)
    census = np.stack([c[5] for c in sel], 1)
    los = float(census.sum() / max(adm.sum(), 1e-9))
    return World(name=name, start=s, days=days, ids=[c[1].pk for c in sel], xy=xy, dist=dist,
                 rural=np.array([not c[1].metro for c in sel]), capacity=np.array([c[2] for c in sel]),
                 other=np.stack([c[3] for c in sel], 1), admissions=adm, census=census, los=los)
