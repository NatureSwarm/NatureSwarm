"""Real US county data for PandemicEnv, the outbreak-testing task (registration: registrations/prereg_pandemic_pilot.md).

Loader (used by the engine and the task; reads only the processed files in data/pandemic/, which are tracked in git):

    load_region(center_fips="48113", n=64) -> Region   the n contiguous-US counties nearest to a centre county
    reporting_params() -> dict                          reporting delay, weekday factors, backlogs, wastewater noise

Builders (turn the raw downloads in data/pandemic/raw/, which stay out of git, into those files). Raw files are
untrusted data: they are parsed as CSV, XLSX, JSON, DBF or SHP bytes and never executed. Run with `python3 -I`:

    python3 -I pandemicenv/data.py download    # every raw file and query below (skips files already present)
    python3 -I pandemicenv/data.py build       # data/pandemic/*.csv(.gz), reporting_params.json, build_summary.json
    python3 -I pandemicenv/data.py summary     # region summaries for Dallas County at 16 and 64 counties

Every URL and query is in FILES, SOQL and the CDC_DELAY_* constants below; data/pandemic/README.md documents
sources, licences, download dates, sizes and every fitted value.

Commuting convention (C is the population matrix N of Pei et al. 2020, the one the engine expects). For counties i != j
of the region, C[i, j] = ACS 2016-2020 workers living in j and working in i. A region resident who works outside the
region is counted as living and working in the home county, and a commuter who lives outside the region is not counted
(their home county is not in the region). C[j, j] = pop_j - sum_{i != j} C[i, j]: everyone living in j who does not
commute to another county of the region (non-workers, local workers and out-of-region commuters). So the column sums of
C are the populations. W is the same matrix for workers only: W[i, j] = C[i, j] off the diagonal and W[j, j] = workers
living in j who work in j or outside the region, so the column sums of W are the ACS resident workers of each county.
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import io
import json
import math
import re
import struct
import sys
import time
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
import os
from pathlib import Path
from urllib.parse import quote, urlencode

import numpy as np

ROOT = Path(__file__).resolve().parents[1]          # the natureswarm package
DATA = ROOT / "data" / "pandemic"
RAW = DATA / "raw"
CACHE = Path(os.environ.get("NATURESWARM_DATA_CACHE", Path.home() / ".cache" / "natureswarm")) / "pandemic"   # the package never writes inside itself
COUNTIES_CSV = DATA / "counties.csv"
COMMUTING_CSV = DATA / "commuting_2016_2020.csv"   # gzip-compressed in the research repository
CASES_CSV = DATA / "jhu_confirmed_us_2020-12_2021-08.csv"   # gzip-compressed in the research repository
CASES_NEG_CSV = DATA / "jhu_negative_diffs_2020-12_2021-08.csv"   # gzip-compressed in the research repository
NWSS_CSV = DATA / "nwss_counties_2021.csv"
NWSS_ALL_CSV = DATA / "nwss_counties_alltime.csv"
AIRPORTS_CSV = DATA / "airport_counties_cy2021.csv"
PARAMS_JSON = DATA / "reporting_params.json"
SUMMARY_JSON = DATA / "build_summary.json"
PROCESSED = (COUNTIES_CSV, COMMUTING_CSV, CASES_CSV, CASES_NEG_CSV, NWSS_CSV, NWSS_ALL_CSV, AIRPORTS_CSV)

CASES_START, CASES_END = date(2020, 12, 1), date(2021, 8, 31)
NWSS_START, NWSS_END = date(2021, 4, 1), date(2021, 7, 31)
FIT_START, FIT_END = date(2021, 2, 1), date(2021, 5, 31)        # delay, weekday factors, backlogs, wastewater noise
EARTH_RADIUS_KM = 6371.0088
N_PARTNERS = 6
CACHE_VERSION = 1
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

# 50 states and DC; the contiguous US drops Alaska (02) and Hawaii (15). Puerto Rico (72) and the territories are out.
US_STATE_FIPS = frozenset(
    "01 02 04 05 06 08 09 10 11 12 13 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 "
    "42 44 45 46 47 48 49 50 51 53 54 55 56".split())
CONTIGUOUS_FIPS = US_STATE_FIPS - {"02", "15"}

# ---------------------------------------------------------------------------------------------------------- sources
UA = "Mozilla/5.0 (compatible; research-data-fetch/1.0)"     # generic; no names or e-mail addresses in any request
CENSUS = "https://www2.census.gov"
CDC = "https://data.cdc.gov"
# airports: states of the CY2021 large hubs, for the TIGER/Line area landmarks (airport polygons)
HUB_STATES = ("04", "06", "08", "12", "13", "17", "24", "25", "26", "27", "32", "34", "36", "37", "42", "47", "48", "49",
              "51", "53")
FILES = {   # name: (url, file under data/pandemic/raw/)
    "gazetteer": (f"{CENSUS}/geo/docs/maps-data/data/gazetteer/2020_Gazetteer/2020_Gaz_counties_national.zip",
                  "2020_Gaz_counties_national.zip"),
    "pep_v2021": (f"{CENSUS}/programs-surveys/popest/datasets/2020-2021/counties/totals/co-est2021-alldata.csv",
                  "co-est2021-alldata.csv"),
    "pep_v2020": (f"{CENSUS}/programs-surveys/popest/datasets/2010-2020/counties/totals/co-est2020-alldata.csv",
                  "co-est2020-alldata.csv"),
    "acs_commuting": (f"{CENSUS}/programs-surveys/demo/tables/metro-micro/2020/commuting-flows-2020/table1.xlsx",
                      "acs2016_2020_commuting_table1.xlsx"),
    "jhu_confirmed": ("https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/csse_covid_19_data/"
                      "csse_covid_19_time_series/time_series_covid19_confirmed_US.csv",
                      "time_series_covid19_confirmed_US.csv"),
    "tiger_county": (f"{CENSUS}/geo/tiger/TIGER2020/COUNTY/tl_2020_us_county.zip", "tiger2020/tl_2020_us_county.zip"),
    # FAA CY2021 hub list as transcribed from the FAA file (the FAA site answers HTTP 403 to this environment)
    "wiki_hubs_cy2021": ("https://en.wikipedia.org/w/index.php?title=List_of_the_busiest_airports_in_the_United_States"
                         "&oldid=1153261960&action=raw", "wiki/busiest_oldid_1153261960.wikitext"),
    **{f"meta_{i}": (f"{CDC}/api/views/{i}.json", f"meta_{i}.json")
       for i in ("2ew6-ywp6", "g653-rqe2", "vbim-akqf", "n8mc-b4w4")},
    **{f"meta_bts_{i}": (f"https://data.bts.gov/api/views/{i}.json", f"meta_bts_{i}.json")
       for i in ("xnub-2sc4", "2ydv-qfge")},
    **{f"tiger_arealm_{s}": (f"{CENSUS}/geo/tiger/TIGER2020/AREALM/tl_2020_{s}_arealm.zip",
                             f"tiger2020/tl_2020_{s}_arealm.zip") for s in HUB_STATES},
}
# TIGER/Line 2020 area-landmark classes for airports (the 2020 files code airport grounds as K2457)
AIRPORT_MTFCC = ("K2451", "K2457")
FAA_CY2021_URL = "https://www.faa.gov/sites/faa.gov/files/2022-09/cy21-commercial-service-enplanements.xlsx"
SOQL = {    # name: (endpoint, SoQL parameters, file under data/pandemic/raw/)
    "nwss_metric_2021": (f"{CDC}/resource/2ew6-ywp6.csv",
                         {"$where": "date_end >= '2021-03-15' and date_start <= '2021-08-15'",
                          "$order": "key_plot_id,date_end", "$limit": "50000"},
                         "nwss_metric_2ew6-ywp6_2021-03-15_2021-08-15.csv"),
    "nwss_sites_alltime": (f"{CDC}/resource/2ew6-ywp6.csv",
                           {"$select": "key_plot_id,wwtp_jurisdiction,county_fips,min(date_start) as first_start,"
                                       "max(date_end) as last_end,count(*) as n_rows",
                            "$group": "key_plot_id,wwtp_jurisdiction,county_fips", "$order": "key_plot_id",
                            "$limit": "50000"},
                           "nwss_metric_2ew6-ywp6_sites_alltime.csv"),
    "nwss_conc_2021": (f"{CDC}/resource/g653-rqe2.csv",
                       {"$select": "key_plot_id,date,pcr_conc_lin,normalization",
                        "$where": "date between '2021-01-01' and '2021-06-30'", "$order": "key_plot_id,date",
                        "$limit": "50000"},
                       "nwss_conc_g653-rqe2_2021-01_2021-06.csv"),
    "nwss_conc_tx_2024": (f"{CDC}/resource/g653-rqe2.csv",
                          {"$select": "key_plot_id,date,pcr_conc_lin,normalization",
                           "$where": "key_plot_id like '%_tx_%' AND date between '2024-01-15' and '2024-06-15'",
                           "$order": "key_plot_id,date", "$limit": "50000"},
                          "nwss_conc_g653-rqe2_tx_2024-01-15_2024-06-15.csv"),
    "bts_top50_2021": ("https://data.bts.gov/resource/2ydv-qfge.csv",
                       {"$where": "year=2021", "$order": "rank", "$limit": "100"}, "bts_2ydv-qfge_top50_2021.csv"),
    "bts_facilities_largehub": ("https://data.bts.gov/resource/xnub-2sc4.csv",
                                {"$select": "airportcode,airportname,city,state,latitude,longitude,servicelvl,hub,year,"
                                            "buff_size,cntysrv,count(*) as n",
                                 "$where": "mode='Air' AND hub='L'",
                                 "$group": "airportcode,airportname,city,state,latitude,longitude,servicelvl,hub,year,"
                                           "buff_size,cntysrv",
                                 "$order": "year,airportcode", "$limit": "50000"},
                                "bts_xnub-2sc4_air_largehub.csv"),
}
# CDC COVID-19 Case Surveillance Public Use Data (no geography): one set of three queries per earliest date
CDC_DELAY_ENDPOINT = f"{CDC}/resource/vbim-akqf.json"
CDC_DELAY_WHERE = "cdc_case_earliest_dt = '{day}T00:00:00'"
CDC_DELAY_CLINICAL = " AND (onset_dt IS NOT NULL OR pos_spec_dt IS NOT NULL)"
CDC_DELAY_QUERIES = {
    "counts": {"$select": "count(*) as n, count(cdc_report_dt) as n_rep, count(onset_dt) as n_onset, "
                          "count(pos_spec_dt) as n_spec"},
    "all": {"$select": "date_diff_d(cdc_report_dt, cdc_case_earliest_dt) as d, count(*) as n", "$group": "d",
            "$order": "d", "$limit": "50000"},
    "clin": {"$select": "date_diff_d(cdc_report_dt, cdc_case_earliest_dt) as d, count(*) as n", "$group": "d",
             "$order": "d", "$limit": "50000"},
}
DELAY_MAX = 60      # registered: drop negative delays and delays over 60 days


def soql_url(endpoint: str, params: dict) -> str:
    return endpoint + "?" + urlencode(params, quote_via=quote)


def cdc_delay_url(day: date, kind: str) -> str:
    params = dict(CDC_DELAY_QUERIES[kind])
    params["$where"] = CDC_DELAY_WHERE.format(day=day.isoformat()) + (CDC_DELAY_CLINICAL if kind == "clin" else "")
    return soql_url(CDC_DELAY_ENDPOINT, params)


def _days(d0: date, d1: date):
    d = d0
    while d <= d1:
        yield d
        d += timedelta(days=1)


# ====================================================================================================== the loader
@dataclass
class Region:
    """The n counties nearest to a centre county (centre first). Arrays are indexed like `fips`."""
    center_fips: str
    fips: list
    names: list
    state: list                 # USPS codes
    lat: np.ndarray             # internal point (Census Gazetteer 2020), degrees
    lon: np.ndarray
    dist_km: np.ndarray         # great-circle distance from the centre county's internal point
    xy_km: np.ndarray           # (n, 2) east, north on a local equirectangular plane centred on the centre county
    pop: np.ndarray             # (n,) Census PEP vintage 2021, 1 July 2020
    C: np.ndarray               # (n, n) population matrix: C[i, j] people living in j working in i; column sums = pop
    W: np.ndarray               # (n, n) workers only; column sums = ACS resident workers (see module docstring)
    workers: np.ndarray         # (n,) ACS 2016-2020 resident workers (all US workplaces)
    partners: np.ndarray        # (n, 6) int: six largest partners by C[i, j] + C[j, i] (ties: distance); -1 if n < 7
    nwss: np.ndarray            # (n,) bool: an NWSS site reported (metric date_end) between 2021-04-01 and 2021-07-31
    nwss_ever: np.ndarray       # (n,) bool: an NWSS site at any time in the archive (2020-06 to 2025-09); flagged
    airport: np.ndarray         # (n,) bool: contains an FAA CY2021 large-hub airport
    dates: list                 # datetime.date, 2020-12-01 .. 2021-08-31
    cases_cum: np.ndarray       # (len(dates), n) JHU CSSE cumulative confirmed cases
    cases_missing: np.ndarray   # (n,) bool: no county-level JHU series (no row, or zero throughout); zeros filled
    commuting_missing: np.ndarray   # (n,) bool: no ACS residence rows for this FIPS (C[j, j] = pop_j)
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.fips)


def _haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _read_csv(path, **kw):
    import pandas as pd
    return pd.read_csv(path, dtype={"fips": str, "county_fips": str, "residence_fips": str, "work_fips": str,
                                    "state_fips": str}, **kw)


def _inputs_signature() -> str:
    h = hashlib.sha1(f"v{CACHE_VERSION}".encode())
    for p in PROCESSED:
        st = p.stat()
        h.update(f"{p.name}:{st.st_size}:{st.st_mtime_ns};".encode())
    return h.hexdigest()


_ARRAYS = ("lat", "lon", "dist_km", "xy_km", "pop", "C", "W", "workers", "partners", "nwss", "nwss_ever", "airport",
           "cases_cum", "cases_missing", "commuting_missing")


def _cache_path(center: str, n: int) -> Path:
    return CACHE / f"region_{center}_{n}.npz"


def _cache_load(center: str, n: int, sig: str):
    p = _cache_path(center, n)
    if not p.exists():
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            if meta.get("signature") != sig:
                return None
            arrs = {k: z[k] for k in _ARRAYS}
        return Region(center_fips=center, fips=meta["fips"], names=meta["names"], state=meta["state"],
                      dates=[date.fromisoformat(d) for d in meta["dates"]], meta=meta["meta"], **arrs)
    except Exception:                                       # a damaged cache is rebuilt
        return None


def _cache_save(reg: Region, sig: str) -> None:
    meta = {"signature": sig, "fips": reg.fips, "names": reg.names, "state": reg.state,
            "dates": [d.isoformat() for d in reg.dates], "meta": reg.meta}
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        gi = CACHE / ".gitignore"
        if not gi.exists():
            gi.write_text("# region arrays rebuilt by pandemicenv.data.load_region; not tracked\n*\n!.gitignore\n")
        p = _cache_path(reg.center_fips, reg.n)
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **{k: getattr(reg, k) for k in _ARRAYS})
        tmp.replace(p)
    except OSError:
        pass


def load_region(center_fips: str = "48113", n: int = 64) -> Region:
    """The n contiguous-US counties nearest to `center_fips` by great-circle distance between Census internal points
    (centre first, ties broken by FIPS), with populations, commuting, partners, NWSS and airport flags and JHU cases."""
    center = str(center_fips).strip().zfill(5)
    n = int(n)
    sig = _inputs_signature()
    reg = _cache_load(center, n, sig)
    if reg is None:
        reg = _build_region(center, n)
        _cache_save(reg, sig)
    return reg


def _build_region(center: str, n: int) -> Region:
    cty = _read_csv(COUNTIES_CSV)
    if center not in set(cty.fips):
        raise KeyError(f"{center} is not a contiguous-US county in {COUNTIES_CSV.name}")
    if not 1 <= n <= len(cty):
        raise ValueError(f"n must be between 1 and {len(cty)}")
    c0 = cty.index[cty.fips == center][0]
    lat0, lon0 = float(cty.lat[c0]), float(cty.lon[c0])
    d = _haversine_km(lat0, lon0, cty.lat.to_numpy(float), cty.lon.to_numpy(float))
    d[c0] = -1.0                                            # the centre first, whatever the rounding
    order = np.lexsort((cty.fips.to_numpy(str), np.round(d, 6)))[:n]
    sub = cty.iloc[order].reset_index(drop=True)
    fips = sub.fips.tolist()
    idx = {f: k for k, f in enumerate(fips)}
    lat, lon = sub.lat.to_numpy(float), sub.lon.to_numpy(float)
    dist = np.maximum(d[order], 0.0)
    xy = np.column_stack([EARTH_RADIUS_KM * np.radians(lon - lon0) * math.cos(math.radians(lat0)),
                          EARTH_RADIUS_KM * np.radians(lat - lat0)])
    pop = sub["pop"].to_numpy(float)

    # commuting: W (workers) and C (population; Pei et al. N)
    fl = _read_csv(COMMUTING_CSV)
    fl = fl[fl.residence_fips.isin(idx)]
    j = fl.residence_fips.map(idx).to_numpy(int)
    i = fl.work_fips.map(idx).fillna(-1).to_numpy(int)
    i = np.where(i < 0, j, i)                               # work outside the region: counted at home
    w = fl.workers.to_numpy(float)
    W = np.zeros((n, n))
    np.add.at(W, (i, j), w)
    workers = W.sum(0)
    commuting_missing = ~np.isin(np.arange(n), np.unique(j))
    out_in_region = workers - np.diag(W)
    C = W.copy()
    C[np.diag_indices(n)] = pop - out_in_region
    if (C.diagonal() < 0).any():
        raise ValueError("a county sends more commuters inside the region than it has residents")

    # partners: six largest C[i, j] + C[j, i] (i != j), ties by distance, then FIPS
    S = W + W.T
    D = _haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    fa = np.array(fips)
    partners = np.full((n, N_PARTNERS), -1, int)
    for a in range(n):
        others = np.array([b for b in range(n) if b != a], int)
        if len(others) == 0:
            continue
        o = others[np.lexsort((fa[others], np.round(D[a, others], 6), -S[a, others]))]
        k = min(N_PARTNERS, len(o))
        partners[a, :k] = o[:k]

    nw = set(_read_csv(NWSS_CSV).fips)
    nw_all = set(_read_csv(NWSS_ALL_CSV).fips)
    ap = set(_read_csv(AIRPORTS_CSV).county_fips)

    # JHU cumulative confirmed cases
    cw = _read_csv(CASES_CSV)
    dcols = [c for c in cw.columns if re.fullmatch(r"\d{4}-\d{2}-\d{2}", c)]
    cw = cw[cw.fips.notna()].drop_duplicates("fips").set_index("fips")
    cases = np.zeros((len(dcols), n))
    missing = np.zeros(n, bool)
    have = cw.index.intersection(fips)
    vals = cw.loc[have, dcols].to_numpy(float)
    for r, f in enumerate(have):
        cases[:, idx[f]] = vals[r]
    for k, f in enumerate(fips):
        if f not in have or cases[-1, k] <= 0:
            missing[k] = True
            cases[:, k] = 0.0

    meta = {"pop_source": "Census PEP vintage 2021, POPESTIMATE2020 (1 July 2020)",
            "commuting_source": "ACS 2016-2020 county-to-county commuting flows, table 1",
            "out_of_region_workers": float(fl.loc[fl.work_fips.map(idx).isna(), "workers"].sum())}
    return Region(center_fips=center, fips=fips, names=sub.name.tolist(), state=sub.state.tolist(), lat=lat, lon=lon,
                  dist_km=dist, xy_km=xy, pop=pop, C=C, W=W, workers=workers, partners=partners,
                  nwss=np.array([f in nw for f in fips]), nwss_ever=np.array([f in nw_all for f in fips]),
                  airport=np.array([f in ap for f in fips]), dates=[date.fromisoformat(c) for c in dcols],
                  cases_cum=cases, cases_missing=missing, commuting_missing=commuting_missing, meta=meta)


def reporting_params() -> dict:
    """data/pandemic/reporting_params.json: delay (mean, shape), weekday_factors (Mon..Sun), backlog
    (weekly_probability, hold_lengths), wastewater_log_sd (value), each with provenance."""
    return json.loads(PARAMS_JSON.read_text())


def region_summary(reg: Region) -> dict:
    off = reg.W.sum() - np.trace(reg.W)
    return {"center": reg.center_fips, "n": reg.n,
            "first10": [f"{nm}, {st} ({f})" for nm, st, f in zip(reg.names[:10], reg.state[:10], reg.fips[:10])],
            "states": dict(collections.Counter(reg.state)),
            "max_dist_km": round(float(reg.dist_km.max()), 1),
            "pop_total": int(round(reg.pop.sum())), "workers_total": int(round(reg.workers.sum())),
            "share_workers_cross_county_in_region": round(float(off / reg.W.sum()), 4),
            "share_workers_out_of_region": round(reg.meta["out_of_region_workers"] / float(reg.W.sum()), 4),
            "nwss_2021": int(reg.nwss.sum()), "nwss_ever": int(reg.nwss_ever.sum()),
            "nwss_ever_names": [reg.names[k] for k in np.nonzero(reg.nwss_ever)[0]],
            "airport": int(reg.airport.sum()), "airport_names": [reg.names[k] for k in np.nonzero(reg.airport)[0]],
            "cases_missing": int(reg.cases_missing.sum()), "commuting_missing": int(reg.commuting_missing.sum()),
            "cases_2021-02-15_to_2021-05-14": int(round(
                reg.cases_cum[reg.dates.index(date(2021, 5, 14))].sum()
                - reg.cases_cum[reg.dates.index(date(2021, 2, 14))].sum()))}


# ====================================================================================================== download
def _fetch(url: str, dest: Path, force: bool = False, tries: int = 4) -> str:
    import urllib.request
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return "kept"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for a in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:   # TLS verified (default)
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            tmp.replace(dest)
            return "fetched"
        except OSError as e:
            if a == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(10 * (a + 1))
    return "failed"


def download(force: bool = False) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, rel) in FILES.items():
        print(name, _fetch(url, RAW / rel, force), flush=True)
    for name, (endpoint, params, rel) in SOQL.items():
        print(name, _fetch(soql_url(endpoint, params), RAW / rel, force), flush=True)
    for day in _days(FIT_START, FIT_END):
        for kind in CDC_DELAY_QUERIES:
            _fetch(cdc_delay_url(day, kind), RAW / "cdc_case_delay" / f"{day.isoformat()}_{kind}.json", force)
    print("cdc_case_delay done", flush=True)


# ====================================================================================================== builders
def _gz_csv(df, path: Path) -> None:
    if path.suffix == ".csv":                       # the package keeps these files uncompressed
        df.to_csv(path, index=False)
        return
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    with open(path, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as g:
        g.write(buf.getvalue().encode())


def build_counties() -> dict:
    import pandas as pd
    with zipfile.ZipFile(RAW / FILES["gazetteer"][1]) as z:
        member = next(m for m in z.namelist() if m.endswith(".txt"))
        g = pd.read_csv(io.BytesIO(z.read(member)), sep="\t", dtype=str, encoding="utf-8")
    g.columns = [c.strip() for c in g.columns]
    g = g.apply(lambda s: s.str.strip())
    g["state_fips"] = g.GEOID.str[:2]
    n_all = len(g)
    g = g[g.state_fips.isin(CONTIGUOUS_FIPS)].copy()
    p21 = pd.read_csv(RAW / FILES["pep_v2021"][1], dtype=str, encoding="latin-1")
    p21 = p21[p21.SUMLEV == "050"].assign(fips=lambda x: x.STATE + x.COUNTY).set_index("fips")
    p20 = pd.read_csv(RAW / FILES["pep_v2020"][1], dtype=str, encoding="latin-1",
                      usecols=["SUMLEV", "STATE", "COUNTY", "POPESTIMATE2020"])
    p20 = p20[p20.SUMLEV == "050"].assign(fips=lambda x: x.STATE + x.COUNTY).set_index("fips")
    out = pd.DataFrame({"fips": g.GEOID, "name": g.NAME, "state": g.USPS, "state_fips": g.state_fips,
                        "lat": g.INTPTLAT.astype(float), "lon": g.INTPTLONG.astype(float),
                        "aland_km2": (g.ALAND.astype(float) / 1e6).round(3)})
    out["pop"] = out.fips.map(p21.POPESTIMATE2020).astype("Int64")
    out["pop_base2020"] = out.fips.map(p21.ESTIMATESBASE2020).astype("Int64")
    out["pop_2021"] = out.fips.map(p21.POPESTIMATE2021).astype("Int64")
    out["pop_v2020"] = out.fips.map(p20.POPESTIMATE2020).astype("Int64")
    missing = out.fips[out["pop"].isna()].tolist()
    if missing:
        raise ValueError(f"no PEP V2021 population for {missing}")
    out = out.sort_values("fips")
    out.to_csv(COUNTIES_CSV, index=False)
    return {"gazetteer_rows": n_all, "contiguous_counties": len(out), "pop_total": int(out["pop"].sum()),
            "pep_v2021_counties_not_in_gazetteer_contiguous":
                sorted(set(p21.index[p21.STATE.isin(CONTIGUOUS_FIPS)]) - set(out.fips)),
            "no_pop_v2020": out.fips[out.pop_v2020.isna()].tolist()}


def build_commuting() -> dict:
    import openpyxl
    import pandas as pd
    wb = openpyxl.load_workbook(RAW / FILES["acs_commuting"][1], read_only=True, data_only=True)
    ws = wb.worksheets[0]
    rows, drop = [], collections.Counter()
    for row in ws.iter_rows(min_row=9, values_only=True):
        rs, rc, _, _, wst, wc, wname, _, workers = row[:9]
        if not (isinstance(rs, str) and len(rs) == 2 and rs.isdigit()):
            break                                           # footnotes after the last flow
        w = int(workers or 0)
        if rs not in US_STATE_FIPS:
            drop["residence_puerto_rico_rows"] += 1
            drop["residence_puerto_rico_workers"] += w
            continue
        if not (isinstance(wst, str) and len(wst) == 3 and wst[0] == "0" and wst[1:] in US_STATE_FIPS):
            kind = "workplace_puerto_rico" if wst == "072" else "workplace_foreign"
            drop[kind + "_rows"] += 1
            drop[kind + "_workers"] += w
            continue
        rows.append((rs + rc, wst[1:] + wc, w))
    wb.close()
    df = pd.DataFrame(rows, columns=["residence_fips", "work_fips", "workers"])
    df = df.sort_values(["residence_fips", "work_fips"])
    _gz_csv(df, COMMUTING_CSV)
    cty = set(_read_csv(COUNTIES_CSV).fips)
    res = set(df.residence_fips)
    return {"rows_kept": len(df), "workers_kept": int(df.workers.sum()), **dict(drop),
            "contiguous_counties_without_residence_rows": sorted(cty - res),
            "residence_fips_not_in_counties_csv_contiguous": sorted(
                f for f in res - cty if f[:2] in CONTIGUOUS_FIPS)}


def build_cases() -> dict:
    import pandas as pd
    j = pd.read_csv(RAW / FILES["jhu_confirmed"][1], dtype=str)
    j = j[j.iso2 == "US"].copy()

    def fips5(x):
        if not isinstance(x, str) or not x.strip():
            return ""
        return str(int(float(x))).zfill(5)
    j["fips"] = j.FIPS.map(fips5)
    cols = {}
    for c in j.columns:
        m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2})", c)
        if m:
            d = date(2000 + int(m.group(3)), int(m.group(1)), int(m.group(2)))
            if CASES_START - timedelta(days=1) <= d <= CASES_END:
                cols[c] = d.isoformat()
    out = j[["UID", "fips", "Admin2", "Province_State"] + list(cols)].rename(
        columns={"UID": "uid", "Admin2": "admin2", "Province_State": "province_state", **cols})
    for c in cols.values():
        out[c] = out[c].astype(float).astype(int)
    first = CASES_START.isoformat()
    prev = (CASES_START - timedelta(days=1)).isoformat()
    dcols = [c for c in cols.values() if c >= first]
    _gz_csv(out.drop(columns=[prev]), CASES_CSV)
    # downward corrections of county series inside the window (from 2020-12-01 against 2020-11-30)
    cty = set(_read_csv(COUNTIES_CSV).fips)
    cz = out[out.fips.isin(cty)]
    m = cz[[prev] + dcols].to_numpy(float)
    dif = np.diff(m, axis=1)
    rr, cc = np.nonzero(dif < 0)
    neg = pd.DataFrame({"fips": cz.fips.to_numpy()[rr], "date": np.array(dcols)[cc],
                        "cum_prev": m[rr, cc].astype(int), "cum": m[rr, cc + 1].astype(int),
                        "diff": dif[rr, cc].astype(int)}).sort_values(["fips", "date"])
    _gz_csv(neg, CASES_NEG_CSV)
    no_row = sorted(cty - set(cz.fips))
    zero = sorted(cz.fips[cz[dcols[-1]] <= 0])
    return {"rows": len(out), "county_rows_contiguous": len(cz), "days": len(dcols),
            "contiguous_counties_without_jhu_row": no_row, "contiguous_counties_zero_throughout": zero,
            "negative_county_days": len(neg), "counties_with_negative_days": int(neg.fips.nunique()),
            "negative_cases_total": int(neg["diff"].sum())}


def build_nwss() -> dict:
    import pandas as pd
    cty = _read_csv(COUNTIES_CSV).set_index("fips")
    m = pd.read_csv(RAW / SOQL["nwss_metric_2021"][2], dtype=str)
    rule_end = (m.date_end >= NWSS_START.isoformat()) & (m.date_end <= NWSS_END.isoformat())
    rule_overlap = (m.date_end >= NWSS_START.isoformat()) & (m.date_start <= NWSS_END.isoformat())

    def explode(df):
        df = df.assign(fips=df.county_fips.str.split(",")).explode("fips")
        df["fips"] = df.fips.str.strip().str.zfill(5)
        return df[df.fips.str.fullmatch(r"\d{5}")]
    w = explode(m[rule_end])
    agg = w.groupby("fips").agg(n_sites=("key_plot_id", "nunique"),
                                jurisdictions=("wwtp_jurisdiction", lambda s: ";".join(sorted(set(s)))),
                                first_date_end=("date_end", "min"), last_date_end=("date_end", "max"),
                                sites=("key_plot_id", lambda s: ";".join(sorted(set(s))))).reset_index()
    agg.insert(1, "name", agg.fips.map(cty.name))
    agg.insert(2, "state", agg.fips.map(cty.state))
    agg.to_csv(NWSS_CSV, index=False)
    ov = explode(m[rule_overlap])
    s = explode(pd.read_csv(RAW / SOQL["nwss_sites_alltime"][2], dtype=str))
    al = s.groupby("fips").agg(n_sites=("key_plot_id", "nunique"), first_date=("first_start", "min"),
                               last_date=("last_end", "max"),
                               jurisdictions=("wwtp_jurisdiction", lambda x: ";".join(sorted(set(x))))).reset_index()
    al.insert(1, "name", al.fips.map(cty.name))
    al.insert(2, "state", al.fips.map(cty.state))
    al.to_csv(NWSS_ALL_CSV, index=False)
    tx = al[al.fips.str.startswith("48")]
    return {"metric_rows_in_extract": len(m), "metric_rows_date_end_in_window": int(rule_end.sum()),
            "sites_2021": int(m[rule_end].key_plot_id.nunique()), "counties_2021": len(agg),
            "counties_2021_overlap_rule": int(ov.fips.nunique()),
            "jurisdictions_2021": sorted(set(m[rule_end].wwtp_jurisdiction)),
            "rows_with_comma_separated_fips_2021": int(m[rule_end].county_fips.str.contains(",").sum()),
            "counties_2021_not_contiguous": sorted(set(agg.fips) - set(cty.index)),
            "sites_alltime": int(s.key_plot_id.nunique()), "counties_alltime": len(al),
            "texas_counties_alltime": len(tx), "texas_first_date": tx.first_date.min() if len(tx) else None}


# ---------------------------------------------------------------------------------------------- airports
def _shp_records(shp: bytes):
    """polygon records of an ESRI shapefile: list of (bbox, [rings as (k, 2) lon/lat arrays]); null shapes -> None"""
    out, pos = [], 100
    while pos + 8 <= len(shp):
        _, clen = struct.unpack(">ii", shp[pos:pos + 8])
        pos += 8
        c = shp[pos:pos + 2 * clen]
        pos += 2 * clen
        stype = struct.unpack("<i", c[:4])[0]
        if stype == 0:
            out.append(None)
            continue
        if stype not in (5, 15, 25):
            raise ValueError(f"shape type {stype} is not a polygon")
        bbox = struct.unpack("<4d", c[4:36])
        nparts, npts = struct.unpack("<ii", c[36:44])
        parts = list(np.frombuffer(c, "<i4", nparts, 44)) + [npts]
        pts = np.frombuffer(c, "<f8", 2 * npts, 44 + 4 * nparts).reshape(npts, 2)
        out.append((bbox, [pts[parts[k]:parts[k + 1]] for k in range(nparts)]))
    return out


def _dbf_records(dbf: bytes):
    nrec = struct.unpack("<I", dbf[4:8])[0]
    hlen, rlen = struct.unpack("<HH", dbf[8:12])
    fields, p = [], 32
    while dbf[p] != 0x0D:
        fields.append((dbf[p:p + 11].split(b"\0")[0].decode("ascii"), dbf[p + 16]))
        p += 32
    rows = []
    for r in range(nrec):
        rec = dbf[hlen + r * rlen: hlen + (r + 1) * rlen]
        q, d = 1, {}
        for name, flen in fields:
            d[name] = rec[q:q + flen].decode("utf-8", "replace").strip()
            q += flen
        rows.append(d)
    return rows


def _read_shapefile(zpath: Path, stem: str):
    with zipfile.ZipFile(zpath) as z:
        recs = _shp_records(z.read(stem + ".shp"))
        attrs = _dbf_records(z.read(stem + ".dbf"))
    if len(recs) != len(attrs):
        raise ValueError(f"{zpath.name}: {len(recs)} shapes, {len(attrs)} attribute rows")
    return list(zip(attrs, recs))


def _inside(rings, pts) -> np.ndarray:
    """even-odd point-in-polygon over all rings (outer rings, holes and separate parts)"""
    from matplotlib.path import Path as MPath
    res = np.zeros(len(pts), bool)
    for ring in rings:
        res ^= MPath(ring).contains_points(pts)
    return res


def _wiki_hubs(path: Path) -> dict:
    """the 'Large hubs' and 'Medium hubs' tables (rank by CY2021, IATA code, CY2021 enplanements) of the 5 May 2023
    revision of the Wikipedia list, which transcribes the FAA file 'CY 2021 Commercial Service Airports, Rank Order'"""
    t = path.read_text(encoding="utf-8").split("\n")

    def clean(s):
        s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", s)
        return re.sub(r"<[^>]*>", "", s).strip()
    i0 = next(i for i, ln in enumerate(t) if ln.startswith("===Large hubs"))
    i1 = next(i for i, ln in enumerate(t) if ln.startswith("===Medium hubs"))
    i2 = next(i for i, ln in enumerate(t) if i > i1 and ln.startswith("==") and not ln.startswith("===Medium"))
    out = {}
    for hub, (a, b) in {"L": (i0, i1), "M": (i1, i2)}.items():
        cur, rows = [], []
        for ln in t[a:b] + ["|-"]:
            if ln.startswith("|-") or ln.startswith("|}"):
                if len(cur) > 5:
                    rows.append(cur)
                cur = []
            elif ln.startswith("|") and not ln.startswith("|+"):
                cur.extend(clean(c) for c in ln[1:].split("||"))
        for r in rows:
            out[r[2]] = {"hub": hub, "rank": int(r[0]), "name": r[1], "state": r[4],
                         "enplanements_cy2021": int(r[5].replace(",", ""))}
    return out


def build_airports() -> dict:
    import pandas as pd
    hubs = _wiki_hubs(RAW / FILES["wiki_hubs_cy2021"][1])
    large = {k: v for k, v in hubs.items() if v["hub"] == "L"}
    bts = pd.read_csv(RAW / SOQL["bts_top50_2021"][2], dtype={"airport": str}).set_index("airport")
    bts_top = set(bts.index[bts["rank"] <= len(large)])
    check = {"faa_large_hubs": len(large), "bts_top_same_set": bts_top == set(large),
             "rank_differences_faa_bts": {k: [v["rank"], int(bts.loc[k, "rank"])] for k, v in large.items()
                                          if k in bts.index and int(bts.loc[k, "rank"]) != v["rank"]},
             "max_rel_diff_faa_bts": max(abs(int(bts.loc[k, "enplaned_passengers"]) / v["enplanements_cy2021"] - 1)
                                         for k, v in large.items() if k in bts.index),
             "first_medium": min((v["rank"], k) for k, v in hubs.items() if v["hub"] == "M")[1]}
    counties = _read_shapefile(RAW / FILES["tiger_county"][1], "tl_2020_us_county")
    rows, notes = [], {}
    for code, v in sorted(large.items(), key=lambda kv: kv[1]["rank"]):
        lat, lon = float(bts.loc[code, "latitude"]), float(bts.loc[code, "longitude"])
        sfips = next(a["STATEFP"] for a, r in counties if r and r[0][0] <= lon <= r[0][2] and r[0][1] <= lat <= r[0][3]
                     and _inside(r[1], np.array([[lon, lat]]))[0])
        lm = _read_shapefile(RAW / FILES[f"tiger_arealm_{sfips}"][1], f"tl_2020_{sfips}_arealm")
        air = [(a, r) for a, r in lm if r and a["MTFCC"] in AIRPORT_MTFCC]
        hit = [(a, r) for a, r in air if r[0][0] <= lon <= r[0][2] and r[0][1] <= lat <= r[0][3]
               and _inside(r[1], np.array([[lon, lat]]))[0]]
        if not hit:                                         # the nearest airport polygon within 5 km
            dd = [(_haversine_km(lat, lon, float(a["INTPTLAT"]), float(a["INTPTLON"])), k) for k, (a, r) in
                  enumerate(air)]
            dmin, kmin = min(dd)
            if dmin > 5:
                raise ValueError(f"{code}: no TIGER airport polygon within 5 km")
            hit = [air[kmin]]
        name = max(hit, key=lambda ar: float(ar[0]["ALAND"]))[0]["FULLNAME"]
        parts = [(a, r) for a, r in air if a["FULLNAME"] == name
                 and _haversine_km(lat, lon, float(a["INTPTLAT"]), float(a["INTPTLON"])) < 15]
        rings = [ring for _, r in parts for ring in r[1]]
        bb = np.array([r[0] for _, r in parts])
        x0, y0, x1, y1 = bb[:, 0].min(), bb[:, 1].min(), bb[:, 2].max(), bb[:, 3].max()
        step = 0.0004                                       # about 45 m north-south
        gx = np.arange(x0, x1, step / math.cos(math.radians(lat)))
        gy = np.arange(y0, y1, step)
        P = np.column_stack([np.repeat(gx, len(gy)), np.tile(gy, len(gx))])
        P = P[_inside(rings, P)]
        shares = {}
        for a, r in counties:
            if r is None or r[0][2] < x0 or r[0][0] > x1 or r[0][3] < y0 or r[0][1] > y1:
                continue
            k = int(_inside(r[1], P).sum())
            if k:
                shares[a["GEOID"]] = (k / len(P), a["NAMELSAD"])
        ref = next(a["GEOID"] for a, r in counties if r and r[0][0] <= lon <= r[0][2] and r[0][1] <= lat <= r[0][3]
                   and _inside(r[1], np.array([[lon, lat]]))[0])
        keep = {g: s for g, s in shares.items() if s[0] >= 0.01 or g == ref}
        notes[code] = {"tiger_name": name, "tiger_polygons": len(parts), "grid_points": len(P),
                       "shares": {g: round(s[0], 4) for g, s in sorted(shares.items(), key=lambda x: -x[1][0])}}
        for g, (s, nm) in sorted(keep.items(), key=lambda x: -x[1][0]):
            rows.append({"airport_code": code, "airport_name": v["name"], "state": v["state"], "county_fips": g,
                         "county_name": nm, "area_share": round(s, 4), "contains_reference_point": g == ref,
                         "hub_cy2021": "L", "rank_cy2021": v["rank"], "enplanements_cy2021": v["enplanements_cy2021"],
                         "enplanements_2021_bts": int(bts.loc[code, "enplaned_passengers"]),
                         "reference_lat": lat, "reference_lon": lon, "tiger_airport_name": name})
    df = pd.DataFrame(rows)
    df.to_csv(AIRPORTS_CSV, index=False)
    return {"check": check, "airports": len(large), "airport_county_rows": len(df),
            "straddling": {k: list(v["shares"]) for k, v in notes.items()
                           if sum(1 for s in v["shares"].values() if s >= 0.01) > 1},
            "notes": notes}


# ---------------------------------------------------------------------------------------------- reporting fits
def _gamma_fit(counts: dict, dmax: int = DELAY_MAX, disc: str = "round") -> dict:
    """maximum-likelihood gamma for integer delays 0..dmax, right-truncated at dmax. disc='round': the delay in days is
    the continuous delay rounded to the nearest day, P(d) = F(d + 1/2) - F(d - 1/2) (F(1/2) for d = 0), as
    pandemicenv.task.gamma_pmf draws it; disc='floor': P(d) = F(d + 1) - F(d)."""
    from scipy import optimize, stats
    d = np.arange(dmax + 1)
    n = np.array([counts.get(int(k), 0) for k in d], float)
    if disc == "round":
        edges = np.concatenate([[0.0], d + 0.5])
    else:
        edges = np.concatenate([d, [dmax + 1.0]]).astype(float)

    def nll(p):
        k, th = np.exp(p)
        F = stats.gamma.cdf(edges, k, scale=th)
        pr = np.diff(F) / max(F[-1] - F[0], 1e-300)
        return -(n * np.log(np.maximum(pr, 1e-300))).sum()
    m = (d * n).sum() / n.sum()
    v = ((d - m) ** 2 * n).sum() / n.sum()
    best = None
    for k0 in (0.3, 1.0, max(m * m / v, 0.05)):
        r = optimize.minimize(nll, np.log([k0, max(m, 0.5) / k0]), method="Nelder-Mead",
                              options={"xatol": 1e-10, "fatol": 1e-8, "maxiter": 20000})
        if best is None or r.fun < best.fun:
            best = r
    k, th = np.exp(best.x)
    F = stats.gamma.cdf(edges, k, scale=th)
    pmf = np.diff(F) / (F[-1] - F[0])
    return {"mean": float(k * th), "shape": float(k), "scale": float(th), "n": int(n.sum()),
            "mean_of_fitted_pmf_0_to_dmax": float((d * pmf).sum()),
            "sample_mean_days": float(m), "sample_sd_days": float(math.sqrt(v)), "share_0_days": float(n[0] / n.sum()),
            "neg_log_lik": float(best.fun), "converged": bool(best.success), "discretisation": disc,
            "truncation_days": dmax}


def fit_delay() -> dict:
    tot = collections.Counter()
    hist = {"all": collections.Counter(), "clin": collections.Counter()}
    days = list(_days(FIT_START, FIT_END))
    for day in days:
        r = json.loads((RAW / "cdc_case_delay" / f"{day.isoformat()}_counts.json").read_text())[0]
        for k, v in r.items():
            tot[k] += int(v)
        for kind in hist:
            for row in json.loads((RAW / "cdc_case_delay" / f"{day.isoformat()}_{kind}.json").read_text()):
                hist[kind]["null" if row.get("d") is None else int(row["d"])] += int(row["n"])
    out = {}
    for kind, h in hist.items():
        ds = {k: v for k, v in h.items() if k != "null"}
        keep = {k: v for k, v in ds.items() if 0 <= k <= DELAY_MAX}
        out[kind] = {"records": int(sum(h.values())), "report_date_missing": int(h.get("null", 0)),
                     "negative_delay_dropped": int(sum(v for k, v in ds.items() if k < 0)),
                     "over_60_days_dropped": int(sum(v for k, v in ds.items() if k > DELAY_MAX)),
                     "over_365_days": int(sum(v for k, v in ds.items() if k > 365)),
                     "kept": int(sum(keep.values())),
                     "fit": _gamma_fit(keep, disc="round"), "fit_floor": _gamma_fit(keep, disc="floor"),
                     "histogram_0_60": [int(keep.get(k, 0)) for k in range(DELAY_MAX + 1)]}
    noclin = {k: hist["all"][k] - hist["clin"].get(k, 0) for k in hist["all"] if k != "null"}
    out["no_clinical_date"] = {"kept": int(sum(v for k, v in noclin.items() if 0 <= k <= DELAY_MAX)),
                               "share_0_days": float(noclin.get(0, 0) / max(1, sum(
                                   v for k, v in noclin.items() if 0 <= k <= DELAY_MAX)))}
    out["column_counts"] = {"records_earliest_dt_in_window": tot["n"], "cdc_report_dt_non_null": tot["n_rep"],
                            "onset_dt_non_null": tot["n_onset"], "pos_spec_dt_non_null": tot["n_spec"]}
    return out


def _texas_new_cases():
    """daily new cases (negative differences set to 0) of the 254 Texas county rows of the processed JHU file"""
    cw = _read_csv(CASES_CSV)
    cty = set(_read_csv(COUNTIES_CSV).fips)
    tx = cw[cw.fips.notna() & cw.fips.str.startswith("48") & cw.fips.isin(cty)]
    dcols = [c for c in cw.columns if re.fullmatch(r"\d{4}-\d{2}-\d{2}", c)]
    cum = tx[dcols].to_numpy(float).T                       # (T, K)
    dates = [date.fromisoformat(c) for c in dcols]
    new = np.maximum(np.diff(cum, axis=0), 0.0)             # new[t] belongs to dates[t + 1]
    return dates[1:], new, tx.fips.tolist(), cum


def fit_weekday() -> dict:
    dates, new, fips, _ = _texas_new_cases()
    state = new.sum(1)
    ratio = collections.defaultdict(list)
    for t, d in enumerate(dates):
        if FIT_START <= d <= FIT_END:
            m7 = state[t - 3:t + 4].mean()
            ratio[d.weekday()].append(state[t] / m7)
    raw = np.array([np.median(ratio[w]) for w in range(7)])
    f = raw / raw.mean()
    return {**{WEEKDAYS[w]: round(float(f[w]), 4) for w in range(7)},
            "order": list(WEEKDAYS), "raw_median_ratio": [round(float(x), 4) for x in raw],
            "n_days_per_weekday": [len(ratio[w]) for w in range(7)], "counties": len(fips),
            "state_new_cases_in_window": int(sum(state[t] for t, d in enumerate(dates) if FIT_START <= d <= FIT_END))}


def fit_backlog() -> dict:
    dates, new, fips, _ = _texas_new_cases()
    T, K = new.shape
    win = np.array([FIT_START <= d <= FIT_END for d in dates])
    t_idx = np.nonzero(win)[0]
    csum = np.vstack([np.zeros((1, K)), np.cumsum(new, axis=0)])
    trail = np.full((T, K), np.nan)                         # mean of the 28 days before day t
    trail[28:] = (csum[28:T] - csum[0:T - 28]) / 28.0
    elig = (trail >= 2.0) & win[:, None]
    hold = collections.Counter()
    runs_len = collections.Counter()
    fail_release = collections.Counter()
    events = []
    for k in range(K):
        x = new[:, k]
        t = 1
        while t < T:
            if x[t] == 0 and x[t - 1] > 0:
                s = t
                while t < T and x[t] == 0:
                    t += 1
                if t >= T:
                    break                                   # run reaches the end of the data: no release seen
                L, rel = t - s, t
                if win[s] and trail[s, k] >= 2.0:
                    runs_len[L] += 1
                    if 3 <= L <= 7:
                        if x[rel] >= trail[s, k] * L:
                            hold[L] += 1
                            events.append({"fips": fips[k], "start": dates[s].isoformat(), "length": L,
                                           "release": dates[rel].isoformat(), "released": int(x[rel]),
                                           "trailing_mean": round(float(trail[s, k]), 2)})
                        else:
                            fail_release[L] += 1
            else:
                t += 1
    cdays = int(elig.sum())
    n_ev = sum(hold.values())
    start_wd = collections.Counter(date.fromisoformat(e["start"]).weekday() for e in events)
    weekday_starts = sum(v for k, v in start_wd.items() if k < 5)
    storm = sum(1 for e in events if "2021-02-10" <= e["start"] <= "2021-02-21")
    return {"weekly_probability": round(n_ev / (cdays / 7.0), 5), "events": n_ev,
            "start_weekday_counts": {WEEKDAYS[k]: start_wd.get(k, 0) for k in range(7)},
            "weekly_probability_runs_starting_mon_to_fri": round(weekday_starts / (cdays / 7.0), 5),
            "events_starting_2021-02-10_to_2021-02-21_winter_storm": storm,
            "eligible_county_days": cdays, "county_weeks": round(cdays / 7.0, 1),
            "eligible_counties": int(elig.any(0).sum()), "counties": K,
            "hold_lengths": {str(L): hold.get(L, 0) for L in range(3, 8)},
            "runs_3_7_failing_release": {str(L): fail_release.get(L, 0) for L in range(3, 8)},
            "zero_runs_by_length_at_eligible_starts": {str(L): runs_len[L] for L in sorted(runs_len)},
            "counties_with_events": len({e["fips"] for e in events}), "event_list": events}


def _median3_resid(y: np.ndarray) -> np.ndarray:
    if len(y) < 3:
        return np.array([])
    med = np.median(np.stack([y[:-2], y[1:-1], y[2:]]), axis=0)
    return y[1:-1] - med


def _median7d_resid(days: np.ndarray, y: np.ndarray) -> np.ndarray:
    r = []
    for k in range(len(y)):
        w = np.abs(days - days[k]) <= 3
        if w.sum() >= 3:
            r.append(y[k] - np.median(y[w]))
    return np.array(r)


def _jurisdiction(key_plot_id):
    """two-letter jurisdiction of an NWSS key_plot_id (NWSS_tx_123_..., WWS_tx_123_..., CDC_VERILY_tx_123_...)"""
    return key_plot_id.str.extract(r"(?:^|_)([a-z]{2})_\d+_", expand=False)


def _ww_sd(path: Path, d0: date, d1: date, juris: str | None = None, min_resid: int = 5) -> dict:
    import pandas as pd
    c = pd.read_csv(path, dtype=str)
    c["juris"] = _jurisdiction(c.key_plot_id)
    if juris:
        c = c[c.juris == juris]
    c["date"] = pd.to_datetime(c.date)
    c = c[(c.date >= pd.Timestamp(d0)) & (c.date <= pd.Timestamp(d1))]
    c["y"] = np.log(c.pcr_conc_lin.astype(float))
    c = c[np.isfinite(c.y)]
    c = c.groupby(["key_plot_id", "date"], as_index=False).y.mean()     # one value per site and day
    res = {"3sample": [], "7day": []}
    n_samples = {"3sample": 0, "7day": 0}
    for _, g in c.sort_values("date").groupby("key_plot_id"):
        y = g.y.to_numpy()
        days = ((g.date - pd.Timestamp(d0)).dt.days).to_numpy()
        for name, r in (("3sample", _median3_resid(y)), ("7day", _median7d_resid(days, y))):
            if len(r) >= min_resid:
                res[name].append(float(np.std(r, ddof=1)))
                n_samples[name] += len(y)
    return {name: {"median_site_sd": round(float(np.median(v)), 4) if v else None, "n_sites": len(v),
                   "n_samples": n_samples[name], "iqr_site_sd": [round(float(q), 4) for q in
                                                                np.percentile(v, [25, 75])] if v else None}
            for name, v in res.items()} | {"sites_in_extract": int(c.key_plot_id.nunique()),
                                           "samples_in_extract": len(c),
                                           "jurisdictions": sorted(set(_jurisdiction(c.key_plot_id).dropna()))}


def _median3_factor(seed: int = 0, n: int = 400_000) -> float:
    """sd of y - median3(y) for iid standard normal y (flat signal): the estimator's scale under pure noise"""
    y = np.random.default_rng(seed).standard_normal(n)
    return float(np.std(_median3_resid(y), ddof=1))


def fit_wastewater() -> dict:
    main = _ww_sd(RAW / SOQL["nwss_conc_2021"][2], FIT_START, FIT_END)
    tx_main = _ww_sd(RAW / SOQL["nwss_conc_2021"][2], FIT_START, FIT_END, juris="tx")
    tx24 = _ww_sd(RAW / SOQL["nwss_conc_tx_2024"][2], date(2024, 2, 1), date(2024, 5, 31), juris="tx")
    f = _median3_factor()
    v = main["3sample"]["median_site_sd"]
    return {"value": v, "units": "natural log of concentration",
            "n_sites": main["3sample"]["n_sites"], "n_samples": main["3sample"]["n_samples"],
            "scope": "all sites: the archived concentration data have no Texas sample before 27 February 2022 "
                     "(none in February to May 2021); the 2021 sites are in AZ, MO, MT, OR and WV",
            "flag": "not Texas: Texas is absent from the 2021 data; a Texas 2024 sensitivity is given below",
            "method": "per site: residuals of ln(pcr_conc_lin) from the centred 3-sample moving median (interior "
                      "samples; one value per site and day), sd with ddof=1, sites with at least 5 residuals; value = "
                      "median over sites",
            "texas_sites_2021_feb_may": tx_main["sites_in_extract"],
            "all_sites_2021": main, "sensitivity_texas_2024_feb_may": tx24,
            "median3_scale_under_iid_normal_noise": round(f, 4),
            "value_iid_normal_equivalent": round(v / f, 4) if v else None,
            "value_log10": round(v / math.log(10), 4) if v else None}


# ---------------------------------------------------------------------------------------------- build all
def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_all() -> dict:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary = {"built": now, "steps": {}}
    for name, fn in (("counties", build_counties), ("commuting", build_commuting), ("cases", build_cases),
                     ("nwss", build_nwss), ("airports", build_airports)):
        t0 = time.time()
        summary["steps"][name] = fn()
        print(f"{name}: {time.time() - t0:.1f} s", flush=True)
    delay = fit_delay()
    weekday = fit_weekday()
    backlog = fit_backlog()
    ww = fit_wastewater()
    reg, alt = delay["all"], delay["clin"]
    params = {
        "generated": now[:10],
        "registration": "registrations/prereg_pandemic_pilot.md (World: Reporting, Wastewater); fitted before any "
                        "model episode",
        "delay": {
            "mean": round(reg["fit"]["mean"], 4), "shape": round(reg["fit"]["shape"], 4),
            "scale": round(reg["fit"]["scale"], 4), "n": reg["fit"]["n"],
            "mean_of_fitted_daily_pmf_0_60": round(reg["fit"]["mean_of_fitted_pmf_0_to_dmax"], 4),
            "scope": "NATIONAL. The registration asks for Texas, but the line list with day-level dates (vbim-akqf) "
                     "has no geography and the geography version (n8mc-b4w4) has only case_month and week-level "
                     "intervals to onset and specimen (no report date), so no Texas day-level source exists",
            "definition": "delay = date_diff_d(cdc_report_dt, cdc_case_earliest_dt) in days, records whose "
                          "cdc_case_earliest_dt is 2021-02-01 to 2021-05-31; negative delays and delays over 60 days "
                          "dropped; gamma by maximum likelihood, right-truncated at 60 days, discretised by rounding "
                          "(P(d) = F(d + 1/2) - F(d - 1/2), as pandemicenv.task.gamma_pmf draws it)",
            "sample": {k: reg[k] for k in ("records", "report_date_missing", "negative_delay_dropped",
                                           "over_60_days_dropped", "over_365_days", "kept")},
            "fit_floor_discretisation": {k: round(reg["fit_floor"][k], 4) for k in ("mean", "shape")},
            "caveat": "cdc_report_dt is deprecated by CDC and is the date a record was first submitted to the CDC "
                      "database, not the date the county published the case; "
                      f"{reg['over_60_days_dropped'] / reg['records']:.1%} of the window's records reached CDC more "
                      "than 60 days after their earliest date (dropped by the registered rule), and records with "
                      "neither onset nor specimen date have earliest date = report date by construction "
                      f"({delay['no_clinical_date']['share_0_days']:.1%} of the kept ones have delay 0), which piles "
                      "mass at 0",
            "proposed_alternative_not_applied": {
                "definition": "the same, restricted to records with an onset or positive-specimen date "
                              "(onset_dt IS NOT NULL OR pos_spec_dt IS NOT NULL), so the earliest date is a clinical "
                              "date and not the report date itself",
                "mean": round(alt["fit"]["mean"], 4), "shape": round(alt["fit"]["shape"], 4),
                "scale": round(alt["fit"]["scale"], 4), "n": alt["fit"]["n"],
                "mean_of_fitted_daily_pmf_0_60": round(alt["fit"]["mean_of_fitted_pmf_0_to_dmax"], 4),
                "sample": {k: alt[k] for k in ("records", "negative_delay_dropped", "over_60_days_dropped", "kept")},
                "fit_floor_discretisation": {k: round(alt["fit_floor"][k], 4) for k in ("mean", "shape")}},
            "column_counts": delay["column_counts"],
            "source": {"dataset": "CDC COVID-19 Case Surveillance Public Use Data, data.cdc.gov vbim-akqf "
                                  "(Public Domain U.S. Government)",
                       "query_per_day": {k: cdc_delay_url(FIT_START, k) for k in CDC_DELAY_QUERIES},
                       "days": f"{FIT_START} to {FIT_END}, one query set per cdc_case_earliest_dt",
                       "raw": "data/pandemic/raw/cdc_case_delay/<day>_{counts,all,clin}.json"},
            "histogram_0_60_all": reg["histogram_0_60"], "histogram_0_60_clinical": alt["histogram_0_60"],
        },
        "weekday_factors": {
            **{w: weekday[w] for w in WEEKDAYS},
            "definition": "Texas (254 county rows of JHU CSSE), daily new cases = differences of cumulative "
                          "confirmed cases with negative differences set to 0, summed over counties; for each day "
                          "2021-02-01 to 2021-05-31 the state total divided by its centred 7-day mean (days t-3..t+3, "
                          "using data outside the window at the edges); factor = median over weeks of the ratios of "
                          "each weekday, normalised to average 1",
            **{k: weekday[k] for k in ("order", "raw_median_ratio", "n_days_per_weekday", "counties",
                                       "state_new_cases_in_window")},
            "source": "data/pandemic/jhu_confirmed_us_2020-12_2021-08.csv.gz (JHU CSSE "
                      "time_series_covid19_confirmed_US.csv, CC BY 4.0)"},
        "backlog": {
            **{k: backlog[k] for k in ("weekly_probability", "events", "start_weekday_counts",
                                       "weekly_probability_runs_starting_mon_to_fri",
                                       "events_starting_2021-02-10_to_2021-02-21_winter_storm",
                                       "eligible_county_days", "county_weeks",
                                       "eligible_counties", "counties", "hold_lengths", "runs_3_7_failing_release",
                                       "zero_runs_by_length_at_eligible_starts", "counties_with_events")},
            "rule": "Texas county rows of JHU CSSE, daily new cases x (negative differences set to 0). A run is a "
                    "maximal stretch of L consecutive days with x = 0, starting on day s (x[s-1] > 0) and ending at "
                    "the release day r = s + L (x[r] > 0). Its trailing mean m = mean(x[s-28..s-1]). An event is a "
                    "run with s in 2021-02-01..2021-05-31, 3 <= L <= 7, m >= 2 and x[r] >= m * L. Eligible "
                    "county-days: days t in the window with mean(x[t-28..t-1]) >= 2; county-weeks = eligible "
                    "county-days / 7; weekly probability = events / county-weeks",
            "event_list": backlog["event_list"],
            "source": "data/pandemic/jhu_confirmed_us_2020-12_2021-08.csv.gz (JHU CSSE, CC BY 4.0)"},
        "wastewater_log_sd": {
            **ww,
            "source": {"dataset": "CDC NWSS Public SARS-CoV-2 Concentration in Wastewater Data (archived), "
                                  "data.cdc.gov g653-rqe2",
                       "query": soql_url(SOQL["nwss_conc_2021"][0], SOQL["nwss_conc_2021"][1]),
                       "query_texas_2024": soql_url(SOQL["nwss_conc_tx_2024"][0], SOQL["nwss_conc_tx_2024"][1]),
                       "window": f"{FIT_START} to {FIT_END}"}},
    }
    PARAMS_JSON.write_text(json.dumps(params, indent=1) + "\n")
    summary["fits"] = {"delay": {k: delay[k] for k in ("all", "clin", "no_clinical_date", "column_counts")},
                       "weekday": weekday, "backlog": {k: v for k, v in backlog.items() if k != "event_list"},
                       "wastewater": ww}
    raw = {}
    for p in sorted(RAW.rglob("*")):
        if p.is_file() and p.parent.name != "cdc_case_delay":
            raw[str(p.relative_to(RAW))] = {"bytes": p.stat().st_size, "sha256": _sha256(p),
                                            "mtime_utc": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc)
                                            .strftime("%Y-%m-%dT%H:%M:%SZ")}
    cd = sorted((RAW / "cdc_case_delay").glob("*.json"))
    raw["cdc_case_delay/*.json"] = {"files": len(cd), "bytes": sum(p.stat().st_size for p in cd)}
    summary["raw_files"] = raw
    summary["processed_files"] = {p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)}
                                  for p in PROCESSED + (PARAMS_JSON,)}
    SUMMARY_JSON.write_text(json.dumps(summary, indent=1, default=str) + "\n")
    return summary


def main(argv) -> None:
    cmd = argv[1] if len(argv) > 1 else "summary"
    if cmd == "download":
        download(force="--force" in argv)
    elif cmd == "build":
        build_all()
        print(json.dumps({k: region_summary(load_region("48113", n)) for k in ("16", "64") for n in [int(k)]},
                         indent=1))
    elif cmd == "summary":
        for n in (16, 64):
            print(json.dumps(region_summary(load_region("48113", n)), indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
