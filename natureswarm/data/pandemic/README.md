# PandemicEnv data (outbreak-testing task)

Processed public data for the PandemicEnv pilot (registration: `paper_nc/notes/prereg_pandemic_pilot.md`). Everything
here is built by `pandemicenv/data.py` from raw downloads kept in `data/pandemic/raw/` (git-ignored). Every URL and
SoQL query is a constant in that module (`FILES`, `SOQL`, `CDC_DELAY_*`), and `build_summary.json` records the size,
SHA-256 and download time of every raw file and the statistics of every build step.

```
python3 -I pandemicenv/data.py download   # fetch the raw files (skips files already present)
python3 -I pandemicenv/data.py build      # write the files below and print the Dallas regions
python3 -m pytest -q tests/test_pandemic_data.py
```

Raw files are untrusted data. They are parsed as CSV, XLSX, JSON, DBF or SHP bytes and never executed. Requests used a
generic User-Agent, TLS verification on, and the session proxy. All downloads: 19 November 2026 (UTC). The loader
(`load_region`, `reporting_params`) reads only the processed files. It caches region arrays in `data/pandemic/cache/`,
which is git-ignored by its own `.gitignore` and is rebuilt whenever a processed file changes.

## Processed files

| file | bytes | content |
|---|---:|---|
| `counties.csv` | 250,345 | 3,108 contiguous-US counties (48 states and DC; no AK, HI, PR): `fips, name, state, state_fips, lat, lon, aland_km2, pop, pop_base2020, pop_2021, pop_v2020` |
| `commuting_2016_2020.csv.gz` | 484,169 | 119,161 US county-to-county flows `residence_fips, work_fips, workers` (153,579,419 workers) |
| `jhu_confirmed_us_2020-12_2021-08.csv.gz` | 1,418,463 | JHU CSSE cumulative confirmed cases, **wide**: `uid, fips, admin2, province_state`, then one column per date 2020-12-01 .. 2021-08-31 (274) |
| `jhu_negative_diffs_2020-12_2021-08.csv.gz` | 117,373 | every contiguous county-day in that window whose cumulative count fell (documented corrections): `fips, date, cum_prev, cum, diff` |
| `nwss_counties_2021.csv` | 8,029 | 60 counties with an NWSS site reporting 2021-04-01 .. 2021-07-31 |
| `nwss_counties_alltime.csv` | 43,514 | 757 counties with an NWSS site at any time in the archive (flagged alternative, see Wastewater) |
| `airport_counties_cy2021.csv` | 5,619 | 30 FAA CY2021 large hubs, 36 airport-county rows |
| `reporting_params.json` | 27,108 | reporting delay, weekday factors, backlogs, wastewater noise, each with query, sample sizes and caveats |
| `build_summary.json` | ~24,000 | raw and processed file sizes and SHA-256, per-step statistics |

## Sources

| source | URL (raw file) | licence / terms | raw bytes |
|---|---|---|---:|
| Census Gazetteer 2020, counties | `https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2020_Gazetteer/2020_Gaz_counties_national.zip` | US Census Bureau, public (US government work; cite the Census Bureau) | 141,524 |
| Census PEP vintage 2021 county totals | `https://www2.census.gov/programs-surveys/popest/datasets/2020-2021/counties/totals/co-est2021-alldata.csv` | as above | 645,814 |
| Census PEP vintage 2020 county totals (comparison column only) | `https://www2.census.gov/programs-surveys/popest/datasets/2010-2020/counties/totals/co-est2020-alldata.csv` | as above | 4,012,355 |
| ACS 2016-2020 5-year county-to-county commuting flows, table 1 | `https://www2.census.gov/programs-surveys/demo/tables/metro-micro/2020/commuting-flows-2020/table1.xlsx` | as above (ACS: no permission needed) | 6,082,366 |
| JHU CSSE COVID-19, `time_series_covid19_confirmed_US.csv` | `https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_confirmed_US.csv` | CC BY 4.0: "COVID-19 Data Repository by the Center for Systems Science and Engineering (CSSE) at Johns Hopkins University"; repository archived 10 March 2023 | 17,801,222 |
| CDC COVID-19 Case Surveillance Public Use Data (vbim-akqf) | 360 SoQL aggregates, see Delay | Public Domain U.S. Government (`licenseId USGOV_WORKS`); CDC suggested citation: "COVID-19 Case Surveillance Public Data Access, Summary, and Limitations (version date: June 21, 2024)" | 2,106,938 (360 JSON) |
| CDC case surveillance with geography (n8mc-b4w4), metadata only | `https://data.cdc.gov/api/views/n8mc-b4w4.json` | Public Domain U.S. Government | 40,827 |
| CDC NWSS SARS-CoV-2 wastewater metric data, archived (2ew6-ywp6) | SoQL, see Wastewater | licence field blank; "Public Access Level: public"; archived 12 September 2025 | 2,530,333 + 117,650 |
| CDC NWSS SARS-CoV-2 concentration data, archived (g653-rqe2) | SoQL, see Wastewater | as above | 221,861 + 124,328 |
| FAA CY2021 commercial service enplanements (hub classes) | `https://www.faa.gov/sites/faa.gov/files/2022-09/cy21-commercial-service-enplanements.xlsx` | US federal data | **not downloadable** (see Airports) |
| Wikipedia, "List of the busiest airports in the United States", revision 1153261960 (5 May 2023), transcribing the FAA CY2021 file | `https://en.wikipedia.org/w/index.php?title=List_of_the_busiest_airports_in_the_United_States&oldid=1153261960&action=raw` | text CC BY-SA 4.0; only the factual list (codes, ranks, CY2021 enplanements) is used | 114,898 |
| BTS "PTFF Enplanements at Top 50 US Airports" (data.bts.gov 2ydv-qfge), 2021 | `https://data.bts.gov/resource/2ydv-qfge.csv?$where=year=2021&$order=rank&$limit=100` | US DOT/BTS public data (licence field blank) | 2,871 |
| BTS "Intercity Air, Bus, and Rail Transportation Facilities" (xnub-2sc4), large hubs (checked, not used) | `https://data.bts.gov/resource/xnub-2sc4.csv` (query in `SOQL`) | "See Terms of Use" | 429,561 |
| Census TIGER/Line 2020 counties | `https://www2.census.gov/geo/tiger/TIGER2020/COUNTY/tl_2020_us_county.zip` | US Census Bureau, public | 80,644,766 |
| Census TIGER/Line 2020 area landmarks, 20 states with large hubs | `https://www2.census.gov/geo/tiger/TIGER2020/AREALM/tl_2020_{SS}_arealm.zip` | as above | 27,507,115 in total |

Dataset metadata (`https://data.cdc.gov/api/views/<id>.json`, `https://data.bts.gov/api/views/<id>.json`) was saved
for every Socrata dataset used and gives the column definitions quoted below.

## Counties and population

Internal points (`INTPTLAT`, `INTPTLONG`) and land area from the Gazetteer 2020 counties file; 3,221 rows, of which
3,108 are in the contiguous US. **Population `pop` = Census PEP vintage 2021, `POPESTIMATE2020` (1 July 2020, on the
2020 Census base)**; total 329,316,728. Also kept: `pop_base2020` (V2021 `ESTIMATESBASE2020`), `pop_2021` (V2021
`POPESTIMATE2021`) and `pop_v2020` (vintage 2020 `POPESTIMATE2020`, on the 2010 base). Every contiguous county has all
four. Connecticut appears as its eight old counties (as in the Gazetteer, PEP V2021 and JHU).

## Commuting

ACS 2016-2020 table 1 (122,335 flow rows, universe workers 16 and over). Kept: residence and workplace both in the 50
states or DC. Dropped: workplaces abroad (1,295 rows, 84,375 workers: Canada `301`, Mexico `303`, "Other workplace
outside of the U.S."), workplaces in Puerto Rico (84 rows, 1,860 workers) and residences in Puerto Rico (1,795 rows,
1,000,096 workers). Margins of error are not kept.

**Connecticut mismatch.** The current `table1.xlsx` (a re-release, disclosure review CBDRB-FY23-0183) uses
Connecticut's nine planning regions (09110 .. 09190) instead of the eight counties used everywhere else, so the old CT
counties have no residence rows. The loader flags such counties (`commuting_missing`; their `C[j, j] = pop_j`). No
Dallas-centred region up to 1,024 counties reaches Connecticut.

Loader convention (`Region.C` is the population matrix N of Pei et al. 2020 that `pandemicenv/model.py` expects):

- for counties i != j of the region, `C[i, j]` = ACS workers living in j and working in i;
- a region resident who works outside the region counts as living and working at home; a commuter who lives outside
  the region is not counted (the home county is outside);
- `C[j, j] = pop_j - sum_{i != j} C[i, j]`, so the column sums of `C` are the populations;
- `Region.W` is the same for workers only (`W[j, j]` = workers living in j who work in j or outside the region), so the
  column sums of `W` are the ACS resident workers (`Region.workers`, all US workplaces);
- `partners[i]`: the six counties with the largest `W[i, j] + W[j, i]` (same as with `C`), ties by great-circle
  distance and then FIPS; padded with -1 when n < 7.

## Cases (JHU CSSE)

All 3,258 rows with `iso2 = US` are kept: county rows, the "Out of XX" (FIPS 800SS) and "Unassigned" (900SS) rows,
and ten rows without FIPS (six Utah health districts, Kansas City MO, Dukes and Nantucket MA, two Michigan prison
systems). Every contiguous county has a row. 24 contiguous counties are zero throughout the window because JHU
reports their cases elsewhere: Dukes and Nantucket (MA) and 22 Utah counties in health districts. The loader sets
`cases_missing` for counties with no row or a zero series (zeros are filled).

Downward corrections inside the window (from 2020-12-01 against 2020-11-30): 14,626 county-days in 2,336 counties,
-101,322 cases in total, all listed in `jhu_negative_diffs_2020-12_2021-08.csv.gz`. In the 64-county Dallas region
there are 399 such county-days in 50 counties. Cumulative series are otherwise non-decreasing.

## Wastewater (CDC NWSS, archived)

Column definitions (2ew6-ywp6 metadata): `county_fips` = "5-digit numeric FIPS codes of all counties ... served by this
sampling site", comma-separated when a site serves several counties; `date_start`/`date_end` = the inclusive interval
over which the metric is calculated.

Query (2,530,333 bytes, 14,331 rows, 91 sites):
`https://data.cdc.gov/resource/2ew6-ywp6.csv?$where=date_end >= '2021-03-15' and date_start <= '2021-08-15'&$order=key_plot_id,date_end&$limit=50000`.
Rule: a site reports in the window if it has a metric row with `date_end` in 2021-04-01 .. 2021-07-31 (10,426 rows);
its counties are the split `county_fips` (1,807 of those rows list several). Result: **89 sites, 60 counties, all served
by sites of Arizona, Missouri (including Wyandotte County, KS, served by a Missouri plant), Montana, Oregon and West
Virginia**. An overlap rule (`date_end >= 2021-04-01 and date_start <= 2021-07-31`) gives 62 counties.

**No Texas or Oklahoma county has a public NWSS site in 2021**, so `Region.nwss` is all False for the Dallas regions
of 16 and 64 counties. Texas sites enter the archive on 13 February 2022 (WastewaterSCAN plants in Dallas County).
As a flagged alternative, `nwss_counties_alltime.csv` lists the 757 counties served by any of the 1,187 sites in the
whole archive (2020-06-21 to 2025-09-07; 29 Texas counties; query
`$select=key_plot_id,wwtp_jurisdiction,county_fips,min(date_start) as first_start,max(date_end) as last_end,count(*) as n_rows&$group=key_plot_id,wwtp_jurisdiction,county_fips`),
exposed as `Region.nwss_ever` (5 counties at n = 16, 11 at n = 64). Which set the pilot uses is the lead author's
decision; the registration names the archived site list without a date window.

### Measurement noise (`wastewater_log_sd`)

Concentrations: g653-rqe2 (`key_plot_id, date, pcr_conc_lin, normalization`; date = sample collection date).
Query: `https://data.cdc.gov/resource/g653-rqe2.csv?$select=key_plot_id,date,pcr_conc_lin,normalization&$where=date between '2021-01-01' and '2021-06-30'&$order=key_plot_id,date&$limit=50000`.
The archive has no Texas sample before 27 February 2022, so the fit uses **all sites**, 2021-02-01 .. 2021-05-31:
84 sites, 1,538 samples, all flow-population normalised, in AZ, MO, MT, OR and WV.

Method: per site, y = ln(`pcr_conc_lin`) (one value per site and day), residuals of interior samples from the centred
3-sample moving median, standard deviation (ddof = 1) for sites with at least 5 residuals; value = median over sites.

- **value 0.6866 (natural log), 79 sites, 1,516 samples** (interquartile range of site values 0.488 to 0.882;
  0.298 in log10 units).
- A 3-sample median residual understates i.i.d. noise: for i.i.d. normal noise its s.d. is 0.888 sigma
  (simulation, seed 0), so the i.i.d.-normal equivalent is 0.773. Short-term signal changes inflate it, so the two
  biases go in opposite directions; the registered-style value above is the one written to `value`.
- 7-day centred median (samples within 3 days, at least 3): only 2 sites qualify (0.430), because most sites sampled
  once or twice a week.
- Texas sensitivity, 2024-02-01 .. 2024-05-31 (query `key_plot_id like '%_tx_%' AND date between '2024-01-15' and
  '2024-06-15'`): 0.758 from 25 sites and 968 samples (3-sample); 0.694 from 13 sites (7-day).

## Airports (FAA CY2021 large hubs)

`www.faa.gov` answered HTTP 403 ("Access Denied", Akamai) to every request from this environment, including the CY2021
file. The Internet Archive availability API confirms the file at the URL above (snapshot 26 October 2025), but
`web.archive.org` itself was not reachable (connection reset). The hub list therefore comes from the FAA file as
transcribed in Wikipedia revision 1153261960 (5 May 2023; its Large hubs table is ranked by CY2021 and cites "CY 2021
Commercial Service Airports, Rank Order", FAA, 16 September 2022), **cross-checked against BTS**: the BTS 2021
top 30 (T-100 based) is the same set of 30 airports, with two adjacent rank swaps (MIA/SEA, SAN/LGA) and enplanements
within 1.1%. The first medium hub is Dallas Love Field (DAL, 6,487,563 CY2021 enplanements against AUS 6,666,215 at
rank 30), so DAL is not a large hub in CY2021. The BTS facilities file (xnub-2sc4) also has a hub field. Its "2021"
large-hub list equals its 2018 list (HNL and PDX large; BNA and AUS not), so it reflects an older classification and
is not used.

CY2021 large hubs (30): ATL DFW DEN ORD LAX CLT MCO LAS PHX MIA SEA IAH JFK EWR FLL MSP SFO DTW BOS SLC PHL BWI TPA SAN
LGA MDW BNA IAD DCA AUS.

County mapping. Each airport's grounds are the TIGER/Line 2020 area-landmark polygons with its name (MTFCC K2457, the
airport class in the 2020 files) that contain or adjoin the BTS reference point. The polygons are sampled on a grid of
about 45 m and intersected with TIGER/Line 2020 county polygons. A county is listed when it holds at least 1% of the
airport's area (or the reference point); `area_share` gives the share. Airports in two counties: **DFW: Tarrant
48439 (62.9%) and Dallas 48113 (37.1%)**; ATL Clayton/Fulton; ORD Cook/DuPage; EWR Essex/Union; PHL Delaware/
Philadelphia; IAD Loudoun/Fairfax. `enplanements_cy2021` is the FAA figure (via the transcription) and
`enplanements_2021_bts` the BTS figure.

## Reporting parameters (`reporting_params.json`)

Fitted 19 November 2026, before any model episode. The keys are the ones `pandemicenv.task.Reporting.from_params`
reads: `delay.mean`, `delay.shape`, `weekday_factors.Mon..Sun`, `backlog.weekly_probability`,
`backlog.hold_lengths`, `wastewater_log_sd.value`.

### Delay (gamma, earliest date to report date)

- **Texas is not possible.** vbim-akqf (day-level dates) has no geography. The geography version n8mc-b4w4 has only
  `case_month` and two week-level intervals (`case_positive_specimen`, `case_onset_interval`: weeks from the earliest
  date to specimen and onset). It has no report date. The fit is **national**.
- Columns (records with `cdc_case_earliest_dt` from 2021-02-01 to 2021-05-31: 6,714,324): `cdc_report_dt` non-null
  6,522,205 (97.1%; deprecated by CDC: "the date at which a case record was first submitted to the database");
  `onset_dt` 3,445,774 (51.3%); `pos_spec_dt` 3,043,893 (45.3%). `cdc_case_earliest_dt` is "the earlier of the Clinical
  Date ... or the Date Received by CDC".
- Queries, one set per earliest date (120 days), for example for 2021-02-01:
  `https://data.cdc.gov/resource/vbim-akqf.json?$select=date_diff_d(cdc_report_dt, cdc_case_earliest_dt) as d, count(*) as n&$where=cdc_case_earliest_dt = '2021-02-01T00:00:00'&$group=d&$order=d&$limit=50000`,
  the same with `AND (onset_dt IS NOT NULL OR pos_spec_dt IS NOT NULL)`, and a count query
  (`count(*), count(cdc_report_dt), count(onset_dt), count(pos_spec_dt)`). Exact URLs are in `reporting_params.json`.
- Sample (registered rule): 6,714,324 records, of which 192,119 have no report date, **2,114 have negative delays
  and 1,913,035 have delays over 60 days (693,253 over a year) and are dropped**. That leaves n = 4,607,056.
- Fit: maximum likelihood, right-truncated at 60 days, with the daily rounding the engine uses
  (P(d) = F(d+1/2) - F(d-1/2), F(1/2) for d = 0). **mean 7.044 days, shape 0.365** (scale 19.28; the mean of the
  fitted daily law on 0..60 is 6.50; sample mean 6.49, s.d. 10.05, 30.9% at 0 days). Floor discretisation
  (P(d) = F(d+1) - F(d)): mean 7.22, shape 0.467. The engine truncates at 45 days (`gamma_pmf(..., 45)`), not 60.
- **The report date is barely usable, and this is flagged for the lead author.** `cdc_report_dt` is the date the
  record reached CDC, not the date the county published the case. 28.5% of records arrived more than 60 days late
  (bulk submissions), so the registered rule keeps a selected subset. Records with neither onset nor specimen date
  (1,323,545 kept) have earliest date = report date by construction, and 80.7% of them show delay 0, which drives the
  shape below 1.
- **Proposed alternative (not applied):** the same fit restricted to records with an onset or positive-specimen date,
  so that the earliest date is a clinical date. 4,674,565 records; 1,905 negative and 1,389,149 over 60 days dropped;
  n = 3,283,511. **Mean 8.712 days, shape 0.681** (floor: 9.09, 0.833); 10.9% at 0 days.

### Weekday factors

Texas, 254 county rows of JHU. Daily new cases = differences of cumulative counts, with negative differences set to
0, summed over counties (592,181 cases in the window). For each day from 2021-02-01 to 2021-05-31, the ratio of the
state total to its centred 7-day mean (days t-3..t+3, using data outside the window at the edges). The factor is the
median of these ratios over weeks for each weekday (Monday 18 days, other weekdays 17), normalised to average 1.

| Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---|---|---|---|---|---|---|
| 0.5520 | 1.5795 | 1.1758 | 1.0488 | 1.0540 | 1.0417 | 0.5482 |

(raw medians 0.5543, 1.5860, 1.1807, 1.0531, 1.0584, 1.0460, 0.5505.)

### Backlogs (hold and release)

Rule, Texas counties, daily new cases x with negative differences set to 0:

- A run is a maximal stretch of L days with x = 0, starting on day s (x[s-1] > 0) and ending at the release day
  r = s + L (x[r] > 0). Its trailing mean is m = mean(x[s-28..s-1]).
- An **event** is a run with s in 2021-02-01..2021-05-31, 3 <= L <= 7, m >= 2 and x[r] >= m L.
- Eligible county-days are days t in the window with mean(x[t-28..t-1]) >= 2. County-weeks = eligible county-days / 7.

Result: **114 events in 2,478.0 county-weeks (17,346 eligible county-days, 226 of 254 counties eligible): weekly
probability 0.0460 per county.** Hold lengths: 3 days 69, 4 days 18, 5 days 13, 6 days 13, 7 days 1. Events occurred
in 60 counties. 633 runs of 3 to 7 days failed the release condition (3: 329, 4: 141, 5: 77, 6: 62, 7: 24).

Caveats: 92 of the 114 events start on a Saturday (58) or Sunday (34). They are mostly weekend and Monday
non-reporting by small counties, which the state-level weekday factors also capture in aggregate. Counting only runs
that start Monday to Friday gives 0.0089 per county-week. 19 events start between 10 and 21 February 2021 (the Texas
winter storm). The full event list is in `reporting_params.json` (`backlog.event_list`).

## Region summaries (`load_region("48113", n)`)

| | n = 16 | n = 64 |
|---|---|---|
| first 10 | Dallas, Rockwall, Ellis, Tarrant, Kaufman, Collin, Denton, Johnson, Hunt, Navarro (all TX) | same |
| states | TX 16 | TX 55, OK 9 |
| farthest internal point | 96.1 km | 202.9 km |
| population | 7,958,977 | 10,099,990 |
| ACS resident workers | 3,833,071 | 4,731,768 |
| workers commuting to another county of the region | 27.4% | 26.4% |
| workers commuting out of the region (counted at home) | 1.9% | 2.1% |
| NWSS 2021 / ever | 0 / 5 | 0 / 11 |
| large-hub airport counties | Dallas, Tarrant | Dallas, Tarrant |
| counties without JHU or ACS data | 0 | 0 |
