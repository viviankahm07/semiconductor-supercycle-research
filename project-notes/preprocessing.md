# Preprocessing Pipeline (Version 1)

*Public version: dataset-derived counts and match rates are described qualitatively. Rules, thresholds and
parameters are unchanged; exact counts are written to `data/processed/diagnostics/` on every run.*

**Scope:** cleaning, standardization, alignment, integration, organization and validation only.
No growth rates, z-scores, ratios, revisions, surprises, signals or models are computed here.

```bash
python3 src/preprocessing/run_preprocessing.py              # full run (≈10 s)
python3 src/preprocessing/run_preprocessing.py --dry-run    # every step and check, writes nothing
python3 src/preprocessing/run_preprocessing.py --datasets market,fx,panels
python3 src/preprocessing/run_preprocessing.py --list-datasets
python3 -m pytest tests/preprocessing -q                    # unit + integration tests
```

Requirements: Python 3.12, pandas, numpy, pytest (tests). No LSEG/Refinitiv
access is needed or attempted.

## 1. Code layout (`src/preprocessing/`)

| Module | Role |
|---|---|
| `config.py` | Universe, research periods, availability conventions, staleness limits, primary keys, paths |
| `common.py` | Run context (issues, row-count ledger), hashing, atomic writes, `safe_merge`, `asof_join`, next-session availability, period assignment |
| `market.py` | Daily market data and monthly historical P/E |
| `fx.py` | FX cleaning, spot and period-average conversion helpers |
| `estimates.py` | I/B/E/S consensus expectations and actuals; fiscal-year-end months |
| `fundamentals.py` | Quarterly fundamentals, fiscal calendar, CAPEX periodicity, metric-group availability |
| `industry.py` | Industry data (empty in v1; schema only) |
| `metadata.py` | `companies.csv` from verifiable sources |
| `panels.py` | Daily, quarterly and monthly integrated panels |
| `validation.py` | Point-in-time and date-alignment checks |
| `organize.py` | Research-period subsets, company and subsector files |
| `diagnostics.py` | Missing values, coverage, duplicates, schema |
| `run_preprocessing.py` | Single entry point (dependency order, CLI, raw-hash guard) |
| `organize_fundamentals.py` | Pre-existing script; untouched; still owns `data/processed/fundamentals/` |

Execution order: market → historical P/E → FX → I/B/E/S actuals → expectations → fundamentals →
industry → companies → panels → validation → period splits → company/subsector files →
diagnostics. All datasets are computed in memory each run (fast), so `--datasets` only limits which
outputs are written. **Outputs are written only after every critical check passes.**

## 2. Inputs

| Dataset | Location | Native frequency | Notes |
|---|---|---|---|
| Fundamentals | `data/raw/fundamentals_master.csv` | Fiscal quarter (52/53-week calendars) | Requested `Curn=USD, Scale=0, ReportingState=Orig` |
| Market data | `data/raw/market_data_master.csv` | Daily, each exchange's calendar | Local price, % total return, USD market cap; also contains the merged P/E column |
| Historical P/E | `data/raw/historical_pe_master.csv` | Monthly (vendor month-end date) | `TR.PE` |
| FX | `data/raw/fx_rates_master.csv` | Daily | USD/KRW, USD/TWD, USD/JPY, USD/CNY, EUR (EUR= inverted to EUR per USD) |
| Expectations | `data/raw/expectations_master.csv` | Monthly snapshots | FQ1/FQ2/FY1 × 7 metrics |
| I/B/E/S actuals | `data/raw/ibes_actuals_master.csv` | Fiscal quarter | Revenue and EPS with report timestamps |
| Industry | `data/raw/industry_data_master.csv` | – | **Empty (0 bytes)** |

Raw files are never modified. All files under `data/raw/` are SHA-256 hashed before and after every run
(any change fails the run) and compared with the previous run's manifest
(`diagnostics/raw_file_hashes.csv`).

## 3. Outputs (`data/processed/`)

| Path | Grain / primary key |
|---|---|
| `metadata/companies.csv` | `ric` |
| `metadata/dataset_schema.csv` | every output column: dtype, non-null count, PK flag, description |
| `cleaned/fundamentals.csv` | `ric, fiscal_period_end` |
| `cleaned/market_data.csv` | `ric, date` |
| `cleaned/historical_pe.csv` | `ric, date` |
| `cleaned/fx_data.csv` | `currency, date` |
| `cleaned/expectations.csv` | `ric, metric, horizon, as_of_date, target_period_end` (long) |
| `cleaned/ibes_actuals.csv` | `ric, metric, target_period_end` |
| `cleaned/industry_data.csv` | `series_id, observation_period_end` (header only in v1) |
| `panels/daily_market_panel.csv` | `ric, date` |
| `panels/quarterly_fundamentals_panel.csv` | `ric, fiscal_period_end` |
| `panels/monthly_company_panel.csv` | `ric, month_end` |
| `periods/{initialization,analysis,testing}/*.csv` | panel subsets by observation/availability date |
| `companies/<subsector>/<RIC>_monthly.csv`, `subsectors/<subsector>_monthly.csv` | monthly panel partitions |
| `diagnostics/` | `preprocessing_summary.csv` (row counts per step), `validation_issues.csv` (critical/warning/info), `missing_values.csv`, `coverage_summary.csv`, `duplicate_report.csv`, `date_alignment_issues.csv`, `point_in_time_checks.csv`, `period_split_summary.csv`, `capex_periodicity.csv`, `raw_file_hashes.csv`, `output_manifest.csv` |

`data/processed/fundamentals/` (from `organize_fundamentals.py`, split by fiscal year) is protected:
the pipeline refuses to write there.

## 4. Research periods

Initialization 2014-01-01–2014-12-31 · Analysis 2015-01-01–2021-12-31 · Testing 2022-01-01–2026-12-31.

* Complete continuous datasets are written first; period subsets afterwards.
* Integrated panels are split by **observation / information-availability date**: daily and monthly
  panels by `date` / `month_end`; the quarterly panel by `period_by_availability` (income-statement
  availability). A December 2021 quarter reported in February 2022 is in *testing*. Some fiscal
  periods change research period this way.
* Source-level financial datasets carry both `period_by_fiscal_end` and `period_by_availability`.
  Expectations carry `period` (by `as_of_date`) and `target_period` (by `target_period_end`).
* Splits are verified to neither lose nor duplicate rows. Rows with no availability date stay in the full
  panel only (`unassigned`).

## 5. Point-in-time rules

| Information | Availability date used |
|---|---|
| Market price, return, market cap, P/E | Observation date (end-of-day value) |
| FX | Quote date; latest valid midpoint on or before the target date |
| Income-statement items (revenue, COGS, gross profit, margin) | First trading session of that company **strictly after** `income_statement_announcement_date` (dates have no time of day) |
| Balance-sheet and cash-flow items (inventory, PP&E, CAPEX) | Later of the income-statement availability date and the first session on/after fiscal period end + 45 days (fiscal Q4: + 90 days). Conservative statutory-deadline convention, because the income-statement date is not a verified release date for these items (F09) |
| I/B/E/S actuals | Next trading session strictly after the report date (timestamp timezone unverified, E10) |
| Consensus estimates | `as_of_date` (monthly calculation date) |

* Announcement dates before listing use the company's first trading session.
* After the end of the observed trading calendar, the next weekday is used (labelled in `*_availability_basis`).
* Periods with no announcement date (ACMR 2015-09-30, 2016-06-30; MRVL 2017-01-28) are kept in the
  cleaned data, flagged `pit_eligible = False`, and excluded from the monthly panel.
* Fiscal period ends are never substituted for availability dates. `*_calc_date` is not used, because it
  equals the period end itself for some rows (ASE, GFS, ACMR, JCET).
* Historical date alignment is not a guarantee of vintage integrity: `ReportingState=Orig` was requested,
  but original-vs-restated values have not been verified (F12). Restatements after the original
  announcement cannot be detected from a single extraction.

## 6. Integrated panels

**A. Daily market panel.** All cleaned market rows, including JCET and Samsung market-cap-only
dates (`is_trading_observation = False`), plus metadata, FX and period. USD columns:

* `close_price_usd = close_price_local / fx_local_per_usd`
* `total_return_usd_decimal = (1 + R_local)(1 + R_fx) − 1`, where `R_fx = usd_per_local(end) / usd_per_local(start) − 1`.
  The return interval runs from `prev_price_date` to `date`, so a return after a suspension spans the whole gap.

FX is the latest midpoint on or before the equity date (≤ 5 days). Alignment of close times is pending (X04).

**B. Quarterly fundamentals panel.** One row per company-fiscal period (= cleaned fundamentals),
plus reporting-currency FX:

* period-average rate (flows)
* period-end spot rate (stocks)

I/B/E/S actuals are matched on `nominal_period_end` (nearest calendar month end of the 52/53-week
fiscal date) equal to the I/B/E/S `target_period_end`, with `validate="one_to_one"`.

* **Revenue:** kept only where I/B/E/S revenue ÷ period-average FX is within 5% of fundamentals USD revenue (`ibes_revenue_match_status`).
* **EPS:** kept with an explicit "definition unverified" label.


**C. Monthly company panel.** Month-ends from 2014-01-31 through the last complete month before
extraction (2026-11-30). Months before a company's first verified trading date are removed: GFS before 2021-10, ASE before 2018-04, ACMR before 2017-11. Backward as-of joins with
maximum ages:

| Block | Max age (days) | Lineage columns kept |
|---|---|---|
| Market (latest priced day) | 10 | `market_date`, `market_obs_age_days` |
| FX | 10 | `fx_date` |
| P/E | 45 | `pe_date`, `pe_available_date`, `pe_age_days` |
| Income-statement block | 200 | `is_fiscal_period_end`, `is_announcement_date`, `is_available_date`, `is_info_age_days`, `is_period_age_days`, `is_stale_flag` (>135 d) |
| BS/CF block | 200 | `bscf_*` equivalents, CAPEX YTD and derived period values |
| Expectations snapshot | 45 | `expectations_as_of_date`, `expectations_age_days`, a target column per consensus metric × horizon |

* **Values older than the maximum age are not carried forward.** The cells are left blank.
* Carrying forward the latest *published* quarter is different from imputing a missing quarter. A row that
  was published with missing values joins as missing; the join never falls back to an older non-missing quarter.
* `latest_known_state` ensures that an older period published late (ASE 2017 quarters published in 2019)
  never replaces a newer period that was already public. When several periods are released on one day,
  the newest is used.
* Eligibility flags:
  * `is_listed`
  * `eligible_for_market_analysis` (priced within 10 days)
  * `eligible_for_fundamental_analysis` (point-in-time income-statement block, not stale)
* No industry columns, because no industry data exists yet.

## 7. Currency and units

| Data | Currency / units | Conversion |
|---|---|---|
| Fundamentals | USD full units, translated by LSEG at request (method unverified, F11) | Not reconverted |
| Market cap | USD | Not converted |
| Prices | Trading currency (`trading_currency`) | USD via spot FX in panels |
| Total return | Percent (verified: matches the close-to-close change within 0.05 pp on nearly all observations); `total_return_decimal` added | — |
| Expectations / I/B/E/S | Native estimate currency (ASML = EUR, others = trading currency); revenue/CAPEX full units; EPS per share; analyst counts | Never inferred from the RIC. Missing metadata is left blank; a candidate goes in `currency_inferred` |
| FX | `local_per_usd` = local units per 1 USD; `usd_per_local = 1/local_per_usd`; midpoint = (bid + ask) / 2 | USD = local ÷ `local_per_usd` |

FX conversion rules:

* **Stock variables:** spot rate at the observation date.
* **Flow variables:** average of daily midpoints over the fiscal period.
* **Forecast snapshots:** spot rate at the observation date.
* **EUR:** collected from LSEG `EUR=`, which is quoted as USD per EUR. The collector inverts it to the
  local-per-USD convention (bid = 1/ask, ask = 1/bid), so EUR is stored like the other currencies. ASML's
  native EUR I/B/E/S revenue is converted with the period-average EUR rate: nearly all periods reconcile
  with fundamentals within 5%.
* **Plausibility check:** every currency has a configured local-per-USD range
  (`config.FX_PLAUSIBLE_LOCAL_PER_USD`; EUR 0.5–1.5). A rate outside its range, or a currency with no range, is critical.

## 8. CAPEX (important)

`TR.CapitalExpenditures` with `Frq=FQ` returns **fiscal-year-to-date cumulative** cash-flow values for
all 23 companies:

* |CAPEX| rises within the fiscal year, with isolated exceptions (ACMR).
* It falls at the fiscal-year boundary, with isolated exceptions (GFS).

Tokyo Electron reports only semiannually: fiscal Q2 = H1 YTD, fiscal Q4 = full-year YTD. The resolution of F04 and F10 is:

* `capex_usd`: the raw signed value, preserved.
* `capex_ytd_outflow_usd`: −raw, so investment is positive.
* `capex_period_usd`: the derived standalone period. It equals the YTD value in the first reported period of
  the fiscal year, and otherwise YTD minus the prior YTD of the same fiscal year. `capex_period_months`
  is 3 (quarterly filers) or 6 (Tokyo Electron).
* Never forward-filled. If the prior YTD is missing, no value is derived (`capex_derivation = prior_ytd_missing`).
* Isolated negative derived values (ACMR, pre-IPO data) are flagged.

Fiscal year-end months come from I/B/E/S FY1 target periods (consistent per company) and are
corroborated by the CAPEX resets.

## 9. Missing data

* Nothing is zero-filled, interpolated or imputed. P/E stays missing when it is not meaningful.
* Prices are never interpolated across suspensions, IPOs or holidays. Each exchange keeps its own calendar.
* `fundamentals.missing_cause` records the known cause:
  * semiannual CAPEX filer
  * META has no inventory
  * missing announcement date
  * otherwise: provider returned no value (unverified)
* Missing values by dataset, company and column: `diagnostics/missing_values.csv`.

## 10. Segment data

Segment-level financials are **not processed in Version 1**. No segment or Statement View exports are
part of the repository, and the pipeline contains no spreadsheet parsers. When segment data is collected
into `data/raw/`, it should be kept out of the integrated panels unless original-vintage availability
dates exist. Known definitional issues to handle then: MSFT Intelligent Cloud reclassification, Intel
Foundry definition changes, Samsung Semiconductor → Device Solutions, Micron overlapping business units,
AMD reorganizations, parent/child double counting, restatement look-ahead.

## 11. Outstanding items requiring manual verification

1. Tokyo Electron's March CAPEX: is it full-year YTD (assumed, consistent with every other company) or H2 only?
2. Balance-sheet/cash-flow release timing. The 45/90-day convention is conservative. For example, NVIDIA's
   fiscal-Q4 balance sheet only enters the panel at the start of May. Relax it per company only with
   evidence (press release contents).
3. Expectations FQ1 revenue dispersion currency for 2025–26 (E14) and recent I/B/E/S EPS actuals
   with no currency. Candidates are in `currency_inferred` and are not provider-verified.
4. Quarters where I/B/E/S revenue differs from fundamentals by more than 5% after FX: concentrated in MSFT (plausibly the
   Windows 10 revenue-deferral non-GAAP basis), TEL and SK Hynix, with isolated quarters elsewhere. Possibly different revenue
   definitions; see `date_alignment_issues.csv`.
5. Abrupt >5× same-target estimate changes: JCET CAPEX FY2015, TEL CAPEX FQ 2017-09.
6. FX/equity close-time alignment (X04). The I/B/E/S timestamp timezone (E10).
7. Vintage integrity of fundamentals (F12). Provider USD translation method (F11).
8. The industry dataset must be collected; it must include publication dates.
9. Segment-level data collection (not yet in the repository).

## 12. Validation summary (run of 2026-12-23)

* No critical issues.
* No duplicate primary keys in any output.
* Every as-of joined value has an availability date ≤ its panel date.
* No rows before listing. Period assignment is verified for every panel.
* Row counts are logged for every transformation in `diagnostics/preprocessing_summary.csv`.
* All tests in `tests/preprocessing/` pass. Tests that need licensed data skip when it is absent.
