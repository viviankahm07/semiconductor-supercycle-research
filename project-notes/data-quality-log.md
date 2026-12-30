# Semiconductor Supercycles — Data Quality and Decision Log

**Last updated:** December 22, 2026  
**Universe:** 23 companies across six supply-chain subsectors  
**Initialization:** 2014 | **Analysis:** 2015–2021 | **Out-of-sample testing:** 2022–2026

*Public version: individual licensed data values (prices, returns, reported financials, ratios and FX moves) and dataset-derived counts and match rates have been removed or described qualitatively. Issue descriptions, decisions and statuses are unchanged.*

This log consolidates the issues encountered during collection, the decisions made about them, and the checks still required before signal engineering and backtesting. It is based on the collection outputs and diagnostics reviewed during project planning; it is not a fresh audit of the underlying CSV files.

## 1. Collection Summary

| Dataset | Latest reported result | Status |
|---|---|---|
| Universal fundamentals | Quarterly company-period observations for all 23 companies | Collected; accounting and availability checks remain |
| Market data | Prices, daily total returns and market capitalization for 23 companies | Collected; targeted anomalies investigated |
| Historical P/E | Monthly data; coverage varies by company | Collected and merged after correcting field |
| FX rates | Daily USD/KRW, USD/TWD, USD/JPY and USD/CNY | Collected; final alignment checks remain |
| Historical expectations | All requested company–metric–horizon series (23 companies × 7 metrics × 3 horizons) | Collected; warning audit pending |
| I/B/E/S actuals | All requested company–metric series (23 companies × 2 metrics) | Collected; warning audit pending |
| Segment-specific estimates, guidance and operating metrics | Not yet collected | Separate availability audit planned |

**Status definitions:** Resolved = collection problem corrected; Verified = anomaly supported by independent evidence; Accepted = genuine or plausible limitation retained; Pending = still requires verification.

## 2. Universal Fundamentals

Source: `fundamentals_master.csv`, `fundamentals_coverage.csv`, `fundamentals_issues.csv`, and the output of `organize_fundamentals.py`.

| ID | Issue / observation | Decision | Status |
|---|---|---|---|
| F01 | Initial LSEG API calls rejected `use_field_names_in_headers`. | Use the supported `header_type=ld.HeaderType.NAME` argument where needed. | Resolved |
| F02 | ASML.AS returned only a short, discontinued quarterly history. ASML.O returned a much longer, continuous revenue series. | Use ASML.O consistently as the selected RIC. Preserve its USD trading currency separately from the financial/estimate currency. | Resolved |
| F03 | META.O has no inventory observations; GOOGL.O has a partial inventory history. | Inventory is not a core hyperscaler demand measure. Preserve missing values; do not zero-fill or exclude these companies. | Accepted |
| F04 | Tokyo Electron (8035.T) has missing CAPEX observations, predominantly in alternating quarters. Reported values are negative cash outflows. | Treat as a possible semiannual reporting pattern, not missing quarterly expenditure to be forward-filled. Confirm whether values are standalone or cumulative; compute growth over comparable periods, normalize cash outflow sign for investment signals, and only carry the latest known **derived signal** forward after publication if appropriate. | Pending periodicity confirmation |
| F05 | Other gaps: MRVL and ACMR have isolated missing revenue, COGS and gross-profit observations; ACMR also has isolated missing inventory and PP&E observations; GFS has several missing balance-sheet, profit and CAPEX fields; ASE has isolated inventory, CAPEX and PP&E gaps. | Keep nulls and require valid inputs for each individual signal. Do not discard entire companies or manufacture quarters. | Accepted; investigate if needed for a signal |
| F06 | GFS, ASE and ACMR have shorter fundamental histories. Some reported periods precede their public listing or holding-company formation. | Use an unbalanced panel; distinguish fiscal period, disclosure availability and market eligibility. Do not assume pre-listing financials were publicly known at their period end. | Accepted |
| F07 | Some historical announcement dates are unusually late, notably ASE 2017, GFS 2020–2021 and ACMR 2015–2017; MRVL 2016 also has a delayed announcement. | Retain actual reported timestamps/dates. Investigate whether these reflect IPO filings, reorganizations, retrospective disclosures or other reporting issues. Never move them back simply to make a regular timeline. | Pending verification |
| F08 | Three missing income-statement announcement dates in the organizing report: ACMR 2015-09-30 and 2016-06-30; MRVL 2017-01-28. ACMR also has a longer-than-quarterly gap between consecutive fiscal period dates. | Flag these observations; do not use unavailable fundamentals as point-in-time signals until a reliable disclosure date is obtained. Do not treat the next reported quarter as automatically consecutive. | Pending |
| F09 | Income-statement announcement date is not a universal release date for balance-sheet or cash-flow metrics. | Verify metric-specific disclosure availability; use conservative release timing when exact availability cannot be established. | Pending |
| F10 | CAPEX differs across firms in cash-flow sign convention, fiscal reporting frequency, and possibly YTD vs. standalone quarter definition. | Verify units, signs, and flow periodicity before growth or aggregation. Never forward-fill raw CAPEX. | Pending |
| F11 | Fundamentals requested in USD, while underlying businesses report in different currencies. FX changes can affect translated growth. | Verify monetary scale and currency conversion; for operational growth, prefer consistent reporting-currency or constant-currency series when available, with USD growth as a separate measure. | Pending |
| F12 | Historical original-report parameter (`ReportingState=Orig`) requested; complete reporting-vintage integrity not yet demonstrated. | Verify LSEG field definitions and release dates; do not assume original reporting state alone eliminates look-ahead bias. | Pending |

### Fundamentals organization checks

- Final organizing run: every observation assigned to exactly one of the initialization, analysis and testing periods.
- Duplicate company-period rows: 0.
- Raw master unchanged during organization (SHA-256 verification reported).
- Missing metrics in the organizing report are concentrated in inventory and CAPEX (F03, F04); other metrics have isolated gaps (F05).
- The raw fiscal-period split is a storage convention. Research splits must ultimately be governed by when information was available and when prediction outcomes end.

## 3. Market Data

Source: `market_data_master.csv`, `market_data_coverage.csv`, `market_data_issues.csv`.

| ID | Issue / observation | Decision | Status |
|---|---|---|---|
| M01 | GFS.O price history begins 2021-10-28 (IPO). | Do not backfill returns before listing; add to the tradable universe only when eligible. | Verified |
| M02 | ACMR.O price history begins 2017-11-03 (IPO). | Same treatment as GFS. | Verified |
| M03 | 3711.TW price history begins 2018-04-30 (new holding company formed from ASE and SPIL). | Keep the selected holding-company series; do not splice predecessor securities without a separate corporate-action and entity-mapping audit. | Verified |
| M04 | GFS, ASE and ACMR each have one fewer daily total-return observation than closing-price observation. | Likely the first listing day has no previous price. Preserve lack of return; confirm date if needed. | Accepted |
| M05 | AMD.O 2016-04-22 shows an extreme one-day positive return. | Verified against the prior and subsequent closes and public price history (earnings and licensing-agreement announcement). Retain the genuine extreme return in the raw dataset. | Verified |
| M06 | JCET (600584.SS) has far fewer price/return observations in 2015 and 2016 than a normal trading year. Large gaps correspond to corporate-event trading suspensions (see table below). | Retain stock and fundamental data; flag non-tradable periods. Do not interpolate returns or execute hypothetical trades during suspension. Verify treatment of the return when trading resumes. | Explained |
| M07 | Samsung and JCET have market cap observations on dates without price/return observations (few for Samsung, many for JCET); ASML has fewer market cap observations than price observations. | Merge strictly by RIC/date and check the specific missing dates. Do not treat market cap coverage as evidence of an executable price. | Pending targeted alignment checks |
| M08 | International exchanges have different holiday calendars and latest available trading dates. | Use each instrument's actual trading calendar, align to a common portfolio decision convention, and avoid treating holidays as data errors. | Accepted |
| M09 | `TR.PriceClose` is not guaranteed to incorporate cash dividends; return units and corporate-action adjustment conventions require confirmation. | Use `TR.TotalReturn1D` for performance targets, verify percent-to-decimal conversion, and spot-check split/dividend dates. Retain local prices as supplied. | Pending |
| M10 | Historical market cap requested in USD. | Verify currency and scale before value weighting. Use lagged, available market cap rather than future weights. Equal-weight baskets are the initial baseline. | Pending |

### JCET suspension-related gaps

| Trading resumed | Historical explanation |
|---|---|
| January 2015 | 2014 suspension during proposed STATS ChipPAC acquisition |
| May 2015 | Asset-restructuring suspension in April/May 2015 |
| May 2016 | Major restructuring suspension beginning 2015-11-30 |
| October 2017 | Suspension before private placement announcement; trading resumed October 9 |

Announcements substantiate the corporate events and explain the main gaps; they have not been used to certify every individual missing trade date. During suspension, a held position is not necessarily worthless or immediately sellable. Carry its economic exposure under an explicit valuation convention; do not synthesize executable trades or distribute the resumed return over missing days.

## 4. Historical P/E

Source: `historical_pe_master.csv`, `historical_pe_coverage.csv`, `historical_pe_issues.csv`, merged market-data files.

| ID | Issue / observation | Decision | Status |
|---|---|---|---|
| V01 | Initial `TR.HistPE` query returned roughly one value per yearly request for a full-history company, often none. | Replace with `TR.PE`, which returned a complete monthly series in the smoke test. Collect separately and replace the market master P/E column using RIC/date keys; back up original files. | Resolved |
| V02 | The collection window is January 2014–November 2026; MRVL, AMD, Intel, Micron, SK Hynix and Amazon have incomplete monthly P/E histories within it. | Missing P/E may reflect zero or negative trailing earnings or vendor coverage limitations. Preserve missing values; do not zero-fill or carry old P/E across a loss period. | Accepted, individual months unverified |
| V03 | Marvell reported recurrent GAAP losses in FY2022–FY2025, making loss-related P/E gaps plausible. | Keep MRVL in the research universe. Verify trailing earnings or the provider's P/E denominator if a valuation feature is used. | Accepted |
| V04 | GFS, ASE and ACMR have shorter P/E coverage than full-history companies. | Retain partial data. Listing/reporting history and possibly negative earnings explain some gaps. Do not assume all gaps have the same cause. | Accepted |
| V05 | Monthly P/E is intentionally sparse within the daily market master. Merging on exact dates can leave P/E-only rows. | Retain exact source dates; filter to real trading observations when computing stock returns. For valuation features, use a latest-known monthly observation with an explicit freshness/validity rule. | Accepted; implement during preprocessing |
| V06 | P/E denominator and reporting vintage have not been independently verified for every company. | Check whether `TR.PE` uses a consistent trailing earnings definition; do not use an imputed ratio as an observed value. | Pending |

## 5. FX Rates

Source: `fx_rates_master.csv`, `fx_rates_coverage.csv`, and `fx_rates_issues.csv`.

| Currency pair | RIC | Companies |
|---|---|---|
| USD/KRW | KRW= | SK Hynix, Samsung |
| USD/TWD | TWD= | TSMC, ASE |
| USD/JPY | JPY= | Tokyo Electron |
| USD/CNY | CNY= | JCET |

| ID | Issue / observation | Decision | Status |
|---|---|---|---|
| X01 | Local-currency returns are not directly comparable with USD returns. | Collect four daily FX pairs. ASML.O is already traded in USD; EUR is not required for those share returns. | Collected |
| X02 | FX RICs are quoted in local currency units per USD. | Store bid/ask, midpoint (`local_per_usd`) and inverse midpoint (`usd_per_local`). No need to reverse the rate again during return conversion. | Implemented in collector |
| X03 | Missing, nonpositive or crossed quotes can invalidate midpoints. | Retain quotes; leave invalid midpoint missing. Inspect issues report; final coverage statistics have not been reviewed here. | Pending |
| X04 | FX and equity closing times/calendars differ, especially around holidays and multi-day return intervals. | Align FX to both endpoints of each equity-return interval, at a consistent available fixing convention. Use only information available at the applicable decision time. | Pending |

During preprocessing, convert returns using decimal values:

```text
R_USD = (1 + R_local) * (1 + R_FX) - 1
R_FX  = usd_per_local_end / usd_per_local_start - 1
```

USD-denominated returns are the primary evaluation target; local-currency returns are a useful robustness check. FX is a preprocessing input rather than a first-pass predictive signal.

## 6. Historical Expectations and I/B/E/S Actuals

Source: `expectations_master.csv`, `expectations_coverage.csv`, `expectations_issues.csv`, `ibes_actuals_master.csv`, `ibes_actuals_coverage.csv`, `ibes_actuals_issues.csv`.

| ID | Issue / observation | Decision | Status |
|---|---|---|---|
| E01 | Gross-margin and gross-profit estimate probes (`TR.GrossMarginMean`, `TR.GrossProfitMean`) produced formula errors. | Defer these fields; locate correct identifiers through DIB later if worthwhile. Actual gross margin is already available. Error does not prove absence of data. | Deferred |
| E02 | Quarterly CAPEX consensus is especially sparse for ACMR, and also incomplete for Amkor, JCET, Tokyo Electron and ASML. FY1 coverage is materially better. | Use FY1 CAPEX revisions as primary cross-company investment-expectation signal; quarterly CAPEX as supplementary where coverage is adequate. Preserve missing observations. | Accepted |
| E03 | GFS, ASE and ACMR have shorter consensus histories. JCET and Amkor have additional quarterly revenue and EPS gaps. | Use available historical series; respect listing dates, require relevant metrics, and disclose coverage per subsector and time. | Accepted |
| E04 | FQ1/FQ2/FY1 are rolling horizons; the actual target fiscal period changes over time. | Store both `as_of_date` and `target_period_end`; compare revisions for the same target period, metric, currency and accounting basis. Never subtract successive rolling-horizon estimates blindly. | Implemented in storage; preprocessing pending |
| E05 | NVIDIA historical revenue replay for 2014-01-31 returned the same value in both the monthly and an independently queried daily snapshot. | Positive consistency check. It is not proof that all historical vintages are unrevised; validate additional dates and issuers where necessary. | Verified sample |
| E06 | I/B/E/S target period end can be standardized (e.g., NVIDIA 2014-04-30) rather than the actual fiscal period end used in standardized fundamentals. | Use I/B/E/S actuals for surprise matching with I/B/E/S estimates; construct and validate a fiscal-period crosswalk for joins with fundamentals. Do not silently fuzzy-join dates. | Pending |
| E07 | Monthly consensus snapshots may not equal the final pre-announcement consensus, and an estimate for an ended but unreported quarter can still be valid. | Use the latest eligible snapshot strictly before the relevant announcement; label as monthly-snapshot surprise. Obtain daily/pre-announcement consensus separately if a conventional last-consensus surprise is needed. | Pending |
| E08 | Estimate/actual currency may differ from listing currency; collection requested currency metadata where supported. | Never infer estimate currency from the RIC alone. Verify metadata, scale and EPS share/split basis; use comparable units for revisions and surprises. | Pending |
| E09 | I/B/E/S actuals and standardized fundamentals may use different adjusted/GAAP reporting definitions. | Match estimates to I/B/E/S comparable actuals for surprises. Verify metric definitions before comparisons; do not replace standardized fundamentals with analyst-basis actuals. | Pending |
| E10 | Actuals report timestamps returned in the smoke test; timestamps may lack an explicit timezone. | Preserve full timestamps; verify provider timezone and report-date availability. For daily backtests, use a conservative next eligible trading session when intraday availability is unresolved. | Pending |
| E11 | Full expectations run returned most of the theoretical company × metric × horizon × month grid; the shortfall is largely explained by listing history. | Accept the successful collection; review remaining coverage and warning reasons rather than recollect everything. | Collected |
| E12 | Expectations warnings reviewed; I/B/E/S actuals warnings pending. | Complete the actuals review with the commands below. | Pending |
| E13 | Pandas concat FutureWarning about empty/all-NA columns. | Nonfatal in successful collection. Future-proof dtypes explicitly when refactoring and compare outputs; no rerun needed solely because of warning. | Accepted |

To finish E12, run from the repository root:

```python
import pandas as pd

for name in ["expectations", "ibes_actuals"]:
    issues = pd.read_csv(f"data/raw/{name}_issues.csv")
    print(f"\n{name.upper()}")
    print(issues["severity"].value_counts(dropna=False))
    print(issues["issue"].value_counts().head(20))
```

### Expectations Warning Audit (December 22, 2026)

| Warning Category | Decision |
|---|---|
| No complete observations | Most are entirely before company listing dates; the remainder reflect partial listing years or unavailable estimates. Preserve missing values. |
| Sparse full-year observations | Retain available observations; prioritize FY1 CAPEX estimates over quarterly CAPEX estimates. |
| Missing currency metadata | Affects FQ1 revenue dispersion observations across 2025–2026. Verify currency before normalization. |
| Currency metadata request failure | HTTP 400 error; fallback successfully retrieved numeric estimates without currency metadata. |
| **Overall** | **All warnings; no fatal errors or duplicate-key warnings.** |

### Additional Issue: Revenue Dispersion Currency Metadata

| ID | Issue / Observation | Decision | Status |
|---|---|---|---|
| E14 | `TR.RevenueStdDev(Period=FQ1).currency` failed in 2025. The collector successfully retrieved numerical dispersion values without currency metadata. This affected observations for all 23 companies in 2025 and 2026. | Verify whether revenue dispersion and corresponding consensus revenue estimates are denominated in the same currency before calculating normalized dispersion. Do not infer currency from the company's trading currency. Recollect only the affected metadata if necessary. | Pending verification |

### Expectations Audit Decisions

- No full recollection required.
- Preserve missing estimates rather than imputing them.
- Use FY1 CAPEX consensus revisions as the primary CAPEX expectations signal.
- Use quarterly CAPEX consensus revisions where sufficient coverage exists.
- Retain revenue dispersion observations with missing currency metadata, but exclude them from currency-dependent calculations until verified.
- Calculate normalized revenue dispersion as standard deviation divided by absolute consensus revenue, provided both use the same currency and the denominator is nonzero.

### Remaining Checks

- [x] Review all expectations warnings.
- [ ] Review all I/B/E/S actuals warnings.
- [ ] Verify FQ1 revenue dispersion currency metadata for 2025–2026.

## 7. Pipeline and Backtesting Decisions

| Topic | Decision |
|---|---|
| Repository paths | Collection scripts live in `src/scripts/`, while outputs belong in project-root `data/raw/`. Resolve paths from the script/repo root instead of the terminal's current directory. Check the accidental nested `src/scripts/data/raw/` backup directory before deleting or moving anything. |
| Raw vs. processed data | Preserve raw provider values and backup superseded collections (P/E field correction). Keep cleaning, derived features, FX conversions and analysis/testing panels separate. |
| Missing data | Never replace absent financial estimates with zero. No blanket forward fill of flows, P/E, returns or pre-listing data. Use metric-level availability rules. |
| Company eligibility | Use an unbalanced, time-varying tradable universe. Report the number of firms contributing to each subsector signal; shorter histories and suspensions matter. |
| Survivorship/selection bias | The 23 companies are selected from a present-day universe; historical eligibility alone does not remove survivor or hindsight selection bias. Document the fixed-universe design and test sensitivity to a broader or historically eligible universe if data permits. |
| Point-in-time | Use actual disclosure/snapshot dates; fiscal end dates are not information-availability dates. Do not use future data when estimating scaling, signal weights or lead-lag relationships. |
| Evaluation | Reserve 2022–2026 for out-of-sample evaluation; use 2015–2021 for research/calibration and 2014 for initialization. Assign samples by information availability; purge target windows crossing split boundaries and omit incomplete forward-return windows. |
| Return targets | Use comparable USD total returns, actual trading calendars, a defined semiconductor benchmark and time-varying eligibility. Account for costs/tradability if reporting strategy P&L. Keep local-currency results as a robustness check. |
| Proprietary data | Keep licensed raw and processed Refinitiv data out of the public Git repository unless redistribution is explicitly allowed. Commit code, data dictionary, and reproducible methodology instead. |

## 8. Remaining Checklist

- [ ] Audit the remaining I/B/E/S actuals warning rows (E12).
- [ ] Verify estimate/actual currency, accounting basis, units and EPS split treatment (E08–E09).
- [ ] Verify reporting timestamps and standardized fiscal period mapping (E06, E10).
- [ ] Confirm CAPEX sign, reporting interval and YTD/standalone definitions, particularly Tokyo Electron (F04, F10).
- [ ] Investigate delayed/missing announcement dates and field-specific availability (F07–F09).
- [ ] Verify original-report vintages and monetary scale/currency conventions (F11–F12).
- [ ] Check Samsung, JCET and ASML price/return/market-cap alignment (M07).
- [ ] Validate price adjustments, total-return units and lagged market-cap weights (M09–M10).
- [ ] Check FX coverage and fixing-time alignment (X03–X04).
- [ ] Implement suspension/tradability rules and verify resumed-return accounting (M06).
- [ ] Decide P/E feature eligibility and verify numerator/denominator definition if used (V06).
- [ ] Build fiscal-period and same-target estimate-revision joins; test no look-ahead.
- [ ] Complete segment-level data and operational-metrics availability audit in `estimates-research.md`.
- [ ] Consider guidance, gross-margin expectations and StarMine as separate extensions/benchmarks.
- [ ] Build preprocessing and signal-engineering tests before computing IC, IR or probabilistic forecasts.

## 9. Historical verification references

The following were consulted during the individual anomaly checks:

- [GlobalFoundries investor relations — IPO announcement](https://investors.gf.com/news-releases/news-release-details/globalfoundries-announces-pricing-initial-public-offering)
- [ASE Technology — company milestones](https://ase.aseglobal.com/about-ase/milestones/)
- [ACM Research — filing confirming trading began November 3, 2017](https://ir.acmr.com/static-files/06ded961-1ab3-42f2-ac64-48f8ec71c10d)
- [AMD April 2016 historical stock prices](https://www.statmuse.com/money/ask/amd-stock-apr-2016)
- [Reuters — AMD earnings and licensing agreement, April 2016](https://www.business-standard.com/amp/article/reuters/amd-revenue-beats-company-signs-293-million-licensing-agreement-116042200089_1.html)
- [JCET — December 2014 restructuring progress announcement](https://static.cninfo.com.cn/finalpage/2014-12-23/1200485261.PDF)
- [JCET — May 2015 restructuring progress announcement](https://static.cninfo.com.cn/finalpage/2015-05-13/1201004850.PDF)
- [JCET — May 2016 investor briefing and suspension disclosure](https://static.cninfo.com.cn/finalpage/2016-05-11/1202315722.PDF)
- [China Securities Journal — JCET 2017 placement and October 9 resumption](https://www.cs.com.cn/ssgs/gsxw/201709/t20170930_5500936.html)
- [Marvell FY2024 annual report](https://filecache.investorroom.com/mr5ir_marvell/394/download/MRVL%20%28Marvell%20Technology%20Inc.%29%20%20%2810-K%29%202024-03-13.pdf_.pdf)
- [Marvell FY2025 annual report](https://investor.marvell.com/sec-filings/all-sec-filings/content/0001835632-25-000057/0001835632-25-000057.pdf)
- [LSEG Developer Community — point-in-time estimates using calculation date](https://community.developers.lseg.com/discussion/121794)
- [LSEG Developer Community — historical estimates and limitations of precomputed revisions](https://community.developers.lseg.com/discussion/67306)

**Maintenance convention:** Add new issue IDs, record evidence and decisions, and update the status only after the relevant check is complete.

## 10. Preprocessing Findings (December 23, 2026)

Source: `src/preprocessing/run_preprocessing.py` (first full run), `data/processed/diagnostics/`. Methodology: `project-notes/preprocessing.md`. Earlier decisions above are unchanged; items below add evidence or resolve pending checks.

| ID | Finding | Decision | Status |
|---|---|---|---|
| P01 | `TR.CapitalExpenditures` (Frq=FQ) is **fiscal-year-to-date cumulative** for all 23 companies: \|CAPEX\| rises within the fiscal year and falls at the fiscal-year boundary, with isolated exceptions (ACMR, GFS). Example: MSFT FY2025 quarterly values rise cumulatively through the fiscal year. | Preserve raw signed `capex_usd`; add `capex_ytd_outflow_usd` (sign-normalized) and `capex_period_usd` (YTD difference within the same fiscal year, never forward-filled). Any growth calculation must use the derived standalone series or compare like-for-like YTD. Resolves the periodicity part of F10. | Resolved (derived) |
| P02 | Tokyo Electron reports CAPEX only at fiscal Q2 (Sep, H1 YTD) and fiscal Q4 (Mar, FY YTD); the missing alternating quarters are not missing expenditure. | `capex_period_months = 6`; H2 = FY YTD − H1. Missing Q1/Q3 tagged `capex:not_reported_semiannual_filer`. Confirm that March is FY YTD (not H2 only) against a TEL filing. | Partially resolved (F04) |
| P03 | Fiscal year-end months derived from I/B/E/S FY1 targets (consistent for every company): NVDA/MRVL Jan, MU Aug, AMAT/AVGO Oct, MSFT/KLAC/LRCX Jun, TEL Mar, others Dec. Corroborated by CAPEX resets. | Used for `fiscal_quarter` / `fiscal_year` via nearest-month-end mapping of 52/53-week dates. | Resolved |
| P04 | I/B/E/S `target_period_end` = nearest calendar month end of the fundamentals' fiscal period end (e.g. NVDA 2014-01-26 → 2014-01-31, MRVL 2014-02-01 → 2014-01-31, MU 2026-09-03 → 2026-08-31). One-to-one match for nearly all periods. | Crosswalk via `nominal_period_end`; no fuzzy joins. Addresses E06. | Resolved |
| P05 | After FX (period-average rate), I/B/E/S revenue reconciles with fundamentals USD revenue within 5% for most periods; the disagreements are concentrated in MSFT, TEL and SK Hynix, with isolated periods for Samsung, Intel, ASML, TSMC, ASE and JCET. *Updated 2026-12-23 after EUR FX was collected:* the ASML periods that previously could not be checked (no EUR FX) now convert, and nearly all reconcile. | Quarterly panel keeps I/B/E/S revenue only where it reconciles; all values kept in `cleaned/ibes_actuals.csv`. Investigate definitions (MSFT likely non-GAAP Windows 10 deferral basis). Relevant to E09. | Pending verification |
| P06 | `revenue_usd_calc_date` equals the fiscal period end for some rows (ASE, GFS, ACMR, JCET), so calc dates cannot represent availability. | Availability uses the announcement date only; calc dates retained for reference. | Resolved |
| P07 | Income-statement availability = next trading session after the announcement date. Balance-sheet/cash-flow availability = later of that and the first session on/after fiscal period end + 45 days (+90 for fiscal Q4). | Conservative convention for F09; configurable in `config.py`. Makes fiscal-Q4 BS/CF items lag (e.g. NVIDIA until early May). Relax only with per-company evidence. | Implemented; refine later |
| P08 | 3 periods without announcement dates (ACMR 2015-09-30, 2016-06-30; MRVL 2017-01-28) kept in cleaned data but excluded from point-in-time panels; long-delayed periods (ASE 2017, GFS 2020–21, ACMR 2015–17) retain their late dates. | In the monthly panel a late-published older period never replaces a newer, already-public period (`latest_known_state`). | Implemented (F07/F08 still need source verification) |
| P09 | Market master P/E column is identical to `historical_pe_master.csv`; a few market rows held P/E only. | Cleaned market data drops the duplicate P/E column and the P/E-only rows; P/E kept once, monthly, with `on_trading_date` (some vendor dates fall on exchange holidays) and `repeated_value_flag` (e.g. JCET's P/E is constant during its 2015–16 suspension). | Resolved (V05) |
| P10 | `TR.TotalReturn1D` is a daily percent return: matches close-to-close price change within the 0.05 pp tolerance for nearly all observations; differences are dividend days. | `total_return_decimal = pct / 100`; USD return `(1+R_local)(1+R_FX)−1` over each priced interval in the daily panel. Partially resolves M09. | Resolved (units) |
| P11 | ASML market cap missing on Dutch exchange holidays (Easter Monday, 1 May, 26 Dec) while NASDAQ prices exist; JCET and Samsung have market-cap-only dates (suspensions). | Explains M07. Flags `price_without_market_cap_flag` / `market_cap_without_price_flag`; nothing filled. | Explained |
| P12 | FX: no invalid/crossed quotes; midpoints and inverses reconcile; weekend quotes are CNY/TWD make-up trading days; largest moves are genuine (TWD, May 2025). | Resolves X03. Close-time alignment (X04) still pending. | Resolved (X03) |
| P13 | Zero consensus estimates are dated after the I/B/E/S report of their target period; some estimates target a period that has ended but not yet been reported. | Retained; `post_announcement_flag` and `target_period_ended_flag` available. Monthly snapshots remain non-final pre-announcement consensus (E07). | Verified |
| P14 | ASML estimates/actuals are in EUR while the selected listing trades in USD; all other estimate currencies equal trading currency. | `companies.csv` records trading vs reporting currency separately (sources stated). | Verified (E08 partially) |
| P15 | Segment-level exports are not part of Version 1 preprocessing; no spreadsheet exports are stored in the repository. | Segment data to be collected into `data/raw/` separately; known segment issues remain open. | Pending collection |
| P18 | `industry_data_master.csv` is empty (0 bytes). | Schema-only cleaned file; no industry columns in panels; nothing invented. | Pending collection |

### Preprocessing checklist updates

- [x] Confirm CAPEX sign and reporting interval (F10 — YTD cumulative; TEL semiannual; P01–P02).
- [x] Build the fiscal-period crosswalk between I/B/E/S and fundamentals (E06; P04).
- [x] Total-return units (M09 partial; P10). FX quote validity (X03; P12). Market-cap gaps explained (M07; P11).
- [ ] Verify TEL March CAPEX = FY YTD (P02).
- [ ] Investigate the I/B/E/S vs fundamentals revenue mismatches (P05).
- [ ] Decide whether to relax the 45/90-day BS/CF availability convention per company (P07).
- [ ] Collect industry data with publication dates (P18) and segment-level data (P15).
