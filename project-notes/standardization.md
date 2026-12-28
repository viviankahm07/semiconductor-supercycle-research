# Signal Standardization

Implemented in `src/signal_engineering/standardization.py`. Parameters are in `config/aggregation_config.json`.
Outputs are in `data/signals/standardized/` (git-ignored; derived from licensed data).

## Why standardize

Companies differ in size, business model and normal operating levels. A DIO of 100 days can be high for one
company and normal for another, and gross margins differ structurally between memory makers and equipment
suppliers. Each company is therefore compared with its own recent history. The z-score is a signal's
position relative to that company's own norm, in units of the company's own variability. This makes values
comparable across companies, so they can be averaged within a subsector.

## Formula

```
z(i,t) = (x(i,t) − mean(H_i,t)) / std(H_i,t)          std with ddof = 1
```

`H_i,t` is company *i*'s valid history inside a fixed window, excluding the current observation. It never
uses statistics from the whole dataset.

| Native frequency | Window (fixed in time) | Minimum valid observations |
|---|---|---|
| Quarterly | the previous 12 fiscal quarters: fiscal identifiers idx−12 … idx−1, with idx = fiscal_year·4 + fiscal_quarter | 8 |
| Monthly | the previous 36 calendar month-ends: m−36 … m−1 | 24 |

The windows are fixed periods of time. Missing quarters or months inside a window reduce the count; older
observations are never pulled in to make up the number. These are preliminary choices, not optimized
values, and they were set without looking at testing-period data.

## Quarterly signals

- A quarterly signal is standardized once per **native fiscal observation** (`company_level/quarterly_signals.csv`).
  Monthly copies of the same fiscal quarter are never counted as separate history.
- History includes only fiscal quarters whose availability date is **on or before** the current
  observation's availability date. A prior quarter that was published later is excluded.
- **Batch releases.** Fiscal periods published on the same date, such as pre-IPO history in a prospectus
  (GlobalFoundries 2021-11-01, ASE Technology 2018-08-16, ACM Research 2017-11-03), are flagged
  `batch_release`. They are not treated as if they became available one by one. Their z-scores are dated at
  the batch availability date. Only the newest known fiscal period ever reaches the monthly panel, so older
  periods in a batch never appear as if they had been observed in real time (SA-01).
- **Monthly panel.** Each month-end uses the z of the fiscal period that the existing point-in-time
  alignment already selects (`<signal>__source_period_end`: newest known period, 200-day maximum age). A
  missing aligned raw value gives a missing z. The existing 135-day stale rule is carried: stale company
  values are kept in the data but excluded from aggregates (SA-05).

## Monthly signals

The retained monthly signals (I/B/E/S revisions, expected growth, dispersion) are standardized on prior
month-end values. Their availability date is the consensus snapshot date. Missing months, including
target-roll gaps in revisions, stay missing and are not forward-filled.

## Missing values and outliers

| Case | Result |
|---|---|
| fewer than the minimum valid history | missing, flag `insufficient_history` |
| missing current value | missing, flag `missing_current` |
| availability date unknown | missing, flag `availability_unknown` |
| historical s.d. ≤ max(1e−12, 1e−8·\|mean\|) | missing, flag `near_zero_historical_std` (SA-02) |
| \|z\| > 4 | kept, flag `extreme_z` (SA-03) |

No value is set to zero, winsorized, clipped or interpolated. The raw value is stored alongside every z.

## Already-standardized signals and scope

- `pe_zscore` is already a company z-score (36-month window) and is not standardized again.
- The retained Section 3 standardized cross-subsector variants are already spreads of leg-level z-scores
  (Section 4.1) and are not standardized again.
- Only signals retained in at least one subsector are standardized (SA-04). Deprioritized signals remain
  unchanged in the existing datasets.

## Direction

Standardization keeps each signal's economic direction: a higher z means a higher raw value relative to the
company's own history (more revenue growth, more inventory days, more CAPEX growth, more dispersion). No
sign is reversed and no bullish or bearish score is formed. Direction will be handled explicitly in later
modelling.

## Earliest valid values

The warm-up of 8 quarters or 24 months means company z-scores start in 2016 (levels, revisions and
dispersion) or 2017 (YoY growth, gaps and accelerations, which already need prior-year data). Early
analysis-period months are missing by design; the minimum was not relaxed.

## Research periods

Initialization 2014, analysis 2015–2021, testing 2022–2026. Testing-period values are calculated
mechanically with the same rules, using only information available at each date. No parameter was chosen
using testing-period distributions, coverage or outcomes.
