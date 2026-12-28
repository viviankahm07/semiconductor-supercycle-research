# Within-Subsector Standardized Aggregation and Final Research Panels

Implemented in `src/signal_engineering/subsector_aggregation.py` and `run_subsector_signals.py`. Parameters are
in `config/aggregation_config.json`; signal decisions are in `config/signal_selection.json`. Outputs are in
`data/signals/subsector_level/` and `data/signals/final/` (git-ignored).

## Two kinds of subsector aggregate

| Kind | Where | What it measures | Used for |
|---|---|---|---|
| Raw amount aggregates (Section 2) | `data/signals/within_subsector/` (unchanged) | e.g. growth of total subsector CAPEX = Σ CAPEX_t / Σ CAPEX_t−4 − 1; ratios of summed amounts | the cross-subsector formulas (Section 3) |
| Standardized aggregates (this stage) | `data/signals/subsector_level/` | e.g. the average company's CAPEX growth relative to its own history | the within-subsector predictors in the final panels |

These measure different things and stay separate. Growth in total CAPEX is dominated by the largest
spender, while the average standardized company CAPEX growth gives every company the same voice. Company
ratios are never averaged as a substitute for a ratio of totals, and signals with incompatible units are
never subtracted.

## Methods

For subsector *s*, retained signal *k* and month-end *t*:

```
z_equal(s,k,t)          = Σ_{i∈C} z(i,k,t) / |C|                         primary baseline
z_marketcap(s,k,t)      = Σ_{i∈Cm} w(i,t) · z(i,k,t),   w(i,t) = MC(i,t) / Σ_{j∈Cm} MC(j,t)
z_equal_matched(s,k,t)  = Σ_{i∈Cm} z(i,k,t) / |Cm|                       same contributors as z_marketcap
```

- **Eligible:** the company is in the subsector, listed at *t* (pre-IPO months excluded), and a valid raw
  value of *k* has been observable by *t* (SA-06).
- **C:** eligible companies with a valid z that is not stale (more than 135 days past availability) (SA-05).
- **Cm:** members of C with a positive USD market cap from the processed monthly company panel, with a market
  date on or before *t* and at most 10 days old (SA-07).
- Weights are renormalized over the actual contributors, so missing data never counts as zero.
  `z_equal_matched − z_equal` isolates the effect of missing market caps; `z_marketcap − z_equal_matched`
  isolates the effect of weighting.

**Information cutoff.** Everything used for month-end *t* (signal availability dates, market-cap dates) is
on or before *t*. Any later strategy must execute after this cutoff.

**Coverage.** At least 2 contributors are required, otherwise the aggregate is missing and flagged
`insufficient_subsector_coverage_*`. The individual observations stay in `aggregation_contributions.csv`.
This rule is deliberately simpler than the Section 2 raw-aggregate rule of at least 2 and at least 2/3 of
eligible constituents (SA-08).

## Diagnostics

`aggregation_diagnostics.csv` records, per subsector, signal and month:

- eligible and contributing counts for each method;
- coverage percentage and contributor identifiers;
- cross-sectional s.d. and median of z;
- maximum market-cap weight and the company holding it;
- Herfindahl index (Σw²) and effective number of companies (1/Σw²);
- equal-weight HHI (1/n).

Any aggregate with a single company above 50% weight is flagged `dominant_company_marketcap`.
`aggregation_contributions.csv` holds every company's status, z, weights and contribution. These diagnostics
are for interpretation only and are not predictors.

## Cross-subsector signals

- Only retained variants are carried, keeping their exact formulas, units, direction and source and target
  subsectors.
- The formulas use Section 2 raw amount aggregates. Equal- or market-cap-weighted versions would change the
  formula, so none are created, and both final panels carry identical cross-subsector values (SA-09).
- Retained **raw** variants get an extra series-level z: the preceding 12 calendar quarters, at least 8
  observations, prior values only (`xs__<signal>__series_z`). Retained **standardized** variants are already
  z spreads and are not standardized again (SA-10).
- Each signal is placed only on its **target (receiving) subsector's** rows. Month-end *m* takes the
  observation at the latest calendar quarter-end on or before *m*. If that quarter is missing, the month is
  missing; it is never filled from an older quarter (SA-11).

## Signal dependencies

Some retained cross-subsector signals need company-level inputs that are deprioritized as standalone
predictors (chip-design and memory ΔDIO) or were never reviewed in the subsector analysis (foundry ΔDIO and
inventory growth). `config/signal_selection.json → dependencies` lists every such input, its standalone
decision and the signals that need it. These inputs are preserved through their Section 2 raw aggregates and
the company-level datasets. Nothing is deleted.

## Final panels

`final/monthly_research_panel_equal_weighted.csv` and `..._market_cap_weighted.csv` have one row per subsector
and month-end, plus `research_period`.

| Columns | Content |
|---|---|
| `ws__<signal>__z_ew` / `ws__<signal>__z_mcw` | standardized within-subsector aggregates; filled only for subsectors that retained the signal (missing elsewhere by design) |
| `xs__<signal>` | retained cross-subsector signal, on the target subsector's rows only |
| `xs__<signal>__series_z` | series-level z of a retained raw cross-subsector variant |

`final/signal_schema.csv` documents every column: level, method, applicable subsectors, source and target,
frequency, units, standardization, interpretation, direction and availability.

## Concentration and coverage (analysis period)

Market-cap weights are often dominated by one company: Samsung in memory, TSMC and Intel in foundries, JCET
and later ASE in packaging, and NVIDIA in chip design. Foundries average under two contributors until
GlobalFoundries lists, and packaging has two until ASE Technology lists. The equal- and market-cap-weighted
versions differ in contributor set only when a market cap is missing (packaging, 2017-09-30, JCET).

## Implementation choices not fixed by the request

SA-01 … SA-12 are listed in `src/signal_engineering/subsector_config.py` and in `final/validation_issues.csv`.
None was chosen using testing-period observations.
