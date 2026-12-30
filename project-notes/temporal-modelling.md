# Temporal Supply Chain Modelling

> **Specification only.** This document and [`config/temporal_relationships.json`](../config/temporal_relationships.json)
> define what the temporal modelling stage will estimate and how. Nothing here has been estimated: no correlation,
> regression or lag has been calculated, and no relationship has been selected on statistical results. Signal
> decisions come from `config/signal_selection.json` and are not changed here.

## 1. Research Objective

This stage asks how economic changes propagate through the semiconductor supply chain over time. For a set of
economically motivated source → target pairs, it tests whether the signals:

- move together contemporaneously;
- lead or lag each other;
- behave consistently across the 2015–2021 cycle phases (2017 upcycle, 2018 hyperscaler CAPEX surge, 2019
  contraction, 2020–2021 recovery);
- carry information about future fundamentals beyond the target's own history;
- behave differently under equal-weighted and market-cap-weighted aggregation.

The targets are fundamentals: revenue growth, gross margin change, PP&E growth and analyst revisions. Stock returns are not
studied here; return forecasting is Section 4 of the project plan.

**Research periods.** Initialization is 2014, analysis is 2015–2021 and testing is 2022–2026. All relationship discovery,
lag choice, statistics, methodology comparison and feature selection use the analysis period only. The
testing period is not read by this stage until the final candidate configuration is frozen (§5).

## 2. Relationship Specification

The registry holds **52 relationships**: 14 core and 38 secondary. They are taken from the "potential
cross-subsector relationships", "key economic findings" and hypotheses in the six subsector documents and
from §5.5 of `cross_subsector.md`. They are not every possible pair. Each relationship satisfies the following:

- **Retained signals only.** Every source and target signal is retained in its subsector or is a retained
  cross-subsector variant. Deprioritized company signals appear only as legs inside retained cross-subsector
  spreads; they are flagged in `input_dependencies`.
- **Standardized within-subsector variants.** Within-subsector signals are the standardized subsector
  aggregates (`ws__<signal>__z_ew` / `__z_mcw`). One relationship is investigated under both weighting methods
  and is listed once.
- **Cross-subsector variants.** Each cross-subsector source names a primary retained variant. Other retained
  variants of the same relationship are listed as `alternate_variants` (variant sensitivity), not as separate
  relationships.
- **Priority.** Core relationships are the central supply-chain questions with the best economic grounding.
  They also get a reverse-direction test (target → source).

Each relationship also records:

- **`economic_prior_lag`**: the lag that the economics implies, fixed now, before any estimation. The full
  lag grid is still reported.
- **Direction**: + positive, − negative, ± ambiguous.
- **Alignment**: one of the four rules in §3.1.
- **Mechanical dependence**: none, low, medium or high (§2.4).

The JSON also holds, per relationship, the economic rationale, hypothesis, controls, redundancy links, data
limitations and source documents. The tables below mirror it.

**Measure types.** Most signals are consolidated financial proxies:
- hyperscaler CAPEX is not semiconductor spending;
- PP&E is not physical capacity;
- equipment revenue is not orders.

Each relationship records whether its two sides are direct measures, indirect proxies or expectations (`measure_type`).

### 2.1 Within-Subsector Relationships

These test internal dynamics: realization of expectations, inventory → profitability, investment → asset
base, and utilization → margins.

| ID | Priority | Source | Target | Freq. | Dir. | Prior lag | Lags | Mechanical |
|---|---|---|---|---|---|---|---|---|
| TR-W01 | secondary | end_market_demand.`revenue_growth_yoy` | end_market_demand.`capex_growth_yoy` | QQ | + | 2 | 0, 1, 2, 4 (q) | low |
| TR-W02 | core | end_market_demand.`capex_revision_fq1` | end_market_demand.`capex_growth_yoy` | MQ | + | 1 | 0, 1, 2 (q) | medium |
| TR-W03 | secondary | chip_design.`inventory_absorption_gap` | chip_design.`gross_margin_change_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | low |
| TR-W04 | secondary | chip_design.`revenue_revision_fq1` | chip_design.`revenue_growth_yoy` | MQ | + | 1 | 0, 1, 2 (q) | medium |
| TR-W05 | core | memory.`inventory_absorption_gap` | memory.`gross_margin_change_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | low |
| TR-W06 | secondary | memory.`capex_growth_yoy` | memory.`ppe_growth_yoy` | QQ | + | 2 | 0, 1, 2, 4, 6 (q) | medium |
| TR-W07 | secondary | memory.`ppe_growth_yoy` | memory.`inventory_absorption_gap` | QQ | − | 4 | 0, 1, 2, 4, 6 (q) | none |
| TR-W08 | secondary | memory.`dio_days` | memory.`revenue_growth_yoy` | QQ | − | 2 | 0, 1, 2, 4 (q) | none |
| TR-W09 | secondary | foundries.`capex_growth_yoy` | foundries.`ppe_growth_yoy` | QQ | + | 2 | 0, 1, 2, 4, 6 (q) | medium |
| TR-W10 | secondary | foundries.`revenue_ppe_growth_gap` | foundries.`gross_margin_change_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | low |
| TR-W11 | secondary | packaging_testing.`revenue_ppe_growth_gap` | packaging_testing.`gross_margin_change_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | low |
| TR-W12 | secondary | equipment.`inventory_absorption_gap` | equipment.`revenue_growth_yoy` | QQ | ± | 1 | 0, 1, 2, 4 (q) | high |
| TR-W13 | secondary | equipment.`revenue_revision_fq1` | equipment.`revenue_growth_yoy` | MQ | + | 1 | 0, 1, 2 (q) | medium |

- **Revisions → realized growth (W02, W04, W13).** The forecast target later becomes part of the realized value
  (expectation-target overlap). A positive result partly reflects guidance passing into consensus, so these
  are tests of realization, not of economic transmission.
- **CAPEX → PP&E (W06, W09).** These are linked by accounting accumulation, so a positive association is
  expected by construction. They describe how quickly spending reaches the asset base, not new physical supply.
- **Equipment absorption (W12).** The direction is ambiguous. Equipment inventory includes tools built ahead
  of delivery and tools shipped but not yet accepted, so negative absorption can come before revenue growth.
  The gap also contains revenue growth, so it is judged only against the own-lag baseline.
- **Gross-margin targets** are YoY changes, not levels, to limit spurious correlation between persistent series.

### 2.2 Demand Transmission Relationships

Downstream demand → upstream revenue and expectations. The demand direction runs end market → chip design →
foundries / packaging / memory.

| ID | Priority | Source | Target | Freq. | Dir. | Prior lag | Lags | Mechanical |
|---|---|---|---|---|---|---|---|---|
| TR-D01 | core | end_market_demand.`capex_growth_yoy` | chip_design.`revenue_growth_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | none |
| TR-D02 | secondary | end_market_demand.`capex_accel_yoy` | chip_design.`revenue_accel_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | none |
| TR-D03 | core | end_market_demand.`capex_revision_fq1` | chip_design.`revenue_revision_fq1` | MM | + | 1 | 0, 1, 2, 3, 6 (m) | none |
| TR-D04 | core | end_market_demand.`capex_growth_yoy` | memory.`revenue_growth_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | none |
| TR-D05 | secondary | end_market_demand.`capex_revision_fq1` | memory.`revenue_revision_fq1` | MM | + | 1 | 0, 1, 2, 3, 6 (m) | none |
| TR-D06 | core | chip_design.`revenue_growth_yoy` | foundries.`revenue_growth_yoy` | QQ | + | 0 | 0, 1, 2, 4 (q) | none |
| TR-D07 | secondary | chip_design.`revenue_revision_fq1` | foundries.`revenue_revision_fq1` | MM | + | 1 | 0, 1, 2, 3, 6 (m) | none |
| TR-D08 | core | chip_design.`revenue_growth_yoy` | packaging_testing.`revenue_growth_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | none |
| TR-D09 | secondary | chip_design.`revenue_growth_yoy` | memory.`revenue_growth_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | none |

- **D06 prior lag 0.** Wafer orders come before chip sales, so the foundry may move with the designer or
  even ahead of it. The reverse-direction test matters most here.
- **Shared end-market leg.** D01, D04 and the end-market imbalance spreads (X01, X02, X05, X07, X11) all use
  the end-market CAPEX leg. The 2018 CAPEX surge is one event common to all of them, not independent
  evidence.
- **Same-month co-movement in revisions (D03, D05, D07)** can come from common earnings-season timing rather
  than transmission. Month 0 is therefore read as association only.

### 2.3 Supply and Capacity Transmission Relationships

These separate two roles of investment, recorded in `transmission_channel`:

- **Investment as current equipment demand** (`investment_as_equipment_demand`): foundry and memory CAPEX are tool
  purchases that become equipment revenue on shipment or acceptance (S01–S05, S11).
- **Investment as potential future supply** (`investment_as_future_supply`): tools are installed and enter
  the foundry or memory asset base (S06, S07; within-subsector W06, W07, W09). PP&E growth is only a financial
  proxy for the asset base: depreciation, leases and non-production assets are included. It is never read as
  physical production capacity.
- **Inventory as a demand signal** (`inventory_demand_signal`): designer and memory inventory corrections
  shift orders upstream (S08–S10).

| ID | Priority | Source | Target | Freq. | Dir. | Prior lag | Lags | Mechanical |
|---|---|---|---|---|---|---|---|---|
| TR-S01 | core | foundries.`capex_growth_yoy` | equipment.`revenue_growth_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | none |
| TR-S02 | secondary | foundries.`capex_accel_yoy` | equipment.`revenue_accel_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | none |
| TR-S03 | secondary | foundries.`capex_revision_fy1` | equipment.`revenue_revision_fy1` | MM | + | 1 | 0, 1, 2, 3, 6 (m) | none |
| TR-S04 | core | memory.`capex_growth_yoy` | equipment.`revenue_growth_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | none |
| TR-S05 | secondary | memory.`capex_revision_fy1` | equipment.`revenue_revision_fy1` | MM | + | 1 | 0, 1, 2, 3, 6 (m) | none |
| TR-S06 | core | equipment.`revenue_growth_yoy` | foundries.`ppe_growth_yoy` | QQ | + | 2 | 0, 1, 2, 4, 6 (q) | none |
| TR-S07 | secondary | equipment.`revenue_growth_yoy` | memory.`ppe_growth_yoy` | QQ | + | 2 | 0, 1, 2, 4, 6 (q) | none |
| TR-S08 | secondary | chip_design.`inventory_absorption_gap` | foundries.`revenue_growth_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | low |
| TR-S09 | secondary | chip_design.`inventory_absorption_gap` | packaging_testing.`revenue_growth_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | low |
| TR-S10 | secondary | memory.`inventory_absorption_gap` | equipment.`revenue_growth_yoy` | QQ | + | 2 | 0, 1, 2, 4 (q) | none |
| TR-S11 | secondary | memory.`capex_accel_yoy` | equipment.`revenue_revision_fq1` | QM | + | 1 | 0, 1, 2, 3 (m) | none |

- **Extended lag of 6 quarters.** It is allowed only for the capacity relationships (S06, S07, W06, W07, W09,
  X13, X14, X18, X19). It is reported only if at least 12 analysis-period pairs exist.
- **Revenue control (S08, S09).** The chip-design absorption gap contains chip-design revenue growth, the
  source of D06 and D08. Chip-design revenue growth is therefore a control, to isolate the inventory component.
- **Equipment CAPEX.** The equipment subsector has no retained CAPEX signals, so no relationship uses
  equipment CAPEX.

### 2.4 Cross-Subsector Imbalance Relationships

All 19 retained cross-subsector relationships have one logical future fundamental outcome on their target
(receiving) subsector. The formulas, units and directions are exactly those of Section 3, computed from
Section 2 raw aggregates; no formula is changed or invented.

| ID | Priority | Source | Target | Freq. | Dir. | Prior lag | Lags | Mechanical |
|---|---|---|---|---|---|---|---|---|
| TR-X01 | core | `dt_end_market_to_chip_design__raw` | chip_design.`revenue_accel_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | high |
| TR-X02 | secondary | `dt_end_market_to_memory__standardized` | memory.`revenue_accel_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | high |
| TR-X03 | secondary | `dt_chip_design_to_foundries__raw` | foundries.`revenue_growth_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | high |
| TR-X04 | secondary | `dt_chip_design_to_packaging__raw` | packaging_testing.`revenue_accel_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | high |
| TR-X05 | secondary | `inv_gap_end_market_chip_design__raw` | chip_design.`revenue_growth_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | none |
| TR-X06 | secondary | `inv_eff_gap_end_market_chip_design__standardized` | chip_design.`gross_margin_change_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | low |
| TR-X07 | core | `inv_gap_end_market_memory__raw` | memory.`revenue_growth_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | none |
| TR-X08 | secondary | `inv_eff_gap_end_market_memory__standardized` | memory.`gross_margin_change_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | low |
| TR-X09 | secondary | `inv_gap_chip_design_foundries__raw` | foundries.`gross_margin_change_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | none |
| TR-X10 | secondary | `inv_eff_gap_chip_design_foundries__standardized` | foundries.`gross_margin_change_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | low |
| TR-X11 | core | `cap_gap_end_market_memory__standardized` | memory.`gross_margin_change_yoy` | QQ | + | 2 | 0, 1, 2, 4 (q) | none |
| TR-X12 | secondary | `cap_gap_chip_design_foundries__raw` | foundries.`capex_growth_yoy` | QQ | + | 2 | 0, 1, 2, 4 (q) | medium |
| TR-X13 | secondary | `invest_gap_end_market_memory__raw` | memory.`inventory_absorption_gap` | QQ | − | 4 | 0, 1, 2, 4, 6 (q) | none |
| TR-X14 | secondary | `invest_gap_chip_design_foundries__raw` | foundries.`gross_margin_change_yoy` | QQ | − | 4 | 0, 1, 2, 4, 6 (q) | none |
| TR-X15 | secondary | `equip_dt_foundries_to_equipment__raw` | equipment.`revenue_accel_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | high |
| TR-X16 | core | `equip_dt_manufacturing_to_equipment__raw` | equipment.`revenue_accel_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | high |
| TR-X17 | secondary | `equip_dt_memory_to_equipment__raw` | equipment.`revenue_accel_yoy` | QQ | + | 1 | 0, 1, 2, 4 (q) | high |
| TR-X18 | secondary | `expansion_gap_equipment_foundries__raw` | foundries.`ppe_growth_yoy` | QQ | + | 2 | 0, 1, 2, 4, 6 (q) | high |
| TR-X19 | secondary | `expansion_gap_equipment_memory__raw` | memory.`ppe_growth_yoy` | QQ | + | 2 | 0, 1, 2, 4, 6 (q) | high |

**Primary variants.** The raw spread is primary, except where `cross_subsector.md` found a persistent sign in the
raw spread (X02 end market − memory, mostly positive; X11 capacity gap): there the standardized
variant is primary. Inventory-efficiency gaps exist only as standardized spreads. The remaining retained
variants, and the `__series_z` of raw variants, are alternates for variant sensitivity.

**Mechanical dependence.** Several spreads contain the target subsector's own series as their second leg:

- *Acceleration targets* (X01, X02, X04, X15–X17): the spread contains −g(t) and the target a(t+1) = g(t+1) − g(t)
  also contains −g(t). At lag 1 a positive association therefore arises mechanically (mean reversion).
- *Growth targets* (X03 foundry revenue; X18, X19 PP&E): the spread contains −g(t) of a persistent target, which
  creates a mechanical negative association that works against the positive hypothesis.
- *Accounting links*: X12 (foundry PP&E accumulates foundry CAPEX); X06, X08, X10 (DIO and gross margin share
  COGS, low).
- In addition, every spread leg is a Section 2 matched-sum aggregate, while every target is a company-average
  z-score. They are different constructions of the same underlying company data.

**Component comparison.** For every imbalance relationship, the future pipeline fits, on the same matched sample
and lag:

| Model | Regressors |
|---|---|
| M0 | target own lag |
| M1 | M0 + first leg |
| M2 | M0 + second leg |
| M3 | M0 + both legs |
| M4 | M0 + imbalance |

The legs are the exact formula inputs (`first_value` / `second_value` in
`cross_subsector_signals.csv`, same variant). The imbalance adds information only if M4 improves on M1 and M2. M3
shows whether the fixed +1 / −1 weighting loses anything relative to free leg weights. For X18 and X19, M1 is
the same question as S06 and S07.

**Required inputs that are deprioritized or not reviewed:**
- X06 needs chip_design `dio_change_yoy`, and X08 needs memory `dio_change_yoy`. Both are Deprioritize
  as standalone signals.
- X09 needs foundries `inventory_growth_yoy`, and X10 needs foundries `dio_change_yoy`. Neither was reviewed in
  `foundries.md`.

These inputs are used only inside the spreads and as component diagnostics.

### 2.5 Candidates not included

| Candidate | Reason |
|---|---|
| foundries `revenue_growth_yoy` → packaging `revenue_growth_yoy` | **Conflict.** `packaging_testing.md` proposes it, but `cross_subsector.md` deprioritized every `dt_foundries_to_packaging` variant for a weak economic link (Intel-dominated foundry revenue vs outsourced packaging). Left out pending review. |
| chip design → packaging `revenue_revision_fq1` | Packaging revisions have fewer analysis-period months (from 2016-05) than the 36-month minimum. |
| end-market `capex_growth_yoy` → `ppe_growth_yoy` | Accounting link; hyperscaler PP&E is mostly non-semiconductor assets. |
| end-market `capex_revision_fy1` → `capex_growth_yoy` | Same mechanism as W02; used as robustness source there. |
| end-market `capex_intensity_change_yoy` → `capex_growth_yoy` | Shares the CAPEX component and overlapping YoY windows; deferred. |
| chip design `dio_days` → `revenue_growth_yoy` | Redundant with the chip-design inventory relationships (W03, S08, S09, X05, X06). |
| packaging `capex_revision_fy1` → `capex_growth_yoy` | Packaging CAPEX is acquisition-driven and lumpy; same mechanism as W02. |
| packaging CAPEX → equipment revenue; equipment revenue → packaging PP&E | Deprioritized in `cross_subsector.md`: the selected equipment makers are mainly front-end. |
| foundries `revenue_accel_yoy`, packaging `capex_accel_yoy` | Deprioritized; foundry targets use revenue growth instead. |
| memory `revenue_dispersion_fq1` → fundamentals | Hypothesis concerns uncertainty near turning points (magnitude), not a signed linear relationship; left to the probabilistic forecasting stage. |
| memory revenue / COGS growth → gross margin change | Mechanical (gross margin is a function of both). |
| equipment absorption → foundry / memory PP&E | Redundant with S06 / S07. |
| expected revenue growth → realized revenue growth | A forecast of the target itself; used as a control instead. |
| revenue surprise relationships | No supply-chain hypothesis in the documents; kept for forecasting. |
| acceleration cross-subsector variants and all other deprioritized spreads | Deprioritized in `cross_subsector.md`. |

## 3. Temporal Methodology

### 3.1 Frequency and Availability Alignment

**Calendar-quarter information states.** A quarterly observation of a subsector signal is its value at a
calendar quarter-end month-end *T* (Mar, Jun, Sep, Dec) of the monthly research panel. Each contributor enters
with its newest fiscal period available by *T*. This is the latest-known-state convention already used by Sections 2
and 3, so within- and cross-subsector series share one timeline:

- **Dating.** The observation is dated *T*. Its information date is the latest contributor
  `z_available_date`, which is always on or before *T*.
- **Fiscal identifiers.** Contributor fiscal periods (`source_period_end`) are recorded for every observation.
  Non-calendar fiscal years (NVIDIA, Marvell, Broadcom, Micron, Microsoft, Lam, KLA, Applied Materials, Tokyo
  Electron) contribute whatever fiscal period is known at *T*.
- **Distinct observations only.** An observation is a repeat if no contributor's `source_period_end` changed
  since the previous quarter-end, and repeats are excluded. Monthly copies of quarterly values between
  quarter-ends are never used as observations.
- **Batch releases.** GlobalFoundries, ASE Technology and ACM Research reach the panel only as their newest
  known period (SA-01), never as sequential history.
- **Cross-subsector signals** are native calendar quarter-end observations (`obs_date`) and are used as they are.
- **Robustness.** Fiscal-period alignment assigns each contributor's fiscal period to the calendar quarter
  containing its period end, with information dates still enforced.

| Rule | Source → target | Matching |
|---|---|---|
| QQ | quarterly → quarterly | source state at *T*, target state at *T + k* quarters |
| MM | monthly → monthly | month-end *m* → *m + k* months; valid values only, no forward-filling, target-roll gaps stay missing |
| MQ | monthly → quarterly | source = mean of its valid month-ends in (*T* − 3 m, *T*] (at least 2 of 3), matched to target state at *T + k* quarters; robustness: quarter-end month only |
| QM | quarterly → monthly | source state at *T* → target month-end *T + k* months (k = 0–3); each source quarter used once per lag |

**Precedence.** For k ≥ 1 a pair counts as leading only if the source's latest information date comes before the
target's new information. For each pair the pipeline records the share of target contributors whose information
is newer than the source. A sensitivity check drops pairs where that share is below 0.5. At k = 0 the two sides are the same
information state, and the relationship is read as association.

**Period boundary.** A lead-lag pair is used only if the source date, the target date and every availability
date fall in 2015-01-01 to 2021-12-31. No 2022 target enters any analysis-period estimate, including the last lags,
rolling windows and walk-forward folds. 2014 data appear only inside existing standardization history windows.

**Sample size.** Standardized quarterly growth aggregates start in 2017 because of the 8-quarter warm-up. They
have at most 20 distinct analysis-period quarter-end values (2017–2021), and packaging and the standardized
cross-subsector spreads have fewer. Raw spreads and the Section 2 raw aggregates start in 2015 (at most 28 quarters).
Monthly revision aggregates have several times more observations. The Section 2 raw aggregates are a coverage
robustness variant only. They are not part of the weighting
comparison and not a selection basis.

### 3.2 Contemporaneous Correlation

Pearson and Spearman correlations at k = 0, on matched valid pairs, with the pair count reported. Spearman is
the outlier-robust check, because extreme z-scores are flagged but never winsorized. A contemporaneous correlation is an
association: it may reflect common shocks (the 2018 CAPEX surge, the 2019 contraction), shared accounting
inputs or overlapping YoY windows. It is not evidence of causation or of a lead.

### 3.3 Lead-Lag Analysis

ρ(k) = Corr(X(t), Y(t + k)). Positive k means X is observed before Y. Core relationships also report the
reverse direction, ρ(−k) = Corr(Y(t), X(t + k)).

| Alignment | Lags | Units |
|---|---|---|
| MM | 0, 1, 2, 3, 6 | months |
| QQ | 0, 1, 2, 4 (+6 for capacity relationships) | quarters |
| MQ | 0, 1, 2 | quarters (FQ1 revisions concern the next reported quarter) |
| QM | 0, 1, 2, 3 | months |

- **Lag choice.** Lags are never chosen by maximizing correlation. Each relationship's `economic_prior_lag` is
  its pre-specified hypothesis test. The rest of the grid is reported as a profile, and a different peak lag
  is a finding to explain, not a re-specification.
- **Overlapping windows.** YoY growth at t and t + k overlaps for k < 4, so persistence alone creates
  correlation at short lags. This is why the own-lag baseline (§3.5) is required.
- **Minimum sample.** At least 12 quarterly or 36 monthly pairs. Below that the result is missing and flagged
  `insufficient_observations`.

### 3.4 Rolling Correlation

Windows are 12 quarters (minimum 10 valid pairs) or 36 months (minimum 30 pairs). For lag k, the window ending at *t*
contains only pairs (X(s), Y(s + k)) with s + k ≤ *t* and the target's information date ≤ *t*. A pair enters a
window only once its outcome is known. Windows with too few pairs are reported as missing.

With at most 20 quarterly observations, a quarterly relationship has at most a handful of rolling estimates
inside 2015–2021. Stability is therefore summarized as sign consistency across windows and cycle phases, not as a
time series to interpret window by window.

### 3.5 Distributed Lag Regression

The models are simple and interpretable, fitted on the same matched sample for every comparison:

```
explanatory (association)     Y(t)     = a + b0·X(t) + e
baseline                      Y(t + k) = a + φ·Y(t) + e
augmented (predictive)        Y(t + k) = a + φ·Y(t) + b·X(t) + e
distributed (if n allows)     Y(t + k) = a + φ·Y(t) + b0·X(t) + b1·X(t − 1) + e
```

- **Forward-looking regressions.** A regression is forward-looking only if every regressor is known at *t*
  (information dates ≤ *t*) and the target is dated *t + k* with k ≥ 1. The k = 0 regression is explanatory only.
- **Parsimony.** At most two source terms. Quarterly models are fitted at the prior lag and at a small number of
  grid lags, never all lags at once. Quarterly samples need at least 12 observations.
- **Controls.** The controls in the registry (for example, analysts' expected growth for D01) are added one
  at a time in robustness models, never all together.
- **Evidence of incremental information.**
  - b has the expected sign;
  - its uncertainty interval excludes zero;
  - the adjusted R² improves over the baseline;
  - the augmented model improves on the baseline in chronological walk-forward (§5).

### 3.6 Statistical Reliability and Robustness

| Issue | Treatment |
|---|---|
| Small samples (12–20 quarterly pairs) | Report n everywhere; bootstrap intervals; treat asymptotic p-values as indicative only. |
| Autocorrelation, overlapping YoY windows | Newey-West HAC errors, bandwidth max(k − 1, ⌊4(n/100)^{2/9}⌋), small-sample correction; moving-block bootstrap (block of 4 quarters / 6 months); Fisher-z intervals with autocorrelation-adjusted effective n. |
| Persistent or trending series | Prefer changes over levels; own-lag baseline; company z-scores already remove each company's 12-quarter mean. |
| Nonstationarity, structural breaks | Sign consistency across the 2017 / 2018 / 2019 / 2020–2021 phases; leave-one-year-out sensitivity. |
| Acquisition-driven outliers | Leave-one-company-out sensitivity using `aggregation_contributions.csv` (Broadcom 2018–19, Marvell 2018 / 2021, KLA 2019, JCET 2015–16, ASE 2018); extreme-z flags reported. |
| Concentration | Report max weight, HHI and effective N for every sample (Samsung, TSMC / Intel, JCET / ASE, NVIDIA dominate market-cap weights). |
| Multiple testing | Benjamini-Hochberg FDR (q = 0.10) across all relationship × lag × method tests in each analysis family; Holm across the 14 core relationships at their prior lag. |
| Matched samples | Correlations compared across lags, methods or variants use the intersection of valid dates. |
| Expected direction | Agreement with the hypothesized sign is reported for every estimate; "ambiguous" relationships report which mechanism dominates. |

Correlation size and p-values are never sufficient on their own to select a relationship.

### 3.7 Optional Granger Causality

This is not part of Version 1. It is possible only where at least 40 distinct observations exist (in practice the
monthly revision relationships) and stationarity diagnostics are acceptable, using a bivariate VAR with
1–2 lags. A Granger result means predictive precedence within the sample, not causation.

## 4. Aggregation Methodology Comparison

Every relationship is estimated under both standardized aggregation methods, with identical definitions, lags and
alignment:

| Method | Column / source |
|---|---|
| equal-weighted (primary) | `ws__<signal>__z_ew` |
| market-cap-weighted | `ws__<signal>__z_mcw` |
| matched equal-weighted | `z_equal_matched` in `subsector_level/monthly_signals_master.csv` (same contributors as market-cap) |

- **Matched dates.** The comparison uses only dates where source and target are valid under both methods.
- **Separating the two effects.** `z_marketcap` vs `z_equal_matched` isolates the weighting effect, and
  `z_equal` vs `z_equal_matched` isolates contributor coverage.
- **What is compared.** Direction, magnitude, lag profile stability, regression results, historical coverage and
  concentration (max weight, HHI, effective N from `aggregation_diagnostics.csv`).
- **Interpreting concentration.** Where one company holds more than half of the market-cap weight, the
  market-cap result is read as largely that company's relationship.
- **Cross-subsector sources** are single series built from Section 2 raw aggregates and are identical in both
  panels (SA-09). Only the target side changes with the method. The original raw formula is never replaced by a
  standardized aggregate.
- **Choosing a method.** Any weighting-method choice uses analysis-period results only.

## 5. Temporal Relationship Selection

A later step, after estimation, will classify each relationship as *supported*, *inconclusive*, *contradicted*
or *insufficient data*, based on:

- economic relevance;
- agreement with the expected direction;
- effect magnitude;
- stability across rolling windows and cycle phases;
- sample size and coverage;
- statistical uncertainty (bootstrap intervals, FDR);
- incremental information beyond the target's own history;
- robustness across weighting methods and variants;
- redundancy with other relationships;
- for imbalances, improvement over the component models.

Thresholds for these criteria will be written into the configuration before results are looked at.

Predictive comparisons use chronological walk-forward evaluation within 2015–2021:
- an expanding window, starting once at least 10 quarterly or 30 monthly training pairs exist;
- one-step-ahead forecasts compared with the own-lag baseline.

For quarterly standardized series this leaves only a small number of forecast quarters (2019–2021). The result is
indicative, not validation.

A relationship chosen using the full 2015–2021 sample is not treated as validated on that same sample. The
testing period (2022–2026) is used only once, after the candidate configuration is frozen, in the forecasting
and backtesting stages. No relationship has been selected yet.

## 6. Planned Outputs and Supply Chain Network

These will be implemented in a later task (code under `src/temporal_modelling/`). Outputs will go to
`data/temporal/`, which is derived from licensed data and must be added to `.gitignore` before the first run.

| Output | Content |
|---|---|
| `relationship_results.csv` | master table: one row per relationship × method × variant; prior-lag estimates, n, direction agreement, classification |
| `contemporaneous_correlations.csv` | Pearson / Spearman at k = 0, n, intervals |
| `lead_lag_correlations.csv` | ρ(k) over the grid, reverse direction for core relationships, FDR-adjusted values |
| `rolling_correlations.csv` | window end, lag, ρ, n, sign consistency |
| `distributed_lag_regressions.csv` | explanatory, baseline, augmented and component models (M0–M4); coefficients, HAC errors, adjusted R², walk-forward errors |
| `aggregation_comparison.csv` | equal vs market-cap vs matched-equal on matched dates; concentration diagnostics |
| `coverage_diagnostics.csv` | pairs per lag, precedence shares, repeats excluded, missing-reason counts |
| `network_edges.csv` | temporal supply chain network: nodes = subsectors (plus combined manufacturing), edges = relationships with sign, prior lag, estimated lag profile, stability and classification |
| `validation_issues.csv` | period-boundary, precedence and minimum-observation checks |
| `config/temporal_relationship_selection.json` (planned as `temporal_candidates.json`) | final candidate relationships and parameters for forecasting (decisions only, no data values) |

Network figures go to a git-ignored figures directory. The network describes estimated within-sample timing; its
edges are not causal claims.
