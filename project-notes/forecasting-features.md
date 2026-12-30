# Forecasting Feature Registry

**Proposed Version 1 specification — pending analysis-only coverage verification.** No model fitting or return outcome evaluation performed.

## Provenance of `source_hashes`

`source_hashes` in `config/forecasting_features.json` records the SHA-256 of the files used when the registry was
written. They identify the **original private research artifacts**, including licensed-data derivatives such as
`signal_schema.csv` and the unsanitized versions of the temporal configurations. They are kept as provenance. `signal_selection.json`
is unchanged and still matches its hash; the other files are absent or sanitized here and are not expected to match. No pipeline stage validates against them. The same applies to
`source_documents` and `source_document` entries in `config/` that point to `project-notes/exploratory_analysis.md/`:
those notes are private and are not distributed.

## 1. Methodology

Each observation represents one semiconductor subsector at a month-end. Use the existing point-in-time equal-weighted panel. Hyperscalers provide explanatory signals only. The original Retain decisions remain unchanged. A compact, economically comparable model is preferred to forced inclusion of every retained signal.

## 2. Core standalone signals and traditional controls

| Feature | Exact input | Applicable subsectors | Economic rationale |
|---|---|---|---|
| momentum_3m | Mean of company `total_return_usd_3m`, then train-only z | chip_design, memory, foundries, packaging_testing, equipment | Recent USD total return; conventional control. |
| earnings_yield | Mean of company `earnings_yield`, then train-only z | chip_design, memory, foundries, packaging_testing, equipment | Trailing earnings relative to price; missing P/E is not zero earnings. |
| revenue_growth | `ws__revenue_growth_yoy__z_ew` | chip_design, memory, foundries, packaging_testing, equipment | Realized revenue growth proxy for demand. |
| inventory_absorption | `ws__inventory_absorption_gap__z_ew` | chip_design, memory, foundries, packaging_testing, equipment | Revenue growth relative to inventory growth. |
| inventory_efficiency | −`ws__dio_days__z_ew` | chip_design, memory, foundries, equipment | Negative DIO z: higher means fewer days relative to history. |
| margin_change | `ws__gross_margin_change_yoy__z_ew` | chip_design, memory, foundries, packaging_testing, equipment | Changes in profitability, rather than margin levels. |
| capex_growth | `ws__capex_growth_yoy__z_ew` | memory, foundries, packaging_testing | Investment expansion, not physical capacity. |
| revenue_revision | `ws__revenue_revision_fq1__z_ew` | chip_design, memory, foundries, packaging_testing, equipment | Forward revenue expectation changes for the same target period. |

Use comparable individual signals rather than forced composites. Inventory absorption and DIO are distinct concepts, with DIO oriented so higher is faster turnover. Revenue growth/acceleration, margin level/change, and multiple expectation horizons are not all included simultaneously. CAPEX intensity, PP&E growth, expected growth, surprises and analyst dispersion remain research candidates. Dispersion was retained only for memory; it is not a common pooled feature. The conventional controls are a benchmarking exception to prior economic signal selection.

### Traditional control construction

The final schema does not have traditional controls. Use the company-level monthly_signals.csv columns verified in the earlier company signal schema. Confirm actual local header, eligibility and availability before implementation. Average equally across valid listed constituents at the forecast origin; require at least max(2, ceil(eligible listed constituents / 2)) valid companies. Exclude momentum windows flagged as crossing unpriced trading gaps; preserve missing earnings yield when P/E is unavailable or earnings are negative. Fit each control mean and sample SD on eligible training data, freeze and reuse in validation/testing. No future membership or price data. Twelve-month momentum and alternate valuation ratios are not primary controls.

## 3. Cross-subsector imbalances

Use the existing historical series-z transform of a retained raw spread. Each selected parent raw variant was retained and each series-z column exists. This keeps the scale construction consistent, including for packaging where the leg-standardized variant was not retained. All are prior-12-quarter series standardizations (minimum 8) from the existing pipeline. A positive series z means the gap is higher than its history, not necessarily a positive raw gap. No extra rolling transformation.

| Feature | Target | Source | Exact input |
|---|---|---|---|
| demand_transmission_gap | chip_design | end_market_demand | `xs__dt_end_market_to_chip_design__raw__series_z` |
| demand_transmission_gap | memory | end_market_demand | `xs__dt_end_market_to_memory__raw__series_z` |
| demand_transmission_gap | foundries | chip_design | `xs__dt_chip_design_to_foundries__raw__series_z` |
| demand_transmission_gap | packaging_testing | chip_design | `xs__dt_chip_design_to_packaging__raw__series_z` |
| demand_transmission_gap | equipment | manufacturing_combined | `xs__equip_dt_manufacturing_to_equipment__raw__series_z` |
| demand_inventory_gap | chip_design | end_market_demand | `xs__inv_gap_end_market_chip_design__raw__series_z` |
| demand_inventory_gap | memory | end_market_demand | `xs__inv_gap_end_market_memory__raw__series_z` |
| demand_inventory_gap | foundries | chip_design | `xs__inv_gap_chip_design_foundries__raw__series_z` |
| demand_capacity_gap | memory | end_market_demand | `xs__cap_gap_end_market_memory__raw__series_z` |
| demand_capacity_gap | foundries | chip_design | `xs__cap_gap_chip_design_foundries__raw__series_z` |

Demand transmission = source demand growth minus target revenue growth; for equipment use combined manufacturing CAPEX growth minus equipment revenue growth. Inventory gap = source demand growth minus target inventory growth. Capacity gap = source demand growth minus target PP&E growth. These are financial proxies, not measures of physical scarcity. Exact original formulas are preserved in JSON. Alternative standardized-leg variants, inventory-efficiency gaps, investment gaps, equipment expansion gaps and individual equipment customer gaps remain retained research candidates but are not extra primary columns.

## 4. Temporal features

Join the listed source row at the same forecast month-end, and verify the source availability cutoff. Do not shift automatically by the estimated economic lag. No future fundamental target or generated forecast is used.

| Feature | Source → target | Exact source input | Economic lag | Model |
|---|---|---|---|---|
| customer_capex_revision | memory → equipment | `ws__capex_revision_fy1__z_ew` | 1 month | model_3 |
| supplier_equipment_growth | equipment → memory | `ws__revenue_growth_yoy__z_ew` | 2 quarters | model_3 |
| customer_capex_acceleration | memory → equipment | `ws__capex_accel_yoy__z_ew` | 1 month | model_3_s11_extension |

S05 and S07 introduce direct source information not already present as identical columns in earlier models. Model 2 does contain related components and therefore redundancy must be checked on analysis data. S11 (few pairs, missing fiscal alignment robustness) is a prespecified extension, not discarded or a primary feature. Each temporal slope applies only to one receiving subsector, so it cannot borrow direct observations from the other four.

### All retained temporal decisions

| ID | Forecasting treatment |
|---|---|
| TR-W02 | Context only: hyperscalers have no forecast target; do not infer a new downstream relationship. |
| TR-W03 | Supports inventory_absorption; no duplicate. |
| TR-W04 | Supports revenue_revision; no duplicate. |
| TR-W05 | Supports inventory_absorption; no duplicate. |
| TR-W06 | Supports capex_growth; tentative accounting-related evidence. |
| TR-W08 | Supports inventory_efficiency (negative DIO); no duplicate. |
| TR-W11 | Context only: tentative revenue–PP&E gap omitted from compact shared core. |
| TR-W13 | Supports revenue_revision; no duplicate. |
| TR-S05 | Primary customer_capex_revision, equipment. |
| TR-S07 | Primary supplier_equipment_growth, memory. |
| TR-S11 | Prespecified extension customer_capex_acceleration, equipment. |

## 5. Applicability matrix

✓ means a source is required; — means structurally inapplicable.

| Feature | Chip design | Memory | Foundries | Packaging | Equipment |
|---|---|---|---|---|---|
| momentum_3m | ✓ | ✓ | ✓ | ✓ | ✓ |
| earnings_yield | ✓ | ✓ | ✓ | ✓ | ✓ |
| revenue_growth | ✓ | ✓ | ✓ | ✓ | ✓ |
| inventory_absorption | ✓ | ✓ | ✓ | ✓ | ✓ |
| inventory_efficiency | ✓ | ✓ | ✓ | — | ✓ |
| margin_change | ✓ | ✓ | ✓ | ✓ | ✓ |
| capex_growth | — | ✓ | ✓ | ✓ | — |
| revenue_revision | ✓ | ✓ | ✓ | ✓ | ✓ |
| demand_transmission_gap | ✓ | ✓ | ✓ | ✓ | ✓ |
| demand_inventory_gap | ✓ | ✓ | ✓ | — | — |
| demand_capacity_gap | — | ✓ | ✓ | — | — |
| customer_capex_revision | — | — | — | — | ✓ |
| supplier_equipment_growth | — | ✓ | — | — | — |
| customer_capex_acceleration | — | — | — | — | ✓ |

## 6. Nested model specifications

Naive 0.5 and Beta-Bernoulli baselines have no covariates. All logistic models have five subsector intercepts.

| Model | Slopes | New features |
|---|---:|---|
| traditional | 2 | momentum_3m, earnings_yield |
| model_1 | 8 | revenue_growth, inventory_absorption, inventory_efficiency, margin_change, capex_growth, revenue_revision |
| model_2 | 11 | demand_transmission_gap, demand_inventory_gap, demand_capacity_gap |
| model_3 | 13 | customer_capex_revision, supplier_equipment_growth |
| model_3_s11_extension | 14 | customer_capex_acceleration |

Model 3 has 13 slopes plus five intercepts, and the prespecified S11 extension has 14 slopes. Prior scales remain as defined in probabilistic-forecasting.md; use prior predictive checks because point-in-time z scales are not exactly identical.

## 7. Alignment and coverage gate

- Preserve upstream standardized WS and XS inputs; only fit additional scaling for the two conventional controls using the training window. No full-sample scaling.
- Respect financial availability, source freshness, original missing-quarter and staleness rules. No backward fill or substitute variants.
- Encode structural inapplicability as 0 only after scaling; keep applicability flags in audit outputs, not additional estimated coefficients (constant by subsector). Missing applicable inputs stay missing.
- Use complete eligible observations for model-specific estimates. Compare forecasts on common eligible subsector-month rows as well; distinguish real missingness from structural zero.
- Before fitting, use analysis-period data only to report coverage by year/subsector/feature, unique forecast dates, independent source releases, class counts, complete rows, common rows, active feature variance, collinearity, and availability. Proposed screening floor: 24 complete monthly observations per subsector on the common training cohort and both outcome classes. This is not an independent sample-size guarantee. If too sparse or rank deficient, stop and propose a smaller specification for approval.
- All forward training labels must mature before testing or the next validation origin. Do not inspect test outcomes or choose specifications from test coverage.
- The actual data values were not supplied; coverage and alignment have not been validated. The schema alone does not guarantee usable samples.

## 8. Retained signal audit

All 102 retained entries (70 company/subsector; 32 cross-subsector variants) retain their original research decisions. The following list explains whether they are mapped directly or remain outside the compact forecast specification. The chip-design FY1 revenue revision conflict remains resolved as Deprioritize.

| Subsector | Original retained signal | Forecast use |
|---|---|---|
| end_market_demand | `capex_accel_yoy` | Demand-driver context only; exposure via downstream gaps. |
| end_market_demand | `capex_growth_yoy` | Demand-driver context only; exposure via downstream gaps. |
| end_market_demand | `capex_intensity` | Demand-driver context only; exposure via downstream gaps. |
| end_market_demand | `capex_intensity_change_yoy` | Demand-driver context only; exposure via downstream gaps. |
| end_market_demand | `capex_revision_fq1` | Demand-driver context only; exposure via downstream gaps. |
| end_market_demand | `capex_revision_fy1` | Demand-driver context only; exposure via downstream gaps. |
| end_market_demand | `ppe_growth_yoy` | Demand-driver context only; exposure via downstream gaps. |
| end_market_demand | `revenue_growth_yoy` | Demand-driver context only; exposure via downstream gaps. |
| end_market_demand | `revenue_revision_fq1` | Demand-driver context only; exposure via downstream gaps. |
| chip_design | `dio_days` | inventory_efficiency |
| chip_design | `expected_revenue_growth_yoy_fq1` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| chip_design | `gross_margin` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| chip_design | `gross_margin_change_yoy` | margin_change |
| chip_design | `inventory_absorption_gap` | inventory_absorption |
| chip_design | `inventory_growth_yoy` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| chip_design | `revenue_accel_yoy` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| chip_design | `revenue_growth_yoy` | revenue_growth |
| chip_design | `revenue_revision_fq1` | revenue_revision |
| chip_design | `revenue_surprise` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| memory | `capex_accel_yoy` | customer_capex_acceleration |
| memory | `capex_growth_yoy` | capex_growth |
| memory | `capex_intensity` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| memory | `capex_revision_fy1` | customer_capex_revision |
| memory | `cogs_growth_yoy` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| memory | `cogs_inventory_growth_gap` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| memory | `dio_days` | inventory_efficiency |
| memory | `gross_margin` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| memory | `gross_margin_change_yoy` | margin_change |
| memory | `inventory_absorption_gap` | inventory_absorption |
| memory | `inventory_growth_yoy` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| memory | `ppe_growth_yoy` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| memory | `revenue_accel_yoy` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| memory | `revenue_dispersion_fq1` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| memory | `revenue_growth_yoy` | revenue_growth |
| memory | `revenue_ppe_growth_gap` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| memory | `revenue_revision_fq1` | revenue_revision |
| foundries | `capex_accel_yoy` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| foundries | `capex_growth_yoy` | capex_growth |
| foundries | `capex_intensity` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| foundries | `capex_revision_fy1` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| foundries | `dio_days` | inventory_efficiency |
| foundries | `gross_margin` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| foundries | `gross_margin_change_yoy` | margin_change |
| foundries | `inventory_absorption_gap` | inventory_absorption |
| foundries | `ppe_growth_yoy` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| foundries | `revenue_growth_yoy` | revenue_growth |
| foundries | `revenue_ppe_growth_gap` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| foundries | `revenue_revision_fq1` | revenue_revision |
| packaging_testing | `capex_growth_yoy` | capex_growth |
| packaging_testing | `capex_intensity` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| packaging_testing | `capex_revision_fy1` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| packaging_testing | `gross_margin` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| packaging_testing | `gross_margin_change_yoy` | margin_change |
| packaging_testing | `inventory_absorption_gap` | inventory_absorption |
| packaging_testing | `ppe_growth_yoy` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| packaging_testing | `revenue_accel_yoy` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| packaging_testing | `revenue_growth_yoy` | revenue_growth |
| packaging_testing | `revenue_ppe_growth_gap` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| packaging_testing | `revenue_revision_fq1` | revenue_revision |
| equipment | `dio_days` | inventory_efficiency |
| equipment | `expected_revenue_growth_yoy_fq1` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| equipment | `gross_margin` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| equipment | `gross_margin_change_yoy` | margin_change |
| equipment | `inventory_absorption_gap` | inventory_absorption |
| equipment | `inventory_growth_yoy` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| equipment | `revenue_accel_yoy` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| equipment | `revenue_growth_yoy` | revenue_growth; supplier_equipment_growth |
| equipment | `revenue_revision_fq1` | revenue_revision |
| equipment | `revenue_revision_fy1` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| equipment | `revenue_surprise` | Not in compact primary set; related, specialized or alternate horizon signal remains available for research. |
| foundries | `cap_gap_chip_design_foundries__raw` | demand_capacity_gap |
| foundries | `cap_gap_chip_design_foundries__standardized` | Alternative variant or related imbalance channel; not in compact primary set. |
| memory | `cap_gap_end_market_memory__raw` | demand_capacity_gap |
| memory | `cap_gap_end_market_memory__standardized` | Alternative variant or related imbalance channel; not in compact primary set. |
| foundries | `dt_chip_design_to_foundries__raw` | demand_transmission_gap |
| foundries | `dt_chip_design_to_foundries__standardized` | Alternative variant or related imbalance channel; not in compact primary set. |
| packaging_testing | `dt_chip_design_to_packaging__raw` | demand_transmission_gap |
| chip_design | `dt_end_market_to_chip_design__raw` | demand_transmission_gap |
| chip_design | `dt_end_market_to_chip_design__standardized` | Alternative variant or related imbalance channel; not in compact primary set. |
| memory | `dt_end_market_to_memory__raw` | demand_transmission_gap |
| memory | `dt_end_market_to_memory__standardized` | Alternative variant or related imbalance channel; not in compact primary set. |
| equipment | `equip_dt_foundries_to_equipment__raw` | Alternative variant or related imbalance channel; not in compact primary set. |
| equipment | `equip_dt_foundries_to_equipment__standardized` | Alternative variant or related imbalance channel; not in compact primary set. |
| equipment | `equip_dt_manufacturing_to_equipment__raw` | demand_transmission_gap |
| equipment | `equip_dt_manufacturing_to_equipment__standardized` | Alternative variant or related imbalance channel; not in compact primary set. |
| equipment | `equip_dt_memory_to_equipment__raw` | Alternative variant or related imbalance channel; not in compact primary set. |
| foundries | `expansion_gap_equipment_foundries__raw` | Alternative variant or related imbalance channel; not in compact primary set. |
| memory | `expansion_gap_equipment_memory__raw` | Alternative variant or related imbalance channel; not in compact primary set. |
| memory | `expansion_gap_equipment_memory__standardized` | Alternative variant or related imbalance channel; not in compact primary set. |
| foundries | `inv_eff_gap_chip_design_foundries__standardized` | Alternative variant or related imbalance channel; not in compact primary set. |
| chip_design | `inv_eff_gap_end_market_chip_design__standardized` | Alternative variant or related imbalance channel; not in compact primary set. |
| memory | `inv_eff_gap_end_market_memory__standardized` | Alternative variant or related imbalance channel; not in compact primary set. |
| foundries | `inv_gap_chip_design_foundries__raw` | demand_inventory_gap |
| foundries | `inv_gap_chip_design_foundries__standardized` | Alternative variant or related imbalance channel; not in compact primary set. |
| chip_design | `inv_gap_end_market_chip_design__raw` | demand_inventory_gap |
| chip_design | `inv_gap_end_market_chip_design__standardized` | Alternative variant or related imbalance channel; not in compact primary set. |
| memory | `inv_gap_end_market_memory__raw` | demand_inventory_gap |
| memory | `inv_gap_end_market_memory__standardized` | Alternative variant or related imbalance channel; not in compact primary set. |
| foundries | `invest_gap_chip_design_foundries__raw` | Alternative variant or related imbalance channel; not in compact primary set. |
| foundries | `invest_gap_chip_design_foundries__standardized` | Alternative variant or related imbalance channel; not in compact primary set. |
| memory | `invest_gap_end_market_memory__raw` | Alternative variant or related imbalance channel; not in compact primary set. |
| memory | `invest_gap_end_market_memory__standardized` | Alternative variant or related imbalance channel; not in compact primary set. |
