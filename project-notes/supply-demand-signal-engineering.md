# Supply-Demand Signal Engineering

## 1. Company-Level Signals

### Notation

- $t$: Current fiscal quarter
- $m$: Current monthly observation date
- $T$: Target fiscal period of an analyst forecast
- $X_t$: Value of a financial metric in quarter $t$
- $g_t$: Growth rate of a financial metric
- $P_m$: Stock price at month-end
- $E_{m,T}$: Consensus estimate observed at month $m$ for period $T$
- $\mu$: Mean
- $\sigma$: Standard deviation
- $L$: Historical lookback window

Company subscripts are omitted for simplicity. All signals are calculated
independently for each applicable company.

### 1.1 Growth and Acceleration

Growth signals measure changes in economic activity, while acceleration
signals capture whether those changes are strengthening or weakening.

#### Fundamental Growth and Acceleration

| Signal | Formula | Rationale |
| --- | --- | --- |
| QoQ Growth | $g_t^{QoQ} = \frac{X_t}{X_{t-1}}-1$ | Measures short-term changes in economic activity. |
| YoY Growth | $g_t^{YoY} = \frac{X_t}{X_{t-4}}-1$ | Measures annual growth while partially controlling for seasonality. |
| QoQ Acceleration | $A_t^{QoQ} = g_t^{QoQ}-g_{t-1}^{QoQ}$ | Measures whether short-term growth is strengthening or weakening. |
| YoY Acceleration | $A_t^{YoY} = g_t^{YoY}-g_{t-1}^{YoY}$ | Measures changes in the annual growth trajectory. |

Apply these calculations to the following variables:

| Variable | Data Column | Economic Interpretation |
| --- | --- | --- |
| Revenue | `revenue_usd` | Realized demand and business expansion. |
| COGS | `cogs_usd` | Cost of producing and selling goods. |
| Inventory | `inventory_usd` | Accumulation of inventory throughout the production cycle. |
| CAPEX | `capex_period_usd` | Investment in future production capacity and infrastructure. |
| PP&E | `ppe_net_usd` | Existing net productive asset base. |

#### Market Momentum

| Signal | Formula | Rationale |
| --- | --- | --- |
| 3-Month Price Return | $R_m^{3M}=\frac{P_m}{P_{m-3}}-1$ | Measures short-term stock price momentum. |
| 12-Month Price Return | $R_m^{12M}=\frac{P_m}{P_{m-12}}-1$ | Measures longer-term stock price momentum. |
| Cumulative Total Return | $R_{a:b}=\prod_{d=a}^{b}(1+r_d)-1$ | Measures cumulative investment performance, incorporating dividends through daily total returns. |

Use cumulative USD total returns over the corresponding historical
windows as the primary market momentum signals.

Market momentum is treated as a control or benchmark rather than a
direct fundamental supply-demand signal.


### 1.2 Inventory Dynamics

Inventory dynamics measure the relationship between inventory accumulation,
realized demand, and the rate at which inventory is absorbed.

#### Notation

$$
\overline{Inv}_t=\frac{Inv_t+Inv_{t-1}}{2}
$$

Where $\overline{Inv}_t$ represents average inventory during quarter $t$,
and $D_t$ represents the number of days in the reporting period.

| Signal | Formula | Rationale |
| --- | --- | --- |
| Inventory YoY Growth | $g_t^{Inv}=\frac{Inv_t}{Inv_{t-4}}-1$ | Measures the rate of inventory accumulation. |
| Inventory Absorption Gap | $S_t^{Absorption}=g_t^{Revenue}-g_t^{Inv}$ | Measures whether revenue growth is outpacing inventory growth. |
| COGS-Inventory Growth Gap | $S_t^{COGS}=g_t^{COGS}-g_t^{Inv}$ | Compares inventory consumption and accumulation using cost-based measures. |
| Inventory Turnover | $IT_t=\frac{COGS_t}{\overline{Inv}_t}$ | Measures how many times average inventory is consumed through COGS during the period. |
| Days Inventory Outstanding (DIO) | $DIO_t=\frac{\overline{Inv}_t}{COGS_t}\times D_t$ | Estimates how many days of inventory the company holds relative to its cost of sales. |
| QoQ DIO Change | $\Delta DIO_t^{QoQ}=DIO_t-DIO_{t-1}$ | Measures short-term changes in inventory absorption efficiency. |
| YoY DIO Change | $\Delta DIO_t^{YoY}=DIO_t-DIO_{t-4}$ | Measures annual changes in inventory absorption efficiency. |

#### Interpretation

- Positive inventory absorption gaps may indicate improving demand
  relative to inventory accumulation.
- Negative inventory absorption gaps may indicate excess inventory
  accumulation.
- Increasing inventory turnover indicates faster inventory absorption.
- Increasing DIO indicates slower inventory absorption.

Inventory accumulation can also reflect preparation for future demand
or changes in production strategy, rather than oversupply alone.


### 1.3 Profitability

Profitability signals help capture changes in pricing power, production
costs, operating efficiency, and supply-demand conditions.

| Signal | Formula | Rationale |
| --- | --- | --- |
| Gross Profit | $GP_t=Revenue_t-COGS_t$ | Measures profit remaining after direct costs of goods sold. |
| Gross Margin | $GM_t=\frac{GP_t}{Revenue_t}$ | Measures the proportion of revenue retained after COGS. |
| QoQ Gross Margin Expansion | $\Delta GM_t^{QoQ}=GM_t-GM_{t-1}$ | Measures near-term improvements or deterioration in profitability. |
| YoY Gross Margin Expansion | $\Delta GM_t^{YoY}=GM_t-GM_{t-4}$ | Measures annual changes in profitability while partially controlling for seasonality. |
| Gross Margin Acceleration | $A_t^{GM}=\Delta GM_t^{YoY}-\Delta GM_{t-1}^{YoY}$ | Measures whether margin improvement is accelerating or decelerating. |

#### Interpretation

- Expanding gross margins may indicate stronger pricing power,
  favorable supply-demand conditions, or improved capacity utilization.
- Contracting gross margins may indicate pricing pressure, rising costs,
  unfavorable product mix, or excess production capacity.

Gross margin differences are expressed in percentage points when
gross margins are represented as percentages.


### 1.4 Capacity Investment

Capacity investment signals measure how companies are investing in
infrastructure and future production capacity relative to their
existing operations.

Use `capex_period_usd` rather than cumulative fiscal-year-to-date CAPEX.

| Signal | Formula | Rationale |
| --- | --- | --- |
| CAPEX QoQ Growth | $g_t^{CAPEX,QoQ}=\frac{CAPEX_t}{CAPEX_{t-1}}-1$ | Measures short-term changes in investment expenditure. |
| CAPEX YoY Growth | $g_t^{CAPEX,YoY}=\frac{CAPEX_t}{CAPEX_{t-4}}-1$ | Measures annual expansion or contraction in investment expenditure. |
| CAPEX Acceleration | $A_t^{CAPEX}=g_t^{CAPEX,YoY}-g_{t-1}^{CAPEX,YoY}$ | Measures whether investment growth is strengthening or weakening. |
| CAPEX Intensity | $CI_t=\frac{CAPEX_t}{Revenue_t}$ | Measures investment expenditure relative to the scale of business activity. |
| CAPEX Intensity Change | $\Delta CI_t=CI_t-CI_{t-4}$ | Measures changes in capital investment intensity. |
| PP&E YoY Growth | $g_t^{PPE}=\frac{PPE_t}{PPE_{t-4}}-1$ | Provides a financial proxy for expansion in the company's existing productive asset base. |
| CAPEX-to-PP&E | $S_t^{Investment}=\frac{CAPEX_t}{PPE_{t-1}}$ | Measures new investment relative to the existing asset base. |
| Revenue-PP&E Growth Gap | $S_t^{Capacity}=g_t^{Revenue}-g_t^{PPE}$ | Measures whether realized revenue growth is outpacing growth in the productive asset base. |

#### Interpretation

- CAPEX represents investment in future capacity and infrastructure.
- PP&E represents the existing net fixed asset base.
- Rising CAPEX may indicate anticipated demand growth and future
  capacity expansion.
- Revenue growth exceeding PP&E growth may indicate improving asset
  productivity or potential capacity pressure.

CAPEX and PP&E are financial proxies rather than direct measurements
of physical manufacturing capacity.


### 1.5 Market Expectations

Market expectation signals capture forward-looking analyst assessments,
changes in anticipated performance, and differences between expected
and realized company performance.

#### Consensus Revisions

$$
Revision_{m,T}^{X}
=
\frac{E_{m,T}^{X}-E_{m-1,T}^{X}}
{|E_{m-1,T}^{X}|}
$$

Where both consensus estimates refer to the same target fiscal period $T$.

| Signal | Formula | Rationale |
| --- | --- | --- |
| Revenue Consensus Revision | $Revision_{m,T}^{Revenue}$ | Measures changes in expected future demand and sales. |
| EPS Consensus Revision | $Revision_{m,T}^{EPS}$ | Measures changes in expected future profitability. |
| CAPEX Consensus Revision | $Revision_{m,T}^{CAPEX}$ | Measures changes in anticipated infrastructure and production investment. |

Calculate consensus revisions across the following forecast horizons:

- FQ1: First forward fiscal quarter
- FQ2: Second forward fiscal quarter
- FY1: First forward fiscal year

A revision must compare estimates for the same target period, even
if the relative forecast horizon changes between observations.

#### Expected Growth

| Signal | Formula | Rationale |
| --- | --- | --- |
| Expected Quarterly Revenue YoY Growth | $g_{m,T}^{ExpectedRevenue}=\frac{E_{m,T}^{Revenue}}{Revenue_{T-4}^{Actual}}-1$ | Measures anticipated annual revenue growth for a future fiscal quarter. |
| Expected Annual Revenue Growth | $g_{m,T}^{ExpectedAnnual}=\frac{E_{m,T}^{Revenue}}{Revenue_{T-1}^{AnnualActual}}-1$ | Measures anticipated annual revenue growth for a future fiscal year. |
| Revenue Growth Expectation Gap | $S_m^{Expectations}=g_m^{ExpectedRevenue}-g_m^{RealizedRevenue}$ | Measures whether analysts expect revenue growth to strengthen or weaken relative to recently realized growth. |

Expected growth calculations require comparable accounting definitions,
currencies, and reporting periods. Historical actuals used in the
denominator must already be available at observation date $m$.

#### Earnings and Revenue Surprises

$$
Surprise_T^X=
\frac{Actual_T^X-E_{last,T}^X}
{|E_{last,T}^X|}
$$

Where $E_{last,T}^X$ is the latest available consensus estimate before
the announcement of the actual value for target period $T$.

| Signal | Formula | Rationale |
| --- | --- | --- |
| Revenue Surprise | $Surprise_T^{Revenue}$ | Measures whether realized sales exceeded or fell below market expectations. |
| EPS Surprise | $Surprise_T^{EPS}$ | Measures whether realized profitability exceeded or fell below market expectations. |

#### Interpretation

- Positive consensus revisions indicate improving analyst expectations.
- Negative consensus revisions indicate deteriorating analyst expectations.
- Positive surprises indicate realized performance exceeded consensus.
- Negative surprises indicate realized performance fell below consensus.

Because historical consensus estimates are collected monthly, surprises
are measured relative to the latest available pre-announcement monthly
consensus, not necessarily the final consensus before the announcement.


### 1.6 Analyst Uncertainty

Analyst uncertainty signals measure disagreement across analyst forecasts
and changes in the degree of consensus surrounding future performance.

#### Relative Analyst Dispersion

$$
Dispersion_{m,T}^{X}
=
\frac{\sigma_{m,T}^{X}}{|\mu_{m,T}^{X}|}
$$

Where $\sigma$ is the standard deviation of analyst estimates and $\mu$
is the consensus mean for the same metric and target fiscal period.

| Signal | Formula | Rationale |
| --- | --- | --- |
| Relative Revenue Dispersion | $D_{m,T}^{Revenue}=\frac{\sigma_{m,T}^{Revenue}}{|\mu_{m,T}^{Revenue}|}$ | Measures relative analyst disagreement regarding future revenue. |
| Relative EPS Dispersion | $D_{m,T}^{EPS}=\frac{\sigma_{m,T}^{EPS}}{|\mu_{m,T}^{EPS}|}$ | Measures relative analyst disagreement regarding future profitability. |
| Revenue Dispersion Change | $\Delta D_{m,T}^{Revenue}=D_{m,T}^{Revenue}-D_{m-1,T}^{Revenue}$ | Measures whether disagreement regarding future revenue is increasing or decreasing. |
| EPS Dispersion Change | $\Delta D_{m,T}^{EPS}=D_{m,T}^{EPS}-D_{m-1,T}^{EPS}$ | Measures whether disagreement regarding future profitability is increasing or decreasing. |
| Revenue Analyst Coverage | $N_{m,T}^{Revenue}$ | Measures the number of analysts contributing to revenue consensus. |
| EPS Analyst Coverage | $N_{m,T}^{EPS}$ | Measures the number of analysts contributing to EPS consensus. |

#### Interpretation

- Higher relative dispersion indicates greater disagreement among analysts.
- Increasing dispersion may indicate growing uncertainty about future performance.
- Decreasing dispersion indicates improving agreement among analysts.

Analyst coverage is primarily used as an indicator of consensus
reliability rather than a direct supply-demand signal.

Dispersion is not considered meaningful when fewer than two analysts
contribute estimates. Analyst disagreement is not equivalent to the
true variance of future realized performance.


### 1.7 Valuation

Valuation signals measure how the market prices company fundamentals
and whether favorable or unfavorable economic conditions may already
be reflected in stock prices.

| Signal | Formula | Rationale |
| --- | --- | --- |
| Historical P/E | $PE_m=\frac{Price_m}{TrailingEPS_m}$ | Measures the price investors pay per unit of trailing earnings. |
| Earnings Yield | $EY_m=\frac{1}{PE_m}$ | Expresses trailing earnings relative to the company's stock price. |
| Historical Relative P/E | $RelativePE_m=\frac{PE_m}{Median(PE_{m-L},\ldots,PE_{m-1})}$ | Measures whether the company is valued above or below its own historical median. |
| P/E Z-Score | $z_m^{PE}=\frac{PE_m-\mu_{m-1}^{PE}}{\sigma_{m-1}^{PE}}$ | Measures how unusual the company's valuation is relative to its historical distribution. |
| Sales Yield (Optional) | $SY_m=\frac{Revenue_m^{TTM}}{MarketCap_m}$ | Measures trailing twelve-month revenue relative to company market capitalization. |

#### Interpretation

- Higher relative P/E indicates a valuation premium relative to the
  company's own history.
- Lower relative P/E indicates a valuation discount relative to its
  historical valuation.
- Higher earnings yield indicates more trailing earnings per unit
  of market value.

Valuation signals are treated as control variables rather than direct
measurements of supply-demand conditions.

## 2. Within-Subsector Signals

Within-subsector signals aggregate company-level metrics and signals into
representative time series for each of the six semiconductor subsectors:

- End-market demand
- Chip design
- Memory
- Foundries
- Packaging & testing
- Semiconductor manufacturing equipment

The objective is to measure the economic conditions of each subsector
independently and construct consistent inputs for the cross-subsector
signals defined in Section 3.

Company-level exploratory analysis is already organized by subsector.
This section therefore focuses on aggregation methodology and validation,
rather than repeating the company-level exploratory analysis.

### 2.1 Aggregation Methodology

#### Notation

- $A$: Semiconductor subsector
- $i$: Company belonging to subsector $A$
- $t$: Common calendar-quarter observation date
- $m$: Common monthly observation date
- $X_{i,t}$: Financial metric for company $i$ available at observation date $t$
- $s_{i,t}$: Company-level signal
- $C_{A,t}$: Eligible constituents of subsector $A$ at observation date $t$
- $V_{A,t}^{X}$: Eligible constituents with valid observations for metric $X$
- $n_{A,t}^{X}=|V_{A,t}^{X}|$: Number of valid constituents

All constituent observations must be available as of the common observation
date. Company fiscal periods need not end on the same date, but their
reporting periods and observation dates must be comparable.

#### Aggregate Monetary Values

For additive financial metrics, sum the valid company-level monetary
values within each subsector.

$$
X_{A,t}=\sum_{i\in V_{A,t}^{X}} X_{i,t}
$$

This methodology is used for revenue, COGS, inventory, CAPEX, PP&E,
and gross profit. All inputs must use consistent currency and accounting
definitions.

Quarterly flow metrics (revenue, COGS, gross profit, and CAPEX) should
represent individual fiscal quarters rather than cumulative year-to-date
values. Inventory and PP&E are balance-sheet stocks, not quarterly flows.

Aggregation is not intended to estimate the full size of the global
semiconductor industry. It represents the selected company universe.

#### Aggregate Growth and Acceleration

For each comparison horizon $h$ (one quarter for QoQ or four quarters
for YoY), use the matched constituent set:

$$
M_{A,t,h}^{X}=V_{A,t}^{X}\cap V_{A,t-h}^{X}
$$

$$
g_{A,t,h}^{X}
=
\frac{\sum_{i\in M_{A,t,h}^{X}}X_{i,t}}
{\sum_{i\in M_{A,t,h}^{X}}X_{i,t-h}}-1
$$

Each matched company must have comparable underlying fiscal periods
separated by the intended horizon. Repeated stale reports do not
constitute new quarterly observations.

Growth of aggregated monetary values captures changes in economic
activity and naturally gives greater influence to companies with larger
prior-period monetary values. It is not the same as the unweighted
average of company-level growth rates.

$$
a_{A,t,h}^{X}=g_{A,t,h}^{X}-g_{A,t-1,h}^{X}
$$

When calculating acceleration, use a common constituent set across both
growth comparisons where feasible. Otherwise, flag changes in composition
and exclude materially distorted observations from downstream analysis.

YoY growth is the primary measure for cross-subsector comparisons,
consistent with Section 3. QoQ growth remains available for shorter-term
analysis.

#### Aggregate Financial Ratios

For ratios that represent an economic relationship between additive
financial quantities, aggregate the numerator and denominator separately
using the same valid constituents.

$$
Ratio_{A,t}
=
\frac{\sum_{i\in V_{A,t}^{Ratio}}Numerator_{i,t}}
{\sum_{i\in V_{A,t}^{Ratio}}Denominator_{i,t}}
$$

This approach measures the ratio for the observed subsector as a whole,
rather than the ratio of a typical company. For example, subsector
gross margin is equivalent to a revenue-weighted average of company
gross margins when revenues are positive.

For changes in aggregate ratios, use comparable constituents across
the relevant observation dates.

#### Equal-Weighted Company Signals

For company-level signals that do not have directly additive numerators
and denominators, use an equal-weighted average across valid constituents:

$$
\overline{s}_{A,t}
=
\frac{1}{n_{A,t}^{s}}
\sum_{i\in V_{A,t}^{s}}s_{i,t}
$$

This is appropriate for percentage consensus revisions, relative analyst
dispersion, earnings surprises, and relative valuation signals.

The equal-weighted average describes the typical constituent's signal
rather than the total monetary exposure of the subsector.

#### Alternative Aggregation and Breadth

Use the following as supplementary measures or robustness checks when
they add information:

| Method | Formula | Economic Interpretation |
| --- | --- | --- |
| Median | $Median_{i\in V_{A,t}^{s}}(s_{i,t})$ | Typical constituent signal, less sensitive to extreme observations. |
| Positive Breadth | $B_{A,t}^{s}=\frac{1}{n_{A,t}^{s}}\sum_{i\in V_{A,t}^{s}}\mathbf{1}(s_{i,t}>0)$ | Proportion of valid companies exhibiting positive signal values. |
| Cross-Company Dispersion | $\sigma_{A,t}^{s}=\sqrt{\frac{1}{n_{A,t}^{s}-1}\sum_{i\in V_{A,t}^{s}}(s_{i,t}-\overline{s}_{A,t})^2}$ | Degree of disagreement or heterogeneity among companies. |

Breadth is used for signed signals such as growth, acceleration,
margin expansion, and consensus revisions. Cross-company dispersion
requires at least two valid constituents.

These supplementary measures are diagnostic, not mandatory additional
signals for every company-level variable. Avoid generating redundant
variants without a distinct economic rationale.

### 2.2 Signal-Specific Aggregation Rules

Apply the methodology in Section 2.1 to the existing company-level
signals. The objective is to preserve the economic meaning of each
signal, rather than apply one universal averaging rule.

#### Growth and Acceleration

| Signal | Aggregation Rule |
| --- | --- |
| Revenue, COGS, Inventory, CAPEX, and PP&E | Sum comparable USD values across valid constituents. |
| QoQ and YoY Growth | Calculate growth from matched aggregate monetary values. |
| QoQ and YoY Acceleration | Calculate changes in aggregate growth using comparable constituent coverage. |
| Market Momentum | Equal-weight company-level cumulative USD total returns over the same observation window. Treat as a control rather than a direct supply-demand signal. |

The market momentum aggregation represents an average constituent return,
not a simulated or rebalanced subsector portfolio return.

#### Inventory Dynamics

| Signal | Aggregation Rule |
| --- | --- |
| Inventory YoY Growth | Calculate matched aggregate inventory growth. |
| Inventory Absorption Gap | Calculate aggregate revenue YoY growth minus aggregate inventory YoY growth. |
| COGS-Inventory Growth Gap | Calculate aggregate COGS YoY growth minus aggregate inventory YoY growth. |
| Inventory Turnover | Divide aggregate quarterly COGS by aggregate average inventory. |
| Days Inventory Outstanding | Calculate the ratio of aggregate average inventory to daily aggregate COGS. |
| QoQ / YoY DIO Change | Calculate changes in aggregated DIO using comparable constituent coverage. |

$$
IT_{A,t}
=
\frac{\sum_i COGS_{i,t}}
{\sum_i \overline{Inv}_{i,t}}
$$

$$
DIO_{A,t}
=
\frac{\sum_i \overline{Inv}_{i,t}}
{\sum_i COGS_{i,t}/D_{i,t}}
$$

Where $D_{i,t}$ is the number of days in each company's reporting period.
Use only companies with valid COGS, current and preceding inventory,
and reporting period length. The turnover ratio is meaningful only for
comparable quarterly reporting durations.

For companies with equal reporting durations, the DIO formula is
equivalent to multiplying the aggregate inventory-to-COGS ratio by
the common number of reporting days.

For growth gaps, use a common valid constituent set across both metrics
and comparison periods. Do not calculate inventory-based signals where
inventory is missing or economically inappropriate.

#### Profitability

| Signal | Aggregation Rule |
| --- | --- |
| Gross Profit | Sum company gross profit across valid constituents. |
| Gross Margin | Divide aggregate gross profit by aggregate revenue. |
| QoQ / YoY Gross Margin Expansion | Calculate changes in aggregate gross margin. |
| Gross Margin Acceleration | Calculate the change in aggregate YoY gross margin expansion. |

$$
GM_{A,t}=\frac{\sum_i GP_{i,t}}{\sum_i Revenue_{i,t}}
$$

All terms in the ratio and its historical changes must use comparable
constituent coverage.

#### Capacity Investment

| Signal | Aggregation Rule |
| --- | --- |
| CAPEX Growth and Acceleration | Calculate growth and acceleration of matched aggregate quarterly CAPEX. |
| CAPEX Intensity | Divide aggregate quarterly CAPEX by aggregate revenue. |
| CAPEX Intensity Change | Calculate YoY change in aggregate CAPEX intensity. |
| PP&E YoY Growth | Calculate matched aggregate net PP&E growth. |
| CAPEX-to-PP&E | Divide aggregate quarterly CAPEX by aggregate prior-quarter net PP&E. |
| Revenue-PP&E Growth Gap | Subtract aggregate PP&E YoY growth from aggregate revenue YoY growth using a common constituent set. |

$$
CI_{A,t}
=
\frac{\sum_i CAPEX_{i,t}}{\sum_i Revenue_{i,t}}
$$

$$
S_{A,t}^{Investment}
=
\frac{\sum_i CAPEX_{i,t}}{\sum_i PPE_{i,t-1}}
$$

Use the existing quarter-specific CAPEX field, `capex_period_usd`.
CAPEX and PP&E remain financial proxies for investment and productive
assets, not direct measures of semiconductor production capacity.

#### Market Expectations

| Signal | Aggregation Rule |
| --- | --- |
| Revenue / EPS / CAPEX Consensus Revisions | Equal-weight valid company-level revisions within each forecast horizon. |
| Expected Quarterly / Annual Revenue Growth | Equal-weight company-level expected growth within the same forecast horizon. |
| Revenue Growth Expectation Gap | Equal-weight company-level expectation gaps, each calculated relative to the same company's realized growth. |
| Revenue / EPS Surprises | Equal-weight company-level surprises available by the observation date. |

Do not sum raw EPS forecasts or EPS surprises across companies, since
shares outstanding and per-share units differ.

FQ1, FQ2, and FY1 must remain separate. Company-level revisions must
compare estimates for the same target fiscal period, as specified
in Section 1.5. The same relative horizon across companies may refer
to different fiscal period end dates; aggregated signals therefore
represent comparable forward horizons, not a single shared target date.

For surprises, retain the latest available surprise per constituent
only until the next relevant earnings event or the configured freshness
limit. Flag observations with no new reporting activity rather than
interpreting a carried-forward surprise as a new event.

#### Analyst Uncertainty

| Signal | Aggregation Rule |
| --- | --- |
| Relative Revenue / EPS Dispersion | Equal-weight valid company-level relative dispersions within each forecast horizon. |
| Revenue / EPS Dispersion Change | Equal-weight valid company-level dispersion changes for matched forecast targets. |
| Revenue / EPS Analyst Coverage | Record average analyst count and constituent coverage as reliability diagnostics. |

Company-level dispersion requires at least two contributing analysts
and a valid consensus denominator. Summing analyst counts does not
measure the number of distinct analysts covering the subsector because
an analyst may cover multiple constituents.

#### Valuation

| Signal | Aggregation Rule |
| --- | --- |
| Historical P/E | Median of valid positive company-level P/E ratios. |
| Earnings Yield | Equal-weight valid company-level earnings yields; apply a consistent earnings eligibility rule. |
| Historical Relative P/E | Equal-weight valid company-level relative P/E ratios. |
| P/E Z-Score | Equal-weight valid company-level historical P/E z-scores. |
| Sales Yield (Optional) | Ratio of aggregate point-in-time TTM revenue to aggregate market capitalization, if compatible data are available. |

The median P/E is a typical-company valuation measure, not the P/E of
an aggregate portfolio. Valuation and momentum signals are retained
as controls rather than interpreted as direct measures of supply-demand
conditions.

#### Application Across Subsectors

Apply these rules consistently across all six subsectors using the
signals retained or required as dependencies following company-level
exploratory analysis.

Use economically relevant segment-level metrics only when they exist
in the processed data and have consistent definitions and coverage.
Otherwise, use the documented company-wide financial proxies. Do
not infer missing segment quantities or assume consolidated CAPEX
represents spending exclusively within the assigned subsector.

A company or business segment must not be counted twice in combined
manufacturing CAPEX or other cross-subsector aggregates.

### 2.3 Constituent Coverage and Validation

#### Constituent Coverage

Track the number and proportion of eligible companies contributing to
each aggregated metric or signal.

$$
Coverage_{A,t}^{X}
=
\frac{|V_{A,t}^{X}|}{|C_{A,t}|}
$$

For growth and ratio changes, compute coverage over the corresponding
matched constituent set. Also record the number of selected companies
that are not yet eligible or observable at each date.

As an initial implementation rule, require at least two valid companies
and at least two-thirds coverage of the eligible constituents for each
aggregate signal. If fewer than two companies are eligible, return a
missing aggregate and retain the individual company signal separately.
This threshold is a proposed baseline and should be checked against
historical coverage during the analysis period before being frozen
for the testing period.

Do not include a company in coverage denominators before it has entered
the observable universe. An historically fixed research universe may
still have survivorship and ex-post selection bias; document this
limitation rather than assuming it is eliminated by coverage rules.

#### Aggregation Diagnostics

For each aggregate signal, retain:

- Observation date and subsector.
- Signal name, aggregation method, and underlying metric definitions.
- Eligible and contributing constituent counts and identities.
- Matched constituent coverage for growth or historical comparisons.
- Constituent reporting dates and reporting ages for fundamental signals.
- Missing-data and insufficient-coverage flags.
- Largest constituent contribution to additive monetary metrics,
  where meaningful.

For nonnegative monetary metrics, constituent dominance can be measured
using:

$$
Dominance_{A,t}^{X}
=
\max_{i\in V_{A,t}^{X}}\frac{X_{i,t}}{\sum_{j\in V_{A,t}^{X}}X_{j,t}}
$$

High dominance is not necessarily a defect: large companies can genuinely
account for most of the observed economic activity. Flag dominance and
compare against equal-weighted or median company-level signals when
assessing whether the aggregate represents broad subsector conditions.

#### Validation

Perform a lightweight validation of the aggregated dataset:

- Reconcile monetary sums and ratios against their constituent inputs.
- Verify growth and acceleration formulas on matched historical periods.
- Inspect missingness, constituent changes, reporting freshness, and
  extreme observations.
- Check that large changes reflect underlying company activity rather
  than missing data, fiscal-period mismatches, or changes in coverage.
- Verify that no future financial releases or consensus estimates enter
  historical observations.
- Confirm that signals required by Section 3 are produced consistently.
- Compare any existing cross-subsector aggregation inputs against these
  finalized rules; recalculate only affected cross-subsector signals
  if the prior methodology differs.

A separate exploratory report for each subsector is not required.
Document aggregation diagnostics and any material exceptions in a
consolidated validation summary, referring to the existing subsector
exploratory notes for economic interpretation.

Retain both the company-level and within-subsector datasets. A company-level
signal that was deprioritized as a standalone predictor may still be
required as an input to a retained aggregate or cross-subsector signal.

## 3. Cross-Subsector Signals

Cross-subsector signals capture economic relationships between different
stages of the semiconductor supply chain. While company-level and
within-subsector signals measure economic conditions independently,
cross-subsector signals measure how demand, supply, and investment
interact across subsectors.

The objective is to identify:

- Demand transmission across the supply chain.
- Emerging supply-demand imbalances.
- Capacity investment and future supply expansion.
- Potential leading and lagging relationships between subsectors.

### Notation

- $A, B$: Semiconductor subsectors
- $t$: Current observation quarter
- $X_{A,t}$: Aggregated metric $X$ for subsector $A$
- $g_{A,t}^{X}$: YoY growth of metric $X$ for subsector $A$
- $a_{A,t}^{X}$: YoY growth acceleration of metric $X$ for subsector $A$
- $z_{A,t}^{X}$: Standardized value of signal $X$ for subsector $A$
- $S_{A,B,t}$: Cross-subsector signal between subsectors $A$ and $B$
- $L$: Historical lookback window

Use the within-subsector aggregation methodology defined in Section 2.
All metrics must be aligned to a common observation timeline.

YoY growth is used as the primary growth measure to partially control
for seasonality.

### Cross-Subsector Signal Construction

#### Raw Growth Spread

$$
S_{A,B,t}^{Growth}=g_{A,t}^{X}-g_{B,t}^{Y}
$$

Measures the difference in growth rates between two economically
related subsector metrics.

#### Acceleration Spread

$$
S_{A,B,t}^{Acceleration}=a_{A,t}^{X}-a_{B,t}^{Y}
$$

Where:

$$
a_{A,t}^{X}=g_{A,t}^{X}-g_{A,t-1}^{X}
$$

Measures whether economic activity in one subsector is accelerating
or decelerating relative to another.

#### Standardized Spread

$$
z_{A,t}^{X}
=
\frac{g_{A,t}^{X}-\mu_{A,t-1}^{X}}
{\sigma_{A,t-1}^{X}}
$$

Where the historical mean and standard deviation are calculated
using the preceding $L$ observations.

$$
S_{A,B,t}^{Standardized}=z_{A,t}^{X}-z_{B,t}^{Y}
$$

Standardization accounts for differences in the historical growth
rates and volatility of different subsectors.

Raw spreads provide direct economic interpretation, while standardized
spreads measure relative deviations from historical conditions.

A zero spread does not necessarily represent economic equilibrium.

### 3.1 Demand Transmission

Demand transmission signals measure how changes in economic activity
propagate between different stages of the semiconductor supply chain.

Growth in downstream demand may lead to subsequent increases
in upstream revenue, manufacturing activity, and production investment.

For each relationship, define the demand transmission gap as:

$$
S_{A,B,t}^{DT}
=
g_{A,t}^{Demand}-g_{B,t}^{Revenue}
$$

#### Demand Transmission Relationships

| Signal | Source Metric | Receiving Metric | Economic Rationale |
| --- | --- | --- | --- |
| End-Market to Chip Design | End-market CAPEX growth | Chip design revenue growth | Infrastructure investment creates demand for processors and accelerators. |
| End-Market to Memory | End-market CAPEX growth | Memory revenue growth | Data center investment creates demand for memory and storage. |
| Chip Design to Foundries | Chip design revenue growth | Foundry revenue growth | Increasing chip demand creates demand for wafer manufacturing. |
| Chip Design to Packaging | Chip design revenue growth | Packaging revenue growth | Increasing chip demand creates demand for semiconductor assembly and testing. |
| Foundries to Packaging | Foundry revenue growth | Packaging revenue growth | Increasing wafer production may translate into additional packaging and testing activity. |

Calculate the following for each relationship:

- Raw growth spread.
- Acceleration spread.
- Standardized growth spread.

#### Interpretation

- A positive demand transmission gap indicates that growth in the
  source demand proxy exceeds realized revenue growth in the
  receiving subsector.
- A negative gap indicates that the receiving subsector is growing
  faster than the source demand proxy.
- An increasing gap may indicate strengthening demand that has
  not yet propagated through the supply chain.
- A decreasing gap may indicate demand transmission, weakening
  source demand, or changes in other end-market exposures.

Demand transmission gaps may reflect differences in reporting periods,
pricing, product mix, market share, and customer exposure rather than
delayed demand transmission alone.

The direction and duration of transmission will be investigated
through lead-lag analysis in the temporal supply chain modelling section.

### 3.2 Supply-Demand Imbalances

Supply-demand imbalance signals measure whether changes in demand
are outpacing or lagging changes in inventory accumulation and
productive capacity.

These signals aim to identify potential capacity constraints,
inventory accumulation, oversupply, and cyclical turning points.

#### Demand-Inventory Growth Gap

$$
S_{A,B,t}^{Inventory}
=
g_{A,t}^{Demand}-g_{B,t}^{Inventory}
$$

Measures whether downstream demand is growing faster than inventory
accumulation in a supplying subsector.

| Signal | Demand Proxy | Inventory Proxy | Economic Rationale |
| --- | --- | --- | --- |
| End-Market / Chip Design Inventory Gap | End-market CAPEX growth | Chip design inventory growth | Measures chip inventory accumulation relative to infrastructure demand. |
| End-Market / Memory Inventory Gap | End-market CAPEX growth | Memory inventory growth | Measures memory inventory accumulation relative to infrastructure demand. |
| Chip Design / Foundry Inventory Gap | Chip design revenue growth | Foundry inventory growth | Measures foundry inventory accumulation relative to chip demand. |
| Chip Design / Packaging Inventory Gap | Chip design revenue growth | Packaging inventory growth | Measures packaging inventory accumulation relative to chip demand. |

#### Demand-Inventory Efficiency Gap

$$
S_{A,B,t}^{InventoryEfficiency}
=
z_{A,t}^{DemandGrowth}-z_{B,t}^{\Delta DIO}
$$

Where:

$$
\Delta DIO_{B,t}=DIO_{B,t}-DIO_{B,t-4}
$$

Measures downstream demand strength relative to changes in supplier
inventory absorption efficiency.

Use standardized values because demand growth and changes in DIO
are expressed in different units.

Apply this calculation to the demand-inventory relationships
defined above.

#### Demand-Capacity Growth Gap

$$
S_{A,B,t}^{Capacity}
=
g_{A,t}^{Demand}-g_{B,t}^{PPE}
$$

Measures whether downstream demand is growing faster than the
productive asset base of a supplying subsector.

| Signal | Demand Proxy | Capacity Proxy | Economic Rationale |
| --- | --- | --- | --- |
| End-Market / Memory Capacity Gap | End-market CAPEX growth | Memory PP&E growth | Measures infrastructure demand growth relative to memory productive asset expansion. |
| Chip Design / Foundry Capacity Gap | Chip design revenue growth | Foundry PP&E growth | Measures chip demand growth relative to fabrication asset expansion. |
| Chip Design / Packaging Capacity Gap | Chip design revenue growth | Packaging PP&E growth | Measures chip demand growth relative to packaging asset expansion. |

Calculate both raw and standardized growth spreads for each
demand-inventory and demand-capacity relationship.

#### Interpretation

**Demand-Inventory Gap**

- A positive gap may indicate demand growth exceeding inventory
  accumulation.
- A negative gap may indicate inventory accumulation exceeding
  demand growth.
- A declining gap may indicate deteriorating inventory absorption
  conditions.

**Demand-Inventory Efficiency Gap**

- A positive gap indicates relatively strong demand growth compared
  with historical changes in supplier DIO.
- A negative gap may indicate weakening demand relative to increasing
  inventory absorption times.

**Demand-Capacity Gap**

- A positive gap may indicate tightening production capacity.
- A negative gap may indicate productive assets expanding faster
  than downstream demand.
- Persistent negative gaps may indicate emerging oversupply risk.

Inventory accumulation may also reflect preparation for expected
future demand, while PP&E growth may reflect depreciation, asset
disposals, currency movements, and changes in capital intensity.

Inventory, CAPEX, and PP&E are financial proxies rather than direct
measurements of physical semiconductor supply and production capacity.

### 3.3 Capacity Investment and Expansion

Capacity investment signals measure how changes in downstream demand
influence investment decisions, how investment generates demand
for semiconductor manufacturing equipment, and how equipment
activity relates to subsequent productive capacity expansion.

#### Demand-Investment Gap

$$
S_{A,B,t}^{Investment}
=
g_{B,t}^{CAPEX}-g_{A,t}^{Demand}
$$

Measures whether investment expenditure in a supplying subsector
is expanding faster or slower than downstream demand.

| Signal | Demand Proxy | Investment Proxy | Economic Rationale |
| --- | --- | --- | --- |
| End-Market / Memory Investment Gap | End-market CAPEX growth | Memory CAPEX growth | Measures memory investment growth relative to infrastructure demand. |
| Chip Design / Foundry Investment Gap | Chip design revenue growth | Foundry CAPEX growth | Measures fabrication investment growth relative to chip demand. |
| Chip Design / Packaging Investment Gap | Chip design revenue growth | Packaging CAPEX growth | Measures packaging investment growth relative to chip demand. |

#### Equipment Demand Transmission

$$
S_{A,E,t}^{Equipment}
=
g_{A,t}^{CAPEX}-g_{E,t}^{Revenue}
$$

Where $E$ represents the semiconductor manufacturing equipment
subsector.

Measures the relationship between manufacturing investment and
realized equipment supplier revenue.

| Signal | Investment Source | Receiving Metric | Economic Rationale |
| --- | --- | --- | --- |
| Foundry to Equipment | Foundry CAPEX growth | Equipment revenue growth | Fabrication investment generates demand for manufacturing equipment. |
| Memory to Equipment | Memory CAPEX growth | Equipment revenue growth | Memory capacity investment generates demand for production equipment. |
| Packaging to Equipment | Packaging CAPEX growth | Equipment revenue growth | Packaging capacity investment generates demand for assembly and testing equipment. |
| Manufacturing to Equipment | Combined manufacturing CAPEX growth | Equipment revenue growth | Measures equipment revenue relative to aggregate semiconductor manufacturing investment. |

#### Combined Manufacturing CAPEX

$$
CAPEX_t^{Manufacturing}
=
CAPEX_t^{Foundries}
+
CAPEX_t^{Memory}
+
CAPEX_t^{Packaging}
$$

$$
g_t^{ManufacturingCAPEX}
=
\frac{CAPEX_t^{Manufacturing}}
{CAPEX_{t-4}^{Manufacturing}}-1
$$

$$
S_t^{ManufacturingEquipment}
=
g_t^{ManufacturingCAPEX}-g_t^{EquipmentRevenue}
$$

Combined manufacturing CAPEX must use aggregated monetary CAPEX
values rather than averages of company-level growth rates.

Ensure consistent currency, reporting periods, company coverage,
and CAPEX definitions before aggregation.

Avoid double counting companies or business segments operating
across multiple subsectors.

#### Equipment-Capacity Expansion Gap

$$
S_{E,B,t}^{Expansion}
=
g_{E,t}^{Revenue}-g_{B,t}^{PPE}
$$

Measures equipment supplier activity relative to expansion in the
productive asset base of manufacturing subsectors.

| Signal | Equipment Activity Proxy | Capacity Proxy | Economic Rationale |
| --- | --- | --- | --- |
| Equipment / Foundry Expansion Gap | Equipment revenue growth | Foundry PP&E growth | Equipment purchases may precede fabrication capacity expansion. |
| Equipment / Memory Expansion Gap | Equipment revenue growth | Memory PP&E growth | Equipment purchases may precede memory production expansion. |
| Equipment / Packaging Expansion Gap | Equipment revenue growth | Packaging PP&E growth | Equipment purchases may precede packaging capacity expansion. |

Calculate raw growth spreads, acceleration spreads, and standardized
growth spreads for each capacity investment relationship.

#### Interpretation

**Demand-Investment Gap**

- A positive gap indicates that manufacturing investment is growing
  faster than downstream demand.
- A negative gap indicates that manufacturing investment is lagging
  downstream demand growth.
- Persistent positive gaps may indicate anticipated demand growth
  or potential overinvestment.
- Persistent negative gaps may indicate conservative investment
  or potential future capacity constraints.

**Equipment Demand Transmission**

- A positive gap may indicate manufacturing investment growth
  that has not yet translated into realized equipment sales.
- A negative gap may reflect stronger equipment deliveries,
  previous investment commitments, or changes in spending composition.

**Equipment-Capacity Expansion Gap**

- A positive gap may indicate equipment activity expanding faster
  than the existing productive asset base.
- A narrowing gap may indicate investment translating into
  productive capacity.
- Lead-lag relationships must be investigated to account for
  equipment delivery, installation, and commissioning times.

Manufacturing CAPEX includes expenditures beyond semiconductor
equipment purchases. Equipment revenue may also include services
and sales to companies outside the selected universe.

### 3.4 Data Alignment and Signal Calculation

#### Temporal Alignment

- Align company-level fundamentals to a common calendar-quarter
  or observation-date timeline.
- Use the most recent reported financial information available
  as of each observation date.
- Respect original announcement dates to prevent look-ahead bias.
- Do not assume companies with different fiscal calendars
  report information simultaneously.
- Track the reporting age of each constituent observation.

#### Standardization

- Calculate rolling means and standard deviations using only
  historical observations preceding the current observation.
- Use a consistent lookback window across comparable signals.
- Do not calculate normalization parameters using future
  testing-period observations.
- Return missing standardized values when insufficient history
  exists or historical standard deviation is zero.

#### Missing Data and Coverage

- Do not replace missing financial values with zero.
- Track the number of companies contributing to each
  aggregated subsector metric.
- Require sufficient constituent coverage before calculating
  cross-subsector signals.
- Use comparable constituent coverage when calculating
  aggregate growth rates.
- Flag changes in the contributing company universe that may
  distort historical signal behavior.
- Calculate signals only when both required subsector inputs
  are available.

#### Signal Dependencies

Maintain a dependency registry for each cross-subsector signal,
including:

- Source subsector.
- Receiving subsector.
- Required company-level metrics.
- Required within-subsector signals.
- Aggregation methodology.
- Signal transformation.
- Economic hypothesis.
- Data coverage.
- Signal selection status.

Weak standalone predictive power does not necessarily invalidate
a company-level metric as an input to a cross-subsector signal.

However, signals dependent on unreliable data or inconsistent
metric definitions must be flagged for review.

## 4. Signal Standardization and Data Handling

This section consolidates the common methodological rules used across
company-level, within-subsector, and cross-subsector signals. Existing
data preprocessing and signal-specific transformations in Sections 1
and 3 should be reused rather than repeated.

### 4.1 Historical Standardization

Preserve raw signal values for economic interpretation. Apply historical
standardization only when required for a defined signal, comparisons
across different units or historical volatility levels, or subsequent
composite signal construction.

For a signal $s_t$, define its rolling historical z-score as:

$$
z_t^s=\frac{s_t-\mu_{t-1,L}^{s}}{\sigma_{t-1,L}^{s}}
$$

$$
\mu_{t-1,L}^{s}=\frac{1}{n}\sum_{k\in H_{t,L}}s_k
$$

$$
\sigma_{t-1,L}^{s}
=
\sqrt{\frac{1}{n-1}\sum_{k\in H_{t,L}}
(s_k-\mu_{t-1,L}^{s})^2}
$$

Where $H_{t,L}$ contains valid observations within the preceding $L$
calendar periods, excludes the current observation, and $n=|H_{t,L}|$.

- Standardize each company's or subsector's own time series independently.
- Reuse the existing historical-standardization settings where already
  implemented, including those used for Section 3.
- For new comparable signals, use a consistent frequency-specific
  lookback and minimum observation requirement. If no settings have been
  established, a proposed baseline is 12 calendar quarters with at least
  8 valid prior observations, or 36 calendar months with at least 24 valid
  prior observations.
- Return missing values if historical coverage is insufficient or historical
  standard deviation is zero.
- Store standardized values separately from the underlying unstandardized
  values. Do not automatically standardize already standardized spreads
  or average company z-scores as a substitute for standardizing an
  aggregate economic metric.
- Choose and document lookbacks, normalization conventions, and any
  clipping thresholds using the analysis period only, then freeze those
  choices before testing.
- During testing, rolling estimates may update with observations that
  have actually become available by each date, but must never include
  future observations.

The 2014 initialization period supplies historical observations where
available. Signals requiring longer histories may have missing values
early in the analysis period; do not backfill from later data.

Historical z-scores measure deviations from historical conditions, not
probabilities of positive or negative future returns. Composite scoring
and any additional model-specific scaling are deferred until forecasting.

### 4.2 Missing Data

Reuse the existing processed datasets, validity flags, original
announcement dates, and company-level signal calculations.

- Do not replace missing financial values or missing signals with zero.
- Distinguish a genuine zero observation from unavailable data.
- Return missing growth rates or ratios when their inputs are unavailable,
  denominators are zero, or the denominator is economically invalid.
- Flag unstable percentage changes when denominators are near zero;
  use only pre-specified rules to determine eligibility.
- Apply the matched-constituent and minimum-coverage rules in Section 2.3.
- Do not fill missing historical observations using future reports,
  subsequent consensus estimates, or full-sample interpolation.
- Retain missing standardized values during the historical warm-up period.
- Do not silently exclude unreliable or deprioritized company signals
  when they remain necessary dependencies of retained aggregate signals.

Maintain raw values and quality flags. Investigate extreme observations
before excluding them, since genuine cyclical turning points may be
economically meaningful. Do not apply global winsorization or imputation
unless justified and specified using the analysis period.

Any future model-specific imputation or scaling must be fitted only on
the permitted historical data and documented in the forecasting methodology.

### 4.3 Temporal Alignment

Maintain separate fiscal reporting periods and calendar observation
dates throughout the signal pipeline.

- Quarterly fundamental signals use the most recent eligible reported
  fiscal-quarter information as of each calendar-quarter observation
  date, not the fiscal quarter ending on that date if it is unreported.
- Use original announcement dates and metric-specific availability dates
  where available. Flag any reliance on a proxy announcement date.
  Do not treat a value as point-in-time safe if its actual availability
  cannot be established.
- Use point-in-time historical vintages where available; subsequently
  restated values must not be inserted into earlier observations.
- Calculate company fundamental growth using comparable underlying
  fiscal periods, then align to the common observation timeline.
- Monthly expectations, uncertainty, market momentum, and valuation use
  observations available at the monthly cutoff.
- If combining monthly and quarterly signals, carry the most recently
  available quarterly signal forward to monthly dates only after its
  release, and retain its reporting age. A forward-carried signal is
  not a new quarterly observation.
- Use the latest applicable monthly observation available by a quarterly
  cutoff for monthly-to-quarterly alignment; do not average overlapping
  forecast target periods indiscriminately.
- Flag stale observations using a documented maximum reporting age
  appropriate to each metric and frequency. A repeated fiscal period
  must not generate artificial growth or acceleration.
- When only an announcement date is available without a release time,
  use a conservative availability cutoff before any simulated trade
  based on that information.

Use 2014 as initialization, 2015–2021 as the analysis period, and
2022–2026 as the testing period. Signal selection, aggregation choices,
coverage thresholds, and model parameter selection should not use
testing-period outcomes. Historical rolling inputs may cross the
analysis/testing boundary using only information available at each
observation date.

No additional full preprocessing pass is required unless validation
identifies an inconsistency. Section 4 primarily establishes how
existing transformations, missingness rules, and temporal alignment
should be applied consistently to the final signal panel.

