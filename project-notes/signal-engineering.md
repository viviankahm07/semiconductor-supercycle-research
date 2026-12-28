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

### 2.1 Aggregation Methodology
### 2.2 End-Market Demand
### 2.3 Chip Design
### 2.4 Memory
### 2.5 Foundries
### 2.6 Packaging & Testing
### 2.7 Semiconductor Manufacturing Equipment

## 3. Cross-Subsector Signals

### 3.1 Demand Transmission
### 3.2 Supply-Demand Imbalances
### 3.3 Capacity Investment and Expansion

## 4. Signal Standardization and Data Handling

### 4.1 Historical Standardization
### 4.2 Missing Data
### 4.3 Temporal Alignment