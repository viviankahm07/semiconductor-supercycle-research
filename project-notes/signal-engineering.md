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
through lead-lag analysis in the temporal supply chain modeling section.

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

### 4.1 Historical Standardization
### 4.2 Missing Data
### 4.3 Temporal Alignment