# Semiconductor Supercycles

[![tests](https://github.com/viviankahm07/semiconductor-supercycle-research/actions/workflows/tests.yml/badge.svg)](https://github.com/viviankahm07/semiconductor-supercycle-research/actions/workflows/tests.yml)

### Quantitative Investment Research & Bayesian Subsector Forecasting

**Python · Pandas · NumPy · SciPy · PyMC · LSEG Refinitiv**

## Overview

Semiconductor Supercycles is an independent quantitative research project investigating whether supply-demand dynamics across the semiconductor supply chain can predict relative equity performance.

Motivated by fundamental semiconductor research, the project translates economic hypotheses about demand transmission, inventory cycles, capacity expansion, and capital expenditure into quantitative signals. It then examines their temporal relationships and evaluates their incremental predictive value through Bayesian probabilistic forecasting and out-of-sample portfolio backtesting.

### Research Questions

- Can supply-demand imbalances identify turning points in semiconductor subsectors?
- How do changes in demand and production capacity propagate across the supply chain?
- Do economically meaningful leading indicators translate into predictable relative equity returns?
- Does incorporating fundamental and supply-chain information improve forecasts beyond traditional market factors?

## Project Scope

| Component | Scope |
|---|---|
| Company universe | 23 global companies |
| Supply-chain categories | 6 subsectors |
| Historical data | 2014–2026 |
| Company-level signals | 79 |
| Temporal relationships investigated | 52 |
| Relationships retained for further investigation | 11 |
| Forecasting methodology | Bayesian logistic regression |
| Posterior estimation | MCMC with No-U-Turn Sampling (NUTS) |
| Forecasting target | Three-month relative subsector outperformance |
| Research design | Chronological analysis and held-out testing |

## 1. Semiconductor Supply Chain

The research universe represents six interconnected stages of the semiconductor supply chain.

| Subsector | Companies | Economic Focus |
|---|---|---|
| End-Market Demand | Microsoft, Amazon, Alphabet, Meta | Infrastructure investment and semiconductor demand |
| Chip Design | NVIDIA, AMD, Broadcom, Marvell | Chip demand, inventory absorption and revenue growth |
| Memory | SK Hynix, Micron, Samsung Electronics | Memory demand, inventory cycles and capacity expansion |
| Foundries | TSMC, Intel, GlobalFoundries | Manufacturing capacity and capital investment |
| Packaging & Testing | ASE Technology, Amkor, JCET | Back-end manufacturing and capacity constraints |
| Semiconductor Manufacturing Equipment | ASML, Applied Materials, Lam Research, KLA, Tokyo Electron, ACM Research | Equipment demand and future production capacity |

Hyperscalers serve as explanatory demand indicators rather than forecast targets. Relative equity performance is forecast across the five semiconductor subsectors.

## 2. Research Architecture

```mermaid
flowchart TD
    A[LSEG Refinitiv Data] --> B[Point-in-Time Preprocessing]
    B --> C[Company-Level Signal Engineering]
    C --> D[Standardization and Subsector Aggregation]
    D --> E[Within-Subsector Signals]
    D --> F[Cross-Subsector Supply-Demand Signals]
    E --> G[Temporal Supply Chain Modelling]
    F --> G
    G --> H[Forecasting Feature Construction]
    H --> I[Bayesian Logistic Regression]
    I --> J[MCMC Posterior Estimation with NUTS]
    J --> K[Out-of-Sample Forecasting]
    K --> L[Statistical Evaluation]
    K --> M[Portfolio Backtesting]
```

## 3. Data Collection and Preprocessing

Historical financial and market data were collected through the LSEG Data Library.

### Data Sources

- Quarterly corporate financial fundamentals
- Daily historical equity prices and total returns
- Historical market capitalization and valuation multiples
- Historical analyst consensus estimates and revisions
- I/B/E/S reported actuals
- Historical foreign exchange rates

### Preprocessing

The data pipeline incorporates:

- Point-in-time financial statement availability
- Fiscal-period and calendar-date alignment
- Quarterly CAPEX reconstruction from cumulative cash flow statements
- Currency conversion and USD return calculation
- Historical analyst estimate and target-period matching
- Missing-data, corporate-action and trading-gap diagnostics
- Separate analysis-period and testing-period datasets

The preprocessing framework is designed to reduce look-ahead bias by restricting each observation to information available at its respective forecast date.

## 4. Supply-Demand Signal Engineering

Constructed 79 company-level signals across seven quantitative signal families.

| Signal Family | Representative Signals |
|---|---|
| Growth and Acceleration | Revenue growth, CAPEX acceleration, inventory growth |
| Inventory Dynamics | Inventory absorption, inventory turnover, days inventory outstanding |
| Profitability | Gross margin changes and margin acceleration |
| Capacity Investment | CAPEX intensity, revenue–PP&E growth gap |
| Market Expectations | Revenue revisions, CAPEX revisions, earnings surprises |
| Analyst Uncertainty | Estimate dispersion and analyst coverage |
| Valuation | Earnings yield, relative P/E and historical P/E z-scores |

Company-level signals are standardized and aggregated into subsector-level indicators. Equal weighting is used as the primary aggregation methodology, with market-cap weighting examined as an alternative.

### Within-Subsector Signals

Within-subsector signals characterize the economic conditions of an individual part of the semiconductor industry, including demand growth, inventory absorption, profitability and capacity investment.

### Cross-Subsector Signals

Cross-subsector signals measure discrepancies between economically connected stages of the supply chain.

Representative hypotheses include:

| Cross-Subsector Relationship | Economic Hypothesis |
|---|---|
| Hyperscaler CAPEX vs. chip design revenue growth | End-market demand may be growing faster than realized semiconductor supply |
| Demand growth vs. inventory growth | Inventory accumulation may indicate weakening absorption |
| Demand growth vs. production capacity growth | Demand-capacity imbalances may indicate emerging supply constraints |
| Memory investment vs. equipment demand | Capacity investment may transmit into manufacturing equipment orders |
| Equipment growth vs. memory PP&E growth | Equipment demand may lead future manufacturing capacity expansion |

These financial indicators are proxies for supply-demand conditions rather than direct measurements of physical semiconductor production or shortages.

## 5. Temporal Supply Chain Modelling

Investigated 52 economically motivated temporal relationships across four categories:

- Within-subsector dynamics
- Demand transmission
- Supply and capacity expansion
- Cross-subsector imbalances

The temporal modelling framework incorporates:

- Economically specified lead-lag horizons
- Pearson and Spearman correlation analysis
- Lagged regression and autoregressive baselines
- Rolling relationship stability
- Multiple-hypothesis testing adjustments
- Bootstrap uncertainty estimation
- Equal-weight and market-cap-weight sensitivity
- Leave-one-year-out and company concentration diagnostics
- Mechanical dependence checks for constructed imbalance signals

Eleven relationships were retained for further consideration, including both statistically supported and exploratory relationships.

The analysis distinguishes relationships that predict future business fundamentals from relationships that may predict future equity performance.

## 6. Probabilistic Subsector Forecasting

### Forecasting Target

Estimate the probability that a semiconductor subsector outperforms an equal-weighted semiconductor benchmark over the following three months.

For subsector $s$ at forecast date $t$:

```math
y_{s,t} =
\begin{cases}
1, & R_{s,t\rightarrow t+3} > R_{b,t\rightarrow t+3} \\
0, & \text{otherwise}
\end{cases}
```

### Bayesian Logistic Regression

A pooled Bayesian logistic regression model estimates:

```math
P(y_{s,t}=1 \mid \alpha_s,\boldsymbol{\beta},\mathbf{x}_{s,t})
=
\sigma(\alpha_s+\boldsymbol{\beta}^{T}\mathbf{x}_{s,t})
```

where:

- $\alpha_s$ represents a subsector-specific intercept.
- $\boldsymbol{\beta}$ represents shared feature coefficients.
- $\mathbf{x}_{s,t}$ represents point-in-time forecasting features.
- $\sigma$ is the logistic sigmoid function.

Regularizing Normal priors are assigned to the model parameters:

```math
\alpha_s \sim \mathcal{N}(0,1^2)
```

```math
\beta_j \sim \mathcal{N}(0,0.5^2)
```

Posterior distributions are estimated using Markov Chain Monte Carlo with the No-U-Turn Sampler (NUTS) implemented in PyMC.

The forecasting framework uses:

- Four independent MCMC chains
- 1,000 tuning iterations per chain
- 2,000 posterior draws per chain
- Prior and posterior predictive checks
- R-hat, effective sample size and divergence diagnostics
- Posterior predictive probabilities and credible intervals

### Model Ablation Study

Nested models isolate the incremental predictive contribution of each feature family.

| Model | Information Incorporated |
|---|---|
| Naive | Constant outperformance probability |
| Beta-Bernoulli | Historical subsector outperformance frequencies |
| Traditional | Momentum and valuation |
| Model 1 | Traditional + within-subsector fundamentals |
| Model 2 | Model 1 + cross-subsector supply-demand signals |
| Model 3 | Model 2 + selected temporal supply-chain features |

An additional pre-specified model extension examines the sensitivity of Model 3 to another temporal feature.

## 7. Research Design and Evaluation

| Period | Purpose |
|---|---|
| 2014 | Initialization of historical growth rates and signals |
| 2015–2021 | Exploratory analysis, relationship selection, model estimation and chronological validation |
| 2022–2026 | Held-out out-of-sample forecasting and portfolio evaluation |

All final forecasting parameters are estimated using the analysis period. The posterior distributions remain fixed throughout testing, and only forecast horizons with observable outcomes are evaluated.

### Forecasting Evaluation

- Brier score and Brier skill score
- Log loss
- ROC AUC
- Probability calibration
- Cross-sectional Spearman Information Coefficient (IC)
- Information Coefficient Information Ratio (ICIR)
- Non-overlapping forecast horizon sensitivity

### Portfolio Evaluation

Posterior predictive probabilities are used to rank the five semiconductor subsectors and construct an equal-weighted, long-only portfolio of the two highest-ranked subsectors.

The backtesting framework evaluates:

- Benchmark-relative returns
- Information ratio and tracking error
- Maximum drawdown
- Portfolio turnover
- Subsector allocation concentration
- Transaction cost sensitivity

Common-sample comparisons are used to reduce performance distortions caused by differences in feature availability across models.

## 8. Key Research Findings

The research did not establish that incorporating semiconductor-specific supply-demand information improved out-of-sample relative equity forecasts beyond simpler baselines.

Several important observations emerged:

- Within-subsector relationships provided stronger temporal evidence than many cross-subsector relationships.
- Analyst expectations and inventory dynamics emerged as promising indicators of future business fundamentals.
- Economically meaningful fundamental relationships did not necessarily translate into predictable relative stock returns.
- Adding fundamental and temporal supply-chain features did not demonstrate incremental out-of-sample forecasting power.
- Historical subsector outperformance tendencies did not consistently persist across the testing period.
- Positive benchmark-relative portfolio performance could not reliably be attributed to forecasting skill.

These findings illustrate the distinction between economic predictability, financial market predictability, and implementable portfolio performance.

Detailed numerical results are retained in the private research environment pending clarification of data publication permissions.

## 9. Research Limitations

- Small effective sample size due to overlapping forecast horizons and repeated quarterly financial information.
- Temporal and cross-sectional dependence not fully represented by the independent Bernoulli likelihood.
- Nonstationarity and changes in historical subsector leadership.
- Complete-case sample selection, particularly during periods of negative or unavailable earnings.
- Consolidated corporate financials rather than product-level supply-demand measurements.
- Retrospectively selected company universe and potential survivorship bias.
- Shared regression coefficients across economically heterogeneous subsectors.
- Differences between the three-month forecasting horizon and monthly portfolio holding period.

The absence of demonstrated predictive power should not be interpreted as evidence that semiconductor supply-demand relationships are universally uninformative.

## 10. Repository Structure

```text
semiconductor-supercycle-research/
├── .github/workflows/        # Continuous integration (synthetic tests)
├── config/                   # Signal, relationship and model specifications (JSON)
├── data/                     # Git-ignored; only README.md is distributed
├── project-notes/            # Research methodology and decision log
├── src/
│   ├── scripts/              # LSEG data collection
│   ├── preprocessing/        # Point-in-time data preparation
│   ├── signal_engineering/   # Company, subsector and cross-subsector signals
│   ├── exploratory_analysis/ # Signal plots and review documents
│   ├── temporal_modelling/   # Lead-lag and relationship analysis
│   └── forecasting/          # Bayesian modelling and backtesting
├── tests/                    # Unit and integration tests, by stage
├── requirements.txt          # Research and test dependencies
├── requirements-collection.txt # Adds the LSEG Data Library
└── README.md
```

Start with [project-planning.md](project-notes/project-planning.md) for the research plan and
[signal-pipeline.md](project-notes/signal-pipeline.md) for the signal-stage runbook.

## 11. Installation and Reproducibility

Requires **Python 3.12**. Clone the repository and install the pinned dependencies:

```bash
git clone https://github.com/viviankahm07/semiconductor-supercycle-research.git
cd semiconductor-supercycle-research

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the test suite:

```bash
python3 -m pytest
```

The tests need no LSEG subscription, credentials or data. Synthetic tests always run. Tests that check real pipeline
outputs skip automatically when the licensed data is absent. The same suite runs on GitHub Actions.

### Research Pipeline

Empirical reproduction requires authorized access to the underlying LSEG datasets. Collection needs
`requirements-collection.txt` and a running, signed-in LSEG Workspace session; see [data/README.md](data/README.md) for
the collection commands. Then run the stages in this order from the repository root:

```bash
# 1. Point-in-time preprocessing
python3 src/preprocessing/run_preprocessing.py

# 2. Company-level signals
python3 src/signal_engineering/run_company_signals.py

# 3. Within-subsector aggregates
python3 src/signal_engineering/run_within_subsector_signals.py

# 4. Cross-subsector signals
python3 src/signal_engineering/run_cross_subsector_signals.py

# 5. Signal selection, standardization and final research panels
python3 src/signal_engineering/run_subsector_signals.py

# 6. Temporal relationship analysis
python3 src/temporal_modelling/run_temporal_analysis.py

# 7. Forecasting dataset preparation
python3 src/forecasting/run_dataset_preparation.py

# 8. Bayesian posterior estimation
python3 src/forecasting/run_model_estimation.py

# 9. Held-out forecasting and portfolio backtesting
python3 src/forecasting/run_out_of_sample.py --approve-testing
```

Each stage stops if its inputs are missing. The optional exploratory figures are produced after stage 5 by
`src/exploratory_analysis/run_exploratory_analysis.py` and `run_cross_subsector_analysis.py`.

### Signal Selection Without the Private Notes

Retain / Deprioritize decisions were made in exploratory notes that contain licensed-data derivatives and are not
distributed. When those notes are absent, stages 3 and 5 validate the committed
[config/signal_selection.json](config/signal_selection.json) and use it unchanged. Decisions are never re-derived from
data. Details are in [signal-pipeline.md](project-notes/signal-pipeline.md#signal-selection-source).

## 12. Data Availability

This project uses licensed financial data obtained through LSEG Workspace (formerly Refinitiv).

The public repository is intended to distribute original source code, research methodology, model specifications and synthetic tests, not licensed datasets.

See [data/README.md](data/README.md) for the required sources and what works without them.

Raw financial data, processed datasets, generated signal time series, fitted model artifacts and restricted research outputs are excluded from public distribution.

Researchers with appropriate LSEG access may regenerate the underlying datasets using the collection scripts, subject to their own licensing agreements.

## 13. Future Research

Future extensions motivated by the initial research findings include:

- Hierarchical Bayesian models with subsector-specific feature effects.
- Dynamic Bayesian estimation and time-varying subsector intercepts.
- Dependence-aware likelihoods for relative equity performance.
- Segment-level financial and physical supply-demand indicators.
- Alternative valuation measures that retain loss-making companies.
- Earnings-call analysis using large language models.
- Forecast-horizon-aligned portfolio construction.
- Exposure attribution against static subsector allocation benchmarks.

## Author

**Vivian Kahm**  
Cornell University | Computer Science & Operations Research

Independent research project combining fundamental semiconductor analysis, quantitative finance, statistical modelling and financial data engineering.