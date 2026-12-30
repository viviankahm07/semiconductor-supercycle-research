
# Probabilistic Subsector Forecasting

## Research Objective

The objective of this section is to investigate whether semiconductor supply-demand dynamics can be used to predict the probability of future relative stock performance across semiconductor subsectors.

The previous sections of the project investigated:

- Company-level fundamental and market signals
- Within-subsector economic conditions
- Cross-subsector supply-demand imbalances
- Temporal relationships across the semiconductor supply chain

Although these analyses identify economically meaningful relationships between fundamental variables, they do not necessarily establish whether these relationships contain information about future stock returns.

This section uses Bayesian logistic regression to investigate whether incorporating these signals improves the ability to forecast subsector outperformance.

The primary research question is:

**Does incorporating supply-demand imbalances and temporal supply chain relationships improve probabilistic forecasts of semiconductor subsector outperformance?**

---

## 1. Prediction Target and Benchmark

### 1.1 Prediction Universe

The forecasting universe consists of five semiconductor subsectors:

| Subsector | Companies |
|---|---|
| Chip Design | NVIDIA, AMD, Broadcom, Marvell |
| Memory | SK Hynix, Micron, Samsung Electronics |
| Foundries | TSMC, Intel, GlobalFoundries |
| Packaging & Testing | ASE Technology, Amkor, JCET |
| Semiconductor Manufacturing Equipment | ASML, Applied Materials, Lam Research, KLA, Tokyo Electron, ACM Research |

End-market demand companies (Microsoft, Amazon, Alphabet and Meta) are excluded from the prediction universe because they are not semiconductor manufacturers.

However, their fundamental and expectations signals are retained as potential explanatory variables due to their role in driving semiconductor demand.

### 1.2 Subsector Return Construction

Each subsector is represented by an equal-weighted portfolio of its eligible constituent companies.

Equal weighting is used as the primary methodology because market-cap weighting can result in excessive exposure to individual companies, as identified during the temporal supply chain analysis.

At each monthly rebalancing date, the weight of company i within subsector s is:

$$
w_{i,s,t}=\frac{1}{N_{s,t}}
$$

where:

- $N_{s,t}$ is the number of eligible companies within subsector s at time t.
- $w_{i,s,t}$ is the portfolio weight assigned to company i.

The subsector's holding-period return is:

$$
R_{s,t}=\sum_{i=1}^{N_{s,t}}w_{i,s,t}R_{i,t}
$$

Use USD total returns rather than local-currency price returns to account for:

- Stock price appreciation
- Dividends
- Currency movements

Portfolio weights are determined before the holding period and are not recalculated using realized future returns.

The portfolios are rebalanced monthly.

Company eligibility must account for historical listing dates and market data availability. Companies without publicly traded shares at the portfolio formation date must not be included.

Missing future returns must be flagged rather than silently removing companies and retrospectively redistributing their portfolio weights.

Signals are observed at the monthly forecast origin. Portfolio execution must occur after the signal information becomes available, using the next eligible trading-session close and a consistent execution convention across exchanges.

### 1.3 Benchmark Construction

The benchmark is an equal-weighted portfolio of the five semiconductor subsectors.

$$
R_{B,t}=\frac{1}{5}\sum_{s=1}^{5}R_{s,t}
$$

The benchmark is rebalanced monthly to maintain equal subsector exposure.

This benchmark is preferred over a broad equity market benchmark because the research objective is to investigate relative performance within the semiconductor supply chain rather than predict the overall direction of the semiconductor industry.

The main advantages are:

- Reduced exposure to common semiconductor industry movements
- Direct comparison between subsectors
- Reduced dependence on external benchmark composition
- Consistency with the equal-weighted research methodology

The benchmark must be constructed using information available at each historical portfolio formation date.

This is a project-specific semiconductor benchmark rather than a representation of the entire historical semiconductor market.

### 1.4 Forward Relative Returns

The primary forecasting horizon is three months.

The cumulative forward subsector return is:

$$
R^{(3m)}_{s,t}
=
\prod_{k=1}^{3}(1+R_{s,t+k})-1
$$

The cumulative forward benchmark return is:

$$
R^{(3m)}_{B,t}
=
\prod_{k=1}^{3}(1+R_{B,t+k})-1
$$

The forward relative return is:

$$
r^{rel}_{s,t}
=
R^{(3m)}_{s,t}-R^{(3m)}_{B,t}
$$

Positive relative returns indicate subsector outperformance, while negative relative returns indicate subsector underperformance.

Both continuous relative returns and binary outperformance labels are retained.

The continuous returns are required for subsequent information coefficient and portfolio performance evaluation.

### 1.5 Binary Prediction Target

Bayesian logistic regression requires a binary target variable.

Define:

$$
y_{s,t}
=
\mathbb{1}(r^{rel}_{s,t}>0)
$$

Equivalently:

$$
y_{s,t}
=
\begin{cases}
1 & \text{if } R^{(3m)}_{s,t}>R^{(3m)}_{B,t}\\
0 & \text{otherwise}
\end{cases}
$$

where:

- $y_{s,t}=1$ indicates subsector outperformance.
- $y_{s,t}=0$ indicates subsector underperformance or equal performance.

The model estimates:

$$
P(y_{s,t}=1\mid X_{s,t})
$$

where $X_{s,t}$ represents all eligible forecasting features available for subsector s at forecast date t.

### 1.6 Forecast Frequency

| Parameter | Specification |
|---|---|
| Forecast frequency | Monthly |
| Forecast horizon | Three months |
| Return definition | USD total returns |
| Prediction target | Binary relative outperformance |
| Subsector weighting | Equal weighted |
| Benchmark weighting | Equal weighted across subsectors |
| Prediction universe | Five semiconductor subsectors |

Monthly forecasting allows the model to incorporate changes in analyst expectations and market conditions while retaining the latest publicly available quarterly fundamental information.

The three-month forecasting horizon is intended to allow sufficient time for fundamental information to be reflected in stock performance.

Because forecasts are generated monthly, consecutive three-month return windows overlap. This introduces statistical dependence that must be considered during estimation and evaluation.

---

## 2. Forecasting Features

### 2.1 Feature Construction Overview

The feature construction process uses signals already calculated and evaluated in previous sections of the project.

It is not necessary to recalculate the original 79 company-level signals or repeat the previous exploratory analysis.

Only signals retained through the existing economic and exploratory analysis process are eligible for inclusion, subject to coverage, comparability and non-redundancy requirements.

Three primary feature sets are constructed:

| Feature Set | Description |
|---|---|
| Standalone | Retained within-subsector signals |
| Cross-subsector | Retained cross-subsector supply-demand signals |
| Temporal | Features derived from retained temporal relationships |

All features must be available at the forecast date.

### 2.2 Within-Subsector Signals

Within-subsector signals represent fundamental and financial conditions within each semiconductor subsector.

These signals are taken from the existing standardized and aggregated research panels.

Previously finalized Retain/Deprioritize decisions remain unchanged.

The objective is to capture economic conditions that may influence future relative stock performance, including:

- Changes in demand
- Revenue growth and acceleration
- Inventory absorption
- Inventory efficiency
- Profitability
- Investment and capacity expansion
- Analyst expectations
- Analyst uncertainty
- Valuation, where included
- Market momentum, where included

Signals should not automatically be included merely because they are available.

The forecasting feature registry determines the final parsimonious model inputs.

### 2.3 Cross-Subsector Signals

Cross-subsector signals capture differences in economic conditions across different parts of the semiconductor supply chain.

Examples include:

- Differences between downstream demand growth and upstream revenue growth
- Differences in inventory absorption
- Differences in capacity investment
- Demand-supply imbalances
- Differences in manufacturing expansion

The retained cross-subsector signals from the previous exploratory analysis remain eligible forecasting features.

An important distinction is made between:

1. Retaining an imbalance signal as a standalone explanatory variable
2. Retaining a temporal relationship involving that imbalance signal

A signal may still contain information about future stock returns even if it does not reliably predict future fundamental conditions.

Therefore, deprioritizing an imbalance relationship during temporal modelling does not automatically exclude the underlying imbalance signal from probabilistic forecasting.

Each cross-subsector signal must be mapped to the subsector or subsectors for which its economic interpretation is relevant.

### 2.4 Temporal Relationship Features

The temporal supply chain modelling section investigated 52 relationships and retained 11 for further research.

These consist of six statistically supported relationships and five exploratory relationships.

| ID | Source Signal | Target Signal | Lag | Priority |
|---|---|---|---|---|
| TR-W02 | Hyperscaler CAPEX revisions | Hyperscaler CAPEX growth | 1Q | Secondary |
| TR-W03 | Chip design inventory absorption | Chip design gross margin change | 1Q | High |
| TR-W04 | Chip design revenue revisions | Chip design revenue growth | 1Q | High |
| TR-W05 | Memory inventory absorption | Memory gross margin change | 1Q | High |
| TR-W06 | Memory CAPEX growth | Memory PP&E growth | 2Q | Tentative |
| TR-W08 | Memory DIO | Memory revenue growth | 2Q | High |
| TR-W11 | Packaging revenue-PP&E growth gap | Packaging gross margin change | 1Q | Tentative |
| TR-W13 | Equipment revenue revisions | Equipment revenue growth | 1Q | High |
| TR-S05 | Memory FY1 CAPEX revisions | Equipment FY1 revenue revisions | 1M | High |
| TR-S07 | Equipment revenue growth | Memory PP&E growth | 2Q | Secondary |
| TR-S11 | Memory CAPEX acceleration | Equipment FQ1 revenue revisions | 1M | Secondary |

The primary approach is to use the publicly available source signals from these relationships as economically motivated explanatory features for their relevant target subsectors.

#### Example: TR-S05

The temporal analysis identified a positive relationship between memory manufacturers' FY1 CAPEX revisions and equipment manufacturers' subsequent FY1 revenue revisions.

$$
\text{Memory CAPEX revisions}_t
\rightarrow
\text{Equipment revenue revisions}_{t+1}
$$

When forecasting equipment outperformance, current memory CAPEX revisions may therefore provide additional information about future equipment demand expectations.

This allows the equipment forecasting model to incorporate information from another part of the supply chain rather than relying exclusively on equipment-company fundamentals.

#### Temporal Feature Restrictions

- Preserve the predetermined economic lag associated with each relationship.
- Do not use future target values as explanatory features.
- Do not automatically shift a source signal backward by its estimated transmission lag. The source at time t may already be informative about future conditions.
- Any historical lagged feature must have an explicit economic rationale.
- Do not optimize temporal lags using stock return outcomes from the testing period.
- Do not include duplicate features already present in the standalone or cross-subsector feature sets.
- Do not automatically include all 11 relationships as separate model columns.
- Tentative relationships should receive additional scrutiny before inclusion.

Within-subsector relationships may primarily reinforce the economic rationale for existing standalone features rather than introduce new features.

Because hyperscalers are not a prediction target, TR-W02 does not directly generate a forecasting feature for a semiconductor subsector. Any downstream use of its information requires a separately justified mapping.

The purpose of the temporal feature set is to investigate whether genuinely additional leading information improves forecasts.

### 2.5 Traditional Factor Benchmarks

A conventional equity factor model is included as a comparison.

The purpose is to determine whether semiconductor-specific economic signals provide predictive information beyond commonly used market factors.

| Factor | Potential Feature | Rationale |
|---|---|---|
| Momentum | Three-month historical total return | Recent relative performance |
| Momentum | Twelve-month historical total return | Longer-term price trends |
| Valuation | Earnings yield | Earnings relative to market valuation |
| Valuation | Relative historical P/E | Valuation relative to the company's historical range |

The final traditional factor specification should remain small and economically interpretable.

All factors must use historical information available at the forecast date.

Momentum and valuation features are also eligible as common controls across the supply chain models. When used as controls, their definitions must remain consistent across model comparisons.

### 2.6 Feature Families and Pooled Representation

Different semiconductor subsectors have different economic drivers and retained signals.

Because the primary model pools observations across subsectors, the forecasting dataset must have a consistent feature representation.

Existing signals are organized into economically comparable feature families:

| Feature Family | Economic Interpretation |
|---|---|
| Demand | Changes in realized demand and revenue growth |
| Inventory | Inventory absorption and supply-demand balance |
| Profitability | Changes in gross margins and profitability |
| Capacity Investment | Investment in future productive capacity |
| Market Expectations | Changes in expectations for future performance |
| Analyst Uncertainty | Disagreement and uncertainty in analyst forecasts |
| Valuation | Relative expensiveness of equities |
| Momentum | Historical market performance |
| Cross-Subsector Imbalance | Differences in economic conditions across subsectors |
| Temporal Transmission | Leading information from related subsectors |

The feature registry specifies how compatible signals are mapped into shared feature columns or economic family scores.

Pooling signals requires more than assigning them to the same broad category. Signals should represent sufficiently comparable economic concepts before they share a regression coefficient.

For composite features, signal orientation and weighting must be explicitly defined before model estimation.

For example, a higher DIO value and a higher inventory absorption gap have different economic interpretations. These differences must be considered before combining them into an inventory-related feature.

No feature orientation should be changed merely to improve testing-period results.

The objective is to preserve economically meaningful distinctions while keeping the number of model parameters small relative to the available data.

### 2.7 Forecasting Feature Registry

Create:

`config/forecasting_features.json`

The registry should contain:

| Field | Description |
|---|---|
| Feature ID | Unique feature identifier |
| Feature name | Name used in the forecasting dataset |
| Feature family | Economic feature category |
| Signal source | Original retained signal or signals |
| Source subsector | Subsector providing the information |
| Target subsector | Subsector to which the feature applies |
| Feature set | Standalone, cross-subsector, temporal or traditional |
| Signal orientation | Interpretation of increases and decreases |
| Economic rationale | Reason for considering the feature |
| Frequency | Original signal frequency |
| Availability rule | When the feature becomes observable |
| Lag | Historical lag, where applicable |
| Aggregation rule | Method used to construct shared features |
| Missing-data rule | Treatment of missing observations |
| Related relationship ID | Temporal relationship, where applicable |

The registry is the authoritative specification for forecasting feature construction.

The exact feature mappings will be finalized separately using the existing signal selection configurations, data coverage and temporal relationship selection configuration.

### 2.8 Feature Standardization and Alignment

Use the existing point-in-time standardized equal-weighted subsector signals where appropriate.

Do not recalculate standardization unnecessarily.

If additional transformations or composite feature standardization are required:

- Use only information available during the relevant historical estimation period.
- Estimate any fixed scaling parameters using eligible training observations.
- Apply the same fitted transformations to validation and testing observations.
- Preserve the distinction between raw and standardized signals.
- Do not use full-sample means, standard deviations or extreme-value thresholds.

Quarterly fundamentals may remain unchanged across consecutive monthly forecast dates because no new financial information has been released.

These repeated values are legitimate point-in-time forecasting features, but they must not be interpreted as independent fundamental observations.

### 2.9 Missing-Data Treatment

Missing values may arise from:

- Historical listing dates
- Differences in financial reporting frequency
- Missing analyst coverage
- Insufficient standardization history
- Unavailable fundamental data
- Subsector-specific signal definitions

Distinguish structurally inapplicable signals from genuinely missing observations.

Do not automatically replace missing values with zero or use unrestricted forward filling.

Use the feature registry to define minimum coverage requirements for any composite features.

For the primary model, use eligible complete observations for the finalized feature representation. If this substantially reduces the sample, reconsider the feature specification using analysis-period coverage only.

When comparing model specifications, report performance on a common set of eligible subsector-date observations in addition to each model's individual coverage.

---

## 3. Bayesian Logistic Regression

### 3.1 Model Structure

Three possible modelling structures were considered:

1. Separate models for each subsector
2. A pooled model with shared coefficients and subsector-specific intercepts
3. A hierarchical Bayesian model with partially pooled subsector-specific coefficients

The primary methodology is a pooled Bayesian logistic regression model with subsector-specific intercepts.

The advantages of this approach are:

- Increased effective use of the available historical observations
- Reduced number of parameters relative to separate subsector models
- Ability to capture common economic relationships
- Flexibility to account for different historical outperformance frequencies
- Reduced complexity relative to a hierarchical Bayesian model

The model is:

$$
p_{s,t}
=
\sigma(\alpha_s+\beta^\top X_{s,t})
$$

where:

- $p_{s,t}$ is the probability of subsector outperformance.
- $\alpha_s$ is the subsector-specific intercept.
- $\beta$ is the shared vector of regression coefficients.
- $X_{s,t}$ is the vector of forecasting features.
- $\sigma$ is the logistic function.

There are five subsector-specific intercepts and one shared coefficient vector for each forecasting model.

Do not include a redundant unrestricted global intercept alongside all five subsector intercepts.

The pooled model assumes that economically comparable features have shared effects on the log-odds of relative outperformance.

This assumption is a modelling simplification and may not fully capture differences in subsector business models.

### 3.2 Logistic Function

The logistic function maps the linear combination of explanatory variables into a probability.

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

Therefore:

$$
p_{s,t}
=
\frac{1}{1+\exp(-(\alpha_s+\beta^\top X_{s,t}))}
$$

The corresponding log-odds representation is:

$$
\log\left(\frac{p_{s,t}}{1-p_{s,t}}\right)
=
\alpha_s+\beta^\top X_{s,t}
$$

A positive coefficient indicates that higher values of the associated feature are related to higher estimated log-odds of outperformance, holding the other features constant.

For a one-unit increase in feature j, the associated odds multiplier is:

$$
e^{\beta_j}
$$

For standardized features, this can be interpreted relative to a standardized change in the underlying signal.

### 3.3 Bernoulli Likelihood

The binary outperformance target follows a Bernoulli likelihood.

$$
y_{s,t}\mid X_{s,t},\alpha_s,\beta
\sim
\operatorname{Bernoulli}(p_{s,t})
$$

The likelihood contribution of an individual observation is:

$$
p(y_{s,t}\mid X_{s,t},\alpha_s,\beta)
=
p_{s,t}^{y_{s,t}}
(1-p_{s,t})^{1-y_{s,t}}
$$

The working likelihood across eligible observations is:

$$
L(\alpha,\beta)
=
\prod_{(s,t)\in\mathcal D}
p_{s,t}^{y_{s,t}}
(1-p_{s,t})^{1-y_{s,t}}
$$

The corresponding log-likelihood is:

$$
\log L(\alpha,\beta)
=
\sum_{(s,t)\in\mathcal D}
\left[
y_{s,t}\log p_{s,t}
+
(1-y_{s,t})\log(1-p_{s,t})
\right]
$$

This likelihood treats observations as conditionally independent given the model parameters and features.

However, actual observations may remain dependent due to overlapping forward returns, persistent fundamentals and shared semiconductor industry conditions.

Consequently, the likelihood is a simplifying working model rather than a complete description of the dependence structure.

Posterior uncertainty should be interpreted subject to this limitation.

### 3.4 Prior Distributions

The primary model uses zero-centered Normal priors.

For each standardized feature coefficient:

$$
\beta_j\sim\mathcal N(0,0.5^2)
$$

For each subsector-specific intercept:

$$
\alpha_s\sim\mathcal N(0,1^2)
$$

The priors are initially independent.

#### Coefficient Priors

A zero-centered prior expresses the belief that most individual signals are unlikely to have extremely large predictive effects.

The prior does not assume that a signal is positively or negatively related to future stock performance.

The coefficient prior standard deviation of 0.5 provides regularization by shrinking coefficients toward zero.

This is particularly important due to:

- Small historical sample sizes
- Correlated explanatory variables
- Overlapping return windows
- Persistent fundamental signals
- Potentially redundant economic information

#### Intercept Priors

The subsector-specific intercepts account for differences in historical outperformance frequencies across subsectors.

A zero-centered intercept corresponds to neutral prior log-odds of outperformance when explanatory features are zero.

$$
\sigma(0)=0.5
$$

The intercept prior standard deviation of 1 allows variation in baseline outperformance probabilities while discouraging extreme values.

#### Economic Hypotheses and Priors

Economically informed priors were considered.

For example, a positive prior mean could be assigned to a signal that is expected to improve future economic conditions.

However, the previous economic analysis primarily investigated relationships between fundamental variables rather than relationships between fundamentals and future stock returns.

An improvement in economic conditions does not necessarily result in stock outperformance if the improvement is already reflected in market expectations.

Therefore, the primary model uses neutral, zero-centered priors rather than assuming that fundamental relationships translate directly into stock return relationships.

Economic reasoning is incorporated primarily through feature selection and feature construction.

Economically informed priors may be investigated as a future extension, but they are not part of the primary forecasting methodology.

### 3.5 Prior Predictive Checks

Before estimating the posterior, simulate coefficient and intercept values from their prior distributions.

Use these draws to calculate implied outperformance probabilities.

$$
p^{(m)}_{s,t}
=
\sigma\left(
\alpha_s^{(m)}
+
(\beta^{(m)})^\top X_{s,t}
\right)
$$

The purpose is to determine whether the prior distributions imply economically reasonable probabilities.

In particular, investigate whether the combined prior effects produce excessive probabilities near zero or one.

The initial prior scales may need adjustment depending on the number and magnitude of included features.

Any such adjustment must be justified through prior predictive behavior and analysis-period information before testing.

### 3.6 Posterior Distribution

Using Bayes' rule:

$$
p(\alpha,\beta\mid X,y)
=
\frac{
p(y\mid X,\alpha,\beta)p(\alpha,\beta)
}{
p(y\mid X)
}
$$

Equivalently:

$$
p(\alpha,\beta\mid X,y)
\propto
p(y\mid X,\alpha,\beta)
p(\alpha,\beta)
$$

The posterior distribution combines:

- Prior beliefs about regression coefficients
- Historical evidence from observed relative stock returns
- Uncertainty in the estimated relationships

Unlike a Beta-Bernoulli model, the Bernoulli likelihood with a logistic link and Normal coefficient priors does not produce a standard conjugate posterior distribution.

Consequently, the posterior must be estimated using numerical methods.

The selected methodology is Markov Chain Monte Carlo.

---

## 4. Posterior Estimation

### 4.1 Markov Chain Monte Carlo

Markov Chain Monte Carlo (MCMC) is used to generate samples from the posterior distribution of the model parameters.

The objective is to construct a Markov chain whose stationary distribution is the target posterior:

$$
\pi(\alpha,\beta)
=
p(\alpha,\beta\mid X,y)
$$

After sufficient warm-up and convergence, posterior samples are collected:

$$
\theta^{(1)},\theta^{(2)},\ldots,\theta^{(M)}
$$

where:

$$
\theta=(\alpha,\beta)
$$

These samples are used to approximate posterior expectations:

$$
\mathbb E[g(\theta)\mid D]
\approx
\frac{1}{M}
\sum_{m=1}^{M}g(\theta^{(m)})
$$

MCMC allows posterior inference without requiring an analytical expression for the posterior normalizing constant.

### 4.2 Metropolis-Hastings

Metropolis-Hastings provides the conceptual basis for understanding MCMC sampling.

Given a current parameter state $\theta$, propose a candidate state $\theta'$.

For a symmetric proposal distribution, the acceptance probability is:

$$
a=
\min\left(
1,
\frac{p(\theta'\mid D)}
{p(\theta\mid D)}
\right)
$$

Using Bayes' rule:

$$
a=
\min\left(
1,
\frac{p(D\mid\theta')p(\theta')}
{p(D\mid\theta)p(\theta)}
\right)
$$

The unknown posterior normalizing constant cancels.

The proposal is accepted with probability a. Otherwise, the chain remains at the current state.

Unlike optimization methods, MCMC can accept proposals with lower posterior density, allowing it to explore the distribution rather than merely identify its maximum.

Metropolis-Hastings is included here for theoretical context. It is not the primary implementation algorithm.

### 4.3 Hamiltonian Monte Carlo and NUTS

The primary implementation uses the No-U-Turn Sampler (NUTS), an adaptive Hamiltonian Monte Carlo algorithm.

Hamiltonian Monte Carlo uses gradients of the log-posterior to explore the parameter space more efficiently than random-walk sampling.

NUTS automatically adapts the length of its sampling trajectories and performs parameter adaptation during warm-up.

The model will be implemented using PyMC.

### 4.4 Initial Sampling Configuration

| Parameter | Initial Specification |
|---|---|
| Implementation library | PyMC |
| Sampling algorithm | NUTS |
| Number of chains | 4 |
| Warm-up iterations per chain | 1,000 |
| Retained posterior draws per chain | 2,000 |
| Total retained posterior draws | 8,000 |
| Target acceptance probability | 0.90 |
| Random seed | Fixed and recorded |

These settings are initial computational parameters rather than guarantees of reliable posterior estimation.

If convergence diagnostics indicate sampling problems, additional warm-up, posterior draws or a higher target acceptance probability may be required.

Every adjustment must be documented.

### 4.5 Posterior Convergence Diagnostics

The following diagnostics are used to evaluate sampling quality.

| Diagnostic | Interpretation |
|---|---|
| Trace plots | Whether chains explore similar regions of the posterior |
| R-hat | Agreement between chains |
| Effective sample size | Amount of independent information represented by correlated MCMC samples |
| Divergent transitions | Potential difficulties exploring posterior geometry |
| Monte Carlo standard error | Numerical uncertainty in posterior estimates |

Target approximately:

- R-hat below 1.01
- Adequate bulk and tail effective sample sizes
- No divergent transitions
- Well-mixed trace plots
- Monte Carlo standard errors small relative to posterior uncertainty

These criteria should be assessed collectively.

Poorly converged models must not be treated as reliable simply because they produce posterior samples.

### 4.6 Posterior Coefficient Analysis

For each regression coefficient, report:

- Posterior mean
- Posterior median
- Posterior standard deviation
- 90% credible interval
- Probability that the coefficient is positive
- Probability that the coefficient is negative

For example:

$$
P(\beta_j>0\mid D)
\approx
\frac{1}{M}
\sum_{m=1}^{M}
\mathbb{1}(\beta_j^{(m)}>0)
$$

Posterior coefficient distributions allow uncertainty about signal effects to be evaluated.

A credible interval spanning zero indicates uncertainty about the direction of the coefficient under the specified Bayesian model.

It does not necessarily imply that the underlying economic relationship is absent.

Coefficient interpretation must also consider correlations between explanatory variables and the dependence assumptions of the working likelihood.

### 4.7 Posterior Predictive Probabilities

For a new subsector-date observation $X_{s,t}$, calculate the outperformance probability for every posterior draw:

$$
p^{(m)}_{s,t}
=
\sigma\left(
\alpha_s^{(m)}
+
(\beta^{(m)})^\top X_{s,t}
\right)
$$

The posterior predictive probability is approximated by averaging across posterior draws:

$$
\hat p_{s,t}
=
\frac{1}{M}
\sum_{m=1}^{M}p^{(m)}_{s,t}
$$

This integrates over uncertainty in the estimated model parameters rather than relying on a single coefficient estimate.

Calculate a 90% credible interval for the estimated probability using the 5th and 95th percentiles of:

$$
p^{(1)}_{s,t},\ldots,p^{(M)}_{s,t}
$$

Report for every forecast:

- Posterior mean probability
- Posterior median probability
- Lower credible interval bound
- Upper credible interval bound
- Probability interval width

The credible interval describes uncertainty in the estimated outperformance probability under the model. It is not a prediction interval for future stock returns.

### 4.8 Posterior Predictive Checks

Generate replicated binary outcomes using posterior parameter draws:

$$
\tilde y_{s,t}^{(m)}
\sim
\operatorname{Bernoulli}(p_{s,t}^{(m)})
$$

Compare simulated outcomes with historical analysis-period observations.

Potential checks include:

- Overall outperformance frequency
- Outperformance frequency by subsector
- Distribution of predicted probabilities
- Number of outperforming subsectors per date
- Extreme probabilities
- Persistence in predicted and observed outcomes

These checks help identify whether the model captures important properties of the observed data.

Posterior predictive checks do not replace out-of-sample forecasting evaluation.

---

## 5. Training and Validation

### 5.1 Research Periods

| Period | Dates | Purpose |
|---|---|---|
| Initialization | 2014 | Historical feature initialization |
| Analysis | 2015-2021 | Feature specification, model estimation and chronological validation |
| Testing | 2022-2026 | Out-of-sample forecasting evaluation |

The initialization period is used only where necessary to construct historical features.

The effective training start date depends on the availability of the finalized forecasting features.

The analysis period is used to estimate the Bayesian posterior and finalize modelling assumptions.

The testing period is reserved for out-of-sample evaluation.

### 5.2 Chronological Validation

Because financial observations are time-dependent, random train-test splitting is inappropriate.

Where sample coverage permits, use expanding-window chronological validation within the analysis period.

For each validation window:

1. Estimate the model using the preceding eligible historical observations.
2. Generate posterior predictive probabilities for the subsequent validation observations.
3. Evaluate prediction quality.
4. Advance the training and validation windows chronologically.

All feature transformations and scaling parameters must be estimated using only information eligible for the corresponding training window.

Chronological validation is intended to identify model instability, poor calibration and excessive complexity.

Previous signal engineering and relationship selection used the broader 2015-2021 analysis period. Therefore, validation performed within this same period is a developmental robustness check rather than a fully independent test of the overall research process.

The 2022-2026 testing period remains the primary out-of-sample evaluation.

### 5.3 Fixed Posterior Estimation

The primary forecasting methodology uses a fixed posterior.

After completing analysis-period model specification and validation, estimate the final posterior using all eligible analysis-period training observations.

The resulting posterior distribution remains unchanged throughout the testing period.

For every testing-period forecast:

$$
p_{s,t}
=
p(y_{s,t}=1\mid X_{s,t},D_{\text{analysis}})
$$

New feature values become available over time, so forecast probabilities may change even though the posterior coefficient distribution remains fixed.

Testing-period return outcomes are not used to update the posterior.

Sequential Bayesian updating is a potential extension but is excluded from Version 1 to preserve simplicity and comparability.

### 5.4 Look-Ahead Bias Prevention

The following rules must be enforced:

- All explanatory features must be observable at the forecast date.
- Fundamental signals must respect financial announcement and availability dates.
- Analyst revisions must use historical point-in-time consensus estimates.
- Currency conversions must use appropriate historical exchange rates.
- Market-based features must use prices available by the forecast origin.
- Temporal features must not incorporate future target observations.
- Portfolio eligibility and weights must be determined before the holding period.
- Feature standardization must not use future observations.
- Testing-period observations must not influence feature selection, prior selection or model specification.

Training observations whose three-month forward return windows extend into the testing period must be excluded.

During chronological validation, training labels must be fully observable before the corresponding validation forecast origin.

Testing observations without completely realized three-month return windows must not be included in realized performance evaluation.

These observations may be retained separately as live or unresolved forecasts.

### 5.5 Overlapping Observations and Statistical Dependence

Monthly forecasts with three-month horizons produce overlapping return observations.

In addition, the five subsectors experience common semiconductor industry cycles.

Quarterly fundamentals may also be repeated across consecutive monthly observations.

Therefore, the number of subsector-month rows should not be interpreted as the number of independent observations.

The primary Bayesian logistic regression uses a simplified Bernoulli working likelihood.

This may produce posterior credible intervals that are narrower than justified by the full time-series dependence structure.

To assess robustness:

- Report the number of unique forecast dates.
- Report feature coverage and distinct quarterly fundamental observations.
- Evaluate non-overlapping three-month forecast samples as a sensitivity check.
- Use date-level time-series block bootstrap methods for evaluation uncertainty where sample size permits.
- Avoid treating individual subsector-month observations as independently resampled observations.

MCMC effective sample size measures numerical sampling efficiency. It does not measure the effective number of independent economic observations in the dataset.

### 5.6 Out-of-Sample Testing

Once the forecasting methodology has been finalized, generate predictions throughout the 2022-2026 testing period.

Store:

- Forecast origin
- Subsector
- Model specification
- Posterior predictive probability
- Credible interval
- Realized forward subsector return
- Realized forward benchmark return
- Realized relative return
- Realized binary outcome
- Data availability and eligibility flags

Testing results must not be used to revise the primary specification and subsequently report the same period as an untouched out-of-sample test.

Any later changes based on testing results must be identified as exploratory extensions.

---

## 6. Model Comparison

### 6.1 Beta-Bernoulli Baseline

The simplest probabilistic baseline ignores explanatory features and estimates each subsector's historical probability of outperformance.

For subsector s:

$$
y_{s,t}\mid p_s
\sim
\operatorname{Bernoulli}(p_s)
$$

Specify a uniform Beta prior:

$$
p_s\sim\operatorname{Beta}(1,1)
$$

If the eligible analysis sample contains $k_s$ outperforming observations across $n_s$ total observations, the posterior is:

$$
p_s\mid D
\sim
\operatorname{Beta}
(1+k_s,1+n_s-k_s)
$$

The posterior predictive probability is:

$$
\hat p_s
=
\frac{1+k_s}{2+n_s}
$$

Because the Beta prior is conjugate to the Bernoulli likelihood, this baseline has a closed-form posterior.

No MCMC sampling is required.

The baseline is fixed throughout the testing period.

This model serves as a simple comparison for determining whether conditioning on economic signals improves probabilistic forecasting.

Its independence assumption remains an approximation because historical return windows overlap.

A constant 0.5 probability may also be reported as a naive benchmark. The true historical outperformance frequency need not equal 0.5.

### 6.2 Traditional Factor Model

Estimate a Bayesian logistic regression model using only the approved momentum and valuation features.

The purpose is to determine whether semiconductor-specific supply-demand signals improve forecasting performance relative to conventional equity factors.

Use the same posterior estimation methodology as the primary models.

### 6.3 Model 1: Standalone Signal Model

The first primary model includes retained within-subsector signals and the approved common market controls.

$$
p^{(1)}_{s,t}
=
\sigma(
\alpha_s+\beta_W^\top X^W_{s,t}
+
\beta_C^\top X^C_{s,t}
)
$$

where:

- $X^W$ represents within-subsector economic signals.
- $X^C$ represents common market controls.

This model investigates whether subsector-specific economic conditions contain information about future relative returns.

### 6.4 Model 2: Cross-Subsector Model

The second model extends Model 1 by incorporating retained cross-subsector supply-demand imbalance signals.

$$
p^{(2)}_{s,t}
=
\sigma(
\alpha_s+
\beta_W^\top X^W_{s,t}
+
\beta_C^\top X^C_{s,t}
+
\beta_I^\top X^I_{s,t}
)
$$

where $X^I$ represents cross-subsector imbalance features.

The purpose is to investigate whether economic relationships across the semiconductor supply chain provide incremental forecasting information.

### 6.5 Model 3: Temporal Supply Chain Model

The third model extends Model 2 by incorporating additional temporally informed features.

$$
p^{(3)}_{s,t}
=
\sigma(
\alpha_s+
\beta_W^\top X^W_{s,t}
+
\beta_C^\top X^C_{s,t}
+
\beta_I^\top X^I_{s,t}
+
\beta_T^\top X^T_{s,t}
)
$$

where $X^T$ represents additional features derived from the retained temporal relationships.

The purpose is to determine whether leading information from related subsectors improves forecasts beyond standalone signals and cross-subsector imbalances.

### 6.6 Feature Ablation Study

| Model | Feature Set | Research Objective |
|---|---|---|
| Naive Baseline | Constant probability of 0.5 | Establish a simple reference |
| Beta-Bernoulli | Historical outperformance frequencies | Establish a Bayesian probabilistic baseline |
| Traditional | Momentum and valuation | Evaluate conventional equity signals |
| Model 1 | Traditional controls + within-subsector signals | Evaluate standalone semiconductor economic information |
| Model 2 | Model 1 + cross-subsector imbalances | Evaluate incremental supply-demand information |
| Model 3 | Model 2 + temporal features | Evaluate incremental leading supply chain information |

This nested model comparison is a feature ablation study.

All primary Bayesian logistic regression models should use consistent:

- Prediction targets
- Forecast horizons
- Training periods
- Testing periods
- Prior methodology
- Posterior sampling methodology
- Benchmark definitions
- Evaluation metrics

Coefficients are estimated independently for each model specification.

Differences in model performance should be evaluated on common eligible observations whenever possible.

The objective is not to assume that Model 3 performs best. A simpler model may outperform more complex models if additional supply chain features are redundant or noisy.

---

## 7. Evaluation

### 7.1 Classification Metrics

#### Accuracy

Accuracy measures the proportion of binary outcomes classified correctly.

Define:

$$
\hat y_{s,t}
=
\mathbb{1}(\hat p_{s,t}>0.5)
$$

Then:

$$
\text{Accuracy}
=
\frac{1}{N}
\sum_{i=1}^{N}
\mathbb{1}(\hat y_i=y_i)
$$

Accuracy is useful for evaluating directional predictions but does not distinguish between well-calibrated and poorly calibrated probabilities.

#### ROC-AUC

ROC-AUC measures the model's ability to rank outperforming observations above underperforming observations across different classification thresholds.

An ROC-AUC of 0.5 corresponds to random ranking performance.

Report overall and subsector-specific results where both outcome classes are sufficiently represented.

### 7.2 Probability Forecasting Metrics

#### Brier Score

The Brier score measures the squared difference between predicted probabilities and realized binary outcomes.

$$
\text{Brier Score}
=
\frac{1}{N}
\sum_{i=1}^{N}
(\hat p_i-y_i)^2
$$

Lower values indicate better probability forecasting performance.

The Brier score is a primary evaluation metric.

#### Log Loss

Log loss evaluates the likelihood assigned to realized outcomes.

$$
\text{Log Loss}
=
-\frac{1}{N}
\sum_{i=1}^{N}
\left[
y_i\log\hat p_i+
(1-y_i)\log(1-\hat p_i)
\right]
$$

Lower values indicate better performance.

Log loss penalizes highly confident incorrect predictions more heavily.

#### Probability Calibration

Probability calibration evaluates whether predicted probabilities correspond to observed outperformance frequencies.

For example, among observations assigned a probability of approximately 0.7, approximately 70% should outperform if the forecasts are well calibrated.

Generate:

- Calibration curves
- Predicted probability distributions
- Observed outperformance frequencies by probability bin
- Sample counts within each probability bin

Use sufficiently broad probability bins to avoid misleading conclusions from small samples.

Report calibration for each model and by subsector where supported by the data.

### 7.3 Information Coefficient

The information coefficient measures the cross-sectional relationship between predicted probabilities and realized forward relative returns.

At each forecast date:

$$
IC_t
=
\operatorname{SpearmanCorr}
\left(
\hat p_{s,t},
r^{rel}_{s,t}
\right)
$$

The correlation is calculated across the five semiconductor subsectors.

The mean information coefficient is:

$$
\overline{IC}
=
\frac{1}{T}
\sum_{t=1}^{T}IC_t
$$

A positive mean IC indicates that subsectors assigned higher probabilities of outperformance tend to realize higher relative returns.

Also report Pearson correlation as a supplementary metric.

Due to the small number of prediction targets, monthly cross-sectional IC values may be noisy.

Dates with insufficient eligible subsectors or constant forecasts must be excluded from IC calculation and explicitly reported.

### 7.4 Information Coefficient Information Ratio

The ICIR measures the consistency of the information coefficient over time.

$$
ICIR
=
\frac{\operatorname{Mean}(IC_t)}
{\operatorname{Std}(IC_t)}
$$

A higher positive ICIR indicates more consistent positive cross-sectional predictive relationships.

Report the unannualized ICIR as the primary measure.

Because monthly forecasts have overlapping three-month return horizons, conventional annualization and significance calculations based on independent observations may be misleading.

### 7.5 Portfolio Construction

Construct a simple illustrative research portfolio to evaluate the economic usefulness of the probability forecasts.

At each monthly forecast date:

1. Rank the five semiconductor subsectors by posterior mean outperformance probability.
2. Select the two highest-ranked subsectors.
3. Allocate equal capital across the selected subsectors.
4. Rebalance monthly using only information available at the portfolio formation date.

Use a consistent deterministic rule for probability ties.

The primary portfolio is long-only.

A long-short portfolio may be included as a robustness analysis by going long the highest-ranked subsectors and short the lowest-ranked subsectors, subject to appropriate borrowing and transaction-cost limitations.

Portfolio performance must be calculated from actual non-overlapping monthly holding-period returns.

Do not compound overlapping three-month forward prediction returns as if they were consecutive independent portfolio returns.

The three-month forecasting horizon determines the prediction target, while monthly portfolio rebalancing determines the backtest holding period.

### 7.6 Information Ratio

Let the monthly active portfolio return be:

$$
A_t=R_{P,t}-R_{B,t}
$$

where:

- $R_{P,t}$ is the research portfolio return.
- $R_{B,t}$ is the semiconductor benchmark return.

The monthly information ratio is:

$$
IR=
\frac{\operatorname{Mean}(A_t)}
{\operatorname{Std}(A_t)}
$$

A conventional annualized information ratio is:

$$
IR_{\text{annualized}}
=
\sqrt{12}
\frac{\operatorname{Mean}(A_t)}
{\operatorname{Std}(A_t)}
$$

Report the assumptions underlying annualization and acknowledge that serial dependence can affect its interpretation.

The information ratio evaluates active returns relative to tracking error and is distinct from the information coefficient and ICIR.

### 7.7 Portfolio Performance Metrics

Report:

| Metric | Purpose |
|---|---|
| Cumulative portfolio return | Overall portfolio performance |
| Cumulative benchmark return | Comparison with the semiconductor universe |
| Annualized return | Average annual compounded performance |
| Annualized volatility | Portfolio return variability |
| Mean active return | Average benchmark-relative performance |
| Tracking error | Variability of active returns |
| Information ratio | Active return per unit of tracking error |
| Maximum drawdown | Largest peak-to-trough decline |
| Portfolio turnover | Frequency and magnitude of portfolio weight changes |

Report gross portfolio results and transaction-cost sensitivity.

Transaction-cost assumptions must be explicit and should not be described as actual realized trading costs.

The portfolio backtest is a research evaluation of forecast usefulness rather than a claim that the strategy is immediately implementable.

### 7.8 Robustness Analysis

Evaluate the robustness of the primary results using:

- Non-overlapping three-month forecast origins
- Subsector-specific performance
- Performance across different testing-period years
- Traditional factor benchmarks
- Feature ablation comparisons
- Common-sample comparisons across models
- Market-cap-weighted aggregation as an optional alternative
- Prior-scale sensitivity
- Transaction-cost sensitivity

Robustness specifications should be determined before inspecting testing-period performance.

No robustness check should be used to retrospectively optimize the primary model on the testing period.

### 7.9 Research Limitations

The following limitations must be acknowledged:

- Limited historical observations relative to the potential number of features
- Overlapping forward return windows
- Serial dependence in fundamental signals
- Shared semiconductor industry and macroeconomic exposure
- Simplified conditional independence assumptions
- Use of consolidated company financials rather than detailed segment-level or physical supply data
- Historical changes in company business models and industry structure
- Limited generalizability of a selected 23-company research universe
- Potential survivorship and universe-selection bias
- Uncertainty in cross-subsector temporal relationships
- Potential differences between economic predictability and stock return predictability
- Omission of trading frictions from gross research results

Bayesian modelling provides a framework for incorporating parameter uncertainty and regularization, but does not eliminate these limitations.

Statistical associations and model coefficients should not be interpreted as proven causal relationships.

---

## 8. Results and Visualization

### 8.1 Forecasting Outputs

Produce an organized set of outputs containing:

- Forecasting feature registry
- Forecasting dataset and prediction targets
- Feature coverage diagnostics
- Posterior parameter summaries
- MCMC convergence diagnostics
- Posterior predictive probabilities
- Probability credible intervals
- Analysis-period validation results
- Out-of-sample forecasting results
- Model comparison results
- Information coefficient results
- Portfolio backtest results

All licensed data and derived outputs must remain consistent with the project's existing data storage and Git publication restrictions.

### 8.2 Posterior Visualizations

Generate:

- MCMC trace plots
- Posterior coefficient distributions
- Posterior coefficient credible interval plots
- Posterior predictive checks
- Prior versus posterior comparisons

These visualizations are used to investigate both computational convergence and the economic relevance of estimated model coefficients.

### 8.3 Forecasting Visualizations

Generate:

- Predicted outperformance probabilities over time by subsector
- Predicted probability credible intervals
- Probability calibration curves
- Predicted versus realized subsector rankings
- Probability heatmaps across subsectors and forecast dates
- Model performance comparison charts

### 8.4 Portfolio Evaluation Visualizations

Generate:

- Cumulative portfolio returns versus benchmark
- Cumulative benchmark-relative return
- Portfolio drawdown
- Information coefficient over time
- Rolling information coefficient
- Portfolio turnover
- Gross and transaction-cost-adjusted results

### 8.5 Final Research Conclusions

The final analysis should investigate:

1. Whether Bayesian logistic regression produces better probability forecasts than the naive and Beta-Bernoulli baselines.
2. Whether semiconductor-specific fundamental signals improve forecasting beyond momentum and valuation.
3. Whether cross-subsector supply-demand imbalances contribute incremental predictive information.
4. Whether retained temporal supply chain relationships improve forecasting performance.
5. Which economic feature families exhibit the strongest posterior associations with future relative returns.
6. Whether model performance is consistent across subsectors and historical periods.
7. Whether the probability forecasts translate into positive benchmark-relative performance.
8. How data limitations and model uncertainty affect the interpretation of the results.

The research objective is to evaluate the usefulness of semiconductor supply chain modelling rather than demonstrate that a particular model must outperform.

Negative or inconclusive findings remain valid research results.

---

## 9. Implementation Structure

### Configuration

- `config/forecasting_config.json`
- `config/forecasting_features.json`
- `config/forecasting_model_config.json`

### Source Code

- `src/forecasting/config.py`
- `src/forecasting/targets.py`
- `src/forecasting/features.py`
- `src/forecasting/dataset.py`
- `src/forecasting/baselines.py`
- `src/forecasting/bayesian_logistic.py`
- `src/forecasting/posterior_diagnostics.py`
- `src/forecasting/predict.py`
- `src/forecasting/evaluation.py`
- `src/forecasting/backtesting.py`
- `src/forecasting/visualization.py`
- `src/forecasting/reporting.py`
- `src/forecasting/run_dataset_preparation.py`
- `src/forecasting/run_model_estimation.py`
- `src/forecasting/run_out_of_sample.py`

### Outputs

- `data/forecasting/targets/`
- `data/forecasting/features/`
- `data/forecasting/models/`
- `data/forecasting/posteriors/`
- `data/forecasting/predictions/`
- `data/forecasting/evaluation/`
- `data/forecasting/backtests/`
- `data/forecasting/diagnostics/`

### Entry Points

1. `python3 src/forecasting/run_dataset_preparation.py`
2. `python3 src/forecasting/run_model_estimation.py`
3. `python3 src/forecasting/run_out_of_sample.py --approve-testing`

The implementation must be reproducible, tested and configuration-driven.

Existing data collection, preprocessing, signal engineering, aggregation and temporal modelling outputs should remain unchanged.

The forecasting feature registry must be finalized before implementing the primary Bayesian forecasting pipeline.
