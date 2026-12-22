# Option Pricing & Hedging Risk Simulation

## 1. Executive Summary

Option pricing and hedging risk analysis are important applications of Monte Carlo simulation. This project applies Geometric Brownian Motion (GBM) to simulate asset price dynamics, value European and Asian options, and assess dynamic delta hedging performance.

Pricing accuracy and computational efficiency are evaluated through analytical benchmarks, model validation, convergence testing, and variance reduction techniques. Hedging risk is examined under different rebalancing frequencies, transaction costs, volatility assumptions, and contract characteristics.

The results demonstrate that variance reduction improves pricing precision, while dynamic delta hedging substantially reduces P&L volatility. However, transaction costs and volatility misspecification can materially affect hedging performance.

### Key Research Questions

1. How can Monte Carlo simulation be used to price European and path-dependent Asian options?

2. How can model validation, convergence testing, and variance reduction improve pricing reliability and computational efficiency?

3. How do rebalancing frequency, transaction costs, volatility assumptions, and contract characteristics affect dynamic delta hedging performance?

## 2. Model Assumptions & Simulation Methodology

### 2.1 Baseline Model Parameters

The baseline model assumes a non-dividend-paying asset following
Geometric Brownian Motion (GBM) with constant volatility and
continuous risk-free compounding.

| Parameter | Baseline Value |
|---|---:|
| Initial Spot Price | USD 100 |
| Strike Price | USD 100 |
| Time to Maturity | 1 year |
| Annualized Volatility | 20% |
| Risk-free Rate | 4% |
| Physical Drift | 8% |
| Dividend Yield | 0% |
| Trading Steps | 252 |
| Monte Carlo Paths | 50,000 per measure |
| Random Seed | 42 |
| Confidence Level | 95% |

These parameters serve as the baseline for pricing, validation,
and hedging experiments. Individual assumptions are adjusted
where required for convergence testing and sensitivity analysis.

### 2.2 Geometric Brownian Motion

The underlying asset price follows the stochastic differential
equation:

$$
dS_t = aS_t dt + \sigma S_t dW_t
$$

where $a$ is the annualized price drift, $\sigma$ is the
annualized volatility, and $W_t$ is a standard Brownian motion
under the corresponding probability measure.

Asset prices are simulated using the exact GBM transition:

$$
S_{t+\Delta t} = S_t \exp\left[\left(a-\frac{\sigma^2}{2}\right)\Delta t + \sigma\sqrt{\Delta t}Z_t\right]
$$

where the standardized random shocks follow:

$$
Z_t \sim \mathcal{N}(0,1)
$$

The random shocks are independent across time steps and simulation
paths within each probability measure.

The exact transition preserves positive asset prices and avoids
time-discretization bias in the GBM price process at the simulated
observation dates.

Two probability measures are considered:

| Probability Measure | Price Drift | Application |
|---|---:|---|
| Risk-neutral (Q) | 4% | Derivative pricing and statistical validation |
| Physical (P) | 8% | Hedging performance and risk assessment |

Under the risk-neutral measure, the price drift is:

$$
a_Q = r - q
$$

Under the physical measure, the price drift is:

$$
a_P = \mu
$$

where $r$ is the risk-free rate, $q$ is the dividend yield,
and $\mu$ is the assumed expected annualized asset return.

Common random numbers are applied across both measures to reduce
sampling noise when comparing simulated outcomes.

### 2.3 Simulated Asset Price Dynamics

The theoretical expected asset price under GBM is:

$$
E[S_t] = S_0 e^{at}
$$

The following figure compares simulated price dynamics under
the risk-neutral and physical measures.

![GBM Simulated Asset Price Paths](figures/01_gbm_price_paths.png)

**Figure 1.** Simulated GBM price paths and theoretical expectations
under both probability measures. Each panel displays 200 paths,
while the 5th and 95th percentile boundaries are calculated using
all 50,000 simulated paths.

The higher physical drift produces a higher expected terminal
asset price. Both measures share the same volatility assumption.

![Terminal Asset Price Distribution](figures/02_terminal_price_distribution.png)

**Figure 2.** Simulated terminal asset price distributions and
theoretical lognormal distributions under both probability measures.

The simulated terminal price statistics are consistent with
their theoretical benchmarks.

| Terminal Price Metric | Risk-neutral (Q) | Physical (P) |
|---|---:|---:|
| Theoretical Mean | 104.0811 | 108.3287 |
| Simulated Mean | 104.1101 | 108.3589 |
| Theoretical Standard Deviation | 21.0261 | 21.8842 |
| Simulated Standard Deviation | 21.0427 | 21.9014 |

Statistical validation of terminal price moments and log-return
statistics passed under both measures. These results support
the numerical consistency of the GBM simulation engine used
in subsequent pricing and hedging experiments.

## 3. European & Asian Option Pricing

### 3.1 European Option Pricing

European options can only be exercised at maturity. Their terminal
payoffs depend on the final underlying asset price.

The call and put payoffs are defined as:

$$
H_{\mathrm{call}} = \max(S_T-K,0)
$$

$$
H_{\mathrm{put}} = \max(K-S_T,0)
$$

Under risk-neutral valuation, the option price equals the
discounted expected payoff:

$$
V_0 = e^{-rT} E_Q[H]
$$

The Monte Carlo price estimator is:

$$
\hat{V}_0 = \frac{e^{-rT}}{N}\sum_{j=1}^{N} H_j
$$

where $N$ is the number of simulation paths and $H_j$ is the
terminal payoff of path $j$.

For European options, the Black-Scholes model provides analytical
pricing benchmarks.

With zero dividend yield, the analytical call and put prices are:

$$
C_0 = S_0\Phi(d_1)-Ke^{-rT}\Phi(d_2)
$$

$$
P_0 = Ke^{-rT}\Phi(-d_2)-S_0\Phi(-d_1)
$$

where

$$
d_1 = \frac{\ln(S_0/K)+(r+\frac{1}{2}\sigma^2)T}{\sigma\sqrt{T}}
$$

$$
d_2 = d_1-\sigma\sqrt{T}
$$

and $\Phi$ denotes the cumulative distribution function of the
standard normal distribution.

The baseline Monte Carlo pricing results are compared with
the analytical benchmarks below.

| Option Type | Monte Carlo Price | Black-Scholes Price | Relative Error |
|---|---:|---:|---:|
| European Call | 9.9263 | 9.9251 | 0.0125% |
| European Put | 5.9774 | 6.0040 | 0.4431% |

All option prices are expressed in USD per option.

![European Option Pricing](figures/03_european_option_pricing.png)

**Figure 3.** European option pricing results, analytical benchmarks,
and statistical diagnostics.

Both analytical prices fall within their respective 95% Monte Carlo
confidence intervals, supporting the numerical accuracy of the
baseline pricing model.

### 3.2 Option Price Sensitivity

Option values depend on the underlying asset price, strike price,
volatility, time to maturity, and interest rates.

The following surface illustrates the joint effect of the underlying
asset price and volatility on European call valuation.

![Option Price Surface](figures/04_option_price_surface.png)

**Figure 4.** Black-Scholes European call price surface across
underlying asset prices and volatility levels.

Holding other parameters constant, call option values increase with
the underlying asset price and volatility. The nonlinear price
surface illustrates the importance of monitoring both directional
exposure and volatility risk.

### 3.3 Asian Option Pricing

Unlike European options, Asian option payoffs depend on the average
underlying asset price over a specified observation period.

This project considers fixed-strike Asian options using arithmetic
and geometric averaging.

The arithmetic average is defined as:

$$
A_T = \frac{1}{M}\sum_{i=1}^{M} S_{t_i}
$$

The geometric average is defined as:

$$
G_T = \exp\left(\frac{1}{M}\sum_{i=1}^{M}\ln S_{t_i}\right)
$$

where $M$ is the number of monitoring observations.

For the baseline model, both averages are calculated using
252 daily observations, excluding the initial spot price.

Asian option payoffs are calculated as:

$$
H_{\mathrm{call}} = \max(X_T-K,0)
$$

$$
H_{\mathrm{put}} = \max(K-X_T,0)
$$

where $X_T$ represents either the arithmetic or geometric average.

The discounted payoff estimator is applied to each simulated
price path. Under GBM, discrete geometric Asian options have
an analytical pricing solution, while arithmetic Asian options
generally require numerical approximation or simulation.

| Option Type | Monte Carlo Price | Analytical Benchmark |
|---|---:|---:|
| Arithmetic Asian Call | 5.5310 | N/A |
| Arithmetic Asian Put | 3.5838 | N/A |
| Geometric Asian Call | 5.3241 | 5.3320 |
| Geometric Asian Put | 3.7104 | 3.7095 |

![Asian Option Pricing](figures/05_asian_option_pricing.png)

**Figure 5.** European and Asian option pricing comparison and
the effect of averaging on price distributions.

Under the baseline assumptions, both arithmetic and geometric Asian
options are less expensive than their European counterparts.
Averaging reduces the variability of the reference price and,
in these experiments, lowers payoff dispersion.

The standard deviation of the underlying reference price decreases
from 21.04 for the terminal asset price to 11.93 for the arithmetic
average and 11.81 for the geometric average.

The arithmetic and geometric average price distributions nearly
overlap because both averages are derived from the same simulated
paths and exhibit similar means and standard deviations under
the baseline assumptions.

The arithmetic-geometric mean inequality also implies:

$$
A_T \geq G_T
$$

Consequently, the arithmetic Asian call is at least as valuable
as the corresponding geometric Asian call, while the arithmetic
Asian put is no more valuable than the geometric Asian put.

### 3.4 Option Greeks

Option Greeks measure the sensitivity of option values to changes
in underlying risk factors.

This project focuses on Delta, Gamma, and Vega.

| Greek | Definition | Risk Interpretation |
|---|---|---|
| Delta | First-order spot sensitivity | Directional exposure |
| Gamma | Second-order spot sensitivity | Curvature and delta instability |
| Vega | Volatility sensitivity | Exposure to volatility changes |

Their mathematical definitions are:

$$
\Delta = \frac{\partial V}{\partial S}
$$

$$
\Gamma = \frac{\partial^2 V}{\partial S^2}
$$

$$
\mathrm{Vega} = \frac{\partial V}{\partial \sigma}
$$

![Option Greeks Profiles](figures/07_option_greeks_profiles.png)

**Figure 7.** Black-Scholes option Greek profiles illustrating
directional exposure, curvature, and volatility sensitivity.

Delta provides the basis for constructing a directional hedge.
However, Delta changes with market conditions and time to maturity,
creating residual exposure that requires periodic rebalancing.

Gamma and Vega provide additional insight into the limitations
of delta hedging and the impact of volatility assumptions.
These relationships form the basis of the hedging risk experiments
in Sections 6–8.

## 4. Pricing Validation & Convergence Analysis

### 4.1 Statistical Pricing Validation

Monte Carlo pricing estimates are subject to sampling uncertainty.
Analytical benchmarks are used to assess pricing accuracy for
European and geometric Asian options.

Let the discounted payoff of simulation path $j$ be:

$$
Y_j = e^{-rT}H_j
$$

The standard error of the Monte Carlo estimator is calculated as:

$$
SE = \frac{s_Y}{\sqrt{N}}
$$

where $s_Y$ is the sample standard deviation of discounted payoffs.

The approximate 95% confidence interval is:

$$
CI_{0.95} = \left[\hat{V}_0-1.96SE,\ \hat{V}_0+1.96SE\right]
$$

Pricing accuracy is assessed using the standardized pricing error:

$$
Z = \frac{\hat{V}_0-V_{\mathrm{analytical}}}{SE}
$$

An analytical benchmark within the confidence interval is classified
as PASS. An estimate outside the interval is classified as REVIEW
and requires further interpretation.

All baseline European and geometric Asian pricing estimates passed
the statistical benchmark tests.

#### Put-Call Parity Validation

For non-dividend-paying European options, put-call parity requires:

$$
C_0-P_0 = S_0-Ke^{-rT}
$$

Since call and put prices are estimated using shared simulation paths,
their pricing errors are dependent. The standard error of the
paired price difference therefore incorporates payoff covariance:

$$
SE_{\mathrm{paired}} = \sqrt{\frac{s_C^2+s_P^2-2s_{CP}}{N}}
$$

where $s_C^2$ and $s_P^2$ are the sample variances of discounted
call and put payoffs, and $s_{CP}$ is their sample covariance.

Ignoring this dependence would underestimate the standard error
of the baseline put-call parity residual by 15.76%.

The paired statistical test passed, supporting consistency
between the simulated call and put prices.

### 4.2 Cross-Scenario Pricing Consistency

Pricing consistency is further examined across different
moneyness, volatility, and maturity assumptions.

The analysis includes 14 unique parameter combinations,
covering analytical pricing comparisons, numerical identities,
and limiting conditions.

![Option Pricing Consistency](figures/06_pricing_consistency.png)

**Figure 6.** Cross-scenario pricing consistency and analytical
benchmark validation.

The validation results are summarized below.

| Validation Category | PASS | REVIEW | FAIL |
|---|---:|---:|---:|
| Numerical | 342 | 0 | 0 |
| Boundary Conditions | 12 | 0 | 0 |
| Statistical | 230 | 4 | 0 |
| **Total** | **584** | **4** | **0** |

Among 56 unique analytical pricing comparisons, 52 benchmarks fall
within their estimated 95% confidence intervals, producing an
empirical coverage rate of 92.86%.

All numerical and boundary checks passed. The four statistical
REVIEW results reflect deviations beyond the nominal confidence
interval rather than confirmed implementation errors.

Since common random numbers are used across scenarios, empirical
coverage is interpreted descriptively rather than as an
independent binomial test.

### 4.3 Monte Carlo Convergence Analysis

Monte Carlo estimation error generally decreases as the number
of independent simulation paths increases.

For payoff distributions with finite variance, the theoretical
standard error convergence rate is:

$$
SE \propto N^{-1/2}
$$

Convergence is examined using six simulation sizes:

- 1,000 paths
- 5,000 paths
- 10,000 paths
- 25,000 paths
- 50,000 paths
- 100,000 paths

Each experiment is repeated across five random seeds.
Nested samples are used within each seed to maintain consistency
across different simulation sizes.

Empirical pricing accuracy is measured using root mean squared
error across seeds:

$$
RMSE = \sqrt{\frac{1}{J}\sum_{j=1}^{J}\left(\hat{V}_j-V_{\mathrm{analytical}}\right)^2}
$$

where $J$ is the number of independent random seeds.

The convergence rate is estimated using a log-log regression:

$$
\ln(SE_N) = \alpha + \beta\ln(N) + \epsilon
$$

The theoretical convergence slope is minus 0.50.

![Monte Carlo Convergence Analysis](figures/08_monte_carlo_convergence.png)

**Figure 8.** Monte Carlo pricing convergence, standard error
reduction, and empirical accuracy across simulation sizes.

| Option Type | Mean SE at 1,000 Paths | Mean SE at 100,000 Paths | Estimated SE Slope |
|---|---:|---:|---:|
| European Call | 0.4580 | 0.0457 | -0.5003 |
| European Put | 0.2876 | 0.0285 | -0.5009 |
| Geometric Asian Call | 0.2457 | 0.0240 | -0.5043 |
| Geometric Asian Put | 0.1767 | 0.0177 | -0.4988 |

Increasing the simulation size from 1,000 to 100,000 paths
reduces the average standard error by approximately 90% for
these four contracts, consistent with the theoretical rate.

Empirical RMSE is more variable across sample sizes because
it is estimated using only five independent replications.

These results support the expected convergence behavior of the
Monte Carlo pricing engine.

### 4.4 Rare-Event Sampling Diagnostics

Standard Monte Carlo simulation can become inefficient when
positive option payoffs occur with very low probability.

A deep out-of-the-money geometric Asian call is examined
to illustrate this limitation.

Its analytical price is approximately USD 0.004497, with a
risk-neutral exercise probability of approximately 0.1381%.

At 1,000 simulation paths, the expected number of positive
payoffs is only 1.38.

![Rare-Event Sampling Analysis](figures/09_rare_event_sampling.png)

**Figure 9.** Rare-event pricing accuracy, positive payoff frequency,
and convergence behavior across simulation sizes.

| Simulation Paths | Mean Positive Payoff Count | Relative Pricing RMSE |
|---:|---:|---:|
| 1,000 | 1.0 | 66.09% |
| 5,000 | 6.0 | 50.86% |
| 10,000 | 13.4 | 41.00% |
| 25,000 | 34.0 | 16.18% |
| 50,000 | 61.8 | 19.51% |
| 100,000 | 136.8 | 10.09% |

One experiment with 1,000 paths produces no positive payoffs,
resulting in a zero price estimate and zero estimated standard
error despite a positive analytical option value.

This illustrates why a small estimated standard error does not
necessarily indicate reliable pricing when rare events are
insufficiently sampled.

Although accuracy generally improves with additional simulation
paths, rare-event pricing remains considerably less efficient
than ordinary option valuation.

These findings motivate the use of importance sampling and
other variance reduction techniques in the following section.

## 5. Variance Reduction & Computational Efficiency

Increasing the number of Monte Carlo paths improves pricing
precision but requires additional computational resources.
Variance reduction techniques aim to improve estimation
efficiency without increasing the simulation budget.

Three techniques are examined in this project:
Antithetic Variates, Control Variates, and Importance Sampling.

### 5.1 Antithetic Variates

Antithetic Variates generate negatively dependent simulation
paths by pairing each random shock with its opposite:

$$
Z \sim \mathcal{N}(0,1), \qquad Z^{+}=Z, \qquad Z^{-}=-Z
$$

For a total simulation budget of $N=2M$ paths, the pricing
estimator is constructed from $M$ independent pairs:

$$
\hat{V}_{\mathrm{AV}} = \frac{1}{M}\sum_{j=1}^{M}\frac{Y_j^{+}+Y_j^{-}}{2}
$$

where $Y_j^{+}$ and $Y_j^{-}$ are the discounted payoffs
generated by the paired paths.

When paired payoffs are negatively correlated, averaging them
reduces estimator variance.

Standard errors are calculated using the independent pair
averages rather than treating all individual paths as
independent observations.

### 5.2 Control Variates

Control Variates use a correlated random variable with a known
expectation to reduce pricing uncertainty.

The adjusted pricing estimator is:

$$
\hat{V}_{\mathrm{CV}} = \bar{X}-\beta\left(\bar{Y}-E[Y]\right)
$$

where $X$ is the discounted target payoff, $Y$ is the control
variable, and $\beta$ is the adjustment coefficient.

The theoretical variance-minimizing coefficient is:

$$
\beta^{*} = \frac{\mathrm{Cov}(X,Y)}{\mathrm{Var}(Y)}
$$

Two control variables are selected based on contract characteristics.

| Target Contract | Control Variable | Known Expectation |
|---|---|---|
| European Call and Put | Discounted terminal asset price | Risk-neutral expected discounted spot |
| Arithmetic Asian Call and Put | Discounted geometric Asian payoff | Analytical geometric Asian price |

The geometric Asian payoff is particularly effective as a control
variable because it is highly correlated with the corresponding
arithmetic Asian payoff.

To separate coefficient estimation from option pricing, 10% of
the total simulation budget is allocated to an independent pilot
sample. The remaining 90% is used for adjusted pricing.

The pilot allocation is included in the total path budget to
ensure a fair comparison with plain Monte Carlo.

### 5.3 Variance Reduction Efficiency

Variance reduction experiments are conducted using three
simulation budgets of 10,000, 50,000, and 100,000 paths,
with five random seeds at each budget.

The root mean squared standard error across seeds is:

$$
SE_{\mathrm{RMS}} = \sqrt{\frac{1}{J}\sum_{j=1}^{J}SE_j^2}
$$

Standard error reduction is measured relative to plain
Monte Carlo under the same simulation budget:

$$
SE_{\mathrm{reduction}} = 1-\frac{SE_{\mathrm{method}}}{SE_{\mathrm{plain}}}
$$

The variance reduction ratio is:

$$
VRR = \frac{SE_{\mathrm{plain}}^2}{SE_{\mathrm{method}}^2}
$$

Both efficiency metrics use RMS standard errors when
aggregated across random seeds.

![Variance Reduction Efficiency](figures/10_variance_reduction_efficiency.png)

**Figure 10.** Standard error reduction across option contracts
under an equal budget of 100,000 simulation paths.

| Contract | Antithetic Variates | Control Variates |
|---|---:|---:|
| European Call | 27.45% | 58.26% |
| European Put | 25.47% | 33.06% |
| Arithmetic Asian Call | 28.86% | 97.12% |
| Arithmetic Asian Put | 24.62% | 97.37% |
| Geometric Asian Call | 28.66% | N/A |
| Geometric Asian Put | 25.07% | N/A |

Antithetic Variates reduce standard errors by approximately
25–29% across the six tested contracts.

Control Variates achieve substantially greater improvements
for arithmetic Asian options. The correlation between arithmetic
and geometric discounted payoffs exceeds 0.999 in both cases.

These results demonstrate the importance of selecting a control
variable that closely reflects the target payoff structure.

The observed efficiency gains concern statistical precision
under equal simulation budgets, rather than guaranteed
reductions in execution time.

### 5.4 Importance Sampling

As demonstrated in Section 4.4, plain Monte Carlo can be
inefficient when positive payoffs occur with very low probability.

Importance Sampling increases the frequency of such outcomes
by sampling from an alternative probability distribution and
correcting the resulting estimates through likelihood weights.

The geometric average under GBM follows a lognormal distribution.
Its logarithm can be represented as:

$$
\ln G_T = m_G+\sqrt{v_G}Z
$$

where $m_G$ and $v_G$ are the analytical mean and variance
of the log-geometric average.

Instead of sampling from the original standard normal
distribution, a shifted proposal distribution is used:

$$
Z_\theta \sim \mathcal{N}(\theta,1)
$$

The likelihood ratio correcting the distribution shift is:

$$
L(Z_\theta) = \exp\left(-\theta Z_\theta+\frac{\theta^2}{2}\right)
$$

The resulting importance sampling estimator is:

$$
\hat{V}_{\mathrm{IS}} = \frac{e^{-rT}}{N}\sum_{j=1}^{N}L(Z_{\theta,j})H(Z_{\theta,j})
$$

The weighting adjustment preserves the original risk-neutral
pricing expectation while allocating more samples to
payoff-relevant regions.

A deep OTM geometric Asian call is used to evaluate five
proposal shifts: 0, 1, 2, 3, and 4.

The comparison uses direct sampling from the geometric average
distribution for both plain Monte Carlo and Importance Sampling,
ensuring a matched sampling framework.

![Importance Sampling Analysis](figures/11_importance_sampling_analysis.png)

**Figure 11.** Importance Sampling efficiency, pricing accuracy,
exercise probability, and weighted payoff effective sample size.

The following results are obtained at 100,000 samples per shift.

| Metric | Plain Monte Carlo | Importance Sampling (Shift = 3) |
|---|---:|---:|
| Mean Option Price | 0.004457 | 0.004484 |
| Mean Standard Error | 0.000529 | 0.000018 |
| Variance Reduction Ratio | 1.00 | 852.10 |
| Proposal Exercise Probability | 0.1406% | 50.1830% |
| Weighted Payoff ESS | 72 | 37,624 |

A proposal shift of 3 achieves the largest estimated variance
reduction ratio among the tested shifts.

Although the proposal exercise probability increases to over 50%,
the likelihood-weighted estimate of the original risk-neutral
exercise probability remains close to its theoretical value
of 0.1381%.

The weighted payoff effective sample size measures the
concentration of payoff contributions:

$$
ESS = \frac{\left(\sum_{j=1}^{N}U_j\right)^2}{\sum_{j=1}^{N}U_j^2}
$$

where $U_j$ is the likelihood-weighted discounted payoff.

The substantial increase in ESS indicates that pricing estimates
are supported by a broader distribution of meaningful payoff
contributions. This metric does not represent the actual
number of independent simulation paths.

A further increase in the proposal shift does not necessarily
improve estimation efficiency. Proposal selection must balance
the frequency of positive payoffs against likelihood-weight
variability.

All 25 structural and numerical validation checks passed.
Supplementary tests also confirmed the consistency of antithetic
pairing, control variate allocation, and likelihood weighting.
