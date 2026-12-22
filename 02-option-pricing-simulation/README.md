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

## 6. Dynamic Delta Hedging & Rebalancing Risk

### 6.1 Dynamic Delta Hedging Methodology

Delta hedging aims to offset the first-order exposure of an
option position to changes in the underlying asset price.

This project considers a short European call position hedged
by dynamically holding shares of the underlying asset and
maintaining a cash account.

The initial hedge position is determined by the Black-Scholes
call Delta:

$$
\Delta_0 = \Phi(d_1)
$$

The initial cash balance is:

$$
B_0 = C_0-\Delta_0 S_0
$$

where $C_0$ is the option premium received and $\Delta_0 S_0$
is the cost of establishing the initial stock position.

At each rebalancing date, Delta is recalculated based on the
current asset price and remaining time to maturity.

The cash account evolves according to:

$$
B_i = B_{i-1}e^{r\Delta t_i}-(\Delta_i-\Delta_{i-1})S_i
$$

Stock purchases and sales are financed through the cash account,
forming a self-financing hedging strategy in the absence of
transaction costs.

At maturity, the stock position is liquidated and the option
payoff is settled. Terminal hedging P&L is calculated as:

$$
\Pi_T = B_{M-1}e^{r\Delta t_M}+\Delta_{M-1}S_T-\max(S_T-K,0)
$$

where $M$ is the number of simulation steps and $\Delta_{M-1}$
is the stock position held immediately before maturity.

For comparison, the terminal P&L of an unhedged short call is:

$$
\Pi_T^{\mathrm{unhedged}} = C_0e^{rT}-\max(S_T-K,0)
$$

Hedging performance is primarily evaluated under the physical
measure, while risk-neutral simulations are used for supplementary
statistical validation.

### 6.2 Hedging Performance & Risk Assessment

Hedging performance is assessed using the distribution of
terminal P&L, including its mean, standard deviation, root mean
squared error, Value at Risk, and Expected Shortfall.

Hedging RMSE measures the deviation of terminal P&L from
the perfect replication target of zero:

$$
RMSE = \sqrt{\frac{1}{N}\sum_{j=1}^{N}\Pi_{T,j}^{2}}
$$

Defining terminal loss as:

$$
L_T = -\Pi_T
$$

Value at Risk and Expected Shortfall are estimated at the
95% confidence level:

$$
VaR_{0.95} = Q_{0.95}(L_T)
$$

$$
ES_{0.95} = E[L_T \mid L_T \geq VaR_{0.95}]
$$

where $Q_{0.95}$ denotes the 95th percentile of the loss
distribution.

The baseline experiment compares an unhedged short call with
a daily delta-hedged position under zero transaction costs.

![Dynamic Delta Hedging Performance](figures/12_dynamic_delta_hedging.png)

**Figure 12.** Representative underlying price paths, corresponding
dynamic hedge positions, and terminal P&L distributions.

The representative paths are selected according to their terminal
asset price percentiles. As the underlying asset price changes,
the hedge position adjusts to reflect changes in option Delta.

| Risk Metric | Unhedged | Daily Delta Hedged |
|---|---:|---:|
| Mean P&L | -2.7877 | 0.0007 |
| P&L Standard Deviation | 16.9208 | 0.4309 |
| Hedging RMSE | 17.1487 | 0.4309 |
| 95% VaR | 37.5392 | 0.7016 |
| 95% Expected Shortfall | 50.9058 | 0.9898 |

All results are expressed in USD per option under the physical
measure.

Daily delta hedging reduces P&L standard deviation by 97.45%
and substantially limits downside tail losses.

However, discrete rebalancing prevents perfect replication.
Residual hedging errors remain even when the pricing model
and volatility assumptions are correctly specified.

Numerical validation confirms self-financing consistency,
cash account reconciliation, and pathwise hedging identities.
Risk-neutral mean P&L also passes the baseline statistical test.

### 6.3 Rebalancing Frequency & Trading Turnover

The frequency of hedge adjustments determines how closely
a discrete strategy approximates continuous delta hedging.

Six strategies are compared under identical simulated market paths:

| Strategy | Rebalancing Interval | Pre-Maturity Rebalances |
|---|---:|---:|
| Unhedged | N/A | 0 |
| Static Hedge | Initial Delta only | 0 |
| Monthly | 21 trading days | 11 |
| Biweekly | 10 trading days | 25 |
| Weekly | 5 trading days | 50 |
| Daily | 1 trading day | 251 |

The rebalance counts exclude the establishment of the initial
hedge and maturity liquidation.

![Rebalancing Frequency and Hedging Risk](figures/13_rebalancing_frequency_risk.png)

**Figure 13.** Terminal P&L distributions and risk metrics
across different rebalancing frequencies.

More frequent rebalancing produces narrower P&L distributions
and lower hedging risk across the tested zero-cost scenarios.

However, improved hedging precision requires additional trading
activity.

Cumulative rebalancing turnover is defined as the absolute
dollar notional of stock transactions:

$$
U = \sum_{i \in \mathcal{R}} S_i|\Delta_i-\Delta_{i-1}|
$$

where $\mathcal{R}$ denotes the scheduled internal
rebalancing dates. Opening and closing transactions
are excluded from this turnover measure.

![Hedging Precision vs. Trading Turnover](figures/14_hedging_precision_turnover.png)

**Figure 14.** Relationship between hedging RMSE and cumulative
rebalancing turnover.

| Hedging Strategy | Hedging RMSE | Mean Trading Turnover |
|---|---:|---:|
| Static Hedge | 6.2047 | 0.00 |
| Monthly | 1.9218 | 100.37 |
| Biweekly | 1.3232 | 156.29 |
| Weekly | 0.9532 | 218.36 |
| Daily | 0.4309 | 484.91 |

The results demonstrate a trade-off between hedging precision
and trading activity.

While daily rebalancing provides the lowest hedging error
among the tested zero-cost strategies, it also requires the
highest cumulative turnover.

The additional trading activity motivates the incorporation
of transaction costs in the following section.

## 7. Transaction Costs & Hedging Trade-offs

### 7.1 Transaction Cost Modeling

Continuous or frequent delta hedging may improve replication
accuracy but introduces additional trading costs in practice.

This project assumes proportional transaction costs applied to
the absolute dollar notional of each stock transaction.

Six transaction cost levels are considered:

| Cost (bps per trade) | Transaction Cost Rate |
|---:|---:|
| 0 | 0.00% |
| 1 | 0.01% |
| 5 | 0.05% |
| 10 | 0.10% |
| 25 | 0.25% |
| 50 | 0.50% |

Transaction costs are incurred at three stages:

- Initial hedge establishment
- Internal hedge rebalancing
- Maturity liquidation

Each transaction cost is accumulated to maturity using the
risk-free rate to ensure consistent P&L measurement.

The total transaction cost at maturity is:

$$
TC_T = c\left[|\Delta_0|S_0e^{rT}+\sum_{i\in\mathcal{R}}S_i|\Delta_i-\Delta_{i-}|e^{r(T-t_i)}+|\Delta_{\mathrm{last}}|S_T\right]
$$

where $c$ is the proportional transaction cost rate,
$\mathcal{R}$ contains the internal rebalancing dates,
and $\Delta_{i-}$ is the stock position immediately before
rebalancing.

Net terminal hedging P&L is:

$$
\Pi_T^{\mathrm{net}} = \Pi_T^{\mathrm{gross}}-TC_T
$$

Transaction costs affect the cash account but do not change
the underlying Black-Scholes Delta hedging rule.

### 7.2 Transaction Cost Impact on Hedging P&L

Higher transaction costs reduce net hedging P&L and may
increase deviations from the zero-P&L replication target.

![Transaction Cost Impact](figures/15_transaction_cost_impact.png)

**Figure 15.** Transaction cost impact on daily hedging P&L
distributions and terminal cost decomposition.

Increasing transaction costs shifts the net P&L distribution
toward negative outcomes. The impact becomes more pronounced
for strategies with greater trading turnover.

The following table compares hedging performance at a
transaction cost of 10 bps per stock trade.

| Strategy | Mean Terminal Cost | Mean Net P&L | Net RMSE | Net 95% ES |
|---|---:|---:|---:|---:|
| Static Hedge | 0.1313 | -0.2756 | 6.2143 | 16.6487 |
| Monthly | 0.2409 | -0.2405 | 1.9514 | 4.8339 |
| Biweekly | 0.2986 | -0.3018 | 1.3712 | 3.4605 |
| Weekly | 0.3620 | -0.3664 | 1.0367 | 2.6885 |
| Daily | 0.6340 | -0.6333 | 0.7934 | 1.8500 |

All results are expressed in USD per option under the
physical measure.

Daily hedging incurs the highest average transaction cost.
Nevertheless, at 10 bps, the improvement in hedging precision
still results in the lowest net RMSE and Expected Shortfall
among the tested strategies.

### 7.3 Hedging Frequency-Cost Trade-off

As transaction costs increase, the benefits of frequent
rebalancing must be evaluated against the associated
trading expenses.

The following heatmap compares net hedging RMSE across
rebalancing frequencies and transaction cost assumptions.

![Hedging Frequency-Cost Trade-off](figures/16_hedging_frequency_cost_heatmap.png)

**Figure 16.** Net hedging RMSE across transaction cost levels
and rebalancing frequencies.

Daily hedging produces the lowest net RMSE at the tested
cost levels from 0 to 10 bps. At 25 bps, weekly hedging
produces a lower net RMSE, while biweekly hedging performs
best at 50 bps among the tested strategies.

These results illustrate how transaction costs can change
the relative effectiveness of different hedging frequencies.

### 7.4 Risk Metric-Dependent Strategy Comparison

Hedging strategies can be evaluated using different risk
objectives.

Net RMSE measures the overall deviation of net P&L
from zero, while Expected Shortfall focuses on adverse
tail outcomes.

![Hedging Strategy Comparison](figures/17_hedging_strategy_cost_comparison.png)

**Figure 17.** Comparison of net RMSE and 95% Expected Shortfall
across transaction cost scenarios.

Selected results for the lowest observed risk metrics
are summarized below.

| Transaction Cost | Lowest RMSE Strategy | Net RMSE | Lowest ES Strategy | Net 95% ES |
|---:|---|---:|---|---:|
| 0 bps | Daily | 0.4309 | Daily | 0.9898 |
| 10 bps | Daily | 0.7934 | Daily | 1.8500 |
| 25 bps | Weekly | 1.3582 | Daily | 3.2098 |
| 50 bps | Biweekly | 2.0703 | Weekly | 4.6135 |

At 25 bps, weekly hedging minimizes net RMSE among
the tested strategies, while daily hedging continues
to produce the lowest Expected Shortfall.

This difference demonstrates that hedging strategy effectiveness
depends on both transaction costs and the selected risk objective.

The reported minima are conditional on the tested rebalancing
schedules, transaction cost levels, and model assumptions.
They do not represent globally optimized hedging strategies.

The validation framework includes 546 numerical, 14 cross-file,
6 statistical, and 4 structural checks, totaling 570.

All checks passed, supporting the consistency of transaction
cost modeling and net hedging risk estimation.

## 8. Hedging Risk Sensitivity Analysis

### 8.1 Sensitivity Analysis Design

Hedging performance depends on both market conditions
and model assumptions.

A one-factor-at-a-time sensitivity analysis is conducted
to examine four key risk dimensions.

| Risk Dimension | Tested Scenarios |
|---|---|
| Realized Volatility | 10%, 15%, 20%, 25%, 30% |
| Hedging Volatility | 10%, 15%, 20%, 25%, 30% |
| Strike Price | USD 80, 90, 100, 110, 120 |
| Time to Maturity | 1, 3, 6, 12 months |

Daily delta hedging is maintained across all scenarios,
with transaction costs of 0 and 10 bps per stock trade.

Common random numbers are used to improve comparability
across scenarios.

The analysis distinguishes between three volatility assumptions:

| Volatility | Definition |
|---|---|
| Realized Volatility | Volatility of the simulated asset price process |
| Pricing Volatility | Volatility used to determine the initial option premium |
| Hedging Volatility | Volatility used to calculate dynamic Black-Scholes Delta |

The initial pricing volatility remains fixed at 20%
throughout the volatility sensitivity experiments.

Option premiums are recalculated when strike price or
time to maturity changes.

### 8.2 Volatility Mismatch & Hedging Model Risk

Volatility mismatch is examined from two perspectives:
changes in realized volatility and misspecification of
hedging volatility.

![Volatility Mismatch and Hedging Risk](figures/18_volatility_mismatch_hedging_risk.png)

**Figure 18.** Sensitivity of hedging P&L, RMSE, and
Expected Shortfall to volatility assumptions.

#### Realized Volatility Sensitivity

Realized volatility is varied while both pricing and
hedging volatility remain fixed at 20%.

| Realized Volatility | Mean Gross P&L | Gross RMSE | 95% ES |
|---:|---:|---:|---:|
| 10% | 3.6723 | 3.8361 | -1.6425 |
| 15% | 1.9171 | 2.0547 | -0.6335 |
| 20% | 0.0007 | 0.4309 | 0.9898 |
| 25% | -1.9719 | 2.2107 | 4.3799 |
| 30% | -3.9641 | 4.4046 | 8.2516 |

Results are expressed in USD per option under the
physical measure, excluding transaction costs.

When realized volatility exceeds the pricing volatility,
the short call position experiences negative average
hedging P&L and greater downside risk.

This reflects the residual volatility exposure of a
delta-hedged short option position.

Negative Expected Shortfall values indicate that the
average P&L within the worst 5% of outcomes remains positive.

#### Hedging Volatility Sensitivity

Hedging volatility is varied while realized volatility
and initial pricing volatility remain fixed at 20%.

This design isolates the effect of volatility
misspecification in the Delta calculation without
changing the initial option premium.

| Hedging Volatility | Gross RMSE | Net RMSE (10 bps) | Net 95% ES (10 bps) |
|---:|---:|---:|---:|
| 10% | 2.1091 | 2.5278 | 5.9950 |
| 15% | 0.9789 | 1.3687 | 3.3779 |
| 20% | 0.4309 | 0.7934 | 1.8500 |
| 25% | 0.8014 | 0.9275 | 1.7923 |
| 30% | 1.2816 | 1.3228 | 2.7674 |

Underestimating hedging volatility from 20% to 10%
increases zero-cost hedging RMSE by approximately 4.89 times.

These results demonstrate that accurate initial option
pricing does not guarantee effective hedging when model
parameters are misspecified.

Transaction costs further influence the relationship
between hedging volatility and risk. The lowest RMSE
and Expected Shortfall do not necessarily occur under
the same volatility assumption.

### 8.3 Moneyness & Maturity Sensitivity

Hedging risk is further examined across different
strike prices and maturities.

Option moneyness is defined as:

$$
\mathrm{Moneyness} = \frac{S_0}{K}
$$

Since option premiums vary substantially across contracts,
hedging performance is evaluated using both absolute
and relative hedging error.

Relative hedging error is defined as:

$$
RMSE_{\mathrm{relative}} = \frac{RMSE_{\mathrm{net}}}{C_0}
$$

where $C_0$ is the initial call premium.

![Moneyness and Maturity Sensitivity](figures/19_moneyness_maturity_sensitivity.png)

**Figure 19.** Absolute and premium-normalized hedging
errors across strike prices and option maturities.

#### Moneyness Sensitivity

Under the tested market assumptions, absolute hedging
errors are generally higher for near-the-money and
out-of-the-money calls than for deeper in-the-money calls.

Premium-normalized hedging errors increase substantially
as the strike price rises.

At zero transaction costs, relative hedging RMSE increases
from approximately 0.84% at a strike of USD 80 to 15.11%
at a strike of USD 120.

This highlights the importance of evaluating hedging risk
relative to the economic value of the option.

#### Maturity Sensitivity

Under zero transaction costs, absolute hedging RMSE
remains close to USD 0.43 across the four tested maturities.

With transaction costs, longer maturities experience
higher cumulative trading expenses and net hedging RMSE.

However, relative hedging error decreases with maturity
because longer-dated options have higher initial premiums
under the baseline assumptions.

| Maturity | Gross RMSE | Net RMSE (10 bps) | Relative Net RMSE (10 bps) |
|---|---:|---:|---:|
| 1 Month | 0.4280 | 0.5090 | 20.61% |
| 3 Months | 0.4339 | 0.5822 | 12.98% |
| 6 Months | 0.4344 | 0.6658 | 10.05% |
| 12 Months | 0.4309 | 0.7934 | 7.99% |

The results demonstrate that absolute and relative
risk measures can provide different perspectives
on hedging performance.

### 8.4 Model Validation

When realized volatility differs from pricing volatility,
the theoretical expected gross hedging P&L under the
risk-neutral measure is no longer necessarily zero.

In the absence of transaction costs, it is given by:

$$
E_Q[\Pi_T^{\mathrm{gross}}] = (C_{\mathrm{trade}}-C_{\mathrm{fair}})e^{rT}
$$

where $C_{\mathrm{trade}}$ is the initial option premium
and $C_{\mathrm{fair}}$ is the theoretical option price
calculated using the volatility of the simulated price process.

This adjustment distinguishes initial pricing differences
from hedging model errors when evaluating risk-neutral
P&L consistency.

The validation framework includes 618 numerical,
2 cross-file, 16 statistical, and 6 structural checks,
totaling 642.

| Validation Category | PASS | REVIEW |
|---|---:|---:|
| Numerical | 618 | 0 |
| Cross-file | 2 | 0 |
| Statistical | 15 | 1 |
| Structural | 6 | 0 |
| Total | 641 | 1 |

All numerical, cross-file, and structural checks passed.

One risk-neutral statistical test for the three-month
option produced a Z-score of approximately 2.12 and was
classified as REVIEW.

This result is retained as a statistical diagnostic
rather than treated as a numerical implementation failure.

## 9. Model Limitations & Potential Enhancements

The framework provides a structured approach to option valuation,
statistical validation, variance reduction, and hedging risk
assessment. However, several assumptions limit its ability to
capture more complex market dynamics.

| Model Limitation | Potential Enhancement |
|---|---|
| GBM assumes constant volatility and lognormal asset prices. | Incorporate stochastic volatility, jump-diffusion, or fat-tailed return models. |
| Market parameters are based on hypothetical assumptions rather than calibrated market data. | Calibrate model parameters using historical returns and observed option prices. |
| Hedging experiments focus on single-asset European call positions. | Extend the framework to multi-option portfolios and Gamma or Vega hedging. |
| Transaction costs are proportional to traded notional. | Incorporate bid-ask spreads, slippage, liquidity constraints, and market impact. |
| Hedging follows predetermined rebalancing schedules. | Explore adaptive hedging rules and state-dependent rebalancing strategies. |
| Sensitivity analysis varies one factor at a time. | Conduct multi-factor stress testing and examine interactions between risk drivers. |

The analytical benchmarks, numerical validation, and convergence
analysis support the internal consistency of the simulation
framework. However, these tests do not establish its predictive
accuracy under actual market conditions.

Further development could focus on empirical validation and
more realistic market dynamics.

## 10. Conclusion

This project demonstrates the application of Monte Carlo simulation
to European and Asian option valuation, computational efficiency,
and dynamic hedging risk assessment.

The main research findings are summarized as follows:

- **Option Pricing:** Monte Carlo estimates show close agreement with
  analytical benchmarks. Path-dependent Asian option valuation
  demonstrates the flexibility of simulation-based pricing methods.

- **Model Reliability and Computational Efficiency:** Statistical
  validation and convergence analysis support the reliability of
  pricing estimates under the tested assumptions. Control Variates
  reduce standard errors by over 97% for arithmetic Asian options,
  while Importance Sampling achieves an estimated variance reduction
  ratio of approximately 852 for the tested rare-event contract.

- **Hedging Risk Management:** Daily delta hedging reduces short-call
  P&L volatility by 97.45% under zero transaction costs in the baseline
  physical-measure experiment. However, transaction costs alter the
  relative effectiveness of rebalancing strategies, while volatility
  misspecification and contract characteristics introduce additional
  hedging risk.

Overall, the framework integrates derivative valuation, numerical
efficiency, model validation, and risk analysis. The results highlight
the importance of balancing pricing precision, hedging effectiveness,
trading costs, and model uncertainty in derivative risk management.

## Appendix — Implementation & Reproducibility

### A.1 Project Structure

The project is organized into modular Python scripts covering
analytical pricing, Monte Carlo simulation, model validation,
variance reduction, hedging risk analysis, and visualization.

| Module | Description |
|---|---|
| `config.py` | Centralized model parameters and simulation settings |
| `black_scholes.py` | Analytical option pricing and Greeks |
| `gbm_simulation.py` | GBM price simulation and statistical validation |
| `monte_carlo_pricing.py` | European Monte Carlo pricing and benchmark validation |
| `asian_option_pricing.py` | Arithmetic and geometric Asian option pricing |
| `pricing_consistency.py` | Cross-scenario pricing and boundary validation |
| `convergence_analysis.py` | Convergence testing and rare-event sampling diagnostics |
| `variance_reduction.py` | Antithetic Variates, Control Variates, and Importance Sampling |
| `delta_hedging.py` | Dynamic delta hedging and terminal P&L analysis |
| `hedging_frequency.py` | Rebalancing frequency and trading turnover analysis |
| `hedging_transaction_costs.py` | Transaction cost modeling and hedging trade-offs |
| `hedging_sensitivity.py` | Volatility, moneyness, and maturity sensitivity analysis |
| `visualize_*.py` | Research visualization and figure generation |

Additional project directories:

| Directory | Description |
|---|---|
| `figures/` | 19 research figures |
| `results/` | Simulation results, statistical summaries, and validation outputs |
| `tests/` | Supplementary numerical and statistical validation scripts |

### A.2 Reproducing the Results

#### Environment Setup

From the root directory of the repository, create a Python
virtual environment and install the required dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd 02-option-pricing-simulation
```

#### Option Pricing and Model Validation

```bash
python black_scholes.py
python gbm_simulation.py
python monte_carlo_pricing.py
python asian_option_pricing.py
python pricing_consistency.py
python convergence_analysis.py
python variance_reduction.py
```

#### Hedging Risk Analysis

```bash
python delta_hedging.py
python hedging_frequency.py
python hedging_transaction_costs.py
python hedging_sensitivity.py
```

#### Supplementary Validation

```bash
PYTHONPATH=. python tests/validate_asian_pricing.py
PYTHONPATH=. python tests/validate_convergence.py
PYTHONPATH=. python tests/validate_variance_reduction.py
```

#### Research Visualizations

```bash
python visualize_results.py
python visualize_variance_reduction.py
python visualize_hedging.py
python visualize_hedging_frequency.py
python visualize_hedging_transaction_costs.py
python visualize_hedging_sensitivity.py
```

Research results and figures are exported to the `results/`
and `figures/` directories, respectively.

Fixed random seeds and centralized model parameters support
reproducibility and consistent scenario comparisons.
Minor numerical and runtime differences may occur across
Python versions and computing environments.

### A.3 Tools & Technologies

| Technology | Application |
|---|---|
| Python | Quantitative model development |
| NumPy | Vectorized simulation and numerical computation |
| pandas | Data processing and research output management |
| SciPy | Statistical analysis and analytical pricing functions |
| Matplotlib | Financial research visualizations |
| Git & GitHub | Version control and research documentation |
| GitHub Codespaces | Cloud-based development environment |

**Project Status:** Completed
