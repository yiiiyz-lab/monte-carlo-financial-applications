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