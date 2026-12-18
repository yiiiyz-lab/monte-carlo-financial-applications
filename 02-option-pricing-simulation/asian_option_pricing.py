
"""
Asian Option Monte Carlo Pricing Engine.

Provides fixed-strike arithmetic and geometric Asian
option valuation under risk-neutral Geometric Brownian
Motion, analytical geometric pricing benchmarks,
statistical validation, and research results export.

The baseline monitoring convention excludes the
initial spot price and includes the terminal price.
"""

import numpy as np
import pandas as pd

from scipy.stats import norm

from config import (
    S0,
    K,
    T,
    RISK_FREE_RATE,
    VOLATILITY,
    DIVIDEND_YIELD,
    N_PATHS,
    N_STEPS,
    RANDOM_SEED,
    CONFIDENCE_LEVEL,
    RESULTS_DIR,
)

from gbm_simulation import simulate_gbm_paths

from monte_carlo_pricing import (
    calculate_european_payoff,
    estimate_discounted_payoff,
)

from black_scholes import black_scholes_price


# ==================================================
# 1. Average price calculation
# ==================================================

def calculate_average_prices(
    paths,
    averaging_method="arithmetic",
    monitoring_indices=None,
):
    """
    Calculate the average underlying price for each path.

    Parameters
    ----------
    paths : array-like
        Price matrix with shape (n_paths, n_steps + 1).
        Column zero represents the initial spot price.

    averaging_method : str
        Either "arithmetic" or "geometric".

    monitoring_indices : array-like or None
        Selected observation columns.
        By default, all post-initial observations
        are included.

    Returns
    -------
    np.ndarray
        One average price per simulated path.
    """

    paths = np.asarray(paths, dtype=float)

    if paths.ndim != 2:
        raise ValueError(
            "Price paths must be a two-dimensional array."
        )

    if paths.shape[0] == 0 or paths.shape[1] < 2:
        raise ValueError(
            "At least one path and one simulated "
            "observation are required."
        )

    if not np.all(np.isfinite(paths)):
        raise ValueError(
            "Price paths must contain finite values."
        )

    if np.any(paths <= 0):
        raise ValueError(
            "All underlying prices must be positive."
        )

    if monitoring_indices is None:

        # Exclude the initial spot price.
        observed_prices = paths[:, 1:]

    else:

        indices = np.asarray(monitoring_indices)

        if indices.ndim != 1 or indices.size == 0:
            raise ValueError(
                "Monitoring indices must be a non-empty "
                "one-dimensional array."
            )

        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError(
                "Monitoring indices must be integers."
            )

        if np.any(indices < 0) or np.any(
            indices >= paths.shape[1]
        ):
            raise ValueError(
                "Monitoring indices are out of range."
            )

        if np.any(np.diff(indices) <= 0):
            raise ValueError(
                "Monitoring indices must be strictly increasing."
            )

        observed_prices = paths[:, indices]

    if averaging_method == "arithmetic":

        average_prices = np.mean(
            observed_prices,
            axis=1,
        )

    elif averaging_method == "geometric":

        average_prices = np.exp(
            np.mean(
                np.log(observed_prices),
                axis=1,
            )
        )

    else:

        raise ValueError(
            "averaging_method must be "
            "'arithmetic' or 'geometric'."
        )

    return average_prices


# ==================================================
# 2. Asian option payoff
# ==================================================

def calculate_asian_payoff(
    average_prices,
    strike,
    option_type="call",
):
    """
    Calculate fixed-strike Asian option payoffs.

    Call payoff:
        max(average_price - strike, 0)

    Put payoff:
        max(strike - average_price, 0)

    Returns
    -------
    np.ndarray
        Undiscounted payoff for each simulation path.
    """

    # Fixed-strike Asian and European options share
    # the same payoff transformation. The difference
    # is the underlying reference price.

    return calculate_european_payoff(
        terminal_prices=average_prices,
        strike=strike,
        option_type=option_type,
    )


# ==================================================
# 3. Analytical geometric Asian option pricing
# ==================================================

def geometric_asian_price(
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    n_observations=252,
    option_type="call",
    monitoring_times=None,
):
    """
    Calculate the analytical price of a discretely
    monitored fixed-strike geometric Asian option.

    Supports equally spaced or custom observation
    times under constant-parameter risk-neutral GBM.

    Parameters
    ----------
    S : float
        Initial underlying price.

    K : float
        Fixed strike price.

    T : float
        Payoff settlement time in years.

    r : float
        Continuously compounded risk-free rate.

    sigma : float
        Annualized underlying volatility.

    q : float
        Continuous dividend yield.

    n_observations : int
        Number of equally spaced observations when
        monitoring_times is not provided.

    option_type : str
        Either "call" or "put".

    monitoring_times : array-like or None
        Custom observation times in years.
        When supplied, overrides n_observations.

    Returns
    -------
    float
        Analytical geometric Asian option price.
    """

    parameters = np.array(
        [S, K, T, r, sigma, q],
        dtype=float,
    )

    if not np.all(np.isfinite(parameters)):
        raise ValueError(
            "Model parameters must be finite."
        )

    if S <= 0 or K <= 0:
        raise ValueError(
            "Spot and strike must be positive."
        )

    if T <= 0:
        raise ValueError(
            "Maturity must be positive."
        )

    if sigma < 0:
        raise ValueError(
            "Volatility cannot be negative."
        )

    if option_type not in ("call", "put"):
        raise ValueError(
            "option_type must be 'call' or 'put'."
        )

    # --------------------------------------------------
    # 3.1 Log-geometric average moments
    # --------------------------------------------------

    if monitoring_times is None:

        if (
            not isinstance(
                n_observations,
                (int, np.integer),
            )
            or n_observations <= 0
        ):
            raise ValueError(
                "n_observations must be a positive integer."
            )

        m = n_observations

        mean_time = T * (m + 1) / (2 * m)

        brownian_variance = (
            T * (m + 1) * (2 * m + 1)
            / (6 * m**2)
        )

    else:

        times = np.asarray(
            monitoring_times,
            dtype=float,
        )

        if times.ndim != 1 or times.size == 0:
            raise ValueError(
                "Monitoring times must be a non-empty "
                "one-dimensional array."
            )

        if not np.all(np.isfinite(times)):
            raise ValueError(
                "Monitoring times must be finite."
            )

        if np.any(times < 0) or np.any(times > T):
            raise ValueError(
                "Monitoring times must lie within [0, T]."
            )

        if np.any(np.diff(times) <= 0):
            raise ValueError(
                "Monitoring times must be strictly increasing."
            )

        m = times.size

        mean_time = np.mean(times)

        # For sorted observation times:
        #
        # sum_i sum_j min(t_i, t_j)
        # = sum_i [2(m-i)+1] * t_i
        #
        # Avoid constructing an m x m covariance matrix.

        weights = (
            2 * (m - np.arange(1, m + 1)) + 1
        )

        brownian_variance = (
            np.dot(weights, times) / m**2
        )

    log_mean = (
        np.log(S)
        + (r - q - 0.5 * sigma**2) * mean_time
    )

    log_variance = (
        sigma**2 * brownian_variance
    )

    discount_factor = np.exp(-r * T)

    expected_geometric_average = np.exp(
        log_mean + 0.5 * log_variance
    )

    # --------------------------------------------------
    # 3.2 Deterministic boundary case
    # --------------------------------------------------

    if log_variance == 0:

        if option_type == "call":

            payoff = max(
                expected_geometric_average - K,
                0.0,
            )

        else:

            payoff = max(
                K - expected_geometric_average,
                0.0,
            )

        return float(discount_factor * payoff)

    # --------------------------------------------------
    # 3.3 Analytical valuation
    # --------------------------------------------------

    log_std = np.sqrt(log_variance)

    d1 = (
        log_mean - np.log(K) + log_variance
    ) / log_std

    d2 = d1 - log_std

    if option_type == "call":

        price = discount_factor * (
            expected_geometric_average * norm.cdf(d1)
            - K * norm.cdf(d2)
        )

    else:

        price = discount_factor * (
            K * norm.cdf(-d2)
            - expected_geometric_average * norm.cdf(-d1)
        )

    return float(price)


# ==================================================
# 4. Monte Carlo Asian option pricing
# ==================================================

def price_asian_option_mc(
    average_prices,
    strike,
    r,
    T,
    averaging_method="arithmetic",
    option_type="call",
    confidence_level=0.95,
):
    """
    Estimate an Asian option price using precomputed
    average prices from shared simulation paths.

    Returns
    -------
    dict
        Option price, payoff statistics, standard error,
        confidence interval, and exercise probability.
    """

    if averaging_method not in (
        "arithmetic",
        "geometric",
    ):
        raise ValueError(
            "averaging_method must be "
            "'arithmetic' or 'geometric'."
        )

    average_prices = np.asarray(
        average_prices,
        dtype=float,
    )

    payoffs = calculate_asian_payoff(
        average_prices=average_prices,
        strike=strike,
        option_type=option_type,
    )

    estimation = estimate_discounted_payoff(
        payoffs=payoffs,
        r=r,
        T=T,
        confidence_level=confidence_level,
    )

    return {
        "option_type": option_type,
        "averaging_method": averaging_method,
        "mean_average_price": float(
            np.mean(average_prices)
        ),
        "average_price_std": float(
            np.std(average_prices, ddof=1)
        ),
        "exercise_probability": float(
            np.mean(payoffs > 0)
        ),
        **estimation,
    }


# ==================================================
# 5. Asian option pricing validation
# ==================================================

def validate_asian_pricing(
    paths,
    arithmetic_prices,
    geometric_prices,
    pricing_df,
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    confidence_level=0.95,
    numerical_tolerance=1e-10,
):
    """
    Validate baseline Asian option pricing through
    statistical and numerical consistency checks.

    This validation assumes equally spaced monitoring
    over all post-initial simulation observations.

    Statistical checks:
        - Geometric Asian analytical pricing
        - Arithmetic Asian put-call parity
        - Geometric Asian put-call parity

    Numerical checks:
        - AM-GM inequality
        - Pathwise call and put payoff ordering
        - Monte Carlo option price ordering
        - Pathwise put-call payoff identities
        - Single-observation European reconciliation

    Returns
    -------
    pd.DataFrame
        Consolidated validation results.
    """

    records = []

    z_critical = norm.ppf(
        (1 + confidence_level) / 2
    )

    discount_factor = np.exp(-r * T)

    n_paths = paths.shape[0]

    n_observations = paths.shape[1] - 1

    indexed_prices = pricing_df.set_index(
        ["averaging_method", "option_type"]
    )

    # --------------------------------------------------
    # Validation record helpers
    # --------------------------------------------------

    def add_numerical_check(
        check,
        option_type,
        observed_value,
        averaging_method="all",
    ):

        passed = (
            np.isfinite(observed_value)
            and abs(observed_value)
            <= numerical_tolerance
        )

        records.append({
            "category": "NUMERICAL",
            "validation_check": check,
            "averaging_method": averaging_method,
            "option_type": option_type,
            "observed_value": float(observed_value),
            "tolerance": numerical_tolerance,
            "validation_status": (
                "PASS" if passed else "FAIL"
            ),
        })

    def add_statistical_check(
        check,
        option_type,
        estimate,
        benchmark,
        standard_error,
        averaging_method,
    ):

        error = estimate - benchmark

        if standard_error > 0:

            z_score = error / standard_error

        else:

            z_score = (
                0.0
                if abs(error) <= numerical_tolerance
                else np.copysign(np.inf, error)
            )

        passed = (
            np.isfinite(z_score)
            and abs(z_score) <= z_critical
        )

        records.append({
            "category": "STATISTICAL",
            "validation_check": check,
            "averaging_method": averaging_method,
            "option_type": option_type,
            "observed_value": float(z_score),
            "tolerance": float(z_critical),
            "validation_status": (
                "PASS" if passed else "REVIEW"
            ),
        })

    # --------------------------------------------------
    # 5.1 AM-GM inequality
    # --------------------------------------------------

    am_gm_violation = np.max(
        np.maximum(
            geometric_prices - arithmetic_prices,
            0.0,
        )
    )

    add_numerical_check(
        "AM-GM Inequality",
        "all",
        am_gm_violation,
    )

    # --------------------------------------------------
    # 5.2 Pathwise payoff ordering
    # --------------------------------------------------

    arithmetic_call = calculate_asian_payoff(
        arithmetic_prices,
        K,
        "call",
    )

    arithmetic_put = calculate_asian_payoff(
        arithmetic_prices,
        K,
        "put",
    )

    geometric_call = calculate_asian_payoff(
        geometric_prices,
        K,
        "call",
    )

    geometric_put = calculate_asian_payoff(
        geometric_prices,
        K,
        "put",
    )

    call_payoff_violation = np.max(
        np.maximum(
            geometric_call - arithmetic_call,
            0.0,
        )
    )

    put_payoff_violation = np.max(
        np.maximum(
            arithmetic_put - geometric_put,
            0.0,
        )
    )

    add_numerical_check(
        "Pathwise Call Payoff Ordering",
        "call",
        call_payoff_violation,
    )

    add_numerical_check(
        "Pathwise Put Payoff Ordering",
        "put",
        put_payoff_violation,
    )

    # --------------------------------------------------
    # 5.3 Monte Carlo price ordering
    # --------------------------------------------------

    ac = indexed_prices.loc[
        ("arithmetic", "call"),
        "option_price",
    ]

    ap = indexed_prices.loc[
        ("arithmetic", "put"),
        "option_price",
    ]

    gc = indexed_prices.loc[
        ("geometric", "call"),
        "option_price",
    ]

    gp = indexed_prices.loc[
        ("geometric", "put"),
        "option_price",
    ]

    add_numerical_check(
        "Call Price Ordering",
        "call",
        max(gc - ac, 0.0),
    )

    add_numerical_check(
        "Put Price Ordering",
        "put",
        max(ap - gp, 0.0),
    )

    # --------------------------------------------------
    # 5.4 Analytical geometric Asian benchmarks
    # --------------------------------------------------

    for option_type in ("call", "put"):

        result = indexed_prices.loc[
            ("geometric", option_type)
        ]

        benchmark = geometric_asian_price(
            S=S,
            K=K,
            T=T,
            r=r,
            sigma=sigma,
            q=q,
            n_observations=n_observations,
            option_type=option_type,
        )

        add_statistical_check(
            check="Geometric Analytical Pricing",
            option_type=option_type,
            estimate=result["option_price"],
            benchmark=benchmark,
            standard_error=result["standard_error"],
            averaging_method="geometric",
        )

    # --------------------------------------------------
    # 5.5 Asian put-call parity
    # --------------------------------------------------

    monitoring_times = np.linspace(
        T / n_observations,
        T,
        n_observations,
    )

    expected_arithmetic_average = np.mean(
        S * np.exp((r - q) * monitoring_times)
    )

    mean_time = (
        T * (n_observations + 1)
        / (2 * n_observations)
    )

    geometric_log_variance = (
        sigma**2 * T
        * (n_observations + 1)
        * (2 * n_observations + 1)
        / (6 * n_observations**2)
    )

    geometric_log_mean = (
        np.log(S)
        + (r - q - 0.5 * sigma**2)
        * mean_time
    )

    expected_geometric_average = np.exp(
        geometric_log_mean
        + 0.5 * geometric_log_variance
    )

    parity_cases = [
        (
            "arithmetic",
            arithmetic_prices,
            arithmetic_call,
            arithmetic_put,
            expected_arithmetic_average,
        ),
        (
            "geometric",
            geometric_prices,
            geometric_call,
            geometric_put,
            expected_geometric_average,
        ),
    ]

    for (
        method,
        averages,
        call_payoffs,
        put_payoffs,
        expected_average,
    ) in parity_cases:

        # Exact pathwise payoff identity:
        # Call payoff - Put payoff = Average price - K

        pathwise_residual = np.max(
            np.abs(
                call_payoffs
                - put_payoffs
                - (averages - K)
            )
        )

        add_numerical_check(
            "Pathwise Put-call Identity",
            "call-put",
            pathwise_residual,
            method,
        )

        # Paired estimation preserves payoff dependence.

        paired_payoffs = (
            call_payoffs - put_payoffs
        )

        paired_estimation = (
            estimate_discounted_payoff(
                payoffs=paired_payoffs,
                r=r,
                T=T,
                confidence_level=confidence_level,
            )
        )

        theoretical_difference = (
            discount_factor
            * (expected_average - K)
        )

        exported_difference = (
            indexed_prices.loc[
                (method, "call"),
                "option_price",
            ]
            - indexed_prices.loc[
                (method, "put"),
                "option_price",
            ]
        )

        reconciliation_residual = (
            exported_difference
            - paired_estimation["option_price"]
        )

        add_numerical_check(
            "Shared-path Parity Reconciliation",
            "call-put",
            reconciliation_residual,
            method,
        )

        add_statistical_check(
            check="Asian Put-call Parity",
            option_type="call-put",
            estimate=paired_estimation["option_price"],
            benchmark=theoretical_difference,
            standard_error=paired_estimation[
                "standard_error"
            ],
            averaging_method=method,
        )

    # --------------------------------------------------
    # 5.6 Single-observation limit
    # --------------------------------------------------

    terminal_prices = paths[:, -1]

    terminal_index = [paths.shape[1] - 1]

    for method in ("arithmetic", "geometric"):

        single_average = calculate_average_prices(
            paths=paths,
            averaging_method=method,
            monitoring_indices=terminal_index,
        )

        for option_type in ("call", "put"):

            asian_result = price_asian_option_mc(
                average_prices=single_average,
                strike=K,
                r=r,
                T=T,
                averaging_method=method,
                option_type=option_type,
                confidence_level=confidence_level,
            )

            european_payoff = (
                calculate_european_payoff(
                    terminal_prices=terminal_prices,
                    strike=K,
                    option_type=option_type,
                )
            )

            european_result = (
                estimate_discounted_payoff(
                    payoffs=european_payoff,
                    r=r,
                    T=T,
                    confidence_level=confidence_level,
                )
            )

            price_residual = (
                asian_result["option_price"]
                - european_result["option_price"]
            )

            add_numerical_check(
                "Single-observation MC Limit",
                option_type,
                price_residual,
                method,
            )

    # Analytical geometric Asian price with one
    # terminal observation must equal Black-Scholes.

    if sigma > 0:

        for option_type in ("call", "put"):

            geometric_benchmark = geometric_asian_price(
                S=S,
                K=K,
                T=T,
                r=r,
                sigma=sigma,
                q=q,
                n_observations=1,
                option_type=option_type,
            )

            european_benchmark = black_scholes_price(
                S,
                K,
                T,
                r,
                sigma,
                q,
                option_type=option_type,
            )

            add_numerical_check(
                "Single-observation Analytical Limit",
                option_type,
                geometric_benchmark
                - european_benchmark,
                "geometric",
            )

    validation_df = pd.DataFrame(records)

    validation_df["n_paths"] = n_paths

    validation_df["n_observations"] = n_observations

    validation_df["confidence_level"] = confidence_level

    return validation_df


# ==================================================
# 6. Main research workflow
# ==================================================

def main():

    print("=" * 75)
    print("ASIAN OPTION MONTE CARLO PRICING")
    print("=" * 75)

    # --------------------------------------------------
    # 6.1 Baseline model parameters
    # --------------------------------------------------

    print("\nBaseline Model Parameters")
    print("-" * 65)

    print(f"Initial Spot Price:     {S0:.2f}")
    print(f"Strike Price:           {K:.2f}")
    print(f"Maturity:               {T:.2f} years")
    print(f"Risk-free Rate:         {RISK_FREE_RATE:.2%}")
    print(f"Dividend Yield:         {DIVIDEND_YIELD:.2%}")
    print(f"Annualized Volatility:  {VOLATILITY:.2%}")
    print(f"Simulation Paths:       {N_PATHS:,}")
    print(f"Simulation Steps:       {N_STEPS}")
    print(f"Averaging Observations: {N_STEPS}")
    print(f"Random Seed:            {RANDOM_SEED}")
    print(f"Confidence Level:       {CONFIDENCE_LEVEL:.0%}")
    print("Probability Measure:    Risk-neutral (Q)")
    print("Monitoring Convention:  Exclude initial spot")

    # --------------------------------------------------
    # 6.2 Generate shared risk-neutral price paths
    # --------------------------------------------------

    print("\nGenerating shared risk-neutral GBM paths...")

    time_grid, paths = simulate_gbm_paths(
        S0=S0,
        T=T,
        drift=RISK_FREE_RATE - DIVIDEND_YIELD,
        sigma=VOLATILITY,
        n_paths=N_PATHS,
        n_steps=N_STEPS,
        seed=RANDOM_SEED,
    )

    terminal_prices = paths[:, -1]

    print("GBM simulation completed.")

    print(
        f"Simulated Terminal Mean: "
        f"{np.mean(terminal_prices):.6f}"
    )

    # --------------------------------------------------
    # 6.3 Calculate arithmetic and geometric averages
    # --------------------------------------------------

    arithmetic_prices = calculate_average_prices(
        paths=paths,
        averaging_method="arithmetic",
    )

    geometric_prices = calculate_average_prices(
        paths=paths,
        averaging_method="geometric",
    )

    average_price_cases = {
        "arithmetic": arithmetic_prices,
        "geometric": geometric_prices,
    }

    # --------------------------------------------------
    # 6.4 Price four Asian options
    # --------------------------------------------------

    pricing_records = []

    z_critical = norm.ppf(
        (1 + CONFIDENCE_LEVEL) / 2
    )

    print("\n" + "=" * 75)
    print("ASIAN OPTION PRICING RESULTS")
    print("=" * 75)

    for method, average_prices in (
        average_price_cases.items()
    ):

        for option_type in ("call", "put"):

            result = price_asian_option_mc(
                average_prices=average_prices,
                strike=K,
                r=RISK_FREE_RATE,
                T=T,
                averaging_method=method,
                option_type=option_type,
                confidence_level=CONFIDENCE_LEVEL,
            )

            # Analytical benchmark is available only
            # for geometric averaging.

            benchmark = np.nan
            pricing_error = np.nan
            relative_error = np.nan
            z_score = np.nan
            benchmark_covered = None
            validation_status = "NOT_APPLICABLE"

            if method == "geometric":

                benchmark = geometric_asian_price(
                    S=S0,
                    K=K,
                    T=T,
                    r=RISK_FREE_RATE,
                    sigma=VOLATILITY,
                    q=DIVIDEND_YIELD,
                    n_observations=N_STEPS,
                    option_type=option_type,
                )

                pricing_error = (
                    result["option_price"]
                    - benchmark
                )

                if benchmark > 0:

                    relative_error = (
                        abs(pricing_error) / benchmark
                    )

                if result["standard_error"] > 0:

                    z_score = (
                        pricing_error
                        / result["standard_error"]
                    )

                else:

                    z_score = (
                        0.0
                        if abs(pricing_error) <= 1e-10
                        else np.copysign(
                            np.inf,
                            pricing_error,
                        )
                    )

                benchmark_covered = bool(
                    result["ci_lower"]
                    <= benchmark
                    <= result["ci_upper"]
                )

                validation_status = (
                    "PASS"
                    if abs(z_score) <= z_critical
                    else "REVIEW"
                )

            result.update({
                "analytical_price": benchmark,
                "signed_pricing_error": pricing_error,
                "absolute_relative_pricing_error": (
                    relative_error
                ),
                "pricing_z_score": z_score,
                "benchmark_covered": benchmark_covered,
                "pricing_validation_status": (
                    validation_status
                ),
                "spot_price": S0,
                "strike_price": K,
                "maturity_years": T,
                "risk_free_rate": RISK_FREE_RATE,
                "dividend_yield": DIVIDEND_YIELD,
                "volatility": VOLATILITY,
                "n_steps": N_STEPS,
                "n_observations": N_STEPS,
                "random_seed": RANDOM_SEED,
                "probability_measure": "risk-neutral",
                "include_initial_spot": False,
            })

            pricing_records.append(result)

            print(
                f"\n{method.title()} Asian "
                f"{option_type.title()}"
            )

            print("-" * 65)

            print(
                f"Monte Carlo Price:       "
                f"{result['option_price']:.6f}"
            )

            print(
                f"Discounted Payoff Std:   "
                f"{result['discounted_payoff_std']:.6f}"
            )

            print(
                f"Standard Error:          "
                f"{result['standard_error']:.6f}"
            )

            print(
                f"{CONFIDENCE_LEVEL:.0%} Confidence Interval: "
                f"[{result['ci_lower']:.6f}, "
                f"{result['ci_upper']:.6f}]"
            )

            print(
                f"Exercise Probability:    "
                f"{result['exercise_probability']:.4%}"
            )

            if method == "geometric":

                print(
                    f"Analytical Price:        "
                    f"{benchmark:.6f}"
                )

                print(
                    f"Signed Pricing Error:    "
                    f"{pricing_error:+.6f}"
                )

                print(
                    f"Absolute Relative Error: "
                    f"{relative_error:.4%}"
                )

                print(
                    f"Pricing Z-score:         "
                    f"{z_score:+.6f}"
                )

                print(
                    f"Benchmark Covered:       "
                    f"{benchmark_covered}"
                )

                print(
                    f"Pricing Validation:      "
                    f"{validation_status}"
                )

            else:

                print(
                    "Analytical Benchmark:    "
                    "Not applicable"
                )

    pricing_df = pd.DataFrame(pricing_records)

    # --------------------------------------------------
    # 6.5 European versus Asian comparison
    # --------------------------------------------------

    comparison_records = []

    comparison_cases = [
        ("european", terminal_prices),
        ("arithmetic", arithmetic_prices),
        ("geometric", geometric_prices),
    ]

    european_results = {}

    for option_type in ("call", "put"):

        european_payoff = calculate_european_payoff(
            terminal_prices=terminal_prices,
            strike=K,
            option_type=option_type,
        )

        european_results[option_type] = (
            estimate_discounted_payoff(
                payoffs=european_payoff,
                r=RISK_FREE_RATE,
                T=T,
                confidence_level=CONFIDENCE_LEVEL,
            )
        )

    for method, reference_prices in comparison_cases:

        for option_type in ("call", "put"):

            payoffs = calculate_european_payoff(
                terminal_prices=reference_prices,
                strike=K,
                option_type=option_type,
            )

            result = estimate_discounted_payoff(
                payoffs=payoffs,
                r=RISK_FREE_RATE,
                T=T,
                confidence_level=CONFIDENCE_LEVEL,
            )

            european_price = european_results[
                option_type
            ]["option_price"]

            european_payoff_std = european_results[
                option_type
            ]["discounted_payoff_std"]

            price_reduction = (
                1 - result["option_price"]
                / european_price
                if european_price > 0
                else np.nan
            )

            payoff_std_reduction = (
                1 - result["discounted_payoff_std"]
                / european_payoff_std
                if european_payoff_std > 0
                else np.nan
            )

            comparison_records.append({
                "product_type": method,
                "option_type": option_type,
                "mean_reference_price": float(
                    np.mean(reference_prices)
                ),
                "reference_price_std": float(
                    np.std(reference_prices, ddof=1)
                ),
                "reference_price_p05": float(
                    np.percentile(reference_prices, 5)
                ),
                "reference_price_p50": float(
                    np.percentile(reference_prices, 50)
                ),
                "reference_price_p95": float(
                    np.percentile(reference_prices, 95)
                ),
                "mean_log_reference_price": float(
                    np.mean(np.log(reference_prices))
                ),
                "log_reference_price_std": float(
                    np.std(
                        np.log(reference_prices),
                        ddof=1,
                    )
                ),
                "exercise_probability": float(
                    np.mean(payoffs > 0)
                ),
                "european_reference_price": (
                    european_price
                ),
                "price_reduction_vs_european": (
                    price_reduction
                ),
                "payoff_std_reduction_vs_european": (
                    payoff_std_reduction
                ),
                "n_observations": (
                    1 if method == "european"
                    else N_STEPS
                ),
                "random_seed": RANDOM_SEED,
                "spot_price": S0,
                "strike_price": K,
                "maturity_years": T,
                "risk_free_rate": RISK_FREE_RATE,
                "dividend_yield": DIVIDEND_YIELD,
                "volatility": VOLATILITY,
                **result,
            })

    comparison_df = pd.DataFrame(
        comparison_records
    )

    print("\n" + "=" * 75)
    print("EUROPEAN VS. ASIAN OPTION COMPARISON")
    print("=" * 75)

    print(
        comparison_df[
            [
                "product_type",
                "option_type",
                "option_price",
                "discounted_payoff_std",
                "standard_error",
                "price_reduction_vs_european",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # --------------------------------------------------
    # 6.6 Averaging effect on price uncertainty
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("AVERAGING EFFECT ON PRICE UNCERTAINTY")
    print("=" * 75)

    for method, reference_prices in comparison_cases:

        print(f"\n{method.title()}")

        print(
            f"Mean Reference Price: "
            f"{np.mean(reference_prices):.6f}"
        )

        print(
            f"Reference Price Std:  "
            f"{np.std(reference_prices, ddof=1):.6f}"
        )

        print(
            f"Log-price Std:        "
            f"{np.std(np.log(reference_prices), ddof=1):.4%}"
        )

    am_gm_gap = (
        arithmetic_prices - geometric_prices
    )

    print("\nArithmetic-Geometric Average Gap")

    print(
        f"Mean Gap:             "
        f"{np.mean(am_gm_gap):.6f}"
    )

    print(
        f"Maximum Gap:          "
        f"{np.max(am_gm_gap):.6f}"
    )

    print(
        f"Minimum Gap:          "
        f"{np.min(am_gm_gap):.6f}"
    )

    # --------------------------------------------------
    # 6.7 Consolidated validation
    # --------------------------------------------------

    validation_df = validate_asian_pricing(
        paths=paths,
        arithmetic_prices=arithmetic_prices,
        geometric_prices=geometric_prices,
        pricing_df=pricing_df,
        S=S0,
        K=K,
        T=T,
        r=RISK_FREE_RATE,
        sigma=VOLATILITY,
        q=DIVIDEND_YIELD,
        confidence_level=CONFIDENCE_LEVEL,
    )

    validation_df["random_seed"] = RANDOM_SEED

    print("\n" + "=" * 75)
    print("CONSOLIDATED ASIAN PRICING VALIDATION")
    print("=" * 75)

    print(
        validation_df[
            [
                "category",
                "validation_check",
                "averaging_method",
                "option_type",
                "observed_value",
                "validation_status",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6e}",
        )
    )

    total_checks = len(validation_df)

    pass_count = int(
        validation_df["validation_status"]
        .eq("PASS")
        .sum()
    )

    review_count = int(
        validation_df["validation_status"]
        .eq("REVIEW")
        .sum()
    )

    fail_count = int(
        validation_df["validation_status"]
        .eq("FAIL")
        .sum()
    )

    if fail_count > 0:

        overall_status = "FAIL"

    elif review_count > 0:

        overall_status = "REVIEW"

    else:

        overall_status = "PASS"

    print("\nValidation Summary")
    print("-" * 65)

    print(f"Total Validation Checks: {total_checks}")
    print(f"PASS:                    {pass_count}")
    print(f"REVIEW:                  {review_count}")
    print(f"FAIL:                    {fail_count}")
    print(f"Overall Status:          {overall_status}")

    # --------------------------------------------------
    # 6.8 Research results export
    # --------------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "asian_option_pricing.csv": pricing_df,
        "asian_pricing_validation.csv": validation_df,
        "asian_averaging_comparison.csv": comparison_df,
    }

    print("\n" + "=" * 75)
    print("RESEARCH RESULTS EXPORT")
    print("=" * 75)

    for filename, dataframe in outputs.items():

        output_path = RESULTS_DIR / filename

        dataframe.to_csv(
            output_path,
            index=False,
        )

        print(
            f"Saved: {filename} "
            f"({len(dataframe)} rows)"
        )

    # Release the full simulation matrix.

    del terminal_prices
    del paths

    print("\n" + "=" * 75)
    print("ASIAN MONTE CARLO PRICING COMPLETED")
    print(f"Validation Status: {overall_status}")
    print("=" * 75)


if __name__ == "__main__":
    main()
