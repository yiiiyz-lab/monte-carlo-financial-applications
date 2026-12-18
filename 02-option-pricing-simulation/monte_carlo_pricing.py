
"""
Monte Carlo Option Pricing Engine.

Provides reusable functions for derivative payoff
estimation, statistical uncertainty measurement,
and analytical benchmark comparison.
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

from black_scholes import (
    black_scholes_price,
    calculate_d1_d2,
)

# --------------------------------------------------
# 1. European option payoff
# --------------------------------------------------

def calculate_european_payoff(
    terminal_prices,
    strike,
    option_type="call",
):
    """
    Calculate European option payoffs at maturity.

    Parameters
    ----------
    terminal_prices : array-like
        Simulated terminal underlying asset prices.
    strike : float
        Option strike price.
    option_type : str
        Either "call" or "put".

    Returns
    -------
    np.ndarray
        Option payoff for each simulated path.
    """

    terminal_prices = np.asarray(
        terminal_prices,
        dtype=float,
    )

    if terminal_prices.ndim != 1:
        raise ValueError(
            "Terminal prices must be a one-dimensional array."
        )

    if terminal_prices.size == 0:
        raise ValueError(
            "Terminal prices must not be empty."
        )

    if not np.all(np.isfinite(terminal_prices)):
        raise ValueError(
            "Terminal prices must be finite."
        )

    if np.any(terminal_prices <= 0):
        raise ValueError(
            "Terminal prices must be positive."
        )

    if not np.isfinite(strike) or strike <= 0:
        raise ValueError(
            "Strike price must be finite and positive."
        )

    if option_type == "call":

        payoffs = np.maximum(
            terminal_prices - strike,
            0.0,
        )

    elif option_type == "put":

        payoffs = np.maximum(
            strike - terminal_prices,
            0.0,
        )

    else:

        raise ValueError(
            "option_type must be 'call' or 'put'."
        )

    return payoffs

# --------------------------------------------------
# 2. Discounted payoff estimation
# --------------------------------------------------

def estimate_discounted_payoff(
    payoffs,
    r,
    T,
    confidence_level=0.95,
):
    """
    Estimate derivative value and Monte Carlo
    sampling uncertainty from simulated payoffs.

    Parameters
    ----------
    payoffs : array-like
        Undiscounted payoff from each independent
        simulation path.
    r : float
        Annualized continuously compounded
        risk-free interest rate.
    T : float
        Time to maturity in years.
    confidence_level : float
        Confidence level for the normal-approximation
        confidence interval.

    Returns
    -------
    dict
        Monte Carlo price, discounted payoff statistics,
        standard error, and confidence interval.
    """

    # 1. Input validation

    payoffs = np.asarray(payoffs, dtype=float)

    if payoffs.ndim != 1:
        raise ValueError(
            "Payoffs must be a one-dimensional array."
        )

    if payoffs.size < 2:
        raise ValueError(
            "At least two simulated payoffs are required."
        )

    if not np.all(np.isfinite(payoffs)):
        raise ValueError(
            "Payoffs must be finite."
        )

    if not np.isfinite(r):
        raise ValueError(
            "Risk-free rate must be finite."
        )

    if not np.isfinite(T) or T < 0:
        raise ValueError(
            "Time to maturity must be finite and non-negative."
        )

    if not 0 < confidence_level < 1:
        raise ValueError(
            "Confidence level must be between 0 and 1."
        )

    # 2. Discount future payoffs

    n_paths = payoffs.size

    discount_factor = np.exp(-r * T)

    discounted_payoffs = discount_factor * payoffs

    # 3. Monte Carlo price estimation

    option_price = np.mean(discounted_payoffs)

    # 4. Discounted payoff standard deviation

    payoff_std = np.std(
        discounted_payoffs,
        ddof=1,
    )

    # 5. Monte Carlo standard error

    standard_error = payoff_std / np.sqrt(n_paths)

    # 6. Confidence interval

    z_critical = norm.ppf(
        (1 + confidence_level) / 2
    )

    ci_half_width = z_critical * standard_error

    ci_lower = option_price - ci_half_width

    ci_upper = option_price + ci_half_width

    # 7. Return estimation results

    return {
        "n_paths": int(n_paths),
        "discount_factor": float(discount_factor),
        "mean_payoff": float(np.mean(payoffs)),
        "option_price": float(option_price),
        "discounted_payoff_std": float(payoff_std),
        "standard_error": float(standard_error),
        "confidence_level": float(confidence_level),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "ci_half_width": float(ci_half_width),
        "ci_width": float(2 * ci_half_width),
    }

# --------------------------------------------------
# 3. European Monte Carlo option pricing
# --------------------------------------------------

def price_european_option_mc(
    terminal_prices,
    strike,
    r,
    T,
    option_type="call",
    confidence_level=0.95,
):
    """
    Estimate a European option price using Monte Carlo
    terminal asset prices.

    Parameters
    ----------
    terminal_prices : array-like
        Terminal underlying asset prices simulated
        under the risk-neutral probability measure.
    strike : float
        Option strike price.
    r : float
        Annualized continuously compounded
        risk-free interest rate.
    T : float
        Time to maturity in years.
    option_type : str
        Either "call" or "put".
    confidence_level : float
        Confidence level for the Monte Carlo
        pricing confidence interval.

    Returns
    -------
    dict
        Option parameters, Monte Carlo price,
        payoff statistics, standard error,
        confidence interval, and exercise probability.
    """

    # 1. Calculate European option payoffs

    payoffs = calculate_european_payoff(
        terminal_prices=terminal_prices,
        strike=strike,
        option_type=option_type,
    )

    # 2. Estimate discounted payoff statistics

    estimation_result = estimate_discounted_payoff(
        payoffs=payoffs,
        r=r,
        T=T,
        confidence_level=confidence_level,
    )

    # 3. Calculate exercise probability

    exercise_probability = np.mean(payoffs > 0)

    # 4. Combine option parameters and pricing results

    return {
        "option_type": option_type,
        "strike_price": float(strike),
        "risk_free_rate": float(r),
        "maturity_years": float(T),
        "exercise_probability": float(
            exercise_probability
        ),
        **estimation_result,
    }


# --------------------------------------------------
# 4. Black-Scholes benchmark comparison
# --------------------------------------------------

def compare_with_black_scholes(
    mc_result,
    S0,
    sigma,
    q=0.0,
):
    """
    Compare Monte Carlo pricing results against
    Black-Scholes analytical benchmarks.

    Parameters
    ----------
    mc_result : dict
        Results returned by price_european_option_mc().
    S0 : float
        Initial underlying asset price.
    sigma : float
        Annualized underlying asset volatility.
    q : float
        Annualized continuous dividend yield.

    Returns
    -------
    dict
        Original Monte Carlo pricing results combined
        with analytical benchmarks, pricing errors,
        and statistical validation metrics.
    """

    # 1. Extract Monte Carlo pricing parameters

    strike = mc_result["strike_price"]
    r = mc_result["risk_free_rate"]
    T = mc_result["maturity_years"]
    option_type = mc_result["option_type"]

    mc_price = mc_result["option_price"]
    standard_error = mc_result["standard_error"]

    confidence_level = mc_result["confidence_level"]
    n_paths = mc_result["n_paths"]

    # 2. Calculate Black-Scholes benchmark

    bs_price = float(
        black_scholes_price(
            S0,
            strike,
            T,
            r,
            sigma,
            q,
            option_type=option_type,
        )
    )

    # 3. Calculate pricing errors

    pricing_error = mc_price - bs_price

    absolute_pricing_error = abs(pricing_error)

    relative_pricing_error = (
        pricing_error / bs_price
        if bs_price > 0
        else np.nan
    )

    absolute_relative_pricing_error = abs(
        relative_pricing_error
    )

    # 4. Standardized pricing error

    if standard_error > 0:

        pricing_z_score = (
            pricing_error / standard_error
        )

    else:

        pricing_z_score = np.nan

    # 5. Confidence interval validation

    benchmark_covered = (
        mc_result["ci_lower"]
        <= bs_price
        <= mc_result["ci_upper"]
    )

    if standard_error > 0:

        pricing_validation_status = (
            "PASS"
            if benchmark_covered
            else "REVIEW"
        )

    else:

        pricing_validation_status = "REVIEW"

    # 6. Theoretical exercise probability

    _, d2 = calculate_d1_d2(
        S0,
        strike,
        T,
        r,
        sigma,
        q,
    )

    if option_type == "call":

        theoretical_exercise_probability = float(
            norm.cdf(d2)
        )

    elif option_type == "put":

        theoretical_exercise_probability = float(
            norm.cdf(-d2)
        )

    else:

        raise ValueError(
            "option_type must be 'call' or 'put'."
        )

    # 7. Exercise probability estimation error

    exercise_probability_error = (
        mc_result["exercise_probability"]
        - theoretical_exercise_probability
    )

    p = theoretical_exercise_probability

    exercise_probability_se = np.sqrt(
        p * (1.0 - p) / n_paths
    )

    # 8. Statistical probability validation

    z_critical = norm.ppf(
        (1.0 + confidence_level) / 2.0
    )

    if exercise_probability_se > 0:

        exercise_probability_z_score = (
            exercise_probability_error
            / exercise_probability_se
        )

        exercise_validation_status = (
            "PASS"
            if abs(exercise_probability_z_score)
            <= z_critical
            else "REVIEW"
        )

    else:

        exercise_probability_z_score = np.nan

        exercise_validation_status = "REVIEW"

    # 9. Combine Monte Carlo and analytical results

    return {
        **mc_result,
        "spot_price": float(S0),
        "volatility": float(sigma),
        "dividend_yield": float(q),
        "black_scholes_price": bs_price,
        "pricing_error": float(pricing_error),
        "absolute_pricing_error": float(
            absolute_pricing_error
        ),
        "relative_pricing_error": float(
            relative_pricing_error
        ),
        "absolute_relative_pricing_error": float(
            absolute_relative_pricing_error
        ),
        "pricing_z_score": float(pricing_z_score),
        "benchmark_covered": bool(benchmark_covered),
        "pricing_validation_status": (
            pricing_validation_status
        ),
        "theoretical_exercise_probability": (
            theoretical_exercise_probability
        ),
        "exercise_probability_error": float(
            exercise_probability_error
        ),
        "exercise_probability_se": float(
            exercise_probability_se
        ),
        "exercise_probability_z_score": float(
            exercise_probability_z_score
        ),
        "exercise_validation_status": (
            exercise_validation_status
        ),
    }

# --------------------------------------------------
# 5. Monte Carlo put-call parity validation
# --------------------------------------------------

def validate_mc_put_call_parity(
    terminal_prices,
    call_result,
    put_result,
    S0,
    q=0.0,
    atol=1e-10,
):
    """
    Validate European put-call parity using shared
    Monte Carlo terminal asset prices.

    Performs path-level, pricing-level, and statistical
    consistency checks while accounting for dependence
    between call and put payoffs.

    Parameters
    ----------
    terminal_prices : array-like
        Shared risk-neutral terminal asset prices.
    call_result : dict
        Monte Carlo European call pricing results.
    put_result : dict
        Monte Carlo European put pricing results.
    S0 : float
        Initial underlying asset price.
    q : float
        Annualized continuous dividend yield.
    atol : float
        Absolute tolerance for deterministic checks.

    Returns
    -------
    dict
        Put-call parity residual, paired standard error,
        confidence interval, and validation results.
    """

    # 1. Validate input parameters

    terminal_prices = np.asarray(
        terminal_prices,
        dtype=float,
    )

    if call_result["option_type"] != "call":
        raise ValueError(
            "call_result must contain call pricing results."
        )

    if put_result["option_type"] != "put":
        raise ValueError(
            "put_result must contain put pricing results."
        )

    if not np.isfinite(S0) or S0 <= 0:
        raise ValueError(
            "Initial spot price must be finite and positive."
        )

    if not np.isfinite(q):
        raise ValueError(
            "Dividend yield must be finite."
        )

    if not np.isfinite(atol) or atol < 0:
        raise ValueError(
            "Tolerance must be finite and non-negative."
        )

    matching_parameters = [
        "strike_price",
        "risk_free_rate",
        "maturity_years",
        "confidence_level",
        "n_paths",
    ]

    for parameter in matching_parameters:

        if call_result[parameter] != put_result[parameter]:
            raise ValueError(
                f"Call and put must share the same "
                f"{parameter}."
            )

    strike = call_result["strike_price"]
    r = call_result["risk_free_rate"]
    T = call_result["maturity_years"]

    confidence_level = call_result["confidence_level"]
    n_paths = call_result["n_paths"]

    if terminal_prices.size != n_paths:
        raise ValueError(
            "Terminal price count must match pricing results."
        )

    # 2. Calculate shared-path call and put payoffs

    call_payoffs = calculate_european_payoff(
        terminal_prices=terminal_prices,
        strike=strike,
        option_type="call",
    )

    put_payoffs = calculate_european_payoff(
        terminal_prices=terminal_prices,
        strike=strike,
        option_type="put",
    )

    payoff_difference = call_payoffs - put_payoffs

    theoretical_payoff_difference = (
        terminal_prices - strike
    )

    # 3. Path-level payoff identity validation

    pathwise_residual = (
        payoff_difference
        - theoretical_payoff_difference
    )

    max_pathwise_residual = np.max(
        np.abs(pathwise_residual)
    )

    pathwise_validation_status = (
        "PASS"
        if max_pathwise_residual <= atol
        else "FAIL"
    )

    # 4. Estimate paired discounted payoff difference

    paired_result = estimate_discounted_payoff(
        payoffs=payoff_difference,
        r=r,
        T=T,
        confidence_level=confidence_level,
    )

    paired_price_difference = (
        paired_result["option_price"]
    )

    paired_standard_error = (
        paired_result["standard_error"]
    )

    # 5. Shared-path pricing consistency

    mc_price_difference = (
        call_result["option_price"]
        - put_result["option_price"]
    )

    discount_factor = np.exp(-r * T)

    expected_price_difference = (
        discount_factor
        * (np.mean(terminal_prices) - strike)
    )

    call_price_residual = (
        call_result["option_price"]
        - discount_factor * np.mean(call_payoffs)
    )

    put_price_residual = (
        put_result["option_price"]
        - discount_factor * np.mean(put_payoffs)
    )

    shared_path_residual = (
        mc_price_difference
        - paired_price_difference
    )

    terminal_mean_residual = (
        mc_price_difference
        - expected_price_difference
    )

    shared_path_validation_status = (
        "PASS"
        if max(
            abs(call_price_residual),
            abs(put_price_residual),
            abs(shared_path_residual),
            abs(terminal_mean_residual),
        ) <= atol
        else "FAIL"
    )

    # 6. Analytical put-call parity benchmark

    theoretical_price_difference = (
        S0 * np.exp(-q * T)
        - strike * discount_factor
    )

    parity_residual = (
        mc_price_difference
        - theoretical_price_difference
    )

    paired_residual = (
        paired_price_difference
        - theoretical_price_difference
    )

    # 7. Statistical put-call parity validation

    benchmark_covered = (
        paired_result["ci_lower"]
        <= theoretical_price_difference
        <= paired_result["ci_upper"]
    )

    if paired_standard_error > 0:

        parity_z_score = (
            paired_residual
            / paired_standard_error
        )

        statistical_validation_status = (
            "PASS"
            if benchmark_covered
            else "REVIEW"
        )

    else:

        parity_z_score = np.nan

        statistical_validation_status = "REVIEW"

    # 8. Payoff dependence diagnostics

    discounted_call_payoffs = (
        discount_factor * call_payoffs
    )

    discounted_put_payoffs = (
        discount_factor * put_payoffs
    )

    covariance_matrix = np.cov(
        discounted_call_payoffs,
        discounted_put_payoffs,
        ddof=1,
    )

    call_put_payoff_covariance = (
        covariance_matrix[0, 1]
    )

    call_payoff_std = np.sqrt(
        covariance_matrix[0, 0]
    )

    put_payoff_std = np.sqrt(
        covariance_matrix[1, 1]
    )

    if call_payoff_std > 0 and put_payoff_std > 0:

        call_put_payoff_correlation = (
            call_put_payoff_covariance
            / (call_payoff_std * put_payoff_std)
        )

    else:

        call_put_payoff_correlation = np.nan

    independence_standard_error = np.sqrt(
        (
            covariance_matrix[0, 0]
            + covariance_matrix[1, 1]
        ) / n_paths
    )

    covariance_adjusted_variance = (
        covariance_matrix[0, 0]
        + covariance_matrix[1, 1]
        - 2 * call_put_payoff_covariance
    ) / n_paths

    covariance_adjusted_standard_error = np.sqrt(
        max(covariance_adjusted_variance, 0.0)
    )

    # 9. Standard error reconciliation

    se_reconciliation_residual = (
        paired_standard_error
        - covariance_adjusted_standard_error
    )

    se_validation_status = (
        "PASS"
        if abs(se_reconciliation_residual) <= atol
        else "FAIL"
    )

    # 10. Overall validation status

    deterministic_statuses = [
        pathwise_validation_status,
        shared_path_validation_status,
        se_validation_status,
    ]

    if "FAIL" in deterministic_statuses:

        overall_validation_status = "FAIL"

    else:

        overall_validation_status = (
            statistical_validation_status
        )

    # 11. Return validation results

    return {
        "n_paths": int(n_paths),
        "spot_price": float(S0),
        "strike_price": float(strike),
        "risk_free_rate": float(r),
        "dividend_yield": float(q),
        "maturity_years": float(T),
        "confidence_level": float(confidence_level),

        "mc_call_price": float(
            call_result["option_price"]
        ),
        "mc_put_price": float(
            put_result["option_price"]
        ),
        "mc_price_difference": float(
            mc_price_difference
        ),
        "theoretical_price_difference": float(
            theoretical_price_difference
        ),
        "parity_residual": float(parity_residual),

        "paired_price_difference": float(
            paired_price_difference
        ),
        "paired_standard_error": float(
            paired_standard_error
        ),
        "independence_standard_error": float(
            independence_standard_error
        ),
        "covariance_adjusted_standard_error": float(
            covariance_adjusted_standard_error
        ),
        "call_put_payoff_covariance": float(
            call_put_payoff_covariance
        ),
        "call_put_payoff_correlation": float(
            call_put_payoff_correlation
        ),

        "parity_z_score": float(parity_z_score),
        "ci_lower": paired_result["ci_lower"],
        "ci_upper": paired_result["ci_upper"],
        "benchmark_covered": bool(benchmark_covered),

        "max_pathwise_residual": float(
            max_pathwise_residual
        ),
        "call_price_residual": float(
            call_price_residual
        ),
        "put_price_residual": float(
            put_price_residual
        ),
        "shared_path_residual": float(
            shared_path_residual
        ),
        "terminal_mean_residual": float(
            terminal_mean_residual
        ),
        "se_reconciliation_residual": float(
            se_reconciliation_residual
        ),

        "pathwise_validation_status": (
            pathwise_validation_status
        ),
        "shared_path_validation_status": (
            shared_path_validation_status
        ),
        "se_validation_status": (
            se_validation_status
        ),
        "statistical_validation_status": (
            statistical_validation_status
        ),
        "overall_validation_status": (
            overall_validation_status
        ),
    }

# --------------------------------------------------
# 6. European pricing validation summary
# --------------------------------------------------

def build_european_validation_summary(
    pricing_results,
    parity_result,
    atol=1e-10,
):
    """
    Consolidate European option pricing validation
    results into a structured DataFrame.

    Parameters
    ----------
    pricing_results : list of dict
        European call and put pricing results,
        including Black-Scholes comparisons.
    parity_result : dict
        Monte Carlo put-call parity validation results.
    atol : float
        Absolute tolerance used for numerical checks.

    Returns
    -------
    pd.DataFrame
        Consolidated statistical and numerical
        validation results.
    """

    records = []

    # 1. Option-level statistical validation

    for result in pricing_results:

        option_type = result["option_type"]

        z_critical = norm.ppf(
            (1.0 + result["confidence_level"]) / 2.0
        )

        records.append({
            "category": "STATISTICAL",
            "validation_check": "Option Pricing",
            "option_type": option_type,
            "metric": "pricing_z_score",
            "observed_value": result["pricing_z_score"],
            "benchmark_value": 0.0,
            "tolerance": float(z_critical),
            "validation_status": (
                result["pricing_validation_status"]
            ),
        })

        records.append({
            "category": "STATISTICAL",
            "validation_check": "Exercise Probability",
            "option_type": option_type,
            "metric": "exercise_probability_z_score",
            "observed_value": (
                result["exercise_probability_z_score"]
            ),
            "benchmark_value": 0.0,
            "tolerance": float(z_critical),
            "validation_status": (
                result["exercise_validation_status"]
            ),
        })

    # 2. Put-call parity numerical validation

    max_shared_path_residual = max(
        abs(parity_result["call_price_residual"]),
        abs(parity_result["put_price_residual"]),
        abs(parity_result["shared_path_residual"]),
        abs(parity_result["terminal_mean_residual"]),
    )

    numerical_checks = [
        (
            "Path-level Payoff Identity",
            "max_pathwise_residual",
            parity_result["max_pathwise_residual"],
            parity_result["pathwise_validation_status"],
        ),
        (
            "Shared-path Pricing",
            "max_shared_path_residual",
            max_shared_path_residual,
            parity_result["shared_path_validation_status"],
        ),
        (
            "Standard Error Reconciliation",
            "se_reconciliation_residual",
            parity_result["se_reconciliation_residual"],
            parity_result["se_validation_status"],
        ),
    ]

    for check_name, metric, value, status in numerical_checks:

        records.append({
            "category": "NUMERICAL",
            "validation_check": check_name,
            "option_type": "call-put",
            "metric": metric,
            "observed_value": float(value),
            "benchmark_value": 0.0,
            "tolerance": float(atol),
            "validation_status": status,
        })

    # 3. Statistical put-call parity validation

    z_critical = norm.ppf(
        (1.0 + parity_result["confidence_level"]) / 2.0
    )

    records.append({
        "category": "STATISTICAL",
        "validation_check": "Put-call Parity",
        "option_type": "call-put",
        "metric": "parity_z_score",
        "observed_value": parity_result["parity_z_score"],
        "benchmark_value": 0.0,
        "tolerance": float(z_critical),
        "validation_status": (
            parity_result["statistical_validation_status"]
        ),
    })

    return pd.DataFrame(records)

# --------------------------------------------------
# 7. Main execution workflow
# --------------------------------------------------

def main():
    """
    Execute baseline European Monte Carlo option pricing,
    analytical benchmark comparison, put-call parity
    validation, and research results export.
    """

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    numerical_tolerance = 1e-10

    print("=" * 75)
    print("EUROPEAN OPTION MONTE CARLO PRICING")
    print("=" * 75)

    # --------------------------------------------------
    # 1) Display baseline model parameters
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
    print(f"Random Seed:            {RANDOM_SEED}")
    print(f"Confidence Level:       {CONFIDENCE_LEVEL:.0%}")
    print("Probability Measure:    Risk-neutral (Q)")

    # --------------------------------------------------
    # 2) Generate shared risk-neutral GBM paths
    # --------------------------------------------------

    print("\nGenerating risk-neutral GBM price paths...")

    _, paths = simulate_gbm_paths(
        S0=S0,
        T=T,
        drift=RISK_FREE_RATE - DIVIDEND_YIELD,
        sigma=VOLATILITY,
        n_paths=N_PATHS,
        n_steps=N_STEPS,
        seed=RANDOM_SEED,
    )

    terminal_prices = paths[:, -1].copy()

    del paths

    print("GBM simulation completed.")

    print(
        f"Simulated Terminal Mean: "
        f"{terminal_prices.mean():.6f}"
    )

    # --------------------------------------------------
    # 3) Price European call and put options
    # --------------------------------------------------

    pricing_results = []

    for option_type in ["call", "put"]:

        mc_result = price_european_option_mc(
            terminal_prices=terminal_prices,
            strike=K,
            r=RISK_FREE_RATE,
            T=T,
            option_type=option_type,
            confidence_level=CONFIDENCE_LEVEL,
        )

        result = compare_with_black_scholes(
            mc_result=mc_result,
            S0=S0,
            sigma=VOLATILITY,
            q=DIVIDEND_YIELD,
        )

        # Store simulation metadata for reproducibility

        result["random_seed"] = RANDOM_SEED
        result["n_steps"] = N_STEPS
        result["probability_measure"] = "Q"

        pricing_results.append(result)

    pricing_df = pd.DataFrame(pricing_results)

    call_result, put_result = pricing_results

    # --------------------------------------------------
    # 4) Validate put-call parity
    # --------------------------------------------------

    parity_result = validate_mc_put_call_parity(
        terminal_prices=terminal_prices,
        call_result=call_result,
        put_result=put_result,
        S0=S0,
        q=DIVIDEND_YIELD,
        atol=numerical_tolerance,
    )

    parity_result["random_seed"] = RANDOM_SEED
    parity_result["n_steps"] = N_STEPS
    parity_result["probability_measure"] = "Q"

    paired_se = parity_result["paired_standard_error"]

    parity_result["se_underestimation"] = (
        1.0
        - parity_result["independence_standard_error"]
        / paired_se
        if paired_se > 0
        else np.nan
    )

    parity_df = pd.DataFrame([parity_result])

    # --------------------------------------------------
    # 5) Build consolidated validation summary
    # --------------------------------------------------

    validation_df = build_european_validation_summary(
        pricing_results=pricing_results,
        parity_result=parity_result,
        atol=numerical_tolerance,
    )

    validation_df["random_seed"] = RANDOM_SEED
    validation_df["n_paths"] = N_PATHS
    validation_df["confidence_level"] = CONFIDENCE_LEVEL

    # --------------------------------------------------
    # 6) Display European option pricing results
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("EUROPEAN OPTION PRICING RESULTS")
    print("=" * 75)

    for result in pricing_results:

        print(
            f"\nEuropean {result['option_type'].title()}"
        )

        print("-" * 65)

        print(
            f"Monte Carlo Price:       "
            f"{result['option_price']:.6f}"
        )

        print(
            f"Black-Scholes Price:     "
            f"{result['black_scholes_price']:.6f}"
        )

        print(
            f"Signed Pricing Error:    "
            f"{result['pricing_error']:+.6f}"
        )

        print(
            f"Absolute Relative Error: "
            f"{result['absolute_relative_pricing_error']:.4%}"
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
            f"Pricing Z-score:         "
            f"{result['pricing_z_score']:+.6f}"
        )

        print(
            f"Exercise Probability:    "
            f"{result['exercise_probability']:.4%}"
        )

        print(
            f"Theoretical Probability: "
            f"{result['theoretical_exercise_probability']:.4%}"
        )

        print(
            f"Probability Z-score:     "
            f"{result['exercise_probability_z_score']:+.6f}"
        )

        print(
            f"Pricing Validation:      "
            f"{result['pricing_validation_status']}"
        )

        print(
            f"Probability Validation:  "
            f"{result['exercise_validation_status']}"
        )

    # --------------------------------------------------
    # 7) Display put-call parity results
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("PUT-CALL PARITY & PAYOFF DEPENDENCE")
    print("=" * 75)

    parity_metrics = [
        ("MC Call - Put", "mc_price_difference"),
        ("Theoretical Call - Put", "theoretical_price_difference"),
        ("Parity Residual", "parity_residual"),
        ("Payoff Covariance", "call_put_payoff_covariance"),
        ("Payoff Correlation", "call_put_payoff_correlation"),
        ("Independence SE", "independence_standard_error"),
        ("Paired SE", "paired_standard_error"),
        ("Covariance-adjusted SE", "covariance_adjusted_standard_error"),
        ("Parity Z-score", "parity_z_score"),
    ]

    for label, key in parity_metrics:

        print(
            f"{label:<35} "
            f"{parity_result[key]:.6f}"
        )

    print(
        f"{'SE Underestimation':<35} "
        f"{parity_result['se_underestimation']:.2%}"
    )

    print(
        f"{'Overall Parity Validation':<35} "
        f"{parity_result['overall_validation_status']}"
    )

    # --------------------------------------------------
    # 8) Display consolidated validation summary
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("CONSOLIDATED VALIDATION SUMMARY")
    print("=" * 75)

    display_columns = [
        "category",
        "validation_check",
        "option_type",
        "observed_value",
        "validation_status",
    ]

    print(
        validation_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6e}",
        )
    )

    total_checks = len(validation_df)

    pass_count = int(
        (validation_df["validation_status"] == "PASS").sum()
    )

    review_count = int(
        (validation_df["validation_status"] == "REVIEW").sum()
    )

    fail_count = int(
        (validation_df["validation_status"] == "FAIL").sum()
    )

    print(f"\nTotal Validation Checks: {total_checks}")
    print(f"PASS:                    {pass_count}")
    print(f"REVIEW:                  {review_count}")
    print(f"FAIL:                    {fail_count}")

    if fail_count > 0:
        overall_status = "FAIL"
    elif review_count > 0:
        overall_status = "REVIEW"
    else:
        overall_status = "PASS"

    print(f"Overall Status:          {overall_status}")

    # --------------------------------------------------
    # 9) Export research results
    # --------------------------------------------------

    output_files = [
        (
            pricing_df,
            RESULTS_DIR / "european_option_pricing.csv",
        ),
        (
            validation_df,
            RESULTS_DIR / "european_pricing_validation.csv",
        ),
        (
            parity_df,
            RESULTS_DIR / "european_put_call_parity.csv",
        ),
    ]

    print("\n" + "=" * 75)
    print("RESEARCH RESULTS EXPORT")
    print("=" * 75)

    for dataframe, output_path in output_files:

        dataframe.to_csv(
            output_path,
            index=False,
        )

        print(
            f"Saved: {output_path.name} "
            f"({len(dataframe)} rows)"
        )

    print("\n" + "=" * 75)
    print("EUROPEAN MONTE CARLO PRICING COMPLETED")
    print("=" * 75)

    if fail_count > 0:
        raise RuntimeError(
            "One or more numerical validation checks failed."
        )


if __name__ == "__main__":
    main()

